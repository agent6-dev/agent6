//! Stash as agent6 uses it: push the tracked changes, list, apply by id and drop by id.
//!
//! A push writes git's two stash commits (the index on HEAD, the working tree on HEAD and the
//! index), moves `refs/stash` with a reflog entry, then resets the stashed paths to HEAD in the
//! index and the working tree. Untracked files are never stashed and never removed: where git's
//! reset would delete an untracked file in the way, the push refuses before anything is written.
//! An apply is git's merge of the stash's changes into the working tree, as `stash apply`
//! without `--index` leaves it.
//!
//! Gap: gitoxide has no stash; this module goes when it has one (GAPS.md).

use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;

use gix::ObjectId;
use gix::bstr::{BStr, BString, ByteSlice, ByteVec};
use gix::index::entry::{Mode, Stat};
use gix::prelude::ObjectIdExt;
use gix::refs::Target;
use gix::refs::transaction::{Change, LogChange, PreviousValue, RefEdit, RefLog};

use crate::checkout::{self, Side, os_path};
use crate::error::{Error, OrFail, Result};
use crate::open::OpenOptions;
use crate::stage::{self, Spec};

const STASH: &str = "refs/stash";

/// Write a commit object of `tree` on `parents`; no ref moves.
fn write_commit(
    repo: &gix::Repository,
    tree: ObjectId,
    parents: &[ObjectId],
    message: &BStr,
) -> Result<ObjectId> {
    let author = repo
        .author()
        .ok_or_else(|| Error::failed("no user.name and user.email are set"))?
        .or_fail()?;
    let committer = repo
        .committer()
        .ok_or_else(|| Error::failed("no user.name and user.email are set"))?
        .or_fail()?;
    let commit = gix::objs::Commit {
        tree,
        parents: parents.iter().copied().collect(),
        author: author.into(),
        committer: committer.into(),
        encoding: None,
        message: message.into(),
        extra_headers: vec![],
    };
    Ok(repo.write_object(&commit).or_fail()?.detach())
}

/// git's one-line subject: the first paragraph, each line trimmed at its end, joined by spaces.
fn subject(message: &[u8]) -> BString {
    let mut lines = message.lines().skip_while(|l| l.trim().is_empty());
    let mut out = BString::default();
    for line in lines.by_ref() {
        let line = line.trim_end();
        if line.is_empty() {
            break;
        }
        if !out.is_empty() {
            out.push(b' ');
        }
        out.push_str(line);
    }
    out
}

/// The branch HEAD names, as stash labels it: its short name, or "(no branch)".
fn branch_label(repo: &gix::Repository) -> Result<BString> {
    let head = repo.head().or_fail()?;
    Ok(
        match head
            .referent_name()
            .and_then(|n| n.as_bstr().strip_prefix(b"refs/heads/"))
        {
            Some(short) => short.into(),
            None => "(no branch)".into(),
        },
    )
}

/// The path holds no file git would read: missing, a directory, or under a link or a file.
fn leading_path_ok(root: &Path, rela: &BStr) -> bool {
    let mut dir = root.to_path_buf();
    let parts: Vec<&[u8]> = rela.split(|b| *b == b'/').collect();
    for part in &parts[..parts.len() - 1] {
        dir.push(os_path(part.as_bstr()));
        if !dir.symlink_metadata().is_ok_and(|m| m.is_dir()) {
            return false;
        }
    }
    true
}

/// The current id of `refs/stash`, if it exists.
fn stash_tip(repo: &gix::Repository) -> Result<Option<ObjectId>> {
    Ok(repo
        .try_find_reference(STASH)
        .or_fail()?
        .and_then(|r| r.target().try_id().map(|id| id.to_owned())))
}

/// `git stash push --message <message>`, with the tracked paths under `exclude` and every
/// gitlink left out. No change: no stash. Refused, with nothing written, where HEAD has no
/// commit, the index has conflicts, or the reset would remove an untracked file.
pub fn push(
    repo: &gix::Repository,
    options: &OpenOptions,
    root: &Path,
    message: &BStr,
    exclude: &[BString],
) -> Result<Option<ObjectId>> {
    let head = checkout::head_commit(repo)?
        .ok_or_else(|| Error::failed("You do not have the initial commit yet"))?;
    let head_entries = checkout::flatten(repo, checkout::commit_tree(repo, head)?)?;
    let (lock, index) = stage::lock_index(repo)?;
    checkout::refuse_unmerged(&index).map_err(|_| {
        Error::failed("Cannot save the current index state: the index has conflicts")
    })?;
    for entry in index.entries() {
        checkout::validate_path(entry.path(&index), entry.mode)?;
    }
    let excluded: Vec<Spec> = exclude.iter().map(|e| Spec::new(e)).collect();
    let index_entries: BTreeMap<BString, Side> = index
        .entries()
        .iter()
        .map(|e| (e.path(&index).to_owned(), Side::of(e)))
        .collect();
    let gitlink = |p: &BStr| {
        [index_entries.get(p), head_entries.get(p)]
            .into_iter()
            .flatten()
            .any(|s| s.mode == Mode::COMMIT)
    };
    let in_scope = |p: &BStr| !excluded.iter().any(|s| s.matches(p)) && !gitlink(p);

    // The working tree commit's entries: the index, with each stashed path as the disk has it.
    let executable_bit = repo
        .checkout_options(Default::default())
        .or_fail()?
        .fs
        .executable_bit;
    let (mut pipeline, _) = repo.filter_pipeline(None).or_fail()?;
    let mut worktree = index_entries.clone();
    let mut changed = false;
    let paths: BTreeSet<BString> = head_entries
        .keys()
        .chain(index_entries.keys())
        .cloned()
        .collect();
    for path in &paths {
        let path = path.as_bstr();
        if !in_scope(path) {
            continue;
        }
        let (h, i) = (
            head_entries.get(path).copied(),
            index_entries.get(path).copied(),
        );
        let disk = if leading_path_ok(root, path) {
            stage::entry_from_disk(
                repo,
                &mut pipeline,
                root,
                path,
                &index,
                executable_bit,
                i.or(h),
            )?
            .map(|(s, _)| s)
        } else {
            None
        };
        match (i, disk) {
            // git's diff-index skips a staged new file that is gone from disk.
            (Some(_), None) if h.is_none() => {}
            (_, None) => {
                worktree.remove(path);
            }
            (_, Some(d)) => {
                worktree.insert(path.to_owned(), d);
            }
        }
        changed |= h != i || (i.is_some() && disk != i);
    }
    if !changed {
        return Ok(None);
    }

    // The reset: stashed paths move from the working tree commit's entries to HEAD's.
    let mut target = worktree.clone();
    for path in &paths {
        if in_scope(path.as_bstr()) {
            match head_entries.get(path) {
                Some(side) => target.insert(path.clone(), *side),
                None => target.remove(path),
            };
        }
    }
    let w_tree = stage::write_tree(repo, worktree.iter().map(|(p, s)| (p.as_bstr(), *s)))?;
    let to_tree = stage::write_tree(repo, target.iter().map(|(p, s)| (p.as_bstr(), *s)))?;
    let seen = stage::state_of(repo, &worktree, &index);
    let reset = checkout::two_way_checked(repo, options, root, w_tree, to_tree, &seen)?;

    let i_tree = stage::index_tree_of(repo, &index)?;
    let branch = branch_label(repo)?;
    let head_commit = repo.find_commit(head).or_fail()?;
    let short = head.attach(repo).shorten_or_id().to_string();
    let label: BString = [
        &branch[..],
        b": ",
        short.as_bytes(),
        b" ",
        &subject(head_commit.message_raw_sloppy()),
    ]
    .concat()
    .into();
    let i_commit = write_commit(
        repo,
        i_tree,
        &[head],
        [b"index on ", &label[..], b"\n"].concat().as_bstr(),
    )?;
    let text: BString = if message.is_empty() {
        [b"WIP on ", &label[..]].concat()
    } else {
        [b"On ", &branch[..], b": ", message].concat()
    }
    .into();
    let w_commit = write_commit(repo, w_tree, &[head, i_commit], text.as_bstr())?;
    let previous = match stash_tip(repo)? {
        Some(id) => PreviousValue::MustExistAndMatch(Target::Object(id)),
        None => PreviousValue::MustNotExist,
    };
    repo.edit_reference(RefEdit {
        change: Change::Update {
            log: LogChange {
                mode: RefLog::AndReference,
                force_create_reflog: true,
                message: text.lines().collect::<Vec<_>>().join(&b' ').into(),
            },
            expected: previous,
            new: Target::Object(w_commit),
        },
        name: STASH.try_into().or_fail()?,
        deref: false,
    })
    .or_fail()?;

    let moved = reset.apply(repo, root, &seen)?;
    // git's `reset --hard` (the push without pathspecs) rewrites a file whose index entry
    // differed from HEAD even when its content already matches; the pathspec route does not.
    let plain = exclude.is_empty() && !paths.iter().any(|p| gitlink(p.as_bstr()));
    let mut rewritten = BTreeMap::new();
    if plain {
        let mut writer = checkout::Writer::new(repo, root, &moved)?;
        for (path, side) in &index_entries {
            let head_side = head_entries.get(path);
            if head_side.is_some_and(|h| h != side && worktree.get(path) == Some(h)) {
                rewritten.insert(
                    path.clone(),
                    writer.write(path.as_bstr(), *head_side.expect("checked"))?,
                );
            }
        }
    }
    let mut state = gix::index::State::new(repo.object_hash());
    for entry in index.entries() {
        let path = entry.path(&index);
        if !in_scope(path) {
            state.dangerously_push_entry(entry.stat, entry.id, entry.flags, entry.mode, path);
        }
    }
    for entry in moved.entries() {
        let path = entry.path(&moved);
        if !in_scope(path) {
            continue;
        }
        let stat = match rewritten.get(path) {
            Some(stat) => *stat,
            None if entry.stat == Stat::default() => disk_stat(root, path).unwrap_or_default(),
            None => entry.stat,
        };
        state.dangerously_push_entry(stat, entry.id, entry.flags, entry.mode, path);
    }
    state.sort_entries();
    stage::save_index(repo, lock, state)?;
    Ok(Some(w_commit))
}

/// Stat data of the file at `rela`, for an entry whose content was just checked against it.
fn disk_stat(root: &Path, rela: &BStr) -> Option<Stat> {
    let meta = gix::index::fs::Metadata::from_path_no_follow(&root.join(os_path(rela))).ok()?;
    Stat::from_fs(&meta).ok()
}

/// One reflog line of `refs/stash`: old id, new id, the rest up to the tab, the message.
struct LogLine {
    new: ObjectId,
    middle: BString,
    message: BString,
}

fn log_path(repo: &gix::Repository) -> std::path::PathBuf {
    repo.common_dir().join("logs").join("refs").join("stash")
}

/// The reflog of `refs/stash`, oldest first; empty when there is none.
fn read_log(repo: &gix::Repository) -> Result<Vec<LogLine>> {
    let data = match crate::open::read_file(&log_path(repo)) {
        Ok(d) => d,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(Vec::new()),
        Err(e) => return Err(crate::error::from_any(e)),
    };
    let hex = repo.object_hash().len_in_hex();
    let mut out = Vec::new();
    for line in data.lines() {
        if line.len() < 2 * hex + 2 {
            continue;
        }
        let new = ObjectId::from_hex(&line[hex + 1..2 * hex + 1])
            .map_err(|e| Error::failed(format!("refs/stash's reflog: {e}")))?;
        let rest = &line[2 * hex + 1..];
        let (middle, message) = match rest.find_byte(b'\t') {
            Some(tab) => (&rest[..tab], &rest[tab + 1..]),
            None => (rest, &b""[..]),
        };
        out.push(LogLine {
            new,
            middle: middle.into(),
            message: message.into(),
        });
    }
    Ok(out)
}

/// `git stash list --format=%gd%x09%H%x09%gs`: (`stash@{n}`, id, subject), newest first.
pub fn list(repo: &gix::Repository) -> Result<Vec<(String, ObjectId, BString)>> {
    if stash_tip(repo)?.is_none() {
        return Ok(Vec::new());
    }
    let lines = read_log(repo)?;
    Ok(lines
        .iter()
        .rev()
        .enumerate()
        .map(|(n, l)| (format!("stash@{{{n}}}"), l.new, l.message.clone()))
        .collect())
}

/// `git stash drop stash@{n}` for the newest entry whose id is `id`: the reflog entry goes and
/// `refs/stash` moves to the next newest, or is deleted with the last. False when no entry has it.
pub fn drop_by_id(repo: &gix::Repository, id: ObjectId) -> Result<bool> {
    let Some(tip) = stash_tip(repo)? else {
        return Ok(false);
    };
    let path = log_path(repo);
    let lock = gix::lock::File::acquire_to_update_resource(
        &path,
        gix::lock::acquire::Fail::Immediately,
        None,
        Default::default(),
    )
    .map_err(|e| Error::failed(format!("cannot lock refs/stash's reflog: {e}")))?;
    let mut lines = read_log(repo)?;
    let Some(at) = lines.iter().rposition(|l| l.new == id) else {
        return Ok(false);
    };
    lines.remove(at);
    let Some(last) = lines.last().map(|l| l.new) else {
        std::mem::drop(lock);
        repo.edit_reference(RefEdit {
            change: Change::Delete {
                expected: PreviousValue::MustExistAndMatch(Target::Object(tip)),
                log: RefLog::AndReference,
            },
            name: STASH.try_into().or_fail()?,
            deref: false,
        })
        .or_fail()?;
        return Ok(true);
    };
    // git's reflog rewrite: each kept entry's old id is the previous kept entry's new id.
    let null = ObjectId::null(repo.object_hash());
    let mut previous = null;
    let mut text = BString::default();
    for line in &lines {
        text.push_str(format!("{previous} {}", line.new));
        text.push_str(&line.middle);
        text.push(b'\t');
        text.push_str(&line.message);
        text.push(b'\n');
        previous = line.new;
    }
    if last != tip {
        let mut quiet = repo.clone();
        quiet.refs.write_reflog = gix::refs::store::WriteReflog::Disable;
        quiet
            .edit_reference(RefEdit {
                change: Change::Update {
                    log: LogChange {
                        mode: RefLog::AndReference,
                        force_create_reflog: false,
                        message: BString::default(),
                    },
                    expected: PreviousValue::MustExistAndMatch(Target::Object(tip)),
                    new: Target::Object(last),
                },
                name: STASH.try_into().or_fail()?,
                deref: false,
            })
            .or_fail()?;
    }
    let mut lock = lock;
    std::io::Write::write_all(&mut lock, &text).or_fail()?;
    lock.commit()
        .map_err(|e| Error::failed(format!("cannot write refs/stash's reflog: {}", e.error)))?;
    Ok(true)
}

/// `git stash apply --quiet <id>`: the stash's changes merged into the working tree. False,
/// with nothing changed, where local edits or untracked files would be overwritten, the index
/// has conflicts or `id` is not a stash; false with git's conflict markers and stages on a
/// content conflict.
pub fn apply(
    repo: &gix::Repository,
    options: &OpenOptions,
    root: &Path,
    id: ObjectId,
) -> Result<bool> {
    let stash = repo.find_commit(id).or_fail()?;
    let parents: Vec<ObjectId> = stash.parent_ids().map(|p| p.detach()).collect();
    // git refuses a commit that is not stash-like; agent6 reads any refusal as false.
    if parents.len() < 2 {
        return Ok(false);
    }
    if parents.len() > 2 {
        return Err(Error::failed(
            "a stash with untracked files is not supported",
        ));
    }
    let base = checkout::commit_tree(repo, parents[0])?;
    let theirs = stash.tree_id().or_fail()?.detach();
    let (lock, index) = stage::lock_index(repo)?;
    if checkout::refuse_unmerged(&index).is_err() {
        return Ok(false);
    }
    let ours = stage::index_tree_of(repo, &index)?;
    if base == theirs {
        return Ok(true);
    }
    let labels = gix::merge::blob::builtin_driver::text::Labels {
        ancestor: Some("Stash base".into()),
        current: Some(
            if base == ours {
                "Version stash was based on"
            } else {
                "Updated upstream"
            }
            .into(),
        ),
        other: Some("Stashed changes".into()),
    };
    let merge_options = repo.tree_merge_options().or_fail()?;
    let mut outcome = repo
        .merge_trees(base, ours, theirs, labels, merge_options)
        .or_fail()?;
    let how = gix::merge::tree::TreatAsUnresolved::git();
    let conflicted = outcome.has_unresolved_conflicts(how);
    let stages = if conflicted {
        Some(outcome.index(how, None).or_fail()?)
    } else {
        None
    };
    let result = outcome.tree.write().or_fail()?.detach();
    let checked = match checkout::two_way_checked(repo, options, root, ours, result, &index) {
        Ok(checked) => checked,
        Err(e) if e.kind == crate::error::Kind::Failed => return Ok(false),
        Err(e) => return Err(e),
    };
    let moved = checked.apply(repo, root, &index)?;
    let ours_entries = checkout::flatten(repo, ours)?;
    let state = match stages {
        Some(stages) => with_stages(repo, &moved, &stages),
        None => unstage_unless_new(repo, &moved, &ours_entries),
    };
    stage::save_index(repo, lock, state)?;
    Ok(!conflicted)
}

/// The merged index with each conflicted path's stages in place of its stage-0 entry.
fn with_stages(
    repo: &gix::Repository,
    moved: &gix::index::State,
    stages: &gix::index::State,
) -> gix::index::State {
    let unmerged: BTreeSet<BString> = stages
        .entries()
        .iter()
        .filter(|e| e.stage_raw() != 0)
        .map(|e| e.path(stages).to_owned())
        .collect();
    let mut state = gix::index::State::new(repo.object_hash());
    for entry in moved.entries() {
        let path = entry.path(moved);
        if !unmerged.contains(path) {
            state.dangerously_push_entry(entry.stat, entry.id, entry.flags, entry.mode, path);
        }
    }
    for entry in stages.entries().iter().filter(|e| e.stage_raw() != 0) {
        state.dangerously_push_entry(
            Stat::default(),
            entry.id,
            entry.flags,
            entry.mode,
            entry.path(stages),
        );
    }
    state.sort_entries();
    state
}

/// git's unstage_changes_unless_new: each path the merge changed takes back the entry it had
/// before, with no stat data; a path new to the index stays staged. A path the merge removed
/// comes back only where no file or directory of the index stands in its way, as git's
/// `add_index_entry` without `ADD_CACHE_OK_TO_REPLACE` refuses it.
fn unstage_unless_new(
    repo: &gix::Repository,
    moved: &gix::index::State,
    ours: &BTreeMap<BString, Side>,
) -> gix::index::State {
    let mut state = gix::index::State::new(repo.object_hash());
    let mut present: BTreeSet<BString> = BTreeSet::new();
    for entry in moved.entries() {
        let path = entry.path(moved);
        present.insert(path.to_owned());
        match ours.get(path) {
            Some(side) if *side != Side::of(entry) => state.dangerously_push_entry(
                Stat::default(),
                side.id,
                gix::index::entry::Flags::empty(),
                side.mode,
                path,
            ),
            _ => state.dangerously_push_entry(entry.stat, entry.id, entry.flags, entry.mode, path),
        }
    }
    for (path, side) in ours {
        if present.contains(path) || in_the_way(&present, path.as_bstr()) {
            continue;
        }
        present.insert(path.clone());
        state.dangerously_push_entry(
            Stat::default(),
            side.id,
            gix::index::entry::Flags::empty(),
            side.mode,
            path.as_bstr(),
        );
    }
    state.sort_entries();
    state
}

/// Whether `paths` holds a leading directory of `path` as a file, or anything under `path/`.
fn in_the_way(paths: &BTreeSet<BString>, path: &BStr) -> bool {
    let leading = path
        .iter()
        .enumerate()
        .any(|(i, b)| *b == b'/' && paths.contains(path[..i].as_bstr()));
    let mut prefix = path.to_owned();
    prefix.push(b'/');
    let under = paths
        .range(prefix.clone()..)
        .next()
        .is_some_and(|p| p.starts_with(&prefix));
    leading || under
}

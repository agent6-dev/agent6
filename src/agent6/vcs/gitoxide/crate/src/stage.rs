//! The shared index: staging and unstaging paths, commits of what it holds, and trees built
//! from indexes. Each update locks the index, reads it fresh, checks, then writes it once.
//!
//! Gap: gitoxide has no staging, unstaging and write-tree over the shared index; this module goes when it has one (GAPS.md).

use std::collections::BTreeMap;
use std::path::Path;

use gix::ObjectId;
use gix::bstr::{BStr, BString, ByteSlice};
use gix::index::entry::{Flags, Mode, Stat};
use gix::objs::tree::EntryKind;

use crate::checkout::{self, Side, os_path};
use crate::error::{Error, OrFail, Result};
use crate::open::{self, OpenOptions};
use crate::read::Sig;
use crate::write;

/// A literal pathspec: a path and everything under it; `:/`, `.` or empty names the whole tree.
pub struct Spec(BString);

impl Spec {
    pub fn new(text: impl AsRef<[u8]>) -> Spec {
        let text = text.as_ref();
        if text == b":/" || text == b"." {
            return Spec(BString::default());
        }
        let end = text.iter().rposition(|b| *b != b'/').map_or(0, |i| i + 1);
        Spec(text[..end].into())
    }

    pub fn matches(&self, path: &BStr) -> bool {
        let spec = self.0.as_slice();
        spec.is_empty()
            || path == spec
            || (path.starts_with(spec) && path.get(spec.len()) == Some(&b'/'))
    }
}

fn specs<S: AsRef<[u8]>>(texts: &[S]) -> Vec<Spec> {
    texts.iter().map(|t| Spec::new(t)).collect()
}

fn any(specs: &[Spec], path: &BStr) -> bool {
    specs.iter().any(|s| s.matches(path))
}

/// The shared index, locked for an update and read fresh from disk; empty when none exists.
pub fn lock_index(repo: &gix::Repository) -> Result<(gix::lock::File, gix::index::File)> {
    let path = repo.index_path();
    let lock = gix::lock::File::acquire_to_update_resource(
        &path,
        gix::lock::acquire::Fail::Immediately,
        None,
        Default::default(),
    )
    .map_err(|e| {
        Error::failed(format!(
            "Unable to create '{}.lock': {e}; another git process seems to be running",
            path.display()
        ))
    })?;
    let index = if path.exists() {
        repo.open_index().or_fail()?
    } else {
        gix::index::File::from_state(gix::index::State::new(repo.object_hash()), path)
    };
    Ok((lock, index))
}

/// Write `state` as the shared index through its lock.
pub fn save_index(
    repo: &gix::Repository,
    lock: gix::lock::File,
    state: gix::index::State,
) -> Result<()> {
    let file = gix::index::File::from_state(state, repo.index_path());
    let mut out = std::io::BufWriter::new(lock);
    file.write_to(&mut out, Default::default()).or_fail()?;
    let lock = out
        .into_inner()
        .map_err(|e| Error::failed(format!("cannot write the index: {e}")))?;
    lock.commit()
        .map_err(|e| Error::failed(format!("cannot write the index: {}", e.error)))?;
    Ok(())
}

/// An index of `entries`, keeping the stat data of each entry `old` holds unchanged.
pub fn state_of(
    repo: &gix::Repository,
    entries: &BTreeMap<BString, Side>,
    old: &gix::index::State,
) -> gix::index::State {
    let mut state = gix::index::State::new(repo.object_hash());
    for (path, side) in entries {
        let stat = match old.entry_by_path(path.as_bstr()) {
            Some(e) if Side::of(e) == *side => e.stat,
            _ => Stat::default(),
        };
        state.dangerously_push_entry(stat, side.id, Flags::empty(), side.mode, path.as_bstr());
    }
    state.sort_entries();
    state
}

fn kind_of(path: &BStr, mode: Mode) -> Result<EntryKind> {
    Ok(match mode {
        Mode::FILE => EntryKind::Blob,
        Mode::FILE_EXECUTABLE => EntryKind::BlobExecutable,
        Mode::SYMLINK => EntryKind::Link,
        Mode::COMMIT => EntryKind::Commit,
        _ => {
            return Err(Error::failed(format!(
                "'{path}' is a sparse directory entry, which is not supported"
            )));
        }
    })
}

/// The tree of `entries`, written to the object store; each path is validated first.
pub fn write_tree<'a>(
    repo: &gix::Repository,
    entries: impl Iterator<Item = (&'a BStr, Side)>,
) -> Result<ObjectId> {
    let mut editor = repo
        .edit_tree(ObjectId::empty_tree(repo.object_hash()))
        .or_fail()?;
    for (path, side) in entries {
        checkout::validate_path(path, side.mode)?;
        editor
            .upsert(path, kind_of(path, side.mode)?, side.id)
            .or_fail()?;
    }
    Ok(editor.write().or_fail()?.detach())
}

/// `git write-tree`: the tree of the index's entries, intent-to-add ones left out.
pub fn index_tree_of(repo: &gix::Repository, index: &gix::index::State) -> Result<ObjectId> {
    checkout::refuse_unmerged(index)?;
    let entries = index
        .entries()
        .iter()
        .filter(|e| !e.flags.contains(Flags::INTENT_TO_ADD));
    write_tree(repo, entries.map(|e| (e.path(index), Side::of(e))))
}

fn read_index(repo: &gix::Repository) -> Result<gix::index::File> {
    if repo.index_path().exists() {
        repo.open_index().or_fail()
    } else {
        Ok(gix::index::File::from_state(
            gix::index::State::new(repo.object_hash()),
            repo.index_path(),
        ))
    }
}

/// `git write-tree` of the shared index.
pub fn index_tree(repo: &gix::Repository) -> Result<ObjectId> {
    let index = read_index(repo)?;
    index_tree_of(repo, &index)
}

/// The gitlinks the shared index records under `specs`, sorted.
pub fn gitlinks(repo: &gix::Repository, texts: &[BString]) -> Result<Vec<BString>> {
    let index = read_index(repo)?;
    let specs = specs(texts);
    let mut out: Vec<BString> = index
        .entries()
        .iter()
        .filter(|e| e.mode == Mode::COMMIT && any(&specs, e.path(&index)))
        .map(|e| e.path(&index).to_owned())
        .collect();
    out.dedup();
    Ok(out)
}

/// The commit a nested repository's HEAD names, read with gix (nothing runs).
fn nested_head(root: &Path, rela: &BStr, options: &OpenOptions) -> Option<ObjectId> {
    let nested = crate::open::open_here(&root.join(os_path(rela)), options).ok()?;
    nested.head_id().ok().map(|id| id.detach())
}

/// The working-tree file at `rela` as an index entry, its blob written to the store; None
/// when nothing is there. `prior` is the entry it replaces, for an unchanged blob and, when
/// the file system has no executable bit, the mode.
pub fn entry_from_disk(
    repo: &gix::Repository,
    pipeline: &mut gix::filter::Pipeline<'_>,
    root: &Path,
    rela: &BStr,
    index: &gix::index::State,
    executable_bit: bool,
    prior: Option<Side>,
) -> Result<Option<(Side, Stat)>> {
    use std::os::unix::ffi::OsStrExt;
    use std::os::unix::fs::PermissionsExt;
    let path = root.join(os_path(rela));
    let meta = match path.symlink_metadata() {
        Ok(m) => m,
        Err(e)
            if matches!(
                e.kind(),
                std::io::ErrorKind::NotFound | std::io::ErrorKind::NotADirectory
            ) =>
        {
            return Ok(None);
        }
        Err(e) => return Err(crate::error::from_any(e)),
    };
    let stat = Stat::from_fs(&gix::index::fs::Metadata::from_path_no_follow(&path).or_fail()?)
        .or_fail()?;
    // A partial clone's index names blobs its store may lack: git writes each one it hashes.
    let write = |id| prior.map(|p| p.id) != Some(id) || !repo.has_object(id);
    let side = if meta.file_type().is_symlink() {
        let target = std::fs::read_link(&path).or_fail()?;
        let id = checkout::hash_blob(repo, target.as_os_str().as_bytes())?;
        if write(id) {
            repo.write_blob(target.as_os_str().as_bytes()).or_fail()?;
        }
        Side {
            mode: Mode::SYMLINK,
            id,
        }
    } else if meta.is_file() {
        let file = checkout::open_no_follow(&path)?;
        let id = checkout::file_blob(repo, pipeline, index, file, rela, write)?;
        let exec = if executable_bit {
            meta.permissions().mode() & 0o100 != 0
        } else {
            prior.is_some_and(|p| p.mode == Mode::FILE_EXECUTABLE)
        };
        Side {
            mode: if exec {
                Mode::FILE_EXECUTABLE
            } else {
                Mode::FILE
            },
            id,
        }
    } else if meta.is_dir() {
        return Ok(None);
    } else {
        return Err(Error::failed(format!(
            "{rela}: can only add regular files, symbolic links or git-directories"
        )));
    };
    Ok(Some((side, stat)))
}

/// `git add [-A] -- <specs>` into `index` (`git add -u` without `untracked`), with `exclude`
/// left as the index has them: tracked files under the specs updated or removed, untracked
/// ones added unless ignored, and each nested repository recorded at its HEAD, which is read
/// and never run.
pub fn stage_into(
    repo: &gix::Repository,
    root: &Path,
    options: &OpenOptions,
    index: &mut gix::index::File,
    texts: &[BString],
    exclude: &[BString],
    untracked: bool,
) -> Result<()> {
    if texts.is_empty() {
        return Ok(());
    }
    let specs = specs(texts);
    let exclude = self::specs(exclude);
    let wanted = |path: &BStr| any(&specs, path) && !any(&exclude, path);
    let executable_bit = repo
        .checkout_options(Default::default())
        .or_fail()?
        .fs
        .executable_bit;
    let (mut pipeline, _) = repo.filter_pipeline(None).or_fail()?;
    let mut matched = vec![false; specs.len()];
    let mark = |matched: &mut Vec<bool>, path: &BStr| {
        for (i, s) in specs.iter().enumerate() {
            if s.matches(path) {
                matched[i] = true;
            }
        }
    };
    // path -> the new entry, or None to remove every stage of it.
    let mut changes: BTreeMap<BString, Option<(Side, Stat)>> = BTreeMap::new();
    for entry in index.entries() {
        let path = entry.path(index);
        if !any(&specs, path) {
            continue;
        }
        mark(&mut matched, path);
        // git's add reads files through diff-files, which passes over skip-worktree entries.
        if any(&exclude, path) || entry.flags.contains(Flags::SKIP_WORKTREE) {
            continue;
        }
        let prior = Side::of(entry);
        let change = if entry.mode == Mode::COMMIT {
            // `update-index --add --remove`: a missing directory drops the gitlink; one with
            // no HEAD to read leaves it as it is.
            match root.join(os_path(path)).symlink_metadata() {
                Err(_) => None,
                Ok(_) => match nested_head(root, path, options) {
                    Some(id) => Some((
                        Side {
                            mode: Mode::COMMIT,
                            id,
                        },
                        entry.stat,
                    )),
                    None => continue,
                },
            }
        } else {
            entry_from_disk(
                repo,
                &mut pipeline,
                root,
                path,
                index,
                executable_bit,
                Some(prior),
            )?
        };
        changes.insert(path.to_owned(), change);
    }

    // Untracked files, ignore rules applying; nested repositories as gitlinks.
    let walk = repo
        .dirwalk_options()
        .or_fail()?
        .emit_untracked(gix::dir::walk::EmissionMode::Matching)
        .emit_ignored(None)
        .recurse_repositories(false);
    let patterns: Vec<BString> = if specs.iter().any(|s| s.0.is_empty()) {
        Vec::new()
    } else {
        specs
            .iter()
            .map(|s| {
                [b":(top,literal)".as_slice(), s.0.as_slice()]
                    .concat()
                    .into()
            })
            .collect()
    };
    let mut collect = gix::dir::walk::delegate::Collect::default();
    if untracked {
        open::dirwalk(repo, options, index, &patterns, walk, &mut collect)?;
    }
    for (entry, _) in collect.into_entries_by_path() {
        let path = entry.rela_path.as_bstr();
        // gix's walk reports a skip-worktree gitlink's directory as untracked; the index holds it.
        if entry.status != gix::dir::entry::Status::Untracked
            || !wanted(path)
            || index.entry_by_path(path).is_some()
        {
            continue;
        }
        let change = match entry.disk_kind {
            Some(gix::dir::entry::Kind::Repository) => match nested_head(root, path, options) {
                Some(id) => Some((
                    Side {
                        mode: Mode::COMMIT,
                        id,
                    },
                    Stat::default(),
                )),
                None => {
                    return Err(Error::failed(format!(
                        "'{path}/' does not have a commit checked out"
                    )));
                }
            },
            Some(gix::dir::entry::Kind::File | gix::dir::entry::Kind::Symlink) => {
                entry_from_disk(repo, &mut pipeline, root, path, index, executable_bit, None)?
            }
            _ => continue,
        };
        if change.is_some() {
            mark(&mut matched, path);
            changes.insert(path.to_owned(), change);
        }
    }

    // A spec that matched nothing: git dies when nothing is there, names it when it is ignored.
    let mut excludes = open::excludes(repo, options, index)?;
    let mut ignored = Vec::new();
    for ((spec, text), seen) in specs.iter().zip(texts).zip(&matched) {
        if *seen || spec.0.is_empty() || any(&exclude, spec.0.as_bstr()) {
            continue;
        }
        let Ok(meta) = root.join(os_path(spec.0.as_bstr())).symlink_metadata() else {
            return Err(Error::no_answer(format!(
                "pathspec '{text}' did not match any files"
            )));
        };
        let mode = if meta.is_dir() { Mode::DIR } else { Mode::FILE };
        if excludes
            .at_entry(spec.0.as_bstr(), Some(mode))
            .or_fail()?
            .is_excluded()
        {
            ignored.push(spec.0.to_string());
        }
    }
    if !ignored.is_empty() {
        return Err(Error::failed(format!(
            "The following paths are ignored by one of your .gitignore files: {}",
            ignored.join(", ")
        )));
    }

    let mut state = gix::index::State::new(repo.object_hash());
    for entry in index.entries() {
        let path = entry.path(index);
        if !changes.contains_key(path) {
            state.dangerously_push_entry(entry.stat, entry.id, entry.flags, entry.mode, path);
        }
    }
    for (path, change) in &changes {
        if let Some((side, stat)) = change {
            checkout::validate_path(path.as_bstr(), side.mode)?;
            let flags = match index.entry_by_path(path.as_bstr()) {
                Some(e) if Side::of(e) == *side => e.flags,
                _ => Flags::empty(),
            };
            state.dangerously_push_entry(*stat, side.id, flags, side.mode, path.as_bstr());
        }
    }
    state.sort_entries();
    let paths: Vec<&BStr> = state.entries().iter().map(|e| e.path(&state)).collect();
    checkout::refuse_file_and_dir(paths.iter().copied())?;
    **index = state;
    Ok(())
}

/// `git add` of `specs` into the shared index (see [`stage_into`]).
pub fn add_to_index(
    repo: &gix::Repository,
    root: &Path,
    options: &OpenOptions,
    texts: &[BString],
    exclude: &[BString],
    flags: &[String],
) -> Result<()> {
    if let Some(flag) = flags.iter().find(|f| !matches!(f.as_str(), "-A" | "--all")) {
        return Err(Error::failed(format!(
            "add: the flag {flag} is not supported"
        )));
    }
    if texts.is_empty() {
        return Ok(());
    }
    let (lock, mut index) = lock_index(repo)?;
    stage_into(repo, root, options, &mut index, texts, exclude, true)?;
    save_index(repo, lock, index.into_parts().0)
}

fn head_entries(repo: &gix::Repository) -> Result<BTreeMap<BString, Side>> {
    match checkout::head_commit(repo)? {
        Some(commit) => checkout::flatten(repo, checkout::commit_tree(repo, commit)?),
        None => Ok(BTreeMap::new()),
    }
}

/// HEAD's entries; NoAnswer while HEAD has no commit, as git's `restore` reports it.
fn head_entries_or_refuse(repo: &gix::Repository) -> Result<BTreeMap<BString, Side>> {
    match checkout::head_commit(repo)? {
        Some(commit) => checkout::flatten(repo, checkout::commit_tree(repo, commit)?),
        None => Err(Error::no_answer("could not resolve 'HEAD'")),
    }
}

/// Replace the entries under `specs` with `source`'s; a spec that matches neither side is
/// NoAnswer, as git's `restore --staged` reports it.
fn take_paths(
    texts: &[BString],
    entries: &mut BTreeMap<BString, Side>,
    source: &BTreeMap<BString, Side>,
) -> Result<()> {
    let specs = specs(texts);
    for (spec, text) in specs.iter().zip(texts) {
        if !entries
            .keys()
            .chain(source.keys())
            .any(|p| spec.matches(p.as_bstr()))
        {
            return Err(Error::no_answer(format!(
                "pathspec '{text}' did not match any file(s) known to git"
            )));
        }
    }
    entries.retain(|p, _| !any(&specs, p.as_bstr()));
    entries.extend(
        source
            .iter()
            .filter(|(p, _)| any(&specs, p.as_bstr()))
            .map(|(p, s)| (p.clone(), *s)),
    );
    Ok(())
}

/// `git restore --staged -- <paths>`: index entries reset from HEAD, removed where HEAD has
/// none; the working tree stays.
pub fn unstage_paths(repo: &gix::Repository, texts: &[BString]) -> Result<()> {
    let head = head_entries_or_refuse(repo)?;
    let (lock, index) = lock_index(repo)?;
    let specs = specs(texts);
    let mut entries = BTreeMap::new();
    for spec in texts {
        let spec = Spec::new(spec);
        let in_index = index.entries().iter().any(|e| spec.matches(e.path(&index)));
        if !in_index && !head.keys().any(|p| spec.matches(p.as_bstr())) {
            return Err(Error::no_answer(format!(
                "pathspec '{}' did not match any file(s) known to git",
                spec.0
            )));
        }
    }
    let mut state = gix::index::State::new(repo.object_hash());
    for entry in index.entries() {
        let path = entry.path(&index);
        if !any(&specs, path) {
            state.dangerously_push_entry(entry.stat, entry.id, entry.flags, entry.mode, path);
        }
    }
    entries.extend(
        head.iter()
            .filter(|(p, _)| any(&specs, p.as_bstr()))
            .map(|(p, s)| (p.clone(), *s)),
    );
    for (path, side) in &entries {
        let (stat, flags) = match index.entry_by_path(path.as_bstr()) {
            Some(e) if Side::of(e) == *side => (e.stat, e.flags),
            _ => (Stat::default(), Flags::empty()),
        };
        state.dangerously_push_entry(stat, side.id, flags, side.mode, path.as_bstr());
    }
    state.sort_entries();
    save_index(repo, lock, state)
}

/// `git restore --staged --source=<rev> -- <paths>` into an index of `tree`, then
/// `git write-tree`: `tree` with the paths taken from `rev`, those `rev` lacks dropped.
pub fn tree_with_paths_from(
    repo: &gix::Repository,
    tree: &BStr,
    rev: &BStr,
    texts: &[BString],
) -> Result<ObjectId> {
    let mut entries = checkout::flatten(repo, checkout::tree_of(repo, tree)?)?;
    if !texts.is_empty() {
        let source = checkout::flatten(repo, checkout::tree_of(repo, rev)?)?;
        take_paths(texts, &mut entries, &source)?;
    }
    write_tree(repo, entries.iter().map(|(p, s)| (p.as_bstr(), *s)))
}

/// `tree` with each of `paths` taken from the working tree as `git add` stages it (dropped where
/// no file stands, or where the index lacks it and an ignore rule matches it; a nested
/// repository at the commit its HEAD names), every other entry kept: what agent6's review
/// stages into a temp index of `tree` for the paths it selects.
pub fn tree_with_worktree_paths(
    repo: &gix::Repository,
    root: &Path,
    options: &OpenOptions,
    tree: &BStr,
    texts: &[BString],
) -> Result<ObjectId> {
    let mut entries = checkout::flatten(repo, checkout::tree_of(repo, tree)?)?;
    let index = read_index(repo)?;
    let (mut pipeline, _) = repo.filter_pipeline(None).or_fail()?;
    let executable_bit = repo
        .checkout_options(Default::default())
        .or_fail()?
        .fs
        .executable_bit;
    let mut excludes = open::excludes(repo, options, &index)?;
    for text in texts {
        let rela = text.as_bstr();
        checkout::validate_path(rela, Mode::FILE)?;
        let prior = entries.get(rela).copied();
        let nested = root
            .join(os_path(rela))
            .join(".git")
            .symlink_metadata()
            .is_ok();
        let ignored = index.entry_by_path(rela).is_none()
            && excludes
                .at_entry(rela, Some(Mode::FILE))
                .or_fail()?
                .is_excluded();
        let taken = if ignored || checkout::under_link(root, rela) {
            None
        } else if nested || prior.is_some_and(|p| p.mode == Mode::COMMIT) {
            nested_head(root, rela, options)
                .map(|id| Side {
                    mode: Mode::COMMIT,
                    id,
                })
                .or(prior)
        } else {
            entry_from_disk(
                repo,
                &mut pipeline,
                root,
                rela,
                &index,
                executable_bit,
                prior,
            )?
            .map(|(side, _)| side)
        };
        match taken {
            Some(side) => entries.insert(rela.to_owned(), side),
            None => entries.remove(rela),
        };
    }
    write_tree(repo, entries.iter().map(|(p, s)| (p.as_bstr(), *s)))
}

/// git's message cleanup for `-m`: trailing whitespace and leading and trailing blank lines
/// go, runs of blank lines become one, and the message ends in a newline.
pub fn clean_message(message: &BStr) -> BString {
    let mut out = BString::default();
    let mut blank = false;
    for line in message.split(|b| *b == b'\n') {
        let end = line
            .iter()
            .rposition(|b| !matches!(b, b' ' | b'\t' | b'\r'))
            .map_or(0, |i| i + 1);
        let line = &line[..end];
        if line.is_empty() {
            blank = true;
            continue;
        }
        if blank && !out.is_empty() {
            out.push(b'\n');
        }
        blank = false;
        out.extend_from_slice(line);
        out.push(b'\n');
    }
    out
}

/// The ref a commit moves (HEAD's branch, or HEAD when detached) and its commit, if any.
fn commit_target(repo: &gix::Repository) -> Result<(BString, Option<ObjectId>)> {
    let head = repo.head().or_fail()?;
    let name = head
        .referent_name()
        .map_or_else(|| "HEAD".into(), |n| n.as_bstr().to_owned());
    Ok((name, head.id().map(|id| id.detach())))
}

fn cleaned(message: &BStr) -> Result<BString> {
    let message = clean_message(message);
    if message.is_empty() {
        return Err(Error::failed(
            "Aborting commit due to empty commit message.",
        ));
    }
    Ok(message)
}

fn commit_on_head(
    repo: &gix::Repository,
    message: &BStr,
    tree: ObjectId,
    people: People,
) -> Result<ObjectId> {
    let (name, head) = commit_target(repo)?;
    let parents: Vec<ObjectId> = head.into_iter().collect();
    write::commit_and_move(
        repo,
        name.as_bstr(),
        message,
        tree,
        &parents,
        head,
        (people.0.as_ref(), people.1.as_ref()),
    )
}

/// A commit's author and committer; None is the opened identity, dated now.
pub type People = (Option<Sig>, Option<Sig>);

fn base_tree(repo: &gix::Repository) -> Result<ObjectId> {
    match checkout::head_commit(repo)? {
        Some(commit) => checkout::commit_tree(repo, commit),
        None => Ok(ObjectId::empty_tree(repo.object_hash())),
    }
}

/// `git commit` of the shared index on HEAD; refused when it holds nothing HEAD lacks.
pub fn commit_index(repo: &gix::Repository, message: &BStr, people: People) -> Result<ObjectId> {
    let (_lock, index) = lock_index(repo)?;
    let tree = index_tree_of(repo, &index)?;
    if tree == base_tree(repo)? {
        return Err(Error::failed("nothing is staged"));
    }
    commit_on_head(repo, cleaned(message)?.as_bstr(), tree, people)
}

/// `git add -- <paths>`, then `git commit -- <paths>`: only those paths are committed, other
/// staged changes stay staged. Refused, with nothing written, when the paths hold no change.
pub fn commit_paths(
    repo: &gix::Repository,
    root: &Path,
    options: &OpenOptions,
    message: &BStr,
    texts: &[BString],
    people: People,
) -> Result<ObjectId> {
    if texts.is_empty() {
        return Err(Error::failed("commit_paths requires at least one path"));
    }
    let message = cleaned(message)?;
    let (lock, mut index) = lock_index(repo)?;
    stage_into(repo, root, options, &mut index, texts, &[], true)?;
    let mut entries = head_entries(repo)?;
    let staged: BTreeMap<BString, Side> = index
        .entries()
        .iter()
        .filter(|e| e.stage_raw() == 0 && !e.flags.contains(Flags::INTENT_TO_ADD))
        .map(|e| (e.path(&index).to_owned(), Side::of(e)))
        .collect();
    let specs = specs(texts);
    let before: Vec<_> = entries
        .iter()
        .filter(|(p, _)| any(&specs, p.as_bstr()))
        .collect();
    let after: Vec<_> = staged
        .iter()
        .filter(|(p, _)| any(&specs, p.as_bstr()))
        .collect();
    if before == after {
        return Err(Error::failed("nothing to commit: the paths hold no change"));
    }
    take_paths(texts, &mut entries, &staged)?;
    let tree = write_tree(repo, entries.iter().map(|(p, s)| (p.as_bstr(), *s)))?;
    save_index(repo, lock, index.into_parts().0)?;
    commit_on_head(repo, message.as_bstr(), tree, people)
}

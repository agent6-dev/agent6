//! Status and the working tree as a tree, both from an index whose flags are cleared in memory.
//!
//! The assume-unchanged bit makes a reader skip a file, and so does skip-worktree; both live
//! in a file a command can write. agent6's readers look at every file the index lists: the
//! index is loaded, assume-unchanged is cleared everywhere and skip-worktree wherever the file
//! is present, as git does for a present file. Nothing is written back.

use std::collections::BTreeMap;

use gix::ObjectId;
use gix::bstr::{BStr, BString, ByteSlice};
use gix::index::entry::{Flags, Mode};
use gix::status::Item;
use gix::status::index_worktree::Item as WtItem;

use crate::checkout::os_path;
use crate::error::{OrFail, Result};
use crate::open::{self, OpenOptions};

/// The index as agent6 reads it: flags that hide files cleared, in memory.
pub fn index_for_reading(
    repo: &gix::Repository,
    checkout: &std::path::Path,
) -> Result<gix::index::File> {
    let mut index = match repo.try_index().or_fail()? {
        Some(shared) => (**shared).clone(),
        None => gix::index::File::from_state(
            gix::index::State::new(repo.object_hash()),
            repo.index_path(),
        ),
    };
    let present: Vec<bool> = index
        .entries()
        .iter()
        .map(|e| {
            checkout
                .join(os_path(e.path(&index)))
                .symlink_metadata()
                .is_ok()
        })
        .collect();
    for (entry, here) in index.entries_mut().iter_mut().zip(present) {
        entry.flags.remove(Flags::ASSUME_VALID);
        if here {
            entry.flags.remove(Flags::SKIP_WORKTREE);
        }
    }
    Ok(index)
}

/// One porcelain v1 row: X (HEAD to index), Y (index to working tree), path, original path.
pub type Row = (char, char, BString, Option<BString>);

/// `git status --porcelain=v1 --untracked-files=all --ignore-submodules=dirty
/// [--ignored=matching]`: an ignored or untracked directory (a nested repository) ends in `/`;
/// a nested repository counts as changed only when its HEAD moved, and nothing runs there.
/// Untracked and ignored files come from [`open::dirwalk`], so the request's excludes apply.
pub fn status(
    repo: &gix::Repository,
    options: &OpenOptions,
    checkout: &std::path::Path,
    ignored: bool,
) -> Result<Vec<Row>> {
    let index = index_for_reading(repo, checkout)?;
    let platform = repo
        .status(gix::progress::Discard)
        .or_fail()?
        .index(gix::worktree::IndexPersistedOrInMemory::InMemory(
            index.clone(),
        ))
        .untracked_files(gix::status::UntrackedFiles::None)
        .index_worktree_rewrites(None)
        .index_worktree_submodules(gix::status::Submodule::Given {
            ignore: gix::submodule::config::Ignore::Dirty,
            check_dirty: false,
        })
        .tree_index_track_renames(gix::status::tree_index::TrackRenames::Given(
            gix::diff::Rewrites::default(),
        ));
    let mut rows: BTreeMap<BString, (char, char, Option<BString>)> = BTreeMap::new();
    for item in platform.into_iter(None).or_fail()? {
        match item.or_fail()? {
            Item::TreeIndex(change) => {
                use gix::diff::index::ChangeRef;
                let (x, path, orig) = match &change {
                    ChangeRef::Addition { location, .. } => {
                        ('A', location.clone().into_owned(), None)
                    }
                    ChangeRef::Deletion { location, .. } => {
                        ('D', location.clone().into_owned(), None)
                    }
                    ChangeRef::Modification { location, .. } => {
                        ('M', location.clone().into_owned(), None)
                    }
                    ChangeRef::Rewrite {
                        source_location,
                        location,
                        ..
                    } => (
                        'R',
                        location.clone().into_owned(),
                        Some(source_location.clone().into_owned()),
                    ),
                };
                let row = rows.entry(path).or_insert((' ', ' ', None));
                row.0 = x;
                row.2 = orig;
            }
            Item::IndexWorktree(WtItem::Modification {
                rela_path, status, ..
            }) => {
                use gix::status::plumbing::index_as_worktree::{Change, EntryStatus};
                let y = match status {
                    EntryStatus::Conflict { .. } => 'U',
                    EntryStatus::Change(Change::Removed) => 'D',
                    EntryStatus::Change(Change::Type { .. }) => 'T',
                    EntryStatus::Change(_) => 'M',
                    EntryStatus::NeedsUpdate(_) | EntryStatus::IntentToAdd => continue,
                };
                let row = rows.entry(rela_path.clone()).or_insert((' ', ' ', None));
                row.1 = y;
                if y == 'U' {
                    row.0 = 'U';
                }
            }
            Item::IndexWorktree(WtItem::DirectoryContents { .. } | WtItem::Rewrite { .. }) => {}
        }
    }
    let emission = gix::dir::walk::EmissionMode::Matching;
    let walk = repo
        .dirwalk_options()
        .or_fail()?
        .emit_untracked(emission)
        .emit_ignored(ignored.then_some(emission));
    let mut collect = gix::dir::walk::delegate::Collect::default();
    open::dirwalk(repo, options, &index, &[], walk, &mut collect)?;
    for (entry, _) in collect.into_entries_by_path() {
        use gix::dir::entry::{Kind, Status};
        let code = match entry.status {
            Status::Untracked => '?',
            Status::Ignored(_) => '!',
            _ => continue,
        };
        let mut path = entry.rela_path;
        if matches!(entry.disk_kind, Some(Kind::Directory | Kind::Repository)) {
            path.push(b'/');
        }
        rows.insert(path, (code, code, None));
    }
    Ok(rows
        .into_iter()
        .map(|(path, (x, y, orig))| (x, y, path, orig))
        .collect())
}

/// The status of the nested repository at `rel` below the checkout, opened as every
/// repository here is: its porcelain rows, and the gitlinks its own index records.
pub fn submodule_status(
    root: &std::path::Path,
    options: &OpenOptions,
    rel: &BStr,
) -> Result<(Vec<Row>, Vec<BString>)> {
    let dir = root.join(os_path(rel));
    let nested = crate::open::open_here(&dir, options)?;
    let rows = status(&nested, options, &dir, false)?;
    let index = nested.index_or_empty().or_fail()?;
    let links = index
        .entries()
        .iter()
        .filter(|e| e.mode == Mode::COMMIT)
        .map(|e| e.path(&index).to_owned())
        .collect();
    Ok((rows, links))
}

/// `git check-ignore` without `--no-index`, inverted: the `paths` no ignore rule matches, in
/// their order; a path the index tracks is never ignored.
pub fn unignored(
    repo: &gix::Repository,
    options: &OpenOptions,
    checkout: &std::path::Path,
    paths: &[BString],
) -> Result<Vec<BString>> {
    let index = repo.index_or_empty().or_fail()?;
    let mut excludes = open::excludes(repo, options, &index)?;
    let mut out = Vec::new();
    for path in paths {
        let end = path.iter().rposition(|b| *b != b'/').map_or(0, |i| i + 1);
        let rela: &BStr = path[..end].as_bstr();
        let tracked = index.entry_by_path(rela).is_some();
        let dir = checkout
            .join(os_path(rela))
            .symlink_metadata()
            .is_ok_and(|m| m.is_dir());
        if tracked
            || !excludes
                .at_entry(rela, Some(if dir { Mode::DIR } else { Mode::FILE }))
                .or_fail()?
                .is_excluded()
        {
            out.push(path.clone());
        }
    }
    Ok(out)
}

/// Where a working-tree tree starts.
pub enum Seed {
    /// A tree, or the empty tree.
    Tree(Option<ObjectId>),
    /// The shared index, as `git diff <rev>` reads it: a conflicted path at its stage 2.
    Index,
}

/// The shared index for a diff against the working tree: hiding flags cleared, each conflicted
/// path at its "ours" stage made stage 0 (one with none left out), so the file is read.
fn index_for_diff(repo: &gix::Repository, checkout: &std::path::Path) -> Result<gix::index::File> {
    let mut index = index_for_reading(repo, checkout)?;
    index.remove_entries(|_, _, e| matches!(e.stage_raw(), 1 | 3));
    for entry in index.entries_mut() {
        entry.flags.remove(Flags::STAGE_MASK);
    }
    Ok(index)
}

/// The working tree as a tree, as `git add -A` (`-u` without `untracked`) into a temp index
/// filled from `seed` builds it: every file hashed from disk (no stat data is trusted), each
/// nested repository at the commit its HEAD names, `exclude` left as the seed has it.
/// Objects go to `repo`.
pub fn worktree_tree(
    repo: &gix::Repository,
    checkout: &std::path::Path,
    options: &OpenOptions,
    seed: Seed,
    exclude: &[BString],
    untracked: bool,
) -> Result<ObjectId> {
    let mut index = match seed {
        Seed::Tree(Some(tree)) => repo.index_from_tree(&tree).or_fail()?,
        Seed::Tree(None) => gix::index::File::from_state(
            gix::index::State::new(repo.object_hash()),
            repo.index_path(),
        ),
        Seed::Index => index_for_diff(repo, checkout)?,
    };
    // A skip-worktree entry whose file is absent reads as the index has it, as git's diff does.
    let mut exclude = exclude.to_vec();
    exclude.extend(
        index
            .entries()
            .iter()
            .filter(|e| e.flags.contains(Flags::SKIP_WORKTREE))
            .map(|e| e.path(&index).to_owned()),
    );
    crate::stage::stage_into(
        repo,
        checkout,
        options,
        &mut index,
        &[":/".into()],
        &exclude,
        untracked,
    )?;
    crate::stage::index_tree_of(repo, &index)
}

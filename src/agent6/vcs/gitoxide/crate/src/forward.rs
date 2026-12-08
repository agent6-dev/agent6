//! agent6's `_bring_index_forward`: after a branch checked out somewhere moved from `old` to
//! `new` by ref alone, that checkout's index and files follow wherever they still hold `old`.
//!
//! Each path the move changed takes its new entry in the index only where the index still
//! holds the old one, and its new content on disk only where the file still holds the old
//! content (one checked two-way move, skipped whole when git would refuse it). Links and
//! gitlinks move in the index only. The operator's own staged or edited content stays.

use std::collections::BTreeMap;
use std::path::Path;

use gix::ObjectId;
use gix::bstr::{BStr, BString, ByteSlice};
use gix::index::entry::{Flags, Mode, Stat};

use crate::checkout::{self, Side};
use crate::diff;
use crate::error::Result;
use crate::open::OpenOptions;
use crate::read;
use crate::stage;

/// One side of a change: its entry, None where the tree has none.
fn side(mode: u32, id: ObjectId) -> Option<Side> {
    let mode = match mode {
        0 => return None,
        0o100755 => Mode::FILE_EXECUTABLE,
        0o120000 => Mode::SYMLINK,
        0o160000 => Mode::COMMIT,
        _ => Mode::FILE,
    };
    Some(Side { mode, id })
}

/// What the index holds at a path: its stage-0 entry, or that it holds only conflict stages.
enum Held {
    Entry(Side),
    Unmerged,
}

/// Move the files that still hold `olds` to `news`; the paths that lack their new content after.
fn files_forward(
    repo: &gix::Repository,
    options: &OpenOptions,
    root: &Path,
    index: &gix::index::State,
    old_tree: ObjectId,
    olds: &BTreeMap<BString, Option<Side>>,
    news: &BTreeMap<BString, Option<Side>>,
) -> Result<Vec<BString>> {
    let behind = checkout::lacking(repo, options, root, index, news)?;
    let stale: BTreeMap<BString, Option<Side>> =
        behind.iter().map(|p| (p.clone(), olds[p])).collect();
    let still_old = checkout::lacking(repo, options, root, index, &stale)?;
    let moving: Vec<&BString> = behind.iter().filter(|p| !still_old.contains(*p)).collect();
    if moving.is_empty() {
        return Ok(news
            .keys()
            .filter(|p| behind.contains(*p))
            .cloned()
            .collect());
    }
    let mut target = checkout::flatten(repo, old_tree)?;
    for path in moving {
        match news[path] {
            Some(side) => target.insert(path.clone(), side),
            None => target.remove(path),
        };
    }
    let to = stage::write_tree(repo, target.iter().map(|(p, s)| (p.as_bstr(), *s)))?;
    let from_index = stage::state_of(
        repo,
        &checkout::flatten(repo, old_tree)?,
        &gix::index::State::new(repo.object_hash()),
    );
    // git refuses the whole move when one path would lose local content; nothing moves then.
    let _ = checkout::two_way(repo, options, root, old_tree, to, &from_index);
    let behind = checkout::lacking(repo, options, root, index, news)?;
    Ok(news
        .keys()
        .filter(|p| behind.contains(*p))
        .cloned()
        .collect())
}

/// Bring the checkout at `root` forward from commit `old` to `new`; returns the changed paths
/// that do not hold `new`'s content afterwards (links and gitlinks never named).
pub fn bring_forward(
    repo: &gix::Repository,
    options: &OpenOptions,
    root: &Path,
    old: &BStr,
    new: &BStr,
) -> Result<Vec<BString>> {
    let old_tree = checkout::commit_tree(repo, read::resolve_commit(repo, old)?)?;
    let new_tree = checkout::commit_tree(repo, read::resolve_commit(repo, new)?)?;
    let changes = diff::changes(repo, old_tree, new_tree, false)?;
    let (lock, index) = stage::lock_index(repo)?;
    let mut held: BTreeMap<BString, Held> = BTreeMap::new();
    for entry in index.entries() {
        let path = entry.path(&index).to_owned();
        if entry.stage_raw() == 0 {
            held.insert(path, Held::Entry(Side::of(entry)));
        } else {
            held.entry(path).or_insert(Held::Unmerged);
        }
    }
    let mut updates: BTreeMap<BString, Option<Side>> = BTreeMap::new();
    let (mut olds, mut news) = (BTreeMap::new(), BTreeMap::new());
    for change in &changes {
        let (before, after) = (
            side(change.old_mode, change.old_id),
            side(change.mode, change.id),
        );
        let untouched = match held.get(&change.path) {
            None => before.is_none(),
            Some(Held::Entry(entry)) => Some(*entry) == before,
            Some(Held::Unmerged) => false,
        };
        if untouched {
            updates.insert(change.path.clone(), after);
        }
        let plain =
            |s: Option<Side>| s.is_none_or(|s| !matches!(s.mode, Mode::SYMLINK | Mode::COMMIT));
        if plain(before) && plain(after) {
            olds.insert(change.path.clone(), before);
            news.insert(change.path.clone(), after);
        }
    }
    let left = files_forward(repo, options, root, &index, old_tree, &olds, &news)
        .unwrap_or_else(|_| news.keys().cloned().collect());
    if !updates.is_empty() {
        let mut state = index.into_parts().0;
        state.remove_entries(|_, path, _| updates.contains_key(path));
        for (path, after) in &updates {
            if let Some(side) = after {
                state.dangerously_push_entry(
                    Stat::default(),
                    side.id,
                    Flags::empty(),
                    side.mode,
                    path.as_bstr(),
                );
            }
        }
        state.sort_entries();
        stage::save_index(repo, lock, state)?;
    }
    Ok(left)
}

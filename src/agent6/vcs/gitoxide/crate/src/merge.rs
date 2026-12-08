//! Tree merges as `git merge-tree --write-tree --name-only` makes them.

use gix::ObjectId;
use gix::bstr::{BStr, BString};
use gix::merge::tree::{Resolution, ResolutionFailure, TreatAsUnresolved};

use crate::checkout::{commit_tree, tree_of};
use crate::error::{OrFail, Result};
use crate::read::resolve_commit;

/// git's name for a conflict, as its `CONFLICT (<name>)` line prints it.
fn kind_name(failure: &ResolutionFailure) -> &'static str {
    use ResolutionFailure as F;
    match failure {
        F::OursModifiedTheirsDeleted => "modify/delete",
        F::OursDeletedTheirsRenamed => "rename/delete",
        F::OursRenamedTheirsRenamedDifferently { .. }
        | F::OursRenamedTheirsRenamedToSameLocation => "rename/rename",
        F::OursAddedTheirsAddedTypeMismatch { .. } => "add/add",
        F::OursModifiedTheirsRenamedTypeMismatch => "rename/modify",
        F::OursModifiedTheirsDirectoryThenOursRenamed { .. } => "file/directory",
        F::OursDirectoryTheirsNonDirectoryTheirsRenamed { .. } => "directory/file",
        F::SubmoduleMerge | F::SubmoduleAddAdd => "submodule",
        F::DistinctTypes { .. } => "distinct types",
        F::DirectoryRename { .. } => "file location",
        F::DirectoryRenameSplit { .. } => "directory rename split",
        F::DirectoryRenameBlocked { .. } | F::DirectoryRenameCollision { .. } => {
            "implicit dir rename"
        }
        F::ModeConflict { .. } => "content",
        F::Unknown => "tree",
    }
}

/// One merge's result: the tree, whether a conflict stays unresolved, the conflicted paths
/// and one `CONFLICT (...)` line per conflict.
pub type Merged = (ObjectId, bool, Vec<BString>, Vec<BString>);

/// `git merge-tree --write-tree --name-only [--merge-base=<base>] <ours> <theirs>`: a text
/// conflict keeps both sides between markers labelled with the revisions as given.
pub fn merge_tree(
    repo: &gix::Repository,
    ours: &BStr,
    theirs: &BStr,
    base: Option<&BStr>,
) -> Result<Merged> {
    let (ours_id, theirs_id) = (resolve_commit(repo, ours)?, resolve_commit(repo, theirs)?);
    let labels = gix::merge::blob::builtin_driver::text::Labels {
        ancestor: None,
        current: Some(ours),
        other: Some(theirs),
    };
    let options = repo.tree_merge_options().or_fail()?;
    let mut outcome = match base {
        Some(base) => {
            let (base, ours, theirs) = (
                tree_of(repo, base)?,
                commit_tree(repo, ours_id)?,
                commit_tree(repo, theirs_id)?,
            );
            repo.merge_trees(base, ours, theirs, labels, options)
                .or_fail()?
        }
        None => {
            repo.merge_commits(ours_id, theirs_id, labels, options.into())
                .or_fail()?
                .tree_merge
        }
    };
    let how = TreatAsUnresolved::git();
    let mut paths: Vec<BString> = Vec::new();
    let mut notes = Vec::new();
    for conflict in outcome.conflicts.iter().filter(|c| c.is_unresolved(how)) {
        let (ours, theirs) = (&conflict.ours, &conflict.theirs);
        let location = if ours.location().is_empty() {
            theirs.location()
        } else {
            ours.location()
        };
        let path = location.to_owned();
        let note = if conflict.content_merge().is_some() {
            use gix::diff::tree_with_rewrites::Change;
            let added = matches!(ours, Change::Addition { .. })
                && matches!(theirs, Change::Addition { .. });
            let kind = if added { "add/add" } else { "content" };
            [
                format!("CONFLICT ({kind}): Merge conflict in ").as_bytes(),
                &path[..],
            ]
            .concat()
            .into()
        } else {
            let name = match &conflict.resolution {
                Err(failure) | Ok(Resolution::Forced(failure)) => kind_name(failure),
                Ok(_) => "tree",
            };
            [format!("CONFLICT ({name}): ").as_bytes(), &path[..]]
                .concat()
                .into()
        };
        if !paths.contains(&path) {
            paths.push(path);
        }
        notes.push(note);
    }
    let tree = outcome.tree.write().or_fail()?.detach();
    Ok((tree, !notes.is_empty(), paths, notes))
}

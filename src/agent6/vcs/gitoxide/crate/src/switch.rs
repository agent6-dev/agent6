//! Checkouts that move HEAD: a detached checkout, a branch switch and a branch creation, each
//! a two-way move from HEAD's tree on the shared index, then HEAD moved by compare-and-swap.
//!
//! Gap: gitoxide has no two-way checkout, which branch switches stand on; this module goes when it has one (GAPS.md).

use std::path::Path;

use gix::ObjectId;
use gix::bstr::{BStr, BString, ByteSlice};
use gix::refs::transaction::{Change, LogChange, PreviousValue, RefEdit, RefLog};
use gix::refs::{FullName, Target};

use crate::checkout::{commit_tree, head_commit, head_tree, two_way};
use crate::error::{Error, OrFail, Result};
use crate::open::OpenOptions;
use crate::{read, stage};

/// `prefix` followed by `name`, as a reflog message.
fn moving(prefix: &str, name: &BStr) -> BString {
    [prefix.as_bytes(), name].concat().into()
}

/// Point HEAD at `new`, only if it still holds `old`.
fn move_head(repo: &gix::Repository, old: Target, new: Target, message: BString) -> Result<()> {
    repo.edit_reference(RefEdit {
        change: Change::Update {
            log: LogChange {
                mode: RefLog::AndReference,
                force_create_reflog: false,
                message,
            },
            expected: PreviousValue::MustExistAndMatch(old),
            new,
        },
        name: "HEAD".try_into().or_fail()?,
        deref: false,
    })
    .or_fail()?;
    Ok(())
}

fn head_target(repo: &gix::Repository) -> Result<Target> {
    Ok(repo
        .find_reference("HEAD")
        .or_fail()?
        .inner()
        .target
        .clone())
}

/// git's checkout core: the shared index and the working tree move from HEAD's tree to `to`.
fn move_checkout(
    repo: &gix::Repository,
    options: &OpenOptions,
    root: &Path,
    to: ObjectId,
) -> Result<()> {
    let (lock, index) = stage::lock_index(repo)?;
    let moved = two_way(repo, options, root, head_tree(repo)?, to, &index)?;
    stage::save_index(repo, lock, moved)
}

/// `git checkout --detach <rev>`.
pub fn checkout_detached(
    repo: &gix::Repository,
    options: &OpenOptions,
    root: &Path,
    rev: &BStr,
) -> Result<()> {
    let target = read::resolve_commit(repo, rev)?;
    let old = head_target(repo)?;
    move_checkout(repo, options, root, commit_tree(repo, target)?)?;
    move_head(
        repo,
        old,
        Target::Object(target),
        moving("checkout: moving to ", rev),
    )
}

fn branch_name(name: &BStr) -> Result<FullName> {
    FullName::try_from(moving("refs/heads/", name))
        .map_err(|e| Error::failed(format!("'{name}' is not a valid branch name: {e}")))
}

/// The worktree another checkout of this repository has `branch` checked out in, if any.
fn checked_out_elsewhere(repo: &gix::Repository, branch: &FullName) -> Result<Option<String>> {
    let wanted = moving("ref: ", branch.as_bstr());
    let names = |head: &Path| {
        crate::open::read_file(head).is_ok_and(|text| text.trim() == wanted.as_slice())
    };
    let own = repo.git_dir().to_path_buf();
    let common = repo.common_dir().to_path_buf();
    if common != own && names(&common.join("HEAD")) {
        return Ok(Some(
            common.parent().unwrap_or(&common).display().to_string(),
        ));
    }
    for proxy in repo.worktrees().or_fail()? {
        if proxy.git_dir() != own && names(&proxy.git_dir().join("HEAD")) {
            return Ok(Some(
                proxy
                    .base()
                    .map(|b| b.display().to_string())
                    .unwrap_or_default(),
            ));
        }
    }
    Ok(None)
}

/// `git switch <name>`: the branch must exist and be checked out nowhere else.
pub fn switch_branch(
    repo: &gix::Repository,
    options: &OpenOptions,
    root: &Path,
    name: &BStr,
) -> Result<()> {
    let branch = branch_name(name)?;
    let Some(mut reference) = repo.try_find_reference(branch.as_ref()).or_fail()? else {
        return Err(Error::no_answer(format!("invalid reference: {name}")));
    };
    let tip = reference.peel_to_id().or_fail()?.detach();
    if let Some(at) = checked_out_elsewhere(repo, &branch)? {
        return Err(Error::failed(format!(
            "'{name}' is already used by worktree at '{at}'"
        )));
    }
    let old = head_target(repo)?;
    move_checkout(repo, options, root, commit_tree(repo, tip)?)?;
    let new = Target::Symbolic(branch);
    if old != new {
        move_head(repo, old, new, moving("checkout: moving to ", name))?;
    }
    Ok(())
}

/// `git checkout <name>` when the branch exists, else `git checkout -b <name> [<start>]`:
/// an existing branch is never moved.
pub fn create_branch(
    repo: &gix::Repository,
    options: &OpenOptions,
    root: &Path,
    name: &BStr,
    start: Option<&BStr>,
) -> Result<()> {
    let branch = branch_name(name)?;
    if repo
        .try_find_reference(branch.as_ref())
        .or_fail()?
        .is_some()
    {
        return switch_branch(repo, options, root, name);
    }
    let old = head_target(repo)?;
    let tip = match start {
        Some(spec) => {
            let tip = read::resolve_commit(repo, spec)?;
            move_checkout(repo, options, root, commit_tree(repo, tip)?)?;
            Some(tip)
        }
        None => head_commit(repo)?,
    };
    // An unborn HEAD only changes its name, as `git checkout -b` does.
    if let Some(tip) = tip {
        let message = moving("branch: Created from ", start.unwrap_or("HEAD".into()));
        repo.reference(branch.as_ref(), tip, PreviousValue::MustNotExist, message)
            .or_fail()?;
    }
    move_head(
        repo,
        old,
        Target::Symbolic(branch),
        moving("checkout: moving to ", name),
    )
}

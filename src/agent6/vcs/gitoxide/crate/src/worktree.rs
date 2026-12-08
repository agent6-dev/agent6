//! Linked worktrees: `git worktree list`, `worktree add --detach` and agent6's removal.
//!
//! A worktree's admin dir is `<common>/worktrees/<id>/`; its `gitdir` file names the checkout's
//! `.git` file, which names the admin dir back.
//!
//! Gap: gitoxide has no worktree add and remove; this module goes when it has one (GAPS.md).

use std::os::unix::ffi::OsStrExt;
use std::path::{Path, PathBuf};

use gix::ObjectId;
use gix::bstr::{BStr, ByteSlice};
use gix::refs::FullName;

use crate::checkout::{commit_tree, two_way};
use crate::error::{Error, OrFail, Result, from_any};
use crate::open::OpenOptions;
use crate::{open, read, stage};

/// One worktree as `git worktree list --porcelain` shows it.
#[derive(Debug, Clone)]
pub struct Row {
    pub path: PathBuf,
    /// HEAD's commit; None while unborn.
    pub head: Option<ObjectId>,
    /// The branch HEAD names (`refs/heads/...`); None when detached.
    pub branch: Option<FullName>,
    pub locked: bool,
    /// The admin dir of a linked worktree; None for the main one.
    pub admin: Option<PathBuf>,
}

/// A HEAD file read as git reads it: the branch it names, and the commit it resolves to; an
/// unreadable file names neither.
fn read_head(repo: &gix::Repository, file: &Path) -> Result<(Option<FullName>, Option<ObjectId>)> {
    let Ok(text) = crate::open::read_file(file) else {
        return Ok((None, None));
    };
    let text = text.trim();
    if let Some(name) = text.strip_prefix(b"ref: ") {
        let name = FullName::try_from(name.as_bstr()).or_fail()?;
        let id = match repo.try_find_reference(name.as_ref()).or_fail()? {
            Some(mut r) => r.follow_to_object().ok().map(|id| id.detach()),
            None => None,
        };
        return Ok((Some(name), id));
    }
    Ok((None, ObjectId::from_hex(text).ok()))
}

/// The repository's common dir, absolute and with links resolved.
fn common_dir(repo: &gix::Repository) -> Result<PathBuf> {
    std::fs::canonicalize(repo.common_dir()).or_fail()
}

/// `git worktree list --porcelain`: the main worktree first, then the linked ones by path.
pub fn list(repo: &gix::Repository) -> Result<Vec<Row>> {
    let common = common_dir(repo)?;
    let main = if common.file_name().is_some_and(|n| n == ".git") {
        common.parent().unwrap_or(&common)
    } else {
        &common
    };
    let (branch, head) = read_head(repo, &common.join("HEAD"))?;
    let mut rows = vec![Row {
        path: main.to_path_buf(),
        head,
        branch,
        locked: false,
        admin: None,
    }];
    let mut linked = Vec::new();
    for proxy in repo.worktrees().or_fail()? {
        let (branch, head) = read_head(repo, &proxy.git_dir().join("HEAD"))?;
        let path = proxy.base().unwrap_or_default();
        linked.push(Row {
            path,
            head,
            branch,
            locked: proxy.is_locked(),
            admin: Some(proxy.git_dir().to_path_buf()),
        });
    }
    linked.sort_by(|a, b| {
        a.path
            .as_os_str()
            .as_bytes()
            .cmp(b.path.as_os_str().as_bytes())
    });
    rows.extend(linked);
    Ok(rows)
}

/// The worktree that has `branch` checked out, if any.
pub fn holding(repo: &gix::Repository, branch: &FullName) -> Result<Option<PathBuf>> {
    Ok(list(repo)?
        .into_iter()
        .find(|r| r.branch.as_ref() == Some(branch))
        .map(|r| r.path))
}

/// `path` with links resolved as far as it exists, as Python's `Path.resolve()` gives it.
fn resolved(path: &Path) -> PathBuf {
    let path = std::path::absolute(path).unwrap_or_else(|_| path.to_path_buf());
    if let Ok(real) = std::fs::canonicalize(&path) {
        return real;
    }
    match (path.parent(), path.file_name()) {
        (Some(parent), Some(name)) => resolved(parent).join(name),
        _ => path,
    }
}

/// git's admin dir name: the checkout's base name, sanitized as a ref component, then a
/// counter appended until the directory is new.
fn make_admin(common: &Path, dest: &Path) -> Result<PathBuf> {
    let base = dest
        .file_name()
        .ok_or_else(|| Error::failed(format!("'{}' names no directory", dest.display())))?;
    let name =
        gix::validate::reference::name_partial_or_sanitize(base.as_encoded_bytes().as_bstr())
            .to_string();
    let parent = common.join("worktrees");
    std::fs::create_dir_all(&parent).or_fail()?;
    let mut counter = 0u32;
    loop {
        let admin = parent.join(if counter == 0 {
            name.clone()
        } else {
            format!("{name}{counter}")
        });
        match std::fs::create_dir(&admin) {
            Ok(()) => return Ok(admin),
            Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => counter += 1,
            Err(e) => return Err(from_any(e)),
        }
    }
}

/// `git worktree add --detach <dest> <rev>`: the admin dir (HEAD detached at the commit,
/// `commondir`, `gitdir`, the index), `<dest>/.git`, and a one-way checkout into `dest`.
/// `dest` must be absent or an empty directory, and not already registered.
pub fn add(repo: &gix::Repository, options: &OpenOptions, dest: &Path, rev: &BStr) -> Result<()> {
    let commit = read::resolve_commit(repo, rev)?;
    let tree = commit_tree(repo, commit)?;
    crate::checkout::flatten(repo, tree)?;
    let dest = resolved(dest);
    let created = match std::fs::read_dir(&dest) {
        Ok(mut entries) => {
            if entries.next().is_some() {
                return Err(Error::failed(format!(
                    "'{}' already exists",
                    dest.display()
                )));
            }
            false
        }
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => true,
        Err(e) => return Err(from_any(e)),
    };
    if list(repo)?.iter().skip(1).any(|r| r.path == dest) {
        return Err(Error::failed(format!(
            "'{}' is a missing but already registered worktree",
            dest.display()
        )));
    }
    let common = common_dir(repo)?;
    let admin = make_admin(&common, &dest)?;
    let made = link(repo, options, &admin, &dest, commit, tree);
    if made.is_err() {
        let _ = std::fs::remove_dir_all(&admin);
        if created {
            let _ = std::fs::remove_dir_all(&dest);
        } else {
            let _ = std::fs::remove_file(dest.join(".git"));
        }
    }
    made
}

/// Write the admin dir and `<dest>/.git`, then check the commit out into `dest`.
fn link(
    repo: &gix::Repository,
    options: &OpenOptions,
    admin: &Path,
    dest: &Path,
    commit: ObjectId,
    tree: ObjectId,
) -> Result<()> {
    let dot_git = dest.join(".git");
    std::fs::write(
        admin.join("gitdir"),
        [dot_git.as_os_str().as_bytes(), b"\n"].concat(),
    )
    .or_fail()?;
    std::fs::write(admin.join("commondir"), "../..\n").or_fail()?;
    std::fs::write(admin.join("HEAD"), format!("{commit}\n")).or_fail()?;
    std::fs::write(admin.join("ORIG_HEAD"), format!("{commit}\n")).or_fail()?;
    std::fs::create_dir(admin.join("refs")).or_fail()?;
    std::fs::create_dir_all(dest).or_fail()?;
    std::fs::write(
        &dot_git,
        [b"gitdir: ", admin.as_os_str().as_bytes(), b"\n"].concat(),
    )
    .or_fail()?;
    let worktree = open::open_here(dest, options)?;
    let (lock, index) = stage::lock_index(&worktree)?;
    let empty = ObjectId::empty_tree(repo.object_hash());
    let state = two_way(&worktree, options, dest, empty, tree, &index)?;
    stage::save_index(&worktree, lock, state)
}

/// agent6's removal: false for the main worktree, a path no linked worktree has, a locked one,
/// or a directory that cannot be removed; else the directory goes, then its admin dir (and
/// `worktrees/` once empty).
pub fn remove(repo: &gix::Repository, dest: &Path) -> Result<bool> {
    let wanted = resolved(dest);
    let rows = list(repo)?;
    let Some(row) = rows.iter().position(|r| r.path == wanted).map(|i| &rows[i]) else {
        return Ok(false);
    };
    let (Some(admin), false) = (&row.admin, row.locked) else {
        return Ok(false);
    };
    // Python's `rmtree` refuses a link, and agent6 then keeps the record.
    if dest
        .symlink_metadata()
        .is_ok_and(|m| m.file_type().is_symlink())
        || std::fs::remove_dir_all(dest).is_err()
    {
        return Ok(false);
    }
    std::fs::remove_dir_all(admin).or_fail()?;
    if let Some(parent) = admin.parent() {
        let _ = std::fs::remove_dir(parent);
    }
    Ok(true)
}

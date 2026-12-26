// SPDX-License-Identifier: Apache-2.0
//! The one open of each configured path, whose handle its mount and its rule come from.

use std::collections::hash_map::{Entry, HashMap};
use std::os::fd::{AsFd, OwnedFd};
use std::path::{Path, PathBuf};

use nix::fcntl::{openat2, OFlag, OpenHow, ResolveFlag, AT_FDCWD};
use nix::sys::stat::{fstat, FileStat};

use super::filesystem::mount_calls;
use super::plan::paths::{self, SourceKind};
use crate::Policy;

/// The handles by path. A path that is absent has none.
pub type Sources = HashMap<PathBuf, OwnedFd>;

/// Open an absolute path, or one below the handle `dir`, following a link in no part of it.
pub fn open_nofollow(dir: impl AsFd, path: &Path) -> nix::Result<OwnedFd> {
    let how = OpenHow::new()
        .flags(OFlag::O_PATH | OFlag::O_CLOEXEC)
        .resolve(ResolveFlag::RESOLVE_NO_SYMLINKS);
    openat2(dir, path, how)
}

pub fn is_folder(found: &FileStat) -> bool {
    found.st_mode & libc::S_IFMT == libc::S_IFDIR
}

/// Open each configured path; the error says why the start fails.
pub fn open(policy: &Policy, mounts: bool) -> Result<Sources, String> {
    if mounts {
        mount_calls::check()?;
    }
    open_each(policy, |path| open_nofollow(AT_FDCWD, path))
}

fn open_each(
    policy: &Policy,
    mut open: impl FnMut(&Path) -> nix::Result<OwnedFd>,
) -> Result<Sources, String> {
    let mut sources = Sources::new();
    for source in paths::sources(policy) {
        let handle = match sources.entry(source.path.to_owned()) {
            Entry::Occupied(held) => held.into_mut(),
            Entry::Vacant(free) => match open(source.path) {
                Ok(handle) => free.insert(handle),
                Err(error) => match source.refusal(error) {
                    Some(refusal) => return Err(refusal),
                    None => continue,
                },
            },
        };
        let is_device =
            |found: FileStat| matches!(found.st_mode & libc::S_IFMT, libc::S_IFCHR | libc::S_IFBLK);
        if source.kind == SourceKind::Device && !fstat(handle).is_ok_and(is_device) {
            return Err(format!("{source} is not a character or block device"));
        }
    }
    Ok(sources)
}

#[cfg(test)]
mod tests;

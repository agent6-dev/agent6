// SPDX-License-Identifier: Apache-2.0
//! The mount points of the jail, opened and made below the handle of its new root, and its binds.

use std::ffi::OsStr;
use std::io;
use std::os::fd::{AsFd, OwnedFd};
use std::path::Path;

use nix::errno::Errno;
use nix::fcntl::{openat, openat2, OFlag, OpenHow, ResolveFlag};
use nix::mount::MsFlags;
use nix::sys::stat::{fstat, mkdirat, Mode};
use nix::unistd::{symlinkat, unlinkat, UnlinkatFlags};

use super::mounts::{self, BindError};
use crate::system::plan::paths::{Found, Shown};
use crate::system::plan::MountSpec;
use crate::system::sources::is_folder;

/// How many calls one open of a mount point makes at most.
const OPEN_TRIES: usize = 10106;

/// The jail's new root.
pub struct Root<'a> {
    /// The descriptor of its mount, which stays this mount once attached and after the pivot.
    pub handle: OwnedFd,
    /// What the plan calls it: a folder of the stage before the pivot, `/` after it.
    pub name: &'a Path,
    /// What each bind attached so far shows. A bind that was left out is not there.
    pub shown: Vec<Shown>,
}

impl<'a> Root<'a> {
    pub fn new(handle: OwnedFd, name: &'a Path) -> Self {
        Self {
            handle,
            name,
            shown: Vec::new(),
        }
    }

    /// Bind the host path that `source` holds, `bind.source` with no link on it, onto `point`.
    pub fn bind(
        &mut self,
        source: impl AsFd,
        bind: &MountSpec,
        floor: Option<MsFlags>,
        point: impl AsFd,
    ) -> Result<(), BindError> {
        mounts::bind(source, bind, floor, point)?;
        self.shown.push(Shown {
            source: bind.source.to_owned(),
            name: Path::new("/").join(self.below(&bind.target)),
        });
        Ok(())
    }

    /// Open what is at `target`, following no link and leaving the root by no `..`.
    pub fn open(&self, target: &Path) -> io::Result<Found<OwnedFd>> {
        self.find(self.below(target))
    }

    /// Open the folder at `target`, made where it is absent, as each one above it is.
    /// It is never `Absent`. A file there is the error `mkdir` gives.
    pub fn folder(&self, target: &Path) -> io::Result<Found<OwnedFd>> {
        let found = self.go_down(self.below(target))?;
        match &found {
            Found::Opened(point) if !is_folder(&fstat(point)?) => Err(Errno::EEXIST.into()),
            _ => Ok(found),
        }
    }

    /// Open what is at `target`, a file or a folder. Where nothing is, make the folder that holds
    /// it, then a folder or an empty file. It is never `Absent`.
    pub fn make(&self, target: &Path, folder: bool) -> io::Result<Found<OwnedFd>> {
        let path = self.below(target);
        let found = self.find(path)?;
        if !matches!(found, Found::Absent) {
            return Ok(found);
        }
        match self.folder(target.parent().ok_or(Errno::ENOENT)?)? {
            Found::Opened(above) => self.put(path, above, folder),
            _ => Ok(Found::LinkOnTheWay),
        }
    }

    /// Make an empty file at `target`, where nothing is yet.
    pub fn new_file(&self, target: &Path) -> io::Result<OwnedFd> {
        let (folder, name) = self.place(target)?;
        Ok(create(folder, name)?)
    }

    /// Make a link to `to` at `target`, where nothing is yet.
    pub fn link(&self, to: &str, target: &Path) -> io::Result<()> {
        let (folder, name) = self.place(target)?;
        Ok(symlinkat(to, folder, name)?)
    }

    pub fn unlink(&self, target: &Path) -> io::Result<()> {
        let (folder, name) = self.place(target)?;
        Ok(unlinkat(folder, name, UnlinkatFlags::NoRemoveDir)?)
    }

    fn below<'t>(&self, target: &'t Path) -> &'t Path {
        target.strip_prefix(self.name).unwrap_or(target)
    }

    /// The folder that holds `target`, which must be there, and the last part of the name.
    fn place<'t>(&self, target: &'t Path) -> io::Result<(OwnedFd, &'t OsStr)> {
        let path = self.below(target);
        match (path.parent(), path.file_name()) {
            (Some(folder), Some(name)) => Ok((self.find(folder)?.handle()?, name)),
            _ => Err(Errno::EINVAL.into()),
        }
    }

    fn find(&self, path: &Path) -> io::Result<Found<OwnedFd>> {
        match self.open_beneath(path) {
            Ok(point) => Ok(Found::Opened(point)),
            // A command finds nothing there either: it has no right that the launcher lacks.
            Err(Errno::ENOENT | Errno::ENOTDIR | Errno::EACCES | Errno::ENAMETOOLONG) => {
                Ok(Found::Absent)
            }
            Err(Errno::ELOOP) => match path.parent().map(|folder| self.open_beneath(folder)) {
                Some(Ok(_)) => Ok(Found::LinkAtEnd),
                _ => Ok(Found::LinkOnTheWay),
            },
            Err(error) => Err(error.into()),
        }
    }

    fn open_beneath(&self, path: &Path) -> nix::Result<OwnedFd> {
        // The kernel opens no empty path.
        let path = if path == Path::new("") {
            Path::new(".")
        } else {
            path
        };
        let how = OpenHow::new()
            .flags(OFlag::O_PATH | OFlag::O_CLOEXEC)
            .resolve(ResolveFlag::RESOLVE_NO_SYMLINKS | ResolveFlag::RESOLVE_BENEATH);
        tried(|| openat2(&self.handle, path, how))
    }

    /// Open `path`, each absent part of it made as a folder on the handle of the one above.
    fn go_down(&self, path: &Path) -> io::Result<Found<OwnedFd>> {
        let found = self.find(path)?;
        if !matches!(found, Found::Absent) {
            return Ok(found);
        }
        match self.go_down(path.parent().ok_or(Errno::ENOENT)?)? {
            Found::Opened(above) => self.put(path, above, true),
            _ => Ok(Found::LinkOnTheWay),
        }
    }

    /// Make the last part of `path` on the handle of the folder that holds it, and open it.
    fn put(&self, path: &Path, above: OwnedFd, folder: bool) -> io::Result<Found<OwnedFd>> {
        let made = match path.file_name() {
            Some(name) if folder => mkdirat(above, name, Mode::from_bits_truncate(0o777)),
            Some(name) => create(above, name).map(drop),
            // The path ends in `..`, which its folder holds already.
            None => Ok(()),
        };
        match made {
            // Another process can have made it since. What is there is used.
            Ok(()) | Err(Errno::EEXIST) => {}
            Err(error) => return Err(error.into()),
        }
        match self.find(path)? {
            Found::Absent => Err(Errno::ENOENT.into()),
            found => Ok(found),
        }
    }
}

/// Call `open`, `OPEN_TRIES` times at most, while it asks for a retry. The last answer stands.
fn tried<H>(mut open: impl FnMut() -> nix::Result<H>) -> nix::Result<H> {
    for _ in 1..OPEN_TRIES {
        match open() {
            // Any rename or mount on the host while the kernel takes a `..` asks for a retry.
            Err(Errno::EAGAIN) => {}
            opened => return opened,
        }
    }
    open()
}

/// Make an empty file. With `O_EXCL` the kernel follows no link and opens nothing that is there.
fn create(folder: impl AsFd, name: &OsStr) -> nix::Result<OwnedFd> {
    let flags = OFlag::O_CREAT | OFlag::O_EXCL | OFlag::O_WRONLY | OFlag::O_CLOEXEC;
    openat(folder, name, flags, Mode::from_bits_truncate(0o666))
}

#[cfg(test)]
mod tests;

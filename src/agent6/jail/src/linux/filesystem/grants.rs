// SPDX-License-Identifier: Apache-2.0
//! Extra grants and the masks over hidden paths.

use std::io;
use std::os::fd::OwnedFd;
use std::path::{Path, PathBuf};

use nix::sys::stat::fstat;

use super::mount_points::Root;
use super::mounts;
use crate::system::plan::paths::{self, Grant, MaskStep, MountPoint};
use crate::system::sources::is_folder;

pub fn bind_grant(root: &mut Root, grant: Grant, source: &OwnedFd) -> io::Result<()> {
    let named = |what: &dyn std::fmt::Display| io::Error::other(format!("{grant}: {what}"));
    let unopened = |e: io::Error| named(&format_args!("mount point: {e}"));
    let target = grant.target(root.name).map_err(io::Error::other)?;
    let mut found = root.open(&target).map_err(unopened)?;
    let point = loop {
        match grant.mount_point(found).map_err(io::Error::other)? {
            MountPoint::Skip => return Ok(()),
            MountPoint::Reuse(point) => break point,
            // What is made is opened as what was there is: a link can have come in between.
            MountPoint::Create => {
                let folder = is_folder(&fstat(source)?);
                found = root.make(&target, folder).map_err(unopened)?;
            }
        }
    };
    let bind = paths::recursive_bind(grant.source, target);
    root.bind(source, &bind, Some(grant.floor()), point)
        .map_err(|e| named(&e.text("bind: ", "remount: ")))
}

/// Mask each name that is there. A folder's mask comes back with its target, to be sealed.
pub fn mask_hidden_paths(
    root: &Root,
    names: &[PathBuf],
    empty: &Path,
) -> io::Result<Vec<(PathBuf, OwnedFd)>> {
    let mut folders = Vec::new();
    let mut empty_file = None;
    let open = |target: &Path| {
        root.open(target)
            .map_err(|e| format!("mask {}: {e}", target.display()))
    };
    let is_dir = |point: &OwnedFd| fstat(point).is_ok_and(|found| is_folder(&found));
    for step in paths::mask_steps(root.name, names, empty, open, is_dir) {
        match step.map_err(io::Error::other)? {
            MaskStep::Directory { mount, point } => {
                let mask = mounts::mount_new(&mount, point).map_err(|e| {
                    io::Error::other(format!("mask {}: {e}", mount.target.display()))
                })?;
                folders.push((mount.target, mask));
            }
            MaskStep::File {
                bind,
                point,
                create,
                floor,
            } => {
                if create {
                    empty_file = Some(root.new_file(bind.source)?);
                }
                let source = empty_file.as_ref().expect("the first file mask creates it");
                mounts::bind(source, &bind, Some(floor), point).map_err(|e| {
                    let at = bind.target.display();
                    io::Error::other(
                        e.text(&format!("mask {at}: "), &format!("mask remount-ro {at}: ")),
                    )
                })?;
            }
            MaskStep::Unlink(path) => root.unlink(path)?,
        }
    }
    Ok(folders)
}

pub fn seal_masks(folders: impl Iterator<Item = (PathBuf, OwnedFd)>) -> io::Result<()> {
    for (target, mask) in folders {
        mounts::seal(mask)
            .map_err(|e| io::Error::other(format!("mask remount-ro {}: {e}", target.display())))?;
    }
    Ok(())
}

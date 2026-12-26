// SPDX-License-Identifier: Apache-2.0
//! Extra grants and the masks over hidden paths.

use std::fs::{self, File};
use std::io;
use std::os::fd::OwnedFd;
use std::path::{Path, PathBuf};

use nix::sys::stat::fstat;

use super::{apply_mount, mounts};
use crate::system::plan::paths::{self, Grant, MaskStep, MountPoint};
use crate::system::sources::is_folder;

pub fn bind_grant(grant: Grant, source: &OwnedFd, new_root: &Path) -> io::Result<()> {
    let named = |what: &dyn std::fmt::Display| io::Error::other(format!("{grant}: {what}"));
    let dst = grant.target(new_root).map_err(io::Error::other)?;
    let link = fs::symlink_metadata(&dst)
        .ok()
        .map(|m| m.file_type().is_symlink());
    match grant.mount_point(link).map_err(io::Error::other)? {
        MountPoint::Skip => return Ok(()),
        MountPoint::Reuse => {}
        MountPoint::Create => fs::create_dir_all(dst.parent().unwrap_or(Path::new("/")))
            .and_then(|()| {
                if is_folder(&fstat(source)?) {
                    fs::create_dir_all(&dst)
                } else {
                    File::create(&dst).map(drop)
                }
            })
            .map_err(|e| named(&format_args!("mount point: {e}")))?,
    }
    let bind = paths::recursive_bind(grant.source, dst);
    mounts::bind(source, &bind, Some(grant.floor()))
        .map_err(|e| named(&e.text("bind: ", "remount: ")))
}

pub fn mask_hidden_paths(root: &Path, names: &[PathBuf], empty: &Path) -> io::Result<Vec<PathBuf>> {
    let mut directories = Vec::new();
    let mut empty_file = None;
    let is_dir = |target: &Path| fs::symlink_metadata(target).ok().map(|m| m.is_dir());
    for step in paths::mask_steps(root, names, empty, is_dir) {
        match step {
            MaskStep::Directory(mount) => {
                apply_mount(&mount).map_err(|e| {
                    io::Error::other(format!("mask {}: {e}", mount.target.display()))
                })?;
                directories.push(mount.target);
            }
            MaskStep::File {
                bind,
                create,
                floor,
            } => {
                if create {
                    empty_file = Some(File::create(bind.source)?);
                }
                let source = empty_file.as_ref().expect("the first file mask creates it");
                mounts::bind(source, &bind, Some(floor)).map_err(|e| {
                    let at = bind.target.display();
                    io::Error::other(
                        e.text(&format!("mask {at}: "), &format!("mask remount-ro {at}: ")),
                    )
                })?;
            }
            MaskStep::Unlink(path) => fs::remove_file(path)?,
        }
    }
    Ok(directories)
}

pub fn seal_masks(directories: impl Iterator<Item = PathBuf>) -> io::Result<()> {
    for target in directories {
        let mount = paths::seal_mask(target);
        apply_mount(&mount).map_err(|e| {
            io::Error::other(format!("mask remount-ro {}: {e}", mount.target.display()))
        })?;
    }
    Ok(())
}

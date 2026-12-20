// SPDX-License-Identifier: Apache-2.0
//! Extra grants and the masks over hidden paths.

use std::collections::BTreeSet;
use std::fs::{self, File};
use std::io;
use std::path::{Path, PathBuf};

use super::apply_mount;
use super::mounts::{remount_bind, remount_submounts, submounts};
use crate::system::plan::paths::{self, Grant, MaskStep, MountPoint};

pub fn bind_grant(grant: Grant, new_root: &Path, sources: &BTreeSet<PathBuf>) -> io::Result<()> {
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
                if grant.source.is_dir() {
                    fs::create_dir_all(&dst)
                } else {
                    File::create(&dst).map(drop)
                }
            })
            .map_err(|e| named(&format_args!("mount point: {e}")))?,
    }
    // mountinfo names resolved paths. Bind the same source we look up so
    // a symlinked component cannot silently drop the nested floors.
    let source = grant
        .source
        .canonicalize()
        .map_err(|e| named(&format_args!("bind: {e}")))?;
    let bind = paths::recursive_bind(&source, dst);
    apply_mount(&bind).map_err(|e| named(&format_args!("bind: {e}")))?;
    let floor = grant.floor();
    remount_bind(Some(""), &bind.target, floor)
        .map_err(|e| named(&format_args!("remount: {e}")))?;
    let target = bind.target.canonicalize().map_err(|e| named(&e))?;
    remount_submounts(&target, floor, submounts(sources, &source, &target)).map_err(|e| named(&e))
}

pub fn mask_hidden_paths(root: &Path, names: &[PathBuf], empty: &Path) -> io::Result<Vec<PathBuf>> {
    let mut directories = Vec::new();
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
                    File::create(bind.source)?;
                }
                apply_mount(&bind).map_err(|e| {
                    io::Error::other(format!("mask {}: {e}", bind.target.display()))
                })?;
                remount_bind(Some(""), &bind.target, floor).map_err(|e| {
                    io::Error::other(format!("mask remount-ro {}: {e}", bind.target.display()))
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

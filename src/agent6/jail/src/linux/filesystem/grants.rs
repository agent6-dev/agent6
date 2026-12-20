// SPDX-License-Identifier: Apache-2.0
//! Extra grants and the masks over hidden paths.

use std::collections::BTreeSet;
use std::fs::{self, File};
use std::io;
use std::path::{Path, PathBuf};

use nix::mount::{mount, MsFlags};

use super::apply_mount;
use super::mounts::{remount_bind, remount_submounts, submounts};
use crate::system::plan::paths::{self, Grant, GrantAccess, MountPoint};
use crate::system::plan::RO_FLOOR;
use crate::Policy;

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

/// Mask the policy's hidden paths out of the assembled root: an empty RO
/// tmpfs over a dir, a RO bind of one empty file over a file, so a read
/// returns nothing and a write fails. Runs after every bind so
/// no grant (workspace, extras, tools) exposes a hidden path from above --
/// mount order means the mask always wins. Policy grants BENEATH a hidden
/// root are then re-bound through the mask at their REAL path (the contract
/// every grant already has): default-deny with the policy's own explicit
/// holes, e.g. a machine's data dir under the state dir. Masks stay
/// writable until the re-binds land, then remount read-only (non-recursive,
/// so a re-bound RW hole keeps its writability).
pub fn mask_hidden_paths(
    policy: &Policy,
    new_root: &Path,
    sources: &BTreeSet<PathBuf>,
) -> io::Result<()> {
    let mut masked_dirs: Vec<PathBuf> = Vec::new();
    // The one empty file every hidden file is masked with, in the jail's own
    // root tmpfs. Unlinked once the masks are bound: the mounts keep it, and
    // no path is left to write it through.
    let empty = new_root.join(".agent6-hidden-file");
    let mut empty_made = false;
    // One target per hidden path: every mount is at its real location, so
    // there is no second door to close.
    for hp in &policy.hide_paths {
        let dst = new_root.join(hp.strip_prefix("/").unwrap_or(hp));
        // Not in the assembled view: nothing mounted it, already invisible.
        let meta = match fs::symlink_metadata(&dst) {
            Ok(m) => m,
            Err(_) => continue,
        };
        if meta.is_dir() {
            mount(
                Some("tmpfs"),
                &dst,
                Some("tmpfs"),
                MsFlags::MS_NOSUID | MsFlags::MS_NODEV | MsFlags::MS_NOEXEC,
                Some("mode=0755"),
            )
            .map_err(|e| io::Error::other(format!("mask {}: {e}", dst.display())))?;
            masked_dirs.push(dst);
        } else {
            if !empty_made {
                File::create(&empty)?;
                empty_made = true;
            }
            mount(
                Some(empty.as_path()),
                &dst,
                Some(""),
                MsFlags::MS_BIND,
                Some(""),
            )
            .map_err(|e| io::Error::other(format!("mask {}: {e}", dst.display())))?;
            remount_bind(Some(""), &dst, RO_FLOOR | MsFlags::MS_NOEXEC)
                .map_err(|e| io::Error::other(format!("mask remount-ro {}: {e}", dst.display())))?;
        }
    }
    if empty_made {
        fs::remove_file(&empty)?;
    }
    // Re-open the policy's own grants beneath hidden roots. Failures are LOUD:
    // the policy promised these paths, and a mask must not silently eat one.
    for (src, access) in policy
        .extra_rw_paths
        .iter()
        .map(|p| (p, GrantAccess::Write))
        .chain(policy.extra_ro_paths.iter().map(|p| (p, GrantAccess::Read)))
    {
        if !policy
            .hide_paths
            .iter()
            .any(|hp| src.starts_with(hp) && src != hp)
        {
            continue;
        }
        let source = paths::grant_source(policy, src);
        if !source.exists() {
            continue;
        }
        bind_grant(
            Grant {
                name: src,
                source,
                access,
            },
            new_root,
            sources,
        )?;
    }
    for dst in &masked_dirs {
        // Plain (non-bind, non-recursive) remount: the tmpfs itself goes RO
        // while a re-bound grant mounted inside keeps its own flags.
        mount(
            Some(""),
            dst.as_path(),
            Some(""),
            MsFlags::MS_REMOUNT
                | MsFlags::MS_RDONLY
                | MsFlags::MS_NOSUID
                | MsFlags::MS_NODEV
                | MsFlags::MS_NOEXEC,
            Some(""),
        )
        .map_err(|e| io::Error::other(format!("mask remount-ro {}: {e}", dst.display())))?;
    }
    Ok(())
}

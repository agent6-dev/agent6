// SPDX-License-Identifier: Apache-2.0
//! Extra grants and the masks over hidden paths.

use std::collections::BTreeSet;
use std::fs::{self, File};
use std::io;
use std::path::{Path, PathBuf};

use nix::mount::{mount, MsFlags};

use super::mounts::{carried_mount_flags, remount_submounts, submounts};
use crate::system::plan::{under_system_bind, RO_FLOOR, RW_FLOOR};
use crate::Policy;

/// Bind the operator's extra grants at their own paths: the ones at or below
/// the workspace when `inside_cwd`, the others when not. The others are bound
/// before the workspace and these after it, so a grant that contains the
/// workspace sits under it and a grant inside it sits on top.
///
/// A granted toolchain works via its own absolute paths and shebangs. A grant
/// whose source is absent from the host is skipped.
pub fn bind_grants(
    policy: &Policy,
    new_root: &Path,
    sources: &BTreeSet<PathBuf>,
    inside_cwd: bool,
) -> io::Result<()> {
    let wanted = |grant: &&PathBuf| grant.starts_with(&policy.cwd) == inside_cwd;
    for grant in policy.extra_ro_paths.iter().filter(wanted) {
        // Under a system bind the grant is already visible read+exec.
        if !policy.grant_source(grant).exists() || under_system_bind(grant) {
            continue;
        }
        bind_grant(grant, policy.grant_source(grant), new_root, sources, true)?;
    }
    for grant in policy.extra_rw_paths.iter().filter(wanted) {
        if !policy.grant_source(grant).exists() {
            continue;
        }
        // The covering system mount is read-only: refuse rather than mount a
        // write grant no write reaches.
        if under_system_bind(grant) {
            return Err(io::Error::other(format!(
                "write grant {} sits under a read-only system mount",
                grant.display()
            )));
        }
        bind_grant(grant, policy.grant_source(grant), new_root, sources, false)?;
    }
    Ok(())
}

/// Why a grant at `path` cannot be bound, whatever it holds. Checked before
/// the bind because the bind itself succeeds: the root covers every mount made
/// so far and fails a later step, and `/dev` under the nodev floor opens no
/// device, which fails every command instead of the launch.
fn unbindable_grant(path: &Path) -> Option<&'static str> {
    if path == Path::new("/") {
        Some(
            "the root directory cannot be granted: bound over the jail's own root it would \
             replace every mount the sandbox is made of. Grant the directories a command needs.",
        )
    } else if path == Path::new("/dev") {
        Some(
            "/dev cannot be granted: bound over the jail's device nodes it opens none of them, \
             and no command could start. Name a device in sandbox.extra_device_paths.",
        )
    } else {
        None
    }
}

/// Bind `source` at the grant's own path under `new_root`, with the read-only
/// or the writable floor on its top mount and on every mount nested in it.
///
/// The floor matters most on a writable grant: without the remount a setuid
/// binary or device node placed in it keeps those bits inside the jail.
/// Every failure names the grant, the step and the OS error: the operator
/// listed the path, and a bare errno does not say which one.
fn bind_grant(
    grant: &Path,
    source: &Path,
    new_root: &Path,
    sources: &BTreeSet<PathBuf>,
    read_only: bool,
) -> io::Result<()> {
    let kind = if read_only { "read" } else { "write" };
    let from = if source == grant {
        String::new()
    } else {
        format!(" (bound from {})", source.display())
    };
    let named = |what: &dyn std::fmt::Display| {
        io::Error::other(format!("{kind} grant {}{from}: {what}", grant.display()))
    };
    if let Some(why) = unbindable_grant(grant) {
        return Err(named(&why));
    }
    let dst = new_root.join(grant.strip_prefix("/").unwrap_or(grant));
    // An earlier bind may already hold the name: the same grant listed twice,
    // or one inside a granted directory. That entry is the mount point, and
    // this bind lands over it; creating it again would write through the
    // earlier mount.
    match fs::symlink_metadata(&dst) {
        // A mount through a link lands where the link points, which the
        // earlier bind decides. The name already shows the link, so a read
        // grant adds nothing; a write grant cannot be honored.
        Ok(meta) if meta.file_type().is_symlink() => {
            if read_only {
                return Ok(());
            }
            return Err(named(
                &"a symbolic link is already at its mount point, inside an earlier grant, \
                  and no mount goes through a link. Grant the link's target.",
            ));
        }
        Ok(_) => {}
        Err(_) => fs::create_dir_all(dst.parent().unwrap_or(Path::new("/")))
            .and_then(|()| {
                if source.is_dir() {
                    fs::create_dir_all(&dst)
                } else {
                    fs::File::create(&dst).map(drop)
                }
            })
            .map_err(|e| named(&format_args!("mount point: {e}")))?,
    }
    // mountinfo names resolved paths. Bind the same source we look up so
    // a symlinked component cannot silently drop the nested floors.
    let source = source
        .canonicalize()
        .map_err(|e| named(&format_args!("bind: {e}")))?;
    mount(
        Some(source.as_path()),
        &dst,
        Some(""),
        MsFlags::MS_BIND | MsFlags::MS_REC,
        Some(""),
    )
    .map_err(|e| named(&format_args!("bind: {e}")))?;
    let floor = if read_only { RO_FLOOR } else { RW_FLOOR };
    mount(
        Some(""),
        &dst,
        Some(""),
        MsFlags::MS_BIND | MsFlags::MS_REMOUNT | floor | carried_mount_flags(&dst),
        Some(""),
    )
    .map_err(|e| named(&format_args!("remount: {e}")))?;
    let target = dst.canonicalize().map_err(|e| named(&e))?;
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
            mount(
                Some(""),
                &dst,
                Some(""),
                MsFlags::MS_BIND
                    | MsFlags::MS_REMOUNT
                    | RO_FLOOR
                    | MsFlags::MS_NOEXEC
                    | carried_mount_flags(&dst),
                Some(""),
            )
            .map_err(|e| io::Error::other(format!("mask remount-ro {}: {e}", dst.display())))?;
        }
    }
    if empty_made {
        fs::remove_file(&empty)?;
    }
    // Re-open the policy's own grants beneath hidden roots. Failures are LOUD:
    // the policy promised these paths, and a mask must not silently eat one.
    for (src, ro) in policy
        .extra_rw_paths
        .iter()
        .map(|p| (p, false))
        .chain(policy.extra_ro_paths.iter().map(|p| (p, true)))
    {
        if !policy
            .hide_paths
            .iter()
            .any(|hp| src.starts_with(hp) && src != hp)
        {
            continue;
        }
        if !policy.grant_source(src).exists() {
            continue;
        }
        bind_grant(src, policy.grant_source(src), new_root, sources, ro)?;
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

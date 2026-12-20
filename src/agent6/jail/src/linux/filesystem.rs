// SPDX-License-Identifier: Apache-2.0
//! Assemble the private root and pivot into it in the new PID namespace.

use std::collections::BTreeSet;
use std::ffi::OsStr;
use std::fs;
use std::io;
use std::os::unix::fs::FileTypeExt;
use std::path::{Path, PathBuf};

use nix::mount::{mount, umount2, MntFlags, MsFlags};
use nix::unistd::{chdir, pivot_root};

use super::plan::{self, AfterPivot, MountSpec, RootStep, TreeFailure};
use crate::{io_err, Policy};
use grants::{bind_grant, mask_hidden_paths, seal_masks};
use mounts::{floor_submounts, read_mounts, remount_bind};

mod grants;
mod mounts;

/// Make the directory the jail's root is built in: a fresh one in /tmp, mode
/// 0700, under a name mkdtemp picks. Another local user can take a fixed name
/// in the sticky /tmp first, and every `full` launch of this user then fails.
fn make_stage() -> io::Result<PathBuf> {
    use std::os::unix::ffi::OsStrExt;
    let mut template = *b"/tmp/agent6-jail-root-XXXXXX\0";
    if unsafe { libc::mkdtemp(template.as_mut_ptr().cast()) }.is_null() {
        return Err(io::Error::other(format!(
            "cannot create the jail root directory in /tmp: {} (`full` isolation needs a \
             /tmp this user can write)",
            io::Error::last_os_error()
        )));
    }
    // Resolved: after the pivot the directory is reached under /.old_root,
    // where a symlinked /tmp would point into the jail.
    Path::new(OsStr::from_bytes(&template[..template.len() - 1])).canonicalize()
}

fn apply_mount(spec: &MountSpec) -> nix::Result<()> {
    mount(
        Some(spec.source),
        &spec.target,
        Some(spec.fs_type),
        spec.flags,
        Some(spec.options),
    )
}

fn bind_tree(
    bind: &MountSpec,
    remount_source: Option<&str>,
    floor: MsFlags,
    failure: TreeFailure,
) -> io::Result<()> {
    if failure != TreeFailure::Required && !bind.source.exists() {
        return Ok(());
    }
    let dst = &bind.target;
    let bound = fs::create_dir_all(dst).and_then(|()| apply_mount(bind).map_err(io_err));
    if failure == TreeFailure::SkipOrDetach && bound.is_err() {
        return Ok(());
    }
    bound?;
    let secured = remount_bind(remount_source, dst, floor)
        .map_err(io_err)
        .and_then(|()| floor_submounts(dst, floor));
    // An unsecured submount could let the child overwrite a tool the host
    // will run. A tool can be missing but must never be writable.
    if failure == TreeFailure::SkipOrDetach && secured.is_err() {
        return umount2(dst, MntFlags::MNT_DETACH).map_err(io_err);
    }
    secured
}

fn bind_device(bind: &MountSpec, checked: bool) -> io::Result<()> {
    let src = bind.source;
    if checked {
        let meta = fs::symlink_metadata(src).map_err(|e| {
            io::Error::other(format!(
                "extra_device path {} is not present on the host: {e}",
                src.display()
            ))
        })?;
        let ft = meta.file_type();
        if !(ft.is_char_device() || ft.is_block_device()) {
            return Err(io::Error::other(format!(
                "extra_device path {} is not a character or block device",
                src.display()
            )));
        }
        fs::create_dir_all(bind.target.parent().unwrap_or(Path::new("/")))?;
    } else if !src.exists() {
        return Ok(());
    }
    fs::File::create(&bind.target)?;
    apply_mount(bind).map_err(io_err)
}

fn protect_paths(names: &[PathBuf], cwd: &Path, workspace: &Path) -> io::Result<()> {
    use plan::paths::Protection;
    for name in names {
        let resolved = name.canonicalize().ok();
        let (bind, directory, floor) =
            match plan::paths::protect(cwd, workspace, resolved.as_deref(), Path::is_dir) {
                Protection::Skip => continue,
                Protection::Escape(source) => {
                    eprintln!(
                        "agent6-jail: skipping protect_path {} (canonical {} not under cwd {})",
                        name.display(),
                        source.display(),
                        cwd.display(),
                    );
                    continue;
                }
                Protection::Bind {
                    mount,
                    directory,
                    floor,
                } => (mount, directory, floor),
            };
        let target = &bind.target;
        if directory {
            fs::create_dir_all(target)?;
        } else if let Some(parent) = target.parent() {
            fs::create_dir_all(parent)?;
            if !target.exists() {
                fs::File::create(target)?;
            }
        }
        apply_mount(&bind).map_err(|e| {
            io::Error::other(format!(
                "protect bind {} -> {}: {e}",
                bind.source.display(),
                target.display()
            ))
        })?;
        remount_bind(Some(""), target, floor).map_err(|e| {
            io::Error::other(format!("protect remount-ro {}: {e}", target.display()))
        })?;
        floor_submounts(target, floor)?;
    }
    Ok(())
}

fn build_and_pivot(policy: &Policy, stage: &Path, new_root: &Path) -> io::Result<()> {
    use RootStep::*;
    let mut sources = BTreeSet::new();
    let mut masked_dirs = Vec::new();
    for step in plan::root_steps(policy, stage, new_root) {
        match step {
            SnapshotGrants => sources = read_mounts()?,
            Mount(spec) => apply_mount(&spec).map_err(io_err)?,
            CreateRoot => fs::create_dir(new_root)?,
            Dir(path) => fs::create_dir_all(path)?,
            Home(path) => fs::create_dir_all(path).map_err(io_err)?,
            Tree(bind, source, floor, failure) => bind_tree(&bind, source, floor, failure)?,
            DeviceIfPresent(bind) => bind_device(&bind, false)?,
            CheckedDevice(bind) => bind_device(&bind, true)?,
            Symlink(src, dst) => std::os::unix::fs::symlink(src, dst)?,
            Grants(pass) => {
                for grant in pass.grants(policy, Path::exists) {
                    bind_grant(grant.map_err(io::Error::other)?, new_root, &sources)?;
                }
            }
            Protect(names, workspace) => protect_paths(names, &policy.cwd, &workspace)?,
            Mask(names, empty) => masked_dirs = mask_hidden_paths(new_root, names, &empty)?,
            SealMasks => seal_masks(masked_dirs.drain(..))?,
            Pivot(put_old) => {
                fs::create_dir_all(&put_old)?;
                pivot_root(new_root, &put_old).map_err(io_err)?;
            }
        }
    }
    Ok(())
}

/// Build the jail's root in a directory of its own, pivot into it, and remove
/// the directory.
pub fn setup_rootfs(policy: &Policy) -> io::Result<()> {
    use AfterPivot::*;
    let stage = make_stage()?;
    let pivoted = build_and_pivot(policy, &stage, &stage.join("root"));
    let host_stage = plan::cleanup_path(&stage, pivoted.is_ok());
    // Not mounted when the build failed at the stage's own mount.
    let _ = umount2(&host_stage, MntFlags::MNT_DETACH);
    if let Err(e) = fs::remove_dir(&host_stage) {
        eprintln!(
            "[agent6-jail] warning: could not remove {}: {e}",
            stage.display()
        );
    }
    pivoted?;

    for step in plan::after_pivot(&policy.cwd) {
        match step {
            Chdir(path) => chdir(path).map_err(io_err)?,
            ProcOrEmpty(spec) => {
                // Never substitute host proc: it exposes host PIDs and tunables.
                if let Err(e) = apply_mount(&spec) {
                    eprintln!(
                        "[agent6-jail] warning: fresh /proc mount failed ({e}); /proc will be \
                         empty inside the jail, so binaries that find their libraries relative \
                         to themselves ($ORIGIN) will not start"
                    );
                }
            }
            DetachOldRoot(path) => {
                umount2(path, MntFlags::MNT_DETACH).map_err(io_err)?;
                fs::remove_dir(path).ok();
            }
        }
    }
    Ok(())
}

// SPDX-License-Identifier: Apache-2.0
//! Assemble the private root and pivot into it in the new PID namespace.

use std::ffi::OsStr;
use std::fs;
use std::io;
use std::os::fd::{AsFd, OwnedFd};
use std::path::{Path, PathBuf};

use landlock::PathFd;
use nix::mount::{mount, umount2, MntFlags, MsFlags};
use nix::sys::stat::fstat;
use nix::unistd::{chdir, pivot_root};

use super::plan::{self, AfterPivot, MountSpec, RootStep, TreeFailure};
use super::sources::{is_folder, Sources};
use crate::{io_err, Policy};
use grants::{bind_grant, mask_hidden_paths, seal_masks};

mod grants;
pub mod mount_calls;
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

/// Every mount that is no bind.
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
    tree: &MountSpec,
    floor: MsFlags,
    failure: TreeFailure,
    sources: &Sources,
) -> io::Result<()> {
    let named;
    let source = match failure {
        TreeFailure::SkipMissing => {
            named = PathFd::new(tree.source).ok();
            named.as_ref().map(PathFd::as_fd)
        }
        TreeFailure::SkipFailed => sources.get(tree.source).map(OwnedFd::as_fd),
        TreeFailure::Required => Some(sources[tree.source].as_fd()),
    };
    let Some(source) = source else {
        return Ok(());
    };
    let bound = fs::create_dir_all(&tree.target).and_then(|()| {
        mounts::bind(source, tree, Some(floor)).map_err(|e| io::Error::other(e.text("", "")))
    });
    // Without its flags a tool folder would let the child overwrite a tool the host will run.
    // A bind attaches last, so a failed one leaves the folder missing and never writable.
    if failure == TreeFailure::SkipFailed {
        return Ok(());
    }
    bound
}

fn bind_device(node: &MountSpec, source: impl AsFd) -> io::Result<()> {
    fs::create_dir_all(node.target.parent().unwrap_or(Path::new("/")))?;
    fs::File::create(&node.target)?;
    mounts::bind(source, node, None).map_err(|e| io::Error::other(e.text("", "")))
}

fn protect_paths(
    names: &[PathBuf],
    cwd: &Path,
    workspace: &Path,
    sources: &Sources,
) -> io::Result<()> {
    use plan::paths::Protection;
    let is_dir = |path: &Path| fstat(&sources[path]).is_ok_and(|found| is_folder(&found));
    for name in names {
        let opened = sources.contains_key(name).then_some(name.as_path());
        let (bind, directory, floor) = match plan::paths::protect(cwd, workspace, opened, is_dir) {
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
        mounts::bind(&sources[name], &bind, Some(floor)).map_err(|e| {
            let at = target.display();
            io::Error::other(e.text(
                &format!("protect bind {} -> {at}: ", bind.source.display()),
                &format!("protect remount-ro {at}: "),
            ))
        })?;
    }
    Ok(())
}

fn build_and_pivot(
    policy: &Policy,
    sources: &Sources,
    stage: &Path,
    new_root: &Path,
) -> io::Result<()> {
    use RootStep::*;
    let mut masked_dirs = Vec::new();
    for step in plan::root_steps(policy, stage, new_root) {
        match step {
            Mount(spec) => apply_mount(&spec).map_err(io_err)?,
            CreateRoot => fs::create_dir(new_root)?,
            Dir(path) => fs::create_dir_all(path)?,
            Home(path) => fs::create_dir_all(path).map_err(io_err)?,
            Tree(tree, floor, failure) => bind_tree(&tree, floor, failure, sources)?,
            DeviceIfPresent(node) => {
                if let Ok(named) = PathFd::new(node.source) {
                    bind_device(&node, named)?;
                }
            }
            CheckedDevice(node) => bind_device(&node, &sources[node.source])?,
            Symlink(src, dst) => std::os::unix::fs::symlink(src, dst)?,
            Grants(pass) => {
                for grant in pass.grants(policy, |source| sources.contains_key(source)) {
                    let grant = grant.map_err(io::Error::other)?;
                    let source = &sources[grant.source];
                    bind_grant(grant, source, new_root)?;
                }
            }
            Protect(names, workspace) => protect_paths(names, &policy.cwd, &workspace, sources)?,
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
pub fn setup_rootfs(policy: &Policy, sources: &Sources) -> io::Result<()> {
    use AfterPivot::*;
    let stage = make_stage()?;
    let pivoted = build_and_pivot(policy, sources, &stage, &stage.join("root"));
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

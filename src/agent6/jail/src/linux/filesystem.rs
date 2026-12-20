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

use super::plan::{self, AfterPivot, MountSpec, RootStep, TreeFailure, RO_FLOOR};
use crate::{io_err, Policy};
use grants::{bind_grants, mask_hidden_paths};
use mounts::{carried_mount_flags, floor_submounts, read_mounts};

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
    let secured = mount(
        remount_source,
        dst,
        Some(""),
        MsFlags::MS_BIND | MsFlags::MS_REMOUNT | floor | carried_mount_flags(dst),
        Some(""),
    )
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

fn protect_paths(policy: &Policy, cwd_in: &Path) -> io::Result<()> {
    // Re-bind each protect path RO, after every grant bind: a grant at or
    // above a protect path would cover a bind made before it. Subdirs
    // and individual files are both supported; non-existent entries are
    // skipped silently so a project without (e.g.) a `.git` dir is not
    // a fatal config error.
    for src in &policy.extra_protect_paths {
        // Canonicalize so a symlink at .git/ can't trick us into bind-mounting
        // a target outside cwd into the jail. If the path doesn't exist yet,
        // canonicalize fails and there is nothing to protect.
        let canon_src = match src.canonicalize() {
            Ok(p) => p,
            Err(_) => continue,
        };
        // Reject paths outside cwd defensively (Python side filters them too,
        // but the launcher is its own trust boundary).
        let rel = match canon_src.strip_prefix(&policy.cwd) {
            Ok(r) => r,
            Err(_) => {
                eprintln!(
                    "agent6-jail: skipping protect_path {} (canonical {} not under cwd {})",
                    src.display(),
                    canon_src.display(),
                    policy.cwd.display(),
                );
                continue;
            }
        };
        let target = cwd_in.join(rel);
        // Ensure the mount point exists inside our new rootfs (it should,
        // via the cwd bind, but be defensive for first-run-on-fresh-repo).
        if canon_src.is_dir() {
            fs::create_dir_all(&target)?;
        } else if let Some(parent) = target.parent() {
            fs::create_dir_all(parent)?;
            if !target.exists() {
                fs::File::create(&target)?;
            }
        }
        // Bind the canonical host path onto the target inside the new rootfs,
        // then remount read-only. Binding from the host path (rather than
        // self-binding inside the new mount) avoids EPERM on kernels that
        // refuse re-binding paths already covered by a recursive parent
        // bind in a user namespace. RECURSIVE: a plain bind of a subtree
        // holding a locked child mount (`.git/objects` on its own bind) is
        // EINVAL in a user namespace, and the nested mount's content stays
        // visible rather than covered by an empty directory.
        mount(
            Some(canon_src.as_path()),
            &target,
            Some(""),
            MsFlags::MS_BIND | MsFlags::MS_REC,
            Some(""),
        )
        .map_err(|e| {
            io::Error::other(format!(
                "protect bind {} -> {}: {e}",
                canon_src.display(),
                target.display()
            ))
        })?;
        mount(
            Some(""),
            &target,
            Some(""),
            // MS_NOSUID | MS_NODEV are an unconditional floor (secure-by-default
            // even if the statvfs in carried_mount_flags fails). carried_mount_flags
            // adds the source's OTHER locked flags (noexec, the atime family): in
            // a user namespace the copied source mount's flags are locked, and a
            // remount that tries to CLEAR one is refused EPERM. A workspace on
            // a noexec filesystem (a common CIS hardening for /home) failed every
            // jailed command under the default `full` + protect_git config. Its
            // two sibling remounts (tool_paths, extra_ro_paths) already carry it;
            // this one was missed.
            MsFlags::MS_BIND | MsFlags::MS_REMOUNT | RO_FLOOR | carried_mount_flags(&target),
            Some(""),
        )
        .map_err(|e| io::Error::other(format!("protect remount-ro {}: {e}", target.display())))?;
        // The recursive bind carries a mount nested below this protect path with
        // its own flags, and a remount does not recurse: floor each one.
        floor_submounts(&target, RO_FLOOR)?;
    }

    Ok(())
}

fn build_and_pivot(policy: &Policy, stage: &Path, new_root: &Path) -> io::Result<()> {
    use RootStep::*;
    let mut sources = BTreeSet::new();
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
            OutsideGrants => bind_grants(policy, new_root, &sources, false)?,
            InsideGrants => bind_grants(policy, new_root, &sources, true)?,
            Protect(cwd) => protect_paths(policy, &cwd)?,
            Hide => mask_hidden_paths(policy, new_root, &sources)?,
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

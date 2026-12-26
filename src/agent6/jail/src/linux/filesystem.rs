// SPDX-License-Identifier: Apache-2.0
//! Assemble the private root and pivot into it in the new PID namespace.

use std::ffi::OsStr;
use std::fs;
use std::io;
use std::os::fd::{AsFd, OwnedFd};
use std::path::{Path, PathBuf};

use landlock::PathFd;
use nix::errno::Errno;
use nix::fcntl::AT_FDCWD;
use nix::mount::{mount, umount2, MntFlags, MsFlags};
use nix::sys::stat::fstat;
use nix::unistd::{fchdir, pivot_root};

use super::plan::paths::{self, Found, Needed};
use super::plan::{self, AfterPivot, MountSpec, RootStep, TreeFailure};
use super::sources::{is_folder, open_nofollow, Sources};
use crate::{io_err, Policy};
use grants::{bind_grant, mask_hidden_paths, seal_masks};
use mount_points::Root;

mod grants;
pub mod home_links;
pub mod mount_calls;
mod mount_points;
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

/// Mount a file system of the jail's own at its mount point.
fn mount_own(root: &Root, spec: &MountSpec) -> io::Result<()> {
    let point = root.open(&spec.target)?.handle()?;
    mounts::mount_new(spec, point).map(drop).map_err(io_err)
}

/// Open a system path by name, with links followed, and give the real path it leads to.
fn open_system(name: &Path) -> Option<(PathBuf, PathFd)> {
    Some((name.canonicalize().ok()?, PathFd::new(name).ok()?))
}

fn bind_tree(
    root: &mut Root,
    source: impl AsFd,
    tree: &MountSpec,
    floor: MsFlags,
) -> io::Result<()> {
    // The workspace: no link can be where a system folder goes, and a tool folder is skipped.
    let Found::Opened(point) = root.folder(&tree.target)? else {
        return Err(refused(Needed::Workspace, tree.source));
    };
    root.bind(source, tree, Some(floor), point)
        .map_err(|e| io::Error::other(e.text("", "")))
}

fn refused(mount: Needed, name: &Path) -> io::Error {
    io::Error::other(paths::link_refusal(mount, name))
}

fn bind_device(root: &mut Root, source: impl AsFd, node: &MountSpec) -> io::Result<()> {
    let Found::Opened(point) = root.make(&node.target, false)? else {
        return Err(refused(Needed::Device, node.source));
    };
    if is_folder(&fstat(&point)?) {
        return Err(Errno::EISDIR.into());
    }
    root.bind(source, node, None, point)
        .map_err(|e| io::Error::other(e.text("", "")))
}

fn protect_paths(
    root: &mut Root,
    names: &[PathBuf],
    cwd: &Path,
    workspace: &Path,
    sources: &Sources,
) -> io::Result<()> {
    use paths::Protection;
    let is_dir = |path: &Path| fstat(&sources[path]).is_ok_and(|found| is_folder(&found));
    for name in names {
        let opened = sources.contains_key(name).then_some(name.as_path());
        let (bind, directory, floor) = match paths::protect(cwd, workspace, opened, is_dir) {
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
        let found = if directory {
            root.folder(target)?
        } else {
            root.make(target, false)?
        };
        let Found::Opened(point) = found else {
            return Err(refused(Needed::ProtectedPath, name));
        };
        root.bind(&sources[name], &bind, Some(floor), point)
            .map_err(|e| {
                let at = target.display();
                io::Error::other(e.text(
                    &format!("protect bind {} -> {at}: ", bind.source.display()),
                    &format!("protect remount-ro {at}: "),
                ))
            })?;
    }
    Ok(())
}

/// Build the root and pivot into it. The descriptor returned is the root's mount.
fn build_and_pivot(
    policy: &Policy,
    sources: &Sources,
    stage: &Path,
    new_root: &Path,
) -> io::Result<OwnedFd> {
    use RootStep::*;
    use TreeFailure::*;
    let steps = plan::root_steps(policy, stage, new_root);
    // Made before its folder is there: each later step opens its mount point from this handle.
    let made = steps.iter().find_map(|step| match step {
        Mount(spec) if spec.target == new_root => Some(mounts::new_file_system(spec)),
        _ => None,
    });
    let made = made.expect("the plan mounts the root").map_err(io_err)?;
    let mut root = Root::new(made, new_root);
    let mut places = Vec::new();
    let mut masks = Vec::new();
    for step in steps {
        match step {
            // By name, for the stage alone: mkdtemp made it, and it must be unbindable.
            Mount(spec) if spec.target == stage => mount(
                Some(spec.source),
                stage,
                Some(spec.fs_type),
                spec.flags,
                Some(spec.options),
            )
            .map_err(io_err)?,
            Mount(spec) if spec.target == new_root => {
                let folder = open_nofollow(AT_FDCWD, new_root)?;
                mounts::attach(&root.handle, folder).map_err(io_err)?;
            }
            Mount(spec) => mount_own(&root, &spec)?,
            CreateRoot => fs::create_dir(new_root)?,
            Dir(path) | Home(path) => drop(root.folder(&path)?.handle()?),
            Tree(tree, floor, SkipMissing) => {
                if let Some((real, source)) = open_system(tree.source) {
                    let tree = MountSpec {
                        source: &real,
                        ..tree
                    };
                    bind_tree(&mut root, source, &tree, floor)?;
                }
            }
            // Without its flags a tool folder would let the child overwrite a tool the host will
            // run. A bind attaches last, so a failed one leaves the folder missing, not writable.
            Tree(tree, floor, SkipFailed) => {
                if let Some(source) = sources.get(tree.source) {
                    bind_tree(&mut root, source, &tree, floor).ok();
                }
            }
            Tree(tree, floor, Required) => {
                bind_tree(&mut root, &sources[tree.source], &tree, floor)?;
            }
            DeviceIfPresent(node) => {
                if let Some((real, source)) = open_system(node.source) {
                    let node = MountSpec {
                        source: &real,
                        ..node
                    };
                    bind_device(&mut root, source, &node)?;
                }
            }
            CheckedDevice(node) => bind_device(&mut root, &sources[node.source], &node)?,
            Symlink(src, dst) => root.link(src, &dst)?,
            Grants(pass) => {
                for grant in pass.grants(policy, &places, |source| sources.contains_key(source)) {
                    let grant = grant.map_err(io::Error::other)?;
                    let source = &sources[grant.source];
                    bind_grant(&mut root, grant, source)?;
                }
            }
            Protect(names, workspace) => {
                protect_paths(&mut root, names, &policy.cwd, &workspace, sources)?;
            }
            Mask(hidden, empty) => {
                places = paths::mask_places(hidden, &root.shown);
                masks = mask_hidden_paths(&root, &places, &empty)?;
            }
            SealMasks => seal_masks(masks.drain(..))?,
            HomeLinks(home) => {
                home_links::make(policy, sources, || Ok(root.open(&home)?.handle()?));
            }
            Pivot(put_old) => {
                fs::create_dir_all(&put_old)?;
                pivot_root(new_root, &put_old).map_err(io_err)?;
            }
        }
    }
    Ok(root.handle)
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
    let root = Root::new(pivoted?, Path::new("/"));

    for step in plan::after_pivot(&policy.cwd) {
        match step {
            Chdir(path) => root.open(path)?.handle().and_then(fchdir).map_err(io_err)?,
            ProcOrEmpty(spec) => {
                // Never substitute host proc: it exposes host PIDs and tunables.
                if let Err(e) = mount_own(&root, &spec) {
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

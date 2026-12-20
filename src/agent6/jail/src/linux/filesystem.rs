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

use crate::{io_err, Policy};
use grants::{bind_grants, mask_hidden_paths};
use mounts::{carried_mount_flags, floor_submounts, read_mounts, RO_FLOOR, RW_FLOOR};

mod grants;
mod mounts;

/// The host dirs setup_rootfs bind-mounts read-only into the rootfs. Extra-path
/// grants check against this: a ro grant under one is already visible, and an
/// rw grant under one cannot be honored (the covering bind is read-only).
const SYSTEM_BINDS: [&str; 6] = [
    "/usr",
    "/bin",
    "/sbin",
    "/lib",
    "/lib64",
    "/etc/alternatives",
];

fn under_system_bind(p: &Path) -> bool {
    SYSTEM_BINDS.iter().any(|s| p.starts_with(s))
}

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

/// Mount the jail's root at `new_root` inside `stage`, and in it everything
/// the policy shows.
fn build_rootfs(policy: &Policy, stage: &Path, new_root: &Path) -> io::Result<()> {
    // The namespace is private. Snapshot grant sources before the unbindable
    // stage exists: a recursive bind of /tmp skips that whole subtree.
    let sources = if policy.extra_ro_paths.is_empty() && policy.extra_rw_paths.is_empty() {
        BTreeSet::new()
    } else {
        read_mounts()?
    };
    // Unbindable: a recursive bind skips the stage and all under it. The bind
    // of a workspace or grant that contains /tmp would otherwise carry a copy
    // of the root as built so far. The copy keeps the stage's directory busy,
    // and a writable bind's floor remounts the read-only binds in it writable.
    mount(
        Some("tmpfs"),
        stage,
        Some("tmpfs"),
        MsFlags::MS_NOSUID | MsFlags::MS_NODEV,
        Some(""),
    )
    .map_err(io_err)?;
    mount(Some(""), stage, Some(""), MsFlags::MS_UNBINDABLE, Some("")).map_err(io_err)?;
    fs::create_dir(new_root)?;
    // Make new_root a mount point (pivot_root requirement).
    // The floor here too. The /dev nodes bound underneath keep their own flags
    // (a bind's options are its own), so they stay usable.
    mount(
        Some(new_root),
        new_root,
        Some("tmpfs"),
        MsFlags::MS_NOSUID | MsFlags::MS_NODEV,
        Some("size=64m"),
    )
    .map_err(io_err)?;

    for dir in ["proc", "tmp", "dev", "etc", "home", "root"] {
        fs::create_dir_all(new_root.join(dir))?;
    }
    // Read-only bind mounts for system dirs.
    for src in SYSTEM_BINDS {
        if Path::new(src).exists() {
            let dst = new_root.join(src.trim_start_matches('/'));
            fs::create_dir_all(&dst)?;
            mount(
                Some(Path::new(src)),
                &dst,
                Some(""),
                MsFlags::MS_BIND | MsFlags::MS_REC,
                Some(""),
            )
            .map_err(io_err)?;
            // Remount read-only, with the same nosuid/nodev floor every other
            // bind here carries: these are the mounts most likely to HOLD a
            // setuid binary or a device node, so leaving them out made the
            // "unconditional floor" the comments claim conditional.
            mount(
                Some(""),
                &dst,
                Some(""),
                MsFlags::MS_BIND | MsFlags::MS_REMOUNT | RO_FLOOR | carried_mount_flags(&dst),
                Some(""),
            )
            .map_err(io_err)?;
            floor_submounts(&dst, RO_FLOOR)?;
        }
    }
    // /tmp -> tmpfs. The default HOME lives here (/tmp/agent6-home, so
    // toolchain caches have a writable root), and go's build cache alone needs
    // several hundred MB for stdlib artifacts -- at 64m `go test` died ENOSPC
    // and models burned budgets fighting the sandbox. 1g is a hard ceiling on
    // RAM-backed pages, not an allocation; a run that needs none uses none.
    // nosuid/nodev, the floor the binds carry. NOT noexec: HOME lives here, so
    // toolchains legitimately place and run helpers under it, and a child that
    // can already execute from the workspace gains nothing from being stopped
    // here -- that would be theatre, at the cost of real builds.
    mount(
        Some(""),
        &new_root.join("tmp"),
        Some("tmpfs"),
        MsFlags::MS_NOSUID | MsFlags::MS_NODEV,
        Some("size=1g"),
    )
    .map_err(io_err)?;
    // The default HOME itself: a missing home breaks `cd ~` and `git config
    // --global` before any cache dir gets created under it. A persistent HOME
    // ([sandbox].home = "cache") arrives as an extra_rw_paths bind instead.
    fs::create_dir_all(new_root.join("tmp/agent6-home")).map_err(io_err)?;
    // Operator tool dirs (uv etc.) at their REAL locations, RO. After /tmp so a dir
    // that happens to live under it is not shadowed by the fresh tmpfs. Best-effort:
    // a dir that fails to mount just leaves that tool unreachable rather than aborting
    // the run; dispatch only passes dirs OUTSIDE the system mounts above.
    for src in &policy.tool_paths {
        if !src.exists() {
            continue;
        }
        let dst = new_root.join(src.strip_prefix("/").unwrap_or(src));
        if fs::create_dir_all(&dst).is_err() {
            continue;
        }
        if mount(
            Some(src.as_path()),
            &dst,
            Some(""),
            MsFlags::MS_BIND | MsFlags::MS_REC,
            Some(""),
        )
        .is_err()
        {
            continue;
        }
        // Best-effort means UNREACHABLE, never writable: if the read-only
        // remount fails the bind is already up, so drop it rather than leave the
        // operator's tool dir writable from inside the jail (a jailed command
        // could then rewrite a binary that later runs on the HOST). A submount
        // that cannot be secured leaves the same hole, so it drops the bind too.
        if mount(
            Some(""),
            &dst,
            Some(""),
            MsFlags::MS_BIND | MsFlags::MS_REMOUNT | RO_FLOOR | carried_mount_flags(&dst),
            Some(""),
        )
        .is_err()
            || floor_submounts(&dst, RO_FLOOR).is_err()
        {
            // If it can be neither made read-only nor dropped, the invariant
            // cannot hold: refuse the run rather than proceed with a writable
            // host tool dir inside the jail.
            umount2(&dst, MntFlags::MNT_DETACH).map_err(io_err)?;
        }
    }
    // setup_rootfs mounts a fresh /proc here after the pivot.
    fs::create_dir_all(new_root.join("proc"))?;
    // /dev/tty is intentionally OMITTED: child commands inherit pipes (not a
    // tty) and giving them access to the controlling terminal would let a
    // misbehaving (or LLM-orchestrated) child write escape sequences that
    // affect the agent's host terminal.
    for dev in ["null", "zero", "urandom", "random", "full"] {
        let src = PathBuf::from(format!("/dev/{dev}"));
        if !src.exists() {
            continue;
        }
        let dst = new_root.join(format!("dev/{dev}"));
        fs::File::create(&dst)?;
        mount(
            Some(src.as_path()),
            &dst,
            Some(""),
            MsFlags::MS_BIND,
            Some(""),
        )
        .map_err(io_err)?;
    }
    // Operator-granted device nodes ([sandbox].extra_device_paths): bound
    // exactly like the builtin five above (plain bind, no nodev floor -- the
    // floor exists to stop a node smuggled through a PATH grant; these ARE
    // the operator's explicit node grant). The node must be a character or
    // block device on the host: anything else refuses loudly rather than
    // widening by surprise.
    for src in &policy.extra_device_paths {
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
        let dst = new_root.join(src.strip_prefix("/").unwrap_or(src));
        fs::create_dir_all(dst.parent().unwrap_or(Path::new("/")))?;
        fs::File::create(&dst)?;
        mount(
            Some(src.as_path()),
            &dst,
            Some(""),
            MsFlags::MS_BIND,
            Some(""),
        )
        .map_err(io_err)?;
    }
    // /dev/shm: a private tmpfs, like /tmp. POSIX shared memory is ordinary
    // for real toolchains -- a headless chromium aborts outright without it --
    // and it exposes nothing, being this mount namespace's own.
    let shm = new_root.join("dev/shm");
    fs::create_dir_all(&shm)?;
    mount(
        Some("tmpfs"),
        &shm,
        Some("tmpfs"),
        MsFlags::MS_NOSUID | MsFlags::MS_NODEV,
        Some("mode=1777"),
    )
    .map_err(io_err)?;
    // /dev/pts: a private devpts instance, so a jailed command can allocate a
    // pseudo-terminal (pexpect, `script`, a TUI's own tests). `newinstance` holds
    // only the ptys opened in here, and /dev/ptmx points at this instance's node:
    // the host's terminals are not mounted, so none can be opened or written to.
    let pts = new_root.join("dev/pts");
    fs::create_dir_all(&pts)?;
    mount(
        Some("devpts"),
        &pts,
        Some("devpts"),
        MsFlags::MS_NOSUID | MsFlags::MS_NOEXEC,
        Some("newinstance,ptmxmode=0666,mode=0620"),
    )
    .map_err(io_err)?;
    std::os::unix::fs::symlink("pts/ptmx", new_root.join("dev/ptmx"))?;
    // Grants outside the workspace first: the workspace bind below lands on
    // top of a grant that contains it, and stays writable under a read grant.
    bind_grants(policy, new_root, &sources, false)?;
    // Bind the cwd RW, at its REAL path. Every mount in this root is at the
    // path it has outside -- tool dirs, operator grants, and the workspace
    // alike -- so a path means the same thing on both sides of the boundary.
    // A remapped /workspace made an absolute host path (the one the model
    // sees, the one an MCP server is configured with, the one in a server's
    // own argv) fail with ENOENT inside, and made every hidden path need
    // masking twice: once at its real location and once through the alias.
    let cwd_in = new_root.join(policy.cwd.strip_prefix("/").unwrap_or(&policy.cwd));
    fs::create_dir_all(&cwd_in)?;
    mount(
        Some(policy.cwd.as_path()),
        &cwd_in,
        Some(""),
        MsFlags::MS_BIND | MsFlags::MS_REC,
        Some(""),
    )
    .map_err(io_err)?;
    // nosuid/nodev on the workspace, the same unconditional floor the protect
    // and RO binds carry. A bind mount cannot set these in one step, so this is
    // a second remount. nosuid makes the jail ignore a setid bit it finds here;
    // keeping the bit off the HOST inode is the seccomp mode rule's job (see
    // apply_seccomp), and docs/security.md names the openat2 create path it
    // cannot filter.
    mount(
        None::<&Path>,
        &cwd_in,
        Some(""),
        MsFlags::MS_BIND | MsFlags::MS_REMOUNT | RW_FLOOR | carried_mount_flags(&cwd_in),
        Some(""),
    )
    .map_err(io_err)?;
    // A workspace that CONTAINS a mount (a vendored tree on its own filesystem,
    // a bind) carried it in with the recursive bind above; the floor is the
    // whole point there too.
    floor_submounts(&cwd_in, RW_FLOOR)?;
    // Grants inside the workspace, on top of it.
    bind_grants(policy, new_root, &sources, true)?;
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

    mask_hidden_paths(policy, new_root, &sources)
}

/// Build the jail's root in a directory of its own, pivot into it, and remove
/// the directory.
pub fn setup_rootfs(policy: &Policy) -> io::Result<()> {
    let stage = make_stage()?;
    let new_root = stage.join("root");
    let pivoted = build_rootfs(policy, &stage, &new_root).and_then(|()| {
        let put_old = new_root.join(".old_root");
        fs::create_dir_all(&put_old)?;
        pivot_root(&new_root, &put_old).map_err(io_err)
    });
    // The stage has served, pivoted or failed. After a pivot the host's tree,
    // the stage in it, is under /.old_root.
    let host_stage = match pivoted {
        Ok(()) => Path::new("/.old_root").join(stage.strip_prefix("/").unwrap_or(&stage)),
        Err(_) => stage.clone(),
    };
    // Not mounted when the build failed at the stage's own mount.
    let _ = umount2(&host_stage, MntFlags::MNT_DETACH);
    if let Err(e) = fs::remove_dir(&host_stage) {
        eprintln!(
            "[agent6-jail] warning: could not remove {}: {e}",
            stage.display()
        );
    }
    pivoted?;
    chdir("/").map_err(io_err)?;

    // We are in the forked child in the new PID namespace.
    // Mount a fresh /proc so the child sees only its own
    // PID namespace. ORDER MATTERS: this must happen while /.old_root is still
    // attached -- the kernel permits a userns proc mount only when the mount
    // namespace already contains a fully-visible proc instance, and the host's
    // /.old_root/proc is that instance. Mounting after the detach fails EPERM
    // ("mount too revealing" rule) and left /proc EMPTY, which breaks any tool
    // that reads /proc/self (observed: go cannot resolve GOROOT via
    // /proc/self/exe). If the kernel still refuses, log and continue with an
    // empty /proc; we deliberately do NOT bind-mount the host /proc as a
    // fallback because that would expose every host PID and /proc/sys tunable.
    let proc_target = Path::new("/proc");
    if let Err(e) = mount(
        Some("proc"),
        proc_target,
        Some("proc"),
        MsFlags::MS_NOSUID | MsFlags::MS_NODEV | MsFlags::MS_NOEXEC,
        Some(""),
    ) {
        // Naming the cost, not just the cause: an empty /proc is safe (never the
        // outer one, which would leak processes across the PID namespace) but
        // the dynamic loader resolves $ORIGIN through /proc/self/exe, so a
        // relocatable toolchain -- a downloaded python, node or conda -- fails
        // to start with "cannot open shared object file" and nothing to link it
        // to this. Measured inside rootless podman, which refuses the mount
        // because its own /proc is partly masked.
        eprintln!(
            "[agent6-jail] warning: fresh /proc mount failed ({e}); /proc will be empty inside \
             the jail, so binaries that find their libraries relative to themselves ($ORIGIN) \
             will not start"
        );
    }

    umount2(Path::new("/.old_root"), MntFlags::MNT_DETACH).map_err(io_err)?;
    fs::remove_dir("/.old_root").ok();

    chdir(&policy.cwd).map_err(io_err)?;
    Ok(())
}

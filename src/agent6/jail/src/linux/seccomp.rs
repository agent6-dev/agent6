// SPDX-License-Identifier: Apache-2.0
//! The syscall filter for both confined levels.

use std::io;

use seccompiler::{BpfProgram, SeccompAction, SeccompFilter, TargetArch};

pub fn apply_seccomp() -> io::Result<()> {
    // PR_SET_NO_NEW_PRIVS
    let rc = unsafe { libc::prctl(libc::PR_SET_NO_NEW_PRIVS, 1, 0, 0, 0) };
    if rc != 0 {
        return Err(io::Error::last_os_error());
    }
    let arch = if cfg!(target_arch = "x86_64") {
        TargetArch::x86_64
    } else if cfg!(target_arch = "aarch64") {
        TargetArch::aarch64
    } else {
        // Fail closed: `full` and `partial` promise a seccomp filter, and a
        // silent no-op would report isolation that was never installed. The
        // supported set is mirrored by sandbox/detect.py (auto degrades,
        // explicit refuses, both before this point on agent6's own path).
        return Err(io::Error::other(
            "no seccomp filter for this architecture (filters exist for \
             x86_64 and aarch64); set isolation = \"none\" to run without one",
        ));
    };
    // Default-allow with explicit deny of the worst offenders. We are inside
    // user-ns + landlock already; seccomp here is a third layer to block obvious
    // foot-guns: ptrace, mount, setns, unshare, kexec, bpf, perf, keyctl, etc.
    // libc (0.2.x) doesn't define SYS_kexec_file_load for the musl aarch64 target
    // even though the syscall exists there (arm64 #294). Use the number to
    // block a new-kernel load on arm64 too.
    #[cfg(target_arch = "aarch64")]
    const SYS_KEXEC_FILE_LOAD: i64 = 294;
    #[cfg(not(target_arch = "aarch64"))]
    const SYS_KEXEC_FILE_LOAD: i64 = libc::SYS_kexec_file_load;
    let denied: &[i64] = &[
        libc::SYS_ptrace,
        libc::SYS_process_vm_readv,
        libc::SYS_process_vm_writev,
        libc::SYS_kcmp,
        // pidfd_getfd steals an already-open fd out of another process's table
        // -- the pidfd-era way to do what ptrace's fd access did, without
        // calling ptrace. It is gated only by ptrace_may_access, the SAME check
        // that gates process_vm_readv/writev and kcmp above; those are denied
        // regardless, so this belongs beside them. Left off, a jailed command's
        // one barrier to lifting a live fd (a provider socket, a secrets or
        // transcript fd) out of the agent under `partial` -- no user namespace
        // there -- is that check plus the host's yama tunable, which is 0 on
        // many distros and in many containers. seccomp is the layer that must
        // not depend on either. pidfd_open (the handle) is harmless alone and
        // stays allowed; this is the reach.
        libc::SYS_pidfd_getfd,
        // io_uring submits file/network ops through a shared ring that kernel
        // worker threads execute -- so those ops never appear as syscalls and
        // this filter never sees them. Landlock still hooks the ring's FS ops
        // (worker threads inherit the domain on a current kernel), so it is not
        // a live FS bypass here; but that is a kernel-version property, and the
        // seccomp layer must not lean on it. Denying io_uring_setup is a
        // COMPLETE block, not a leaky one: enter/register need a ring this call
        // creates, so none can exist. Matches podman/docker, whose default
        // allow-list profiles omit io_uring entirely. Nothing a build/test does
        // needs it; a program that genuinely must have it is the signal to run
        // unsandboxed (isolation = "none"), the same coarse escape hatch a
        // container user reaches for with seccomp=unconfined.
        libc::SYS_io_uring_setup,
        // userfaultfd hands a process a fd that stalls page faults on demand --
        // the race-window primitive most kernel UAF/heap exploits use to win.
        // Not an escape by itself. Blocked here rather than left to the
        // vm.unprivileged_userfaultfd=0 sysctl, which is a host tunable this
        // layer must not depend on (same reasoning as pidfd_getfd + io_uring).
        libc::SYS_userfaultfd,
        libc::SYS_mount,
        // umount2 is the unmount call on every arch here. There is no second
        // spelling to add: the legacy `umount` is number 22 of the I386 table,
        // and 22 in the 64-bit one is `pipe`. A foreign-arch caller cannot reach
        // the i386 table either -- seccompiler's prologue kills on arch mismatch.
        libc::SYS_umount2,
        libc::SYS_pivot_root,
        // These seven calls are the new mount API. Under `full`, a
        // child that kept CAP_SYS_ADMIN over its mount namespace could clear
        // MOUNT_ATTR_RDONLY on the .git protect bind with mount_setattr(2), or move the
        // bind with open_tree and move_mount, and defeat protect_git. `drop_capabilities`
        // takes that capability from every child. Classic mount(2) is already denied
        // above; these complete the coverage.
        libc::SYS_mount_setattr,
        libc::SYS_open_tree,
        libc::SYS_move_mount,
        libc::SYS_fsopen,
        libc::SYS_fsconfig,
        libc::SYS_fsmount,
        libc::SYS_fspick,
        libc::SYS_setns,
        libc::SYS_unshare,
        libc::SYS_kexec_load,
        SYS_KEXEC_FILE_LOAD,
        libc::SYS_bpf,
        libc::SYS_perf_event_open,
        libc::SYS_keyctl,
        libc::SYS_add_key,
        libc::SYS_request_key,
        libc::SYS_init_module,
        libc::SYS_finit_module,
        libc::SYS_delete_module,
        libc::SYS_reboot,
        libc::SYS_swapon,
        libc::SYS_swapoff,
        // The whole clock-setting family, not three of its four names:
        // clock_adjtime sets the offset just as adjtimex does.
        libc::SYS_settimeofday,
        libc::SYS_adjtimex,
        libc::SYS_clock_settime,
        libc::SYS_clock_adjtime,
    ];
    // Deliberately NOT here: clone/clone3 with CLONE_NEWUSER|CLONE_NEWNS. A
    // nested namespace grants no new access -- the whole mount family above is
    // denied, the Landlock domain and this filter are both inherited and
    // irrevocable, and mknod checks caps against the init userns. seccomp can't
    // read clone3's flags (behind a struct pointer) to filter them, and denying
    // clone3 outright would break glibc/Go spawning (they fall back to clone
    // only on ENOSYS). This deny-list is defense-in-depth over namespaces +
    // Landlock, not a boundary; see docs/security.md.
    let mut rules: std::collections::BTreeMap<i64, Vec<seccompiler::SeccompRule>> =
        denied.iter().map(|s| (*s, vec![])).collect();
    // Setuid/setgid bits, denied by ARGUMENT rather than by syscall: an ordinary
    // chmod is normal work, but setting S_ISUID/S_ISGID writes a bit that lands
    // on the HOST inode and outlives the jail. Under `sudo agent6 --allow-root`
    // the uid_map makes the child real root, so that bit would be a setuid-root
    // binary sitting in the operator's workspace -- local root for anyone who
    // runs it. mount nosuid does not help: it stops the JAIL honouring the bit,
    // not the host. The mode argument is a scalar, so seccomp can test it.
    // One rule per bit: rules for a syscall are OR-ed, conditions within a rule
    // are AND-ed, so a single MaskedEq(0o6000) would only catch a mode that set
    // BOTH -- `chmod 4755` sets just S_ISUID.
    // fchmodat2 (Linux 6.6+) supersedes fchmodat and takes the mode in the same
    // argument, so without it the newest kernels hand back the exact write this
    // filter exists to stop. libc 0.2.x does not define SYS_fchmodat2 for every
    // target, so name it -- 452 on both x86_64 and aarch64.
    const SYS_FCHMODAT2: i64 = 452;
    // arm64 has no bare chmod(2), only fchmod and the *at forms -- the same
    // shape as the mknod pair below, whose guard this one was missing.
    #[cfg(target_arch = "aarch64")]
    let chmod_syscalls: [(i64, u8); 3] = [
        (libc::SYS_fchmod, 1),
        (libc::SYS_fchmodat, 2),
        (SYS_FCHMODAT2, 2),
    ];
    #[cfg(not(target_arch = "aarch64"))]
    let chmod_syscalls: [(i64, u8); 4] = [
        (libc::SYS_chmod, 1),
        (libc::SYS_fchmod, 1),
        (libc::SYS_fchmodat, 2),
        (SYS_FCHMODAT2, 2),
    ];
    // The CREATE family carries the same bits to the same host inode: creat(2)
    // and mknod(2) take a mode outright, open/openat take one whenever the flags
    // ask for a new file. Their mode is a vararg the kernel ignores without
    // O_CREAT/O_TMPFILE (uninitialized stack on an ordinary open), so those
    // entries name the flags argument too -- conditions within a rule are AND-ed.
    // openat2 keeps its mode behind a struct pointer, out of seccomp's reach,
    // the same limit clone3 has above.
    // The syscall, the argument carrying the mode, and for open/openat the
    // flags argument with the flag that makes that mode real.
    type SetidWrite = (i64, u8, Option<(u8, i32)>);
    let mut setid_syscalls: Vec<SetidWrite> = vec![
        (libc::SYS_mknodat, 2, None),
        (libc::SYS_openat, 3, Some((2, libc::O_CREAT))),
        (libc::SYS_openat, 3, Some((2, libc::O_TMPFILE))),
    ];
    #[cfg(not(target_arch = "aarch64"))]
    setid_syscalls.extend([
        (libc::SYS_creat, 1, None),
        (libc::SYS_mknod, 1, None),
        (libc::SYS_open, 2, Some((1, libc::O_CREAT))),
        (libc::SYS_open, 2, Some((1, libc::O_TMPFILE))),
    ]);
    setid_syscalls.extend(chmod_syscalls.map(|(syscall, mode_arg)| (syscall, mode_arg, None)));
    for (syscall, mode_arg, flags) in setid_syscalls {
        for bit in [0o4000_u64, 0o2000] {
            let mut conds = vec![seccompiler::SeccompCondition::new(
                mode_arg,
                seccompiler::SeccompCmpArgLen::Dword,
                seccompiler::SeccompCmpOp::MaskedEq(bit),
                bit,
            )
            .map_err(|e| io::Error::other(format!("seccomp cond: {e}")))?];
            if let Some((flags_arg, wanted)) = flags {
                conds.push(
                    seccompiler::SeccompCondition::new(
                        flags_arg,
                        seccompiler::SeccompCmpArgLen::Dword,
                        seccompiler::SeccompCmpOp::MaskedEq(wanted as u64),
                        wanted as u64,
                    )
                    .map_err(|e| io::Error::other(format!("seccomp cond: {e}")))?,
                );
            }
            rules.entry(syscall).or_default().push(
                seccompiler::SeccompRule::new(conds)
                    .map_err(|e| io::Error::other(format!("seccomp rule: {e}")))?,
            );
        }
    }
    // Device nodes. Blocked by MODE, not outright: `mkfifo` and socket nodes go
    // through the same syscalls and builds legitimately use them. Under
    // `sudo agent6` with `partial` the child is real root with no MS_NODEV
    // bind, so a block device for the host disk in its own workspace would
    // read and write raw sectors past every path rule. `drop_capabilities`
    // takes CAP_MKNOD, Landlock denies it too (MakeChar/MakeBlock handled and
    // granted nowhere), and this rule denies the call beside them.
    // Under `full`, the user namespace denies it as well.
    // One rule per type: rules are OR-ed, conditions
    // AND-ed, so testing both types in one rule would match neither.
    // arm64 has no bare mknod(2); its mknodat carries the mode one arg later.
    #[cfg(target_arch = "aarch64")]
    let mknod_syscalls: [(i64, u8); 1] = [(libc::SYS_mknodat, 2)];
    #[cfg(not(target_arch = "aarch64"))]
    let mknod_syscalls: [(i64, u8); 2] = [(libc::SYS_mknod, 1), (libc::SYS_mknodat, 2)];
    for (syscall, mode_arg) in mknod_syscalls {
        let mut per_type = Vec::new();
        for kind in [libc::S_IFBLK as u64, libc::S_IFCHR as u64] {
            per_type.push(
                seccompiler::SeccompRule::new(vec![seccompiler::SeccompCondition::new(
                    mode_arg,
                    seccompiler::SeccompCmpArgLen::Dword,
                    seccompiler::SeccompCmpOp::MaskedEq(libc::S_IFMT as u64),
                    kind,
                )
                .map_err(|e| io::Error::other(format!("seccomp cond: {e}")))?])
                .map_err(|e| io::Error::other(format!("seccomp rule: {e}")))?,
            );
        }
        rules.entry(syscall).or_default().append(&mut per_type);
    }
    let filter = SeccompFilter::new(
        rules,
        SeccompAction::Allow,                     // default
        SeccompAction::Errno(libc::EPERM as u32), // matched (denied)
        arch,
    )
    .map_err(|e| io::Error::other(format!("seccomp build: {e}")))?;
    let program: BpfProgram = filter
        .try_into()
        .map_err(|e| io::Error::other(format!("seccomp compile: {e}")))?;
    seccompiler::apply_filter(&program)
        .map_err(|e| io::Error::other(format!("seccomp apply: {e}")))?;
    Ok(())
}

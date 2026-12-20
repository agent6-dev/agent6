// SPDX-License-Identifier: Apache-2.0
//! Launcher and child protections that also apply to unconfined commands.

use std::io;
use std::os::unix::process::CommandExt;
use std::process::Command;

pub fn tie_to_parent(cmd: &mut Command) {
    // Between our fork and the prctl the parent can die, leaving the child
    // re-parented and the signal never delivered: re-check the parent and
    // refuse to exec a command nobody owns. getppid/prctl are async-signal
    // -safe (pre_exec contract), and prctl is not in the seccomp denylist
    // (PR_SET_DUMPABLE already runs behind the same filter).
    let parent = std::process::id() as libc::pid_t;
    unsafe {
        cmd.pre_exec(move || {
            if libc::prctl(libc::PR_SET_PDEATHSIG, libc::SIGKILL, 0, 0, 0) != 0 {
                return Err(io::Error::last_os_error());
            }
            if libc::getppid() != parent {
                return Err(io::Error::other(
                    "parent died before the death-signal tie landed",
                ));
            }
            Ok(())
        });
    }
}

/// Version 3 of the capset ABI: two 32-bit words per set.
const LINUX_CAPABILITY_VERSION_3: u32 = 0x2008_0522;

#[repr(C)]
struct CapHeader {
    version: u32,
    pid: i32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct CapData {
    effective: u32,
    permitted: u32,
    inheritable: u32,
}

/// Make this process's /proc entry unreadable to the commands it runs.
///
/// The launcher answers every request on its stdout and, under `full`, is PID 1
/// of the jail's own PID namespace. A command that opens `/proc/1/fd/1` writes
/// the line the agent reads as a command result: it can hand itself an exit
/// code, and the real answer then serves the NEXT request, so a verify gate
/// reads the result of a command the model chose. Landlock does not cover it
/// (a pipe reopened through /proc/<pid>/fd is exempt) and neither does the
/// seccomp ptrace deny (reaching another /proc entry is a permission check,
/// not that syscall). With dumpable 0 the check is ptrace_may_access, which
/// demands CAP_SYS_PTRACE in this user namespace -- which every child gives up
/// in `drop_capabilities`. Both halves are needed: the command runs as the
/// launcher's own uid, which passes the same-uid check on its own.
pub fn hide_from_children() -> io::Result<()> {
    if unsafe { libc::prctl(libc::PR_SET_DUMPABLE, 0, 0, 0, 0) } != 0 {
        return Err(io::Error::last_os_error());
    }
    Ok(())
}

/// Drop every capability, in the child, between fork and exec.
///
/// The launcher created the jail's user namespace, so it holds a full
/// capability set over everything that namespace owns -- CAP_SYS_PTRACE over
/// itself included -- and a forked child inherits it. Nothing agent6 runs
/// needs a capability: the files it touches are owned by the command's own
/// uid. With uid 0 inside (`--allow-root`) exec would keep the bounding set as
/// the new permitted set, so the child drops everything itself.
/// Async-signal-safe: raw syscalls only.
///
/// # Safety
/// Called inside `pre_exec`, so it must not allocate or take locks.
pub unsafe fn drop_capabilities() -> io::Result<()> {
    // The bounding set first: what leaves it cannot be regained, file
    // capabilities included. EINVAL means we walked past this kernel's last.
    // EPERM means no CAP_SETPCAP; the bounding set stays, but the capset
    // below still clears effective/permitted/inheritable -- dropping one's
    // own sets needs no capability, so a profile that RETAINS caps without
    // CAP_SETPCAP (an elevated uid, a caps-granting container) still hands
    // the command an empty set rather than keeping CAP_SYS_PTRACE live.
    for cap in 0..=63 {
        if unsafe { libc::prctl(libc::PR_CAPBSET_DROP, cap as libc::c_ulong, 0, 0, 0) } != 0 {
            match io::Error::last_os_error().raw_os_error() {
                Some(libc::EINVAL) | Some(libc::EPERM) => break,
                _ => return Err(io::Error::last_os_error()),
            }
        }
    }
    let header = CapHeader {
        version: LINUX_CAPABILITY_VERSION_3,
        pid: 0,
    };
    let empty = [CapData {
        effective: 0,
        permitted: 0,
        inheritable: 0,
    }; 2];
    let rc = unsafe {
        libc::syscall(
            libc::SYS_capset,
            &header as *const CapHeader,
            empty.as_ptr(),
        )
    };
    if rc != 0 {
        return Err(io::Error::last_os_error());
    }
    Ok(())
}

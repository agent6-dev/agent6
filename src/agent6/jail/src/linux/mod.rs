// SPDX-License-Identifier: Apache-2.0
//! Linux confinement runs before the shared command launcher.

use std::io;
use std::os::fd::{OwnedFd, RawFd};
use std::path::Path;

use ::landlock::Scope;
use nix::sys::wait::{waitpid, WaitStatus};
use nix::unistd::{fork, ForkResult};

use crate::{die, dispatch, Policy};

mod filesystem;
mod landlock;
pub mod namespaces;
pub mod process;
mod seccomp;

pub fn run_full(policy: &Policy, join: Option<(RawFd, RawFd)>, spawn: Option<OwnedFd>) -> ! {
    if let Err(e) = namespaces::setup_namespaces(&policy.network, join) {
        die(format!("namespace setup failed: {e}"));
    }
    // Only children forked after unshare(CLONE_NEWPID) enter the new PID namespace.
    // Mounting a fresh /proc therefore has to happen in the child.
    let launcher_pid = std::process::id() as libc::pid_t;
    match unsafe { fork() } {
        Ok(ForkResult::Parent { child }) => match waitpid(child, None) {
            Ok(WaitStatus::Exited(_, code)) => std::process::exit(code),
            Ok(WaitStatus::Signaled(_, sig, _)) => std::process::exit(128 + sig as i32),
            Ok(other) => die(format!("unexpected wait status: {other:?}")),
            Err(e) => die(format!("waitpid failed: {e}")),
        },
        Ok(ForkResult::Child) => {
            // This process is PID 1 of the new pid namespace: when it dies the
            // kernel kills everything in the namespace. Tying it to the
            // launcher completes the chain (agent6 -> launcher -> here ->
            // every jailed process), so a SIGKILLed agent6 cannot strand a
            // running command. The fork race (launcher dead before the prctl
            // lands = no signal ever) cannot be closed with getppid: inside
            // the fresh pid namespace it reads 0 whether the launcher lives
            // or died. The inherited host /proc is still mounted here
            // (setup_rootfs runs below), so consult it; if /proc itself is
            // absent there is nothing to consult and the tie stands alone.
            unsafe {
                if libc::prctl(libc::PR_SET_PDEATHSIG, libc::SIGKILL, 0, 0, 0) != 0 {
                    die(format!(
                        "PR_SET_PDEATHSIG failed: {}",
                        io::Error::last_os_error()
                    ));
                }
            }
            let launcher_proc = format!("/proc/{launcher_pid}");
            if Path::new("/proc/self").exists() && !Path::new(&launcher_proc).exists() {
                die("launcher died before the death-signal tie landed");
            }
            if let Err(e) = filesystem::setup_rootfs(policy) {
                die(format!("rootfs setup failed: {e}"));
            }
            let ruleset = match landlock::landlock_full(policy) {
                Ok(ruleset) => ruleset,
                Err(e) => die(format!("landlock failed: {e}")),
            };
            // The PID namespace hides every outside process, so signals need no scope.
            if policy.network == "host" {
                if let Err(e) = landlock::scope_to_jail(Scope::AbstractUnixSocket.into()) {
                    die(format!("landlock scope failed: {e}"));
                }
            }
            if let Err(e) = seccomp::apply_seccomp() {
                die(format!("seccomp failed: {e}"));
            }
            dispatch(policy, spawn, &|| landlock::restrict(&ruleset, false))
        }
        Err(e) => die(format!("fork failed: {e}")),
    }
}

pub fn run_partial(policy: &Policy, spawn: Option<OwnedFd>) -> ! {
    // No namespaces, no pivot_root. Landlock confines the FS; seccomp +
    // NO_NEW_PRIVS bound the syscall surface; we still operate on the real cwd
    // and inherit the original /proc, /tmp, network namespace from the parent.
    // This is the isolation level that runs under default-seccomp Docker where
    // CLONE_NEWUSER is blocked.
    let ruleset = match landlock::landlock_partial(policy) {
        Ok(ruleset) => ruleset,
        Err(e) => die(format!("landlock failed: {e}")),
    };
    // No PID namespace: one scope, before the first thread, keeps every job's signals in the jail.
    if let Err(e) = landlock::scope_to_jail(Scope::AbstractUnixSocket | Scope::Signal) {
        die(format!("landlock scope failed: {e}"));
    }
    if let Err(e) = seccomp::apply_seccomp() {
        die(format!("seccomp failed: {e}"));
    }
    dispatch(policy, spawn, &|| landlock::restrict(&ruleset, true))
}

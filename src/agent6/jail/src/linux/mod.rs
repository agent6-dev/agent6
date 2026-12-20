// SPDX-License-Identifier: Apache-2.0
//! Linux setup and process ownership for the shared command launcher.

use std::fs::File;
use std::io::{self, Read, Seek, SeekFrom, Write};
use std::os::fd::RawFd;
use std::os::unix::fs::OpenOptionsExt;
use std::path::Path;
use std::time::{Duration, Instant};

use ::landlock::{RulesetCreated, Scope};
use nix::sys::wait::{waitpid, WaitStatus};
use nix::unistd::{fork, ForkResult};

use crate::owner::ExitWatch;
use crate::{die, Policy};

pub mod fdpass;
mod filesystem;
mod landlock;
pub mod namespaces;
pub mod probe;
mod process;
mod seccomp;
pub mod wait;

pub fn initialize() {
    // An inherited SIG_IGN would let the kernel reap every command before its exit is read.
    unsafe { libc::signal(libc::SIGCHLD, libc::SIG_DFL) };
    if let Err(e) = wait::Watch::open(std::process::id() as libc::pid_t) {
        die(format!(
            "pidfd_open is unavailable ({e}): the launcher waits for every command through it, \
             which needs Linux 5.3 and a seccomp profile that allows the call"
        ));
    }
}

pub fn open_capture() -> io::Result<File> {
    // No command-writable path ever selects the capture inode.
    File::options()
        .read(true)
        .write(true)
        .custom_flags(libc::O_TMPFILE | libc::O_CLOEXEC)
        .mode(0o600)
        .open(probe::temp_dir())
}

pub fn random_hex(bytes: usize) -> io::Result<String> {
    let mut nonce = vec![0u8; bytes];
    if unsafe { libc::getrandom(nonce.as_mut_ptr().cast(), nonce.len(), 0) } != nonce.len() as isize
    {
        return Err(io::Error::last_os_error());
    }
    Ok(nonce.iter().map(|b| format!("{b:02x}")).collect())
}

enum Rules {
    Full(RulesetCreated),
    Partial(RulesetCreated),
    Unconfined,
}

pub struct Session(Rules);

impl Session {
    fn new(rules: Rules) -> Self {
        if let Err(e) = process::hide_from_children() {
            die(format!("PR_SET_DUMPABLE failed: {e}"));
        }
        Self(rules)
    }

    fn restrict(&self) -> io::Result<()> {
        match &self.0 {
            Rules::Full(rules) => landlock::restrict(rules, false),
            Rules::Partial(rules) => landlock::restrict(rules, true),
            Rules::Unconfined => Ok(()),
        }
    }

    /// Check enforcement before readiness, without restricting the job-spawning supervisor.
    pub fn validate(&self) -> io::Result<()> {
        match unsafe { fork() }.map_err(crate::io_err)? {
            ForkResult::Child => {
                let result = self.restrict();
                if let Err(e) = &result {
                    eprintln!("agent6-jail: landlock: {e}");
                }
                std::process::exit(if result.is_ok() { 0 } else { 1 });
            }
            ForkResult::Parent { child } => match waitpid(child, None).map_err(crate::io_err)? {
                WaitStatus::Exited(_, 0) => Ok(()),
                _ => Err(io::Error::other("Landlock enforcement failed")),
            },
        }
    }

    /// Only a worker with its own children file can take ownership of a session command.
    pub fn job_owner<'a>(&self, children: &'a mut Children) -> io::Result<Owner<'a>> {
        self.restrict()?;
        Ok(Owner(Some(children)))
    }

    pub fn once(self) -> Owner<'static> {
        if let Err(e) = self.restrict() {
            die(format!("landlock failed: {e}"));
        }
        Owner(None)
    }
}

/// A job borrows its worker's subreaper. A one-shot launcher owns a process group.
pub struct Owner<'a>(Option<&'a mut Children>);

pub fn full(policy: &Policy, join: Option<(RawFd, RawFd)>) -> Session {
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
            Session::new(Rules::Full(ruleset))
        }
        Err(e) => die(format!("fork failed: {e}")),
    }
}

pub fn partial(policy: &Policy) -> Session {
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
    Session::new(Rules::Partial(ruleset))
}

/// Only the literal isolation level `none` reaches this path.
pub fn unconfined() -> Session {
    eprintln!(
        "[agent6-jail] WARNING: running UNCONFINED (isolation = \"none\"): no namespaces, \
         no Landlock, no seccomp. Commands run with this process's own access."
    );
    let _ = io::stderr().flush();
    Session::new(Rules::Unconfined)
}

pub struct Children(File);

impl Children {
    /// Open before Landlock; this descriptor names only this thread's children.
    pub fn own() -> io::Result<Self> {
        if unsafe { libc::prctl(libc::PR_SET_CHILD_SUBREAPER, 1, 0, 0, 0) } != 0 {
            return Err(io::Error::last_os_error());
        }
        Ok(Self(File::open("/proc/thread-self/children")?))
    }

    fn pids(&mut self) -> io::Result<Vec<i32>> {
        self.0.seek(SeekFrom::Start(0))?;
        let mut text = String::new();
        self.0.read_to_string(&mut text)?;
        text.split_whitespace()
            .map(|pid| pid.parse().map_err(crate::io_err))
            .collect()
    }

    pub fn stop(&mut self) -> io::Result<Vec<i32>> {
        let deadline = Instant::now() + crate::STOP_TIMEOUT;
        loop {
            let pids = self.pids()?;
            if pids.is_empty() || Instant::now() >= deadline {
                return Ok(pids);
            }
            for pid in pids {
                // Holding the child unreaped prevents PID reuse between this check and kill.
                if wait::observe(pid).is_ok() {
                    wait::kill(pid);
                    let _ = wait::reap(pid);
                }
            }
            std::thread::sleep(Duration::from_millis(10));
        }
    }
}

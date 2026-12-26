// SPDX-License-Identifier: Apache-2.0
//! Linux setup and process ownership for the shared command launcher.

use std::fs::File;
use std::io::{self, Read, Seek, SeekFrom};
use std::os::fd::RawFd;
use std::os::unix::fs::OpenOptionsExt;
use std::path::Path;
use std::time::{Duration, Instant};

use ::landlock::RulesetCreated;
use nix::errno::Errno;
use nix::sys::resource::{getrlimit, setrlimit, Resource};
use nix::sys::wait::{waitpid, WaitStatus};
use nix::unistd::{fork, ForkResult};

use crate::die;
use crate::owner::ExitWatch;

pub mod fdpass;
mod filesystem;
mod landlock;
pub mod namespaces;
pub mod plan;
pub mod probe;
mod process;
mod seccomp;
mod sources;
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
    pub fn new(plan: &plan::Plan, user: Option<RawFd>, net: Option<RawFd>) -> Self {
        use plan::SetupStep::*;
        let mut rules = None;
        let mut opened = sources::Sources::new();
        // A long list of grants has more handles open at once than the usual soft limit allows.
        // A refused raise changes nothing: the open that finds no descriptor names its path.
        let files = Resource::RLIMIT_NOFILE;
        let raised = getrlimit(files)
            .and_then(|(soft, hard)| setrlimit(files, hard, hard).map(|()| (soft, hard)));
        for step in plan.setup_steps(user, net).unwrap_or_else(|e| die(e)) {
            match step {
                Namespaces(network) => namespaces::setup_namespaces(network)
                    .unwrap_or_else(|e| die(format!("namespace setup failed: {e}"))),
                ForkAndTie => fork_namespace_child(),
                OpenSources { mounts } => {
                    opened = sources::open(&plan.policy, mounts).unwrap_or_else(|e| die(e));
                }
                Root => filesystem::setup_rootfs(&plan.policy, &opened)
                    .unwrap_or_else(|e| die(format!("rootfs setup failed: {e}"))),
                FullRules => {
                    let set = landlock::landlock_full(&plan.policy, &opened)
                        .unwrap_or_else(|e| die(format!("landlock failed: {e}")));
                    rules = Some(Rules::Full(set));
                    // A handle of a host folder leads a command around the jail's root.
                    opened.clear();
                }
                HomeLinks => {
                    // The home is a write grant here, so its handle is open.
                    let home = plan::paths::grant_source(&plan.policy, &plan.policy.home);
                    filesystem::home_links::make(&plan.policy, &opened, || {
                        opened.get(home).ok_or(Errno::ENOENT)?.try_clone()
                    });
                }
                PartialRules => {
                    let set = landlock::landlock_partial(&plan.policy, &opened)
                        .unwrap_or_else(|e| die(format!("landlock failed: {e}")));
                    rules = Some(Rules::Partial(set));
                    opened.clear();
                }
                Scopes(scopes) => landlock::scope_to_jail(scopes)
                    .unwrap_or_else(|e| die(format!("landlock scope failed: {e}"))),
                Seccomp => {
                    seccomp::apply_seccomp().unwrap_or_else(|e| die(format!("seccomp failed: {e}")))
                }
                Unconfined => {
                    crate::warn_unconfined();
                    rules = Some(Rules::Unconfined);
                }
            }
        }
        if let Ok((soft, hard)) = raised {
            setrlimit(files, soft, hard)
                .unwrap_or_else(|e| die(format!("RLIMIT_NOFILE failed: {e}")));
        }
        if let Err(e) = process::hide_from_children() {
            die(format!("PR_SET_DUMPABLE failed: {e}"));
        }
        Self(rules.expect("each plan selects the session rules"))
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
        Ok(Owner {
            children: Some(children),
            clear_capabilities: !matches!(self.0, Rules::Unconfined),
        })
    }

    pub fn once(self) -> Owner<'static> {
        if let Err(e) = self.restrict() {
            die(format!("landlock failed: {e}"));
        }
        Owner {
            children: None,
            clear_capabilities: !matches!(self.0, Rules::Unconfined),
        }
    }
}

/// A job borrows its worker's subreaper. A one-shot launcher owns a process group.
/// `clear_capabilities` is false only under `none`.
pub struct Owner<'a> {
    children: Option<&'a mut Children>,
    clear_capabilities: bool,
}

fn fork_namespace_child() {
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
        }
        Err(e) => die(format!("fork failed: {e}")),
    }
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

    /// Reap each child that has ended, except `owed`: its pid must stay reserved until its
    /// job's answer reports it.
    pub fn reap_ended(&mut self, owed: Option<i32>) -> io::Result<()> {
        for pid in self.pids()? {
            if Some(pid) != owed && !matches!(wait::observe(pid), Ok(WaitStatus::StillAlive)) {
                let _ = wait::reap(pid);
            }
        }
        Ok(())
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
                    let _ = wait::kill(pid);
                    let _ = wait::reap(pid);
                }
            }
            std::thread::sleep(Duration::from_millis(10));
        }
    }
}

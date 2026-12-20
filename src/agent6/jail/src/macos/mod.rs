// SPDX-License-Identifier: Apache-2.0
//! A private session separates job groups. It does not confine the command.

use std::io;
use std::os::unix::process::CommandExt;
use std::process::{Child, Command, ExitStatus};
use std::time::Instant;

use serde_json::{json, Value};

use crate::owner::{CommandOwner, Completion};

#[cfg(test)]
mod tests;
pub mod wait;

pub struct Owner {
    leader: Option<i32>,
    observed: Option<ExitStatus>,
}

/// SIG_IGN would let the kernel reap workers and commands before their owners.
pub fn initialize() {
    if unsafe { libc::signal(libc::SIGCHLD, libc::SIG_DFL) } == libc::SIG_ERR {
        crate::die(format!("reset SIGCHLD: {}", io::Error::last_os_error()));
    }
}

impl Owner {
    /// Only a fresh worker can become the session leader. Its command leads a
    /// different group in that session, which no sibling job can join.
    pub fn new() -> io::Result<Self> {
        nix::unistd::setsid().map_err(crate::io_err)?;
        Ok(Self {
            leader: None,
            observed: None,
        })
    }

    fn stop(&mut self) -> Completion {
        // Take the only authority to signal before any path can reap the leader.
        stop_group(self.leader.take().expect("owned group"), self.observed)
    }
}

impl CommandOwner for Owner {
    type Watch = wait::Watch;

    fn prepare_child(&self, cmd: &mut Command, _memory_limit_mib: u64) {
        cmd.process_group(0);
    }

    fn started(&mut self, pid: i32) {
        self.leader = Some(pid);
    }

    fn running(&mut self, pid: i32) -> bool {
        match wait::observe(pid) {
            Ok(None) => true,
            Ok(status) => {
                self.observed = status;
                false
            }
            Err(_) => false,
        }
    }

    fn finish(&mut self, _child: Child) -> io::Result<Completion> {
        Ok(self.stop())
    }

    const STOP_ON_EXIT: bool = true;

    fn background_status(&mut self, pid: i32, stop: bool) -> Value {
        if !stop && self.running(pid) {
            return json!({"running": true, "returncode": null});
        }
        let end = self.stop();
        json!({
            "running": false,
            "returncode": end.status.map(crate::exit_code),
            "error": end.error.unwrap_or_default(),
        })
    }

    fn cleanup(&mut self) -> io::Result<Vec<i32>> {
        if self.leader.is_some() {
            if let Some(error) = self.stop().error {
                return Err(io::Error::other(error));
            }
        }
        Ok(Vec::new())
    }
}

impl Drop for Owner {
    fn drop(&mut self) {
        // Channel loss can occur on a write too, including the initial handoff.
        if let Err(e) = self.cleanup() {
            eprintln!("agent6-jail: {e}");
        }
    }
}

fn unconfirmed(status: Option<ExitStatus>, cause: impl std::fmt::Display) -> Completion {
    Completion {
        status,
        survivors: Vec::new(),
        error: Some(format!("process group cleanup unconfirmed: {cause}")),
    }
}

fn stop_group(pid: i32, observed: Option<ExitStatus>) -> Completion {
    let observed = match wait::observe(pid) {
        Ok(status) => observed.or(status),
        // In particular, ECHILD means there is no longer a held identity to signal.
        Err(e) => return unconfirmed(observed, e),
    };
    let signal = unsafe { libc::killpg(pid, libc::SIGKILL) };
    let failed = (signal < 0).then(io::Error::last_os_error);
    let deadline = Instant::now() + crate::STOP_TIMEOUT;
    loop {
        match wait::reap(pid) {
            Ok(Some(status)) => {
                // A group with no live members can already be gone on normal exit.
                if let Some(error) = failed.filter(|e| e.raw_os_error() != Some(libc::ESRCH)) {
                    return unconfirmed(Some(status), error);
                }
                return Completion {
                    status: Some(status),
                    survivors: Vec::new(),
                    error: None,
                };
            }
            Ok(None) => {}
            Err(e) if e.kind() == io::ErrorKind::Interrupted => {}
            Err(e) => return unconfirmed(observed, e),
        }
        if Instant::now() >= deadline {
            return unconfirmed(observed, "group leader not reaped within 5 seconds");
        }
        let wake = crate::poll::next_check().min(deadline);
        std::thread::sleep(wake.saturating_duration_since(Instant::now()));
    }
}

// SPDX-License-Identifier: Apache-2.0
//! A private session separates job groups. It does not confine the command.

use std::ffi::OsString;
use std::fs::File;
use std::io::{self, Read};
use std::os::unix::fs::{MetadataExt, OpenOptionsExt};
use std::os::unix::process::CommandExt;
use std::process::{Child, Command, ExitStatus};
use std::time::Instant;

use serde_json::{json, Value};

use crate::owner::{CommandOwner, Completion};
use crate::Policy;

#[cfg(test)]
mod tests;
pub mod wait;

/// Only a validated serving policy can enter the shared supervisor.
pub struct Session(());

impl Session {
    pub fn new(policy: &Policy) -> io::Result<Self> {
        if policy.isolation != "none" || policy.mode != "serve" {
            return Err(io::Error::other(
                "macOS requires isolation = \"none\" and mode = \"serve\"",
            ));
        }
        if !matches!(policy.network.as_str(), "host" | "none") {
            return Err(io::Error::other(
                "macOS accepts network = \"host\" or \"none\"; neither restricts access",
            ));
        }
        check_memory(policy.memory_limit_mib)?;
        Ok(Self(()))
    }
}

/// Refuse Linux services before waiting for policy bytes on stdin.
pub fn check_args(args: &[OsString]) -> io::Result<()> {
    if !args.is_empty() {
        return Err(io::Error::other("the macOS launcher takes no arguments"));
    }
    Ok(())
}

/// Serde also accepts positional arrays, which name no isolation field.
pub fn check_frame(input: &[u8]) -> io::Result<()> {
    if !input.trim_ascii_start().starts_with(b"{") || !input.ends_with(b"\n") {
        return Err(io::Error::other(
            "macOS requires a newline-terminated JSON policy object",
        ));
    }
    Ok(())
}

pub fn check_memory(limit: u64) -> io::Result<()> {
    if limit != 0 {
        return Err(io::Error::other(
            "macOS requires memory_limit_mib = 0 (no cap)",
        ));
    }
    Ok(())
}

pub fn random_hex(bytes: usize) -> io::Result<String> {
    let mut nonce = vec![0u8; bytes];
    File::open("/dev/urandom")?.read_exact(&mut nonce)?;
    Ok(nonce.iter().map(|b| format!("{b:02x}")).collect())
}

pub fn open_capture() -> io::Result<File> {
    // No O_TMPFILE on macOS. Never consult TMPDIR or the command's workspace.
    let path = format!("/tmp/agent6-{}", random_hex(16)?);
    let file = File::options()
        .read(true)
        .write(true)
        .create_new(true)
        .custom_flags(libc::O_CLOEXEC)
        .mode(0o600)
        .open(&path)?;
    std::fs::remove_file(path)?;
    if file.metadata()?.nlink() != 0 {
        return Err(io::Error::other("capture file still has a link"));
    }
    Ok(file)
}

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

// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Eric Lesiuta
//! Wait for a process to end, a descriptor to be readable, or a deadline, without sleeping.

use std::io;
use std::os::fd::{AsRawFd, FromRawFd, OwnedFd, RawFd};
use std::time::Instant;

use nix::sys::signal::Signal;
use nix::sys::wait::{waitid, waitpid, Id, WaitPidFlag, WaitStatus};
use nix::unistd::Pid;

use crate::owner::ExitWatch;

/// A descriptor that reads as ready once its process has ended (`pidfd_open`, Linux 5.3).
pub struct Watch {
    pid: i32,
    fd: OwnedFd,
}

impl ExitWatch for Watch {
    /// Open a handle to `pid`: an unreaped child, so the pid cannot name another process.
    fn open(pid: libc::pid_t) -> io::Result<Self> {
        let fd = unsafe { libc::syscall(libc::SYS_pidfd_open, pid, 0) };
        if fd < 0 {
            return Err(io::Error::last_os_error());
        }
        Ok(Self {
            pid,
            fd: unsafe { OwnedFd::from_raw_fd(fd as RawFd) },
        })
    }

    fn wait(&self, control: RawFd, deadline: Option<Instant>) -> io::Result<()> {
        crate::poll::until(&[self.as_raw_fd(), control], deadline)?;
        Ok(())
    }
}

impl Watch {
    /// Worker exits are for cleanup only. The channel carries the command status.
    pub fn reap_if_done(&self) -> bool {
        !matches!(reap(self.pid), Ok(WaitStatus::StillAlive))
    }
}

impl AsRawFd for Watch {
    fn as_raw_fd(&self) -> RawFd {
        self.fd.as_raw_fd()
    }
}

/// WNOWAIT keeps the pid reserved through teardown, including on normal exit.
pub fn observe(pid: i32) -> nix::Result<WaitStatus> {
    let held = WaitPidFlag::WEXITED | WaitPidFlag::WNOHANG | WaitPidFlag::WNOWAIT;
    waitid(Id::Pid(Pid::from_raw(pid)), held)
}

pub fn reap(pid: i32) -> nix::Result<WaitStatus> {
    waitpid(Pid::from_raw(pid), Some(WaitPidFlag::WNOHANG))
}

pub fn wait_exec(pid: i32, on_terminal: bool) -> nix::Result<WaitStatus> {
    let flags = on_terminal.then_some(WaitPidFlag::WUNTRACED);
    waitpid(Pid::from_raw(pid), flags)
}

pub fn kill(pid: i32) -> nix::Result<()> {
    nix::sys::signal::kill(Pid::from_raw(pid), Signal::SIGKILL)
}

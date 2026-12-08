// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Eric Lesiuta
//! Wait for a process to end, a descriptor to be readable, or a deadline, without sleeping.

use std::io;
use std::os::fd::{AsRawFd, FromRawFd, OwnedFd, RawFd};
use std::time::Instant;

/// A descriptor that reads as ready once its process has ended (`pidfd_open`, Linux 5.3).
pub struct Pidfd(OwnedFd);

impl Pidfd {
    /// Open a handle to `pid`: an unreaped child, so the pid cannot name another process.
    pub fn open(pid: libc::pid_t) -> io::Result<Self> {
        let fd = unsafe { libc::syscall(libc::SYS_pidfd_open, pid, 0) };
        if fd < 0 {
            return Err(io::Error::last_os_error());
        }
        Ok(Self(unsafe { OwnedFd::from_raw_fd(fd as RawFd) }))
    }
}

impl AsRawFd for Pidfd {
    fn as_raw_fd(&self) -> RawFd {
        self.0.as_raw_fd()
    }
}

/// Block until one of `fds` is readable or hung up, or `deadline` passes, and say which are.
///
/// A negative descriptor is left out. A signal ends the wait early with none ready, so every
/// caller rechecks its own state after a wake.
pub fn until(fds: &[RawFd], deadline: Option<Instant>) -> io::Result<Vec<bool>> {
    let mut polled: Vec<_> = fds
        .iter()
        .map(|&fd| libc::pollfd {
            fd,
            events: libc::POLLIN,
            revents: 0,
        })
        .collect();
    // Rounded up: a wake a fraction of a millisecond early would poll again at once.
    let timeout = deadline.map_or(-1, |at| {
        let left = at.saturating_duration_since(Instant::now()).as_nanos();
        left.div_ceil(1_000_000).min(i32::MAX as u128) as i32
    });
    if unsafe { libc::poll(polled.as_mut_ptr(), polled.len() as libc::nfds_t, timeout) } < 0 {
        let e = io::Error::last_os_error();
        return match e.kind() {
            io::ErrorKind::Interrupted => Ok(vec![false; fds.len()]),
            _ => Err(e),
        };
    }
    if polled.iter().any(|p| p.revents & libc::POLLNVAL != 0) {
        return Err(io::Error::other("waited on a descriptor that is not open"));
    }
    Ok(polled.iter().map(|p| p.revents != 0).collect())
}

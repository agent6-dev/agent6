// SPDX-License-Identifier: Apache-2.0
//! Descriptor waits shared by command and supervisor loops.

use std::io;
use std::os::fd::RawFd;
use std::time::{Duration, Instant};

pub fn next_check() -> Instant {
    Instant::now() + Duration::from_millis(20)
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

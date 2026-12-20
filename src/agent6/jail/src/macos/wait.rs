// SPDX-License-Identifier: Apache-2.0
//! Darwin has waitid but no pidfd. Check the child between bounded control waits.

use std::io;
use std::os::fd::RawFd;
use std::os::unix::process::ExitStatusExt;
use std::process::ExitStatus;
use std::time::Instant;

use crate::owner::ExitWatch;

pub struct Watch(i32);

impl ExitWatch for Watch {
    fn open(pid: i32) -> io::Result<Self> {
        Ok(Self(pid))
    }

    fn wait(&self, control: RawFd, deadline: Option<Instant>) -> io::Result<()> {
        let next = crate::poll::next_check();
        crate::poll::until(&[control], Some(deadline.map_or(next, |at| at.min(next))))?;
        Ok(())
    }
}

impl Watch {
    pub fn reap_if_done(&self) -> bool {
        matches!(reap(self.0), Ok(Some(_)))
    }
}

/// WNOWAIT leaves an exited group leader's pid reserved until the group signal.
pub fn observe(pid: i32) -> io::Result<Option<ExitStatus>> {
    let flags = libc::WEXITED | libc::WNOHANG | libc::WNOWAIT;
    // WNOHANG can leave the whole structure untouched if the child is running.
    let mut info: libc::siginfo_t = unsafe { std::mem::zeroed() };
    while unsafe { libc::waitid(libc::P_PID, pid as libc::id_t, &mut info, flags) } < 0 {
        let error = io::Error::last_os_error();
        if error.kind() != io::ErrorKind::Interrupted {
            return Err(error);
        }
    }
    #[cfg(target_os = "macos")]
    let (seen, status) = (info.si_pid, info.si_status);
    #[cfg(target_os = "linux")]
    let (seen, status) = unsafe { (info.si_pid(), info.si_status()) };
    if seen == 0 {
        return Ok(None);
    }
    if seen != pid {
        return Err(io::Error::other("waitid returned a different child"));
    }
    let raw = match info.si_code {
        libc::CLD_EXITED => status << 8,
        libc::CLD_KILLED | libc::CLD_DUMPED => status,
        _ => return Err(io::Error::other("waitid did not report an exit")),
    };
    Ok(Some(ExitStatus::from_raw(raw)))
}

pub fn reap(pid: i32) -> io::Result<Option<ExitStatus>> {
    let mut status = 0;
    match unsafe { libc::waitpid(pid, &mut status, libc::WNOHANG) } {
        -1 => Err(io::Error::last_os_error()),
        0 => Ok(None),
        _ if libc::WIFEXITED(status) || libc::WIFSIGNALED(status) => {
            Ok(Some(ExitStatus::from_raw(status)))
        }
        _ => Ok(None),
    }
}

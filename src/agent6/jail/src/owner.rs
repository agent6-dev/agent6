// SPDX-License-Identifier: Apache-2.0
//! A job's command status and cleanup result are independent.

use std::io;
use std::os::fd::RawFd;
use std::process::{Child, Command, ExitStatus};
use std::time::Instant;

use serde_json::Value;

pub struct Completion {
    pub status: Option<ExitStatus>,
    pub survivors: Vec<i32>,
    pub error: Option<String>,
}

pub trait ExitWatch: Sized {
    fn open(pid: i32) -> io::Result<Self>;
    fn wait(&self, control: RawFd, deadline: Option<Instant>) -> io::Result<()>;
}

/// The build selects one owner. Tests can drive the same worker with either owner.
pub trait CommandOwner {
    type Watch: ExitWatch;

    fn prepare_child(&self, cmd: &mut Command, memory_limit_mib: u64);
    fn started(&mut self, _pid: i32) {}
    fn running(&mut self, pid: i32) -> bool;
    fn finish(&mut self, child: Child) -> io::Result<Completion>;

    /// Linux retains background descendants until stop. A group owner needs to
    /// notice completion even without a request, before releasing the leader.
    const STOP_ON_EXIT: bool = false;
    fn background_status(&mut self, pid: i32, stop: bool) -> Value;
    fn cleanup(&mut self) -> io::Result<Vec<i32>>;

    /// Reap the adopted descendants that have ended, never `owed`, whose status its job's
    /// answer still needs, and say when to reap again.
    fn reap_adopted(&mut self, _owed: Option<i32>) -> io::Result<Option<Instant>> {
        Ok(None)
    }
}

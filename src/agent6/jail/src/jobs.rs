// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Eric Lesiuta
//! Private job channels carry command results, independent of the worker exit status.

use std::fs::File;
use std::io::{self, BufRead, Read, Write};
use std::os::fd::{AsRawFd, RawFd};
use std::os::unix::fs::FileExt;
use std::os::unix::net::UnixStream;
use std::path::Path;
use std::time::{Duration, Instant};

use nix::unistd::{fork, ForkResult};
use serde_json::{json, Value};

use crate::owner::{CommandOwner, ExitWatch};
use crate::system::{self, wait};
use crate::{capture, session, ChildSpec};

#[cfg(target_os = "linux")]
pub mod spawn;

// Allow five seconds for group teardown, two for capture and one for the reply.
const WORKER_GRACE: Duration = Duration::from_secs(8);

struct Process {
    ended: wait::Watch,
    channel: io::BufReader<UnixStream>,
}

pub struct Job {
    process: Option<Process>,
    stopped: Option<Value>,
    observed: Option<i32>,
    capture_error: String,
    // The first channel loss names the cause; a later error on the dead channel repeats it.
    lost: Option<String>,
    log: File,
}

impl Job {
    pub fn fd(&self) -> Option<RawFd> {
        self.process
            .as_ref()
            .map(|p| p.channel.get_ref().as_raw_fd())
    }

    fn channel(&mut self) -> io::Result<&mut io::BufReader<UnixStream>> {
        self.process
            .as_mut()
            .map(|p| &mut p.channel)
            .ok_or_else(|| io::Error::other("job supervisor is closed"))
    }

    pub fn spawn(
        spec: &ChildSpec<'_>,
        cwd: &Path,
        background: bool,
        session: &system::Session,
        sibling_fds: &[RawFd],
    ) -> io::Result<Self> {
        let log = system::open_capture()?;
        let (parent, child) = UnixStream::pair()?;
        match unsafe { fork() }.map_err(crate::io_err)? {
            ForkResult::Parent { child: pid } => {
                drop(child);
                Self::from_worker(pid.as_raw(), parent, log)
            }
            ForkResult::Child => {
                drop(parent);
                leave_supervisor(sibling_fds);
                let result = worker(child, spec, cwd, background, session, log);
                if let Err(e) = result {
                    eprintln!("agent6-jail: job supervisor: {e}");
                }
                std::process::exit(0);
            }
        }
    }

    pub fn from_worker(pid: i32, channel: UnixStream, log: File) -> io::Result<Self> {
        #[cfg(target_os = "linux")]
        channel.set_read_timeout(Some(Duration::from_secs(7)))?;
        #[cfg(target_os = "macos")]
        {
            channel.set_read_timeout(Some(WORKER_GRACE))?;
            channel.set_write_timeout(Some(WORKER_GRACE))?;
        }
        Ok(Self {
            process: Some(Process {
                ended: wait::Watch::open(pid)?,
                channel: io::BufReader::new(channel),
            }),
            stopped: None,
            observed: None,
            capture_error: String::new(),
            lost: None,
            log,
        })
    }

    pub fn receive(&mut self) -> io::Result<Value> {
        let mut line = Vec::new();
        self.channel()?
            .by_ref()
            .take(session::ANSWER_LIMIT as u64 + 1)
            .read_until(b'\n', &mut line)?;
        if line.last() != Some(&b'\n') || line.len() > session::ANSWER_LIMIT {
            return Err(io::Error::other(
                "job outcome unknown: supervisor channel ended or exceeded its frame limit",
            ));
        }
        let mut answer: Value = serde_json::from_slice(&line)?;
        if let Some(code) = self.observed {
            answer["returncode"] = code.into();
        } else if let Some(code) = answer.get("returncode").and_then(Value::as_i64) {
            self.observed = Some(code as i32);
        }
        if let Some(error) = answer.get("capture_error").and_then(Value::as_str) {
            if !error.is_empty() {
                self.capture_error = error.to_owned();
            }
        }
        Ok(answer)
    }

    pub fn initial(
        &mut self,
        active: &mut session::Active<'_>,
        spec: &ChildSpec<'_>,
        background: bool,
    ) -> io::Result<Value> {
        let channel_fd = self
            .fd()
            .ok_or_else(|| io::Error::other("job supervisor is closed"))?;
        let mut deadline = None;
        if cfg!(target_os = "macos") {
            let first = [spec.timeout_s, spec.checkin_s]
                .into_iter()
                .filter(|seconds| *seconds > 0.0)
                .min_by(f64::total_cmp);
            let seconds = if background { Some(0.0) } else { first };
            deadline = seconds
                .and_then(|s| Duration::try_from_secs_f64(s).ok())
                .and_then(|d| Instant::now().checked_add(d))
                .and_then(|at| at.checked_add(WORKER_GRACE));
        }
        loop {
            let control = active.poll();
            match control {
                session::Control::Continue | session::Control::Terminate => {}
                session::Control::Cancel => self.channel()?.get_mut().write_all(b"c")?,
                session::Control::Closed => self.channel()?.get_mut().write_all(b"s")?,
            }
            if cfg!(target_os = "macos")
                && matches!(control, session::Control::Closed | session::Control::Cancel)
            {
                let stop = Instant::now() + WORKER_GRACE;
                deadline = Some(deadline.map_or(stop, |at| at.min(stop)));
            }
            // A closed stdin reads as ready for good, so the wait leaves it out. Frames
            // past the ones a poll reads stay in its buffer, unseen by poll(2): no wait then.
            let (stdin, wake_at) = match control {
                session::Control::Closed => (-1, deadline),
                _ => (0, active.buffered().then(Instant::now).or(deadline)),
            };
            if crate::poll::until(&[channel_fd, stdin], wake_at)?[0] {
                let mut answer = self.receive()?;
                if cfg!(target_os = "macos") && answer.get("returncode").is_some() {
                    self.close(&mut answer);
                    if let Some(error) = answer["error"].as_str() {
                        if answer["returncode"].is_null() || control == session::Control::Closed {
                            return Err(io::Error::other(error.to_owned()));
                        }
                    }
                }
                return Ok(answer);
            }
            if deadline.is_some_and(|at| Instant::now() >= at) {
                return Err(io::Error::other(
                    "job outcome and cleanup unconfirmed: worker missed its response deadline",
                ));
            }
        }
    }

    pub fn status(&mut self) -> Value {
        if let Some(stopped) = &self.stopped {
            return json!({"running": false, "returncode": stopped["returncode"], "error": stopped["error"].as_str().unwrap_or(""), "capture_error": stopped["capture_error"].as_str().unwrap_or("")});
        }
        match self.exchange(b"p") {
            Ok(answer) => answer,
            Err(error) => self.lost(error),
        }
    }

    pub fn stop(&mut self) -> Value {
        if let Some(answer) = &self.stopped {
            return answer.clone();
        }
        let mut answer = match self.exchange(b"s") {
            Ok(answer) => answer,
            Err(error) => self.lost(error),
        };
        self.close(&mut answer);
        self.stopped = Some(answer.clone());
        answer
    }

    fn close(&mut self, answer: &mut Value) {
        if self.reap() || cfg!(target_os = "linux") {
            return;
        }
        answer["stopped"] = false.into();
        if answer["error"].as_str().is_none_or(str::is_empty) {
            let error = "job cleanup unconfirmed: could not reap worker";
            answer["error"] = error.into();
            if let Some(stderr) = answer["stderr"].as_str() {
                answer["stderr"] = format!("{stderr}\n[agent6-jail] {error}").into();
            }
        }
    }

    pub fn read(&mut self, offset: u64, limit: usize) -> io::Result<Value> {
        if limit == 0 || limit > 65536 {
            return Err(io::Error::other(
                "read limit must be between 1 and 65536 bytes",
            ));
        }
        let status = self.status();
        let capture_error = ["capture_error", "error"]
            .iter()
            .filter_map(|key| status[*key].as_str())
            .filter(|error| !error.is_empty())
            .collect::<Vec<_>>()
            .join("; ");
        let size = self.log.metadata()?.len();
        if offset > size {
            return Err(io::Error::other("read offset exceeds capture size"));
        }
        let mut data = vec![0; limit.min((size - offset) as usize)];
        let count = self.log.read_at(&mut data, offset)?;
        data.truncate(count);
        Ok(
            json!({"offset": offset, "next_offset": offset + count as u64, "size": size, "data": data,
                "capture_error": capture_error}),
        )
    }

    /// Shut the channel and reap the worker. An unreaped worker stays held for a later try.
    pub fn reap(&mut self) -> bool {
        let reaped = self.process.as_mut().is_none_or(Process::shutdown);
        if reaped {
            self.process = None;
        }
        reaped
    }

    /// Hand over a worker that outlived its reap: the request loop reaps it once it ends.
    #[cfg(target_os = "linux")]
    pub fn late(&mut self) -> Option<wait::Watch> {
        self.process.take().map(|process| process.ended)
    }

    fn exchange(&mut self, command: &[u8]) -> io::Result<Value> {
        self.channel()?.get_mut().write_all(command)?;
        self.receive()
    }

    fn lost(&mut self, error: io::Error) -> Value {
        let reason = self
            .lost
            .get_or_insert_with(|| format!("job outcome or cleanup unknown: {error}"))
            .clone();
        json!({"running": false, "stopped": false, "returncode": self.observed,
            "error": reason, "capture_error": self.capture_error})
    }
}

impl Drop for Job {
    fn drop(&mut self) {
        self.reap();
    }
}

impl Process {
    fn shutdown(&mut self) -> bool {
        // EOF tells the worker to clean up, even after the session supervisor dies.
        let _ = self.channel.get_mut().shutdown(std::net::Shutdown::Both);
        let deadline = Instant::now() + Duration::from_secs(1);
        while !self.ended.reap_if_done() {
            if Instant::now() >= deadline || self.ended.wait(-1, Some(deadline)).is_err() {
                return false;
            }
        }
        true
    }
}

fn send(channel: &mut UnixStream, value: &Value) -> io::Result<()> {
    let mut bytes = serde_json::to_vec(value)?;
    bytes.push(b'\n');
    channel.write_all(&bytes)
}

pub fn control(channel: &mut UnixStream) -> session::Control {
    let mut byte = [0];
    match channel.read(&mut byte) {
        Ok(1) if byte[0] == b'c' => session::Control::Cancel,
        Ok(1) if byte[0] == b't' => session::Control::Terminate,
        Err(e) if e.kind() == io::ErrorKind::WouldBlock => session::Control::Continue,
        _ => session::Control::Closed,
    }
}

#[cfg(target_os = "linux")]
fn worker(
    channel: UnixStream,
    spec: &ChildSpec<'_>,
    cwd: &Path,
    background: bool,
    session: &system::Session,
    log: File,
) -> io::Result<()> {
    let mut children = system::Children::own()?;
    let result = (|| {
        let mut owner = session.job_owner(&mut children)?;
        captured_worker(channel, spec, cwd, background, &mut owner, log)
    })();
    let cleanup = children.stop();
    if let Ok(survivors) = &cleanup {
        if !survivors.is_empty() {
            eprintln!("agent6-jail: owned descendants survived: {survivors:?}");
        }
    }
    result.and(cleanup.map(|_| ()))
}

#[cfg(target_os = "macos")]
fn worker(
    channel: UnixStream,
    spec: &ChildSpec<'_>,
    cwd: &Path,
    background: bool,
    _session: &system::Session,
    log: File,
) -> io::Result<()> {
    let mut owner = system::Owner::new()?;
    captured_worker(channel, spec, cwd, background, &mut owner, log)
}

pub fn captured_worker(
    mut channel: UnixStream,
    spec: &ChildSpec<'_>,
    cwd: &Path,
    background: bool,
    owner: &mut impl CommandOwner,
    log: File,
) -> io::Result<()> {
    #[cfg(target_os = "macos")]
    channel.set_write_timeout(Some(WORKER_GRACE))?;
    channel.set_nonblocking(true)?;
    let captured = capture::Capture::new(Some(log));
    let mut answer = crate::run_child(
        spec,
        cwd,
        Some(&mut channel),
        owner,
        crate::Streams::Captured(&captured),
        background,
    )
    .unwrap_or_else(|e| {
        json!({
            "returncode": 127,
            "stdout": "",
            "stderr": format!("child execution failed: {e}"),
            "exec_failed": true,
        })
    });
    channel.set_nonblocking(false)?;
    let Some(pid) = answer.get("pid").and_then(Value::as_i64) else {
        answer["survivors"] = owner.cleanup()?.into();
        send(&mut channel, &answer)?;
        return Ok(());
    };
    answer.as_object_mut().unwrap().remove("pid");
    send(&mut channel, &answer)?;
    monitor(channel, pid as i32, owner, &captured)
}

fn monitor<O: CommandOwner>(
    mut channel: UnixStream,
    pid: i32,
    owner: &mut O,
    captured: &capture::Capture,
) -> io::Result<()> {
    let mut final_status = None;
    loop {
        let reap_at = owner.reap_adopted(final_status.is_none().then_some(pid))?;
        // A group owner must notice exit even when nobody asks for status.
        let notice_at = (O::STOP_ON_EXIT && final_status.is_none()).then(crate::poll::next_check);
        let requested = match notice_at.into_iter().chain(reap_at).min() {
            Some(at) => crate::poll::until(&[channel.as_raw_fd()], Some(at))?[0],
            None => true,
        };
        let mut command = [0];
        if requested && channel.read(&mut command)? == 0 {
            return Ok(());
        }
        if command[0] == b'c' {
            continue;
        }
        if final_status.is_none() && (requested || O::STOP_ON_EXIT) {
            let status = owner.background_status(pid, false);
            if status["running"] == false {
                // The last output can still be in a pipe when the leader exits.
                if O::STOP_ON_EXIT {
                    captured.finish();
                } else {
                    captured.wait_for_end();
                }
                final_status = Some(status);
            }
        }
        if !requested {
            continue;
        }
        if command[0] == b's' {
            let drained = final_status.is_some() && O::STOP_ON_EXIT;
            let status = final_status.unwrap_or_else(|| owner.background_status(pid, true));
            let survivors = owner.cleanup()?;
            if !drained {
                captured.finish();
            }
            let mut answer = json!({
                "stopped": survivors.is_empty(),
                "returncode": status["returncode"],
                "survivors": survivors,
                "capture_error": captured.error(),
            });
            if O::STOP_ON_EXIT && status["error"].as_str().is_some_and(|s| !s.is_empty()) {
                answer["stopped"] = false.into();
                answer["error"] = status["error"].clone();
            }
            return send(&mut channel, &answer);
        }
        let mut status = final_status
            .clone()
            .unwrap_or_else(|| json!({"running": true, "returncode": null}));
        status["capture_error"] = captured.error().into();
        send(&mut channel, &status)?;
    }
}

/// In a forked worker: drop the supervisor's descriptors a worker must not hold.
fn leave_supervisor(inherited: &[RawFd]) {
    // No sibling or host channel may keep another job alive or expose responses.
    for fd in inherited {
        unsafe { libc::close(*fd) };
    }
    unsafe {
        let null = libc::open(c"/dev/null".as_ptr(), libc::O_RDWR);
        if null < 0 || libc::dup2(null, 0) < 0 || libc::dup2(null, 1) < 0 {
            std::process::exit(1);
        }
        libc::close(null);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A channel lost to ECONNRESET keeps that cause when a later write fails with EPIPE.
    #[test]
    fn a_lost_job_keeps_the_first_cause() {
        let mut job = Job {
            process: None,
            stopped: None,
            observed: Some(0),
            capture_error: "output capture failed: File too large".into(),
            lost: None,
            log: File::open("/dev/null").unwrap(),
        };
        let first = job.lost(io::Error::from_raw_os_error(libc::ECONNRESET));
        let second = job.lost(io::Error::from_raw_os_error(libc::EPIPE));
        assert_eq!(first["error"], second["error"]);
        assert!(first["error"]
            .as_str()
            .unwrap()
            .contains("Connection reset"));
        assert_eq!(job.status()["error"], first["error"]);
        assert_eq!(job.stop()["error"], first["error"]);
        assert_eq!(
            job.status()["capture_error"],
            "output capture failed: File too large"
        );
    }

    /// A worker that answers and outlives the reap deadline marks the answer and stays held.
    #[cfg(target_os = "macos")]
    #[test]
    fn an_unreaped_worker_marks_its_answer_and_stays_held_for_a_later_reap() {
        let (channel, _worker_end) = UnixStream::pair().unwrap();
        let mut worker = std::process::Command::new("sleep")
            .arg("30")
            .spawn()
            .unwrap();
        let log = File::open("/dev/null").unwrap();
        let mut job = Job::from_worker(worker.id() as i32, channel, log).unwrap();
        let mut answer = json!({"returncode": 0, "stderr": ""});
        job.close(&mut answer);
        assert_eq!(answer["returncode"], 0);
        assert_eq!(answer["stopped"], false);
        assert_eq!(
            answer["error"],
            "job cleanup unconfirmed: could not reap worker"
        );
        assert!(job.fd().is_some());
        worker.kill().unwrap();
        assert!(job.reap());
        assert!(job.fd().is_none());
        // The job reaped it already: this wait answers ECHILD.
        assert!(worker.wait().is_err());
    }
}

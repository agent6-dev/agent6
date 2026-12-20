// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Eric Lesiuta
//! Private job channels carry command results, independent of the worker exit status.

use std::ffi::OsStr;
use std::fs::File;
use std::io::{self, BufRead, Read, Write};
use std::os::fd::{AsRawFd, OwnedFd, RawFd};
use std::os::unix::ffi::OsStrExt;
use std::os::unix::fs::FileExt;
use std::os::unix::net::UnixStream;
use std::path::Path;
use std::time::{Duration, Instant};

use nix::unistd::{fork, ForkResult};
use serde::Deserialize;
use serde_json::{json, Value};

use crate::owner::{CommandOwner, ExitWatch};
use crate::system::{self, wait};
use crate::{capture, session, ChildSpec};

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
        let Some(process) = self.process.take() else {
            return;
        };
        if process.shutdown() || cfg!(target_os = "linux") {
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_byte_string_is_one_character_per_byte() {
        let bytes: Bytes = serde_json::from_str(r#""\u0000a\u00ff""#).unwrap();
        assert_eq!(bytes.0, [0, b'a', 0xff]);
        assert!(serde_json::from_str::<Bytes>(r#""\u0100""#).is_err());
        assert!(serde_json::from_str::<Bytes>(r#""é""#).is_ok());
        assert!(serde_json::from_str::<Bytes>(r#""€""#).is_err());
    }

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
}

impl Drop for Job {
    fn drop(&mut self) {
        if let Some(process) = self.process.take() {
            process.shutdown();
        }
    }
}

impl Process {
    fn shutdown(mut self) -> bool {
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
        // A group owner must notice exit even when nobody asks for status.
        let requested = !O::STOP_ON_EXIT
            || final_status.is_some()
            || crate::poll::until(&[channel.as_raw_fd()], Some(crate::poll::next_check()))?[0];
        let mut command = [0];
        if requested && channel.read(&mut command)? == 0 {
            return Ok(());
        }
        if command[0] == b'c' {
            continue;
        }
        if final_status.is_none() {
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

/// A spawned command, as its caller asks for it on the channel.
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct SpawnRequest {
    argv: Vec<Bytes>,
    env: Vec<(Bytes, Bytes)>,
    cwd: Bytes,
    timeout_s: f64,
    memory_limit_mib: u64,
}

/// A byte string: a JSON string of one character per byte, U+0000 to U+00FF.
#[derive(Deserialize)]
#[serde(try_from = "String")]
struct Bytes(Vec<u8>);

impl TryFrom<String> for Bytes {
    type Error = &'static str;

    fn try_from(text: String) -> Result<Self, Self::Error> {
        text.chars()
            .map(u8::try_from)
            .collect::<Result<_, _>>()
            .map(Self)
            .map_err(|_| "a byte string holds only the characters U+0000 to U+00FF")
    }
}

impl Bytes {
    fn os(&self) -> &OsStr {
        OsStr::from_bytes(&self.0)
    }
}

/// Fork the worker of one spawned command; the caller's copies of `fds` close on return.
pub fn start_spawned(
    fds: [OwnedFd; 4],
    session: &system::Session,
    inherited: &[RawFd],
) -> io::Result<wait::Watch> {
    match unsafe { fork() }.map_err(crate::io_err)? {
        ForkResult::Parent { child } => wait::Watch::open(child.as_raw()),
        ForkResult::Child => {
            leave_supervisor(inherited);
            if let Err(e) = spawned(fds, session) {
                eprintln!("agent6-jail: spawn worker: {e}");
            }
            std::process::exit(0);
        }
    }
}

/// Run one command on its caller's stdin, stdout and stderr, and send its end on the channel.
///
/// The channel is close-on-exec: the command never holds it.
fn spawned(fds: [OwnedFd; 4], session: &system::Session) -> io::Result<()> {
    let [stdin, stdout, stderr, channel] = fds;
    let mut channel = UnixStream::from(channel);
    let mut children = system::Children::own()?;
    let outcome = (|| {
        let mut owner = session.job_owner(&mut children)?;
        channel.set_nonblocking(false)?;
        let request: SpawnRequest =
            serde_json::from_slice(&read_request(&channel)?).map_err(crate::io_err)?;
        let cwd = Path::new(request.cwd.os());
        if !cwd.is_absolute() {
            return Err(io::Error::other("spawn cwd must be an absolute path"));
        }
        let spec = ChildSpec {
            argv: request.argv.iter().map(Bytes::os).collect(),
            env: request.env.iter().map(|(k, v)| (k.os(), v.os())).collect(),
            memory_limit_mib: request.memory_limit_mib,
            timeout_s: request.timeout_s,
            checkin_s: 0.0,
        };
        channel.set_nonblocking(true)?;
        let given = crate::Streams::Given([stdin, stdout, stderr]);
        crate::run_child(&spec, cwd, Some(&mut channel), &mut owner, given, false)
    })();
    let end = outcome.unwrap_or_else(|e| match children.stop() {
        Ok(survivors) => json!({"error": e.to_string(), "survivors": survivors}),
        Err(cleanup) => json!({"error": format!("{e}; owned-process cleanup failed: {cleanup}")}),
    });
    channel.set_nonblocking(false)?;
    match send(&mut channel, &end) {
        // A closed channel is the caller's kill: nobody reads the end frame then.
        Err(e)
            if matches!(
                e.kind(),
                io::ErrorKind::BrokenPipe | io::ErrorKind::ConnectionReset
            ) =>
        {
            Ok(())
        }
        other => other,
    }
}

/// Read one newline-ended frame from a socket, leaving the control bytes after it unread.
fn read_request(channel: &UnixStream) -> io::Result<Vec<u8>> {
    let mut frame = Vec::new();
    let mut chunk = vec![0u8; 64 * 1024];
    loop {
        let peeked = unsafe {
            libc::recv(
                channel.as_raw_fd(),
                chunk.as_mut_ptr().cast(),
                chunk.len(),
                libc::MSG_PEEK,
            )
        };
        if peeked < 0 {
            let e = io::Error::last_os_error();
            if e.kind() == io::ErrorKind::Interrupted {
                continue;
            }
            return Err(e);
        }
        if peeked == 0 {
            return Err(io::Error::other("spawn channel closed before a request"));
        }
        let peeked = peeked as usize;
        let take = chunk[..peeked]
            .iter()
            .position(|b| *b == b'\n')
            .map_or(peeked, |i| i + 1);
        if frame.len() + take > session::FRAME_LIMIT {
            return Err(io::Error::other("spawn request exceeds 1048576 bytes"));
        }
        (&*channel).read_exact(&mut chunk[..take])?;
        frame.extend_from_slice(&chunk[..take]);
        if frame.ends_with(b"\n") {
            return Ok(frame);
        }
    }
}

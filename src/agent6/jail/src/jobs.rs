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

use nix::sys::wait::WaitStatus;
use nix::unistd::{fork, ForkResult};
use serde::Deserialize;
use serde_json::{json, Value};

use crate::system::{self, wait};
use crate::{capture, session, ChildSpec};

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
                parent.set_read_timeout(Some(Duration::from_secs(7)))?;
                Ok(Self {
                    process: Some(Process {
                        ended: wait::Watch::open(pid.as_raw())?,
                        channel: io::BufReader::new(parent),
                    }),
                    stopped: None,
                    observed: None,
                    capture_error: String::new(),
                    lost: None,
                    log,
                })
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
        let answer: Value = serde_json::from_slice(&line)?;
        if let Some(code) = answer.get("returncode").and_then(Value::as_i64) {
            self.observed = Some(code as i32);
        }
        if let Some(error) = answer.get("capture_error").and_then(Value::as_str) {
            if !error.is_empty() {
                self.capture_error = error.to_owned();
            }
        }
        Ok(answer)
    }

    pub fn initial(&mut self, active: &mut session::Active<'_>) -> io::Result<Value> {
        let channel_fd = self
            .fd()
            .ok_or_else(|| io::Error::other("job supervisor is closed"))?;
        loop {
            let control = active.poll();
            match control {
                session::Control::Continue | session::Control::Terminate => {}
                session::Control::Cancel => self.channel()?.get_mut().write_all(b"c")?,
                session::Control::Closed => self.channel()?.get_mut().write_all(b"s")?,
            }
            // A closed stdin reads as ready for good, so the wait leaves it out. Frames
            // past the ones a poll reads stay in its buffer, unseen by poll(2): no wait then.
            let (stdin, wake_at) = match control {
                session::Control::Closed => (-1, None),
                _ => (0, active.buffered().then(Instant::now)),
            };
            if wait::until(&[channel_fd, stdin], wake_at)?[0] {
                return self.receive();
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
        let answer = match self.exchange(b"s") {
            Ok(answer) => answer,
            Err(error) => self.lost(error),
        };
        self.stopped = Some(answer.clone());
        self.process.take();
        answer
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

impl Drop for Process {
    fn drop(&mut self) {
        // EOF tells the private subreaper to clean up, even after the session supervisor dies.
        let _ = self.channel.get_mut().shutdown(std::net::Shutdown::Both);
        let deadline = Instant::now() + Duration::from_secs(1);
        while !self.ended.reap_if_done() {
            if Instant::now() >= deadline
                || wait::until(&[self.ended.as_raw_fd()], Some(deadline)).is_err()
            {
                break;
            }
        }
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

/// Reap once. The worker retains the terminal answer for every later request.
fn status_result(pid: i32) -> Value {
    let running = json!({"running": true, "returncode": null});
    match wait::reap(pid) {
        Ok(WaitStatus::StillAlive) => running,
        Ok(status) => match crate::wait_code(status) {
            Some(code) => json!({"running": false, "returncode": code}),
            None => running,
        },
        Err(e) => json!({"running": false, "returncode": null, "error": e.to_string()}),
    }
}

/// Signal only a held child and bound the wait for its exit.
fn stop_result(pid: i32) -> Value {
    // An unreaped child cannot recycle its pid before the signal.
    match wait::observe(pid) {
        Ok(_) => {}
        // ECHILD: a status request already reaped it, which is the state
        // stop is asking for. Its code went out with that answer.
        Err(nix::errno::Errno::ECHILD) => {
            return json!({"stopped": true, "returncode": null});
        }
        Err(e) => return json!({"stopped": false, "error": e.to_string()}),
    }
    wait::kill(pid);
    let deadline = Instant::now() + crate::STOP_TIMEOUT;
    loop {
        match wait::reap(pid) {
            Ok(WaitStatus::StillAlive) => {}
            Ok(status) => {
                return json!({"stopped": true, "returncode": crate::wait_code(status)});
            }
            Err(e) => return json!({"stopped": false, "error": e.to_string()}),
        }
        if Instant::now() >= deadline {
            return json!({
                "stopped": false,
                "error": format!("pid {pid} did not exit within 5s of SIGKILL"),
            });
        }
        std::thread::sleep(Duration::from_millis(20));
    }
}

fn worker(
    mut channel: UnixStream,
    spec: &ChildSpec<'_>,
    cwd: &Path,
    background: bool,
    session: &system::Session,
    log: File,
) -> io::Result<()> {
    let mut children = system::Children::own()?;
    let result = (|| {
        let mut owner = session.job_owner(&mut children)?;
        channel.set_nonblocking(true)?;
        let captured = capture::Capture::new(Some(log));
        let mut answer = crate::run_child(
            spec,
            cwd,
            Some(&mut channel),
            &mut owner,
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
            answer["survivors"] = children.stop()?.into();
            send(&mut channel, &answer)?;
            return Ok(());
        };
        answer.as_object_mut().unwrap().remove("pid");
        send(&mut channel, &answer)?;
        let mut final_status = None;
        loop {
            let mut command = [0];
            if channel.read(&mut command)? == 0 {
                return Ok(());
            }
            if command[0] == b'c' {
                continue;
            }
            if final_status.is_none() {
                let status = status_result(pid as i32);
                if status["running"] == false {
                    // A status asked at the exit would beat the capture of the last output.
                    captured.wait_for_end();
                    final_status = Some(status);
                }
            }
            if command[0] == b's' {
                let status = final_status.unwrap_or_else(|| stop_result(pid as i32));
                let survivors = children.stop()?;
                captured.finish();
                send(
                    &mut channel,
                    &json!({"stopped": survivors.is_empty(), "returncode": status["returncode"], "survivors": survivors, "capture_error": captured.error()}),
                )?;
                return Ok(());
            }
            let mut status = final_status
                .clone()
                .unwrap_or_else(|| json!({"running": true, "returncode": null}));
            status["capture_error"] = captured.error().into();
            send(&mut channel, &status)?;
        }
    })();
    let cleanup = children.stop();
    if let Ok(survivors) = &cleanup {
        if !survivors.is_empty() {
            eprintln!("agent6-jail: owned descendants survived: {survivors:?}");
        }
    }
    result.and(cleanup.map(|_| ()))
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

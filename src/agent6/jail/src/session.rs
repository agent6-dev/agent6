// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Eric Lesiuta
//! Versioned, request-correlated supervisor protocol over standard streams.

use crate::jobs;
use landlock::RulesetCreated;
use std::collections::HashMap;
use std::io::{self, BufRead, Write};
use std::num::NonZeroU64;
use std::path::Path;

use serde::Deserialize;

use crate::{default_memory_limit_mb, default_timeout, ChildSpec};

pub const PROTOCOL_VERSION: u32 = 4;
pub const FRAME_LIMIT: usize = 1024 * 1024;
// Two 8 MiB captures, each byte escaped to at most six JSON bytes, plus metadata.
pub const ANSWER_LIMIT: usize = 128 * 1024 * 1024;

/// One command to run against an already-established jail.
// deny_unknown_fields, like Policy: a request naming a field this launcher
// does not know is a version skew between the Python side and this binary, and
// silently dropping it could mean dropping a confinement the caller meant to set.
// Refuse it rather than run a request we only half-understand.
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct ChildRequest {
    id: NonZeroU64,
    argv: Vec<String>,
    #[serde(default)]
    env: Vec<(String, String)>,
    #[serde(default = "default_timeout")]
    timeout_s: f64,
    #[serde(default = "default_memory_limit_mb")]
    memory_limit_mb: u64,
    #[serde(default)]
    checkin_s: f64,
}

impl ChildRequest {
    fn child_spec(&self) -> ChildSpec<'_> {
        ChildSpec {
            argv: &self.argv,
            env: &self.env,
            memory_limit_mb: self.memory_limit_mb,
            timeout_s: self.timeout_s,
            checkin_s: self.checkin_s,
        }
    }
}

/// Only handles issued by this supervisor may select a job record.
#[derive(Deserialize)]
#[serde(tag = "kind", rename_all = "lowercase", deny_unknown_fields)]
enum Request {
    /// Run to completion; answer with the result.
    Run(ChildRequest),
    /// Start the command and retain ownership until stop or channel EOF.
    Background(ChildRequest),
    /// Report whether a backgrounded command is still running, reaping it and
    /// answering with its exit code once it is not.
    Status { id: NonZeroU64, handle: String },
    /// Read bounded bytes from the owned capture, never from a command path.
    Read {
        id: NonZeroU64,
        handle: String,
        offset: u64,
        limit: usize,
    },
    /// Stop the job and its owned descendants, retaining the result.
    Stop { id: NonZeroU64, handle: String },
    /// Observe the environment and mounts without running target utilities.
    Probe { id: NonZeroU64 },
    /// Prove shared mapping with independent host and target nonces.
    Mapping {
        id: NonZeroU64,
        name: String,
        nonce: String,
    },
    /// End the wait for this request; it has no separate answer.
    Cancel { id: NonZeroU64 },
}

impl Request {
    fn id(&self) -> u64 {
        match self {
            Self::Run(child) | Self::Background(child) => child.id.get(),
            Self::Probe { id }
            | Self::Mapping { id, .. }
            | Self::Read { id, .. }
            | Self::Status { id, .. }
            | Self::Stop { id, .. }
            | Self::Cancel { id } => id.get(),
        }
    }
}

#[derive(Debug, PartialEq)]
enum Progress {
    Complete,
    Pending,
    Eof,
}

/// Keep a partial frame across WouldBlock, with a bound including the newline.
fn read_frame(reader: &mut impl BufRead, line: &mut Vec<u8>) -> io::Result<Progress> {
    loop {
        let bytes = match reader.fill_buf() {
            Ok(bytes) => bytes,
            Err(e) if e.kind() == io::ErrorKind::WouldBlock => return Ok(Progress::Pending),
            Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
            Err(e) => return Err(e),
        };
        if bytes.is_empty() {
            return if line.is_empty() {
                Ok(Progress::Eof)
            } else {
                Err(io::Error::other("EOF in protocol frame"))
            };
        }
        let end = bytes.iter().position(|b| *b == b'\n').map(|i| i + 1);
        let count = end.unwrap_or(bytes.len());
        if line.len() + count > FRAME_LIMIT {
            return Err(io::Error::other("protocol frame exceeds 1048576 bytes"));
        }
        line.extend_from_slice(&bytes[..count]);
        reader.consume(count);
        if end.is_some() {
            return Ok(Progress::Complete);
        }
    }
}

struct Input {
    reader: io::BufReader<io::Stdin>,
    line: Vec<u8>,
    closed: bool,
    error: Option<io::Error>,
}

impl Input {
    fn next(&mut self) -> io::Result<Option<Request>> {
        match read_frame(&mut self.reader, &mut self.line)? {
            Progress::Complete => {
                let request = serde_json::from_slice(&self.line).map_err(crate::io_err)?;
                self.line.clear();
                Ok(Some(request))
            }
            Progress::Eof => {
                self.closed = true;
                Ok(None)
            }
            Progress::Pending => Ok(None),
        }
    }
}

#[derive(PartialEq)]
pub enum Control {
    Continue,
    Cancel,
    Closed,
}

/// Borrow the only stdin reader while a foreground request owns execution.
pub struct Active<'a> {
    input: &'a mut Input,
    id: u64,
}

impl Active<'_> {
    /// Whether frames past the last poll wait in the reader's buffer.
    pub fn buffered(&self) -> bool {
        !self.input.reader.buffer().is_empty()
    }

    pub fn poll(&mut self) -> Control {
        let mut control = Control::Continue;
        // A stream of stale cancellations must not starve waitid or the timeout.
        for _ in 0..64 {
            match self.input.next() {
                Ok(Some(Request::Cancel { id })) => {
                    if id.get() == self.id {
                        control = Control::Cancel;
                    }
                }
                Ok(None) => break,
                other => {
                    self.input.closed = true;
                    self.input.error = Some(match other {
                        Err(e) => e,
                        _ => io::Error::other("request received while another request is active"),
                    });
                    break;
                }
            }
        }
        if self.input.closed {
            Control::Closed
        } else {
            control
        }
    }
}

pub fn write_answer(answer: &serde_json::Value) -> io::Result<()> {
    let bytes = serde_json::to_vec(answer)?;
    if bytes.len() + 1 > ANSWER_LIMIT {
        return Err(io::Error::other("response frame exceeds 134217728 bytes"));
    }
    let mut out = io::stdout().lock();
    out.write_all(&bytes)?;
    out.write_all(b"\n")?;
    out.flush()
}

/// Only this loop writes answers; command capture never writes the protocol fd.
pub fn serve(cwd: &Path, ruleset: Option<RulesetCreated>, required: bool) -> ! {
    let mut children = jobs::Children::own().unwrap_or_else(|e| crate::die(e.to_string()));
    let mut jobs = HashMap::new();
    let outcome = jobs::validate(&ruleset, required)
        .and_then(|_| serve_requests(cwd, &ruleset, required, &mut jobs));
    for job in jobs.values_mut() {
        job.stop();
    }
    drop(jobs);
    let cleanup = children.stop();
    crate::probe::cleanup_installation();
    if let Err(e) = outcome {
        crate::die(format!("serve: {e}"));
    }
    match cleanup {
        Ok(left) if left.is_empty() => std::process::exit(0),
        other => crate::die(format!("owned-process cleanup failed: {other:?}")),
    }
}

fn serve_requests(
    cwd: &Path,
    ruleset: &Option<RulesetCreated>,
    required: bool,
    jobs: &mut HashMap<String, jobs::Job>,
) -> io::Result<()> {
    // No second descriptor or reader: the active command polls this same stream.
    unsafe {
        let flags = libc::fcntl(0, libc::F_GETFL);
        if flags < 0 || libc::fcntl(0, libc::F_SETFL, flags | libc::O_NONBLOCK) < 0 {
            return Err(io::Error::last_os_error());
        }
    }
    let mut input = Input {
        reader: io::BufReader::new(io::stdin()),
        line: Vec::new(),
        closed: false,
        error: None,
    };
    let instance = crate::probe::random_hex(16)?;
    write_answer(
        &serde_json::json!({"ready": true, "protocol": PROTOCOL_VERSION, "instance": instance}),
    )?;
    let mut last_id = 0;
    loop {
        let Some(request) = input.next()? else {
            if input.closed {
                return Ok(());
            }
            // A pending frame leaves the reader's buffer empty, so poll(2) sees what is next.
            crate::wait::until([0], None)?;
            continue;
        };
        if matches!(request, Request::Cancel { .. }) {
            continue;
        }
        let id = request.id();
        if id <= last_id {
            return Err(io::Error::other("request IDs must increase"));
        }
        last_id = id;
        let mut answer = match request {
            Request::Run(ref child) | Request::Background(ref child) => {
                let background = matches!(request, Request::Background(_));
                let fds: Vec<_> = jobs.values().filter_map(jobs::Job::fd).collect();
                let mut job = jobs::Job::spawn(
                    &child.child_spec(),
                    cwd,
                    background,
                    ruleset,
                    required,
                    &fds,
                )?;
                let mut active = Active {
                    input: &mut input,
                    id,
                };
                let mut answer = job.initial(&mut active)?;
                if (background && answer.get("returncode").is_none())
                    || answer.get("backgrounded").and_then(|v| v.as_bool()) == Some(true)
                {
                    let handle = format!("{instance}:{id}");
                    answer["handle"] = handle.clone().into();
                    jobs.insert(handle, job);
                }
                answer
            }
            Request::Status { handle, .. } => match jobs.get_mut(&handle) {
                Some(job) => job.status(),
                None => {
                    serde_json::json!({"running": false, "returncode": null, "error": "unknown job handle"})
                }
            },
            Request::Read {
                handle,
                offset,
                limit,
                ..
            } => match jobs.get_mut(&handle) {
                Some(job) => job
                    .read(offset, limit)
                    .unwrap_or_else(|e| serde_json::json!({"error": e.to_string()})),
                None => serde_json::json!({"error": "unknown job handle"}),
            },
            Request::Stop { handle, .. } => match jobs.get_mut(&handle) {
                Some(job) => job.stop(),
                None => serde_json::json!({"stopped": false, "error": "unknown job handle"}),
            },
            Request::Probe { .. } => serde_json::json!({"probe": crate::probe::facts()?}),
            Request::Mapping { name, nonce, .. } => match crate::probe::mapping(cwd, &name, &nonce)
            {
                Ok(nonce) => serde_json::json!({"nonce": nonce}),
                Err(e) => serde_json::json!({"error": e.to_string()}),
            },
            Request::Cancel { .. } => unreachable!(),
        };
        if let Some(e) = input.error.take() {
            return Err(e);
        }
        if input.closed {
            return Ok(());
        }
        answer["id"] = id.into();
        answer["instance"] = instance.clone().into();
        write_answer(&answer)?;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn run_requests_carry_an_id() {
        assert!(
            serde_json::from_str::<Request>(r#"{"kind":"run","id":1,"argv":["true"]}"#).is_ok()
        );
    }

    #[test]
    fn cancellation_carries_only_its_request_id() {
        assert!(serde_json::from_str::<Request>(r#"{"kind":"cancel","id":1}"#).is_ok());
        for raw in [
            r#"{"kind":"cancel"}"#,
            r#"{"kind":"cancel","id":0}"#,
            r#"{"kind":"cancel","id":true}"#,
            r#"{"kind":"cancel","id":1,"argv":["true"]}"#,
        ] {
            assert!(serde_json::from_str::<Request>(raw).is_err(), "{raw}");
        }
    }
}

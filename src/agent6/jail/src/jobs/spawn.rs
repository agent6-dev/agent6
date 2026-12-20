// SPDX-License-Identifier: Apache-2.0
//! Linux spawn workers run commands on descriptors from the caller.

use std::ffi::OsStr;
use std::io::{self, Read};
use std::os::fd::{AsRawFd, OwnedFd, RawFd};
use std::os::unix::ffi::OsStrExt;
use std::os::unix::net::UnixStream;
use std::path::Path;

use nix::unistd::{fork, ForkResult};
use serde::Deserialize;
use serde_json::json;

use super::{leave_supervisor, send};
use crate::owner::ExitWatch;
use crate::system::{self, wait};
use crate::{session, ChildSpec};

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
pub fn start(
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

#[cfg(test)]
mod tests {
    use super::Bytes;

    #[test]
    fn a_byte_string_is_one_character_per_byte() {
        let bytes: Bytes = serde_json::from_str(r#""\u0000a\u00ff""#).unwrap();
        assert_eq!(bytes.0, [0, b'a', 0xff]);
        assert!(serde_json::from_str::<Bytes>(r#""\u0100""#).is_err());
        assert!(serde_json::from_str::<Bytes>(r#""é""#).is_ok());
        assert!(serde_json::from_str::<Bytes>(r#""€""#).is_err());
    }
}

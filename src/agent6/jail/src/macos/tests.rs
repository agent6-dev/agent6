// SPDX-License-Identifier: Apache-2.0
//! Run each owner in a separate process. Neither setsid nor SIGCHLD belongs to a test thread.

use std::ffi::OsStr;
use std::fs::File;
use std::io::{BufRead, BufReader, Read, Write};
use std::os::fd::{AsFd, AsRawFd, OwnedFd};
use std::os::unix::fs::{FileExt, MetadataExt};
use std::os::unix::net::UnixStream;
use std::os::unix::process::{CommandExt, ExitStatusExt};
use std::path::Path;
use std::process::{Child, Command, Stdio};
use std::time::{Duration, Instant};

use serde_json::{json, Value};

use super::{wait, Owner};
use crate::owner::ExitWatch;
use crate::{jobs, ChildSpec};

const WORKER: &str = "AGENT6_TEST_GROUP_WORKER";

#[test]
fn policy_needs_named_fields_and_a_newline() {
    let positional = b"[\"none\",\"/\",[],[],\"none\",[],[],[],[],[],[],[],600,0,\"serve\"]\n";
    assert!(super::check_frame(positional).is_err());
    assert!(super::check_frame(b"{}").is_err());
    assert!(super::check_frame(b" \t{}\n").is_ok());
}

#[test]
fn only_an_explicit_uncapped_none_session_can_start() {
    let valid = json!({
        "mode": "serve", "isolation": "none", "cwd": "/", "argv": [], "memory_limit_mib": 0,
        "network": "host", "hide_paths": ["/private/config"],
    });
    let allowed = |value| {
        let Ok(policy) = serde_json::from_value::<crate::Policy>(value) else {
            return false;
        };
        super::Session::new(&policy).is_ok()
    };
    assert!(allowed(valid.clone()));
    for key in ["mode", "isolation", "memory_limit_mib"] {
        let mut missing = valid.clone();
        missing.as_object_mut().unwrap().remove(key);
        assert!(!allowed(missing), "missing {key}");
    }
    for (field, value) in [
        ("isolation", json!("full")),
        ("isolation", json!("partial")),
        ("isolation", json!("auto")),
        ("isolation", json!("NONE")),
        ("isolation", Value::Null),
        ("mode", json!("once")),
        ("mode", json!("exec")),
        ("network", json!("session")),
        ("network", json!("unknown")),
        ("memory_limit_mib", json!(1)),
        ("memory_limit_mib", json!(-1)),
        ("spawn_fd", json!(3)),
    ] {
        let mut invalid = valid.clone();
        invalid[field] = value;
        assert!(!allowed(invalid), "{field}");
    }
}

#[test]
fn no_launcher_options_are_accepted() {
    assert!(super::check_args(&[]).is_ok());
    for flag in [
        "--hold-netns",
        "--installed",
        "--netns-fd",
        "--policy-fd",
        "--spawn-fd",
        "--userns-fd",
    ] {
        assert!(super::check_args(&[flag.into()]).is_err(), "{flag}");
    }
}

#[test]
fn instance_uses_sixteen_random_bytes() {
    let first = super::random_hex(16).unwrap();
    assert_eq!(first.len(), 32);
    assert!(first.bytes().all(|b| b.is_ascii_hexdigit()));
    assert_ne!(first, super::random_hex(16).unwrap());
}

#[test]
fn capture_is_private_anonymous_and_close_on_exec() {
    let log = super::open_capture().unwrap();
    let meta = log.metadata().unwrap();
    assert!(meta.is_file());
    assert_eq!(meta.mode() & 0o777, 0o600);
    assert_eq!(meta.nlink(), 0);
    let flags = unsafe { libc::fcntl(log.as_raw_fd(), libc::F_GETFD) };
    assert!(flags >= 0 && flags & libc::FD_CLOEXEC != 0);
}

/// Re-exec the test binary to avoid forking a threaded test runner into worker code.
#[test]
fn group_worker() {
    let Ok(script) = std::env::var(WORKER) else {
        return;
    };
    unsafe { libc::signal(libc::SIGCHLD, libc::SIG_IGN) };
    super::initialize();
    let mut owner = Owner::new().unwrap();
    let spec = ChildSpec {
        argv: vec![OsStr::new("/bin/sh"), OsStr::new("-c"), OsStr::new(&script)],
        env: Vec::new(),
        memory_limit_mib: 0,
        timeout_s: std::env::var("TEST_TIMEOUT").unwrap().parse().unwrap(),
        checkin_s: 0.0,
    };
    let channel = UnixStream::from(std::io::stdin().as_fd().try_clone_to_owned().unwrap());
    let log = File::from(std::io::stderr().as_fd().try_clone_to_owned().unwrap());
    jobs::captured_worker(
        channel,
        &spec,
        Path::new("/"),
        std::env::var_os("TEST_BACKGROUND").is_some(),
        &mut owner,
        log,
    )
    .unwrap();
}

struct Worker {
    child: Child,
    channel: BufReader<UnixStream>,
    log: File,
}

impl Worker {
    fn start(script: &str, background: bool, timeout: f64) -> Self {
        let (host, worker) = UnixStream::pair().unwrap();
        host.set_read_timeout(Some(Duration::from_secs(8))).unwrap();
        let log = super::open_capture().unwrap();
        let mut cmd = Command::new(std::env::current_exe().unwrap());
        cmd.args(["group_worker", "--nocapture"])
            .stdin(Stdio::from(OwnedFd::from(worker)))
            .stderr(log.try_clone().unwrap())
            .stdout(Stdio::null())
            .env(WORKER, script)
            .env("TEST_TIMEOUT", timeout.to_string())
            .env_remove("TEST_BACKGROUND");
        if background {
            cmd.env("TEST_BACKGROUND", "1");
        }
        let mut worker = Self {
            child: cmd.spawn().unwrap(),
            channel: BufReader::new(host),
            log,
        };
        if background {
            assert_eq!(worker.answer(b""), serde_json::json!({}));
        }
        worker
    }

    fn answer(&mut self, request: &[u8]) -> Value {
        self.channel.get_mut().write_all(request).unwrap();
        let mut line = String::new();
        self.channel.read_line(&mut line).unwrap();
        serde_json::from_str(&line).unwrap()
    }

    fn leader(&self) -> i32 {
        let deadline = Instant::now() + Duration::from_secs(5);
        let mut bytes = [0; 32];
        loop {
            let n = self.log.read_at(&mut bytes, 0).unwrap();
            if bytes[..n].ends_with(b"\n") {
                let line = std::str::from_utf8(&bytes[..n - 1]).unwrap();
                return line.parse().unwrap();
            }
            assert!(Instant::now() < deadline);
            std::thread::sleep(Duration::from_millis(10));
        }
    }

    fn into_job(self) -> jobs::Job {
        let pid = self.child.id() as i32;
        jobs::Job::from_worker(pid, self.channel.into_inner(), self.log).unwrap()
    }

    fn join(mut self) {
        drop(self.channel);
        let deadline = Instant::now() + Duration::from_secs(8);
        loop {
            if let Some(status) = self.child.try_wait().unwrap() {
                assert!(status.success());
                return;
            }
            assert!(Instant::now() < deadline, "worker did not exit");
            std::thread::sleep(Duration::from_millis(10));
        }
    }
}

#[test]
fn normal_exit_kills_a_grandchild_holding_stdout() {
    let mut worker = Worker::start("sleep 20 & echo ready; exit 23", false, 0.0);
    let end = worker.answer(b"");
    assert_eq!(end["stdout"], "ready\n");
    assert_eq!(end["returncode"], 23);
    assert_eq!(end["stderr"], "");
    worker.join();
}

#[test]
fn background_exit_survives_status_and_stop() {
    let mut job = Worker::start("sleep 20 & echo done; exit 23", true, 0.0).into_job();
    let deadline = Instant::now() + Duration::from_secs(5);
    loop {
        let status = job.status();
        if status["running"] == false {
            assert_eq!(status["returncode"], 23);
            assert_eq!(status["capture_error"], "");
            break;
        }
        assert!(Instant::now() < deadline);
        std::thread::sleep(Duration::from_millis(10));
    }
    assert_eq!(job.read(0, 32).unwrap()["size"], 5);
    assert_eq!(job.status()["returncode"], 23);
    let stop = job.stop();
    assert_eq!(stop["returncode"], 23);
    assert_eq!(stop["stopped"], true);
    assert_eq!(job.stop(), stop);
    assert_eq!(job.status()["returncode"], 23);
}

#[test]
fn a_sibling_cannot_join_the_group_or_die_with_it() {
    let mut first = Worker::start("echo $$; exec sleep 20", true, 0.0);
    let mut sibling = Worker::start("echo $$; exec sleep 20", true, 0.0);
    for worker in [&first, &sibling] {
        let pid = worker.child.id() as i32;
        let leader = worker.leader();
        assert_eq!(unsafe { libc::getsid(leader) }, pid);
        assert_eq!(unsafe { libc::getpgid(leader) }, leader);
        let join = Command::new("/bin/sh")
            .args(["-c", ":"])
            .process_group(leader)
            .status();
        assert_eq!(join.unwrap_err().raw_os_error(), Some(libc::EPERM));
    }
    assert_eq!(first.answer(b"s")["returncode"], 137);
    first.join();
    assert_eq!(sibling.answer(b"p")["running"], true);
    assert_eq!(sibling.answer(b"s")["returncode"], 137);
    sibling.join();
}

#[test]
fn eof_stops_the_group_without_a_status_request() {
    let worker = Worker::start("echo $$; exec sleep 20", true, 0.0);
    let leader = worker.leader();
    let watch = wait::Watch::open(worker.child.id() as i32).unwrap();
    drop(worker.channel);
    let deadline = Instant::now() + Duration::from_secs(5);
    while !watch.reap_if_done() {
        assert!(Instant::now() < deadline);
        watch.wait(-1, Some(deadline)).unwrap();
    }
    assert_eq!(unsafe { libc::getpgid(leader) }, -1);
    let error = std::io::Error::last_os_error();
    assert_eq!(error.raw_os_error(), Some(libc::ESRCH));
}

#[test]
fn a_killed_worker_cannot_replace_an_observed_exit() {
    let worker = Worker::start("echo $$; exit 23", true, 0.0);
    let leader = worker.leader();
    let worker_pid = worker.child.id() as i32;
    let deadline = Instant::now() + Duration::from_secs(5);
    // No status request: the owner has to notice this exit by itself.
    while unsafe { libc::getpgid(leader) } != -1 {
        assert!(Instant::now() < deadline);
        std::thread::sleep(Duration::from_millis(10));
    }
    let mut job = worker.into_job();
    assert_eq!(job.status()["returncode"], 23);
    assert_eq!(unsafe { libc::kill(worker_pid, libc::SIGKILL) }, 0);
    assert_eq!(job.read(0, 32).unwrap()["offset"], 0);
    let stop = job.stop();
    assert_eq!(stop["stopped"], false);
    assert_eq!(stop["returncode"], 23);
    assert!(stop["error"].as_str().unwrap().contains("unknown"));
    assert_eq!(job.stop(), stop);
}

#[test]
fn cancellation_timeout_and_signal_are_distinct() {
    let mut cancelled = Worker::start("exec sleep 20", false, 0.0);
    let end = cancelled.answer(b"c");
    assert_eq!(end["returncode"], 137);
    assert_eq!(end["timed_out"], false);
    cancelled.join();
    let mut timeout = Worker::start("exec sleep 20", false, 0.05);
    let end = timeout.answer(b"");
    assert_eq!(end["returncode"], 124);
    assert_eq!(end["timed_out"], true);
    timeout.join();
    let mut signalled = Worker::start("kill -TERM $$", false, 0.0);
    assert_eq!(signalled.answer(b"")["returncode"], 143);
    signalled.join();
}

#[test]
fn non_reaping_wait_holds_the_leader_until_group_kill() {
    let mut child = Command::new("/bin/sh")
        .args(["-c", "sleep 20 & exit 42"])
        .process_group(0)
        .stdout(Stdio::piped())
        .spawn()
        .unwrap();
    let pid = child.id() as i32;
    let deadline = Instant::now() + Duration::from_secs(5);
    while wait::observe(pid).unwrap().is_none() {
        assert!(Instant::now() < deadline);
        std::thread::sleep(Duration::from_millis(10));
    }
    assert_eq!(wait::observe(pid).unwrap().unwrap().code(), Some(42));
    let end = super::stop_group(pid, None);
    assert_eq!(end.status.unwrap().code(), Some(42));
    assert!(end.error.is_none());
    assert_eq!(child.wait().unwrap_err().raw_os_error(), Some(libc::ECHILD));
    let expired = super::stop_group(pid, end.status);
    assert_eq!(expired.status.unwrap().code(), Some(42));
    assert!(expired.error.unwrap().contains("unconfirmed"));
    let mut pipe = child.stdout.take().unwrap();
    assert!(crate::poll::until(&[pipe.as_raw_fd()], Some(deadline)).unwrap()[0]);
    assert_eq!(pipe.read(&mut [0]).unwrap(), 0);
}

/// EPERM never confirms: macOS gives it for unreaped members and for a member it may not signal.
#[test]
fn only_esrch_shows_an_empty_group() {
    let errno = |code| Err(std::io::Error::from_raw_os_error(code));
    assert!(super::group_is_empty(&errno(libc::ESRCH)));
    for answer in [Ok(()), errno(libc::EPERM), errno(libc::EINVAL)] {
        assert!(!super::group_is_empty(&answer), "{answer:?}");
    }
}

/// Wait until `pid`, a child of this test, has exited, without reaping it.
fn exited(pid: i32) {
    let deadline = Instant::now() + Duration::from_secs(5);
    while wait::observe(pid).unwrap().is_none() {
        assert!(Instant::now() < deadline);
        std::thread::sleep(Duration::from_millis(10));
    }
}

/// macOS answers EPERM to SIGKILL for a group holding only its unreaped leader; cleanup confirms.
#[test]
fn a_leader_that_exits_alone_confirms_cleanup() {
    let mut child = Command::new("/bin/sh")
        .args(["-c", "exit 23"])
        .process_group(0)
        .spawn()
        .unwrap();
    let pid = child.id() as i32;
    exited(pid);
    let end = super::stop_group(pid, None);
    assert_eq!(end.status.unwrap().code(), Some(23));
    assert_eq!(end.error, None);
    assert_eq!(child.wait().unwrap_err().raw_os_error(), Some(libc::ECHILD));
}

/// SIGKILL succeeding and the leader reaped do not show an empty group.
#[test]
fn an_unreaped_member_keeps_cleanup_unconfirmed() {
    let mut leader = Command::new("/bin/sh")
        .args(["-c", "exec sleep 20"])
        .process_group(0)
        .spawn()
        .unwrap();
    let pid = leader.id() as i32;
    // This test is the member's parent and reaps it only after the stop.
    let mut member = Command::new("/bin/sh")
        .args(["-c", ":"])
        .process_group(pid)
        .spawn()
        .unwrap();
    exited(member.id() as i32);
    let end = super::stop_group(pid, None);
    assert_eq!(end.status.unwrap().signal(), Some(libc::SIGKILL));
    let error = end.error.expect("a member is left in the group");
    assert!(error.contains("group kept a process"), "{error}");
    assert!(error.contains("SIGKILL: ok"), "{error}");
    assert_eq!(
        leader.wait().unwrap_err().raw_os_error(),
        Some(libc::ECHILD)
    );
    assert!(member.wait().unwrap().success());
    assert_eq!(unsafe { libc::killpg(pid, 0) }, -1);
    let gone = std::io::Error::last_os_error();
    assert_eq!(gone.raw_os_error(), Some(libc::ESRCH));
}

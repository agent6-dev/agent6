// SPDX-License-Identifier: Apache-2.0
//! Run each owner in a separate process. Neither setsid nor SIGCHLD belongs to a test thread.

use std::ffi::OsStr;
use std::fs::File;
use std::io::{BufRead, BufReader, Read, Write};
use std::os::fd::{AsFd, AsRawFd, OwnedFd};
use std::os::unix::fs::{FileExt, OpenOptionsExt};
use std::os::unix::net::UnixStream;
use std::os::unix::process::CommandExt;
use std::path::Path;
use std::process::{Child, Command, Stdio};
use std::time::{Duration, Instant};

use serde_json::Value;

use super::{wait, Owner};
use crate::owner::ExitWatch;
use crate::{jobs, ChildSpec};

const WORKER: &str = "AGENT6_TEST_GROUP_WORKER";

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
        let name = format!("group-{}-{}", std::process::id(), host.as_raw_fd());
        let path = std::env::temp_dir().join(name);
        let log = File::options()
            .read(true)
            .write(true)
            .create_new(true)
            .mode(0o600)
            .open(&path)
            .unwrap();
        std::fs::remove_file(path).unwrap();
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

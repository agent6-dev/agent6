// SPDX-License-Identifier: Apache-2.0
//! Drive the native supervisor over its standard streams, not a worker test double.

use std::io::{BufRead, BufReader, Write};
use std::os::fd::OwnedFd;
use std::os::unix::net::UnixStream;
use std::process::{Child, Command, Stdio};
use std::time::Duration;

use serde_json::{json, Value};

fn frame(reader: &mut impl BufRead) -> Value {
    let mut line = String::new();
    reader.read_line(&mut line).unwrap();
    serde_json::from_str(&line).unwrap()
}

fn start() -> (Child, BufReader<UnixStream>, Value) {
    start_after(|_| ())
}

fn start_after(prepare: fn(&mut Command)) -> (Child, BufReader<UnixStream>, Value) {
    let (host, launcher) = UnixStream::pair().unwrap();
    host.set_read_timeout(Some(Duration::from_secs(10)))
        .unwrap();
    let mut reader = BufReader::new(host);
    let mut command = Command::new(env!("CARGO_BIN_EXE_agent6-jail"));
    command
        .env("LAUNCHER_ONLY", "private")
        .env("TMPDIR", "/dev/null")
        .stdin(Stdio::piped())
        .stdout(Stdio::from(OwnedFd::from(launcher)))
        .stderr(Stdio::piped());
    prepare(&mut command);
    let mut child = command.spawn().unwrap();
    let policy = json!({
        "mode": "serve", "isolation": "none", "cwd": "/", "argv": [], "memory_limit_mib": 0,
        "env": [["PATH", "/policy"], ["HOME", "/policy"]],
    });
    writeln!(child.stdin.as_mut().unwrap(), "{policy}").unwrap();
    let ready = frame(&mut reader);
    assert_eq!(ready["ready"], true);
    assert_eq!(ready["spawn"], false);
    assert_eq!(ready["instance"].as_str().unwrap().len(), 32);
    (child, reader, ready)
}

#[test]
fn defaults_use_neither_the_policy_nor_the_previous_command() {
    let (mut child, mut reader, _) = start();
    for (id, env, expected) in [
        (1, json!([["HOME", "/first"]]), "/usr/bin:/bin /first"),
        (2, json!([["PATH", "/second"]]), "/second /home"),
        (3, json!([]), "/usr/bin:/bin /home"),
    ] {
        let request = json!({
            "kind": "run", "id": id, "env": env, "memory_limit_mib": 0,
            "argv": ["/bin/sh", "-c", r#"printf '%s %s' "$PATH" "$HOME""#],
        });
        writeln!(child.stdin.as_mut().unwrap(), "{request}").unwrap();
        let answer = frame(&mut reader);
        assert_eq!(answer["stdout"], expected, "{answer}");
    }
    assert!(child.wait().unwrap().success());
}

#[test]
fn unconfined_command_uses_request_environment_and_private_streams() {
    let (mut child, mut reader, ready) = start();
    let script = r#"
        if read -r line; then exit 1; fi
        printf '%s:%s:%s:%s' "$PWD" "$1" "$EXPLICIT" "${LAUNCHER_ONLY-unset}"
        printf 'err' >&2
        exit 23
    "#;
    let request = json!({
        "kind": "run", "id": 1, "argv": ["/bin/sh", "-c", script, "sh", "a b"],
        "env": [["EXPLICIT", "value"]], "memory_limit_mib": 0, "timeout_s": 3,
    });
    writeln!(child.stdin.as_mut().unwrap(), "{request}").unwrap();
    let answer = frame(&mut reader);
    let output = child.wait_with_output().unwrap();
    assert!(output.status.success());
    let diagnostic = String::from_utf8_lossy(&output.stderr);
    assert!(diagnostic.contains("WARNING: running UNCONFINED"));
    assert_eq!(answer["instance"], ready["instance"]);
    assert_eq!(answer["id"], 1);
    assert_eq!(answer["returncode"], 23);
    assert_eq!(answer["stdout"], "/:a b:value:unset");
    assert_eq!(answer["stderr"], "err");
}

/// kill(2) answers EPERM in the launcher and its workers, as for a command that changed its uid.
#[cfg(target_os = "linux")]
fn deny_kill(command: &mut Command) {
    use seccompiler::{BpfProgram, SeccompAction, SeccompFilter};
    use std::os::unix::process::CommandExt;

    let rules = [(libc::SYS_kill, vec![])].into_iter().collect();
    let deny = SeccompAction::Errno(libc::EPERM as u32);
    let arch = std::env::consts::ARCH.try_into().unwrap();
    let filter = SeccompFilter::new(rules, SeccompAction::Allow, deny, arch).unwrap();
    let program: BpfProgram = filter.try_into().unwrap();
    unsafe {
        command.pre_exec(move || {
            if libc::prctl(libc::PR_SET_NO_NEW_PRIVS, 1, 0, 0, 0) != 0 {
                return Err(std::io::Error::last_os_error());
            }
            seccompiler::apply_filter(&program).map_err(std::io::Error::other)
        });
    }
}

/// The launcher's children, an ended one it has not reaped among them.
#[cfg(target_os = "linux")]
fn workers(launcher: &Child) -> String {
    let pid = launcher.id();
    std::fs::read_to_string(format!("/proc/{pid}/task/{pid}/children")).unwrap()
}

/// A worker that ended after its one-second reap stayed a zombie until the session ended.
///
/// It cannot signal the sleep the command leaves. Each cleanup waits 5 s for it: two before a
/// foreground answer or one before a stop's, and one more before the worker ends.
#[cfg(target_os = "linux")]
fn reaps_a_worker_that_ends_late(kind: &str, leftover_s: u32) {
    let (mut child, mut reader, ready) = start_after(deny_kill);
    let timeout = Some(Duration::from_secs(30));
    reader.get_ref().set_read_timeout(timeout).unwrap();
    let script = format!("sleep {leftover_s} >/dev/null 2>&1 &");
    let command = json!({
        "kind": kind, "id": 1, "argv": ["/bin/sh", "-c", script], "memory_limit_mib": 0,
    });
    writeln!(child.stdin.as_mut().unwrap(), "{command}").unwrap();
    frame(&mut reader);
    if kind == "background" {
        let handle = format!("{}:1", ready["instance"].as_str().unwrap());
        let stop = json!({"kind": "stop", "id": 2, "handle": handle});
        writeln!(child.stdin.as_mut().unwrap(), "{stop}").unwrap();
        frame(&mut reader);
    }
    assert_ne!(workers(&child), "", "the worker ended in time");
    let deadline = std::time::Instant::now() + Duration::from_secs(10);
    while !workers(&child).is_empty() {
        assert!(
            std::time::Instant::now() < deadline,
            "the ended worker is a zombie"
        );
        std::thread::sleep(Duration::from_millis(50));
    }
    assert!(child.wait().unwrap().success());
}

#[cfg(target_os = "linux")]
#[test]
fn a_foreground_worker_that_ends_late_is_reaped() {
    reaps_a_worker_that_ends_late("run", 14);
}

#[cfg(target_os = "linux")]
#[test]
fn a_stopped_job_s_worker_that_ends_late_is_reaped() {
    reaps_a_worker_that_ends_late("background", 9);
}

#[cfg(target_os = "macos")]
#[test]
fn macos_refuses_caps_and_container_operations_without_an_answer() {
    for request in [
        json!({"kind": "run", "id": 1, "argv": ["true"], "memory_limit_mib": 1}),
        json!({"kind": "background", "id": 1, "argv": ["true"], "memory_limit_mib": 1}),
        json!({"kind": "probe", "id": 1}),
        json!({"kind": "mapping", "id": 1, "name": "test", "nonce": "test"}),
    ] {
        let (mut child, mut reader, _) = start();
        writeln!(child.stdin.as_mut().unwrap(), "{request}").unwrap();
        let mut line = String::new();
        assert_eq!(reader.read_line(&mut line).unwrap(), 0, "{request}");
        assert_eq!(child.wait().unwrap().code(), Some(2));
    }
}

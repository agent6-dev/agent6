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
    let (host, launcher) = UnixStream::pair().unwrap();
    host.set_read_timeout(Some(Duration::from_secs(10)))
        .unwrap();
    let mut reader = BufReader::new(host);
    let mut child = Command::new(env!("CARGO_BIN_EXE_agent6-jail"))
        .env("LAUNCHER_ONLY", "private")
        .env("TMPDIR", "/dev/null")
        .stdin(Stdio::piped())
        .stdout(Stdio::from(OwnedFd::from(launcher)))
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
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

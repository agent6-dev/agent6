//! Scratch repositories made with the system's git, and requests to the built helper.

#![allow(dead_code)]

use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Output, Stdio};
use std::sync::atomic::{AtomicUsize, Ordering};

use base64::Engine;
use serde_json::{Value, json};

pub const HELPER: &str = env!("CARGO_BIN_EXE_agent6-gitoxide");

/// A directory below the build's test scratch folder, removed when dropped.
pub struct Scratch(pub PathBuf);

impl Scratch {
    pub fn new(name: &str) -> Scratch {
        static COUNT: AtomicUsize = AtomicUsize::new(0);
        let n = COUNT.fetch_add(1, Ordering::SeqCst);
        let dir = PathBuf::from(env!("CARGO_TARGET_TMPDIR"))
            .join(format!("gitoxide-{name}-{}-{n}", std::process::id()));
        if dir.exists() {
            std::fs::remove_dir_all(&dir).unwrap();
        }
        std::fs::create_dir_all(&dir).unwrap();
        Scratch(dir)
    }

    pub fn path(&self) -> &Path {
        &self.0
    }
}

impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

/// git with no system or global config, a fixed identity and fixed dates.
pub fn git_command(dir: &Path, args: &[&str]) -> Command {
    let mut cmd = Command::new("git");
    cmd.env_clear()
        .env("PATH", "/usr/local/bin:/usr/bin:/bin")
        .env("HOME", dir)
        .env("GIT_CONFIG_NOSYSTEM", "1")
        .env("GIT_CONFIG_GLOBAL", "/dev/null")
        .env("GIT_AUTHOR_NAME", "A U Thor")
        .env("GIT_AUTHOR_EMAIL", "author@example.com")
        .env("GIT_COMMITTER_NAME", "C O Mitter")
        .env("GIT_COMMITTER_EMAIL", "committer@example.com")
        .env("GIT_AUTHOR_DATE", "1700000000 +0100")
        .env("GIT_COMMITTER_DATE", "1700000000 +0100")
        .env("LC_ALL", "C")
        .current_dir(dir)
        .args(args);
    cmd
}

/// Run git in `dir`; its stdout. Panics on a nonzero exit.
pub fn git(dir: &Path, args: &[&str]) -> String {
    let out = git_command(dir, args).output().unwrap();
    assert!(
        out.status.success(),
        "git {args:?}: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    String::from_utf8(out.stdout).unwrap()
}

/// A repository in `dir` on branch `main`, `files` committed, each (path, content).
pub fn repo_with(dir: &Path, files: &[(&str, &str)]) {
    git(dir, &["init", "-q", "-b", "main"]);
    write_files(dir, files);
    git(dir, &["add", "-A"]);
    git(dir, &["commit", "-q", "-m", "first"]);
}

pub fn write_files(dir: &Path, files: &[(&str, &str)]) {
    for (path, content) in files {
        let path = dir.join(path);
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        std::fs::write(path, content).unwrap();
    }
}

pub fn b64(bytes: impl AsRef<[u8]>) -> String {
    base64::engine::general_purpose::STANDARD.encode(bytes)
}

pub fn unb64(value: &Value) -> Vec<u8> {
    base64::engine::general_purpose::STANDARD
        .decode(
            value
                .as_str()
                .unwrap_or_else(|| panic!("not a string: {value}")),
        )
        .unwrap()
}

pub fn text(value: &Value) -> String {
    String::from_utf8(unb64(value)).unwrap()
}

/// A request with the operator settings of these tests: an identity, no excludes.
pub fn request(repo: Option<&Path>, operations: Value) -> Value {
    json!({
        "protocol": 1,
        "repository": repo.map(|r| b64(r.as_os_str().as_encoded_bytes())),
        "identity": {"name": b64("Op Erator"), "email": b64("op@example.com")},
        "excludes": null,
        "checked_graphs": [],
        "operations": operations,
    })
}

/// Start the helper with an empty environment and `input` on its stdin, through `prefix` when
/// it names a program that runs the rest of its command line.
pub fn start(prefix: &[&str], input: &[u8], args: &[&str]) -> Child {
    let mut command = match prefix.split_first() {
        Some((program, rest)) => {
            let mut command = Command::new(program);
            command.args(rest).arg(HELPER);
            command
        }
        None => Command::new(HELPER),
    };
    let mut child = command
        .args(args)
        .env_clear()
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    child.stdin.take().unwrap().write_all(input).unwrap();
    child
}

/// Run the helper on `input` with an empty environment.
pub fn run_raw(input: &[u8], args: &[&str]) -> Output {
    start(&[], input, args).wait_with_output().unwrap()
}

/// The helper's reply to `request`; it must exit 0.
pub fn reply(request: &Value) -> Value {
    let out = run_raw(request.to_string().as_bytes(), &[]);
    assert!(
        out.status.success(),
        "exit {:?}: {}",
        out.status,
        String::from_utf8_lossy(&out.stderr)
    );
    serde_json::from_slice(&out.stdout).unwrap()
}

/// The results of `operations` on `repo`; every operation must succeed.
pub fn ok(repo: &Path, operations: Value) -> Vec<Value> {
    let answer = reply(&request(Some(repo), operations));
    assert!(answer.get("error").is_none(), "{answer}");
    answer["results"].as_array().unwrap().clone()
}

/// The one result of `operation` on `repo`.
pub fn one(repo: &Path, operation: Value) -> Value {
    ok(repo, json!([operation])).remove(0)
}

/// The error of a request whose operations on `repo` end in one.
pub fn error(repo: &Path, operations: Value) -> Value {
    let answer = reply(&request(Some(repo), operations));
    answer
        .get("error")
        .unwrap_or_else(|| panic!("no error: {answer}"))
        .clone()
}

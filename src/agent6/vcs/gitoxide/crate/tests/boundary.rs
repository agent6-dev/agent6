//! The process boundary: arguments, refused requests, a failure after results, and what the
//! helper never does (start a process, open a socket, read the environment).

mod common;

use common::{Scratch, b64, git, reply, repo_with, request, run_raw, write_files};
use serde_json::{Value, json};

#[test]
fn an_argument_is_refused_with_exit_2() {
    let out = run_raw(b"", &["--help"]);
    assert_eq!(out.status.code(), Some(2));
    assert!(out.stdout.is_empty());
    assert!(String::from_utf8_lossy(&out.stderr).contains("takes no arguments"));
}

#[test]
fn a_malformed_request_gets_a_typed_reply() {
    for input in [&b"{not json"[..], b"", b"[1]", b"{\"protocol\": 7}"] {
        let out = run_raw(input, &[]);
        assert_eq!(out.status.code(), Some(0));
        let answer: Value = serde_json::from_slice(&out.stdout).unwrap();
        assert_eq!(answer["results"], json!([]));
        assert_eq!(answer["error"]["kind"], json!("bad_request"), "{answer}");
        assert_eq!(answer["error"]["operation"], Value::Null);
    }
}

#[test]
fn an_unknown_operation_runs_nothing() {
    let s = Scratch::new("unknown-op");
    let dir = s.path();
    repo_with(dir, &[("a.txt", "a\n")]);
    let answer = reply(&request(
        Some(dir),
        json!([
            {"op": "update_ref", "ref_name": b64("refs/heads/made"), "new": b64("HEAD")},
            {"op": "push", "remote": b64("origin")},
        ]),
    ));
    assert_eq!(answer["results"], json!([]));
    assert_eq!(answer["error"]["kind"], json!("bad_request"));
    assert_eq!(answer["error"]["operation"], json!(1));
    assert_eq!(
        git(dir, &["for-each-ref", "--format=%(refname)"]),
        "refs/heads/main\n"
    );
}

#[test]
fn a_failure_after_two_results_keeps_them() {
    let s = Scratch::new("partial");
    let dir = s.path();
    repo_with(dir, &[("a.txt", "a\n")]);
    let answer = reply(&request(
        Some(dir),
        json!([{"op": "is_shallow"}, {"op": "empty_tree"}, {"op": "resolve_commit", "spec": b64("no-such-rev")}]),
    ));
    assert_eq!(
        answer["results"],
        json!([false, "4b825dc642cb6eb9a060e54bf8d69288fbee4904"])
    );
    assert_eq!(answer["error"]["kind"], json!("no_answer"));
    assert_eq!(answer["error"]["operation"], json!(2));
    assert!(answer.get("checked_graphs").is_none());
}

#[test]
fn a_directory_in_no_checkout_is_not_a_repository() {
    // The build's own temp folder sits in a checkout when the target folder does: the system's
    // temp folder sits in none.
    let name = format!("gitoxide-no-repo-{}", std::process::id());
    let s = Scratch(std::env::temp_dir().join(name));
    std::fs::create_dir_all(s.path()).unwrap();
    let answer = reply(&request(Some(s.path()), json!([{"op": "head"}])));
    assert_eq!(
        answer["error"]["kind"],
        json!("not_a_repository"),
        "{answer}"
    );
    assert_eq!(answer["error"]["operation"], json!(0));
}

/// An unreadable file inside the checkout fails as git fails, with the reason; only a
/// repository the helper cannot open is refused.
#[test]
fn an_unreadable_file_fails_and_a_broken_pointer_is_refused() {
    let s = Scratch::new("kinds");
    let dir = s.path().join("repo");
    std::fs::create_dir(&dir).unwrap();
    repo_with(&dir, &[("a.txt", "a\n")]);
    write_files(&dir, &[("a.txt", "changed\n")]);
    let file = dir.join("a.txt");
    std::fs::set_permissions(&file, std::os::unix::fs::PermissionsExt::from_mode(0o000)).unwrap();
    let answer = reply(&request(Some(&dir), json!([{"op": "add_to_index"}])));
    std::fs::set_permissions(&file, std::os::unix::fs::PermissionsExt::from_mode(0o644)).unwrap();
    assert_eq!(answer["error"]["kind"], json!("failed"), "{answer}");
    let message = answer["error"]["message"].as_str().unwrap();
    assert!(message.contains("a.txt: Permission denied"), "{message}");
    assert!(!message.contains("outside"), "{message}");

    let linked = s.path().join("linked");
    std::fs::create_dir(&linked).unwrap();
    std::fs::write(
        linked.join(".git"),
        format!("gitdir: {}\n", s.path().join("gone").display()),
    )
    .unwrap();
    let answer = reply(&request(Some(&linked), json!([{"op": "head"}])));
    assert_eq!(answer["error"]["kind"], json!("refused"), "{answer}");
    assert_eq!(answer["error"]["operation"], json!(0));
}

/// The repository's own config names drivers and hooks that would leave a marker file.
#[test]
fn no_driver_or_hook_of_the_repository_runs() {
    let s = Scratch::new("drivers");
    let dir = s.path().join("repo");
    std::fs::create_dir(&dir).unwrap();
    let dir = dir.as_path();
    repo_with(
        dir,
        &[
            ("a.txt", "base\n"),
            (".gitattributes", "* filter=evil merge=evil diff=evil\n"),
        ],
    );
    git(dir, &["checkout", "-q", "-b", "other"]);
    write_files(dir, &[("a.txt", "other\n")]);
    git(dir, &["commit", "-q", "-am", "other"]);
    git(dir, &["checkout", "-q", "main"]);
    write_files(dir, &[("a.txt", "mine\n")]);
    git(dir, &["commit", "-q", "-am", "mine"]);
    let marker = s.path().join("marker");
    let touch = format!("touch {}", marker.display());
    for (key, value) in [
        ("filter.evil.clean", touch.as_str()),
        ("filter.evil.smudge", touch.as_str()),
        ("filter.evil.process", touch.as_str()),
        ("filter.evil.required", "true"),
        ("merge.evil.driver", touch.as_str()),
        ("diff.evil.textconv", touch.as_str()),
        ("diff.evil.command", touch.as_str()),
        ("core.fsmonitor", touch.as_str()),
    ] {
        git(dir, &["config", key, value]);
    }
    for hook in [
        "pre-commit",
        "commit-msg",
        "post-commit",
        "post-checkout",
        "reference-transaction",
    ] {
        let path = dir.join(".git/hooks").join(hook);
        std::fs::write(&path, format!("#!/bin/sh\n{touch}\n")).unwrap();
        std::fs::set_permissions(&path, std::os::unix::fs::PermissionsExt::from_mode(0o755))
            .unwrap();
    }
    write_files(dir, &[("a.txt", "edited\n"), ("b.txt", "new\n")]);
    let answer = reply(&request(
        Some(dir),
        json!([
            {"op": "status"},
            {"op": "worktree_patch", "rev": b64("HEAD")},
            {"op": "add_to_index"},
            {"op": "commit_index", "message": b64("staged")},
            {"op": "merge_tree", "ours": b64("main"), "theirs": b64("other")},
            {"op": "create_branch", "name": b64("next"), "start_point": b64("other")},
            {"op": "patch", "base": b64("main"), "head": b64("other")},
        ]),
    ));
    assert!(answer.get("error").is_none(), "{answer}");
    assert_eq!(answer["results"][4]["conflicted"], json!(true));
    assert!(!marker.exists(), "a driver or hook ran");
    assert_eq!(
        std::fs::read_to_string(dir.join("a.txt")).unwrap(),
        "other\n"
    );
}

/// Every source file of the helper, as (name, text).
fn sources() -> Vec<(String, String)> {
    let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("src");
    let mut out: Vec<(String, String)> = std::fs::read_dir(dir)
        .unwrap()
        .map(|e| e.unwrap().path())
        .filter(|p| p.extension().is_some_and(|x| x == "rs"))
        .map(|p| {
            (
                p.file_name().unwrap().to_string_lossy().into_owned(),
                std::fs::read_to_string(&p).unwrap(),
            )
        })
        .collect();
    out.sort();
    out
}

#[test]
fn the_sources_start_no_process_open_no_socket_and_read_no_environment() {
    let forbidden = [
        "process::Command",
        "Command::new",
        "env::var",
        "var_os",
        "env::vars",
        "home_dir",
        "std::net",
        "TcpStream",
        "UdpSocket",
        "UnixStream",
        "unsafe ",
        "unsafe{",
        "pyo3",
        "landlock",
    ];
    let sources = sources();
    assert!(sources.len() > 20, "the scan found the sources");
    for (name, text) in &sources {
        for word in forbidden {
            assert!(!text.contains(word), "{name} contains {word:?}");
        }
    }
    let main = &sources.iter().find(|(n, _)| n == "main.rs").unwrap().1;
    assert!(main.contains("#![forbid(unsafe_code)]"));
}

#[test]
fn the_lock_file_holds_no_network_or_binding_crate() {
    let lock = std::fs::read_to_string(
        std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("Cargo.lock"),
    )
    .unwrap();
    let names: Vec<&str> = lock
        .lines()
        .filter_map(|l| l.strip_prefix("name = \""))
        .map(|l| l.trim_end_matches('"'))
        .collect();
    assert!(names.contains(&"gix"), "the scan read the lock file");
    let forbidden = [
        "aws-lc",
        "curl",
        "h2",
        "hyper",
        "landlock",
        "mio",
        "native-tls",
        "openssl",
        "pyo3",
        "reqwest",
        "rustls",
        "socket2",
        "tokio",
    ];
    for name in names {
        assert!(
            !forbidden
                .iter()
                .any(|f| name == *f || name.starts_with(&format!("{f}-"))),
            "Cargo.lock names {name}"
        );
    }
}

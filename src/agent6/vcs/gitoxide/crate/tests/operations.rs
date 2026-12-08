//! One case per family of operations, against scratch repositories the system's git made,
//! compared with git's own answer where that is cheap.

mod common;

use std::collections::BTreeSet;

use common::{
    Scratch, b64, error, git, git_command, ok, one, reply, repo_with, request, text, unb64,
    write_files,
};
use serde_json::{Value, json};

fn rev(dir: &std::path::Path, spec: &str) -> String {
    git(dir, &["rev-parse", spec]).trim().to_string()
}

fn texts(values: &Value) -> Vec<String> {
    values.as_array().unwrap().iter().map(text).collect()
}

fn lines(output: &str) -> Vec<String> {
    output.lines().map(str::to_string).collect()
}

#[test]
fn reads() {
    let s = Scratch::new("reads");
    let dir = s.path();
    repo_with(dir, &[("a.txt", "one\n"), ("dir/b.txt", "two\n")]);
    std::os::unix::fs::symlink("a.txt", dir.join("link")).unwrap();
    git(dir, &["add", "link"]);
    git(dir, &["commit", "-q", "-m", "second"]);
    git(dir, &["tag", "-a", "v1", "-m", "tag"]);
    let head = rev(dir, "HEAD");
    let blob = rev(dir, "HEAD:dir/b.txt");
    let r = ok(
        dir,
        json!([
            {"op": "toplevel"},
            {"op": "common_dir"},
            {"op": "empty_tree"},
            {"op": "head"},
            {"op": "resolve_commit", "spec": b64("v1")},
            {"op": "resolve", "spec": b64("v1")},
            {"op": "object_exists", "sha": head},
            {"op": "blob_at", "rev": b64("HEAD"), "path": b64("dir/b.txt")},
            {"op": "read_blob", "sha": blob, "max_bytes": 2},
            {"op": "refs"},
            {"op": "tree_files", "rev": b64("HEAD")},
            {"op": "tree_entries", "rev": b64("HEAD")},
            {"op": "tree_entry", "rev": b64("HEAD"), "path": b64("dir/b.txt")},
            {"op": "tracked_files"},
            {"op": "index_entries"},
            {"op": "config_values", "key": b64("core.bare")},
            {"op": "is_shallow"},
        ]),
    );
    assert_eq!(unb64(&r[0]), dir.as_os_str().as_encoded_bytes());
    assert_eq!(
        unb64(&r[1]),
        dir.join(".git").as_os_str().as_encoded_bytes()
    );
    assert_eq!(r[2], json!("4b825dc642cb6eb9a060e54bf8d69288fbee4904"));
    assert_eq!(
        r[3],
        json!({"referent": b64("refs/heads/main"), "sha": head})
    );
    assert_eq!(r[4], json!(head));
    assert_eq!(r[5], json!(rev(dir, "v1")));
    assert_eq!(r[6], json!(true));
    assert_eq!(text(&r[7]), "two\n");
    assert_eq!(r[8], json!({"size": 4, "data": null}));
    let tag = r[9]
        .as_array()
        .unwrap()
        .iter()
        .find(|row| text(&row["name"]) == "refs/tags/v1")
        .unwrap();
    assert_eq!(tag["oid"], json!(rev(dir, "v1")));
    assert_eq!(tag["peeled"], json!(head));
    let files: Vec<(String, String, u64)> = r[10]
        .as_array()
        .unwrap()
        .iter()
        .map(|f| {
            (
                text(&f["path"]),
                f["kind"].as_str().unwrap().to_string(),
                f["size"].as_u64().unwrap(),
            )
        })
        .collect();
    assert_eq!(
        files,
        [
            ("a.txt".into(), "file".into(), 4),
            ("dir/b.txt".into(), "file".into(), 4),
            ("link".into(), "symlink".into(), 5)
        ]
    );
    let entries: Vec<String> = r[11]
        .as_array()
        .unwrap()
        .iter()
        .map(|e| {
            format!(
                "{:06o} blob {}\t{}",
                e["mode"].as_u64().unwrap(),
                e["oid"].as_str().unwrap(),
                text(&e["path"])
            )
        })
        .collect();
    assert_eq!(entries, lines(&git(dir, &["ls-tree", "-r", "HEAD"])));
    assert_eq!(r[12], json!({"mode": 0o100644, "oid": blob}));
    assert_eq!(texts(&r[13]), lines(&git(dir, &["ls-files"])));
    let index: Vec<String> = r[14]
        .as_array()
        .unwrap()
        .iter()
        .map(|e| {
            format!(
                "{:06o} {} {}\t{}",
                e["mode"].as_u64().unwrap(),
                e["oid"].as_str().unwrap(),
                e["stage"],
                text(&e["path"])
            )
        })
        .collect();
    assert_eq!(index, lines(&git(dir, &["ls-files", "-s"])));
    assert_eq!(texts(&r[15]), ["false"]);
    assert_eq!(r[16], json!(false));
}

#[test]
fn history() {
    let s = Scratch::new("history");
    let dir = s.path();
    repo_with(dir, &[("a.txt", "one\ntwo\nthree\n")]);
    git(dir, &["checkout", "-q", "-b", "side"]);
    write_files(dir, &[("a.txt", "one\ntwo\nthree\nfour\n")]);
    git(dir, &["commit", "-q", "-am", "side: add four"]);
    git(dir, &["checkout", "-q", "main"]);
    write_files(dir, &[("b.txt", "bee\n")]);
    git(dir, &["add", "b.txt"]);
    git(dir, &["commit", "-q", "-m", "main: add bee"]);
    git(dir, &["merge", "-q", "--no-edit", "side"]);
    let r = ok(
        dir,
        json!([
            {"op": "log", "tips": [b64("HEAD")]},
            {"op": "log", "tips": [b64("HEAD")], "topo": true},
            {"op": "log", "tips": [b64("HEAD")], "hidden": [b64("side")], "limit": 5, "grep": b64("BEE")},
            {"op": "commit_info", "rev": b64("side")},
            {"op": "merge_bases", "one": b64("main~1"), "two": b64("side")},
            {"op": "commit_tips", "head": true},
            {"op": "blame", "rev": b64("HEAD"), "path": b64("a.txt"), "start": 2, "end": 4},
            {"op": "search", "rev": b64("HEAD"), "pattern": b64("four")},
            {"op": "search", "rev": null, "pattern": b64("bee")},
        ]),
    );
    let shas = |v: &Value| {
        v.as_array()
            .unwrap()
            .iter()
            .map(|c| c["sha"].as_str().unwrap().to_string())
            .collect::<Vec<_>>()
    };
    assert_eq!(shas(&r[0]), lines(&git(dir, &["log", "--format=%H"])));
    assert_eq!(
        shas(&r[1]),
        lines(&git(dir, &["log", "--topo-order", "--format=%H"]))
    );
    assert_eq!(
        shas(&r[2]),
        lines(&git(
            dir,
            &["log", "-i", "--grep=BEE", "--format=%H", "HEAD", "^side"]
        ))
    );
    let info = &r[3];
    assert_eq!(info["sha"], json!(rev(dir, "side")));
    assert_eq!(info["parents"], json!([rev(dir, "main~2")]));
    assert_eq!(text(&info["author"]["name"]), "A U Thor");
    assert_eq!(info["author"]["time"], json!(1_700_000_000));
    assert_eq!(info["author"]["offset"], json!(3600));
    assert_eq!(text(&info["committer"]["email"]), "committer@example.com");
    assert_eq!(text(&info["message"]), "side: add four\n");
    assert_eq!(
        r[4],
        json!(lines(&git(dir, &["merge-base", "--all", "main~1", "side"])))
    );
    let tips: BTreeSet<String> = r[5]
        .as_array()
        .unwrap()
        .iter()
        .map(|t| t.as_str().unwrap().to_string())
        .collect();
    assert_eq!(tips, BTreeSet::from([rev(dir, "main"), rev(dir, "side")]));
    let porcelain = git(
        dir,
        &["blame", "--porcelain", "-L", "2,4", "HEAD", "--", "a.txt"],
    );
    let git_lines: Vec<(String, u32)> = porcelain
        .lines()
        .filter(|l| {
            l.len() > 40
                && l.as_bytes()[40] == b' '
                && l[..40].bytes().all(|b| b.is_ascii_hexdigit())
        })
        .map(|l| {
            let mut words = l.split(' ');
            let sha = words.next().unwrap().to_string();
            let _orig = words.next();
            (sha, words.next().unwrap().parse().unwrap())
        })
        .collect();
    let blamed: Vec<(String, u32)> = r[6]
        .as_array()
        .unwrap()
        .iter()
        .map(|l| {
            (
                l["sha"].as_str().unwrap().to_string(),
                l["line"].as_u64().unwrap() as u32,
            )
        })
        .collect();
    assert_eq!(blamed, git_lines);
    assert_eq!(text(&r[6][2]["author"]["name"]), "A U Thor");
    assert_eq!(
        r[7],
        json!({"hits": [{"path": b64("a.txt"), "line": 4, "text": b64("four")}], "truncated": false})
    );
    assert_eq!(
        r[8],
        json!({"hits": [{"path": b64("b.txt"), "line": 1, "text": b64("bee")}], "truncated": false})
    );
}

/// A merge's diff is git's dense combined diff, as `git show` prints a merge.
#[test]
fn a_merge_diff_is_the_dense_combined_diff() {
    let s = Scratch::new("combined");
    let dir = s.path();
    let base: String = (1..=12).map(|n| format!("line {n}\n")).collect();
    let with = |pairs: &[(&str, &str)]| {
        pairs
            .iter()
            .fold(base.clone(), |text, (from, to)| text.replace(from, to))
    };
    repo_with(dir, &[("a.txt", &base), ("b.txt", "b\n")]);
    git(dir, &["checkout", "-q", "-b", "side"]);
    let side = with(&[("line 2\n", "side 2\n"), ("line 9\n", "side 9\n")]);
    write_files(dir, &[("a.txt", &side), ("b.txt", "side b\n")]);
    git(dir, &["commit", "-q", "-am", "side"]);
    git(dir, &["checkout", "-q", "main"]);
    let main = with(&[("line 5\n", "main 5\n"), ("line 9\n", "main 9\n")]);
    write_files(dir, &[("a.txt", &main)]);
    git(dir, &["commit", "-q", "-am", "main"]);
    // The merge conflicts at line 9; the resolution takes text from neither side.
    let merged = git_command(dir, &["merge", "-q", "side"]).output().unwrap();
    assert!(!merged.status.success());
    let resolved = with(&[
        ("line 2\n", "side 2\n"),
        ("line 5\n", "main 5\n"),
        ("line 9\n", "both 9\n"),
    ]);
    write_files(dir, &[("a.txt", &resolved), ("b.txt", "merged b\n")]);
    git(dir, &["commit", "-q", "-am", "merge"]);
    let shown = git(dir, &["show", "--format=", "HEAD"]);
    assert!(shown.contains("diff --cc a.txt"), "{shown}");
    let diff = one(dir, json!({"op": "commit_diff", "rev": b64("HEAD")}));
    assert_eq!(text(&diff), shown);
}

#[test]
fn diff() {
    let s = Scratch::new("diff");
    let dir = s.path();
    let body: String = (1..=30).map(|n| format!("line {n}\n")).collect();
    repo_with(
        dir,
        &[
            ("a.txt", "one\ntwo\n"),
            ("moved.txt", &body),
            ("gone.txt", "bye\n"),
        ],
    );
    write_files(dir, &[("a.txt", "one\n2\nthree\n"), ("new.txt", "fresh\n")]);
    std::fs::rename(dir.join("moved.txt"), dir.join("renamed.txt")).unwrap();
    std::fs::remove_file(dir.join("gone.txt")).unwrap();
    git(dir, &["add", "-A"]);
    git(dir, &["commit", "-q", "-m", "change"]);
    let r = ok(
        dir,
        json!([
            {"op": "changed_files", "base": b64("HEAD~1"), "head": b64("HEAD")},
            {"op": "name_status", "base": b64("HEAD~1"), "head": b64("HEAD")},
            {"op": "patch", "base": b64("HEAD~1"), "head": b64("HEAD")},
            {"op": "patch", "base": b64("HEAD~1"), "head": b64("HEAD"), "paths": [b64("a.txt")], "context": 1},
            {"op": "commit_diff", "rev": b64("HEAD")},
            {"op": "diff_stat", "base": b64("HEAD~1"), "head": b64("HEAD")},
        ]),
    );
    let numstat: Vec<String> = r[0]
        .as_array()
        .unwrap()
        .iter()
        .map(|c| {
            let path = match c["old_path"].as_str() {
                Some(_) => format!("{} => {}", text(&c["old_path"]), text(&c["path"])),
                None => text(&c["path"]),
            };
            format!("{}\t{}\t{path}", c["additions"], c["deletions"])
        })
        .collect();
    let mut git_numstat = lines(&git(dir, &["diff", "--numstat", "-M", "HEAD~1", "HEAD"]));
    git_numstat.sort_by_key(|l| {
        l.rsplit('\t')
            .next()
            .unwrap()
            .rsplit(" => ")
            .next()
            .unwrap()
            .to_string()
    });
    assert_eq!(numstat, git_numstat);
    let name_status: Vec<String> = r[1]
        .as_array()
        .unwrap()
        .iter()
        .map(|c| match c["old_path"].as_str() {
            Some(_) => format!(
                "{}{:03}\t{}\t{}",
                c["status"].as_str().unwrap(),
                c["similarity"],
                text(&c["old_path"]),
                text(&c["path"])
            ),
            None => format!("{}\t{}", c["status"].as_str().unwrap(), text(&c["path"])),
        })
        .collect();
    let mut git_name_status = lines(&git(
        dir,
        &["diff", "--name-status", "-M", "HEAD~1", "HEAD"],
    ));
    git_name_status.sort_by_key(|l| l.rsplit('\t').next().unwrap().to_string());
    assert_eq!(name_status, git_name_status);
    assert_eq!(text(&r[2]), git(dir, &["diff", "HEAD~1", "HEAD"]));
    assert_eq!(
        text(&r[3]),
        git(dir, &["diff", "-U1", "HEAD~1", "HEAD", "--", "a.txt"])
    );
    assert_eq!(text(&r[4]), git(dir, &["show", "--format=", "HEAD"]));
    assert_eq!(
        r[5].as_str().unwrap(),
        git(dir, &["diff", "--stat", "HEAD~1", "HEAD"])
    );
}

#[test]
fn status() {
    let s = Scratch::new("status");
    let dir = s.path();
    repo_with(
        dir,
        &[
            ("kept.txt", "k\n"),
            ("edited.txt", "e\n"),
            ("staged.txt", "s\n"),
            ("removed.txt", "r\n"),
            (".gitignore", "*.log\n"),
        ],
    );
    write_files(
        dir,
        &[
            ("edited.txt", "e2\n"),
            ("staged.txt", "s2\n"),
            ("new/untracked.txt", "u\n"),
            ("debug.log", "d\n"),
            ("secret.key", "x\n"),
        ],
    );
    git(dir, &["add", "staged.txt"]);
    std::fs::remove_file(dir.join("removed.txt")).unwrap();
    let excludes = dir.join("operator-excludes");
    std::fs::write(&excludes, "*.key\noperator-excludes\n").unwrap();
    let mut req = request(
        Some(dir),
        json!([
            {"op": "status", "ignored": true},
            {"op": "unignored", "paths": [b64("debug.log"), b64("secret.key"), b64("kept.txt"), b64("other.txt")]},
            {"op": "worktree_changes", "rev": b64("HEAD")},
            {"op": "worktree_tree", "seed": b64("HEAD")},
        ]),
    );
    req["excludes"] = json!(b64("*.key\noperator-excludes\n"));
    let answer = reply(&req);
    assert!(answer.get("error").is_none(), "{answer}");
    let r = answer["results"].as_array().unwrap();
    let rows: Vec<String> = r[0]
        .as_array()
        .unwrap()
        .iter()
        .map(|row| {
            format!(
                "{}{} {}",
                row["index"].as_str().unwrap(),
                row["worktree"].as_str().unwrap(),
                text(&row["path"])
            )
        })
        .collect();
    let excludes_flag = format!("core.excludesFile={}", excludes.display());
    let mut git_rows = lines(&git(
        dir,
        &[
            "-c",
            &excludes_flag,
            "status",
            "--porcelain=v1",
            "--untracked-files=all",
            "--ignored=matching",
        ],
    ));
    git_rows.sort_by_key(|l| l[3..].to_string());
    assert_eq!(rows, git_rows);
    assert_eq!(texts(&r[1]), ["kept.txt", "other.txt"]);
    let changed: Vec<(String, String)> = r[2]
        .as_array()
        .unwrap()
        .iter()
        .map(|c| (c["status"].as_str().unwrap().to_string(), text(&c["path"])))
        .collect();
    assert_eq!(
        changed,
        [
            ("M", "edited.txt"),
            ("A", "new/untracked.txt"),
            ("D", "removed.txt"),
            ("M", "staged.txt")
        ]
        .map(|(a, b)| (a.to_string(), b.to_string()))
    );
    let tree = r[3].as_str().unwrap();
    assert_eq!(
        lines(&git(dir, &["ls-tree", "-r", "--name-only", tree])),
        [
            ".gitignore",
            "edited.txt",
            "kept.txt",
            "new/untracked.txt",
            "staged.txt"
        ]
    );
}

/// A file the end-of-line filter converts is staged from gix's buffer; every other file is
/// staged as a stream.
#[test]
fn a_converted_file_stages_as_git_stages_it() {
    let s = Scratch::new("converted");
    let dir = s.path();
    repo_with(dir, &[(".gitattributes", "*.txt text eol=lf\n")]);
    write_files(dir, &[("crlf.txt", "a\r\nb\r\n"), ("kept.bin", "x\r\n")]);
    ok(
        dir,
        json!([{"op": "add_to_index", "specs": [b64("crlf.txt"), b64("kept.bin")]}]),
    );
    assert_eq!(git(dir, &["show", ":crlf.txt"]), "a\nb\n");
    assert_eq!(git(dir, &["show", ":kept.bin"]), "x\r\n");
    assert_eq!(
        git(dir, &["status", "--porcelain"]),
        "A  crlf.txt\nA  kept.bin\n"
    );
}

#[test]
fn staging_and_commit() {
    let s = Scratch::new("staging");
    let dir = s.path();
    repo_with(dir, &[("a.txt", "a\n"), ("b.txt", "b\n")]);
    write_files(
        dir,
        &[("a.txt", "a2\n"), ("b.txt", "b2\n"), ("c.txt", "c\n")],
    );
    let r = ok(
        dir,
        json!([
            {"op": "stage_paths", "paths": [b64("a.txt")]},
            {"op": "add_to_index", "specs": [b64("c.txt")]},
            {"op": "unstage_paths", "paths": [b64("c.txt")]},
            {"op": "index_tree"},
            {"op": "commit_index", "message": b64("stage a\n\n\n")},
        ]),
    );
    assert_eq!(r[0], Value::Null);
    let commit = r[4].as_str().unwrap();
    assert_eq!(commit, rev(dir, "HEAD"));
    assert_eq!(r[3].as_str().unwrap(), rev(dir, "HEAD^{tree}"));
    assert_eq!(
        git(dir, &["log", "-1", "--format=%an <%ae>%n%B"]),
        "Op Erator <op@example.com>\nstage a\n\n"
    );
    assert_eq!(git(dir, &["status", "--porcelain"]), " M b.txt\n?? c.txt\n");
    let author = json!({"name": b64("Given"), "email": b64("given@example.com"), "time": 1_600_000_000, "offset": -7200});
    let r = ok(
        dir,
        json!([
            {"op": "commit_paths", "message": b64("b and c"), "paths": [b64("b.txt"), b64("c.txt")], "author": author},
            {"op": "tree_with_worktree_paths", "tree": b64("HEAD~1"), "paths": [b64("c.txt")]},
            {"op": "tree_with_paths_from", "tree": b64("HEAD~1"), "rev": b64("HEAD"), "paths": [b64("b.txt")]},
            {"op": "commit_tree", "tree_rev": b64("HEAD"), "parents": [b64("HEAD")], "message": b64("detached"), "author": author, "committer": author},
        ]),
    );
    assert_eq!(r[0].as_str().unwrap(), rev(dir, "HEAD"));
    assert_eq!(
        git(dir, &["log", "-1", "--format=%an %at %ai|%cn"]),
        "Given 1600000000 2020-09-13 10:26:40 -0200|Op Erator\n"
    );
    assert_eq!(git(dir, &["status", "--porcelain"]), "");
    assert_eq!(
        lines(&git(
            dir,
            &["ls-tree", "-r", "--name-only", r[1].as_str().unwrap()]
        )),
        ["a.txt", "b.txt", "c.txt"]
    );
    assert_eq!(
        git(dir, &["show", &format!("{}:b.txt", r[2].as_str().unwrap())]),
        "b2\n"
    );
    let loose = r[3].as_str().unwrap();
    assert_eq!(
        git(dir, &["log", "-1", "--format=%P %s", loose]),
        format!("{} detached\n", rev(dir, "HEAD"))
    );
    let r = ok(
        dir,
        json!([
            {"op": "commit", "ref_name": b64("refs/heads/made"), "message": b64("made"), "tree_rev": b64("HEAD"), "parents": [b64("HEAD")], "expected": ""},
            {"op": "chain_commit", "ref_name": b64("refs/agent6/chain"), "message": b64("chain"), "fallback": b64("HEAD")},
        ]),
    );
    assert_eq!(r[0].as_str().unwrap(), rev(dir, "refs/heads/made"));
    assert_eq!(r[1], Value::Null, "nothing changed, so no chain commit");
    write_files(dir, &[("d.txt", "d\n")]);
    let made = one(
        dir,
        json!({"op": "chain_commit", "ref_name": b64("refs/agent6/chain"), "message": b64("chain"), "fallback": b64("HEAD")}),
    );
    assert_eq!(made["sha"].as_str().unwrap(), rev(dir, "refs/agent6/chain"));
    assert_eq!(
        made["tree"].as_str().unwrap(),
        rev(dir, "refs/agent6/chain^{tree}")
    );
    let e = error(
        dir,
        json!([{"op": "commit", "ref_name": b64("refs/heads/made"), "message": b64("again"), "tree_rev": b64("HEAD"), "parents": [], "expected": ""}]),
    );
    assert_eq!(e["kind"], json!("failed"));
}

#[test]
fn refs() {
    let s = Scratch::new("refs");
    let dir = s.path();
    repo_with(dir, &[("a.txt", "a\n")]);
    git(dir, &["commit", "-q", "--allow-empty", "-m", "second"]);
    let (one_back, head) = (rev(dir, "HEAD~1"), rev(dir, "HEAD"));
    let zeros = "0".repeat(40);
    let r = ok(
        dir,
        json!([
            {"op": "update_ref", "ref_name": b64("refs/heads/x"), "new": b64("HEAD~1"), "expected": b64(&zeros), "message": b64("make x")},
            {"op": "update_ref", "ref_name": b64("refs/heads/x"), "new": b64("HEAD"), "expected": b64(&one_back)},
            {"op": "update_refs", "edits": [
                {"name": b64("refs/heads/y"), "new": b64(&one_back), "expected": ""},
                {"name": b64("refs/heads/x"), "new": null, "expected": head},
            ], "message": b64("batch")},
            {"op": "delete_ref", "ref_name": b64("refs/heads/y")},
            {"op": "delete_ref", "ref_name": b64("refs/heads/y")},
            {"op": "valid_branch_name", "name": b64("good/name")},
            {"op": "valid_branch_name", "name": b64("-bad")},
            {"op": "valid_ref_name", "name": b64("refs/heads/a..b")},
            {"op": "valid_ref_name", "name": b64("refs/heads/ok")},
        ]),
    );
    assert_eq!(
        &r[3..],
        [
            json!(true),
            json!(false),
            json!(true),
            json!(false),
            json!(false),
            json!(true)
        ]
    );
    assert_eq!(
        git(dir, &["for-each-ref", "--format=%(refname)"]),
        "refs/heads/main\n"
    );
    let e = error(
        dir,
        json!([{"op": "update_ref", "ref_name": b64("refs/heads/main"), "new": b64("HEAD~1"), "expected": b64(&one_back)}]),
    );
    assert_eq!(e["operation"], json!(0));
    assert_eq!(rev(dir, "main"), head);
    for (name, valid) in [("good/name", true), ("-bad", false), ("a..b", false)] {
        let status = git_command(dir, &["check-ref-format", "--branch", name])
            .output()
            .unwrap()
            .status;
        assert_eq!(status.success(), valid, "{name}");
    }
}

#[test]
fn branches_and_worktrees() {
    let s = Scratch::new("branches");
    let dir = s.path().join("main");
    std::fs::create_dir(&dir).unwrap();
    let dir = dir.as_path();
    repo_with(dir, &[("a.txt", "base\n")]);
    let r = ok(
        dir,
        json!([
            {"op": "create_branch", "name": b64("topic")},
            {"op": "head"},
        ]),
    );
    assert_eq!(text(&r[1]["referent"]), "refs/heads/topic");
    write_files(dir, &[("a.txt", "topic\n")]);
    git(dir, &["commit", "-q", "-am", "topic change"]);
    let r = ok(
        dir,
        json!([
            {"op": "switch_branch", "name": b64("main")},
            {"op": "delete_branch_if_merged", "branch": b64("topic")},
            {"op": "checkout_detached", "rev": b64("topic")},
            {"op": "head"},
            {"op": "switch_branch", "name": b64("main")},
            {"op": "merge_tree", "ours": b64("main"), "theirs": b64("topic")},
        ]),
    );
    assert_eq!(r[1], json!(false), "topic is not merged into main");
    assert_eq!(r[3]["referent"], Value::Null);
    assert_eq!(r[3]["sha"], json!(rev(dir, "topic")));
    assert_eq!(
        std::fs::read_to_string(dir.join("a.txt")).unwrap(),
        "base\n"
    );
    assert_eq!(r[5]["conflicted"], json!(false));
    assert_eq!(r[5]["tree"], json!(rev(dir, "topic^{tree}")));

    let linked = s.path().join("linked");
    let r = ok(
        dir,
        json!([
            {"op": "add_worktree", "dest": b64(linked.as_os_str().as_encoded_bytes()), "sha": rev(dir, "topic")},
            {"op": "list_worktrees"},
        ]),
    );
    let listed: Vec<String> = r[1]
        .as_array()
        .unwrap()
        .iter()
        .flat_map(|w| {
            let mut out = vec![format!("worktree {}", text(&w["path"]))];
            out.push(format!("HEAD {}", w["sha"].as_str().unwrap()));
            out.push(match w["branch"].as_str() {
                Some(_) => format!("branch {}", text(&w["branch"])),
                None => "detached".into(),
            });
            out.push(String::new());
            out
        })
        .collect();
    assert_eq!(
        listed,
        lines(&git(dir, &["worktree", "list", "--porcelain"]))
    );
    assert_eq!(
        std::fs::read_to_string(linked.join("a.txt")).unwrap(),
        "topic\n"
    );
    git(&linked, &["status"]);
    write_files(dir, &[("a.txt", "scribble\n")]);
    let r = ok(
        dir,
        json!([
            {"op": "restore_worktree_file", "rel": b64("a.txt")},
            {"op": "remove_worktree", "dest": b64(linked.as_os_str().as_encoded_bytes())},
            {"op": "force_delete_branch", "branch": b64("topic")},
            {"op": "list_worktrees"},
        ]),
    );
    assert_eq!(
        std::fs::read_to_string(dir.join("a.txt")).unwrap(),
        "base\n"
    );
    assert_eq!(&r[1..3], [json!(true), json!(true)]);
    assert_eq!(r[3].as_array().unwrap().len(), 1);
    assert!(!linked.exists());
}

#[test]
fn stash() {
    let s = Scratch::new("stash");
    let dir = s.path();
    repo_with(dir, &[("a.txt", "a\n")]);
    assert_eq!(
        one(dir, json!({"op": "stash_push", "message": b64("")})),
        Value::Null,
        "a clean tree makes no stash"
    );
    write_files(dir, &[("a.txt", "changed\n")]);
    let r = ok(
        dir,
        json!([{"op": "stash_push", "message": b64("keep this")}, {"op": "stash_list"}]),
    );
    let sha = r[0].as_str().unwrap();
    assert_eq!(sha, rev(dir, "refs/stash"));
    assert_eq!(
        r[1],
        json!([{"ref": "stash@{0}", "sha": sha, "subject": b64("On main: keep this")}])
    );
    assert_eq!(
        git(dir, &["stash", "list", "--format=%gd %H %gs"]),
        format!("stash@{{0}} {sha} On main: keep this\n")
    );
    assert_eq!(std::fs::read_to_string(dir.join("a.txt")).unwrap(), "a\n");
    let r = ok(
        dir,
        json!([{"op": "stash_apply", "sha": sha}, {"op": "stash_drop", "sha": sha}, {"op": "stash_list"}]),
    );
    assert_eq!(r, [json!(true), json!(true), json!([])]);
    assert_eq!(
        std::fs::read_to_string(dir.join("a.txt")).unwrap(),
        "changed\n"
    );
}

#[test]
fn local_fetch_and_clone() {
    let s = Scratch::new("clone");
    let origin = s.path().join("origin");
    std::fs::create_dir(&origin).unwrap();
    let fresh = s.path().join("fresh");
    std::fs::create_dir(&fresh).unwrap();
    let dest = s.path().join("dest");
    repo_with(&origin, &[("a.txt", "a\n")]);
    let path = |p: &std::path::Path| b64(p.as_os_str().as_encoded_bytes());
    let answer = reply(&request(
        None,
        json!([
            {"op": "init_repo", "path": path(&fresh), "default_branch": b64("trunk")},
            {"op": "clone_repo", "origin": path(&origin), "dest": path(&dest), "default_branch": b64("trunk")},
        ]),
    ));
    assert_eq!(answer["results"], json!([null, null]), "{answer}");
    assert_eq!(git(&fresh, &["symbolic-ref", "HEAD"]), "refs/heads/trunk\n");
    assert_eq!(rev(&dest, "HEAD"), rev(&origin, "HEAD"));
    assert_eq!(git(&dest, &["symbolic-ref", "HEAD"]), "refs/heads/main\n");
    assert_eq!(git(&dest, &["status", "--porcelain"]), "");
    git(&origin, &["commit", "-q", "--allow-empty", "-m", "later"]);
    let r = ok(
        &dest,
        json!([
            {"op": "list_remotes"},
            {"op": "source_refs", "source": path(&origin), "prefix": b64("refs/heads/")},
            {"op": "fetch_local", "source": path(&origin), "refspecs": [b64("+refs/heads/*:refs/remotes/origin/*")]},
        ]),
    );
    assert_eq!(r[0], json!([{"name": b64("origin"), "url": path(&origin)}]));
    assert_eq!(
        r[1],
        json!([{"name": b64("refs/heads/main"), "oid": rev(&origin, "main")}])
    );
    assert_eq!(
        r[2],
        json!([{"name": b64("refs/remotes/origin/main"), "oid": rev(&origin, "main")}])
    );
    assert_eq!(rev(&dest, "origin/main"), rev(&origin, "main"));
    git(&dest, &["fsck", "--strict"]);
}

#[test]
fn commit_graph_check() {
    let s = Scratch::new("graph");
    let dir = s.path();
    repo_with(dir, &[("a.txt", "a\n")]);
    git(dir, &["commit", "-q", "--allow-empty", "-m", "second"]);
    git(dir, &["commit-graph", "write", "--reachable"]);
    let first = reply(&request(
        Some(dir),
        json!([{"op": "log", "tips": [b64("HEAD")], "topo": true}]),
    ));
    let checked = first["checked_graphs"].as_array().unwrap().clone();
    assert_eq!(checked.len(), 1, "{first}");
    let mut again = request(
        Some(dir),
        json!([{"op": "log", "tips": [b64("HEAD")], "topo": true}]),
    );
    again["checked_graphs"] = json!(checked);
    let second = reply(&again);
    assert_eq!(
        second["checked_graphs"],
        json!([]),
        "a known graph is not reported again"
    );
    assert_eq!(second["results"], first["results"]);
}

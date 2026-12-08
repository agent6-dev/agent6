//! A hostile or damaged repository or working tree: the helper ends by a signal or answers
//! with a typed error, never with a wrong answer, and leaves no lock behind.

mod common;

use std::os::unix::process::ExitStatusExt;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

use common::{Scratch, b64, git, reply, repo_with, request, run_raw, start};
use serde_json::{Value, json};

/// Hex text that does not compress, from a fixed seed.
fn noise(seed: u64, len: usize) -> String {
    let mut state = seed
        .wrapping_mul(6364136223846793005)
        .wrapping_add(1442695040888963407);
    (0..len)
        .map(|_| {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            char::from_digit(((state >> 59) & 0xf) as u32, 16).unwrap()
        })
        .collect()
}

/// How one run of the helper ended.
#[derive(Debug, PartialEq, Eq, PartialOrd, Ord)]
enum Ending {
    Signal(i32),
    TypedError(String),
    Answered,
}

/// Run the request; a reply with results must equal `expected`.
fn ending(input: &[u8], expected: &Value) -> Ending {
    let out = run_raw(input, &[]);
    if let Some(signal) = out.status.signal() {
        return Ending::Signal(signal);
    }
    assert_eq!(
        out.status.code(),
        Some(0),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    let answer: Value = serde_json::from_slice(&out.stdout).unwrap();
    if let Some(error) = answer.get("error") {
        return Ending::TypedError(error["kind"].as_str().unwrap().to_string());
    }
    assert_eq!(&answer["results"], expected, "a wrong answer");
    Ending::Answered
}

/// A pack truncated before or while the helper reads it ends the helper by a signal (SIGBUS
/// on a mapped page past the end) or a typed error, never with wrong results.
#[test]
fn a_truncated_pack_never_gets_a_wrong_answer() {
    let s = Scratch::new("truncated-pack");
    let dir = s.path();
    git(dir, &["init", "-q", "-b", "main"]);
    for i in 0..60 {
        std::fs::write(dir.join(format!("f{}.txt", i % 7)), noise(i, 80_000)).unwrap();
        git(dir, &["add", "-A"]);
        git(dir, &["commit", "-q", "-m", &format!("commit {i}")]);
    }
    git(dir, &["gc", "-q"]);
    let packs: Vec<_> = std::fs::read_dir(dir.join(".git/objects/pack"))
        .unwrap()
        .map(|e| e.unwrap().path())
        .filter(|p| p.extension().is_some_and(|x| x == "pack"))
        .collect();
    assert_eq!(packs.len(), 1);
    let pack = packs[0].clone();
    std::fs::set_permissions(&pack, std::os::unix::fs::PermissionsExt::from_mode(0o644)).unwrap();
    let original = std::fs::read(&pack).unwrap();
    let root = git(dir, &["rev-list", "--max-parents=0", "HEAD"])
        .trim()
        .to_string();
    let input = request(
        Some(dir),
        json!([
            {"op": "log", "tips": [b64("HEAD")], "limit": 3},
            {"op": "log", "tips": [b64("HEAD")]},
            {"op": "patch", "base": b64(&root), "head": b64("HEAD")},
        ]),
    );
    let whole = reply(&input);
    assert!(whole.get("error").is_none(), "{whole}");
    let expected = whole["results"].clone();
    let input = input.to_string().into_bytes();

    std::fs::write(&pack, b"").unwrap();
    let before = ending(&input, &expected);
    assert_ne!(before, Ending::Answered, "an empty pack cannot answer");

    let stop = Arc::new(AtomicBool::new(false));
    let writer = {
        let (stop, pack, original) = (stop.clone(), pack.clone(), original.clone());
        std::thread::spawn(move || {
            while !stop.load(Ordering::SeqCst) {
                std::fs::write(&pack, &original).unwrap();
                std::thread::sleep(Duration::from_millis(2));
                std::fs::OpenOptions::new()
                    .write(true)
                    .open(&pack)
                    .unwrap()
                    .set_len(0)
                    .unwrap();
                std::thread::sleep(Duration::from_millis(1));
            }
            std::fs::write(&pack, &original).unwrap();
        })
    };
    let start = Instant::now();
    let mut endings = std::collections::BTreeMap::new();
    while start.elapsed() < Duration::from_secs(5) || endings.values().sum::<u32>() < 20 {
        *endings.entry(ending(&input, &expected)).or_insert(0u32) += 1;
    }
    stop.store(true, Ordering::SeqCst);
    writer.join().unwrap();
    eprintln!("empty pack before the run: {before:?}; racing writer: {endings:?}");
    assert_eq!(
        ending(&input, &expected),
        Ending::Answered,
        "the restored pack answers"
    );
}

/// The design's probe: a 6 GiB sparse file in the working tree, snapshotted under a 3 GiB
/// address-space limit. The helper hashes the file as a stream and answers the tree git
/// would write, or answers a typed error; it never aborts on an allocation.
#[test]
#[ignore = "hashes and writes 6 GiB: run it with --ignored"]
fn a_file_larger_than_the_address_space_is_staged_as_a_stream() {
    let s = Scratch::new("big-file");
    let dir = s.path();
    repo_with(dir, &[("a.txt", "a\n")]);
    std::fs::File::create(dir.join("big.bin"))
        .unwrap()
        .set_len(6 << 30)
        .unwrap();
    let input = request(Some(dir), json!([{"op": "worktree_tree"}])).to_string();
    let limit = format!("--as={}", 3u64 << 30);
    let out = start(&["/usr/bin/prlimit", &limit, "--"], input.as_bytes(), &[])
        .wait_with_output()
        .unwrap();
    assert_eq!(
        out.status.code(),
        Some(0),
        "{:?}: {}",
        out.status,
        String::from_utf8_lossy(&out.stderr)
    );
    let answer: Value = serde_json::from_slice(&out.stdout).unwrap();
    if let Some(error) = answer.get("error") {
        eprintln!("a typed error: {error}");
        return;
    }
    let tree = answer["results"][0].as_str().unwrap();
    let blob = git(dir, &["hash-object", "--no-filters", "big.bin"]);
    assert_eq!(git(dir, &["rev-parse", &format!("{tree}:big.bin")]), blob);
    assert_eq!(
        git(dir, &["cat-file", "-s", blob.trim()]),
        format!("{}\n", 6u64 << 30)
    );
}

/// A TERM while staging holds `index.lock`: gitoxide's handler removes the lock, then the
/// helper ends by the signal, as git does.
#[test]
fn a_term_while_staging_leaves_no_lock() {
    let s = Scratch::new("term");
    let dir = s.path();
    repo_with(dir, &[("a.txt", "a\n")]);
    // Hashing a large file keeps the lock held long enough to signal.
    std::fs::File::create(dir.join("big.bin"))
        .unwrap()
        .set_len(1 << 30)
        .unwrap();
    let input = request(
        Some(dir),
        json!([{"op": "add_to_index"}, {"op": "commit_index", "message": b64("staged")}]),
    );
    let mut child = start(&[], input.to_string().as_bytes(), &[]);
    let lock = dir.join(".git/index.lock");
    let begun = Instant::now();
    while !lock.exists() {
        assert!(
            child.try_wait().unwrap().is_none(),
            "the helper ended before it took the lock"
        );
        assert!(
            begun.elapsed() < Duration::from_secs(60),
            "the helper never took the lock"
        );
        std::thread::sleep(Duration::from_millis(1));
    }
    let sent = std::process::Command::new("/usr/bin/kill")
        .args(["-TERM", &child.id().to_string()])
        .status()
        .unwrap();
    assert!(sent.success());
    let status = child.wait().unwrap();
    assert_eq!(status.signal(), Some(15), "{status:?}");
    assert!(!lock.exists(), "index.lock is left behind");
    assert_eq!(git(dir, &["log", "--format=%s"]), "first\n");
}

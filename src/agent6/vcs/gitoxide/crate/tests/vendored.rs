//! `vendor/gix-odb` is the registry's gix-odb 0.88.0 with `patches/gix-odb-verify-hashes.patch`.
//!
//! `vendor/gix-odb-0.88.0.sha256` lists the SHA-256 of every file of the published crate.
//! Each vendored file matches its line, except the files the patch names, which match once the
//! patch is reversed at the lines it names; no file is missing and none is added.
//!
//! With network access, this command confirms the list against crates.io (no output: it matches):
//!
//! ```sh
//! curl -sL https://static.crates.io/crates/gix-odb/gix-odb-0.88.0.crate \
//!   | tar -xzf - --to-command='printf "%s  %s\n" "$(sha256sum | cut -d" " -f1)" "${TAR_FILENAME#gix-odb-0.88.0/}"' \
//!   | LC_ALL=C sort -k2 | diff - vendor/gix-odb-0.88.0.sha256
//! ```

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

const ROOT: &str = env!("CARGO_MANIFEST_DIR");

fn sha256(data: &[u8]) -> String {
    let mut hasher = gix::hash::hasher(gix::hash::Kind::Sha256);
    hasher.update(data);
    hasher
        .try_finalize()
        .expect("SHA-256 has no collision check to fail")
        .to_string()
}

/// Every file below `dir`, as paths relative to `base` with `/` separators.
fn files(base: &Path, dir: &Path, out: &mut Vec<String>) {
    for entry in std::fs::read_dir(dir).expect("readable directory") {
        let path = entry.expect("readable entry").path();
        if path.is_dir() {
            files(base, &path, out);
        } else {
            let rela = path.strip_prefix(base).expect("below the base");
            out.push(rela.to_str().expect("ASCII names").replace('\\', "/"));
        }
    }
}

/// One hunk of a unified diff: where it starts in the patched file, and its lines with their
/// leading ' ', '-' or '+'.
struct Hunk {
    new_start: usize,
    lines: Vec<String>,
}

/// The patch's hunks by the path each file has in the crate.
fn hunks(patch: &str) -> BTreeMap<String, Vec<Hunk>> {
    let mut out: BTreeMap<String, Vec<Hunk>> = BTreeMap::new();
    let mut file = String::new();
    for line in patch.split_inclusive('\n') {
        if let Some(rest) = line.strip_prefix("+++ ") {
            let name = rest.split('\t').next().expect("a name").trim_end();
            file = name
                .split_once('/')
                .expect("a leading directory")
                .1
                .to_string();
        } else if let Some(rest) = line.strip_prefix("@@ -") {
            let new = rest.split(" +").nth(1).expect("a new range");
            let start = new
                .split([',', ' '])
                .next()
                .expect("a start")
                .parse()
                .expect("a number");
            out.entry(file.clone()).or_default().push(Hunk {
                new_start: start,
                lines: Vec::new(),
            });
        } else if line.starts_with([' ', '-', '+']) && !line.starts_with("--- ") {
            if let Some(hunk) = out.get_mut(&file).and_then(|h| h.last_mut()) {
                hunk.lines.push(line.to_string());
            }
        }
    }
    out
}

/// `text` with the hunks reversed, each exactly at its stated line; None where a line differs.
fn reverse(text: &str, hunks: &[Hunk]) -> Option<String> {
    let lines: Vec<&str> = text.split_inclusive('\n').collect();
    let mut out = String::new();
    let mut at = 0;
    for hunk in hunks {
        let start = hunk.new_start - 1;
        out.extend(lines.get(at..start)?.iter().copied());
        at = start;
        for line in &hunk.lines {
            let (mark, body) = line.split_at(1);
            if mark != "-" {
                if *lines.get(at)? != body {
                    return None;
                }
                at += 1;
            }
            if mark != "+" {
                out.push_str(body);
            }
        }
    }
    out.extend(lines.get(at..)?.iter().copied());
    Some(out)
}

#[test]
fn vendored_gix_odb_is_the_registry_crate_plus_the_patch() {
    let root = PathBuf::from(ROOT);
    let manifest =
        std::fs::read_to_string(root.join("vendor/gix-odb-0.88.0.sha256")).expect("the manifest");
    let expected: BTreeMap<String, String> = manifest
        .lines()
        .map(|l| {
            let (hash, path) = l.split_once("  ").expect("sha256sum lines");
            (path.to_string(), hash.to_string())
        })
        .collect();
    let crate_dir = root.join("vendor/gix-odb");
    let mut found = Vec::new();
    files(&crate_dir, &crate_dir, &mut found);
    found.sort();
    assert_eq!(
        found,
        expected.keys().cloned().collect::<Vec<_>>(),
        "the vendored files are the crate's files"
    );

    let patch = std::fs::read_to_string(root.join("patches/gix-odb-verify-hashes.patch"))
        .expect("the patch");
    let patched = hunks(&patch);
    assert_eq!(patched.len(), 3, "the patch names three files");
    for (path, hash) in &expected {
        let data = std::fs::read(crate_dir.join(path)).expect("a vendored file");
        match patched.get(path) {
            None => assert_eq!(&sha256(&data), hash, "{path} is unchanged"),
            Some(hunks) => {
                assert_ne!(&sha256(&data), hash, "{path} carries the patch");
                let text = String::from_utf8(data).expect("UTF-8 source");
                let original = reverse(&text, hunks)
                    .unwrap_or_else(|| panic!("the patch reverses cleanly in {path}"));
                assert_eq!(
                    &sha256(original.as_bytes()),
                    hash,
                    "{path} is the published file plus the patch"
                );
            }
        }
    }
}

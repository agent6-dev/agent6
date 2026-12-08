//! Tree changes, line counts and patch text in git's format.

use gix::ObjectId;
use gix::bstr::{BStr, BString, ByteSlice, ByteVec};
use gix::diff::blob::{Algorithm, Diff, InternedInput, sources::byte_lines};
use gix::object::tree::diff::ChangeDetached;
use gix::objs::tree::EntryKind;

use crate::error::{OrFail, Result};
use crate::read::resolve_commit;

/// One changed path between two trees.
#[derive(Debug, Clone)]
pub struct Change {
    /// 'A', 'D', 'M', 'R', 'C' or 'T' (type change).
    pub status: char,
    pub old_path: BString,
    pub path: BString,
    pub old_id: ObjectId,
    pub id: ObjectId,
    pub old_mode: u32,
    pub mode: u32,
    /// Rename similarity in percent.
    pub score: u32,
}

/// The tree of the commit `rev` names.
pub fn commit_tree(repo: &gix::Repository, rev: &BStr) -> Result<ObjectId> {
    Ok(repo
        .find_commit(resolve_commit(repo, rev)?)
        .or_fail()?
        .tree_id()
        .or_fail()?
        .detach())
}

/// The tree of the commit's first parent, or the empty tree for a root commit.
pub fn parent_tree(repo: &gix::Repository, commit: ObjectId) -> Result<ObjectId> {
    if crate::shallow::cut(repo)?.0.contains(&commit) {
        return Ok(ObjectId::empty_tree(repo.object_hash()));
    }
    let commit = repo.find_commit(commit).or_fail()?;
    match commit.parent_ids().next() {
        Some(parent) => Ok(repo
            .find_commit(parent)
            .or_fail()?
            .tree_id()
            .or_fail()?
            .detach()),
        None => Ok(ObjectId::empty_tree(repo.object_hash())),
    }
}

fn mode_bits(kind: EntryKind) -> u32 {
    match kind {
        EntryKind::Tree => 0o040000,
        EntryKind::Blob => 0o100644,
        EntryKind::BlobExecutable => 0o100755,
        EntryKind::Link => 0o120000,
        EntryKind::Commit => 0o160000,
    }
}

/// The changed files between two trees, renames detected (git's `diff.renames` default).
pub fn changes(
    repo: &gix::Repository,
    old: ObjectId,
    new: ObjectId,
    renames: bool,
) -> Result<Vec<Change>> {
    let old_tree = repo.find_tree(old).or_fail()?;
    let new_tree = repo.find_tree(new).or_fail()?;
    let mut options = gix::diff::Options::default();
    if renames {
        options = options.with_rewrites(Some(gix::diff::Rewrites::default()));
    } else {
        options = options.with_rewrites(None);
    }
    let detached = repo
        .diff_tree_to_tree(&old_tree, &new_tree, Some(options))
        .or_fail()?;
    let null = ObjectId::null(repo.object_hash());
    let mut out = Vec::new();
    for change in detached {
        let c = match change {
            ChangeDetached::Addition {
                location,
                entry_mode,
                id,
                ..
            } => {
                if entry_mode.is_tree() {
                    continue;
                }
                Change {
                    status: 'A',
                    old_path: location.clone(),
                    path: location,
                    old_id: null,
                    id,
                    old_mode: 0,
                    mode: mode_bits(entry_mode.kind()),
                    score: 0,
                }
            }
            ChangeDetached::Deletion {
                location,
                entry_mode,
                id,
                ..
            } => {
                if entry_mode.is_tree() {
                    continue;
                }
                Change {
                    status: 'D',
                    old_path: location.clone(),
                    path: location,
                    old_id: id,
                    id: null,
                    old_mode: mode_bits(entry_mode.kind()),
                    mode: 0,
                    score: 0,
                }
            }
            ChangeDetached::Modification {
                location,
                previous_entry_mode,
                previous_id,
                entry_mode,
                id,
            } => {
                if entry_mode.is_tree() && previous_entry_mode.is_tree() {
                    continue;
                }
                let type_change = previous_entry_mode.is_link() != entry_mode.is_link()
                    || previous_entry_mode.is_commit() != entry_mode.is_commit();
                Change {
                    status: if type_change { 'T' } else { 'M' },
                    old_path: location.clone(),
                    path: location,
                    old_id: previous_id,
                    id,
                    old_mode: mode_bits(previous_entry_mode.kind()),
                    mode: mode_bits(entry_mode.kind()),
                    score: 0,
                }
            }
            ChangeDetached::Rewrite {
                source_location,
                source_entry_mode,
                source_id,
                entry_mode,
                id,
                location,
                similarity,
                copy,
                ..
            } => {
                if entry_mode.is_tree() {
                    continue;
                }
                let score = similarity.map_or(100, |s| u32::from(s.percentage()));
                Change {
                    status: if copy { 'C' } else { 'R' },
                    old_path: source_location,
                    path: location,
                    old_id: source_id,
                    id,
                    old_mode: mode_bits(source_entry_mode.kind()),
                    mode: mode_bits(entry_mode.kind()),
                    score,
                }
            }
        };
        out.push(c);
    }
    out.sort_by(|a, b| a.path.cmp(&b.path));
    Ok(out)
}

/// The bytes of a blob, or None when it is larger than the object limit (diffed as binary).
pub fn blob_bytes(repo: &gix::Repository, id: ObjectId) -> Result<Option<Vec<u8>>> {
    if id.is_null() {
        return Ok(Some(Vec::new()));
    }
    if repo.find_header(id).or_fail()?.size() > crate::open::OBJECT_LIMIT {
        return Ok(None);
    }
    Ok(Some(repo.find_object(id).or_fail()?.detach().data))
}

/// One side's content as git diffs it: a gitlink's is its `Subproject commit` line.
fn side_bytes(repo: &gix::Repository, id: ObjectId, mode: u32) -> Result<Option<Vec<u8>>> {
    if mode == 0o160000 {
        return Ok(Some(format!("Subproject commit {id}\n").into_bytes()));
    }
    blob_bytes(repo, id)
}

/// git's binary test: a NUL in the first 8000 bytes.
pub fn is_binary(data: &[u8]) -> bool {
    data[..data.len().min(8000)].contains(&0)
}

/// Added and removed line counts, None for binary.
pub fn line_counts(old: &[u8], new: &[u8]) -> Option<(u32, u32)> {
    if is_binary(old) || is_binary(new) {
        return None;
    }
    let input = InternedInput::new(byte_lines(old), byte_lines(new));
    let mut diff = Diff::compute(Algorithm::Myers, &input);
    diff.postprocess_lines(&input);
    Some((diff.count_additions(), diff.count_removals()))
}

/// git's default function line: the nearest earlier line starting with a letter, `_` or `$`.
fn function_line(lines: &[&[u8]], before: usize) -> Option<String> {
    lines[..before]
        .iter()
        .rev()
        .find(|l| {
            l.first()
                .is_some_and(|c| c.is_ascii_alphabetic() || *c == b'_' || *c == b'$')
        })
        .map(|l| {
            let text = l.trim_end();
            let cut = &text[..text.len().min(80)];
            cut.to_str_lossy().into_owned()
        })
}

fn split_lines(data: &[u8]) -> Vec<&[u8]> {
    data.split_inclusive(|b| *b == b'\n').collect()
}

fn push_line(out: &mut BString, prefix: u8, line: &[u8]) {
    out.push(prefix);
    out.extend_from_slice(line);
    if !line.ends_with(b"\n") {
        out.push_str("\n\\ No newline at end of file\n");
    }
}

/// Unified hunks of two texts, `context` lines around each change, git's merging of near hunks.
pub fn hunks_text(old: &[u8], new: &[u8], context: u32) -> BString {
    let input = InternedInput::new(byte_lines(old), byte_lines(new));
    let mut diff = Diff::compute(Algorithm::Myers, &input);
    diff.postprocess_lines(&input);
    let old_lines = split_lines(old);
    let new_lines = split_lines(new);
    let hunks: Vec<_> = diff.hunks().collect();
    let mut out = BString::default();
    let mut i = 0;
    while i < hunks.len() {
        let mut j = i;
        while j + 1 < hunks.len()
            && hunks[j + 1].before.start - hunks[j].before.end <= context.saturating_mul(2)
        {
            j += 1;
        }
        let start_old = hunks[i].before.start.saturating_sub(context);
        let end_old = hunks[j]
            .before
            .end
            .saturating_add(context)
            .min(old_lines.len() as u32);
        let start_new = hunks[i]
            .after
            .start
            .saturating_sub(hunks[i].before.start - start_old);
        let end_new =
            (hunks[j].after.end + (end_old - hunks[j].before.end)).min(new_lines.len() as u32);
        let range = |start: u32, end: u32| {
            let len = end - start;
            let first = if len == 0 { start } else { start + 1 };
            if len == 1 {
                format!("{first}")
            } else {
                format!("{first},{len}")
            }
        };
        out.push_str(format!(
            "@@ -{} +{} @@",
            range(start_old, end_old),
            range(start_new, end_new)
        ));
        if let Some(name) = function_line(&old_lines, start_old as usize) {
            out.push(b' ');
            out.push_str(name);
        }
        out.push(b'\n');
        let mut o = start_old;
        for h in &hunks[i..=j] {
            while o < h.before.start {
                push_line(&mut out, b' ', old_lines[o as usize]);
                o += 1;
            }
            for k in h.before.clone() {
                push_line(&mut out, b'-', old_lines[k as usize]);
            }
            for k in h.after.clone() {
                push_line(&mut out, b'+', new_lines[k as usize]);
            }
            o = h.before.end;
        }
        while o < end_old {
            push_line(&mut out, b' ', old_lines[o as usize]);
            o += 1;
        }
        i = j + 1;
    }
    out
}

fn short(repo: &gix::Repository, id: &ObjectId) -> String {
    if id.is_null() {
        "0000000".into()
    } else {
        let _ = repo;
        id.to_hex_with_len(7).to_string()
    }
}

/// git's quote_c_style: None when the name needs no quoting.
pub(crate) fn quoted(name: &BStr) -> Option<String> {
    if !name
        .iter()
        .any(|b| *b < 0x20 || *b >= 0x7f || *b == b'"' || *b == b'\\')
    {
        return None;
    }
    let mut out = String::from("\"");
    for b in name.iter() {
        match b {
            7 => out.push_str("\\a"),
            8 => out.push_str("\\b"),
            9 => out.push_str("\\t"),
            10 => out.push_str("\\n"),
            11 => out.push_str("\\v"),
            12 => out.push_str("\\f"),
            13 => out.push_str("\\r"),
            b'"' => out.push_str("\\\""),
            b'\\' => out.push_str("\\\\"),
            b if *b < 0x20 || *b >= 0x7f => out.push_str(&format!("\\{b:03o}")),
            b => out.push(*b as char),
        }
    }
    out.push('"');
    Some(out)
}

/// git's quote_two: the prefix and the name, the whole quoted when the name needs quoting.
pub(crate) fn quote_two(prefix: &str, name: &BStr) -> String {
    match quoted(name) {
        Some(q) => format!("\"{prefix}{}", &q[1..]),
        None => format!("{prefix}{}", name.to_str_lossy()),
    }
}

/// A `---` or `+++` line: git ends a label holding a space with a tab.
fn file_line(marker: &str, label: &str) -> String {
    let tab = if label.contains(' ') { "\t" } else { "" };
    format!("{marker} {label}{tab}\n")
}

/// One file's patch in git's format, its blobs read through `read`.
pub fn file_patch(repo: &gix::Repository, change: &Change, context: u32) -> Result<BString> {
    let mut out = BString::default();
    let (a, b): (&BStr, &BStr) = (change.old_path.as_ref(), change.path.as_ref());
    out.push_str(format!(
        "diff --git {} {}\n",
        quote_two("a/", a),
        quote_two("b/", b)
    ));
    match change.status {
        'A' => out.push_str(format!("new file mode {:o}\n", change.mode)),
        'D' => out.push_str(format!("deleted file mode {:o}\n", change.old_mode)),
        'R' | 'C' => {
            out.push_str(format!("similarity index {}%\n", change.score));
            let word = if change.status == 'R' {
                "rename"
            } else {
                "copy"
            };
            out.push_str(format!(
                "{word} from {}\n{word} to {}\n",
                quote_two("", a),
                quote_two("", b)
            ));
        }
        _ => {}
    }
    if change.old_mode != change.mode && change.old_mode != 0 && change.mode != 0 {
        out.push_str(format!(
            "old mode {:o}\nnew mode {:o}\n",
            change.old_mode, change.mode
        ));
    }
    if change.old_id == change.id {
        return Ok(out);
    }
    let same_mode = change.old_mode == change.mode;
    out.push_str(format!(
        "index {}..{}",
        short(repo, &change.old_id),
        short(repo, &change.id)
    ));
    if same_mode {
        out.push_str(format!(" {:o}", change.mode));
    }
    out.push(b'\n');
    let old = side_bytes(repo, change.old_id, change.old_mode)?;
    let new = side_bytes(repo, change.id, change.mode)?;
    let a_name = if change.status == 'A' {
        "/dev/null".to_string()
    } else {
        quote_two("a/", a)
    };
    let b_name = if change.status == 'D' {
        "/dev/null".to_string()
    } else {
        quote_two("b/", b)
    };
    match (old, new) {
        (Some(old), Some(new)) if !is_binary(&old) && !is_binary(&new) => {
            out.push_str(file_line("---", &a_name));
            out.push_str(file_line("+++", &b_name));
            out.extend_from_slice(&hunks_text(&old, &new, context));
        }
        _ => out.push_str(format!("Binary files {a_name} and {b_name} differ\n")),
    }
    Ok(out)
}

/// The patch of every change, or of the changes touching `paths` when given; a type change
/// prints as git prints it, a deletion and then an addition.
pub fn patch(
    repo: &gix::Repository,
    changes: &[Change],
    paths: Option<&[BString]>,
    context: u32,
) -> Result<BString> {
    let mut out = BString::default();
    for change in changes {
        if let Some(paths) = paths {
            let hit = paths
                .iter()
                .any(|p| change.path == *p || change.old_path == *p);
            if !hit {
                continue;
            }
        }
        if change.status == 'T' {
            let null = ObjectId::null(repo.object_hash());
            let deletion = Change {
                status: 'D',
                id: null,
                mode: 0,
                ..change.clone()
            };
            let addition = Change {
                status: 'A',
                old_id: null,
                old_mode: 0,
                ..change.clone()
            };
            out.extend_from_slice(&file_patch(repo, &deletion, context)?);
            out.extend_from_slice(&file_patch(repo, &addition, context)?);
        } else {
            out.extend_from_slice(&file_patch(repo, change, context)?);
        }
    }
    Ok(out)
}

/// One changed file: path, status letter, the old path of a rename ("" otherwise), and
/// (added, removed) line counts or None for binary.
pub type NumstatRow = (BString, char, BString, Option<(u32, u32)>);

/// Line counts per change.
pub fn numstat(repo: &gix::Repository, changes: &[Change]) -> Result<Vec<NumstatRow>> {
    let mut out = Vec::with_capacity(changes.len());
    for c in changes {
        let counts = match (
            side_bytes(repo, c.old_id, c.old_mode)?,
            side_bytes(repo, c.id, c.mode)?,
        ) {
            (Some(old), Some(new)) => line_counts(&old, &new),
            _ => None,
        };
        let old_path = if matches!(c.status, 'R' | 'C') {
            c.old_path.clone()
        } else {
            BString::default()
        };
        out.push((c.path.clone(), c.status, old_path, counts));
    }
    Ok(out)
}

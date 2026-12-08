//! `git diff --stat` text, as git prints it at its default width of 80 columns (no terminal,
//! no `COLUMNS`, no `diff.stat*` config): names C-quoted, renames as `{old => new}`, the graph
//! scaled to fit.
//!
//! Gap: gitoxide has no `--stat` printer; this module goes when it has one (GAPS.md).

use gix::bstr::{BStr, ByteSlice};

use crate::diff::{self, Change};
use crate::error::{OrFail, Result};

const WIDTH: usize = 80;

/// git's quote_c_style: None when the name needs no quoting.
fn quoted(name: &BStr) -> Option<String> {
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

/// git's pprint_rename: the common leading directories and trailing part outside `{a => b}`.
fn rename_name(a: &BStr, b: &BStr) -> String {
    if quoted(a).is_some() || quoted(b).is_some() {
        let q = |n: &BStr| quoted(n).unwrap_or_else(|| n.to_str_lossy().into_owned());
        return format!("{} => {}", q(a), q(b));
    }
    let (a, b) = (a.as_bytes(), b.as_bytes());
    let mut pfx = 0;
    let mut i = 0;
    while i < a.len() && i < b.len() && a[i] == b[i] {
        if a[i] == b'/' {
            pfx = i + 1;
        }
        i += 1;
    }
    // Walk back from the terminating NUL of each; a common prefix lets the walk see its slash.
    let at = |s: &[u8], k: isize| {
        if k as usize == s.len() {
            0
        } else {
            s[k as usize]
        }
    };
    let (mut x, mut y) = (a.len() as isize, b.len() as isize);
    let floor = pfx as isize - isize::from(pfx > 0);
    let mut sfx = 0usize;
    while floor <= x && floor <= y && at(a, x) == at(b, y) {
        if at(a, x) == b'/' {
            sfx = a.len() - x as usize;
        }
        x -= 1;
        y -= 1;
    }
    let a_mid = a.len().saturating_sub(pfx + sfx);
    let b_mid = b.len().saturating_sub(pfx + sfx);
    let text = |s: &[u8]| String::from_utf8_lossy(s).into_owned();
    let mut out = String::new();
    if pfx + sfx > 0 {
        out.push_str(&text(&a[..pfx]));
        out.push('{');
    }
    out.push_str(&text(&a[pfx..pfx + a_mid]));
    out.push_str(" => ");
    out.push_str(&text(&b[pfx..pfx + b_mid]));
    if pfx + sfx > 0 {
        out.push('}');
        out.push_str(&text(&a[a.len() - sfx..]));
    }
    out
}

fn decimal_width(n: u64) -> usize {
    n.to_string().len()
}

/// git's scale_linear: at least one column for any change.
fn scale(it: u64, width: u64, max_change: u64) -> u64 {
    if it == 0 {
        0
    } else {
        1 + it * (width - 1) / max_change
    }
}

/// One file's row: its printed name and (added, deleted) lines, or (new, old) sizes for binary.
struct Row {
    name: String,
    binary: bool,
    added: u64,
    deleted: u64,
}

/// `git diff --stat` of `changes`; "" when there are none.
pub fn diff_stat(repo: &gix::Repository, changes: &[Change]) -> Result<String> {
    let mut rows = Vec::with_capacity(changes.len());
    for (change, (_, _, _, counts)) in changes.iter().zip(diff::numstat(repo, changes)?) {
        let name = if matches!(change.status, 'R' | 'C') && change.old_path != change.path {
            rename_name(change.old_path.as_bstr(), change.path.as_bstr())
        } else {
            quoted(change.path.as_bstr()).unwrap_or_else(|| change.path.to_str_lossy().into_owned())
        };
        let size = |id: gix::ObjectId| -> Result<u64> {
            if id.is_null() {
                Ok(0)
            } else {
                Ok(repo.find_header(id).or_fail()?.size())
            }
        };
        rows.push(match counts {
            Some((added, deleted)) => Row {
                name,
                binary: false,
                added: u64::from(added),
                deleted: u64::from(deleted),
            },
            None => Row {
                name,
                binary: true,
                added: size(change.id)?,
                deleted: size(change.old_id)?,
            },
        });
    }
    if rows.is_empty() {
        return Ok(String::new());
    }
    let (mut max_len, mut max_change, mut bin_width, mut number_width) =
        (0usize, 0u64, 0usize, 0usize);
    for row in &rows {
        max_len = max_len.max(row.name.chars().count());
        if row.binary {
            bin_width = bin_width.max(14 + decimal_width(row.added) + decimal_width(row.deleted));
            number_width = 3;
        } else {
            max_change = max_change.max(row.added + row.deleted);
        }
    }
    number_width = number_width.max(decimal_width(max_change));
    let width = WIDTH.max(16 + 6 + number_width);
    let mut graph_width = if max_change as usize + 4 > bin_width {
        max_change as usize
    } else {
        bin_width - 4
    };
    let mut name_width = max_len;
    if name_width + number_width + 6 + graph_width > width {
        if graph_width > (width * 3 / 8).saturating_sub(number_width + 6) {
            graph_width = (width * 3 / 8).saturating_sub(number_width + 6).max(6);
        }
        if name_width > width - number_width - 6 - graph_width {
            name_width = width - number_width - 6 - graph_width;
        } else {
            graph_width = width - number_width - 6 - name_width;
        }
    }
    let mut out = String::new();
    let (mut files, mut insertions, mut deletions) = (0u64, 0u64, 0u64);
    for row in &rows {
        files += 1;
        let chars: Vec<char> = row.name.chars().collect();
        let (mut prefix, mut name, mut len) = ("", row.name.clone(), name_width);
        if name_width < chars.len() {
            prefix = "...";
            len = name_width.saturating_sub(3);
            let tail: String = chars[chars.len() - len..].iter().collect();
            name = match tail.find('/') {
                Some(slash) => tail[slash..].to_string(),
                None => tail,
            };
        }
        let padding = " ".repeat(len.saturating_sub(name.chars().count()));
        if row.binary {
            out.push_str(&format!(
                " {prefix}{name}{padding} | {:>number_width$}",
                "Bin"
            ));
            if row.added == 0 && row.deleted == 0 {
                out.push('\n');
            } else {
                out.push_str(&format!(" {} -> {} bytes\n", row.deleted, row.added));
            }
            continue;
        }
        insertions += row.added;
        deletions += row.deleted;
        let (mut add, mut del) = (row.added, row.deleted);
        if graph_width as u64 <= max_change {
            let mut total = scale(add + del, graph_width as u64, max_change);
            if total < 2 && add > 0 && del > 0 {
                total = 2;
            }
            if add < del {
                add = scale(add, graph_width as u64, max_change);
                del = total - add;
            } else {
                del = scale(del, graph_width as u64, max_change);
                add = total - del;
            }
        }
        let changed = row.added + row.deleted;
        let gap = if changed > 0 { " " } else { "" };
        out.push_str(&format!(
            " {prefix}{name}{padding} | {changed:>number_width$}{gap}{}{}\n",
            "+".repeat(add as usize),
            "-".repeat(del as usize)
        ));
    }
    let plural = |n: u64, one: &str, many: &str| {
        if n == 1 {
            format!("{n} {one}")
        } else {
            format!("{n} {many}")
        }
    };
    out.push_str(&format!(
        " {}",
        plural(files, "file changed", "files changed")
    ));
    if insertions > 0 || deletions == 0 {
        out.push_str(&format!(
            ", {}",
            plural(insertions, "insertion(+)", "insertions(+)")
        ));
    }
    if deletions > 0 || insertions == 0 {
        out.push_str(&format!(
            ", {}",
            plural(deletions, "deletion(-)", "deletions(-)")
        ));
    }
    out.push('\n');
    Ok(out)
}

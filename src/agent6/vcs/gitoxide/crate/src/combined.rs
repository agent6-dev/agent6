//! git's dense combined diff (`--cc`) of a merge, as `git show <merge>` prints it.
//!
//! A port of git's combine-diff.c for tree diffs: a path is shown when the merge differs from
//! every parent (renames detected per parent, as `diff.renames` does); within a file, a hunk
//! is shown only where the result differs from every parent ("dense").
//!
//! Gap: gitoxide has no combined (`--cc`) diff; this module goes when it has one (GAPS.md).

use gix::ObjectId;
use gix::bstr::{BString, ByteSlice, ByteVec};
use gix::diff::blob::{Algorithm, Diff, InternedInput, sources::byte_lines};
use gix::prelude::ObjectIdExt;

use crate::diff::{Change, changes, is_binary, quote_two};
use crate::error::{OrFail, Result};

const CONTEXT: u64 = 3;

/// A line lost from some parents, hung before a result line.
#[derive(Clone)]
struct Lost {
    line: Vec<u8>,
    parent_map: u64,
}

/// A result line: the lines lost before it, and per bit whether a parent lacks it.
#[derive(Default)]
struct Sline {
    lost: Vec<Lost>,
    plost: Vec<Lost>,
    bol: Option<(usize, usize)>,
    flag: u64,
    p_lno: Vec<u64>,
}

/// One shown path: the result side and each parent's side.
struct Path {
    path: BString,
    mode: u32,
    id: ObjectId,
    parents: Vec<(ObjectId, u32, char)>,
}

fn abbrev(repo: &gix::Repository, id: &ObjectId) -> String {
    if !id.is_null() && repo.has_object(id) {
        id.attach(repo).shorten_or_id().to_string()
    } else {
        id.to_hex_with_len(7).to_string()
    }
}

/// The content git diffs for one side: a gitlink as its "Subproject commit" line.
fn content(repo: &gix::Repository, id: ObjectId, mode: u32) -> Result<Option<Vec<u8>>> {
    if mode == 0o160000 {
        return Ok(Some(format!("Subproject commit {id}\n").into_bytes()));
    }
    crate::diff::blob_bytes(repo, id)
}

/// The paths every parent's diff touches, in the first parent's order.
fn paths(repo: &gix::Repository, parents: &[ObjectId], tree: ObjectId) -> Result<Vec<Path>> {
    let mut per_parent: Vec<Vec<Change>> = Vec::new();
    for parent in parents {
        let parent_tree = crate::checkout::commit_tree(repo, *parent)?;
        per_parent.push(changes(repo, parent_tree, tree, true)?);
    }
    let mut out = Vec::new();
    'path: for first in &per_parent[0] {
        let mut sides = Vec::new();
        for list in &per_parent {
            match list.iter().find(|c| c.path == first.path) {
                Some(c) => sides.push((
                    c.old_id,
                    c.old_mode,
                    if c.status == 'T' { 'M' } else { c.status },
                )),
                None => continue 'path,
            }
        }
        out.push(Path {
            path: first.path.clone(),
            mode: first.mode,
            id: first.id,
            parents: sides,
        });
    }
    Ok(out)
}

fn coalesce(base: Vec<Lost>, new: Vec<Lost>, parent: usize) -> Vec<Lost> {
    if new.is_empty() {
        return base;
    }
    if base.is_empty() {
        return new;
    }
    #[derive(Clone, Copy, PartialEq)]
    enum Dir {
        Match,
        Base,
        New,
    }
    let (nb, nn) = (base.len(), new.len());
    let mut lcs = vec![vec![0usize; nn + 1]; nb + 1];
    let mut dir = vec![vec![Dir::Base; nn + 1]; nb + 1];
    for d in dir[0].iter_mut().skip(1) {
        *d = Dir::New;
    }
    for i in 1..=nb {
        for j in 1..=nn {
            if base[i - 1].line == new[j - 1].line {
                lcs[i][j] = lcs[i - 1][j - 1] + 1;
                dir[i][j] = Dir::Match;
            } else if lcs[i][j - 1] >= lcs[i - 1][j] {
                lcs[i][j] = lcs[i][j - 1];
                dir[i][j] = Dir::New;
            } else {
                lcs[i][j] = lcs[i - 1][j];
                dir[i][j] = Dir::Base;
            }
        }
    }
    let mut rev = Vec::with_capacity(nb + nn);
    let (mut i, mut j) = (nb, nn);
    while i != 0 || j != 0 {
        match dir[i][j] {
            Dir::Match => {
                let mut l = base[i - 1].clone();
                l.parent_map |= 1 << parent;
                rev.push(l);
                i -= 1;
                j -= 1;
            }
            Dir::New => {
                rev.push(new[j - 1].clone());
                j -= 1;
            }
            Dir::Base => {
                rev.push(base[i - 1].clone());
                i -= 1;
            }
        }
    }
    rev.reverse();
    rev
}

/// git's combine_diff: one parent's diff against the result, recorded in `sline`.
fn combine_diff(parent: &[u8], result: &[u8], sline: &mut [Sline], cnt: usize, n: usize) {
    let nmask = 1u64 << n;
    let input = InternedInput::new(byte_lines(parent), byte_lines(result));
    let mut diff = Diff::compute(Algorithm::Myers, &input);
    diff.postprocess_lines(&input);
    let parent_lines: Vec<&[u8]> = parent.lines_with_terminator().collect();
    for hunk in diff.hunks() {
        let nn = hunk.after.end - hunk.after.start;
        let nb = if nn > 0 {
            hunk.after.start + 1
        } else {
            hunk.after.start
        } as usize;
        let mut lno = nb;
        let bucket = if nn == 0 { nb } else { nb - 1 };
        for k in hunk.before.clone() {
            let line = parent_lines[k as usize];
            let line = line.strip_suffix(b"\n").unwrap_or(line);
            sline[bucket].plost.push(Lost {
                line: line.to_vec(),
                parent_map: nmask,
            });
        }
        for _ in hunk.after.clone() {
            sline[lno - 1].flag |= nmask;
            lno += 1;
        }
    }
    let mut p_lno = 1u64;
    for (lno, s) in sline.iter_mut().enumerate().take(cnt + 1) {
        s.p_lno[n] = p_lno;
        if !s.plost.is_empty() {
            let base = std::mem::take(&mut s.lost);
            let new = std::mem::take(&mut s.plost);
            s.lost = coalesce(base, new, n);
        }
        p_lno += s.lost.iter().filter(|l| l.parent_map & nmask != 0).count() as u64;
        if lno < cnt && s.flag & nmask == 0 {
            p_lno += 1;
        }
    }
    sline[cnt + 1].p_lno[n] = p_lno;
}

fn reuse_combine_diff(sline: &mut [Sline], cnt: usize, i: usize, j: usize) {
    let (imask, jmask) = (1u64 << i, 1u64 << j);
    for s in sline.iter_mut().take(cnt + 1) {
        s.p_lno[i] = s.p_lno[j];
        for l in &mut s.lost {
            if l.parent_map & jmask != 0 {
                l.parent_map |= imask;
            }
        }
        if s.flag & jmask != 0 {
            s.flag |= imask;
        }
    }
    sline[cnt + 1].p_lno[i] = sline[cnt + 1].p_lno[j];
}

fn interesting(s: &Sline, all_mask: u64) -> bool {
    s.flag & all_mask != 0 || !s.lost.is_empty()
}

fn adjust_hunk_tail(sline: &[Sline], all_mask: u64, hunk_begin: usize, i: usize) -> usize {
    if hunk_begin < i && sline[i - 1].flag & all_mask == 0 {
        i - 1
    } else {
        i
    }
}

fn find_next(sline: &[Sline], mark: u64, mut i: usize, cnt: usize, uninteresting: bool) -> usize {
    while i <= cnt {
        let marked = sline[i].flag & mark != 0;
        if marked != uninteresting {
            return i;
        }
        i += 1;
    }
    i
}

fn give_context(sline: &mut [Sline], cnt: usize, num_parent: usize) -> bool {
    let all_mask = (1u64 << num_parent) - 1;
    let mark = 1u64 << num_parent;
    let no_pre_delete = 2u64 << num_parent;
    let context = CONTEXT as usize;
    let mut i = find_next(sline, mark, 0, cnt, false);
    if cnt < i {
        return false;
    }
    while i <= cnt {
        let mut j = i.saturating_sub(context);
        while j < i {
            if sline[j].flag & mark == 0 {
                sline[j].flag |= no_pre_delete;
            }
            sline[j].flag |= mark;
            j += 1;
        }
        loop {
            let mut j = find_next(sline, mark, i, cnt, true);
            if cnt < j {
                return true;
            }
            let k = find_next(sline, mark, j, cnt, false);
            j = adjust_hunk_tail(sline, all_mask, i, j);
            if k < j + context {
                while j < k {
                    sline[j].flag |= mark;
                    j += 1;
                }
                i = k;
                continue;
            }
            i = k;
            let end = (j + context).min(cnt + 1);
            while j < end {
                sline[j].flag |= mark;
                j += 1;
            }
            break;
        }
    }
    true
}

fn make_hunks(sline: &mut [Sline], cnt: usize, num_parent: usize) -> bool {
    let all_mask = (1u64 << num_parent) - 1;
    let mark = 1u64 << num_parent;
    let context = CONTEXT as usize;
    for s in sline.iter_mut().take(cnt + 1) {
        if interesting(s, all_mask) {
            s.flag |= mark;
        } else {
            s.flag &= !mark;
        }
    }
    let mut i = 0;
    while i <= cnt {
        while i <= cnt && sline[i].flag & mark == 0 {
            i += 1;
        }
        if cnt < i {
            break;
        }
        let hunk_begin = i;
        let mut j = i + 1;
        while j <= cnt {
            if sline[j].flag & mark == 0 {
                let mut la = adjust_hunk_tail(sline, all_mask, hunk_begin, j);
                la = if la + context < cnt + 1 {
                    la + context
                } else {
                    cnt + 1
                };
                let mut contin = false;
                while la > 0 && j < la {
                    la -= 1;
                    if sline[la].flag & mark != 0 {
                        contin = true;
                        break;
                    }
                }
                if !contin {
                    break;
                }
                j = la;
            }
            j += 1;
        }
        let hunk_end = j;
        let mut same_diff = 0u64;
        let mut has_interesting = false;
        let mut k = i;
        while k < hunk_end && !has_interesting {
            let this_diff = sline[k].flag & all_mask;
            if this_diff != 0 {
                if same_diff == 0 {
                    same_diff = this_diff;
                } else if same_diff != this_diff {
                    has_interesting = true;
                    break;
                }
            }
            for l in &sline[k].lost {
                if has_interesting {
                    break;
                }
                if same_diff == 0 {
                    same_diff = l.parent_map;
                } else if same_diff != l.parent_map {
                    has_interesting = true;
                }
            }
            k += 1;
        }
        if !has_interesting && same_diff != all_mask {
            for s in &mut sline[hunk_begin..hunk_end] {
                s.flag &= !mark;
            }
        }
        i = hunk_end;
    }
    give_context(sline, cnt, num_parent)
}

fn is_alpha_start(c: u8) -> bool {
    c.is_ascii_alphabetic() || c == b'_' || c == b'$'
}

fn dump_sline(out: &mut BString, sline: &[Sline], result: &[u8], cnt: usize, num_parent: usize) {
    let mark = 1u64 << num_parent;
    let no_pre_delete = 2u64 << num_parent;
    let mut lno = 0;
    loop {
        let mut comment: Option<usize> = None;
        while lno <= cnt && sline[lno].flag & mark == 0 {
            if let Some((start, _)) = sline[lno].bol
                && result.get(start).is_some_and(|c| is_alpha_start(*c))
            {
                comment = Some(start);
            }
            lno += 1;
        }
        if cnt < lno {
            break;
        }
        let mut hunk_end = lno + 1;
        while hunk_end <= cnt && sline[hunk_end].flag & mark != 0 {
            hunk_end += 1;
        }
        let mut rlines = (hunk_end - lno) as u64;
        if cnt < hunk_end {
            rlines -= 1;
        }
        let markers = "@".repeat(num_parent + 1);
        out.push_str(&markers);
        for n in 0..num_parent {
            let l0 = sline[lno].p_lno[n];
            let l1 = sline[hunk_end].p_lno[n];
            out.push_str(format!(" -{l0},{}", l1 - l0));
        }
        out.push_str(format!(" +{},{rlines} ", lno + 1));
        out.push_str(&markers);
        if let Some(start) = comment {
            let text = &result[start..];
            let mut end = 0;
            for (i, c) in text.iter().take(40).enumerate() {
                if *c == 0 || *c == b'\n' {
                    break;
                }
                if !matches!(c, b' ' | b'\t' | b'\r') {
                    end = i;
                }
            }
            if end > 0 {
                out.push(b' ');
                out.extend_from_slice(&text[..end]);
            }
        }
        out.push(b'\n');
        while lno < hunk_end {
            let sl = &sline[lno];
            lno += 1;
            if sl.flag & no_pre_delete == 0 {
                for l in &sl.lost {
                    for j in 0..num_parent {
                        out.push(if l.parent_map & (1 << j) != 0 {
                            b'-'
                        } else {
                            b' '
                        });
                    }
                    out.extend_from_slice(&l.line);
                    out.push(b'\n');
                }
            }
            if cnt < lno {
                break;
            }
            for j in 0..num_parent {
                out.push(if sl.flag & (1 << j) != 0 { b'+' } else { b' ' });
            }
            let (start, len) = sl.bol.unwrap_or((0, 0));
            out.extend_from_slice(&result[start..start + len]);
            out.push(b'\n');
        }
    }
}

fn header(
    repo: &gix::Repository,
    out: &mut BString,
    p: &Path,
    mode_differs: bool,
    file_header: bool,
) {
    out.push_str(format!("diff --cc {}\n", quote_two("", p.path.as_bstr())));
    let parents: Vec<String> = p
        .parents
        .iter()
        .map(|(id, _, _)| abbrev(repo, id))
        .collect();
    out.push_str(format!(
        "index {}..{}\n",
        parents.join(","),
        abbrev(repo, &p.id)
    ));
    let deleted = p.mode == 0;
    let mut added = false;
    if mode_differs {
        added = !deleted && p.parents.iter().all(|(_, _, s)| *s == 'A');
        if added {
            out.push_str(format!("new file mode {:06o}", p.mode));
        } else {
            if deleted {
                out.push_str("deleted file ");
            }
            let modes: Vec<String> = p
                .parents
                .iter()
                .map(|(_, m, _)| format!("{m:06o}"))
                .collect();
            out.push_str(format!("mode {}", modes.join(",")));
            if p.mode != 0 {
                out.push_str(format!("..{:06o}", p.mode));
            }
        }
        out.push(b'\n');
    }
    if !file_header {
        return;
    }
    if added {
        out.push_str("--- /dev/null\n");
    } else {
        out.push_str(format!("--- {}\n", quote_two("a/", p.path.as_bstr())));
    }
    if deleted {
        out.push_str("+++ /dev/null\n");
    } else {
        out.push_str(format!("+++ {}\n", quote_two("b/", p.path.as_bstr())));
    }
}

fn show_path(repo: &gix::Repository, out: &mut BString, p: &Path) -> Result<()> {
    let num_parent = p.parents.len();
    let mode_differs = p.parents.iter().any(|(_, m, _)| *m != p.mode);
    let result = content(repo, p.id, p.mode)?;
    let mut sides = Vec::new();
    for (id, mode, _) in &p.parents {
        sides.push(content(repo, *id, *mode)?);
    }
    let binary = match &result {
        None => true,
        Some(r) => {
            is_binary(r)
                || sides
                    .iter()
                    .any(|s| s.as_ref().is_none_or(|s| is_binary(s)))
        }
    };
    if binary {
        header(repo, out, p, mode_differs, false);
        out.push_str("Binary files differ\n");
        return Ok(());
    }
    let result = result.unwrap_or_default();
    let mut cnt = result.iter().filter(|b| **b == b'\n').count();
    if result.last().is_some_and(|b| *b != b'\n') {
        cnt += 1;
    }
    let mut sline: Vec<Sline> = (0..cnt + 2)
        .map(|_| Sline {
            p_lno: vec![0; num_parent],
            ..Default::default()
        })
        .collect();
    let mut start = 0;
    for (i, line) in result.lines_with_terminator().enumerate() {
        let len = line.strip_suffix(b"\n").unwrap_or(line).len();
        sline[i].bol = Some((start, len));
        start += line.len();
    }
    for (i, side) in sides.iter().enumerate() {
        let same = (0..i).find(|j| p.parents[*j].0 == p.parents[i].0);
        match same {
            Some(j) => reuse_combine_diff(&mut sline, cnt, i, j),
            None => {
                let parent = side.as_deref().unwrap_or_default();
                combine_diff(parent, &result, &mut sline, cnt, i);
            }
        }
    }
    let show = make_hunks(&mut sline, cnt, num_parent);
    if show || mode_differs {
        header(repo, out, p, mode_differs, true);
        dump_sline(out, &sline, &result, cnt, num_parent);
    }
    Ok(())
}

/// `git show --format= <merge> -- .`: the dense combined diff against every parent.
pub fn merge_patch(repo: &gix::Repository, commit: ObjectId) -> Result<BString> {
    let c = repo.find_commit(commit).or_fail()?;
    let parents: Vec<ObjectId> = c.parent_ids().map(|p| p.detach()).collect();
    let tree = c.tree_id().or_fail()?.detach();
    let mut out = BString::default();
    for p in paths(repo, &parents, tree)? {
        show_path(repo, &mut out, &p)?;
    }
    Ok(out)
}

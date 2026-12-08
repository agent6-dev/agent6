//! Blame of a line range with ignored revisions, around gix-blame.
//!
//! gix-blame attributes each line to the commit that last changed it. A line it gives to an
//! ignored commit is then handed on as git's `blame.ignoreRevsFile` does: git's heuristic
//! (`guess_line_blames`: byte-pair fingerprints matched within the diff chunk, then anywhere
//! in the parent) maps it to a parent line, and that line's own blame in the parent is taken;
//! a line with no match stays with the ignored commit. The attribution of a line in a parent
//! depends only on that parent, path and line, so blaming the parent for the mapped lines
//! gives what git's single pass gives.
//!
//! Gap: gitoxide has no ignore list in gix-blame; this module goes when it has one (GAPS.md).

use std::collections::{BTreeMap, HashMap, HashSet};

use gix::ObjectId;
use gix::bstr::{BStr, BString, ByteSlice};
use gix::diff::blob::{Algorithm, Diff, InternedInput};

use crate::error::{Error, OrFail, Result};
use crate::read::resolve_commit;

/// One blamed line: final line number, commit, line number in that commit's file, that file's path.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Line {
    pub line: u32,
    pub commit: ObjectId,
    pub orig_line: u32,
    pub path: BString,
}

/// git's line count: every `\n`, plus an unterminated last line.
fn line_count(data: &[u8]) -> u32 {
    let mut n = data.iter().filter(|b| **b == b'\n').count() as u32;
    if data.last().is_some_and(|b| *b != b'\n') {
        n += 1;
    }
    n
}

fn blob_of(repo: &gix::Repository, commit: ObjectId, path: &BStr) -> Result<Option<Vec<u8>>> {
    let tree = repo.find_commit(commit).or_fail()?.tree().or_fail()?;
    let Some(entry) = tree
        .lookup_entry_by_path(crate::checkout::os_path(path))
        .or_fail()?
    else {
        return Ok(None);
    };
    if !entry.mode().is_blob_or_symlink() {
        return Ok(None);
    }
    Ok(Some(repo.find_blob(entry.oid()).or_fail()?.data.clone()))
}

/// gix-blame of `lines` (0-based) of `path` at `commit`: each requested line's attribution.
fn plain(
    repo: &gix::Repository,
    commit: ObjectId,
    path: &BStr,
    lines: &[u32],
) -> Result<BTreeMap<u32, (ObjectId, u32, BString)>> {
    let mut ranges = gix::blame::BlameRanges::default();
    for &l in lines {
        ranges
            .add_one_based_inclusive_range(l + 1..=l + 1)
            .or_fail()?;
    }
    let options = gix::repository::blame_file::Options {
        ranges,
        rewrites: Some(gix::diff::Rewrites::default()),
        ..Default::default()
    };
    let outcome = repo.blame_file(path, commit, options).or_fail()?;
    let mut out = BTreeMap::new();
    for e in &outcome.entries {
        let source = e
            .source_file_name
            .clone()
            .unwrap_or_else(|| path.to_owned());
        for k in 0..e.len.get() {
            out.insert(
                e.start_in_blamed_file + k,
                (e.commit_id, e.start_in_source_file + k, source.clone()),
            );
        }
    }
    Ok(out)
}

/// The path `path` of `commit` had in `parent`: the same path, or the source of a rename.
fn path_in_parent(
    repo: &gix::Repository,
    parent: ObjectId,
    commit: ObjectId,
    path: &BStr,
) -> Result<Option<BString>> {
    if blob_of(repo, parent, path)?.is_some() {
        return Ok(Some(path.to_owned()));
    }
    let old = crate::checkout::commit_tree(repo, parent)?;
    let new = crate::checkout::commit_tree(repo, commit)?;
    let changes = crate::diff::changes(repo, old, new, true)?;
    Ok(changes
        .into_iter()
        .find(|c| c.status == 'R' && c.path == path)
        .map(|c| c.old_path))
}

/// `git blame --porcelain -L start,end --ignore-revs-file <ignore> [--contents -] <rev> -- <path>`,
/// per line. With `contents`, those bytes are the file (a working tree on top of `rev`): a line
/// the diff from `rev`'s file keeps is blamed there, and any other is not committed (a null id).
pub fn blame(
    repo: &gix::Repository,
    rev: &BStr,
    path: &BStr,
    start: u32,
    end: u32,
    ignore: &[BString],
    contents: Option<&[u8]>,
) -> Result<Vec<Line>> {
    let suspect = resolve_commit(repo, rev)?;
    let committed = blob_of(repo, suspect, path)?;
    let data = match (contents, &committed) {
        (Some(given), _) => given,
        (None, Some(found)) => found.as_slice(),
        (None, None) => return Err(Error::no_answer(format!("no such path {path} in {rev}"))),
    };
    let count = line_count(data);
    if start == 0 || end < start {
        return Err(Error::failed(format!("invalid line range {start},{end}")));
    }
    if count < start {
        return Err(Error::failed(format!(
            "file {path} has only {count} line{}",
            if count == 1 { "" } else { "s" }
        )));
    }
    let end = end.min(count);
    let ignored: HashSet<ObjectId> = ignore
        .iter()
        .map(|r| resolve_commit(repo, r.as_bstr()))
        .collect::<Result<_>>()?;
    let wanted: Vec<u32> = (start - 1..end).collect();
    // Each wanted line of the final file, and the line of `rev`'s file it is blamed at.
    let at: BTreeMap<u32, u32> = match (contents, &committed) {
        (None, _) => wanted.iter().map(|l| (*l, *l)).collect(),
        (Some(_), None) => BTreeMap::new(),
        (Some(given), Some(old)) => kept_lines(old, given, &wanted),
    };
    let asked: Vec<u32> = at.values().copied().collect();
    let found = if asked.is_empty() {
        BTreeMap::new()
    } else {
        attribute(repo, suspect, path, &asked, &ignored)?
    };
    let null = ObjectId::null(repo.object_hash());
    Ok(wanted
        .iter()
        .map(|l| match at.get(l).and_then(|old| found.get(old)) {
            Some((commit, orig, file)) => Line {
                line: l + 1,
                commit: *commit,
                orig_line: orig + 1,
                path: file.clone(),
            },
            None => Line {
                line: l + 1,
                commit: null,
                orig_line: l + 1,
                path: path.to_owned(),
            },
        })
        .collect())
}

/// For each of `wanted` (0-based lines of `new`), the line of `old` it is when the diff keeps it.
fn kept_lines(old: &[u8], new: &[u8], wanted: &[u32]) -> BTreeMap<u32, u32> {
    let mut changed = HashSet::new();
    let mut offsets: Vec<(u32, i64)> = vec![(0, 0)];
    for (a, al, b, bl) in chunks(old, new) {
        changed.extend(b..b + bl);
        offsets.push((b + bl, i64::from(a + al) - i64::from(b + bl)));
    }
    wanted
        .iter()
        .filter(|l| !changed.contains(*l))
        .map(|l| {
            let offset = offsets
                .iter()
                .rev()
                .find(|(from, _)| from <= l)
                .map_or(0, |(_, o)| *o);
            (*l, (i64::from(*l) + offset) as u32)
        })
        .collect()
}

/// The blame of `lines` (0-based) of `path` at `suspect`, a line an ignored commit took handed
/// on to the parent line git's heuristic maps it to: (commit, line in its file, its path).
fn attribute(
    repo: &gix::Repository,
    suspect: ObjectId,
    path: &BStr,
    wanted: &[u32],
    ignored: &HashSet<ObjectId>,
) -> Result<BTreeMap<u32, (ObjectId, u32, BString)>> {
    let mut lines = plain(repo, suspect, path, wanted)?;
    // Lines an ignored commit keeps: git found no parent line for them.
    let mut settled: HashSet<u32> = HashSet::new();
    // Hand lines on from ignored commits until none is left with one.
    loop {
        let mut todo: BTreeMap<(ObjectId, BString), Vec<(u32, u32)>> = BTreeMap::new();
        for (final_line, (commit, source, file)) in &lines {
            if ignored.contains(commit) && !settled.contains(final_line) {
                todo.entry((*commit, file.clone()))
                    .or_default()
                    .push((*final_line, *source));
            }
        }
        let mut moved = false;
        for ((commit, file), group) in todo {
            let handed = hand_on(repo, commit, file.as_bstr(), &group)?;
            // Blame each parent once for all the lines handed to it.
            let mut by_parent: BTreeMap<(ObjectId, BString), Vec<(u32, u32)>> = BTreeMap::new();
            for (final_line, target) in handed {
                match target {
                    Some((parent, parent_path, parent_line)) => by_parent
                        .entry((parent, parent_path))
                        .or_default()
                        .push((final_line, parent_line)),
                    None => {
                        settled.insert(final_line);
                    }
                }
            }
            for ((parent, parent_path), pairs) in by_parent {
                let mut asked: Vec<u32> = pairs.iter().map(|(_, l)| *l).collect();
                asked.sort_unstable();
                asked.dedup();
                let found = plain(repo, parent, parent_path.as_bstr(), &asked)?;
                for (final_line, parent_line) in pairs {
                    if let Some(hit) = found.get(&parent_line) {
                        lines.insert(final_line, hit.clone());
                        moved = true;
                    }
                }
            }
        }
        if !moved {
            break;
        }
    }
    Ok(lines)
}

/// For lines (final line, line in `commit`'s file) of an ignored commit: the parent, its path
/// and the parent line each goes to, or None where it stays with the commit.
#[allow(clippy::type_complexity)]
fn hand_on(
    repo: &gix::Repository,
    commit: ObjectId,
    path: &BStr,
    group: &[(u32, u32)],
) -> Result<Vec<(u32, Option<(ObjectId, BString, u32)>)>> {
    let target = blob_of(repo, commit, path)?.unwrap_or_default();
    let parents: Vec<ObjectId> = repo
        .find_commit(commit)
        .or_fail()?
        .parent_ids()
        .map(|p| p.detach())
        .collect();
    let mut left: Vec<(u32, u32)> = group.to_vec();
    let mut out = Vec::new();
    for parent in parents {
        if left.is_empty() {
            break;
        }
        let Some(parent_path) = path_in_parent(repo, parent, commit, path)? else {
            continue;
        };
        let Some(old) = blob_of(repo, parent, parent_path.as_bstr())? else {
            continue;
        };
        let guesses = guess_all(&old, &target);
        let mut still = Vec::new();
        for (final_line, line) in left {
            match guesses.get(&line) {
                Some(Some(p)) => out.push((final_line, Some((parent, parent_path.clone(), *p)))),
                Some(None) => still.push((final_line, line)),
                // Outside every chunk: unchanged, so it maps by offset (normally passed already).
                None => out.push((
                    final_line,
                    Some((
                        parent,
                        parent_path.clone(),
                        unchanged_line(&old, &target, line),
                    )),
                )),
            }
        }
        left = still;
    }
    out.extend(left.into_iter().map(|(f, _)| (f, None)));
    Ok(out)
}

/// The diff chunks git's blame uses: (parent start, parent len, target start, target len).
fn chunks(old: &[u8], new: &[u8]) -> Vec<(u32, u32, u32, u32)> {
    let input = InternedInput::new(
        gix::diff::blob::sources::byte_lines(old),
        gix::diff::blob::sources::byte_lines(new),
    );
    let mut diff = Diff::compute(Algorithm::Myers, &input);
    diff.postprocess_lines(&input);
    diff.hunks()
        .map(|h| {
            (
                h.before.start,
                h.before.end - h.before.start,
                h.after.start,
                h.after.end - h.after.start,
            )
        })
        .collect()
}

fn unchanged_line(old: &[u8], new: &[u8], line: u32) -> u32 {
    let mut offset: i64 = 0;
    for (a, al, b, bl) in chunks(old, new) {
        if b > line {
            break;
        }
        offset = i64::from(a + al) - i64::from(b + bl);
    }
    (i64::from(line) + offset) as u32
}

/// git's guess for every target line inside a chunk: Some(parent line) or None (unblamable).
/// Chunks run in order over one set of parent fingerprints, which the fuzzy matching consumes.
fn guess_all(old: &[u8], new: &[u8]) -> HashMap<u32, Option<u32>> {
    let mut parent = fingerprints(old);
    let target = fingerprints(new);
    let mut out = HashMap::new();
    for (a, al, b, bl) in chunks(old, new) {
        if bl == 0 {
            continue;
        }
        let fuzzy = fuzzy_find_matching_lines(
            &mut parent,
            &target,
            a as i32,
            al as i32,
            b as i32,
            bl as i32,
        );
        for i in 0..bl as i32 {
            let target_idx = b as i32 + i;
            let best = match &fuzzy {
                Some(m) if m[i as usize] >= 0 => m[i as usize],
                _ => scan_parent_range(&parent, &target, target_idx),
            };
            out.insert(target_idx as u32, (best >= 0).then_some(best as u32));
        }
    }
    out
}

/// A line's multiset of lower-cased byte pairs, whitespace as 0 and added at both ends.
type Fingerprint = HashMap<u16, i32>;

fn fingerprints(data: &[u8]) -> Vec<Fingerprint> {
    data.lines_with_terminator().map(fingerprint).collect()
}

fn fingerprint(line: &[u8]) -> Fingerprint {
    let mut out = Fingerprint::new();
    let mut c0: u16 = 0;
    for p in 0..=line.len() {
        let c1: u16 = match line.get(p) {
            None => 0,
            Some(b' ' | b'\t' | b'\n' | b'\r') => 0,
            Some(b) => u16::from(b.to_ascii_lowercase()),
        };
        let hash = c0 | (c1 << 8);
        c0 = c1;
        if hash == 0 {
            continue;
        }
        *out.entry(hash).or_default() += 1;
    }
    out
}

fn similarity(a: &Fingerprint, b: &Fingerprint) -> i32 {
    b.iter()
        .filter_map(|(k, nb)| a.get(k).map(|na| (*na).min(*nb)))
        .sum()
}

fn subtract(a: &mut Fingerprint, b: &Fingerprint) {
    for (k, nb) in b {
        if let Some(na) = a.get_mut(k) {
            if *na <= *nb {
                a.remove(k);
            } else {
                *na -= nb;
            }
        }
    }
}

/// git's scan_parent_range over the whole parent: the best line at similarity 10 or more,
/// ties to the line nearest the target line; -1 when none.
fn scan_parent_range(parent: &[Fingerprint], target: &[Fingerprint], t_idx: i32) -> i32 {
    let mut best_val = 10;
    let mut best_idx = -1;
    for (p_idx, fp) in parent.iter().enumerate() {
        let p_idx = p_idx as i32;
        let sim = similarity(&target[t_idx as usize], fp);
        if sim < best_val {
            continue;
        }
        if sim == best_val && best_idx != -1 && (best_idx - t_idx).abs() < (p_idx - t_idx).abs() {
            continue;
        }
        best_val = sim;
        best_idx = p_idx;
    }
    best_idx
}

const NOT_CALCULATED: i32 = -1;
const NOTHING_MATCHES: i32 = -2;

struct Mapping {
    destination_start: i32,
    destination_length: i32,
    source_start: i32,
    source_length: i32,
}

fn map_line_number(line: i32, m: &Mapping) -> i32 {
    ((line - m.source_start) * 2 + 1) * m.destination_length / (m.source_length * 2)
        + m.destination_start
}

/// The fuzzy matcher's state for one chunk: arrays over the chunk's target lines.
struct Fuzzy<'a> {
    parent: &'a mut [Fingerprint],
    target: &'a [Fingerprint],
    similarities: Vec<i32>,
    certainties: Vec<i32>,
    second_best: Vec<i32>,
    result: Vec<i32>,
    max_a: i32,
    max_b: i32,
    map: Mapping,
}

impl Fuzzy<'_> {
    /// Index of the similarity of parent line `line_a` (absolute) and target line `b` (chunk-local).
    fn sim_at(&self, line_a: i32, b: i32, closest_a: i32) -> usize {
        (line_a - closest_a + self.max_a + b * (self.max_a * 2 + 1)) as usize
    }

    #[allow(clippy::too_many_arguments)]
    fn best_matches(
        &mut self,
        start_a: i32,
        length_a: i32,
        start_b: i32,
        local_b: i32,
        off_b: i32,
    ) {
        let i_b = (off_b + local_b) as usize;
        if self.certainties[i_b] != NOT_CALCULATED {
            return;
        }
        let closest = map_line_number(local_b + start_b, &self.map) - start_a;
        let search_start = (closest - self.max_a).max(0);
        let search_end = (closest + self.max_a + 1).min(length_a);
        let (mut best, mut second, mut best_i, mut second_i) = (0, 0, 0, 0);
        for i in search_start..search_end {
            let at = self.sim_at(i, off_b + local_b, closest);
            if self.similarities[at] == -1 {
                let fa = &self.parent[(start_a + i) as usize];
                let fb = &self.target[(start_b + local_b) as usize];
                self.similarities[at] = similarity(fb, fa) * (1000 - (i - closest).abs());
            }
            let s = self.similarities[at];
            if s > best {
                second = best;
                second_i = best_i;
                best = s;
                best_i = i;
            } else if s > second {
                second = s;
                second_i = i;
            }
        }
        if best == 0 {
            self.certainties[i_b] = NOTHING_MATCHES;
            self.result[i_b] = -1;
        } else {
            self.certainties[i_b] = best * 2 - second;
            self.result[i_b] = start_a + best_i;
            self.second_best[i_b] = start_a + second_i;
        }
    }

    /// git's fuzzy_find_matching_lines_recurse; `off_b` is where this call's lines start in the arrays.
    fn recurse(&mut self, start_a: i32, start_b: i32, length_a: i32, length_b: i32, off_b: i32) {
        let mut most_certain_b = -1;
        let mut most_certainty = -1;
        for i in 0..length_b {
            self.best_matches(start_a, length_a, start_b, i, off_b);
            let c = self.certainties[(off_b + i) as usize];
            if c > most_certainty {
                most_certainty = c;
                most_certain_b = i;
            }
        }
        if most_certain_b == -1 {
            return;
        }
        let most_certain_a = self.result[(off_b + most_certain_b) as usize];
        let fb = self.target[(start_b + most_certain_b) as usize].clone();
        subtract(&mut self.parent[most_certain_a as usize], &fb);

        let inv_min = (most_certain_b - self.max_b).max(0);
        let inv_max = (most_certain_b + self.max_b + 1).min(length_b);
        for i in inv_min..inv_max {
            let closest = map_line_number(i + start_b, &self.map) - start_a;
            if (most_certain_a - start_a - closest).abs() > self.max_a {
                continue;
            }
            let at = self.sim_at(most_certain_a - start_a, off_b + i, closest);
            self.similarities[at] = -1;
        }
        for i in (inv_min..most_certain_b).rev() {
            let k = (off_b + i) as usize;
            if self.certainties[k] >= 0
                && (self.result[k] >= most_certain_a || self.second_best[k] >= most_certain_a)
            {
                self.certainties[k] = NOT_CALCULATED;
            }
        }
        for i in most_certain_b + 1..inv_max {
            let k = (off_b + i) as usize;
            if self.certainties[k] >= 0
                && (self.result[k] <= most_certain_a || self.second_best[k] <= most_certain_a)
            {
                self.certainties[k] = NOT_CALCULATED;
            }
        }
        if most_certain_b > 0 {
            self.recurse(
                start_a,
                start_b,
                most_certain_a + 1 - start_a,
                most_certain_b,
                off_b,
            );
        }
        if most_certain_b + 1 < length_b {
            let second_a = most_certain_a;
            let offset_b = most_certain_b + 1;
            self.recurse(
                second_a,
                start_b + offset_b,
                length_a + start_a - second_a,
                length_b - offset_b,
                off_b + offset_b,
            );
        }
    }
}

/// git's fuzzy_find_matching_lines for one chunk: per target line, the parent line or -1.
fn fuzzy_find_matching_lines(
    parent: &mut [Fingerprint],
    target: &[Fingerprint],
    start_a: i32,
    length_a: i32,
    start_b: i32,
    length_b: i32,
) -> Option<Vec<i32>> {
    if length_a <= 0 {
        return None;
    }
    let mut max_a = 10;
    if max_a >= length_a {
        max_a = length_a - 1;
    }
    let max_b = ((2 * max_a + 1) * length_b - 1) / length_a;
    let count = (length_b * (max_a * 2 + 1)) as usize;
    let mut f = Fuzzy {
        parent,
        target,
        similarities: vec![-1; count],
        certainties: vec![NOT_CALCULATED; length_b as usize],
        second_best: vec![-1; length_b as usize],
        result: vec![-1; length_b as usize],
        max_a,
        max_b,
        map: Mapping {
            destination_start: start_a,
            destination_length: length_a,
            source_start: start_b,
            source_length: length_b,
        },
    };
    f.recurse(start_a, start_b, length_a, length_b, 0);
    Some(f.result)
}

//! Reads: revisions, refs, objects, trees, the index, config values, the log.

use std::cmp::Reverse;
use std::collections::{BinaryHeap, HashMap, HashSet};

use gix::ObjectId;
use gix::bstr::{BStr, BString, ByteSlice};

use crate::error::{Error, OrFail, Result};

/// The id `spec` names, peeled to a commit; NoAnswer where git's `rev-parse` would fail.
pub fn resolve_commit(repo: &gix::Repository, spec: &BStr) -> Result<ObjectId> {
    let id = repo
        .rev_parse_single(spec)
        .map_err(|e| Error::no_answer(format!("{spec}: {e}")))?;
    let object = id.object().or_fail()?;
    let commit = object
        .peel_to_commit()
        .map_err(|e| Error::no_answer(format!("{spec}: {e}")))?;
    Ok(commit.id)
}

/// The id `spec` names, not peeled.
pub fn resolve(repo: &gix::Repository, spec: &BStr) -> Result<ObjectId> {
    Ok(repo
        .rev_parse_single(spec)
        .map_err(|e| Error::no_answer(format!("{spec}: {e}")))?
        .detach())
}

/// HEAD: the branch it names (None when detached) and its commit (None when unborn).
pub fn head(repo: &gix::Repository) -> Result<(Option<BString>, Option<ObjectId>)> {
    let head = repo.head().or_fail()?;
    let name = head.referent_name().map(|n| n.as_bstr().to_owned());
    let id = head.id().map(|id| id.detach());
    Ok((name, id))
}

/// Whether the store holds `id`. A file that cannot be read is an error, not "absent":
/// the check reads the object's header, so a link out of the repository is refused.
pub fn object_exists(repo: &gix::Repository, id: &ObjectId) -> Result<bool> {
    use gix::objs::FindHeader;
    // git holds the empty tree in every repository, stored or not.
    if *id == ObjectId::empty_tree(repo.object_hash()) {
        return Ok(true);
    }
    Ok(repo.objects.try_header(id).or_fail()?.is_some())
}

/// The blob at `path` in commit `rev`: its bytes, or None when the path holds no blob.
/// A blob larger than `max_bytes` is refused before it is read.
pub fn blob_at(
    repo: &gix::Repository,
    rev: &BStr,
    path: &BStr,
    max_bytes: Option<u64>,
) -> Result<Option<Vec<u8>>> {
    let commit = repo.find_commit(resolve_commit(repo, rev)?).or_fail()?;
    let tree = commit.tree().or_fail()?;
    let Some(entry) = tree
        .lookup_entry_by_path(crate::checkout::os_path(path))
        .or_fail()?
    else {
        return Ok(None);
    };
    if !entry.mode().is_blob_or_symlink() {
        return Ok(None);
    }
    if let Some(max) = max_bytes {
        let header = repo.find_header(entry.oid()).or_fail()?;
        if header.size() > max {
            return Err(Error::failed(format!(
                "{path} at {rev} is {} bytes, over the limit of {max}",
                header.size()
            )));
        }
    }
    Ok(Some(repo.find_blob(entry.oid()).or_fail()?.data.clone()))
}

/// `git cat-file -s` and `git cat-file blob`: a blob's size, and its bytes when at most `max_bytes`.
pub fn blob(
    repo: &gix::Repository,
    id: ObjectId,
    max_bytes: u64,
) -> Result<(u64, Option<Vec<u8>>)> {
    let header = repo.find_header(id).or_fail()?;
    if header.kind() != gix::objs::Kind::Blob {
        return Err(Error::no_answer(format!(
            "{id}: expected blob, found {}",
            header.kind()
        )));
    }
    if header.size() > max_bytes {
        return Ok((header.size(), None));
    }
    Ok((
        header.size(),
        Some(repo.find_object(id).or_fail()?.detach().data),
    ))
}

/// The commit an annotated tag peels to, read from the objects; "" for any other object.
fn peeled_tag(repo: &gix::Repository, id: &str) -> Result<String> {
    let Ok(id) = ObjectId::from_hex(id.as_bytes()) else {
        return Ok(String::new());
    };
    if repo.find_header(id).or_fail()?.kind() != gix::objs::Kind::Tag {
        return Ok(String::new());
    }
    Ok(repo
        .find_object(id)
        .or_fail()?
        .peel_tags_to_end()
        .or_fail()?
        .id
        .to_string())
}

/// One ref: its full name as stored, its id (a symbolic ref's target's), the symbolic target if
/// any, and the object a tag under `refs/tags/` peels to or "".
pub type RefRow = (BString, String, Option<BString>, String);

/// Every ref, or those whose name starts with `prefix`; an empty prefix is a bad request, as
/// null already lists every ref.
pub fn refs(repo: &gix::Repository, prefix: Option<&BStr>) -> Result<Vec<RefRow>> {
    if prefix.is_some_and(|p| p.is_empty()) {
        return Err(Error::new(
            crate::error::Kind::BadRequest,
            "an empty ref prefix: null lists every ref",
        ));
    }
    let platform = repo.references().or_fail()?;
    let iter = match prefix {
        Some(p) => platform.prefixed(p).or_fail()?,
        None => platform.all().or_fail()?,
    };
    let mut out = Vec::new();
    for reference in iter {
        let reference = reference.map_err(crate::error::from_any)?;
        let name = reference.name().as_bstr().to_owned();
        let symbolic = reference
            .target()
            .try_name()
            .map(|n| n.as_bstr().to_owned());
        // git's for-each-ref shows the stored id; only a symbolic ref is followed.
        let id = match reference.target().try_id() {
            Some(id) => id.to_string(),
            None => match reference.follow() {
                Some(Ok(mut next)) => {
                    let mut hops = 0;
                    loop {
                        if let Some(id) = next.target().try_id() {
                            break id.to_string();
                        }
                        hops += 1;
                        match next.follow() {
                            Some(Ok(n)) if hops < 5 => next = n,
                            _ => break String::new(),
                        }
                    }
                }
                _ => String::new(),
            },
        };
        let peeled = if name.starts_with(b"refs/tags/") {
            peeled_tag(repo, &id)?
        } else {
            String::new()
        };
        out.push((name, id, symbolic, peeled));
    }
    Ok(out)
}

/// The commits every ref and, with `with_head`, HEAD peel to, each once, refs first; a ref
/// naming no commit is left out.
pub fn commit_tips(repo: &gix::Repository, with_head: bool) -> Result<Vec<ObjectId>> {
    let mut ids: Vec<String> = refs(repo, None)?
        .into_iter()
        .map(|(_, id, _, peeled)| if peeled.is_empty() { id } else { peeled })
        .collect();
    if let (true, (_, Some(head))) = (with_head, head(repo)?) {
        ids.push(head.to_string());
    }
    let mut seen = HashSet::new();
    let mut out = Vec::new();
    for id in ids {
        let Ok(id) = ObjectId::from_hex(id.as_bytes()) else {
            continue;
        };
        if repo.find_header(id).or_fail()?.kind() == gix::objs::Kind::Commit && seen.insert(id) {
            out.push(id);
        }
    }
    Ok(out)
}

/// `git merge-base --all <one> <two>`.
pub fn merge_bases(repo: &gix::Repository, one: &BStr, two: &BStr) -> Result<Vec<ObjectId>> {
    let (one, two) = (resolve_commit(repo, one)?, resolve_commit(repo, two)?);
    Ok(repo
        .merge_bases_many(one, &[two])
        .or_fail()?
        .into_iter()
        .map(|id| id.detach())
        .collect())
}

/// A signature: name, email, seconds since the epoch, offset from UTC in seconds.
pub type Sig = (BString, BString, i64, i32);

/// One log row: id, parent ids, author, committer, raw message.
pub type LogRow = (String, Vec<String>, Sig, Sig, BString);

/// A time gix cannot read is 0 at +0000, as git's `%ad` and `%aI` read a time past its range.
pub fn sig(s: gix::actor::SignatureRef<'_>) -> Sig {
    let time = s.time().unwrap_or_default();
    (
        s.name.to_owned(),
        s.email.to_owned(),
        time.seconds,
        time.offset,
    )
}

fn row(repo: &gix::Repository, id: ObjectId, roots: &HashSet<ObjectId>) -> Result<LogRow> {
    let commit = repo.find_commit(id).or_fail()?;
    let decoded = commit.decode().or_fail()?;
    let parents = if roots.contains(&id) {
        Vec::new()
    } else {
        decoded.parents().map(|p| p.to_string()).collect()
    };
    let author = sig(decoded.author().or_fail()?);
    let committer = sig(decoded.committer().or_fail()?);
    Ok((
        id.to_string(),
        parents,
        author,
        committer,
        decoded.message.to_owned(),
    ))
}

/// `git log [--topo-order] --max-count=limit <tips> --not <hidden>`; with `grep`, only the
/// commits whose message holds it, compared case-insensitively (`-i --fixed-strings --grep`).
pub fn log(
    repo: &gix::Repository,
    tips: &[BString],
    hidden: &[BString],
    limit: usize,
    grep: Option<&BStr>,
    topo: bool,
) -> Result<Vec<LogRow>> {
    let tips: Vec<ObjectId> = tips
        .iter()
        .map(|t| resolve_commit(repo, t.as_bstr()))
        .collect::<Result<_>>()?;
    let ends: Vec<ObjectId> = hidden
        .iter()
        .map(|t| resolve_commit(repo, t.as_bstr()))
        .collect::<Result<_>>()?;
    let (roots, absent) = crate::shallow::cut(repo)?;
    let needle = grep.map(|g| g.to_str_lossy().to_lowercase());
    let mut out = Vec::new();
    let mut take = |id: ObjectId| -> Result<bool> {
        if out.len() >= limit {
            return Ok(false);
        }
        let row = row(repo, id, &roots)?;
        if needle
            .as_ref()
            .is_none_or(|n| row.4.to_str_lossy().to_lowercase().contains(n.as_str()))
        {
            out.push(row);
        }
        Ok(out.len() < limit)
    };
    if !topo {
        DateWalk::new(repo, &roots, &absent).run(&tips, &ends, &mut take)?;
        return Ok(out);
    }
    for id in git_topo_order(repo, &tips, &ends, &roots, &absent)? {
        if !take(id)? {
            break;
        }
    }
    Ok(out)
}

/// git's `--topo-order` without a commit-graph: the date-ordered list `limit_list` builds, then
/// `sort_in_topological_order` in graph order (commit.c): a commit no listed child names starts
/// the work stack in list order, the stack pops last in first, and a parent goes on it once
/// every listed child has been emitted. Reads commit objects only, never the commit-graph file.
fn git_topo_order(
    repo: &gix::Repository,
    tips: &[ObjectId],
    ends: &[ObjectId],
    roots: &HashSet<ObjectId>,
    absent: &HashSet<ObjectId>,
) -> Result<Vec<ObjectId>> {
    let mut list = Vec::new();
    let graph = crate::graph::verified(repo);
    let mut walk = DateWalk::new(repo, roots, absent);
    walk.graph = graph.as_ref();
    walk.run(tips, ends, &mut |id| {
        list.push(id);
        Ok(true)
    })?;
    // Each commit was read once, when the walk met it.
    let parents: HashMap<ObjectId, Vec<ObjectId>> = list
        .iter()
        .map(|id| (*id, walk.nodes[id].read_parents.clone()))
        .collect();
    // 1 marks a listed commit; each listed child adds one; 0 once emitted.
    let mut indegree: HashMap<ObjectId, u32> = list.iter().map(|id| (*id, 1)).collect();
    for id in &list {
        for parent in &parents[id] {
            if let Some(d) = indegree.get_mut(parent)
                && *d > 0
            {
                *d += 1;
            }
        }
    }
    let mut stack: Vec<ObjectId> = list
        .iter()
        .filter(|id| indegree[*id] == 1)
        .copied()
        .collect();
    stack.reverse();
    let mut out = Vec::with_capacity(list.len());
    while let Some(id) = stack.pop() {
        for parent in &parents[&id] {
            if let Some(d) = indegree.get_mut(parent) {
                if *d == 0 {
                    continue;
                }
                *d -= 1;
                if *d == 1 {
                    stack.push(*parent);
                }
            }
        }
        indegree.insert(id, 0);
        out.push(id);
    }
    Ok(out)
}

/// git's `SLOP`: the hidden commits a limited walk takes past the point it looks done, for
/// commits whose time is older than a parent's.
const SLOP: u32 = 5;

/// One commit the date-order walk met.
#[derive(Default)]
struct Node {
    hidden: bool,
    queued: bool,
    /// Set once the commit is popped and its parents met.
    parents: Option<Vec<ObjectId>>,
    /// The parents the walk follows, read with the commit time when the commit is first met.
    read_parents: Vec<ObjectId>,
}

/// git's default log order (`rev-list` without `--topo-order`): the newest commit time first,
/// equal times in the order the walk met them. With hidden commits it is git's limited walk
/// (`limit_list` in revision.c): a commit reached from a hidden one is hidden, and after each
/// hidden commit `still_interesting` decides whether the walk goes on.
struct DateWalk<'r> {
    repo: &'r gix::Repository,
    /// A commit-graph checked against the objects, read in place of commit objects where it has them.
    graph: Option<&'r gix::commitgraph::Graph>,
    roots: &'r HashSet<ObjectId>,
    absent: &'r HashSet<ObjectId>,
    queue: BinaryHeap<(i64, Reverse<u64>, ObjectId)>,
    nodes: HashMap<ObjectId, Node>,
    met: u64,
    /// Queued commits not hidden.
    shown_queued: usize,
}

impl<'r> DateWalk<'r> {
    fn new(
        repo: &'r gix::Repository,
        roots: &'r HashSet<ObjectId>,
        absent: &'r HashSet<ObjectId>,
    ) -> Self {
        DateWalk {
            repo,
            graph: None,
            roots,
            absent,
            queue: BinaryHeap::new(),
            nodes: HashMap::new(),
            met: 0,
            shown_queued: 0,
        }
    }

    /// Queue a commit the first time it is met; a hidden meeting hides it either way.
    fn meet(&mut self, id: ObjectId, hidden: bool) -> Result<()> {
        if self.nodes.contains_key(&id) {
            if hidden {
                self.hide(id);
            }
            return Ok(());
        }
        let (time, all_parents) = match self.graph.and_then(|g| g.lookup(id).map(|pos| (g, pos))) {
            // A checked graph holds the same time and parents as the object.
            Some((g, pos)) => {
                let entry = g.commit_at(pos);
                let parents = entry
                    .iter_parents()
                    .map(|p| p.map(|p| g.id_at(p).to_owned()))
                    .collect::<std::result::Result<Vec<_>, _>>()
                    .map_err(|e| Error::failed(format!("commit-graph: {e}")))?;
                (entry.committer_timestamp() as i64, parents)
            }
            None => {
                let commit = self.repo.find_commit(id).or_fail()?;
                let decoded = commit.decode().or_fail()?;
                // git's walk reads a commit time past its range as the newest.
                let time = decoded.committer().or_fail()?.time();
                (
                    time.map_or(i64::MAX, |t| t.seconds),
                    decoded.parents().collect(),
                )
            }
        };
        let read_parents: Vec<ObjectId> = if self.roots.contains(&id) {
            Vec::new()
        } else {
            all_parents
                .into_iter()
                .filter(|p| !self.absent.contains(p))
                .collect()
        };
        self.nodes.insert(
            id,
            Node {
                hidden,
                queued: true,
                parents: None,
                read_parents,
            },
        );
        self.shown_queued += usize::from(!hidden);
        self.queue.push((time, Reverse(self.met), id));
        self.met += 1;
        Ok(())
    }

    /// Hide a commit and every ancestor the walk already met through it.
    fn hide(&mut self, id: ObjectId) {
        let mut todo = vec![id];
        while let Some(id) = todo.pop() {
            let Some(node) = self.nodes.get_mut(&id) else {
                continue;
            };
            if node.hidden {
                continue;
            }
            node.hidden = true;
            if node.queued {
                self.shown_queued -= 1;
            }
            todo.extend(node.parents.iter().flatten().copied());
        }
    }

    /// Pop the next commit and meet its parents; a commit at a shallow cut has none.
    fn pop(&mut self) -> Result<Option<(ObjectId, bool, i64)>> {
        let Some((time, _, id)) = self.queue.pop() else {
            return Ok(None);
        };
        let node = self.nodes.get_mut(&id).expect("a queued commit has a node");
        node.queued = false;
        let hidden = node.hidden;
        self.shown_queued -= usize::from(!hidden);
        let parents = node.read_parents.clone();
        self.nodes.get_mut(&id).expect("popped").parents = Some(parents.clone());
        for parent in parents {
            self.meet(parent, hidden)?;
        }
        Ok(Some((id, hidden, time)))
    }

    /// Hand `take` each shown commit in order until it returns false.
    fn run(
        &mut self,
        tips: &[ObjectId],
        hidden: &[ObjectId],
        take: &mut impl FnMut(ObjectId) -> Result<bool>,
    ) -> Result<()> {
        for tip in tips {
            self.meet(*tip, false)?;
        }
        for end in hidden {
            self.meet(*end, true)?;
        }
        if hidden.is_empty() {
            while let Some((id, _, _)) = self.pop()? {
                if !take(id)? {
                    break;
                }
            }
            return Ok(());
        }
        // A shown commit already popped is hidden later when a hidden commit reaches it, so the
        // walk goes on while a queued commit is as new as the last shown one or any is shown.
        let mut shown = Vec::new();
        let mut date = i64::MAX;
        let mut slop = SLOP;
        while let Some((id, is_hidden, time)) = self.pop()? {
            if !is_hidden {
                date = time;
                shown.push(id);
                continue;
            }
            slop = match self.queue.peek() {
                None => 0,
                Some(&(newest, _, _)) if date <= newest || self.shown_queued > 0 => SLOP,
                Some(_) => slop - 1,
            };
            if slop == 0 {
                break;
            }
        }
        for id in shown {
            if !self.nodes[&id].hidden && !take(id)? {
                break;
            }
        }
        Ok(())
    }
}

/// One commit's row.
pub fn commit_info(repo: &gix::Repository, rev: &BStr) -> Result<LogRow> {
    row(
        repo,
        resolve_commit(repo, rev)?,
        &crate::shallow::cut(repo)?.0,
    )
}

/// Every non-tree entry of the tree `rev` names, by path in git's order: (path, mode, id).
fn tree_records(
    repo: &gix::Repository,
    rev: &BStr,
) -> Result<Vec<gix::traverse::tree::recorder::Entry>> {
    let tree = repo
        .find_tree(crate::checkout::tree_of(repo, rev)?)
        .or_fail()?;
    let mut recorder = gix::traverse::tree::Recorder::default();
    tree.traverse().breadthfirst(&mut recorder).or_fail()?;
    let mut records: Vec<_> = recorder
        .records
        .into_iter()
        .filter(|e| !e.mode.is_tree())
        .collect();
    records.sort_by(|a, b| a.filepath.cmp(&b.filepath));
    Ok(records)
}

/// `git ls-tree -r <rev>`: (path, mode, id) of every non-tree entry.
pub fn tree_entries(repo: &gix::Repository, rev: &BStr) -> Result<Vec<(BString, u32, String)>> {
    Ok(tree_records(repo, rev)?
        .into_iter()
        .map(|e| (e.filepath, u32::from(e.mode.value()), e.oid.to_string()))
        .collect())
}

/// `git ls-tree <rev> -- <path>`: the entry's mode and id, None when the tree has none there.
pub fn tree_entry(
    repo: &gix::Repository,
    rev: &BStr,
    path: &BStr,
) -> Result<Option<(u32, String)>> {
    let tree = repo
        .find_tree(crate::checkout::tree_of(repo, rev)?)
        .or_fail()?;
    let entry = tree
        .lookup_entry_by_path(crate::checkout::os_path(path))
        .or_fail()?;
    Ok(entry.map(|e| (u32::from(e.mode().value()), e.oid().to_string())))
}

/// One row of `git ls-tree -r -l`: path, kind, size and symlink target.
pub type TreeFileRow = (BString, &'static str, u64, Option<BString>);

/// `git ls-tree -r -l <rev>`.
pub fn tree_files(repo: &gix::Repository, rev: &BStr) -> Result<Vec<TreeFileRow>> {
    let records = tree_records(repo, rev)?;
    let mut out = Vec::with_capacity(records.len());
    for entry in records {
        let path = entry.filepath;
        if entry.mode.is_commit() {
            out.push((path, "submodule", 0, None));
        } else if entry.mode.is_link() {
            let blob = repo.find_blob(entry.oid).or_fail()?;
            out.push((
                path,
                "symlink",
                blob.data.len() as u64,
                Some(blob.data.as_bstr().to_owned()),
            ));
        } else {
            out.push((
                path,
                "file",
                repo.find_header(entry.oid).or_fail()?.size(),
                None,
            ));
        }
    }
    Ok(out)
}

/// The index's paths.
pub fn tracked_files(repo: &gix::Repository) -> Result<Vec<BString>> {
    let index = repo.index_or_empty().or_fail()?;
    Ok(index
        .entries()
        .iter()
        .map(|e| e.path(&index).to_owned())
        .collect())
}

/// `git ls-files --stage`: (path, mode, id, stage) of every index entry, in index order.
pub fn index_entries(repo: &gix::Repository) -> Result<Vec<(BString, u32, String, u32)>> {
    let index = repo.index_or_empty().or_fail()?;
    Ok(index
        .entries()
        .iter()
        .map(|e| {
            (
                e.path(&index).to_owned(),
                e.mode.bits(),
                e.id.to_string(),
                e.stage_raw(),
            )
        })
        .collect())
}

/// The values of `key` in the repository's own config files (`config`, `config.worktree`),
/// in order: what `git config --get-all` reads there, includes left out.
pub fn config_values(repo: &gix::Repository, key: &BStr) -> Result<Vec<BString>> {
    use gix::config::Source;
    let key = gix::config::KeyRef::parse_unvalidated(key)
        .ok_or_else(|| Error::no_answer(format!("{key}: not a config key")))?;
    let snapshot = repo.config_snapshot();
    let values = snapshot
        .plumbing()
        .sections_by_name(key.section_name)
        .into_iter()
        .flatten()
        .filter(|s| matches!(s.meta().source, Source::Local | Source::Worktree))
        .filter(|s| s.header().subsection_name() == key.subsection_name)
        .flat_map(|s| s.values(key.value_name))
        .collect();
    Ok(values)
}

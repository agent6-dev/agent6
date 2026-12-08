//! The repository's commit-graph, used for history walks only once checked against the objects.
//!
//! The graph caches each commit's parents, generation and commit time; a command that can write
//! `.git` can write it too. The walk gets a private copy of the graph's bytes (an anonymous map,
//! so a later write to the file changes nothing the walk reads), and only after every entry
//! matched its commit object: same parents, same commit time, a generation above each parent's.
//! A copy that passed is remembered by the hash of its bytes for the life of the process, and
//! the caller can hand in hashes checked by earlier processes (`remember`) and read back the ones
//! this process checked (`checked`), so a graph is checked once per content, not once per process.

use std::collections::HashSet;
use std::io::Read;
use std::path::{Path, PathBuf};
use std::sync::Mutex;

use gix::ObjectId;

/// The most bytes the graph files may hold together, about four million commits at 60 bytes
/// each; past it the walk reads every commit from the objects.
const GRAPH_LIMIT: u64 = 256 << 20;

static VERIFIED: Mutex<Option<HashSet<ObjectId>>> = Mutex::new(None);

/// Treat these graph contents as checked: hashes an earlier process checked and the caller kept.
pub fn remember(keys: impl IntoIterator<Item = ObjectId>) {
    if let Ok(mut set) = VERIFIED.lock() {
        set.get_or_insert_with(HashSet::new).extend(keys);
    }
}

/// The graph contents checked so far, for the caller to keep.
pub fn checked() -> Vec<ObjectId> {
    VERIFIED
        .lock()
        .ok()
        .and_then(|s| s.as_ref().map(|s| s.iter().copied().collect()))
        .unwrap_or_default()
}

fn graph_files(info: &Path) -> Option<Vec<PathBuf>> {
    let single = info.join("commit-graph");
    if single.is_file() {
        return Some(vec![single]);
    }
    let dir = info.join("commit-graphs");
    let chain =
        String::from_utf8(crate::open::read_file(&dir.join("commit-graph-chain")).ok()?).ok()?;
    let files: Vec<PathBuf> = chain
        .lines()
        .map(str::trim)
        .filter(|l| !l.is_empty())
        .map(|hash| dir.join(format!("graph-{hash}.graph")))
        .collect();
    (!files.is_empty()).then_some(files)
}

/// A private copy of the graph, checked against the objects; None when there is no graph or an
/// entry disagrees with its commit (the walk then reads every commit from the objects).
pub fn verified(repo: &gix::Repository) -> Option<gix::commitgraph::Graph> {
    let info = repo.objects.store_ref().path().join("info");
    let paths = graph_files(&info)?;
    let mut hasher = gix::hash::hasher(repo.object_hash());
    let mut files = Vec::with_capacity(paths.len());
    let mut total = 0;
    for path in paths {
        let mut file = std::fs::File::open(&path).ok()?;
        let len = file.metadata().ok()?.len();
        total += len;
        if len == 0 || total > GRAPH_LIMIT {
            return None;
        }
        let mut anon = memmap2::MmapMut::map_anon(usize::try_from(len).ok()?).ok()?;
        file.read_exact(&mut anon).ok()?;
        hasher.update(&anon);
        let map = anon.make_read_only().ok()?;
        files.push(gix::commitgraph::File::new(map, path).ok()?);
    }
    let key = hasher.try_finalize().ok()?;
    let graph = gix::commitgraph::Graph::new(files).ok()?;
    let known = VERIFIED
        .lock()
        .ok()?
        .as_ref()
        .is_some_and(|set| set.contains(&key));
    if !known {
        if !matches_objects(repo, &graph) {
            return None;
        }
        VERIFIED
            .lock()
            .ok()?
            .get_or_insert_with(HashSet::new)
            .insert(key);
    }
    Some(graph)
}

fn matches_objects(repo: &gix::Repository, graph: &gix::commitgraph::Graph) -> bool {
    for entry in graph.iter_commits() {
        let Ok(commit) = repo.find_commit(entry.id()) else {
            return false;
        };
        let Ok(decoded) = commit.decode() else {
            return false;
        };
        let Ok(committer) = decoded.committer() else {
            return false;
        };
        let Ok(time) = committer.time() else {
            return false;
        };
        if entry.committer_timestamp() as i64 != time.seconds {
            return false;
        }
        let mut stored = decoded.parents();
        for parent in entry.iter_parents() {
            let Ok(position) = parent else { return false };
            if Some(graph.id_at(position).to_owned()) != stored.next() {
                return false;
            }
            if graph.commit_at(position).generation() >= entry.generation() {
                return false;
            }
        }
        if stored.next().is_some() {
            return false;
        }
    }
    true
}

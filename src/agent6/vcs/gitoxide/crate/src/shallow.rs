//! A shallow clone's cut: the commits whose parents the clone does not hold.
//!
//! `.git/shallow` lists the commits a shallow fetch cut; a command can write that file. A
//! listed commit is a root for walks and diffs only where its parents are really absent, so a
//! file that names a commit whose parents the store holds hides nothing.

use std::collections::HashSet;

use gix::ObjectId;

use crate::error::{OrFail, Result};

/// The listed commits whose parents are absent, and those absent parent ids.
pub fn cut(repo: &gix::Repository) -> Result<(HashSet<ObjectId>, HashSet<ObjectId>)> {
    let mut roots = HashSet::new();
    let mut absent = HashSet::new();
    let Some(listed) = repo.shallow_commits().or_fail()? else {
        return Ok((roots, absent));
    };
    for id in listed.iter() {
        let Ok(commit) = repo.find_commit(*id) else {
            continue;
        };
        let missing: Vec<ObjectId> = commit
            .parent_ids()
            .map(|p| p.detach())
            .filter(|p| !repo.has_object(p))
            .collect();
        if !missing.is_empty() {
            roots.insert(*id);
            absent.extend(missing);
        }
    }
    Ok((roots, absent))
}

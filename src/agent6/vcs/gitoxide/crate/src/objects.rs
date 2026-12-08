//! Objects between repositories: the walk a local fetch copies, git's `fsckObjects` name check
//! on every tree it brings, one pack written for the copy, and `rev-list --verify-objects`.
//!
//! Every object is read in full through gix, so each one is hashed against its id.
//!
//! Gap: gitoxide has no fetch from a path that starts no git program; this module goes when it has one (GAPS.md).

use std::collections::HashSet;
use std::path::PathBuf;
use std::sync::atomic::AtomicBool;

use gix::ObjectId;
use gix::bstr::BStr;
use gix::objs::Kind;

use crate::error::{Error, OrFail, Result};

/// Refuse a tree entry name `fetch.fsckObjects` refuses: empty, `.`, `..`, one holding `/`, or
/// `.git` in any spelling HFS+ or NTFS folds to it (and a `.gitmodules` link).
pub fn check_entry_name(tree: ObjectId, name: &BStr, link: bool) -> Result<()> {
    use gix::validate::path::component;
    let options = component::Options {
        protect_windows: false,
        protect_hfs: true,
        protect_ntfs: true,
    };
    let mode = link.then_some(component::Mode::Symlink);
    component(name, mode, options).map(|_| ()).map_err(|e| {
        Error::refused(format!(
            "tree {tree} holds the entry '{name}', which git's fsckObjects refuses: {e}"
        ))
    })
}

fn missing(id: ObjectId) -> Error {
    Error::failed(format!("missing object {id}"))
}

/// The objects reachable from `tips` in `src` that `here` lacks: commits are walked through their
/// parents and stop at any commit `here` holds; trees, blobs and tag targets are taken where
/// `here` lacks them. Commits, trees and tags are read in full (hashed); each tree's names pass
/// [`check_entry_name`]. Returns each object with its kind.
pub fn missing_from(
    src: &gix::Repository,
    here: &gix::Repository,
    tips: &[ObjectId],
) -> Result<Vec<(ObjectId, Kind)>> {
    let mut out = Vec::new();
    let mut seen = HashSet::new();
    let mut todo: Vec<ObjectId> = tips
        .iter()
        .copied()
        .filter(|t| !here.has_object(t))
        .collect();
    while let Some(id) = todo.pop() {
        if !seen.insert(id) {
            continue;
        }
        let object = src
            .try_find_object(id)
            .or_fail()?
            .ok_or_else(|| missing(id))?;
        out.push((id, object.kind));
        let wanted = |id: &ObjectId| !here.has_object(id);
        match object.kind {
            Kind::Commit => {
                let commit = object.into_commit();
                let decoded = commit.decode().or_fail()?;
                todo.extend(
                    std::iter::once(decoded.tree())
                        .chain(decoded.parents())
                        .filter(wanted),
                );
            }
            Kind::Tree => {
                let tree = object.into_tree();
                for entry in tree.decode().or_fail()?.entries.iter() {
                    check_entry_name(id, entry.filename, entry.mode.is_link())?;
                    if entry.mode.is_commit()
                        || seen.contains(entry.oid)
                        || !wanted(&entry.oid.to_owned())
                    {
                        continue;
                    }
                    if entry.mode.is_tree() {
                        todo.push(entry.oid.to_owned());
                    } else {
                        // A blob is hashed when the pack is written; here it only has to exist.
                        let blob = entry.oid.to_owned();
                        if !src.has_object(blob) {
                            return Err(missing(blob));
                        }
                        seen.insert(blob);
                        out.push((blob, Kind::Blob));
                    }
                }
            }
            Kind::Tag => {
                let target = object.into_tag().target_id().or_fail()?.detach();
                todo.extend(Some(target).filter(wanted));
            }
            Kind::Blob => {}
        }
    }
    Ok(out)
}

/// Write `objects`, read in full from `src` (hashed), into `here` as one pack and its index;
/// returns the pack's `.keep` file, which the caller removes once refs point into the pack.
pub fn write_pack(
    src: &gix::Repository,
    here: &gix::Repository,
    objects: &[(ObjectId, Kind)],
) -> Result<Option<PathBuf>> {
    use gix_pack::data::output::{Count, Entry, bytes::FromEntriesIter};
    if objects.is_empty() {
        return Ok(None);
    }
    let mut entries = Vec::with_capacity(objects.len());
    for (id, _) in objects {
        let object = src.find_object(*id).or_fail()?;
        let data = gix::objs::Data::new(&object.data, object.kind, here.object_hash());
        entries.push(
            Entry::from_data(
                &Count::from_data(*id, None),
                &data,
                gix::zlib::Compression::DEFAULT,
            )
            .or_fail()?,
        );
    }
    let hash = here.object_hash();
    let count =
        u32::try_from(entries.len()).map_err(|_| Error::failed("too many objects for one pack"))?;
    let mut pack = Vec::new();
    for written in FromEntriesIter::new(
        std::iter::once(Ok(entries)),
        &mut pack,
        count,
        gix_pack::data::Version::V2,
        hash,
    ) {
        written.or_fail()?;
    }
    let directory = here.objects.store_ref().path().join("pack");
    let outcome = gix_pack::Bundle::write_to_directory(
        &mut pack.as_slice(),
        Some(&directory),
        &mut gix::progress::Discard,
        &AtomicBool::new(false),
        None::<gix::objs::find::Never>,
        hash,
        Default::default(),
    )
    .or_fail()?;
    Ok(outcome.keep_path)
}

/// Whether `old` is `new` or an ancestor of it; `parents` gives a commit's parents (none where
/// the commit is absent, as at a shallow cut).
pub fn is_ancestor(
    old: ObjectId,
    new: ObjectId,
    mut parents: impl FnMut(ObjectId) -> Result<Vec<ObjectId>>,
) -> Result<bool> {
    let mut seen = HashSet::new();
    let mut todo = vec![new];
    while let Some(id) = todo.pop() {
        if id == old {
            return Ok(true);
        }
        if seen.insert(id) {
            todo.extend(parents(id)?);
        }
    }
    Ok(false)
}

/// A commit's parents in `repo`; none when the commit is absent.
pub fn parents_in(repo: &gix::Repository, id: ObjectId) -> Result<Vec<ObjectId>> {
    match repo.try_find_object(id).or_fail()? {
        Some(object) if object.kind == Kind::Commit => Ok(object
            .into_commit()
            .parent_ids()
            .map(|p| p.detach())
            .collect()),
        _ => Ok(Vec::new()),
    }
}

/// `git rev-list --objects --verify-objects <tips>`: every object reachable from the tips (each
/// commit's whole history, trees, blobs, tag targets) exists and hashes to its id. The error
/// names the first object that is missing or corrupt.
pub fn verify_reachable(repo: &gix::Repository, tips: &[ObjectId]) -> Result<()> {
    let (_, absent) = crate::shallow::cut(repo)?;
    let mut seen = HashSet::new();
    let mut todo = tips.to_vec();
    while let Some(id) = todo.pop() {
        if absent.contains(&id) || !seen.insert(id) {
            continue;
        }
        let object = match repo.try_find_object(id) {
            Ok(Some(object)) => object,
            Ok(None) => return Err(missing(id)),
            Err(e) => {
                return Err(Error::failed(format!(
                    "object {id} is corrupt: {}",
                    crate::error::from_any(e).message
                )));
            }
        };
        match object.kind {
            Kind::Commit => {
                let commit = object.into_commit();
                let decoded = commit.decode().or_fail()?;
                todo.push(decoded.tree());
                todo.extend(decoded.parents());
            }
            Kind::Tree => {
                let tree = object.into_tree();
                let entries = tree
                    .decode()
                    .or_fail()?
                    .entries
                    .iter()
                    .filter(|e| !e.mode.is_commit())
                    .map(|e| e.oid.to_owned())
                    .collect::<Vec<_>>();
                todo.extend(entries);
            }
            Kind::Tag => todo.push(object.into_tag().target_id().or_fail()?.detach()),
            Kind::Blob => {}
        }
    }
    Ok(())
}

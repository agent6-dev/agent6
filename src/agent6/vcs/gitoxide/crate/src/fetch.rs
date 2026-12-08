//! Fetching from a repository on this machine, and the repository's remotes.
//!
//! agent6's `_fetch_local` runs git's transport in a scratch repository with
//! `fetch.fsckObjects`, then applies its own ref rules: a branch checked out in a worktree is
//! left alone, and unless every refspec forces, an update must fast-forward and names the value
//! it was checked against. Here the source is opened in this process as every repository is;
//! everything is checked before the pack and the refs are written.
//!
//! Gap: gitoxide has no fetch from a path that starts no git program; this module goes when it has one (GAPS.md).

use std::collections::BTreeMap;
use std::path::Path;

use gix::ObjectId;
use gix::bstr::{BStr, BString, ByteSlice};
use gix::refs::transaction::{Change, LogChange, PreviousValue, RefEdit, RefLog};
use gix::refs::{FullName, Target};
use gix::refspec::match_group::{Item, SourceRef};
use gix::refspec::parse::Operation;

use crate::error::{Error, OrFail, Result};
use crate::objects::{self, parents_in};
use crate::open::{self, OpenOptions};
use crate::worktree;

/// The refs `specs` write, each with the source object it takes, and every source object a
/// spec names (a spec without a destination brings objects alone).
fn map_refs(
    src: &gix::Repository,
    specs: &[BString],
) -> Result<(BTreeMap<FullName, ObjectId>, Vec<ObjectId>)> {
    let parsed = specs
        .iter()
        .map(|s| {
            gix::refspec::parse(s.as_bstr(), Operation::Fetch)
                .map_err(|e| Error::failed(format!("invalid refspec '{s}': {e}")))
        })
        .collect::<Result<Vec<_>>>()?;
    let mut names: Vec<(BString, ObjectId)> = Vec::new();
    if let Ok(id) = src.head_id() {
        names.push(("HEAD".into(), id.detach()));
    }
    for reference in src.references().or_fail()?.all().or_fail()? {
        let mut reference = reference.map_err(crate::error::from_any)?;
        if let Ok(id) = reference.follow_to_object() {
            names.push((reference.name().as_bstr().to_owned(), id.detach()));
        }
    }
    let items = names.iter().map(|(name, id)| Item {
        full_ref_name: name.as_bstr(),
        target: Some(id.as_ref()),
        object: None,
    });
    let outcome =
        gix::refspec::MatchGroup::from_fetch_specs(parsed.iter().copied()).match_lhs(items);
    let (outcome, _) = outcome
        .validated()
        .map_err(|e| Error::failed(format!("the refspecs conflict: {e}")))?;
    for (index, spec) in parsed.iter().enumerate() {
        let glob = spec.source().is_some_and(|s| s.contains(&b'*'));
        if !glob && !outcome.mappings.iter().any(|m| m.spec_index == index) {
            return Err(Error::failed(format!(
                "couldn't find remote ref {}",
                spec.source().unwrap_or_default()
            )));
        }
    }
    let mut refs = BTreeMap::new();
    let mut tips = Vec::new();
    for mapping in &outcome.mappings {
        let id = match (&mapping.lhs, mapping.item_index) {
            (SourceRef::ObjectId(id), _) => *id,
            (_, Some(index)) => names[index].1,
            (_, None) => continue,
        };
        tips.push(id);
        if let Some(dest) = &mapping.rhs {
            let name = FullName::try_from(dest.as_ref())
                .map_err(|e| Error::failed(format!("invalid destination '{dest}': {e}")))?;
            refs.insert(name, id);
        }
    }
    Ok((refs, tips))
}

/// The id a ref holds here, symbolic refs followed; None when it does not resolve.
fn current(repo: &gix::Repository, name: &FullName) -> Result<Option<ObjectId>> {
    Ok(repo
        .try_find_reference(name.as_ref())
        .or_fail()?
        .and_then(|mut r| r.follow_to_object().ok())
        .map(|id| id.detach()))
}

/// The refs of the repository at `source` whose names start with `prefix`: (full name, id),
/// symbolic refs followed.
pub fn source_refs(
    options: &OpenOptions,
    source: &Path,
    prefix: &BStr,
) -> Result<Vec<(BString, String)>> {
    let src = open::open_here(source, options)?;
    Ok(crate::read::refs(&src, Some(prefix))?
        .into_iter()
        .filter(|(_, id, _, _)| !id.is_empty())
        .map(|(name, id, _, _)| (name, id))
        .collect())
}

/// agent6's `_fetch_local`: objects reachable from the source refs `specs` name are copied as
/// one pack, then the refs move in one transaction. Refused, with nothing written, when a
/// branch to move is checked out in a worktree (unless `update_head_ok`) or, unless every spec
/// forces with `+`, an update is not a fast-forward. Returns every destination ref, in name
/// order, and the id it was fetched at.
pub fn fetch_local(
    repo: &gix::Repository,
    options: &OpenOptions,
    source: &Path,
    specs: &[BString],
    update_head_ok: bool,
) -> Result<Vec<(BString, String)>> {
    let src = open::open_here(source, options)?;
    let (refs, tips) = map_refs(&src, specs)?;
    let wanted = objects::missing_from(&src, repo, &tips)?;
    let forced = specs.iter().all(|s| s.starts_with(b"+"));
    let mut edits = Vec::new();
    for (name, new) in &refs {
        let old = current(repo, name)?;
        if old == Some(*new) {
            continue;
        }
        if let Some(branch) = name.as_bstr().strip_prefix(b"refs/heads/") {
            let holder = if update_head_ok {
                None
            } else {
                worktree::holding(repo, name)?
            };
            if let Some(at) = holder {
                return Err(Error::failed(format!(
                    "refusing to fetch into branch '{}', checked out at {}",
                    branch.as_bstr(),
                    at.display()
                )));
            }
        }
        if let (Some(old), false) = (old, forced) {
            let parents = |id| {
                if repo.has_object(id) {
                    parents_in(repo, id)
                } else {
                    parents_in(&src, id)
                }
            };
            if !objects::is_ancestor(old, *new, parents)? {
                return Err(Error::failed(format!(
                    "{name} is at {}, which {} from {} does not contain; refusing to move it",
                    old.to_hex_with_len(12),
                    new.to_hex_with_len(12),
                    source.display()
                )));
            }
        }
        let expected = match (forced, old) {
            (true, _) => PreviousValue::Any,
            (false, Some(old)) => PreviousValue::MustExistAndMatch(Target::Object(old)),
            (false, None) => PreviousValue::MustNotExist,
        };
        edits.push(RefEdit {
            change: Change::Update {
                log: LogChange {
                    mode: RefLog::AndReference,
                    force_create_reflog: false,
                    message: format!("agent6: fetch {}", source.display()).into(),
                },
                expected,
                new: Target::Object(*new),
            },
            name: name.clone(),
            deref: true,
        });
    }
    let keep = objects::write_pack(&src, repo, &wanted)?;
    if !edits.is_empty() {
        repo.edit_references(edits).or_fail()?;
    }
    if let Some(keep) = keep {
        std::fs::remove_file(keep).or_fail()?;
    }
    Ok(refs
        .into_iter()
        .map(|(name, id)| (name.as_bstr().to_owned(), id.to_string()))
        .collect())
}

/// `git config --local -z --get-regexp '^remote\..*\.url$'`, first url per remote: (name, url)
/// in config order. gix opens at reduced trust with includes off, so only the repository's own
/// config file is read; a remote named in an included file is not listed.
pub fn list_remotes(repo: &gix::Repository) -> Result<Vec<(BString, BString)>> {
    let snapshot = repo.config_snapshot();
    let mut out: Vec<(BString, BString)> = Vec::new();
    for section in snapshot.plumbing().sections() {
        let header = section.header();
        if section.meta().source != gix::config::Source::Local
            || !header.name().eq_ignore_ascii_case(b"remote")
        {
            continue;
        }
        let Some(name) = header.subsection_name().map(|n| n.to_owned()) else {
            continue;
        };
        if out.iter().any(|(n, _)| *n == name) {
            continue;
        }
        if let Some(url) = section.values("url").into_iter().find(|u| !u.is_empty()) {
            out.push((name, url));
        }
    }
    Ok(out)
}

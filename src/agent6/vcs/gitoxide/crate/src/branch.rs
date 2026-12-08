//! Branch deletion as `git branch -d` and `-D` do it, and git's branch-name check.

use gix::ObjectId;
use gix::bstr::{BStr, BString, ByteSlice};
use gix::refs::FullName;
use gix::refs::transaction::{Change, PreviousValue, RefEdit, RefLog};

use crate::error::{OrFail, Result};
use crate::objects::{is_ancestor, parents_in};
use crate::worktree;

/// `git check-ref-format --branch <name>` outside a repository: git's ref-name rules for
/// `refs/heads/<name>`, and neither a leading `-` nor `HEAD`.
pub fn valid_branch_name(name: &BStr) -> bool {
    let full: BString = [b"refs/heads/".as_slice(), name].concat().into();
    !name.starts_with(b"-") && gix::validate::reference::branch_name(full.as_bstr()).is_ok()
}

/// `git check-ref-format <name>`: a full ref name under `refs/` by git's ref-name rules.
pub fn valid_ref_name(name: &BStr) -> bool {
    name.starts_with(b"refs/") && gix::refs::FullName::try_from(name).is_ok()
}

/// The values of `<section> "<subsection>".<key>` in the repository's own config file, in order.
///
/// gix's own remote and branch lookups skip a repository file opened at reduced trust; these
/// values are read as data (ref names and URLs), never run.
pub fn local_values(
    repo: &gix::Repository,
    section: &str,
    subsection: &BStr,
    key: &str,
) -> Vec<BString> {
    let snapshot = repo.config_snapshot();
    snapshot
        .plumbing()
        .sections()
        .filter(|s| s.meta().source == gix::config::Source::Local)
        .filter(|s| {
            s.header().name().eq_ignore_ascii_case(section.as_bytes())
                && s.header().subsection_name() == Some(subsection)
        })
        .flat_map(|s| s.values(key))
        .collect()
}

/// git's upstream of a branch: `branch.<name>.merge` itself for remote `.`, else mapped through
/// the remote's first fetch refspec that matches it.
fn upstream(repo: &gix::Repository, short: &BStr) -> Option<FullName> {
    let remote = local_values(repo, "branch", short, "remote").pop()?;
    let merge = local_values(repo, "branch", short, "merge")
        .into_iter()
        .next()?;
    if remote == "." {
        return FullName::try_from(merge).ok();
    }
    let item = gix::refspec::match_group::Item {
        full_ref_name: merge.as_bstr(),
        target: None,
        object: None,
    };
    for spec in local_values(repo, "remote", remote.as_bstr(), "fetch") {
        let Ok(spec) = gix::refspec::parse(spec.as_bstr(), gix::refspec::parse::Operation::Fetch)
        else {
            continue;
        };
        let outcome =
            gix::refspec::MatchGroup::from_fetch_specs([spec]).match_lhs(std::iter::once(item));
        if let Some(dest) = outcome.mappings.into_iter().find_map(|m| m.rhs) {
            return FullName::try_from(dest.as_ref()).ok();
        }
    }
    None
}

/// The commit `branch -d` measures a branch against: its upstream's when that resolves, else HEAD's.
fn merge_target(repo: &gix::Repository, branch: &FullName) -> Result<Option<ObjectId>> {
    if let Some(name) = upstream(repo, branch.shorten()) {
        if let Some(mut reference) = repo.try_find_reference(name.as_ref()).or_fail()? {
            if let Ok(id) = reference.follow_to_object() {
                return Ok(Some(id.detach()));
            }
        }
    }
    crate::checkout::head_commit(repo)
}

/// `git branch -d <name>` (`force` false) or `git branch -D <name>`: false where git refuses
/// (no such branch, checked out in a worktree, or for `-d` not merged into its upstream or
/// HEAD). The branch, its reflog and its `branch.<name>` config sections go.
pub fn delete(repo: &gix::Repository, name: &BStr, force: bool) -> Result<bool> {
    let full: BString = [b"refs/heads/".as_slice(), name].concat().into();
    let Ok(full) = FullName::try_from(full) else {
        return Ok(false);
    };
    let Some(mut reference) = repo.try_find_reference(full.as_ref()).or_fail()? else {
        return Ok(false);
    };
    if worktree::holding(repo, &full)?.is_some() {
        return Ok(false);
    }
    let stored = reference.inner().target.clone();
    if !force {
        let Ok(tip) = reference.follow_to_object() else {
            return Ok(false);
        };
        let merged = match merge_target(repo, &full)? {
            Some(target) => is_ancestor(tip.detach(), target, |id| parents_in(repo, id))?,
            None => false,
        };
        if !merged {
            return Ok(false);
        }
    }
    repo.edit_reference(RefEdit {
        change: Change::Delete {
            expected: PreviousValue::MustExistAndMatch(stored),
            log: RefLog::AndReference,
        },
        name: full,
        deref: false,
    })
    .or_fail()?;
    keep_ref_dirs(repo)?;
    remove_config_sections(repo, "branch", name)?;
    Ok(true)
}

/// gix removes the directories a ref transaction empties, up to `refs/`; git keeps
/// `refs/heads` and `refs/tags`.
pub fn keep_ref_dirs(repo: &gix::Repository) -> Result<()> {
    for dir in ["heads", "tags"] {
        std::fs::create_dir_all(repo.common_dir().join("refs").join(dir)).or_fail()?;
    }
    Ok(())
}

/// Remove every `[section "subsection"]` from the repository's own config file, as
/// `git config --remove-section` does; the rest of the file stays byte for byte.
pub fn remove_config_sections(
    repo: &gix::Repository,
    section: &str,
    subsection: &BStr,
) -> Result<()> {
    let path = repo.common_dir().join("config");
    let mut file =
        gix::config::File::from_path_no_includes(path.clone(), gix::config::Source::Local)
            .or_fail()?;
    let ids: Vec<_> = file
        .sections_and_ids_by_name(section)
        .into_iter()
        .flatten()
        .filter(|(s, _)| s.header().subsection_name() == Some(subsection))
        .map(|(_, id)| id)
        .collect();
    if ids.is_empty() {
        return Ok(());
    }
    for id in ids {
        file.remove_section_by_id(id);
    }
    let mut lock = gix::lock::File::acquire_to_update_resource(
        &path,
        gix::lock::acquire::Fail::Immediately,
        None,
        Default::default(),
    )
    .or_fail()?;
    file.write_to(&mut lock).or_fail()?;
    lock.commit().map_err(|e| {
        crate::error::Error::failed(format!("cannot write {}: {}", path.display(), e.error))
    })?;
    Ok(())
}

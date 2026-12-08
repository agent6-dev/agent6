//! Writes: commits and compare-and-swap ref moves.

use gix::ObjectId;
use gix::bstr::{BStr, BString, ByteSlice};
use gix::refs::transaction::{Change, LogChange, PreviousValue, RefEdit, RefLog};
use gix::refs::{FullName, Target};

use crate::error::{Error, OrFail, Result};
use crate::open::OpenOptions;
use crate::read::{Sig, resolve};

/// A request's author or committer; an offset git cannot write as `+HHMM` is a bad request.
fn signature(sig: &Sig) -> Result<gix::actor::Signature> {
    if sig.3.unsigned_abs() / 3600 > 99 {
        return Err(Error::new(
            crate::error::Kind::BadRequest,
            format!("a UTC offset of {}s does not fit a commit's +HHMM", sig.3),
        ));
    }
    Ok(gix::actor::Signature {
        name: sig.0.clone(),
        email: sig.1.clone(),
        time: gix::date::Time {
            seconds: sig.2,
            offset: sig.3,
        },
    })
}

fn full_name(name: &BStr) -> Result<FullName> {
    FullName::try_from(name).map_err(|e| Error::failed(format!("{name}: {e}")))
}

fn configured(
    found: Option<std::result::Result<gix::actor::SignatureRef<'_>, impl std::error::Error>>,
) -> Result<gix::actor::Signature> {
    Ok(found
        .ok_or_else(|| Error::failed("no user.name and user.email are set"))?
        .or_fail()?
        .into())
}

/// `git commit-tree`: a commit of `tree` on `parents` by `author` and `committer`, each the
/// opened identity dated now where None; no ref moves.
pub fn commit_tree(
    repo: &gix::Repository,
    tree: ObjectId,
    parents: &[ObjectId],
    message: &BStr,
    author: Option<&Sig>,
    committer: Option<&Sig>,
) -> Result<ObjectId> {
    let author = match author {
        Some(sig) => signature(sig)?,
        None => configured(repo.author())?,
    };
    let committer = match committer {
        Some(sig) => signature(sig)?,
        None => configured(repo.committer())?,
    };
    let commit = gix::objs::Commit {
        tree,
        parents: parents.iter().copied().collect(),
        author,
        committer,
        encoding: None,
        message: message.into(),
        extra_headers: vec![],
    };
    Ok(repo.write_object(&commit).or_fail()?.detach())
}

/// Move `ref_name` to `new` only if it holds `previous`; the reflog line says `message`.
fn move_ref(
    repo: &gix::Repository,
    ref_name: &BStr,
    new: ObjectId,
    previous: PreviousValue,
    message: &BStr,
    deref: bool,
) -> Result<()> {
    repo.edit_reference(RefEdit {
        change: Change::Update {
            log: LogChange {
                mode: RefLog::AndReference,
                force_create_reflog: false,
                message: message.into(),
            },
            expected: previous,
            new: Target::Object(new),
        },
        name: full_name(ref_name)?,
        deref,
    })
    .or_fail()?;
    Ok(())
}

/// `git update-ref -m <message> <ref_name> <new> [<expected>]`: `expected` None takes any value,
/// and an empty or all-zero one requires the ref to be absent.
pub fn update_ref(
    repo: &gix::Repository,
    ref_name: &BStr,
    new: &BStr,
    expected: Option<&BStr>,
    message: &BStr,
) -> Result<()> {
    let new = resolve(repo, new)?;
    let previous = match expected {
        None => PreviousValue::Any,
        Some(old) if old.iter().all(|b| *b == b'0') => PreviousValue::MustNotExist,
        Some(old) => {
            let id = ObjectId::from_hex(old).or_else(|_| resolve(repo, old))?;
            PreviousValue::MustExistAndMatch(Target::Object(id))
        }
    };
    move_ref(repo, ref_name, new, previous, message, true)
}

/// `git update-ref --no-deref --stdin` of `edits` in one transaction: each (ref, the revision it
/// moves to or None to delete it, expected id: None takes any value, "" or all zeros requires
/// the ref absent). Nothing moves when any edit's expectation fails.
pub fn update_refs(
    repo: &gix::Repository,
    edits: &[(BString, Option<BString>, Option<String>)],
    message: &BStr,
) -> Result<()> {
    let mut out = Vec::with_capacity(edits.len());
    for (name, new, expected) in edits {
        let expected = match expected.as_deref() {
            None => PreviousValue::Any,
            Some(old) if old.trim_matches('0').is_empty() => PreviousValue::MustNotExist,
            Some(old) => PreviousValue::MustExistAndMatch(Target::Object(
                ObjectId::from_hex(old.as_bytes())
                    .map_err(|e| Error::failed(format!("{old}: {e}")))?,
            )),
        };
        let change = match new {
            None => Change::Delete {
                expected,
                log: RefLog::AndReference,
            },
            Some(new) => {
                let new = Target::Object(resolve(repo, new.as_bstr())?);
                Change::Update {
                    log: LogChange {
                        mode: RefLog::AndReference,
                        force_create_reflog: false,
                        message: message.into(),
                    },
                    expected,
                    new,
                }
            }
        };
        out.push(RefEdit {
            change,
            name: full_name(name.as_bstr())?,
            deref: false,
        });
    }
    repo.edit_references(out).or_fail()?;
    Ok(())
}

/// `git update-ref -d <ref_name>`: true when the ref existed and is gone.
pub fn delete_ref(repo: &gix::Repository, ref_name: &BStr) -> Result<bool> {
    let Some(reference) = repo.try_find_reference(ref_name).or_fail()? else {
        return Ok(false);
    };
    repo.edit_reference(RefEdit {
        change: Change::Delete {
            expected: PreviousValue::MustExist,
            log: RefLog::AndReference,
        },
        name: reference.name().to_owned(),
        deref: false,
    })
    .or_fail()?;
    Ok(true)
}

/// Commit `tree` with `parents` by `people` (author, committer; each the opened identity dated
/// now where None), then move `ref_name` from `expected` (None: must not exist).
pub fn commit_and_move(
    repo: &gix::Repository,
    ref_name: &BStr,
    message: &BStr,
    tree: ObjectId,
    parents: &[ObjectId],
    expected: Option<ObjectId>,
    people: (Option<&Sig>, Option<&Sig>),
) -> Result<ObjectId> {
    let id = commit_tree(repo, tree, parents, message, people.0, people.1)?;
    let previous = match expected {
        None => PreviousValue::MustNotExist,
        Some(old) => PreviousValue::MustExistAndMatch(Target::Object(old)),
    };
    move_ref(
        repo,
        ref_name,
        id,
        previous,
        message.lines().next().unwrap_or_default().as_bstr(),
        false,
    )?;
    Ok(id)
}

/// A run's chain commit: the working tree on `parent` (the ref's value, or `fallback` when the
/// ref does not exist yet), the ref moved only if it still holds what was read. None when the
/// tree equals the parent's.
pub fn chain_commit(
    repo: &gix::Repository,
    checkout: &std::path::Path,
    options: &OpenOptions,
    ref_name: &BStr,
    message: &BStr,
    fallback: Option<ObjectId>,
    exclude: &[BString],
) -> Result<Option<(ObjectId, ObjectId)>> {
    let current = repo
        .try_find_reference(ref_name)
        .or_fail()?
        .and_then(|r| r.target().try_id().map(|id| id.to_owned()));
    let parent = current.or(fallback);
    let seed = parent
        .map(|p| crate::checkout::commit_tree(repo, p))
        .transpose()?;
    let tree = crate::status::worktree_tree(
        repo,
        checkout,
        options,
        crate::status::Seed::Tree(seed),
        exclude,
        true,
    )?;
    if let Some(p) = parent
        && repo.find_commit(p).or_fail()?.tree_id().or_fail()? == tree
    {
        return Ok(None);
    }
    let parents: Vec<ObjectId> = parent.into_iter().collect();
    let id = commit_and_move(
        repo,
        ref_name,
        message,
        tree,
        &parents,
        current,
        (None, None),
    )?;
    Ok(Some((id, tree)))
}

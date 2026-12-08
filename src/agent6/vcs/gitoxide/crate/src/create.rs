//! New repositories: `git init` in a directory, and `git clone` of a repository on this
//! machine. The new repository's first branch is the request's `default_branch`, the
//! operator's `init.defaultBranch` as agent6 reads it.
//!
//! Gap: gitoxide has no local clone that starts no git program; this module goes when it has one (GAPS.md).

use std::path::{Path, PathBuf};

use gix::ObjectId;
use gix::bstr::{BStr, BString, ByteSlice};
use gix::refs::transaction::{Change, LogChange, PreviousValue, RefEdit, RefLog};
use gix::refs::{FullName, Target};

use crate::checkout::{commit_tree, two_way};
use crate::error::{Error, OrFail, Result, from_any};
use crate::open::{self, OpenOptions};
use crate::stage;

/// `name` as a new repository's first branch; refused as git refuses an invalid one.
fn checked_branch(name: &BStr) -> Result<&BStr> {
    if !crate::branch::valid_branch_name(name) {
        return Err(Error::failed(format!(
            "invalid initial branch name: '{name}'"
        )));
    }
    Ok(name)
}

/// HEAD's file content naming `refs/heads/<branch>`.
fn head_naming(branch: &BStr) -> BString {
    let mut text = BString::from("ref: refs/heads/");
    text.extend_from_slice(branch);
    text.push(b'\n');
    text
}

/// git's `[core]` section for a new non-bare repository, from the file-system probe gix wrote
/// into `config`.
fn core_config(config: &Path) -> Result<String> {
    let probed =
        gix::config::File::from_path_no_includes(config.to_path_buf(), gix::config::Source::Local)
            .or_fail()?;
    let flag = |key: &str, default: bool| probed.boolean(key).ok().flatten().unwrap_or(default);
    let mut text = format!(
        "[core]\n\trepositoryformatversion = 0\n\tfilemode = {}\n\tbare = false\n\tlogallrefupdates = true\n",
        flag("core.filemode", true)
    );
    if !flag("core.symlinks", true) {
        text.push_str("\tsymlinks = false\n");
    }
    if flag("core.ignorecase", false) {
        text.push_str("\tignorecase = true\n");
    }
    Ok(text)
}

/// git's template text for `description` and `info/exclude`.
const DESCRIPTION: &str =
    "Unnamed repository; edit this file 'description' to name the repository.\n";
const EXCLUDE: &str = "# git ls-files --others --exclude-from=.git/info/exclude\n# Lines that start with '#' are comments.\n\
# For a project mostly in C, the following would be a good set of\n# exclude patterns (uncomment them if you want to use them):\n\
# *.[oa]\n# *~\n";

/// git's layout in `dir` (gix's sample hooks), HEAD naming `head`, git's `[core]` config.
pub(crate) fn lay_out(dir: &Path, head: &[u8]) -> Result<PathBuf> {
    gix::create::into(dir, gix::create::Kind::WithWorktree, Default::default()).or_fail()?;
    let dot_git = dir.join(".git");
    std::fs::write(dot_git.join("HEAD"), head).or_fail()?;
    std::fs::write(dot_git.join("description"), DESCRIPTION).or_fail()?;
    std::fs::write(dot_git.join("info").join("exclude"), EXCLUDE).or_fail()?;
    let config = dot_git.join("config");
    std::fs::write(&config, core_config(&config)?).or_fail()?;
    Ok(dot_git)
}

/// `git init` in the existing directory `path`: a non-bare repository with HEAD on
/// `default_branch`. A `.git` already there is left as it is, as git's re-initialization leaves it.
pub fn init_repo(path: &Path, default_branch: &BStr) -> Result<()> {
    let path = std::path::absolute(path).or_fail()?;
    if !path.is_dir() {
        return Err(Error::refused(format!(
            "agent6 runs no git in {}: the directory does not exist",
            path.display()
        )));
    }
    let head = head_naming(checked_branch(default_branch)?);
    if path.join(".git").symlink_metadata().is_err() {
        lay_out(&path, &head)?;
    }
    Ok(())
}

/// What a clone's HEAD becomes: a branch (with its commit, None while unborn) or a detached commit.
enum Head {
    Branch(BString, Option<ObjectId>),
    Detached(ObjectId),
}

/// git's choice for a clone: the origin's HEAD branch; for a detached HEAD, a branch at the
/// same commit (the default branch first, else the first by name), else that commit.
fn origin_head(src: &gix::Repository, default: &BStr) -> Result<Head> {
    let head = src.head().or_fail()?;
    let (name, id) = (
        head.referent_name().map(|n| n.to_owned()),
        head.id().map(|id| id.detach()),
    );
    if let Some(short) = name
        .as_ref()
        .and_then(|n| n.as_bstr().strip_prefix(b"refs/heads/"))
    {
        return Ok(Head::Branch(short.into(), id));
    }
    let id = id.ok_or_else(|| Error::failed("the origin's HEAD names no branch and no commit"))?;
    let mut matching: Vec<BString> = Vec::new();
    for reference in src.references().or_fail()?.local_branches().or_fail()? {
        let mut reference = reference.map_err(from_any)?;
        if reference.follow_to_object().ok().map(|i| i.detach()) == Some(id) {
            matching.push(reference.name().shorten().to_owned());
        }
    }
    matching.sort();
    let chosen = matching.iter().find(|b| *b == default).or(matching.first());
    Ok(chosen.map_or(Head::Detached(id), |b| Head::Branch(b.clone(), Some(id))))
}

/// Copy the origin's object directory file by file: git's local clone, without hard links.
/// A link is refused, as git refuses it.
fn copy_objects(from: &Path, to: &Path) -> Result<()> {
    std::fs::create_dir_all(to).or_fail()?;
    for entry in std::fs::read_dir(from).or_fail()? {
        let entry = entry.or_fail()?;
        let kind = entry.file_type().or_fail()?;
        let (source, dest) = (entry.path(), to.join(entry.file_name()));
        if kind.is_symlink() {
            return Err(Error::refused(format!(
                "symlink '{}' exists, refusing to clone with --local",
                source.display()
            )));
        } else if kind.is_dir() {
            copy_objects(&source, &dest)?;
        } else if kind.is_file() {
            std::fs::copy(&source, &dest).or_fail()?;
        }
    }
    Ok(())
}

fn edit(name: &BStr, new: Target, message: &BStr) -> Result<RefEdit> {
    Ok(RefEdit {
        change: Change::Update {
            log: LogChange {
                mode: RefLog::AndReference,
                force_create_reflog: false,
                message: message.into(),
            },
            expected: PreviousValue::MustNotExist,
            new,
        },
        name: FullName::try_from(name).or_fail()?,
        deref: false,
    })
}

/// The origin's branches as `refs/remotes/origin/*` and its tags, ids as the origin holds them.
fn remote_refs(src: &gix::Repository, message: &BStr) -> Result<Vec<RefEdit>> {
    let mut edits = Vec::new();
    for reference in src.references().or_fail()?.all().or_fail()? {
        let mut reference = reference.map_err(from_any)?;
        let name = reference.name().as_bstr().to_owned();
        let local: BString = if let Some(branch) = name.strip_prefix(b"refs/heads/") {
            [b"refs/remotes/origin/".as_slice(), branch].concat().into()
        } else if name.starts_with(b"refs/tags/") {
            name
        } else {
            continue;
        };
        if let Ok(id) = reference.follow_to_object() {
            edits.push(edit(local.as_bstr(), Target::Object(id.detach()), message)?);
        }
    }
    Ok(edits)
}

/// The clone itself: layout, objects, config, refs, then the checkout.
fn clone_into(origin: &Path, dest: &Path, options: &OpenOptions, default: &BStr) -> Result<()> {
    let src = open::open_here(origin, options)?;
    // The clone copies the origin's own objects only, so objects it borrows would be missing.
    let alternates = src
        .objects
        .store_ref()
        .path()
        .join("info")
        .join("alternates");
    if alternates.symlink_metadata().is_ok() {
        return Err(Error::failed(format!(
            "{} borrows objects from another repository, which a clone here does not copy",
            alternates.display()
        )));
    }
    let head = origin_head(&src, default)?;
    let head_text: BString = match &head {
        Head::Branch(name, _) => head_naming(name.as_bstr()),
        Head::Detached(id) => format!("{id}\n").into(),
    };
    let dot_git = lay_out(dest, &head_text)?;
    copy_objects(src.objects.store_ref().path(), &dot_git.join("objects"))?;
    // A shallow origin's cut goes with its objects; `shallow::cut` trusts it only where parents are absent.
    let shallow = src.shallow_file().or_fail()?;
    if shallow.is_file() {
        std::fs::copy(&shallow, dot_git.join("shallow")).or_fail()?;
    }
    let mut config = gix::config::File::from_path_no_includes(
        dot_git.join("config"),
        gix::config::Source::Local,
    )
    .or_fail()?;
    let url = origin.as_os_str().as_encoded_bytes().as_bstr();
    config
        .new_section("remote", Some("origin".into()))
        .or_fail()?
        .push("url", Some(url))
        .or_fail()?
        .push("fetch", Some("+refs/heads/*:refs/remotes/origin/*".into()))
        .or_fail()?;
    if let Head::Branch(name, _) = &head {
        let merge: BString = [b"refs/heads/".as_slice(), name].concat().into();
        config
            .new_section("branch", Some(name.clone()))
            .or_fail()?
            .push("remote", Some("origin".into()))
            .or_fail()?
            .push("merge", Some(merge.as_bstr()))
            .or_fail()?;
    }
    std::fs::write(dot_git.join("config"), config.to_bstring()).or_fail()?;

    let repo = open::open_here(dest, options)?;
    let mut message = BString::from("clone: from ");
    message.extend_from_slice(origin.as_os_str().as_encoded_bytes());
    let message = message.as_bstr();
    // As git's clone does: the origin's refs straight into packed-refs, the branch and HEAD loose.
    use gix::refs::file::transaction::PackedRefs;
    repo.refs
        .transaction()
        .packed_refs(
            PackedRefs::DeletionsAndNonSymbolicUpdatesRemoveLooseSourceReference(Box::new(
                repo.objects.clone(),
            )),
        )
        .prepare(
            remote_refs(&src, message)?,
            gix::lock::acquire::Fail::Immediately,
            gix::lock::acquire::Fail::Immediately,
        )
        .or_fail()?
        .commit(repo.committer().transpose().or_fail()?)
        .or_fail()?;
    crate::branch::keep_ref_dirs(&repo)?;
    let mut edits = Vec::new();
    let checkout = match &head {
        Head::Branch(name, Some(id)) => {
            let branch: BString = [b"refs/heads/".as_slice(), name].concat().into();
            edits.push(edit(branch.as_bstr(), Target::Object(*id), message)?);
            let tracking: BString = [b"refs/remotes/origin/".as_slice(), name].concat().into();
            let tracking = FullName::try_from(tracking).or_fail()?;
            edits.push(edit(
                "refs/remotes/origin/HEAD".into(),
                Target::Symbolic(tracking),
                message,
            )?);
            Some(*id)
        }
        Head::Branch(_, None) => None,
        Head::Detached(id) => Some(*id),
    };
    repo.edit_references(edits).or_fail()?;
    if let Some(commit) = checkout {
        let (lock, index) = stage::lock_index(&repo)?;
        let state = two_way(
            &repo,
            options,
            dest,
            ObjectId::empty_tree(repo.object_hash()),
            commit_tree(&repo, commit)?,
            &index,
        )?;
        stage::save_index(&repo, lock, state)?;
    }
    Ok(())
}

/// `git clone <origin> <dest>` of a repository on this machine: objects copied, the origin's
/// branches as `refs/remotes/origin/*` and its tags, the `origin` remote, its HEAD branch
/// created and checked out into the new directory, `refs/remotes/origin/HEAD` naming it.
/// `dest` must be absent or empty; on failure what the clone wrote goes.
pub fn clone_repo(
    origin: &Path,
    dest: &Path,
    options: &OpenOptions,
    default_branch: &BStr,
) -> Result<()> {
    let origin = std::path::absolute(origin).or_fail()?;
    let dest = std::path::absolute(dest).or_fail()?;
    if !origin.is_dir() {
        return Err(Error::failed(format!(
            "repository '{}' does not exist",
            origin.display()
        )));
    }
    let created = match std::fs::read_dir(&dest) {
        Ok(mut entries) => {
            if entries.next().is_some() {
                return Err(Error::failed(format!(
                    "destination path '{}' already exists and is not an empty directory",
                    dest.display()
                )));
            }
            false
        }
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => true,
        Err(e) => return Err(from_any(e)),
    };
    let default = checked_branch(default_branch)?;
    std::fs::create_dir_all(&dest).or_fail()?;
    let cloned = clone_into(&origin, &dest, options, default);
    if cloned.is_err() {
        for entry in std::fs::read_dir(&dest).into_iter().flatten().flatten() {
            let path = entry.path();
            let _ = if path.is_dir() && !path.is_symlink() {
                std::fs::remove_dir_all(&path)
            } else {
                std::fs::remove_file(&path)
            };
        }
        if created {
            let _ = std::fs::remove_dir(&dest);
        }
    }
    cloned
}

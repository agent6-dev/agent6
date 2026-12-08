//! agent6-gitoxide: agent6's git operations through gitoxide.
//!
//! It takes no arguments. It reads one JSON request on stdin to its end, runs the request's
//! operations in order, stops at the first failure, then writes one JSON reply on stdout and
//! exits 0. Every type of the request and the reply is in `protocol.rs`. It starts no process,
//! opens no socket and reads no environment variable; a panic aborts before any reply is written.

#![forbid(unsafe_code)]

mod blame;
mod branch;
mod checkout;
mod combined;
mod create;
mod diff;
mod error;
mod fetch;
mod forward;
mod graph;
mod merge;
mod objects;
mod open;
mod protocol;
mod read;
mod search;
mod shallow;
mod stage;
mod stash;
mod stat;
mod status;
mod switch;
mod worktree;
mod write;

use std::io::{Read, Write};
use std::path::PathBuf;
use std::process::ExitCode;

use gix::ObjectId;
use gix::bstr::{BString, ByteSlice};
use serde::Serialize;
use serde_json::Value;

use error::{Error, OrFail, Result};
use open::{Ctx, OpenOptions};
use protocol::{Bytes, Operation, Reply, ReplyError};

fn main() -> ExitCode {
    if std::env::args_os().len() > 1 {
        eprintln!(
            "agent6-gitoxide takes no arguments: it reads one JSON request on stdin and writes one JSON reply on stdout"
        );
        return ExitCode::from(2);
    }
    // On TERM, INT or QUIT, gitoxide removes the lock files this process holds, then the
    // signal ends the process as it would have.
    gix::tempfile::signal::setup(gix::tempfile::signal::handler::Mode::DeleteTempfilesOnTerminationAndRestoreDefaultBehaviour);
    let mut input = Vec::new();
    let reply = match std::io::stdin().lock().read_to_end(&mut input) {
        Ok(_) => answer(&input),
        Err(e) => refusal(protocol::bad_request(
            format!("cannot read the request: {e}"),
            None,
        )),
    };
    let text = match serde_json::to_vec(&reply) {
        Ok(text) => text,
        Err(e) => {
            eprintln!("agent6-gitoxide: cannot encode the reply: {e}");
            return ExitCode::FAILURE;
        }
    };
    let mut out = std::io::stdout().lock();
    if let Err(e) = out.write_all(&text).and_then(|()| out.flush()) {
        eprintln!("agent6-gitoxide: cannot write the reply: {e}");
        return ExitCode::FAILURE;
    }
    ExitCode::SUCCESS
}

fn refusal(error: ReplyError) -> Reply {
    Reply {
        results: Vec::new(),
        checked_graphs: None,
        error: Some(error),
    }
}

/// Run a request's operations in order until one fails.
fn answer(input: &[u8]) -> Reply {
    let (request, operations) = match protocol::parse(input) {
        Ok(parsed) => parsed,
        Err(error) => return refusal(error),
    };
    let known: Vec<ObjectId> = request
        .checked_graphs
        .iter()
        .filter_map(|h| ObjectId::from_hex(h.as_bytes()).ok())
        .collect();
    graph::remember(known.iter().copied());
    let mut identity = Vec::new();
    if let Some(name) = request.identity.name {
        identity.push(("user.name", BString::from(name.0)));
    }
    if let Some(email) = request.identity.email {
        identity.push(("user.email", BString::from(email.0)));
    }
    let options = OpenOptions {
        identity,
        excludes: request.excludes.map(|e| BString::from(e.0)),
    };
    let mut session = Session {
        options,
        repository: request.repository.map(Bytes::into_path),
        ctx: None,
    };
    let mut results = Vec::with_capacity(operations.len());
    for (index, op) in operations.into_iter().enumerate() {
        match run(&mut session, op) {
            Ok(value) => results.push(value),
            Err(e) => {
                let error = ReplyError {
                    kind: e.kind,
                    message: e.message,
                    operation: Some(index),
                };
                return Reply {
                    results,
                    checked_graphs: None,
                    error: Some(error),
                };
            }
        }
    }
    let mut checked: Vec<String> = graph::checked()
        .into_iter()
        .filter(|id| !known.contains(id))
        .map(|id| id.to_string())
        .collect();
    checked.sort();
    Reply {
        results,
        checked_graphs: Some(checked),
        error: None,
    }
}

/// The request's settings and its repository, opened at the first operation that reads it.
struct Session {
    options: OpenOptions,
    repository: Option<PathBuf>,
    ctx: Option<Ctx>,
}

impl Session {
    fn ctx(&mut self) -> Result<&Ctx> {
        if self.ctx.is_none() {
            let path = self.repository.as_ref().ok_or_else(|| {
                Error::new(error::Kind::BadRequest, "the request names no repository")
            })?;
            self.ctx = Some(open::open(path, &self.options)?);
        }
        self.ctx
            .as_ref()
            .ok_or_else(|| Error::failed("the repository did not open"))
    }
}

fn json(value: impl Serialize) -> Result<Value> {
    serde_json::to_value(value).map_err(|e| Error::failed(format!("cannot encode a result: {e}")))
}

/// A request's hex object id; an id of another hash than the repository's names no object.
fn oid(repo: &gix::Repository, hex: &str) -> Result<ObjectId> {
    let id =
        ObjectId::from_hex(hex.as_bytes()).map_err(|e| Error::no_answer(format!("{hex}: {e}")))?;
    if id.kind() != repo.object_hash() {
        return Err(Error::no_answer(format!(
            "{hex}: not a {} object id",
            repo.object_hash()
        )));
    }
    Ok(id)
}

fn hex(id: ObjectId) -> String {
    id.to_string()
}

fn hexes(ids: Vec<ObjectId>) -> Vec<String> {
    ids.into_iter().map(hex).collect()
}

fn bstrings(list: Vec<Bytes>) -> Vec<BString> {
    list.into_iter().map(|b| BString::from(b.0)).collect()
}

fn bytes_list(list: Vec<BString>) -> Vec<Bytes> {
    list.into_iter().map(Bytes::from).collect()
}

fn sig(person: Option<protocol::Person>) -> Option<read::Sig> {
    person.map(|p| (p.name.0.into(), p.email.0.into(), p.time, p.offset))
}

fn person((name, email, time, offset): read::Sig) -> protocol::Person {
    protocol::Person {
        name: name.into(),
        email: email.into(),
        time,
        offset,
    }
}

fn commit_row((sha, parents, author, committer, message): read::LogRow) -> protocol::Commit {
    protocol::Commit {
        sha,
        parents,
        author: person(author),
        committer: person(committer),
        message: message.into(),
    }
}

fn status_rows(rows: Vec<status::Row>) -> Vec<protocol::StatusRow> {
    rows.into_iter()
        .map(|(index, worktree, path, orig)| protocol::StatusRow {
            index,
            worktree,
            path: path.into(),
            orig_path: orig.map(Bytes::from),
        })
        .collect()
}

fn changed_files(rows: Vec<diff::NumstatRow>) -> Vec<protocol::ChangedFile> {
    rows.into_iter()
        .map(|(path, status, old, counts)| protocol::ChangedFile {
            path: path.into(),
            status,
            old_path: (!old.is_empty()).then(|| old.into()),
            additions: counts.map(|c| c.0),
            deletions: counts.map(|c| c.1),
        })
        .collect()
}

/// The changes from tree-ish `rev` to the working tree read through the shared index, objects
/// written to `memory`; a change under `exclude` is left out.
fn worktree_changes(
    c: &Ctx,
    memory: &gix::Repository,
    rev: &Bytes,
    exclude: &[BString],
    untracked: bool,
) -> Result<Vec<diff::Change>> {
    let base = checkout::tree_of(memory, rev.as_bstr())?;
    let tree = status::worktree_tree(
        memory,
        &c.checkout,
        &c.options,
        status::Seed::Index,
        exclude,
        untracked,
    )?;
    let specs: Vec<stage::Spec> = exclude.iter().map(stage::Spec::new).collect();
    let left_out = |ch: &diff::Change| {
        specs
            .iter()
            .any(|s| s.matches(ch.path.as_ref()) || s.matches(ch.old_path.as_ref()))
    };
    Ok(diff::changes(memory, base, tree, true)?
        .into_iter()
        .filter(|ch| !left_out(ch))
        .collect())
}

fn changes_between(
    c: &Ctx,
    base: &Bytes,
    head: &Bytes,
    renames: bool,
) -> Result<Vec<diff::Change>> {
    diff::changes(
        &c.repo,
        checkout::tree_of(&c.repo, base.as_bstr())?,
        checkout::tree_of(&c.repo, head.as_bstr())?,
        renames,
    )
}

/// `git show <rev>`'s patch: against the first parent, or git's dense combined diff for a merge.
fn commit_diff(c: &Ctx, rev: &Bytes) -> Result<BString> {
    let id = read::resolve_commit(&c.repo, rev.as_bstr())?;
    let commit = c.repo.find_commit(id).or_fail()?;
    let cut = shallow::cut(&c.repo)?.0.contains(&id);
    if commit.parent_ids().count() > 1 && !cut {
        return combined::merge_patch(&c.repo, id);
    }
    let tree = commit.tree_id().or_fail()?.detach();
    let changes = diff::changes(&c.repo, diff::parent_tree(&c.repo, id)?, tree, true)?;
    diff::patch(&c.repo, &changes, None, 3)
}

fn blame(
    c: &Ctx,
    rev: Bytes,
    path: Bytes,
    start: u32,
    end: u32,
    ignore: Vec<Bytes>,
    contents: Option<Bytes>,
) -> Result<Vec<protocol::BlameLine>> {
    let lines = blame::blame(
        &c.repo,
        rev.as_bstr(),
        path.as_bstr(),
        start,
        end,
        &bstrings(ignore),
        contents.as_ref().map(|b| b.0.as_slice()),
    )?;
    let mut authors: std::collections::HashMap<ObjectId, protocol::Person> =
        std::collections::HashMap::new();
    let mut out = Vec::with_capacity(lines.len());
    for l in lines {
        let committed = !l.commit.is_null();
        if committed && !authors.contains_key(&l.commit) {
            let commit = c.repo.find_commit(l.commit).or_fail()?;
            authors.insert(l.commit, person(read::sig(commit.author().or_fail()?)?));
        }
        out.push(protocol::BlameLine {
            line: l.line,
            sha: committed.then(|| hex(l.commit)),
            original_line: l.orig_line,
            filename: l.path.into(),
            author: authors.get(&l.commit).cloned(),
        });
    }
    Ok(out)
}

/// Run one operation.
fn run(session: &mut Session, op: Operation) -> Result<Value> {
    let options = session.options.clone();
    match op {
        Operation::InitRepo {
            path,
            default_branch,
        } => {
            return json(create::init_repo(
                &path.into_path(),
                default_branch.as_bstr(),
            )?);
        }
        Operation::CloneRepo {
            origin,
            dest,
            default_branch,
        } => {
            return json(create::clone_repo(
                &origin.into_path(),
                &dest.into_path(),
                &options,
                default_branch.as_bstr(),
            )?);
        }
        Operation::ValidBranchName { name } => {
            return json(branch::valid_branch_name(name.as_bstr()));
        }
        Operation::ValidRefName { name } => return json(branch::valid_ref_name(name.as_bstr())),
        _ => {}
    }
    let c = session.ctx()?;
    let repo = &c.repo;
    let root = c.checkout.as_path();
    match op {
        Operation::InitRepo { .. }
        | Operation::CloneRepo { .. }
        | Operation::ValidBranchName { .. }
        | Operation::ValidRefName { .. } => Err(Error::failed(
            "a repository-free operation reached the repository",
        )),
        Operation::Toplevel => json(Bytes::from_path(root)),
        Operation::CommonDir => json(Bytes::from_path(repo.common_dir())),
        Operation::EmptyTree => json(hex(ObjectId::empty_tree(repo.object_hash()))),
        Operation::Head => {
            let (referent, id) = read::head(repo)?;
            json(protocol::Head {
                referent: referent.map(Bytes::from),
                sha: id.map(hex),
            })
        }
        Operation::ResolveCommit { spec } => json(hex(read::resolve_commit(repo, spec.as_bstr())?)),
        Operation::Resolve { spec } => json(hex(read::resolve(repo, spec.as_bstr())?)),
        Operation::ObjectExists { sha } => json(read::object_exists(repo, &oid(repo, &sha)?)?),
        Operation::BlobAt {
            rev,
            path,
            max_bytes,
        } => json(read::blob_at(repo, rev.as_bstr(), path.as_bstr(), max_bytes)?.map(Bytes)),
        Operation::ReadBlob { sha, max_bytes } => {
            let (size, data) = read::blob(repo, oid(repo, &sha)?, max_bytes)?;
            json(protocol::Blob {
                size,
                data: data.map(Bytes),
            })
        }
        Operation::Refs { prefix } => {
            let rows = read::refs(repo, prefix.as_ref().map(Bytes::as_bstr))?;
            json(
                rows.into_iter()
                    .map(|(name, id, symbolic, peeled)| protocol::Ref {
                        name: name.into(),
                        oid: (!id.is_empty()).then_some(id),
                        symbolic_target: symbolic.map(Bytes::from),
                        peeled: (!peeled.is_empty()).then_some(peeled),
                    })
                    .collect::<Vec<_>>(),
            )
        }
        Operation::CommitTips { head } => json(hexes(read::commit_tips(repo, head)?)),
        Operation::MergeBases { one, two } => json(hexes(read::merge_bases(
            repo,
            one.as_bstr(),
            two.as_bstr(),
        )?)),
        Operation::Log {
            tips,
            hidden,
            limit,
            grep,
            topo,
        } => {
            let rows = read::log(
                repo,
                &bstrings(tips),
                &bstrings(hidden),
                limit.unwrap_or(usize::MAX),
                grep.as_ref().map(Bytes::as_bstr),
                topo,
            )?;
            json(rows.into_iter().map(commit_row).collect::<Vec<_>>())
        }
        Operation::IsShallow => json(repo.is_shallow().or_fail()?),
        Operation::CommitInfo { rev } => json(commit_row(read::commit_info(repo, rev.as_bstr())?)),
        Operation::TreeFiles { rev } => json(
            read::tree_files(repo, rev.as_bstr())?
                .into_iter()
                .map(|(path, kind, size, target)| protocol::TreeFile {
                    path: path.into(),
                    kind,
                    size,
                    target: target.map(Bytes::from),
                })
                .collect::<Vec<_>>(),
        ),
        Operation::TreeEntries { rev } => json(
            read::tree_entries(repo, rev.as_bstr())?
                .into_iter()
                .map(|(path, mode, oid)| protocol::TreeEntry {
                    path: Some(path.into()),
                    mode,
                    oid,
                })
                .collect::<Vec<_>>(),
        ),
        Operation::TreeEntry { rev, path } => json(
            read::tree_entry(repo, rev.as_bstr(), path.as_bstr())?.map(|(mode, oid)| {
                protocol::TreeEntry {
                    path: None,
                    mode,
                    oid,
                }
            }),
        ),
        Operation::TrackedFiles => json(bytes_list(read::tracked_files(repo)?)),
        Operation::IndexEntries => json(
            read::index_entries(repo)?
                .into_iter()
                .map(|(path, mode, oid, stage)| protocol::IndexEntry {
                    path: path.into(),
                    mode,
                    oid,
                    stage,
                })
                .collect::<Vec<_>>(),
        ),
        Operation::ConfigValues { key } => {
            json(bytes_list(read::config_values(repo, key.as_bstr())?))
        }
        Operation::Unignored { paths } => json(bytes_list(status::unignored(
            repo,
            &c.options,
            root,
            &bstrings(paths),
        )?)),
        Operation::Blame {
            rev,
            path,
            start,
            end,
            ignore_revs,
            contents,
        } => json(blame(c, rev, path, start, end, ignore_revs, contents)?),
        Operation::Search { rev, pattern } => {
            let (hits, truncated) = search::search(
                repo,
                &c.options,
                root,
                rev.as_ref().map(Bytes::as_bstr),
                pattern.as_bstr(),
            )?;
            let hits = hits
                .into_iter()
                .map(|(path, line, text)| protocol::Hit {
                    path: path.into(),
                    line,
                    text: text.into(),
                })
                .collect();
            json(protocol::Search { hits, truncated })
        }
        Operation::StashPush { message, exclude } => json(
            stash::push(
                repo,
                &c.options,
                root,
                message.as_bstr(),
                &bstrings(exclude),
            )?
            .map(hex),
        ),
        Operation::StashList => json(
            stash::list(repo)?
                .into_iter()
                .map(|(reference, id, subject)| protocol::StashEntry {
                    reference,
                    sha: hex(id),
                    subject: subject.into(),
                })
                .collect::<Vec<_>>(),
        ),
        Operation::StashApply { sha } => {
            json(stash::apply(repo, &c.options, root, oid(repo, &sha)?)?)
        }
        Operation::StashDrop { sha } => json(stash::drop_by_id(repo, oid(repo, &sha)?)?),
        Operation::Status { ignored } => json(status_rows(status::status(
            repo, &c.options, root, ignored,
        )?)),
        Operation::ChangedFiles { base, head } => {
            let changes = changes_between(c, &base, &head, true)?;
            json(changed_files(diff::numstat(repo, &changes)?))
        }
        Operation::NameStatus {
            base,
            head,
            renames,
        } => json(
            changes_between(c, &base, &head, renames)?
                .into_iter()
                .map(|ch| protocol::NameStatus {
                    status: ch.status,
                    path: ch.path.into(),
                    old_path: matches!(ch.status, 'R' | 'C').then(|| ch.old_path.into()),
                    similarity: ch.score,
                })
                .collect::<Vec<_>>(),
        ),
        Operation::Patch {
            base,
            head,
            paths,
            context,
        } => {
            let changes = changes_between(c, &base, &head, true)?;
            json(Bytes::from(diff::patch(
                repo,
                &changes,
                paths.map(bstrings).as_deref(),
                context,
            )?))
        }
        Operation::CommitDiff { rev } => json(Bytes::from(commit_diff(c, &rev)?)),
        Operation::WorktreeChanges {
            rev,
            exclude,
            untracked,
        } => {
            let memory = repo.clone().with_object_memory();
            let changes = worktree_changes(c, &memory, &rev, &bstrings(exclude), untracked)?;
            json(changed_files(diff::numstat(&memory, &changes)?))
        }
        Operation::WorktreePatch {
            rev,
            exclude,
            untracked,
            paths,
            context,
        } => {
            let memory = repo.clone().with_object_memory();
            let changes = worktree_changes(c, &memory, &rev, &bstrings(exclude), untracked)?;
            json(Bytes::from(diff::patch(
                &memory,
                &changes,
                paths.map(bstrings).as_deref(),
                context,
            )?))
        }
        Operation::WorktreeTree { seed, exclude } => {
            let seed = seed
                .map(|s| checkout::tree_of(repo, s.as_bstr()))
                .transpose()?;
            json(hex(status::worktree_tree(
                repo,
                root,
                &c.options,
                status::Seed::Tree(seed),
                &bstrings(exclude),
                true,
            )?))
        }
        Operation::ChainCommit {
            ref_name,
            message,
            fallback,
            exclude,
        } => {
            let fallback = fallback
                .map(|f| read::resolve_commit(repo, f.as_bstr()))
                .transpose()?;
            let made = write::chain_commit(
                repo,
                root,
                &c.options,
                ref_name.as_bstr(),
                message.as_bstr(),
                fallback,
                &bstrings(exclude),
            )?;
            json(made.map(|(sha, tree)| protocol::ChainCommit {
                sha: hex(sha),
                tree: hex(tree),
            }))
        }
        Operation::CommitTree {
            tree_rev,
            parents,
            message,
            author,
            committer,
        } => {
            let tree = checkout::tree_of(repo, tree_rev.as_bstr())?;
            let parents: Vec<ObjectId> = parents
                .iter()
                .map(|p| read::resolve_commit(repo, p.as_bstr()))
                .collect::<Result<_>>()?;
            json(hex(write::commit_tree(
                repo,
                tree,
                &parents,
                message.as_bstr(),
                sig(author).as_ref(),
                sig(committer).as_ref(),
            )?))
        }
        Operation::UpdateRef {
            ref_name,
            new,
            expected,
            message,
        } => json(write::update_ref(
            repo,
            ref_name.as_bstr(),
            new.as_bstr(),
            expected.as_ref().map(Bytes::as_bstr),
            message.as_bstr(),
        )?),
        Operation::UpdateRefs { edits, message } => {
            let edits: Vec<_> = edits
                .into_iter()
                .map(|e| {
                    (
                        BString::from(e.name.0),
                        e.new.map(|n| BString::from(n.0)),
                        e.expected,
                    )
                })
                .collect();
            json(write::update_refs(repo, &edits, message.as_bstr())?)
        }
        Operation::DeleteRef { ref_name } => json(write::delete_ref(repo, ref_name.as_bstr())?),
        Operation::MergeTree { ours, theirs, base } => {
            let (tree, conflicted, paths, notes) = merge::merge_tree(
                repo,
                ours.as_bstr(),
                theirs.as_bstr(),
                base.as_ref().map(Bytes::as_bstr),
            )?;
            json(protocol::MergedTree {
                tree: hex(tree),
                conflicted,
                paths: bytes_list(paths),
                notes: bytes_list(notes),
            })
        }
        Operation::Commit {
            ref_name,
            message,
            tree_rev,
            parents,
            expected,
        } => {
            let tree = diff::commit_tree(repo, tree_rev.as_bstr())?;
            let parents: Vec<ObjectId> = parents
                .iter()
                .map(|p| read::resolve_commit(repo, p.as_bstr()))
                .collect::<Result<_>>()?;
            let expected = if expected.is_empty() {
                None
            } else {
                Some(oid(repo, &expected)?)
            };
            json(hex(write::commit_and_move(
                repo,
                ref_name.as_bstr(),
                message.as_bstr(),
                tree,
                &parents,
                expected,
                (None, None),
            )?))
        }
        Operation::CheckoutDetached { rev } => json(switch::checkout_detached(
            repo,
            &c.options,
            root,
            rev.as_bstr(),
        )?),
        Operation::SwitchBranch { name } => json(switch::switch_branch(
            repo,
            &c.options,
            root,
            name.as_bstr(),
        )?),
        Operation::CreateBranch { name, start_point } => json(switch::create_branch(
            repo,
            &c.options,
            root,
            name.as_bstr(),
            start_point.as_ref().map(Bytes::as_bstr),
        )?),
        Operation::SyncWorktree { from_rev, to_rev } => json(checkout::sync_worktree(
            repo,
            &c.options,
            root,
            from_rev.as_bstr(),
            to_rev.as_bstr(),
        )?),
        Operation::RestoreChildTrees { end, index_rev } => json(checkout::restore_child_trees(
            repo,
            &c.options,
            root,
            end.as_bstr(),
            index_rev.as_ref().map(Bytes::as_bstr),
        )?),
        Operation::RestoreWorktreeFile { rel } => {
            json(checkout::restore_worktree_file(repo, root, rel.as_bstr())?)
        }
        Operation::StagePaths { paths } => json(stage::add_to_index(
            repo,
            root,
            &c.options,
            &bstrings(paths),
            &[],
            &[],
        )?),
        Operation::AddToIndex {
            specs,
            exclude,
            flags,
        } => json(stage::add_to_index(
            repo,
            root,
            &c.options,
            &bstrings(specs),
            &bstrings(exclude),
            &flags,
        )?),
        Operation::UnstagePaths { paths } => json(stage::unstage_paths(repo, &bstrings(paths))?),
        Operation::CommitIndex {
            message,
            author,
            committer,
        } => json(hex(stage::commit_index(
            repo,
            message.as_bstr(),
            (sig(author), sig(committer)),
        )?)),
        Operation::CommitPaths {
            message,
            paths,
            author,
            committer,
        } => json(hex(stage::commit_paths(
            repo,
            root,
            &c.options,
            message.as_bstr(),
            &bstrings(paths),
            (sig(author), sig(committer)),
        )?)),
        Operation::TreeWithWorktreePaths { tree, paths } => {
            json(hex(stage::tree_with_worktree_paths(
                repo,
                root,
                &c.options,
                tree.as_bstr(),
                &bstrings(paths),
            )?))
        }
        Operation::BringForward { old, new } => json(bytes_list(forward::bring_forward(
            repo,
            &c.options,
            root,
            old.as_bstr(),
            new.as_bstr(),
        )?)),
        Operation::DiffStat { base, head, paths } => {
            let changes = changes_between(c, &base, &head, true)?;
            let kept: Vec<diff::Change> = match paths.map(bstrings) {
                Some(paths) => changes
                    .into_iter()
                    .filter(|ch| paths.iter().any(|p| ch.path == *p || ch.old_path == *p))
                    .collect(),
                None => changes,
            };
            json(stat::diff_stat(repo, &kept)?)
        }
        Operation::SubmoduleStatus { rel } => {
            let (rows, links) = status::submodule_status(root, &c.options, rel.as_bstr())?;
            json(protocol::SubmoduleStatus {
                rows: status_rows(rows),
                gitlinks: bytes_list(links),
            })
        }
        Operation::TreeWithPathsFrom { tree, rev, paths } => json(hex(
            stage::tree_with_paths_from(repo, tree.as_bstr(), rev.as_bstr(), &bstrings(paths))?,
        )),
        Operation::IndexTree => json(hex(stage::index_tree(repo)?)),
        Operation::FetchLocal {
            source,
            refspecs,
            update_head_ok,
        } => {
            let rows = fetch::fetch_local(
                repo,
                &c.options,
                &source.into_path(),
                &bstrings(refspecs),
                update_head_ok,
            )?;
            json(
                rows.into_iter()
                    .map(|(name, oid)| protocol::NamedId {
                        name: name.into(),
                        oid,
                    })
                    .collect::<Vec<_>>(),
            )
        }
        Operation::SourceRefs { source, prefix } => {
            let rows = fetch::source_refs(&c.options, &source.into_path(), prefix.as_bstr())?;
            json(
                rows.into_iter()
                    .map(|(name, oid)| protocol::NamedId {
                        name: name.into(),
                        oid,
                    })
                    .collect::<Vec<_>>(),
            )
        }
        Operation::ListRemotes => json(
            fetch::list_remotes(repo)?
                .into_iter()
                .map(|(name, url)| protocol::Remote {
                    name: name.into(),
                    url: url.into(),
                })
                .collect::<Vec<_>>(),
        ),
        Operation::ListWorktrees => json(
            worktree::list(repo)?
                .into_iter()
                .map(|r| protocol::Worktree {
                    path: Bytes::from_path(&r.path),
                    sha: r.head.map(hex),
                    branch: r.branch.map(|b| b.as_bstr().to_owned().into()),
                    locked: r.locked,
                })
                .collect::<Vec<_>>(),
        ),
        Operation::AddWorktree { dest, sha } => json(worktree::add(
            repo,
            &c.options,
            &dest.into_path(),
            sha.as_bytes().as_bstr(),
        )?),
        Operation::RemoveWorktree { dest } => json(worktree::remove(repo, &dest.into_path())?),
        Operation::DeleteBranchIfMerged { branch } => {
            json(branch::delete(repo, branch.as_bstr(), false)?)
        }
        Operation::ForceDeleteBranch { branch } => {
            json(branch::delete(repo, branch.as_bstr(), true)?)
        }
        Operation::VerifyObjects { tips } => {
            let ids = tips
                .iter()
                .map(|t| read::resolve(repo, t.as_bstr()))
                .collect::<Result<Vec<_>>>()?;
            json(objects::verify_reachable(repo, &ids)?)
        }
        Operation::Gitlinks { specs } => json(bytes_list(stage::gitlinks(repo, &bstrings(specs))?)),
    }
}

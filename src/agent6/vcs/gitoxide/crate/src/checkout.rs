//! Two-way checkout: git's `read-tree -m -u <from> <to>` over a given index (git's
//! twoway_merge), and the operations that move only the working tree and the index.
//!
//! Every path of `from`, `to` and the index is checked first; then files are removed, then
//! written, and the caller writes the resulting index. A refusal changes nothing. A file is
//! compared by its content hash, never by the index's stat data or flags, and content goes
//! through gix's filter pipeline (built-in conversions only, at reduced trust). Left out:
//! sparse checkout and submodule checkouts (a gitlink's directory is made, never filled).
//!
//! Gap: gitoxide has no two-way checkout (gix checks out a whole index only); this module goes when it has one (GAPS.md).

use std::collections::{BTreeMap, HashSet};
use std::io::Write;
use std::ops::Bound;
use std::os::unix::ffi::OsStrExt;
use std::os::unix::fs::{OpenOptionsExt, PermissionsExt};
use std::path::Path;

use gix::ObjectId;
use gix::bstr::{BStr, BString, ByteSlice};
use gix::index::entry::{Flags, Mode, Stat};

use crate::error::{Error, OrFail, Result, from_any};
use crate::open::{self, OpenOptions};
use crate::stage;

/// One entry's content: its mode and object id.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Side {
    pub mode: Mode,
    pub id: ObjectId,
}

impl Side {
    pub fn of(entry: &gix::index::Entry) -> Side {
        Side {
            mode: entry.mode,
            id: entry.id,
        }
    }
}

pub fn os_path(path: &BStr) -> &Path {
    Path::new(std::ffi::OsStr::from_bytes(path))
}

/// Refuse a path gix-validate rejects: `..`, a `.git` component (its NTFS and HFS+ spellings
/// too), an absolute or empty part. A name Windows forbids (`:`, a control character) is a
/// valid file name here, as git's `verify_path` has it off Windows.
pub fn validate_path(path: &BStr, mode: Mode) -> Result<()> {
    let parts: Vec<&[u8]> = path.split(|b| *b == b'/').collect();
    let options = gix::validate::path::component::Options {
        protect_windows: false,
        ..Default::default()
    };
    for (i, part) in parts.iter().enumerate() {
        let link = (i + 1 == parts.len() && mode == Mode::SYMLINK)
            .then_some(gix::validate::path::component::Mode::Symlink);
        gix::validate::path::component(part.as_bstr(), link, options)
            .map_err(|e| Error::refused(format!("invalid path '{path}': {e}")))?;
    }
    Ok(())
}

/// Refuse a set of paths that holds both `a` and `a/...`.
pub fn refuse_file_and_dir<'a>(paths: impl Iterator<Item = &'a BStr> + Clone) -> Result<()> {
    let all: HashSet<&[u8]> = paths.clone().map(|p| p.as_bytes()).collect();
    for path in paths {
        for (i, b) in path.iter().enumerate() {
            if *b == b'/' && all.contains(&path[..i].as_bytes()) {
                return Err(Error::refused(format!(
                    "'{}' is both a file and a directory",
                    path[..i].as_bstr()
                )));
            }
        }
    }
    Ok(())
}

/// A tree's entries by path; a path git would refuse to check out is a refusal.
pub fn flatten(repo: &gix::Repository, tree: ObjectId) -> Result<BTreeMap<BString, Side>> {
    use gix::objs::tree::EntryKind;
    let mut recorder = gix::traverse::tree::Recorder::default();
    repo.find_tree(tree)
        .or_fail()?
        .traverse()
        .breadthfirst(&mut recorder)
        .or_fail()?;
    let mut out = BTreeMap::new();
    for entry in recorder.records {
        let mode = match entry.mode.kind() {
            EntryKind::Tree => continue,
            EntryKind::Blob => Mode::FILE,
            EntryKind::BlobExecutable => Mode::FILE_EXECUTABLE,
            EntryKind::Link => Mode::SYMLINK,
            EntryKind::Commit => Mode::COMMIT,
        };
        validate_path(entry.filepath.as_bstr(), mode)?;
        if out
            .insert(
                entry.filepath.clone(),
                Side {
                    mode,
                    id: entry.oid,
                },
            )
            .is_some()
        {
            return Err(Error::refused(format!(
                "tree {tree} names '{}' twice",
                entry.filepath
            )));
        }
    }
    refuse_file_and_dir(out.keys().map(|p| p.as_bstr()))?;
    Ok(out)
}

/// The tree a tree-ish names; NoAnswer where git's `rev-parse <spec>^{tree}` would fail.
pub fn tree_of(repo: &gix::Repository, spec: &BStr) -> Result<ObjectId> {
    let id = repo
        .rev_parse_single(spec)
        .map_err(|e| Error::no_answer(format!("{spec}: {e}")))?;
    let tree = id
        .object()
        .or_fail()?
        .peel_to_tree()
        .map_err(|e| Error::no_answer(format!("{spec}: {e}")))?;
    Ok(tree.id)
}

/// A commit's tree.
pub fn commit_tree(repo: &gix::Repository, commit: ObjectId) -> Result<ObjectId> {
    Ok(repo
        .find_commit(commit)
        .or_fail()?
        .tree_id()
        .or_fail()?
        .detach())
}

/// git refuses to merge into an index with conflicts.
pub fn refuse_unmerged(index: &gix::index::State) -> Result<()> {
    match index.entries().iter().find(|e| e.stage_raw() != 0) {
        Some(e) => Err(Error::failed(format!(
            "you need to resolve your current index first ('{}' is unmerged)",
            e.path(index)
        ))),
        None => Ok(()),
    }
}

/// What the working tree holds at a path, from `lstat`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Found {
    Absent,
    /// A leading component is not a directory.
    NotADir,
    Dir,
    Link,
    File {
        exec: bool,
    },
    /// A fifo, socket or device: never read.
    Other,
}

/// The working tree as the checks read it: content hashed, ignore rules from the worktree.
struct Disk<'r> {
    repo: &'r gix::Repository,
    options: &'r OpenOptions,
    root: &'r Path,
    index: &'r gix::index::State,
    pipeline: gix::filter::Pipeline<'r>,
    excludes: gix::AttributeStack<'r>,
    executable_bit: bool,
}

impl<'r> Disk<'r> {
    fn new(
        repo: &'r gix::Repository,
        options: &'r OpenOptions,
        root: &'r Path,
        index: &'r gix::index::State,
        executable_bit: bool,
    ) -> Result<Self> {
        let (pipeline, _) = repo.filter_pipeline(None).or_fail()?;
        let excludes = open::excludes(repo, options, index)?;
        Ok(Disk {
            repo,
            options,
            root,
            index,
            pipeline,
            excludes,
            executable_bit,
        })
    }

    fn found(&self, rela: &BStr) -> Result<Found> {
        match self.root.join(os_path(rela)).symlink_metadata() {
            Ok(m) if m.is_dir() => Ok(Found::Dir),
            Ok(m) if m.file_type().is_symlink() => Ok(Found::Link),
            Ok(m) if m.is_file() => Ok(Found::File {
                exec: m.permissions().mode() & 0o100 != 0,
            }),
            Ok(_) => Ok(Found::Other),
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(Found::Absent),
            Err(e) if e.kind() == std::io::ErrorKind::NotADirectory => Ok(Found::NotADir),
            Err(e) => Err(from_any(e)),
        }
    }

    /// Whether the path holds `side` exactly: kind, executable bit and content hash.
    fn holds(&mut self, rela: &BStr, side: Side) -> Result<bool> {
        let path = self.root.join(os_path(rela));
        match (self.found(rela)?, side.mode) {
            (Found::Link, Mode::SYMLINK) => {
                let target = std::fs::read_link(&path).or_fail()?;
                Ok(hash_blob(self.repo, target.as_os_str().as_bytes())? == side.id)
            }
            (Found::File { exec }, Mode::FILE | Mode::FILE_EXECUTABLE) => {
                if self.executable_bit && exec != (side.mode == Mode::FILE_EXECUTABLE) {
                    return Ok(false);
                }
                let file = open_no_follow(&path)?;
                Ok(file_blob(
                    self.repo,
                    &mut self.pipeline,
                    self.index,
                    file,
                    rela,
                    |_| false,
                )? == side.id)
            }
            _ => Ok(false),
        }
    }

    /// git's verify_uptodate: the file still holds the index entry, or is gone; a gitlink
    /// always passes, as git does without submodule recursion.
    fn up_to_date(&mut self, rela: &BStr, side: Side) -> Result<bool> {
        if side.mode == Mode::COMMIT {
            return Ok(true);
        }
        match self.found(rela)? {
            Found::Absent => Ok(true),
            Found::NotADir => Ok(false),
            _ => self.holds(rela, side),
        }
    }

    fn ignored(&mut self, rela: &BStr, is_dir: bool) -> Result<bool> {
        let mode = if is_dir { Mode::DIR } else { Mode::FILE };
        Ok(self
            .excludes
            .at_entry(rela, Some(mode))
            .or_fail()?
            .is_excluded())
    }

    /// Whether the directory holds an untracked file that is not ignored.
    fn untracked_inside(&self, rela: &BStr) -> Result<bool> {
        let options = self
            .repo
            .dirwalk_options()
            .or_fail()?
            .emit_untracked(gix::dir::walk::EmissionMode::CollapseDirectory)
            .emit_ignored(None)
            .recurse_repositories(false);
        let mut spec = BString::from(":(top,literal)");
        spec.extend_from_slice(rela);
        let mut collect = gix::dir::walk::delegate::Collect::default();
        open::dirwalk(
            self.repo,
            self.options,
            self.index,
            &[spec],
            options,
            &mut collect,
        )?;
        Ok(collect
            .into_entries_by_path()
            .iter()
            .any(|(e, _)| e.status == gix::dir::entry::Status::Untracked))
    }
}

/// Whether a leading component of `rela` is a link: git reads nothing beyond one.
pub fn under_link(root: &Path, rela: &BStr) -> bool {
    let mut at = root.to_path_buf();
    let parts: Vec<&[u8]> = rela.split(|b| *b == b'/').collect();
    for part in &parts[..parts.len().saturating_sub(1)] {
        at.push(os_path(part.as_bstr()));
        if at
            .symlink_metadata()
            .is_ok_and(|m| m.file_type().is_symlink())
        {
            return true;
        }
    }
    false
}

/// The paths whose working-tree file does not hold its entry, compared by kind, executable bit
/// and content hash (`None`: lacking when anything stands there). A path under a link, or one
/// git refuses to check out, lacks its entry.
pub fn lacking(
    repo: &gix::Repository,
    options: &OpenOptions,
    root: &Path,
    index: &gix::index::State,
    entries: &BTreeMap<BString, Option<Side>>,
) -> Result<HashSet<BString>> {
    let executable_bit = repo
        .checkout_options(Default::default())
        .or_fail()?
        .fs
        .executable_bit;
    let mut disk = Disk::new(repo, options, root, index, executable_bit)?;
    let mut out = HashSet::new();
    for (path, side) in entries {
        let holds = match side {
            None => root
                .join(os_path(path.as_bstr()))
                .symlink_metadata()
                .is_err(),
            Some(side) => {
                validate_path(path.as_bstr(), side.mode).is_ok()
                    && !under_link(root, path.as_bstr())
                    && disk.holds(path.as_bstr(), *side)?
            }
        };
        if !holds {
            out.insert(path.clone());
        }
    }
    Ok(out)
}

/// Open a file for reading without following a link at its last component.
pub fn open_no_follow(path: &Path) -> Result<std::fs::File> {
    let file = std::fs::OpenOptions::new()
        .read(true)
        .custom_flags(libc::O_NOFOLLOW | libc::O_NONBLOCK)
        .open(path);
    file.map_err(|e| Error::failed(format!("cannot open {}: {e}", path.display())))
}

pub fn hash_blob(repo: &gix::Repository, data: &[u8]) -> Result<ObjectId> {
    gix::objs::compute_hash(repo.object_hash(), gix::objs::Kind::Blob, data).or_fail()
}

/// The blob id of `file`, the working-tree file at `rela`, as git stores it; the blob is also
/// written to the store when `write` returns true for its id. A file no filter changes is
/// hashed and written as a stream, so its size never sets an allocation.
pub fn file_blob(
    repo: &gix::Repository,
    pipeline: &mut gix::filter::Pipeline<'_>,
    index: &gix::index::State,
    file: std::fs::File,
    rela: &BStr,
    write: impl FnOnce(ObjectId) -> bool,
) -> Result<ObjectId> {
    use gix::filter::plumbing::pipeline::convert::ToGitOutcome;
    use gix::objs::Write as _;
    use std::io::{Read, Seek};
    let size = file.metadata().or_fail()?.len();
    let mut output = Vec::new();
    let data: &[u8] = match pipeline
        .convert_to_git(file, os_path(rela), index)
        .or_fail()?
    {
        ToGitOutcome::Unchanged(mut file) => {
            let interrupt = std::sync::atomic::AtomicBool::new(false);
            let kind = gix::objs::Kind::Blob;
            let id = gix::objs::compute_stream_hash(
                repo.object_hash(),
                kind,
                &mut file,
                size,
                &mut gix::progress::Discard,
                &interrupt,
            )
            .or_fail()?;
            if write(id) {
                file.rewind().or_fail()?;
                let written = repo
                    .objects
                    .write_stream(
                        kind,
                        size,
                        &mut Exactly {
                            inner: file,
                            left: size,
                        },
                    )
                    .or_fail()?;
                if written != id {
                    return Err(Error::failed(format!(
                        "{rela}: the file changed while it was read"
                    )));
                }
            }
            return Ok(id);
        }
        ToGitOutcome::Buffer(buf) => buf,
        ToGitOutcome::Process(mut read) => {
            read.read_to_end(&mut output).or_fail()?;
            &output
        }
    };
    let id = hash_blob(repo, data)?;
    if write(id) {
        repo.write_blob(data).or_fail()?;
    }
    Ok(id)
}

/// Exactly `left` bytes of `inner`, failing if it ends sooner: the object's header names the size.
struct Exactly<R> {
    inner: R,
    left: u64,
}

impl<R: std::io::Read> std::io::Read for Exactly<R> {
    fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
        let want = buf
            .len()
            .min(usize::try_from(self.left).unwrap_or(usize::MAX));
        if want == 0 {
            return Ok(0);
        }
        let n = self.inner.read(&mut buf[..want])?;
        if n == 0 {
            return Err(std::io::Error::new(
                std::io::ErrorKind::UnexpectedEof,
                "the file shrank while it was read",
            ));
        }
        self.left -= n as u64;
        Ok(n)
    }
}

/// What the move does at one path.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Step {
    /// The index entry and the file stay.
    Keep,
    /// The path takes `to`'s entry, and the file is written.
    Write(Side),
    /// The entry and its file go.
    Remove,
    /// No entry, before or after.
    Skip,
}

const OVERWRITTEN: &str = "Your local changes to the following files would be overwritten";
const UNTRACKED_OVERWRITTEN: &str =
    "The following untracked working tree files would be overwritten";
const UNTRACKED_REMOVED: &str = "The following untracked working tree files would be removed";
const LOSE_UNTRACKED: &str =
    "Updating the following directories would lose untracked files in them";

/// The paths each refusal names, grouped by reason as git prints them.
#[derive(Default)]
struct Refusals(BTreeMap<&'static str, Vec<String>>);

impl Refusals {
    fn add(&mut self, reason: &'static str, path: &BStr) {
        self.0.entry(reason).or_default().push(path.to_string());
    }

    fn into_result(self) -> Result<()> {
        if self.0.is_empty() {
            return Ok(());
        }
        let parts: Vec<String> = self
            .0
            .into_iter()
            .map(|(reason, paths)| format!("{reason}: {}", paths.join(", ")))
            .collect();
        Err(Error::failed(parts.join("; ")))
    }
}

type Plan = BTreeMap<BString, (Option<usize>, Step)>;

/// Each path's step by git's twoway_merge; the checks that need the full plan come after.
fn decide(
    disk: &mut Disk,
    from: &BTreeMap<BString, Side>,
    to: &BTreeMap<BString, Side>,
    refusals: &mut Refusals,
) -> Result<(Plan, Vec<(BString, &'static str)>)> {
    let index = disk.index;
    // Per path: `from`'s entry, `to`'s entry and the index entry's position.
    type Entries = (Option<Side>, Option<Side>, Option<usize>);
    let mut paths: BTreeMap<BString, Entries> = BTreeMap::new();
    for (path, side) in from {
        paths.entry(path.clone()).or_default().0 = Some(*side);
    }
    for (path, side) in to {
        paths.entry(path.clone()).or_default().1 = Some(*side);
    }
    for (i, entry) in index.entries().iter().enumerate() {
        paths.entry(entry.path(index).to_owned()).or_default().2 = Some(i);
    }
    let mut plan = Plan::new();
    let mut absent = Vec::new();
    for (path, (o, n, at)) in paths {
        let c = at.map(|i| Side::of(&index.entries()[i]));
        let step = match (o, n, c) {
            // Unchanged between the trees, or the index already holds `to`'s entry.
            (None, None, Some(_)) => Step::Keep,
            (_, Some(n), Some(c)) if n == c => Step::Keep,
            (Some(o), Some(n), Some(_)) if o == n => Step::Keep,
            (Some(o), None, Some(c)) if o == c => {
                if disk.up_to_date(path.as_bstr(), c)? {
                    Step::Remove
                } else {
                    refusals.add(OVERWRITTEN, path.as_bstr());
                    Step::Keep
                }
            }
            (Some(o), Some(n), Some(c)) if o == c => {
                if disk.up_to_date(path.as_bstr(), c)? {
                    Step::Write(n)
                } else {
                    refusals.add(OVERWRITTEN, path.as_bstr());
                    Step::Keep
                }
            }
            (_, _, Some(_)) => {
                refusals.add(OVERWRITTEN, path.as_bstr());
                Step::Keep
            }
            // A staged deletion of a path the move leaves alone carries over.
            (Some(o), Some(n), None) if o == n => Step::Skip,
            (Some(_), Some(_), None) => {
                refusals.add(OVERWRITTEN, path.as_bstr());
                Step::Skip
            }
            (None, Some(n), None) => {
                absent.push((path.clone(), UNTRACKED_OVERWRITTEN));
                Step::Write(n)
            }
            (Some(_), None, None) => {
                absent.push((path.clone(), UNTRACKED_REMOVED));
                Step::Skip
            }
            (None, None, None) => Step::Skip,
        };
        plan.insert(path, (at, step));
    }
    Ok((plan, absent))
}

/// git's verify_absent: nothing untracked may be lost at a path the move adds or deletes.
fn check_absent(
    disk: &mut Disk,
    plan: &mut Plan,
    removed: &HashSet<BString>,
    path: &BStr,
    reason: &'static str,
    refusals: &mut Refusals,
) -> Result<()> {
    // A leading component that is not a directory is checked in place of the path.
    for (i, b) in path.iter().enumerate() {
        if *b != b'/' {
            continue;
        }
        let lead = path[..i].as_bstr();
        match disk.found(lead)? {
            Found::Dir => continue,
            Found::Absent | Found::NotADir => return Ok(()),
            _ => {
                if !removed.contains(lead) && !disk.ignored(lead, false)? {
                    refusals.add(reason, lead);
                }
                return Ok(());
            }
        }
    }
    let step = plan.get(path).map(|(_, s)| *s).unwrap_or(Step::Skip);
    match disk.found(path)? {
        Found::Absent | Found::NotADir => {}
        Found::Dir => {
            if disk.ignored(path, true)? || matches!(step, Step::Write(n) if n.mode == Mode::COMMIT)
            {
                return Ok(());
            }
            // Tracked files inside go with the directory, if they still hold what the index records.
            let mut prefix = path.to_owned();
            prefix.push(b'/');
            let inside: Vec<(BString, usize)> = plan
                .range::<BString, _>((Bound::Excluded(&prefix), Bound::Unbounded))
                .take_while(|(p, _)| p.starts_with(&prefix))
                .filter_map(|(p, (at, s))| (*s == Step::Keep).then_some((p.clone(), (*at)?)))
                .collect();
            for (p, at) in inside {
                let side = Side::of(&disk.index.entries()[at]);
                if disk.up_to_date(p.as_bstr(), side)? {
                    plan.insert(p, (Some(at), Step::Remove));
                } else {
                    refusals.add(OVERWRITTEN, p.as_bstr());
                }
            }
            if disk.untracked_inside(path)? {
                refusals.add(LOSE_UNTRACKED, path);
            }
        }
        _ => {
            if disk.ignored(path, false)? {
                return Ok(());
            }
            // git refuses an untracked file in the way even when it holds the same content.
            refusals.add(reason, path);
        }
    }
    Ok(())
}

/// Writes entries into the working tree: leading directories made, whatever stands at the
/// path replaced, file content through the filter pipeline.
pub struct Writer<'r> {
    repo: &'r gix::Repository,
    stack: gix::worktree::Stack,
    filters: gix::filter::plumbing::Pipeline,
    symlinks: bool,
}

impl<'r> Writer<'r> {
    /// A writer whose attributes come from `index` first, then the worktree, as git checks out.
    pub fn new(repo: &'r gix::Repository, root: &Path, index: &gix::index::State) -> Result<Self> {
        use gix::worktree::stack::state::attributes::Source;
        let options = repo
            .checkout_options(Source::IdMappingThenWorktree)
            .or_fail()?;
        let state =
            gix::worktree::stack::State::for_checkout(true, options.validate, options.attributes);
        let stack = gix::worktree::Stack::from_state_and_ignore_case(
            root,
            options.fs.ignore_case,
            state,
            index,
            index.path_backing(),
        );
        Ok(Writer {
            repo,
            stack,
            filters: options.filters,
            symlinks: options.fs.symlink,
        })
    }

    /// Write one entry and return the stat data of what was written.
    pub fn write(&mut self, rela: &BStr, side: Side) -> Result<Stat> {
        use gix::filter::plumbing::driver::apply::{Delay, MaybeDelayed};
        use gix::filter::plumbing::pipeline::convert::{ToWorktreeOutcome, to_worktree};
        validate_path(rela, side.mode)?;
        let Writer {
            repo,
            stack,
            filters,
            symlinks,
        } = self;
        // For a gitlink this makes the directory itself and leaves an existing one alone.
        let platform = stack
            .at_entry(rela, Some(side.mode), &repo.objects)
            .or_fail()?;
        let dest = platform.path().to_owned();
        if side.mode != Mode::COMMIT {
            clear(&dest)?;
            let blob = repo.find_blob(side.id).or_fail()?;
            if side.mode == Mode::SYMLINK && *symlinks {
                std::os::unix::fs::symlink(os_path(blob.data.as_bstr()), &dest).or_fail()?;
            } else {
                let perm = if side.mode == Mode::FILE_EXECUTABLE {
                    0o777
                } else {
                    0o666
                };
                let mut file = std::fs::OpenOptions::new()
                    .write(true)
                    .create_new(true)
                    .mode(perm)
                    .open(&dest)
                    .or_fail()?;
                if side.mode == Mode::SYMLINK {
                    file.write_all(&blob.data).or_fail()?;
                } else {
                    let options = to_worktree::Options {
                        can_delay: Delay::Forbid,
                        ..Default::default()
                    };
                    let mut attributes = |_: &BStr, out: &mut gix::attrs::search::Outcome| {
                        platform.matching_attributes(out);
                    };
                    match filters
                        .convert_to_worktree(&blob.data, rela, &mut attributes, options)
                        .or_fail()?
                    {
                        ToWorktreeOutcome::Unchanged(bytes) | ToWorktreeOutcome::Buffer(bytes) => {
                            file.write_all(bytes).or_fail()?
                        }
                        ToWorktreeOutcome::Process(MaybeDelayed::Immediate(mut read)) => {
                            std::io::copy(&mut read, &mut file).or_fail()?;
                        }
                        ToWorktreeOutcome::Process(MaybeDelayed::Delayed(_)) => {
                            return Err(Error::failed(format!(
                                "{rela}: a filter delayed its output"
                            )));
                        }
                    }
                }
            }
        }
        let meta = gix::index::fs::Metadata::from_path_no_follow(&dest).or_fail()?;
        Stat::from_fs(&meta).or_fail()
    }
}

/// Remove whatever stands at `path`; a link is removed, never followed.
fn clear(path: &Path) -> Result<()> {
    match path.symlink_metadata() {
        Ok(m) if m.is_dir() => std::fs::remove_dir_all(path).or_fail(),
        Ok(_) => std::fs::remove_file(path).or_fail(),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(()),
        Err(e) => Err(from_any(e)),
    }
}

/// git's unlink_entry: remove the file (rmdir for a gitlink), then each parent it emptied.
/// Nothing is removed under a leading component that is a link or missing.
fn remove_path(root: &Path, rela: &BStr, mode: Mode) -> Result<()> {
    let mut path = root.to_path_buf();
    let parts: Vec<&[u8]> = rela.split(|b| *b == b'/').collect();
    for part in &parts[..parts.len() - 1] {
        path.push(os_path(part.as_bstr()));
        if !path.symlink_metadata().is_ok_and(|m| m.is_dir()) {
            return Ok(());
        }
    }
    path.push(os_path(parts[parts.len() - 1].as_bstr()));
    let gone = if mode == Mode::COMMIT {
        std::fs::remove_dir(&path)
    } else {
        std::fs::remove_file(&path)
    };
    match gone {
        Ok(()) => {}
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
        // A populated submodule stays, as git leaves it.
        Err(_) if mode == Mode::COMMIT => return Ok(()),
        Err(e) => return Err(from_any(e)),
    }
    let mut dir = path.parent();
    while let Some(d) = dir.filter(|d| *d != root) {
        if std::fs::remove_dir(d).is_err() {
            break;
        }
        dir = d.parent();
    }
    Ok(())
}

/// Move `index` and the working tree from tree `from` to tree `to`, as git's
/// `read-tree -m -u <from> <to>` does; returns the new index, with fresh stat data for every
/// file written. Nothing changes when git would refuse.
pub fn two_way(
    repo: &gix::Repository,
    options: &OpenOptions,
    root: &Path,
    from: ObjectId,
    to: ObjectId,
    index: &gix::index::State,
) -> Result<gix::index::State> {
    two_way_checked(repo, options, root, from, to, index)?.apply(repo, root, index)
}

/// A checked two-way move, not yet applied: every refusal is already raised.
pub struct Move {
    plan: Plan,
    out: gix::index::State,
    writes: Vec<(usize, BString, Side)>,
}

/// The checks of [`two_way`], with nothing written: a refusal comes back as an error.
pub fn two_way_checked(
    repo: &gix::Repository,
    options: &OpenOptions,
    root: &Path,
    from: ObjectId,
    to: ObjectId,
    index: &gix::index::State,
) -> Result<Move> {
    refuse_unmerged(index)?;
    if index.is_sparse() {
        return Err(Error::failed("a sparse index is not supported"));
    }
    for entry in index.entries() {
        validate_path(entry.path(index), entry.mode)?;
    }
    let from_entries = flatten(repo, from)?;
    let to_entries = if to == from {
        from_entries.clone()
    } else {
        flatten(repo, to)?
    };
    let executable_bit = repo
        .checkout_options(Default::default())
        .or_fail()?
        .fs
        .executable_bit;
    let mut disk = Disk::new(repo, options, root, index, executable_bit)?;
    let mut refusals = Refusals::default();
    let (mut plan, absent) = decide(&mut disk, &from_entries, &to_entries, &mut refusals)?;
    let removed: HashSet<BString> = plan
        .iter()
        .filter(|(_, (_, s))| *s == Step::Remove)
        .map(|(p, _)| p.clone())
        .collect();
    for (path, reason) in absent {
        check_absent(
            &mut disk,
            &mut plan,
            &removed,
            path.as_bstr(),
            reason,
            &mut refusals,
        )?;
    }
    refusals.into_result()?;

    let mut out = gix::index::State::new(repo.object_hash());
    let mut writes = Vec::new();
    for (path, (at, step)) in &plan {
        match *step {
            Step::Keep => {
                let e = &index.entries()[at.expect("a kept path has an index entry")];
                out.dangerously_push_entry(e.stat, e.id, e.flags, e.mode, path.as_bstr());
            }
            Step::Write(side) => {
                writes.push((out.entries().len(), path.clone(), side));
                out.dangerously_push_entry(
                    Stat::default(),
                    side.id,
                    Flags::empty(),
                    side.mode,
                    path.as_bstr(),
                );
            }
            Step::Remove | Step::Skip => {}
        }
    }
    let paths: Vec<&BStr> = out.entries().iter().map(|e| e.path(&out)).collect();
    refuse_file_and_dir(paths.iter().copied())?;
    Ok(Move { plan, out, writes })
}

impl Move {
    /// Remove, then write, the files the checked move names; `index` is the one it was checked on.
    pub fn apply(
        self,
        repo: &gix::Repository,
        root: &Path,
        index: &gix::index::State,
    ) -> Result<gix::index::State> {
        let Move {
            plan,
            mut out,
            writes,
        } = self;
        for (path, (at, step)) in &plan {
            if *step == Step::Remove {
                let mode = index.entries()[at.expect("a removed path has an index entry")].mode;
                remove_path(root, path.as_bstr(), mode)?;
            }
        }
        let mut writer = Writer::new(repo, root, &out)?;
        for (at, path, side) in writes {
            let stat = writer.write(path.as_bstr(), side)?;
            out.entries_mut()[at].stat = stat;
        }
        out.sort_entries();
        Ok(out)
    }
}

/// HEAD's commit; None when unborn.
pub fn head_commit(repo: &gix::Repository) -> Result<Option<ObjectId>> {
    Ok(repo.head().or_fail()?.id().map(|id| id.detach()))
}

pub fn head_tree(repo: &gix::Repository) -> Result<ObjectId> {
    match head_commit(repo)? {
        Some(commit) => commit_tree(repo, commit),
        None => Ok(ObjectId::empty_tree(repo.object_hash())),
    }
}

/// Move only the working tree from `from_rev`'s tree to `to_rev`'s, through an index made from
/// `from_rev`: HEAD and the shared index stay untouched.
pub fn sync_worktree(
    repo: &gix::Repository,
    options: &OpenOptions,
    root: &Path,
    from_rev: &BStr,
    to_rev: &BStr,
) -> Result<()> {
    let from = tree_of(repo, from_rev)?;
    let to = tree_of(repo, to_rev)?;
    let index = stage::state_of(
        repo,
        &flatten(repo, from)?,
        &gix::index::State::new(repo.object_hash()),
    );
    two_way(repo, options, root, from, to, &index)?;
    Ok(())
}

/// `read-tree -m -u HEAD <end>`, then `read-tree <index_rev or HEAD>`: the working tree moves
/// from HEAD's tree to `end`'s, then the shared index takes `index_rev`'s tree. HEAD stays.
pub fn restore_child_trees(
    repo: &gix::Repository,
    options: &OpenOptions,
    root: &Path,
    end: &BStr,
    index_rev: Option<&BStr>,
) -> Result<()> {
    let head =
        head_commit(repo)?.ok_or_else(|| Error::no_answer("HEAD: the branch has no commit yet"))?;
    let head_tree = commit_tree(repo, head)?;
    let end_tree = tree_of(repo, end)?;
    let wanted = flatten(
        repo,
        index_rev
            .map(|r| tree_of(repo, r))
            .transpose()?
            .unwrap_or(head_tree),
    )?;
    let (lock, index) = stage::lock_index(repo)?;
    let moved = two_way(repo, options, root, head_tree, end_tree, &index)?;
    stage::save_index(repo, lock, stage::state_of(repo, &wanted, &moved))
}

/// `git restore --worktree -- <rel>`: each file at or under `rel` rewritten from its index entry.
pub fn restore_worktree_file(repo: &gix::Repository, root: &Path, rel: &BStr) -> Result<()> {
    let (lock, mut index) = stage::lock_index(repo)?;
    let spec = stage::Spec::new(rel);
    let mut matched = Vec::new();
    for (i, entry) in index.entries().iter().enumerate() {
        let path = entry.path(&index);
        if spec.matches(path) {
            if entry.stage_raw() != 0 {
                return Err(Error::failed(format!("path '{path}' is unmerged")));
            }
            validate_path(path, entry.mode)?;
            matched.push((i, path.to_owned(), Side::of(entry)));
        }
    }
    if matched.is_empty() {
        return Err(Error::no_answer(format!(
            "pathspec '{rel}' did not match any file(s) known to git"
        )));
    }
    let mut writer = Writer::new(repo, root, &index)?;
    for (at, path, side) in matched {
        if side.mode != Mode::COMMIT {
            let stat = writer.write(path.as_bstr(), side)?;
            index.entries_mut()[at].stat = stat;
        }
    }
    stage::save_index(repo, lock, index.into_parts().0)
}

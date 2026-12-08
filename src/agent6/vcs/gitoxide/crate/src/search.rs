//! Fixed-string search of one commit or of the working tree, bounded as agent6 reads git's
//! `git grep -F -n -H -z -I` output: at most 100 rows and 256 KiB of output, within 3 seconds.
//!
//! Gap: gitoxide has no grep; this module goes when it has one (GAPS.md).

use std::os::unix::ffi::OsStrExt;
use std::path::Path;
use std::time::{Duration, Instant};

use gix::bstr::{BStr, BString, ByteSlice};
use gix::index::entry::Mode;
use gix::objs::tree::EntryKind;

use crate::checkout::{open_no_follow, os_path};
use crate::error::{Error, OrFail, Result};
use crate::open::OpenOptions;

pub const MAX_HITS: usize = 100;
pub const MAX_BYTES: usize = 256 * 1024;
pub const TIMEOUT: Duration = Duration::from_secs(3);

/// One matching line: its path, its 1-based number and its text without the line ending.
pub type Hit = (BString, u32, BString);

/// The rows as agent6 parses git's output: each row counts its bytes as git prints it.
struct Rows {
    hits: Vec<Hit>,
    prefix: usize,
    bytes: usize,
    truncated: bool,
}

impl Rows {
    /// Record the matching lines of one file; false once a limit cuts the search.
    fn file(&mut self, path: &BStr, data: &[u8], pattern: &[u8]) -> bool {
        if crate::diff::is_binary(data) {
            return true;
        }
        for (n, line) in data.lines_with_terminator().enumerate() {
            let line = line.strip_suffix(b"\n").unwrap_or(line);
            if line.find(pattern).is_none() {
                continue;
            }
            let number = n as u32 + 1;
            self.bytes +=
                self.prefix + path.len() + 1 + number.to_string().len() + 1 + line.len() + 1;
            if self.bytes > MAX_BYTES || self.hits.len() == MAX_HITS {
                self.truncated = true;
                return false;
            }
            let text = line.strip_suffix(b"\r").unwrap_or(line);
            self.hits.push((path.to_owned(), number, text.into()));
        }
        true
    }
}

fn check_time(start: Instant) -> Result<()> {
    if start.elapsed() > TIMEOUT {
        return Err(Error::failed(format!(
            "search timed out after {}s",
            TIMEOUT.as_secs()
        )));
    }
    Ok(())
}

/// The files `git grep --untracked --exclude-standard` reads: regular files on disk that no
/// ignore rule excludes (tracked or not), outside nested repositories, sorted by path; and
/// whether a directory could not be read, which git warns about and passes over.
fn worktree_files(
    repo: &gix::Repository,
    options: &OpenOptions,
    root: &Path,
) -> Result<(Vec<BString>, bool)> {
    let index = repo.index_or_empty().or_fail()?;
    let gitlinks: std::collections::HashSet<BString> = index
        .entries()
        .iter()
        .filter(|e| e.mode == Mode::COMMIT)
        .map(|e| e.path(&index).to_owned())
        .collect();
    let mut excludes = crate::open::excludes(repo, options, &index)?;
    let mut out = Vec::new();
    let mut unread = false;
    let mut dirs = vec![BString::default()];
    while let Some(dir) = dirs.pop() {
        // The walk follows no link, so a denial here is the directory's own mode.
        let listing = match std::fs::read_dir(root.join(os_path(dir.as_bstr()))) {
            Err(e) if e.kind() == std::io::ErrorKind::PermissionDenied && !dir.is_empty() => {
                unread = true;
                continue;
            }
            listing => listing.or_fail()?,
        };
        for entry in listing {
            let entry = entry.or_fail()?;
            let name = entry.file_name();
            if name.as_bytes() == b".git" {
                continue;
            }
            let mut rela = dir.clone();
            if !rela.is_empty() {
                rela.push(b'/');
            }
            rela.extend_from_slice(name.as_bytes());
            let kind = entry.file_type().or_fail()?;
            if kind.is_dir() {
                let nested = gitlinks.contains(&rela)
                    || root
                        .join(os_path(rela.as_bstr()))
                        .join(".git")
                        .symlink_metadata()
                        .is_ok();
                if !nested
                    && !excludes
                        .at_entry(rela.as_bstr(), Some(Mode::DIR))
                        .or_fail()?
                        .is_excluded()
                {
                    dirs.push(rela);
                }
            } else if kind.is_file()
                && !excludes
                    .at_entry(rela.as_bstr(), Some(Mode::FILE))
                    .or_fail()?
                    .is_excluded()
            {
                out.push(rela);
            }
        }
    }
    out.sort();
    Ok((out, unread))
}

/// agent6's `search`: rows of `pattern` (fixed, case-sensitive) in `rev`'s tree, or in the
/// working tree when `rev` is None, binary files and files over the object limit skipped; and
/// whether a limit cut the rows.
pub fn search(
    repo: &gix::Repository,
    options: &OpenOptions,
    root: &Path,
    rev: Option<&BStr>,
    pattern: &BStr,
) -> Result<(Vec<Hit>, bool)> {
    let start = Instant::now();
    let limit = crate::open::OBJECT_LIMIT;
    let mut rows = Rows {
        hits: Vec::new(),
        prefix: rev.map_or(0, |r| r.len() + 1),
        bytes: 0,
        truncated: false,
    };
    if let Some(rev) = rev {
        let tree = repo
            .find_commit(crate::read::resolve_commit(repo, rev)?)
            .or_fail()?
            .tree()
            .or_fail()?;
        let mut recorder = gix::traverse::tree::Recorder::default();
        tree.traverse().breadthfirst(&mut recorder).or_fail()?;
        let mut files: Vec<_> = recorder
            .records
            .into_iter()
            .filter(|e| matches!(e.mode.kind(), EntryKind::Blob | EntryKind::BlobExecutable))
            .collect();
        files.sort_by(|a, b| a.filepath.cmp(&b.filepath));
        for entry in files {
            check_time(start)?;
            let Some(data) = crate::diff::blob_bytes(repo, entry.oid)? else {
                continue;
            };
            if !rows.file(entry.filepath.as_bstr(), &data, pattern) {
                break;
            }
        }
    } else {
        let (files, unread) = worktree_files(repo, options, root)?;
        rows.truncated |= unread;
        for path in files {
            check_time(start)?;
            let disk = root.join(os_path(path.as_bstr()));
            let Ok(file) = open_no_follow(&disk) else {
                continue;
            };
            if file.metadata().or_fail()?.len() > limit {
                continue;
            }
            // The limit holds for a file that grows after the check.
            let mut data = Vec::new();
            std::io::Read::read_to_end(&mut std::io::Read::take(&file, limit), &mut data)
                .or_fail()?;
            if !rows.file(path.as_bstr(), &data, pattern) {
                break;
            }
        }
    }
    check_time(start)?;
    Ok((rows.hits, rows.truncated))
}

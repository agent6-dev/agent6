// SPDX-License-Identifier: Apache-2.0
//! Open paths and enforce the filesystem rules and scopes for each job.

use std::collections::HashSet;
use std::ffi::OsStr;
use std::fmt::Display;
use std::io;
use std::os::fd::{AsFd, OwnedFd};
use std::os::unix::ffi::OsStrExt;
use std::path::{Path, PathBuf};

use landlock::{
    AccessFs, BitFlags, PathBeneath, PathFd, Ruleset, RulesetAttr, RulesetCreated,
    RulesetCreatedAttr, Scope,
};
use nix::dir::Dir;
use nix::fcntl::OFlag;
use nix::sys::stat::{fstat, Mode};

use super::plan::{self, Carve, FsRule};
use super::sources::{is_folder, open_nofollow, Sources};
use crate::{io_err, Policy};

fn create(sets: &plan::LandlockSets) -> io::Result<RulesetCreated> {
    Ruleset::default()
        .handle_access(sets.handled)
        .map_err(|e| io::Error::other(format!("handle_access: {e}")))?
        .create()
        .map_err(|e| io::Error::other(format!("create ruleset: {e}")))
}

pub fn landlock_full(policy: &Policy, sources: &Sources) -> io::Result<RulesetCreated> {
    let sets = plan::landlock_sets();
    let ruleset = create(&sets)?;
    apply(ruleset, sets.full_rules(policy), sources)
}

pub fn landlock_partial(policy: &Policy, sources: &Sources) -> io::Result<RulesetCreated> {
    let sets = plan::landlock_sets();
    let ruleset = create(&sets)?;
    let protect_set = policy.extra_protect_paths.iter().cloned().collect();
    apply(ruleset, sets.partial_rules(policy, &protect_set), sources)
}

fn grant(
    ruleset: RulesetCreated,
    handle: Option<impl AsFd>,
    access: BitFlags<AccessFs>,
    name: impl Display,
) -> io::Result<RulesetCreated> {
    let Some(handle) = handle else {
        return Ok(ruleset);
    };
    ruleset
        .add_rule(PathBeneath::new(handle, access))
        .map_err(|e| io::Error::other(format!("rule {name}: {e}")))
}

/// Grant writes on `path`, unless a protected path is at or below `real`, what it resolves to.
fn grant_write(
    ruleset: RulesetCreated,
    handle: Option<impl AsFd>,
    access: BitFlags<AccessFs>,
    path: &Path,
    real: &Path,
    protect_set: &HashSet<PathBuf>,
) -> io::Result<RulesetCreated> {
    if plan::shadows_protection(real, protect_set) {
        eprintln!(
            "agent6-jail: partial: skipping rw grant on {} (would shadow a protect_path)",
            path.display()
        );
        return Ok(ruleset);
    }
    grant(
        ruleset,
        handle,
        access,
        format_args!("rw {}", path.display()),
    )
}

fn apply(
    mut ruleset: RulesetCreated,
    rules: Vec<FsRule<'_>>,
    sources: &Sources,
) -> io::Result<RulesetCreated> {
    let named = |path: &Path| PathFd::new(path).ok();
    for rule in rules {
        ruleset = match rule {
            FsRule::Required(path, access, name) => {
                let fd = PathFd::new(path).map_err(io_err)?;
                grant(ruleset, Some(fd), access, name)
            }
            FsRule::Optional(path, access, name) => grant(ruleset, named(path), access, name),
            FsRule::OptionalWithPath(path, access, kind) => {
                let name = format_args!("{kind} {}", path.display());
                grant(ruleset, named(path), access, name)
            }
            FsRule::HostWrite(path, access, protect_set) => {
                let real = path.canonicalize().unwrap_or_else(|_| path.to_path_buf());
                grant_write(ruleset, named(path), access, path, &real, protect_set)
            }
            FsRule::Source(path, access, kind) => {
                let name = format_args!("{kind} {}", path.display());
                grant(ruleset, sources.get(path), access, name)
            }
            FsRule::SourceWrite(path, access, protect_set) => {
                let source = sources.get(path);
                grant_write(ruleset, source, access, path, path, protect_set)
            }
            FsRule::Walk(dir, access, protect_set) => {
                grant_rw_carved(ruleset, &sources[dir], dir, protect_set, access)
            }
        }?;
    }
    Ok(ruleset)
}

/// Grant writes on siblings, never on a directory containing a protected path.
/// This also denies creation and removal directly in each directory we enter.
/// A link gets no rule: the walk reaches what it leads to in the workspace on its own.
fn grant_rw_carved(
    mut ruleset: RulesetCreated,
    folder: &OwnedFd,
    dir: &Path,
    protect_set: &HashSet<PathBuf>,
    access_all: BitFlags<AccessFs>,
) -> io::Result<RulesetCreated> {
    let flags = OFlag::O_RDONLY | OFlag::O_DIRECTORY | OFlag::O_CLOEXEC;
    let mut entries = match Dir::openat(folder, ".", flags, Mode::empty()) {
        Ok(it) => it,
        Err(e) => {
            eprintln!(
                "agent6-jail: partial: no rw grants under {} (read_dir: {})",
                dir.display(),
                io::Error::from(e)
            );
            return Ok(ruleset);
        }
    };
    for entry in entries.iter().flatten() {
        let name = Path::new(OsStr::from_bytes(entry.file_name().to_bytes()));
        if matches!(name.as_os_str().as_bytes(), b"." | b"..") {
            continue;
        }
        let Ok(handle) = open_nofollow(folder, name) else {
            continue;
        };
        let path = dir.join(name);
        let found = match fstat(&handle) {
            Ok(found) => found,
            Err(e) => {
                eprintln!(
                    "agent6-jail: partial: no rw grant on {} (fstat: {})",
                    path.display(),
                    io::Error::from(e)
                );
                continue;
            }
        };
        let is_dir = || is_folder(&found);
        match plan::carve(&path, protect_set, is_dir) {
            Carve::Skip => {}
            Carve::Descend => {
                ruleset = grant_rw_carved(ruleset, &handle, &path, protect_set, access_all)?;
            }
            Carve::Grant => {
                let name = format_args!("rw {}", path.display());
                ruleset = grant(ruleset, Some(&handle), access_all, name)?;
            }
        }
    }
    Ok(ruleset)
}

/// Scope `scopes` (abstract sockets, signals) to this launcher's Landlock domain and its jobs.
/// A kernel below Landlock ABI 6 enforces none.
/// The layer is apart from the file rules, which each job applies to itself: every job shares
/// this one, so a later command can stop an earlier one's server.
/// It grants `Refer` on `/`: a layer without that rule refuses every move between folders.
pub fn scope_to_jail(scopes: BitFlags<Scope>) -> io::Result<()> {
    let ruleset = Ruleset::default()
        .handle_access(AccessFs::Refer)
        .map_err(io_err)?
        .scope(scopes)
        .map_err(io_err)?
        .create()
        .map_err(io_err)?;
    let root = PathFd::new("/").ok();
    grant(ruleset, root, AccessFs::Refer.into(), "Refer /")?
        .restrict_self()
        .map_err(io_err)?;
    Ok(())
}

pub fn restrict(ruleset: &RulesetCreated, required: bool) -> io::Result<()> {
    let status = ruleset.try_clone()?.restrict_self().map_err(io_err)?;
    if required && status.ruleset == landlock::RulesetStatus::NotEnforced {
        return Err(io::Error::other(
            "partial isolation requires Landlock; refusing to run unconfined",
        ));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use std::fs;

    use serde_json::json;

    use super::*;
    use crate::system::sources;

    /// The scope layer had no rule for `Refer`, so every move between folders failed.
    /// A hard link out of a folder with read rights only stays refused.
    #[test]
    fn the_file_rules_alone_decide_where_a_move_may_go() {
        // Flag 1 asks for the ABI (-1: no Landlock). ABI 1 refuses every move between folders.
        let null = std::ptr::null::<libc::c_void>();
        let abi = unsafe { libc::syscall(libc::SYS_landlock_create_ruleset, null, 0usize, 1u32) };
        if abi < 2 {
            return;
        }
        let base = std::env::temp_dir().join(format!("agent6-jail-moves-{}", std::process::id()));
        let (workspace, held) = (base.join("workspace"), base.join("held"));
        for folder in [&workspace.join("a"), &workspace.join("b"), &held] {
            fs::create_dir_all(folder).unwrap();
        }
        fs::write(workspace.join("a/made"), "").unwrap();
        fs::write(held.join("kept"), "").unwrap();
        let policy: Policy = serde_json::from_value(json!({
            "isolation": "partial", "cwd": workspace, "argv": [], "memory_limit_mib": 0,
            "extra_ro_paths": [held],
        }))
        .unwrap();
        let sets = plan::landlock_sets();
        let protected = HashSet::new();
        let mut rules = sets.partial_rules(&policy, &protected);
        // The write rule on /tmp would cover both folders.
        rules.retain(|rule| matches!(rule, FsRule::Source(path, ..) if path.starts_with(&base)));
        assert_eq!(rules.len(), 2, "{rules:?}");
        let sources = sources::open(&policy, false).unwrap();
        let files = apply(create(&sets).unwrap(), rules, &sources).unwrap();
        // Landlock binds the calling thread for life.
        let (moved, linked) = std::thread::scope(|scope| {
            scope
                .spawn(|| {
                    scope_to_jail(Scope::AbstractUnixSocket | Scope::Signal).unwrap();
                    restrict(&files, true).unwrap();
                    (
                        fs::rename(workspace.join("a/made"), workspace.join("b/moved")),
                        fs::hard_link(held.join("kept"), workspace.join("b/linked")),
                    )
                })
                .join()
                .unwrap()
        });
        let names: Vec<_> = fs::read_dir(workspace.join("b"))
            .unwrap()
            .map(|entry| entry.unwrap().file_name())
            .collect();
        fs::remove_dir_all(&base).unwrap();
        moved.unwrap();
        assert!(linked.is_err());
        assert_eq!(names, ["moved"]);
    }
}

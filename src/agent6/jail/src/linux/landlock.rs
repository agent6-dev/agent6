// SPDX-License-Identifier: Apache-2.0
//! Open paths and enforce the filesystem rules and scopes for each job.

use std::collections::HashSet;
use std::fmt::Display;
use std::fs;
use std::io;
use std::os::unix::fs::FileTypeExt;
use std::path::{Path, PathBuf};

use landlock::{
    AccessFs, BitFlags, PathBeneath, PathFd, Ruleset, RulesetAttr, RulesetCreated,
    RulesetCreatedAttr, Scope,
};

use super::plan::{self, Carve, FsRule};
use crate::{io_err, Policy};

fn create(sets: &plan::LandlockSets) -> io::Result<RulesetCreated> {
    Ruleset::default()
        .handle_access(sets.handled)
        .map_err(|e| io::Error::other(format!("handle_access: {e}")))?
        .create()
        .map_err(|e| io::Error::other(format!("create ruleset: {e}")))
}

pub fn landlock_full(policy: &Policy) -> io::Result<RulesetCreated> {
    let sets = plan::landlock_sets();
    let ruleset = create(&sets)?;
    apply(ruleset, sets.full_rules(policy))
}

pub fn landlock_partial(policy: &Policy) -> io::Result<RulesetCreated> {
    let sets = plan::landlock_sets();
    let ruleset = create(&sets)?;
    let protect_set: HashSet<PathBuf> = policy
        .extra_protect_paths
        .iter()
        .map(|p| p.canonicalize().unwrap_or_else(|_| p.clone()))
        .collect();
    apply(ruleset, sets.partial_rules(policy, &protect_set))
}

fn grant(
    ruleset: RulesetCreated,
    path: &Path,
    access: BitFlags<AccessFs>,
    name: impl Display,
) -> io::Result<RulesetCreated> {
    let Ok(fd) = PathFd::new(path) else {
        return Ok(ruleset);
    };
    ruleset
        .add_rule(PathBeneath::new(fd, access))
        .map_err(|e| io::Error::other(format!("rule {name}: {e}")))
}

fn apply(mut ruleset: RulesetCreated, rules: Vec<FsRule<'_>>) -> io::Result<RulesetCreated> {
    for rule in rules {
        ruleset = match rule {
            FsRule::Required(path, access, name) => {
                let fd = PathFd::new(path).map_err(io_err)?;
                ruleset
                    .add_rule(PathBeneath::new(fd, access))
                    .map_err(|e| io::Error::other(format!("rule {name}: {e}")))
            }
            FsRule::Optional(path, access, name) => grant(ruleset, path, access, name),
            FsRule::OptionalWithPath(path, access, kind) => grant(
                ruleset,
                path,
                access,
                format_args!("{kind} {}", path.display()),
            ),
            FsRule::Walk(dir, access, protect_set) => {
                grant_rw_carved(ruleset, dir, protect_set, dir, access)
            }
            FsRule::HostDevice(dev, access) => {
                let meta = fs::symlink_metadata(dev).map_err(|e| {
                    io::Error::other(format!(
                        "extra_device path {} is not present on the host: {e}",
                        dev.display()
                    ))
                })?;
                let ft = meta.file_type();
                if !(ft.is_char_device() || ft.is_block_device()) {
                    return Err(io::Error::other(format!(
                        "extra_device path {} is not a character or block device",
                        dev.display()
                    )));
                }
                grant(ruleset, dev, access, format_args!("dev {}", dev.display()))
            }
            FsRule::HostWrite(path, access, protect_set) => {
                let canon = path.canonicalize().unwrap_or_else(|_| path.to_path_buf());
                if plan::shadows_protection(&canon, protect_set) {
                    eprintln!(
                        "agent6-jail: partial: skipping rw grant on {} (would shadow a protect_path)",
                        path.display()
                    );
                    continue;
                }
                grant(ruleset, path, access, format_args!("rw {}", path.display()))
            }
        }?;
    }
    Ok(ruleset)
}

/// Grant writes on siblings, never on a directory containing a protected path.
/// This also denies creation and removal directly in each directory we enter.
fn grant_rw_carved(
    mut ruleset: RulesetCreated,
    dir: &Path,
    protect_set: &HashSet<PathBuf>,
    canon_cwd: &Path,
    access_all: BitFlags<AccessFs>,
) -> io::Result<RulesetCreated> {
    let entries = match fs::read_dir(dir) {
        Ok(it) => it,
        Err(e) => {
            eprintln!(
                "agent6-jail: partial: no rw grants under {} (read_dir: {e})",
                dir.display()
            );
            return Ok(ruleset);
        }
    };
    for entry in entries.flatten() {
        let p = entry.path();
        let canon = p.canonicalize().unwrap_or_else(|_| p.clone());
        match plan::carve(&p, &canon, canon_cwd, protect_set, || canon.is_dir()) {
            Carve::Skip => continue,
            Carve::Escape => {
                eprintln!(
                    "agent6-jail: partial: skipping rw grant on {} (resolves outside cwd to {})",
                    p.display(),
                    canon.display()
                );
            }
            Carve::Descend => {
                ruleset = grant_rw_carved(ruleset, &p, protect_set, canon_cwd, access_all)?;
            }
            Carve::Grant => {
                ruleset = grant(ruleset, &p, access_all, format_args!("rw {}", p.display()))?;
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
    grant(ruleset, Path::new("/"), AccessFs::Refer.into(), "Refer /")?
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
    use serde_json::json;

    use super::*;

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
        rules.retain(
            |rule| matches!(rule, FsRule::OptionalWithPath(path, ..) if path.starts_with(&base)),
        );
        assert_eq!(rules.len(), 2, "{rules:?}");
        let files = apply(create(&sets).unwrap(), rules).unwrap();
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

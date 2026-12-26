// SPDX-License-Identifier: Apache-2.0
//! Each path rule checked on every input up to a bound.

use std::cell::RefCell;
use std::ffi::OsStr;

use serde_json::json;

use super::super::exhaustive_tests::{ensure, every_list, every_path, rebased, Inputs};
use super::super::invariants::parsed;
use super::*;
use GrantAccess::{Read, Write};

const RW: MsFlags = MsFlags::MS_NOSUID.union(MsFlags::MS_NODEV);
const RO: MsFlags = RW.union(MsFlags::MS_RDONLY);

/// Every hidden name, given or newly resolved, and every name a grant shows it under is masked,
/// spelled without a trailing slash, and each grant name binds the source of its first entry.
#[test]
fn grant_sources_take_the_first_match_but_masks_cover_every_alias() {
    // The 7 paths of depth 2 over a and b; up to 2 hidden names, 2 grant entries and 1
    // resolved name: 1,117,656 inputs, 9.4 s in a debug build.
    const DEPTH: usize = 2;
    const HIDDEN: usize = 2;
    const ENTRIES: usize = 2;
    const RESOLVED: usize = 1;
    let names = every_path(&["a", "b"], DEPTH);
    let entries: Vec<_> = names
        .iter()
        .flat_map(|name| {
            names
                .iter()
                .map(move |source| (name.clone(), source.clone()))
        })
        .collect();
    let hidden_lists: Vec<_> = every_list(&names, HIDDEN).collect();
    let batches: Vec<_> = every_list(&names, RESOLVED).collect();
    let mut policy = parsed(json!({})).policy;
    let mut inputs = Inputs::new("extend_hidden");
    for grants in every_list(&entries, ENTRIES) {
        policy.grant_sources = grants;
        for hidden in &hidden_lists {
            for resolved in &batches {
                policy.hide_paths.clone_from(hidden);
                extend_hidden(&mut policy, resolved.clone());
                let checked = violation(&policy, hidden, resolved);
                inputs.check((&policy.grant_sources, hidden, resolved), checked);
            }
        }
    }
    inputs.finish();

    /// The policy holds the grant entries as given and the hidden names as extended.
    fn violation(policy: &Policy, given: &[PathBuf], resolved: &[PathBuf]) -> Result<(), String> {
        let entries = &policy.grant_sources;
        for name in given.iter().chain(resolved) {
            let first = entries.iter().position(|(entry, _)| entry == name);
            let want = first.map_or(name.as_path(), |i| entries[i].1.as_path());
            let source = grant_source(policy, name);
            ensure(source == want, || {
                format!("{name:?} binds {source:?}, not its first source {want:?}")
            })?;
        }
        let hidden = &policy.hide_paths;
        let mut next = given.len();
        let kept = hidden.len() >= next
            && hidden
                .iter()
                .zip(given)
                .all(|(name, want)| name.as_os_str() == want.as_os_str());
        ensure(kept, || format!("{hidden:?} does not start with {given:?}"))?;
        for real in resolved.iter().filter(|real| !given.contains(real)) {
            let at = hidden.get(next).map(|name| name.as_os_str());
            ensure(at == Some(real.as_os_str()), || {
                format!("{real:?} is not next")
            })?;
            next += 1;
        }
        let (base, added) = hidden.split_at(next);
        for name in added {
            let spelled = name.as_os_str().as_encoded_bytes();
            let slash = spelled.len() > 1 && spelled.ends_with(b"/");
            ensure(!slash, || format!("{name:?} ends with a slash"))?;
        }
        // Every name here is spelled plainly, so equal bytes mean equal paths.
        let mut aliases = Vec::new();
        for name in base {
            for (entry, source) in entries {
                if name.starts_with(source) {
                    let alias = rebased(entry, name, source.components().count());
                    if !base
                        .iter()
                        .any(|other| other.as_os_str() == alias.as_os_str())
                    {
                        aliases.push(alias);
                    }
                }
            }
        }
        let mut got: Vec<&OsStr> = added.iter().map(|name| name.as_os_str()).collect();
        let mut want: Vec<&OsStr> = aliases.iter().map(|alias| alias.as_os_str()).collect();
        got.sort_unstable();
        want.sort_unstable();
        ensure(got == want, || {
            format!("masked {got:?}, not one entry per alias {want:?}")
        })
    }
}

/// Each pass takes the grants on its side of the workspace or strictly under a mask, in pass
/// order, checks each one's first source once, at its turn, and refuses only a write under a
/// system bind outside the masks.
#[test]
fn each_grant_pass_checks_sources_in_order_before_deciding_on_system_binds() {
    // Up to 2 grants and 1 mask among the 13 paths of depth 2 over a, usr and ..; the workspace
    // /, /a or /usr; up to 1 source entry for one of those 3; every answer of each source check;
    // 3 passes: 1,048,824 inputs, 2.5 s in a debug build.
    const DEPTH: usize = 2;
    const GRANTS: usize = 2;
    let names = every_path(&["a", "usr", ".."], DEPTH);
    let places = every_path(&["a", "usr"], 1);
    let grant_lists: Vec<_> = every_list(&names, GRANTS).collect();
    let masks: Vec<_> = every_list(&names, 1).collect();
    let entries: Vec<_> = places
        .iter()
        .map(|name| (name.clone(), "/s".into()))
        .collect();
    let entry_lists: Vec<_> = every_list(&entries, 1).collect();
    let mut policy = parsed(json!({})).policy;
    let mut inputs = Inputs::new("GrantPass::grants");
    for cwd in &places {
        policy.cwd.clone_from(cwd);
        for hidden in &masks {
            policy.hide_paths.clone_from(hidden);
            for sources in &entry_lists {
                policy.grant_sources.clone_from(sources);
                for reads in &grant_lists {
                    policy.extra_ro_paths.clone_from(reads);
                    for writes in grant_lists
                        .iter()
                        .filter(|w| reads.len() + w.len() <= GRANTS)
                    {
                        policy.extra_rw_paths.clone_from(writes);
                        for pass in 0..3 {
                            for answers in 0..1 << (reads.len() + writes.len()) {
                                let checked = violation(&policy, pass, answers);
                                inputs.check((&policy, pass, answers), checked);
                            }
                        }
                    }
                }
            }
        }
    }
    inputs.finish();

    /// Pass 0 is `Outside`, 1 `Inside` and 2 `ThroughMasks`; bit `k` of `answers` says whether
    /// the source of the `k`th check exists.
    fn violation(policy: &Policy, pass: usize, answers: u32) -> Result<(), String> {
        const SYSTEM: [&str; 7] = [
            "/usr",
            "/bin",
            "/sbin",
            "/lib",
            "/lib64",
            "/etc/alternatives",
            "/etc/fonts",
        ];
        let reads = (&policy.extra_ro_paths, Read);
        let writes = (&policy.extra_rw_paths, Write);
        let order = if pass == 2 {
            [writes, reads]
        } else {
            [reads, writes]
        };
        let mut sources = Vec::new();
        let mut want = Vec::new();
        for (names, access) in order {
            for name in names.iter().map(PathBuf::as_path) {
                let taken = match pass {
                    0 => !name.starts_with(&policy.cwd),
                    1 => name.starts_with(&policy.cwd),
                    _ => (policy.hide_paths.iter())
                        .any(|mask| name.starts_with(mask) && name != mask),
                };
                if !taken {
                    continue;
                }
                let first = policy.grant_sources.iter().find(|(entry, _)| entry == name);
                let source = first.map_or(name, |(_, real)| real.as_path());
                sources.push(source);
                if (answers >> (sources.len() - 1)) & 1 == 0 {
                    continue;
                }
                let system = pass != 2 && SYSTEM.iter().any(|dir| name.starts_with(dir));
                let grant = match (system, access) {
                    (true, Read) => continue,
                    (true, Write) => Err(format!(
                        "write grant {} sits under a read-only system mount",
                        name.display()
                    )),
                    (false, _) => Ok(Grant {
                        name,
                        source,
                        access,
                    }),
                };
                want.push((sources.len(), grant));
            }
        }
        let checked = RefCell::new(Vec::new());
        let pass = match pass {
            0 => GrantPass::Outside,
            1 => GrantPass::Inside,
            _ => GrantPass::ThroughMasks,
        };
        let mut grants = pass.grants(policy, |source| {
            let mut checked = checked.borrow_mut();
            checked.push(source.to_owned());
            (answers >> (checked.len() - 1)) & 1 == 1
        });
        for (made, grant) in &want {
            let got = grants.next();
            let count = checked.borrow().len();
            ensure(count == *made, || {
                format!("{count} sources checked when {grant:?} came, not {made}")
            })?;
            ensure(got.as_ref() == Some(grant), || {
                format!("yielded {got:?}, not {grant:?}")
            })?;
        }
        let extra = grants.next();
        ensure(extra.is_none(), || {
            format!("yielded {extra:?} after the last grant")
        })?;
        drop(grants);
        let checked = checked.into_inner();
        let same = checked
            .iter()
            .map(PathBuf::as_path)
            .eq(sources.iter().copied());
        ensure(same, || format!("checked {checked:?}, not {sources:?}"))
    }
}

/// Only the names `/` and `/dev` have no target; every other grant mounts at its name under the
/// root, creates or reuses its mount point, and a link there skips a read but refuses a write.
#[test]
fn grant_targets_reject_root_and_dev_and_never_follow_a_final_link() {
    // The 265,720 paths of depth 11 over a, dev and .., each bound from itself or /s, read or
    // write: 1,062,880 inputs, 6.9 s in a debug build.
    const DEPTH: usize = 11;
    let root = Path::new("/stage/root");
    let mut inputs = Inputs::new("Grant::target");
    for name in every_path(&["a", "dev", ".."], DEPTH) {
        for source in [name.as_path(), Path::new("/s")] {
            for access in [Read, Write] {
                let grant = Grant {
                    name: &name,
                    source,
                    access,
                };
                inputs.check(&grant, violation(&grant, root));
            }
        }
    }
    inputs.finish();

    fn violation(grant: &Grant, root: &Path) -> Result<(), String> {
        let (kind, floor) = match grant.access {
            Read => ("read", RO),
            Write => ("write", RW),
        };
        let mut shown = format!("{kind} grant {}", grant.name.display());
        if grant.source != grant.name {
            shown += &format!(" (bound from {})", grant.source.display());
        }
        ensure(grant.to_string() == shown, || {
            format!("shown as {grant}, not {shown}")
        })?;
        let target = grant.target(root);
        if grant.name == Path::new("/") || grant.name == Path::new("/dev") {
            let refused = target
                .as_ref()
                .is_err_and(|e| e.starts_with(&format!("{shown}: ")));
            ensure(refused, || {
                format!("target {target:?} is not refused by name")
            })?;
        } else {
            let under = rebased(root, grant.name, 1);
            ensure(target.as_ref() == Ok(&under), || {
                format!("target {target:?}, not {under:?}")
            })?;
        }
        ensure(grant.floor() == floor, || {
            format!("floor {:?}, not {floor:?}", grant.floor())
        })?;
        let points = [None, Some(false), Some(true)].map(|link| grant.mount_point(link));
        let plain = points[..2] == [Ok(MountPoint::Create), Ok(MountPoint::Reuse)];
        let linked = match grant.access {
            Read => points[2] == Ok(MountPoint::Skip),
            Write => (points[2].as_ref())
                .is_err_and(|e| e.starts_with(&format!("{shown}: a symbolic link"))),
        };
        ensure(plain && linked, || format!("mount points {points:?}"))
    }
}

/// A missing name is skipped and a name resolved outside the workspace escapes, both before any
/// stat; every other name binds its resolved source read-only at the same place in the jail.
#[test]
fn protection_checks_containment_before_kind_and_binds_the_resolved_source() {
    // The workspace and the resolved name among the 2,047 paths of depth 10 over a and b, or no
    // resolved name; each kind: 8,384,512 inputs, 4.6 s in a debug build.
    const DEPTH: usize = 10;
    let places = every_path(&["a", "b"], DEPTH);
    let mut inputs = Inputs::new("protect");
    for cwd in &places {
        let workspace = rebased(Path::new("/stage/root"), cwd, 1);
        let names = std::iter::once(None).chain(places.iter().map(|p| Some(p.as_path())));
        for resolved in names {
            for directory in [false, true] {
                let stats = RefCell::new(Vec::new());
                let got = protect(cwd, &workspace, resolved, |path| {
                    stats.borrow_mut().push(path.to_owned());
                    directory
                });
                let stats = stats.into_inner();
                let checked = violation(cwd, &workspace, resolved, directory, &got, &stats);
                inputs.check((cwd, resolved, directory), checked);
            }
        }
    }
    inputs.finish();

    fn violation(
        cwd: &Path,
        workspace: &Path,
        resolved: Option<&Path>,
        directory: bool,
        got: &Protection,
        stats: &[PathBuf],
    ) -> Result<(), String> {
        let (want, stat) = match resolved {
            None => (Protection::Skip, None),
            Some(source) if !source.starts_with(cwd) => (Protection::Escape(source), None),
            Some(source) => {
                let mount = MountSpec {
                    source,
                    target: rebased(workspace, source, cwd.components().count()),
                    fs_type: "",
                    flags: MsFlags::MS_BIND | MsFlags::MS_REC,
                    options: "",
                };
                let floor = RO;
                let bind = Protection::Bind {
                    mount,
                    directory,
                    floor,
                };
                (bind, Some(source))
            }
        };
        ensure(*got == want, || format!("{got:?}, not {want:?}"))?;
        let once = stats.iter().map(PathBuf::as_path).eq(stat);
        ensure(once, || format!("stat {stats:?}, not {stat:?}"))
    }
}

/// Each step probes only the next target; a directory gets a tmpfs, the first file mask creates
/// the shared empty file, every mask seals read-only, and one unlink follows the last name when
/// any file was masked.
#[test]
fn masks_observe_each_target_in_turn_and_unlink_one_shared_file() {
    // Each kind (missing, directory or file) for each of up to 11 names: 265,720 inputs,
    // 4.6 s in a debug build.
    const NAMES: usize = 11;
    let root = Path::new("/root");
    let empty = root.join(".agent6-hidden-file");
    let names: Vec<PathBuf> = (0..NAMES).map(|i| format!("/m{i}").into()).collect();
    let mut inputs = Inputs::new("mask_steps");
    for kinds in every_list(&[None, Some(true), Some(false)], NAMES) {
        let checked = violation(root, &names[..kinds.len()], &empty, &kinds);
        inputs.check(&kinds, checked);
    }
    inputs.finish();

    fn violation(
        root: &Path,
        names: &[PathBuf],
        empty: &Path,
        kinds: &[Option<bool>],
    ) -> Result<(), String> {
        let probes = RefCell::new(Vec::new());
        let mut steps = mask_steps(root, names, empty, |target| {
            let mut probes = probes.borrow_mut();
            probes.push(target.to_owned());
            kinds.get(probes.len() - 1).copied().flatten()
        });
        let mut created = false;
        for (i, (name, kind)) in names.iter().zip(kinds).enumerate() {
            let Some(directory) = *kind else {
                continue;
            };
            let target = rebased(root, name, 1);
            let want = if directory {
                MaskStep::Directory(MountSpec {
                    source: Path::new("tmpfs"),
                    target: target.clone(),
                    fs_type: "tmpfs",
                    flags: RW | MsFlags::MS_NOEXEC,
                    options: "mode=0755",
                })
            } else {
                let bind = MountSpec {
                    source: empty,
                    target: target.clone(),
                    fs_type: "",
                    flags: MsFlags::MS_BIND,
                    options: "",
                };
                let create = !std::mem::replace(&mut created, true);
                let floor = RO | MsFlags::MS_NOEXEC;
                MaskStep::File {
                    bind,
                    create,
                    floor,
                }
            };
            let step = steps.next();
            let probed = probes.borrow().len();
            ensure(probed == i + 1, || {
                format!("{probed} targets probed for {want:?}")
            })?;
            ensure(step.as_ref() == Some(&want), || {
                format!("step {step:?}, not {want:?}")
            })?;
            let seal = MountSpec {
                source: Path::new(""),
                target: target.clone(),
                fs_type: "",
                flags: MsFlags::MS_REMOUNT | RO | MsFlags::MS_NOEXEC,
                options: "",
            };
            ensure(seal_mask(target) == seal, || {
                format!("the seal is not {seal:?}")
            })?;
        }
        let last = steps.next();
        let want = created.then_some(MaskStep::Unlink(empty));
        ensure(last == want, || {
            format!("after the last name {last:?}, not {want:?}")
        })?;
        let after = steps.next();
        ensure(after.is_none(), || format!("{after:?} after the end"))?;
        drop(steps);
        let probes = probes.into_inner();
        let targets: Vec<PathBuf> = names.iter().map(|name| rebased(root, name, 1)).collect();
        ensure(probes == targets, || {
            format!("probed {probes:?}, not {targets:?}")
        })
    }
}

/// A confined level refuses a workspace at `/` before any lookup and a write grant whose first
/// source resolves to `/` at that lookup; otherwise each level looks up every hidden name in turn
/// and masks what resolves, with its aliases.
#[test]
fn only_a_successful_root_write_lookup_refuses_the_named_grant() {
    // 4 levels; the workspace / or /a; up to 2 write grants and 2 hidden names among /, /a and
    // /b; up to 1 source entry; each answer (nothing, / or /s) of each lookup:
    // 264,992 inputs, 2.0 s in a debug build.
    const WRITES: usize = 2;
    const HIDDEN: usize = 2;
    let names = every_path(&["a", "b"], 1);
    let workspaces = every_path(&["a"], 1);
    let write_lists: Vec<_> = every_list(&names, WRITES).collect();
    let hidden_lists: Vec<_> = every_list(&names, HIDDEN).collect();
    let entries: Vec<_> = names
        .iter()
        .map(|name| (name.clone(), "/s".into()))
        .collect();
    let entry_lists: Vec<_> = every_list(&entries, 1).collect();
    let mut want = parsed(json!({})).policy;
    let mut inputs = Inputs::new("Plan::prepare_paths");
    for level in ["full", "partial", "none", "other"] {
        let mut plan = parsed(json!({ "isolation": level }));
        for cwd in &workspaces {
            for writes in &write_lists {
                for hidden in &hidden_lists {
                    for sources in &entry_lists {
                        let lookups = (writes.len() + hidden.len()) as u32;
                        for answers in 0..3_u32.pow(lookups) {
                            plan.policy.extra_rw_paths.clone_from(writes);
                            plan.policy.hide_paths.clone_from(hidden);
                            plan.policy.grant_sources.clone_from(sources);
                            want.hide_paths.clone_from(hidden);
                            want.grant_sources.clone_from(sources);
                            let looked = RefCell::new(Vec::new());
                            let result = plan.prepare_paths(cwd.clone(), |path| {
                                let mut looked = looked.borrow_mut();
                                looked.push(path.to_owned());
                                answer(answers, looked.len() - 1)
                            });
                            let looked = looked.into_inner();
                            let got = (&plan.policy, &result, looked.as_slice());
                            let checked = violation(level, cwd, answers, got, &mut want);
                            inputs.check((level, cwd, writes, hidden, sources, answers), checked);
                        }
                    }
                }
            }
        }
    }
    inputs.finish();

    /// Digit `k` of `answers` in base 3 says what the `k`th lookup finds: nothing, `/` or `/s`.
    fn answer(answers: u32, k: usize) -> Option<PathBuf> {
        let digit = answers / 3_u32.pow(k as u32) % 3;
        [None, Some("/"), Some("/s")][digit as usize].map(PathBuf::from)
    }

    /// `want` holds the hidden names and source entries as given.
    fn violation(
        level: &str,
        cwd: &Path,
        answers: u32,
        (policy, result, looked): (&Policy, &Result<(), String>, &[PathBuf]),
        want: &mut Policy,
    ) -> Result<(), String> {
        ensure(policy.cwd == cwd, || {
            format!("workspace {:?}, not {cwd:?}", policy.cwd)
        })?;
        let hidden = want.hide_paths.clone();
        let confined = matches!(level, "full" | "partial");
        let mut lookups: Vec<&Path> = Vec::new();
        let mut refusal = None;
        if confined && cwd == Path::new("/") {
            refusal = Some("workspace / is the whole filesystem;".to_owned());
        } else if confined {
            for name in &policy.extra_rw_paths {
                let first = policy.grant_sources.iter().find(|(entry, _)| entry == name);
                lookups.push(first.map_or(name.as_path(), |(_, real)| real.as_path()));
                if answer(answers, lookups.len() - 1).as_deref() == Some(Path::new("/")) {
                    let name = name.display();
                    refusal = Some(format!("write grant {name} is the whole filesystem;"));
                    break;
                }
            }
        }
        if refusal.is_none() {
            let mut resolved = Vec::new();
            for name in &hidden {
                lookups.push(name);
                resolved.extend(answer(answers, lookups.len() - 1));
            }
            extend_hidden(want, resolved);
        }
        let refused = match (&refusal, result) {
            (None, Ok(())) => true,
            (Some(prefix), Err(e)) => e.starts_with(prefix.as_str()),
            _ => false,
        };
        ensure(refused, || {
            format!("result {result:?}, not refused by {refusal:?}")
        })?;
        let same = looked
            .iter()
            .map(PathBuf::as_path)
            .eq(lookups.iter().copied());
        ensure(same, || format!("looked up {looked:?}, not {lookups:?}"))?;
        let got: Vec<&OsStr> = policy.hide_paths.iter().map(|p| p.as_os_str()).collect();
        let hide: Vec<&OsStr> = want.hide_paths.iter().map(|p| p.as_os_str()).collect();
        ensure(got == hide, || format!("hidden {got:?}, not {hide:?}"))
    }
}

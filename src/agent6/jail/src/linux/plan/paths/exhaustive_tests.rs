// SPDX-License-Identifier: Apache-2.0
//! Each path rule checked on every input up to a bound.

use std::cell::RefCell;
use std::collections::HashSet;
use std::ffi::{OsStr, OsString};

use serde_json::json;

use super::super::exhaustive_tests::{ensure, every_list, every_path, rebased, Inputs};
use super::super::invariants::parsed;
use super::super::{root_steps, RootStep, TreeFailure};
use super::*;
use GrantAccess::{Read, Write};

const RW: MsFlags = MsFlags::MS_NOSUID.union(MsFlags::MS_NODEV);
const RO: MsFlags = RW.union(MsFlags::MS_RDONLY);

/// Each grant name binds the source of its first entry, and any other name itself.
#[test]
fn grant_sources_take_the_first_match() {
    // Up to 3 entries among the 49 pairs of the 7 paths of depth 2 over a and b, each path looked
    // up: 840,700 inputs, 0.8 s in a debug build.
    const ENTRIES: usize = 3;
    let names = every_path(&["a", "b"], 2);
    let mut policy = parsed(json!({})).policy;
    let mut inputs = Inputs::new("grant_source");
    for entries in every_list(&every_pair(&names), ENTRIES) {
        policy.grant_sources = entries;
        for name in &names {
            let first = (policy.grant_sources.iter()).position(|(entry, _)| entry == name);
            let want = first.map_or(name, |i| &policy.grant_sources[i].1);
            let source = grant_source(&policy, name);
            let checked = ensure(source == want, || format!("{source:?}, not {want:?}"));
            inputs.check((&policy.grant_sources, name), checked);
        }
    }
    inputs.finish();
}

/// Every pair of paths from `paths`.
fn every_pair(paths: &[PathBuf]) -> Vec<(PathBuf, PathBuf)> {
    every_list(paths, 2)
        .filter_map(|pair| <[PathBuf; 2]>::try_from(pair).ok().map(|[a, b]| (a, b)))
        .collect()
}

/// The places are, once each, those below the name of a bind where a hidden path is at or below its
/// source; bind by bind, spelled without a trailing slash.
#[test]
fn a_mask_goes_to_each_place_where_a_bind_shows_a_hidden_path_once() {
    // Up to 2 binds among the 49 pairs of the 7 paths of depth 2 over a and b, up to 3 hidden
    // ones of them: 980,400 inputs, 4.6 s in a debug build.
    const BINDS: usize = 2;
    const HIDDEN: usize = 3;
    let names = every_path(&["a", "b"], 2);
    let hidden_lists: Vec<_> = every_list(&names, HIDDEN).collect();
    let mut inputs = Inputs::new("mask_places");
    for pairs in every_list(&every_pair(&names), BINDS) {
        let made = pairs.iter().cloned();
        let binds: Vec<_> = made.map(|(source, name)| Shown { source, name }).collect();
        for hidden in &hidden_lists {
            let mut want: Vec<PathBuf> = Vec::new();
            for (source, name) in &pairs {
                for path in hidden.iter().filter(|path| path.starts_with(source)) {
                    want.push(rebased(name, path, source.components().count()));
                }
            }
            let places = mask_places(hidden, &binds);
            inputs.check((&binds, hidden), once_each(&places, want));
        }
    }
    inputs.finish();
}

/// The places are `want` without its repeats, byte for byte and in its order.
fn once_each(places: &[PathBuf], mut want: Vec<PathBuf>) -> Result<(), String> {
    let mut met = HashSet::new();
    want.retain(|place| met.insert(place.clone()));
    let spelled = |list: &[PathBuf]| -> Vec<OsString> {
        list.iter().map(|place| place.as_os_str().into()).collect()
    };
    ensure(spelled(places) == spelled(&want), || {
        format!("{places:?}, not {want:?}")
    })
}

/// Over whole plans: a hidden path is masked in every bind that shows it (the workspace, each grant,
/// tool folder, system folder, protected path and device node), once at each place, and nowhere else.
#[test]
fn a_plan_masks_a_hidden_path_in_each_bind_that_shows_it_and_nowhere_else() {
    // 2 workspaces; up to 2 grants among 21: 3 names to read or write and one below a system
    // folder to read, each from its own path or 2 others; a tool folder of 2, a protected path and
    // a device, or none; up to 2 of 13 hidden paths: 1,022,304 inputs, 12.8 s in a debug build.
    let mut grants = Vec::new();
    for (name, accesses) in [
        ("/a", &[Read, Write][..]),
        ("/a/b", &[Read, Write]),
        ("/b", &[Read, Write]),
        ("/lib/a", &[Read]),
    ] {
        for source in [name, "/s", "/usr/lib"] {
            grants.extend(accesses.iter().map(|access| (name, source, *access)));
        }
    }
    let hidden = [
        "/a",
        "/a/b",
        "/a/w",
        "/a/p/x",
        "/a/w/p",
        "/b/x",
        "/s",
        "/s/x",
        "/usr",
        "/usr/lib",
        "/usr/lib/a/x",
        "/dev/n",
        "/dev/null",
    ]
    .map(PathBuf::from);
    let mut hidden_lists: Vec<Vec<PathBuf>> = vec![vec![]];
    for (i, first) in hidden.iter().enumerate() {
        hidden_lists.push(vec![first.clone()]);
        let after = hidden[i + 1..].iter();
        hidden_lists.extend(after.map(|second| vec![first.clone(), second.clone()]));
    }
    let mut inputs = Inputs::new("mask_places over plans");
    for cwd in ["/a", "/a/w"] {
        for granted in every_list(&grants, 2) {
            for extras in 0..12 {
                let mut policy = parsed(json!({})).policy;
                policy.cwd = cwd.into();
                for (name, source, access) in &granted {
                    let names = match access {
                        Read => &mut policy.extra_ro_paths,
                        Write => &mut policy.extra_rw_paths,
                    };
                    names.push(name.into());
                    policy.grant_sources.push((name.into(), source.into()));
                }
                if let Some((name, source)) = [("/t", "/s"), ("/a", "/a")].get(extras / 4) {
                    policy.tool_paths.push(name.into());
                    policy.grant_sources.push((name.into(), source.into()));
                }
                if extras & 1 != 0 {
                    policy.extra_protect_paths.push(policy.cwd.join("p"));
                }
                if extras & 2 != 0 {
                    policy.extra_device_paths.push("/dev/n".into());
                }
                let (binds, shows) = (attached(&policy), shows(&policy));
                for hidden in &hidden_lists {
                    let checked = violation(&mask_places(hidden, &binds), hidden, &shows);
                    inputs.check((&policy, hidden), checked);
                }
            }
        }
    }
    inputs.finish();

    /// The real path of a system path on a host with a merged `/usr` and no `/lib64`.
    fn real(name: &Path) -> Option<PathBuf> {
        match name.to_str() {
            Some("/bin" | "/sbin") => Some("/usr/bin".into()),
            Some("/lib") => Some("/usr/lib".into()),
            Some("/lib64") => None,
            _ => Some(name.into()),
        }
    }

    /// What the binds of the steps before the masks show, as the launcher attaches them.
    fn attached(policy: &Policy) -> Vec<Shown> {
        use RootStep::*;
        let root = Path::new("/stage/root");
        let mut binds = Vec::new();
        let mut attach = |source: &Path, target: &Path| {
            let below = target.strip_prefix(root).unwrap();
            binds.push(Shown {
                source: source.into(),
                name: Path::new("/").join(below),
            });
        };
        for step in root_steps(policy, Path::new("/stage"), root) {
            match step {
                Tree(bind, _, TreeFailure::SkipMissing) | DeviceIfPresent(bind) => {
                    if let Some(source) = real(bind.source) {
                        attach(&source, &bind.target);
                    }
                }
                Tree(bind, ..) | CheckedDevice(bind) => attach(bind.source, &bind.target),
                Grants(pass) => {
                    for grant in pass.grants(policy, &[], |_| true) {
                        let grant = grant.unwrap();
                        attach(grant.source, &grant.target(root).unwrap());
                    }
                }
                Protect(names, workspace) => {
                    for name in names {
                        let kept = protect(&policy.cwd, &workspace, Some(name), |_| true);
                        let Protection::Bind { mount, .. } = kept else {
                            panic!("{name:?}: {kept:?}");
                        };
                        attach(mount.source, &mount.target);
                    }
                }
                Mask(..) => return binds,
                // These bind nothing of the host.
                Mount(_) | CreateRoot | Dir(_) | Home(_) | Symlink(..) | SealMasks
                | HomeLinks(_) | Pivot(_) => {}
            }
        }
        panic!("no step masks");
    }

    /// Every host path that the jail of a policy shows, with its name there.
    fn shows(policy: &Policy) -> Vec<(PathBuf, PathBuf)> {
        let first = |name: &PathBuf| {
            let entry = policy.grant_sources.iter().find(|(entry, _)| entry == name);
            entry.map_or(name, |(_, source)| source).clone()
        };
        let itself = |name: &PathBuf| (name.clone(), name.clone());
        let mut shows = vec![itself(&policy.cwd)];
        let grants = policy.extra_ro_paths.iter().chain(&policy.extra_rw_paths);
        // The bind of the system folder shows what a read grant below it names.
        let grants = grants.filter(|name| !name.starts_with("/lib"));
        let sourced = grants.chain(&policy.tool_paths);
        shows.extend(sourced.map(|name| (first(name), name.clone())));
        let own = policy.extra_protect_paths.iter();
        shows.extend(own.chain(&policy.extra_device_paths).map(itself));
        for name in [
            "/usr",
            "/bin",
            "/sbin",
            "/lib",
            "/lib64",
            "/etc/alternatives",
            "/etc/fonts",
            "/dev/null",
            "/dev/zero",
            "/dev/urandom",
            "/dev/random",
            "/dev/full",
        ] {
            shows.extend(real(Path::new(name)).map(|source| (source, name.into())));
        }
        shows
    }

    fn violation(
        places: &[PathBuf],
        hidden: &[PathBuf],
        shows: &[(PathBuf, PathBuf)],
    ) -> Result<(), String> {
        let mut want = HashSet::new();
        for (source, name) in shows {
            let below = hidden.iter().filter(|path| path.starts_with(source));
            want.extend(below.map(|path| rebased(name, path, source.components().count())));
        }
        let got: HashSet<_> = places.iter().cloned().collect();
        ensure(got == want && got.len() == places.len(), || {
            format!("masks at {places:?}, not once at each of {want:?}")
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
        for masked in &masks {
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
                                let checked = violation(&policy, masked, pass, answers);
                                inputs.check((&policy, masked, pass, answers), checked);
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
    fn violation(
        policy: &Policy,
        masks: &[PathBuf],
        pass: usize,
        answers: u32,
    ) -> Result<(), String> {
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
                    _ => (masks.iter()).any(|mask| name.starts_with(mask) && name != mask),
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
        let mut grants = pass.grants(policy, masks, |source| {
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
/// root, creates or reuses its mount point, and a link at it or on the way skips a read but
/// refuses a write.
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
        let found = [
            Found::Absent,
            Found::Opened(7),
            Found::LinkAtEnd,
            Found::LinkOnTheWay,
        ];
        let points = found.map(|found| grant.mount_point(found));
        let plain = points[..2] == [Ok(MountPoint::Create), Ok(MountPoint::Reuse(7))];
        let places = ["already at", "on the way to"];
        let linked = points[2..].iter().zip(places).all(|(point, place)| {
            let refused = format!("{shown}: a symbolic link is {place} its mount point");
            match grant.access {
                Read => *point == Ok(MountPoint::Skip),
                Write => (point.as_ref()).is_err_and(|e| e.starts_with(&refused)),
            }
        });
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

/// Each step opens only the next target and carries its handle; a directory gets a tmpfs, the
/// first file mask creates the shared empty file, a link ends the steps with the name it is at,
/// and one unlink follows the last name when any file was masked.
#[test]
fn masks_observe_each_target_in_turn_and_unlink_one_shared_file() {
    // Each kind (missing, directory, file or either link) for each of up to 8 names: 488,281
    // inputs, 1.3 s in a debug build.
    const NAMES: usize = 8;
    let root = Path::new("/root");
    let empty = root.join(".agent6-hidden-file");
    let names: Vec<PathBuf> = (0..NAMES).map(|i| format!("/m{i}").into()).collect();
    let mut inputs = Inputs::new("mask_steps");
    let all = [
        Kind::Missing,
        Kind::Directory,
        Kind::File,
        Kind::LinkAtEnd,
        Kind::LinkOnTheWay,
    ];
    for kinds in every_list(&all, NAMES) {
        let checked = violation(root, &names[..kinds.len()], &empty, &kinds);
        inputs.check(&kinds, checked);
    }
    inputs.finish();

    #[derive(Debug, Clone, Copy, PartialEq)]
    enum Kind {
        Missing,
        Directory,
        File,
        LinkAtEnd,
        LinkOnTheWay,
    }

    fn violation(
        root: &Path,
        names: &[PathBuf],
        empty: &Path,
        kinds: &[Kind],
    ) -> Result<(), String> {
        let probes = RefCell::new(Vec::new());
        // The handle is the place in the list, so each step shows which open it came from.
        let open = |target: &Path| {
            let mut probes = probes.borrow_mut();
            probes.push(target.to_owned());
            let i = probes.len() - 1;
            Ok(match kinds.get(i).copied().unwrap_or(Kind::Missing) {
                Kind::Missing => Found::Absent,
                Kind::Directory | Kind::File => Found::Opened(i),
                Kind::LinkAtEnd => Found::LinkAtEnd,
                Kind::LinkOnTheWay => Found::LinkOnTheWay,
            })
        };
        let is_dir = |point: &usize| kinds[*point] == Kind::Directory;
        let mut steps = mask_steps(root, names, empty, open, is_dir);
        let mut created = false;
        for (i, (name, kind)) in names.iter().zip(kinds).enumerate() {
            let target = rebased(root, name, 1);
            let want = match kind {
                Kind::Missing => continue,
                Kind::Directory => Ok(MaskStep::Directory {
                    mount: MountSpec {
                        source: Path::new("tmpfs"),
                        target,
                        fs_type: "tmpfs",
                        flags: RW | MsFlags::MS_NOEXEC,
                        options: "mode=0755",
                    },
                    point: i,
                }),
                Kind::File => Ok(MaskStep::File {
                    bind: MountSpec {
                        source: empty,
                        target,
                        fs_type: "",
                        flags: MsFlags::MS_BIND,
                        options: "",
                    },
                    point: i,
                    create: !std::mem::replace(&mut created, true),
                    floor: RO | MsFlags::MS_NOEXEC,
                }),
                Kind::LinkAtEnd | Kind::LinkOnTheWay => {
                    Err(format!("hidden path {}: a symbolic link", name.display()))
                }
            };
            let step = steps.next();
            let probed = probes.borrow().len();
            ensure(probed == i + 1, || {
                format!("{probed} targets probed for {want:?}")
            })?;
            let refused = match (&step, &want) {
                (Some(Err(said)), Err(start)) => said.starts_with(start.as_str()),
                _ => false,
            };
            ensure(refused || step.as_ref() == Some(&want), || {
                format!("step {step:?}, not {want:?}")
            })?;
            // The launcher asks for no step after an error.
            if refused {
                return Ok(());
            }
        }
        let last = steps.next();
        let want = created.then_some(Ok(MaskStep::Unlink(empty)));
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

/// A confined level refuses a workspace at `/` and a write grant whose first source is `/`, both
/// before any lookup; otherwise each level looks up every hidden name in turn and keeps what it
/// resolves to.
#[test]
fn only_a_root_workspace_or_write_source_refuses_and_only_hidden_names_are_looked_up() {
    // 4 levels; the workspace / or /a; up to 2 write grants and 2 hidden names among /, /a and
    // /b; up to 1 source entry, to / or /s; each answer (nothing, / or /s) of each lookup:
    // 66,248 inputs, 0.4 s in a debug build.
    const WRITES: usize = 2;
    const HIDDEN: usize = 2;
    let names = every_path(&["a", "b"], 1);
    let workspaces = every_path(&["a"], 1);
    let write_lists: Vec<_> = every_list(&names, WRITES).collect();
    let hidden_lists: Vec<_> = every_list(&names, HIDDEN).collect();
    let entries: Vec<_> = names
        .iter()
        .flat_map(|name| ["/", "/s"].map(|source| (name.clone(), PathBuf::from(source))))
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
                        for answers in 0..3_u32.pow(hidden.len() as u32) {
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
                let source = first.map_or(name.as_path(), |(_, real)| real.as_path());
                if source == Path::new("/") {
                    let name = name.display();
                    refusal = Some(format!("write grant {name} is the whole filesystem;"));
                    break;
                }
            }
        }
        if refusal.is_none() {
            want.hide_paths.clear();
            for name in &hidden {
                lookups.push(name);
                want.hide_paths.extend(answer(answers, lookups.len() - 1));
            }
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

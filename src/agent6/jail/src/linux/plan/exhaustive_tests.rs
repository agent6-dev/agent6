// SPDX-License-Identifier: Apache-2.0
//! Each planning rule checked on every input up to a bound, and the generators these tests share.

use std::ffi::OsStr;
use std::fmt;
use std::time::Instant;

use serde_json::json;

use super::invariants::parsed;
use super::*;

const RW: MsFlags = MsFlags::MS_NOSUID.union(MsFlags::MS_NODEV);
const RO: MsFlags = RW.union(MsFlags::MS_RDONLY);

/// Every absolute path of at most `depth` components from `alphabet`, shortest first.
pub(super) fn every_path(alphabet: &[&str], depth: usize) -> Vec<PathBuf> {
    let mut level = vec![PathBuf::from("/")];
    let mut all = level.clone();
    for _ in 0..depth {
        level = level
            .iter()
            .flat_map(|parent| alphabet.iter().map(move |part| parent.join(part)))
            .collect();
        all.extend_from_slice(&level);
    }
    all
}

/// Every list of at most `len` items from `items`, repeats allowed, shortest first.
pub(super) fn every_list<T: Clone>(items: &[T], len: usize) -> impl Iterator<Item = Vec<T>> + '_ {
    (0..=len).flat_map(move |n| {
        (0..items.len().pow(n as u32)).map(move |mut code| {
            (0..n)
                .map(|_| {
                    let item = items[code % items.len()].clone();
                    code /= items.len();
                    item
                })
                .collect::<Vec<T>>()
        })
    })
}

/// Every set of at most `len` distinct items from `items`.
fn every_set(items: &[PathBuf], len: usize) -> Vec<HashSet<PathBuf>> {
    let picks: Vec<usize> = (0..items.len()).collect();
    every_list(&picks, len)
        .filter(|picked| picked.windows(2).all(|pair| pair[0] < pair[1]))
        .map(|picked| picked.iter().map(|&i| items[i].clone()).collect())
        .collect()
}

/// The path that `base` names with the components of `path` after its first `skip`.
pub(super) fn rebased(base: &Path, path: &Path, skip: usize) -> PathBuf {
    base.components()
        .chain(path.components().skip(skip))
        .collect()
}

/// Return the error `why()` unless the rule `holds`.
pub(super) fn ensure(holds: bool, why: impl FnOnce() -> String) -> Result<(), String> {
    if holds {
        Ok(())
    } else {
        Err(why())
    }
}

/// How many inputs one test has checked, and since when.
pub(super) struct Inputs {
    rule: &'static str,
    count: u64,
    start: Instant,
}

impl Inputs {
    pub(super) fn new(rule: &'static str) -> Self {
        Self {
            rule,
            count: 0,
            start: Instant::now(),
        }
    }

    /// Count `input`, and panic with it when `checked` names a broken rule.
    pub(super) fn check(&mut self, input: impl fmt::Debug, checked: Result<(), String>) {
        self.count += 1;
        if let Err(why) = checked {
            panic!(
                "{}: input {} breaks the rule: {input:?}: {why}",
                self.rule, self.count
            );
        }
    }

    /// Print the input count and the elapsed time on stderr.
    pub(super) fn finish(self) {
        let elapsed = self.start.elapsed();
        eprintln!("{}: {} inputs in {elapsed:.2?}", self.rule, self.count);
    }
}

/// The source of the first grant entry for `name`, or `name` itself.
fn first_source<'a>(policy: &'a Policy, name: &'a Path) -> &'a Path {
    let mut entries = policy.grant_sources.iter();
    entries
        .find(|(entry, _)| entry == name)
        .map_or(name, |(_, source)| source.as_path())
}

fn path_and_access<'a>(rule: &FsRule<'a>) -> (&'a Path, BitFlags<AccessFs>) {
    use FsRule::*;
    match *rule {
        Required(path, access, _)
        | Optional(path, access, _)
        | OptionalWithPath(path, access, _)
        | Walk(path, access, _)
        | HostDevice(path, access)
        | HostWrite(path, access, _) => (path, access),
    }
}

/// Every isolation, network and mode name, absent, known or unknown, with every descriptor pair
/// gets the steps, scopes and namespace flags of its level and network; `session` needs both
/// descriptors, and an unknown name never runs.
#[test]
fn namespace_joins_and_filter_scopes_by_level_network_and_descriptors() {
    // The whole domain: 5 levels, 5 networks, 5 modes and 4 descriptor pairs: 500 inputs,
    // 1 ms in a debug build.
    let mut inputs = Inputs::new("Plan::setup_steps");
    for level in [
        None,
        Some("full"),
        Some("partial"),
        Some("none"),
        Some("None"),
    ] {
        for network in [
            None,
            Some("host"),
            Some("none"),
            Some("session"),
            Some("listed"),
        ] {
            for mode in [
                None,
                Some("once"),
                Some("exec"),
                Some("serve"),
                Some("other"),
            ] {
                let mut fields = json!({});
                for (key, value) in [("isolation", level), ("network", network), ("mode", mode)] {
                    if let Some(value) = value {
                        fields[key] = json!(value);
                    }
                }
                let plan = parsed(fields);
                let names = [
                    level.unwrap_or("full"),
                    network.unwrap_or("none"),
                    mode.unwrap_or("once"),
                ];
                for user in [None, Some(7)] {
                    for net in [None, Some(5)] {
                        let checked = violation(&plan, names, user, net);
                        inputs.check((level, network, mode, user, net), checked);
                    }
                }
            }
        }
    }
    inputs.finish();

    fn violation(
        plan: &Plan,
        [level, network, mode]: [&str; 3],
        user: Option<RawFd>,
        net: Option<RawFd>,
    ) -> Result<(), String> {
        use SetupStep::*;
        let want_mode = match mode {
            "serve" => Mode::Serve,
            "exec" => Mode::Exec,
            _ => Mode::Once,
        };
        ensure(plan.mode == want_mode, || format!("mode {:?}", plan.mode))?;
        let steps = plan.setup_steps(user, net);
        let private = CloneFlags::CLONE_NEWNS
            | CloneFlags::CLONE_NEWPID
            | CloneFlags::CLONE_NEWIPC
            | CloneFlags::CLONE_NEWUTS;
        let (user_ns, net_ns) = (CloneFlags::CLONE_NEWUSER, CloneFlags::CLONE_NEWNET);
        let socket: BitFlags<Scope> = Scope::AbstractUnixSocket.into();
        let (joined, fresh, scopes) = match (network, user, net) {
            ("host", _, _) => (Network::Host, private | user_ns, Some(socket)),
            ("none", _, _) => (Network::Private, private | user_ns | net_ns, None),
            ("session", Some(user), Some(net)) => {
                let join = [(user, user_ns), (net, net_ns)];
                (Network::Session(join), private, None)
            }
            ("session", _, _) => {
                let want = Err("network = session needs --userns-fd and --netns-fd".into());
                return ensure(steps == want, || format!("steps {steps:?}"));
            }
            _ => {
                let want = Err(format!("unknown network: {network}"));
                return ensure(steps == want, || format!("steps {steps:?}"));
            }
        };
        let want = match level {
            "full" => {
                let mut want = vec![Namespaces(joined), ForkAndTie, Root, FullRules];
                want.extend(scopes.map(Scopes));
                want.push(Seccomp);
                Ok(want)
            }
            "partial" => Ok(vec![
                PartialRules,
                Scopes(Scope::AbstractUnixSocket | Scope::Signal),
                Seccomp,
            ]),
            "none" => Ok(vec![Unconfined]),
            _ => Err(format!("unknown sandbox isolation: {level}")),
        };
        ensure(steps == want, || format!("steps {steps:?}, not {want:?}"))?;
        if let Ok([Namespaces(joined), ..]) = steps.as_deref() {
            let flags = joined.unshare_flags();
            ensure(flags == fresh, || {
                format!("unshares {flags:?}, not {fresh:?}")
            })?;
        }
        Ok(())
    }
}

/// Each id from 0 to the bound maps to itself in one entry of length 1, on one line.
#[test]
fn each_id_maps_to_itself_in_one_entry_even_for_root() {
    // Every id up to 2^21: 2,097,153 inputs, 3.0 s in a debug build.
    const IDS: u32 = 1 << 21;
    let mut inputs = Inputs::new("id_map");
    for id in 0..=IDS {
        inputs.check(id, violation(id, &id_map(id)));
    }
    inputs.finish();

    fn violation(id: u32, map: &str) -> Result<(), String> {
        let line = map.strip_suffix('\n').filter(|line| !line.contains('\n'));
        let fields: Vec<&str> = line.map_or(vec![], |line| line.split(' ').collect());
        let decimal = |field: &&str| {
            let digits = !field.is_empty() && field.bytes().all(|b| b.is_ascii_digit());
            digits && (*field == "0" || !field.starts_with('0')) && field.parse::<u32>() == Ok(id)
        };
        let entry = fields.len() == 3 && fields[..2].iter().all(decimal) && fields[2] == "1";
        ensure(entry, || {
            format!("{map:?} is not one line mapping {id} to itself")
        })
    }
}

/// Every mode with the setuid or the setgid bit matches the filter's check, and no other mode does.
#[test]
fn either_setid_bit_matches_alone_or_with_the_other_bit() {
    // The whole domain: every value of the 16 bits of a file mode: 65,536 inputs, 5 ms in a
    // debug build.
    let mut inputs = Inputs::new("SETID_BITS");
    for mode in 0..=0o177_777_u64 {
        let matched = SETID_BITS.into_iter().any(|bit| mode & bit == bit);
        let setid = mode & 0o4000 != 0 || mode & 0o2000 != 0;
        let checked = ensure(matched == setid, || {
            format!("mode {mode:#o} matched={matched}")
        });
        inputs.check(mode, checked);
    }
    inputs.finish();
}

/// `open` and `openat` reach the mode check exactly when the flags ask for a new file:
/// `O_CREAT`, or the bit of `O_TMPFILE` together with `O_DIRECTORY`.
#[test]
fn open_checks_mode_only_when_flags_request_creation() {
    // Every combination of the low 23 flag bits, which hold every open flag, for each call:
    // 16,777,216 inputs on x86_64, 0.8 s in a debug build.
    const FLAG_BITS: u32 = 23;
    let writes = setid_writes();
    let tmpfile = libc::O_TMPFILE & !libc::O_DIRECTORY;
    let mut inputs = Inputs::new("setid_writes creation flags");
    for syscall in [
        #[cfg(not(target_arch = "aarch64"))]
        libc::SYS_open,
        libc::SYS_openat,
    ] {
        let gates: Vec<i32> = writes
            .iter()
            .filter(|row| row.0 == syscall)
            .filter_map(|row| row.2.map(|(_, wanted)| wanted))
            .collect();
        for flags in 0..1_i32 << FLAG_BITS {
            let matched = gates.iter().any(|&wanted| wanted & !flags == 0);
            let creates = flags & libc::O_CREAT != 0
                || (flags & tmpfile != 0 && flags & libc::O_DIRECTORY != 0);
            let checked = ensure(matched == creates, || {
                format!("flags {flags:#o} matched={matched}")
            });
            inputs.check((syscall, flags), checked);
        }
    }
    inputs.finish();
}

/// A mode with the block or character device type matches the device check whatever its other
/// bits, and no other file type does.
#[test]
fn device_checks_leave_fifos_and_ordinary_nodes_alone() {
    // The whole domain: every value of the 16 bits of a file mode: 65,536 inputs, 8 ms in a
    // debug build.
    let mut inputs = Inputs::new("DEVICE_TYPES");
    for mode in 0..=0o177_777_u64 {
        let matched = DEVICE_TYPES.contains(&(mode & FILE_TYPE_MASK));
        let device = matches!(mode & 0o170_000, 0o060_000 | 0o020_000);
        let checked = ensure(matched == device, || {
            format!("mode {mode:#o} matched={matched}")
        });
        inputs.check(mode, checked);
    }
    inputs.finish();
}

/// Every policy pair reaches the command in order, and `PATH` and `HOME` get their defaults only
/// when no pair has exactly that name.
#[test]
fn child_environment_preserves_every_pair_and_defaults_only_missing_keys() {
    // Up to 6 pairs of PATH, HOME, home or PYTHONPATH with an empty or a set value:
    // 299,593 inputs, 1.2 s in a debug build.
    const PAIRS: usize = 6;
    let pairs: Vec<(String, String)> = ["PATH", "HOME", "home", "PYTHONPATH"]
        .into_iter()
        .flat_map(|key| ["", "/v"].map(|value| (key.to_owned(), value.to_owned())))
        .collect();
    let mut policy = parsed(json!({})).policy;
    let mut inputs = Inputs::new("ChildSpec::environment");
    for env in every_list(&pairs, PAIRS) {
        policy.env = env;
        let checked = violation(&policy);
        inputs.check(&policy.env, checked);
    }
    inputs.finish();

    fn violation(policy: &Policy) -> Result<(), String> {
        let child = policy.child_spec();
        let got: Vec<(&OsStr, &OsStr)> = child.environment().collect();
        let given = policy
            .env
            .iter()
            .map(|(k, v)| (OsStr::new(k), OsStr::new(v)));
        let defaults = [("PATH", "/usr/bin:/bin"), ("HOME", "/home")]
            .into_iter()
            .filter(|(key, _)| policy.env.iter().all(|(name, _)| name != key))
            .map(|(k, v)| (OsStr::new(k), OsStr::new(v)));
        let want: Vec<_> = given.chain(defaults).collect();
        ensure(got == want, || format!("environment {got:?}, not {want:?}"))
    }
}

/// Every tree is a recursive bind at its real path: the six system trees and then each tool tree,
/// after the private `/tmp`, mount read-only with an empty remount source, and the workspace is
/// the only writable tree and the only one remounted with no source.
#[test]
fn only_the_workspace_tree_is_writable_and_remounts_from_null() {
    // The workspace and up to 5 tools among the 7 paths of depth 2 over a and tmp:
    // 137,256 inputs, 3.7 s in a debug build.
    const TOOLS: usize = 5;
    let places = every_path(&["a", "tmp"], 2);
    let mut policy = parsed(json!({})).policy;
    let mut inputs = Inputs::new("root_steps trees");
    for cwd in &places {
        policy.cwd.clone_from(cwd);
        for tools in every_list(&places, TOOLS) {
            policy.tool_paths = tools;
            let checked = violation(&policy);
            inputs.check((&policy.cwd, &policy.tool_paths), checked);
        }
    }
    inputs.finish();

    fn violation(policy: &Policy) -> Result<(), String> {
        use TreeFailure::*;
        let root = Path::new("/stage/root");
        let system = [
            "/usr",
            "/bin",
            "/sbin",
            "/lib",
            "/lib64",
            "/etc/alternatives",
            "/etc/fonts",
        ];
        let mut want: Vec<_> = system
            .iter()
            .map(|path| (Path::new(path), Some(""), RO, SkipMissing))
            .collect();
        let tools = policy.tool_paths.iter();
        want.extend(tools.map(|path| (path.as_path(), Some(""), RO, SkipOrDetach)));
        want.push((policy.cwd.as_path(), None, RW, Required));
        let mut trees = Vec::new();
        let mut mounts = Vec::new();
        let mut private_tmp = false;
        for step in root_steps(policy, Path::new("/stage"), root) {
            match step {
                RootStep::Tree(bind, remount, floor, failure) => {
                    let at = rebased(root, bind.source, 1);
                    let recursive = bind.flags == MsFlags::MS_BIND | MsFlags::MS_REC
                        && bind.target == at
                        && bind.fs_type.is_empty()
                        && bind.options.is_empty();
                    ensure(recursive, || {
                        format!("{bind:?} is not a recursive bind at {at:?}")
                    })?;
                    let early = failure == SkipOrDetach && !private_tmp;
                    ensure(!early, || format!("{bind:?} comes before the private /tmp"))?;
                    trees.push((bind.source, remount, floor, failure));
                }
                RootStep::Mount(mount) => {
                    private_tmp |= mount.target == root.join("tmp");
                    mounts.push((mount.target, mount.fs_type, mount.flags));
                }
                _ => {}
            }
        }
        ensure(trees == want, || format!("trees {trees:?}, not {want:?}"))?;
        let stage = PathBuf::from("/stage");
        let pts = MsFlags::MS_NOSUID | MsFlags::MS_NOEXEC;
        let want = [
            (stage.clone(), "tmpfs", RW),
            (stage, "", MsFlags::MS_UNBINDABLE),
            (root.to_path_buf(), "tmpfs", RW),
            (root.join("tmp"), "tmpfs", RW),
            (root.join("dev/shm"), "tmpfs", RW),
            (root.join("dev/pts"), "devpts", pts),
        ];
        ensure(mounts == want, || {
            format!("mounts {mounts:?}, not {want:?}")
        })
    }
}

/// The five builtin nodes bind only when present, then each explicit node is checked before its
/// plain bind, in the given order, and the private `/dev/shm`, devpts and ptmx come next.
#[test]
fn only_explicit_nodes_need_validation_before_the_plain_bind() {
    // Up to 6 explicit nodes among the 7 paths of depth 2 over a and null under /dev:
    // 137,257 inputs, 4.6 s in a debug build.
    const DEVICES: usize = 6;
    let nodes: Vec<PathBuf> = every_path(&["a", "null"], 2)
        .iter()
        .map(|path| rebased(Path::new("/dev"), path, 1))
        .collect();
    let mut policy = parsed(json!({})).policy;
    let mut inputs = Inputs::new("root_steps devices");
    for devices in every_list(&nodes, DEVICES) {
        policy.extra_device_paths = devices;
        let checked = violation(&policy);
        inputs.check(&policy.extra_device_paths, checked);
    }
    inputs.finish();

    fn bind<'a>(root: &Path, path: &'a Path) -> MountSpec<'a> {
        MountSpec {
            source: path,
            target: rebased(root, path, 1),
            fs_type: "",
            flags: MsFlags::MS_BIND,
            options: "",
        }
    }

    fn violation(policy: &Policy) -> Result<(), String> {
        use RootStep::*;
        let root = Path::new("/stage/root");
        let builtin = [
            "/dev/null",
            "/dev/zero",
            "/dev/urandom",
            "/dev/random",
            "/dev/full",
        ];
        let mut want: Vec<_> = builtin
            .iter()
            .map(|path| DeviceIfPresent(bind(root, Path::new(path))))
            .collect();
        let explicit = policy.extra_device_paths.iter();
        want.extend(explicit.map(|path| CheckedDevice(bind(root, path))));
        want.extend([
            Dir(root.join("dev/shm")),
            Mount(MountSpec {
                source: Path::new("tmpfs"),
                target: root.join("dev/shm"),
                fs_type: "tmpfs",
                flags: RW,
                options: "mode=1777",
            }),
            Dir(root.join("dev/pts")),
            Mount(MountSpec {
                source: Path::new("devpts"),
                target: root.join("dev/pts"),
                fs_type: "devpts",
                flags: MsFlags::MS_NOSUID | MsFlags::MS_NOEXEC,
                options: "newinstance,ptmxmode=0666,mode=0620",
            }),
            Symlink("pts/ptmx", root.join("dev/ptmx")),
        ]);
        let steps = root_steps(policy, Path::new("/stage"), root);
        let device = |step: &RootStep| matches!(step, DeviceIfPresent(_) | CheckedDevice(_));
        let start = steps.iter().position(device).unwrap_or(steps.len());
        let window = steps.get(start..start + want.len());
        ensure(window == Some(&want[..]), || {
            format!("steps {window:?}, not {want:?}")
        })?;
        let count = steps.iter().filter(|step| device(step)).count();
        ensure(count + 5 == want.len(), || format!("{count} device steps"))
    }
}

/// The plan snapshots grant sources once, as its first step, when a read or a write grant exists,
/// and never otherwise, whatever the other path lists hold.
#[test]
fn only_path_grants_need_a_snapshot_before_the_stage_mount() {
    // Up to 2 read and 2 write grants among the 7 paths of depth 2 over a and b, and a tool, a
    // mask, a protected path and a device each present or not: 51,984 inputs, 0.6 s in a
    // debug build.
    const GRANTS: usize = 2;
    let places = every_path(&["a", "b"], 2);
    let lists: Vec<_> = every_list(&places, GRANTS).collect();
    let mut policy = parsed(json!({})).policy;
    let mut inputs = Inputs::new("root_steps snapshot");
    for others in 0..16_u8 {
        let one = |bit: u8| (others & bit != 0).then(|| PathBuf::from("/a"));
        policy.tool_paths = one(1).into_iter().collect();
        policy.hide_paths = one(2).into_iter().collect();
        policy.extra_protect_paths = one(4).into_iter().collect();
        policy.extra_device_paths = one(8).into_iter().collect();
        for reads in &lists {
            policy.extra_ro_paths.clone_from(reads);
            for writes in &lists {
                policy.extra_rw_paths.clone_from(writes);
                let steps = root_steps(&policy, Path::new("/stage"), Path::new("/stage/root"));
                let snapshot = |(i, step): (usize, &RootStep)| {
                    matches!(step, RootStep::SnapshotGrants).then_some(i)
                };
                let at: Vec<usize> = steps.iter().enumerate().filter_map(snapshot).collect();
                let want: &[usize] = if reads.is_empty() && writes.is_empty() {
                    &[]
                } else {
                    &[0]
                };
                let checked = ensure(at == want, || format!("snapshots at {at:?}, not {want:?}"));
                inputs.check(&policy, checked);
            }
        }
    }
    inputs.finish();
}

/// The stage moves under `/.old_root` only after a pivot, and after a pivot the plan mounts a
/// private `/proc` before it detaches the old root and enters the workspace.
#[test]
fn only_a_successful_pivot_moves_the_stage_and_proc_precedes_detach() {
    // Every path of depth 19 over a and b as the stage and as the workspace:
    // 1,048,575 inputs, 3.2 s in a debug build.
    const DEPTH: usize = 19;
    let mut inputs = Inputs::new("cleanup_path and after_pivot");
    for path in every_path(&["a", "b"], DEPTH) {
        inputs.check(&path, violation(&path));
    }
    inputs.finish();

    fn violation(path: &Path) -> Result<(), String> {
        use AfterPivot::*;
        let moved = rebased(Path::new("/.old_root"), path, 1);
        let kept = cleanup_path(path, false);
        let pivoted = cleanup_path(path, true);
        ensure(kept == path && pivoted == moved, || {
            format!("cleans {kept:?} before and {pivoted:?} after a pivot")
        })?;
        let proc = MountSpec {
            source: Path::new("proc"),
            target: "/proc".into(),
            fs_type: "proc",
            flags: RW | MsFlags::MS_NOEXEC,
            options: "",
        };
        let want = [
            Chdir(Path::new("/")),
            ProcOrEmpty(proc),
            DetachOldRoot(Path::new("/.old_root")),
            Chdir(path),
        ];
        let got = after_pivot(path);
        ensure(got == want, || {
            format!("after the pivot {got:?}, not {want:?}")
        })
    }
}

/// The walk skips a protected name or a target at or under a protected path, then a target
/// outside the workspace, both without a stat, and descends only into a directory that holds a
/// protected path.
#[test]
fn the_walk_descends_through_ancestors_and_never_follows_aliases_into_protection() {
    // Names and targets among the 31 paths of depth 4 over a and b, up to 2 of them protected,
    // the workspace /, /a or /b, each kind: 2,865,702 inputs, 7.0 s in a debug build.
    const DEPTH: usize = 4;
    const PROTECTED: usize = 2;
    let places = every_path(&["a", "b"], DEPTH);
    let workspaces = every_path(&["a", "b"], 1);
    let mut inputs = Inputs::new("carve");
    for protected in every_set(&places, PROTECTED) {
        for cwd in &workspaces {
            for path in &places {
                for canon in &places {
                    for directory in [false, true] {
                        let mut stats = 0;
                        let got = carve(path, canon, cwd, &protected, || {
                            stats += 1;
                            directory
                        });
                        let skip = protected.contains(path)
                            || protected.iter().any(|p| canon.starts_with(p));
                        let escape = !skip && !canon.starts_with(cwd);
                        let holds = protected.iter().any(|p| p.starts_with(canon));
                        let want = match (skip, escape, directory && holds) {
                            (true, _, _) => Carve::Skip,
                            (_, true, _) => Carve::Escape,
                            (_, _, true) => Carve::Descend,
                            _ => Carve::Grant,
                        };
                        let asked = usize::from(!skip && !escape);
                        let checked = ensure(got == want && stats == asked, || {
                            format!("{got:?} after {stats} stats, not {want:?} after {asked}")
                        });
                        inputs.check((&protected, cwd, path, canon, directory), checked);
                    }
                }
            }
        }
    }
    inputs.finish();
}

/// A host write is shadowed exactly when a protected path lies at or under its canonical path,
/// and `partial` gives `/tmp` and each write grant's first source a host write that carries the
/// protected set.
#[test]
fn host_writes_check_canonical_ancestors_including_tmp() {
    // Canonical paths among the 255 paths of depth 7 over a and b with up to 2 of them
    // protected, then up to 2 write grants among /, /a and /b with up to 1 source entry and no
    // or one protected path: 8,323,455 + 104 inputs, 6.1 s in a debug build.
    const DEPTH: usize = 7;
    const PROTECTED: usize = 2;
    const WRITES: usize = 2;
    let places = every_path(&["a", "b"], DEPTH);
    let mut inputs = Inputs::new("shadows_protection and host writes");
    for protected in &every_set(&places, PROTECTED) {
        for canon in &places {
            let want = protected.iter().any(|p| p.starts_with(canon));
            let got = shadows_protection(canon, protected);
            inputs.check((protected, canon), ensure(got == want, || format!("{got}")));
        }
    }
    let names = every_path(&["a", "b"], 1);
    let entries: Vec<_> = names
        .iter()
        .map(|name| (name.clone(), "/s".into()))
        .collect();
    let entry_lists: Vec<_> = every_list(&entries, 1).collect();
    let sets = landlock_sets();
    let mut policy = parsed(json!({"isolation": "partial"})).policy;
    for protected in [HashSet::new(), HashSet::from([PathBuf::from("/ws/p")])] {
        for sources in &entry_lists {
            policy.grant_sources.clone_from(sources);
            for writes in every_list(&names, WRITES) {
                policy.extra_rw_paths = writes;
                let rules = sets.partial_rules(&policy, &protected);
                let got: Vec<_> = rules
                    .into_iter()
                    .filter_map(|rule| match rule {
                        FsRule::HostWrite(path, access, set) => Some((path, access, set)),
                        _ => None,
                    })
                    .collect();
                let grants = policy.extra_rw_paths.iter();
                let want: Vec<_> = std::iter::once(Path::new("/tmp"))
                    .chain(grants.map(|name| first_source(&policy, name)))
                    .map(|path| (path, sets.all, &protected))
                    .collect();
                let checked = ensure(got == want, || format!("{got:?}, not {want:?}"));
                inputs.check((&policy, &protected), checked);
            }
        }
    }
    inputs.finish();
}

/// Under both levels no rule grants device creation, every read rule grants read and execute, and
/// only the workspace, `/tmp`, the private `/dev/shm` and devpts, the device sinks, the explicit
/// devices and each write grant get more.
#[test]
fn only_defaults_and_policy_writes_get_more_than_read_and_execute() {
    // Up to 2 read and 2 write grants among the 7 paths of depth 2 over a and b, up to 1 source
    // entry, a tool and a device each present or not, both levels: 207,936 inputs, 4.3 s in a
    // debug build.
    const GRANTS: usize = 2;
    let names = every_path(&["a", "b"], 2);
    let grant_lists: Vec<_> = every_list(&names, GRANTS).collect();
    let entries: Vec<_> = names
        .iter()
        .map(|name| (name.clone(), "/s".into()))
        .collect();
    let entry_lists: Vec<_> = every_list(&entries, 1).collect();
    let sets = landlock_sets();
    let protected = HashSet::new();
    let mut inputs = Inputs::new("Landlock rights");
    for level in ["full", "partial"] {
        let mut policy = parsed(json!({"isolation": level})).policy;
        for extras in 0..4 {
            let tool = (extras & 1 != 0).then(|| PathBuf::from("/tool"));
            let device = (extras & 2 != 0).then(|| PathBuf::from("/dev/fuse"));
            policy.tool_paths = tool.into_iter().collect();
            policy.extra_device_paths = device.into_iter().collect();
            for sources in &entry_lists {
                policy.grant_sources.clone_from(sources);
                for reads in &grant_lists {
                    policy.extra_ro_paths.clone_from(reads);
                    for writes in &grant_lists {
                        policy.extra_rw_paths.clone_from(writes);
                        let rules = if level == "full" {
                            sets.full_rules(&policy)
                        } else {
                            sets.partial_rules(&policy, &protected)
                        };
                        let checked = violation(&policy, level == "full", &sets, &rules);
                        inputs.check(&policy, checked);
                    }
                }
            }
        }
    }
    inputs.finish();

    fn violation<'p>(
        policy: &'p Policy,
        full: bool,
        sets: &LandlockSets,
        rules: &[FsRule<'p>],
    ) -> Result<(), String> {
        use AccessFs::*;
        let read = ReadFile | ReadDir | Execute;
        let at = |name: &'p Path| {
            if full {
                name
            } else {
                first_source(policy, name)
            }
        };
        let mut more = vec![
            (policy.cwd.as_path(), sets.all),
            (Path::new("/tmp"), sets.all),
        ];
        let sinks = ["/dev/null", "/dev/zero", "/dev/full"];
        more.extend(sinks.map(|path| (Path::new(path), BitFlags::from(WriteFile))));
        let devices = policy.extra_device_paths.iter();
        more.extend(devices.map(|path| (path.as_path(), read | WriteFile)));
        more.extend(
            policy
                .extra_rw_paths
                .iter()
                .map(|name| (at(name), sets.all)),
        );
        let mut plain = ["/usr", "/bin", "/sbin", "/lib", "/lib64", "/etc"]
            .map(Path::new)
            .to_vec();
        plain.extend(policy.extra_ro_paths.iter().map(|name| at(name)));
        plain.extend(policy.tool_paths.iter().map(PathBuf::as_path));
        if full {
            more.extend([
                (Path::new("/dev/shm"), sets.all),
                (Path::new("/dev/pts"), ReadFile | WriteFile),
            ]);
            plain.push(Path::new("/dev"));
        }
        let mut got_more = Vec::new();
        let mut got_plain = Vec::new();
        for rule in rules {
            let (path, access) = path_and_access(rule);
            let creates = access.intersects(MakeChar | MakeBlock);
            ensure(!creates, || format!("{rule:?} grants device creation"))?;
            if !read.contains(access) {
                got_more.push((path, access));
            } else if access == read {
                got_plain.push(path);
            }
        }
        for list in [&mut more, &mut got_more] {
            list.sort_by_key(|&(path, access)| (path, access.bits()));
        }
        plain.sort_unstable();
        got_plain.sort_unstable();
        ensure(got_more == more, || {
            format!("rules past read {got_more:?}, not {more:?}")
        })?;
        ensure(got_plain == plain, || {
            format!("read rules {got_plain:?}, not {plain:?}")
        })
    }
}

/// `full` puts its rules at the grant names and `partial` at each grant's first source, each level
/// in the order of its fixed rules and the policy lists, and a protected path turns the workspace
/// write of `partial` into a read and a walk.
#[test]
fn full_opens_mount_names_and_partial_opens_the_first_sources_in_rule_order() {
    // Up to 2 read and 2 write grants among /, /a and /b; up to 3 source entries from those to
    // /s or /t; up to 2 copies of a device; a tool or not; then a protected path or not under
    // partial: 787,878 inputs, 5.9 s in a debug build.
    const GRANTS: usize = 2;
    const ENTRIES: usize = 3;
    const DEVICES: usize = 2;
    let names = every_path(&["a", "b"], 1);
    let grant_lists: Vec<_> = every_list(&names, GRANTS).collect();
    let entries: Vec<_> = names
        .iter()
        .flat_map(|name| ["/s", "/t"].map(|source| (name.clone(), PathBuf::from(source))))
        .collect();
    let entry_lists: Vec<_> = every_list(&entries, ENTRIES).collect();
    let device_lists: Vec<_> = every_list(&[PathBuf::from("/dev/a")], DEVICES).collect();
    let protected_sets = [HashSet::new(), HashSet::from([PathBuf::from("/ws/.git")])];
    let sets = landlock_sets();
    let mut policy = parsed(json!({})).policy;
    let mut inputs = Inputs::new("Landlock rule order");
    for tools in [vec![], vec![PathBuf::from("/tool")]] {
        policy.tool_paths = tools;
        for devices in &device_lists {
            policy.extra_device_paths.clone_from(devices);
            for sources in &entry_lists {
                policy.grant_sources.clone_from(sources);
                for reads in &grant_lists {
                    policy.extra_ro_paths.clone_from(reads);
                    for writes in &grant_lists {
                        policy.extra_rw_paths.clone_from(writes);
                        let got = sets.full_rules(&policy);
                        let want = full_rules(&policy, &sets);
                        let checked = ensure(got == want, || format!("{got:?}, not {want:?}"));
                        inputs.check((&policy, "full"), checked);
                        for protected in &protected_sets {
                            let got = sets.partial_rules(&policy, protected);
                            let want = partial_rules(&policy, &sets, protected);
                            let checked = ensure(got == want, || format!("{got:?}, not {want:?}"));
                            inputs.check((&policy, "partial", protected), checked);
                        }
                    }
                }
            }
        }
    }
    inputs.finish();

    fn full_rules<'a>(policy: &'a Policy, sets: &LandlockSets) -> Vec<FsRule<'a>> {
        use AccessFs::*;
        use FsRule::*;
        let fixed = |path: &'static str, access| Optional(Path::new(path), access, path);
        let mut rules = vec![
            Required(Path::new("/"), ReadDir.into(), "root listing"),
            Optional(&policy.cwd, sets.all, "cwd"),
            fixed("/tmp", sets.all),
            fixed("/dev/shm", sets.all),
            fixed("/proc", ReadFile | ReadDir),
        ];
        for path in ["/usr", "/bin", "/sbin", "/lib", "/lib64", "/etc", "/dev"] {
            rules.push(fixed(path, sets.read));
        }
        rules.push(fixed("/dev/pts", ReadFile | WriteFile));
        rules.extend(
            policy
                .tool_paths
                .iter()
                .map(|path| Optional(path, sets.read, "tool")),
        );
        for path in ["/dev/null", "/dev/zero", "/dev/full"] {
            rules.push(fixed(path, WriteFile.into()));
        }
        let device = sets.read | WriteFile;
        let devices = policy.extra_device_paths.iter();
        rules.extend(devices.map(|path| OptionalWithPath(path, device, "dev")));
        let reads = policy.extra_ro_paths.iter();
        rules.extend(reads.map(|name| OptionalWithPath(name, sets.read, "ro")));
        let writes = policy.extra_rw_paths.iter();
        rules.extend(writes.map(|name| OptionalWithPath(name, sets.all, "rw")));
        rules
    }

    fn partial_rules<'a>(
        policy: &'a Policy,
        sets: &LandlockSets,
        protected: &'a HashSet<PathBuf>,
    ) -> Vec<FsRule<'a>> {
        use AccessFs::*;
        use FsRule::*;
        let fixed =
            |path: &'static str, access: AccessFs| Optional(Path::new(path), access.into(), path);
        let cwd = policy.cwd.as_path();
        let mut rules = if protected.is_empty() {
            vec![OptionalWithPath(cwd, sets.all, "rw cwd")]
        } else {
            vec![
                OptionalWithPath(cwd, sets.read, "r cwd"),
                Walk(cwd, sets.all, protected),
            ]
        };
        let devices = policy.extra_device_paths.iter();
        rules.extend(devices.map(|path| HostDevice(path, sets.read | WriteFile)));
        rules.push(HostWrite(Path::new("/tmp"), sets.all, protected));
        let writes = policy.extra_rw_paths.iter();
        rules.extend(writes.map(|name| HostWrite(first_source(policy, name), sets.all, protected)));
        for path in ["/usr", "/bin", "/sbin", "/lib", "/lib64", "/etc"] {
            rules.push(OptionalWithPath(Path::new(path), sets.read, "ro"));
        }
        let reads = policy.extra_ro_paths.iter();
        rules.extend(
            reads.map(|name| OptionalWithPath(first_source(policy, name), sets.read, "ro")),
        );
        rules.extend(
            policy
                .tool_paths
                .iter()
                .map(|path| OptionalWithPath(path, sets.read, "ro")),
        );
        for path in [
            "/dev/null",
            "/dev/zero",
            "/dev/urandom",
            "/dev/random",
            "/dev/full",
        ] {
            rules.push(fixed(path, ReadFile));
        }
        for path in ["/dev/null", "/dev/zero", "/dev/full"] {
            rules.push(fixed(path, WriteFile));
        }
        rules
    }
}

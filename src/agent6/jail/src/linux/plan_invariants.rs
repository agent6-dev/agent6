// SPDX-License-Identifier: Apache-2.0
//! Planning invariants, including pins on kernel adapter guards.

use super::*;
use serde::Deserialize;
use serde_json::{json, Value};
use SetupStep::*;

pub(super) fn parsed(mut policy: Value) -> Plan {
    policy["cwd"] = json!("/ws");
    policy["argv"] = json!(["true"]);
    policy["memory_limit_mib"] = json!(0);
    decide(Policy::deserialize(&policy).unwrap_or_else(|e| panic!("{policy}: {e}")))
}

// Pin guards that only exist in the kernel adapters without invoking them.
fn adapter_code(source: &str) -> String {
    source
        .lines()
        .flat_map(|line| line.split("//").next().unwrap().split_whitespace())
        .collect::<Vec<_>>()
        .join(" ")
}

const PAIRS: [(Option<RawFd>, Option<RawFd>); 4] = [
    (None, None),
    (None, Some(5)),
    (Some(7), None),
    (Some(7), Some(5)),
];

/// docs/security.md, Network: "It still gets its own mount, PID, IPC, and UTS namespaces".
/// Owned-process cleanup: "`partial` requests abstract Unix sockets and signals together."
/// "`full` requests abstract Unix sockets alone on the host network and no scopes on other networks."
#[test]
fn namespace_joins_and_filter_scopes_by_level_network_and_descriptors() {
    let user = CloneFlags::CLONE_NEWUSER;
    let net = CloneFlags::CLONE_NEWNET;
    let private = CloneFlags::CLONE_NEWNS
        | CloneFlags::CLONE_NEWPID
        | CloneFlags::CLONE_NEWIPC
        | CloneFlags::CLONE_NEWUTS;
    assert_eq!(HOLDER_FLAGS, user | net);
    let host = [
        Namespaces(Network::Host),
        ForkAndTie,
        OpenSources { mounts: true },
        Root,
        FullRules,
        Scopes(Scope::AbstractUnixSocket.into()),
        Seccomp,
    ];
    let session = [
        Namespaces(Network::Session([(7, user), (5, net)])),
        ForkAndTie,
        OpenSources { mounts: true },
        Root,
        FullRules,
        Seccomp,
    ];
    let alone = [
        Namespaces(Network::Private),
        ForkAndTie,
        OpenSources { mounts: true },
        Root,
        FullRules,
        Seccomp,
    ];
    let partial = [
        OpenSources { mounts: false },
        HomeLinks,
        PartialRules,
        Scopes(Scope::AbstractUnixSocket | Scope::Signal),
        Seccomp,
    ];

    for (network, full, fresh) in [
        ("host", &host[..], private | user),
        ("session", &session, private),
        ("none", &alone, private | user | net),
    ] {
        for (level, expected) in [
            ("full", full),
            ("partial", &partial),
            ("none", &[Unconfined]),
        ] {
            let plan = parsed(json!({"isolation": level, "network": network}));
            for (user_fd, net_fd) in PAIRS {
                let input = format!("{level}/{network} user={user_fd:?} net={net_fd:?}");
                let result = plan.setup_steps(user_fd, net_fd);
                if network == "session" && (user_fd.is_none() || net_fd.is_none()) {
                    assert_eq!(
                        result,
                        Err("network = session needs --userns-fd and --netns-fd".into()),
                        "{input}"
                    );
                    continue;
                }
                assert_eq!(result.as_deref(), Ok(expected), "{input}");
                if let Ok([Namespaces(ns), ..]) = result.as_deref() {
                    assert_eq!(ns.unshare_flags(), fresh, "{input}");
                }
            }
        }
    }
}

/// docs/security.md, Effective controls, Modes: "No confinement: no namespaces, Landlock or seccomp."
#[test]
fn only_literal_none_opts_out_and_unknown_networks_never_run() {
    let default = parsed(json!({}));
    assert_eq!(default.policy.isolation, "full");
    assert_eq!(
        default.setup_steps(None, None),
        Ok(vec![
            Namespaces(Network::Private),
            ForkAndTie,
            OpenSources { mounts: true },
            Root,
            FullRules,
            Seccomp,
        ])
    );
    for level in ["", "None", "none ", "auto", "container", "other"] {
        let plan = parsed(json!({"isolation": level}));
        assert_eq!(
            plan.setup_steps(None, None),
            Err(format!("unknown sandbox isolation: {level}")),
            "isolation={level:?}"
        );
    }
    for level in ["full", "partial", "none"] {
        let plan = parsed(json!({"isolation": level, "network": "invalid"}));
        for (user, net) in PAIRS {
            assert_eq!(
                plan.setup_steps(user, net),
                Err("unknown network: invalid".into()),
                "{level}/invalid user={user:?} net={net:?}"
            );
        }
    }
}

/// docs/security.md, Network: "Its members reach each other and nothing off the box."
/// Devices and processes: "the private mount namespace".
#[test]
fn only_fresh_networks_raise_loopback_and_every_mount_tree_is_private() {
    let code = adapter_code(include_str!("namespaces.rs"));
    let (holder, setup) = code.split_once("pub fn setup_namespaces").unwrap();
    assert!(holder.contains("if let Err(e) = unshare(plan::HOLDER_FLAGS) {"));
    assert!(holder.contains("if let Err(e) = bring_loopback_up() {"));
    assert!(setup.contains(
        "if matches!(network, Network::Private) { bring_loopback_up()?; } make_mounts_private() }"
    ));
    assert_eq!(setup.matches("bring_loopback_up()").count(), 1);
    assert!(setup.contains(
        r#"mount( Some(""), "/", Some(""), MsFlags::MS_REC | MsFlags::MS_PRIVATE, Some(""), )"#
    ));
}

/// docs/security.md, Effective controls: "under `partial` Landlock is the only filesystem boundary."
#[test]
fn partial_rejects_not_enforced_but_accepts_partial_enforcement() {
    let session = adapter_code(include_str!("mod.rs"));
    assert!(session.contains("Rules::Full(rules) => landlock::restrict(rules, false),"));
    assert!(session.contains("Rules::Partial(rules) => landlock::restrict(rules, true),"));
    let enforcement = adapter_code(include_str!("landlock.rs"));
    assert_eq!(enforcement.matches("status.ruleset").count(), 1);
    assert!(enforcement.contains(
        "if required && status.ruleset == landlock::RulesetStatus::NotEnforced { return Err("
    ));
}

/// docs/security.md, Effective controls, Modes: "one uid, the operator's own".
#[test]
fn each_id_maps_to_itself_in_one_entry_even_for_root() {
    let cases = [
        (0, "0 0 1\n"),
        (1000, "1000 1000 1\n"),
        (1001, "1001 1001 1\n"),
        (65534, "65534 65534 1\n"),
    ];
    for (uid, user) in cases {
        for (gid, group) in cases {
            let maps = [id_map(uid), id_map(gid)];
            assert_eq!(maps, [user, group], "uid={uid} gid={gid}");
        }
    }
}

/// docs/security.md, Network: "a joiner enters that user namespace too."
#[test]
fn only_the_holder_and_fresh_user_namespaces_write_id_maps() {
    let code = adapter_code(include_str!("namespaces.rs"));
    let (holder, setup) = code.split_once("pub fn setup_namespaces").unwrap();
    assert!(holder.contains("let (uid, gid) = (getuid().as_raw(), getgid().as_raw());"));
    assert!(setup.contains("let uid = getuid().as_raw(); let gid = getgid().as_raw();"));
    let (_, fresh) = setup
        .split_once("if !matches!(network, Network::Session(_)) {")
        .expect("session join must skip id maps");
    let (writes, _) = fresh.split_once(" } ").expect("end of id map guard");
    for id in ["uid", "gid"] {
        let path = format!("/proc/self/{id}_map");
        let write = format!(r#"fs::write("{path}", plan::id_map({id}))"#);
        assert!(holder.contains(&write), "holder: {write}");
        assert!(writes.contains(&write), "fresh user namespace: {write}");
        assert_eq!(
            setup.matches(&path).count(),
            1,
            "{path} outside fresh setup"
        );
    }
}

/// docs/security.md, Devices and processes, Seccomp: "The filter returns `EPERM` for 37 syscalls".
#[test]
fn the_unconditional_denials_include_pidfd_getfd_but_not_pidfd_open() {
    let mut expected = [
        libc::SYS_add_key,
        libc::SYS_adjtimex,
        libc::SYS_bpf,
        libc::SYS_clock_adjtime,
        libc::SYS_clock_settime,
        libc::SYS_delete_module,
        libc::SYS_finit_module,
        libc::SYS_fsconfig,
        libc::SYS_fsmount,
        libc::SYS_fsopen,
        libc::SYS_fspick,
        libc::SYS_init_module,
        libc::SYS_io_uring_setup,
        libc::SYS_kcmp,
        // Linux kexec_file_load: asm-generic/unistd.h and asm/unistd_64.h.
        #[cfg(target_arch = "aarch64")]
        294,
        #[cfg(target_arch = "x86_64")]
        320,
        #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
        libc::SYS_kexec_file_load,
        libc::SYS_kexec_load,
        libc::SYS_keyctl,
        libc::SYS_mount,
        libc::SYS_mount_setattr,
        libc::SYS_move_mount,
        libc::SYS_open_tree,
        467, // open_tree_attr on both supported architectures
        libc::SYS_perf_event_open,
        libc::SYS_pidfd_getfd,
        libc::SYS_pivot_root,
        libc::SYS_process_vm_readv,
        libc::SYS_process_vm_writev,
        libc::SYS_ptrace,
        libc::SYS_reboot,
        libc::SYS_request_key,
        libc::SYS_setns,
        libc::SYS_settimeofday,
        libc::SYS_swapoff,
        libc::SYS_swapon,
        libc::SYS_umount2,
        libc::SYS_unshare,
        libc::SYS_userfaultfd,
    ];
    let mut actual = DENIED_SYSCALLS.to_vec();
    actual.sort_unstable();
    expected.sort_unstable();
    assert!(!actual.contains(&libc::SYS_pidfd_open));
    assert_eq!(
        actual,
        expected,
        "{} syscall numbers",
        std::env::consts::ARCH
    );
}

/// docs/security.md, Devices and processes, Seccomp: "`openat2` puts the mode behind a pointer
/// the filter cannot inspect."
#[test]
fn only_scalar_mode_arguments_are_checked_at_their_linux_positions() {
    let mut expected = [
        #[cfg(not(target_arch = "aarch64"))]
        (libc::SYS_chmod, 1, None),
        #[cfg(not(target_arch = "aarch64"))]
        (libc::SYS_creat, 1, None),
        (libc::SYS_fchmod, 1, None),
        (libc::SYS_fchmodat, 2, None),
        (452, 2, None), // fchmodat2 on both supported architectures
        #[cfg(not(target_arch = "aarch64"))]
        (libc::SYS_mknod, 1, None),
        (libc::SYS_mknodat, 2, None),
        #[cfg(not(target_arch = "aarch64"))]
        (libc::SYS_open, 2, Some((1, libc::O_CREAT))),
        #[cfg(not(target_arch = "aarch64"))]
        (libc::SYS_open, 2, Some((1, libc::O_TMPFILE))),
        (libc::SYS_openat, 3, Some((2, libc::O_CREAT))),
        (libc::SYS_openat, 3, Some((2, libc::O_TMPFILE))),
    ];
    let mut actual = setid_writes();
    actual.sort_unstable();
    expected.sort_unstable();
    assert!(!actual.iter().any(|row| row.0 == libc::SYS_openat2));
    assert_eq!(
        actual,
        expected,
        "{} mode arguments",
        std::env::consts::ARCH
    );
}

/// docs/security.md, Secrets and `connect`: "The jail sets `HOME`, `PATH`, `PYTHONDONTWRITEBYTECODE`,
/// `UV_NO_SYNC` and any configured git identity."
#[test]
fn child_environment_preserves_every_pair_and_defaults_only_missing_keys() {
    use std::ffi::OsStr;

    let path = ("PATH", "/usr/bin:/bin");
    let home = ("HOME", "/home");
    let custom_path = ("PATH", "/tools");
    let custom_home = ("HOME", "/work");
    let empty_path = ("PATH", "");
    let empty_home = ("HOME", "");
    let other = ("PYTHONPATH", "/lib");
    for (input, appended) in [
        (vec![], vec![path, home]),
        (vec![other, ("home", "ignored")], vec![path, home]),
        (vec![custom_path], vec![home]),
        (vec![custom_home], vec![path]),
        (vec![custom_home, other, custom_path], vec![]),
        (vec![empty_path], vec![home]),
        (vec![empty_home], vec![path]),
        (vec![empty_path, empty_home], vec![]),
        (vec![empty_home, other, custom_home], vec![path]),
        (vec![custom_path, other, empty_path], vec![home]),
    ] {
        let plan = parsed(json!({"env": input}));
        let child = plan.policy.child_spec();
        let expected: Vec<_> = input
            .iter()
            .chain(&appended)
            .map(|(key, value)| (OsStr::new(key), OsStr::new(value)))
            .collect();
        assert_eq!(
            child.environment().collect::<Vec<_>>(),
            expected,
            "env={input:?}"
        );
    }
}

const RW: MsFlags = MsFlags::MS_NOSUID.union(MsFlags::MS_NODEV);
const RO: MsFlags = RW.union(MsFlags::MS_RDONLY);

fn grant_binds<'a>(
    policy: &'a Policy,
    pass: paths::GrantPass,
    masks: &'a [PathBuf],
    exists: impl FnMut(&Path) -> bool,
) -> Vec<(&'a Path, PathBuf, MsFlags)> {
    pass.grants(policy, masks, exists)
        .map(|result| {
            let grant = result.unwrap_or_else(|e| panic!("{policy:?}: {e}"));
            let target = grant
                .target(Path::new("/stage/root"))
                .unwrap_or_else(|e| panic!("{policy:?}: {e}"));
            (grant.source, target, grant.floor())
        })
        .collect()
}

fn check_adapter(source: &str, guards: &[&str]) {
    let code = adapter_code(source);
    for guard in guards {
        assert!(code.contains(guard), "missing adapter guard: {guard}");
    }
}

mod floors {
    use super::*;

    /// docs/security.md, Devices and processes, Mount flags: "ordinary binds and their submounts".
    #[test]
    fn each_floor_is_set_whole_and_only_read_only_is_ever_cleared() {
        let attributes = [
            (MsFlags::MS_RDONLY, libc::MOUNT_ATTR_RDONLY),
            (MsFlags::MS_NOSUID, libc::MOUNT_ATTR_NOSUID),
            (MsFlags::MS_NODEV, libc::MOUNT_ATTR_NODEV),
            (MsFlags::MS_NOEXEC, libc::MOUNT_ATTR_NOEXEC),
        ];
        let other = MsFlags::MS_BIND | MsFlags::MS_REC | MsFlags::MS_NOATIME | MsFlags::MS_RELATIME;
        for picks in 0..16 {
            let mut floor = MsFlags::empty();
            let mut set = 0;
            for (i, (flag, attribute)) in attributes.into_iter().enumerate() {
                if picks & (1 << i) != 0 {
                    floor |= flag;
                    set |= attribute;
                }
            }
            let clear = libc::MOUNT_ATTR_RDONLY & !set;
            assert_eq!(floor_attributes(floor), (set, clear), "floor={floor:?}");
            assert_eq!(
                floor_attributes(floor | other),
                (set, clear),
                "floor={floor:?}"
            );
        }
    }

    /// docs/security.md, Devices and processes, Mount flags: "`nosuid` and `nodev` to the private root".
    /// "Private devpts uses `nosuid` and `noexec`; `/proc` also has `noexec`."
    #[test]
    fn only_the_workspace_tree_is_writable() {
        let policy = &parsed(json!({"tool_paths": ["/tmp/bin", "/opt/tool"]})).policy;
        let stage = Path::new("/stage");
        let root = Path::new("/stage/root");
        let mut trees = Vec::new();
        let mut mounts = Vec::new();
        for step in root_steps(policy, stage, root) {
            match step {
                RootStep::Tree(bind, floor, _) => {
                    assert_eq!(
                        bind.flags,
                        MsFlags::MS_BIND | MsFlags::MS_REC,
                        "{policy:?} {bind:?}"
                    );
                    trees.push((bind.source, floor));
                }
                RootStep::Mount(m) => mounts.push((m.target, m.fs_type, m.flags)),
                _ => {}
            }
        }
        let read = |name| (Path::new(name), RO);
        assert_eq!(
            trees,
            [
                read("/usr"),
                read("/bin"),
                read("/sbin"),
                read("/lib"),
                read("/lib64"),
                read("/etc/alternatives"),
                read("/etc/fonts"),
                read("/tmp/bin"),
                read("/opt/tool"),
                (Path::new("/ws"), RW)
            ],
            "{policy:?}"
        );
        assert_eq!(
            mounts,
            [
                (stage.into(), "tmpfs", RW),
                (stage.into(), "", MsFlags::MS_UNBINDABLE),
                (root.into(), "tmpfs", RW),
                (root.join("tmp"), "tmpfs", RW),
                (root.join("dev/shm"), "tmpfs", RW),
                (
                    root.join("dev/pts"),
                    "devpts",
                    MsFlags::MS_NOSUID | MsFlags::MS_NOEXEC
                ),
            ],
            "{policy:?}"
        );
        let pivot = after_pivot(&policy.cwd);
        assert!(
            matches!(&pivot[1], AfterPivot::ProcOrEmpty(m) if m.flags == RW | MsFlags::MS_NOEXEC),
            "{policy:?} {pivot:?}"
        );
    }

    /// docs/security.md, Devices and processes, Mount flags: "including grants
    /// reopened through a mask".
    #[test]
    fn aliases_do_not_take_each_others_floor() {
        let root = Path::new("/stage/root");
        let masks = [PathBuf::from("/masked")];
        let r = || (Path::new("/real"), root.join("masked/r"), RO);
        let w = || (Path::new("/real"), root.join("masked/w"), RW);
        for (reads, writes, expected) in [
            (vec![], vec![], vec![]),
            (vec!["/masked/r"], vec![], vec![r(), r()]),
            (vec![], vec!["/masked/w"], vec![w(), w()]),
            (
                vec!["/masked/r"],
                vec!["/masked/w"],
                vec![r(), w(), w(), r()],
            ),
        ] {
            let policy = &parsed(json!({
                "extra_ro_paths": reads, "extra_rw_paths": writes,
                "grant_sources": [["/masked/r", "/real"], ["/masked/w", "/real"]]
            }))
            .policy;
            let mut binds = Vec::new();
            for step in root_steps(policy, Path::new("/stage"), root) {
                if let RootStep::Grants(pass) = step {
                    binds.extend(grant_binds(policy, pass, &masks, |_| true));
                }
            }
            assert_eq!(binds, expected, "{policy:?} sources present");
        }
    }

    /// docs/security.md, Devices and processes, Mount flags: "clones the source of each
    /// bind with its nested mounts, sets the flags on the whole clone, then attaches it".
    #[test]
    fn the_flags_go_onto_the_whole_clone_before_it_is_attached() {
        let mounts = adapter_code(include_str!("filesystem/mounts.rs"));
        let (_, bind) = mounts.split_once("pub fn bind(").unwrap();
        let (bind, _) = bind.split_once("pub fn attach(").unwrap();
        let places = [
            "if bind.flags.contains(MsFlags::MS_REC) { libc::AT_RECURSIVE as libc::c_uint }",
            "let clone = open_tree(source.as_fd(), whole).map_err(BindError::Bind)?;",
            "if let Err(error) = mount_setattr(clone.as_fd(), whole, attributes) {",
            "return Err(BindError::Submount(nested, error)); } }",
            "attach(clone, point).map_err(BindError::Bind) }",
        ]
        .map(|step| {
            bind.find(step)
                .unwrap_or_else(|| panic!("no {step} in {bind}"))
        });
        assert!(places.is_sorted(), "{places:?} {bind}");
        // No other function clones, sets or attaches.
        let root = include_str!("filesystem.rs");
        let grants = include_str!("filesystem/grants.rs");
        let points = include_str!("filesystem/mount_points.rs");
        for adapter in [root, grants, points].map(adapter_code) {
            for call in ["open_tree(", "mount_setattr(", "move_mount(", "MS_REMOUNT"] {
                assert!(!adapter.contains(call), "{call}");
            }
        }
        check_adapter(
            root,
            &[
                "root.bind(source, tree, Some(floor), point)",
                "root.bind(source, node, None, point)",
                "root.bind(&sources[name], &bind, Some(floor), point)",
            ],
        );
        check_adapter(
            grants,
            &[
                "root.bind(source, &bind, Some(grant.floor()), point)",
                "mounts::bind(source, &bind, Some(floor), point)",
            ],
        );
    }

    /// docs/security.md, Grants and precedence: "A link at a mount point or on the way to it
    /// leaves out a read grant or a tool folder, and fails the launch for every other mount."
    #[test]
    fn only_the_stage_the_root_and_the_old_root_are_reached_by_name() {
        let root = adapter_code(include_str!("filesystem.rs"));
        let grants = adapter_code(include_str!("filesystem/grants.rs"));
        let (_, build) = root.split_once("fn mount_own(").unwrap();
        for (call, places) in [
            ("mount(", &["if spec.target == stage => mount("][..]),
            ("open_nofollow(", &["open_nofollow(AT_FDCWD, new_root)?"]),
            ("pivot_root(", &["pivot_root(new_root, &put_old)"]),
            (
                "umount2(",
                &[
                    "umount2(&host_stage, MntFlags::MNT_DETACH)",
                    "umount2(path, MntFlags::MNT_DETACH)",
                ],
            ),
            (
                "fs::",
                &[
                    "CreateRoot => fs::create_dir(new_root)?",
                    "Pivot(put_old) => { fs::create_dir_all(&put_old)?;",
                    "fs::remove_dir(&host_stage)",
                    "fs::remove_dir(path).ok()",
                ],
            ),
            ("chdir(", &[]),
            (".exists()", &[]),
        ] {
            let called = build.match_indices(call).filter(|(at, _)| {
                !build[..*at].ends_with(|c: char| c == '_' || c == ':' || c.is_alphanumeric())
            });
            assert_eq!(called.count(), places.len(), "{call} {build}");
            assert!(places.iter().all(|place| build.contains(place)), "{call}");
            assert!(!grants.contains(&format!(" {call}")), "{call} {grants}");
        }
        // The handle of the root is the one its mount gave, before and after the pivot.
        check_adapter(
            include_str!("filesystem.rs"),
            &[
                "Mount(spec) if spec.target == new_root => Some(mounts::new_file_system(spec)),",
                "mounts::attach(&root.handle, folder).map_err(io_err)?;",
                "Ok(root.handle) }",
                "let root = Root::new(pivoted?, Path::new(\"/\"));",
            ],
        );
    }
}

fn rule_access<'a>(rule: &FsRule<'a>) -> (&'a Path, BitFlags<AccessFs>) {
    use FsRule::*;
    match *rule {
        Required(p, access, _)
        | Optional(p, access, _)
        | OptionalWithPath(p, access, _)
        | HostWrite(p, access, _)
        | Source(p, access, _)
        | SourceWrite(p, access, _)
        | Walk(p, access, _) => (p, access),
    }
}

mod devices {
    use super::*;
    use AccessFs::{Execute, ReadDir, ReadFile, WriteFile};

    const NODES: [&str; 5] = [
        "/dev/null",
        "/dev/zero",
        "/dev/urandom",
        "/dev/random",
        "/dev/full",
    ];
    const SINKS: [&str; 3] = ["/dev/null", "/dev/zero", "/dev/full"];

    /// docs/security.md, Devices and processes: "Both levels grant reads of `/dev/null`,
    /// `/dev/zero`, `/dev/urandom`, `/dev/random` and `/dev/full`".
    /// Mount flags: "Bound device nodes, including explicit grants, keep their source flags".
    #[test]
    fn only_explicit_nodes_need_validation_before_the_plain_bind() {
        use RootStep::*;
        let root = Path::new("/stage/root");
        let bind = |path| MountSpec {
            source: Path::new(path),
            target: PathBuf::from(format!("/stage/root{path}")),
            fs_type: "",
            flags: MsFlags::MS_BIND,
            options: "",
        };
        for extra in [
            vec![],
            vec!["/dev/fuse", "/dev/dri/renderD128", "/dev/fuse"],
        ] {
            let policy = &parsed(json!({"extra_device_paths": extra})).policy;
            let steps = root_steps(policy, Path::new("/stage"), root);
            let devices: Vec<_> = steps
                .into_iter()
                .filter(|s| matches!(s, DeviceIfPresent(_) | CheckedDevice(_)))
                .collect();
            let mut expected = Vec::from(NODES.map(|p| DeviceIfPresent(bind(p))));
            expected.extend(extra.into_iter().map(|p| CheckedDevice(bind(p))));
            assert_eq!(devices, expected, "{policy:?}");
        }
    }

    /// docs/security.md, Devices and processes: "Landlock allows writes to `null`, `zero` and `full`".
    /// "`partial` grants no `/proc`, `/dev/shm` or `/dev/pts` by default."
    #[test]
    fn only_the_private_root_grants_the_device_tree_shm_pts_and_proc() {
        use FsRule::*;
        let sets = landlock_sets();
        let read = ReadFile | ReadDir | Execute;
        let protected = HashSet::new();
        for extra in [vec![], vec!["/dev/fuse", "/dev/dri/renderD128"]] {
            for level in ["full", "partial"] {
                let policy =
                    &parsed(json!({"isolation": level, "extra_device_paths": extra})).policy;
                let (rules, expected) = if level == "full" {
                    let mut rules = vec![
                        fixed("/dev/shm", sets.all),
                        fixed("/proc", ReadFile | ReadDir),
                        fixed("/dev", read),
                        fixed("/dev/pts", ReadFile | WriteFile),
                    ];
                    rules.extend(SINKS.map(|p| fixed(p, WriteFile)));
                    rules.extend(
                        extra
                            .iter()
                            .map(|p| Source(Path::new(p), read | WriteFile, "dev")),
                    );
                    (sets.full_rules(policy), rules)
                } else {
                    let mut rules: Vec<_> = extra
                        .iter()
                        .map(|p| Source(Path::new(p), read | WriteFile, "dev"))
                        .collect();
                    rules.extend(NODES.map(|p| fixed(p, ReadFile)));
                    rules.extend(SINKS.map(|p| fixed(p, WriteFile)));
                    (sets.partial_rules(policy, &protected), rules)
                };
                let selected: Vec<_> = rules
                    .into_iter()
                    .filter(|rule| {
                        let (p, _) = rule_access(rule);
                        p.starts_with("/dev") || p.starts_with("/proc")
                    })
                    .collect();
                assert_eq!(selected, expected, "{policy:?}");
            }
        }
    }

    /// docs/security.md, Devices and processes: "Each must be a character or block device".
    #[test]
    fn a_configured_node_is_bound_from_the_handle_the_open_checked() {
        check_adapter(
            include_str!("sources.rs"),
            &[
                "if source.kind == SourceKind::Device && !fstat(handle).is_ok_and(is_device) { \
               return Err(",
            ],
        );
        check_adapter(
            include_str!("filesystem.rs"),
            &["CheckedDevice(node) => bind_device(&mut root, &sources[node.source], &node)?,"],
        );
    }

    /// docs/security.md, Devices and processes: "private `/dev/shm` and private devpts at `/dev/pts`"
    /// and "a fresh private `/proc` or leaves it empty on failure, never substituting the host's."
    #[test]
    fn private_filesystems_use_new_instances_and_proc_precedes_detach() {
        use AfterPivot::*;
        use RootStep::*;
        let policy = &parsed(json!({})).policy;
        let root = Path::new("/stage/root");
        let steps = root_steps(policy, Path::new("/stage"), root);
        let private = [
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
        ];
        assert!(
            steps.windows(private.len()).any(|w| w == private),
            "{policy:?} {steps:?}"
        );
        let proc = MountSpec {
            source: Path::new("proc"),
            target: "/proc".into(),
            fs_type: "proc",
            flags: RW | MsFlags::MS_NOEXEC,
            options: "",
        };
        assert_eq!(
            after_pivot(&policy.cwd),
            [
                Chdir(Path::new("/")),
                ProcOrEmpty(proc),
                DetachOldRoot(Path::new("/.old_root")),
                Chdir(&policy.cwd)
            ],
            "{policy:?}"
        );
        let code = adapter_code(include_str!("filesystem.rs"));
        let (_, pivot) = code
            .split_once("for step in plan::after_pivot(&policy.cwd)")
            .unwrap();
        let (mount, _) = pivot.split_once("DetachOldRoot(path) =>").unwrap();
        assert!(
            mount.contains(
                "ProcOrEmpty(spec) => { if let Err(e) = mount_own(&root, &spec) { eprintln!("
            ),
            "{mount}"
        );
        assert_eq!(mount.split_once("\" );").unwrap().1, " } } ", "{mount}");
        assert_eq!(pivot.matches("mount_own(").count(), 1, "{pivot}");
        // A new file system, onto the handle of its mount point.
        assert!(code.contains(
            "let point = root.open(&spec.target)?.handle()?; \
             mounts::mount_new(spec, point).map(drop).map_err(io_err) }"
        ));
    }
}

mod grants {
    use super::*;
    use paths::GrantPass::{Inside, Outside, ThroughMasks};

    /// docs/security.md, Grants and precedence: "In each group read grants precede write grants."
    /// "Protected workspace paths" become "read-only after all grants."
    #[test]
    fn names_choose_the_pass_and_the_first_source_supplies_each_bind() {
        use RootStep::*;
        let mut plan = parsed(json!({
            "extra_ro_paths": ["/p/ws/r", "/p", "/p/ws", "/p/ws2", "/p/ws/r"],
            "extra_rw_paths": ["/p/ws", "/p/other", "/p/ws/r", "/p/ws2"],
            "grant_sources": [["/p/ws/r", "/real"], ["/p/ws/r", "/later"],
                              ["/p/ws2", "/p/ws/in"], ["/p/ws2", "/later"]],
            "extra_protect_paths": ["/p/ws/r"], "hide_paths": ["/p/ws/r/secret"],
            "home": "/tmp/home"
        }));
        plan.prepare_paths("/p/ws".into(), |p| Some(p.to_owned()))
            .unwrap_or_else(|e| panic!("{:?}: {e}", plan.policy));
        let policy = &plan.policy;
        let root = Path::new("/stage/root");
        let steps = root_steps(policy, Path::new("/stage"), root);
        let ws = root.join("p/ws");
        let tail = [
            Grants(Outside),
            Tree(
                paths::recursive_bind(Path::new("/p/ws"), ws.clone()),
                RW,
                TreeFailure::Required,
            ),
            Grants(Inside),
            Protect(&["/p/ws/r".into()], ws),
            Mask(&["/p/ws/r/secret".into()], root.join(".agent6-hidden-file")),
            Grants(ThroughMasks),
            SealMasks,
            HomeLinks(root.join("tmp/home")),
            Pivot(root.join(".old_root")),
        ];
        assert!(steps.ends_with(&tail), "{policy:?} {steps:?}");
        let bind = |src, dst: &str, floor| (Path::new(src), root.join(dst), floor);
        assert_eq!(
            grant_binds(policy, Outside, &[], |_| true),
            [
                bind("/p", "p", RO),
                bind("/p/ws/in", "p/ws2", RO),
                bind("/p/other", "p/other", RW),
                bind("/p/ws/in", "p/ws2", RW),
            ],
            "{policy:?} outside, sources present"
        );
        assert_eq!(
            grant_binds(policy, Inside, &[], |_| true),
            [
                bind("/real", "p/ws/r", RO),
                bind("/p/ws", "p/ws", RO),
                bind("/real", "p/ws/r", RO),
                bind("/p/ws", "p/ws", RW),
                bind("/real", "p/ws/r", RW),
            ],
            "{policy:?} inside, sources present"
        );
    }

    /// docs/security.md, Grants and precedence: "skips absent grant sources and redundant reads under system binds."
    /// "A write under a read-only system bind fails the launch".
    #[test]
    fn system_coverage_checks_components_after_source_existence() {
        for dir in [
            "/usr",
            "/bin",
            "/sbin",
            "/lib",
            "/lib64",
            "/etc/alternatives",
            "/etc/fonts",
        ] {
            for (suffix, covered) in [("", true), ("/child", true), ("2/child", false)] {
                let name = format!("{dir}{suffix}");
                let policy = &parsed(json!({
                    "extra_ro_paths": [name], "extra_rw_paths": [name],
                    "grant_sources": [[name, "/host"], [name, "/fallback"]]
                }))
                .policy;
                for present in [false, true] {
                    let facts = format!("{policy:?} /host present={present}");
                    let mut checked = Vec::new();
                    let result: Vec<_> = Outside
                        .grants(policy, &[], |p| {
                            checked.push(p.to_owned());
                            p != Path::new("/host") || present
                        })
                        .map(|g| g.map(|grant| grant.floor()))
                        .collect();
                    assert_eq!(checked, [Path::new("/host"); 2], "{facts}");
                    let expected = match (present, covered) {
                        (false, _) => vec![],
                        (true, true) => vec![Err(format!(
                            "write grant {name} sits under a read-only system mount"
                        ))],
                        (true, false) => vec![Ok(RO), Ok(RW)],
                    };
                    assert_eq!(result, expected, "{facts}");
                }
            }
        }
    }

    /// docs/security.md, Grants and precedence: "both fail by name" and "A link at a mount point
    /// or on the way to it leaves out a read grant or a tool folder, and fails the launch for
    /// every other mount."
    #[test]
    fn root_and_dev_are_refused_by_name_and_no_bind_goes_through_a_link() {
        use paths::Found;
        use paths::MountPoint::*;
        for (name, refused) in [
            ("/", true),
            ("/dev", true),
            ("/device", false),
            ("/dev/sub", false),
        ] {
            let policy = &parsed(json!({
                "extra_ro_paths": [name], "extra_rw_paths": [name], "grant_sources": [[name, "/real"]]
            })).policy;
            let grants = Outside
                .grants(policy, &[], |_| true)
                .collect::<Result<Vec<_>, _>>()
                .unwrap_or_else(|e| panic!("{policy:?}: {e}"));
            assert_eq!(grants.len(), 2, "{policy:?}");
            for (grant, floor) in grants.iter().zip([RO, RW]) {
                let facts = format!("{policy:?} {grant}");
                let target = grant.target(Path::new("/stage/root"));
                if refused {
                    assert!(
                        target
                            .as_ref()
                            .is_err_and(|e| e.starts_with(&format!("{grant}:"))),
                        "{facts} {target:?}"
                    );
                    continue;
                }
                assert_eq!(target, Ok(format!("/stage/root{name}").into()), "{facts}");
                let missing = grant.mount_point(Found::<u8>::Absent);
                assert_eq!(missing, Ok(Create), "{facts} missing");
                assert_eq!(
                    grant.mount_point(Found::Opened(7)),
                    Ok(Reuse(7)),
                    "{facts} existing"
                );
                for link in [Found::<u8>::LinkAtEnd, Found::LinkOnTheWay] {
                    let place = format!("{facts} {link:?}");
                    let point = grant.mount_point(link);
                    if floor == RO {
                        assert_eq!(point, Ok(Skip), "{place}");
                    } else {
                        assert!(point.is_err(), "{place}: {point:?}");
                    }
                }
            }
        }
    }

    /// docs/security.md, Grants and precedence: "Protected workspace paths" become "read-only after all grants."
    #[test]
    fn protection_binds_only_resolved_workspace_entries() {
        use paths::Protection::*;
        let policy = &parsed(json!({"extra_protect_paths": ["/ws/link"]})).policy;
        let ws = Path::new("/stage/root/ws");
        let source = Path::new("/ws/nested/file");
        for directory in [true, false] {
            let facts = format!("{policy:?} resolved={source:?} directory={directory}");
            let result = paths::protect(&policy.cwd, ws, Some(source), |p| {
                assert_eq!(p, source, "{facts}");
                directory
            });
            assert_eq!(
                result,
                Bind {
                    mount: paths::recursive_bind(source, ws.join("nested/file")),
                    directory,
                    floor: RO,
                },
                "{facts}"
            );
        }
        for resolved in [None, Some(Path::new("/ws2/file")), Some(Path::new("/"))] {
            let result = paths::protect(&policy.cwd, ws, resolved, |p| {
                panic!("{policy:?} unexpected stat {p:?}")
            });
            assert_eq!(
                result,
                resolved.map_or(Skip, Escape),
                "{policy:?} resolved={resolved:?}"
            );
        }
    }

    /// docs/security.md, Grants and precedence: "A tool directory the launcher cannot mount can be absent."
    #[test]
    fn a_tool_folder_that_fails_at_any_step_is_never_attached() {
        let policy = &parsed(json!({"tool_paths": ["/opt/a", "/opt/b"]})).policy;
        let steps = root_steps(policy, Path::new("/stage"), Path::new("/stage/root"));
        let tools: Vec<_> = steps
            .iter()
            .filter_map(|step| match step {
                RootStep::Tree(bind, floor, TreeFailure::SkipFailed) => Some((bind.source, *floor)),
                _ => None,
            })
            .collect();
        assert_eq!(
            tools,
            [(Path::new("/opt/a"), RO), (Path::new("/opt/b"), RO)],
            "{policy:?}"
        );
        // A bind attaches last, so its error means that nothing is there to detach.
        check_adapter(
            include_str!("filesystem.rs"),
            &[
                "Tree(tree, floor, SkipFailed) => { if let Some(source) = sources.get(tree.source) { \
                 bind_tree(&mut root, source, &tree, floor).ok(); } }",
            ],
        );
    }
}

mod masks {
    use super::*;

    /// docs/security.md, Masks and refusals: "It masks a hidden path in every mount that shows it,
    /// whatever name the mount has."
    #[test]
    fn a_hidden_path_is_masked_by_its_real_path_in_every_bind_that_is_attached() {
        let bind = |source: &str, name: &str| paths::Shown {
            source: source.into(),
            name: name.into(),
        };
        let binds = [
            bind("/usr", "/usr"),
            bind("/usr/lib", "/lib"),
            bind("/host/src", "/a"),
            bind("/host/src", "/b"),
        ];
        for (given, real, expected) in [
            (vec![], None, vec![]),
            // A name that leads to nothing, one that no bind shows, and a grant's own name.
            (vec!["/link"], None, vec![]),
            (vec!["/link"], Some("/host"), vec![]),
            (vec!["/link"], Some("/host/src2"), vec![]),
            (vec!["/a/f"], None, vec![]),
            (vec!["/link"], Some("/host/src"), vec!["/a", "/b"]),
            (vec!["/link"], Some("/host/src/f"), vec!["/a/f", "/b/f"]),
            (
                vec!["/link", "/link"],
                Some("/host/src/f"),
                vec!["/a/f", "/b/f"],
            ),
            (
                vec!["/link"],
                Some("/usr/lib/x"),
                vec!["/usr/lib/x", "/lib/x"],
            ),
        ] {
            let mut plan = parsed(json!({"hide_paths": given}));
            let facts = format!("{given:?} /link -> {real:?}");
            let mut checked = Vec::new();
            plan.prepare_paths("/ws".into(), |p| {
                checked.push(p.to_owned());
                real.filter(|_| p == Path::new("/link")).map(PathBuf::from)
            })
            .unwrap_or_else(|e| panic!("{facts}: {e}"));
            let looked: Vec<_> = given.iter().map(PathBuf::from).collect();
            assert_eq!(checked, looked, "{facts}");
            // A trailing slash breaks a file bind even though Path equality ignores it.
            let places = paths::mask_places(&plan.policy.hide_paths, &binds);
            let names: Vec<_> = places.iter().map(|p| p.as_os_str()).collect();
            assert_eq!(names, expected, "{facts}");
        }
        // One function attaches the binds of the host, and notes each that did not fail.
        let points = include_str!("filesystem/mount_points.rs");
        check_adapter(
            points,
            &[
                "mounts::bind(source, bind, floor, point)?; self.shown.push(Shown { \
               source: bind.source.to_owned(), \
               name: Path::new(\"/\").join(self.below(&bind.target)), });",
            ],
        );
        let root = include_str!("filesystem.rs");
        let grants = include_str!("filesystem/grants.rs");
        let attached = [root, grants, points].map(|code| code.matches("mounts::bind(").count());
        assert_eq!(
            attached,
            [0, 1, 1],
            "the one in grants.rs is the empty file of the masks"
        );
        check_adapter(
            root,
            &[
                "Some((name.canonicalize().ok()?, PathFd::new(name).ok()?))",
                "places = paths::mask_places(hidden, &root.shown); \
                 masks = mask_hidden_paths(&root, &places, &empty)?;",
                "pass.grants(policy, &places, |source| sources.contains_key(source))",
            ],
        );
    }

    /// docs/security.md, Masks and refusals: "A hidden file or directory looks empty; writes fail".
    #[test]
    fn mask_kinds_are_late_and_only_file_masks_share_an_unlinked_inode() {
        use paths::Found;
        use paths::MaskStep::*;
        use std::cell::Cell;
        let policy = &parsed(json!({"hide_paths": ["/a", "/b"]})).policy;
        let root = Path::new("/stage/root");
        let empty = root.join(".agent6-hidden-file");
        // The handle of a target is its place in the list.
        let place = |p: &str| usize::from(p == "b");
        let dir = |p: &str| Directory {
            mount: MountSpec {
                source: Path::new("tmpfs"),
                target: root.join(p),
                fs_type: "tmpfs",
                flags: RW | MsFlags::MS_NOEXEC,
                options: "mode=0755",
            },
            point: place(p),
        };
        let file = |p: &str, create| File {
            bind: MountSpec {
                source: &empty,
                target: root.join(p),
                fs_type: "",
                flags: MsFlags::MS_BIND,
                options: "",
            },
            point: place(p),
            create,
            floor: RO | MsFlags::MS_NOEXEC,
        };
        let d = Some(true);
        let f = Some(false);
        for (kinds, expected) in [
            ([None, None], vec![]),
            ([None, d], vec![dir("b")]),
            ([d, None], vec![dir("a")]),
            ([d, d], vec![dir("a"), dir("b")]),
            ([None, f], vec![file("b", true), Unlink(&empty)]),
            ([f, None], vec![file("a", true), Unlink(&empty)]),
            ([d, f], vec![dir("a"), file("b", true), Unlink(&empty)]),
            ([f, d], vec![file("a", true), dir("b"), Unlink(&empty)]),
            (
                [f, f],
                vec![file("a", true), file("b", false), Unlink(&empty)],
            ),
        ] {
            let facts = format!("{policy:?} is_dir={kinds:?}");
            let seen = Cell::new(0);
            let open = |p: &Path| {
                let i = seen.get();
                assert_eq!(p, root.join(["a", "b"][i]), "{facts}");
                seen.set(i + 1);
                Ok(kinds[i].map_or(Found::Absent, |_| Found::Opened(i)))
            };
            let is_dir = |i: &usize| kinds[*i] == d;
            let mut steps = paths::mask_steps(root, &policy.hide_paths, &empty, open, is_dir);
            assert_eq!(seen.get(), 0, "{facts}");
            for (i, step) in expected.into_iter().enumerate() {
                assert_eq!(steps.next(), Some(Ok(step)), "{facts} step={i}");
                if i == 0 && kinds[0].is_some() {
                    assert_eq!(seen.get(), 1, "{facts} second target probed too soon");
                }
            }
            assert_eq!(steps.next(), None, "{facts}");
            assert_eq!(seen.get(), 2, "{facts}");
        }
        // A link ends the start by the name that is hidden, not by its place in the stage.
        for link in [Found::LinkAtEnd, Found::<usize>::LinkOnTheWay] {
            let mut found = [link].into_iter();
            let open = |_: &Path| Ok(found.next().unwrap());
            let mut steps = paths::mask_steps(root, &policy.hide_paths, &empty, open, |_| true);
            let refused = paths::link_refusal(paths::Needed::HiddenPath, Path::new("/a"));
            assert_eq!(steps.next(), Some(Err(refused)), "{policy:?}");
        }
    }

    /// docs/security.md, Masks and refusals: "the launcher rebinds grants through a covering mask."
    /// Mount flags: "including grants reopened through a mask".
    #[test]
    fn only_present_strict_descendants_reopen_before_non_recursive_sealing() {
        use paths::GrantPass::ThroughMasks;
        let policy = &parsed(json!({
            "extra_ro_paths": ["/data", "/alias", "/data/h", "/data/h2/r", "/data/sibling",
                               "/data/h/r", "/usr/tools/r", "/alias/h/r", "/data/h/r"],
            "extra_rw_paths": ["/data/h", "/data/h/w", "/data/h/gone", "/real/h/w", "/else"],
            "grant_sources": [["/alias", "/real"], ["/data/h/w", "/src"], ["/else", "/real/h/other"]]
        }))
        .policy;
        let masks = ["/data/h", "/usr/tools", "/real/h", "/alias/h"].map(PathBuf::from);
        let root = Path::new("/stage/root");
        let mut checked = Vec::new();
        let binds = grant_binds(policy, ThroughMasks, &masks, |p| {
            checked.push(p.to_owned());
            p != Path::new("/data/h/gone")
        });
        let facts = format!("{policy:?} missing=/data/h/gone");
        assert_eq!(
            checked,
            [
                "/src",
                "/data/h/gone",
                "/real/h/w",
                "/data/h/r",
                "/usr/tools/r",
                "/alias/h/r",
                "/data/h/r"
            ]
            .map(PathBuf::from),
            "{facts}"
        );
        assert_eq!(
            binds,
            [
                (Path::new("/src"), root.join("data/h/w"), RW),
                (Path::new("/real/h/w"), root.join("real/h/w"), RW),
                (Path::new("/data/h/r"), root.join("data/h/r"), RO),
                (Path::new("/usr/tools/r"), root.join("usr/tools/r"), RO),
                (Path::new("/alias/h/r"), root.join("alias/h/r"), RO),
                (Path::new("/data/h/r"), root.join("data/h/r"), RO),
            ],
            "{facts}"
        );
        // The seal sets one mount, that of the mask's own descriptor: a grant inside keeps its flags.
        assert_eq!(paths::MASK_FLOOR, RO | MsFlags::MS_NOEXEC);
        check_adapter(
            include_str!("filesystem/mounts.rs"),
            &["mount_setattr(mask.as_fd(), 0, plan::floor_attributes(paths::MASK_FLOOR)) }"],
        );
        check_adapter(
            include_str!("filesystem/grants.rs"),
            &[
                "let mask = mounts::mount_new(&mount, point).map_err(",
                "folders.push((mount.target, mask));",
                "for (target, mask) in folders { mounts::seal(mask)",
            ],
        );
    }
}

mod rights {
    use super::*;
    use AccessFs::*;

    /// docs/security.md, Devices and processes: "Landlock grants `MakeChar` and `MakeBlock` nowhere".
    /// Inside the jail: "A write grant includes both."
    #[test]
    fn both_levels_handle_every_v3_right_and_withhold_both_device_rights() {
        let sets = landlock_sets();
        let read = ReadFile | ReadDir | Execute;
        let write = WriteFile
            | Truncate
            | Refer
            | RemoveDir
            | RemoveFile
            | MakeDir
            | MakeReg
            | MakeSock
            | MakeFifo
            | MakeSym;
        assert_eq!(sets.handled, read | write | MakeChar | MakeBlock);
        assert_eq!(sets.all, read | write);
        assert_eq!(sets.read, read);
        assert_eq!(sets.read_noexec, ReadDir | ReadFile);
        let adapter = include_str!("landlock.rs");
        check_adapter(
            adapter,
            &["Ruleset::default() .handle_access(sets.handled)"],
        );
        let code = adapter_code(adapter);
        for level in ["full", "partial"] {
            let (_, body) = code.split_once(&format!("fn landlock_{level}(")).unwrap();
            let body = body.split_once(" } ").unwrap().0;
            assert!(
                body.contains("let sets = plan::landlock_sets(); let ruleset = create(&sets)?;"),
                "{level}: {body}"
            );
            assert!(
                body.contains(&format!("apply(ruleset, sets.{level}_rules(")),
                "{level}: {body}"
            );
        }
    }

    /// docs/security.md, Inside the jail: "Workspace, private `/tmp` and `/dev/shm`".
    /// Grants and precedence: "`partial` puts the Landlock rule on the resolved path, `full` binds it at the configured name",
    /// where the rule on the source covers the bind.
    #[test]
    fn only_defaults_and_policy_writes_get_more_than_read_and_execute() {
        let sets = landlock_sets();
        let read = ReadFile | ReadDir | Execute;
        let protect = HashSet::new();
        for (names, sources) in [
            (vec![], vec![]),
            (vec!["/out"], vec!["/real"]),
            (
                vec!["/out", "/out", "/both", "/out/nested", "/out2"],
                vec!["/real", "/real", "/both", "/out/nested", "/out2"],
            ),
        ] {
            for level in ["full", "partial"] {
                let policy = &parsed(json!({
                    "isolation": level, "extra_rw_paths": names, "extra_ro_paths": ["/in", "/both"],
                    "tool_paths": ["/tool"], "extra_device_paths": ["/dev/fuse"],
                    "grant_sources": [["/in", "/src"], ["/out", "/real"],
                                      ["/in", "/later"], ["/out", "/later"], ["/tool", "/t"]]
                }))
                .policy;
                let mut expected = vec![
                    ("/ws", sets.all),
                    ("/tmp", sets.all),
                    ("/dev/fuse", read | WriteFile),
                    ("/dev/null", WriteFile.into()),
                    ("/dev/zero", WriteFile.into()),
                    ("/dev/full", WriteFile.into()),
                ];
                let rules = if level == "full" {
                    expected.extend([("/dev/shm", sets.all), ("/dev/pts", ReadFile | WriteFile)]);
                    sets.full_rules(policy)
                } else {
                    sets.partial_rules(policy, &protect)
                };
                expected.extend(sources.iter().map(|&p| (p, sets.all)));
                expected.sort_by_key(|&(p, _)| p);
                let mut actual = Vec::new();
                let mut reads = Vec::new();
                for (path, access) in rules.iter().map(rule_access) {
                    let p = path.to_str().unwrap();
                    assert!(
                        !access.intersects(MakeBlock | MakeChar),
                        "{policy:?} {path:?} {access:?}"
                    );
                    if !read.contains(access) {
                        actual.push((p, access));
                    } else if access == read {
                        reads.push(p);
                    }
                }
                actual.sort_by_key(|&(p, _)| p);
                assert_eq!(actual, expected, "{policy:?}");
                let mut ordinary = vec![
                    "/usr", "/bin", "/sbin", "/lib", "/lib64", "/etc", "/src", "/both", "/t",
                ];
                if level == "full" {
                    ordinary.push("/dev");
                }
                reads.sort_unstable();
                ordinary.sort_unstable();
                assert_eq!(reads, ordinary, "{policy:?}");
            }
        }
    }

    /// docs/security.md, Masks and refusals: "directory listings across the private root".
    /// Devices and processes: "Landlock grants read without execution."
    #[test]
    fn only_root_listing_requires_an_open_and_proc_never_gets_execute() {
        use FsRule::*;
        let protected = HashSet::new();
        let sets = landlock_sets();
        for level in ["full", "partial"] {
            let policy = &parsed(json!({
                "isolation": level, "hide_paths": ["/hidden"],
                "extra_ro_paths": ["/missing"], "extra_rw_paths": ["/gone"]
            }))
            .policy;
            let rules = if level == "full" {
                sets.full_rules(policy)
            } else {
                sets.partial_rules(policy, &protected)
            };
            let read = Source(Path::new("/missing"), sets.read, "ro");
            let write = if level == "full" {
                Source(Path::new("/gone"), sets.all, "rw")
            } else {
                SourceWrite(Path::new("/gone"), sets.all, &protected)
            };
            assert!(
                rules.contains(&read) && rules.contains(&write),
                "{policy:?} {rules:?}"
            );
            let special: Vec<_> = rules
                .into_iter()
                .filter(|rule| {
                    let (p, _) = rule_access(rule);
                    matches!(rule, Required(..)) || p == Path::new("/") || p.starts_with("/proc")
                })
                .collect();
            if level == "full" {
                assert_eq!(
                    special,
                    [
                        Required(Path::new("/"), ReadDir.into(), "root listing"),
                        Optional(Path::new("/proc"), ReadDir | ReadFile, "/proc"),
                    ],
                    "{policy:?}"
                );
            } else {
                assert!(special.is_empty(), "{policy:?} {special:?}");
            }
        }
        let code = include_str!("landlock.rs");
        // Only a system path is opened by name: the two below, and the root of the scope layer.
        assert_eq!(adapter_code(code).matches("PathFd::new(").count(), 3);
        check_adapter(code, &[
            "let named = |path: &Path| PathFd::new(path).ok();",
            "FsRule::Required(path, access, name) => { let fd = PathFd::new(path).map_err(io_err)?;",
            "let Some(handle) = handle else { return Ok(ruleset); };",
            "FsRule::Optional(path, access, name) => grant(ruleset, named(path), access, name)",
            "grant(ruleset, sources.get(path), access, name)",
            "let source = sources.get(path); grant_write(ruleset, source, access, path, path, protect_set)",
            "grant_rw_carved(ruleset, &sources[dir], dir, protect_set, access)",
        ]);
    }
}

mod carving {
    use super::*;

    /// docs/security.md, Grants and precedence: "grants writes to unprotected children, not their shared parent".
    #[test]
    fn even_one_nested_protection_replaces_the_recursive_workspace_write() {
        use FsRule::*;
        let sets = landlock_sets();
        for paths in [
            vec![],
            vec!["/ws/a/b/spec"],
            vec!["/ws/a/b/spec", "/ws/a/b/spec", "/ws/c"],
        ] {
            let policy =
                &parsed(json!({"isolation": "partial", "extra_protect_paths": paths})).policy;
            let protected: HashSet<_> = paths.iter().map(PathBuf::from).collect();
            let rules: Vec<_> = sets
                .partial_rules(policy, &protected)
                .into_iter()
                .filter(|r| rule_access(r).0.starts_with("/ws"))
                .collect();
            let cwd = Path::new("/ws");
            let expected = if paths.is_empty() {
                vec![Source(cwd, sets.all, "rw cwd")]
            } else {
                vec![
                    Source(cwd, sets.read, "r cwd"),
                    Walk(cwd, sets.all, &protected),
                ]
            };
            assert_eq!(rules, expected, "{policy:?} protected={protected:?}");
        }
    }

    /// docs/security.md, Grants and precedence: "grants writes to unprotected children"
    /// and "can prevent creating or removing siblings, even at the workspace root."
    #[test]
    fn the_walk_descends_through_ancestors_and_opens_no_link() {
        use Carve::*;
        let policy = &parsed(json!({
            "isolation": "partial", "extra_protect_paths": ["/ws/a/b/spec", "/ws/lock"]
        }))
        .policy;
        let protected = policy.extra_protect_paths.iter().cloned().collect();
        // None means the entry has to be rejected before asking whether it is a directory.
        for (path, directory, expected) in [
            ("/ws/a", Some(true), Descend),
            ("/ws/a/b", Some(true), Descend),
            ("/ws/a/b", Some(false), Grant),
            ("/ws/a/b/spec", None, Skip),
            ("/ws/a/b/spec/file", None, Skip),
            ("/ws/lock", None, Skip),
            ("/ws/free", Some(true), Grant),
            ("/ws/a/free", Some(false), Grant),
            ("/ws/a/b/specs", Some(true), Grant),
            ("/ws/lock2", Some(true), Grant),
        ] {
            let facts = format!("{policy:?} {path} directory={directory:?}");
            let mut asked = false;
            let result = carve(Path::new(path), &protected, || {
                asked = true;
                directory.unwrap_or_else(|| panic!("unexpected stat: {facts}"))
            });
            assert_eq!(result, expected, "{facts}");
            assert_eq!(asked, directory.is_some(), "{facts}");
        }
        check_adapter(
            include_str!("landlock.rs"),
            &[
                "match Dir::openat(folder, \".\", flags, Mode::empty()) {",
                "let Ok(handle) = open_nofollow(folder, name) else { continue; };",
                "match plan::carve(&path, protect_set, is_dir) {",
                "Carve::Descend => { \
             ruleset = grant_rw_carved(ruleset, &handle, &path, protect_set, access_all)?;",
                "ruleset = grant(ruleset, Some(&handle), access_all, name)?;",
            ],
        );
    }

    /// docs/security.md, Grants and precedence: "skips write grants that would cover a protected path."
    /// Inside the jail: "Workspace, host `/tmp` and persistent `HOME`".
    #[test]
    fn host_writes_check_canonical_ancestors_including_tmp() {
        let sets = landlock_sets();
        for (cwd, tmp_blocked) in [("/tmp/ws", true), ("/tmp2/ws", false)] {
            let cwd = Path::new(cwd);
            let lock = cwd.join("a/b/lock");
            let mut plan = parsed(json!({
                "isolation": "partial", "extra_protect_paths": [lock],
                "extra_rw_paths": ["/alias", "/other"], "grant_sources": [["/alias", "/pinned"]]
            }));
            plan.prepare_paths(cwd.to_owned(), |p| Some(p.to_owned()))
                .unwrap_or_else(|e| panic!("{:?}: {e}", plan.policy));
            let policy = &plan.policy;
            let protected = HashSet::from([lock.clone()]);
            let writes: Vec<_> = sets
                .partial_rules(policy, &protected)
                .into_iter()
                .filter(|r| matches!(r, FsRule::HostWrite(..) | FsRule::SourceWrite(..)))
                .collect();
            let grant = |p| FsRule::SourceWrite(Path::new(p), sets.all, &protected);
            assert_eq!(
                writes,
                [
                    FsRule::HostWrite(Path::new("/tmp"), sets.all, &protected),
                    grant("/pinned"),
                    grant("/other"),
                ],
                "{policy:?}"
            );
            let FsRule::HostWrite(tmp, _, guard) = writes[0] else {
                unreachable!()
            };
            assert_eq!(
                shadows_protection(tmp, guard),
                tmp_blocked,
                "{policy:?} {tmp:?}"
            );
            let FsRule::SourceWrite(path, _, guard) = writes[1] else {
                unreachable!()
            };
            for (canon, blocked) in [
                (cwd.to_owned(), true),
                (cwd.join("a"), true),
                (cwd.join("a/b"), true),
                (lock.clone(), true),
                (cwd.join("a/b/lock2"), false),
                (cwd.join("a/b/sibling"), false),
                (cwd.join("a/b2"), false),
                (path.to_owned(), false),
            ] {
                assert_eq!(
                    shadows_protection(&canon, guard),
                    blocked,
                    "{policy:?} {path:?} -> {canon:?}"
                );
            }
        }
        check_adapter(
            include_str!("landlock.rs"),
            &[
                "let protect_set = policy.extra_protect_paths.iter().cloned().collect();",
                "let real = path.canonicalize().unwrap_or_else(|_| path.to_path_buf()); \
             grant_write(ruleset, named(path), access, path, &real, protect_set)",
                "if plan::shadows_protection(real, protect_set) { eprintln!(",
                "return Ok(ruleset); } grant( ruleset, handle, access,",
            ],
        );
    }
}

/// docs/security.md, Grants and precedence: "At both levels the policy builder and launcher
/// refuse `/` as workspace or write grant."
#[test]
fn a_resolved_root_workspace_stops_confined_setup_before_any_grant_lookup() {
    for level in ["full", "partial", "none"] {
        let mut plan = parsed(json!({
            "isolation": level, "extra_rw_paths": ["/alias"], "hide_paths": ["/hidden"]
        }));
        let facts = format!("{:?} workspace -> /", plan.policy);
        let mut checked = Vec::new();
        let result = plan.prepare_paths("/".into(), |p| {
            checked.push(p.to_owned());
            None
        });
        assert_eq!(plan.policy.cwd, Path::new("/"), "{facts}");
        if level == "none" {
            assert_eq!(result, Ok(()), "{facts}");
            assert_eq!(checked, [Path::new("/hidden")], "{facts}");
        } else {
            assert!(
                result
                    .as_ref()
                    .is_err_and(|e| e.starts_with("workspace / ")),
                "{facts} {result:?}"
            );
            assert!(checked.is_empty(), "{facts} looked up {checked:?}");
        }
    }
    // A confined launcher is given the real path, and its open refuses a link.
    check_adapter(
        include_str!("../main.rs"),
        &[
            "fn workspace(&self) -> PathBuf { self.cwd.canonicalize().unwrap_or_else(|e| { \
             let path = self.cwd.display(); die(",
            "let cwd = if plan.confined() { plan.policy.cwd.clone() } else { \
             plan.policy.workspace() }; \
             plan.prepare_paths(cwd, |path| path.canonicalize().ok()) \
             .unwrap_or_else(|e| die(e)); let session = system::Session::new(",
        ],
    );
}

/// docs/security.md, Grants and precedence: "refuse `/` as workspace or write grant."
/// Inside the jail: "`none` adds no command boundary".
#[test]
fn only_a_root_write_source_refuses_the_named_grant() {
    for level in ["full", "partial", "none"] {
        for (name, source) in [
            ("/", "/"),
            ("/alias", "/first"),
            ("/alias", "/"),
            ("/plain", "/plain"),
        ] {
            let mut sources = vec![["/read", "/"]];
            if name != source {
                sources.extend([[name, source], [name, "/later"]]);
            }
            let mut plan = parsed(json!({
                "isolation": level, "extra_ro_paths": ["/read"],
                "extra_rw_paths": ["/missing", name, "/last"], "hide_paths": ["/hidden"],
                "grant_sources": sources
            }));
            let facts = format!("{:?} {name} -> {source}", plan.policy);
            let mut checked = Vec::new();
            let result = plan.prepare_paths("/ws".into(), |p| {
                checked.push(p.to_owned());
                None
            });
            if level != "none" && source == "/" {
                assert!(checked.is_empty(), "{facts} looked up {checked:?}");
                let prefix = format!("write grant {name} is the whole filesystem;");
                assert!(
                    result.as_ref().is_err_and(|e| e.starts_with(&prefix)),
                    "{facts} {result:?}"
                );
            } else {
                assert_eq!(checked, [Path::new("/hidden")], "{facts}");
                assert_eq!(result, Ok(()), "{facts}");
            }
        }
    }
}

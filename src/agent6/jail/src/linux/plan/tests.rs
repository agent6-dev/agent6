// SPDX-License-Identifier: Apache-2.0
use super::*;
use paths::GrantPass;

fn policy() -> Policy {
    serde_json::from_str(r#"{"cwd":"/ws", "argv":["true"], "memory_limit_mib":0}"#).unwrap()
}

#[test]
fn full_builds_the_root_in_the_namespace_child_before_rules_and_filters() {
    use SetupStep::*;
    for (name, net) in [("none", Network::Private), ("host", Network::Host)] {
        let mut input = policy();
        input.network = name.into();
        let plan = decide(input);
        assert_eq!(plan.mode, Mode::Once);
        let mut expected = vec![Namespaces(net), ForkAndTie, Root, FullRules];
        if name == "host" {
            expected.push(Scopes(Scope::AbstractUnixSocket.into()));
        }
        expected.push(Seccomp);
        assert_eq!(plan.setup_steps(None, None).unwrap(), expected);
    }
    let mut input = policy();
    input.mode = "serve".into();
    input.network = "session".into();
    let plan = decide(input);
    assert_eq!(plan.mode, Mode::Serve);
    assert_eq!(
        plan.setup_steps(Some(7), Some(5)).unwrap(),
        [
            Namespaces(Network::Session([
                (7, CloneFlags::CLONE_NEWUSER),
                (5, CloneFlags::CLONE_NEWNET),
            ])),
            ForkAndTie,
            Root,
            FullRules,
            Seccomp,
        ]
    );
}

#[test]
fn partial_scopes_the_host_without_joining_and_only_none_runs_unconfined() {
    use SetupStep::*;
    let mut input = policy();
    input.isolation = "partial".into();
    input.mode = "exec".into();
    input.network = "session".into();
    let plan = decide(input);
    assert_eq!(plan.mode, Mode::Exec);
    assert_eq!(
        plan.setup_steps(Some(7), Some(5)).unwrap(),
        [
            PartialRules,
            Scopes(Scope::AbstractUnixSocket | Scope::Signal),
            Seccomp
        ]
    );
    let mut input = plan.policy;
    input.isolation = "none".into();
    input.mode = "other".into();
    let plan = decide(input);
    assert_eq!(plan.mode, Mode::Once);
    assert_eq!(plan.setup_steps(Some(7), Some(5)).unwrap(), [Unconfined]);
}

#[test]
fn every_level_checks_the_network_and_pair_before_refusing_unknown_isolation() {
    for level in ["full", "partial", "none", "other"] {
        let mut input = policy();
        input.isolation = level.into();
        input.network = "invalid".into();
        let plan = decide(input);
        assert_eq!(
            plan.setup_steps(None, None).unwrap_err(),
            "unknown network: invalid"
        );
        let mut input = plan.policy;
        input.network = "session".into();
        let plan = decide(input);
        assert_eq!(
            plan.setup_steps(None, Some(5)).unwrap_err(),
            "network = session needs --userns-fd and --netns-fd"
        );
        if level == "other" {
            assert_eq!(
                plan.setup_steps(Some(7), Some(5)).unwrap_err(),
                "unknown sandbox isolation: other"
            );
        }
    }
}

#[test]
fn only_confined_roots_are_checked_and_only_a_resolved_write_source_can_refuse() {
    for level in ["full", "partial", "none", "other"] {
        let mut input = policy();
        input.isolation = level.into();
        input.extra_rw_paths = vec!["/".into(), "/grant".into(), "/later".into()];
        input.grant_sources = vec![("/grant".into(), "/source".into())];
        let mut plan = decide(input);
        let mut checked = Vec::new();
        let result = plan.prepare_paths("/resolved".into(), |source| {
            checked.push(source.to_owned());
            (source == Path::new("/source")).then(|| PathBuf::from("/"))
        });
        let workspace = plan.prepare_paths("/".into(), |_| panic!("unexpected source lookup"));
        if matches!(level, "full" | "partial") {
            assert_eq!(checked, [Path::new("/"), Path::new("/source")]);
            assert!(result.unwrap_err().starts_with("write grant /grant "));
            assert!(workspace.unwrap_err().starts_with("workspace / "));
        } else {
            assert!(checked.is_empty());
            result.unwrap();
            workspace.unwrap();
        }
    }
}

#[test]
fn hidden_names_expand_after_the_last_write_lookup() {
    let mut input = policy();
    input.extra_rw_paths.push("/grant".into());
    input.grant_sources.push(("/grant".into(), "/real".into()));
    input.hide_paths.push("/secret".into());
    let mut plan = decide(input);
    let mut checked = Vec::new();
    plan.prepare_paths("/resolved".into(), |path| {
        checked.push(path.to_owned());
        (path == Path::new("/secret")).then(|| PathBuf::from("/real/data"))
    })
    .unwrap();
    assert_eq!(checked, [Path::new("/real"), Path::new("/secret")]);
    assert_eq!(plan.policy.cwd, Path::new("/resolved"));
    assert_eq!(
        plan.policy.hide_paths,
        [
            Path::new("/secret"),
            Path::new("/real/data"),
            Path::new("/grant/data")
        ]
    );
}

#[test]
fn only_session_needs_both_namespace_descriptors() {
    for (user, net) in [(None, None), (Some(7), None), (None, Some(5))] {
        assert!(network("session", user, net).is_err());
        assert!(matches!(network("host", user, net), Ok(Network::Host)));
        assert!(matches!(network("none", user, net), Ok(Network::Private)));
    }
    assert!(network("unknown", Some(7), Some(5)).is_err());
}

#[test]
fn joining_replaces_only_user_and_network_creation() {
    let private = CloneFlags::CLONE_NEWNS
        | CloneFlags::CLONE_NEWPID
        | CloneFlags::CLONE_NEWIPC
        | CloneFlags::CLONE_NEWUTS;
    let session = network("session", Some(7), Some(5)).unwrap();
    let Network::Session(join) = session else {
        panic!("session must join the holder");
    };
    assert_eq!(
        join,
        [
            (7, CloneFlags::CLONE_NEWUSER),
            (5, CloneFlags::CLONE_NEWNET)
        ]
    );
    assert_eq!(session.unshare_flags(), private);
    assert_eq!(
        HOLDER_FLAGS,
        CloneFlags::CLONE_NEWUSER | CloneFlags::CLONE_NEWNET
    );
    let host = network("host", Some(7), Some(5)).unwrap();
    assert_eq!(host.unshare_flags(), private | CloneFlags::CLONE_NEWUSER);
    let isolated = network("none", Some(7), Some(5)).unwrap();
    assert_eq!(isolated.unshare_flags(), private | HOLDER_FLAGS);
}

#[test]
fn only_host_networks_need_socket_scope_and_only_partial_needs_signal_scope() {
    let host = network("host", None, None).unwrap();
    let private = network("none", None, None).unwrap();
    let session = network("session", Some(7), Some(5)).unwrap();
    assert_eq!(host.full_scopes(), Some(Scope::AbstractUnixSocket.into()));
    assert_eq!(private.full_scopes(), None);
    assert_eq!(session.full_scopes(), None);
    assert_eq!(partial_scopes(), Scope::AbstractUnixSocket | Scope::Signal);
}

#[test]
fn identity_map_is_one_complete_line() {
    assert_eq!(id_map(1001), "1001 1001 1\n");
}

#[test]
fn only_path_grants_need_a_snapshot_before_the_stage_mount() {
    let mut policy: Policy = serde_json::from_str(
        r#"{"cwd":"/ws", "argv":["true"], "memory_limit_mib":0,
            "tool_paths":["/opt/bin"], "hide_paths":["/ws/private"]}"#,
    )
    .unwrap();
    let snapshot = |policy: &Policy| {
        let steps = root_steps(policy, Path::new("/stage"), Path::new("/stage/root"));
        steps
            .iter()
            .position(|s| matches!(s, RootStep::SnapshotGrants))
    };
    assert_eq!(snapshot(&policy), None);
    policy.extra_rw_paths.push("/write".into());
    assert_eq!(snapshot(&policy), Some(0));
    policy.extra_rw_paths.clear();
    policy.extra_ro_paths.push("/read".into());
    assert_eq!(snapshot(&policy), Some(0));
}

#[test]
fn root_mounts_keep_real_paths_and_only_the_workspace_remount_has_a_null_source() {
    use RootStep::*;
    use TreeFailure::*;
    let policy: Policy = serde_json::from_str(
        r#"{"cwd":"/ws", "argv":["true"], "memory_limit_mib":0,
            "extra_rw_paths":["/write"], "extra_ro_paths":["/ws/read"],
            "tool_paths":["/tmp/bin"], "extra_device_paths":["/dev/fuse"],
            "extra_protect_paths":["/ws/.git", "/ws/file"], "hide_paths":["/ws/private"]}"#,
    )
    .unwrap();
    let stage = Path::new("/stage");
    let root = Path::new("/stage/root");
    let rw = MsFlags::MS_NOSUID | MsFlags::MS_NODEV;
    let ro = rw | MsFlags::MS_RDONLY;
    let spec = |source: &'static str, target: &str, fs_type, flags, options| MountSpec {
        source: Path::new(source),
        target: target.into(),
        fs_type,
        flags,
        options,
    };
    let bind = |path, flags| spec(path, &format!("/stage/root{path}"), "", flags, "");
    let recursive = MsFlags::MS_BIND | MsFlags::MS_REC;
    let system = |path| Tree(bind(path, recursive), Some(""), ro, SkipMissing);
    let node = |path| DeviceIfPresent(bind(path, MsFlags::MS_BIND));
    assert_eq!(
        root_steps(&policy, stage, root),
        [
            SnapshotGrants,
            Mount(spec("tmpfs", "/stage", "tmpfs", rw, "")),
            Mount(spec("", "/stage", "", MsFlags::MS_UNBINDABLE, "")),
            CreateRoot,
            Mount(spec("/stage/root", "/stage/root", "tmpfs", rw, "size=64m")),
            Dir(root.join("proc")),
            Dir(root.join("tmp")),
            Dir(root.join("dev")),
            Dir(root.join("etc")),
            Dir(root.join("home")),
            Dir(root.join("root")),
            system("/usr"),
            system("/bin"),
            system("/sbin"),
            system("/lib"),
            system("/lib64"),
            system("/etc/alternatives"),
            system("/etc/fonts"),
            Mount(spec("", "/stage/root/tmp", "tmpfs", rw, "size=1g")),
            Home(root.join("tmp/agent6-home")),
            Tree(bind("/tmp/bin", recursive), Some(""), ro, SkipOrDetach),
            Dir(root.join("proc")),
            node("/dev/null"),
            node("/dev/zero"),
            node("/dev/urandom"),
            node("/dev/random"),
            node("/dev/full"),
            CheckedDevice(bind("/dev/fuse", MsFlags::MS_BIND)),
            Dir(root.join("dev/shm")),
            Mount(spec(
                "tmpfs",
                "/stage/root/dev/shm",
                "tmpfs",
                rw,
                "mode=1777"
            )),
            Dir(root.join("dev/pts")),
            Mount(spec(
                "devpts",
                "/stage/root/dev/pts",
                "devpts",
                MsFlags::MS_NOSUID | MsFlags::MS_NOEXEC,
                "newinstance,ptmxmode=0666,mode=0620"
            )),
            Symlink("pts/ptmx", root.join("dev/ptmx")),
            Grants(GrantPass::Outside),
            Tree(bind("/ws", recursive), None, rw, Required),
            Grants(GrantPass::Inside),
            Protect(&["/ws/.git".into(), "/ws/file".into()], root.join("ws")),
            Mask(&["/ws/private".into()], root.join(".agent6-hidden-file")),
            Grants(GrantPass::ThroughMasks),
            SealMasks,
            Pivot(root.join(".old_root")),
        ]
    );
}

#[test]
fn only_a_successful_pivot_moves_the_stage_and_proc_precedes_detach() {
    use AfterPivot::*;
    let stage = Path::new("/real/tmp/stage");
    assert_eq!(cleanup_path(stage, false), stage);
    assert_eq!(
        cleanup_path(stage, true),
        Path::new("/.old_root/real/tmp/stage")
    );
    let cwd = Path::new("/work");
    assert_eq!(
        after_pivot(cwd),
        [
            Chdir(Path::new("/")),
            ProcOrEmpty(MountSpec {
                source: Path::new("proc"),
                target: "/proc".into(),
                fs_type: "proc",
                flags: MsFlags::MS_NOSUID | MsFlags::MS_NODEV | MsFlags::MS_NOEXEC,
                options: "",
            }),
            DetachOldRoot(Path::new("/.old_root")),
            Chdir(cwd),
        ]
    );
}

#[test]
fn bind_remounts_carry_only_the_six_locked_flags() {
    let base = MsFlags::MS_BIND | MsFlags::MS_REMOUNT;
    // Isolate each input from the floor, which already includes nosuid and nodev.
    for (source, carry) in [
        (FsFlags::ST_NOSUID, MsFlags::MS_NOSUID),
        (FsFlags::ST_NODEV, MsFlags::MS_NODEV),
        (FsFlags::ST_NOEXEC, MsFlags::MS_NOEXEC),
        (FsFlags::ST_NOATIME, MsFlags::MS_NOATIME),
        (FsFlags::ST_NODIRATIME, MsFlags::MS_NODIRATIME),
        (FsFlags::from_bits_retain(0x1000), MsFlags::MS_RELATIME),
        (
            FsFlags::ST_RDONLY | FsFlags::ST_SYNCHRONOUS,
            MsFlags::empty(),
        ),
    ] {
        assert_eq!(remount_flags(MsFlags::empty(), Some(source)), base | carry);
    }
}

#[test]
fn statvfs_failure_cannot_clear_the_bind_floor() {
    let source = FsFlags::ST_NOEXEC | FsFlags::ST_NOATIME | FsFlags::ST_NODIRATIME;
    for floor in [RW_FLOOR, RO_FLOOR, RO_FLOOR | MsFlags::MS_NOEXEC] {
        let minimum = MsFlags::MS_BIND | MsFlags::MS_REMOUNT | floor;
        assert_eq!(remount_flags(floor, None), minimum);
        assert_eq!(remount_flags(floor, Some(FsFlags::empty())), minimum);
        assert_eq!(
            remount_flags(floor, Some(source)),
            minimum | MsFlags::MS_NOEXEC | MsFlags::MS_NOATIME | MsFlags::MS_NODIRATIME
        );
    }
}

#[test]
fn landlock_sets_handle_everything_and_the_writable_set_cannot_make_devices() {
    let sets = landlock_sets();
    assert_eq!(sets.handled, AccessFs::from_all(ABI::V3));
    assert!(sets
        .handled
        .contains(AccessFs::MakeChar | AccessFs::MakeBlock));
    assert!(!sets.all.contains(AccessFs::MakeChar));
    assert!(!sets.all.contains(AccessFs::MakeBlock));
    assert_eq!(
        sets.all | AccessFs::MakeChar | AccessFs::MakeBlock,
        sets.handled
    );
}

#[test]
fn landlock_read_carries_execute_and_read_noexec_does_not() {
    let sets = landlock_sets();
    assert!(sets.read.contains(AccessFs::Execute));
    assert!(!sets.read_noexec.contains(AccessFs::Execute));
    assert_eq!(sets.read_noexec | AccessFs::Execute, sets.read);
}

#[test]
fn full_opens_mount_names_and_partial_opens_the_first_sources_in_rule_order() {
    use FsRule::*;
    let policy: Policy = serde_json::from_str(
        r#"{
            "cwd":"/work", "argv":["true"], "memory_limit_mib":0,
            "extra_ro_paths":["/read"], "extra_rw_paths":["/write"],
            "grant_sources":[["/read","/r"],["/read","/other"],["/write","/w"]],
            "tool_paths":["/tool"], "extra_device_paths":["/dev/fuse"]
        }"#,
    )
    .unwrap();
    let sets = landlock_sets();
    let device = sets.read | AccessFs::WriteFile;
    assert_eq!(
        sets.full_rules(&policy),
        [
            Required(Path::new("/"), AccessFs::ReadDir.into(), "root listing"),
            Optional(&policy.cwd, sets.all, "cwd"),
            fixed("/tmp", sets.all),
            fixed("/dev/shm", sets.all),
            Optional(Path::new("/proc"), sets.read_noexec, "/proc"),
            fixed("/usr", sets.read),
            fixed("/bin", sets.read),
            fixed("/sbin", sets.read),
            fixed("/lib", sets.read),
            fixed("/lib64", sets.read),
            fixed("/etc", sets.read),
            fixed("/dev", sets.read),
            fixed("/dev/pts", AccessFs::ReadFile | AccessFs::WriteFile),
            Optional(Path::new("/tool"), sets.read, "tool"),
            fixed("/dev/null", AccessFs::WriteFile),
            fixed("/dev/zero", AccessFs::WriteFile),
            fixed("/dev/full", AccessFs::WriteFile),
            OptionalWithPath(Path::new("/dev/fuse"), device, "dev"),
            OptionalWithPath(Path::new("/read"), sets.read, "ro"),
            OptionalWithPath(Path::new("/write"), sets.all, "rw"),
        ]
    );

    let protected = HashSet::from([PathBuf::from("/work/.git")]);
    assert_eq!(
        sets.partial_rules(&policy, &protected),
        [
            OptionalWithPath(&policy.cwd, sets.read, "r cwd"),
            Walk(&policy.cwd, sets.all, &protected),
            HostDevice(Path::new("/dev/fuse"), device),
            HostWrite(Path::new("/tmp"), sets.all, &protected),
            HostWrite(Path::new("/w"), sets.all, &protected),
            OptionalWithPath(Path::new("/usr"), sets.read, "ro"),
            OptionalWithPath(Path::new("/bin"), sets.read, "ro"),
            OptionalWithPath(Path::new("/sbin"), sets.read, "ro"),
            OptionalWithPath(Path::new("/lib"), sets.read, "ro"),
            OptionalWithPath(Path::new("/lib64"), sets.read, "ro"),
            OptionalWithPath(Path::new("/etc"), sets.read, "ro"),
            OptionalWithPath(Path::new("/r"), sets.read, "ro"),
            OptionalWithPath(Path::new("/tool"), sets.read, "ro"),
            fixed("/dev/null", AccessFs::ReadFile),
            fixed("/dev/zero", AccessFs::ReadFile),
            fixed("/dev/urandom", AccessFs::ReadFile),
            fixed("/dev/random", AccessFs::ReadFile),
            fixed("/dev/full", AccessFs::ReadFile),
            fixed("/dev/null", AccessFs::WriteFile),
            fixed("/dev/zero", AccessFs::WriteFile),
            fixed("/dev/full", AccessFs::WriteFile),
        ]
    );
    assert_eq!(
        sets.partial_rules(&policy, &HashSet::new())[0],
        OptionalWithPath(&policy.cwd, sets.all, "rw cwd")
    );
}

#[test]
fn carving_skips_protection_and_escapes_before_testing_for_a_directory() {
    let cwd = Path::new("/work");
    let protected = HashSet::from([PathBuf::from("/work/ops/spec")]);
    let link = Path::new("/work/link");
    let spec = Path::new("/work/ops/spec");
    let unexpected_stat = || panic!("unexpected stat");
    for (path, resolved, verdict) in [
        (spec, link, Carve::Skip),
        (link, spec, Carve::Skip),
        (link, Path::new("/work/ops/spec/file"), Carve::Skip),
        (link, Path::new("/outside"), Carve::Escape),
    ] {
        assert_eq!(
            carve(path, resolved, cwd, &protected, unexpected_stat),
            verdict
        );
    }
    let ops = Path::new("/work/ops");
    assert_eq!(carve(link, ops, cwd, &protected, || true), Carve::Descend);
    assert_eq!(carve(link, ops, cwd, &protected, || false), Carve::Grant);
    assert_eq!(carve(link, link, cwd, &protected, || true), Carve::Grant);
}

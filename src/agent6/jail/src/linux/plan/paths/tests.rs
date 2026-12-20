// SPDX-License-Identifier: Apache-2.0
use super::*;
use GrantAccess::*;

fn grant<'a>(access: GrantAccess, name: &'a str, source: &'a str) -> Grant<'a> {
    Grant {
        name: Path::new(name),
        source: Path::new(source),
        access,
    }
}

#[test]
fn grant_sources_take_the_first_match_but_masks_cover_every_alias() {
    let mut policy: Policy = serde_json::from_str(
        r#"{"cwd":"/ws", "argv":["true"], "memory_limit_mib":0,
            "hide_paths":["/link", "/link", "/real/a", "/alias/a", "/missing"],
            "grant_sources":[["/alias","/real"],["/alias","/other"],
                             ["/second","/real"],["/third","/second"]]}"#,
    )
    .unwrap();
    assert_eq!(
        grant_source(&policy, Path::new("/alias")),
        Path::new("/real")
    );
    let plain = Path::new("/alias/a");
    assert_eq!(grant_source(&policy, plain), plain);

    extend_hidden(
        &mut policy,
        vec![
            "/real".into(),
            "/real".into(),
            "/real/a".into(),
            "/other/b".into(),
        ],
    );
    let expected = [
        "/link",
        "/link",
        "/real/a",
        "/alias/a",
        "/missing",
        "/real",
        "/real",
        "/other/b",
        "/second/a",
        "/alias",
        "/second",
        "/alias",
        "/second",
        "/alias/b",
    ];
    assert_eq!(policy.hide_paths, expected.map(PathBuf::from));
    // Joining an empty suffix would append a slash to a file name.
    assert_eq!(policy.hide_paths[9].as_os_str(), "/alias");
}

#[test]
fn each_grant_pass_checks_sources_in_order_before_deciding_on_system_binds() {
    let policy: Policy = serde_json::from_str(
        r#"{"cwd":"/ws", "argv":["true"], "memory_limit_mib":0,
            "extra_ro_paths":["/ws/r", "/usr/lib", "/ws2", "/r"],
            "extra_rw_paths":["/usr/missing", "/ws", "/w", "/usr/bin"],
            "grant_sources":[["/usr/lib","/lib-src"],["/ws2","/ws/real"],["/ws/r","/r-src"]]}"#,
    )
    .unwrap();
    let mut checked = Vec::new();
    let outside: Vec<_> = GrantPass::Outside
        .grants(&policy, |source| {
            checked.push(source.to_owned());
            source != Path::new("/usr/missing")
        })
        .collect();
    assert_eq!(
        checked,
        [
            "/lib-src",
            "/ws/real",
            "/r",
            "/usr/missing",
            "/w",
            "/usr/bin"
        ]
        .map(PathBuf::from)
    );
    assert_eq!(
        outside,
        [
            Ok(grant(Read, "/ws2", "/ws/real")),
            Ok(grant(Read, "/r", "/r")),
            Ok(grant(Write, "/w", "/w")),
            Err("write grant /usr/bin sits under a read-only system mount".into()),
        ]
    );
    assert_eq!(
        GrantPass::Inside
            .grants(&policy, |_| true)
            .collect::<Vec<_>>(),
        [
            Ok(grant(Read, "/ws/r", "/r-src")),
            Ok(grant(Write, "/ws", "/ws")),
        ]
    );
}

#[test]
fn grant_targets_reject_root_and_dev_and_never_follow_a_final_link() {
    let root = Path::new("/stage/root");
    let read = grant(Read, "/g", "/real");
    let write = Grant {
        access: Write,
        ..read
    };
    for grant in [&read, &write] {
        for name in ["/", "/dev"] {
            let refused = Grant {
                name: Path::new(name),
                ..*grant
            };
            assert!(refused.target(root).is_err());
        }
        assert_eq!(grant.target(root).unwrap(), root.join("g"));
        assert_eq!(grant.mount_point(None), Ok(MountPoint::Create));
        assert_eq!(grant.mount_point(Some(false)), Ok(MountPoint::Reuse));
    }
    assert_eq!(read.mount_point(Some(true)), Ok(MountPoint::Skip));
    assert!(write
        .mount_point(Some(true))
        .unwrap_err()
        .starts_with("write grant /g (bound from /real): a symbolic link"));
    assert_eq!(read.floor(), RO_FLOOR);
    assert_eq!(write.floor(), RW_FLOOR);
}

#[test]
fn protection_checks_containment_before_kind_and_binds_the_resolved_source() {
    use Protection::*;
    let cwd = Path::new("/ws");
    let workspace = Path::new("/stage/root/ws");
    let unexpected_stat = |_: &Path| panic!("unexpected stat");
    assert_eq!(protect(cwd, workspace, None, unexpected_stat), Skip);
    let outside = Path::new("/ws2/.git");
    assert_eq!(
        protect(cwd, workspace, Some(outside), unexpected_stat),
        Escape(outside)
    );
    let source = Path::new("/ws/actual/.git");
    for directory in [true, false] {
        assert_eq!(
            protect(cwd, workspace, Some(source), |path| {
                assert_eq!(path, source);
                directory
            }),
            Bind {
                mount: MountSpec {
                    source,
                    target: workspace.join("actual/.git"),
                    fs_type: "",
                    flags: MsFlags::MS_BIND | MsFlags::MS_REC,
                    options: "",
                },
                directory,
                floor: RO_FLOOR,
            }
        );
    }
}

#[test]
fn masks_observe_each_target_in_turn_and_unlink_one_shared_file() {
    use std::cell::Cell;
    use MaskStep::*;

    let names = ["/d", "/d/covered", "/f", "/g"].map(PathBuf::from);
    let root = Path::new("/root");
    let empty = root.join(".agent6-hidden-file");
    let seen = Cell::new(0);
    let mut steps = mask_steps(root, &names, &empty, |target| {
        let i = seen.get();
        assert_eq!(target, root.join(["d", "d/covered", "f", "g"][i]));
        seen.set(i + 1);
        [Some(true), None, Some(false), Some(false)][i]
    });
    let writable = MsFlags::MS_NOSUID | MsFlags::MS_NODEV | MsFlags::MS_NOEXEC;
    assert_eq!(seen.get(), 0);
    assert_eq!(
        steps.next(),
        Some(Directory(MountSpec {
            source: Path::new("tmpfs"),
            target: root.join("d"),
            fs_type: "tmpfs",
            flags: writable,
            options: "mode=0755",
        }))
    );
    assert_eq!(seen.get(), 1);
    for (name, create) in [("f", true), ("g", false)] {
        assert_eq!(
            steps.next(),
            Some(File {
                bind: MountSpec {
                    source: &empty,
                    target: root.join(name),
                    fs_type: "",
                    flags: MsFlags::MS_BIND,
                    options: "",
                },
                create,
                floor: writable | MsFlags::MS_RDONLY,
            })
        );
    }
    assert_eq!(steps.next(), Some(Unlink(&empty)));
    assert_eq!(steps.next(), None);
    assert_eq!(mask_steps(root, &names, &empty, |_| Some(true)).count(), 4);
    assert_eq!(
        seal_mask(root.join("d")),
        MountSpec {
            source: Path::new(""),
            target: root.join("d"),
            fs_type: "",
            flags: writable | MsFlags::MS_RDONLY | MsFlags::MS_REMOUNT,
            options: "",
        }
    );
}

#[test]
fn holes_recheck_only_strict_descendants_with_writes_before_reads() {
    let policy: Policy = serde_json::from_str(
        r#"{"cwd":"/ws", "argv":["true"], "memory_limit_mib":0,
            "hide_paths":["/hidden", "/usr/tree"],
            "extra_rw_paths":["/hidden", "/hidden/missing", "/hidden/w"],
            "extra_ro_paths":["/hidden2/file", "/hidden/r", "/usr/tree/r"],
            "grant_sources":[["/hidden/w","/host/w"]]}"#,
    )
    .unwrap();
    let mut checked = Vec::new();
    let grants = GrantPass::ThroughMasks
        .grants(&policy, |source| {
            checked.push(source.to_owned());
            source != Path::new("/hidden/missing")
        })
        .collect::<Result<Vec<_>, _>>()
        .unwrap();
    assert_eq!(
        checked,
        ["/hidden/missing", "/host/w", "/hidden/r", "/usr/tree/r"].map(PathBuf::from)
    );
    assert_eq!(
        grants,
        [
            grant(Write, "/hidden/w", "/host/w"),
            grant(Read, "/hidden/r", "/hidden/r"),
            grant(Read, "/usr/tree/r", "/usr/tree/r"),
        ]
    );
}

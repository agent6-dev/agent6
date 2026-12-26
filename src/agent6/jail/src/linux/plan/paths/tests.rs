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
fn grant_sources_take_the_first_match() {
    let policy: Policy = serde_json::from_str(
        r#"{"cwd":"/ws", "argv":["true"], "memory_limit_mib":0,
            "grant_sources":[["/alias","/real"],["/alias","/other"]]}"#,
    )
    .unwrap();
    assert_eq!(
        grant_source(&policy, Path::new("/alias")),
        Path::new("/real")
    );
    let plain = Path::new("/alias/a");
    assert_eq!(grant_source(&policy, plain), plain);
}

#[test]
fn a_mask_goes_to_each_place_where_a_bind_shows_a_hidden_path_once() {
    let binds = [
        ("/usr", "/usr"),
        // A system folder that is a link on the host.
        ("/usr/lib", "/lib"),
        ("/real", "/alias"),
        ("/real/a", "/alias/a"),
        ("/real", "/second"),
        ("/ws/file", "/ws/file"),
    ]
    .map(|(source, name)| Shown {
        source: source.into(),
        name: name.into(),
    });
    let hidden = [
        "/usr/lib/x",
        "/real/a",
        "/real",
        "/ws/file",
        "/ws/file",
        "/ws",
        "/real2",
        "/nowhere",
    ]
    .map(PathBuf::from);
    let places = mask_places(&hidden, &binds);
    let expected = [
        "/usr/lib/x",
        "/lib/x",
        "/alias/a",
        "/alias",
        "/second/a",
        "/second",
        "/ws/file",
    ];
    // Bytes, not paths: a slash after the name of a file would fail its mask.
    let spelled: Vec<_> = places.iter().map(|place| place.as_os_str()).collect();
    assert_eq!(spelled, expected);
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
        .grants(&policy, &[], |source| {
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
            .grants(&policy, &[], |_| true)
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
        assert_eq!(
            grant.mount_point(Found::<u8>::Absent),
            Ok(MountPoint::Create)
        );
        assert_eq!(
            grant.mount_point(Found::Opened(7)),
            Ok(MountPoint::Reuse(7))
        );
    }
    for (link, place) in [
        (Found::<u8>::LinkAtEnd, "already at"),
        (Found::LinkOnTheWay, "on the way to"),
    ] {
        assert_eq!(
            write.mount_point(link),
            Err(format!(
                "write grant /g (bound from /real): a symbolic link is {place} its mount point, \
                 inside an earlier grant, and no mount goes through a link. Grant the link's target."
            ))
        );
    }
    for link in [Found::<u8>::LinkAtEnd, Found::LinkOnTheWay] {
        assert_eq!(read.mount_point(link), Ok(MountPoint::Skip));
    }
    assert_eq!(read.floor(), RO_FLOOR);
    assert_eq!(write.floor(), RW_FLOOR);
}

#[test]
fn a_link_at_a_mount_point_is_refused_in_the_words_of_its_mount() {
    for (mount, said) in [
        (
            Needed::Workspace,
            "workspace /n: a symbolic link is on the way to its mount point, inside an earlier \
             grant, and no mount goes through a link. Grant the link's target.",
        ),
        (
            Needed::Device,
            "extra_device path /n: a symbolic link is on the way to its mount point, and no mount \
             goes through a link. Name the device the link leads to.",
        ),
        (
            Needed::ProtectedPath,
            "protected path /n: a symbolic link is on the way to its mount point, and no mount \
             goes through a link. Remove the link, or the grant that shows it.",
        ),
        (
            Needed::HiddenPath,
            "hidden path /n: a symbolic link is on the way to its mount point, and no mount goes \
             through a link. Remove the link, or the grant that shows it.",
        ),
    ] {
        assert_eq!(link_refusal(mount, Path::new("/n")), said);
    }
    assert_eq!(Found::Opened(7).handle(), Ok(7));
    assert_eq!(Found::<u8>::Absent.handle(), Err(Errno::ENOENT));
    assert_eq!(Found::<u8>::LinkAtEnd.handle(), Err(Errno::ELOOP));
    assert_eq!(Found::<u8>::LinkOnTheWay.handle(), Err(Errno::ELOOP));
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
    let open = |target: &Path| {
        let i = seen.get();
        assert_eq!(target, root.join(["d", "d/covered", "f", "g"][i]));
        seen.set(i + 1);
        Ok(if i == 1 {
            Found::Absent
        } else {
            Found::Opened(i)
        })
    };
    let mut steps = mask_steps(root, &names, &empty, open, |point| *point == 0);
    let writable = MsFlags::MS_NOSUID | MsFlags::MS_NODEV | MsFlags::MS_NOEXEC;
    assert_eq!(seen.get(), 0);
    assert_eq!(
        steps.next(),
        Some(Ok(Directory {
            mount: MountSpec {
                source: Path::new("tmpfs"),
                target: root.join("d"),
                fs_type: "tmpfs",
                flags: writable,
                options: "mode=0755",
            },
            point: 0,
        }))
    );
    assert_eq!(seen.get(), 1);
    for (name, point, create) in [("f", 2, true), ("g", 3, false)] {
        assert_eq!(
            steps.next(),
            Some(Ok(File {
                bind: MountSpec {
                    source: &empty,
                    target: root.join(name),
                    fs_type: "",
                    flags: MsFlags::MS_BIND,
                    options: "",
                },
                point,
                create,
                floor: writable | MsFlags::MS_RDONLY,
            }))
        );
    }
    assert_eq!(steps.next(), Some(Ok(Unlink(&empty))));
    assert_eq!(steps.next(), None);
    assert_eq!(MASK_FLOOR, writable | MsFlags::MS_RDONLY);
}

#[test]
fn a_mask_that_meets_a_link_or_cannot_be_opened_ends_the_start() {
    let names = ["/d", "/link"].map(PathBuf::from);
    let (root, empty) = (Path::new("/root"), Path::new("/root/empty"));
    let words = link_refusal(Needed::HiddenPath, &names[1]);
    for (second, said) in [
        (Ok(Found::LinkAtEnd), words.as_str()),
        (Ok(Found::LinkOnTheWay), &words),
        (Err("no descriptor".into()), "no descriptor"),
    ] {
        let mut answers = [Ok(Found::Opened(())), second].into_iter();
        let mut steps = mask_steps(root, &names, empty, |_| answers.next().unwrap(), |()| true);
        assert!(matches!(steps.next(), Some(Ok(MaskStep::Directory { .. }))));
        assert_eq!(steps.next(), Some(Err(said.into())));
    }
}

#[test]
fn holes_recheck_only_strict_descendants_with_writes_before_reads() {
    let policy: Policy = serde_json::from_str(
        r#"{"cwd":"/ws", "argv":["true"], "memory_limit_mib":0,
            "extra_rw_paths":["/hidden", "/hidden/missing", "/hidden/w"],
            "extra_ro_paths":["/hidden2/file", "/hidden/r", "/usr/tree/r"],
            "grant_sources":[["/hidden/w","/host/w"]]}"#,
    )
    .unwrap();
    let masks = ["/hidden", "/usr/tree"].map(PathBuf::from);
    let mut checked = Vec::new();
    let grants = GrantPass::ThroughMasks
        .grants(&policy, &masks, |source| {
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

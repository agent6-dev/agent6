// SPDX-License-Identifier: Apache-2.0
use std::fs::{self, File};
use std::os::unix::fs::symlink;

use nix::errno::Errno;
use serde_json::{json, Value};

use super::*;

/// The policy field of each kind that is left out where it is absent, and its first words.
const LISTS: [(&str, &str); 4] = [
    ("extra_ro_paths", "read grant"),
    ("extra_rw_paths", "write grant"),
    ("tool_paths", "tool folder"),
    ("extra_protect_paths", "protected path"),
];
const BECAME: &str = "a symbolic link is on this path, and a jail follows none. The path became a \
                      link after agent6 resolved it. Start again to have it checked again.";

fn policy(fields: Value) -> Policy {
    let mut policy = json!({"cwd": "/", "argv": [], "memory_limit_mib": 0});
    let fields = fields.as_object().unwrap().clone();
    policy.as_object_mut().unwrap().extend(fields);
    serde_json::from_value(policy).unwrap()
}

/// A folder of the test's own: `real/file`, `link` to `real`, and `node`, a link to `/dev/null`.
struct Scratch(PathBuf);

impl Scratch {
    fn new(test: &str) -> Self {
        let temp = std::env::temp_dir().canonicalize().unwrap();
        let base = temp.join(format!("agent6-jail-{test}-{}", std::process::id()));
        fs::create_dir_all(base.join("real")).unwrap();
        fs::write(base.join("real/file"), "").unwrap();
        symlink("real", base.join("link")).unwrap();
        symlink("/dev/null", base.join("node")).unwrap();
        Self(base)
    }

    fn at(&self, name: &str) -> PathBuf {
        self.0.join(name)
    }
}

impl Drop for Scratch {
    fn drop(&mut self) {
        fs::remove_dir_all(&self.0).ok();
    }
}

#[test]
fn a_source_is_opened_once_however_often_it_is_granted() {
    let policy = policy(json!({
        "cwd": "/ws", "extra_ro_paths": ["/ws/r", "/ws/r", "/alias"], "extra_rw_paths": ["/ws/r"],
        "tool_paths": ["/tool"], "extra_protect_paths": ["/ws/.git", "/ws/.git"],
        "grant_sources": [["/ws/r", "/source"], ["/alias", "/source"], ["/tool", "/source"],
                          ["/ws", "/source"], ["/ws/.git", "/source"]]
    }));
    let mut opened = Vec::new();
    let sources = open_each(&policy, |path| {
        opened.push(path.to_owned());
        Ok(File::open("/").unwrap().into())
    })
    .unwrap();
    let paths = ["/ws", "/source", "/ws/.git"].map(PathBuf::from);
    assert_eq!(opened, paths);
    assert_eq!(sources.len(), paths.len());
    assert!(paths.iter().all(|path| sources.contains_key(path)));
}

#[test]
fn a_link_at_the_end_of_a_path_or_on_the_way_fails_the_start() {
    let scratch = Scratch::new("links");
    let (real, link) = (scratch.at("real"), scratch.at("link"));
    for path in [link.clone(), link.join("file")] {
        let shown = path.display();
        for (field, kind) in LISTS {
            let refused = open(&policy(json!({"cwd": real, field: [path]})), false);
            assert_eq!(refused.unwrap_err(), format!("{kind} {shown}: {BECAME}"));
        }
        let refused = open(&policy(json!({"cwd": path})), false);
        assert_eq!(refused.unwrap_err(), format!("workspace {shown}: {BECAME}"));
        // A pair is no leave to follow a link: its resolved path was one that had none.
        for (field, kind) in &LISTS[..3] {
            let refused = open(
                &policy(
                    json!({"cwd": real, *field: ["/name"], "grant_sources": [["/name", path]]}),
                ),
                false,
            );
            assert_eq!(
                refused.unwrap_err(),
                format!("{kind} /name (bound from {shown}): {BECAME}")
            );
        }
    }
    let plain = policy(json!({
        "cwd": real, "extra_ro_paths": [link], "grant_sources": [[link, real]],
        "extra_rw_paths": [real.join("file")]
    }));
    let sources = open(&plain, false).unwrap();
    assert!(is_folder(&fstat(&sources[&real]).unwrap()));
    assert!(!is_folder(&fstat(&sources[&real.join("file")]).unwrap()));
}

#[test]
fn a_device_is_named_by_its_own_path_and_is_a_device() {
    let scratch = Scratch::new("devices");
    let device = |path: &Path| {
        // A grant of the same path does not stand in for the check.
        open(
            &policy(json!({"extra_ro_paths": [path], "extra_device_paths": [path]})),
            false,
        )
        .map(|sources| sources.len())
    };
    assert_eq!(device(Path::new("/dev/null")), Ok(2));
    let file = scratch.at("real/file");
    let refused = format!(
        "extra_device path {} is not a character or block device",
        file.display()
    );
    assert_eq!(device(&file), Err(refused));
    let absent = scratch.at("absent");
    let refused = format!(
        "extra_device path {} is not present on the host: No such file or directory (os error 2)",
        absent.display()
    );
    assert_eq!(device(&absent), Err(refused));
    let node = scratch.at("node");
    assert_eq!(
        open(&policy(json!({"extra_device_paths": [node]})), false).unwrap_err(),
        format!(
            "extra_device path {}: a symbolic link is on this path, and a jail follows none. Name \
             the device the link leads to.",
            node.display()
        )
    );
}

#[test]
fn only_an_absent_path_is_left_out() {
    let fail = |field: &str, error: Errno| {
        let names = policy(json!({"cwd": "/ws", field: ["/name"]}));
        open_each(&names, |path| {
            if path == Path::new("/name") {
                Err(error)
            } else {
                Ok(File::open("/").unwrap().into())
            }
        })
        .map(|sources| sources.len())
    };
    for (field, kind) in LISTS {
        for error in [
            Errno::ENOENT,
            Errno::ENOTDIR,
            Errno::EACCES,
            Errno::ENAMETOOLONG,
        ] {
            assert_eq!(fail(field, error), Ok(1), "{kind} {error}");
        }
        // Left out for the launcher's own shortage, a protected path would be writable.
        assert_eq!(
            fail(field, Errno::EMFILE),
            Err(format!(
                "{kind} /name cannot be opened: Too many open files (os error 24)"
            ))
        );
        for (error, said) in [
            (Errno::ENOSYS, "Function not implemented"),
            (Errno::EPERM, "Operation not permitted"),
        ] {
            assert_eq!(
                fail(field, error),
                Err(format!(
                    "the launcher cannot open paths without following links (openat2: {said}): \
                     this needs Linux 5.6 and a seccomp profile that allows the call."
                ))
            );
        }
    }
    assert_eq!(
        open_each(&policy(json!({"cwd": "/ws"})), |_| Err(Errno::ENOENT)).unwrap_err(),
        "workspace /ws cannot be resolved: No such file or directory (os error 2)"
    );
}

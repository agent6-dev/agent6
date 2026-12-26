// SPDX-License-Identifier: Apache-2.0
use std::fs;
use std::os::unix::fs::{symlink, MetadataExt, PermissionsExt};
use std::path::PathBuf;

use nix::fcntl::AT_FDCWD;

use super::*;
use crate::system::sources::open_nofollow;

/// A folder that stands in for the new root, beside a host folder that no mount point may be in.
struct Scratch {
    base: PathBuf,
    name: PathBuf,
    host: PathBuf,
}

impl Scratch {
    fn new(test: &str) -> Self {
        let temp = std::env::temp_dir().canonicalize().unwrap();
        let base = temp.join(format!("agent6-jail-{test}-{}", std::process::id()));
        let (name, host) = (base.join("root"), base.join("host"));
        fs::create_dir_all(name.join("real/deep")).unwrap();
        fs::create_dir_all(host.join("held")).unwrap();
        fs::write(name.join("real/file"), "kept").unwrap();
        fs::write(host.join("file"), "kept").unwrap();
        for (link, to) in [
            ("inside", "real".into()),
            ("outside", host.clone()),
            ("to-file", host.join("file")),
            ("nowhere", host.join("made")),
            ("real/up", "..".into()),
        ] {
            symlink::<PathBuf, _>(to, name.join(link)).unwrap();
        }
        Self { base, name, host }
    }

    fn root(&self) -> Root<'_> {
        Root::new(open_nofollow(AT_FDCWD, &self.name).unwrap(), &self.name)
    }

    fn at(&self, name: &str) -> PathBuf {
        self.name.join(name)
    }

    /// The host folder holds what it held: no link led anything there.
    fn assert_host_untouched(&self) {
        let mut names: Vec<_> = fs::read_dir(&self.host)
            .unwrap()
            .map(|entry| entry.unwrap().file_name())
            .collect();
        names.sort_unstable();
        assert_eq!(names, ["file", "held"]);
        assert!(fs::read_dir(self.host.join("held"))
            .unwrap()
            .next()
            .is_none());
        assert_eq!(fs::read(self.host.join("file")).unwrap(), b"kept");
    }
}

impl Drop for Scratch {
    fn drop(&mut self) {
        fs::remove_dir_all(&self.base).ok();
    }
}

fn is_at(found: Found<OwnedFd>, path: &Path) -> bool {
    let there = fs::symlink_metadata(path).unwrap();
    let opened = fstat(found.handle().unwrap()).unwrap();
    (opened.st_dev, opened.st_ino) == (there.dev(), there.ino())
}

#[test]
fn an_open_tells_what_is_there_from_an_absent_point_and_from_each_place_of_a_link() {
    let scratch = Scratch::new("found");
    let root = scratch.root();
    for (name, there) in [
        ("", ""),
        ("real", "real"),
        ("real/file", "real/file"),
        ("real/deep/../file", "real/file"),
        ("real/..", ""),
    ] {
        let found = root.open(&scratch.at(name)).unwrap();
        assert!(is_at(found, &scratch.at(there)), "{name}");
    }
    let long = "n".repeat(256);
    for name in ["absent", "real/absent/deeper", "real/file/below", &long] {
        let found = root.open(&scratch.at(name)).unwrap();
        assert!(matches!(found, Found::Absent), "{name}");
    }
    for name in ["inside", "outside", "to-file", "nowhere", "real/up"] {
        let found = root.open(&scratch.at(name)).unwrap();
        assert!(matches!(found, Found::LinkAtEnd), "{name}");
    }
    for name in [
        "inside/file",
        "inside/absent",
        "outside/held",
        "to-file/below",
        "nowhere/deeper",
        "real/up/real",
        "inside/..",
    ] {
        let found = root.open(&scratch.at(name)).unwrap();
        assert!(matches!(found, Found::LinkOnTheWay), "{name}");
    }
    // No `..` leaves the root, whatever is there.
    let left = root.open(&scratch.at("../host")).map(drop).unwrap_err();
    assert_eq!(left.raw_os_error(), Some(libc::EXDEV));
}

#[test]
fn an_absent_mount_point_is_made_with_each_folder_above_it() {
    let scratch = Scratch::new("made");
    let root = scratch.root();
    // Without the umask, which belongs to the whole process.
    let mode = |name| fs::metadata(scratch.at(name)).unwrap().permissions().mode() & 0o777;
    let plain = scratch.base.join("plain");
    fs::create_dir(&plain).unwrap();
    fs::write(plain.join("file"), "").unwrap();
    let [folder, file] = [plain.clone(), plain.join("file")]
        .map(|path| fs::metadata(path).unwrap().permissions().mode() & 0o777);

    let found = root.folder(&scratch.at("new/a/b")).unwrap();
    assert!(is_at(found, &scratch.at("new/a/b")));
    let found = root.make(&scratch.at("new/c/node"), false).unwrap();
    assert!(is_at(found, &scratch.at("new/c/node")));
    assert!(fs::metadata(scratch.at("new/c/node")).unwrap().is_file());
    for (name, expected) in [
        ("new", folder),
        ("new/a/b", folder),
        ("new/c", folder),
        ("new/c/node", file),
    ] {
        assert_eq!(mode(name), expected, "{name}");
    }
    // A name with a `..` ends where the kernel takes it, as `create_dir_all` has it.
    let found = root.folder(&scratch.at("up/../beside")).unwrap();
    assert!(is_at(found, &scratch.at("beside")));
    assert!(scratch.at("up").is_dir());
}

#[test]
fn what_is_at_a_mount_point_is_used_as_it_is() {
    let scratch = Scratch::new("reused");
    let root = scratch.root();
    let kept = scratch.at("real/file");
    fs::set_permissions(&kept, fs::Permissions::from_mode(0o000)).unwrap();
    assert!(is_at(root.make(&kept, false).unwrap(), &kept));
    fs::set_permissions(&kept, fs::Permissions::from_mode(0o600)).unwrap();
    assert_eq!(fs::read(&kept).unwrap(), b"kept");
    let folder = scratch.at("real");
    assert!(is_at(root.folder(&folder).unwrap(), &folder));
    // The kinds are compared when a mount is attached.
    assert!(is_at(root.make(&folder, false).unwrap(), &folder));
    assert!(is_at(root.make(&kept, true).unwrap(), &kept));
}

/// The words that `create_dir_all` and `File::create` have, for a file at the end and on the way.
#[test]
fn a_mount_point_that_cannot_be_made_has_the_words_of_the_system() {
    let scratch = Scratch::new("refused");
    let root = scratch.root();
    let said = |made: io::Result<Found<OwnedFd>>| made.map(drop).unwrap_err().to_string();
    let file = scratch.at("real/file");
    let (exists, no_folder) = ("File exists (os error 17)", "Not a directory (os error 20)");
    for (path, whole, end) in [
        (file.clone(), exists, None),
        (file.join("a"), no_folder, Some(exists)),
        (file.join("a/b"), no_folder, Some(no_folder)),
        (file.join("a/b/c"), no_folder, Some(no_folder)),
    ] {
        let std = fs::create_dir_all(&path).unwrap_err().to_string();
        assert_eq!([said(root.folder(&path)), std], [whole; 2], "{path:?}");
        let Some(end) = end else { continue };
        let std = fs::create_dir_all(path.parent().unwrap()).unwrap_err();
        for folder in [true, false] {
            assert_eq!(said(root.make(&path, folder)), end, "{path:?}");
        }
        assert_eq!(std.to_string(), end, "{path:?}");
    }
    assert_eq!(fs::read(&file).unwrap(), b"kept");
}

#[test]
fn nothing_is_made_where_a_link_leads() {
    let scratch = Scratch::new("unfollowed");
    let root = scratch.root();
    for name in ["outside", "to-file", "nowhere"] {
        let target = scratch.at(name);
        for made in [
            root.folder(&target),
            root.make(&target, true),
            root.make(&target, false),
        ] {
            assert!(matches!(made, Ok(Found::LinkAtEnd)), "{name}");
        }
        for below in ["held", "new", "new/deeper"] {
            let target = target.join(below);
            for made in [
                root.folder(&target),
                root.make(&target, true),
                root.make(&target, false),
            ] {
                assert!(matches!(made, Ok(Found::LinkOnTheWay)), "{name}/{below}");
            }
        }
        assert!(root.new_file(&target).is_err(), "{name}");
        assert!(root.new_file(&target.join("new")).is_err(), "{name}");
        assert!(root.link("to", &target.join("new")).is_err(), "{name}");
    }
    assert!(!scratch.at("inside/new").exists());
    scratch.assert_host_untouched();
}

#[test]
fn the_launchers_own_file_and_link_go_where_nothing_is() {
    let scratch = Scratch::new("own");
    let root = scratch.root();
    let empty = scratch.at(".empty");
    root.new_file(&empty).unwrap();
    assert_eq!(fs::read(&empty).unwrap(), b"");
    root.unlink(&empty).unwrap();
    assert!(!empty.exists());
    root.link("deep/x", &scratch.at("real/link")).unwrap();
    let link = fs::read_link(scratch.at("real/link")).unwrap();
    assert_eq!(link, Path::new("deep/x"));
    // A mask that showed a file of the host would not be empty.
    let taken = root.new_file(&scratch.at("real/file")).map(drop);
    assert_eq!(taken.unwrap_err().raw_os_error(), Some(libc::EEXIST));
    assert_eq!(fs::read(scratch.at("real/file")).unwrap(), b"kept");
}

#[test]
fn an_open_that_asks_for_a_retry_is_tried_10106_times_and_gives_its_last_answer() {
    // The answers of the calls: `EAGAIN` up to a number of them, then the given one.
    let run = |retries: usize, then: nix::Result<u8>| {
        let mut calls = 0;
        let answer = tried(|| {
            calls += 1;
            // Where nothing ends the retry, this ends the test.
            assert!(calls <= 10106, "call {calls}");
            if calls <= retries {
                Err(Errno::EAGAIN)
            } else {
                then
            }
        });
        (answer, calls)
    };
    assert_eq!(run(usize::MAX, Ok(7)), (Err(Errno::EAGAIN), 10106));
    assert_eq!(run(10105, Ok(7)), (Ok(7), 10106));
    assert_eq!(run(0, Err(Errno::EMFILE)), (Err(Errno::EMFILE), 1));
}

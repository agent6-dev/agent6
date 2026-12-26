// SPDX-License-Identifier: Apache-2.0
//! The links in the jail's home to the granted folders of the operator's home.
//!
//! Earlier commands write a persistent home, so nothing there is trusted: each folder is opened
//! below the handle of the one above it, no link is followed, and only an empty one is removed.

use std::ffi::OsStr;
use std::io;
use std::os::fd::OwnedFd;
use std::path::{Component, Path, PathBuf};

use nix::errno::Errno;
use nix::fcntl::readlinkat;
use nix::sys::stat::{fstat, mkdirat, Mode};
use nix::unistd::{symlinkat, unlinkat, UnlinkatFlags};

use crate::system::plan::paths;
use crate::system::sources::{is_folder, open_nofollow, Sources};
use crate::Policy;

/// How often a place is looked at: another start or a command can change it between two calls.
const TRIES: usize = 8;

/// What keeps a link from its place.
#[derive(Debug)]
enum Obstacle {
    /// One that is not empty.
    Folder,
    File,
    Link(PathBuf),
    Error(io::Error),
}

impl From<Errno> for Obstacle {
    fn from(error: Errno) -> Self {
        Self::Error(error.into())
    }
}

/// Make each link in the home that `open` gives a handle of. A failure is a warning.
pub fn make(policy: &Policy, sources: &Sources, open: impl Fn() -> io::Result<OwnedFd>) {
    for (place, grant) in &policy.home_links {
        if !sources.contains_key(paths::grant_source(policy, grant)) {
            continue;
        }
        if let Err((at, obstacle)) = link(&open, place, grant) {
            eprintln!("{}", warning(grant, &policy.home.join(at), &obstacle));
        }
    }
}

/// Make the link at `place`, and each folder above it. The error has the part that stopped it.
fn link(
    open: impl Fn() -> io::Result<OwnedFd>,
    place: &Path,
    grant: &Path,
) -> Result<(), (PathBuf, Obstacle)> {
    let stopped = |obstacle| (place.to_path_buf(), obstacle);
    // A `..` or a `/` would lead out of the home.
    let inside = place
        .components()
        .all(|part| matches!(part, Component::Normal(_)));
    let mut above = place.iter();
    let Some(name) = above.next_back().filter(|_| inside) else {
        return Err(stopped(Errno::EINVAL.into()));
    };
    let mut folder = open().map_err(|error| stopped(Obstacle::Error(error)))?;
    let mut at = PathBuf::new();
    for part in above {
        at.push(part);
        folder = enter(&folder, part).map_err(|obstacle| (at.clone(), obstacle))?;
    }
    put(&folder, name, grant).map_err(stopped)
}

/// Open the folder `name`, made where nothing is.
fn enter(above: &OwnedFd, name: &OsStr) -> Result<OwnedFd, Obstacle> {
    match mkdirat(above, name, Mode::S_IRWXU) {
        Ok(()) | Err(Errno::EEXIST) => {}
        Err(error) => return Err(error.into()),
    }
    match open_nofollow(above, Path::new(name)) {
        Ok(found) if is_folder(&fstat(&found)?) => Ok(found),
        Ok(_) => Err(Obstacle::File),
        Err(Errno::ELOOP) => Err(Obstacle::Link(readlinkat(above, name)?.into())),
        Err(error) => Err(error.into()),
    }
}

/// Make the link `name` to `grant`, in place of nothing or of an empty folder.
fn put(folder: &OwnedFd, name: &OsStr, grant: &Path) -> Result<(), Obstacle> {
    for _ in 0..TRIES {
        match symlinkat(grant, folder, name) {
            Err(Errno::EEXIST) => {}
            made => return Ok(made?),
        }
        let there = match unlinkat(folder, name, UnlinkatFlags::RemoveDir) {
            Ok(()) | Err(Errno::ENOENT) => continue,
            Err(Errno::ENOTDIR) => readlinkat(folder, name),
            Err(Errno::ENOTEMPTY) => return Err(Obstacle::Folder),
            Err(error) => return Err(error.into()),
        };
        match there {
            Ok(target) if Path::new(&target) == grant => return Ok(()),
            Ok(target) => return Err(Obstacle::Link(target.into())),
            Err(Errno::EINVAL) => return Err(Obstacle::File),
            Err(Errno::ENOENT) => {}
            Err(error) => return Err(error.into()),
        }
    }
    Err(Errno::EEXIST.into())
}

fn warning(grant: &Path, at: &Path, obstacle: &Obstacle) -> String {
    let (grant, at) = (grant.display(), at.display());
    let there =
        |what: &str| format!("{at} is {what}. Move it away, and the next start makes the link.");
    let why = match obstacle {
        Obstacle::Folder => there("a folder that is not empty"),
        Obstacle::File => there("a file"),
        // A command can have chosen the target, and an operator's terminal prints it.
        Obstacle::Link(to) => there(&format!(
            "a link to {}",
            to.to_string_lossy().escape_debug()
        )),
        Obstacle::Error(error) => format!("cannot make {at}: {error}."),
    };
    format!(
        "[agent6-jail] warning: {grant} is granted, but HOME in the jail has no link to it: {why}"
    )
}

#[cfg(test)]
mod tests {
    use std::fs;
    use std::os::unix::fs::{symlink, MetadataExt};

    use nix::fcntl::AT_FDCWD;
    use serde_json::json;

    use super::*;

    /// A jail's home, and beside it a folder that no link may lead a call into.
    struct Scratch(PathBuf);

    impl Scratch {
        fn new(test: &str) -> Self {
            let temp = std::env::temp_dir().canonicalize().unwrap();
            let base = temp.join(format!("agent6-jail-links-{test}-{}", std::process::id()));
            fs::create_dir_all(base.join("home")).unwrap();
            fs::create_dir_all(base.join("outside/tool")).unwrap();
            Self(base)
        }

        fn home(&self) -> PathBuf {
            self.0.join("home")
        }

        /// Link `place` to `/grant`; the error is the warning of the start.
        fn link(&self, place: &str) -> Result<(), String> {
            let open = || Ok(open_nofollow(AT_FDCWD, &self.home())?);
            link(open, Path::new(place), Path::new("/grant")).map_err(|(at, obstacle)| {
                warning(Path::new("/grant"), &self.home().join(at), &obstacle)
            })
        }
    }

    impl Drop for Scratch {
        fn drop(&mut self) {
            fs::remove_dir_all(&self.0).ok();
        }
    }

    const UNLINKED: &str =
        "[agent6-jail] warning: /grant is granted, but HOME in the jail has no link to it:";

    #[test]
    fn a_link_goes_where_nothing_is_or_an_empty_folder_and_is_found_again() {
        let scratch = Scratch::new("made");
        let home = scratch.home();
        fs::create_dir(home.join("empty")).unwrap();
        for place in ["tool", "a/b/tool", "a/b/other", "empty"] {
            assert_eq!(scratch.link(place), Ok(()), "{place}");
            let made = fs::symlink_metadata(home.join(place)).unwrap().ino();
            assert_eq!(
                fs::read_link(home.join(place)).unwrap(),
                Path::new("/grant")
            );
            assert_eq!(scratch.link(place), Ok(()), "{place} again");
            let found = fs::symlink_metadata(home.join(place)).unwrap().ino();
            assert_eq!(found, made, "{place}");
        }
        for folder in ["a", "a/b"] {
            let mode = fs::symlink_metadata(home.join(folder)).unwrap().mode();
            assert_eq!(mode & 0o7777, 0o700, "{folder}");
        }
    }

    #[test]
    fn each_obstacle_stays_and_has_its_words() {
        let scratch = Scratch::new("words");
        let (home, outside) = (scratch.home(), scratch.0.join("outside"));
        fs::create_dir_all(home.join("full/kept")).unwrap();
        fs::write(home.join("file"), "kept").unwrap();
        symlink(&outside, home.join("out")).unwrap();
        symlink("/x\n\u{1b}[2J", home.join("planted")).unwrap();
        for (place, at, what) in [
            ("full", "full", "a folder that is not empty".into()),
            ("file", "file", "a file".into()),
            ("file/tool", "file", "a file".into()),
            ("out", "out", format!("a link to {}", outside.display())),
            (
                "out/tool",
                "out",
                format!("a link to {}", outside.display()),
            ),
            ("planted", "planted", r"a link to /x\n\u{1b}[2J".into()),
        ] {
            let at = home.join(at);
            let said = format!(
                "{UNLINKED} {} is {what}. Move it away, and the next start makes the link.",
                at.display()
            );
            let before = fs::symlink_metadata(&at).unwrap().ino();
            assert_eq!(scratch.link(place), Err(said), "{place}");
            assert_eq!(fs::symlink_metadata(&at).unwrap().ino(), before, "{place}");
        }
        // No removal and no link went through `out`: its empty folder is there, and is one.
        let kept = fs::symlink_metadata(outside.join("tool")).unwrap();
        assert!(kept.is_dir());
        assert_eq!(fs::read_dir(&outside).unwrap().count(), 1);
    }

    #[test]
    fn any_other_error_is_the_systems_and_names_what_was_not_made() {
        let scratch = Scratch::new("errors");
        let long = "n".repeat(256);
        for (place, at, error) in [
            (
                long.clone(),
                long.clone(),
                "File name too long (os error 36)",
            ),
            (
                format!("{long}/tool"),
                long,
                "File name too long (os error 36)",
            ),
            (
                "../out".into(),
                "../out".into(),
                "Invalid argument (os error 22)",
            ),
            (
                "a/../../out".into(),
                "a/../../out".into(),
                "Invalid argument (os error 22)",
            ),
        ] {
            let at = scratch.home().join(at);
            let said = format!("{UNLINKED} cannot make {}: {error}.", at.display());
            assert_eq!(scratch.link(&place), Err(said));
        }
        fs::remove_dir(scratch.home()).unwrap();
        let at = scratch.home().join("a/tool");
        let error = "No such file or directory (os error 2)";
        let said = format!("{UNLINKED} cannot make {}: {error}.", at.display());
        assert_eq!(scratch.link("a/tool"), Err(said));
        assert_eq!(fs::read_dir(&scratch.0).unwrap().count(), 1);
    }

    #[test]
    fn only_a_grant_whose_source_was_opened_gets_a_link() {
        let scratch = Scratch::new("opened");
        let policy: Policy = serde_json::from_value(json!({
            "cwd": "/", "argv": [], "memory_limit_mib": 0, "home": scratch.home(),
            "home_links": [["named", "/named"], ["plain", "/plain"], ["absent", "/absent"]],
            "grant_sources": [["/named", "/real"], ["/absent", "/nowhere"]],
        }))
        .unwrap();
        let open = || Ok(open_nofollow(AT_FDCWD, &scratch.home())?);
        let opened = ["/real", "/plain", "/absent"].map(|path| (path.into(), open().unwrap()));
        make(&policy, &Sources::from(opened), open);
        let mut made: Vec<_> = fs::read_dir(scratch.home())
            .unwrap()
            .map(|entry| entry.unwrap().file_name())
            .collect();
        made.sort_unstable();
        assert_eq!(made, ["named", "plain"]);
        let target = fs::read_link(scratch.home().join("named")).unwrap();
        assert_eq!(target, Path::new("/named"));
    }
}

// SPDX-License-Identifier: Apache-2.0
//! The one function that makes a bind, and the mount table that words its refusal.

use std::collections::BTreeMap;
use std::fs;
use std::os::fd::{AsFd, BorrowedFd};
use std::path::{Path, PathBuf};

use nix::errno::Errno;
use nix::mount::MsFlags;
use nix::sys::stat::{fstat, stat};

use super::mount_calls::{mount_setattr, move_mount, open_tree};
use crate::system::plan::{self, MountSpec};
use crate::system::sources::is_folder;

/// The step of a bind that failed. Nothing of the bind is attached.
#[derive(Debug, PartialEq)]
pub enum BindError {
    Bind(Errno),
    Remount(Errno),
    /// A nested mount refused its flags; None where the mount table shows none that would.
    Submount(Option<PathBuf>, Errno),
}

impl BindError {
    /// Word the error, `bind` or `remount` before the system's words for that step.
    pub fn text(&self, bind: &str, remount: &str) -> String {
        match self {
            Self::Bind(e) => format!("{bind}{e}"),
            Self::Remount(e) => format!("{remount}{e}"),
            Self::Submount(Some(name), e) => {
                format!("remount of submount {}: {e}", name.display())
            }
            Self::Submount(None, e) => format!("remount of a submount: {e}"),
        }
    }
}

/// Clone what a handle holds, set the flags of `floor` on the clone, then attach it.
///
/// The clone is made here and not at the open, so it holds a mount moved below the source since.
/// No mount of it is ever seen without its flags. Without a floor it keeps those of the source.
pub fn bind(source: impl AsFd, bind: &MountSpec, floor: Option<MsFlags>) -> Result<(), BindError> {
    let whole = if bind.flags.contains(MsFlags::MS_REC) {
        libc::AT_RECURSIVE as libc::c_uint
    } else {
        0
    };
    let clone = open_tree(source.as_fd(), whole).map_err(BindError::Bind)?;
    if let Some(floor) = floor {
        let attributes = plan::floor_attributes(floor);
        if let Err(error) = mount_setattr(clone.as_fd(), whole, attributes) {
            // The error does not say which mount of the tree refused. The top alone does.
            mount_setattr(clone.as_fd(), 0, attributes).map_err(BindError::Remount)?;
            let table = fs::read("/proc/self/mountinfo").unwrap_or_default();
            let nested = read_only_submount(&table, bind.source);
            return Err(BindError::Submount(nested, error));
        }
    }
    attach(clone.as_fd(), &bind.target).map_err(BindError::Bind)
}

/// `mount` answers `ENOTDIR` to a file on a folder and a folder on a file, `move_mount` `EINVAL`.
fn attach(clone: BorrowedFd, target: &Path) -> nix::Result<()> {
    if is_folder(&fstat(clone)?) != is_folder(&stat(target)?) {
        return Err(Errno::ENOTDIR);
    }
    move_mount(clone, target, 0)
}

/// One mountinfo path field, with the kernel's octal escapes (\040 space, \011
/// tab, \012 newline, \134 backslash) resolved. Bytes throughout: a path is not
/// required to be UTF-8, and a lossy decode would name a different file.
fn mountinfo_path(field: &[u8]) -> PathBuf {
    use std::ffi::OsString;
    use std::os::unix::ffi::OsStringExt;
    let mut out: Vec<u8> = Vec::with_capacity(field.len());
    let mut i = 0;
    while i < field.len() {
        let esc = field
            .get(i + 1..i + 4)
            .filter(|d| d.iter().all(|c| (b'0'..=b'7').contains(c)));
        match esc {
            Some(digits) if field[i] == b'\\' => {
                let val = digits
                    .iter()
                    .fold(0u32, |acc, d| acc * 8 + u32::from(d - b'0'));
                out.push(val as u8);
                i += 4;
            }
            _ => {
                out.push(field[i]);
                i += 1;
            }
        }
    }
    PathBuf::from(OsString::from_vec(out))
}

/// What a mount table line says of a mount.
#[derive(Clone, Copy)]
struct Listed {
    read_only: bool,
    unbindable: bool,
}

/// A later mount shadows earlier lines at or below its path. Walk backwards
/// so a recursive bind's own copies survive but the mounts it covered do not.
fn live_mounts(raw: &[u8]) -> BTreeMap<PathBuf, Listed> {
    let mut live = BTreeMap::new();
    for line in raw.rsplit(|b| *b == b'\n') {
        let mut fields = line.split(|b| *b == b' ').skip(4);
        let (Some(mp), Some(options)) = (fields.next().map(mountinfo_path), fields.next()) else {
            continue;
        };
        if !mp.ancestors().any(|ancestor| live.contains_key(ancestor)) {
            let listed = Listed {
                read_only: options.split(|b| *b == b',').any(|option| option == b"ro"),
                // The optional fields end at a hyphen.
                unbindable: fields
                    .take_while(|field| *field != b"-")
                    .any(|field| field == b"unbindable"),
            };
            live.insert(mp, listed);
        }
    }
    live
}

/// Paths sort by component: all strict descendants follow `dir` together.
fn submounts(mounts: &BTreeMap<PathBuf, Listed>, dir: &Path) -> Vec<PathBuf> {
    use std::ops::Bound::{Excluded, Unbounded};
    mounts
        .range::<Path, _>((Excluded(dir), Unbounded))
        .map(|(mp, _)| mp)
        .take_while(|mp| mp.starts_with(dir))
        .cloned()
        .collect()
}

/// Name the first read-only mount below `dir`, relative to it, that a bind of `dir` carries.
fn read_only_submount(raw: &[u8], dir: &Path) -> Option<PathBuf> {
    let mounts = live_mounts(raw);
    // The jail's own root is below a workspace that holds /tmp: unbindable, it stays out whole.
    let mut left_out: Option<PathBuf> = None;
    for mp in submounts(&mounts, dir) {
        if left_out.as_ref().is_some_and(|top| mp.starts_with(top)) {
            continue;
        }
        if mounts[&mp].unbindable {
            left_out = Some(mp);
        } else if mounts[&mp].read_only {
            return mp.strip_prefix(dir).ok().map(Path::to_path_buf);
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_file_on_a_folder_and_a_folder_on_a_file_are_no_directory() {
        let base = std::env::temp_dir().join(format!("agent6-jail-kinds-{}", std::process::id()));
        let (folder, file) = (base.join("folder"), base.join("file"));
        fs::create_dir_all(&folder).unwrap();
        fs::write(&file, "").unwrap();
        let onto = |source: &Path, target: &Path| {
            attach(fs::File::open(source).unwrap().as_fd(), target).unwrap_err()
        };
        let refused = [onto(&file, &folder), onto(&folder, &file)];
        let absent = onto(&file, &base.join("absent"));
        fs::remove_dir_all(&base).unwrap();
        assert_eq!(refused, [Errno::ENOTDIR; 2]);
        assert_eq!(absent, Errno::ENOENT);
    }

    #[test]
    fn a_failed_step_takes_the_callers_words_and_a_nested_mount_its_own() {
        let e = Errno::EPERM;
        let said = |error: BindError| error.text("bind: ", "remount: ");
        assert_eq!(
            said(BindError::Bind(e)),
            "bind: EPERM: Operation not permitted"
        );
        assert_eq!(
            said(BindError::Remount(e)),
            "remount: EPERM: Operation not permitted"
        );
        assert_eq!(
            said(BindError::Submount(Some("a/b".into()), e)),
            "remount of submount a/b: EPERM: Operation not permitted"
        );
        assert_eq!(
            said(BindError::Submount(None, e)),
            "remount of a submount: EPERM: Operation not permitted"
        );
    }

    #[test]
    fn the_first_read_only_mount_below_the_source_is_named() {
        // The line of /ws/a says that its filesystem is read-only, not the mount.
        let raw: &[u8] = b"23 22 0:2 / /ws ro - ext4 /dev/y rw\n\
24 23 0:3 / /ws/a rw,nosuid shared:5 - tmpfs tmpfs ro\n\
26 23 0:5 / /ws/d ro - ext4 /dev/y rw\n\
25 23 0:4 / /ws/b\\040c nosuid,ro master:1 - ext4 /dev/y rw\n";
        let named = |dir| read_only_submount(raw, Path::new(dir));
        assert_eq!(named("/ws"), Some("b c".into()));
        assert_eq!(named("/ws/a"), None);
    }

    /// With /tmp as the workspace, the read-only binds of the jail's own root were named.
    #[test]
    fn a_mount_below_the_unbindable_stage_is_not_named() {
        let raw: &[u8] = b"23 22 0:2 / /tmp rw - ext4 /dev/y rw\n\
24 23 0:3 / /tmp/held ro shared:1 - tmpfs tmpfs rw\n\
25 23 0:4 / /tmp/agent6-jail-root-a rw unbindable - tmpfs tmpfs rw\n\
26 25 0:5 / /tmp/agent6-jail-root-a/root rw - tmpfs tmpfs rw\n\
27 26 0:6 / /tmp/agent6-jail-root-a/root/usr ro - ext4 /dev/x rw\n";
        assert_eq!(
            read_only_submount(raw, Path::new("/tmp")),
            Some("held".into())
        );
    }

    #[test]
    fn submounts_lists_carried_submounts_and_decodes_escapes() {
        let raw: &[u8] = b"22 1 0:1 / / rw - ext4 /dev/x rw\n\
23 22 0:2 / /ws rw - ext4 /dev/y rw\n\
24 23 0:3 / /ws/a\\040b rw - tmpfs tmpfs rw\n";
        let ws = Path::new("/ws");
        let got = submounts(&live_mounts(raw), ws);
        assert_eq!(got, vec![PathBuf::from("/ws/a b")]);
    }

    #[test]
    fn a_later_bind_over_an_ancestor_shadows_the_subtree() {
        // The workspace bind carried /ws/.git/objects in; the protect bind
        // then covered /ws/.git, so the old objects line no longer resolves
        // to its mount. The protect bind's own recursive copy does.
        let raw: &[u8] = b"23 22 0:2 / /ws rw - ext4 /dev/y rw\n\
24 23 0:3 / /ws/.git/objects rw - tmpfs tmpfs rw\n\
25 23 0:4 / /ws/.git ro - ext4 /dev/y ro\n\
26 25 0:3 / /ws/.git/objects ro - tmpfs tmpfs ro\n";
        let ws = Path::new("/ws");
        let got = submounts(&live_mounts(raw), ws);
        assert_eq!(
            got,
            vec![PathBuf::from("/ws/.git"), PathBuf::from("/ws/.git/objects")]
        );
    }

    #[test]
    fn an_overmount_at_the_same_path_shadows_the_earlier_one() {
        let raw: &[u8] = b"23 22 0:2 / /ws rw - ext4 /dev/y rw\n\
24 23 0:3 / /ws/v rw - tmpfs a rw\n\
25 23 0:4 / /ws/v rw - tmpfs b rw\n";
        let ws = Path::new("/ws");
        let got = submounts(&live_mounts(raw), ws);
        assert_eq!(got, vec![PathBuf::from("/ws/v")]);
    }

    #[test]
    fn a_descendant_mount_shadows_nothing_and_prefixes_are_component_wise() {
        let raw: &[u8] = b"23 22 0:2 / /ws rw - ext4 /dev/y rw\n\
24 23 0:3 / /ws/v rw - tmpfs a rw\n\
25 24 0:4 / /ws/v/deep rw - tmpfs b rw\n\
26 22 0:5 / /wsx rw - tmpfs c rw\n";
        let ws = Path::new("/ws");
        let got = submounts(&live_mounts(raw), ws);
        assert_eq!(
            got,
            vec![PathBuf::from("/ws/v"), PathBuf::from("/ws/v/deep")]
        );
    }
}

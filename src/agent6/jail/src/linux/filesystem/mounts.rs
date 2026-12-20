// SPDX-License-Identifier: Apache-2.0
//! Bind mounts carry the same restrictions on every submount.

use std::collections::BTreeSet;
use std::fs;
use std::io;
use std::path::{Path, PathBuf};

use nix::mount::{mount, MsFlags};
use nix::sys::statvfs::{statvfs, FsFlags};

/// Mount flags a bind remount must repeat: the kernel refuses (EPERM) a
/// remount that would CLEAR nosuid/nodev/noexec/atime flags the bind
/// inherited from its source filesystem (e.g. a host /tmp mounted
/// nosuid,nodev), so read them off the mounted dst and carry them over.
pub fn carried_mount_flags(dst: &Path) -> MsFlags {
    let mut flags = MsFlags::empty();
    if let Ok(st) = statvfs(dst) {
        let f = st.flags();
        if f.contains(FsFlags::ST_NOSUID) {
            flags |= MsFlags::MS_NOSUID;
        }
        if f.contains(FsFlags::ST_NODEV) {
            flags |= MsFlags::MS_NODEV;
        }
        if f.contains(FsFlags::ST_NOEXEC) {
            flags |= MsFlags::MS_NOEXEC;
        }
        if f.contains(FsFlags::ST_NOATIME) {
            flags |= MsFlags::MS_NOATIME;
        }
        if f.contains(FsFlags::ST_NODIRATIME) {
            flags |= MsFlags::MS_NODIRATIME;
        }
        // ST_RELATIME by raw bit (0x1000, kernel ABI): the kernel sets it in
        // f_flag on every libc, but neither nix's FsFlags nor the libc crate
        // defines the constant on musl, and the release wheel builds musl.
        const ST_RELATIME_BIT: libc::c_ulong = 0x1000;
        if f.bits() & ST_RELATIME_BIT != 0 {
            flags |= MsFlags::MS_RELATIME;
        }
    }
    flags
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

pub fn read_mounts() -> io::Result<BTreeSet<PathBuf>> {
    Ok(live_mounts(&fs::read("/proc/self/mountinfo")?))
}

/// A later mount shadows earlier lines at or below its path. Walk backwards
/// so a recursive bind's own copies survive but the mounts it covered do not.
fn live_mounts(raw: &[u8]) -> BTreeSet<PathBuf> {
    let mut live = BTreeSet::new();
    for mp in raw
        .rsplit(|b| *b == b'\n')
        .filter_map(|line| line.split(|b| *b == b' ').nth(4))
        .map(mountinfo_path)
    {
        if !mp.ancestors().any(|ancestor| live.contains(ancestor)) {
            live.insert(mp);
        }
    }
    live
}

/// Paths sort by component: all strict descendants follow the source together.
pub fn submounts(mounts: &BTreeSet<PathBuf>, source: &Path, dst: &Path) -> Vec<PathBuf> {
    use std::ops::Bound::{Excluded, Unbounded};
    mounts
        .range::<Path, _>((Excluded(source), Unbounded))
        .map_while(|mp| mp.strip_prefix(source).ok())
        .map(|relative| dst.join(relative))
        .collect()
}

pub fn floor_submounts(dst: &Path, flags: MsFlags) -> io::Result<()> {
    let dir = dst.canonicalize().unwrap_or_else(|_| dst.to_path_buf());
    remount_submounts(dst, flags, submounts(&read_mounts()?, &dir, &dir))
}

/// Repeat a bind's own `flags` on every mount NESTED under `dst`.
///
/// MS_REC is silently IGNORED on MS_REMOUNT -- recursive attribute changes need
/// mount_setattr(AT_RECURSIVE) -- so a recursive bind carries its whole subtree
/// in and then makes only its TOP mount read-only. Probed: a tmpfs nested inside
/// a read-only grant arrived `rw,relatime` and a jailed command wrote a file
/// that was still on the host afterwards.
///
/// Hand-written on purpose, not a missing mount_setattr(AT_RECURSIVE) call:
/// mount_setattr is Linux 5.12+, and `full` admits Landlock-less kernels
/// older than that, where these binds are the ONLY filesystem boundary. The
/// loop must work exactly on the kernels the syscall is absent from.
pub fn remount_submounts(dst: &Path, flags: MsFlags, paths: Vec<PathBuf>) -> io::Result<()> {
    for mp in paths {
        mount(
            Some(""),
            &mp,
            Some(""),
            MsFlags::MS_BIND | MsFlags::MS_REMOUNT | flags | carried_mount_flags(&mp),
            Some(""),
        )
        .map_err(|e| {
            io::Error::other(format!(
                "remount of submount {}: {e}",
                mp.strip_prefix(dst).unwrap_or(&mp).display()
            ))
        })?;
    }
    Ok(())
}

/// Read-only plus the nosuid/nodev floor: what every bind the child may not
/// write carries, top mount and submounts alike.
pub const RO_FLOOR: MsFlags = MsFlags::MS_RDONLY
    .union(MsFlags::MS_NOSUID)
    .union(MsFlags::MS_NODEV);
/// The floor alone, for the binds that are writable by design.
pub const RW_FLOOR: MsFlags = MsFlags::MS_NOSUID.union(MsFlags::MS_NODEV);

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn grant_submounts_follow_the_source_to_each_destination() {
        let raw = b"21 1 0:1 / /real rw - tmpfs a rw\n\
22 21 0:2 / /real/nest/stale rw - tmpfs b rw\n\
23 21 0:3 / /real/nest rw - tmpfs c rw\n\
24 23 0:4 / /real/nest/a\\040b rw - tmpfs d rw\n\
25 1 0:5 / /really rw - tmpfs e rw\n";
        let mounts = live_mounts(raw);
        for path in ["/root/alias", "/root/ws/grant", "/root/alias"] {
            let dst = Path::new(path);
            assert_eq!(
                submounts(&mounts, Path::new("/real"), dst),
                vec![dst.join("nest"), dst.join("nest/a b")]
            );
        }
    }

    #[test]
    fn submounts_lists_carried_submounts_and_decodes_escapes() {
        let raw: &[u8] = b"22 1 0:1 / / rw - ext4 /dev/x rw\n\
23 22 0:2 / /ws rw - ext4 /dev/y rw\n\
24 23 0:3 / /ws/a\\040b rw - tmpfs tmpfs rw\n";
        let ws = Path::new("/ws");
        let got = submounts(&live_mounts(raw), ws, ws);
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
        let got = submounts(&live_mounts(raw), ws, ws);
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
        let got = submounts(&live_mounts(raw), ws, ws);
        assert_eq!(got, vec![PathBuf::from("/ws/v")]);
    }

    #[test]
    fn a_descendant_mount_shadows_nothing_and_prefixes_are_component_wise() {
        let raw: &[u8] = b"23 22 0:2 / /ws rw - ext4 /dev/y rw\n\
24 23 0:3 / /ws/v rw - tmpfs a rw\n\
25 24 0:4 / /ws/v/deep rw - tmpfs b rw\n\
26 22 0:5 / /wsx rw - tmpfs c rw\n";
        let ws = Path::new("/ws");
        let got = submounts(&live_mounts(raw), ws, ws);
        assert_eq!(
            got,
            vec![PathBuf::from("/ws/v"), PathBuf::from("/ws/v/deep")]
        );
    }
}

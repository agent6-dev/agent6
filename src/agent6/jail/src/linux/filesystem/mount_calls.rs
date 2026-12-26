// SPDX-License-Identifier: Apache-2.0
//! The kernel's mount calls on handles, which nix does not wrap.

use std::os::fd::{AsRawFd, BorrowedFd, FromRawFd, OwnedFd, RawFd};
use std::path::Path;

use libc::{c_uint, mount_attr};
use nix::errno::Errno;
use nix::fcntl::AT_FDCWD;
use nix::NixPath;

/// No call has this flag, so each answers `EINVAL` to it where it is there and allowed.
const UNKNOWN: c_uint = 1 << 31;

/// Clone the mount at a handle, detached; with `AT_RECURSIVE`, the mounts below it too.
pub fn open_tree(source: BorrowedFd, flags: c_uint) -> nix::Result<OwnedFd> {
    let clone = libc::OPEN_TREE_CLONE | libc::OPEN_TREE_CLOEXEC | libc::AT_EMPTY_PATH as c_uint;
    let (source, path, flags) = (source.as_raw_fd(), c"".as_ptr(), clone | flags);
    // SAFETY: the path is a C string of the program's own, and the call writes no memory.
    let fd = Errno::result(unsafe { libc::syscall(libc::SYS_open_tree, source, path, flags) })?;
    // SAFETY: the call returned a new descriptor, and nothing else owns it.
    Ok(unsafe { OwnedFd::from_raw_fd(fd as RawFd) })
}

/// Set and clear attributes of a mount; with `AT_RECURSIVE`, of all mounts below it or of none.
pub fn mount_setattr(
    tree: BorrowedFd,
    flags: c_uint,
    (attr_set, attr_clr): (u64, u64),
) -> nix::Result<()> {
    let attr = mount_attr {
        attr_set,
        attr_clr,
        propagation: 0,
        userns_fd: 0,
    };
    let (tree, path) = (tree.as_raw_fd(), c"".as_ptr());
    let flags = libc::AT_EMPTY_PATH as c_uint | flags;
    let (attr, size) = (&raw const attr, size_of::<mount_attr>());
    // SAFETY: the kernel only reads, `size` bytes of `attr` at most, and both pointers are live.
    let done = unsafe { libc::syscall(libc::SYS_mount_setattr, tree, path, flags, attr, size) };
    Errno::result(done).map(drop)
}

/// Attach a detached clone at a mount point, given by name with links followed.
pub fn move_mount(tree: BorrowedFd, target: &Path, flags: c_uint) -> nix::Result<()> {
    let (tree, path, at) = (tree.as_raw_fd(), c"".as_ptr(), libc::AT_FDCWD);
    let flags = libc::MOVE_MOUNT_F_EMPTY_PATH | libc::MOVE_MOUNT_T_SYMLINKS | flags;
    let done = target.with_nix_path(|target| {
        let target = target.as_ptr();
        // SAFETY: both paths are C strings that outlive the call, which writes no memory.
        unsafe { libc::syscall(libc::SYS_move_mount, tree, path, at, target, flags) }
    })?;
    Errno::result(done).map(drop)
}

/// Check that the kernel has the three calls and that no filter refuses one.
pub fn check() -> Result<(), String> {
    let nowhere = Path::new("");
    for (call, answer) in [
        ("open_tree", open_tree(AT_FDCWD, UNKNOWN).map(drop)),
        ("mount_setattr", mount_setattr(AT_FDCWD, UNKNOWN, (0, 0))),
        ("move_mount", move_mount(AT_FDCWD, nowhere, UNKNOWN)),
    ] {
        if let Some(refusal) = refusal(call, answer) {
            return Err(refusal);
        }
    }
    Ok(())
}

fn refusal(call: &str, answer: nix::Result<()>) -> Option<String> {
    let Err(error @ (Errno::ENOSYS | Errno::EPERM)) = answer else {
        return None;
    };
    Some(format!(
        "the launcher cannot make mounts from handles ({call}: {}): this needs Linux 5.12 and a \
         seccomp profile that allows the call.",
        error.desc()
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_call_that_is_missing_or_refused_is_named_with_the_systems_error() {
        for (call, error, said) in [
            ("open_tree", Errno::ENOSYS, "Function not implemented"),
            ("mount_setattr", Errno::ENOSYS, "Function not implemented"),
            ("move_mount", Errno::EPERM, "Operation not permitted"),
        ] {
            assert_eq!(
                refusal(call, Err(error)),
                Some(format!(
                    "the launcher cannot make mounts from handles ({call}: {said}): this needs \
                     Linux 5.12 and a seccomp profile that allows the call."
                ))
            );
            // An unknown flag: the call is there.
            assert_eq!(refusal(call, Err(Errno::EINVAL)), None);
            assert_eq!(refusal(call, Ok(())), None);
        }
    }
}

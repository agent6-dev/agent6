// SPDX-License-Identifier: Apache-2.0
//! The kernel's mount calls on handles, which nix does not wrap.

use std::ffi::CStr;
use std::os::fd::{AsRawFd, BorrowedFd, FromRawFd, OwnedFd, RawFd};
use std::ptr;

use libc::{c_int, c_long, c_uint, mount_attr};
use nix::errno::Errno;
use nix::fcntl::AT_FDCWD;

/// No call has this flag, so each that takes flags answers `EINVAL` where it is there and allowed.
const UNKNOWN: c_uint = 1 << 31;

/// Own the descriptor that a call has just returned.
fn own(returned: c_long) -> nix::Result<OwnedFd> {
    let fd = Errno::result(returned)?;
    // SAFETY: the call returned a new descriptor, and nothing else owns it.
    Ok(unsafe { OwnedFd::from_raw_fd(fd as RawFd) })
}

/// Clone the mount at a handle, detached; with `AT_RECURSIVE`, the mounts below it too.
pub fn open_tree(source: BorrowedFd, flags: c_uint) -> nix::Result<OwnedFd> {
    let clone = libc::OPEN_TREE_CLONE | libc::OPEN_TREE_CLOEXEC | libc::AT_EMPTY_PATH as c_uint;
    let (source, path, flags) = (source.as_raw_fd(), c"".as_ptr(), clone | flags);
    // SAFETY: the path is a C string of the program's own, and the call writes no memory.
    own(unsafe { libc::syscall(libc::SYS_open_tree, source, path, flags) })
}

/// Begin a file system of a type. `fsconfig` sets it up, and `fsmount` mounts it.
pub fn fsopen(fs_type: &CStr, flags: c_uint) -> nix::Result<OwnedFd> {
    let (fs_type, flags) = (fs_type.as_ptr(), libc::FSOPEN_CLOEXEC | flags);
    // SAFETY: the type is a C string that outlives the call, which writes no memory.
    own(unsafe { libc::syscall(libc::SYS_fsopen, fs_type, flags) })
}

/// Set an option of a file system, or run a command, which has neither key nor value.
pub fn fsconfig(
    file_system: BorrowedFd,
    command: c_uint,
    key: Option<&CStr>,
    value: Option<&CStr>,
) -> nix::Result<()> {
    let [key, value] = [key, value].map(|text| text.map_or(ptr::null(), CStr::as_ptr));
    let (file_system, aux) = (file_system.as_raw_fd(), 0 as c_int);
    // SAFETY: each pointer is null or a C string that outlives the call, which writes no memory.
    let done = unsafe { libc::syscall(libc::SYS_fsconfig, file_system, command, key, value, aux) };
    Errno::result(done).map(drop)
}

/// Mount a file system that has been created, detached, with these attributes.
pub fn fsmount(file_system: BorrowedFd, flags: c_uint, attributes: u64) -> nix::Result<OwnedFd> {
    let (file_system, flags) = (file_system.as_raw_fd(), libc::FSMOUNT_CLOEXEC | flags);
    let attributes = attributes as c_uint;
    // SAFETY: the call takes no pointer.
    own(unsafe { libc::syscall(libc::SYS_fsmount, file_system, flags, attributes) })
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

/// Attach a detached mount to the mount point of a handle.
pub fn move_mount(mount: BorrowedFd, point: BorrowedFd, flags: c_uint) -> nix::Result<()> {
    let (mount, point, path) = (mount.as_raw_fd(), point.as_raw_fd(), c"".as_ptr());
    let flags = libc::MOVE_MOUNT_F_EMPTY_PATH | libc::MOVE_MOUNT_T_EMPTY_PATH | flags;
    // SAFETY: the path is a C string of the program's own, and the call writes no memory.
    let done = unsafe { libc::syscall(libc::SYS_move_mount, mount, path, point, path, flags) };
    Errno::result(done).map(drop)
}

/// Check that the kernel has the six calls and that no filter refuses one.
pub fn check() -> Result<(), String> {
    let create = libc::FSCONFIG_CMD_CREATE;
    for (call, answer) in [
        ("open_tree", open_tree(AT_FDCWD, UNKNOWN).map(drop)),
        ("mount_setattr", mount_setattr(AT_FDCWD, UNKNOWN, (0, 0))),
        ("move_mount", move_mount(AT_FDCWD, AT_FDCWD, UNKNOWN)),
        ("fsopen", fsopen(c"tmpfs", UNKNOWN).map(drop)),
        // It takes no flags, and answers `EINVAL` to a descriptor below 0.
        ("fsconfig", fsconfig(AT_FDCWD, create, None, None)),
        ("fsmount", fsmount(AT_FDCWD, UNKNOWN, 0).map(drop)),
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
            ("fsopen", Errno::EPERM, "Operation not permitted"),
            ("fsconfig", Errno::EPERM, "Operation not permitted"),
            ("fsmount", Errno::EPERM, "Operation not permitted"),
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

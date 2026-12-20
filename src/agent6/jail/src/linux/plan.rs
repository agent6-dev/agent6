// SPDX-License-Identifier: Apache-2.0
//! Linux namespaces, identity maps, Landlock scopes and seccomp rules, without kernel calls.

use std::os::fd::RawFd;

use landlock::{BitFlags, Scope};
use nix::sched::CloneFlags;

pub const HOLDER_FLAGS: CloneFlags = CloneFlags::CLONE_NEWUSER.union(CloneFlags::CLONE_NEWNET);

pub enum Network {
    Host,
    Private,
    /// Only `full` takes ownership of these descriptors, one per `setns` call.
    Session([(RawFd, CloneFlags); 2]),
}

pub fn network(name: &str, user: Option<RawFd>, net: Option<RawFd>) -> Result<Network, String> {
    match (name, user, net) {
        ("host", _, _) => Ok(Network::Host),
        ("none", _, _) => Ok(Network::Private),
        // Joining the network needs CAP_SYS_ADMIN in the user namespace that owns it.
        ("session", Some(user), Some(net)) => Ok(Network::Session([
            (user, CloneFlags::CLONE_NEWUSER),
            (net, CloneFlags::CLONE_NEWNET),
        ])),
        ("session", _, _) => Err("network = session needs --userns-fd and --netns-fd".into()),
        _ => Err(format!("unknown network: {name}")),
    }
}

impl Network {
    pub fn unshare_flags(&self) -> CloneFlags {
        let private = CloneFlags::CLONE_NEWNS
            | CloneFlags::CLONE_NEWPID
            | CloneFlags::CLONE_NEWIPC
            | CloneFlags::CLONE_NEWUTS;
        match self {
            Self::Host => private | CloneFlags::CLONE_NEWUSER,
            Self::Private => private | HOLDER_FLAGS,
            Self::Session(_) => private,
        }
    }

    // The PID namespace already keeps signals inside the jail.
    pub fn full_scopes(&self) -> Option<BitFlags<Scope>> {
        match self {
            Self::Host => Some(Scope::AbstractUnixSocket.into()),
            Self::Private | Self::Session(_) => None,
        }
    }
}

// Partial shares both the host's network and its PID namespace.
pub fn partial_scopes() -> BitFlags<Scope> {
    Scope::AbstractUnixSocket | Scope::Signal
}

// Mapping the caller to root would change how tools such as tar restore ownership.
pub fn id_map(id: u32) -> String {
    format!("{id} {id} 1\n")
}

// libc (0.2.x) doesn't define SYS_kexec_file_load for the musl aarch64 target
// even though the syscall exists there (arm64 #294). Use the number to
// block a new-kernel load on arm64 too.
#[cfg(target_arch = "aarch64")]
const SYS_KEXEC_FILE_LOAD: i64 = 294;
#[cfg(not(target_arch = "aarch64"))]
const SYS_KEXEC_FILE_LOAD: i64 = libc::SYS_kexec_file_load;

pub const DENIED_SYSCALLS: &[i64] = &[
    libc::SYS_ptrace,
    libc::SYS_process_vm_readv,
    libc::SYS_process_vm_writev,
    libc::SYS_kcmp,
    // pidfd_getfd steals an already-open fd out of another process's table
    // -- the pidfd-era way to do what ptrace's fd access did, without
    // calling ptrace. It is gated only by ptrace_may_access, the SAME check
    // that gates process_vm_readv/writev and kcmp above; those are denied
    // regardless, so this belongs beside them. Left off, a jailed command's
    // one barrier to lifting a live fd (a provider socket, a secrets or
    // transcript fd) out of the agent under `partial` -- no user namespace
    // there -- is that check plus the host's yama tunable, which is 0 on
    // many distros and in many containers. seccomp is the layer that must
    // not depend on either. pidfd_open (the handle) is harmless alone and
    // stays allowed; this is the reach.
    libc::SYS_pidfd_getfd,
    // io_uring submits file/network ops through a shared ring that kernel
    // worker threads execute -- so those ops never appear as syscalls and
    // this filter never sees them. Landlock still hooks the ring's FS ops
    // (worker threads inherit the domain on a current kernel), so it is not
    // a live FS bypass here; but that is a kernel-version property, and the
    // seccomp layer must not lean on it. Denying io_uring_setup is a
    // COMPLETE block, not a leaky one: enter/register need a ring this call
    // creates, so none can exist. Matches podman/docker, whose default
    // allow-list profiles omit io_uring entirely. Nothing a build/test does
    // needs it; a program that genuinely must have it is the signal to run
    // unsandboxed (isolation = "none"), the same coarse escape hatch a
    // container user reaches for with seccomp=unconfined.
    libc::SYS_io_uring_setup,
    // userfaultfd hands a process a fd that stalls page faults on demand --
    // the race-window primitive most kernel UAF/heap exploits use to win.
    // Not an escape by itself. Blocked here rather than left to the
    // vm.unprivileged_userfaultfd=0 sysctl, which is a host tunable this
    // layer must not depend on (same reasoning as pidfd_getfd + io_uring).
    libc::SYS_userfaultfd,
    libc::SYS_mount,
    // umount2 is the unmount call on every arch here. There is no second
    // spelling to add: the legacy `umount` is number 22 of the I386 table,
    // and 22 in the 64-bit one is `pipe`. A foreign-arch caller cannot reach
    // the i386 table either -- seccompiler's prologue kills on arch mismatch.
    libc::SYS_umount2,
    libc::SYS_pivot_root,
    // These seven calls are the new mount API. Under `full`, a
    // child that kept CAP_SYS_ADMIN over its mount namespace could clear
    // MOUNT_ATTR_RDONLY on the .git protect bind with mount_setattr(2), or move the
    // bind with open_tree and move_mount, and defeat protect_git. `drop_capabilities`
    // takes that capability from every child. Classic mount(2) is already denied
    // above; these complete the coverage.
    libc::SYS_mount_setattr,
    libc::SYS_open_tree,
    libc::SYS_move_mount,
    libc::SYS_fsopen,
    libc::SYS_fsconfig,
    libc::SYS_fsmount,
    libc::SYS_fspick,
    libc::SYS_setns,
    libc::SYS_unshare,
    libc::SYS_kexec_load,
    SYS_KEXEC_FILE_LOAD,
    libc::SYS_bpf,
    libc::SYS_perf_event_open,
    libc::SYS_keyctl,
    libc::SYS_add_key,
    libc::SYS_request_key,
    libc::SYS_init_module,
    libc::SYS_finit_module,
    libc::SYS_delete_module,
    libc::SYS_reboot,
    libc::SYS_swapon,
    libc::SYS_swapoff,
    // The whole clock-setting family, not three of its four names:
    // clock_adjtime sets the offset just as adjtimex does.
    libc::SYS_settimeofday,
    libc::SYS_adjtimex,
    libc::SYS_clock_settime,
    libc::SYS_clock_adjtime,
];
// Deliberately NOT here: clone/clone3 with CLONE_NEWUSER|CLONE_NEWNS. A
// nested namespace grants no new access -- the whole mount family above is
// denied, the Landlock domain and this filter are both inherited and
// irrevocable, and mknod checks caps against the init userns. seccomp can't
// read clone3's flags (behind a struct pointer) to filter them, and denying
// clone3 outright would break glibc/Go spawning (they fall back to clone
// only on ENOSYS). This deny-list is defense-in-depth over namespaces +
// Landlock, not a boundary; see docs/security.md.

// Setuid/setgid bits, denied by ARGUMENT rather than by syscall: an ordinary
// chmod is normal work, but setting S_ISUID/S_ISGID writes a bit that lands
// on the HOST inode and outlives the jail. Under `sudo agent6 --allow-root`
// the uid_map makes the child real root, so that bit would be a setuid-root
// binary sitting in the operator's workspace -- local root for anyone who
// runs it. mount nosuid does not help: it stops the JAIL honouring the bit,
// not the host. The mode argument is a scalar, so seccomp can test it.
pub const SETID_BITS: [u64; 2] = [0o4000, 0o2000];

/// Syscall, mode argument and, for open and openat, the flags argument and creation flag.
pub type SetidWrite = (i64, u8, Option<(u8, i32)>);

pub fn setid_writes() -> Vec<SetidWrite> {
    // fchmodat2 (Linux 6.6+) supersedes fchmodat and takes the mode in the same
    // argument, so without it the newest kernels hand back the exact write this
    // filter exists to stop. libc 0.2.x does not define SYS_fchmodat2 for every
    // target, so name it -- 452 on both x86_64 and aarch64.
    const SYS_FCHMODAT2: i64 = 452;
    // arm64 has no bare chmod(2).
    #[cfg(target_arch = "aarch64")]
    let chmod_syscalls: [(i64, u8); 3] = [
        (libc::SYS_fchmod, 1),
        (libc::SYS_fchmodat, 2),
        (SYS_FCHMODAT2, 2),
    ];
    #[cfg(not(target_arch = "aarch64"))]
    let chmod_syscalls: [(i64, u8); 4] = [
        (libc::SYS_chmod, 1),
        (libc::SYS_fchmod, 1),
        (libc::SYS_fchmodat, 2),
        (SYS_FCHMODAT2, 2),
    ];
    // The CREATE family carries the same bits to the same host inode: creat(2)
    // and mknod(2) take a mode outright, open/openat take one whenever the flags
    // ask for a new file. Their mode is a vararg the kernel ignores without
    // O_CREAT/O_TMPFILE (uninitialized stack on an ordinary open), so those
    // entries name the flags argument too -- conditions within a rule are AND-ed.
    // openat2 keeps its mode behind a struct pointer, out of seccomp's reach,
    // the same limit clone3 has above.
    let mut setid_syscalls: Vec<SetidWrite> = vec![
        (libc::SYS_mknodat, 2, None),
        (libc::SYS_openat, 3, Some((2, libc::O_CREAT))),
        (libc::SYS_openat, 3, Some((2, libc::O_TMPFILE))),
    ];
    #[cfg(not(target_arch = "aarch64"))]
    setid_syscalls.extend([
        (libc::SYS_creat, 1, None),
        (libc::SYS_mknod, 1, None),
        (libc::SYS_open, 2, Some((1, libc::O_CREAT))),
        (libc::SYS_open, 2, Some((1, libc::O_TMPFILE))),
    ]);
    setid_syscalls.extend(chmod_syscalls.map(|(syscall, mode_arg)| (syscall, mode_arg, None)));
    setid_syscalls
}

// Device nodes. Blocked by MODE, not outright: `mkfifo` and socket nodes go
// through the same syscalls and builds legitimately use them. Under
// `sudo agent6` with `partial` the child is real root with no MS_NODEV
// bind, so a block device for the host disk in its own workspace would
// read and write raw sectors past every path rule. `drop_capabilities`
// takes CAP_MKNOD, Landlock denies it too (MakeChar/MakeBlock handled and
// granted nowhere), and this rule denies the call beside them.
// Under `full`, the user namespace denies it as well.
pub const FILE_TYPE_MASK: u64 = libc::S_IFMT as u64;
pub const DEVICE_TYPES: [u64; 2] = [libc::S_IFBLK as u64, libc::S_IFCHR as u64];

// arm64 has no bare mknod(2); its mknodat carries the mode one arg later.
#[cfg(target_arch = "aarch64")]
pub const MKNOD_SYSCALLS: [(i64, u8); 1] = [(libc::SYS_mknodat, 2)];
#[cfg(not(target_arch = "aarch64"))]
pub const MKNOD_SYSCALLS: [(i64, u8); 2] = [(libc::SYS_mknod, 1), (libc::SYS_mknodat, 2)];

#[cfg(test)]
mod tests {
    use super::*;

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
}

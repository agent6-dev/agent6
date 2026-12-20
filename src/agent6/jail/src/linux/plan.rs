// SPDX-License-Identifier: Apache-2.0
//! Linux namespaces, identity maps, Landlock and seccomp rules, without kernel calls.

use std::collections::HashSet;
use std::os::fd::RawFd;
use std::path::{Path, PathBuf};

use landlock::{Access, AccessFs, BitFlags, Scope, ABI};
use nix::sched::CloneFlags;

use crate::Policy;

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

pub struct LandlockSets {
    pub handled: BitFlags<AccessFs>,
    all: BitFlags<AccessFs>,
    read: BitFlags<AccessFs>,
    read_noexec: BitFlags<AccessFs>,
}

pub fn landlock_sets() -> LandlockSets {
    // V2 added Refer for cross-directory renames and hard links. V3 also
    // restricts truncation. An unhandled right is unrestricted, so handle
    // device creation too but never grant it, even on writable paths.
    let handled = AccessFs::from_all(ABI::V3);
    let read = AccessFs::from_read(ABI::V3);
    LandlockSets {
        handled,
        all: handled & !AccessFs::MakeChar & !AccessFs::MakeBlock,
        read,
        read_noexec: read & !AccessFs::Execute,
    }
}

const SYSTEM_RO: [&str; 6] = ["/usr", "/bin", "/sbin", "/lib", "/lib64", "/etc"];
const PARTIAL_SYSTEM_RW: [&str; 1] = ["/tmp"];
const DEVICE_READS: [&str; 5] = [
    "/dev/null",
    "/dev/zero",
    "/dev/urandom",
    "/dev/random",
    "/dev/full",
];
const DEVICE_WRITES: [&str; 3] = ["/dev/null", "/dev/zero", "/dev/full"];

/// Only `Required` fails the launch on an open error. Host devices must pass
/// validation even when the subsequent open would fail.
#[derive(Debug, PartialEq)]
pub enum FsRule<'a> {
    Required(&'a Path, BitFlags<AccessFs>, &'static str),
    Optional(&'a Path, BitFlags<AccessFs>, &'static str),
    /// Append the path to the rule name in diagnostics.
    OptionalWithPath(&'a Path, BitFlags<AccessFs>, &'static str),
    Walk(&'a Path, BitFlags<AccessFs>, &'a HashSet<PathBuf>),
    HostDevice(&'a Path, BitFlags<AccessFs>),
    HostWrite(&'a Path, BitFlags<AccessFs>, &'a HashSet<PathBuf>),
}

fn fixed(path: &'static str, access: impl Into<BitFlags<AccessFs>>) -> FsRule<'static> {
    FsRule::Optional(Path::new(path), access.into(), path)
}

impl LandlockSets {
    pub fn full_rules<'a>(&self, policy: &'a Policy) -> Vec<FsRule<'a>> {
        use FsRule::*;
        // Only mounts and synthetic parents exist after pivot. Listing them
        // grants no file reads. Both writable system paths are private tmpfs.
        let mut rules = vec![
            Required(Path::new("/"), AccessFs::ReadDir.into(), "root listing"),
            Optional(&policy.cwd, self.all, "cwd"),
            fixed("/tmp", self.all),
            fixed("/dev/shm", self.all),
            fixed("/proc", self.read_noexec),
        ];
        for path in SYSTEM_RO {
            rules.push(fixed(path, self.read));
        }
        rules.push(fixed("/dev", self.read));
        rules.push(fixed("/dev/pts", AccessFs::ReadFile | AccessFs::WriteFile));
        for path in &policy.tool_paths {
            rules.push(Optional(path, self.read, "tool"));
        }
        for path in DEVICE_WRITES {
            rules.push(fixed(path, AccessFs::WriteFile));
        }
        for path in &policy.extra_device_paths {
            rules.push(OptionalWithPath(
                path,
                self.read | AccessFs::WriteFile,
                "dev",
            ));
        }
        // The bind targets are the grant names, not the host sources.
        for path in &policy.extra_ro_paths {
            rules.push(OptionalWithPath(path, self.read, "ro"));
        }
        for path in &policy.extra_rw_paths {
            rules.push(OptionalWithPath(path, self.all, "rw"));
        }
        rules
    }

    pub fn partial_rules<'a>(
        &self,
        policy: &'a Policy,
        protect_set: &'a HashSet<PathBuf>,
    ) -> Vec<FsRule<'a>> {
        use FsRule::*;
        let mut rules = if protect_set.is_empty() {
            vec![OptionalWithPath(&policy.cwd, self.all, "rw cwd")]
        } else {
            vec![
                OptionalWithPath(&policy.cwd, self.read, "r cwd"),
                Walk(&policy.cwd, self.all, protect_set),
            ]
        };
        for path in &policy.extra_device_paths {
            rules.push(HostDevice(path, self.read | AccessFs::WriteFile));
        }
        for path in PARTIAL_SYSTEM_RW {
            rules.push(HostWrite(Path::new(path), self.all, protect_set));
        }
        for path in &policy.extra_rw_paths {
            rules.push(HostWrite(policy.grant_source(path), self.all, protect_set));
        }
        for path in SYSTEM_RO {
            rules.push(OptionalWithPath(Path::new(path), self.read, "ro"));
        }
        for path in &policy.extra_ro_paths {
            rules.push(OptionalWithPath(policy.grant_source(path), self.read, "ro"));
        }
        for path in &policy.tool_paths {
            rules.push(OptionalWithPath(path, self.read, "ro"));
        }
        // A recursive read of the host's /dev would expose /dev/shm too.
        for path in DEVICE_READS {
            rules.push(fixed(path, AccessFs::ReadFile));
        }
        for path in DEVICE_WRITES {
            rules.push(fixed(path, AccessFs::WriteFile));
        }
        rules
    }
}

#[derive(Debug, PartialEq)]
pub enum Carve {
    Skip,
    Escape,
    Descend,
    Grant,
}

pub fn shadows_protection(path: &Path, protect_set: &HashSet<PathBuf>) -> bool {
    protect_set.iter().any(|prot| prot.starts_with(path))
}

/// PathFd follows symlinks. Skip protected names and targets before the
/// directory test. A recursive grant on a parent would cover its protected children.
pub fn carve(
    path: &Path,
    canon: &Path,
    cwd: &Path,
    protect_set: &HashSet<PathBuf>,
    is_dir: impl FnOnce() -> bool,
) -> Carve {
    if protect_set.contains(path) || protect_set.iter().any(|prot| canon.starts_with(prot)) {
        Carve::Skip
    } else if !canon.starts_with(cwd) {
        Carve::Escape
    } else if is_dir() && shadows_protection(canon, protect_set) {
        Carve::Descend
    } else {
        Carve::Grant
    }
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

    #[test]
    fn landlock_sets_handle_everything_and_the_writable_set_cannot_make_devices() {
        let sets = landlock_sets();
        assert_eq!(sets.handled, AccessFs::from_all(ABI::V3));
        assert!(sets
            .handled
            .contains(AccessFs::MakeChar | AccessFs::MakeBlock));
        assert!(!sets.all.contains(AccessFs::MakeChar));
        assert!(!sets.all.contains(AccessFs::MakeBlock));
        assert_eq!(
            sets.all | AccessFs::MakeChar | AccessFs::MakeBlock,
            sets.handled
        );
    }

    #[test]
    fn landlock_read_carries_execute_and_read_noexec_does_not() {
        let sets = landlock_sets();
        assert!(sets.read.contains(AccessFs::Execute));
        assert!(!sets.read_noexec.contains(AccessFs::Execute));
        assert_eq!(sets.read_noexec | AccessFs::Execute, sets.read);
    }

    #[test]
    fn full_opens_mount_names_and_partial_opens_the_first_sources_in_rule_order() {
        use FsRule::*;
        let policy: Policy = serde_json::from_str(
            r#"{
                "cwd":"/work", "argv":["true"], "memory_limit_mib":0,
                "extra_ro_paths":["/read"], "extra_rw_paths":["/write"],
                "grant_sources":[["/read","/r"],["/read","/other"],["/write","/w"]],
                "tool_paths":["/tool"], "extra_device_paths":["/dev/fuse"]
            }"#,
        )
        .unwrap();
        let sets = landlock_sets();
        let device = sets.read | AccessFs::WriteFile;
        assert_eq!(
            sets.full_rules(&policy),
            [
                Required(Path::new("/"), AccessFs::ReadDir.into(), "root listing"),
                Optional(&policy.cwd, sets.all, "cwd"),
                fixed("/tmp", sets.all),
                fixed("/dev/shm", sets.all),
                Optional(Path::new("/proc"), sets.read_noexec, "/proc"),
                fixed("/usr", sets.read),
                fixed("/bin", sets.read),
                fixed("/sbin", sets.read),
                fixed("/lib", sets.read),
                fixed("/lib64", sets.read),
                fixed("/etc", sets.read),
                fixed("/dev", sets.read),
                fixed("/dev/pts", AccessFs::ReadFile | AccessFs::WriteFile),
                Optional(Path::new("/tool"), sets.read, "tool"),
                fixed("/dev/null", AccessFs::WriteFile),
                fixed("/dev/zero", AccessFs::WriteFile),
                fixed("/dev/full", AccessFs::WriteFile),
                OptionalWithPath(Path::new("/dev/fuse"), device, "dev"),
                OptionalWithPath(Path::new("/read"), sets.read, "ro"),
                OptionalWithPath(Path::new("/write"), sets.all, "rw"),
            ]
        );

        let protected = HashSet::from([PathBuf::from("/work/.git")]);
        assert_eq!(
            sets.partial_rules(&policy, &protected),
            [
                OptionalWithPath(&policy.cwd, sets.read, "r cwd"),
                Walk(&policy.cwd, sets.all, &protected),
                HostDevice(Path::new("/dev/fuse"), device),
                HostWrite(Path::new("/tmp"), sets.all, &protected),
                HostWrite(Path::new("/w"), sets.all, &protected),
                OptionalWithPath(Path::new("/usr"), sets.read, "ro"),
                OptionalWithPath(Path::new("/bin"), sets.read, "ro"),
                OptionalWithPath(Path::new("/sbin"), sets.read, "ro"),
                OptionalWithPath(Path::new("/lib"), sets.read, "ro"),
                OptionalWithPath(Path::new("/lib64"), sets.read, "ro"),
                OptionalWithPath(Path::new("/etc"), sets.read, "ro"),
                OptionalWithPath(Path::new("/r"), sets.read, "ro"),
                OptionalWithPath(Path::new("/tool"), sets.read, "ro"),
                fixed("/dev/null", AccessFs::ReadFile),
                fixed("/dev/zero", AccessFs::ReadFile),
                fixed("/dev/urandom", AccessFs::ReadFile),
                fixed("/dev/random", AccessFs::ReadFile),
                fixed("/dev/full", AccessFs::ReadFile),
                fixed("/dev/null", AccessFs::WriteFile),
                fixed("/dev/zero", AccessFs::WriteFile),
                fixed("/dev/full", AccessFs::WriteFile),
            ]
        );
        assert_eq!(
            sets.partial_rules(&policy, &HashSet::new())[0],
            OptionalWithPath(&policy.cwd, sets.all, "rw cwd")
        );
    }

    #[test]
    fn carving_skips_protection_and_escapes_before_testing_for_a_directory() {
        let cwd = Path::new("/work");
        let protected = HashSet::from([PathBuf::from("/work/ops/spec")]);
        let link = Path::new("/work/link");
        let spec = Path::new("/work/ops/spec");
        let unexpected_stat = || panic!("unexpected stat");
        for (path, resolved, verdict) in [
            (spec, link, Carve::Skip),
            (link, spec, Carve::Skip),
            (link, Path::new("/work/ops/spec/file"), Carve::Skip),
            (link, Path::new("/outside"), Carve::Escape),
        ] {
            assert_eq!(
                carve(path, resolved, cwd, &protected, unexpected_stat),
                verdict
            );
        }
        let ops = Path::new("/work/ops");
        assert_eq!(carve(link, ops, cwd, &protected, || true), Carve::Descend);
        assert_eq!(carve(link, ops, cwd, &protected, || false), Carve::Grant);
        assert_eq!(carve(link, link, cwd, &protected, || true), Carve::Grant);
    }
}

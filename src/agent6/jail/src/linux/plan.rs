// SPDX-License-Identifier: Apache-2.0
//! Linux dispatch and confinement decisions without kernel calls.

use std::collections::HashSet;
use std::os::fd::RawFd;
use std::path::{Path, PathBuf};

use landlock::{Access, AccessFs, BitFlags, Scope, ABI};
use nix::mount::MsFlags;
use nix::sched::CloneFlags;
use nix::sys::statvfs::FsFlags;

use crate::Policy;

pub mod paths;

#[derive(Debug, PartialEq)]
pub enum Mode {
    Once,
    Exec,
    Serve,
}

enum Isolation {
    Full,
    Partial,
    Unconfined,
    Unknown,
}

pub struct Plan {
    pub policy: Policy,
    pub mode: Mode,
    isolation: Isolation,
}

/// An unknown level must survive path and network checks but can never run.
pub fn decide(policy: Policy) -> Plan {
    let mode = match policy.mode.as_str() {
        "serve" => Mode::Serve,
        "exec" => Mode::Exec,
        _ => Mode::Once,
    };
    let isolation = match policy.isolation.as_str() {
        "full" => Isolation::Full,
        "partial" => Isolation::Partial,
        "none" => Isolation::Unconfined,
        _ => Isolation::Unknown,
    };
    Plan {
        policy,
        mode,
        isolation,
    }
}

#[derive(Debug, PartialEq)]
pub enum SetupStep {
    Namespaces(Network),
    ForkAndTie,
    Root,
    FullRules,
    PartialRules,
    Scopes(BitFlags<Scope>),
    Seccomp,
    Unconfined,
}

impl Plan {
    pub fn setup_steps(
        &self,
        user: Option<RawFd>,
        net: Option<RawFd>,
    ) -> Result<Vec<SetupStep>, String> {
        use SetupStep::*;
        // Validate the pair even when the launcher will not enter the namespaces.
        let network = network(&self.policy.network, user, net)?;
        match self.isolation {
            Isolation::Full => {
                let scopes = network.full_scopes();
                let mut steps = vec![Namespaces(network), ForkAndTie, Root, FullRules];
                if let Some(scopes) = scopes {
                    steps.push(Scopes(scopes));
                }
                steps.push(Seccomp);
                Ok(steps)
            }
            Isolation::Partial => Ok(vec![PartialRules, Scopes(partial_scopes()), Seccomp]),
            Isolation::Unconfined => Ok(vec![Unconfined]),
            Isolation::Unknown => Err(format!(
                "unknown sandbox isolation: {}",
                self.policy.isolation
            )),
        }
    }
}

pub const HOLDER_FLAGS: CloneFlags = CloneFlags::CLONE_NEWUSER.union(CloneFlags::CLONE_NEWNET);

#[derive(Debug, PartialEq)]
pub enum Network {
    Host,
    Private,
    /// Only `full` takes ownership of these descriptors, one per `setns` call.
    Session([(RawFd, CloneFlags); 2]),
}

fn network(name: &str, user: Option<RawFd>, net: Option<RawFd>) -> Result<Network, String> {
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
    fn full_scopes(&self) -> Option<BitFlags<Scope>> {
        match self {
            Self::Host => Some(Scope::AbstractUnixSocket.into()),
            Self::Private | Self::Session(_) => None,
        }
    }
}

// Partial shares both the host's network and its PID namespace.
fn partial_scopes() -> BitFlags<Scope> {
    Scope::AbstractUnixSocket | Scope::Signal
}

// Mapping the caller to root would change how tools such as tar restore ownership.
pub fn id_map(id: u32) -> String {
    format!("{id} {id} 1\n")
}

pub const RW_FLOOR: MsFlags = MsFlags::MS_NOSUID.union(MsFlags::MS_NODEV);
pub const RO_FLOOR: MsFlags = RW_FLOOR.union(MsFlags::MS_RDONLY);

/// Clearing a locked flag in a user namespace fails with EPERM. The floor
/// applies even when statvfs could not report the bind's inherited flags.
pub fn remount_flags(floor: MsFlags, observed: Option<FsFlags>) -> MsFlags {
    let mut flags = MsFlags::MS_BIND | MsFlags::MS_REMOUNT | floor;
    let Some(source) = observed else {
        return flags;
    };
    // Linux ABI bit: nix does not define ST_RELATIME on musl.
    const RELATIME: FsFlags = FsFlags::from_bits_retain(0x1000);
    for (inherited, carry) in [
        (FsFlags::ST_NOSUID, MsFlags::MS_NOSUID),
        (FsFlags::ST_NODEV, MsFlags::MS_NODEV),
        (FsFlags::ST_NOEXEC, MsFlags::MS_NOEXEC),
        (FsFlags::ST_NOATIME, MsFlags::MS_NOATIME),
        (FsFlags::ST_NODIRATIME, MsFlags::MS_NODIRATIME),
        (RELATIME, MsFlags::MS_RELATIME),
    ] {
        if source.contains(inherited) {
            flags |= carry;
        }
    }
    flags
}

const SYSTEM_BINDS: [&str; 7] = [
    "/usr",
    "/bin",
    "/sbin",
    "/lib",
    "/lib64",
    "/etc/alternatives",
    "/etc/fonts",
];

#[derive(Debug, PartialEq)]
pub struct MountSpec<'a> {
    pub source: &'a Path,
    pub target: PathBuf,
    pub fs_type: &'static str,
    pub flags: MsFlags,
    pub options: &'static str,
}

#[derive(Debug, PartialEq)]
pub enum TreeFailure {
    Required,
    SkipMissing,
    /// Skip a failed bind. If a bound tree cannot be secured, detach it or fail.
    SkipOrDetach,
}

/// Steps fail the launch unless the step specifies what to skip.
#[derive(Debug, PartialEq)]
pub enum RootStep<'a> {
    SnapshotGrants,
    Mount(MountSpec<'a>),
    CreateRoot,
    Dir(PathBuf),
    Home(PathBuf),
    /// Recursive bind, top remount source, floor for the whole tree, failure policy.
    Tree(MountSpec<'a>, Option<&'static str>, MsFlags, TreeFailure),
    DeviceIfPresent(MountSpec<'a>),
    CheckedDevice(MountSpec<'a>),
    Symlink(&'static str, PathBuf),
    Grants(paths::GrantPass),
    Protect(&'a [PathBuf], PathBuf),
    Mask(&'a [PathBuf], PathBuf),
    SealMasks,
    Pivot(PathBuf),
}

const OLD_ROOT: &str = "/.old_root";

pub fn root_steps<'a>(policy: &'a Policy, stage: &Path, root: &'a Path) -> Vec<RootStep<'a>> {
    use RootStep::*;
    use TreeFailure::*;
    let tmpfs = |source, target, options| {
        Mount(MountSpec {
            source,
            target,
            fs_type: "tmpfs",
            flags: RW_FLOOR,
            options,
        })
    };
    // Real paths keep absolute references valid without a second alias to mask.
    let bind = |source: &'a Path, flags| MountSpec {
        source,
        target: paths::under_root(root, source),
        fs_type: "",
        flags,
        options: "",
    };
    let recursive = MsFlags::MS_BIND | MsFlags::MS_REC;
    let mut steps = Vec::new();
    if !policy.extra_ro_paths.is_empty() || !policy.extra_rw_paths.is_empty() {
        steps.push(SnapshotGrants);
    }
    // A recursive bind of /tmp must skip the whole stage. Otherwise the
    // workspace floor could make copies of the root's read-only binds writable.
    steps.push(tmpfs(Path::new("tmpfs"), stage.into(), ""));
    steps.push(Mount(MountSpec {
        source: Path::new(""),
        target: stage.into(),
        fs_type: "",
        flags: MsFlags::MS_UNBINDABLE,
        options: "",
    }));
    steps.push(CreateRoot);
    steps.push(tmpfs(root, root.into(), "size=64m"));
    for dir in ["proc", "tmp", "dev", "etc", "home", "root"] {
        steps.push(Dir(root.join(dir)));
    }
    for path in SYSTEM_BINDS {
        steps.push(Tree(
            bind(Path::new(path), recursive),
            Some(""),
            RO_FLOOR,
            SkipMissing,
        ));
    }
    // Build caches outgrow the root. Helpers under HOME need exec. Bind tools
    // after the tmpfs so it cannot cover a tool installed under /tmp.
    steps.push(tmpfs(Path::new(""), root.join("tmp"), "size=1g"));
    steps.push(Home(root.join("tmp/agent6-home")));
    for path in &policy.tool_paths {
        steps.push(Tree(
            bind(path, recursive),
            Some(""),
            RO_FLOOR,
            SkipOrDetach,
        ));
    }
    steps.push(Dir(root.join("proc")));
    // Plain binds keep the nodes usable. No /dev/tty: it would give the child
    // a channel to the host terminal. Only the private devpts supplies ptys.
    for path in DEVICE_READS {
        steps.push(DeviceIfPresent(bind(Path::new(path), MsFlags::MS_BIND)));
    }
    for path in &policy.extra_device_paths {
        steps.push(CheckedDevice(bind(path, MsFlags::MS_BIND)));
    }
    steps.push(Dir(root.join("dev/shm")));
    steps.push(tmpfs(Path::new("tmpfs"), root.join("dev/shm"), "mode=1777"));
    steps.push(Dir(root.join("dev/pts")));
    steps.push(Mount(MountSpec {
        source: Path::new("devpts"),
        target: root.join("dev/pts"),
        fs_type: "devpts",
        flags: MsFlags::MS_NOSUID | MsFlags::MS_NOEXEC,
        options: "newinstance,ptmxmode=0666,mode=0620",
    }));
    steps.push(Symlink("pts/ptmx", root.join("dev/ptmx")));

    // A containing grant must not cover the workspace, nor the workspace a
    // grant inside it. Protection and masks must cover both.
    steps.push(Grants(paths::GrantPass::Outside));
    let workspace = bind(&policy.cwd, recursive);
    let cwd = workspace.target.clone();
    steps.push(Tree(workspace, None, RW_FLOOR, Required));
    steps.push(Grants(paths::GrantPass::Inside));
    steps.push(Protect(&policy.extra_protect_paths, cwd));
    // Keep directory masks writable until every grant beneath them is back.
    steps.push(Mask(&policy.hide_paths, root.join(".agent6-hidden-file")));
    steps.push(Grants(paths::GrantPass::ThroughMasks));
    steps.push(SealMasks);
    steps.push(Pivot(root.join(OLD_ROOT.trim_start_matches('/'))));
    steps
}

pub fn cleanup_path(stage: &Path, pivoted: bool) -> PathBuf {
    if pivoted {
        Path::new(OLD_ROOT).join(stage.strip_prefix("/").unwrap_or(stage))
    } else {
        stage.to_path_buf()
    }
}

#[derive(Debug, PartialEq)]
pub enum AfterPivot<'a> {
    Chdir(&'a Path),
    ProcOrEmpty(MountSpec<'a>),
    DetachOldRoot(&'static Path),
}

pub fn after_pivot(cwd: &Path) -> [AfterPivot<'_>; 4] {
    use AfterPivot::*;
    // A user namespace can mount proc only while a fully visible instance
    // (the host's /.old_root/proc) is still attached.
    [
        Chdir(Path::new("/")),
        ProcOrEmpty(MountSpec {
            source: Path::new("proc"),
            target: "/proc".into(),
            fs_type: "proc",
            flags: RW_FLOOR | MsFlags::MS_NOEXEC,
            options: "",
        }),
        DetachOldRoot(Path::new(OLD_ROOT)),
        Chdir(cwd),
    ]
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
            rules.push(HostWrite(
                paths::grant_source(policy, path),
                self.all,
                protect_set,
            ));
        }
        for path in SYSTEM_RO {
            rules.push(OptionalWithPath(Path::new(path), self.read, "ro"));
        }
        for path in &policy.extra_ro_paths {
            rules.push(OptionalWithPath(
                paths::grant_source(policy, path),
                self.read,
                "ro",
            ));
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
mod tests;

#[cfg(test)]
mod exhaustive_tests;

#[cfg(test)]
mod invariants {
    use super::*;
    use serde::Deserialize;
    use serde_json::{json, Value};
    use SetupStep::*;

    pub(super) fn parsed(mut policy: Value) -> Plan {
        policy["cwd"] = json!("/ws");
        policy["argv"] = json!(["true"]);
        policy["memory_limit_mib"] = json!(0);
        decide(Policy::deserialize(&policy).unwrap_or_else(|e| panic!("{policy}: {e}")))
    }

    // Pin guards that only exist in the kernel adapters without invoking them.
    fn adapter_code(source: &str) -> String {
        source
            .lines()
            .flat_map(|line| line.split("//").next().unwrap().split_whitespace())
            .collect::<Vec<_>>()
            .join(" ")
    }

    const PAIRS: [(Option<RawFd>, Option<RawFd>); 4] = [
        (None, None),
        (None, Some(5)),
        (Some(7), None),
        (Some(7), Some(5)),
    ];

    /// docs/security.md, Network: "It still gets its own mount, PID, IPC, and UTS namespaces".
    /// Owned-process cleanup: "`partial` requests abstract Unix sockets and signals together."
    /// "`full` requests abstract Unix sockets alone on the host network and no scopes on other networks."
    #[test]
    fn namespace_joins_and_filter_scopes_by_level_network_and_descriptors() {
        let user = CloneFlags::CLONE_NEWUSER;
        let net = CloneFlags::CLONE_NEWNET;
        let private = CloneFlags::CLONE_NEWNS
            | CloneFlags::CLONE_NEWPID
            | CloneFlags::CLONE_NEWIPC
            | CloneFlags::CLONE_NEWUTS;
        assert_eq!(HOLDER_FLAGS, user | net);
        let host = [
            Namespaces(Network::Host),
            ForkAndTie,
            Root,
            FullRules,
            Scopes(Scope::AbstractUnixSocket.into()),
            Seccomp,
        ];
        let session = [
            Namespaces(Network::Session([(7, user), (5, net)])),
            ForkAndTie,
            Root,
            FullRules,
            Seccomp,
        ];
        let alone = [
            Namespaces(Network::Private),
            ForkAndTie,
            Root,
            FullRules,
            Seccomp,
        ];
        let partial = [
            PartialRules,
            Scopes(Scope::AbstractUnixSocket | Scope::Signal),
            Seccomp,
        ];

        for (network, full, fresh) in [
            ("host", &host[..], private | user),
            ("session", &session, private),
            ("none", &alone, private | user | net),
        ] {
            for (level, expected) in [
                ("full", full),
                ("partial", &partial),
                ("none", &[Unconfined]),
            ] {
                let plan = parsed(json!({"isolation": level, "network": network}));
                for (user_fd, net_fd) in PAIRS {
                    let input = format!("{level}/{network} user={user_fd:?} net={net_fd:?}");
                    let result = plan.setup_steps(user_fd, net_fd);
                    if network == "session" && (user_fd.is_none() || net_fd.is_none()) {
                        assert_eq!(
                            result,
                            Err("network = session needs --userns-fd and --netns-fd".into()),
                            "{input}"
                        );
                        continue;
                    }
                    assert_eq!(result.as_deref(), Ok(expected), "{input}");
                    if let Ok([Namespaces(ns), ..]) = result.as_deref() {
                        assert_eq!(ns.unshare_flags(), fresh, "{input}");
                    }
                }
            }
        }
    }

    /// docs/security.md, Effective controls, Modes: "No confinement: no namespaces, Landlock or seccomp."
    #[test]
    fn only_literal_none_opts_out_and_unknown_networks_never_run() {
        let default = parsed(json!({}));
        assert_eq!(default.policy.isolation, "full");
        assert_eq!(
            default.setup_steps(None, None),
            Ok(vec![
                Namespaces(Network::Private),
                ForkAndTie,
                Root,
                FullRules,
                Seccomp,
            ])
        );
        for level in ["", "None", "none ", "auto", "container", "other"] {
            let plan = parsed(json!({"isolation": level}));
            assert_eq!(
                plan.setup_steps(None, None),
                Err(format!("unknown sandbox isolation: {level}")),
                "isolation={level:?}"
            );
        }
        for level in ["full", "partial", "none"] {
            let plan = parsed(json!({"isolation": level, "network": "invalid"}));
            for (user, net) in PAIRS {
                assert_eq!(
                    plan.setup_steps(user, net),
                    Err("unknown network: invalid".into()),
                    "{level}/invalid user={user:?} net={net:?}"
                );
            }
        }
    }

    /// docs/security.md, Network: "Its members reach each other and nothing off the box."
    /// Devices and processes: "the private mount namespace".
    #[test]
    fn only_fresh_networks_raise_loopback_and_every_mount_tree_is_private() {
        let code = adapter_code(include_str!("namespaces.rs"));
        let (holder, setup) = code.split_once("pub fn setup_namespaces").unwrap();
        assert!(holder.contains("if let Err(e) = unshare(plan::HOLDER_FLAGS) {"));
        assert!(holder.contains("if let Err(e) = bring_loopback_up() {"));
        assert!(setup.contains(
            "if matches!(network, Network::Private) { bring_loopback_up()?; } make_mounts_private() }"
        ));
        assert_eq!(setup.matches("bring_loopback_up()").count(), 1);
        assert!(setup.contains(
            r#"mount( Some(""), "/", Some(""), MsFlags::MS_REC | MsFlags::MS_PRIVATE, Some(""), )"#
        ));
    }

    /// docs/security.md, Effective controls: "under `partial` Landlock is the only filesystem boundary."
    #[test]
    fn partial_rejects_not_enforced_but_accepts_partial_enforcement() {
        let session = adapter_code(include_str!("mod.rs"));
        assert!(session.contains("Rules::Full(rules) => landlock::restrict(rules, false),"));
        assert!(session.contains("Rules::Partial(rules) => landlock::restrict(rules, true),"));
        let enforcement = adapter_code(include_str!("landlock.rs"));
        assert_eq!(enforcement.matches("status.ruleset").count(), 1);
        assert!(enforcement.contains(
            "if required && status.ruleset == landlock::RulesetStatus::NotEnforced { return Err("
        ));
    }

    /// docs/security.md, Effective controls, Modes: "one uid, the operator's own".
    #[test]
    fn each_id_maps_to_itself_in_one_entry_even_for_root() {
        let cases = [
            (0, "0 0 1\n"),
            (1000, "1000 1000 1\n"),
            (1001, "1001 1001 1\n"),
            (65534, "65534 65534 1\n"),
        ];
        for (uid, user) in cases {
            for (gid, group) in cases {
                let maps = [id_map(uid), id_map(gid)];
                assert_eq!(maps, [user, group], "uid={uid} gid={gid}");
            }
        }
    }

    /// docs/security.md, Network: "a joiner enters that user namespace too."
    #[test]
    fn only_the_holder_and_fresh_user_namespaces_write_id_maps() {
        let code = adapter_code(include_str!("namespaces.rs"));
        let (holder, setup) = code.split_once("pub fn setup_namespaces").unwrap();
        assert!(holder.contains("let (uid, gid) = (getuid().as_raw(), getgid().as_raw());"));
        assert!(setup.contains("let uid = getuid().as_raw(); let gid = getgid().as_raw();"));
        let (_, fresh) = setup
            .split_once("if !matches!(network, Network::Session(_)) {")
            .expect("session join must skip id maps");
        let (writes, _) = fresh.split_once(" } ").expect("end of id map guard");
        for id in ["uid", "gid"] {
            let path = format!("/proc/self/{id}_map");
            let write = format!(r#"fs::write("{path}", plan::id_map({id}))"#);
            assert!(holder.contains(&write), "holder: {write}");
            assert!(writes.contains(&write), "fresh user namespace: {write}");
            assert_eq!(
                setup.matches(&path).count(),
                1,
                "{path} outside fresh setup"
            );
        }
    }

    /// docs/security.md, Devices and processes, Seccomp: "The filter returns `EPERM` for 36 syscalls".
    #[test]
    fn the_unconditional_denials_include_pidfd_getfd_but_not_pidfd_open() {
        let mut expected = [
            libc::SYS_add_key,
            libc::SYS_adjtimex,
            libc::SYS_bpf,
            libc::SYS_clock_adjtime,
            libc::SYS_clock_settime,
            libc::SYS_delete_module,
            libc::SYS_finit_module,
            libc::SYS_fsconfig,
            libc::SYS_fsmount,
            libc::SYS_fsopen,
            libc::SYS_fspick,
            libc::SYS_init_module,
            libc::SYS_io_uring_setup,
            libc::SYS_kcmp,
            // Linux kexec_file_load: asm-generic/unistd.h and asm/unistd_64.h.
            #[cfg(target_arch = "aarch64")]
            294,
            #[cfg(target_arch = "x86_64")]
            320,
            #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
            libc::SYS_kexec_file_load,
            libc::SYS_kexec_load,
            libc::SYS_keyctl,
            libc::SYS_mount,
            libc::SYS_mount_setattr,
            libc::SYS_move_mount,
            libc::SYS_open_tree,
            libc::SYS_perf_event_open,
            libc::SYS_pidfd_getfd,
            libc::SYS_pivot_root,
            libc::SYS_process_vm_readv,
            libc::SYS_process_vm_writev,
            libc::SYS_ptrace,
            libc::SYS_reboot,
            libc::SYS_request_key,
            libc::SYS_setns,
            libc::SYS_settimeofday,
            libc::SYS_swapoff,
            libc::SYS_swapon,
            libc::SYS_umount2,
            libc::SYS_unshare,
            libc::SYS_userfaultfd,
        ];
        let mut actual = DENIED_SYSCALLS.to_vec();
        actual.sort_unstable();
        expected.sort_unstable();
        assert!(!actual.contains(&libc::SYS_pidfd_open));
        assert_eq!(
            actual,
            expected,
            "{} syscall numbers",
            std::env::consts::ARCH
        );
    }

    /// docs/security.md, Devices and processes, Seccomp: "Other calls pass the filter
    /// except for two argument checks that also return `EPERM`".
    #[test]
    fn seccomp_allows_by_default_and_returns_eperm_on_a_match() {
        let code = adapter_code(include_str!("seccomp.rs"));
        assert!(code.contains("plan::DENIED_SYSCALLS.iter().map(|s| (*s, vec![])).collect()"));
        assert!(code.contains(
            "SeccompFilter::new( rules, SeccompAction::Allow, \
             SeccompAction::Errno(libc::EPERM as u32), arch, )"
        ));
    }

    /// docs/security.md, Devices and processes, Seccomp: "`openat2` puts the mode behind a pointer
    /// the filter cannot inspect."
    #[test]
    fn only_scalar_mode_arguments_are_checked_at_their_linux_positions() {
        let mut expected = [
            #[cfg(not(target_arch = "aarch64"))]
            (libc::SYS_chmod, 1, None),
            #[cfg(not(target_arch = "aarch64"))]
            (libc::SYS_creat, 1, None),
            (libc::SYS_fchmod, 1, None),
            (libc::SYS_fchmodat, 2, None),
            (452, 2, None), // fchmodat2 on both supported architectures
            #[cfg(not(target_arch = "aarch64"))]
            (libc::SYS_mknod, 1, None),
            (libc::SYS_mknodat, 2, None),
            #[cfg(not(target_arch = "aarch64"))]
            (libc::SYS_open, 2, Some((1, libc::O_CREAT))),
            #[cfg(not(target_arch = "aarch64"))]
            (libc::SYS_open, 2, Some((1, libc::O_TMPFILE))),
            (libc::SYS_openat, 3, Some((2, libc::O_CREAT))),
            (libc::SYS_openat, 3, Some((2, libc::O_TMPFILE))),
        ];
        let mut actual = setid_writes();
        actual.sort_unstable();
        expected.sort_unstable();
        assert!(!actual.iter().any(|row| row.0 == libc::SYS_openat2));
        assert_eq!(
            actual,
            expected,
            "{} mode arguments",
            std::env::consts::ARCH
        );
    }

    /// docs/security.md, Devices and processes, Seccomp: "Modes with `S_ISUID` or `S_ISGID` fail"
    /// and "Ordinary chmod passes."
    #[test]
    fn either_setid_bit_matches_alone_or_with_the_other_bit() {
        for (mode, denied) in [
            (0, false),
            (0o644, false),
            (0o755, false),
            (0o1777, false),
            (0o2000, true),
            (0o2755, true),
            (0o4000, true),
            (0o4755, true),
            (0o6755, true),
        ] {
            let matched = SETID_BITS.into_iter().any(|bit| mode & bit == bit);
            assert_eq!(matched, denied, "mode={mode:#o}");
        }
    }

    /// docs/security.md, Devices and processes, Seccomp: "`open` or `openat` with `O_CREAT` or `O_TMPFILE`".
    #[test]
    fn open_checks_mode_only_when_flags_request_creation() {
        let writes = setid_writes();
        for syscall in [
            #[cfg(not(target_arch = "aarch64"))]
            libc::SYS_open,
            libc::SYS_openat,
        ] {
            for (flags, creates) in [
                (libc::O_RDONLY, false),
                (libc::O_WRONLY | libc::O_TRUNC, false),
                (libc::O_DIRECTORY, false),
                (libc::O_CREAT, true),
                (libc::O_CREAT | libc::O_WRONLY | libc::O_EXCL, true),
                (libc::O_TMPFILE | libc::O_RDWR, true),
            ] {
                let matched = writes.iter().any(|&(nr, _, gate)| {
                    nr == syscall && gate.is_some_and(|(_, mask)| flags & mask == mask)
                });
                assert_eq!(matched, creates, "syscall={syscall} flags={flags:#o}");
            }
        }
    }

    /// docs/security.md, Devices and processes, Seccomp: "`mknod` and `mknodat` cannot create
    /// character or block devices."
    #[test]
    fn device_checks_leave_fifos_and_ordinary_nodes_alone() {
        let mut expected = [
            #[cfg(not(target_arch = "aarch64"))]
            (libc::SYS_mknod, 1),
            (libc::SYS_mknodat, 2),
        ];
        let mut actual = MKNOD_SYSCALLS;
        actual.sort_unstable();
        expected.sort_unstable();
        assert_eq!(
            actual,
            expected,
            "{} node arguments",
            std::env::consts::ARCH
        );
        assert_eq!(FILE_TYPE_MASK, u64::from(libc::S_IFMT));
        for (kind, denied) in [
            (libc::S_IFBLK, true),
            (libc::S_IFCHR, true),
            (libc::S_IFIFO, false),
            (libc::S_IFREG, false),
            (libc::S_IFSOCK, false),
        ] {
            let mode = u64::from(kind | 0o640);
            let matched = DEVICE_TYPES.contains(&(mode & FILE_TYPE_MASK));
            assert_eq!(matched, denied, "mode={mode:#o}");
        }
    }

    /// docs/security.md, Devices and processes, Seccomp: "two argument checks that also return `EPERM`".
    #[test]
    fn the_filter_masks_modes_and_keeps_creation_flags_in_the_same_rule() {
        let code = adapter_code(include_str!("seccomp.rs"));
        assert!(code.contains("for (syscall, mode_arg, flags) in plan::setid_writes() {"));
        assert!(code.contains("for bit in plan::SETID_BITS { let mut conds = vec!["));
        assert!(code.contains("if let Some((flags_arg, wanted)) = flags { conds.push("));
        assert!(code.contains(
            "rules.entry(syscall).or_default().push( seccompiler::SeccompRule::new(conds)"
        ));
        assert!(code.contains("for (syscall, mode_arg) in plan::MKNOD_SYSCALLS {"));
        assert!(code.contains("for kind in plan::DEVICE_TYPES { per_type.push("));
        assert!(code.contains("rules.entry(syscall).or_default().append(&mut per_type)"));
        for (arg, mask, value) in [
            ("mode_arg", "bit", "bit"),
            ("flags_arg", "wanted as u64", "wanted as u64"),
            ("mode_arg", "plan::FILE_TYPE_MASK", "kind"),
        ] {
            let condition = format!(
                "SeccompCondition::new( {arg}, seccompiler::SeccompCmpArgLen::Dword, \
                 seccompiler::SeccompCmpOp::MaskedEq({mask}), {value}, )"
            );
            assert!(code.contains(&condition), "missing {condition}");
        }
    }

    /// docs/security.md, Secrets and `connect`: "a jailed command's environment is built from its policy".
    #[test]
    fn child_environment_preserves_every_pair_and_defaults_only_missing_keys() {
        use std::ffi::OsStr;

        let path = ("PATH", "/usr/bin:/bin");
        let home = ("HOME", "/home");
        let custom_path = ("PATH", "/tools");
        let custom_home = ("HOME", "/work");
        let empty_path = ("PATH", "");
        let empty_home = ("HOME", "");
        let other = ("PYTHONPATH", "/lib");
        for (input, appended) in [
            (vec![], vec![path, home]),
            (vec![other, ("home", "ignored")], vec![path, home]),
            (vec![custom_path], vec![home]),
            (vec![custom_home], vec![path]),
            (vec![custom_home, other, custom_path], vec![]),
            (vec![empty_path], vec![home]),
            (vec![empty_home], vec![path]),
            (vec![empty_path, empty_home], vec![]),
            (vec![empty_home, other, custom_home], vec![path]),
            (vec![custom_path, other, empty_path], vec![home]),
        ] {
            let plan = parsed(json!({"env": input}));
            let child = plan.policy.child_spec();
            let expected: Vec<_> = input
                .iter()
                .chain(&appended)
                .map(|(key, value)| (OsStr::new(key), OsStr::new(value)))
                .collect();
            assert_eq!(
                child.environment().collect::<Vec<_>>(),
                expected,
                "env={input:?}"
            );
        }
    }

    const RW: MsFlags = MsFlags::MS_NOSUID.union(MsFlags::MS_NODEV);
    const RO: MsFlags = RW.union(MsFlags::MS_RDONLY);

    fn grant_binds(
        policy: &Policy,
        pass: paths::GrantPass,
        exists: impl FnMut(&Path) -> bool,
    ) -> Vec<(&Path, PathBuf, MsFlags)> {
        pass.grants(policy, exists)
            .map(|result| {
                let grant = result.unwrap_or_else(|e| panic!("{policy:?}: {e}"));
                let target = grant
                    .target(Path::new("/stage/root"))
                    .unwrap_or_else(|e| panic!("{policy:?}: {e}"));
                (grant.source, target, grant.floor())
            })
            .collect()
    }

    fn check_adapter(source: &str, guards: &[&str]) {
        let code = adapter_code(source);
        for guard in guards {
            assert!(code.contains(guard), "missing adapter guard: {guard}");
        }
    }

    mod floors {
        use super::*;

        /// docs/security.md, Devices and processes, Mount flags: "ordinary binds and their submounts".
        #[test]
        fn each_remount_keeps_its_floor_and_only_its_own_locked_flags() {
            let mut facts = vec![(FsFlags::empty(), MsFlags::empty())];
            for (observed, expected) in [
                (FsFlags::ST_NOSUID, MsFlags::MS_NOSUID),
                (FsFlags::ST_NODEV, MsFlags::MS_NODEV),
                (FsFlags::ST_NOEXEC, MsFlags::MS_NOEXEC),
                (FsFlags::ST_NOATIME, MsFlags::MS_NOATIME),
                (FsFlags::ST_NODIRATIME, MsFlags::MS_NODIRATIME),
                (FsFlags::from_bits_retain(0x1000), MsFlags::MS_RELATIME),
                (
                    FsFlags::ST_RDONLY | FsFlags::ST_SYNCHRONOUS,
                    MsFlags::empty(),
                ),
            ] {
                for i in 0..facts.len() {
                    let (source, flags) = facts[i];
                    facts.push((source | observed, flags | expected));
                }
            }
            // A bare remount exposes missing carries that the ordinary floor would supply.
            for floor in [MsFlags::empty(), RW, RO, RO | MsFlags::MS_NOEXEC] {
                let base = MsFlags::MS_BIND | MsFlags::MS_REMOUNT | floor;
                assert_eq!(
                    remount_flags(floor, None),
                    base,
                    "floor={floor:?} statvfs failed"
                );
                for &(observed, carry) in &facts {
                    assert_eq!(
                        remount_flags(floor, Some(observed)),
                        base | carry,
                        "floor={floor:?} observed={observed:?}"
                    );
                }
            }
        }

        /// docs/security.md, Devices and processes, Mount flags: "`nosuid` and `nodev` to the private root".
        /// "Private devpts uses `nosuid` and `noexec`; `/proc` also has `noexec`."
        #[test]
        fn only_the_workspace_tree_is_writable_and_remounts_from_null() {
            let policy = &parsed(json!({"tool_paths": ["/tmp/bin", "/opt/tool"]})).policy;
            let stage = Path::new("/stage");
            let root = Path::new("/stage/root");
            let mut trees = Vec::new();
            let mut mounts = Vec::new();
            for step in root_steps(policy, stage, root) {
                match step {
                    RootStep::Tree(bind, source, floor, _) => {
                        assert_eq!(
                            bind.flags,
                            MsFlags::MS_BIND | MsFlags::MS_REC,
                            "{policy:?} {bind:?}"
                        );
                        trees.push((bind.source, source, floor));
                    }
                    RootStep::Mount(m) => mounts.push((m.target, m.fs_type, m.flags)),
                    _ => {}
                }
            }
            let read = |name| (Path::new(name), Some(""), RO);
            assert_eq!(
                trees,
                [
                    read("/usr"),
                    read("/bin"),
                    read("/sbin"),
                    read("/lib"),
                    read("/lib64"),
                    read("/etc/alternatives"),
                    read("/etc/fonts"),
                    read("/tmp/bin"),
                    read("/opt/tool"),
                    (Path::new("/ws"), None, RW)
                ],
                "{policy:?}"
            );
            assert_eq!(
                mounts,
                [
                    (stage.into(), "tmpfs", RW),
                    (stage.into(), "", MsFlags::MS_UNBINDABLE),
                    (root.into(), "tmpfs", RW),
                    (root.join("tmp"), "tmpfs", RW),
                    (root.join("dev/shm"), "tmpfs", RW),
                    (
                        root.join("dev/pts"),
                        "devpts",
                        MsFlags::MS_NOSUID | MsFlags::MS_NOEXEC
                    ),
                ],
                "{policy:?}"
            );
            let pivot = after_pivot(&policy.cwd);
            assert!(
                matches!(&pivot[1], AfterPivot::ProcOrEmpty(m) if m.flags == RW | MsFlags::MS_NOEXEC),
                "{policy:?} {pivot:?}"
            );
        }

        /// docs/security.md, Devices and processes, Mount flags: "indexes grant sources once"
        /// and "at every destination, including grants reopened through a mask".
        #[test]
        fn aliases_reuse_one_snapshot_but_not_each_others_floor() {
            let root = Path::new("/stage/root");
            let r = || (Path::new("/real"), root.join("masked/r"), RO);
            let w = || (Path::new("/real"), root.join("masked/w"), RW);
            for (reads, writes, snapshot, expected) in [
                (vec![], vec![], vec![], vec![]),
                (vec!["/masked/r"], vec![], vec![0], vec![r(), r()]),
                (vec![], vec!["/masked/w"], vec![0], vec![w(), w()]),
                (
                    vec!["/masked/r"],
                    vec!["/masked/w"],
                    vec![0],
                    vec![r(), w(), w(), r()],
                ),
            ] {
                let policy = &parsed(json!({
                    "extra_ro_paths": reads, "extra_rw_paths": writes, "hide_paths": ["/masked"],
                    "grant_sources": [["/masked/r", "/real"], ["/masked/w", "/real"]]
                }))
                .policy;
                let mut snapshots = Vec::new();
                let mut binds = Vec::new();
                let steps = root_steps(policy, Path::new("/stage"), root);
                for (i, step) in steps.into_iter().enumerate() {
                    match step {
                        RootStep::SnapshotGrants => snapshots.push(i),
                        RootStep::Grants(pass) => binds.extend(grant_binds(policy, pass, |_| true)),
                        _ => {}
                    }
                }
                assert_eq!(snapshots, snapshot, "{policy:?}");
                assert_eq!(binds, expected, "{policy:?} sources present");
            }
        }

        /// docs/security.md, Devices and processes, Mount flags: "reapplies each grant's flags to its nested mounts".
        #[test]
        fn nested_mounts_take_the_top_floor_and_probe_their_own_destination() {
            check_adapter(
                include_str!("filesystem.rs"),
                &[
                    "remount_bind(remount_source, dst, floor) .map_err(io_err) \
                 .and_then(|()| floor_submounts(dst, floor))",
                    "floor_submounts(target, floor)?;",
                    "SnapshotGrants => sources = read_mounts()?",
                    "bind_grant(grant.map_err(io::Error::other)?, new_root, &sources)?;",
                ],
            );
            check_adapter(
                include_str!("filesystem/grants.rs"),
                &[
                    "let source = grant .source .canonicalize()",
                    "let bind = paths::recursive_bind(&source, dst);",
                    "let floor = grant.floor(); remount_bind(Some(\"\"), &bind.target, floor)",
                    "remount_submounts(&target, floor, submounts(sources, &source, &target))",
                ],
            );
            check_adapter(
                include_str!("filesystem/mounts.rs"),
                &[
                    "remount_submounts(dst, flags, submounts(&read_mounts()?, &dir, &dir))",
                    "for mp in paths { remount_bind(Some(\"\"), &mp, flags)",
                    "let observed = statvfs(dst).ok().map(|stat| stat.flags());",
                    "mount( source, dst, Some(\"\"), plan::remount_flags(floor, observed),",
                ],
            );
        }
    }

    fn rule_access<'a>(rule: &FsRule<'a>) -> (&'a Path, BitFlags<AccessFs>) {
        use FsRule::*;
        match *rule {
            Required(p, access, _)
            | Optional(p, access, _)
            | OptionalWithPath(p, access, _)
            | Walk(p, access, _)
            | HostDevice(p, access)
            | HostWrite(p, access, _) => (p, access),
        }
    }

    mod devices {
        use super::*;
        use AccessFs::{Execute, ReadDir, ReadFile, WriteFile};

        const NODES: [&str; 5] = [
            "/dev/null",
            "/dev/zero",
            "/dev/urandom",
            "/dev/random",
            "/dev/full",
        ];
        const SINKS: [&str; 3] = ["/dev/null", "/dev/zero", "/dev/full"];

        /// docs/security.md, Devices and processes: "Both levels grant reads of `/dev/null`,
        /// `/dev/zero`, `/dev/urandom`, `/dev/random` and `/dev/full`".
        /// Mount flags: "Bound device nodes, including explicit grants, keep their source flags".
        #[test]
        fn only_explicit_nodes_need_validation_before_the_plain_bind() {
            use RootStep::*;
            let root = Path::new("/stage/root");
            let bind = |path| MountSpec {
                source: Path::new(path),
                target: PathBuf::from(format!("/stage/root{path}")),
                fs_type: "",
                flags: MsFlags::MS_BIND,
                options: "",
            };
            for extra in [
                vec![],
                vec!["/dev/fuse", "/dev/dri/renderD128", "/dev/fuse"],
            ] {
                let policy = &parsed(json!({"extra_device_paths": extra})).policy;
                let steps = root_steps(policy, Path::new("/stage"), root);
                let devices: Vec<_> = steps
                    .into_iter()
                    .filter(|s| matches!(s, DeviceIfPresent(_) | CheckedDevice(_)))
                    .collect();
                let mut expected = Vec::from(NODES.map(|p| DeviceIfPresent(bind(p))));
                expected.extend(extra.into_iter().map(|p| CheckedDevice(bind(p))));
                assert_eq!(devices, expected, "{policy:?}");
            }
        }

        /// docs/security.md, Devices and processes: "Landlock allows writes to `null`, `zero` and `full`".
        /// "`partial` grants no `/proc`, `/dev/shm` or `/dev/pts` by default."
        #[test]
        fn only_the_private_root_grants_the_device_tree_shm_pts_and_proc() {
            use FsRule::*;
            let sets = landlock_sets();
            let read = ReadFile | ReadDir | Execute;
            let protected = HashSet::new();
            for extra in [vec![], vec!["/dev/fuse", "/dev/dri/renderD128"]] {
                for level in ["full", "partial"] {
                    let policy =
                        &parsed(json!({"isolation": level, "extra_device_paths": extra})).policy;
                    let (rules, expected) = if level == "full" {
                        let mut rules = vec![
                            fixed("/dev/shm", sets.all),
                            fixed("/proc", ReadFile | ReadDir),
                            fixed("/dev", read),
                            fixed("/dev/pts", ReadFile | WriteFile),
                        ];
                        rules.extend(SINKS.map(|p| fixed(p, WriteFile)));
                        rules.extend(
                            extra
                                .iter()
                                .map(|p| OptionalWithPath(Path::new(p), read | WriteFile, "dev")),
                        );
                        (sets.full_rules(policy), rules)
                    } else {
                        let mut rules: Vec<_> = extra
                            .iter()
                            .map(|p| HostDevice(Path::new(p), read | WriteFile))
                            .collect();
                        rules.extend(NODES.map(|p| fixed(p, ReadFile)));
                        rules.extend(SINKS.map(|p| fixed(p, WriteFile)));
                        (sets.partial_rules(policy, &protected), rules)
                    };
                    let selected: Vec<_> = rules
                        .into_iter()
                        .filter(|rule| {
                            let (p, _) = rule_access(rule);
                            p.starts_with("/dev") || p.starts_with("/proc")
                        })
                        .collect();
                    assert_eq!(selected, expected, "{policy:?}");
                }
            }
        }

        /// docs/security.md, Devices and processes: "Each must be a character or block device on the host or launch fails."
        #[test]
        fn both_adapters_check_the_node_itself_before_exposing_it() {
            let full = include_str!("filesystem.rs");
            let partial = include_str!("landlock.rs");
            check_adapter(
                full,
                &[
                    "CheckedDevice(bind) => bind_device(&bind, true)?",
                    "if checked { let meta = fs::symlink_metadata(src).map_err(",
                    "} else if !src.exists() { return Ok(()); }",
                ],
            );
            check_adapter(partial, &[
                "FsRule::HostDevice(dev, access) => { let meta = fs::symlink_metadata(dev).map_err(",
                "grant(ruleset, dev, access,",
            ]);
            for adapter in [full, partial] {
                check_adapter(
                    adapter,
                    &["})?; let ft = meta.file_type(); \
                    if !(ft.is_char_device() || ft.is_block_device()) { return Err("],
                );
            }
        }

        /// docs/security.md, Devices and processes: "private `/dev/shm` and private devpts at `/dev/pts`"
        /// and "a fresh private `/proc` or leaves it empty on failure, never substituting the host's."
        #[test]
        fn private_filesystems_use_new_instances_and_proc_precedes_detach() {
            use AfterPivot::*;
            use RootStep::*;
            let policy = &parsed(json!({})).policy;
            let root = Path::new("/stage/root");
            let steps = root_steps(policy, Path::new("/stage"), root);
            let private = [
                Dir(root.join("dev/shm")),
                Mount(MountSpec {
                    source: Path::new("tmpfs"),
                    target: root.join("dev/shm"),
                    fs_type: "tmpfs",
                    flags: RW,
                    options: "mode=1777",
                }),
                Dir(root.join("dev/pts")),
                Mount(MountSpec {
                    source: Path::new("devpts"),
                    target: root.join("dev/pts"),
                    fs_type: "devpts",
                    flags: MsFlags::MS_NOSUID | MsFlags::MS_NOEXEC,
                    options: "newinstance,ptmxmode=0666,mode=0620",
                }),
                Symlink("pts/ptmx", root.join("dev/ptmx")),
            ];
            assert!(
                steps.windows(private.len()).any(|w| w == private),
                "{policy:?} {steps:?}"
            );
            let proc = MountSpec {
                source: Path::new("proc"),
                target: "/proc".into(),
                fs_type: "proc",
                flags: RW | MsFlags::MS_NOEXEC,
                options: "",
            };
            assert_eq!(
                after_pivot(&policy.cwd),
                [
                    Chdir(Path::new("/")),
                    ProcOrEmpty(proc),
                    DetachOldRoot(Path::new("/.old_root")),
                    Chdir(&policy.cwd)
                ],
                "{policy:?}"
            );
            let code = adapter_code(include_str!("filesystem.rs"));
            let (_, pivot) = code
                .split_once("for step in plan::after_pivot(&policy.cwd)")
                .unwrap();
            let (mount, _) = pivot.split_once("DetachOldRoot(path) =>").unwrap();
            assert!(
                mount.contains(
                    "ProcOrEmpty(spec) => { if let Err(e) = apply_mount(&spec) { eprintln!("
                ),
                "{mount}"
            );
            assert_eq!(mount.split_once("\" );").unwrap().1, " } } ", "{mount}");
            assert_eq!(pivot.matches("mount(").count(), 1, "{pivot}");
        }
    }

    mod grants {
        use super::*;
        use paths::GrantPass::{Inside, Outside, ThroughMasks};

        /// docs/security.md, Grants and precedence: "In each group read grants precede write grants."
        /// "Protected workspace paths" become "read-only after all grants."
        #[test]
        fn names_choose_the_pass_and_the_first_source_supplies_each_bind() {
            use RootStep::*;
            let mut plan = parsed(json!({
                "extra_ro_paths": ["/p/ws/r", "/p", "/p/ws", "/p/ws2", "/p/ws/r"],
                "extra_rw_paths": ["/p/ws", "/p/other", "/p/ws/r", "/p/ws2"],
                "grant_sources": [["/p/ws/r", "/real"], ["/p/ws/r", "/later"],
                                  ["/p/ws2", "/p/ws/in"], ["/p/ws2", "/later"]],
                "extra_protect_paths": ["/p/ws/r"], "hide_paths": ["/p/ws/r/secret"]
            }));
            plan.prepare_paths("/p/ws".into(), |p| Some(p.to_owned()))
                .unwrap_or_else(|e| panic!("{:?}: {e}", plan.policy));
            let policy = &plan.policy;
            let root = Path::new("/stage/root");
            let steps = root_steps(policy, Path::new("/stage"), root);
            let ws = root.join("p/ws");
            let tail = [
                Grants(Outside),
                Tree(
                    paths::recursive_bind(Path::new("/p/ws"), ws.clone()),
                    None,
                    RW,
                    TreeFailure::Required,
                ),
                Grants(Inside),
                Protect(&["/p/ws/r".into()], ws),
                Mask(&["/p/ws/r/secret".into()], root.join(".agent6-hidden-file")),
                Grants(ThroughMasks),
                SealMasks,
                Pivot(root.join(".old_root")),
            ];
            assert!(steps.ends_with(&tail), "{policy:?} {steps:?}");
            let bind = |src, dst: &str, floor| (Path::new(src), root.join(dst), floor);
            assert_eq!(
                grant_binds(policy, Outside, |_| true),
                [
                    bind("/p", "p", RO),
                    bind("/p/ws/in", "p/ws2", RO),
                    bind("/p/other", "p/other", RW),
                    bind("/p/ws/in", "p/ws2", RW),
                ],
                "{policy:?} outside, sources present"
            );
            assert_eq!(
                grant_binds(policy, Inside, |_| true),
                [
                    bind("/real", "p/ws/r", RO),
                    bind("/p/ws", "p/ws", RO),
                    bind("/real", "p/ws/r", RO),
                    bind("/p/ws", "p/ws", RW),
                    bind("/real", "p/ws/r", RW),
                ],
                "{policy:?} inside, sources present"
            );
        }

        /// docs/security.md, Grants and precedence: "skips absent grant sources and redundant reads under system binds."
        /// "A write under a read-only system bind fails the launch".
        #[test]
        fn system_coverage_checks_components_after_source_existence() {
            for dir in [
                "/usr",
                "/bin",
                "/sbin",
                "/lib",
                "/lib64",
                "/etc/alternatives",
                "/etc/fonts",
            ] {
                for (suffix, covered) in [("", true), ("/child", true), ("2/child", false)] {
                    let name = format!("{dir}{suffix}");
                    let policy = &parsed(json!({
                        "extra_ro_paths": [name], "extra_rw_paths": [name],
                        "grant_sources": [[name, "/host"], [name, "/fallback"]]
                    }))
                    .policy;
                    for present in [false, true] {
                        let facts = format!("{policy:?} /host present={present}");
                        let mut checked = Vec::new();
                        let result: Vec<_> = Outside
                            .grants(policy, |p| {
                                checked.push(p.to_owned());
                                p != Path::new("/host") || present
                            })
                            .map(|g| g.map(|grant| grant.floor()))
                            .collect();
                        assert_eq!(checked, [Path::new("/host"); 2], "{facts}");
                        let expected = match (present, covered) {
                            (false, _) => vec![],
                            (true, true) => vec![Err(format!(
                                "write grant {name} sits under a read-only system mount"
                            ))],
                            (true, false) => vec![Ok(RO), Ok(RW)],
                        };
                        assert_eq!(result, expected, "{facts}");
                    }
                }
            }
        }

        /// docs/security.md, Grants and precedence: "The launcher skips absent grant sources".
        #[test]
        fn a_repeated_grant_rechecks_the_source_after_the_first_bind() {
            use std::cell::Cell;
            let policy = &parsed(json!({
                "extra_ro_paths": ["/ws/r", "/ws/r"], "extra_rw_paths": ["/ws/r"],
                "grant_sources": [["/ws/r", "/source"]]
            }))
            .policy;
            let present = Cell::new(true);
            let mut grants = Inside.grants(policy, |p| {
                assert_eq!(p, Path::new("/source"), "{policy:?}");
                present.get()
            });
            let first = grants.next();
            assert!(
                matches!(&first, Some(Ok(g)) if g.floor() == RO),
                "{policy:?} present: {first:?}"
            );
            present.set(false);
            assert_eq!(grants.next(), None, "{policy:?} source gone");
        }

        /// docs/security.md, Grants and precedence: "both fail by name" and
        /// "a read grant leaves the link, a write grant fails the launch."
        #[test]
        fn root_and_dev_are_refused_by_name_and_no_bind_follows_a_final_link() {
            use paths::MountPoint::*;
            for (name, refused) in [
                ("/", true),
                ("/dev", true),
                ("/device", false),
                ("/dev/sub", false),
            ] {
                let policy = &parsed(json!({
                    "extra_ro_paths": [name], "extra_rw_paths": [name], "grant_sources": [[name, "/real"]]
                })).policy;
                let grants = Outside
                    .grants(policy, |_| true)
                    .collect::<Result<Vec<_>, _>>()
                    .unwrap_or_else(|e| panic!("{policy:?}: {e}"));
                assert_eq!(grants.len(), 2, "{policy:?}");
                for (grant, floor) in grants.iter().zip([RO, RW]) {
                    let facts = format!("{policy:?} {grant}");
                    let target = grant.target(Path::new("/stage/root"));
                    if refused {
                        assert!(
                            target
                                .as_ref()
                                .is_err_and(|e| e.starts_with(&format!("{grant}:"))),
                            "{facts} {target:?}"
                        );
                        continue;
                    }
                    assert_eq!(target, Ok(format!("/stage/root{name}").into()), "{facts}");
                    assert_eq!(grant.mount_point(None), Ok(Create), "{facts} missing");
                    assert_eq!(
                        grant.mount_point(Some(false)),
                        Ok(Reuse),
                        "{facts} existing"
                    );
                    let link = grant.mount_point(Some(true));
                    if floor == RO {
                        assert_eq!(link, Ok(Skip), "{facts} link");
                    } else {
                        assert!(link.is_err(), "{facts} link: {link:?}");
                    }
                }
            }
        }

        /// docs/security.md, Grants and precedence: "Protected workspace paths" become "read-only after all grants."
        #[test]
        fn protection_binds_only_resolved_workspace_entries() {
            use paths::Protection::*;
            let policy = &parsed(json!({"extra_protect_paths": ["/ws/link"]})).policy;
            let ws = Path::new("/stage/root/ws");
            let source = Path::new("/ws/nested/file");
            for directory in [true, false] {
                let facts = format!("{policy:?} resolved={source:?} directory={directory}");
                let result = paths::protect(&policy.cwd, ws, Some(source), |p| {
                    assert_eq!(p, source, "{facts}");
                    directory
                });
                assert_eq!(
                    result,
                    Bind {
                        mount: paths::recursive_bind(source, ws.join("nested/file")),
                        directory,
                        floor: RO,
                    },
                    "{facts}"
                );
            }
            for resolved in [None, Some(Path::new("/ws2/file")), Some(Path::new("/"))] {
                let result = paths::protect(&policy.cwd, ws, resolved, |p| {
                    panic!("{policy:?} unexpected stat {p:?}")
                });
                assert_eq!(
                    result,
                    resolved.map_or(Skip, Escape),
                    "{policy:?} resolved={resolved:?}"
                );
            }
        }

        /// docs/security.md, Grants and precedence: "A tool directory the launcher cannot mount can be absent."
        #[test]
        fn a_failed_tool_bind_can_be_skipped_but_an_unsecured_bind_must_detach() {
            let policy = &parsed(json!({"tool_paths": ["/opt/a", "/opt/b"]})).policy;
            let steps = root_steps(policy, Path::new("/stage"), Path::new("/stage/root"));
            let tools: Vec<_> = steps
                .iter()
                .filter_map(|step| match step {
                    RootStep::Tree(bind, _, floor, TreeFailure::SkipOrDetach) => {
                        Some((bind.source, *floor))
                    }
                    _ => None,
                })
                .collect();
            assert_eq!(
                tools,
                [(Path::new("/opt/a"), RO), (Path::new("/opt/b"), RO)],
                "{policy:?}"
            );
            check_adapter(include_str!("filesystem.rs"), &[
                "if failure == TreeFailure::SkipOrDetach && bound.is_err() { return Ok(()); } bound?;",
                "if failure == TreeFailure::SkipOrDetach && secured.is_err() { \
                 return umount2(dst, MntFlags::MNT_DETACH).map_err(io_err); } secured",
            ]);
        }
    }

    mod masks {
        use super::*;

        /// docs/security.md, Masks and refusals: "each given and resolved name, including the
        /// corresponding name inside a symlinked grant."
        #[test]
        fn masks_cover_all_aliases_of_the_source_and_its_children() {
            for (given, real, expected) in [
                (vec![], None, vec![]),
                (vec!["/missing"], None, vec!["/missing"]),
                (
                    vec!["/host/src/f"],
                    None,
                    vec!["/host/src/f", "/a/f", "/b/f"],
                ),
                (vec!["/link"], Some("/host"), vec!["/link", "/host"]),
                (
                    vec!["/link"],
                    Some("/host/src2"),
                    vec!["/link", "/host/src2"],
                ),
                (
                    vec!["/link"],
                    Some("/host/src"),
                    vec!["/link", "/host/src", "/a", "/b"],
                ),
                (
                    vec!["/link", "/link"],
                    Some("/host/src/f"),
                    vec![
                        "/link",
                        "/link",
                        "/host/src/f",
                        "/host/src/f",
                        "/a/f",
                        "/b/f",
                        "/a/f",
                        "/b/f",
                    ],
                ),
                (
                    vec!["/link", "/a/f", "/host/src/f"],
                    Some("/host/src/f"),
                    vec!["/link", "/a/f", "/host/src/f", "/b/f"],
                ),
            ] {
                let mut plan = parsed(json!({
                    "hide_paths": given, "extra_ro_paths": ["/a", "/b"],
                    "grant_sources": [["/a", "/host/src"], ["/b", "/host/src"]]
                }));
                let facts = format!("{:?} /link -> {real:?}", plan.policy);
                let mut checked = Vec::new();
                plan.prepare_paths("/ws".into(), |p| {
                    checked.push(p.to_owned());
                    if p == Path::new("/link") {
                        real.map(PathBuf::from)
                    } else {
                        None
                    }
                })
                .unwrap_or_else(|e| panic!("{facts}: {e}"));
                assert_eq!(
                    checked,
                    given.iter().map(PathBuf::from).collect::<Vec<_>>(),
                    "{facts}"
                );
                // A trailing slash breaks a file bind even though Path equality ignores it.
                let names: Vec<_> = plan
                    .policy
                    .hide_paths
                    .iter()
                    .map(|p| p.as_os_str())
                    .collect();
                assert_eq!(names, expected, "{facts}");
            }
        }

        /// docs/security.md, Masks and refusals: "A hidden file or directory looks empty; writes fail".
        #[test]
        fn mask_kinds_are_late_and_only_file_masks_share_an_unlinked_inode() {
            use paths::MaskStep::*;
            use std::cell::Cell;
            let policy = &parsed(json!({"hide_paths": ["/a", "/b"]})).policy;
            let root = Path::new("/stage/root");
            let empty = root.join(".agent6-hidden-file");
            let dir = |p: &str| {
                Directory(MountSpec {
                    source: Path::new("tmpfs"),
                    target: root.join(p),
                    fs_type: "tmpfs",
                    flags: RW | MsFlags::MS_NOEXEC,
                    options: "mode=0755",
                })
            };
            let file = |p: &str, create| File {
                bind: MountSpec {
                    source: &empty,
                    target: root.join(p),
                    fs_type: "",
                    flags: MsFlags::MS_BIND,
                    options: "",
                },
                create,
                floor: RO | MsFlags::MS_NOEXEC,
            };
            let d = Some(true);
            let f = Some(false);
            for (kinds, expected) in [
                ([None, None], vec![]),
                ([None, d], vec![dir("b")]),
                ([d, None], vec![dir("a")]),
                ([d, d], vec![dir("a"), dir("b")]),
                ([None, f], vec![file("b", true), Unlink(&empty)]),
                ([f, None], vec![file("a", true), Unlink(&empty)]),
                ([d, f], vec![dir("a"), file("b", true), Unlink(&empty)]),
                ([f, d], vec![file("a", true), dir("b"), Unlink(&empty)]),
                (
                    [f, f],
                    vec![file("a", true), file("b", false), Unlink(&empty)],
                ),
            ] {
                let facts = format!("{policy:?} is_dir={kinds:?}");
                let seen = Cell::new(0);
                let mut steps = paths::mask_steps(root, &policy.hide_paths, &empty, |p| {
                    let i = seen.get();
                    assert_eq!(p, root.join(["a", "b"][i]), "{facts}");
                    seen.set(i + 1);
                    kinds[i]
                });
                assert_eq!(seen.get(), 0, "{facts}");
                for (i, step) in expected.into_iter().enumerate() {
                    assert_eq!(steps.next(), Some(step), "{facts} step={i}");
                    if i == 0 && kinds[0].is_some() {
                        assert_eq!(seen.get(), 1, "{facts} second target probed too soon");
                    }
                }
                assert_eq!(steps.next(), None, "{facts}");
                assert_eq!(seen.get(), 2, "{facts}");
            }
        }

        /// docs/security.md, Masks and refusals: "the launcher rebinds grants through a covering mask."
        /// Mount flags: "including grants reopened through a mask."
        #[test]
        fn only_present_strict_descendants_reopen_before_non_recursive_sealing() {
            use paths::GrantPass::ThroughMasks;
            let mut plan = parsed(json!({
                "hide_paths": ["/data/h", "/usr/tools"],
                "extra_ro_paths": ["/data", "/alias", "/data/h", "/data/h2/r", "/data/sibling",
                                   "/data/h/r", "/usr/tools/r", "/alias/h/r", "/data/h/r"],
                "extra_rw_paths": ["/data/h", "/data/h/w", "/data/h/gone", "/real/h/w", "/else"],
                "grant_sources": [["/alias", "/real"], ["/data/h/w", "/src"], ["/else", "/real/h/other"]]
            }));
            plan.prepare_paths("/ws".into(), |p| {
                (p == Path::new("/data/h")).then(|| "/real/h".into())
            })
            .unwrap_or_else(|e| panic!("{:?}: {e}", plan.policy));
            let policy = &plan.policy;
            let root = Path::new("/stage/root");
            let mut checked = Vec::new();
            let binds = grant_binds(policy, ThroughMasks, |p| {
                checked.push(p.to_owned());
                p != Path::new("/data/h/gone")
            });
            let facts = format!("{policy:?} missing=/data/h/gone");
            assert_eq!(
                checked,
                [
                    "/src",
                    "/data/h/gone",
                    "/real/h/w",
                    "/data/h/r",
                    "/usr/tools/r",
                    "/alias/h/r",
                    "/data/h/r"
                ]
                .map(PathBuf::from),
                "{facts}"
            );
            assert_eq!(
                binds,
                [
                    (Path::new("/src"), root.join("data/h/w"), RW),
                    (Path::new("/real/h/w"), root.join("real/h/w"), RW),
                    (Path::new("/data/h/r"), root.join("data/h/r"), RO),
                    (Path::new("/usr/tools/r"), root.join("usr/tools/r"), RO),
                    (Path::new("/alias/h/r"), root.join("alias/h/r"), RO),
                    (Path::new("/data/h/r"), root.join("data/h/r"), RO),
                ],
                "{facts}"
            );
            for mask in ["data/h", "usr/tools", "real/h", "alias/h"] {
                assert_eq!(
                    paths::seal_mask(root.join(mask)),
                    MountSpec {
                        source: Path::new(""),
                        target: root.join(mask),
                        fs_type: "",
                        flags: MsFlags::MS_REMOUNT | RO | MsFlags::MS_NOEXEC,
                        options: "",
                    },
                    "{facts} mask={mask}"
                );
            }
        }
    }

    mod rights {
        use super::*;
        use AccessFs::*;

        /// docs/security.md, Devices and processes: "Landlock grants `MakeChar` and `MakeBlock` nowhere".
        /// Inside the jail: "A write grant includes both."
        #[test]
        fn both_levels_handle_every_v3_right_and_withhold_both_device_rights() {
            let sets = landlock_sets();
            let read = ReadFile | ReadDir | Execute;
            let write = WriteFile
                | Truncate
                | Refer
                | RemoveDir
                | RemoveFile
                | MakeDir
                | MakeReg
                | MakeSock
                | MakeFifo
                | MakeSym;
            assert_eq!(sets.handled, read | write | MakeChar | MakeBlock);
            assert_eq!(sets.all, read | write);
            assert_eq!(sets.read, read);
            assert_eq!(sets.read_noexec, ReadDir | ReadFile);
            let adapter = include_str!("landlock.rs");
            check_adapter(
                adapter,
                &["Ruleset::default() .handle_access(sets.handled)"],
            );
            let code = adapter_code(adapter);
            for level in ["full", "partial"] {
                let (_, body) = code.split_once(&format!("fn landlock_{level}(")).unwrap();
                let body = body.split_once(" } ").unwrap().0;
                assert!(
                    body.contains(
                        "let sets = plan::landlock_sets(); let ruleset = create(&sets)?;"
                    ),
                    "{level}: {body}"
                );
                assert!(
                    body.contains(&format!("apply(ruleset, sets.{level}_rules(")),
                    "{level}: {body}"
                );
            }
        }

        /// docs/security.md, Inside the jail: "Workspace, private `/tmp` and `/dev/shm`".
        /// Grants and precedence: "`partial` puts the Landlock rule on the resolved path, `full` binds it at the configured name".
        #[test]
        fn only_defaults_and_policy_writes_get_more_than_read_and_execute() {
            let sets = landlock_sets();
            let read = ReadFile | ReadDir | Execute;
            let protect = HashSet::new();
            for (names, sources) in [
                (vec![], vec![]),
                (vec!["/out"], vec!["/real"]),
                (
                    vec!["/out", "/out", "/both", "/out/nested", "/out2"],
                    vec!["/real", "/real", "/both", "/out/nested", "/out2"],
                ),
            ] {
                for level in ["full", "partial"] {
                    let policy = &parsed(json!({
                        "isolation": level, "extra_rw_paths": names, "extra_ro_paths": ["/in", "/both"],
                        "tool_paths": ["/tool"], "extra_device_paths": ["/dev/fuse"],
                        "grant_sources": [["/in", "/src"], ["/out", "/real"],
                                          ["/in", "/later"], ["/out", "/later"]]
                    })).policy;
                    let mut expected = vec![
                        ("/ws", sets.all),
                        ("/tmp", sets.all),
                        ("/dev/fuse", read | WriteFile),
                        ("/dev/null", WriteFile.into()),
                        ("/dev/zero", WriteFile.into()),
                        ("/dev/full", WriteFile.into()),
                    ];
                    let (rules, input, writes) = if level == "full" {
                        expected
                            .extend([("/dev/shm", sets.all), ("/dev/pts", ReadFile | WriteFile)]);
                        (sets.full_rules(policy), "/in", &names)
                    } else {
                        (sets.partial_rules(policy, &protect), "/src", &sources)
                    };
                    expected.extend(writes.iter().map(|&p| (p, sets.all)));
                    expected.sort_by_key(|&(p, _)| p);
                    let mut actual = Vec::new();
                    let mut reads = Vec::new();
                    for (path, access) in rules.iter().map(rule_access) {
                        let p = path.to_str().unwrap();
                        assert!(
                            !access.intersects(MakeBlock | MakeChar),
                            "{policy:?} {path:?} {access:?}"
                        );
                        if !read.contains(access) {
                            actual.push((p, access));
                        } else if access == read {
                            reads.push(p);
                        }
                    }
                    actual.sort_by_key(|&(p, _)| p);
                    assert_eq!(actual, expected, "{policy:?}");
                    let mut ordinary = vec![
                        "/usr", "/bin", "/sbin", "/lib", "/lib64", "/etc", input, "/both", "/tool",
                    ];
                    if level == "full" {
                        ordinary.push("/dev");
                    }
                    reads.sort_unstable();
                    ordinary.sort_unstable();
                    assert_eq!(reads, ordinary, "{policy:?}");
                }
            }
        }

        /// docs/security.md, Masks and refusals: "directory listings across the private root".
        /// Devices and processes: "Landlock grants read without execution."
        #[test]
        fn only_root_listing_requires_an_open_and_proc_never_gets_execute() {
            use FsRule::*;
            let protected = HashSet::new();
            let sets = landlock_sets();
            for level in ["full", "partial"] {
                let policy = &parsed(json!({
                    "isolation": level, "hide_paths": ["/hidden"],
                    "extra_ro_paths": ["/missing"], "extra_rw_paths": ["/gone"]
                }))
                .policy;
                let rules = if level == "full" {
                    sets.full_rules(policy)
                } else {
                    sets.partial_rules(policy, &protected)
                };
                let read = OptionalWithPath(Path::new("/missing"), sets.read, "ro");
                let write = if level == "full" {
                    OptionalWithPath(Path::new("/gone"), sets.all, "rw")
                } else {
                    HostWrite(Path::new("/gone"), sets.all, &protected)
                };
                assert!(
                    rules.contains(&read) && rules.contains(&write),
                    "{policy:?} {rules:?}"
                );
                let special: Vec<_> = rules
                    .into_iter()
                    .filter(|rule| {
                        let (p, _) = rule_access(rule);
                        matches!(rule, Required(..))
                            || p == Path::new("/")
                            || p.starts_with("/proc")
                    })
                    .collect();
                if level == "full" {
                    assert_eq!(
                        special,
                        [
                            Required(Path::new("/"), ReadDir.into(), "root listing"),
                            Optional(Path::new("/proc"), ReadDir | ReadFile, "/proc"),
                        ],
                        "{policy:?}"
                    );
                } else {
                    assert!(special.is_empty(), "{policy:?} {special:?}");
                }
            }
            let code = include_str!("landlock.rs");
            assert_eq!(adapter_code(code).matches("PathFd::new(").count(), 2);
            check_adapter(code, &[
                "FsRule::Required(path, access, name) => { let fd = PathFd::new(path).map_err(io_err)?;",
                "let Ok(fd) = PathFd::new(path) else { return Ok(ruleset); };",
                "FsRule::Optional(path, access, name) => grant(ruleset, path, access, name)",
                "FsRule::OptionalWithPath(path, access, kind) => grant( ruleset, path, access,",
                "grant(ruleset, path, access, format_args!(\"rw {}\", path.display()))",
            ]);
        }
    }

    mod carving {
        use super::*;

        /// docs/security.md, Grants and precedence: "grants writes to unprotected children, not their shared parent".
        #[test]
        fn even_one_nested_protection_replaces_the_recursive_workspace_write() {
            use FsRule::*;
            let sets = landlock_sets();
            for paths in [
                vec![],
                vec!["/ws/a/b/spec"],
                vec!["/ws/a/b/spec", "/ws/a/b/spec", "/ws/c"],
            ] {
                let policy =
                    &parsed(json!({"isolation": "partial", "extra_protect_paths": paths})).policy;
                let protected: HashSet<_> = paths.iter().map(PathBuf::from).collect();
                let rules: Vec<_> = sets
                    .partial_rules(policy, &protected)
                    .into_iter()
                    .filter(|r| rule_access(r).0.starts_with("/ws"))
                    .collect();
                let cwd = Path::new("/ws");
                let expected = if paths.is_empty() {
                    vec![OptionalWithPath(cwd, sets.all, "rw cwd")]
                } else {
                    vec![
                        OptionalWithPath(cwd, sets.read, "r cwd"),
                        Walk(cwd, sets.all, &protected),
                    ]
                };
                assert_eq!(rules, expected, "{policy:?} protected={protected:?}");
            }
        }

        /// docs/security.md, Grants and precedence: "grants writes to unprotected children"
        /// and "can prevent creating or removing siblings, even at the workspace root."
        #[test]
        fn the_walk_descends_through_ancestors_and_never_follows_aliases_into_protection() {
            use Carve::*;
            let policy = &parsed(json!({
                "isolation": "partial", "extra_protect_paths": ["/ws/a/b/spec", "/ws/lock"]
            }))
            .policy;
            let protected = policy.extra_protect_paths.iter().cloned().collect();
            // None means the entry has to be rejected before asking whether it is a directory.
            for (name, resolved, directory, expected) in [
                ("/ws/a", "/ws/a", Some(true), Descend),
                ("/ws/a/b", "/ws/a/b", Some(true), Descend),
                ("/ws/link", "/ws/a/b", Some(true), Descend),
                ("/ws/link", "/ws/a/b", Some(false), Grant),
                ("/ws/a/b/spec", "/ws/a/b/spec", None, Skip),
                ("/ws/lock", "/ws/free", None, Skip),
                ("/ws/lock", "/outside", None, Skip),
                ("/ws/link", "/ws/lock", None, Skip),
                ("/ws/link", "/ws/a/b/spec", None, Skip),
                ("/ws/link", "/ws/a/b/spec/file", None, Skip),
                ("/ws/a/b/up", "/", None, Escape),
                ("/ws/link", "/ws2/a", None, Escape),
                ("/ws/link", "/outside", None, Escape),
                ("/ws/free", "/ws/free", Some(true), Grant),
                ("/ws/a/free", "/ws/a/free", Some(false), Grant),
                ("/ws/a/b/specs", "/ws/a/b/specs", Some(true), Grant),
                ("/ws/link", "/ws/a/b/free", Some(false), Grant),
                ("/ws/link", "/ws/lock2", Some(true), Grant),
            ] {
                let facts = format!("{policy:?} {name} -> {resolved} directory={directory:?}");
                let mut asked = false;
                let result = carve(
                    Path::new(name),
                    Path::new(resolved),
                    &policy.cwd,
                    &protected,
                    || {
                        asked = true;
                        directory.unwrap_or_else(|| panic!("unexpected stat: {facts}"))
                    },
                );
                assert_eq!(result, expected, "{facts}");
                assert_eq!(asked, directory.is_some(), "{facts}");
            }
        }

        /// docs/security.md, Grants and precedence: "skips write grants that would cover a protected path."
        /// Inside the jail: "Workspace, host `/tmp` and persistent `HOME`".
        #[test]
        fn host_writes_check_canonical_ancestors_including_tmp() {
            let sets = landlock_sets();
            for (cwd, tmp_blocked) in [("/tmp/ws", true), ("/tmp2/ws", false)] {
                let cwd = Path::new(cwd);
                let lock = cwd.join("a/b/lock");
                let mut plan = parsed(json!({
                    "isolation": "partial", "extra_protect_paths": [lock],
                    "extra_rw_paths": ["/alias", "/other"], "grant_sources": [["/alias", "/pinned"]]
                }));
                plan.prepare_paths(cwd.to_owned(), |p| Some(p.to_owned()))
                    .unwrap_or_else(|e| panic!("{:?}: {e}", plan.policy));
                let policy = &plan.policy;
                let protected = HashSet::from([lock.clone()]);
                let writes: Vec<_> = sets
                    .partial_rules(policy, &protected)
                    .into_iter()
                    .filter(|r| matches!(r, FsRule::HostWrite(..)))
                    .collect();
                assert_eq!(
                    writes,
                    ["/tmp", "/pinned", "/other"].map(|p| FsRule::HostWrite(
                        Path::new(p),
                        sets.all,
                        &protected
                    )),
                    "{policy:?}"
                );
                let FsRule::HostWrite(tmp, _, guard) = writes[0] else {
                    unreachable!()
                };
                assert_eq!(
                    shadows_protection(tmp, guard),
                    tmp_blocked,
                    "{policy:?} {tmp:?}"
                );
                let FsRule::HostWrite(path, _, guard) = writes[1] else {
                    unreachable!()
                };
                for (canon, blocked) in [
                    (cwd.to_owned(), true),
                    (cwd.join("a"), true),
                    (cwd.join("a/b"), true),
                    (lock.clone(), true),
                    (cwd.join("a/b/lock2"), false),
                    (cwd.join("a/b/sibling"), false),
                    (cwd.join("a/b2"), false),
                    (path.to_owned(), false),
                ] {
                    assert_eq!(
                        shadows_protection(&canon, guard),
                        blocked,
                        "{policy:?} {path:?} -> {canon:?}"
                    );
                }
            }
            check_adapter(include_str!("landlock.rs"), &[
                ".extra_protect_paths .iter() .map(|p| p.canonicalize().unwrap_or_else(|_| p.clone()))",
                "let canon = path.canonicalize().unwrap_or_else(|_| path.to_path_buf()); \
                 if plan::shadows_protection(&canon, protect_set) {",
                "continue; } grant(ruleset, path, access,",
                "match plan::carve(&p, &canon, canon_cwd, protect_set, || canon.is_dir()) {",
                "Carve::Descend => { ruleset = grant_rw_carved(ruleset, &p, protect_set, canon_cwd, access_all)?;",
                "Carve::Grant => { ruleset = grant(ruleset, &p, access_all,",
            ]);
        }
    }

    /// docs/security.md, Grants and precedence: "At both levels the policy builder and launcher
    /// refuse `/` as workspace or write grant."
    #[test]
    fn a_resolved_root_workspace_stops_confined_setup_before_any_grant_lookup() {
        for level in ["full", "partial", "none"] {
            let mut plan = parsed(json!({
                "isolation": level, "extra_rw_paths": ["/alias"], "hide_paths": ["/hidden"]
            }));
            let facts = format!("{:?} workspace -> /", plan.policy);
            let mut checked = Vec::new();
            let result = plan.prepare_paths("/".into(), |p| {
                checked.push(p.to_owned());
                None
            });
            assert_eq!(plan.policy.cwd, Path::new("/"), "{facts}");
            if level == "none" {
                assert_eq!(result, Ok(()), "{facts}");
                assert_eq!(checked, [Path::new("/hidden")], "{facts}");
            } else {
                assert!(
                    result
                        .as_ref()
                        .is_err_and(|e| e.starts_with("workspace / ")),
                    "{facts} {result:?}"
                );
                assert!(checked.is_empty(), "{facts} looked up {checked:?}");
            }
        }
        // Unlike a grant, the workspace must resolve even under none.
        check_adapter(
            include_str!("../main.rs"),
            &[
                "fn workspace(&self) -> PathBuf { self.cwd.canonicalize().unwrap_or_else(|e| { \
                 let path = self.cwd.display(); die(",
                "plan.prepare_paths(plan.policy.workspace(), |path| path.canonicalize().ok()) \
                 .unwrap_or_else(|e| die(e)); let session = system::Session::new(",
            ],
        );
    }

    /// docs/security.md, Grants and precedence: "refuse `/` as workspace or write grant."
    /// Inside the jail: "`none` adds no command boundary".
    #[test]
    fn only_a_successful_root_write_lookup_refuses_the_named_grant() {
        for level in ["full", "partial", "none"] {
            for (name, source) in [("/", "/"), ("/alias", "/first"), ("/plain", "/plain")] {
                for resolved in [None, Some("/safe"), Some("/")] {
                    let mut plan = parsed(json!({
                        "isolation": level, "extra_ro_paths": ["/read"],
                        "extra_rw_paths": ["/missing", name, "/last"], "hide_paths": ["/hidden"],
                        "grant_sources": [["/alias", "/first"], ["/alias", "/later"], ["/read", "/"]]
                    }));
                    let facts = format!("{:?} {source} -> {resolved:?}", plan.policy);
                    let mut checked = Vec::new();
                    let result = plan.prepare_paths("/ws".into(), |p| {
                        checked.push(p.to_owned());
                        if p == Path::new(source) {
                            resolved.map(PathBuf::from)
                        } else {
                            None
                        }
                    });
                    if level == "none" {
                        assert_eq!(checked, [Path::new("/hidden")], "{facts}");
                        assert_eq!(result, Ok(()), "{facts}");
                    } else if resolved == Some("/") {
                        assert_eq!(checked, ["/missing", source].map(PathBuf::from), "{facts}");
                        let prefix = format!("write grant {name} is the whole filesystem;");
                        assert!(
                            result.as_ref().is_err_and(|e| e.starts_with(&prefix)),
                            "{facts} {result:?}"
                        );
                    } else {
                        assert_eq!(
                            checked,
                            ["/missing", source, "/last", "/hidden"].map(PathBuf::from),
                            "{facts}"
                        );
                        assert_eq!(result, Ok(()), "{facts}");
                    }
                }
            }
        }
    }
}

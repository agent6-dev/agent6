// SPDX-License-Identifier: Apache-2.0
//! Linux dispatch and confinement decisions without kernel calls.

use std::collections::HashSet;
use std::os::fd::RawFd;
use std::path::{Path, PathBuf};

use landlock::{Access, AccessFs, BitFlags, Scope, ABI};
use nix::mount::MsFlags;
use nix::sched::CloneFlags;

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
    /// `mounts`: check the six calls that make a mount first.
    OpenSources {
        mounts: bool,
    },
    Root,
    FullRules,
    /// Under `partial`. The step of `full` is in its root, after the last mount.
    HomeLinks,
    PartialRules,
    Scopes(BitFlags<Scope>),
    Seccomp,
    Unconfined,
}

impl Plan {
    pub fn confined(&self) -> bool {
        matches!(self.isolation, Isolation::Full | Isolation::Partial)
    }

    /// A handle opened before the new mount namespace exists can be bound nowhere in it.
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
                let sources = OpenSources { mounts: true };
                let mut steps = vec![Namespaces(network), ForkAndTie, sources, Root, FullRules];
                if let Some(scopes) = scopes {
                    steps.push(Scopes(scopes));
                }
                steps.push(Seccomp);
                Ok(steps)
            }
            Isolation::Partial => Ok(vec![
                OpenSources { mounts: false },
                HomeLinks,
                PartialRules,
                Scopes(partial_scopes()),
                Seccomp,
            ]),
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

/// The mount attributes that give a bind its floor: those to set, then those to clear.
///
/// A flag of the source stays. Only read-only is cleared, where the floor is writable: the
/// kernel then refuses a tree with a mount that is locked read-only, which would stay so unsaid.
pub fn floor_attributes(floor: MsFlags) -> (u64, u64) {
    let set = [
        (MsFlags::MS_RDONLY, libc::MOUNT_ATTR_RDONLY),
        (MsFlags::MS_NOSUID, libc::MOUNT_ATTR_NOSUID),
        (MsFlags::MS_NODEV, libc::MOUNT_ATTR_NODEV),
        (MsFlags::MS_NOEXEC, libc::MOUNT_ATTR_NOEXEC),
    ]
    .into_iter()
    .filter(|(flag, _)| floor.contains(*flag))
    .fold(0, |set, (_, attribute)| set | attribute);
    (set, libc::MOUNT_ATTR_RDONLY & !set)
}

const fn system_binds() -> [&'static str; 7] {
    [
        "/usr",
        "/bin",
        "/sbin",
        "/lib",
        "/lib64",
        "/etc/alternatives",
        "/etc/fonts",
    ]
}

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
    /// A system folder, bound by name with links followed: a merged /usr makes /bin a link.
    SkipMissing,
    SkipFailed,
}

/// Steps fail the launch unless the step specifies what to skip.
#[derive(Debug, PartialEq)]
pub enum RootStep<'a> {
    Mount(MountSpec<'a>),
    CreateRoot,
    Dir(PathBuf),
    Home(PathBuf),
    /// Recursive bind, floor for the whole tree, failure policy.
    Tree(MountSpec<'a>, MsFlags, TreeFailure),
    DeviceIfPresent(MountSpec<'a>),
    CheckedDevice(MountSpec<'a>),
    Symlink(&'static str, PathBuf),
    Grants(paths::GrantPass),
    Protect(&'a [PathBuf], PathBuf),
    Mask(&'a [PathBuf], PathBuf),
    SealMasks,
    HomeLinks(PathBuf),
    Pivot(PathBuf),
}

const OLD_ROOT: &str = "/.old_root";

fn tmpfs<'a>(source: &'a Path, target: PathBuf, options: &'static str) -> RootStep<'a> {
    RootStep::Mount(MountSpec {
        source,
        target,
        fs_type: "tmpfs",
        flags: RW_FLOOR,
        options,
    })
}

// Real paths keep absolute references valid without a second alias to mask.
fn bind<'a>(root: &Path, source: &'a Path, flags: MsFlags) -> MountSpec<'a> {
    MountSpec {
        source,
        target: paths::under_root(root, source),
        fs_type: "",
        flags,
        options: "",
    }
}

// A function of its own for the proof in docs/sandbox/Launcher/Order.lean.
fn system_steps<'a>(
    mut steps: Vec<RootStep<'a>>,
    root: &Path,
    flags: MsFlags,
) -> Vec<RootStep<'a>> {
    for path in system_binds() {
        let mount = bind(root, Path::new(path), flags);
        steps.push(RootStep::Tree(mount, RO_FLOOR, TreeFailure::SkipMissing));
    }
    steps
}

// Recursive for the proof in docs/sandbox/Launcher/Order.lean: Aeneas does not translate the loop.
fn tool_steps<'a>(
    mut steps: Vec<RootStep<'a>>,
    policy: &'a Policy,
    names: &'a [PathBuf],
    root: &Path,
    flags: MsFlags,
) -> Vec<RootStep<'a>> {
    let Some((name, names)) = names.split_first() else {
        return steps;
    };
    let tool = MountSpec {
        source: paths::grant_source(policy, name),
        ..bind(root, name, flags)
    };
    steps.push(RootStep::Tree(tool, RO_FLOOR, TreeFailure::SkipFailed));
    tool_steps(steps, policy, names, root, flags)
}

// A function of its own for the proof in docs/sandbox/Launcher/Order.lean.
fn device_steps<'a>(
    mut steps: Vec<RootStep<'a>>,
    policy: &'a Policy,
    root: &Path,
) -> Vec<RootStep<'a>> {
    for path in device_reads() {
        steps.push(RootStep::DeviceIfPresent(bind(
            root,
            Path::new(path),
            MsFlags::MS_BIND,
        )));
    }
    for path in &policy.extra_device_paths {
        steps.push(RootStep::CheckedDevice(bind(root, path, MsFlags::MS_BIND)));
    }
    steps
}

pub fn root_steps<'a>(policy: &'a Policy, stage: &Path, root: &'a Path) -> Vec<RootStep<'a>> {
    use RootStep::*;
    use TreeFailure::*;
    let recursive = MsFlags::MS_BIND | MsFlags::MS_REC;
    // A recursive bind of /tmp must skip the whole stage. Otherwise the
    // workspace floor could make copies of the root's read-only binds writable.
    let steps = Vec::from([
        tmpfs(Path::new("tmpfs"), stage.into(), ""),
        Mount(MountSpec {
            source: Path::new(""),
            target: stage.into(),
            fs_type: "",
            flags: MsFlags::MS_UNBINDABLE,
            options: "",
        }),
        CreateRoot,
        tmpfs(root, root.into(), "size=64m"),
        Dir(root.join("proc")),
        Dir(root.join("tmp")),
        Dir(root.join("dev")),
        Dir(root.join("etc")),
        Dir(root.join("home")),
        Dir(root.join("root")),
    ]);
    let mut steps = system_steps(steps, root, recursive);
    // Build caches outgrow the root. Helpers under HOME need exec. Bind tools
    // after the tmpfs so it cannot cover a tool installed under /tmp.
    steps.push(tmpfs(Path::new(""), root.join("tmp"), "size=1g"));
    steps.push(Home(root.join("tmp/agent6-home")));
    let mut steps = tool_steps(steps, policy, &policy.tool_paths, root, recursive);
    steps.push(Dir(root.join("proc")));
    // Plain binds keep the nodes usable. No /dev/tty: it would give the child
    // a channel to the host terminal. Only the private devpts supplies ptys.
    let mut steps = device_steps(steps, policy, root);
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
    let workspace = bind(root, &policy.cwd, recursive);
    let cwd = workspace.target.clone();
    steps.push(Tree(workspace, RW_FLOOR, Required));
    steps.push(Grants(paths::GrantPass::Inside));
    steps.push(Protect(&policy.extra_protect_paths, cwd));
    // Keep directory masks writable until every grant beneath them is back.
    steps.push(Mask(&policy.hide_paths, root.join(".agent6-hidden-file")));
    steps.push(Grants(paths::GrantPass::ThroughMasks));
    steps.push(SealMasks);
    // No later mount can cover a link.
    steps.push(HomeLinks(paths::under_root(root, &policy.home)));
    steps.push(Pivot(paths::under_root(root, Path::new(OLD_ROOT))));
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

const fn system_ro() -> [&'static str; 6] {
    ["/usr", "/bin", "/sbin", "/lib", "/lib64", "/etc"]
}
const PARTIAL_SYSTEM_RW: &str = "/tmp";
const fn device_reads() -> [&'static str; 5] {
    [
        "/dev/null",
        "/dev/zero",
        "/dev/urandom",
        "/dev/random",
        "/dev/full",
    ]
}
const fn device_writes() -> [&'static str; 3] {
    ["/dev/null", "/dev/zero", "/dev/full"]
}

/// A system path is opened by name, with links followed, and only `Required` fails the launch
/// on an open error. A configured path takes the handle of its source, or gets no rule.
#[derive(Debug, PartialEq)]
pub enum FsRule<'a> {
    Required(&'a Path, BitFlags<AccessFs>, &'static str),
    Optional(&'a Path, BitFlags<AccessFs>, &'static str),
    /// Append the path to the rule name in diagnostics.
    OptionalWithPath(&'a Path, BitFlags<AccessFs>, &'static str),
    /// A system folder, unless what its name resolves to holds a protected path.
    HostWrite(&'a Path, BitFlags<AccessFs>, &'a HashSet<PathBuf>),
    /// A configured path, appended to the rule name in diagnostics.
    Source(&'a Path, BitFlags<AccessFs>, &'static str),
    /// A write grant, unless its source holds a protected path.
    SourceWrite(&'a Path, BitFlags<AccessFs>, &'a HashSet<PathBuf>),
    /// The workspace, around the protected paths in it.
    Walk(&'a Path, BitFlags<AccessFs>, &'a HashSet<PathBuf>),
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
            Source(&policy.cwd, self.all, "cwd"),
            fixed("/tmp", self.all),
            fixed("/dev/shm", self.all),
            fixed("/proc", self.read_noexec),
        ];
        for path in system_ro() {
            rules.push(fixed(path, self.read));
        }
        rules.push(fixed("/dev", self.read));
        rules.push(fixed("/dev/pts", AccessFs::ReadFile | AccessFs::WriteFile));
        for path in &policy.tool_paths {
            let source = paths::grant_source(policy, path);
            rules.push(Source(source, self.read, "tool"));
        }
        for path in device_writes() {
            rules.push(fixed(path, AccessFs::WriteFile));
        }
        for path in &policy.extra_device_paths {
            rules.push(Source(path, self.read | AccessFs::WriteFile, "dev"));
        }
        // A bind shows the files of its source, so the rule holds at the grant's name.
        for path in &policy.extra_ro_paths {
            let source = paths::grant_source(policy, path);
            rules.push(Source(source, self.read, "ro"));
        }
        for path in &policy.extra_rw_paths {
            let source = paths::grant_source(policy, path);
            rules.push(Source(source, self.all, "rw"));
        }
        rules
    }

    // A function of its own for the proof in docs/sandbox/Launcher/Rules.lean.
    fn workspace_rules<'a>(
        &self,
        policy: &'a Policy,
        protect_set: &'a HashSet<PathBuf>,
    ) -> Vec<FsRule<'a>> {
        use FsRule::*;
        if protect_set.is_empty() {
            Vec::from([Source(&policy.cwd, self.all, "rw cwd")])
        } else {
            Vec::from([
                Source(&policy.cwd, self.read, "r cwd"),
                Walk(&policy.cwd, self.all, protect_set),
            ])
        }
    }

    pub fn partial_rules<'a>(
        &self,
        policy: &'a Policy,
        protect_set: &'a HashSet<PathBuf>,
    ) -> Vec<FsRule<'a>> {
        use FsRule::*;
        let rules = self.workspace_rules(policy, protect_set);
        let mut rules = device_rules(rules, policy, self.read | AccessFs::WriteFile);
        rules.push(HostWrite(
            Path::new(PARTIAL_SYSTEM_RW),
            self.all,
            protect_set,
        ));
        let rules = write_rules(rules, policy, &policy.extra_rw_paths, self.all, protect_set);
        let rules = system_rules(rules, self.read);
        let rules = read_rules(rules, policy, &policy.extra_ro_paths, self.read);
        let mut rules = read_rules(rules, policy, &policy.tool_paths, self.read);
        // A recursive read of the host's /dev would expose /dev/shm too.
        rules.extend(fixed_rules(Vec::new(), &device_reads(), AccessFs::ReadFile));
        rules.extend(fixed_rules(
            Vec::new(),
            &device_writes(),
            AccessFs::WriteFile,
        ));
        rules
    }
}

// A function of its own for the proof in docs/sandbox/Launcher/Rules.lean.
fn device_rules<'a>(
    mut rules: Vec<FsRule<'a>>,
    policy: &'a Policy,
    access: BitFlags<AccessFs>,
) -> Vec<FsRule<'a>> {
    for path in &policy.extra_device_paths {
        rules.push(FsRule::Source(path, access, "dev"));
    }
    rules
}

// A function of its own for the proof in docs/sandbox/Launcher/Rules.lean.
fn system_rules<'a>(mut rules: Vec<FsRule<'a>>, access: BitFlags<AccessFs>) -> Vec<FsRule<'a>> {
    for path in system_ro() {
        rules.push(FsRule::OptionalWithPath(Path::new(path), access, "ro"));
    }
    rules
}

// Recursive for the proof in docs/sandbox/Launcher/Rules.lean: Aeneas does not translate the loop.
fn write_rules<'a>(
    mut rules: Vec<FsRule<'a>>,
    policy: &'a Policy,
    names: &'a [PathBuf],
    access: BitFlags<AccessFs>,
    protect_set: &'a HashSet<PathBuf>,
) -> Vec<FsRule<'a>> {
    let Some((name, names)) = names.split_first() else {
        return rules;
    };
    let source = paths::grant_source(policy, name);
    rules.push(FsRule::SourceWrite(source, access, protect_set));
    write_rules(rules, policy, names, access, protect_set)
}

// Recursive for the proof in docs/sandbox/Launcher/Rules.lean: Aeneas does not translate the loop.
fn read_rules<'a>(
    mut rules: Vec<FsRule<'a>>,
    policy: &'a Policy,
    names: &'a [PathBuf],
    access: BitFlags<AccessFs>,
) -> Vec<FsRule<'a>> {
    let Some((name, names)) = names.split_first() else {
        return rules;
    };
    let source = paths::grant_source(policy, name);
    rules.push(FsRule::Source(source, access, "ro"));
    read_rules(rules, policy, names, access)
}

// Recursive for the proof in docs/sandbox/Launcher/Rules.lean: Aeneas does not translate the loop.
fn fixed_rules(
    mut rules: Vec<FsRule<'static>>,
    paths: &[&'static str],
    access: AccessFs,
) -> Vec<FsRule<'static>> {
    let Some((path, paths)) = paths.split_first() else {
        return rules;
    };
    rules.push(fixed(path, access));
    fixed_rules(rules, paths, access)
}

#[derive(Debug, PartialEq)]
pub enum Carve {
    Skip,
    Descend,
    Grant,
}

pub fn shadows_protection(path: &Path, protect_set: &HashSet<PathBuf>) -> bool {
    protect_set.iter().any(|prot| prot.starts_with(path))
}

/// Skip a protected path before the directory test. A recursive grant on a parent would cover
/// its protected children. No link is on `path`: the walk opens none.
pub fn carve(path: &Path, protect_set: &HashSet<PathBuf>, is_dir: impl FnOnce() -> bool) -> Carve {
    if protect_set.iter().any(|prot| path.starts_with(prot)) {
        Carve::Skip
    } else if is_dir() && shadows_protection(path, protect_set) {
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
// Linux 6.15. libc does not define it for these targets: 467 on both x86_64 and aarch64.
const SYS_OPEN_TREE_ATTR: i64 = 467;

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
    // These eight calls are the new mount API. Under `full`, a
    // child that kept CAP_SYS_ADMIN over its mount namespace could clear
    // MOUNT_ATTR_RDONLY on the .git protect bind with mount_setattr(2), or move the
    // bind with open_tree and move_mount, and defeat protect_git. open_tree_attr
    // does the work of open_tree and mount_setattr in one call. `drop_capabilities`
    // takes that capability from every child. Classic mount(2) is already denied
    // above; these complete the coverage.
    libc::SYS_mount_setattr,
    libc::SYS_open_tree,
    SYS_OPEN_TREE_ATTR,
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

// A command makes no user namespace: inside one it would hold every capability, which opens
// kernel code that an ordinary user cannot reach. unshare and setns are refused above, and
// clone by its flags. clone3 keeps its flags behind a pointer that seccomp cannot read, so it
// answers ENOSYS, and glibc, musl, Go and Rust then use clone.
/// Syscall, flags argument and refused flag.
pub const NEW_USER_NAMESPACE: (i64, u8, u64) = (libc::SYS_clone, 0, libc::CLONE_NEWUSER as u64);
/// Answers `ENOSYS`, as on a kernel that lacks it.
pub const MISSING_SYSCALL: i64 = libc::SYS_clone3;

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
#[path = "plan_invariants.rs"]
mod invariants;

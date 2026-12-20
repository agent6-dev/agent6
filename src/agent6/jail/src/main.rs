// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Eric Lesiuta
//! agent6-jail: minimal sandbox launcher.
//!
//! Reads a single JSON policy on stdin, sets up:
//!   - new mount/pid/net/ipc/uts namespaces (user namespace too, so we can mount unprivileged)
//!   - minimal bind-mounted rootfs (cwd RW, /usr /bin /lib /lib64 RO, tmpfs /tmp, a private devpts)
//!   - Landlock FS rules
//!   - seccomp-bpf deny-list (default-allow, EPERM on the dangerous syscalls)
//!   - PR_SET_NO_NEW_PRIVS
//!   - RLIMIT_DATA memory cap on the child (policy `memory_limit_mib`)
//!
//! Then forks + execs the child, captures stdout/stderr, prints one JSON result line.
//!
//! Exits 0 if it successfully ran the child (regardless of child exit code).
//! Exits non-zero only when sandbox SETUP failed — in that case stderr explains why.

use std::collections::BTreeSet;
use std::ffi::OsStr;
use std::fs::{self, File};
use std::io::{self, BufRead, Read, Write};
use std::net::{Ipv4Addr, TcpListener};
use std::os::fd::{AsRawFd, FromRawFd, OwnedFd, RawFd};
use std::os::unix::fs::FileTypeExt;
use std::os::unix::net::UnixStream;
use std::os::unix::process::{CommandExt, ExitStatusExt};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::time::Duration;

use landlock::{
    Access, AccessFs, BitFlags, PathBeneath, PathFd, Ruleset, RulesetAttr, RulesetCreated,
    RulesetCreatedAttr, Scope, ABI,
};
use nix::mount::{mount, umount2, MntFlags, MsFlags};
use nix::sched::{setns, unshare, CloneFlags};
use nix::sys::statvfs::{statvfs, FsFlags};
use nix::sys::wait::{waitid, waitpid, Id, WaitPidFlag, WaitStatus};
use nix::unistd::{chdir, fork, getgid, getuid, pivot_root, ForkResult, Pid};
use seccompiler::{BpfProgram, SeccompAction, SeccompFilter, TargetArch};
use serde::Deserialize;

mod capture;
mod fdpass;
mod jobs;
mod probe;
mod session;
mod wait;

// deny_unknown_fields: a policy field this binary does not know (version skew
// between the Python side and a stale or pinned AGENT6_JAIL_BIN) could be a
// restriction it would silently drop, so refuse instead of running weaker.
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct Policy {
    #[serde(default = "default_isolation")]
    isolation: String,
    cwd: PathBuf,
    argv: Vec<String>,
    #[serde(default)]
    env: Vec<(String, String)>,
    /// Which network this child joins: "host" (the machine's), "session" (the
    /// run's own, shared with its siblings, no route off the box) or "none" (its
    /// own, alone). "session" needs --userns-fd/--netns-fd naming the run's
    /// holder; joining is why those two arrive together (see join_network).
    #[serde(default = "default_network")]
    network: String,
    /// The operator's extra_ro_paths grant read+execute and extra_rw_paths
    /// read+write, each at its own path, so a granted toolchain works through its
    /// absolute paths and shebangs. Under `full`, a read grant
    /// under a system mount is already visible and skipped, and a write grant under
    /// one fails the launch.
    #[serde(default)]
    extra_ro_paths: Vec<PathBuf>,
    #[serde(default)]
    extra_rw_paths: Vec<PathBuf>,
    /// For a grant above whose path is a symlink or passes through one,
    /// (the grant, the path it resolved to when the run started). The resolved
    /// tree is bound at the grant's path and carries the Landlock rule, so no
    /// link is followed at launch and every launch of a run binds the same
    /// tree. A grant not listed here is bound from its own path.
    #[serde(default)]
    grant_sources: Vec<(PathBuf, PathBuf)>,
    /// Operator-granted device nodes under /dev ([sandbox].extra_device_paths),
    /// bound into the jail's /dev like the builtin five (plain bind, no nodev
    /// floor -- the floor would make the grant dead). Each must be a character
    /// or block device on the host; anything else refuses loudly. Landlock
    /// grants read+write on the node; ioctl on the opened fd is outside
    /// Landlock's file scope.
    #[serde(default)]
    extra_device_paths: Vec<PathBuf>,
    /// Real-location RO+exec bind mounts for operator-installed tools (uv, node,
    /// ...) that live outside the system dirs -- ~/.local/bin, ~/.cargo/bin, or the
    /// /opt target a /usr/local/bin symlink resolves to. Real paths mean PATH
    /// lookups and symlinks resolve. Read+execute only, never writable.
    #[serde(default)]
    tool_paths: Vec<PathBuf>,
    /// Paths masked from the child even when a broader grant covers them
    /// (agent6's own config + state dirs, plus operator additions):
    /// a dir masks as an empty tmpfs, a file as an empty file, both read-only.
    /// Masked last, after every bind, so no grant exposes them from above; a policy
    /// grant BENEATH a hidden root is then re-bound through the mask (the
    /// machine data contract: explicit holes in a default-deny cover).
    #[serde(default)]
    hide_paths: Vec<PathBuf>,
    /// Paths inside `cwd` to make READ-ONLY from the child's view. Under
    /// `full`, these are re-bound RO on top of the workspace and every grant. Under
    /// `partial` (no mount namespace), the Landlock ruleset switches from
    /// "RW on cwd" to "R on cwd + RW on each top-level entry except
    /// these" — same end result for files that exist at jail-launch time,
    /// at the cost of denying writes to new top-level entries created
    /// after the jail starts. Used to keep an LLM-driven `run_command`
    /// from rewriting `.git`. Each entry
    /// must be absolute; entries that don't exist on disk are skipped.
    #[serde(default)]
    extra_protect_paths: Vec<PathBuf>,
    #[serde(default = "default_timeout")]
    timeout_s: f64,
    /// Per-process memory cap in MiB, applied via RLIMIT_DATA in the child
    /// before exec and inherited by every descendant. 0 disables it, as the
    /// Python side's default does: the kernel already handles a memory bomb, and
    /// a cap costs real builds more than it buys. Required, so a writer that
    /// drops the key is refused rather than run without a cap.
    memory_limit_mib: u64,
    /// "once" (default): run `argv` and exit. "serve": after the same setup,
    /// read newline-delimited JSON requests from stdin and run each in THESE
    /// namespaces, so a run's commands share one netns, one PID namespace and
    /// one /tmp -- and a backgrounded server outlives the command that started
    /// it. EOF on stdin tears the namespace (and everything in it) down.
    /// "exec": same setup, then run ONE long-lived child on our own stdio and
    /// exit with its status -- for a process agent6 talks to (an MCP server)
    /// rather than collects. Requires --policy-fd, since stdin is the child's.
    #[serde(default = "default_mode")]
    mode: String,
}

fn default_mode() -> String {
    "once".to_string()
}

fn default_isolation() -> String {
    "full".to_string()
}

fn default_network() -> String {
    "none".to_string()
}

fn default_timeout() -> f64 {
    600.0
}

fn die(msg: impl AsRef<str>) -> ! {
    eprintln!("agent6-jail: {}", msg.as_ref());
    probe::cleanup_installation();
    std::process::exit(2);
}

/// `--hold-netns`: create the run's session network and hold it open until
/// stdin closes. It runs no child and confines nothing -- the run opens
/// /proc/<pid>/ns/{user,net} once "ready" appears, and those descriptors are
/// what keep the namespaces alive, so this process may exit immediately after.
/// With `--listen PORT --send-fd N` it first sends a listener on 127.0.0.1:PORT,
/// made in the new network, over the inherited Unix socket N.
fn hold_netns(args: &[String]) -> ! {
    let listen = listen_args(args);
    let (uid, gid) = (getuid(), getgid());
    if let Err(e) = unshare(CloneFlags::CLONE_NEWUSER | CloneFlags::CLONE_NEWNET) {
        die(format!("session network: unshare failed: {e}"));
    }
    fs::write("/proc/self/setgroups", "deny").ok();
    if let Err(e) = fs::write("/proc/self/uid_map", format!("{uid} {uid} 1\n"))
        .and_then(|()| fs::write("/proc/self/gid_map", format!("{gid} {gid} 1\n")))
    {
        die(format!("session network: id map failed: {e}"));
    }
    if let Err(e) = bring_loopback_up() {
        die(format!("session network: loopback failed: {e}"));
    }
    if let Some((port, channel)) = listen {
        if let Err(e) = send_listener(port, channel) {
            die(format!(
                "session network: listener on 127.0.0.1:{port}: {e}"
            ));
        }
    }
    println!("ready");
    if io::stdout().flush().is_err() {
        die("session network: could not report readiness");
    }
    let mut sink = String::new();
    let _ = io::stdin().lock().read_line(&mut sink);
    std::process::exit(0);
}

/// `--listen PORT --send-fd N`, both or neither.
fn listen_args(args: &[String]) -> Option<(u16, OwnedFd)> {
    let port = args.iter().position(|a| a == "--listen").map(|i| {
        args.get(i + 1)
            .and_then(|n| n.parse::<u16>().ok())
            .unwrap_or_else(|| die("--listen needs a port number"))
    });
    match (port, fd_arg(args, "--send-fd")) {
        (Some(port), Some(fd)) => Some((port, unsafe { OwnedFd::from_raw_fd(fd) })),
        (None, None) => None,
        _ => die("--listen and --send-fd go together"),
    }
}

/// Listen on 127.0.0.1:`port` and send the socket over `channel`; both close on return.
/// The socket is close-on-exec, as std makes every socket.
fn send_listener(port: u16, channel: OwnedFd) -> io::Result<()> {
    let listener = TcpListener::bind((Ipv4Addr::LOCALHOST, port))?;
    fdpass::send(channel.as_raw_fd(), &[listener.as_raw_fd()])
}

fn fd_arg(args: &[String], name: &str) -> Option<RawFd> {
    match args.iter().position(|a| a == name) {
        Some(i) => match args.get(i + 1).and_then(|n| n.parse::<RawFd>().ok()) {
            Some(fd) if fd > 2 => Some(fd),
            _ => die(format!("{name} needs a file descriptor number above 2")),
        },
        None => None,
    }
}

fn main() {
    // An inherited SIG_IGN would let the kernel reap every command before its exit is read.
    unsafe { libc::signal(libc::SIGCHLD, libc::SIG_DFL) };
    if let Err(e) = wait::Pidfd::open(std::process::id() as libc::pid_t) {
        die(format!(
            "pidfd_open is unavailable ({e}): the launcher waits for every command through it, \
             which needs Linux 5.3 and a seccomp profile that allows the call"
        ));
    }
    // `--policy-fd N` reads the policy from an inherited fd instead of stdin,
    // for exec mode where stdin belongs to the child (its JSON-RPC pipe).
    // Without it, the policy is the FIRST LINE of stdin -- not the whole
    // stream: in serve mode the same pipe then carries one request per line.
    let mut input = Vec::new();
    let args: Vec<String> = std::env::args().collect();
    if args.iter().any(|a| a == "--installed") {
        probe::installed().unwrap_or_else(|e| die(format!("installation: {e}")));
    }
    if args.iter().any(|a| a == "--hold-netns") {
        hold_netns(&args);
    }
    let userns_fd = fd_arg(&args, "--userns-fd");
    let netns_fd = fd_arg(&args, "--netns-fd");
    let policy_fd = fd_arg(&args, "--policy-fd");
    // `--spawn-fd N`: one end of a datagram socket pair, on which a serving launcher receives
    // the descriptors of each command to start. Close-on-exec at once: no command inherits it.
    let spawn = fd_arg(&args, "--spawn-fd").map(|fd| {
        if unsafe { libc::fcntl(fd, libc::F_SETFD, libc::FD_CLOEXEC) } != 0 {
            die(format!("--spawn-fd {fd}: {}", io::Error::last_os_error()));
        }
        unsafe { OwnedFd::from_raw_fd(fd) }
    });
    let read_ok = match policy_fd {
        // from_raw_fd owns the fd and closes it at end of scope, so the child
        // never inherits the policy channel.
        Some(fd) => {
            let file = unsafe { std::fs::File::from_raw_fd(fd) };
            io::BufReader::new(file)
                .take((session::FRAME_LIMIT + 1) as u64)
                .read_until(b'\n', &mut input)
                .is_ok()
        }
        None => io::stdin()
            .lock()
            .take((session::FRAME_LIMIT + 1) as u64)
            .read_until(b'\n', &mut input)
            .is_ok(),
    };
    if !read_ok || input.is_empty() {
        die("failed to read policy");
    }
    if input.len() > session::FRAME_LIMIT {
        die("policy frame exceeds 1048576 bytes");
    }
    let mut policy: Policy = match serde_json::from_slice(&input) {
        Ok(p) => p,
        Err(e) => die(format!("invalid policy JSON: {e}")),
    };
    if spawn.is_some() && policy.mode != "serve" {
        die("--spawn-fd needs mode = \"serve\"");
    }
    // The workspace is mounted, granted and entered at its real path: under a
    // symlinked name, a grant on its real parent shows the same tree without
    // the read-only protect binds.
    if args.iter().any(|a| a == "--installed") {
        probe::open_directory(&policy.cwd)
            .unwrap_or_else(|e| die(format!("workspace mapping directory: {e}")));
    }
    policy.cwd = match policy.cwd.canonicalize() {
        Ok(real) => real,
        Err(e) => die(format!(
            "workspace {} cannot be resolved: {e}",
            policy.cwd.display()
        )),
    };
    if matches!(policy.isolation.as_str(), "full" | "partial") {
        refuse_whole_filesystem(&policy);
    }
    // A hidden path is masked under its real name as well as the given one:
    // every mount sits at a real path, where a name through a symlink is absent.
    let real_hidden: Vec<PathBuf> = policy
        .hide_paths
        .iter()
        .filter_map(|hp| hp.canonicalize().ok())
        .filter(|real| !policy.hide_paths.contains(real))
        .collect();
    policy.hide_paths.extend(real_hidden);
    // A grant bound at its spelled name shows its resolved tree there: a
    // hidden path inside that tree is masked under the spelled name too.
    let aliased: Vec<PathBuf> = policy
        .hide_paths
        .iter()
        .flat_map(|hp| {
            policy.grant_sources.iter().filter_map(move |(name, real)| {
                let rel = hp.strip_prefix(real).ok()?;
                Some(if rel.as_os_str().is_empty() {
                    name.clone()
                } else {
                    name.join(rel)
                })
            })
        })
        .filter(|alias| !policy.hide_paths.contains(alias))
        .collect();
    policy.hide_paths.extend(aliased);

    if !matches!(policy.network.as_str(), "host" | "session" | "none") {
        die(format!("unknown network: {}", policy.network));
    }
    // "session" is the run's shared network, and the only way in is the pair of
    // descriptors naming its holder. Refuse rather than silently running in a
    // namespace of our own, which would look identical and be isolated.
    let join = match (policy.network.as_str(), userns_fd, netns_fd) {
        ("session", Some(u), Some(n)) => Some((u, n)),
        ("session", _, _) => die("network = session needs --userns-fd and --netns-fd"),
        _ => None,
    };
    match policy.isolation.as_str() {
        "full" => run_full(&policy, join, spawn),
        "partial" => run_partial(&policy, spawn),
        "none" => run_unconfined(&policy, spawn),
        other => die(format!("unknown sandbox isolation: {other}")),
    }
}

/// Refuse a jail whose workspace or a write grant is `/`: under `partial` every
/// folder of the host would be writable.
fn refuse_whole_filesystem(policy: &Policy) {
    let root = Path::new("/");
    if policy.cwd == root {
        die("workspace / is the whole filesystem; a jail needs a folder below it");
    }
    for grant in &policy.extra_rw_paths {
        let source = policy.grant_source(grant);
        if source.canonicalize().is_ok_and(|real| real == root) {
            die(format!(
                "write grant {} is the whole filesystem; grant the folders a command writes",
                grant.display()
            ));
        }
    }
}

fn run_full(policy: &Policy, join: Option<(RawFd, RawFd)>, spawn: Option<OwnedFd>) -> ! {
    if let Err(e) = setup_namespaces(&policy.network, join) {
        die(format!("namespace setup failed: {e}"));
    }
    // After unshare(CLONE_NEWPID), the parent process itself remains in the OLD
    // pid namespace — only its children, forked after the unshare, enter the new
    // pid namespace. Anything that requires being inside the new pid ns (most
    // notably mounting a fresh /proc) must therefore happen in a forked child.
    let launcher_pid = std::process::id() as libc::pid_t;
    match unsafe { fork() } {
        Ok(ForkResult::Parent { child }) => match waitpid(child, None) {
            Ok(WaitStatus::Exited(_, code)) => std::process::exit(code),
            Ok(WaitStatus::Signaled(_, sig, _)) => std::process::exit(128 + sig as i32),
            Ok(other) => die(format!("unexpected wait status: {other:?}")),
            Err(e) => die(format!("waitpid failed: {e}")),
        },
        Ok(ForkResult::Child) => {
            // This process is PID 1 of the new pid namespace: when it dies the
            // kernel kills everything in the namespace. Tying it to the
            // launcher completes the chain (agent6 -> launcher -> here ->
            // every jailed process), so a SIGKILLed agent6 cannot strand a
            // running command. The fork race (launcher dead before the prctl
            // lands = no signal ever) cannot be closed with getppid: inside
            // the fresh pid namespace it reads 0 whether the launcher lives
            // or died. The inherited host /proc is still mounted here
            // (setup_rootfs runs below), so consult it; if /proc itself is
            // absent there is nothing to consult and the tie stands alone.
            unsafe {
                if libc::prctl(libc::PR_SET_PDEATHSIG, libc::SIGKILL, 0, 0, 0) != 0 {
                    die(format!(
                        "PR_SET_PDEATHSIG failed: {}",
                        io::Error::last_os_error()
                    ));
                }
            }
            let launcher_proc = format!("/proc/{launcher_pid}");
            if Path::new("/proc/self").exists() && !Path::new(&launcher_proc).exists() {
                die("launcher died before the death-signal tie landed");
            }
            if let Err(e) = setup_rootfs(policy) {
                die(format!("rootfs setup failed: {e}"));
            }
            let ruleset = Some(
                landlock_full(policy).unwrap_or_else(|e| die(format!("landlock failed: {e}"))),
            );
            // The PID namespace hides every outside process, so signals need no scope.
            if policy.network == "host" {
                if let Err(e) = scope_to_jail(Scope::AbstractUnixSocket.into()) {
                    die(format!("landlock scope failed: {e}"));
                }
            }
            if let Err(e) = apply_seccomp() {
                die(format!("seccomp failed: {e}"));
            }
            if let Err(e) = hide_from_children() {
                die(format!("PR_SET_DUMPABLE failed: {e}"));
            }
            if policy.mode == "serve" {
                session::serve(&policy.cwd, ruleset, false, spawn);
            }
            if let Err(e) = jobs::restrict(&ruleset, false) {
                die(format!("landlock failed: {e}"));
            }
            // A one-shot launcher never hands a command back (its spec sets
            // no check-in), so there is no pid to carry out of here.
            let outcome = if policy.mode == "exec" {
                run_child_exec(&policy.child_spec(), &policy.cwd)
            } else {
                run_child(
                    &policy.child_spec(),
                    &policy.cwd,
                    None,
                    None,
                    Streams::Captured(&capture::Capture::new(None)),
                    false,
                )
                .and_then(|answer| session::write_answer(&answer))
            };
            if let Err(e) = outcome {
                die(format!("child execution failed: {e}"));
            }
            std::process::exit(0);
        }
        Err(e) => die(format!("fork failed: {e}")),
    }
}

fn run_unconfined(policy: &Policy, spawn: Option<OwnedFd>) -> ! {
    // `isolation = "none"`: the operator's explicit opt-out, or a host with no
    // confinement mechanism at all. NOTHING here confines the child -- no
    // namespaces, no Landlock, no seccomp -- so this branch must stay reachable
    // ONLY for the literal string "none" (the match above is the whole gate).
    //
    // The launcher runs anyway so that output capture, the check-in and the
    // background lifecycle have ONE implementation at every isolation level
    // rather than one per level plus a Python copy. It costs the invariant that
    // "the launcher ran" implied "confinement was applied", so the warning
    // below is loud and the Python side surfaces it as `jail.degraded`.
    // The memory rlimit is not confinement and is not disabled here: a
    // configured memory_limit_mib still applies per request on every transport.
    eprintln!(
        "[agent6-jail] WARNING: running UNCONFINED (isolation = \"none\"): no namespaces, \
         no Landlock, no seccomp. Commands run with this process's own access."
    );
    let _ = io::stderr().flush();
    // Still worth doing without a sandbox: in serve mode the launcher answers
    // every request on its stdout, and a command that opened /proc/<pid>/fd/1
    // could write a result line the agent reads as its own.
    if let Err(e) = hide_from_children() {
        die(format!("PR_SET_DUMPABLE failed: {e}"));
    }
    if policy.mode == "serve" {
        session::serve(&policy.cwd, None, false, spawn);
    }
    // A one-shot launcher never hands a command back (its spec sets no
    // check-in), so there is no pid to carry out of here.
    let outcome = if policy.mode == "exec" {
        run_child_exec(&policy.child_spec(), &policy.cwd)
    } else {
        run_child(
            &policy.child_spec(),
            &policy.cwd,
            None,
            None,
            Streams::Captured(&capture::Capture::new(None)),
            false,
        )
        .and_then(|answer| session::write_answer(&answer))
    };
    if let Err(e) = outcome {
        die(format!("child execution failed: {e}"));
    }
    std::process::exit(0);
}

fn run_partial(policy: &Policy, spawn: Option<OwnedFd>) -> ! {
    // No namespaces, no pivot_root. Landlock confines the FS; seccomp +
    // NO_NEW_PRIVS bound the syscall surface; we still operate on the real cwd
    // and inherit the original /proc, /tmp, network namespace from the parent.
    // This is the isolation level that runs under default-seccomp Docker where
    // CLONE_NEWUSER is blocked.
    let ruleset =
        Some(landlock_partial(policy).unwrap_or_else(|e| die(format!("landlock failed: {e}"))));
    // No PID namespace: one scope, before the first thread, keeps every job's signals in the jail.
    if let Err(e) = scope_to_jail(Scope::AbstractUnixSocket | Scope::Signal) {
        die(format!("landlock scope failed: {e}"));
    }
    if let Err(e) = apply_seccomp() {
        die(format!("seccomp failed: {e}"));
    }
    if let Err(e) = hide_from_children() {
        die(format!("PR_SET_DUMPABLE failed: {e}"));
    }
    if policy.mode == "serve" {
        session::serve(&policy.cwd, ruleset, true, spawn);
    }
    if let Err(e) = jobs::restrict(&ruleset, true) {
        die(format!("landlock failed: {e}"));
    }
    // A one-shot launcher never hands a command back (its spec sets no
    // check-in), so there is no pid to carry out of here.
    let outcome = if policy.mode == "exec" {
        run_child_exec(&policy.child_spec(), &policy.cwd)
    } else {
        run_child(
            &policy.child_spec(),
            &policy.cwd,
            None,
            None,
            Streams::Captured(&capture::Capture::new(None)),
            false,
        )
        .and_then(|answer| session::write_answer(&answer))
    };
    if let Err(e) = outcome {
        die(format!("child execution failed: {e}"));
    }
    std::process::exit(0);
}

/// Set IFF_UP on `lo` in the CURRENT network namespace.
fn bring_loopback_up() -> io::Result<()> {
    // SIOCSIFFLAGS on a datagram socket: no netlink dependency, and this runs
    // before seccomp is installed.
    let sock = unsafe { libc::socket(libc::AF_INET, libc::SOCK_DGRAM, 0) };
    if sock < 0 {
        return Err(io::Error::last_os_error());
    }
    let mut req: libc::ifreq = unsafe { std::mem::zeroed() };
    for (i, b) in b"lo".iter().enumerate() {
        req.ifr_name[i] = *b as libc::c_char;
    }
    req.ifr_ifru.ifru_flags = (libc::IFF_UP | libc::IFF_RUNNING) as libc::c_short;
    // The ioctl request type differs by arch (u64 on x86_64, i32 on aarch64),
    // and the release wheels build both.
    let rc = unsafe { libc::ioctl(sock, libc::SIOCSIFFLAGS as _, &req) };
    unsafe { libc::close(sock) };
    if rc < 0 {
        return Err(io::Error::last_os_error());
    }
    Ok(())
}

/// Enter the run's session network: its user namespace first, because
/// setns(CLONE_NEWNET) needs CAP_SYS_ADMIN in the namespace that OWNS the
/// target netns, and an unprivileged joiner only has that inside it. The
/// caller therefore does NOT create a user namespace of its own; it holds every
/// capability in the one it joined, which is what the mounts below need.
fn join_network(userns_fd: RawFd, netns_fd: RawFd) -> io::Result<()> {
    for (fd, kind) in [
        (userns_fd, CloneFlags::CLONE_NEWUSER),
        (netns_fd, CloneFlags::CLONE_NEWNET),
    ] {
        // from_raw_fd owns it: the child never inherits a handle to a namespace
        // it could re-enter after we drop privileges.
        let file = unsafe { std::fs::File::from_raw_fd(fd) };
        setns(&file, kind).map_err(io_err)?;
    }
    Ok(())
}

/// Name the jail's own UTS namespace. Unsharing one inherits the host's
/// hostname, so `uname -n` read the operator's machine (on a cloud box, its
/// project too) out to every jailed command and into the transcript. Not a
/// boundary: a jail that cannot rename itself still runs, and says so.
fn name_the_uts_namespace() {
    if let Err(e) = nix::unistd::sethostname("agent6") {
        eprintln!(
            "[agent6-jail] warning: sethostname failed ({e}); jailed commands read the host's \
             own hostname"
        );
    }
}

fn setup_namespaces(network: &str, join: Option<(RawFd, RawFd)>) -> io::Result<()> {
    let uid = getuid();
    let gid = getgid();

    if let Some((userns_fd, netns_fd)) = join {
        join_network(userns_fd, netns_fd)?;
        // Everything else is still this child's alone; `lo` is already up in
        // the network we joined, and the user namespace is already mapped.
        unshare(
            CloneFlags::CLONE_NEWNS
                | CloneFlags::CLONE_NEWPID
                | CloneFlags::CLONE_NEWIPC
                | CloneFlags::CLONE_NEWUTS,
        )
        .map_err(io_err)?;
        name_the_uts_namespace();
        return make_mounts_private();
    }

    let mut flags = CloneFlags::CLONE_NEWUSER
        | CloneFlags::CLONE_NEWNS
        | CloneFlags::CLONE_NEWPID
        | CloneFlags::CLONE_NEWIPC
        | CloneFlags::CLONE_NEWUTS;
    if network != "host" {
        flags |= CloneFlags::CLONE_NEWNET;
    }
    unshare(flags).map_err(io_err)?;

    // Map the current uid/gid to themselves in the new user namespace. The
    // namespace grants its creator every capability over what it owns (the
    // mounts, the loopback ioctl) whatever the map says; what the map decides
    // is the uid a command reads. Kept real rather than 0: a command reading
    // as root restores archive owners (`tar`), refuses to run (`npm`) or warns
    // (`pip`), and with one uid mapped every chown to another fails EINVAL.
    // Written BEFORE touching the new netns: until then this process is the
    // overflow uid there, which inside a container costs the loopback ioctl
    // its permission (EACCES under `docker --security-opt seccomp=unconfined`).
    fs::write("/proc/self/setgroups", "deny").ok();
    fs::write("/proc/self/uid_map", format!("{uid} {uid} 1\n"))
        .map_err(|e| io::Error::other(format!("uid_map: {e}")))?;
    fs::write("/proc/self/gid_map", format!("{gid} {gid} 1\n"))
        .map_err(|e| io::Error::other(format!("gid_map: {e}")))?;
    name_the_uts_namespace();

    if network != "host" {
        // An empty netns has `lo` DOWN, so nothing inside can reach even
        // itself. Loopback in a namespace with no other interface and no route
        // out reaches nothing beyond that namespace, so this changes what the
        // jail's own commands can talk to, never what they can leave to.
        bring_loopback_up()?;
    }

    make_mounts_private()
}

/// Stop our mount changes propagating back to the host's mount tree.
fn make_mounts_private() -> io::Result<()> {
    mount(
        Some(""),
        "/",
        Some(""),
        MsFlags::MS_REC | MsFlags::MS_PRIVATE,
        Some(""),
    )
    .map_err(io_err)?;
    Ok(())
}

/// The host dirs setup_rootfs bind-mounts read-only into the rootfs. Extra-path
/// grants check against this: a ro grant under one is already visible, and an
/// rw grant under one cannot be honored (the covering bind is read-only).
const SYSTEM_BINDS: [&str; 6] = [
    "/usr",
    "/bin",
    "/sbin",
    "/lib",
    "/lib64",
    "/etc/alternatives",
];

fn under_system_bind(p: &Path) -> bool {
    SYSTEM_BINDS.iter().any(|s| p.starts_with(s))
}

/// Mount flags a bind remount must repeat: the kernel refuses (EPERM) a
/// remount that would CLEAR nosuid/nodev/noexec/atime flags the bind
/// inherited from its source filesystem (e.g. a host /tmp mounted
/// nosuid,nodev), so read them off the mounted dst and carry them over.
fn carried_mount_flags(dst: &Path) -> MsFlags {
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

fn read_mounts() -> io::Result<BTreeSet<PathBuf>> {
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
fn submounts(mounts: &BTreeSet<PathBuf>, source: &Path, dst: &Path) -> Vec<PathBuf> {
    use std::ops::Bound::{Excluded, Unbounded};
    mounts
        .range::<Path, _>((Excluded(source), Unbounded))
        .map_while(|mp| mp.strip_prefix(source).ok())
        .map(|relative| dst.join(relative))
        .collect()
}

fn floor_submounts(dst: &Path, flags: MsFlags) -> io::Result<()> {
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
fn remount_submounts(dst: &Path, flags: MsFlags, paths: Vec<PathBuf>) -> io::Result<()> {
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
const RO_FLOOR: MsFlags = MsFlags::MS_RDONLY
    .union(MsFlags::MS_NOSUID)
    .union(MsFlags::MS_NODEV);
/// The floor alone, for the binds that are writable by design.
const RW_FLOOR: MsFlags = MsFlags::MS_NOSUID.union(MsFlags::MS_NODEV);

/// Make the directory the jail's root is built in: a fresh one in /tmp, mode
/// 0700, under a name mkdtemp picks. Another local user can take a fixed name
/// in the sticky /tmp first, and every `full` launch of this user then fails.
fn make_stage() -> io::Result<PathBuf> {
    use std::os::unix::ffi::OsStrExt;
    let mut template = *b"/tmp/agent6-jail-root-XXXXXX\0";
    if unsafe { libc::mkdtemp(template.as_mut_ptr().cast()) }.is_null() {
        return Err(io::Error::other(format!(
            "cannot create the jail root directory in /tmp: {} (`full` isolation needs a \
             /tmp this user can write)",
            io::Error::last_os_error()
        )));
    }
    // Resolved: after the pivot the directory is reached under /.old_root,
    // where a symlinked /tmp would point into the jail.
    Path::new(OsStr::from_bytes(&template[..template.len() - 1])).canonicalize()
}

/// Mount the jail's root at `new_root` inside `stage`, and in it everything
/// the policy shows.
fn build_rootfs(policy: &Policy, stage: &Path, new_root: &Path) -> io::Result<()> {
    // The namespace is private. Snapshot grant sources before the unbindable
    // stage exists: a recursive bind of /tmp skips that whole subtree.
    let sources = if policy.extra_ro_paths.is_empty() && policy.extra_rw_paths.is_empty() {
        BTreeSet::new()
    } else {
        read_mounts()?
    };
    // Unbindable: a recursive bind skips the stage and all under it. The bind
    // of a workspace or grant that contains /tmp would otherwise carry a copy
    // of the root as built so far. The copy keeps the stage's directory busy,
    // and a writable bind's floor remounts the read-only binds in it writable.
    mount(
        Some("tmpfs"),
        stage,
        Some("tmpfs"),
        MsFlags::MS_NOSUID | MsFlags::MS_NODEV,
        Some(""),
    )
    .map_err(io_err)?;
    mount(Some(""), stage, Some(""), MsFlags::MS_UNBINDABLE, Some("")).map_err(io_err)?;
    fs::create_dir(new_root)?;
    // Make new_root a mount point (pivot_root requirement).
    // The floor here too. The /dev nodes bound underneath keep their own flags
    // (a bind's options are its own), so they stay usable.
    mount(
        Some(new_root),
        new_root,
        Some("tmpfs"),
        MsFlags::MS_NOSUID | MsFlags::MS_NODEV,
        Some("size=64m"),
    )
    .map_err(io_err)?;

    for dir in ["proc", "tmp", "dev", "etc", "home", "root"] {
        fs::create_dir_all(new_root.join(dir))?;
    }
    // Read-only bind mounts for system dirs.
    for src in SYSTEM_BINDS {
        if Path::new(src).exists() {
            let dst = new_root.join(src.trim_start_matches('/'));
            fs::create_dir_all(&dst)?;
            mount(
                Some(Path::new(src)),
                &dst,
                Some(""),
                MsFlags::MS_BIND | MsFlags::MS_REC,
                Some(""),
            )
            .map_err(io_err)?;
            // Remount read-only, with the same nosuid/nodev floor every other
            // bind here carries: these are the mounts most likely to HOLD a
            // setuid binary or a device node, so leaving them out made the
            // "unconditional floor" the comments claim conditional.
            mount(
                Some(""),
                &dst,
                Some(""),
                MsFlags::MS_BIND | MsFlags::MS_REMOUNT | RO_FLOOR | carried_mount_flags(&dst),
                Some(""),
            )
            .map_err(io_err)?;
            floor_submounts(&dst, RO_FLOOR)?;
        }
    }
    // /tmp -> tmpfs. The default HOME lives here (/tmp/agent6-home, so
    // toolchain caches have a writable root), and go's build cache alone needs
    // several hundred MB for stdlib artifacts -- at 64m `go test` died ENOSPC
    // and models burned budgets fighting the sandbox. 1g is a hard ceiling on
    // RAM-backed pages, not an allocation; a run that needs none uses none.
    // nosuid/nodev, the floor the binds carry. NOT noexec: HOME lives here, so
    // toolchains legitimately place and run helpers under it, and a child that
    // can already execute from the workspace gains nothing from being stopped
    // here -- that would be theatre, at the cost of real builds.
    mount(
        Some(""),
        &new_root.join("tmp"),
        Some("tmpfs"),
        MsFlags::MS_NOSUID | MsFlags::MS_NODEV,
        Some("size=1g"),
    )
    .map_err(io_err)?;
    // The default HOME itself: a missing home breaks `cd ~` and `git config
    // --global` before any cache dir gets created under it. A persistent HOME
    // ([sandbox].home = "cache") arrives as an extra_rw_paths bind instead.
    fs::create_dir_all(new_root.join("tmp/agent6-home")).map_err(io_err)?;
    // Operator tool dirs (uv etc.) at their REAL locations, RO. After /tmp so a dir
    // that happens to live under it is not shadowed by the fresh tmpfs. Best-effort:
    // a dir that fails to mount just leaves that tool unreachable rather than aborting
    // the run; dispatch only passes dirs OUTSIDE the system mounts above.
    for src in &policy.tool_paths {
        if !src.exists() {
            continue;
        }
        let dst = new_root.join(src.strip_prefix("/").unwrap_or(src));
        if fs::create_dir_all(&dst).is_err() {
            continue;
        }
        if mount(
            Some(src.as_path()),
            &dst,
            Some(""),
            MsFlags::MS_BIND | MsFlags::MS_REC,
            Some(""),
        )
        .is_err()
        {
            continue;
        }
        // Best-effort means UNREACHABLE, never writable: if the read-only
        // remount fails the bind is already up, so drop it rather than leave the
        // operator's tool dir writable from inside the jail (a jailed command
        // could then rewrite a binary that later runs on the HOST). A submount
        // that cannot be secured leaves the same hole, so it drops the bind too.
        if mount(
            Some(""),
            &dst,
            Some(""),
            MsFlags::MS_BIND | MsFlags::MS_REMOUNT | RO_FLOOR | carried_mount_flags(&dst),
            Some(""),
        )
        .is_err()
            || floor_submounts(&dst, RO_FLOOR).is_err()
        {
            // If it can be neither made read-only nor dropped, the invariant
            // cannot hold: refuse the run rather than proceed with a writable
            // host tool dir inside the jail.
            umount2(&dst, MntFlags::MNT_DETACH).map_err(io_err)?;
        }
    }
    // /proc — bind from host /proc (it's still our PID namespace's view from outside,
    // but inside the new pid ns we'll mount a fresh one below).
    fs::create_dir_all(new_root.join("proc"))?;
    // /dev minimal — just /dev/null /dev/zero /dev/urandom etc.
    // /dev/tty is intentionally OMITTED: child commands inherit pipes (not a
    // tty) and giving them access to the controlling terminal would let a
    // misbehaving (or LLM-orchestrated) child write escape sequences that
    // affect the agent's host terminal.
    for dev in ["null", "zero", "urandom", "random", "full"] {
        let src = PathBuf::from(format!("/dev/{dev}"));
        if !src.exists() {
            continue;
        }
        let dst = new_root.join(format!("dev/{dev}"));
        fs::File::create(&dst)?;
        mount(
            Some(src.as_path()),
            &dst,
            Some(""),
            MsFlags::MS_BIND,
            Some(""),
        )
        .map_err(io_err)?;
    }
    // Operator-granted device nodes ([sandbox].extra_device_paths): bound
    // exactly like the builtin five above (plain bind, no nodev floor -- the
    // floor exists to stop a node smuggled through a PATH grant; these ARE
    // the operator's explicit node grant). The node must be a character or
    // block device on the host: anything else refuses loudly rather than
    // widening by surprise.
    for src in &policy.extra_device_paths {
        let meta = fs::symlink_metadata(src).map_err(|e| {
            io::Error::other(format!(
                "extra_device path {} is not present on the host: {e}",
                src.display()
            ))
        })?;
        let ft = meta.file_type();
        if !(ft.is_char_device() || ft.is_block_device()) {
            return Err(io::Error::other(format!(
                "extra_device path {} is not a character or block device",
                src.display()
            )));
        }
        let dst = new_root.join(src.strip_prefix("/").unwrap_or(src));
        fs::create_dir_all(dst.parent().unwrap_or(Path::new("/")))?;
        fs::File::create(&dst)?;
        mount(
            Some(src.as_path()),
            &dst,
            Some(""),
            MsFlags::MS_BIND,
            Some(""),
        )
        .map_err(io_err)?;
    }
    // /dev/shm: a private tmpfs, like /tmp. POSIX shared memory is ordinary
    // for real toolchains -- a headless chromium aborts outright without it --
    // and it exposes nothing, being this mount namespace's own.
    let shm = new_root.join("dev/shm");
    fs::create_dir_all(&shm)?;
    mount(
        Some("tmpfs"),
        &shm,
        Some("tmpfs"),
        MsFlags::MS_NOSUID | MsFlags::MS_NODEV,
        Some("mode=1777"),
    )
    .map_err(io_err)?;
    // /dev/pts: a private devpts instance, so a jailed command can allocate a
    // pseudo-terminal (pexpect, `script`, a TUI's own tests). `newinstance` holds
    // only the ptys opened in here, and /dev/ptmx points at this instance's node:
    // the host's terminals are not mounted, so none can be opened or written to.
    let pts = new_root.join("dev/pts");
    fs::create_dir_all(&pts)?;
    mount(
        Some("devpts"),
        &pts,
        Some("devpts"),
        MsFlags::MS_NOSUID | MsFlags::MS_NOEXEC,
        Some("newinstance,ptmxmode=0666,mode=0620"),
    )
    .map_err(io_err)?;
    std::os::unix::fs::symlink("pts/ptmx", new_root.join("dev/ptmx"))?;
    // Grants outside the workspace first: the workspace bind below lands on
    // top of a grant that contains it, and stays writable under a read grant.
    bind_grants(policy, new_root, &sources, false)?;
    // Bind the cwd RW, at its REAL path. Every mount in this root is at the
    // path it has outside -- tool dirs, operator grants, and the workspace
    // alike -- so a path means the same thing on both sides of the boundary.
    // A remapped /workspace made an absolute host path (the one the model
    // sees, the one an MCP server is configured with, the one in a server's
    // own argv) fail with ENOENT inside, and made every hidden path need
    // masking twice: once at its real location and once through the alias.
    let cwd_in = new_root.join(policy.cwd.strip_prefix("/").unwrap_or(&policy.cwd));
    fs::create_dir_all(&cwd_in)?;
    mount(
        Some(policy.cwd.as_path()),
        &cwd_in,
        Some(""),
        MsFlags::MS_BIND | MsFlags::MS_REC,
        Some(""),
    )
    .map_err(io_err)?;
    // nosuid/nodev on the workspace, the same unconditional floor the protect
    // and RO binds carry. A bind mount cannot set these in one step, so this is
    // a second remount. nosuid makes the jail ignore a setid bit it finds here;
    // keeping the bit off the HOST inode is the seccomp mode rule's job (see
    // apply_seccomp), and docs/security.md names the openat2 create path it
    // cannot filter.
    mount(
        None::<&Path>,
        &cwd_in,
        Some(""),
        MsFlags::MS_BIND | MsFlags::MS_REMOUNT | RW_FLOOR | carried_mount_flags(&cwd_in),
        Some(""),
    )
    .map_err(io_err)?;
    // A workspace that CONTAINS a mount (a vendored tree on its own filesystem,
    // a bind) carried it in with the recursive bind above; the floor is the
    // whole point there too.
    floor_submounts(&cwd_in, RW_FLOOR)?;
    // Grants inside the workspace, on top of it.
    bind_grants(policy, new_root, &sources, true)?;
    // Re-bind each protect path RO, after every grant bind: a grant at or
    // above a protect path would cover a bind made before it. Subdirs
    // and individual files are both supported; non-existent entries are
    // skipped silently so a project without (e.g.) a `.git` dir is not
    // a fatal config error.
    for src in &policy.extra_protect_paths {
        // Canonicalize so a symlink at .git/ can't trick us into bind-mounting
        // a target outside cwd into the jail. If the path doesn't exist yet,
        // canonicalize fails — skip it (the protect-path is a no-op anyway).
        let canon_src = match src.canonicalize() {
            Ok(p) => p,
            Err(_) => continue,
        };
        // Reject paths outside cwd defensively (Python side filters them too,
        // but the launcher is its own trust boundary).
        let rel = match canon_src.strip_prefix(&policy.cwd) {
            Ok(r) => r,
            Err(_) => {
                eprintln!(
                    "agent6-jail: skipping protect_path {} (canonical {} not under cwd {})",
                    src.display(),
                    canon_src.display(),
                    policy.cwd.display(),
                );
                continue;
            }
        };
        let target = cwd_in.join(rel);
        // Ensure the mount point exists inside our new rootfs (it should,
        // via the cwd bind, but be defensive for first-run-on-fresh-repo).
        if canon_src.is_dir() {
            fs::create_dir_all(&target)?;
        } else if let Some(parent) = target.parent() {
            fs::create_dir_all(parent)?;
            if !target.exists() {
                fs::File::create(&target)?;
            }
        }
        // Bind the canonical host path onto the target inside the new rootfs,
        // then remount read-only. Binding from the host path (rather than
        // self-binding inside the new mount) avoids EPERM on kernels that
        // refuse re-binding paths already covered by a recursive parent
        // bind in a user namespace. RECURSIVE: a plain bind of a subtree
        // holding a locked child mount (`.git/objects` on its own bind) is
        // EINVAL in a user namespace, and the nested mount's content stays
        // visible rather than covered by an empty directory.
        mount(
            Some(canon_src.as_path()),
            &target,
            Some(""),
            MsFlags::MS_BIND | MsFlags::MS_REC,
            Some(""),
        )
        .map_err(|e| {
            io::Error::other(format!(
                "protect bind {} -> {}: {e}",
                canon_src.display(),
                target.display()
            ))
        })?;
        mount(
            Some(""),
            &target,
            Some(""),
            // MS_NOSUID | MS_NODEV are an unconditional floor (secure-by-default
            // even if the statvfs in carried_mount_flags fails). carried_mount_flags
            // adds the source's OTHER locked flags (noexec, the atime family): in
            // a user namespace the copied source mount's flags are locked, and a
            // remount that tries to CLEAR one is refused EPERM — so a workspace on
            // a noexec filesystem (a common CIS hardening for /home) failed every
            // jailed command under the default `full` + protect_git config. Its
            // two sibling remounts (tool_paths, extra_ro_paths) already carry it;
            // this one was missed.
            MsFlags::MS_BIND | MsFlags::MS_REMOUNT | RO_FLOOR | carried_mount_flags(&target),
            Some(""),
        )
        .map_err(|e| io::Error::other(format!("protect remount-ro {}: {e}", target.display())))?;
        // The recursive bind carries a mount nested below this protect path with
        // its own flags, and a remount does not recurse: floor each one.
        floor_submounts(&target, RO_FLOOR)?;
    }

    mask_hidden_paths(policy, new_root, &sources)
}

/// Build the jail's root in a directory of its own, pivot into it, and remove
/// the directory.
fn setup_rootfs(policy: &Policy) -> io::Result<()> {
    let stage = make_stage()?;
    let new_root = stage.join("root");
    let pivoted = build_rootfs(policy, &stage, &new_root).and_then(|()| {
        let put_old = new_root.join(".old_root");
        fs::create_dir_all(&put_old)?;
        pivot_root(&new_root, &put_old).map_err(io_err)
    });
    // The stage has served, pivoted or failed. After a pivot the host's tree,
    // the stage in it, is under /.old_root.
    let host_stage = match pivoted {
        Ok(()) => Path::new("/.old_root").join(stage.strip_prefix("/").unwrap_or(&stage)),
        Err(_) => stage.clone(),
    };
    // Not mounted when the build failed at the stage's own mount.
    let _ = umount2(&host_stage, MntFlags::MNT_DETACH);
    if let Err(e) = fs::remove_dir(&host_stage) {
        eprintln!(
            "[agent6-jail] warning: could not remove {}: {e}",
            stage.display()
        );
    }
    pivoted?;
    chdir("/").map_err(io_err)?;

    // We are in the forked child (called from main after fork), which IS in the
    // new PID namespace. Mount a fresh /proc so the child sees only its own
    // PID namespace. ORDER MATTERS: this must happen while /.old_root is still
    // attached -- the kernel permits a userns proc mount only when the mount
    // namespace already contains a fully-visible proc instance, and the host's
    // /.old_root/proc is that instance. Mounting after the detach fails EPERM
    // ("mount too revealing" rule) and left /proc EMPTY, which breaks any tool
    // that reads /proc/self (observed: go cannot resolve GOROOT via
    // /proc/self/exe). If the kernel still refuses, log and continue with an
    // empty /proc; we deliberately do NOT bind-mount the host /proc as a
    // fallback because that would expose every host PID and /proc/sys tunable.
    let proc_target = Path::new("/proc");
    if let Err(e) = mount(
        Some("proc"),
        proc_target,
        Some("proc"),
        MsFlags::MS_NOSUID | MsFlags::MS_NODEV | MsFlags::MS_NOEXEC,
        Some(""),
    ) {
        // Naming the cost, not just the cause: an empty /proc is safe (never the
        // outer one, which would leak processes across the PID namespace) but
        // the dynamic loader resolves $ORIGIN through /proc/self/exe, so a
        // relocatable toolchain -- a downloaded python, node or conda -- fails
        // to start with "cannot open shared object file" and nothing to link it
        // to this. Measured inside rootless podman, which refuses the mount
        // because its own /proc is partly masked.
        eprintln!(
            "[agent6-jail] warning: fresh /proc mount failed ({e}); /proc will be empty inside \
             the jail, so binaries that find their libraries relative to themselves ($ORIGIN) \
             will not start"
        );
    }

    umount2(Path::new("/.old_root"), MntFlags::MNT_DETACH).map_err(io_err)?;
    fs::remove_dir("/.old_root").ok();

    chdir(&policy.cwd).map_err(io_err)?;
    Ok(())
}

/// Bind the operator's extra grants at their own paths: the ones at or below
/// the workspace when `inside_cwd`, the others when not. The others are bound
/// before the workspace and these after it, so a grant that contains the
/// workspace sits under it and a grant inside it sits on top.
///
/// A granted toolchain works via its own absolute paths and shebangs. A grant
/// whose source is absent from the host is skipped.
fn bind_grants(
    policy: &Policy,
    new_root: &Path,
    sources: &BTreeSet<PathBuf>,
    inside_cwd: bool,
) -> io::Result<()> {
    let wanted = |grant: &&PathBuf| grant.starts_with(&policy.cwd) == inside_cwd;
    for grant in policy.extra_ro_paths.iter().filter(wanted) {
        // Under a system bind the grant is already visible read+exec.
        if !policy.grant_source(grant).exists() || under_system_bind(grant) {
            continue;
        }
        bind_grant(grant, policy.grant_source(grant), new_root, sources, true)?;
    }
    for grant in policy.extra_rw_paths.iter().filter(wanted) {
        if !policy.grant_source(grant).exists() {
            continue;
        }
        // The covering system mount is read-only: refuse rather than mount a
        // write grant no write reaches.
        if under_system_bind(grant) {
            return Err(io::Error::other(format!(
                "write grant {} sits under a read-only system mount",
                grant.display()
            )));
        }
        bind_grant(grant, policy.grant_source(grant), new_root, sources, false)?;
    }
    Ok(())
}

/// Why a grant at `path` cannot be bound, whatever it holds. Checked before
/// the bind because the bind itself succeeds: the root covers every mount made
/// so far and fails a later step, and `/dev` under the nodev floor opens no
/// device, which fails every command instead of the launch.
fn unbindable_grant(path: &Path) -> Option<&'static str> {
    if path == Path::new("/") {
        Some(
            "the root directory cannot be granted: bound over the jail's own root it would \
             replace every mount the sandbox is made of. Grant the directories a command needs.",
        )
    } else if path == Path::new("/dev") {
        Some(
            "/dev cannot be granted: bound over the jail's device nodes it opens none of them, \
             and no command could start. Name a device in sandbox.extra_device_paths.",
        )
    } else {
        None
    }
}

/// Bind `source` at the grant's own path under `new_root`, with the read-only
/// or the writable floor on its top mount and on every mount nested in it.
///
/// The floor matters most on a writable grant: without the remount a setuid
/// binary or device node placed in it keeps those bits inside the jail.
/// Every failure names the grant, the step and the OS error: the operator
/// listed the path, and a bare errno does not say which one.
fn bind_grant(
    grant: &Path,
    source: &Path,
    new_root: &Path,
    sources: &BTreeSet<PathBuf>,
    read_only: bool,
) -> io::Result<()> {
    let kind = if read_only { "read" } else { "write" };
    let from = if source == grant {
        String::new()
    } else {
        format!(" (bound from {})", source.display())
    };
    let named = |what: &dyn std::fmt::Display| {
        io::Error::other(format!("{kind} grant {}{from}: {what}", grant.display()))
    };
    if let Some(why) = unbindable_grant(grant) {
        return Err(named(&why));
    }
    let dst = new_root.join(grant.strip_prefix("/").unwrap_or(grant));
    // An earlier bind may already hold the name: the same grant listed twice,
    // or one inside a granted directory. That entry is the mount point, and
    // this bind lands over it; creating it again would write through the
    // earlier mount.
    match fs::symlink_metadata(&dst) {
        // A mount through a link lands where the link points, which the
        // earlier bind decides. The name already shows the link, so a read
        // grant adds nothing; a write grant cannot be honored.
        Ok(meta) if meta.file_type().is_symlink() => {
            if read_only {
                return Ok(());
            }
            return Err(named(
                &"a symbolic link is already at its mount point, inside an earlier grant, \
                  and no mount goes through a link. Grant the link's target.",
            ));
        }
        Ok(_) => {}
        Err(_) => fs::create_dir_all(dst.parent().unwrap_or(Path::new("/")))
            .and_then(|()| {
                if source.is_dir() {
                    fs::create_dir_all(&dst)
                } else {
                    fs::File::create(&dst).map(drop)
                }
            })
            .map_err(|e| named(&format_args!("mount point: {e}")))?,
    }
    // mountinfo names resolved paths. Bind the same source we look up so
    // a symlinked component cannot silently drop the nested floors.
    let source = source
        .canonicalize()
        .map_err(|e| named(&format_args!("bind: {e}")))?;
    mount(
        Some(source.as_path()),
        &dst,
        Some(""),
        MsFlags::MS_BIND | MsFlags::MS_REC,
        Some(""),
    )
    .map_err(|e| named(&format_args!("bind: {e}")))?;
    let floor = if read_only { RO_FLOOR } else { RW_FLOOR };
    mount(
        Some(""),
        &dst,
        Some(""),
        MsFlags::MS_BIND | MsFlags::MS_REMOUNT | floor | carried_mount_flags(&dst),
        Some(""),
    )
    .map_err(|e| named(&format_args!("remount: {e}")))?;
    let target = dst.canonicalize().map_err(|e| named(&e))?;
    remount_submounts(&target, floor, submounts(sources, &source, &target)).map_err(|e| named(&e))
}

/// Mask the policy's hidden paths out of the assembled root: an empty RO
/// tmpfs over a dir, a RO bind of one empty file over a file, so a read
/// returns nothing and a write fails. Runs after every bind so
/// no grant (workspace, extras, tools) exposes a hidden path from above --
/// mount order means the mask always wins. Policy grants BENEATH a hidden
/// root are then re-bound through the mask at their REAL path (the contract
/// every grant already has): default-deny with the policy's own explicit
/// holes, e.g. a machine's data dir under the state dir. Masks stay
/// writable until the re-binds land, then remount read-only (non-recursive,
/// so a re-bound RW hole keeps its writability).
fn mask_hidden_paths(
    policy: &Policy,
    new_root: &Path,
    sources: &BTreeSet<PathBuf>,
) -> io::Result<()> {
    let mut masked_dirs: Vec<PathBuf> = Vec::new();
    // The one empty file every hidden file is masked with, in the jail's own
    // root tmpfs. Unlinked once the masks are bound: the mounts keep it, and
    // no path is left to write it through.
    let empty = new_root.join(".agent6-hidden-file");
    let mut empty_made = false;
    // One target per hidden path: every mount is at its real location, so
    // there is no second door to close.
    for hp in &policy.hide_paths {
        let dst = new_root.join(hp.strip_prefix("/").unwrap_or(hp));
        // Not in the assembled view: nothing mounted it, already invisible.
        let meta = match fs::symlink_metadata(&dst) {
            Ok(m) => m,
            Err(_) => continue,
        };
        if meta.is_dir() {
            mount(
                Some("tmpfs"),
                &dst,
                Some("tmpfs"),
                MsFlags::MS_NOSUID | MsFlags::MS_NODEV | MsFlags::MS_NOEXEC,
                Some("mode=0755"),
            )
            .map_err(|e| io::Error::other(format!("mask {}: {e}", dst.display())))?;
            masked_dirs.push(dst);
        } else {
            if !empty_made {
                File::create(&empty)?;
                empty_made = true;
            }
            mount(
                Some(empty.as_path()),
                &dst,
                Some(""),
                MsFlags::MS_BIND,
                Some(""),
            )
            .map_err(|e| io::Error::other(format!("mask {}: {e}", dst.display())))?;
            mount(
                Some(""),
                &dst,
                Some(""),
                MsFlags::MS_BIND
                    | MsFlags::MS_REMOUNT
                    | RO_FLOOR
                    | MsFlags::MS_NOEXEC
                    | carried_mount_flags(&dst),
                Some(""),
            )
            .map_err(|e| io::Error::other(format!("mask remount-ro {}: {e}", dst.display())))?;
        }
    }
    if empty_made {
        fs::remove_file(&empty)?;
    }
    // Re-open the policy's own grants beneath hidden roots. Failures are LOUD:
    // the policy promised these paths, and a mask must not silently eat one.
    for (src, ro) in policy
        .extra_rw_paths
        .iter()
        .map(|p| (p, false))
        .chain(policy.extra_ro_paths.iter().map(|p| (p, true)))
    {
        if !policy
            .hide_paths
            .iter()
            .any(|hp| src.starts_with(hp) && src != hp)
        {
            continue;
        }
        if !policy.grant_source(src).exists() {
            continue;
        }
        bind_grant(src, policy.grant_source(src), new_root, sources, ro)?;
    }
    for dst in &masked_dirs {
        // Plain (non-bind, non-recursive) remount: the tmpfs itself goes RO
        // while a re-bound grant mounted inside keeps its own flags.
        mount(
            Some(""),
            dst.as_path(),
            Some(""),
            MsFlags::MS_REMOUNT
                | MsFlags::MS_RDONLY
                | MsFlags::MS_NOSUID
                | MsFlags::MS_NODEV
                | MsFlags::MS_NOEXEC,
            Some(""),
        )
        .map_err(|e| io::Error::other(format!("mask remount-ro {}: {e}", dst.display())))?;
    }
    Ok(())
}

/// The Landlock access sets both isolation levels build their rules from.
struct LandlockSets {
    /// Every right the ruleset restricts: the full ABI::V3 set. A right left
    /// out here is not restricted at all, so it is never narrower than `all`.
    handled: BitFlags<AccessFs>,
    /// The writable grant (cwd, /tmp, extra_rw_paths): everything but the
    /// creation of device nodes, which no rule grants.
    all: BitFlags<AccessFs>,
    /// Read plus execute (`from_read` carries Execute): the system paths and
    /// operator tool dirs a spawned binary runs from, and the read half of
    /// the device and protected-path grants.
    read: BitFlags<AccessFs>,
    /// Read without execute, for /proc.
    read_noexec: BitFlags<AccessFs>,
}

fn landlock_sets() -> LandlockSets {
    let handled = AccessFs::from_all(ABI::V3);
    let read = AccessFs::from_read(ABI::V3);
    LandlockSets {
        handled,
        all: handled & !AccessFs::MakeChar & !AccessFs::MakeBlock,
        read,
        read_noexec: read & !AccessFs::Execute,
    }
}

fn landlock_full(policy: &Policy) -> io::Result<RulesetCreated> {
    // `full` runs in the pivoted rootfs, where the workspace and the private /tmp
    // are writable and the system dirs are read-only binds.
    // ABI::V3 (not V1/V2): V2 added LANDLOCK_ACCESS_FS_REFER, without which
    // every cross-directory rename/hardlink fails EXDEV -- that breaks `cargo`
    // (hardlinks build artifacts between target/ subdirs), `mv` across dirs, and
    // similar tools even inside fully-writable paths. V3 added
    // LANDLOCK_ACCESS_FS_TRUNCATE, which MUST be handled: Landlock leaves any
    // right the ruleset does not handle unrestricted, so a V2 handled set never
    // checks truncate(2)/ftruncate(2) and a jailed child could zero any file it
    // can name outside its write grants (the run state dir, ~/.ssh) with no
    // write access at all. Granting these on rw paths only lets the child act
    // within hierarchies it can already write; the crate's best-effort mode
    // drops TRUNCATE (and REFER) on kernels too old to know them, matching
    // sandbox/landlock.py, which masks the same bit below its ABI.
    // MakeChar/MakeBlock are HANDLED and granted by no rule: a right the ruleset
    // handles and never grants is denied, while an unhandled one is left
    // unrestricted by the kernel. Device-node creation is denied here by
    // Landlock, by the user namespace (the child holds no CAP_MKNOD in the
    // initial one) and by the seccomp mode rule below.
    let sets = landlock_sets();
    let ruleset = Ruleset::default()
        .handle_access(sets.handled)
        .map_err(|e| io::Error::other(format!("handle_access: {e}")))?;
    let ruleset = ruleset
        .create()
        .map_err(|e| io::Error::other(format!("create ruleset: {e}")))?;
    let mut ruleset = ruleset;
    // Only mounted paths and their synthetic parents exist in the pivoted root.
    // ReadDir lists those names without granting file reads, execution or writes.
    let root = PathFd::new("/").map_err(io_err)?;
    ruleset = ruleset
        .add_rule(PathBeneath::new(root, AccessFs::ReadDir))
        .map_err(|e| io::Error::other(format!("rule root listing: {e}")))?;
    if let Ok(fd) = PathFd::new(policy.cwd.as_path()) {
        ruleset = ruleset
            .add_rule(PathBeneath::new(fd, sets.all))
            .map_err(|e| io::Error::other(format!("rule cwd: {e}")))?;
    }
    // /tmp is a fresh private tmpfs in this jail's own mount namespace (mounted
    // in setup_rootfs), discarded when the jail exits. Grant it RW so toolchain
    // caches that key off $HOME or TMPDIR work (go-build, cargo, pip/uv); the
    // tmpfs is isolated, so RW here cannot reach the host. Mirrors the partial
    // isolation level, which already grants /tmp RW.
    // /dev/shm is the same deal: this jail's own tmpfs, and POSIX shared memory
    // is ordinary for real toolchains (a headless chromium aborts without it).
    // Mounting it without granting it would have been a mount that does nothing.
    for writable in ["/tmp", "/dev/shm"] {
        if let Ok(fd) = PathFd::new(writable) {
            ruleset = ruleset
                .add_rule(PathBeneath::new(fd, sets.all))
                .map_err(|e| io::Error::other(format!("rule {writable}: {e}")))?;
        }
    }
    // /proc is the jail's OWN freshly-mounted procfs (private PID namespace,
    // see setup_rootfs), so reading it reveals only jail-local processes and
    // read-only kernel views -- the same exposure every container runtime
    // grants. Read WITHOUT execute. Without this rule every /proc read dies
    // EACCES and toolchains fail in confusing ways: go resolves GOROOT via
    // /proc/self/exe (observed: go 1.26 "cannot find GOROOT", the model then
    // rewrites verify.sh to fight the sandbox), python reads /proc/cpuinfo,
    // ps needs the listing.
    if let Ok(fd) = PathFd::new("/proc") {
        ruleset = ruleset
            .add_rule(PathBeneath::new(fd, sets.read_noexec))
            .map_err(|e| io::Error::other(format!("rule /proc: {e}")))?;
    }
    for ro in ["/usr", "/bin", "/sbin", "/lib", "/lib64", "/etc", "/dev"] {
        if let Ok(fd) = PathFd::new(ro) {
            ruleset = ruleset
                .add_rule(PathBeneath::new(fd, sets.read))
                .map_err(|e| io::Error::other(format!("rule {ro}: {e}")))?;
        }
    }
    // The jail's own devpts (setup_rootfs): the pty master opens through /dev/ptmx, a
    // symlink into it, and the slaves beneath it open read-write. Only this instance
    // is reachable: the host's /dev/pts is not mounted in the jail.
    if let Ok(fd) = PathFd::new("/dev/pts") {
        ruleset = ruleset
            .add_rule(PathBeneath::new(
                fd,
                AccessFs::ReadFile | AccessFs::WriteFile,
            ))
            .map_err(|e| io::Error::other(format!("rule /dev/pts: {e}")))?;
    }
    // Operator tool dirs (mounted at real locations in setup_rootfs): read+exec.
    for tp in &policy.tool_paths {
        if let Ok(fd) = PathFd::new(tp) {
            ruleset = ruleset
                .add_rule(PathBeneath::new(fd, sets.read))
                .map_err(|e| io::Error::other(format!("rule tool: {e}")))?;
        }
    }
    // Grant WriteFile on the harmless sink devices. /dev/null and /dev/full
    // are bind-mounted from the host (see setup_rootfs) and pytest's logging
    // plugin opens /dev/null O_WRONLY|O_APPEND when log_file is configured,
    // which would otherwise EACCES under the /dev read-only rule above and
    // surface as INTERNALERROR. WriteFile on these specific inodes does not
    // grant create/symlink/unlink and cannot be used to escape the jail.
    for dev in ["null", "zero", "full"] {
        let p = format!("/dev/{dev}");
        if let Ok(fd) = PathFd::new(&p) {
            ruleset = ruleset
                .add_rule(PathBeneath::new(fd, AccessFs::WriteFile))
                .map_err(|e| io::Error::other(format!("rule {p}: {e}")))?;
        }
    }
    // Operator-granted device nodes: read+write on the node itself, so an
    // open(O_RDWR) succeeds; WriteFile on a device inode grants no
    // create/unlink and ioctl is outside Landlock's file scope.
    for dev in &policy.extra_device_paths {
        if let Ok(fd) = PathFd::new(dev) {
            ruleset = ruleset
                .add_rule(PathBeneath::new(fd, sets.read | AccessFs::WriteFile))
                .map_err(|e| io::Error::other(format!("rule dev {}: {e}", dev.display())))?;
        }
    }
    // Extra paths are bind-mounted by setup_rootfs at their REAL locations.
    // Without a matching Landlock rule the child would get EACCES on them
    // despite the mount, so grant the access here too. Paths that didn't
    // exist on the host were skipped at mount time, so PathFd::new simply
    // fails and is ignored; a ro grant under a system bind got no mount of
    // its own, but the rule on the real path applies to the covering bind's
    // content just the same.
    for ro in &policy.extra_ro_paths {
        if let Ok(fd) = PathFd::new(ro) {
            ruleset = ruleset
                .add_rule(PathBeneath::new(fd, sets.read))
                .map_err(|e| io::Error::other(format!("rule ro {}: {e}", ro.display())))?;
        }
    }
    for rw in &policy.extra_rw_paths {
        if let Ok(fd) = PathFd::new(rw) {
            ruleset = ruleset
                .add_rule(PathBeneath::new(fd, sets.all))
                .map_err(|e| io::Error::other(format!("rule rw {}: {e}", rw.display())))?;
        }
    }
    Ok(ruleset)
}

/// Grant recursive RW under `dir` on everything EXCEPT the protect paths,
/// descending only into the directories that actually contain one.
///
/// Comparing each entry to the protect set by equality let a protect path
/// NESTED below an entry (a machine bundle at `ops/deploy.asm.toml`, whose
/// top-level entry is `ops/`) be covered by that ancestor's recursive grant, so
/// the jailed child could rewrite the machine's own spec and scripts. Landlock
/// rules combine permissively, so an ancestor grant always wins -- the sibling
/// `rw_paths` loop refuses such an ancestor outright for this reason. Here the
/// carve-out is kept precise instead: descending grants the siblings normally
/// and leaves only the protected leaf ungranted, which matches `full`, where
/// each protect path is re-bound read-only at its real nested location.
fn grant_rw_carved(
    mut ruleset: RulesetCreated,
    dir: &Path,
    protect_set: &std::collections::HashSet<PathBuf>,
    canon_cwd: &Path,
    access_all: BitFlags<AccessFs>,
) -> io::Result<RulesetCreated> {
    let entries = match fs::read_dir(dir) {
        Ok(it) => it,
        Err(e) => {
            // Fail CLOSED, don't fail the launch: a directory we cannot
            // enumerate simply gets no RW grants for its children (they stay
            // read-only), matching the skip-and-warn of the outside-cwd path
            // below. Propagating the error made one unreadable directory
            // anywhere below cwd abort every jailed command.
            eprintln!(
                "agent6-jail: partial: no rw grants under {} (read_dir: {e})",
                dir.display()
            );
            return Ok(ruleset);
        }
    };
    for entry in entries.flatten() {
        let p = entry.path();
        let canon = p.canonicalize().unwrap_or_else(|_| p.clone());
        // Skip an entry that IS a protect path, or (via a symlink) resolves AT
        // OR BELOW one. `PathFd::new` follows symlinks and Landlock attaches to
        // the resolved inode, so granting RW on such an entry would make the
        // protected file writable by its own direct path -- the exact bypass a
        // `ops/link -> scripts/step.py` symlink gave. `starts_with` covers the
        // protect path itself (equality) and the descendant case; the ANCESTOR
        // direction -- this entry CONTAINS a protect path -- is the descent
        // below. `contains(&p)` keeps the pre-canonicalize form for an entry
        // that could not be canonicalized.
        if protect_set.contains(&p) || protect_set.iter().any(|prot| canon.starts_with(prot)) {
            continue;
        }
        // A top-level symlink whose real target escapes cwd would otherwise
        // get a recursive RW rule on that outside inode (PathFd::new follows
        // symlinks; Landlock attaches to the resolved inode), letting the
        // child write outside the workspace and defeating cwd confinement
        // under partial. Skip any entry that does not resolve
        // inside cwd. Mirrors the strip_prefix(cwd) check in setup_rootfs.
        if !canon.starts_with(canon_cwd) {
            eprintln!(
                "agent6-jail: partial: skipping rw grant on {} (resolves outside cwd to {})",
                p.display(),
                canon.display()
            );
            continue;
        }
        // The skip above dropped every entry at or below a protect path, so a
        // hit here means this directory CONTAINS a protect path (is an ancestor
        // of one) -- descend and grant its non-protected children.
        if canon.is_dir() && protect_set.iter().any(|prot| prot.starts_with(&canon)) {
            ruleset = grant_rw_carved(ruleset, &p, protect_set, canon_cwd, access_all)?;
            continue;
        }
        if let Ok(fd) = PathFd::new(&p) {
            ruleset = ruleset
                .add_rule(PathBeneath::new(fd, access_all))
                .map_err(|e| io::Error::other(format!("rule rw {}: {e}", p.display())))?;
        }
    }
    Ok(ruleset)
}

fn landlock_partial(policy: &Policy) -> io::Result<RulesetCreated> {
    // `partial` runs in the real filesystem. We protect the host by
    // listing exactly the paths the child may read or write — its own cwd
    // (read+write), the extra_rw_paths, /tmp (write), and the system dirs
    // (read+execute only).
    // V3 handled set (TRUNCATE included): see landlock_full for why
    // handling truncate matters. It matters more here -- `partial` has no
    // mount-namespace RO binds to fall back on, so Landlock is the only thing
    // standing between a jailed child and truncating files outside its grants.
    // Device nodes: MakeChar/MakeBlock handled and granted nowhere, so Landlock
    // denies their creation (see landlock_full). It matters most HERE:
    // `partial` has no user namespace, so under sudo the child is real root
    // with no MS_NODEV bind, and this, the seccomp mode rule below and
    // drop_capabilities are the locks left.
    let sets = landlock_sets();
    // `partial` shares the host's network namespace, so the Landlock scope (ABI 6)
    // is all that keeps a jailed command off a host daemon's abstract unix socket;
    // best-effort, so an older kernel enforces no scope and the Python side warns.
    let ruleset = Ruleset::default()
        .handle_access(sets.handled)
        .map_err(|e| io::Error::other(format!("handle_access: {e}")))?
        .create()
        .map_err(|e| io::Error::other(format!("create ruleset: {e}")))?;
    let mut ruleset = ruleset;

    // protect_paths: in `partial` we cannot do a bind-remount-RO (no mount
    // namespace). Instead, we DON'T grant RW on cwd as a whole. We grant R
    // on cwd recursively (so .git etc. stay readable), then enumerate
    // cwd's top-level entries and grant RW only to the ones that are not
    // in the protect set. Landlock rules are purely additive within a
    // single ruleset, so if no rule grants W on a path, writes to it are
    // denied — that's what gives us the read-only carve-out.
    //
    // Limitation (deliberate, secure side of the tradeoff): a directory the
    // walk had to DESCEND into because it CONTAINS a protect path gets RW rules
    // on its non-protected children but NOT on the directory itself, so
    // creating/unlinking a NEW entry directly in it is denied (overwriting an
    // existing child still works). Granting the dir its own create/remove
    // rights would, under Landlock's recursive rules, also grant them over the
    // protected subtree -- reopening a delete-then-recreate bypass of the
    // protected file -- so we keep it denied. A machine writing an output
    // beside its bundle therefore fails on `partial` but works on `full` (which
    // re-binds each protect path RO instead of carving). Same for new
    // top-level entries at the root of cwd.
    let has_protect = !policy.extra_protect_paths.is_empty();
    let protect_set: std::collections::HashSet<PathBuf> = policy
        .extra_protect_paths
        .iter()
        .filter_map(|p| p.canonicalize().ok().or_else(|| Some(p.clone())))
        .collect();

    if has_protect {
        // R on cwd recursively, so protected paths remain readable.
        if let Ok(fd) = PathFd::new(&policy.cwd) {
            ruleset = ruleset
                .add_rule(PathBeneath::new(fd, sets.read))
                .map_err(|e| {
                    io::Error::other(format!("rule r cwd {}: {e}", policy.cwd.display()))
                })?;
        }
        // RW only on non-protected top-level entries.
        ruleset = grant_rw_carved(ruleset, &policy.cwd, &protect_set, &policy.cwd, sets.all)?;
    } else {
        // No protect set: original behavior, RW on cwd as a whole.
        if let Ok(fd) = PathFd::new(&policy.cwd) {
            ruleset = ruleset
                .add_rule(PathBeneath::new(fd, sets.all))
                .map_err(|e| {
                    io::Error::other(format!("rule rw cwd {}: {e}", policy.cwd.display()))
                })?;
        }
    }

    // Read+write: /tmp and any explicitly granted rw paths. NOT /dev/shm, which
    // `full` grants: there it is the jail's own tmpfs, here it would be the
    // HOST's, shared with every other process of this user. A `partial` jail
    // cannot run a browser regardless (no /proc grant, and granting that would
    // hand a command the agent's own environ), so the compatibility it would
    // buy is not there to buy.
    let mut rw_paths: Vec<PathBuf> = vec![PathBuf::from("/tmp")];
    for p in &policy.extra_rw_paths {
        rw_paths.push(policy.grant_source(p).to_path_buf());
    }
    // Operator-granted device nodes: `partial` has no mount namespace, so the
    // grant IS this Landlock rule -- read+write on the host node (open O_RDWR;
    // ioctl on the opened fd is outside Landlock's file scope). The same
    // char/block check `full`'s rootfs applies: anything else refuses loudly.
    for dev in &policy.extra_device_paths {
        let meta = fs::symlink_metadata(dev).map_err(|e| {
            io::Error::other(format!(
                "extra_device path {} is not present on the host: {e}",
                dev.display()
            ))
        })?;
        let ft = meta.file_type();
        if !(ft.is_char_device() || ft.is_block_device()) {
            return Err(io::Error::other(format!(
                "extra_device path {} is not a character or block device",
                dev.display()
            )));
        }
        if let Ok(fd) = PathFd::new(dev) {
            ruleset = ruleset
                .add_rule(PathBeneath::new(fd, sets.read | AccessFs::WriteFile))
                .map_err(|e| io::Error::other(format!("rule dev {}: {e}", dev.display())))?;
        }
    }
    for p in &rw_paths {
        // Skip any rw_path that would shadow a protect_path: Landlock combines
        // permissively, so a blanket RW grant on an ancestor of a protected path
        // defeats the carve-out. Compare the CANONICAL rw_path (protect_set is
        // canonical too) so a symlinked rw_path resolving to a protect ancestor
        // can't slip past -- PathFd::new below follows the symlink.
        let canon_p = p.canonicalize().unwrap_or_else(|_| p.clone());
        if has_protect && protect_set.iter().any(|prot| prot.starts_with(&canon_p)) {
            eprintln!(
                "agent6-jail: partial: skipping rw grant on {} (would shadow a protect_path)",
                p.display()
            );
            continue;
        }
        if let Ok(fd) = PathFd::new(p) {
            ruleset = ruleset
                .add_rule(PathBeneath::new(fd, sets.all))
                .map_err(|e| io::Error::other(format!("rule rw {}: {e}", p.display())))?;
        }
    }

    // Read+execute: system dirs the child needs to load libraries / spawn binaries. Not
    // /dev: a rule on the directory would cover the host's /dev/shm (every process of this
    // user's shared memory), so the device nodes get rules of their own below.
    let mut ro_paths: Vec<PathBuf> = vec![
        PathBuf::from("/usr"),
        PathBuf::from("/bin"),
        PathBuf::from("/sbin"),
        PathBuf::from("/lib"),
        PathBuf::from("/lib64"),
        PathBuf::from("/etc"),
    ];
    for p in &policy.extra_ro_paths {
        ro_paths.push(policy.grant_source(p).to_path_buf());
    }
    // Operator tool dirs (uv etc.): read+exec at their real host paths (`partial`
    // runs in the real filesystem, so no bind mount is needed, only the grant).
    for p in &policy.tool_paths {
        ro_paths.push(p.clone());
    }
    for p in &ro_paths {
        if let Ok(fd) = PathFd::new(p) {
            ruleset = ruleset
                .add_rule(PathBeneath::new(fd, sets.read))
                .map_err(|e| io::Error::other(format!("rule ro {}: {e}", p.display())))?;
        }
    }
    // The device nodes a command reads: the set setup_rootfs binds, one rule each.
    for dev in ["null", "zero", "urandom", "random", "full"] {
        let p = format!("/dev/{dev}");
        if let Ok(fd) = PathFd::new(&p) {
            ruleset = ruleset
                .add_rule(PathBeneath::new(fd, AccessFs::ReadFile))
                .map_err(|e| io::Error::other(format!("rule {p}: {e}")))?;
        }
    }
    // Same sink-device carve-out as landlock_full; see comment there.
    for dev in ["null", "zero", "full"] {
        let p = format!("/dev/{dev}");
        if let Ok(fd) = PathFd::new(&p) {
            ruleset = ruleset
                .add_rule(PathBeneath::new(fd, AccessFs::WriteFile))
                .map_err(|e| io::Error::other(format!("rule {p}: {e}")))?;
        }
    }

    Ok(ruleset)
}

/// Scope `scopes` (abstract sockets, signals) to this launcher's Landlock domain and its jobs.
/// A kernel below Landlock ABI 6 enforces none.
fn scope_to_jail(scopes: BitFlags<Scope>) -> io::Result<()> {
    Ruleset::default()
        .scope(scopes)
        .map_err(io_err)?
        .create()
        .map_err(io_err)?
        .restrict_self()
        .map_err(io_err)?;
    Ok(())
}

fn apply_seccomp() -> io::Result<()> {
    // PR_SET_NO_NEW_PRIVS
    let rc = unsafe { libc::prctl(libc::PR_SET_NO_NEW_PRIVS, 1, 0, 0, 0) };
    if rc != 0 {
        return Err(io::Error::last_os_error());
    }
    let arch = if cfg!(target_arch = "x86_64") {
        TargetArch::x86_64
    } else if cfg!(target_arch = "aarch64") {
        TargetArch::aarch64
    } else {
        // Fail closed: `full` and `partial` promise a seccomp filter, and a
        // silent no-op would report isolation that was never installed. The
        // supported set is mirrored by sandbox/detect.py (auto degrades,
        // explicit refuses, both before this point on agent6's own path).
        return Err(io::Error::other(
            "no seccomp filter for this architecture (filters exist for \
             x86_64 and aarch64); set isolation = \"none\" to run without one",
        ));
    };
    // Default-allow with explicit deny of the worst offenders. We are inside
    // user-ns + landlock already; seccomp here is a third layer to block obvious
    // foot-guns: ptrace, mount, setns, unshare, kexec, bpf, perf, keyctl, etc.
    // libc (0.2.x) doesn't define SYS_kexec_file_load for the musl aarch64 target
    // even though the syscall exists there (arm64 #294), so name it explicitly —
    // otherwise the sandbox would silently stop blocking a new-kernel load on arm64.
    #[cfg(target_arch = "aarch64")]
    const SYS_KEXEC_FILE_LOAD: i64 = 294;
    #[cfg(not(target_arch = "aarch64"))]
    const SYS_KEXEC_FILE_LOAD: i64 = libc::SYS_kexec_file_load;
    let denied: &[i64] = &[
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
    let mut rules: std::collections::BTreeMap<i64, Vec<seccompiler::SeccompRule>> =
        denied.iter().map(|s| (*s, vec![])).collect();
    // Setuid/setgid bits, denied by ARGUMENT rather than by syscall: an ordinary
    // chmod is normal work, but setting S_ISUID/S_ISGID writes a bit that lands
    // on the HOST inode and outlives the jail. Under `sudo agent6 --allow-root`
    // the uid_map makes the child real root, so that bit would be a setuid-root
    // binary sitting in the operator's workspace -- local root for anyone who
    // runs it. mount nosuid does not help: it stops the JAIL honouring the bit,
    // not the host. The mode argument is a scalar, so seccomp can test it.
    // One rule per bit: rules for a syscall are OR-ed, conditions within a rule
    // are AND-ed, so a single MaskedEq(0o6000) would only catch a mode that set
    // BOTH -- `chmod 4755` sets just S_ISUID.
    // fchmodat2 (Linux 6.6+) supersedes fchmodat and takes the mode in the same
    // argument, so without it the newest kernels hand back the exact write this
    // filter exists to stop. libc 0.2.x does not define SYS_fchmodat2 for every
    // target, so name it -- 452 on both x86_64 and aarch64.
    const SYS_FCHMODAT2: i64 = 452;
    // arm64 has no bare chmod(2), only fchmod and the *at forms -- the same
    // shape as the mknod pair below, whose guard this one was missing.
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
    // The syscall, the argument carrying the mode, and for open/openat the
    // flags argument with the flag that makes that mode real.
    type SetidWrite = (i64, u8, Option<(u8, i32)>);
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
    for (syscall, mode_arg, flags) in setid_syscalls {
        for bit in [0o4000_u64, 0o2000] {
            let mut conds = vec![seccompiler::SeccompCondition::new(
                mode_arg,
                seccompiler::SeccompCmpArgLen::Dword,
                seccompiler::SeccompCmpOp::MaskedEq(bit),
                bit,
            )
            .map_err(|e| io::Error::other(format!("seccomp cond: {e}")))?];
            if let Some((flags_arg, wanted)) = flags {
                conds.push(
                    seccompiler::SeccompCondition::new(
                        flags_arg,
                        seccompiler::SeccompCmpArgLen::Dword,
                        seccompiler::SeccompCmpOp::MaskedEq(wanted as u64),
                        wanted as u64,
                    )
                    .map_err(|e| io::Error::other(format!("seccomp cond: {e}")))?,
                );
            }
            rules.entry(syscall).or_default().push(
                seccompiler::SeccompRule::new(conds)
                    .map_err(|e| io::Error::other(format!("seccomp rule: {e}")))?,
            );
        }
    }
    // Device nodes. Blocked by MODE, not outright: `mkfifo` and socket nodes go
    // through the same syscalls and builds legitimately use them. Under
    // `sudo agent6` with `partial` the child is real root with no MS_NODEV
    // bind, so a block device for the host disk in its own workspace would
    // read and write raw sectors past every path rule. `drop_capabilities`
    // takes CAP_MKNOD, Landlock denies it too (MakeChar/MakeBlock handled and
    // granted nowhere), and this rule denies the call beside them.
    // Under `full`, the user namespace denies it as well.
    // One rule per type: rules are OR-ed, conditions
    // AND-ed, so testing both types in one rule would match neither.
    // arm64 has no bare mknod(2); its mknodat carries the mode one arg later.
    #[cfg(target_arch = "aarch64")]
    let mknod_syscalls: [(i64, u8); 1] = [(libc::SYS_mknodat, 2)];
    #[cfg(not(target_arch = "aarch64"))]
    let mknod_syscalls: [(i64, u8); 2] = [(libc::SYS_mknod, 1), (libc::SYS_mknodat, 2)];
    for (syscall, mode_arg) in mknod_syscalls {
        let mut per_type = Vec::new();
        for kind in [libc::S_IFBLK as u64, libc::S_IFCHR as u64] {
            per_type.push(
                seccompiler::SeccompRule::new(vec![seccompiler::SeccompCondition::new(
                    mode_arg,
                    seccompiler::SeccompCmpArgLen::Dword,
                    seccompiler::SeccompCmpOp::MaskedEq(libc::S_IFMT as u64),
                    kind,
                )
                .map_err(|e| io::Error::other(format!("seccomp cond: {e}")))?])
                .map_err(|e| io::Error::other(format!("seccomp rule: {e}")))?,
            );
        }
        rules.entry(syscall).or_default().append(&mut per_type);
    }
    let filter = SeccompFilter::new(
        rules,
        SeccompAction::Allow,                     // default
        SeccompAction::Errno(libc::EPERM as u32), // matched (denied)
        arch,
    )
    .map_err(|e| io::Error::other(format!("seccomp build: {e}")))?;
    let program: BpfProgram = filter
        .try_into()
        .map_err(|e| io::Error::other(format!("seccomp compile: {e}")))?;
    seccompiler::apply_filter(&program)
        .map_err(|e| io::Error::other(format!("seccomp apply: {e}")))?;
    Ok(())
}

/// What executing ONE command needs, apart from the rootfs/confinement setup.
///
/// Separate from `Policy` because the setup happens once per launcher while a
/// command is a single request against it.
struct ChildSpec<'a> {
    argv: Vec<&'a OsStr>,
    env: Vec<(&'a OsStr, &'a OsStr)>,
    memory_limit_mib: u64,
    /// Wall-clock kill. <= 0 disables it: a command is bounded by the model or
    /// the operator stopping it, not by a number that cannot know whether a
    /// 20-minute build is stuck or working.
    timeout_s: f64,
    /// Hand the command back after this long; <= 0 disables hand-back.
    checkin_s: f64,
}

impl Policy {
    /// The path a grant is bound from: its resolved path when the policy
    /// carries one, else the grant itself.
    fn grant_source<'a>(&'a self, grant: &'a Path) -> &'a Path {
        self.grant_sources
            .iter()
            .find(|(name, _)| name == grant)
            .map_or(grant, |(_, real)| real)
    }

    fn child_spec(&self) -> ChildSpec<'_> {
        ChildSpec {
            argv: self.argv.iter().map(OsStr::new).collect(),
            env: self
                .env
                .iter()
                .map(|(k, v)| (OsStr::new(k), OsStr::new(v)))
                .collect(),
            memory_limit_mib: self.memory_limit_mib,
            timeout_s: self.timeout_s,
            // A one-shot launcher exits with its command, so there would be
            // nobody left to poll a handed-back one.
            checkin_s: 0.0,
        }
    }
}

/// The child's argv, env, cwd and process group -- everything except how its
/// stdio is wired. Shared so a served/one-shot command and an exec-mode
/// long-lived server are launched identically; a second spelling here is how
/// one of them would quietly stop getting a hardening.
///
/// PR_SET_PDEATHSIG(SIGKILL) ties the direct child to its owning launcher.
fn build_command(spec: &ChildSpec<'_>, cwd: &Path) -> Command {
    let mut cmd = Command::new(spec.argv[0]);
    cmd.args(&spec.argv[1..]);
    cmd.env_clear();
    for (k, v) in &spec.env {
        cmd.env(k, v);
    }
    // Minimal PATH so basic tools work inside the jail; the policy may extend it so
    // operator-installed tools outside /usr/bin (e.g. /usr/local/bin, ~/.local/bin)
    // resolve. Policy env is operator-side input.
    if !spec.env.iter().any(|(k, _)| *k == "PATH") {
        cmd.env("PATH", "/usr/bin:/bin");
    }
    // HOME default; the policy may override it (e.g. a writable /tmp path so
    // toolchain caches like go-build work). Policy env is operator-side input.
    if !spec.env.iter().any(|(k, _)| *k == "HOME") {
        cmd.env("HOME", "/home");
    }
    cmd.current_dir(cwd);
    // One-shot teardown and interactive terminal control use the child's process group.
    cmd.process_group(0);
    {
        // Between our fork and the prctl the parent can die, leaving the child
        // re-parented and the signal never delivered: re-check the parent and
        // refuse to exec a command nobody owns. getppid/prctl are async-signal
        // -safe (pre_exec contract), and prctl is not in the seccomp denylist
        // (PR_SET_DUMPABLE already runs behind the same filter).
        let parent = std::process::id() as libc::pid_t;
        unsafe {
            cmd.pre_exec(move || {
                if libc::prctl(libc::PR_SET_PDEATHSIG, libc::SIGKILL, 0, 0, 0) != 0 {
                    return Err(io::Error::last_os_error());
                }
                if libc::getppid() != parent {
                    return Err(io::Error::other(
                        "parent died before the death-signal tie landed",
                    ));
                }
                Ok(())
            });
        }
    }
    cmd
}

/// Capability drop + the optional RLIMIT_DATA cap, in the child before exec.
fn apply_child_limits(cmd: &mut Command, memory_limit_mib: u64) {
    let mem_bytes: libc::rlim_t = if memory_limit_mib > 0 {
        (memory_limit_mib as libc::rlim_t).saturating_mul(1024 * 1024)
    } else {
        0
    };
    unsafe {
        cmd.pre_exec(move || {
            drop_capabilities()?;
            if mem_bytes == 0 {
                return Ok(());
            }
            // Clamp to the inherited hard limit: lowering is always
            // permitted, and if the operator's shell already set a
            // stricter hard cap the stricter value wins (never EPERM).
            let mut cur = libc::rlimit {
                rlim_cur: 0,
                rlim_max: 0,
            };
            if libc::getrlimit(libc::RLIMIT_DATA, &mut cur) != 0 {
                return Err(io::Error::last_os_error());
            }
            let cap = mem_bytes.min(cur.rlim_max);
            let lim = libc::rlimit {
                rlim_cur: cap,
                rlim_max: cap,
            };
            if libc::setrlimit(libc::RLIMIT_DATA, &lim) != 0 {
                return Err(io::Error::last_os_error());
            }
            Ok(())
        });
    }
}

/// `mode = "exec"`: run a LONG-LIVED child on our own stdio and exit with its
/// status. For a process agent6 talks to rather than collects -- an MCP server
/// needs its JSON-RPC pipe for the whole session, which the capture path
/// (pipes drained into a JSON result) cannot provide.
///
/// No timeout: the pipe closing is the lifetime. We stay alive as the child's
/// parent (PID 1 of its namespace under `full`) so it is reaped and so the
/// namespace outlives no one.
///
/// A command a signal ended exits 128 plus the signal, as a shell reports it.
fn run_child_exec(spec: &ChildSpec<'_>, cwd: &Path) -> io::Result<()> {
    if spec.argv.is_empty() {
        return Err(io::Error::new(io::ErrorKind::InvalidInput, "empty argv"));
    }
    let mut cmd = build_command(spec, cwd);
    apply_child_limits(&mut cmd, spec.memory_limit_mib);
    // Inherited, not piped: these three fds are the caller's pipe to the
    // server. fork/exec does not touch the fd table, so the JSON-RPC stream
    // survives the namespaces, the pivoted root, Landlock and seccomp.
    cmd.stdin(Stdio::inherit());
    cmd.stdout(Stdio::inherit());
    cmd.stderr(Stdio::inherit());
    let on_terminal = unsafe { libc::isatty(0) } == 1;
    if on_terminal {
        take_terminal_foreground(&mut cmd);
    }
    let child = cmd.spawn()?;
    let pid = Pid::from_raw(child.id() as i32); // == pgid, since process_group(0)
    let wait_flags = on_terminal.then_some(WaitPidFlag::WUNTRACED);
    loop {
        match waitpid(pid, wait_flags) {
            // On a terminal only. The command's parent is this launcher, in
            // the same session, so the terminal's stop signals do stop it,
            // and a command run directly has no shell to resume it: undo the
            // stop. A shell's own jobs stop and resume under the shell.
            //
            // The foreground first, as a shell's `fg` does: a command whose
            // child took the terminal and died is in a background group, and
            // resumed there it stops again at its next read. SIGTTOU is
            // ignored around the call because this launcher is in a
            // background group itself; a terminal that is not the session's
            // controlling terminal answers ENOTTY and is left alone.
            Ok(WaitStatus::Stopped(..)) => unsafe {
                let old = libc::signal(libc::SIGTTOU, libc::SIG_IGN);
                libc::tcsetpgrp(0, pid.as_raw());
                libc::signal(libc::SIGTTOU, old);
                libc::killpg(pid.as_raw(), libc::SIGCONT);
            },
            Ok(status) => {
                if let Some(code) = wait_code(status) {
                    std::process::exit(code);
                }
            }
            Err(nix::errno::Errno::EINTR) => {}
            Err(e) => return Err(io_err(e)),
        }
    }
}

/// Make the command's process group the foreground group of the terminal on
/// stdin, in the child before exec, so a shell never starts in the background.
///
/// `build_command` puts the command in a group of its own, a background group
/// of this session's controlling terminal: its first read from that terminal
/// would stop it, and the terminal's signals (Ctrl-C, Ctrl-Z) would reach the
/// launcher. A terminal that is not this session's controlling terminal has
/// no foreground to take (ENOTTY), and the command starts as it is.
fn take_terminal_foreground(cmd: &mut Command) {
    unsafe {
        cmd.pre_exec(|| {
            // A background group that changes the foreground group is sent
            // SIGTTOU unless it ignores it. signal, tcsetpgrp and getpid are
            // async-signal-safe (pre_exec contract).
            let old = libc::signal(libc::SIGTTOU, libc::SIG_IGN);
            let rc = libc::tcsetpgrp(0, libc::getpid());
            let err = io::Error::last_os_error();
            libc::signal(libc::SIGTTOU, old);
            if rc != 0 && err.raw_os_error() != Some(libc::ENOTTY) {
                return Err(err);
            }
            Ok(())
        });
    }
}

/// A request's seconds as a `Duration`, refused before any start when past its range.
fn request_duration(field: &str, seconds: f64) -> io::Result<Duration> {
    Duration::try_from_secs_f64(seconds.max(0.0)).map_err(|_| {
        io::Error::new(
            io::ErrorKind::InvalidInput,
            format!("{field} is out of range: {seconds:e}"),
        )
    })
}

/// Where a command's standard streams go.
enum Streams<'a> {
    /// `/dev/null` on stdin; stdout and stderr drained into the launcher's capture.
    Captured(&'a capture::Capture),
    /// The caller's stdin, stdout and stderr, given to the command as they are.
    Given([OwnedFd; 3]),
}

fn run_child(
    spec: &ChildSpec<'_>,
    cwd: &Path,
    mut channel: Option<&mut UnixStream>,
    children: Option<&mut jobs::Children>,
    streams: Streams<'_>,
    background: bool,
) -> io::Result<serde_json::Value> {
    if spec.argv.is_empty() {
        return Err(io::Error::new(io::ErrorKind::InvalidInput, "empty argv"));
    }
    let timeout = request_duration("timeout_s", spec.timeout_s)?;
    let checkin = request_duration("checkin_s", spec.checkin_s)?;

    let mut cmd = build_command(spec, cwd);
    apply_child_limits(&mut cmd, spec.memory_limit_mib);
    let captured = match streams {
        Streams::Captured(captured) => {
            cmd.stdin(Stdio::null());
            cmd.stdout(Stdio::piped());
            cmd.stderr(Stdio::piped());
            Some(captured)
        }
        Streams::Given([stdin, stdout, stderr]) => {
            cmd.stdin(stdin);
            cmd.stdout(stdout);
            cmd.stderr(stderr);
            None
        }
    };

    let mut child = cmd.spawn()?;
    // `Command` keeps given descriptors open; with no copy left here, a pipe ends with the command.
    drop(cmd);
    let child_pid = child.id() as i32; // == pgid, since process_group(0)
    let converts = spec.checkin_s > 0.0;
    let start = std::time::Instant::now();

    if let Some(captured) = captured {
        captured.drain(
            child.stdout.take().expect("stdout piped"),
            capture::Stream::Out,
        );
        captured.drain(
            child.stderr.take().expect("stderr piped"),
            capture::Stream::Err,
        );
        if background {
            captured.detach();
            return Ok(serde_json::json!({"pid": child_pid}));
        }
    }

    // Poll the direct child WITHOUT reaping it (WNOWAIT leaves the zombie), so
    // child_pid (== pgid) cannot be recycled by the kernel before we tear the
    // group down below. try_wait() would reap on exit, forcing the old
    // two-path dance (killpg-before-wait on timeout, skip-killpg on normal
    // exit) — and skipping the killpg on normal exit leaked backgrounded
    // grandchildren that held the stdout/stderr pipe open, hanging the reader
    // joins and turning a successful command into a false rc=124 timeout.
    // waitid (not waitpid): WNOWAIT is a waitid(2) flag — glibc's waitpid
    // rejects it with EINVAL. WEXITED selects exited children; WNOHANG polls.
    let child_wait = Pid::from_raw(child_pid);
    let wait_flags = WaitPidFlag::WEXITED | WaitPidFlag::WNOHANG | WaitPidFlag::WNOWAIT;
    let mut timed_out = false;
    // Readable once the child ends: between looks the loop sleeps on it, on the
    // control channel and on the next deadline. A failed open or wait leaves the
    // loop, and its error returns after the teardown below.
    let (ended, mut failure) = match wait::Pidfd::open(child_pid) {
        Ok(ended) => (Some(ended), None),
        Err(e) => (None, Some(e)),
    };
    let control_fd = channel.as_ref().map_or(-1, |c| c.as_raw_fd());
    let timeout_at = (spec.timeout_s > 0.0).then(|| start + timeout);
    let checkin_at = converts.then(|| start + checkin);
    let wake_at = timeout_at.into_iter().chain(checkin_at).min();
    // Anything but StillAlive leaves the loop: Exited/Signaled (peeked, not
    // reaped) or an unexpected wait error both proceed to the unified teardown
    // + real reap below.
    while let (Some(ended), Ok(WaitStatus::StillAlive)) =
        (&ended, waitid(Id::Pid(child_wait), wait_flags))
    {
        let control = channel
            .as_deref_mut()
            .map_or(session::Control::Continue, jobs::control);
        if control == session::Control::Terminate {
            // Held unreaped, so the pid still names this command.
            unsafe { libc::kill(child_pid, libc::SIGTERM) };
        }
        if control == session::Control::Closed || (control == session::Control::Cancel && !converts)
        {
            break;
        }
        if spec.timeout_s > 0.0 && start.elapsed() > timeout {
            timed_out = true;
            break;
        }
        let hand_back =
            converts && (start.elapsed() > checkin || control == session::Control::Cancel);
        if let (true, Some(captured)) = (hand_back, captured) {
            let answer = serde_json::json!({
                "backgrounded": true,
                "pid": child_pid,
                "stdout": captured.render(capture::Stream::Out),
                "stderr": captured.render(capture::Stream::Err),
            });
            captured.detach();
            return Ok(answer);
        }
        if let Err(e) = wait::until(&[ended.as_raw_fd(), control_fd], wake_at) {
            failure = Some(e);
            break;
        }
    }
    // A session job signals only its held child; another job can join its process group.
    // The one-shot transport keeps its process-group teardown.
    unsafe {
        if children.is_some() {
            libc::kill(child_pid, libc::SIGKILL);
        } else {
            libc::killpg(child_pid, libc::SIGKILL);
        }
    }
    // Reap the direct child before descendant cleanup so its exit code stays available.
    let status = child.wait()?;
    let survivors = match children {
        Some(children) => children.stop()?,
        None => Vec::new(),
    };
    if let Some(e) = failure {
        return Err(e);
    }
    let returncode: i32 = if timed_out {
        124
    } else {
        status
            .code()
            .unwrap_or_else(|| status.signal().map(|s| 128 + s).unwrap_or(-1))
    };
    let mut result = serde_json::json!({
        "returncode": returncode,
        "timed_out": timed_out,
        "survivors": survivors,
    });
    if let Some(captured) = captured {
        captured.finish();
        let mut stderr = captured.render(capture::Stream::Err);
        let capture_error = captured.error();
        if !capture_error.is_empty() {
            stderr.push_str(&format!("\n[agent6-jail] {capture_error}"));
        }
        if timed_out {
            stderr.push_str("\n[agent6-jail] timeout");
        }
        result["stdout"] = captured.render(capture::Stream::Out).into();
        result["stderr"] = stderr.into();
    } else {
        // A spawn's caller tells a signal from an exit code that equals 128 plus it.
        result["signal"] = serde_json::json!(status.signal());
    }
    Ok(result)
}

/// Version 3 of the capset ABI: two 32-bit words per set.
const LINUX_CAPABILITY_VERSION_3: u32 = 0x2008_0522;

#[repr(C)]
struct CapHeader {
    version: u32,
    pid: i32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct CapData {
    effective: u32,
    permitted: u32,
    inheritable: u32,
}

/// Make this process's /proc entry unreadable to the commands it runs.
///
/// The launcher answers every request on its stdout and, under `full`, is PID 1
/// of the jail's own PID namespace. A command that opens `/proc/1/fd/1` writes
/// the line the agent reads as a command result: it can hand itself an exit
/// code, and the real answer then serves the NEXT request, so a verify gate
/// reads the result of a command the model chose. Landlock does not cover it
/// (a pipe reopened through /proc/<pid>/fd is exempt) and neither does the
/// seccomp ptrace deny (reaching another /proc entry is a permission check,
/// not that syscall). With dumpable 0 the check is ptrace_may_access, which
/// demands CAP_SYS_PTRACE in this user namespace -- which every child gives up
/// in `drop_capabilities`. Both halves are needed: the command runs as the
/// launcher's own uid, which passes the same-uid check on its own.
fn hide_from_children() -> io::Result<()> {
    if unsafe { libc::prctl(libc::PR_SET_DUMPABLE, 0, 0, 0, 0) } != 0 {
        return Err(io::Error::last_os_error());
    }
    Ok(())
}

/// Drop every capability, in the child, between fork and exec.
///
/// The launcher created the jail's user namespace, so it holds a full
/// capability set over everything that namespace owns -- CAP_SYS_PTRACE over
/// itself included -- and a forked child inherits it. Nothing agent6 runs
/// needs a capability: the files it touches are owned by the command's own
/// uid. With uid 0 inside (`--allow-root`) exec would keep the bounding set as
/// the new permitted set, so the child drops everything itself.
/// Async-signal-safe: raw syscalls only.
///
/// # Safety
/// Called inside `pre_exec`, so it must not allocate or take locks.
unsafe fn drop_capabilities() -> io::Result<()> {
    // The bounding set first: what leaves it cannot be regained, file
    // capabilities included. EINVAL means we walked past this kernel's last.
    // EPERM means no CAP_SETPCAP; the bounding set stays, but the capset
    // below still clears effective/permitted/inheritable -- dropping one's
    // own sets needs no capability, so a profile that RETAINS caps without
    // CAP_SETPCAP (an elevated uid, a caps-granting container) still hands
    // the command an empty set rather than keeping CAP_SYS_PTRACE live.
    for cap in 0..=63 {
        if unsafe { libc::prctl(libc::PR_CAPBSET_DROP, cap as libc::c_ulong, 0, 0, 0) } != 0 {
            match io::Error::last_os_error().raw_os_error() {
                Some(libc::EINVAL) | Some(libc::EPERM) => break,
                _ => return Err(io::Error::last_os_error()),
            }
        }
    }
    let header = CapHeader {
        version: LINUX_CAPABILITY_VERSION_3,
        pid: 0,
    };
    let empty = [CapData {
        effective: 0,
        permitted: 0,
        inheritable: 0,
    }; 2];
    let rc = unsafe {
        libc::syscall(
            libc::SYS_capset,
            &header as *const CapHeader,
            empty.as_ptr(),
        )
    };
    if rc != 0 {
        return Err(io::Error::last_os_error());
    }
    Ok(())
}

/// The exit code a wait status carries, in the shape run_child reports it.
/// None means the child is not gone (stopped, traced), never "exited 0".
fn wait_code(status: WaitStatus) -> Option<i32> {
    match status {
        WaitStatus::Exited(_, code) => Some(code),
        WaitStatus::Signaled(_, sig, _) => Some(128 + sig as i32),
        _ => None,
    }
}

/// Whether a backgrounded command is still running, reaping it once it is not
/// so its pid cannot be recycled under a later request.
fn status_result(pid: i32) -> serde_json::Value {
    let running = serde_json::json!({"running": true, "returncode": null});
    match waitpid(Pid::from_raw(pid), Some(WaitPidFlag::WNOHANG)) {
        Ok(WaitStatus::StillAlive) => running,
        Ok(status) => match wait_code(status) {
            Some(code) => serde_json::json!({"running": false, "returncode": code}),
            None => running,
        },
        Err(e) => serde_json::json!({"running": false, "returncode": null, "error": e.to_string()}),
    }
}

/// Kill a backgrounded command's group and reap it: the answer to a stop
/// request, with the exit code when this call is the one that reaped it.
/// Idempotent. Bounded: an unkillable process must not hold the run's only
/// jail process.
fn stop_result(pid: i32) -> serde_json::Value {
    // An unreaped child cannot recycle its pid before the signal.
    let held = WaitPidFlag::WEXITED | WaitPidFlag::WNOHANG | WaitPidFlag::WNOWAIT;
    match waitid(Id::Pid(Pid::from_raw(pid)), held) {
        Ok(_) => {}
        // ECHILD: a status request already reaped it, which is the state
        // stop is asking for. Its code went out with that answer.
        Err(nix::errno::Errno::ECHILD) => {
            return serde_json::json!({"stopped": true, "returncode": null});
        }
        Err(e) => return serde_json::json!({"stopped": false, "error": e.to_string()}),
    }
    // Descendants belong to the subreaper, not to a process group another job can join.
    unsafe { libc::kill(pid, libc::SIGKILL) };
    let deadline = std::time::Instant::now() + Duration::from_secs(5);
    loop {
        match waitpid(Pid::from_raw(pid), Some(WaitPidFlag::WNOHANG)) {
            Ok(WaitStatus::StillAlive) => {}
            Ok(status) => {
                return serde_json::json!({"stopped": true, "returncode": wait_code(status)});
            }
            Err(e) => return serde_json::json!({"stopped": false, "error": e.to_string()}),
        }
        if std::time::Instant::now() >= deadline {
            return serde_json::json!({
                "stopped": false,
                "error": format!("pid {pid} did not exit within 5s of SIGKILL"),
            });
        }
        std::thread::sleep(Duration::from_millis(20));
    }
}

fn io_err<E: std::fmt::Display>(e: E) -> io::Error {
    io::Error::other(format!("{e}"))
}

#[cfg(test)]
mod tests {
    use super::*;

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

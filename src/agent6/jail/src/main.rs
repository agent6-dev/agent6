// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Eric Lesiuta
//! agent6-jail reads a bounded policy and dispatches one command or a serving session.
//! Setup failures exit with status 2 and a diagnostic on stderr.

use std::ffi::OsStr;
use std::io::{self, BufRead, Read, Write};
use std::os::fd::{AsRawFd, FromRawFd, OwnedFd, RawFd};
use std::os::unix::net::UnixStream;
use std::os::unix::process::{CommandExt, ExitStatusExt};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::time::Duration;

use nix::sys::wait::{waitid, waitpid, Id, WaitPidFlag, WaitStatus};
use nix::unistd::Pid;
use serde::Deserialize;

mod capture;
mod fdpass;
mod jobs;
#[cfg(target_os = "linux")]
mod linux;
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
    /// holder; joining needs both (see `join_network` in `linux/namespaces.rs`).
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
        #[cfg(target_os = "linux")]
        linux::namespaces::hold_netns(&args);
        #[cfg(not(target_os = "linux"))]
        die("--hold-netns requires Linux");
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
    #[cfg(not(target_os = "linux"))]
    if join.is_some() {
        die("network = session requires Linux");
    }
    match policy.isolation.as_str() {
        #[cfg(target_os = "linux")]
        "full" => linux::run_full(&policy, join, spawn),
        #[cfg(target_os = "linux")]
        "partial" => linux::run_partial(&policy, spawn),
        #[cfg(not(target_os = "linux"))]
        "full" | "partial" => die(format!("isolation = {} requires Linux", policy.isolation)),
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
    dispatch(policy, spawn, &|| Ok(()))
}

/// A session applies its filesystem restriction in each worker, never in the supervisor.
fn dispatch(policy: &Policy, spawn: Option<OwnedFd>, restrict: &dyn Fn() -> io::Result<()>) -> ! {
    #[cfg(target_os = "linux")]
    if let Err(e) = linux::process::hide_from_children() {
        die(format!("PR_SET_DUMPABLE failed: {e}"));
    }
    if policy.mode == "serve" {
        session::serve(&policy.cwd, restrict, spawn);
    }
    if let Err(e) = restrict() {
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
/// On Linux PR_SET_PDEATHSIG(SIGKILL) ties the direct child to its owning launcher.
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
    #[cfg(target_os = "linux")]
    linux::process::tie_to_parent(&mut cmd);
    cmd
}

/// Drop Linux capabilities and apply the optional RLIMIT_DATA cap before exec.
fn apply_child_limits(cmd: &mut Command, memory_limit_mib: u64) {
    let mem_bytes: libc::rlim_t = if memory_limit_mib > 0 {
        (memory_limit_mib as libc::rlim_t).saturating_mul(1024 * 1024)
    } else {
        0
    };
    unsafe {
        cmd.pre_exec(move || {
            #[cfg(target_os = "linux")]
            linux::process::drop_capabilities()?;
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

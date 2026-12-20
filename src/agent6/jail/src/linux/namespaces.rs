// SPDX-License-Identifier: Apache-2.0
//! The session network holder and the namespaces a full jail enters.

use std::fs;
use std::io::{self, BufRead, Write};
use std::net::{Ipv4Addr, TcpListener};
use std::os::fd::{AsRawFd, FromRawFd, OwnedFd, RawFd};

use nix::mount::{mount, MsFlags};
use nix::sched::{setns, unshare, CloneFlags};
use nix::unistd::{getgid, getuid};

use super::fdpass;
use crate::{die, fd_arg, io_err};

/// `--hold-netns`: create the run's session network and hold it open until
/// stdin closes. It runs no child and confines nothing -- the run opens
/// /proc/<pid>/ns/{user,net} once "ready" appears, and those descriptors are
/// what keep the namespaces alive, so this process may exit immediately after.
/// With `--listen PORT --send-fd N` it first sends a listener on 127.0.0.1:PORT,
/// made in the new network, over the inherited Unix socket N.
pub fn hold_netns(args: &[String]) -> ! {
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

pub fn setup_namespaces(network: &str, join: Option<(RawFd, RawFd)>) -> io::Result<()> {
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

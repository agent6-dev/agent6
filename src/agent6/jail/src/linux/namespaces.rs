// SPDX-License-Identifier: Apache-2.0
//! The session network holder and the namespaces a full jail enters.

use std::fs;
use std::io::{self, BufRead, Write};
use std::net::{Ipv4Addr, TcpListener};
use std::os::fd::{AsRawFd, FromRawFd, OwnedFd};

use nix::mount::{mount, MsFlags};
use nix::sched::{setns, unshare};
use nix::unistd::{getgid, getuid};

use super::fdpass;
use super::plan::{self, Network};
use crate::{die, fd_arg, io_err};

/// `--hold-netns`: create the run's session network and hold it open until
/// stdin closes. It runs no child and confines nothing -- the run opens
/// /proc/<pid>/ns/{user,net} once "ready" appears, and those descriptors are
/// what keep the namespaces alive, so this process may exit immediately after.
/// With `--listen PORT --send-fd N` it first sends a listener on 127.0.0.1:PORT,
/// made in the new network, over the inherited Unix socket N.
pub fn hold_netns(args: &[String]) -> ! {
    let listen = listen_args(args);
    let (uid, gid) = (getuid().as_raw(), getgid().as_raw());
    if let Err(e) = unshare(plan::HOLDER_FLAGS) {
        die(format!("session network: unshare failed: {e}"));
    }
    fs::write("/proc/self/setgroups", "deny").ok();
    if let Err(e) = fs::write("/proc/self/uid_map", plan::id_map(uid))
        .and_then(|()| fs::write("/proc/self/gid_map", plan::id_map(gid)))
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

pub fn setup_namespaces(network: Network) -> io::Result<()> {
    let uid = getuid().as_raw();
    let gid = getgid().as_raw();

    if let Network::Session(join) = network {
        for (fd, kind) in join {
            // Close each handle after setns so no child inherits it.
            let file = unsafe { fs::File::from_raw_fd(fd) };
            setns(&file, kind).map_err(io_err)?;
        }
    }
    unshare(network.unshare_flags()).map_err(io_err)?;

    if !matches!(network, Network::Session(_)) {
        // A container can deny the loopback ioctl while this process has the overflow uid.
        fs::write("/proc/self/setgroups", "deny").ok();
        fs::write("/proc/self/uid_map", plan::id_map(uid))
            .map_err(|e| io::Error::other(format!("uid_map: {e}")))?;
        fs::write("/proc/self/gid_map", plan::id_map(gid))
            .map_err(|e| io::Error::other(format!("gid_map: {e}")))?;
    }
    name_the_uts_namespace();

    if matches!(network, Network::Private) {
        // The holder already brought up its own loopback.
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

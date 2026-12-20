// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Eric Lesiuta
//! Pass descriptors over a Unix socket (`SCM_RIGHTS`).

use std::io;
use std::os::fd::{AsRawFd, FromRawFd, OwnedFd, RawFd};

pub fn spawn_socket(fd: RawFd) -> OwnedFd {
    if unsafe { libc::fcntl(fd, libc::F_SETFD, libc::FD_CLOEXEC) } != 0 {
        crate::die(format!("--spawn-fd {fd}: {}", io::Error::last_os_error()));
    }
    unsafe { OwnedFd::from_raw_fd(fd) }
}

/// A directory or file handed into a `full` jail could reach outside its root.
pub fn receive_spawn(socket: RawFd) -> io::Result<Option<[OwnedFd; 4]>> {
    while let Some(fds) = receive(socket, 4)? {
        let Ok(fds) = <[OwnedFd; 4]>::try_from(fds) else {
            continue;
        };
        if fds.iter().all(pipe_or_socket) {
            return Ok(Some(fds));
        }
    }
    Ok(None)
}

fn pipe_or_socket(fd: &OwnedFd) -> bool {
    let mut stat: libc::stat = unsafe { std::mem::zeroed() };
    let known = unsafe { libc::fstat(fd.as_raw_fd(), &mut stat) } == 0;
    known && matches!(stat.st_mode & libc::S_IFMT, libc::S_IFIFO | libc::S_IFSOCK)
}

/// Receive one message without waiting, and return the descriptors it carried, close-on-exec.
///
/// `None` means no message waits. The payload is read and dropped. A message with more than
/// `max` descriptors returns none: the kernel closes those past `max`, and dropping closes the rest.
fn receive(socket: RawFd, max: usize) -> io::Result<Option<Vec<OwnedFd>>> {
    let space = unsafe { libc::CMSG_SPACE((max * size_of::<RawFd>()) as u32) } as usize;
    // u64 cells keep the buffer aligned for cmsghdr.
    let mut control = vec![0u64; space.div_ceil(size_of::<u64>())];
    let mut payload = [0u8; 1];
    let mut iov = libc::iovec {
        iov_base: payload.as_mut_ptr().cast(),
        iov_len: payload.len(),
    };
    let mut msg: libc::msghdr = unsafe { std::mem::zeroed() };
    loop {
        msg.msg_iov = &mut iov;
        msg.msg_iovlen = 1;
        msg.msg_control = control.as_mut_ptr().cast();
        msg.msg_controllen = space as _;
        let flags = libc::MSG_CMSG_CLOEXEC | libc::MSG_DONTWAIT;
        if unsafe { libc::recvmsg(socket, &mut msg, flags) } >= 0 {
            break;
        }
        let e = io::Error::last_os_error();
        match e.kind() {
            io::ErrorKind::WouldBlock => return Ok(None),
            io::ErrorKind::Interrupted => continue,
            _ => return Err(e),
        }
    }
    let mut fds = Vec::new();
    unsafe {
        let mut cmsg = libc::CMSG_FIRSTHDR(&msg);
        while !cmsg.is_null() {
            if (*cmsg).cmsg_level == libc::SOL_SOCKET && (*cmsg).cmsg_type == libc::SCM_RIGHTS {
                let data = libc::CMSG_DATA(cmsg).cast::<RawFd>();
                let bytes = (*cmsg).cmsg_len as usize - libc::CMSG_LEN(0) as usize;
                for i in 0..bytes / size_of::<RawFd>() {
                    fds.push(OwnedFd::from_raw_fd(data.add(i).read_unaligned()));
                }
            }
            cmsg = libc::CMSG_NXTHDR(&msg, cmsg);
        }
    }
    if msg.msg_flags & libc::MSG_CTRUNC != 0 {
        fds.clear();
    }
    Ok(Some(fds))
}

/// Send `fds` in one message with a one-byte payload.
pub fn send(socket: RawFd, fds: &[RawFd]) -> io::Result<()> {
    let space = unsafe { libc::CMSG_SPACE(size_of_val(fds) as u32) } as usize;
    let mut control = vec![0u64; space.div_ceil(size_of::<u64>())];
    let mut payload = [0u8; 1];
    let mut iov = libc::iovec {
        iov_base: payload.as_mut_ptr().cast(),
        iov_len: payload.len(),
    };
    let mut msg: libc::msghdr = unsafe { std::mem::zeroed() };
    msg.msg_iov = &mut iov;
    msg.msg_iovlen = 1;
    msg.msg_control = control.as_mut_ptr().cast();
    msg.msg_controllen = space as _;
    unsafe {
        let cmsg = libc::CMSG_FIRSTHDR(&msg);
        (*cmsg).cmsg_level = libc::SOL_SOCKET;
        (*cmsg).cmsg_type = libc::SCM_RIGHTS;
        (*cmsg).cmsg_len = libc::CMSG_LEN(size_of_val(fds) as u32) as _;
        std::ptr::copy_nonoverlapping(fds.as_ptr(), libc::CMSG_DATA(cmsg).cast(), fds.len());
        if libc::sendmsg(socket, &msg, 0) < 0 {
            return Err(io::Error::last_os_error());
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_a_pipe_or_a_socket_is_a_spawn_stream() {
        let open = |path: &str| OwnedFd::from(std::fs::File::open(path).unwrap());
        let (socket, _) = std::os::unix::net::UnixStream::pair().unwrap();
        let mut pipe = [0; 2];
        assert_eq!(unsafe { libc::pipe(pipe.as_mut_ptr()) }, 0);
        let [read, write] = pipe.map(|fd| unsafe { OwnedFd::from_raw_fd(fd) });
        assert!(pipe_or_socket(&read) && pipe_or_socket(&write));
        assert!(pipe_or_socket(&socket.into()));
        let file = concat!(env!("CARGO_MANIFEST_DIR"), "/Cargo.toml");
        for refused in [open("/"), open(file), open("/dev/null")] {
            assert!(!pipe_or_socket(&refused));
        }
    }

    fn datagram_pair() -> (OwnedFd, OwnedFd) {
        let mut pair = [0; 2];
        let rc = unsafe { libc::socketpair(libc::AF_UNIX, libc::SOCK_DGRAM, 0, pair.as_mut_ptr()) };
        assert_eq!(rc, 0, "{}", io::Error::last_os_error());
        unsafe { (OwnedFd::from_raw_fd(pair[0]), OwnedFd::from_raw_fd(pair[1])) }
    }

    fn dev_null() -> OwnedFd {
        std::fs::File::open("/dev/null").unwrap().into()
    }

    #[test]
    fn an_empty_socket_has_no_message() {
        let (ours, _theirs) = datagram_pair();
        assert!(receive(ours.as_raw_fd(), 4).unwrap().is_none());
    }

    #[test]
    fn descriptors_arrive_close_on_exec_and_counted() {
        let (ours, theirs) = datagram_pair();
        let sent: Vec<_> = (0..3).map(|_| dev_null()).collect();
        send(
            theirs.as_raw_fd(),
            &sent.iter().map(AsRawFd::as_raw_fd).collect::<Vec<_>>(),
        )
        .unwrap();
        let got = receive(ours.as_raw_fd(), 4).unwrap().unwrap();
        assert_eq!(got.len(), 3);
        for fd in &got {
            let flags = unsafe { libc::fcntl(fd.as_raw_fd(), libc::F_GETFD) };
            assert_eq!(flags & libc::FD_CLOEXEC, libc::FD_CLOEXEC);
        }
    }

    #[test]
    fn a_message_past_the_maximum_carries_nothing() {
        let (ours, theirs) = datagram_pair();
        let sent: Vec<_> = (0..5).map(|_| dev_null()).collect();
        send(
            theirs.as_raw_fd(),
            &sent.iter().map(AsRawFd::as_raw_fd).collect::<Vec<_>>(),
        )
        .unwrap();
        assert!(receive(ours.as_raw_fd(), 4).unwrap().unwrap().is_empty());
    }
}

# SPDX-License-Identifier: Apache-2.0
"""Hold the run's network namespaces and join them from jailed commands."""

from __future__ import annotations

import contextlib
import dataclasses
import os
import select
import signal
import socket
import subprocess
import sys
import threading
import time
from typing import IO

from agent6 import kinds
from agent6.sandbox import jail_launcher, proxy

# The holder unshares two namespaces and brings up loopback; slower is a launcher without the flag.
HOLDER_READY_TIMEOUT_S = 10.0


def read_available(pipe: IO[bytes] | None, budget_s: float = 0.5) -> bytes:
    """Return whatever the pipe already holds, never waiting for EOF.

    Reading a killed launcher's stderr to EOF hangs while a child holds the write end.

    Args:
        pipe: The pipe to drain, or None.
        budget_s: How long to keep reading.

    Returns:
        The bytes read.
    """
    if pipe is None:
        return b""
    chunks: list[bytes] = []
    deadline = time.monotonic() + budget_s
    while time.monotonic() < deadline:
        readable = select.select([pipe], [], [], 0.05)[0]
        if not readable:
            break
        chunk = os.read(pipe.fileno(), 4096)
        if not chunk:
            break
        chunks.append(chunk)
    return b"".join(chunks)


@dataclasses.dataclass(frozen=True, slots=True)
class SessionNetwork:
    """The run's session network, held open by two file descriptors.

    One per run, created before anything that might join it. Every jailed child
    whose policy says `network = "session"` joins these, so the run's commands and
    its private MCP servers share one loopback with no route off the box. The user
    namespace travels with the network one because entering a netns needs
    CAP_SYS_ADMIN in the namespace that owns it (the launcher's `join_network`).

    Attributes:
        userns_fd: The user namespace, open; the descriptor keeps it alive.
        netns_fd: The network namespace, open.
        holder_pid: The holder process, alive for the run: `/proc/<pid>/ns/*` is the
            only way `agent6 exec` and `agent6 forward` can name the namespaces.
        door: The listed-hosts proxy, serving on a thread in the agent process on a socket
            the holder made listening on `127.0.0.1:proxy.LISTEN_PORT` inside the network;
            None when the network has no way out.
    """

    userns_fd: int
    netns_fd: int
    holder_pid: int
    door: proxy.Server | None = None
    _holder: subprocess.Popen[bytes] | None = None

    @classmethod
    def open(cls, door: proxy.Policy | None = None) -> SessionNetwork:
        """Start the holder and open its namespaces.

        Args:
            door: The proxy's policy, to serve it in the network; None for no way out.

        Returns:
            The network, with the holder waiting on its stdin.

        Raises:
            JailUnavailableError: The holder never reported ready, its namespaces could not
                be opened, or the listener it sent is missing or not the one asked for.
            JailBinaryError: The kernel refused to execute the launcher.
        """
        if door is None:
            return cls._open([])
        port = proxy.LISTEN_PORT
        ours, theirs = socket.socketpair()
        with ours:
            with theirs:
                flags = ["--listen", str(port), "--send-fd", str(theirs.fileno())]
                net = cls._open(flags, pass_fds=(theirs.fileno(),))
            try:
                listener = received_listener(ours, port)
            except jail_launcher.JailUnavailableError:
                net.close()
                raise
        server = proxy.Server(listener, door)
        threading.Thread(target=server.serve_forever, name="agent6-proxy", daemon=True).start()
        return dataclasses.replace(net, door=server)

    @classmethod
    def _open(cls, flags: list[str], pass_fds: tuple[int, ...] = ()) -> SessionNetwork:
        """Start the holder with `flags` and open its namespaces.

        Args:
            flags: The holder's flags after `--hold-netns`.
            pass_fds: Descriptors the holder inherits.

        Returns:
            The network, with the holder waiting on its stdin.

        Raises:
            JailUnavailableError: The holder never reported ready or its namespaces
                could not be opened.
            JailBinaryError: The kernel refused to execute the launcher.
        """
        binary = jail_launcher.require_jail_binary()
        # Not `spawn_launcher`: nothing sweeps the holder, and `close` ends it through stdin.
        try:
            proc = subprocess.Popen(
                [str(binary), "--hold-netns", *flags],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                env=jail_launcher.LAUNCHER_ENV,
                pass_fds=pass_fds,
                preexec_fn=jail_launcher.die_with_parent(os.getpid(), sig=signal.SIGKILL),  # noqa: PLW1509
            )
        except OSError as exc:
            jail_launcher.raise_for_exec_failure(binary, exc)
        fds: list[int] = []
        try:
            assert proc.stdout is not None
            # A launcher without --hold-netns reads a policy from stdin and blocks forever.
            ready = select.select([proc.stdout], [], [], HOLDER_READY_TIMEOUT_S)[0]
            if not ready or proc.stdout.readline().strip() != b"ready":
                try:
                    code: int | None = proc.wait(timeout=0.5)
                except subprocess.TimeoutExpired:
                    code = None
                    proc.kill()
                err = read_available(proc.stderr)
                if err.strip():
                    detail = err.decode(errors="replace")[-400:]
                elif code is not None:
                    detail = f"the launcher exited with code {code} before reporting ready"
                else:
                    detail = (
                        f"the launcher said nothing in {HOLDER_READY_TIMEOUT_S:.0f}s"
                        " (a stale AGENT6_JAIL_BIN cannot hold one)"
                    )
                raise jail_launcher.JailUnavailableError(
                    f"the session network could not be created: {detail}"
                )
            # /proc/<pid> is gone the moment the holder exits.
            for kind in ("user", "net"):
                fds.append(os.open(f"/proc/{proc.pid}/ns/{kind}", os.O_RDONLY))
        except OSError as exc:
            for fd in fds:
                with contextlib.suppress(OSError):
                    os.close(fd)
            proc.kill()
            raise jail_launcher.JailUnavailableError(
                f"the session network could not be held: {exc}"
            ) from exc
        except BaseException:
            proc.kill()
            raise
        # The holder says "ready" once; a long-lived web or hub process would accumulate these.
        for pipe in (proc.stdout, proc.stderr):
            if pipe is not None:
                with contextlib.suppress(OSError):
                    pipe.close()
        return cls(userns_fd=fds[0], netns_fd=fds[1], holder_pid=proc.pid, _holder=proc)

    def args(self) -> list[str]:
        """Return the launcher flags that join these namespaces."""
        return ["--userns-fd", str(self.userns_fd), "--netns-fd", str(self.netns_fd)]

    def fds(self) -> tuple[int, int]:
        """Return the descriptors a launcher inherits to join."""
        return (self.userns_fd, self.netns_fd)

    def close(self) -> None:
        """Drop the run's session network; the kernel reclaims it after the last member.

        Closing the holder's stdin ends it, so a run that dies before reaching here
        still releases the namespace. The door stops taking connections; open tunnels stay.
        """
        if self.door is not None:
            self.door.shutdown()
            self.door.server_close()
        if self._holder is not None:
            if self._holder.stdin is not None:
                with contextlib.suppress(OSError):
                    self._holder.stdin.close()
            try:  # unreaped, it is a zombie holding a /proc entry
                self._holder.wait(timeout=10)
            except subprocess.TimeoutExpired:
                self._holder.kill()
                self._holder.wait(timeout=5)
        for fd in self.fds():
            with contextlib.suppress(OSError):
                os.close(fd)


def received_listener(channel: socket.socket, port: int) -> socket.socket:
    """Return the listener the holder sent, once it is a TCP socket listening on 127.0.0.1:port.

    Args:
        channel: Our end of the socket pair; the holder sent before reporting ready.
        port: The port asked for.

    Returns:
        The listener, close-on-exec.

    Raises:
        JailUnavailableError: Nothing arrived, or what arrived is not that listener.
    """
    refused = jail_launcher.JailUnavailableError(
        "the session network could not be created: the holder sent no TCP socket"
        f" listening on 127.0.0.1:{port}"
    )
    channel.settimeout(0)
    # Not `socket.recv_fds`: it drops its flags, so the descriptor would arrive inheritable.
    try:
        _, ancillary, _, _ = channel.recvmsg(1, socket.CMSG_LEN(4), socket.MSG_CMSG_CLOEXEC)
    except OSError as exc:
        raise refused from exc
    fds = [
        int.from_bytes(data[:4], sys.byteorder, signed=True)
        for level, kind, data in ancillary
        if (level, kind) == (socket.SOL_SOCKET, socket.SCM_RIGHTS)
    ]
    if not fds:
        raise refused
    try:
        listener = socket.socket(fileno=fds[0])
    except OSError as exc:
        os.close(fds[0])
        raise refused from exc
    if (
        (listener.family, listener.type) != (socket.AF_INET, socket.SOCK_STREAM)
        or not listener.getsockopt(socket.SOL_SOCKET, socket.SO_ACCEPTCONN)
        or listener.getsockname() != ("127.0.0.1", port)
    ):
        listener.close()
        raise refused
    return listener


def network_join_args(
    policy: kinds.JailPolicy, session_net: SessionNetwork | None
) -> tuple[list[str], tuple[int, ...]]:
    """Return the launcher flags and inherited fds for the policy's network.

    Args:
        policy: The jail policy.
        session_net: The run's session network, when one exists.

    Returns:
        The flags and the descriptors; both empty unless the network is `session`.

    Raises:
        JailUnavailableError: The policy says `session` and no network was wired; an
            isolated child would be a different sandbox than the operator asked for.
    """
    if policy.network not in ("session", "listed"):
        return [], ()
    if session_net is None:
        raise jail_launcher.JailUnavailableError(
            "network = 'session' needs the run's session network; none was wired"
        )
    return session_net.args(), session_net.fds()

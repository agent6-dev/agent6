# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""The launcher's `spawn` request: a command started on descriptors passed over a socket."""

from __future__ import annotations

import contextlib
import dataclasses
import json
import os
import pathlib
import socket
import subprocess
import time
from collections.abc import Iterator

import pytest

from agent6 import kinds
from agent6.sandbox import jail

_LEVELS = [pytest.param("full", marks=pytest.mark.needs_namespaces), "partial"]
# Every descriptor the command holds, found without /proc: `partial` grants a command none.
_OPEN_FDS = (
    "import os\n"
    "for fd in range(1024):\n"
    "    try:\n"
    "        os.fstat(fd)\n"
    "    except OSError:\n"
    "        continue\n"
    "    print(fd)\n"
)


@dataclasses.dataclass(frozen=True, slots=True)
class _Call:
    stdin: int
    stdout: int
    stderr: int
    channel: socket.socket


@contextlib.contextmanager
def _launcher(root: pathlib.Path, isolation: kinds.IsolationLevel) -> Iterator[socket.socket]:
    """Serve with a spawn socket and yield the caller's end of it."""
    ours, theirs = socket.socketpair(socket.AF_UNIX, socket.SOCK_DGRAM)
    proc = subprocess.Popen(
        [str(jail.require_jail_binary()), "--spawn-fd", str(theirs.fileno())],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        pass_fds=(theirs.fileno(),),
        start_new_session=True,
    )
    theirs.close()
    assert proc.stdin is not None and proc.stdout is not None
    try:
        spec = jail.policy_spec(
            kinds.JailPolicy(cwd=root, argv=(), isolation=isolation, network="none")
        )
        proc.stdin.write((json.dumps({**spec, "mode": "serve"}) + "\n").encode())
        proc.stdin.flush()
        ready = json.loads(proc.stdout.readline())
        assert ready["protocol"] == 5 and ready["spawn"] is True, ready
        yield ours
    finally:
        ours.close()
        proc.stdin.close()
        try:
            assert proc.wait(timeout=15) == 0
        finally:
            if proc.poll() is None:
                proc.kill()
                proc.wait()
            proc.stdout.close()
            if proc.stderr is not None:
                proc.stderr.close()


def _request(root: pathlib.Path, argv: list[bytes], **fields: object) -> dict[str, object]:
    return {
        "argv": [arg.decode("latin-1") for arg in argv],
        "env": [],
        "cwd": str(root),
        "timeout_s": 30.0,
        "memory_limit_mb": 0,
        **fields,
    }


def _spawn(spawn: socket.socket, request: dict[str, object], *, extra: int = 0) -> _Call:
    """Send three pipes and a channel, then the request; `extra` descriptors follow the four."""
    in_r, in_w = os.pipe()
    out_r, out_w = os.pipe()
    err_r, err_w = os.pipe()
    ours, theirs = socket.socketpair()
    spare = [os.open(os.devnull, os.O_RDONLY) for _ in range(extra)]
    socket.send_fds(spawn, [b"\0"], [in_r, out_w, err_w, theirs.fileno(), *spare])
    for fd in (in_r, out_w, err_w, *spare):
        os.close(fd)
    theirs.close()
    _send_request(ours, request)
    return _Call(in_w, out_r, err_r, ours)


def _send_request(channel: socket.socket, request: dict[str, object]) -> None:
    # A dropped message closes the channel, perhaps before the request is written.
    with contextlib.suppress(BrokenPipeError, ConnectionResetError):
        channel.sendall((json.dumps(request) + "\n").encode())


def _end(call: _Call, timeout: float = 15.0) -> dict[str, object] | None:
    """Read the end frame; None when the channel closed without one."""
    call.channel.settimeout(timeout)
    data = b""
    while not data.endswith(b"\n"):
        try:
            chunk = call.channel.recv(65536)
        except ConnectionResetError:
            # The peer closed with our request unread.
            return None
        if not chunk:
            return None
        data += chunk
    return json.loads(data)


def _read_to_end(fd: int, timeout: float = 15.0) -> bytes:
    deadline = time.monotonic() + timeout
    data = b""
    os.set_blocking(fd, False)
    while time.monotonic() < deadline:
        try:
            chunk = os.read(fd, 65536)
        except BlockingIOError:
            time.sleep(0.01)
            continue
        if not chunk:
            return data
        data += chunk
    raise AssertionError(f"no end of the pipe within {timeout} s; read {data!r}")


def _close(call: _Call) -> None:
    for fd in (call.stdin, call.stdout, call.stderr):
        with contextlib.suppress(OSError):
            os.close(fd)
    call.channel.close()


@pytest.mark.parametrize("isolation", _LEVELS)
def test_a_spawned_command_reads_and_writes_the_passed_pipes(
    tmp_path: pathlib.Path, isolation: kinds.IsolationLevel
) -> None:
    data = bytes(range(256)) * 64
    with _launcher(tmp_path, isolation) as spawn:
        call = _spawn(spawn, _request(tmp_path, [b"/bin/cat"]))
        os.write(call.stdin, data)
        os.close(call.stdin)
        assert _read_to_end(call.stdout) == data
        assert _end(call) == {"returncode": 0, "timed_out": False, "survivors": []}
        _close(call)


@pytest.mark.parametrize("extra", [-1, 1], ids=["three", "five"])
@pytest.mark.parametrize("isolation", _LEVELS)
def test_a_message_without_exactly_four_descriptors_starts_nothing(
    tmp_path: pathlib.Path, isolation: kinds.IsolationLevel, extra: int
) -> None:
    """Three descriptors, or five that the kernel cuts to four, start no worker."""
    marker = tmp_path / "ran"
    with _launcher(tmp_path, isolation) as spawn:
        if extra < 0:
            # Three: stdin, stdout and the channel, so a started worker could still answer.
            in_r, in_w = os.pipe()
            out_r, out_w = os.pipe()
            ours, theirs = socket.socketpair()
            socket.send_fds(spawn, [b"\0"], [in_r, out_w, theirs.fileno()])
            for fd in (in_r, out_w):
                os.close(fd)
            theirs.close()
            _send_request(ours, _request(tmp_path, [b"/bin/touch", b"ran"]))
            call = _Call(in_w, out_r, os.open(os.devnull, os.O_RDONLY), ours)
        else:
            call = _spawn(spawn, _request(tmp_path, [b"/bin/touch", b"ran"]), extra=extra)
        assert _end(call) is None
        assert _read_to_end(call.stdout) == b""
        _close(call)
    assert not marker.exists()


@pytest.mark.parametrize("kind", ["directory", "file"])
@pytest.mark.parametrize("isolation", _LEVELS)
def test_a_directory_or_a_file_descriptor_starts_nothing(
    tmp_path: pathlib.Path, isolation: kinds.IsolationLevel, kind: str
) -> None:
    """A host directory handed into a `full` jail could reach outside its root."""
    marker = tmp_path / "ran"
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "file").write_text("secret")
    flags = os.O_RDONLY | (os.O_DIRECTORY if kind == "directory" else 0)
    refused = os.open(outside if kind == "directory" else outside / "file", flags)
    with _launcher(tmp_path, isolation) as spawn:
        out_r, out_w = os.pipe()
        err_r, err_w = os.pipe()
        ours, theirs = socket.socketpair()
        socket.send_fds(spawn, [b"\0"], [refused, out_w, err_w, theirs.fileno()])
        for fd in (refused, out_w, err_w):
            os.close(fd)
        theirs.close()
        _send_request(ours, _request(tmp_path, [b"/bin/touch", b"ran"]))
        call = _Call(os.open(os.devnull, os.O_WRONLY), out_r, err_r, ours)
        assert _end(call) is None
        _close(call)
    assert not marker.exists()


@pytest.mark.parametrize("isolation", _LEVELS)
def test_the_command_holds_its_three_streams_and_not_the_channel(
    tmp_path: pathlib.Path, isolation: kinds.IsolationLevel
) -> None:
    with _launcher(tmp_path, isolation) as spawn:
        argv = [b"/usr/bin/python3", b"-I", b"-c", _OPEN_FDS.encode()]
        call = _spawn(spawn, _request(tmp_path, argv))
        os.close(call.stdin)
        assert _read_to_end(call.stdout).split() == [b"0", b"1", b"2"]
        assert _end(call) == {"returncode": 0, "timed_out": False, "survivors": []}
        _close(call)


@pytest.mark.parametrize("isolation", _LEVELS)
def test_a_grandchild_holding_stdout_does_not_hold_the_end(
    tmp_path: pathlib.Path, isolation: kinds.IsolationLevel
) -> None:
    """The end frame arrives after the worker kills what the command left, not after 30 s."""
    with _launcher(tmp_path, isolation) as spawn:
        start = time.monotonic()
        argv = [b"/bin/sh", b"-c", b"setsid sleep 30 & echo started"]
        call = _spawn(spawn, _request(tmp_path, argv))
        assert _end(call) == {"returncode": 0, "timed_out": False, "survivors": []}
        assert _read_to_end(call.stdout) == b"started\n"
        assert time.monotonic() - start < 10
        _close(call)


@pytest.mark.parametrize(
    ("control", "returncode"), [(b"t", 128 + 15), (b"c", 128 + 9)], ids=["term", "kill"]
)
@pytest.mark.parametrize("isolation", _LEVELS)
def test_a_control_byte_ends_the_command(
    tmp_path: pathlib.Path, isolation: kinds.IsolationLevel, control: bytes, returncode: int
) -> None:
    with _launcher(tmp_path, isolation) as spawn:
        call = _spawn(spawn, _request(tmp_path, [b"/bin/sh", b"-c", b"echo up; exec sleep 30"]))
        assert os.read(call.stdout, 3) == b"up\n"
        call.channel.sendall(control)
        assert _end(call, timeout=10) == {
            "returncode": returncode,
            "timed_out": False,
            "survivors": [],
        }
        _close(call)


@pytest.mark.parametrize("isolation", _LEVELS)
def test_a_closed_channel_kills_the_command(
    tmp_path: pathlib.Path, isolation: kinds.IsolationLevel
) -> None:
    with _launcher(tmp_path, isolation) as spawn:
        call = _spawn(spawn, _request(tmp_path, [b"/bin/sh", b"-c", b"echo up; exec sleep 30"]))
        assert os.read(call.stdout, 3) == b"up\n"
        call.channel.close()
        assert _read_to_end(call.stdout, timeout=10) == b""
        _close(call)


@pytest.mark.parametrize("isolation", _LEVELS)
def test_the_deadline_kills_the_command(
    tmp_path: pathlib.Path, isolation: kinds.IsolationLevel
) -> None:
    with _launcher(tmp_path, isolation) as spawn:
        call = _spawn(spawn, _request(tmp_path, [b"/bin/sleep", b"30"], timeout_s=0.5))
        assert _end(call, timeout=10) == {"returncode": 124, "timed_out": True, "survivors": []}
        _close(call)


@pytest.mark.parametrize(
    ("change", "reason"),
    [
        ({"argv": ["/bin/echo", "a\0b"]}, "nul byte"),
        ({"env": [["A\0", "b"]]}, "nul byte"),
        ({"cwd": "/\0"}, "nul byte"),
        ({"argv": ["/bin/echo", "Ā"]}, "U+0000 to U+00FF"),
        ({"cwd": "relative"}, "absolute path"),
        ({"argv": []}, "empty argv"),
        ({"stdin": "x"}, "unknown field"),
    ],
    ids=["nul-argv", "nul-env", "nul-cwd", "wide", "relative-cwd", "no-argv", "unknown"],
)
def test_a_request_the_worker_cannot_run_ends_with_its_reason(
    tmp_path: pathlib.Path, change: dict[str, object], reason: str
) -> None:
    with _launcher(tmp_path, "partial") as spawn:
        request = _request(tmp_path, [b"/bin/true"])
        call = _spawn(spawn, {**request, **change})
        end = _end(call)
        assert end is not None and reason in str(end["error"]), end
        assert end["survivors"] == []
        _close(call)


def test_a_spawn_socket_needs_a_serving_launcher(tmp_path: pathlib.Path) -> None:
    ours, theirs = socket.socketpair(socket.AF_UNIX, socket.SOCK_DGRAM)
    with ours, theirs:
        spec = jail.policy_spec(kinds.JailPolicy(cwd=tmp_path, argv=("/bin/true",)))
        result = subprocess.run(
            [str(jail.require_jail_binary()), "--spawn-fd", str(theirs.fileno())],
            input=(json.dumps({**spec, "isolation": "partial"}) + "\n").encode(),
            capture_output=True,
            pass_fds=(theirs.fileno(),),
            timeout=15,
            check=False,
        )
    assert result.returncode == 2
    assert b'--spawn-fd needs mode = "serve"' in result.stderr

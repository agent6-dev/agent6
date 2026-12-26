# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""The system calls a command is refused, and the ordinary ones beside them that it needs.

Each probe has arguments that the kernel refuses to everyone, so none makes a namespace.
"""

from __future__ import annotations

import pathlib
import platform
import shutil

import pytest

from agent6 import kinds
from agent6.sandbox import jail
from tests import jail_cases

pytestmark = pytest.mark.parametrize("level", jail_cases.CONFINED)

_CALL = """
import ctypes, errno

libc = ctypes.CDLL(None, use_errno=True)


def call(number, *args):
    result = libc.syscall(ctypes.c_long(number), *map(ctypes.c_long, args))
    return errno.errorcode[ctypes.get_errno()] if result == -1 else result


"""


def _run(tmp_path: pathlib.Path, level: kinds.IsolationLevel, *argv: str) -> kinds.CommandResult:
    policy = kinds.JailPolicy(cwd=tmp_path, argv=argv, isolation=level, timeout_s=20.0)
    return jail.run_in_jail(policy)


def test_a_command_makes_no_user_namespace(
    tmp_path: pathlib.Path, level: kinds.IsolationLevel
) -> None:
    """`clone` and `clone3` made one, in which the command held every capability.

    The kernel answers EINVAL to these flags and to a `clone3` without its struct.
    """
    number = {"x86_64": 56, "aarch64": 220}.get(platform.machine())
    if number is None:
        pytest.skip(f"the number of clone is not pinned for {platform.machine()}")
    new_user, share_fs = 0x1000_0000, 0x200
    probe = f"print(call({number}, {new_user | share_fs}, 0, 0, 0, 0), call(435, 0, 0))"
    done = _run(tmp_path, level, "python3", "-c", _CALL + probe)
    assert (done.returncode, done.stdout) == (0, "EPERM ENOSYS\n"), done


def test_a_call_under_its_x32_number_is_refused(
    tmp_path: pathlib.Path, level: kinds.IsolationLevel
) -> None:
    """A kernel built with x32 ran each refused call under that second number.

    A kernel without x32 answers ENOSYS by itself, so EPERM comes from the filter.
    """
    if platform.machine() != "x86_64":
        pytest.skip("x32 numbers are a second table of x86_64")
    getpid, x32 = 39, 0x4000_0000
    done = _run(tmp_path, level, "python3", "-c", _CALL + f"print(call({getpid | x32}))")
    assert (done.returncode, done.stdout) == (0, "EPERM\n"), done


def test_threads_forks_and_programs_start(
    tmp_path: pathlib.Path, level: kinds.IsolationLevel
) -> None:
    """The C library starts each with `clone` once `clone3` answers ENOSYS."""
    probe = """
import os, subprocess, threading

ran = []
thread = threading.Thread(target=ran.append, args=("thread",))
thread.start()
thread.join()
child = os.fork()
if child == 0:
    os._exit(7)
print(ran, os.waitstatus_to_exitcode(os.waitpid(child, 0)[1]), subprocess.run(["true"]).returncode)
"""
    done = _run(tmp_path, level, "python3", "-c", probe)
    assert (done.returncode, done.stdout) == (0, "['thread'] 7 0\n"), done


def test_unshare_fails(tmp_path: pathlib.Path, level: kinds.IsolationLevel) -> None:
    """The program that makes a user namespace says that the call is not permitted."""
    if shutil.which("unshare") is None:
        pytest.skip("needs unshare")
    done = _run(tmp_path, level, "env", "LC_ALL=C", "unshare", "-U", "true")
    assert done.returncode != 0 and "Operation not permitted" in done.stderr, done

# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""The launcher clears a command's capabilities under `partial` and `full`, never under `none`.

Under `none` a command keeps the capability sets agent6 holds, for example as root in a container.
"""

from __future__ import annotations

import pathlib
import shutil
import subprocess
import sys

import pytest

from agent6 import kinds
from tests import jail_cases

# Prints its own permitted, effective and bounding sets in hex, read through syscalls:
# `partial` grants no /proc.
PROBE = """\
import ctypes

libc = ctypes.CDLL(None, use_errno=True)


class Header(ctypes.Structure):
    _fields_ = [("version", ctypes.c_uint32), ("pid", ctypes.c_int)]


class Data(ctypes.Structure):
    _fields_ = [
        ("effective", ctypes.c_uint32),
        ("permitted", ctypes.c_uint32),
        ("inheritable", ctypes.c_uint32),
    ]


data = (Data * 2)()
if libc.capget(ctypes.byref(Header(0x20080522, 0)), data) != 0:
    raise OSError(ctypes.get_errno(), "capget failed")
permitted = data[0].permitted | data[1].permitted << 32
effective = data[0].effective | data[1].effective << 32
libc.prctl.argtypes = [ctypes.c_int] + [ctypes.c_ulong] * 4
bounding = 0
for n in range(64):
    held = libc.prctl(23, n, 0, 0, 0)  # PR_CAPBSET_READ
    if held == -1:
        break
    bounding |= held << n
print(f"{permitted:x} {effective:x} {bounding:x}")
"""

# argv: LEVEL WORKSPACE. Prints the driver's own sets, then those of the command it runs.
DRIVER = f"""\
import pathlib
import sys

from agent6 import kinds
from agent6.sandbox import jail_session

PROBE = {PROBE!r}
exec(PROBE)
session = jail_session.JailSession.open(
    kinds.JailPolicy(
        cwd=pathlib.Path(sys.argv[2]),
        argv=("true",),
        isolation=sys.argv[1],
        network="host",
        timeout_s=30.0,
    )
)
try:
    result = session.run(("/usr/bin/python3", "-c", PROBE))
finally:
    session.close()
if not isinstance(result, kinds.CommandResult) or result.returncode != 0:
    sys.exit("the probe command failed: " + repr(result))
print(result.stdout, end="")
"""


def _namespace_root() -> tuple[str, ...]:
    """Return the argv prefix that runs a command as root of a new user namespace.

    That root holds a full capability set; an unprivileged test process holds none to pass on.
    """
    unshare = shutil.which("unshare")
    if unshare is None:
        pytest.skip("util-linux unshare is not on PATH")
    prefix = (unshare, "--user", "--map-root-user")
    trial = subprocess.run(
        [*prefix, "true"], capture_output=True, text=True, timeout=30, check=False
    )
    if trial.returncode != 0:
        pytest.skip(f"cannot create a user namespace here: {trial.stderr.strip()}")
    return prefix


def _sets(line: str) -> tuple[int, int, int]:
    permitted, effective, bounding = (int(word, 16) for word in line.split())
    return permitted, effective, bounding


def _drive(
    prefix: tuple[str, ...], isolation: str, workspace: pathlib.Path
) -> tuple[tuple[int, int, int], tuple[int, int, int]]:
    """Return the driver's own sets, then those of the command it ran at that level."""
    proc = subprocess.run(
        [*prefix, sys.executable, "-c", DRIVER, isolation, str(workspace)],
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    lines = proc.stdout.splitlines()
    assert len(lines) == 2, proc.stdout
    return _sets(lines[0]), _sets(lines[1])


def test_a_command_at_none_keeps_the_capabilities_agent6_holds(tmp_path: pathlib.Path) -> None:
    """A command at `none` lost the capabilities agent6 holds.

    The launcher cleared them at every level, `none` included.
    """
    own, command = _drive(_namespace_root(), "none", tmp_path)
    assert all(own), f"the driver holds no capability to pass on: {own}"
    assert command == own


@pytest.mark.parametrize("isolation", [jail_cases.PARTIAL, jail_cases.FULL])
def test_a_command_at_partial_or_full_holds_no_capabilities(
    tmp_path: pathlib.Path, isolation: kinds.IsolationLevel
) -> None:
    """A command under `partial` or `full` keeps a capability the launcher holds.

    The launcher holds a full set at both levels: under `full` from its own user namespace,
    under `partial` from the driver, root of a new user namespace.
    """
    prefix = _namespace_root() if isolation == "partial" else ()
    own, command = _drive(prefix, isolation, tmp_path)
    if isolation == "partial":
        assert all(own), f"the driver holds no capability to pass on: {own}"
    assert command == (0, 0, 0)

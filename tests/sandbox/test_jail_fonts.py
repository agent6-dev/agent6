# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""What `full` shows a command of the host's font configuration."""

from __future__ import annotations

import os
import pathlib
import shutil
import subprocess
import sys
import textwrap

import pytest

from agent6.config import model as config_model
from agent6.sandbox import jail
from agent6.tools import policy

pytestmark = pytest.mark.needs_namespaces

_FONTS_CONF = pathlib.Path("/etc/fonts/fonts.conf")


def test_full_shows_the_font_configuration_read_only(tmp_path: pathlib.Path) -> None:
    """Without /etc/fonts in `full`, fontconfig found no configuration and a browser one font."""
    if not (_FONTS_CONF.is_file() and os.access(_FONTS_CONF, os.R_OK)):
        pytest.skip("no readable /etc/fonts/fonts.conf on this host")
    probe = "cat /etc/fonts/fonts.conf >/dev/null && echo read-ok; cat /proc/self/mountinfo"
    built = policy.jail_policy(
        tmp_path, config_model.Config(), "full", ("sh", "-c", probe), network="none"
    )
    res = jail.run_in_jail(built)
    assert "read-ok" in res.stdout, res.stdout + res.stderr
    options = [
        fields[5].split(",")
        for fields in (line.split() for line in res.stdout.splitlines())
        if len(fields) > 5 and fields[4] == "/etc/fonts"
    ]
    assert options, res.stdout
    assert all("ro" in opts for opts in options), options


def test_full_starts_on_a_host_without_a_font_configuration(tmp_path: pathlib.Path) -> None:
    """A host without /etc/fonts still starts a `full` jail: the launcher skips the bind."""
    if shutil.which("unshare") is None:
        pytest.skip("needs unshare to hide the host's /etc")
    inner = textwrap.dedent(
        """
        import ctypes, sys
        from pathlib import Path
        from agent6.sandbox.jail import run_in_jail
        from agent6.kinds import JailPolicy

        libc = ctypes.CDLL(None, use_errno=True)
        if libc.mount(b"tmpfs", b"/etc", b"tmpfs", 0, None) != 0:
            print("MOUNT_FAILED", ctypes.get_errno())
            raise SystemExit(0)
        probe = "echo probe-ok; [ -e /etc/fonts ] || echo fonts-absent"
        try:
            res = run_in_jail(
                JailPolicy(
                    cwd=Path(sys.argv[1]),
                    argv=("sh", "-c", probe),
                    isolation="full",
                    timeout_s=20.0,
                )
            )
        except Exception as exc:
            print("JAIL-REFUSED:", exc)
        else:
            print(res.stdout)
            print("STDERR", res.stderr[:300])
        """
    )
    proc = subprocess.run(
        [
            "unshare",
            "--map-root-user",
            "--mount",
            "--propagation",
            "private",  # the unshare(1) flag value, not our network vocabulary
            sys.executable,
            "-c",
            inner,
            str(tmp_path),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    out = proc.stdout
    if "MOUNT_FAILED" in out or proc.returncode != 0:
        pytest.skip(f"could not hide /etc: {out[:200]} {proc.stderr[:200]}")
    assert "probe-ok" in out and "fonts-absent" in out, out[:400]

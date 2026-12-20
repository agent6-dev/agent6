"""Capability marks for real local launches, not simulated isolation policies."""

from __future__ import annotations

import pathlib
import sys

import pytest

from agent6.sandbox import jail_launcher

_OFF_LINUX = sys.platform != "linux"
needs_partial = pytest.mark.skipif(_OFF_LINUX, reason="partial requires Linux Landlock and seccomp")
needs_procfs = pytest.mark.skipif(_OFF_LINUX, reason="requires Linux procfs process accounting")
needs_subreaper = pytest.mark.skipif(_OFF_LINUX, reason="requires Linux child subreapers")
needs_memory_cap = pytest.mark.skipif(_OFF_LINUX, reason="requires Linux RLIMIT_DATA enforcement")

PARTIAL = pytest.param("partial", marks=needs_partial)
FULL = pytest.param("full", marks=pytest.mark.needs_namespaces)
LOCAL = ["none", PARTIAL, FULL]
CONFINED = [FULL, PARTIAL]


def local_supervisor() -> pathlib.Path:
    """Select the host binary for tests that drive the serving protocol directly."""
    return jail_launcher.macos_supervisor() or jail_launcher.require_jail_binary()

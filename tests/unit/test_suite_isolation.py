# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""What a test leaves in the pytest process reaches neither the operator nor the next test."""

from __future__ import annotations

import os
import pathlib
import subprocess
import sys
import tempfile

import pytest

from tests import jail_cases

_REPO = pathlib.Path(__file__).resolve().parents[2]
_HOMES = ("XDG_STATE_HOME", "XDG_CONFIG_HOME", "XDG_CACHE_HOME", "XDG_DATA_HOME")

_INNER_TESTS = """\
import ctypes

from agent6.sandbox import jail_sweep


def is_subreaper():
    answer = ctypes.c_int()
    assert ctypes.CDLL(None).prctl(37, ctypes.byref(answer), 0, 0, 0) == 0  # PR_GET_CHILD_SUBREAPER
    return answer.value == 1


def test_becomes_a_subreaper():
    jail_sweep.become_subreaper()
    assert is_subreaper()


def test_starts_as_no_subreaper_and_can_become_one():
    assert not is_subreaper()
    jail_sweep.become_subreaper()
    assert is_subreaper()
"""


@pytest.fixture(scope="module")
def between_tests() -> dict[str, str]:
    """The environment as it stands outside any test: a module fixture sets up first."""
    return {name: os.environ.get(name, "") for name in _HOMES}


def test_outside_a_test_the_environment_names_no_operator_home(
    between_tests: dict[str, str],
) -> None:
    """A thread that outlives its test must not reach the operator's config or state.

    The per-test environment is restored when a test ends, so a straggler ran
    `config set` against the real `~/.config/agent6/config.toml`.
    """
    tmp = pathlib.Path(tempfile.gettempdir()).resolve()
    for name, value in between_tests.items():
        assert value, f"{name} is unset between tests"
        assert pathlib.Path(value).resolve().is_relative_to(tmp), f"{name} = {value}"


def _run_in_one_process(tmp_path: pathlib.Path, *args: str) -> None:
    """Run a pytest session in one process of its own; every test in it passes or skips."""
    session = subprocess.run(
        [
            *(sys.executable, "-m", "pytest", "-q", "-n", "0", "-p", "no:cacheprovider"),
            *("--basetemp", str(tmp_path / "inner-bt"), *args),
        ],
        check=False,
        cwd=_REPO,
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert session.returncode == 0, session.stdout + session.stderr


@jail_cases.needs_subreaper
def test_each_test_starts_in_a_process_that_is_no_subreaper(tmp_path: pathlib.Path) -> None:
    """One in-process `partial` launch made pytest a subreaper for every later test.

    The orphans that the jail crate's tests kill became zombies of pytest. A zombie keeps its
    process group, so three of those tests failed on a group that never emptied.
    """
    inner = tmp_path / "inner"
    inner.mkdir()
    (inner / "test_inner.py").write_text(_INNER_TESTS, encoding="utf-8")
    (inner / "pytest.ini").write_text("[pytest]\n", encoding="utf-8")
    _run_in_one_process(tmp_path, "-p", "tests.conftest", str(inner))


@pytest.mark.parametrize(
    "on_a_mac",
    [
        "test_startup_does_not_promise_a_local_memory_cap",
        "test_only_the_linux_container_accepts_the_cap_on_a_mac",
    ],
)
def test_a_macos_test_leaves_the_landlock_probe_to_the_host(
    tmp_path: pathlib.Path, on_a_mac: str
) -> None:
    """The probe kept the 0 it gives on macOS: later tests ran as on a kernel without Landlock.

    One case runs on the `darwin` fixture, the other on `mac_platform` alone.
    """
    _run_in_one_process(
        tmp_path,
        f"tests/sandbox/test_macos_session.py::{on_a_mac}",
        "tests/sandbox/test_landlock_probe.py::test_the_cached_probe_gives_the_kernel_version",
    )

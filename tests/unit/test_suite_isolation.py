# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""What a test leaves in the pytest process reaches neither the operator nor the next test.

A test's failure and its warnings always reach the report.
"""

from __future__ import annotations

import gc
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

_FAILS_ON_A_NAME = """\
import os


def test_fails_with_a_name_that_is_not_utf8():
    name = os.fsdecode(b"bad\\xff.txt")
    assert not name, name


def test_passes():
    pass
"""


_WARNS_ABOUT_A_NAME = """\
import warnings

import pytest


@pytest.mark.parametrize("number", range(60))
def test_passes(number):
    if number == 3:
        warnings.warn("bad \\udcff name")
"""


_LOOKS_FOR_TACH = """\
def test_plugin(pytestconfig):
    assert pytestconfig.pluginmanager.has_plugin("tach") is {on}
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


def _session(tmp_path: pathlib.Path, *args: str) -> tuple[int, str]:
    """Run a pytest session in a process of its own; return its exit code and its output."""
    session = subprocess.run(
        [
            *(sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider"),
            *("--basetemp", str(tmp_path / "inner-bt"), *args),
        ],
        check=False,
        cwd=_REPO,
        capture_output=True,
        text=True,
        timeout=120,
    )
    return session.returncode, session.stdout + session.stderr


def _run_in_one_process(tmp_path: pathlib.Path, *args: str) -> None:
    """Run a pytest session in one process of its own; every test in it passes or skips."""
    code, said = _session(tmp_path, "-n", "0", *args)
    assert code == 0, said


def _inner(tmp_path: pathlib.Path, tests: str) -> str:
    """Return a new folder that holds the tests and a pytest configuration of its own."""
    inner = tmp_path / "inner"
    inner.mkdir()
    (inner / "test_inner.py").write_text(tests, encoding="utf-8")
    (inner / "pytest.ini").write_text("[pytest]\n", encoding="utf-8")
    return str(inner)


@jail_cases.needs_subreaper
def test_each_test_starts_in_a_process_that_is_no_subreaper(tmp_path: pathlib.Path) -> None:
    """One in-process `partial` launch made pytest a subreaper for every later test.

    The orphans that the jail crate's tests kill became zombies of pytest. A zombie keeps its
    process group, so three of those tests failed on a group that never emptied.
    """
    _run_in_one_process(tmp_path, "-p", "tests.conftest", _inner(tmp_path, _INNER_TESTS))


def test_a_failure_whose_message_is_not_utf8_is_reported(tmp_path: pathlib.Path) -> None:
    """No worker could send the report: the run said `1 passed` and exited 0."""
    inner = _inner(tmp_path, _FAILS_ON_A_NAME)
    code, said = _session(tmp_path, "-n", "2", "-p", "tests.conftest", inner)
    assert "INTERNALERROR" not in said, said
    assert code == 1 and "1 failed, 1 passed" in said, said
    assert r"AssertionError: bad\udcff.txt" in said, said


def test_a_warning_that_is_not_utf8_does_not_end_the_run(tmp_path: pathlib.Path) -> None:
    """No worker could send the warning: the run ended there with exit 3 and left tests out."""
    inner = _inner(tmp_path, _WARNS_ABOUT_A_NAME)
    code, said = _session(tmp_path, "-n", "2", "-p", "tests.conftest", inner)
    assert "INTERNALERROR" not in said, said
    assert code == 0 and "60 passed, 1 warning" in said, said
    assert r"UserWarning: bad \udcff name" in said, said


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


@pytest.mark.parametrize(("flags", "on"), [((), False), (("--tach-base", "HEAD"), True)])
def test_tachs_plugin_runs_only_for_its_flags(
    tmp_path: pathlib.Path, flags: tuple[str, ...], on: bool
) -> None:
    """In every worker it worked out for every test what `--tach` would skip."""
    inner = _inner(tmp_path, _LOOKS_FOR_TACH.format(on=on))
    _run_in_one_process(tmp_path, *flags, "-p", "tests.conftest", inner)


def test_the_garbage_collector_passes_over_the_collected_tests() -> None:
    """It walked every collected test again and again: a tenth of a TUI test's CPU."""
    assert gc.isenabled() and gc.get_freeze_count() > 0


def test_pytest_collects_the_macos_wheel_selection(tmp_path: pathlib.Path) -> None:
    """One stale test id stops the macOS wheel job before pytest runs any test."""
    path = "tests/macos.txt"
    lines = (_REPO / path).read_text(encoding="utf-8").splitlines()
    assert lines
    for line in lines:
        assert (_REPO / line.partition("::")[0]).is_file(), line
    _run_in_one_process(tmp_path, "--collect-only", f"@{path}")

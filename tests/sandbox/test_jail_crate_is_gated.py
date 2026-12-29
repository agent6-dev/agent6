# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""The jail crate is held to the same standard as the Python, by the same gate.

`agent6-jail` is the security boundary; its formatting, lints and tests run inside the
suite everyone already runs rather than through commands an operator has to remember.
"""

from __future__ import annotations

import os
import pathlib
import shlex
import shutil
import subprocess

import pytest
import yaml

from tests import jail_env

pytestmark = pytest.mark.skipif(
    shutil.which("cargo") is None, reason="no rust toolchain (the wheel build needs one)"
)


def _cargo(*args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["cargo", *args],
        cwd=jail_env.JAIL_CRATE,
        # A debug build spends much of its time on debug info; a failed test names its line without.
        env=os.environ | {"CARGO_PROFILE_DEV_DEBUG": "0"},
        capture_output=True,
        text=True,
        check=False,
    )


def test_the_crate_is_rustfmt_clean() -> None:
    done = _cargo("fmt", "--check")
    assert done.returncode == 0, done.stdout + done.stderr


def test_the_crate_has_no_clippy_warnings() -> None:
    """The gate runs Clippy on the same targets and with the same flags as CI."""
    done = _cargo("clippy", "--release", "--locked", "--all-targets", "--", "-D", "warnings")
    workflow = pathlib.Path(__file__).resolve().parents[2] / ".github" / "workflows" / "ci.yml"
    steps = yaml.safe_load(workflow.read_text(encoding="utf-8"))["jobs"]["rust"]["steps"]
    commands = [shlex.split(step["run"]) for step in steps if "run" in step]
    assert [done.args] == [cmd for cmd in commands if cmd[:2] == ["cargo", "clippy"]]
    assert done.returncode == 0, done.stdout + done.stderr


def test_the_crate_tests_pass() -> None:
    """The crate's #[cfg(test)] suite (mountinfo filtering, stream capping) runs in the gate.

    On Linux it runs nowhere else; format and lints alone never execute the boundary binary's
    own tests.
    """
    done = _cargo("test", "--locked")
    assert done.returncode == 0, done.stdout + done.stderr


@pytest.mark.parametrize(
    "target", ["aarch64-apple-darwin", "aarch64-unknown-linux-musl", "x86_64-unknown-linux-musl"]
)
def test_the_crate_compiles_for_every_target_the_release_builds(target: str) -> None:
    """The crate compiles for every wheel target, not only the host.

    Clippy catches target-specific errors without a cross-linker.
    Skip targets not installed locally.
    """
    try:
        installed = subprocess.run(
            ["rustup", "target", "list", "--installed"], capture_output=True, text=True, check=False
        )
    except FileNotFoundError:
        pytest.skip("rustup not on PATH")
    if target not in installed.stdout:
        pytest.skip(f"{target} not installed (`rustup target add {target}`)")
    done = _cargo("clippy", "--release", "--locked", "--target", target, "--", "-D", "warnings")
    assert done.returncode == 0, done.stdout + done.stderr


def test_the_binary_the_suite_runs_is_not_older_than_the_sources() -> None:
    """The bundled binary every jail-invariant test loads is as fresh as the crate source.

    A stale bundle makes the suite exercise the previous boundary, so green must mean green for
    the code in the tree.
    """
    from agent6.sandbox import jail_launcher

    binary = jail_launcher.locate_jail_binary()
    if binary is None:
        pytest.skip("no jail binary bundled or on PATH")
    jail_env.require_fresh_jail(binary)


def test_an_installed_wheels_launcher_is_not_dated_against_the_checkout(
    tmp_path: pathlib.Path,
) -> None:
    """An installed wheel's files are dated by their unpacking, which says nothing of the build."""
    binary = tmp_path / "site-packages" / "agent6" / "sandbox" / "_bin" / "agent6-jail"
    binary.parent.mkdir(parents=True)
    binary.touch()
    os.utime(binary, ns=(1, 1))
    jail_env.require_fresh_jail(binary)


def test_a_newer_nested_source_invalidates_the_launcher(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A change confined to a nested Rust module must invalidate both suites' launcher."""
    monkeypatch.setattr(jail_env, "JAIL_CRATE", tmp_path)
    source = tmp_path / "src" / "linux" / "filesystem" / "mounts.rs"
    source.parent.mkdir(parents=True)
    source.touch()
    (tmp_path / "src" / "main.rs").touch()
    (tmp_path / "Cargo.toml").touch()
    binary = tmp_path / "agent6-jail"
    binary.touch()
    jail_env.require_fresh_jail(binary)
    later = binary.stat().st_mtime_ns + 1_000_000_000
    os.utime(source, ns=(later, later))
    with pytest.raises(AssertionError, match=r"mounts\.rs"):
        jail_env.require_fresh_jail(binary)

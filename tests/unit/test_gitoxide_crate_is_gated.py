# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""The agent6-gitoxide crate is held to the same standard as the Python, by the same gate.

The helper reads hostile repositories; its formatting, lints and tests run inside the suite
everyone already runs rather than through commands an operator has to remember.
"""

from __future__ import annotations

import os
import pathlib
import shutil
import subprocess

import pytest

_CRATE = (
    pathlib.Path(__file__).resolve().parents[2] / "src" / "agent6" / "vcs" / "gitoxide" / "crate"
)

pytestmark = pytest.mark.skipif(
    shutil.which("cargo") is None, reason="no rust toolchain (the wheel build needs one)"
)


def _cargo(*args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["cargo", *args],
        cwd=_CRATE,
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
    """`-D warnings`: a lint on the code that reads hostile repositories is not advisory."""
    done = _cargo("clippy", "--release", "--", "-D", "warnings")
    assert done.returncode == 0, done.stdout + done.stderr


def test_the_crate_tests_pass() -> None:
    """The crate's protocol, operation and hostile-repository tests run in the gate.

    They run nowhere else; format and lints alone never execute the helper.
    """
    done = _cargo("test")
    assert done.returncode == 0, done.stdout + done.stderr


@pytest.mark.parametrize("target", ["x86_64-unknown-linux-musl", "aarch64-unknown-linux-musl"])
def test_the_crate_compiles_for_every_target_the_release_builds(target: str) -> None:
    """The crate compiles for every musl target the wheels build, not only the host.

    `clippy` rather than `build`: it runs the whole front end, where an arch-missing constant
    fails, without a cross-linker. Skipped when the target is not installed.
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

# SPDX-License-Identifier: Apache-2.0
"""Contract test for the policy JSON the Python side sends the launcher.

The launcher refuses a policy without `memory_limit_mib`, so the field is always present, the 0
opt-out included. At `full` and `partial` it follows no link, so the workspace and the protected
paths go by their real paths.
"""

from __future__ import annotations

import pathlib

import pytest

from agent6 import kinds
from agent6.sandbox import jail_launcher


def _fields(policy: kinds.JailPolicy) -> dict[str, object]:
    return jail_launcher.policy_spec(policy)


def test_policy_json_carries_the_uncapped_default_memory_limit(tmp_path: pathlib.Path) -> None:
    """0 is off, matching [sandbox].memory_limit_mib, so both sides agree on the default."""
    fields = _fields(kinds.JailPolicy(cwd=tmp_path, argv=("/usr/bin/true",)))
    assert fields["memory_limit_mib"] == 0


def test_policy_json_carries_explicit_and_zero_memory_limit(tmp_path: pathlib.Path) -> None:
    assert (
        _fields(kinds.JailPolicy(cwd=tmp_path, argv=("/usr/bin/true",), memory_limit_mib=512))[
            "memory_limit_mib"
        ]
        == 512
    )
    assert (
        _fields(kinds.JailPolicy(cwd=tmp_path, argv=("/usr/bin/true",), memory_limit_mib=0))[
            "memory_limit_mib"
        ]
        == 0
    )


@pytest.fixture
def linked(tmp_path: pathlib.Path) -> tuple[pathlib.Path, pathlib.Path]:
    """Make a workspace with a `.git`, and a link to it."""
    real, link = tmp_path / "real", tmp_path / "link"
    (real / ".git").mkdir(parents=True)
    link.symlink_to(real, target_is_directory=True)
    return real, link


@pytest.mark.parametrize("isolation", ["full", "partial"])
def test_a_confined_policy_names_the_workspace_and_protected_paths_by_their_real_paths(
    linked: tuple[pathlib.Path, pathlib.Path], isolation: kinds.IsolationLevel
) -> None:
    """The launcher resolved both itself, after agent6 had looked at them."""
    real, link = linked
    fields = _fields(
        kinds.JailPolicy(
            cwd=link, argv=("true",), isolation=isolation, extra_protect_paths=(link / ".git",)
        )
    )
    assert fields["cwd"] == str(real)
    assert fields["extra_protect_paths"] == [str(real / ".git")]


def test_an_unconfined_policy_keeps_the_workspace_as_given(
    linked: tuple[pathlib.Path, pathlib.Path],
) -> None:
    """In a container the path is the container's: a link of the host's there means nothing."""
    _real, link = linked
    fields = _fields(kinds.JailPolicy(cwd=link, argv=(), isolation="none"))
    assert fields["cwd"] == str(link)

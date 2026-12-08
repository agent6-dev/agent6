# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""Where the gitoxide twin of a local fetch may read the repository it fetches from."""

from __future__ import annotations

import pathlib
import sys

import pytest

from agent6 import errors, kinds
from agent6.vcs.git import ops as git_ops
from agent6.vcs.git import policy as git_policy
from agent6.vcs.gitoxide import helper


@pytest.mark.parametrize("isolation", ["full", "partial"])
def test_a_fetch_git_would_serve_from_a_jail_refuses_and_starts_no_helper(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, isolation: kinds.IsolationLevel
) -> None:
    """A workspace's clone is the model's to write; the helper reads on the host, unconfined."""
    started = tmp_path / "started"
    stub = tmp_path / "agent6-gitoxide"
    stub.write_text(f"#!{sys.executable}\nopen({str(started)!r}, 'w')\n", encoding="utf-8")
    stub.chmod(0o755)
    monkeypatch.setattr(helper, "HELPER", stub)
    sender = kinds.JailPolicy(cwd=tmp_path, argv=(), isolation=isolation)
    with (
        git_policy.use(git_policy.GitPolicy(backend="gitoxide")),
        pytest.raises(errors.OperatorError, match=f'"{isolation}" jail'),
    ):
        git_ops.fetch_branch(tmp_path, tmp_path / "clone", "HEAD:refs/x", sender=sender)
    assert not started.exists()

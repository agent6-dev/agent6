# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""Give every resolved config the same tool folders, whatever folders the host has.

The default `sandbox.tool_paths` names folders of the user who runs the tests, `/opt/pipx` and
`/usr/local`.
"""

from __future__ import annotations

import dataclasses
import pathlib
from collections.abc import Sequence

import pytest

from agent6.config import model as config_model
from agent6.tools import policy


def tool_folders(monkeypatch: pytest.MonkeyPatch, *folders: pathlib.Path) -> None:
    """Make `resolve_grants` hold these tool folders in place of the config's own.

    Args:
        monkeypatch: The test's patcher.
        *folders: The folders in use; none leaves every jail without a tool folder.
    """
    real = policy.resolve_grants

    def resolved(
        config: config_model.Config,
        root: pathlib.Path,
        *,
        server: tuple[str, Sequence[str], Sequence[str]] | None = None,
        shared_writes: Sequence[pathlib.Path] = (),
    ) -> policy.Grants:
        found = real(config, root, server=server, shared_writes=shared_writes)
        tools = tuple((folder, folder.resolve()) for folder in folders)
        return dataclasses.replace(found, tools=tools, skipped=())

    monkeypatch.setattr(policy, "resolve_grants", resolved)

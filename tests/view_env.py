# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""The dashboard of a foreground command, from its start to the operator's leave."""

from __future__ import annotations

import contextlib
import pathlib
from collections.abc import Generator

from agent6.ui.cli import live


@contextlib.contextmanager
def tui_session(
    session_dir: pathlib.Path, *, enabled: bool, config_paths: tuple[pathlib.Path, ...]
) -> Generator[None]:
    """Run the block under the dashboard and wait for it, as a command does around its locks."""
    view = live.View(config_paths)
    try:
        with view.over(session_dir, enabled):
            yield
    finally:
        view.leave("run")

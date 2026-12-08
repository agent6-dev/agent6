# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""The `python -m agent6.ui.tui --watch <session-dir>` entry point."""

from __future__ import annotations

import pytest

from agent6.ui.tui import __main__ as tui_entry


def test_a_watch_path_that_names_an_unknown_user_is_refused(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """`--watch '~user/...'` for an unknown user crashed with a RuntimeError traceback."""
    assert tui_entry.main(["--watch", "~agent6-no-such-user/x"]) == 2
    assert capsys.readouterr().err == "agent6 tui: no user named in '~agent6-no-such-user/x'\n"

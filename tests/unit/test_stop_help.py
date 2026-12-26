from __future__ import annotations

import pytest

from agent6.ui.cli import entry


def test_stop_help_names_the_children_wait_and_conditional_resume(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Stop help names the wait for a run's children and promises no run a resume point it lacks."""
    with pytest.raises(SystemExit) as caught:
        entry.main(["stop", "--help"])
    assert caught.value.code == 0
    text = " ".join(capsys.readouterr().out.split())
    assert "5s (30s while it drains children)" in text
    assert "A session `agent6 resume` accepts stays resumable." in text

# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""The conversation composer does not call every session a run.

One conversation view serves runs, plans and asks, so a fixed "continue the
run" is wrong two times in three, the same wording the web page had, on the
other surface.
"""

from __future__ import annotations

from agent6.ui.tui import composer


def test_a_finished_session_offers_to_continue_the_session() -> None:
    title, keys = composer.composer_labels("resume")
    assert "run" not in title, title
    assert "session" in title
    assert "resumes" in keys


def test_a_live_session_invites_a_message_without_listing_directives() -> None:
    title, _keys = composer.composer_labels("steer")
    assert title == "message the session"


def test_a_finished_run_asks_for_new_work() -> None:
    """The hint said Enter resumes on a finished run, where it sends the typed follow-up.

    A bare resume has nothing to continue there; it continues every other ended session and
    an undone run's fork, whose hint says so.
    """
    sends, resumes = "Enter sends · Ctrl-J newline", "Enter resumes · Ctrl-J newline"
    labels = composer.composer_labels
    assert labels("resume", needs_new_work=True) == ("what should it do next", sends)
    assert labels("resume") == ("continue this session", resumes)
    assert labels("resume", continue_as="f", needs_new_work=True) == ("continue as f", resumes)

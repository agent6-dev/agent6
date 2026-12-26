# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""An ended session whose next message starts a resume that asks about the changed tree."""

from __future__ import annotations

import pathlib
import subprocess
import time

from agent6.sessions import ipc_questions
from agent6.viewmodel import listing
from agent6.viewmodel.session import state as session_state
from tests.unit import test_driver_change as drivers
from tests.unit import test_session_role as roles

WAIT_S = 60.0


def ended(endpoint: drivers.Endpoint) -> pathlib.Path:
    """Run a session to its end under `dirty_tree = "ask"`, then edit a tracked file.

    Args:
        endpoint: The scripted provider, whose config the session reads.

    Returns:
        The session's directory.
    """
    endpoint.write('[git]\ndirty_tree = "ask"\n')
    assert drivers.run() == 0
    listed = subprocess.run(["git", "ls-files"], capture_output=True, text=True, check=True)
    with pathlib.Path(listed.stdout.splitlines()[0]).open("a", encoding="utf-8") as tracked:
        tracked.write("edited since\n")
    return roles.directory()


def asked(session_dir: pathlib.Path) -> str:
    """Return the id of the question that the resume waits on, "" for none yet."""
    pending = session_state.pending_questions(session_dir)
    return pending[-1].id if pending else ""


def answer(session_dir: pathlib.Path, choice: str) -> None:
    """Answer the question about the changed tree once the resume asks it.

    Args:
        session_dir: The session.
        choice: `stash`, `include` or `cancel`.
    """
    deadline = time.monotonic() + WAIT_S
    while not (question := asked(session_dir)):
        assert time.monotonic() < deadline, "the resume asked nothing"
        time.sleep(0.05)
    assert ipc_questions.write_question_answers(session_dir, question, [choice])


def wait_until_over(session_dir: pathlib.Path) -> None:
    """Wait until no worker holds the session."""
    deadline = time.monotonic() + WAIT_S
    while listing.session_is_live(session_dir):
        assert time.monotonic() < deadline, "the resume did not end"
        time.sleep(0.05)

# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""A search of journal entries and the project roster."""

from __future__ import annotations

import json
import pathlib

from agent6 import paths
from agent6.config import model as config_model
from agent6.sessions import layout
from agent6.tools import dispatch


def _session(
    state: pathlib.Path, sid: str, task: str, rows: list[dict[str, str]]
) -> layout.SessionLayout:
    session = layout.SessionLayout(state, sid)
    session.session_dir.mkdir(parents=True)
    session.manifest_path.write_text(json.dumps({"mode": "run", "user_task": task}))
    session.logs_path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    return session


def test_every_word_matches_one_entry_or_task(tmp_path: pathlib.Path) -> None:
    state = paths.state_dir(tmp_path)
    reader = dispatch.ToolDispatcher(root=tmp_path, config=config_model.Config(), state_dir=state)
    _session(state, "a", "Straße closed [x]", [])
    _session(state, "b", "notes", [{"type": "model.result", "text": "[X] along the straße"}])
    _session(state, "c", "straße", [{"type": "model.result", "text": "[x]"}])
    query = " STRASSE\t[X] "
    listed = reader.dispatch("read_session", {"query": query}).to_wire()["sessions"]
    assert {line for line in listed if line.startswith("[")} == {
        "[a] run: Straße closed [x]",
        "[b] run: notes",
    }
    assert reader.dispatch("read_session", {"id": "b", "query": query}).to_wire() == {
        "conversation": "#1 --:-- model: [X] along the straße"
    }
    assert reader.dispatch("read_session", {"id": "b", "query": "strasse #1"}).to_wire() == {
        "conversation": "#1 --:-- model: [X] along the straße"
    }
    assert reader.dispatch("read_session", {"query": "strasse #1"}).to_wire() == {"sessions": []}

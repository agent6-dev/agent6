# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""A search of journal entries and the project roster."""

from __future__ import annotations

import json
import os
import pathlib

from agent6 import paths
from agent6.config import model as config_model
from agent6.context import memory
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


def test_entry_previews_open_at_the_same_journal_number(tmp_path: pathlib.Path) -> None:
    state = paths.state_dir(tmp_path)
    reader = dispatch.ToolDispatcher(root=tmp_path, config=config_model.Config(), state_dir=state)
    long = "ß" * 210 + "TAG" + "z" * 210 + " label"
    _session(
        state,
        "a",
        "task label tag",
        [
            {"type": "tool.call", "name": "read_session"},
            {"type": "model.result", "text": "one tag"},
            {"type": "tool.result", "name": "read_session", "summary": "tag label"},
            {"type": "model.result", "text": long, "ts": "2026-12-05T14:19:33"},
            {"type": "steer.injected", "text": "label  \n\ttag again"},
            {"type": "tool.result", "name": "read_file", "summary": "tag LABEL"},
            {"type": "model.result", "text": "the fourth tag with a label"},
            {"type": "model.result", "text": "x" * (1 << 20)},
        ],
    )
    answer = reader.dispatch("read_session", {"query": "label tag"})
    assert answer.to_wire()["sessions"] == [
        "[a] run: task label tag",
        f"  #2 14:19 model: … {'ß' * 100}TAG{'z' * 97} …",
        "  #3 --:-- operator: label tag again",
        "  #4 --:-- tool: read_file result: tag LABEL",
        "  more matches from #5",
    ]
    assert answer.summary() == "1 session"
    assert (
        reader.dispatch("read_session", {"id": "a", "start": 5})
        .to_wire()["conversation"]
        .endswith("#5 --:-- model: the fourth tag with a label")
    )


def test_roster_budget_includes_the_cut_note(tmp_path: pathlib.Path) -> None:
    state = paths.state_dir(tmp_path)
    reader = dispatch.ToolDispatcher(root=tmp_path, config=config_model.Config(), state_dir=state)
    task = "x" * 120
    for i in range(4):
        session = _session(state, str(i), task, [])
        os.utime(session.session_dir, (i, i))
    for query in ("", "xx"):
        assert reader.dispatch("read_session", {"query": query, "max_chars": 500}).to_wire() == {
            "sessions": [
                *(f"[{i}] run: {task}" for i in (3, 2, 1)),
                "(only the 3 newest are shown; narrow with `query`)",
            ]
        }


def test_the_first_session_stays_on_a_short_page(tmp_path: pathlib.Path) -> None:
    state = paths.state_dir(tmp_path)
    reader = dispatch.ToolDispatcher(root=tmp_path, config=config_model.Config(), state_dir=state)
    older = _session(state, "older", "match", [])
    os.utime(older.session_dir, (1, 1))
    _session(state, "recent", "task", [{"type": "model.result", "text": "match" * 50}] * 3)
    lines = reader.dispatch("read_session", {"query": "match", "max_chars": 500}).to_wire()[
        "sessions"
    ]
    assert lines[0] == "[recent] run: task"
    assert lines[-1] == "(only the 1 newest are shown; narrow with `query`)"
    assert len("\n".join(lines)) <= 500


def test_facts_show_the_best_line_and_last_write_without_recording_a_read(
    tmp_path: pathlib.Path,
) -> None:
    state = paths.state_dir(tmp_path)
    reader = dispatch.ToolDispatcher(root=tmp_path, config=config_model.Config(), state_dir=state)
    store = memory.memory_dir(state)
    store.mkdir(exist_ok=True)
    (store / "both.md").write_text("red\n# The bLue house has a red roof.\n")
    (store / "split.md").write_text("heading\nred first\nblue next\n")
    (store / "plain.md").write_text("z" * ((1 << 20) - 2) + "redblue")
    (store / "no.md").write_text("blue")
    (store / "link.md").symlink_to(store / "both.md")
    memory.record_use(state, session="early", wrote=["both", "split"], read={}, when=0)
    memory.record_use(state, session="late", wrote=["both"], read={"split": 1}, when=86400)
    before = memory.use_path(state).read_bytes()
    result = reader.dispatch("read_session", {"query": "BLUE red"})
    assert result.to_wire() == {
        "sessions": [],
        "memory": [
            "both.md (written 1970-01-02 by late): # The bLue house has a red roof.",
            "split.md (written 1970-01-01 by early): red first",
            f"plain.md (no write recorded): {'z' * 199}…",
        ],
    }
    assert result.summary() == "0 sessions, 3 memory facts"
    assert memory.use_path(state).read_bytes() == before
    assert reader.dispatch("read_session", {}).to_wire() == {"sessions": []}
    store.rename(state / "outside")
    store.symlink_to(state / "outside", target_is_directory=True)
    assert reader.dispatch("read_session", {"query": "red"}).to_wire() == {"sessions": []}


def test_fact_count_and_page_budget(tmp_path: pathlib.Path) -> None:
    state = paths.state_dir(tmp_path)
    reader = dispatch.ToolDispatcher(root=tmp_path, config=config_model.Config(), state_dir=state)
    for i in range(11):
        memory.add(state, f"entry-{i:02}", "fact" * 50)
    _session(state, "a", "one fact", [])
    _session(state, "b", "two facts " + "x" * 110, [])
    _session(state, "c", "more facts " + "y" * 110, [])
    result = reader.dispatch("read_session", {"query": "fact"})
    assert result.summary() == "3 sessions, 10 memory facts"
    assert (
        result.to_wire()["memory"][-1]
        == "(only the 10 last written are shown; narrow with `query`)"
    )
    result = reader.dispatch("read_session", {"query": "fact", "max_chars": 500})
    wire = result.to_wire()
    assert len("\n".join(wire["memory"] + wire["sessions"])) <= 500
    assert result.summary() == "1 session, 1 memory fact"
    assert wire["sessions"][-1] == "(only the 1 newest are shown; narrow with `query`)"

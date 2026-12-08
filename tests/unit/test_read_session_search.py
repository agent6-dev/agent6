# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""A search of journal entries and the project roster."""

from __future__ import annotations

import json
import os
import pathlib

import pytest

from agent6 import paths
from agent6.config import model as config_model
from agent6.context import memory
from agent6.harness import toolset
from agent6.sessions import layout
from agent6.tools import dispatch, schema, tool_errors


def _session(
    state: pathlib.Path,
    sid: str,
    task: str,
    rows: list[dict[str, str]],
    *,
    parent: str = "",
    bucket: str = "runs",
) -> layout.SessionLayout:
    session = layout.SessionLayout(state, sid, subdir=bucket)
    session.session_dir.mkdir(parents=True)
    session.manifest_path.write_text(
        json.dumps(
            {
                "mode": "reviewer" if bucket == "reviewers" else "run",
                "user_task": task,
                "parallel": {"parent": parent} if parent else None,
            }
        )
    )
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
    linked = reader.dispatch("read_session", {"query": "red"}).to_wire()["memory"]
    assert [line.split(" ", 1)[0] for line in linked] == ["both.md", "split.md", "plain.md"]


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


@pytest.mark.parametrize("clone", [False, True])
def test_off_lists_and_opens_only_the_bound_session_and_its_children(
    tmp_path: pathlib.Path, clone: bool
) -> None:
    record_state = paths.state_dir(tmp_path / "origin")
    work = tmp_path / ("clone" if clone else "origin")
    work.mkdir()
    local = paths.state_dir(work)
    me = _session(
        record_state, "worker", "scan", [{"type": "model.result", "text": "a note"}], parent="older"
    )
    child = _session(
        record_state,
        "check",
        "review",
        [{"type": "steer.injected", "text": "other note"}],
        parent="worker",
        bucket="reviewers",
    )
    for sid, parent in (("older", ""), ("worker-p1-l1", "older"), ("nested", "check")):
        _session(
            record_state,
            sid,
            "note",
            [{"type": "model.result", "text": "private note"}],
            parent=parent,
        )
    linked = _session(record_state, "linked", "note", [])
    linked.manifest_path.unlink()
    linked.manifest_path.symlink_to(child.manifest_path)
    memory.add(local, "hidden", "a note")
    reader = dispatch.ToolDispatcher(
        root=work,
        state_dir=local,
        session_dir=me.session_dir,
        config=config_model.Config.model_validate({"harness": {"memory": "off"}}),
    )
    os.utime(me.session_dir, (1, 1))
    assert reader.dispatch("read_session", {}).to_wire() == {
        "sessions": ["[check] reviewer: review", "[worker] run: scan"]
    }
    assert reader.dispatch("read_session", {"query": "note"}).to_wire() == {
        "sessions": [
            "[check] reviewer: review",
            "  #1 --:-- operator: other note",
            "[worker] run: scan",
            "  #1 --:-- model: a note",
        ]
    }
    for sid in (me.session_id, child.session_id):
        assert "note" in reader.dispatch("read_session", {"id": sid}).to_wire()["conversation"]
    for sid in ("older", "worker-p1-l1", "nested", "linked", "absent", "../worker"):
        with pytest.raises(tool_errors.ToolError) as error:
            reader.dispatch("read_session", {"id": sid})
        assert (
            str(error.value)
            == f'session {sid!r} is not readable in this run (harness.memory = "off")'
        )


def test_off_without_a_bound_session_lists_nothing(tmp_path: pathlib.Path) -> None:
    state = paths.state_dir(tmp_path)
    _session(state, "unrelated", "task", [])
    reader = dispatch.ToolDispatcher(
        root=tmp_path,
        state_dir=state,
        config=config_model.Config.model_validate({"harness": {"memory": "off"}}),
    )
    assert reader.dispatch("read_session", {}).to_wire() == {"sessions": []}
    with pytest.raises(tool_errors.ToolError, match="not readable in this run"):
        reader.dispatch("read_session", {"id": "unrelated"})


@pytest.mark.parametrize("value", ["write", "read", "off"])
def test_read_session_description_follows_its_scope(tmp_path: pathlib.Path, value: str) -> None:
    reader = dispatch.ToolDispatcher(
        root=tmp_path,
        state_dir=paths.state_dir(tmp_path),
        config=config_model.Config.model_validate({"harness": {"memory": value}}),
    )
    actual = next(
        t.description for t in toolset.tool_definitions(reader) if t.name == "read_session"
    )
    expected = schema.ReadSessionInput.TOOL_DESCRIPTION
    if value == "off":
        expected = expected.split("Without an id,")[0] + (
            "Without an id, list this session and its children. Other sessions and memory facts"
            ' are not readable in this run (`harness.memory = "off"`).'
        )
    assert actual == expected

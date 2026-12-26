# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""A search of journal entries and the project roster."""

from __future__ import annotations

import json
import os
import pathlib
import re
import shlex
import subprocess
import sys
import time
from typing import Any

import pytest

from agent6 import paths
from agent6.config import model as config_model
from agent6.context import memory
from agent6.harness import toolset
from agent6.sandbox import ripgrep
from agent6.sessions import layout
from agent6.tools import dispatch, schema, session_search, sessions, tool_errors

_ONE_LINE = "invalid arguments: arguments: with regex, query is one line of 1 to 1000 characters"
_NO_RG = (
    "regex needs ripgrep: this install bundles no rg and PATH holds none;"
    " without regex, query matches words"
)
_NO_TIME = "ripgrep used the 10 s one search gets; an id, kinds or a simpler pattern shortens it"
_OVERSIZE = "(scan incomplete: one or more journal records over 1 MiB omitted)"


@pytest.fixture
def rg() -> str:
    """Return the `rg` agent6 starts: a checkout has one only when PATH does."""
    found = ripgrep.path()
    if found is None:
        pytest.skip("this install bundles no rg and PATH holds none")
    return found


def _open_descriptors() -> set[str]:
    """Name this process's open descriptors; agent6's own `full` jail has no /dev/fd."""
    folder = pathlib.Path("/dev/fd")
    return {
        fd.name for fd in (folder if folder.is_dir() else pathlib.Path("/proc/self/fd")).iterdir()
    }


def _stand_in(folder: pathlib.Path, script: str) -> pathlib.Path:
    """Put a program named `rg` in the folder."""
    program = folder / "rg"
    program.write_text(script)
    program.chmod(0o755)
    return program


def _session(
    state: pathlib.Path,
    sid: str,
    task: str,
    rows: list[dict[str, Any]],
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


def test_the_description_says_what_regex_makes_of_query(tmp_path: pathlib.Path) -> None:
    reader = dispatch.ToolDispatcher(
        root=tmp_path, state_dir=paths.state_dir(tmp_path), config=config_model.Config()
    )
    (offered,) = [
        t.description for t in toolset.tool_definitions(reader) if t.name == "read_session"
    ]
    assert offered == (
        "Read numbered journal entries by session id, oldest first. `start` is the first"
        " eligible entry number; `limit` caps matches. `kinds` selects speakers or tools;"
        " `query` matches an entry that holds every one of its words, in any order, ignoring case."
        " With `regex`, `query` is one ripgrep regular expression, matched case-sensitively"
        " within a line."
        " Tool entries show recorded arguments and result summaries, up to 200 characters per"
        " value. `max_chars` bounds the page; `next_start` names the next match."
        " Without an id, list the 40 newest sessions. With `query` the list holds the"
        " sessions that match, each with its first three matching entries by number, then the"
        " memory facts that match, each with the session that wrote it last."
    )
    assert schema.ReadSessionInput.FAMILY_DESCRIPTION.startswith(offered.split(" Without an id")[0])


@pytest.mark.parametrize(
    "query",
    ["", "x" * 1001, "a\nb", "a\rb", "a\ud800b"],
    ids=["empty", "1001 characters", "line feed", "carriage return", "lone surrogate"],
)
def test_regex_refuses_a_query_that_is_not_one_line(tmp_path: pathlib.Path, query: str) -> None:
    """Each would reach ripgrep as no pattern, as two patterns, or as no UTF-8 at all."""
    state = paths.state_dir(tmp_path)
    reader = dispatch.ToolDispatcher(root=tmp_path, config=config_model.Config(), state_dir=state)
    with pytest.raises(tool_errors.ToolError) as error:
        reader.dispatch("read_session", {"query": query, "regex": True})
    assert str(error.value) == _ONE_LINE
    assert reader.dispatch("read_session", {"query": query}).to_wire() == {"sessions": []}


def test_regex_takes_a_query_of_1000_characters() -> None:
    args = schema.ReadSessionInput.model_validate({"query": "\U0001d11e" * 1000, "regex": True})
    assert args.regex and len(args.query) == schema.REGEX_QUERY_MAX == 1000


def test_find_yields_each_matching_item_once_with_the_offset_of_its_first_match(rg: str) -> None:
    """An offset counts characters in the whole text; ripgrep's column counts bytes in a line."""
    texts = [
        "needle first",
        "none",
        "two\nneedle, needle\nneedle",
        "é\ud800 needle",
        "a:b\rc:needle",
        "\x00 needle",
    ]
    before = _open_descriptors()
    found = list(session_search.Regex("needle", rg).find(texts, str))
    assert found == [(texts[0], 0), (texts[2], 4), (texts[3], 3), (texts[4], 6), (texts[5], 2)]
    assert _open_descriptors() == before
    # 4,001 bytes of pattern reach ripgrep through the pipe.
    assert list(session_search.Regex("\U0001d11e" * 1000, rg).find(texts, str)) == []


def test_a_text_is_its_lines_and_an_empty_text_is_one_empty_line(rg: str) -> None:
    """A text's final newline ends its last line: it adds no empty line for `^$` to match."""
    texts = list(enumerate(["", "a\n", "b\n\nc", ""]))
    found = session_search.Regex("^$", rg).find(texts, lambda numbered: numbered[1])
    assert [(index, offset) for (index, _), offset in found] == [(0, 0), (2, 2), (3, 0)]


def test_find_runs_ripgrep_once_a_batch_and_stops_with_its_caller(
    tmp_path: pathlib.Path, rg: str
) -> None:
    """A batch holds up to 4 MiB of text, and a larger item is a batch of its own."""
    runs = tmp_path / "runs"
    counted = _stand_in(
        tmp_path, f'#!/bin/sh\necho run >> {shlex.quote(str(runs))}\nexec {shlex.quote(rg)} "$@"\n'
    )
    mib = 1 << 20
    half = "x" * (3 * mib // 2)
    texts = [half + " needle", half, "needle " + half, "y" * (5 * mib) + "\nneedle", "small needle"]
    found = session_search.Regex("needle", str(counted)).find(
        list(enumerate(texts)), lambda numbered: numbered[1]
    )
    assert next(found)[1] == len(half) + 1
    assert runs.read_text() == "run\n"
    assert [(index, offset) for (index, _), offset in found] == [(2, 0), (3, 5 * mib + 1), (4, 6)]
    assert runs.read_text() == "run\n" * 4


def test_ripgrep_reads_a_query_that_looks_like_an_option_as_text(rg: str) -> None:
    for query, text in (("--files", "x --files"), ("-e x", "q -e x")):
        assert list(session_search.Regex(query, rg).find(["none", text], str)) == [(text, 2)]


@pytest.mark.skipif(
    not pathlib.Path("/proc/self/environ").exists(), reason="the stand-in reads /proc"
)
def test_the_query_reaches_ripgrep_on_a_pipe_and_in_no_argument(tmp_path: pathlib.Path) -> None:
    """Argv is fixed, the environment empty, and the pipe the one descriptor passed down."""
    record = tmp_path / "record.json"
    recorder = _stand_in(
        tmp_path,
        f"#!{sys.executable} -I\n"
        "import json, os, sys\n"
        "fds = [fd for fd in range(3, 256) if os.path.exists(f'/proc/self/fd/{fd}')]\n"
        "with open('/proc/self/environ', 'rb') as file:\n"
        "    environ = file.read().decode()\n"
        "with open(sys.argv[8], encoding='utf-8') as file:\n"
        "    pattern = file.read()\n"
        "seen = [sys.argv[1:], environ, fds, pattern, sys.stdin.read()]\n"
        f"with open({str(record)!r}, 'w', encoding='utf-8') as file:\n"
        "    json.dump(seen, file)\n"
        "sys.exit(1)\n",
    )
    query = "--pcre2 $HOME (needle)"
    assert list(session_search.Regex(query, str(recorder)).find(["one", "two\nlines"], str)) == []
    args, environ, fds, pattern, stdin = json.loads(record.read_text())
    # agent6's own `full` jail has no /dev/fd.
    folder = "/dev/fd" if pathlib.Path("/dev/fd").is_dir() else "/proc/self/fd"
    assert args == [
        *("--no-config", "--text", "--regex-size-limit=10M", "--dfa-size-limit=10M"),
        *("--line-number", "--column", "--file", f"{folder}/{fds[0]}", "-"),
    ]
    assert (environ, len(fds)) == ("", 1)
    assert (pattern, stdin) == (query + "\n", "one\ntwo\nlines\n")


def test_a_pattern_ripgrep_refuses_is_the_error_without_the_pcre2_hint(rg: str) -> None:
    look_around = (
        "rg: regex parse error:\n    (?:a(?=b))\n        ^^^\n"
        "error: look-around, including look-ahead and look-behind, is not supported"
    )
    too_large = "rg: compiled regex exceeds size limit of 10485760"
    for query, said in (("a(?=b)", look_around), (r"\pL{1000}", too_large)):
        with pytest.raises(tool_errors.ToolError) as error:
            list(session_search.Regex(query, rg).find(["ab"], str))
        assert str(error.value) == f"ripgrep exit 2: {said}"


@pytest.mark.parametrize(
    ("script", "said"),
    [
        ("#!/bin/sh\nexit 3\n", "ripgrep exit 3"),
        ("#!/bin/sh\nkill -TERM $$\n", "ripgrep was killed by signal 15"),
        (
            "#!/bin/sh\nprintf 'two\\nlines\\n\\nhint\\n' >&2\nexit 2\n",
            "ripgrep exit 2: two\nlines",
        ),
        ("#!/bin/sh\nprintf '%0600d' 0 >&2\nexit 2\n", "ripgrep exit 2: " + "0" * 500),
        (
            "a text the system does not start\n",
            "ripgrep did not start: {rg}: Exec format error; without regex, query matches words",
        ),
    ],
    ids=["silent exit", "signal", "first paragraph", "500 characters", "no start"],
)
def test_a_ripgrep_that_fails_says_how(tmp_path: pathlib.Path, script: str, said: str) -> None:
    program = _stand_in(tmp_path, script)
    before = _open_descriptors()
    with pytest.raises(tool_errors.ToolError) as error:
        list(session_search.Regex("x", str(program)).find(["x"], str))
    assert str(error.value) == said.format(rg=program)
    assert _open_descriptors() == before


def test_a_run_past_the_calls_time_is_killed_and_no_run_follows(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`exec` keeps the stand-in one process: a shell's child would outlive the kill."""
    pid = tmp_path / "pid"
    program = _stand_in(tmp_path, f"#!/bin/sh\necho $$ > {shlex.quote(str(pid))}\nexec sleep 30\n")
    starts: list[Any] = []
    start = subprocess.Popen

    def counted(*args: Any, **kwargs: Any) -> subprocess.Popen[bytes]:
        starts.append(args)
        return start(*args, **kwargs)

    monkeypatch.setattr(subprocess, "Popen", counted)
    regex = session_search.Regex("x", str(program), left=1.0)
    before = _open_descriptors()
    began = time.monotonic()
    for _ in range(2):
        with pytest.raises(tool_errors.ToolError) as error:
            list(regex.find(["x"], str))
        assert str(error.value) == _NO_TIME
    # The sleep would end by itself after 30 s, and a second run would start a second program.
    assert time.monotonic() - began < 15
    assert len(starts) == 1
    assert _open_descriptors() == before
    with pytest.raises(ProcessLookupError):
        os.kill(int(pid.read_text()), 0)


def test_the_sessions_of_one_call_share_its_ripgrep_time(tmp_path: pathlib.Path) -> None:
    """Three runs of 0.3 s do not fit 0.7 s: the time is the call's, not each session's."""
    state = paths.state_dir(tmp_path)
    for sid in "abc":
        _session(state, sid, "task", [])
    regex = session_search.Regex(
        "x", str(_stand_in(tmp_path, "#!/bin/sh\nexec sleep 0.3\n")), left=0.7
    )
    with pytest.raises(tool_errors.ToolError) as error:
        sessions.roster(state, "x", regex=regex)
    assert str(error.value) == _NO_TIME
    assert regex.left == 0


def test_a_ripgrep_the_system_does_not_start_is_no_unreadable_journal(
    tmp_path: pathlib.Path, ripgrep_dir: pathlib.Path
) -> None:
    """The readers catch OSError around their file reads: the start's must not end there."""
    state = paths.state_dir(tmp_path)
    reader = dispatch.ToolDispatcher(root=tmp_path, config=config_model.Config(), state_dir=state)
    program = _stand_in(ripgrep_dir, "a text the system does not start\n")
    said = (
        f"ripgrep did not start: {program}: Exec format error; without regex, query matches words"
    )
    listed = {"query": "note", "regex": True}
    memory.add(state, "fact", "a note")
    with pytest.raises(tool_errors.ToolError) as error:
        reader.dispatch("read_session", listed)
    assert str(error.value) == said
    _session(state, "a", "task", [{"type": "model.result", "text": "a note"}])
    for call in (listed, {"id": "a", **listed}):
        with pytest.raises(tool_errors.ToolError) as error:
            reader.dispatch("read_session", call)
        assert str(error.value) == said


def test_regex_without_ripgrep_is_refused_before_a_record_is_read(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, ripgrep_dir: pathlib.Path
) -> None:
    """The refusal names the way on: the same query without `regex` answers."""
    state = paths.state_dir(tmp_path)
    reader = dispatch.ToolDispatcher(root=tmp_path, config=config_model.Config(), state_dir=state)
    _session(state, "a", "note task", [{"type": "model.result", "text": "a note"}])
    monkeypatch.setenv("PATH", str(tmp_path / "empty"))
    assert not list(ripgrep_dir.iterdir())
    for call in ({"query": "note"}, {"id": "a", "query": "note"}, {"id": "absent", "query": "x"}):
        with pytest.raises(tool_errors.ToolError) as error:
            reader.dispatch("read_session", {**call, "regex": True})
        assert str(error.value) == _NO_RG
    assert reader.dispatch("read_session", {"query": "note"}).to_wire() == {
        "sessions": ["[a] run: note task", "  #1 --:-- model: a note"]
    }
    assert reader.dispatch("read_session", {"id": "a", "query": "note"}).to_wire() == {
        "conversation": "#1 --:-- model: a note"
    }


def test_a_regex_matches_within_a_body_line_and_never_the_entry_prefix(
    tmp_path: pathlib.Path, rg: str
) -> None:
    """`^` is the start of a body line: `#N HH:MM kind:` is no part of the searched text."""
    state = paths.state_dir(tmp_path)
    reader = dispatch.ToolDispatcher(root=tmp_path, config=config_model.Config(), state_dir=state)
    rows = ["alpha\nbeta gamma", "#1 alpha, then beta"]
    _session(state, "a", "task", [{"type": "model.result", "text": text} for text in rows])
    first, second = (f"#{n} --:-- model: {text}" for n, text in enumerate(rows, 1))

    def read(query: str) -> str:
        page = reader.dispatch("read_session", {"id": "a", "query": query, "regex": True})
        return page.to_wire()["conversation"]

    assert read("^beta") == first
    assert read("^#1") == second
    assert read("alpha.*beta") == second
    assert read("beta") == f"{first}\n{second}"
    for query in ("^#2", "model:", "Alpha"):
        assert read(query) == "(no matching entries)"
    assert reader.dispatch("read_session", {"query": "^beta", "regex": True}).to_wire() == {
        "sessions": ["[a] run: task", "  #1 --:-- model: alpha beta gamma"]
    }


def test_a_regex_matches_an_answer_line_with_its_question(tmp_path: pathlib.Path, rg: str) -> None:
    """Each question and its answer are one line of the entry, so one pattern spans both."""
    state = paths.state_dir(tmp_path)
    reader = dispatch.ToolDispatcher(root=tmp_path, config=config_model.Config(), state_dir=state)
    asked = [{"question": "Which port?"}, {"question": "Which host?"}]
    rows: list[dict[str, Any]] = [
        {"type": "question.prompt", "id": "question-1", "questions": asked},
        {"type": "question.answer", "id": "question-1", "answers": ["8080", "localhost"]},
    ]
    _session(state, "a", "task", rows)
    entry = '#1 --:-- operator: answer to "Which port?": 8080\nanswer to "Which host?": localhost'

    def read(query: str) -> str:
        call = {"id": "a", "query": query, "regex": True, "kinds": ["operator"]}
        return reader.dispatch("read_session", call).to_wire()["conversation"]

    assert read(r"port.*8080$") == read("^answer to .*host.*local") == entry
    assert read("port.*localhost") == "(no matching entries)"


def test_regex_previews_show_the_match_and_open_at_the_same_journal_number(
    tmp_path: pathlib.Path, rg: str
) -> None:
    """A window sits at the match, after the runs of whitespace before it are joined."""
    state = paths.state_dir(tmp_path)
    reader = dispatch.ToolDispatcher(root=tmp_path, config=config_model.Config(), state_dir=state)
    _session(
        state,
        "a",
        "TAG-0 task",
        [
            {"type": "tool.call", "name": "read_session"},
            {"type": "model.result", "text": "one TAG-1"},
            {
                "type": "model.result",
                "text": "ß" * 210 + "TAG-2" + "z" * 210,
                "ts": "2026-12-05T14:19",
            },
            {"type": "steer.injected", "text": "a  \n" * 150 + "TAG-3" + " z" * 150},
            {"type": "model.result", "text": "no tag"},
            {"type": "tool.result", "name": "read_file", "summary": "TAG-4 read"},
            {"type": "model.result", "text": "the fifth, TAG-5"},
        ],
    )
    listed = [
        "[a] run: TAG-0 task",
        "  #1 --:-- model: one TAG-1",
        f"  #2 14:19 model: … {'ß' * 100}TAG-2{'z' * 95} …",
        f"  #3 --:-- operator: … {'a ' * 50}TAG-3{' z' * 47}  …",
        "  more matches from #5",
    ]
    # A task that matches takes none of the three previews.
    for query in ("TAG-[1-5]", r"TAG-\d"):
        answer = reader.dispatch("read_session", {"query": query, "regex": True})
        assert answer.to_wire() == {"sessions": listed}
        assert answer.summary() == "1 session"
    page = reader.dispatch("read_session", {"id": "a", "start": 5, "query": "TAG", "regex": True})
    assert page.to_wire()["conversation"].splitlines() == [
        "#5 --:-- tool: read_file result: TAG-4 read",
        "#6 --:-- model: the fifth, TAG-5",
    ]


def test_a_session_matches_a_regex_by_its_task_alone_with_and_without_a_journal(
    tmp_path: pathlib.Path, rg: str
) -> None:
    """The task rides the journal's first run: a journal that cannot be read must not lose it."""
    state = paths.state_dir(tmp_path)
    reader = dispatch.ToolDispatcher(root=tmp_path, config=config_model.Config(), state_dir=state)
    read = _session(state, "read", "fix the Parser", [{"type": "model.result", "text": "none"}])
    lost = _session(state, "lost", "fix the Parser too", [])
    lost.logs_path.unlink()
    cut = _session(state, "cut", "word " * 30 + "Parser", [])
    for age, session in enumerate((cut, read, lost)):
        os.utime(session.session_dir, (age, age))
    assert reader.dispatch(
        "read_session", {"query": "Parser( too)?$", "regex": True}
    ).to_wire() == {"sessions": ["[lost] run: fix the Parser too", "[read] run: fix the Parser"]}
    # The task is the line the list shows: 120 characters, the cut marked.
    assert reader.dispatch("read_session", {"query": "word…$", "regex": True}).to_wire() == {
        "sessions": [f"[cut] run: {('word ' * 30)[:119]}…"]
    }


def test_a_regex_of_spaces_is_a_pattern_where_blank_words_are_no_query(
    tmp_path: pathlib.Path, rg: str
) -> None:
    """A blank query lists every session and no fact; a blank regex searches for its space."""
    state = paths.state_dir(tmp_path)
    reader = dispatch.ToolDispatcher(root=tmp_path, config=config_model.Config(), state_dir=state)
    for age, task in enumerate(("oneword", "two words")):
        os.utime(_session(state, task[:3], task, []).session_dir, (age, age))
    store = memory.memory_dir(state)
    store.mkdir(exist_ok=True)
    (store / "spaced.md").write_text("nospace\na fact\n")
    assert reader.dispatch("read_session", {"query": " ", "regex": True}).to_wire() == {
        "sessions": ["[two] run: two words"],
        "memory": ["spaced.md (no write recorded): a fact"],
    }
    assert reader.dispatch("read_session", {"query": " "}).to_wire() == {
        "sessions": ["[two] run: two words", "[one] run: oneword"]
    }


def test_a_fact_matches_a_regex_by_one_line_and_names_its_writer(
    tmp_path: pathlib.Path, rg: str
) -> None:
    state = paths.state_dir(tmp_path)
    reader = dispatch.ToolDispatcher(root=tmp_path, config=config_model.Config(), state_dir=state)
    store = memory.memory_dir(state)
    store.mkdir(exist_ok=True)
    (store / "both.md").write_text("red\n# The bLue house has a red roof.\n")
    (store / "split.md").write_text("heading\nred first\nblue next\n")
    (store / "long.md").write_text("z" * 300 + " red roof\n")
    (store / "dos.md").write_bytes(b"a dos line\r\nthe next\r\n")
    (store / "no.md").write_text("blue roof")
    memory.record_use(state, session="early", wrote=["both", "split"], read={}, when=0)
    memory.record_use(state, session="late", wrote=["both"], read={"split": 1}, when=86400)
    before = memory.use_path(state).read_bytes()
    result = reader.dispatch(
        "read_session", {"query": r"^# .*bLue.*roof\.$|^red f|z red|dos line$", "regex": True}
    )
    assert result.to_wire() == {
        "sessions": [],
        "memory": [
            "both.md (written 1970-01-02 by late): # The bLue house has a red roof.",
            "split.md (written 1970-01-01 by early): red first",
            "dos.md (no write recorded): a dos line",
            f"long.md (no write recorded): {'z' * 199}…",
        ],
    }
    assert result.summary() == "0 sessions, 4 memory facts"
    assert memory.use_path(state).read_bytes() == before
    # A fact's final newline adds no empty line.
    assert reader.dispatch("read_session", {"query": "^$", "regex": True}).to_wire() == {
        "sessions": []
    }


def test_kinds_start_limit_and_next_start_page_a_regex_search(
    tmp_path: pathlib.Path, rg: str
) -> None:
    state = paths.state_dir(tmp_path)
    reader = dispatch.ToolDispatcher(root=tmp_path, config=config_model.Config(), state_dir=state)
    said = [
        ("session.start", "user_task", "Keep [a].", "2026-07-31T12:31:07+00:00"),
        ("model.result", "text", "Check [a].", "2026-07-31T12:32:18+00:00"),
        ("steer.injected", "text", "Use [A].", "2026-07-31T12:31:59+00:00"),
        ("steer.parent", "text", "Also [a].", ""),
        ("model.result", "text", "No bracket.", ""),
    ]
    rows = [{"type": kind, field: text, "ts": ts} for kind, field, text, ts in said]
    _session(state, "a", "task", [{**rows[0], "task_source": "operator"}, *rows[1:]])
    task, own, steer, parent = (
        "#1 12:31 operator: Keep [a].",
        "#2 12:32 model: Check [a].",
        "#3 12:31 operator: Use [A].",
        "#4 --:-- parent: Also [a].",
    )

    def read(**filters: object) -> dict[str, object]:
        call = {"id": "a", "query": r"\[[aA]\]\.$", "regex": True, **filters}
        return reader.dispatch("read_session", call).to_wire()

    assert read() == {"conversation": "\n".join((task, own, steer, parent))}
    assert read(kinds=["operator"], limit=1) == {"conversation": task, "next_start": 3}
    assert read(start=3, kinds=["operator"]) == {"conversation": steer}
    assert read(start=2, limit=2) == {"conversation": f"{own}\n{steer}", "next_start": 4}
    assert read(kinds=["tool"]) == {"conversation": "(no matching entries)"}
    assert read(max_chars=500, limit=3) == {
        "conversation": "\n".join((task, own, steer)),
        "next_start": 4,
    }


def test_a_regex_page_notes_a_skipped_record_only_before_its_end(
    tmp_path: pathlib.Path, rg: str
) -> None:
    """`find` reads a batch ahead of the page: a record over 1 MiB after its end adds no note."""
    state = paths.state_dir(tmp_path)
    reader = dispatch.ToolDispatcher(root=tmp_path, config=config_model.Config(), state_dir=state)
    hit = {"type": "model.result", "text": "hit"}
    _session(
        state, "a", "task", [hit, hit, hit, hit, {"type": "model.result", "text": "x" * (1 << 20)}]
    )
    lines = [f"#{number} --:-- model: hit" for number in range(1, 5)]

    def read(**call: object) -> dict[str, object]:
        return reader.dispatch("read_session", {"query": "hit", **call}).to_wire()

    calls: list[dict[str, object]] = [{"id": "a", "limit": 3}, {"id": "a"}, {}]
    for call in calls:
        assert read(regex=True, **call) == read(**call)
    assert read(regex=True, id="a", limit=3) == {
        "conversation": "\n".join(lines[:3]),
        "next_start": 4,
    }
    assert read(regex=True, id="a") == {"conversation": "\n".join((_OVERSIZE, *lines))}
    assert read(regex=True) == {
        "sessions": [
            "[a] run: task",
            *(f"  {line}" for line in lines[:3]),
            "  more matches from #4",
        ]
    }
    assert read(regex=True, query="miss") == {"sessions": [_OVERSIZE]}


def test_off_sends_ripgrep_only_the_bound_session_and_its_children(
    tmp_path: pathlib.Path, ripgrep_dir: pathlib.Path
) -> None:
    """The family is selected first: no other session's text and no fact reaches ripgrep."""
    state = paths.state_dir(tmp_path)
    me = _session(
        state, "worker", "scan", [{"type": "model.result", "text": "a note"}], parent="older"
    )
    _session(
        state,
        "check",
        "review",
        [{"type": "steer.injected", "text": "other note"}],
        parent="worker",
        bucket="reviewers",
    )
    for sid, parent in (("older", ""), ("worker-p1-l1", "older"), ("nested", "check")):
        text = f"private note of {sid}"
        _session(state, sid, text, [{"type": "model.result", "text": text}], parent=parent)
    memory.add(state, "hidden", "a hidden note")
    sent = tmp_path / "sent"
    _stand_in(ripgrep_dir, f"#!/bin/sh\ncat >> {shlex.quote(str(sent))}\nexit 1\n")
    off, on = (
        dispatch.ToolDispatcher(
            root=tmp_path,
            state_dir=state,
            session_dir=me.session_dir,
            config=config_model.Config.model_validate({"harness": {"memory": value}}),
        )
        for value in ("off", "write")
    )
    os.utime(me.session_dir, (1, 1))
    family = "review\nother note\nscan\na note\n"
    assert off.dispatch("read_session", {"query": "note", "regex": True}).to_wire() == {
        "sessions": []
    }
    assert sent.read_text() == family
    for sid in ("older", "worker-p1-l1", "nested", "absent"):
        with pytest.raises(tool_errors.ToolError, match="not readable in this run"):
            off.dispatch("read_session", {"id": sid, "query": "note", "regex": True})
    assert sent.read_text() == family
    # With memory on the same call sends the rest: the stand-in records what it is sent.
    sent.unlink()
    on.dispatch("read_session", {"query": "note", "regex": True})
    assert sorted(set(re.findall(r"private note of \S+|a hidden note", sent.read_text()))) == [
        "a hidden note",
        "private note of nested",
        "private note of older",
        "private note of worker-p1-l1",
    ]

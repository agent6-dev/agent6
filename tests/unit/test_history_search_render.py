# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""`agent6 history search` renders readable windowed hits, not raw JSON lines."""

from __future__ import annotations

import base64
import hashlib
import json
import pathlib
import tracemalloc

import pytest

from agent6 import paths
from agent6.sandbox import ripgrep
from agent6.sessions import layout as sessions_layout
from agent6.ui.cli import common, history_cmds
from agent6.viewmodel import format, listing

needs_rg = pytest.mark.skipif(
    ripgrep.path() is None, reason="this install bundles no rg and PATH holds none"
)


@needs_rg
@pytest.mark.parametrize("query", ["NEEDLE", "absent"])
def test_search_read_error_keeps_hits_and_reports_incomplete(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    query: str,
) -> None:
    """A disappearing search target must not discard other sessions' matches."""
    monkeypatch.chdir(tmp_path)
    state_home = tmp_path / "state"
    monkeypatch.setenv("XDG_STATE_HOME", str(state_home))
    state_dir = paths.state_dir(tmp_path)
    assert state_dir.is_relative_to(state_home)
    runs = state_dir / sessions_layout.SESSIONS_ROOT / "runs"
    saved = runs / "saved-record"
    saved.mkdir(parents=True)
    (saved / "logs.jsonl").write_text(
        json.dumps({"type": "session.stop", "summary": "NEEDLE survived"}) + "\n",
        encoding="utf-8",
    )
    vanished = runs / "vanished-record"
    vanished.mkdir()
    discover = common.all_session_dirs

    def discover_then_remove(cwd: pathlib.Path) -> list[pathlib.Path]:
        targets = discover(cwd)
        vanished.rmdir()
        return targets

    monkeypatch.setattr(common, "all_session_dirs", discover_then_remove)
    assert history_cmds._cmd_history_search(query, fixed=True, session_id="") == 2
    output = capsys.readouterr()
    if query == "NEEDLE":
        assert "NEEDLE survived" in output.out
        assert "1 matching line in 1 session" in output.out
    else:
        assert output.out == ""
    assert "no matches" not in output.out
    assert "search incomplete: some files were not read." in output.err
    assert str(vanished) in output.err
    assert "No such file or directory" in output.err


@needs_rg
def test_search_reports_a_bad_pattern_once(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """A bad pattern read as unread files, and a second ripgrep refused it again."""
    monkeypatch.chdir(tmp_path)
    layout = sessions_layout.SessionLayout(paths.state_dir(tmp_path), "bad-pattern")
    layout.ensure()
    layout.logs_path.write_text('{"type": "session.start"}\n', encoding="utf-8")
    transcript = layout.session_dir / "transcripts" / "0001.json"
    transcript.parent.mkdir(exist_ok=True)
    transcript.write_text('{"text": "n(eed"}\n' * 10_000, encoding="utf-8")
    starts, real = tmp_path / "starts", ripgrep.path()
    counted = tmp_path / "counted-rg"
    counted.write_text(f'#!/bin/sh\necho start >> {starts}\nexec {real} "$@"\n', encoding="utf-8")
    counted.chmod(0o755)
    monkeypatch.setattr(ripgrep, "path", lambda: str(counted))
    assert history_cmds._cmd_history_search("n(eed", fixed=False, session_id="") == 2
    output = capsys.readouterr()
    assert output.out == ""
    assert output.err == (
        "ERROR: rg: regex parse error:\n    (?:n(eed)\n    ^\nerror: unclosed group\n"
    )
    assert starts.read_text(encoding="utf-8") == "start\n"


def test_search_starts_the_bundled_rg_where_path_has_none(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    ripgrep_dir: pathlib.Path,
) -> None:
    """A search on a host without `rg` asked for an install, though the wheel bundles one."""
    monkeypatch.chdir(tmp_path)
    layout = sessions_layout.SessionLayout(paths.state_dir(tmp_path), "bundled-search")
    layout.ensure()
    layout.logs_path.write_text('{"type": "session.start"}\n', encoding="utf-8")
    rg = ripgrep_dir / "rg"
    rg.write_text('#!/bin/sh\necho "$0" >> "$0.started"\nexit 1\n', encoding="utf-8")
    rg.chmod(0o755)
    monkeypatch.setenv("PATH", str(tmp_path / "empty"))

    assert history_cmds._cmd_history_search("NEEDLE", fixed=True, session_id="bundled-search") == 1

    assert capsys.readouterr().out == f"[agent6] no matches under {layout.session_dir}.\n"
    started = (ripgrep_dir / "rg.started").read_text(encoding="utf-8").splitlines()
    assert started == [str(rg)] * 2, "one search of the files, one of the transcripts"


@pytest.mark.usefixtures("ripgrep_dir")
def test_search_without_rg_says_what_is_missing_and_what_to_do(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """The refusal named neither the bundle nor PATH. It comes before any session is read."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("PATH", str(tmp_path / "empty"))

    assert history_cmds._cmd_history_search("NEEDLE", fixed=True, session_id="") == 2

    assert capsys.readouterr() == (
        "",
        "ERROR: `agent6 history search` needs ripgrep: this install bundles no `rg` and PATH "
        "holds none. Install ripgrep and retry.\n",
    )


@needs_rg
@pytest.mark.parametrize("cause", ["ignore rule", "ripgrep configuration", "NUL byte"])
def test_no_ignore_rule_configuration_or_nul_byte_hides_a_hit(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    cause: str,
) -> None:
    """Ripgrep left the log out without a word, and the search reported no match."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "state"))
    layout = sessions_layout.SessionLayout(paths.state_dir(tmp_path), "silent-miss")
    layout.ensure()
    layout.logs_path.write_text(
        json.dumps({"type": "session.start", "user_task": "build it"}) + "\n", encoding="utf-8"
    )
    log = layout.session_dir / "shells" / "logs" / "bg1" / "out.log"
    log.parent.mkdir(parents=True)
    log.write_bytes(b"\0\nNEEDLE built\n" if cause == "NUL byte" else b"NEEDLE built\n")
    if cause == "ignore rule":
        (tmp_path / ".git").mkdir()  # ripgrep reads a `.gitignore` only inside a git repository
        (tmp_path / ".gitignore").write_text("*\n", encoding="utf-8")
    elif cause == "ripgrep configuration":
        (tmp_path / "ripgreprc").write_text("--max-filesize=1\n", encoding="utf-8")
        monkeypatch.setenv("RIPGREP_CONFIG_PATH", str(tmp_path / "ripgreprc"))

    assert history_cmds._cmd_history_search("NEEDLE", fixed=True, session_id="") == 0

    when = format.format_when(listing.session_mtime(layout.session_dir))
    assert capsys.readouterr() == (
        f"silent-miss  {when}  build it\n  out.log  NEEDLE built\n\n1 matching line in 1 session\n",
        "",
    )


@needs_rg
@pytest.mark.parametrize("wire", ["anthropic", "openai", "responses"])
@pytest.mark.parametrize("fixed", [False, True])
def test_search_excludes_prompt_sections_but_keeps_conversation(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    wire: str,
    fixed: bool,
) -> None:
    """Provider prompts and skill indexes do not crowd out conversation search hits."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "state"))
    layout = sessions_layout.SessionLayout(state_dir=paths.state_dir(tmp_path), session_id="search")
    layout.ensure()
    messages: list[dict[str, object]] = [
        {"role": "user", "content": "operator NEEDLE"},
        {"role": "assistant", "content": "model NEEDLE"},
        {"role": "tool", "content": "result NEEDLE"},
    ]
    prompt = "system NEEDLE <skills>skillindex NEEDLE</skills>"
    body: dict[str, object] = {"tools": [{"description": "declaration NEEDLE"}]}
    if wire == "openai":
        messages.insert(0, {"role": "system", "content": prompt})
        messages.insert(1, {"role": "developer", "content": "developer NEEDLE"})
        body["messages"] = messages
    elif wire == "anthropic":
        messages[-1] = {
            "role": "user",
            "content": [
                {"type": "tool_result", "tool_use_id": "call1", "content": "result NEEDLE"}
            ],
        }
        body.update(system=[{"type": "text", "text": prompt}], messages=messages)
    else:
        messages[-1] = {
            "type": "function_call_output",
            "call_id": "call1",
            "output": "result NEEDLE",
        }
        body.update(instructions=prompt, input=messages)
    call = {"name": "run_command", "arguments": '{"instructions": "toolcall NEEDLE"}'}
    responses = {
        "anthropic": {
            "role": "assistant",
            "content": [{"type": "tool_use", "id": "call2", "name": "run_command", "input": call}],
        },
        "openai": {
            "choices": [{"message": {"role": "assistant", "tool_calls": [{"function": call}]}}]
        },
        "responses": {"output": [{"type": "function_call", "call_id": "call2", **call}]},
    }
    record = {"request": {"body": body}, "response": {"body": responses[wire]}}
    (layout.transcripts_dir / "0001.json").write_text(
        json.dumps(record, indent=2), encoding="utf-8"
    )
    assert history_cmds._cmd_history_search("NEEDLE", fixed=fixed, session_id="") == 0
    out = capsys.readouterr().out
    for word in ("operator", "model", "result", "toolcall"):
        assert f"{word} NEEDLE" in out
    for word in ("system", "skillindex", "developer", "declaration"):
        assert f"{word} NEEDLE" not in out
    assert history_cmds._cmd_history_search("skillindex", fixed=fixed, session_id="") == 1
    assert "no matches" in capsys.readouterr().out


@needs_rg
def test_search_skips_the_harness_copies_of_the_conversation(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """The prompt persisted in the snapshot and the checkpoints is not a conversation hit."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "state"))
    layout = sessions_layout.SessionLayout(state_dir=paths.state_dir(tmp_path), session_id="copies")
    layout.ensure()
    copy = json.dumps({"system": "snapshot NEEDLE", "messages": []})
    (layout.session_dir / "loop_state.json").write_text(copy, encoding="utf-8")
    (layout.session_dir / "turn_in_flight.json").write_text(copy, encoding="utf-8")
    (layout.session_dir / "checkpoints").mkdir(exist_ok=True)
    (layout.session_dir / "checkpoints" / "0001.json").write_text(copy, encoding="utf-8")
    (layout.session_dir / "objects").mkdir(exist_ok=True)
    (layout.session_dir / "objects" / "ab12.json").write_text(copy, encoding="utf-8")
    (layout.session_dir / "logs.jsonl").write_text(
        json.dumps({"type": "session.start", "task": "journal NEEDLE"}) + "\n", encoding="utf-8"
    )
    assert history_cmds._cmd_history_search("NEEDLE", fixed=True, session_id="") == 0
    out = capsys.readouterr().out
    assert "journal NEEDLE" in out
    assert "snapshot NEEDLE" not in out


@needs_rg
def test_search_reports_unreadable_transcripts_without_dropping_other_hits(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """A malformed transcript cannot silently turn a partial search into a complete one."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "state"))
    layout = sessions_layout.SessionLayout(state_dir=paths.state_dir(tmp_path), session_id="search")
    layout.ensure()
    (layout.transcripts_dir / "0001.json").write_text('{"request":', encoding="utf-8")
    layout.logs_path.write_text(json.dumps({"text": "operator NEEDLE"}), encoding="utf-8")
    assert history_cmds._cmd_history_search("NEEDLE", fixed=True, session_id="") == 2
    out = capsys.readouterr()
    assert "operator NEEDLE" in out.out
    assert "search incomplete" in out.err and "0001.json" in out.err


@needs_rg
@pytest.mark.parametrize("large_match", [False, True])
def test_search_memory_is_bounded_by_one_transcript(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    large_match: bool,
) -> None:
    """A corpus larger than the memory ceiling streams through ripgrep without accumulating."""
    monkeypatch.chdir(tmp_path)
    layout = sessions_layout.SessionLayout(paths.state_dir(tmp_path), "stream-search")
    layout.ensure()
    layout.logs_path.write_text('{"type": "session.start"}\n')
    for index in range(40):
        record = {
            "request": {
                "body": {
                    "messages": [
                        {
                            "role": "user",
                            "content": (f"needle {index}: " if large_match else "")
                            + "x" * 1_000_000,
                        }
                    ]
                }
            },
            "response": {"body": {"text": f"needle {index}"}},
        }
        (layout.transcripts_dir / f"{index:04d}.json").write_text(json.dumps(record))
        del record
    tracemalloc.start()
    try:
        assert (
            history_cmds._cmd_history_search("needle", fixed=True, session_id=layout.session_id)
            == 0
        )
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    assert "needle 39" in capsys.readouterr().out
    assert peak < 28_000_000, f"search retained {peak:,} bytes for a 40 MB corpus"
    with capsys.disabled():
        print(f"40 MB search peak (large_match={large_match}): {peak:,} bytes")


def _rg_match(path: str, line: str, col: int) -> str:
    return json.dumps(
        {
            "type": "match",
            "data": {
                "path": {"text": path},
                "lines": {"text": line},
                "submatches": [{"start": col, "end": col + 1}],
            },
        }
    )


def test_window_clips_a_huge_line_around_the_match() -> None:
    line = "x" * 500 + "NEEDLE" + "y" * 500
    out = history_cmds._window(line, 500)
    assert "NEEDLE" in out
    assert out.startswith("…") and out.endswith("…")
    assert len(out) < 200  # not the whole 1000+ char line


def test_window_collapses_json_escaped_newlines() -> None:
    assert history_cmds._window("the\\nfirst message here", 0) == "the first message here"


def test_window_decodes_backslashes_not_bare_backslash_space() -> None:
    # A double-encoded newline decodes `\\\\` first, so no "\ " artifact is left.
    assert "\\ " not in history_cmds._window("cmd = tail \\\\nlog NEEDLE", 0)
    # An escaped backslash renders as one backslash and an escaped quote as a quote.
    assert (
        history_cmds._window('path C:\\\\Users and \\"quoted\\" NEEDLE', 0)
        == 'path C:\\Users and "quoted" NEEDLE'
    )


def test_a_match_file_belongs_to_the_session_dir_that_holds_it() -> None:
    for session, below in (
        ("/s/sessions/runs/deep-poppy-AB", "logs.jsonl"),
        ("/s/sessions/asks/quiet-fox-CD", "transcripts/0003.json"),
        # A state-base ancestor sharing a bucket name must not shadow the real bucket.
        ("/mnt/runs/state/agent6/repo-x/sessions/runs/deep-poppy-AB", "logs.jsonl"),
        ("/mnt/asks/state/agent6/repo-x/sessions/asks/quiet-fox-CD", "logs.jsonl"),
        # A valid explicit id may itself equal a bucket name.
        ("/s/sessions/runs/runs", "logs.jsonl"),
    ):
        root = pathlib.Path(session)
        assert history_cmds._session_dir_from_path(root / below) == root


def test_the_order_of_rg_does_not_change_the_output(
    tmp_path: pathlib.Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Rg searches in parallel, and five calls of one search printed five orders."""
    runs = tmp_path / "sessions" / "runs"
    lines: list[str] = []
    for sid, day in (("zeta-tie", 21), ("alpha-tie", 21), ("middle-newest", 22)):
        events = [
            {"ts": f"2026-12-{day}T{clock}+00:00", "type": kind, "text": text}
            for clock, kind, text in (
                ("03:00:00.000001", "session.start", f"NEEDLE of {sid}"),
                ("04:00:00.000001", "tool.call", "second NEEDLE"),
                ("05:00:00.000001", "model.result", "third NEEDLE"),
            )
        ]
        events[0]["user_task"] = f"NEEDLE of {sid}\nwith a second line"
        # The day before, at a later clock time: the printed time alone would put it last.
        events.append(
            {"ts": "2026-12-20T23:00:00.000001+00:00", "type": "tool.call", "text": "NEEDLE first"}
        )
        journal = runs / sid / "logs.jsonl"
        journal.parent.mkdir(parents=True)
        journal.write_text(
            "".join(json.dumps(e) + "\n" for e in [events[3], *events[:3]]), encoding="utf-8"
        )
        lines += [_rg_match_bytes(str(journal), json.dumps(e), "NEEDLE") for e in events]
        for name, text in (
            ("manifest.json", "NEEDLE in the manifest"),
            ("graph/0002.md", "NEEDLE b"),
            ("graph/0001.md", "NEEDLE a"),
            ("graph/0001.md", "third NEEDLE"),
            ("transcripts/0003.json", '"text": "NEEDLE said"'),
        ):
            lines.append(_rg_match_bytes(str(journal.parent / name), text, "NEEDLE"))

    printed: list[str] = []
    for order in (lines, lines[::-1]):
        hits = history_cmds._parse_rg_matches("\n".join(order))
        history_cmds._render_history_hits(hits, tmp_path)
        printed.append(capsys.readouterr().out)

    assert printed[0] == printed[1]
    assert [ln.split()[0] for ln in printed[0].splitlines() if ln[:1].isalpha()] == [
        "middle-newest",
        "alpha-tie",
        "zeta-tie",
    ]
    newest = format.format_when(listing.session_mtime(runs / "middle-newest"))
    assert printed[0].split("\n\n")[0].splitlines() == [
        f"middle-newest  {newest}  NEEDLE of middle-newest",
        "  23:00:00  tool.call  NEEDLE first",
        "  03:00:00  session.start  NEEDLE of middle-newest",
        "  04:00:00  tool.call  second NEEDLE",
        "  model.result  third NEEDLE (x2)",
        "  transcript  NEEDLE said",
        "  0001.md  NEEDLE a",
        "  0002.md  NEEDLE b",
        "  manifest.json  NEEDLE in the manifest",
    ]


def test_parse_extracts_event_type_and_time_for_logs_jsonl() -> None:
    event = {"ts": "2026-07-12T09:15:30.1Z", "type": "tool.call", "name": "grep"}
    out = history_cmds._parse_rg_matches(
        _rg_match("/s/sessions/runs/r1/logs.jsonl", json.dumps(event), 40)
    )
    assert len(out) == 1
    assert out[0].session_dir.name == "r1"
    assert out[0].kind == "tool.call"
    assert out[0].ts == "2026-07-12T09:15:30.1Z"


def test_a_valid_json_non_event_in_the_journal_degrades_to_a_file_hit() -> None:
    line = '["NEEDLE", "a partial write"]'
    out = history_cmds._parse_rg_matches(_rg_match("/s/sessions/runs/r1/logs.jsonl", line, 2))
    assert len(out) == 1
    assert (out[0].ts, out[0].kind) == ("", "logs.jsonl")


def test_summary_counts_matching_lines_not_submatches(capsys: pytest.CaptureFixture[str]) -> None:
    line = "NEEDLE then NEEDLE"
    rec = json.loads(_rg_match("/s/sessions/runs/r1/notes.md", line, 0))
    rec["data"]["submatches"].append({"start": 12, "end": 18})
    hits = history_cmds._parse_rg_matches(json.dumps(rec))
    history_cmds._render_history_hits(hits, pathlib.Path("/s/sessions"))
    assert "1 matching line in 1 session" in capsys.readouterr().out


def test_search_summary_calls_an_ask_a_session(capsys: pytest.CaptureFixture[str]) -> None:
    hits = history_cmds._parse_rg_matches(
        _rg_match(
            "/s/sessions/asks/ask-one/logs.jsonl",
            json.dumps({"type": "session.start", "user_task": "find NEEDLE"}),
            52,
        )
    )

    history_cmds._render_history_hits(hits, pathlib.Path("/s/sessions"))

    summary = capsys.readouterr().out.splitlines()[-1]
    assert summary == "1 matching line in 1 session"
    assert "run" not in summary


def test_transcripts_share_one_label(capsys: pytest.CaptureFixture[str]) -> None:
    # The same snippet across cumulative snapshots collapses to one (xN) "transcript" line.
    lines = "\n".join(
        _rg_match(f"/s/sessions/runs/r1/transcripts/000{i}.json", '  "text": "hello NEEDLE",', 12)
        for i in (3, 5, 7)
    )
    hits = history_cmds._parse_rg_matches(lines)
    assert all(h.kind == "transcript" for h in hits)
    history_cmds._render_history_hits(hits, pathlib.Path("/s/runs"))
    out = capsys.readouterr().out
    assert "(x3)" in out  # three identical snapshot hits collapsed
    assert out.count("hello NEEDLE") == 1


def test_event_snippet_windows_inside_the_matched_field(
    capsys: pytest.CaptureFixture[str],
) -> None:
    # A match inside an event's string field snippets the field's prose, not raw JSON.
    event = json.dumps(
        {
            "ts": "2026-07-12T09:15:30.1Z",
            "type": "model.thinking_delta",
            "text": "I improved the NEEDLE of one bullet in README.md",
        }
    )
    hits = history_cmds._parse_rg_matches(
        _rg_match("/s/sessions/runs/r1/logs.jsonl", event, event.index("NEEDLE"))
    )
    assert hits[0].snippet == "I improved the NEEDLE of one bullet in README.md"
    history_cmds._render_history_hits(hits, pathlib.Path("/s/runs"))
    assert '"type"' not in capsys.readouterr().out


def test_one_task_in_many_encodings_collapses_to_the_readable_one(
    capsys: pytest.CaptureFixture[str],
) -> None:
    # One task string stored many ways prints one line per run with a count, keyed by the value.
    task = "Improve the wording of the end banner"
    lines: list[str] = []
    event = json.dumps({"ts": "2026-07-12T07:36:51.1Z", "type": "session.start", "user_task": task})
    lines.append(_rg_match("/s/sessions/runs/r1/logs.jsonl", event, event.index("Improve")))
    manifest = json.dumps({"version": 0, "user_task": task})
    lines.append(
        _rg_match("/s/sessions/runs/r1/manifest.json", manifest, manifest.index("Improve"))
    )
    body = f'        "text": "TASK:\\n{task}",'
    lines.append(
        _rg_match("/s/sessions/runs/r1/transcripts/0003.json", body, body.index("Improve"))
    )

    hits = history_cmds._parse_rg_matches("\n".join(lines))
    assert len({h.key for h in hits}) == 1  # every encoding shares the content key
    history_cmds._render_history_hits(hits, pathlib.Path("/s/runs"))
    out = capsys.readouterr().out
    assert out.count("Improve the wording") == 1  # one representative line
    assert "(x3)" in out  # all three encodings counted
    assert "manifest.json" not in out  # internals lose
    assert "session.start" in out  # the timestamped event wins


def _rg_match_bytes(path: str, line: str, needle: str) -> str:
    """An rg-faithful match record: submatch offsets in BYTES, as rg reports."""
    b = line.encode("utf-8")
    start = b.index(needle.encode("utf-8"))
    return json.dumps(
        {
            "type": "match",
            "data": {
                "path": {"text": path},
                "lines": {"text": line},
                "submatches": [{"start": start, "end": start + len(needle.encode("utf-8"))}],
            },
        }
    )


def test_byte_offsets_convert_to_characters_on_non_ascii_lines() -> None:
    # rg reports byte offsets; curly quotes earlier in the line broke character slicing.
    event = json.dumps(
        {
            "ts": "2026-07-12T09:15:30.1Z",
            "type": "model.text_delta",
            "text": "café ’naïve’ résumé… NEEDLE found mid prose",  # noqa: RUF001
        },
        ensure_ascii=False,
    )
    hits = history_cmds._parse_rg_matches(
        _rg_match_bytes("/s/sessions/runs/r1/logs.jsonl", event, "NEEDLE")
    )
    assert "NEEDLE found mid prose" in hits[0].snippet
    assert (
        hits[0].key
        == hashlib.sha256("café naïve résumé needle found mid prose".encode()).hexdigest()
    )


def test_ascii_escaped_and_raw_utf8_encodings_share_one_key() -> None:
    # logs.jsonl is raw UTF-8, manifests are ascii-escaped; the \uXXXX decode unifies them.
    task = "Improve the résumé wording NEEDLE of the banner"
    raw_event = json.dumps(
        {"ts": "2026-07-12T07:36:51.1Z", "type": "session.start", "user_task": task},
        ensure_ascii=False,
    )
    escaped_manifest = json.dumps({"version": 0, "user_task": task})  # ascii-escaped
    assert "\\u00e9" in escaped_manifest  # the divergence under test
    hits = history_cmds._parse_rg_matches(
        _rg_match_bytes("/s/sessions/runs/r1/logs.jsonl", raw_event, "NEEDLE")
        + "\n"
        + _rg_match_bytes("/s/sessions/runs/r1/manifest.json", escaped_manifest, "NEEDLE")
    )
    assert len(hits) == 2
    assert hits[0].key == hits[1].key


def _normalize_by_character(text: str) -> str:
    """Reduce the text as `_normalize` did when it looked at each character in turn."""
    decoded = history_cmds._collapse_escapes(text).lower()
    return "".join(ch for ch in decoded if ch.isalnum() or ch == " ").strip()


@pytest.mark.parametrize(
    "text",
    [
        r"one\ntwo",
        r"C:\\Users",
        r"a \"quoted\" word",
        r"\u00c9t\u00e9",
        r"a pair \ud834\udd1e joined",
        r"a lone \ud834 surrogate",
        r"cut \u12",
        "a last backslash\\",
        "snake_case and __init__",
        "a\ttab, a\nnewline",
        "  a space at both ends  ",
        "",
        "٣ ² ½ ⅷ Straße İstanbul 中文 🦊",
    ],
)
def test_normalize_keeps_what_the_character_loop_kept(text: str) -> None:
    """A changed key would split one content in two lines, or join two contents in one."""
    assert history_cmds._normalize(text) == _normalize_by_character(text)


def test_distinct_sentences_ending_with_the_query_stay_distinct(
    capsys: pytest.CaptureFixture[str],
) -> None:
    # A match at end-of-string has no following context; keying on the bare word merged statements.
    e1 = json.dumps(
        {
            "ts": "2026-07-12T08:00:00.1Z",
            "type": "model.text_delta",
            "text": "I deleted the broken NEEDLE",
        }
    )
    e2 = json.dumps(
        {
            "ts": "2026-07-12T09:30:00.1Z",
            "type": "model.text_delta",
            "text": "then I rewrote a completely new NEEDLE",
        }
    )
    hits = history_cmds._parse_rg_matches(
        _rg_match_bytes("/s/sessions/runs/r1/logs.jsonl", e1, "NEEDLE")
        + "\n"
        + _rg_match_bytes("/s/sessions/runs/r1/logs.jsonl", e2, "NEEDLE")
    )
    history_cmds._render_history_hits(hits, pathlib.Path("/s/runs"))
    out = capsys.readouterr().out
    assert "deleted the broken NEEDLE" in out
    assert "rewrote a completely new NEEDLE" in out
    assert "(x2)" not in out


def test_distinct_sentences_with_the_same_match_suffix_stay_distinct(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Content dedupe includes the prose before the match, not only the query and its suffix."""
    lines = []
    for when, text in (
        ("08:00:00", "I deleted the NEEDLE from the parser"),
        ("09:30:00", "I restored the NEEDLE from the parser"),
    ):
        event = json.dumps(
            {"ts": f"2026-07-12T{when}.1Z", "type": "model.text_delta", "text": text}
        )
        lines.append(_rg_match_bytes("/s/sessions/runs/r1/logs.jsonl", event, "NEEDLE"))
    hits = history_cmds._parse_rg_matches("\n".join(lines))
    history_cmds._render_history_hits(hits, pathlib.Path("/s/sessions"))
    out = capsys.readouterr().out
    assert "deleted the NEEDLE" in out and "restored the NEEDLE" in out
    assert "(x2)" not in out


def test_deeply_nested_json_line_degrades_instead_of_crashing() -> None:
    depth = 100_000
    line = '{"a":' * depth + "1" + "}" * depth
    hits = history_cmds._parse_rg_matches(
        _rg_match_bytes("/s/sessions/runs/r1/logs.jsonl", line, '"a"')
    )
    assert len(hits) == 1  # fell back to the raw window, no RecursionError


def test_string_walk_survives_nesting_the_parser_accepted() -> None:
    """The walk over a parsed JSON line is iterative, so deep nesting cannot crash it.

    json.loads accepts nesting up to a stack ceiling that varies by interpreter and arch.
    """
    deep: dict[str, object] = {"leaf": "NEEDLE"}
    for _ in range(100_000):
        deep = {"a": deep}
    assert list(history_cmds._strings_in(deep)) == ["NEEDLE"]


def test_a_line_that_is_not_utf8_still_parses_from_its_bytes() -> None:
    """Rg's base64 `bytes` line decodes with U+FFFD, keeping the hit's kind and snippet."""
    event = (
        b'{"type": "tool.call", "ts": "2026-09-02T09:15:30+00:00", "name": "run_command",'
        b' "args_preview": {"argv": ["grep", "caf\xe9 NEEDLE"]}}'
    )
    start = event.index(b"NEEDLE")
    rec = {
        "type": "match",
        "data": {
            "path": {"text": "/s/sessions/runs/r1/logs.jsonl"},
            "lines": {"bytes": base64.b64encode(event).decode("ascii")},
            "line_number": 1,
            "absolute_offset": 0,
            "submatches": [{"match": {"text": "NEEDLE"}, "start": start, "end": start + 6}],
        },
    }
    out = history_cmds._parse_rg_matches(json.dumps(rec))
    assert len(out) == 1
    assert (out[0].session_dir.name, out[0].kind) == ("r1", "tool.call")
    assert "NEEDLE" in out[0].snippet and "caf\ufffd" in out[0].snippet


def test_byte_offsets_map_onto_the_decoded_line_past_a_byte_that_is_not_utf8() -> None:
    """The base64 branch's match window counts the characters the byte prefix decodes to.

    Re-encoding U+FFFD grows every non-UTF-8 byte to three and slides the window early.
    """
    line = b"caf\xe9 NEEDLE and \xe2\x80\x9cmore\xe2\x80\x9d"
    start, end = history_cmds._char_span(line, line.index(b"NEEDLE"), line.index(b"NEEDLE") + 6)
    assert line.decode("utf-8", "replace")[start:end] == "NEEDLE"
    start, end = history_cmds._char_span(line, line.index(b"more"), line.index(b"more") + 4)
    assert line.decode("utf-8", "replace")[start:end] == "more"


@needs_rg
def test_a_scoped_search_names_the_session_it_searched(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """`history search TERM --session ID` searches one session dir; an empty result names it."""
    from agent6 import paths
    from agent6.sessions import layout
    from agent6.ui.cli import entry

    monkeypatch.chdir(tmp_path)
    runs = layout.bucket_dir(paths.state_dir(tmp_path), "runs")
    for sid, text in (("quiet-run-AAAAAA", "nothing here"), ("other-run-BBBBBB", "UNIQUETERM123")):
        (runs / sid).mkdir(parents=True)
        (runs / sid / "logs.jsonl").write_text(
            json.dumps({"type": "session.start", "user_task": text}) + "\n", encoding="utf-8"
        )
    assert entry.main(["history", "search", "UNIQUETERM123", "--session", "quiet-run-AAAAAA"]) == 1
    out = capsys.readouterr().out
    assert "no matches under" in out and "quiet-run-AAAAAA" in out


@pytest.mark.parametrize("verb", ["graph", "transcript"])
def test_an_empty_ask_is_a_session_with_nothing_to_show(
    verb: str,
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """A session without a graph or a transcript exited 2 with an `ERROR`."""
    from agent6 import paths
    from agent6.sessions import layout
    from agent6.ui.cli import entry

    monkeypatch.chdir(tmp_path)
    session = layout.bucket_dir(paths.state_dir(tmp_path), "asks") / "ask-one-AAAAAA"
    session.mkdir(parents=True)
    (session / "logs.jsonl").write_text(
        json.dumps({"type": "session.start", "mode": "ask"}) + "\n", encoding="utf-8"
    )

    assert entry.main(["sessions", verb, "ask-one-AAAAAA"]) == 0
    what = {"graph": "task graph", "transcript": "transcripts"}[verb]
    assert capsys.readouterr() == (f"no {what} in session ask-one-AAAAAA.\n", "")
    assert entry.main(["sessions", verb, "no-such-session"]) == 2
    assert "ERROR" in capsys.readouterr().err


@pytest.mark.parametrize(
    ("args", "code"),
    [
        (["sessions", "graph"], 2),
        (["sessions", "show"], 2),
        (["sessions", "transcript"], 2),
        (["sessions", "transcript", "--json"], 2),
        pytest.param(["history", "search", "NEEDLE"], 1, marks=needs_rg),
    ],
)
def test_a_fresh_repository_has_nothing_to_show_and_names_the_way_out(
    args: list[str],
    code: int,
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """`graph` and `transcript` exited 0 where every other command about one session exits 2.

    A search names no session, so an empty repository is a search with no match.
    """
    from agent6.ui.cli import entry

    monkeypatch.chdir(tmp_path)
    assert entry.main(args) == code
    line = 'no sessions yet. Start one with `agent6 run "<task>"`.\n'
    assert capsys.readouterr() == (("", line) if code == 2 else (line, ""))


@pytest.mark.parametrize(
    ("args", "what"),
    [
        (["sessions", "graph"], "sessions with a task graph"),
        (["sessions", "transcript"], "sessions with transcripts"),
    ],
)
def test_sessions_that_hold_no_graph_or_transcript_are_no_error(
    args: list[str],
    what: str,
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """The repository has a session, and what none of its sessions holds is said, exit code 0."""
    from agent6.sessions import layout
    from agent6.ui.cli import entry

    monkeypatch.chdir(tmp_path)
    session = layout.bucket_dir(paths.state_dir(tmp_path), "asks") / "ask-one-AAAAAA"
    session.mkdir(parents=True)
    (session / "logs.jsonl").write_text('{"type": "session.start"}\n', encoding="utf-8")
    assert entry.main(args) == 0
    assert capsys.readouterr() == (f'no {what} yet. Start one with `agent6 run "<task>"`.\n', "")


def test_an_unreadable_transcript_a_bad_window_and_json_stay_errors(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Only a session that holds no transcript has nothing to show."""
    from agent6.ui.cli import entry

    monkeypatch.chdir(tmp_path)
    transcript = ["sessions", "transcript"]
    assert entry.main([*transcript, "--seq", "7-3"]) == 2
    assert "--seq expects N or N-M" in capsys.readouterr().err
    layout = sessions_layout.SessionLayout(paths.state_dir(tmp_path), "broken-one")
    layout.session_dir.mkdir(parents=True)
    layout.logs_path.write_text('{"type": "session.start"}\n', encoding="utf-8")
    assert entry.main([*transcript, "--json"]) == 2
    assert "ERROR: no sessions with transcripts under" in capsys.readouterr().err
    layout.ensure()
    assert entry.main([*transcript, "broken-one", "--json"]) == 2
    assert capsys.readouterr().err == "ERROR: session broken-one has no transcripts\n"
    layout.transcripts_dir.mkdir(exist_ok=True)
    (layout.transcripts_dir / "0001.json").write_text("{", encoding="utf-8")
    assert entry.main([*transcript, "broken-one"]) == 2
    shown = capsys.readouterr()
    assert shown == ("", "ERROR: no transcript in session broken-one could be read\n")


@needs_rg
def test_an_unscoped_no_match_names_the_sessions_root_it_read(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """A bare `history search` reads `<state>/sessions`, and an empty result names that."""
    from agent6 import paths
    from agent6.context import memory
    from agent6.sessions import layout
    from agent6.ui.cli import entry

    monkeypatch.chdir(tmp_path)
    state = paths.state_dir(tmp_path)
    run_dir = layout.bucket_dir(state, "runs") / "quiet-run-AAAAAA"
    run_dir.mkdir(parents=True)
    (run_dir / "logs.jsonl").write_text(
        json.dumps({"type": "session.start", "user_task": "nothing here"}) + "\n",
        encoding="utf-8",
    )
    memory.add(state, "rounding-rule", "UNIQUETERM123 is banker's rounding.")
    assert entry.main(["history", "search", "UNIQUETERM123"]) == 1
    assert f"no matches under {state / 'sessions'}." in capsys.readouterr().out

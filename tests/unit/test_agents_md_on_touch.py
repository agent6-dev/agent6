# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""A path tool's first touch of a folder gives the run each AGENTS.md below its start folder."""

from __future__ import annotations

import dataclasses
import functools
import itertools
import json
import os
import pathlib
import subprocess
import types
from typing import Any, Literal
from unittest import mock

from agent6.app import execution_harness
from agent6.config import model as config_model
from agent6.harness import (
    agents_md,
    driver_parts,
    loop,
    loop_conversation,
    loop_snapshot,
    operator_bridge,
    provider_call,
    result_fit,
    run_chain,
)
from agent6.harness.compaction import elision
from agent6.harness.compaction import window as compaction_window
from agent6.providers import claude_code_wire, provider_types
from agent6.sessions import journal, journal_context
from agent6.tools import dispatch, results
from agent6.viewmodel import transcript_text

_API = "packages/api/AGENTS.md"
_HEADING = "# AGENTS.md in packages/api/ (applies to packages/api/ and below)"
_PACKAGES = "# AGENTS.md in packages/ (applies to packages/ and below)"
_IDS = itertools.count()  # tool-use ids stay unique across a run and its resume
_SMALL_CAP = dataclasses.replace(result_fit.TOOL_RESULT_CAP, limit=600)


def _layout(root: pathlib.Path) -> pathlib.Path:
    """Write the nested layout: a root, a packages folder, and two packages with their own."""
    repo = root / "repo"
    for folder in ("packages/api/src", "packages/web"):
        (repo / folder).mkdir(parents=True)
    (repo / "AGENTS.md").write_text("ROOT RULES\n", encoding="utf-8")
    (repo / "packages/AGENTS.md").write_text("PACKAGES RULES\n", encoding="utf-8")
    (repo / "packages/api/AGENTS.md").write_text("API RULES\n", encoding="utf-8")
    (repo / "packages/web/AGENTS.md").write_text("WEB RULES\n", encoding="utf-8")
    (repo / "packages/api/src/server.py").write_text("PORT = 8080\n", encoding="utf-8")
    subprocess.run(["git", "init", "-q"], cwd=repo, check=True)
    return repo


def _resp(*calls: tuple[str, dict[str, Any]]) -> provider_types.ProviderResponse:
    uses = tuple({"id": f"t{next(_IDS)}", "name": n, "input": a} for n, a in calls)
    text = "" if calls else "done"
    blocks = [{"type": "tool_use", **u} for u in uses] or [{"type": "text", "text": text}]
    return provider_types.ProviderResponse(
        text=text,
        tool_uses=uses,
        stop_reason="tool_use" if uses else "end_turn",
        input_tokens=1,
        output_tokens=1,
        cache_read_tokens=0,
        cache_write_tokens=0,
        raw={"content": blocks},
    )


class _Events:
    def __init__(self, path: pathlib.Path) -> None:
        self.path = path
        self.emitted: list[journal.Event] = []

    def emit(self, event: journal.Event) -> None:
        self.emitted.append(event)


def _drive(
    start: pathlib.Path,
    session: pathlib.Path,
    turns: list[list[tuple[str, dict[str, Any]]]],
    *,
    hide: tuple[str, ...] = (),
    resume: bool = False,
    mode: Literal["ask", "read_only"] = "ask",
) -> tuple[mock.MagicMock, _Events]:
    """Drive a session at `start` whose model makes one turn of calls per entry."""
    session.mkdir(parents=True, exist_ok=True)
    cfg = config_model.Config.model_validate(
        {"sandbox": {"isolation": "none", "run_commands": "deny", "hide_paths": list(hide)}}
    )
    provider = mock.MagicMock()
    end = _resp() if mode == "ask" else _resp(("finish_session", {"summary": "done"}))
    provider.call.side_effect = [*(_resp(*calls) for calls in turns), end]
    events = _Events(session / "logs.jsonl")
    wf = loop.Harness(
        build_parts=functools.partial(
            driver_parts.assemble,
            chain=run_chain.RunChain(start, ref=None, fallback_parent=None, per_turn=False),
            config=cfg,
            provider=provider,
            call=provider_call.CallSettings(retry_count=0, retry_delay_s=0.0),
            compaction=compaction_window.CompactionSettings(),
        ),
        dispatcher=dispatch.ToolDispatcher(
            root=start,
            config=cfg,
            isolation="none",
            mode="machine" if mode == "read_only" else "ask",
            session_dir=session,
        ),
        logger=lambda _m: None,
        events=events,  # pyrefly: ignore[bad-argument-type]
        resume_state_path=session / "loop_state.json",
        bridge=operator_bridge.OperatorBridge(),
        mode=mode,
        max_turns=10,
    )
    result = wf.resume() if resume else wf.run("look around")
    assert result.reason == ("answered" if mode == "ask" else "finish_session"), result
    return provider, events


def _results(provider: mock.MagicMock) -> dict[str, str]:
    """Return each tool result's text, by tool-use id, as the last request sent it."""
    out: dict[str, str] = {}
    for message in provider.call.call_args_list[-1].kwargs["messages"]:
        if message["role"] == "user" and isinstance(message["content"], list):
            for block in message["content"]:
                if block.get("type") == "tool_result":
                    content = block["content"]
                    out[block["tool_use_id"]] = (
                        content if isinstance(content, str) else content[0]["text"]
                    )
    return out


def _loaded(events: _Events) -> list[str]:
    return [e.path for e in events.emitted if isinstance(e, journal_context.AgentsMdLoaded)]


def test_a_first_touch_appends_each_file_between_the_start_and_the_folder(
    tmp_path: pathlib.Path,
) -> None:
    """A read below the start folder carries each AGENTS.md on the way, once per run."""
    repo = _layout(tmp_path)
    provider, events = _drive(
        repo,
        tmp_path / "session",
        [
            [("read_file", {"path": "packages/api/src/server.py"})],
            [("read_file", {"path": "packages/api"}), ("read_file", {"path": "packages/web"})],
        ],
    )

    first, again, web = _results(provider).values()
    answer, _, tail = first.partition("\n\n")
    assert json.loads(answer)["content"] == "PORT = 8080\n"
    assert tail == f"{_PACKAGES}\n\nPACKAGES RULES\n\n\n{_HEADING}\n\nAPI RULES\n"
    assert "AGENTS.md in" not in again
    assert web.endswith(
        "# AGENTS.md in packages/web/ (applies to packages/web/ and below)\n\nWEB RULES\n"
    )
    assert _loaded(events) == [
        "packages/AGENTS.md",
        "packages/api/AGENTS.md",
        "packages/web/AGENTS.md",
    ]
    system = provider.call.call_args_list[-1].kwargs["system"]
    assert "ROOT RULES" in system and "API RULES" not in system


def test_a_folder_listed_first_brings_its_own_file(tmp_path: pathlib.Path) -> None:
    """A listing touches the folder it lists, where a file's read touches the file's folder."""
    repo = _layout(tmp_path)
    provider, events = _drive(
        repo, tmp_path / "session", [[("read_file", {"path": "packages/api"})]]
    )
    (result,) = _results(provider).values()
    assert result == (
        '{"entries": ["AGENTS.md", "src/"]}'
        f"\n\n{_PACKAGES}\n\nPACKAGES RULES\n\n\n{_HEADING}\n\nAPI RULES\n"
    )
    assert _loaded(events) == ["packages/AGENTS.md", _API]


def test_a_read_through_a_file_link_loads_the_target_folders_rules(tmp_path: pathlib.Path) -> None:
    """A link at the start folder can name a file several folders below it."""
    repo = _layout(tmp_path)
    (repo / "server.py").symlink_to("packages/api/src/server.py")
    provider, events = _drive(repo, tmp_path / "session", [[("read_file", {"path": "server.py"})]])
    (result,) = _results(provider).values()
    assert json.loads(result.partition("\n\n")[0])["content"] == "PORT = 8080\n"
    assert _loaded(events) == ["packages/AGENTS.md", _API]
    assert result.endswith(f"{_HEADING}\n\nAPI RULES\n")


def test_a_subfolder_start_gives_its_chain_then_loads_below_it(tmp_path: pathlib.Path) -> None:
    """The start chain is in the system prompt; touches load only folders below the start."""
    repo = _layout(tmp_path)
    provider, events = _drive(
        repo / "packages",
        tmp_path / "session",
        [[("read_file", {"path": "api/src/server.py"})]],
    )

    system = provider.call.call_args_list[-1].kwargs["system"]
    assert "ROOT RULES" in system and "PACKAGES RULES" in system
    (only,) = _results(provider).values()
    assert only.endswith(f"\n\n{_HEADING}\n\nAPI RULES\n")
    assert _loaded(events) == ["packages/api/AGENTS.md"]


def test_a_start_folder_reached_through_a_link_outside_git_loads_its_rules(
    tmp_path: pathlib.Path,
) -> None:
    """A linked start folder outside git loads a nested file: its read is named from the start."""
    plain = tmp_path / "plain"
    (plain / "sub").mkdir(parents=True)
    (plain / "sub/AGENTS.md").write_text("SUB RULES\n", encoding="utf-8")
    (plain / "sub/x.py").write_text("X = 1\n", encoding="utf-8")
    link = tmp_path / "link"
    link.symlink_to(plain)

    provider, events = _drive(link, tmp_path / "session", [[("read_file", {"path": "sub/x.py"})]])

    (only,) = _results(provider).values()
    assert only.endswith("SUB RULES\n"), only
    assert _loaded(events) == ["sub/AGENTS.md"]


def test_the_record_survives_a_resume(tmp_path: pathlib.Path) -> None:
    """A resumed run is not given a file again while the result that carried it is in context."""
    repo = _layout(tmp_path)
    session = tmp_path / "session"
    _drive(repo, session, [[("read_file", {"path": "packages/api/src/server.py"})]])

    provider, events = _drive(
        repo,
        session,
        [[("read_file", {"path": "packages/api"}), ("read_file", {"path": "packages/web"})]],
        resume=True,
    )

    assert _loaded(events) == ["packages/web/AGENTS.md"]
    assert sum(_HEADING in text for text in _results(provider).values()) == 1


def test_a_resume_records_the_files_of_its_own_prompt(tmp_path: pathlib.Path) -> None:
    """The saved record replaced that of the prompt, so a file added since was in no record."""
    repo = _layout(tmp_path)
    (repo / "AGENTS.md").unlink()
    session = tmp_path / "session"
    _drive(repo, session, [[("read_file", {"path": "packages/api/src/server.py"})]])
    saved = loop_snapshot.load_session_snapshot(session / "loop_state.json").agents_md
    assert saved.keys() == {"packages/AGENTS.md", _API}

    (repo / "AGENTS.md").write_text("ROOT RULES\n", encoding="utf-8")
    provider, _ = _drive(repo, session, [], resume=True)

    assert "ROOT RULES" in provider.call.call_args.kwargs["system"]
    kept = loop_snapshot.load_session_snapshot(session / "loop_state.json").agents_md
    assert kept == saved | {"AGENTS.md": agents_md.NO_CARRIER}


def test_hidden_and_escaping_files_are_never_read(tmp_path: pathlib.Path) -> None:
    """A hidden AGENTS.md, a link out of the repository and a folder link out are skipped."""
    repo = _layout(tmp_path)
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "AGENTS.md").write_text("OUTSIDE RULES\n", encoding="utf-8")
    (repo / "packages/web/AGENTS.md").unlink()
    (repo / "packages/web/AGENTS.md").symlink_to(outside / "AGENTS.md")
    (repo / "packages/out").symlink_to(outside)

    provider, events = _drive(
        repo,
        tmp_path / "session",
        [
            [("read_file", {"path": "packages/api/src/server.py"})],
            [("read_file", {"path": "packages/web"}), ("read_file", {"path": str(outside)})],
        ],
        hide=(str(repo / "packages/api/AGENTS.md"),),
    )

    assert _loaded(events) == ["packages/AGENTS.md"]
    texts = "".join(_results(provider).values())
    assert "API RULES" not in texts and "OUTSIDE RULES" not in texts


def _ignore(_arg: object) -> None:
    """Accept a call and do nothing."""


def _harness_double(
    repo: pathlib.Path,
    conversation: loop_conversation.Conversation,
    cleared: tuple[str, ...],
    *,
    hide: tuple[str, ...] = (),
) -> Any:
    cfg = config_model.Config.model_validate({"sandbox": {"hide_paths": hide}})
    return types.SimpleNamespace(
        mode="ask",
        base_rules=None,
        contract=None,
        parts=types.SimpleNamespace(
            chain=types.SimpleNamespace(root=repo),
            config=cfg,
            compaction=compaction_window.CompactionSettings(),
            compactor=types.SimpleNamespace(cleared=cleared, clearing=_ignore),
        ),
        dispatcher=dispatch.ToolDispatcher(root=repo, config=cfg),
        tool_turn=(conversation, None, 1),
        emit=_ignore,
    )


def test_a_touch_uses_the_file_tools_resolved_hidden_paths(tmp_path: pathlib.Path) -> None:
    """Moving a configured link must not hide a public rule from just the loader."""
    repo = _layout(tmp_path)
    link = tmp_path / "hidden"
    link.symlink_to(repo / "packages/web/AGENTS.md")
    wf = _harness_double(repo, loop_conversation.Conversation(), (), hide=(str(link),))
    link.unlink()
    link.symlink_to(repo / _API)

    call = loop_conversation.ToolUse("t1", "read_file", {"path": _API})
    result = wf.dispatcher.dispatch(call.name, call.input)
    assert result.content == "API RULES\n"
    state: Any = types.SimpleNamespace(agents_md=agents_md.Given())
    turn: Any = types.SimpleNamespace(tool_results=[])
    item = loop_conversation.ToolResultItem(call.id, result.content, call)
    assert _HEADING in agents_md.give(wf, state, turn, item, result).content


def _carried(repo: pathlib.Path, content: str, cleared: tuple[str, ...] = ()) -> list[str]:
    """Return what an edit under packages/api gives when an earlier result `t1` held the file."""
    conversation = loop_conversation.Conversation()
    call = loop_conversation.ToolUse("t1", "read_file", {"path": "packages/api"})
    use = {"type": "tool_use", "id": call.id, "name": call.name, "input": call.input}
    conversation.assistant([use])
    conversation.results([loop_conversation.ToolResultItem("t1", content, call)])
    given = {"AGENTS.md": agents_md.NO_CARRIER, "packages/AGENTS.md": "t1", _API: "t1"}
    state: Any = types.SimpleNamespace(agents_md=agents_md.Given(given))
    turn: Any = types.SimpleNamespace(tool_results=[])
    patch = loop_conversation.ToolUse("t9", "apply_patch", {"patch": "..."})
    edit = results.PatchResult(path="packages/api/src/server.py", bytes_written=1)
    item = agents_md.give(
        _harness_double(repo, conversation, cleared),
        state,
        turn,
        loop_conversation.ToolResultItem("t9", "{}", patch),
        edit,
    )
    return [line for line in item.content.splitlines() if line.startswith("# AGENTS.md in")]


def test_a_file_whose_carrier_was_compacted_is_given_again(tmp_path: pathlib.Path) -> None:
    """Elision or endpoint clearing of the result that carried a file makes a touch re-add it."""
    repo = _layout(tmp_path)
    held = f"{{}}\n\n{_PACKAGES}\n\nP\n\n{_HEADING}\n\nA\n"

    assert _carried(repo, held) == []
    elided = elision.elision_placeholder("read_file", {"path": "packages/api"})
    assert _carried(repo, elided) == [_PACKAGES, _HEADING]
    assert _carried(repo, held, cleared=("t1",)) == [_PACKAGES, _HEADING]


def test_a_file_over_the_cap_is_named_with_its_size_and_the_answer_stays() -> None:
    """The cap bounds the whole result; a file that does not fit is named, never cut."""
    call = loop_conversation.ToolUse("t1", "read_file", {"path": "a.py"})
    small = json.dumps({"content": "x"})
    loads = (agents_md.Load(_API, "A" * 1_000), agents_md.Load("packages/b/AGENTS.md", "B\n"))

    item, whole = agents_md.append(
        loop_conversation.ToolResultItem("t1", small, call), loads, cap=_SMALL_CAP
    )

    assert whole == ((loads[0], False), (loads[1], True))
    assert item.content.startswith(small) and len(item.content.encode()) <= 600
    assert (
        f"{_HEADING}\n\nThis result has no room left for its text ({loads[0].size_bytes:,} bytes)."
        in item.content
    )
    assert item.content.endswith(
        "# AGENTS.md in packages/b/ (applies to packages/b/ and below)\n\nB\n"
    )

    big = json.dumps({"content": "y" * 2_000})
    capped, _ = result_fit.cap_tool_result(big, tool_name="read_file", cap=_SMALL_CAP)
    item, whole = agents_md.append(
        loop_conversation.ToolResultItem("t1", capped, call), loads[:1], cap=_SMALL_CAP
    )

    assert not whole and item.content == capped
    answer, _ = json.JSONDecoder().raw_decode(item.content)
    assert answer["_tool_result_truncated"] and answer["head"].startswith('{"content": "yyy')


def test_rule_text_cannot_spend_the_room_for_a_later_notice() -> None:
    """A near-cap outer rule displaced the answer when the inner rule needed a notice."""
    call = loop_conversation.ToolUse("t1", "read_file", {"path": "packages/api/server.py"})
    item = loop_conversation.ToolResultItem("t1", "{}", call)
    loads = (agents_md.Load("packages/AGENTS.md", "é" * 29_960), agents_md.Load(_API, "x" * 900))
    result, _ = agents_md.append(item, loads, cap=result_fit.TOOL_RESULT_CAP)
    assert result.content.startswith("{}\n\n")
    assert len(result.content.encode()) <= 60_000
    assert _PACKAGES in result.content and _HEADING in result.content


def test_an_answer_is_charged_the_caps_unit_and_a_rule_file_its_bytes() -> None:
    """A Chinese answer that Claude Code takes whole left no room for the folder's rules."""
    cap = claude_code_wire.TOOL_RESULT_CAP
    answer = json.dumps({"content": "\u6f22" * 30_000}, ensure_ascii=False)
    call = loop_conversation.ToolUse("t1", "read_file", {"path": "packages/api/server.py"})
    item = loop_conversation.ToolResultItem("t1", answer, call)
    fits, over = (agents_md.Load(_API, "\u00e9" * n) for n in (9_000, 11_000))
    given, shown = agents_md.append(item, (fits,), cap=cap)
    assert shown == ((fits, True),) and given.content.endswith(fits.text)
    # 11,000 units would fit in the 19,985 left, but the file's 22,000 bytes do not.
    given, shown = agents_md.append(item, (over,), cap=cap)
    assert shown == ((over, False),) and "its text (22,000 bytes)" in given.content


def test_a_file_past_the_limit_is_read_with_a_bound_and_not_reopened(
    tmp_path: pathlib.Path,
) -> None:
    """A large rule gets one bounded read and one notice across repeated touches."""
    repo = _layout(tmp_path)
    size = 2 * 1024 * 1024
    (repo / _API).write_bytes(b"x" * size)
    rule = (repo / _API).stat()
    opened: list[int] = []
    fdopen = os.fdopen

    def watch(fd: int, *args: Any, **kwargs: Any) -> Any:
        handle = fdopen(fd, *args, **kwargs)
        if not os.path.samestat(os.fstat(fd), rule):
            return handle
        opened.append(fd)
        reader = mock.MagicMock(wraps=handle)

        def read(limit: int = -1) -> str | bytes:
            assert 0 <= limit <= 601, f"unbounded rule read: {limit}"
            return handle.read(limit)

        reader.__enter__.return_value = reader
        reader.__exit__.side_effect = handle.__exit__
        reader.read.side_effect = read
        return reader

    wf = _harness_double(repo, loop_conversation.Conversation(), ())
    wf.parts.compaction = compaction_window.CompactionSettings(tool_result_cap=_SMALL_CAP)
    loaded: list[journal_context.AgentsMdLoaded] = []
    wf.emit = loaded.append
    state: Any = types.SimpleNamespace(agents_md=agents_md.Given({"AGENTS.md": ""}))
    turn: Any = types.SimpleNamespace(tool_results=[])
    edit = results.PatchResult(path="packages/api/src/server.py", bytes_written=1)

    for tool_use_id, answer in (("t1", json.dumps({"content": "y" * 300})), ("t2", "{}")):
        call = loop_conversation.ToolUse(tool_use_id, "apply_patch", {"patch": "..."})
        item = loop_conversation.ToolResultItem(tool_use_id, answer, call)
        with mock.patch.object(os, "fdopen", watch):
            turn.tool_results.append(agents_md.give(wf, state, turn, item, edit))

    first, second = (item.content for item in turn.tool_results)
    assert f"This result has no room left for its text ({size:,} bytes)." in first
    assert len(opened) == 1 and second == "{}"
    assert [(e.path, e.size_bytes, e.whole) for e in loaded] == [
        ("packages/AGENTS.md", len(b"PACKAGES RULES\n"), True),
        (_API, size, False),
    ]


def test_a_read_only_machine_state_loads_no_rules_on_touch(tmp_path: pathlib.Path) -> None:
    """A read-only state's prompt omits the start chain and its results omit nested rules."""
    repo = _layout(tmp_path)
    provider, events = _drive(
        repo, tmp_path / "session", [[("read_file", {"path": "packages/api"})]], mode="read_only"
    )
    assert "ROOT RULES" not in provider.call.call_args_list[0].kwargs["system"]
    assert not _loaded(events)
    assert not any(_HEADING in text for text in _results(provider).values())


def test_only_a_session_whose_prompt_holds_the_chain_loads_on_touch() -> None:
    """A `/review` session and a contract conversation (panel reviewer, ranker) load none."""
    worker: Any = types.SimpleNamespace(mode="run", base_rules=None, contract=None)
    review: Any = types.SimpleNamespace(mode="run", base_rules="BASE RULES", contract=None)
    contract: Any = types.SimpleNamespace(mode="run", base_rules=None, contract=object())

    assert agents_md.on_touch(worker)
    assert not agents_md.on_touch(review) and not agents_md.on_touch(contract)


def test_a_gist_reads_the_answer_without_the_appended_file() -> None:
    """The distiller gets the file text, not a parse failure's raw payload."""
    raw = json.dumps({"content": "PORT = 8080\n"}) + f"\n\n{_HEADING}\n\nAPI RULES\n"

    assert elision.read_file_text_from_result(raw) == "PORT = 8080\n"


def test_the_operator_sees_each_load() -> None:
    """Every front-end's marker and a headless run's log name the file."""
    loaded = journal_context.AgentsMdLoaded(path=_API, size_bytes=10, whole=True).model_dump()
    named = journal_context.AgentsMdLoaded(path=_API, size_bytes=70_000, whole=False).model_dump()
    lines: list[str] = []

    execution_harness.headless_marker({"type": "agents_md.loaded", **loaded}, log=lines.append)

    assert lines == [f"[agent6] loading {_API}"]
    assert transcript_text.MARKER_BODIES["agents_md.loaded"](named) == (
        f"WARNING: {_API} (70,000 bytes) did not fit in the tool result;"
        " the model got its path and size, not its text"
    )

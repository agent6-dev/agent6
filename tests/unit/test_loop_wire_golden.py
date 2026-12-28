# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""Golden pin of the provider wire and persisted messages for a scripted loop run.

The messages list handed to `provider.call` is frozen LLM I/O: byte-identical dicts, key order and
rolling `cache_control` placement, persisted verbatim in `loop_state.json`. The scenario covers tool
pairs, an interleaved harness notice, a popped went-quiet turn, steering, tier-1 elision with a
gist, a forced tier-2 restart and a resume from a mid-run snapshot.

Regenerate only with a deliberate, reviewed wire change:

uv run python tests/unit/test_loop_wire_golden.py
"""

from __future__ import annotations

import copy
import datetime
import functools
import json
import pathlib
import types
from typing import Any, override
from unittest import mock

from agent6 import kinds
from agent6.config import model as config_model
from agent6.harness import (
    driver_parts,
    guards,
    loop,
    loop_conversation,
    loop_drive,
    loop_opening,
    loop_prepare,
    operator_bridge,
    run_chain,
)
from agent6.harness.compaction import window as compaction_window
from agent6.providers import provider_types
from agent6.tools import background, mcp_search, results
from tests import harness_env
from tests.unit import turn_context

_GOLDEN = pathlib.Path(__file__).parent / "data" / "golden_loop_wire.json"


class _NoRepoChain(run_chain.RunChain):
    """A chain over a directory with no repository: its tree never reads as changed."""

    @override
    def is_dirty(self) -> bool:
        return False


_TASK = "Fix the parser bug in a.md"


class _StubDispatcher:
    """The dispatcher surface the loop reads besides `dispatch`.

    The loop rebuilds its tool list every turn; the defaults filter no tools and withhold nothing.
    """

    config = config_model.Config()
    allowed_tools: None = None

    def parallel_available(self) -> bool:
        """A stub offers the model no `parallel` tool."""
        return False

    def merge_child_available(self) -> bool:
        """The scenario has no child work to merge."""
        return False

    def answer_child_available(self) -> bool:
        """The scenario's model answers no child."""
        return False

    def background_children_available(self) -> bool:
        return False

    operator_wait_s: float = 0.0  # the time waited on the operator, which the guards subtract

    dag_available = True
    last_verification: None = None
    verify_withheld = False
    output_copier: None = None  # a stub runs no command, so it copies none

    def available_tool_names(
        self, policy: str | None = None, *, mcp: mcp_search.Offer | None = None
    ) -> tuple[str, ...]:
        return ()

    mcp = mcp_search.State()

    def mcp_descriptors(self, mode: kinds.SessionMode | None = None) -> mcp_search.Catalog:
        """No MCP servers, so nothing to add to the per-turn tool list."""
        return {}

    def metric_configured(self) -> bool:
        return True

    def skills_available(self) -> bool:
        return False

    def command_policy(self) -> str:
        return "ask"

    session_id = ""

    def tool_is_withheld(self, name: str, policy: str | None = None) -> bool:
        """The "ask" policy withholds nothing: the operator is asked at call time."""
        return False

    def running_commands(self) -> int:
        return 0

    def take_command_ends(self) -> tuple[()]:
        return ()

    def stop_requested_commands(self) -> tuple[background.ShellView, ...]:
        return ()

    def settle_background(self) -> None:
        """The turn boundary observes background commands; this scenario starts none."""


def _resp(
    *,
    text: str = "",
    thinking: str = "",
    tool_uses: tuple[tuple[str, str, dict[str, Any]], ...] = (),
    stop_reason: str = "end_turn",
) -> provider_types.ProviderResponse:
    """A provider response whose raw content mirrors what real providers build."""
    blocks: list[dict[str, Any]] = []
    if thinking:
        blocks.append({"type": "thinking", "thinking": thinking})
    if text:
        blocks.append({"type": "text", "text": text})
    for tu_id, name, tool_input in tool_uses:
        blocks.append({"type": "tool_use", "id": tu_id, "name": name, "input": tool_input})
    return provider_types.ProviderResponse(
        text=text,
        tool_uses=tuple({"id": i, "name": n, "input": inp} for i, n, inp in tool_uses),
        stop_reason=stop_reason,
        input_tokens=3,
        output_tokens=7,
        cache_read_tokens=0,
        cache_write_tokens=0,
        raw={"content": blocks},
    )


class _WorkerScript:
    """Scripted worker provider capturing each call's messages and the pre-call loop_state bytes."""

    def __init__(
        self, responses: list[provider_types.ProviderResponse], snap_path: pathlib.Path
    ) -> None:
        self._responses = responses
        self._snap_path = snap_path
        self.captured: list[dict[str, str]] = []

    def call(self, **kwargs: Any) -> provider_types.ProviderResponse:
        self.captured.append(
            {
                "messages": json.dumps(copy.deepcopy(kwargs["messages"]), ensure_ascii=False),
                "loop_state": self._snap_path.read_text(encoding="utf-8"),
            }
        )
        return self._responses[len(self.captured) - 1]


class _SummarizerScript:
    """Scripted summarizer: the gist distiller first, then the tier-2 restart summary.

    Both requests embed the transcript-tail renderer's output, pinning that renderer too.
    """

    def __init__(self) -> None:
        self.captured: list[dict[str, str]] = []

    def call(self, **kwargs: Any) -> provider_types.ProviderResponse:
        self.captured.append(
            {
                "system_head": str(kwargs["system"])[:60],
                "messages": json.dumps(kwargs["messages"], ensure_ascii=False),
            }
        )
        if len(self.captured) == 1:
            return _resp(text="a.md: parser spec; headers under 80 chars; END lines exempt")
        return _resp(text="PROGRESS: read a.md and b.md, verify runner is broken, grep found it.")


class _Dispatcher(_StubDispatcher):
    """Scripted tool results; serving the listing arms the manual compact request."""

    def __init__(self, compact_flag: list[bool]) -> None:
        self._compact_flag = compact_flag
        self.execution_id = "test-execution"

    def set_run_root_node_id(self, node_id: str) -> None:  # pragma: no cover - resume execution
        return None

    def resolved_skills(self) -> Any:  # pragma: no cover - not used by drive_loop
        return types.SimpleNamespace(warnings=[], enabled=[], always=[])

    def dispatch(
        self, name: str, tool_input: dict[str, Any], *, origin: object = None
    ) -> results.ToolResult:
        if name == "read_file" and tool_input["path"] == ".":
            self._compact_flag[0] = True
            return results.RawResult({"entries": ["b.md"]})
        if name == "read_file":
            path = str(tool_input.get("path", ""))
            body = {"a.md": "A" * 4000, "b.md": "B" * 600}[path]
            return results.RawResult({"content": body, "size": len(body)})
        if name == "run_verify_command":
            return results.ExecResult(
                returncode=1,
                stdout="",
                stderr="sh: 1: pytest: command not found",
                duration_s=0.05,
                exec_failed=False,
            )
        if name == "finish_session":
            return results.RawResult({"acknowledged": True})
        raise AssertionError(f"unexpected tool: {name}")


class _SteerOnce:
    """One steering request after the first completed turn."""

    def __init__(self) -> None:
        self.armed = True

    def requested(self) -> bool:
        return self.armed

    def prompt(self) -> str:
        return "focus on the parser first"

    def clear(self) -> None:
        self.armed = False


def _config() -> Any:
    return types.SimpleNamespace(
        sandbox=types.SimpleNamespace(hide_paths=()),
        models=turn_context.role_models(
            settled_notice_after_turns=3, stagnation_notice_after_s=300.0, task_finish_retries=3
        ),
        harness=types.SimpleNamespace(
            standing_patience=-1,
            went_quiet_max_nudges=4,
            loop_guard_kill_threshold=10,
            verify=types.SimpleNamespace(
                command=("pytest", "-q"),
                at_start=True,
                retries=2,
                timeout_s=60.0,
            ),
            metric=None,
            prompt=types.SimpleNamespace(decompose=False),
        ),
        git=types.SimpleNamespace(commit=types.SimpleNamespace(checkpoint_message="agent6")),
    )


_RESPONSES = [
    # turn 1: prose, a read and a broken verify, with a [harness] notice in the user message.
    _resp(
        thinking="scan the repo first",
        text="Reading a.md and running verify.",
        tool_uses=(
            ("tu-1a", "read_file", {"path": "a.md"}),
            ("tu-1b", "run_verify_command", {}),
        ),
        stop_reason="tool_use",
    ),
    # turn 2: went quiet; the empty assistant message is popped and a [harness] nudge appended.
    _resp(thinking="pondering silently"),
    # turn 3: another large read (feeds tier-1 pressure).
    _resp(tool_uses=(("tu-3", "read_file", {"path": "b.md"}),), stop_reason="tool_use"),
    # turn 4: a folder's listing; serving it arms the manual compact marker.
    _resp(tool_uses=(("tu-4", "read_file", {"path": "."}),), stop_reason="tool_use"),
    # turn 5 (post tier-2 restart): finish.
    _resp(tool_uses=(("tu-5", "finish_session", {"summary": "done"}),), stop_reason="tool_use"),
]


def _today() -> datetime.date:
    return datetime.date(2026, 12, 23)


def _stopped() -> float:
    return 0.0


# The budget line reads the date and the clock: both stand still, so each run sends the same bytes.
@mock.patch.object(loop_prepare, "datetime", mock.Mock(date=mock.Mock(today=_today)))
@mock.patch.object(guards, "time", mock.Mock(monotonic=_stopped))
@mock.patch.object(loop_opening, "prepare_prompt", harness_env.fixed_prompt)
def _run_scenario(tmp_dir: pathlib.Path) -> dict[str, Any]:
    snap_path = tmp_dir / "loop_state.json"
    compact_flag = [False]
    worker = _WorkerScript(list(_RESPONSES), snap_path)
    summarizer = _SummarizerScript()
    steer = _SteerOnce()
    pre_restart_state: list[str] = []

    def _compact_requested() -> str | None:
        if compact_flag[0] and not pre_restart_state:
            # The richest on-disk snapshot (post-tools turn 4), before the forced restart.
            pre_restart_state.append(snap_path.read_text(encoding="utf-8"))
        return "" if compact_flag[0] else None  # a plain /compact carries no focus

    def _compact_clear() -> None:
        compact_flag[0] = False

    wf = loop.Harness(
        build_parts=functools.partial(
            driver_parts.assemble,
            chain=_NoRepoChain(tmp_dir),
            config=_config(),
            provider=worker,
            compaction=compaction_window.CompactionSettings(
                summarizer="helper",
                helper_context_tokens=200000,
                helper=summarizer,
                drop_at_chars=2_000,
                keep_recent_turns=0,
            ),
        ),
        dispatcher=_Dispatcher(compact_flag),  # pyrefly: ignore[bad-argument-type]
        logger=lambda _msg: None,
        resume_state_path=snap_path,
        bridge=operator_bridge.OperatorBridge(
            steer_requested=steer.requested,
            steer_prompt=steer.prompt,
            steer_clear=steer.clear,
            compact_requested=_compact_requested,
            compact_clear=_compact_clear,
        ),
    )
    initial = {"role": "user", "content": [{"type": "text", "text": f"TASK:\n{_TASK}\n\nBegin."}]}
    result = loop_drive.drive_loop(
        wf,
        system="SYSTEM",
        conversation=loop_conversation.Conversation.from_wire([initial]),
        tool_calls=0,
        start_turn=1,
        root_task_id=None,
        original_task=_TASK,
    )
    assert result.completed is True and result.reason == "finish_session"
    assert len(worker.captured) == len(_RESPONSES)
    assert len(summarizer.captured) == 2
    assert len(pre_restart_state) == 1

    # Resume from the richest snapshot: save -> load -> save must be stable.
    resume_snap = tmp_dir / "resume" / "loop_state.json"
    resume_snap.parent.mkdir(parents=True, exist_ok=True)
    resume_snap.write_text(pre_restart_state[0], encoding="utf-8")
    resume_worker = _WorkerScript(
        [
            _resp(
                tool_uses=(("tu-r", "finish_session", {"summary": "done"}),), stop_reason="tool_use"
            )
        ],
        resume_snap,
    )
    wf2 = loop.Harness(
        build_parts=functools.partial(
            driver_parts.assemble,
            chain=_NoRepoChain(tmp_dir),
            config=_config(),
            provider=resume_worker,
            compaction=compaction_window.CompactionSettings(drop_at_chars=2_000),
        ),
        dispatcher=_Dispatcher([False]),  # pyrefly: ignore[bad-argument-type]
        logger=lambda _msg: None,
        resume_state_path=resume_snap,
    )
    resumed = wf2.resume()
    assert resumed.completed is True and resumed.reason == "finish_session"

    return {
        "worker_calls": worker.captured,
        "summarizer_calls": summarizer.captured,
        "pre_restart_loop_state": pre_restart_state[0],
        "final_loop_state": snap_path.read_text(encoding="utf-8"),
        "resume_call": resume_worker.captured[0],
    }


def test_loop_wire_matches_golden(tmp_path: pathlib.Path) -> None:
    got = _run_scenario(tmp_path)
    want = json.loads(_GOLDEN.read_text(encoding="utf-8"))
    # Compare piecewise so a mismatch names the drifted surface, not a wall.
    assert got["summarizer_calls"] == want["summarizer_calls"]
    for i, (g, w) in enumerate(zip(got["worker_calls"], want["worker_calls"], strict=True)):
        assert g["messages"] == w["messages"], f"worker call {i + 1} messages drifted"
        assert g["loop_state"] == w["loop_state"], f"worker call {i + 1} loop_state drifted"
    assert got["pre_restart_loop_state"] == want["pre_restart_loop_state"]
    assert got["final_loop_state"] == want["final_loop_state"]
    assert got["resume_call"] == want["resume_call"]


def test_scenario_exercises_the_shaping_paths(tmp_path: pathlib.Path) -> None:
    """Guard the scenario itself: the pin is only as strong as what the run walked through."""
    got = _run_scenario(tmp_path)
    calls = [json.loads(c["messages"]) for c in got["worker_calls"]]
    # The broken-verify text rides after the results: a text block ahead of a tool_result 400s.
    results_message = calls[1][3]["content"]
    assert [b["type"] for b in results_message] == ["tool_result", "tool_result", "text"]
    # The thinking-only message is popped, so every surviving assistant message is substantive.
    assert "focus on the parser first" in json.dumps(calls[2])
    assert "pondering silently" not in json.dumps(calls[2])
    assert all(
        any(b["type"] in ("text", "tool_use") for b in m["content"])
        for m in calls[2]
        if m["role"] == "assistant"
    )
    # Tier-1 gist elision landed before call 4.
    assert "distilled" in json.dumps(calls[3])
    # The restart quotes operator text and keeps the unread call and result together.
    assert "PROGRESS: read a.md and b.md" in json.dumps(calls[4][0])
    assert calls[4][1]["role"] == "assistant"
    assert calls[4][2]["content"][0]["type"] == "tool_result"
    # Rolling cache breakpoints: at most two marks, and call 2 keeps call 1's.
    for msgs in calls:
        marks = [
            b["cache_control"]
            for m in msgs
            if isinstance(m["content"], list)
            for b in m["content"]
            if "cache_control" in b
        ]
        assert len(marks) <= 2
        assert all(mark == {"type": "ephemeral"} for mark in marks)
    call1_marks = json.loads(got["worker_calls"][0]["messages"])[0]["content"][0]
    assert "cache_control" in call1_marks
    assert "cache_control" in json.loads(got["worker_calls"][1]["messages"])[0]["content"][0]


def _regenerate() -> None:
    """Rewrite the golden from the current code. Manual, reviewed only."""
    import tempfile

    with tempfile.TemporaryDirectory() as td:
        got = _run_scenario(pathlib.Path(td))
    _GOLDEN.write_text(json.dumps(got, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    _regenerate()
    print(f"regenerated {_GOLDEN}")

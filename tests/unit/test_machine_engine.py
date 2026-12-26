# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""Tests for the deterministic engine: run, outputs, branch, replay, recovery."""

from __future__ import annotations

import dataclasses
import json
import pathlib
from typing import Any

import pytest

from agent6 import kinds
from agent6.app.machine import agent, run, state_configs
from agent6.config import model as config_model
from agent6.machine import contracts, execution, live_world, semantics
from agent6.machine import engine as machine_engine
from agent6.machine import journal as machine_journal
from agent6.sandbox import jail, tool_paths

# A minimal tool/branch/terminal machine: scan -> (branch on scan.items) -> record -> stop.
COUNTER = """
machine = "counter"
version = 1
initial = "scan"

[budget]
max_usd = 1.0
max_transitions = 100

[vars.code]
scan = { type = "scan_result" }

[schemas.scan_result]
items = "list[str]"

[states.scan]
kind = "tool"
command = ["scan"]
output = "scan"
timeout_s = 5
on = { ok = "check", nonzero = "stop_fail", timeout = "stop_fail" }

[states.check]
kind = "branch"
when = [
  { if = "len(scan.items) == 0", goto = "stop_ok" },
  { else = true, goto = "record" },
]

[states.record]
kind = "tool"
command = ["record", "{{ scan.items }}"]
timeout_s = 5
on = { ok = "stop_ok", nonzero = "stop_fail", timeout = "stop_fail" }

[states.stop_ok]
kind = "terminal"
status = "ok"
reason = "done"

[states.stop_fail]
kind = "terminal"
status = "failed"
reason = "tool failed"
"""

# A waiting machine.
WAITER = """
machine = "waiter"
version = 1
initial = "poll"

[budget]
max_usd = 1.0
max_transitions = 100

[vars.operator]
secs = { type = "int", value = 1 }

[states.poll]
kind = "wait"
delay_s = "{{ secs }}"
on = { tick = "done", signal = "woken" }

[states.done]
kind = "terminal"
status = "ok"
reason = "ticked"

[states.woken]
kind = "terminal"
status = "ok"
reason = "signalled"
"""

# A mutable wait interval can become invalid at runtime; the engine fails cleanly.
WAITER_DYNAMIC_ZERO = """
machine = "waiter-dynamic-zero"
version = 1
initial = "poll"

[budget]
max_usd = 1.0
max_transitions = 100

[vars.code]
secs = { type = "int", default = 0 }

[states.poll]
kind = "wait"
delay_s = "{{ secs }}"
on = { tick = "done", signal = "woken" }

[states.done]
kind = "terminal"
status = "ok"
reason = "ticked"

[states.woken]
kind = "terminal"
status = "ok"
reason = "signalled"
"""

# A waiting machine with a non-zero poll interval (for --exit-on-wait).
WAITER_DELAYED = """
machine = "waiter-delayed"
version = 1
initial = "poll"

[budget]
max_usd = 1.0
max_transitions = 100

[vars.operator]
secs = { type = "int", value = 60 }

[states.poll]
kind = "wait"
delay_s = "{{ secs }}"
on = { tick = "done", signal = "woken" }

[states.done]
kind = "terminal"
status = "ok"
reason = "ticked"

[states.woken]
kind = "terminal"
status = "ok"
reason = "signalled"
"""

# A wait with no timer: park until a poke, then a tool consumes the poke payload.
FOREVER = """
machine = "forever"
version = 1
initial = "park"

[budget]
max_usd = 1.0
max_transitions = 100

[vars.code]
last = { type = "json", default = {} }

[states.park]
kind = "wait"
on = { signal = "record" }

[states.record]
kind = "tool"
command = ["record"]
output = "last"
timeout_s = 5
on = { ok = "stop_ok", nonzero = "stop_fail", timeout = "stop_fail" }

[states.stop_ok]
kind = "terminal"
status = "ok"
reason = "done"

[states.stop_fail]
kind = "terminal"
status = "failed"
reason = "fail"
"""


def _one_state(
    cfg: config_model.Config, isolation: kinds.IsolationLevel
) -> dict[str, state_configs.StateConfig]:
    """The resolved-config map of a world whose tool calls name no state."""
    return {"": state_configs.StateConfig(cfg, isolation)}


# A terminal's `notify` template that references an absent optional field raises at render.
NOTIFY_FAIL = """
machine = "notify-fail"
version = 1
initial = "route"

[budget]
max_transitions = 10

[schemas.r]
note = { type = "str", optional = true }

[vars.agent]
out = { type = "r", default = {} }

[states.route]
kind = "branch"
when = [ { else = true, goto = "done" } ]

[states.done]
kind = "terminal"
notify = "bye {{ out.note }}"
status = "ok"
reason = "finished"
"""


# A machine with a `notify` message on a tool state, plus a terminal.
NOTIFIER = """
machine = "notifier"
version = 1
initial = "work"

[budget]
max_usd = 1.0
max_transitions = 100

[vars.operator]
who = { type = "str", value = "ops" }

[states.work]
kind = "tool"
notify = { message = "hi {{ who }}", level = "warn" }
command = ["noop"]
timeout_s = 5
on = { ok = "done", nonzero = "done", timeout = "done" }

[states.done]
kind = "terminal"
status = "ok"
reason = "finished"
"""


# An unbounded loop, guarded only by max_transitions.
SPINNER = """
machine = "spinner"
version = 1
initial = "spin"

[budget]
max_usd = 1.0
max_transitions = 3

[states.spin]
kind = "tool"
command = ["noop"]
timeout_s = 5
on = { ok = "spin", nonzero = "spin", timeout = "spin" }
"""


# An agent state: review -> (branch on verdict.approved) -> stop_ok / stop_fail.
REVIEWER = """
machine = "reviewer"
version = 1
initial = "review"

[budget]
max_usd = 1.0
max_transitions = 100

[schemas.verdict]
approved = "bool"
note = "str"

[vars.agent]
verdict = { type = "verdict" }

[states.review]
kind = "agent"
prompt = "Review the change."
output = "verdict"
timeout_s = 600
on = { ok = "route", failed = "stop_fail", budget_exhausted = "halt", timeout = "expired" }

[states.route]
kind = "branch"
when = [
  { if = "verdict.approved", goto = "stop_ok" },
  { else = true, goto = "stop_fail" },
]

[states.stop_ok]
kind = "terminal"
status = "ok"
reason = "approved"

[states.stop_fail]
kind = "terminal"
status = "failed"
reason = "rejected"

[states.halt]
kind = "terminal"
status = "failed"
reason = "budget"

[states.expired]
kind = "terminal"
status = "failed"
reason = "timeout"
"""


# An agent state whose record output a terminal reads by field.
SCORER = """
machine = "scorer"
version = 1
initial = "score"

[budget]
max_usd = 1.0
max_transitions = 100

[schemas.score_result]
points = "int"

[vars.agent]
score = { type = "score_result" }

[states.score]
kind = "agent"
prompt = "Score it."
output = "score"
timeout_s = 60
on = { ok = "stop_ok", failed = "stop_fail", budget_exhausted = "stop_fail", timeout = "stop_fail" }

[states.stop_ok]
kind = "terminal"
status = "ok"
reason = "done"

[states.stop_fail]
kind = "terminal"
status = "failed"
reason = "fail"
"""


@dataclasses.dataclass
class FakeWorld:
    """A deterministic :class:`World`: programmed tool results and wakes."""

    tool_results: dict[str, contracts.ToolExecResult]
    wakes: list[contracts.WaitWake] = dataclasses.field(default_factory=list)
    clock: float = 1000.0
    calls: list[tuple[str, ...]] = dataclasses.field(default_factory=list)
    state_calls: list[tuple[tuple[str, ...], str]] = dataclasses.field(default_factory=list)
    agent_results: list[contracts.AgentExecResult] = dataclasses.field(default_factory=list)
    agent_calls: list[contracts.AgentRequest] = dataclasses.field(default_factory=list)
    sleep_deadlines: list[float | None] = dataclasses.field(default_factory=list)
    materialized: list[Any] = dataclasses.field(default_factory=list)
    notifications: list[tuple[str, str, str, str]] = dataclasses.field(default_factory=list)

    def run_tool(
        self,
        argv: tuple[str, ...],
        timeout_s: float,
        *,
        state: str = "",
        pass_env: tuple[str, ...] = (),
        step_seq: int = 0,
    ) -> contracts.ToolExecResult:
        self.calls.append(argv)
        self.state_calls.append((argv, state))
        return self.tool_results[argv[0]]

    def run_agent(self, request: contracts.AgentRequest) -> contracts.AgentExecResult:
        self.agent_calls.append(request)
        return self.agent_results.pop(0)

    def now(self) -> float:
        return self.clock

    def sleep_until(self, wake_epoch: float | None) -> contracts.WaitWake:
        self.sleep_deadlines.append(wake_epoch)
        return self.wakes.pop(0) if self.wakes else contracts.WaitWake("tick")

    def materialize_poke(self, payload: Any) -> None:
        self.materialized.append(payload)

    def notify(self, kind: str, state: str, message: str, level: str) -> None:
        self.notifications.append((kind, state, message, level))


def _ok(stdout: str = "") -> contracts.ToolExecResult:
    return contracts.ToolExecResult(exit_code=0, stdout=stdout, timed_out=False)


def _load(tmp_path: pathlib.Path, text: str) -> tuple[machine_journal.MachineJournal, pathlib.Path]:
    f = tmp_path / "m.asm.toml"
    f.write_text(text, encoding="utf-8")
    return machine_journal.MachineJournal(tmp_path / "inst"), f


def test_full_run_reaches_ok_terminal(tmp_path: pathlib.Path) -> None:
    journal, f = _load(tmp_path, COUNTER)
    spec = semantics.load_machine(f)
    world: contracts.World = FakeWorld({"scan": _ok('{"items": ["a", "b"]}'), "record": _ok()})
    result = machine_engine.drive(spec, journal, world, live=True)
    assert result == contracts.MachineResult("ok", "done", "stop_ok", 3)
    snap = journal.latest_snapshot()
    assert snap is not None
    assert snap.blackboard["scan"] == {"items": ["a", "b"]}


def test_branch_routes_to_ok_when_empty(tmp_path: pathlib.Path) -> None:
    journal, f = _load(tmp_path, COUNTER)
    spec = semantics.load_machine(f)
    world = FakeWorld({"scan": _ok('{"items": []}')})
    result = machine_engine.drive(spec, journal, world, live=True)
    # scan -> check -> stop_ok (record never runs)
    assert result == contracts.MachineResult("ok", "done", "stop_ok", 2)
    assert world.calls == [("scan",)]


def test_tool_stdout_violating_its_output_type_halts(tmp_path: pathlib.Path) -> None:
    """A tool output that fails its variable's type halts the machine with a clean failed result."""
    journal, f = _load(tmp_path, COUNTER)
    spec = semantics.load_machine(f)
    world = FakeWorld({"scan": _ok('{"items": "notalist"}')})
    result = machine_engine.drive(spec, journal, world, live=True)
    assert result.status == "failed"
    assert "does not match the type of 'scan'" in result.reason
    # The output was never written, so no snapshot carries a corrupted `scan`.
    snap = journal.latest_snapshot()
    assert snap is None or snap.blackboard.get("scan") == {}


# One tool state whose output variable's type each case sets.
TYPED_OUTPUT = """
machine = "typed"
version = 1
initial = "emit"

[budget]
max_transitions = 10

[schemas.r]
a = "int"

[vars.code]
out = {{ type = "{type}", default = {default} }}

[states.emit]
kind = "tool"
command = ["emit"]
output = "out"
timeout_s = 5
on = {{ ok = "done", nonzero = "done", timeout = "done" }}

[states.done]
kind = "terminal"
status = "ok"
reason = "done"
"""


@pytest.mark.parametrize(
    ("type_", "default", "stdout", "stored"),
    [
        ("int", "0", "3", 3),
        ("str", '""', '"text"', "text"),
        ("list[str]", "[]", '["a", "b"]', ["a", "b"]),
        ("json", "{}", '{"k": [1]}', {"k": [1]}),
        ("r", "{ a = 0 }", '{"a": 1}', {"a": 1}),
    ],
    ids=["int", "str", "list", "json", "record"],
)
def test_a_tool_output_fills_its_variable_with_the_parsed_value(
    tmp_path: pathlib.Path, type_: str, default: str, stdout: str, stored: object
) -> None:
    journal, f = _load(tmp_path, TYPED_OUTPUT.format(type=type_, default=default))
    spec = semantics.load_machine(f)
    result = machine_engine.drive(spec, journal, FakeWorld({"emit": _ok(stdout)}), live=True)
    assert result.status == "ok", result.reason
    snap = journal.latest_snapshot()
    assert snap is not None and snap.blackboard["out"] == stored


@pytest.mark.parametrize(
    ("type_", "default", "stdout", "problem"),
    [
        ("str", '""', "text", "tool stdout is not valid JSON for 'out'"),
        ("int", "0", '"3"', "does not match the type of 'out'"),
        ("r", "{ a = 0 }", '{"a": 1, "b": 2}', "unknown field 'b'"),
        ("r", "{ a = 0 }", "{}", "missing required field 'a'"),
    ],
    ids=["raw-text", "int-as-str", "unknown-field", "missing-field"],
)
def test_a_tool_output_that_does_not_fit_its_variable_halts(
    tmp_path: pathlib.Path, type_: str, default: str, stdout: str, problem: str
) -> None:
    """A record output is strict: every required field present and no undeclared one."""
    journal, f = _load(tmp_path, TYPED_OUTPUT.format(type=type_, default=default))
    spec = semantics.load_machine(f)
    result = machine_engine.drive(spec, journal, FakeWorld({"emit": _ok(stdout)}), live=True)
    assert result.status == "failed"
    assert problem in result.reason, result.reason


@pytest.mark.parametrize(
    ("type_", "default", "stdout", "problem"),
    [
        ("int", "0", "null", "tool stdout: expected int, got null"),
        ("int", "0", "1.0", "tool stdout: expected int, got number 1.0"),
        ("int", "0", "true", "tool stdout: expected int, got true"),
        ("str", '""', "3", "tool stdout: expected str, got number 3"),
        ("list[str]", "[]", '{"a": 1}', "tool stdout: expected list, got object"),
        ("r", "{ a = 0 }", '["a"]', "tool stdout: expected object for record 'r', got array"),
        ("r", "{ a = 0 }", '{"a": "1"}', "tool stdout.a: expected int, got string"),
        ("json", "{}", "\ufeff{}", "Unexpected byte order mark (U+FEFF)"),
    ],
    ids=["null", "float-for-int", "bool-for-int", "int-for-str", "object", "array", "str", "bom"],
)
def test_a_tool_output_problem_names_json_types(
    tmp_path: pathlib.Path, type_: str, default: str, stdout: str, problem: str
) -> None:
    """Problems named Python types (`NoneType`, `dict`) and a BOM advised `utf-8-sig`."""
    journal, f = _load(tmp_path, TYPED_OUTPUT.format(type=type_, default=default))
    spec = semantics.load_machine(f)
    result = machine_engine.drive(spec, journal, FakeWorld({"emit": _ok(stdout)}), live=True)
    assert result.status == "failed"
    assert problem in result.reason, result.reason
    assert "utf-8-sig" not in result.reason


@pytest.mark.parametrize(
    ("stdout", "reason"),
    [
        (
            "1" * 5000,
            "tool stdout is not valid JSON for 'out':"
            " an integer has 5000 digits; the limit is 4300",
        ),
        (
            "[" * 100_000 + "]" * 100_000,
            "tool stdout for 'out' is nested 100000 levels deep; the limit is 100",
        ),
    ],
    ids=["5000-digit-int", "deep-nesting"],
)
def test_a_tool_output_json_loads_refuses_halts_and_replays(
    tmp_path: pathlib.Path, stdout: str, reason: str
) -> None:
    """`json.loads` raises ValueError past 4,300 digits, advising `sys.set_int_max_str_digits()`."""
    journal, f = _load(tmp_path, TYPED_OUTPUT.format(type="json", default="{}"))
    spec = semantics.load_machine(f)
    result = machine_engine.drive(spec, journal, FakeWorld({"emit": _ok(stdout)}), live=True)
    assert result.status == "failed"
    assert reason in result.reason, result.reason
    assert isinstance(journal.read()[-1], machine_journal.MachineEnd)
    assert machine_engine.drive(spec, journal, None, live=False).status == "failed"


def test_a_tool_output_the_jail_cut_says_it_was_cut(tmp_path: pathlib.Path) -> None:
    """Past 8 MiB the jail drops the middle, and the reason was a parse error at a byte offset."""
    journal, f = _load(tmp_path, TYPED_OUTPUT.format(type="json", default="{}"))
    spec = semantics.load_machine(f)
    gap = "\n[agent6-jail] output over the retained cap; 12648448 bytes omitted here\n"
    stdout = '{"k": "' + "a" * 10 + gap + "b" * 10 + '"}'
    result = machine_engine.drive(spec, journal, FakeWorld({"emit": _ok(stdout)}), live=True)
    assert result.status == "failed"
    want = "for 'out' passed the 8MiB capture limit and was cut: 12648448 bytes omitted"
    assert want in result.reason, result.reason
    assert "not valid JSON" not in result.reason


def test_a_str_output_given_bare_text_says_to_print_a_json_string(tmp_path: pathlib.Path) -> None:
    """Bare text into a `str` output failed with only the parser's byte offset."""
    journal, f = _load(tmp_path, TYPED_OUTPUT.format(type="str", default='""'))
    spec = semantics.load_machine(f)
    result = machine_engine.drive(spec, journal, FakeWorld({"emit": _ok("hello\n")}), live=True)
    assert result.status == "failed"
    assert 'a `str` output prints a JSON string, with the quotes: "text"' in result.reason


@pytest.mark.parametrize("depth", [101, 600, 5000])
def test_a_tool_output_nested_past_the_limit_halts_and_replays(
    tmp_path: pathlib.Path, depth: int
) -> None:
    """Past 198 levels a snapshot or a journal line did not read back, or the type check crashed."""
    journal, f = _load(tmp_path, TYPED_OUTPUT.format(type="json", default="{}"))
    spec = semantics.load_machine(f)
    stdout = "[" * depth + "]" * depth
    result = machine_engine.drive(spec, journal, FakeWorld({"emit": _ok(stdout)}), live=True)
    assert result.status == "failed"
    want = f"tool stdout for 'out' is nested {depth} levels deep; the limit is 100"
    assert want in result.reason, result.reason
    assert isinstance(journal.read()[-1], machine_journal.MachineEnd)
    assert machine_engine.drive(spec, journal, None, live=False).status == "failed"


@pytest.mark.parametrize("constant", ["NaN", "Infinity", "-Infinity"])
def test_a_json_output_refuses_the_non_json_constants(
    tmp_path: pathlib.Path, constant: str
) -> None:
    """A stored NaN rendered `NaN` in the run's reason while the snapshot wrote it as null."""
    journal, f = _load(tmp_path, TYPED_OUTPUT.format(type="json", default="{}"))
    spec = semantics.load_machine(f)
    stdout = f'{{"k": [{constant}]}}'
    result = machine_engine.drive(spec, journal, FakeWorld({"emit": _ok(stdout)}), live=True)
    assert result.status == "failed"
    assert f"{constant} is not a JSON value" in result.reason, result.reason


def test_tool_nonzero_routes_to_failure(tmp_path: pathlib.Path) -> None:
    journal, f = _load(tmp_path, COUNTER)
    spec = semantics.load_machine(f)
    world = FakeWorld({"scan": contracts.ToolExecResult(exit_code=1, stdout="", timed_out=False)})
    result = machine_engine.drive(spec, journal, world, live=True)
    assert result.status == "failed"
    assert result.state == "stop_fail"


def test_tool_stderr_is_journaled_on_the_fact(tmp_path: pathlib.Path) -> None:
    # A failing tool's stderr flows into the journal; routing still keys off exit_code.
    journal, f = _load(tmp_path, COUNTER)
    spec = semantics.load_machine(f)
    world = FakeWorld(
        {
            "scan": contracts.ToolExecResult(
                exit_code=2, stdout="", timed_out=False, stderr="boom: bad flag\n"
            )
        }
    )
    assert machine_engine.drive(spec, journal, world, live=True).state == "stop_fail"
    tool_steps = [
        e
        for e in journal.read()
        if isinstance(e, machine_journal.StepEvent) and isinstance(e.fact, machine_journal.ToolFact)
    ]
    assert tool_steps
    fact = tool_steps[0].fact
    assert isinstance(fact, machine_journal.ToolFact) and fact.stderr == "boom: bad flag\n"


def test_tool_timeout_routes_to_failure(tmp_path: pathlib.Path) -> None:
    journal, f = _load(tmp_path, COUNTER)
    spec = semantics.load_machine(f)
    world = FakeWorld({"scan": contracts.ToolExecResult(exit_code=0, stdout="", timed_out=True)})
    result = machine_engine.drive(spec, journal, world, live=True)
    assert result.status == "failed"
    assert result.state == "stop_fail"


def test_empty_tool_stdout_is_not_json_for_a_json_output(tmp_path: pathlib.Path) -> None:
    """An output is one JSON value; an empty stdout is malformed, not a null."""
    journal, f = _load(tmp_path, FOREVER)
    spec = semantics.load_machine(f)
    world = FakeWorld({"record": _ok("")}, wakes=[contracts.WaitWake("signal")])

    result = machine_engine.drive(spec, journal, world, live=True)

    assert result.status == "failed"
    assert "not valid JSON" in result.reason
    snapshot = journal.latest_snapshot()
    assert snapshot is not None and snapshot.blackboard["last"] == {}


def test_tool_bad_stdout_fails_clean_without_poisoning_journal(tmp_path: pathlib.Path) -> None:
    # Non-JSON stdout halts FAILED cleanly and never journals the poison fact.
    journal, f = _load(tmp_path, COUNTER)
    spec = semantics.load_machine(f)
    world = FakeWorld({"scan": _ok("not json at all")})
    result = machine_engine.drive(spec, journal, world, live=True)
    assert result.status == "failed"
    assert "not valid JSON" in result.reason
    # No StepEvent was written: only MachineBegin + MachineEnd.
    events = journal.read()
    assert not any(isinstance(e, machine_journal.StepEvent) for e in events)
    assert isinstance(events[-1], machine_journal.MachineEnd)
    # Replay over the same journal returns the failure, it does not raise.
    replayed = machine_engine.drive(spec, journal, None, live=False)
    assert replayed.status == "failed"


def test_recovery_rejects_a_tool_route_that_disagrees_with_its_fact(tmp_path: pathlib.Path) -> None:
    """A successful tool fact determines `ok`; a journal cannot relabel it during crash recovery."""
    journal, f = _load(tmp_path, COUNTER)
    spec = semantics.load_machine(f)
    journal.ensure_dirs()
    journal.begin(machine="counter", version=1)
    journal.append(
        machine_journal.StepEvent(
            ts="t",
            seq=0,
            state="scan",
            label="nonzero",
            goto="stop_fail",
            fact=machine_journal.ToolFact(exit_code=0, stdout='{"items": []}', timed_out=False),
        )
    )
    journal.append(
        machine_journal.MachineEnd(
            ts="t", status="failed", reason="tool failed", state="stop_fail", transitions=1
        )
    )

    with pytest.raises(contracts.EngineError, match="fact implies label 'ok'"):
        machine_engine.drive(spec, journal, None, live=False)


def test_recovery_rejects_a_branch_choice_that_the_blackboard_did_not_take(
    tmp_path: pathlib.Path,
) -> None:
    """A branch is pure, so replay recomputes its winning clause and trusts no journaled index."""
    journal, f = _load(tmp_path, COUNTER)
    spec = semantics.load_machine(f)
    journal.ensure_dirs()
    journal.begin(machine="counter", version=1)
    journal.append(
        machine_journal.StepEvent(
            ts="t",
            seq=0,
            state="scan",
            label="ok",
            goto="check",
            fact=machine_journal.ToolFact(exit_code=0, stdout='{"items": []}', timed_out=False),
        )
    )
    journal.append(
        machine_journal.StepEvent(
            ts="t",
            seq=1,
            state="check",
            label="else",
            goto="record",
            fact=machine_journal.BranchFact(clause_index=1),
        )
    )

    with pytest.raises(contracts.EngineError, match=r"branch fact selects clause 1.*clause 0"):
        machine_engine.drive(spec, journal, None, live=False)


def test_recovery_rejects_a_journal_without_its_begin_event(tmp_path: pathlib.Path) -> None:
    journal, f = _load(tmp_path, COUNTER)
    spec = semantics.load_machine(f)
    journal.ensure_dirs()
    journal.append(
        machine_journal.StepEvent(
            ts="t",
            seq=0,
            state="scan",
            label="ok",
            goto="check",
            fact=machine_journal.ToolFact(exit_code=0, stdout='{"items": []}', timed_out=False),
        )
    )

    with pytest.raises(contracts.EngineError, match=r"must start with a machine\.begin"):
        machine_engine.drive(spec, journal, None, live=False)


def test_recovery_rejects_a_goto_the_state_never_declared(tmp_path: pathlib.Path) -> None:
    # A fabricated destination fails loudly at its own event.
    journal, f = _load(tmp_path, COUNTER)
    spec = semantics.load_machine(f)
    journal.ensure_dirs()
    journal.begin(machine="counter", version=1)
    journal.append(
        machine_journal.StepEvent(
            ts="t",
            seq=0,
            state="scan",
            label="ok",
            goto="ghost",  # not an edge scan declares
            fact=machine_journal.ToolFact(exit_code=0, stdout='{"items": []}', timed_out=False),
        )
    )
    with pytest.raises(contracts.EngineError, match="not an edge"):
        machine_engine.drive(spec, journal, FakeWorld({}), live=True)


def test_recovery_rejects_a_state_the_edited_file_dropped(tmp_path: pathlib.Path) -> None:
    # A journal against a machine file edited to drop the destination fails loudly, not KeyError.
    journal, _f = _load(tmp_path, COUNTER)
    journal.ensure_dirs()
    journal.begin(machine="counter", version=1)
    journal.append(
        machine_journal.StepEvent(
            ts="t",
            seq=0,
            state="scan",
            label="ok",
            goto="check",  # a real edge when recorded
            fact=machine_journal.ToolFact(exit_code=0, stdout='{"items": ["a"]}', timed_out=False),
        )
    )
    journal.append(
        machine_journal.StepEvent(
            ts="t",
            seq=1,
            state="check",
            label="[1]",
            goto="record",
            fact=machine_journal.BranchFact(clause_index=1),
        ),
    )
    edited = COUNTER.replace(
        """[states.record]
kind = "tool"
command = ["record", "{{ scan.items }}"]
timeout_s = 5
on = { ok = "stop_ok", nonzero = "stop_fail", timeout = "stop_fail" }

""",
        "",
    ).replace('{ else = true, goto = "record" }', '{ else = true, goto = "stop_ok" }')
    edited_dir = tmp_path / "edited"
    edited_dir.mkdir()
    spec = semantics.load_machine(_load(edited_dir, edited)[1])
    with pytest.raises(contracts.EngineError, match=r"no longer declares|not an edge"):
        machine_engine.drive(spec, journal, FakeWorld({}), live=True)


def test_recovery_rejects_machine_id_mismatch_after_the_journal_ended(
    tmp_path: pathlib.Path,
) -> None:
    """A terminal journal still belongs to its recorded machine, not a spec reusing the dir."""
    journal, f = _load(tmp_path, COUNTER)
    spec = semantics.load_machine(f)
    machine_engine.drive(spec, journal, FakeWorld({"scan": _ok('{"items": []}')}), live=True)
    other_path = tmp_path / "other.asm.toml"
    other_path.write_text(
        COUNTER.replace('machine = "counter"', 'machine = "other"'), encoding="utf-8"
    )
    other = semantics.load_machine(other_path)

    with pytest.raises(contracts.EngineError, match="started by machine 'counter'"):
        machine_engine.drive(other, journal, None, live=True)


def test_recovery_rejects_machine_id_mismatch(tmp_path: pathlib.Path) -> None:
    # A different machine reusing the same instance id is caught up front.
    journal, f = _load(tmp_path, COUNTER)
    spec = semantics.load_machine(f)
    journal.ensure_dirs()
    journal.begin(machine="someone_else", version=1)
    with pytest.raises(contracts.EngineError, match="someone_else"):
        machine_engine.drive(spec, journal, FakeWorld({}), live=True)


def test_record_splices_a_list_field_of_the_output(tmp_path: pathlib.Path) -> None:
    journal, f = _load(tmp_path, COUNTER)
    spec = semantics.load_machine(f)
    world = FakeWorld({"scan": _ok('{"items": ["x", "y", "z"]}'), "record": _ok()})
    machine_engine.drive(spec, journal, world, live=True)
    assert world.calls == [("scan",), ("record", "x", "y", "z")]


def test_replay_reproduces_path_without_world(tmp_path: pathlib.Path) -> None:
    journal, f = _load(tmp_path, COUNTER)
    spec = semantics.load_machine(f)
    world = FakeWorld({"scan": _ok('{"items": ["a"]}'), "record": _ok()})
    live = machine_engine.drive(spec, journal, world, live=True)
    replayed = machine_engine.drive(spec, journal, None, live=False)
    assert replayed == live


def test_replay_of_incomplete_journal(tmp_path: pathlib.Path) -> None:
    journal, f = _load(tmp_path, COUNTER)
    spec = semantics.load_machine(f)
    journal.ensure_dirs()
    journal.begin(machine="counter", version=1)
    journal.append(
        machine_journal.StepEvent(
            ts="t",
            seq=0,
            state="scan",
            label="ok",
            goto="check",
            fact=machine_journal.ToolFact(exit_code=0, stdout='{"items": ["a"]}', timed_out=False),
        )
    )
    result = machine_engine.drive(spec, journal, None, live=False)
    assert result.status == "incomplete"
    assert result.state == "check"
    assert result.transitions == 1


def test_crash_recovery_continues_without_redoing_step(tmp_path: pathlib.Path) -> None:
    journal, f = _load(tmp_path, COUNTER)
    spec = semantics.load_machine(f)
    # A crash after `scan`: recovery rebuilds `items` from the fact and continues from `check`.
    journal.ensure_dirs()
    journal.begin(machine="counter", version=1)
    journal.append(
        machine_journal.StepEvent(
            ts="t",
            seq=0,
            state="scan",
            label="ok",
            goto="check",
            fact=machine_journal.ToolFact(
                exit_code=0, stdout='{"items": ["a", "b"]}', timed_out=False
            ),
        )
    )
    world = FakeWorld({"record": _ok()})  # no "scan" — proving it is not re-run
    result = machine_engine.drive(spec, journal, world, live=True)
    assert result == contracts.MachineResult("ok", "done", "stop_ok", 3)
    assert world.calls == [("record", "a", "b")]


def test_resume_finished_machine_is_idempotent(tmp_path: pathlib.Path) -> None:
    journal, f = _load(tmp_path, COUNTER)
    spec = semantics.load_machine(f)
    world = FakeWorld({"scan": _ok('{"items": []}')})
    first = machine_engine.drive(spec, journal, world, live=True)
    # A second run with no world at all returns the recorded terminal result.
    again = machine_engine.drive(spec, journal, None, live=True)
    assert again == first


def test_max_transitions_halts_loop(tmp_path: pathlib.Path) -> None:
    """A transition count equal to its cap is reached, not exceeded."""
    journal, f = _load(tmp_path, SPINNER)
    spec = semantics.load_machine(f)
    world = FakeWorld({"noop": _ok()})
    result = machine_engine.drive(spec, journal, world, live=True)
    assert result.status == "failed"
    assert result.reason == "max_transitions (3) reached"
    assert result.transitions == 3


def test_wait_tick_path(tmp_path: pathlib.Path) -> None:
    journal, f = _load(tmp_path, WAITER)
    spec = semantics.load_machine(f)
    world = FakeWorld({}, wakes=[contracts.WaitWake("tick")])
    result = machine_engine.drive(spec, journal, world, live=True)
    assert result == contracts.MachineResult("ok", "ticked", "done", 1)
    events = journal.read()
    step = next(e for e in events if isinstance(e, machine_journal.StepEvent))
    assert step.label == "tick"


def test_wait_zero_dynamic_interval_fails_cleanly(tmp_path: pathlib.Path) -> None:
    journal, f = _load(tmp_path, WAITER_DYNAMIC_ZERO)
    spec = semantics.load_machine(f)
    result = machine_engine.drive(spec, journal, FakeWorld({}), live=True)
    assert result.status == "failed"
    assert "`delay_s` must be >= 1" in result.reason
    assert not any(isinstance(event, machine_journal.StepEvent) for event in journal.read())


def test_run_tool_uses_the_injected_jail_runner(tmp_path: pathlib.Path) -> None:
    """The tool step executes through LiveWorld.jail_runner, the seam a run-machine overrides."""
    seen: list[kinds.JailPolicy] = []

    def _runner(
        state: str, policy: kinds.JailPolicy, events_log: pathlib.Path | None
    ) -> kinds.CommandResult:
        seen.append(policy)
        return kinds.CommandResult(
            argv=policy.argv, returncode=0, stdout="{}", stderr="", duration_s=0.0
        )

    world = live_world.LiveWorld(
        cwd=tmp_path,
        journal=machine_journal.MachineJournal(tmp_path / "i"),
        tool_policy=lambda state, argv, timeout_s, pass_env: kinds.JailPolicy(
            cwd=tmp_path, argv=argv
        ),
        jail_runner=_runner,
    )
    res = world.run_tool(("echo", "hi"), 5.0)
    assert res.exit_code == 0 and not res.timed_out
    assert [p.argv for p in seen] == [("echo", "hi")]


def test_exit_on_wait_zero_dynamic_interval_fails_cleanly(tmp_path: pathlib.Path) -> None:
    # The --exit-on-wait path halts FAILED with a journaled MachineEnd too.
    journal, f = _load(tmp_path, WAITER_DYNAMIC_ZERO)
    spec = semantics.load_machine(f)
    result = machine_engine.drive(spec, journal, FakeWorld({}), live=True, exit_on_wait=True)
    assert result.status == "failed"
    assert "`delay_s` must be >= 1" in result.reason
    assert isinstance(journal.read()[-1], machine_journal.MachineEnd)


def test_wait_signal_path(tmp_path: pathlib.Path) -> None:
    journal, f = _load(tmp_path, WAITER)
    spec = semantics.load_machine(f)
    world = FakeWorld({}, wakes=[contracts.WaitWake("signal")])
    result = machine_engine.drive(spec, journal, world, live=True)
    assert result == contracts.MachineResult("ok", "signalled", "woken", 1)


def test_a_foreground_wait_persists_its_deadline_before_sleeping(tmp_path: pathlib.Path) -> None:
    """The foreground wait persists the same durable PendingWait as --exit-on-wait does.

    A restart resumes the pre-existing pending for the state instead of recomputing from now().
    """

    class _ClockedWorld:
        def __init__(self, journal: machine_journal.MachineJournal) -> None:
            self._journal = journal
            self.slept: list[float | None] = []
            self.persisted: list[float | None] = []

        def run_tool(
            self,
            argv: Any,
            timeout_s: Any,
            *,
            state: Any = "",
            pass_env: Any = (),
            step_seq: int = 0,
        ) -> Any:
            raise AssertionError("no tool states")

        def run_agent(self, request: Any, events_log: Any = None) -> Any:
            raise AssertionError("no agent states")

        def now(self) -> float:
            return 1000.0

        def sleep_until(self, wake_epoch: float | None) -> contracts.WaitWake:
            pending = self._journal.read_pending_wait()
            self.persisted.append(None if pending is None else pending.wake_epoch)
            self.slept.append(wake_epoch)
            return contracts.WaitWake("tick")

        def materialize_poke(self, payload: Any) -> None:
            pass

        def notify(self, kind: str, state: str, message: str, level: str) -> None:
            pass

    journal, f = _load(tmp_path, WAITER_DELAYED)
    spec = semantics.load_machine(f)
    world = _ClockedWorld(journal)
    assert machine_engine.drive(spec, journal, world, live=True).status == "ok"
    # The deadline was durable before the sleep, and the sleep received it.
    assert world.persisted == [1060.0]
    assert world.slept == [1060.0]
    assert journal.read_pending_wait() is None  # consumed wake leaves no stale park

    # Restart mid-sleep: the persisted instant is resumed, never recomputed.
    other = tmp_path / "other"
    journal2 = machine_journal.MachineJournal(other / "inst")
    journal2.write_pending_wait(machine_journal.PendingWait(state="poll", wake_epoch=1013.5))
    world2 = _ClockedWorld(journal2)
    assert machine_engine.drive(spec, journal2, world2, live=True).status == "ok"
    assert world2.slept == [1013.5]


def test_a_signal_wake_acks_its_poke_after_the_step(tmp_path: pathlib.Path) -> None:
    """A poke's claim file outlives take_signal and is dropped once the step is durable."""
    journal, f = _load(tmp_path, WAITER)
    spec = semantics.load_machine(f)
    journal.poke("p")
    assert journal.take_signal() == (True, "p")  # the claim is made, unacked
    world = FakeWorld({}, wakes=[contracts.WaitWake("signal", "p")])
    result = machine_engine.drive(spec, journal, world, live=True)
    assert result == contracts.MachineResult("ok", "signalled", "woken", 1)
    assert not journal.signal_path.with_suffix(".consuming").exists()
    assert journal.take_signal() == (False, None)


def test_a_wake_record_outlives_the_step_that_consumes_it(tmp_path: pathlib.Path) -> None:
    """The wait record is dropped only once the transition it produced is in the journal."""
    journal, f = _load(tmp_path, WAITER)
    spec = semantics.load_machine(f)
    armed: list[machine_journal.PendingWait | None] = []
    appended = journal.append

    def _die_on_the_step(event: object) -> None:
        if isinstance(event, machine_journal.StepEvent):
            armed.append(journal.read_pending_wait())
            raise KeyboardInterrupt("died between the wake and its StepEvent")
        appended(event)  # pyrefly: ignore[bad-argument-type]

    journal.append = _die_on_the_step  # pyrefly: ignore[method-assign]
    with pytest.raises(KeyboardInterrupt):
        machine_engine.drive(
            spec, journal, FakeWorld({}, wakes=[contracts.WaitWake("tick")]), live=True
        )
    journal.append = appended  # pyrefly: ignore[method-assign]

    # The armed record survives for the restart, so the wait resumes on the same instant.
    assert armed and armed[0] is not None
    assert journal.read_pending_wait() == armed[0]


def test_notify_journals_event_and_fires_hook(tmp_path: pathlib.Path) -> None:
    journal, f = _load(tmp_path, NOTIFIER)
    spec = semantics.load_machine(f)
    world = FakeWorld({"noop": _ok()})
    result = machine_engine.drive(spec, journal, world, live=True)
    assert result.status == "ok"
    # The `notify` message rendered and journaled on entry to `work`.
    note = next(e for e in journal.read() if isinstance(e, machine_journal.MachineNotify))
    assert note.state == "work"
    assert note.message == "hi ops"
    assert note.level == "warn"
    # The operator hook fired for the notify AND the terminal end.
    assert ("notify", "work", "hi ops", "warn") in world.notifications
    assert ("end", "done", "finished", "ok") in world.notifications


def test_terminal_notify_render_failure_keeps_status_but_is_never_silent(
    tmp_path: pathlib.Path,
) -> None:
    """`notify` is presentation only: a render failure is journaled, never a status flip."""
    journal, f = _load(tmp_path, NOTIFY_FAIL)
    spec = semantics.load_machine(f)
    world = FakeWorld({})
    result = machine_engine.drive(spec, journal, world, live=True)
    assert result.status == "ok"
    assert result.reason == "finished"
    note = next(e for e in journal.read() if isinstance(e, machine_journal.MachineNotify))
    assert note.level == "error" and "notify failed" in note.message
    assert any(
        kind == "notify" and level == "error" and "notify failed" in message
        for kind, _state, message, level in world.notifications
    )
    events_ok = journal.read()
    assert isinstance(events_ok[-1], machine_journal.MachineEnd)
    assert events_ok[-1].status == "ok"


def test_a_terminal_reason_is_rendered_against_the_blackboard(tmp_path: pathlib.Path) -> None:
    """`{{ ... }}` in a terminal `reason` renders as `notify` does: the end, the hook, a replay."""
    journal, f = _load(
        tmp_path, NOTIFIER.replace('reason = "finished"', 'reason = "finished for {{ who }}"')
    )
    spec = semantics.load_machine(f)
    world = FakeWorld({"noop": _ok()})
    result = machine_engine.drive(spec, journal, world, live=True)
    assert (result.status, result.reason) == ("ok", "finished for ops")
    end = journal.read()[-1]
    assert isinstance(end, machine_journal.MachineEnd) and end.reason == "finished for ops"
    assert ("end", "done", "finished for ops", "ok") in world.notifications
    replayed = machine_engine.drive(spec, journal, FakeWorld({}), live=False)
    assert replayed.reason == "finished for ops"


def test_a_terminal_reason_that_cannot_render_keeps_its_status_and_says_so(
    tmp_path: pathlib.Path,
) -> None:
    """A `reason` whose reference is absent at the end never flips the status or goes silent."""
    body = NOTIFY_FAIL.replace('notify = "bye {{ out.note }}"\n', "").replace(
        'reason = "finished"', 'reason = "finished: {{ out.note }}"'
    )
    journal, f = _load(tmp_path, body)
    spec = semantics.load_machine(f)
    result = machine_engine.drive(spec, journal, FakeWorld({}), live=True)
    assert result.status == "ok"
    assert result.reason.startswith("finished: {{ out.note }} (reason not rendered: ")
    end = journal.read()[-1]
    assert isinstance(end, machine_journal.MachineEnd) and end.reason == result.reason


def test_live_world_materializes_poke_atomically(tmp_path: pathlib.Path) -> None:
    data_dir = tmp_path / "data"
    world = live_world.LiveWorld(
        cwd=tmp_path, journal=machine_journal.MachineJournal(tmp_path / "i"), data_dir=data_dir
    )
    world.materialize_poke({"cmd": "go", "n": 2})
    poke = data_dir / "poke.json"
    assert json.loads(poke.read_text(encoding="utf-8")) == {"cmd": "go", "n": 2}
    # No leftover temp file (atomic temp+rename), so a reader never sees a torn file.
    assert not (data_dir / "poke.json.tmp").exists()
    # No data dir -> a silent no-op, never a crash.
    live_world.LiveWorld(
        cwd=tmp_path, journal=machine_journal.MachineJournal(tmp_path / "i")
    ).materialize_poke("x")


def test_data_dir_env_matches_jail_mount(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # The data dir lives outside cwd; the jail mounts it at its real path in every isolation.

    data_dir = tmp_path / "state" / "machines" / "m" / "data"
    captured: dict[str, kinds.JailPolicy] = {}

    def fake_run_in_jail(policy: kinds.JailPolicy) -> kinds.CommandResult:
        captured["policy"] = policy
        return kinds.CommandResult(
            argv=policy.argv, returncode=0, stdout="{}", stderr="", duration_s=0.0
        )

    monkeypatch.setattr(jail, "run_in_jail", fake_run_in_jail)

    levels: tuple[kinds.IsolationLevel, ...] = ("full", "partial")
    for isolation in levels:
        world = live_world.LiveWorld(
            cwd=tmp_path,
            journal=machine_journal.MachineJournal(tmp_path / "i"),
            data_dir=data_dir,
            tool_policy=run.machine_tool_policy_factory(
                _one_state(config_model.Config(), isolation),
                tmp_path,
                protect_paths=(),
                data_dir=data_dir,
                shared_writes=(),
            ),
        )
        world.run_tool(("python3", "x.py"), 5.0)
        policy = captured["policy"]
        assert dict(policy.env)["AGENT6_MACHINE_DATA_DIR"] == str(data_dir)
        assert data_dir in policy.extra_rw_paths


def test_tool_jails_carry_the_operator_hide_paths(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A machine's tool jails are jailed commands like any other; hide_paths reaches them."""
    captured: dict[str, kinds.JailPolicy] = {}

    def fake_run_in_jail(policy: kinds.JailPolicy) -> kinds.CommandResult:
        captured["policy"] = policy
        return kinds.CommandResult(
            argv=policy.argv, returncode=0, stdout="", stderr="", duration_s=0.0
        )

    monkeypatch.setattr(jail, "run_in_jail", fake_run_in_jail)
    hidden = tmp_path / "cred.txt"
    cfg = config_model.Config.model_validate({"sandbox": {"hide_paths": [str(hidden)]}})
    world = live_world.LiveWorld(
        cwd=tmp_path,
        journal=machine_journal.MachineJournal(tmp_path / "i"),
        tool_policy=run.machine_tool_policy_factory(
            _one_state(cfg, "full"), tmp_path, protect_paths=(), data_dir=None, shared_writes=()
        ),
    )
    world.run_tool(("python3", "x.py"), 5.0)
    assert hidden in captured["policy"].hide_paths


def test_live_world_run_tool_preserves_timeout_flag(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """LiveWorld.run_tool keeps the runner's timeout distinct from an exit code."""

    def fake_run_in_jail(policy: kinds.JailPolicy) -> kinds.CommandResult:
        # The launcher SIGKILLed the child at the deadline and reported rc=124.
        return kinds.CommandResult(
            argv=policy.argv, returncode=124, stdout="", stderr="", duration_s=0.0, timed_out=True
        )

    monkeypatch.setattr(jail, "run_in_jail", fake_run_in_jail)
    world = live_world.LiveWorld(
        cwd=tmp_path,
        journal=machine_journal.MachineJournal(tmp_path / "i"),
        tool_policy=run.machine_tool_policy_factory(
            _one_state(config_model.Config(), "full"),
            tmp_path,
            protect_paths=(),
            data_dir=None,
            shared_writes=(),
        ),
    )
    res = world.run_tool(("sleep", "99"), 1.0)
    assert res.timed_out is True
    assert res.exit_code == 124

    # A normal nonzero exit stays not-timed-out.
    def plain_nonzero(policy: kinds.JailPolicy) -> kinds.CommandResult:
        return kinds.CommandResult(
            argv=policy.argv, returncode=2, stdout="", stderr="", duration_s=0.0
        )

    monkeypatch.setattr(jail, "run_in_jail", plain_nonzero)
    res2 = world.run_tool(("false",), 1.0)
    assert res2.timed_out is False
    assert res2.exit_code == 2


def test_notify_does_not_change_replay_path(tmp_path: pathlib.Path) -> None:
    # machine.notify is presentation only: replay ignores it and reproduces.
    journal, f = _load(tmp_path, NOTIFIER)
    spec = semantics.load_machine(f)
    live = machine_engine.drive(spec, journal, FakeWorld({"noop": _ok()}), live=True)
    replayed = machine_engine.drive(spec, journal, None, live=False)
    assert replayed == live


def test_wait_forever_blocks_on_signal_only(tmp_path: pathlib.Path) -> None:
    journal, f = _load(tmp_path, FOREVER)
    spec = semantics.load_machine(f)
    world = FakeWorld(
        {"record": _ok('{"got": true}')},
        wakes=[contracts.WaitWake("signal", {"cmd": "go", "n": 2})],
    )
    result = machine_engine.drive(spec, journal, world, live=True)
    assert result == contracts.MachineResult("ok", "done", "stop_ok", 2)
    # A no-timer wait passes None as the deadline (park until a signal).
    assert world.sleep_deadlines == [None]
    # The poke payload was materialized for the next tool and journaled.
    assert world.materialized == [{"cmd": "go", "n": 2}]

    wait_step = next(
        e
        for e in journal.read()
        if isinstance(e, machine_journal.StepEvent) and isinstance(e.fact, machine_journal.WaitFact)
    )
    assert isinstance(wait_step.fact, machine_journal.WaitFact)
    assert wait_step.fact.wake_epoch is None
    assert wait_step.fact.payload == {"cmd": "go", "n": 2}


def test_wait_forever_payload_reproduces_on_replay(tmp_path: pathlib.Path) -> None:
    # The journaled poke payload is a fact: replay rebuilds the identical path.
    journal, f = _load(tmp_path, FOREVER)
    spec = semantics.load_machine(f)
    world = FakeWorld(
        {"record": _ok('{"got": true}')}, wakes=[contracts.WaitWake("signal", {"cmd": "go"})]
    )
    live = machine_engine.drive(spec, journal, world, live=True)
    replayed = machine_engine.drive(spec, journal, None, live=False)
    assert replayed == live


def test_exit_on_wait_forever_parks_until_signal(tmp_path: pathlib.Path) -> None:
    journal, f = _load(tmp_path, FOREVER)
    spec = semantics.load_machine(f)
    # No timer: --exit-on-wait persists a signal-only pending wait (no instant).
    result = machine_engine.drive(spec, journal, FakeWorld({}), live=True, exit_on_wait=True)
    assert result.status == "waiting"
    assert "signal poke" in result.reason
    pending = journal.read_pending_wait()
    assert pending is not None
    assert pending.wake_epoch is None
    # A poke with a payload fires it on the next scheduler invocation.
    journal.poke({"cmd": "go"})
    result = machine_engine.drive(
        spec,
        journal,
        FakeWorld({"record": _ok('{"got": true}')}),
        live=True,
        exit_on_wait=True,
    )
    assert result == contracts.MachineResult("ok", "done", "stop_ok", 2)
    wait_step = next(e for e in journal.read() if isinstance(e, machine_journal.StepEvent))

    assert isinstance(wait_step.fact, machine_journal.WaitFact)
    assert wait_step.fact.payload == {"cmd": "go"}


def test_exit_on_wait_arms_and_yields_waiting(tmp_path: pathlib.Path) -> None:
    journal, f = _load(tmp_path, WAITER_DELAYED)
    spec = semantics.load_machine(f)
    world = FakeWorld({}, clock=1000.0)
    result = machine_engine.drive(spec, journal, world, live=True, exit_on_wait=True)
    assert result.status == "waiting"
    assert result.state == "poll"
    assert result.transitions == 0
    # The wake instant was persisted once; no step was appended yet.
    pending = journal.read_pending_wait()
    assert pending is not None
    assert pending.state == "poll"
    assert pending.wake_epoch == 1060.0
    assert not any(isinstance(e, machine_journal.StepEvent) for e in journal.read())
    # Both surfaces read one owner, so the banner and `machine status` agree on the wake time.
    assert pending.wake_at == "1970-01-01T00:17:40+00:00"
    assert pending.wake_at in result.reason


def test_exit_on_wait_fires_tick_when_due(tmp_path: pathlib.Path) -> None:
    journal, f = _load(tmp_path, WAITER_DELAYED)
    spec = semantics.load_machine(f)
    # First invocation arms the wait (wake at 1060).
    machine_engine.drive(spec, journal, FakeWorld({}, clock=1000.0), live=True, exit_on_wait=True)
    # A later scheduler tick re-invokes once the instant has passed.
    result = machine_engine.drive(
        spec, journal, FakeWorld({}, clock=1060.0), live=True, exit_on_wait=True
    )
    assert result == contracts.MachineResult("ok", "ticked", "done", 1)
    step = next(e for e in journal.read() if isinstance(e, machine_journal.StepEvent))
    assert step.label == "tick"
    # The persisted wait was cleared once it fired.
    assert journal.read_pending_wait() is None


def test_exit_on_wait_fires_signal_before_due(tmp_path: pathlib.Path) -> None:
    journal, f = _load(tmp_path, WAITER_DELAYED)
    spec = semantics.load_machine(f)
    machine_engine.drive(spec, journal, FakeWorld({}, clock=1000.0), live=True, exit_on_wait=True)
    # Operator poke arrives before the wake instant.
    journal.poke()
    result = machine_engine.drive(
        spec, journal, FakeWorld({}, clock=1005.0), live=True, exit_on_wait=True
    )
    assert result == contracts.MachineResult("ok", "signalled", "woken", 1)
    assert journal.read_pending_wait() is None


def test_blocking_wait_clears_persisted_wait(tmp_path: pathlib.Path) -> None:
    # A blocking run that consumes the wake clears the stale wait.json with it.
    journal, f = _load(tmp_path, WAITER_DELAYED)
    spec = semantics.load_machine(f)
    machine_engine.drive(spec, journal, FakeWorld({}, clock=1000.0), live=True, exit_on_wait=True)
    assert journal.read_pending_wait() is not None
    result = machine_engine.drive(
        spec, journal, FakeWorld({}, wakes=[contracts.WaitWake("tick")]), live=True
    )
    assert result == contracts.MachineResult("ok", "ticked", "done", 1)
    assert journal.read_pending_wait() is None


def test_exit_on_wait_wake_epoch_computed_once(tmp_path: pathlib.Path) -> None:
    journal, f = _load(tmp_path, WAITER_DELAYED)
    spec = semantics.load_machine(f)
    machine_engine.drive(spec, journal, FakeWorld({}, clock=1000.0), live=True, exit_on_wait=True)
    # A second not-ready invocation must NOT re-arm (would be 1030+60 = 1090).
    result = machine_engine.drive(
        spec, journal, FakeWorld({}, clock=1030.0), live=True, exit_on_wait=True
    )
    assert result.status == "waiting"
    pending = journal.read_pending_wait()
    assert pending is not None
    assert pending.wake_epoch == 1060.0


def test_journal_begins_once(tmp_path: pathlib.Path) -> None:
    journal, f = _load(tmp_path, COUNTER)
    spec = semantics.load_machine(f)
    world = FakeWorld({"scan": _ok('{"items": []}')})
    machine_engine.drive(spec, journal, world, live=True)
    events = journal.read()
    assert sum(isinstance(e, machine_journal.MachineBegin) for e in events) == 1
    assert sum(isinstance(e, machine_journal.MachineEnd) for e in events) == 1


# Agent state.


def _agent(reason: str, payload: dict[str, Any] | None) -> contracts.AgentExecResult:
    return contracts.AgentExecResult(reason=reason, payload=payload)


def test_agent_ok_writes_payload_and_routes(tmp_path: pathlib.Path) -> None:
    journal, f = _load(tmp_path, REVIEWER)
    spec = semantics.load_machine(f)
    payload = {"approved": True, "note": "lgtm"}
    world = FakeWorld({}, agent_results=[_agent("finish_session", payload)])
    result = machine_engine.drive(spec, journal, world, live=True)
    assert result == contracts.MachineResult("ok", "approved", "stop_ok", 2)
    snap = journal.latest_snapshot()
    assert snap is not None
    assert snap.blackboard["verdict"] == payload
    # The rendered prompt was passed through to the runner.
    assert world.agent_calls[0].prompt == "Review the change."


def test_an_agent_request_carries_the_machine_remainder(tmp_path: pathlib.Path) -> None:
    """A state reads its cap and model from config."""
    body = REVIEWER.replace(
        'prompt = "Review the change."',
        'prompt = "Review the change."\nconfig.budget.max_usd = 2.5',
    ) + ('\n[states.review.config.models.worker]\neffort = "high"\ntemperature = 0.3\n')
    journal, f = _load(tmp_path, body)
    spec = semantics.load_machine(f)
    world = FakeWorld({}, agent_results=[_agent("finish_session", {"approved": True})])
    machine_engine.drive(spec, journal, world, live=True)
    req = world.agent_calls[0]
    assert req.remaining_usd == 1.0
    assert req.effort is None
    assert not {"model", "provider", "temperature", "max_tokens_fallback"} & set(
        contracts.AgentRequest.model_fields
    )


def test_agent_ok_but_rejected_routes_fail(tmp_path: pathlib.Path) -> None:
    journal, f = _load(tmp_path, REVIEWER)
    spec = semantics.load_machine(f)
    payload = {"approved": False, "note": "needs work"}
    world = FakeWorld({}, agent_results=[_agent("finish_session", payload)])
    result = machine_engine.drive(spec, journal, world, live=True)
    # Valid payload (label ok) written, then branch routes to stop_fail.
    assert result.status == "failed"
    assert result.state == "stop_fail"
    snap = journal.latest_snapshot()
    assert snap is not None
    assert snap.blackboard["verdict"] == payload


def test_an_agent_payload_nested_past_the_limit_routes_failed(tmp_path: pathlib.Path) -> None:
    """A payload past 198 levels was journaled on `ok`, and the journal line did not read back."""
    body = REVIEWER.replace('note = "str"', 'note = "json"')
    journal, f = _load(tmp_path, body)
    spec = semantics.load_machine(f)
    payload = {"approved": True, "note": json.loads("[" * 199 + "]" * 199)}
    world = FakeWorld({}, agent_results=[_agent("finish_session", payload)])
    result = machine_engine.drive(spec, journal, world, live=True)
    assert result.state == "stop_fail"
    step = next(e for e in journal.read() if isinstance(e, machine_journal.StepEvent))
    assert isinstance(step.fact, machine_journal.AgentFact)
    assert (step.fact.outcome, step.fact.payload) == ("failed", None)


def test_agent_invalid_payload_routes_failed_and_writes_nothing(tmp_path: pathlib.Path) -> None:
    journal, f = _load(tmp_path, REVIEWER)
    spec = semantics.load_machine(f)
    # Missing the required `note` field -> schema validation fails -> "failed".
    world = FakeWorld({}, agent_results=[_agent("finish_session", {"approved": True})])
    result = machine_engine.drive(spec, journal, world, live=True)
    assert result.status == "failed"
    assert result.state == "stop_fail"
    snap = journal.latest_snapshot()
    assert snap is not None
    # `verdict` has no default and nothing wrote it.
    assert "verdict" not in snap.blackboard


def test_agent_payload_with_an_undeclared_field_routes_failed(tmp_path: pathlib.Path) -> None:
    """An agent's record output follows the tool rule: an undeclared field refuses."""
    journal, f = _load(tmp_path, REVIEWER)
    spec = semantics.load_machine(f)
    payload = {"approved": True, "note": "ok", "score": 9}
    world = FakeWorld({}, agent_results=[_agent("finish_session", payload)])
    result = machine_engine.drive(spec, journal, world, live=True)
    assert result.state == "stop_fail"
    snap = journal.latest_snapshot()
    assert snap is not None and "verdict" not in snap.blackboard


def test_agent_finish_session_without_payload_routes_failed(tmp_path: pathlib.Path) -> None:
    journal, f = _load(tmp_path, REVIEWER)
    spec = semantics.load_machine(f)
    world = FakeWorld({}, agent_results=[_agent("finish_session", None)])
    result = machine_engine.drive(spec, journal, world, live=True)
    assert result.status == "failed"
    assert result.state == "stop_fail"


def test_agent_budget_exhausted_label(tmp_path: pathlib.Path) -> None:
    journal, f = _load(tmp_path, REVIEWER)
    spec = semantics.load_machine(f)
    world = FakeWorld({}, agent_results=[_agent("budget_exhausted", None)])
    result = machine_engine.drive(spec, journal, world, live=True)
    assert result.status == "failed"
    assert result.state == "halt"
    assert result.reason == "budget"


def test_agent_timeout_label(tmp_path: pathlib.Path) -> None:
    journal, f = _load(tmp_path, REVIEWER)
    spec = semantics.load_machine(f)
    world = FakeWorld({}, agent_results=[_agent("timeout", None)])
    result = machine_engine.drive(spec, journal, world, live=True)
    assert result.status == "failed"
    assert result.state == "expired"
    assert result.reason == "timeout"


_SPENDER = """
machine = "spender"
version = 1
initial = "work"

[budget]
max_usd = 0.05
max_transitions = 100

[schemas.r]
ok = "bool"

[vars.agent]
out = { type = "r" }

[states.work]
kind = "agent"
prompt = "do"
output = "out"
timeout_s = 60
on = { ok = "work", failed = "stop_fail", budget_exhausted = "stop_fail", timeout = "stop_fail" }

[states.stop_fail]
kind = "terminal"
status = "failed"
reason = "fail"
"""


def test_machine_stops_when_cumulative_max_usd_exceeded(tmp_path: pathlib.Path) -> None:
    # Each step costs $0.10 against a $0.05 budget, so the budget guard must stop the loop.
    journal, f = _load(tmp_path, _SPENDER)
    spec = semantics.load_machine(f)
    world = FakeWorld(
        {},
        agent_results=[
            contracts.AgentExecResult(reason="finish_session", payload={"ok": True}, usd=0.10)
        ],
    )
    result = machine_engine.drive(spec, journal, world, live=True)
    assert result.status == "failed"
    assert "max_usd" in result.reason
    assert len(world.agent_calls) == 1  # one step ran, then the budget guard fired


def test_the_agent_request_keeps_the_state_cap_and_remaining_budget_separate(
    tmp_path: pathlib.Path,
) -> None:
    """The remainder shrinks between states without replacing the state's own cap."""
    body = _SPENDER.replace('prompt = "do"', 'prompt = "do"\nconfig.budget.max_usd = 0.10')
    journal, f = _load(tmp_path, body)
    spec = semantics.load_machine(f)
    world = FakeWorld(
        {},
        agent_results=[
            contracts.AgentExecResult(reason="finish_session", payload={"ok": True}, usd=0.04),
            contracts.AgentExecResult(reason="finish_session", payload={"ok": True}, usd=0.04),
        ],
    )
    result = machine_engine.drive(spec, journal, world, live=True)
    assert result.status == "failed" and "max_usd" in result.reason
    remaining = [req.remaining_usd for req in world.agent_calls]
    assert remaining == pytest.approx([0.05, 0.01])


def test_agent_spend_threaded_into_fact(tmp_path: pathlib.Path) -> None:
    journal, f = _load(tmp_path, REVIEWER)
    spec = semantics.load_machine(f)
    result = contracts.AgentExecResult(
        reason="finish_session",
        payload={"approved": True, "note": "ok"},
        usd=0.25,
        input_tokens=2000,
        output_tokens=300,
    )
    world = FakeWorld({}, agent_results=[result])
    machine_engine.drive(spec, journal, world, live=True)
    step = next(
        e
        for e in journal.read()
        if isinstance(e, machine_journal.StepEvent)
        and isinstance(e.fact, machine_journal.AgentFact)
    )
    assert isinstance(step.fact, machine_journal.AgentFact)
    assert step.fact.usd == 0.25
    assert step.fact.input_tokens == 2000
    assert step.fact.output_tokens == 300


def test_agent_record_output_is_written_whole(tmp_path: pathlib.Path) -> None:
    journal, f = _load(tmp_path, SCORER)
    spec = semantics.load_machine(f)
    world = FakeWorld({}, agent_results=[_agent("finish_session", {"points": 7})])
    result = machine_engine.drive(spec, journal, world, live=True)
    assert result == contracts.MachineResult("ok", "done", "stop_ok", 1)
    snap = journal.latest_snapshot()
    assert snap is not None
    assert snap.blackboard["score"] == {"points": 7}


def test_agent_replay_reproduces_path_without_world(tmp_path: pathlib.Path) -> None:
    journal, f = _load(tmp_path, REVIEWER)
    spec = semantics.load_machine(f)
    payload = {"approved": True, "note": "ok"}
    world = FakeWorld({}, agent_results=[_agent("finish_session", payload)])
    live = machine_engine.drive(spec, journal, world, live=True)
    replayed = machine_engine.drive(spec, journal, None, live=False)
    assert replayed == live


def test_agent_recovery_revalidates_the_journaled_payload(tmp_path: pathlib.Path) -> None:
    """The machine's record schema rejects a fabricated `ok` payload before it reaches the board."""
    journal, f = _load(tmp_path, REVIEWER)
    spec = semantics.load_machine(f)
    journal.ensure_dirs()
    journal.begin(machine="reviewer", version=1)
    journal.append(
        machine_journal.StepEvent(
            ts="t",
            seq=0,
            state="review",
            label="ok",
            goto="route",
            fact=machine_journal.AgentFact(
                outcome="ok",
                reason="finish_session",
                payload={"approved": True},
            ),
        )
    )

    with pytest.raises(contracts.EngineError, match="missing required field 'note'"):
        machine_engine.drive(spec, journal, None, live=False)


def test_agent_crash_recovery_does_not_rerun(tmp_path: pathlib.Path) -> None:
    journal, f = _load(tmp_path, REVIEWER)
    spec = semantics.load_machine(f)
    # A crash after the agent ran: recovery rebuilds `verdict` without calling the runner again.
    journal.ensure_dirs()
    journal.begin(machine="reviewer", version=1)
    journal.append(
        machine_journal.StepEvent(
            ts="t",
            seq=0,
            state="review",
            label="ok",
            goto="route",
            fact=machine_journal.AgentFact(
                outcome="ok",
                reason="finish_session",
                payload={"approved": True, "note": "lgtm"},
            ),
        )
    )
    world = FakeWorld({})  # no programmed agent results — proving it is not re-run
    result = machine_engine.drive(spec, journal, world, live=True)
    assert result == contracts.MachineResult("ok", "approved", "stop_ok", 2)
    assert world.agent_calls == []


def test_agent_without_runner_raises(tmp_path: pathlib.Path) -> None:
    journal, f = _load(tmp_path, REVIEWER)
    spec = semantics.load_machine(f)
    journal.ensure_dirs()
    world = live_world.LiveWorld(cwd=tmp_path, journal=journal, agent_runner=None)
    with pytest.raises(contracts.EngineError, match="no agent runner"):
        machine_engine.drive(spec, journal, world, live=True)


def test_per_state_agent_log_path_and_prune(tmp_path: pathlib.Path) -> None:
    """Each agent state gets its own logs.jsonl, pruned to the most recent keep_state_logs."""
    journal = machine_journal.MachineJournal(tmp_path / "inst")
    states_root = tmp_path / "inst" / "states"
    captured: list[pathlib.Path | None] = []

    def fake_runner(
        req: contracts.AgentRequest, events_log: pathlib.Path | None
    ) -> contracts.AgentExecResult:
        captured.append(events_log)
        if events_log is not None:  # the real subprocess creates the log; simulate it
            events_log.parent.mkdir(parents=True, exist_ok=True)
            events_log.write_text("{}\n", encoding="utf-8")
        return contracts.AgentExecResult(reason="finish_session", payload=None)

    world = live_world.LiveWorld(
        cwd=tmp_path,
        journal=journal,
        agent_runner=fake_runner,
        state_log_root=states_root,
        keep_state_logs=3,
    )
    for seq in range(5):
        world.run_agent(
            contracts.AgentRequest(prompt="x", timeout_s=1.0, state_name="s", step_seq=seq)
        )

    # Each call got its own seq-named log path.
    assert captured[0] == states_root / "0000-s" / "logs.jsonl"
    assert captured[4] == states_root / "0004-s" / "logs.jsonl"
    # Pruned to keep=3: only the three most recent state dirs survive on disk.
    assert sorted(p.name for p in states_root.iterdir()) == ["0002-s", "0003-s", "0004-s"]


def test_keep_state_logs_minus_one_disables_pruning(tmp_path: pathlib.Path) -> None:
    """`[machine].keep_state_logs = -1` keeps every per-state log dir, like `keep_snapshots`."""
    journal = machine_journal.MachineJournal(tmp_path / "inst")
    states_root = tmp_path / "inst" / "states"

    def fake_runner(
        req: contracts.AgentRequest, events_log: pathlib.Path | None
    ) -> contracts.AgentExecResult:
        if events_log is not None:
            events_log.parent.mkdir(parents=True, exist_ok=True)
            events_log.write_text("{}\n", encoding="utf-8")
        return contracts.AgentExecResult(reason="finish_session", payload=None)

    world = live_world.LiveWorld(
        cwd=tmp_path,
        journal=journal,
        agent_runner=fake_runner,
        state_log_root=states_root,
        keep_state_logs=-1,
    )
    for seq in range(5):
        world.run_agent(
            contracts.AgentRequest(prompt="x", timeout_s=1.0, state_name="s", step_seq=seq)
        )
    assert len(list(states_root.iterdir())) == 5


def _start_state(instance: pathlib.Path, name: str, *, asked: str = "") -> None:
    """Write a state folder, with the id of the one question it asked."""
    folder = instance / "states" / name
    folder.mkdir(parents=True)
    row = {"type": "question.prompt", "id": asked} if asked else {}
    (folder / "logs.jsonl").write_text(json.dumps(row) + "\n", encoding="utf-8")


def _starts(instance: pathlib.Path, step: int, *, keep: int) -> int:
    """Start state `s` at a step and return the number that its first question takes."""
    world = live_world.LiveWorld(
        cwd=instance,
        journal=machine_journal.MachineJournal(instance),
        state_log_root=instance / "states",
        keep_state_logs=keep,
    )
    log = world._state_log("s", step)
    assert log is not None
    return agent._first_question(instance, log)


@pytest.mark.parametrize("keep", [50, 2, 1])
def test_a_state_does_not_ask_under_an_id_that_a_crashed_start_used(
    tmp_path: pathlib.Path, keep: int
) -> None:
    """The folder that a crash retired was pruned first, and its state asked `question-1` again.

    A front-end names a question by the state's folder and the id, so the second question took
    the first one's answer.
    """
    for step in range(54):
        _start_state(tmp_path, f"{step:04d}-s")
    crashed = "crashed-2026-12-24T100000Z-0054-s", "crashed-2026-12-24T110000Z-0054-s"
    _start_state(tmp_path, crashed[0], asked="question-1")
    _start_state(tmp_path, crashed[1])

    assert _starts(tmp_path, 54, keep=keep) == 2
    left = sorted(p.name for p in (tmp_path / "states").iterdir())
    # Both folders of the step stay, over the limit where it is lower.
    assert left[-2:] == list(crashed) and len(left) == max(keep - 1, 2)

    # A later step prunes them, the oldest start of the step first.
    _start_state(tmp_path, "0054-s")
    _starts(tmp_path, 55, keep=3)
    assert sorted(p.name for p in (tmp_path / "states").iterdir()) == ["0054-s", crashed[1]]
    _starts(tmp_path, 56, keep=1)
    assert not list((tmp_path / "states").iterdir())


def test_per_state_log_disabled_without_root(tmp_path: pathlib.Path) -> None:
    """Without a state_log_root there is no per-state log."""
    seen: list[pathlib.Path | None] = []

    def fake_runner(
        req: contracts.AgentRequest, events_log: pathlib.Path | None
    ) -> contracts.AgentExecResult:
        seen.append(events_log)
        return contracts.AgentExecResult(reason="finish_session", payload=None)

    world = live_world.LiveWorld(
        cwd=tmp_path,
        journal=machine_journal.MachineJournal(tmp_path / "i"),
        agent_runner=fake_runner,
    )
    world.run_agent(contracts.AgentRequest(prompt="x", timeout_s=1.0, state_name="s", step_seq=0))
    assert seen == [None]


def test_best_effort_usd_limit_no_longer_validates(tmp_path: pathlib.Path) -> None:
    # The old soft field must fail the grammar loudly, never load as an ignored knob.
    from agent6.machine import schema

    body = _SPENDER.replace("max_usd = 0.05", "best_effort_usd_limit = 0.05")
    f = tmp_path / "m.asm.toml"
    f.write_text(body, encoding="utf-8")
    with pytest.raises(schema.MachineError, match="best_effort_usd_limit"):
        semantics.load_machine(f)


NOTIFY_WAIT = """
machine = "notifywait"
version = 1
initial = "park"

[budget]
max_usd = 1.0
max_transitions = 100

[states.park]
kind = "wait"
notify = { message = "machine parked, poke me", level = "info" }
on = { signal = "done" }

[states.done]
kind = "terminal"
status = "ok"
reason = "finished"
"""


def test_parked_wait_notify_fires_once_across_scheduler_ticks(tmp_path: pathlib.Path) -> None:
    # Re-driving a parked machine must not re-fire the wait's notify: it belongs to state entry.

    journal, f = _load(tmp_path, NOTIFY_WAIT)
    spec = semantics.load_machine(f)
    hook_notifies = 0
    for _ in range(3):
        world = FakeWorld({})
        result = machine_engine.drive(spec, journal, world, live=True, exit_on_wait=True)
        assert result.status == "waiting"
        hook_notifies += sum(1 for n in world.notifications if n[0] == "notify")
    assert hook_notifies == 1
    assert sum(1 for e in journal.read() if isinstance(e, machine_journal.MachineNotify)) == 1
    # The firing tick (poke consumed) adds no duplicate either.
    journal.poke(None)
    result = machine_engine.drive(spec, journal, FakeWorld({}), live=True, exit_on_wait=True)
    assert result.status == "ok"
    assert sum(1 for e in journal.read() if isinstance(e, machine_journal.MachineNotify)) == 1


def test_poke_atomic_write_leaves_no_temp_and_keeps_payload(tmp_path: pathlib.Path) -> None:
    # poke() publishes atomically; a plain write let take_signal consume a partial file.
    journal, _ = _load(tmp_path, FOREVER)
    journal.poke({"cmd": "deploy", "target": "prod"})
    assert not any(p.name.endswith(".tmp") for p in journal.root.iterdir())
    present, payload = journal.take_signal()
    assert present is True
    assert payload == {"cmd": "deploy", "target": "prod"}


def test_machine_is_parked_reflects_pending_wait(tmp_path: pathlib.Path) -> None:
    from agent6.viewmodel.machine import state as machine_state

    journal, f = _load(tmp_path, FOREVER)
    spec = semantics.load_machine(f)
    assert (
        machine_state.probe_instance(
            journal.root, machine_state.fold_machine(spec, journal.read())
        ).parked
        is False
    )
    result = machine_engine.drive(spec, journal, FakeWorld({}), live=True, exit_on_wait=True)
    assert result.status == "waiting"
    # The engine's own record (state and seq) reads as the armed wait.
    assert (
        machine_state.probe_instance(
            journal.root, machine_state.fold_machine(spec, journal.read())
        ).parked
        is True
    )


@pytest.mark.usefixtures("ripgrep_dir")
def test_live_world_run_tool_uses_the_shared_jail_tool_paths(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # A tool-state jail binds the tool folders run_command's jail does, and no link's target.

    captured: dict[str, kinds.JailPolicy] = {}

    def fake_run_in_jail(policy: kinds.JailPolicy) -> kinds.CommandResult:
        captured["policy"] = policy
        return kinds.CommandResult(
            argv=policy.argv, returncode=0, stdout="{}", stderr="", duration_s=0.0
        )

    bins = tmp_path / "bin"
    real = tmp_path / "real-tools"
    bins.mkdir()
    real.mkdir()
    (real / "sometool").touch()
    (bins / "sometool").symlink_to(real / "sometool")
    monkeypatch.setattr(jail, "run_in_jail", fake_run_in_jail)
    monkeypatch.setattr(tool_paths, "_tool_bin_dirs", lambda: (bins,))
    monkeypatch.setenv("PATH", "/host/only/path")
    # A tool folder inside the workspace gets no grant of its own.
    (tmp_path / "ws").mkdir()
    world = live_world.LiveWorld(
        cwd=tmp_path / "ws",
        journal=machine_journal.MachineJournal(tmp_path),
        tool_policy=run.machine_tool_policy_factory(
            _one_state(
                config_model.Config.model_validate(
                    {"sandbox": {"isolation": "full", "tool_paths": [str(bins)]}}
                ),
                "full",
            ),
            tmp_path / "ws",
            protect_paths=(),
            data_dir=None,
            shared_writes=(),
        ),
    )
    world.run_tool(("sometool", "arg"), timeout_s=5.0)

    policy = captured["policy"]
    env = dict(policy.env)
    assert env["PATH"] == f"/host/only/path:/usr/bin:/bin:{bins}"
    assert policy.tool_paths == (bins,)
    assert env["UV_NO_SYNC"] == "1"  # same offline-jail rule as run_command


def test_an_output_lone_surrogate_never_reaches_the_blackboard(tmp_path: pathlib.Path) -> None:
    """A lone surrogate is scrubbed on the blackboard, so the next request payload serializes."""
    import pydantic

    from agent6.machine import schema

    class _Payload(pydantic.BaseModel):  # the agent request's shape, minimally
        task: str

    _journal, f = _load(tmp_path, COUNTER)
    spec = semantics.load_machine(f)
    state = spec.states["scan"]
    assert isinstance(state, schema.ToolState)
    fact = machine_journal.ToolFact(
        exit_code=0, stdout='{"items": ["emoji tail \\ud83d"]}', timed_out=False
    )
    # The journal sanitizes on write, so only the IN-MEMORY value matters here.
    blackboard = execution.reduce(spec, state, fact, {})

    stored = blackboard["scan"]["items"][0]
    assert stored == "emoji tail \ufffd"  # kept, the lone half replaced
    _Payload(task=stored).model_dump_json()  # the sink that raised


@pytest.mark.parametrize("live", [False, True])
def test_a_failed_replay_reduction_names_the_fresh_start_remedy(
    tmp_path: pathlib.Path, live: bool
) -> None:
    """A corrupt tool output keeps its error and the archive command on replay and resume."""
    journal, f = _load(tmp_path, COUNTER)
    spec = semantics.load_machine(f)
    journal.ensure_dirs()
    journal.begin(machine="counter", version=1)
    journal.append(
        machine_journal.StepEvent(
            ts="t",
            seq=0,
            state="scan",
            label="ok",
            goto="check",
            fact=machine_journal.ToolFact(exit_code=0, stdout="not json", timed_out=False),
        )
    )
    with pytest.raises(contracts.EngineError, match="cannot replay journaled step") as exc:
        machine_engine.drive(spec, journal, FakeWorld({}), live=live)
    assert "tool stdout is not valid JSON" in str(exc.value)
    assert "To start fresh, archive the instance directory" in str(exc.value)
    assert f"mv -- {journal.root} " in str(exc.value)


def test_replay_rejects_a_diverged_state_seq_or_fact_kind(tmp_path: pathlib.Path) -> None:
    """The fold verifies each step's state, seq and fact kind against the replayed position."""
    base = [
        dict(ts="t", seq=0, state="scan", label="ok", goto="check"),
    ]
    counter = iter(range(10))

    def journal_with(**overrides: object) -> tuple[Any, Any]:
        case_dir = tmp_path / f"case{next(counter)}"
        case_dir.mkdir()
        journal, f = _load(case_dir, COUNTER)
        journal.ensure_dirs()
        journal.begin(machine="counter", version=1)
        fields: dict[str, Any] = {
            **base[0],
            "fact": machine_journal.ToolFact(exit_code=0, stdout='{"items": []}', timed_out=False),
        }
        fields.update(overrides)
        journal.append(machine_journal.StepEvent(**fields))
        return journal, semantics.load_machine(f)

    journal, spec = journal_with(state="record")  # not the replayed position
    with pytest.raises(contracts.EngineError, match="diverges"):
        machine_engine.drive(spec, journal, FakeWorld({}), live=True)

    journal, spec = journal_with(seq=41)  # noncontiguous
    with pytest.raises(contracts.EngineError, match="not contiguous"):
        machine_engine.drive(spec, journal, FakeWorld({}), live=True)

    journal, spec = journal_with(
        fact=machine_journal.BranchFact(clause_index=0)
    )  # wrong kind for a tool state
    with pytest.raises(contracts.EngineError, match="cannot produce"):
        machine_engine.drive(spec, journal, FakeWorld({}), live=True)


def test_stop_request_parks_at_the_transition_boundary(tmp_path: pathlib.Path) -> None:
    """A stop marker written mid-state parks the machine at the next boundary.

    The finished state's fact is journaled, no MachineEnd is written, the marker is consumed, and a
    later drive continues.
    """
    journal, f = _load(tmp_path, COUNTER)
    spec = semantics.load_machine(f)
    world = FakeWorld({"scan": _ok('{"items": ["a"]}'), "record": _ok()})
    real_run_tool = world.run_tool

    def stop_during_first_tool(
        argv: tuple[str, ...],
        timeout_s: float,
        *,
        state: str = "",
        pass_env: Any = (),
        step_seq: int = 0,
    ) -> contracts.ToolExecResult:
        machine_journal.write_stop_request(journal.root)
        return real_run_tool(argv, timeout_s, state=state)

    world.run_tool = stop_during_first_tool  # pyrefly: ignore[method-assign]
    result = machine_engine.drive(spec, journal, world, live=True)
    assert result.status == "stopped"
    assert not machine_journal.stop_requested(journal.root)  # consumed at the park
    events = journal.read()
    assert not isinstance(events[-1], machine_journal.MachineEnd)  # resumable, no end journaled
    done = machine_engine.drive(
        spec, journal, FakeWorld({"scan": _ok('{"items": ["a"]}'), "record": _ok()}), live=True
    )
    assert done.status == "ok"


def test_stop_interrupts_a_foreground_wait_and_keeps_it_armed(tmp_path: pathlib.Path) -> None:
    """A stop that lands mid-sleep parks without consuming the wait; a later run resumes it."""
    journal, f = _load(tmp_path, WAITER)
    spec = semantics.load_machine(f)
    world = FakeWorld({}, wakes=[contracts.WaitWake("stop")])
    result = machine_engine.drive(spec, journal, world, live=True)
    assert result.status == "stopped"
    pending = journal.read_pending_wait()
    assert pending is not None and pending.state == "poll"


def test_live_world_sleep_wakes_on_a_stop_request(tmp_path: pathlib.Path) -> None:
    """The stop marker interrupts a real sleep."""
    import time

    journal = machine_journal.MachineJournal(tmp_path / "inst")
    journal.ensure_dirs()
    world = live_world.LiveWorld(cwd=tmp_path, journal=journal, poll_interval_s=0.01)
    machine_journal.write_stop_request(journal.root)
    assert world.sleep_until(time.time() + 3600).woke_by == "stop"


# Two waits in a row: the second must not inherit the first's wake instant.
WAITER_CHAIN = """
machine = "waiter-chain"
version = 1
initial = "first"

[budget]
max_usd = 1.0
max_transitions = 100

[states.first]
kind = "wait"
delay_s = "60"
on = { tick = "second", signal = "second" }

[states.second]
kind = "wait"
delay_s = "3600"
on = { tick = "done", signal = "done" }

[states.done]
kind = "terminal"
status = "ok"
reason = "ticked"
"""


def test_a_wait_never_inherits_the_previous_waits_record(tmp_path: pathlib.Path) -> None:
    """The driver clears the wait record only after the StepEvent is durable.

    Arming keys on the state name: `second` computes its own instant instead of firing on `first`'s.
    """
    journal, f = _load(tmp_path, WAITER_CHAIN)
    spec = semantics.load_machine(f)
    appended = journal.append

    def _die_after_the_step(event: object) -> None:
        appended(event)  # pyrefly: ignore[bad-argument-type]
        if isinstance(event, machine_journal.StepEvent):
            raise KeyboardInterrupt("died between the wake's StepEvent and the clear")

    journal.append = _die_after_the_step  # pyrefly: ignore[method-assign]
    with pytest.raises(KeyboardInterrupt):
        machine_engine.drive(spec, journal, FakeWorld({}), live=True)
    journal.append = appended  # pyrefly: ignore[method-assign]
    assert journal.read_pending_wait() == machine_journal.PendingWait(
        state="first", wake_epoch=1060.0
    )

    world = FakeWorld({})
    assert machine_engine.drive(spec, journal, world, live=True).status == "ok"
    assert world.sleep_deadlines == [4600.0]


LOOP_WAIT = """
machine = "loop-wait"
version = 1
initial = "poll"

[budget]
max_usd = 1.0
max_transitions = 100

[vars.code]
hop = { type = "json", default = 0 }

[states.poll]
kind = "wait"
delay_s = "60"
on = { tick = "route", signal = "route" }

[states.route]
kind = "branch"
when = [
  { if = "hop == 0", goto = "bump" },
  { else = true, goto = "done" },
]

[states.bump]
kind = "tool"
command = ["bump"]
output = "hop"
timeout_s = 5
on = { ok = "poll", nonzero = "done", timeout = "done" }

[states.done]
kind = "terminal"
status = "ok"
reason = "looped"
"""


def test_a_revisited_wait_state_arms_its_own_fresh_instant(tmp_path: pathlib.Path) -> None:
    """A state reached twice arms its own instant on the second visit, never a stale record."""
    journal, f = _load(tmp_path, LOOP_WAIT)
    spec = semantics.load_machine(f)
    appended = journal.append

    def _die_after_the_step(event: object) -> None:
        appended(event)  # pyrefly: ignore[bad-argument-type]
        if isinstance(event, machine_journal.StepEvent) and event.seq == 0:
            raise KeyboardInterrupt("died between the wake's StepEvent and the clear")

    journal.append = _die_after_the_step  # pyrefly: ignore[method-assign]
    first = FakeWorld({"bump": _ok("1")})
    first.clock = 1000.0
    with pytest.raises(KeyboardInterrupt):
        machine_engine.drive(spec, journal, first, live=True)
    journal.append = appended  # pyrefly: ignore[method-assign]
    assert journal.read_pending_wait() == machine_journal.PendingWait(
        state="poll", wake_epoch=1060.0
    )

    second = FakeWorld({"bump": _ok("1")})
    second.clock = 5000.0
    assert machine_engine.drive(spec, journal, second, live=True).status == "ok"
    # The second `poll` arms 5060.0 off the new clock, never the first visit's 1060.0.
    assert second.sleep_deadlines == [5060.0]


def test_a_corrupt_wait_record_refuses_before_the_notify_re_fires(tmp_path: pathlib.Path) -> None:
    """A corrupt wait record refuses the parked entry instead of paging on every tick."""
    journal, f = _load(tmp_path, NOTIFY_WAIT)
    spec = semantics.load_machine(f)
    assert (
        machine_engine.drive(spec, journal, FakeWorld({}), live=True, exit_on_wait=True).status
        == "waiting"
    )
    journal.wait_path.write_text("{not json", encoding="utf-8")
    for _ in range(2):
        world = FakeWorld({})
        with pytest.raises(machine_journal.JournalError):
            machine_engine.drive(spec, journal, world, live=True, exit_on_wait=True)
        assert world.notifications == []
    assert sum(1 for e in journal.read() if isinstance(e, machine_journal.MachineNotify)) == 1

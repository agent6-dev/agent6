# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""A variable without a default, and the check that no path reads it before a state writes it."""

from __future__ import annotations

import pathlib

import pytest

from agent6.machine import contracts, definite_writes, execution, schema, semantics
from agent6.machine import engine as machine_engine
from agent6.machine import journal as machine_journal
from tests.unit import test_machine_engine

_HEAD = """
machine = "m"
version = 1
initial = "{initial}"

[budget]
max_transitions = 50

[vars.operator]
go = {{ type = "bool", value = true }}

[vars.code]
count = {{ type = "int" }}

[vars.agent]
verdict = {{ type = "review" }}

[schemas.review]
label = {{ type = "str", enum = ["low", "high"] }}
note  = {{ type = "str", optional = true }}
"""

_JUDGE = """
[states.judge]
kind = "agent"
prompt = "judge"
output = "verdict"
timeout_s = 30
on = {{ ok = "{ok}", failed = "{failed}", budget_exhausted = "{failed}", timeout = "{failed}" }}
"""

_DONE = """
[states.done]
kind = "terminal"
status = "ok"
reason = "{reason}"
"""


def _load(tmp_path: pathlib.Path, initial: str, states: str) -> schema.MachineSpec:
    path = tmp_path / "m.asm.toml"
    path.write_text(_HEAD.format(initial=initial) + states, encoding="utf-8")
    return semantics.load_machine(path)


def _problems(tmp_path: pathlib.Path, initial: str, states: str) -> list[str]:
    with pytest.raises(schema.MachineError) as excinfo:
        _load(tmp_path, initial, states)
    return excinfo.value.problems


def test_a_variable_without_a_default_starts_absent(tmp_path: pathlib.Path) -> None:
    """A variable with no default is left out of the blackboard until a state writes it."""
    states = _JUDGE.format(ok="done", failed="done") + _DONE.format(reason="done")
    spec = _load(tmp_path, "judge", states)
    assert spec.vars.agent["verdict"].default is None
    assert execution.initial_blackboard(spec) == {"go": True}


def test_a_read_after_a_write_on_every_path_loads(tmp_path: pathlib.Path) -> None:
    """The judge's `ok` edge writes the verdict the terminal reads; no other edge reaches it."""
    states = (
        _JUDGE.format(ok="done", failed="stop")
        + _DONE.format(reason="{{ verdict.label }}")
        + '[states.stop]\nkind = "terminal"\nstatus = "failed"\nreason = "no verdict"\n'
    )
    spec = _load(tmp_path, "judge", states)
    assert definite_writes.written_on_arrival(spec)["done"] == {"verdict"}


def test_a_failure_edge_does_not_write_the_output(tmp_path: pathlib.Path) -> None:
    """An agent writes its output on `ok` only, so its `failed` edge reaches the read unwritten."""
    states = _JUDGE.format(ok="done", failed="done") + _DONE.format(reason="{{ verdict.label }}")
    assert _problems(tmp_path, "judge", states) == [
        "state 'done' reads 'verdict' before any state writes it, on the path"
        " judge (failed) -> done; write it on every path to 'done', or give it a default"
    ]


def test_a_branch_arm_that_skips_the_write_is_refused(tmp_path: pathlib.Path) -> None:
    """One arm of a branch writes the variable and the other does not; the join reads it."""
    states = (
        '[states.pick]\nkind = "branch"\n'
        'when = [ { if = "go", goto = "judge" }, { else = true, goto = "done" } ]\n'
        + _JUDGE.format(ok="done", failed="done")
        + _DONE.format(reason="{{ verdict.label }}")
    )
    problems = _problems(tmp_path, "pick", states)
    assert problems == [
        "state 'done' reads 'verdict' before any state writes it, on the path"
        " pick (else) -> done; write it on every path to 'done', or give it a default"
    ]


def test_a_loop_head_read_before_the_body_writes_is_refused(tmp_path: pathlib.Path) -> None:
    """The loop's branch runs once before the judge inside the loop has written the verdict."""
    states = (
        '[states.tick]\nkind = "wait"\ndelay_s = 5\non = { tick = "route", signal = "route" }\n'
        '[states.route]\nkind = "branch"\n'
        'when = [ { if = "verdict.label == \'high\'", goto = "done" },'
        ' { else = true, goto = "judge" } ]\n'
        + _JUDGE.format(ok="tick", failed="tick")
        + _DONE.format(reason="done")
    )
    assert _problems(tmp_path, "tick", states) == [
        "state 'route' reads 'verdict' before any state writes it, on the path"
        " tick (tick) -> route; write it on every path to 'route', or give it a default"
    ]


def test_a_loop_whose_body_writes_before_the_head_reads_loads(tmp_path: pathlib.Path) -> None:
    """The judge writes the verdict on every path into the loop's branch, the back edge too."""
    states = (
        _JUDGE.format(ok="route", failed="stop") + '[states.route]\nkind = "branch"\n'
        'when = [ { if = "verdict.label == \'high\'", goto = "done" },'
        ' { else = true, goto = "judge" } ]\n'
        + _DONE.format(reason="{{ verdict.label }}")
        + '[states.stop]\nkind = "terminal"\nstatus = "failed"\nreason = "no verdict"\n'
    )
    spec = _load(tmp_path, "judge", states)
    arrival = definite_writes.written_on_arrival(spec)
    assert arrival["judge"] == frozenset()
    assert arrival["route"] == arrival["done"] == {"verdict"}


def test_the_initial_state_cannot_read_a_variable_without_a_default(
    tmp_path: pathlib.Path,
) -> None:
    """Nothing runs before the initial state, so only a default gives it a value to read."""
    states = (
        '[states.bump]\nkind = "tool"\ncommand = ["bump", "{{ count }}"]\noutput = "count"\n'
        'timeout_s = 5\non = { ok = "bump", nonzero = "done", timeout = "done" }\n'
        + _DONE.format(reason="done")
    )
    assert _problems(tmp_path, "bump", states) == [
        "state 'bump' reads 'count' before any state writes it, as the initial state;"
        " give it a default"
    ]


def test_has_is_not_a_read(tmp_path: pathlib.Path) -> None:
    """`has()` is False for an absent variable, so a guard alone never halts the machine."""
    states = (
        '[states.route]\nkind = "branch"\n'
        'when = [ { if = "has(verdict) or has(verdict.note)", goto = "done" },'
        ' { else = true, goto = "judge" } ]\n'
        + _JUDGE.format(ok="done", failed="done")
        + _DONE.format(reason="done")
    )
    _load(tmp_path, "route", states)


def _route(predicate: str) -> str:
    """Return an initial branch on the predicate, ahead of the judge that writes the verdict."""
    return (
        f'[states.route]\nkind = "branch"\nwhen = [ {{ if = "{predicate}", goto = "done" }},'
        ' { else = true, goto = "judge" } ]\n'
        + _JUDGE.format(ok="done", failed="done")
        + _DONE.format(reason="done")
    )


@pytest.mark.parametrize(
    "predicate",
    [
        "has(verdict) and verdict.label == 'high'",
        "has(verdict.label) and verdict.label == 'high'",
        "(has(verdict) and verdict.label == 'high') and verdict.note == 'x'",
        "has(verdict) and (verdict.label == 'high' or len(verdict.label) > 3)",
        "not has(verdict) or verdict.label == 'high'",
    ],
    ids=["has-and", "has-field-and", "nested-and", "deep", "not-has-or"],
)
def test_a_has_guard_earlier_in_the_chain_is_not_a_read(
    tmp_path: pathlib.Path, predicate: str
) -> None:
    """`and` stops at a False `has()`, `or` at a True `not has()`; the later terms never ran."""
    _load(tmp_path, "route", _route(predicate))


@pytest.mark.parametrize(
    ("predicate", "variable"),
    [
        ("verdict.label == 'high' and has(verdict)", "verdict"),
        ("has(verdict) or verdict.label == 'high'", "verdict"),
        ("not has(verdict) and verdict.label == 'high'", "verdict"),
        ("has(verdict) and count == 1", "count"),
    ],
    ids=["guard-after", "has-or", "not-has-and", "other-variable"],
)
def test_a_read_no_has_guard_covers_is_refused(
    tmp_path: pathlib.Path, predicate: str, variable: str
) -> None:
    """A guard covers only its own variable, in later terms of an `and` chain."""
    assert _problems(tmp_path, "route", _route(predicate)) == [
        f"state 'route' reads {variable!r} before any state writes it, as the initial state;"
        " give it a default"
    ]


GUARDED = """
machine = "guarded"
version = 1
initial = "route"

[budget]
max_transitions = 10

[vars.agent]
verdict = { type = "review" }

[schemas.review]
label = { type = "str", enum = ["low", "high"] }

[states.route]
kind = "branch"
when = [
  { if = "has(verdict) and verdict.label == 'high'", goto = "hit" },
  { else = true, goto = "judge" },
]

[states.judge]
kind = "agent"
prompt = "judge"
output = "verdict"
timeout_s = 30
on = { ok = "route", failed = "miss", budget_exhausted = "miss", timeout = "miss" }

[states.hit]
kind = "terminal"
status = "ok"
reason = "high"

[states.miss]
kind = "terminal"
status = "failed"
reason = "no verdict"
"""


def test_a_has_guard_short_circuits_at_run_time(tmp_path: pathlib.Path) -> None:
    """The guarded branch takes `else` before the write and its clause after, without a halt."""
    path = tmp_path / "m.asm.toml"
    path.write_text(GUARDED, encoding="utf-8")
    spec = semantics.load_machine(path)
    payload = {"label": "high"}
    world = test_machine_engine.FakeWorld(
        {}, agent_results=[contracts.AgentExecResult(reason="finish_session", payload=payload)]
    )
    journal = machine_journal.MachineJournal(tmp_path / "inst")
    result = machine_engine.drive(spec, journal, world, live=True)
    assert result == contracts.MachineResult("ok", "high", "hit", 3)
    assert len(world.agent_calls) == 1


def test_every_read_site_is_checked(tmp_path: pathlib.Path) -> None:
    """A notify, a prompt, a command, a delay and a reason each read before the write."""
    states = (
        '[states.start]\nkind = "wait"\ndelay_s = 1\non = { tick = "nag", signal = "nag" }\n'
        '[states.nag]\nkind = "wait"\nnotify = "{{ verdict.label }}"\ndelay_s = "{{ count }}"\n'
        'on = { tick = "ask", signal = "ask" }\n'
        '[states.ask]\nkind = "agent"\nprompt = "{{ verdict | json }}"\noutput = "verdict"\n'
        'timeout_s = 5\non = { ok = "run", failed = "run", budget_exhausted = "run",'
        ' timeout = "run" }\n'
        '[states.run]\nkind = "tool"\ncommand = ["x", "{{ count }}"]\n'
        'timeout_s = 5\non = { ok = "done", nonzero = "done", timeout = "done" }\n'
        + _DONE.format(reason="{{ count }}")
    )
    problems = _problems(tmp_path, "start", states)
    readers = [p.split(" before ")[0] for p in problems]
    assert readers == [
        "state 'nag' reads 'verdict'",
        "state 'nag' reads 'count'",
        "state 'ask' reads 'verdict'",
        "state 'run' reads 'count'",
        "state 'done' reads 'count'",
    ]

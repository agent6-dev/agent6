# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""`machine test` dry-run: per-state synthesis + per-branch routing."""

from __future__ import annotations

import dataclasses
import pathlib
import re

import pytest

from agent6.machine import dryrun, semantics
from agent6.sandbox import detect, jail

# tool -> branch -> (agent | tool) -> terminal, with a list output, a record output and an enum.
DEMO = """
machine = "demo"
version = 1
initial = "scan"

[budget]
max_usd = 1.0
max_transitions = 100

[vars.operator]
approved = { type = "bool", value = false }

[vars.code]
items = { type = "list[str]", default = [] }

[vars.agent]
verdict = { type = "review", default = { label = "low", score = 0 } }

[schemas.scan_result]
items = "list[str]"

[schemas.review]
label = { type = "str", enum = ["low", "high"] }
score = "int"

[states.scan]
kind = "tool"
command = ["scan"]
output = "items"
timeout_s = 5
on = { ok = "check", nonzero = "stop_fail", timeout = "stop_fail" }

[states.check]
kind = "branch"
when = [
  { if = "approved", goto = "judge" },
  { else = true, goto = "stop_ok" },
]

[states.judge]
kind = "agent"
prompt = "review {{ items | json }}"
output = "verdict"
timeout_s = 30
on = { ok = "stop_ok", failed = "stop_fail", budget_exhausted = "stop_fail", timeout = "stop_fail" }

[states.stop_ok]
kind = "terminal"
status = "ok"
reason = "done"

[states.stop_fail]
kind = "terminal"
status = "failed"
reason = "failed"
"""


def _write(tmp_path: pathlib.Path, text: str = DEMO) -> pathlib.Path:
    f = tmp_path / "m.asm.toml"
    f.write_text(text, encoding="utf-8")
    return f


# --- schema synthesis -------------------------------------------------------


def test_synthesize_record_is_schema_valid(tmp_path: pathlib.Path) -> None:
    spec = semantics.load_machine(_write(tmp_path))
    payload = dryrun.synthesize_record(spec, "review")
    # enum field -> first member; scalar -> zero value.
    assert payload == {"label": "low", "score": 0}
    # And it passes the same strict check the live agent path uses.
    assert (
        semantics.validate_record_payload(
            spec.schemas, "review", payload, where="finish_session payload"
        )
        == []
    )


def test_synthesize_handles_lists(tmp_path: pathlib.Path) -> None:
    spec = semantics.load_machine(_write(tmp_path))
    assert dryrun.synthesize_record(spec, "scan_result") == {"items": []}


# --- per-state dry-run ------------------------------------------------------


def test_dry_run_states_route_and_write(tmp_path: pathlib.Path) -> None:
    spec = semantics.load_machine(_write(tmp_path))
    report = dryrun.dry_run(spec)
    by_name = {s.name: s for s in report.states}
    # branch state is reported separately, not in the per-state pass.
    assert "check" not in by_name
    assert by_name["scan"].ok and by_name["scan"].goto == "check"
    assert "writes items" in by_name["scan"].detail
    assert by_name["judge"].ok and by_name["judge"].goto == "stop_ok"
    assert "writes verdict" in by_name["judge"].detail
    assert by_name["stop_ok"].kind == "terminal" and by_name["stop_ok"].ok
    assert report.ok


def test_dry_run_renders_a_terminal_reason(tmp_path: pathlib.Path) -> None:
    """`machine test` prints a terminal's `reason` as the run would, rendered on the blackboard."""
    f = tmp_path / "m.asm.toml"
    f.write_text(
        DEMO.replace('reason = "done"', 'reason = "done, approved={{ approved }}"'),
        encoding="utf-8",
    )
    by_name = {s.name: s for s in dryrun.dry_run(semantics.load_machine(f)).states}
    assert by_name["stop_ok"].ok
    assert by_name["stop_ok"].detail == "ok: done, approved=false"


# --- per-branch routing -----------------------------------------------------


def test_branch_routes_to_else_by_default(tmp_path: pathlib.Path) -> None:
    spec = semantics.load_machine(_write(tmp_path))
    report = dryrun.dry_run(spec)  # approved defaults to false
    check = next(b for b in report.branches if b.name == "check")
    assert check.goto == "stop_ok"
    assert check.predicate == "else"
    assert check.ok


def test_branch_fixture_steers_routing(tmp_path: pathlib.Path) -> None:
    spec = semantics.load_machine(_write(tmp_path))
    report = dryrun.dry_run(spec, {"approved": True})
    check = next(b for b in report.branches if b.name == "check")
    assert check.clause_index == 0
    assert check.goto == "judge"
    assert check.predicate == "approved"


def test_machine_test_refuses_an_empty_default_a_branch_reads_first(
    tmp_path: pathlib.Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """The dry run filled a `{}` default with a zero record, so it passed where a run halts."""
    from agent6.ui.cli import entry

    text = DEMO.replace(
        'verdict = { type = "review", default = { label = "low", score = 0 } }',
        'verdict = { type = "review", default = {} }',
    ).replace(
        '{ if = "approved", goto = "judge" }',
        '{ if = "verdict.score > 0", goto = "judge" }',
    )
    assert entry.main(["machine", "test", str(_write(tmp_path, text))]) == 1
    err = capsys.readouterr().err
    assert "variable 'verdict': the default lacks required fields 'label', 'score'" in err


WRITES = """
machine = "writes"
version = 1
initial = "judge"

[budget]
max_transitions = 10

[vars.agent]
verdict = { type = "review" }

[schemas.review]
label = { type = "str", enum = ["low", "high"] }
score = "int"

[states.judge]
kind = "agent"
prompt = "judge"
output = "verdict"
timeout_s = 30
on = { ok = "gate", failed = "stop", budget_exhausted = "stop", timeout = "stop" }

[states.gate]
kind = "branch"
when = [ { if = "verdict.score > 0", goto = "stop" }, { else = true, goto = "done" } ]

[states.done]
kind = "terminal"
status = "ok"
reason = "{{ verdict.label }}"

[states.stop]
kind = "terminal"
status = "failed"
reason = "stopped"
"""


def test_a_state_reads_the_output_every_path_to_it_writes(tmp_path: pathlib.Path) -> None:
    """The judge's success writes the verdict the branch and the terminal after it read."""
    spec = semantics.load_machine(_write(tmp_path, WRITES))
    report = dryrun.dry_run(spec)
    gate = next(b for b in report.branches if b.name == "gate")
    assert gate.ok and gate.goto == "done", gate.detail  # the zero record's score is 0
    done = next(s for s in report.states if s.name == "done")
    assert done.detail == "ok: low"  # the enum's first member
    # A fixture wins over the written value.
    fixed = dryrun.dry_run(spec, {"verdict": {"label": "high", "score": 5}})
    assert next(b for b in fixed.branches if b.name == "gate").goto == "stop"


# --- CLI surface ------------------------------------------------------------


def test_cli_machine_test_passes(
    tmp_path: pathlib.Path, capsys: pytest.CaptureFixture[str]
) -> None:
    from agent6.ui.cli import entry

    f = _write(tmp_path)
    assert entry.main(["machine", "test", str(f)]) == 0
    out = capsys.readouterr().out
    assert "per-state dry-run" in out
    assert "per-branch routing" in out
    assert "dry-run passed" in out


def test_machine_test_verdict_names_the_offline_tests_that_ran(
    tmp_path: pathlib.Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    """A successful dry-run names the number of offline script files actually executed."""
    from agent6.ui.cli import entry
    from tests.unit import test_scriptcheck

    f = _write(tmp_path)
    scripts = tmp_path / "scripts"
    scripts.mkdir()
    for name in ("a_test.py", "b_test.py"):
        (scripts / name).write_text("assert 1 + 1 == 2\n", encoding="utf-8")
    full = dataclasses.replace(detect.probed_environment(), userns_supported=True)
    monkeypatch.setattr(detect, "probed_environment", lambda: full)
    monkeypatch.setattr(jail, "run_in_jail", test_scriptcheck._run_python_script)

    assert entry.main(["machine", "test", str(f)]) == 0
    out = capsys.readouterr().out
    assert "; 2 offline script tests passed" in out
    assert "not run" not in out


def test_check_and_test_count_states_the_same(
    tmp_path: pathlib.Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A branch belongs to the total state count in both check and test verdicts."""
    from agent6.ui.cli import entry

    f = _write(tmp_path)
    assert entry.main(["machine", "check", str(f)]) == 0
    assert "5 states" in capsys.readouterr().out
    assert entry.main(["machine", "test", str(f)]) == 0
    assert "5 states, including 1 branch" in capsys.readouterr().out


def test_cli_machine_test_verdict_names_unrun_offline_tests(
    tmp_path: pathlib.Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    """The OK verdict says how many offline script tests were not run and why."""
    from agent6.ui.cli import entry

    f = _write(tmp_path)
    scripts = tmp_path / "scripts"
    scripts.mkdir()
    (scripts / "thing_test.py").write_text("raise SystemExit(1)\n", encoding="utf-8")
    # A real environment minus user namespaces: the level under which offline tests are skipped.
    partial = dataclasses.replace(detect.probed_environment(), userns_supported=False)
    monkeypatch.setattr(detect, "probed_environment", lambda: partial)
    assert entry.main(["machine", "test", str(f)]) == 0
    out = capsys.readouterr().out
    assert "1 offline script test not run" in out
    assert "needs sandbox.isolation = 'full'" in out


def test_cli_machine_test_with_blackboard(
    tmp_path: pathlib.Path, capsys: pytest.CaptureFixture[str]
) -> None:
    from agent6.ui.cli import entry

    f = _write(tmp_path)
    bb = tmp_path / "bb.toml"
    bb.write_text("approved = true\n", encoding="utf-8")
    assert entry.main(["machine", "test", str(f), "--blackboard", str(bb)]) == 0
    out = capsys.readouterr().out
    # The branch row must show clause 0 routing to judge; "judge" alone matches the per-state row.
    assert re.search(r"check\s+\[0\]\s+judge", out), out


def test_cli_machine_test_rejects_a_fixture_off_the_blackboard_schema(
    tmp_path: pathlib.Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """The fixture is validated: every key names a declared var, every value satisfies its type."""
    from agent6.ui.cli import entry

    f = _write(tmp_path)
    bad_type = tmp_path / "bad_type.toml"
    bad_type.write_text('approved = "false"\n', encoding="utf-8")
    assert entry.main(["machine", "test", str(f), "--blackboard", str(bad_type)]) == 1
    err = capsys.readouterr().err
    assert "FAIL" in err and "approved" in err and "bool" in err

    typo = tmp_path / "typo.toml"
    typo.write_text("aproved = true\n", encoding="utf-8")
    assert entry.main(["machine", "test", str(f), "--blackboard", str(typo)]) == 1
    assert "not a declared variable" in capsys.readouterr().err


def test_cli_machine_test_runs_check_first(tmp_path: pathlib.Path) -> None:
    from agent6.ui.cli import entry

    # An invalid machine (goto target missing) must fail like `machine check`.
    bad = DEMO.replace('goto = "judge"', 'goto = "nope"')
    f = _write(tmp_path, bad)
    assert entry.main(["machine", "test", str(f)]) == 1


def test_cli_machine_test_missing_fixture(tmp_path: pathlib.Path) -> None:
    from agent6 import errors
    from agent6.ui.cli import entry

    f = _write(tmp_path)
    with pytest.raises(errors.OperatorError, match="could not read"):
        entry.main(["machine", "test", str(f), "--blackboard", str(tmp_path / "nope.toml")])


def test_cli_machine_test_bad_fixture_toml(tmp_path: pathlib.Path) -> None:
    from agent6 import errors
    from agent6.ui.cli import entry

    f = _write(tmp_path)
    bb = tmp_path / "bb.toml"
    bb.write_text("not = valid = toml", encoding="utf-8")
    with pytest.raises(errors.OperatorError, match="not valid TOML"):
        entry.main(["machine", "test", str(f), "--blackboard", str(bb)])


def test_cli_machine_test_unreadable_fixture_refuses(tmp_path: pathlib.Path) -> None:
    """An unreadable fixture is the operator-error refusal every unreadable operator file gets."""
    from agent6 import errors
    from agent6.ui.cli import entry

    f = _write(tmp_path)
    bb = tmp_path / "bb.toml"
    bb.write_text("approved = true\n", encoding="utf-8")
    bb.chmod(0o000)
    try:
        with pytest.raises(errors.OperatorError, match="could not read"):
            entry.main(["machine", "test", str(f), "--blackboard", str(bb)])
    finally:
        bb.chmod(0o600)


def test_synthesized_records_omit_optional_fields(tmp_path: pathlib.Path) -> None:
    """Dry-run models the weakest state the record gate permits: an optional field stays absent.

    A branch reading it unguarded fails `machine test` as it halts live; the has()-guarded twin
    routes.
    """
    from agent6.ui.cli import entry

    unguarded = tmp_path / "unguarded.asm.toml"
    unguarded.write_text(PRESENCE.format(pred="out.score > 0"), encoding="utf-8")
    assert entry.main(["machine", "test", str(unguarded)]) == 1

    guarded = tmp_path / "guarded.asm.toml"
    guarded.write_text(PRESENCE.format(pred="has(out.score) and out.score > 0"), encoding="utf-8")
    assert entry.main(["machine", "test", str(guarded)]) == 0


PRESENCE = """\
machine = "presence"
version = 1
initial = "scan"

[budget]
max_transitions = 10

[schemas.report]
summary = {{ type = "str" }}
score = {{ type = "int", optional = true }}

[vars.code]
out = {{ type = "report" }}

[states.scan]
kind = "tool"
command = ["scan"]
output = "out"
timeout_s = 5
on = {{ ok = "route", nonzero = "bad", timeout = "bad" }}

[states.route]
kind = "branch"
when = [
  {{ if = "{pred}", goto = "good" }},
  {{ else = true, goto = "bad" }},
]

[states.good]
kind = "terminal"
status = "ok"
reason = "scored"

[states.bad]
kind = "terminal"
status = "failed"
reason = "unscored"
"""

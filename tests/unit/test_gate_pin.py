# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""The manifest's gate pin: who writes it, and what keeps it true.

Every viewer, the baseline check and the next execution read the gate from here.
"""

from __future__ import annotations

import json
import pathlib

import pytest

from agent6 import paths
from agent6.app import reporter as app_reporter
from agent6.app import stamps
from agent6.config import model as config_model
from agent6.sessions import event_log, journal_gates
from agent6.sessions import layout as sessions_layout
from agent6.sessions import manifest as sessions_manifest
from agent6.ui.cli import entry
from tests import child_env, launch_env


def _layout(tmp_path: pathlib.Path) -> sessions_layout.SessionLayout:
    layout = sessions_layout.SessionLayout(state_dir=tmp_path, session_id="brave-elk-BBBBBB")
    layout.ensure()
    stamps.write_session_manifest(
        layout,
        session_id=layout.session_id,
        user_task="t",
        base_sha="0" * 40,
        base_branch="main",
        run_branch=None,
        cfg=config_model.Config(),
    )
    return layout


def _sink(tmp_path: pathlib.Path) -> event_log.EventSink:
    return event_log.EventSink(tmp_path / "logs.jsonl")


def _quiet() -> tuple[app_reporter.Reporter, list[str]]:
    said: list[str] = []
    return app_reporter.Reporter(out=said.append, err=said.append), said


def test_a_gate_adopted_mid_execution_re_pins(tmp_path: pathlib.Path) -> None:
    """A resumed execution that adopts a gate re-stamps the manifest, as a fresh run does."""
    layout = _layout(tmp_path)
    events = _sink(tmp_path)
    reporter, _said = _quiet()
    stamps.pin_gate(
        layout.session_dir, sessions_manifest.GateStamp(), events=events, reporter=reporter
    )
    assert sessions_manifest.read_manifest(layout.session_dir).harness.gate.command == ()

    events.emit(journal_gates.VerifyResolved(command=["pytest", "-q"], source="agents_md", turn=3))

    pinned = sessions_manifest.read_manifest(layout.session_dir).harness
    assert pinned.gate.command == ("pytest", "-q")
    assert pinned.gate.source == "adopted"


def test_an_un_adopted_gate_re_pins_gateless(tmp_path: pathlib.Path) -> None:
    """The un-adopt rides the same event with an empty command; the manifest reads gateless."""
    layout = _layout(tmp_path)
    events = _sink(tmp_path)
    reporter, _said = _quiet()
    stamps.pin_gate(
        layout.session_dir, sessions_manifest.GateStamp(), events=events, reporter=reporter
    )
    events.emit(journal_gates.VerifyResolved(command=["pytest", "-q"], source="agents_md", turn=3))
    assert sessions_manifest.read_manifest(layout.session_dir).harness.gate.command == (
        "pytest",
        "-q",
    )
    events.emit(journal_gates.VerifyResolved(command=[], source="unadopted", turn=5))
    pinned = sessions_manifest.read_manifest(layout.session_dir).harness
    assert pinned.gate.command == () and pinned.gate.source == ""


def test_a_preflight_inference_is_not_an_adoption(tmp_path: pathlib.Path) -> None:
    """The event at run start carries no `turn`, so it does not relabel a configured gate."""
    layout = _layout(tmp_path)
    events = _sink(tmp_path)
    reporter, _said = _quiet()
    stamps.pin_gate(
        layout.session_dir,
        sessions_manifest.GateStamp(command=("make", "check"), source="configured"),
        events=events,
        reporter=reporter,
    )
    events.emit(journal_gates.VerifyResolved(command=["pytest"], source="repo_signals"))
    pinned = sessions_manifest.read_manifest(layout.session_dir).harness
    assert pinned.gate.command == ("make", "check")
    assert pinned.gate.source == "configured"


def test_a_pin_that_cannot_be_written_is_reported(tmp_path: pathlib.Path) -> None:
    """The re-pin's failure is reported although EventSink swallows listener exceptions."""
    layout = _layout(tmp_path)
    events = _sink(tmp_path)
    reporter, said = _quiet()
    stamps.pin_gate(
        layout.session_dir, sessions_manifest.GateStamp(), events=events, reporter=reporter
    )
    layout.manifest_path.unlink()
    events.emit(journal_gates.VerifyResolved(command=["pytest"], source="agents_md", turn=1))
    assert any("could not record this run's verify gate" in line for line in said)


def test_a_fork_inherits_the_gate_its_source_was_judged_by(tmp_path: pathlib.Path) -> None:
    """A fork inherits the source's pinned gate, not the current config's."""
    dst = sessions_layout.SessionLayout(state_dir=tmp_path, session_id="quiet-fox-AAAAAA")
    dst.ensure()
    stamps.write_session_manifest(
        dst,
        session_id=dst.session_id,
        user_task="t",
        base_sha="0" * 40,
        base_branch="main",
        run_branch=None,
        cfg=config_model.Config(),  # no verify_command configured, as the source had none
        gate=sessions_manifest.GateStamp(command=("pytest", "-q"), source="adopted"),
    )
    pinned = sessions_manifest.read_manifest(dst.session_dir).harness
    assert pinned.gate.command == ("pytest", "-q")
    assert pinned.gate.source == "adopted"


def _run_once(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    url: str,
    source: sessions_manifest.GateSource,
) -> pathlib.Path:
    """Run a session to its end under a gate from one source; return its directory.

    A `--config` file names the configured one; a guess is stamped as the run leaves it.
    """
    repo = tmp_path / "repo"
    child_env.init_repo(repo)
    monkeypatch.chdir(repo)
    config = paths.global_config_path()
    config.parent.mkdir(parents=True, exist_ok=True)
    config.write_text(
        f'[providers.p]\nbackend = "openai"\nbase_url = "{url}"\nauth_style = "none"\n'
        '[models.default]\nmodel = "p/m"\n[review]\nwhen = "never"\n'
        '[sandbox]\nisolation = "none"\nrun_commands = "allow"\n'
        f'[git.worktree]\nbase_dir = "{tmp_path / "clones"}"\n'
    )
    gate = tmp_path / "gate.toml"
    gate.write_text('[harness.verify]\ncommand = ["true"]\n')
    flags = ["--config", str(gate)] if source == "configured" else []
    assert entry.main(["run", "--session-id", "first-AAAAAA", *flags, "Inspect it"]) == 0
    session = sessions_layout.SessionLayout(paths.state_dir(repo), "first-AAAAAA").session_dir
    if source != "configured":
        stamps.stamp_verify_gate(
            session, sessions_manifest.GateStamp(command=("true",), source=source)
        )
        snapshot = json.loads((session / "loop_state.json").read_text())
        for path in (session / "loop_state.json", *session.glob("checkpoints/*.json")):
            path.write_text(json.dumps(snapshot | {"verify_command": ["true"]}))
    return session


@pytest.mark.parametrize("way", ["resume", "fork"])
@pytest.mark.parametrize("source", ["configured", "inferred", "adopted"])
def test_a_later_start_restores_only_a_gate_that_agent6_guessed(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    source: sessions_manifest.GateSource,
    way: str,
) -> None:
    """The gate a `--config` file named for one command ran in each later one, without the file."""
    with launch_env.scripted_provider() as (url, calls):
        session = _run_once(tmp_path, monkeypatch, url, source)
        capsys.readouterr()
        if way == "fork":
            entry.main(["fork", session.name, "--session-id", "fork-AAAAAA", "--no-run"])
            session = session.with_name("fork-AAAAAA")
            held = sessions_manifest.read_manifest(session).harness.gate
            assert held.source == ("" if source == "configured" else source)
        entry.main(["resume", session.name, "--steer", "more"])
    said = capsys.readouterr().err.splitlines()
    told = json.dumps(calls[-1]["messages"])
    gate = sessions_manifest.read_manifest(session).harness.gate
    swapped = (
        "This run's verify gate changed between executions: it was `true`, it is now `none`."
        "</harness>"
    )
    if source == "configured":
        assert (gate.command, gate.source) == ((), "")
        assert "[agent6] this run's verify gate changed: was true, now none" in said
        assert swapped in told
    else:
        assert (gate.command, gate.source) == (("true",), source)
        assert "[agent6] reusing this run's verify command: true" in said
        assert "changed between executions" not in told
        assert not [line for line in said if "verify gate changed" in line]


@pytest.mark.parametrize("way", ["resume", "fork"])
@pytest.mark.parametrize("named", [["test", "-d", "."], []], ids=["command", "none"])
def test_a_gate_in_the_config_of_the_moment_outranks_a_guess(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, named: list[str], way: str
) -> None:
    """A guess comes back under `auto` alone: a command, or `[]` for no gate, replaces it."""
    with launch_env.scripted_provider() as (url, _calls):
        session = _run_once(tmp_path, monkeypatch, url, "inferred")
        config = tmp_path / "moment.toml"
        config.write_text(f"[harness.verify]\ncommand = {json.dumps(named)}\n")
        argv = [way, session.name, "--steer", "more", "--config", str(config)]
        if way == "fork":
            argv += ["--session-id", "fork-AAAAAA"]
            session = session.with_name("fork-AAAAAA")
        entry.main(argv)
    gate = sessions_manifest.read_manifest(session).harness.gate
    assert (list(gate.command), gate.source) == (named, "configured" if named else "")


def test_nothing_runs_a_second_gate_at_the_end_of_a_run(tmp_path: pathlib.Path) -> None:
    """The gate is pinned at the run's start and read by every later surface; no teardown gate."""
    from agent6.app import finalize as finalize_mod
    from agent6.app import resume, run

    for module in (finalize_mod, run, resume):
        src = pathlib.Path(module.__file__ or "").read_text(encoding="utf-8")
        assert "gate_on_base" not in src, f"{module.__name__} still runs a second gate"


@pytest.mark.parametrize("forked_from_sha", ["", "b" * 40])
@pytest.mark.parametrize("prior_timeout", [False, True])
def test_a_red_gate_without_a_baseline_names_the_base(
    tmp_path: pathlib.Path,
    capsys: pytest.CaptureFixture[str],
    forked_from_sha: str,
    prior_timeout: bool,
) -> None:
    """The end block answers whether verify passed from the run's last verify, or says so."""
    import json

    from agent6 import budget
    from agent6.app import finalize
    from agent6.harness import loop_snapshot

    rd = tmp_path / "sessions" / "runs" / "r1"
    rd.mkdir(parents=True)
    records = []
    if prior_timeout:
        records.extend(
            [
                {"type": "loop.start"},
                {"type": "verify.end", "exit_code": 124, "outcome": "timed_out", "timeout_s": 30},
                {"type": "session.stop", "verification": "failed"},
                {"type": "session.resume"},
            ]
        )
    records.extend(
        [
            {"type": "verify.start"},
            {"type": "verify.end", "exit_code": 1},
            {"type": "session.stop", "reason": "finish_session", "verification": "unverified"},
        ]
    )
    (rd / "logs.jsonl").write_text(
        "".join(json.dumps(record) + "\n" for record in records), encoding="utf-8"
    )
    (rd / "manifest.json").write_text(
        json.dumps(
            {
                "version": 0,
                "session_id": "r1",
                "mode": "run",
                "base_sha": "a" * 40,
                "forked_from_sha": forked_from_sha,
                "harness": {"gate": {"command": ["uv", "run", "pytest"], "source": "inferred"}},
            }
        ),
        encoding="utf-8",
    )
    finalize.print_session_end(
        loop_snapshot.SessionResult(
            completed=True,
            reason="finish_session",
            summary="s",
            turns=1,
            tool_calls=1,
            verification="failed",
        ),
        layout=sessions_layout.SessionLayout(state_dir=tmp_path, session_id="r1"),
        cwd=tmp_path,
        budget=budget.BudgetTracker(max_usd=-1, max_tokens_fallback=-1, max_plan_points=-1),
        console_stream=False,
        reporter=app_reporter.STDIO_REPORTER,
    )
    out = capsys.readouterr().out
    assert "no gate result was recorded for the base" in out
    assert f"({(forked_from_sha or 'a' * 40)[:12]})" in out
    assert "ran out its" not in out
    assert "git worktree add" not in out
    assert "this run's commits" not in out
    # One blank line on each side of the note: after the summary, before the cost receipt.
    assert "  s\n\nthe gate is red" in out
    assert ").\n\nToken + cost summary:" in out


def test_a_gate_that_changed_between_executions_takes_no_blame_for_the_edits(
    tmp_path: pathlib.Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A resume with another gate blamed the edits for a red off the old gate's green verdict."""
    import json

    from agent6 import budget
    from agent6.app import finalize
    from agent6.harness import loop_snapshot

    layout = _layout(tmp_path)
    records = [
        {"type": "loop.start"},
        {"type": "verify.baseline", "ok": True, "turn": 0},
        {"type": "session.stop", "reason": "finish_session", "verification": "passed"},
        {"type": "session.resume"},
        {"type": "verify.swapped", "was": ["pytest"], "now": ["make", "test"]},
        {"type": "verify.start"},
        {"type": "verify.end", "exit_code": 1},
        {"type": "session.stop", "reason": "finish_session", "verification": "failed"},
    ]
    layout.logs_path.write_text(
        "".join(json.dumps(record) + "\n" for record in records), encoding="utf-8"
    )
    stamps.pin_gate(
        layout.session_dir,
        sessions_manifest.GateStamp(command=("make", "test"), source="configured"),
        events=_sink(tmp_path),
        reporter=_quiet()[0],
    )
    finalize.print_session_end(
        loop_snapshot.SessionResult(
            completed=True,
            reason="finish_session",
            summary="s",
            turns=1,
            tool_calls=1,
            verification="failed",
        ),
        layout=layout,
        cwd=tmp_path,
        budget=budget.BudgetTracker(max_usd=-1, max_tokens_fallback=-1, max_plan_points=-1),
        console_stream=False,
        reporter=app_reporter.STDIO_REPORTER,
    )
    out = capsys.readouterr().out
    assert "the gate changed since the base" in out
    assert "green at the base" not in out and "this run's edits made it red" not in out


@pytest.mark.parametrize("baseline_ok", [True, False])
def test_a_resumed_red_gate_reads_the_first_executions_baseline(
    tmp_path: pathlib.Path, capsys: pytest.CaptureFixture[str], baseline_ok: bool
) -> None:
    """A resume's red gate does not erase the recorded verdict on the base."""
    import json

    from agent6 import budget
    from agent6.app import finalize
    from agent6.harness import loop_snapshot

    layout = _layout(tmp_path)
    records = [
        {"type": "loop.start"},
        {"type": "verify.start"},
        {"type": "verify.end", "exit_code": 0 if baseline_ok else 1},
        {"type": "verify.baseline", "ok": baseline_ok, "turn": 0},
        {"type": "session.stop", "reason": "finish_session", "verification": "passed"},
        {"type": "session.resume"},
        {"type": "verify.baseline", "ok": not baseline_ok, "turn": 0},
        {"type": "verify.start"},
        {"type": "verify.end", "exit_code": 1},
        {"type": "session.stop", "reason": "finish_session", "verification": "failed"},
    ]
    layout.logs_path.write_text(
        "".join(json.dumps(record) + "\n" for record in records), encoding="utf-8"
    )
    stamps.pin_gate(
        layout.session_dir,
        sessions_manifest.GateStamp(command=("pytest",), source="configured"),
        events=_sink(tmp_path),
        reporter=_quiet()[0],
    )
    finalize.print_session_end(
        loop_snapshot.SessionResult(
            completed=True,
            reason="finish_session",
            summary="s",
            turns=1,
            tool_calls=1,
            verification="failed",
        ),
        layout=layout,
        cwd=tmp_path,
        budget=budget.BudgetTracker(max_usd=-1, max_tokens_fallback=-1, max_plan_points=-1),
        console_stream=False,
        reporter=app_reporter.STDIO_REPORTER,
    )
    out = capsys.readouterr().out
    assert "nothing checked" not in out
    assert "git worktree add" not in out
    assert "000000000000" in out
    if baseline_ok:
        assert "green at the base" in out
        assert "this run's edits made it red" in out
    else:
        assert "red at the base" in out and "failures were not compared" in out
        assert "this run's edits made it red" not in out


def test_a_run_records_the_isolation_it_actually_ran_under(tmp_path: pathlib.Path) -> None:
    """The manifest stamps the resolved level: `auto` says nothing about the run's confinement."""
    layout = sessions_layout.SessionLayout(state_dir=tmp_path, session_id="quiet-fox-AAAAAA")
    layout.ensure()
    stamps.write_session_manifest(
        layout,
        session_id=layout.session_id,
        user_task="t",
        base_sha="0" * 40,
        base_branch="main",
        run_branch=None,
        cfg=config_model.Config(),  # sandbox.isolation defaults to "auto"
        isolation="partial",
    )
    assert sessions_manifest.read_manifest(layout.session_dir).policy.isolation == "partial"


def test_a_fresh_gateless_manifest_leaves_the_gate_pending(tmp_path: pathlib.Path) -> None:
    """A gateless config's run or plan infers its gate at the start; an ask never has one."""
    layout = _layout(tmp_path)
    assert (
        sessions_manifest.read_manifest(layout.session_dir).harness.gate.availability == "pending"
    )
    for mode, expected in (("plan", "pending"), ("ask", "ready")):
        stamps.write_session_manifest(
            layout,
            session_id=layout.session_id,
            user_task="t",
            base_sha="0" * 40,
            base_branch="main",
            run_branch=None,
            cfg=config_model.Config(),
            mode=mode,
        )
        assert (
            sessions_manifest.read_manifest(layout.session_dir).harness.gate.availability
            == expected
        )


def test_an_empty_gate_never_carries_an_origin(tmp_path: pathlib.Path) -> None:
    """`configured` beside `()` is self-contradictory on disk; the next execution reads it."""
    layout = _layout(tmp_path)
    reporter, _said = _quiet()
    stamps.pin_gate(
        layout.session_dir, sessions_manifest.GateStamp(), events=_sink(tmp_path), reporter=reporter
    )
    pinned = sessions_manifest.read_manifest(layout.session_dir).harness
    assert (pinned.gate.command, pinned.gate.source) == ((), "")

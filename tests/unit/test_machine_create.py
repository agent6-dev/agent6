# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""`agent6 machine create`: authoring prompts and the CLI flow."""

from __future__ import annotations

import json
import os
import pathlib
import shutil
import subprocess
from collections.abc import Callable, Iterable
from typing import Any

import pytest

from agent6 import budget, kinds, paths
from agent6.app import reporter, role_providers
from agent6.app.machine import agent, draft, state_configs
from agent6.app.machine import create as _create
from agent6.app.session import runtime as session_runtime
from agent6.app.session import setup as session_setup
from agent6.config import layer, layer_data
from agent6.config import model as config_model
from agent6.machine import authoring, contracts
from agent6.providers import claude_code
from agent6.sandbox import detect
from agent6.sessions import (
    budget_events,
    event_log,
    journal,
    journal_model,
    journal_tools,
    process,
)
from agent6.ui import spawn
from agent6.ui.cli import entry
from agent6.viewmodel import format, telemetry, wire
from agent6.viewmodel.session import status as session_status
from tests import child_env, launch_env, provider_endpoint
from tests.unit import test_ask_followup

VALID_MACHINE = """\
machine = "greeter"
version = 1
initial = "say"

[budget]
max_usd = 1.0
max_transitions = 10

[states.say]
kind = "tool"
command = ["echo", "hi"]
timeout_s = 5
on = { ok = "done", nonzero = "fail", timeout = "fail" }

[states.done]
kind = "terminal"
status = "ok"
reason = "greeted"

[states.fail]
kind = "terminal"
status = "failed"
reason = "echo failed"
"""

INVALID_MACHINE = """\
machine = "greeter"
version = 1
initial = "nowhere"

[budget]
max_usd = 1.0
max_transitions = 10

[states.done]
kind = "terminal"
status = "ok"
reason = "x"
"""


# --- pure pieces -----------------------------------------------------------


def test_the_authoring_prompt_asks_for_no_key_a_state_refuses() -> None:
    """The authoring prompt asks for no key the schema forbids (`summary` per state)."""
    import pydantic

    from agent6.machine import schema

    prompt = authoring.build_authoring_prompt("Poll a queue", attempt=1)
    assert "`summary`" not in prompt
    with pytest.raises(pydantic.ValidationError, match="summary"):
        schema.MachineSpec.model_validate(
            {
                "machine": {"name": "m", "start": "done"},
                "states": {"done": {"kind": "terminal", "reason": "ok", "summary": "x"}},
            }
        )


def test_build_authoring_prompt_first_attempt() -> None:
    prompt = authoring.build_authoring_prompt("Poll a queue", attempt=1)
    assert "authoring guide" in prompt
    assert "Poll a queue" in prompt
    assert "finish_session" in prompt
    assert "apply_edit" in prompt, "the draft is written into the workspace"
    assert "fix the draft in this workspace" not in prompt


def test_authoring_guide_describes_the_metered_budget() -> None:
    # One budget story: max_usd caps metered spend, unpriced models fall to max_tokens_fallback.
    prompt = authoring.build_authoring_prompt("Poll a queue", attempt=1)
    assert "max_usd" in prompt and "max_tokens_fallback" in prompt
    assert "best_effort_usd_limit" not in prompt


def test_authoring_guide_teaches_pass_env_and_its_example_declares_it() -> None:
    """The example read `PRICE_FEED_TOKEN` with no `pass_env`, so no jail passed it."""
    prompt = authoring.build_authoring_prompt("Poll a queue", attempt=1)
    assert 'pass_env = ["PRICE_FEED_TOKEN"]' in prompt
    assert "`[machine].allowed_env`" in prompt


def test_authoring_guide_names_no_cron_key() -> None:
    """A `wait` state has no `cron` key, so the guide names none."""
    assert "cron" not in authoring.build_authoring_prompt("Poll a queue", attempt=1)


def test_authoring_guide_does_not_call_the_data_dir_the_one_writable_spot() -> None:
    """The guide never calls the data dir the one writable spot under `partial`.

    Existing workspace entries outside the protect paths stay writable there.
    """
    prompt = " ".join(authoring.build_authoring_prompt("Poll a queue", attempt=1).split())
    assert "one writable spot" not in prompt


def test_authoring_guide_does_not_call_the_workspace_read_only_under_partial() -> None:
    """The guide never says `partial` makes the workspace read-only to a tool jail.

    Existing workspace entries outside the protect paths stay writable there.
    """
    prompt = " ".join(authoring.build_authoring_prompt("Poll a queue", attempt=1).split())
    assert "workspace is read-only" not in prompt


def test_authoring_guide_does_not_call_the_bundle_read_only_at_every_level() -> None:
    """The guide never says the bundle is read-only at every level.

    Under `none` no jail runs, so a tool can write the bundle.
    """
    prompt = " ".join(authoring.build_authoring_prompt("Poll a queue", attempt=1).split())
    assert "sandboxed tool calls" not in prompt
    assert "### tool: run a command" in prompt
    assert "read-only at every level" not in prompt
    assert (
        "agent6 makes the bundle read-only to tools under `full` and `partial`, not under `none`."
        in prompt
    )
    assert "an absolute path valid at every isolation level" in prompt
    assert "under `none`, a tool can inherit exported secrets" in prompt
    assert "`machine create` runs these tests offline only under `full` isolation" in prompt


def test_build_authoring_prompt_retry_carries_only_the_diagnostics() -> None:
    """A retry names the problems and sends the agent back to its own files in the workspace."""
    prompt = authoring.build_authoring_prompt(
        "Poll a queue",
        attempt=2,
        diagnostics=["initial 'nowhere' names no state"],
    )
    assert "Attempt 2: fix the draft in this workspace" in prompt
    assert "initial 'nowhere' names no state" in prompt
    assert "Read the files you wrote" in prompt


# --- CLI flow --------------------------------------------------------------


def _stub_preflight(
    monkeypatch: pytest.MonkeyPatch,
    isolation: kinds.IsolationLevel = "none",
    *,
    sandbox: dict[str, object] | None = None,
) -> None:
    def _load(_root: object, _explicit: object = None, **_kw: object) -> layer_data.EffectiveConfig:
        # A real Config: the authoring execution materializes it as its overlay.
        cfg = config_model.Config.model_validate(
            {
                "sandbox": {"isolation": "none", **(sandbox or {})},
                "budget": {"max_usd": 10.0},
                "providers": {"openrouter": {"backend": "openai", "api_key_env": "OR_KEY"}},
                "models": {"default": {"model": "openrouter/test-model"}},
            }
        )
        return layer_data.EffectiveConfig(config=cfg, sources={}, layers=())

    def _keys_ok(_cfg: object) -> str | None:
        return None

    def _no_preflight(_cfg: object, **_kw: object) -> str:
        # The isolation preflight is the run lifecycle's, tested there.
        return isolation

    monkeypatch.setattr(layer, "load_effective", _load)
    monkeypatch.setattr(session_setup, "check_provider_keys", _keys_ok)
    monkeypatch.setattr(session_runtime, "select_isolation", _no_preflight)


def _stub_runner(
    monkeypatch: pytest.MonkeyPatch,
    drafts: Iterable[tuple[dict[str, str], contracts.AgentExecResult]],
) -> None:
    """Each attempt writes its files into the drafting workspace, then returns its result."""
    seq = iter(drafts)

    def fake_build(
        overlays: object,
        root: pathlib.Path,
        transcript_dir: pathlib.Path,
        **_kw: object,
    ) -> Callable[[contracts.AgentRequest], contracts.AgentExecResult]:
        def run(
            _request: contracts.AgentRequest, _events_log: object = None
        ) -> contracts.AgentExecResult:
            files, result = next(seq)
            for rel, content in files.items():
                target = root / rel
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_text(content, encoding="utf-8")
            return result

        return run

    monkeypatch.setattr(agent, "build_machine_agent_runner", fake_build)


def _write_draft(root: pathlib.Path, files: dict[str, str]) -> None:
    """Lay a draft down in the workspace, as the authoring execution's edits do."""
    for rel, content in files.items():
        target = root / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")


def _draft(machine: str, **scripts: str) -> dict[str, str]:
    """A bundle as the agent would leave it in the workspace."""
    return {"greeter.asm.toml": machine, **{f"scripts/{n}": s for n, s in scripts.items()}}


def test_create_runs_the_authoring_agent_as_a_run_on_the_worker_model(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The authoring request names no model, so the agent runs the operator's worker model."""
    monkeypatch.chdir(tmp_path)
    _stub_preflight(monkeypatch)
    captured: list[contracts.AgentRequest] = []

    def fake_build(
        overlays: object,
        root: pathlib.Path,
        transcript_dir: pathlib.Path,
        **_kw: object,
    ) -> Callable[[contracts.AgentRequest], contracts.AgentExecResult]:
        def run(
            request: contracts.AgentRequest, _events_log: object = None
        ) -> contracts.AgentExecResult:
            captured.append(request)
            _write_draft(root, _draft(VALID_MACHINE))
            return contracts.AgentExecResult(payload=None, reason="finish_session", usd=0.0)

        return run

    monkeypatch.setattr(agent, "build_machine_agent_runner", fake_build)
    code = entry.main(["machine", "create", "Greet the user"])
    assert code == 0
    assert captured, "runner was never invoked"
    assert "model" not in captured[0].model_dump()
    # The authoring agent is a run: it writes the bundle with the edit tools.
    assert captured[0].mode == "run"


def test_create_keeps_unset_worker_effort_on_claude_code(tmp_path: pathlib.Path) -> None:
    """An invented effort of off prevented the author from starting."""
    cfg = config_model.Config.model_validate(
        {
            "providers": {"claude": {"backend": "claude_code"}},
            "models": {"default": {"model": "claude/claude-haiku-4-5"}},
        }
    )
    session = draft.Draft(
        workspace=tmp_path,
        events=event_log.EventSink(tmp_path / "logs.jsonl"),
        execution_id="author",
        reporter=reporter.STDIO_REPORTER,
        cwd=tmp_path,
        output=None,
        cfg=cfg,
        isolation="none",
        config_paths=(),
    )

    def run(
        request: contracts.AgentRequest, _log: pathlib.Path | None
    ) -> contracts.AgentExecResult:
        effective = state_configs.agent_config(cfg, effort=request.effort)
        provider = role_providers.build_role_provider(
            effective,
            "worker",
            transcript_sink=None,
            budget=session_setup.budget_tracker(effective),
        )
        assert isinstance(provider, claude_code.ClaudeCodeProvider)
        assert request.effort is None and provider.effort is None
        _write_draft(tmp_path, _draft(VALID_MACHINE))
        return contracts.AgentExecResult(payload=None, reason="finish_session", usd=0.0)

    assert draft.try_draft(session, run, "Greet the user", 1) is not None


def test_create_carries_an_effective_default_that_resets_the_global_layer(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The drafting workspace receives the effective repo value, even when it equals a default."""
    from agent6.config import layer

    monkeypatch.chdir(tmp_path)
    config_home = tmp_path / "config"
    (config_home / "agent6").mkdir(parents=True)
    (config_home / "agent6" / "config.toml").write_text(
        "[harness]\nmax_turns = 7\n", encoding="utf-8"
    )
    monkeypatch.setenv("XDG_CONFIG_HOME", str(config_home))
    _stub_preflight(monkeypatch)  # models a repo resetting 7 to the built-in default
    seen: list[int] = []

    def fake_build(
        overlays: dict[str, agent.StateOverlay],
        root: pathlib.Path,
        transcript_dir: pathlib.Path,
        **_kw: object,
    ) -> Callable[[contracts.AgentRequest], contracts.AgentExecResult]:
        overlay = overlays[""].overlay
        seen.append(layer.load_effective_with_overlay(root, overlay).config.harness.max_turns)

        def run(
            _request: contracts.AgentRequest, _events_log: object = None
        ) -> contracts.AgentExecResult:
            _write_draft(root, _draft(VALID_MACHINE))
            return contracts.AgentExecResult(payload=None, reason="finish_session", usd=0.0)

        return run

    monkeypatch.setattr(agent, "build_machine_agent_runner", fake_build)
    assert entry.main(["machine", "create", "Greet the user"]) == 0
    assert seen == [config_model.Config().harness.max_turns]


def test_create_takes_the_budget_flags_run_takes(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`--max-plan-points` and its siblings cap every drafting attempt, as they cap a run.

    `machine create` had no budget flags: the cap on a plan-metered model took a config copy.
    """
    from agent6.config import layer

    monkeypatch.chdir(tmp_path)
    _stub_preflight(monkeypatch)
    seen: list[tuple[float, float | None, float | None]] = []

    def fake_build(
        overlays: dict[str, agent.StateOverlay],
        root: pathlib.Path,
        transcript_dir: pathlib.Path,
        **_kw: object,
    ) -> Callable[[contracts.AgentRequest], contracts.AgentExecResult]:
        budget = layer.load_effective_with_overlay(root, overlays[""].overlay).config.budget

        def run(
            request: contracts.AgentRequest, _events_log: object = None
        ) -> contracts.AgentExecResult:
            seen.append((budget.max_plan_points, request.remaining_usd, request.max_plan_points))
            _write_draft(root, _draft(VALID_MACHINE))
            return contracts.AgentExecResult(payload=None, reason="finish_session", usd=0.0)

        return run

    monkeypatch.setattr(agent, "build_machine_agent_runner", fake_build)
    argv = ["machine", "create", "--max-plan-points", "30", "--max-usd", "2", "Greet the user"]
    assert entry.main(argv) == 0
    assert seen == [(30.0, 2.0, 30.0)]


def test_create_keeps_one_plan_point_ledger_across_attempts(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """`--max-plan-points` caps the points summed across attempts, each getting what is left."""
    monkeypatch.chdir(tmp_path)
    _stub_preflight(monkeypatch)
    _stub_runner(
        monkeypatch,
        [
            (
                {},
                contracts.AgentExecResult(
                    payload=None, reason="finish_session", plan_observed_points=20.0
                ),
            ),
            (
                {},
                contracts.AgentExecResult(
                    payload=None, reason="finish_session", plan_observed_points=20.0
                ),
            ),
            (
                _draft(VALID_MACHINE),
                contracts.AgentExecResult(
                    payload=None, reason="finish_session", plan_observed_points=1.0
                ),
            ),
        ],
    )
    argv = ["machine", "create", "--max-plan-points", "30", "--max-attempts", "3", "Greet the user"]
    assert entry.main(argv) == 1
    err = capsys.readouterr().err
    assert "max_plan_points (30) exhausted after 2 attempts (40 plan points)" in err
    assert "40 plan points (in=" in err


@pytest.mark.parametrize("in_git", [False, True])
def test_create_commit_guidance_applies_only_to_a_target_in_git(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    in_git: bool,
) -> None:
    """The commit hint describes run's repository check, not a rule for non-git bundles."""
    from agent6.vcs.git import worktree_ops

    monkeypatch.chdir(tmp_path)
    _stub_preflight(monkeypatch)
    target = tmp_path / "output"
    target.mkdir()
    if in_git:
        worktree_ops.init_repo(target)
    _stub_runner(
        monkeypatch,
        [(_draft(VALID_MACHINE), contracts.AgentExecResult(payload=None, reason="finish_session"))],
    )
    assert entry.main(["machine", "create", "Greet", "-o", str(target / "draft.asm.toml")]) == 0
    err = capsys.readouterr().err
    assert "only accepts committed machines" not in err
    assert ("Review and commit the bundle" in err) is in_git
    if in_git:
        assert "when run from this repository" in err


def test_create_writes_default_path(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.chdir(tmp_path)
    _stub_preflight(monkeypatch)
    _stub_runner(
        monkeypatch,
        [
            (
                _draft(VALID_MACHINE),
                contracts.AgentExecResult(payload=None, reason="finish_session", usd=0.02),
            )
        ],
    )
    code = entry.main(["machine", "create", "Greet the user"])
    assert code == 0
    out = capsys.readouterr()
    written = tmp_path / "greeter.asm.toml"
    assert written.exists()
    assert written.read_text(encoding="utf-8").startswith('machine = "greeter"')
    assert "wrote draft" in out.err
    assert "spent $0.02 (in=0 tok, out=0 tok)" in out.err


@pytest.mark.parametrize("partial", [False, True])
def test_create_spend_line_has_tokens_and_an_accurate_partial_marker(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    partial: bool,
) -> None:
    """Create sums tokens and keeps an unpriced marker from any attempt, not every draft."""
    monkeypatch.chdir(tmp_path)
    _stub_preflight(monkeypatch)
    _stub_runner(
        monkeypatch,
        [
            (
                {},
                contracts.AgentExecResult(
                    reason="finish_session",
                    usd=0.01,
                    usd_partial=partial,
                    payload=None,
                    input_tokens=100,
                    output_tokens=20,
                ),
            ),
            (
                _draft(VALID_MACHINE),
                contracts.AgentExecResult(
                    reason="finish_session",
                    payload=None,
                    usd=0.02,
                    input_tokens=150,
                    output_tokens=30,
                ),
            ),
        ],
    )
    assert entry.main(["machine", "create", "Greet the user", "--max-attempts", "2"]) == 0
    mark = "~" if partial else ""
    assert f"machine create: spent {mark}$0.03 (in=250 tok, out=50 tok)" in capsys.readouterr().err


@pytest.mark.parametrize("partial", [False, True])
def test_the_create_bench_reads_what_create_prints(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    partial: bool,
) -> None:
    """The bench recorded an exact spend as 0 and counted a failed attempt twice."""
    monkeypatch.chdir(tmp_path)
    _stub_preflight(monkeypatch)
    failed = contracts.AgentExecResult(
        payload=None, reason="finish_session", usd=0.01, usd_partial=partial
    )
    valid = contracts.AgentExecResult(payload=None, reason="finish_session", usd=0.02)
    _stub_runner(monkeypatch, [({}, failed), (_draft(VALID_MACHINE), valid)])
    assert entry.main(["machine", "create", "Greet the user"]) == 0
    printed = tmp_path / "printed"
    printed.write_text(capsys.readouterr().err, encoding="utf-8")

    script = pathlib.Path("bench/machines/_create-bench/run.sh")
    script.parent.mkdir(parents=True)
    shutil.copy(pathlib.Path(__file__).parents[2] / script, script)
    stub = tmp_path / ".venv" / "bin" / "agent6"
    stub.parent.mkdir(parents=True)
    stub.write_text('#!/bin/sh\n[ "$1 $2" != "machine create" ] || cat "$PRINTED" >&2\n')
    stub.chmod(0o755)
    monkeypatch.setenv("PRINTED", str(printed))
    subprocess.run(["bash", script], capture_output=True, check=True)
    rows = script.with_name("results.jsonl").read_text(encoding="utf-8").splitlines()
    read = {(row["attempts"], row["spent_usd"]) for row in map(json.loads, rows)}
    assert read == {(2, 0.03)}, printed.read_text(encoding="utf-8")


def test_create_writes_watchable_event_log(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Machine create writes a watchable logs.jsonl in the draft dir, so the TUI can follow it."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "state"))
    _stub_preflight(monkeypatch)
    captured_log: list[object] = []

    def fake_build(
        overlays: object,
        root: pathlib.Path,
        transcript_dir: pathlib.Path,
        **kw: object,
    ) -> Callable[[contracts.AgentRequest, object], contracts.AgentExecResult]:
        def run(
            _request: contracts.AgentRequest, events_log: object = None
        ) -> contracts.AgentExecResult:
            assert _request.operator_task == "Greet the user"
            assert _request.prompt != _request.operator_task
            captured_log.append(events_log)
            _write_draft(root, _draft(VALID_MACHINE))
            return contracts.AgentExecResult(payload=None, reason="finish_session", usd=0.0)

        return run

    monkeypatch.setattr(agent, "build_machine_agent_runner", fake_build)
    assert entry.main(["machine", "create", "Greet the user"]) == 0

    logs = list((tmp_path / "state").glob("**/sessions/machines/*/logs.jsonl"))
    assert len(logs) == 1
    # The runner was pointed at that same log (so the subprocess appends to it).
    assert captured_log and str(captured_log[0]) == str(logs[0])
    events = [json.loads(line) for line in logs[0].read_text(encoding="utf-8").splitlines()]
    assert events[0]["type"] == "session.start"
    assert events[0]["user_task"] == "Greet the user"  # the dashboard header
    end = next(e for e in events if e["type"] == "session.stop")
    assert {"reason", "last_turn", "verification"} <= end.keys()
    assert end["verification"] == "passed"


@pytest.fixture
def draft_dir(tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch) -> pathlib.Path:
    """Draft a machine in a repository; return the ended draft's session dir."""
    repo = tmp_path / "repo"
    child_env.init_repo(repo)
    monkeypatch.chdir(repo)
    start = process.emit_session_start

    def emit(events: Any, session_dir: pathlib.Path, *args: Any, **kw: Any) -> Any:
        assert (session_dir / "manifest.json").is_file(), "a reader saw the journal alone"
        return start(events, session_dir, *args, **kw)

    with monkeypatch.context() as patch:
        _stub_preflight(patch)
        patch.setattr(process, "emit_session_start", emit)
        ended = contracts.AgentExecResult(payload=None, reason="finish_session", usd=0.0)
        _stub_runner(patch, [(_draft(VALID_MACHINE), ended)])
        assert entry.main(["machine", "create", "Greet the user"]) == 0
    (draft,) = (paths.state_dir(repo) / "sessions" / "machines").iterdir()
    process.clear_worker_pid(draft)
    return draft


@pytest.mark.parametrize("recorded", [True, False], ids=["manifest", "journal"])
def test_a_draft_shows_its_mode_and_model(
    draft_dir: pathlib.Path, capsys: pytest.CaptureFixture[str], recorded: bool
) -> None:
    """A draft had no manifest, so `sessions show` read `(mode=?)` and `model: ?`."""
    if not recorded:
        (draft_dir / "manifest.json").unlink()
    model = "openrouter/test-model" if recorded else "?"
    capsys.readouterr()
    assert entry.main(["sessions", "show", draft_dir.name]) == 0
    text = capsys.readouterr().out
    assert f"session:    {draft_dir.name}  (mode=machine)\n" in text
    assert f"\nmodel:      {model}\n" in text
    assert entry.main(["sessions", "show", draft_dir.name, "--json"]) == 0
    shown = json.loads(capsys.readouterr().out)
    assert (shown["mode"], shown["model"]) == ("machine", model)


def test_a_drafts_manifest_makes_no_session_action_available(
    draft_dir: pathlib.Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """With a manifest, `--from` took a draft and its page's actions read as available."""
    config = paths.global_config_path()
    config.parent.mkdir(parents=True, exist_ok=True)
    commands = (
        ["resume", draft_dir.name],
        ["fork", draft_dir.name],
        ["sessions", "merge", draft_dir.name],
        ["run", "--from", draft_dir.name, "go on"],
        ["ask", "--from", draft_dir.name, "go on"],
    )
    with provider_endpoint.serve({"error": {"message": "no"}}, status=400) as (url, calls):
        config.write_text(
            f'[providers.o]\nbackend = "openai"\nbase_url = "{url}"\nauth_style = "none"\n'
            '[models.default]\nmodel = "o/m"\n[sandbox]\nisolation = "none"\n'
        )
        assert [entry.cli_main(command) for command in commands] == [2] * len(commands)
    assert not any(calls), "a refused command called the model"
    refusal = f"ERROR: {draft_dir.name} is a machine draft; --from takes a run, a plan or an ask\n"
    assert capsys.readouterr().err.count(refusal) == 2
    assert entry.main(["sessions", "prune", "--delete-squashed"]) == 0 and draft_dir.is_dir()
    header = wire.manifest_header(draft_dir, repo=pathlib.Path.cwd())
    assert header["unmerged"] is False and not {"commits_ref", "branch_line"} & header.keys()
    assert set(header["session_actions"].values()) == {False}
    assert [path.name for path in draft_dir.parent.iterdir()] == [draft_dir.name]


def test_create_logs_the_model_turns_of_every_attempt(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The end counts model turns: not the attempts, nor a call that is no turn of its own."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "state"))
    _stub_preflight(monkeypatch)

    def call(attempt: str, actor: str = "worker") -> journal.Event:
        return journal_model.ModelCall(
            execution_id=attempt, actor=actor, model="m", provider="p", model_call_id="c"
        )

    def tool(attempt: str, turn: int) -> journal.Event:
        return journal_tools.ToolCall(
            name="read_file", args_preview={"path": "."}, execution_id=attempt, turn=turn
        )

    attempts = iter(
        [
            # Two turns: the second call wrote a summary.
            (dict[str, str](), [call("a"), tool("a", 1), call("a"), call("a"), tool("a", 2)]),
            # Two turns: the last one called no tool.
            (
                _draft(VALID_MACHINE),
                [call("b"), tool("b", 1), call("b", "helper:summarizer"), call("b")],
            ),
        ]
    )

    def fake_build(
        overlays: object, root: pathlib.Path, transcript_dir: pathlib.Path, **_kw: object
    ) -> Callable[[contracts.AgentRequest, pathlib.Path], contracts.AgentExecResult]:
        def run(
            _request: contracts.AgentRequest, events_log: pathlib.Path
        ) -> contracts.AgentExecResult:
            files, rows = next(attempts)
            _write_draft(root, files)
            for row in rows:
                event_log.EventSink(events_log).emit(row)
            return contracts.AgentExecResult(payload=None, reason="finish_session", usd=0.0)

        return run

    monkeypatch.setattr(agent, "build_machine_agent_runner", fake_build)
    assert entry.main(["machine", "create", "Greet the user"]) == 0
    logs = next((tmp_path / "state").glob("**/sessions/machines/*/logs.jsonl"))
    end = json.loads(logs.read_text(encoding="utf-8").splitlines()[-1])
    assert (end["type"], end["last_turn"]) == ("session.stop", 4)


def test_create_counts_a_last_turn_of_two_calls_and_no_tool_call_once(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A last turn that sent its request twice and called no tool counted as two turns.

    The attempt's result states its turns. An attempt that left no result keeps the count
    from the log.
    """
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "state"))
    _stub_preflight(monkeypatch)

    def call(attempt: str) -> journal.Event:
        return journal_model.ModelCall(
            execution_id=attempt, actor="worker", model="m", provider="p", model_call_id="c"
        )

    def tool(attempt: str, turn: int) -> journal.Event:
        return journal_tools.ToolCall(
            name="read_file", args_preview={"path": "."}, execution_id=attempt, turn=turn
        )

    attempts = iter(
        [
            # No result, so no count: the log's two turns stand.
            (dict[str, str](), [call("a"), tool("a", 1), call("a"), tool("a", 2)], None),
            # Two turns, and the log's rows count three.
            (_draft(VALID_MACHINE), [call("b"), tool("b", 1), call("b"), call("b")], 2),
        ]
    )

    def fake_build(
        overlays: object, root: pathlib.Path, transcript_dir: pathlib.Path, **_kw: object
    ) -> Callable[[contracts.AgentRequest, pathlib.Path], contracts.AgentExecResult]:
        def run(
            _request: contracts.AgentRequest, events_log: pathlib.Path
        ) -> contracts.AgentExecResult:
            files, rows, turns = next(attempts)
            _write_draft(root, files)
            for row in rows:
                event_log.EventSink(events_log).emit(row)
            reason = "error" if turns is None else "finish_session"
            return contracts.AgentExecResult(payload=None, reason=reason, turns=turns)

        return run

    monkeypatch.setattr(agent, "build_machine_agent_runner", fake_build)
    assert entry.main(["machine", "create", "Greet the user"]) == 0
    logs = next((tmp_path / "state").glob("**/sessions/machines/*/logs.jsonl"))
    end = json.loads(logs.read_text(encoding="utf-8").splitlines()[-1])
    assert (end["type"], end["last_turn"]) == ("session.stop", 4)


def test_create_logs_the_cumulative_spend_across_attempts(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`create` emits the true cumulative budget.update at the end, over every attempt's reset."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "state"))
    _stub_preflight(monkeypatch)
    _stub_runner(
        monkeypatch,
        [
            # First attempt returns no draft (fails), second succeeds.
            (
                {},
                contracts.AgentExecResult(
                    payload=None,
                    reason="finish_session",
                    usd=0.01,
                    input_tokens=100,
                    output_tokens=20,
                    plan_observed_points=1.5,
                ),
            ),
            (
                _draft(VALID_MACHINE),
                contracts.AgentExecResult(
                    payload=None,
                    reason="finish_session",
                    usd=0.02,
                    input_tokens=150,
                    output_tokens=30,
                    plan_observed_points=2.5,
                ),
            ),
        ],
    )
    assert entry.main(["machine", "create", "Greet the user", "--max-attempts", "2"]) == 0
    logs = next((tmp_path / "state").glob("**/sessions/machines/*/logs.jsonl"))
    events = [json.loads(line) for line in logs.read_text(encoding="utf-8").splitlines()]
    budgets = [e for e in events if e["type"] == "budget.update"]
    assert budgets, "no cumulative budget.update emitted"
    last = budgets[-1]
    assert abs(last["usd_total"] - 0.03) < 1e-9  # 0.01 + 0.02, not the last 0.02
    assert last["input_total"] == 250 and last["output_total"] == 50
    assert last["plan_observed_points"] == 4.0  # the stderr line's points reach the journal too


@pytest.mark.parametrize("partial", [True, False])
def test_create_logs_whether_any_attempts_spend_was_unpriced(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, partial: bool
) -> None:
    """The total row left the flag out, so the telemetry read an unpriced draft as priced."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "state"))
    _stub_preflight(monkeypatch)
    _stub_runner(
        monkeypatch,
        [
            (
                {},
                contracts.AgentExecResult(
                    payload=None, reason="finish_session", usd=0.01, usd_partial=partial
                ),
            ),
            (
                _draft(VALID_MACHINE),
                contracts.AgentExecResult(payload=None, reason="finish_session", usd=0.02),
            ),
        ],
    )
    assert entry.main(["machine", "create", "Greet the user", "--max-attempts", "2"]) == 0
    logs = next((tmp_path / "state").glob("**/sessions/machines/*/logs.jsonl"))
    events = [json.loads(line) for line in logs.read_text(encoding="utf-8").splitlines()]
    assert [e for e in events if e["type"] == "budget.update"][-1]["usd_partial"] is partial


def test_create_counts_every_attempts_own_cost_in_the_cost_metric(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The total row carried no own cost, so the metric counted only the costliest attempt."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "state"))
    _stub_preflight(monkeypatch)
    attempts = iter([(dict[str, str](), 0.02), (_draft(VALID_MACHINE), 0.03)])

    def fake_build(
        overlays: object, root: pathlib.Path, transcript_dir: pathlib.Path, **_kw: object
    ) -> Callable[[contracts.AgentRequest, pathlib.Path], contracts.AgentExecResult]:
        def run(
            _request: contracts.AgentRequest, events_log: pathlib.Path
        ) -> contracts.AgentExecResult:
            files, cost = next(attempts)
            _write_draft(root, files)
            # Each attempt meters on its own tracker and journals to the draft's log.
            meter = budget.BudgetTracker(max_usd=10, max_tokens_fallback=-1, max_plan_points=-1)
            meter.record(
                route=kinds.ModelRoute("p", "m"),
                input_tokens=10,
                output_tokens=5,
                cache_read_tokens=0,
                cache_write_tokens=0,
                cost_usd=cost,
            )
            budget_events.emit_budget_update(meter, event_log.EventSink(events_log).emit)
            snap = meter.snapshot()
            return contracts.AgentExecResult(
                payload=None,
                reason="finish_session",
                usd=snap.usd_total,
                usd_own_calls=snap.usd_own_calls,
                input_tokens=snap.input_total,
                output_tokens=snap.output_total,
            )

        return run

    monkeypatch.setattr(agent, "build_machine_agent_runner", fake_build)
    assert entry.main(["machine", "create", "Greet the user", "--max-attempts", "2"]) == 0
    logs = next((tmp_path / "state").glob("**/sessions/machines/*/logs.jsonl"))
    fold = telemetry.TelemetryFold(logs.parent.name)
    for line in logs.read_text(encoding="utf-8").splitlines():
        fold.feed(json.loads(line))
    fold.close()
    assert fold.metrics().counters[("agent6_cost_usd_total", ())] == pytest.approx(0.05)


def test_create_saves_the_prompt(tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The natural-language task is saved to the draft dir as prompt.txt."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "state"))
    _stub_preflight(monkeypatch)
    _stub_runner(
        monkeypatch,
        [
            (
                _draft(VALID_MACHINE),
                contracts.AgentExecResult(payload=None, reason="finish_session", usd=0.0),
            )
        ],
    )
    code = entry.main(["machine", "create", "Greet the user warmly"])
    assert code == 0
    prompts = list((tmp_path / "state").glob("**/sessions/machines/*/prompt.txt"))
    assert len(prompts) == 1
    assert prompts[0].read_text(encoding="utf-8") == "Greet the user warmly"


def test_create_retries_then_succeeds(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.chdir(tmp_path)
    _stub_preflight(monkeypatch)
    _stub_runner(
        monkeypatch,
        [
            (
                _draft(INVALID_MACHINE),
                contracts.AgentExecResult(payload=None, reason="finish_session", usd=0.01),
            ),
            (
                _draft(VALID_MACHINE),
                contracts.AgentExecResult(payload=None, reason="finish_session", usd=0.03),
            ),
        ],
    )
    code = entry.main(["machine", "create", "Greet the user"])
    assert code == 0
    out = capsys.readouterr()
    assert (tmp_path / "greeter.asm.toml").exists()
    # both attempts' spend summed
    assert "spent $0.04 (in=0 tok, out=0 tok)" in out.err
    assert "attempt 2/3" in out.err


@pytest.mark.parametrize(
    ("extra", "diagnostic"),
    [
        ('\n[config.harness]\nnonsense_key = "x"\n', "nonsense_key"),
        ('\n[config.sandbox]\nrun_commands = "allow"\n', "wider than your config"),
    ],
)
def test_create_retries_config_problems_before_publishing(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    extra: str,
    diagnostic: str,
) -> None:
    """A draft that fails check's config gate feeds the next attempt, not the output file."""
    monkeypatch.chdir(tmp_path)
    _stub_preflight(monkeypatch)
    prompts: list[str] = []

    def build(
        overlays: object, root: pathlib.Path, transcript_dir: pathlib.Path, **_kw: object
    ) -> Callable[[contracts.AgentRequest, object], contracts.AgentExecResult]:
        def run(
            request: contracts.AgentRequest, _events_log: object = None
        ) -> contracts.AgentExecResult:
            prompts.append(request.prompt)
            assert not (tmp_path / "greeter.asm.toml").exists()
            _write_draft(root, _draft(VALID_MACHINE + (extra if len(prompts) == 1 else "")))
            return contracts.AgentExecResult(payload=None, reason="finish_session")

        return run

    monkeypatch.setattr(agent, "build_machine_agent_runner", build)
    assert entry.main(["machine", "create", "Greet", "--max-attempts", "2"]) == 0
    assert len(prompts) == 2
    assert diagnostic in prompts[1]
    assert entry.main(["machine", "check", str(tmp_path / "greeter.asm.toml")]) == 0


def test_create_reports_the_shared_jail_path_warnings(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """The create gate reports missing tool binaries just as check does."""
    monkeypatch.chdir(tmp_path)
    _stub_preflight(monkeypatch)
    _stub_runner(
        monkeypatch,
        [
            (
                _draft(VALID_MACHINE.replace('"echo"', '"missing-machine-tool-xyz"')),
                contracts.AgentExecResult(payload=None, reason="finish_session"),
            )
        ],
    )
    assert entry.main(["machine", "create", "Greet"]) == 0
    assert "`missing-machine-tool-xyz` ([states.say] command)" in capsys.readouterr().err


def test_create_refuses_to_overwrite_default_path(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.chdir(tmp_path)
    existing = tmp_path / "greeter.asm.toml"
    existing.write_text("# do not clobber\n", encoding="utf-8")
    _stub_preflight(monkeypatch)
    _stub_runner(
        monkeypatch,
        [
            (
                _draft(VALID_MACHINE),
                contracts.AgentExecResult(payload=None, reason="finish_session", usd=0.0),
            )
        ],
    )
    code = entry.main(["machine", "create", "Greet the user"])
    assert code == 2  # a refusal
    out = capsys.readouterr()
    # untouched
    assert existing.read_text(encoding="utf-8") == "# do not clobber\n"
    assert "REFUSING to overwrite 1 existing file:" in out.err
    # validated draft dumped to stdout
    assert out.out.startswith('machine = "greeter"')


def test_create_refuses_to_replace_a_broken_output_symlink(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The no-output default clobbers no filesystem entry, including a broken symlink."""
    monkeypatch.chdir(tmp_path)
    target = tmp_path / "greeter.asm.toml"
    target.symlink_to("missing.asm.toml")
    _stub_preflight(monkeypatch)
    _stub_runner(
        monkeypatch,
        [
            (
                _draft(VALID_MACHINE),
                contracts.AgentExecResult(payload=None, reason="finish_session", usd=0.0),
            )
        ],
    )

    assert entry.main(["machine", "create", "Greet the user"]) == 2
    assert target.is_symlink()
    assert target.readlink() == pathlib.Path("missing.asm.toml")


def test_create_collision_refusal_ends_the_watchable_log_as_failed(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """The collision refusal exits 1, writes nothing, and ends the log as its own failure token."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "state"))
    (tmp_path / "greeter.asm.toml").write_text("# do not clobber\n", encoding="utf-8")
    _stub_preflight(monkeypatch)
    _stub_runner(
        monkeypatch,
        [
            (
                _draft(VALID_MACHINE),
                contracts.AgentExecResult(payload=None, reason="finish_session", usd=0.0),
            )
        ],
    )
    assert entry.main(["machine", "create", "Greet the user"]) == 2  # a refusal
    capsys.readouterr()
    logs = list((tmp_path / "state").glob("**/sessions/machines/*/logs.jsonl"))
    assert len(logs) == 1
    events = [json.loads(line) for line in logs[0].read_text(encoding="utf-8").splitlines()]
    end = next(e for e in events if e["type"] == "session.stop")
    assert end["verification"] == "unverified"
    assert end["reason"] == "output_collision"


def test_create_in_files_writes_the_definition_alone_to_stdout(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The conversation of the authoring agent was in neither file; it goes to standard error."""
    draft = {
        "path": "greeter.asm.toml",
        "kind": "create",
        "old_string": "",
        "new_string": VALID_MACHINE,
    }
    replies: list[launch_env.Reply] = [
        launch_env.Reasoned("I think A.\nThen B.", ("apply_edit", draft)),
        ("finish_session", {"summary": "Drafted it."}),
    ]
    with launch_env.scripted_provider(replies) as (url, _calls):
        test_ask_followup._prepare(tmp_path, monkeypatch, url)
        mine = tmp_path / "work" / "greeter.asm.toml"
        mine.write_text("# mine\n", encoding="utf-8")
        done = subprocess.run(
            [spawn.agent6_exe(), "machine", "create", "Greet the user"],
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            timeout=120,
            start_new_session=True,
            check=False,
        )
    assert (done.returncode, mine.read_text(encoding="utf-8")) == (2, "# mine\n"), done.stderr
    assert done.stdout == VALID_MACHINE
    turn = "  · I think A.\n    Then B.\n  → apply_edit  greeter.asm.toml\n    └ create applied\n"
    assert done.stderr.count(turn) == 1, done.stderr
    assert "\x1b" not in done.stderr and "\r" not in done.stderr


def test_create_write_failure_ends_the_watchable_log_as_failed(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """A bundle write failure ends the log as a failure, keeps the draft on stdout, and exits 1."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "state"))
    _stub_preflight(monkeypatch)
    _stub_runner(
        monkeypatch,
        [
            (
                _draft(VALID_MACHINE),
                contracts.AgentExecResult(payload=None, reason="finish_session", usd=0.0),
            )
        ],
    )

    real_write = _create._write_scripts

    def denied(base_dir: pathlib.Path, scripts: dict[str, str]) -> None:
        if str(base_dir).startswith(str(tmp_path / "state")):
            real_write(base_dir, scripts)  # scratch-validation writes proceed
            return
        raise PermissionError("scripts/: Permission denied")  # the output dir only

    monkeypatch.setattr(_create, "_write_scripts", denied)
    assert entry.main(["machine", "create", "Greet the user"]) == 1
    out = capsys.readouterr()
    assert "could not write" in out.err
    assert out.out.startswith('machine = "greeter"')  # the draft is not lost
    logs = list((tmp_path / "state").glob("**/sessions/machines/*/logs.jsonl"))
    assert len(logs) == 1
    events = [json.loads(line) for line in logs[0].read_text(encoding="utf-8").splitlines()]
    end = next(e for e in events if e["type"] == "session.stop")
    assert end["verification"] == "unverified"
    assert end["reason"] == "write_failed"


def test_create_output_flag_overwrites(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.chdir(tmp_path)
    target = tmp_path / "custom.asm.toml"
    target.write_text("# old\n", encoding="utf-8")
    _stub_preflight(monkeypatch)
    _stub_runner(
        monkeypatch,
        [
            (
                _draft(VALID_MACHINE),
                contracts.AgentExecResult(payload=None, reason="finish_session", usd=0.0),
            )
        ],
    )
    code = entry.main(["machine", "create", "Greet the user", "-o", str(target)])
    assert code == 0
    assert target.read_text(encoding="utf-8").startswith('machine = "greeter"')


@pytest.mark.parametrize("existing_output", [False, True])
def test_create_output_flag_names_the_files_it_replaced(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    existing_output: bool,
) -> None:
    """Explicit output replaces sibling scripts and names only files that already existed."""
    monkeypatch.chdir(tmp_path)
    target = tmp_path / "custom.asm.toml"
    if existing_output:
        target.write_text("# old draft\n", encoding="utf-8")
    scripts = tmp_path / "scripts"
    scripts.mkdir()
    old_script = scripts / "run.py"
    old_script.write_text("# operator's script\n", encoding="utf-8")
    _stub_preflight(monkeypatch)
    _stub_runner(
        monkeypatch,
        [
            (
                _draft(SCRIPT_MACHINE, **{"run.py": SCRIPT_BODY, "new.py": "print('new')\n"}),
                contracts.AgentExecResult(payload=None, reason="finish_session", usd=0.0),
            )
        ],
    )

    assert entry.main(["machine", "create", "Run a script", "-o", str(target)]) == 0
    assert "print(json.dumps({}))" in old_script.read_text(encoding="utf-8")
    assert target.read_text(encoding="utf-8").startswith('machine = "scripted"')
    ok = next(line for line in capsys.readouterr().err.splitlines() if line.startswith("OK:"))
    assert "; replaced " in ok
    replacements = ok.split("; replaced ", 1)[1]
    assert str(old_script) in replacements
    assert (str(target) in replacements) is existing_output
    assert "new.py" not in replacements


def test_create_output_help_discloses_sibling_script_overwrites(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Output help names the scripts directory whose same-named files the flag replaces."""
    with pytest.raises(SystemExit) as exc:
        entry.main(["machine", "create", "--help"])
    assert exc.value.code == 0
    help_text = " ".join(capsys.readouterr().out.split()).replace("- ", "-")
    assert (
        "overwrites the file and same-named files in the scripts/ directory beside it" in help_text
    )


def test_create_never_valid_exits_1(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.chdir(tmp_path)
    _stub_preflight(monkeypatch)
    _stub_runner(
        monkeypatch,
        [
            (
                _draft(INVALID_MACHINE),
                contracts.AgentExecResult(payload=None, reason="finish_session", usd=0.01),
            ),
            (
                _draft(INVALID_MACHINE),
                contracts.AgentExecResult(payload=None, reason="finish_session", usd=0.01),
            ),
        ],
    )
    code = entry.main(["machine", "create", "Greet the user", "--max-attempts", "2"])
    assert code == 1
    out = capsys.readouterr()
    assert "no valid machine after 2 attempts" in out.err
    assert "Last diagnostics:" in out.err
    # the failed draft stays whole in the workspace, which the failure names
    assert "The last draft is in " in out.err
    assert not (tmp_path / "greeter.asm.toml").exists()


def test_create_surfaces_a_reason_per_failed_attempt(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    # Each failed attempt logs a one-line reason, not a bare "attempt N/M".
    monkeypatch.chdir(tmp_path)
    _stub_preflight(monkeypatch)
    _stub_runner(
        monkeypatch,
        [
            (
                {},
                contracts.AgentExecResult(payload=None, reason="max_turns", usd=0.0),
            ),  # returned no draft
            (  # a structurally invalid draft
                _draft(INVALID_MACHINE),
                contracts.AgentExecResult(payload=None, reason="finish_session", usd=0.01),
            ),
        ],
    )
    code = entry.main(["machine", "create", "Greet the user", "--max-attempts", "2"])
    assert code == 1
    err = capsys.readouterr().err
    assert "attempt 1 failed: No .asm.toml in the workspace" in err
    assert "attempt 2 failed:" in err  # a concrete reason, not silence


def test_attempt_reason_pulls_the_error_from_an_introducing_block() -> None:
    # The block's last line carries the actual error.

    block = "offline test scripts/t.py failed (exit 1):\nusage: run.py <pkg>\nAssertionError"
    assert (
        draft.attempt_reason([block]) == "offline test scripts/t.py failed (exit 1): AssertionError"
    )
    assert draft.attempt_reason(["plain reason", "extra"]) == "plain reason (+1 more)"


def test_create_no_payload_gives_diagnostic_and_retries(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.chdir(tmp_path)
    _stub_preflight(monkeypatch)
    _stub_runner(
        monkeypatch,
        [
            ({}, contracts.AgentExecResult(payload=None, reason="max_turns", usd=0.0)),
            (
                _draft(VALID_MACHINE),
                contracts.AgentExecResult(payload=None, reason="finish_session", usd=0.01),
            ),
        ],
    )
    code = entry.main(["machine", "create", "Greet the user"])
    assert code == 0
    assert (tmp_path / "greeter.asm.toml").exists()


def test_create_rejects_bad_max_attempts(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.chdir(tmp_path)
    code = entry.main(["machine", "create", "Greet the user", "--max-attempts", "0"])
    assert code == 2
    assert "--max-attempts must be >= 1" in capsys.readouterr().err


@pytest.mark.parametrize("task", ["", " \n "])
def test_create_refuses_an_empty_task_before_a_session(
    task: str,
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """An empty or blank task drafts nothing: no session and no model call."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "state"))
    _stub_preflight(monkeypatch)
    _stub_runner(
        monkeypatch,
        [
            (
                _draft(VALID_MACHINE),
                contracts.AgentExecResult(payload=None, reason="finish_session", usd=0.0),
            )
        ],
    )
    assert entry.main(["machine", "create", task]) == 2
    assert "ERROR: 'machine create' needs a task." in capsys.readouterr().err
    assert not list((tmp_path / "state").glob("**/sessions/*/*"))
    assert not (tmp_path / "greeter.asm.toml").exists()


def test_create_output_flag_creates_parent_dirs(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # -o into a directory that does not exist yet must not crash.
    monkeypatch.chdir(tmp_path)
    _stub_preflight(monkeypatch)
    _stub_runner(
        monkeypatch,
        [
            (
                _draft(VALID_MACHINE),
                contracts.AgentExecResult(payload=None, reason="finish_session", usd=0.0),
            )
        ],
    )
    target = tmp_path / "new" / "deep" / "m.asm.toml"
    code = entry.main(["machine", "create", "Greet the user", "-o", str(target)])
    assert code == 0
    assert target.read_text(encoding="utf-8").startswith('machine = "greeter"')


@pytest.mark.needs_namespaces
def test_create_publishes_the_bytes_the_lint_gate_passed(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The gate lints with `--fix` on a scratch copy and publishes ruff's repaired source."""
    from agent6.app.machine import scriptcheck

    if "ruff" not in scriptcheck.available_tools():
        pytest.skip("ruff not installed")
    monkeypatch.chdir(tmp_path)
    _stub_preflight(monkeypatch, isolation="full")
    unused_import = "import json\nprint('hi')\n"  # F401: ruff fixes it safely

    def fake_build(
        overlays: object,
        root: pathlib.Path,
        transcript_dir: pathlib.Path,
        **_kw: object,
    ) -> Callable[[contracts.AgentRequest], contracts.AgentExecResult]:
        def run(
            _request: contracts.AgentRequest, _events_log: object = None
        ) -> contracts.AgentExecResult:
            _write_draft(
                root, {"greeter.asm.toml": SCRIPT_MACHINE, "scripts/run.py": unused_import}
            )
            return contracts.AgentExecResult(payload=None, reason="finish_session", usd=0.01)

        return run

    monkeypatch.setattr(agent, "build_machine_agent_runner", fake_build)
    assert entry.main(["machine", "create", "Run a script"]) == 0
    written = (tmp_path / "scripts" / "run.py").read_text(encoding="utf-8")
    assert "import json" not in written, written
    assert scriptcheck.lint_and_typecheck(tmp_path / "scripts", "full") == []


@pytest.mark.needs_namespaces
def test_create_retry_prompt_names_the_script_problem(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # The problems go in the next attempt's prompt; the source stays in the workspace.
    from agent6.app.machine import scriptcheck

    if "ruff" not in scriptcheck.available_tools():
        pytest.skip("ruff not installed")
    monkeypatch.chdir(tmp_path)
    _stub_preflight(monkeypatch, isolation="full")
    prompts: list[str] = []
    bad = "print(undefined_name)\n"  # F821
    good = "import json\nprint(json.dumps({}))\n"
    responses = iter(
        [
            (
                {"greeter.asm.toml": SCRIPT_MACHINE, "scripts/run.py": bad},
                contracts.AgentExecResult(payload=None, reason="finish_session", usd=0.01),
            ),
            (
                {"greeter.asm.toml": SCRIPT_MACHINE, "scripts/run.py": good},
                contracts.AgentExecResult(payload=None, reason="finish_session", usd=0.01),
            ),
        ]
    )

    def fake_build(
        overlays: object,
        root: pathlib.Path,
        transcript_dir: pathlib.Path,
        **_kw: object,
    ) -> Callable[[contracts.AgentRequest], contracts.AgentExecResult]:
        def run(
            request: contracts.AgentRequest, _events_log: object = None
        ) -> contracts.AgentExecResult:
            prompts.append(request.prompt)
            files, result = next(responses)
            _write_draft(root, files)
            return result

        return run

    monkeypatch.setattr(agent, "build_machine_agent_runner", fake_build)
    code = entry.main(["machine", "create", "Run a script"])
    assert code == 0
    assert len(prompts) == 2
    assert "undefined_name" not in prompts[0]
    assert "scripts/run.py" in prompts[1], "the failing file is named"
    assert "F821" in prompts[1], "and the problem with it"
    assert "Read the files you wrote" in prompts[1]


# --- script bundle: the agent emits helper scripts alongside the .asm.toml ---

SCRIPT_MACHINE = """\
machine = "scripted"
version = 1
initial = "go"

[budget]
max_usd = 1.0
max_transitions = 10

[states.go]
kind = "tool"
command = ["python3", "scripts/run.py"]
timeout_s = 5
on = { ok = "done", nonzero = "fail", timeout = "fail" }

[states.done]
kind = "terminal"
status = "ok"
reason = "ran"

[states.fail]
kind = "terminal"
status = "failed"
reason = "failed"
"""
SCRIPT_BODY = "import json\nprint(json.dumps({}))"


def test_create_attempts_share_one_budget_ledger(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Attempts share one budget ledger: every request carries the remaining cap."""
    monkeypatch.chdir(tmp_path)
    _stub_preflight(monkeypatch)
    caps: list[float | None] = []

    def fake_build(
        overlays: object,
        root: pathlib.Path,
        transcript_dir: pathlib.Path,
        **_kw: object,
    ) -> Callable[[contracts.AgentRequest], contracts.AgentExecResult]:
        def run(
            request: contracts.AgentRequest, _events_log: object = None
        ) -> contracts.AgentExecResult:
            caps.append(request.remaining_usd)
            return contracts.AgentExecResult(payload=None, reason="finish_session", usd=6.0)

        return run

    monkeypatch.setattr(agent, "build_machine_agent_runner", fake_build)
    code = entry.main(["machine", "create", "Run a script"])
    assert code == 1  # no valid draft, and no third full-budget attempt
    assert caps == [10.0, 4.0]
    err = capsys.readouterr().err
    assert "exhausted after 2 attempts (spent " in err
    assert "no valid machine after 2 attempts" in err


def test_create_writes_script_bundle(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.chdir(tmp_path)
    _stub_preflight(monkeypatch)
    _stub_runner(
        monkeypatch,
        [
            (
                {"greeter.asm.toml": SCRIPT_MACHINE, "scripts/run.py": SCRIPT_BODY},
                contracts.AgentExecResult(payload=None, reason="finish_session", usd=0.02),
            )
        ],
    )
    code = entry.main(["machine", "create", "Run a script"])
    assert code == 0
    out = capsys.readouterr()
    assert (tmp_path / "scripted.asm.toml").exists()
    script = tmp_path / "scripts" / "run.py"
    assert script.exists()
    # The gate may rewrite the scripts (ruff --fix), so content is compared.
    written = script.read_text(encoding="utf-8")
    assert written.startswith("import json") and "print(json.dumps({}))" in written
    assert " + 1 script." in out.err


def test_create_refuses_to_overwrite_existing_script(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """The default (no -o) path clobbers nothing, the whole bundle included."""
    monkeypatch.chdir(tmp_path)
    sentinel = "# operator-authored, do not clobber\n"
    (tmp_path / "scripts").mkdir()
    (tmp_path / "scripts" / "run.py").write_text(sentinel, encoding="utf-8")
    _stub_preflight(monkeypatch)
    _stub_runner(
        monkeypatch,
        [
            (
                {"greeter.asm.toml": SCRIPT_MACHINE, "scripts/run.py": SCRIPT_BODY},
                contracts.AgentExecResult(payload=None, reason="finish_session", usd=0.02),
            )
        ],
    )
    code = entry.main(["machine", "create", "Run a script"])
    assert code == 2  # a refusal
    out = capsys.readouterr()
    assert "REFUSING to overwrite 1 existing file:" in out.err
    assert "scripts/run.py" in out.err  # the clashing path is named
    assert (tmp_path / "scripts" / "run.py").read_text(encoding="utf-8") == sentinel
    assert not (tmp_path / "scripted.asm.toml").exists()  # no half-written bundle


def test_create_rejects_missing_script_then_succeeds(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """A machine that runs a script it does not ship fails bundle validation until it exists."""
    monkeypatch.chdir(tmp_path)
    _stub_preflight(monkeypatch)
    _stub_runner(
        monkeypatch,
        [
            # attempt 1: references the script but omits it -> rejected.
            (
                {"greeter.asm.toml": SCRIPT_MACHINE},
                contracts.AgentExecResult(payload=None, reason="finish_session", usd=0.01),
            ),
            # attempt 2: now ships it -> accepted.
            (
                {"greeter.asm.toml": SCRIPT_MACHINE, "scripts/run.py": SCRIPT_BODY},
                contracts.AgentExecResult(payload=None, reason="finish_session", usd=0.02),
            ),
        ],
    )
    code = entry.main(["machine", "create", "Run a script"])
    assert code == 0
    out = capsys.readouterr()
    assert (tmp_path / "scripts" / "run.py").exists()
    assert "attempt 2/3" in out.err


@pytest.mark.needs_namespaces
def test_create_rejects_lint_bad_script(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """A machine whose script has a lint error is not written; the failure is a diagnostic."""
    from agent6.app.machine import scriptcheck

    if "ruff" not in scriptcheck.available_tools():
        pytest.skip("ruff not installed")
    monkeypatch.chdir(tmp_path)
    _stub_preflight(monkeypatch, isolation="full")
    bad = "import json\nprint(undefined_name)\n"  # F821 undefined name
    _stub_runner(
        monkeypatch,
        [
            (
                {"greeter.asm.toml": SCRIPT_MACHINE, "scripts/run.py": bad},
                contracts.AgentExecResult(payload=None, reason="finish_session", usd=0.01),
            )
        ],
    )
    code = entry.main(["machine", "create", "Run a script", "--max-attempts", "1"])
    assert code == 1
    out = capsys.readouterr()
    assert "ruff" in out.err
    assert not (tmp_path / "scripted.asm.toml").exists()


def test_create_publish_validates_the_destination_before_claiming_success(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """A published bundle that fails validation at its destination is a failed outcome.

    The scratch validation ran on a clean copy; the destination can differ.
    """
    monkeypatch.chdir(tmp_path)
    _stub_preflight(monkeypatch)
    _stub_runner(
        monkeypatch,
        [
            (
                {"greeter.asm.toml": SCRIPT_MACHINE, "scripts/run.py": SCRIPT_BODY},
                contracts.AgentExecResult(payload=None, reason="finish_session", usd=0.01),
            )
        ],
    )
    out_dir = tmp_path / "dest"
    (out_dir / "scripts").mkdir(parents=True)
    outside = tmp_path / "outside.py"
    outside.write_text("print('x')\n", encoding="utf-8")
    (out_dir / "scripts" / "evil.py").symlink_to(outside)
    code = entry.main(["machine", "create", "Run a script", "-o", str(out_dir / "m.asm.toml")])
    assert code == 1
    err = capsys.readouterr().err
    assert "FAILED" in err and "does not validate" in err
    assert "OK: wrote draft" not in err


def test_create_writes_no_script_through_a_linked_scripts_directory(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """A `scripts` symlink in the checkout carried the published script out of the bundle.

    The write followed the link, and the bundle check ran only after it.
    """
    repo = tmp_path / "repo"
    repo.mkdir()
    outside = tmp_path / "outside"
    outside.mkdir()
    (repo / "scripts").symlink_to(outside)
    monkeypatch.chdir(repo)
    _stub_preflight(monkeypatch)
    _stub_runner(
        monkeypatch,
        [
            (
                {"greeter.asm.toml": SCRIPT_MACHINE, "scripts/run.py": SCRIPT_BODY},
                contracts.AgentExecResult(payload=None, reason="finish_session", usd=0.01),
            )
        ],
    )
    assert entry.main(["machine", "create", "Run a script", "--max-attempts", "1"]) == 1
    assert list(outside.iterdir()) == [], "nothing lands behind the link"
    assert not (repo / "scripted.asm.toml").exists()
    err = capsys.readouterr().err
    assert "could not write the bundle" in err and "scripts/run.py" in err


def test_bundle_scripts_follow_no_linked_directory_below_scripts(tmp_path: pathlib.Path) -> None:
    """A symlinked directory under `scripts/` carried a script out; a linked name is replaced."""
    from agent6 import path_safety

    outside = tmp_path / "outside"
    outside.mkdir()
    victim = outside / "victim.py"
    victim.write_text("KEEP = 1\n", encoding="utf-8")
    bundle = tmp_path / "bundle"
    (bundle / "scripts").mkdir(parents=True)
    (bundle / "scripts" / "lib").symlink_to(outside)
    (bundle / "scripts" / "run.py").symlink_to(victim)

    _create._write_scripts(bundle, {"scripts/run.py": "VALUE = 1"})
    with pytest.raises(path_safety.ContainmentError):
        _create._write_scripts(bundle, {"scripts/lib/mod.py": "VALUE = 2"})

    assert not (bundle / "scripts" / "run.py").is_symlink()
    assert (bundle / "scripts" / "run.py").read_text(encoding="utf-8") == "VALUE = 1\n"
    assert victim.read_text(encoding="utf-8") == "KEEP = 1\n"
    assert sorted(p.name for p in outside.iterdir()) == ["victim.py"]
    assert sorted(p.name for p in (bundle / "scripts").iterdir()) == ["lib", "run.py"]


def test_reading_a_draft_follows_no_linked_scripts_directory(tmp_path: pathlib.Path) -> None:
    """A draft whose `scripts` is a symlink had the files behind the link read as its scripts."""
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "host.py").write_text("SECRET = 1\n", encoding="utf-8")
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    (workspace / "scripts").symlink_to(outside)

    assert draft.read_scripts(workspace) == {}


def test_create_writes_scripts_before_the_machine_file(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The .asm is the bundle's commit point: a failed script write leaves no machine file."""
    monkeypatch.chdir(tmp_path)
    _stub_preflight(monkeypatch)
    _stub_runner(
        monkeypatch,
        [
            (
                {"greeter.asm.toml": SCRIPT_MACHINE, "scripts/run.py": SCRIPT_BODY},
                contracts.AgentExecResult(payload=None, reason="finish_session", usd=0.01),
            )
        ],
    )

    real_write = _create._write_scripts

    def boom(base_dir: pathlib.Path, scripts: dict[str, str]) -> None:
        if base_dir == tmp_path:  # the publish call; scratch validation proceeds
            raise OSError("disk full")
        real_write(base_dir, scripts)

    monkeypatch.setattr(_create, "_write_scripts", boom)
    code = entry.main(["machine", "create", "Run a script"])
    assert code == 1
    assert not (tmp_path / "scripted.asm.toml").exists()


def test_create_never_ships_script_exits_1(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.chdir(tmp_path)
    _stub_preflight(monkeypatch)
    _stub_runner(
        monkeypatch,
        [
            (
                {"greeter.asm.toml": SCRIPT_MACHINE},
                contracts.AgentExecResult(payload=None, reason="finish_session", usd=0.01),
            )
        ],
    )
    code = entry.main(["machine", "create", "Run a script", "--max-attempts", "1"])
    assert code == 1
    out = capsys.readouterr()
    assert "not found in bundle" in out.err
    # no half-written bundle left behind.
    assert not (tmp_path / "scripted.asm.toml").exists()
    assert not (tmp_path / "scripts").exists()


def test_timed_out_agent_state_salvages_spend_from_its_event_log(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A SIGKILLed agent subprocess writes no result.json; its event log's spend is still booked."""
    events_log = tmp_path / "logs.jsonl"

    class _HungProc:
        pid = 424242
        returncode: None = None

        def wait(self, timeout: float | None = None) -> int:
            if timeout is not None:
                raise subprocess.TimeoutExpired(cmd="agent", timeout=timeout)
            return 0

    def _popen(*_args: Any, **_kwargs: Any) -> _HungProc:
        # The budget.update lines are written during the call, after run_agent captured the offset.
        with events_log.open("a", encoding="utf-8") as fh:
            fh.write(
                json.dumps({"type": "budget.update", "input_total": 100, "output_total": 5}) + "\n"
            )
            fh.write(
                json.dumps(
                    {
                        "type": "budget.update",
                        "input_total": 66084,
                        "output_total": 838,
                        "usd_total": 0.0588752,
                    }
                )
                + "\n"
            )
        return _HungProc()

    def _getpgid(_pid: int) -> int:
        return 424242

    def _killpg(_pgid: int, _sig: int) -> None:
        return None

    monkeypatch.setattr(agent.subprocess, "Popen", _popen)
    monkeypatch.setattr(agent.os, "getpgid", _getpgid)
    monkeypatch.setattr(agent.os, "killpg", _killpg)

    runner = agent.build_machine_agent_runner(
        {"": agent.StateOverlay({}, "full")}, tmp_path, tmp_path / "tr"
    )
    res = runner(contracts.AgentRequest(prompt="p", timeout_s=1.0, mode="read_only"), events_log)
    assert res.reason == "timeout"
    assert res.usd == pytest.approx(0.0588752)
    assert (res.input_tokens, res.output_tokens) == (66084, 838)


def test_create_failure_stop_reason_names_the_failure(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A create that never produced a valid machine folds to ("failed", reason)."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "state"))
    _stub_preflight(monkeypatch)
    _stub_runner(
        monkeypatch,
        [({}, contracts.AgentExecResult(payload=None, reason="max_turns", usd=0.0))],
    )
    assert entry.main(["machine", "create", "Greet the user", "--max-attempts", "1"]) == 1

    logs = list((tmp_path / "state").glob("**/sessions/machines/*/logs.jsonl"))
    events = [json.loads(line) for line in logs[0].read_text(encoding="utf-8").splitlines()]
    end = next(e for e in events if e["type"] == "session.stop")
    assert end["verification"] == "unverified"
    word, detail = session_status.status_word(
        finished=True, verification="unverified", stop_reason=end["reason"]
    )
    assert word == "failed"
    assert isinstance(detail, format.StopCode)
    assert " " not in detail.code  # a token, like every other session.stop reason
    assert "finished" not in detail.code  # never success prose under a failed status


def test_create_stamps_a_liveness_marker_on_the_draft(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A draft whose process died reads as dead, not "running": the draft dir records worker.pid."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "state"))
    _stub_preflight(monkeypatch)
    _stub_runner(
        monkeypatch,
        [
            (
                _draft(VALID_MACHINE),
                contracts.AgentExecResult(payload=None, reason="finish_session", usd=0.0),
            )
        ],
    )
    assert entry.main(["machine", "create", "Greet the user"]) == 0

    pids = list((tmp_path / "state").glob("**/sessions/machines/*/worker.pid"))
    assert pids, "the draft recorded no liveness marker"
    assert pids[0].read_text(encoding="utf-8").split()[0] == str(os.getpid())


def test_create_runs_the_shared_isolation_preflight(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """`machine create` goes through the run lifecycle's preflight, so the shared refusals apply."""
    from agent6.config import harness_config, layer, model_roles, provider_config
    from agent6.config import model as config_model
    from agent6.sandbox import detect

    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "cfg"))
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "inside-state"))
    monkeypatch.chdir(tmp_path)
    cfg = config_model.Config(
        providers={
            "openrouter": provider_config.OpenAIProviderEntry(
                backend="openai", base_url="https://openrouter.ai/api/v1"
            )
        },
        models=model_roles.ModelsConfig(
            default=harness_config.RoleModel(provider="openrouter", model="kimi")
        ),
    )

    def _load(*_a: object, **_k: object) -> layer_data.EffectiveConfig:
        return layer_data.EffectiveConfig(config=cfg, sources={}, layers=())

    def _keys_ok(*_a: object, **_k: object) -> None:
        return None

    def _env() -> detect.Environment:
        return detect.Environment(
            in_container=False,
            container_signals=(),
            kernel=detect.KernelInfo(raw="6.14.0", major=6, minor=14),
            userns_supported=True,
            landlock_abi=4,
            seccomp_arch_supported=True,
            sandbox_available=True,
        )

    def _full(_req: object, _env: object) -> str:
        return "full"

    monkeypatch.setattr(layer, "load_effective", _load)
    monkeypatch.setattr(session_setup, "check_provider_keys", _keys_ok)
    monkeypatch.setattr(detect, "probed_environment", _env)
    monkeypatch.setattr(detect, "resolve_isolation", _full)
    assert entry.main(["machine", "create", "a nightly loop"]) == 2
    err = capsys.readouterr().err
    assert "REFUSING" in err and "private directory" in err


@pytest.mark.needs_namespaces
def test_a_structural_failure_still_reports_the_scripts_lint_problems(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """One attempt reveals every problem class: a TOML failure and a lint failure together."""
    monkeypatch.chdir(tmp_path)
    _stub_preflight(monkeypatch, isolation="full")
    bad_toml = 'machine = "x"\nversion = 1\ninitial = "missing_state"\n'
    bad_script = "import subprocess\nsubprocess.run(['ls'])\n"  # PLW1510: no check=
    seen_prompts: list[str] = []

    def fake_build(
        overlays: object,
        root: pathlib.Path,
        transcript_dir: pathlib.Path,
        **_kw: object,
    ) -> Callable[[contracts.AgentRequest], contracts.AgentExecResult]:
        def run(
            request: contracts.AgentRequest, _events_log: object = None
        ) -> contracts.AgentExecResult:
            seen_prompts.append(request.prompt)
            (root / "greeter.asm.toml").write_text(bad_toml, encoding="utf-8")
            (root / "scripts").mkdir(exist_ok=True)
            (root / "scripts" / "helper.py").write_text(bad_script, encoding="utf-8")
            return contracts.AgentExecResult(payload=None, reason="finish_session", usd=0.0)

        return run

    monkeypatch.setattr(agent, "build_machine_agent_runner", fake_build)
    code = entry.main(["machine", "create", "--max-attempts", "2", "Doomed draft"])
    assert code == 1
    retry_prompt = seen_prompts[1]
    assert "initial" in retry_prompt  # the schema problem
    assert "PLW1510" in retry_prompt  # the lint problem, in the same attempt's diagnostics


@pytest.mark.parametrize("mode", [None, "allow", "deny"])
def test_the_authoring_agent_drafts_in_a_workspace_of_its_own(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    mode: str | None,
) -> None:
    """The workspace receives the operator's sandbox settings and holds the drafted files."""
    monkeypatch.chdir(tmp_path)
    config = tmp_path / "draft.toml"
    config.write_text(
        '[providers.openrouter]\nbackend = "openai"\napi_key_env = "OR_KEY"\n'
        '[models.default]\nmodel = "openrouter/test-model"\neffort = "medium"\n'
        '[budget]\nmax_usd = 10\n[sandbox]\nisolation = "none"\n'
        + (f'run_commands = "{mode}"\nhosts = ["docs.python.org"]\n' if mode else ""),
        encoding="utf-8",
    )
    monkeypatch.setenv("OR_KEY", "unused")

    def no_preflight(_cfg: config_model.Config, **_kw: object) -> str:
        return "none"

    monkeypatch.setattr(session_runtime, "select_isolation", no_preflight)
    captured: list[tuple[contracts.AgentRequest, pathlib.Path, config_model.Config]] = []

    seen: list[bool] = []

    def fake_build(
        overlays: dict[str, agent.StateOverlay],
        root: pathlib.Path,
        transcript_dir: pathlib.Path,
        **_kw: object,
    ) -> Callable[[contracts.AgentRequest], contracts.AgentExecResult]:
        def run(
            request: contracts.AgentRequest, _events_log: object = None
        ) -> contracts.AgentExecResult:
            cfg = layer.load_effective_with_overlay(root, overlays[""].overlay).config
            captured.append((request, root, cfg))
            # Read while the execution runs: a published create removes the workspace.
            seen.append((root / ".git").exists())
            for rel, content in _draft(VALID_MACHINE).items():
                (root / rel).write_text(content, encoding="utf-8")
            return contracts.AgentExecResult(payload=None, reason="finish_session", usd=0.0)

        return run

    monkeypatch.setattr(agent, "build_machine_agent_runner", fake_build)
    assert entry.main(["--config", str(config), "machine", "create", "Greet the user"]) == 0
    assert captured, "runner was never invoked"
    req, root, cfg = captured[0]
    assert req.mode == "run", "the authoring agent writes files"
    assert req.effort == "medium"
    assert req.output_schema is None, "no finish payload: the bundle is on disk"
    assert seen == [True], "the workspace is a repo, like any run's"
    assert not root.exists(), "and it is gone once its bundle is published"
    assert root != tmp_path, "never the operator's checkout"
    # The jail masks the state dir, so a workspace inside it would be hidden from the run.
    state = paths.state_dir(tmp_path)
    assert state not in root.parents, "the workspace sits outside the state dir"
    assert cfg.models.default is not None and cfg.models.default.model == "test-model"
    assert cfg.sandbox.run_commands == (mode or "auto")
    assert cfg.sandbox.hosts == (("docs.python.org",) if mode else ())
    # A workspace that never ran has no state dir; rmtree reported that like a failure.
    assert "the drafting workspace stays" not in capsys.readouterr().err


def test_create_confirms_unconfined_autorun_before_drafting(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A draft that can run unconfined commands follows the ordinary startup confirmation."""
    from agent6.app import preflight
    from agent6.ui.cli import preflight_prompts

    monkeypatch.chdir(tmp_path)
    _stub_preflight(monkeypatch, sandbox={"run_commands": "allow"})

    def select(
        cfg: config_model.Config,
        *,
        confirm_unconfined: Callable[[kinds.IsolationLevel, config_model.Config], bool],
        **_kw: object,
    ) -> str:
        if not confirm_unconfined("none", cfg):
            raise preflight.SessionRefusedError(2)
        return "none"

    monkeypatch.setattr(session_runtime, "select_isolation", select)

    def decline(_isolation: kinds.IsolationLevel, _cfg: config_model.Config) -> bool:
        return False

    monkeypatch.setattr(preflight_prompts, "confirm_unconfined_autorun", decline)
    _stub_runner(monkeypatch, [])  # a refused launch must not draft
    assert entry.main(["machine", "create", "Greet the user"]) == 2


def test_create_publishes_the_files_a_referenced_script_needs(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The published bundle carries every file in the workspace, not only the referenced scripts.

    A referenced script imports modules and reads data files that appear in no `tool` command.
    """
    monkeypatch.chdir(tmp_path)
    _stub_preflight(monkeypatch)
    _stub_runner(
        monkeypatch,
        [
            (
                {
                    "greeter.asm.toml": SCRIPT_MACHINE,
                    "scripts/run.py": "from common import helper\n\nprint(helper())\n",
                    "scripts/common.py": "def helper() -> int:\n    return 1\n",
                    "scripts/data.json": "{}\n",
                },
                contracts.AgentExecResult(payload=None, reason="finish_session", usd=0.01),
            )
        ],
    )

    assert entry.main(["machine", "create", "Run a script", "--max-attempts", "1"]) == 0

    assert (tmp_path / "scripts" / "common.py").exists(), "the module it imports"
    assert (tmp_path / "scripts" / "data.json").exists(), "the data file it reads"


def test_bundle_scripts_take_the_bundles_own_writer_and_mode(tmp_path: pathlib.Path) -> None:
    """The bundle's scripts are written with the same mode as its machine file."""
    import stat

    from agent6 import portable

    _create._write_scripts(tmp_path, {"scripts/helper.py": "VALUE = 1"})
    portable.atomic_write(tmp_path / "m.asm.toml", "machine = 'm'\n")
    script_mode = stat.S_IMODE((tmp_path / "scripts" / "helper.py").stat().st_mode)
    assert script_mode == stat.S_IMODE((tmp_path / "m.asm.toml").stat().st_mode)
    assert (tmp_path / "scripts" / "helper.py").read_text(encoding="utf-8") == "VALUE = 1\n"


def test_discarding_the_workspace_takes_its_empty_base_with_it(tmp_path: pathlib.Path) -> None:
    """Discarding the drafting workspace removes the per-repo workdir base once empty."""
    from agent6.app import reporter

    base = tmp_path / "parallel" / "repo-id"
    workspace = base / "create-AAAAAA"
    workspace.mkdir(parents=True)
    said: list[str] = []
    _create._discard_workspace(workspace, reporter.Reporter(out=said.append, err=said.append))
    assert not base.exists()
    kept = base / "child-1"
    kept.mkdir(parents=True)
    (base / "create-BBBBBB").mkdir()
    _create._discard_workspace(
        base / "create-BBBBBB", reporter.Reporter(out=said.append, err=said.append)
    )
    assert kept.is_dir() and base.is_dir()


def test_an_operator_stop_ends_create_instead_of_retrying(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """An operator stopping the drafting agent (`steer_abort`) ends the command, not a retry."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "state"))
    _stub_preflight(monkeypatch)
    attempts = 0

    def fake_build(
        overlays: object,
        root: pathlib.Path,
        transcript_dir: pathlib.Path,
        **_kw: object,
    ) -> Callable[[contracts.AgentRequest], contracts.AgentExecResult]:
        def run(
            _request: contracts.AgentRequest, _events_log: object = None
        ) -> contracts.AgentExecResult:
            nonlocal attempts
            attempts += 1
            return contracts.AgentExecResult(payload=None, reason="steer_abort", usd=0.0)

        return run

    monkeypatch.setattr(agent, "build_machine_agent_runner", fake_build)
    assert entry.main(["machine", "create", "Greet the user", "--max-attempts", "3"]) == 1
    assert attempts == 1
    assert "no valid machine after 1 attempt." in capsys.readouterr().err


def test_create_under_a_zero_dollar_cap_still_runs_its_first_attempt(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """`--max-usd 0` caps the spend of each attempt; a plan model with no dollar spend drafts.

    A cap binds spend, so attempts that spent nothing keep going to the retry too.
    """
    monkeypatch.chdir(tmp_path)
    _stub_preflight(monkeypatch)
    _stub_runner(
        monkeypatch,
        [
            ({}, contracts.AgentExecResult(payload=None, reason="finish_session", usd=0.0)),
            ({}, contracts.AgentExecResult(payload=None, reason="finish_session", usd=0.0)),
            (
                _draft(VALID_MACHINE),
                contracts.AgentExecResult(payload=None, reason="finish_session", usd=0.0),
            ),
        ],
    )
    assert (
        entry.main(["machine", "create", "--max-usd", "0", "--max-attempts", "3", "Greet the user"])
        == 0
    )
    assert "exhausted after" not in capsys.readouterr().err


def test_create_names_the_pass_env_grant_a_draft_needs(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """A draft whose tool names a variable left the operator to meet the run's refusal."""
    monkeypatch.chdir(tmp_path)
    _stub_preflight(monkeypatch)
    asks = SCRIPT_MACHINE.replace(
        'kind = "tool"', 'kind = "tool"\npass_env = ["FEED_TOKEN", "FEED_USER"]'
    )
    _stub_runner(
        monkeypatch,
        [
            (
                {"greeter.asm.toml": asks, "scripts/run.py": SCRIPT_BODY},
                contracts.AgentExecResult(payload=None, reason="finish_session", usd=0.02),
            ),
            (
                {"greeter.asm.toml": SCRIPT_MACHINE, "scripts/run.py": SCRIPT_BODY},
                contracts.AgentExecResult(payload=None, reason="finish_session", usd=0.02),
            ),
        ],
    )
    assert entry.main(["machine", "create", "Run a script"]) == 0
    err = capsys.readouterr().err
    assert "  agent6 config add machine.allowed_env FEED_TOKEN\n" in err
    assert "  agent6 config add machine.allowed_env FEED_USER\n" in err
    assert (
        entry.main(["machine", "create", "Run a script", "-o", str(tmp_path / "b" / "m.asm.toml")])
        == 0
    )
    assert "machine.allowed_env" not in capsys.readouterr().err

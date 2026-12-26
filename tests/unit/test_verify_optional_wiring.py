# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""Gateless wiring: no verify_command hides the verify tool and swaps in the no-verify block."""

from __future__ import annotations

import dataclasses
import functools
import json
import pathlib
import subprocess
import time
from collections.abc import Callable
from typing import Any
from unittest import mock

import pytest

from agent6 import kinds, paths
from agent6.app import (
    confine,
    execution,
    preflight,
    role_providers,
    sandbox_paths,
    stamps,
)
from agent6.app.session import runtime as session_runtime
from agent6.app.session import setup as session_setup
from agent6.config import layer, layer_data
from agent6.config import model as config_model
from agent6.harness import driver_parts, loop_snapshot, run_chain
from agent6.harness.prompt import blocks as prompt_blocks
from agent6.harness.verify import verdict as verify_verdict
from agent6.prompts import loop as prompts_loop
from agent6.sandbox import detect
from agent6.tools import dispatch
from agent6.vcs.git import read as git_read
from tests.unit import turn_context


def _cfg(*, verify: bool) -> config_model.Config:
    data = (
        {
            "harness": {
                "verify": {"command": ["true"]},
            }
        }
        if verify
        else {}
    )
    return config_model.Config.model_validate(data)


def _repo(root: pathlib.Path) -> kinds.RepoSummary:
    return kinds.RepoSummary(
        root=root,
        branch="main",
        head_sha="0" * 40,
        file_count=0,
        top_level=(),
        agents_md="",
        recent_log="",
    )


def test_verify_tool_hidden_when_command_unset(tmp_path: pathlib.Path) -> None:
    with_verify = dispatch.ToolDispatcher(root=tmp_path, config=_cfg(verify=True))
    gateless = dispatch.ToolDispatcher(root=tmp_path, config=_cfg(verify=False))
    assert "run_verify_command" in with_verify.available_tool_names()
    assert "run_verify_command" not in gateless.available_tool_names()


def test_adopt_verify_command_probes_the_commands_path(
    tmp_path: pathlib.Path, build_dispatcher: Callable[..., dispatch.ToolDispatcher]
) -> None:
    """Mid-run adoption refuses a bare runner the commands' PATH lacks and accepts one it has.

    Adopting an unresolvable runner would turn an honest settle into an unexecutable-verify
    abort; a path-form command resolves against the mounted cwd.
    """
    d = build_dispatcher(root=tmp_path, config=_cfg(verify=False))
    assert d.adopt_verify_command(("no-such-binary-zq9", "test")) is False
    assert "run_verify_command" not in d.available_tool_names()
    assert d.adopt_verify_command(("sh", "-c", "true")) is True
    assert "run_verify_command" in d.available_tool_names()
    d2 = build_dispatcher(root=tmp_path, config=_cfg(verify=False))
    assert d2.adopt_verify_command(("./scripts/check.sh",)) is True


def test_system_prompt_switches_verify_block(tmp_path: pathlib.Path) -> None:
    repo = _repo(tmp_path)
    with_verify = prompt_blocks.build_system_prompt(
        config=_cfg(verify=True), repo=repo, mode="run", skills=None
    )
    gateless = prompt_blocks.build_system_prompt(
        config=_cfg(verify=False), repo=repo, mode="run", skills=None
    )
    assert "<verify-command>" in with_verify and "<no-verify-command>" not in with_verify
    assert "<no-verify-command>" in gateless and "<verify-command>" not in gateless
    # Every verify rule lives INSIDE the conditional block: the base leaked
    # gate prose ("run project tests only through...", the stale_gate rule,
    # "after each passing verify") into gateless prompts, which then needed
    # an "Ignore any other instruction" patch-line to disarm it.
    assert gateless.count("run_verify_command") == 1  # the block's own initial absence
    assert "stale_gate" not in gateless and "passing verify" not in gateless
    assert "commits each editing turn" in gateless  # the gate-aware commit rule
    assert "run project tests only through" not in gateless.lower()
    assert "stale_gate" in with_verify and "commits each editing turn" in with_verify
    # One commit rule whatever the gate policy: every editing turn is checkpointed.
    turn = config_model.Config.model_validate(
        {
            "models": {"default": {"verify": "turn"}},
            "harness": {
                "verify": {"command": ["true"]},
            },
        }
    )
    assert "commits each editing turn" in prompt_blocks.build_system_prompt(
        config=turn, repo=repo, mode="run", skills=None
    )


def test_no_verify_block_wording_matches_the_mode(tmp_path: pathlib.Path) -> None:
    """The gateless block states the gate's absence and nothing else, in every mode.

    The terminal tool is each base prompt's fact; ask has none.
    """
    repo = _repo(tmp_path)
    cfg = _cfg(verify=False)
    run = prompt_blocks.build_system_prompt(config=cfg, repo=repo, mode="run", skills=None)
    plan = prompt_blocks.build_system_prompt(config=cfg, repo=repo, mode="plan", skills=None)
    ask = prompt_blocks.build_system_prompt(config=cfg, repo=repo, mode="ask", skills=None)

    def block(text: str) -> str:
        start = text.index("<no-verify-command>")
        return text[start : text.index("</no-verify-command>", start)]

    run_block, plan_block, ask_block = block(run), block(plan), block(ask)
    assert "finish_session" not in run_block and "finish_session requests the run end" in run
    assert "finish_planning" not in plan_block and "`finish_planning` ends the pass" in plan
    assert "finish_session" not in plan_block and "commits" not in plan_block
    assert "finish_session" not in ask_block and "finish_planning" not in ask_block
    assert "commits" not in ask_block
    # The commit claim is the base sentinel's, one owner (run mode only); no verify
    # prose sits outside the verify block.
    assert "commits" not in run_block and "commits each editing turn" in run
    for b in (run_block, plan_block, ask_block):
        assert "Ignore any" not in b


def test_a_execution_that_cannot_run_commands_is_gateless_wherever_it_starts(
    tmp_path: pathlib.Path,
) -> None:
    """Both lifecycles decide gatedness once, at execution start, with the frozen system prompt.

    The rule lived only in preflight's fresh-run path, so a resumed execution was re-gated with
    every command tool withheld and re-pinned to claim a gate that never judged anything.
    """
    from agent6.app import reporter as app_reporter
    from agent6.sessions import ipc_approvals

    session_dir = tmp_path / "run"
    session_dir.mkdir()
    said: list[str] = []
    reporter = app_reporter.Reporter(out=said.append, err=said.append)
    gated = config_model.Config.model_validate(
        {
            "harness": {
                "verify": {"command": ["pytest", "-q"]},
            },
            "sandbox": {"run_commands": "ask"},
        }
    )

    assert preflight.drop_gate_if_unrunnable(
        gated, "partial", session_dir=session_dir, reporter=reporter
    ).harness.verify.command == (
        "pytest",
        "-q",
    )
    withheld = config_model.Config.model_validate(
        {
            "harness": {
                "verify": {"command": ["pytest", "-q"]},
            },
            "sandbox": {"run_commands": "deny"},
        }
    )
    assert (
        preflight.drop_gate_if_unrunnable(
            withheld, "partial", session_dir=session_dir, reporter=reporter
        ).harness.verify.command
        == ()
    )
    assert any("running gateless" in line for line in said)

    # An away-mode of deny reaches the same answer: the EFFECTIVE policy, not
    # just the configured knob.
    ipc_approvals.set_away_mode(session_dir, "deny")
    assert (
        preflight.drop_gate_if_unrunnable(
            gated, "partial", session_dir=session_dir, reporter=reporter
        ).harness.verify.command
        == ()
    )
    # An `auto` is read at the level: it asks at `partial`, so the away mode withholds the gate;
    # at `full` no command is asked for, and the gate stays as under `allow`.
    auto = config_model.Config.model_validate(
        {"harness": {"verify": {"command": ["pytest", "-q"]}}}
    )
    kept = {
        level: preflight.drop_gate_if_unrunnable(
            auto, level, session_dir=session_dir, reporter=reporter
        ).harness.verify.command
        for level in ("partial", "full")
    }
    assert kept == {"partial": (), "full": ("pytest", "-q")}


def test_a_deny_after_a_red_gate_does_not_turn_the_run_green(tmp_path: pathlib.Path) -> None:
    """Gatedness is frozen at execution start; a later deny withdraws the tools, never the verdict.

    Reading the live policy let a mid-run deny flip a failed gate to not_applicable, the exit
    code to 0, and `git.auto_merge` merged the red branch.
    """
    import types

    from agent6.harness import loop, loop_state

    dispatcher = mock.MagicMock()
    dispatcher.command_policy.return_value = "deny"  # denied mid-run
    wf = loop.Harness(
        build_parts=functools.partial(
            driver_parts.assemble,
            chain=run_chain.RunChain(tmp_path),
            config=types.SimpleNamespace(  # pyrefly: ignore[bad-argument-type]
                git=types.SimpleNamespace(
                    commit=types.SimpleNamespace(checkpoint_message="agent6")
                ),
                sandbox=types.SimpleNamespace(hide_paths=()),
                models=turn_context.role_models(verify="finish"),
                harness=types.SimpleNamespace(
                    standing_patience=-1,
                    **turn_context.GUARD_DEFAULTS,
                    verify=types.SimpleNamespace(
                        command=("pytest", "-q"),
                        at_start=True,
                        retries=2,
                        timeout_s=60.0,
                    ),
                ),
            ),
            provider=mock.MagicMock(),
        ),
        dispatcher=dispatcher,
    )
    state = mock.MagicMock(spec=loop_state.LoopState)
    state.verify = verify_verdict.VerifyVerdict(last_ok=False, edited_since=False)

    assert wf.parts.gate.tree_green(state.verify) is False


def test_a_deny_mid_run_takes_the_gate_with_it(tmp_path: pathlib.Path) -> None:
    """A mid-run "deny" under a configured gate withholds the tool and ends red.

    `deny for the rest of the run` and an away-mode of deny both flip it.
    """
    from agent6.config import model as config_model
    from agent6.sessions import ipc_approvals

    session_dir = tmp_path / "run"
    session_dir.mkdir()
    cfg = config_model.Config.model_validate(
        {
            "harness": {
                "verify": {"command": ["true"]},
            },
            "sandbox": {"run_commands": "ask"},
        }
    )
    d = dispatch.ToolDispatcher(root=tmp_path, config=cfg, session_dir=session_dir)
    assert "run_verify_command" in d.available_tool_names()
    ipc_approvals.set_away_mode(session_dir, "deny")
    assert d.command_policy() == "deny"
    assert "run_verify_command" not in d.available_tool_names()


def test_a_gate_is_never_adopted_when_the_worker_cannot_run_one(tmp_path: pathlib.Path) -> None:
    """Adoption checks the policy too, so a --no-commands run never re-acquires a gate mid-run."""
    from agent6.config import model as config_model

    session_dir = tmp_path / "run"
    session_dir.mkdir()
    cfg = config_model.Config.model_validate({"sandbox": {"run_commands": "deny"}})
    d = dispatch.ToolDispatcher(root=tmp_path, config=cfg, session_dir=session_dir)
    assert d.adopt_verify_command(("/bin/true",)) is False
    assert d._config.harness.verify.argv == ()


def test_the_worker_gets_the_tool_for_a_gate_adopted_mid_run(
    tmp_path: pathlib.Path, build_dispatcher: Callable[..., dispatch.ToolDispatcher]
) -> None:
    """The tool list was built once per execution.

    A gateless run that adopted a gate was TOLD to run run_verify_command while that tool was absent
    from every remaining call: commits stopped, the finish was graded failed, exit 4.
    """
    from agent6.config import model as config_model
    from agent6.harness import toolset

    d = build_dispatcher(root=tmp_path, config=config_model.Config())
    before = {t.name for t in toolset.tool_definitions(d, mode="run")}
    assert "run_verify_command" not in before

    assert d.adopt_verify_command(("/bin/true",)) is True
    after = {t.name for t in toolset.tool_definitions(d, mode="run")}
    assert "run_verify_command" in after, "the adopted gate has no tool to run it"


class _Stop(Exception):  # noqa: N818  # a signal, not an error  # a signal, not an error
    """Sentinel: the lifecycle reached pin_gate with this execution's final gate."""


def _git_repo(path: pathlib.Path) -> None:
    subprocess.run(["git", "init", "-q", "-b", "main"], cwd=path, check=True)
    (path / "seed.txt").write_text("seed\n")
    subprocess.run(["git", "add", "-A"], cwd=path, check=True)
    subprocess.run(["git", "commit", "-q", "-m", "init"], cwd=path, check=True)


def _role_cfg(extra: dict[str, object]) -> config_model.Config:
    # Callers setenv("K", ...) so provider construction finds the key.
    return config_model.Config.model_validate(
        {
            "providers": {"anthropic": {"backend": "anthropic", "api_key_env": "K"}},
            "models": {
                "default": {"model": "anthropic/m"},
                "reviewer": {"model": "anthropic/m"},
            },
            **extra,
        }
    )


def _capture_pin(pinned: list[dict[str, object]]) -> Callable[..., None]:
    real_pin = stamps.pin_gate

    def _pin(session_dir: pathlib.Path, *args: Any, **kwargs: Any) -> None:
        real_pin(session_dir, *args, **kwargs)
        payload = json.loads((session_dir / "manifest.json").read_text(encoding="utf-8"))
        pinned.append(payload["harness"]["gate"])
        raise _Stop()

    return _pin


@pytest.mark.parametrize("configured", [False, True])
@pytest.mark.parametrize("run_commands", ["allow", "deny"])
@pytest.mark.parametrize(
    ("snapshot_gate", "manifest_gate", "source", "availability"),
    [
        ((), ("true",), "adopted", "ready"),
        (("true",), (), "", "ready"),
        ((), ("true",), "configured", "withheld"),
        ((), ("true",), "inferred", "withheld"),
        ((), ("true",), "adopted", "withheld"),
    ],
)
def test_resume_uses_the_gate_pin_newer_than_a_crash_snapshot(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    snapshot_gate: tuple[str, ...],
    manifest_gate: tuple[str, ...],
    source: str,
    availability: str,
    run_commands: str,
    configured: bool,
) -> None:
    """Adoption re-pins the manifest before the after-tools snapshot advances.

    A crash in that window leaves the snapshot's gate stale in either direction; resume must keep
    the newer pin rather than undoing adoption or un-adoption. A withheld pin is the gate too: a
    resume that may run commands re-arms it.
    """
    from agent6.app import execution, resume

    repo = tmp_path / "repo"
    repo.mkdir()
    _git_repo(repo)
    monkeypatch.chdir(repo)
    session_dir = paths.state_dir(repo) / "sessions" / "runs" / "crashed-AAAA11"
    session_dir.mkdir(parents=True)
    (session_dir / "manifest.json").write_text(
        json.dumps(
            {
                "version": 0,
                "session_id": "crashed-AAAA11",
                "mode": "run",
                "user_task": "t",
                "harness": {
                    "gate": {
                        "command": manifest_gate,
                        "source": source,
                        "availability": availability,
                    }
                },
            }
        ),
        encoding="utf-8",
    )
    (session_dir / "loop_state.json").write_text(
        json.dumps(
            {
                "version": loop_snapshot.SNAPSHOT_VERSION,
                "observed": None,
                "messages": [],
                "tool_calls": 0,
                "next_turn": 2,
                "root_task_id": None,
                "original_task": "t",
                "verify_command": snapshot_gate,
            }
        ),
        encoding="utf-8",
    )
    cfg = _role_cfg(
        {
            "sandbox": {"run_commands": run_commands},
            "harness": {
                "verify": {"command": ["configured-gate"] if configured else "auto"},
            },
        }
    )
    effective = layer_data.EffectiveConfig(config=cfg, sources={}, layers=())

    def _effective(*_a: object, **_k: object) -> layer_data.EffectiveConfig:
        return effective

    def _full(*_a: object, **_k: object) -> str:
        return "full"

    def _none(*_a: object, **_k: object) -> None:
        return None

    monkeypatch.setattr(layer, "load_effective", _effective)
    monkeypatch.setattr(session_runtime, "select_isolation", _full)
    monkeypatch.setattr(session_setup, "check_provider_keys", _none)
    monkeypatch.setattr(git_read, "verify_git_identity", _none)
    used: list[tuple[str, ...]] = []

    def _execution(
        _cfg: config_model.Config, _layout: object, inputs: execution.ExecutionInputs, **_kw: object
    ) -> execution.ExecutionEnd:
        used.append(inputs.gate(_cfg, mock.MagicMock(), lambda _exe: True).harness.verify.argv)
        return execution.ExecutionEnd(0)

    monkeypatch.setattr(execution, "run_execution", _execution)
    assert (
        resume.resume_task(
            (), "crashed-AAAA11", started_at=time.time(), frontend=mock.MagicMock(), force=False
        )
        == 0
    )
    # A gate that an earlier config named is no guess: it does not come back.
    restored = manifest_gate if source != "configured" else ()
    expected_gate = ("configured-gate",) if configured else restored
    assert used == [expected_gate if run_commands == "allow" else ()]
    persisted = json.loads((session_dir / "manifest.json").read_text(encoding="utf-8"))
    assert persisted["harness"]["gate"] == {
        "command": list(expected_gate),
        "source": "configured" if configured else source if restored else "",
        "availability": "withheld" if expected_gate and run_commands == "deny" else "ready",
    }


def test_a_withheld_resumed_execution_is_not_regated_by_the_restored_gate(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The drop must have the last word at execution start.

    With commands withheld, the block that restores the gate ran AFTER the drop and handed
    the dropped gate straight back: the execution resumed gated-but-unwinnable, printed two
    contradictory preamble lines, committed nothing all execution, and exited 4 over a gate that
    never ran.
    """
    from agent6.app import reporter as app_reporter
    from agent6.app import resume
    from agent6.ui.cli import run as cli_run

    repo = tmp_path / "repo"
    repo.mkdir()
    _git_repo(repo)
    monkeypatch.chdir(repo)
    session_dir = paths.state_dir(repo) / "sessions" / "runs" / "withheld-AAAA11"
    session_dir.mkdir(parents=True)
    (session_dir / "manifest.json").write_text(
        json.dumps(
            {
                "version": 0,
                "session_id": "withheld-AAAA11",
                "mode": "run",
                "user_task": "t",
                "harness": {"gate": {"command": ["pytest", "-q"], "source": "inferred"}},
            }
        ),
        encoding="utf-8",
    )
    (session_dir / "loop_state.json").write_text(
        json.dumps(
            {
                "version": loop_snapshot.SNAPSHOT_VERSION,
                "observed": None,
                "messages": [],
                "tool_calls": 0,
                "next_turn": 1,
                "root_task_id": None,
                "original_task": "t",
                "verify_command": ["pytest", "-q"],
            }
        ),
        encoding="utf-8",
    )
    cfg = _role_cfg({"sandbox": {"run_commands": "deny"}})
    monkeypatch.setenv("K", "test-key")

    def _none(*_a: object, **_k: object) -> None:
        return None

    # The real type: preflight reads `explicit_leaves` to tell a default this
    # host cannot honour (degrade) from a value the operator set (refuse).
    def _load(*_a: object, **_k: object) -> layer_data.EffectiveConfig:
        return layer_data.EffectiveConfig(config=cfg, sources={}, layers=())

    # The execution's session really starts: at `none` it needs no namespace.
    def _unconfined(*_a: object, **_k: object) -> str:
        return "none"

    def _provider(*_a: object, **_k: object) -> mock.MagicMock:
        return mock.MagicMock()

    def _yes(*_a: object) -> bool:
        return True

    pinned: list[dict[str, object]] = []
    monkeypatch.setattr(layer, "load_effective", _load)
    monkeypatch.setattr(detect, "probed_environment", object)
    monkeypatch.setattr(detect, "resolve_isolation", _unconfined)
    monkeypatch.setattr(confine, "warn_sandbox_gaps", _none)
    monkeypatch.setattr(confine, "check_network_support", _none)
    monkeypatch.setattr(preflight, "budget_preflight", _none)
    monkeypatch.setattr(role_providers, "build_role_provider", _provider)
    monkeypatch.setattr(session_setup, "check_provider_keys", _none)
    monkeypatch.setattr(git_read, "verify_git_identity", _none)
    monkeypatch.setattr(stamps, "pin_gate", _capture_pin(pinned))

    said: list[str] = []
    frontend = dataclasses.replace(cli_run.session_frontend(), confirm_unconfined_autorun=_yes)
    with pytest.raises(_Stop):
        resume.resume_task(
            (),
            "withheld-AAAA11",
            started_at=time.time(),
            frontend=frontend,
            force=False,
            reporter=app_reporter.Reporter(out=said.append, err=said.append),
        )
    assert pinned == [
        {"command": ["pytest", "-q"], "source": "inferred", "availability": "withheld"}
    ]
    assert any("running gateless" in line for line in said)


def test_a_withheld_fresh_execution_is_not_regated_by_inference(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """With commands withheld, inference never re-gates the execution from AGENTS.md.

    The pin labelled the inferred command "configured".
    """
    from agent6.app import preflight
    from agent6.app import reporter as app_reporter
    from agent6.app import run as run_mod

    repo = tmp_path / "repo"
    repo.mkdir()
    (repo / "AGENTS.md").write_text("Verify: make check\n", encoding="utf-8")
    _git_repo(repo)
    monkeypatch.chdir(repo)
    monkeypatch.setenv("K", "test-key")
    cfg = _role_cfg(
        {
            "sandbox": {"run_commands": "deny"},
            "harness": {
                "verify": {"command": ["pytest", "-q"]},
            },
            "git": {"branch_per_run": False},
        }
    )

    def _none(*_a: object, **_k: object) -> None:
        return None

    # The execution's session really starts: at `none` it needs no namespace.
    def _unconfined(*_a: object, **_k: object) -> str:
        return "none"

    def _provider(*_a: object, **_k: object) -> mock.MagicMock:
        return mock.MagicMock()

    pinned: list[dict[str, object]] = []
    monkeypatch.setattr(detect, "probed_environment", object)
    monkeypatch.setattr(detect, "resolve_isolation", _unconfined)
    monkeypatch.setattr(confine, "warn_sandbox_gaps", _none)
    monkeypatch.setattr(confine, "check_network_support", _none)
    monkeypatch.setattr(preflight, "budget_preflight", _none)
    monkeypatch.setattr(role_providers, "build_role_provider", _provider)
    monkeypatch.setattr(git_read, "verify_git_identity", _none)
    monkeypatch.setattr(stamps, "pin_gate", _capture_pin(pinned))

    said: list[str] = []
    frontend = mock.MagicMock()
    frontend.should_spawn_tui.return_value = False
    frontend.console_stream.return_value = False
    with pytest.raises(_Stop):
        run_mod.run_task(
            cfg,
            "t",
            started_at=time.time(),
            frontend=frontend,
            mode="run",
            reporter=app_reporter.Reporter(out=said.append, err=said.append),
        )
    assert pinned == [
        {"command": ["pytest", "-q"], "source": "configured", "availability": "withheld"}
    ]
    assert any("running gateless" in line for line in said)


def test_partial_fs_rule_renders_only_under_partial(tmp_path: pathlib.Path) -> None:
    """PARTIAL_FS_RULE, the create-a-top-level-entry workaround, renders only under `partial`."""
    repo = _repo(tmp_path)
    cfg = _cfg(verify=True)
    full = prompt_blocks.build_system_prompt(
        config=cfg, repo=repo, mode="run", skills=None, isolation="full", protected_paths=True
    )
    partial = prompt_blocks.build_system_prompt(
        config=cfg, repo=repo, mode="run", skills=None, isolation="partial", protected_paths=True
    )
    denied = prompt_blocks.build_system_prompt(
        config=cfg,
        repo=repo,
        mode="run",
        skills=None,
        isolation="partial",
        protected_paths=True,
        commands_allowed=False,
    )
    assert "Under partial isolation" not in full
    assert "__PARTIAL_FS_RULE__" not in full + denied
    assert "Under partial isolation" in partial
    assert "Under partial isolation" not in denied, "a rule about commands that no tool runs"


def test_git_protect_rule_renders_only_when_the_bind_exists(tmp_path: pathlib.Path) -> None:
    """The '.git/ is protected' line renders only under `full` with protect_git on.

    Every unjailed run was told it while nothing protected it, and so was a run whose commands
    were denied.
    """
    repo = _repo(tmp_path)
    on = _cfg(verify=True)
    off = config_model.Config.model_validate(
        {
            "harness": {
                "verify": {"command": ["true"]},
            },
            "sandbox": {"protect_git": "off"},
        }
    )
    marker = ".git/` is read-only inside the jail"
    for isolation, cfg, commands, expect in (
        ("full", on, True, True),
        ("full", on, False, False),
        ("full", off, True, False),
        ("partial", on, True, False),
        ("none", on, True, False),
    ):
        out = prompt_blocks.build_system_prompt(
            config=cfg,
            repo=repo,
            mode="run",
            skills=None,
            isolation=isolation,
            commands_allowed=commands,
        )
        assert (marker in out) is expect, (isolation, commands, expect)
        assert "__GIT_PROTECT_RULE__" not in out


def test_agents_md_section_absent_when_repo_has_none(tmp_path: pathlib.Path) -> None:
    """A repo without AGENTS.md gets no empty conventions header."""
    repo = _repo(tmp_path)
    out = prompt_blocks.build_system_prompt(
        config=_cfg(verify=True), repo=repo, mode="run", skills=None
    )
    assert "AGENTS.md (project conventions):" not in out
    assert "(empty)" not in out


def test_prompt_git_rules_match_git_control(tmp_path: pathlib.Path) -> None:
    """Under [git].control = "model" the prompt never claims the harness commits automatically."""
    repo = _repo(tmp_path)
    agent6_cfg = config_model.Config.model_validate(
        {
            "harness": {
                "verify": {"command": ["true"]},
            }
        }
    )
    model_cfg = config_model.Config.model_validate(
        {
            "harness": {
                "verify": {"command": ["true"]},
            },
            "git": {"control": "model"},
            "sandbox": {"protect_git": "off"},
        }
    )
    agent6_prompt = prompt_blocks.build_system_prompt(
        config=agent6_cfg, repo=repo, mode="run", skills=None
    )
    model_prompt = prompt_blocks.build_system_prompt(
        config=model_cfg, repo=repo, mode="run", skills=None
    )
    assert "The harness commits" in agent6_prompt
    assert "You own git" not in agent6_prompt
    assert "The harness commits" not in model_prompt
    assert "You own git" in model_prompt

    gateless_cfg = config_model.Config.model_validate(
        {"git": {"control": "model"}, "sandbox": {"protect_git": "off"}}
    )
    gateless = prompt_blocks.build_system_prompt(
        config=gateless_cfg,
        repo=repo,
        mode="run",
        skills=None,
    )
    start = gateless.index("<no-verify-command>")
    block = gateless[start : gateless.index("</no-verify-command>", start)]
    assert "finish_session" not in block and "finish_session requests the run end" in gateless
    assert "commits each editing turn" not in block


@pytest.mark.parametrize(
    ("control", "commands", "is_child", "rule"),
    [
        ("model", True, True, prompts_loop.MODEL_GIT_RULE + prompts_loop.CHILD_HEAD_RULE),
        ("model", True, False, prompts_loop.MODEL_GIT_RULE),
        ("model", False, True, prompts_loop.MODEL_GIT_RULE_NO_COMMANDS),
        ("agent6", True, True, prompts_loop.AUTO_COMMIT_RULE),
    ],
    ids=["child", "no-child", "commands-withheld", "agent6-commits"],
)
def test_only_a_child_that_commits_for_itself_reads_that_its_head_is_kept(
    tmp_path: pathlib.Path, control: str, commands: bool, is_child: bool, rule: str
) -> None:
    """Children warned that no branch held their commit, which agent6 keeps from HEAD."""
    cfg = config_model.Config.model_validate(
        {"git": {"control": control}, "sandbox": {"protect_git": "off"}}
    )
    prompt = prompt_blocks.build_system_prompt(
        config=cfg,
        repo=_repo(tmp_path),
        mode="run",
        skills=None,
        commands_allowed=commands,
        is_child=is_child,
    )
    before, _, after = prompt.partition(rule)
    assert after and "reachable from HEAD" not in before + after
    # A denial can follow commits that the model made.
    assert ("what you edit from here" in prompt) == (not commands)


def test_model_git_rule_does_not_offer_a_withheld_run_command(tmp_path: pathlib.Path) -> None:
    """Model-controlled git never tells the worker to commit through a withheld run_command."""
    cfg = config_model.Config.model_validate(
        {
            "git": {"control": "model"},
            "sandbox": {"run_commands": "deny", "protect_git": "off"},
        }
    )
    prompt = prompt_blocks.build_system_prompt(
        config=cfg, repo=_repo(tmp_path), mode="run", skills=None
    )
    from agent6.harness import toolset

    names = {
        tool.name
        for tool in toolset.tool_definitions(
            dispatch.ToolDispatcher(root=tmp_path, config=cfg), mode="run"
        )
    }
    assert "run_command" not in names
    assert "run_command" not in prompt
    assert "uncommitted" in prompt


def test_budget_block_names_the_plan_meter_for_subscription_runs(tmp_path: pathlib.Path) -> None:
    """A subscription run's budget block names the plan meter, not USD caps that never bind it.

    The plan line renders exactly when a configured role rides a chatgpt provider.
    """
    repo = _repo(tmp_path)
    sub = config_model.Config.model_validate(
        {
            "providers": {"gpt": {"backend": "chatgpt"}},
            "models": {
                "worker": {"model": "gpt/gpt-5.6-sol"},
                "reviewer": {"model": "gpt/gpt-5.6-sol"},
            },
            "budget": {"max_plan_points": 3},
        }
    )
    prompt = prompt_blocks.build_system_prompt(config=sub, repo=repo, mode="run", skills=None)
    assert "meter in plan percent (max_plan_points 3 points per run)" in prompt
    plain = prompt_blocks.build_system_prompt(
        config=config_model.Config(), repo=repo, mode="run", skills=None
    )
    assert "plan percent" not in plain


def test_an_empty_verify_command_pins_gatelessness_at_preflight(tmp_path: pathlib.Path) -> None:
    """`verify.command = []` skips every inference tier, so a run can be gateless on purpose."""
    import json

    from agent6 import budget as agent6_budget
    from agent6.config import model as config_model
    from agent6.sessions import event_log

    (tmp_path / "AGENTS.md").write_text(
        "## Verify command\n\n```bash\ntrue\n```\n", encoding="utf-8"
    )
    budget = agent6_budget.BudgetTracker(max_usd=-1.0, max_tokens_fallback=-1, max_plan_points=-1.0)

    cfg_on = preflight.infer_verify_if_unset(
        config_model.Config(),
        tmp_path,
        available=lambda _exe: True,
        mode="run",
        events=event_log.EventSink(tmp_path / "on.jsonl"),
        transcript_sink=mock.MagicMock(),
        budget=budget,
    )
    assert cfg_on.harness.verify.argv, "the fence must infer for auto"

    off_log = tmp_path / "off.jsonl"
    cfg_off = preflight.infer_verify_if_unset(
        config_model.Config.model_validate(
            {
                "harness": {
                    "verify": {"command": []},
                }
            }
        ),
        tmp_path,
        available=lambda _exe: True,
        mode="run",
        events=event_log.EventSink(off_log),
        transcript_sink=mock.MagicMock(),
        budget=budget,
    )
    assert cfg_off.harness.verify.command == ()
    rows = [json.loads(line) for line in off_log.read_text(encoding="utf-8").splitlines()]
    assert any(r["type"] == "verify.inferred" and r["source"] == "disabled" for r in rows)


def test_an_empty_verify_command_pins_gatelessness_at_adoption(tmp_path: pathlib.Path) -> None:
    """The same value turns mid-run adoption off.

    Inside a container whose python3 lacks pytest the adopted gate was an always-red no-op.
    """
    from agent6.config import model as config_model
    from agent6.harness import loop, loop_state

    (tmp_path / "AGENTS.md").write_text(
        "## Verify command\n\n```bash\ntrue\n```\n", encoding="utf-8"
    )
    dispatcher = mock.MagicMock(
        last_verification=None, execution_id="execution", verify_withheld=False
    )
    wf = loop.Harness(
        build_parts=functools.partial(
            driver_parts.assemble,
            chain=run_chain.RunChain(tmp_path),
            config=config_model.Config.model_validate(
                {
                    "harness": {
                        "verify": {"command": []},
                    }
                }
            ),
            provider=mock.MagicMock(),
        ),
        dispatcher=dispatcher,
        logger=lambda _line: None,
    )
    turn = loop_state.TurnState(number=1, resp=mock.MagicMock(), assistant=mock.MagicMock())
    wf.parts.gate.maybe_adopt(mock.MagicMock(), turn)
    dispatcher.adopt_verify_command.assert_not_called()
    assert wf.parts.gate.command(verify_verdict.VerifyVerdict()) == ()


def test_the_decline_line_prints_when_its_reason_changes(
    tmp_path: pathlib.Path, jail_bin: pathlib.Path
) -> None:
    """A gateless run's commits re-run inference; the same decline was logged after each one."""
    from agent6.config import model as config_model
    from agent6.harness import loop, loop_state

    (jail_bin / "npm").unlink()
    (tmp_path / "package.json").write_text('{"scripts": {"test": "jest"}}', encoding="utf-8")
    lines: list[str] = []
    wf = loop.Harness(
        build_parts=functools.partial(
            driver_parts.assemble,
            chain=run_chain.RunChain(tmp_path),
            config=config_model.Config(),
            provider=mock.MagicMock(),
        ),
        dispatcher=mock.MagicMock(
            last_verification=None,
            verify_withheld=False,
            executable_available=sandbox_paths.program_lookup(
                config_model.Config(), tmp_path
            ).starts,
        ),
        logger=lines.append,
    )
    state = loop_state.LoopState(original_task="t", tool_calls=0)
    for i in (1, 2, 3):
        turn = loop_state.TurnState(number=i, resp=mock.MagicMock(), assistant=mock.MagicMock())
        wf.parts.gate.maybe_adopt(state, turn)
    declined = [line for line in lines if "verify inference declined" in line]
    assert len(declined) == 1, lines
    assert "the sandbox has no `npm`" in declined[0]
    # A project whose runner the jail lacks for another reason gets its own line.
    (tmp_path / "package.json").unlink()
    (jail_bin / "cargo").unlink()
    (tmp_path / "Cargo.toml").write_text('[package]\nname = "x"\n', encoding="utf-8")
    turn = loop_state.TurnState(number=4, resp=mock.MagicMock(), assistant=mock.MagicMock())
    wf.parts.gate.maybe_adopt(state, turn)
    declined = [line for line in lines if "verify inference declined" in line]
    assert len(declined) == 2, lines
    assert "the sandbox has no `cargo`" in declined[1]


def test_prompt_says_nothing_commits_under_commit_per_turn_off(tmp_path: pathlib.Path) -> None:
    """With `[git].commit_per_turn = false` the prompt never promises a commit after a green."""
    repo = _repo(tmp_path)
    cfg = config_model.Config.model_validate(
        {
            "harness": {
                "verify": {"command": ["true"]},
            },
            "git": {"commit_per_turn": False},
        }
    )
    out = prompt_blocks.build_system_prompt(config=cfg, repo=repo, mode="run", skills=None)
    assert "Nothing commits automatically" in out
    assert "The harness commits" not in out and "You own git" not in out


def test_partial_rule_renders_only_where_the_jail_carries_protect_paths(
    tmp_path: pathlib.Path,
) -> None:
    """The placeholder rule renders only when Landlock carves around protect paths.

    An ordinary run under `partial` has none and was told to `apply_edit` placeholders it
    never needed.
    """
    repo = _repo(tmp_path)
    cfg = config_model.Config.model_validate(
        {
            "harness": {
                "verify": {"command": ["true"]},
            }
        }
    )
    plain = prompt_blocks.build_system_prompt(
        config=cfg, repo=repo, mode="run", skills=None, isolation="partial"
    )
    assert "cannot CREATE new" not in plain
    carved = prompt_blocks.build_system_prompt(
        config=cfg, repo=repo, mode="run", skills=None, isolation="partial", protected_paths=True
    )
    assert "cannot CREATE new" in carved


def test_the_dag_block_and_tools_follow_the_curator(tmp_path: pathlib.Path) -> None:
    """A run built without a curator is neither taught nor offered the task tools.

    Every call errored "DAG curator not available", and the block's first instruction was
    unsatisfiable.
    """
    from agent6.harness import toolset

    repo = _repo(tmp_path)
    cfg = config_model.Config.model_validate({"models": {"default": {"decompose": True}}})
    with_dag = prompt_blocks.build_system_prompt(config=cfg, repo=repo, mode="run", skills=None)
    without = prompt_blocks.build_system_prompt(
        config=cfg, repo=repo, mode="run", skills=None, dag_available=False
    )
    assert "<decompose-first>" in with_dag and "add_task" in with_dag
    assert "<decompose-first>" not in without and "add_task" not in without
    names = {
        t.name
        for t in toolset.tool_definitions(
            dispatch.ToolDispatcher(root=tmp_path, config=cfg), mode="run"
        )
    }
    assert not {"add_task", "update_task", "list_tasks"} & names


def test_the_stale_gate_sentence_is_run_mode_only(tmp_path: pathlib.Path) -> None:
    """The verify block names `finish_session`'s stale_gate field in run prompts only."""
    repo = _repo(tmp_path)
    cfg = _cfg(verify=True)
    assert "stale_gate" in prompt_blocks.build_system_prompt(
        config=cfg, repo=repo, mode="run", skills=None
    )
    assert "stale_gate" not in prompt_blocks.build_system_prompt(
        config=cfg, repo=repo, mode="plan", skills=None
    )
    assert "stale_gate" not in prompt_blocks.build_system_prompt(
        config=cfg, repo=repo, mode="ask", skills=None
    )


def test_a_resumes_key_check_precedes_isolation(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A resume runs the fresh run's preflight in the same place, pricing the model too."""
    from agent6.app import resume

    repo = tmp_path / "repo"
    repo.mkdir()
    _git_repo(repo)
    monkeypatch.chdir(repo)
    session_dir = paths.state_dir(repo) / "sessions" / "runs" / "order-AAAA11"
    session_dir.mkdir(parents=True)
    (session_dir / "manifest.json").write_text(
        json.dumps({"version": 0, "session_id": "order-AAAA11", "mode": "run", "user_task": "t"}),
        encoding="utf-8",
    )
    (session_dir / "loop_state.json").write_text(
        json.dumps(
            {
                "version": loop_snapshot.SNAPSHOT_VERSION,
                "observed": None,
                "messages": [],
                "tool_calls": 0,
                "next_turn": 2,
                "root_task_id": None,
                "original_task": "t",
                "verify_command": [],
            }
        ),
        encoding="utf-8",
    )
    effective = layer_data.EffectiveConfig(config=_role_cfg({}), sources={}, layers=())
    seen: list[str] = []

    class _Stop(Exception):  # noqa: N818  # a signal, not an error  # a signal, not an error
        pass

    def _effective(*_a: object, **_k: object) -> layer_data.EffectiveConfig:
        return effective

    def _route(*_a: object, **_k: object) -> bool:
        seen.append("route_preflight")
        return True

    def _isolation(*_a: object, **_k: object) -> str:
        seen.append("select_isolation")
        raise _Stop

    monkeypatch.setattr(layer, "load_effective", _effective)
    monkeypatch.setattr(preflight, "route_preflight", _route)
    monkeypatch.setattr(session_runtime, "select_isolation", _isolation)
    with pytest.raises(_Stop):
        resume.resume_task(
            (), "order-AAAA11", started_at=time.time(), frontend=mock.MagicMock(), force=False
        )
    assert seen == ["route_preflight", "select_isolation"]


@pytest.mark.parametrize("configured", [True, False])
def test_a_gate_withheld_on_resume_is_one_clipped_line(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    configured: bool,
) -> None:
    """A resume under withheld commands reports the gate change once, with the argv clipped.

    One cause was reported up to three times, kilobytes of argv each time.
    """
    from agent6.app import execution, resume

    repo = tmp_path / "repo"
    repo.mkdir()
    _git_repo(repo)
    monkeypatch.chdir(repo)
    gate = ("pytest", "-q", *(f"--deselect=tests/test_{i}.py::test_case" for i in range(40)))
    assert len(" ".join(gate)) > 4 * preflight.GATE_TEXT_WIDTH
    session_dir = paths.state_dir(repo) / "sessions" / "runs" / "withheld-AAAA11"
    session_dir.mkdir(parents=True)
    (session_dir / "manifest.json").write_text(
        json.dumps(
            {
                "version": 0,
                "session_id": "withheld-AAAA11",
                "mode": "run",
                "user_task": "t",
                "harness": {
                    "gate": {
                        "command": list(gate),
                        "source": "configured" if configured else "inferred",
                    }
                },
            }
        ),
        encoding="utf-8",
    )
    (session_dir / "loop_state.json").write_text(
        json.dumps(
            {
                "version": loop_snapshot.SNAPSHOT_VERSION,
                "observed": None,
                "messages": [],
                "tool_calls": 0,
                "next_turn": 2,
                "root_task_id": None,
                "original_task": "t",
                "verify_command": list(gate),
            }
        ),
        encoding="utf-8",
    )
    harness = {"verify": {"command": list(gate)}} if configured else {}
    cfg = _role_cfg({"sandbox": {"run_commands": "deny"}, "harness": harness})
    effective = layer_data.EffectiveConfig(config=cfg, sources={}, layers=())

    def _effective(*_a: object, **_k: object) -> layer_data.EffectiveConfig:
        return effective

    def _full(*_a: object, **_k: object) -> str:
        return "full"

    def _none(*_a: object, **_k: object) -> None:
        return None

    monkeypatch.setattr(layer, "load_effective", _effective)
    monkeypatch.setattr(session_runtime, "select_isolation", _full)
    monkeypatch.setattr(session_setup, "check_provider_keys", _none)
    monkeypatch.setattr(git_read, "verify_git_identity", _none)

    def _execution(
        _cfg: config_model.Config, _layout: object, inputs: execution.ExecutionInputs, **_kw: object
    ) -> execution.ExecutionEnd:
        inputs.gate(_cfg, mock.MagicMock(), lambda _exe: True)
        return execution.ExecutionEnd(0)

    monkeypatch.setattr(execution, "run_execution", _execution)
    rc = resume.resume_task(
        (), "withheld-AAAA11", started_at=time.time(), frontend=mock.MagicMock(), force=False
    )
    assert rc == 0

    err = capsys.readouterr().err
    gate_lines = [ln for ln in err.splitlines() if "verify gate" in ln or "verify command" in ln]
    assert len(gate_lines) == 1, gate_lines
    (line,) = gate_lines
    assert "commands are withheld" in line and "(pytest -q --deselect" in line
    argv_text = line[line.index("(") + 1 : line.rindex("):")]
    assert argv_text.endswith("\u2026") and len(argv_text) == preflight.GATE_TEXT_WIDTH

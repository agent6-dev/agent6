# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""Plan mode: the schema, the dispatcher, the system prompt, the tool filter and the plan output."""

from __future__ import annotations

import functools
import json
import pathlib
import subprocess
import types
from typing import Any, cast
from unittest import mock

import pytest

from agent6 import directive, kinds
from agent6.config import model as config_model
from agent6.config import validation
from agent6.harness import driver_parts, loop_prepare, loop_state, provider_call, run_chain, toolset
from agent6.harness import loop as loopmod
from agent6.harness.prompt import blocks as prompt_blocks
from agent6.harness.tasks import focus as dag_focus
from agent6.providers import provider_types
from agent6.tools import dispatch, mcp_client, results, schema, tool_errors
from agent6.ui.cli import entry, parser
from tests import harness_env, launch_env
from tests.unit import turn_context

_VALID_TOML = """
[agent6]
config_version = 1
[providers.anthropic]
backend = "anthropic"
api_key_env = "ANTHROPIC_API_KEY"
prompt_caching = true
[models.worker]
model = "anthropic/x"
[models.reviewer]
model = "anthropic/x"
[sandbox]
isolation = "auto"
run_commands = "deny"
protect_git = "on"
[git]
dirty_tree = "ask"
branch_per_run = true
[harness]
verify.command = ["true"]
[budget]
max_tokens_fallback = 2000000
"""


def _silent(_msg: str) -> None:
    return None


def _config(tmp_path: pathlib.Path) -> config_model.Config:
    p = tmp_path / "agent6.toml"
    p.write_text(_VALID_TOML, encoding="utf-8")
    return config_model.load_config(p)


# --- schema -------------------------------------------------------------


def test_finish_planning_requires_nonempty_fields() -> None:
    with pytest.raises(ValueError):
        schema.FinishPlanningInput(summary="", plan_markdown="x")
    with pytest.raises(ValueError):
        schema.FinishPlanningInput(summary="x", plan_markdown="")


def test_finish_planning_tool_name() -> None:
    assert schema.FinishPlanningInput.TOOL_NAME == "finish_planning"


def test_finish_planning_fields_are_documented_in_the_schema() -> None:
    # Both fields must carry a description in the emitted JSON schema, so the
    # model disambiguates plan_markdown (the deliverable) from summary at the
    # exact surface it fills -- without it, models dumped the whole plan into
    # `summary` and left a degenerate plan.md.
    props = schema.FinishPlanningInput.model_json_schema()["properties"]
    assert (
        "plan_markdown" in props["plan_markdown"]["description"]
        or "plan.md" in (props["plan_markdown"]["description"])
    )
    assert "NOT the plan" in props["summary"]["description"]


def test_plan_extra_tools_includes_finish_planning_excludes_finish_session() -> None:
    names = {t.TOOL_NAME for t in schema.PLAN_EXTRA_TOOLS}
    assert schema.FinishPlanningInput.TOOL_NAME in names
    assert schema.FinishSessionInput.TOOL_NAME not in names


# --- dispatcher ---------------------------------------------------------


def test_dispatch_finish_planning_returns_ack(tmp_path: pathlib.Path) -> None:
    cfg = _config(tmp_path)
    d = dispatch.ToolDispatcher(root=tmp_path, config=cfg, mode="plan")
    out = d.dispatch(
        "finish_planning",
        {"summary": "looks good", "plan_markdown": "# Plan\n\n## Tasks\n- t1\n"},
    ).to_wire()
    assert out["acknowledged"] is True
    assert out["summary"] == "looks good"
    assert out["plan_bytes"] == len(b"# Plan\n\n## Tasks\n- t1\n")


def test_dispatch_finish_planning_rejects_empty(tmp_path: pathlib.Path) -> None:
    cfg = _config(tmp_path)
    d = dispatch.ToolDispatcher(root=tmp_path, config=cfg, mode="plan")
    with pytest.raises(tool_errors.ToolError, match="summary"):
        d.dispatch("finish_planning", {"summary": "", "plan_markdown": "x"})


def test_dispatch_finish_session_echoes_structured_result(tmp_path: pathlib.Path) -> None:
    cfg = _config(tmp_path)
    d = dispatch.ToolDispatcher(root=tmp_path, config=cfg)
    out = d.dispatch("finish_session", {"summary": "done", "result": {"approved": True}}).to_wire()
    assert out == {"acknowledged": True, "summary": "done", "result": {"approved": True}}


def test_dispatch_finish_session_result_defaults_none(tmp_path: pathlib.Path) -> None:
    cfg = _config(tmp_path)
    d = dispatch.ToolDispatcher(root=tmp_path, config=cfg)
    out = d.dispatch("finish_session", {"summary": "done"}).to_wire()
    assert out == {"acknowledged": True, "summary": "done", "result": None}


# --- system prompt & tool definitions -----------------------------------


def test_build_system_prompt_plan_mode_mentions_plan(tmp_path: pathlib.Path) -> None:
    cfg = _config(tmp_path)
    repo = kinds.RepoSummary(
        root=tmp_path,
        branch="main",
        head_sha="0" * 40,
        file_count=0,
        top_level=(),
        agents_md="",
        recent_log="",
    )
    text = prompt_blocks.build_system_prompt(config=cfg, repo=repo, mode="plan", skills=None)
    assert "PLAN mode" in text or "plan mode" in text.lower()
    command = "run --from"
    assert parser.build_parser().parse_args([*command.split(), "plan-id"]).seed_from == "plan-id"
    assert f"`agent6 {command} ID` gives that file to the new run as its task" in " ".join(
        text.split()
    )


def test_plan_field_names_the_section_filled_before_execution() -> None:
    field = schema.FinishPlanningInput.model_fields["plan_markdown"]
    description = field.description or ""
    assert "fills `## Original task` with the operator's words" in description
    command = "run --from"
    assert f"`agent6 {command}` as its task" in description
    assert parser.build_parser().parse_args([*command.split(), "plan-id"]).seed_from == "plan-id"


def test_system_prompt_file_override_replaces_run_base_keeps_blocks(tmp_path: pathlib.Path) -> None:
    custom = tmp_path / "prompt.txt"
    custom.write_text("<role>CUSTOM WORKER. apply_edit + finish_session.</role>", encoding="utf-8")
    cfg = config_model.Config.model_validate(
        {"harness": {"prompt": {"system_prompt_file": str(custom)}}}
    )
    repo = kinds.RepoSummary(
        root=tmp_path,
        branch="main",
        head_sha="0" * 40,
        file_count=0,
        top_level=(),
        agents_md="",
        recent_log="",
    )
    run, plan = (
        prompt_blocks.build_system_prompt(
            config=cfg,
            repo=repo,
            mode=mode,
            skills=None,
            base=prompt_blocks.read_base_override(cfg, mode),
        )
        for mode in ("run", "plan")
    )
    # override replaces the run base...
    assert "CUSTOM WORKER" in run and "<agent6>" not in run
    # ...but the dynamic blocks (budget, repo-priors) still append
    assert "<budget-awareness>" in run and "<repo-priors>" in run
    # other modes are unaffected (scoped to run)
    assert "CUSTOM WORKER" not in plan


def test_decompose_swaps_dag_rules_block(tmp_path: pathlib.Path) -> None:
    """The role's `decompose` swaps run mode's 'DAG optional' block for 'decompose first'.

    The default keeps the optional block; the sentinel is always filled (never leaks), and only run
    mode is affected.
    """
    repo = kinds.RepoSummary(
        root=tmp_path,
        branch="main",
        head_sha="0" * 40,
        file_count=0,
        top_level=(),
        agents_md="",
        recent_log="",
    )
    off = config_model.Config.model_validate({"models": {"default": {"decompose": False}}})
    on = config_model.Config.model_validate({"models": {"default": {"decompose": True}}})
    run_off = prompt_blocks.build_system_prompt(config=off, repo=repo, mode="run", skills=None)
    run_on = prompt_blocks.build_system_prompt(config=on, repo=repo, mode="run", skills=None)
    assert "__DAG_RULES_BLOCK__" not in run_off and "__DAG_RULES_BLOCK__" not in run_on
    assert "<dag-rules>" in run_off and "<decompose-first>" not in run_off
    assert "<decompose-first>" in run_on and "<dag-rules>" not in run_on
    # The count is the driving role's own.
    models = {"default": {"decompose": True}, "worker": {"task_finish_retries": 1}}
    once = config_model.Config.model_validate({"models": models})
    text = prompt_blocks.build_system_prompt(config=once, repo=repo, mode="run", skills=None)
    assert "task is open: at most once for a subtask you added," in text
    # decompose is a run-mode worker feature: other modes never carry either block
    # or a leaked sentinel.
    for mode in ("plan", "ask", "read_only"):
        text = prompt_blocks.build_system_prompt(config=on, repo=repo, mode=mode, skills=None)
        assert "__DAG_RULES_BLOCK__" not in text and "<decompose-first>" not in text


@pytest.mark.parametrize(
    ("value", "told"),
    [
        ("auto", 'removed value "auto"; set false (the default) or true'),
        ("off", 'replaced value "off"; use false'),
        ("on", 'replaced value "on"; use true'),
    ],
)
def test_decompose_defaults_to_false_and_refuses_the_words_it_took(
    tmp_path: pathlib.Path, value: str, told: str
) -> None:
    """`config fill` wrote two of them as the default, so each refusal says what to write now."""
    path = tmp_path / "config.toml"
    path.write_text(f'[models.default]\ndecompose = "{value}"\n')
    with pytest.raises(validation.ConfigError) as caught:
        config_model.load_config(path)
    assert f"  - models.default.decompose: {told}\n" in f"{caught.value}\n"
    assert config_model.Config().models.effective("worker").decompose is False


def test_the_decompose_key_alone_adds_all_three_hints(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Even the model with a measured gain gets no hints where the key is unset."""
    repo = tmp_path / "repo"
    _init_repo(repo)
    monkeypatch.chdir(repo)
    config = tmp_path / "config.toml"
    replies: list[tuple[str, dict[str, Any]]] = [
        ("add_task", {"title": "Read the file"}),
        ("update_task", {"id": "0002", "status": "passed"}),
        launch_env.FINISH,
    ]
    with launch_env.scripted_provider(replies * 2) as (url, calls):
        base = (
            f'[providers.p]\nbackend = "openai"\nbase_url = "{url}"\nauth_style = "none"\n'
            '[models.default]\nmodel = "p/mistral-small-3.2-24b-instruct"\n'
            '[sandbox]\nisolation = "none"\nrun_commands = "deny"\n'
            '[harness.verify]\ncommand = []\n[review]\nwhen = "never"\n'
        )
        for key in ("[models.worker]\ndecompose = true\n", ""):
            config.write_text(base + key)
            start = len(calls)
            assert entry.main(["--config", str(config), "run", "Inspect x.txt"]) == 0
            first = calls[start]["messages"]
            assert ("<decompose-first>" in first[0]["content"]) == bool(key)
            assert ("Do not edit" in first[1]["content"]) == bool(key)
            if not key:
                assert (
                    '\n\n<harness topic="task">Root task id: `0001`.</harness>'
                    in first[1]["content"]
                )
            focused = next(
                m["content"]
                for m in calls[start + 1]["messages"]
                if m["role"] == "user" and '<harness topic="focus">' in m["content"]
            )
            assert ("add child subtasks under" in focused) == bool(key)
    captured = capsys.readouterr()
    assert "decompose: auto-enabled" not in captured.out + captured.err


@pytest.mark.parametrize(("mode", "decompose"), [("run", False), ("plan", False), ("plan", True)])
def test_opening_dag_notice_only_names_the_root(mode: str, decompose: bool) -> None:
    """Plan mode never inherits the run's decomposition directive."""
    assert dag_focus.initial_dag_hint("0042", mode, decompose) == (
        '\n\n<harness topic="task">Root task id: `0042`.</harness>'
    )


def test_dag_hint_renders_only_where_the_dag_tools_exist() -> None:
    """Even explicit decomposition needs a root and the DAG tools."""
    hint = dag_focus.initial_dag_hint
    rid = "01" + "A" * 24
    run_dec = hint(rid, "run", True)
    assert "<decompose-first>" in run_dec and "Do not edit" in run_dec
    for mode in ("ask", "read_only", "reviewer"):
        assert hint(rid, mode, True) == hint(rid, mode, False) == ""
    for mode in ("run", "plan"):
        assert hint(None, mode, True) == hint(None, mode, False) == ""


def test_system_prompt_file_validator_rejects_missing(tmp_path: pathlib.Path) -> None:
    with pytest.raises(ValueError, match="not a readable file"):
        config_model.Config.model_validate(
            {"harness": {"prompt": {"system_prompt_file": str(tmp_path / "nope.txt")}}}
        )


def testwarn_if_prompt_override_incomplete(
    tmp_path: pathlib.Path, capsys: pytest.CaptureFixture[str]
) -> None:
    from agent6.app import preflight

    good = tmp_path / "good.txt"
    good.write_text("use apply_edit and call finish_session when done", encoding="utf-8")
    bad = tmp_path / "bad.txt"
    bad.write_text("just go do stuff", encoding="utf-8")
    # complete override -> silent
    preflight.warn_if_prompt_override_incomplete(
        config_model.Config.model_validate(
            {"harness": {"prompt": {"system_prompt_file": str(good)}}}
        )
    )
    assert capsys.readouterr().err == ""
    # missing both contracts -> warns about each
    preflight.warn_if_prompt_override_incomplete(
        config_model.Config.model_validate(
            {"harness": {"prompt": {"system_prompt_file": str(bad)}}}
        )
    )
    err = capsys.readouterr().err
    assert "finish_session" in err and "apply_edit/apply_patch" in err
    # no override -> silent
    preflight.warn_if_prompt_override_incomplete(config_model.Config())
    assert capsys.readouterr().err == ""


def test_build_system_prompt_warns_against_git_checkout_revert(tmp_path: pathlib.Path) -> None:
    cfg = _config(tmp_path)
    repo = kinds.RepoSummary(
        root=tmp_path,
        branch="main",
        head_sha="0" * 40,
        file_count=0,
        top_level=(),
        agents_md="",
        recent_log="",
    )
    text = prompt_blocks.build_system_prompt(
        config=cfg, repo=repo, mode="run", skills=None, isolation="full", commands_allowed=True
    )
    assert "git checkout" in text
    assert ".git/" in text
    assert "git show HEAD:path" in text


@pytest.mark.parametrize("mode", ["ask", "plan", "run"])
def test_a_prompt_without_a_level_claims_nothing_that_only_full_makes_true(
    tmp_path: pathlib.Path, mode: kinds.LoopMode
) -> None:
    """No level was selected, so no jail is known to hold the workspace, `.git` or the network."""
    repo = kinds.RepoSummary(
        root=tmp_path,
        branch="main",
        head_sha="0" * 40,
        file_count=0,
        top_level=(),
        agents_md="",
        recent_log="",
    )
    prompt = prompt_blocks.build_system_prompt(
        config=config_model.Config(), repo=repo, mode=mode, skills=None
    )
    text = " ".join(prompt.split())
    assert "workspace read-only" not in text
    assert "`.git/` is read-only" not in text
    assert "no route off this machine" not in text
    assert ("Probes run in the workspace and can write there." in text) is (mode != "run")


def _run_prompt(
    tmp_path: pathlib.Path, cfg: config_model.Config, isolation: kinds.IsolationLevel
) -> str:
    repo = kinds.RepoSummary(
        root=tmp_path,
        branch="main",
        head_sha="0" * 40,
        file_count=0,
        top_level=(),
        agents_md="",
        recent_log="",
    )
    return prompt_blocks.build_system_prompt(
        config=cfg, repo=repo, mode="run", skills=None, isolation=isolation
    )


def test_the_run_prompt_states_no_route_off_the_box_under_the_session_network(
    tmp_path: pathlib.Path,
) -> None:
    """A run on the session network can still install a local package."""
    text = _run_prompt(tmp_path, config_model.Config(), "full")
    assert "- Commands run with no route off this machine." in text
    assert "__NETWORK_RULE__" not in text


def test_the_repository_and_recent_commits_are_a_snapshot(tmp_path: pathlib.Path) -> None:
    text = _run_prompt(tmp_path, config_model.Config(), "full")
    seen = "<repo-priors>\nSeen at the first start and not read again since:\nRepository: branch="
    assert seen in text
    assert "\nRecent commits:\n" in text


def test_the_run_prompt_has_no_network_rule_when_the_run_has_no_commands(
    tmp_path: pathlib.Path,
) -> None:
    """A run with `run_commands = "deny"` has no command to describe."""
    cfg = config_model.Config.model_validate({"sandbox": {"run_commands": "deny"}})
    text = _run_prompt(tmp_path, cfg, "full")
    assert "no route off this machine" not in text
    assert "__NETWORK_RULE__" not in text


def test_the_run_prompt_states_the_listed_network(tmp_path: pathlib.Path) -> None:
    cfg = config_model.Config.model_validate({"sandbox": {"network": "listed"}})
    text = _run_prompt(tmp_path, cfg, "full")
    assert (
        "- Commands reach other machines only over https, and only hosts the\n"
        "  operator allows; a command's result names a refused host.\n"
    ) in text
    assert "no route off this machine" not in text


@pytest.mark.parametrize(
    ("isolation", "network"),
    [("partial", "auto"), ("none", "auto"), ("full", "host")],
)
def test_the_run_prompt_has_no_network_rule_under_the_host_network(
    tmp_path: pathlib.Path, isolation: kinds.IsolationLevel, network: str
) -> None:
    """A run whose commands share the host's network gets no offline claim."""
    cfg = config_model.Config.model_validate({"sandbox": {"network": network}})
    text = _run_prompt(tmp_path, cfg, isolation)
    assert "no route off this machine" not in text
    assert "__NETWORK_RULE__" not in text


def test_metric_help_does_not_make_sampling_depend_on_commits(
    capsys: pytest.CaptureFixture[str],
) -> None:
    with pytest.raises(SystemExit):
        parser.build_parser().parse_args(["run", "--help"])
    help_text = " ".join(capsys.readouterr().out.split())
    assert (
        "--metric SPEC Score this run after each editing turn that did not run the metric:"
        in help_text
    )


def test_build_system_prompt_describes_auto_metric_feedback(tmp_path: pathlib.Path) -> None:
    p = tmp_path / "agent6.toml"
    # `run_commands = "deny"` withholds every command tool, the metric included,
    # and the block describing it goes with the tool.
    p.write_text(
        _VALID_TOML.replace('run_commands = "deny"', 'run_commands = "allow"'),
        encoding="utf-8",
    )
    cfg = config_model.load_config(p)
    repo = kinds.RepoSummary(
        root=tmp_path,
        branch="main",
        head_sha="0" * 40,
        file_count=0,
        top_level=(),
        agents_md="",
        recent_log="",
    )
    text = prompt_blocks.build_system_prompt(
        metric=directive.parse_metric_spec(
            r"minimize 'CYCLES: (\d+)' target 8 -- python3 bench.py"
        ),
        config=cfg,
        repo=repo,
        mode="run",
        skills=None,
    )
    assert "three times" in text and "quarter" in text and "plateau" in text
    assert "target: 8" in text
    assert '<harness topic="metric">' in text
    # A turn whose verify passed samples it too; a turn over a tree already read does not.
    assert (
        "After an editing turn, or one where verify passed, the harness runs it unless\n"
        "the turn called it or its last reading covers the same tree, and reports the\n"
        'latest and best scores in a `<harness topic="metric">` block.\n'
    ) in text
    # Run-mode only: plan/ask do not expose `run_metric_command`, and the
    # auto-metric-after-verify behaviour the block describes is the run loop's.
    for mode in ("plan", "ask"):
        other = prompt_blocks.build_system_prompt(
            metric=directive.parse_metric_spec(
                r"minimize 'CYCLES: (\d+)' target 8 -- python3 bench.py"
            ),
            config=cfg,
            repo=repo,
            mode=mode,
            skills=None,
        )
        assert "<metric-command>" not in other, mode
        assert "run_metric_command" not in other, mode


def test_run_commands_deny_withholds_the_command_tools_and_every_rule_about_them(
    tmp_path: pathlib.Path,
) -> None:
    """`run_commands = "deny"` withholds the command tools and every rule about them.

    One answer per run: the gate does not exist, and the tool list, the verify block, the metric
    block and the auto-commit rule all say so. The metric tool is an extra outside ALL_TOOLS, so the
    offer side must read the policy rather than hand the model a tool with only a refusal behind it
    while the commit rule names a verify the same prompt calls absent.
    """
    p = tmp_path / "agent6.toml"
    p.write_text(
        _VALID_TOML.replace(  # carries run_commands = "deny" and a verify_command
            "[models.worker]\n", '[models.worker]\nverify = "turn"\n'
        ),
        encoding="utf-8",
    )
    cfg = config_model.load_config(p)
    repo = kinds.RepoSummary(
        root=tmp_path,
        branch="main",
        head_sha="0" * 40,
        file_count=0,
        top_level=(),
        agents_md="",
        recent_log="",
    )

    text = prompt_blocks.build_system_prompt(
        metric=directive.parse_metric_spec(r"minimize 'CYCLES: (\d+)' -- python3 bench.py"),
        config=cfg,
        repo=repo,
        mode="run",
        skills=None,
    )
    assert "verify-command>" not in text
    assert "<metric-command>" not in text
    assert "after each passing verify" not in text
    assert "commits each editing turn" in text

    names = {
        t.name for t in toolset.tool_definitions(dispatch.ToolDispatcher(root=tmp_path, config=cfg))
    }
    assert schema.RunMetricInput.TOOL_NAME not in names
    assert schema.RunCommandInput.TOOL_NAME not in names


def test_no_commands_removes_run_command_from_read_only_mode_prompts(
    tmp_path: pathlib.Path,
) -> None:
    """Plan and ask do not advertise probes when run_command is withheld from the tools."""
    cfg = _config(tmp_path)  # run_commands = "deny"
    repo = kinds.RepoSummary(
        root=tmp_path,
        branch="main",
        head_sha="0" * 40,
        file_count=0,
        top_level=(),
        agents_md="",
        recent_log="",
    )
    dispatcher = dispatch.ToolDispatcher(root=tmp_path, config=cfg)
    for mode in ("plan", "ask"):
        prompt = prompt_blocks.build_system_prompt(config=cfg, repo=repo, mode=mode, skills=None)
        names = {tool.name for tool in toolset.tool_definitions(dispatcher, mode=mode)}
        assert "run_command" not in names
        assert "run_command" not in prompt, mode
        assert "probe's writes" not in prompt, mode


@pytest.mark.parametrize("isolation", ["full", "partial"])
def test_read_only_mode_prompts_splice_the_command_note_cleanly(
    tmp_path: pathlib.Path, isolation: kinds.IsolationLevel
) -> None:
    """The read-only mode prompts splice the command note cleanly, over a read-only workspace too.

    Plan's rule block opens on a bullet with no blank line, and ask's prose carries the command note
    as a sentence, not a bullet.
    """
    from agent6.config import model as config_model

    repo = kinds.RepoSummary(
        root=tmp_path,
        branch="main",
        head_sha="0" * 40,
        file_count=0,
        top_level=(),
        agents_md="",
        recent_log="",
    )
    for commands in ("ask", "deny"):
        cfg = config_model.Config.model_validate({"sandbox": {"run_commands": commands}})
        plan = prompt_blocks.build_system_prompt(
            config=cfg, repo=repo, mode="plan", skills=None, isolation=isolation
        )
        rules = plan.split("<tool-use-rules>\n", 1)[1].split("</tool-use-rules>", 1)[0]
        assert rules.startswith("- ") and "\n\n" not in rules, rules
        ask = prompt_blocks.build_system_prompt(
            config=cfg, repo=repo, mode="ask", skills=None, isolation=isolation
        )
        assert "\n- run_command" not in ask
        assert ("not exposed. run_command follows the" in ask) == (commands == "ask")


def test_tool_definitions_plan_mode_filters_edit_tools(tmp_path: pathlib.Path) -> None:
    cfg = _config(tmp_path)
    d = dispatch.ToolDispatcher(root=tmp_path, config=cfg)
    defs = toolset.tool_definitions(d, mode="plan")
    names = {t.name for t in defs}
    assert schema.ApplyEditInput.TOOL_NAME not in names
    assert schema.ApplyPatchInput.TOOL_NAME not in names
    assert schema.FinishSessionInput.TOOL_NAME not in names
    assert schema.FinishPlanningInput.TOOL_NAME in names


def test_tool_definitions_run_mode_includes_edit_tools(tmp_path: pathlib.Path) -> None:
    cfg = _config(tmp_path)
    d = dispatch.ToolDispatcher(root=tmp_path, config=cfg)
    defs = toolset.tool_definitions(d, mode="run")
    names = {t.name for t in defs}
    assert schema.ApplyEditInput.TOOL_NAME in names
    assert schema.ApplyPatchInput.TOOL_NAME in names
    assert schema.FinishSessionInput.TOOL_NAME in names
    assert schema.FinishPlanningInput.TOOL_NAME not in names


def test_tool_definitions_machine_and_agent_modes_are_read_only_finish(
    tmp_path: pathlib.Path,
) -> None:
    # a read-only machine agent state: navigation + finish_session, NO
    # edit/patch/verify/run_command/DAG (the deliverable is a finish_session result).
    p = tmp_path / "agent6.toml"
    p.write_text(_VALID_TOML.replace('run_commands = "deny"', 'run_commands = "allow"'), "utf-8")
    cfg = config_model.load_config(p)
    d = dispatch.ToolDispatcher(root=tmp_path, config=cfg)
    for mode in ("machine", "read_only"):
        names = {t.name for t in toolset.tool_definitions(d, mode=mode)}
        assert schema.ReadFileInput.TOOL_NAME in names, mode
        assert schema.FinishSessionInput.TOOL_NAME in names, mode
        assert schema.ApplyEditInput.TOOL_NAME not in names, mode
        assert schema.ApplyPatchInput.TOOL_NAME not in names, mode
        assert schema.RunCommandInput.TOOL_NAME not in names, mode
        assert schema.DagAddTaskInput.TOOL_NAME not in names, mode
        assert schema.FinishPlanningInput.TOOL_NAME not in names, mode


def test_mcp_tools_are_run_mode_only(tmp_path: pathlib.Path) -> None:
    """MCP tools are arbitrary external capabilities agent6 cannot classify as read-only.

    Appended to the tool list in every mode, or routed by the dispatcher before its mode guards, a
    "read-only" plan/ask (or a machine-authoring loop told not to touch anything) could call a
    mutating filesystem/GitHub MCP tool. Both layers gate on run mode: the list omits them, and the
    dispatcher refuses them.
    """
    cfg = _config(tmp_path)
    fake_mgr = types.SimpleNamespace(
        descriptors=lambda: [
            types.SimpleNamespace(
                qualified_name="mcp__fs__write_file",
                server_name="fs",
                tool_name="write_file",
                description="write a file",
                input_schema={"type": "object"},
            )
        ]
    )

    d_run = dispatch.ToolDispatcher(root=tmp_path, config=cfg)
    d_run._mcp_manager = cast("mcp_client.MCPManager", fake_mgr)
    run_names = {t.name for t in toolset.tool_definitions(d_run, mode="run")}
    assert "mcp__fs__write_file" in run_names

    for mode in ("plan", "ask", "machine", "read_only"):
        d = dispatch.ToolDispatcher(root=tmp_path, config=cfg)
        d._mcp_manager = cast("mcp_client.MCPManager", fake_mgr)
        names = {t.name for t in toolset.tool_definitions(d, mode=mode)}
        assert "mcp__fs__write_file" not in names, mode

    # The dispatcher backstop: a read-only-mode dispatcher refuses mcp__* even
    # if a tool-list regression re-exposed it.
    d_plan = dispatch.ToolDispatcher(root=tmp_path, config=cfg, mode="plan")
    d_plan._mcp_manager = cast("mcp_client.MCPManager", fake_mgr)
    with pytest.raises(tool_errors.ToolError, match="not available in plan mode"):
        d_plan._dispatch_inner("mcp__fs__write_file", {})


def test_build_system_prompt_machine_and_agent_modes(tmp_path: pathlib.Path) -> None:
    cfg = _config(tmp_path)
    repo = kinds.RepoSummary(
        root=tmp_path,
        branch="main",
        head_sha="0" * 40,
        file_count=0,
        top_level=(),
        agents_md="",
        recent_log="",
    )
    agent = prompt_blocks.build_system_prompt(config=cfg, repo=repo, mode="read_only", skills=None)
    assert "state of a state machine" in agent
    assert "run_verify_command" not in agent


def test_tool_definitions_ask_mode_is_read_only_with_commands(tmp_path: pathlib.Path) -> None:
    # ask: read tools + run_command (when the config allows it), but NO edits and
    # NO control tools (no finish_session/finish_planning/DAG) -- it silent-finishes.
    p = tmp_path / "agent6.toml"
    p.write_text(_VALID_TOML.replace('run_commands = "deny"', 'run_commands = "allow"'), "utf-8")
    cfg = config_model.load_config(p)
    d = dispatch.ToolDispatcher(root=tmp_path, config=cfg)
    names = {t.name for t in toolset.tool_definitions(d, mode="ask")}
    assert schema.ReadFileInput.TOOL_NAME in names  # can read
    assert schema.RunCommandInput.TOOL_NAME in names  # can run commands to investigate
    assert schema.ApplyEditInput.TOOL_NAME not in names  # but not edit
    assert schema.ApplyPatchInput.TOOL_NAME not in names
    assert schema.FinishSessionInput.TOOL_NAME not in names
    assert schema.FinishPlanningInput.TOOL_NAME not in names
    assert schema.DagAddTaskInput.TOOL_NAME not in names
    assert "agent6_docs" in names  # self-help is available in ask mode


def test_dispatcher_refuses_mutations_in_ask_mode(tmp_path: pathlib.Path) -> None:
    cfg = _config(tmp_path)
    d = dispatch.ToolDispatcher(root=tmp_path, config=cfg, mode="ask")
    with pytest.raises(tool_errors.ToolError, match="ask mode"):
        d.dispatch(
            "apply_edit",
            {"path": "f.py", "edits": [{"kind": "create", "old_string": "", "new_string": "x\n"}]},
        )
    with pytest.raises(tool_errors.ToolError, match="ask mode"):
        d.dispatch("apply_patch", {"patch": "--- a\n+++ b\n"})


# --- Harness plan-mode validation --------------------------------------


def _wf(
    root: pathlib.Path | None = None,
    *,
    ref: str | None = None,
    fallback_parent: str | None = None,
    branch: str | None = None,
    per_turn: bool = True,
    base_sha: str = "",
    **kw: Any,
) -> loopmod.Harness:
    defaults: dict[str, Any] = {
        "chain": run_chain.RunChain(
            root or pathlib.Path("/tmp"),
            ref=ref,
            branch=branch,
            fallback_parent=fallback_parent,
            per_turn=per_turn,
            base_sha=base_sha,
        ),
        "config": mock.MagicMock(
            models=turn_context.role_models(),
            harness=mock.MagicMock(
                standing_patience=-1,
                **turn_context.GUARD_DEFAULTS,
                verify=mock.MagicMock(command=(), at_start=True, retries=2),
                prompt=mock.MagicMock(system_prompt_file=""),
            ),
        ),
        "provider": mock.MagicMock(),
        "dispatcher": mock.MagicMock(
            last_verification=None,
            execution_id="execution",
            verify_withheld=False,
        ),
        "logger": _silent,
        "call": provider_call.CallSettings(retry_delay_s=0.01),
    }
    defaults.update(kw)
    return harness_env.build(**defaults)


def test_workflow_plan_mode_without_output_path_raises() -> None:
    wf = _wf(mode="plan", plan_output_path=None)
    with pytest.raises(ValueError, match="plan_output_path"):
        wf.run("anything")


# --- plan.md on disk is the source the planner reads --------------------


_STALE_PLAN = "# Plan: X\n\n## Open questions\n> **Q:** which store?\n> **A:**\n"
_ANSWERED_PLAN = "# Plan: X\n\n## Open questions\n> **Q:** which store?\n> **A:** postgres\n"


def _init_repo(repo: pathlib.Path) -> None:
    repo.mkdir()
    subprocess.run(["git", "init", "-q", "-b", "main"], cwd=repo, check=True)
    subprocess.run(["git", "config", "user.email", "t@example.com"], cwd=repo, check=True)
    subprocess.run(["git", "config", "user.name", "t"], cwd=repo, check=True)
    (repo / "x.txt").write_text("hi\n", encoding="utf-8")
    subprocess.run(["git", "add", "x.txt"], cwd=repo, check=True)
    subprocess.run(["git", "commit", "-q", "-m", "init"], cwd=repo, check=True)


def _tool_use(
    name: str, args: dict[str, Any], tu_id: str = "tu1"
) -> provider_types.ProviderResponse:
    block = {"type": "tool_use", "id": tu_id, "name": name, "input": args}
    return provider_types.ProviderResponse(
        text="",
        tool_uses=({"id": tu_id, "name": name, "input": args},),
        stop_reason="tool_use",
        input_tokens=1,
        output_tokens=1,
        cache_read_tokens=0,
        cache_write_tokens=0,
        raw={"content": [block]},
    )


def _plan_wf(
    repo: pathlib.Path, provider: Any, plan_path: pathlib.Path, state_path: pathlib.Path
) -> loopmod.Harness:
    return loopmod.Harness(
        build_parts=functools.partial(
            driver_parts.assemble,
            chain=run_chain.RunChain(repo),
            config=mock.MagicMock(
                budget=types.SimpleNamespace(max_usd=10.0, max_tokens_fallback=2_000_000),
                models=turn_context.role_models(),
                harness=mock.MagicMock(
                    standing_patience=-1,
                    **turn_context.GUARD_DEFAULTS,
                    verify=mock.MagicMock(command=(), at_start=True, retries=2),
                    prompt=mock.MagicMock(system_prompt_file="", decompose=False),
                ),
            ),
            provider=provider,
            call=provider_call.CallSettings(retry_count=0, retry_delay_s=0.0),
        ),
        dispatcher=mock.MagicMock(
            execution_id="execution",
            last_verification=None,
            dispatch=mock.MagicMock(return_value=results.RawResult({"acknowledged": True})),
        ),
        logger=_silent,
        max_turns=5,
        mode="plan",
        plan_output_path=plan_path,
        resume_state_path=state_path,
    )


def test_an_operator_edit_to_plan_md_survives_the_next_finish_planning(
    tmp_path: pathlib.Path,
) -> None:
    """An operator edit to plan.md survives the next finish_planning.

    `agent6 plan edit` writes plan.md, then `agent6 resume --steer` continues the planner; plan.md
    on disk is the plan and the conversation holds only a copy, so the resumed planner is shown the
    file, not its snapshot.
    """
    repo = tmp_path / "repo"
    _init_repo(repo)
    plan_path, state_path = tmp_path / "plan.md", tmp_path / "loop_state.json"

    first = mock.MagicMock()
    first.call.return_value = _tool_use(
        "finish_planning", {"summary": "s", "plan_markdown": _STALE_PLAN}
    )
    _plan_wf(repo, first, plan_path, state_path).run("plan it")
    assert plan_path.read_text(encoding="utf-8") == _STALE_PLAN

    plan_path.write_text(_ANSWERED_PLAN, encoding="utf-8")  # agent6 plan edit

    class Planner:
        """A planner shown the current plan.md carries its answers forward."""

        def __init__(self) -> None:
            self.seen = ""

        def call(self, **kwargs: Any) -> provider_types.ProviderResponse:
            self.seen = json.dumps(kwargs["messages"])
            plan = _ANSWERED_PLAN if "postgres" in self.seen else _STALE_PLAN
            return _tool_use("finish_planning", {"summary": "s", "plan_markdown": plan})

    planner = Planner()
    _plan_wf(repo, planner, plan_path, state_path).resume()

    assert "postgres" in planner.seen  # the harness put the file in front of it
    assert plan_path.read_text(encoding="utf-8") == _ANSWERED_PLAN  # the edit survived


def test_an_unchanged_plan_md_is_not_injected_twice(tmp_path: pathlib.Path) -> None:
    """Re-read every turn, inject only on change.

    An untouched plan.md costs tokens once, not once per turn.
    """
    repo = tmp_path / "repo"
    _init_repo(repo)
    plan_path, state_path = tmp_path / "plan.md", tmp_path / "loop_state.json"

    first = mock.MagicMock()
    first.call.return_value = _tool_use(
        "finish_planning", {"summary": "s", "plan_markdown": _STALE_PLAN}
    )
    _plan_wf(repo, first, plan_path, state_path).run("plan it")

    resumed = mock.MagicMock()
    resumed.call.side_effect = [
        _tool_use("read_file", {"path": "x.txt"}, tu_id="t1"),
        _tool_use("read_file", {"path": "x.txt"}, tu_id="t2"),
        _tool_use("finish_planning", {"summary": "s", "plan_markdown": _STALE_PLAN}, tu_id="t3"),
    ]
    _plan_wf(repo, resumed, plan_path, state_path).resume()

    final = json.dumps(resumed.call.call_args_list[-1].kwargs["messages"])
    assert final.count("which store?") == 2  # the finish_planning arg, plus ONE injection


def test_an_unreadable_plan_parks_the_execution(tmp_path: pathlib.Path) -> None:
    """An unreadable plan parks the execution.

    Continuing on the planner's own copy burns budget on direction the operator may have superseded;
    the execution ends with the remedy instead.
    """
    from agent6.harness import loop_snapshot

    plan = tmp_path / "plan.md"
    plan.write_text("# Plan\n", encoding="utf-8")
    plan.chmod(0o000)
    try:
        wf = loopmod.Harness(
            build_parts=functools.partial(
                driver_parts.assemble,
                chain=run_chain.RunChain(tmp_path),
                config=mock.MagicMock(),
                provider=mock.MagicMock(),
            ),
            dispatcher=mock.MagicMock(
                last_verification=None, execution_id="execution", verify_withheld=False
            ),
            mode="plan",
            plan_output_path=plan,
            logger=lambda _m: None,
        )
        got = loop_prepare.maybe_inject_plan(
            wf, mock.MagicMock(), loop_state.LoopState(original_task="t", tool_calls=4), turn=3
        )
    finally:
        plan.chmod(0o600)
    assert isinstance(got, loop_snapshot.SessionResult)
    assert got.reason == "plan_unreadable" and got.completed is False
    assert "plan.md unreadable" in got.summary
    assert "agent6 resume" in got.summary  # the remedy is in hand
    assert got.turns == 3 and got.tool_calls == 4

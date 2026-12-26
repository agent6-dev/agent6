# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""`agent6 prompt show` assembles the real system prompt for the current repo."""

from __future__ import annotations

import json
import os
import pathlib
import subprocess

import pytest

from agent6 import paths
from agent6.ui.cli import entry, prompt_cmds
from tests import launch_env


def _git_repo(tmp_path: pathlib.Path) -> pathlib.Path:
    p = tmp_path / "repo"
    p.mkdir()
    (p / "f.py").write_text("x = 1\n", encoding="utf-8")
    (p / "AGENTS.md").write_text("# conventions\n- be terse here\n", encoding="utf-8")
    env = {
        "GIT_AUTHOR_NAME": "t",
        "GIT_AUTHOR_EMAIL": "t@e",
        "GIT_COMMITTER_NAME": "t",
        "GIT_COMMITTER_EMAIL": "t@e",
        "PATH": os.environ.get("PATH", ""),
    }
    subprocess.run(["git", "init", "-q"], cwd=p, check=True)
    subprocess.run(["git", "add", "-A"], cwd=p, check=True)
    subprocess.run(["git", "commit", "-qm", "init"], cwd=p, env=env, check=True)
    return p


def _isolate(tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, repo: pathlib.Path) -> None:
    monkeypatch.chdir(repo)
    # isolate from the developer's real global config / state
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "cfg"))
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "state"))


def test_prompt_show_run_mode_injects_agents_md(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    repo = _git_repo(tmp_path)
    _isolate(tmp_path, monkeypatch, repo)
    rc = prompt_cmds._cmd_prompt_show((), mode="run")
    out = capsys.readouterr().out
    assert rc == 0
    # The run-mode base and the per-repo summary block.
    assert "<agent6>" in out and "<repo-priors>" in out
    # the repo's AGENTS.md is injected verbatim into the prompt
    assert "be terse here" in out


def test_prompt_show_leaves_mcp_tools_pending(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Configured MCP servers remain undiscovered in the offline preview."""
    repo = _git_repo(tmp_path)
    _isolate(tmp_path, monkeypatch, repo)
    config = tmp_path / "mcp.toml"
    config.write_text(
        '[mcp]\nenabled = true\n[mcp.servers.preview]\ncommand = ["nonexistent-mcp"]\n',
        encoding="utf-8",
    )
    assert prompt_cmds._cmd_prompt_show((config,), mode="run", as_json=True) == 0
    exchange = json.loads(capsys.readouterr().out)
    assert exchange["mcp_tools_pending"] is True
    assert not any(t["name"].startswith("mcp__") for t in exchange["tools"])
    assert prompt_cmds._cmd_prompt_show((config,), mode="run") == 0
    assert "discovered at run start" in capsys.readouterr().out


def test_prompt_show_plan_mode_differs(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    repo = _git_repo(tmp_path)
    _isolate(tmp_path, monkeypatch, repo)
    rc = prompt_cmds._cmd_prompt_show((), mode="plan")
    out = capsys.readouterr().out
    assert rc == 0 and "PLAN mode" in out


@pytest.mark.parametrize(
    ("setting", "offered"),
    [("", True), ("harness.parallel.tool = false", False), ("harness.parallel.tool = true", True)],
)
def test_prompt_show_matches_a_fresh_runs_child_offers_with_commands_denied(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    setting: str,
    offered: bool,
) -> None:
    """The preview shows the child tools the first request carries, without any command tools."""
    _isolate(tmp_path, monkeypatch, _git_repo(tmp_path))
    with launch_env.scripted_provider() as (url, calls):
        config = tmp_path / "config.toml"
        config.write_text(
            f"{setting}\n"
            f'[providers.p]\nbackend = "openai"\nbase_url = "{url}"\n'
            '[models.default]\nmodel = "p/test"\n'
            '[sandbox]\nisolation = "none"\nrun_commands = "deny"\n'
            '[harness.verify]\ncommand = []\n[review]\nwhen = "never"\n',
            encoding="utf-8",
        )
        argv = ["--config", str(config)]
        assert entry.cli_main([*argv, "prompt", "show", "--mode", "run", "--json"]) == 0
        preview = {t["name"]: t for t in json.loads(capsys.readouterr().out)["tools"]}
        assert entry.cli_main([*argv, "run", "Report the available tools."]) == 0

    actual = {t["function"]["name"]: t["function"] for t in calls[0]["tools"]}
    children = {"parallel", "steer_child", "read_background", "stop_background"}
    relevant = children | {"run_command", "run_verify_command", "run_metric_command", "merge_child"}
    assert actual.keys() & relevant == (children if offered else set())
    assert preview.keys() & relevant == actual.keys() & relevant
    for name in actual.keys() & children:
        assert preview[name]["description"] == actual[name]["description"]
        assert preview[name]["input_schema"] == actual[name]["parameters"]
    start = capsys.readouterr()
    if offered:
        assert "harness.parallel.tool=" not in start.out + start.err
    else:
        assert "harness.parallel.tool=False" in start.out + start.err


def test_prompt_show_reads_no_decisions_file(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """An older agent6 kept the operator's answers in two places: both files stay, unread."""
    repo = _git_repo(tmp_path)
    _isolate(tmp_path, monkeypatch, repo)
    assert prompt_cmds._cmd_prompt_show((), mode="run") == 0
    plain = capsys.readouterr().out
    state = paths.state_dir(repo)
    old = {state / "decisions.md": "modal", state / "memory" / "DECISIONS.md": "inline"}
    for path, answer in old.items():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(f"- 2026-01-01 00:00Z [s] Q: Which?\n  A: {answer}\n", encoding="utf-8")
    assert prompt_cmds._cmd_prompt_show((), mode="run") == 0
    assert capsys.readouterr().out == plain
    assert all(answer in path.read_text(encoding="utf-8") for path, answer in old.items())


def test_prompt_show_includes_recorded_memories(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """`prompt show` includes the recorded memories.

    It claims to print what the worker receives, so it passes the memories (and skills) the run loop
    injects; an operator checking whether a recorded memory would reach future runs must not see
    '(empty index)' while the real prompt carries it.
    """
    from agent6.context import memory

    repo = _git_repo(tmp_path)
    _isolate(tmp_path, monkeypatch, repo)
    state = paths.state_dir(repo)
    state.mkdir(parents=True, exist_ok=True)
    memory.add(state, "facts", "the deploy script needs sudo")

    assert prompt_cmds._cmd_prompt_show((), mode="run") == 0
    out = capsys.readouterr().out
    assert "the deploy script needs sudo" in out


def test_prompt_show_prints_the_tools_and_the_first_message(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """The system prompt is half of what the model receives.

    The tool definitions travel in the API's `tools` field and the task rides a first-message
    header; the system prompt alone shows no run_command guidance, so an operator reading it judges
    the model blind. `prompt show` prints all three, and `--json` the same as one object, with the
    tool list this config actually exposes.
    """
    repo = _git_repo(tmp_path)
    _isolate(tmp_path, monkeypatch, repo)
    assert prompt_cmds._cmd_prompt_show((), mode="run") == 0
    out = capsys.readouterr().out
    assert "=== tools (" in out and "--- run_command" in out and "--- finish_session" in out
    assert "=== first user message ===" in out and "`finish_session` requests the run end" in out

    assert prompt_cmds._cmd_prompt_show((), mode="ask", as_json=True) == 0
    exchange = json.loads(capsys.readouterr().out)
    names = [t["name"] for t in exchange["tools"]]
    assert "read_file" in names and "agent6_docs" in names
    assert "apply_edit" not in names and "finish_session" not in names  # ask has no edit/finish
    assert set(exchange) == {"mode", "system", "tools", "first_message", "mcp_tools_pending"}
    assert all("input_schema" in t and "description" in t for t in exchange["tools"])


@pytest.mark.usefixtures("jail_bin")
def test_prompt_show_infers_the_gate_a_run_would_infer(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """`prompt show` infers the gate a run would infer.

    A run infers its gate before assembling the prompt, and the gate decides the `<verify-command>`
    block, the commit rule and whether `run_verify_command` is offered; skipping it prints "this run
    has no verify command" for every repo whose gate is inferred.
    """
    repo = _git_repo(tmp_path)
    (repo / "AGENTS.md").write_text(
        "# agents\n\nbe terse here\n\n## Verify command\n\n```bash\npytest -q\n```\n",
        encoding="utf-8",
    )
    _isolate(tmp_path, monkeypatch, repo)

    assert prompt_cmds._cmd_prompt_show((), mode="run") == 0

    out = capsys.readouterr().out
    assert "pytest -q" in out
    assert "no verify command" not in out
    assert "run_verify_command" in out


def test_a_withheld_tool_gets_no_block_and_no_offer(tmp_path: pathlib.Path) -> None:
    """A withheld tool gets no block and no offer.

    `run_commands = "deny"` withholds every command tool. A metric with no operator setting
    can only error. A prompt block for an absent tool is one the model cannot act on, and the
    metric tool must not be offered while `run_verify_command` is hidden.
    """
    import tempfile

    from agent6.config import model as config_model
    from agent6.harness import toolset
    from agent6.harness.prompt import preview as prompt_preview
    from agent6.tools import dispatch

    withheld = config_model.Config.model_validate(
        {
            "sandbox": {"run_commands": "deny"},
            "harness": {
                "verify": {"command": ["pytest", "-q"]},
            },
        }
    )
    exchange = prompt_preview.model_exchange_for(withheld, tmp_path, "run", state_dir=tmp_path)
    assert "<verify-command>" not in exchange.system
    assert "<metric-command>" not in exchange.system
    assert "<no-verify-command>" in exchange.system

    with tempfile.TemporaryDirectory() as td:
        plain = dispatch.ToolDispatcher(root=pathlib.Path(td), config=config_model.Config())
        names = [t.name for t in toolset.tool_definitions(plain, mode="run")]
    assert "run_metric_command" not in names, "offered with no operator setting"


def test_plan_mode_does_not_name_a_gate_it_says_is_absent(tmp_path: pathlib.Path) -> None:
    """Plan mode does not name a gate it says is absent.

    One plan prompt must not carry both "run_verify_command runs the operator's gate" and
    "`run_verify_command` is not available", forty lines apart.
    """
    from agent6.config import model as config_model
    from agent6.harness.prompt import preview as prompt_preview

    gateless = prompt_preview.model_exchange_for(
        config_model.Config(), tmp_path, "plan", state_dir=tmp_path
    ).system
    assert "<no-verify-command>" in gateless
    assert "run_verify_command runs the operator's gate" not in gateless

    gated = prompt_preview.model_exchange_for(
        config_model.Config.model_validate(
            {
                "harness": {
                    "verify": {"command": ["pytest", "-q"]},
                }
            }
        ),
        tmp_path,
        "plan",
        state_dir=tmp_path,
    ).system
    assert "run_verify_command runs the operator's gate" in gated


def test_the_preview_reads_the_override_file_and_the_git_link_that_a_start_reads(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The renderer reads no file, so a preview that left one out would show another prompt."""
    from agent6.config import model as config_model
    from agent6.harness.prompt import preview as prompt_preview
    from agent6.prompts import loop

    def shown(_config: config_model.Config) -> str:
        return "partial"

    repo, linked = _git_repo(tmp_path), tmp_path / "linked"
    subprocess.run(["git", "worktree", "add", "-q", "--detach", linked], cwd=repo, check=True)
    monkeypatch.setattr(prompt_preview, "_shown_isolation", shown)
    assert loop.GIT_PROTECT_RULE not in prompt_preview.system_prompt_for(
        config_model.Config(), repo
    )
    assert loop.GIT_PROTECT_RULE in prompt_preview.system_prompt_for(config_model.Config(), linked)

    base = tmp_path / "base.txt"
    base.write_text("MY BASE\n")
    override = config_model.Config.model_validate(
        {"harness": {"prompt": {"system_prompt_file": str(base)}}}
    )
    assert prompt_preview.system_prompt_for(override, repo).startswith("MY BASE\n")
    assert "MY BASE" not in prompt_preview.system_prompt_for(override, repo, "plan")


@pytest.mark.parametrize(("level", "listed"), [("full", True), ("partial", False), (None, False)])
def test_the_preview_lists_fetch_only_where_a_start_here_gives_commands_no_network(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, level: str | None, listed: bool
) -> None:
    """The preview's dispatcher named no level and read `full`: `fetch` at `partial` too."""
    from agent6.config import model as config_model
    from agent6.harness.prompt import preview as prompt_preview
    from agent6.tools import policy as tools_policy

    def selected(_requested: str) -> str | None:
        return level

    monkeypatch.setattr(tools_policy, "startup_isolation", selected)
    exchange = prompt_preview.model_exchange_for(config_model.Config(), tmp_path, "run")
    assert ("fetch" in {tool.name for tool in exchange.tools}) is listed

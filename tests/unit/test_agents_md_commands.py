# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""The verify and setup commands come from the nearest AGENTS.md in the git-root-to-cwd chain."""

from __future__ import annotations

import pathlib
import subprocess

import pytest

from agent6.app import confine, worktree_setup
from agent6.app import reporter as app_reporter
from agent6.config import layer
from agent6.config import model as config_model
from agent6.harness.prompt import repo_context
from agent6.sandbox import tool_paths
from agent6.tools import verify_infer
from agent6.ui.cli import check_cmds
from agent6.viewmodel import config_view


def _layout(tmp_path: pathlib.Path) -> pathlib.Path:
    """Write a root stating both commands, a package overriding them and one that does not."""
    repo = tmp_path / "repo"
    for folder in ("packages/api", "packages/web"):
        (repo / folder).mkdir(parents=True)
    (repo / "AGENTS.md").write_text(
        "Verify: make root-check\n\n## Setup command\n\n```sh\nmake root-setup\n```\n",
        encoding="utf-8",
    )
    (repo / "packages/AGENTS.md").write_text("Packages share one lockfile.\n", encoding="utf-8")
    (repo / "packages/api/AGENTS.md").write_text(
        "## Verify command\n\n```sh\nmake api-check\n```\n\n"
        "## Setup command\n\n```sh\nmake api-setup\n```\n",
        encoding="utf-8",
    )
    (repo / "packages/web/AGENTS.md").write_text("Web uses tabs.\n", encoding="utf-8")
    subprocess.run(["git", "init", "-q"], cwd=repo, check=True)
    return repo


def _resolves(_exe: str, search_path: str = "") -> bool:
    """Resolve every program, as a jail with the project's tools would."""
    return True


def _infer(start: pathlib.Path) -> verify_infer.InferredVerify:
    chain = repo_context.agents_md_chain(start)
    return verify_infer.infer_verify_command(start, chain, available=_resolves)


def test_verify_comes_from_the_nearest_file_that_states_one(tmp_path: pathlib.Path) -> None:
    """A package's own section wins; a package without one takes its nearest ancestor's."""
    repo = _layout(tmp_path)

    api, web = _infer(repo / "packages/api"), _infer(repo / "packages/web")

    assert (api.argv, api.source) == (("make", "api-check"), "packages/api/AGENTS.md")
    assert (web.argv, web.source) == (("make", "root-check"), "AGENTS.md")


@pytest.mark.parametrize(
    ("start", "command", "name"),
    [
        ("packages/api", "make api-setup", "packages/api/AGENTS.md"),
        ("packages/web", "make root-setup", "AGENTS.md"),
    ],
)
def test_setup_comes_from_the_nearest_file_and_the_note_names_it(
    tmp_path: pathlib.Path, start: str, command: str, name: str
) -> None:
    """A worktree gets the nearest setup command, and the note names its file."""
    repo = _layout(tmp_path)
    lines: list[str] = []
    reporter = app_reporter.Reporter(out=lines.append, err=lines.append)

    cfg = worktree_setup.read_if_unset(config_model.Config(), repo / start, reporter=reporter)

    assert cfg.git.worktree.setup_command == tuple(command.split())
    assert lines[0].startswith(f"[agent6] setup_command not set; read from {name}: {command}")


def test_the_inference_model_reads_every_file_in_the_chain(tmp_path: pathlib.Path) -> None:
    """With no stated command, the model tier sees each file of the chain with its path."""
    repo = _layout(tmp_path)
    (repo / "AGENTS.md").write_text("Run the checks before committing.\n", encoding="utf-8")
    contexts: list[str] = []

    def model(context: str) -> str:
        contexts.append(context)
        return "[]"

    start = repo / "packages/web"
    verify_infer.infer_verify_command(
        start, repo_context.agents_md_chain(start), available=_resolves, llm_call=model
    )

    (context,) = contexts
    assert '<AGENTS.md path="AGENTS.md">\nRun the checks' in context
    assert '<AGENTS.md path="packages/AGENTS.md">\nPackages share' in context
    assert '<AGENTS.md path="packages/web/AGENTS.md">\nWeb uses tabs.' in context


def test_the_inference_prompt_says_the_nearest_stating_file_wins() -> None:
    """The model tier is told which of several AGENTS.md files that state a command wins."""
    prompt = verify_infer.VERIFY_INFER_SYSTEM_PROMPT
    assert "the one nearest the working directory that states a command wins" in prompt


def test_check_verify_names_the_file_the_command_came_from(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`agent6 check verify` in a package names that package's AGENTS.md."""
    repo = _layout(tmp_path)
    monkeypatch.chdir(repo / "packages/api")
    monkeypatch.setattr(tool_paths, "jail_resolves", _resolves)

    (check,) = check_cmds._doctor_check_verify(config_model.Config())

    assert check.detail.startswith(
        "unset; a run here infers make api-check from packages/api/AGENTS.md"
    )


def test_config_show_names_the_file_an_auto_command_comes_from(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`config show` printed a bare `"auto"` for the commands a run reads from AGENTS.md."""
    start = _layout(tmp_path) / "packages/api"
    monkeypatch.setattr(tool_paths, "jail_resolves", _resolves)
    eff = layer.load_effective(start)
    resolved = confine.resolved_config_values(eff.config, start)
    keys = ["harness.verify.command", "git.worktree.setup_command"]

    detail = config_view.render_key_detail(eff, keys, resolved=resolved)
    table = config_view.render_show(eff, resolved=resolved)

    assert '    uses:    ["make", "api-check"] from packages/api/AGENTS.md\n' in detail
    assert '    uses:    ["make", "api-setup"] from packages/api/AGENTS.md\n' in detail
    assert '"auto"  (["make", "api-check"])' in table
    assert '"auto"  (["make", "api-setup"])' in table

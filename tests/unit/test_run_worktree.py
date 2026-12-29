# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""`agent6 run --worktree`: the run works in its own linked worktree, the checkout untouched.

Driven through `cli_main` with a scripted provider over a real git repository, so the
worktree, the manifest, the chain and the sessions verbs are the real ones.
"""

from __future__ import annotations

import contextlib
import io
import json
import os
import pathlib
import shlex
import subprocess
import time
from collections.abc import Callable
from typing import Any
from unittest import mock

import pytest

from agent6 import budget as agent6_budget
from agent6 import child_records, errors, kinds, paths
from agent6.app import (
    fork_worktrees,
    preflight,
    role_providers,
    worktree_setup,
    worktrees,
)
from agent6.app import reporter as app_reporter
from agent6.app import run as run_lifecycle
from agent6.app.parallel import child_runtime
from agent6.app.session import runtime as session_runtime
from agent6.config import layer
from agent6.config import model as config_model
from agent6.harness.parallel import repo as child_repo
from agent6.providers import provider_types
from agent6.sessions import ipc_steer, layout, lock
from agent6.sessions import manifest as sessions_manifest
from agent6.tools import dispatch
from agent6.ui.cli import entry as cli_entry
from agent6.ui.cli import parallel as parallel_cmd
from agent6.ui.cli import run as cli_run
from agent6.vcs.git import ref_read, tree_read, worktree_ops
from agent6.viewmodel import listing
from tests import child_env, launch_env

pytestmark = pytest.mark.usefixtures("linked_worktrees")


@pytest.fixture(autouse=True)
def _no_controlling_terminal(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Run as CI does, with no controlling terminal: `remove` without `--yes` asks on one."""
    monkeypatch.setattr("agent6.portable.has_controlling_tty", lambda: False)


_CONFIG = """
[sandbox]
isolation = "none"
run_commands = "deny"

[models.default]
model = "p/m"

[models.worker]
model = "p/m"

[providers.p]
backend = "openai"
base_url = "http://127.0.0.1:1"
api_key_env = "PROBE_KEY"

[review]
when = "never"
"""


class _Scripted:
    """One canned ProviderResponse per call; the last repeats."""

    def __init__(self, script: list[tuple[dict[str, Any], ...]]) -> None:
        self.script = script
        self.calls = 0

    def call(self, **_kw: Any) -> provider_types.ProviderResponse:
        tools = self.script[min(self.calls, len(self.script) - 1)]
        self.calls += 1
        return provider_types.ProviderResponse(
            text="",
            tool_uses=tools,
            stop_reason="tool_use",
            input_tokens=10,
            output_tokens=5,
            cache_read_tokens=0,
            cache_write_tokens=0,
            raw={"content": list(tools)},
        )


def _edit(path: str, content: str) -> tuple[dict[str, Any], ...]:
    return (
        {
            "type": "tool_use",
            "id": "e1",
            "name": "apply_edit",
            "input": {"path": path, "old_string": "", "new_string": content, "kind": "overwrite"},
        },
    )


_FINISH: tuple[dict[str, Any], ...] = (
    {"type": "tool_use", "id": "t1", "name": "finish_session", "input": {"summary": "done"}},
)


def _script(monkeypatch: pytest.MonkeyPatch, *turns: tuple[dict[str, Any], ...]) -> _Scripted:
    prov = _Scripted([*turns, _FINISH])

    def _factory(*_a: Any, **_k: Any) -> _Scripted:
        return prov

    monkeypatch.setattr(role_providers, "build_role_provider", _factory)
    return prov


def _git(repo: pathlib.Path, *args: str) -> str:
    return subprocess.run(
        ["git", *args], cwd=repo, check=True, capture_output=True, text=True
    ).stdout


def _child_snapshot(
    repo: pathlib.Path,
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    gate_source: sessions_manifest.GateSource = "",
) -> pathlib.Path:
    """Make this process child 1 of a group over `repo`, started on a real config snapshot."""
    effective = layer.load_effective(repo)
    spec = child_records.ChildSpec(
        number=1, session_id="fan-l1", worktree=tmp_path / "children" / "child-1", settings=None
    )
    snapshot = worktrees.write_child_config(
        effective.config,
        spec,
        explicit_leaves=effective.explicit_leaves,
        into=spec.worktree.parent / "launch",
    )
    launch_env.mark_child(
        monkeypatch,
        snapshot.parent,
        config=snapshot,
        settings=effective.config.role_settings("worker"),
        gate_source=gate_source,
        record_state=paths.state_dir(repo),
        checkout=repo,
    )
    return snapshot


def _repo(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, *, config: str = _CONFIG
) -> pathlib.Path:
    """A committed repo, the process cwd, holding the operator's uncommitted work."""
    cfg_home = tmp_path / "cfg"
    (cfg_home / "agent6").mkdir(parents=True)
    (cfg_home / "agent6" / "config.toml").write_text(config, encoding="utf-8")
    monkeypatch.setenv("XDG_CONFIG_HOME", str(cfg_home))
    monkeypatch.setenv("PROBE_KEY", "sk-probe")
    monkeypatch.delenv("AGENT6_DETACHED_AWAY", raising=False)
    repo = tmp_path / "repo"
    repo.mkdir()
    _git(repo, "init", "-q", "-b", "main")
    (repo / "a.py").write_text("x = 1\n", encoding="utf-8")
    _git(repo, "add", "a.py")
    _git(repo, "commit", "-q", "-m", "seed")
    (repo / "a.py").write_text("x = 2  # the operator's edit\n", encoding="utf-8")
    (repo / "notes.md").write_text("mine\n", encoding="utf-8")
    monkeypatch.chdir(repo)
    return repo


def _checkout_facts(repo: pathlib.Path) -> tuple[str, str, str, str]:
    """HEAD, the branch, the status and the stash list: what a run must not move."""
    return (
        _git(repo, "rev-parse", "HEAD"),
        _git(repo, "branch", "--show-current"),
        _git(repo, "status", "--porcelain"),
        _git(repo, "stash", "list"),
    )


def _worktrees(repo: pathlib.Path) -> list[str]:
    listed = _git(repo, "worktree", "list", "--porcelain").splitlines()
    return [line.removeprefix("worktree ") for line in listed if line.startswith("worktree ")]


def _run_dir(repo: pathlib.Path, session_id: str) -> pathlib.Path:
    return paths.state_dir(repo) / "sessions" / "runs" / session_id


def _nothing_was_created(repo: pathlib.Path, session_id: str) -> bool:
    return _worktrees(repo) == [str(repo)] and not _run_dir(repo, session_id).exists()


def test_the_run_works_in_its_own_worktree_and_the_checkout_stays_as_it_was(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """`run --worktree` edits and commits in a linked worktree at HEAD, never in the checkout.

    The checkout's uncommitted edit raises no dirty-tree question, is not stashed and is not
    carried; the isolation preflight and the tool set get the worktree and its recorded git dir,
    as a resumed fork's do.
    """
    repo = _repo(tmp_path, monkeypatch)
    before = _checkout_facts(repo)
    seen: dict[str, Any] = {}
    real_isolation, real_tools = (
        session_runtime.select_isolation,
        session_runtime.build_session_tools,
    )

    def _isolation(cfg: Any, **kw: Any) -> Any:
        seen["isolation"] = (kw["cwd"], kw["worktree_git_dir"])
        return real_isolation(cfg, **kw)

    def _tools(cfg: Any, **kw: Any) -> Any:
        seen["tools"] = (kw["cwd"], kw["worktree_git_dir"])
        return real_tools(cfg, **kw)

    monkeypatch.setattr(session_runtime, "select_isolation", _isolation)
    monkeypatch.setattr(session_runtime, "build_session_tools", _tools)
    _script(monkeypatch, _edit("new.txt", "made by the run\n"))

    assert (
        cli_entry.cli_main(["run", "--worktree", "--session-id", "wt-AAAA01", "add new.txt"]) == 0
    )
    out, err = capsys.readouterr()

    manifest = sessions_manifest.read_manifest(_run_dir(repo, "wt-AAAA01"))
    worktree = manifest.worktree
    assert worktree is not None and worktree.name == "wt-AAAA01"
    assert worktree.is_relative_to(paths.cache_dir() / "worktrees")
    assert manifest.worktree_git_dir == (repo / ".git").resolve()
    assert manifest.base_branch == "main" and manifest.base_sha == before[0].strip()
    assert seen["isolation"] == (worktree, manifest.worktree_git_dir)
    assert seen["tools"] == (worktree, manifest.worktree_git_dir)

    assert (worktree / "new.txt").read_text(encoding="utf-8") == "made by the run\n"
    assert (worktree / "a.py").read_text(encoding="utf-8") == "x = 1\n"
    assert not (worktree / "notes.md").exists()
    tip = ref_read.chain_tip(repo, ref_read.chain_ref_for("wt-AAAA01"))
    assert tip is not None
    assert tree_read.tree_diff_paths(repo, manifest.base_sha, tip) == ["new.txt"]

    assert _checkout_facts(repo) == before
    assert not (repo / "new.txt").exists()
    assert (repo / "a.py").read_text(encoding="utf-8") == "x = 2  # the operator's edit\n"

    assert f"working in the worktree {worktree}" in err
    assert "agent6 sessions merge wt-AAAA01" in out


def test_resume_from_the_checkout_continues_in_the_worktree(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """`agent6 resume <id>` typed in the checkout drives the run's worktree, not the checkout."""
    repo = _repo(tmp_path, monkeypatch)
    _script(monkeypatch, _edit("new.txt", "one\n"))
    assert (
        cli_entry.cli_main(["run", "--worktree", "--session-id", "wt-RESU01", "add new.txt"]) == 0
    )
    before = _checkout_facts(repo)
    worktree = sessions_manifest.read_manifest(_run_dir(repo, "wt-RESU01")).worktree
    assert worktree is not None

    capsys.readouterr()
    _script(monkeypatch, _edit("more.txt", "two\n"))
    assert cli_entry.cli_main(["resume", "wt-RESU01", "--steer", "add more.txt"]) == 0
    assert f"working in the worktree {worktree}" in capsys.readouterr().err

    assert pathlib.Path.cwd() == repo
    assert (worktree / "more.txt").read_text(encoding="utf-8") == "two\n"
    assert not (repo / "more.txt").exists()
    assert _checkout_facts(repo) == before
    tip = ref_read.chain_tip(repo, ref_read.chain_ref_for("wt-RESU01"))
    assert tip is not None
    assert tree_read.tree_diff_paths(repo, before[0].strip(), tip) == ["more.txt", "new.txt"]


@pytest.mark.parametrize("forked", [False, True], ids=["worktree-run", "fork"])
def test_resume_stash_restore_command_targets_the_sessions_worktree(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    forked: bool,
) -> None:
    """A worktree stash's restore command works from the origin without switching branches."""
    config = (
        _CONFIG
        + '\n[git]\ndirty_tree = "stash"\n\n[git.worktree]\nbase_dir = '
        + json.dumps(str(tmp_path / "worktrees with spaces"))
        + "\n"
    )
    repo = _repo(tmp_path, monkeypatch, config=config)
    session_id = "wt-STAS01"
    _script(monkeypatch, _edit("new.txt", "one\n"))
    if forked:
        assert cli_entry.cli_main(["run", "--worktree", "--session-id", "wt-STAS00", "task"]) == 0
        _script(monkeypatch, _edit("fork.txt", "fork work\n"))
        assert (
            cli_entry.cli_main(["fork", "wt-STAS00", "--session-id", session_id, "--steer", "task"])
            == 0
        )
    else:
        assert cli_entry.cli_main(["run", "--worktree", "--session-id", session_id, "task"]) == 0
    worktree = sessions_manifest.read_manifest(_run_dir(repo, session_id)).worktree
    assert worktree is not None
    before = _checkout_facts(repo)[:3]
    worktree_head = _git(worktree, "rev-parse", "HEAD")
    (worktree / "a.py").write_text("x = 3  # worktree draft\n", encoding="utf-8")
    capsys.readouterr()
    _script(monkeypatch, _edit("more.txt", "two\n"))

    assert cli_entry.cli_main(["resume", session_id, "--steer", "add more.txt"]) == 0

    err = capsys.readouterr().err
    entry = ref_read.find_stash(repo, worktree_ops.auto_stash_message(session_id))
    assert entry is not None
    restore = next(
        line.partition("restore them with: ")[2]
        for line in err.splitlines()
        if "restore them with: " in line
    )
    assert shlex.split(restore) == ["git", "-C", str(worktree), "stash", "apply", entry.sha]
    assert (worktree / "a.py").read_text(encoding="utf-8") == "x = 1\n"

    subprocess.run(shlex.split(restore), cwd=repo, check=True, capture_output=True)
    assert (worktree / "a.py").read_text(encoding="utf-8") == "x = 3  # worktree draft\n"
    assert (worktree / "more.txt").read_text(encoding="utf-8") == "two\n"
    assert _checkout_facts(repo)[:3] == before
    assert _git(worktree, "rev-parse", "HEAD") == worktree_head
    assert _git(worktree, "branch", "--show-current") == ""


def test_resume_auto_stash_pop_keeps_the_run_branch_checked_out_in_its_worktree(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Auto-restore stays in the worktree even when the run branch is checked out there."""
    repo = _repo(
        tmp_path,
        monkeypatch,
        config=_CONFIG + '\n[git]\ndirty_tree = "stash"\nauto_stash_pop = true\n',
    )
    session_id = "wt-STAS02"
    _script(monkeypatch, _edit("new.txt", "one\n"))
    assert cli_entry.cli_main(["run", "--worktree", "--session-id", session_id, "task"]) == 0
    worktree = sessions_manifest.read_manifest(_run_dir(repo, session_id)).worktree
    assert worktree is not None
    _git(worktree, "add", "new.txt")
    _git(worktree, "switch", "agent6/wt-STAS02")
    before = _checkout_facts(repo)[:3]
    (worktree / "a.py").write_text("x = 3  # worktree draft\n", encoding="utf-8")
    capsys.readouterr()
    _script(monkeypatch, _edit("more.txt", "two\n"))

    assert cli_entry.cli_main(["resume", session_id, "--steer", "add more.txt"]) == 0

    assert (worktree / "a.py").read_text(encoding="utf-8") == "x = 3  # worktree draft\n"
    assert (worktree / "more.txt").read_text(encoding="utf-8") == "two\n"
    assert _git(worktree, "branch", "--show-current").strip() == "agent6/wt-STAS02"
    assert _checkout_facts(repo)[:3] == before
    assert ref_read.find_stash(repo, worktree_ops.auto_stash_message(session_id)) is None
    assert f"restored your pre-run changes in the worktree {worktree}" in capsys.readouterr().err


def test_prune_removes_the_worktree_after_its_work_merges(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """`sessions merge <id>` merges a worktree run into the checkout's branch; prune then sweeps it.

    Before the merge prune keeps the worktree and says why.
    """
    repo = _repo(tmp_path, monkeypatch)
    _script(monkeypatch, _edit("new.txt", "made by the run\n"))
    assert (
        cli_entry.cli_main(["run", "--worktree", "--session-id", "wt-MERG01", "add new.txt"]) == 0
    )
    worktree = sessions_manifest.read_manifest(_run_dir(repo, "wt-MERG01")).worktree
    assert worktree is not None
    capsys.readouterr()

    assert cli_entry.cli_main(["sessions", "prune"]) == 0
    assert "kept wt-MERG01's worktree (unmerged)" in capsys.readouterr().out
    assert worktree.is_dir()

    assert cli_entry.cli_main(["sessions", "merge", "wt-MERG01"]) == 0
    capsys.readouterr()
    assert _git(repo, "show", "main:new.txt") == "made by the run\n"
    assert (repo / "a.py").read_text(encoding="utf-8") == "x = 2  # the operator's edit\n"

    assert cli_entry.cli_main(["sessions", "prune"]) == 0
    assert "removed wt-MERG01's worktree (merged)" in capsys.readouterr().out
    assert not worktree.exists()
    assert _worktrees(repo) == [str(repo)]


def test_a_worktree_run_resumed_after_its_merge_shows_only_its_unmerged_work(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capfd: pytest.CaptureFixture[str]
) -> None:
    """A worktree run resumed after its merge diffs, lists and merges the same new work.

    The worktree's HEAD never holds the target's merge commit, so the run kept the base it started
    on: `sessions diff` and `sessions commits` showed both executions while the next merge
    included only the second.
    """
    repo = _repo(tmp_path, monkeypatch)
    _script(monkeypatch, _edit("one.txt", "1\n"))
    assert (
        cli_entry.cli_main(["run", "--worktree", "--session-id", "wt-RESUME", "add one.txt"]) == 0
    )
    chain = ref_read.chain_ref_for("wt-RESUME")
    first_tip = ref_read.chain_tip(repo, chain)
    assert first_tip is not None
    assert cli_entry.cli_main(["sessions", "merge", "wt-RESUME"]) == 0
    merged_tip = _git(repo, "rev-parse", "main").strip()

    _script(monkeypatch, _edit("two.txt", "2\n"))
    assert cli_entry.cli_main(["resume", "wt-RESUME", "--steer", "add two.txt"]) == 0
    assert "earlier work was merged into main" in capfd.readouterr().err

    manifest = sessions_manifest.read_manifest(_run_dir(repo, "wt-RESUME"))
    assert manifest.base_sha == first_tip and manifest.base_branch == "main"
    assert cli_entry.cli_main(["sessions", "diff", "wt-RESUME", "--stat"]) == 0
    shown = capfd.readouterr().out
    assert "two.txt" in shown and "one.txt" not in shown
    assert cli_entry.cli_main(["sessions", "commits", "wt-RESUME"]) == 0
    listed = capfd.readouterr().out
    assert listed.strip() and first_tip[:12] not in listed
    assert cli_entry.cli_main(["sessions", "merge", "wt-RESUME"]) == 0
    assert _git(repo, "diff", "--name-only", merged_tip, "main").split() == ["two.txt"]


def test_remove_removes_the_worktree_with_the_record(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """`sessions remove <id>` takes an unmerged worktree run's worktree with its history."""
    repo = _repo(tmp_path, monkeypatch)
    _script(monkeypatch, _edit("new.txt", "made by the run\n"))
    assert (
        cli_entry.cli_main(["run", "--worktree", "--session-id", "wt-GONE01", "add new.txt"]) == 0
    )
    worktree = sessions_manifest.read_manifest(_run_dir(repo, "wt-GONE01")).worktree
    assert worktree is not None
    capsys.readouterr()

    assert cli_entry.cli_main(["sessions", "remove", "wt-GONE01"]) == 0
    assert "its worktree" in capsys.readouterr().out
    assert not worktree.exists()
    assert _nothing_was_created(repo, "wt-GONE01")


def test_prune_typed_in_a_worktree_removes_it_and_finishes_the_sweep(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Prune ran its git in the worktree it had just removed, and crashed mid-sweep."""
    repo = _repo(tmp_path, monkeypatch)
    _script(monkeypatch)
    assert (
        cli_entry.cli_main(["run", "--worktree", "--session-id", "wt-IDLE01", "look around"]) == 0
    )
    _script(monkeypatch, _edit("new.txt", "made by the run\n"))
    assert (
        cli_entry.cli_main(["run", "--worktree", "--session-id", "wt-HERE01", "add new.txt"]) == 0
    )
    assert cli_entry.cli_main(["sessions", "merge", "wt-HERE01"]) == 0
    here = sessions_manifest.read_manifest(_run_dir(repo, "wt-HERE01")).worktree
    idle = sessions_manifest.read_manifest(_run_dir(repo, "wt-IDLE01")).worktree
    assert here is not None and idle is not None
    # The sweep takes the cwd's worktree first, so the other one is judged after it is gone.
    assert list(fork_worktrees.worktree_owners(paths.state_dir(repo))) == [here, idle]
    capsys.readouterr()
    monkeypatch.chdir(here)

    assert cli_entry.cli_main(["sessions", "prune"]) == 0
    out, err = capsys.readouterr()
    assert "removed wt-HERE01's worktree (merged)" in out
    assert "removed wt-IDLE01's worktree (committed nothing)" in out
    assert "kept agent6/wt-HERE01 (squash-merged into main" in out
    assert "deleted 0; kept 1 (1 merged, 0 unmerged)" in out
    assert f"this shell's directory is gone; cd {repo}" in err
    assert _worktrees(repo) == [str(repo)]


def test_remove_typed_in_the_worktree_removes_the_chain_ref_too(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Rm removed the record and the worktree, then crashed before the chain ref."""
    repo = _repo(tmp_path, monkeypatch)
    _script(monkeypatch, _edit("new.txt", "made by the run\n"))
    assert (
        cli_entry.cli_main(["run", "--worktree", "--session-id", "wt-SELF01", "add new.txt"]) == 0
    )
    worktree = sessions_manifest.read_manifest(_run_dir(repo, "wt-SELF01")).worktree
    assert worktree is not None
    capsys.readouterr()
    monkeypatch.chdir(worktree)

    assert cli_entry.cli_main(["sessions", "remove", "wt-SELF01"]) == 0
    out, err = capsys.readouterr()
    assert "removed wt-SELF01, its worktree and its chain ref" in out
    assert f"this shell's directory is gone; cd {repo}" in err
    assert ref_read.chain_tip(repo, ref_read.chain_ref_for("wt-SELF01")) is None
    assert _nothing_was_created(repo, "wt-SELF01")


def test_a_budget_stopped_child_continues_with_the_fork_command_its_record_names(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """The fork command a capped child's record names continues it after its clone is removed."""
    repo = _repo(tmp_path, monkeypatch)

    class CappedProvider:
        def __init__(self, tracker: agent6_budget.BudgetTracker) -> None:
            self.tracker = tracker

        def call(self, **_kw: Any) -> provider_types.ProviderResponse:
            self.tracker.check()
            self.tracker.record(
                route=kinds.ModelRoute("m", "m"),
                input_tokens=10,
                output_tokens=5,
                cache_read_tokens=0,
                cache_write_tokens=0,
            )
            return _Scripted([_edit("child.txt", "work\n")]).call()

    def provider(*_a: Any, budget: agent6_budget.BudgetTracker, **_kw: Any) -> CappedProvider:
        return CappedProvider(budget)

    monkeypatch.setattr(role_providers, "build_role_provider", provider)
    cfg = layer.load_effective(repo).config
    state = paths.state_dir(repo)
    child = child_records.ChildSpec(
        number=1,
        session_id="capped-fan-l1",
        worktree=tmp_path / "children" / "child-1",
        settings=None,
    )

    def spawn(spec: child_records.ChildSpec, task: str) -> child_records.Launched:
        child_repo.clone_worktree(repo, spec.worktree)
        output, errors = io.StringIO(), io.StringIO()
        with (
            monkeypatch.context() as patch,
            contextlib.redirect_stdout(output),
            contextlib.redirect_stderr(errors),
        ):
            patch.chdir(spec.worktree)
            # Cleanup reads the receipt from the group's launch directory, as after a real launch.
            private = layout.launch_dir(state, "capped-fan")
            snapshot = worktrees.write_child_config(
                cfg, spec, explicit_leaves=frozenset(), into=private
            )
            launch_env.mark_child(
                patch,
                snapshot.parent,
                config=snapshot,
                settings=spec.settings or cfg.role_settings("worker"),
                parent="capped-fan",
                group="capped-fan",
                number=spec.number,
                record_state=state,
                checkout=spec.worktree,
            )
            argv = ["run", "--config", str(snapshot), "--session-id", spec.session_id]
            assert cli_entry.cli_main([*argv, "--max-tokens-fallback", "1", task]) == 3, (
                output.getvalue() + errors.getvalue()
            )
        session_dir = state / "sessions" / "runs" / spec.session_id
        return child_records.Launched(spec, session_dir, f"agent6/{spec.session_id}")

    result = child_runtime.run_child_to_completion(
        child,
        "task",
        cfg=cfg,
        explicit_leaves=frozenset(),
        origin=repo,
        record_state=state,
        group="capped-fan",
        parent="capped-fan",
        runtime=parallel_cmd.child_runtime(),
        spawner=spawn,
        poll_interval_s=0.01,
        workspace=child_env.workspace_unopened(child, state),
    )
    assert result.end.status == "failed" and "budget exhausted" in result.end.error
    assert not child.worktree.exists()
    capsys.readouterr()
    assert cli_entry.cli_main(["sessions", "show", "capped-fan-l1"]) == 0
    assert "`agent6 fork capped-fan-l1" in capsys.readouterr().out
    _script(monkeypatch, _FINISH)
    command = ["fork", "capped-fan-l1", "--session-id", "continued"]
    assert cli_entry.cli_main([*command, "--max-tokens-fallback", "100"]) == 0
    manifest = sessions_manifest.read_manifest(_run_dir(repo, "continued"))
    assert manifest.forked_from_session_id == "capped-fan-l1"
    assert manifest.worktree is not None and manifest.worktree.is_dir()
    assert listing.summarize_session_dir(_run_dir(repo, "continued")).status == "finished"


def test_a_worktree_run_starts_while_another_run_drives_the_checkout(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """The checkout's one-writer lock is another checkout's: a worktree run never parks on it."""
    repo = _repo(tmp_path, monkeypatch)
    held = lock.acquire_repo_writer(paths.state_dir(repo), repo, "other-run")
    assert held is not None
    try:
        _script(monkeypatch, _edit("new.txt", "made by the run\n"))
        assert (
            cli_entry.cli_main(["run", "--worktree", "--session-id", "wt-BUSY01", "add new.txt"])
            == 0
        )
    finally:
        lock.release_single_writer(held)
    assert "PARKED" not in capsys.readouterr().err
    assert ref_read.chain_tip(repo, ref_read.chain_ref_for("wt-BUSY01")) is not None


def test_a_repository_with_no_commit_refuses(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """There is no commit to add a worktree at, and the refusal names the fix."""
    _repo(tmp_path, monkeypatch)
    unborn = tmp_path / "unborn"
    unborn.mkdir()
    _git(unborn, "init", "-q", "-b", "main")
    monkeypatch.chdir(unborn)

    assert cli_entry.cli_main(["run", "--worktree", "--session-id", "wt-UNBN01", "task"]) == 2
    err = capsys.readouterr().err
    assert "REFUSING: --worktree starts from HEAD's commit" in err
    assert 'git add -- FILE... && git commit -m "initial commit"' in err
    assert _nothing_was_created(unborn, "wt-UNBN01")


def test_outside_a_git_repository_refuses(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """The git wall every run hits comes first and names `git init`."""
    _repo(tmp_path, monkeypatch)
    plain = tmp_path / "plain"
    plain.mkdir()
    monkeypatch.chdir(plain)

    assert cli_entry.cli_main(["run", "--worktree", "task"]) == 2
    err = capsys.readouterr().err
    assert "is not a git repository" in err and "git init" in err


def test_parallel_is_a_run_that_takes_a_worktree_and_an_id(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`run --parallel` reaches the run lifecycle with its opening, its worktree and its id."""
    from agent6 import directive
    from agent6.app import run as app_run

    _repo(tmp_path, monkeypatch)
    seen: dict[str, Any] = {}

    def run_task(_cfg: object, task: str, **kwargs: Any) -> int:
        seen.update(kwargs, task=task)
        return 0

    monkeypatch.setattr(app_run, "run_task", run_task)

    argv = ["run", "--worktree", "--session-id", "myid", "--parallel", "2", "task"]
    assert cli_entry.cli_main(argv) == 0

    assert seen["opening"] == directive.Segment(task="task", spec="2")
    assert (seen["worktree"], seen["session_id"], seen["task"]) == (True, "myid", "task")


def test_model_controlled_git_refuses_where_the_jail_confines_the_git_dir(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Under a confining isolation the repository git dir is read-only to the model's commands.

    The refusal comes after the isolation is resolved, so the worktree it added is removed.
    """
    model_git = _CONFIG.replace(
        'run_commands = "deny"', 'run_commands = "deny"\nprotect_git = "off"'
    )
    repo = _repo(tmp_path, monkeypatch, config=model_git + '\n[git]\ncontrol = "model"\n')
    added: list[pathlib.Path] = []

    def _full(_cfg: Any, **kw: Any) -> Any:
        added.append(kw["cwd"])
        return "full"

    monkeypatch.setattr(session_runtime, "select_isolation", _full)

    assert cli_entry.cli_main(["run", "--worktree", "--session-id", "wt-MODL01", "task"]) == 2
    err = capsys.readouterr().err
    assert "REFUSING: --worktree runs in a linked worktree" in err
    assert "sandbox.isolation = 'full'" in err and '[git].control = "model"' in err
    assert "agent6 config set --repo git.control agent6" in err and "without --worktree" in err
    assert added and not added[0].exists()
    assert _nothing_was_created(repo, "wt-MODL01")


def test_model_controlled_git_runs_in_a_worktree_where_nothing_confines_it(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """With `sandbox.isolation = "none"` the model can commit in the worktree: no refusal."""
    model_git = _CONFIG.replace(
        'run_commands = "deny"', 'run_commands = "deny"\nprotect_git = "off"'
    )
    _repo(tmp_path, monkeypatch, config=model_git + '\n[git]\ncontrol = "model"\n')
    _script(monkeypatch, _edit("new.txt", "made by the run\n"))

    assert (
        cli_entry.cli_main(["run", "--worktree", "--session-id", "wt-MODL02", "add new.txt"]) == 0
    )
    err = capsys.readouterr().err
    assert "REFUSING" not in err and "working in the worktree" in err


def test_a_failed_worktree_add_leaves_nothing_behind(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """A worktree git refuses to add ends the start: no session dir, no worktree record."""
    repo = _repo(tmp_path, monkeypatch)

    def _fail(_repo: pathlib.Path, _dest: pathlib.Path, _sha: str) -> None:
        raise errors.GitError("fatal: could not create the worktree")

    monkeypatch.setattr(worktree_ops, "add_worktree", _fail)

    assert cli_entry.cli_main(["run", "--worktree", "--session-id", "wt-FAIL01", "task"]) == 1
    err = capsys.readouterr().err
    assert "could not add the run's worktree" in err and "could not create the worktree" in err
    assert _nothing_was_created(repo, "wt-FAIL01")


def test_a_refusal_after_the_worktree_was_added_removes_it(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """The isolation preflight runs on the added worktree; its refusal takes the worktree back."""
    repo = _repo(tmp_path, monkeypatch)
    added: list[pathlib.Path] = []

    def _refuse(_cfg: Any, **kw: Any) -> Any:
        added.append(kw["cwd"])
        assert (kw["cwd"] / ".git").is_file(), "the preflight sees the real worktree"
        raise preflight.SessionRefusedError(2)

    monkeypatch.setattr(session_runtime, "select_isolation", _refuse)

    assert cli_entry.cli_main(["run", "--worktree", "--session-id", "wt-REFU01", "task"]) == 2
    assert "working in the worktree" not in capsys.readouterr().err
    assert added and not added[0].exists()
    assert _nothing_was_created(repo, "wt-REFU01")


def test_an_interrupt_at_the_isolation_question_removes_the_worktree(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """No manifest names the worktree yet, so a Ctrl-C there would strand it past every sweep."""
    repo = _repo(tmp_path, monkeypatch)

    def _interrupt(_cfg: Any, **_kw: Any) -> Any:
        raise KeyboardInterrupt

    monkeypatch.setattr(session_runtime, "select_isolation", _interrupt)

    with pytest.raises(KeyboardInterrupt):
        run_lifecycle.run_task(
            layer.load_effective(repo, ()).config,
            "task",
            frontend=cli_run.session_frontend(),
            started_at=time.time(),
            session_id="wt-INTR01",
            worktree=True,
        )
    capsys.readouterr()
    assert _nothing_was_created(repo, "wt-INTR01")


def test_a_missing_provider_key_refuses_before_any_worktree(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """A route that cannot run refuses with no worktree and no session dir."""
    keyed = _CONFIG.replace('backend = "openai"', 'backend = "anthropic"')
    repo = _repo(tmp_path, monkeypatch, config=keyed)
    monkeypatch.delenv("PROBE_KEY")

    assert cli_entry.cli_main(["run", "--worktree", "--session-id", "wt-NKEY01", "task"]) == 2
    assert "no API key for [providers.p]" in capsys.readouterr().err
    assert _nothing_was_created(repo, "wt-NKEY01")


@pytest.mark.parametrize("start", [["run", "--worktree"], ["run"], ["plan"]])
def test_from_a_subdirectory_refuses(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    start: list[str],
) -> None:
    """A start below the top of a repository refuses before anything is created."""
    repo = _repo(tmp_path, monkeypatch)
    (repo / "sub").mkdir()
    monkeypatch.chdir(repo / "sub")

    assert cli_entry.cli_main([*start, "--session-id", "wt-SUBD01", "task"]) == 2
    assert capsys.readouterr().err == (
        "REFUSING: agent6 starts at the repository's top level, and this is a subdirectory of"
        f" {repo.resolve()}. Run it from there.\n"
    )
    assert _nothing_was_created(repo, "wt-SUBD01")
    assert not (repo / "sub" / ".git").exists()


def test_a_base_inside_the_checkout_stays_out_of_its_git(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A worktree under the checkout showed in its `git status`, and a run's commit took it in.

    The base goes into the repository's own exclude file; the project's `.gitignore` is not
    written.
    """
    repo = _repo(tmp_path, monkeypatch, config=_CONFIG + '\n[git.worktree]\nbase_dir = "wt"\n')
    before = _checkout_facts(repo)
    _script(monkeypatch, _edit("new.txt", "made by the run\n"))

    assert (
        cli_entry.cli_main(["run", "--worktree", "--session-id", "wt-RELW01", "add new.txt"]) == 0
    )

    worktree = sessions_manifest.read_manifest(_run_dir(repo, "wt-RELW01")).worktree
    assert worktree is not None and worktree.is_relative_to(repo / "wt")
    assert _checkout_facts(repo) == before
    assert "/wt/" in (repo / ".git/info/exclude").read_text(encoding="utf-8").splitlines()
    assert not (repo / ".gitignore").exists()


def test_a_base_a_gitignore_rule_un_ignores_refuses_before_any_worktree(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """A `.gitignore` rule outranks the exclude file: the worktree would be committed."""
    repo = _repo(tmp_path, monkeypatch, config=_CONFIG + '\n[git.worktree]\nbase_dir = "wt"\n')
    (repo / ".gitignore").write_text("!/wt/\n!/wt/**\n", encoding="utf-8")
    _git(repo, "add", ".gitignore")
    _git(repo, "commit", "-qm", "un-ignore wt")

    assert cli_entry.cli_main(["run", "--worktree", "--session-id", "wt-UNIG01", "task"]) == 2
    err = capsys.readouterr().err
    assert "un-ignores it" in err and "[git.worktree].base_dir" in err
    assert _nothing_was_created(repo, "wt-UNIG01")


def test_prune_removes_the_worktree_of_a_run_that_committed_nothing(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """With no commit there is no merge to stamp, so prune would keep the empty worktree forever."""
    repo = _repo(tmp_path, monkeypatch)
    _script(monkeypatch)
    assert (
        cli_entry.cli_main(["run", "--worktree", "--session-id", "wt-NOOP01", "look around"]) == 0
    )
    assert ref_read.chain_tip(repo, ref_read.chain_ref_for("wt-NOOP01")) is None
    assert len(_worktrees(repo)) == 2
    capsys.readouterr()

    assert cli_entry.cli_main(["sessions", "prune"]) == 0
    assert "removed wt-NOOP01's worktree (committed nothing)" in capsys.readouterr().out
    assert _worktrees(repo) == [str(repo)]


def test_prune_keeps_a_worktree_git_cannot_read_and_says_why(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """The sweep read the worktree's whole status for its HEAD, and git's failure stopped prune.

    A filter marked required in the repository's own config, which agent6 does not run,
    fails every read of the edited file's content; HEAD and the branch read without it.
    """
    repo = _repo(tmp_path, monkeypatch)
    _script(monkeypatch)
    assert (
        cli_entry.cli_main(["run", "--worktree", "--session-id", "wt-FILT01", "look around"]) == 0
    )
    worktree = pathlib.Path(_worktrees(repo)[1])
    with (repo / ".git" / "config").open("a", encoding="utf-8") as config:
        config.write('[filter "x"]\n\tclean = cat\n\trequired = true\n')
    (worktree / ".gitattributes").write_text("a.py filter=x\n", encoding="utf-8")
    (worktree / "a.py").write_text("x = 3\n", encoding="utf-8")  # same size: read through x
    capsys.readouterr()

    assert cli_entry.cli_main(["sessions", "prune"]) == 0
    out = capsys.readouterr().out
    assert "kept wt-FILT01's worktree (may hold work git could not read: " in out
    assert "filter 'x' is marked required" in out
    assert (worktree / "a.py").read_text(encoding="utf-8") == "x = 3\n"


@pytest.mark.parametrize("git_control", ["agent6", "model"])
def test_prune_worktree_uses_head_and_counts_worktrees(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    git_control: str,
) -> None:
    """A branch keeps its worktree until its commit reaches the base, under either control."""
    repo = _repo(tmp_path, monkeypatch)
    _script(monkeypatch)
    sid = "wt-MODL01"
    assert cli_entry.cli_main(["run", "--worktree", "--session-id", sid, "look around"]) == 0
    # Historical model-owned worktrees remain prunable even though new runs refuse them.
    manifest_path = _run_dir(repo, sid) / "manifest.json"
    data = json.loads(manifest_path.read_text())
    data["git_control"] = git_control
    manifest_path.write_text(json.dumps(data))
    worktree = sessions_manifest.read_manifest(_run_dir(repo, sid)).worktree
    assert worktree is not None
    _git(worktree, "switch", "-c", sid)
    (worktree / "model.txt").write_text("committed by the model\n")
    _git(worktree, "add", "model.txt")
    _git(worktree, "commit", "-m", "model work")
    assert ref_read.chain_tip(repo, ref_read.chain_ref_for(sid)) is None
    capsys.readouterr()

    assert cli_entry.cli_main(["sessions", "prune"]) == 0
    out = capsys.readouterr().out
    assert f"kept {sid}'s worktree (1 unmerged commit on {sid})" in out
    assert "worktrees: removed 0, kept 1" in out
    assert worktree.exists()

    _git(repo, "merge", "--ff-only", sid)
    assert cli_entry.cli_main(["sessions", "prune"]) == 0
    out = capsys.readouterr().out
    assert f"removed {sid}'s worktree (merged)" in out
    assert "worktrees: removed 1, kept 0" in out
    assert not worktree.exists()


def test_uncommitted_edits_are_named_in_the_worktree_and_survive_prune(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """With `commit_per_turn = false`, "the working tree" in the footer would name the checkout."""
    repo = _repo(tmp_path, monkeypatch, config=_CONFIG + "\n[git]\ncommit_per_turn = false\n")
    _script(monkeypatch, _edit("new.txt", "made by the run\n"))
    assert (
        cli_entry.cli_main(["run", "--worktree", "--session-id", "wt-NOCM01", "add new.txt"]) == 0
    )
    worktree = sessions_manifest.read_manifest(_run_dir(repo, "wt-NOCM01")).worktree
    assert worktree is not None
    assert f"the run's edits are in the worktree {worktree}" in capsys.readouterr().out

    assert cli_entry.cli_main(["sessions", "prune"]) == 0
    out = capsys.readouterr().out
    assert "kept wt-NOCM01's worktree (holds work no commit has: new.txt)" in out
    assert (worktree / "new.txt").is_file()


def test_an_error_before_the_session_lock_removes_the_worktree(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """A crash between the isolation preflight and the run's start would strand the worktree."""
    repo = _repo(tmp_path, monkeypatch)

    def _full(_session_dir: pathlib.Path) -> int | None:
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(lock, "acquire_single_writer", _full)

    with pytest.raises(OSError, match="No space left"):
        run_lifecycle.run_task(
            layer.load_effective(repo, ()).config,
            "task",
            frontend=cli_run.session_frontend(),
            started_at=time.time(),
            session_id="wt-FULL01",
            worktree=True,
        )
    capsys.readouterr()
    assert _worktrees(repo) == [str(repo)]


def test_an_error_after_the_session_lock_releases_it_and_removes_the_worktree(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A crash between the session lock and the session's opening stranded both.

    The lock stayed held for the life of an in-process front-end, and no manifest named the
    worktree, so no sweep found it.
    """
    repo = _repo(tmp_path, monkeypatch)

    def _err(line: str) -> None:
        if "working in the worktree" in line:
            raise OSError(5, "Input/output error")

    with pytest.raises(OSError, match="Input/output error"):
        run_lifecycle.run_task(
            layer.load_effective(repo, ()).config,
            "task",
            frontend=cli_run.session_frontend(),
            started_at=time.time(),
            session_id="wt-NOTE01",
            worktree=True,
            reporter=app_reporter.Reporter(out=print, err=_err),
        )

    assert _worktrees(repo) == [str(repo)]
    fd = lock.acquire_single_writer(_run_dir(repo, "wt-NOTE01"))
    assert fd is not None
    lock.release_single_writer(fd)


def test_a_refusal_before_the_manifest_removes_the_worktree(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """A start refused after the worktree is added, before a manifest names it, removes it."""
    repo = _repo(tmp_path, monkeypatch)

    def _unwritable(_session_dir: pathlib.Path, _text: str, **_images: object) -> bool:
        return False

    monkeypatch.setattr(ipc_steer, "submit_steer", _unwritable)

    rc = run_lifecycle.run_task(
        layer.load_effective(repo, ()).config,
        "task",
        frontend=cli_run.session_frontend(),
        started_at=time.time(),
        session_id="wt-STEE01",
        initial_steer="and then this",
        worktree=True,
    )
    assert rc == 2
    assert "could not write the initial steer request" in capsys.readouterr().err
    assert _worktrees(repo) == [str(repo)]


def test_a_worktree_the_cleanup_cannot_remove_is_named(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """No manifest names it, so a silent failure would leave a worktree no sweep reports."""
    repo = _repo(tmp_path, monkeypatch)
    added: list[pathlib.Path] = []

    def _refuse(_cfg: Any, **kw: Any) -> Any:
        added.append(kw["cwd"])
        (kw["cwd"] / "junk.txt").write_text("left by a probe\n", encoding="utf-8")
        raise preflight.SessionRefusedError(2)

    monkeypatch.setattr(session_runtime, "select_isolation", _refuse)

    assert cli_entry.cli_main(["run", "--worktree", "--session-id", "wt-KEPT01", "task"]) == 2
    err = capsys.readouterr().err
    assert f"the worktree {added[0]} stays: it holds work no commit has: junk.txt" in err
    assert f"git worktree remove {added[0]}" in err
    assert _worktrees(repo) == [str(repo), str(added[0])]


_COMMANDS = _CONFIG.replace('run_commands = "deny"', 'run_commands = "allow"')
# The harness runs the gate at the finish, as the gate-carrying tests below need.
_FINISH_GATE = _COMMANDS.replace("[models.default]\n", '[models.default]\nverify = "finish"\n')


def _with_setup(repo: pathlib.Path, argv: str) -> None:
    """Write the repository's own config with a setup command."""
    path = paths.state_dir(repo) / "config.toml"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(f"[git.worktree]\nsetup_command = {argv}\n", encoding="utf-8")


def test_the_setup_command_runs_in_the_new_worktree_before_the_first_turn(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """A worktree holds tracked files only: with no setup step its environment never existed.

    What the command leaves untracked is the environment, so the run's commits leave it out.
    """
    repo = _repo(tmp_path, monkeypatch, config=_COMMANDS)
    _with_setup(repo, '["sh", "-c", "echo ready > .setup-ran && echo synced"]')
    seen: list[bool] = []
    prov = _script(monkeypatch, _edit("new.txt", "made by the run\n"))
    real_call = prov.call

    def _call(**kw: Any) -> provider_types.ProviderResponse:
        worktree = sessions_manifest.read_manifest(_run_dir(repo, "wt-SETU01")).worktree
        assert worktree is not None
        seen.append((worktree / ".setup-ran").exists())
        return real_call(**kw)

    monkeypatch.setattr(prov, "call", _call)

    assert cli_entry.cli_main(["run", "--worktree", "--session-id", "wt-SETU01", "task"]) == 0
    err = capsys.readouterr().err

    worktree = sessions_manifest.read_manifest(_run_dir(repo, "wt-SETU01")).worktree
    assert worktree is not None
    assert seen and seen[0]
    assert (worktree / ".setup-ran").read_text(encoding="utf-8") == "ready\n"
    assert not (repo / ".setup-ran").exists()
    assert "setup command: sh -c 'echo ready > .setup-ran && echo synced'" in err
    assert "synced" in err
    manifest = sessions_manifest.read_manifest(_run_dir(repo, "wt-SETU01"))
    tip = ref_read.chain_tip(repo, ref_read.chain_ref_for("wt-SETU01"))
    assert tip is not None
    assert tree_read.tree_diff_paths(repo, manifest.base_sha, tip) == ["new.txt"]


def test_a_failed_setup_command_ends_the_session_before_any_turn(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """A run going on after a failed setup would spend turns in a workspace with no environment."""
    repo = _repo(tmp_path, monkeypatch, config=_COMMANDS)
    _with_setup(repo, '["sh", "-c", "echo no lockfile >&2; exit 3"]')
    prov = _script(monkeypatch)

    assert cli_entry.cli_main(["run", "--worktree", "--session-id", "wt-SETU02", "task"]) == 1
    out, err = capsys.readouterr()

    assert prov.calls == 0
    assert (
        "\n  ● failed · setup command failed"
        "  the setup command failed (exit 3): sh -c 'echo no lockfile >&2; exit 3'\n"
        "        no lockfile\n"
    ) in out
    assert (out + err).count("the setup command failed (exit 3)") == 1
    assert "\ncannot resume: no resume snapshot; start the task again\n" in out
    assert "resume with:" not in out
    assert "setup command: sh -c" in err
    events = (_run_dir(repo, "wt-SETU02") / "logs.jsonl").read_text(encoding="utf-8")
    assert '"setup_command_failed"' in events
    # A resume of it says what happened in the reader's terms, with no internal path.
    assert cli_entry.cli_main(["resume", "wt-SETU02"]) == 2
    refused = capsys.readouterr().err
    assert "REFUSING: wt-SETU02 has no resume snapshot, so there is nothing to resume." in refused
    assert "loop_state.json" not in refused


def test_a_run_in_the_checkout_runs_no_setup_command(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """The checkout holds the operator's own environment; setup there would rebuild it."""
    repo = _repo(
        tmp_path,
        monkeypatch,
        config=_COMMANDS.replace("[sandbox]", '[git]\ndirty_tree = "include"\n\n[sandbox]'),
    )
    _with_setup(repo, '["sh", "-c", "echo ready > .setup-ran"]')
    _script(monkeypatch)

    assert cli_entry.cli_main(["run", "--session-id", "wt-SETU03", "task"]) == 0
    capsys.readouterr()

    assert not (repo / ".setup-ran").exists()


def test_a_child_runs_the_setup_command_in_its_clone(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """A child's clone holds tracked files only, as a worktree does."""
    repo = _repo(
        tmp_path,
        monkeypatch,
        config=_COMMANDS.replace("[sandbox]", '[git]\ndirty_tree = "include"\n\n[sandbox]'),
    )
    _with_setup(repo, '["sh", "-c", "echo ready > .setup-ran"]')
    snapshot = _child_snapshot(repo, tmp_path, monkeypatch)
    _script(monkeypatch)

    assert (
        cli_entry.cli_main(["run", "--config", str(snapshot), "--session-id", "fan-l1", "task"])
        == 0
    )
    capsys.readouterr()

    assert (repo / ".setup-ran").read_text(encoding="utf-8") == "ready\n"


def _setup_events(repo: pathlib.Path, session_id: str) -> list[dict[str, Any]]:
    log = _run_dir(repo, session_id) / "logs.jsonl"
    events = [json.loads(line) for line in log.read_text(encoding="utf-8").splitlines()]
    return [event for event in events if event["type"] == "worktree.setup"]


def test_the_setup_is_journaled_and_a_resume_never_runs_it_again(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """A resume that ran setup again would rebuild the environment under the run's own work."""
    repo = _repo(tmp_path, monkeypatch, config=_COMMANDS)
    _with_setup(repo, '["sh", "-c", "echo ran >> .setup-ran"]')
    _script(monkeypatch, _edit("new.txt", "one\n"))
    assert (
        cli_entry.cli_main(["run", "--worktree", "--session-id", "wt-SETU05", "add new.txt"]) == 0
    )

    manifest = sessions_manifest.read_manifest(_run_dir(repo, "wt-SETU05"))
    assert manifest.worktree_set_up and manifest.worktree is not None
    (event,) = _setup_events(repo, "wt-SETU05")
    assert event["command"] == ["sh", "-c", "echo ran >> .setup-ran"]
    assert event["exit_code"] == 0 and event["duration_s"] >= 0

    capsys.readouterr()
    _script(monkeypatch, _edit("more.txt", "two\n"))
    assert cli_entry.cli_main(["resume", "wt-SETU05", "--steer", "add more.txt"]) == 0

    assert "setup command" not in capsys.readouterr().err
    assert (manifest.worktree / ".setup-ran").read_text(encoding="utf-8") == "ran\n"
    assert len(_setup_events(repo, "wt-SETU05")) == 1


def test_a_fork_starts_not_set_up_and_runs_the_setup_command_in_its_own_worktree(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """A fork's worktree is new: its source's environment is in another directory."""
    repo = _repo(tmp_path, monkeypatch, config=_COMMANDS)
    _with_setup(repo, '["sh", "-c", "echo ran >> .setup-ran"]')
    _script(monkeypatch, _edit("new.txt", "one\n"))
    assert (
        cli_entry.cli_main(["run", "--worktree", "--session-id", "wt-SETU06", "add new.txt"]) == 0
    )

    assert cli_entry.cli_main(["fork", "wt-SETU06", "--session-id", "wt-FORK06", "--no-run"]) == 0
    forked = sessions_manifest.read_manifest(_run_dir(repo, "wt-FORK06"))
    assert forked.worktree is not None and not forked.worktree_set_up
    assert not (forked.worktree / ".setup-ran").exists()

    capsys.readouterr()
    _script(monkeypatch, _edit("more.txt", "two\n"))
    assert cli_entry.cli_main(["resume", "wt-FORK06", "--steer", "add more.txt"]) == 0

    assert "setup command: sh -c" in capsys.readouterr().err
    assert (forked.worktree / ".setup-ran").read_text(encoding="utf-8") == "ran\n"
    assert sessions_manifest.read_manifest(_run_dir(repo, "wt-FORK06")).worktree_set_up
    assert len(_setup_events(repo, "wt-FORK06")) == 1


def test_bare_resume_delivers_a_forks_steer_after_setup_failed(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """A setup failure cannot discard the fork's unread instruction on bare resume."""
    repo = _repo(tmp_path, monkeypatch, config=_COMMANDS)
    _script(monkeypatch, _edit("new.txt", "one\n"))
    assert cli_entry.cli_main(["run", "--worktree", "--session-id", "steer-parent", "task"]) == 0
    _with_setup(repo, '["sh", "-c", "exit 3"]')
    provider = _script(monkeypatch)
    steer = "add a regression test for the parser"
    assert (
        cli_entry.cli_main(
            ["fork", "steer-parent", "--session-id", "steer-child", "--steer", steer]
        )
        == 1
    )
    assert provider.calls == 0
    assert "resume with:  agent6 resume steer-child" in capsys.readouterr().out
    session_dir = _run_dir(repo, "steer-child")
    old = time.time() - 60
    for name in (ipc_steer.STEER_ANSWER_FILE, ipc_steer.STEER_REQUEST_FILE):
        os.utime(session_dir / name, (old, old))
    _with_setup(repo, '["true"]')
    with mock.patch.object(provider, "call", wraps=provider.call) as called:
        assert cli_entry.cli_main(["resume", "steer-child"]) == 0
    assert steer in json.dumps(called.call_args.kwargs["messages"])
    assert not (session_dir / ipc_steer.STEER_ANSWER_FILE).exists()


def test_resume_reads_setup_from_the_sessions_base_commit(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A fork's late setup reads its base, not the origin's edited AGENTS.md."""
    repo = _repo(tmp_path, monkeypatch, config=_COMMANDS)
    _commit_agents_md(repo, "echo base > .setup-ran")
    _script(monkeypatch, _edit("new.txt", "one\n"))
    assert cli_entry.cli_main(["run", "--worktree", "--session-id", "setup-parent", "task"]) == 0
    assert (
        cli_entry.cli_main(["fork", "setup-parent", "--session-id", "setup-child", "--no-run"]) == 0
    )
    (repo / "AGENTS.md").write_text(
        "## Setup command\n```sh\necho dirty > .setup-ran\n```\n", encoding="utf-8"
    )
    _script(monkeypatch)
    assert cli_entry.cli_main(["resume", "setup-child", "--steer", "continue"]) == 0
    worktree = sessions_manifest.read_manifest(_run_dir(repo, "setup-child")).worktree
    assert worktree is not None
    assert (worktree / ".setup-ran").read_text(encoding="utf-8") == "base\n"


def test_a_failed_setup_leaves_the_workspace_not_set_up(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """A workspace stamped set up after a failed command would never be built."""
    repo = _repo(tmp_path, monkeypatch, config=_COMMANDS)
    _with_setup(repo, '["sh", "-c", "exit 3"]')
    _script(monkeypatch)

    assert cli_entry.cli_main(["run", "--worktree", "--session-id", "wt-SETU07", "task"]) == 1
    capsys.readouterr()

    assert not sessions_manifest.read_manifest(_run_dir(repo, "wt-SETU07")).worktree_set_up
    (event,) = _setup_events(repo, "wt-SETU07")
    assert event["exit_code"] == 3


def _commit_agents_md(repo: pathlib.Path, block: str) -> None:
    (repo / "AGENTS.md").write_text(
        f"# Agents\n\n## Setup command\n\n```bash\n{block}\n```\n", encoding="utf-8"
    )
    _git(repo, "add", "AGENTS.md")
    _git(repo, "commit", "-q", "-m", "agents")


def test_the_setup_command_is_read_from_the_agents_md_block(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """The setup notice names the committed command without calling it a guess."""
    repo = _repo(tmp_path, monkeypatch, config=_COMMANDS)
    _commit_agents_md(repo, "echo from-agents-md > .setup-ran")
    _script(monkeypatch)

    assert cli_entry.cli_main(["run", "--worktree", "--session-id", "wt-SETU08", "task"]) == 0
    err = capsys.readouterr().err

    worktree = sessions_manifest.read_manifest(_run_dir(repo, "wt-SETU08")).worktree
    assert worktree is not None
    assert (worktree / ".setup-ran").read_text(encoding="utf-8") == "from-agents-md\n"
    assert (
        "setup_command not set; read from AGENTS.md: sh -c 'echo from-agents-md > .setup-ran'"
    ) in err
    (event,) = _setup_events(repo, "wt-SETU08")
    assert event["command"] == ["sh", "-c", "echo from-agents-md > .setup-ran"]


@pytest.mark.parametrize("committed", [False, True])
@pytest.mark.parametrize("deleted", [False, True])
def test_worktree_setup_is_read_from_its_commit_not_the_dirty_agents_md(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    committed: bool,
    deleted: bool,
) -> None:
    """An uncommitted setup block ran in a worktree whose AGENTS.md lacked that block."""
    repo = _repo(tmp_path, monkeypatch, config=_COMMANDS)
    agents = "## Verify command\n```sh\nsh -c 'exit 0'\n```\n"
    if committed:
        agents += "\n## Setup command\n```sh\necho committed > .setup-ran\n```\n"
    (repo / "AGENTS.md").write_text(agents, encoding="utf-8")
    _git(repo, "add", "AGENTS.md")
    _git(repo, "commit", "-q", "-m", "agents")
    if deleted:
        (repo / "AGENTS.md").unlink()
    else:
        (repo / "AGENTS.md").write_text(
            "## Setup command\n```sh\necho uncommitted; exit 3\n```\n", encoding="utf-8"
        )
    before = _checkout_facts(repo)
    _script(monkeypatch)
    assert cli_entry.cli_main(["run", "--worktree", "--session-id", "committed-setup", "task"]) == 0
    assert _checkout_facts(repo) == before
    worktree = sessions_manifest.read_manifest(_run_dir(repo, "committed-setup")).worktree
    assert worktree is not None
    assert (worktree / "AGENTS.md").read_text(encoding="utf-8") == agents
    assert len(_setup_events(repo, "committed-setup")) == int(committed)
    if committed:
        assert (worktree / ".setup-ran").read_text(encoding="utf-8") == "committed\n"
    assert "echo uncommitted" not in "".join(capsys.readouterr())


def test_a_configured_setup_command_outranks_the_agents_md_block(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """The operator's config is the pin; the repository's block is the fallback."""
    repo = _repo(tmp_path, monkeypatch, config=_COMMANDS)
    _commit_agents_md(repo, "echo from-agents-md > .setup-ran")
    _with_setup(repo, '["sh", "-c", "echo configured > .setup-ran"]')
    _script(monkeypatch)

    assert cli_entry.cli_main(["run", "--worktree", "--session-id", "wt-SETU09", "task"]) == 0
    err = capsys.readouterr().err

    worktree = sessions_manifest.read_manifest(_run_dir(repo, "wt-SETU09")).worktree
    assert worktree is not None
    assert (worktree / ".setup-ran").read_text(encoding="utf-8") == "configured\n"
    assert "setup_command not set;" not in err


def test_an_empty_setup_command_runs_nothing_beside_the_agents_md_block(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`[]` read as unset, so the repository's setup block ran where the operator set none."""
    repo = _repo(tmp_path, monkeypatch, config=_COMMANDS)
    _commit_agents_md(repo, "echo from-agents-md > .setup-ran")
    _with_setup(repo, "[]")
    _script(monkeypatch)

    assert cli_entry.cli_main(["run", "--worktree", "--session-id", "wt-SETU10", "task"]) == 0

    worktree = sessions_manifest.read_manifest(_run_dir(repo, "wt-SETU10")).worktree
    assert worktree is not None
    assert not (worktree / ".setup-ran").exists()
    assert not _setup_events(repo, "wt-SETU10")


_FAKE_PYTHON = "#!/bin/sh\nexit 0\n"
_BUILD_VENV = (
    '["sh", "-c", "mkdir -p .venv/bin && printf \'#!/bin/sh\\\\nexit 0\\\\n\' > .venv/bin/python'
    ' && chmod +x .venv/bin/python"]'
)


def _untracked_venv(repo: pathlib.Path) -> None:
    """Give the checkout an environment git does not track, as a real `.venv` is."""
    (repo / ".git" / "info" / "exclude").write_text(".venv/\n", encoding="utf-8")
    (repo / ".venv" / "bin").mkdir(parents=True)
    python = repo / ".venv" / "bin" / "python"
    python.write_text(_FAKE_PYTHON, encoding="utf-8")
    python.chmod(0o755)


def _pin_gate(repo: pathlib.Path, extra: str = "") -> None:
    path = paths.state_dir(repo) / "config.toml"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        f'[harness]\nverify.command = [".venv/bin/python", "-m", "pytest", "-q"]\n{extra}',
        encoding="utf-8",
    )


def test_a_default_run_whose_gate_the_model_never_ran_exits_zero_and_reads_unverified(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """With the harness gate off (the default), nothing judged the tree, so nothing is wrong."""
    in_checkout = _COMMANDS.replace("[sandbox]", '[git]\ndirty_tree = "include"\n\n[sandbox]')
    _repo(tmp_path, monkeypatch, config=in_checkout + '\n[harness]\nverify.command = ["true"]\n')
    _script(monkeypatch, _edit("new.txt", "one\n"))

    assert cli_entry.cli_main(["run", "--session-id", "wt-UNJ01", "add new.txt"]) == 0

    out = capsys.readouterr().out
    assert "unverified" in out, out


def test_a_gate_on_an_untracked_path_with_no_setup_command_refuses_before_anything_is_created(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """The run started, spent its turns, and ended `verify command unexecutable`."""
    repo = _repo(tmp_path, monkeypatch, config=_COMMANDS)
    _untracked_venv(repo)
    _pin_gate(repo)
    prov = _script(monkeypatch)

    assert cli_entry.cli_main(["run", "--worktree", "--session-id", "wt-GATE01", "task"]) == 2
    err = capsys.readouterr().err

    assert prov.calls == 0
    assert _nothing_was_created(repo, "wt-GATE01")
    assert "REFUSING: the verify gate runs `.venv/bin/python`" in err
    assert "git does not track" in err
    assert """agent6 config set --repo git.worktree.setup_command '["uv", "sync"]'""" in err
    assert "`## Setup command`" in err and "AGENTS.md" in err


def test_a_gate_on_an_untracked_path_refuses_a_parallel_run_before_any_child_is_cloned(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Every child cloned, ran, and ended red: its clone had no `.venv` for the gate."""
    repo = _repo(tmp_path, monkeypatch, config=_COMMANDS)
    _untracked_venv(repo)
    _pin_gate(repo)
    prov = _script(monkeypatch)

    assert cli_entry.cli_main(["run", "--parallel", "2", "--session-id", "par-GATE01", "task"]) == 2
    err = capsys.readouterr().err

    assert prov.calls == 0
    assert _nothing_was_created(repo, "par-GATE01")
    assert "REFUSING: the verify gate runs `.venv/bin/python`" in err
    assert "a child's clone" in err


def test_the_gate_is_inferred_in_the_checkout_and_carried_into_the_worktree(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Inferred in the worktree, where `.venv` is absent, the gate became `python3 -m pytest`."""
    repo = _repo(tmp_path, monkeypatch, config=_FINISH_GATE)
    (repo / "pyproject.toml").write_text('[project]\nname = "p"\nversion = "0"\n', encoding="utf-8")
    _git(repo, "add", "pyproject.toml")
    _git(repo, "commit", "-q", "-m", "manifest")
    _untracked_venv(repo)
    _with_setup(repo, _BUILD_VENV)
    _script(monkeypatch, _edit("new.txt", "one\n"))

    assert (
        cli_entry.cli_main(["run", "--worktree", "--session-id", "wt-GATE02", "add new.txt"]) == 0
    )
    err = capsys.readouterr().err

    manifest = sessions_manifest.read_manifest(_run_dir(repo, "wt-GATE02"))
    assert manifest.harness.gate.command == (".venv/bin/python", "-m", "pytest", "-q")
    assert manifest.harness.gate.source == "inferred"
    assert "gate: .venv/bin/python -m pytest -q, inferred from pyproject.toml (" in err
    assert manifest.worktree is not None and (manifest.worktree / ".venv/bin/python").exists()


def test_a_child_stamps_the_gate_origin_its_parent_resolved(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The child's config carries the gate the parent inferred; `(configured)` was a lie."""
    repo = _repo(
        tmp_path, monkeypatch, config=_FINISH_GATE + '\n[harness]\nverify.command = ["true"]\n'
    )
    _git(repo, "commit", "-qam", "the operator's edit")
    _script(monkeypatch)
    snapshot = _child_snapshot(repo, tmp_path, monkeypatch, gate_source="inferred")

    assert (
        cli_entry.cli_main(["run", "--config", str(snapshot), "--session-id", "fan-l1", "task"])
        == 0
    )

    manifest = sessions_manifest.read_manifest(_run_dir(repo, "fan-l1"))
    assert manifest.harness.gate.command == ("true",)
    assert manifest.harness.gate.source == "inferred"


def test_a_setup_command_that_leaves_the_gate_path_missing_ends_the_session_saying_so(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """The setup command exited 0, and the run then ended `verify command unexecutable`."""
    repo = _repo(tmp_path, monkeypatch, config=_COMMANDS)
    _untracked_venv(repo)
    _pin_gate(repo, '\n[git.worktree]\nsetup_command = ["true"]\n')
    prov = _script(monkeypatch)

    assert cli_entry.cli_main(["run", "--worktree", "--session-id", "wt-GATE03", "task"]) == 1
    out = capsys.readouterr().out

    assert prov.calls == 0
    assert "failed · setup command failed" in out
    assert "the setup command ran (true), and the verify gate's `.venv/bin/python` is still" in out
    assert not sessions_manifest.read_manifest(_run_dir(repo, "wt-GATE03")).worktree_set_up


def test_a_fork_whose_gate_is_on_an_untracked_path_refuses_before_its_worktree_exists(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """The fork was created, and its first execution ended `verify command unexecutable`."""
    in_checkout = _FINISH_GATE.replace("[sandbox]", '[git]\ndirty_tree = "include"\n\n[sandbox]')
    repo = _repo(tmp_path, monkeypatch, config=in_checkout)
    _untracked_venv(repo)
    _pin_gate(repo)
    _script(monkeypatch, _edit("new.txt", "one\n"))
    assert cli_entry.cli_main(["run", "--session-id", "wt-GATE04", "add new.txt"]) == 0
    capsys.readouterr()

    assert cli_entry.cli_main(["fork", "wt-GATE04", "--session-id", "wt-FORK04", "--no-run"]) == 2
    err = capsys.readouterr().err

    assert _nothing_was_created(repo, "wt-FORK04")
    assert "the verify gate runs `.venv/bin/python`" in err
    assert "a fork's new worktree" in err


def test_a_fork_under_an_empty_verify_command_never_checks_its_sources_gate(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """`[]` fell back to the source's recorded gate and refused over its missing `.venv`."""
    in_checkout = _FINISH_GATE.replace("[sandbox]", '[git]\ndirty_tree = "include"\n\n[sandbox]')
    repo = _repo(tmp_path, monkeypatch, config=in_checkout)
    _untracked_venv(repo)
    _pin_gate(repo)
    _script(monkeypatch, _edit("new.txt", "one\n"))
    assert cli_entry.cli_main(["run", "--session-id", "wt-GATE05", "add new.txt"]) == 0
    (paths.state_dir(repo) / "config.toml").write_text(
        "[harness]\nverify.command = []\n", encoding="utf-8"
    )
    capsys.readouterr()

    assert cli_entry.cli_main(["fork", "wt-GATE05", "--session-id", "wt-FORK05", "--no-run"]) == 0
    err = capsys.readouterr().err

    assert "the verify gate runs" not in err
    assert sessions_manifest.read_manifest(_run_dir(repo, "wt-FORK05")).worktree is not None


def test_a_setup_on_resume_leaves_the_runs_own_files_in_its_commits(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Every untracked file after a late setup was left out, the run's earlier files included.

    The chain commits without moving the worktree's index, so the run's own new files read
    untracked there; only what the setup command itself leaves is the environment.
    """
    repo = _repo(tmp_path, monkeypatch, config=_COMMANDS)
    _script(monkeypatch, _edit("new.txt", "one\n"))
    assert (
        cli_entry.cli_main(["run", "--worktree", "--session-id", "wt-SETU10", "add new.txt"]) == 0
    )

    _with_setup(repo, '["sh", "-c", "echo ready > .setup-ran"]')
    _script(monkeypatch, _edit("new.txt", "two\n"))
    assert cli_entry.cli_main(["resume", "wt-SETU10", "--steer", "rewrite new.txt"]) == 0
    assert "setup command: sh -c" in capsys.readouterr().err

    tip = ref_read.chain_tip(repo, ref_read.chain_ref_for("wt-SETU10"))
    assert tip is not None
    assert _git(repo, "show", f"{tip}:new.txt") == "two\n"
    assert ".setup-ran" not in _git(repo, "ls-tree", "--name-only", tip)


@pytest.mark.parametrize("unavailable", [False, True])
def test_dispatch_setup_keeps_timeout_and_wraps_jail_unavailability(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    unavailable: bool,
    build_dispatcher: Callable[..., dispatch.ToolDispatcher],
) -> None:
    """Setup retains its jail timeout and reports jail refusal through prepare, not an abort."""
    from agent6.sandbox import jail_launcher, jail_session

    cfg = config_model.Config.model_validate(
        {"sandbox": {"run_commands": "allow"}}
    ).with_setup_command(("true",))
    seen: list[tuple[tuple[str, ...], float]] = []

    def run(
        _self: jail_session.JailSession, argv: tuple[str, ...], *, timeout_s: float, **_kw: object
    ) -> kinds.CommandResult:
        seen.append((argv, timeout_s))
        if unavailable:
            raise jail_launcher.JailUnavailableError("namespace unavailable")
        return kinds.CommandResult(
            argv=argv, returncode=124, stdout="", stderr="timed out", duration_s=timeout_s
        )

    monkeypatch.setattr(jail_session.JailSession, "run", run)
    dispatcher = build_dispatcher(root=tmp_path, config=cfg)
    prepared = worktree_setup.prepare(
        cfg,
        tmp_path,
        runner=dispatcher,
        reporter=app_reporter.STDIO_REPORTER,
    )
    assert prepared.problem is not None
    if unavailable:
        assert "namespace unavailable" in prepared.problem
        assert prepared.result is None
    else:
        setup_timeout = next(timeout for argv, timeout in seen if argv == ("true",))
        assert setup_timeout > 0
        assert prepared.result is not None
        assert prepared.result.returncode == 124
        assert prepared.result.duration_s == setup_timeout


class _FailingSetup:
    """A dispatcher whose setup command exits 1 with a resolver error, at a given level."""

    def __init__(self, isolation: kinds.IsolationLevel) -> None:
        self.isolation: kinds.IsolationLevel = isolation

    def command_policy(self) -> str:
        return "allow"

    def run_setup(self, argv: tuple[str, ...]) -> kinds.CommandResult:
        return kinds.CommandResult(
            argv=argv,
            returncode=1,
            stdout="",
            stderr="error: dns error: failed to lookup address information",
            duration_s=0.1,
            exec_failed=False,
        )


@pytest.mark.parametrize(
    ("isolation", "network", "told"),
    [("full", "auto", True), ("full", "host", False), ("partial", "auto", False)],
)
def test_a_failed_setup_command_says_when_it_ran_with_no_route_out(
    tmp_path: pathlib.Path, isolation: kinds.IsolationLevel, network: str, told: bool
) -> None:
    """`uv sync` failed on a DNS error and nothing said the command had no route out.

    The line prints only where the run's commands have no route off the machine.
    """
    cfg = config_model.Config.model_validate(
        {
            "sandbox": {"network": network},
            "git": {"worktree": {"setup_command": ["uv", "sync"]}},
        }
    )
    dispatcher = _FailingSetup(isolation)

    found = worktree_setup.prepare(
        cfg,
        tmp_path,
        runner=dispatcher,
        reporter=app_reporter.STDIO_REPORTER,
    )

    assert found.problem is not None and found.problem.startswith(
        "the setup command failed (exit 1): uv sync"
    )
    pointer = (
        "the command ran with no route off this machine (sandbox.network), so it has to work"
        " offline. See docs/security.md."
    )
    assert (pointer in found.problem) is told


def test_the_no_setup_refusal_says_the_command_runs_in_the_sandbox(
    tmp_path: pathlib.Path,
) -> None:
    """The refusal's example was `uv sync`, which fails under the default network."""
    cfg = config_model.Config.model_validate(
        {
            "harness": {
                "verify": {"command": [".venv/bin/python", "-m", "pytest"]},
            }
        }
    )
    dispatcher = _FailingSetup("full")

    text = worktree_setup.prepare(
        cfg,
        tmp_path,
        runner=dispatcher,
        reporter=app_reporter.STDIO_REPORTER,
    ).problem

    assert text is not None
    assert """agent6 config set --repo git.worktree.setup_command '["uv", "sync"]'""" in text
    assert (
        "it runs in the run's own sandbox: with no route off the machine it has to work"
        " offline (docs/security.md has the recipe)"
    ) in text


def test_a_gate_script_staged_but_not_committed_refuses_before_the_worktree_exists(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """The worktree is cut from HEAD, which a staged addition is not part of.

    Read off the index, the check accepted the script and the run failed after the worktree
    and session existed.
    """
    repo = _repo(tmp_path, monkeypatch, config=_COMMANDS)
    _untracked_venv(repo)
    subprocess.run(["git", "add", "-f", ".venv/bin/python"], cwd=repo, check=True)
    _pin_gate(repo)
    prov = _script(monkeypatch)

    assert cli_entry.cli_main(["run", "--worktree", "--session-id", "wt-GATE02", "task"]) == 2

    assert prov.calls == 0
    assert _nothing_was_created(repo, "wt-GATE02")
    assert "REFUSING: the verify gate runs `.venv/bin/python`" in capsys.readouterr().err


def test_a_run_in_a_repo_with_a_name_that_is_not_utf8_completes(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A latin-1 tracked name reaches the prompt escaped; raw, the snapshot JSON crashed the run."""
    repo = _repo(tmp_path, monkeypatch, config=_COMMANDS)
    (repo / os.fsdecode(b"caf\xe9.txt")).write_text("c\n", encoding="utf-8")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-qm", "a latin-1 name")
    _script(monkeypatch, _edit("new.txt", "one\n"))

    assert cli_entry.cli_main(["run", "--session-id", "latin-1", "add new.txt"]) == 0

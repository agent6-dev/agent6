# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""A session worktree of the `clone` kind: its own git data, its commits copied into the repository.

Driven through `cli_main` with a scripted provider over a real git repository, as the linked
kind is in `test_run_worktree.py`.
"""

from __future__ import annotations

import dataclasses
import pathlib
import subprocess
from collections.abc import Callable, Iterator
from typing import Any, override

import pytest

from agent6 import paths
from agent6.app import fork_worktrees, role_providers, worktrees
from agent6.app.parallel import launch as child_launch
from agent6.config import layer
from agent6.providers import provider_types
from agent6.sessions import manifest as sessions_manifest
from agent6.ui.cli import child_agent, entry, parallel
from agent6.vcs.git import ref_read, tree_read
from tests import launch_env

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

# The model commits for itself, and a resume keeps what the last execution left uncommitted.
_MODEL_GIT = '\n[git]\ncontrol = "model"\ndirty_tree = "include"\n'

_FINISH: tuple[dict[str, Any], ...] = (
    {"type": "tool_use", "id": "t1", "name": "finish_session", "input": {"summary": "done"}},
)


@pytest.fixture(autouse=True)
def _no_controlling_terminal(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr("agent6.portable.has_controlling_tty", lambda: False)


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


def _script(monkeypatch: pytest.MonkeyPatch, *turns: tuple[dict[str, Any], ...]) -> None:
    prov = _Scripted([*turns, _FINISH])

    def factory(*_a: object, **_k: object) -> _Scripted:
        return prov

    monkeypatch.setattr(role_providers, "build_role_provider", factory)


def _works(
    monkeypatch: pytest.MonkeyPatch,
    repo: pathlib.Path,
    session_id: str,
    work: Callable[[pathlib.Path], object],
) -> None:
    """Script one execution whose model runs commands in its worktree, then finishes."""

    class Model(_Scripted):
        @override
        def call(self, **kw: Any) -> provider_types.ProviderResponse:
            if not self.calls:
                worktree = _manifest(repo, session_id).worktree
                assert worktree is not None
                work(worktree)
            return super().call(**kw)

    model = Model([_FINISH])

    def factory(*_a: object, **_k: object) -> _Scripted:
        return model

    monkeypatch.setattr(role_providers, "build_role_provider", factory)


def _commits(name: str, branch: str = "") -> Callable[[pathlib.Path], None]:
    """Return a model's commit of one file, on a new branch when one is named."""

    def work(worktree: pathlib.Path) -> None:
        if branch:
            _git(worktree, "switch", "-qc", branch)
        (worktree / name).write_text("x\n", encoding="utf-8")
        _git(worktree, "add", name)
        _git(worktree, "commit", "-qm", f"add {name}")

    return work


def _child_works(monkeypatch: pytest.MonkeyPatch, work: Callable[[pathlib.Path], object]) -> None:
    """Run a dispatched child in this process: its model works in the child's clone, then finishes.

    The parent's own model only finishes.
    """
    worked: set[str] = set()

    class Model(_Scripted):
        @override
        def call(self, **kw: Any) -> provider_types.ProviderResponse:
            launch = child_launch.read()
            if launch is not None and launch.session_id not in worked:
                worked.add(launch.session_id)
                work(pathlib.Path.cwd())
            return super().call(**kw)

    def factory(*_a: object, **_k: object) -> _Scripted:
        return Model([_FINISH])

    def spawn(argv: list[str], cwd: pathlib.Path, **kw: Any) -> tuple[pathlib.Path, int, str]:
        assert argv == child_launch.bootstrap_argv()
        with monkeypatch.context() as child:
            child.chdir(cwd)
            for key, value in kw["env"].items():
                if key.startswith("AGENT6_"):
                    child.setenv(key, value)
            # The bootstrap exports the away mode; set through the patch so it is undone.
            child.setenv("AGENT6_DETACHED_AWAY", "wait")
            launch = child_launch.read()
            assert launch is not None and child_agent.main() == 0
        return launch.record_state / "sessions/runs" / launch.session_id, 1, ""

    runtime = dataclasses.replace(parallel.child_runtime(), spawn=spawn)
    monkeypatch.setattr(role_providers, "build_role_provider", factory)
    monkeypatch.setattr(parallel, "child_runtime", lambda: runtime)


def _edits(worktree: pathlib.Path) -> None:
    """Leave a tracked file changed and a new file untracked, as a model that commits neither."""
    (worktree / "a.py").write_text("x = 3\n", encoding="utf-8")
    (worktree / "left.txt").write_text("x\n", encoding="utf-8")


def _aside(worktree: pathlib.Path) -> None:
    """Commit on a branch, then leave it: HEAD is back at the start."""
    start = _git(worktree, "rev-parse", "HEAD").strip()
    _commits("side.txt", "side")(worktree)
    _git(worktree, "switch", "-q", "--detach", start)


def _places(out: str) -> list[str]:
    """Return where each end block in the output says its work is."""
    lead = "its work is "
    return [line.partition(lead)[2] for line in out.splitlines() if lead in line]


def _git(repo: pathlib.Path, *args: str) -> str:
    return subprocess.run(
        ["git", *args], cwd=repo, check=True, capture_output=True, text=True
    ).stdout


def _repo(tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, extra: str = "") -> pathlib.Path:
    """A committed repo, the process cwd, holding the operator's uncommitted work."""
    cfg_home = tmp_path / "cfg"
    (cfg_home / "agent6").mkdir(parents=True)
    (cfg_home / "agent6" / "config.toml").write_text(_CONFIG + extra, encoding="utf-8")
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
    monkeypatch.chdir(repo)
    return repo


def _manifest(repo: pathlib.Path, session_id: str) -> sessions_manifest.SessionManifest:
    return sessions_manifest.read_manifest(paths.state_dir(repo) / "sessions/runs" / session_id)


def _run(repo: pathlib.Path, monkeypatch: pytest.MonkeyPatch, session_id: str) -> pathlib.Path:
    """Run one editing session in its own worktree and return the worktree."""
    _script(monkeypatch, _edit("new.txt", "made by the run\n"))
    assert entry.cli_main(["run", "--worktree", "--session-id", session_id, "add new.txt"]) == 0
    worktree = _manifest(repo, session_id).worktree
    assert worktree is not None
    return worktree


def test_a_run_in_a_clone_copies_its_commits_into_the_repository(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The default kind: a clone with its own git data, and the repository holds its commits.

    Left in the clone alone, the run's branch could not be merged or diffed from the checkout.
    """
    repo = _repo(tmp_path, monkeypatch)
    before = _git(repo, "status", "--porcelain"), _git(repo, "rev-parse", "HEAD")

    worktree = _run(repo, monkeypatch, "cl-AAAA01")

    manifest = _manifest(repo, "cl-AAAA01")
    assert fork_worktrees.is_clone(worktree) and manifest.worktree_git_dir is None
    assert (worktree / "new.txt").read_text(encoding="utf-8") == "made by the run\n"
    tip = ref_read.chain_tip(repo, ref_read.chain_ref_for("cl-AAAA01"))
    assert tip is not None and tip == ref_read.chain_tip(
        worktree, ref_read.chain_ref_for("cl-AAAA01")
    )
    assert tree_read.tree_diff_paths(repo, manifest.base_sha, tip) == ["new.txt"]
    assert ref_read.branch_tip_sha(repo, "agent6/cl-AAAA01") == tip
    assert (_git(repo, "status", "--porcelain"), _git(repo, "rev-parse", "HEAD")) == before
    assert len(_git(repo, "worktree", "list", "--porcelain").split("worktree ")) == 2  # itself
    assert paths.state_dir(worktree) == paths.state_dir(repo)


def test_a_command_typed_in_the_clone_finds_the_repositorys_sessions(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """A clone is its repository's project, as a linked worktree is: one state, one session list."""
    repo = _repo(tmp_path, monkeypatch)
    worktree = _run(repo, monkeypatch, "cl-HERE01")
    capsys.readouterr()

    monkeypatch.chdir(worktree)
    assert entry.cli_main(["sessions", "show", "cl-HERE01"]) == 0
    assert "cl-HERE01" in capsys.readouterr().out


def test_resume_from_the_checkout_continues_in_the_clone(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The second execution's commit reaches the repository too."""
    repo = _repo(tmp_path, monkeypatch)
    worktree = _run(repo, monkeypatch, "cl-RESU01")
    first = ref_read.chain_tip(repo, ref_read.chain_ref_for("cl-RESU01"))

    _script(monkeypatch, _edit("more.txt", "from the resume\n"))
    assert entry.cli_main(["resume", "cl-RESU01", "--steer", "add more.txt"]) == 0

    tip = ref_read.chain_tip(repo, ref_read.chain_ref_for("cl-RESU01"))
    assert tip is not None and tip != first
    assert (worktree / "more.txt").exists() and not (repo / "more.txt").exists()
    assert "more.txt" in tree_read.tree_paths(repo, tip)


def test_prune_removes_the_clone_after_its_work_merges(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """`sessions merge` reads the repository's own refs; prune then deletes the clone."""
    repo = _repo(tmp_path, monkeypatch)
    _git(repo, "checkout", "-q", "--", "a.py")
    worktree = _run(repo, monkeypatch, "cl-MERG01")
    capsys.readouterr()

    assert entry.cli_main(["sessions", "merge", "cl-MERG01", "--method", "squash"]) == 0
    assert (repo / "new.txt").read_text(encoding="utf-8") == "made by the run\n"
    assert entry.cli_main(["sessions", "prune"]) == 0

    assert "removed cl-MERG01's worktree (merged)" in capsys.readouterr().out
    assert not worktree.exists()


def test_prune_keeps_a_clone_that_holds_work_no_commit_has(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """A clone is deleted whole, so a file only it holds would go with it."""
    repo = _repo(tmp_path, monkeypatch)
    _git(repo, "checkout", "-q", "--", "a.py")
    worktree = _run(repo, monkeypatch, "cl-KEPT01")
    assert entry.cli_main(["sessions", "merge", "cl-KEPT01", "--method", "squash"]) == 0
    (worktree / "left.txt").write_text("not committed\n", encoding="utf-8")
    capsys.readouterr()

    assert entry.cli_main(["sessions", "prune"]) == 0

    assert (
        "kept cl-KEPT01's worktree (holds work no commit has: left.txt)" in capsys.readouterr().out
    )
    assert (worktree / "left.txt").exists()


@pytest.mark.parametrize(
    ("left", "line"),
    [
        ("nothing", "removed cl-NONE01's worktree (committed nothing)"),
        ("branch", "kept cl-NONE01's worktree (holds a commit no branch or chain has)"),
        ("stash", "kept cl-NONE01's worktree (holds a commit no branch or chain has)"),
        ("file", "kept cl-NONE01's worktree (holds work no commit has: left.txt)"),
    ],
)
def test_prune_removes_a_clone_only_when_it_holds_nothing_of_its_own(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    left: str,
    line: str,
) -> None:
    """A chain ref on the start commit kept the clone as `unmerged`, whatever it held.

    Under `git.control = "model"` every execution ends by copying HEAD to that ref.
    """
    repo = _repo(tmp_path, monkeypatch, '\n[git]\ncontrol = "model"\n')
    _script(monkeypatch)
    assert entry.cli_main(["run", "--worktree", "--session-id", "cl-NONE01", "look around"]) == 0
    manifest = _manifest(repo, "cl-NONE01")
    worktree = manifest.worktree
    assert worktree is not None
    assert ref_read.chain_tip(repo, ref_read.chain_ref_for("cl-NONE01")) == manifest.base_sha
    if left == "branch":
        _git(worktree, "switch", "-qc", "side")
        _git(worktree, "commit", "-q", "--allow-empty", "-m", "on a branch of the clone")
        _git(worktree, "switch", "-q", "--detach", manifest.base_sha)
    elif left == "stash":
        (worktree / "a.py").write_text("x = 3\n", encoding="utf-8")
        _git(worktree, "stash", "-q")
    elif left == "file":
        (worktree / "left.txt").write_text("not committed\n", encoding="utf-8")
    capsys.readouterr()

    assert entry.cli_main(["sessions", "prune"]) == 0

    assert line in capsys.readouterr().out
    assert worktree.exists() is (left != "nothing")


def test_prune_removes_the_clone_of_a_fork_that_committed_nothing(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """A fork's chain ref starts at its fork point, here a commit of a source not merged yet."""
    repo = _repo(tmp_path, monkeypatch)
    source = _run(repo, monkeypatch, "cl-SRC001")
    _script(monkeypatch)
    assert (
        entry.cli_main(["fork", "cl-SRC001", "--session-id", "cl-FORK01", "--steer", "look"]) == 0
    )
    fork = _manifest(repo, "cl-FORK01")
    assert fork.worktree is not None and fork.forked_from_sha != fork.base_sha
    capsys.readouterr()

    assert entry.cli_main(["sessions", "prune"]) == 0

    out = capsys.readouterr().out
    assert "removed cl-FORK01's worktree (committed nothing)" in out
    assert "kept cl-SRC001's worktree (unmerged)" in out
    assert source.exists() and not fork.worktree.exists()


def test_prune_removes_a_clone_whose_copy_of_a_deleted_branch_is_the_last_one(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """A clone copies every branch as `origin/<name>`: one the repository deletes is not its work.

    The second session's clone holds the first one's run branch, which `--delete-squashed` deletes.
    """
    repo = _repo(tmp_path, monkeypatch)
    _git(repo, "checkout", "-q", "--", "a.py")
    first = _run(repo, monkeypatch, "cl-ONE001")
    tip = ref_read.branch_tip_sha(repo, "agent6/cl-ONE001")
    _script(monkeypatch, _edit("two.txt", "made by the second run\n"))
    assert entry.cli_main(["run", "--worktree", "--session-id", "cl-TWO001", "add two.txt"]) == 0
    second = _manifest(repo, "cl-TWO001").worktree
    assert second is not None
    assert _git(second, "rev-parse", "origin/agent6/cl-ONE001").strip() == tip
    for session_id in ("cl-ONE001", "cl-TWO001"):
        assert entry.cli_main(["sessions", "merge", session_id, "--method", "squash"]) == 0
    capsys.readouterr()

    assert entry.cli_main(["sessions", "prune", "--delete-squashed"]) == 0

    out = capsys.readouterr().out
    assert tip is not None and not ref_read.commit_is_reachable(repo, tip)
    assert "removed cl-ONE001's worktree (merged)" in out
    assert "removed cl-TWO001's worktree (merged)" in out
    assert not first.exists() and not second.exists()


def test_prune_removes_a_clone_whose_model_commits_were_squashed_in_by_hand(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """The chain ref goes in the same prune: the merge record then answers for the clone's HEAD."""
    repo = _repo(tmp_path, monkeypatch, '\n[git]\ncontrol = "model"\ndirty_tree = "include"\n')
    _git(repo, "checkout", "-q", "--", "a.py")
    worktree = _run(repo, monkeypatch, "cl-HAND01")
    _git(worktree, "switch", "-qc", "work")
    _git(worktree, "add", "new.txt")
    _git(worktree, "commit", "-qm", "the model's commit")
    _script(monkeypatch)
    assert entry.cli_main(["resume", "cl-HAND01", "--steer", "look"]) == 0
    chain = ref_read.chain_ref_for("cl-HAND01")
    assert ref_read.chain_tip(repo, chain) == _git(worktree, "rev-parse", "HEAD").strip()
    _git(repo, "merge", "-q", "--squash", chain)
    _git(repo, "commit", "-qm", "squashed by hand")
    capsys.readouterr()

    assert entry.cli_main(["sessions", "prune", "--delete-squashed"]) == 0

    assert "removed cl-HAND01's worktree (merged)" in capsys.readouterr().out
    assert ref_read.chain_tip(repo, chain) is None and not worktree.exists()


def test_prune_checks_the_tags_a_clone_copied_in_one_listing(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Each tag cost a git call of its own: 300 of them added 5 seconds for every clone."""
    repo = _repo(tmp_path, monkeypatch)
    _git(repo, "tag", "v1")
    tagged = _git(repo, "rev-parse", "v1").strip()
    _git(repo, "commit", "-q", "--allow-empty", "-m", "after the tag")
    _script(monkeypatch)
    assert entry.cli_main(["run", "--worktree", "--session-id", "cl-TAGS01", "look around"]) == 0
    asked: list[str] = []
    reachable = ref_read.commit_is_reachable

    def ask(path: pathlib.Path, rev: str) -> bool:
        asked.append(rev)
        return reachable(path, rev)

    monkeypatch.setattr(ref_read, "commit_is_reachable", ask)
    capsys.readouterr()

    assert entry.cli_main(["sessions", "prune"]) == 0

    assert "removed cl-TAGS01's worktree (committed nothing)" in capsys.readouterr().out
    assert tagged not in asked


def test_a_failed_sweep_of_one_worktrees_child_clones_does_not_stop_the_others(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """That worktree stays, a later one is still swept, and one with no child clones goes."""
    repo = _repo(tmp_path, monkeypatch)
    _script(monkeypatch)
    owned: list[pathlib.Path] = []
    for session_id in ("cl-GONE01", "cl-KEPT01", "cl-FAIL01"):
        assert entry.cli_main(["run", "--worktree", "--session-id", session_id, "look"]) == 0
        worktree = _manifest(repo, session_id).worktree
        assert worktree is not None
        owned.insert(0, worktree)
    assert list(fork_worktrees.worktree_owners(paths.state_dir(repo))) == owned
    failing, keeping, going = owned
    cfg = layer.load_effective(repo, ()).config
    unreadable = worktrees.worktree_base(cfg, failing)
    unreadable.symlink_to(tmp_path)
    group = worktrees.child_worktree_root(cfg, keeping, "cl-KEPT01-p1")
    _git(repo, "clone", "-q", str(keeping), str(group / "child-1"))
    capsys.readouterr()

    assert entry.cli_main(["sessions", "prune"]) == 0

    out = capsys.readouterr().out
    why = f"cannot open {unreadable}: a symlink or not a directory"
    assert f"kept cl-FAIL01's worktree (may hold work agent6 could not read: {why})" in out
    assert f"kept clone group at {group} (no child session record" in out
    assert "kept cl-KEPT01's worktree (a child's clone still needs it)" in out
    assert "removed cl-GONE01's worktree (committed nothing)" in out
    assert (failing.exists(), keeping.exists(), going.exists()) == (True, True, False)


def test_a_failed_origin_record_leaves_no_clone(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A failed origin write left a clone no manifest owned and no retry could create."""
    repo = _repo(tmp_path, monkeypatch)
    clone = tmp_path / "clone"
    record = paths.session_clone_record(repo, clone)
    record.mkdir(parents=True)

    with pytest.raises(IsADirectoryError):
        fork_worktrees.add_session_worktree(repo, clone, "HEAD", "clone")

    assert not clone.exists()
    assert record.is_dir()
    record.rmdir()
    fork_worktrees.add_session_worktree(repo, clone, "HEAD", "clone")
    assert paths.session_clone_origin(clone) == repo


def test_remove_deletes_the_clone_with_the_record(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo = _repo(tmp_path, monkeypatch)
    worktree = _run(repo, monkeypatch, "cl-REMO01")

    assert entry.cli_main(["sessions", "remove", "cl-REMO01", "--yes"]) == 0

    assert not worktree.exists()
    assert ref_read.chain_tip(repo, ref_read.chain_ref_for("cl-REMO01")) is None


def test_auto_merge_targets_the_repositorys_branch_not_the_clones(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A merge into the clone's own `main` left the repository unchanged."""
    repo = _repo(tmp_path, monkeypatch, "\n[git]\nauto_merge = true\n")
    _git(repo, "checkout", "-q", "--", "a.py")
    seed = _git(repo, "rev-parse", "HEAD")

    worktree = _run(repo, monkeypatch, "cl-AUTO01")

    assert _git(repo, "rev-parse", "main") != seed
    assert "new.txt" in tree_read.tree_paths(repo, "main")
    assert _git(worktree, "rev-parse", "main") == seed
    assert _manifest(repo, "cl-AUTO01").merged is not None


def test_a_fork_gets_a_clone_at_the_turn_it_forks_from(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A fork's base is a commit only the source's hidden ref holds; the clone has it."""
    repo = _repo(tmp_path, monkeypatch)
    _run(repo, monkeypatch, "cl-SRC001")

    _script(monkeypatch, _edit("fork.txt", "from the fork\n"))
    assert entry.cli_main(["fork", "cl-SRC001", "--session-id", "cl-FORK01", "--steer", "add"]) == 0

    worktree = _manifest(repo, "cl-FORK01").worktree
    assert worktree is not None and fork_worktrees.is_clone(worktree)
    tip = ref_read.chain_tip(repo, ref_read.chain_ref_for("cl-FORK01"))
    assert tip is not None
    assert {"new.txt", "fork.txt"} <= tree_read.tree_paths(repo, tip)


def test_a_model_that_commits_itself_has_its_head_copied_as_the_chain(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Under `git.control = "model"` the harness commits nothing, so nothing was copied."""
    repo = _repo(tmp_path, monkeypatch, '\n[git]\ncontrol = "model"\n')

    worktree = _run(repo, monkeypatch, "cl-MODL01")

    head = _git(worktree, "rev-parse", "HEAD").strip()
    assert ref_read.chain_tip(repo, ref_read.chain_ref_for("cl-MODL01")) == head


@pytest.mark.parametrize("branch", ["work", ""])
def test_a_models_end_names_the_ref_the_repository_holds_its_commits_on(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    branch: str,
) -> None:
    """The end named the clone's branch, which the repository has not.

    After a resume it named the session's ref as the clone holds it: the commit the resume
    started from.
    """
    repo = _repo(tmp_path, monkeypatch, _MODEL_GIT)
    ref = ref_read.chain_ref_for("cl-ENDS01")
    _works(monkeypatch, repo, "cl-ENDS01", _commits("one.txt", branch))
    assert entry.cli_main(["run", "--worktree", "--session-id", "cl-ENDS01", "add it"]) == 0
    worktree = _manifest(repo, "cl-ENDS01").worktree
    assert worktree is not None

    assert _places(capsys.readouterr().out) == [f"on {ref} in {repo}"]
    first = _git(worktree, "rev-parse", "HEAD").strip()
    assert ref_read.chain_tip(repo, ref) == first

    _works(monkeypatch, repo, "cl-ENDS01", _commits("two.txt"))
    assert entry.cli_main(["resume", "cl-ENDS01", "--steer", "add another"]) == 0

    assert _places(capsys.readouterr().out) == [f"on {ref} in {repo}"]
    assert ref_read.chain_tip(repo, ref) == _git(worktree, "rev-parse", "HEAD").strip()
    assert ref_read.chain_tip(worktree, ref) == first


@pytest.mark.parametrize("work", [_edits, _aside], ids=["uncommitted", "on another branch"])
def test_a_models_end_names_the_worktree_for_work_its_head_does_not_hold(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    work: Callable[[pathlib.Path], None],
) -> None:
    """The repository's ref is then at the start commit, and a resume's end named it.

    The first end said nothing at all of a commit on a branch that is not checked out.
    """
    repo = _repo(tmp_path, monkeypatch, _MODEL_GIT)
    ref = ref_read.chain_ref_for("cl-HELD01")
    _works(monkeypatch, repo, "cl-HELD01", work)
    assert entry.cli_main(["run", "--worktree", "--session-id", "cl-HELD01", "try it"]) == 0
    manifest = _manifest(repo, "cl-HELD01")
    in_worktree = f"in the worktree {manifest.worktree}"

    out = capsys.readouterr().out
    assert _places(out) == [in_worktree]
    assert ("tracked files with uncommitted changes: 1" in out) is (work is _edits)
    assert ("new untracked files: 1" in out) is (work is _edits)

    _script(monkeypatch)
    assert entry.cli_main(["resume", "cl-HELD01", "--steer", "look again"]) == 0
    assert ref_read.chain_tip(repo, ref) == manifest.base_sha
    assert _places(capsys.readouterr().out) == [in_worktree]

    _works(monkeypatch, repo, "cl-HELD01", _commits("one.txt"))
    assert entry.cli_main(["resume", "cl-HELD01", "--steer", "commit one file"]) == 0
    assert _places(capsys.readouterr().out) == [f"on {ref} in {repo}, with more {in_worktree}"]


def test_a_models_end_names_the_worktree_when_its_commits_were_not_copied(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """A resume whose copy failed named the ref, left at the last execution's commit."""
    repo = _repo(tmp_path, monkeypatch, _MODEL_GIT)
    ref = ref_read.chain_ref_for("cl-FAIL01")
    lock = repo / ".git" / f"{ref}.lock"
    lock.parent.mkdir(parents=True)
    lock.touch()
    _works(monkeypatch, repo, "cl-FAIL01", _commits("one.txt", "work"))
    assert entry.cli_main(["run", "--worktree", "--session-id", "cl-FAIL01", "add it"]) == 0
    in_worktree = f"in the worktree {_manifest(repo, 'cl-FAIL01').worktree}"

    said = capsys.readouterr()
    assert "could not be copied" in said.err
    assert ref_read.chain_tip(repo, ref) is None
    assert _places(said.out) == [in_worktree]

    lock.unlink()
    _works(monkeypatch, repo, "cl-FAIL01", _commits("two.txt"))
    assert entry.cli_main(["resume", "cl-FAIL01", "--steer", "add another"]) == 0
    copied = ref_read.chain_tip(repo, ref)
    assert _places(capsys.readouterr().out) == [f"on {ref} in {repo}"]

    lock.touch()
    _works(monkeypatch, repo, "cl-FAIL01", _commits("three.txt"))
    assert entry.cli_main(["resume", "cl-FAIL01", "--steer", "add a third"]) == 0
    assert ref_read.chain_tip(repo, ref) == copied
    assert _places(capsys.readouterr().out) == [in_worktree]


def test_a_models_end_after_a_resume_typed_in_the_worktree_names_the_worktree(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """No commit is copied from there, and the end named the ref, two executions old.

    `--force` is what the refusal asks for: the clone's own ref is behind the snapshot.
    """
    repo = _repo(tmp_path, monkeypatch, _MODEL_GIT)
    for command, name in (
        (["run", "--worktree", "--session-id", "cl-INWT01", "add it"], "one.txt"),
        (["resume", "cl-INWT01", "--steer", "add another"], "two.txt"),
    ):
        _works(monkeypatch, repo, "cl-INWT01", _commits(name))
        assert entry.cli_main(command) == 0
    worktree = _manifest(repo, "cl-INWT01").worktree
    assert worktree is not None
    capsys.readouterr()

    monkeypatch.chdir(worktree)
    _works(monkeypatch, repo, "cl-INWT01", _commits("three.txt"))
    assert entry.cli_main(["resume", "cl-INWT01", "--force", "--steer", "add a third"]) == 0

    assert _places(capsys.readouterr().out) == [f"in the worktree {worktree}"]


def test_a_model_that_left_nothing_in_its_clone_gets_no_place(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """A resume that changed nothing said the work was on the ref, which held the start commit."""
    _repo(tmp_path, monkeypatch, _MODEL_GIT)
    _script(monkeypatch)
    assert entry.cli_main(["run", "--worktree", "--session-id", "cl-IDLE01", "look around"]) == 0
    assert entry.cli_main(["resume", "cl-IDLE01", "--steer", "look again"]) == 0

    assert _places(capsys.readouterr().out) == []


@pytest.mark.parametrize(
    "command",
    [("commit", "-q", "--amend", "-m", "reworded"), ("switch", "-q", "--detach", "HEAD~1")],
    ids=["amended its commit", "left its branch"],
)
def test_a_models_end_after_a_resume_that_took_head_off_its_commit(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    command: tuple[str, ...],
) -> None:
    """A branch that HEAD left holds work the repository's ref lost.

    The clone's own ref holds the same commit after an amend, and that is no work left over.
    """
    repo = _repo(tmp_path, monkeypatch, _MODEL_GIT)
    on_ref = f"on {ref_read.chain_ref_for('cl-MOVE01')} in {repo}"
    _works(monkeypatch, repo, "cl-MOVE01", _commits("one.txt", "work"))
    assert entry.cli_main(["run", "--worktree", "--session-id", "cl-MOVE01", "add it"]) == 0
    _works(monkeypatch, repo, "cl-MOVE01", lambda worktree: _git(worktree, *command))
    assert entry.cli_main(["resume", "cl-MOVE01", "--steer", "change it"]) == 0

    in_worktree = f"in the worktree {_manifest(repo, 'cl-MOVE01').worktree}"
    ends = [on_ref, on_ref if command[0] == "commit" else in_worktree]
    assert _places(capsys.readouterr().out) == ends


def test_a_models_end_names_the_worktree_for_its_childs_commits(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """A child's commits go into its parent's clone alone, and the parent's end named no place.

    The child's own end names its commit, as for a parent in the checkout.
    """
    repo = _repo(tmp_path, monkeypatch, _MODEL_GIT)
    _child_works(monkeypatch, _commits("child.txt"))
    run = ["run", "--worktree", "--session-id", "cl-PARE01", "/parallel add it"]
    assert entry.cli_main(run) == 0

    worktree = _manifest(repo, "cl-PARE01").worktree
    assert worktree is not None
    made = ref_read.chain_tip(worktree, ref_read.chain_ref_for("cl-PARE01-p1-l1"))
    assert made is not None and not ref_read.object_exists(repo, made)
    assert _places(capsys.readouterr().out) == [
        f"on commit {made[:12]} (detached HEAD)",
        f"in the worktree {worktree}",
    ]


@pytest.mark.parametrize("command", [["list", "--children"], ["show"], ["receipt"]])
def test_a_listing_says_which_worktree_holds_a_childs_ref(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    command: list[str],
) -> None:
    """The child's row read `finished · retained` and named neither the ref nor a place."""
    repo = _repo(tmp_path, monkeypatch, _MODEL_GIT)
    _child_works(monkeypatch, _commits("child.txt"))
    run = ["run", "--worktree", "--session-id", "cl-PARE02", "/parallel add it"]
    assert entry.cli_main(run) == 0
    worktree = _manifest(repo, "cl-PARE02").worktree
    assert worktree is not None
    capsys.readouterr()

    assert (
        entry.cli_main(["sessions", *command, *(["cl-PARE02"] if len(command) == 1 else [])]) == 0
    )

    out = capsys.readouterr().out
    ref = ref_read.chain_ref_for("cl-PARE02-p1-l1")
    assert f"finished · retained · ref in its parent's worktree {worktree}" in out
    assert f"ref: {ref}" in out
    assert ref_read.chain_tip(worktree, ref) and ref_read.chain_tip(repo, ref) is None


def test_a_models_end_in_a_linked_worktree_names_its_branch(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """A linked worktree shares the repository's branches: the name is found in either."""
    repo = _repo(tmp_path, monkeypatch, f'{_MODEL_GIT}\n[git.worktree]\nkind = "linked"\n')
    _works(monkeypatch, repo, "cl-LINK01", _commits("one.txt", "work"))
    assert entry.cli_main(["run", "--worktree", "--session-id", "cl-LINK01", "add it"]) == 0

    assert _places(capsys.readouterr().out) == ["on work"]


def test_a_marker_the_repository_does_not_confirm_names_no_repository(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A directory with a forged marker would have taken another repository's state and config."""
    repo = _repo(tmp_path, monkeypatch)
    stranger = tmp_path / "stranger"
    stranger.mkdir()
    _git(stranger, "init", "-q", "-b", "main")
    (stranger / ".git" / paths.SESSION_CLONE_ORIGIN).write_text(f"{repo}\n", encoding="utf-8")

    assert paths.session_clone_origin(stranger) is None
    assert paths.project_root(stranger) == stranger.resolve()
    assert paths.state_dir(stranger) != paths.state_dir(repo)


@pytest.fixture
def feature_repo(tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[pathlib.Path]:
    """A clean repository on `main`, with `feature` one commit ahead and a scripted reviewer."""
    # The reviewer runs in another process, beyond the worker's patched provider factory.
    with launch_env.scripted_provider(("Done.",)) as (url, _calls):
        reviewer = (
            f'[providers.r]\nbackend = "openai"\nbase_url = "{url}"\napi_key_env = "PROBE_KEY"\n'
            '[models.reviewer]\nmodel = "r/m"\n'
        )
        repo = _repo(tmp_path, monkeypatch, reviewer)
        _git(repo, "checkout", "-q", "--", "a.py")
        _git(repo, "switch", "-qc", "feature")
        (repo / "b.py").write_text("y = 1\n", encoding="utf-8")
        _git(repo, "add", "b.py")
        _git(repo, "commit", "-qm", "feature")
        _git(repo, "switch", "-q", "main")
        yield repo


class _Answers:
    """Answer an ask at once, as a review that reads nothing more."""

    def call(self, **_kw: Any) -> provider_types.ProviderResponse:
        return provider_types.ProviderResponse(
            text="a.py:1 looks right.",
            tool_uses=(),
            stop_reason="end_turn",
            input_tokens=10,
            output_tokens=5,
            cache_read_tokens=0,
            cache_write_tokens=0,
        )


@pytest.mark.parametrize("target", ["main...feature", "main..feature~0", "feature"])
def test_a_review_in_a_clone_resolves_the_names_its_range_gives(
    feature_repo: pathlib.Path, monkeypatch: pytest.MonkeyPatch, target: str
) -> None:
    """`/review main...feature` ran in a clone holding only `origin/feature`.

    The worker's `git diff main...feature` exited 128 there.
    """
    repo = feature_repo

    def factory(*_a: object, **_k: object) -> _Answers:
        return _Answers()

    monkeypatch.setattr(role_providers, "build_role_provider", factory)

    assert entry.cli_main(["ask", f"/review {target}"]) == 0

    (ask,) = (paths.state_dir(repo) / "sessions/asks").iterdir()
    clone = sessions_manifest.read_manifest(ask).worktree
    assert clone is not None and fork_worktrees.is_clone(clone)
    for name in ("main", "feature"):
        assert _git(clone, "rev-parse", name) == _git(repo, "rev-parse", name)
    assert "y = 1" in _git(clone, "diff", "main...feature")


def test_a_fork_of_a_review_in_a_clone_sets_the_names_its_range_gives(
    feature_repo: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A fork's clone held only `origin/feature`, so the review it continues could not diff."""
    repo = feature_repo
    _script(monkeypatch)
    assert entry.cli_main(["run", "--session-id", "rv-SRC001", "/review main...feature"]) == 0
    assert entry.cli_main(["fork", "--no-run", "--session-id", "rv-FRK001", "rv-SRC001"]) == 0

    clone = _manifest(repo, "rv-FRK001").worktree
    assert clone is not None and fork_worktrees.is_clone(clone)
    assert _git(clone, "rev-parse", "feature") == _git(repo, "rev-parse", "feature")


def test_a_fork_of_a_review_with_no_base_commit_keeps_the_trees_it_compares(
    feature_repo: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A root commit's review compares the empty tree: its fork has no base commit to fetch."""
    repo = feature_repo
    _script(monkeypatch)
    assert entry.cli_main(["run", "--session-id", "rv-SRC001", "/review main^..main"]) == 0
    assert entry.cli_main(["fork", "--no-run", "--session-id", "rv-FRK001", "rv-SRC001"]) == 0

    source, fork = (_manifest(repo, sid) for sid in ("rv-SRC001", "rv-FRK001"))
    assert source.review is not None and source.review.base_commit is None
    assert source.review.base_tree == tree_read.empty_tree(repo)
    assert fork.review == source.review
    assert fork.worktree is not None and fork_worktrees.is_clone(fork.worktree)
    assert "+x = 1" in _git(fork.worktree, "diff", source.review.base_tree, "main^{tree}")

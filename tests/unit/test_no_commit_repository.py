# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""Sessions in a repository with no commit: read, compared and merged through the CLI.

Each session is a real `agent6 run` in this process, answered by a scripted provider.
"""

from __future__ import annotations

import pathlib
import re
import subprocess
from collections.abc import Callable, Sequence
from typing import Any

import pytest

from agent6 import paths
from agent6.app import merge_plan
from agent6.config import layer
from agent6.config import model as config_model
from agent6.sessions import manifest
from agent6.ui import spawn
from agent6.ui.cli import ask, entry, sessions_compare
from agent6.ui.tui import home
from agent6.ui.web import actions
from agent6.vcs.git import tree_read
from agent6.vcs.gitoxide import helper
from agent6.viewmodel import receipt, wire
from tests import launch_env

BACKENDS = [
    "git",
    pytest.param(
        "gitoxide",
        marks=pytest.mark.skipif(
            not helper.HELPER.is_file(), reason="the agent6-gitoxide helper is not built"
        ),
    ),
]
TRAILER = "Assisted-by: agent6"
# A child's session id: its parent's, the task's group and the child's number.
CHILD_ID = re.compile(r"-p\d+-l\d+$")

type Call = tuple[str, dict[str, Any]]
type Answer = Callable[[dict[str, Any]], launch_env.Reply]


def _git(repo: pathlib.Path, *args: str) -> str:
    return subprocess.run(
        ["git", "-C", str(repo), *args], check=True, capture_output=True, text=True
    ).stdout.strip()


def _write(path: str, text: str, kind: str = "create") -> Call:
    return "apply_edit", {"path": path, "kind": kind, "old_string": "", "new_string": text}


def _finish(summary: str) -> list[Call]:
    return [("finish_session", {"summary": summary})]


# Two subtasks, each with a file of its own: three runs of commits under `tasks`.
TWO_TASKS: list[launch_env.Reply] = [
    [
        ("add_task", {"title": "Add the parser", "acceptance": "It parses."}),
        ("add_task", {"title": "Add the printer", "acceptance": "It prints."}),
    ],
    [_write("parser.py", "parse = 1\n")],
    [("update_task", {"id": "0002", "status": "passed"})],
    [_write("printer.py", "show = 1\n")],
    [("update_task", {"id": "0003", "status": "passed"})],
    _finish("Wrote the parser and the printer."),
]


class Repo:
    """A repository with no commit, its config and the sessions run in it."""

    def __init__(
        self, tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, **git: object
    ) -> None:
        """Make the repository, enter it and write the config's `[git]` table."""
        self.root = tmp_path / "repo"
        self.root.mkdir()
        self.config = tmp_path / "config.toml"
        self.git = {"commit": {"name": "Op", "email": "op@example.com", "trailer": TRAILER}} | git
        self.git["worktree"] = {"base_dir": str(tmp_path / "trees")}
        _git(self.root, "init", "-q", "-b", "main")
        monkeypatch.chdir(self.root)

    def agent6(self, *argv: str) -> int:
        """Run one command of the CLI under the config."""
        return entry.cli_main(["--config", str(self.config), *argv])

    def session(self, replies: Sequence[launch_env.Reply] | Answer, *argv: str) -> str:
        """Run or resume a session on the scripted replies and return the run's id."""
        steps = iter(()) if callable(replies) else iter(replies)
        answer = replies if callable(replies) else lambda _body: next(steps)
        with launch_env.scripted_provider(reply_for=answer) as (url, _calls):
            cfg = config_model.Config.model_validate(
                {
                    "providers": {"p": {"backend": "openai", "base_url": url}},
                    "models": {"default": {"model": "p/m"}},
                    "git": self.git,
                    "sandbox": {"isolation": "none", "run_commands": "allow"},
                    "harness": {"parallel": {"tool": True}, "verify": {"command": []}},
                    "review": {"when": "never"},
                }
            )
            self.config.write_text(layer.materialize(cfg, explicit_leaves=frozenset()))
            assert self.agent6(*(argv or ("run", "Write the parser."))) == 0
        return max(self.runs(), key=lambda d: d.stat().st_mtime).name

    def runs(self) -> list[pathlib.Path]:
        """Return the directory of every run but the children."""
        bucket = paths.state_dir(self.root) / "sessions" / "runs"
        dirs = bucket.iterdir() if bucket.is_dir() else ()
        return [d for d in dirs if not CHILD_ID.search(d.name)]

    def session_dir(self, session_id: str) -> pathlib.Path:
        """Return a run's directory."""
        return paths.state_dir(self.root) / "sessions" / "runs" / session_id

    def record(self, session_id: str) -> manifest.SessionManifest:
        """Return a run's manifest."""
        return manifest.read_manifest(self.session_dir(session_id))

    def log(self, rev: str = "main") -> list[str]:
        """Return a branch's commits, oldest first, each as its parents' count and subject."""
        rows = _git(self.root, "log", "--reverse", "--format=%p|%s", rev).splitlines()
        return [f"{len(row.partition('|')[0].split())} {row.partition('|')[2]}" for row in rows]


@pytest.mark.parametrize("backend", BACKENDS)
def test_diff_and_commits_show_the_whole_session(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    capfd: pytest.CaptureFixture[str],
    backend: str,
) -> None:
    """Both compare with git's empty tree, so the session's first commit is in them."""
    repo = Repo(tmp_path, monkeypatch, backend=backend)
    session = repo.session(TWO_TASKS)
    capfd.readouterr()

    assert repo.agent6("sessions", "commits", session) == 0
    said = capfd.readouterr()
    rows = _git(
        repo.root, "log", "--reverse", "--format=%h  %s", "--abbrev=12", f"agent6/{session}"
    )
    assert len(rows.splitlines()) == 2
    assert said.out.splitlines() == rows.splitlines()
    if backend == "gitoxide":
        return  # `sessions diff` streams from git itself, which this backend never starts
    assert repo.agent6("sessions", "diff", session) == 0
    diff = capfd.readouterr().out
    assert "+parse = 1" in diff and "+show = 1" in diff
    assert repo.agent6("sessions", "diff", session, "--stat") == 0
    assert "2 files changed" in capfd.readouterr().out


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("commits", [1, 2])
@pytest.mark.parametrize("method", ["tasks", "squash"])
def test_a_seed_and_a_comparison_read_the_whole_session(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    backend: str,
    commits: int,
    method: str,
) -> None:
    """`run --from` gave the new session no diff, and `sessions compare` ranked it without one."""
    repo = Repo(tmp_path, monkeypatch, backend=backend)
    one = [[_write("parser.py", "parse = 1\n")], _finish("Wrote the parser.")]
    session = repo.session(TWO_TASKS if commits == 2 else one)
    originals = set(_git(repo.root, "rev-list", f"agent6/{session}").splitlines())
    assert len(originals) == commits
    if method == "tasks":
        _check_session_diffs(repo, session, commits, pruned=False)

    assert repo.agent6("sessions", "merge", session, "--method", method) == 0
    assert repo.agent6("sessions", "prune", "--delete-squashed") == 0
    _check_session_diffs(repo, session, commits, pruned=True)

    if method == "squash":
        _git(repo.root, "reflog", "expire", "--expire=now", "--all")
        _git(repo.root, "gc", "-q", "--prune=now")
        remaining = _git(
            repo.root, "cat-file", "--batch-all-objects", "--batch-check=%(objectname)"
        )
        assert originals.isdisjoint(remaining.splitlines())
        _check_session_diffs(repo, session, commits, pruned=True)


def _check_session_diffs(repo: Repo, session: str, commits: int, *, pruned: bool) -> None:
    if pruned:
        assert not wire.commits_ref(repo.record(session), repo.root)
    seed = ask.build_session_seed(repo.root, session, latest=False)
    assert seed is not None
    label, _, diff = seed.text.partition("## Diff ")[2].partition("\n")
    if pruned:
        assert label.startswith(tree_read.empty_tree(repo.root)[:12])
        assert label.endswith("(run branch pruned; merged into a branch that had no commit)")
    else:
        assert label == f"(no commit)..agent6/{session}"
    candidate, error, _from_merge = sessions_compare._candidate_diff(
        repo.root, repo.record(session)
    )
    assert error == ""
    for shown in (diff, candidate):
        assert "+parse = 1" in shown and ("+show = 1" in shown) is (commits == 2)


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize(
    ("method", "subjects"),
    [
        ("tasks", ["0 Add the parser", "1 Add the printer"]),
        ("squash", ["0 Write the parser"]),
        ("ff_only", ["0 agent6 turn 2: update parser.py", "1 agent6 turn 4: update printer.py"]),
    ],
)
def test_a_merge_gives_the_branch_its_first_commit(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    capfd: pytest.CaptureFixture[str],
    backend: str,
    method: str,
    subjects: list[str],
) -> None:
    """`main` holds the work from a root commit, and a file the operator changed stays."""
    repo = Repo(tmp_path, monkeypatch, backend=backend)
    (repo.root / "notes.txt").write_text("mine\n", encoding="utf-8")
    session = repo.session(TWO_TASKS)
    (repo.root / "printer.py").write_text("show = 'mine'\n", encoding="utf-8")
    capfd.readouterr()

    assert repo.agent6("sessions", "merge", session, "--method", method) == 0

    out = capfd.readouterr().out
    assert "your checkout keeps its own printer.py; main holds what was merged" in out
    assert repo.log() == subjects
    assert _git(repo.root, "show", "main:parser.py") == "parse = 1"
    assert _git(repo.root, "show", "main:printer.py") == "show = 1"
    authors = _git(repo.root, "log", "--format=%an <%ae>", "main").splitlines()
    assert authors == ["Op <op@example.com>"] * len(subjects)
    assert _git(repo.root, "log", "--format=%B", "main").count(TRAILER) == len(subjects)
    assert (repo.root / "printer.py").read_text(encoding="utf-8") == "show = 'mine'\n"
    status = _git(repo.root, "status", "--porcelain").splitlines()
    assert status == ["M printer.py", "?? notes.txt"]
    stamp = repo.record(session).merged
    assert stamp is not None
    assert (stamp.into, stamp.sha) == ("main", _git(repo.root, "rev-parse", "main"))
    assert stamp.target_before == ""
    view = receipt.read_receipt(repo.session_dir(session), repo.root)
    assert "\nTarget before merge: no commit\n" in receipt.revert_request(view)


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("method", ["tasks", "squash", "ff_only"])
def test_a_second_merge_after_a_resume_lands_the_new_commits_alone(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, backend: str, method: str
) -> None:
    """The first merge gave `main` a commit; the resumed session continues from it."""
    repo = Repo(tmp_path, monkeypatch, backend=backend, merge_method=method)
    session = repo.session([[_write("parser.py", "parse = 1\n")], _finish("Wrote the parser.")])
    assert repo.agent6("sessions", "merge", session) == 0
    first = _git(repo.root, "rev-parse", "main")

    more = [[_write("parser.py", "parse = 2\n", "overwrite")], _finish("Parses twice.")]
    assert repo.session(more, "resume", session, "--steer", "Parse twice.") == session
    assert repo.agent6("sessions", "merge", session) == 0

    assert _git(repo.root, "rev-parse", "main^") == first
    assert _git(repo.root, "show", "main:parser.py") == "parse = 2"
    assert _git(repo.root, "diff", "--name-only", "main^", "main") == "parser.py"
    assert len(repo.log()) == 2
    assert _git(repo.root, "status", "--porcelain") == ""
    stamp = repo.record(session).merged
    assert stamp is not None and stamp.target_before == first


@pytest.mark.parametrize("flagged", [True, False])
def test_a_merge_commit_is_refused_where_the_branch_has_no_commit(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    capfd: pytest.CaptureFixture[str],
    flagged: bool,
) -> None:
    """A merge commit needs two parents, however the method was chosen; nothing moves."""
    repo = Repo(tmp_path, monkeypatch, merge_method="tasks" if flagged else "merge")
    session = repo.session(TWO_TASKS)
    capfd.readouterr()

    flags = ("--method", "merge") if flagged else ()
    assert repo.agent6("sessions", "merge", session, *flags) == 1

    assert capfd.readouterr().err == f"ERROR: {NO_MERGE_COMMIT}\n"
    if not flagged:
        # What the terminal UI and the web show once their dialog's Merge is pressed.
        refused = (merge_plan.MergeEnd(1), NO_MERGE_COMMIT)
        configs = (repo.config,)
        assert home._merge_run(repo.root, repo.session_dir(session), configs) == refused
        assert actions.merge_run(repo.root, session, config_paths=configs) == refused
    assert _git(repo.root, "for-each-ref", "refs/heads/main") == ""
    assert repo.record(session).merged is None


NO_MERGE_COMMIT = (
    "'main' has no commit, so a merge commit is impossible;"
    " merge with --method tasks, squash or ff_only instead"
)


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("method", ["tasks", "merge"])
def test_auto_merge_gives_the_branch_its_first_commit_or_says_why_not(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    capfd: pytest.CaptureFixture[str],
    backend: str,
    method: str,
) -> None:
    """The run's own end takes the same path as `sessions merge`."""
    repo = Repo(tmp_path, monkeypatch, backend=backend, merge_method=method, auto_merge=True)
    session = repo.session(TWO_TASKS)
    said = capfd.readouterr().err

    if method == "merge":
        assert f"auto_merge failed: {NO_MERGE_COMMIT}\n" in said
        assert _git(repo.root, "for-each-ref", "refs/heads/main") == ""
        assert repo.record(session).merged is None
        return
    assert f"auto_merged agent6/{session} into main (tasks) -> " in said
    assert repo.log() == ["0 Add the parser", "1 Add the printer"]
    assert _git(repo.root, "status", "--porcelain") == ""


def _commit_own(repo: Repo, name: str, text: str) -> str:
    """Commit one file on `main` as the operator, leaving the rest of the tree as it is."""
    path = repo.root / name
    kept = path.read_text(encoding="utf-8") if path.exists() else text
    path.write_text(text, encoding="utf-8")
    _git(repo.root, "add", "--", name)
    _git(repo.root, "-c", "user.name=o", "-c", "user.email=o@o", "commit", "-qm", "own")
    path.write_text(kept, encoding="utf-8")
    return _git(repo.root, "rev-parse", "main")


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("method", ["tasks", "squash", "merge"])
def test_a_branch_with_commits_of_its_own_takes_the_work_from_the_empty_tree(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, backend: str, method: str
) -> None:
    """The operator committed first, so the two histories share nothing."""
    repo = Repo(tmp_path, monkeypatch, backend=backend)
    session = repo.session(TWO_TASKS)
    own = _commit_own(repo, "notes.txt", "mine\n")

    assert repo.agent6("sessions", "merge", session, "--method", method) == 0

    assert _git(repo.root, "merge-base", own, "main") == own
    names = _git(repo.root, "ls-tree", "--name-only", "main").splitlines()
    assert names == ["notes.txt", "parser.py", "printer.py"]
    if method == "merge":
        tip = _git(repo.root, "rev-parse", f"agent6/{session}")
        assert _git(repo.root, "log", "-1", "--format=%P", "main").split() == [own, tip]
    else:
        made = {
            "tasks": ["1 Add the parser", "1 Add the printer"],
            "squash": ["1 Write the parser"],
        }
        assert repo.log() == ["0 own", *made[method]]
    assert _git(repo.root, "status", "--porcelain") == ""


@pytest.mark.parametrize("backend", BACKENDS)
def test_a_conflict_with_unrelated_history_names_the_flag_git_needs(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    capfd: pytest.CaptureFixture[str],
    backend: str,
) -> None:
    """Both sides added the file; plain `git merge` refuses two histories that share no commit."""
    repo = Repo(tmp_path, monkeypatch, backend=backend)
    session = repo.session(TWO_TASKS)
    own = _commit_own(repo, "parser.py", "parse = 'mine'\n")
    capfd.readouterr()

    assert repo.agent6("sessions", "merge", session) == 1

    said = capfd.readouterr().err
    assert f"CONFLICT: merging agent6/{session} into main hit conflicts in parser.py." in said
    command = f"git merge --squash --allow-unrelated-histories agent6/{session}"
    assert said.rstrip().endswith(command)
    assert _git(repo.root, "rev-parse", "main") == own
    assert repo.record(session).merged is None
    _git(repo.root, "stash", "-u")
    env = {"user.name": "o", "user.email": "o@o"}
    flags = [flag for key, value in env.items() for flag in ("-c", f"{key}={value}")]
    done = subprocess.run(
        ["git", "-C", str(repo.root), *flags, *command.split()[1:]],
        check=False,
        capture_output=True,
        text=True,
    )
    assert "CONFLICT (add/add): Merge conflict in parser.py" in done.stdout, done.stderr


def test_auto_merge_names_the_flag_git_needs_for_unrelated_history(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capfd: pytest.CaptureFixture[str]
) -> None:
    """The operator committed the same file while the session ran."""
    repo = Repo(tmp_path, monkeypatch, auto_merge=True)

    def reply(body: dict[str, Any]) -> launch_env.Reply:
        if all(message["role"] != "tool" for message in body["messages"]):
            return [_write("parser.py", "parse = 1\n")]
        _commit_own(repo, "parser.py", "parse = 'mine'\n")
        return _finish("Wrote it.")

    session = repo.session(reply)

    assert (
        f"auto_merge into main hit conflicts (parser.py); nothing was moved and agent6/{session}"
        " is intact. Merge by hand:\n"
        f"    git merge --allow-unrelated-histories agent6/{session}\n"
    ) in capfd.readouterr().err
    assert repo.log() == ["0 own"]


def test_a_missing_branch_no_checkout_is_on_is_still_refused(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capfd: pytest.CaptureFixture[str]
) -> None:
    """Only the branch a checkout is on may have no commit; a merge creates no other one."""
    repo = Repo(tmp_path, monkeypatch)
    session = repo.session(TWO_TASKS)
    capfd.readouterr()

    assert repo.agent6("sessions", "merge", session, "--into", "nope") == 2

    refusal = "target branch 'nope' does not exist; pass --into <existing-branch>."
    assert capfd.readouterr().err == f"REFUSING: {refusal}\n"
    assert _git(repo.root, "for-each-ref", "refs/heads/nope", "refs/heads/main") == ""


def test_a_merge_names_the_other_session_that_changed_the_same_path(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capfd: pytest.CaptureFixture[str]
) -> None:
    """Neither session records a base, and each changed the file all the same."""
    repo = Repo(tmp_path, monkeypatch)
    first = repo.session([[_write("parser.py", "parse = 1\n")], _finish("Wrote it.")])
    (repo.root / "parser.py").unlink()
    second = repo.session([[_write("parser.py", "parse = 2\n")], _finish("Wrote it again.")])
    capfd.readouterr()

    assert repo.agent6("sessions", "merge", second) == 0

    note = f"unmerged sessions that changed some of the same paths: {first} (parser.py)"
    assert note in capfd.readouterr().out


PARALLEL_REFUSAL = (
    "{0} starts each child from a commit, and this repository has none. Commit first"
    ' (`git add -- FILE... && git commit -m "initial commit"`), or run without {0}.'
)


@pytest.mark.parametrize(
    ("argv", "asked"),
    [
        (("--parallel", "2", "Write the parser."), "--parallel"),
        (("/parallel 2 -- Write the parser.",), "/parallel"),
        (("/parallel Write the parser. /parallel Write the printer.",), "/parallel"),
    ],
)
def test_a_run_that_opens_with_children_is_refused_before_any_session(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    capfd: pytest.CaptureFixture[str],
    argv: tuple[str, ...],
    asked: str,
) -> None:
    """No child could start: the session ended with git's own error for each of them."""
    repo = Repo(tmp_path, monkeypatch)
    repo.session([_finish("Nothing to do.")])
    before = repo.runs()
    capfd.readouterr()

    assert repo.agent6("run", *argv) == 2

    refusals = [r for r in capfd.readouterr().err.splitlines() if r.startswith("REFUSING")]
    assert refusals == [f"REFUSING: {PARALLEL_REFUSAL.format(asked)}"]
    assert repo.runs() == before


def test_a_hub_refuses_a_first_parallel_message_and_starts_nothing(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The terminal UI and the web start through `spawn_new_work`."""
    repo = Repo(tmp_path, monkeypatch)
    message = "/parallel Write the parser. /parallel Write the printer."

    assert spawn.spawn_new_work(repo.root, "run", message) == (
        None,
        PARALLEL_REFUSAL.format("/parallel"),
    )
    assert repo.runs() == []


NOTHING_DISPATCHED = (
    "[parallel] {} starts each child from a commit, and neither this session nor this"
    " repository has one. Nothing dispatched."
)


def _said(body: dict[str, Any]) -> str:
    return "\n".join(str(message.get("content")) for message in body["messages"])


def test_children_start_once_the_session_has_a_commit(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capfd: pytest.CaptureFixture[str]
) -> None:
    """The model's call and the operator's steer are refused while neither has a commit."""
    repo = Repo(tmp_path, monkeypatch)
    parent: list[dict[str, Any]] = []

    def reply(body: dict[str, Any]) -> launch_env.Reply:
        if "Write the parser." not in _said(body):
            wrote = any(message["role"] == "tool" for message in body["messages"])
            return _finish("Wrote it.") if wrote else [_write("child.py", "child = 1\n")]
        parent.append(body)
        (session,) = [d.name for d in repo.runs()]
        if len(parent) == 1:
            assert repo.agent6("steer", session, "/parallel Write child.py") == 0
        return [
            [("parallel", {"task": "Write child.py"})],
            [_write("parser.py", "parse = 1\n")],
            [("parallel", {"task": "Write child.py"})],
            [("read_background", {"id": f"{session}-p1-l1", "wait_s": 60})],
            [("update_task", {"id": "0002", "status": "passed"})],
            _finish("Wrote both."),
        ][min(len(parent), 6) - 1]

    session = repo.session(reply)

    assert NOTHING_DISPATCHED.format("the parallel tool") in _said(parent[1])
    logs = (repo.session_dir(session) / "logs.jsonl").read_text(encoding="utf-8")
    assert NOTHING_DISPATCHED.format("/parallel") in logs
    assert f'"dispatched": true, "children": ["{session}-p1-l1"]' in _said(parent[3])
    assert repo.agent6("sessions", "merge", session) == 0
    assert _git(repo.root, "ls-tree", "--name-only", "main").split() == ["child.py", "parser.py"]
    assert repo.log()[0].startswith("0 ")

# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""`[git.commit].checkpoint_message` styles at the loop's auto-commit."""

from __future__ import annotations

import dataclasses
import functools
import json
import pathlib
import subprocess
from typing import Any, Literal
from unittest import mock

import pytest

from agent6 import errors
from agent6.config import model as config_model
from agent6.harness import driver_parts, loop, loop_state, run_chain, run_checkpoint
from agent6.sessions import event_log, journal_tools
from agent6.tools import dispatch
from agent6.vcs.git import command as git_command
from agent6.vcs.git import history as git_history
from agent6.vcs.git import policy as git_policy
from agent6.vcs.git import read as git_read
from agent6.vcs.git import tree_read, worktree_ops
from agent6.vcs.gitoxide import helper as gitoxide_helper
from agent6.viewmodel import events, log_line, transcript


def _wf(
    tmp_path: pathlib.Path, style: str, provider: Any = None, logger: Any = print
) -> loop.Harness:
    cfg = config_model.Config.model_validate({"git": {"commit": {"checkpoint_message": style}}})
    worktree_ops.init_repo(tmp_path)
    return loop.Harness(
        build_parts=functools.partial(
            driver_parts.assemble,
            chain=run_chain.RunChain(
                tmp_path,
                ref="refs/agent6/test/head",
                identity=git_read.CommitIdentity(name="Test", email="test@example.com"),
            ),
            config=cfg,
            provider=provider or mock.MagicMock(),
        ),
        dispatcher=dispatch.ToolDispatcher(root=tmp_path, config=cfg),
        logger=logger,
    )


def _turn(text: str) -> loop_state.TurnState:
    return loop_state.TurnState(
        number=3, resp=mock.MagicMock(text=text), assistant=mock.MagicMock()
    )


def test_agent6_style_is_the_default_and_unchanged(tmp_path: pathlib.Path) -> None:
    wf = _wf(tmp_path, "agent6")
    got = wf.parts.checkpoints.subject(
        _turn("Add the unified write path.\nmore prose"), fallback="verify passed"
    )
    assert got == "agent6 turn 3: Add the unified write path."


def test_conventional_style_derives_from_the_chain(tmp_path: pathlib.Path) -> None:
    """The conventional subject comes from the chain's own delta, never the model's prose.

    A subject cut from the response read `test: i'll add one test that catches…`.
    """
    wf = _wf(tmp_path, "conventional")
    target = tmp_path / "src/agent6/config/write.py"
    target.parent.mkdir(parents=True)
    target.write_text("x = 1\n")
    got = wf.parts.checkpoints.subject(
        _turn("I'll add the unified write path."), fallback="checkpoint"
    )
    assert got == "feat(config): update src/agent6/config/write.py"


def test_model_style_uses_the_provider_text(tmp_path: pathlib.Path) -> None:
    provider = mock.MagicMock()
    provider.call.return_value = mock.MagicMock(text=" fix: tighten the resolver \n")
    wf = _wf(tmp_path, "model", provider=provider)
    got = wf.parts.checkpoints.subject(_turn("prose"), fallback="verify passed")
    assert got == "fix: tighten the resolver"


def test_model_style_degrades_to_agent6_with_a_warning(tmp_path: pathlib.Path) -> None:
    provider = mock.MagicMock()
    provider.call.side_effect = RuntimeError("no endpoint")
    logged: list[str] = []
    wf = _wf(tmp_path, "model", provider=provider, logger=logged.append)
    got = wf.parts.checkpoints.subject(_turn("Fix the thing."), fallback="verify passed")
    assert got == "agent6 turn 3: Fix the thing."
    assert any("model commit message failed (RuntimeError: no endpoint)" in m for m in logged)


@pytest.mark.parametrize("style", ["agent6", "conventional"])
def test_each_checkpoint_subject_names_only_its_delta(tmp_path: pathlib.Path, style: str) -> None:
    """The second checkpoint names its one new file, not the run's cumulative changes."""
    wf = _wf(tmp_path, style)
    (tmp_path / "first.py").write_text("first = 1\n")
    first_subject = wf.parts.checkpoints.subject(_turn(""), fallback="checkpoint")
    first = wf.parts.checkpoints.commit(first_subject, turn=3)
    assert first
    (tmp_path / "second.py").write_text("second = 2\n")
    second_subject = wf.parts.checkpoints.subject(
        _turn("<thinking>done</thinking>"), fallback="checkpoint"
    )
    second = wf.parts.checkpoints.commit(second_subject, turn=4)
    assert second
    row = tree_read.list_run_commits(tmp_path, first, second)[0]
    assert "second.py" in row.subject
    assert "first.py" not in row.subject and "2 files" not in row.subject


@pytest.mark.parametrize("style", ["agent6", "conventional"])
def test_empty_prose_names_the_number_of_changed_files(tmp_path: pathlib.Path, style: str) -> None:
    """A tool-only checkpoint still says how much it changes."""
    wf = _wf(tmp_path, style)
    (tmp_path / "one.py").write_text("one = 1\n")
    (tmp_path / "two.py").write_text("two = 2\n")
    assert "2 files" in wf.parts.checkpoints.subject(_turn(""), fallback="checkpoint")


def test_a_pure_rename_is_a_refactor(tmp_path: pathlib.Path) -> None:
    """An identical blob at a new path is a rename, not a feature or fix."""
    wf = _wf(tmp_path, "conventional")
    (tmp_path / "old.py").write_text("value = 1\n")
    assert wf.parts.chain.commit("base")
    (tmp_path / "old.py").rename(tmp_path / "new.py")
    assert wf.parts.chain.name_status() == (("R100", "new.py"),)
    assert wf.parts.checkpoints.subject(_turn("Rename the module."), fallback="checkpoint") == (
        "refactor: update new.py"
    )


@pytest.mark.parametrize("length", [8000, 8001])
def test_the_checkpoint_records_whether_the_decoded_patch_was_cut(
    tmp_path: pathlib.Path, length: int
) -> None:
    """A multibyte patch exactly at the character limit is complete."""
    repo = tmp_path / "repo"
    repo.mkdir()
    wf = _wf(repo, "agent6")
    (repo / "a").write_text("é\n")
    sample = wf.parts.chain.commit("sample")
    assert sample
    overhead = len(tree_read.commit_diff(repo, sample)) - 1
    (repo / "b").write_text("é" * (length - overhead) + "\n")
    logs = tmp_path / "logs.jsonl"
    sha = dataclasses.replace(wf.parts.checkpoints, emit=event_log.EventSink(logs).emit).commit(
        "work", turn=1
    )
    full = tree_read.commit_diff(repo, sha)
    assert len(full) == length
    committed, diff = map(json.loads, logs.read_text().splitlines())
    assert committed["sha"] == diff["sha"] == sha
    assert diff["patch"] == full[:8000]
    assert diff["truncated"] is (length > 8000)
    assert diff["error"] == ""


@pytest.mark.parametrize(
    ("before", "after", "size"),
    [
        ({"f.py": b"a\nc\n"}, {"f.py": b"a\nb\nc\n"}, "1 line"),
        ({"f.py": b"a\n"}, {"f.py": b"b\n"}, "2 lines"),
        # Neither file ends in a newline, so git adds a line that marks it.
        ({"f.py": b"a"}, {"f.py": b"b"}, "2 lines"),
        # The changed text reads `--- note` and `+++i` in the patch, as a file's head does.
        ({"f.c": b"-- note\n"}, {"f.c": b"++i\n", "g.c": b"x\n"}, "3 lines"),
        ({"f.py": b"a\n" * 40}, {"f.py": b"b\n" + b"a\n" * 38 + b"c\n"}, "4 lines"),
        ({"f.png": b"\x00a\n"}, {"f.png": b"\x00b\n"}, "0 lines"),
        ({"f.sh": b"a\n"}, {}, "0 lines"),  # a mode change alone
        # The journal keeps 8,000 characters of this patch, which hold less than half of its lines.
        ({}, {"f.py": b"a\n" * 5000}, "5000 lines"),
    ],
    ids=["added", "replaced", "no-newline", "head-like", "two-hunks", "binary", "mode", "cut"],
)
def test_a_commits_size_is_its_added_and_removed_lines(
    tmp_path: pathlib.Path, before: dict[str, bytes], after: dict[str, bytes], size: str
) -> None:
    """Every line of the patch text counted, so a one-line change read `7 lines`."""
    repo = tmp_path / "repo"
    repo.mkdir()
    wf = _wf(repo, "agent6")
    for name, content in before.items():
        (repo / name).write_bytes(content)
    wf.parts.chain.commit("before")
    for name, content in after.items():
        (repo / name).write_bytes(content)
    if not after:
        (repo / "f.sh").chmod(0o755)
    sha = wf.parts.chain.commit("after")
    assert sha
    logs = tmp_path / "logs.jsonl"
    event_log.EventSink(logs).emit(run_checkpoint.diff_event(repo, sha))
    row = json.loads(logs.read_text())
    assert log_line.format_log_line(row).partition("diff.updated")[2].strip() == size
    (item,) = transcript.fold_transcript([row])
    assert item.detail == " · ".join(filter(None, (sha[:12], size)))


@pytest.mark.parametrize("backend", ["git", "gitoxide"])
def test_a_commits_counts_are_gits_own(
    tmp_path: pathlib.Path, backend: Literal["git", "gitoxide"]
) -> None:
    """A root counts from the empty tree, a merge from its first parent, a binary file as 0."""
    if backend == "gitoxide" and not gitoxide_helper.HELPER.is_file():
        pytest.skip("the agent6-gitoxide helper is not built")

    def git(*args: str) -> str:
        return subprocess.run(
            ["git", "-C", str(tmp_path), *args], check=True, capture_output=True, text=True
        ).stdout.strip()

    def commit(message: str) -> str:
        git("add", "-A")
        git("commit", "-q", "-m", message)
        return git("rev-parse", "HEAD")

    git("init", "-q", "-b", "main")
    text = "".join(f"line {n}\n" for n in range(20))
    (tmp_path / "old.py").write_text(text)
    (tmp_path / "image.png").write_bytes(b"\x00one\n")
    root = commit("root")
    git("mv", "old.py", "new.py")
    (tmp_path / "new.py").write_text(text.replace("line 3\n", "changed\nadded\n"))
    (tmp_path / "image.png").write_bytes(b"\x00two\n")
    renamed = commit("rename")
    git("checkout", "-q", "-b", "side", root)
    (tmp_path / "side.txt").write_text("a\nb\n")
    commit("side")
    git("checkout", "-q", "main")
    git("merge", "-q", "--no-ff", "-m", "merge", "side")
    merge = git("rev-parse", "HEAD")
    with git_policy.use(git_policy.GitPolicy(backend=backend)):
        counted = {sha: run_checkpoint.diff_event(tmp_path, sha) for sha in (root, renamed, merge)}
    for sha, base, counts in (
        (root, tree_read.empty_tree(tmp_path), (20, 0)),
        (renamed, root, (2, 1)),
        (merge, renamed, (2, 0)),
    ):
        rows = [row.split("\t") for row in git("diff", "--numstat", "-M", base, sha).splitlines()]
        said = tuple(sum(int(row[side]) for row in rows if row[side] != "-") for side in (0, 1))
        assert (counted[sha].additions, counted[sha].deletions) == said == counts


def test_a_failed_count_keeps_the_patch(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    wf = _wf(tmp_path, "agent6")
    (tmp_path / "f.py").write_text("a\nb\n")
    sha = wf.parts.chain.commit("add")
    assert sha

    def fail(*_args: object) -> None:
        raise errors.GitError("git diff-tree: no")

    monkeypatch.setattr(git_history, "changed_files", fail)
    event = run_checkpoint.diff_event(tmp_path, sha)
    assert (event.additions, event.deletions, event.error) == (None, None, "")
    assert "+b" in event.patch
    assert log_line.diff_summary(event.model_dump()) == "2 lines"


def test_checkpoint_diff_keeps_the_missing_objects_reason(tmp_path: pathlib.Path) -> None:
    """A failed git show records the diagnostic instead of claiming an empty patch."""
    worktree_ops.init_repo(tmp_path)
    sha = "f" * 40
    logs = tmp_path / "logs.jsonl"
    event_log.EventSink(logs).emit(run_checkpoint.diff_event(tmp_path, sha))
    row = json.loads(logs.read_text())
    assert row["sha"] == sha and row["patch"] == "" and row["truncated"] is False
    assert row["error"] == f"fatal: bad object {sha}"
    event = events.parse_event(row)
    assert isinstance(event, journal_tools.DiffUpdated) and event.error == row["error"]


@pytest.mark.parametrize("recorded", [None, "3", 3.0, True])
def test_a_diff_rows_counts_are_whole_numbers_or_none(recorded: object) -> None:
    row = {"type": "diff.updated", "sha": "abc", "patch": "", "additions": 3, "deletions": 0}
    event = events.parse_event(row)
    assert isinstance(event, journal_tools.DiffUpdated)
    assert (event.additions, event.deletions) == (3, 0)
    event = events.parse_event({**row, "additions": recorded, "deletions": recorded})
    assert isinstance(event, journal_tools.DiffUpdated)
    assert (event.additions, event.deletions) == (None, None)


def test_older_checkpoint_diff_has_no_error() -> None:
    """An empty patch from an older journal implies no recorded failure."""
    event = events.parse_event({"type": "diff.updated", "sha": "abc", "patch": ""})
    assert isinstance(event, journal_tools.DiffUpdated) and event.error == ""


@pytest.mark.parametrize("name", ["with\ttab.py", "with\nnewline.py"])
def test_checkpoint_paths_keep_filename_separators(tmp_path: pathlib.Path, name: str) -> None:
    """Tabs and newlines inside a filename do not split or quote the chain's path."""
    wf = _wf(tmp_path, "conventional")
    (tmp_path / name).write_text("value = 1\n")
    assert wf.parts.chain.name_status() == (("A", name),)


def test_checkpoint_timeout_omits_argv(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The timeout reason does not include the command line."""
    worktree_ops.init_repo(tmp_path)
    monkeypatch.setattr(git_command, "GIT_TIMEOUT_S", 0)
    reason = run_checkpoint.diff_event(tmp_path, "f" * 40).error
    assert "timed out" in reason and "--format" not in reason


@pytest.mark.parametrize("stderr", ["", "fatal: missing", pytest.param("a" * 2001, id="cut")])
def test_checkpoint_failure_omits_partial_patch(tmp_path: pathlib.Path, stderr: str) -> None:
    """A patch on stdout cannot enter the diagnostic, even without stderr."""
    worktree_ops.init_repo(tmp_path)
    result = (["git", "show"], 1, b"private patch", stderr.encode())
    with mock.patch.object(git_command, "spawn", return_value=result):
        reason = run_checkpoint.diff_event(tmp_path, "f" * 40).error
    assert reason == ("a" * 1999 + "…" if len(stderr) > 2000 else stderr or "exit 1")


def test_gitoxide_failure_reaches_the_checkpoint_log(tmp_path: pathlib.Path) -> None:
    """A missing object from the helper must not turn into a successful empty patch."""
    from agent6.vcs.git import policy
    from agent6.vcs.gitoxide import helper

    if not helper.HELPER.is_file():
        pytest.skip("the agent6-gitoxide helper is not built")
    worktree_ops.init_repo(tmp_path)
    logs = tmp_path / "logs.jsonl"
    sha = "f" * 40
    with policy.use(policy.GitPolicy(backend="gitoxide")):
        event_log.EventSink(logs).emit(run_checkpoint.diff_event(tmp_path, sha))
    row = json.loads(logs.read_text())
    assert row["patch"] == "" and row["truncated"] is False
    assert sha in row["error"] and "gitoxide" in row["error"]

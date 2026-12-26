# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""A merge writes the titles its confirm showed, and a typed title replaces the commit's own."""

from __future__ import annotations

import pathlib
from typing import Any

import pytest

from agent6 import paths
from agent6.app import merge_message, merge_plan
from agent6.sessions import event_log, journal
from agent6.sessions import layout as sessions_layout
from agent6.vcs.git import ref_read
from tests.unit import test_merge_tasks as tasks_env

SID = "run-TITLE1"
TASK = "The test suite fails. Fix the parser."
MODEL = "Parse every row\n\nThe parser skipped the last row."


def _git(repo: pathlib.Path, *args: str) -> str:
    return tasks_env._git(repo, *args)


def _run(repo: pathlib.Path, *, style: str = "agent6", method: str = "tasks") -> None:
    """Record a finished run of two subtasks and one commit outside them, unmerged."""
    base = tasks_env._repo(repo)
    config = paths.repo_config_path(repo)
    config.parent.mkdir(parents=True, exist_ok=True)
    config.write_text(
        f'[git]\nmerge_method = "{method}"\n[git.commit]\nsquash_message = "{style}"\n',
        encoding="utf-8",
    )
    layout = tasks_env._session(repo, SID, base)
    text = layout.manifest_path.read_text(encoding="utf-8")
    layout.manifest_path.write_text(text.replace("two tasks", TASK), encoding="utf-8")
    sink = event_log.EventSink(layout.logs_path)
    sink.emit(journal.SessionStart(execution_id="e1", session_id=SID, mode="run", user_task=TASK))
    sink.emit(
        journal.SessionStop(
            execution_id="e1",
            reason="finish_session",
            turns=3,
            summary="Fixed the parser.",
            verification="not_applicable",
        )
    )
    parser, cli = tasks_env._subtasks(layout, "Add the parser", "Wire it into the CLI")
    ref = ref_read.chain_ref_for(SID)
    tasks_env._checkpoint(repo, ref, base, "parser.py", parser.id)
    tasks_env._checkpoint(repo, ref, base, "cli.py", cli.id)
    tasks_env._checkpoint(repo, ref, base, "notes.md", None)


def _dir(repo: pathlib.Path) -> pathlib.Path:
    return sessions_layout.SessionLayout(paths.state_dir(repo), SID).session_dir


def _titles(repo: pathlib.Path) -> tuple[str | None, ...]:
    return merge_plan.merge_titles(repo, _dir(repo), config_paths=())


def _merge(repo: pathlib.Path, *titles: str) -> tuple[int, str]:
    end, said = merge_plan.merge_session_dir(
        repo, _dir(repo), method=None, config_paths=(), titles=titles
    )
    return end.code, said


def _messages(repo: pathlib.Path) -> list[str]:
    """Return the messages of the commits the merge wrote on `main`, oldest first."""
    log = _git(repo, "log", "--reverse", "--first-parent", "--format=%B%x00", "main")
    return [message.strip("\n") for message in log.split("\0")][1:-1]


@pytest.fixture
def model_calls(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """Answer each model-written message with one text, and record the tasks it was asked for."""
    calls: list[str] = []

    def written(*_args: object, task: str, **_kw: object) -> str:
        calls.append(task)
        return MODEL

    monkeypatch.setattr(merge_message, "model_squash_message", written)
    return calls


CASES = [
    ("tasks", "agent6", ("Add the parser", "Wire it into the CLI", "The test suite fails")),
    ("tasks", "conventional", ("Add the parser", "Wire it into the CLI", "docs: ")),
    ("tasks", "combine", ("Add the parser", "Wire it into the CLI", "Squashed commit of")),
    ("tasks", "model", (None, None, None)),
    ("squash", "agent6", ("The test suite fails",)),
    ("squash", "conventional", ("",)),
    ("squash", "combine", ("Squashed commit of the following:",)),
    ("squash", "model", (None,)),
    ("merge", "agent6", (f"Merge refs/agent6/{SID}/head",)),
    ("merge", "model", (f"Merge refs/agent6/{SID}/head",)),
    ("ff_only", "agent6", ()),
]


@pytest.mark.parametrize(("method", "style", "starts"), CASES)
def test_the_preview_lists_the_titles_the_merge_then_writes(
    tmp_path: pathlib.Path,
    model_calls: list[str],
    method: str,
    style: str,
    starts: tuple[str | None, ...],
) -> None:
    """The preview calls no model and moves nothing: no ref, no index, no file, no object."""
    _run(tmp_path, style=style, method=method)
    look = ("for-each-ref",), ("status", "--porcelain"), ("count-objects", "-v"), ("ls-files", "-s")
    before = [_git(tmp_path, *args) for args in look]

    titles = _titles(tmp_path)

    assert [_git(tmp_path, *args) for args in look] == before
    assert model_calls == []
    assert len(titles) == len(starts)
    for title, start in zip(titles, starts, strict=True):
        assert (title is None) if start is None else (title or "").startswith(start)

    code, said = _merge(tmp_path)

    assert code == 0, said
    if method == "ff_only":
        assert _git(tmp_path, "rev-parse", "main") == _git(
            tmp_path, "rev-parse", ref_read.chain_ref_for(SID)
        )
        return
    written = [message.partition("\n")[0] for message in _messages(tmp_path)]
    expected = [title or MODEL.partition("\n")[0] for title in titles]
    assert written == expected


@pytest.mark.parametrize(
    ("method", "style"), [(m, s) for m, s, _ in CASES if m not in ("ff_only", "merge")]
)
def test_a_typed_title_is_the_first_line_over_the_same_body(
    tmp_path: pathlib.Path, model_calls: list[str], method: str, style: str
) -> None:
    """Two repositories hold the same run; one merges as it is, one with its last title typed."""
    messages: list[list[str]] = []
    typed = "Fix: the parser reads " + "every row, " * 9 + "the last one too"
    for name in ("own", "typed"):
        repo = tmp_path / name
        repo.mkdir()
        _run(repo, style=style, method=method)
        count = len(_titles(repo))
        code, said = _merge(repo, *([""] * (count - 1) + [typed] if name == "typed" else []))
        assert code == 0, said
        messages.append(_messages(repo))

    own, changed = messages
    assert len(changed) == len(own)
    assert changed[:-1] == own[:-1]
    assert changed[-1].partition("\n")[0] == typed  # as typed, with no cut
    if style != "combine":  # its log names each commit, whose sha differs per repository
        assert changed[-1].partition("\n")[2] == own[-1].partition("\n")[2]
    assert "\n" in own[-1]
    assert len(model_calls) == (2 * len(own) if style == "model" else 0)


def test_a_changed_second_title_leaves_the_first_commit_alone(tmp_path: pathlib.Path) -> None:
    _run(tmp_path)
    assert _merge(tmp_path, "", "Call the parser from the CLI", "")[0] == 0
    assert _messages(tmp_path)[:2] == [
        "Add the parser\n\nAdd the parser is in place",
        "Call the parser from the CLI\n\nWire it into the CLI is in place",
    ]


@pytest.mark.parametrize(
    ("method", "titles", "refusal"),
    [
        ("tasks", ("a", "b"), "2 titles for a merge that writes 3 commits; nothing merged"),
        ("squash", ("a", "b"), "2 titles for a merge that writes 1 commit; nothing merged"),
        ("ff_only", ("a",), "1 title for a merge that writes no commit; nothing merged"),
    ],
)
def test_titles_for_another_number_of_commits_are_refused(
    tmp_path: pathlib.Path,
    model_calls: list[str],
    method: str,
    titles: tuple[str, ...],
    refusal: str,
) -> None:
    """The session's commits changed since the dialog: no ref, no stamp and no model call."""
    _run(tmp_path, style="model", method=method)
    refs = _git(tmp_path, "for-each-ref")

    assert _merge(tmp_path, *titles) == (1, f"ERROR: {refusal}")

    assert _git(tmp_path, "for-each-ref") == refs
    assert "merged" not in (_dir(tmp_path) / "manifest.json").read_text(encoding="utf-8")
    assert model_calls == []


def test_titles_sent_after_the_merge_are_refused_and_an_untouched_dialog_is_not(
    tmp_path: pathlib.Path,
) -> None:
    """Another surface merged the run first, so this merge writes no commit."""
    _run(tmp_path)
    assert _merge(tmp_path)[0] == 0
    assert _titles(tmp_path) == ()

    refusal = "3 titles for a merge that writes no commit; nothing merged"
    assert _merge(tmp_path, "", "x", "") == (1, f"ERROR: {refusal}")
    code, said = _merge(tmp_path)
    assert (code, "nothing left to merge" in said) == (0, True)


def test_a_range_the_target_already_holds_has_no_title(tmp_path: pathlib.Path) -> None:
    """The operator committed the first subtask's file by hand: its range adds nothing."""
    _run(tmp_path)
    (tmp_path / "parser.py").write_text("parser.py\n", encoding="utf-8")
    _git(tmp_path, "add", "parser.py")
    _git(tmp_path, "commit", "-qm", "mine")

    assert _titles(tmp_path) == ("Wire it into the CLI", "The test suite fails")
    assert _merge(tmp_path, "Call the parser", "")[0] == 0
    first_lines = [message.partition("\n")[0] for message in _messages(tmp_path)]
    assert first_lines == ["mine", "Call the parser", "The test suite fails"]


def test_a_merge_that_conflicts_previews_no_title_and_still_says_so(
    tmp_path: pathlib.Path,
) -> None:
    """It writes no commit; with titles sent, the conflict is the answer."""
    _run(tmp_path)
    (tmp_path / "cli.py").write_text("mine\n", encoding="utf-8")
    _git(tmp_path, "add", "cli.py")
    _git(tmp_path, "commit", "-qm", "mine")

    assert _titles(tmp_path) == ()
    for sent in ((), ("", "x", "")):
        code, said = _merge(tmp_path, *sent)
        assert (code, "hit conflicts in cli.py" in said) == (1, True)


def test_a_preview_adopts_no_orphaned_child(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The merge itself fetches the child's commits; the dialog only reads."""
    _run(tmp_path)

    def adopt(*_args: Any) -> str:
        raise AssertionError("the preview fetched a child's commits")

    monkeypatch.setattr(merge_plan.worktrees, "adopt_orphan_child", adopt)
    assert len(_titles(tmp_path)) == 3

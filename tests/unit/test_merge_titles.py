# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""A merge writes the titles its confirm showed, and a typed title replaces the commit's own."""

from __future__ import annotations

import json
import os
import pathlib
from collections.abc import Callable
from typing import Any

import pytest

from agent6 import paths
from agent6.app import merge_message, merge_plan
from agent6.sessions import event_log, journal, process
from agent6.sessions import layout as sessions_layout
from agent6.vcs.git import ref_read
from tests import review_helpers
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
            last_turn=3,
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


def _preview(repo: pathlib.Path) -> merge_plan.MergePreview:
    return merge_plan.merge_preview(repo, _dir(repo), config_paths=())


def _titles(repo: pathlib.Path) -> tuple[str | None, ...]:
    return _preview(repo).titles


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


def _record(repo: pathlib.Path, **changes: object) -> None:
    path = _dir(repo) / "manifest.json"
    record = json.loads(path.read_text(encoding="utf-8"))
    path.write_text(json.dumps({**record, **changes}), encoding="utf-8")


def _configure(repo: pathlib.Path, text: str) -> None:
    paths.repo_config_path(repo).write_text(text, encoding="utf-8")


@pytest.mark.parametrize(
    ("method", "titles"),
    [("tasks", ("Test the parser", "Document the parser")), ("squash", ("Document the parser",))],
)
def test_the_steer_titles_only_the_work_outside_subtasks_after_a_merge(
    tmp_path: pathlib.Path, method: str, titles: tuple[str, ...]
) -> None:
    """A subtask before the untitled range does not bring back the original task's title."""
    base = tasks_env._repo(tmp_path)
    layout = tasks_env._session(tmp_path, SID, base)
    ref = ref_read.chain_ref_for(SID)
    tip = tasks_env._checkpoint(tmp_path, ref, base, "parser.py", None)
    assert _merge(tmp_path)[0] == 0

    _configure(tmp_path, f'[git]\nmerge_method = "{method}"\n')
    _record(tmp_path, continued_task="Document the parser. Include a test.")
    (test,) = tasks_env._subtasks(layout, "Test the parser")
    tasks_env._checkpoint(tmp_path, ref, tip, "test_parser.py", test.id)
    tasks_env._checkpoint(tmp_path, ref, tip, "guide.md", None)

    preview = _titles(tmp_path)
    assert _merge(tmp_path)[0] == 0
    written = _messages(tmp_path)[1:]
    assert tuple(message.splitlines()[0] for message in written) == preview == titles
    assert written[-1].endswith("- agent6 turn: guide.md")
    assert "continued:" not in written[-1]


def _journal(repo: pathlib.Path, *rows: dict[str, Any]) -> None:
    with (_dir(repo) / "logs.jsonl").open("a", encoding="utf-8") as log:
        log.writelines(json.dumps(row) + "\n" for row in rows)


def _conflict(repo: pathlib.Path) -> None:
    (repo / "parser.py").write_text("the operator's own\n", encoding="utf-8")
    _git(repo, "add", "parser.py")
    _git(repo, "commit", "-qm", "clash")


def _worktree_conflict(repo: pathlib.Path) -> None:
    _conflict(repo)
    _record(repo, worktree=str(repo.parent / "tree"))


def _no_branch(repo: pathlib.Path) -> None:
    _git(repo, "update-ref", "-d", ref_read.chain_ref_for(SID))
    _record(repo, run_branch=None)


def _open_blocks(repo: pathlib.Path) -> None:
    _configure(repo, '[review]\nblock_on = "any"\n')
    _journal(repo, *review_helpers.panel_rows(block=1))


def _moved_target(repo: pathlib.Path) -> None:
    _configure(repo, '[git]\nmerge_method = "ff_only"\n')
    _git(repo, "commit", "-q", "--allow-empty", "-m", "main moves on")


def _target_without_a_commit(repo: pathlib.Path) -> None:
    _configure(repo, '[git]\nmerge_method = "merge"\n')
    _git(repo, "checkout", "-q", "--orphan", "fresh")
    _record(repo, base_branch="fresh")


_REFUSED: dict[str, tuple[Callable[[pathlib.Path], object], str]] = {
    "a conflict": (_conflict, "CONFLICT: merging refs/agent6/"),
    "a conflict in a worktree": (_worktree_conflict, f"agent6 resume {SID} --merge main"),
    "a live worker": (lambda r: process.write_worker_pid(_dir(r), os.getpid()), "is still live"),
    "an undone session": (
        lambda r: _journal(r, {"type": "session.stop", "reason": "undone"}),
        "was taken back by /undo",
    ),
    "a model that manages git": (lambda r: _record(r, git_control="model"), "[git].control"),
    "no branch": (_no_branch, "this session has no branch to merge"),
    "a detached start": (lambda r: _record(r, base_branch=""), "no base branch"),
    "a missing target": (lambda r: _record(r, base_branch="gone"), "'gone' does not exist"),
    "a config that does not load": (lambda r: _configure(r, "[bogus]\n"), "bogus"),
    "an unreadable manifest": (
        lambda r: (_dir(r) / "manifest.json").write_text("{", encoding="utf-8"),
        "could not read manifest",
    ),
    "open block findings": (_open_blocks, "open block findings: f0"),
    "unreadable review evidence": (
        lambda r: _journal(r, {"type": "review.panel", "panel_id": "broken"}),
        "cannot read review evidence",
    ),
    "ff_only on a branch that moved": (_moved_target, "fast-forward is impossible"),
    "merge on a branch with no commit": (_target_without_a_commit, "a merge commit is impossible"),
}
# The cases that the merge marks `REFUSING: `; it marks the others `ERROR: ` or `CONFLICT: `.
_MARKED = {
    "a detached start",
    "a live worker",
    "a missing target",
    "a model that manages git",
    "an undone session",
    "no branch",
}


def _held(repo: pathlib.Path) -> tuple[str, dict[pathlib.Path, bytes]]:
    """Return every ref of the repository and every file beside its object store."""
    roots = (repo, paths.state_dir(repo))
    files = {p: p.read_bytes() for root in roots for p in root.rglob("*") if p.is_file()}
    return _git(repo, "for-each-ref"), {p: b for p, b in files.items() if "objects" not in p.parts}


@pytest.mark.parametrize("case", _REFUSED)
def test_the_preview_gives_the_reason_that_the_merge_gives(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, case: str
) -> None:
    """A dialog offered these merges, and the reason came only after the click.

    The dialog's title says that the merge cannot happen, and the merge's `REFUSING: ` said it
    again under it.
    """
    repo = tmp_path / "repo"
    repo.mkdir()
    monkeypatch.chdir(repo)
    _run(repo)
    change, words = _REFUSED[case]
    change(repo)
    before = _held(repo)

    preview = _preview(repo)

    assert _held(repo) == before, "the preview moves no ref and writes no file"
    assert preview.refusal is not None and words in preview.refusal and preview.titles == ()
    end, said = merge_plan.merge_session_dir(repo, _dir(repo), method=None, config_paths=())
    assert (end.code != 0, said.removeprefix("REFUSING: ")) == (True, preview.refusal)
    assert said.startswith("REFUSING: ") == (case in _MARKED), said
    assert preview.resolve_with == end.resolve_with
    assert bool(preview.resolve_with) == (case == "a conflict in a worktree")


def test_the_preview_names_a_missing_identity_and_a_ref_that_went(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Two refusals that a repository alone does not set up."""
    repo = tmp_path / "repo"
    repo.mkdir()
    monkeypatch.chdir(repo)
    _run(repo)
    with monkeypatch.context() as patch:

        def gone(*_args: object) -> merge_plan.CommitsRef:
            return merge_plan.CommitsRef("agent6/gone", reason="", base="")

        patch.setattr(merge_plan, "commits_ref", gone)
        ref = _preview(repo).refusal
        assert ref is not None and "'agent6/gone' no longer exists" in ref
        assert _merge(repo) == (2, ref)
    for key in ("user.name", "user.email"):
        _git(repo, "config", "--unset-all", key)
    for role in ("AUTHOR", "COMMITTER"):
        monkeypatch.delenv(f"GIT_{role}_NAME")
        monkeypatch.delenv(f"GIT_{role}_EMAIL")
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", os.devnull)
    monkeypatch.setenv("HOME", str(tmp_path))
    identity = _preview(repo).refusal
    assert identity is not None and "identity" in identity
    assert _merge(repo) == (2, identity)


def test_nothing_to_merge_is_no_refusal(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """No commit, a merge done before and a child not imported yet leave the dialog as it was."""
    repo = tmp_path / "repo"
    repo.mkdir()
    monkeypatch.chdir(repo)
    _run(repo)
    chain = ref_read.chain_ref_for(SID)
    tip = _git(repo, "rev-parse", chain).strip()
    base = json.loads((_dir(repo) / "manifest.json").read_text(encoding="utf-8"))["base_sha"]
    _git(repo, "update-ref", chain, base)
    assert _preview(repo) == merge_plan.MergePreview()  # a chain with no commit
    _git(repo, "update-ref", chain, tip)
    assert _merge(repo)[0] == 0
    _git(repo, "update-ref", "-d", chain)
    assert _preview(repo) == merge_plan.MergePreview()  # merged, its refs pruned
    lineage = {"group": "p-p1", "number": 1, "parent": "p"}
    _record(repo, merged=None, run_branch=f"agent6/{SID}", parallel=lineage)
    assert _preview(repo) == merge_plan.MergePreview()  # its parent died before the import

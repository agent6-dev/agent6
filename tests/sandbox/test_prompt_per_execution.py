# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""The system prompt of each execution, read from the requests of real sessions.

Each execution is one command line against a scripted endpoint. A test compares the system prompt
that one execution sent with the one that the next execution of the session sent.
"""

from __future__ import annotations

import pathlib
from collections.abc import Callable, Iterator, Sequence
from typing import Any

import pytest

from agent6 import paths
from agent6.context import memory
from agent6.graph import storage
from agent6.prompts import loop, notices
from agent6.sessions import layout
from agent6.ui import directive_actions
from agent6.ui.cli import entry
from tests import child_env, git_layouts, launch_env
from tests.sandbox.test_protect_workspace import _REVIEW, _SETUP, _commit_feature
from tests.sandbox.test_run_commands_auto import _rows, _session

_FULL = pytest.mark.needs_namespaces
# A text that no level decides is compared at `partial` too, which starts without namespaces.
_LEVELS = pytest.mark.parametrize("level", [pytest.param("full", marks=_FULL), "partial"])
_ID = "s-AAAAAA"
_RESUME = ("resume", _ID, "--steer", "again")

type _Execute = Callable[..., list[dict[str, Any]]]


def _start(verb: str, task: str = "Look around") -> tuple[str, ...]:
    return (verb, "--session-id", _ID, task)


@pytest.fixture
def execute(tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[_Execute]:
    """Return a runner of one execution, given its command line, that returns what it sent.

    The model writes a summary when asked for one, and ends the execution at once otherwise. With
    `types` it reads README.md first, while the operator types that line into the session.
    A start with `/review` dispatches a reviewer, which is another session with its own execution
    and system prompt. Its model answers at a second endpoint, so the runner returns the requests
    of the one execution alone.
    """
    child_env.init_repo(tmp_path / "repo")
    monkeypatch.chdir(tmp_path / "repo")
    monkeypatch.setenv("AGENT6_DETACHED_AWAY", "approve")
    lines: list[str] = []
    answers: list[tuple[bool, str]] = []

    def reply(request: dict[str, Any]) -> launch_env.Reply:
        if lines:
            answers.append(directive_actions.submit_composer_line(_session(), lines.pop()))
            return ("read_file", {"path": "README.md"})
        if request["messages"][-1]["content"].startswith(notices.Topic.RESTART.opener):
            return "A summary."
        tools = {tool["function"]["name"] for tool in request["tools"]}
        if "finish_planning" in tools:
            return ("finish_planning", {"summary": "Planned.", "plan_markdown": "1. Do it."})
        return launch_env.FINISH if "finish_session" in tools else "Done."

    with (
        launch_env.scripted_provider(reply_for=reply) as (url, sent),
        launch_env.scripted_provider(("Done.",)) as (reviewer_url, _reviewed),
    ):

        def run(
            argv: Sequence[str],
            config: str = "",
            *,
            level: str = "full",
            gate: str = "[]",
            types: str = "",
        ) -> list[dict[str, Any]]:
            path = paths.global_config_path()
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(
                f'[providers.p]\nbackend = "openai"\nbase_url = "{url}"\nauth_style = "none"\n'
                f'[providers.r]\nbackend = "openai"\nbase_url = "{reviewer_url}"\n'
                'auth_style = "none"\n'
                '[models.default]\nmodel = "p/m"\n[models.reviewer]\nmodel = "r/m"\n'
                '[review]\nwhen = "never"\n'
                f"[harness.verify]\ncommand = {gate}\n"
                f'[sandbox]\nisolation = "{level}"\n{config}'
            )
            sent.clear()
            lines[:] = [types] if types else []
            assert entry.run_guarded(lambda: entry.main(list(argv))) == 0
            assert all(did for did, _said in answers), answers
            return list(sent)

        yield run


def _prompt(sent: list[dict[str, Any]]) -> str:
    """Return the system prompt of an execution, the same one in each of its requests."""
    (prompt,) = {request["messages"][0]["content"] for request in sent}
    return prompt


def _told(request: dict[str, Any]) -> list[str]:
    """Return the user messages of a request, the harness notices among them."""
    return [m["content"] for m in request["messages"] if m["role"] == "user"]


# --- the rules of this execution ---------------------------------------------------------------


@_FULL
@pytest.mark.parametrize("words", [("auto", "off"), ("off", "auto")], ids=" then ".join)
def test_an_ask_reads_whether_its_own_commands_can_write_the_workspace(
    execute: _Execute, words: tuple[str, str]
) -> None:
    """A resume read what the first execution's jail allowed, in both directions."""
    notes = {"auto": loop.READONLY_COMMAND_NOTE_PROTECTED, "off": loop.READONLY_COMMAND_NOTE}
    first, then = (
        _prompt(execute(argv, f'protect_workspace = "{word}"\n'))
        for argv, word in zip((_start("ask"), _RESUME), words, strict=True)
    )
    assert notes[words[0]] in first
    assert then == first.replace(notes[words[0]], notes[words[1]]) != first


@_FULL
def test_a_review_that_set_up_its_worktree_reads_its_next_executions_as_protected(
    execute: _Execute,
) -> None:
    """The first execution runs the setup command, so it can write; the later ones have none."""
    _commit_feature()
    first, second, third = (
        _prompt(execute(argv, _SETUP)) for argv in (_start("ask", _REVIEW), _RESUME, _RESUME)
    )
    note = loop.READONLY_COMMAND_NOTE
    assert note in first
    assert second == first.replace(note, loop.READONLY_COMMAND_NOTE_PROTECTED) != first
    assert third == second


@_FULL
@pytest.mark.parametrize(
    ("verb", "text"),
    [("run", loop.NETWORK_RULE), ("ask", loop.READONLY_COMMAND_NOTE_PROTECTED)],
    ids=["run", "ask"],
)
def test_no_commands_takes_the_texts_on_commands_out_of_its_own_execution(
    execute: _Execute, verb: str, text: str
) -> None:
    """The denied execution read of commands, a network and a gate that it did not have."""
    first = _prompt(execute(_start(verb), gate='["true"]'))
    denied = _prompt(execute((*_RESUME, "--no-commands"), gate='["true"]'))
    assert text in first and "<verify-command>" in first
    assert text not in denied and "verify-command>" not in denied
    assert _prompt(execute(_RESUME, gate='["true"]')) == first


@_LEVELS
def test_a_changed_gate_is_the_one_in_the_prompt(execute: _Execute, level: str) -> None:
    """The prompt named the old gate, and the notice had to say so."""
    old, new = '["true"]', '["sh", "-c", "exit 0"]'
    first = _prompt(execute(_start("run"), level=level, gate=old))
    then = execute(_RESUME, level=level, gate=new)
    assert f"  argv: {old}\n" in first
    assert _prompt(then) == first.replace(f"  argv: {old}\n", f"  argv: {new}\n")
    changed = "This run's verify gate changed between executions"
    notice = f"{changed}: it was `true`, it is now `sh -c exit 0`."
    assert notices.render(notices.Topic.RESUME, notice) in _told(then[0])


@_LEVELS
def test_a_run_reads_whether_its_own_execution_commits(execute: _Execute, level: str) -> None:
    first = _prompt(execute(_start("run"), level=level))
    then = _prompt(execute(_RESUME, "[git]\ncommit_per_turn = false\n", level=level))
    assert loop.AUTO_COMMIT_RULE in first
    assert then == first.replace(loop.AUTO_COMMIT_RULE, loop.NO_AUTO_COMMIT_RULE)


def test_a_fork_in_a_linked_worktree_reads_the_git_rule_of_its_own_checkout(
    execute: _Execute,
) -> None:
    """`.git` is read-only in the fork's checkout alone; the start they share stays the source's."""
    linked = '[git.worktree]\nkind = "linked"\n'
    source = _prompt(execute(_start("run"), linked, level="partial"))
    argv = ("fork", _ID, "--session-id", "f-BBBBBB", "--steer", "again")
    fork = _prompt(execute(argv, linked, level="partial"))
    assert loop.GIT_PROTECT_RULE in fork
    assert fork.replace(loop.GIT_PROTECT_RULE, "") == source
    assert "Repository: branch=main, head=" in source


@_LEVELS
def test_a_worktree_around_its_repository_reads_the_git_rule_at_full_alone(
    execute: _Execute, tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, level: str
) -> None:
    """Below `full` commands write the repository there, and the prompt said that they cannot."""
    base = tmp_path / "around"
    base.mkdir()
    made = git_layouts.make(base, "worktree around its repository")
    # A run beside an untracked repository that no rule ignores cannot make its last commit.
    with (made.common / "info/exclude").open("a", encoding="utf-8") as exclude:
        exclude.write("/main/\n")
    monkeypatch.chdir(made.workspace)
    prompt = _prompt(execute(_start("run"), level=level))
    assert (loop.GIT_PROTECT_RULE in prompt) is (level == "full")


@_LEVELS
def test_a_metric_set_while_a_run_works_is_in_the_prompt_of_its_resume(
    execute: _Execute, level: str
) -> None:
    metric = "minimize -- echo 3"
    first = _prompt(execute(_start("run"), level=level, types=f"/metric {metric}")[:1])
    then = execute(_RESUME, level=level)
    assert "<metric-command>" not in first
    assert "<metric-command>\n" in _prompt(then) and '  argv: ["echo", "3"]\n' in _prompt(then)
    assert any(f"The operator's current metric: {metric}" in text for text in _told(then[0]))


@_LEVELS
def test_an_agents_md_edited_between_executions_is_read_again(
    execute: _Execute, level: str
) -> None:
    rules = pathlib.Path("AGENTS.md")
    rules.write_text("Use tabs.\n")
    first = _prompt(execute(_start("ask"), level=level))
    rules.write_text("Use spaces.\n")
    then = _prompt(execute(_RESUME, level=level))
    assert "Use tabs.\n" in first
    assert then == first.replace("Use tabs.\n", "Use spaces.\n")


@_LEVELS
def test_a_resumed_review_keeps_the_rules_of_its_base(execute: _Execute, level: str) -> None:
    """The checkout is the reviewed branch: its AGENTS.md is under review and binds nothing."""
    repo = pathlib.Path.cwd()
    (repo / "AGENTS.md").write_text("A rule of the base.\n")
    child_env.git(repo, "add", "AGENTS.md")
    child_env.git(repo, "commit", "-qm", "rules")
    _commit_feature("A rule of the branch.\n")
    first = _prompt(execute(_start("ask", _REVIEW), level=level))
    assert "A rule of the base.\n" in first and "A rule of the branch.\n" not in first
    assert _prompt(execute(_RESUME, level=level)) == first


# --- what the first start saw ------------------------------------------------------------------


@_LEVELS
def test_a_memory_turned_on_later_is_indexed_once(execute: _Execute, level: str) -> None:
    """The first execution with a memory draws the index; the session keeps it from then on."""
    state = paths.state_dir(pathlib.Path.cwd())
    memory.add(state, "early", "An early fact.")
    off, on = '[harness]\nmemory = "off"\n', ""
    without = _prompt(execute(_start("run"), off, level=level))
    drawn = _prompt(execute(_RESUME, on, level=level))
    assert "<memory>" not in without
    assert "- early: An early fact." in drawn
    memory.add(state, "late", "A late fact.")
    assert _prompt(execute(_RESUME, on, level=level)) == drawn
    assert _prompt(execute(_RESUME, off, level=level)) == without
    assert _prompt(execute(_RESUME, on, level=level)) == drawn


@_LEVELS
@pytest.mark.parametrize("verb", ["run", "ask", "plan"])
def test_an_unchanged_resume_sends_the_same_prompt_and_opens_no_second_task(
    execute: _Execute, level: str, verb: str
) -> None:
    """A commit, a file and a fact that came since the first start are not in the prompt."""
    repo = pathlib.Path.cwd()
    include = '[git]\ndirty_tree = "include"\n'
    skill = paths.data_dir() / "skills" / "tidy" / "SKILL.md"
    skill.parent.mkdir(parents=True)
    skill.write_text("---\nname: tidy\ndescription: Use to tidy.\n---\nTidy it.\n")
    (repo / "AGENTS.md").write_text("Use tabs.\n")
    memory.add(paths.state_dir(repo), "early", "An early fact.")
    first = execute(_start(verb), include, level=level)
    assert "Use tabs.\n" in _prompt(first) and "- early: An early fact." in _prompt(first)
    assert ("\n- tidy " in _prompt(first)) == (verb == "run")
    tasks = storage.load_graph(layout.layout_of(_session(verb)))
    (repo / "committed.txt").write_text("outside\n")
    child_env.git(repo, "add", "committed.txt")
    child_env.git(repo, "commit", "-qm", "outside the run")
    (repo / "untracked.txt").write_text("outside\n")
    memory.add(paths.state_dir(repo), "late", "A late fact.")
    then = execute(_RESUME, include, level=level)
    assert _prompt(then) == _prompt(first)
    assert _told(then[0])[0] == _told(first[0])[0]
    assert sum("TASK:\n" in text for text in _told(then[0])) == 1
    assert storage.load_graph(layout.layout_of(_session(verb))).keys() == tasks.keys()


# --- inside one execution ----------------------------------------------------------------------


@_LEVELS
@pytest.mark.parametrize(
    ("line", "row"),
    [("/clear", "compact.cleared"), ("/compact", "compact.summarize.done")],
    ids=["clear", "compact"],
)
def test_a_restarted_conversation_keeps_the_prompt_of_its_execution(
    execute: _Execute, level: str, line: str, row: str
) -> None:
    """Each request after the restart holds the resume's prompt, not the first execution's."""
    execute(_start("run"), level=level)
    config = "[git]\ncommit_per_turn = false\n"
    resumed = execute(_RESUME, config, level=level, types=line)
    assert [seen["type"] for seen in _rows()].count(row) == 1
    assert len(resumed) > 1
    assert loop.NO_AUTO_COMMIT_RULE in _prompt(resumed)

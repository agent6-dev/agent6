# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""The text sent after an `/undo` of a session's first message is the session's task.

The tests drive the command line against one scripted endpoint, which records each request.
"""

from __future__ import annotations

import hashlib
import json
import pathlib
import shlex
from typing import Any

import pytest

from agent6 import operator_input, paths
from agent6.app import execution, stamps, undo
from agent6.graph import storage
from agent6.sessions import ipc_steer, journal_types, layout
from agent6.sessions import manifest as sessions_manifest
from agent6.ui.acp import model, updates
from agent6.viewmodel import fork_history, listing
from tests import child_env
from tests.unit import test_driver_change as driver_change
from tests.unit import test_operator_images as operator_images
from tests.unit import test_run_from_session as run_from_session
from tests.unit import test_session_role as roles
from tests.unit.test_driver_change import endpoint  # noqa: F401  # fixture
from tests.unit.test_session_role import repo  # noqa: F401  # fixture

_OLD = "Inspect it"  # the task `driver_change.run` starts a session with
_NEW = "Write the changelog"
_PLAN = "source-plan-AAA111"  # the plan `_seed_source` writes, with the step `1. Do it.`
_PLAN_WORDS = "Execute the prepared plan: source plan"  # the words of a run of that plan
_PLAN_BLOCK = f'<plan id="{_PLAN}">\n# Plan: source plan\n\n1. Do it.\n\n</plan>'
_SEED = "source-run-AAA111"


def _digest(shade: int) -> str:
    """Return the SHA-256 of the image `operator_images.png(shade)`."""
    return hashlib.sha256(operator_images.png(shade)).hexdigest()


def _label(shade: int = 0) -> str:
    """Return the label that stands in a message for the image `operator_images.png(shade)`."""
    size = len(operator_images.png(shade))
    ref = operator_input.ImageRef(media_type="image/png", byte_size=size, sha256=_digest(shade))
    return f"[{ref.label()}]"


def _undo(repo: pathlib.Path, session_id: str, text: str) -> str:  # noqa: F811
    """Take back a session's last message, which is `text`, and return the fork's id."""
    undone = undo.undo_fork((), session_id, cwd=repo)
    assert undone is not None
    fork, taken_back = undone
    assert taken_back == text
    return fork


def _first_request(endpoint: driver_change.Endpoint, *argv: str) -> dict[str, Any]:  # noqa: F811
    """Run a command and return the first request that it sends."""
    endpoint.calls.clear()
    roles.cli(*argv)
    return endpoint.calls[0]


def _undone_start(
    endpoint: driver_change.Endpoint,  # noqa: F811
    repo: pathlib.Path,  # noqa: F811
    words: str,
    command: str,
    *argv: str,
) -> tuple[dict[str, Any], str]:
    """Start `s-AAAAAA`, take `words` back after two turns; return its first request, the fork."""
    endpoint.script.append(lambda _request: driver_change._CONTINUE)
    first = _first_request(endpoint, command, "--session-id", "s-AAAAAA", *argv)
    return first, _undo(repo, "s-AAAAAA", words)


def _undone_opening(
    endpoint: driver_change.Endpoint,  # noqa: F811
    repo: pathlib.Path,  # noqa: F811
    *argv: str,
) -> str:
    """Run a session of two turns, take its only message back and return the fork's id."""
    return _undone_start(endpoint, repo, _OLD, "run", *argv, _OLD)[1]


def _install_tidy_skill() -> None:
    """Install the skill `tidy`, which `--skill tidy` puts before the words."""
    skill = paths.data_dir() / "skills" / "tidy" / "SKILL.md"
    skill.parent.mkdir(parents=True)
    skill.write_text("---\nname: tidy\ndescription: Use when testing.\n---\n\nTidy up.\n")


def _said(request: dict[str, Any]) -> str:
    """Return the text of a request's user messages, one after another."""
    texts: list[str] = []
    for message in request["messages"]:
        content = message["content"]
        if message["role"] == "user":
            parts = [{"type": "text", "text": content}] if isinstance(content, str) else content
            texts += [part["text"] for part in parts if part["type"] == "text"]
    return "\n\n".join(texts)


def _starts(session_id: str) -> list[dict[str, Any]]:
    """Return the start rows of a session's journal."""
    return [
        row
        for row in driver_change.journal(session_id)
        if row["type"] in journal_types.SESSION_START_EVENTS
    ]


def _task_titles(session_id: str) -> list[str]:
    """Return the title of each task in a session's graph."""
    saved = layout.layout_of(roles.directory(session_id))
    return [node.title for node in storage.load_graph(saved).values()]


def _files(session_id: str) -> dict[pathlib.Path, bytes]:
    """Return the content of each file of a session."""
    return {p: p.read_bytes() for p in roles.directory(session_id).rglob("*") if p.is_file()}


def test_the_text_that_replaces_an_undone_first_message_is_the_task(
    endpoint: driver_change.Endpoint,  # noqa: F811
    repo: pathlib.Path,  # noqa: F811
) -> None:
    """The model read the message taken back as its task, and the new text as a steer after it."""
    fork = _undone_opening(endpoint, repo)
    undone = roles.record(fork)
    assert (undone.opening_undone, undone.user_task) == (True, _OLD)

    request = _first_request(endpoint, "resume", fork, "--steer", _NEW)

    assert _said(request).startswith(f"TASK:\n{_NEW}\n\n")
    assert _OLD not in json.dumps(request) and "OPERATOR STEERING" not in json.dumps(request)
    # No message tells it from the first request of a new session.
    new = _first_request(endpoint, "run", "--session-id", "s-NNNNNN", _NEW)
    assert request["messages"] == new["messages"]

    record = roles.record(fork)
    assert (record.user_task, record.continued_task) == (_NEW, "")
    assert (record.opening_undone, record.forked_from_journal_size) == (False, None)
    kept = ("forked_from_session_id", "forked_from_turn", "forked_from_sha", "base_sha")
    assert [getattr(record, name) for name in kept] == [getattr(undone, name) for name in kept]
    assert _task_titles(fork) == [_NEW]
    assert [(row["type"], row["user_task"]) for row in _starts(fork)] == [("session.start", _NEW)]
    directory = roles.directory(fork)
    assert fork_history.source_rows(directory) == ()
    label = listing.summarize_session_dir(directory).task_label
    assert (label.task, label.continued_task) == (_NEW, "")
    info = updates.RunInfo(lambda _provider, _model: None)
    sent = [update for row in driver_change.journal(fork) for update in info.feed(row)]
    assert model.SessionInfoUpdate(_NEW) in sent


def test_a_fork_of_the_restarted_session_carries_the_new_text(
    endpoint: driver_change.Endpoint,  # noqa: F811
    repo: pathlib.Path,  # noqa: F811
) -> None:
    """The next fork listed the message taken back as its task, and its model read it as one."""
    fork = _undone_opening(endpoint, repo)
    assert roles.cli("resume", fork, "--steer", _NEW) == 0
    argv = ["fork", fork, "--at-turn", "1", "--session-id", "s-CCCCCC", "--no-run"]
    assert roles.cli(*argv) == 0
    record = roles.record("s-CCCCCC")
    assert (record.user_task, record.opening_undone) == (_NEW, False)

    request = _first_request(endpoint, "resume", "s-CCCCCC")

    assert _said(request).startswith(f"TASK:\n{_NEW}\n\n") and _OLD not in json.dumps(request)
    label = listing.summarize_session_dir(roles.directory("s-CCCCCC")).task_label
    assert label.task == _NEW


@pytest.mark.parametrize(
    ("start", "resumed", "heard"),
    [
        ((), (), ""),
        ((), ("--steer", "   "), ""),
        ((), ("--steer", " /pin Keep it short"), "Keep it short"),
        ((), ("--merge", "side", "--steer", _NEW), _NEW),
        (("--standing", "Keep the docs right"), ("--steer", _NEW), _NEW),
    ],
    ids=["no text", "a blank text", "a command", "a merge", "a standing goal"],
)
def test_any_other_resume_goes_on_from_the_message_taken_back(
    endpoint: driver_change.Endpoint,  # noqa: F811
    repo: pathlib.Path,  # noqa: F811
    start: tuple[str, ...],
    resumed: tuple[str, ...],
    heard: str,
) -> None:
    """What stands for no new first message must not cost the session its conversation."""
    child_env.git(repo, "branch", "side")
    fork = _undone_opening(endpoint, repo, *start)
    tasks = _task_titles(fork)

    said = _said(_first_request(endpoint, "resume", fork, *resumed))

    assert said.startswith(f"TASK:\n{_OLD}\n\n") and heard in said
    assert _task_titles(fork) == tasks
    assert [row["type"] for row in _starts(fork)] == ["session.resume"]
    # The execution settled it: a later text is a steer of that session.
    assert not roles.record(fork).opening_undone
    said = _said(_first_request(endpoint, "resume", fork, "--steer", "And the tests"))
    assert f"TASK:\n{_OLD}\n\n" in said and "OPERATOR STEERING" in said


def test_a_review_goes_on_from_the_message_taken_back(
    endpoint: driver_change.Endpoint,  # noqa: F811
    repo: pathlib.Path,  # noqa: F811
) -> None:
    """A review is of the comparison its first message named, which no other text can give."""
    fork = _undone_opening(endpoint, repo)
    review = sessions_manifest.ReviewStamp(
        base_tree=child_env.git(repo, "rev-parse", "HEAD^{tree}")
    )
    stamps.write_manifest(
        roles.directory(fork) / sessions_manifest.MANIFEST_NAME,
        roles.record(fork).model_copy(update={"review": review}),
    )

    said = _said(_first_request(endpoint, "resume", fork, "--steer", _NEW))

    assert said.startswith(f"TASK:\n{_OLD}\n\n") and "OPERATOR STEERING" in said


def test_what_the_first_start_was_given_stays_with_the_new_text(
    endpoint: driver_change.Endpoint,  # noqa: F811
    repo: pathlib.Path,  # noqa: F811
) -> None:
    """The words change; the skill block before them and the pins do not."""
    _install_tidy_skill()
    given = ("--skill", "tidy", "--pin", "Keep it short")
    fork = _undone_opening(endpoint, repo, *given)

    request = _first_request(endpoint, "resume", fork, "--steer", _NEW)

    new = _first_request(endpoint, "run", "--session-id", "s-NNNNNN", *given, _NEW)
    assert request["messages"] == new["messages"]
    said = _said(request)
    assert '<skill name="tidy">' in said and f"\n---\n\n{_NEW}\n\n" in said
    assert "Keep it short" in said and _OLD not in json.dumps(request)
    assert (roles.record(fork).user_task, _task_titles(fork)) == (_NEW, [_NEW])
    assert [row["user_task"] for row in _starts(fork)] == [_NEW]


@pytest.mark.parametrize(
    ("start", "words", "resent", "kept"),
    [
        (("run", "--from", _PLAN), _PLAN_WORDS, _PLAN_WORDS, (_PLAN_BLOCK,)),
        (
            ("run", "--from", _PLAN, "--skill", "tidy"),
            _PLAN_WORDS,
            _NEW,
            ('<skill name="tidy">', f"\n---\n\n{_NEW}\n\n{_PLAN_BLOCK}"),
        ),
        (
            ("run", "--from", _SEED, "--skill", "tidy", _OLD),
            _OLD,
            _NEW,
            (f'<prior-run id="{_SEED}">', '<skill name="tidy">', f"\n---\n\n{_NEW}\n\n"),
        ),
        (
            ("ask", "--from", _SEED, "--file", "README.md", _OLD),
            _OLD,
            _NEW,
            (f'<prior-run id="{_SEED}">', f'<file path="README.md">\nbase\n\n</file>\n\n{_NEW}'),
        ),
    ],
    ids=["a plan", "a skill and a plan", "a seed and a skill", "a seed and a file"],
)
def test_each_shape_of_a_first_task_keeps_what_stands_around_its_words(
    endpoint: driver_change.Endpoint,  # noqa: F811
    repo: pathlib.Path,  # noqa: F811
    start: tuple[str, ...],
    words: str,
    resent: str,
    kept: tuple[str, ...],
) -> None:
    """A plan stands after the words that run it: the new text lost it, and the skill too."""
    run_from_session._seed_source(repo, "plans", _PLAN)
    run_from_session._seed_source(repo, "runs", _SEED)
    _install_tidy_skill()
    first, fork = _undone_start(endpoint, repo, words, *start)
    assert _said(first).count(words) == 1

    said = _said(_first_request(endpoint, "resume", fork, "--steer", resent))

    assert [text for text in kept if text not in said] == []
    # The first start's words are gone and nothing else of its first message is.
    assert said == _said(first).replace(words, resent)
    assert roles.record(fork, start[0]).user_task == resent


def test_words_that_also_stand_in_the_plan_change_before_it_only(
    endpoint: driver_change.Endpoint,  # noqa: F811
    repo: pathlib.Path,  # noqa: F811
) -> None:
    """The last place the words stand is the plan's step `1. Do it.`, which a text must not edit."""
    run_from_session._seed_source(repo, "plans", _PLAN)
    _first, fork = _undone_start(endpoint, repo, _PLAN_WORDS, "run", "--from", _PLAN)
    endpoint.script.append(lambda _request: driver_change._CONTINUE)
    assert roles.cli("resume", fork, "--steer", "Do it.") == 0
    again = _undo(repo, fork, "Do it.")

    said = _said(_first_request(endpoint, "resume", again, "--steer", _NEW))

    assert said.startswith(f"TASK:\n{_NEW}\n\n{_PLAN_BLOCK}\n\n")


@pytest.mark.parametrize("with_image", [True, False])
def test_the_record_of_the_new_message_reaches_the_start(
    endpoint: driver_change.Endpoint,  # noqa: F811
    repo: pathlib.Path,  # noqa: F811
    with_image: bool,
) -> None:
    """A front-end records the message as a steer: its image and its id came with the steer only."""
    fork = _undone_opening(endpoint, repo)
    directory = roles.directory(fork)
    images = (operator_images.stored(directory),) if with_image else ()
    message = operator_input.OperatorInput(parts=(_NEW, *images), message_id="m-2")
    ipc_steer.write_launch_input(directory, message, follow_up=True)

    request = _first_request(endpoint, "resume", fork, "--steer", message.text)

    assert _said(request).startswith(f"TASK:\n{message.text}\n\n")
    assert json.dumps(request).count("data:image/png;base64,") == len(images)
    (start,) = _starts(fork)
    assert (start["type"], start["message_id"]) == ("session.start", "m-2")
    assert start.get("images", []) == [image.model_dump() for image in images]


@pytest.mark.parametrize(
    ("words", "attached", "sent"),
    [
        (f"{_NEW}\n\n{_label()}", None, [0]),
        (f"Compare {_label()} with the page", None, [0]),
        (_NEW, None, []),
        (f"{_NEW}\n\n{_label()}", 1, [0, 1]),
        (f"{_NEW}\n\n{_label()}", 0, [0]),
    ],
    ids=[
        "its label at the end",
        "its label in a sentence",
        "no label",
        "another image attached",
        "the same image attached",
    ],
)
def test_the_image_of_the_message_taken_back_goes_where_its_label_stays(
    endpoint: driver_change.Endpoint,  # noqa: F811
    repo: pathlib.Path,  # noqa: F811
    tmp_path: pathlib.Path,
    words: str,
    attached: int | None,
    sent: list[int],
) -> None:
    """The text `/undo` returns names the image, and a resend of that text sent no image."""
    path = tmp_path / "shot.png"
    path.write_bytes(operator_images.png())
    text = f"{_OLD}\n\n{_label()}"
    first, fork = _undone_start(endpoint, repo, text, "run", "--image", str(path), _OLD)
    assert json.dumps(first).count("data:image/png;base64,") == 1
    if attached is not None:
        # As a front-end sends an image with the new message: stored, then named by its record.
        directory = roles.directory(fork)
        message = operator_input.OperatorInput(
            parts=(words, operator_images.stored(directory, attached))
        )
        ipc_steer.write_launch_input(directory, message, follow_up=True)
        words = message.text

    request = _first_request(endpoint, "resume", fork, "--steer", words)

    assert _said(request).startswith(f"TASK:\n{words}\n\n")
    assert json.dumps(request).count("data:image/png;base64,") == len(sent)
    (start,) = _starts(fork)
    assert start["user_task"] == words
    assert [image["sha256"] for image in start.get("images", [])] == list(map(_digest, sent))


def test_an_ordinary_fork_of_the_first_turn_adds_its_steer_to_the_task(
    endpoint: driver_change.Endpoint,  # noqa: F811
) -> None:
    assert driver_change.run() == 0
    argv = ["--at-turn", "1", "--session-id", "s-CCCCCC", "--steer", _NEW]

    said = _said(_first_request(endpoint, "fork", "s-AAAAAA", *argv))

    assert said.startswith(f"TASK:\n{_OLD}\n\n") and f"its task.\n{_NEW}" in said


def test_an_undo_of_a_steer_keeps_the_task(
    endpoint: driver_change.Endpoint,  # noqa: F811
    repo: pathlib.Path,  # noqa: F811
) -> None:
    """The fork stands at turn 1 here too, where the message taken back is not the first."""
    assert driver_change.run() == 0
    assert roles.cli("resume", "s-AAAAAA", "--steer", "Go on") == 0
    fork = _undo(repo, "s-AAAAAA", "Go on")
    record = roles.record(fork)
    assert (record.forked_from_turn, record.opening_undone) == (1, False)

    said = _said(_first_request(endpoint, "resume", fork, "--steer", _NEW))

    assert said.startswith(f"TASK:\n{_OLD}\n\n") and f"its task.\n{_NEW}" in said
    assert "Go on" not in said


@pytest.mark.parametrize("resume", [False, True], ids=["seed alone", "resumed without text"])
def test_a_second_undo_takes_back_the_opening_message(
    endpoint: driver_change.Endpoint,  # noqa: F811
    repo: pathlib.Path,  # noqa: F811
    capsys: pytest.CaptureFixture[str],
    resume: bool,
) -> None:
    """The second `/undo` refused or left the first edit and the old task in place."""
    path = repo / "README.md"

    def edit(old: str, new: str) -> None:
        args = {"path": path.name, "old_string": old, "new_string": new}
        endpoint.script.append(lambda _request: ("apply_edit", args))

    def take_back(session_id: str, words: str) -> str:
        assert roles.cli("resume", session_id, "--steer", "/undo") == 0
        command = shlex.split(capsys.readouterr().out.splitlines()[-1])
        assert command[3:] == ["--steer", words]
        return command[2]

    edit("base", "first")
    assert driver_change.run() == 0
    edit("first", "second")
    assert roles.cli("resume", "s-AAAAAA", "--steer", "Go on") == 0
    assert path.read_text() == "second\n"

    fork = take_back("s-AAAAAA", "Go on")
    assert path.read_text() == "first\n"
    if resume:
        assert roles.cli("resume", fork) == 0
    opening = take_back(fork, _OLD)
    assert path.read_text() == "base\n"

    said = _said(_first_request(endpoint, "resume", opening, "--steer", _NEW))
    assert said.startswith(f"TASK:\n{_NEW}\n\n")
    assert _OLD not in said and "Go on" not in said and "OPERATOR STEERING" not in said


@pytest.mark.parametrize("why", ["no key", "an edit that nobody can be asked about"])
def test_a_refused_resume_leaves_the_undone_opening_as_it_was(
    endpoint: driver_change.Endpoint,  # noqa: F811
    repo: pathlib.Path,  # noqa: F811
    why: str,
) -> None:
    """The conversation goes once every check has passed, so the operator can try again."""
    fork = _undone_opening(endpoint, repo)
    before = _files(fork)
    config = paths.global_config_path()
    text = config.read_text()
    if why == "no key":
        config.write_text(text.replace('auth_style = "none"', 'api_key_env = "NO_SUCH_KEY"'))
    else:
        (repo / "README.md").write_text("the operator's\n")
    endpoint.calls.clear()

    assert roles.cli("resume", fork, "--steer", _NEW) == 2

    assert endpoint.calls == []
    after = _files(fork)
    assert {path: after.get(path) for path in before} == before
    config.write_text(text)
    child_env.git(repo, "checkout", "README.md")
    assert _said(_first_request(endpoint, "resume", fork, "--steer", _NEW)).startswith(
        f"TASK:\n{_NEW}\n\n"
    )


def test_the_undone_opening_is_gone_when_the_execution_starts(
    endpoint: driver_change.Endpoint,  # noqa: F811
    repo: pathlib.Path,  # noqa: F811
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A start that ended before its first turn left the message taken back to a later resume."""
    fork = _undone_opening(endpoint, repo)
    given: list[execution.ExecutionInputs] = []

    def execute(
        _cfg: object, _layout: object, inputs: execution.ExecutionInputs, **_k: object
    ) -> execution.ExecutionEnd:
        given.append(inputs)
        return execution.ExecutionEnd(0)

    monkeypatch.setattr(execution, "run_execution", execute)
    assert roles.cli("resume", fork, "--steer", f" {_NEW}\n") == 0

    (inputs,) = given
    assert (inputs.task, inputs.operator_task) == (f" {_NEW}\n", f" {_NEW}\n")
    assert (inputs.resume_steer, inputs.resuming) == ("", True)
    assert not ipc_steer.steer_answer_written(roles.directory(fork))
    names = {path.relative_to(roles.directory(fork)).parts[0] for path in _files(fork)}
    assert not names & {"checkpoints", "cursor.json", "graph", "graph.jsonl", "loop_state.json"}
    assert roles.record(fork).user_task == _NEW
    assert roles.cli("resume", fork) == 2


def test_a_long_first_message_comes_back_whole(
    endpoint: driver_change.Endpoint,  # noqa: F811
    repo: pathlib.Path,  # noqa: F811
) -> None:
    """The manifest's copy ends at 4,000 characters, and the rest would now be lost to the model."""
    text = "word " * 1000 + "the end"
    endpoint.script.append(lambda _request: driver_change._CONTINUE)
    assert roles.cli("run", "--session-id", "s-AAAAAA", text) == 0

    fork = _undo(repo, "s-AAAAAA", text)

    request = _first_request(endpoint, "resume", fork, "--steer", text)
    assert _said(request).startswith(f"TASK:\n{text}\n\n")


def test_the_new_first_message_can_be_taken_back_too(
    endpoint: driver_change.Endpoint,  # noqa: F811
    repo: pathlib.Path,  # noqa: F811
) -> None:
    """The second `/undo` gave the first message back, or found the new text as a steer."""
    fork = _undone_opening(endpoint, repo)
    endpoint.script.append(lambda _request: driver_change._CONTINUE)
    assert roles.cli("resume", fork, "--steer", _NEW) == 0

    again = _undo(repo, fork, _NEW)

    assert roles.record(again).opening_undone
    request = _first_request(endpoint, "resume", again, "--steer", "Fix the typo")
    assert _said(request).startswith("TASK:\nFix the typo\n\n")
    assert _OLD not in json.dumps(request) and _NEW not in json.dumps(request)

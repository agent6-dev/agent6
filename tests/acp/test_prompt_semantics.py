from __future__ import annotations

import contextlib
import io
import json
import pathlib
import threading
from typing import Any
from unittest import mock

import pytest

from agent6 import paths
from agent6.app import resume
from agent6.harness import loop_conversation, loop_state, operator_bridge
from agent6.models import validate
from agent6.sessions import journal
from agent6.ui.acp import runner, server, session
from tests.acp import test_runner, test_session_lifecycle


def _refused(cwd: pathlib.Path, version: int, text: str, *, followup: bool = False) -> str:
    """Return the reason a refused prompt's reply gives, once it is all the editor hears.

    Args:
        cwd: The repository.
        version: The connection's protocol version.
        text: The prompt.
        followup: The prompt comes on a reopened run rather than on a new session.
    """
    params = {"cwd": str(cwd)}
    if followup:
        saved = test_session_lifecycle._record(cwd, "run-AAAAAA", "the task", mtime=1)
        params["sessionId"] = saved.name
    with contextlib.closing(test_runner._Wire()) as wire:
        wire.send(id=1, method="initialize", params={"protocolVersion": version})
        wire.recv()
        wire.send(id=2, method="session/resume" if followup else "session/new", params=params)
        while (opened := wire.recv()).get("id") != 2:
            pass
        if version == 1:
            wire.recv()  # the commands
        state = paths.state_dir(cwd)
        before = {path: path.read_bytes() for path in state.rglob("*") if path.is_file()}
        wire.prompt(params.get("sessionId") or opened["result"]["sessionId"], text)
        reply = wire.recv()
        wire.send(id=4, method="session/list", params={"cwd": str(cwd)})
        after = wire.recv()
        assert (reply.get("id"), after.get("id")) == (3, 4), "the refusal is the only frame"
        assert before == {path: path.read_bytes() for path in state.rglob("*") if path.is_file()}
    assert reply["error"]["code"] == -32602
    return str(reply["error"]["message"])


@pytest.mark.parametrize("version", [1, 2])
@pytest.mark.parametrize("command", ["/clear", "/compact keep the plan", "/TASK add tests"])
def test_a_command_no_prompt_takes_is_refused_once_with_what_to_send(
    tmp_path: pathlib.Path, version: int, command: str
) -> None:
    """The reason came as a message, then an error without it, and neither named a next step."""
    cwd = test_session_lifecycle._repo(tmp_path)
    word = command.partition(" ")[0].lower()
    refusal = f"{word} is a composer command, not an instruction; send an instruction in plain text"
    assert (
        _refused(cwd, version, command) == f"{refusal}, or use /parallel, /review, /model, /effort"
    )
    later = (
        "/pin, /answer, /parallel, /review, /model, /effort, /receipt, /findings, /fix, /resolve,"
        " /reopen"
    )
    assert _refused(cwd, version, command, followup=True) == f"{refusal}, or use {later}"


@pytest.mark.parametrize("version", [1, 2])
@pytest.mark.parametrize("followup", [False, True])
def test_a_bad_parallel_spec_is_refused_once_and_starts_no_run(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, version: int, followup: bool
) -> None:
    """The run started, gave the reason twice, failed, and stayed in the listing."""
    cwd = test_session_lifecycle._repo(tmp_path)
    remedy = "; send `/parallel 2 -- TASK`, or `/parallel TASK` for one child"
    reason = _refused(cwd, version, "/parallel 0 -- Do it", followup=followup)
    assert reason == f"parallel child count must be >= 1{remedy}"


def test_a_parallel_route_no_provider_lists_starts_no_run(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The listing can take a fetch, so the read loop must not be what waits for it."""
    cwd = test_session_lifecycle._repo(tmp_path)
    waited: list[str] = []

    def unlisted(*_args: object, **_kwargs: object) -> validate.ModelValidation:
        waited.append(threading.current_thread().name)
        return validate.ModelValidation(("local/nope",), {"local/nope": ("local/x",)}, True)

    monkeypatch.setattr(validate, "validate_spec_models", unlisted)
    reason = _refused(cwd, 2, "/parallel local/nope -- Do it")
    assert reason.startswith("unknown model 'local/nope' in /parallel spec; closest: local/x")
    assert reason.endswith("; send `/parallel 2 -- TASK`, or `/parallel TASK` for one child")
    assert [name.startswith("acp-") for name in waited] == [True]


@pytest.mark.parametrize("version", [1, 2])
def test_a_first_parallel_prompt_is_refused_where_no_commit_can_start_a_child(
    tmp_path: pathlib.Path, version: int
) -> None:
    """The run started, and each of its children ended with git's own error."""
    cwd = test_session_lifecycle._repo(tmp_path)
    assert _refused(cwd, version, "/parallel Do it") == (
        "/parallel starts each child from a commit, and this repository has none. Commit first"
        ' (`git add -- FILE... && git commit -m "initial commit"`), or run without /parallel.'
    )


def test_a_malformed_directive_is_refused_with_its_own_example(tmp_path: pathlib.Path) -> None:
    """The sentence came as a message and again as the error."""
    cwd = test_session_lifecycle._repo(tmp_path)
    example = "e.g. `/parallel fix the bug` or `/parallel 2 -- fix the bug`"
    assert _refused(cwd, 1, "/parallel") == f"/parallel needs a task, {example}"


@pytest.mark.parametrize("followup", [False, True])
def test_a_number_without_a_separator_is_refused_with_both_readings(
    tmp_path: pathlib.Path, followup: bool
) -> None:
    """The prompt started one child on `2 fix it`."""
    cwd = test_session_lifecycle._repo(tmp_path)
    assert _refused(cwd, 2, "/parallel 2 fix it", followup=followup) == (
        "/parallel needs `--` after a number: `/parallel 2 -- fix it` starts 2 children on"
        ' "fix it"; `/parallel 1 -- 2 fix it` starts one child on "2 fix it".'
    )


@pytest.mark.parametrize("version", [1, 2])
@pytest.mark.parametrize("word", ["/statsu", "/status", "/tidy"])
def test_a_lone_slash_word_that_names_nothing_is_not_sent(
    tmp_path: pathlib.Path, version: int, word: str
) -> None:
    """A mistyped command, another front-end's and a switched-off skill each cost a model call."""
    cwd = test_session_lifecycle._repo(tmp_path)
    _install_skill("tidy")
    with paths.repo_config_path(cwd).open("a", encoding="utf-8") as config:
        config.write('[skills.state]\ntidy = "disabled"\n')
    refusal = f"{word} is neither a command nor an enabled skill here, so it was not sent; use"
    remedy = "or add words to send it as text"
    assert (
        _refused(cwd, version, word) == f"{refusal} /parallel, /review, /model, /effort, {remedy}"
    )
    later = (
        "/pin, /answer, /parallel, /review, /model, /effort, /receipt, /findings, /fix, /resolve,"
        " /reopen"
    )
    assert _refused(cwd, version, word, followup=True) == f"{refusal} {later}, {remedy}"


@pytest.mark.parametrize("version", [1, 2])
def test_a_first_pin_is_refused_and_a_later_one_is_sent(
    tmp_path: pathlib.Path, version: int
) -> None:
    """A first prompt `/pin TEXT` became the task of the run it started."""
    cwd = test_session_lifecycle._repo(tmp_path)
    text = "/pin keep it short"
    refusal = "/pin is a composer command, not an instruction"
    remedy = "send an instruction in plain text, or use /parallel, /review, /model, /effort"
    assert _refused(cwd, version, text) == f"{refusal}; {remedy}"
    bridge = runner.RunBridge(server=server.ACPServer(io.BytesIO(), io.BytesIO()))
    saved = test_session_lifecycle._record(cwd, "run-BBBBBB", "the task", mtime=1)
    bridge.check(session.Session(acp_id=saved.name, cwd=cwd, session_id=saved.name), text)


@pytest.mark.parametrize(
    "text",
    [
        "/etc/hosts",
        "/statsu is the word to fix",
        "/undo the last rename",
        "/tidy",
        "/review",
        "Fix it",
    ],
)
def test_a_path_a_sentence_and_an_enabled_skill_are_sent(tmp_path: pathlib.Path, text: str) -> None:
    """The refusal of a lone word reaches no text a run can act on."""
    cwd = test_session_lifecycle._repo(tmp_path)
    _install_skill("tidy")
    bridge = runner.RunBridge(server=server.ACPServer(io.BytesIO(), io.BytesIO()))
    bridge.check(session.Session(acp_id="run-AAAAAA", cwd=cwd), text)
    saved = test_session_lifecycle._record(cwd, "run-BBBBBB", "the task", mtime=1)
    bridge.check(session.Session(acp_id=saved.name, cwd=cwd, session_id=saved.name), text)


def _install_skill(name: str) -> None:
    folder = paths.data_dir() / "skills" / name
    folder.mkdir(parents=True, exist_ok=True)
    header = f"---\nname: {name}\ndescription: Use when testing.\n---\n"
    (folder / "SKILL.md").write_text(f"{header}\nTidy up.\n", encoding="utf-8")


@pytest.mark.parametrize("text", ["Abort", "EXIT", "detach", "/undo", "  abort  "])
def test_followup_verbs_reach_the_model_as_task_text(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, text: str
) -> None:
    """ACP prompts cannot abort, exit, detach or undo the execution through steer parsing.

    A lone `/undo` is sent when it names an enabled skill.
    """
    monkeypatch.chdir(tmp_path)
    _install_skill("undo")
    current = session.Session(acp_id="run-AAAAAA", cwd=tmp_path, session_id="run-AAAAAA")
    saved = current.layout(paths.state_dir(tmp_path))
    saved.ensure()
    (saved.session_dir / "loop_state.json").write_text("{}")
    conversation = loop_conversation.Conversation()
    events: list[str] = []

    def emit(event: journal.Event) -> None:
        events.append(event.TYPE)

    def drive(*_args: object, **kwargs: Any) -> int:
        steering = operator_bridge.Steering(
            bridge=operator_bridge.OperatorBridge(
                steer_requested=lambda: True, steer_prompt=lambda: kwargs["steer"]
            ),
            parallel=mock.Mock(),
            dispatcher=mock.Mock(),
            log=lambda _s: None,
            emit=emit,
        )
        assert (
            steering.handle(
                conversation, 1, loop_state.LoopState(original_task="task", tool_calls=0)
            )
            is None
        )
        return 0

    monkeypatch.setattr(resume, "resume_task", drive)
    bridge = runner.RunBridge(server=server.ACPServer(io.BytesIO(), io.BytesIO()))
    bridge.check(current, text)
    assert bridge.run(current, text) == "end_turn"
    assert events == ["steer.requested", "steer.injected"]
    assert text.strip() in json.dumps(conversation.to_wire())


def test_prompt_follows_an_undo_continuation(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An undo from another surface rebinds the thread before its next resume."""
    monkeypatch.chdir(tmp_path)
    cwd = test_session_lifecycle._repo(tmp_path)
    parent = test_session_lifecycle._record(cwd, "run-AAAAAA", "task", mtime=1)
    child = test_session_lifecycle._record(cwd, "run-BBBBBB", "task", mtime=2)
    with (parent / "logs.jsonl").open("a") as log:
        log.write(json.dumps({"type": "session.undone", "new_session_id": child.name}) + "\n")
        log.write(json.dumps({"type": "session.stop", "reason": "undone"}) + "\n")
    current = session.Session(acp_id=parent.name, cwd=cwd, session_id=parent.name)
    resumed: list[str] = []

    def drive(_config: object, session_id: str, **_kwargs: Any) -> int:
        resumed.append(session_id)
        return 0

    monkeypatch.setattr(resume, "resume_task", drive)
    bridge = runner.RunBridge(server=server.ACPServer(io.BytesIO(), io.BytesIO()))
    assert bridge.run(current, "continue with the edited message") == "end_turn"
    assert resumed == [child.name]
    assert current.session_id == child.name
    assert current.acp_id == parent.name

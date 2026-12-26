# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""`harness.parallel.parent_answers`: who holds `answer_child`, and what a child is told."""

from __future__ import annotations

import functools
import pathlib
import subprocess
import sys
from typing import Any
from unittest import mock

import pytest

from agent6 import child_records, directive
from agent6.app.parallel import launch as child_launch
from agent6.config import harness_config
from agent6.config import model as config_model
from agent6.harness import (
    driver_parts,
    loop,
    loop_conversation,
    loop_steer,
    operator_bridge,
    toolset,
)
from agent6.harness.parallel import dispatch as parallel_dispatch
from agent6.harness.parallel import work as child_work
from agent6.tools import dispatch, schema
from tests import child_env, launch_env
from tests.unit import test_children_background as background
from tests.unit import test_harness

_SENTENCE = (
    ' The run that started this session may answer; the result then holds `answered_by: "parent"`.'
)


def _config(**parallel: Any) -> config_model.Config:
    return config_model.Config.model_validate(
        {
            "providers": {"p": {"backend": "openai", "base_url": "http://localhost:1/v1"}},
            "models": {"default": {"model": "p/base", "verify": "never"}},
            "harness": {"parallel": parallel},
            "review": {"when": "never"},
        }
    )


def test_the_key_is_off_by_default_and_its_description_is_the_decided_one() -> None:
    assert config_model.Config().harness.parallel.parent_answers is False
    assert _config(parent_answers=True).harness.parallel.parent_answers is True
    assert harness_config.ParallelConfig.model_fields["parent_answers"].description == (
        "Tell this run's model of each question a child asks and offer it `answer_child`;"
        " `false`: the operator is asked; a child's approval always goes to the operator"
    )


@pytest.mark.parametrize(
    ("parallel", "mode", "child", "children", "holds"),
    [
        ({"parent_answers": True}, "run", False, True, True),
        ({}, "run", False, True, False),
        ({"parent_answers": True, "tool": False}, "run", False, True, False),
        ({"parent_answers": True}, "run", True, True, False),
        ({"parent_answers": True}, "run", False, False, False),
        ({"parent_answers": True}, "ask", False, True, False),
    ],
)
def test_a_run_answers_its_children_when_the_key_is_on_and_its_model_has_the_child_tools(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    parallel: dict[str, Any],
    mode: Any,
    child: bool,
    children: bool,
    holds: bool,
) -> None:
    """The key alone answers nothing: a child, an ask and a run with no dispatcher hold no tool."""
    if child:
        monkeypatch.setenv("AGENT6_CHILD", "1")
    else:
        monkeypatch.delenv("AGENT6_CHILD", raising=False)
    tools = dispatch.ToolDispatcher(root=tmp_path, config=_config(**parallel), mode=mode)
    if children:
        tools.children = mock.MagicMock()
    assert tools.answer_child_available() is holds


class _Recording(background._Children):
    """A group spawner that keeps each child task the dispatcher handed it."""

    def __init__(self, repo: pathlib.Path, parent: str) -> None:
        super().__init__(repo, parent)
        self.dispatched: list[child_records.ChildTask] = []

    def __call__(
        self, children: list[child_records.ChildTask], group: str, *, at: str | None = None
    ) -> list[child_records.StartedChild]:
        self.dispatched.extend(children)
        return super().__call__(children, group, at=at)


def _dispatcher(
    tmp_path: pathlib.Path,
) -> tuple[parallel_dispatch.ParallelDispatcher, _Recording]:
    repo = tmp_path / "repo"
    background._init_repo(repo)
    children = _Recording(repo, "root")
    return background._dispatcher(repo, children), children


def _dispatch(
    dispatcher: parallel_dispatch.ParallelDispatcher, **kwargs: Any
) -> child_records.Started:
    return dispatcher.dispatch(
        loop_conversation.Conversation(),
        1,
        test_harness._state(execution_id="exec-1"),
        [directive.Segment(spec="", task="count the apples")],
        **kwargs,
    )


@pytest.mark.parametrize(
    ("holds", "kwargs", "told"),
    [
        (True, {"source": "model"}, True),
        (True, {"source": "operator"}, True),
        (False, {"source": "model"}, False),
        # `run --parallel` opens with a dispatch: no model takes a turn while its children run.
        (True, {"opening": True}, False),
    ],
)
def test_a_dispatch_tells_each_child_whether_its_parents_model_answers(
    tmp_path: pathlib.Path, holds: bool, kwargs: dict[str, Any], told: bool
) -> None:
    dispatcher, children = _dispatcher(tmp_path)
    dispatcher.answers_children = lambda: holds
    assert _dispatch(dispatcher, **kwargs).children
    assert [child.parent_answers for child in children.dispatched] == [told]
    dispatcher.close(2)


def test_a_continued_child_is_told_afresh(tmp_path: pathlib.Path) -> None:
    """A continuation reads who answers when it starts, not what the first launch said."""
    dispatcher, children = _dispatcher(tmp_path)
    dispatcher.answers_children = lambda: True
    (sid,) = _dispatch(dispatcher).children
    children.stop(sid)
    dispatcher.settle(loop_conversation.Conversation(), 2)
    dispatcher.answers_children = lambda: False
    child_work.steer(dispatcher, sid, "try again")
    first, continued = children.dispatched
    assert (first.parent_answers, first.continuation) == (True, None)
    assert continued.continuation is not None and continued.parent_answers is False
    children.end(sid)
    dispatcher.close(3)


def _harness(tmp_path: pathlib.Path, cfg: config_model.Config, **kw: Any) -> loop.Harness:
    repo = tmp_path / "repo"
    background._init_repo(repo)
    session_dir = tmp_path / "parent"
    session_dir.mkdir()
    return loop.Harness(
        build_parts=functools.partial(
            driver_parts.assemble,
            chain=background.run_chain.RunChain(
                repo,
                ref="refs/agent6/parent",
                fallback_parent=background._git(repo, "rev-parse", "HEAD"),
            ),
            config=cfg,
            provider=mock.MagicMock(),
        ),
        dispatcher=dispatch.ToolDispatcher(
            root=repo, config=cfg, isolation="none", session_dir=session_dir
        ),
        logger=lambda _m: None,
        resume_state_path=session_dir / "loop_state.json",
        bridge=operator_bridge.OperatorBridge(child_spawner=_Recording(repo, "parent")),
        **kw,
    )


@pytest.mark.parametrize("key", [True, False])
def test_the_dispatcher_reads_who_answers_from_the_runs_tool_condition(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, key: bool
) -> None:
    monkeypatch.delenv("AGENT6_CHILD", raising=False)
    wf = _harness(tmp_path, _config(parent_answers=key))
    try:
        assert wf.dispatcher.answer_child_available() is key
        assert wf.parallel.answers_children() is key
    finally:
        wf.dispatcher.close()


def test_the_opening_dispatch_of_a_run_says_no_model_answers(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`run --parallel` waits for its children with no model turn: the operator is asked."""
    seen: list[dict[str, Any]] = []

    class _SeenError(Exception):
        pass

    def capture(_self: object, *_args: object, **kwargs: Any) -> None:
        seen.append(kwargs)
        raise _SeenError

    monkeypatch.setattr(parallel_dispatch.ParallelDispatcher, "dispatch", capture)
    wf = _harness(
        tmp_path,
        _config(parent_answers=True),
        opening=(directive.Segment(spec="", task="count"),),
    )
    try:
        with pytest.raises(_SeenError):
            loop_steer.ranked_opening(
                wf, loop_conversation.Conversation(), 1, test_harness._state()
            )
    finally:
        wf.dispatcher.close()
    assert seen == [{"opening": True}]


def _ask_user(tools: dispatch.ToolDispatcher) -> str:
    return next(
        tool.description
        for tool in toolset.tool_definitions(tools, mode="run")
        if tool.name == "ask_user"
    )


def test_only_a_session_whose_parent_may_answer_reads_the_extra_sentence(
    tmp_path: pathlib.Path,
) -> None:
    """The key on the session's own config adds nothing: the launch file alone says it."""
    tools = dispatch.ToolDispatcher(root=tmp_path, config=_config(parent_answers=True), mode="run")
    assert _ask_user(tools) == schema.AskUserInput.TOOL_DESCRIPTION
    tools.parent_may_answer = True
    assert _ask_user(tools) == schema.AskUserInput.TOOL_DESCRIPTION + _SENTENCE
    assert _ask_user(tools).endswith(
        "answers aligned to the questions. The run that started this session may answer; the"
        ' result then holds `answered_by: "parent"`.'
    )


def test_the_harness_hands_the_launchs_word_to_its_tools(tmp_path: pathlib.Path) -> None:
    for told in (True, False):
        wf = _harness(tmp_path / str(told), _config(), parent_may_answer=told)
        try:
            assert wf.dispatcher.parent_may_answer is told
        finally:
            wf.dispatcher.close()


def _ask_user_sent(call: dict[str, Any]) -> str:
    return next(
        tool["function"]["description"]
        for tool in call["tools"]
        if tool["function"]["name"] == "ask_user"
    )


def test_a_child_reads_the_sentence_its_launch_file_grants_and_an_operator_cannot_resume_it(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A first launch, then a continuation told afresh; no resume runs without a launch file."""
    repo, clone = tmp_path / "repo", tmp_path / "clone"
    child_env.init_repo(repo)
    child_env.create_record(repo, "parent")
    with launch_env.scripted_provider() as (url, calls):
        cfg = child_env.config(url)
        path, launch = child_env.launch_worker(repo, clone, cfg, monkeypatch)
        assert launch.parent_answers is False
        for answers, steer in ((True, ""), (False, "go on")):
            child_launch.write(
                path.parent,
                launch.model_copy(update={"parent_answers": answers, "continuation": steer}),
            )
            word = "true" if answers else "false"
            assert f'"parent_answers": {word}' in path.read_text(encoding="utf-8")
            proc = subprocess.run(
                child_launch.bootstrap_argv(),
                cwd=clone,
                capture_output=True,
                text=True,
                timeout=90,
                check=False,
            )
            assert proc.returncode == 0, proc.stdout + proc.stderr
        # A child's only later executions are its parent's continuations: the operator's
        # own resume is refused, so no execution of a child runs without a launch file.
        child_launch.write(path.parent, launch.model_copy(update={"parent_answers": True}))
        monkeypatch.delenv(child_launch.ENV)
        monkeypatch.delenv("AGENT6_CHILD")
        resumed = subprocess.run(
            [
                str(pathlib.Path(sys.executable).with_name("agent6")),
                "--config",
                str(launch.config),
                "resume",
                launch.session_id,
                "--steer",
                "once more",
            ],
            cwd=repo,
            capture_output=True,
            text=True,
            timeout=90,
            check=False,
        )
        assert resumed.returncode == 2
        assert "Direct child resume is unavailable" in resumed.stderr
    first, continued = (_ask_user_sent(call) for call in calls)
    assert first == schema.AskUserInput.TOOL_DESCRIPTION + _SENTENCE
    assert continued == schema.AskUserInput.TOOL_DESCRIPTION

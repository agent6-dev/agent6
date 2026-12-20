"""A child's launch refusal travels through the parent dispatch without its startup log."""

from __future__ import annotations

import pathlib
import sys

import pytest

from agent6 import paths
from agent6.app.parallel import children, launch, wait
from agent6.app.session import setup as session_setup
from agent6.config import model as config_model
from agent6.harness import loop_conversation
from agent6.harness.parallel import work as child_work
from agent6.tools import tool_errors
from agent6.ui.cli import parallel
from tests import child_env
from tests.unit import test_children_background as background

_DENIED = "agent6-jail: workspace mapping directory: Permission denied (os error 13)"


def _refused_child(
    repo: pathlib.Path, monkeypatch: pytest.MonkeyPatch, diagnostic: str
) -> child_work.ChildWork:
    """Start a real worker with the container launcher's captured failure."""
    child_env.init_repo(repo)
    cfg = config_model.Config.model_validate(
        {
            **child_env.config(tool=True).model_dump(),
            "sandbox": {"isolation": "container"},
            "container": {"exec": ["/bin/false"], "workspace": "/workspace"},
        }
    )
    session_setup.apply_git_ops_policy(cfg)
    script = """
import runpy
import sys
from unittest.mock import patch
from agent6.sandbox import container
error = container.ContainerError('container preparation refused: jail session died during setup: '
                                 + sys.argv[1])
with patch.object(container, 'prepare', side_effect=error):
    runpy.run_module('agent6.ui.cli.child_agent', run_name='__main__')
"""
    monkeypatch.setattr(
        launch, "bootstrap_argv", lambda: [sys.executable, "-P", "-E", "-c", script, diagnostic]
    )
    state = paths.state_dir(repo)
    directory = wait.child_dir(state, "co", mode="run")
    directory.mkdir(parents=True)
    wf = background._harness(
        repo, directory, background._Script(), background._Children(repo, "co"), max_turns=2
    )
    group = children.build_child_spawner(
        cfg,
        repo,
        state,
        explicit_leaves=frozenset({"sandbox.isolation"}),
        parent_session_id="co",
        runtime=parallel.child_runtime(),
        parent_events=wf.events,
    )
    try:
        wf.parallel.child_spawner = group
        started = background._start(wf.parallel, ("", "work"))
        assert started.children == ("co-p1-l1",), started.message
        work = child_work.ChildWork(wf)
        work.wait("co-p1-l1", 15, lambda: False)
        assert wf.parallel.settle(loop_conversation.Conversation(), 2)
        return work
    finally:
        group.close()


@pytest.mark.parametrize(
    "diagnostic",
    [_DENIED, "agent6-jail: installation directory: Permission denied (os error 13)\nexit 1"],
)
def test_refusal_reaches_the_parent_without_startup_lines(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, diagnostic: str
) -> None:
    """Only a denial at the workspace mapping implicates access to the child clone."""
    repo = tmp_path / "repo"
    work = _refused_child(repo, monkeypatch, diagnostic)
    parent = wait.child_dir(paths.state_dir(repo), "co", mode="run")
    if diagnostic == _DENIED:
        clone = repo / ".agent6/worktrees" / paths.repo_id(repo) / "co-p1/child-1"
        reason = (
            "the container user could not enter the child clone: permission denied."
            f" Host directory: {clone} (mode 0700)."
            " Use a container user that can enter the clone or set harness.parallel.tool = false"
        )
    else:
        reason = f"container preparation refused: jail session died during setup: {diagnostic}"
    reason += f"; kept {parent.with_name('co-p1-l1')}: child session record"
    (activity,) = background._events(parent, "parallel.child_activity")
    assert activity["activity"] == "never_started"
    assert activity["detail"] == reason
    for event in ("parallel.returned", "parallel.failed"):
        (row,) = background._events(parent, event)
        assert row["children"][0]["end"]["error"] == reason
    assert [line.state for line in work.roster()] == [f"never started: {reason}"]
    assert f"never started: {reason}" in work.harness.parallel.record("co-p1").message


def test_steer_child_returns_the_launch_refusal(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A failed launch has no conversation snapshot to resume."""
    work = _refused_child(tmp_path / "repo", monkeypatch, _DENIED)
    (child,) = work.roster()
    assert child.state.startswith("never started: ")
    with pytest.raises(tool_errors.ToolError) as refused:
        work.harness.dispatcher.dispatch("steer_child", {"id": child.id, "text": "continue"})
    assert str(refused.value) == f"child {child.id} {child.state}"

"""A child's checkpoint and the parent's next edit merge under their own tasks."""

from __future__ import annotations

import pathlib
from typing import Any

import pytest

from agent6.app import merge_plan, stop
from agent6.config import layer
from agent6.config import model as config_model
from agent6.ui.cli import entry
from tests import launch_env
from tests.unit import test_children_background as background
from tests.unit import test_children_cli as children_cli
from tests.unit import test_parent_stop as parent_stop


@pytest.mark.parametrize("children", [1, 2, 0])
def test_each_checkpoint_merges_under_its_own_task(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, children: int
) -> None:
    """A passed child cannot name the parent's edit, even after a stop between children."""
    parent = parent_stop.prepare(tmp_path, monkeypatch)
    repo = pathlib.Path.cwd()
    base = background._git(repo, "rev-parse", "HEAD")
    files = ["CHANGELOG.md", "usage.md"][:children]
    task = "Add pong"
    steps: list[list[tuple[str, dict[str, Any]]]] = []
    for i, name in enumerate(files, start=1):
        steps.extend(
            [
                [("parallel", {"task": f"Write {name}"})],
                [("read_background", {"id": f"{parent.name}-p{i}-l1", "wait_s": 120})],
                [("update_task", {"id": f"{i + 1:04}", "status": "passed"})],
            ]
        )
    # On resume the parent edits in the very reply that passes the second child.
    if children != 2:
        steps.append([])
    steps[-1].append(
        ("apply_edit", {"path": "todo.py", "new_string": "def pong(): return 'pong'\n"})
    )

    def reply(body: dict[str, Any]) -> launch_env.Reply:
        request = children_cli._first_task(body)
        for name in files:
            if f"Write {name}" in request:
                if children_cli._turn(body):
                    return launch_env.FINISH
                return ("apply_edit", {"path": name, "new_string": "First entry\n"})
        if not steps:
            return launch_env.FINISH
        step = steps.pop(0)
        if children == 2 and step[0][1].get("id") == "0002":
            assert stop.stop_session(parent, after_turn=True).ok
        return step

    with launch_env.scripted_provider(reply_for=reply) as (url, _calls):
        cfg = config_model.Config.model_validate(
            {
                "providers": {"p": {"backend": "openai", "base_url": url}},
                "models": {"default": {"model": "p/m"}},
                "git": {"worktree": {"base_dir": str(tmp_path / "clones")}},
                "sandbox": {"isolation": "none"},
                "harness": {"parallel": {"tool": True}, "verify": {"command": []}},
                "review": {"when": "never"},
            }
        )
        config = tmp_path / "config.toml"
        config.write_text(layer.materialize(cfg, explicit_leaves=frozenset()))
        options = ["--config", str(config)]
        code = entry.cli_main(
            [*options, "run", "--auto-approve", "--session-id", parent.name, task]
        )
        if children == 2:
            assert code == 130
            code = entry.cli_main([*options, "resume", parent.name, "--auto-approve"])
        assert code == 0

    (checkpoint,) = background._events(parent, "checkpoint.committed")
    graph = background._events(parent, "graph.update")[-1]
    preview = merge_plan.merge_preview(repo, parent, config_paths=(config,))
    assert entry.cli_main([*options, "sessions", "merge", parent.name]) == 0
    history = background._git(
        repo, "log", "--reverse", "--format=%s", "--name-only", f"{base}..HEAD"
    )
    expected = [(f"Write {name}", name) for name in files] + [(task, "todo.py")]
    assert graph["cursor"] == "0001"
    assert checkpoint["task_id"] == ""
    assert preview.titles == tuple(title for title, _ in expected)
    assert history.splitlines() == [line for title, path in expected for line in (title, "", path)]

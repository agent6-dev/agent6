# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""A parent's model reads whether its commands can read the clone a stopped child left.

The operator's surfaces name the same clone without that word: it is on their machine.
"""

from __future__ import annotations

import functools
import json
import os
import pathlib
import subprocess
import sys
import tempfile
from collections.abc import Iterator
from typing import Any
from unittest import mock

import pytest

from agent6 import child_records, kinds
from agent6.config import layer
from agent6.config import model as config_model
from agent6.harness import driver_parts, loop, run_chain
from agent6.harness.parallel import merge as parallel_merge
from agent6.sandbox import detect
from agent6.tools import command_tools, dispatch, policy
from tests import launch_env, link_env
from tests.unit import test_children_background as background
from tests.unit import test_children_cli as cli

# Only the words for a stopped child hold this clause.
_STOPPED = "last known input"


@pytest.mark.parametrize("failed_import", [False, True], ids=["stopped", "import failed"])
def test_a_tasks_note_names_the_kept_clone_only_where_the_parents_commands_read_it(
    failed_import: bool,
) -> None:
    """The note on a child's task, which the parent's model lists, named a clone it cannot read."""
    clone = "/clones/group/child-1"
    if failed_import:
        end = child_records.ChildEnd("finished", kept_clone=clone)
        unmerged = child_records.ChildMerge("failed", error="fetch from its clone failed: no")
    else:
        end = child_records.ChildEnd("stopped", stopped_by="parent", kept_clone=clone)
        unmerged = None
    child = child_records.ReturnedChild("root-p1-l1", end, unmerged)
    readable = parallel_merge.child_note(child, "", lambda _folder: True)
    hidden = parallel_merge.child_note(child, "", lambda _folder: False)
    assert readable.endswith(f"; clone kept at child exit: {clone}")
    assert (
        hidden == readable.removesuffix(f"; clone kept at child exit: {clone}")
        and "not merged" in hidden
    )


@pytest.fixture
def host(tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch) -> pathlib.Path:
    """Lay out a workspace, a clone base beside it, a system link to it and the host's `/tmp`."""
    monkeypatch.setattr(policy, "HOST_TMP", tmp_path / "tmp")
    for name in ("repo", "base/child-1", "tmp/child-1"):
        (tmp_path / name).mkdir(parents=True)
    (tmp_path / "link").symlink_to("base")
    link_env.system_links(monkeypatch, tmp_path / "link")
    return tmp_path


@pytest.mark.parametrize(
    ("level", "clone", "sandbox", "reads"),
    [
        ("full", "base/child-1", {}, False),
        ("partial", "base/child-1", {}, False),
        ("none", "base/child-1", {}, True),
        ("full", "repo/wt/child-1", {}, True),
        ("partial", "repo/wt/child-1", {}, True),
        ("full", "base/child-1", {"extra_read_paths": ["base"]}, True),
        ("partial", "base/child-1", {"extra_write_paths": ["base"]}, True),
        ("full", "base/child-1", {"extra_read_paths": ["base"], "hide_paths": ["base"]}, False),
        # Only `full` has a `/tmp` of its own.
        ("full", "tmp/child-1", {}, False),
        ("partial", "tmp/child-1", {}, True),
        # `full` binds a linked grant at its configured name; Landlock follows the link.
        ("full", "link/child-1", {"extra_read_paths": ["link"]}, True),
        ("full", "base/child-1", {"extra_read_paths": ["link"]}, False),
        ("partial", "base/child-1", {"extra_read_paths": ["link"]}, True),
    ],
)
def test_the_sessions_grants_decide_what_its_commands_read(
    host: pathlib.Path,
    level: kinds.IsolationLevel,
    clone: str,
    sandbox: dict[str, list[str]],
    reads: bool,
) -> None:
    """The level's name does not decide: each jailed level reads some clones and not others."""
    listed = {key: [str(host / name) for name in names] for key, names in sandbox.items()}
    cfg = config_model.Config.model_validate({"sandbox": {"isolation": level, **listed}})
    resolved = policy.jail_policy(host / "repo", cfg, level, ())
    assert policy.commands_read(resolved, host / clone) is reads


def test_the_parents_dispatcher_asks_its_prepared_session(host: pathlib.Path) -> None:
    """The harness hands the children's dispatcher the policy its own commands run under."""
    repo = host / "repo"
    background._init_repo(repo)
    cfg = config_model.Config.model_validate({"sandbox": {"isolation": "full"}})
    session = mock.Mock(startup_stderr="", target=None)
    access = command_tools.JailAccess(
        policy=policy.jail_policy(repo, cfg, "full", ()), session=session, grants=policy.Grants()
    )
    harness = loop.Harness(
        build_parts=functools.partial(
            driver_parts.assemble,
            chain=run_chain.RunChain(repo),
            config=cfg,
            provider=mock.Mock(),
        ),
        dispatcher=dispatch.ToolDispatcher(
            root=repo, config=cfg, isolation="full", command_access=access
        ),
    )
    assert not harness.parallel.commands_read(host / "base" / "child-1")
    assert harness.parallel.commands_read(repo / "wt" / "child-1")


@pytest.fixture
def ungranted(tmp_path: pathlib.Path) -> Iterator[pathlib.Path]:
    """Yield a folder outside the host's `/tmp`, which `partial` grants without a rule."""
    if not tmp_path.resolve().is_relative_to(policy.HOST_TMP):
        yield tmp_path / "clones"
        return
    base = pathlib.Path("/var/tmp")
    if not (base.is_dir() and os.access(base, os.W_OK)):
        pytest.skip("/var/tmp is not writable here")
    with tempfile.TemporaryDirectory(prefix="agent6-clones-", dir=base) as directory:
        yield pathlib.Path(directory).resolve()


@pytest.mark.parametrize("inside", [False, True], ids=["beside the checkout", "in the checkout"])
def test_the_notice_agrees_with_what_the_parents_own_command_reads(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, ungranted: pathlib.Path, inside: bool
) -> None:
    """The notice named a clone the parent's commands could not open."""
    if detect.probed_environment().landlock_abi < 1:
        pytest.skip("partial isolation requires Landlock")
    repo = tmp_path / "repo"
    background._init_repo(repo)
    monkeypatch.chdir(repo)
    base = repo / "wt" if inside else ungranted
    parent_calls: list[dict[str, Any]] = []

    def reply(body: dict[str, Any]) -> launch_env.Reply:  # noqa: PLR0911  # one reply per scripted turn
        if "PARENT:" not in cli._first_task(body):
            if cli._turn(body) == 0:
                return "apply_edit", {"path": "draft", "new_string": "unfinished\n"}
            return "run_command", {"argv": ["sleep", "60"]}
        parent_calls.append(body)
        ids = cli._started(body)
        text = json.dumps(body["messages"])
        if not ids:
            return "parallel", {"task": "CHILD: draft"}
        if not list(base.glob("*/*/child-1/draft")):
            return "read_background", {"id": ids[0], "wait_s": 1}
        if "stop_background" not in text:
            return "stop_background", {"id": ids[0]}
        if _STOPPED not in text:
            return "read_background", {"id": ids[0], "wait_s": 60}
        if "returncode" not in text:
            (draft,) = base.glob("*/*/child-1/draft")
            return "run_command", {"argv": ["cat", str(draft)]}
        return [("update_task", {"id": "0002", "status": "passed"}), launch_env.FINISH]

    with launch_env.scripted_provider(reply_for=reply) as (url, _):
        cfg = config_model.Config.model_validate(
            {
                "providers": {"p": {"backend": "openai", "base_url": url}},
                "models": {"default": {"model": "p/m"}},
                "git": {"worktree": {"base_dir": str(base)}},
                "sandbox": {"isolation": "partial", "run_commands": "allow"},
                "harness": {
                    "parallel": {"tool": True, "judges": []},
                    "verify": {"command": []},
                },
                "review": {"when": "never"},
            }
        )
        config = tmp_path / "config.toml"
        config.write_text(layer.materialize(cfg, explicit_leaves=frozenset()))
        args = [str(pathlib.Path(sys.executable).with_name("agent6")), "--config", str(config)]
        subprocess.run([*args, "run", "PARENT: delegate"], check=True, timeout=120)

    messages = parent_calls[-1]["messages"]
    results = [json.loads(cli._text(m)) for m in messages if m["role"] == "tool"]
    (read,) = [r for r in results if "returncode" in r]
    assert (read["returncode"] == 0) is inside, read
    told = [cli._text(m) for m in messages if _STOPPED in cli._text(m)]
    assert told
    for text in told:
        assert ("clone kept at child exit: " in text) is inside, text
        assert "cannot read that path" not in text

"""The same child conversation and clone continue only under their owning parent."""

from __future__ import annotations

import json
import os
import pathlib
import re
import subprocess
import threading
import tracemalloc
from collections.abc import Callable
from typing import Any

import pytest

from agent6 import child_records, errors, kinds, paths
from agent6.app import worktrees
from agent6.app.parallel import child_runtime
from agent6.app.parallel import launch as child_launch
from agent6.app.parallel import relay as child_watch
from agent6.app.parallel import resume as child_resume
from agent6.app.parallel import wait as child_wait
from agent6.config import layer
from agent6.config import model as config_model
from agent6.harness.parallel import repo as child_repo
from agent6.prompts import notices
from agent6.sessions import (
    child_dispatch,
    event_log,
    ipc_approvals,
    journal,
    journal_operator,
    layout,
    lock,
    process,
)
from agent6.sessions import manifest as sessions_manifest
from agent6.tools import operator_prompts
from agent6.tools import policy as tools_policy
from agent6.ui.cli import entry, sessions_children
from agent6.viewmodel import transcript_text
from tests import child_env, launch_env
from tests.unit import test_children_background as background
from tests.unit import test_children_cli as children_cli


@pytest.mark.parametrize(
    ("control", "committed"),
    [("agent6", True), ("model", True), ("model", False)],
    ids=["agent6", "model", "model-uncommitted"],
)
def test_the_cli_continues_the_same_child_and_refuses_direct_resume(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    control: str,
    committed: bool,
) -> None:
    """A parent restarts its stopped child without losing its conversation or committed work.

    The continued child is told once which commit its parent holds, when it holds one.
    """
    repo = tmp_path / "repo"
    background._init_repo(repo)
    ready = threading.Event()
    seen: list[dict[str, Any]] = []
    parents: list[dict[str, Any]] = []

    def reply(body: dict[str, Any]) -> launch_env.Reply:  # noqa: PLR0911  # one reply per scripted turn
        task = children_cli._first_task(body)
        turn = children_cli._turn(body)
        if "PARENT:" in task:
            parents.append(body)
            ids = children_cli._started(body)
            sid = ids[0] if ids else ""
            if turn == 1:
                assert ready.wait(120)
            if turn == 3:
                assert worktrees.sweep_group_clones(repo, cfg) == (0, 1)
            return [
                [("parallel", {"task": "CHILD: start the work", "spec": "high:reviewer"})],
                [("stop_background", {"id": sid})],
                [("read_background", {"id": sid, "wait_s": 120})],
                [("steer_child", {"id": sid, "text": "CONTINUE-OWNED: finish"})],
                [("read_background", {"id": sid, "wait_s": 120})],
                *([[("merge_child", {"id": sid})]] if control == "agent6" else []),
                [("finish_session", {"summary": "child continued"})],
            ][min(turn, 6 if control == "agent6" else 5)]
        seen.append(body)
        text = json.dumps(body["messages"])
        if "CONTINUE-OWNED" in text:
            if "continued.txt" not in text:
                return [
                    ("read_file", {"path": "child.txt"}),
                    ("apply_edit", {"path": "continued.txt", "new_string": "continued\n"}),
                ]
            if control == "model" and "commit -m continuation" not in text:
                return [
                    (
                        "run_command",
                        {
                            "argv": [
                                "sh",
                                "-c",
                                "git add continued.txt && git -c user.name=test"
                                " -c user.email=test@example.com commit -m continuation",
                            ]
                        },
                    )
                ]
            return [("finish_session", {"summary": "same child finished"})]
        if turn == 0:
            return [("apply_edit", {"path": "child.txt", "new_string": "original work\n"})]
        if turn == 1 and control == "model" and committed:
            return [
                (
                    "run_command",
                    {
                        "argv": [
                            "sh",
                            "-c",
                            "git add child.txt && git -c user.name=test"
                            " -c user.email=test@example.com commit -m child",
                        ]
                    },
                )
            ]
        ready.set()
        return [("run_command", {"argv": ["sleep", "60"]})]

    with launch_env.scripted_provider(reply_for=reply) as (url, _calls):
        cfg = config_model.Config.model_validate(
            {
                "providers": {"p": {"backend": "openai", "base_url": url, "idle_compact_s": 0.001}},
                "compaction": {"cold_start": "truncate", "keep_recent_turns": 0},
                "models": {
                    "default": {"model": "p/m"},
                    "reviewer": {"model": "p/critic", "effort": "low", "temperature": 0.2},
                },
                "git": {"control": control, "worktree": {"base_dir": str(tmp_path / "clones")}},
                "sandbox": {"isolation": "none", "run_commands": "allow"},
                "harness": {"parallel": {"tool": True}, "verify": {"command": []}},
                "review": {"when": "never"},
            }
        )
        config = tmp_path / "config.toml"
        config.write_text(layer.materialize(cfg, explicit_leaves=frozenset()))
        monkeypatch.chdir(repo)
        code = entry.cli_main(
            ["--config", str(config), "run", "--auto-approve", "PARENT: continue child"]
        )
    output = capsys.readouterr()
    assert code == 0, output.out[-3000:] + output.err[-3000:]
    runs = paths.state_dir(repo) / "sessions" / "runs"
    (parent,) = [d for d in runs.iterdir() if not children_cli._CHILD_ID.search(d.name)]
    (record,) = child_dispatch.read_records(parent)
    (child,) = record.children
    assert child.continuation is not None and child.continuation.sequence == 1
    assert child.merge is not None
    assert child.merge.status == ("merged" if control == "agent6" else "retained")
    continued = [b for b in seen if "CONTINUE-OWNED" in json.dumps(b["messages"])]
    assert continued and len(continued) < len(seen)
    for body in seen:
        assert body["model"] == "critic"
        assert body["reasoning"] == {"effort": "high"}
        assert body["temperature"] == 0.2
    driver = sessions_manifest.read_manifest(runs / child.session_id).models.driver
    assert driver is not None and (driver.provider, driver.model, driver.effort) == (
        "p",
        "critic",
        "high",
    )
    assert "its kept clone" in json.dumps(parents[4]["messages"])
    stopped = json.dumps(parents[3]["messages"])
    assert "conversation at last call: 1 tokens; last ran" in stopped
    assert "last ran: unknown" not in stopped
    if control == "model" and committed:
        # `CHILD_HEAD_RULE` holds for a stopped child: its clone was on a detached HEAD.
        assert f"refs/agent6/{child.session_id}/head holds 1 commit" in stopped
    # The first request of the continuation, and no other, says which commit the parent holds.
    told = [
        str(message.get("content")).count(notices.Topic.SAVED.opener)
        for message in continued[0]["messages"]
    ]
    assert sum(told) == (1 if committed else 0)
    earlier = [b for b in seen if b not in continued]
    assert notices.Topic.SAVED.opener not in json.dumps([b["messages"] for b in earlier])
    if committed:
        saved = re.search(
            r"Your parent holds your commits up to ([0-9a-f]{12})\. It imports only a tip that"
            r" contains that commit\.</harness>",
            "\n".join(str(message.get("content")) for message in continued[0]["messages"]),
        )
        assert saved is not None
        # The commit the parent held at the continuation: the first work, without the second.
        assert "original work" in background._git(repo, "show", f"{saved[1]}:child.txt")
        with pytest.raises(subprocess.CalledProcessError):
            background._git(repo, "cat-file", "-e", f"{saved[1]}:continued.txt")
    assert children_cli._turn(continued[0]) > 0
    assert "earlier history was left out" in json.dumps(continued[0]["messages"])
    (cold,) = [
        row
        for line in (runs / child.session_id / "logs.jsonl").read_text().splitlines()
        if (row := json.loads(line))["type"] == "compact.cold_start"
    ]
    assert (cold["reason"], cold["action"]) == ("idle", "truncate")
    assert "original work" in json.dumps(continued[-1])
    assert (repo / "continued.txt").exists() is (control == "agent6")
    assert child.end is not None
    assert "continued" in background._git(repo, "show", f"{child.end.ref}:continued.txt")
    assert "parallel.child_continued" in (parent / "logs.jsonl").read_text()
    assert entry.cli_main(["--config", str(config), "resume", child.session_id]) == 2
    output = capsys.readouterr()
    assert "steer_child" in output.out + output.err


def test_a_child_that_rewrites_its_saved_commit_is_told_where_both_commits_are(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """A refused import and the refused continuation after it named a clone, not the commits.

    The parent's model could not read that clone, and its own repository held both commits.
    """
    repo = tmp_path / "repo"
    background._init_repo(repo)
    ready = threading.Event()
    parents: list[dict[str, Any]] = []
    commit = "git -c user.name=test -c user.email=test@example.com commit"

    def reply(body: dict[str, Any]) -> launch_env.Reply:
        task = children_cli._first_task(body)
        turn = children_cli._turn(body)
        text = json.dumps(body["messages"])
        if "PARENT:" in task:
            parents.append(body)
            ids = children_cli._started(body)
            sid = ids[0] if ids else ""
            if turn == 1:
                assert ready.wait(120)
            return [
                [("parallel", {"task": "CHILD: start the work"})],
                [("stop_background", {"id": sid})],
                [("read_background", {"id": sid, "wait_s": 120})],
                [("steer_child", {"id": sid, "text": "CONTINUE-OWNED: reword"})],
                [("read_background", {"id": sid, "wait_s": 120})],
                [("steer_child", {"id": sid, "text": "CONTINUE-OWNED: again"})],
                [("finish_session", {"summary": "child refused"})],
            ][min(turn, 6)]
        if "CONTINUE-OWNED" in text:
            if "--amend" not in text:
                return [("run_command", {"argv": ["sh", "-c", f"{commit} --amend -m reworded"]})]
            return [("finish_session", {"summary": "reworded"})]
        if turn == 0:
            return [("apply_edit", {"path": "child.txt", "new_string": "original work\n"})]
        if turn == 1:
            return [
                ("run_command", {"argv": ["sh", "-c", f"git add child.txt && {commit} -m child"]})
            ]
        ready.set()
        return [("run_command", {"argv": ["sleep", "60"]})]

    def hidden(_policy: object, _folder: pathlib.Path) -> bool:
        return False  # an isolation that shows the parent's commands no clone

    monkeypatch.setattr(tools_policy, "commands_read", hidden)
    with launch_env.scripted_provider(reply_for=reply) as (url, _calls):
        cfg = config_model.Config.model_validate(
            {
                "providers": {"p": {"backend": "openai", "base_url": url}},
                "models": {"default": {"model": "p/m"}},
                "git": {"control": "model", "worktree": {"base_dir": str(tmp_path / "clones")}},
                "sandbox": {"isolation": "none", "run_commands": "allow"},
                "harness": {"parallel": {"tool": True}, "verify": {"command": []}},
                "review": {"when": "never"},
            }
        )
        config = tmp_path / "config.toml"
        config.write_text(layer.materialize(cfg, explicit_leaves=frozenset()))
        monkeypatch.chdir(repo)
        code = entry.cli_main(
            ["--config", str(config), "run", "--auto-approve", "PARENT: continue child"]
        )
    output = capsys.readouterr()
    assert code == 0, output.out[-3000:] + output.err[-3000:]
    runs = paths.state_dir(repo) / "sessions" / "runs"
    (parent,) = [d for d in runs.iterdir() if not children_cli._CHILD_ID.search(d.name)]
    (record,) = child_dispatch.read_records(parent)
    (child,) = record.children
    (clone,) = (tmp_path / "clones").glob("*/*/child-1")
    ref = f"refs/agent6/{child.session_id}/head"
    held = background._git(repo, "rev-parse", ref)
    reworded = background._git(clone, "rev-parse", "HEAD")
    assert held != reworded
    for sha in (held, reworded):
        background._git(repo, "cat-file", "-e", sha)
    told = "\n".join(children_cli._text(message) for message in parents[-1]["messages"])
    assert (
        f"child {child.session_id} finished; {ref} stays at {held[:12]}, which the child's last"
        f" commit {reworded[:12]} does not contain. This repository holds both commits.</harness>"
    ) in told
    assert (
        f"child {child.session_id} could not continue: {ref} is at {held[:12]}, which does not"
        f" contain the child's saved commit {reworded[:12]}. This repository holds both commits."
    ) in told
    # No text of the parent's model names the clone, and `agent6 sessions show` still does.
    assert str(tmp_path / "clones") not in told
    (row,) = sessions_children.read_children(parent)
    assert f"kept clone: {clone}" in "\n".join(row.lines(depth=1))
    returned = [
        event
        for line in (parent / "logs.jsonl").read_text().splitlines()
        if (event := json.loads(line))["type"] == "parallel.returned"
    ]
    assert f"kept clone: {clone}" in transcript_text.parallel_returned_body(returned[-1])


@pytest.mark.parametrize("continued", [False, True], ids=["start", "resume"])
def test_a_child_cannot_share_its_clone_with_another_writer(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, continued: bool
) -> None:
    repo, clone = tmp_path / "repo", tmp_path / "clone"
    child_env.init_repo(repo)
    with launch_env.scripted_provider() as (url, calls):
        path, launch = child_env.launch_worker(repo, clone, child_env.config(url), monkeypatch)

        def run() -> subprocess.CompletedProcess[str]:
            return subprocess.run(
                child_launch.bootstrap_argv(),
                cwd=clone,
                capture_output=True,
                text=True,
                timeout=90,
                check=False,
            )

        if continued:
            first = run()
            assert first.returncode == 0, first.stdout + first.stderr
            child_launch.write(path.parent, launch.model_copy(update={"continuation": "finish"}))

        fd = lock.acquire_repo_writer(paths.state_dir(clone), clone, "standalone")
        assert fd is not None
        try:
            child = run()
        finally:
            lock.release_single_writer(fd)
        assert child.returncode == 2, child.stdout + child.stderr
        assert (
            "session 'standalone' is already driving this checkout" in child.stdout + child.stderr
        )
        assert len(calls) == int(continued)


@pytest.mark.parametrize("foreign", ["parent", "group", "number", "session", "clone", "reviewer"])
def test_a_private_launch_cannot_continue_another_child(
    tmp_path: pathlib.Path, foreign: str
) -> None:
    """A launch must match the record's complete child identity and its execution's clone."""
    launch = child_launch.ChildLaunch(
        worktree=tmp_path,
        record_state=tmp_path / "state",
        session_id="root-p1-l1",
        task="work",
        standing_dir=None,
        config=tmp_path / "config.toml",
        settings=kinds.ModelSettings(kinds.ModelRoute("p", "base")),
        driver_role="worker",
        parent="root",
        group="root-p1",
        number=1,
        continuation="finish",
    )
    record = sessions_manifest.SessionManifest.model_validate(
        {
            "session_id": launch.session_id,
            "task": "work",
            "mode": "run",
            "parallel": {"parent": "root", "group": "root-p1", "number": 1},
        }
    )
    assert child_resume.authorized(launch, record, session_id=launch.session_id, root=tmp_path)
    edits: dict[str, Any] = {
        "parent": {"parent": "other"},
        "group": {"group": "other-p1"},
        "number": {"number": 2},
        "session": {"session_id": "root-p1-l2"},
        "clone": {"worktree": tmp_path / "other"},
        "reviewer": {"contract": object()},
    }
    assert not child_resume.authorized(
        launch.model_copy(update=edits[foreign]),
        record,
        session_id=launch.session_id,
        root=tmp_path,
    )


@pytest.mark.parametrize("redirect", [True, False], ids=["redirected", "recreated"])
def test_a_changed_clone_cannot_continue_the_bound_child(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, redirect: bool
) -> None:
    repo, clone = tmp_path / "repo", tmp_path / "clone"
    child_env.init_repo(repo)
    with launch_env.scripted_provider() as (url, calls):
        path, _ = child_env.launch_worker(repo, clone, child_env.config(url), monkeypatch)
        argv = child_launch.bootstrap_argv()
        first = subprocess.run(
            argv, cwd=clone, capture_output=True, text=True, timeout=90, check=False
        )
        assert first.returncode == 0, first.stdout + first.stderr
        launch = child_launch.read_file(path)
        child_launch.write(path.parent, launch.model_copy(update={"continuation": "continue"}))
        clone.rename(tmp_path / "retired")
        target = tmp_path / "other" if redirect else clone
        child_repo.clone_worktree(repo, target)
        if redirect:
            clone.symlink_to(target, target_is_directory=True)
        child = subprocess.run(
            argv, cwd=clone, capture_output=True, text=True, timeout=90, check=False
        )
        assert child.returncode == 2 and "clone" in child.stderr, child.stdout + child.stderr
        assert len(calls) == 1
        directory = launch.record_state / "sessions" / "runs" / launch.session_id
        assert not any(
            json.loads(row)["type"] == "session.resume"
            for row in (directory / "logs.jsonl").read_text().splitlines()
        )


@pytest.fixture
def retained_child(tmp_path: pathlib.Path) -> child_records.ChildSpec:
    """Keep the stopped child's clone, private launch and journal for a continuation."""
    repo = tmp_path / "repo"
    background._init_repo(repo)
    state = paths.state_dir(repo)
    settings = kinds.ModelSettings(kinds.ModelRoute("p", "base"))
    spec = child_records.ChildSpec(1, "root-p1-l1", tmp_path / "clone", settings)
    child_repo.clone_worktree(repo, spec.worktree)
    private = layout.launch_dir(state, "root-p1")
    launch = child_launch.ChildLaunch(
        worktree=spec.worktree,
        clone=child_launch.CloneReceipt.capture(spec.worktree),
        record_state=state,
        session_id=spec.session_id,
        task="work",
        standing_dir=None,
        config=tmp_path / "config.toml",
        settings=settings,
        driver_role="worker",
        parent="root",
        group="root-p1",
        number=1,
    )
    child_launch.write(private, launch)
    directory = child_wait.child_dir(state, spec.session_id, mode=spec.mode)
    directory.mkdir(parents=True)
    (directory / "loop_state.json").write_text("{}")
    sink = event_log.EventSink(directory / "logs.jsonl")
    sink.emit(journal.SessionStart(user_task="work", mode="run", execution_id="original"))
    sink.emit(journal.SessionStop(execution_id="original", reason="interrupted", turns=1))
    sink.emit(
        journal.SessionResume(
            session_id=spec.session_id,
            execution_id="earlier",
            steer="work",
            mode="run",
            user_task="work",
            turn=1,
            messages=2,
        )
    )
    sink.emit(
        journal_operator.ApprovalPrompt(
            id="approval-1",
            prompt="Previous setup?",
            answers=ipc_approvals.SCOPE_ANSWERS,
            scope="command",
        )
    )
    sink.emit(journal.SessionStop(execution_id="earlier", reason="interrupted", turns=1))
    return spec


def test_child_launch_requires_a_plain_git_directory(
    retained_child: child_records.ChildSpec,
) -> None:
    """A common-directory pointer is not part of an independent child clone."""
    clone = retained_child.worktree
    (clone / ".git" / "commondir").write_text(".\n", encoding="utf-8")
    with pytest.raises(child_launch.LaunchError, match="independent child clone"):
        child_launch.CloneReceipt.capture(clone)


def test_parent_does_not_rebind_a_continuation_to_a_replaced_clone(
    tmp_path: pathlib.Path, retained_child: child_records.ChildSpec
) -> None:
    repo = tmp_path / "repo"
    state = paths.state_dir(repo)
    private = layout.launch_dir(state, "root-p1") / "child-1.json"
    before = private.read_bytes()
    cfg = config_model.Config()
    bound = child_env.workspace(
        cfg, repo, retained_child, "root-p1", record_state=state, parent="root"
    )
    retained_child.worktree.rename(tmp_path / "original")
    child_repo.clone_worktree(repo, retained_child.worktree)

    def unexpected_spawn(*_args: object, **_kwargs: object) -> tuple[None, int, str]:
        pytest.fail("a replaced clone cannot start")

    result = child_runtime.bridge_spawner(
        retained_child,
        "work",
        cfg=cfg,
        explicit_leaves=frozenset(),
        origin=repo,
        record_state=state,
        max_usd=None,
        group_id="root-p1",
        parent="root",
        continuation="finish",
        runtime=child_runtime.ChildRuntime(spawn=unexpected_spawn),
        workspace=bound,
    )
    assert isinstance(result, child_records.ChildResult)
    assert result.end.status == "never_started" and "clone" in result.end.error
    assert private.read_bytes() == before


def test_a_continuation_skips_complete_history_with_bounded_reads(
    tmp_path: pathlib.Path, retained_child: child_records.ChildSpec
) -> None:
    repo = tmp_path / "repo"
    state = paths.state_dir(repo)
    child = child_wait.child_dir(state, retained_child.session_id, mode=retained_child.mode)
    with (child / "logs.jsonl").open("ab") as fh:
        fh.write(b'{"type":"loop.note","text":"' + b"x" * (8 << 20) + b'"}\n')
        fh.write(b"{" + b" " * (2 << 20))

    def finished(*_args: object, **_kwargs: object) -> tuple[None, int, str]:
        return None, 1, "ended before report"

    tracemalloc.start()
    try:
        child_runtime.bridge_spawner(
            retained_child,
            "work",
            cfg=config_model.Config(),
            explicit_leaves=frozenset(),
            origin=repo,
            record_state=state,
            max_usd=None,
            group_id="root-p1",
            parent="root",
            continuation="finish",
            runtime=child_runtime.ChildRuntime(spawn=finished),
            workspace=child_env.workspace(
                config_model.Config(),
                repo,
                retained_child,
                "root-p1",
                record_state=state,
                parent="root",
            ),
        )
        assert tracemalloc.get_traced_memory()[1] < (4 << 20)
    finally:
        tracemalloc.stop()


@pytest.mark.parametrize("control", ["agent6", "model"])
@pytest.mark.parametrize("phase", ["unstarted", "short", "live", "finished", "other"])
def test_continuation_readiness_distinguishes_executions(
    tmp_path: pathlib.Path, retained_child: child_records.ChildSpec, control: str, phase: str
) -> None:
    """A new execution stays recognizable after its worker pid disappears."""
    spec = retained_child
    repo = tmp_path / "repo"
    state = paths.state_dir(repo)
    directory = child_wait.child_dir(state, spec.session_id, mode=spec.mode)
    sink = event_log.EventSink(directory / "logs.jsonl")

    def spawn(
        argv: list[str],
        cwd: pathlib.Path,
        *,
        ready: Callable[[int], pathlib.Path | None],
        stop_reason: Callable[[int], str],
        env: dict[str, str],
    ) -> tuple[pathlib.Path | None, int, str]:
        assert argv == child_launch.bootstrap_argv() and cwd == spec.worktree
        assert not stop_reason(os.getpid())
        process.write_worker_pid(directory, os.getpid())
        assert ready(os.getpid()) is None, "a live pid with the old journal is not a new start"
        launched = child_launch.read_file(pathlib.Path(env[child_launch.ENV]))
        # The launch names the preset its writer runs with.
        assert (launched.continuation, launched.preset) == ("finish", "no_review")
        if phase == "short":
            lines = sink.path.read_bytes().splitlines(keepends=True)
            sink.path.write_bytes(b"".join(lines[:-1]))
            assert ready(os.getpid()) is None, "an earlier resume is not this launch's report"
            return None, 0, "no new execution"
        if phase == "unstarted":
            return None, 0, "no new execution"
        process.emit_session_start(
            sink,
            directory,
            journal.SessionResume(
                session_id=spec.session_id,
                user_task="work",
                steer="finish",
                mode="run",
                turn=1,
                messages=2,
                execution_id="continued",
            ),
        )
        if phase == "other":
            process.clear_worker_pid(directory)
            assert ready(os.getppid()) is None, "the other worker's report cannot start this child"
            return None, os.getppid(), "no matching report"
        if phase == "finished":
            sink.emit(
                journal.SessionStop(execution_id="continued", reason="finish_session", turns=2)
            )
            process.clear_worker_pid(directory)
        try:
            assert ready(os.getpid()) == directory
            return directory, os.getpid(), ""
        finally:
            process.clear_worker_pid(directory)

    cfg = config_model.Config.model_validate(
        {"agent6": {"preset": "no_review"}, "git": {"control": control}}
    )
    result = child_runtime.bridge_spawner(
        spec,
        "work",
        cfg=cfg,
        explicit_leaves=frozenset(),
        origin=repo,
        record_state=state,
        max_usd=None,
        group_id="root-p1",
        parent="root",
        continuation="finish",
        runtime=child_runtime.ChildRuntime(spawn=spawn),
        workspace=child_env.workspace(
            cfg, repo, spec, "root-p1", record_state=state, parent="root"
        ),
    )
    assert isinstance(result, child_records.Launched) is (phase in {"live", "finished"})


@pytest.mark.parametrize("owner", ["ours", "other", "changed"])
def test_only_the_current_workers_preflight_can_receive_an_answer(
    tmp_path: pathlib.Path, retained_child: child_records.ChildSpec, owner: str
) -> None:
    """Only this launch's prompt can be relayed, while the same worker still owns it."""
    repo = tmp_path / "repo"
    state = paths.state_dir(repo)
    directory = child_wait.child_dir(state, retained_child.session_id, mode=retained_child.mode)
    parent = directory.with_name("root")
    parent.mkdir()
    if owner == "other":
        assert ipc_approvals.record_answer(
            parent, "session", "command", ipc_approvals.SCOPE_ANSWERS
        ).approved
    asked: list[str] = []

    def approve(request: operator_prompts.ApprovalRequest, /) -> operator_prompts.ApprovalAnswer:
        asked.append(request.prompt)
        if owner == "changed":
            process.write_worker_pid(directory, os.getppid())
        return operator_prompts.ApprovalAnswer(answer="yes", source="frontend")

    prompts = operator_prompts.OperatorPrompts(session_dir=parent, approver=approve)

    def spawn(
        argv: list[str],
        cwd: pathlib.Path,
        *,
        ready: Callable[[int], pathlib.Path | None],
        stop_reason: Callable[[int], str],
        env: dict[str, str],
    ) -> tuple[pathlib.Path | None, int, str]:
        pid = os.getpid()
        process.write_worker_pid(directory, os.getppid() if owner == "other" else pid)
        assert ready(pid) is None
        if owner == "ours":
            assert not stop_reason(pid)
            assert not asked and not ipc_approvals.answer_written(directory, "approval-1")
        event_log.EventSink(directory / "logs.jsonl").emit(
            journal_operator.ApprovalPrompt(
                id="approval-1",
                prompt="Current setup?",
                answers=ipc_approvals.SCOPE_ANSWERS,
                scope="command",
            )
        )
        assert not stop_reason(pid)
        return None, pid, "exited before start"

    result = child_runtime.run_child_to_completion(
        retained_child,
        "work",
        cfg=config_model.Config(),
        explicit_leaves=frozenset(),
        origin=repo,
        record_state=state,
        group="root-p1",
        parent="root",
        continuation="finish",
        runtime=child_runtime.ChildRuntime(spawn=spawn),
        watch=child_watch.ChildWatch(prompts, parent),
        workspace=child_env.workspace(
            config_model.Config(),
            repo,
            retained_child,
            "root-p1",
            record_state=state,
            parent="root",
        ),
    )
    assert (result.end.status, result.end.error) == (
        "never_started",
        f"exited before start; kept {retained_child.worktree}: earlier checkout;"
        f" kept {directory}: child session record",
    )
    assert ipc_approvals.answer_written(directory, "approval-1") is (owner == "ours")
    assert asked == ([] if owner == "other" else ["[attempt 1 root-p1-l1] Current setup?"])


def test_a_refused_worktree_base_leaves_the_child_out_of_the_continuation_offer(
    tmp_path: pathlib.Path,
) -> None:
    """A base_dir with '..' below the checkout raised out of the resumed parent's offer.

    The parent then failed to resume before its first model call; a launch still refuses.
    """
    repo = tmp_path / "repo"
    child_env.init_repo(repo)
    base = str(repo / "a" / ".." / "wt")
    cfg = config_model.Config.model_validate({"git": {"worktree": {"base_dir": base}}})
    child = child_dispatch.ChildRecord(
        session_id="co-p1-l1",
        number=1,
        task="work",
        model=None,
        merge=child_records.ChildMerge("retained"),
    )
    with pytest.raises(errors.OperatorError, match=r"git\.worktree\.base_dir"):
        worktrees.child_worktree_root(cfg, repo, "co-p1")
    assert not child_resume.recoverable(
        "co-p1", child, cfg=cfg, origin=repo, record_state=paths.state_dir(repo), parent="co"
    )

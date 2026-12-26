# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""One live run-mode worker per checkout: the checkout lock + park-and-resume flow.

Two concurrent run-mode workers share one working tree; each auto-commit is a
`git add -A` on whatever HEAD points at, so whichever run's branch was checked
out last received BOTH runs' commits. The repo-scoped flock refuses the second
worker up front, and the refused submission is PARKED (the manifest saves the
verbatim task) so the typed prompt is never dropped.
"""

from __future__ import annotations

import json
import os
import pathlib
import subprocess
import time
from typing import Any
from unittest import mock

import pytest

from agent6 import errors, paths
from agent6.app import execution, stamps
from agent6.app import run as app_run
from agent6.app.session import runtime as session_runtime
from agent6.app.session import setup as session_setup
from agent6.config import model as config_model
from agent6.models import validate
from agent6.sessions import layout as sessions_layout
from agent6.sessions import lock, manifest
from agent6.vcs.git import merge_ops, ref_read, status_read

_PARKED = manifest.ParkedStamp(task="do the saved thing", reason="checkout busy")


def test_repo_writer_second_acquire_refused_and_holder_named(tmp_path: pathlib.Path) -> None:
    fd = lock.acquire_repo_writer(tmp_path, tmp_path, "run-A")
    assert fd is not None
    try:
        assert lock.acquire_repo_writer(tmp_path, tmp_path, "run-B") is None
        assert lock.repo_writer_holder(tmp_path, tmp_path) == "run-A"
        assert lock.repo_writer_held(tmp_path, tmp_path) is True
    finally:
        lock.release_single_writer(fd)
    # Released: the checkout is free again and the probe agrees.
    assert lock.repo_writer_held(tmp_path, tmp_path) is False
    fd2 = lock.acquire_repo_writer(tmp_path, tmp_path, "run-B")
    assert fd2 is not None
    lock.release_single_writer(fd2)


def test_one_probe_does_not_read_another_probe_as_a_live_run(tmp_path: pathlib.Path) -> None:
    """One probe does not read another probe as a live run.

    A probe that takes the exclusive lock to ask whether anyone holds it makes two at once (a web
    hub and a TUI, or two hub tabs) each report the other as a run driving the checkout, refusing a
    submission nothing was blocking.
    """
    import os
    import threading

    from agent6 import portable

    lock_path = lock.checkout_lock_path(tmp_path, tmp_path)
    created = lock.acquire_repo_writer(tmp_path, tmp_path, "run-A")  # creates the file
    assert created is not None
    lock.release_single_writer(created)  # the checkout is free: only a probe holds anything
    probing = threading.Event()
    done = threading.Event()

    def _hold_probe() -> None:
        fd = os.open(lock_path, os.O_RDWR)
        portable.lock_shared_nonblocking(fd)
        probing.set()
        done.wait(5.0)
        lock.release_single_writer(fd)

    thread = threading.Thread(target=_hold_probe)
    thread.start()
    try:
        assert probing.wait(5.0)
        assert lock.repo_writer_held(tmp_path, tmp_path) is False, "a probe read as a live writer"
    finally:
        done.set()
        thread.join(5.0)


def test_repo_writer_probe_does_not_hold(tmp_path: pathlib.Path) -> None:
    # The advisory probe must not itself keep the lock (it acquires + releases).
    assert lock.repo_writer_held(tmp_path, tmp_path) is False  # no lock file yet
    fd = lock.acquire_repo_writer(tmp_path, tmp_path, "run-A")
    assert fd is not None
    lock.release_single_writer(fd)
    assert lock.repo_writer_held(tmp_path, tmp_path) is False
    fd2 = lock.acquire_repo_writer(tmp_path, tmp_path, "run-C")
    assert fd2 is not None
    lock.release_single_writer(fd2)


def test_a_holder_name_that_cannot_be_written_leaves_the_checkout_free(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A failed write of the holder's name left the checkout locked with no fd to release.

    The lock is taken before the name is stamped. A caller that got an error, never the fd,
    could release nothing, so an in-process front-end refused every later run on the checkout.
    """

    def _disk_full(_fd: int, _length: int) -> None:
        raise OSError(28, "No space left on device")

    with monkeypatch.context() as patched:
        patched.setattr(os, "ftruncate", _disk_full)
        with pytest.raises(OSError, match="No space left"):
            lock.acquire_repo_writer(tmp_path, tmp_path, "run-A")

    fd = lock.acquire_repo_writer(tmp_path, tmp_path, "run-B")
    assert fd is not None
    lock.release_single_writer(fd)


def _init_repo(path: pathlib.Path) -> None:
    subprocess.run(["git", "init", "-q", "-b", "main", str(path)], check=True)
    subprocess.run(["git", "-C", str(path), "config", "user.email", "t@t"], check=True)
    subprocess.run(["git", "-C", str(path), "config", "user.name", "t"], check=True)
    (path / "README.md").write_text("hi\n", encoding="utf-8")
    subprocess.run(["git", "-C", str(path), "add", "-A"], check=True)
    subprocess.run(["git", "-C", str(path), "commit", "-q", "-m", "init"], check=True)


@pytest.fixture
def repo(tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch) -> pathlib.Path:
    """A tmp git repo with isolated state + a minimal runnable global config."""
    gdir = tmp_path / "cfg"
    (gdir / "agent6").mkdir(parents=True, exist_ok=True)
    (gdir / "agent6" / "config.toml").write_text(
        '[providers.anthropic]\nbackend = "anthropic"\n'
        '[models.default]\nmodel = "anthropic/claude-x"\n',
        encoding="utf-8",
    )
    monkeypatch.setenv("XDG_CONFIG_HOME", str(gdir))
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "state"))
    # No provider key here: the lifecycle's route preflight passes.

    monkeypatch.setattr(session_setup, "check_provider_keys", _no_missing_keys)
    repo = tmp_path / "repo"
    _init_repo(repo)
    monkeypatch.chdir(repo)
    return repo


def _no_missing_keys(*_a: object, **_k: object) -> None:
    """check_provider_keys stand-in for a unit test with no real provider key."""
    return None


def _load_cfg() -> config_model.Config:
    from agent6.config import layer

    return layer.load_effective(pathlib.Path.cwd(), ()).config


def test_second_run_parks_with_the_verbatim_task(repo: pathlib.Path) -> None:
    """A second run parks with the verbatim task.

    While a live worker holds the checkout, a second `run` submission is refused, but the exact
    typed prompt is saved as a parked, resumable run with no tree mutation (no stash, no branch
    cut).
    """
    from agent6.app import run

    state = paths.state_dir(repo)
    from agent6 import directive
    from agent6.viewmodel.session import log as session_log

    long_task = "fix the thing " + "x" * 5000  # > the 4000-char display cap
    holder_fd = lock.acquire_repo_writer(state, repo, "run-LIVE")
    try:
        rc = run.run_task(
            _load_cfg(),
            long_task,
            metric=directive.parse_metric_spec("maximize -- score"),
            started_at=time.time(),
            frontend=mock.MagicMock(),
            session_id="run-PARKED",
            mode="run",
        )
    finally:
        lock.release_single_writer(holder_fd)
    assert rc == 2
    layout = sessions_layout.SessionLayout(state_dir=state, session_id="run-PARKED")
    m = manifest.read_manifest(layout.session_dir)
    assert (
        metric := session_log.read_metric(layout.logs_path)
    ) and metric.spec == "maximize -- score"
    assert m.parked is not None
    assert m.parked.task == long_task  # verbatim, not the truncated display twin
    assert m.run_branch is None
    # No branch was cut and the tree is untouched.
    branches = subprocess.run(
        ["git", "-C", str(repo), "branch", "--list", "agent6/run-PARKED"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    assert branches.strip() == ""
    # The parked dir survives (it is a saved run, not a discardable husk) and
    # the listing tells the truth about it.
    from agent6.viewmodel import listing

    row = listing.summarize_session_dir(layout.session_dir)
    assert (row.status, row.detail) == ("parked", "checkout busy")


@pytest.mark.parametrize(
    ("holder", "who", "steered"),
    [("run-LIVE", "session 'run-LIVE'", "'run-LIVE'"), ("", "another session", "it")],
)
def test_the_parked_message_offers_a_run_in_its_own_worktree(
    repo: pathlib.Path, capsys: pytest.CaptureFixture[str], holder: str, who: str, steered: str
) -> None:
    """A run parked on a busy checkout was offered a resume and a child, never `run --worktree`.

    A holder that stamped no id read "session 'another run'", steered as if that were its id.
    """
    holder_fd = lock.acquire_repo_writer(paths.state_dir(repo), repo, holder)
    try:
        rc = app_run.run_task(
            _load_cfg(),
            "fix the thing",
            started_at=time.time(),
            frontend=mock.MagicMock(),
            session_id="run-PARKED",
            mode="run",
        )
    finally:
        lock.release_single_writer(holder_fd)
    assert rc == 2
    err = capsys.readouterr().err
    assert f"PARKED: {who} is already driving this checkout, and a second run-mode" in err
    assert "agent6 resume run-PARKED" in err
    assert f"by steering {steered} with:\n    /parallel 1 -- <the same task>" in err
    assert 'agent6 run --worktree "<the same task>"' in err


def test_resume_starts_a_parked_run_with_the_saved_task(
    repo: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`agent6 resume <parked-id>` starts a fresh run_task with the saved task under the same id.

    It releases its own locks first, so the fresh start can take them.
    """
    from agent6.app import resume as resume_mod
    from agent6.app import stamps

    state = paths.state_dir(repo)
    layout = sessions_layout.SessionLayout(state_dir=state, session_id="run-PARKED2")
    layout.ensure()
    stamps.write_session_manifest(
        layout,
        session_id="run-PARKED2",
        user_task="do the saved thing",
        base_sha="",
        base_branch="main",
        run_branch=None,
        cfg=_load_cfg(),
        mode="run",
    )
    stamps.stamp_parked(layout.session_dir, _PARKED)
    called: dict[str, Any] = {}

    def fake_run_task(cfg: config_model.Config, task: str, **kw: Any) -> int:
        called["task"] = task
        called["session_id"] = kw.get("session_id")
        called["mode"] = kw.get("mode")
        return 0

    monkeypatch.setattr(app_run, "run_task", fake_run_task)
    monkeypatch.setattr(session_setup, "check_provider_keys", _no_missing_keys)
    rc = resume_mod.resume_task(
        (), "run-PARKED2", started_at=time.time(), frontend=mock.MagicMock(), force=False
    )
    assert rc == 0
    assert called == {"task": "do the saved thing", "session_id": "run-PARKED2", "mode": "run"}
    # The delegation released the session-dir lock before handing off, so a real
    # run_task can re-acquire it: prove the lock is free.

    fd = lock.acquire_single_writer(layout.session_dir)
    assert fd is not None
    lock.release_single_writer(fd)


@pytest.mark.parametrize(
    ("holder", "who", "remedy"),
    [
        ("run-A", "session 'run-A'", "\n    agent6 stop run-A\n"),
        ("", "another session", " `agent6 ps` lists the live sessions.\n"),
    ],
)
def test_resume_refuses_while_another_run_drives_the_checkout(
    repo: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    holder: str,
    who: str,
    remedy: str,
) -> None:
    """Resuming run B while run A's worker is live in the same checkout refuses.

    A resumed worker drives the tree exactly like a fresh one. For a holder that stamped no id
    the refusal offered `agent6 stop another run`.
    """
    from agent6.app import resume as resume_mod

    state = paths.state_dir(repo)
    layout = sessions_layout.SessionLayout(state_dir=state, session_id="run-B")
    layout.ensure()
    layout.manifest_path.write_text(
        json.dumps(
            {
                "version": 0,
                "session_id": "run-B",
                "mode": "run",
                "base_sha": "",
                "base_branch": "main",
                "run_branch": "agent6/run-B",
                "user_task": "t",
            }
        )
        + "\n",
        encoding="utf-8",
    )
    holder_fd = lock.acquire_repo_writer(state, repo, holder)
    try:
        rc = resume_mod.resume_task(
            (), "run-B", started_at=time.time(), frontend=mock.MagicMock(), force=False
        )
    finally:
        lock.release_single_writer(holder_fd)
    assert rc == 2
    err = capsys.readouterr().err
    assert err.endswith(
        f"REFUSING: {who} is already driving this checkout; a second run-mode worker would"
        " interleave auto-commits on the one working tree. Wait for it, or stop it first:"
        f"{remedy}"
    )


@pytest.mark.parametrize(
    ("holder", "who"), [("run-LIVE", "session run-LIVE"), ("", "another session")]
)
def test_hub_new_work_preflight_refuses_while_checkout_busy(
    repo: pathlib.Path, monkeypatch: pytest.MonkeyPatch, holder: str, who: str
) -> None:
    """A hub refuses a New Work `run` submission up front while the checkout is busy.

    The refusal names the live run instead of spawning a detached run that parks and times out the
    locate; plan submissions are read-only and spawn freely. A holder that stamped no id read
    "session another session".
    """
    from agent6.ui import spawn

    def must_not_spawn(*a: object, **k: object) -> tuple[pathlib.Path | None, str]:
        raise AssertionError("must not spawn")

    monkeypatch.setattr(spawn, "spawn_and_locate", must_not_spawn)
    state = paths.state_dir(repo)
    holder_fd = lock.acquire_repo_writer(state, repo, holder)
    try:
        session_dir, err = spawn.spawn_new_work(repo, "run", "another task")
    finally:
        lock.release_single_writer(holder_fd)
    assert session_dir is None
    assert err.startswith(f"{who} is already driving this checkout; steer it with this task")


def test_hub_new_work_fans_out_while_checkout_busy(
    repo: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A hub's New Work fans out while the checkout is busy.

    A group takes no writer lock (its children clone the checkout), and the plain-run refusal tells
    the operator to `/parallel` instead, so the same check must not refuse the `/parallel` message
    before parsing it.
    """
    from agent6.ui import spawn

    spawned: list[str] = []

    def fake_spawn(
        cwd: pathlib.Path,
        mode: str,
        task: str,
        *,
        preset: str,
        model: str,
        effort: str,
        spec: str,
        options: object = None,
        config_paths: object = (),
    ) -> tuple[pathlib.Path | None, str]:
        spawned.append(f"{spec}:{task}")
        return repo / "run-P", ""

    monkeypatch.setattr(spawn, "_spawn_run", fake_spawn)

    def no_refusal(
        cwd: pathlib.Path,
        segments: object,
        config_paths: object = (),
        *,
        preset: str = "",
        model: str = "",
        effort: str = "",
    ) -> None:
        return None

    monkeypatch.setattr(validate, "directive_model_refusal", no_refusal)
    state = paths.state_dir(repo)
    holder_fd = lock.acquire_repo_writer(state, repo, "run-LIVE")
    try:
        session_dir, err = spawn.spawn_new_work(repo, "run", "/parallel 2 -- another task")
    finally:
        lock.release_single_writer(holder_fd)
    assert (session_dir, err) == (repo / "run-P", "")
    assert spawned == ["2:another task"]


def test_runs_show_reports_a_parked_run_as_parked(
    repo: pathlib.Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """`sessions show` reports a parked run as parked.

    The refusal hands the operator a run id to resume, so the show page leads with the listing's
    word; "unknown (no events yet)" reads as a broken husk and hides the one action that starts it.
    """
    from agent6.app import run
    from agent6.ui.cli import sessions_show

    state = paths.state_dir(repo)
    holder_fd = lock.acquire_repo_writer(state, repo, "run-LIVE")
    try:
        rc = run.run_task(
            _load_cfg(),
            "add a retry to the fetch helper",
            started_at=time.time(),
            frontend=mock.MagicMock(),
            session_id="run-PARKED",
            mode="run",
        )
    finally:
        lock.release_single_writer(holder_fd)
    assert rc == 2
    capsys.readouterr()  # drop the refusal message

    assert sessions_show._cmd_status("run-PARKED") == 0
    out = capsys.readouterr().out
    assert "status:     parked" in out
    assert "Environment: not recorded" in out


def test_parked_manifest_records_the_config_profile_not_the_sandbox_one(repo: pathlib.Path) -> None:
    """The parked manifest records the config preset, not the sandbox one.

    `harness.preset` is what resume feeds back to load_effective; the sandbox preset stamped there
    ('full', 'partial', 'none') makes `agent6 resume <parked-id>` die with "CONFIG ERROR: unknown
    preset 'full'" on every sandboxed host.
    """
    from agent6.app import run
    from agent6.config import layer

    state = paths.state_dir(repo)
    holder_fd = lock.acquire_repo_writer(state, repo, "run-LIVE")
    try:
        rc = run.run_task(
            _load_cfg(),
            "do the thing",
            started_at=time.time(),
            frontend=mock.MagicMock(),
            session_id="run-PROF",
            mode="run",
        )
    finally:
        lock.release_single_writer(holder_fd)
    assert rc == 2
    m = manifest.read_manifest(
        sessions_layout.SessionLayout(state_dir=state, session_id="run-PROF").session_dir
    )
    assert m.harness.preset == _load_cfg().agent6.preset  # the CONFIG preset ("none")
    # The exact call resume makes with it must not blow up on a sandbox word.
    layer.load_effective(repo, (), preset=m.harness.preset)


def test_parked_resume_passes_the_steer_through_to_run_task(
    repo: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`resume --steer` on a PARKED run.

    The resume seeds no steer for a parked run: run_task resets the bridge itself, so the
    follow-up must ride the delegation (initial_steer) instead of dying on the floor.
    """
    from agent6.app import resume as resume_mod
    from agent6.app import stamps

    state = paths.state_dir(repo)
    layout = sessions_layout.SessionLayout(state_dir=state, session_id="run-PSTEER")
    layout.ensure()
    stamps.write_session_manifest(
        layout,
        session_id="run-PSTEER",
        user_task="do the saved thing",
        base_sha="",
        base_branch="main",
        run_branch=None,
        cfg=_load_cfg(),
        mode="run",
    )
    stamps.stamp_parked(layout.session_dir, _PARKED)
    called: dict[str, Any] = {}

    def fake_run_task(cfg: config_model.Config, task: str, **kw: Any) -> int:
        called["initial_steer"] = kw.get("initial_steer")
        return 0

    monkeypatch.setattr(app_run, "run_task", fake_run_task)
    monkeypatch.setattr(session_setup, "check_provider_keys", _no_missing_keys)
    rc = resume_mod.resume_task(
        (),
        "run-PSTEER",
        started_at=time.time(),
        frontend=mock.MagicMock(),
        force=False,
        steer="also update the docs",
    )
    assert rc == 0
    assert called["initial_steer"] == "also update the docs"


def _parked_run(repo: pathlib.Path, session_id: str) -> sessions_layout.SessionLayout:
    """Write a run parked at submission, as a busy checkout leaves one."""
    layout = sessions_layout.SessionLayout(state_dir=paths.state_dir(repo), session_id=session_id)
    layout.ensure()
    stamps.write_session_manifest(
        layout,
        session_id=session_id,
        user_task="do the saved thing",
        base_sha="",
        base_branch="main",
        run_branch=None,
        cfg=_load_cfg(),
        mode="run",
    )
    stamps.stamp_parked(layout.session_dir, _PARKED)
    return layout


def _full_isolation(*_a: object, **_k: object) -> str:
    return "full"


def _ended(*_a: object, **_k: object) -> execution.ExecutionEnd:
    return execution.ExecutionEnd(0)


def test_a_parked_resume_queues_its_steer_once(
    repo: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`resume --steer` on a parked run queued the steer twice.

    The resume seeded the slot, and `run_task` then queued its own copy behind it: the
    stale-state clear keeps what was written since the execution began. The run would read
    the follow-up at its first boundary and again at its second.
    """
    from agent6.app import resume as resume_mod
    from agent6.sessions import ipc_steer

    layout = _parked_run(repo, "run-PONCE")
    monkeypatch.setattr(session_runtime, "select_isolation", _full_isolation)
    monkeypatch.setattr(execution, "run_execution", _ended)

    rc = resume_mod.resume_task(
        (),
        "run-PONCE",
        started_at=time.time(),
        frontend=mock.MagicMock(),
        force=False,
        steer="also update the docs",
    )

    assert rc == 0
    assert ipc_steer.read_steer_answer(layout.session_dir) == "also update the docs"
    assert ipc_steer.queued_steers(layout.session_dir) == ()


def test_a_parked_resume_queues_its_steer_with_the_images_sent_with_it(
    repo: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A steer with images reached a parked run twice, once without its images.

    A front-end records the images before it launches the resume. The resume queued them with
    the steer, and `run_task` put a second copy of the words alone in the slot.
    """
    from agent6 import operator_input
    from agent6.app import resume as resume_mod
    from agent6.sessions import ipc_steer

    layout = _parked_run(repo, "run-PIMG")
    image = operator_input.ImageRef(media_type="image/png", byte_size=4, sha256="0" * 64)
    message = operator_input.OperatorInput(parts=("match this screenshot", image))
    ipc_steer.write_launch_input(layout.session_dir, message, follow_up=True)
    monkeypatch.setattr(session_runtime, "select_isolation", _full_isolation)
    monkeypatch.setattr(execution, "run_execution", _ended)

    rc = resume_mod.resume_task(
        (),
        "run-PIMG",
        started_at=time.time(),
        frontend=mock.MagicMock(),
        force=False,
        steer=message.text,
    )

    assert rc == 0
    assert not ipc_steer.steer_request_pending(layout.session_dir)
    (queued,) = ipc_steer.queued_steers(layout.session_dir)
    assert (queued.text, queued.images) == (message.text, (image,))


@pytest.mark.parametrize("steer", ["", "also update the docs", "see this image"])
def test_a_parked_tasks_images_wait_for_its_start(
    repo: pathlib.Path, monkeypatch: pytest.MonkeyPatch, steer: str
) -> None:
    """Reading the resume steer consumed the parked task's images before its first turn."""
    from agent6 import operator_input
    from agent6.app import resume as resume_mod
    from agent6.sessions import ipc_steer

    image = operator_input.ImageRef(media_type="image/png", byte_size=4, sha256="0" * 64)
    message = operator_input.OperatorInput(parts=("match this screenshot", image))
    session_dir = sessions_layout.SessionLayout(
        state_dir=paths.state_dir(repo), session_id="run-PTASK"
    ).session_dir
    ipc_steer.write_launch_input(session_dir, message)
    holder_fd = lock.acquire_repo_writer(paths.state_dir(repo), repo, "run-LIVE")
    try:
        parked = app_run.run_task(
            _load_cfg(),
            message.text,
            started_at=time.time(),
            frontend=mock.MagicMock(),
            session_id="run-PTASK",
            mode="run",
        )
    finally:
        lock.release_single_writer(holder_fd)
    assert parked == 2
    follow_up = operator_input.OperatorInput(
        parts=(steer, image.model_copy(update={"sha256": "1" * 64})), message_id="m2"
    )
    if steer == "see this image":
        ipc_steer.write_launch_input(session_dir, follow_up, follow_up=True)
        steer = follow_up.text
    recorded: list[tuple[operator_input.ImageRef, ...]] = []

    def _execution(*_a: object, **_k: object) -> execution.ExecutionEnd:
        # The loop takes the record under the task's words when it starts.
        recorded.append(ipc_steer.take_launch_input(session_dir, message.text).images)
        return execution.ExecutionEnd(0)

    monkeypatch.setattr(session_runtime, "select_isolation", _full_isolation)
    monkeypatch.setattr(execution, "run_execution", _execution)

    rc = resume_mod.resume_task(
        (), "run-PTASK", started_at=time.time(), frontend=mock.MagicMock(), force=False, steer=steer
    )

    assert rc == 0
    assert recorded == [(image,)]
    if steer == follow_up.text:
        assert ipc_steer.queued_steers(session_dir) == (
            ipc_steer.QueuedSteer(text=steer, images=follow_up.images, message_id="m2"),
        )
    elif steer:
        assert ipc_steer.read_steer_answer(session_dir) == steer


def test_a_steer_survives_a_resume_that_parks_again(
    repo: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A resume that parked again lost its steer at the next resume.

    `run_task` seeded the steer and then parked on the busy checkout. The next start's
    stale-state clear took the slot for the last execution's and dropped it, though no loop
    had read it.
    """
    from agent6.app import resume as resume_mod
    from agent6.sessions import ipc_steer

    layout = _parked_run(repo, "run-PAGAIN")
    monkeypatch.setattr(session_runtime, "select_isolation", _full_isolation)
    monkeypatch.setattr(execution, "run_execution", _ended)

    def resume(steer: str, *, later: float) -> int:
        # Each start begins after the files the one before it wrote.
        return resume_mod.resume_task(
            (),
            "run-PAGAIN",
            started_at=time.time() + later,
            frontend=mock.MagicMock(),
            force=False,
            steer=steer,
        )

    holder_fd = lock.acquire_repo_writer(paths.state_dir(repo), repo, "run-LIVE")
    try:
        assert resume("also update the docs", later=0.0) == 2
        assert resume("and the changelog", later=60.0) == 2
    finally:
        lock.release_single_writer(holder_fd)
    parked = stamps.parked_stamp(layout.session_dir)
    assert parked is not None and parked.reason == "checkout busy"

    assert resume("", later=120.0) == 0
    assert [queued.text for queued in ipc_steer.queued_steers(layout.session_dir)] == [
        "also update the docs",
        "and the changelog",
    ]
    assert not ipc_steer.steer_request_pending(layout.session_dir)


@pytest.mark.parametrize("parked", [True, False])
def test_an_initial_steer_survives_a_refused_start(
    repo: pathlib.Path, monkeypatch: pytest.MonkeyPatch, parked: bool
) -> None:
    """The next start lost the unread follow-up when a dirty checkout refused this one."""
    from agent6.app import resume as resume_mod
    from agent6.sessions import ipc_steer

    sid = "run-REFUSED"
    directory = sessions_layout.SessionLayout(paths.state_dir(repo), sid).session_dir
    if parked:
        _parked_run(repo, sid)
    frontend = mock.MagicMock()
    frontend.capabilities.can_ask = False
    monkeypatch.setenv("AGENT6_DETACHED_AWAY", "deny")
    monkeypatch.setattr(session_runtime, "select_isolation", _full_isolation)
    monkeypatch.setattr(execution, "run_execution", _ended)

    def start(steer: str, *, later: float) -> int:
        started_at = time.time() + later
        if parked:
            return resume_mod.resume_task(
                (), sid, started_at=started_at, frontend=frontend, force=False, steer=steer
            )
        return app_run.run_task(
            _load_cfg(),
            "do the thing",
            started_at=started_at,
            frontend=frontend,
            session_id=sid,
            initial_steer=steer,
        )

    tracked = repo / "README.md"
    clean = tracked.read_bytes()
    tracked.write_text("operator edit\n", encoding="utf-8")
    assert start("also update the docs", later=0) == 2
    tracked.write_bytes(clean)
    assert start("", later=60) == 0
    assert ipc_steer.queued_steers(directory) == (
        ipc_steer.QueuedSteer(text="also update the docs"),
    )
    assert not ipc_steer.steer_request_pending(directory)


def test_run_task_seeds_initial_steer_on_the_bridge(
    repo: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """run_task's initial_steer lands on the bridge before the loop starts.

    Its first boundary poll finds it.
    """
    from agent6.app import run
    from agent6.sessions import ipc_steer

    d = sessions_layout.SessionLayout(
        state_dir=paths.state_dir(repo), session_id="run-STEERSEED"
    ).session_dir
    slot: list[tuple[bool, str | None]] = []

    def _execution(*_a: object, **_k: object) -> execution.ExecutionEnd:
        slot.append((ipc_steer.steer_request_pending(d), ipc_steer.take_steer_answer(d)))
        return execution.ExecutionEnd(0)

    monkeypatch.setattr(session_runtime, "select_isolation", _full_isolation)
    monkeypatch.setattr(execution, "run_execution", _execution)
    rc = run.run_task(
        _load_cfg(),
        "do the thing",
        started_at=time.time(),
        frontend=mock.MagicMock(),
        session_id="run-STEERSEED",
        mode="run",
        initial_steer="focus on tests",
    )
    assert rc == 0
    assert slot == [(True, "focus on tests")]


def test_teardown_raise_still_releases_both_writer_locks(
    repo: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A raise inside run_task's teardown must still release both writer flocks.

    A CLI exit drops them with the process anyway, but the ACP front-end calls run_task IN-PROCESS
    and outlives the run, where a leaked flock refused every later run on the session/checkout until
    the server restarted.
    """
    from agent6.app import run as run_mod

    def boom(*a: Any, **kw: Any) -> None:
        raise RuntimeError("fail with both writer locks held")

    # The first call past BOTH lock acquisitions on the clean-tree path.
    monkeypatch.setattr(stamps, "write_session_manifest", boom)
    frontend = mock.MagicMock()
    frontend.close_console_view.side_effect = OSError("teardown raise")
    with pytest.raises(OSError, match="teardown raise"):
        run_mod.run_task(
            _load_cfg(),
            "do a thing",
            started_at=time.time(),
            frontend=frontend,
            session_id="run-TD",
            mode="run",
        )
    # Both flocks are free for the next in-process run: the checkout's...
    state = paths.state_dir(repo)
    fd = lock.acquire_repo_writer(state, repo, "run-NEXT")
    assert fd is not None
    lock.release_single_writer(fd)
    # ...and the session dir's.
    fd2 = lock.acquire_single_writer(
        sessions_layout.SessionLayout(state_dir=state, session_id="run-TD").session_dir
    )
    assert fd2 is not None
    lock.release_single_writer(fd2)


def test_resume_teardown_raise_still_releases_both_writer_locks(
    repo: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A resume teardown raise still releases both writer locks.

    A front-end teardown failure must not strand either resume flock in an in-process editor server;
    later runs must not wait for a process restart.
    """
    from agent6.app import execution
    from agent6.app import resume as resume_mod
    from agent6.harness import loop_snapshot

    state = paths.state_dir(repo)
    layout = sessions_layout.SessionLayout(state_dir=state, session_id="run-RTD")
    layout.ensure()
    layout.manifest_path.write_text(
        json.dumps(
            {
                "version": 0,
                "session_id": "run-RTD",
                "mode": "run",
                "base_sha": "",
                "base_branch": "main",
                "run_branch": "agent6/run-RTD",
                "user_task": "t",
            }
        ),
        encoding="utf-8",
    )
    (layout.session_dir / "loop_state.json").write_text(
        loop_snapshot.SessionSnapshot(
            observed=None,
            messages=[],
            tool_calls=0,
            next_turn=1,
            root_task_id=None,
            original_task="t",
            verify_command=(),
        ).model_dump_json(),
        encoding="utf-8",
    )

    def _none(*_a: object, **_k: object) -> None:
        return None

    def _full(*_a: object, **_k: object) -> str:
        return "full"

    def _execution(*_a: object, **_k: object) -> execution.ExecutionEnd:
        return execution.ExecutionEnd(0)

    monkeypatch.setattr(session_setup, "check_provider_keys", _none)
    monkeypatch.setattr(session_runtime, "select_isolation", _full)
    monkeypatch.setattr(execution, "run_execution", _execution)
    frontend = mock.MagicMock()
    frontend.close_console_view.side_effect = OSError("resume teardown raise")
    with pytest.raises(OSError, match="resume teardown raise"):
        resume_mod.resume_task(
            (), "run-RTD", started_at=time.time(), frontend=frontend, force=False
        )

    repo_fd = lock.acquire_repo_writer(state, repo, "run-NEXT")
    assert repo_fd is not None
    lock.release_single_writer(repo_fd)
    session_fd = lock.acquire_single_writer(layout.session_dir)
    assert session_fd is not None
    lock.release_single_writer(session_fd)


def test_a_resume_that_fails_before_its_session_opens_releases_the_writer_lock(
    repo: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A resume that crashed while it read the journal kept the session's writer lock.

    An in-process front-end then refused every later resume of the session. Nothing of the
    session was opened, so its view is not closed either.
    """
    from agent6.app import resume as resume_mod
    from agent6.viewmodel.session import log as session_log

    layout = _parked_run(repo, "run-SCAN")

    def _unreadable(_path: pathlib.Path) -> None:
        raise OSError(5, "Input/output error")

    monkeypatch.setattr(session_log, "scan_session_log", _unreadable)
    frontend = mock.MagicMock()
    with pytest.raises(OSError, match="Input/output error"):
        resume_mod.resume_task(
            (), "run-SCAN", started_at=time.time(), frontend=frontend, force=False
        )

    fd = lock.acquire_single_writer(layout.session_dir)
    assert fd is not None
    lock.release_single_writer(fd)
    frontend.close_console_view.assert_not_called()


@pytest.mark.parametrize("lifecycle", ["run", "resume"])
def test_a_start_refused_by_a_live_sessions_lock_leaves_that_workers_pid(
    repo: pathlib.Path, capsys: pytest.CaptureFixture[str], lifecycle: str
) -> None:
    """A refusal that ran the session's teardown cleared the live worker's pid.

    Every surface then read the session as dead while its worker ran on. The refused start
    holds nothing of the session, so it closes no console view either.
    """
    from agent6.app import resume as resume_mod
    from agent6.sessions import process

    layout = sessions_layout.SessionLayout(state_dir=paths.state_dir(repo), session_id="run-LIVE")
    layout.ensure()
    stamps.write_session_manifest(
        layout,
        session_id="run-LIVE",
        user_task="do the saved thing",
        base_sha="",
        base_branch="main",
        run_branch=None,
        cfg=_load_cfg(),
        mode="run",
    )
    stamps.stamp_parked(layout.session_dir, _PARKED)
    # The live worker: it holds the session's writer lock and has written its pid.
    live_fd = lock.acquire_single_writer(layout.session_dir)
    assert live_fd is not None
    process.write_worker_pid(layout.session_dir, os.getpid())
    frontend = mock.MagicMock()
    try:
        if lifecycle == "run":
            rc = app_run.run_task(
                _load_cfg(),
                "do the saved thing",
                started_at=time.time(),
                frontend=frontend,
                session_id="run-LIVE",
                mode="run",
            )
        else:
            rc = resume_mod.resume_task(
                (), "run-LIVE", started_at=time.time(), frontend=frontend, force=False
            )
    finally:
        lock.release_single_writer(live_fd)
    assert rc == 2
    err = capsys.readouterr().err
    assert "already being driven by another agent6 process" in err
    # The refusal said to wait and named none of the commands that reach a live run.
    for command in ("agent6 steer run-LIVE TEXT", "agent6 attach run-LIVE", "agent6 stop run-LIVE"):
        assert f"`{command}`" in err
    assert process.read_worker_pid(layout.session_dir) == os.getpid()
    frontend.close_console_view.assert_not_called()


def test_resume_drops_a_stop_written_between_executions(
    repo: pathlib.Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Resume drops a stop written between executions.

    This execution's start is the threshold: a marker older than it is stale, whatever the journal
    says. Keeping every marker younger than the journal's last line lets a stop that landed after
    the previous execution ended (nobody honoured it) stop the next execution at its first step.
    """
    import os

    from agent6.app import resume as resume_mod
    from agent6.sessions import ipc

    state = paths.state_dir(repo)
    layout = sessions_layout.SessionLayout(state_dir=state, session_id="run-C")
    layout.ensure()
    layout.manifest_path.write_text(
        json.dumps(
            {
                "version": 0,
                "session_id": "run-C",
                "mode": "run",
                "base_sha": "",
                "base_branch": "main",
                "run_branch": "agent6/run-C",
                "user_task": "t",
            }
        )
        + "\n",
        encoding="utf-8",
    )
    layout.logs_path.write_text(
        '{"type": "session.start", "mode": "run", "user_task": "t"}\n'
        '{"type": "session.stop", "reason": "budget_exhausted", "verification": "unverified"}\n',
        encoding="utf-8",
    )
    execution_end = time.time() - 20
    os.utime(layout.logs_path, (execution_end, execution_end))
    (layout.session_dir / "steer.request").write_text("", encoding="utf-8")
    os.utime(layout.session_dir / "steer.request", (execution_end - 10, execution_end - 10))
    ipc.request_stop(layout.session_dir, "turn")
    os.utime(layout.session_dir / "stop.request", (execution_end + 10, execution_end + 10))
    holder_fd = lock.acquire_repo_writer(state, repo, "run-A")
    try:
        rc = resume_mod.resume_task(
            (), "run-C", started_at=time.time(), frontend=mock.MagicMock(), force=False
        )
    finally:
        lock.release_single_writer(holder_fd)
    assert rc == 2  # the checkout is busy: refused after the sweep
    assert "run-A" in capsys.readouterr().err
    assert ipc.read_stop_request(layout.session_dir) is not None
    assert not (layout.session_dir / "steer.request").exists()


def test_a_reused_ask_dir_drops_the_previous_executions_markers_and_keeps_this_executions(
    repo: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A reused ask dir drops the previous execution's markers and keeps this one's.

    An ask session reuses its dir under the same id (transient Q&A), so the second execution must
    not start on the first execution's leftover markers. A marker older than this execution's start
    is stale, even one younger than the journal (a steer typed after the execution ended); one
    written since the execution began (an editor's cancel while it came up) is this execution's.
    """
    import os

    from agent6.app import execution
    from agent6.app import run as run_mod
    from agent6.sessions import ipc, ipc_steer

    state = paths.state_dir(repo)
    layout = sessions_layout.SessionLayout(state_dir=state, session_id="chat", subdir="asks")
    layout.ensure()
    layout.logs_path.write_text(
        '{"type": "session.start", "mode": "ask", "user_task": "q"}\n'
        '{"type": "session.stop", "reason": "finish_session", "verification": "passed"}\n',
        encoding="utf-8",
    )
    execution_end = time.time() - 20
    os.utime(layout.logs_path, (execution_end, execution_end))
    (layout.session_dir / "steer.request").write_text("", encoding="utf-8")
    os.utime(layout.session_dir / "steer.request", (execution_end + 10, execution_end + 10))
    started_at = time.time() - 5
    ipc.request_stop(layout.session_dir, "turn")  # the cancel, after the execution began
    seen: list[tuple[bool, bool]] = []

    def _execution(*_a: object, **_k: object) -> execution.ExecutionEnd:
        d = layout.session_dir
        seen.append((ipc_steer.steer_request_pending(d), ipc.worker_stop(d).interrupted()))
        return execution.ExecutionEnd(rc=0)

    monkeypatch.setattr(execution, "run_execution", _execution)
    rc = run_mod.run_task(
        _load_cfg(),
        "again?",
        started_at=started_at,
        execution_id="turn",
        frontend=mock.MagicMock(),
        session_id="chat",
        mode="ask",
    )
    assert rc == 0
    assert seen == [(False, True)]


def test_resume_treats_a_file_that_arrived_between_executions_as_the_operators(
    repo: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Resume treats a file that arrived between executions as the operator's.

    The untracked set is recorded at the run's first execution, so a log or note the operator wrote
    between executions is untracked at the resume's start yet absent from the set, and the resumed
    execution's first checkpoint would commit it. At resume, every currently untracked file that no
    tool call of the run wrote joins the set; the run's own uncommitted file stays its own.
    """
    from agent6.app import execution
    from agent6.app import resume as resume_mod
    from agent6.config import secret_store
    from agent6.harness import loop_snapshot

    secret_store.save_secret("anthropic", "x")  # the provider preflight runs before the execution
    state = paths.state_dir(repo)
    layout = sessions_layout.SessionLayout(state_dir=state, session_id="run-U")
    layout.ensure()
    layout.manifest_path.write_text(
        json.dumps(
            {
                "version": 0,
                "session_id": "run-U",
                "mode": "run",
                "base_sha": "",
                "base_branch": "main",
                "run_branch": "agent6/run-U",
                "user_task": "t",
            }
        )
        + "\n",
        encoding="utf-8",
    )
    layout.logs_path.write_text(
        '{"type": "session.start", "mode": "run", "user_task": "t"}\n'
        '{"type": "tool.result", "name": "apply_edit", "ok": true, "paths": ["mine.txt"]}\n'
        '{"type": "session.stop", "reason": "budget_exhausted", "verification": "unverified"}\n',
        encoding="utf-8",
    )
    snapshot = loop_snapshot.SessionSnapshot(
        observed=None,
        messages=[],
        tool_calls=0,
        next_turn=1,
        root_task_id=None,
        original_task="t",
        verify_command=(),
    )
    (layout.session_dir / "loop_state.json").write_text(
        snapshot.model_dump_json(), encoding="utf-8"
    )
    (repo / "mine.txt").write_text("the run's, uncommitted\n", encoding="utf-8")
    # A file a command of the run created and a checkpoint recorded: chain
    # commits never touch the index, so it reads untracked for the whole run.
    (repo / "built.txt").write_text("a build output\n", encoding="utf-8")
    (repo / "réponse.txt").write_text("git quotes this name in ls-tree\n", encoding="utf-8")
    assert merge_ops.chain_commit(
        repo, "turn 1", ref=ref_read.chain_ref_for("run-U"), fallback_parent=None
    )
    (repo / "note.md").write_text("the operator's\n", encoding="utf-8")
    seen: list[frozenset[str]] = []

    def _execution(
        cfg: object, layout: object, inputs: execution.ExecutionInputs, **_k: object
    ) -> execution.ExecutionEnd:
        seen.append(inputs.untracked_at_start)
        return execution.ExecutionEnd(rc=0)

    monkeypatch.setattr(execution, "run_execution", _execution)
    monkeypatch.setattr(execution, "run_execution", _execution)
    rc = resume_mod.resume_task(
        (), "run-U", started_at=time.time(), frontend=mock.MagicMock(), force=False
    )
    assert rc == 0
    assert seen == [frozenset({"note.md"})]
    assert sessions_layout.read_untracked_at_start(layout.session_dir) == frozenset({"note.md"})
    # The check decides what the run may commit: a git failure refuses the
    # resume instead of quietly committing the operator's file as run work.
    layout.logs_path.write_text(
        layout.logs_path.read_text(encoding="utf-8")
        + '{"type": "session.resume"}\n'
        + '{"type": "session.stop", "reason": "budget_exhausted", "verification": "unverified"}\n',
        encoding="utf-8",
    )

    def _broken(_cwd: pathlib.Path) -> frozenset[str]:
        raise errors.GitError("git status failed: index.lock exists")

    monkeypatch.setattr(status_read, "untracked_paths", _broken)
    seen.clear()
    rc = resume_mod.resume_task(
        (), "run-U", started_at=time.time(), frontend=mock.MagicMock(), force=False
    )
    assert rc == 2 and seen == []


def test_resume_after_a_death_mid_turn_takes_the_files_that_appeared_as_the_runs(
    repo: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """A file the killed command wrote was classed as the operator's and left out of every commit.

    The run then ended passed over a tree whose merge lacked the file. A call of the turn the
    execution died in may have written what appeared, so it stays the run's; a clean end keeps
    the rule that an arrival is the operator's.
    """
    from agent6.app import execution
    from agent6.app import resume as resume_mod
    from agent6.config import secret_store
    from agent6.harness import loop_snapshot

    secret_store.save_secret("anthropic", "x")  # the provider preflight runs before the execution
    state = paths.state_dir(repo)
    layout = sessions_layout.SessionLayout(state_dir=state, session_id="run-K")
    layout.ensure()
    head = subprocess.run(
        ["git", "-C", str(repo), "rev-parse", "HEAD"], capture_output=True, text=True, check=True
    ).stdout.strip()
    layout.manifest_path.write_text(
        json.dumps(
            {
                "version": 0,
                "session_id": "run-K",
                "mode": "run",
                # A real base: with one, a file taken as the run's was then treated as outside.
                "base_sha": head,
                "base_branch": "main",
                "run_branch": "agent6/run-K",
                "user_task": "t",
            }
        )
        + "\n",
        encoding="utf-8",
    )
    # No session.stop: the worker was killed while the turn's command ran.
    layout.logs_path.write_text(
        '{"type": "session.start", "mode": "run", "user_task": "t"}\n'
        '{"type": "tool.call", "name": "run_command", "args_preview": {"argv": ["sh", "gen.sh"]}}'
        "\n",
        encoding="utf-8",
    )
    snapshot = loop_snapshot.SessionSnapshot(
        observed=None,
        messages=[],
        tool_calls=0,
        next_turn=1,
        root_task_id=None,
        original_task="t",
        verify_command=(),
    )
    (layout.session_dir / "loop_state.json").write_text(
        snapshot.model_dump_json(), encoding="utf-8"
    )
    call = {"type": "tool_use", "id": "t1", "name": "run_command", "input": {"argv": ["sh"]}}
    marker = layout.session_dir / loop_snapshot.TURN_IN_FLIGHT_NAME
    loop_snapshot.write_turn_marker(marker, loop_snapshot.TurnInFlight(turn=1, assistant=(call,)))
    (repo / "helper.py").write_text("VALUE = 1\n", encoding="utf-8")
    seen: list[frozenset[str]] = []

    def _execution(
        cfg: object, layout: object, inputs: execution.ExecutionInputs, **_k: object
    ) -> execution.ExecutionEnd:
        seen.append(inputs.untracked_at_start)
        return execution.ExecutionEnd(rc=0)

    monkeypatch.setattr(execution, "run_execution", _execution)
    monkeypatch.setattr(execution, "run_execution", _execution)

    rc = resume_mod.resume_task(
        (), "run-K", started_at=time.time(), frontend=mock.MagicMock(), force=False
    )

    assert rc == 0
    assert seen == [frozenset()]
    assert sessions_layout.read_untracked_at_start(layout.session_dir) == frozenset()
    err = capsys.readouterr().err
    assert "taken as this run's: helper.py" in err
    assert "as yours" not in err


def test_resume_of_a_child_from_the_origin_checkout_refuses(
    repo: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Direct child resume refuses before execution and offers parent continuation or a fork."""
    from agent6.app import execution
    from agent6.app import resume as resume_mod
    from agent6.config import secret_store
    from agent6.harness import loop_snapshot

    secret_store.save_secret("anthropic", "x")
    state = paths.state_dir(repo)
    layout = sessions_layout.SessionLayout(state_dir=state, session_id="fan-AAAA11-l1")
    layout.ensure()
    layout.manifest_path.write_text(
        json.dumps(
            {
                "version": 0,
                "session_id": "fan-AAAA11-l1",
                "mode": "run",
                "base_sha": "",
                "base_branch": "main",
                "run_branch": "agent6/fan-AAAA11-l1",
                "user_task": "t",
                "parallel": {"group": "fan-AAAA11", "number": 1, "parent": "fan-AAAA11"},
            }
        )
        + "\n",
        encoding="utf-8",
    )
    layout.logs_path.write_text(
        '{"type": "session.start", "mode": "run", "user_task": "t"}\n'
        '{"type": "session.stop", "reason": "budget_exhausted", "verification": "unverified"}\n',
        encoding="utf-8",
    )
    snapshot = loop_snapshot.SessionSnapshot(
        observed=None,
        messages=[],
        tool_calls=0,
        next_turn=1,
        root_task_id=None,
        original_task="t",
        verify_command=(),
    )
    (layout.session_dir / "loop_state.json").write_text(
        snapshot.model_dump_json(), encoding="utf-8"
    )
    ran: list[object] = []

    def _execution(*_a: object, **_k: object) -> execution.ExecutionEnd:
        ran.append(1)
        return execution.ExecutionEnd(rc=0)

    monkeypatch.setattr(execution, "run_execution", _execution)
    monkeypatch.setattr(execution, "run_execution", _execution)

    rc = resume_mod.resume_task(
        (), "fan-AAAA11-l1", started_at=time.time(), frontend=mock.MagicMock(), force=False
    )

    assert rc == 2 and ran == []
    err = capsys.readouterr().err
    assert "fan-AAAA11-l1 is a child of fan-AAAA11" in err
    assert "its parent can continue it with steer_child after it stops" in err
    assert "Direct child resume is unavailable" in err
    assert '`agent6 fork fan-AAAA11-l1 --steer "..."` starts independent work.' in err


def test_a_run_started_in_a_subdirectory_shares_the_checkouts_lock(tmp_path: pathlib.Path) -> None:
    """The lock is one per CHECKOUT, wherever the operator stood when they started the run.

    Keyed on the cwd, a run from `src/` took a lock of its own and drove the working tree beside the
    run holding the root's.
    """
    repo = tmp_path / "repo"
    (repo / "src").mkdir(parents=True)
    subprocess.run(["git", "init", "-q", "-b", "main", str(repo)], check=True)
    state = tmp_path / "state"
    fd = lock.acquire_repo_writer(state, repo, "run-A")
    assert fd is not None
    try:
        assert lock.repo_writer_held(state, repo / "src") is True
        assert lock.repo_writer_holder(state, repo / "src") == "run-A"
        assert lock.acquire_repo_writer(state, repo / "src", "run-B") is None
    finally:
        lock.release_single_writer(fd)

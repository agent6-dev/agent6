# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""The per-turn checkpoint store and `agent6 fork`.

The loop's pre-call save writes `checkpoints/<NNNN>.json` with head_sha and graph_version; `agent6
fork` clones state, writes the lineage fields, cuts the branch and appends `lineage.jsonl`; a run
from before checkpoints existed forks with a warning.
"""

from __future__ import annotations

import contextlib
import datetime
import itertools
import json
import pathlib
import shutil
import subprocess
import time
import types
from collections.abc import Callable, Generator
from typing import Any
from unittest import mock

import pytest

from agent6 import kinds, pack, paths
from agent6.app import execution
from agent6.app import fork as app_fork
from agent6.app import resume as app_resume
from agent6.app.session import runtime as session_runtime
from agent6.app.session import setup as session_setup
from agent6.config import model as config_model
from agent6.graph import curator, storage
from agent6.harness import (
    loop,
    loop_advice,
    loop_conversation,
    loop_resume,
    loop_snapshot,
    loop_state,
    quiet_turns,
    result_fit,
    run_chain,
    toolset,
)
from agent6.sessions import attachments, event_log, ipc_questions, journal_operator, outputs
from agent6.sessions import layout as sessions_layout
from agent6.sessions import manifest as sessions_manifest
from agent6.tools import dispatch, operator_prompts
from agent6.ui.cli import entry, fork, resume
from agent6.vcs.git import command as git_command
from agent6.vcs.git import merge_ops, ref_read, tree_read, worktree_ops
from agent6.viewmodel.session import view as state_view
from tests import harness_env
from tests.unit import test_mcp_images as images
from tests.unit import test_opening_task, test_operator_images, turn_context

pytestmark = pytest.mark.usefixtures("linked_worktrees")


def _silent(_: str) -> None:
    return None


def _git_repo(path: pathlib.Path) -> str:
    path.mkdir(parents=True, exist_ok=True)
    subprocess.run(["git", "init", "-q", "-b", "main"], cwd=path, check=True)
    subprocess.run(["git", "config", "user.email", "t@example.com"], cwd=path, check=True)
    subprocess.run(["git", "config", "user.name", "t"], cwd=path, check=True)
    (path / "seed.txt").write_text("seed\n")
    subprocess.run(["git", "add", "seed.txt"], cwd=path, check=True)
    subprocess.run(["git", "commit", "-q", "-m", "init"], cwd=path, check=True)
    return subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=path, capture_output=True, text=True, check=True
    ).stdout.strip()


def _wf(
    root: pathlib.Path | None = None,
    *,
    ref: str | None = None,
    fallback_parent: str | None = None,
    branch: str | None = None,
    per_turn: bool = True,
    base_sha: str = "",
    **kw: Any,
) -> loop.Harness:
    defaults: dict[str, Any] = {
        "chain": run_chain.RunChain(
            root or pathlib.Path("/tmp"),
            ref=ref,
            branch=branch,
            fallback_parent=fallback_parent,
            per_turn=per_turn,
            base_sha=base_sha,
        ),
        "config": mock.MagicMock(
            models=turn_context.role_models(),
            harness=mock.MagicMock(
                standing_patience=-1,
                **turn_context.GUARD_DEFAULTS,
                verify=mock.MagicMock(command=(), at_start=True, retries=2),
                prompt=mock.MagicMock(system_prompt_file=""),
            ),
        ),
        "provider": mock.MagicMock(),
        "dispatcher": mock.MagicMock(
            last_verification=None,
            execution_id="execution",
            verify_withheld=False,
        ),
        "logger": _silent,
    }
    defaults.update(kw)
    return harness_env.build(**defaults)


# --- checkpoint store -------------------------------------------------------


@pytest.mark.parametrize("with_image", ["", "file", "mcp"])
def test_save_snapshot_writes_per_turn_checkpoint(tmp_path: pathlib.Path, with_image: str) -> None:
    """`save_resume_snapshot` writes loop_state.json and a per-turn checkpoint with the sha."""
    repo = tmp_path / "repo"
    head = _git_repo(repo)
    session_dir = tmp_path / "run"
    session_dir.mkdir()
    snap = session_dir / "loop_state.json"

    curator = mock.MagicMock()
    curator.graph_version = 7
    config = types.SimpleNamespace(
        sandbox=types.SimpleNamespace(hide_paths=()),
        git=types.SimpleNamespace(commit=types.SimpleNamespace(checkpoint_message="agent6")),
        models=turn_context.role_models(),
        harness=types.SimpleNamespace(
            standing_patience=-1,
            **turn_context.GUARD_DEFAULTS,
            verify=types.SimpleNamespace(at_start=True, retries=2, command="auto", timeout_s=60.0),
            metric=types.SimpleNamespace(goal=None),
        ),
    )
    wf = _wf(root=repo, config=config, resume_state_path=snap, curator=curator)
    state = loop_state.LoopState(original_task="t", tool_calls=0)

    state.system, state.tool_calls, state.root_task_id = "s", 0, None
    conversation = loop_conversation.Conversation()
    conversation.notice("task")
    if with_image == "mcp":
        with images.peer_dispatch(repo, images.pair()) as dispatcher:
            images._turn(dispatcher, conversation, images.NAME)
    elif with_image:
        assistant = conversation.assistant(
            [{"type": "tool_use", "id": "i1", "name": "read_file", "input": {"path": "page.png"}}]
        )
        image = kinds.MediaAttachment(b"private pixels", "image/png", "page.png")
        conversation.results(
            [
                loop_conversation.ToolResultItem(
                    "i1", image.summary(), assistant.tool_uses[0], (image,)
                )
            ]
        )
    loop_resume.save_resume_snapshot(
        wf, state, conversation.to_wire(), next_turn=3, write_checkpoint=True
    )

    # checkpoints live next to loop_state.json (the session dir).
    cp = session_dir / "checkpoints" / "0003.json"
    assert snap.is_file()
    assert cp.is_file(), "per-turn checkpoint must be written"

    stored = json.loads(cp.read_text())
    assert all(set(message) == {"$object"} for message in stored["messages"])
    assert json.loads(snap.read_text())["messages"][0]["role"] == "user"
    loaded = loop_snapshot.load_session_snapshot(cp)
    if with_image == "mcp":
        restored = loop_conversation.Conversation.from_wire(loaded.messages)
        (result,) = restored.to_wire()[-1]["content"]
        text = result["content"]
        assert result["tool_use_id"] == "t1-0" and isinstance(text, str)
        assert (
            "safe text" in text and "read_file" not in text and text.count("payload_omitted") == 2
        )
        assert text.count(images.NAME) == 2
        images.check_records(
            b"".join(f.read_bytes() for f in session_dir.rglob("*") if f.is_file())
        )
    elif with_image:
        for text in (snap.read_text(), loaded.model_dump_json()):
            assert "cHJpdmF0ZSBwaXhlbHM=" not in text
            assert "payload_omitted" in text and "page.png" in text
        restored = loop_conversation.Conversation.from_wire(loaded.messages)
        last = restored.messages[-1]
        assert isinstance(last, loop_conversation.UserMessage)
        assert isinstance(last.items[0], loop_conversation.ToolResultItem)
        assert last.items[0].attachments == ()
        assert "read_file" in last.items[0].content
    assert loaded.next_turn == 3
    assert loaded.head_sha == head
    assert loaded.graph_version == 7
    assert json.loads(snap.read_text())["head_sha"] == head


def test_checkpoints_are_append_only(tmp_path: pathlib.Path) -> None:
    """Each turn writes a distinct checkpoint; older ones are never overwritten."""
    repo = tmp_path / "repo"
    _git_repo(repo)
    session_dir = tmp_path / "run"
    session_dir.mkdir()
    snap = session_dir / "loop_state.json"
    config = types.SimpleNamespace(
        sandbox=types.SimpleNamespace(hide_paths=()),
        git=types.SimpleNamespace(commit=types.SimpleNamespace(checkpoint_message="agent6")),
        models=turn_context.role_models(),
        harness=types.SimpleNamespace(
            standing_patience=-1,
            **turn_context.GUARD_DEFAULTS,
            verify=types.SimpleNamespace(at_start=True, retries=2, command="auto", timeout_s=60.0),
            metric=types.SimpleNamespace(goal=None),
        ),
    )
    wf = _wf(root=repo, config=config, resume_state_path=snap)
    state = loop_state.LoopState(original_task="t", tool_calls=0)
    for turn in (1, 2, 3):
        state.system, state.tool_calls, state.root_task_id = "s", 0, None
        loop_resume.save_resume_snapshot(
            wf,
            state,
            [{"role": "user", "content": f"turn {turn}"}],
            next_turn=turn,
            write_checkpoint=True,
        )
    cp_dir = session_dir / "checkpoints"
    assert sorted(p.name for p in cp_dir.glob("*.json")) == ["0001.json", "0002.json", "0003.json"]
    # Turn 1's payload was not clobbered by later turns.
    assert (
        loop_snapshot.load_session_snapshot(cp_dir / "0001.json").messages[0]["content"] == "turn 1"
    )


def test_only_the_pre_call_save_writes_the_numbered_checkpoint(tmp_path: pathlib.Path) -> None:
    """Only the pre-call save names a checkpoint, so `fork --at-turn N` means one state.

    Every save still advances loop_state.json, which resume and the default fork follow.
    """
    repo = tmp_path / "repo"
    _git_repo(repo)
    session_dir = tmp_path / "run"
    session_dir.mkdir()
    snap = session_dir / "loop_state.json"
    config = types.SimpleNamespace(
        sandbox=types.SimpleNamespace(hide_paths=()),
        git=types.SimpleNamespace(commit=types.SimpleNamespace(checkpoint_message="agent6")),
        models=turn_context.role_models(),
        harness=types.SimpleNamespace(
            standing_patience=-1,
            **turn_context.GUARD_DEFAULTS,
            verify=types.SimpleNamespace(at_start=True, retries=2, command="auto", timeout_s=60.0),
            metric=types.SimpleNamespace(goal=None),
        ),
    )
    wf = _wf(root=repo, config=config, resume_state_path=snap)
    state = loop_state.LoopState(original_task="t", tool_calls=0)

    def save(content: str, turn: int, *, checkpoint: bool) -> None:
        state.system, state.tool_calls, state.root_task_id = "s", 0, None
        loop_resume.save_resume_snapshot(
            wf,
            state,
            [{"role": "user", "content": content}],
            next_turn=turn,
            write_checkpoint=checkpoint,
        )

    save("pre-call of turn 2", 2, checkpoint=True)
    save("after turn 2's tools", 3, checkpoint=False)
    save("pre-call of turn 3", 3, checkpoint=True)
    save("after turn 3's tools", 4, checkpoint=False)

    cp_dir = session_dir / "checkpoints"
    assert sorted(p.name for p in cp_dir.glob("*.json")) == ["0002.json", "0003.json"]
    # The checkpoint holds what turn 3's call consumed, not a later overwrite.
    assert (
        loop_snapshot.load_session_snapshot(cp_dir / "0003.json").messages[0]["content"]
        == "pre-call of turn 3"
    )
    # Every save advanced the pointer.
    assert (
        loop_snapshot.load_session_snapshot(snap).messages[0]["content"] == "after turn 3's tools"
    )


@pytest.mark.parametrize("journaled", [True, False])
def test_a_snapshot_holds_the_size_of_the_journal_it_was_saved_at(
    tmp_path: pathlib.Path, journaled: bool
) -> None:
    """A fork could not say which of its source's rows its conversation holds."""
    repo = tmp_path / "repo"
    _git_repo(repo)
    logs = tmp_path / "run" / "logs.jsonl"
    events = event_log.EventSink(logs) if journaled else None
    snap = logs.with_name("loop_state.json")
    wf = _wf(root=repo, config=config_model.Config(), resume_state_path=snap, events=events)
    state = loop_state.LoopState(original_task="t", tool_calls=0)
    logs.parent.mkdir()
    checkpoint = snap.parent / "checkpoints" / "0001.json"
    sizes: list[int | None] = []
    for precall in (True, False):
        wf.emit(journal_operator.SteerInjected(chars=2, text="é"))
        sizes.append(logs.stat().st_size if journaled else None)
        loop_resume.save_resume_snapshot(
            wf, state, [{"role": "user", "content": "t"}], next_turn=1, write_checkpoint=precall
        )
    saved = [loop_snapshot.load_session_snapshot(path).journal_size for path in (checkpoint, snap)]
    assert saved == sizes
    assert not journaled or sizes[0] != sizes[1]


def test_a_turn_folded_in_after_a_death_is_saved_with_the_journal_of_then(
    tmp_path: pathlib.Path,
) -> None:
    """The advanced state holds the turn's results, so a fork of it shows the turn's rows."""
    logs = tmp_path / "logs.jsonl"
    logs.write_text("{}\n" * 3, encoding="utf-8")
    snap = tmp_path / "loop_state.json"
    wf = _wf(resume_state_path=snap, events=event_log.EventSink(logs))
    conversation = loop_conversation.Conversation()
    conversation.notice("t")
    saved = loop_snapshot.SessionSnapshot(
        observed=None,
        messages=conversation.to_wire(snapshot=True),
        tool_calls=0,
        next_turn=2,
        root_task_id=None,
        original_task="t",
        verify_command=(),
        journal_size=3,
    )
    call = {"type": "tool_use", "id": "c1", "name": "read_file", "input": {"path": "a"}}
    result = loop_snapshot.InFlightResult(content="read")
    flight = loop_snapshot.TurnInFlight(turn=2, assistant=(call,), results=(result,))
    loop_snapshot.write_turn_marker(tmp_path / loop_snapshot.TURN_IN_FLIGHT_NAME, flight)

    folded, _interrupted = loop_resume.fold_interrupted_turn(wf, saved)

    assert (folded.next_turn, folded.journal_size) == (3, 9)
    assert loop_snapshot.load_session_snapshot(snap) == folded


def test_list_checkpoint_turns_empty_for_old_run(tmp_path: pathlib.Path) -> None:
    """A session dir with no checkpoints/ dir lists no turns (old-run detection)."""
    layout = sessions_layout.SessionLayout(state_dir=tmp_path, session_id="old")
    (tmp_path / "sessions" / "runs" / "old").mkdir(parents=True)
    assert storage.list_checkpoint_turns(layout) == []


def test_load_run_snapshot_rejects_malformed_shapes(tmp_path: pathlib.Path) -> None:
    """A wrong-shape checkpoint (null, list, missing key) fails with a ValueError fork catches."""
    cp = tmp_path / "0001.json"
    for bad in ("null", "[]", '"x"'):
        cp.write_text(bad, encoding="utf-8")
        with pytest.raises(ValueError, match="expected a JSON object"):
            loop_snapshot.load_session_snapshot(cp)
    cp.write_text(
        json.dumps({"version": loop_snapshot.SNAPSHOT_VERSION}), encoding="utf-8"
    )  # missing required keys
    with pytest.raises(ValueError, match="malformed run-state snapshot"):
        loop_snapshot.load_session_snapshot(cp)
    # A torn file is the likeliest corruption, and its refusal named neither the run nor the file.
    cp.write_text('{"messages": [{"role":', encoding="utf-8")
    with pytest.raises(ValueError, match=r"unreadable run-state snapshot at .*0001\.json"):
        loop_snapshot.load_session_snapshot(cp)


# --- fork command -----------------------------------------------------------


def _seed_graph(layout: sessions_layout.SessionLayout) -> tuple[str, str]:
    """A two-node DAG through the real curator: root (version 1), child (2), child passed (3).

    Returns (root_id, child_id).
    """
    from agent6.graph import curator as graph_curator
    from agent6.graph import models

    curator = graph_curator.GraphCurator(layout)
    root = curator.add_subtask(
        models.AddSubtaskIntent(
            parent_id=None, draft=models.TaskNodeDraft(title="root task", created_by="user")
        )
    )
    child = curator.add_subtask(
        models.AddSubtaskIntent(
            parent_id=root.id, draft=models.TaskNodeDraft(title="late subtask", created_by="worker")
        )
    )
    curator.update_status(models.UpdateStatusIntent(id=child.id, new_status="passed"))
    return root.id, child.id


def _seed_source_run(
    state_dir: pathlib.Path,
    session_id: str,
    *,
    head_sha: str,
    turns: tuple[int, ...],
    mode: str = "run",
    preset: str = "none",
    preset_source: kinds.PresetSource | None = None,
) -> sessions_layout.SessionLayout:
    """Lay down a source session dir with a manifest, graph DAG, and checkpoints."""
    layout = sessions_layout.SessionLayout(
        state_dir=state_dir, session_id=session_id, subdir=kinds.session_bucket(mode)
    )
    layout.ensure()
    layout.manifest_path.write_text(
        json.dumps(
            {
                "version": 0,
                "session_id": session_id,
                "mode": mode,
                "user_task": "do the thing",
                "base_sha": head_sha,
                "base_branch": "main",
                "run_branch": f"agent6/{session_id}",
                "harness": {
                    "review_when": "off",
                    "preset": preset,
                    "preset_source": preset_source or ("default" if preset == "none" else "flag"),
                },
            }
        ),
        encoding="utf-8",
    )
    # A real curator DAG: root at graph_version 1, child at 2, child passed at 3, as recorded.
    _seed_graph(layout)
    for turn in turns:
        payload: dict[str, Any] = {
            "version": loop_snapshot.SNAPSHOT_VERSION,
            "observed": None,
            "messages": [{"role": "user", "content": f"turn {turn}"}],
            "tool_calls": 0,
            "next_turn": turn,
            "root_task_id": "root",
            "original_task": "do the thing",
            "verify_command": [],
            "head_sha": head_sha,
            "graph_version": turn,
        }
        layout.checkpoint_path(turn).write_text(json.dumps(payload), encoding="utf-8")
    # loop_state.json mirrors the latest checkpoint.
    layout.session_dir.joinpath("loop_state.json").write_text(
        layout.checkpoint_path(turns[-1]).read_text(encoding="utf-8"), encoding="utf-8"
    )
    return layout


def test_transferred_session_resolves_in_the_new_checkout(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """A moved checkout lists and forks imported state without rewriting its history."""
    import shutil

    from agent6.config import validation
    from agent6.ui.cli import entry

    origin = tmp_path / "origin"
    head = _git_repo(origin)
    source = _seed_source_run(paths.state_dir(origin), "travel-AAAAAA", head_sha=head, turns=(1,))
    before = source.manifest_path.read_bytes()
    pack.pack(origin)
    destination = tmp_path / "destination"
    shutil.copytree(origin, destination)
    shutil.rmtree(origin)
    monkeypatch.chdir(destination)
    pack.unpack(destination)
    imported = paths.state_dir(destination) / "sessions/runs/travel-AAAAAA"
    assert (imported / "manifest.json").read_bytes() == before
    assert entry.cli_main(["--allow-root", "sessions", "list"]) == 0
    assert "travel-AAAAAA" in capsys.readouterr().out
    child, rc = app_fork.create_fork(
        (), "travel-AAAAAA", cwd=destination, new_session_id="child-BBBBBB"
    )
    assert rc == 0 and child == "child-BBBBBB"
    fork_manifest = json.loads(
        (paths.state_dir(destination) / "sessions/runs" / child / "manifest.json").read_text()
    )
    assert fork_manifest["worktree_git_dir"] == str(destination / ".git")
    seen: list[pathlib.Path] = []

    def stop_before_provider(repo: pathlib.Path, *_args: object, **_kwargs: object) -> None:
        seen.append(repo)
        raise validation.ConfigError("relocation probe stops before provider setup")

    monkeypatch.setattr(session_setup, "load_session_config", stop_before_provider)
    assert entry.cli_main(["--allow-root", "resume", "travel-AAAAAA"]) == 2
    assert seen == [destination]
    assert "relocation probe stops" in capsys.readouterr().err


def test_fork_preserves_source_run_mode(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # A plan fork resumes in plan mode; mode="run" would pair the planning prompt with edits.
    repo = tmp_path / "repo"
    head = _git_repo(repo)
    monkeypatch.chdir(repo)
    state = paths.state_dir(repo)
    _seed_source_run(state, "plan-src-AAAA11", head_sha=head, turns=(1, 2), mode="plan")

    rc = fork._cmd_fork((), "plan-src", new_session_id="plan-fork-BBBB22", no_run=True)
    assert rc == 0

    # The fork inherits mode="plan", so its dir belongs in plans/, not runs/.
    dst = sessions_layout.SessionLayout(
        state_dir=state, session_id="plan-fork-BBBB22", subdir="plans"
    )
    assert json.loads(dst.manifest_path.read_text(encoding="utf-8"))["mode"] == "plan"
    assert not (state / "sessions" / "runs" / "plan-fork-BBBB22").exists()


def test_fork_copies_the_images_its_checkpoint_names(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A fork's resume found the operator's image missing: only the source held its file."""
    repo = tmp_path / "repo"
    head = _git_repo(repo)
    monkeypatch.chdir(repo)
    state = paths.state_dir(repo)
    source = _seed_source_run(state, "plan-src-AAAA11", head_sha=head, turns=(1,), mode="plan")
    png = test_operator_images.png
    named = attachments.store(source.session_dir, kinds.MediaAttachment(png(1), "image/png", ""))
    attachments.store(source.session_dir, kinds.MediaAttachment(png(2), "image/png", ""))
    reference = {**named.model_dump(), "source_label": "", "payload_omitted": True}
    for path in (source.checkpoint_path(1), source.session_dir / "loop_state.json"):
        payload = json.loads(path.read_text(encoding="utf-8"))
        payload["messages"] = [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "TASK:\nlook", "origin": "operator"},
                    {"type": "image", "source": reference},
                ],
            }
        ]
        path.write_text(json.dumps(payload), encoding="utf-8")

    assert fork._cmd_fork((), "plan-src", new_session_id="plan-fork-BBBB22", no_run=True) == 0

    forked = state / "sessions" / "plans" / "plan-fork-BBBB22"
    assert [p.name for p in (forked / "attachments").iterdir()] == [named.sha256]
    assert attachments.load(forked, named).data == png(1)


def test_fork_keeps_the_verify_output_of_a_refused_prose_finish(
    tmp_path: pathlib.Path, build_dispatcher: Callable[..., dispatch.ToolDispatcher]
) -> None:
    """The verify notice names a saved file that must also be readable in the fork."""
    repo = tmp_path / "repo"
    head = _git_repo(repo)
    state_dir = paths.state_dir(repo)
    source = _seed_source_run(state_dir, "source-AAAA11", head_sha=head, turns=(1,))
    command = ["sh", "-c", "printf '%03000d' 0; exit 1"]
    config = config_model.Config.model_validate(
        {
            "models": {"default": {"verify": "finish"}},
            "sandbox": {"isolation": "none", "run_commands": "allow"},
            "harness": {"verify": {"command": command, "at_start": False}},
        }
    )
    wf = _wf(
        root=repo,
        config=config,
        dispatcher=build_dispatcher(root=repo, config=config, session_dir=source.session_dir),
        events=event_log.EventSink(source.logs_path),
        curator=curator.GraphCurator(source),
        resume_state_path=source.session_dir / "loop_state.json",
    )
    state = loop_state.LoopState(original_task="do the thing", tool_calls=0, root_task_id="0001")
    conversation = loop_conversation.Conversation()
    conversation.notice(state.original_task)
    reply = test_opening_task._prose()
    assistant = conversation.assistant(reply.raw["content"])
    ctx = loop_advice.turn_context(wf, state, turn=4, execution_start=1)
    assert quiet_turns.handle_no_tool_use(wf, reply, assistant, conversation, state, ctx) is None
    assert state.gates.verify_retries_used == 1
    loop_resume.save_resume_snapshot(
        wf, state, conversation.to_wire(snapshot=True), next_turn=5, write_checkpoint=True
    )

    (saved,) = (source.session_dir / "outputs").glob("*.txt")
    checkpoint = loop_snapshot.load_session_snapshot(source.checkpoint_path(5))
    assert saved.name in str(checkpoint.messages)
    child, rc = app_fork.create_fork((), source.session_id, cwd=repo, new_session_id="child-BBBB22")
    assert rc == 0
    copied = state_dir / "sessions" / "runs" / child / "outputs" / saved.name
    assert copied.read_text() == "0" * 3000


def test_fork_copies_only_the_outputs_its_checkpoint_names(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo = tmp_path / "repo"
    head = _git_repo(repo)
    monkeypatch.chdir(repo)
    state = paths.state_dir(repo)
    source = _seed_source_run(state, "plan-src-AAAA11", head_sha=head, turns=(1,), mode="plan")
    store = result_fit.OutputStore(source.session_dir)
    text = "first\r\nlast\n"
    named = store.save("t1", "stdout", text)
    missing = store.save("t1", "stderr", "missing")
    assert isinstance(named, outputs.OutputRef) and isinstance(missing, outputs.OutputRef)
    (source.session_dir / "outputs" / f"{missing.sha256}.txt").unlink()
    outputs.store(source.session_dir, "not in the checkpoint")
    conversation = loop_conversation.Conversation()
    conversation.notice("task")
    turn = conversation.assistant(
        [{"type": "tool_use", "name": "run_command", "id": "t1", "input": {"argv": ["test"]}}]
    )
    conversation.results([loop_conversation.ToolResultItem("t1", "marker", turn.tool_uses[0])])
    messages = conversation.to_wire(snapshot=True)
    messages[-1]["content"][0]["outputs"] = [named.model_dump(), missing.model_dump()]
    for path in (source.checkpoint_path(1), source.session_dir / "loop_state.json"):
        payload = json.loads(path.read_text())
        payload["messages"] = messages
        path.write_text(json.dumps(payload))

    assert fork._cmd_fork((), "plan-src", new_session_id="plan-fork-BBBB22", no_run=True) == 0
    forked = state / "sessions" / "plans" / "plan-fork-BBBB22"
    shutil.rmtree(source.session_dir)
    assert [p.name for p in (forked / "outputs").iterdir()] == [f"{named.sha256}.txt"]
    with contextlib.closing(
        dispatch.ToolDispatcher(
            root=repo, config=config_model.Config(), isolation="none", session_dir=forked
        )
    ) as reader:
        page = reader.dispatch("read_file", {"path": named.path})
    assert page.to_wire()["content"] == text


def test_a_plan_fork_creates_no_git_refs(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A plan's fork creates neither the run branch nor the chain ref that only run mode owns."""
    repo = tmp_path / "repo"
    head = _git_repo(repo)
    monkeypatch.chdir(repo)
    state = paths.state_dir(repo)
    _seed_source_run(state, "plan-src-AAAA11", head_sha=head, turns=(1,), mode="plan")

    assert fork._cmd_fork((), "plan-src", new_session_id="plan-fork-BBBB22", no_run=True) == 0

    dst = sessions_layout.SessionLayout(
        state_dir=state, session_id="plan-fork-BBBB22", subdir=kinds.session_bucket("plan")
    )
    manifest = json.loads(dst.manifest_path.read_text(encoding="utf-8"))
    assert manifest["run_branch"] is None
    refs = subprocess.run(
        [
            "git",
            "for-each-ref",
            "--format=%(refname)",
            "refs/heads/agent6/plan-fork-BBBB22",
            ref_read.chain_ref_for("plan-fork-BBBB22"),
        ],
        cwd=repo,
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    assert refs == ""


def test_fork_refuses_an_explicit_id_held_by_any_bucket(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """A fork --session-id any bucket already holds is refused up front, naming the holder."""
    repo = tmp_path / "repo"
    head = _git_repo(repo)
    monkeypatch.chdir(repo)
    state = paths.state_dir(repo)
    _seed_source_run(state, "src-AAAA11", head_sha=head, turns=(1,))
    (state / "sessions" / "asks" / "taken-CCCC33").mkdir(parents=True)

    rc = fork._cmd_fork((), "src", new_session_id="taken-CCCC33", no_run=True)

    assert rc == 2
    err = capsys.readouterr().err
    assert "asks/" in err and "unique across every bucket" in err
    assert not (state / "sessions" / "runs" / "taken-CCCC33").exists()


def test_fork_preserves_source_run_profile(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # A fork carries the source's effective preset so `resume` re-applies the same strategy.
    repo = tmp_path / "repo"
    head = _git_repo(repo)
    monkeypatch.chdir(repo)
    state = paths.state_dir(repo)
    _seed_source_run(state, "src-AAAA11", head_sha=head, turns=(1, 2), preset="deep_review")

    rc = fork._cmd_fork((), "src", new_session_id="child-BBBB22", no_run=True)
    assert rc == 0

    dst = sessions_layout.SessionLayout(state_dir=state, session_id="child-BBBB22")
    manifest = json.loads(dst.manifest_path.read_text(encoding="utf-8"))
    assert manifest["harness"]["preset"] == "deep_review"


def test_fork_stamps_the_child_manifest_from_the_profiled_config(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The fork's child manifest stamps the models of the source's preset, which resume replays."""
    gdir = paths.global_config_dir()
    gdir.mkdir(parents=True, exist_ok=True)
    (gdir / "config.toml").write_text(
        "[providers.anthropic]\n"
        'backend = "anthropic"\n'
        "[models.default]\n"
        'model = "anthropic/claude-base"\n'
        "[presets.fast.models.worker]\n"
        'model = "anthropic/claude-fast"\n',
        encoding="utf-8",
    )
    repo = tmp_path / "repo"
    head = _git_repo(repo)
    monkeypatch.chdir(repo)
    state = paths.state_dir(repo)
    _seed_source_run(state, "src-PROF11", head_sha=head, turns=(1,), preset="fast")

    rc = fork._cmd_fork((), "src-PROF11", new_session_id="child-PROF22", no_run=True)
    assert rc == 0
    dst = sessions_layout.SessionLayout(state_dir=state, session_id="child-PROF22")
    manifest = json.loads(dst.manifest_path.read_text(encoding="utf-8"))
    assert manifest["harness"]["preset"] == "fast"
    assert manifest["models"]["driver"]["model"] == "claude-fast"  # not claude-base


def test_a_fork_runs_its_git_under_the_preset_it_replays(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A fork ran git with the repository's hooks on, which the preset it replays turns off."""
    repo = tmp_path / "repo"
    head = _git_repo(repo)
    config = paths.repo_config_path(repo)
    config.parent.mkdir(parents=True, exist_ok=True)
    config.write_text(
        "[git]\nrun_repo_hooks = true\nrun_repo_drivers = true\n"
        "[presets.strict.git]\nrun_repo_hooks = false\nrun_repo_drivers = false\n",
        encoding="utf-8",
    )
    monkeypatch.chdir(repo)
    _seed_source_run(
        paths.state_dir(repo), "src-GIT111", head_sha=head, turns=(1,), preset="strict"
    )
    seen: list[tuple[str, ...]] = []
    invocation = git_command.invocation

    def recorded(*args: Any, **kwargs: Any) -> tuple[tuple[str, ...], dict[str, str]]:
        argv, env = invocation(*args, **kwargs)
        seen.append(argv)
        return argv, env

    monkeypatch.setattr(git_command, "invocation", recorded)
    assert entry.main(["fork", "src-GIT111", "--no-run", "--session-id", "child-GIT222"]) == 0
    assert seen
    assert all("core.hooksPath=/dev/null" in argv for argv in seen)


def test_fork_of_a_config_selected_preset_keeps_its_name_and_its_rank(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A fork of a config-selected preset took the one that the config named by then."""
    paths.global_config_dir().mkdir(parents=True, exist_ok=True)
    (paths.global_config_dir() / "config.toml").write_text(
        '[agent6]\npreset = "no_review"\n', encoding="utf-8"
    )
    repo = tmp_path / "repo"
    head = _git_repo(repo)
    monkeypatch.chdir(repo)
    state = paths.state_dir(repo)
    # The global config named `deep_review` at the source's start and names `no_review` now.
    _seed_source_run(
        state,
        "src-CFG11",
        head_sha=head,
        turns=(1,),
        preset="deep_review",
        preset_source="global",
    )

    assert fork._cmd_fork((), "src-CFG11", new_session_id="child-CFG22", no_run=True) == 0
    manifest = json.loads(
        sessions_layout.SessionLayout(
            state_dir=state, session_id="child-CFG22"
        ).manifest_path.read_text(encoding="utf-8")
    )
    assert manifest["harness"]["preset"] == "deep_review"
    assert manifest["harness"]["preset_source"] == "global"
    assert manifest["harness"]["review_when"] == "finish"


def test_fork_snapshots_the_dag_under_the_source_curator_lock(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The DAG copy runs under the source curator's per-mutation flock.

    A live source atomic-renames and prunes node files, so an unlocked copy could hit a vanishing
    file or produce a torn DAG.
    """
    repo = tmp_path / "repo"
    head = _git_repo(repo)
    monkeypatch.chdir(repo)
    state = paths.state_dir(repo)
    src = _seed_source_run(state, "src-LOCK11", head_sha=head, turns=(1,))

    locked: list[pathlib.Path] = []
    real_flock = storage.flock

    @contextlib.contextmanager
    def recording_flock(path: pathlib.Path) -> Generator[None]:
        locked.append(path)
        with real_flock(path):
            yield

    monkeypatch.setattr(storage, "flock", recording_flock)
    rc = fork._cmd_fork((), "src-LOCK11", new_session_id="child-LOCK22", no_run=True)
    assert rc == 0
    assert locked == [src.lock_path]  # the copy held the source curator lock


def test_fork_fails_loud_on_a_bad_source_manifest(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # A missing, corrupt or non-object manifest refuses the fork, never falls open to mode="run".
    repo = tmp_path / "repo"
    head = _git_repo(repo)
    monkeypatch.chdir(repo)
    state = paths.state_dir(repo)
    src = _seed_source_run(state, "src-AAAA11", head_sha=head, turns=(1,), mode="plan")

    for bad in (None, "{not json", "[]"):  # missing / corrupt JSON / non-object
        if bad is None:
            src.manifest_path.unlink()
        else:
            src.manifest_path.write_text(bad, encoding="utf-8")
        rc = fork._cmd_fork((), "src", new_session_id="child-BBBB22", no_run=True)
        assert rc == 2, f"manifest shape {bad!r} must refuse the fork"
        assert not sessions_layout.SessionLayout(
            state_dir=state, session_id="child-BBBB22"
        ).session_dir.exists()
        branches = subprocess.run(
            ["git", "branch", "--list", "agent6/child-BBBB22"],
            cwd=repo,
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
        assert branches == "", f"manifest shape {bad!r} must not cut a fork branch"


def test_fork_cleans_up_run_dir_when_branch_cut_fails(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # A fork branch at another sha refuses (a branch never moves) and the session dir is cleaned up.
    repo = tmp_path / "repo"
    head = _git_repo(repo)
    monkeypatch.chdir(repo)
    state = paths.state_dir(repo)
    _seed_source_run(state, "src-AAAA11", head_sha=head, turns=(1,))
    # A second commit, and pre-create the fork branch pointing at it (≠ head).
    (repo / "b.txt").write_text("y\n")
    subprocess.run(["git", "add", "-A"], cwd=repo, check=True)
    subprocess.run(["git", "commit", "-qm", "c2"], cwd=repo, check=True)
    other = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=repo, capture_output=True, text=True, check=True
    ).stdout.strip()
    subprocess.run(["git", "branch", "agent6/child-BBBB22", other], cwd=repo, check=True)

    rc = fork._cmd_fork((), "src", new_session_id="child-BBBB22", no_run=True)
    assert rc == 1
    assert not sessions_layout.SessionLayout(
        state_dir=state, session_id="child-BBBB22"
    ).session_dir.exists()


def test_fork_clones_state_writes_lineage_and_branch(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`agent6 fork --no-run` clones the checkpoint and DAG into a new run with its lineage.

    The lineage manifest fields, agent6/<new> at the checkpoint sha, and lineage.jsonl.
    """
    repo = tmp_path / "repo"
    head = _git_repo(repo)
    monkeypatch.chdir(repo)
    state = paths.state_dir(repo)
    src = _seed_source_run(state, "sunny-otter-AAAA11", head_sha=head, turns=(1, 2, 3))
    src.logs_path.write_text(
        json.dumps({"type": "verify.baseline", "ok": True, "turn": 0}) + "\n",
        encoding="utf-8",
    )

    rc = fork._cmd_fork((), "sunny-otter", new_session_id="brave-yak-BBBB22", no_run=True)
    assert rc == 0

    dst = sessions_layout.SessionLayout(state_dir=state, session_id="brave-yak-BBBB22")
    assert dst.session_dir.is_dir()
    # A parent's baseline describes another base; the fork starts with no log verdict.
    assert not dst.logs_path.exists()
    # loop_state.json + seed checkpoint 0000.json carry the latest (turn 3) state.
    seed = loop_snapshot.load_session_snapshot(dst.checkpoint_path(0))
    assert seed.messages[0]["content"] == "turn 3"
    assert (dst.session_dir / "loop_state.json").is_file()
    # DAG rebuilt at graph_version 3: both nodes, the child passed, the journal prefix behind it.

    forked_nodes = storage.load_graph(dst)
    assert {n.title for n in forked_nodes.values()} == {"root task", "late subtask"}
    assert [n.status for n in forked_nodes.values() if n.title == "late subtask"] == ["passed"]
    assert len(dst.journal_path.read_text(encoding="utf-8").splitlines()) == 3

    # Lineage manifest fields.
    manifest = json.loads(dst.manifest_path.read_text(encoding="utf-8"))
    assert manifest["forked_from_session_id"] == "sunny-otter-AAAA11"
    assert manifest["forked_from_turn"] == 3
    assert manifest["forked_from_sha"] == head
    assert manifest["base_sha"] == head
    assert manifest["base_branch"] == "main"
    assert manifest["run_branch"] == "agent6/brave-yak-BBBB22"

    # Branch cut at the checkpoint sha, WITHOUT moving HEAD off main.
    branch_sha = subprocess.run(
        ["git", "rev-parse", "agent6/brave-yak-BBBB22"],
        cwd=repo,
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()
    assert branch_sha == head
    current = subprocess.run(
        ["git", "rev-parse", "--abbrev-ref", "HEAD"],
        cwd=repo,
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()
    assert current == "main", "fork must not move the operator's checkout"

    # lineage.jsonl appended under the state dir root.
    lineage = (state / "lineage.jsonl").read_text(encoding="utf-8").strip().splitlines()
    assert len(lineage) == 1
    ev = json.loads(lineage[0])
    assert ev["child"] == "brave-yak-BBBB22"
    assert ev["parent"] == "sunny-otter-AAAA11"
    assert ev["turn"] == 3
    assert ev["sha"] == head
    assert datetime.datetime.fromisoformat(ev["ts"]).tzinfo == datetime.UTC, ev["ts"]

    # Source run is untouched: no new checkpoints, manifest unchanged.
    assert sorted(storage.list_checkpoint_turns(src)) == [1, 2, 3]


def test_latest_fork_uses_loop_state_when_checkpoint_is_missing(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A default fork mirrors resume's latest pointer even without a matching checkpoint."""
    repo = tmp_path / "repo"
    head = _git_repo(repo)
    monkeypatch.chdir(repo)
    state = paths.state_dir(repo)
    src = _seed_source_run(state, "src-AAAA11", head_sha=head, turns=(1, 2))
    latest_payload: dict[str, Any] = {
        "version": loop_snapshot.SNAPSHOT_VERSION,
        "observed": None,
        "messages": [{"role": "user", "content": "turn 3 from loop_state"}],
        "tool_calls": 0,
        "next_turn": 3,
        "root_task_id": "root",
        "original_task": "do the thing",
        "verify_command": [],
        "head_sha": head,
        "graph_version": 3,
    }
    src.session_dir.joinpath("loop_state.json").write_text(
        json.dumps(latest_payload), encoding="utf-8"
    )

    rc = fork._cmd_fork((), "src", new_session_id="child-BBBB22", no_run=True)

    assert rc == 0
    dst = sessions_layout.SessionLayout(state_dir=state, session_id="child-BBBB22")
    assert loop_snapshot.load_session_snapshot(dst.checkpoint_path(0)).messages[0]["content"] == (
        "turn 3 from loop_state"
    )


def test_latest_fork_does_not_run_ahead_of_loop_state(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A crash between the checkpoint write and the loop_state write leaves a newer checkpoint.

    The default fork still mirrors resume.
    """
    repo = tmp_path / "repo"
    head = _git_repo(repo)
    monkeypatch.chdir(repo)
    state = paths.state_dir(repo)
    src = _seed_source_run(state, "src-AAAA11", head_sha=head, turns=(1, 2, 3))
    src.session_dir.joinpath("loop_state.json").write_text(
        src.checkpoint_path(2).read_text(encoding="utf-8"), encoding="utf-8"
    )

    rc = fork._cmd_fork((), "src", new_session_id="child-BBBB22", no_run=True)

    assert rc == 0
    dst = sessions_layout.SessionLayout(state_dir=state, session_id="child-BBBB22")
    assert (
        loop_snapshot.load_session_snapshot(dst.checkpoint_path(0)).messages[0]["content"]
        == "turn 2"
    )


def test_fork_before_a_search_cannot_see_the_later_load(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The fork inherits the order at the chosen checkpoint, not later MCP loads."""
    repo = tmp_path / "repo"
    head = _git_repo(repo)
    monkeypatch.chdir(repo)
    state = paths.state_dir(repo)
    src = _seed_source_run(state, "docs-AAAA11", head_sha=head, turns=(1, 2))
    for turn in (1, 2):
        cp = src.checkpoint_path(turn)
        data = json.loads(cp.read_text())
        data["mcp_loaded_tools"] = [
            {"origin": "config", "server_name": "docs", "tool_name": f"read.{i}"}
            for i in range(turn)
        ]
        cp.write_text(json.dumps(data))
        loop_snapshot.write_checkpoint(cp, loop_snapshot.load_session_snapshot(cp))
    assert fork._cmd_fork((), "docs", at_turn=1, new_session_id="kid-CCCC33", no_run=True) == 0
    dst = sessions_layout.SessionLayout(state_dir=state, session_id="kid-CCCC33")
    loaded = loop_snapshot.load_session_snapshot(dst.checkpoint_path(0)).mcp_loaded_tools
    assert [key.tool_name for key in loaded] == ["read.0"]


@pytest.mark.parametrize("referenced", [False, True])
def test_fork_at_turn_selects_that_checkpoint(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, referenced: bool
) -> None:
    """`--at-turn N` forks from checkpoint N, not the latest."""
    repo = tmp_path / "repo"
    head = _git_repo(repo)
    monkeypatch.chdir(repo)
    state = paths.state_dir(repo)
    src = _seed_source_run(state, "sunny-otter-AAAA11", head_sha=head, turns=(1, 2, 3))
    if referenced:
        cp = src.checkpoint_path(2)
        loop_snapshot.write_checkpoint(cp, loop_snapshot.load_session_snapshot(cp))

    rc = fork._cmd_fork((), "sunny-otter", at_turn=2, new_session_id="kid-CCCC33", no_run=True)
    assert rc == 0
    dst = sessions_layout.SessionLayout(state_dir=state, session_id="kid-CCCC33")
    assert (
        loop_snapshot.load_session_snapshot(dst.checkpoint_path(0)).messages[0]["content"]
        == "turn 2"
    )
    assert json.loads(dst.manifest_path.read_text(encoding="utf-8"))["forked_from_turn"] == 2


def _journaled(
    source: sessions_layout.SessionLayout,
    rows: list[dict[str, Any]],
    *,
    saved_after: dict[str, int],
) -> list[int]:
    """Write a source's journal, and in its snapshots how many of the rows stood at each save.

    Returns the offset that each row ends at, after a 0.
    """
    lines = [json.dumps(row) + "\n" for row in rows]
    source.logs_path.write_text("".join(lines), encoding="utf-8")
    ends = [0, *itertools.accumulate(len(line) for line in lines)]
    for name, count in saved_after.items():
        path = source.session_dir / name
        saved = json.loads(path.read_text(encoding="utf-8"))
        path.write_text(json.dumps(saved | {"journal_size": ends[count]}), encoding="utf-8")
    return ends


def _held(state: pathlib.Path, session_id: str) -> int | None:
    """How much of its source's journal the fork's manifest says that its conversation holds."""
    fork_dir = sessions_layout.bucket_dir(state, "runs") / session_id
    return sessions_manifest.read_manifest(fork_dir).forked_from_journal_size


_CALL = {"type": "model.call", "actor": "worker"}
_STOP = {"type": "session.stop", "reason": "finish_session"}


def test_a_fork_at_a_turn_holds_the_journal_of_that_checkpoint(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The end that followed is not the checkpoint's, though no model call came between."""
    repo = tmp_path / "repo"
    head = _git_repo(repo)
    monkeypatch.chdir(repo)
    state = paths.state_dir(repo)
    src = _seed_source_run(state, "src-AAAA11", head_sha=head, turns=(1, 2))
    rows = [{"type": "session.start", "user_task": "t"}, _CALL, {"type": "model.result"}, _STOP]
    saved_after = {"checkpoints/0001.json": 1, "checkpoints/0002.json": 3}
    ends = _journaled(src, rows, saved_after=saved_after)

    for turn, name in ((1, "kid-CCCC33"), (2, "kid-DDDD44")):
        assert fork._cmd_fork((), "src", at_turn=turn, new_session_id=name, no_run=True) == 0

    assert (_held(state, "kid-CCCC33"), _held(state, "kid-DDDD44")) == (ends[1], ends[3])


@pytest.mark.parametrize(
    ("since", "shown"),
    [
        pytest.param(
            [
                {"type": "model.call", "actor": "reviewer:1"},
                _STOP,
                {"type": "session.undone", "new_session_id": "other"},
                {"type": "session.stop", "reason": "undone"},
            ],
            2,
            id="a finish",
        ),
        pytest.param([_CALL, {"type": "model.result"}, _STOP], 0, id="a call no snapshot holds"),
        pytest.param([{"type": "steer.injected", "text": "and"}], 0, id="no end"),
    ],
)
def test_a_fork_of_the_newest_state_holds_the_end_that_no_model_call_precedes(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    since: list[dict[str, Any]],
    shown: int,
) -> None:
    """A turn that ends the session is saved before its end line, which the fork shows too."""
    repo = tmp_path / "repo"
    head = _git_repo(repo)
    monkeypatch.chdir(repo)
    state = paths.state_dir(repo)
    src = _seed_source_run(state, "src-AAAA11", head_sha=head, turns=(1,))
    before = [{"type": "session.start", "user_task": "t"}, _CALL, {"type": "tool.result"}]
    ends = _journaled(src, [*before, *since], saved_after={"loop_state.json": len(before)})

    assert fork._cmd_fork((), "src", new_session_id="kid-CCCC33", no_run=True) == 0

    assert _held(state, "kid-CCCC33") == ends[len(before) + shown]


def test_a_fork_of_a_snapshot_without_a_journal_size_records_none(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo = tmp_path / "repo"
    head = _git_repo(repo)
    monkeypatch.chdir(repo)
    state = paths.state_dir(repo)
    src = _seed_source_run(state, "src-AAAA11", head_sha=head, turns=(1,))
    _journaled(src, [{"type": "session.start", "user_task": "t"}, _STOP], saved_after={})

    assert fork._cmd_fork((), "src", new_session_id="kid-CCCC33", no_run=True) == 0
    assert fork._cmd_fork((), "src", at_turn=1, new_session_id="kid-DDDD44", no_run=True) == 0

    assert (_held(state, "kid-CCCC33"), _held(state, "kid-DDDD44")) == (None, None)


def test_nothing_of_a_forks_own_journal_precedes_its_seed(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The seed kept the source's size, which says nothing about the fork's own journal."""
    repo = tmp_path / "repo"
    head = _git_repo(repo)
    monkeypatch.chdir(repo)
    state = paths.state_dir(repo)
    src = _seed_source_run(state, "src-AAAA11", head_sha=head, turns=(1,))
    rows = [{"type": "session.start", "user_task": "t"}, _STOP]
    _journaled(src, rows, saved_after={"loop_state.json": 1})

    assert fork._cmd_fork((), "src", new_session_id="kid-CCCC33", no_run=True) == 0

    kid = sessions_layout.SessionLayout(state_dir=state, session_id="kid-CCCC33")
    seeds = (kid.session_dir / "loop_state.json", kid.checkpoint_path(0))
    assert [loop_snapshot.load_session_snapshot(path).journal_size for path in seeds] == [0, 0]
    # A fork of the seed, though the first fork has run on since.
    _journaled(kid, [{"type": "session.resume", "steer": "more"}, _CALL], saved_after={})
    assert fork._cmd_fork((), "kid", at_turn=0, new_session_id="pup-DDDD44", no_run=True) == 0
    assert _held(state, "pup-DDDD44") == 0


def test_fork_seeds_the_checkpoint_metric_not_a_later_retirement(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo = tmp_path / "repo"
    head = _git_repo(repo)
    monkeypatch.chdir(repo)
    state = paths.state_dir(repo)
    src = _seed_source_run(state, "old-AAAA11", head_sha=head, turns=(1, 2, 3))
    src.logs_path.write_text(
        '{"type":"metric.set","revision":1,"spec":"maximize -- score"}\n'
        '{"type":"metric.set","revision":2,"spec":null}\n',
        encoding="utf-8",
    )
    cp = src.checkpoint_path(2)
    saved = json.loads(cp.read_text())
    cp.write_text(json.dumps(dict(saved, metric_revision=1)))
    assert (
        fork._cmd_fork((), src.session_id, at_turn=2, new_session_id="kid-CCCC33", no_run=True) == 0
    )
    dst = sessions_layout.SessionLayout(state_dir=state, session_id="kid-CCCC33")
    rows = [json.loads(line) for line in dst.logs_path.read_text().splitlines()]
    assert [r["spec"] for r in rows if r["type"] == "metric.set"] == ["maximize -- score"]


def test_fork_names_the_field_of_a_damaged_metric(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """The refusal held the validation library's report of the journal's row."""
    repo = tmp_path / "repo"
    head = _git_repo(repo)
    monkeypatch.chdir(repo)
    src = _seed_source_run(paths.state_dir(repo), "old-AAAA11", head_sha=head, turns=(1,))
    src.logs_path.write_text('{"type":"metric.set","revision":1,"spec":5}\n', encoding="utf-8")
    cp = src.checkpoint_path(1)
    cp.write_text(json.dumps(dict(json.loads(cp.read_text()), metric_revision=1)))
    capsys.readouterr()
    assert fork._cmd_fork((), src.session_id, at_turn=1, new_session_id="", no_run=True) == 1
    assert capsys.readouterr().err == (
        f"ERROR: failed to load checkpoint for {src.session_id}: malformed metric.set in"
        f" {src.logs_path}: spec: Input should be a valid string\n"
    )


def test_fork_unknown_turn_errors(tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """`--at-turn` with no matching checkpoint is a clean error, no fork dir."""
    repo = tmp_path / "repo"
    head = _git_repo(repo)
    monkeypatch.chdir(repo)
    state = paths.state_dir(repo)
    _seed_source_run(state, "sunny-otter-AAAA11", head_sha=head, turns=(1, 2, 3))

    rc = fork._cmd_fork((), "sunny-otter", at_turn=99, new_session_id="kid-DDDD44", no_run=True)
    assert rc == 2
    assert not (state / "sessions" / "runs" / "kid-DDDD44").exists()


def test_fork_at_turn_refuses_without_checkpoint_store(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`--at-turn` selects only from `checkpoints/`; an empty store refuses (rc 2, no fork dir).

    The default fork still follows loop_state.json.
    """
    repo = tmp_path / "repo"
    head = _git_repo(repo)
    monkeypatch.chdir(repo)
    state = paths.state_dir(repo)
    layout = sessions_layout.SessionLayout(state_dir=state, session_id="bare-run-EEEE55")
    layout.ensure()
    layout.manifest_path.write_text(
        json.dumps(
            {
                "session_id": "bare-run-EEEE55",
                "mode": "run",
                "base_sha": "x",
                "base_branch": "m",
            }
        ),
        encoding="utf-8",
    )
    layout.session_dir.joinpath("loop_state.json").write_text(
        json.dumps(
            {
                "version": loop_snapshot.SNAPSHOT_VERSION,
                "observed": None,
                "messages": [{"role": "user", "content": "rolling"}],
                "tool_calls": 0,
                "next_turn": 4,
                "root_task_id": None,
                "original_task": "task",
                "verify_command": [],
                "head_sha": head,
            }
        ),
        encoding="utf-8",
    )

    rc = fork._cmd_fork((), "bare-run", at_turn=4, new_session_id="kid-EEEE55", no_run=True)
    assert rc == 2
    assert not (state / "sessions" / "runs" / "kid-EEEE55").exists()

    rc = fork._cmd_fork((), "bare-run", new_session_id="fresh-FFFF66", no_run=True)
    assert rc == 0
    dst = sessions_layout.SessionLayout(state_dir=state, session_id="fresh-FFFF66")
    seed = loop_snapshot.load_session_snapshot(dst.checkpoint_path(0))
    assert seed.messages[0]["content"] == "rolling"
    assert seed.next_turn == 4


# --- resume gets onto the run branch ---------------------------------------


def _current_branch(repo: pathlib.Path) -> str:
    return subprocess.run(
        ["git", "rev-parse", "--abbrev-ref", "HEAD"],
        cwd=repo,
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()


def test_fork_without_id_forks_most_recent_run(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo = tmp_path / "repo"
    head = _git_repo(repo)
    monkeypatch.chdir(repo)
    state = paths.state_dir(repo)
    _seed_source_run(state, "only-run-AAAA11", head_sha=head, turns=(1,))
    rc = fork._cmd_fork((), "", new_session_id="child-BBBB22", no_run=True)
    assert rc == 0
    dst = sessions_layout.SessionLayout(state_dir=state, session_id="child-BBBB22")
    manifest = json.loads(dst.manifest_path.read_text(encoding="utf-8"))
    assert manifest["forked_from_session_id"] == "only-run-AAAA11"  # the only/most-recent run


def test_fork_continue_resumes_without_force(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # The clone cut the branch at head_sha, so the head guard passes; force stays off.
    repo = tmp_path / "repo"
    head = _git_repo(repo)
    monkeypatch.chdir(repo)
    state = paths.state_dir(repo)
    _seed_source_run(state, "src-AAAA11", head_sha=head, turns=(1,))
    captured: dict[str, Any] = {}

    def _fake_resume(config_paths: object, session_id: str, *, force: bool, **_kw: object) -> int:
        captured["force"] = force
        captured["session_id"] = session_id
        return 0

    monkeypatch.setattr("agent6.app.resume.resume_task", _fake_resume)
    rc = fork._cmd_fork(  # default: continue; approvable headless, so the continuation is reached
        (),
        "src",
        new_session_id="child-BBBB22",
        sandbox_overrides=session_setup.SandboxOverrides(auto_approve=True),
    )
    assert rc == 0
    assert captured["force"] is False
    assert captured["session_id"] == "child-BBBB22"


@pytest.mark.parametrize(
    ("sandbox", "said"),
    [
        ('run_commands = "ask"', "REFUSING: sandbox.run_commands = 'ask' needs someone to answer"),
        (
            'isolation = "partial"',
            "REFUSING: sandbox.run_commands = 'auto' asks under isolation partial, network host."
            " That needs someone to answer",
        ),
    ],
    ids=["ask", "auto"],
)
def test_fork_refuses_an_unanswerable_continuation_before_creating_it(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    sandbox: str,
    said: str,
) -> None:
    """A continuing fork that cannot ask for approvals is refused before the fork exists.

    Refused after materializing, a never-started fork stays listed with its branch cut, and the
    retry makes a second one. `--no-run` continues nothing, so it still creates the fork.
    """
    repo = tmp_path / "repo"
    head = _git_repo(repo)
    monkeypatch.chdir(repo)
    monkeypatch.delenv("AGENT6_DETACHED_AWAY", raising=False)
    monkeypatch.setattr("sys.stdin", types.SimpleNamespace(isatty=lambda: False))
    state = paths.state_dir(repo)
    _seed_source_run(state, "src-AAAA11", head_sha=head, turns=(1,))
    child = sessions_layout.SessionLayout(state_dir=state, session_id="child-BBBB22", subdir="runs")

    asking = tmp_path / "asking.toml"
    asking.write_text(f"[sandbox]\n{sandbox}\n", encoding="utf-8")
    rc = fork._cmd_fork((asking,), "src", new_session_id="child-BBBB22")
    assert rc == 2
    assert said in capsys.readouterr().err
    assert not child.session_dir.exists()
    assert not (state / "lineage.jsonl").exists()
    refs = subprocess.run(
        ["git", "for-each-ref", "refs/heads/agent6/", "refs/agent6/"],
        cwd=repo,
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    assert "child-BBBB22" not in refs

    assert fork._cmd_fork((), "src", new_session_id="child-BBBB22", no_run=True) == 0
    assert child.session_dir.is_dir()


def test_fork_without_id_and_no_runs_errors_cleanly(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    repo = tmp_path / "repo"
    _git_repo(repo)
    monkeypatch.chdir(repo)
    rc = fork._cmd_fork((), "")  # no id, no runs -> clean error, not a crash
    assert rc == 2
    assert "nothing to fork" in capsys.readouterr().err


def test_resume_without_id_and_no_runs_errors_cleanly(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    from agent6.ui.cli import entry

    repo = tmp_path / "repo"
    _git_repo(repo)
    monkeypatch.chdir(repo)
    assert entry.main(["resume"]) == 2
    assert "nothing to resume" in capsys.readouterr().err


def test_resume_config_refusal_leaves_checkout_untouched(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    # No providers: resume refuses before any workspace mutation, the operator's checkout untouched.
    repo = tmp_path / "repo"
    head = _git_repo(repo)
    monkeypatch.chdir(repo)
    state = paths.state_dir(repo)
    _seed_source_run(state, "cfgfail-AAAA11", head_sha=head, turns=(1,))
    rc = resume._cmd_resume((), "cfgfail-AAAA11", force=False)
    assert rc == 2
    assert "No providers configured" in capsys.readouterr().err
    assert _current_branch(repo) == "main"
    missing = subprocess.run(
        ["git", "rev-parse", "--verify", "--quiet", "refs/heads/agent6/cfgfail-AAAA11"],
        cwd=repo,
        capture_output=True,
        check=False,
    )
    assert missing.returncode != 0  # the run branch was never created either


def test_resume_of_an_undone_run_points_at_its_fork(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """A bare resume re-applied the taken-back edit in the checkout the fork shares."""
    gdir = paths.global_config_dir()
    gdir.mkdir(parents=True, exist_ok=True)
    (gdir / "config.toml").write_text(
        '[providers.anthropic]\nbackend = "anthropic"\n'
        '[models.default]\nmodel = "anthropic/claude-base"\n',
        encoding="utf-8",
    )
    repo = tmp_path / "repo"
    head = _git_repo(repo)
    monkeypatch.chdir(repo)
    state = paths.state_dir(repo)
    src = _seed_source_run(state, "undone-AAAA11", head_sha=head, turns=(1,))
    events = [
        {"type": "session.start", "session_id": "undone-AAAA11", "mode": "run", "user_task": "t"},
        {"type": "session.undone", "new_session_id": "fork-BBBB22", "undone_text": "again"},
        {"type": "session.stop", "reason": "undone", "last_turn": 1, "verification": "unverified"},
    ]
    src.logs_path.write_text("".join(json.dumps(e) + "\n" for e in events), encoding="utf-8")
    for steer in ("", "once more"):
        assert resume._cmd_resume((), "undone-AAAA11", force=False, steer=steer) == 2
        err = capsys.readouterr().err
        assert "taken back by /undo" in err and "agent6 resume fork-BBBB22" in err
    assert _current_branch(repo) == "main"


def test_resume_diverged_branch_refuses_without_checkout(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    # The head guard reads the chain ref tip: a rewritten chain refuses, the checkout untouched.
    repo = tmp_path / "repo"
    base = _git_repo(repo)
    subprocess.run(
        ["git", "update-ref", ref_read.chain_ref_for("divg-AAAA11"), base], cwd=repo, check=True
    )
    (repo / "seed.txt").write_text("moved on\n")
    subprocess.run(["git", "commit", "-aqm", "advance main"], cwd=repo, check=True)
    new_head = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=repo, capture_output=True, text=True, check=True
    ).stdout.strip()
    monkeypatch.chdir(repo)
    state = paths.state_dir(repo)
    _seed_source_run(state, "divg-AAAA11", head_sha=new_head, turns=(1,))
    rc = resume._cmd_resume((), "divg-AAAA11", force=False)
    assert rc == 2  # a refusal
    assert "diverged" in capsys.readouterr().err
    assert _current_branch(repo) == "main"


def test_fork_steer_passes_through_to_the_continuation(monkeypatch: pytest.MonkeyPatch) -> None:
    """`fork --steer` seeds the new direction at the forked session's first safe boundary."""
    from agent6.ui.cli import fork as fork_cli

    def _fake_fork(*_a: object, **_k: object) -> tuple[str, int]:
        return ("kid-AAAA11", 0)

    captured: dict[str, object] = {}

    def _capture_resume(*_a: object, **k: object) -> int:
        captured.update(k)
        return 0

    monkeypatch.setattr(app_fork, "create_fork", _fake_fork)
    monkeypatch.setattr(app_resume, "resume_task", _capture_resume)
    rc = fork_cli._cmd_fork((), "src-run", steer="try the lock-free design instead")
    assert rc == 0
    assert captured["steer"] == "try the lock-free design instead"


@pytest.mark.parametrize(
    ("flags", "steers"),
    [
        (("--steer", "try again"), ["try again", "and a test"]),
        (("--steer", "try again", "--tui"), ["try again"]),
        (("--no-run",), []),
    ],
    ids=["ran", "in the dashboard", "not started"],
)
def test_a_fork_that_ran_asks_for_its_next_input(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    flags: tuple[str, ...],
    steers: list[str],
) -> None:
    """A fork that ran ended its command where a run and a resume ask "next:".

    The follow-up goes to the fork, not to its source or the newest session.
    """
    repo = tmp_path / "repo"
    head = _git_repo(repo)
    monkeypatch.chdir(repo)
    state = paths.state_dir(repo)
    _seed_source_run(state, "src-AAAA11", head_sha=head, turns=(1,))
    executions: list[tuple[str, object]] = []

    def _fake_resume(_config: object, session_id: str, **kw: object) -> int:
        executions.append((session_id, kw["steer"]))
        logs = sessions_layout.SessionLayout(state_dir=state, session_id=session_id).logs_path
        with logs.open("a", encoding="utf-8") as stream:
            stream.write('{"type": "session.start"}\n{"type": "session.stop"}\n')
        return 0

    monkeypatch.setattr(app_resume, "resume_task", _fake_resume)
    monkeypatch.setattr("agent6.ui.cli.session_prompt.prompting_is_possible", lambda: True)
    answers = iter(["and a test", "/exit"])
    monkeypatch.setattr("builtins.input", lambda _prompt="": next(answers))

    assert entry.main(["fork", "src", "--auto-approve", *flags]) == 0

    (child,) = {d.name for d in (state / "sessions" / "runs").iterdir()} - {"src-AAAA11"}
    assert executions == [(child, steer) for steer in steers]


def test_forking_a_finished_run_with_no_new_work_is_refused(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """A fork of a session whose conversation already ended is refused, as `resume` refuses it.

    The child's log is empty by construction, so the check runs on the source.
    """
    from agent6.ui.cli import fork as fork_cli

    monkeypatch.chdir(tmp_path)
    layout = sessions_layout.SessionLayout(
        state_dir=paths.state_dir(tmp_path), session_id="done-run-AAAA11"
    )
    layout.ensure()
    layout.logs_path.write_text(
        json.dumps({"type": "session.start", "mode": "run", "user_task": "t"})
        + "\n"
        + json.dumps({"type": "session.stop", "reason": "finish_session", "verification": "passed"})
        + "\n",
        encoding="utf-8",
    )

    def _must_not_fork(*_a: object, **_k: object) -> tuple[str, int]:
        pytest.fail("create_fork must not run when the fork has nothing to do")

    monkeypatch.setattr(app_fork, "create_fork", _must_not_fork)

    assert fork_cli._cmd_fork((), "done-run") == 2
    # The source's saved answer is its own resume's new work, not a fork's: the child has none.
    assert ipc_questions.write_question_answers(layout.session_dir, "question-1", ["yes"])
    assert fork_cli._cmd_fork((), "done-run") == 2

    err = capsys.readouterr().err
    assert "--steer" in err and "--at-turn" in err


def test_fork_steer_with_no_run_is_refused(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """`--steer` with `--no-run` is refused up front: nothing ever runs to receive it."""
    from agent6.ui.cli import fork as fork_cli

    def _must_not_fork(*_a: object, **_k: object) -> tuple[str, int]:
        pytest.fail("create_fork must not run when the flag combo is refused")

    monkeypatch.setattr(app_fork, "create_fork", _must_not_fork)
    rc = fork_cli._cmd_fork((), "src-run", no_run=True, steer="x")
    assert rc == 2
    assert "--steer" in capsys.readouterr().err


def test_a_fork_with_a_refused_steer_leaves_no_session(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """`fork --steer /pin` made the fork, and its resume refused the steer."""
    repo = tmp_path / "repo"
    head = _git_repo(repo)
    monkeypatch.chdir(repo)
    state = paths.state_dir(repo)
    _seed_source_run(state, "src-AAAA11", head_sha=head, turns=(1,))

    assert entry.main(["resume", "src-AAAA11", "--auto-approve", "--steer", "/pin"]) == 2
    resumed = capsys.readouterr().err
    assert entry.main(["fork", "src-AAAA11", "--auto-approve", "--steer", "/pin"]) == 2

    err = capsys.readouterr().err
    assert err == resumed and err.startswith("ERROR: --steer: pin needs an instruction")
    assert [d.name for d in (state / "sessions" / "runs").iterdir()] == ["src-AAAA11"]
    assert not (state / "lineage.jsonl").exists()


def test_a_past_turn_fork_starts_on_the_task_that_turn_was_on(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A fork replays the cursor like every other fact, never the source's current one."""
    from agent6.graph import curator as graph_curator
    from agent6.graph import models

    repo = tmp_path / "repo"
    head = _git_repo(repo)
    monkeypatch.chdir(repo)
    state = paths.state_dir(repo)
    src = _seed_source_run(state, "sunny-otter-AAAA11", head_sha=head, turns=(1, 2, 3))
    # The focus lands AFTER turn 1's graph_version: turn 1 had no cursor.
    late = next(n for n in storage.load_graph(src).values() if n.title == "late subtask")
    graph_curator.GraphCurator(src).set_cursor(models.SetCursorIntent(id=late.id))
    assert json.loads(src.cursor_path.read_text(encoding="utf-8"))["node_id"] == late.id

    assert (
        fork._cmd_fork((), "sunny-otter", at_turn=1, new_session_id="kid-DDDD44", no_run=True) == 0
    )

    dst = sessions_layout.SessionLayout(state_dir=state, session_id="kid-DDDD44")
    assert json.loads(dst.cursor_path.read_text(encoding="utf-8"))["node_id"] is None


def test_fork_at_past_turn_rebuilds_the_graph_of_that_turn(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A past-turn fork gets the DAG as it stood at that turn, not the run's latest.

    DAG statuses drive the focus frontier and the finish gate, so the newest graph hands a turn-1
    fork an already-satisfied gate.
    """
    repo = tmp_path / "repo"
    head = _git_repo(repo)
    monkeypatch.chdir(repo)
    state = paths.state_dir(repo)
    # graph_version 1 = root only; 2 = root + child; 3 = child passed.
    src = _seed_source_run(state, "sunny-otter-AAAA11", head_sha=head, turns=(1, 2, 3))
    assert {n.title for n in storage.load_graph(src).values()} == {"root task", "late subtask"}

    assert (
        fork._cmd_fork((), "sunny-otter", at_turn=1, new_session_id="kid-CCCC33", no_run=True) == 0
    )

    dst = sessions_layout.SessionLayout(state_dir=state, session_id="kid-CCCC33")
    nodes = storage.load_graph(dst)
    # The turn-3 subtask did not exist at turn 1, and the root had not passed.
    assert [n.title for n in nodes.values()] == ["root task"]
    assert [n.status for n in nodes.values()] == ["pending"]
    assert [n.children for n in nodes.values()] == [()]
    # The cursor cannot point into the future; inheriting the source's put the child on its last.
    assert json.loads(dst.cursor_path.read_text(encoding="utf-8"))["node_id"] is None
    versions = [
        json.loads(line)["graph_version"]
        for line in dst.journal_path.read_text(encoding="utf-8").splitlines()
    ]
    assert versions == [1]


def test_a_past_turn_fork_reopens_without_a_lost_tail_warning(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """The rebuild clamps every stamp to the forked version.

    A newer stamp makes the fork's curator read its shorter journal as one that lost its tail.
    """
    from agent6.graph import curator as graph_curator

    repo = tmp_path / "repo"
    head = _git_repo(repo)
    monkeypatch.chdir(repo)
    state = paths.state_dir(repo)
    _seed_source_run(state, "sunny-otter-AAAA11", head_sha=head, turns=(1, 2, 3))
    assert (
        fork._cmd_fork((), "sunny-otter", at_turn=1, new_session_id="kid-CCCC33", no_run=True) == 0
    )

    dst = sessions_layout.SessionLayout(state_dir=state, session_id="kid-CCCC33")
    assert [n.graph_version for n in storage.load_graph(dst).values()] == [1]
    capsys.readouterr()
    curator = graph_curator.GraphCurator(dst)
    assert "lost its tail" not in capsys.readouterr().err
    assert curator.graph_version == 1


def test_fork_copies_the_dag_when_the_checkpoint_has_no_graph_version(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A checkpoint with graph_version 0 copies the DAG verbatim, not an empty graph.

    0 means the checkpoint predates the stamp or the curator was unreadable when it was written.
    """
    repo = tmp_path / "repo"
    head = _git_repo(repo)
    monkeypatch.chdir(repo)
    state = paths.state_dir(repo)
    src = _seed_source_run(state, "old-run-AAAA11", head_sha=head, turns=(1,))
    payload = json.loads(src.checkpoint_path(1).read_text(encoding="utf-8"))
    payload["graph_version"] = 0
    src.checkpoint_path(1).write_text(json.dumps(payload), encoding="utf-8")

    assert fork._cmd_fork((), "old-run", at_turn=1, new_session_id="kid-DDDD44", no_run=True) == 0

    dst = sessions_layout.SessionLayout(state_dir=state, session_id="kid-DDDD44")
    assert {n.title for n in storage.load_graph(dst).values()} == {"root task", "late subtask"}


def test_an_auto_minted_fork_id_skips_a_taken_directory(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A fork's auto-minted id goes through the owner that checks the bucket, never a raw token."""
    from agent6.sessions import id as id_mod

    repo = tmp_path / "repo"
    head = _git_repo(repo)
    monkeypatch.chdir(repo)
    state = paths.state_dir(repo)
    _seed_source_run(state, "forky-src-AAAA11", head_sha=head, turns=(1, 2))
    taken = state / "sessions" / "runs" / "taken-one-AAAAAA"
    taken.mkdir(parents=True)
    (taken / "marker.txt").write_text("do not clobber\n", encoding="utf-8")
    minted = iter(["taken-one-AAAAAA", "freed-two-BBBBBB"])
    monkeypatch.setattr(id_mod, "friendly_token", lambda: next(minted))

    assert fork._cmd_fork((), "forky-src", no_run=True) == 0

    assert (taken / "marker.txt").read_text(encoding="utf-8") == "do not clobber\n"
    assert (state / "sessions" / "runs" / "freed-two-BBBBBB" / "manifest.json").is_file()


def test_fork_manifest_stamps_the_resolved_isolation(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A fork's policy stamp is the resolved level, never the `auto` knob."""
    repo = tmp_path / "repo"
    head = _git_repo(repo)
    monkeypatch.chdir(repo)
    state = paths.state_dir(repo)
    _seed_source_run(state, "iso-src-AAAA11", head_sha=head, turns=(1, 2))

    def _partial(_knob: str, _env: object) -> str:
        return "partial"

    monkeypatch.setattr("agent6.sandbox.detect.resolve_isolation", _partial)
    assert fork._cmd_fork((), "iso-src", new_session_id="iso-fork-BBBB22", no_run=True) == 0
    dst = sessions_layout.SessionLayout(
        state_dir=state, session_id="iso-fork-BBBB22", subdir="runs"
    )
    manifest = json.loads(dst.manifest_path.read_text(encoding="utf-8"))
    assert manifest["policy"]["isolation"] == "partial"


# --- a fork's own worktree ------------------------------------------------------


def _commit_all(repo: pathlib.Path, message: str) -> str:
    subprocess.run(["git", "add", "-A"], cwd=repo, check=True)
    subprocess.run(["git", "commit", "-q", "-m", message], cwd=repo, check=True)
    return subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=repo, capture_output=True, text=True, check=True
    ).stdout.strip()


def _fork_fixture(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> tuple[pathlib.Path, str, str]:
    """Return a repo whose checkout moved past the source run's turn-1 sha, with that source run.

    A later commit, an uncommitted edit and an operator file. Returns (repo, turn-1 sha, HEAD sha).
    """
    repo = tmp_path / "repo"
    turn1 = _git_repo(repo)
    (repo / "seed.txt").write_text("later\n", encoding="utf-8")
    head = _commit_all(repo, "second")
    (repo / "seed.txt").write_text("dirty\n", encoding="utf-8")
    (repo / "notes.md").write_text("mine\n", encoding="utf-8")
    monkeypatch.chdir(repo)
    _seed_source_run(paths.state_dir(repo), "src-AAAA11", head_sha=turn1, turns=(1,))
    return repo, turn1, head


def test_a_fork_gets_its_own_worktree_and_commits_only_its_own_edits(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`fork --at-turn N` gives the fork its own linked worktree at the checkpoint sha.

    Recorded in its manifest; a chain commit made there records the fork's own edit and nothing of
    the source checkout.
    """
    repo, turn1, head = _fork_fixture(tmp_path, monkeypatch)
    state = paths.state_dir(repo)

    assert fork._cmd_fork((), "src", at_turn=1, new_session_id="child-BBBB22", no_run=True) == 0

    dst = sessions_layout.SessionLayout(state_dir=state, session_id="child-BBBB22")
    manifest = json.loads(dst.manifest_path.read_text(encoding="utf-8"))
    worktree = pathlib.Path(manifest["worktree"])
    assert (worktree / ".git").is_file(), "a linked worktree of the repository"
    assert manifest["worktree_git_dir"] == str((repo / ".git").resolve())
    assert (worktree / "seed.txt").read_text(encoding="utf-8") == "seed\n"
    assert not (worktree / "notes.md").exists()
    rev = ["git", "rev-parse", "HEAD"]
    assert subprocess.run(
        rev, cwd=worktree, capture_output=True, text=True, check=True
    ).stdout.strip() == (turn1)

    (worktree / "fork.txt").write_text("fork\n", encoding="utf-8")
    sha = merge_ops.chain_commit(
        worktree, "fork step", ref=ref_read.chain_ref_for("child-BBBB22"), fallback_parent=turn1
    )
    assert sha is not None
    assert tree_read.tree_diff_paths(repo, turn1, sha) == ["fork.txt"]

    # The source checkout: HEAD, its uncommitted edit, and the operator's file.
    assert (
        subprocess.run(rev, cwd=repo, capture_output=True, text=True, check=True).stdout.strip()
        == head
    )
    assert (repo / "seed.txt").read_text(encoding="utf-8") == "dirty\n"
    assert (repo / "notes.md").read_text(encoding="utf-8") == "mine\n"
    assert not (repo / "fork.txt").exists()


def test_a_forks_findings_description_names_the_child_session(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A fork's finding commands name the child, not its parent or a placeholder."""
    repo, _turn1, _head = _fork_fixture(tmp_path, monkeypatch)
    state = paths.state_dir(repo)
    assert fork._cmd_fork((), "src", at_turn=1, new_session_id="child-BBBB22", no_run=True) == 0
    child = sessions_layout.SessionLayout(state_dir=state, session_id="child-BBBB22")
    manifest = json.loads(child.manifest_path.read_text(encoding="utf-8"))
    tools = session_runtime.build_session_tools(
        config_model.Config(),
        cwd=pathlib.Path(manifest["worktree"]),
        state_dir=state,
        layout=child,
        isolation="none",
        mode="run",
        events=event_log.EventSink(child.logs_path),
        prompts=operator_prompts.OperatorPrompts(session_dir=child.session_dir),
        loop_log=_silent,
        mcp_manager=None,
    )
    definitions = {tool.name: tool for tool in toolset.tool_definitions(tools.dispatcher)}
    description = definitions["list_findings"].description
    assert "`agent6 steer child-BBBB22 --finding FINDING_ID`" in description
    assert "`agent6 sessions resolve`" in description
    assert "`agent6 sessions reopen`" in description
    assert "src-AAAA11" not in description
    assert "steer ID" not in description


def test_a_fork_from_a_turn_before_the_base_moved_starts_at_the_turn(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A turn from before the source's base moved keeps its own commit as the fork's base.

    Between a second merge and its continuation the stamp's tip is the merged tip and the base
    is the first continuation; a fork at an earlier turn inherited that later base.
    """
    repo, turn1, head = _fork_fixture(tmp_path, monkeypatch)
    state = paths.state_dir(repo)
    src = sessions_layout.SessionLayout(state_dir=state, session_id="src-AAAA11")
    manifest = json.loads(src.manifest_path.read_text(encoding="utf-8"))
    manifest["base_sha"] = head
    manifest["merged"] = {"into": "main", "sha": head, "tip": turn1}
    src.manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

    assert fork._cmd_fork((), "src", at_turn=1, new_session_id="child-BBBB22", no_run=True) == 0

    child = sessions_layout.SessionLayout(state_dir=state, session_id="child-BBBB22")
    assert json.loads(child.manifest_path.read_text(encoding="utf-8"))["base_sha"] == turn1


def test_resume_of_a_fork_runs_its_execution_in_the_worktree(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`agent6 resume <fork>` drives the execution with the fork's worktree as its checkout.

    The process cwd stays the repo: its state dir and config are the repo's.
    """
    from agent6.app import execution
    from agent6.app import resume as resume_mod

    paths.global_config_dir().mkdir(parents=True, exist_ok=True)
    (paths.global_config_dir() / "config.toml").write_text(
        '[providers.anthropic]\nbackend = "anthropic"\n'
        '[models.default]\nmodel = "anthropic/claude-x"\n',
        encoding="utf-8",
    )
    repo, _turn1, _head = _fork_fixture(tmp_path, monkeypatch)
    state = paths.state_dir(repo)
    assert fork._cmd_fork((), "src", at_turn=1, new_session_id="child-BBBB22", no_run=True) == 0
    manifest = json.loads(
        sessions_layout.SessionLayout(
            state_dir=state, session_id="child-BBBB22"
        ).manifest_path.read_text(encoding="utf-8")
    )
    worktree = pathlib.Path(manifest["worktree"])
    seen: dict[str, Any] = {}

    def _fake_execution(
        cfg: Any, layout: Any, inputs: execution.ExecutionInputs, **kw: Any
    ) -> execution.ExecutionEnd:
        seen["cwd"] = kw["cwd"]
        seen["state_dir"] = kw["state_dir"]
        seen["process_cwd"] = pathlib.Path.cwd()
        return execution.ExecutionEnd(0)

    def _no_missing(_cfg: object) -> None:
        return None

    def _full(*_a: object, **_k: object) -> str:
        return "full"

    monkeypatch.setattr(execution, "run_execution", _fake_execution)
    monkeypatch.setattr(session_setup, "check_provider_keys", _no_missing)
    monkeypatch.setattr(session_runtime, "select_isolation", _full)
    rc = resume_mod.resume_task(
        (), "child-BBBB22", started_at=time.time(), frontend=mock.MagicMock(), force=False
    )
    assert rc == 0
    assert seen["cwd"] == worktree and seen["process_cwd"] == repo
    assert seen["state_dir"] == state
    assert pathlib.Path.cwd() == repo


def test_resume_of_a_fork_whose_worktree_is_gone_refuses(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """A pruned or deleted worktree is named, not silently replaced by the operator's checkout."""
    import shutil

    from agent6.app import resume as resume_mod

    repo, _turn1, _head = _fork_fixture(tmp_path, monkeypatch)
    state = paths.state_dir(repo)
    assert fork._cmd_fork((), "src", at_turn=1, new_session_id="child-BBBB22", no_run=True) == 0
    manifest = json.loads(
        sessions_layout.SessionLayout(
            state_dir=state, session_id="child-BBBB22"
        ).manifest_path.read_text(encoding="utf-8")
    )
    shutil.rmtree(manifest["worktree"])

    rc = resume_mod.resume_task(
        (), "child-BBBB22", started_at=time.time(), frontend=mock.MagicMock(), force=False
    )
    assert rc == 2
    err = capsys.readouterr().err
    assert manifest["worktree"] in err and "agent6 fork child-BBBB22" in err
    assert pathlib.Path.cwd() == repo


def test_resume_of_a_pruned_fork_points_at_its_recorded_merge(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """A merged fork whose branch and worktree are gone is refused, pointing at the merge stamp."""
    import shutil

    from agent6.app import resume as resume_mod

    repo, _turn1, head = _fork_fixture(tmp_path, monkeypatch)
    state = paths.state_dir(repo)
    assert fork._cmd_fork((), "src", at_turn=1, new_session_id="child-BBBB22", no_run=True) == 0
    layout = sessions_layout.SessionLayout(state_dir=state, session_id="child-BBBB22")
    manifest = json.loads(layout.manifest_path.read_text(encoding="utf-8"))
    manifest["merged"] = {"into": "main", "sha": head, "tip": manifest["forked_from_sha"]}
    layout.manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    subprocess.run(["git", "branch", "-D", "agent6/child-BBBB22"], cwd=repo, check=True)
    shutil.rmtree(manifest["worktree"])
    capsys.readouterr()

    assert (
        resume_mod.resume_task(
            (), "child-BBBB22", started_at=time.time(), frontend=mock.MagicMock(), force=False
        )
        == 2
    )
    err = capsys.readouterr().err
    assert f"merged into main as {head[:12]}" in err
    assert "agent6/child-BBBB22" not in err and "refs/agent6" not in err


def test_resume_of_a_pruned_fork_names_the_chain_ref_past_its_stamp(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """A fork resumed after its merge is refused with the chain ref that holds the later commit.

    The stamp covers only the earlier tip, so the refusal never names the merge.
    """
    import shutil

    from agent6.app import resume as resume_mod

    repo, turn1, head = _fork_fixture(tmp_path, monkeypatch)
    state = paths.state_dir(repo)
    assert fork._cmd_fork((), "src", at_turn=1, new_session_id="child-BBBB22", no_run=True) == 0
    layout = sessions_layout.SessionLayout(state_dir=state, session_id="child-BBBB22")
    manifest = json.loads(layout.manifest_path.read_text(encoding="utf-8"))
    manifest["merged"] = {"into": "main", "sha": head, "tip": turn1}
    layout.manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    later = subprocess.run(
        ["git", "commit-tree", f"{turn1}^{{tree}}", "-p", turn1, "-m", "a later execution"],
        cwd=repo,
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()
    subprocess.run(
        ["git", "update-ref", ref_read.chain_ref_for("child-BBBB22"), later], cwd=repo, check=True
    )
    subprocess.run(["git", "branch", "-D", "agent6/child-BBBB22"], cwd=repo, check=True)
    shutil.rmtree(manifest["worktree"])
    capsys.readouterr()

    assert (
        resume_mod.resume_task(
            (), "child-BBBB22", started_at=time.time(), frontend=mock.MagicMock(), force=False
        )
        == 2
    )
    err = capsys.readouterr().err
    assert f"its commits are on {ref_read.chain_ref_for('child-BBBB22')}" in err
    assert "merged into main" not in err


def _resumable_worker(monkeypatch: pytest.MonkeyPatch) -> None:
    """A worker route in the global config and an execution that ends at once.

    A resume runs past every refusal without a provider call.
    """
    from agent6.app import execution

    gdir = paths.global_config_dir()
    gdir.mkdir(parents=True, exist_ok=True)
    (gdir / "config.toml").write_text(
        '[providers.anthropic]\nbackend = "anthropic"\n[models.default]\nmodel = "anthropic/m"\n',
        encoding="utf-8",
    )
    monkeypatch.setenv("AGENT6_DETACHED_AWAY", "deny")  # headless under run_commands=ask

    def _unconfined(*_a: object, **_k: object) -> str:
        return "none"

    def _nothing(*_a: object, **_k: object) -> None:
        return None

    def _finished_execution(*_a: object, **_k: object) -> execution.ExecutionEnd:
        return execution.ExecutionEnd(0)

    monkeypatch.setattr(session_runtime, "select_isolation", _unconfined)
    monkeypatch.setattr(session_setup, "check_provider_keys", _nothing)
    monkeypatch.setattr(execution, "run_execution", _finished_execution)


def test_a_steered_fork_takes_the_steer_as_its_own_task(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A fork carries its source's task until a steer sends it elsewhere."""
    repo = tmp_path / "repo"
    head = _git_repo(repo)
    monkeypatch.chdir(repo)
    state = paths.state_dir(repo)
    _seed_source_run(state, "sunny-otter-AAAA11", head_sha=head, turns=(1,))
    assert fork._cmd_fork((), "sunny-otter", new_session_id="brave-yak-BBBB22", no_run=True) == 0
    dst = sessions_layout.SessionLayout(state_dir=state, session_id="brave-yak-BBBB22")
    assert json.loads(dst.manifest_path.read_text(encoding="utf-8"))["user_task"] == "do the thing"

    _resumable_worker(monkeypatch)
    assert (
        resume._cmd_resume((), "brave-yak-BBBB22", force=False, steer="create README.md only") == 0
    )

    manifest = json.loads(dst.manifest_path.read_text(encoding="utf-8"))
    assert manifest["user_task"] == "create README.md only"
    assert manifest["forked_from_session_id"] == "sunny-otter-AAAA11", (
        "lineage still names the source"
    )
    from agent6.viewmodel import listing
    from agent6.viewmodel.session import state as viewmodel_state

    # The real fork copies snapshots, not the source journal.
    assert not dst.logs_path.exists()
    journal = [
        {
            "type": "session.resume",
            "mode": "run",
            "user_task": "source task",
            "steer": "create README.md only",
        }
    ]
    dst.logs_path.write_text(json.dumps(journal[0]) + "\n")
    summary = listing.summarize_session_dir(dst.session_dir)
    assert summary.task_label.task == "create README.md only"
    assert summary.task_label.continued_task == ""
    payload = state_view.session_state_as_dict(
        viewmodel_state.fold_session(journal), dst.session_dir
    )
    assert payload["task"] == payload["task_line"] == "create README.md only"
    assert payload["continued_task"] == ""


def test_a_refused_resume_leaves_the_forks_task_alone(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The steer becomes the fork's task after the resume's refusals, not before."""
    repo = tmp_path / "repo"
    head = _git_repo(repo)
    monkeypatch.chdir(repo)
    state = paths.state_dir(repo)
    _seed_source_run(state, "sunny-otter-AAAA11", head_sha=head, turns=(1,))
    assert fork._cmd_fork((), "sunny-otter", new_session_id="brave-yak-BBBB22", no_run=True) == 0
    dst = sessions_layout.SessionLayout(state_dir=state, session_id="brave-yak-BBBB22")

    # No providers configured: refused before any execution.
    assert (
        resume._cmd_resume((), "brave-yak-BBBB22", force=False, steer="create README.md only") == 2
    )

    assert json.loads(dst.manifest_path.read_text(encoding="utf-8"))["user_task"] == "do the thing"


def test_only_the_first_steer_names_a_fork(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The steer that sends a fork elsewhere is its task; a later one is a follow-up within it.

    ACP passes every editor prompt as a steer.
    """
    repo = tmp_path / "repo"
    head = _git_repo(repo)
    monkeypatch.chdir(repo)
    state = paths.state_dir(repo)
    _seed_source_run(state, "sunny-otter-AAAA11", head_sha=head, turns=(1,))
    assert fork._cmd_fork((), "sunny-otter", new_session_id="brave-yak-BBBB22", no_run=True) == 0
    dst = sessions_layout.SessionLayout(state_dir=state, session_id="brave-yak-BBBB22")

    _resumable_worker(monkeypatch)
    assert (
        resume._cmd_resume((), "brave-yak-BBBB22", force=False, steer="create README.md only") == 0
    )
    assert resume._cmd_resume((), "brave-yak-BBBB22", force=False, steer="also fix the typo") == 0

    manifest = json.loads(dst.manifest_path.read_text(encoding="utf-8"))
    assert manifest["user_task"] == "create README.md only"
    assert manifest["continued_task"] == "also fix the typo"


def test_a_steered_ordinary_run_keeps_its_task(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`resume --steer` on a run of its own is a follow-up within that task; the headline stays."""
    repo = tmp_path / "repo"
    head = _git_repo(repo)
    monkeypatch.chdir(repo)
    state = paths.state_dir(repo)
    src = _seed_source_run(state, "sunny-otter-AAAA11", head_sha=head, turns=(1,))

    assert resume._cmd_resume((), "sunny-otter-AAAA11", force=False, steer="and add tests") == 2

    assert json.loads(src.manifest_path.read_text(encoding="utf-8"))["user_task"] == "do the thing"


def test_a_fork_records_the_untracked_files_of_its_own_checkout(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A fork's worktree is a fresh checkout, so the source's untracked paths are not inherited.

    Inherited, a file dropped into the fork's worktree stays unexcluded and its first commit sweeps
    it in.
    """
    repo = tmp_path / "repo"
    head = _git_repo(repo)
    monkeypatch.chdir(repo)
    state = paths.state_dir(repo)
    src = _seed_source_run(state, "sunny-otter-AAAA11", head_sha=head, turns=(1,))
    (repo / "notes.txt").write_text("the operator's own file\n", encoding="utf-8")
    (src.session_dir / "untracked-at-start").write_bytes(b"notes.txt")

    assert fork._cmd_fork((), "sunny-otter", new_session_id="brave-yak-BBBB22", no_run=True) == 0

    dst = sessions_layout.SessionLayout(state_dir=state, session_id="brave-yak-BBBB22")
    worktree = pathlib.Path(json.loads(dst.manifest_path.read_text(encoding="utf-8"))["worktree"])
    assert not (worktree / "notes.txt").exists(), "a fresh checkout has none of it"
    assert sessions_layout.read_untracked_at_start(dst.session_dir) == frozenset()


def test_a_refused_fork_leaves_no_chain_ref_behind(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """`sessions remove` keeps the branch, so a fork reusing the id hits the branch refusal."""
    repo = tmp_path / "repo"
    head = _git_repo(repo)
    monkeypatch.chdir(repo)
    state = paths.state_dir(repo)
    _seed_source_run(state, "sunny-otter-AAAA11", head_sha=head, turns=(1,))
    # The branch a removed run left behind, pointing at a different commit.
    (repo / "other.txt").write_text("other\n")
    subprocess.run(["git", "add", "other.txt"], cwd=repo, check=True)
    subprocess.run(["git", "commit", "-q", "-m", "other"], cwd=repo, check=True)
    subprocess.run(["git", "branch", "agent6/brave-yak-BBBB22", "HEAD"], cwd=repo, check=True)

    assert fork._cmd_fork((), "sunny-otter", new_session_id="brave-yak-BBBB22", no_run=True) == 1

    assert "could not cut fork refs" in capsys.readouterr().err
    assert ref_read.chain_tip(repo, ref_read.chain_ref_for("brave-yak-BBBB22")) is None
    assert not sessions_layout.SessionLayout(
        state_dir=state, session_id="brave-yak-BBBB22"
    ).session_dir.exists()

    # The same refusal over an id whose chain ref holds commits: the earlier run's anchor survives.
    anchor = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=repo, capture_output=True, text=True, check=True
    ).stdout.strip()
    worktree_ops.set_ref(repo, ref_read.chain_ref_for("brave-yak-BBBB22"), anchor)

    assert fork._cmd_fork((), "sunny-otter", new_session_id="brave-yak-BBBB22", no_run=True) == 1

    assert ref_read.chain_tip(repo, ref_read.chain_ref_for("brave-yak-BBBB22")) == anchor


def test_a_fork_of_a_run_that_managed_git_itself_prints_a_refusal(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """The fork's refusals printed `ERROR:`, where `run --worktree`'s print `REFUSING:`."""
    repo = tmp_path / "repo"
    head = _git_repo(repo)
    monkeypatch.chdir(repo)
    state = paths.state_dir(repo)
    source = _seed_source_run(state, "src-MOD33", head_sha=head, turns=(1,))
    manifest = json.loads(source.manifest_path.read_text(encoding="utf-8"))
    source.manifest_path.write_text(
        json.dumps({**manifest, "git_control": "model"}), encoding="utf-8"
    )

    rc = fork._cmd_fork((), "src-MOD33", new_session_id="child-MOD44", no_run=True)

    assert rc == 2
    assert capsys.readouterr().err.startswith("REFUSING: fork: run src-MOD33 managed git itself")


def test_a_fork_whose_session_id_is_taken_prints_a_refusal(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """A fork's `--session-id` that names another session printed `ERROR:`, unlike `run`'s."""
    repo = tmp_path / "repo"
    head = _git_repo(repo)
    monkeypatch.chdir(repo)
    _seed_source_run(paths.state_dir(repo), "src-TAK55", head_sha=head, turns=(1,))

    rc = fork._cmd_fork((), "src-TAK55", new_session_id="src-TAK55", no_run=True)

    assert rc == 2
    assert capsys.readouterr().err.startswith(
        "REFUSING: --session-id 'src-TAK55' already names a session under runs/"
    )


@pytest.mark.parametrize("kind", ["linked", "clone"])
def test_a_fork_under_model_git_refuses_only_in_a_linked_worktree(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    kind: str,
) -> None:
    """A fork under `[git].control = "model"` refuses up front only in a linked worktree.

    A linked worktree's `.git` is read-only jailed; a clone's is its own. The refusal ignored
    `git.worktree.kind` and told a clone fork it ran in a linked worktree.
    """
    paths.global_config_dir().mkdir(parents=True, exist_ok=True)
    (paths.global_config_dir() / "config.toml").write_text(
        f'[git]\ncontrol = "model"\n[git.worktree]\nkind = "{kind}"\n'
        '[sandbox]\nprotect_git = "off"\n',
        encoding="utf-8",
    )
    repo = tmp_path / "repo"
    head = _git_repo(repo)
    monkeypatch.chdir(repo)
    state = paths.state_dir(repo)
    _seed_source_run(state, "src-MOD11", head_sha=head, turns=(1,))

    rc = fork._cmd_fork((), "src-MOD11", new_session_id="child-MOD22", no_run=True)

    made = sessions_layout.SessionLayout(
        state_dir=state, session_id="child-MOD22"
    ).manifest_path.exists()
    err = capsys.readouterr().err
    if kind == "linked":
        assert (rc, made) == (2, False)
        assert err.startswith("REFUSING: a fork runs in a linked worktree"), err
        assert 'control = "model"' in err and 'git.worktree.kind = "clone"' in err
    else:
        assert (rc, made) == (0, True)
        assert "linked worktree" not in err


@pytest.mark.parametrize(("at_turn", "seed"), [(0, True), (4, False)])
def test_a_fork_from_a_forks_seed_says_so(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    at_turn: int,
    seed: bool,
) -> None:
    """A fork cut at a fork's seed read like one cut at its turn, though the two differ.

    A fork's checkpoint 0 is its seed, which holds its source's turn: `--at-turn 0` and
    `--at-turn 4` both print "@turn 4", and only the seed lacks what the fork did since.
    """
    repo = tmp_path / "repo"
    head = _git_repo(repo)
    monkeypatch.chdir(repo)
    state = paths.state_dir(repo)
    _seed_source_run(state, "source11", head_sha=head, turns=(4,))
    assert (
        entry.main(["fork", "source11", "--at-turn", "4", "--no-run", "--session-id", "parent11"])
        == 0
    )
    parent = sessions_layout.SessionLayout(state_dir=state, session_id="parent11")
    seeded = loop_snapshot.load_session_snapshot(parent.checkpoint_path(0))
    steered = seeded.model_copy(
        update={"messages": [*seeded.messages, {"role": "user", "content": "another approach"}]}
    )
    parent.checkpoint_path(4).write_text(steered.model_dump_json(), encoding="utf-8")
    capsys.readouterr()

    assert (
        entry.main(
            ["fork", "parent11", "--at-turn", str(at_turn), "--no-run", "--session-id", "child11"]
        )
        == 0
    )

    said = "".join(capsys.readouterr())
    line = next(ln for ln in said.splitlines() if "forked parent11@turn 4" in ln)
    assert ("(the seed parent11 started from)" in line) is seed
    child = sessions_layout.SessionLayout(state_dir=state, session_id="child11")
    copied = loop_snapshot.load_session_snapshot(child.session_dir / "loop_state.json")
    assert copied.messages == (seeded.messages if seed else steered.messages)
    manifest = json.loads(child.manifest_path.read_text(encoding="utf-8"))
    assert manifest["forked_from_turn"] == 4


def test_a_no_run_fork_of_a_finished_run_hints_at_the_steer(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """The resume hint names `--steer`: the fork of a finished run's last turn has nothing to do."""
    repo = tmp_path / "repo"
    head = _git_repo(repo)
    monkeypatch.chdir(repo)
    state = paths.state_dir(repo)
    source = _seed_source_run(state, "src-AAAA11", head_sha=head, turns=(1,))
    source.logs_path.write_text(
        json.dumps({"type": "session.start", "mode": "run", "user_task": "do the thing"})
        + "\n"
        + json.dumps({"type": "session.stop", "verification": "passed", "reason": "finish_session"})
        + "\n",
        encoding="utf-8",
    )

    assert fork._cmd_fork((), "src", new_session_id="child-BBBB22", no_run=True) == 0

    err = capsys.readouterr().err
    assert 'resume it with: agent6 resume child-BBBB22 --steer "<what to do next>"' in err

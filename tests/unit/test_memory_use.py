# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""The memory use record.

The loop counts each fact an execution writes and reads through the in-process tools (the jail never
sees the store), and the execution's end persists them to `<state-dir>/memory-use.json`, the record
`agent6 memory list` shows under each entry.
"""

from __future__ import annotations

import functools
import pathlib
from typing import Any
from unittest import mock

from agent6.config import model as config_model
from agent6.context import memory
from agent6.harness import (
    driver_parts,
    guards,
    loop,
    loop_conversation,
    loop_finish,
    loop_snapshot,
    loop_state,
    run_chain,
    tool_effects,
)
from agent6.tools import results


def _wf(state_dir: pathlib.Path | None, **kw: Any) -> loop.Harness:
    events = mock.MagicMock()
    events.path = pathlib.Path("/x/sessions/runs/run-a/logs.jsonl")
    return loop.Harness(
        build_parts=functools.partial(
            driver_parts.assemble,
            chain=run_chain.RunChain(pathlib.Path("/tmp")),
            config=config_model.Config.model_validate({}),
            provider=mock.MagicMock(),
        ),
        dispatcher=mock.MagicMock(
            last_verification=None, execution_id="execution", verify_withheld=False
        ),
        logger=lambda _m: None,
        state_dir=state_dir,
        events=events,
        **kw,
    )


def _state() -> loop_state.LoopState:
    return loop_state.LoopState(original_task="t", tool_calls=0)


def _turn() -> loop_state.TurnState:
    return loop_state.TurnState(
        number=1, resp=mock.MagicMock(), assistant=loop_conversation.AssistantMessage((), ())
    )


def _read(wf: loop.Harness, state: loop_state.LoopState, path: str) -> None:
    tool_effects.note(
        wf,
        state,
        _turn(),
        "read_file",
        results.ReadFileResult(content="x", size=1, lines_total=1),
        {"path": path},
    )


def _edit(
    wf: loop.Harness, state: loop_state.LoopState, path: str, *, created: bool = False
) -> None:
    tool_effects.note(
        wf,
        state,
        _turn(),
        "apply_edit",
        results.EditResult(
            applied=("create" if created else "replace",),
            path=pathlib.Path(path).name,
            created=created,
        ),
        {"path": path, "edits": []},
    )


def _patch(wf: loop.Harness, state: loop_state.LoopState, text: str) -> None:
    tool_effects.note(
        wf,
        state,
        _turn(),
        "apply_patch",
        results.PatchResult(path="x", bytes_written=1),
        {"patch": text},
    )


def test_a_read_under_the_store_counts_the_fact(tmp_path: pathlib.Path) -> None:
    wf = _wf(tmp_path)
    state = _state()
    store = memory.memory_dir(tmp_path)
    _read(wf, state, str(store / "quirk.md"))
    _read(wf, state, str(store / "quirk.md"))
    _read(wf, state, str(store / "other.md"))
    assert state.memory.read == {"quirk": 2, "other": 1}
    # A name outside the store's rule is not a fact; a workspace read is not memory.
    _read(wf, state, str(store / "Other.md"))
    _read(wf, state, "src/app.py")
    assert state.memory.read == {"quirk": 2, "other": 1}
    assert state.memory.wrote == []


def test_a_listing_counts_no_fact(tmp_path: pathlib.Path) -> None:
    """Neither the store's own listing nor that of a folder named like a fact reads one."""
    wf = _wf(tmp_path)
    state = _state()
    store = memory.memory_dir(tmp_path)
    listing = results.ListingResult(entries=("quirk.md",), lines_total=1)
    for folder in (store, store / "quirk.md"):
        tool_effects.note(wf, state, _turn(), "read_file", listing, {"path": str(folder)})
    assert state.memory.read == {}


def test_an_edit_under_the_store_records_the_fact_name(tmp_path: pathlib.Path) -> None:
    wf = _wf(tmp_path)
    state = _state()
    store = memory.memory_dir(tmp_path)
    _edit(wf, state, str(store / "quirk.md"))
    _edit(wf, state, str(store / "quirk.md"))
    assert state.memory.wrote == ["quirk"]
    assert state.memory.created == []
    # A name outside the rule names no fact.
    state = _state()
    _edit(wf, state, str(store / "Other.md"))
    assert state.memory.wrote == []


def test_memory_dir_edit_leaves_the_workspace_untouched() -> None:
    wf = _wf(pathlib.Path("/tmp/state"))
    state = _state()
    turn = _turn()
    tool_effects.note(
        wf,
        state,
        turn,
        "apply_edit",
        results.EditResult(applied=("create",), path="/tmp/state/memory/new-fact.md"),
        {"path": "/tmp/state/memory/new-fact.md", "edits": []},
    )
    assert turn.wrote_memory is True
    assert state.ever_edited is False
    assert turn.edited is False


def test_patch_headers_distinguish_the_store_from_workspace_edits() -> None:
    """Only a patch wholly under the memory store leaves the verified tree untouched."""

    def note(patch: str) -> tuple[loop_state.LoopState, loop_state.TurnState]:
        wf = _wf(pathlib.Path("/tmp/state"))
        state = _state()
        turn = _turn()
        tool_effects.note(
            wf,
            state,
            turn,
            "apply_patch",
            results.PatchResult(path="new-fact.md", bytes_written=2),
            {"patch": patch},
        )
        return state, turn

    memory = "--- /dev/null\n+++ /tmp/state/memory/new-fact.md\n@@ -0,0 +1 @@\n+x\n"
    state, turn = note(memory)
    assert (turn.wrote_memory, state.ever_edited, turn.edited) == (True, False, False)
    v4a = "*** Begin Patch\n*** Add File: /tmp/state/memory/other.md\n+x\n*** End Patch\n"
    state, turn = note(v4a)
    assert (turn.wrote_memory, state.ever_edited, turn.edited) == (True, False, False)
    workspace = "--- a/src/code.py\n+++ b/src/code.py\n@@ -1 +1 @@\n-a\n+b\n"
    state, turn = note(workspace)
    assert (turn.wrote_memory, state.ever_edited, turn.edited) == (False, True, True)
    both = "diff --git a/src/code.py b/src/code.py\n" + workspace + "diff --git a/x b/x\n" + memory
    state, turn = note(both)
    assert state.memory.wrote == ["new-fact"]
    assert state.ever_edited and turn.edited


def test_a_preview_edit_is_no_edit() -> None:
    """A preview neither records facts nor withdraws a green verify."""

    def preview(path: str) -> results.PreviewResult:
        return results.PreviewResult(
            path=path, diff="", hunks=1, bytes_before=1, bytes_after=2, truncated=False
        )

    calls: list[tuple[str, dict[str, object]]] = [
        ("apply_edit", {"path": "/tmp/state/memory/f.md", "edits": [], "preview": True}),
        ("apply_edit", {"path": "src/code.py", "edits": [], "preview": True}),
        ("apply_patch", {"patch": "--- a/src/code.py\n+++ b/src/code.py\n@@ -1 +1 @@\n-a\n+b\n"}),
    ]
    for name, tool_input in calls:
        wf, state, turn = _wf(pathlib.Path("/tmp/state")), _state(), _turn()
        tool_effects.note(
            wf, state, turn, name, preview(str(tool_input.get("path", "src/code.py"))), tool_input
        )
        assert (turn.wrote_memory, state.ever_edited, turn.edited) == (False, False, False)
        assert turn.edit_since_verify_pass is False


def test_workspace_edit_is_not_a_store_write() -> None:
    wf = _wf(pathlib.Path("/tmp/state"))
    state = _state()
    turn = _turn()
    tool_effects.note(
        wf,
        state,
        turn,
        "apply_edit",
        results.EditResult(applied=("replace",), path="src/code.py"),
        {"path": "src/code.py", "edits": []},
    )
    assert turn.wrote_memory is False
    assert state.ever_edited is True


def test_the_edit_tools_create_marks_the_fact_created(tmp_path: pathlib.Path) -> None:
    """`memory list` said `written by <session>` for a fact the session only edited.

    The record tells a create (the edit tool's result says the file is new, whichever kind wrote it;
    a patch's `--- /dev/null` or `*** Add File:`) from an edit.
    """
    wf = _wf(tmp_path)
    state = _state()
    store = memory.memory_dir(tmp_path)
    _edit(wf, state, str(store / "quirk.md"))
    _edit(wf, state, str(store / "fresh.md"), created=True)
    _patch(wf, state, f"*** Begin Patch\n*** Add File: {store}/added.md\n+x\n*** End Patch")
    _patch(wf, state, f"--- {store}/quirk.md\n+++ {store}/quirk.md\n@@ -1 +1 @@\n-a\n+b\n")
    _patch(wf, state, f"--- /dev/null\n+++ {store}/Other.md\n@@ -0,0 +1 @@\n+- x\n")
    assert state.memory.wrote == ["quirk", "fresh", "added"]
    assert state.memory.created == ["fresh", "added"]


def test_a_deletion_ends_the_fact_for_the_record(tmp_path: pathlib.Path) -> None:
    """A deletion ends the fact for the record.

    A fact the model deleted through a patch must not stay in the record as an edit, or `memory
    list` keeps a line for a file that is gone and a later re-creation is not seen as one.
    """
    wf = _wf(tmp_path)
    state = _state()
    store = memory.memory_dir(tmp_path)
    _read(wf, state, str(store / "quirk.md"))
    _edit(wf, state, str(store / "quirk.md"))
    _edit(wf, state, str(store / "fresh.md"), created=True)
    _patch(wf, state, f"*** Begin Patch\n*** Delete File: {store}/quirk.md\n*** End Patch")
    _patch(wf, state, f"--- {store}/fresh.md\n+++ /dev/null\n@@ -1 +0,0 @@\n-x\n")
    assert (state.memory.wrote, state.memory.created) == ([], [])
    assert state.memory.deleted == ["quirk", "fresh"]
    # The read before the delete belonged to the fact's old life: a live run
    # read a fact, deleted it, and the execution's end put an entry back for it.
    assert state.memory.read == {}
    _edit(wf, state, str(store / "quirk.md"), created=True)
    assert (state.memory.wrote, state.memory.created) == (["quirk"], ["quirk"])
    assert state.memory.deleted == ["quirk", "fresh"]


def test_the_execution_end_drops_a_deleted_fact_and_starts_a_recreated_one_afresh(
    tmp_path: pathlib.Path,
) -> None:
    memory.record_use(
        tmp_path,
        session="run-0",
        wrote=("gone", "again"),
        created=("gone", "again"),
        read={"gone": 5, "again": 1},
        when=0.0,
    )
    wf = _wf(tmp_path)
    state = _state()
    state.memory = guards.MemoryState(wrote=["again"], created=["again"], deleted=["gone", "again"])
    loop_finish.record_memory_use(wf, state)
    use = memory.read_use(tmp_path)
    assert "gone" not in use
    assert use["again"].created is not None and use["again"].created.session == "run-a"
    assert (use["again"].reads, len(use["again"].writes)) == (0, 1)


def test_a_state_dir_behind_a_symlink_still_counts(tmp_path: pathlib.Path) -> None:
    """A state dir behind a symlink still counts.

    The model is told the store's unresolved path (a symlinked XDG_STATE_HOME); a check that
    resolves the model's path against the unresolved store counts every memory edit as workspace
    work.
    """
    real = tmp_path / "real"
    real.mkdir()
    link = tmp_path / "link"
    link.symlink_to(real, target_is_directory=True)
    wf = _wf(link)
    state = _state()
    store = memory.memory_dir(link)
    _read(wf, state, str(store / "quirk.md"))
    _edit(wf, state, str(store / "quirk.md"))
    assert state.memory.read == {"quirk": 1}
    assert state.memory.wrote == ["quirk"]


def test_only_names_the_store_accepts_are_counted(tmp_path: pathlib.Path) -> None:
    """A read of `<store>/Quirk.md` recorded a `Quirk` entry the list can never show.

    The name rule (`memory add`'s) filters the facts a call touched.
    """
    wf = _wf(tmp_path)
    state = _state()
    store = memory.memory_dir(tmp_path)
    _read(wf, state, str(store / "Quirk.md"))
    _read(wf, state, str(store / "notes.txt"))
    _read(wf, state, str(store / "ok-name.md"))
    assert state.memory.read == {"ok-name": 1}


def test_no_store_means_nothing_is_counted() -> None:
    wf = _wf(None)
    state = _state()
    _read(wf, state, "/anywhere/memory/quirk.md")
    assert state.memory.read == {}


def test_the_execution_end_persists_what_it_wrote_and_read(tmp_path: pathlib.Path) -> None:
    wf = _wf(tmp_path)
    state = _state()
    state.memory = guards.MemoryState(
        wrote=["quirk", "edited"], created=["quirk"], read={"quirk": 2, "other": 1}
    )
    loop_finish.record_memory_use(wf, state)
    use = memory.read_use(tmp_path)
    assert use["quirk"].writers == ("run-a",)
    assert use["quirk"].created is not None and use["quirk"].created.session == "run-a"
    assert use["quirk"].reads == 2
    assert use["quirk"].last_read is not None and use["quirk"].last_read.session == "run-a"
    assert use["edited"].writers == ("run-a",)
    assert use["edited"].created is None
    assert use["other"].created is None
    assert use["other"].reads == 1


def test_a_execution_that_touched_nothing_writes_no_record(tmp_path: pathlib.Path) -> None:
    wf = _wf(tmp_path)
    loop_finish.record_memory_use(wf, _state())
    assert not memory.use_path(tmp_path).exists()


def test_a_resumed_execution_starts_its_own_count() -> None:
    """A resumed execution records only what it touches itself."""
    snap = loop_snapshot.SessionSnapshot(
        observed=None,
        messages=[],
        tool_calls=0,
        next_turn=3,
        root_task_id=None,
        original_task="go",
        verify_command=(),
    )
    state = _state()
    loop_state.restore_completion_state(state, snap)
    assert (state.memory.wrote, state.memory.read) == ([], {})
    assert not any(f.startswith("memory_") for f in loop_snapshot.SessionSnapshot.model_fields)


def test_finish_records_the_use(tmp_path: pathlib.Path) -> None:
    """Finish records the use.

    Every end goes through `finish`, so the record lands whichever way an execution ends; a write
    fault there must not break the end.
    """
    wf = _wf(tmp_path)
    state = _state()
    state.memory = guards.MemoryState(read={"quirk": 1})
    end = loop_snapshot.End(
        reason="finish_session", summary="done", completed=True, verdict="passed"
    )
    result = loop_finish.finish(wf, state, end, turn=3)
    assert result.completed is True
    assert memory.read_use(tmp_path)["quirk"].reads == 1


def test_a_record_that_cannot_be_written_logs_and_lets_the_end_stand(
    tmp_path: pathlib.Path,
) -> None:
    """A read-only state dir must not turn a finished run into a crash.

    The end stands and the log names the fault.
    """
    import os
    import stat

    import pytest

    if os.geteuid() == 0:
        pytest.skip("root writes anywhere")
    logs: list[str] = []
    events = mock.MagicMock()
    events.path = pathlib.Path("/x/sessions/runs/run-a/logs.jsonl")
    wf = loop.Harness(
        build_parts=functools.partial(
            driver_parts.assemble,
            chain=run_chain.RunChain(pathlib.Path("/tmp")),
            config=config_model.Config.model_validate({}),
            provider=mock.MagicMock(),
        ),
        dispatcher=mock.MagicMock(
            last_verification=None, execution_id="execution", verify_withheld=False
        ),
        logger=logs.append,
        state_dir=tmp_path,
        events=events,
    )
    state = _state()
    state.memory = guards.MemoryState(read={"quirk": 1})
    tmp_path.chmod(stat.S_IRUSR | stat.S_IXUSR)
    try:
        end = loop_snapshot.End(
            reason="finish_session", summary="done", completed=True, verdict="passed"
        )
        result = loop_finish.finish(wf, state, end, turn=1)
    finally:
        tmp_path.chmod(stat.S_IRWXU)
    assert result.completed is True
    assert any("memory use record failed" in line for line in logs)
    assert not memory.use_path(tmp_path).exists()

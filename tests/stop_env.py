"""A live run, its children and its command records for the stop surfaces."""

from __future__ import annotations

import json
import os
import pathlib

from agent6 import paths
from agent6.sessions import child_dispatch, layout, process, shells

QUEUED = "root-p3-l1"
IDS = ("root-p1-l1", "root-p2-l1", QUEUED, "bg2", "bg10")
GRANDCHILD = "root-p1-l2-p1-l1"
# The execution of every live worker here, which started the commands on record.
EXECUTION = "exec-1"


def refusal(typed: str) -> str:
    return (
        f'"{typed}" is not a running or queued child session or background command of this session.'
        " /stop alone stops the whole session; /stop followed by an id stops only that child"
        " session (its id or a unique prefix) or background command (bgN)."
    )


def queue(parent: pathlib.Path, child: str, *, turn: int = 1) -> None:
    """Record a child of the parent that waits for a free place, with no session dir of its own."""
    group, _, number = child.rpartition("-l")
    waiting = child_dispatch.ChildRecord(
        session_id=child, number=int(number), task="wait", queue_order=1
    )
    record = child_dispatch.DispatchRecord(
        identity=group,
        source="model",
        owner="exec-1",
        turn=turn,
        base="a" * 40,
        children=(waiting,),
        state="running",
    )
    child_dispatch.write_record(parent, record, now=1)


def family(repo: pathlib.Path) -> pathlib.Path:
    """Return a session with two live children, a queued one and a live child of an ended child."""
    state = paths.state_dir(repo)
    for name, parent in (
        ("root", ""),
        ("other", ""),
        (IDS[0], "root"),
        (IDS[1], "root"),
        ("root-p1-l2", "root"),
        (GRANDCHILD, "root-p1-l2"),
    ):
        run = layout.SessionLayout(state, name)
        run.ensure()
        manifest: dict[str, object] = {"version": 0, "mode": "run", "session_id": name}
        if parent:
            manifest["parallel"] = {"parent": parent, "number": int(name[-1]), "group": "p1"}
        run.manifest_path.write_text(json.dumps(manifest))
        (run.session_dir / layout.LOGS_NAME).write_text(
            '{"type":"session.start","mode":"run","user_task":"audit"}\n'
        )
        if name != "root-p1-l2":
            process.write_worker_pid(run.session_dir, os.getpid(), EXECUTION, shared=True)
    directory = layout.SessionLayout(state, "root").session_dir
    for owner, command in (
        (directory, "bg10"),
        (directory, "bg2"),
        (directory, "bg1"),
        (directory.parent / IDS[0], "bg3"),
    ):
        record = owner / shells.SHELLS_DIR / command
        record.mkdir(parents=True)
        (record / shells.META_NAME).write_text(
            json.dumps({"command": "sleep 60", "execution": EXECUTION})
        )
        if command == "bg1":
            (record / shells.RESULT_NAME).write_text('{"returncode":0}')
    queue(directory, QUEUED)
    return directory

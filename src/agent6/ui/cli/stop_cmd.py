# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""`agent6 stop`: one session, or every live one, now or after its step."""

from __future__ import annotations

import pathlib
import sys

from agent6 import paths
from agent6.app import stop
from agent6.sessions import id
from agent6.sessions import manifest as sessions_manifest
from agent6.ui.cli import common, machine_cmds
from agent6.viewmodel import listing


def _is_child(session_dir: pathlib.Path) -> bool:
    """Return whether the session is a group's child, which its parent's stop ends."""
    try:
        return sessions_manifest.read_manifest(session_dir).parallel is not None
    except sessions_manifest.ManifestError:
        return False


def _unresolved(session_id: str, cwd: pathlib.Path, exc: id.SessionIdError) -> str:
    """Return why no session was stopped, naming `machine stop` for a machine of this directory."""
    machine = machine_cmds.machine_instance_root(session_id, cwd)
    if exc.no_match and machine is not None and machine.is_dir():
        return (
            f"{session_id} is a machine, not a session:"
            f" `agent6 machine stop {session_id}` parks it after its current state"
        )
    return str(exc)


def _cmd_stop(session_id: str, *, all_sessions: bool, after_turn: bool) -> int:
    """Stop a session, or every live one.

    Args:
        session_id: The session, or "" for the newest live one.
        all_sessions: Stop every live session instead.
        after_turn: Stop at the end of the current turn rather than now.

    Returns:
        The exit code: 1 when a stop failed, 2 when the session could not be resolved.
    """
    cwd = pathlib.Path.cwd()
    if all_sessions:
        targets = [
            d for d in listing.session_dirs(paths.state_dir(cwd)) if listing.session_is_live(d)
        ]
        if not targets:
            print("[agent6] no live session to stop.", file=sys.stderr)
            return 0
    elif not session_id:
        every = listing.session_dirs(paths.state_dir(cwd))
        if not every:
            common.print_nothing_yet()
            return 2
        live = [d for d in every if listing.session_is_live(d) and not _is_child(d)]
        if not live:
            print(
                "[agent6] no live session to stop (`agent6 sessions` lists them).", file=sys.stderr
            )
            return 0
        targets = live[:1]
    else:
        try:
            layout = common.resolve_session_layout(cwd, session_id)
        except id.SessionIdError as exc:
            common.error(_unresolved(session_id, cwd, exc))
            return 2
        targets = [layout.session_dir]
    code = 0
    for session_dir in targets:
        if all_sessions and not listing.session_is_live(session_dir):
            continue  # a child its parent's stop ended
        out = stop.stop_session(session_dir, after_turn=after_turn)
        print(f"[agent6] {out.message}.", file=sys.stdout if out.ok else sys.stderr)
        if out.resumable:
            print(f"  resume with:  agent6 resume {out.session_id}")
        elif out.how == "failed":
            code = 1
    return code

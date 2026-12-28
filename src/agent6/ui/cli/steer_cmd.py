# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""`agent6 steer`: queue a steering instruction for a live run.

Wraps the one steer channel every front-end uses (`sessions.ipc_steer.submit_steer`), so scripts
and cron jobs can drive a running session. A session that is not running refuses, naming
`resume --steer`.
"""

from __future__ import annotations

import pathlib
import sys

from agent6 import directive
from agent6.app import stop
from agent6.sessions import id
from agent6.sessions import layout as sessions_layout
from agent6.ui import directive_actions
from agent6.ui.cli import common
from agent6.viewmodel import listing


def _refusal(
    layout: sessions_layout.SessionLayout, text: str, config_paths: tuple[pathlib.Path, ...]
) -> str | None:
    """Return why the session takes no such line, or None for one to send."""
    if text.strip().lower() in directive.VIEW_COMMANDS:
        return (
            f"{text.strip()} acts on a view of the session, which a steer has none of:"
            " type it in the TUI, the web, or a live session's pause menu (Ctrl-C)"
        )
    if directive.parse_background(text) is not None:
        return None
    if directive.parse_stop(text) is None and not listing.session_is_live(layout.session_dir):
        if (pick := directive.parse_pick(text)) is not None:
            return (
                f"session {layout.session_id} is not running: pass --{pick[0]} to"
                f" agent6 resume {layout.session_id}"
            )
        return (
            f"session {layout.session_id} is not running; a steer needs a"
            f" live session. Queue one for its next execution instead:"
            f" agent6 resume {layout.session_id} --steer TEXT"
        )
    return directive_actions.steer_refusal(layout.session_dir, text, config_paths)


def _cmd_steer(
    target: str, text: str, *, now: bool = False, config_paths: tuple[pathlib.Path, ...] = ()
) -> int:
    """Send a composer line to a live session.

    Args:
        target: The session id or prefix.
        text: The line, as typed in a composer; `/stop` stops the session.
        now: Interrupt the model call or move the running command to the background, instead
            of waiting for a boundary.
        config_paths: The invocation's `--config`, for a `/btw` and a `/parallel` spec.

    Returns:
        The exit code; 2 when the session is unknown or not live, or the line is a view command
        or a directive the session would refuse.
    """
    try:
        layout = common.resolve_session_layout(pathlib.Path.cwd(), target)
    except id.SessionIdError as exc:
        common.error(f"{exc}")
        return 2
    if text.strip() == "/stop":
        out = stop.stop_session(layout.session_dir)
        print(f"[agent6] {out.message}.", file=sys.stdout if out.ok else sys.stderr)
        return 0 if out.ok or out.how == "not_live" else 1
    if (problem := _refusal(layout, text, config_paths)) is not None:
        common.refuse(problem)
        return 2
    # The one owner of what a typed line does, shared with the TUI, the web and the pause menu.
    did, said = directive_actions.submit_composer_line(
        layout.session_dir, text, now=now, config_paths=config_paths
    )
    if not did:
        common.error(f"{said} ({layout.session_id})")
        return 1
    print(f"{layout.session_id}: {said.rstrip('.')}.")
    if not directive_actions.waits_for_worker(layout.session_dir, text):
        return 0
    summary = listing.summarize_session_dir(layout.session_dir)
    asked = str(summary.detail).startswith("question")
    # A parent takes turns beside its child's question, so that wait holds no steer.
    held = directive_actions.waits_on_question(layout.session_dir) if asked else summary.detail
    if summary.status == "waiting" and held:
        # Only the answer ends the wait; approvals need a front-end.
        how = f"agent6 {'answer' if asked else 'attach'} {layout.session_id}"
        print(
            f"note: the session is waiting ({summary.detail}); what you sent stays"
            f" queued until that is answered: {how}"
        )
    return 0

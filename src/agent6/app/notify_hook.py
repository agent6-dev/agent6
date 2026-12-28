# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""Run the operator's `[notify].on_event` hook on the host, once per notification.

The argv is operator-controlled and never carries model output, so it runs outside the
jail with the curated base environment, the operator's `pass_env` and the `AGENT6_*` facts.
"""

from __future__ import annotations

import pathlib
import subprocess
from collections.abc import Callable, Sequence
from typing import Any

from agent6 import child_env
from agent6.app.parallel import launch as child_launch
from agent6.config import surface_config
from agent6.sessions import process
from agent6.viewmodel import format


def run_notify_hook(
    argv: Sequence[str],
    env: dict[str, str],
    *,
    timeout_s: float,
    label: str,
    note: Callable[[str], None],
) -> None:
    """Run one operator notify hook on the host; a failure is noted, never fatal.

    The argv is operator-controlled, never model output, so it runs outside the
    jail. Its stdout is discarded: under `agent6 acp` the parent's stdout is the
    protocol stream.

    Args:
        argv: The hook command.
        env: Its environment.
        timeout_s: How long to wait for it.
        label: The config key named in a failure note.
        note: Receives the failure note.
    """
    try:
        res = subprocess.run(
            list(argv),
            stdout=subprocess.DEVNULL,
            env=env,
            timeout=timeout_s,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        note(f"{label} failed: {exc}")
        return
    if res.returncode != 0:
        note(f"{label} exited {res.returncode}")


def fire(
    notify: surface_config.NotifyConfig,
    event: str,
    *,
    message: str,
    level: str,
    note: Callable[[str], None],
    **subject: str,
) -> None:
    """Run `[notify].on_event` for one notification, when one is configured.

    Args:
        notify: The notify config.
        event: `session.waiting`, `session.stop`, `machine.notify` or `machine.end`.
        message: The prompt's first line, the end reason, or the machine's notify message.
        level: `info` for a wait or a machine notify (`warn`, `error` as the machine says);
            `ok` or `failed` for an end.
        note: Receives a failure note.
        **subject: The `AGENT6_SESSION_*` or `AGENT6_MACHINE_*` facts.

    Attributes:
        AGENT6_NOTIFY_EVENT: The event: `session.waiting` as a prompt opens, `session.stop`,
            `machine.notify` or `machine.end`.
        AGENT6_NOTIFY_MESSAGE: The prompt's first line, the end reason or the machine's message.
        AGENT6_NOTIFY_LEVEL: `info` for a wait, `ok` or `failed` for an end and `info`, `warn`
            or `error` for a machine notify.
    """
    if not notify.on_event:
        return
    # Absent facts must stay absent even when the operator names one in pass_env.
    names = tuple(
        name
        for name in notify.pass_env
        if not name.startswith(("AGENT6_MACHINE_", "AGENT6_NOTIFY_", "AGENT6_SESSION_"))
    )
    env = child_env.without_provider_keys(child_env.curated_env(passthrough=names))
    env.update(
        AGENT6_NOTIFY_EVENT=event,
        AGENT6_NOTIFY_MESSAGE=message,
        AGENT6_NOTIFY_LEVEL=level,
        **subject,
    )
    run_notify_hook(
        notify.on_event, env, timeout_s=notify.timeout_s, label="notify.on_event", note=note
    )


def attention(
    notify: surface_config.NotifyConfig,
    *,
    session_id: str,
    session_dir: pathlib.Path,
    launch: child_launch.ChildLaunch | None,
    note: Callable[[str], None],
) -> Callable[[dict[str, Any]], None]:
    """Return a journal listener that fires `session.waiting` as a prompt opens.

    The session that asks the operator fires it: a parent does for each prompt it relays.

    Args:
        notify: The notify config.
        session_id: The session's id.
        session_dir: The session's directory.
        launch: The launch file of a child, which says what its parent takes; None for a
            session no parent watches.
        note: Receives a failure note.

    Returns:
        The listener for `EventSink.subscribe`; every row that is not a prompt is ignored.

    Attributes:
        AGENT6_SESSION_ID: The session id under the per-repo state dir.
        AGENT6_SESSION_DIR: The absolute path of the session dir.
    """
    watcher = launch.standing_dir if launch is not None else None
    parent_answers = launch is not None and launch.parent_answers

    def listen(event: dict[str, Any]) -> None:
        asked = format.attention_line(event)
        if asked is None:
            return
        # No parent relays a queued question: unless its model answers, the child alone asks.
        taken = parent_answers or event.get("wait") is not False
        # Off Linux a child outlives a killed parent, and from then on asks for itself.
        if taken and watcher is not None and process.worker_is_alive(watcher):
            return
        fire(
            notify,
            "session.waiting",
            message=asked,
            level="info",
            note=note,
            AGENT6_SESSION_ID=session_id,
            AGENT6_SESSION_DIR=str(session_dir),
        )

    return listen


def session_end(
    notify: surface_config.NotifyConfig,
    *,
    session_id: str,
    session_dir: pathlib.Path,
    ok: bool,
    reason: str,
    verification: str,
    note: Callable[[str], None],
) -> None:
    """Fire `session.stop` for a run, resume, plan or ask that stopped.

    Args:
        notify: The notify config.
        session_id: The session's id.
        session_dir: The session's directory.
        ok: Whether the agent stopped deliberately.
        reason: The end reason.
        verification: What the gate said: passed, failed, unverified or not_applicable.
        note: Receives a failure note.

    Attributes:
        AGENT6_SESSION_ID: The session id under the per-repo state dir.
        AGENT6_SESSION_OK: `1` when the agent stopped deliberately, else `0`.
        AGENT6_SESSION_VERIFIED: What the gate said: `passed`, `failed`, `unverified` or
            `not_applicable`; a hook that wants "green" reads this, not `OK`.
        AGENT6_SESSION_REASON: The end reason.
        AGENT6_SESSION_DIR: The absolute path of the session dir.
    """
    fire(
        notify,
        "session.stop",
        message=reason,
        level="ok" if ok else "failed",
        note=note,
        AGENT6_SESSION_ID=session_id,
        # A hook that wants "green" reads VERIFIED: OK is true over a red verify too.
        AGENT6_SESSION_OK="1" if ok else "0",
        AGENT6_SESSION_VERIFIED=verification,
        AGENT6_SESSION_REASON=reason,
        AGENT6_SESSION_DIR=str(session_dir),
    )

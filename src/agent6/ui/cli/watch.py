# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""`agent6 attach <target>`: follow a run or a machine, live.

A run renders its conversation, or with `--raw` the line tail of logs.jsonl; a machine
streams its state overview and conversation; `--tui` opens the full-screen dashboard;
`--json` prints one snapshot of the folded state, the same wire form a web client reads.
An empty target watches the most recent run. A target that is both a run prefix and a
machine name resolves as the run.
"""

from __future__ import annotations

import json
import pathlib
import sys

from agent6 import paths
from agent6.machine import journal as machine_journal
from agent6.machine import schema
from agent6.sessions import id
from agent6.ui.cli import common, live, machine_cmds, plan_watch
from agent6.viewmodel import wire


def _run_intent(repo_root: pathlib.Path, target: str) -> tuple[bool, str | None]:
    """Resolve a target against the session buckets.

    Args:
        repo_root: The repo whose state dir holds the sessions.
        target: The id or prefix.

    Returns:
        `(True, None)` when it resolves; `(False, None)` on no match, so the caller may try
        a machine; `(False, message)` for an ambiguous prefix or a husk, which the caller
        surfaces instead of falling through to machine lookup.
    """
    try:
        common.resolve_session_layout(repo_root, target)
    except id.SessionIdError as exc:
        return (False, None) if exc.no_match else (False, str(exc))
    return (True, None)


def _machine_json_snapshot(machine_dir: pathlib.Path, repo: pathlib.Path) -> int:
    """Print a machine's snapshot as one JSON object.

    Args:
        machine_dir: The machine instance's directory.
        repo: The repository the machine ran in.

    Returns:
        The exit code; 1 when the machine or its journal cannot be read.
    """
    try:
        snap = wire.machine_snapshot(machine_dir, repo=repo)
    except (
        machine_journal.JournalError
    ) as exc:  # a MachineError too: the corrupt-journal wording first
        common.error(f"{exc}")
        return 1
    except schema.MachineError as exc:
        source = machine_dir / "machine.asm.toml"
        print(f"FAIL: {source}: {'; '.join(exc.problems)}", file=sys.stderr)
        return 1
    print(json.dumps(snap))
    return 0


def _machine_watch_tui(machine_dir: pathlib.Path, repo: pathlib.Path) -> int:
    """Open the full-screen machine watch.

    Args:
        machine_dir: The machine instance's directory.
        repo: The repository the machine ran in.

    Returns:
        The exit code; 2 for an instance recorded with the old output keys or without a
        terminal, 1 when the machine cannot be read otherwise, 3 when the TUI cannot be imported.
    """
    spec = machine_cmds._recorded_spec(machine_dir)
    if isinstance(spec, int):
        return spec
    try:
        from agent6.ui.tui import machines  # noqa: PLC0415
    except ImportError as e:
        common.error(f"{e}")
        print("Drop --tui for the plain text follow.", file=sys.stderr)
        return 3
    if not live.tui_has_terminal():
        common.refuse(
            f"the TUI needs a terminal; `agent6 attach {machine_dir.name}` follows the machine"
            " without one."
        )
        return 2
    return machines.run_machine_watch_tui(machine_dir, spec, repo)


def _cmd_watch_target(  # noqa: PLR0911
    target: str,
    *,
    tui: bool,
    json_out: bool,
    since: int | None,
    raw: bool,
    config_paths: tuple[pathlib.Path, ...] = (),
) -> int:
    """Resolve a target to a run or a machine and follow or snapshot it.

    Args:
        target: A run id or prefix, a machine name, or "" for the newest run.
        tui: Open the full-screen dashboard.
        json_out: Print one snapshot and exit.
        since: Replay from this event line; `--raw` only.
        raw: Tail the log lines instead of rendering the conversation.
        config_paths: The `--config` files in command-line order, if any.

    Returns:
        The exit code; 2 when the flags conflict or nothing matches.
    """
    if since is not None and since < 0:
        common.error("--since must be non-negative.")
        return 2
    if since is not None and not raw:
        # --since replays event lines, which only the --raw tail renders.
        common.error("--since applies to --raw only.")
        return 2
    since = since or 0
    cwd = pathlib.Path.cwd()

    # An ambiguous prefix or a husk is surfaced, not fallen through to machine lookup.
    is_run, run_error = (True, None) if not target else _run_intent(cwd, target)
    if run_error is not None:
        common.error(f"{run_error}")
        return 2

    # Empty target, or one that resolves to a run id: watch the run.
    if is_run:
        if not json_out:
            return plan_watch._cmd_watch(
                target, tui=tui, since=since, raw=raw, config_paths=config_paths
            )
        layout = common.resolve_target(target)
        if layout is None:
            return 2
        session_dir = layout.session_dir
        # The wire form the web serves, the merged claim checked against the repo.
        print(json.dumps(wire.session_snapshot(session_dir, repo=cwd, config_paths=config_paths)))
        return 0

    # Else a machine by name.
    machine_dir = machine_cmds.machine_instance_root(target, cwd)
    if machine_dir is not None and machine_dir.is_dir():
        if raw:
            common.error("--raw applies to sessions, not machines.")
            return 2
        if json_out:
            return _machine_json_snapshot(machine_dir, cwd)
        if tui:
            return _machine_watch_tui(machine_dir, cwd)
        return machine_cmds._cmd_machine_watch(target)

    common.error(
        id.live_elsewhere(target)
        or id.live_elsewhere(target, "machine")
        or f"no session or machine matches {target!r} (looked under {paths.state_dir(cwd)})."
        " `agent6 sessions` lists this repository's sessions, and `agent6 machine` its machines."
    )
    return 2

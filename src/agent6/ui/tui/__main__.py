# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""The `python -m agent6.ui.tui --watch <session-dir>` entry point."""

from __future__ import annotations

import argparse
import pathlib
import sys

from agent6 import host_path
from agent6.app.session import setup as session_setup
from agent6.config import validation
from agent6.ui import notify


def main(argv: list[str] | None = None) -> int:
    """Open the TUI on a session directory.

    Args:
        argv: The command line; None reads the process's own.

    Returns:
        The exit code: 2 for a missing session dir, an unknown `~user` or a config that does
        not load, 3 when textual is not installed.
    """
    host_path.drop_workspace(pathlib.Path.cwd())
    parser = argparse.ArgumentParser(prog="python -m agent6.ui.tui")
    parser.add_argument("--watch", required=True, help="Session directory to tail (<session-dir>)")
    parser.add_argument("--notify-preset", default="", help=argparse.SUPPRESS)
    parser.add_argument(
        "--exit-on-end",
        action="store_true",
        help="Close the dashboard when the run ends (used by `agent6 run`'s auto-spawn).",
    )
    parser.add_argument(
        "--config",
        action="append",
        type=pathlib.Path,
        default=[],
        metavar="FILE",
        help="A config file layered as `agent6 --config FILE` layers it. Repeatable; later"
        " files win. Default: the global and per-repo config files.",
    )
    for flag, kind in (
        ("--max-usd", float),
        ("--max-tokens-fallback", int),
        ("--max-plan-points", float),
    ):
        parser.add_argument(
            flag, type=kind, help="Run each follow-up under this cap of the command that opened it."
        )
    args = parser.parse_args(argv)

    try:
        validation.refuse_unknown_user(args.watch)
    except ValueError as exc:
        print(f"agent6 tui: {exc}", file=sys.stderr)
        return 2
    session_dir = pathlib.Path(args.watch).expanduser().resolve()
    if not session_dir.exists():
        print(f"agent6 tui: session dir does not exist: {session_dir}", file=sys.stderr)
        return 2

    try:
        from agent6.ui.tui import app  # noqa: PLC0415  # textual is optional
    except ImportError as e:
        print(f"agent6 tui: {e}", file=sys.stderr)
        return 3
    # Started from the run's workspace, with its layers: its git runs as the run's does.
    layers = tuple(args.config)
    session_setup.defer_git_ops_policy(pathlib.Path.cwd(), layers)
    try:
        with notify.foreground(layers, preset=args.notify_preset):
            app.run_tui(
                session_dir,
                exit_on_end=args.exit_on_end,
                config_paths=layers,
                budget_flags=session_setup.BudgetOverrides.from_args(args).argv(),
            )
    except validation.ConfigError as exc:
        print(f"agent6 tui: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

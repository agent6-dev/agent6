# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""Build the `plan` and `ask` parsers, each with a default verb (`_inject_default_verb`)."""

from __future__ import annotations

import argparse
import os

from agent6 import directive
from agent6.config import model
from agent6.ui.cli import common, completers, run_args


def _add_plan_parser(sub: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    """Add `plan` with its `run`, `show` and `edit` verbs."""
    plan_p = common._sub(
        sub,
        "plan",
        help=(
            "Write a plan to plan.md without edit tools or automatic commits; approved commands"
            " can still modify files. A planning session asks before running commands even when"
            " the config approves them, unless sandbox.protect_workspace keeps the workspace"
            " read-only to them; --auto-approve approves them for this invocation. Execute"
            " the plan with `agent6 run --from ID`; read or edit it with `agent6 plan show ID`"
            " or `agent6 plan edit ID`."
        ),
    )
    # `run` is the default verb, so `plan "fix the bug"` and `plan run "fix the bug"` are the same.
    plan_sub = plan_p.add_subparsers(dest="plan_command", required=True, metavar="<subcommand>")
    plan_run = common._sub(plan_sub, "run", help="Create a plan for a task.")
    plan_run.add_argument(
        "task",
        nargs="?",
        default="",
        help="Task to plan, usually in quotes. Required.",
    )
    plan_run.add_argument(
        "--session-id", default="", help="Use this id for the new session. Default: generate one."
    )
    common.add_image_flag(plan_run, "task")
    plan_profile = plan_run.add_argument(
        "--preset",
        default=argparse.SUPPRESS,
        type=model.preset_name,
        help=(
            "Apply a preset, or none to select no preset."
            " `agent6 config presets` lists the choices."
        ),
    )
    common.bind_completer(plan_profile, completers._complete_presets)
    run_args._add_driver_flags(plan_run)
    common._add_config_flag(plan_run)
    plan_run.add_argument(
        "--tui",
        action="store_true",
        help=(
            "Show the planning session in the full-screen terminal interface."
            " Without a terminal the plan continues in CLI mode."
        ),
    )
    common._add_budget_flags(plan_run)
    common._add_sandbox_flags(plan_run)
    plan_show = common._sub(plan_sub, "show", help="Print plan.md from a saved planning session.")
    common._add_session_id(
        plan_show,
        completers._complete_plan_session_ids,
        help_text="Planning session id or unambiguous prefix. Default: newest plan.",
    )
    plan_edit = common._sub(
        plan_sub,
        "edit",
        help=(
            "Open plan.md from a saved planning session with $EDITOR."
            f" Resolved command: {os.environ.get('EDITOR', '') or 'vi'}."
        ),
    )
    common._add_session_id(
        plan_edit,
        completers._complete_plan_session_ids,
        help_text="Planning session id or unambiguous prefix. Default: newest plan.",
    )


def _add_ask_parser(sub: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    """Add `ask` with its `query` default verb."""
    ask_p = common._sub(
        sub,
        "ask",
        help=(
            "Ask for a prose answer without edit tools or automatic commits; approved commands"
            " can still modify files. No repository is required. On a foreground terminal, bare"
            " `agent6 ask` starts a conversation. An ask asks before running commands even when"
            " the config approves them, unless sandbox.protect_workspace keeps the workspace"
            " read-only to them; --auto-approve approves them for this invocation."
        ),
    )
    # `query` is the default verb, so `ask "why ..."` and `ask query "why ..."` are the same.
    ask_sub = ask_p.add_subparsers(dest="ask_command", required=True, metavar="<subcommand>")
    ask_query = common._sub(ask_sub, "query", help="Ask a question.")
    ask_query.description = ask_p.description
    ask_query.add_argument(
        "task",
        nargs="?",
        default="",
        help=(
            "Question, usually in quotes. On a foreground terminal, omit it to ask"
            ' interactively. Example: "why does the retry loop double the timeout?"'
        ),
    )
    ask_query.add_argument(
        "--session-id", default="", help="Use this id for the new session. Default: generate one."
    )
    seed = ask_query.add_mutually_exclusive_group()
    ask_session = seed.add_argument(
        "--from",
        dest="ask_session",
        default="",
        metavar="SESSION_ID",
        help=(
            "Include context from another run, plan, or ask: its task, outcome, diff, and"
            " its plan or ask transcript."
        ),
    )
    common.bind_completer(ask_session, completers._complete_session_ids)
    seed.add_argument(
        "--from-latest",
        dest="ask_session_latest",
        action="store_true",
        help="Include the same context from the newest run or ask. Planning sessions are excluded.",
    )
    ask_query.add_argument(
        "--file",
        dest="ask_files",
        action="append",
        default=[],
        metavar="PATH",
        help=(
            "Include the text of the file at PATH in the question; a file that cannot be read"
            " or is not UTF-8 text is refused. Repeat for more files."
        ),
    )
    common.add_image_flag(ask_query, "question")
    ask_profile = ask_query.add_argument(
        "--preset",
        default=argparse.SUPPRESS,
        type=model.preset_name,
        help=(
            "Apply a preset, or none to select no preset."
            " `agent6 config presets` lists the choices."
        ),
    )
    common.bind_completer(ask_profile, completers._complete_presets)
    run_args._add_driver_flags(ask_query)
    common._add_config_flag(ask_query)
    ask_query.add_argument(
        "-i",
        "--interactive",
        action="store_true",
        help=(
            "Keep accepting follow-up questions with earlier answers as context. Commands: "
            + ", ".join(c.name for c in directive.commands_for("ask -i"))
            + ". Requires a foreground terminal. A bare `agent6 ask` uses this mode there."
        ),
    )
    common._add_budget_flags(ask_query)
    common._add_sandbox_flags(ask_query)

# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""Build the `run`, `resume` and `fork` parsers."""

from __future__ import annotations

import argparse
from typing import get_args

from agent6 import directive, kinds
from agent6.config import layer_presets, model
from agent6.ui.cli import common, completers

# `run -i` and `resume -i` share one hook (`app/execution.py`), so they share one help.
_INTERACTIVE_HELP = (
    "Pause for input after each automatic commit; /help lists the prompt's commands."
    " Requires a foreground terminal."
)


def _metric_arg(text: str) -> directive.MetricSpec:
    """Parse the spec for argparse.

    Args:
        text: The value of --metric.

    Returns:
        The parsed metric.

    Raises:
        argparse.ArgumentTypeError: The spec is invalid.
    """
    try:
        return directive.parse_metric_spec(text)
    except directive.DirectiveError as exc:
        raise argparse.ArgumentTypeError(str(exc)) from exc


def _add_driver_flags(parser: argparse.ArgumentParser) -> None:
    """Add `--model`, with completion of the roles and the models, and `--effort`."""
    arg = parser.add_argument(
        "--model",
        default="",
        metavar="SELECTOR",
        help=(
            "Run the session as SELECTOR, over every config file. A role name takes that"
            " role's model, effort, temperature and settings. PROVIDER/MODEL takes that"
            " model with the settings of the mode's own role: worker, or planner for plan."
            " The session keeps the choice until another --model."
        ),
    )
    common.bind_completer(arg, completers._complete_selectors)
    parser.add_argument(
        "--effort",
        default=None,
        choices=get_args(kinds.EffortSetting),
        help=(
            "Run the session's model at this reasoning effort. Default: the effort of"
            " the session's role. The session keeps it until another --effort or --model."
        ),
    )


def _add_run_parser(sub: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    """Add `run`."""
    run_p = common._sub(sub, "run", help="Work on a coding task in a new session.")
    run_p.add_argument(
        "task",
        nargs="?",
        default="",
        help=(
            "Task for the agent, usually in quotes. On a terminal, omit it to choose whether"
            " to run the newest plan."
        ),
    )
    run_p.add_argument(
        "--session-id", default="", help="Use this id for the new session. Default: generate one."
    )
    run_from = run_p.add_argument(
        "--from",
        dest="seed_from",
        default="",
        metavar="SESSION_ID",
        help=(
            "Start with context from another run, plan, or ask: its task, outcome, diff and"
            " plan. With no TASK, a plan source becomes the task."
        ),
    )
    common.bind_completer(run_from, completers._complete_session_ids)
    common.add_image_flag(run_p, "task")
    run_p.add_argument(
        "--pin",
        dest="pins",
        action="append",
        default=[],
        metavar="TEXT",
        help=(
            "Keep TEXT in every model call, even after older context is shortened."
            " Repeatable; the same as /pin."
        ),
    )
    run_skill = run_p.add_argument(
        "--skill",
        action="append",
        default=[],
        metavar="NAME",
        help="Add an installed skill's instructions before the task. Repeatable.",
    )
    common.bind_completer(run_skill, completers._complete_skills)
    run_p.add_argument(
        "--metric",
        type=_metric_arg,
        metavar="SPEC",
        help=(
            "Score this run after each editing turn that did not run the metric: "
            f"{directive.METRIC_SYNTAX}. "
            "Quote the whole spec. Without a pattern, read the last printed number. "
            f"{directive.METRIC_POLICY} "
            "Use /metric to show or replace it, /metric off to retire it."
        ),
    )
    run_p.add_argument(
        "--standing",
        default="",
        metavar="GOAL",
        help=(
            "Return to GOAL whenever all other tasks are done or the agent tries to stop."
            " The session ends when you stop it or it reaches its budget or turn limit."
        ),
    )
    run_parallel_flag = run_p.add_argument(
        "--parallel",
        default="",
        metavar="N|[EFFORT:]SELECTOR,...",
        help=(
            "Run the task in isolated children. [harness.parallel].judges rank the attempts."
            ' With git.control = "model", the commits stay on the children\'s refs.'
            " Otherwise agent6 merges the first-ranked attempt onto this run's chain."
            " N starts N attempts on this session's own model. A list starts one attempt per"
            " SELECTOR (a role name or provider/model). Prefix a selector, not a count,"
            " with EFFORT: to set auto, off, low, medium, high, xhigh or max for that attempt."
        ),
    )
    common.bind_completer(run_parallel_flag, completers._complete_parallel_models)
    run_p.add_argument(
        "--worktree",
        action="store_true",
        help=(
            "Work in a new git worktree at HEAD's commit, under [git.worktree].base_dir;"
            " uncommitted changes stay in this checkout. [git.worktree].setup_command builds"
            " what git does not track. Merge the work with `agent6 sessions merge ID`."
        ),
    )
    common.add_git_init_flag(run_p)
    run_profile = run_p.add_argument(
        "--preset",
        default=argparse.SUPPRESS,
        type=model.preset_name,
        help=(
            f"Apply a built-in strategy preset ({'/'.join(layer_presets.BUILTIN_PRESETS)})"
            " or a custom presets.NAME, in place of the configured agent6.preset."
            " Use none to select no preset."
        ),
    )
    common.bind_completer(run_profile, completers._complete_presets)
    _add_driver_flags(run_p)
    common._add_config_flag(run_p)
    run_p.add_argument(
        "-i",
        "--interactive",
        action="store_true",
        help=_INTERACTIVE_HELP,
    )
    run_p.add_argument(
        "--tui",
        action="store_true",
        help=(
            "Show the run in the full-screen terminal interface."
            " Without a terminal the run continues in CLI mode; cannot be used with -i."
        ),
    )
    common._add_budget_flags(run_p)
    common._add_sandbox_flags(run_p)


def _add_resume_parser(sub: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    """Add `resume`."""
    resume_p = common._sub(
        sub, "resume", help="Continue a paused or interrupted session from its saved state."
    )
    common._add_session_id(resume_p, completers._complete_resumable_ids)
    resume_p.add_argument(
        "--steer",
        default="",
        metavar="TEXT",
        help=("Give TEXT to the resumed agent before it next starts work."),
    )
    resume_merge = resume_p.add_argument(
        "--merge",
        default="",
        metavar="BRANCH",
        dest="merge_from",
        help=(
            "Merge BRANCH into the session's work before its first turn; a conflict's markers"
            " stay in the files for the session to resolve."
        ),
    )
    common.bind_completer(resume_merge, completers._complete_branches)
    resume_p.add_argument(
        "--force",
        action="store_true",
        help=(
            "Resume even when the saved commit and the session's current commit have diverged,"
            " or when its agent6/ID branch holds a commit the session did not make (the branch"
            " is then left where it is)."
        ),
    )
    resume_preset = resume_p.add_argument(
        "--preset",
        default=argparse.SUPPRESS,
        type=model.preset_name,
        help=("Use another strategy preset from this resume on. Use none to select no preset."),
    )
    common.bind_completer(resume_preset, completers._complete_presets)
    _add_driver_flags(resume_p)
    common._add_config_flag(resume_p)
    resume_p.add_argument(
        "-i",
        "--interactive",
        action="store_true",
        help=_INTERACTIVE_HELP,
    )
    resume_p.add_argument(
        "--tui",
        action="store_true",
        help="Show the resumed session in the full-screen terminal interface.",
    )
    common._add_budget_flags(resume_p)
    common._add_sandbox_flags(resume_p)


def _add_fork_parser(sub: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    """Add `fork`."""
    fork_p = common._sub(
        sub,
        "fork",
        help=(
            "Copy a session at one of its saved turns, then continue the copy without changing"
            " the source. A run copy gets its own git worktree. A plan or ask copy stays in"
            " the current checkout, without edit tools or automatic commits."
        ),
    )
    common._add_session_id(
        fork_p,
        completers._complete_resumable_ids,
        help_text=("Source session id or unambiguous prefix. Default: newest resumable session."),
    )
    fork_p.add_argument(
        "--at-turn",
        type=int,
        default=None,
        metavar="N",
        dest="at_turn",
        help="Use the checkpoint saved for turn N. Default: latest checkpoint.",
    )
    fork_p.add_argument(
        "--session-id",
        default="",
        dest="new_session_id",
        help="Use this id for the new session. Default: generate one.",
    )
    fork_p.add_argument(
        "--steer",
        default="",
        metavar="TEXT",
        help=(
            "Give TEXT to the forked agent before it starts work. Cannot be used with --no-run;"
            " later use `agent6 resume ID --steer TEXT`."
        ),
    )
    fork_p.add_argument(
        "--no-run",
        action="store_true",
        help="Create the copy without continuing it. Start it later with `agent6 resume`.",
    )
    _add_driver_flags(fork_p)
    common._add_config_flag(fork_p)
    fork_p.add_argument(
        "--tui",
        action="store_true",
        help="Show the forked session in the full-screen terminal interface.",
    )
    common._add_budget_flags(fork_p)
    # A fork without --no-run continues a run, so it carries the same sandbox overrides.
    common._add_sandbox_flags(fork_p)

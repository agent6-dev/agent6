# SPDX-License-Identifier: Apache-2.0
"""Dispatch run, plan, ask, resume and fork commands."""

from __future__ import annotations

import argparse
import contextlib
import pathlib
import sys

from agent6 import errors, grammar, paths
from agent6.ui.cli import common
from agent6.viewmodel.session import status as session_status


def plan_title(plan_md: str, max_chars: int | None = 80) -> str:
    """Return the plan's first line, without its Plan prefix, with a mark when clipped."""
    title = "(untitled plan)"
    for raw in plan_md.splitlines():
        line = raw.strip().lstrip("#").lstrip("-*").strip()
        if line:
            title = line
            break
    if title.lower().startswith("plan:"):
        title = title[len("plan:") :].strip() or title
    return session_status.task_snippet(title, max_chars=max_chars)


def from_plan_task(plan_md: str, session_id: str) -> str:
    """Return the task for `run --from <plan>`, the plan's title first so listings show it."""
    title = plan_title(plan_md, max_chars=None)
    return f'Execute the prepared plan: {title}\n\n<plan id="{session_id}">\n{plan_md}\n</plan>'


def unanswered_questions(plan_md: str) -> list[str]:
    """Return the plan's `**Q:**` lines that no answer text follows, in order.

    An answer is text on the question's `**A:**` line or on the line under a blank one.

    Args:
        plan_md: The plan's markdown; its lines may be indented or quoted with `>`.

    Returns:
        Each question's text after its `**Q:**` marker; empty when none is unanswered.
    """
    unanswered: list[str] = []
    pending: str | None = None
    answer_line_open = False
    for line in plan_md.splitlines():
        text = line.lstrip().lstrip(">").strip()
        if text.startswith("**Q:**"):
            if pending is not None:
                unanswered.append(pending)
            pending, answer_line_open = text.removeprefix("**Q:**").strip(), False
        elif pending is not None and text.startswith("**A:**"):
            if text.removeprefix("**A:**").strip():
                pending = None
            answer_line_open = True
        elif pending is not None and answer_line_open:
            if text and not text.startswith("#"):
                pending = None
            answer_line_open = False
    if pending is not None:
        unanswered.append(pending)
    return unanswered


def warn_unanswered_questions(plan_md: str, session_id: str) -> None:
    """Print one warning naming the plan's unanswered open questions, when it has any.

    Args:
        plan_md: The plan's markdown.
        session_id: The plan's id, named in the warning and its `agent6 plan edit` hint.
    """
    questions = unanswered_questions(plan_md)
    if not questions:
        return
    named = "; ".join(f'"{q[:120]}"' for q in questions)
    print(
        f"[agent6] WARNING: plan {session_id} has"
        f" {grammar.plural(len(questions), 'unanswered open question')}: {named}. The run decides"
        f" {'it' if len(questions) == 1 else 'them'} itself; to answer first, stop the run,"
        f" fill the blank **A:** lines with `agent6 plan edit {session_id}`, and run the plan"
        " again.",
        file=sys.stderr,
    )


def plan_text_for_run(plan_path: pathlib.Path, session_id: str) -> str | None:
    """Return a plan's non-empty markdown, or None after naming the unusable plan."""
    if not plan_path.is_file():
        from agent6.ui.cli import plan_watch  # the dispatcher's lazy import

        common.error(
            f"plan {session_id!r} has not written its plan.md yet;"
            f" {plan_watch._plan_next(session_id)}"
        )
        return None
    plan_md = errors.read_operator_file(plan_path)
    if not plan_md.strip():
        common.error(f"plan {session_id!r} has an empty plan.md")
        return None
    return plan_md


def clear_blank_task(args: argparse.Namespace) -> None:
    """Make a task of white space only the empty task; one with words keeps its own spaces."""
    if not args.task.strip():
        args.task = ""


def dispatch_run(args: argparse.Namespace) -> int:
    """Return the exit code, routing a first-prompt `/parallel` through `--parallel`."""
    from agent6 import directive

    clear_blank_task(args)
    if args.task and not getattr(args, "parallel", ""):
        try:
            segments = directive.parse_directive(args.task)
            if segments is not None:
                # The message's children count against one request's limit, before any run.
                directive.parse_specs([seg.spec for seg in segments])
        except directive.DirectiveError as exc:
            common.error(str(exc))
            return 2
        if segments is not None:
            from agent6.app.parallel import launch

            if (refusal := launch.parallel_message_refusal(pathlib.Path.cwd())) is not None:
                common.refuse(refusal)
                return 2
            codes = [
                dispatch_run_task(
                    argparse.Namespace(
                        **(vars(args) | {"task": seg.task, "parallel": seg.spec or "1"})
                    )
                )
                for seg in segments
            ]
            return next((code for code in codes if code), 0)
    return dispatch_run_task(args)


def dispatch_run_task(args: argparse.Namespace) -> int:  # noqa: PLR0911, PLR0912
    """Return the exit code of `agent6 run`: the task, a plan to execute, or the REPL."""
    from agent6.app.session import setup as session_setup
    from agent6.ui.cli import plan_watch, run, session_prompt

    if args.interactive and args.tui:
        common.error("-i cannot combine with --tui (the REPL and the TUI both want the terminal).")
        return 2
    if args.interactive and not session_prompt.prompting_is_possible():
        # Without a terminal the REPL's first read would end the run mid-task.
        common.error("-i needs a TTY in the foreground process group; drop -i for a headless run.")
        return 2
    parallel = getattr(args, "parallel", "")
    if parallel and args.standing:
        common.error(
            "--parallel cannot combine with --standing (the children take no standing goal)."
        )
        return 2
    if parallel and args.images:
        common.error("--parallel cannot combine with --image (the children take no image).")
        return 2
    if args.images and not args.task:
        common.error('--image needs a task to send the image with: agent6 run "TASK" --image PATH')
        return 2
    seed_from, source_session_id, plan_task = getattr(args, "seed_from", ""), "", ""
    if not args.task and seed_from:
        # A plan id alone runs that plan; seeding the same text again would double it.
        from agent6.sessions import id

        try:
            layout = common.resolve_session_layout(pathlib.Path.cwd(), seed_from, allow_husk=True)
        except id.SessionIdError as exc:
            common.error(f"{exc}")
            return 2
        if layout.subdir != "plans":
            common.error(
                "'run' needs a task; --from ID seeds one, and a plan id alone runs that plan."
            )
            return 2
        plan_md = plan_text_for_run(layout.session_dir / "plan.md", layout.session_id)
        if plan_md is None:
            return 2
        warn_unanswered_questions(plan_md, layout.session_id)
        plan_task = from_plan_task(plan_md, layout.session_id)
        seed_from, source_session_id = "", layout.session_id
    elif not args.task:
        # No task: the most recent plan, confirmed at a TTY, refused in a script.
        last_plan = plan_watch._most_recent_plan_session_id(common._plans_dir(pathlib.Path.cwd()))
        if last_plan is None:
            common.error(
                "'run' needs a task and there is no saved plan. Start with"
                ' `agent6 run "TASK"`, or create one with `agent6 plan "TASK"`.'
            )
            return 2
        plan_md = plan_text_for_run(
            common._plans_dir(pathlib.Path.cwd()) / last_plan / "plan.md", last_plan
        )
        if plan_md is None:
            return 2
        title = plan_title(plan_md)
        if not sys.stdin.isatty():
            common.error(
                f"'run' needs a task. Most recent plan is {last_plan}"
                f" ({title}); execute it with: agent6 run --from {last_plan}"
            )
            return 2
        print(f"[agent6] No task given. Most recent plan: {last_plan}  ({title})")
        warn_unanswered_questions(plan_md, last_plan)
        answer = common.prompt_choice(
            "Execute it now? [Y/n]: ", read=common.safe_input, default="yes"
        )
        if answer != "yes":  # the end of input declines
            print(f"Aborted. Run it later: agent6 run --from {last_plan}")
            return 0
        plan_task, source_session_id = from_plan_task(plan_md, last_plan), last_plan
    session_id = minted_session_id(args.session_id, "run")
    rc = run._cmd_run(
        args.config,
        args.task,
        session_id=session_id,
        context=plan_task,
        operator_task=args.task or plan_task.split("\n", 1)[0],
        interactive=args.interactive,
        tui=args.tui,
        seed_from=seed_from,
        source_session_id=source_session_id,
        skills=tuple(args.skill),
        budget_overrides=session_setup.BudgetOverrides.from_args(args),
        sandbox_overrides=session_setup.SandboxOverrides.from_args(args),
        preset=getattr(args, "preset", ""),
        parallel_spec=getattr(args, "parallel", ""),
        worktree=getattr(args, "worktree", False),
        metric=getattr(args, "metric", None),
        standing_goal=getattr(args, "standing", ""),
        pins=tuple(args.pins),
        model=getattr(args, "model", ""),
        effort=getattr(args, "effort", None),
        images=args.images,
        git_init=getattr(args, "git_init", False),
    )
    # The TUI owns its screen: no prompt follows it.
    if args.tui:
        return rc
    return prompt_for_the_next_input(args, rc, session_id)


def minted_session_id(explicit: str, mode: str) -> str:
    """Return this invocation's session id, minted before the run when the operator named none.

    The end-of-session prompt then offers the session this invocation created, not
    the repo's newest. Minting reserves nothing on disk.

    Args:
        explicit: The `--session-id` value; "" mints one.
        mode: The session's mode, `run` or `plan`; a failed mint names its bucket.

    Returns:
        The named id, else a fresh one no bucket holds.
    """
    from agent6 import kinds
    from agent6.sessions import id

    if explicit:
        return explicit
    return id.unused_session_id(paths.state_dir(pathlib.Path.cwd()), kinds.session_bucket(mode))


def prompt_for_the_next_input(  # noqa: PLR0911
    args: argparse.Namespace, rc: int, session_id: str
) -> int:
    """Ask for the next input instead of ending, when someone is there to type.

    A run and a plan end this way, fresh, resumed or forked; an ask stays a one-shot. Every
    follow-up runs under this invocation's budget and sandbox flags.

    Args:
        args: The parsed command line.
        rc: The execution's exit code.
        session_id: This invocation's session.

    Returns:
        The last execution's exit code.
    """
    if rc == 2:
        return rc

    from agent6.app.session import setup as session_setup
    from agent6.sessions import id
    from agent6.sessions import manifest as sessions_manifest
    from agent6.ui.cli import session_prompt

    if not session_prompt.prompting_is_possible():
        return rc
    try:
        layout = common.resolve_or_newest_layout(pathlib.Path.cwd(), session_id)
    except id.SessionIdError:
        # A refused run discarded its husk, so there is no session to continue.
        return rc
    if layout is None or not layout.session_dir.is_dir():
        return rc
    # A parked start never ran; its next step is the resume line already printed.
    with contextlib.suppress(sessions_manifest.ManifestError):
        manifest = sessions_manifest.read_manifest(layout.session_dir)
        if manifest.parked is not None or manifest.mode == "ask":
            return rc
    if not session_prompt.follow_up_on_offer(layout.session_dir):
        return rc
    return session_prompt.end_of_session_prompt(
        rc=rc,
        session_id=layout.session_id,
        session_dir=layout.session_dir,
        config_paths=args.config,
        budget_overrides=session_setup.BudgetOverrides.from_args(args),
        sandbox_overrides=session_setup.SandboxOverrides.from_args(args),
    )


def names_an_existing_plan(cwd: pathlib.Path, task: str) -> bool:
    """Return whether the task is exactly the id of a plan in this repository.

    A task that cannot be a directory name is none: a separator, or a name past the
    filesystem's limit, which the lookup reports as an OSError.

    Args:
        cwd: The checkout.
        task: The `agent6 plan` task, stripped.

    Returns:
        True when the task is a plan's id.
    """
    from agent6.sessions import id
    from agent6.sessions import layout as sessions_layout

    if not sessions_layout.is_safe_session_id(task):
        return False
    try:
        return id.session_id_bucket(paths.state_dir(cwd), task) == "plans"
    except OSError:
        return False


def dispatch_plan(args: argparse.Namespace) -> int:
    """Return the exit code of `agent6 plan` or its show and edit verbs."""
    from agent6.app.session import setup as session_setup
    from agent6.ui.cli import (
        plan_watch,
        run,
    )

    if args.plan_command == "show":
        return plan_watch._cmd_plan_show(args.session_id)
    if args.plan_command == "edit":
        return plan_watch._cmd_plan_edit(args.session_id)
    clear_blank_task(args)
    if not args.task:
        common.error("'plan' needs a task argument (or `plan show/edit ID`).")
        return 2
    if names_an_existing_plan(pathlib.Path.cwd(), args.task.strip()):
        # `plan run ID` reads as "run this plan"; the verb for that is `run --from`.
        common.error(
            f"{args.task.strip()!r} names an existing plan. Execute it with:\n"
            f"    agent6 run --from {args.task.strip()}"
        )
        return 2
    session_id = minted_session_id(args.session_id, "plan")
    rc = run._cmd_run(
        args.config,
        args.task,
        session_id=session_id,
        mode="plan",
        tui=args.tui,
        budget_overrides=session_setup.BudgetOverrides.from_args(args),
        sandbox_overrides=session_setup.SandboxOverrides.from_args(args),
        preset=getattr(args, "preset", ""),
        model=getattr(args, "model", ""),
        effort=getattr(args, "effort", None),
        images=args.images,
        git_init=getattr(args, "git_init", False),
    )
    # The TUI owns its screen; it does not prompt.
    if args.tui:
        return rc
    return prompt_for_the_next_input(args, rc, session_id)


def dispatch_ask(args: argparse.Namespace) -> int:
    """Return the exit code of `agent6 ask`, one-shot or at the `ask>` prompt."""
    from agent6.app.session import setup as session_setup
    from agent6.ui.cli import ask, run, session_prompt

    if args.interactive and not session_prompt.prompting_is_possible():
        common.error("-i needs a TTY in the foreground process group; drop -i for a one-shot ask.")
        return 2
    clear_blank_task(args)
    # A REPL with -i, or with no question at an interactive foreground stdin; an image alone
    # is a question.
    asked = bool(args.task or args.images)
    repl = args.interactive or (not asked and session_prompt.prompting_is_possible())
    if not asked and not repl:
        common.error(
            "'ask' needs a question (in quotes), or -i for a conversation on a foreground terminal."
        )
        return 2
    prefix: list[str] = []
    source_session_id = ""
    if args.ask_session_latest or args.ask_session:
        seed = ask.build_session_seed(
            pathlib.Path.cwd(), args.ask_session, latest=args.ask_session_latest
        )
        if seed is None:
            return 2
        prefix.append(seed.text)
        source_session_id = seed.source_session_id
    if args.ask_files:
        seeds = ask.seed_files(pathlib.Path.cwd(), args.ask_files)
        if seeds is None:
            return 2
        if seeds:
            prefix.append(seeds)
    if repl:
        return session_prompt.ask_prompt(
            args.config,
            args.task if asked else None,
            session_id=args.session_id,
            context="\n\n".join(prefix),
            source_session_id=source_session_id,
            budget_overrides=session_setup.BudgetOverrides.from_args(args),
            sandbox_overrides=session_setup.SandboxOverrides.from_args(args),
            preset=getattr(args, "preset", ""),
            model=getattr(args, "model", ""),
            effort=getattr(args, "effort", None),
            images=args.images,
        )
    return run._cmd_run(
        args.config,
        args.task,
        mode="ask",
        session_id=args.session_id,
        context="\n\n".join(prefix),
        operator_task=args.task,
        source_session_id=source_session_id,
        budget_overrides=session_setup.BudgetOverrides.from_args(args),
        sandbox_overrides=session_setup.SandboxOverrides.from_args(args),
        preset=getattr(args, "preset", ""),
        model=getattr(args, "model", ""),
        effort=getattr(args, "effort", None),
        images=args.images,
    )


def dispatch_resume(args: argparse.Namespace) -> int:
    """Return the exit code of `agent6 resume`, on the named session or the newest resumable one."""
    from agent6.app import resume_record
    from agent6.app.session import setup as session_setup
    from agent6.sessions import id
    from agent6.ui.cli import resume as cli_resume
    from agent6.ui.cli import session_prompt
    from agent6.viewmodel import listing

    if getattr(args, "interactive", False) and args.tui:
        common.error("-i cannot combine with --tui (the REPL and the TUI both want the terminal).")
        return 2
    if getattr(args, "interactive", False) and not session_prompt.prompting_is_possible():
        common.error(
            "-i needs a TTY in the foreground process group; drop -i for a headless resume."
        )
        return 2
    session_id = args.session_id
    state = paths.state_dir(pathlib.Path.cwd())
    if session_id:
        with contextlib.suppress(id.SessionIdError):
            session_id = id.resolve_session(state, session_id).session_id
    else:
        # Every resumable bucket, so a plan or an ask is found too.
        latest = listing.newest_session_dir(resume_record.resumable_bucket_dirs(state))
        if latest is None:
            # An empty state dir is not a fault.
            print(
                'nothing to resume yet. Start a session with `agent6 run "<task>"`.',
                file=sys.stderr,
            )
            return 2
        session_id = latest.name
        common.note(f"resuming most recent session: {session_id}")
    rc = cli_resume._cmd_resume(
        args.config,
        session_id,
        force=args.force,
        tui=args.tui,
        budget_overrides=session_setup.BudgetOverrides.from_args(args),
        sandbox_overrides=session_setup.SandboxOverrides.from_args(args),
        preset=getattr(args, "preset", ""),
        steer=args.steer,
        interactive=getattr(args, "interactive", False),
        model=getattr(args, "model", ""),
        effort=getattr(args, "effort", None),
        merge_from=getattr(args, "merge_from", ""),
    )
    # A resumed execution ends the way a fresh one does; the TUI owns its screen.
    return rc if args.tui else prompt_for_the_next_input(args, rc, session_id)


def dispatch_fork(args: argparse.Namespace) -> int:
    """Return the exit code of `agent6 fork`."""
    from agent6.app.session import setup as session_setup
    from agent6.ui.cli import fork

    # A fork keeps its source's mode, not read yet; an unused id is unused in every bucket.
    session_id = minted_session_id(args.new_session_id, "run")
    rc = fork._cmd_fork(
        args.config,
        args.session_id,
        at_turn=args.at_turn,
        new_session_id=session_id,
        no_run=args.no_run,
        tui=args.tui,
        budget_overrides=session_setup.BudgetOverrides.from_args(args),
        sandbox_overrides=session_setup.SandboxOverrides.from_args(args),
        steer=args.steer,
        model=args.model,
        effort=args.effort,
    )
    # The TUI owns its screen, and `--no-run` ran nothing to follow up on.
    return rc if args.tui or args.no_run else prompt_for_the_next_input(args, rc, session_id)

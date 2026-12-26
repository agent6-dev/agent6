# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""The terminal's prompts between executions: the next input after a session, and `ask>`."""

from __future__ import annotations

import os
import pathlib
import sys
from collections.abc import Callable, Sequence

from agent6 import budget, budget_summary, directive, errors, kinds, paths
from agent6.app.session import setup as session_setup
from agent6.sessions import id, layout
from agent6.ui.cli import common, resume, run, steer_tty
from agent6.viewmodel import listing
from agent6.viewmodel.session import log as session_log
from agent6.viewmodel.session import status as session_status

# Free text is the next execution's operator instruction, as `--steer` carries it.
_NEXT_PROMPT = "next (/exit to finish): "
EXIT_COMMAND = "/exit"


def prompting_is_possible() -> bool:
    """Return whether an attended terminal has this process in the foreground.

    A tty is not enough: `agent6 run ... &` keeps one on stdin, and a read from a
    background process group raises SIGTTIN, suspending the job instead of finishing
    it. The foreground check also covers a tty with nobody at it (`docker run -t`).

    Returns:
        True when stdin is a terminal with this process in the foreground.
    """
    if not sys.stdin.isatty():
        return False
    try:
        return os.tcgetpgrp(sys.stdin.fileno()) == os.getpgrp()
    except OSError:
        return False


def follow_up_on_offer(session_dir: pathlib.Path) -> bool:
    """Return whether the run can take a follow-up execution from here.

    Args:
        session_dir: The session dir, whose log says whether and why the execution ended.

    Returns:
        False after a detach (the run goes on in the background, or its resume was refused), an
        `/undo` (the fork it named is the continuation), an `/exit` (asking again would reopen
        what the operator closed) or an end no resume can continue; each printed its own line.
    """
    scan = session_log.scan_session_log(session_dir / layout.LOGS_NAME)
    ended = scan.finished and scan.stop_reason not in ("detached", "steer_exit", "undone")
    return ended and not listing.resume_blocker(session_dir)


def end_of_session_prompt(
    *,
    rc: int,
    session_id: str,
    session_dir: pathlib.Path | None = None,
    ask: Callable[[str], str],
    config_paths: tuple[pathlib.Path, ...] = (),
    budget_overrides: session_setup.BudgetOverrides | None = None,
    sandbox_overrides: session_setup.SandboxOverrides | None = None,
) -> int:
    """Keep the session going from the terminal until `/exit`.

    Each answer runs one resume execution carrying that text as the operator's
    instruction, under the invocation's own overrides and the session's recorded role and
    model. `/exit` or EOF prints the line that picks the session back up; nothing is sealed.

    Args:
        rc: The exit code of the execution that just ended.
        session_id: The session.
        session_dir: The session dir; when given, `follow_up_on_offer` decides whether to ask.
        ask: Reads one answer for a prompt.
        config_paths: The invocation's `--config`.
        budget_overrides: The invocation's budget flags.
        sandbox_overrides: The invocation's sandbox flags.

    Returns:
        The last execution's exit code. A refusal (exit 2) ends the asking; a failure or a
        declined `/undo` does not.
    """
    while True:
        try:
            answer = ask(_NEXT_PROMPT).strip()
        except (EOFError, KeyboardInterrupt):
            answer = EXIT_COMMAND
        if answer == EXIT_COMMAND:
            print(f"\nresume with:  agent6 resume {session_id}")
            return rc
        if not answer:
            continue
        if (problem := common.steer_problem(answer, "next")) is not None:
            print(f"[agent6] {problem}", file=sys.stderr)
            continue
        if answer.startswith("/") and len(answer.split()) == 1 and answer != "/undo":
            # A lone slash word is a composer command or a typo; sent, it would cost a model call.
            print(
                f"[agent6] {answer!r} is not sent as a task: this prompt takes a"
                " follow-up instruction (a new execution), /undo, or /exit; slash"
                " commands work in the pause menu and the TUI/web composers.",
                file=sys.stderr,
            )
            continue
        try:
            code = resume._cmd_resume(
                config_paths,
                session_id,
                force=False,
                from_next_prompt=True,
                steer=answer,
                budget_overrides=budget_overrides,
                sandbox_overrides=sandbox_overrides,
            )
        except KeyboardInterrupt:
            # Ctrl-C outside the loop leaves as an exception.
            code = session_status.EXIT_OPERATOR_STOP
        if code == 2 and answer == "/undo":
            continue  # declined: nothing ran, so the session waits as before
        rc = code
        if rc == 2:
            return rc
        if session_dir is not None and not follow_up_on_offer(session_dir):
            return rc


def _read_question() -> str | None:
    """Return the next line typed at `ask>` that is not blank, or None at its end."""
    try:
        while True:
            with steer_tty.idle_prompt_sigint():
                if typed := input("\nask> ").strip():
                    return typed
    except (EOFError, KeyboardInterrupt):
        print(file=sys.stderr)
        return None


def ask_prompt(
    config_paths: tuple[pathlib.Path, ...],
    question: str | None,
    *,
    session_id: str = "",
    context: str = "",
    source_session_id: str = "",
    budget_overrides: session_setup.BudgetOverrides | None = None,
    sandbox_overrides: session_setup.SandboxOverrides | None = None,
    preset: str = "",
    model: str = "",
    effort: kinds.EffortSetting | None = None,
    images: Sequence[pathlib.Path] = (),
) -> int:
    """Answer questions at the `ask>` prompt until `/exit`, each question one execution.

    The first question starts a session, and each later one resumes it with the question as
    its steer, under the invocation's own overrides. A session `/undo` took back is resumed as
    its fork. The prompt stays after every end and every refusal.

    Args:
        config_paths: The invocation's `--config`.
        question: The command line's question, asked first; None when it carried none.
        session_id: The `--session-id` of the first session; "" allocates one.
        context: Text the first session's question follows: a seeded session, `--file` contents.
        source_session_id: The session `--from` seeded the first session from, or "".
        budget_overrides: The invocation's budget flags.
        sandbox_overrides: The invocation's sandbox flags.
        preset: The invocation's `--preset`.
        model: The invocation's `--model`, which each session that a question starts keeps.
        effort: The invocation's `--effort`, likewise.
        images: The `--image` files, sent with the first session's question.

    Returns:
        The last question's exit code; 0 when none was asked.
    """
    rows = directive.commands_for("ask -i")
    # These act on the session a first question starts.
    later = [c.name for c in rows if "resume" in c.accepts and "plan/ask" not in c.accepts]
    commands = " ".join(c.name for c in rows if c.name not in later)
    common.note(
        f"ask REPL: type a question, or {commands} (Ctrl-D exits)."
        f" A follow-up also takes {' and '.join(later)}."
    )
    state = paths.state_dir(pathlib.Path.cwd())
    bucket = kinds.session_bucket("ask")
    rc = 0
    resumes = ""  # the session a follow-up resumes; "" until a start leaves a snapshot
    named = layout.SessionLayout(state, session_id, subdir=bucket).manifest_path
    taken = named.exists()  # by an earlier command: each start under the id is refused
    cost = ["[agent6] no question has run yet."]  # what /cost prints: the latest summary

    def keep_summary(tracker: budget.BudgetTracker) -> None:
        cost[0] = budget_summary.format_summary(tracker)

    while True:
        # An image alone is a first question: its text is "".
        asked, question = _read_question() if question is None else question, None
        if asked in (None, "/quit", "/q", "/exit"):
            return rc
        if asked == "/cost":
            print(cost[0], file=sys.stderr)
            continue
        if asked == "/reset":
            resumes = ""
            common.note("the next question starts a new session.")
            continue
        try:
            if not resumes:
                if not taken and named.exists():
                    session_id = ""  # the start under it died before it ran, and left its record
                started = session_id or id.unused_session_id(state, bucket)
                session_dir = layout.SessionLayout(state, started, subdir=bucket).session_dir
                snapshot = session_dir / "loop_state.json"
                new = not snapshot.exists()
                rc = run._cmd_run(
                    config_paths,
                    asked,
                    mode="ask",
                    session_id=started,
                    context=context,
                    interactive=True,
                    source_session_id=source_session_id,
                    budget_overrides=budget_overrides,
                    sandbox_overrides=sandbox_overrides,
                    preset=preset,
                    model=model,
                    effort=effort,
                    images=images,
                    budget_settled=keep_summary,
                )
                # A follow-up resumes from the snapshot this start wrote; without one nothing ran.
                if new and snapshot.is_file():
                    # This session took the command line's id, context and images.
                    resumes, session_id, context, source_session_id = started, "", "", ""
                    images = ()
            elif (problem := common.steer_problem(asked, "ask -i")) is not None:
                common.error(problem)
                rc = 2
            else:
                while fork := session_log.scan_session_log(
                    layout.SessionLayout(state, resumes, subdir=bucket).logs_path
                ).undone_to:
                    resumes = fork
                rc = resume._cmd_resume(
                    config_paths,
                    resumes,
                    force=False,
                    from_next_prompt=True,
                    steer=asked,
                    interactive=True,
                    budget_overrides=budget_overrides,
                    sandbox_overrides=sandbox_overrides,
                    budget_settled=keep_summary,
                )
        except errors.OperatorError as exc:
            # Printed as `entry.run_guarded` prints it, which ends any other command at exit 2.
            common.error(str(exc))
            rc = 2

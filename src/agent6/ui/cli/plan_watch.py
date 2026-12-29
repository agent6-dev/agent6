# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""`agent6 plan` and `agent6 attach`, and the run-id resolution they share."""

from __future__ import annotations

import contextlib
import dataclasses
import json
import os
import pathlib
import subprocess
import sys

from agent6 import errors, json_shape, paths
from agent6.sessions import (
    id,
    ipc,
    ipc_approvals,
    ipc_questions,
    journal_operator,
    journal_types,
    process,
)
from agent6.sessions import layout as sessions_layout
from agent6.tools import schema
from agent6.ui import keymap, notify
from agent6.ui.cli import answer_cmd, common, console_render, interact, live, sessions_children
from agent6.viewmodel import events, format, listing, merges, policy, tail
from agent6.viewmodel.session import log as session_log
from agent6.viewmodel.session import status as session_status


def _plan_next(session_id: str) -> str:
    """Return what to do with a plan that has not written its page: follow it, or resume it."""
    if listing.session_is_live(common._plans_dir(pathlib.Path.cwd()) / session_id):
        return f"it is still running (`agent6 attach {session_id}` follows it)"
    return f"`agent6 resume {session_id}` continues it"


def _resolve_plan_session_id(session_id: str) -> str | None:
    """Resolve a plan id or prefix under the per-repo state dir.

    Args:
        session_id: The id or prefix, or "" for the newest with a plan.md.

    Returns:
        The id; "" when no plan holds a plan.md yet; None after printing an error.
    """
    if not session_id:
        return _most_recent_plan_session_id(common._plans_dir(pathlib.Path.cwd())) or ""
    state = paths.state_dir(pathlib.Path.cwd())
    try:
        resolved = id.resolve_session(state, session_id, buckets=("plans",)).session_id
    except id.SessionIdError as exc:
        # An existing run or ask is named as such.
        if exc.no_match:
            try:
                other = common.resolve_session_layout(
                    pathlib.Path.cwd(), session_id, allow_husk=True
                )
            except id.SessionIdError as other_exc:
                exc = other_exc
            else:
                common.error(f"{other.session_id} is a session under {other.subdir}/, not a plan")
                return None
        common.error(f"{exc}")
        return None
    return resolved


def _cmd_plan_show(session_id: str) -> int:
    """Print a planning run's plan.md.

    Args:
        session_id: The plan, or "" for the newest.

    Returns:
        The exit code: 0 when printed or when there is no plan.md yet, 2 when the id names no
        plan.
    """
    resolved = _resolve_plan_session_id(session_id)
    if resolved is None:
        return 2
    if not resolved:
        print("no plans yet. Start one with `agent6 plan`.")
        return 0
    page = common._plans_dir(pathlib.Path.cwd()) / resolved / "plan.md"
    if not page.is_file():
        print(f"no plan.md from {resolved} yet; {_plan_next(resolved)}.")
        return 0
    plan = errors.read_operator_file(page)
    sys.stdout.write(plan if plan.endswith("\n") else plan + "\n")
    return 0


def _cmd_plan_edit(session_id: str) -> int:
    """Open a planning run's plan.md in $EDITOR (default: vi).

    The argv is the operator's editor name and the resolved plan path, never LLM input, so
    a direct subprocess is allowed.

    Args:
        session_id: The plan, or "" for the newest.

    Returns:
        The exit code; 1 when the editor fails, 2 when the plan cannot be resolved.
    """
    resolved = _resolve_plan_session_id(session_id)
    if not resolved:
        if resolved is not None:
            common.error("no plans yet (start one with `agent6 plan`).")
        return 2
    plan = common._plans_dir(pathlib.Path.cwd()) / resolved / "plan.md"
    if not plan.is_file():
        common.error(f"{resolved} has not written its plan.md yet; {_plan_next(resolved)}")
        return 2
    argv = common.editor_argv()
    if argv is None:
        return 1
    try:
        result = subprocess.run([*argv, str(plan)], check=False)
    except OSError as exc:
        common.error(f"failed to spawn editor {argv[0]!r}: {exc}")
        return 1
    if result.returncode != 0:
        common.error(f"editor {argv[0]!r} exited {result.returncode}")
        return 1
    return 0


def _most_recent_plan_session_id(plans_dir: pathlib.Path) -> str | None:
    """Return the most recently active plan dir that holds a `plan.md`.

    A bare `agent6 run` offers it for execution.

    Args:
        plans_dir: The per-repo `plans/` bucket.

    Returns:
        The plan's id, or None when no plan holds a `plan.md`.
    """
    if not plans_dir.is_dir():
        return None
    candidates = sorted(
        (p for p in plans_dir.iterdir() if p.is_dir() and (p / "plan.md").is_file()),
        key=listing.session_mtime,
        reverse=True,
    )
    return candidates[0].name if candidates else None


def _cmd_watch(
    session_id: str,
    *,
    tui: bool = False,
    since: int = 0,
    raw: bool = False,
    config_paths: tuple[pathlib.Path, ...] = (),
) -> int:
    """Follow a session directory read-only.

    The default follows the run's conversation, the same render as `agent6 run`; `--raw`
    follows the event log, one line per event; `--tui` opens the full-screen dashboard.

    Args:
        session_id: The session, or "" for the newest.
        tui: Open the dashboard.
        since: Replay this many event lines first; `--raw` only.
        raw: Tail the log lines.
        config_paths: The `--config` files in command-line order, if any.

    Returns:
        The exit code; 2 when the session cannot be resolved or the TUI has no terminal, 3 when
        the TUI cannot load.
    """
    cwd = pathlib.Path.cwd()
    # Every run-style bucket, by id and for the newest, so a bare `attach` after an `ask` finds it.
    try:
        layout = common.resolve_or_newest_layout(cwd, session_id)
    except id.SessionIdError as exc:
        common.error(f"{exc}")
        return 2
    if layout is None:
        common.print_nothing_yet()
        return 2
    target = layout.session_dir
    if not session_id:
        print(f"[agent6] attached to most recent run: {target.name}", file=sys.stderr)
    if not target.is_dir():
        common.error(f"no such session dir: {target}")
        return 2
    if tui:
        return _watch_tui(target, config_paths)
    return _cmd_watch_plain(target, since=since) if raw else _watch_transcript(target)


def _watch_tui(target: pathlib.Path, config_paths: tuple[pathlib.Path, ...]) -> int:
    """Open the full-screen dashboard on a session.

    Args:
        target: The session dir.
        config_paths: The `--config` files in command-line order, if any.

    Returns:
        The exit code; 2 without a terminal, 3 when the TUI cannot load.
    """
    try:
        from agent6.ui.tui import app  # noqa: PLC0415  # textual is optional
    except ImportError as e:
        common.error(f"{e}")
        print(
            "Drop --tui for the conversation view, or pass --raw for the line tail.",
            file=sys.stderr,
        )
        return 3
    if not live.tui_has_terminal():
        common.refuse(
            f"the TUI needs a terminal; `agent6 attach {target.name}` follows the session"
            " without one."
        )
        return 2
    app.run_tui(target, config_paths=config_paths)
    return 0


def _cmd_tui(config_paths: tuple[pathlib.Path, ...] = ()) -> int:
    """Run the TUI hub (`agent6 tui`): browse runs and start new work.

    Loops between the home screen and the run view; opening a run watches it, then returns
    here on close. A quit names the sessions it leaves running.

    Args:
        config_paths: The `--config` files in command-line order, if any.

    Returns:
        The exit code; 2 without a terminal, 3 when textual is not installed.
    """
    try:
        from agent6.ui.tui import (  # noqa: PLC0415  # textual is optional
            app,
            home,
        )
    except ImportError as e:
        common.error(f"{e}")
        print("The TUI needs 'textual' (part of the base install).", file=sys.stderr)
        return 3
    if not live.tui_has_terminal():
        common.refuse(
            "the TUI needs a terminal; `agent6 sessions list` lists the sessions without one."
        )
        return 2
    cwd = pathlib.Path.cwd()
    # Every bucket lookup goes through `bucket_dir`, which appends `sessions/` itself.
    agent6_dir = paths.state_dir(cwd)
    result = app.TuiExit()
    opened: list[pathlib.Path] = []
    while not result.quit_hub:
        # Esc in a run view reopens home, Run this plan… hands the new run back, Ctrl+Q quits.
        chosen = (
            result if result.open_next else home.run_home(agent6_dir, cwd, config_paths, opened)
        )
        if chosen is None or chosen.open_next is None:
            break
        result = app.run_tui(
            chosen.open_next,
            from_hub=True,
            config_paths=config_paths,
            sent=chosen.sent,
            draft=chosen.draft,
            opened=opened,
        )
    app.print_left_running(opened)
    return 0


def format_plain_event(line: str, *, session_start_ts: float | None) -> str:
    """Return one logs.jsonl line as `<elapsed> <type> key=val ...`.

    Args:
        line: The raw line.
        session_start_ts: The earliest event's wall-clock time so far, for the elapsed column.

    Returns:
        The formatted line, or the raw line when it is not a JSON object.
    """
    raw = line.rstrip("\n")
    try:
        obj = json.loads(raw)
    except json.JSONDecodeError:
        return raw
    if not json_shape.is_object(obj):
        return raw
    ts = events.event_epoch(obj.get("ts"))
    event = str(obj.get("event") or obj.get("type") or "?")
    if ts is not None and session_start_ts is not None:
        elapsed = max(0.0, ts - session_start_ts)
        ts_str = f"+{elapsed:7.1f}s"
    else:
        ts_str = "        "
    skip = {"ts", "event", "type", "session_id"}
    pairs: list[str] = []
    for k, v in obj.items():
        if k in skip:
            continue
        if isinstance(v, str):
            shown = v if len(v) <= 80 else v[:77] + "..."
            pairs.append(f"{k}={shown!r}")
        elif isinstance(v, (int, float, bool)) or v is None:
            pairs.append(f"{k}={v}")
        else:
            blob = json.dumps(v, default=str)
            shown = blob if len(blob) <= 80 else blob[:77] + "..."
            pairs.append(f"{k}={shown}")
    return f"{ts_str} {event:30s} {' '.join(pairs)}"


def _choices(event: dict[str, object]) -> tuple[keymap.Answer, ...]:
    """Return the rows an `approval.prompt` offers.

    Args:
        event: The journaled prompt event.

    Returns:
        The rows for its `answers`, labelled for its scope.
    """
    prompt = events.parse_event(event)
    if not isinstance(prompt, journal_operator.ApprovalPrompt):
        return keymap.YES_NO
    return keymap.offered(prompt.answers, host=ipc_approvals.is_host_scope(prompt.scope))


_RUN_ENDED = "the execution ended before this prompt was answered"


@dataclasses.dataclass(slots=True)
class _PromptWatch:
    """The journal read that says when a prompt attach is asking takes no answer any more.

    Attributes:
        session_dir: The session directory.
        answer: The type and id of the event that answers the prompt.
        read_to: The journal offset read so far. It starts past the prompt.
        closed_by: Why the prompt is closed, in the operator's words; "" while it is open.
    """

    session_dir: pathlib.Path
    answer: tuple[str, str]
    read_to: int
    closed_by: str = ""

    def _heard(self, end: int) -> None:
        self.read_to = end

    def closed(self) -> bool:
        """Return whether the prompt is closed: answered, its execution over, or its worker gone.

        The journal is the one durable record of an answer: the worker deletes the answer
        file as it reads it.

        Returns:
            True once closed; `closed_by` then says why.
        """
        if self.closed_by:
            return True
        # Liveness first: a worker that answers and exits between the two reads shows its answer.
        alive = process.worker_is_alive(self.session_dir)
        for event in tail.tail_events(
            self.session_dir / sessions_layout.LOGS_NAME,
            follow=False,
            start_at=self.read_to,
            on_position=self._heard,
        ):
            etype = str(event.get("type", ""))
            if (etype, str(event.get("id", ""))) == self.answer:
                source = event.get("source")
                if event.get("answered_by") == ipc_questions.PARENT:
                    self.closed_by = ipc_questions.ANSWERED_BY_PARENT
                else:
                    named = f" (source: {source})" if source else ""
                    self.closed_by = ipc.ANSWERED_ELSEWHERE + named
                return True
            if etype == "session.stop" or etype in journal_types.SESSION_START_EVENTS:
                self.closed_by = _RUN_ENDED
                return True
        if not alive:
            self.closed_by = _RUN_ENDED
        return not alive


class _CliFrontEnd:
    """The answering front-end an interactive `agent6 attach` becomes.

    When the streamed log surfaces an unanswered `run_command` approval or `ask_user`
    question, it prompts on the controlling terminal with the CLI prompts a foreground run
    uses and writes the answer back over the file bridge. The caller registers a
    `frontends/` claim, so the worker's approver bridges here: a live front-end wins over
    the detach away-mode. The log replays from the start on attach, so the answered and
    handled id sets gate re-prompting. Without a terminal it answers nothing: each such
    prompt prints with the command that answers it.
    """

    def __init__(
        self, session_dir: pathlib.Path, view: console_render.ConsoleView, *, terminal: bool = True
    ) -> None:
        """Bind the session dir and the console view; nothing is prompted yet."""
        self._session_dir = session_dir
        self._view = view
        self.terminal = terminal
        self._activity = notify.watch(session_dir) if terminal else None
        self._answered: set[str] = set()
        self._handled: set[str] = set()
        # How many events the pre-scan decided; the append-only log hands them to `react` first.
        self._replayed: int = 0
        # The journal offset read so far; what closes the prompt in hand lies past it.
        self._read_to: int = 0

    def heard(self, end: int) -> None:
        """Take the journal offset the next event ends at, as `tail_events` reports it."""
        self._read_to = end

    def open_prompts_at_attach(self, events_path: pathlib.Path) -> list[dict[str, object]]:
        """Pre-scan the existing log and return the prompts open right now.

        Seeds the answered set, so a run already waiting at an approval when you attach is
        handled at once.

        Args:
            events_path: The run's logs.jsonl.

        Returns:
            The prompt events emitted but not answered.
        """
        open_prompts: dict[str, dict[str, object]] = {}
        scanned = 0
        for ev in tail.tail_events(events_path, follow=False, on_position=self.heard):
            if self._activity is not None:
                self._activity.fold(ev)
            scanned += 1
            etype = str(ev.get("type", ""))
            pid = str(ev.get("id", ""))
            if etype in journal_types.SESSION_START_EVENTS:
                # A prompt from an earlier execution pauses nothing; `agent6 answer` takes it.
                open_prompts.clear()
            if etype == "approval.prompt":
                # One approval is asked at a time: an open one died with its execution.
                open_prompts = {k: p for k, p in open_prompts.items() if p.get("type") != etype}
            if etype in ("approval.prompt", "question.prompt") and not _queued(ev):
                open_prompts[pid] = ev
            elif etype in ("approval.answer", "question.answer"):
                self._answered.add(pid)
                open_prompts.pop(pid, None)
        self._replayed = scanned
        if self._activity is not None:
            self._activity.publish()
        return list(open_prompts.values())

    def handle(self, event: dict[str, object]) -> None:
        """Prompt on the terminal for an open prompt event and write the answer over the bridge.

        The spinner is paused for the prompt, and the id is marked handled so the follow-loop
        replay does not re-ask it. An approval's journaled `answers` ride along: the prompt
        offers those and no others. A prompt that closes while it waits is dropped with one
        line and no answer written. Without a terminal the prompt prints and nothing waits.

        Args:
            event: The `approval.prompt` or `question.prompt` event.
        """
        if not self.terminal:
            self._view.notice(answer_cmd.prompt_text(self._session_dir, event))
            return
        prompt_id = str(event.get("id", ""))
        asked = events.parse_event(event)
        approval = asked if isinstance(asked, journal_operator.ApprovalPrompt) else None
        watch = _PromptWatch(
            self._session_dir,
            ("approval.answer" if approval else "question.answer", prompt_id),
            self._read_to,
        )
        if approval:
            with self._view.pause():
                answer = interact.default_stdin_approver(
                    approval.prompt,
                    _choices(event),
                    policy_line=policy.approval_line(
                        session_log.current_target(self._session_dir / sessions_layout.LOGS_NAME),
                        approval.scope,
                        approval.prompt,
                        approval.sandbox,
                    ),
                    until=watch.closed,
                )
            if not watch.closed() and not ipc_approvals.write_answer(
                self._session_dir, prompt_id, answer or "no"
            ):
                watch.closed_by = ipc.ANSWERED_ELSEWHERE
        else:
            raw = event.get("questions")
            questions = tuple(
                schema.UserQuestion(question=q.question, options=q.options)
                for q in events.question_rows(raw if json_shape.is_array(raw) else [])
            )
            with self._view.pause():
                answers = interact.default_stdin_questioner(
                    questions,
                    until=watch.closed,
                    session_dir=self._session_dir,
                    question_id=prompt_id,
                )
            if answers is None and not watch.closed():
                # Left early: nothing is sent, and the set stays pending with its draft.
                drafted = ipc_questions.read_question_draft(
                    self._session_dir, prompt_id, len(questions)
                )
                left = f"[agent6] {prompt_id} left unanswered"
                self._view.notice(
                    left if drafted is None else f"{left}; {ipc_questions.DRAFT_SAVED}"
                )
            elif (
                answers is not None
                and not watch.closed()
                and not ipc_questions.write_question_answers(self._session_dir, prompt_id, answers)
            ):
                watch.closed_by = ipc.ANSWERED_ELSEWHERE
        if watch.closed_by:
            self._view.notice(f"[agent6] {watch.closed_by}")
        self._handled.add(prompt_id)

    def react(self, event: dict[str, object]) -> None:
        """Answer a new unanswered prompt on the live follow; a replayed one is skipped."""
        etype = str(event.get("type", ""))
        pid = str(event.get("id", ""))
        if self._replayed > 0:
            # Inside the pre-scan's window, which decided each prompt: never ask.
            self._replayed -= 1
            return
        if self._activity is not None:
            self._activity(event)
        if etype in ("approval.answer", "question.answer"):
            self._answered.add(pid)
            return
        if pid in self._handled or pid in self._answered:
            return
        if etype in ("approval.prompt", "question.prompt") and not _queued(event):
            self.handle(event)


def _queued(event: dict[str, object]) -> bool:
    """Return whether the prompt is a queued question: the run went on, nothing waits for it."""
    return event.get("type") == "question.prompt" and event.get("wait") is False


def _print_crashed_line(target: pathlib.Path) -> None:
    """Print the crashed-or-killed line for a run no session end settled."""
    print(
        f"[agent6] {target.name}: "
        f"{format.status_label('dead', format.dead_run_note('dead', '')[0])};"
        f" see `agent6 sessions show {target.name}`.",
        file=sys.stderr,
    )


def _render_over_session(target: pathlib.Path, events_path: pathlib.Path, *, finished: bool) -> int:
    """Render the log of a session no worker is driving, then say how it ended.

    Nothing more will be appended and no answer would be read, so there is no front-end and
    no re-asked prompt.

    Args:
        target: The session dir.
        events_path: Its logs.jsonl.
        finished: The run ended cleanly and already said its outcome, so it must not read
            as crashed.

    Returns:
        The exit code, 0.
    """
    view = console_render.ConsoleView(
        sys.stdout, policy=lambda: policy.session_policy(target).line(), session_id=target.name
    )
    try:
        for event in tail.tail_events(events_path, follow=False):
            view.feed(event)
        if not finished:
            # No session.stop settled the call the worker died on.
            view.settle_dead("the execution died")
    finally:
        view.close()
    if not finished:
        _print_crashed_line(target)
        return 1
    return 0


def _install_front_end(target: pathlib.Path, view: console_render.ConsoleView) -> _CliFrontEnd:
    """Attach as the answering front-end on an interactive terminal.

    Args:
        target: The session dir.
        view: The console view the front-end pauses while it prompts.

    Returns:
        The front-end; one that claims nothing and answers nothing when a stream is piped or
        redirected.
    """
    worker = process.read_live_worker_identity(target)
    stop_hint = (
        f"; agent6 stop {target.name} stops it"
        if worker is not None and worker.execution is not None
        else ""
    )
    if not (sys.stdin.isatty() and sys.stdout.isatty()):
        print(f"[agent6] following {target.name}. Ctrl-C exits{stop_hint}.", file=sys.stderr)
        return _CliFrontEnd(target, view, terminal=False)
    front_end = _CliFrontEnd(target, view)
    process.register_frontend(target, os.getpid())
    print(
        f"[agent6] attached to {target.name}. Ctrl-C detaches{stop_hint}. Nothing else typed here"
        f' is read: agent6 steer {target.name} "TEXT" steers it.',
        file=sys.stderr,
    )
    return front_end


def _watch_transcript(target: pathlib.Path) -> int:
    """Follow a run's conversation live and, on a terminal, attach as its front-end.

    Folds `logs.jsonl` through the same `ConsoleView` as `agent6 run`; when the run asks
    for a `run_command` approval or an `ask_user` answer, prompts exactly as the foreground
    run would; without a terminal, prints it with the command that answers it. Renders from
    the start, tails until the run ends, then returns; Ctrl-C exits. A detach emits no
    session end, so a detached run is followed to its end.

    Args:
        target: The session dir.

    Returns:
        The exit code; 1 when the worker died.
    """
    tips = merges.read_branch_tips(pathlib.Path.cwd())
    sessions_children.print_children(sessions_children.read_children(target, tips=tips))
    events_path = target / sessions_layout.LOGS_NAME
    if not events_path.is_file():
        # Not an error: a parked submission, a `fork --no-run` or a launching run has no log yet.
        word, reason = session_status.status_for_session_dir(target, session_status.StatusFacts())
        print(f"{target.name}: {format.status_label(word, reason)}")
        if word == "starting":
            # A live worker mid-preflight is running, not resumable; it has no log to follow yet.
            print("it is starting; run this again in a moment to follow it.")
        else:
            print(f"start it with: agent6 resume {target.name}")
        return 0

    # Liveness as every surface answers it; whether the run ended is a separate fact.
    if not listing.session_is_live(target):
        scan = session_log.scan_session_log(events_path)
        return _render_over_session(target, events_path, finished=scan.finished)

    def worker_dead() -> bool:
        """Return whether the worker is gone, from its pid alone."""
        # Per poll, O(1): once following, the worker pid is the liveness evidence.
        return not process.worker_is_alive(target)

    view = console_render.ConsoleView(
        sys.stdout, policy=lambda: policy.session_policy(target).line(), session_id=target.name
    )
    front_end = _install_front_end(target, view)
    interrupted = False
    try:
        waiting = front_end.open_prompts_at_attach(events_path)
        while front_end.terminal and waiting:
            front_end.handle(waiting.pop(0))
        for event in tail.tail_events(
            events_path,
            follow=True,
            stop_when_finished=True,
            should_stop=worker_dead,
            on_position=front_end.heard,
        ):
            view.feed(event)
            if event in waiting:
                front_end.handle(event)  # printed where the journal asked it, after what led to it
            front_end.react(event)
    except KeyboardInterrupt:
        interrupted = True
        print("\n[agent6] watch: stopped.", file=sys.stderr)
    finally:
        view.close()  # stop the heartbeat thread, clear any spinner line
        # our claim only
        process.unregister_frontend(target, os.getpid())
    if not interrupted and not session_log.scan_session_log(events_path).finished:
        # No session.stop settled the call the worker died on.
        view.settle_dead("the execution died")
        _print_crashed_line(target)
        return 1
    return 0


def _line_is_session_end(raw: bytes | str) -> bool:
    """Return whether a logs.jsonl line is a `session.stop` event, so the follower stops there."""
    text = raw.decode("utf-8", errors="replace") if isinstance(raw, bytes) else raw
    try:
        obj = json.loads(text)
    except (ValueError, TypeError):
        return False
    return json_shape.is_object(obj) and obj.get("type") == "session.stop"


def _cmd_watch_plain(target: pathlib.Path, *, since: int) -> int:
    """Tail `logs.jsonl` line by line with no extra deps.

    Args:
        target: The session dir.
        since: Replay this many lines first.

    Returns:
        0 at `session.stop` or on Ctrl-C, 1 when the worker or the log dies first.
    """
    events_path = target / sessions_layout.LOGS_NAME
    if not events_path.is_file():
        common.error(f"no logs.jsonl in {target}")
        return 2
    try:
        data = events_path.read_bytes()
    except OSError as exc:
        common.error(f"cannot read {events_path}: {exc}")
        return 2
    # The first event is the elapsed-time anchor; a torn first line must not crash the watch.
    session_start_ts: float | None = None
    lines = data.split(b"\n")
    torn = lines.pop()  # the bytes after the last newline: a line still being written
    if lines:
        with contextlib.suppress(UnicodeDecodeError, json.JSONDecodeError):
            obj0 = json.loads(lines[0].decode("utf-8"))
            if json_shape.is_object(obj0):
                session_start_ts = events.event_epoch(obj0.get("ts"))
    print(f"[agent6] tailing {events_path}. Ctrl-C to exit.", file=sys.stderr)
    try:
        for raw in lines[-since:] if since > 0 else []:
            # Piped output must not lose the replay to the block buffer while the run is idle.
            line = raw.decode("utf-8", errors="replace")
            print(format_plain_event(line, session_start_ts=session_start_ts), flush=True)
        if session_log.scan_session_log(events_path).finished:
            if since == 0:
                print("[agent6] session already finished.", file=sys.stderr)
            return 0
        # Follow from the last complete line; a torn tail is read whole once its newline lands.
        for raw in tail.tail_lines(
            events_path,
            start_at=len(data) - len(torn),
            should_stop=lambda: not process.worker_is_alive(target),
        ):
            line = raw.decode("utf-8", errors="replace")
            print(format_plain_event(line, session_start_ts=session_start_ts), flush=True)
            if _line_is_session_end(line):
                return 0  # run ended: stop, like the default follower
    except KeyboardInterrupt:
        print("\n[agent6] watch: stopped.", file=sys.stderr)
        return 0
    # The worker is gone and the journal drained without a session end.
    if events_path.exists():
        _print_crashed_line(target)
    else:
        print(f"[agent6] {events_path} is gone; stopping.", file=sys.stderr)
    return 1

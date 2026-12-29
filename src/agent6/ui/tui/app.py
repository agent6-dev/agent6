# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""The run views' app: `agent6 run`, `agent6 attach --tui` and the hub open it.

`Agent6TUI` is the data plane: a background thread tails the log into the folded
`SessionState`, and the app owns prompt dispatch, run control and the exit code.
`DashboardScreen` and `ConversationScreen` present that state. The app reads the
log stream and writes only the answer files the harness polls (approvals,
questions, steer, the compact request), the contract every front-end shares.
"""

from __future__ import annotations

import contextlib
import dataclasses
import os
import pathlib
import threading
import time
from collections.abc import Iterable, Sequence
from typing import ClassVar, override

from agent6.config import layer_presets
from agent6.viewmodel.session import status as session_status

try:
    import textual
    from textual import app as textual_app
    from textual import binding
    from textual import screen as textual_screen
    from textual import worker as textual_worker
    from textual.css import query
except ImportError as e:  # pragma: no cover - clear runtime message
    raise ImportError(
        "agent6 TUI requires the 'textual' package (part of the base install)."
        " Reinstall agent6, or `pip install textual`."
    ) from e

from agent6 import directive, errors, pack, paths, terminal
from agent6.app import fork, reporter, stop, undo
from agent6.models import choices
from agent6.sessions import ipc, ipc_questions, ipc_steer, journal_types, layout, process, shells
from agent6.sessions import manifest as sessions_manifest
from agent6.ui import directive_actions, keymap, notify, spawn, typed_picks
from agent6.ui.tui import composer, conversation, dashboard, modals, new_work, prompts, theme
from agent6.vcs.git import policy as git_policy
from agent6.vcs.git import ref_read
from agent6.viewmodel import format, listing, merges, policy, tail, transcript, transcript_items
from agent6.viewmodel.session import log as session_log
from agent6.viewmodel.session import records as state_types
from agent6.viewmodel.session import state
from agent6.viewmodel.session import view as state_view

# Events that recompute dir_status at once, not on the ~1s heartbeat: the chip and both
# composer bars route off it, so serving the previous state for a heartbeat lies.
_STATUS_NOW_EVENTS = journal_types.SESSION_START_EVENTS | {
    "session.stop",
    "session.undone",
    "approval.prompt",
    "approval.answer",
    "question.prompt",
    "question.answer",
}


@dataclasses.dataclass(frozen=True, slots=True)
class TuiExit:
    """How a run view ended.

    Attributes:
        quit_hub: The operator quit the hub, not just the view.
        open_next: The session to open next, such as a child or a plan's new run.
        sent: The message that started `open_next`, without its composer; None for a session
            that no message of the view started.
        draft: The text in the view's composer as it closed for `sent`.
    """

    quit_hub: bool = False
    open_next: pathlib.Path | None = None
    sent: _Sent | None = None
    draft: str = ""


@dataclasses.dataclass(frozen=True, slots=True)
class _Sent:
    """A message on its way to an execution, with the resume row's picks that it took along.

    Attributes:
        picks: The picks at the send.
        session: The directory of the session the message resumes.
        before: The last execution of that session at the send, "" for none.
        text: The message; "" for a resume without one.
        bar: The composer it was typed in; None for a resume from the menu.
    """

    picks: choices.Picks
    session: pathlib.Path
    before: str
    text: str = ""
    bar: composer.SteerInput | None = None


class Agent6TUI(theme.PlainNotify, theme.MuxPointerShapes, textual_app.App[TuiExit]):
    """The run views over one session, following its log live."""

    TITLE = "agent6"
    CSS = (
        theme.PALETTE_CSS
        + """
    Screen { layers: base dropdown; background: $surface; }
    /* The flat Screen rule above also matches ModalScreens, which would make
       their backdrops opaque; restore textual's translucent dim (same
       specificity, later rule wins) so the screen shows through behind dialogs. */
    ModalScreen { background: $background 60%; }
    * { scrollbar-size-vertical: 1; scrollbar-size-horizontal: 1; }  /* half the 2-wide default */
    /* The one-row footer has no room for a scrollbar, which would replace every hint. */
    Footer { scrollbar-size-vertical: 0; scrollbar-size-horizontal: 0; }
    /* I-beam over anything you can type into (kitty OSC 22; inert elsewhere). */
    Input, TextArea { pointer: text; }
    """
    )

    BINDINGS: ClassVar = [
        # App-level so every screen has it; the hub-aware exit code needs this handler.
        binding.Binding("ctrl+q", "quit_hub", "Quit", show=False),
        # Ctrl-Z steps away, the run keeps going; priority beats the composer's ctrl+z undo.
        binding.Binding("ctrl+z", "detach_exit", "Detach", show=True, priority=True),
    ]

    def __init__(
        self,
        session_dir: pathlib.Path | None,
        *,
        exit_on_end: bool = False,
        from_hub: bool = False,
        config_paths: tuple[pathlib.Path, ...] = (),
        budget_flags: Sequence[str] = (),
        sent: _Sent | None = None,
        draft: str = "",
        opened: list[pathlib.Path] | None = None,
    ) -> None:
        super().__init__()
        self._session_dir = session_dir
        # Every session that a view of this terminal UI has shown, for `print_left_running`.
        self._opened = opened if opened is not None else []
        # What the view that started this session handed over: its message and its composer's text.
        self._handed_over = (sent, draft)
        self._dash: dashboard.DashboardScreen
        self._conv: conversation.ConversationScreen
        self.dir_status: tuple[str, format.StatusReason] = ("", "")
        self._review_running = False  # Session > Review this session…: one call at a time
        self._review_landed = ""  # a landed review the next pick opens
        self._stop_notices: list[str] = []  # of a stop still to come
        # The invocation's `--config` files; a detach-resume it spawns re-applies them.
        self.config_paths = config_paths
        # The budget flags of the command that opened the view: they hold until it exits.
        self.budget_flags = budget_flags
        # From the hub loop, Esc returns to it and q quits it; standalone, both close the view.
        self.from_hub = from_hub
        self.state: state_types.SessionState = state.initial_state()
        self._activity: notify.Activity | None = None
        self._transcript = transcript.TranscriptFold()
        self.verification_item: transcript_items.TranscriptItem | None = None
        self._prompts = prompts.PromptDispatcher(
            self,
            answerable=self.session_controllable,
            lost=prompts.SESSION_ANSWER_LOST,
            menu="Session",
        )
        self._seen_steer = 0
        self._dirty = False  # a structural event arrived; _tick coalesces the repaint
        self._light_dirty = False  # only stream deltas / heartbeat: light repaint
        self._stop = threading.Event()
        # The view `agent6 run` spawned ends with the run, holding on the payoff until Ctrl+Q.
        self.exit_on_end = exit_on_end
        # The run ended under exit_on_end and the dashboard is holding.
        self._end_hold = False
        # The fork this view created (/undo, Session > Fork); continue_as routes follow-ups there.
        self._continue_child = ""
        # The run that `agent6 run --tui` fronts was asked to detach.
        self.detaches_run = False
        self._merge = merges.MergeState()
        # The command sandbox of the session the message box writes to, as it holds now.
        self._policy = ""
        self._mark_missing = False  # the last read left out the unmerged mark; a notice said why
        self._manifest_due = 0.0
        # A run is silent for a whole reasoning turn; the ~1/s repaint tells thinking from hung.
        self.last_event_arrival = time.monotonic()
        self._heartbeat_at = 0.0
        self.spin = 0
        self._presets: list[str] = []
        # What a composer resume continues under; a pick stays until an execution started with it.
        self.resume_picks = choices.Picks()
        self._sent_message: _Sent | None = None
        # The journal prefix folded at open; the reader starts after it.
        self._seed_log_count = 0
        self._reader_start_at = 0
        # The header's task line before session.start folds: the manifest knows the work.
        self.fallback_task = ""
        self.fallback_continued = ""
        # The session's mode (run, plan, ask), the title word; "run" for a manifest-less dir.
        self.mode = "run"
        # Why the manifest cannot be read, refusing every resume; "" if it reads or is unwritten.
        self.unreadable = ""
        # Why the manifest that reads refuses every resume, as `sessions show` words it, or "".
        self.manifest_resume_blocker = ""
        if session_dir is not None:
            self._bind_session(session_dir)

    @property
    def session_dir(self) -> pathlib.Path:
        """The session being viewed, once the hub has located it."""
        assert self._session_dir is not None
        return self._session_dir

    @property
    def logs_path(self) -> pathlib.Path:
        """The journal the run views follow."""
        return self.session_dir / layout.LOGS_NAME

    def _bind_session(self, session_dir: pathlib.Path) -> None:
        self._session_dir = session_dir
        self._opened.append(session_dir)
        self._activity = notify.watch(session_dir)
        # The (word, reason) the hub row shows too, refreshed on the ~1/s heartbeat; derived,
        # never latched, so a crash then a resume reads as running again.
        self.dir_status = session_status.status_for_session_dir(
            session_dir, state_view.status_facts(self.state)
        )
        try:
            manifest = sessions_manifest.read_manifest(session_dir)
        except sessions_manifest.ManifestError as exc:
            self.unreadable = listing.unreadable_reason(session_dir, exc)
        else:
            self.fallback_task = manifest.user_task
            self.fallback_continued = manifest.continued_task
            self.manifest_resume_blocker = listing.manifest_resume_blocker(
                manifest, session_dir.name
            )
            self.mode = manifest.mode or "run"
        self._presets = layer_presets.available_preset_names(pathlib.Path.cwd(), self.config_paths)
        self._dash = dashboard.DashboardScreen(prompts=self._prompts)
        self._conv = conversation.ConversationScreen(
            self.logs_path, title=self.screen_title, prompts=self._prompts
        )

    @property
    def _resumed_dir(self) -> pathlib.Path:
        """The session a follow-up resumes: the fork this view continues as, else its own."""
        fork = self.continue_as
        return self.session_dir.with_name(fork) if fork else self.session_dir

    def resume_rows(self) -> dict[str, list[choices.Row]]:
        """Return the rows of the resume row's pickers under the picks, by the pick's name."""
        cwd, record, picks = pathlib.Path.cwd(), self._resumed_dir, self.resume_picks
        label = choices.resume_preset_label(cwd, self.config_paths, record)
        # A typed preset can be newer than the list that the view read when it opened.
        presets = sorted({*self._presets, picks.preset} - {""})
        return {
            "preset": [choices.Row("", label), *(choices.Row(p, p) for p in presets)],
            "model": choices.model_rows(
                cwd,
                self.config_paths,
                preset=picks.preset,
                picked=picks.model,
                session_dir=record,
            ),
            "effort": choices.effort_rows(
                cwd, self.config_paths, preset=picks.preset, model=picks.model, session_dir=record
            ),
        }

    def task_label(self) -> session_status.TaskLabel:
        """Return the original task and latest continuation from the live fold.

        Returns:
            The fold's label, else the manifest's task.
        """
        return self.state.task_label.fallback(self.fallback_task, self.fallback_continued)

    def _task_lead(self) -> str:
        """Return the clipped task for a title, or the session name before a task is known."""
        task = self.task_label().task
        return session_status.task_snippet(task, max_chars=57) or self.session_dir.name

    def screen_title(self, context: str) -> str:
        """Return a run screen's menu-bar subtitle.

        Screens call this at stamp time, never freezing a string at construction: the
        task name lands after the first fold, and the end hold outlives every stamp.

        Args:
            context: The view's word.

        Returns:
            The context and the task, plus the status and how to leave once the run ended.
        """
        if self._end_hold:
            return f"{context} · {self._task_lead()} · {self.status_label} · Ctrl+Q to leave"
        return f"{context} · {self._task_lead()}"

    @property
    def status_label(self) -> str:
        """The listing label for every run screen, with its mode and unmerged mark."""
        return self._merge.status_label(self.state.mode or self.mode, *self.dir_status)

    def waiting_question(self) -> state_types.QuestionPrompt | None:
        """Return the question set the live run waits on, which Tab opens from the message box.

        Returns:
            The oldest set without an answer; None when there is none or the run is not live.
        """
        if not self.session_controllable():
            return None
        return next(
            (
                q
                for q in self.state.questions
                if q.blocking and not self._prompts.answered(self.session_dir, q)
            ),
            None,
        )

    def waiting_label(self) -> str:
        """Return the status label, marked when the question set the run waits on has a draft."""
        waited = self.waiting_question()
        if waited is not None and ipc_questions.read_question_draft(
            self.session_dir, waited.id, len(waited.questions)
        ):
            return f"{self.status_label} · {waited.id}: {ipc_questions.DRAFT_SAVED}"
        return self.status_label

    def run_title(self) -> str:
        """Return the dashboard's subtitle: the mode word and the task."""
        return self.screen_title(self.mode)

    def _refresh_view_title(self) -> None:
        """Update the visible run view without stamping over a viewer's title."""
        screen = self._screen_or_none()
        if screen is self._dash:
            self.sub_title = self.run_title()
        elif screen is self._conv:
            self.sub_title = self.screen_title("conversation")

    async def on_mount(self) -> None:
        """Claim the session, fold the log on disk, push both views and start the reader."""
        theme.setup_theme(self)  # apply the saved theme before the first paint
        if self._session_dir is not None:
            await self._follow_session()

    async def follow_start(self, session_dir: pathlib.Path, draft: composer.SteerInput) -> None:
        """Take over the hub terminal without closing its input driver."""
        self._bind_session(session_dir)
        await self._follow_session()
        bar = self._conv.query_one("#conv-input", composer.SteerInput)
        self._conv.set_focus(bar)
        if draft.text:
            bar.load_text(draft.text)
            bar.selection = draft.selection

    async def _follow_session(self) -> None:
        # A per-process claim; concurrent web, TUI and attach viewers each hold their own.
        process.register_frontend(self.session_dir, os.getpid())
        self.sub_title = self.run_title()
        self._seed_from_disk()
        # Pushed, since only the push path loads a screen's CSS; the conversation is installed,
        # so popping it hides it and Ctrl+D toggles the two views.
        self.push_screen(self._dash)
        self.install_screen(self._conv, "conversation")
        await self.push_screen(self._conv)
        if self.state.undone_to:
            # After an /undo folded at open, the operator can edit the message it took back.
            self.call_after_refresh(self._fill_composers, self.state.undone_text)
        self.call_after_refresh(self._take_over, *self._handed_over)
        # The exit condition is polled from a timer: exit() from a call_from_thread callback
        # does not take effect, from a timer callback it does.
        self.set_interval(0.2, self._tick)
        threading.Thread(target=self._reader_loop, daemon=True).start()

    def _take_over(self, sent: _Sent | None, draft: str) -> None:
        """Go on with the message that started this session, and with the text typed since."""
        if sent is not None:
            # Not before the pickers mount: each one then writes its first entry to the picks.
            self.resume_picks = sent.picks
            bar = self._conv.query_one("#conv-input", composer.SteerInput)
            self._sent_message = dataclasses.replace(sent, bar=bar)
        if draft:
            self._fill_composers(draft)

    def _seed_from_disk(self) -> None:
        """Fold the log already on disk, before the reader thread starts.

        The first paint reads one complete state; the reader starts at the folded
        prefix's byte boundary. The seed fixes the steer baseline too, so a request
        already in the log does not prompt.
        """
        position = 0

        def heard(end: int) -> None:
            nonlocal position
            position = end

        with contextlib.suppress(OSError):
            for event in tail.tail_events(self.logs_path, follow=False, on_position=heard):
                self.state = state.apply_event(self.state, event)
                if self._activity is not None:
                    self._activity.fold(event, self.state)
                self._track_verification(event)
            self._seen_steer = self.state.steer_requests
            self._seed_log_count = self.state.log_count
            self._reader_start_at = position
            self._refresh_dir_status()

    def on_unmount(self) -> None:
        """Stop the reader and drop this process's front-end claim."""
        self._stop.set()
        if self._session_dir is not None:
            process.unregister_frontend(self.session_dir, os.getpid())

    # --- reader thread -----------------------------------------------

    def _reader_loop(self) -> None:
        """Feed the log's new events to the app thread until the view closes."""
        for event in tail.tail_events(
            self.logs_path,
            follow=True,
            # Without this, closing the view on a run that never ends leaks the thread.
            should_stop=self._stop.is_set,
            start_at=self._reader_start_at,
        ):
            if self._stop.is_set():
                return
            self.call_from_thread(self._handle_event, event)

    def seconds_since_event(self) -> int:
        """Return the idle seconds for the heartbeat, anchored to the last event's timestamp.

        An arrival anchor would read a few seconds on attach to a run wedged for forty minutes.

        Returns:
            The seconds; from the last event's arrival when the log has no timestamps.
        """
        if self.state.last_event_at is None:
            return int(time.monotonic() - self.last_event_arrival)
        return max(0, int(time.time() - self.state.last_event_at))

    def retry_countdown(self) -> str:
        """Return `retrying in Ns` while the model call waits for its next attempt, else ""."""
        call = self.state.last_model_call
        return format.retry_countdown(call.retry_at if call else None, now=time.time())

    def _handle_event(self, event: dict[str, object]) -> None:
        """Fold one event and mark what the next tick repaints."""
        self.state = state.apply_event(self.state, event)
        self._track_verification(event)
        if (
            self._activity is not None
            and self._activity.fold(event, self.state)
            and event.get("type") not in _STATUS_NOW_EVENTS
        ):
            self._activity.publish(live=self.dir_status[0] in session_status.LIVE_STATUS_WORDS)
        self.last_event_arrival = time.monotonic()
        if event.get("type") == "session.undone" and self.state.undone_to:
            # The fork is the continuation. The operator can resend the message taken back.
            self._fill_composers(self.state.undone_text)
            self.notify(f"undone: continue as {self.state.undone_to}; your message is back to edit")
        if event.get("type") in journal_types.SESSION_START_EVENTS:
            # Announce again each question an earlier execution left pending.
            self._prompts.reset()
            self._end_hold = False
            # The task is known and a resumed execution releases the hold: retitle the view.
            self._refresh_view_title()
            self._settle_sent()
            self._reread_resume_rows()
        if event.get("type") in _STATUS_NOW_EVENTS:
            self._manifest_due = 0.0
            self._refresh_dir_status()
        # Replaying a finished run floods hundreds of events on open; the 0.2s tick repaints
        # once, and stream deltas take the light repaint.
        if event.get("type") in state.STREAM_DELTA_EVENTS:
            self._light_dirty = True
        else:
            self._dirty = True

    def _track_verification(self, event: dict[str, object]) -> None:
        """Keep the dashboard's latest verification item from the shared transcript fold."""
        for item in self._transcript.feed(event):
            if item.kind == "verify":
                self.verification_item = item
        if event.get("type") in journal_types.SESSION_START_EVENTS:
            self.verification_item = None

    @property
    def worker_lost(self) -> bool:
        """The worker is gone without a session.stop, and the fold has caught up to the log."""
        return self.dir_status[0] == "dead" and self.state.log_count >= self._seed_log_count

    def _refresh_dir_status(self) -> None:
        """Recompute dir_status; a change repaints and relabels both composer bars.

        The covered screen's bar is relabelled too, or the two would disagree until
        its next event-driven paint.
        """
        try:
            pack.check_session_read(pathlib.Path.cwd(), warn=self.notify)
        except errors.PackError as exc:
            self.sub_title = str(exc)
            return
        status = session_status.status_for_session_dir(
            self.session_dir, state_view.status_facts(self.state)
        )
        if self._activity is not None:
            self._activity.publish(live=status[0] in session_status.LIVE_STATUS_WORDS)
        merge = self._merge if self.state.finished else merges.MergeState()
        unreadable = self.unreadable
        blocker = self.manifest_resume_blocker
        holds = self._policy
        # Manifest changes are polled every five seconds, not on each repaint.
        if time.monotonic() >= self._manifest_due:
            self._manifest_due = time.monotonic() + 5.0
            merge = merges.MergeState()
            holds = ""
            try:
                manifest = sessions_manifest.read_manifest(self.session_dir)
            except sessions_manifest.ManifestError as exc:
                unreadable = listing.unreadable_reason(self.session_dir, exc)
                blocker = ""
            else:
                unreadable = ""
                blocker = listing.manifest_resume_blocker(manifest, self.session_dir.name)
                if (manifest.user_task, manifest.continued_task) != (
                    self.fallback_task,
                    self.fallback_continued,
                ):
                    self.fallback_task = manifest.user_task
                    self.fallback_continued = manifest.continued_task
                    self._dirty = True
                if self.state.finished:
                    merge = self._read_merge_state(manifest, status[0])
                holds = self._border_line(manifest)
        seen = (
            self.dir_status,
            self._merge,
            self.unreadable,
            self.manifest_resume_blocker,
            self._policy,
        )
        if (status, merge, unreadable, blocker, holds) != seen:
            self.dir_status = status
            self._merge = merge
            self.unreadable = unreadable
            self.manifest_resume_blocker = blocker
            self._policy = holds
            self._dirty = True
            if not self.session_controllable():
                theme.withdraw(self, *self._stop_notices)
                self._stop_notices.clear()
            self._conv.refresh_liveness()

    def _border_line(self, manifest: sessions_manifest.SessionManifest) -> str:
        """Return `policy.border_line` for the session that the message box writes to."""
        resumed = self._resumed_dir
        if resumed != self.session_dir:
            try:
                manifest = sessions_manifest.read_manifest(resumed)
            except sessions_manifest.ManifestError:
                return ""
        return policy.border_line(resumed, manifest)

    def _read_merge_state(
        self, manifest: sessions_manifest.SessionManifest, word: str
    ) -> merges.MergeState:
        """Read the ended session's merge facts.

        Only the unmerged mark needs agent6's git: where it cannot run in the checkout's jail,
        the facts go without the mark, and one notice says why.

        Args:
            manifest: The session's manifest.
            word: Its status word.

        Returns:
            The merge facts.
        """
        repo = pathlib.Path.cwd()
        try:
            merge = merges.read_merge_state(
                self.session_dir, manifest, word, ref_read.run_ref_tips(repo), repo
            )
        except errors.GitJailUnavailableError as exc:
            if not self._mark_missing:
                self.notify(
                    f"The status leaves out the unmerged mark: {exc}",
                    severity="warning",
                    timeout=15.0,
                )
            self._mark_missing = True
            return merges.read_merge_state(self.session_dir, manifest, word, None, None)
        self._mark_missing = False
        return merge

    def _screen_or_none(self) -> textual_screen.Screen[object] | None:
        """Return the active screen, or None while the stack is empty at startup or teardown."""
        try:
            return self.screen
        except textual_app.ScreenStackError:
            return None

    def _tick(self) -> None:
        """Dispatch prompts, announce steer requests, beat the heartbeat and repaint once."""
        if self._screen_or_none() is not None:
            self._prompts.dispatch(self.session_dir, self.state)
        # Announce an external steer request once (steer_requests is monotonic).
        if self.state.steer_requests > self._seen_steer:
            self._seen_steer = self.state.steer_requests
            self.notify("steering requested: type an instruction and press Enter")
        # The ~1/s status refresh is how a death, a parked resume or a revival is noticed.
        now = time.monotonic()
        if now - self._heartbeat_at >= 1.0:
            self._heartbeat_at = now
            self._settle_sent()
            self._refresh_dir_status()
            if self.model_call_in_flight():
                self.spin += 1
                self._light_dirty = True
        # Repaint only while the dashboard is on top; covered, dirty stays set. screen_stack, not
        # App.screen: the interval outlives the stack during shutdown.
        stack = self.screen_stack
        if not self._stop.is_set() and stack and stack[-1] is self._dash:
            if self._dirty:
                self._dirty = self._light_dirty = False
                with contextlib.suppress(query.NoMatches):
                    self._dash.render_state()
            elif self._light_dirty:
                self._light_dirty = False
                with contextlib.suppress(query.NoMatches):
                    self._dash.render_heartbeat()
        # A fork that a message has started goes on in a view of its own, once nothing covers this.
        sent, bar = self._sent_message, self._visible_composer()
        if sent is not None and sent.session != self.session_dir and bar is not None:
            handed = dataclasses.replace(sent, bar=None)
            self.exit(TuiExit(open_next=sent.session, sent=handed, draft=bar.text))
        # Once the run ended and no modal is open, hold on the payoff instead of tearing down.
        if (
            self.exit_on_end
            and not self._end_hold
            and (self.state.finished or self.worker_lost)
            and not (stack and isinstance(stack[-1], textual_screen.ModalScreen))
        ):
            self._end_hold = True
            self._refresh_view_title()
            self.notify(
                f"{self.status_label} · Ctrl+Q to leave, or type below to continue the session",
                timeout=8.0,
            )
            self._dirty = True

    # --- run control (dispatched from the composer bars, keys, and menus) --

    def submit_instruction(self, text: str, bar: composer.SteerInput | None = None) -> None:
        """Act on a composer line: a local directive, a steer to a live run, else a resume.

        Args:
            text: The line as typed.
            bar: Where to keep a refused line.
        """
        local = {
            "/undo": self._undo_session,
            "/restate": self._restate,
            "/shells": self._show_shells,
            "/stop": self._typed_stop,
        }
        if (action := local.get(text.strip())) is not None:
            if action() is False:
                _restore_refused(bar, text)
            return
        if (
            self.session_controllable()
            or directive.parse_stop(text) is not None
            or directive.parse_background(text) is not None
        ):
            did, said = directive_actions.submit_composer_line(
                self.session_dir, text, config_paths=self.config_paths
            )
            self.notify(said, severity="information" if did else "warning")
            if not did:
                _restore_refused(bar, text)
        else:
            self.resume_with_instruction(text, bar)

    def _restate(self) -> None:
        """Show what happened since the last operator message, rendered from the journal."""
        rendered = transcript.restate(list(tail.tail_events(self.logs_path, follow=False)))
        self.push_screen(modals.TextModal("since your last message", rendered))

    def _show_shells(self) -> None:
        """Show the background commands."""
        roster = shells.shells_text(self.session_dir, self.state.stopped_commands)
        self.push_screen(modals.TextModal("background commands", roster))

    def _typed_stop(self) -> bool:
        """Stop the live run without a confirm, as `agent6 stop` does.

        Returns:
            Whether a run was live.
        """
        if self.session_controllable():
            self._stop_session(after_turn=False)
            return True
        self.notify(directive_actions.NOT_LIVE, severity="warning")
        return False

    def _undo_session(self) -> bool:
        """Fork this run at the state before its last operator message, unstarted.

        A live run takes the request at its next boundary and emits session.undone;
        a finished one is forked here and the undone text handed to the composers.

        Returns:
            Whether the undo request or fork succeeded.
        """
        if self.session_controllable():
            if ipc_steer.submit_steer(self.session_dir, "/undo"):
                self.notify("undo requested; applies at the next step")
                return True
            self.notify("could not write the undo request", severity="warning")
            return False
        said: list[str] = []
        result = None
        try:
            result = undo.undo_fork(
                self.config_paths,
                self.session_dir.name,
                cwd=pathlib.Path.cwd(),
                reporter=reporter.Reporter(out=said.append, err=said.append),
            )
        except errors.GitError as exc:
            said.append(str(exc))
        if result is None:
            self.notify(
                spawn.capture_message(said[-1]) if said else "undo failed", severity="warning"
            )
            return False
        child, text = result
        self._continue_child = child
        self._manifest_due = 0.0  # the border describes the fork's sandbox now
        self._fill_composers(text)
        # This view shows the rewind notice. The journaled undone event announces the fork.
        self.notify("\n".join(line.removeprefix("[agent6] ") for line in said), timeout=12)
        return True

    def plan_md(self) -> str:
        """Return a finished plan session's plan.md for the screen, or "" without one."""
        if self.mode != "plan" or not self.state.finished:
            return ""
        with contextlib.suppress(OSError):
            text = (self.session_dir / "plan.md").read_text(encoding="utf-8", errors="replace")
            return terminal.scrub_terminal_controls(text)
        return ""

    @property
    def continue_as(self) -> str:
        """The fork a typed follow-up resumes (an undo's or this view's), "" for this run."""
        return self.state.undone_to or self._continue_child

    def resume_refusal(self) -> str:
        """Return why every resume of this run refuses, "" when the composer resumes it.

        A follow-up that continues as a fork resumes the fork, whose own record decides.

        Returns:
            Why the manifest cannot be read or refuses every resume, or "".
        """
        return "" if self.continue_as else self.unreadable or self.manifest_resume_blocker

    def dead_note(self) -> tuple[str, str]:
        """Word a run with no live worker for both run views.

        Returns:
            `format.dead_run_note`'s state and action, the action "" when every resume refuses.
        """
        state, action = format.dead_run_note(*self.dir_status)
        return state, "" if self.resume_refusal() else action

    def _fill_composers(self, text: str) -> None:
        """Put the text in both composer bars, the covered view's too, to edit and resend."""
        for screen, bar_id in ((self._conv, "#conv-input"), (self._dash, "#dash-input")):
            with contextlib.suppress(query.NoMatches):
                field = screen.query_one(bar_id, composer.SteerInput)
                field.load_text(text)
                field.move_cursor(field.document.end)

    def resume_with_instruction(self, text: str, bar: composer.SteerInput | None = None) -> None:
        """Resume this run, or the fork it continues as, with the text as its first steer.

        The text rides `agent6 resume --steer`, which seeds the steer files after its
        stale-state clear; a pre-seed here would be wiped. A `/model`, `/effort` or `/preset`
        line sets the picker of its name instead, for the next message to take.

        Args:
            text: The instruction the new session injects at its first boundary.
            bar: Where to keep a refused line.
        """
        if refusal := self.resume_refusal():
            self.notify(f"cannot resume {self.session_dir.name}: {refusal}", severity="warning")
            _restore_refused(bar, text)
            return
        if (typed := directive.parse_pick(text)) is None:
            self._spawn_resume(self._sent_now(text, bar))
            return
        outcome = typed_picks.next_pick(
            *typed,
            self.resume_picks,
            cwd=pathlib.Path.cwd(),
            config_paths=self.config_paths,
            session_dir=self._resumed_dir,
        )
        self.notify(outcome.said, severity="information" if outcome.did else "warning")
        if outcome.did:
            self.resume_picks = outcome.picks
            self._reread_resume_rows()
        else:
            _restore_refused(bar, text)

    def _resume_under(self) -> str:
        """Return the row's picks for a notice: " under preset P, model M, effort E", or ""."""
        picks = dataclasses.asdict(self.resume_picks)
        picked = ", ".join(f"{name} {value}" for name, value in picks.items() if value)
        return f" under {picked}" if picked else ""

    def _sent_now(self, text: str = "", bar: composer.SteerInput | None = None) -> _Sent:
        """Return a message sent now, with what it takes along."""
        record = self._resumed_dir
        before = (
            self.state.execution_id
            if record == self.session_dir
            else session_log.scan_session_log(record / layout.LOGS_NAME).execution_id or ""
        )
        return _Sent(self.resume_picks, record, before, text, bar)

    def _settle_sent(self) -> None:
        """Clear the picks that an execution has started with, or take back a message none took.

        A pick made after the send stays. A start can still end once its worker is up: at a
        question about the changed tree, or at a refusal behind it. The fork's own view settles
        a message that started a fork.
        """
        sent = self._sent_message
        if sent is None or sent.session != self.session_dir:
            return
        if sent.before == self.state.execution_id:
            # From disk, the worker first: the fold of this view runs behind the journal.
            if process.read_live_worker_identity(self.session_dir) is not None or sent.before != (
                session_log.scan_session_log(self.logs_path).execution_id or ""
            ):
                return
            self._sent_message = None
            _restore_refused(sent.bar, sent.text)
            return
        self._sent_message = None
        if self.resume_picks == sent.picks:
            self.resume_picks = choices.Picks()
        self._reread_resume_rows()

    def _reread_resume_rows(self) -> None:
        """Have the resume row of both views name the record an execution has written."""
        for screen in (self._conv, self._dash):
            for row in screen.query(composer.ResumeOptions):
                row.stale()
        self._conv.refresh_liveness()
        self._light_dirty = True

    @textual.work(thread=True)
    def _spawn_resume(
        self,
        sent: _Sent,
        *,
        started: str = "",
    ) -> None:
        """Spawn the detached resume off the UI thread and post its notice.

        The spawn waits until the child owns the run or refuses, a second or more.

        Args:
            sent: The message, the session it resumes and the picks it continues under.
            started: The notice on success.
        """
        err = spawn.spawn_detached_resume(
            pathlib.Path.cwd(),
            sent.session.name,
            steer=sent.text,
            preset=sent.picks.preset,
            model=sent.picks.model,
            effort=sent.picks.effort,
            config_paths=self.config_paths,
            flags=self.budget_flags,
        )
        if err:
            self.call_from_thread(_restore_refused, sent.bar, sent.text)
            self.call_from_thread(self.notify, err, severity="error")
            return
        self.call_from_thread(setattr, self, "_sent_message", sent)
        if started:
            self.call_from_thread(self.notify, started)

    def _visible_composer(self) -> composer.SteerInput | None:
        """Return the composer of the run view on top; None while a viewer or a modal covers it."""
        stack = self.screen_stack
        # The stack is empty for a tick after the last screen popped.
        if not stack or (stack[-1] is not self._conv and stack[-1] is not self._dash):
            return None
        return next(iter(stack[-1].query(composer.SteerInput)), None)

    def _focus_composer(self) -> None:
        """Focus the visible composer bar; under a viewer or modal the notice points at it."""
        if (bar := self._visible_composer()) is not None:
            bar.focus()

    def action_compact(self) -> None:
        """Submit `/compact` to a live run; a finished one has nothing to compact."""
        if not self.session_controllable():
            self.notify("nothing to compact: the session is not live", severity="warning")
            return
        self.submit_instruction("/compact")

    def action_clear(self) -> None:
        """Submit `/clear` to a live run."""
        if not self.session_controllable():
            self.notify("nothing to clear: the session is not live", severity="warning")
            return
        self.submit_instruction("/clear")

    def action_stop_now(self) -> None:
        """Confirm, then stop the run now through the one stop every surface uses."""
        if not self.session_controllable():
            self.notify(directive_actions.NOT_LIVE, severity="warning")
            return

        def _confirmed(yes: bool | None) -> None:
            if yes:
                self._stop_session(after_turn=False)

        self.push_screen(
            modals.ConfirmModal(
                "Stop this session now?",
                "Its model call is cut and a running command is ended. "
                "A worker still live after 5s (30s for a group) is killed with its commands. "
                "A session `agent6 resume` accepts stays resumable.",
                confirm_label="Stop now",
                danger=True,
            ),
            _confirmed,
        )

    def action_stop_turn(self) -> None:
        """Confirm, then stop the run after the current turn lands."""
        if not self.session_controllable():
            self.notify(directive_actions.NOT_LIVE, severity="warning")
            return

        def _confirmed(yes: bool | None) -> None:
            if yes:
                self._stop_session(after_turn=True)

        title, body, action = keymap.STOP_TURN_CONFIRM
        self.push_screen(
            modals.ConfirmModal(title, body, confirm_label=action, danger=True),
            _confirmed,
        )

    @textual.work(thread=True)
    def _stop_session(self, *, after_turn: bool) -> None:
        """Stop the run off the UI thread, since a stop now waits for the run to end."""
        out = stop.stop_session(self.session_dir, after_turn=after_turn)
        self.call_from_thread(self._say_stop, out)

    def _say_stop(self, out: stop.StopOutcome) -> None:
        """Say what a stop did; the notice of one still to come goes when the session ends."""
        if out.how != "after_turn":
            self.notify(out.message, severity="information" if out.ok else "warning")
        elif self.session_controllable():
            self._stop_notices.append(out.message)
            self.notify(out.message)

    def action_delete_session(self) -> None:
        """Confirm, delete this run's history and return to the hub; the branch stays git's."""
        if self.session_controllable():
            self.notify("stop the session first: it is still live", severity="warning")
            return

        def _confirmed(yes: bool | None) -> None:
            if yes:
                ok, msg = spawn.run_cli_capture(
                    [
                        *spawn.agent6_argv(self.config_paths),
                        "sessions",
                        "remove",
                        "--yes",
                        "--",
                        self.session_dir.name,
                    ],
                    pathlib.Path.cwd(),
                )
                self.notify(
                    msg or ("removed" if ok else "could not remove"),
                    severity="information" if ok else "error",
                )
                if ok:
                    self.action_to_hub()

        worktree = None
        with contextlib.suppress(sessions_manifest.ManifestError):
            worktree = sessions_manifest.read_manifest(self.session_dir).worktree
        goes = (
            f" Its worktree {worktree} goes too when no other session names it and it holds no"
            " uncommitted work."
            if worktree
            else ""
        )
        self.push_screen(
            modals.ConfirmModal(
                "Delete this session's history?",
                "Removes its transcripts, events and manifest from the state dir. "
                f"The run branch and its commits are kept.{goes}",
                confirm_label="Delete",
                danger=True,
            ),
            _confirmed,
        )

    def action_resume(self) -> None:
        """Resume a finished run in the background; this view follows straight through.

        A run the agent ended has nothing to continue: the refusal lands here, and the
        composer gives it new work.
        """
        if self.session_controllable():
            self.notify("nothing to resume: the session is still going", severity="warning")
            return
        if not self.continue_as and listing.finished_needs_new_work(self.session_dir):
            self.notify(
                "this session finished; type what to do next below (Enter sends it)",
                severity="warning",
            )
            self._focus_composer()
            return
        self._spawn_resume(
            self._sent_now(),
            started=f"resuming {self._resumed_dir.name}{self._resume_under()} in the background…",
        )

    def action_run_plan(self) -> None:
        """Open the new-session composer with this plan chosen as the run's seed."""
        if self.mode != "plan":
            self.notify("this session is not a plan", severity="warning")
            return
        cwd = pathlib.Path.cwd()
        plan = self.session_dir.name
        self.push_screen(
            new_work.NewWorkScreen(
                cwd,
                self.config_paths,
                presets=layer_presets.available_preset_names(cwd, self.config_paths),
                plans=[(f"{plan} · this plan", plan)],
                seed_from=plan,
                on_started=self._plan_run_started,
            )
        )

    def _plan_run_started(self, new_dir: pathlib.Path) -> None:
        """Hand the plan's new run to the hub, or name it for `agent6 attach`."""
        if self.from_hub:
            self.exit(TuiExit(open_next=new_dir))
            return
        self.notify(f"run started: {new_dir.name} (follow it: agent6 attach {new_dir.name})")

    @override
    def check_action(self, action: str, parameters: tuple[object, ...]) -> bool | None:
        """Hide loop actions on groups; disable an action the session cannot take now.

        A fork reads the manifest first and needs agent6's commit chain, so it refuses an
        unreadable manifest and model-owned git.

        Args:
            action: The menu or binding action.
            parameters: Arguments passed to the action.

        Returns:
            None for a disabled action, False for a hidden one, else the default.
        """
        if self._session_dir is None:
            return action not in (
                "background_command",
                "detach_exit",
                "clear",
                "compact",
                "fork",
                "resume",
            )
        if action in ("clear", "compact") and ipc.context_refusal(self.session_dir, action):
            return False
        if self._cannot_take(action):
            return None
        return super().check_action(action, parameters)

    def _cannot_take(self, action: str) -> bool:
        """Return whether a Session menu action could only refuse, or do nothing, in this state."""
        live = self.session_controllable()
        refused = False
        match action:
            case "background_command" | "clear" | "compact" | "stop_now" | "stop_turn":
                refused = not live
            case "delete_session":
                refused = live
            case "review_run":
                refused = live and not self._review_landed
            case "resume":
                refused = live or bool(self.resume_refusal())
            case "run_plan":
                refused = self.mode != "plan"
            case "answer_question":
                refused = not any(
                    self._prompts.can_open(self.session_dir, asked)
                    for asked in self.state.questions
                )
            case "fork":
                refused = bool(self.unreadable)
                with contextlib.suppress(sessions_manifest.ManifestError):
                    manifest = sessions_manifest.read_manifest(self.session_dir)
                    refused = manifest.git_control == "model"
            case _:
                pass
        return refused

    def action_fork(self) -> None:
        """Fork this run at its latest checkpoint, unstarted.

        On a finished run the composer is handed to the fork, as after /undo; on a
        live run it keeps steering this run and the notice says how the fork starts.
        """
        said: list[str] = []
        child, rc = "", 1
        try:
            child, rc = fork.create_fork(
                self.config_paths,
                self.session_dir.name,
                cwd=pathlib.Path.cwd(),
                reporter=reporter.Reporter(out=said.append, err=said.append),
            )
        except errors.GitError as exc:
            said.append(str(exc))
        if rc != 0:
            self.notify(
                spawn.capture_message(said[-1]) if said else "fork failed", severity="error"
            )
            return
        if self.session_controllable():
            self.notify(f"forked to {child} (unstarted); start it: agent6 resume {child} --steer …")
            return
        self._continue_child = child
        self._manifest_due = 0.0  # the border describes the fork's sandbox now
        self.notify(f"forked to {child}; type what it should do below (Enter resumes it)")
        self._conv.refresh_liveness()
        with contextlib.suppress(query.NoMatches):
            self._dash.render_heartbeat()
        self._focus_composer()

    def action_review_run(self) -> None:
        """Open a landed review, else review a finished session through `sessions review`."""
        if self._review_landed:
            text, self._review_landed = self._review_landed, ""
            self.push_screen(modals.TextModal(f"review of {self.session_dir.name}", text))
            return
        if self.session_controllable():
            self.notify("the session is live; review it once it has ended", severity="warning")
            return
        if self._review_running:
            self.notify("a review of this session is already running; a notice says when it lands")
            return
        self._review_running = True
        self.notify(
            f"reviewing {self.session_dir.name} (a model call; a notice says when it lands)"
        )
        self._review_run()

    @textual.work(thread=True)
    def _review_run(self) -> None:
        """Run the review off the UI thread; its notice or the refusal lands from here."""
        try:
            ok, text = spawn.run_cli_output(
                [
                    *spawn.agent6_argv(self.config_paths),
                    "sessions",
                    "review",
                    "--",
                    self.session_dir.name,
                ],
                pathlib.Path.cwd(),
                timeout_s=900.0,
            )
        finally:
            self.call_from_thread(setattr, self, "_review_running", False)
        if not ok:
            self.call_from_thread(self.notify, text or "review failed", severity="error")
            return
        self.call_from_thread(self._review_ready, text)

    def _review_ready(self, text: str) -> None:
        """Hold the landed review and say how to open it; the focus stays where the user left it."""
        self._review_landed = text
        name = self.session_dir.name
        self.notify(f"review of {name} landed; Session > Review this session… opens it")

    def sync_composer(self, bar: composer.SteerInput, options: composer.ResumeOptions) -> None:
        """Show the run's input mode, policy and resume controls on either screen."""
        mode: composer.ComposerMode = "steer" if self.session_controllable() else "resume"
        refusal = self.resume_refusal()
        bar.policy = self._policy
        bar.set_mode(
            mode=mode,
            context_used_percent=self.context_used_percent(),
            continue_as=self.continue_as,
            needs_new_work=self.finished_green(),
            refusal=refusal,
        )
        options.show(mode == "resume" and not refusal)

    def context_used_percent(self) -> int | None:
        """Return the context-window fill in percent at the last completed model call."""
        return state_view.context_fill(self.state, self.config_paths)

    @override
    def action_focus_next(self) -> None:
        """Tab from the run composer opens a waiting question after completion gets first try."""
        if (
            isinstance(self.screen, conversation.ConversationScreen | dashboard.DashboardScreen)
            and isinstance(self.focused, composer.SteerInput)
            and not self.screen.query(composer.ApprovalRow)
            and (waited := self.waiting_question()) is not None
            and self._prompts.open_set(self.session_dir, waited, live=True)
        ):
            return
        super().action_focus_next()

    def action_answer_question(self) -> None:
        """Open the oldest pending question whose dialog is closed, on this terminal."""
        if not self._prompts.open_pending(self.session_dir, self.state):
            self.notify("no pending question")

    def session_controllable(self) -> bool:
        """Return whether the run can receive operator input over the file bridge.

        Parked, dead and every end word route the composer to resume instead.

        Returns:
            True while the status word is running, starting or waiting.
        """
        return self.dir_status[0] in session_status.LIVE_STATUS_WORDS

    def finished_green(self) -> bool:
        """Return whether the agent finished over a green tree, when a bare resume has no work."""
        s = self.state
        return listing.needs_new_work(
            finished=s.finished,
            stop_reason=s.stop_reason,
            verification=s.verification,
            session_dir=self.session_dir,
        )

    def model_call_in_flight(self) -> bool:
        """Return whether the live run has a model call awaiting its result."""
        call = self.state.last_model_call
        return (
            self.session_controllable()
            and self.dir_status[0] != "waiting"
            and call is not None
            and call.in_flight
        )

    def action_toggle_dashboard(self) -> None:
        """Flip between the conversation and the dashboard; a no-op under a modal or viewer."""
        if self.screen is self._conv:
            self.pop_screen()
        elif self.screen is self._dash:
            self.push_screen(self._conv)

    def open_session(self, session_dir: pathlib.Path) -> None:
        """Open another session view."""
        self.exit(TuiExit(open_next=session_dir))

    def action_to_hub(self) -> None:
        """Leave the view; from the hub loop, back to the hub."""
        self.exit(TuiExit())

    def action_quit_hub(self) -> None:
        """Leave the view and, from the hub loop, the hub too."""
        self.exit(TuiExit(quit_hub=self.from_hub))

    def action_detach_exit(self) -> None:
        """Leave the view; the run `agent6 run --tui` fronts detaches at its next step.

        A follow-up typed after that run's end has a worker of its own, which keeps running.
        """
        if self.session_controllable():
            self.detaches_run = self.exit_on_end and _holds_this_terminal(self.session_dir)
            if self.detaches_run and not ipc_steer.submit_steer(self.session_dir, "detach"):
                self.detaches_run = False
                self.notify("could not write the detach request", severity="warning")
                return
        self.exit(TuiExit())

    @override
    def get_system_commands(
        self, screen: textual_screen.Screen[object]
    ) -> Iterable[textual_app.SystemCommand]:
        """Yield textual's palette commands minus the four the menus replace."""
        for cmd in super().get_system_commands(screen):
            if cmd.title in ("Keys", "Screenshot", "Theme"):
                continue
            if cmd.title != "Quit" or self._session_dir is None:
                yield cmd


def _holds_this_terminal(session_dir: pathlib.Path) -> bool:
    """Return whether the session's worker is the command that opened this view, its parent."""
    return process.read_worker_pid(session_dir) == os.getppid()


def print_left_running(
    opened: Iterable[pathlib.Path], *, detaches: pathlib.Path | None = None
) -> None:
    """Print each session that the terminal UI leaves running, once the terminal is back.

    Those are the sessions its views had open, then the others that this process has started.

    Args:
        opened: The sessions its views had open.
        detaches: The run of this terminal's own command that was asked to detach, if any.
    """
    recorded = listing.listed_dirs(
        paths.state_dir(pathlib.Path.cwd(), allow_pack=True), layout.SESSION_BUCKETS
    )
    started = [d for d in recorded if process.worker_parent_pid(d) == os.getpid()]
    for session_dir in dict.fromkeys(d.resolve() for d in (*opened, *started)):
        if not listing.session_is_live(session_dir):
            continue
        sid = session_dir.name
        if detaches is not None and session_dir == detaches.resolve():
            # The command prints the reattach line once the run is in the background.
            print(f"[agent6] leaving the view: {sid} detaches to the background after this turn.")
        elif _holds_this_terminal(session_dir):
            print(f"[agent6] leaving the view: {sid} keeps running in this terminal.")
        else:
            print(f"[agent6] detached: {sid} keeps running.")
            print(f"          reattach:  agent6 attach {sid}")


def run_view[Result](view: textual_app.App[Result]) -> Result | None:
    """Run a view on this terminal, once the config loads, and raise what crashed it.

    The first git call reads agent6's git policy from the config. Read here, a config that does
    not load raises `ConfigError` before the view takes the terminal, not inside the view.

    Args:
        view: The hub, a run view or a machine's watch.

    Returns:
        What the view exited with.

    Raises:
        BaseException: What crashed the view; textual's `run` returns None then, as on a quit.
    """
    git_policy.current_policy()
    view.error_console.quiet = True  # textual's own traceback shows every local
    result = view.run()
    crash: BaseException | None = view._exception  # pyrefly: ignore[protected-access]
    if isinstance(crash, textual_worker.WorkerFailed):
        crash = crash.error
    if crash is not None:
        raise crash
    return result


def run_tui(
    session_dir: pathlib.Path,
    *,
    exit_on_end: bool = False,
    from_hub: bool = False,
    config_paths: tuple[pathlib.Path, ...] = (),
    budget_flags: Sequence[str] = (),
    sent: _Sent | None = None,
    draft: str = "",
    opened: list[pathlib.Path] | None = None,
) -> TuiExit:
    """Run the views over a session, then name the sessions they leave running.

    Args:
        session_dir: The session to follow.
        exit_on_end: Hold on the payoff once the run ends, then exit with it.
        from_hub: The hub loop opened the view.
        config_paths: The invocation's `--config`.
        budget_flags: The invocation's budget flags.
        sent: The message that started the session, from the `TuiExit` that names it.
        draft: The text for the composers, from the same exit.
        opened: The hub loop's record of the sessions its views had open; the loop names those
            left running when the hub itself is quit.

    Returns:
        How the view ended.
    """
    opened = opened if opened is not None else []
    app = Agent6TUI(
        session_dir,
        exit_on_end=exit_on_end,
        from_hub=from_hub,
        config_paths=config_paths,
        budget_flags=budget_flags,
        sent=sent,
        draft=draft,
        opened=opened,
    )
    result = run_view(app) or TuiExit()
    while result.open_next is not None and not from_hub:
        session_dir = result.open_next
        app = Agent6TUI(
            session_dir,
            from_hub=from_hub,
            config_paths=config_paths,
            budget_flags=budget_flags,
            sent=result.sent,
            draft=result.draft,
            opened=opened,
        )
        result = run_view(app) or TuiExit()
    if not from_hub:
        print_left_running(opened, detaches=session_dir if app.detaches_run else None)
    return result


def _restore_refused(bar: composer.SteerInput | None, text: str) -> None:
    """Restore a refused submission unless the operator has started a new draft."""
    if bar is not None and not bar.text:
        bar.insert(text)

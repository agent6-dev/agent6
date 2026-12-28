# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""Report foreground terminal changes and send desktop notices through `notify-send`.

A fixed argv with `--` before the data keeps a model-authored message inert,
even one starting with `-`. The body is escaped, because a notification server reads
markup there (`<b>`, `<a href>`, `<img>`). A missing `notify-send` is a silent no-op.
"""

from __future__ import annotations

import contextlib
import contextvars
import dataclasses
import html
import os
import pathlib
import shutil
import subprocess
import sys
import threading
from collections.abc import Callable, Generator

from agent6.app import notify_hook, reporter
from agent6.config import layer, validation
from agent6.sessions import journal_types
from agent6.viewmodel.session import log as session_log
from agent6.viewmodel.session import records, state, status, view


@dataclasses.dataclass(frozen=True, slots=True)
class _Update:
    event: notify_hook.TerminalEvent
    session_dir: pathlib.Path | None


class _Terminal:
    """Deliver the first state, the latest pending change and one release unless ownership moves."""

    def __init__(self, send: Callable[[_Update], None]) -> None:
        self._send = send
        self._changed = threading.Condition()
        self._last: _Update | None = None
        self._pending: _Update | None = None
        self._worker: threading.Thread | None = None
        self._closed = False

    def report(self, event: notify_hook.TerminalEvent, session_dir: pathlib.Path | None) -> None:
        """Keep at most one change behind the running hook, without waiting for it."""
        update = _Update(event, session_dir)
        with self._changed:
            if self._closed or update == self._last:
                return
            self._last = update
            if self._worker is None:
                self._worker = threading.Thread(target=self._deliver, args=(update,))
                self._worker.start()
            else:
                self._pending = update
                self._changed.notify()

    def _deliver(self, current: _Update) -> None:
        while True:
            self._send(current)
            with self._changed:
                self._changed.wait_for(lambda: self._closed or self._pending is not None)
                if self._pending is None:
                    break
                current, self._pending = self._pending, None
        if self._last is not None:
            self._send(_Update("terminal.exit", current.session_dir))

    def handoff(self) -> None:
        """Drop any pending change and leave the release to the new owner."""
        with self._changed:
            self._last = self._pending = None
            self._closed = True
            self._changed.notify()

    def close(self, timeout_s: float) -> None:
        """Release after at most the running and the latest pending call."""
        with self._changed:
            self._closed = True
            self._changed.notify()
        if self._worker is not None:
            # Each subprocess has its own timeout, including the final release.
            self._worker.join(timeout=min(3 * timeout_s + 1, threading.TIMEOUT_MAX))


@dataclasses.dataclass(frozen=True, slots=True)
class _Foreground:
    terminal: _Terminal | None = None
    preset: str = ""


_NONE = _Foreground()
_foreground = contextvars.ContextVar("foreground", default=_NONE)


def _has_terminal() -> bool:
    """Return whether this process owns a foreground terminal."""
    if os.environ.get("AGENT6_CHILD") or os.environ.get("AGENT6_STREAM_TO_LOG") == "1":
        return False
    # With redirected input a foreground console can still ask through the controlling tty.
    stream = sys.stdin if sys.stdin.isatty() else sys.stderr
    try:
        return stream.isatty() and os.tcgetpgrp(stream.fileno()) == os.getpgrp()
    except OSError:
        return False


@contextlib.contextmanager
def foreground(config_paths: tuple[pathlib.Path, ...], *, preset: str = "") -> Generator[None]:
    """Hold the terminal across executions and views, never in a worker.

    Args:
        config_paths: The invocation's `--config` files.
        preset: The invocation's `--preset` selection.

    Yields:
        Nothing. A command that reports no state releases nothing.
    """
    if not _has_terminal():
        yield
        return
    try:
        cfg = layer.load_effective(pathlib.Path.cwd(), config_paths, preset=preset).config.notify
    except validation.ConfigError:
        # The command owns its config refusal, including an ask prompt that stays open.
        yield
        return

    def send(update: _Update) -> None:
        notify_hook.terminal(
            cfg, update.event, update.session_dir, note=reporter.STDIO_REPORTER.note
        )

    terminal = _Terminal(send) if cfg.on_event and cfg.terminal_events else None
    token = _foreground.set(_Foreground(terminal, preset))
    try:
        yield
    finally:
        _foreground.reset(token)
        if terminal is not None:
            terminal.close(cfg.timeout_s)


def dashboard_flags() -> tuple[str, ...]:
    """Return the preset the dashboard needs to resolve the same notify settings."""
    preset = _foreground.get().preset
    return (f"--notify-preset={preset}",) if preset else ()


def dashboard_claimed() -> None:
    """Stop reporting from the command once the dashboard holds the terminal."""
    if terminal := _foreground.get().terminal:
        terminal.handoff()
        _foreground.set(_NONE)


def idle(session_dir: pathlib.Path | None = None) -> None:
    """Report a prompt or the hub, with the selected session if any."""
    if terminal := _foreground.get().terminal:
        terminal.report("terminal.idle", session_dir)


@contextlib.contextmanager
def pause(session_dir: pathlib.Path) -> Generator[None]:
    """Report an in-run prompt as idle until the run continues."""
    idle(session_dir)
    yield
    if terminal := _foreground.get().terminal:
        terminal.report("terminal.working", session_dir)


@contextlib.contextmanager
def preflight(logs_path: pathlib.Path) -> Generator[None]:
    """Yield to a tree question before the console subscriber and `session.start`."""
    terminal = _foreground.get().terminal
    if terminal is not None and session_log.scan_session_log(logs_path).operator_blocked:
        terminal.report("terminal.blocked", logs_path.parent)
        yield
        terminal.report("terminal.working", logs_path.parent)
    else:
        yield


class Activity:
    """Fold only journal rows that can change what the selected session needs."""

    def __init__(self, terminal: _Terminal, session_dir: pathlib.Path) -> None:
        self._terminal = terminal
        self._session_dir = session_dir
        self._state = state.initial_state()
        self._parked = False

    def fold(self, event: dict[str, object], folded: records.SessionState | None = None) -> bool:
        """Return whether a row can change the terminal state, without publishing it."""
        kind = event.get("type")
        if kind == "loop.parked":
            self._parked = True
        elif (
            kind in ("budget.turn", "loop.parked.resumed", "session.stop")
            or kind in journal_types.SESSION_START_EVENTS
        ):
            self._parked = False
        elif (
            kind not in status.OPERATOR_PROMPT_EVENTS and kind not in status.OPERATOR_ANSWER_EVENTS
        ):
            return False
        self._state = folded if folded is not None else state.apply_event(self._state, event)
        # The foreground prompt, not an execution boundary, says the console is idle.
        return kind != "session.stop"

    def publish(self, *, live: bool = True) -> None:
        """Report a live wait even before the first start or after a previous stop."""
        if not live:
            event = "terminal.idle"
        elif view.status_facts(self._state).operator_blocked:
            event = "terminal.blocked"
        else:
            event = "terminal.idle" if self._parked else "terminal.working"
        self._terminal.report(event, self._session_dir)

    def __call__(self, event: dict[str, object]) -> None:
        """Publish live changes as soon as the console receives them."""
        if self.fold(event):
            self.publish()


def watch(session_dir: pathlib.Path) -> Activity | None:
    """Return a journal listener bound to this terminal, or None when not reporting."""
    terminal = _foreground.get().terminal
    return Activity(terminal, session_dir) if terminal is not None else None


def notify_send_path() -> str | None:
    """Return the notify-send executable on PATH, or None."""
    return shutil.which("notify-send")


def desktop_notify(title: str, body: str = "") -> bool:
    """Send a desktop notification when `notify-send` is on PATH.

    Args:
        title: The notification's headline.
        body: The text under the headline, shown as text: `&`, `<` and `>` are escaped.

    Returns:
        True when launched, False when unavailable, so a caller can ring a bell instead.
    """
    exe = notify_send_path()
    if exe is None:
        return False
    try:
        subprocess.Popen(
            [exe, "--", title, html.escape(body, quote=False)],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
    except OSError:
        return False
    return True

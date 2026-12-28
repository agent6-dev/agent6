# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""Watch a live run: the dashboard co-process, the console view and the harness's logger."""

from __future__ import annotations

import contextlib
import io
import os
import pathlib
import signal
import subprocess
import sys
import time
from collections.abc import Callable, Generator, Sequence
from typing import TextIO, override

from agent6 import host_path
from agent6.sessions import process
from agent6.ui import notify
from agent6.ui.cli import console_render


def loop_logger(
    mode: str, console_view: console_render.ConsoleView | None
) -> Callable[[str], None]:
    """Return the harness's text logger for the mode.

    With a console view, notices go through it, under its lock and after its
    spinner line is cleared; the loop's state narration and the lines the view
    already shows are suppressed unless `AGENT6_DEBUG=1`. A run that has no view keeps
    the full trace, an `ask` on stderr.

    Args:
        mode: The session mode.
        console_view: The console view, when the run has one.

    Returns:
        The logger.
    """
    if console_view is None:
        # Redirected to a file, the stream is block-buffered; unflushed, the run reads as dead.
        return _eprint if mode == "ask" else _print_flush
    debug = os.environ.get("AGENT6_DEBUG") == "1"

    def _filtered(msg: str) -> None:
        """Pass a notice to the view; narration, unless debugging, only checks its stream."""
        stripped = msg.removeprefix("[agent6] ")
        narration = (
            "compaction",
            "  tool_error:",
            "  auto-commit:",
            "  final checkpoint:",
            "STEER:",
            "  injecting steering instruction",
            "  ask answered",
        )
        if not debug and ("LOOP:" in msg or stripped.startswith(narration)):
            console_view.check_stream()
            return
        console_view.notice(msg)

    return _filtered


def _print_flush(msg: str) -> None:
    """Print to stdout and flush, so a redirected log shows the trace live."""
    print(msg, flush=True)


def _eprint(msg: str) -> None:
    """Print to stderr and flush, for `ask`, whose stdout is the answer."""
    print(msg, file=sys.stderr, flush=True)


def _tui_available() -> bool:
    """Return whether textual is installed."""
    import importlib.util  # noqa: PLC0415

    return importlib.util.find_spec("textual") is not None


def tui_has_terminal() -> bool:
    """Return whether the TUI can be seen and left: it reads stdin and draws on stderr.

    Stdout counts too, as a redirected one asks for text.

    Returns:
        True when all three standard streams are terminals.
    """
    return all(stream.isatty() for stream in (sys.stdin, sys.stdout, sys.stderr))


def should_spawn_tui(*, tui: bool, interactive: bool, mode: str) -> bool:
    """Return whether the run opens the dashboard TUI, warning when `--tui` cannot run.

    The dashboard needs a real TTY, is for `run` and `plan` (an ask's answer is its
    deliverable), and excludes `-i`.

    Args:
        tui: The `--tui` flag.
        interactive: The `-i` flag.
        mode: The session mode.

    Returns:
        True to open the dashboard.
    """
    if not tui:
        return False
    if interactive or mode not in ("run", "plan"):
        print("[agent6] --tui is not available here; continuing in CLI mode.", file=sys.stderr)
        return False
    if not tui_has_terminal():
        print("[agent6] --tui needs a TTY; continuing in CLI mode.", file=sys.stderr)
        return False
    if not _tui_available():
        print(
            "[agent6] --tui needs 'textual' (part of the base install; this environment"
            " is missing it); continuing in CLI mode.",
            file=sys.stderr,
        )
        return False
    return True


def console_view(mode: str, *, session_id: str) -> console_render.ConsoleView:
    """Build the console view of a session or of a machine's agent state.

    Args:
        mode: The session mode: with no terminal on stderr, a run or a plan is shown on stdout,
            and an ask, whose stdout is the answer, on stderr.
        session_id: The session its notices name, or "" for a machine's state.

    Returns:
        The view, in place of the log where stderr is no terminal.
    """
    terminal = sys.stderr.isatty()
    return console_render.ConsoleView(
        sys.stderr if terminal or mode == "ask" else sys.stdout,
        session_id=session_id,
        replaces_log=not terminal,
    )


def console_stream(*, tui_enabled: bool) -> bool:
    """Return whether a console view shows the session.

    Args:
        tui_enabled: The dashboard owns the terminal.

    Returns:
        False under the TUI and under `AGENT6_STREAM_TO_LOG=1`, which a hub or a parent sets
        for a run it reads through the journal.
    """
    return not tui_enabled and os.environ.get("AGENT6_STREAM_TO_LOG") != "1"


def _take_down(proc: subprocess.Popen[bytes]) -> None:
    """Take the dashboard down after a Ctrl-C: SIGINT, then SIGTERM, then SIGKILL."""
    proc.send_signal(signal.SIGINT)
    try:
        proc.wait(timeout=4)
    except subprocess.TimeoutExpired:
        proc.terminate()
        try:
            proc.wait(timeout=3)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()


class _KeptStream(io.TextIOBase):
    """A console stream whose text waits for the terminal that a dashboard still owns."""

    def __init__(self, stream: TextIO, kept: list[tuple[TextIO, str]]) -> None:
        super().__init__()
        self._stream = stream
        self._kept = kept

    @override
    def write(self, text: str) -> int:
        """Keep the text, in the order of both streams, and return its length.

        Args:
            text: The text.

        Returns:
            The characters taken.
        """
        self._kept.append((self._stream, text))
        return len(text)

    @override
    def isatty(self) -> bool:
        """Return what the stream that prints the text says, so its style is the terminal's."""
        return self._stream.isatty()


class View:
    """The dashboard TUI that a foreground command opens over its session, as a co-process.

    It owns the terminal from `over` to `leave`. It holds the finished session until the operator
    leaves, and starts a follow-up typed there: the command waits for it with no lock held.
    """

    def __init__(
        self, config_paths: tuple[pathlib.Path, ...], budget_flags: Sequence[str] = ()
    ) -> None:
        """Bind the view to its command.

        Args:
            config_paths: The run's `--config` files, which the dashboard loads too.
            budget_flags: The run's budget flags, which each follow-up of the dashboard gets too.
        """
        self._config_paths = config_paths
        self._budget_flags = budget_flags
        self._proc: subprocess.Popen[bytes] | None = None
        self._console = sys.stdout, sys.stderr
        self._kept: list[tuple[TextIO, str]] = []
        self.on_failure: Callable[[], None] | None = None

    @contextlib.contextmanager
    def over(self, session_dir: pathlib.Path, enabled: bool) -> Generator[None]:
        """Run the block under the dashboard.

        The block starts once the dashboard holds its front-end claim, or the dashboard is gone.
        This process's console goes to `<session_dir>/tui_console.log` meanwhile; the TUI tails
        the log and approvals cross the file bridge. What the process prints after the block is
        kept for `leave`, unless the dashboard is gone by then. A spawn failure degrades to a run
        without the TUI.

        Args:
            session_dir: The run's dir.
            enabled: Whether to spawn at all.

        Yields:
            Nothing; the run proceeds inside the block.

        Raises:
            KeyboardInterrupt: The operator interrupted the wait for the dashboard's claim;
                re-raised after the TUI is down.
        """
        opened = self._open(session_dir) if enabled else None
        if opened is None:
            if enabled and self.on_failure is not None:
                self.on_failure()
            yield
            return
        proc, log_fh = opened
        self._console = sys.stdout, sys.stderr
        sys.stdout = sys.stderr = log_fh
        interrupted = False
        try:
            yield
        except KeyboardInterrupt:
            interrupted = True
            raise
        finally:
            # A dashboard gone before the run ended left the terminal silent for the rest of it.
            gone = proc.poll() is not None
            if gone:
                sys.stdout, sys.stderr = self._console
            else:
                self._proc = proc
                out, err = self._console
                sys.stdout = _KeptStream(out, self._kept)
                sys.stderr = _KeptStream(err, self._kept)
            with contextlib.suppress(Exception):
                log_fh.close()
            if gone and not interrupted:
                how = "closed" if proc.returncode == 0 else f"exited with code {proc.returncode}"
                print(
                    f"[agent6] the dashboard {how} before the run ended; the run's console"
                    f" output is in {log_fh.name}",
                    file=sys.stderr,
                )

    def _open(self, session_dir: pathlib.Path) -> tuple[subprocess.Popen[bytes], TextIO] | None:
        """Spawn the dashboard and wait for its claim.

        Args:
            session_dir: The run's dir.

        Returns:
            The process and the file its console goes to; None when it could not start.

        Raises:
            KeyboardInterrupt: The operator interrupted; re-raised after the TUI is down.
        """
        log_fh: TextIO | None = None
        try:
            # Opened before the spawn: a failure after it would orphan a TUI holding the terminal.
            log_fh = (session_dir / "tui_console.log").open("w", encoding="utf-8")
            # -P keeps the workspace off sys.path: a top-level `agent6/` there cannot shadow ours.
            proc = subprocess.Popen(
                [
                    sys.executable,
                    "-P",
                    "-m",
                    "agent6.ui.tui",
                    "--watch",
                    str(session_dir),
                    "--exit-on-end",
                    *(arg for path in self._config_paths for arg in ("--config", str(path))),
                    *notify.dashboard_flags(),
                    *self._budget_flags,
                ],
                env=host_path.agent6_env(),
            )
        except OSError as exc:
            if log_fh is not None:
                log_fh.close()
            print(f"[agent6] could not start TUI ({exc}); continuing without it.", file=sys.stderr)
            return None
        # Wait for the dashboard's claim as long as the dashboard lives: the loop's first approval
        # prompt would otherwise read the terminal the dashboard owns.
        try:
            while proc.poll() is None:
                if process.frontend_is_live(session_dir):
                    notify.dashboard_claimed()
                    break
                time.sleep(0.05)
            else:
                # Only a failure before the claim hands reporting back to the console.
                if self.on_failure is not None:
                    self.on_failure()
        except KeyboardInterrupt:
            _take_down(proc)
            log_fh.close()
            raise
        return proc, log_fh

    def leave(self, label: str) -> None:
        """Wait until the operator leaves the dashboard, then print what was kept for the terminal.

        An interrupt or a SIGTERM takes the dashboard down.

        Args:
            label: The command that ended: `run` or `resume`.
        """
        proc, self._proc = self._proc, None
        if proc is None:
            return
        stands = False
        # The steer handlers of the execution are gone, and the default action would leave the
        # dashboard on the terminal.
        before = signal.signal(signal.SIGTERM, signal.default_int_handler)
        try:
            try:
                proc.wait()
            except KeyboardInterrupt:
                _take_down(proc)
        except KeyboardInterrupt:
            stands = True
        finally:
            signal.signal(signal.SIGTERM, before)
            # Whatever the teardown does, this process gets its console back.
            sys.stdout, sys.stderr = self._console
            for stream, text in self._kept:
                stream.write(text)
                stream.flush()
            self._kept.clear()
        if stands:
            print(f"\n[agent6] {label} had ended; its result stands", file=sys.stderr)

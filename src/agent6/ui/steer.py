# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""Define the steer seam front-ends hand the lifecycle, and its file-bridge form.

The bridge serves surfaces with no controlling terminal; the CLI layers its
SIGINT pause menu on the same shape, `app.frontend.SteerHooks`.
"""

from __future__ import annotations

import contextlib
import dataclasses
import pathlib
import signal
import sys
import threading
from collections.abc import Callable
from typing import Any

from agent6.app.parallel import launch as child_launch
from agent6.sessions import ipc_steer


@dataclasses.dataclass
class SteerState:
    """The steer hooks a front-end hands the lifecycle.

    Attributes:
        requested: A steer is pending at the next boundary.
        clear: Drop the pending request and its answer.
        prompt: Read the steer text, or None when the front-end abandoned the prompt.
        restore: Put the terminal back.
        interrupt: Polled during a streaming call; True aborts it so the prompt runs now.
        reset_stage: Called at each execution entry, so a stage armed in a finished
            execution cannot open a phantom pause; the marker files stay for `--steer`.
        armed: A Ctrl-C pause is armed, which the approval prompt reads as a boundary.
        command_pause: Open an armed terminal pause during a convertible command wait.
        prompt_now: Run the pause menu at once and seed its action as the next
            boundary's answer; a no-op off the terminal.
    """

    requested: Callable[[], bool]
    clear: Callable[[], None]
    prompt: Callable[[], str | None]
    restore: Callable[[], None]
    interrupt: Callable[[], bool]
    reset_stage: Callable[[], None]
    command_pause: Callable[[], None] = dataclasses.field(default=lambda: None)
    armed: Callable[[], bool] = dataclasses.field(default=lambda: False)
    prompt_now: Callable[[], None] = dataclasses.field(default=lambda: None)


def stop_on_sigterm() -> Callable[[], None]:
    """Make SIGTERM stop the run as a Ctrl-C does, and return the restore.

    `timeout`, CI and the kill `agent6 stop` falls back to send it; the default action would
    leave no end in the journal. A handler installs only on the main thread, where Python
    takes signals.

    Returns:
        Puts the previous handler back.
    """
    if threading.current_thread() is not threading.main_thread():
        return lambda: None

    def _handler(signum: int, _frame: Any) -> None:
        if signum == child_launch.PARENT_EXIT_SIGNAL:
            # Linux can signal again as each remaining thread inherits the child and dies.
            signal.signal(signum, signal.SIG_IGN)
            raise child_launch.ParentExited
        raise KeyboardInterrupt

    signals = [signal.SIGTERM]
    if sys.platform == "linux" and child_launch.is_child():
        signals.append(child_launch.PARENT_EXIT_SIGNAL)
    previous = {sig: signal.signal(sig, _handler) for sig in signals}

    def restore() -> None:
        for sig, handler in previous.items():
            with contextlib.suppress(OSError, TypeError, ValueError):
                signal.signal(sig, handler)

    return restore


def file_bridge_steer(session_dir: pathlib.Path) -> SteerState:
    """Return the steer hooks for a run with no controlling terminal.

    Args:
        session_dir: The run's session, which holds the bridge files.

    Returns:
        Hooks with no SIGINT handler; requests and answers travel over the front-end file
        bridge.
    """

    def prompt() -> str | None:
        answer = ipc_steer.read_steer_answer(session_dir)
        # An abandoned prompt clears its request, or the next boundary would block again.
        if answer is None:
            ipc_steer.clear_steer_request(session_dir)
        return answer

    def clear() -> None:
        ipc_steer.clear_steer_answer(session_dir)
        ipc_steer.clear_steer_request(session_dir)

    return SteerState(
        requested=lambda: ipc_steer.steer_request_pending(session_dir),
        clear=clear,
        prompt=prompt,
        restore=stop_on_sigterm(),
        interrupt=lambda: ipc_steer.steer_interrupt_pending(session_dir),
        reset_stage=lambda: None,
    )

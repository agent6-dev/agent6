# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""Mid-run steering: the escalating Ctrl-C handler, the /dev/tty writers."""

from __future__ import annotations

import contextlib
import functools
import io
import os
import pathlib
import signal
import sys
import termios
import threading
from collections.abc import Callable, Generator
from typing import Any, TypedDict

from agent6 import portable, terminal
from agent6.app import frontend
from agent6.sessions import event_log, ipc, ipc_steer, journal_operator, process
from agent6.ui import keymap, notify, steer
from agent6.ui.cli import common, console_render, menu_input, steer_menu
from agent6.viewmodel import policy


@contextlib.contextmanager
def idle_prompt_sigint() -> Generator[None]:
    """Restore the default Ctrl-C for the block, an idle prompt where one press simply raises.

    No step is in flight there, so the escalating handler would lie, PEP 475 would
    retry the interrupted `input()`, and the armed stage would open a phantom menu.

    Yields:
        Nothing; the handler is restored after the block.
    """
    prev = signal.getsignal(signal.SIGINT)
    signal.signal(signal.SIGINT, signal.default_int_handler)
    try:
        yield
    finally:
        signal.signal(signal.SIGINT, prev)


# The controlling terminal, which the writers below reach past a TUI's stream redirect.
TTY_PATH: str = "/dev/tty"


def tty_message(text: str) -> None:
    """Print to the controlling terminal directly, through the same scrubber as stdout."""
    try:
        with open(TTY_PATH, "w", encoding="utf-8") as tty:  # noqa: PTH123
            tty.write(terminal.scrub_terminal_output(text))
            tty.flush()
            return
    except OSError:
        with contextlib.suppress(Exception):
            print(text, file=sys.stderr, flush=True)


def delete_confirmed(what: str, question: str) -> bool:
    """Return whether a delete goes ahead, asking first on the controlling terminal.

    The question goes to the terminal itself, so a redirected stdin or stdout does not skip
    it and piped input is never read as the answer. `sessions remove` and `memory remove` ask here.

    Args:
        what: The lines naming what will go.
        question: The question, without its `[y/N]` suffix.

    Returns:
        True on a yes, or with no controlling terminal so a script keeps working; False
        after printing "nothing was deleted".
    """
    if not portable.has_controlling_tty():
        return True
    if tty_confirm(f"{what}\n{question}"):
        return True
    print("nothing was deleted")
    return False


def tty_confirm(question: str, *, until: Callable[[], bool] | None = None) -> bool | None:
    """Ask a yes-or-no question on the controlling terminal until a line answers it.

    Args:
        question: The question, without its `[y/N]` suffix.
        until: Ends the wait early once it holds.

    Returns:
        Whether the answer is yes, an empty line being a no; None without a terminal, at the
        end of input or once `until` held.
    """
    answer = common.prompt_choice(
        f"{question} {keymap.approval_prompt_suffix(keymap.YES_NO)}",
        read=functools.partial(tty_prompt, fall_back_to_stdin=False, until=until),
    )
    return None if answer is None else answer == "yes"


def tty_prompt(
    text: str,
    *,
    fall_back_to_stdin: bool = True,
    plain: str | None = None,
    until: Callable[[], bool] | None = None,
) -> str | None:
    """Prompt on the controlling terminal directly, like `tty_message`.

    Args:
        text: The prompt.
        fall_back_to_stdin: Prompt on stdin without a controlling terminal; False
            returns None instead, for a caller that must never consume piped stdin.
        plain: The prompt without terminal escapes, for the stdin fallback.
        until: Polled while the prompt waits; once it holds, a partly typed line is
            discarded and the prompt ends.

    Returns:
        The line, or None: no terminal, EOF, or `until` held.
    """
    try:
        # The getpass recipe: a buffered "r+" open needs a seekable stream, which a tty is not.
        fd = os.open(TTY_PATH, os.O_RDWR | os.O_NOCTTY)
        # Type-ahead was aimed at something else: a menu command must not answer an approval.
        with contextlib.suppress(Exception):
            termios.tcflush(fd, termios.TCIFLUSH)
        tty = io.TextIOWrapper(
            io.FileIO(fd, "r+"), encoding="utf-8", errors="replace", write_through=True
        )
    except OSError:
        if not fall_back_to_stdin:
            return None
        try:
            if until is None:
                return common.prompt_input(text if plain is None else plain)
            sys.stdout.write(text if plain is None else plain)
            sys.stdout.flush()
            return menu_input.read_line_until(sys.stdin.fileno(), until)
        except (EOFError, KeyboardInterrupt, OSError, ValueError):
            return None
    try:
        with (
            tty,
            (
                idle_prompt_sigint()
                if threading.current_thread() is threading.main_thread()
                else contextlib.nullcontext()
            ),
        ):
            tty.write(terminal.scrub_terminal_output(text))
            line = menu_input.read_line_until(fd, until)
            if line is None and until is not None:
                # Whatever was typed was aimed at a prompt that is over.
                with contextlib.suppress(Exception):
                    termios.tcflush(fd, termios.TCIFLUSH)
                tty.write("\n")
            return line
    except OSError:
        # The terminal vanished mid-prompt; the text already printed, so no stdin retry.
        return None


def format_session_facts(facts: frontend.SessionFacts) -> str:
    """Return the one-line status the pause banner and Ctrl-Z print, spend first."""
    return (
        f"{facts.spend} · {facts.model}"
        f" · {policy.short_form(facts.isolation, facts.network, facts.run_commands)}"
    )


def _status_suffix(session_facts: Callable[[], frontend.SessionFacts] | None) -> str:
    """Return the indented status line under the pause banner, or "" without facts."""
    if session_facts is None:
        return ""
    return f"          {format_session_facts(session_facts())}\n"


_JOB_CONTROL_HINT = (
    "[agent6] job control is unavailable here; Ctrl-C then /detach keeps it running.\n"
)


class _PauseState(TypedDict):
    """The pause stage and menu state shared by the signal handlers."""

    stage: int
    prompting: bool


def _install_status_signal(
    state: _PauseState, session_facts: Callable[[], frontend.SessionFacts] | None
) -> Any:
    """Install the Ctrl-Z handler: print the run's state and stand down an unopened pause.

    It replaces SIGTSTP's default: a suspended agent's live provider stream is killed
    mid-response by the server, corrupting the run rather than pausing it.

    Args:
        state: The ladder's shared stage dict.
        session_facts: Reads the facts the status line prints.

    Returns:
        The previous handler, or None where the signal does not exist.
    """
    if not hasattr(signal, "SIGTSTP"):
        return None

    def _handler(_signum: int, _frame: Any) -> None:
        """Print the status and cancel a pause whose menu has not opened."""
        line = _status_suffix(session_facts).strip() or "no live facts for this session"
        # An open menu stands on stage 1: its action is the next boundary's answer.
        if state["stage"] == 1 and not state["prompting"]:
            state["stage"] = 0
            tty_message(
                f"\n[agent6] {line}\n[agent6] pause cancelled; the session continues.\n"
                + _JOB_CONTROL_HINT
            )
        else:
            tty_message(f"\n[agent6] {line}\n" + _JOB_CONTROL_HINT)

    return signal.signal(signal.SIGTSTP, _handler)


def install_steer_sigint(  # noqa: C901, PLR0915  # a closure factory over one shared stage dict
    events: event_log.EventSink,
    session_dir: pathlib.Path,
    console_view: console_render.ConsoleView | None = None,
    session_facts: Callable[[], frontend.SessionFacts] | None = None,
    btw_runner: steer_menu.BtwRunner | None = None,
    config_paths: tuple[pathlib.Path, ...] = (),
) -> steer.SteerState:
    """Install the escalating SIGINT handler and return the harness's steer callables.

    The first Ctrl-C pauses during a convertible command wait or at the next boundary;
    the prompt is a front-end's modal when one is live, else the pause menu, else a
    plain prompt on the controlling terminal. The second interrupts the in-flight
    call and prompts now. The third, or one at the prompt itself, stops the run.
    Ctrl-Z prints the status and cancels an unopened pause (`_install_status_signal`).

    Args:
        events: Where the request is journaled.
        session_dir: The run's dir, holding the steer files.
        console_view: The live view, paused for the prompt.
        session_facts: Reads the facts the pause banner prints.
        btw_runner: Starts a btw for the menu.
        config_paths: The invocation's `--config`.

    Returns:
        The steer state; its `restore` puts the previous handlers back.
    """
    state: _PauseState = {"stage": 0, "prompting": False}

    def _handler(_signum: int, _frame: Any) -> None:
        """Climb one stage.

        Raises:
            KeyboardInterrupt: At the prompt, or past stage two: the run stops.
        """
        # A boundary can be a whole model response away, hence the escalation.
        if state["prompting"] or state["stage"] >= 2:
            raise KeyboardInterrupt
        if state["stage"] == 1:
            state["stage"] = 2
            if not process.frontend_is_live(session_dir):
                tty_message(
                    "\n[agent6] interrupting this step. Ctrl-C again to stop the session.\n"
                )
            return
        state["stage"] = 1
        # A stale answer file would answer this prompt; one with a pending request is a live steer.
        if not ipc_steer.steer_request_pending(session_dir):
            ipc_steer.clear_steer_answer(session_dir)
        events.emit(journal_operator.SteerSignalled(source="sigint"))
        # A live front-end prompts in its own modal; its terminal is not scribbled on.
        if not process.frontend_is_live(session_dir):
            when = "the command wait" if ipc.foreground_target(session_dir) else "after this turn"
            tty_message(
                f"\n[agent6] pausing {when}; Ctrl-C again interrupts now\n"
                + _status_suffix(session_facts)
            )

    previous = signal.signal(signal.SIGINT, _handler)
    restore_term = steer.stop_on_sigterm()
    previous_tstp = _install_status_signal(state, session_facts)

    def requested() -> bool:
        """Return whether a Ctrl-C or a front-end's request marker asks for a pause."""
        return state["stage"] >= 1 or ipc_steer.steer_request_pending(session_dir)

    def interrupt() -> bool:
        """Return whether the in-flight call is to be aborted: a double Ctrl-C or `steer --now`."""
        return state["stage"] >= 2 or ipc_steer.steer_interrupt_pending(session_dir)

    def clear() -> None:
        """Reset the stage and the steer files."""
        state["stage"] = 0
        ipc_steer.clear_steer_answer(session_dir)
        ipc_steer.clear_steer_request(session_dir)

    def prompt() -> str | None:
        """Return the steer: an answer already on disk, a front-end's, or the terminal's."""
        seeded = ipc_steer.take_steer_answer(session_dir)
        if seeded is not None:
            return seeded
        if process.frontend_is_live(session_dir):
            answer = ipc_steer.read_steer_answer(session_dir)
            # An abandoned modal: a persisting request would block again at the next boundary.
            if answer is None:
                state["stage"] = 0
                ipc_steer.clear_steer_request(session_dir)
            return answer
        return _menu()

    def _menu(*, during_command: bool = False) -> str | None:
        """Return the terminal's answer: the menu where termios owns the line, else a plain one.

        Args:
            during_command: Whether a command wait opens the prompt. The answer that the steer
                slot holds then stays there and does not end the prompt, and the prompt files
                `/now TEXT` itself.

        Returns:
            The steer action, as `steer_menu.pause_menu` returns it.
        """
        answer = ipc_steer.peek_steer_answer(session_dir) if during_command else None
        held = None if answer is None else (answer, ipc_steer.steer_interrupt_pending(session_dir))
        pause = console_view.pause if console_view is not None else contextlib.nullcontext
        state["prompting"] = True
        try:
            with pause(), notify.pause(session_dir):
                if menu_input.menu_capable():
                    return steer_menu.pause_menu(
                        session_dir,
                        btw_runner=btw_runner,
                        config_paths=config_paths,
                        held=held,
                        during_command=during_command,
                    )
                stop = ipc.TerminalWaitStop(session_dir)
                typed = tty_prompt(
                    "[agent6] paused: [enter] continue · type to steer · /stop · /exit · /detach: ",
                    until=lambda: stop() or steer_menu.steer_arrived(session_dir, held),
                )
                # The prompt's line has ended: a damaged stop record can print below it.
                stop.check()
                if typed is None and steer_menu.steer_arrived(session_dir, held):
                    tty_message("[agent6] a steer arrived from a front-end; taking it\n")
                    return ipc_steer.take_steer_answer(session_dir)
                return steer_menu.pause_line(
                    typed,
                    session_dir,
                    btw_runner=btw_runner,
                    config_paths=config_paths,
                    during_command=during_command,
                )
        finally:
            state["prompting"] = False

    def armed() -> bool:
        """Return whether a pause is armed."""
        return state["stage"] >= 1

    def command_pause() -> None:
        """Open the armed pause on the command's polling path, never over a front-end."""
        if armed() and not process.frontend_is_live(session_dir):
            prompt_now(during_command=True)

    def prompt_now(*, during_command: bool = False) -> None:
        """Open the menu at a command wait or after an operator prompt's answer.

        The pause ends with the menu. An action is filed as the answer the next boundary consumes.

        Args:
            during_command: Whether a command wait opens the menu. The answer that the steer
                slot holds then stays there and the menu stays open over it. The menu then
                files `/now TEXT` itself. `/exit` then also requests the stop that ends the
                command. A line says of any other action filed whether it waits for the
                running command or moves it to the background.
        """
        action = _menu(during_command=during_command)
        state["stage"] = 0
        if action is None or not action.strip():
            return
        verb = action.strip().lower()
        slot = session_dir / ipc_steer.STEER_ANSWER_FILE
        try:
            # The menu took a front-end's steer but left its marker: put the steer back.
            if ipc_steer.steer_request_pending(session_dir) and ipc.publish_answer(slot, action):
                filed = True
            elif (
                during_command
                and verb in ipc_steer.STEER_VERBS
                and ipc_steer.slot_instruction(session_dir)
                and not ipc_steer.displace_slot(session_dir)
            ):
                # A verb would overwrite the instruction filed at the previous pause.
                filed = False
            else:
                # The request marker keeps the action alive across a Ctrl-Z and the next Ctrl-C.
                filed = ipc_steer.submit_steer(session_dir, action)
        except OSError:
            filed = False
        if not filed:
            tty_message("[agent6] could not write the steer request\n")
        elif during_command:
            if verb == "exit":
                # The stop ends the command; the loop finds the filed `exit` and ends `steer_exit`.
                if ipc_steer.submit_steer(session_dir, "abort"):
                    return
                tty_message(f"[agent6] could not write the stop request for {session_dir.name}\n")
            if verb in ipc_steer.STEER_VERBS:
                # A verb ends the execution, which stops every command: no key makes it act sooner.
                said = f"[agent6] /{verb.removeprefix('/')} waits for the running command"
            elif ipc_steer.steer_interrupt_pending(session_dir):
                # The menu took a front-end's urgent steer, which is in the slot again.
                said = steer_menu.STEER_MOVES_COMMAND
            else:
                said = (
                    "[agent6] your steer waits for the running command;"
                    " Ctrl-C, then /background or /stop, acts sooner"
                )
            tty_message(f"{said}\n")

    def restore() -> None:
        """Put the previous SIGINT, SIGTERM and SIGTSTP handlers back."""
        with contextlib.suppress(Exception):
            signal.signal(signal.SIGINT, previous)
        restore_term()
        if previous_tstp is not None:
            with contextlib.suppress(Exception):
                signal.signal(signal.SIGTSTP, previous_tstp)

    def reset_stage() -> None:
        """Disarm without touching the steer files."""
        state["stage"] = 0

    return steer.SteerState(
        requested=requested,
        clear=clear,
        prompt=prompt,
        restore=restore,
        interrupt=interrupt,
        reset_stage=reset_stage,
        armed=armed,
        prompt_now=prompt_now,
        command_pause=command_pause,
    )


def make_steer_state(
    events: event_log.EventSink,
    session_dir: pathlib.Path,
    console_view: console_render.ConsoleView | None = None,
    session_facts: Callable[[], frontend.SessionFacts] | None = None,
    btw_runner: steer_menu.BtwRunner | None = None,
    config_paths: tuple[pathlib.Path, ...] = (),
) -> steer.SteerState:
    """Return the steer state: the SIGINT ladder with a controlling terminal, else the file bridge.

    Args:
        events: Where the request is journaled.
        session_dir: The run's dir.
        console_view: The live view, paused for the prompt.
        session_facts: Reads the facts the pause banner prints.
        btw_runner: Starts a btw for the menu.
        config_paths: The invocation's `--config`.

    Returns:
        The steer state; its `restore` puts the previous signal handlers back.
    """
    try:
        with open("/dev/tty", encoding="utf-8"):  # noqa: PTH123
            pass
    except OSError:
        return steer.file_bridge_steer(session_dir)
    return install_steer_sigint(
        events, session_dir, console_view, session_facts, btw_runner, config_paths
    )

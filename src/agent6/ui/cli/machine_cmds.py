# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""`agent6 machine` lifecycle subcommands: argv adaptation and console rendering.

The read-only commands (list, status, replay, poke, stop, the watch follower) load and
render directly; run and create hand the lifecycle to `app.machine`. The offline authoring
gate is `machine_check`.
"""

from __future__ import annotations

import contextlib
import dataclasses
import difflib
import json
import pathlib
import sys
import time
from typing import Any, TextIO

from agent6 import budget_usage, grammar, json_input, json_shape, paths, terminal
from agent6.app.machine import listing
from agent6.machine import contracts, schema, semantics
from agent6.machine import engine as machine_engine
from agent6.machine import journal as machine_journal
from agent6.sessions import id, layout, process
from agent6.ui import notify
from agent6.ui.cli import answer_cmd, common, console_render, machine_check
from agent6.viewmodel import format
from agent6.viewmodel.machine import logs as machine_logs
from agent6.viewmodel.machine import state as machine_state
from agent6.viewmodel.machine import watch as machine_watch
from agent6.viewmodel.session import status as session_status


def _cmd_machine_list(config_paths: tuple[pathlib.Path, ...]) -> int:
    """List the machines: every instance newest first, then the files no instance ran.

    The rows are `app.machine.listing.machine_rows`, the ones the TUI machines page shows.

    Args:
        config_paths: The `--config FILE` layers, which a file's verdict reads.

    Returns:
        The exit code, 0.
    """
    cwd = pathlib.Path.cwd()
    machines = listing.machine_rows(cwd, paths.state_dir(cwd), config_paths)
    if not machines:
        print('no machines yet. Draft one with `agent6 machine create "<task>"`.')
        return 0
    color = sys.stdout.isatty()
    rows: list[tuple[str, str, str, str, str, str, str]] = []
    for m in machines:
        styled, plain = (
            common.styled_status(m.status, m.reason, color=color) if m.status else ("-", "-")
        )
        rows.append(
            (
                format.format_when(m.mtime) if m.mtime else "-",
                styled,
                plain,
                m.current or "-",
                m.name,
                m.spec,
                m.file_label,
            )
        )
    status_w = max(6, *(len(plain) for _, _, plain, *_ in rows))
    state_w = max(5, *(len(r[3]) for r in rows))
    id_w = max(2, *(len(r[4]) for r in rows))
    spec_w = max(4, *(len(r[5]) for r in rows))
    print(
        f"{'updated':<11}  {'status':<{status_w}}  {'state':<{state_w}}  {'id':<{id_w}}"
        f"  {'spec':<{spec_w}}  file"
    )
    for when, styled, plain, state, name, spec, file in rows:
        pad = " " * (status_w - len(plain))
        print(
            f"{when:<11}  {styled}{pad}  {state:<{state_w}}  {name:<{id_w}}"
            f"  {spec:<{spec_w}}  {file}"
        )
    return 0


def _no_instance_hint(machine_id: str, cwd: pathlib.Path) -> str:
    """Return the next step for a missing-instance error.

    `machine run` takes a file; status, replay, poke, stop and `agent6 attach` take an
    instance id.

    Args:
        machine_id: The argument as given.
        cwd: The repo.

    Returns:
        The hint, starting with a space: for a machine file, the instance id its `machine`
        name matches, or the command to run it, or to check it when it does not load;
        otherwise the closest instance id, or the existing ones and the list and start commands.
    """
    machines = layout.machines_root(paths.state_dir(cwd))
    existing = sorted(p.name for p in machines.iterdir() if p.is_dir()) if machines.is_dir() else []
    candidate = pathlib.Path(machine_id)
    if machine_id.endswith(".asm.toml") or candidate.is_file():
        name = ""
        with contextlib.suppress(schema.MachineError, OSError):
            name = semantics.load_machine(candidate).machine
        if name in existing:
            return (
                f" Did you mean the instance id {name!r}?"
                " (`machine run` takes the FILE; status/replay/poke/stop and"
                " `agent6 attach` take the ID.)"
            )
        if name:
            return f" That is a machine file; run it first with `agent6 machine run {machine_id}`."
        return (
            f" That is a machine file that does not load; see `agent6 machine check {machine_id}`."
        )
    close = difflib.get_close_matches(candidate.name, existing, n=1)
    if close:
        return f" Did you mean {close[0]!r}?"
    available = (
        f" Existing instances: {', '.join(repr(name) for name in existing)}."
        if existing
        else " No instances exist yet."
    )
    return f"{available} `agent6 machine` lists them; `agent6 machine run <file>` starts one."


def machine_instance_root(machine_id: str, cwd: pathlib.Path) -> pathlib.Path | None:
    """Return the instance dir for one leaf id, or None for a path or symlink escape."""
    candidate = pathlib.Path(machine_id)
    if candidate.name != machine_id:
        return None
    machines = layout.machines_root(paths.state_dir(cwd))
    root = machines / machine_id
    try:
        if root.resolve().parent != machines.resolve():
            return None
    except (OSError, RuntimeError):
        return None
    return root


def _existing_machine_root(machine_id: str, cwd: pathlib.Path) -> pathlib.Path | None:
    """Resolve an instance id, printing the shared missing-instance error.

    Args:
        machine_id: The instance id as given.
        cwd: The repo.

    Returns:
        The instance dir, or None after the error.
    """
    root = machine_instance_root(machine_id, cwd)
    if root is not None and root.is_dir():
        return root
    common.error(
        id.live_elsewhere(machine_id, "machine")
        or f"no machine instance {machine_id!r} in repo {cwd}.{_no_instance_hint(machine_id, cwd)}"
    )
    return None


def _recorded_spec(root: pathlib.Path) -> schema.MachineSpec | int:
    """Load the machine an instance recorded, or print why it does not load.

    Args:
        root: The instance dir.

    Returns:
        The machine; else the exit code: 2 for one recorded with the old output keys, which
        names the way out, 1 for any other problem.
    """
    source_path = root / "machine.asm.toml"
    try:
        return semantics.load_machine(source_path)
    except schema.OldOutputKeysError:
        common.refuse(machine_journal.old_keys_refusal(root))
        return 2
    except schema.MachineError as exc:
        return machine_check._fail(source_path, exc.problems)


def _cmd_machine_replay(machine_id: str) -> int:
    """Re-run a machine's journal offline and print the result.

    Args:
        machine_id: The instance.

    Returns:
        The exit code; 1 when the replay ended neither ok nor incomplete.
    """
    cwd = pathlib.Path.cwd()
    root = _existing_machine_root(machine_id, cwd)
    if root is None:
        return 2
    spec = _recorded_spec(root)
    if isinstance(spec, int):
        return spec
    journal = machine_journal.MachineJournal(root)
    try:
        result = machine_engine.drive(spec, journal, None, live=False)
    except (machine_journal.JournalError, contracts.EngineError) as exc:
        common.error(f"{exc}")
        return 1
    print(
        f"{result.status.upper()}: {spec.machine} replayed to {result.state!r}"
        f" after {grammar.plural(result.transitions, 'transition')} ({result.reason})"
    )
    return 0 if result.status in ("ok", "incomplete") else 1


def _armed_wait_tolerant(
    root: pathlib.Path, ms: machine_state.MachineState
) -> tuple[machine_journal.PendingWait | None, str]:
    """Return the armed wait and a note; a corrupt wait.json yields the note instead.

    The readout goes on, as the shared dir word tolerates it (parked, keep streaming),
    instead of the `JournalError` aborting the command.

    Args:
        root: The instance dir.
        ms: The machine state.

    Returns:
        The armed wait (None when none is armed) and ""; for a corrupt wait.json, None
        and the error text.
    """
    try:
        return machine_state.armed_wait(root, ms), ""
    except machine_journal.JournalError as exc:
        return None, str(exc)


def _cmd_machine_status(machine_id: str) -> int:
    """Print an instance's state, current wait and recent history.

    Args:
        machine_id: The instance.

    Returns:
        The exit code; 1 when the journal cannot be read.
    """
    cwd = pathlib.Path.cwd()
    root = _existing_machine_root(machine_id, cwd)
    if root is None:
        return 2
    spec = _recorded_spec(root)
    if isinstance(spec, int):
        return spec
    journal = machine_journal.MachineJournal(root)
    try:
        result = machine_engine.drive(spec, journal, None, live=False)
        events = journal.read()
        snapshot = journal.latest_snapshot()
    except (machine_journal.JournalError, contracts.EngineError) as exc:
        common.error(f"{exc}")
        return 1
    ms = machine_state.fold_machine(spec, events)
    pending, pending_note = _armed_wait_tolerant(root, ms)

    # The probes own the status word and its reason for every surface; parked beats alive.
    probes = machine_state.probe_instance(root, ms)
    alive = probes.alive
    spend, inflight_state = machine_logs.machine_spend(events, root, alive=alive)
    word = probes.status_word(ms)
    # Read before the first print: git's first call loads the config, which can refuse.
    notes = (
        # The armed record is the wait a poke wakes; a timed one wakes on its own under a worker.
        machine_state.wait_line(machine_id, pending.state, pending.wake_at, alive=alive)
        if pending is not None
        else "",
        f"pending wait: unreadable ({pending_note})" if pending_note else "",
        machine_state.work_line(cwd, spec, ms, alive=alive),
    )

    print(f"machine: {spec.machine} (v{spec.version})")
    if alive and word == "running":
        running_in = f", running {inflight_state!r}" if inflight_state else ""
        print(f"  status: running (worker pid {process.read_worker_pid(root)} alive){running_in}")
    else:
        # The list's label; a live worker held on a prompt also says where to answer it.
        where = " (answer it in the TUI machine view or the web page)"
        held = where if probes.execution.blocked_in else ""
        print(f"  status: {format.status_label(word, probes.reason(ms))}{held}")
    print(f"  state: {result.state!r}")
    print(f"  transitions: {result.transitions}")
    cached = (
        f", cache_r={spend.cache_read_tokens} tok, cache_w={spend.cache_write_tokens} tok"
        if spend.cache_read_tokens or spend.cache_write_tokens
        else ""
    )
    print(
        f"  spend: {budget_usage.format_usd(spend.usd, partial=spend.partial)}"
        f" (in={spend.input_tokens} tok, out={spend.output_tokens} tok{cached})"
    )
    for note in filter(None, notes):
        print(f"  {note}")
    poked, poke_payload = journal.read_pending_poke()
    if poked:
        shown = "bare" if poke_payload is None else json.dumps(poke_payload, ensure_ascii=False)
        print(f"  poke pending: {shown}")
    if snapshot is not None and snapshot.blackboard:
        print("  blackboard:")
        for key, value in snapshot.blackboard.items():
            print(f"    {key} = {json.dumps(value, ensure_ascii=False)}")
    step_events = [e for e in events if isinstance(e, machine_journal.StepEvent)]
    if step_events:
        print("  recent steps:")
        for event in step_events[-5:]:
            line = format.format_transition(
                event.seq, event.state, event.label, event.goto, machine_state.fact_detail(event)
            )
            print(f"    {line}")
    return 0


def _cmd_machine_poke(
    machine_id: str, *, data: str | None = None, message: str | None = None
) -> int:
    """Send a signal to a parked machine's armed wait.

    Args:
        machine_id: The instance.
        data: The payload as text, if any.
        message: A message for the wake, if any.

    Returns:
        The exit code; 2 when the machine has ended or has no armed wait.
    """
    cwd = pathlib.Path.cwd()
    root = _existing_machine_root(machine_id, cwd)
    if root is None:
        return 2
    # An ended machine consumes no signals, so the wake reply would be a lie: refuse.
    ok, refusal = machine_state.verb_answer(root, machine_id, "poke")
    if not ok or refusal:
        common.refuse(f"{refusal}")
        return 2
    journal = machine_journal.MachineJournal(root)
    if message is not None:
        payload: Any = message
    elif data is not None:
        try:
            payload = json_input.loads(data, parse_constant=json_input.refuse_constant)
        except json_input.JSONDepthError as exc:
            common.error(f"--data {exc.problem}")
            return 2
        except ValueError as exc:  # NaN and Infinity too
            common.error(f"--data is not valid JSON: {exc}")
            return 2
    else:
        payload = None
    try:
        journal.poke(payload)
    except machine_journal.JournalError as exc:
        common.error(f"{exc}")
        return 1
    carried = "" if payload is None else " (with payload)"
    print(f"poked {machine_id}: it will wake on its next signal check{carried}")
    return 0


def _cmd_machine_stop(machine_id: str) -> int:
    """Write the durable stop marker for a running machine.

    The engine parks at its next transition boundary (or wakes out of a sleep) without
    journaling an end, so the instance stays resumable. A machine that is not running gets
    the note and exit 0, as `agent6 stop` answers, and no marker to ambush the next run.

    Args:
        machine_id: The instance.

    Returns:
        The exit code.
    """
    cwd = pathlib.Path.cwd()
    root = _existing_machine_root(machine_id, cwd)
    if root is None:
        return 2
    ok, answer = machine_state.verb_answer(root, machine_id, "stop")
    if not ok:
        common.refuse(f"{answer}")
        return 2
    if answer:
        print(f"[agent6] {answer}", file=sys.stderr)
        return 0
    machine_journal.write_stop_request(root)
    print(f"stop requested: {machine_id} parks at its next transition boundary")
    return 0


def _render_overview(ms: machine_state.MachineState) -> str:
    """Return the state list with the current and visited states marked, from the shared fold."""
    lines = [f"machine: {ms.machine} (v{ms.version})  initial={ms.initial}", "states:"]
    for s in ms.states:
        mark = s.mark
        lines.append(f"  {mark} {s.name:<22} [{s.kind}]")
    return "\n".join(lines)


def _watch_liveness_exit(
    root: pathlib.Path, machine_id: str, ms: machine_state.MachineState
) -> tuple[int, str, TextIO] | None:
    """Return the watch's exit code and last line when nothing will ever append to the journal.

    Parked (an armed `--exit-on-wait` wait, no worker), dead (the worker died and left its pid)
    or stopped (an operator stop and an unwound error leave the same dir, since the worker
    clears its pid on every unwound exit). Routed through `machine_word_for_dir`, the one owner
    of the status words, so watch agrees with status, the TUI and the web.

    Args:
        root: The instance dir.
        machine_id: The instance.
        ms: The machine state.

    Returns:
        The exit code, the line and its stream, or None while a live worker may still write,
        one blocked in a foreground wait included.
    """
    word = machine_state.machine_word_for_dir(ms, root)
    current = next((st.name for st in ms.states if st.is_current), "?")
    if word == "waiting" and not process.worker_is_alive(root):
        line = (
            f"\nWAITING in {current!r} with no worker running: resume with"
            f" `agent6 machine run {machine_id}`; a poke wakes it on that run:"
            f" agent6 machine poke {machine_id} [--message TEXT]"
        )
        return 0, line, sys.stdout
    lost = {
        "stopped": "no worker is running and the machine has not ended",
        "dead": format.dead_run_note("dead", "")[0],
    }.get(word)
    if lost is None:
        return None
    resume = f"resume with `agent6 machine run {machine_id}`"
    return 1, f"\n{word.upper()} in {current!r}: {lost}; {resume}", sys.stderr


@dataclasses.dataclass(slots=True)
class _Follower:
    """What a machine watch prints as it follows an instance.

    Attributes:
        machine_id: The instance.
        root: The instance dir.
        cursor: What was printed already.
        view: The conversation of the newest agent state; None before the machine enters one.
        poke_shown: The poke command was printed; a machine that polls waits many times.
    """

    machine_id: str
    root: pathlib.Path
    cursor: machine_watch.MachineWatchCursor
    view: console_render.ConsoleView | None = None
    poke_shown: bool = False

    def show(self, ms: machine_state.MachineState) -> None:
        """Print what happened since the last poll.

        An agent state's last words come before the transition they led to: the journal holds
        the transition only once they are in the state's log.

        Args:
            ms: The machine state, folded before the log is read.
        """
        self._converse()
        for t in self.cursor.new_transitions(ms):
            self._say(f"  {t.line}")
        for n in self.cursor.new_notifications(ms):
            # The bell and a desktop notification, so an operator watching over ssh is alerted.
            bell = "\a" if sys.stdout.isatty() else ""
            message = terminal.escape_unprintable(f"[{n.level}] {n.state}: {n.message}")
            self._say(f"{bell}  {message}")
            notify.desktop_notify(f"agent6: {ms.machine}", n.message)
        newest, switched = self.cursor.advance_log(self.root)
        if switched and newest is not None:
            self.close()
            name = newest.parent.name
            print(f"  -- agent state: {name} --", file=sys.stderr)
            self.view = console_render.ConsoleView(
                sys.stdout, session_id=f"{self.machine_id} · {name.split('-', 1)[-1]}"
            )
            self._converse()

    def name_poke(self, ms: machine_state.MachineState) -> None:
        """Print the poke command the first time the machine is seen in a wait."""
        if self.poke_shown or _armed_wait_tolerant(self.root, ms)[0] is None:
            return
        self.poke_shown = True
        with self.view.pause() if self.view is not None else contextlib.nullcontext():
            print(
                "[agent6] poke a waiting machine from another shell: "
                f"agent6 machine poke {self.machine_id} [--message TEXT]",
                file=sys.stderr,
            )

    def _say(self, line: str) -> None:
        """Print a line of the machine's own, clear of the conversation's spinner."""
        if self.view is not None:
            self.view.notice(line)
        else:
            print(line, flush=True)

    def _converse(self) -> None:
        """Show what the state's log gained, then the prompts it left without an answer."""
        log, view = self.cursor.log_path, self.view
        if log is None or view is None:
            return
        asked: dict[str, dict[str, object]] = {}
        for line in self.cursor.read_log_lines():
            try:
                event = json.loads(line)
            except ValueError:
                continue
            if not json_shape.is_object(event):
                continue
            kind = event.get("type")
            if kind in session_status.OPERATOR_PROMPT_EVENTS:
                asked[str(event.get("id"))] = event
                if event.get("wait") is False:
                    continue  # the view would name `agent6 answer`, which takes no machine
            elif kind in session_status.OPERATOR_ANSWER_EVENTS:
                asked.pop(str(event.get("id")), None)
            elif kind == "session.stop":
                # Without its time the view announces no end: the machine goes on.
                event = {k: v for k, v in event.items() if k != "ts"}
            view.feed(event)
        for event in asked.values() if process.worker_is_alive(log.parent) else ():
            view.notice(answer_cmd.prompt_text(log.parent, event, machine=self.machine_id))

    def close(self) -> None:
        """End the conversation's spinner, so what prints next has the line to itself."""
        if self.view is not None:
            self.view.close()


def _follow(
    follower: _Follower, spec: schema.MachineSpec, journal: machine_journal.MachineJournal
) -> tuple[int, str, TextIO]:
    """Print what a machine does until it ends, stalls or the operator leaves.

    Args:
        follower: The printer, its cursor past what the overview showed.
        spec: The machine.
        journal: Its journal.

    Returns:
        The exit code, the last line and its stream.
    """
    try:
        while True:
            ms = machine_state.fold_machine(spec, journal.read())
            follower.show(ms)
            if ms.ended is not None:
                line = (
                    f"\n{ms.ended.status.upper()}: ended in {ms.ended.state!r} after"
                    f" {ms.ended.transitions} transitions ({ms.ended.reason})"
                )
                return (0 if ms.ended.status == "ok" else 1), line, sys.stdout
            if (end := _watch_liveness_exit(follower.root, follower.machine_id, ms)) is not None:
                if end[0] and follower.view is not None:
                    # No session.stop settled the call the worker died on.
                    follower.view.settle_dead("the worker died")
                return end
            follower.name_poke(ms)
            time.sleep(0.5)
    except KeyboardInterrupt:
        return 0, "\n[agent6] watch: stopped.", sys.stderr
    finally:
        follower.close()


def _cmd_machine_watch(machine_id: str) -> int:
    """Follow a running machine: the overview, each transition, each agent state's conversation.

    Read-only. Exits when no worker is live (parked, stopped or dead), when the instance ended,
    or on Ctrl-C.

    Args:
        machine_id: The instance.

    Returns:
        The exit code.
    """
    root = _existing_machine_root(machine_id, pathlib.Path.cwd())
    if root is None:
        return 2
    spec = _recorded_spec(root)
    if isinstance(spec, int):
        return spec
    journal = machine_journal.MachineJournal(root)
    try:
        ms = machine_state.fold_machine(spec, journal.read())
        print(_render_overview(ms), flush=True)
        if ms.ended is not None:
            print(f"\n{ms.ended.status.upper()}: ended in {ms.ended.state!r} ({ms.ended.reason})")
            return 0 if ms.ended.status == "ok" else 1
        if (end := _watch_liveness_exit(root, machine_id, ms)) is None:
            print("\n[agent6] watching (Ctrl-C to stop)...", file=sys.stderr)
            cursor = machine_watch.MachineWatchCursor(seen_steps=len(ms.transitions))
            cursor.seed_notifications(ms)  # history already rendered by the overview
            end = _follow(_Follower(machine_id, root, cursor), spec, journal)
    except machine_journal.JournalError as exc:
        # The same degradation `machine status` gives a corrupt journal, never a traceback.
        common.error(f"{exc}")
        return 1
    code, line, stream = end
    print(line, file=stream)
    return code

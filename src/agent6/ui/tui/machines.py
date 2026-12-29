# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""The Machines page: browse, view, run, watch and create state machines.

Run and Create shell out to `agent6 machine run|create`, detached; View parses the
machine file in-process, the one reason ui depends on `agent6.machine`.
"""

from __future__ import annotations

import json
import os
import pathlib
from collections.abc import Callable
from typing import Any, ClassVar, override

from agent6.viewmodel.machine import logs as machine_logs
from agent6.viewmodel.machine import watch as machine_watch

try:
    import textual
    from rich import text as rich_text
    from textual import app as textual_app
    from textual import binding as textual_binding
    from textual import containers, events, screen
    from textual import timer as textual_timer
    from textual import widgets as textual_widgets
    from textual.notifications import SeverityLevel
except ImportError as e:  # pragma: no cover - clear runtime message
    raise ImportError(
        "agent6 TUI requires the 'textual' package (part of the base install)."
        " Reinstall agent6, or `pip install textual`."
    ) from e

from agent6 import budget_usage, json_shape, paths, terminal
from agent6.app.machine import listing
from agent6.machine import graph, schema, semantics
from agent6.machine import journal as machine_journal
from agent6.sessions import ipc_steer, layout, process
from agent6.ui import keymap, notify, spawn
from agent6.ui.tui import app as tui_app
from agent6.ui.tui import composer, forms, menubar, modals, screen_chrome, theme
from agent6.ui.tui import prompts as tui_prompts
from agent6.viewmodel import events as viewmodel_events
from agent6.viewmodel import format, policy, transcript
from agent6.viewmodel.machine import state as machine_state

_VERB_ACTIONS: dict[str, machine_state.MachineVerb] = {
    "steer": "steer",
    "poke": "poke",
    "stop": "stop",
}

# The Machines list's poll cadence, the session list's.
_LIST_POLL_S = 4.0


def _list_drafts(agent6_dir: pathlib.Path) -> list[pathlib.Path]:
    """Return the machine-create draft dirs, newest first."""
    drafts = layout.bucket_dir(agent6_dir, "machines")
    if not drafts.is_dir():
        return []
    out = [p for p in drafts.iterdir() if p.is_dir()]
    out.sort(key=lambda p: p.stat().st_mtime if p.exists() else 0.0, reverse=True)
    return out


def _discrete_log_line(evt: dict[str, object], *, in_flight: bool = False) -> rich_text.Text | None:
    """Return a compact line for a non-streaming agent-log event, or None to skip it.

    Args:
        evt: The event.
        in_flight: The turn is still open; only then is a model.call marked as thinking,
            since a replayed finished turn would otherwise read as live.

    Returns:
        The line for a model call, a tool call or a tool result; None for any other event.
    """
    t = evt.get("type")
    if t == "model.call":
        mark = " thinking…" if in_flight else ""
        return rich_text.Text(
            f"  → {evt.get('actor', '')}/{evt.get('model', '')}{mark}", style="cyan"
        )
    if t == "tool.call":
        args = json.dumps(viewmodel_events.call_args(evt), default=str)
        if len(args) > 80:
            args = args[:77] + "…"
        call = terminal.escape_unprintable(f"{evt.get('name', '')} {args}")
        return rich_text.Text(f"  {transcript.CALL} {call}", style="yellow")
    if t == "tool.result":
        ok = viewmodel_events.tool_result_ok(evt.get("ok"))
        mark = "✓" if ok else "✗"
        return rich_text.Text(f"  {mark} {evt.get('summary', '')}", style="green" if ok else "red")
    return None


class MachineWatchScreen(composer.ApprovalKeys, screen_chrome.ScreenChrome, screen.Screen[None]):
    """The live view of a machine: its states, each transition, the agent state's conversation.

    Polls every 0.5s. While open it is an answer front-end for the instance: the
    current agent state's approvals dock as the run views' answer row and its
    questions open from the Machine menu.
    """

    HELP_TITLE: ClassVar = "agent6 machine: keys & actions"
    MENUS: ClassVar = (
        menubar.Menu("File", (menubar.MenuItem("Back", "close"),)),
        menubar.Menu(
            "Machine",
            (
                menubar.MenuItem("Steer the running state…", "steer"),
                menubar.MenuItem("Message a waiting machine…", "poke"),
                menubar.MenuItem(keymap.ANSWER_QUESTION, "answer_question"),
                menubar.MenuItem("Stop at the next transition…", "stop", danger=True),
            ),
        ),
        menubar.Menu(
            "Help",
            (
                menubar.MenuItem("Keys & actions", "help"),
                menubar.MenuItem("Command palette", "command_palette"),
            ),
        ),
    )
    COMMANDS: ClassVar = screen.Screen.COMMANDS | {screen_chrome.MenuCommands}
    FOOTER: ClassVar = (
        ("steer", "Steer"),
        ("poke", "Message"),
        ("stop", "Stop"),
        ("help", "Help"),
        ("close", "Back"),
    )
    BINDINGS: ClassVar = [
        *menubar.menu_bindings("machine watch", MENUS, footer=FOOTER),
        *composer.APPROVAL_KEY_BINDINGS,
    ]
    APPROVAL_DOCK_BEFORE: ClassVar = "Footer"
    APPROVAL_FOCUS_AFTER: ClassVar = "#mw-states"
    APPROVAL_LOST: ClassVar = tui_prompts.MACHINE_ANSWER_LOST
    CSS = (
        theme.PALETTE_CSS
        + """
    MachineWatchScreen { layers: base; }
    #mw-head { height: auto; border: round $primary; padding: 0 1; }
    #mw-states { width: 32%; border: round $primary; }
    #mw-log { width: 1fr; border: round $primary; padding: 0 1; }
    """
    )

    def __init__(
        self, instance_dir: pathlib.Path, spec: schema.MachineSpec, repo: pathlib.Path
    ) -> None:
        super().__init__()
        self._root = instance_dir
        self._spec = spec
        self._repo = repo
        self._journal = machine_journal.MachineJournal(instance_dir)
        self._cursor = machine_watch.MachineWatchCursor()
        # The streamed text the log has yet to show, and the kind of delta it came as.
        self._pending = self._streaming = ""
        self._conversation = transcript.TranscriptFold()  # tells whose words a delta holds
        self._ended = False
        # Every verb's refusal, read once per poll: the footer, the keys and the prompt gate agree.
        self._refusals = machine_state.machine_verb_refusals(self._root, self._root.name)
        # The newest state log, folded incrementally, one fold per poll.
        self._execution_fold = machine_logs.NewestExecutionFold()
        self._prompts = tui_prompts.PromptDispatcher(
            self.app,
            answerable=self._answerable,
            lost=tui_prompts.MACHINE_ANSWER_LOST,
            menu="Machine",
        )
        self._end_notified = False
        self._steer_open = False
        self._poll_timer: textual_timer.Timer | None = None  # the 0.5s poll, started on mount

    @override
    def compose(self) -> textual_app.ComposeResult:
        """Yield the menu bar, the header, the state table beside the log, and the footer."""
        yield menubar.MenuBar(self.MENUS)
        yield textual_widgets.Static(id="mw-head")
        with containers.Horizontal():
            yield textual_widgets.DataTable(id="mw-states", cursor_type="none")
            yield textual_widgets.RichLog(
                id="mw-log", wrap=True, min_width=0, markup=False, highlight=False
            )
        yield screen_chrome.Footer()

    def on_mount(self) -> None:
        """Fill the state table, claim the instance as a front-end, seed the cursor and poll."""
        table = self.query_one("#mw-states", textual_widgets.DataTable)
        table.add_column(" ", key="mark")
        table.add_column("state", key="state")
        table.add_column("kind", key="kind")
        for name, state in self._spec.states.items():
            table.add_row("", name, state.kind, key=name)
        # The dir may not exist yet when watching a just-spawned run.
        paths.mkdir_for_real_user(self._root)
        # A per-process claim; concurrent web and TUI watchers each hold their own.
        process.register_frontend(self._root, os.getpid())
        try:
            events: list[Any] = self._journal.read()
        except machine_journal.JournalError:
            events = []  # the first poll surfaces the corruption in the header
        seeded = machine_state.fold_machine(self._spec, events)
        self._cursor.seed_notifications(seeded)
        # An end that predates the open is history, not news.
        self._end_notified = seeded.ended is not None
        self._poll()
        self._poll_timer = self.set_interval(0.5, self._poll)

    def on_unmount(self) -> None:
        """Drop this process's front-end claim."""
        process.unregister_frontend(self._root, os.getpid())

    def _current_state_dir(self) -> pathlib.Path | None:
        """Return the current agent state's dir, where its answer files live."""
        log = machine_logs.newest_state_log(self._root)
        return log.parent if log is not None else None

    def action_close(self) -> None:
        """Pop the screen, or exit when `agent6 attach --tui` mounted it on the base screen."""
        if len(self.app.screen_stack) > 2:
            self.app.pop_screen()
        else:
            self.app.exit()

    @override
    def check_action(self, action: str, parameters: tuple[object, ...]) -> bool | None:
        """Return None to dim a verb's footer key where the viewmodel gate refuses it."""
        verb = _VERB_ACTIONS.get(action)
        if verb is None or not self._refusals[verb]:
            return super().check_action(action, parameters)
        return None

    def on_key(self, event: events.Key) -> None:
        """Show a dimmed verb's refusal on keypress, using the CLI's note for a stop."""
        verb = self._verb_for_key(event.key)
        if verb is None or not self._refusals[verb]:
            return
        event.prevent_default()
        event.stop()
        self._explain_refusal(verb)

    def on_click(self, event: events.Click) -> None:
        """Show a dimmed footer key's refusal on click; the footer alone would only ring."""
        widget = event.widget
        action = getattr(widget, "action", None)
        if widget is None or not widget.has_class("-disabled") or not isinstance(action, str):
            return
        verb = _VERB_ACTIONS.get(action)
        if verb is not None and self._refusals[verb]:
            self._explain_refusal(verb)

    def _explain_refusal(self, verb: machine_state.MachineVerb) -> None:
        """Notify the verb's refusal; a stop's is a note, not a warning."""
        severity: SeverityLevel = "information" if verb == "stop" else "warning"
        self.app.notify(self._refusals[verb], severity=severity, timeout=6.0)

    def _verb_for_key(self, key: str) -> machine_state.MachineVerb | None:
        """Return the machine verb the key is bound to in BINDINGS."""
        for binding in self.BINDINGS:
            if isinstance(binding, textual_binding.Binding) and binding.key == key:
                return _VERB_ACTIONS.get(binding.action)
        return None

    def _set_refusals(self, refusals: dict[machine_state.MachineVerb, str]) -> None:
        """Take the poll's reading; the footer repaints on any verb's edge."""
        changed = any(bool(refusals[v]) != bool(self._refusals[v]) for v in _VERB_ACTIONS.values())
        self._refusals = refusals
        if changed:
            self.refresh_bindings()

    def _steerable(self) -> bool:
        """Return whether a steer reaches an open agent state, per the poll's refusals."""
        return not self._refusals["steer"]

    def _answerable(self) -> bool:
        """Return whether an answer reaches the worker, read fresh since it can die mid-prompt."""
        return not machine_state.machine_verb_refusal(self._root, self._root.name, "answer")

    def action_steer(self) -> None:
        """Drop a steer request and open the steer box for the current agent state."""
        ok, refusal = machine_state.verb_answer(self._root, self._root.name, "steer")
        if not ok or refusal:
            self.app.notify(refusal, severity="warning", timeout=6.0)
            return
        state_dir = self._current_state_dir()
        if state_dir is None or self._steer_open:
            self.app.notify("no agent state to steer", severity="warning", timeout=4.0)
            return
        ipc_steer.clear_steer_answer(state_dir)
        if not ipc_steer.request_steer(state_dir):
            self.app.notify("could not write the steer request", severity="warning", timeout=4.0)
            return
        self._steer_open = True
        self.app.push_screen(modals.SteerModal(), self._on_steer(state_dir))

    def _on_steer(self, state_dir: pathlib.Path) -> Callable[[str | None], None]:
        """Return the steer modal's callback: it re-reads the gate, writes, and says what it did."""

        def cb(answer: str | None) -> None:
            self._steer_open = False
            refusal = machine_state.machine_verb_refusal(self._root, self._root.name, "steer")
            if refusal:
                self.app.notify(refusal, severity="warning", timeout=6.0)
                return
            if answer and answer.strip().lower() == "abort":
                if ipc_steer.submit_steer(state_dir, answer):
                    self.app.notify(f"stop requested for {state_dir.name}", timeout=4.0)
                else:
                    self.app.notify(
                        f"could not write the stop request for {state_dir.name}", severity="warning"
                    )
                return
            ipc_steer.write_steer_answer(state_dir, answer or "")
            self.app.notify(
                "steer sent; the agent state reads it at its next step"
                if answer
                else "nothing sent; the agent state goes on",
                timeout=4.0,
            )

        return cb

    def action_stop(self) -> None:
        """Confirm, then ask the machine to park at its next transition; it stays resumable."""
        if not self._stop_allowed():
            return
        name = self._root.name
        self.app.push_screen(
            modals.ConfirmModal(
                f"Stop {name}?",
                f"It parks at its next transition, and `agent6 machine run {name}` resumes it.",
                confirm_label="Stop",
                danger=True,
            ),
            self._on_stop_confirm,
        )

    def _on_stop_confirm(self, confirmed: bool | None) -> None:
        """Write the stop request, re-reading the gate since the worker can end meanwhile."""
        if not confirmed or not self._stop_allowed():
            return
        machine_journal.write_stop_request(self._root)
        self.app.notify("stop requested; the machine parks at its next boundary", timeout=4.0)

    def _stop_allowed(self) -> bool:
        """Return whether a stop reaches a live worker; say why when it does not."""
        ok, answer = machine_state.verb_answer(self._root, self._root.name, "stop")
        if answer:
            self.app.notify(answer, severity="information" if ok else "warning", timeout=6.0)
        return ok and not answer

    def action_answer_question(self) -> None:
        """Open the current agent state's oldest pending question whose dialog is closed."""
        state_log = self._execution_fold.log
        prompts = self._prompts
        if (
            state_log is None
            or prompts is None
            or not prompts.open_pending(state_log.parent, self._execution_fold.state)
        ):
            self.app.notify("no pending question", timeout=4.0)

    def action_poke(self) -> None:
        """Open the message box for a waiting machine."""
        ok, refusal = machine_state.verb_answer(self._root, self._root.name, "poke")
        if not ok or refusal:
            self.app.notify(refusal, severity="warning", timeout=6.0)
            return
        self.app.push_screen(
            modals.TextInputModal("Send a message to the machine (poke):", "message…"),
            self._on_poke,
        )

    def _on_poke(self, message: str | None) -> None:
        """Write the poke, re-reading the gate since the wait can close while the modal is open."""
        if message is None:
            return
        refusal = machine_state.machine_verb_refusal(self._root, self._root.name, "poke")
        if refusal:
            self.app.notify(refusal, severity="warning", timeout=6.0)
            return
        try:
            self._journal.poke(message or None)
        except OSError as exc:
            self.app.notify(f"could not write the poke: {exc}", severity="warning", timeout=6.0)
            return
        self.app.notify("poked", timeout=3.0)

    def _flush_pending(self) -> None:
        """Write the rest of the streamed text; the next piece starts a new block."""
        if text := self._pending.rstrip():
            self.query_one("#mw-log", textual_widgets.RichLog).write(
                rich_text.Text(text, style="dim")
            )
        self._pending = ""

    def _write_full_rows(self) -> None:
        """Write the streamed text's full rows, holding its last row for the words to come.

        The log is append-only, so a row written short would stay short.
        """
        log = self.query_one("#mw-log", textual_widgets.RichLog)
        text, width = self._pending.rstrip(), log.scrollable_content_region.width
        if not text or not width:  # no width before the first layout
            return
        *rows, last = rich_text.Text(text, style="dim").wrap(self.app.console, width)
        if rows:
            log.write(rich_text.Text("\n").join(rows))
            self._pending = last.plain + self._pending[len(text) :]

    def _poll(self) -> None:
        """Fold the journal and repaint the header, the markers, the log, the prompts."""
        if self._ended:
            return
        try:
            events = self._journal.read()
            ms = machine_state.fold_machine(self._spec, events)
        except machine_journal.JournalError as exc:
            # Shown and kept polling: an append may heal or end the run.
            self.query_one("#mw-head", textual_widgets.Static).update(
                rich_text.Text(f"journal unreadable: {exc}")
            )
            return

        # One probe per poll feeds the header, the footer and the keys; a park or a worker death
        # flips a verb with no MachineEnd, so the footer follows every verb's edge.
        previous_log = self._execution_fold.log
        if self._execution_fold.refresh(self._root) != previous_log:
            self.sync_approval(None)  # Prompt ids are local to a state.
        probes = machine_state.probe_instance(
            self._root, ms, execution=self._execution_fold.execution()
        )
        self._set_refusals(probes.refusals(self._root.name, ms))
        # A parked instance reads "waiting", so a paused machine never looks busy.
        if ms.ended is not None:
            status = f"ended: {ms.ended.status} ({ms.ended.reason})"
        else:
            label = format.status_label(probes.status_word(ms), probes.reason(ms))
            status = f"{label}   current: {ms.current}"
        # A machine runs unattended against the USD ceiling, so the header carries its spend.
        spend, _in_flight = machine_logs.machine_spend(
            events, self._root, alive=process.worker_is_alive(self._root)
        )
        cost = budget_usage.format_usd(spend.usd, partial=spend.partial)
        head = (
            f"machine: {ms.machine}   {status}   transitions: {len(ms.transitions)}   spend: {cost}"
        )
        if probes.wait is not None:
            # This screen's Message key pokes, so the line leaves out the poke command.
            head += "\n" + machine_state.wait_line(
                self._root.name,
                probes.wait.state,
                probes.wait.wake_at,
                alive=probes.alive,
                include_poke=False,
            )
        if line := machine_state.work_line(self._repo, self._spec, ms, alive=probes.alive):
            head += "\n" + line
        self.query_one("#mw-head", textual_widgets.Static).update(rich_text.Text(head))
        table = self.query_one("#mw-states", textual_widgets.DataTable)
        for s in ms.states:
            mark = s.mark
            table.update_cell(s.name, "mark", mark)

        # Ended before the log renders, so the final agent state shows no live thinking line.
        if ms.ended is not None and not self._ended:
            self._ended = True
        live = not self._ended and self._steerable()
        self._follow_log(ms, live=live)
        self._dispatch_notifications(ms)
        self._dispatch_prompts(live=live)

    def _follow_log(self, ms: machine_state.MachineState, *, live: bool) -> None:
        """Write what the machine's states did since the last poll, in the order they did it.

        Args:
            ms: The machine's fold.
            live: The machine runs, so more of the open model call's text can follow.
        """
        log = self.query_one("#mw-log", textual_widgets.RichLog)
        # The state followed so far ends its log before its transition is journaled.
        self._render_log_lines(log, live=live)
        for t in self._cursor.new_transitions(ms):
            self._flush_pending()
            log.write(rich_text.Text(t.line, style="bold"))
        newest, switched = self._cursor.advance_log(self._root)
        if switched:
            self._flush_pending()
            if newest is not None:
                log.write(
                    rich_text.Text(f"-- agent state: {newest.parent.name} --", style="cyan bold")
                )
            self._render_log_lines(log, live=live)
        if live:
            self._write_full_rows()
        else:
            self._flush_pending()

    def _dispatch_notifications(self, ms: machine_state.MachineState) -> None:
        """Notify each new machine.notify in-app and on the desktop, and the end once."""
        for n in self._cursor.new_notifications(ms):
            sev: SeverityLevel = (
                "warning" if n.level == "warn" else "error" if n.level == "error" else "information"
            )
            self.app.notify(n.message, title=f"{ms.machine} · {n.state}", severity=sev, timeout=8.0)
            notify.desktop_notify(f"agent6: {ms.machine}", n.message)
        ended = ms.ended
        if ended is not None and not self._end_notified:
            self._end_notified = True
            self.app.notify(
                ended.reason,
                title=f"{ms.machine} {ended.status}",
                severity="information" if ended.status == "ok" else "error",
                timeout=8.0,
            )
            notify.desktop_notify(f"agent6: {ms.machine} {ended.status}", ended.reason)

    def _dispatch_prompts(self, *, live: bool) -> None:
        """Dock the agent state's open approval and announce pending questions.

        Only while the machine runs: a parked or ended instance's fold still carries an
        unanswered prompt, but nothing would poll the answer.

        Args:
            live: The machine runs; False clears the docked approval.
        """
        state_log = self._execution_fold.log
        if not live or state_log is None:
            self.sync_approval(None)
            return
        state = self._execution_fold.state
        current = self.open_approval(state)
        line = (
            policy.approval_line(
                state.targets.current, current.scope, current.prompt, current.sandbox
            )
            if current is not None
            else ""
        )
        self.sync_approval(current, policy_line=line)
        prompts = self._prompts
        if prompts is not None:
            prompts.dispatch(state_log.parent, state)

    @override
    def approval_dir(self) -> pathlib.Path:
        """Return the newest agent state's dir."""
        state_log = self._execution_fold.log
        return state_log.parent if state_log is not None else self._root

    @override
    def approval_live(self) -> bool:
        """Return whether an answer reaches the worker, read fresh at the answer."""
        return self._answerable()

    @override
    def approval_answered(self, verdict: str) -> None:
        """Drop the answered row before the next poll, so a second key press reaches nothing."""
        self.sync_approval(None)

    def _render_log_lines(self, log: textual_widgets.RichLog, *, live: bool) -> None:
        """Render the state log's new complete lines: deltas accumulate, discrete events write.

        The end of a model call, and the change from thinking to answer, end a block of text.

        Args:
            log: The log pane.
            live: The machine runs, so its open model call is marked as thinking.
        """
        batch: list[dict[str, object]] = []
        for raw in self._cursor.read_log_lines():
            try:
                evt = json.loads(raw)
            except json.JSONDecodeError:
                continue
            if json_shape.is_object(evt):
                batch.append(evt)
        # The last unclosed model.call is the only turn that can be in flight.
        open_call = -1
        for i, evt in enumerate(batch):
            if evt.get("type") == "model.call":
                open_call = i
            elif evt.get("type") == "model.result":
                open_call = -1
        for i, evt in enumerate(batch):
            etype = evt.get("type")
            self._conversation.feed(evt)
            if etype in ("model.thinking_delta", "model.text_delta"):
                if not self._conversation.speaks(evt):
                    continue
                if etype != self._streaming:
                    self._flush_pending()
                    self._streaming = str(etype)
                text = str(evt.get("text", ""))
                self._pending = (
                    self._pending + text if self._pending.strip() else f"  {text.lstrip()}"
                )
                continue
            discrete = _discrete_log_line(evt, in_flight=live and i == open_call)
            if discrete is not None or etype == "model.result":
                self._flush_pending()
            if discrete is not None:
                log.write(discrete)


def machine_detail_text(path: pathlib.Path) -> str:
    """Return a parsed machine as text: name, initial, states, validation and the graph.

    Args:
        path: The machine file.

    Returns:
        The text, or the load error itself so a half-written file never crashes the page.
    """
    try:
        spec = semantics.load_machine(path)
    except (schema.MachineError, OSError) as exc:
        return f"failed to load {path.name}:\n\n{exc}"
    lines = [
        f"machine: {spec.machine}",
        f"initial: {spec.initial}",
        "",
        f"states ({len(spec.states)}):",
    ]
    # `state.kind` is the user word the watch screen and the web detail show.
    lines.extend(f"  {name}  ({state.kind})" for name, state in spec.states.items())
    lines.append("")
    lines.append("semantics: OK  (`agent6 machine check` also lints the bundle's scripts)")
    lines += ["", "graph (mermaid):", graph.render_mermaid(spec)]
    return "\n".join(lines)


class MachineDetailScreen(screen.Screen[None]):
    """The read-only view of one parsed machine."""

    CSS = """
    MachineDetailScreen { background: $surface; }
    #machine-detail-title {
        dock: top; height: 1; padding: 0 1; background: $panel; text-style: bold;
    }
    #machine-detail-body { height: 1fr; padding: 0 1; }
    #machine-detail-body Static { pointer: text; }  /* selectable text: I-beam */
    """

    BINDINGS: ClassVar = [
        textual_binding.Binding("escape", "close", "Back", key_display="Esc/q"),
        textual_binding.Binding("q", "close", "Back", show=False),
    ]

    def __init__(self, path: pathlib.Path) -> None:
        super().__init__()
        self._path = path

    @override
    def compose(self) -> textual_app.ComposeResult:
        """Yield the title, the scrollable text and the footer."""
        yield textual_widgets.Static(f"machine · {self._path.name}", id="machine-detail-title")
        with containers.VerticalScroll(id="machine-detail-body"):
            yield textual_widgets.Static(
                rich_text.Text(machine_detail_text(self._path))
            )  # plain Text: no markup parsing
        yield screen_chrome.Footer()

    def on_mount(self) -> None:
        """Focus the text for keyboard scrolling."""
        self.query_one("#machine-detail-body", containers.VerticalScroll).focus()

    def action_close(self) -> None:
        """Close the view."""
        self.dismiss()


class CreateMachineModal(screen.ModalScreen[str]):
    """Ask for the task a machine is authored from; the result is the text, "" on cancel."""

    CSS = (
        forms.FORM_CSS
        + """
    CreateMachineModal { align: center middle; }
    #create-box {
        width: 80%; max-width: 100; height: auto;
        border: round $accent; padding: 1 2; background: $surface;
    }
    /* The new-task composer, so a machine is described in the same box a run
       is: multi-line, Enter drafts, Ctrl-J adds a line. */
    #create-input { margin-top: 1; }
    #create-hint { color: $text-muted; padding-top: 1; }
    """
    )

    BINDINGS: ClassVar = [textual_binding.Binding("escape", "cancel", "Cancel", show=False)]

    @override
    def compose(self) -> textual_app.ComposeResult:
        """Yield the box: the heading, the composer and the hint."""
        with containers.Container(id="create-box"):
            text = rich_text.Text()
            text.append("Create a machine\n\n", style="bold")
            text.append("Describe the loop, and agent6 drafts a .asm.toml in this repo.")
            yield textual_widgets.Static(text)
            yield composer.SteerInput(id="create-input")
            yield textual_widgets.Static(
                "e.g. nightly: pull, run tests, open an issue on failure", id="create-hint"
            )

    def on_mount(self) -> None:
        """Put the composer in draft mode and focus it."""
        bar = self.query_one("#create-input", composer.SteerInput)
        bar.set_mode(mode="draft")
        bar.focus()

    def on_steer_input_submitted(self, message: composer.SteerInput.Submitted) -> None:
        """Return the task text."""
        self.dismiss(message.text.strip())

    def action_cancel(self) -> None:
        """Return "" for a cancel."""
        self.dismiss("")


class MachinesScreen(screen_chrome.ScreenChrome, screen.Screen[None]):
    """The list of authored machines and their instances, with view, run, watch and create."""

    CSS = (
        theme.PALETTE_CSS
        + """
    MachinesScreen { layers: base dropdown; }
    #machines { height: 1fr; border: round $primary; background: $surface; }
    #machines:focus { border: round $accent; }
    #machines > .datatable--header { background: $panel; color: $foreground; text-style: bold; }
    #machines > .datatable--cursor { background: transparent; color: $foreground; }
    #machines:focus > .datatable--cursor {
        background: $primary 40%; color: $text; text-style: bold;
    }
    """
    )
    MENUS: ClassVar = (
        menubar.Menu(
            "File",
            (
                menubar.MenuItem("Back", "close"),
                menubar.MenuItem("Quit", "quit"),
            ),
        ),
        menubar.Menu(
            "Machines",
            (
                menubar.MenuItem("View", "view"),
                menubar.MenuItem("Run…", "run"),
                menubar.MenuItem("Resume…", "resume"),
                menubar.MenuItem("Restart…", "restart"),
                menubar.MenuItem("Watch", "watch"),
                menubar.MenuItem("Create…", "create"),
                menubar.MenuItem("Refresh", "refresh"),
            ),
        ),
        menubar.Menu(
            "View",
            (
                menubar.MenuItem("Theme…", "choose_theme"),
                menubar.MenuItem("Copy method…", "choose_copy_method"),
            ),
        ),
        menubar.Menu(
            "Help",
            (
                menubar.MenuItem("Keys & actions", "help"),
                menubar.MenuItem("Command palette", "command_palette"),
            ),
        ),
    )
    FOOTER: ClassVar = (
        ("view", "View"),
        ("run", "Run"),
        ("resume", "Resume"),
        ("restart", "Restart"),
        ("watch", "Watch"),
        ("create", "Create"),
        ("refresh", "Refresh"),
        ("help", "Help"),
        ("close", "Back"),
    )
    BINDINGS: ClassVar = menubar.menu_bindings("machines", MENUS, footer=FOOTER)
    COMMANDS: ClassVar = screen.Screen.COMMANDS | {screen_chrome.MenuCommands}
    HELP_TITLE: ClassVar = "agent6 machines: keys & actions"
    HELP_HINTS: ClassVar = ("Enter opens the selected machine",)

    def __init__(
        self,
        agent6_dir: pathlib.Path,
        repo_cwd: pathlib.Path,
        config_paths: tuple[pathlib.Path, ...] = (),
    ) -> None:
        super().__init__()
        self.agent6_dir = agent6_dir  # the per-repo state dir; drafts live under it
        self.repo_cwd = repo_cwd
        self.config_paths = config_paths
        self._machines: list[listing.MachineRow] = []

    @override
    def compose(self) -> textual_app.ComposeResult:
        """Yield the menu bar, the table and the footer."""
        yield menubar.MenuBar(self.MENUS)
        yield textual_widgets.DataTable(id="machines")
        yield screen_chrome.Footer()

    def on_mount(self) -> None:
        """Set the table's columns and load the rows."""
        table = self.query_one("#machines", textual_widgets.DataTable)
        table.border_title = "machines"
        table.cursor_type = "row"
        table.add_columns("machine", "status", "state", "updated", "states", "spec", "file")
        self._reload()
        self.set_interval(_LIST_POLL_S, self._poll)

    def on_screen_resume(self) -> None:
        """Reload on return from a pushed screen: a machine started from here has a new row."""
        self._reload()

    def _poll(self) -> None:
        """Reload while the list is the top screen; a rebuild under a dialog would shift rows."""
        if self.app.screen is self:
            self._reload()

    def _reload(self) -> None:
        """Fill the table with the rows `agent6 machine` lists and count them in the title.

        The cursor stays on the machine and file it was on, wherever its row moved.
        """
        table = self.query_one("#machines", textual_widgets.DataTable)
        selected = self._selected_row()
        table.clear()
        self._machines = listing.machine_rows(self.repo_cwd, self.agent6_dir, self.config_paths)
        for row in self._machines:
            status = (
                rich_text.Text(
                    format.status_label(row.status, row.reason),
                    style=theme.status_style(row.status),
                )
                if row.status
                else rich_text.Text("-")  # a file no instance ran
            )
            table.add_row(
                rich_text.Text(row.name),
                status,
                row.current or "-",
                format.format_when(row.mtime) if row.mtime else "-",
                row.states,
                row.spec,
                rich_text.Text(row.file_label),
            )
        table.show_cursor = table.row_count > 0
        if selected is not None:
            keys = [(row.name, row.file) for row in self._machines]
            names = [row.name for row in self._machines]
            if (selected.name, selected.file) in keys:
                table.move_cursor(row=keys.index((selected.name, selected.file)))
            elif selected.name != "-" and selected.name in names:  # its file appeared or went
                table.move_cursor(row=names.index(selected.name))
        # An empty table alone reads as still loading, so the title says none exist.
        n = len(self._machines)
        tally = (
            "no machines yet (c creates one)" if not n else f"{n} machine{'' if n == 1 else 's'}"
        )
        self.app.sub_title = f"machines · {self.repo_cwd.name} · {tally}"
        self.refresh_bindings()  # an emptied table highlights no row

    def _selected_row(self) -> listing.MachineRow | None:
        """Return the row under the cursor."""
        table = self.query_one("#machines", textual_widgets.DataTable)
        if self._machines and 0 <= table.cursor_row < len(self._machines):
            return self._machines[table.cursor_row]
        return None

    def _selected(self) -> pathlib.Path | None:
        """Return the selected row's authored file; None when the instance's file is gone."""
        row = self._selected_row()
        return row.file if row is not None else None

    @override
    def check_action(self, action: str, parameters: tuple[object, ...]) -> bool | None:
        """Show the starts the selected row offers and dim verbs that need a selection.

        Args:
            action: The action's name, from a key binding or a menu item.
            parameters: The action's arguments, unused.

        Returns:
            True for an available action, False to hide a start, or None to dim an action.
        """
        del parameters
        if action in ("run", "resume", "restart"):
            row = self._selected_row()
            if row is None:
                return None if action == "run" else False
            return action.capitalize() in row.start_actions
        if action == "view":
            return True if self._selected() is not None else None
        if action == "watch":
            row = self._selected_row()
            return True if row is not None and row.status else None
        return True

    def on_data_table_row_highlighted(
        self, _event: textual_widgets.DataTable.RowHighlighted
    ) -> None:
        """Re-ask check_action for the new selection."""
        self.refresh_bindings()

    def on_data_table_row_selected(self, _event: textual_widgets.DataTable.RowSelected) -> None:
        """Open the parsed view on Enter, which the table consumes before any binding."""
        self.action_view()

    def action_view(self) -> None:
        """Open the selected machine's parsed view."""
        path = self._selected()
        if path is not None:
            self.app.push_screen(MachineDetailScreen(path))

    def action_run(self) -> None:
        """Start a machine that has not run."""
        self._confirm_start("Run")

    def action_resume(self) -> None:
        """Continue the stopped machine from its journal."""
        self._confirm_start("Resume")

    def action_restart(self) -> None:
        """Start the stopped machine from its initial state."""
        self._confirm_start("Restart")

    def _confirm_start(self, label: str) -> None:
        row = self._selected_row()
        if row is None or row.file is None or label not in row.start_actions:
            return
        path = row.file
        restart = label == "Restart"
        note = "Archives the previous run and starts from the initial state. " if restart else ""
        self.app.push_screen(
            modals.ConfirmModal(
                f"{label} machine {row.name}?",
                note + "Opens the live watch view. The run keeps going if you close the view.",
                confirm_label=label,
                danger=restart,
            ),
            self._on_run_confirm(path, restart=restart),
        )

    def _on_run_confirm(
        self, path: pathlib.Path, *, restart: bool = False
    ) -> Callable[[bool | None], None]:
        """Return the confirm's callback, which loads the spec and spawns the run."""

        def cb(confirmed: bool | None) -> None:
            if not confirmed:
                return
            try:
                spec = semantics.load_machine(path)
            except schema.MachineError as exc:
                self.app.notify(f"cannot load {path.name}: {exc}", severity="error", timeout=8.0)
                return
            self._spawn_machine_run(
                self.app,
                path,
                layout.machines_root(self.agent6_dir) / spec.machine,
                restart=restart,
            )

        return cb

    @textual.work(thread=True)
    def _spawn_machine_run(
        self,
        app: textual_app.App[object],
        path: pathlib.Path,
        instance: pathlib.Path,
        *,
        restart: bool,
    ) -> None:
        """Spawn `machine run` detached, off the UI thread, and report back.

        Started means the child wrote its pid as the instance's worker.pid, right after
        taking the machine lock; a refusal exits before that and its stderr lands here.

        Args:
            app: The app, bound on the UI thread; a screen dismissed mid-spawn has no parent.
            path: The machine file.
            instance: The instance dir the child claims.
            restart: Archive the previous run before starting.
        """
        err = spawn.start_machine(self.repo_cwd, path, instance, self.config_paths, restart=restart)
        app.call_from_thread(self._machine_run_started, path, err, restart=restart)

    def _machine_run_started(self, path: pathlib.Path, err: str, *, restart: bool) -> None:
        """Open the watch on the started run, or show the refusal."""
        if err:
            if restart:
                self.app.push_screen(modals.TextModal(f"Could not restart {path.name}", err))
            else:
                self.app.notify(err, severity="error", timeout=8.0)
            return
        self._open_watch(path)

    def action_watch(self) -> None:
        """Open the watch on the selected instance, from the file or the source it recorded."""
        row = self._selected_row()
        if row is None or not row.status:
            return
        if row.file is not None:
            self._open_watch(row.file)
            return
        instance = layout.machines_root(self.agent6_dir) / row.name
        self._open_watch(instance / "machine.asm.toml")

    def _open_watch(self, path: pathlib.Path) -> None:
        """Push the watch screen for the machine at the path."""
        try:
            spec = semantics.load_machine(path)
        except schema.MachineError as exc:
            self.app.notify(f"cannot load {path.name}: {exc}", severity="error", timeout=8.0)
            return
        instance = layout.machines_root(self.agent6_dir) / spec.machine
        self.app.push_screen(MachineWatchScreen(instance, spec, self.repo_cwd))

    def action_create(self) -> None:
        """Ask for a task and author a machine from it."""
        self.app.push_screen(CreateMachineModal(), self._on_create)

    def _on_create(self, task: str | None) -> None:
        """Spawn the create for a non-empty task."""
        if task:
            self._spawn_machine_create(self.app, task)

    @textual.work(thread=True)
    def _spawn_machine_create(self, app: textual_app.App[object], task: str) -> None:
        """Spawn `machine create` detached, off the UI thread, and report the draft dir.

        The hub then opens the dashboard on the draft, so the authoring run is
        watchable live; the create keeps running detached.

        Args:
            app: The app, bound on the UI thread; a screen dismissed mid-spawn has no parent.
            task: What the machine should do.
        """
        draft_dir, error = spawn.spawn_and_locate(
            [*spawn.agent6_argv(self.config_paths), "machine", "create", "--", task],
            self.repo_cwd,
            before=set(_list_drafts(self.agent6_dir)),
            list_dirs=lambda: _list_drafts(self.agent6_dir),
        )
        app.call_from_thread(self._machine_created, draft_dir, error)

    def _machine_created(self, draft_dir: pathlib.Path | None, error: str) -> None:
        """Hand the draft dir to the hub loop, which opens the dashboard on it."""
        if draft_dir is not None:
            self.app.exit(draft_dir)
        else:
            self.app.notify(
                error or "Could not start machine create.", severity="error", timeout=8.0
            )

    def action_refresh(self) -> None:
        """Reload the rows."""
        self._reload()

    def action_quit(self) -> None:
        """Quit the app."""
        self.app.exit()

    def action_close(self) -> None:
        """Return to the hub."""
        self.dismiss()


class _MachineWatchApp(theme.PlainNotify, theme.MuxPointerShapes, textual_app.App[None]):
    """The one-screen host `agent6 attach <machine> --tui` runs the watch view in."""

    TITLE = "agent6"
    CSS = (
        theme.PALETTE_CSS
        + """
    * { scrollbar-size-vertical: 1; scrollbar-size-horizontal: 1; }  /* match the other apps */
    /* The one-row footer has no room for a scrollbar, which would replace every hint. */
    Footer { scrollbar-size-vertical: 0; scrollbar-size-horizontal: 0; }
    Input, TextArea { pointer: text; }
    """
    )

    def __init__(
        self, instance_dir: pathlib.Path, spec: schema.MachineSpec, repo: pathlib.Path
    ) -> None:
        super().__init__()
        self._instance = instance_dir
        self._spec = spec
        self._repo = repo

    def on_mount(self) -> None:
        """Apply the saved theme and push the watch screen."""
        theme.setup_theme(self)
        self.push_screen(MachineWatchScreen(self._instance, self._spec, self._repo))


def run_machine_watch_tui(
    instance_dir: pathlib.Path, spec: schema.MachineSpec, repo: pathlib.Path
) -> int:
    """Return 0 once the operator leaves the watch view over an instance; a crash raises."""
    tui_app.run_view(_MachineWatchApp(instance_dir, spec, repo))
    return 0

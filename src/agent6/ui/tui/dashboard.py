# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""The run dashboard: the panes, their keys and menus, and the coalesced repaint.

`Agent6TUI` owns the data plane and pushes this screen.
"""

from __future__ import annotations

import contextlib
import pathlib
import subprocess
from typing import TYPE_CHECKING, ClassVar, cast, override

try:
    import textual
    from rich import markup
    from rich import text as rich_text
    from textual import app, containers, events, layout, screen
    from textual import widgets as textual_widgets
    from textual.css import query
    from textual.scroll_view import ScrollView
    from textual.widget import Widget
except ImportError as e:  # pragma: no cover - clear runtime message
    raise ImportError(
        "agent6 TUI requires the 'textual' package (part of the base install)."
        " Reinstall agent6, or `pip install textual`."
    ) from e

from agent6 import terminal
from agent6.graph import order
from agent6.ui import keymap, path_completion
from agent6.ui.tui import (
    clipboard,
    composer,
    conversation,
    dashboard_children,
    dashboard_header,
    dashboard_tasks,
    diff_pane,
    forms,
    logview,
    menubar,
    modals,
    review,
    screen_chrome,
    settings,
    theme,
)
from agent6.ui.tui import prompts as tui_prompts
from agent6.viewmodel import events as viewmodel_events
from agent6.viewmodel import format, tail, transcript, transcript_style
from agent6.viewmodel.session import records, state

if TYPE_CHECKING:
    from agent6.ui.tui import app as tui_app

# The tool calls the inline table shows; the RowSelected handler maps rows through the same window.
_TOOL_TABLE_ROWS = 20
_TOOL_MARK = {None: "…", True: "✓", False: "✗"}

# Below this terminal height the dashboard is compact.
_COMPACT_ROWS = 28
_PANE_ROWS = ("head", "tools", "body")
_PANE_MIN = 4  # Two content lines inside the frame.


def _tool_verdict(call: records.ToolCallView) -> bool | None:
    """Return the handler verdict, counting a nonzero command exit as a failure."""
    return call.ok and call.exit_code in (None, 0)


class DashboardScreen(composer.ApprovalKeys, screen_chrome.ScreenChrome, screen.Screen[None]):
    """The dashboard panes: tasks, the live stream, the tool table, the log, the diff, the composer.

    Presentation only: it renders the app's folded state and sends run control back
    through the app.
    """

    CSS = """
    /* Top row: the task graph is usually a few nodes, so it stays compact beside
       the model's live output. */
    #top { height: auto; max-height: 8; padding: 0 1; border: round $primary; }
    /* A short terminal keeps the run's lines and drops their frame. */
    DashboardScreen.-compact #top { border: none; max-height: 3; }
    /* A folded row keeps zero height so Tab can reach it and unfold it. */
    #summary { display: none; height: 1; padding: 0 1; color: $text-muted; }
    DashboardScreen.-compact #summary { display: block; }
    DashboardScreen.-compact #head, DashboardScreen.-compact #tools,
    DashboardScreen.-compact #body { height: 0; }
    /* Keep two task lines and their frame when focus leaves the graph. */
    DashboardScreen.-compact #head.-has-tasks { height: 4; }
    DashboardScreen.-compact #tools { border: none; scrollbar-size: 0 0; }
    DashboardScreen.-compact.-show-tools #tools, DashboardScreen.-compact #tools.-maximized {
        border: round $primary; scrollbar-size: 1 1;
    }
    DashboardScreen.-compact.-show-tools #tools:focus { border: round $accent; }
    DashboardScreen.-compact.-show-head #head, DashboardScreen.-compact.-show-tools #tools,
    DashboardScreen.-compact.-show-body #body, DashboardScreen.-compact #tools.-maximized {
        height: 1fr;
    }
    #head { height: 28%; }
    #plan { width: 32%; border: round $primary; }
    #stream { width: 1fr; border: round $primary; padding: 0 1; }
    /* The tool table spans the full width so all four columns stay visible. */
    #tools { height: 20%; border: round $primary; }
    /* Maximized, a pane fills the screen instead of holding its resting size;
       textual tags the maximized widget with `-maximized`. The tool table drops
       its 20% height; the task graph drops its 32% width (else it stays a
       narrow column when maximized). */
    #tools.-maximized { height: 1fr; }
    #plan.-maximized { width: 1fr; }
    /* Log and diff share the remaining rows; either maximizes full-screen. */
    #body { height: 1fr; }
    #log { width: 1fr; border: round $primary; }
    #diff { width: 1fr; border: round $primary; padding: 0 1; }
    /* The stream body fills its scroll pane so long content scrolls; it is
       selectable text, so the pointer shows an I-beam over it. */
    #stream-body { width: 1fr; height: auto; pointer: text; }
    /* One card background everywhere. Tree/DataTable/RichLog default to $surface
       but the Static-based stream/diff panes are transparent (screen background),
       so set it explicitly to keep every card the same. */
    #top, #plan, #stream, #tools, #log, #diff, #dash-input { background: $surface; }
    /* Uniform resting border (matches the home table + config card); the focused
       panel goes $accent. */
    #plan:focus, #stream:focus, #tools:focus, #log:focus, #diff:focus { border: round $accent; }
    """

    COMMANDS: ClassVar = screen.Screen.COMMANDS | {screen_chrome.MenuCommands}
    APPROVAL_DOCK_BEFORE: ClassVar = "#dash-completions"
    APPROVAL_FOCUS_AFTER: ClassVar = "#dash-input"
    HELP_HINTS: ClassVar = (
        "Tab focuses a pane · PgUp/PgDn, Home/End scroll it",
        "Enter on a tool row opens its full detail",
        "Pickers: ↑↓ highlight · Space selects",
    )

    # Plain child keys are not priority bindings so the composer can take the same letters.
    MENUS: ClassVar = (
        menubar.Menu(
            "File",
            (
                menubar.MenuItem("Back", "to_hub", priority=True),
                menubar.MenuItem("Quit", "quit_hub", priority=True),
            ),
        ),
        menubar.Menu(
            "Session",
            (
                menubar.MenuItem("Message child…", "message_child"),
                menubar.MenuItem("Stop child…", "stop_child", danger=True),
                menubar.MenuItem("Retire task…", "retire_task"),
                *composer.RUN_MENU.items,
            ),
        ),
        menubar.Menu(
            "View",
            (
                menubar.MenuItem("Next pane", "focus_next_pane"),
                menubar.MenuItem("Prev pane", "focus_prev_pane"),
                menubar.MenuItem("Maximize pane", "fullscreen"),
                *menubar.SCROLL_ITEMS,
                menubar.MenuItem("Full log…", "view_logs"),
                menubar.MenuItem(keymap.FINDINGS, "view_findings", priority=True),
                menubar.MenuItem("Copy selection", "copy", priority=True),
                menubar.MenuItem("Conversation…", "toggle_dashboard", priority=True),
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
        ("message_child", "Message child"),
        ("stop_child", "Stop child"),
        ("retire_task", "Retire task"),
        ("toggle_dashboard", "Conversation"),
        ("copy", "Copy"),
        ("history_search", "History"),
        ("to_hub", "Back"),
    )
    BINDINGS: ClassVar = [
        *menubar.menu_bindings("dashboard", MENUS, footer=FOOTER),
        *composer.APPROVAL_KEY_BINDINGS,  # an open approval answers from any non-text focus
    ]

    @property
    def diff(self) -> diff_pane.DiffPane:
        """The diff pane."""
        return self.query_one("#diff", diff_pane.DiffPane)

    def on_diff_pane_commit_changed(self, _event: diff_pane.DiffPane.CommitChanged) -> None:
        """Repaint for the newly selected commit."""
        self.render_state()

    def _details_state(self, s: records.SessionState) -> tuple[records.SessionState, str]:
        """Return the state the task tree and the cost line show, and its "as of" suffix.

        Args:
            s: The app's live fold.

        Returns:
            The selected commit's state and ` · as of turn N`, else the live fold and "".
        """
        sha = self.diff.commit_sel
        if not sha:
            return s, ""
        if self._commit_state is None or self._commit_state[0] != sha:
            at = state.fold_until_commit(tail.tail_events(self._tui.logs_path, follow=False), sha)
            if at is None:
                return s, ""
            self._commit_state = (sha, at)
        at = self._commit_state[1]
        return at, f" · as of turn {at.commits[-1].turn}"

    @override
    def check_action(self, action: str, parameters: tuple[object, ...]) -> bool | None:
        """Enable what the row's child takes, and ask the app about the rest of the Session menu.

        Args:
            action: The menu or binding action.
            parameters: Arguments passed to the action.

        Returns:
            True for an available action, None to dim it or False to hide it.
        """
        if action == "retire_task":
            return self._retirable_task() is not None
        if action in ("message_child", "stop_child"):
            table = self.query_one_optional(dashboard_children.ChildTable)
            child = table.selected_child if table is not None else None
            if child is None:
                return False
            return True if action in dashboard_children.actions_of(child) else None
        if action in composer.RUN_ACTIONS:
            return cast("tui_app.Agent6TUI", self.app).check_action(action, parameters)
        return super().check_action(action, parameters)

    def __init__(self, *, prompts: tui_prompts.PromptDispatcher | None = None) -> None:
        super().__init__()
        self._prompts = prompts
        # A task selected in the tree filters the tools, the log and the diff to it.
        self._selected_task_id: str | None = None
        self._log_filter: str | None = None  # what the append-only log shows; a change re-renders
        self._last_log_count = 0
        self._visible_tools: tuple[records.ToolCallView, ...] = ()  # the tool rows on screen now
        # What each pane last rendered: the fold keeps untouched fields identical, so `is` says
        # nothing to redo, and a burst never rebuilds the tree and table per event.
        self._rendered_tools: tuple[object, object] | None = None
        self._commit_state: tuple[str, records.SessionState] | None = (
            None  # the fold as of the commit
        )

    @property
    def _tui(self) -> tui_app.Agent6TUI:
        """The app; only Agent6TUI pushes this screen."""
        return cast("tui_app.Agent6TUI", self.app)

    @override
    def compose(self) -> app.ComposeResult:
        """Yield the menu bar, the header, the three pane rows, the composer and the footer."""
        yield menubar.MenuBar(self.MENUS)
        yield dashboard_header.RunHeader()
        yield dashboard_children.ChildTable(self._tui.session_dir)
        yield textual_widgets.Static("", id="summary")  # compact only: the folded rows in one line
        with containers.Horizontal(id="head"):
            yield dashboard_tasks.TaskTree()
            with forms.ScrollPane(id="stream"):
                yield textual_widgets.Static("", id="stream-body")
        yield textual_widgets.DataTable(id="tools", cursor_type="row")
        with containers.Horizontal(id="body"):
            # markup=False: raw tool args would parse as markup. auto_scroll off: render_state
            # keeps the bottom itself. max_lines is the state's window, so the pane stays gapless.
            yield textual_widgets.RichLog(
                id="log",
                highlight=False,
                markup=False,
                wrap=False,
                auto_scroll=False,
                max_lines=state.MAX_LOG_TAIL,
            )
            yield diff_pane.DiffPane(self._tui.session_dir, id="diff")
        yield composer.SteerCompletions(id="dash-completions")  # command hints while typing `/…`
        yield composer.ResumeOptions(id="dash-resume")  # while resuming
        yield composer.SteerInput(
            config_paths=self._tui.config_paths,
            # A live run has its own preset, whatever is picked for the next execution.
            preset=lambda: (
                "" if self._tui.session_controllable() else self._tui.resume_picks.preset
            ),
            session=lambda: self._tui.session_dir,
            id="dash-input",
            workspace=lambda: path_completion.session_workspace(
                pathlib.Path.cwd(), self._tui.config_paths, self._tui.session_dir
            ),
        )
        yield screen_chrome.Footer()

    @override
    def process_layout(self, placements: layout.ArrangeResult) -> layout.ArrangeResult:
        """Make room for children and the dock in proportion to what each pane can spare.

        Args:
            placements: Textual's vertical layout, excluding the one-line footer.

        Returns:
            The placements with the dock and composer below the resized panes.
        """
        panes = [p for p in placements if p.widget.id in _PANE_ROWS]
        if self.has_class("-compact") or len(panes) != len(_PANE_ROWS):
            return placements
        head, tools, body = panes
        start = self.children.index(body.widget) + 1
        end = self.children.index(self.query_one(self.APPROVAL_DOCK_BEFORE))
        dock = self.children[start:end]
        dock_height = sum(p.region.height for p in placements if p.widget in dock)
        squeezed = body.region.height < _PANE_MIN and self.query_one("#children").display
        if not dock_height and not squeezed:
            return placements

        fixed = sum(p.region.height for p in placements if p.widget.id not in _PANE_ROWS)
        room = self.size.height - 1 - fixed
        extra = room - len(panes) * _PANE_MIN
        if extra < 0:
            return placements

        # Count only rows above the minimum: log and diff can start short even without the dock.
        spare = max(extra + dock_height, head.region.height + tools.region.height - 2 * _PANE_MIN)
        heights = {
            p.widget.id: _PANE_MIN + (p.region.height - _PANE_MIN) * extra // spare
            for p in (head, tools)
        }
        heights["body"] = room - sum(heights.values())
        y = 0
        result: layout.ArrangeResult = []
        for p in placements:
            height = heights.get(p.widget.id, p.region.height)
            result.append(p._replace(region=p.region._replace(y=y, height=height)))
            y += height
        return result

    def on_resize(self, _event: events.Resize) -> None:
        """Go compact below the row threshold."""
        self.set_class(self.size.height < _COMPACT_ROWS, "-compact")
        self._show_pane_row()

    def on_descendant_focus(self, _event: events.DescendantFocus) -> None:
        """Unfold the focused pane's row when compact."""
        self._show_pane_row()

    @override
    def approval_dir(self) -> pathlib.Path:
        """Return the session dir."""
        return self._tui.session_dir

    @override
    def approval_live(self) -> bool:
        """Return whether the run takes an answer."""
        return self._tui.session_controllable()

    @override
    def approval_answered(self, verdict: str) -> None:
        """Repaint the row after an answer."""
        self._render_approval()

    def _render_approval(self) -> None:
        """Dock the open approval's command and answer controls."""
        tui = self._tui
        self.sync_approval(self.open_approval(tui.state) if tui.session_controllable() else None)

    def _show_pane_row(self) -> None:
        """Unfold the row holding the focus, else the log and diff, when compact."""
        focused = self.focused
        row = "body"
        for name in ("head", "tools"):
            pane = self.query_one(f"#{name}")
            if focused is not None and (focused is pane or pane in focused.ancestors):
                row = name
        for name in _PANE_ROWS:
            self.set_class(name == row, f"-show-{name}")

    def on_mount(self) -> None:
        """Set the tool columns, hide the diff for an ask or a plan, paint and focus the bar."""
        self.query_one("#tools", textual_widgets.DataTable).add_columns(
            "tool", "args", "ok", "summary"
        )
        self.diff.display = self._tui.mode not in ("ask", "plan")
        self.render_state()  # later paints are coalesced in the app's tick
        self.query_one("#dash-input", composer.SteerInput).focus()

    def on_steer_input_submitted(self, message: composer.SteerInput.Submitted) -> None:
        """Hand a composer line to the app."""
        self._tui.submit_instruction(
            message.text, self.query_one("#dash-input", composer.SteerInput)
        )

    def action_history_search(self) -> None:
        """Open the prompt history search over the composer."""
        composer.open_history_search(
            self, self.query_one("#dash-input", composer.SteerInput), self._tui.logs_path
        )

    @textual.on(textual_widgets.TextArea.Changed, "#dash-input")
    @textual.on(textual_widgets.Select.Changed, "#resume-preset")
    def _show_hints(self) -> None:
        """Refresh the hints for the composer's text and the picked preset."""
        with contextlib.suppress(query.NoMatches):
            bar = self.query_one("#dash-input", composer.SteerInput)
            self.query_one("#dash-completions", composer.SteerCompletions).show_for(
                bar.text,
                mode="steer" if self._tui.session_controllable() else "resume",
                arguments=bar.argument_hint(),
                paths=bar.path_completions(),
            )

    def action_background_command(self) -> None:
        """Request hand-back without submitting the draft or moving focus."""
        self._tui.submit_instruction("/background")

    def action_toggle_dashboard(self) -> None:
        """Flip to the conversation through the app."""
        self._tui.action_toggle_dashboard()

    def action_to_hub(self) -> None:
        """Close an open list, else leave the run view through the app."""
        if self.close_open_list():
            return
        self._tui.action_to_hub()

    def action_quit_hub(self) -> None:
        """Leave the view and the hub through the app."""
        self._tui.action_quit_hub()

    def action_copy(self) -> None:
        """Copy the mouse selection by the configured method; a bare OSC 52 is swallowed by tmux."""
        text = self.get_selected_text()
        if not text or not text.strip():
            self.notify("nothing selected")
            return
        driver = self.app._driver  # pyrefly: ignore[protected-access]

        def emit(seq: str) -> None:
            if driver is not None:
                driver.write(seq)

        try:
            status = clipboard.emit_clipboard(
                text, clipboard.resolve_method(settings.get_copy_method()), emit
            )
        except (OSError, subprocess.CalledProcessError) as exc:
            self.notify(f"copy failed: {exc}", severity="error")
            return
        self.notify(f"copied selection ({status})")

    def _scroll_target(self) -> Widget:
        """Return the pane the scroll keys drive: the focused scrollable, else the log."""
        focused = self.focused
        if isinstance(focused, (ScrollView, containers.ScrollableContainer)):
            return focused
        return self.query_one("#log", textual_widgets.RichLog)

    @override
    def action_page_up(self) -> None:
        """Scroll the target pane one page up; instant, like the viewers."""
        self._scroll_target().scroll_page_up(animate=False)

    @override
    def action_page_down(self) -> None:
        """Scroll the target pane one page down."""
        self._scroll_target().scroll_page_down(animate=False)

    def action_scroll_top(self) -> None:
        """Scroll the target pane to the top."""
        self._scroll_target().scroll_home(animate=False)

    def action_scroll_bottom(self) -> None:
        """Scroll the target pane to the bottom."""
        self._scroll_target().scroll_end(animate=False)

    def action_focus_next_pane(self) -> None:
        """Focus the next pane; a local action, so a menu item can name it."""
        self.app.action_focus_next()

    def action_focus_prev_pane(self) -> None:
        """Focus the previous pane."""
        self.app.action_focus_previous()

    def action_fullscreen(self) -> None:
        """Maximize the focused pane, or restore it."""
        if self.maximized is not None:
            self.minimize()
        elif self.focused is not None and self.focused.allow_maximize:
            self.maximize(self.focused)

    def action_view_findings(self) -> None:
        """Open the run's stored review findings."""
        self.app.push_screen(
            review.FindingsScreen(
                self._tui.session_dir,
                pathlib.Path.cwd(),
                self._tui.config_paths,
                self._tui.budget_flags,
            )
        )

    def action_stop_child(self) -> None:
        """Confirm a stop for the highlighted child."""
        self.query_one(dashboard_children.ChildTable).prompt_child("stop_child")

    def action_message_child(self) -> None:
        """Prompt for a message to the highlighted child."""
        self.query_one(dashboard_children.ChildTable).prompt_child("message_child")

    def _retirable_task(self) -> records.TaskNodeView | None:
        """Return the open task selected in the live tree, never a historical node."""
        tui = self._tui
        if not self._selected_task_id or self.diff.commit_sel:
            return None
        if tui.mode == "reviewer" or tui.state.finished or not tui.session_controllable():
            return None
        return next(
            (
                t
                for t in tui.state.tasks
                if t.id == self._selected_task_id and t.status in order.OPEN_STATUSES
            ),
            None,
        )

    def action_retire_task(self) -> None:
        """Confirm retirement by id before sending the live run its directive."""
        task = self._retirable_task()
        if task is None:
            return

        def submit(confirmed: bool | None) -> None:
            if not confirmed:
                return
            current = self._retirable_task()
            if current is None or current.id != task.id:
                self.notify("The selected task changed. Nothing retired.", severity="warning")
                return
            self._tui.submit_instruction(f"/retire {task.id}")

        title = terminal.scrub_terminal_controls(task.title)
        self.app.push_screen(
            modals.ConfirmModal(
                f"Retire task {task.short_id}: {title}?",
                "This marks the task obsolete at the next step. It does not stop a worker.",
                confirm_label="Retire task",
                danger=True,
            ),
            submit,
        )

    def action_view_logs(self) -> None:
        """Open the whole log; the inline pane is a sliding window."""
        self.app.push_screen(
            logview.LogScreen(self._tui.logs_path, title=lambda: self._tui.screen_title("logs"))
        )

    def on_screen_resume(self) -> None:
        """Re-stamp the title and repaint the light parts on coming back on top."""
        if not self.is_active:
            return
        self.app.sub_title = self._tui.run_title()
        with contextlib.suppress(query.NoMatches):
            self.render_heartbeat()
        self._show_hints()  # the conversation sets the same preset pick

    def on_data_table_row_selected(self, event: textual_widgets.DataTable.RowSelected) -> None:
        """Open a tool row's full args and summary in a modal on Enter."""
        if event.data_table.id != "tools":
            return
        window = self._visible_tools
        if 0 <= event.cursor_row < len(window):
            tc = window[event.cursor_row]
            self.app.push_screen(
                modals.ToolCallDetailModal(
                    tc.name, _tool_verdict(tc), tc.args_detail, tc.result_summary
                )
            )

    def on_tree_node_selected(self, event: textual_widgets.Tree.NodeSelected[str | None]) -> None:
        """Filter the panes to the selected task; selecting it again clears the filter."""
        if event.control.id != "plan":
            return
        tid = event.node.data
        if not isinstance(tid, str):
            return
        self._selected_task_id = None if tid == self._selected_task_id else tid
        self.render_state()

    def render_heartbeat(self) -> None:
        """Repaint the light parts: the header, the composer's labels and the stream pane."""
        tui = self._tui
        s = tui.state
        tui.sync_composer(
            self.query_one("#dash-input", composer.SteerInput),
            self.query_one("#dash-resume", composer.ResumeOptions),
        )
        self._render_approval()
        active = tui.model_call_in_flight()
        ds, as_of = self._details_state(s)
        self.query_one("#top", dashboard_header.RunHeader).refresh_lines(
            s, ds, as_of, active=active
        )
        if self.has_class("-compact"):
            calls = f"{s.tool_count} tool call{'' if s.tool_count == 1 else 's'}"
            if s.tool_calls:
                last = s.tool_calls[-1]
                calls += f" · last {last.name} {_TOOL_MARK[_tool_verdict(last)]}"
            folded = rich_text.Text(f"{calls} · Tab unfolds a pane")
            width = self.query_one("#top", dashboard_header.RunHeader).content_size.width
            folded.truncate(width or 200, overflow="ellipsis")
            self.query_one("#summary", textual_widgets.Static).update(folded)

        call = s.last_model_call
        self.query_one("#stream").border_title = (
            f"{markup.escape(call.actor)} output" if call is not None else "output"
        )
        # Rich Text, so model output is never parsed as markup.
        self.query_one("#stream-body", textual_widgets.Static).update(
            self._stream_story(s, active=active)
        )

    def _stream_story(self, s: records.SessionState, *, active: bool) -> rich_text.Text:
        """Return the stream pane's text: the end story, the live deltas, or the dead state.

        Args:
            s: The folded state.
            active: A model call is in flight.

        Returns:
            The end story, the live deltas, a waiting, retrying, working or starting line, or
            the dead state; else "Model idle".
        """
        tui = self._tui
        call = s.last_model_call
        st = rich_text.Text()
        streaming = (
            active
            and call is not None
            and call.in_flight
            and (call.streamed_thinking or call.streamed_text)
        )
        if s.finished:
            # How it ended, the closing summary, and a plan's deliverable.
            word, _reason = tui.dir_status
            st.append(tui.status_label + "\n", style=f"bold {theme.status_style(word)}")
            if s.end_summary:
                st.append(s.end_summary, style="dim")
            if plan := tui.plan_md():
                st.append("\n\n" + plan)
        elif (
            tui.session_controllable()
            and tui.verification_item is not None
            and (not active or tui.verification_item.ok is None)
        ):
            line = transcript_style.item_lines(tui.verification_item, detail="collapsed")[0]
            st.append_text(conversation.rich_line(line))
        elif streaming:
            assert call is not None
            if call.streamed_thinking:
                st.append(f"{transcript.THINK} ", style="dim")
                st.append(
                    terminal.escape_unprintable(call.streamed_thinking[-1200:]) + "\n", style="dim"
                )
            if call.streamed_text:
                st.append(terminal.escape_unprintable(call.streamed_text[-1200:]))
        elif tui.dir_status[0] == "waiting":
            st.append(tui.waiting_label(), style="bold yellow")
        elif active and call is not None:
            spinner = format.spinner_frame(tui.spin)
            doing = tui.retry_countdown() or f"working… {tui.seconds_since_event()}s"
            st.append(f"{spinner} {call.actor} {doing}", style="dim italic")
        elif tui.dir_status[0] == "starting":
            st.append("starting", style=f"bold {theme.status_style('starting')}")
        elif (dead := tui.dead_note())[0]:
            st.append(dead[0] + "\n", style=f"bold {theme.status_style(tui.dir_status[0])}")
            st.append(dead[1], style="dim")
        else:
            st.append("Model idle", style="dim")
        return st

    def render_state(self) -> None:
        """Repaint every pane, rebuilding the tree and table only when their inputs changed."""
        self.render_heartbeat()
        tui = self._tui
        s = tui.state

        sel = self._selected_task_id
        filt = ""
        if sel:
            sel_title = next((t.title for t in s.tasks if t.id == sel), "")
            # A border title is markup; the task title is the model's or the user's.
            filt = f" · task: {markup.escape(terminal.scrub_terminal_controls(sel_title)[:28])}"

        ds, as_of = self._details_state(s)
        self.query_one("#head").set_class(bool(ds.tasks), "-has-tasks")
        self.query_one(dashboard_tasks.TaskTree).show_tasks(ds.tasks, sel, as_of)
        self.refresh_bindings()

        table = self.query_one("#tools", textual_widgets.DataTable)
        tools = [tc for tc in s.tool_calls if sel is None or tc.task_id == sel]
        # The state holds the last calls alone; its count is the one the conversation ends with.
        count = (
            s.tool_count
            if sel is None
            else sum(tc.name not in viewmodel_events.FINISH_TOOLS for tc in tools)
        )
        table.border_title = f"tools: {count}{filt}"
        if self._rendered_tools is None or not (
            self._rendered_tools[0] is s.tool_calls and self._rendered_tools[1] == sel
        ):
            self._rendered_tools = (s.tool_calls, sel)
            follow = table.cursor_row >= table.row_count - 1
            selected = table.cursor_row
            table.clear()
            self._visible_tools = tuple(tools[-_TOOL_TABLE_ROWS:])
            for tc in self._visible_tools:
                table.add_row(
                    rich_text.Text(tc.name),
                    rich_text.Text(format.clip_cell(tc.args_preview, 90)),
                    _TOOL_MARK[_tool_verdict(tc)],
                    rich_text.Text(format.clip_cell(tc.result_summary, 40)),
                )
            if table.row_count:
                table.move_cursor(row=table.row_count - 1 if follow else selected, animate=False)

        # The diff is on the monotonic log_count: log_tail is a sliding window, so a length diff
        # freezes once it saturates. The bottom is kept only when the operator was there.
        log = self.query_one("#log", textual_widgets.RichLog)
        log.border_title = f"log{filt}"
        if sel != self._log_filter:
            log.clear()
            for ln in s.log_tail:
                if sel is None or ln.task_id == sel:
                    log.write(ln.text)
            log.scroll_end(animate=False)
            self._log_filter = sel
            self._last_log_count = s.log_count
        else:
            n_new = min(s.log_count - self._last_log_count, len(s.log_tail))
            if n_new > 0:
                at_bottom = (log.max_scroll_y - log.scroll_offset.y) <= 1
                for ln in s.log_tail[-n_new:]:
                    if sel is None or ln.task_id == sel:
                        log.write(ln.text)
                if at_bottom:
                    log.scroll_end(animate=False)
            self._last_log_count = s.log_count

        self.diff.render_state(s, sel=sel, filt=filt)

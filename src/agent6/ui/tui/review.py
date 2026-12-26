"""Inspect review findings and record operator actions in the TUI."""

from __future__ import annotations

import asyncio
import pathlib
import uuid
from collections.abc import Sequence
from typing import ClassVar, Literal, override

import pydantic
from rich import text
from textual import app, containers, screen, widgets

from agent6 import review_records
from agent6.app.review import actions as review_actions
from agent6.sessions import process
from agent6.ui import keymap, spawn
from agent6.ui.tui import diff_pane, forms, menubar, modals, new_work, screen_chrome
from agent6.viewmodel import receipt, review


class DispositionModal(screen.ModalScreen[review_records.FindingAction]):
    """Collect an operator's resolution or reopening reason."""

    DEFAULT_CSS = """
    DispositionModal { align: center middle; }
    #review-form { width: 80%; height: auto; max-height: 90%; padding: 1 2;
        border: round $accent; background: $surface; }
    #review-reason { height: 6; }
    #review-form Horizontal { height: auto; }
    #review-error { height: auto; color: $error; }
    """
    BINDINGS: ClassVar = [
        (key, action, keymap.REVIEW_TEXT["submit" if action == "submit" else "cancel"])
        for action, key in keymap.SCREEN_KEYS["finding disposition"].items()
    ]

    def __init__(self, action: Literal["resolve", "reopen"], version: int) -> None:
        super().__init__()
        self._action: Literal["resolve", "reopen"] = action
        self._version = version

    @override
    def compose(self) -> app.ComposeResult:
        """Yield the disposition, reason and submit controls."""
        with containers.VerticalScroll(id="review-form"):
            yield widgets.Static(keymap.REVIEW_TEXT[self._action])
            if self._action == "resolve":
                yield forms.Picker(
                    keymap.REVIEW_DISPOSITIONS,
                    value="fixed",
                    allow_blank=False,
                    id="review-disposition",
                )
                yield widgets.Input(
                    placeholder=keymap.REVIEW_TEXT["duplicate"], id="review-duplicate"
                )
            yield widgets.Label(keymap.REVIEW_TEXT["reason"])
            yield widgets.TextArea(id="review-reason")
            yield widgets.Static("", id="review-error", markup=False)
            with containers.Horizontal():
                yield widgets.Button(keymap.REVIEW_TEXT["submit"], id="review-submit")
                yield widgets.Button(keymap.REVIEW_TEXT["cancel"], id="review-cancel")

    def on_mount(self) -> None:
        """Focus the required reason."""
        self.query_one("#review-reason", widgets.TextArea).focus()

    def action_submit(self) -> None:
        """Validate the form before returning the versioned action."""
        reason = self.query_one("#review-reason", widgets.TextArea).text
        try:
            resolution = None
            if self._action == "resolve":
                resolution = review_records.FindingResolution.model_validate(
                    dict(
                        disposition=self.query_one("#review-disposition", widgets.Select).value,
                        reason=reason,
                        duplicate_of=self.query_one("#review-duplicate", widgets.Input).value
                        or None,
                    )
                )
            action = review_records.FindingAction(
                request_id=uuid.uuid4().hex,
                expected_version=self._version,
                action=self._action,
                resolution=resolution,
                reason=reason if self._action == "reopen" else None,
            )
        except pydantic.ValidationError as exc:
            lacks = [
                keymap.REVIEW_TEXT["reason_length"]
                if "reason" in error["loc"]
                else error["msg"].removeprefix("Value error, ")
                for error in exc.errors()
            ]
            self.query_one("#review-error", widgets.Static).update("\n".join(lacks))
            return
        self.dismiss(action)

    def on_button_pressed(self, event: widgets.Button.Pressed) -> None:
        """Submit or cancel the form."""
        if event.button.id == "review-submit":
            self.action_submit()
        else:
            self.action_close()

    def action_close(self) -> None:
        """Cancel without recording an action."""
        self.dismiss(None)


class FindingsScreen(screen_chrome.ScreenChrome, screen.Screen[None]):
    """Inspect stored findings and send operator actions through the shared service."""

    CSS = """
    #findings { height: 30%; border: round $primary; }
    #review-summary, #review-result { height: auto; }
    #finding-panes { height: 1fr; }
    #finding-context, #review-diff { width: 1fr; border: round $primary; padding: 0 1; }
    #finding-detail { height: auto; }
    """
    MENUS: ClassVar = (
        menubar.Menu(
            keymap.FINDINGS,
            (
                # These four open a dialog before they act.
                *(
                    menubar.MenuItem(keymap.REVIEW_TEXT[a] + "…", a)
                    for a in ("fix", "fix_all", "resolve", "reopen")
                ),
                *(menubar.MenuItem(keymap.REVIEW_TEXT[a], a) for a in ("receipt", "refresh")),
                menubar.MenuItem(keymap.REVIEW_TEXT["back"], "close"),
            ),
        ),
        menubar.Menu(
            keymap.REVIEW_TEXT["help"],
            (
                menubar.MenuItem(keymap.REVIEW_TEXT["keys"], "help"),
                menubar.MenuItem(keymap.REVIEW_TEXT["palette"], "command_palette"),
            ),
        ),
    )
    FOOTER: ClassVar = (
        *(
            (a, keymap.REVIEW_TEXT[a])
            for a in ("fix", "fix_all", "resolve", "reopen", "receipt", "refresh")
        ),
        ("close", keymap.REVIEW_TEXT["back"]),
    )
    BINDINGS: ClassVar = menubar.menu_bindings("findings", MENUS, footer=FOOTER)
    COMMANDS: ClassVar = screen.Screen.COMMANDS | {screen_chrome.MenuCommands}
    HELP_HINTS: ClassVar = keymap.REVIEW_HINTS

    def __init__(
        self,
        session_dir: pathlib.Path,
        cwd: pathlib.Path,
        config_paths: tuple[pathlib.Path, ...] = (),
        budget_flags: Sequence[str] = (),
    ) -> None:
        super().__init__()
        self._session_dir = session_dir
        self._cwd = cwd
        self._config_paths = config_paths
        self._budget_flags = budget_flags
        self._view = review.ReviewView()
        self._busy = False

    @override
    def compose(self) -> app.ComposeResult:
        """Yield the findings table, selected report and read-only diff."""
        yield menubar.MenuBar(self.MENUS)
        yield widgets.Static("", id="review-summary", markup=False)
        yield widgets.DataTable(id="findings", cursor_type="row")
        with containers.Horizontal(id="finding-panes"):
            with forms.ScrollPane(id="finding-context"):
                yield widgets.Static("", id="finding-detail", markup=False)
            yield diff_pane.DiffPane(self._session_dir, id="review-diff")
        yield widgets.Static("", id="review-result", markup=False)
        yield screen_chrome.Footer()

    def on_mount(self) -> None:
        """Read the journal and focus the findings table."""
        self.app.sub_title = f"{keymap.FINDINGS} · {self._session_dir.name}"
        self.query_one("#findings", widgets.DataTable).add_columns(*keymap.REVIEW_COLUMNS)
        self.action_refresh()
        self.query_one("#findings", widgets.DataTable).focus()
        self.set_interval(2.0, self._poll)

    def action_receipt(self) -> None:
        """Open the evidence receipt without starting work."""
        self.app.push_screen(ReceiptScreen(self._session_dir, self._cwd, self._config_paths))

    def _poll(self) -> None:
        if self.app.screen is self and not self._busy:
            self.action_refresh()

    def _selected(self) -> review.FindingView | None:
        row = self.query_one("#findings", widgets.DataTable).cursor_row
        return (
            self._view.listed_findings[row] if 0 <= row < len(self._view.listed_findings) else None
        )

    def action_refresh(self) -> None:
        """Reload evidence while keeping the selected finding."""
        try:
            view = review_actions.read_review(self._session_dir)
        except (review_actions.ReviewActionError, OSError) as exc:
            if not self._view.panels and not self._view.legacy_notice:
                self.query_one("#review-summary", widgets.Static).update("")
                self.query_one("#finding-detail", widgets.Static).update("")
            self.query_one("#review-result", widgets.Static).update(str(exc))
            return
        selected = self._selected()
        table = self.query_one("#findings", widgets.DataTable)
        if view != self._view:
            self._view = view
            table.clear()
            for f in view.listed_findings:
                report = f.observations[-1].finding
                table.add_row(
                    *(
                        text.Text(s)
                        for s in (
                            f.status,
                            report.severity,
                            f.title,
                            str(report.location),
                            f.finding_id,
                        )
                    )
                )
            if selected is not None:
                row = next(
                    (
                        i
                        for i, f in enumerate(view.listed_findings)
                        if f.finding_id == selected.finding_id
                    ),
                    0,
                )
                table.move_cursor(row=row)
        counts = view.open_counts
        self.query_one("#review-summary", widgets.Static).update(
            keymap.REVIEW_TEXT["summary"].format(
                block=counts.block, warn=counts.warn, nit=counts.nit, completion=view.summary
            )
            + (f"\n{view.legacy_notice}" if view.legacy_notice else "")
        )
        self._show_selected()
        self.refresh_bindings()

    def on_data_table_row_highlighted(self, _event: widgets.DataTable.RowHighlighted) -> None:
        """Preview the row selected by the keyboard or pointer."""
        self._show_selected()
        self.refresh_bindings()

    def _show_selected(self) -> None:
        finding = self._selected()
        detail = self.query_one("#finding-detail", widgets.Static)
        if finding is None:
            detail.update(
                keymap.REVIEW_TEXT["empty"]
                if self._view.panels or self._view.legacy_notice
                else "No review panel ran. `review.when` in the config sets when one runs."
            )
            return
        observation = finding.observations[-1]
        report = observation.finding
        body = keymap.REVIEW_TEXT["detail"].format(
            finding_id=finding.finding_id,
            status=finding.status,
            severity=report.severity,
            location=report.location,
            title=finding.title,
            detail=report.detail,
            fix_state=finding.fix_state,
        )
        if report.suggestion:
            body += f"\nSuggestion: {report.suggestion}"
        origin = finding.line_origin
        if origin.kind == "pre_existing":
            body += "\n" + keymap.REVIEW_TEXT["pre_existing"].format(
                base_location=origin.base_location,
                reason=origin.reason,
                commits=", ".join(origin.commits),
            )
        for action in finding.actions:
            reason = (
                action.resolution.reason
                if action.resolution
                else action.reason or action.error or ""
            )
            label = (
                action.resolution.disposition
                if action.resolution
                else action.type.removeprefix("review.")
            )
            body += "\n" + keymap.REVIEW_TEXT["history"].format(action=label, reason=reason)
        panel = next(p for p in self._view.panels if p.panel_id == observation.panel_id)
        if panel.result is not None:
            body += "\n" + review.panel_text(panel.result, panel.reason)
        if rules := review.rules_notice(panel):
            body += "\n" + rules
        detail.update(body)
        self.query_one(diff_pane.DiffPane).show_review(self._cwd, panel.target, report.location)

    @override
    def check_action(self, action: str, parameters: tuple[object, ...]) -> bool | None:
        """Offer only actions that fit the selected finding's state.

        Args:
            action: The action name.
            parameters: The action arguments, unused.

        Returns:
            True for an available action, otherwise None to grey it out.
        """
        if action not in {"fix", "resolve", "reopen"}:
            return True
        finding = self._selected()
        if finding is None or self._busy:
            return None
        return True if (finding.status == "resolved") == (action == "reopen") else None

    def action_fix(self) -> None:
        """Confirm, then steer a live worker or resume the run to fix the selected finding."""
        finding = self._selected()
        if finding is None or self._busy:
            return
        fid = finding.finding_id
        self._fix(
            (fid,),
            keymap.REVIEW_TEXT["confirm"].format(finding_id=fid),
            keymap.REVIEW_TEXT["confirm_live"].format(finding_id=fid),
        )

    def action_fix_all(self) -> None:
        """Confirm, then fix every open finding without a queued Fix as one instruction."""
        if self._busy:
            return
        finding_ids = review_actions.fixable_findings(self._session_dir, self._view)
        if not finding_ids:
            self.query_one("#review-result", widgets.Static).update(
                keymap.REVIEW_TEXT["nothing_to_fix"]
            )
            return
        self._fix(
            finding_ids, keymap.REVIEW_TEXT["confirm_all"], keymap.REVIEW_TEXT["confirm_all_live"]
        )

    def _fix(self, finding_ids: tuple[str, ...], resume_text: str, steer_text: str) -> None:
        """Confirm one Fix: a steer to a live worker, or the resume that carries it."""
        live = process.worker_is_alive(self._session_dir)
        request = review_records.FindingAction(
            request_id=uuid.uuid4().hex,
            expected_version=self._view.version,
            action="fix",
            resume=not live,
        )
        verb = keymap.REVIEW_TEXT["steer" if live else "resume"]
        self.app.push_screen(
            modals.ConfirmModal(verb, steer_text if live else resume_text, confirm_label=verb),
            lambda confirmed: self._submit(finding_ids, request) if confirmed else None,
        )

    def action_resolve(self) -> None:
        """Ask for a disposition and reason."""
        self._disposition("resolve")

    def action_reopen(self) -> None:
        """Ask why the finding should be reopened."""
        self._disposition("reopen")

    def _disposition(self, action: Literal["resolve", "reopen"]) -> None:
        finding = self._selected()
        if finding is not None and not self._busy:
            self.app.push_screen(
                DispositionModal(action, self._view.version),
                lambda request: self._submit((finding.finding_id,), request) if request else None,
            )

    def _submit(self, finding_ids: tuple[str, ...], request: review_records.FindingAction) -> None:
        if not self._busy:
            self._busy = True
            self.run_worker(self._apply(finding_ids, request))

    async def _apply(
        self, finding_ids: tuple[str, ...], request: review_records.FindingAction
    ) -> None:
        try:
            results = await asyncio.to_thread(
                review_actions.act_many,
                self._session_dir,
                finding_ids,
                request,
                source="tui",
                wait_s=0,
                resume=lambda steer: spawn.spawn_detached_resume(
                    self._cwd,
                    self._session_dir.name,
                    steer=steer,
                    config_paths=self._config_paths,
                    flags=self._budget_flags,
                ),
            )
            message = "\n".join(
                keymap.REVIEW_TEXT["result"].format(
                    message=f"{result.finding_id}: {result.message}"
                    if len(results) > 1
                    else result.message,
                    request_id=result.request_id,
                )
                for result in results
            )
        except (review_actions.ReviewActionError, OSError) as exc:
            message = str(exc)
        finally:
            self._busy = False
        self.query_one("#review-result", widgets.Static).update(message)
        self.action_refresh()

    def action_close(self) -> None:
        """Return to the dashboard or hub."""
        if not self.close_open_list():
            self.app.pop_screen()


class ReceiptScreen(screen.Screen[None]):
    """Inspect recorded evidence with expandable stdout and stderr."""

    BINDINGS: ClassVar = [
        (key, action, keymap.REVIEW_TEXT["back" if action == "close" else action])
        for action, key in keymap.SCREEN_KEYS["receipt"].items()
    ]
    DEFAULT_CSS = """
    #receipt-summary { height: auto; }
    #receipt-actions { height: auto; }
    """

    def __init__(
        self,
        session_dir: pathlib.Path,
        cwd: pathlib.Path,
        config_paths: tuple[pathlib.Path, ...] = (),
    ) -> None:
        super().__init__()
        self._cwd = cwd
        self._config_paths = config_paths
        self._receipt = receipt.read_receipt(session_dir, cwd)

    @override
    def compose(self) -> app.ComposeResult:
        """Yield the evidence, expandable streams and new-work action."""
        with containers.VerticalScroll():
            yield widgets.Static(
                receipt.render(self._receipt, include_output=False),
                id="receipt-summary",
                markup=False,
            )
            for record in self._receipt.verifications:
                for name, body in (("stdout", record.stdout_tail), ("stderr", record.stderr_tail)):
                    with widgets.Collapsible(
                        title=f"{record.verify_id or 'unrecorded id'} {name}", collapsed=True
                    ):
                        yield widgets.Static(body, markup=False)
            with containers.Horizontal(id="receipt-actions"):
                yield widgets.Button(keymap.REVIEW_TEXT["revert"], id="receipt-revert")
                yield widgets.Button(keymap.REVIEW_TEXT["back"], id="receipt-back")
        yield screen_chrome.Footer()

    def on_button_pressed(self, event: widgets.Button.Pressed) -> None:
        """Open the existing task composer; no receipt command executes."""
        event.stop()
        if event.button.id == "receipt-revert":
            self.action_revert()
        elif event.button.id == "receipt-back":
            self.action_close()

    def action_revert(self) -> None:
        """Prefill new work with the recorded reversal facts."""
        self.app.push_screen(
            new_work.NewWorkScreen(
                self._cwd,
                self._config_paths,
                task=receipt.revert_request(self._receipt),
                on_started=lambda directory: self.app.notify(
                    f"Started {directory.name}; open it from the session hub."
                ),
            )
        )

    def action_close(self) -> None:
        """Return to findings."""
        self.app.pop_screen()

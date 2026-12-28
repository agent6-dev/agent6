from __future__ import annotations

import asyncio
import functools
import json
import os
import pathlib
import subprocess
from collections.abc import Sequence
from typing import Any

import pytest
from textual import app as textual_app
from textual import pilot as textual_pilot
from textual import widgets

from agent6.app import merge_plan
from agent6.app.review import actions as review_actions
from agent6.app.session import setup as session_setup
from agent6.config import model as config_model
from agent6.sessions import event_log, ipc_requests, journal_gates, lock, process
from agent6.ui import spawn
from agent6.ui.cli import live
from agent6.ui.cli import run as cli_run
from agent6.ui.tui import __main__ as tui_entry
from agent6.ui.tui import app as tui_app
from agent6.ui.tui import dashboard, home, modals, review
from tests import review_helpers
from tests.tui import waits
from tests.unit import test_cli_sessions_list


async def _open_findings(pilot: textual_pilot.Pilot[tui_app.TuiExit]) -> None:
    await waits.mounted(pilot, home.HomeScreen)
    await pilot.press("v")
    await waits.mounted(pilot, review.FindingsScreen)


async def _dashboard_findings(pilot: textual_pilot.Pilot[tui_app.TuiExit]) -> None:
    await pilot.press("ctrl+p", *"findings")
    hits = pilot.app.screen.query_one(widgets.OptionList)
    await waits.wait_for(pilot, lambda: hits.option_count == 1, "Findings result")
    await pilot.pause()
    await pilot.press("enter")


def _shown(widget: widgets.Static) -> str:
    return str(widget.content)


def test_no_review_hint_requires_readable_evidence(tmp_path: pathlib.Path) -> None:
    """An unreadable journal must not leave the no-review hint on screen."""
    saved = review_helpers.reviewed_session(tmp_path)
    saved.logs_path.write_text('{"type":"session.start","mode":"run"}\n')

    async def scenario() -> None:
        app = home.Agent6HomeApp(saved.state_dir, tmp_path)
        async with app.run_test(size=(80, 24)) as pilot:
            await _open_findings(pilot)
            screen = app.screen
            assert isinstance(screen, review.FindingsScreen)
            summary = screen.query_one("#review-summary", widgets.Static)
            detail = screen.query_one("#finding-detail", widgets.Static)
            assert _shown(summary) == "Open: 0 block, 0 warn, 0 nit. Review: no panel ran."
            hint = "No review panel ran. `review.when` in the config sets when one runs."
            assert _shown(detail) == hint
            saved.logs_path.write_text('{"type":"review.panel","panel_id":"broken"}\n')
            screen.action_refresh()
            assert "no panel ran" not in _shown(summary)
            assert hint not in _shown(detail)
            result = _shown(screen.query_one("#review-result", widgets.Static))
            assert "cannot read review evidence" in result

    asyncio.run(scenario())


@pytest.mark.parametrize(
    ("state", "summary"),
    [
        ("clean", "complete · freshness: unknown."),
        ("skipped", "skipped: nothing changed since the base."),
        (
            "legacy",
            "unknown · freshness: unknown.\nLegacy review counts contain no finding evidence.",
        ),
    ],
)
def test_empty_findings_show_recorded_review_state(
    tmp_path: pathlib.Path, state: str, summary: str
) -> None:
    """An empty table does not mean no review ran."""
    saved = review_helpers.reviewed_session(tmp_path)
    panel = json.loads(saved.logs_path.read_text())
    if state == "clean":
        panel.update(findings=[], injected_finding_ids=[], blocking_model_count=0)
    elif state == "skipped":
        panel = dict(type="review.skipped", panel_id="panel", execution_id="exec", reason="no_diff")
    else:
        panel = dict(type="review.panel", blocking_model_count=1)
    saved.logs_path.write_text(json.dumps(panel) + "\n")

    async def scenario() -> None:
        app = home.Agent6HomeApp(saved.state_dir, tmp_path)
        async with app.run_test() as pilot:
            await _open_findings(pilot)
            header = _shown(app.screen.query_one("#review-summary", widgets.Static))
            assert header == f"Open: 0 block, 0 warn, 0 nit. Review: {summary}"
            detail = _shown(app.screen.query_one("#finding-detail", widgets.Static))
            assert detail == "No recorded findings."

    asyncio.run(scenario())


@pytest.mark.parametrize(
    ("tree", "blocks", "freshness"),
    [("ht", 2, "current"), ("ht", 0, "current"), ("other", 2, "stale")],
)
def test_findings_and_receipt_compare_the_same_end_tree(
    tmp_path: pathlib.Path, tree: str, blocks: int, freshness: str
) -> None:
    """Findings showed unknown even when the receipt could compare the recorded trees."""
    saved = review_helpers.reviewed_session(tmp_path)
    panel = json.loads(saved.logs_path.read_text())
    if not blocks:
        panel.update(findings=[], injected_finding_ids=[], blocking_model_count=0)
    rows = [review_helpers.START, panel, {**review_helpers.END, "tree": tree}]
    saved.logs_path.write_text("".join(json.dumps(row) + "\n" for row in rows))

    async def scenario() -> None:
        app = home.Agent6HomeApp(saved.state_dir, tmp_path)
        async with app.run_test(size=(120, 40)) as pilot:
            await _open_findings(pilot)
            summary = app.screen.query_one("#review-summary", widgets.Static)
            await pilot.press("e")
            await waits.mounted(pilot, review.ReceiptScreen)
            receipt = _shown(app.screen.query_one("#receipt-summary", widgets.Static))
            line = f"Review: complete · freshness: {freshness}"
            assert line in receipt.splitlines()
            assert _shown(summary) == f"Open: {blocks} block, 0 warn, 0 nit. {line}."

            await pilot.press("escape")
            with saved.logs_path.open("a", encoding="utf-8") as stream:
                stream.write('{"type":"session.resume","execution_id":"next"}\n')
            await pilot.press("r")
            assert _shown(summary).endswith("Review: complete · freshness: unknown.")

    asyncio.run(scenario())


def test_the_findings_table_puts_open_blocks_first(tmp_path: pathlib.Path) -> None:
    """The table's first row, the one selected, was the first finding of the journal."""
    saved, order = review_helpers.shuffled_session(tmp_path)

    async def scenario() -> None:
        app = home.Agent6HomeApp(saved.state_dir, tmp_path)
        async with app.run_test(size=(120, 40)) as pilot:
            await _open_findings(pilot)
            table = app.screen.query_one("#findings", widgets.DataTable)
            ids = [str(table.get_row_at(row)[-1]) for row in range(table.row_count)]
            assert ids == order
            detail = _shown(app.screen.query_one("#finding-detail", widgets.Static))
            assert order[0] in detail

    asyncio.run(scenario())


@pytest.mark.parametrize("entry", ["hub", "dashboard"])
def test_open_select_and_preview_recorded_trees(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, entry: str
) -> None:
    """The keyboard opens findings and previews recorded trees, not the edited checkout."""
    monkeypatch.chdir(tmp_path)

    def git(*args: str) -> str:
        return subprocess.check_output(["git", *args], cwd=tmp_path, text=True).strip()

    git("init", "-q")
    source = tmp_path / "parser.py"
    source.write_text("one\ntwo\nold value\nfour\n", encoding="utf-8")
    git("add", ".")
    git("commit", "-qm", "base")
    base = git("rev-parse", "HEAD^{tree}")
    source.write_text("one\ntwo\nreviewed value\nfour\n", encoding="utf-8")
    git("add", ".")
    git("commit", "-qm", "head")
    head = git("rev-parse", "HEAD^{tree}")
    saved = review_helpers.reviewed_session(tmp_path)
    panel = json.loads(saved.logs_path.read_text())
    panel["target"].update(base_tree=base, head_tree=head)
    rows = [panel, {**review_helpers.END, "tree": head}]
    saved.logs_path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    source.write_text("unreviewed workspace edit\n")
    before = git("status", "--porcelain")

    async def scenario() -> None:
        app = (
            home.Agent6HomeApp(saved.state_dir, tmp_path)
            if entry == "hub"
            else tui_app.Agent6TUI(saved.session_dir)
        )
        async with app.run_test(size=(120, 40)) as pilot:
            await pilot.pause()
            if entry == "dashboard":
                await pilot.press("ctrl+d")
                await waits.mounted(pilot, dashboard.DashboardScreen)
                await pilot.press("ctrl+f")
                assert isinstance(app.screen, dashboard.DashboardScreen)
                await _dashboard_findings(pilot)
            else:
                await pilot.press("v")
            await waits.mounted(pilot, review.FindingsScreen)
            header = _shown(app.screen.query_one("#review-summary", widgets.Static))
            assert header.endswith("Review: complete · freshness: current.")
            table = app.screen.query_one("#findings", widgets.DataTable)
            assert table.row_count == 2
            assert "f1" in _shown(app.screen.query_one("#finding-detail", widgets.Static))
            await pilot.press("down")
            await pilot.pause()
            assert "f2" in _shown(app.screen.query_one("#finding-detail", widgets.Static))
            patch = _shown(app.screen.query_one("#diff-body", widgets.Static))
            assert "+reviewed value" in patch and "-old value" in patch
            assert "unreviewed workspace edit" not in patch
            assert not app.screen.query_one("#diff-nav").display
            await pilot.press("escape")
            assert type(app.screen).__name__ in {"HomeScreen", "DashboardScreen"}

    asyncio.run(scenario())
    assert git("status", "--porcelain") == before


def test_the_preview_says_why_agent6s_git_cannot_run(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The Findings screen ended the app when agent6's git could not run in the jail."""
    saved = review_helpers.reviewed_session(tmp_path)
    test_cli_sessions_list._close_git_jail(tmp_path, tmp_path, monkeypatch)
    session_setup.apply_git_ops_policy(config_model.Config())

    async def scenario() -> None:
        app = home.Agent6HomeApp(saved.state_dir, tmp_path)
        async with app.run_test(size=(120, 40)) as pilot:
            await _open_findings(pilot)
            body = _shown(app.screen.query_one("#diff-body", widgets.Static))
            assert body.partition("\n")[2].startswith("agent6's git cannot run in the jail of ")

    asyncio.run(scenario())


def test_finding_detail_uses_panel_words_and_short_ids(tmp_path: pathlib.Path) -> None:
    """The Findings pane uses the shared panel facts and shortens every panel label."""
    saved = review_helpers.reviewed_session(tmp_path)
    panel = json.loads(saved.logs_path.read_text())
    panel_id = "60caa1e5c123456789abcdef0123456789"
    panel["panel_id"] = panel_id
    for finding in panel["findings"]:
        finding["panel_id"] = panel_id
    saved.logs_path.write_text(json.dumps(panel) + "\n")

    async def scenario() -> None:
        app = home.Agent6HomeApp(saved.state_dir, tmp_path)
        async with app.run_test(size=(120, 40)) as pilot:
            await _open_findings(pilot)
            detail = _shown(app.screen.query_one("#finding-detail", widgets.Static))
            assert detail.splitlines()[0] == "f1 · open · block"
            assert detail.endswith("Panel 60caa1e5c123: complete")
            assert panel_id not in detail
            assert "block_on=" not in detail

    asyncio.run(scenario())


@pytest.mark.parametrize("kind", ["pre_existing", "changed", "unknown"])
def test_selected_finding_shows_only_pre_existing_line_origin(
    tmp_path: pathlib.Path, kind: str
) -> None:
    """Only pre-existing lines show their base range, reason and blame in the detail pane."""
    saved = review_helpers.reviewed_session(tmp_path)
    panel = json.loads(saved.logs_path.read_text())
    origin: dict[str, Any] = dict(kind=kind, reason="The cited bytes match the reviewed base.")
    if kind == "pre_existing":
        origin.update(
            base_location=dict(path="old_parser.py", side="base", start_line=7, end_line=8),
            commits=["a" * 40, "b" * 40],
        )
    panel["findings"][0]["line_origin"] = origin
    saved.logs_path.write_text(json.dumps(panel) + "\n")

    async def scenario() -> None:
        app = home.Agent6HomeApp(saved.state_dir, tmp_path)
        async with app.run_test(size=(120, 40)) as pilot:
            await _open_findings(pilot)
            detail = _shown(app.screen.query_one("#finding-detail", widgets.Static))
            assert "Defect f1" in detail
            if kind == "pre_existing":
                assert (
                    "  Pre-existing line: old_parser.py:7-8 (base). "
                    "The cited bytes match the reviewed base.\n"
                    f"  Blame: {'a' * 40}, {'b' * 40}"
                ) in detail
            else:
                assert "Pre-existing line" not in detail
                assert "Blame:" not in detail
                assert "The cited bytes match the reviewed base." not in detail

    asyncio.run(scenario())


@pytest.mark.parametrize("recorded", [True, False], ids=["recorded", "legacy"])
def test_selected_finding_shows_its_own_panels_rules(
    tmp_path: pathlib.Path, recorded: bool
) -> None:
    """Show the selected panel's sources, not a later panel's rules or an invented empty set."""
    saved = review_helpers.reviewed_repo(tmp_path)
    rows = [json.loads(line) for line in saved.logs_path.read_text().splitlines()]
    start = next(row for row in rows if row["type"] == "review.start")
    blob = start["rule_sources"][0]["blob_id"]
    base_tree = start["target"]["base_tree"]
    if not recorded:
        for field in ("rule_sources", "rules_complete", "rules_reason"):
            start.pop(field)
    saved.logs_path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    sink = event_log.EventSink(saved.logs_path)
    sink.emit(
        journal_gates.ReviewStart(
            panel_id="later",
            execution_id="execution",
            turn=2,
            trigger="finish",
            target=start["target"],
            roster=[],
            rule_sources=[],
            rules_complete=False,
            rules_reason="Later rule set is hidden",
        )
    )
    sink.emit(
        journal_gates.ReviewSkipped(
            panel_id="later",
            execution_id="execution",
            reason="Later rule set is hidden",
        )
    )

    async def scenario() -> None:
        app = home.Agent6HomeApp(saved.state_dir, tmp_path)
        async with app.run_test(size=(120, 40)) as pilot:
            await _open_findings(pilot)
            detail = _shown(app.screen.query_one("#finding-detail", widgets.Static))
            assert base_tree not in detail
            assert "Panel panel:" in detail and "Panel later:" not in detail
            assert "Later rule set is hidden" not in detail
            if recorded:
                assert "rules complete" in detail
                assert f"AGENTS.md: blob {blob}, 35 bytes" in detail
            else:
                assert "rules" not in detail

    asyncio.run(scenario())


def test_a_findings_title_is_readable_at_80_columns(tmp_path: pathlib.Path) -> None:
    """The 32-character id came first, and a long path second: the title was off the screen."""
    saved = review_helpers.reviewed_session(tmp_path)
    title = "The parser drops the last flag when a line ends in a tab"
    finding_id = "e51a67e2ea81f66f92b4a3ee6ffc328f"
    log = saved.logs_path.read_text(encoding="utf-8")
    for short, real in (
        ("Defect f1", title),
        ('"f1"', f'"{finding_id}"'),
        ("parser.py", "src/agent6/config/layer_presets.py"),
    ):
        log = log.replace(short, real)
    saved.logs_path.write_text(log, encoding="utf-8")

    async def scenario() -> None:
        app = home.Agent6HomeApp(saved.state_dir, tmp_path)
        async with app.run_test(size=(80, 24)) as pilot:
            await _open_findings(pilot)
            table = app.screen.query_one("#findings", widgets.DataTable)
            await waits.wait_for(pilot, lambda: "open" in table.render_line(1).text, "the rows")
            assert title in table.render_line(1).text
            assert str(table.get_row_at(0)[-1]) == finding_id

    asyncio.run(scenario())


_NO_REASON = "The reason must have 1 to 2,000 characters."


@pytest.mark.parametrize(
    ("disposition", "reason", "said"),
    [
        ("fixed", "  ", _NO_REASON),
        ("fixed", "x" * 2001, _NO_REASON),
        ("duplicate", "The same", "duplicate resolution requires another finding ID"),
    ],
)
def test_the_resolve_form_says_what_it_lacks(
    tmp_path: pathlib.Path, disposition: str, reason: str, said: str
) -> None:
    """It answered with pydantic's five lines on `FindingResolution`, cut at the edge of 80x24."""
    saved = review_helpers.reviewed_session(tmp_path)

    async def scenario() -> None:
        app = home.Agent6HomeApp(saved.state_dir, tmp_path)
        async with app.run_test(size=(80, 24)) as pilot:
            await _open_findings(pilot)
            await pilot.press("s")
            form = await waits.mounted(pilot, review.DispositionModal)
            form.query_one("#review-disposition", widgets.Select).value = disposition
            form.query_one("#review-reason", widgets.TextArea).load_text(reason)
            await pilot.press("ctrl+s")
            error = form.query_one("#review-error", widgets.Static)
            await waits.painted(pilot, error, said)
            assert _shown(error) == said
            assert app.screen is form

    asyncio.run(scenario())


def test_resolve_and_reopen_record_the_reason_and_tui_source(
    tmp_path: pathlib.Path,
) -> None:
    """The form validates reasons and records dispositions through the real action service."""
    saved = review_helpers.reviewed_session(tmp_path)

    async def scenario() -> None:
        app = home.Agent6HomeApp(saved.state_dir, tmp_path)
        async with app.run_test(size=(120, 40)) as pilot:
            await _open_findings(pilot)
            await pilot.press("s")
            form = await waits.mounted(pilot, review.DispositionModal)
            submit = form.query_one("#review-submit", widgets.Button)
            await waits.wait_for(pilot, lambda: bool(submit.region), "the submit button layout")
            await pilot.click(submit)
            assert review_actions.read_review(saved.session_dir).version == 1
            assert _shown(form.query_one("#review-error", widgets.Static)) == _NO_REASON
            app.screen.query_one("#review-reason", widgets.TextArea).load_text(
                "Reproduced and fixed"
            )
            await pilot.press("ctrl+s")
            findings = await waits.mounted(pilot, review.FindingsScreen)
            await waits.wait_for(
                pilot, lambda: findings.check_action("reopen", ()) is True, "Reopen"
            )
            finding = review_actions.read_review(saved.session_dir).findings[0]
            assert finding.status == "resolved"
            assert finding.resolution is not None
            assert finding.resolution.reason == "Reproduced and fixed"
            assert finding.resolution.verify_id is None
            assert finding.actions[-1].source == "tui"
            await pilot.press("o")
            form = await waits.mounted(pilot, review.DispositionModal)
            form.query_one("#review-reason", widgets.TextArea).load_text("Still reproduces")
            await pilot.click("#review-submit")
            await waits.mounted(pilot, review.FindingsScreen)
            await waits.wait_for(
                pilot, lambda: findings.check_action("resolve", ()) is True, "Resolve"
            )
            finding = review_actions.read_review(saved.session_dir).findings[0]
            assert finding.status == "open"
            assert finding.actions[-1].reason == "Still reproduces"
            detail = _shown(app.screen.query_one("#finding-detail", widgets.Static))
            assert "Still reproduces" in detail and "Reproduced and fixed" in detail

    asyncio.run(scenario())


@pytest.mark.parametrize(("key", "said"), [("f", "finding f1?"), ("F", "every open finding?")])
def test_a_live_fix_asks_before_it_steers(tmp_path: pathlib.Path, key: str, said: str) -> None:
    """`f` or `F` alone never steers a live run; Enter in the dialog sends nothing."""
    saved = review_helpers.reviewed_session(tmp_path)
    process.write_worker_pid(saved.session_dir, os.getpid())

    async def scenario() -> None:
        app = home.Agent6HomeApp(saved.state_dir, tmp_path)
        async with app.run_test(size=(120, 40)) as pilot:
            await _open_findings(pilot)
            await pilot.press(key)
            confirm = await waits.mounted(pilot, modals.ConfirmModal)
            text = str(confirm.query_one("#confirm-box > Static", widgets.Static).render())
            assert (
                text.startswith("Steer to fix\n\nSteer this session to reproduce ") and said in text
            )
            assert confirm.focused is confirm.query_one("#no")
            assert not list(ipc_requests.review_requests(saved.session_dir))
            await pilot.press("enter")
            await waits.mounted(pilot, review.FindingsScreen)
            assert not list(ipc_requests.review_requests(saved.session_dir))
            await pilot.press(key)
            await waits.mounted(pilot, modals.ConfirmModal)
            await pilot.press("left", "enter")
            await app.workers.wait_for_complete()
            assert len(list(ipc_requests.review_requests(saved.session_dir))) == 1

    try:
        asyncio.run(scenario())
    finally:
        process.clear_worker_pid(saved.session_dir)


def test_live_fix_uses_the_single_writer_bridge(tmp_path: pathlib.Path) -> None:
    """Fix queues a TUI action without writing the live worker's journal."""
    saved = review_helpers.reviewed_session(tmp_path)
    process.write_worker_pid(saved.session_dir, os.getpid())

    async def scenario() -> None:
        app = home.Agent6HomeApp(saved.state_dir, tmp_path)
        async with app.run_test(size=(120, 40)) as pilot:
            await _open_findings(pilot)
            await pilot.press("f")
            await waits.mounted(pilot, modals.ConfirmModal)
            await pilot.press("left", "enter")
            await app.workers.wait_for_complete()
            pending = list(ipc_requests.review_requests(saved.session_dir))
            assert len(pending) == 1
            request = review_actions.ActionRequest.model_validate_json(pending[0][1])
            assert request.source == "tui" and request.finding_ids == ("f1",)
            assert review_actions.read_review(saved.session_dir).version == 1
            review_actions.drain(event_log.EventSink(saved.logs_path), execution_id="live")
            finding = review_actions.read_review(saved.session_dir).findings[0]
            assert finding.fix_state == "submitted" and finding.status == "open"
            await pilot.press("r")
            await pilot.pause()
            assert "submitted" in _shown(app.screen.query_one("#finding-detail", widgets.Static))

    try:
        asyncio.run(scenario())
    finally:
        process.clear_worker_pid(saved.session_dir)


def test_offline_fix_requires_confirmation_and_reports_resume_failure(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A confirmed Fix resumes with the stored finding and keeps failed delivery visible."""
    saved = review_helpers.reviewed_session(tmp_path)
    calls: list[dict[str, Any]] = []

    def resume(cwd: pathlib.Path, session_id: str, **kwargs: Any) -> str:
        assert cwd == tmp_path and session_id == saved.session_id
        calls.append(kwargs)
        return "resume snapshot is unavailable"

    monkeypatch.setattr(spawn, "spawn_detached_resume", resume)

    async def scenario() -> None:
        app = home.Agent6HomeApp(saved.state_dir, tmp_path)
        async with app.run_test(size=(120, 40)) as pilot:
            await _open_findings(pilot)
            await pilot.press("f")
            await waits.mounted(pilot, modals.ConfirmModal)
            assert not calls
            await pilot.press("n")
            await waits.mounted(pilot, review.FindingsScreen)
            assert not calls
            await pilot.press("f")
            await waits.mounted(pilot, modals.ConfirmModal)
            await pilot.press("left", "enter")
            await app.workers.wait_for_complete()
            await pilot.pause()
            assert len(calls) == 1
            assert "Reproduce this report" in calls[0]["steer"]
            assert "Defect f1" in calls[0]["steer"]
            finding = review_actions.read_review(saved.session_dir).findings[0]
            assert finding.status == "open" and finding.fix_state == "failed"
            assert "resume snapshot is unavailable" in _shown(
                app.screen.query_one("#finding-detail", widgets.Static)
            )

    asyncio.run(scenario())


class _Closed:
    """A dashboard process that has ended."""

    returncode = 0

    def poll(self) -> int:
        return 0

    def wait(self, timeout: float | None = None) -> int:
        return 0


@pytest.mark.parametrize("capped", [True, False])
def test_each_follow_up_from_a_commands_view_runs_under_the_commands_caps(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capped: bool
) -> None:
    """`run --tui --max-usd 1.5` capped the run, and no follow-up that its view started.

    The view of a command takes its caps from its command line and opens another session first.
    """
    saved = review_helpers.reviewed_session(tmp_path)
    monkeypatch.chdir(tmp_path)
    caps = session_setup.BudgetOverrides(max_usd=1.5, max_tokens_fallback=1000, max_plan_points=2.0)
    launched: list[list[str]] = []

    def launch(argv: list[str], **_k: object) -> _Closed:
        launched.append(argv)
        return _Closed()

    with monkeypatch.context() as patched:
        patched.setattr(live.subprocess, "Popen", launch)
        with cli_run.session_frontend((), caps if capped else None).tui_session(
            saved.session_dir, True
        ):
            pass
    (argv,) = launched
    handed: list[list[str]] = []
    views: list[object] = []

    def resume(_cwd: pathlib.Path, _sid: str, *, flags: Sequence[str], **_k: object) -> str:
        handed.append(list(flags))
        return "resume snapshot is unavailable"

    async def act(pilot: Any) -> None:
        await pilot.pause()
        views.append(pilot.app)
        if len(views) == 1:
            pilot.app.exit(tui_app.TuiExit(open_next=saved.session_dir))
            return
        pilot.app.submit_instruction("carry on")
        await pilot.app.workers.wait_for_complete()
        pilot.app._dash.action_view_findings()
        await waits.mounted(pilot, review.FindingsScreen)
        await waits.wait_for(
            pilot, lambda: pilot.app.screen._selected() is not None, "the findings to load"
        )
        await pilot.press("f")
        await waits.mounted(pilot, modals.ConfirmModal)
        await pilot.press("left", "enter")
        await waits.wait_for(pilot, lambda: len(handed) == 2, "the fix to resume the session")
        await pilot.app.workers.wait_for_complete()
        pilot.app.exit()

    monkeypatch.setattr(spawn, "spawn_detached_resume", resume)
    headless = functools.partialmethod(textual_app.App.run, headless=True, auto_pilot=act)
    monkeypatch.setattr(textual_app.App, "run", headless)
    assert tui_entry.main(argv[argv.index("agent6.ui.tui") + 1 :]) == 0
    flags = ["--max-usd", "1.5", "--max-tokens-fallback", "1000", "--max-plan-points", "2.0"]
    assert handed == [flags if capped else []] * 2


@pytest.mark.parametrize("acknowledge_before_return", [False, True])
def test_confirmed_resume_displays_shared_receipt(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, acknowledge_before_return: bool
) -> None:
    saved = review_helpers.reviewed_session(tmp_path)
    fd: int | None = None

    def resume(cwd: pathlib.Path, session_id: str, *, steer: str, **kwargs: object) -> str:
        nonlocal fd
        assert cwd == tmp_path and session_id == saved.session_id
        assert "Review finding f1" in steer
        fd = lock.acquire_single_writer(saved.session_dir)
        assert fd is not None
        process.write_worker_pid(saved.session_dir, os.getpid())
        if acknowledge_before_return:
            review_actions.drain(
                event_log.EventSink(saved.logs_path), execution_id="resumed", resume_steer=steer
            )
        return ""

    monkeypatch.setattr(spawn, "spawn_detached_resume", resume)

    async def scenario() -> None:
        app = home.Agent6HomeApp(saved.state_dir, tmp_path)
        async with app.run_test(size=(120, 40)) as pilot:
            await _open_findings(pilot)
            await pilot.press("f")
            await waits.mounted(pilot, modals.ConfirmModal)
            await pilot.press("left", "enter")
            await app.workers.wait_for_complete()
            await pilot.pause()
            view = review_actions.read_review(saved.session_dir)
            finding = view.findings[0]
            assert view.version == (3 if acknowledge_before_return else 2)
            assert finding.status == "open" and finding.actions[0].source == "tui"
            assert len(finding.actions) == (2 if acknowledge_before_return else 1)
            pending = "" if acknowledge_before_return else "; submission acknowledgement pending"
            request = finding.actions[0].request_id
            assert _shown(app.screen.query_one("#review-result", widgets.Static)) == (
                f"session resumed to fix finding f1{pending} (request {request})"
            )

    try:
        asyncio.run(scenario())
    finally:
        process.clear_worker_pid(saved.session_dir)
        lock.release_single_writer(fd)


def test_merge_refusal_keeps_the_finding_ids_visible(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A refusal that comes only at the click, as of findings reopened meanwhile, shows whole."""
    saved = review_helpers.reviewed_session(tmp_path)
    notices: list[str] = []
    refusal = "merge refused: open block findings f1, f2"

    def permitted(*_args: object, **_kwargs: object) -> merge_plan.MergePreview:
        return merge_plan.MergePreview()

    def merge_refusal(*_args: object) -> tuple[merge_plan.MergeEnd, str]:
        return merge_plan.MergeEnd(2), refusal

    def notify(message: object, **_kwargs: object) -> None:
        notices.append(str(message))

    monkeypatch.setattr(merge_plan, "merge_preview", permitted)
    monkeypatch.setattr(home, "_merge_run", merge_refusal)

    async def scenario() -> None:
        app = home.Agent6HomeApp(saved.state_dir, tmp_path)
        monkeypatch.setattr(app, "notify", notify)
        async with app.run_test(size=(120, 40)) as pilot:
            await waits.mounted(pilot, home.HomeScreen)
            await pilot.press("m")
            await waits.mounted(pilot, modals.MergeModal)
            await pilot.press("left", "enter")
            await pilot.pause()
            assert refusal in notices

    asyncio.run(scenario())


def test_receipt_screen_expands_recorded_output(tmp_path: pathlib.Path) -> None:
    """The receipt uses collapsible literal output and never starts work on inspection."""
    from textual import app as textual_app

    saved = review_helpers.reviewed_session(tmp_path)
    with saved.logs_path.open("a", encoding="utf-8") as stream:
        stream.write(
            json.dumps(
                {
                    "type": "verify.end",
                    "command": ["pytest"],
                    "exit_code": 1,
                    "stdout_tail": "failed <literal>",
                    "stderr_tail": "error",
                }
            )
            + "\n"
        )

    async def scenario() -> None:
        app = textual_app.App[None]()
        async with app.run_test(size=(120, 45)) as pilot:
            app.push_screen(review.ReceiptScreen(saved.session_dir, tmp_path))
            await pilot.pause()
            summary = _shown(app.screen.query_one("#receipt-summary", widgets.Static))
            assert "capture completeness unknown" in summary
            assert "Testing (output cap: 2000 characters per stream)\n" in summary
            assert summary.count("2000 characters") == 1
            assert "complete capture" not in summary
            outputs = list(app.screen.query(widgets.Collapsible))
            assert len(outputs) == 2 and outputs[0].collapsed
            outputs[0].collapsed = False
            await pilot.pause()
            assert "failed <literal>" in _shown(list(outputs[0].query(widgets.Static))[-1])
            assert (
                str(app.screen.query_one("#receipt-revert", widgets.Button).label)
                == "Ask a session to revert…"
            )
            app.screen.query_one("#receipt-revert", widgets.Button).press()
            await waits.wait_for(
                pilot,
                lambda: (
                    bool(app.screen.query("#draft-input"))
                    and saved.session_id
                    in app.screen.query_one("#draft-input", widgets.TextArea).text
                ),
                "the reversal request in the new-work draft",
            )
            assert type(app.screen).__name__ == "NewWorkScreen"

    asyncio.run(scenario())


def test_denied_gate_story_is_not_running(tmp_path: pathlib.Path) -> None:
    """The diff pane settles an attempt whose command was denied."""
    from agent6.ui.tui import diff_pane
    from agent6.viewmodel.session import state
    from tests.unit import test_verification_evidence

    folded = state.fold_session(test_verification_evidence.denied_rows(tmp_path))
    pane = diff_pane.DiffPane(tmp_path, id="diff")
    text = pane._story(folded, None).plain
    assert "denied" in text and "running" not in text and "None" not in text
    assert "run_commands" in text


def test_fix_all_is_a_keymap_menu_and_footer_action() -> None:
    """Findings exposes Fix all open beside the per-finding Fix on every control surface."""
    from agent6.ui import keymap

    assert keymap.SCREEN_KEYS["findings"]["fix_all"] != keymap.SCREEN_KEYS["findings"]["fix"]
    assert ("fix_all", keymap.REVIEW_TEXT["fix_all"]) in review.FindingsScreen.FOOTER
    assert any(
        item.action == "fix_all" for menu in review.FindingsScreen.MENUS for item in menu.items
    )


def test_receipt_is_a_keymap_menu_and_footer_action(tmp_path: pathlib.Path) -> None:
    """Findings exposes the receipt through its normal menu, footer and keyboard."""
    from agent6.ui import keymap

    saved = review_helpers.reviewed_session(tmp_path)
    assert "receipt" in keymap.SCREEN_KEYS["findings"]
    assert ("receipt", keymap.REVIEW_TEXT["receipt"]) in review.FindingsScreen.FOOTER
    assert any(
        item.action == "receipt" for menu in review.FindingsScreen.MENUS for item in menu.items
    )
    assert "receipt" in keymap.SCREEN_KEYS

    async def scenario() -> None:
        app = home.Agent6HomeApp(saved.state_dir, tmp_path)
        async with app.run_test(size=(120, 40)) as pilot:
            await _open_findings(pilot)
            await pilot.press(keymap.SCREEN_KEYS["findings"]["receipt"])
            await waits.mounted(pilot, review.ReceiptScreen)
            await pilot.press(keymap.SCREEN_KEYS["receipt"]["close"].split(",")[0])
            await waits.mounted(pilot, review.FindingsScreen)

    asyncio.run(scenario())


def test_preview_names_trees_another_checkout_holds(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A review recorded on another checkout says so instead of printing git's bad-object line."""
    monkeypatch.chdir(tmp_path)
    subprocess.check_output(["git", "init", "-q"], cwd=tmp_path)
    saved = review_helpers.reviewed_session(tmp_path)
    panel = json.loads(saved.logs_path.read_text())
    panel["target"].update(base_tree="a" * 40, head_tree="b" * 40)
    saved.logs_path.write_text(json.dumps(panel) + "\n")

    async def scenario() -> None:
        app = tui_app.Agent6TUI(saved.session_dir)
        async with app.run_test(size=(120, 40)) as pilot:
            await pilot.pause()
            await pilot.press("ctrl+d")
            await waits.mounted(pilot, dashboard.DashboardScreen)
            await _dashboard_findings(pilot)
            await waits.mounted(pilot, review.FindingsScreen)
            await pilot.press("down")
            await pilot.pause()
            body = _shown(app.screen.query_one("#diff-body", widgets.Static))
            assert "not in this repository" in body, body
            assert "bad object" not in body

    asyncio.run(scenario())

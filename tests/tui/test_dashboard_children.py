from __future__ import annotations

import asyncio
import json
import os
import pathlib
import subprocess
import time

import pytest
import textual.widgets._footer as footer_widgets
from textual import pilot as textual_pilot
from textual import widgets

from agent6 import child_records, paths
from agent6.sessions import child_dispatch, completion, ipc, ipc_steer, layout, process
from agent6.ui import keymap
from agent6.ui.tui import app, conversation, dashboard, dashboard_children, menubar, modals
from agent6.viewmodel import transcript
from tests.tui import waits


def _events(directory: pathlib.Path, *rows: dict[str, object]) -> None:
    with (directory / layout.LOGS_NAME).open("a", encoding="utf-8") as journal:
        journal.writelines(json.dumps(row) + "\n" for row in rows)


@pytest.fixture
def family(tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch) -> pathlib.Path:
    """An active dispatch, two saved branches, a refused launch and a panel verdict."""
    repo = tmp_path / "repo"
    repo.mkdir()
    monkeypatch.chdir(repo)
    subprocess.run(["git", "init", "-q"], check=True)
    subprocess.run(["git", "commit", "-q", "--allow-empty", "-m", "base"], check=True)
    for sid in ("atlas-p1-l2", "atlas-p1-l3"):
        subprocess.run(["git", "branch", f"agent6/{sid}"], check=True)
    state = paths.state_dir(repo)
    start = int(time.time()) - 50
    root = layout.SessionLayout(state, "atlas")
    root.ensure()
    root.manifest_path.write_text(json.dumps({"version": 0, "session_id": "atlas", "mode": "run"}))
    _events(root.session_dir, {"type": "session.start", "mode": "run", "user_task": "Audit parser"})
    process.write_worker_pid(root.session_dir, os.getpid())
    for group, tasks in (
        ("atlas-p1", ("Check [flags]", "Read grammar", "Add tests", "Try route")),
        ("atlas-rpanel", ("Rank attempts",)),
    ):
        panel = group == "atlas-rpanel"
        children: list[child_dispatch.ChildRecord] = []
        for number, task in enumerate(tasks, 1):
            sid = f"{group}-l{number}"
            end, merge = None, None
            if number == 4:
                end = child_records.ChildEnd("never_started", error="git clone failed")
            else:
                child = layout.SessionLayout(
                    state, sid, layout.EVIDENCE_BUCKET if panel else "runs"
                )
                child.ensure()
                mode = "reviewer" if panel else "run"
                child.manifest_path.write_text(
                    json.dumps(
                        {
                            "version": 0,
                            "mode": mode,
                            "session_id": sid,
                            "models": {"driver": {"provider": "local", "model": "swift"}},
                            "parallel": {"parent": "atlas", "group": group, "number": number},
                        }
                    )
                )
                _events(
                    child.session_dir,
                    {"type": "session.start", "mode": mode, "user_task": task, "ts": start},
                    {
                        "type": "budget.update",
                        "input_total": 120,
                        "output_total": 4,
                        "usd_total": 0.03,
                        "usd_partial": True,
                    },
                    {"type": "tool.call", "turn": 2, "name": "read_file", "call_id": 1},
                )
                if not panel and number == 2:
                    _events(
                        child.session_dir,
                        {
                            "type": "session.stop",
                            "reason": "steer_abort",
                            "stopped_by": "parent",
                            "summary": "stopped by its parent after turn 2",
                            "verification": "unverified",
                            "ts": start + 12,
                        },
                    )
                elif panel or number > 1:
                    _events(
                        child.session_dir,
                        {
                            "type": "session.stop",
                            "reason": "answered" if panel else "finish_session",
                            "verification": "passed",
                            "ts": start + 12,
                        },
                    )
                else:
                    process.write_worker_pid(child.session_dir, os.getpid())
                if panel:
                    end = child_records.ChildEnd("finished")
                    merge = child_records.ChildMerge("no_changes")
                    completion.write_completion(
                        child.session_dir,
                        completion.CompletionRecord(
                            text='{"order":["B","A"],"summary":"B checks both flags"}',
                            stop_reason="answered",
                            output_tokens=10,
                            calls=1,
                        ),
                    )
                elif number > 1:
                    end = child_records.ChildEnd(
                        "stopped" if number == 2 else "finished",
                        stopped_by="parent" if number == 2 else "",
                        ref=f"agent6/{sid}",
                        commits=number - 1,
                    )
                    merge = child_records.ChildMerge("retained")
            children.append(
                child_dispatch.ChildRecord(
                    session_id=sid,
                    number=number,
                    task=task,
                    model="max:worker" if not panel and number == 1 else "alternate",
                    end=end,
                    merge=merge,
                )
            )
        child_dispatch.write_record(
            root.session_dir,
            child_dispatch.DispatchRecord(
                identity=group,
                source="panel" if panel else "model",
                owner="exec-1",
                turn=2,
                merge_policy="record_only" if panel else "rank",
                base="a" * 40,
                spec="",
                node_id=None if panel else "0002",
                children=tuple(children),
                state="complete" if panel else "running",
            ),
            now=start,
        )
    return root.session_dir


async def _open_dashboard(pilot: textual_pilot.Pilot[app.TuiExit]) -> dashboard.DashboardScreen:
    await pilot.press("ctrl+d")
    return await waits.mounted(pilot, dashboard.DashboardScreen)


@pytest.mark.parametrize("size", [(80, 24), (140, 40)])
def test_dashboard_child_rows(family: pathlib.Path, size: tuple[int, int]) -> None:
    """Each row shows the child's progress or its recorded result, including a refused launch."""

    async def scenario() -> None:
        tui = app.Agent6TUI(family)
        async with tui.run_test(size=size) as pilot:
            page = await _open_dashboard(pilot)
            table = page.query_one("#children", widgets.DataTable)
            table.focus()
            table.move_cursor(row=table.get_row_index("atlas-p1-l1"))
            await pilot.pause()
            assert table.row_count == 5
            assert 0 < table.region.height <= 9
            live = list(map(str, table.get_row("atlas-p1-l1")))
            assert {
                "attempt 1",
                "atlas-p1-l1",
                "Check [flags]",
                "local/swift (max:worker)",
                "running",
                "read_file",
                "2",
                "124",
                "~$0.03",
                "holds task 0002",
            } <= set(live)
            assert any(s.endswith("s") and s[:-1].isdigit() and int(s[:-1]) >= 50 for s in live)
            for sid, words in (
                (
                    "atlas-p1-l2",
                    (
                        "stopped by its parent · not merged; retained",
                        "1 commit",
                        "agent6/atlas-p1-l2",
                        "12s",
                    ),
                ),
                ("atlas-p1-l3", ("passed · retained", "2 commits", "agent6/atlas-p1-l3")),
                ("atlas-p1-l4", ("never started", "git clone failed", "alternate")),
                (
                    "atlas-rpanel-l1",
                    ("reviewer 1", "answered · no changes", "B > A", "B checks both flags"),
                ),
            ):
                row = " ".join(map(str, table.get_row(sid)))
                assert all(word in row for word in words), row
            if directory := os.getenv("TUI_CAPTURES"):
                capture = pathlib.Path(directory)
                capture.mkdir(exist_ok=True, parents=True)
                tui.save_screenshot(f"children-{size[0]}x{size[1]}.svg", path=str(capture))
            if size[0] == 80:
                await pilot.press("right", "right", "right")
                x = table.scroll_x
                assert x > 0
                with (family.parent / "atlas-p1-l1" / layout.LOGS_NAME).open("a") as log:
                    log.write('{"type":"tool.call","name":"run_command","turn":3,"call_id":2}\n')
                await waits.wait_for(
                    pilot,
                    lambda: "run_command" in map(str, table.get_row("atlas-p1-l1")),
                    "tool change",
                )
                assert table.scroll_x >= x

    asyncio.run(scenario())


@pytest.mark.parametrize("columns", [80, 120, 140])
def test_a_long_status_keeps_the_task_in_view(family: pathlib.Path, columns: int) -> None:
    """A message not taken yet widened the status, and the columns from task to spend left.

    The result column holds the status whole.
    """
    child = family.parent / "atlas-p1-l1"
    message = "Read the grammar first, then list what nobody documents"
    assert ipc_steer.submit_steer(child, message)

    async def scenario() -> None:
        tui = app.Agent6TUI(family)
        async with tui.run_test(size=(columns, 40)) as pilot:
            page = await _open_dashboard(pilot)
            table = page.query_one("#children", widgets.DataTable)

            def row() -> str:
                drawn = [line.text for line in tui.screen._compositor.render_strips()]
                return next((line for line in drawn if "attempt 1" in line), "")

            await waits.wait_for(pilot, lambda: "Check [flags]" in row(), "the task in view")
            assert "running" in row()
            if columns > 80:
                assert "~$0.03" in row()
            result = str(table.get_row(child.name)[-1])
            assert result.startswith("running · steer queued") and message in result
            assert "holds task 0002" in result

    asyncio.run(scenario())


def test_a_childs_ref_leaves_its_row_once_the_repository_drops_it(family: pathlib.Path) -> None:
    """The dashboard kept naming the ref a prune had deleted, and `retained` beside it."""
    sid = "atlas-p1-l3"
    path = family.parent / sid / "manifest.json"

    async def scenario() -> None:
        tui = app.Agent6TUI(family)
        async with tui.run_test(size=(140, 40)) as pilot:
            page = await _open_dashboard(pilot)
            table = page.query_one("#children", dashboard_children.ChildTable)
            row = " ".join(map(str, table.get_row(sid)))
            assert "passed · retained" in row and f"agent6/{sid}" in row
            path.write_text(
                json.dumps(
                    json.loads(path.read_text()) | {"merged": {"into": "main", "sha": "0" * 40}}
                )
            )
            subprocess.run(["git", "branch", "-D", f"agent6/{sid}"], check=True)
            await waits.wait_for(
                pilot,
                lambda: f"agent6/{sid}" not in " ".join(map(str, table.get_row(sid))),
                "the deleted ref to leave the row",
            )
            assert "passed · merged into main" in " ".join(map(str, table.get_row(sid)))
            assert "agent6/atlas-p1-l2" in " ".join(map(str, table.get_row("atlas-p1-l2")))

    asyncio.run(scenario())


def test_enter_keeps_the_child_id_when_rows_move(family: pathlib.Path) -> None:
    """A dispatch update inserts another row before the cursor without retargeting Enter."""

    async def scenario() -> None:
        tui = app.Agent6TUI(family)
        async with tui.run_test() as pilot:
            page = await _open_dashboard(pilot)
            table = page.query_one("#children", widgets.DataTable)
            table.move_cursor(row=table.get_row_index("atlas-p1-l2"))
            table.focus()
            record = child_dispatch.read_record(child_dispatch.record_path(family, "atlas-p1"))
            child_dispatch.write_record(
                family,
                record.model_copy(
                    update={
                        "identity": "atlas-p0",
                        "children": (
                            child_dispatch.ChildRecord(
                                session_id="atlas-p0-l1", number=1, task="Extra"
                            ),
                        ),
                    }
                ),
                now=time.time(),
            )
            await waits.wait_for(pilot, lambda: table.row_count == 6, "new dispatch row")
            await pilot.press("enter")
        assert tui.return_value == app.TuiExit(open_next=family.parent / "atlas-p1-l2")

    asyncio.run(scenario())


def test_enter_opens_the_reviewer_but_not_a_never_started_childs_prefix(
    family: pathlib.Path,
) -> None:
    """A missing child's id can prefix a real session in the same bucket."""
    (family.parent / "atlas-p1-l40").mkdir()
    reviewer = family.parent.parent / "reviewers" / "atlas-rpanel-l1"
    # A log without a readable manifest can still be opened for inspection.
    (reviewer / "manifest.json").unlink()

    async def scenario() -> None:
        tui = app.Agent6TUI(family)
        async with tui.run_test() as pilot:
            page = await _open_dashboard(pilot)
            table = page.query_one("#children", widgets.DataTable)
            table.focus()
            table.move_cursor(row=table.get_row_index("atlas-p1-l4"))
            await pilot.press("enter")
            assert tui.return_value is None
            table.move_cursor(row=table.get_row_index("atlas-rpanel-l1"))
            await pilot.press("enter")
        assert tui.return_value == app.TuiExit(open_next=reviewer)

    asyncio.run(scenario())


async def _highlight_live(
    pilot: textual_pilot.Pilot[app.TuiExit],
) -> widgets.DataTable[object]:
    page = await _open_dashboard(pilot)
    table = page.query_one("#children", widgets.DataTable)
    table.focus()
    table.move_cursor(row=table.get_row_index("atlas-p1-l1"))
    await pilot.pause()
    return table


def test_child_keys_show_in_the_footer_and_help(family: pathlib.Path) -> None:
    """The footer fits both live actions at 80 columns. Help names the same keys."""

    async def scenario() -> None:
        tui = app.Agent6TUI(family)
        async with tui.run_test(size=(80, 24)) as pilot:
            await _highlight_live(pilot)
            wanted = {"x": "Stop child", "m": "Message child"}
            assert {
                k: v.binding.description
                for k, v in tui.screen.active_bindings.items()
                if k in wanted and v.enabled and v.binding.show
            } == wanted

            def painted_keys() -> dict[str, str]:
                return {
                    key.key: key.description
                    for key in tui.screen.query(footer_widgets.FooterKey)
                    if key.key in wanted
                    and key.region.height
                    and key.region.right <= 80
                    and key.region.bottom <= 24
                }

            await waits.wait_for(pilot, lambda: painted_keys() == wanted, "visible child keys")
            await pilot.press("question_mark")
            await waits.mounted(pilot, menubar.HelpScreen)
            lines = [str(w.render()) for w in tui.screen.query(widgets.Static)]
            for key, label in wanted.items():
                assert any(label in line and line.strip().endswith(key) for line in lines), lines

    asyncio.run(scenario())


def test_message_and_stop_reach_only_the_highlighted_child(family: pathlib.Path) -> None:
    """The dialogs name the selected child. Only that child gets either IPC request."""
    child = family.parent / "atlas-p1-l1"
    sibling = family.parent / "atlas-p1-l2"

    async def scenario() -> None:
        tui = app.Agent6TUI(family)
        async with tui.run_test() as pilot:
            table = await _highlight_live(pilot)
            await pilot.press("m")
            await waits.mounted(pilot, modals.TextInputModal)
            assert child.name in str(tui.screen.query_one(widgets.Static).render())
            table.move_cursor(row=table.get_row_index(sibling.name))
            tui.screen.query_one(widgets.Input).value = "abort"
            await pilot.press("enter")
            assert ipc_steer.steer_request_pending(child) and ipc_steer.steer_answer_written(child)
            assert "abort" in (child / ipc_steer.STEER_ANSWER_FILE).read_text()
            assert not ipc_steer.steer_request_pending(
                family
            ) and not ipc_steer.steer_request_pending(sibling)
            table.move_cursor(row=table.get_row_index(child.name))
            await pilot.press("x")
            await waits.mounted(pilot, modals.ConfirmModal)
            assert child.name in str(tui.screen.query_one(widgets.Static).render())
            await pilot.press("escape")
            assert ipc.read_stop_request(child) is None
            await waits.mounted(pilot, dashboard.DashboardScreen)
            await pilot.press("x")
            await waits.mounted(pilot, modals.ConfirmModal)
            await pilot.press("left", "enter")
            assert (request := ipc.read_stop_request(child)) and request.now
            assert "abort" in (child / ipc_steer.STEER_ANSWER_FILE).read_text()
            assert ipc.read_stop_request(family) is None and not (
                ipc.read_stop_request(sibling) is not None
            )

    asyncio.run(scenario())


def test_a_childs_conversation_shows_the_message_sent_to_it(family: pathlib.Path) -> None:
    """It showed `Message from the operator:` alone, and the text only with detail expanded."""
    child = family.parent / "atlas-p1-l1"

    async def send() -> None:
        tui = app.Agent6TUI(family)
        async with tui.run_test() as pilot:
            await _highlight_live(pilot)
            await pilot.press("m")
            await waits.mounted(pilot, modals.TextInputModal)
            tui.screen.query_one(widgets.Input).value = "Check both flags"
            await pilot.press("enter")
            await waits.wait_for(
                pilot, lambda: ipc_steer.steer_answer_written(child), "the message to be written"
            )

    async def read() -> None:
        tui = app.Agent6TUI(child)
        async with tui.run_test() as pilot:
            page = await waits.mounted(pilot, conversation.ConversationScreen)

            def shown() -> str:
                chunks = page.query(".conv-chunk").results(widgets.Static)
                return "\n".join(str(chunk.content) for chunk in chunks)

            await waits.wait_for(pilot, lambda: "Check [flags]" in shown(), "the transcript")
            assert f"{transcript.OPERATOR} Check both flags" in shown()
            assert "Message from the operator:" not in shown()
            page.action_cycle_detail()  # expanded: what the child was sent, whole
            await pilot.pause()
            assert "Message from the operator:\n  Check both flags" in shown()

    asyncio.run(send())
    # The child journals the message as it takes it.
    sent = (child / ipc_steer.STEER_ANSWER_FILE).read_text(encoding="utf-8")
    _events(child, {"type": "steer.injected", "text": sent})
    asyncio.run(read())


def test_message_reaches_a_reviewer_in_a_later_batch(family: pathlib.Path) -> None:
    """A reviewer's number within its batch can differ from its row in the panel."""
    group = "atlas-rpanel"
    batch = group + "-b2"
    sid = batch + "-l1"
    record = child_dispatch.read_record(child_dispatch.record_path(family, group))
    reviewer = layout.SessionLayout(layout.layout_of(family).state_dir, sid, layout.EVIDENCE_BUCKET)
    reviewer.ensure()
    reviewer.manifest_path.write_text(
        json.dumps(
            {
                "version": 0,
                "mode": "reviewer",
                "session_id": sid,
                "parallel": {"group": batch, "number": 1, "parent": family.name},
            }
        )
    )
    _events(reviewer.session_dir, {"type": "session.start", "mode": "reviewer"})
    process.write_worker_pid(reviewer.session_dir, os.getpid())
    row = child_dispatch.ChildRecord(session_id=sid, number=2, task="Check ordering")
    child_dispatch.write_record(
        family,
        record.model_copy(update={"state": "running", "children": (*record.children, row)}),
        now=time.time(),
    )

    async def scenario() -> None:
        tui = app.Agent6TUI(family)
        async with tui.run_test() as pilot:
            table = await _highlight_live(pilot)
            table.move_cursor(row=table.get_row_index(sid))
            await pilot.press("m")
            await waits.mounted(pilot, modals.TextInputModal)
            tui.screen.query_one(widgets.Input).value = "Check both flags"
            await pilot.press("enter")
            assert ipc_steer.steer_request_pending(reviewer.session_dir)

    asyncio.run(scenario())


_QUEUED = "atlas-p2-l1"


def _place(family: pathlib.Path, where: str) -> None:
    """Record the second dispatch's child as queued, starting, running or cancelled."""
    end = child_records.ChildEnd("never_started", error="cancelled by parent")
    child = child_dispatch.ChildRecord(
        session_id=_QUEUED,
        number=1,
        task="Check spacing",
        queue_order=5,
        submitted=where in ("starting", "running"),
        end=end if where == "cancelled" else None,
    )
    if where == "running":
        run = layout.SessionLayout(layout.layout_of(family).state_dir, _QUEUED)
        run.ensure()
        lineage = {"parent": family.name, "group": "atlas-p2", "number": 1}
        run.manifest_path.write_text(
            json.dumps({"version": 0, "mode": "run", "session_id": _QUEUED, "parallel": lineage})
        )
        process.write_worker_pid(run.session_dir, os.getpid())
        _events(run.session_dir, {"type": "session.start", "mode": "run", "user_task": "Check"})
    record = child_dispatch.DispatchRecord(
        identity="atlas-p2",
        source="model",
        owner="exec-1",
        turn=2,
        base="a" * 40,
        children=(child,),
        state="running",
    )
    child_dispatch.write_record(family, record, now=time.time())


def _enabled(tui: app.Agent6TUI) -> dict[str, bool]:
    """Return whether the footer's child keys act on the highlighted row."""
    bound = tui.screen.active_bindings
    return {key: key in bound and bound[key].enabled for key in ("x", "m")}


def test_a_queued_child_takes_a_stop_and_no_message(family: pathlib.Path) -> None:
    """A queued row dimmed both keys. Only its message has no worker to read it."""
    _place(family, "queued")

    async def scenario() -> None:
        tui = app.Agent6TUI(family)
        async with tui.run_test(size=(140, 40)) as pilot:
            table = await _highlight_live(pilot)
            page = tui.screen
            assert _enabled(tui) == {"x": True, "m": True}
            table.move_cursor(row=table.get_row_index(_QUEUED))
            await pilot.pause()
            assert _enabled(tui) == {"x": True, "m": False}
            await pilot.press("m")
            assert tui.screen is page
            await pilot.press("x")
            await waits.mounted(pilot, modals.ConfirmModal)
            await pilot.press("escape")
            await waits.mounted(pilot, dashboard.DashboardScreen)
            assert not ipc.read_background_stops(family)
            # The same row takes a message once its child runs.
            _place(family, "running")
            await waits.wait_for(pilot, lambda: _enabled(tui)["m"], "the message key")

    asyncio.run(scenario())


@pytest.mark.parametrize("became", ["queued", "starting", "running", "cancelled"])
def test_a_queued_childs_stop_follows_where_the_child_got_to(
    family: pathlib.Path, became: str
) -> None:
    """The child can start or be cancelled while its confirmation is open."""
    _place(family, "queued")
    said, severity = {
        "queued": (f"stop requested for queued child {_QUEUED}", "information"),
        "starting": (f"{_QUEUED} stop requested", "information"),
        "running": (f"{_QUEUED} stop requested", "information"),
        "cancelled": (f"Child {_QUEUED} changed or ended. Nothing sent.", "warning"),
    }[became]

    async def scenario() -> None:
        tui = app.Agent6TUI(family)
        async with tui.run_test(size=(140, 40)) as pilot:
            table = await _highlight_live(pilot)
            table.move_cursor(row=table.get_row_index(_QUEUED))
            await pilot.pause()
            await pilot.press("x")
            await waits.mounted(pilot, modals.ConfirmModal)
            _place(family, became)
            await pilot.press("left", "enter")
            await waits.wait_for(pilot, lambda: bool(tui._notifications), "the notice")
            assert [(n.message, n.severity) for n in tui._notifications] == [(said, severity)]

    asyncio.run(scenario())
    asked = {_QUEUED} if became in ("queued", "starting") else set()
    assert ipc.read_background_stops(family) == asked
    child = family.parent / _QUEUED
    request = ipc.read_stop_request(child) if child.is_dir() else None
    assert (request is not None and request.now) == (became == "running")


def test_no_controls_for_children_that_never_started_or_ended(family: pathlib.Path) -> None:
    async def scenario() -> None:
        tui = app.Agent6TUI(family)
        async with tui.run_test() as pilot:
            table = await _highlight_live(pilot)
            page = tui.screen
            keys = keymap.SCREEN_KEYS["dashboard"]
            for sid in ("atlas-p1-l2", "atlas-p1-l3", "atlas-p1-l4", "atlas-rpanel-l1"):
                table.move_cursor(row=table.get_row_index(sid))
                for action in ("stop_child", "message_child"):
                    bound = page.active_bindings.get(keys[action])
                    assert bound is None or not bound.enabled
                    await pilot.press(keys[action])
                    assert tui.screen is page
            assert not (family.parent / "atlas-p1-l4").exists()

    asyncio.run(scenario())


@pytest.mark.parametrize(("key", "changed"), [("m", "ended"), ("x", "parent"), ("m", "worker")])
def test_action_rechecks_the_child_on_submit(family: pathlib.Path, key: str, changed: str) -> None:
    """An end, a different parent or a replacement worker invalidates an open dialog."""
    child = family.parent / "atlas-p1-l1"

    async def scenario() -> None:
        tui = app.Agent6TUI(family)
        async with tui.run_test() as pilot:
            await _highlight_live(pilot)
            page = tui.screen
            await pilot.press(key)
            await waits.mounted(pilot, modals.TextInputModal if key == "m" else modals.ConfirmModal)
            if changed == "ended":
                _events(child, {"type": "session.stop", "reason": "finish_session"})
            elif changed == "parent":
                path = child / "manifest.json"
                record = json.loads(path.read_text())
                record["parallel"]["parent"] = "other"
                path.write_text(json.dumps(record))
            else:
                process.write_worker_pid(child, os.getppid())
            if key == "m":
                tui.screen.query_one(widgets.Input).value = "check both flags"
                await pilot.press("enter")
            else:
                await pilot.press("left", "enter")
            assert tui.screen is page
            assert not ipc_steer.steer_request_pending(child) and not (
                ipc.read_stop_request(child) is not None
            )

    asyncio.run(scenario())

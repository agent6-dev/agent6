# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""`paintRun` reads the session id it was given, never a free `id`.

The commit picker fetched `/api/session/<id>/diff` with a bare `id`, which is a
parameter of `renderRun`, not of `paintRun`: under "use strict" every commit
selection threw ReferenceError and rendered "id is not defined", so per-commit
diffs and the as-of panels were unreachable on the web.
"""

from __future__ import annotations

import json
import re

from agent6.ui.web import page


def _paint_run_body() -> str:
    start = page.CLIENT_JS.index("function paintRun(")
    end = page.CLIENT_JS.index("function renderDiff(", start)
    return page.CLIENT_JS[start:end]


def test_paint_run_reads_no_free_id() -> None:
    body = _paint_run_body()
    # A bare `id` token: not a property, not `_id`, not a key, not the string 'id'.
    bare = [m.start() for m in re.finditer(r"(?<![.\w'\"])id(?![\w:'\"])", body)]
    declared = body.find("const id = s.session_id || cards._id")
    assert not bare or 0 <= declared < bare[0], "paintRun reads an `id` it does not declare"


def test_the_commit_picker_fetches_with_the_cards_own_id() -> None:
    body = _paint_run_body()
    assert body.count("cards._base") >= 2


def test_the_ended_row_holds_only_the_harness_end_sentence() -> None:
    """An end the model wrote itself is the conversation's last line, not a panel row."""
    body = _paint_run_body()
    ended = next(line for line in body.splitlines() if "add('ended'" in line)
    assert "s.stop_reason" in ended
    for reason in ("answered", "finish_planning", "finish_session", "silent_finish"):
        assert f"'{reason}'" in body


def test_the_machine_watch_gates_on_the_shared_refusals() -> None:
    """Every machine input consumes the wire refusals, without a second gate."""
    start = page.CLIENT_JS.index("function paintMachine(")
    body = page.CLIENT_JS[start : page.CLIENT_JS.index("\nfunction ", start + 1)]
    assert "m.refusals" in body, "the machine watch derives its own gating"
    assert "notRunning" not in body
    assert "canAnswer ? (data.reasoning || {}) : {}" in body
    assert "!!refusals.steer || !cards._state" not in body
    assert "cards._steer_btn.disabled = !!refusals.steer" in body
    assert "cards._msg_btn.disabled = !!refusals.poke" in body
    assert "cards._stop_btn.disabled = !!refusals.stop" in body
    assert "cards._input.disabled = !!refusals.steer && !!refusals.poke" in body


def test_the_machine_header_paints_the_wire_status_as_a_pill() -> None:
    """The detail view renders the machine's `status_label` and its level as the hub row does."""
    start = page.CLIENT_JS.index("function paintMachine(")
    body = page.CLIENT_JS[start : page.CLIENT_JS.index("\nfunction ", start + 1)]
    assert "pill(m.status_level, m.status_label)" in body
    assert "const word =" not in body


def test_a_stop_and_an_end_each_notify_once_across_a_resume() -> None:
    """The worker_lost banner and the ended banner have their own flags.

    One flag for both never announced the end after a stop and a resume.
    """
    start = page.CLIENT_JS.index("function paintMachine(")
    body = page.CLIENT_JS[start : page.CLIENT_JS.index("\nfunction ", start + 1)]
    assert "m.worker_lost && !ctx.lostNotified" in body
    assert "m.ended && !ctx.endedNotified" in body
    assert "ctx.lostNotified = false" in body
    # The first paint seeds the flag: a stop the page opened on is not news.
    start = page.CLIENT_JS.index("function machineNotify(")
    seed = page.CLIENT_JS[start : page.CLIENT_JS.index("\nfunction ", start + 1)]
    assert "ctx.lostNotified = !!m.worker_lost" in seed


def test_the_machine_composer_hint_names_enter() -> None:
    """Every docked entry's hint says what Enter does, the machine composer's included."""
    start = page.CLIENT_JS.index("async function renderMachine")
    body = page.CLIENT_JS[start : page.CLIENT_JS.index("function paintMachine(", start)]
    assert "hint.append(...enterHint('Enter sends, Shift+Enter newline', 'Enter newline'));" in body


def test_the_machine_snapshot_gates_controls_before_the_stream_arrives() -> None:
    """The one-shot wire payload is painted before any stream frame."""
    start = page.CLIENT_JS.index("async function renderMachine")
    body = page.CLIENT_JS[start : page.CLIENT_JS.index("function paintMachine(", start)]
    assert "const initial = await getJSON(base)" in body
    assert body.index("paintMachine(") < body.index("openStream(")


def test_worker_loss_leaves_the_machine_event_source_ready_for_a_resume() -> None:
    """EOF reconnects to a resumed machine; only a journaled end closes the stream."""
    start = page.CLIENT_JS.index(
        "live = openStream(", page.CLIENT_JS.index("async function renderMachine")
    )
    body = page.CLIENT_JS[start : page.CLIENT_JS.index("if (!hbTimer)", start)]
    close_line = next(line for line in body.splitlines() if "data.machine &&" in line)
    assert ".ended" in close_line
    assert "worker_lost" not in close_line


def test_enter_submits_the_available_machine_composer_verb() -> None:
    """Enter sends the one enabled verb; Shift+Enter remains a textarea newline."""
    start = page.CLIENT_JS.index("async function renderMachine")
    body = page.CLIENT_JS[start : page.CLIENT_JS.index("function machineNotify(", start)]
    handler_start = body.index("din.onkeydown")
    key_handler = body[handler_start : body.index("\n  };", handler_start)]
    assert "if (enterSends(e))" in key_handler
    assert "function enterSends(e) { return e.key === 'Enter' && !e.shiftKey" in page.CLIENT_JS
    assert "e.preventDefault()" in key_handler
    assert "!steerBtn.disabled" in key_handler and "steerBtn.click()" in key_handler
    assert "!msgBtn.disabled" in key_handler and "msgBtn.click()" in key_handler


def test_the_web_approval_box_offers_every_answer() -> None:
    """The box draws its buttons from `ui.keymap`, so a new answer cannot go unoffered.

    The buttons are the answers the prompt lists, each in the table's word, as the CLI and TUI
    say it.
    """
    from agent6.ui import keymap

    script = page.client_script("client_run.js")
    table = json.loads(script.removeprefix("const approvalAnswers = ").split(";\n", 1)[0])
    assert [(row["answer"], row["label"]) for row in table] == [
        (entry.answer, entry.display_label.capitalize()) for entry in keymap.APPROVAL_ANSWERS
    ]
    start = page.CLIENT_JS.index("for (const ap of")
    body = page.CLIENT_JS[start : page.CLIENT_JS.index("for (const q of", start)]
    assert "for (const a of approvalAnswers)" in body
    assert "(ap.answers || []).includes(a.answer)" in body
    # One box, the approval the server will take an answer to.
    assert "ap.id !== s.open_approval" in body


def test_a_failure_toast_holds_until_it_is_dismissed() -> None:
    """Messages stack, and a captured refusal stays until dismissed.

    One 4-second toast at one position overlapped and vanished before it could be read.
    """
    start = page.CLIENT_JS.index("function toast(")
    body = page.CLIENT_JS[start : page.CLIENT_JS.index("\nfunction ", start + 1)]
    assert "setTimeout" in body, "a confirmation still clears itself"
    assert "level === true || level === 'error' ? 'bad'" in body, "a failure is not held"
    assert "if (kind)" in body and "t.remove()" in body, "a failure has no dismiss"
    assert "#toasts" in page.PAGE_HTML, "the stack has no container style"


def test_toasts_are_announced() -> None:
    """The toast stack was a bare div, so a screen reader announced no message."""
    # role=status implies aria-atomic=true, which re-reads every toast still showing.
    region = '<div id="toasts" role="status" aria-live="polite" aria-atomic="false"></div>'
    assert region in page.PAGE_HTML
    start = page.CLIENT_JS.index("function toast(")
    body = page.CLIENT_JS[start : page.CLIENT_JS.index("\nfunction ", start + 1)]
    assert "t.setAttribute('role', kind === 'hold' ? 'status' : 'alert')" in body, (
        "a failure is not announced at once"
    )


def test_the_machine_page_offers_stop() -> None:
    """The page can park a machine at its next transition, as `machine stop` does."""
    start = page.CLIENT_JS.index("async function renderMachine")
    body = page.CLIENT_JS[start : page.CLIENT_JS.index("function paintMachine(", start)]
    assert "'/stop'" in body or "+ '/stop'" in body
    assert "cards._stop_btn" in page.CLIENT_JS


def test_the_in_flight_mark_needs_a_live_run() -> None:
    """A dead run's Overview card shows no working ellipsis.

    A killed worker leaves a `model.call` with no `model.result`, so `in_flight` stays true.
    """
    body = _paint_run_body()
    assert "r.in_flight && s.live" in body, "the in-flight mark must read liveness too"


def test_a_typed_stream_error_is_not_replayed_on_reconnect() -> None:
    """A server-side stream error closes that stream after showing its reason.

    Automatic reconnect would replay the same terminal frame forever.
    """
    from importlib import resources

    web = resources.files("agent6.ui.web")
    for name in ("client_run.js", "client_machine.js"):
        source = web.joinpath(name).read_text(encoding="utf-8")
        error_branch = next(line for line in source.splitlines() if "type === 'error'" in line)
        assert "closeLive()" in error_branch, name
        assert "toast(" in error_branch and ", true)" in error_branch, name


def test_a_submitted_prompt_disables_its_controls_until_repaint() -> None:
    """After a successful answer POST the prompt's controls stay disabled until a frame removes it.

    A failed POST restores the controls.
    """
    assert "async function postPrompt(" in page.CLIENT_JS
    # The question box posts an answer, and the approval box below it posts a decision.
    start = page.CLIENT_JS.index("function questionBox(")
    body = page.CLIENT_JS[start : page.CLIENT_JS.index("function paintDetails(", start)]
    assert body.count("postPrompt(box, base + '/answer'") == 1
    assert body.count("postPrompt(box, base + '/approve'") == 1
    helper = page.CLIENT_JS[page.CLIENT_JS.index("function setPromptBusy(") : start]
    assert "querySelectorAll('button,input')" in helper
    assert "setBusy(control, busy)" in helper
    assert "setPromptBusy(box, false)" in helper


def test_the_web_tool_row_counts_the_args_lines_it_drops() -> None:
    """The web row folds every args line, as the TUI row does."""
    start = page.CLIENT_JS.index("// Tool rows open")
    body = page.CLIENT_JS[start : page.CLIENT_JS.index("// shells:", start)]
    extra = body[body.index("const extra") : body.index("\n", body.index("const extra"))]
    assert "args_preview" in extra, extra


def test_delete_is_gated_on_the_run_being_over() -> None:
    """Delete dims itself on a live run, as Merge does, instead of asking and then refusing."""
    assert "cards._rm_btn = rmBtn" in page.CLIENT_JS
    start = page.CLIENT_JS.index("function paintRun(")
    body = page.CLIENT_JS[start : page.CLIENT_JS.index("function renderDiff(", start)]
    assert "cards._rm_btn.disabled = !isDead" in body

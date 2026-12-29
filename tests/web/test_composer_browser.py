# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""The docked composers driven in a browser: a session's send button, and Enter on each device."""

from __future__ import annotations

import base64
import json
import pathlib
import subprocess
from collections.abc import Callable, Iterator
from typing import TYPE_CHECKING

import pytest

from agent6 import paths
from tests.unit import test_operator_images
from tests.web import session_logs, signin, test_machine_browser, test_web_browser

if TYPE_CHECKING:
    from playwright.sync_api import Browser, BrowserContext, FloatRect, Locator, Page, Route

pytestmark = pytest.mark.browser
browser = test_web_browser.browser
open_page = test_web_browser.open_page
port = test_web_browser.port

OpenPage = Callable[[int], tuple["Page", list[str]]]
TouchPage = Callable[[int, int, int, bool], "Page"]
# The agent finished the run, so a resume needs an instruction; a run out of turns resumes bare.
STOP = {"type": "session.stop", "reason": "finish_session", "verification": "passed"}
OUT_OF_TURNS = {"type": "session.stop", "reason": "max_turns", "verification": "failed"}
# Each docked composer's page and the request its Enter sends from a keyboard.
COMPOSERS = {
    "session": ("#/session/live-AAA111", "/api/session/live-AAA111/steer"),
    "new work": ("#/", "/api/session/new"),
    "create machine": ("#/machines", "/api/machine/create"),
    "machine": ("#/machine/working", "/api/machine/working/steer"),
}


def _box(locator: Locator) -> FloatRect:
    box = locator.bounding_box()
    assert box is not None
    return box


@pytest.fixture
def touch_page(browser: Browser) -> Iterator[TouchPage]:
    """Open a signed-in page in a context with or without a touch screen, failing on page errors."""
    contexts: list[BrowserContext] = []
    errors: list[str] = []

    def _open(port: int, width: int, height: int, touch: bool) -> Page:
        context = browser.new_context(
            viewport={"width": width, "height": height},
            has_touch=touch,
            is_mobile=touch and width <= 480,
        )
        contexts.append(context)
        context.add_init_script(
            f"localStorage.setItem('a6-token', {json.dumps(signin.token(port))})"
        )
        page = context.new_page()
        page.on("pageerror", lambda exc: errors.append(f"pageerror: {exc}"))
        return page

    try:
        yield _open
        assert not errors, errors
    finally:
        for context in contexts:
            context.close()


@pytest.mark.parametrize("width", [1440, 390])
def test_a_sessions_button_sits_right_of_its_entry_and_sends_what_enter_sends(
    open_page: OpenPage, port: int, tmp_path: pathlib.Path, width: int
) -> None:
    """A session's composer had no button: Enter was its only way to send."""
    from playwright.sync_api import expect

    session_logs.write_run(tmp_path, "live-AAA111", [], live=True)
    session_logs.write_run(tmp_path, "ended-AAA111", [STOP])
    page, errors = open_page(port)
    page.set_viewport_size({"width": width, "height": 900})
    page.route("**/api/session/*/steer", lambda route: route.fulfill(json={"message": "sent"}))
    page.route("**/api/session/*/resume", lambda route: route.fulfill(json={}))
    entry = page.locator(".composer textarea")
    steer = {"text": "check the tests"}
    resume = {"text": "check the tests", "preset": "", "model": "", "effort": ""}
    for session, name, verb, body in (
        ("live-AAA111", "Send", "steer", steer),
        ("ended-AAA111", "Send", "resume", resume),
    ):
        page.goto(f"http://127.0.0.1:{port}/#/session/{session}")
        button = page.get_by_role("button", name=name, exact=True)
        sent: list[object] = []
        for press in (lambda: entry.press("Enter"), button.click):
            page.reload()  # a resume holds the composer while it waits for the run to come live
            entry.fill("check the tests")
            expect(button).to_be_enabled()
            field, key = _box(entry), _box(button)
            assert key["x"] >= field["x"] + field["width"]
            assert key["y"] + key["height"] == pytest.approx(field["y"] + field["height"], abs=0.5)
            with page.expect_request(f"**/api/session/{session}/{verb}") as request:
                press()
            sent.append(request.value.post_data_json)
        assert sent == [body, body]
    # A typed directive runs from the button as from Enter.
    page.reload()
    entry.fill("/restate")
    page.get_by_role("button", name="Send", exact=True).click()
    expect(page.get_by_role("dialog", name="Since your last message")).to_be_visible()
    assert not errors


def test_a_phones_session_button_is_a_named_icon_that_leaves_the_entry_the_row(
    touch_page: TouchPage, port: int, tmp_path: pathlib.Path
) -> None:
    """A phone's session composer had no button; a worded one would crowd its entry."""
    from playwright.sync_api import expect

    session_logs.write_run(tmp_path, "ended-AAA111", [STOP])
    page = touch_page(port, 390, 844, True)
    page.goto(f"http://127.0.0.1:{port}/#/session/ended-AAA111")
    button = page.get_by_role("button", name="Send", exact=True)
    expect(button).to_have_attribute("title", "Send")
    expect(button.locator("svg")).to_be_visible()
    expect(button.locator("span")).to_be_hidden()
    entry = page.locator(".composer textarea")
    row, field, key = _box(entry.locator("..")), _box(entry), _box(button)
    assert key["width"] == key["height"] == field["height"]
    assert key["x"] >= field["x"] + field["width"] and key["y"] == field["y"]
    assert field["width"] > 0.8 * row["width"]


@pytest.mark.parametrize("font", [16, 20])
def test_a_phones_live_placeholder_fits_beside_the_send_icon(
    touch_page: TouchPage, port: int, tmp_path: pathlib.Path, font: int
) -> None:
    """Beside the icon, a 360px phone cut "steer this session… (type / for directives)" mid-word."""
    from playwright.sync_api import expect

    session_logs.write_run(tmp_path, "live-AAA111", [], live=True)
    page = touch_page(port, 360, 800, True)
    page.context.new_cdp_session(page).send("Page.setFontSizes", {"fontSizes": {"standard": font}})
    page.goto(f"http://127.0.0.1:{port}/#/session/live-AAA111")
    entry = page.locator(".composer textarea")
    expect(entry).to_have_attribute("placeholder", "message the session")  # the first frame
    assert page.evaluate("parseFloat(getComputedStyle(document.documentElement).fontSize)") == font
    need, room = entry.evaluate("""f => { const s = getComputedStyle(f);
      const text = document.createElement('canvas').getContext('2d');
      text.font = s.fontSize + ' ' + s.fontFamily;
      return [text.measureText(f.placeholder).width,
              f.clientWidth - parseFloat(s.paddingLeft) - parseFloat(s.paddingRight)]; }""")
    assert need <= room


def test_a_sessions_button_waits_for_something_to_send(
    open_page: OpenPage, port: int, tmp_path: pathlib.Path
) -> None:
    """An empty Send does nothing, and an empty Resume of a run the agent finished is refused."""
    from playwright.sync_api import expect

    session_logs.write_run(tmp_path, "live-AAA111", [], live=True)
    session_logs.write_run(tmp_path, "ended-AAA111", [STOP])
    session_logs.write_run(tmp_path, "short-AAA111", [OUT_OF_TURNS])
    page, errors = open_page(port)
    entry = page.locator(".composer textarea")
    for session, name, placeholder, bare in (
        ("live-AAA111", "Send", "message the session", False),
        ("ended-AAA111", "Send", "what should it do next…", False),
        ("short-AAA111", "Resume", "continue this session…", True),
    ):
        page.goto(f"http://127.0.0.1:{port}/#/session/{session}")
        expect(entry).to_have_attribute("placeholder", placeholder)  # the first frame
        button = page.get_by_role("button", name=name, exact=True)
        entry.fill("check the tests")
        expect(button).to_be_enabled()
        entry.fill("  ")
        if bare:
            expect(button).to_be_enabled()
        else:
            expect(button).to_be_disabled()
    assert not errors


def test_enter_in_an_empty_composer_resumes_nothing(
    open_page: OpenPage, port: int, tmp_path: pathlib.Path
) -> None:
    """Enter in an ended run's empty composer resumed the run; only the Resume button does."""
    from playwright.sync_api import expect

    session_logs.write_run(tmp_path, "short-AAA111", [OUT_OF_TURNS])
    page, errors = open_page(port)
    resumes: list[object] = []

    def resume(route: Route) -> None:
        resumes.append(route.request.post_data_json)
        route.fulfill(json={})

    page.route("**/api/session/*/resume", resume)
    page.goto(f"http://127.0.0.1:{port}/#/session/short-AAA111")
    entry = page.locator(".composer textarea")
    expect(entry).to_have_attribute("placeholder", "continue this session…")
    button = page.get_by_role("button", name="Resume", exact=True)
    expect(button).to_be_enabled()
    entry.press("Enter")
    entry.press("Control+Enter")
    page.wait_for_timeout(500)
    assert resumes == []
    expect(entry).to_be_focused()
    expect(entry).to_have_value("")
    with page.expect_request("**/api/session/short-AAA111/resume") as request:
        button.click()
    assert request.value.post_data_json == {"text": "", "preset": "", "model": "", "effort": ""}
    assert not errors


def test_a_follow_up_to_a_finished_session_reads_as_a_message(
    open_page: OpenPage, port: int, tmp_path: pathlib.Path
) -> None:
    """A typed follow-up raised a "resuming the run…" toast, and the hint said Enter resumes."""
    from playwright.sync_api import expect

    session_logs.write_run(tmp_path, "ended-AAA111", [STOP])
    page, errors = open_page(port)
    page.route("**/api/session/*/resume", lambda route: route.fulfill(json={}))
    page.goto(f"http://127.0.0.1:{port}/#/session/ended-AAA111")
    entry = page.locator(".composer textarea")
    expect(entry).to_have_attribute("placeholder", "what should it do next…")
    hint = page.locator(".composer .hint .on-keys")
    expect(hint).to_have_text("Enter sends · Shift+Enter newline")
    entry.fill("check the tests")
    with page.expect_response("**/api/session/ended-AAA111/resume"):
        entry.press("Enter")
    page.wait_for_timeout(300)  # a toast follows the response at once
    assert page.locator(".toast").all_inner_texts() == []  # not an expect: a note fades in 4 s
    assert not errors


@pytest.mark.parametrize("press", ["click", "space", "tap"])
def test_a_send_from_the_button_leaves_the_focus_in_the_entry(
    touch_page: TouchPage, port: int, tmp_path: pathlib.Path, press: str
) -> None:
    """A send from the button left the focus on the page, which closes a phone's keyboard.

    The emptied entry disables the button, and a disabled button cannot take the focus back.
    A click or a tap keeps the focus in the entry throughout, so a phone's keyboard stays open.
    """
    from playwright.sync_api import expect

    session_logs.write_run(tmp_path, "live-AAA111", [], live=True)
    width, height = (390, 844) if press == "tap" else (1440, 900)
    page = touch_page(port, width, height, press == "tap")
    page.route("**/api/session/*/steer", lambda route: route.fulfill(json={"message": "sent"}))
    page.goto(f"http://127.0.0.1:{port}/#/session/live-AAA111")
    entry = page.locator(".composer textarea")
    button = page.get_by_role("button", name="Send", exact=True)
    entry.fill("check the tests")
    expect(button).to_be_enabled()
    if press == "space":
        entry.press("Tab")
        expect(button).to_be_focused()
    entry.evaluate("e => { window.blurs = 0; e.addEventListener('blur', () => window.blurs++); }")
    with page.expect_request("**/api/session/live-AAA111/steer"):
        if press == "click":
            button.click()
        elif press == "tap":
            button.tap()
        else:
            page.keyboard.press("Space")
    expect(entry).to_have_value("")
    expect(button).to_be_disabled()
    expect(entry).to_be_focused()
    assert page.evaluate("window.blurs") == 0


@pytest.mark.parametrize("touch", [False, True], ids=["keyboard", "touch"])
@pytest.mark.parametrize("composer", list(COMPOSERS))
def test_enter_sends_from_a_keyboard_and_types_a_new_line_on_a_touch_screen(
    touch_page: TouchPage,
    port: int,
    tmp_path: pathlib.Path,
    composer: str,
    touch: bool,
) -> None:
    """A touch screen's Enter sent the composer's text, and its keyboard has no Shift+Enter.

    Each composer's hint names what Enter does there. On a touch screen Ctrl+Enter sent nothing,
    though a tablet's hardware keyboard types it.
    """
    from playwright.sync_api import expect

    machine = test_machine_browser
    session_logs.write_run(tmp_path, "live-AAA111", [], live=True)
    machine._machine(tmp_path, "working", machine.LOOP, [], machine._talk(2), alive=True)
    where, endpoint = COMPOSERS[composer]
    page = touch_page(port, 820, 1180, touch)
    sent: list[str] = []

    def record(route: Route) -> None:
        if route.request.method == "GET":
            route.continue_()
        else:
            sent.append(route.request.url.split(f":{port}", 1)[1])
            route.fulfill(json={})

    page.route("**/api/**", record)
    page.goto(f"http://127.0.0.1:{port}/{where}")
    assert page.evaluate("matchMedia('(pointer: coarse)').matches") is touch
    entry = page.locator(".composer.dock textarea")
    hint = page.locator(".composer.dock .hint")
    entry.fill("check")
    if touch:
        entry.press("Enter")
        entry.press_sequentially("the tests")
        expect(entry).to_have_value("check\nthe tests")
        expect(hint).to_contain_text("Enter newline", use_inner_text=True)
        expect(hint).not_to_contain_text("Shift+Enter", use_inner_text=True)
        page.wait_for_timeout(300)
        assert sent == []
        with page.expect_response(f"**{endpoint}"):
            entry.press("Control+Enter")
        assert sent == [endpoint]
    else:
        with page.expect_response(f"**{endpoint}"):
            entry.press("Enter")
        expect(hint).to_contain_text("Shift+Enter newline", use_inner_text=True)
        expect(hint.locator(".on-touch")).to_be_hidden()
        assert sent == [endpoint]


@pytest.mark.parametrize("font", [16, 20])
@pytest.mark.parametrize("width", [1440, 1024, 820, 390])
def test_a_sessions_button_keeps_its_entrys_line_height_and_bottom_edge(
    open_page: OpenPage, port: int, tmp_path: pathlib.Path, width: int, font: int
) -> None:
    """The button is one line of the entry tall, as wide as its word or a square icon, at any font.

    It stays on the entry's bottom edge while the entry grows.
    """
    from playwright.sync_api import expect

    session_logs.write_run(tmp_path, "ended-AAA111", [STOP])
    page, errors = open_page(port)
    page.set_viewport_size({"width": width, "height": 900})
    page.context.new_cdp_session(page).send("Page.setFontSizes", {"fontSizes": {"standard": font}})
    page.goto(f"http://127.0.0.1:{port}/#/session/ended-AAA111")
    entry = page.locator(".composer textarea")
    button = page.get_by_role("button", name="Send", exact=True)
    expect(entry).to_have_attribute("placeholder", "what should it do next…")  # the first frame
    field, key = _box(entry), _box(button)
    assert field["height"] == pytest.approx(2 * font, abs=0.1)  # --ctl-h, 2rem
    assert key["height"] == pytest.approx(field["height"], abs=0.1)
    assert key["y"] + key["height"] == pytest.approx(field["y"] + field["height"], abs=0.5)
    if width <= 48.75 * font:  # the phone layout: a square icon
        expect(button.locator("svg")).to_be_visible()
        assert key["width"] == pytest.approx(key["height"], abs=0.1)
    else:  # the word, in the standard padding and no wider
        word = _box(button.locator("span"))
        padding = page.evaluate(
            "parseFloat(getComputedStyle(document.documentElement).fontSize) * 0.75"
        )
        assert key["width"] == pytest.approx(word["width"] + 2 * padding + 2, abs=0.5)
    entry.fill("one\ntwo\nthree")
    field, key = _box(entry), _box(button)
    assert field["height"] > 2 * key["height"]
    assert key["y"] + key["height"] == pytest.approx(field["y"] + field["height"], abs=0.5)
    assert not errors


@pytest.mark.parametrize("view", ["session", "new work"])
def test_unsent_parallel_shows_each_task(
    open_page: OpenPage, port: int, tmp_path: pathlib.Path, view: str
) -> None:
    """Both composers describe the draft, or why no launch takes it, before any request."""
    from playwright.sync_api import expect

    config = paths.global_config_dir() / "config.toml"
    config.parent.mkdir(parents=True, exist_ok=True)
    config.write_text('[providers.p]\nbackend = "openai"\nbase_url = "http://127.0.0.1:1/v1"\n')
    session_logs.write_run(tmp_path, "live-AAA111", [], live=True)
    page, errors = open_page(port)
    route, send = COMPOSERS[view]
    sent: list[str] = []
    page.on("request", lambda req: sent.append(req.url) if req.url.endswith(send) else None)
    page.goto(f"http://127.0.0.1:{port}/{route}")
    box = page.locator(".composer textarea")
    box.fill(" /PARALLEL 2 -- fix parser /parallel p/m -- test CLI")
    preview = page.locator(".composer .parallel-preview")
    expect(preview).to_contain_text("3 children for 2 tasks")
    expect(preview).to_contain_text("2 attempts (2): fix parser")
    expect(preview).to_contain_text("1 attempt (p/m): test CLI")
    assert preview.is_visible()
    box.fill("/parallel max:claud/x -- test CLI")
    expect(preview).to_have_text("'claud/x': unknown provider 'claud' (configured providers: p).")
    box.fill("plain instruction")
    expect(preview).to_be_hidden()
    assert not sent and not errors


@pytest.mark.parametrize("view", ["session", "new work"])
def test_the_parallel_preview_keeps_its_place_until_the_next_is_ready(
    open_page: OpenPage, port: int, tmp_path: pathlib.Path, view: str
) -> None:
    """The preview hid on each keystroke and came back once its reply arrived, moving the button."""
    from playwright.sync_api import expect

    session_logs.write_run(tmp_path, "live-AAA111", [], live=True)
    page, errors = open_page(port)
    page.goto(f"http://127.0.0.1:{port}/{COMPOSERS[view][0]}")
    box = page.locator(".composer textarea")
    box.fill("/parallel 2 -- fix parser")
    preview = page.locator(".composer .parallel-preview")
    expect(preview).to_contain_text("2 attempts (2): fix parser")
    held: list[Route] = []
    page.route("**/api/parallel_preview", held.append)
    box.press_sequentially("s")
    for _ in range(100):
        if held:
            break
        page.wait_for_timeout(50)
    assert held, "the composer asked for no new preview"
    expect(preview).to_be_visible()
    expect(preview).to_contain_text("2 attempts (2): fix parser")
    held.pop().continue_()
    expect(preview).to_contain_text("2 attempts (2): fix parsers")
    assert not errors


def test_an_at_reference_completes_from_the_workspace_files(
    open_page: OpenPage, port: int, tmp_path: pathlib.Path
) -> None:
    """Accepting a workspace file replaces the `@fragment` in either composer."""
    from playwright.sync_api import expect

    subprocess.run(["git", "init", "-q", str(tmp_path)], check=True)
    for name in ("notes.md", "src/main.py"):
        (tmp_path / name).parent.mkdir(exist_ok=True)
        (tmp_path / name).write_text("", encoding="utf-8")
    session_logs.write_run(tmp_path, "live-AAA111", [], live=True)
    page, errors = open_page(port)
    page.route("**/api/session/*/steer", lambda route: route.fulfill(json={"message": "sent"}))
    page.goto(f"http://127.0.0.1:{port}/#/session/live-AAA111")
    entry = page.locator(".composer textarea")
    entry.press_sequentially("read @no")
    expect(page.get_by_role("option", name="notes.md", exact=True)).to_be_visible()
    entry.press("Tab")
    expect(entry).to_have_value("read notes.md ")
    expect(page.get_by_role("listbox", name="Workspace files")).to_have_count(0)
    with page.expect_request("**/api/session/live-AAA111/steer") as request:
        entry.press("Enter")
    assert request.value.post_data_json == {"text": "read notes.md"}
    # The new-work composer completes too, and a click accepts as Tab does.
    page.goto(f"http://127.0.0.1:{port}/#/")
    task = page.get_by_label("Task or question")
    task.press_sequentially("see @src/")
    page.get_by_role("option", name="src/main.py", exact=True).click()
    expect(task).to_have_value("see src/main.py ")
    assert not errors


def test_a_picked_and_a_pasted_image_go_with_the_message(
    open_page: OpenPage, port: int, tmp_path: pathlib.Path
) -> None:
    """The composer took text alone: a screenshot could not be sent to the run."""
    from playwright.sync_api import expect

    session_logs.write_run(tmp_path, "live-AAA111", [], live=True)
    picked, pasted = test_operator_images.png(1), test_operator_images.png(2)
    shot = tmp_path / "shot.png"
    shot.write_bytes(picked)
    page, errors = open_page(port)
    page.route("**/api/session/*/steer", lambda route: route.fulfill(json={"message": "sent"}))
    page.goto(f"http://127.0.0.1:{port}/#/session/live-AAA111")
    entry = page.locator(".composer textarea")
    send = page.get_by_role("button", name="Send", exact=True)
    expect(send).to_be_disabled()

    with page.expect_file_chooser() as chooser:
        page.get_by_role("button", name="Image…", exact=True).click()
    chooser.value.set_files(shot)
    expect(page.locator(".composer .attachment")).to_have_count(1)
    expect(send).to_be_enabled()  # an image alone is a message
    entry.evaluate(
        """(field, data) => {
          const bytes = Uint8Array.from(atob(data), c => c.charCodeAt(0));
          const clip = new DataTransfer();
          clip.items.add(new File([bytes], 'pasted.png', {type: 'image/png'}));
          const paste = {clipboardData: clip, bubbles: true, cancelable: true};
          field.dispatchEvent(new ClipboardEvent('paste', paste));
        }""",
        base64.b64encode(pasted).decode("ascii"),
    )
    expect(page.locator(".composer .attachment")).to_have_count(2)
    remove = page.get_by_role("button", name="Remove pasted.png")
    expect(remove).to_be_visible()
    expect(remove.locator('svg[aria-hidden="true"] path')).to_have_count(1)

    entry.fill("what changed between these?")
    with page.expect_request("**/api/session/live-AAA111/steer") as request:
        send.click()
    assert request.value.post_data_json == {
        "text": "what changed between these?",
        "images": [
            {"media_type": "image/png", "data": base64.b64encode(picked).decode("ascii")},
            {"media_type": "image/png", "data": base64.b64encode(pasted).decode("ascii")},
        ],
    }
    expect(page.locator(".composer .attachment")).to_have_count(0)  # sent with the message
    assert not errors


def test_stop_completes_live_ids_and_posts_only_bare_stop_to_the_stop_route(
    open_page: OpenPage, port: int, tmp_path: pathlib.Path
) -> None:
    from playwright.sync_api import expect

    from tests import stop_env

    run = stop_env.family(tmp_path)
    page, errors = open_page(port)
    page.goto(f"http://127.0.0.1:{port}/#/session/{run.name}")
    entry = page.locator(".composer textarea")
    entry.fill("/stop ")
    popup = page.get_by_role("listbox", name="Running ids")
    expect(popup.get_by_role("option")).to_have_text(list(stop_env.IDS))
    entry.press("Tab")
    expect(entry).to_have_value(f"/stop {stop_env.IDS[0]}")
    entry.fill("/stop nonsense")
    with page.expect_request("**/api/session/root/steer"):
        entry.press("Enter")
    expect(page.get_by_text(stop_env.refusal("nonsense"))).to_be_visible()
    expect(entry).to_have_value("/stop nonsense")
    entry.fill("/stop  ")
    done = {"ok": True, "message": "root stopped", "how": "stopped"}
    page.route("**/api/session/root/stop", lambda route: route.fulfill(json=done))
    with page.expect_request("**/api/session/root/stop"):
        entry.press("Enter")
    expect(entry).to_have_value("")
    assert [e for e in errors if "422" not in e] == []  # the mistyped id's refusal


def test_stop_offers_a_command_started_after_the_entry_first_asked(
    open_page: OpenPage, port: int, tmp_path: pathlib.Path
) -> None:
    """The entry kept its first answer: a command started after it was never offered."""
    from playwright.sync_api import expect

    from agent6.sessions import shells
    from tests import stop_env

    run = stop_env.family(tmp_path)
    page, errors = open_page(port)
    page.goto(f"http://127.0.0.1:{port}/#/session/{run.name}")
    entry = page.locator(".composer textarea")
    popup = page.get_by_role("listbox", name="Running ids")
    with page.expect_response("**/api/directive/completion/running?session=root"):
        entry.fill("/stop bg3")
    expect(popup).to_have_count(0)
    record = run / shells.SHELLS_DIR / "bg3"
    record.mkdir()
    (record / shells.META_NAME).write_text(
        json.dumps({"command": "sleep 60", "execution": stop_env.EXECUTION})
    )
    entry.click()
    expect(popup.get_by_role("option")).to_have_text(["bg3"])
    entry.press("Tab")
    expect(entry).to_have_value("/stop bg3")
    assert not errors


def test_an_ended_session_resumes_under_a_picked_preset(
    open_page: OpenPage, port: int, tmp_path: pathlib.Path
) -> None:
    """The picker held no preset: the page asked for `agent6.preset` by its old name, `preset`."""
    from playwright.sync_api import expect

    session_logs.write_run(tmp_path, "ended-AAA111", [STOP])
    page, errors = open_page(port)
    page.route("**/api/session/*/resume", lambda route: route.fulfill(json={}))
    page.goto(f"http://127.0.0.1:{port}/#/session/ended-AAA111")
    preset = page.locator(".composer select").first
    expect(preset.locator("option:not([value=''])")).to_have_text(
        ["deep_review", "no_review", "none", "review"]
    )
    preset.select_option("no_review")
    page.locator(".composer textarea").fill("check the tests")
    with page.expect_request("**/api/session/ended-AAA111/resume") as request:
        page.get_by_role("button", name="Send", exact=True).click()
    sent = {"text": "check the tests", "preset": "no_review", "model": "", "effort": ""}
    assert request.value.post_data_json == sent
    assert not errors


def test_a_sessions_entry_completes_a_role_of_the_preset_its_next_execution_runs_under(
    open_page: OpenPage, port: int, tmp_path: pathlib.Path
) -> None:
    """The entry offered the config's own roles, whatever the resume replays and whatever is picked.

    A live session shows no picker and takes the preset it runs under.
    """
    from playwright.sync_api import expect

    config = paths.global_config_path()
    config.parent.mkdir(parents=True, exist_ok=True)
    config.write_text('[presets.team.models.tester]\neffort="low"\n')
    recorded = {"mode": "run", "harness": {"preset": "team", "preset_source": "flag"}}
    for run in (
        session_logs.write_run(tmp_path, "live-AAA111", [], live=True),
        session_logs.write_run(tmp_path, "ended-AAA111", [STOP]),
    ):
        (run / "manifest.json").write_text(json.dumps(recorded))
    page, errors = open_page(port)
    entry, popup = page.locator(".composer textarea"), page.locator(".ac-pop")
    tester = popup.get_by_role("option", name="tester")
    page.goto(f"http://127.0.0.1:{port}/#/session/live-AAA111")
    entry.fill("/parallel ")
    expect(tester).to_have_count(1)
    page.goto(f"http://127.0.0.1:{port}/#/session/ended-AAA111")
    preset = page.locator(".composer select").first
    expect(preset).to_be_visible()  # the live session's page is gone
    entry.fill("/parallel ")
    expect(tester).to_have_count(1)
    for picked, offered in (("none", 0), ("", 1)):
        preset.focus()
        preset.select_option(picked)
        expect(popup).to_have_count(0)
        entry.click()
        expect(popup.get_by_role("option", name="worker")).to_have_count(1)
        expect(tester).to_have_count(offered)
    assert not errors


def test_targeted_stop_never_resumes_an_ended_run(
    open_page: OpenPage, port: int, tmp_path: pathlib.Path
) -> None:
    """A stop with a target is never a new instruction."""
    from playwright.sync_api import expect

    session_logs.write_run(tmp_path, "ended-AAA111", [STOP])
    page, errors = open_page(port)
    page.route("**/api/session/*/resume", lambda route: route.fulfill(json={}))
    page.goto(f"http://127.0.0.1:{port}/#/session/ended-AAA111")
    entry = page.locator(".composer textarea")
    entry.fill("/stop bg1")
    with page.expect_request(lambda r: r.method == "POST") as request:
        entry.press("Enter")
    assert request.value.url.endswith("/steer")
    expect(page.get_by_text("nothing to stop: the session is not live")).to_be_visible()
    expect(entry).to_have_value("/stop bg1")
    assert [e for e in errors if "422" not in e] == []  # the ended run's refusal

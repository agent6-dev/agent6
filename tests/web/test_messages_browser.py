"""Messages in a browser: toasts, the page under a dialog, errors and stale views."""

from __future__ import annotations

import http.server
import json
import pathlib
import re
import threading
from collections.abc import Callable, Iterator
from typing import TYPE_CHECKING, Any, override

import pytest

from agent6.app.session import setup as session_setup
from agent6.config import model as config_model
from agent6.viewmodel import wire
from tests import browser_env
from tests.unit import test_cli_sessions_list
from tests.web import (
    session_logs,
    signin,
    test_children_browser,
    test_hub_browser,
    test_web_browser,
)

if TYPE_CHECKING:
    from playwright.sync_api import Browser, BrowserContext, Locator, Page, Playwright

pytestmark = pytest.mark.browser
open_page = test_web_browser.open_page
port = test_web_browser.port

FAILURE = "merge refused ({}): the checkout has uncommitted changes in `src/stats.py`"
# Whether the element at a box's centre is in the box: nothing covers it, so a click lands.
PRESSABLE = """e => { const r = e.getBoundingClientRect();
  const hit = document.elementFromPoint(r.x + r.width / 2, r.y + r.height / 2);
  return !!hit && e.contains(hit); }"""


@pytest.fixture(scope="module")
def pw() -> Iterator[Playwright]:
    """One Playwright for the module's two engines."""
    from playwright.sync_api import sync_playwright

    with sync_playwright() as playwright:
        yield playwright


@pytest.fixture(scope="module")
def browser(pw: Playwright) -> Iterator[Browser]:
    """One Chromium for the module."""
    chromium = pw.chromium.launch()
    try:
        yield chromium
    finally:
        chromium.close()


@pytest.fixture(scope="module")
def firefox(pw: Playwright) -> Iterator[Browser]:
    """One Firefox for the module, where the page behind a dialog scrolled."""
    browser_env.require_installed(pw.firefox)
    engine = pw.firefox.launch()
    try:
        yield engine
    finally:
        engine.close()


@pytest.fixture
def open_in(request: pytest.FixtureRequest) -> Iterator[Callable[[str, int], Page]]:
    """Open a signed-in desktop page in the named engine's fixture, on a server's port."""
    contexts: list[BrowserContext] = []

    def _open(engine: str, port: int) -> Page:
        context = request.getfixturevalue(engine).new_context(
            viewport={"width": 1280, "height": 900}
        )
        contexts.append(context)
        context.add_init_script(
            f"localStorage.setItem('a6-token', {json.dumps(signin.token(port))})"
        )
        return context.new_page()

    try:
        yield _open
    finally:
        for context in contexts:
            context.close()


class _NoReasonPhrase(http.server.BaseHTTPRequestHandler):
    """Answer 502 with an HTML page and no reason phrase, as a proxy speaking HTTP/2 does."""

    def do_GET(self) -> None:
        body = b"<html><body>502 Bad Gateway</body></html>"
        self.send_response(502, "")
        self.send_header("Content-Type", "text/html")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_POST(self) -> None:
        self.rfile.read(int(self.headers["Content-Length"]))
        self.do_GET()

    @override
    def log_message(self, format: str, *args: object) -> None:
        del format, args


@pytest.fixture
def no_phrase() -> Iterator[str]:
    """Yield the address of a `_NoReasonPhrase` server on an ephemeral port."""
    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _NoReasonPhrase)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        yield f"http://127.0.0.1:{srv.server_address[1]}/"
    finally:
        srv.shutdown()
        srv.server_close()


def _floor(page: Page) -> float:
    """Return where the dock begins, once its model list and the next paint have landed.

    The messages take the dock's height from a resize observation, which lands before a paint.
    """
    from playwright.sync_api import expect

    expect(page.locator(".dock select:disabled")).to_have_count(0)
    return page.evaluate("""() => new Promise(r => requestAnimationFrame(
      () => requestAnimationFrame(
        () => r(document.querySelector('.composer.dock').getBoundingClientRect().top))))""")


def test_held_messages_stay_between_the_header_and_the_dock(
    open_page: Callable[[int], tuple[Page, list[str]]], port: int
) -> None:
    """Seven held failures on a phone climbed past the screen's top edge and over the header.

    The oldest could be reached only by dismissing the newer ones, and a repeat stacked again.
    """
    from playwright.sync_api import expect

    page, errors = open_page(port)
    page.set_viewport_size({"width": 390, "height": 844})
    page.goto(f"http://127.0.0.1:{port}/#/")
    expect(page.locator(".dock textarea")).to_be_visible()
    for i in [*range(7), 3]:
        page.evaluate("text => toast(text, true)", FAILURE.format(i))
    toasts = page.locator("#toasts .toast")
    expect(toasts).to_have_count(7)
    # The repeat moved to the newest place.
    expect(toasts.first).to_contain_text("merge refused (3)")
    floor = _floor(page)
    top = page.locator("header").bounding_box()
    column = page.locator("#toasts").bounding_box()
    assert top and column
    assert column["y"] >= top["y"] + top["height"] - 1
    assert column["y"] + column["height"] <= floor + 1
    assert toasts.first.get_by_role("button", name="Dismiss").evaluate(PRESSABLE)
    oldest = toasts.last.get_by_role("button", name="Dismiss")
    page.locator("#toasts").evaluate("c => { c.scrollTop = -c.scrollHeight; }")  # the oldest's end
    assert oldest.evaluate(PRESSABLE)
    assert not errors


def test_a_failure_taller_than_the_screen_scrolls_inside_its_message(
    open_page: Callable[[int], tuple[Page, list[str]]], port: int
) -> None:
    """A 61-line merge refusal pushed its first lines and its Dismiss above the screen's top."""
    page, errors = open_page(port)
    page.goto(f"http://127.0.0.1:{port}/#/")
    page.locator(".dock textarea").wait_for()
    lines = "\n".join(f"src/file{i}.py" for i in range(60))
    page.evaluate("text => toast(text, true)", "merge refused: conflicts in\n" + lines)
    message = page.locator("#toasts .toast")
    dismiss = message.get_by_role("button", name="Dismiss")
    floor = _floor(page)
    header = page.locator("header").bounding_box()
    box = message.bounding_box()
    assert header and box
    assert header["y"] + header["height"] - 1 <= box["y"]
    assert box["y"] + box["height"] <= floor + 1
    text = message.locator(":scope > div")
    assert text.evaluate("t => t.scrollHeight > t.clientHeight")
    text.evaluate("t => { t.scrollTop = t.scrollHeight; }")
    assert dismiss.evaluate(PRESSABLE)
    assert not errors


@pytest.mark.parametrize("engine", ["browser", "firefox"])
def test_a_dialog_holds_the_page_behind_it_still(
    engine: str, open_in: Callable[[str, int], Page], port: int
) -> None:
    """In Firefox a wheel over a dialog's backdrop, or End in it, scrolled the page behind it.

    The page stayed at the new place after the dialog closed.
    """
    from playwright.sync_api import expect

    page = open_in(engine, port)
    page.goto(f"http://127.0.0.1:{port}/#/config")
    page.locator(".cfg").first.wait_for()
    page.keyboard.press("?")
    expect(page.get_by_role("dialog", name="Keyboard shortcuts")).to_be_visible()
    page.mouse.move(80, 700)
    page.mouse.wheel(0, 1500)
    page.keyboard.press("PageDown")
    page.keyboard.press("End")
    page.wait_for_timeout(400)
    assert page.evaluate("document.scrollingElement.scrollTop") == 0
    page.keyboard.press("Escape")
    expect(page.get_by_role("dialog")).to_have_count(0)
    assert page.evaluate("document.scrollingElement.scrollTop") == 0


def test_a_dialog_moves_nothing_sideways_where_scrollbars_take_room(
    pw: Playwright, port: int
) -> None:
    """Locking a page under a dialog took its scrollbar away, and everything slid into its room.

    A page with no scrollbar must not take a gutter for one either.
    """
    from playwright.sync_api import expect

    engine = pw.chromium.launch(ignore_default_args=["--hide-scrollbars"])
    try:
        page = engine.new_page(viewport={"width": 1280, "height": 900})
        page.add_init_script(f"localStorage.setItem('a6-token', {json.dumps(signin.token(port))})")
        edges = """() => [innerWidth - document.documentElement.clientWidth,
          document.querySelector('header').getBoundingClientRect().right]"""
        for route, ready, bar in (("#/config", ".cfg", True), ("#/", ".dock textarea", False)):
            page.goto(f"http://127.0.0.1:{port}/{route}")
            page.locator(ready).first.wait_for()
            width, right = page.evaluate(edges)
            assert (width > 0) is bar
            page.keyboard.press("Control+K")
            expect(page.get_by_role("dialog", name="Switch session")).to_be_visible()
            assert page.evaluate(edges)[1] == right, route
            page.keyboard.press("Escape")
            expect(page.get_by_role("dialog")).to_have_count(0)
            assert page.evaluate(edges)[1] == right, route
    finally:
        engine.close()


def test_a_message_raised_under_a_dialog_shows_above_it_and_takes_the_keyboard(
    open_page: Callable[[int], tuple[Page, list[str]]], port: int
) -> None:
    """A failure raised while the switcher was open sat dimmed and inert under its backdrop.

    Tab never reached its Dismiss; a message put in the dialog went with it when it closed.
    """
    from playwright.sync_api import expect

    page, errors = open_page(port)
    page.goto(f"http://127.0.0.1:{port}/#/")
    page.locator(".dock textarea").wait_for()
    page.keyboard.press("Control+K")
    dialog = page.get_by_role("dialog", name="Switch session")
    expect(dialog.get_by_role("combobox")).to_be_focused()
    page.evaluate("text => toast(text, true)", FAILURE.format(1))
    message = page.locator("#toasts .toast")
    assert message.evaluate(PRESSABLE)
    page.keyboard.press("Tab")
    expect(message.get_by_role("button", name="Dismiss")).to_be_focused()
    page.keyboard.press("Enter")
    expect(message).to_have_count(0)
    expect(dialog).to_be_visible()
    page.evaluate("text => toast(text, true)", FAILURE.format(2))
    page.keyboard.press("Escape")
    expect(page.get_by_role("dialog")).to_have_count(0)
    expect(message).to_contain_text("merge refused (2)")
    assert message.evaluate(PRESSABLE)
    assert not errors


def test_a_message_is_back_on_the_page_in_the_task_that_closes_its_dialog(
    open_page: Callable[[int], tuple[Page, list[str]]], port: int
) -> None:
    """A message moved back on the `close` event stayed hidden in the closed dialog until then."""
    from playwright.sync_api import expect

    page, errors = open_page(port)
    page.goto(f"http://127.0.0.1:{port}/#/")
    page.locator(".dock textarea").wait_for()
    page.keyboard.press("Control+K")
    dialog = page.get_by_role("dialog", name="Switch session")
    expect(dialog.get_by_role("combobox")).to_be_focused()
    page.evaluate("text => toast(text, true)", FAILURE.format(1))
    expect(dialog.locator("#toasts .toast")).to_be_visible()
    message = page.locator("#toasts .toast")
    assert message.evaluate(f"e => {{ e.closest('dialog').close(); return ({PRESSABLE})(e); }}")
    assert not errors


def test_a_failed_refresh_keeps_the_rows_and_says_since_when(
    open_page: Callable[[int], tuple[Page, list[str]]], port: int, tmp_path: pathlib.Path
) -> None:
    """With the server gone the Sessions list kept its last rows, read as current, with no mark."""
    from playwright.sync_api import Route, expect

    test_hub_browser._run(tmp_path, "alpha-AAAAAA", "Alpha task")
    page, errors = open_page(port)
    page.goto(f"http://127.0.0.1:{port}/#/")
    row = page.locator(".item").filter(has_text="alpha-AAAAAA")
    expect(row).to_be_visible()
    stale = page.locator("#view > .stale")
    expect(stale).to_have_attribute("role", "status")
    expect(stale).to_have_text("")

    def refuse(route: Route) -> None:
        route.abort("connectionrefused")

    page.route("**/api/hub", refuse)
    page.evaluate("document.dispatchEvent(new Event('visibilitychange'))")
    expect(stale).to_have_text(
        re.compile(
            rf"^no answer from the agent6 web server at 127\.0\.0\.1:{port} \(.+\)"
            r" · not updated since \d\d:\d\d · retrying every 4s$"
        )
    )
    expect(row).to_be_visible()
    page.unroute("**/api/hub", refuse)
    test_hub_browser._refresh(page)
    expect(stale).to_have_text("")
    assert [e for e in errors if not e.startswith("Failed to load resource")] == []


def _open_run_stream(page: Page, port: int) -> Locator:
    """Let the test drop the first event connection without closing the run or its retries."""
    from playwright.sync_api import expect

    page.add_init_script("""{
      const fetch = window.fetch;
      window.fetch = (url, init) => {
        if (!url.endsWith('/events')) return fetch(url, init);
        window.fetch = fetch;
        const drop = new AbortController();
        window.dropStream = () => drop.abort();
        const signal = AbortSignal.any([init.signal, drop.signal]);
        return fetch(url, {...init, signal});
      };
    }""")
    with page.expect_response("**/events") as stream:
        page.goto(f"http://127.0.0.1:{port}/#/session/alpha-AAAAAA")
    assert stream.value.ok
    stale = page.locator("#view > .stale")
    expect(stale).to_have_text("")
    return stale


def test_a_dropped_stream_keeps_the_run_and_says_since_when(
    open_page: Callable[[int], tuple[Page, list[str]]], port: int, tmp_path: pathlib.Path
) -> None:
    """A run page whose stream could not reconnect kept its last paint without a word."""
    from playwright.sync_api import Route, expect

    test_hub_browser._run(tmp_path, "alpha-AAAAAA", "Alpha task")
    page, errors = open_page(port)
    stale = _open_run_stream(page, port)

    def refuse(route: Route) -> None:
        route.abort("connectionrefused")

    page.route("**/events", refuse)
    page.evaluate("dropStream()")
    expect(stale).to_contain_text("· retrying every 1.5s")
    page.unroute("**/events", refuse)
    expect(stale).to_have_text("", timeout=5000)
    assert [e for e in errors if not e.startswith("Failed to load resource")] == []


def test_a_stream_refused_with_no_reason_phrase_names_its_status_code(
    open_page: Callable[[int], tuple[Page, list[str]]],
    port: int,
    tmp_path: pathlib.Path,
    no_phrase: str,
) -> None:
    """A stream refused with no reason phrase, as over HTTP/2, retried without a word."""
    from playwright.sync_api import expect

    test_hub_browser._run(tmp_path, "alpha-AAAAAA", "Alpha task")
    page, errors = open_page(port)
    stale = _open_run_stream(page, port)
    page.route("**/events", lambda route: route.continue_(url=no_phrase))
    page.evaluate("dropStream()")
    expect(stale).to_have_text(
        re.compile(r"^HTTP 502 · not updated since \d\d:\d\d · retrying every 1\.5s$")
    )
    assert [e for e in errors if not e.startswith("Failed to load resource")] == []


def test_a_stream_without_agent6s_git_says_why_and_goes_on_once_it_runs(
    open_page: Callable[[int], tuple[Page, list[str]]],
    port: int,
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The stream answered 200 and then its error, which stopped the page until a reload."""
    from playwright.sync_api import expect

    session = session_logs.write_run(tmp_path, "alpha-AAAAAA", [], live=True)
    test_hub_browser._manifest(tmp_path, "alpha-AAAAAA", run_branch="agent6/alpha-AAAAAA")
    page, errors = open_page(port)
    stale = _open_run_stream(page, port)
    page.evaluate("dropStream()")
    record = test_cli_sessions_list._close_git_jail(tmp_path, tmp_path, monkeypatch)
    expect(stale).to_contain_text("agent6's git cannot run in the jail of ")
    expect(stale).to_contain_text("· retrying every 1.5s")
    expect(page.locator("#toasts .toast")).to_have_count(0)
    record.unlink()
    expect(stale).to_have_text("", timeout=5000)
    test_children_browser.append(session, test_hub_browser.STOP)
    expect(page.locator("#crumb .pill")).to_have_text("passed")
    assert [e for e in errors if not e.startswith("Failed to load resource")] == []


def test_a_stream_that_fails_midway_says_why_and_goes_on(
    open_page: Callable[[int], tuple[Page, list[str]]],
    port: int,
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An error frame stopped a run's page until a reload, under a message that was dismissed."""
    from playwright.sync_api import expect

    read, broken = wire.manifest_header, threading.Event()

    def fail_while_broken(session_dir: pathlib.Path, **known: Any) -> dict[str, Any]:
        if broken.is_set():
            raise RuntimeError("the disk is slow")
        return read(session_dir, **known)

    monkeypatch.setattr(wire, "manifest_header", fail_while_broken)
    session = session_logs.write_run(tmp_path, "alpha-AAAAAA", [], live=True)
    page, errors = open_page(port)
    page.goto(f"http://127.0.0.1:{port}/#/session/alpha-AAAAAA")
    pill = page.locator("#crumb .pill")
    expect(pill).to_have_text("running")
    page.wait_for_timeout(300)
    broken.set()
    stale = page.locator("#view > .stale")
    expect(stale).to_have_text(
        re.compile(r"^the disk is slow · not updated since \d\d:\d\d · retrying every 1\.5s$")
    )
    expect(pill).to_have_text("running")
    broken.clear()
    expect(stale).to_have_text("", timeout=5000)
    test_children_browser.append(session, test_hub_browser.STOP)
    expect(pill).to_have_text("passed")
    expect(page.locator("#toasts .toast")).to_have_count(0)
    assert [e for e in errors if not e.startswith("Failed to load resource")] == []


@pytest.mark.parametrize("where", ["session/alpha-AAAAAA", "config"])
def test_a_page_without_agent6s_git_says_why_and_opens_once_it_runs(
    open_page: Callable[[int], tuple[Page, list[str]]],
    port: int,
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    where: str,
) -> None:
    """The page shows the refusal the command line prints, in place of what it could not load."""
    from playwright.sync_api import expect

    test_hub_browser._run(tmp_path, "alpha-AAAAAA", "Alpha task", test_hub_browser.STOP)
    test_hub_browser._manifest(tmp_path, "alpha-AAAAAA", run_branch="agent6/alpha-AAAAAA")
    record = test_cli_sessions_list._close_git_jail(tmp_path, tmp_path, monkeypatch)
    session_setup.apply_git_ops_policy(config_model.Config())
    page, _errors = open_page(port)
    with page.expect_response(f"**/api/{where}") as refused:
        page.goto(f"http://127.0.0.1:{port}/#/{where}")
    assert refused.value.status == 422
    expect(page.locator(".problem .err")).to_contain_text("agent6's git cannot run in the jail of ")
    record.unlink()
    page.get_by_role("button", name="Try again", exact=True).click()
    expect(page.locator(".problem")).to_have_count(0)
    expect(page.locator(".cfg-bar, .card-conv")).to_be_visible()


@pytest.mark.parametrize("engine", ["browser", "firefox"])
def test_a_request_with_no_answer_names_the_server_in_one_sentence(
    engine: str, open_in: Callable[[str, int], Page], port: int
) -> None:
    """A stopped server read as the browser's own words, which differ between browsers."""
    from playwright.sync_api import Route, expect

    page = open_in(engine, port)

    def refuse(route: Route) -> None:
        route.abort("connectionrefused")

    page.route("**/api/**", refuse)
    page.goto(f"http://127.0.0.1:{port}/#/config")
    expect(page.locator(".problem .err")).to_have_text(
        re.compile(rf"^no answer from the agent6 web server at 127\.0\.0\.1:{port} \(\w.+\)$")
    )


def test_an_answer_with_no_reason_phrase_names_its_status_code(
    open_page: Callable[[int], tuple[Page, list[str]]], port: int, no_phrase: str
) -> None:
    """A page, a refresh or an action refused with an HTML page over HTTP/2 gave no reason."""
    from playwright.sync_api import expect

    page, errors = open_page(port)
    page.route("**/api/config", lambda route: route.continue_(url=no_phrase))
    page.goto(f"http://127.0.0.1:{port}/#/config")
    expect(page.locator(".problem .err")).to_have_text("HTTP 502")
    page.goto(f"http://127.0.0.1:{port}/#/")
    page.route("**/api/sessions/prune", lambda route: route.continue_(url=no_phrase))
    page.get_by_role("button", name="Prune merged sessions…", exact=True).click()
    page.get_by_role("alertdialog").get_by_role("button", name="Prune").click()
    expect(page.locator("#toasts .toast")).to_have_text("HTTP 502")
    page.route("**/api/hub", lambda route: route.continue_(url=no_phrase))
    page.evaluate("document.dispatchEvent(new Event('visibilitychange'))")
    expect(page.locator("#view > .stale")).to_have_text(
        re.compile(r"^HTTP 502 · not updated since \d\d:\d\d · retrying every 4s$")
    )
    assert [e for e in errors if not e.startswith("Failed to load resource")] == []


def test_prunes_undelete_commands_wait_for_dismiss(
    open_page: Callable[[int], tuple[Page, list[str]]], port: int
) -> None:
    """Prune's undelete commands, shown nowhere else on the page, vanished after 4 s."""
    from playwright.sync_api import Route, expect

    page, errors = open_page(port)
    answer = "pruned 1 merged run\nundelete: git branch agent6/run-a 1234567890abcdef"

    def pruned(route: Route) -> None:
        route.fulfill(json={"ok": True, "message": answer})

    page.route("**/api/sessions/prune", pruned)
    page.clock.install()
    page.goto(f"http://127.0.0.1:{port}/#/")
    page.get_by_role("button", name="Prune merged sessions…", exact=True).click()
    page.get_by_role("alertdialog").get_by_role("button", name="Prune").click()
    held = page.locator("#toasts .toast").filter(has_text="undelete: git branch")
    expect(held).to_have_attribute("role", "status")
    page.clock.run_for(10_000)
    held.get_by_role("button", name="Dismiss").click()
    expect(held).to_have_count(0)
    assert not errors


def test_a_timed_message_waits_while_the_pointer_rests_on_it(
    open_page: Callable[[int], tuple[Page, list[str]]], port: int
) -> None:
    """A message went 4 s after it showed, even while the pointer rested on it to read it."""
    from playwright.sync_api import expect

    page, errors = open_page(port)
    page.clock.install()
    page.goto(f"http://127.0.0.1:{port}/#/")
    # The dock settles first: a message the column moves from under the pointer starts to fade.
    expect(page.locator(".dock select:disabled")).to_have_count(0)
    page.wait_for_timeout(300)
    page.evaluate("toast('steer sent')")
    timed = page.locator("#toasts .toast")
    timed.hover()
    page.clock.run_for(10_000)
    expect(timed).to_be_visible()
    page.mouse.move(0, 0)
    # The installed clock also runs in real time between steps: each check keeps a second of slack.
    page.clock.run_for(3_000)
    expect(timed).to_be_visible()
    page.clock.run_for(2_000)
    expect(timed).to_have_count(0)
    assert not errors


def test_a_401_leaves_the_sign_in_form_alone(
    open_page: Callable[[int], tuple[Page, list[str]]], port: int
) -> None:
    """Ctrl+K on the sign-in form toasted 'not signed in: …' over the form that already says so."""
    from playwright.sync_api import expect

    page, errors = open_page(port)
    page.add_init_script("localStorage.setItem('a6-token', 'expired')")
    page.goto(f"http://127.0.0.1:{port}/#/")
    expect(page.get_by_role("button", name="Sign in", exact=True)).to_be_visible()
    with page.expect_response(lambda r: r.url.endswith("/api/hub")):
        page.keyboard.press("Control+K")
    page.wait_for_timeout(300)
    expect(page.locator("#toasts .toast")).to_have_count(0)
    expect(page.locator("#login")).to_be_visible()
    assert [e for e in errors if not e.startswith("Failed to load resource")] == []


def test_the_pickers_note_is_read_out_as_the_typing_narrows(
    open_page: Callable[[int], tuple[Page, list[str]]], port: int
) -> None:
    """'(no match)' and '… N more' changed unannounced: the note was no live region.

    While empty it left the page, and a live region that comes with its text is not read out.
    """
    from playwright.sync_api import expect

    page, errors = open_page(port)
    page.goto(f"http://127.0.0.1:{port}/#/")
    page.locator(".dock textarea").wait_for()
    page.keyboard.press("Control+K")
    expect(
        page.get_by_role("dialog", name="Switch session").get_by_role("combobox")
    ).to_be_focused()
    page.keyboard.type(">session")
    note = page.get_by_role("dialog", name="Commands").locator(".more-note")
    expect(note).to_have_text("")
    expect(note).to_have_attribute("role", "status")
    assert note.evaluate("n => getComputedStyle(n).display") != "none"
    page.keyboard.type("zzzz")
    expect(note).to_have_text("(no match)")
    assert not errors


def test_esc_dismisses_the_newest_held_message_when_nothing_else_takes_it(
    open_page: Callable[[int], tuple[Page, list[str]]], port: int
) -> None:
    """Esc left held failures in place, and their Dismiss buttons were the page's last Tab stops."""
    from playwright.sync_api import expect

    page, errors = open_page(port)
    page.goto(f"http://127.0.0.1:{port}/#/")
    task = page.locator(".dock textarea")
    task.wait_for()
    for i in range(2):
        page.evaluate("text => toast(text, true)", FAILURE.format(i))
    toasts = page.locator("#toasts .toast")
    page.keyboard.press("Escape")
    expect(toasts).to_have_count(1)
    expect(toasts).to_contain_text("merge refused (0)")
    task.press("/")
    expect(page.locator(".ac-pop")).to_be_visible()
    task.press("Escape")  # the popup takes it
    expect(page.locator(".ac-pop")).to_have_count(0)
    page.keyboard.press("Control+K")
    expect(page.get_by_role("dialog")).to_be_visible()
    page.keyboard.press("Escape")  # the dialog takes it
    expect(page.get_by_role("dialog")).to_have_count(0)
    expect(toasts).to_have_count(1)
    task.press("Escape")
    expect(toasts).to_have_count(0)
    assert not errors


def test_esc_in_a_filter_with_text_clears_it_before_reaching_a_message(
    open_page: Callable[[int], tuple[Page, list[str]]], port: int
) -> None:
    """Esc in a filter with text dismissed a held message and kept the text it clears."""
    from playwright.sync_api import expect

    page, errors = open_page(port)
    page.goto(f"http://127.0.0.1:{port}/#/config")
    search = page.get_by_placeholder("filter settings…")
    search.fill("budget")
    page.evaluate("text => toast(text, true)", FAILURE.format(0))
    toasts = page.locator("#toasts .toast")
    search.press("Escape")
    expect(search).to_have_value("")
    expect(toasts).to_have_count(1)
    search.press("Escape")  # the empty filter leaves it to the message
    expect(toasts).to_have_count(0)
    assert not errors

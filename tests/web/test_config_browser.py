"""The Config page in a browser: the settings grid, its bar, its editors and their states."""

from __future__ import annotations

import contextlib
import json
import pathlib
import threading
import tomllib
from collections.abc import Callable, Iterator
from typing import TYPE_CHECKING

import pytest

from agent6 import paths
from agent6.ui.web import server as web_server
from tests.web import signin, test_web_browser

if TYPE_CHECKING:
    from playwright.sync_api import Browser, Page, Route

pytestmark = pytest.mark.browser
browser = test_web_browser.browser
open_page = test_web_browser.open_page
port = test_web_browser.port

READY = '[data-key="agent6.config_version"]'


@pytest.fixture
def flag_port(tmp_path: pathlib.Path) -> Iterator[int]:
    """A server started with `--config FILE`: the leaf that file sets reads `flag (FILE)`."""
    flag = tmp_path / "operator-projects" / "a-monorepo-checkout" / "review-heavy-overrides.toml"
    flag.parent.mkdir(parents=True)
    flag.write_text('[sandbox]\nnetwork = "host"\n', encoding="utf-8")
    srv = web_server.WebServer(("127.0.0.1", 0), tmp_path, "", (flag,), secret=signin.SECRET)
    thread = threading.Thread(target=srv.serve_forever, daemon=True)
    thread.start()
    try:
        yield srv.server_address[1]
    finally:
        srv.shutdown()
        srv.server_close()


def _config(page: Page, port: int, width: int = 1280, height: int = 900) -> None:
    page.set_viewport_size({"width": width, "height": height})
    page.goto(f"http://127.0.0.1:{port}/#/config")
    page.locator(READY).wait_for()


@pytest.fixture
def touch_page(browser: Browser, port: int) -> Iterator[tuple[Page, list[str]]]:
    """Open the Config page signed in on a phone with a touch screen, collecting page errors."""
    context = browser.new_context(
        viewport={"width": 390, "height": 844}, has_touch=True, is_mobile=True
    )
    context.add_init_script(f"localStorage.setItem('a6-token', {json.dumps(signin.token(port))})")
    try:
        page = context.new_page()
        errors: list[str] = []
        page.on("pageerror", lambda exc: errors.append(str(exc)))
        page.goto(f"http://127.0.0.1:{port}/#/config")
        page.locator(READY).wait_for()
        yield page, errors
    finally:
        context.close()


def _global_config(text: str) -> pathlib.Path:
    """Write the global config file the server reads."""
    config = paths.global_config_path()
    config.parent.mkdir(parents=True, exist_ok=True)
    config.write_text(text, encoding="utf-8")
    return config


@pytest.mark.parametrize("width", [1024, 390])
def test_the_config_bar_keeps_every_button_on_the_card(
    open_page: Callable[[int], tuple[Page, list[str]]], port: int, width: int
) -> None:
    """The filter and eight buttons shared one line that never wrapped.

    Below 1440px the last buttons sat past the card's edge, cut off, and the filter shrank to a
    sliver too narrow to show what was typed.
    """
    page, errors = open_page(port)
    _config(page, port, width)
    bar = page.locator(".cfg-bar")
    card = bar.evaluate("e => e.closest('.card').getBoundingClientRect().right")
    rights = bar.locator("button").evaluate_all(
        "buttons => buttons.map(b => b.getBoundingClientRect().right)"
    )
    assert len(rights) == 8
    assert max(rights) <= card
    assert bar.locator("input.filter").evaluate("e => e.offsetWidth") == bar.evaluate(
        "e => e.clientWidth"
    )
    assert not errors


@pytest.mark.parametrize("width", [1440, 390])
def test_the_config_bar_lines_up_with_the_tables(
    open_page: Callable[[int], tuple[Page, list[str]]], port: int, width: int
) -> None:
    """The filter and the bar's buttons started 9px left of the headings and tables under them.

    They took the outdent the Sessions toolbar's borderless buttons need.
    """
    page, errors = open_page(port)
    _config(page, port, width)
    edges = page.evaluate(
        """() => { const box = s => document.querySelector(s).getBoundingClientRect();
        const buttons = [...document.querySelectorAll('.cfg-bar button')]
          .map(b => b.getBoundingClientRect().left);
        return [box('.cfg-bar input.filter').left, Math.min(...buttons), box('table.cfg').left,
                box('.cfg-bar').right, box('table.cfg').right]; }"""
    )
    filter_left, button_left, table_left, bar_right, table_right = edges
    assert filter_left == button_left == table_left
    assert bar_right == table_right
    assert not errors


# Per visible row: where its value starts, where its source ends, and its source's line count.
COLUMNS = """() => [...document.querySelectorAll('.cfg tr[data-key]')].filter(r => r.offsetParent)
  .map(r => { const source = document.createRange(); source.selectNodeContents(r.cells[2]);
    return [Math.round(r.cells[1].getBoundingClientRect().left),
            Math.round(r.cells[2].getBoundingClientRect().right),
            new Set([...source.getClientRects()].map(line => Math.round(line.top))).size]; })"""


@pytest.mark.parametrize("width", [1440, 1024, 390])
def test_every_config_section_lines_its_columns_up(
    open_page: Callable[[int], tuple[Page, list[str]]], flag_port: int, width: int
) -> None:
    """Each section's table sized its columns from its own rows.

    The value and source columns started at a different x in every section and moved again
    when Modified only hid rows; a `--config FILE` source widened its column on a desktop and
    pushed a phone's rows past the card, and wrapped in its column took eleven lines.
    """
    page, errors = open_page(flag_port)
    _config(page, flag_port, width)
    assert page.locator('[data-key="sandbox.network"] .source').inner_text().startswith("flag (")
    rows = page.evaluate(COLUMNS)
    columns = {(value, source) for value, source, _ in rows}
    assert len(columns) == 1
    assert {lines for *_, lines in rows} == {1}
    page.get_by_role("button", name="Modified only").click()
    modified = page.evaluate(COLUMNS)
    assert 0 < len(modified) < len(rows)
    assert {(value, source) for value, source, _ in modified} == columns
    assert page.evaluate("document.scrollingElement.scrollWidth") == width
    assert not errors


def test_a_config_source_naming_a_file_shows_whole_on_hover(
    open_page: Callable[[int], tuple[Page, list[str]]], flag_port: int
) -> None:
    """A `flag (FILE)` source cut short with an ellipsis had no hover text of its own.

    Hovering it showed the setting's description; a one-word source keeps that.
    """
    page, errors = open_page(flag_port)
    _config(page, flag_port)
    flagged = page.locator('[data-key="sandbox.network"] td.source')
    assert flagged.evaluate("e => e.scrollWidth > e.clientWidth")
    assert flagged.get_attribute("title") == flagged.inner_text()
    assert page.locator('[data-key="budget.max_usd"] td.source').get_attribute("title") is None
    assert not errors


# The character before each line break in every visible settings cell.
BREAKS = r"""() => [...document.querySelectorAll('.cfg td')].filter(td => td.offsetParent)
.flatMap(td => {
  const walker = document.createTreeWalker(td, NodeFilter.SHOW_TEXT);
  let text = '', top = null; const before = [];
  for (let node = walker.nextNode(); node; node = walker.nextNode()) {
    for (let i = 0; i < node.length; i++) {
      const range = document.createRange(); range.setStart(node, i); range.setEnd(node, i + 1);
      const box = [...range.getClientRects()].find(rect => rect.width > 0);
      if (box && top !== null && box.top > top + 2) before.push(text.slice(-1));
      if (box) top = box.top;
      text += node.data[i];
    }
  }
  return before;
})"""


def test_a_long_config_key_or_value_wraps_between_its_parts(
    open_page: Callable[[int], tuple[Page, list[str]]], port: int
) -> None:
    """Keys broke anywhere (`providers.company-gateway-eu-west-produ` over `ction.base_url`).

    Chromium also split a URL value inside a word; every break now falls after a dot, a slash,
    a hyphen or a space.
    """
    _global_config(
        "[providers.company-gateway-eu-west-production]\n"
        'backend = "openai"\n'
        'base_url = "https://llm-gateway.internal.example.com/openrouter/api/v1/chat/completions"\n'
    )
    page, errors = open_page(port)
    _config(page, port, 1024)
    before = page.evaluate(BREAKS)
    assert len(before) >= 12
    assert set(before) <= set("./- ")
    assert not errors


def test_a_config_row_lights_under_the_pointer(
    open_page: Callable[[int], tuple[Page, list[str]]], port: int
) -> None:
    """A row opens its editor on a click, yet only the cursor changed under the pointer."""
    page, errors = open_page(port)
    _config(page, port)
    row = page.locator('[data-key="web.port"]')
    rest = row.evaluate("e => getComputedStyle(e).backgroundColor")
    row.hover()
    assert row.evaluate("e => getComputedStyle(e).backgroundColor") != rest
    assert not errors


def test_an_unset_effort_opens_its_editor_on_the_value_its_row_shows(
    open_page: Callable[[int], tuple[Page, list[str]]], port: int
) -> None:
    """An effort no layer sets matched none of its choices, so its editor opened on a blank select.

    The row read the worked-out `low` meanwhile.
    """
    _global_config(
        '[providers.o]\nbackend = "openai"\n\n[models.worker]\nmodel = "o/deepseek/deepseek-r1"\n'
    )
    page, errors = open_page(port)
    _config(page, port)
    row = page.locator('[data-key="models.worker.effort"]')
    assert " ".join(row.locator(".val").inner_text().split()) == '"auto" (low)'
    row.click()
    assert page.get_by_role("dialog").locator(".cfg-meta").inner_text().endswith(" · uses: low")
    assert page.get_by_role("dialog").locator("select.field").input_value() == "auto"
    assert not errors


def test_an_inherited_rows_editor_opens_the_key_that_holds_it(
    open_page: Callable[[int], tuple[Page, list[str]]], port: int
) -> None:
    """An inherited effort's editor offered an Unset that had nothing to remove."""
    _global_config('[models.default]\nmodel = "a/m"\neffort = "high"\n')
    page, errors = open_page(port)
    _config(page, port)
    row = page.locator('[data-key="models.planner.effort"]')
    assert row.locator(".source").inner_text() == "models.default.effort (global)"
    row.click()
    dialog = page.get_by_role("dialog")
    assert dialog.get_by_role("button", name="Unset").count() == 0
    dialog.get_by_role("button", name="Open models.default.effort").click()
    assert page.get_by_role("dialog").get_by_role("heading").inner_text() == (
        "models.default.effort"
    )
    assert page.get_by_role("dialog").get_by_role("button", name="Unset").count() == 1
    assert not errors


def test_an_untouched_choice_editor_has_nothing_to_save(
    open_page: Callable[[int], tuple[Page, list[str]]], port: int
) -> None:
    """An unset choice's editor sent an empty value on Save or Enter, which the server refused.

    Save waits for a choice.
    """
    from playwright.sync_api import expect

    _global_config('[providers.p]\nbackend = "responses"\nbase_url = "https://example.test/v1"\n')
    page, errors = open_page(port)
    posts: list[str] = []

    def record(route: Route) -> None:
        if route.request.method != "POST":
            route.fallback()
            return
        posts.append(route.request.post_data or "")
        route.fulfill(json={"ok": True})

    page.route("**/api/config", record)
    _config(page, port)
    page.locator('[data-key="providers.p.service_tier"]').click()
    dialog = page.get_by_role("dialog")
    save = dialog.get_by_role("button", name="Save")
    expect(save).to_be_disabled()
    dialog.locator("select").press("Enter")
    page.wait_for_timeout(300)
    assert posts == []
    dialog.locator("select").select_option("flex")
    expect(save).to_be_enabled()
    save.click()
    dialog.wait_for(state="detached")
    assert [json.loads(body)["value"] for body in posts] == ["flex"]
    assert not errors


def test_an_add_dialog_shows_each_field_description_whole_under_the_field(
    open_page: Callable[[int], tuple[Page, list[str]]], port: int
) -> None:
    """Add provider and Add MCP server held each field's description in its placeholder.

    The placeholder was cut at the field's edge with its backticks raw, and went once typing
    started.
    """
    page, errors = open_page(port)
    _config(page, port)
    page.get_by_role("button", name="Add provider…").click()
    dialog = page.get_by_role("dialog")
    field = dialog.locator('input[name="base_url"]')
    field.fill("https://llm.example.com/v1")
    assert field.get_attribute("placeholder") is None
    described = dialog.locator(f"#{field.get_attribute('aria-describedby')}")
    assert described.is_visible()
    assert "https://api.anthropic.com/v1" in described.locator("code").all_inner_texts()
    assert "`" not in described.inner_text()
    assert described.evaluate("e => e.scrollWidth <= e.clientWidth")
    assert not errors


@pytest.mark.parametrize("width", [1280, 390])
def test_a_config_dialogs_head_fills_it_from_edge_to_edge(
    open_page: Callable[[int], tuple[Page, list[str]]], port: int, width: int
) -> None:
    """A dialog's sticky head was filled across its content only.

    A focused field scrolled under it showed its ring on both sides of the title.
    """
    page, errors = open_page(port)
    _config(page, port, width)
    page.get_by_role("button", name="Add provider…").click()
    gaps = page.locator("dialog").evaluate(
        """d => { const head = d.querySelector('.dialog-head').getBoundingClientRect();
        const left = d.getBoundingClientRect().left + d.clientLeft;
        return [head.left - left, left + d.clientWidth - head.right]; }"""
    )
    assert gaps == [0, 0]
    assert not errors


def test_a_long_list_value_shows_whole_in_its_editor(
    open_page: Callable[[int], tuple[Page, list[str]]], port: int
) -> None:
    """A list, table or string was edited in a one-line input that showed only a long value's tail.

    Enter still saves; Shift+Enter breaks the line.
    """
    command = (
        '["sh", "-c", "uv run ruff check && uv run ruff format --check && uv run pyrefly check'
        ' && uv run tach check && uv run pytest"]'
    )
    _global_config(f"[harness.verify]\ncommand = {command}\n")
    page, errors = open_page(port)
    _config(page, port)
    page.locator('[data-key="harness.verify.command"]').click()
    dialog = page.get_by_role("dialog")
    field = dialog.locator(".field")
    assert field.input_value() == command
    hidden = "e => [e.scrollWidth - e.clientWidth, e.scrollHeight - e.clientHeight, e.scrollLeft]"
    assert field.evaluate(hidden) == [0, 0, 0]
    field.press("Shift+Enter")
    assert field.input_value() == command + "\n"
    assert dialog.is_visible()
    field.press("Enter")
    dialog.wait_for(state="hidden")
    assert not errors


def test_the_form_sets_a_key_on_a_role_that_has_no_model(
    open_page: Callable[[int], tuple[Page, list[str]]], port: int
) -> None:
    """A role no layer sets showed one row, which opened the model picker and no other key."""
    _global_config('[models.default]\nverify = "turn"\n')
    page, errors = open_page(port)
    _config(page, port)
    row = page.locator('[data-key="models.worker.verify"]')
    assert "models.default.verify (global)" in row.inner_text()
    row.click()
    dialog = page.get_by_role("dialog")
    dialog.locator("select").select_option("finish")
    dialog.get_by_role("button", name="Save").click()
    dialog.wait_for(state="hidden")
    assert tomllib.loads(paths.global_config_path().read_text())["models"] == {
        "default": {"verify": "turn"},
        "worker": {"verify": "finish"},
    }
    assert not errors


def test_the_reviewer_roster_lists_each_reviewer_with_its_remove_at_the_row_end(
    open_page: Callable[[int], tuple[Page, list[str]]], port: int
) -> None:
    """The roster's rows touched, and each Remove followed its label.

    The roster ran into the field under it.
    """
    _global_config('[review]\nreviewers = [{ focus = "security" }, { focus = "correctness" }]\n')
    page, errors = open_page(port)
    _config(page, port)
    page.locator('[data-key="review.reviewers"]').click()
    dialog = page.get_by_role("dialog")
    rows = dialog.get_by_role("button", name="Remove reviewer").evaluate_all(
        """buttons => buttons.map(b => {
          const row = b.parentElement.getBoundingClientRect();
          return [row.top, row.bottom, b.getBoundingClientRect().right];
        })"""
    )
    assert len(rows) == 2
    (first_top, first_bottom, first_right), (second_top, second_bottom, second_right) = rows
    assert second_top - first_bottom >= 4
    assert first_right == second_right
    assert dialog.locator(".field").evaluate("e => e.getBoundingClientRect().top") >= (
        second_bottom + 8
    )
    assert first_top < second_top
    assert not errors


def test_a_save_keeps_the_folded_sections_and_the_edited_row_in_view(
    open_page: Callable[[int], tuple[Page, list[str]]], port: int
) -> None:
    """A save re-rendered the page with every folded section open again.

    The edited row then sat far below the restored scroll position, off the screen.
    """
    page, errors = open_page(port)
    _config(page, port)
    for name in ("git", "harness"):
        page.locator("details.cfg-section > summary").get_by_text(name, exact=True).click()
    row = page.locator('[data-key="web.port"]')
    row.scroll_into_view_if_needed()
    row.click()
    field = page.get_by_role("dialog").locator(".field")
    field.fill("8799")
    field.press("Enter")
    page.wait_for_function(
        """() => document.querySelector('[data-key="web.port"] .val')?.textContent === '8799'"""
    )
    folded = page.locator("details.cfg-section:not([open]) > summary").all_inner_texts()
    assert folded == ["git", "harness"]
    row = page.locator('[data-key="web.port"]')
    assert row.evaluate("e => e.contains(document.activeElement)")
    box = row.bounding_box()
    assert box is not None
    assert box["y"] >= 0
    assert box["y"] + box["height"] <= 900
    assert not errors


def test_a_write_from_the_config_bar_returns_the_focus_to_the_bar(
    open_page: Callable[[int], tuple[Page, list[str]]], port: int
) -> None:
    """After a write started from the bar, the focus fell to the page's body.

    The next Tab started over at the filter. Remove preset, disabled once its preset is gone,
    hands the focus to Preset…; a refused removal gives it back.
    """
    from playwright.sync_api import expect

    _global_config('[agent6]\npreset = "fast"\n\n[presets.fast]\n')
    page, errors = open_page(port)
    page.route("**/api/config/entry", lambda route: route.fulfill(json={"ok": True}))
    _config(page, port)
    stale = page.locator(".cfg-bar[data-stale]")
    page.locator(".cfg-bar").evaluate("e => { e.dataset.stale = 1; }")
    page.get_by_role("button", name="Add MCP server…").press("Enter")
    page.get_by_role("dialog").locator('input[name="name"]').fill("local")
    page.keyboard.press("Enter")
    stale.wait_for(state="detached")  # the page has re-rendered
    expect(page.get_by_role("button", name="Add MCP server…")).to_be_focused()
    page.locator(".cfg-bar").evaluate("e => { e.dataset.stale = 1; }")
    remove = page.get_by_role("button", name="Remove preset")
    refused = "**/api/config/preset/remove"
    page.route(refused, lambda route: route.fulfill(status=400, json={"error": "refused"}))
    remove.press("Enter")
    page.get_by_role("alertdialog").get_by_role("button", name="Remove").click()
    page.locator("#toasts .toast.bad").wait_for()
    expect(remove).to_be_enabled()
    expect(remove).to_be_focused()
    page.unroute(refused)
    remove.press("Enter")
    page.get_by_role("alertdialog").get_by_role("button", name="Remove").click()
    stale.wait_for(state="detached")
    expect(remove).to_be_disabled()
    expect(page.get_by_role("button", name="Preset: none…", exact=True)).to_be_focused()
    assert not [error for error in errors if "400 (Bad Request)" not in error]


def test_a_saved_config_row_scrolls_clear_of_the_save_message(
    open_page: Callable[[int], tuple[Page, list[str]]], port: int
) -> None:
    """The save message covered the row just edited when that row sat at the screen's bottom.

    On a phone the message runs to four lines when the repo config shadows the saved value.
    """
    message = (
        "Set budget.max_usd = 12 in /home/user/.config/agent6/config.toml\n"
        "note: the repo config overrides budget.max_usd; a run here reads its value."
    )
    page, errors = open_page(port)

    def answer(route: Route) -> None:
        if route.request.method != "POST":
            route.fallback()
            return
        route.fulfill(json={"ok": True, "message": message})

    page.route("**/api/config", answer)
    # The message leaves after 4 s, which a loaded host's re-render can outlast: it stays here.
    page.add_init_script(
        """{ const set = setTimeout;
        setTimeout = (f, ms, ...a) => set(f, ms === 4000 ? 1e6 : ms, ...a); }"""
    )
    _config(page, port, 390)
    row = page.locator('[data-key="budget.max_usd"]')
    row.evaluate(
        """r => window.scrollBy(0, r.getBoundingClientRect().bottom
        - (document.querySelector('nav.tabs').getBoundingClientRect().top - 20))"""
    )
    row.locator("td.val").click()
    page.locator(".cfg-bar").evaluate("e => { e.dataset.stale = 1; }")
    page.get_by_role("dialog").get_by_role("button", name="Save").click()
    page.locator(".cfg-bar[data-stale]").wait_for(state="detached")  # the page has re-rendered
    toast_box, row_box = page.locator("#toasts .toast").bounding_box(), row.bounding_box()
    assert toast_box is not None
    assert row_box is not None
    assert toast_box["height"] > 90  # four lines
    assert row_box["y"] + row_box["height"] <= toast_box["y"]
    assert not errors


def test_the_filter_opens_folded_matches_and_says_when_nothing_matches(
    open_page: Callable[[int], tuple[Page, list[str]]], port: int
) -> None:
    """A match inside a folded section stayed hidden, and no match at all left a blank page.

    Clearing the filter brings the folds back.
    """
    page, errors = open_page(port)
    _config(page, port)
    page.locator("details.cfg-section > summary").get_by_text("sandbox", exact=True).click()
    search = page.locator("input.filter")
    search.fill("extra_read")
    assert page.locator('[data-key="sandbox.extra_read_paths"]').is_visible()
    none = page.locator(".cfg-none")
    assert none.inner_text() == ""
    search.fill("zzzz")
    assert none.inner_text() == "no setting matches"
    assert none.get_attribute("role") == "status"
    search.fill("")
    folded = page.locator("details.cfg-section:not([open]) > summary").all_inner_texts()
    assert folded == ["sandbox"]
    assert not errors


def test_the_model_completions_leave_every_button_in_reach(
    open_page: Callable[[int], tuple[Page, list[str]]], port: int
) -> None:
    """The model completions floated over the editor's checkbox, Save and Cancel.

    A press where Save sat picked a model, and Enter in the field only closed the list.
    """
    config = _global_config(
        '[providers.a]\nbackend = "openai"\nbase_url = "http://localhost:1"\n'
        '[models.worker]\nmodel = "a/old"\n'
    )
    page, errors = open_page(port)
    values = [f"a/model-{n}" for n in range(20)]
    page.route("**/api/config/completion/**", lambda route: route.fulfill(json={"values": values}))
    _config(page, port)
    page.locator('[data-key="models.worker.model"]').click()
    dialog = page.get_by_role("dialog")
    field = dialog.get_by_role("combobox")
    field.click()
    field.fill("a/model-1")
    dialog.get_by_role("option").first.wait_for()
    reached = dialog.locator("button, input[type=checkbox]").evaluate_all(
        """controls => controls.map(c => {
          const r = c.getBoundingClientRect();
          return c.contains(document.elementFromPoint(r.x + r.width / 2, r.y + r.height / 2));
        })"""
    )
    assert len(reached) >= 3
    assert all(reached)
    field.fill("a/custom")
    field.press("Enter")
    dialog.wait_for(state="hidden")
    assert 'model = "a/custom"' in config.read_text(encoding="utf-8")
    assert not errors


# Per cell of one row: the bottom of its first character and how many lines the cell takes.
FIRST_LINES = """row => [...row.cells].map(td => {
  const first = document.createTreeWalker(td, NodeFilter.SHOW_TEXT).nextNode();
  const glyph = document.createRange(); glyph.setStart(first, 0); glyph.setEnd(first, 1);
  const whole = document.createRange(); whole.selectNodeContents(td);
  const lines = [...whole.getClientRects()].filter(r => r.width > 0);
  const bottoms = lines.map(r => Math.round(r.bottom));
  return [glyph.getBoundingClientRect().bottom, new Set(bottoms).size];
})"""


def test_a_wrapped_value_keeps_its_key_and_source_on_its_first_line(
    open_page: Callable[[int], tuple[Page, list[str]]], port: int
) -> None:
    """A value that wrapped centred its key and source on its middle line."""
    _global_config(
        '[sandbox]\nextra_read_paths = ["/home/operator/.cache/uv",'
        ' "/home/operator/.local/share/uv/python",'
        ' "/opt/toolchains/rust-1.91.0-x86_64-unknown-linux-gnu"]\n'
    )
    page, errors = open_page(port)
    _config(page, port, 1024)
    (key, _), (value, lines), (source, _) = page.locator(
        '[data-key="sandbox.extra_read_paths"]'
    ).evaluate(FIRST_LINES)
    assert lines >= 3
    assert abs(key - value) <= 2
    assert abs(source - value) <= 2
    assert not errors


def test_the_code_views_rules_never_reach_the_config_source_column(
    open_page: Callable[[int], tuple[Page, list[str]]], port: int
) -> None:
    """The source cell carried the Files code view's `.src` class, and so its type."""
    page, errors = open_page(port)
    _config(page, port)
    page.add_style_tag(content=".src { letter-spacing: 9px; }")
    source = page.locator('[data-key="agent6.preset"] td').last
    assert source.evaluate("e => getComputedStyle(e).letterSpacing") == "normal"
    assert source.evaluate("e => getComputedStyle(e).fontSize") == "12px"
    assert not errors


STYLE = "(e, name) => getComputedStyle(e).getPropertyValue(name)"


def test_the_first_open_config_section_shows_the_column_labels(
    open_page: Callable[[int], tuple[Page, list[str]]], port: int
) -> None:
    """Column labels repeated under every section, and once drew as bold as a section's name."""
    page, errors = open_page(port)
    _config(page, port)
    summary = page.locator("details.cfg-section > summary").first
    row = page.locator('[data-key="agent6.config_version"] td')
    assert summary.evaluate(STYLE, "color") == row.first.evaluate(STYLE, "color")
    assert int(summary.evaluate(STYLE, "font-weight")) >= 600
    assert summary.evaluate(STYLE, "list-style-type") == "none"
    labels = page.locator(".cfg thead")
    drawn = "heads => heads.filter(h => h.offsetHeight > 1).map(h => h.innerText.trim())"
    assert labels.evaluate_all(drawn) == ["Setting\tValue\tSource"]
    label = page.locator(".cfg th").first
    assert label.evaluate(STYLE, "color") == row.last.evaluate(STYLE, "color")
    assert int(label.evaluate(STYLE, "font-weight")) < 600
    summary.click()
    assert labels.evaluate_all(drawn) == ["Setting\tValue\tSource"]
    page.locator(".cfg-bar .filter").fill("sandbox")
    assert labels.evaluate_all(drawn) == ["Setting\tValue\tSource"]
    page.set_viewport_size({"width": 390, "height": 844})
    assert page.locator(".cfg thead").first.evaluate("e => e.offsetHeight") <= 1
    assert not errors


def test_a_config_section_headings_focus_ring_lies_on_the_tables_edges(
    open_page: Callable[[int], tuple[Page, list[str]]], port: int
) -> None:
    """A section heading's focus ring stood 4px past the table on each side, wider than a row's."""
    page, errors = open_page(port)
    _config(page, port)
    page.get_by_role("button", name="Add reviewer…").focus()
    page.keyboard.press("Tab")
    ring = """e => { const s = getComputedStyle(e), r = e.getBoundingClientRect();
      const out = parseFloat(s.outlineOffset) + parseFloat(s.outlineWidth);
      return [e.matches(':focus-visible'), Math.round(r.left - out), Math.round(r.right + out)];
    }"""
    focused, left, right = page.evaluate(f"({ring})(document.activeElement)")
    table = page.locator("table.cfg").first.bounding_box()
    assert table is not None
    assert focused
    assert [left, right] == [round(table["x"]), round(table["x"] + table["width"])]
    assert not errors


def test_a_config_section_headings_ring_is_rounded_clear_of_its_chevron(
    open_page: Callable[[int], tuple[Page, list[str]]], port: int
) -> None:
    """A section heading's square focus ring touched its open chevron.

    The ring is rounded as a fold's, and a gap parts it from the chevron's arm.
    """
    page, errors = open_page(port)
    _config(page, port)
    page.get_by_role("button", name="Add reviewer…").focus()
    page.keyboard.press("Tab")
    # The open chevron is a square turned 45deg: its arm reaches half a diagonal from its centre.
    ring = """e => { const s = getComputedStyle(e), c = getComputedStyle(e, '::before');
      const w = parseFloat(c.width), inset = -parseFloat(s.outlineOffset);
      const arm = parseFloat(s.paddingLeft) + parseFloat(c.marginLeft) + w / 2 - w * Math.SQRT1_2;
      return [e.matches(':focus-visible'), s.borderTopLeftRadius, arm - inset];
    }"""
    focused, radius, gap = page.evaluate(f"({ring})(document.activeElement)")
    assert focused
    assert radius == "6px"
    assert gap >= 2
    assert not errors


def test_the_command_palette_offers_the_config_bar_actions(
    open_page: Callable[[int], tuple[Page, list[str]]], port: int
) -> None:
    """The palette listed none of the config page's actions: they sat outside a toolbar."""
    page, errors = open_page(port)
    _config(page, port)
    page.keyboard.press("Control+k")
    page.get_by_role("dialog").locator("input").fill(">add provider")
    assert page.get_by_role("dialog").locator(".ac-item").all_inner_texts() == [
        "Add provider… · this page"
    ]
    page.keyboard.press("Enter")
    assert page.get_by_role("dialog").locator("h2").inner_text() == "Add provider"
    assert not errors


def test_a_long_preset_name_wraps_in_the_line_under_the_bar(
    open_page: Callable[[int], tuple[Page, list[str]]], port: int
) -> None:
    """On a phone a long preset name ran past the card's edge, cut off."""
    name = "security_correctness_and_documentation_review_panel"
    _global_config(f'[agent6]\npreset = "{name}"\n\n[presets.{name}]\n')
    page, errors = open_page(port)
    _config(page, port, 390)
    note = page.locator(".cfg-bar + .notif-banner")
    assert note.inner_text() == f"preset {name}: saves write [presets.{name}]"
    assert note.evaluate("e => e.scrollWidth <= e.clientWidth")
    assert not errors


def test_a_selected_preset_says_where_saves_go(
    open_page: Callable[[int], tuple[Page, list[str]]], port: int
) -> None:
    """Only the Preset… button's hover text said a selected preset takes every save."""
    _global_config('[agent6]\npreset = "fast"\n\n[presets.fast]\n')
    page, errors = open_page(port)
    _config(page, port)
    note = page.locator(".cfg-bar + .notif-banner")
    assert note.inner_text() == "preset fast: saves write [presets.fast]"
    assert not errors


ERR = """() => {
  const probe = document.body.appendChild(document.createElement('p')); probe.className = 'err';
  const color = getComputedStyle(probe).color; probe.remove(); return color;
}"""


def test_every_config_remove_reads_as_destructive(
    open_page: Callable[[int], tuple[Page, list[str]]], port: int
) -> None:
    """Remove preset, Remove provider and a reviewer's Remove looked like every other button.

    The editor's Remove provider sat between Add provider… and Cancel, and Remove preset in the
    middle of the bar.
    """
    _global_config(
        '[providers.openrouter]\nbackend = "openai"\nbase_url = "https://openrouter.ai/api/v1"\n\n'
        '[review]\nreviewers = [{ focus = "security" }]\n'
    )
    page, errors = open_page(port)
    _config(page, port)
    red = page.evaluate(ERR)
    end = "e => e.parentElement.getBoundingClientRect().right - e.getBoundingClientRect().right"
    remove_preset = page.get_by_role("button", name="Remove preset")
    assert remove_preset.evaluate(STYLE, "color") == red
    assert remove_preset.evaluate(end) == 0
    page.locator('[data-key="providers.openrouter.base_url"]').click()
    row = page.get_by_role("dialog").locator(".form-row")
    remove = row.locator("button").last
    assert remove.inner_text() == "Remove provider…"
    assert remove.evaluate(STYLE, "color") == red
    assert remove.evaluate(end) == 0
    page.keyboard.press("Escape")
    page.locator('[data-key="review.reviewers"]').click()
    reviewer = page.get_by_role("dialog").get_by_role("button", name="Remove reviewer")
    assert reviewer.evaluate(STYLE, "color") == red
    assert not errors


def test_a_config_row_keeps_its_cells_for_a_screen_reader(
    open_page: Callable[[int], tuple[Page, list[str]]], port: int
) -> None:
    """Each row was one button named `edit <key>`: its value and source cells read as nothing."""
    page, errors = open_page(port)
    _config(page, port)
    cdp = page.context.new_cdp_session(page)
    nodes = cdp.send("Accessibility.getFullAXTree")["nodes"]
    named = {(n.get("role", {}).get("value"), n.get("name", {}).get("value")) for n in nodes}
    assert ("button", "edit agent6.preset") in named
    assert ("cell", '"none"') in named
    assert not errors


def test_a_config_rows_edit_button_carries_the_settings_description(
    open_page: Callable[[int], tuple[Page, list[str]]], port: int
) -> None:
    """The row's edit button, which takes the focus, had no description: the row's title had it."""
    page, errors = open_page(port)
    _config(page, port)
    title = page.locator('[data-key="budget.max_usd"]').get_attribute("title")
    assert title
    assert title.startswith("Cap on one execution's metered spend")
    cdp = page.context.new_cdp_session(page)
    nodes = cdp.send("Accessibility.getFullAXTree")["nodes"]
    described = {
        n["name"]["value"]: n.get("description", {}).get("value")
        for n in nodes
        if n.get("role", {}).get("value") == "button" and "name" in n
    }
    assert described["edit budget.max_usd"] == " ".join(title.split())
    assert not errors


def test_a_config_value_reads_whole_to_a_screen_reader(
    open_page: Callable[[int], tuple[Page, list[str]]], port: int
) -> None:
    """Chrome read each <wbr> in a value as a space: `"https:/ / openrouter.ai/ api/ v1"`."""
    _global_config(
        '[providers.openrouter]\nbackend = "openai"\nbase_url = "https://openrouter.ai/api/v1"\n'
    )
    page, errors = open_page(port)
    _config(page, port)
    cdp = page.context.new_cdp_session(page)
    nodes = cdp.send("Accessibility.getFullAXTree")["nodes"]
    cells = {n["name"]["value"] for n in nodes if n.get("role", {}).get("value") == "cell"}
    assert '"https://openrouter.ai/api/v1"' in cells
    assert not errors


def test_each_config_table_is_named_by_its_section(
    open_page: Callable[[int], tuple[Page, list[str]]], port: int
) -> None:
    """A screen reader moving by table met sixteen unnamed tables; each section's name sat apart."""
    page, errors = open_page(port)
    _config(page, port)
    sections = page.locator("details.cfg-section > summary").all_inner_texts()
    cdp = page.context.new_cdp_session(page)
    nodes = cdp.send("Accessibility.getFullAXTree")["nodes"]
    tables = [n.get("name", {}).get("value") for n in nodes if n["role"]["value"] == "table"]
    assert tables == sections
    assert not errors


@pytest.mark.parametrize("width,height", [(1440, 900), (390, 844)])
def test_a_preset_edit_defaults_to_the_defining_file(
    open_page: Callable[[int], tuple[Page, list[str]]],
    port: int,
    tmp_path: pathlib.Path,
    width: int,
    height: int,
) -> None:
    """A repo preset's budget change belongs to the same preset in the same file."""
    config = paths.repo_config_path(tmp_path)
    config.parent.mkdir(parents=True, exist_ok=True)
    config.write_text('[agent6]\npreset = "bounded"\n[presets.bounded.budget]\nmax_usd = 3\n')
    page, errors = open_page(port)
    page.set_viewport_size({"width": width, "height": height})
    page.goto(f"http://127.0.0.1:{port}/#/config")
    row = page.locator('[data-key="budget.max_usd"]')
    assert str(config) in row.inner_text() and "preset bounded" in row.inner_text()
    row.click()
    dialog = page.get_by_role("dialog")
    assert dialog.get_by_role("checkbox").is_checked()
    dialog.locator(".field").fill("4")
    with page.expect_response("**/api/config"):
        dialog.get_by_role("button", name="Save", exact=True).click()
    import tomllib

    saved = tomllib.loads(config.read_text())
    assert saved["presets"]["bounded"]["budget"]["max_usd"] == 4
    assert "budget" not in saved
    assert not errors


def test_a_config_editor_reads_its_key_whole_to_a_screen_reader(
    open_page: Callable[[int], tuple[Page, list[str]]], port: int
) -> None:
    """Chrome read the <wbr> after each dot of the dialog's title as a space: `budget. max_usd`.

    The dialog and its value field, which the title names, both read so.
    """
    page, errors = open_page(port)
    _config(page, port)
    page.locator('[data-key="budget.max_usd"]').click()
    page.get_by_role("dialog").locator(".field").wait_for()
    cdp = page.context.new_cdp_session(page)
    nodes = cdp.send("Accessibility.getFullAXTree")["nodes"]
    named = {(n["role"]["value"], n.get("name", {}).get("value")) for n in nodes}
    assert {("dialog", "budget.max_usd"), ("textbox", "budget.max_usd")} <= named
    assert not errors


def test_a_config_editor_describes_its_value_field(
    open_page: Callable[[int], tuple[Page, list[str]]], port: int
) -> None:
    """An editor's value field had no description, though the editor shows one over the field.

    A choice's field read only the chosen value's meaning; an Add dialog's fields read theirs.
    """
    page, errors = open_page(port)
    _config(page, port)
    cdp = page.context.new_cdp_session(page)
    described: dict[str, str] = {}
    for key in ("budget.max_usd", "sandbox.isolation"):
        page.locator(f'[data-key="{key}"]').click()
        dialog = page.get_by_role("dialog")
        dialog.locator(".field").wait_for()
        nodes = cdp.send("Accessibility.getFullAXTree")["nodes"]
        (field,) = [
            n
            for n in nodes
            if n["role"]["value"] in ("textbox", "combobox")
            and n.get("name", {}).get("value") == key
        ]
        described[key] = field.get("description", {}).get("value", "")
        page.keyboard.press("Escape")
        dialog.wait_for(state="detached")
    assert described["budget.max_usd"].startswith("Cap on one execution's metered spend")
    isolation = described["sandbox.isolation"]
    assert isolation.endswith("Strongest supported isolation, warning below full")
    assert len(isolation) > len("Strongest supported isolation, warning below full") + 20
    assert not errors


def test_a_drag_across_a_config_value_selects_it_without_opening_the_editor(
    open_page: Callable[[int], tuple[Page, list[str]]], port: int
) -> None:
    """A row opened its editor on any click, so a drag never left the value selected to copy.

    A click on the key while the value stays selected, a plain click, and Enter on the row's key
    still open the editor.
    """
    _global_config(
        '[providers.openrouter]\nbackend = "openai"\nbase_url = "https://openrouter.ai/api/v1"\n'
    )
    page, errors = open_page(port)
    _config(page, port)
    row = page.locator('[data-key="providers.openrouter.base_url"]')
    text = row.locator(".val").evaluate(
        """e => { const r = document.createRange(); r.selectNodeContents(e);
        const b = r.getBoundingClientRect(); return [b.left, b.right, b.top + b.height / 2]; }"""
    )
    left, right, middle = text
    page.mouse.move(left + 1, middle)
    page.mouse.down()
    page.mouse.move(right - 1, middle, steps=8)
    page.mouse.up()
    page.wait_for_timeout(300)
    assert page.locator("dialog[open]").count() == 0
    assert "openrouter.ai/api/v1" in page.evaluate("String(getSelection())")
    dialog = page.get_by_role("dialog")
    row.get_by_role("button").click()  # a click on a button keeps the selection
    assert dialog.locator("h2").inner_text() == "providers.openrouter.base_url"
    page.keyboard.press("Escape")
    dialog.wait_for(state="detached")
    row.click()
    assert dialog.locator("h2").inner_text() == "providers.openrouter.base_url"
    page.keyboard.press("Escape")
    dialog.wait_for(state="detached")
    row.get_by_role("button").press("Enter")
    assert dialog.locator("h2").inner_text() == "providers.openrouter.base_url"
    assert not errors


def test_a_double_click_on_a_config_row_leaves_its_editor_open_on_the_field(
    open_page: Callable[[int], tuple[Page, list[str]]], port: int
) -> None:
    """The double-click's second press closed the editor it opened, or selected a word in it.

    Outside the dialog it was a click on the backdrop; inside, it took the focus off the field.
    A later click on the backdrop still closes the editor.
    """
    page, errors = open_page(port)
    _config(page, port)
    state = """() => [document.querySelectorAll('dialog[open]').length, String(getSelection()),
      document.activeElement.matches('dialog .field')]"""
    for cell in ("td.key", "td.val"):  # the second press lands on the backdrop, then on the dialog
        target = page.locator(f'[data-key="budget.max_usd"] {cell}')
        target.evaluate("e => e.scrollIntoView({block: 'center'})")
        box = target.bounding_box()
        assert box is not None
        page.mouse.dblclick(box["x"] + 20, box["y"] + box["height"] / 2)
        page.wait_for_timeout(300)
        assert page.evaluate(state) == [1, "", True], cell
        page.mouse.click(8, 450)
        page.locator("dialog").wait_for(state="detached")
    assert not errors


def test_a_double_click_on_a_config_row_leaves_the_editors_checkbox_under_it_alone(
    open_page: Callable[[int], tuple[Page, list[str]]], port: int
) -> None:
    """A double-click's second press on the editor's layer checkbox, or its label, toggled it.

    Save then wrote the other layer's config.
    """
    page, errors = open_page(port)
    # The row must start below the checkbox so scrolling can align them.
    _config(page, port, height=600)
    row = page.locator('[data-key="budget.max_usd"]')
    dialog = page.get_by_role("dialog")
    checkbox = dialog.get_by_role("checkbox")
    for target in (checkbox, dialog.get_by_text("set for this repo only")):
        row.get_by_role("button").press("Enter")  # opened from the keyboard to see where it sits
        box = target.bounding_box()
        assert box is not None
        x, y = box["x"] + 4, box["y"] + box["height"] / 2
        page.keyboard.press("Escape")
        dialog.wait_for(state="detached")
        row.evaluate(f"r => scrollBy(0, r.getBoundingClientRect().top + r.offsetHeight / 2 - {y})")
        under = page.evaluate(f"document.elementFromPoint({x}, {y}).closest('tr').dataset.key")
        assert under == "budget.max_usd"
        page.mouse.dblclick(x, y)
        page.wait_for_timeout(300)
        assert not checkbox.is_checked()
        assert page.evaluate("document.activeElement.matches('dialog .field')")
        page.keyboard.press("Escape")
        dialog.wait_for(state="detached")
    assert not errors


def test_a_tap_on_a_config_value_just_under_its_key_opens_the_editor(
    touch_page: tuple[Page, list[str]],
) -> None:
    """A tap on a phone's config value, just under its key, opened nothing.

    Touch adjustment moved the click a few pixels onto the key, and the row read that as a drag.
    """
    page, errors = touch_page
    row = page.locator('[data-key="budget.max_usd"]')
    row.evaluate("r => r.scrollIntoView({block: 'center'})")
    key, value = row.get_by_role("button").bounding_box(), row.locator("td.val").bounding_box()
    assert key and value
    page.touchscreen.tap(value["x"] + 30, key["y"] + key["height"] + 4)
    assert page.get_by_role("dialog").locator("h2").inner_text() == "budget.max_usd"
    assert not errors


def test_a_tap_right_after_the_tap_that_opened_a_config_editor_presses_nothing(
    touch_page: tuple[Page, list[str]],
) -> None:
    """A double-tap's second tap on a config editor's Save saved, and on its checkbox toggled it.

    A tap's click count can stay 1, so the double-click guard let that tap through. A tap once
    the editor has been open half a second still acts.
    """
    page, errors = touch_page
    posts: list[str] = []

    def refuse(route: Route) -> None:
        if route.request.method != "POST":
            route.fallback()
            return
        posts.append(route.request.post_data or "")
        route.fulfill(status=400, json={"error": "refused by the test"})

    page.route("**/api/config", refuse)
    row = page.locator('[data-key="budget.max_usd"]')
    row.evaluate("r => r.scrollIntoView({block: 'center'})")
    key = row.get_by_role("button").bounding_box()
    assert key
    dialog = page.get_by_role("dialog")
    checkbox = dialog.get_by_role("checkbox")
    for target in (dialog.get_by_role("button", name="Save"), checkbox):
        row.get_by_role("button").press("Enter")  # opened from the keyboard to see where it sits
        box = target.bounding_box()
        assert box
        page.keyboard.press("Escape")
        dialog.wait_for(state="detached")
        page.touchscreen.tap(key["x"] + 20, key["y"] + key["height"] / 2)
        page.touchscreen.tap(box["x"] + box["width"] / 2, box["y"] + box["height"] / 2)
        page.wait_for_timeout(300)
        assert posts == []
        assert not checkbox.is_checked()
        assert page.evaluate("document.activeElement.matches('dialog .field')")
        page.keyboard.press("Escape")
        dialog.wait_for(state="detached")
    page.touchscreen.tap(key["x"] + 20, key["y"] + key["height"] / 2)
    dialog.wait_for()  # the guard counts its 500 ms from the opening, not from the tap
    page.wait_for_timeout(600)
    box = checkbox.bounding_box()
    assert box
    page.touchscreen.tap(box["x"] + box["width"] / 2, box["y"] + box["height"] / 2)
    assert checkbox.is_checked()
    assert not errors


def test_a_held_enter_on_a_config_row_saves_nothing(
    open_page: Callable[[int], tuple[Page, list[str]]], port: int
) -> None:
    """A held Enter opened a row's editor, then its first repeat pressed Save.

    The unchanged default became an explicit setting in the global config.
    """
    page, errors = open_page(port)
    posts: list[str] = []

    def refuse(route: Route) -> None:
        if route.request.method != "POST":
            route.fallback()
            return
        posts.append(route.request.post_data or "")
        route.fulfill(status=400, json={"error": "refused by the test"})

    page.route("**/api/config**", refuse)
    _config(page, port)
    page.locator('[data-key="web.port"]').get_by_role("button").focus()
    page.keyboard.down("Enter")
    dialog = page.get_by_role("dialog")
    dialog.wait_for()
    page.keyboard.down("Enter")  # the held key's first repeat
    page.wait_for_timeout(300)
    page.keyboard.up("Enter")
    assert posts == []
    page.keyboard.press("Enter")
    dialog.get_by_role("alert").get_by_text("refused").wait_for()
    assert len(posts) == 1
    assert not [error for error in errors if "400 (Bad Request)" not in error]


CHIP = """() => {
  const probe = document.body.appendChild(document.createElement('div')); probe.className = 'toast';
  const color = getComputedStyle(probe.appendChild(document.createElement('code'))).backgroundColor;
  probe.remove(); return color;
}"""


def test_a_refusal_in_a_config_dialog_shows_its_command_as_code(
    open_page: Callable[[int], tuple[Page, list[str]]], port: int
) -> None:
    """A refusal under a dialog's buttons showed a command's backticks raw.

    A message shows the same text with each command in a tinted code chip.
    """
    from playwright.sync_api import expect

    reason = "set exactly one of `command` (spawn) or `url` (connect)"
    page, errors = open_page(port)
    page.route(
        "**/api/config/entry", lambda route: route.fulfill(status=400, json={"error": reason})
    )
    _config(page, port)
    page.get_by_role("button", name="Add MCP server…").click()
    dialog = page.get_by_role("dialog")
    dialog.locator('input[name="name"]').fill("local")
    dialog.get_by_role("button", name="Add", exact=True).click()
    alert = dialog.get_by_role("alert")
    expect(alert).to_have_text("set exactly one of command (spawn) or url (connect)")
    assert alert.locator("code").all_inner_texts() == ["command", "url"]
    chip = alert.locator("code").first.evaluate(STYLE, "background-color")
    assert chip == page.evaluate(CHIP)
    assert not [error for error in errors if "400 (Bad Request)" not in error]


def test_enter_in_any_config_dialog_field_presses_its_add_or_save(
    open_page: Callable[[int], tuple[Page, list[str]]], port: int
) -> None:
    """Enter in Add provider, Add MCP server, Add skill or Add reviewer did nothing.

    Add preset and the editors took it; Enter on a model completion picks it and sends nothing.
    """
    from playwright.sync_api import TimeoutError as Unanswered

    _global_config(
        '[providers.a]\nbackend = "openai"\nbase_url = "http://localhost:1"\n'
        '[models.worker]\nmodel = "a/old"\n'
    )
    page, errors = open_page(port)
    posts: list[str] = []

    def refuse(route: Route) -> None:
        if route.request.method != "POST":
            route.fallback()
            return
        posts.append(route.request.url)
        route.fulfill(status=400, json={"error": "refused by the test"})

    page.route("**/api/config**", refuse)
    page.route("**/api/config/completion/**", lambda route: route.fulfill(json={"values": ["a/m"]}))
    _config(page, port)
    sent = {}
    opens = {name: page.get_by_role("button", name=name) for name in ADD_DIALOGS} | {
        key: page.locator(f'[data-key="{key}"]') for key in EDITORS
    }
    for name, opener in opens.items():
        opener.click()
        dialog = page.get_by_role("dialog")
        field = dialog.locator("input:not([type=checkbox]), select, textarea").first
        if name in ADD_DIALOGS:
            field.fill("x")
        before = len(posts)
        field.press("Enter")
        with contextlib.suppress(Unanswered):
            dialog.get_by_role("alert").get_by_text("refused").wait_for(timeout=3000)
        sent[name] = len(posts) - before
        page.keyboard.press("Escape")
        dialog.wait_for(state="detached")
    assert sent == dict.fromkeys(opens, 1)
    page.locator('[data-key="models.worker.model"]').click()
    model = page.get_by_role("dialog").get_by_role("combobox")
    model.press("ArrowDown")
    model.press("Enter")
    assert model.input_value() == "a/m"
    assert len(posts) == len(opens)
    assert not [error for error in errors if "400 (Bad Request)" not in error]


ADD_DIALOGS = ("Add provider…", "Add MCP server…", "Add skill…", "Add reviewer…", "Add preset…")
EDITORS = ("budget.max_usd", "sandbox.isolation", "harness.verify.command", "models.worker.model")


def test_a_config_editor_names_its_value_field_by_the_key(
    open_page: Callable[[int], tuple[Page, list[str]]], port: int
) -> None:
    """The editor's value field had no name: a screen reader read a bare `10.0`."""
    from playwright.sync_api import expect

    page, errors = open_page(port)
    _config(page, port)
    for key in ("budget.max_usd", "sandbox.isolation", "harness.verify.command"):
        page.locator(f'[data-key="{key}"]').click()
        dialog = page.get_by_role("dialog", name=key)
        field = dialog.locator("input:not([type=checkbox]), select, textarea").first
        expect(field).to_have_accessible_name(key)
        page.keyboard.press("Escape")
        dialog.wait_for(state="detached")
    assert not errors


def test_a_choice_editor_shows_the_chosen_meaning_whole_on_a_phone(
    open_page: Callable[[int], tuple[Page, list[str]]], port: int
) -> None:
    """Each option read `value: meaning`, cut at the select's edge on a phone."""
    page, errors = open_page(port)
    _config(page, port, 390)
    page.locator('[data-key="sandbox.isolation"]').click()
    dialog = page.get_by_role("dialog")
    select = dialog.locator("select")
    assert select.locator("option").all_inner_texts() == [
        "auto",
        "full",
        "partial",
        "none",
        "container",
    ]
    meaning = dialog.locator("#cfg-meaning")
    assert meaning.inner_text() == "Strongest supported isolation, warning below full"
    assert meaning.evaluate("e => e.scrollWidth <= e.clientWidth")
    select.select_option("none")
    assert meaning.inner_text() == "Run commands without confinement"
    assert not errors


FONT = "e => { const s = getComputedStyle(e); return [s.fontFamily, s.fontSize]; }"


def test_a_config_editor_shows_its_value_in_the_tables_type(
    open_page: Callable[[int], tuple[Page, list[str]]], port: int
) -> None:
    """A number, a choice or a model id switched from the table's monospace to the page's sans."""
    _global_config(
        '[providers.a]\nbackend = "openai"\nbase_url = "http://localhost:1"\n'
        '[models.worker]\nmodel = "a/old"\n'
    )
    page, errors = open_page(port)
    _config(page, port)
    table = page.locator('[data-key="budget.max_usd"] .val').evaluate(FONT)
    fonts = {}
    for key in (
        "budget.max_usd",
        "sandbox.isolation",
        "harness.verify.command",
        "models.worker.model",
    ):
        page.locator(f'[data-key="{key}"]').click()
        dialog = page.get_by_role("dialog")
        fonts[key] = dialog.locator("input:not([type=checkbox]), select, textarea").first.evaluate(
            FONT
        )
        page.keyboard.press("Escape")
        dialog.wait_for(state="detached")
    assert fonts == dict.fromkeys(fonts, table)
    assert not errors


def test_the_model_editors_buttons_share_one_line_on_a_phone(
    open_page: Callable[[int], tuple[Page, list[str]]], port: int
) -> None:
    """The model editor's `Unset models.worker.model` pushed Cancel onto a line of its own.

    The key stays in the button's accessible name and hover text.
    """
    _global_config(
        '[providers.a]\nbackend = "openai"\nbase_url = "http://localhost:1"\n'
        '[models.worker]\nmodel = "a/old"\n'
    )
    page, errors = open_page(port)
    page.route("**/api/config/completion/**", lambda route: route.fulfill(json={"values": []}))
    _config(page, port, 390)
    page.locator('[data-key="models.worker.model"]').click()
    dialog = page.get_by_role("dialog")
    unset = dialog.get_by_role("button", name="Unset models.worker.model", exact=True)
    assert unset.inner_text() == "Unset"
    assert "models.worker.model" in (unset.get_attribute("title") or "")
    tops = dialog.locator(".cfg-actions button").evaluate_all(
        "buttons => buttons.map(b => Math.round(b.getBoundingClientRect().top))"
    )
    assert len(tops) == 3
    assert len(set(tops)) == 1
    assert not errors


def test_only_the_arrow_keys_model_completion_reads_as_active(
    open_page: Callable[[int], tuple[Page, list[str]]], port: int
) -> None:
    """The option under the pointer wore the active option's accent, so two read as chosen."""
    _global_config(
        '[providers.a]\nbackend = "openai"\nbase_url = "http://localhost:1"\n'
        '[models.worker]\nmodel = "a/old"\n'
    )
    page, errors = open_page(port)
    values = [f"a/model-{n}" for n in range(6)]
    page.route("**/api/config/completion/**", lambda route: route.fulfill(json={"values": values}))
    _config(page, port)
    page.locator('[data-key="models.worker.model"]').click()
    dialog = page.get_by_role("dialog")
    field = dialog.get_by_role("combobox")
    field.fill("")
    field.press("ArrowDown")
    field.press("ArrowDown")
    options = dialog.get_by_role("option")
    options.nth(4).hover()
    colors = options.evaluate_all("os => os.map(o => getComputedStyle(o).color)")
    accent = options.nth(1).evaluate(STYLE, "color")
    assert [n for n, color in enumerate(colors) if color == accent] == [1]
    lit = options.evaluate_all("os => os.map(o => getComputedStyle(o).backgroundColor)")
    assert lit[4] == lit[1] != lit[0]
    assert not errors


# How many lines an element's text takes.
LINES = """e => {
  const r = document.createRange(); r.selectNodeContents(e); return r.getClientRects().length;
}"""

# How far the layer checkbox's middle sits from the middle of its label's first line.
CHECK_OFFSET = """label => {
  const box = label.querySelector('input').getBoundingClientRect();
  const first = document.createRange(); first.setStart(label.querySelector('span').firstChild, 0);
  first.setEnd(label.querySelector('span').firstChild, 1);
  const line = first.getBoundingClientRect();
  return Math.abs((box.top + box.bottom) / 2 - (line.top + line.bottom) / 2);
}"""


def test_a_config_dialog_checkbox_sits_on_its_labels_first_line(
    open_page: Callable[[int], tuple[Page, list[str]]], port: int
) -> None:
    """On a phone the layer checkbox sat between the two lines its label wrapped to."""
    page, errors = open_page(port)
    _config(page, port, 390)
    page.locator('[data-key="budget.max_usd"]').click()
    label = page.get_by_role("dialog").locator("label.cfg-check")
    assert label.locator("span").evaluate(LINES) >= 2
    assert label.evaluate(CHECK_OFFSET) <= 1.5
    assert not errors


def test_a_config_dialog_checkbox_stands_6px_before_its_label(
    open_page: Callable[[int], tuple[Page, list[str]]], port: int
) -> None:
    """The layer checkbox stood 10px before its label; the page's other checkboxes stand 6px off."""
    page, errors = open_page(port)
    _config(page, port)
    page.locator('[data-key="budget.max_usd"]').click()
    check = page.get_by_role("dialog").locator("label.cfg-check")
    gap = check.evaluate(
        """label => label.querySelector('span').getBoundingClientRect().left
        - label.querySelector('input').getBoundingClientRect().right"""
    )
    assert gap == 6
    assert not errors


def test_an_empty_reviewer_roster_explains_no_remove(
    open_page: Callable[[int], tuple[Page, list[str]]], port: int
) -> None:
    """With no reviewer, the editor still explained a Remove button it did not show."""
    page, errors = open_page(port)
    _config(page, port)
    page.locator('[data-key="review.reviewers"]').click()
    roster = page.get_by_role("dialog").locator(".cfg-roster")
    assert roster.inner_text() == "The reviewer roster is empty."
    assert not errors


def test_add_reviewer_completes_catalog_models(
    open_page: Callable[[int], tuple[Page, list[str]]], port: int
) -> None:
    """Add reviewer's model was a bare text box; it took no role that the operator added."""
    page, errors = open_page(port)
    asked: list[str] = []

    def complete(route: Route) -> None:
        asked.append(route.request.url)
        route.fulfill(json={"values": ["deep", "small", "a/fast", "a/deep", "b/deep"]})

    page.route("**/api/config/completion/**", complete)
    posts: list[str] = []

    def refuse(route: Route) -> None:
        posts.append(route.request.post_data or "")
        route.fulfill(status=400, json={"error": "refused by the test"})

    page.route("**/api/config/reviewer", refuse)
    _config(page, port)
    page.get_by_role("button", name="Add reviewer…").click()
    dialog = page.get_by_role("dialog")
    dialog.get_by_label("focus").fill("security")
    said = (
        "Focus is required. Set model to a role or provider/model, or leave it blank."
        " A blank model is the reviewer role's. A blank effort is that of the role in model,"
        " else the reviewer role's."
    )
    assert said in dialog.inner_text()
    model = dialog.get_by_role("combobox", name="model")
    model.fill("deep")
    completions = dialog.get_by_role("listbox", name="Model completions").get_by_role("option")
    assert completions.all_inner_texts() == ["deep", "a/deep", "b/deep"]
    model.press("ArrowDown")
    model.press("Enter")
    assert model.input_value() == "deep"
    assert posts == []
    model.press("Enter")
    dialog.get_by_role("alert").wait_for()
    assert asked[0].endswith("/api/config/completion/review.reviewers.model")
    assert [json.loads(body)["model"] for body in posts] == ["deep"]
    assert not [error for error in errors if "400 (Bad Request)" not in error]


def test_an_add_dialog_reads_its_values_in_the_tables_type(
    open_page: Callable[[int], tuple[Page, list[str]]], port: int
) -> None:
    """Add dialogs took values in the page's sans, though an editor shows one in the table's type.

    Add reviewer's model field read in sans over its monospace completions. A new entry's name and
    a reviewer's focus stay in sans.
    """
    page, errors = open_page(port)
    page.route("**/api/config/completion/**", lambda route: route.fulfill(json={"values": []}))
    _config(page, port)
    table = page.locator('[data-key="budget.max_usd"] .val').evaluate(FONT)
    typed: dict[str, bool] = {}
    for opener in ("Add provider…", "Add reviewer…"):
        page.get_by_role("button", name=opener).click()
        dialog = page.get_by_role("dialog")
        fields = dialog.locator("input:not([type=checkbox]), select")
        dialog.get_by_role("button", name="Add", exact=True).wait_for()
        if opener == "Add reviewer…":
            assert fields.count() == 3
        for name, font in fields.evaluate_all(f"fs => fs.map(f => [f.name || f.id, ({FONT})(f)])"):
            typed[name] = font == table
        page.keyboard.press("Escape")
        dialog.wait_for(state="detached")
    assert typed.pop("name") is False
    assert typed.pop("reviewer-focus") is False
    assert len(typed) >= 6
    assert all(typed.values()), typed
    assert not errors


def test_the_catalog_failure_line_ends_its_reason_with_one_period(
    open_page: Callable[[int], tuple[Page, list[str]]], port: int
) -> None:
    """A reason that ended in a period read `resource.. You can type a model id.` (Firefox's)."""
    from playwright.sync_api import expect

    reason = "NetworkError when attempting to fetch resource."
    page, errors = open_page(port)
    page.route(
        "**/api/config/completion/**",
        lambda route: route.fulfill(status=500, json={"error": reason}),
    )
    _config(page, port)
    page.get_by_role("button", name="Add reviewer…").click()
    status = page.get_by_role("dialog").locator(".cfg-catalog")
    expect(status).to_have_text(f"Catalog unavailable: {reason} You can type a model id.")
    assert not [error for error in errors if "500 (Internal Server Error)" not in error]


def test_the_model_lists_status_line_stays_outside_the_listbox(
    open_page: Callable[[int], tuple[Page, list[str]]], port: int
) -> None:
    """The model list's `No matches` line sat in its listbox, which may hold only options.

    The line was made anew on each key typed, so a screen reader never heard it change.
    """
    from playwright.sync_api import expect

    page, errors = open_page(port)
    values = ["a/fast", "b/deep"]
    page.route("**/api/config/completion/**", lambda route: route.fulfill(json={"values": values}))
    _config(page, port)
    page.get_by_role("button", name="Add reviewer…").click()
    dialog = page.get_by_role("dialog")
    model = dialog.get_by_role("combobox", name="model")
    listbox = dialog.get_by_role("listbox")
    expect(listbox.get_by_role("option")).to_have_count(2)
    model.fill("zzz")
    status = dialog.locator(".cfg-catalog")
    expect(status).to_have_attribute("role", "status")
    expect(status).to_have_text("No matches. You can save the typed model id.")
    assert listbox.evaluate("e => e.children.length") == 0
    status.evaluate("e => { e.dataset.kept = 1; }")
    model.press("q")
    assert status.evaluate("e => e.dataset.kept") == "1"
    model.fill("")
    expect(listbox.get_by_role("option")).to_have_count(2)
    expect(status).to_have_text("")
    assert not errors

"""The source view the Git and Files pages share, in a browser: its lines and what they carry."""

from __future__ import annotations

import pathlib
from collections.abc import Callable
from typing import TYPE_CHECKING

import pytest

from tests.unit.test_git_history import _git
from tests.web import test_web_browser

if TYPE_CHECKING:
    from playwright.sync_api import Page

pytestmark = pytest.mark.browser
browser = test_web_browser.browser
open_page = test_web_browser.open_page
git_port = test_web_browser.git_port
dirty_git_port = test_web_browser.dirty_git_port
port = test_web_browser.port

# Each line box of a row's code starts at the code column: the leftmost fragment per line box.
_LINE_STARTS = """row => {
  const code = row.querySelector('.source-code'), range = document.createRange();
  range.selectNodeContents(code);
  const starts = {};
  for (const r of range.getClientRects()) {
    const top = Math.round(r.top);
    starts[top] = Math.min(starts[top] ?? Infinity, r.left);
  }
  return {code: code.getBoundingClientRect().left, starts: Object.values(starts),
    gutter: row.querySelector('.g').getBoundingClientRect().right};
}"""


@pytest.fixture
def long_file(git_port: int, tmp_path: pathlib.Path) -> tuple[int, str, str]:
    """`long.txt`: 60 lines, line 2 blank and line 3 long; a second commit changes 3 and 50."""
    lines = [f"value_{i} = {i}" for i in range(1, 61)]
    lines[1] = ""
    lines[2] = "long = '" + "word " * 80 + "'"
    (tmp_path / "long.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    _git(tmp_path, "add", "long.txt")
    _git(tmp_path, "commit", "-m", "long file")
    base = _git(tmp_path, "rev-parse", "HEAD")
    lines[2] = "long = '" + "other " * 80 + "'"
    lines[49] = "value_50 = 'changed'"
    (tmp_path / "long.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    _git(tmp_path, "commit", "-am", "change lines 3 and 50")
    return git_port, base, _git(tmp_path, "rev-parse", "HEAD")


def _starts_in_code_column(page: Page, selector: str) -> None:
    geometry = page.locator(selector).evaluate(_LINE_STARTS)
    assert len(geometry["starts"]) > 1, "the line did not wrap"
    assert all(abs(x - geometry["code"]) < 1 for x in geometry["starts"]), geometry
    assert geometry["code"] > geometry["gutter"], geometry


def _select_lines_1_to_3(page: Page) -> str:
    return page.evaluate("""() => {
      const first = document.querySelector("[data-line='1'] .source-code");
      const third = document.querySelector("[data-line='3'] .source-code").firstChild;
      const range = document.createRange(); range.setStart(first, 0); range.setEnd(third, 4);
      const selection = getSelection(); selection.removeAllRanges(); selection.addRange(range);
      return selection.toString();
    }""")


def test_a_file_line_wraps_in_its_code_column_and_a_copy_keeps_blank_lines(
    open_page: Callable[[int], tuple[Page, list[str]]], long_file: tuple[int, str, str]
) -> None:
    """Wrapped text ran back under the line numbers, and a copy in blame mode lost blank lines."""
    port, _, _ = long_file
    page, errors = open_page(port)
    page.goto(f"http://127.0.0.1:{port}/#/files/HEAD/long.txt")
    page.wait_for_selector("[data-line='60']")
    _starts_in_code_column(page, "[data-line='3']")
    assert _select_lines_1_to_3(page) == "value_1 = 1\n\nlong"
    page.locator(".files-blame").click()
    page.wait_for_selector("[data-line='50'] .blame-commit")
    assert _select_lines_1_to_3(page) == "value_1 = 1\n\nlong"
    assert not errors


def test_blame_leads_each_line_and_the_code_wraps_beside_it(
    open_page: Callable[[int], tuple[Page, list[str]]], long_file: tuple[int, str, str]
) -> None:
    """Blame sat after the longest line, past the right edge of the file pane."""
    port, _, _ = long_file
    page, errors = open_page(port)
    page.goto(f"http://127.0.0.1:{port}/#/files/HEAD/long.txt")
    page.locator(".files-blame").click()
    page.wait_for_selector("[data-line='50'] .blame-commit")
    row = page.locator("[data-line='1']")
    assert row.evaluate("r => r.firstElementChild.classList.contains('blame-cell')")
    assert row.evaluate(
        "r => r.querySelector('.blame-cell').getBoundingClientRect().right"
        " <= r.querySelector('.g').getBoundingClientRect().left"
    )
    assert page.locator(".files-text").evaluate("e => e.scrollWidth <= e.clientWidth + 1")
    _starts_in_code_column(page, "[data-line='3']")
    assert not errors


@pytest.mark.parametrize("mode", ["inline", "split"])
def test_a_diff_line_wraps_in_its_code_column(
    open_page: Callable[[int], tuple[Page, list[str]]],
    long_file: tuple[int, str, str],
    mode: str,
) -> None:
    """Wrapped diff text ran back under the line numbers in every mode."""
    port, base, head = long_file
    page, errors = open_page(port)
    page.add_init_script(f"localStorage.setItem('a6-diff-mode', '{mode}')")
    page.goto(f"http://127.0.0.1:{port}/#/git/compare/{base}..{head}?path=long.txt")
    row = ".dl[data-new='3']" if mode == "inline" else ".ds-row[data-new='3'] > :nth-child(2)"
    page.wait_for_selector(row)
    _starts_in_code_column(page, row)
    assert not errors


def test_the_blame_card_opens_beside_its_line_near_the_bottom_edge(
    open_page: Callable[[int], tuple[Page, list[str]]], long_file: tuple[int, str, str]
) -> None:
    """Near the bottom of the window the card slid up over the line it describes, squeezed."""
    from playwright.sync_api import expect

    port, _, _ = long_file
    page, errors = open_page(port)
    page.set_viewport_size({"width": 1280, "height": 600})
    page.goto(f"http://127.0.0.1:{port}/#/files/HEAD/long.txt")
    page.locator(".files-blame").click()
    link = page.locator("[data-line='50'] .blame-commit")
    link.wait_for()
    link.evaluate("""a => {
      const pane = a.closest('.files-text');
      pane.scrollTop += a.getBoundingClientRect().bottom - (innerHeight - 20);
      a.focus({preventScroll: true});
    }""")
    card = page.locator(".blame-card:visible")
    expect(card.locator(".blame-title")).to_have_text("change lines 3 and 50")
    box = card.bounding_box()
    line = link.bounding_box()
    assert box and line
    assert box["y"] + box["height"] <= line["y"] + 1 or box["y"] >= line["y"] + line["height"] - 1
    assert box["y"] + box["height"] <= 600 and box["x"] + box["width"] <= 1280
    assert card.locator(".mono").evaluate("e => e.getClientRects().length") == 1
    assert not errors


def test_a_blame_label_sits_on_its_codes_baseline(
    open_page: Callable[[int], tuple[Page, list[str]]], long_file: tuple[int, str, str]
) -> None:
    """Blame labels sat 1 to 2px above the code's baseline beside them."""
    port, _, _ = long_file
    page, errors = open_page(port)
    page.goto(f"http://127.0.0.1:{port}/#/files/HEAD/long.txt")
    line = page.locator("[data-line='1']")
    line.wait_for()
    height = "e => e.getBoundingClientRect().height"
    unblamed = line.evaluate(height)
    page.locator(".files-blame").click()
    page.wait_for_selector("[data-line='1'] .blame-commit")
    gap = line.evaluate("""row => {
      const baseline = e => { const probe = document.createElement('span');
        probe.style.cssText = 'display: inline-block; width: 0; height: 0'; e.prepend(probe);
        const y = probe.getBoundingClientRect().bottom; probe.remove(); return y; };
      const label = row.querySelector('.blame-commit'), code = row.querySelector('.source-code');
      return baseline(label) - baseline(code);
    }""")
    assert gap == pytest.approx(0, abs=0.25), gap
    assert line.evaluate(height) == unblamed
    assert not errors


def test_the_narrow_blame_column_marks_an_uncommitted_group_with_a_dash(
    open_page: Callable[[int], tuple[Page, list[str]]], dirty_git_port: int
) -> None:
    """The narrow blame column cut 'not committed' to 'not c…'."""
    page, errors = open_page(dirty_git_port)
    page.set_viewport_size({"width": 390, "height": 844})
    page.goto(f"http://127.0.0.1:{dirty_git_port}/#/files/WORKTREE/b.txt")
    page.locator(".files-blame").click()
    cell = page.locator(".sl[data-line='4'] .blame-cell")
    cell.wait_for()
    dash = "c => getComputedStyle(c.querySelector('.blame-none'), '::before').content"
    assert cell.evaluate(dash).startswith('"\u2013"')
    assert cell.inner_text() == ""  # the words are not drawn
    assert "not committed" in cell.aria_snapshot()
    assert cell.locator(".blame-none").get_attribute("title") == "not committed"
    assert cell.evaluate("c => c.scrollWidth <= c.clientWidth")
    assert not errors


def test_blame_loads_on_its_button_and_the_code_holds_still(
    open_page: Callable[[int], tuple[Page, list[str]]], long_file: tuple[int, str, str]
) -> None:
    """While blame loaded, a line above the code pushed it down, then let it snap back."""
    from playwright.sync_api import Route, expect

    port, _, _ = long_file
    page, errors = open_page(port)
    held: list[Route] = []

    def hold(route: Route) -> None:
        held.append(route)

    page.route("**/api/git/blame*", hold)
    page.goto(f"http://127.0.0.1:{port}/#/files/HEAD/long.txt")
    line = page.locator("[data-line='1']")
    line.wait_for()
    top = "e => e.getBoundingClientRect().top"
    still = line.evaluate(top)
    blame = page.locator(".files-blame")
    blame.click()
    expect(blame).to_have_attribute("aria-busy", "true")
    while not held:
        page.wait_for_timeout(50)
    assert line.evaluate(top) == still
    held.pop().continue_()
    page.wait_for_selector("[data-line='1'] .blame-cell")
    expect(blame).to_have_attribute("aria-busy", "false")
    assert line.evaluate(top) == still
    blame.click()
    page.unroute("**/api/git/blame*", hold)
    page.route("**/api/git/blame*", lambda route: route.fulfill(status=500, json={"error": "nope"}))
    blame.click()
    expect(page.locator(".files-text .gf-note.err")).to_have_text("nope")
    expect(blame).to_have_attribute("aria-busy", "false")
    assert [e for e in errors if "500" not in e] == []  # the failed blame's response


def test_escape_closes_the_blame_card_until_the_pointer_or_the_focus_moves(
    open_page: Callable[[int], tuple[Page, list[str]]], long_file: tuple[int, str, str]
) -> None:
    """Escape left the blame card open over the code, opened by the pointer or by the focus."""
    from playwright.sync_api import expect

    port, _, _ = long_file
    page, errors = open_page(port)
    page.goto(f"http://127.0.0.1:{port}/#/files/HEAD/long.txt")
    page.locator(".files-blame").click()
    link = page.locator("[data-line='50'] .blame-commit")
    link.wait_for()
    open_cards = page.locator(".blame-card:visible")
    for opener, mover in ((link.hover, lambda: page.mouse.move(5, 5)), (link.focus, link.blur)):
        opener()
        expect(open_cards).to_have_count(1)
        page.keyboard.press("Escape")
        expect(open_cards).to_have_count(0)
        page.wait_for_timeout(300)  # past the hide's grace: the card stays closed
        expect(open_cards).to_have_count(0)
        mover()
        opener()
        expect(open_cards).to_have_count(1)
        mover()
        expect(open_cards).to_have_count(0)
    assert not errors


def test_the_blame_card_keeps_the_page_gutter_on_a_phone(
    open_page: Callable[[int], tuple[Page, list[str]]], git_port: int, tmp_path: pathlib.Path
) -> None:
    """On a phone a wide blame card ran to the screen's right edge, with no gutter."""
    from playwright.sync_api import expect

    subject = "a subject long enough to fill the whole card on a phone " * 2
    (tmp_path / "note.txt").write_text("one line\n", encoding="utf-8")
    _git(tmp_path, "add", "note.txt")
    _git(tmp_path, "commit", "-m", subject.strip())
    page, errors = open_page(git_port)
    page.set_viewport_size({"width": 390, "height": 844})
    page.goto(f"http://127.0.0.1:{git_port}/#/files/HEAD/note.txt")
    page.locator(".files-blame").click()
    page.locator("[data-line='1'] .blame-commit").focus()
    card = page.locator(".blame-card:visible")
    expect(card.locator(".blame-title")).to_have_text(subject.strip())
    box = card.bounding_box()
    assert box
    pane = page.locator(".files-text")
    gutter = pane.evaluate("e => parseFloat(getComputedStyle(e).paddingLeft)")
    assert box["x"] >= gutter - 0.5 and 390 - (box["x"] + box["width"]) >= gutter - 0.5, box
    assert not errors


def test_the_blame_card_dates_its_commit_as_the_commit_panel_does(
    open_page: Callable[[int], tuple[Page, list[str]]], git_port: int, tmp_path: pathlib.Path
) -> None:
    """The card printed the raw ISO date in UTC: a day after the date the commit panel shows."""
    from playwright.sync_api import expect

    (tmp_path / "late.txt").write_text("late\n", encoding="utf-8")
    _git(tmp_path, "add", "late.txt")
    _git(tmp_path, "commit", "-q", "-m", "late", "--date", "2026-09-05T21:52:37-04:00")
    page, errors = open_page(git_port)
    page.goto(f"http://127.0.0.1:{git_port}/#/files/HEAD/late.txt")
    page.locator(".files-blame").click()
    expect(page.locator("[data-line='1'] .blame-date")).to_have_text("2026-09-05")
    page.locator("[data-line='1'] .blame-commit").focus()
    expect(page.locator(".blame-card:visible")).to_contain_text("2026-09-05 21:52:37 -04:00")
    assert not errors


def test_a_blame_card_whose_commit_fails_says_so_without_a_link(
    open_page: Callable[[int], tuple[Page, list[str]]], long_file: tuple[int, str, str]
) -> None:
    """A failed commit read showed its reason as the card's accent link to that commit."""
    from playwright.sync_api import expect

    port, _, _ = long_file
    page, errors = open_page(port)
    page.route(
        "**/api/git/commit/*", lambda route: route.fulfill(status=500, json={"error": "nope"})
    )
    page.goto(f"http://127.0.0.1:{port}/#/files/HEAD/long.txt")
    page.locator(".files-blame").click()
    page.locator("[data-line='50'] .blame-commit").focus()
    card = page.locator(".blame-card:visible")
    expect(card.locator(".err")).to_have_text("Commit unavailable: nope")
    expect(card.locator("a")).to_have_count(0)
    assert [e for e in errors if "500" not in e] == []  # the failed commit's response


def test_the_blame_card_text_can_be_selected(
    open_page: Callable[[int], tuple[Page, list[str]]], long_file: tuple[int, str, str]
) -> None:
    """The card took its cell's no-select, and closed 150 ms after a click on its text."""
    from playwright.sync_api import expect

    port, _, head = long_file
    page, errors = open_page(port)
    page.clock.install()
    page.goto(f"http://127.0.0.1:{port}/#/files/HEAD/long.txt")
    page.locator(".files-blame").click()
    link = page.locator("[data-line='50'] .blame-commit")
    link.wait_for()
    link.focus()
    sha = page.locator(".blame-card:visible .mono")
    expect(sha).to_have_text(head)
    sha.dblclick()
    page.clock.run_for(1000)  # past the hide's grace
    assert page.evaluate("getSelection().toString()") == head
    assert not errors


def test_a_drag_in_the_split_view_selects_one_side(
    open_page: Callable[[int], tuple[Page, list[str]]], long_file: tuple[int, str, str]
) -> None:
    """A drag down the new column selected the old column too, so a copy interleaved them."""
    port, base, head = long_file
    page, errors = open_page(port)
    page.add_init_script("localStorage.setItem('a6-diff-mode', 'split')")
    page.goto(f"http://127.0.0.1:{port}/#/git/compare/{base}..{head}?path=long.txt")
    start = page.locator(".ds-row[data-new='48'] > :nth-child(2) .source-code").bounding_box()
    end = page.locator(".ds-row[data-new='52'] > :nth-child(2) .source-code").bounding_box()
    assert start and end
    page.mouse.move(start["x"] + 2, start["y"] + start["height"] / 2)
    page.mouse.down()
    page.mouse.move(end["x"] + 60, end["y"] + end["height"] / 2, steps=8)
    page.mouse.up()
    copied = page.evaluate("getSelection().toString()")
    assert "value_50 = 'changed'" in copied
    assert "value_50 = 50" not in copied, copied
    assert not errors


def test_line_numbers_quote_from_the_keyboard(
    open_page: Callable[[int], tuple[Page, list[str]]], long_file: tuple[int, str, str]
) -> None:
    """A click on a line number quoted its line, but no key reached the numbers."""
    from playwright.sync_api import expect

    port, base, head = long_file
    page, errors = open_page(port)
    page.add_init_script("localStorage.setItem('a6-diff-mode', 'inline')")
    page.goto(f"http://127.0.0.1:{port}/#/git/compare/{base}..{head}?path=long.txt")
    page.wait_for_selector(".dl[data-new='50']")
    page.locator(".diff-open-file").focus()  # the diff head's last control
    page.keyboard.press("Tab")
    focused = page.locator(":focus")
    expect(focused).to_have_attribute("role", "button")
    expect(focused).to_have_attribute("aria-label", "Quote line 1, base side")
    page.keyboard.press("ArrowDown")
    expect(focused).to_have_attribute("aria-label", "Quote line 1, head side")
    page.keyboard.press("Enter")
    task = page.evaluate("window.pendingNewWork.task")
    assert task.startswith("long.txt:1 (head side, commit ") and "> value_1 = 1\n" in task
    assert page.locator(".git-diff .g[tabindex='0']").count() == 1
    assert not errors


def test_old_and_new_modes_tint_changed_lines_by_side(
    open_page: Callable[[int], tuple[Page, list[str]]], long_file: tuple[int, str, str]
) -> None:
    """Old and new marked their lines khaki while inline and split used red and green."""
    port, base, head = long_file
    page, errors = open_page(port)
    page.goto(f"http://127.0.0.1:{port}/#/git/compare/{base}..{head}?path=long.txt")
    background = "e => getComputedStyle(e).backgroundColor"
    tints: dict[str, str] = {}
    for mode, selector in (
        ("inline", ".dl.del"),
        ("inline", ".dl.add"),
        ("old", ".sl.changed"),
        ("new", ".sl.changed"),
    ):
        page.evaluate(f"localStorage.setItem('a6-diff-mode', '{mode}')")
        page.reload()
        page.wait_for_selector(selector)
        tints[mode + selector] = page.locator(selector).first.evaluate(background)
    assert tints["old.sl.changed"] == tints["inline.dl.del"], tints
    assert tints["new.sl.changed"] == tints["inline.dl.add"], tints
    assert not errors


def test_a_tinted_diff_line_keeps_its_code_in_the_text_colour(
    open_page: Callable[[int], tuple[Page, list[str]]], long_file: tuple[int, str, str]
) -> None:
    """Inline coloured a changed line's code green or red on its tint, where split did not."""
    port, base, head = long_file
    page, errors = open_page(port)
    page.add_init_script("localStorage.setItem('a6-diff-mode', 'inline')")
    page.goto(f"http://127.0.0.1:{port}/#/git/compare/{base}..{head}?path=long.txt")
    page.wait_for_selector(".dl.add")
    colours = page.evaluate("""() => {
      const of = s => getComputedStyle(document.querySelector(s)).color;
      const probe = document.createElement('span'); document.body.appendChild(probe);
      const token = v => { probe.style.color = v; return getComputedStyle(probe).color; };
      return {code: of('.dl.add .source-code'), marker: of('.dl.add .diff-marker'),
        deleted: of('.dl.del .diff-marker'), text: token('var(--text)'), ok: token('var(--ok)'),
        err: token('var(--err)')};
    }""")
    assert colours["code"] == colours["text"], colours
    assert colours["marker"] == colours["ok"] and colours["deleted"] == colours["err"], colours
    assert not errors


# Per mode: each changed line's kind and selector, and the unchanged line above it in its column.
_OLD, _NEW = ".ds-row[data-old='{}'] > :nth-child(1)", ".ds-row[data-new='{}'] > :nth-child(2)"
_CHANGED = {
    "split": [
        ["removed", _OLD.format(50), _OLD.format(49)],
        ["added", _NEW.format(50), _NEW.format(49)],
    ],
    "old": [["removed", ".sl[data-line='50']", ".sl[data-line='49']"]],
    "new": [["added", ".sl[data-line='50']", ".sl[data-line='49']"]],
}


@pytest.mark.parametrize("mode", ["split", "old", "new"])
def test_split_old_and_new_mark_a_changed_line_beside_its_number(
    open_page: Callable[[int], tuple[Page, list[str]]],
    long_file: tuple[int, str, str],
    mode: str,
) -> None:
    """Split, old and new told a changed line only by its tint, where inline marks it + or -.

    The marker is generated text, so a copied selection holds none.
    """
    port, base, head = long_file
    page, errors = open_page(port)
    page.context.grant_permissions(["clipboard-read", "clipboard-write"])
    page.add_init_script(f"localStorage.setItem('a6-diff-mode', '{mode}')")
    page.goto(f"http://127.0.0.1:{port}/#/git/compare/{base}..{head}?path=long.txt")
    page.wait_for_selector(_CHANGED[mode][0][1])
    marks = page.evaluate(
        """lines => {
      const probe = document.createElement('span'); document.body.appendChild(probe);
      const token = v => { probe.style.color = v; return getComputedStyle(probe).color; };
      const mark = s => { const code = document.querySelector(s + ' > .source-code');
        const before = getComputedStyle(code, '::before');
        const left = code.getBoundingClientRect().left;
        return {content: before.content, color: before.color, code: left,
          marker: left + parseFloat(before.left),
          number: document.querySelector(s + ' > .g').getBoundingClientRect().right}; };
      return lines.map(([kind, line, same]) => ({kind, line: mark(line), same: mark(same),
        colour: token(kind === 'added' ? 'var(--ok)' : 'var(--err)')}));
    }""",
        _CHANGED[mode],
    )
    words = {"added": '"+" / "added"', "removed": '"-" / "removed"'}
    for mark in marks:
        assert mark["line"]["content"] == words[mark["kind"]], marks
        assert mark["line"]["color"] == mark["colour"], marks
        assert mark["line"]["marker"] >= mark["line"]["number"], marks  # clear of its number
        assert mark["same"]["content"] == "none", marks
        assert mark["same"]["code"] == mark["line"]["code"], marks  # every line keeps the slot
    row = _NEW if mode == "split" else ".sl[data-line='{}']"
    start = page.locator(row.format(49) + " > .source-code").bounding_box()
    end = page.locator(row.format(51) + " > .source-code").bounding_box()
    assert start and end
    page.mouse.move(start["x"] + 1, start["y"] + start["height"] / 2)
    page.mouse.down()
    page.mouse.move(end["x"] + end["width"] - 2, end["y"] + end["height"] / 2, steps=8)
    page.mouse.up()
    page.keyboard.press("Control+C")
    fifty = "value_50 = 50" if mode == "old" else "value_50 = 'changed'"
    copied = page.evaluate("navigator.clipboard.readText()")
    assert copied.splitlines() == ["value_49 = 49", fifty, "value_51 = 51"], copied
    assert not errors


def test_the_source_container_leaves_the_config_source_column_alone(
    open_page: Callable[[int], tuple[Page, list[str]]], port: int
) -> None:
    """The source views' size container matched the Config page's source cells and cut them."""
    page, errors = open_page(port)
    page.set_viewport_size({"width": 390, "height": 844})
    page.goto(f"http://127.0.0.1:{port}/#/config")
    cells = page.locator(".cfg td.source")
    cells.first.wait_for()
    cut = cells.evaluate_all("""cells => cells.filter(c => {
      const text = document.createRange(); text.selectNodeContents(c);
      return text.getBoundingClientRect().right > c.getBoundingClientRect().right + 1;
    }).length""")
    assert cut == 0
    assert not errors


def test_the_git_tree_keeps_its_names_whole_and_titles_every_row(
    open_page: Callable[[int], tuple[Page, list[str]]], git_port: int, tmp_path: pathlib.Path
) -> None:
    """The shared tree cut the Git tab's names at a tablet's width, and no title held them."""
    folder = tmp_path / "alpha-folder-name" / "beta-folder-name"
    folder.mkdir(parents=True)
    (folder / "a-long-file-name-for-a-narrow-tree.txt").write_text("leaf\n", encoding="utf-8")
    _git(tmp_path, "add", "-A")
    _git(tmp_path, "commit", "-m", "a deep file")
    sha = _git(tmp_path, "rev-parse", "HEAD")
    page, errors = open_page(git_port)
    page.set_viewport_size({"width": 820, "height": 1000})
    page.add_init_script("localStorage.setItem('a6-files-view', 'tree')")
    page.goto(f"http://127.0.0.1:{git_port}/#/git/commit/{sha}")
    page.wait_for_selector(".gfiles .gtree .gf")
    rows = page.locator(".gfiles .gtree [role=treeitem]").evaluate_all("""rows => rows.map(r => {
      const name = r.querySelector('.gtree-name, .gf-path');
      return {path: r.dataset.path, title: r.title, cut: name.scrollWidth > name.clientWidth + 1};
    })""")
    assert len(rows) == 3, rows
    assert all(r["title"] == r["path"] and not r["cut"] for r in rows), rows
    assert not errors


def test_a_size_container_wraps_the_lines_only_while_blame_is_on(
    open_page: Callable[[int], tuple[Page, list[str]]], long_file: tuple[int, str, str]
) -> None:
    """Size containers wrapped every line of a file, so Firefox restyled them all on a resize."""
    port, base, head = long_file
    containers = """line => {
      const out = [];
      for (let n = line.parentElement; n; n = n.parentElement)
        if (getComputedStyle(n).containerType !== 'normal') out.push(n.tagName);
      return out;
    }"""
    page, errors = open_page(port)
    page.goto(f"http://127.0.0.1:{port}/#/files/HEAD/long.txt")
    line = page.locator("[data-line='1']")
    line.wait_for()
    assert line.evaluate(containers) == []
    page.locator(".files-blame").click()
    page.wait_for_selector("[data-line='50'] .blame-commit")
    assert line.evaluate(containers) == ["PRE"]
    page.add_init_script("localStorage.setItem('a6-diff-mode', 'inline')")
    page.goto(f"http://127.0.0.1:{port}/#/git/compare/{base}..{head}?path=long.txt")
    page.reload()
    diff_line = page.locator(".dl[data-new='3']")
    diff_line.wait_for()
    assert diff_line.evaluate(containers) == []
    assert not errors

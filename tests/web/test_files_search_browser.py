"""The Files page's two searches: file contents, and the commits to pick a revision from."""

from __future__ import annotations

import dataclasses
import pathlib
import re
from collections.abc import Callable
from typing import TYPE_CHECKING

import pytest

from agent6.ui.web import git_model
from tests.unit import test_git_history
from tests.web import test_files_edit, test_files_preview_browser, test_web_browser

if TYPE_CHECKING:
    from playwright.sync_api import Locator, Page, Route

pytestmark = pytest.mark.browser
browser = test_files_preview_browser.browser
open_page = test_web_browser.open_page
served = test_files_edit.served


@pytest.mark.parametrize("revision", ["HEAD", "WORKTREE"])
def test_search_opens_the_matching_source_line(
    served: tuple[pathlib.Path, int],
    open_page: Callable[[int], tuple[Page, list[str]]],
    revision: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A hit beyond the default preview opens at its source line, even in Markdown."""
    from playwright import sync_api

    repo, port = served
    monkeypatch.setattr(git_model, "TEXT_MAX_BYTES", 512)
    path = repo / "guide #1.md"
    text = "# Guide\n" + "some text\n" * 150
    path.write_text(text + "committed -[x]\n")
    test_git_history._git(repo, "add", path.name)
    test_git_history._git(repo, "commit", "-qm", "guide")
    sha = test_git_history._git(repo, "rev-parse", "HEAD")
    path.write_text(text + "draft\nunsaved -[x]\n")
    rev, line, match = (
        (sha, 152, "committed -[x]") if revision == "HEAD" else (revision, 153, "unsaved -[x]")
    )
    page, errors = open_page(port)
    base = f"http://127.0.0.1:{port}/#/files/"
    page.goto(base + revision)
    field = page.get_by_role("searchbox", name="Search file contents")
    sync_api.expect(field).to_be_visible()
    field.fill("-[x]")
    field.press("Enter")
    hit = page.get_by_role("link", name=re.compile(rf"guide #1\.md:{line}\b"))
    sync_api.expect(hit).to_contain_text(match)
    hit.click()
    sync_api.expect(page).to_have_url(base + f"{rev}/guide%20%231.md?line={line}")
    row = page.locator(f".files-source [data-line='{line}']")
    sync_api.expect(row).to_contain_text(match)
    sync_api.expect(row).to_be_in_viewport()
    sync_api.expect(row).to_have_attribute("aria-current", "location")
    sync_api.expect(row).to_be_focused()
    page.reload()
    sync_api.expect(row).to_be_in_viewport()
    assert not errors


@pytest.fixture
def rooms(served: tuple[pathlib.Path, int]) -> tuple[pathlib.Path, int]:
    """The served repository with a number in one file and in one commit's message."""
    repo, _port = served
    (repo / "rooms.txt").write_text("add a door\nroom 101\n")
    test_git_history._git(repo, "add", "rooms.txt")
    test_git_history._git(repo, "commit", "-qm", "open room 101")
    test_git_history._git(repo, "commit", "-q", "--allow-empty", "-m", "add a room")
    return served


@dataclasses.dataclass(frozen=True, slots=True)
class _Picker:
    """The parts of the revision picker.

    Attributes:
        field: The text field.
        regex: The control beside it.
        rows: Every row of the open list, a note among them.
        refs: The rows' badges: the refs and the working tree.
    """

    field: Locator
    regex: Locator
    rows: Locator
    refs: Locator


def _picker(page: Page, port: int) -> _Picker:
    """Open the Files page at HEAD and return its revision picker, the list still closed."""
    page.goto(f"http://127.0.0.1:{port}/#/files/HEAD")
    page.locator(".files-tree [data-path='rooms.txt']").wait_for()
    return _Picker(
        page.get_by_role("combobox", name="revision"),
        page.locator(".gpick").get_by_role("button", name="regex", exact=True),
        page.locator(".gpick-list [role=option]"),
        page.locator(".gpick-list .gref"),
    )


def test_a_pattern_opens_its_matching_source_line(
    rooms: tuple[pathlib.Path, int], open_page: Callable[[int], tuple[Page, list[str]]]
) -> None:
    """The file search took every text literally, so no search found a number."""
    from playwright import sync_api

    _repo, port = rooms
    page, errors = open_page(port)
    page.goto(f"http://127.0.0.1:{port}/#/files/WORKTREE")
    field = page.get_by_role("searchbox", name="Search file contents")
    regex = page.locator(".files-search").get_by_role("button", name="regex", exact=True)
    sync_api.expect(regex).to_have_attribute("aria-pressed", "false")
    field.fill(r"\d+")
    regex.click()
    sync_api.expect(regex).to_have_attribute("aria-pressed", "true")
    sync_api.expect(page.get_by_role("dialog")).to_have_count(0)  # the control submits nothing
    sync_api.expect(field).to_be_focused()
    page.keyboard.press("Enter")
    hits = page.locator(".files-matches li")
    sync_api.expect(hits).to_have_text(["rooms.txt:2room 101"])
    hits.get_by_role("link").click()
    sync_api.expect(page).to_have_url(re.compile(r"#/files/WORKTREE/rooms\.txt\?line=2$"))
    row = page.locator(".files-source [data-line='2']")
    sync_api.expect(row).to_have_attribute("aria-current", "location")
    assert not errors


@pytest.mark.parametrize(
    ("row", "rev", "label"),
    [("lots", "HEAD", "lots"), ("open room 101", "HEAD~1", "SHA open room 101")],
    ids=["a branch", "a commit"],
)
def test_the_results_name_the_revision_as_its_box_does(
    rooms: tuple[pathlib.Path, int],
    open_page: Callable[[int], tuple[Page, list[str]]],
    row: str,
    rev: str,
    label: str,
) -> None:
    """A search of a picked branch read `"room" in 7a6f774a…`, the whole hash."""
    from playwright import sync_api

    repo, port = rooms
    test_git_history._git(repo, "branch", "lots")
    sha = test_git_history._git(repo, "rev-parse", rev)
    label = label.replace("SHA", sha[:7])
    page, errors = open_page(port)
    pick = _picker(page, port)
    pick.field.click()
    pick.rows.filter(has_text=row).click()
    sync_api.expect(pick.field).to_have_value(label)
    page.locator(".files-tree [data-path='rooms.txt']").wait_for()
    search = page.get_by_role("searchbox", name="Search file contents")
    search.fill("room")
    search.press("Enter")
    sync_api.expect(page.locator(".files-matches p").first).to_have_text(f'"room" in {label}')
    hit = page.locator(".files-matches").get_by_role("link", name="rooms.txt:2")
    sync_api.expect(hit).to_have_attribute("href", f"#/files/{sha}/rooms.txt?line=2")
    assert not errors


def test_a_match_far_along_its_line_shows_on_a_phone(
    served: tuple[pathlib.Path, int], open_page: Callable[[int], tuple[Page, list[str]]]
) -> None:
    """A result showed the start of a line whose match was 21,000 characters into it."""
    from playwright import sync_api

    repo, port = served
    (repo / "data.txt").write_text("m" * 21_000 + "needle" + "m" * 100 + "\n", encoding="utf-8")
    page, errors = open_page(port)
    page.set_viewport_size({"width": 390, "height": 844})
    page.goto(f"http://127.0.0.1:{port}/#/files/WORKTREE")
    field = page.get_by_role("searchbox", name="Search file contents")
    field.fill("needle")
    field.press("Enter")
    code = page.locator(".files-matches code")
    sync_api.expect(code).to_contain_text("needle")
    match, box = code.evaluate(
        """c => { const text = c.firstChild, at = text.data.indexOf('needle');
          const r = document.createRange(); r.setStart(text, at); r.setEnd(text, at + 6);
          return [r, c].map(x => x.getBoundingClientRect()).map(b => [b.left, b.right]); }"""
    )
    assert box[0] < match[0] < match[1] <= box[1], (match, box)
    assert not errors


@pytest.mark.parametrize(("width", "emptied"), [(1280, False), (1440, True)])
def test_the_files_bar_keeps_room_for_each_fields_text_beside_regex(
    rooms: tuple[pathlib.Path, int],
    open_page: Callable[[int], tuple[Page, list[str]]],
    width: int,
    emptied: bool,
) -> None:
    """The controls took their room from the fields and cut a placeholder, a field's only label.

    The revision box shows its placeholder once emptied: a wider window has room for that too.
    """
    from playwright import sync_api

    _repo, port = rooms
    page, errors = open_page(port)
    page.set_viewport_size({"width": width, "height": 900})
    page.goto(f"http://127.0.0.1:{port}/#/files/WORKTREE")
    bar = page.locator(".files-bar")
    sync_api.expect(bar.get_by_role("button", name="regex", exact=True)).to_have_count(2)
    fields = bar.locator("input")
    sync_api.expect(fields).to_have_count(3)
    # As the value, a placeholder counts in scrollWidth, and so does the clear button's room.
    cut = fields.evaluate_all(
        """(fields, emptied) => {
          for (const f of fields) if (emptied || !f.value) f.value = f.placeholder;
          return fields.filter(f => f.scrollWidth > f.clientWidth).map(f => f.value);
        }""",
        emptied,
    )
    assert cut == []
    assert not errors


def test_an_unfinished_pattern_shows_gits_message(
    rooms: tuple[pathlib.Path, int], open_page: Callable[[int], tuple[Page, list[str]]]
) -> None:
    """Both searches say what git refused; the revision list read it as no match."""
    from playwright import sync_api

    _repo, port = rooms
    page, errors = open_page(port)
    pick = _picker(page, port)
    page.locator(".files-search").get_by_role("button", name="regex", exact=True).click()
    search = page.get_by_role("searchbox", name="Search file contents")
    search.fill("foo(")
    search.press("Enter")
    reason = re.compile(r"^git grep: fatal: .*missing closing parenthesis$")
    sync_api.expect(page.locator(".files-matches .err")).to_have_text(reason)
    page.keyboard.press("Escape")
    pick.regex.click()
    pick.field.fill("foo(")
    reason = re.compile(r"^git log: fatal: .*missing closing parenthesis$")
    sync_api.expect(pick.rows).to_have_text([reason])
    page.keyboard.type("bar)")
    sync_api.expect(pick.rows).to_have_text(["(no match)"])
    assert [e for e in errors if "422" not in e] == []  # the two refused searches


def test_a_pattern_in_the_revision_field_lists_commits_alone(
    rooms: tuple[pathlib.Path, int], open_page: Callable[[int], tuple[Page, list[str]]]
) -> None:
    """The revision field took every text literally, and its control's press dropped the text."""
    from playwright import sync_api

    _repo, port = rooms
    page, errors = open_page(port)
    pick = _picker(page, port)
    pick.field.click()
    sync_api.expect(pick.refs.first).to_have_text("working tree")
    pick.field.fill(r"room \d")
    literal = "(no match: Enter keeps the text as the revision)"
    sync_api.expect(pick.rows).to_have_text([literal])
    pick.regex.click()
    sync_api.expect(pick.rows).to_have_text([re.compile("open room 101")])
    page.wait_for_timeout(300)  # a field that lost the focus drops its text after 150 ms
    sync_api.expect(pick.field).to_be_focused()
    sync_api.expect(pick.field).to_have_value(r"room \d")
    pick.field.fill("feature|working")  # it also names a branch and the working tree
    sync_api.expect(pick.rows).to_have_text(
        [re.compile("merge feature"), re.compile("feature: rename")]
    )
    sync_api.expect(pick.refs).to_have_count(0)
    pick.field.fill("")  # an empty pattern lists the newest commits
    sync_api.expect(pick.rows).to_have_count(7)
    sync_api.expect(pick.refs).to_have_count(0)
    pick.regex.click()
    sync_api.expect(pick.regex).to_have_attribute("aria-pressed", "false")
    sync_api.expect(pick.refs.first).to_have_text("working tree")
    sync_api.expect(pick.refs.filter(has_text="feature")).to_have_count(1)
    assert not errors


def test_enter_on_a_pattern_picks_only_a_reached_row(
    rooms: tuple[pathlib.Path, int], open_page: Callable[[int], tuple[Page, list[str]]]
) -> None:
    """Enter kept the pattern as the revision, and the page listed no such revision."""
    from playwright import sync_api

    repo, port = rooms
    page, errors = open_page(port)
    pick = _picker(page, port)
    pick.regex.click()
    page.wait_for_timeout(300)
    sync_api.expect(pick.rows).to_have_count(0)  # no blur would close a list opened here
    pick.field.fill(r"room \d")
    sync_api.expect(pick.rows).to_have_text([re.compile("open room 101")])
    page.keyboard.press("Enter")
    page.wait_for_timeout(300)
    sync_api.expect(pick.field).to_have_value(r"room \d")
    sync_api.expect(pick.rows).to_have_count(1)
    assert page.url.endswith("#/files/HEAD")
    page.keyboard.press("ArrowDown")
    page.keyboard.press("Enter")
    sha = test_git_history._git(repo, "rev-parse", "HEAD~1")
    sync_api.expect(page).to_have_url(re.compile(f"#/files/{sha}$"))
    sync_api.expect(pick.field).to_have_value(f"{sha[:7]} open room 101")
    sync_api.expect(pick.rows).to_have_count(0)
    assert not errors


def test_the_keyboard_reaches_regex_with_the_list_open(
    rooms: tuple[pathlib.Path, int], open_page: Callable[[int], tuple[Page, list[str]]]
) -> None:
    """Tab to the control closed the list and dropped the text it was to search for."""
    from playwright import sync_api

    _repo, port = rooms
    page, errors = open_page(port)
    pick = _picker(page, port)
    pick.field.fill(r"room \d")
    page.keyboard.press("Tab")
    sync_api.expect(pick.regex).to_be_focused()
    page.keyboard.press("Space")
    sync_api.expect(pick.rows).to_have_text([re.compile("open room 101")])
    page.keyboard.press("Shift+Tab")
    sync_api.expect(pick.field).to_be_focused()
    page.wait_for_timeout(300)
    sync_api.expect(pick.field).to_have_value(r"room \d")
    page.keyboard.press("Tab")
    page.keyboard.press("Escape")
    sync_api.expect(pick.rows).to_have_count(0)
    sync_api.expect(pick.field).to_have_value("HEAD")
    assert not errors


def test_an_answer_from_before_regex_was_pressed_is_not_shown(
    rooms: tuple[pathlib.Path, int], open_page: Callable[[int], tuple[Page, list[str]]]
) -> None:
    """The answer that opens the list listed the refs while the pressed control said commits."""
    from playwright import sync_api

    _repo, port = rooms
    page, errors = open_page(port)
    held: list[Route] = []

    def hold(route: Route) -> None:
        """Keep the literal search waiting; let the pattern's go."""
        if "regex=1" in route.request.url:
            route.continue_()
        else:
            held.append(route)

    page.route("**/api/git/search*", hold)
    pick = _picker(page, port)
    with page.expect_request("**/api/git/search*"):
        pick.field.click()
    pick.regex.click()
    sync_api.expect(pick.rows).to_have_count(7)
    (literal,) = held
    with page.expect_response("**/api/git/search*"):
        literal.continue_()
    page.wait_for_timeout(200)
    sync_api.expect(pick.rows).to_have_count(7)
    sync_api.expect(pick.refs).to_have_count(0)
    assert not errors

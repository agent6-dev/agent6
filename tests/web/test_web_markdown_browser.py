from __future__ import annotations

import pathlib
from collections.abc import Callable
from typing import TYPE_CHECKING
from urllib import parse

import pytest

from agent6.ui.web import git_model
from tests.unit import test_git_history
from tests.web import captures, signin, test_files_preview_browser, test_web_browser

if TYPE_CHECKING:
    from playwright.sync_api import Browser, Page, Request

pytestmark = pytest.mark.browser
browser = test_files_preview_browser.browser
open_page = test_web_browser.open_page
git_port = test_web_browser.git_port


@pytest.fixture
def markdown_repo(git_port: int, tmp_path: pathlib.Path) -> tuple[int, str]:
    """A committed guide with a table of contents, a sibling document and a relative image."""
    docs = tmp_path / "docs"
    docs.mkdir()
    source = (
        "# Workspace guide\n\n[details](#details) · [next](next.markdown#next-step)\n\n"
        "![Logo](../logo.png)\n\n"
        "<script>window.markdownExecuted = true</script>\n\n"
        "Inline <img src=x onerror=alert(1)>\n\n"
        "| Name | Value |\n| --- | --- |\n| safe | ~~old~~ |\n\n"
        "> A quoted note.\n\n- First\n- Second\n\n"
        "```python\nprint('hello')\n```\n\n"
        + "A paragraph to scroll past.\n\n" * 30
        + "## Details\n\nThe final section.\n"
    )
    (docs / "guide #%.md").write_text(source, encoding="utf-8")
    (docs / "next.markdown").write_text("# Next step\n\nA second document.\n", encoding="utf-8")
    test_git_history._git(tmp_path, "add", "docs")
    test_git_history._git(tmp_path, "commit", "-m", "guides")
    sha = test_git_history._git(tmp_path, "rev-parse", "HEAD")
    (docs / "next.markdown").write_text("# Changed on disk\n", encoding="utf-8")
    return git_port, sha


@pytest.mark.parametrize("theme", ["dark", "light"])
@pytest.mark.parametrize("width", [1280, 390])
def test_markdown_opens_rendered_and_remembers_both_toggle_choices(
    markdown_repo: tuple[int, str],
    open_page: Callable[[int], tuple[Page, list[str]]],
    theme: str,
    width: int,
) -> None:
    """Markdown starts rendered; source and rendered choices survive a reload in either theme."""
    from playwright.sync_api import expect

    port, _ = markdown_repo
    page, errors = open_page(port)
    page.add_init_script(
        f"if (window === top && location.pathname === '/') "
        f"localStorage.setItem('a6-theme', '{theme}')"
    )
    page.set_viewport_size({"width": width, "height": 900})
    image_auth: list[str] = []
    page.on(
        "request",
        lambda request: (
            image_auth.append(request.headers.get("authorization", ""))
            if "/preview/" in request.url and request.url.endswith("/logo.png")
            else None
        ),
    )
    page.goto(f"http://127.0.0.1:{port}/#/files/HEAD/docs/guide%20%23%25.md")
    heading = page.frame_locator(".files-preview iframe").locator(".md-view h1")
    expect(heading).to_have_text("Workspace guide")
    expect(heading).to_be_visible()
    source = page.get_by_role("button", name="Source", exact=True)
    rendered = page.get_by_role("button", name="Rendered", exact=True)
    expect(rendered).to_have_attribute("aria-pressed", "true")
    expect(page.locator(".files-view .src")).to_be_hidden()
    expect(page.locator(".files-blame")).to_be_hidden()
    expect(page.frame_locator(".files-preview iframe").locator(".md-view table")).to_be_visible()
    expect(page.frame_locator(".files-preview iframe").locator(".md-view s")).to_have_text("old")
    expect(
        page.frame_locator(".files-preview iframe").locator(".md-view blockquote")
    ).to_contain_text("A quoted note.")
    expect(page.frame_locator(".files-preview iframe").locator(".md-view li")).to_have_count(2)
    fence = page.frame_locator(".files-preview iframe").locator(".md-view pre:not(.md-raw)")
    expect(fence).to_have_css(
        "font-family", page.locator(".src").evaluate("e => getComputedStyle(e).fontFamily")
    )
    expect(fence).to_have_css(
        "background-color",
        page.locator("header").evaluate("e => getComputedStyle(e).backgroundColor"),
    )
    expect(
        page.frame_locator(".files-preview iframe").locator(".md-view script, .md-view [onerror]")
    ).to_have_count(0)
    expect(page.frame_locator(".files-preview iframe").locator(".md-view pre.md-raw")).to_have_text(
        "<script>window.markdownExecuted = true</script>"
    )
    assert page.evaluate("window.markdownExecuted") is None
    image = page.frame_locator(".files-preview iframe").locator(".md-view img")
    expect(image).to_have_js_property("naturalWidth", 1)
    assert image_auth and not any(image_auth)
    assert image.evaluate(
        "e => new URL(e.src).pathname.startsWith('/preview/') && e.src.endsWith('/logo.png')"
    )
    assert page.locator(".files-view").evaluate("e => e.scrollWidth <= e.clientWidth")
    source.click()
    expect(page.locator(".files-view .src")).to_be_visible()
    expect(page.locator(".files-view .src")).to_contain_text("# Workspace guide")
    expect(heading).to_be_hidden()
    expect(page.locator(".files-blame")).to_be_visible()
    page.reload()
    expect(source).to_have_attribute("aria-pressed", "true")
    expect(page.locator(".files-view .src")).to_be_visible()
    expect(heading).to_be_hidden()
    rendered.click()
    expect(heading).to_be_visible()
    expect(page.locator(".files-view .src")).to_be_hidden()
    page.reload()
    expect(heading).to_be_visible()
    expect(rendered).to_have_attribute("aria-pressed", "true")
    assert not errors


def test_heading_link_overrides_remembered_source_for_one_opening(
    markdown_repo: tuple[int, str], open_page: Callable[[int], tuple[Page, list[str]]]
) -> None:
    """A heading link opens rendered without changing the saved Source choice."""
    from playwright.sync_api import expect

    port, _ = markdown_repo
    page, errors = open_page(port)
    page.set_viewport_size({"width": 1280, "height": 900})
    url = f"http://127.0.0.1:{port}/#/files/HEAD/docs/guide%20%23%25.md"
    source = page.get_by_role("button", name="Source", exact=True)
    rendered = page.get_by_role("button", name="Rendered", exact=True)
    heading = page.frame_locator(".files-preview iframe").get_by_role("heading", name="Details")
    page.goto(url)
    source.click()
    assert page.evaluate("localStorage.getItem('a6-markdown-mode')") == "source"

    page.goto(url + "?anchor=details")
    expect(rendered).to_be_enabled()
    try:
        expect(rendered).to_have_attribute("aria-pressed", "true")
        expect(heading).to_be_in_viewport()
    finally:
        assert page.context.browser
        captures.save(page, "markdown-heading-" + page.context.browser.browser_type.name)
    assert page.evaluate("localStorage.getItem('a6-markdown-mode')") == "source"

    page.goto(url)
    expect(source).to_have_attribute("aria-pressed", "true")
    expect(page.locator(".files-view .src")).to_be_visible()
    assert not errors


def test_markdown_toc_and_relative_links_keep_the_files_route_and_revision(
    markdown_repo: tuple[int, str], open_page: Callable[[int], tuple[Page, list[str]]]
) -> None:
    """TOC clicks scroll to headings, and linked documents keep the revision picked."""
    from playwright.sync_api import expect

    port, _ = markdown_repo
    page, errors = open_page(port)
    page.goto(f"http://127.0.0.1:{port}/#/files/HEAD/docs/guide%20%23%25.md")
    page.frame_locator(".files-preview iframe").get_by_role(
        "link", name="details", exact=True
    ).click()
    expect(page).to_have_url(
        f"http://127.0.0.1:{port}/#/files/HEAD/docs/guide%20%23%25.md?anchor=details"
    )
    expect(
        page.frame_locator(".files-preview iframe").locator(".md-view #details")
    ).to_be_in_viewport()
    page.reload()
    expect(
        page.frame_locator(".files-preview iframe").locator(".md-view #details")
    ).to_be_in_viewport()
    page.frame_locator(".files-preview iframe").get_by_role("link", name="next", exact=True).click()
    expect(page.frame_locator(".files-preview iframe").locator(".md-view h1")).to_have_text(
        "Next step"
    )
    expect(page).to_have_url(
        f"http://127.0.0.1:{port}/#/files/HEAD/docs/next.markdown?anchor=next-step"
    )
    page.reload()
    expect(page.frame_locator(".files-preview iframe").locator(".md-view h1")).to_have_text(
        "Next step"
    )
    expect(page.get_by_role("combobox", name="revision")).to_have_value("HEAD")
    assert not errors


@pytest.fixture
def linking_readme(git_port: int, tmp_path: pathlib.Path) -> str:
    """Return the Files address of a working tree whose README links folders, in a folded tree."""
    for name in ("docs/deep/one.md", "src/tool.py", *(f"many/{i}.txt" for i in range(210))):
        (tmp_path / name).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / name).write_text("a = 1\nb = 2\nc = 3\n", encoding="utf-8")
    links = "[docs](docs/) [deep](docs/deep) [code](src) [root](./) [line](src/tool.py#L2)"
    (tmp_path / "README.md").write_text(f"# Read me\n\n{links}\n", encoding="utf-8")
    return f"http://127.0.0.1:{git_port}/#/files/WORKTREE"


def _follow(page: Page, name: str) -> None:
    """Click a link of the rendered file."""
    page.frame_locator(".files-preview iframe").get_by_role("link", name=name, exact=True).click()


@pytest.mark.parametrize("width", [1280, 390])
@pytest.mark.parametrize(
    ("link", "folder"), [("docs", "docs"), ("deep", "docs/deep"), ("code", "src")]
)
def test_a_link_to_a_folder_opens_it_in_the_tree(
    linking_readme: str,
    git_port: int,
    open_page: Callable[[int], tuple[Page, list[str]]],
    link: str,
    folder: str,
    width: int,
) -> None:
    """A link to a folder ended in `no file 'docs' in the working tree`."""
    from playwright.sync_api import expect

    page, errors = open_page(git_port)
    page.set_viewport_size({"width": width, "height": 844})
    page.goto(linking_readme)
    tree, view = page.locator(".files-tree"), page.locator(".files-view")
    kept = page.locator(".files-bar input.filter")
    kept.fill("readme")
    tree.get_by_role("treeitem").click()
    if width > 780:  # a phone has no tree to hide: the file covers it
        page.get_by_role("button", name="Hide tree").click()
    _follow(page, link)
    row = tree.locator(f".gtree-dir[data-path='{folder}']")

    def shows_the_folder() -> None:
        expect(row).to_be_focused()
        expect(row).to_be_in_viewport()
        expect(row).to_have_attribute("aria-expanded", "true")
        expect(page).to_have_url(f"{linking_readme}/{folder}")
        expect(kept).to_have_value("")
        expect(view.locator(".files-head")).to_have_count(0)

    shows_the_folder()
    page.reload()
    shows_the_folder()
    assert page.evaluate("recall('a6-files-tree', 'open')") == ("closed" if width > 780 else "open")
    page.go_back()
    expect(page.frame_locator(".files-preview iframe").locator("h1")).to_have_text("Read me")
    assert not errors


@pytest.mark.parametrize("width", [1280, 390])
def test_a_link_to_the_root_shows_the_tree(
    linking_readme: str,
    git_port: int,
    open_page: Callable[[int], tuple[Page, list[str]]],
    width: int,
) -> None:
    """`./` in a top-level file ended in `no file '.' in the working tree`."""
    from playwright.sync_api import expect

    page, errors = open_page(git_port)
    page.set_viewport_size({"width": width, "height": 844})
    page.goto(linking_readme + "/README.md")
    _follow(page, "root")
    for _ in range(2):
        expect(page).to_have_url(linking_readme + "/")
        expect(page.locator(".files-tree [data-path='README.md']")).to_be_visible()
        expect(page.locator(".files-view .files-head")).to_have_count(0)
        page.reload()
    assert not errors


def test_a_link_to_a_line_opens_the_file_there(
    linking_readme: str, git_port: int, open_page: Callable[[int], tuple[Page, list[str]]]
) -> None:
    """A link that ends in `#L2` opened the file at its top."""
    from playwright.sync_api import expect

    page, errors = open_page(git_port)
    page.goto(linking_readme + "/README.md")
    _follow(page, "line")
    expect(page).to_have_url(linking_readme + "/src/tool.py?line=2")
    expect(page.locator("[data-line='2']")).to_have_attribute("aria-current", "location")
    assert not errors


def test_a_folder_that_a_cut_listing_leaves_out_reads_as_no_file(
    linking_readme: str,
    git_port: int,
    open_page: Callable[[int], tuple[Page, list[str]]],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from playwright.sync_api import expect

    monkeypatch.setattr(git_model, "TREE_MAX", 3)
    page, errors = open_page(git_port)
    page.goto(linking_readme + "/src")
    expect(page.locator(".files-view .err")).to_have_text("no file 'src' in the working tree")
    assert [e for e in errors if "422" not in e] == []  # the read of the folder as a file


def test_modified_markdown_links_open_the_picked_revision_in_another_tab(
    markdown_repo: tuple[int, str], open_page: Callable[[int], tuple[Page, list[str]]]
) -> None:
    """Ctrl and Cmd open the linked Files page without replacing the current preview."""
    from playwright import sync_api

    port, _ = markdown_repo
    page, errors = open_page(port)
    base = f"http://127.0.0.1:{port}/#/files/HEAD/docs/"
    guide = base + "guide%20%23%25.md"
    page.goto(guide)
    link = page.frame_locator(".files-preview iframe").get_by_role("link", name="next", exact=True)
    for modifier in ("Control", "Meta"):
        with page.context.expect_page(timeout=5000) as opened:
            link.click(modifiers=[modifier])
        tab = opened.value
        sync_api.expect(tab).to_have_url(base + "next.markdown?anchor=next-step")
        sync_api.expect(tab.frame_locator(".files-preview iframe").locator("h1")).to_have_text(
            "Next step"
        )
        assert tab.evaluate("window.opener === null && document.referrer === ''")
        tab.close()
        sync_api.expect(page).to_have_url(guide)
    assert not errors


def test_truncated_markdown_keeps_the_source_note_until_opened_whole(
    markdown_repo: tuple[int, str],
    open_page: Callable[[int], tuple[Page, list[str]]],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A capped document shows source and its existing whole-file action, not partial HTML."""
    from playwright.sync_api import expect

    monkeypatch.setattr(git_model, "TEXT_MAX_BYTES", 100)
    port, _ = markdown_repo
    page, errors = open_page(port)
    page.goto(f"http://127.0.0.1:{port}/#/files/HEAD/docs/guide%20%23%25.md")
    expect(page.locator(".files-view .src")).to_be_visible()
    expect(page.locator(".files-text")).to_contain_text("the file is cut at")
    expect(page.get_by_role("button", name="Rendered", exact=True)).to_have_count(0)
    page.get_by_role("button", name="Show the whole file", exact=True).click()
    expect(page.frame_locator(".files-preview iframe").locator(".md-view h1")).to_have_text(
        "Workspace guide"
    )
    expect(page.get_by_role("button", name="Rendered", exact=True)).to_have_attribute(
        "aria-pressed", "true"
    )
    assert not errors


def test_a_heading_link_in_the_open_file_scrolls_in_place(
    markdown_repo: tuple[int, str], open_page: Callable[[int], tuple[Page, list[str]]]
) -> None:
    """A link to a heading of the open file re-rendered the whole view and fetched it again."""
    from playwright.sync_api import expect

    port, _ = markdown_repo
    page, errors = open_page(port)
    reads: list[str] = []

    def read(request: Request) -> None:
        """Keep the view's reads: the Questions count and the preview lease poll on timers."""
        path = parse.urlsplit(request.url).path
        if path.startswith("/api/") and path not in {"/api/questions", "/api/files/preview/renew"}:
            reads.append(request.url)

    page.on("request", read)
    page.goto(f"http://127.0.0.1:{port}/#/files/HEAD/docs/guide%20%23%25.md")
    expect(page.frame_locator(".files-preview iframe").locator(".md-view h1")).to_have_text(
        "Workspace guide"
    )
    page.wait_for_load_state("networkidle")
    before = len(reads)
    link = page.frame_locator(".files-preview iframe").get_by_role(
        "link", name="details", exact=True
    )
    link.click()
    url = f"http://127.0.0.1:{port}/#/files/HEAD/docs/guide%20%23%25.md"
    expect(page).to_have_url(url + "?anchor=details")
    expect(
        page.frame_locator(".files-preview iframe").locator(".md-view #details")
    ).to_be_in_viewport()
    page.frame_locator(".files-preview iframe").locator("body").evaluate(
        "() => window.scrollTo(0, 0)"
    )
    link.click()  # the hash already shown
    expect(
        page.frame_locator(".files-preview iframe").locator(".md-view #details")
    ).to_be_in_viewport()
    page.go_back()
    expect(page).to_have_url(url)
    expect(page.frame_locator(".files-preview iframe").locator(".md-view h1")).to_be_in_viewport()
    assert reads[before:] == []
    expect(page.get_by_role("combobox", name="revision")).to_have_value("HEAD")
    assert not errors


@pytest.mark.parametrize("restore", ["back", "pageshow"])
def test_returning_to_closed_markdown_opens_a_fresh_preview(
    markdown_repo: tuple[int, str], open_page: Callable[[int], tuple[Page, list[str]]], restore: str
) -> None:
    """Back and a persisted pageshow must not reuse the host of a closed preview."""
    from playwright import sync_api

    port, _ = markdown_repo
    page, errors = open_page(port)
    page.set_viewport_size({"width": 390, "height": 844})
    url = f"http://127.0.0.1:{port}/#/files/HEAD/docs/guide%20%23%25.md"
    page.goto(url)
    frame = page.frame_locator(".files-preview iframe")
    frame.get_by_role("link", name="details", exact=True).click()
    sync_api.expect(frame.locator("#details")).to_be_in_viewport()
    iframe = page.locator(".files-preview iframe")
    closed = iframe.get_attribute("src")
    assert closed
    with page.expect_response("**/api/files/preview/close") as closing:
        if restore == "back":
            page.get_by_role("button", name="Files", exact=True).click()
        else:
            page.evaluate("dispatchEvent(new PageTransitionEvent('pagehide', {persisted: true}))")
    assert closing.value.ok
    sync_api.expect(iframe).to_have_count(0)
    if restore == "back":
        page.go_back()
        sync_api.expect(page).to_have_url(url)
        heading = "h1"
    else:
        page.evaluate("dispatchEvent(new PageTransitionEvent('pageshow', {persisted: true}))")
        heading = "#details"
    sync_api.expect(frame.locator(heading)).to_be_in_viewport()
    sync_api.expect(iframe).not_to_have_attribute("src", closed)
    assert not errors


def test_a_cached_document_reopens_the_preview_at_its_heading(
    markdown_repo: tuple[int, str],
    browser: Browser,
) -> None:
    """A real history restore needs a new frame even though its document survives."""
    from playwright import sync_api

    port, _ = markdown_repo
    base = f"http://127.0.0.1:{port}/"
    guide = base + "#/files/HEAD/docs/guide%20%23%25.md"
    engine = browser.browser_type
    with engine.launch(
        channel="chromium" if engine.name == "chromium" else None,
        ignore_default_args=["--disable-back-forward-cache"],
    ) as instance:
        page = instance.new_page()
        page.add_init_script("addEventListener('pageshow', e => window.fromCache = e.persisted)")
        page.goto(guide)
        page.get_by_role("textbox", name="secret").fill(signin.SECRET)
        page.get_by_role("button", name="Sign in").click()
        frame = page.frame_locator(".files-preview iframe")
        frame.get_by_role("link", name="details", exact=True).click()
        sync_api.expect(frame.locator("#details")).to_be_in_viewport()
        iframe = page.locator(".files-preview iframe")
        old = iframe.get_attribute("src")
        assert old
        page.goto(base + "icon.svg")
        page.evaluate("history.back()")
        sync_api.expect(page).to_have_url(guide + "?anchor=details")
        sync_api.expect(frame.locator("#details")).to_be_in_viewport()
        sync_api.expect(iframe).not_to_have_attribute("src", old)
        page.wait_for_function("typeof window.fromCache === 'boolean'")
        if not page.evaluate("window.fromCache"):
            pytest.skip(f"{engine.name} reloaded Files (pageshow.persisted=false)")


def test_a_heading_link_leaves_the_page_undimmed(
    markdown_repo: tuple[int, str], open_page: Callable[[int], tuple[Page, list[str]]]
) -> None:
    """After a heading link, Back or Forward, the whole Files page stayed dimmed and busy."""
    from playwright.sync_api import expect

    port, _ = markdown_repo
    page, errors = open_page(port)
    url = f"http://127.0.0.1:{port}/#/files/HEAD/docs/guide%20%23%25.md"
    page.goto(url)
    expect(page.frame_locator(".files-preview iframe").locator(".md-view h1")).to_have_text(
        "Workspace guide"
    )
    app = page.locator(".files-app")
    page.frame_locator(".files-preview iframe").get_by_role(
        "link", name="details", exact=True
    ).click()
    for step, hash_, heading in (
        (None, "?anchor=details", "#details"),
        (page.go_back, "", "h1"),
        (page.go_forward, "?anchor=details", "#details"),
    ):
        if step:
            step()
        expect(page).to_have_url(url + hash_)
        expect(
            page.frame_locator(".files-preview iframe").locator(".md-view " + heading)
        ).to_be_in_viewport()  # the route has run
        expect(app).not_to_have_attribute("aria-busy", "true")
        assert app.evaluate("e => getComputedStyle(e).opacity") == "1"
    assert not errors


@pytest.mark.parametrize("width", [1280, 390])
def test_table_cells_keep_whole_words(
    git_port: int,
    tmp_path: pathlib.Path,
    open_page: Callable[[int], tuple[Page, list[str]]],
    width: int,
) -> None:
    """Cells broke words anywhere, so a column squeezed by a long one read De/fa/ult."""
    from playwright.sync_api import expect

    meaning = "the preset the session runs under and what selecting it changes " * 6
    (tmp_path / "table.md").write_text(
        "| Field | Default | Meaning |\n| --- | --- | --- |\n"
        f'| `agent6.preset` | `"none"` | {meaning}|\n',
        encoding="utf-8",
    )
    test_git_history._git(tmp_path, "add", "table.md")
    test_git_history._git(tmp_path, "commit", "-m", "a table")
    page, errors = open_page(git_port)
    page.set_viewport_size({"width": width, "height": 900})
    page.goto(f"http://127.0.0.1:{git_port}/#/files/HEAD/table.md")
    header = page.frame_locator(".files-preview iframe").locator(".md-view th", has_text="Default")
    expect(header).to_be_visible()
    lines = header.evaluate(
        "th => { const r = document.createRange(); r.selectNodeContents(th);"
        " return new Set([...r.getClientRects()].map(x => Math.round(x.top))).size; }"
    )
    assert lines == 1
    assert not errors


def test_tables_and_minor_headings_set_their_own_styles(
    git_port: int, tmp_path: pathlib.Path, open_page: Callable[[int], tuple[Page, list[str]]]
) -> None:
    """A shaded row hid its code chips, header cells sat centred and an h6 shrank to 9px."""
    (tmp_path / "minor.md").write_text(
        "| Key | Meaning |\n| --- | --- |\n| `a` | one |\n| `b` | two |\n\n###### Sixth\n",
        encoding="utf-8",
    )
    test_git_history._git(tmp_path, "add", "minor.md")
    test_git_history._git(tmp_path, "commit", "-m", "minor elements")
    page, errors = open_page(git_port)
    page.goto(f"http://127.0.0.1:{git_port}/#/files/HEAD/minor.md")
    page.frame_locator(".files-preview iframe").locator("h6").wait_for()
    style = (
        page.frame_locator(".files-preview iframe")
        .locator("body")
        .evaluate("""() => {
      const md = document.querySelector('.md-view'), css = e => getComputedStyle(e);
      const shaded = md.querySelector('tbody tr:nth-child(2)');
      return {chip: css(shaded.querySelector('code')).backgroundColor,
        row: css(shaded).backgroundColor, th: css(md.querySelector('th')).textAlign,
        td: css(md.querySelector('td')).verticalAlign,
        h6: parseFloat(css(md.querySelector('h6')).fontSize), body: parseFloat(css(md).fontSize)};
    }""")
    )
    assert style["chip"] != style["row"], style
    assert style["th"] in ("start", "left") and style["td"] == "top", style
    assert style["h6"] >= 0.8 * style["body"], style
    assert not errors


def test_code_in_a_quote_reads_at_aa_in_the_light_theme(
    git_port: int, tmp_path: pathlib.Path, open_page: Callable[[int], tuple[Page, list[str]]]
) -> None:
    """Code in a quote kept the quote's muted grey on its tint: 4.41:1 in the light theme."""
    from playwright.sync_api import expect

    (tmp_path / "quote.md").write_text("> A note with `code` in it.\n", encoding="utf-8")
    test_git_history._git(tmp_path, "add", "quote.md")
    test_git_history._git(tmp_path, "commit", "-m", "a quote")
    page, errors = open_page(git_port)
    page.add_init_script(
        "if (window === top && location.pathname === '/') localStorage.setItem('a6-theme', 'light')"
    )
    page.goto(f"http://127.0.0.1:{git_port}/#/files/HEAD/quote.md")
    code = page.frame_locator(".files-preview iframe").locator(".md-view blockquote code")
    expect(code).to_have_text("code")
    ratio = code.evaluate("""e => {
      const rgba = c => { const v = c.match(/[\\d.]+/g).map(Number);
        return c.startsWith('color(') ? v.map((x, i) => i < 3 ? x * 255 : x) : v; };
      const lum = c => c.slice(0, 3).map(v => v / 255)
        .map(v => v <= 0.03928 ? v / 12.92 : ((v + 0.055) / 1.055) ** 2.4)
        .reduce((sum, v, i) => sum + v * [0.2126, 0.7152, 0.0722][i], 0);
      const tint = rgba(getComputedStyle(e).backgroundColor), a = tint[3] ?? 1;
      const page = rgba(getComputedStyle(document.body).backgroundColor);
      const bg = lum(page.map((v, i) => i < 3 ? tint[i] * a + v * (1 - a) : v));
      const fg = lum(rgba(getComputedStyle(e).color));
      return (Math.max(fg, bg) + 0.05) / (Math.min(fg, bg) + 0.05);
    }""")
    assert ratio >= 4.5, ratio
    assert not errors


def test_a_missing_image_keeps_its_place_with_the_reason(
    git_port: int, tmp_path: pathlib.Path, open_page: Callable[[int], tuple[Page, list[str]]]
) -> None:
    """An image not in the revision turned into a red error sentence run into the text."""
    from playwright.sync_api import expect

    (tmp_path / "pictures.md").write_text("Before\n\n![The hub](out/hub.png)\n", encoding="utf-8")
    test_git_history._git(tmp_path, "add", "pictures.md")
    test_git_history._git(tmp_path, "commit", "-m", "a missing picture")
    page, errors = open_page(git_port)
    page.goto(f"http://127.0.0.1:{git_port}/#/files/HEAD/pictures.md")
    missing = page.frame_locator(".files-preview iframe").locator(".md-view .md-missing")
    expect(missing.locator(":scope > :first-child")).to_have_text("The hub")
    expect(missing.locator(".muted")).to_contain_text("no file 'out/hub.png'")
    expect(page.frame_locator(".files-preview iframe").locator(".md-view .err")).to_have_count(0)
    assert [e for e in errors if "422" not in e] == []  # the missing file's response

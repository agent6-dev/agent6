from __future__ import annotations

import json
import pathlib
from collections.abc import Callable
from typing import TYPE_CHECKING

import pytest

from tests.web import captures, session_logs, test_web_browser

if TYPE_CHECKING:
    from playwright import sync_api

pytestmark = pytest.mark.browser
open_page = test_web_browser.open_page
port = test_web_browser.port


def test_the_overview_keeps_the_lines_of_each_value(
    open_page: Callable[[int], tuple[sync_api.Page, list[str]]], port: int, tmp_path: pathlib.Path
) -> None:
    """The overview ran the end summary, pins and judge's reasons together within each row."""
    from playwright import sync_api

    summary = "2 of 2 children ranked:\ntrial-1: first\ntrial-2: rank 2 of 2"
    pin = "Keep the header.\nSkip blank rows."
    reason = "Both passed.\nThe first uses less memory."
    rows = [
        {"type": "session.stop", "reason": "finish_session"},
        {"type": "session.resume", "steer": "Compare parsers"},
        {"type": "pin.added", "text": pin},
        {"type": "session.stop", "reason": "children_ranked", "summary": summary},
    ]
    session = session_logs.write_run(tmp_path, "trial", rows)
    comparison = {
        "group": "trial",
        "ranking": ["trial-1", "trial-2"],
        "ranked_by": "judge",
        "rationale": reason,
    }
    (session / "manifest.json").write_text(json.dumps({"mode": "run", "comparison": comparison}))
    page, errors = open_page(port)
    page.set_viewport_size({"width": 1280, "height": 800})
    page.goto(f"http://127.0.0.1:{port}/#/session/trial")
    grid = page.locator(".card-head .kv")
    sync_api.expect(grid).to_be_visible()
    captures.save(page, "overview-lines")
    expected = {
        "task": "Parse CSV rows\ncontinued: Compare parsers",
        "ended": summary,
        "pins": pin,
        "judge": reason,
    }
    assert {
        key: grid.get_by_text(key, exact=True).locator("+ .v").inner_text() for key in expected
    } == expected
    assert not errors


@pytest.mark.parametrize("width, height", [(1440, 900), (390, 844)])
def test_long_run_values_wrap_inside_the_overview(
    open_page: Callable[[int], tuple[sync_api.Page, list[str]]],
    port: int,
    tmp_path: pathlib.Path,
    width: int,
    height: int,
) -> None:
    """Long values must wrap rather than disappear at the card's edge."""
    from playwright import sync_api

    model = "reader/" + "multilingual" * 8
    summary = "Could not read " + "inventory_" * 10 + ".csv"
    stop = {"type": "session.stop", "reason": "provider_error", "summary": summary}
    session = session_logs.write_run(tmp_path, "import-" + "inventory" * 10, [stop])
    manifest = {"mode": "run", "models": {"driver": {"provider": "local", "model": model}}}
    (session / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    page, errors = open_page(port)
    page.set_viewport_size({"width": width, "height": height})
    page.goto(f"http://127.0.0.1:{port}/#/session/{session.name}")
    if width == 390:
        page.get_by_role("button", name="Widgets", exact=True).click()
        page.get_by_role("button", name="Overview", exact=True).click()
    grid = page.locator(".card-head .kv")
    for text in (session.name, model, summary):
        value = grid.get_by_text(text, exact=False)
        sync_api.expect(value).to_be_visible()
        lines, right, edge = value.evaluate("""v => {
          const r = document.createRange();
          r.selectNodeContents(v);
          return [r.getClientRects().length, r.getBoundingClientRect().right,
                  v.closest('.kv').getBoundingClientRect().right];
        }""")
        assert right <= edge, text
        assert lines > 1, text
    assert not errors

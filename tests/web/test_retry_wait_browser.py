# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""The run and the machine page count down to a provider's next attempt."""

from __future__ import annotations

import pathlib
import re
import time
import types
from collections.abc import Callable
from typing import TYPE_CHECKING, Any

import pytest

from agent6.ui.web import sse
from tests.web import (
    captures,
    session_logs,
    test_children_browser,
    test_files_preview_browser,
    test_machine_browser,
    test_web_browser,
)

if TYPE_CHECKING:
    from playwright.sync_api import Page

pytestmark = pytest.mark.browser
browser = test_files_preview_browser.browser
open_page = test_web_browser.open_page
port = test_web_browser.port
append = test_children_browser.append

OpenPage = Callable[[int], tuple["Page", list[str]]]


@pytest.mark.parametrize(
    ("view", "skew"), [("session", -300), ("machine", 300)], ids=["session", "machine"]
)
def test_a_page_counts_down_to_the_next_attempt(
    open_page: OpenPage,
    port: int,
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    view: str,
    skew: int,
) -> None:
    """The live line read `working… Ns` while no call ran, for up to 30 s between two attempts.

    A browser whose clock is five minutes off the server's reads the same count.
    """
    from playwright.sync_api import expect

    failed = int(time.time())
    now = failed + 2.5
    clock = types.SimpleNamespace(monotonic=time.monotonic, sleep=time.sleep, time=lambda: now)
    monkeypatch.setattr(sse, "time", clock)
    retry = {"type": "provider.retry", "attempt": 1, "error": "after 0 s: no", "ts": failed}
    waits: list[dict[str, Any]] = [
        {"type": "model.call", "actor": "worker", "model": "m", "ts": failed},
        {**retry, "delay_s": 30.0},
    ]
    if view == "machine":
        rows = [*test_machine_browser._talk(1), *waits]
        loop = test_machine_browser.LOOP
        machine = test_machine_browser._machine(tmp_path, "wait-AAA111", loop, [], rows, alive=True)
        log = machine / "states" / "0000-work"
    else:
        log = session_logs.write_run(tmp_path, "wait-AAA111", waits, live=True)
    page, errors = open_page(port)
    live = page.locator(".conv-live")

    def reads(after: float, line: str) -> None:
        """Wait until the live line reads this, that many seconds after the failed attempt."""
        nonlocal now
        now = failed + after
        page.clock.set_fixed_time(now + skew)  # the page's timers go on
        expect(live).to_have_text(re.compile(rf"^\S worker {line}$"))

    page.clock.set_fixed_time(now + skew)
    page.goto(f"http://127.0.0.1:{port}/#/{view}/wait-AAA111")
    reads(2.5, "retrying in 28s")
    captures.save(page, f"{view}-retry-wait")
    reads(29.5, "retrying in 1s")
    reads(30, "working… 30s")
    reads(31, "working… 31s")
    # Back in the wait, the row that ends it does so before its time.
    reads(20, "retrying in 10s")
    append(log, {"type": "provider.request", "actor": "worker", "ts": failed + 20})
    reads(20, "working… 0s")
    append(log, {**retry, "ts": failed + 20, "delay_s": 30.0})
    reads(20, "retrying in 30s")
    append(log, {**retry, "ts": failed + 20})  # a journal that holds no delay
    reads(20, "working… 0s")
    append(log, {**retry, "ts": failed + 20, "delay_s": 40.0})
    reads(20, "retrying in 40s")
    append(
        log,
        {"type": "model.result", "actor": "worker", "ok": False, "ts": failed + 20},
        {"type": "session.stop", "reason": "steer_abort", "ts": failed + 20},
    )
    expect(page.locator(".ci").filter(has_text="stopped")).to_be_visible()
    expect(live.filter(has_text="retrying in")).to_have_count(0)
    assert not errors

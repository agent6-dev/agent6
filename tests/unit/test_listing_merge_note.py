"""A listing row's open findings and the one note every hub shows for them."""

from __future__ import annotations

import dataclasses
import json
import pathlib

import pytest

from agent6 import paths
from agent6.sessions import layout
from agent6.ui.cli import entry
from agent6.viewmodel import listing, review
from tests import review_helpers
from tests.unit import test_cli_sessions_merge as merges


def test_a_row_counts_its_open_findings_from_the_journal(tmp_path: pathlib.Path) -> None:
    """A row's open findings are the journal's review fold, the count a merge refuses on."""
    session_dir = layout.bucket_dir(paths.state_dir(tmp_path), "runs") / "run-block"
    session_dir.mkdir(parents=True)
    rows = [
        review_helpers.START,
        *review_helpers.panel_rows(block=2, warn=1),
        review_helpers.END,
    ]
    (session_dir / "logs.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    summary = listing.summarize_session_dir(session_dir)
    assert summary.open_findings == review.SeverityCounts(block=2, warn=1)
    assert summary.merge_note() == "open findings: 2 block, 1 warn"
    row = listing.summary_row(summary)
    assert row["open_findings"] == {"block": 2, "warn": 1, "nit": 0}
    assert row["merge_note"] == "open findings: 2 block, 1 warn"

    clean = listing.summary_row(dataclasses.replace(summary, open_findings=review.SeverityCounts()))
    assert clean["merge_note"] == "" and clean["open_findings"] == {
        "block": 0,
        "warn": 0,
        "nit": 0,
    }


def test_show_gives_the_status_that_the_list_gives(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """`sessions show` left out the open findings that the list names beside the status."""
    monkeypatch.chdir(tmp_path)
    merges._setup_run(tmp_path, "run-block", commits=[("a.txt", "a\n", "agent6 turn 1: add a")])
    rows = [
        review_helpers.START,
        *review_helpers.verify_rows(),
        *review_helpers.panel_rows(block=2, warn=1),
        review_helpers.END,
    ]
    logs = layout.SessionLayout(paths.state_dir(tmp_path), "run-block").logs_path
    logs.write_text("".join(json.dumps(row) + "\n" for row in rows))

    status = "passed · unmerged · open findings: 2 block, 1 warn"
    assert entry.main(["sessions", "list"]) == 0
    assert f"  {status}  " in capsys.readouterr().out
    assert entry.main(["sessions", "show", "run-block"]) == 0
    assert f"status:     {status} (finish_session)\n" in capsys.readouterr().out
    assert entry.main(["sessions", "show", "run-block", "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["status_label"] == "passed · unmerged"

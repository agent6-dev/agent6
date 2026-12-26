# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""A journal that holds the four retired events reads as one without them.

They are `decision.recorded` and `decision.unrecorded`, and `pin.refused` and
`task.request_refused`, which `directive.refused` replaced.
"""

from __future__ import annotations

import json
import pathlib
import re
from typing import Any

import pytest

from agent6 import paths
from agent6.app.review import recap
from agent6.sessions import layout
from agent6.tools import schema, sessions
from agent6.ui.cli import entry
from tests import launch_env
from tests.unit import test_queued_question_lifecycle as lifecycle

_ASK = ("ask_user", {"questions": [{"question": "Which DB?"}], "wait": False})
_SCRIPT = (_ASK, launch_env.FINISH)
# The raw log of attach --json lists what the journal holds, whatever a row's type.
_LOG_KEYS = ("log_tail", "log_count")


def _run(root: pathlib.Path, monkeypatch: pytest.MonkeyPatch, url: str) -> layout.SessionLayout:
    """Run one session that queues a question and finishes."""
    root.mkdir()
    for name in ("GIT_AUTHOR_DATE", "GIT_COMMITTER_DATE"):
        monkeypatch.setenv(name, "2026-01-01T00:00:00Z")
    repo = lifecycle._setup(root, monkeypatch)
    config = root / "cfg" / "agent6" / "config.toml"
    config.write_text(config.read_text().replace("http://127.0.0.1:1", url), encoding="utf-8")
    session = layout.SessionLayout(paths.state_dir(repo), "queued-OLD111")
    assert entry.cli_main(["run", "--session-id", session.session_id, "task"]) == 0
    return session


def _add_retired_rows(log: pathlib.Path) -> None:
    """Put the four rows between the ordinary ones, as an older agent6 wrote them."""
    rows = log.read_text(encoding="utf-8").splitlines()
    middle = len(rows) // 2
    ts = json.loads(rows[middle])["ts"]
    retired: list[dict[str, Any]] = [
        {"type": "decision.recorded", "question": "Keep the zebra?", "answer": "zebra"},
        {"type": "decision.unrecorded", "error": "zebra", "missing": 2},
        {"type": "pin.refused", "chars": 9000, "limit": 8000},
        {"type": "task.request_refused", "kind": "task", "text": "zebra", "error": "zebra"},
    ]
    rows[middle:middle] = [json.dumps({"ts": ts, **row}) for row in retired]
    log.write_text("\n".join(rows) + "\n", encoding="utf-8")


def _surfaces(
    session: layout.SessionLayout, capsys: pytest.CaptureFixture[str]
) -> dict[str, object]:
    """Read the session on each surface, without what the clock alone changes."""
    sid = session.session_id
    capsys.readouterr()
    out: dict[str, object] = {
        "read_session": sessions.read_entries(session, schema.ReadSessionInput()),
        "digest": recap.run_digest(session),
    }
    for argv in (["sessions", "show", sid], ["sessions", "transcript", sid]):
        assert entry.cli_main(argv) == 0
        out[argv[1]] = re.sub(r"\(\d+s ago\)", "", capsys.readouterr().out)
    assert entry.cli_main(["attach", sid, "--json"]) == 0
    state = json.loads(capsys.readouterr().out)
    out["attach"] = {key: value for key, value in state.items() if key not in _LOG_KEYS}
    return out


def test_each_surface_reads_the_journal_as_if_the_rows_were_absent(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    with launch_env.scripted_provider(_SCRIPT) as (url, _calls):
        session = _run(tmp_path / "one", monkeypatch, url)
    before = _surfaces(session, capsys)
    _add_retired_rows(session.logs_path)
    after = _surfaces(session, capsys)
    for surface, read in before.items():
        assert after[surface] == read, surface
    assert "zebra" not in str(after)


def test_a_resume_sends_what_it_sends_without_the_rows(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    sent: list[str] = []
    for name in ("plain", "older"):
        with launch_env.scripted_provider(_SCRIPT) as (url, calls):
            session = _run(tmp_path / name, monkeypatch, url)
            if name == "older":
                _add_retired_rows(session.logs_path)
            assert entry.cli_main(["answer", session.session_id, "pg"]) == 0
            assert entry.cli_main(["resume", session.session_id]) == 0
        text = json.dumps(calls).replace(str(session.state_dir), "STATE")
        text = text.replace(str(tmp_path / name), "ROOT")
        sent.append(re.sub(r"date=[\d-]+; ", "", text))  # midnight can fall between the two
    assert "OPERATOR ANSWERS" in sent[1] and "zebra" not in sent[1]
    assert sent[0] == sent[1]

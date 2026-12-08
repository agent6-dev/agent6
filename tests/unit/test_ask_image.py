# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""`agent6 ask --image PATH` sends the image with the question, as the web and ACP do."""

from __future__ import annotations

import json
import pathlib

import pytest

from agent6 import paths
from agent6.ui.cli import entry
from tests.unit import test_operator_images, test_run_from_session


def _asks(repo: pathlib.Path) -> list[pathlib.Path]:
    bucket = paths.state_dir(repo) / "sessions" / "asks"
    return sorted(bucket.iterdir()) if bucket.is_dir() else []


@pytest.mark.parametrize("words", ["what does this screen show?", ""])
def test_ask_sends_an_image_with_the_question(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, words: str
) -> None:
    """The ask had no way in for an image; an image alone is a whole question, as on the web."""
    repo, provider = test_run_from_session._setup(tmp_path, monkeypatch)
    provider.answer_ask = True
    shot = tmp_path / "outside-the-repo.png"
    shot.write_bytes(test_operator_images.png())

    assert entry.cli_main(["ask", "--image", str(shot), *([words] if words else [])]) == 0

    (ask,) = _asks(repo)
    log = (ask / "logs.jsonl").read_text(encoding="utf-8")
    rows = [json.loads(row) for row in log.splitlines()]
    start = next(row for row in rows if row["type"] == "session.start")
    (ref,) = start["images"]
    assert (ask / "attachments" / ref["sha256"]).read_bytes() == test_operator_images.png()
    assert start["user_task"].startswith(words)
    assert start["user_task"].endswith(f"sha256 {ref['sha256'][:12]}]")
    first = json.loads(json.dumps(provider.messages[0]))[0]["content"]
    assert [block["type"] for block in first] == ["text", "image"]


def test_ask_refuses_an_image_it_cannot_send_and_keeps_nothing(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    repo, provider = test_run_from_session._setup(tmp_path, monkeypatch)
    notes = tmp_path / "notes.txt"
    notes.write_text("not an image\n", encoding="utf-8")

    assert entry.cli_main(["ask", "--image", str(notes), "what is this?"]) == 2

    assert f"{notes} is not a static PNG" in capsys.readouterr().err
    assert provider.messages == []
    assert _asks(repo) == []


def test_an_ask_that_does_not_start_keeps_no_image(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """The image is stored before the ask starts; a refusal after that removes it."""
    repo, provider = test_run_from_session._setup(tmp_path, monkeypatch)
    shot = tmp_path / "shot.png"
    shot.write_bytes(test_operator_images.png())

    assert entry.cli_main(["ask", "--image", str(shot), "/btw what is this?"]) == 2

    assert "/btw is a composer command" in capsys.readouterr().err
    assert provider.messages == []
    assert _asks(repo) == []

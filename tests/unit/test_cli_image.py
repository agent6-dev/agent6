# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""`--image PATH` on `ask`, `run` and `plan` sends the image with the message, as the web does."""

from __future__ import annotations

import json
import pathlib
import threading

import pytest

from agent6 import paths
from agent6.sessions import id
from agent6.ui.cli import entry, run
from tests.unit import test_operator_images, test_run_from_session

_BUCKETS = {"ask": "asks", "run": "runs", "plan": "plans"}


def _sessions(repo: pathlib.Path, command: str) -> list[pathlib.Path]:
    bucket = paths.state_dir(repo) / "sessions" / _BUCKETS[command]
    return sorted(bucket.iterdir()) if bucket.is_dir() else []


@pytest.mark.parametrize(
    ("command", "words"),
    [
        ("ask", "what does this screen show?"),
        ("ask", ""),
        ("run", "fix the layout this screen shows"),
        ("plan", "plan a fix for the layout this screen shows"),
    ],
)
def test_an_image_goes_with_the_message(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, command: str, words: str
) -> None:
    """The CLI had no way in for an image; an image alone is a whole question, as on the web."""
    repo, provider = test_run_from_session._setup(tmp_path, monkeypatch)
    provider.answer_ask = command == "ask"
    shot = tmp_path / "outside-the-repo.png"
    shot.write_bytes(test_operator_images.png())

    entry.cli_main([command, "--image", str(shot), *([words] if words else [])])

    (session,) = _sessions(repo, command)
    log = (session / "logs.jsonl").read_text(encoding="utf-8")
    rows = [json.loads(row) for row in log.splitlines()]
    start = next(row for row in rows if row["type"] == "session.start")
    (ref,) = start["images"]
    assert (session / "attachments" / ref["sha256"]).read_bytes() == test_operator_images.png()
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
    assert _sessions(repo, "ask") == []


@pytest.mark.parametrize(
    ("argv", "reason"),
    [
        (["ask", "/btw what is this?"], "/btw is a composer command"),
        (["run", "/pin keep it short"], "/pin is a composer command"),
        (["run", "/review HEAD"], "a slash command takes no image"),
        (["run"], "--image needs a task to send the image with"),
        (["run", "--parallel", "2", "fix it"], "--parallel cannot combine with --image"),
        (
            ["run", "--session-id", "taken-AAA111", "fix it"],
            "--session-id 'taken-AAA111' already names a session",
        ),
    ],
    ids=["refused-ask", "refused-run", "directive", "run-without-task", "parallel", "taken-id"],
)
def test_a_session_that_does_not_start_keeps_no_image(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    argv: list[str],
    reason: str,
) -> None:
    """The image is stored before the session starts; a refusal leaves nothing behind."""
    repo, provider = test_run_from_session._setup(tmp_path, monkeypatch)
    test_run_from_session._seed_source(repo, "runs", "taken-AAA111")
    shot = tmp_path / "shot.png"
    shot.write_bytes(test_operator_images.png())

    assert entry.cli_main([argv[0], "--image", str(shot), *argv[1:]]) == 2

    assert reason in capsys.readouterr().err
    assert provider.messages == []
    assert _sessions(repo, "ask") == []
    assert [session.name for session in _sessions(repo, "run")] == ["taken-AAA111"]
    assert not (_sessions(repo, "run")[0] / "attachments").exists()


def test_two_launches_cannot_store_images_under_one_session_id(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Both launches found the id free and wrote one folder; one record replaced the other."""
    test_run_from_session._setup(tmp_path, monkeypatch)
    barrier = threading.Barrier(2, timeout=30)
    checked = id.session_id_bucket

    def both_check_first(state: pathlib.Path, session_id: str) -> str | None:
        found = checked(state, session_id)
        barrier.wait()
        return found

    monkeypatch.setattr(id, "session_id_bucket", both_check_first)
    results: dict[int, tuple[pathlib.Path, str] | None] = {}

    def launch(shade: int) -> None:
        shot = tmp_path / f"shot-{shade}.png"
        shot.write_bytes(test_operator_images.png(shade))
        results[shade] = run._attach_images("run", "same-AAA111", f"task {shade}", [shot])

    launches = [threading.Thread(target=launch, args=(shade,)) for shade in (0, 200)]
    for thread in launches:
        thread.start()
    for thread in launches:
        thread.join(timeout=60)

    (won,) = [result for result in results.values() if result is not None]
    session, _text = won
    assert len(list((session / "attachments").iterdir())) == 1

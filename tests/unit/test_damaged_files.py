# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""A damaged saved file is named with its field, and in no text of the validation library."""

from __future__ import annotations

import json
import os
import pathlib
from collections.abc import Callable

import pytest

from agent6 import errors, pack, pack_manifest, paths, review_records
from agent6.app import environment_lease
from agent6.app.review import actions as review_actions
from agent6.harness import loop_conversation, loop_resume, loop_snapshot
from agent6.harness.review import history
from agent6.machine import journal as machine_journal
from agent6.sessions import (
    completion,
    event_log,
    ipc,
    ipc_requests,
    layout,
    manifest,
    process,
    retention,
)
from agent6.ui.cli import entry
from agent6.viewmodel import review
from agent6.viewmodel.session import log as session_log
from agent6.viewmodel.session import status as session_status
from tests import review_helpers
from tests.unit import test_harness, test_machine_cli

_LEAKS = ("validation error", "input_value=", "errors.pydantic.dev", "[type=", "Value error")
_TABLE = "expected a table of keys and values"
_BEGIN = '{"type":"machine.begin","ts":"t","machine":"tiny","version":1}\n'
_STEP = '{"type":"step","ts":"t","seq":"one","state":"a","label":"b","goto":"c","fact":{}}\n'


def _end_of(root: pathlib.Path) -> object:
    return machine_journal.MachineJournal(root).end_event()


def _events_of(root: pathlib.Path) -> object:
    return machine_journal.MachineJournal(root).read()


def _wait_of(root: pathlib.Path) -> object:
    return machine_journal.MachineJournal(root).read_pending_wait()


def _snapshot_of(root: pathlib.Path) -> object:
    return loop_snapshot.load_session_snapshot(root / "loop_state.json")


def _lease_of(root: pathlib.Path) -> object:
    return environment_lease.read_lease(root, "key")


def _metric_of(root: pathlib.Path) -> object:
    return session_log.read_metric(root / "logs.jsonl")


def _panels_of(root: pathlib.Path) -> object:
    return history.load_panels(root / "logs.jsonl")


@pytest.mark.parametrize(
    ("name", "content", "read", "error", "said"),
    [
        pytest.param(
            "manifest.json",
            '{"models": 5, "base_sha": 5}',
            manifest.read_manifest,
            manifest.ManifestError,
            "base_sha: Input should be a valid string; models: " + _TABLE,
            id="manifest",
        ),
        pytest.param(
            "completion.json",
            '{"text": "t", "stop_reason": "s", "output_tokens": -1, "calls": 1, "later": 1}',
            completion.read_completion,
            completion.CompletionError,
            "malformed completion record {path}: output_tokens: Input should be greater than or"
            " equal to 0; later: unknown key",
            id="completion",
        ),
        pytest.param(
            "completion.json",
            '{"text',
            completion.read_completion,
            completion.CompletionError,
            "malformed completion record {path}: Unterminated string starting at: line 1 column 2"
            " (char 1)",
            id="completion-no-json",
        ),
        pytest.param(
            "logs.jsonl",
            '{"type": "review.panel", "target": 5}\n',
            _panels_of,
            history.ReviewHistoryError,
            "cannot read review evidence at {path}: ",
            id="review-history",
        ),
        pytest.param(
            "stop.request",
            '{"execution": "e", "later": 1}',
            ipc.read_stop_request,
            ipc.DamagedStopError,
            "{path}: later: unknown key",
            id="stop",
        ),
        pytest.param(
            "background-stop.request",
            '{"execution": "", "ids": []}',
            ipc.read_background_stops,
            ipc.StopError,
            "{path}: execution: String should have at least 1 character",
            id="background-stop",
        ),
        pytest.param(
            "pruned.json",
            '{"pruned_at": "2026-01-01T00:00:00Z", "counts": [], "last_transcript_seq": 0}',
            retention.read_pruned,
            retention.RetentionError,
            f"cannot read prune receipt {{path}}: counts: {_TABLE}",
            id="prune-receipt",
        ),
        pytest.param(
            "environments/key.json",
            '{"key": "key", "selector": [], "owner": 5}',
            _lease_of,
            environment_lease.LeaseError,
            f"malformed environment lease {{path}}: owner: {_TABLE}",
            id="environment-lease",
        ),
        pytest.param(
            "journal.jsonl",
            _BEGIN + _STEP + _BEGIN,
            _events_of,
            machine_journal.JournalError,
            "corrupt journal line 2 in {path}: step.seq: Input should be a valid integer, unable"
            " to parse string as an integer; step.fact: ",
            id="journal-line",
        ),
        pytest.param(
            "journal.jsonl",
            _BEGIN + _BEGIN.replace("1}", '1,"later":1}'),
            _end_of,
            machine_journal.JournalError,
            "corrupt journal tail in {path}: machine.begin.later: unknown key",
            id="journal-tail",
        ),
        pytest.param(
            "wait.json",
            '{"state": "nap", "seq": -1}',
            _wait_of,
            machine_journal.JournalError,
            "corrupt pending wait {path}: seq: Input should be greater than or equal to 0\n"
            "  delete it to re-arm the wait from the machine's own state: rm {path}",
            id="pending-wait",
        ),
        pytest.param(
            "loop_state.json",
            json.dumps({"version": loop_snapshot.SNAPSHOT_VERSION, "messages": [], "later": 1}),
            _snapshot_of,
            ValueError,
            "malformed run-state snapshot at {path}: system: Field required; ",
            id="snapshot",
        ),
        pytest.param(
            "logs.jsonl",
            '{"type": "metric.set", "revision": 1, "spec": 5}\n',
            _metric_of,
            ValueError,
            "malformed metric.set in {path}: spec: Input should be a valid string",
            id="metric",
        ),
        pytest.param(
            ".agent6/pack.json",
            '{"version": 1, "packed_at": "2026-01-01T00:00:00Z", "origin": 5, "files": {}}',
            pack_manifest.read,
            errors.PackError,
            f"{{path}}: origin: {_TABLE}",
            id="pack",
        ),
    ],
)
def test_a_damaged_file_is_named_with_its_field(
    tmp_path: pathlib.Path,
    name: str,
    content: str,
    read: Callable[[pathlib.Path], object],
    error: type[Exception],
    said: str,
) -> None:
    """Each message ended with the library's report: a class name, the input and a link."""
    path = tmp_path / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")
    with pytest.raises(error) as caught:
        read(tmp_path)
    text, whole = str(caught.value), said.format(path=path)
    assert text.startswith(whole) if whole.endswith(" ") else text == whole
    assert not [leak for leak in _LEAKS if leak in text]


@pytest.mark.parametrize(
    ("name", "read"),
    [
        ("stop.request", ipc.read_stop_request),
        ("background-stop.request", ipc.read_background_stops),
        ("pruned.json", retention.read_pruned),
    ],
)
def test_a_file_that_cannot_be_read_keeps_the_systems_words(
    tmp_path: pathlib.Path, name: str, read: Callable[[pathlib.Path], object]
) -> None:
    (tmp_path / name).mkdir()
    with pytest.raises((ipc.StopError, retention.RetentionError)) as caught:
        read(tmp_path)
    assert str(caught.value).endswith(f": [Errno 21] Is a directory: '{tmp_path / name}'")


def test_a_background_stop_with_a_bad_id_is_named_with_its_field(tmp_path: pathlib.Path) -> None:
    process.write_worker_pid(tmp_path, os.getpid(), "execution")
    with pytest.raises(ipc.StopError) as caught:
        ipc.request_background_stop(tmp_path, "no id")
    text = str(caught.value)
    assert text.startswith(f"{tmp_path / 'background-stop.request'}: ids.")
    assert not [leak for leak in _LEAKS if leak in text]


def test_the_pack_base_is_named_by_its_field(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    base = paths.state_dir(tmp_path) / "pack-base.json"
    base.parent.mkdir(parents=True, exist_ok=True)
    base.write_text('{"config/config.toml": 5}', encoding="utf-8")
    with pytest.raises(errors.PackError) as caught:
        pack.pack(tmp_path)
    assert str(caught.value) == (
        f"pack {tmp_path / '.agent6'}: config/config.toml: Input should be a valid string"
    )


def test_an_in_flight_turn_record_is_named_by_its_field(tmp_path: pathlib.Path) -> None:
    """The validation error came out whole, and its first line named the class alone."""
    path = tmp_path / loop_snapshot.TURN_IN_FLIGHT_NAME
    path.write_text('{"turn": "five", "assistant": []}', encoding="utf-8")
    with pytest.raises(ValueError) as caught:
        loop_snapshot.read_turn_marker(path)
    assert str(caught.value) == (
        "turn: Input should be a valid integer, unable to parse string as an integer"
    )


@pytest.mark.parametrize(
    ("damage", "said"),
    [
        (
            [{"type": "text", "text": "T", "outputs": [{"bogus": 1}]}],
            "message 0 block 0: sha256: Field required; path: Field required; part: Field"
            " required; unit: Field required; total: Field required; complete: Field required;"
            " bogus: unknown key",
        ),
        (
            [
                {"type": "text", "text": "T"},
                {"type": "image", "source": {"payload_omitted": True, "media_type": "image/png"}},
            ],
            "message 0 block 1: byte_size: Input should be a valid integer; sha256: Input should"
            " be a valid string",
        ),
    ],
    ids=["output", "image"],
)
def test_resume_names_the_field_of_a_damaged_conversation(
    tmp_path: pathlib.Path, damage: list[dict[str, object]], said: str
) -> None:
    """A saved output came out as the library's report of it, seven errors on 22 lines."""
    path = tmp_path / "loop_state.json"
    wf = test_harness._wf(resume_state_path=path)
    conv = loop_conversation.Conversation()
    conv.notice("T", origin="operator")
    state = test_harness._state()
    loop_resume.save_resume_snapshot(wf, state, conv.to_wire(snapshot=True), next_turn=1)
    saved = json.loads(path.read_text(encoding="utf-8"))
    saved["messages"][0]["content"] = damage
    path.write_text(json.dumps(saved), encoding="utf-8")
    with pytest.raises(loop_snapshot.ResumeError) as caught:
        wf.resume()
    assert str(caught.value) == (
        f"failed to load resume snapshot from {path}: malformed conversation: {said}"
    )
    # The readers that gather a checkpoint's files skip such an entry.
    assert loop_conversation.referenced_outputs(saved["messages"]) == ()
    assert loop_conversation.referenced_images(saved["messages"]) == ()


def _refusal(capsys: pytest.CaptureFixture[str], code: int, *argv: str) -> str:
    """Run a command that meets the damaged file and return its standard error."""
    assert entry.cli_main(list(argv)) == code
    err = capsys.readouterr().err
    assert not [leak for leak in _LEAKS if leak in err], err
    return err


@pytest.fixture
def session(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> tuple[layout.SessionLayout, dict[str, object]]:
    """Return a session with one recorded panel, and the panel's row."""
    monkeypatch.chdir(tmp_path)
    saved = review_helpers.reviewed_session(tmp_path)
    return saved, json.loads(saved.logs_path.read_text(encoding="utf-8"))


def test_sessions_show_names_the_field_of_a_damaged_manifest(
    session: tuple[layout.SessionLayout, dict[str, object]], capsys: pytest.CaptureFixture[str]
) -> None:
    saved, _ = session
    (saved.session_dir / "manifest.json").write_text('{"models": {"driver": 5}}')
    entry.cli_main(["sessions", "show", saved.session_id])
    shown = "".join(capsys.readouterr())
    named = f"status:     unreadable · models.driver: {_TABLE} · open findings: 2 block\n"
    assert named in shown, shown
    assert not [leak for leak in _LEAKS if leak in shown]


def test_resume_and_the_status_line_name_the_field_of_a_damaged_stop_request(
    session: tuple[layout.SessionLayout, dict[str, object]], capsys: pytest.CaptureFixture[str]
) -> None:
    """The status read `stop.request unreadable: 1 validation error for StopRequest`."""
    saved, _ = session
    (saved.session_dir / "manifest.json").write_text('{"mode": "run", "user_task": "t"}')
    path = saved.session_dir / "stop.request"
    path.write_text('{"execution": 5}')
    assert _refusal(capsys, 2, "resume", saved.session_id) == (
        f"ERROR: {path}: execution: Input should be a valid string\nRemove the file, then resume.\n"
    )
    process.write_worker_pid(saved.session_dir, os.getpid(), "execution")
    facts = session_log.scan_session_log(saved.logs_path).status_facts()
    _, reason = session_status.status_for_session_dir(saved.session_dir, facts)
    assert reason == "stop.request unreadable: execution: Input should be a valid string"


def test_sessions_findings_names_the_unknown_key_of_a_panel(
    session: tuple[layout.SessionLayout, dict[str, object]], capsys: pytest.CaptureFixture[str]
) -> None:
    saved, panel = session
    saved.logs_path.write_text(json.dumps(panel | {"later": 1}) + "\n", encoding="utf-8")
    assert _refusal(capsys, 2, "sessions", "findings", saved.session_id) == (
        "ERROR: cannot read review evidence: later: unknown key\n"
    )
    with pytest.raises(history.ReviewHistoryError) as caught:
        history.load_panels(saved.logs_path)
    assert str(caught.value) == (
        f"cannot read review evidence at {saved.logs_path}: later: unknown key"
    )


def test_machine_status_names_the_field_of_a_damaged_journal_line(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.chdir(tmp_path)
    machine = tmp_path / "tiny.asm.toml"
    machine.write_text(test_machine_cli.TINY, encoding="utf-8")
    assert entry.cli_main(["machine", "run", str(machine)]) == 0
    capsys.readouterr()
    path = paths.state_dir(tmp_path) / "machines" / "tiny" / "journal.jsonl"
    path.write_text(_BEGIN.replace(":1}", ':"x"}') + _BEGIN, encoding="utf-8")
    err = _refusal(capsys, 1, "machine", "status", "tiny")
    assert f"corrupt journal line 1 in {path}: machine.begin.version: Input should be" in err


def test_unpack_names_the_field_of_a_damaged_pack(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.chdir(tmp_path)
    path = tmp_path / ".agent6" / "pack.json"
    path.parent.mkdir()
    path.write_text('{"version": 1, "origin": 5}', encoding="utf-8")
    assert _refusal(capsys, 2, "unpack") == (
        f"ERROR: {path}: packed_at: Field required; origin: {_TABLE}; files: Field required\n"
    )


def test_a_review_row_in_the_transcript_names_its_field() -> None:
    row = {"type": "review.panel", "target": 5}
    (notice,) = review.notices(row)
    assert notice.text.startswith("Cannot read review notice: panel_id: Field required; ")
    rules = review.rules_notice({"panel_id": "p", "execution_id": "e", "target": 5})
    assert rules == f"Review rules unavailable: target: {_TABLE}; reviewers: Field required"
    assert not [leak for leak in _LEAKS if leak in f"{notice.text}{rules}"]


def test_the_journal_scan_names_the_field_of_each_damaged_row(tmp_path: pathlib.Path) -> None:
    logs = tmp_path / "logs.jsonl"
    rows = (
        {"type": "execution.settings", "execution_id": "e", "settings": 5},
        {"type": "execution.jobs", "outcome": "lost"},
        {"type": "verify.end", "duration_s": "long"},
        {"type": "execution.target", "target_id": "t", "target": 5},
    )
    logs.write_text("".join(json.dumps(row) + "\n" for row in rows) + "{\n", encoding="utf-8")
    notes = session_log.scan_session_log(logs).evidence_notes
    assert notes == (
        "journal line 1: settings: Input should be a valid tuple",
        "journal line 2: outcome: Input should be 'settled' or 'unknown'",
        "journal line 3: duration_s: Input should be a valid number, unable to parse string as a"
        " number",
        f"journal line 4: target: {_TABLE}",
        "journal line 5: Expecting property name enclosed in double quotes: line 2 column 1"
        " (char 2)",
    )


def test_a_malformed_review_action_is_refused_by_its_field(
    session: tuple[layout.SessionLayout, dict[str, object]],
) -> None:
    saved, _ = session
    action = review_records.FindingAction(request_id="r", expected_version=1, action="fix")
    with pytest.raises(review_actions.ReviewActionError) as caught:
        review_actions.act_many(saved.session_dir, ("f1", "f1"), action, source="cli")
    assert (str(caught.value), caught.value.status) == ("a finding is named twice", 422)
    ipc_requests.queue_review_action(saved.session_dir, "r", '{"finding_ids": ["f1"]}')
    review_actions.drain(event_log.EventSink(saved.logs_path), execution_id="e")
    reply = ipc_requests.read_review_reply(saved.session_dir, "r")
    assert json.loads(reply or "") == {
        "results": [],
        "error": "source: Field required; action: Field required",
        "status": 422,
    }

from __future__ import annotations

import datetime
import json
import pathlib

import pytest

from agent6 import paths
from agent6.app.session import prune as session_prune
from agent6.harness import loop_snapshot
from agent6.providers import provider_types
from agent6.sessions import layout as sessions_layout
from agent6.sessions import lock, outputs, retention
from agent6.ui.cli import entry


def _session(
    repo: pathlib.Path, name: str, *, age: int, bucket: str = "runs"
) -> sessions_layout.SessionLayout:
    layout = sessions_layout.SessionLayout(paths.state_dir(repo), name, subdir=bucket)
    layout.ensure()
    end = datetime.datetime.now(datetime.UTC) - datetime.timedelta(days=age)
    events = [
        {
            "type": "session.start",
            "ts": (end - datetime.timedelta(hours=1)).isoformat(),
            "mode": "run",
        },
        {
            "type": "session.stop",
            "ts": end.isoformat(),
            "reason": "finish_session",
            "verification": "passed",
        },
    ]
    layout.logs_path.write_text("".join(json.dumps(e) + "\n" for e in events))
    layout.manifest_path.write_text(
        json.dumps({"session_id": name, "mode": "run", "user_task": "task"})
    )
    snapshot = loop_snapshot.SessionSnapshot(
        system="system",
        messages=[{"role": "user", "content": "hello"}],
        tool_calls=0,
        next_turn=1,
        root_task_id=None,
        original_task="task",
        verify_command=(),
    )
    (layout.session_dir / "loop_state.json").write_text(snapshot.model_dump_json())
    loop_snapshot.write_checkpoint(layout.checkpoint_path(1), snapshot)
    (layout.session_dir / "receipt.json").write_text('{"kept": true}')
    (layout.graph_dir / "node.json").write_text('{"id": "0001"}')
    layout.journal_path.write_text('{"graph_version": 1}\n')
    sink = provider_types.TranscriptSink(layout.transcripts_dir, objects_dir=layout.objects_dir)
    for _ in range(2):
        sink.record(
            request_headers={},
            request_body={"messages": snapshot.messages},
            response_status=200,
            response_body={},
        )
    return layout


def test_prune_artifacts_keeps_recovery_and_records_counts_and_sequence(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Explicit age pruning deletes the stores, not recovery, graph or journal state."""
    monkeypatch.chdir(tmp_path)
    layout = _session(tmp_path, "old-run", age=10)
    outputs.store(layout.session_dir, "first")
    outputs.store(layout.session_dir, "second")
    names = ("transcripts", "checkpoints", "objects", "outputs")
    counts = {name: len(list((layout.session_dir / name).iterdir())) for name in names}
    kept = {
        p: p.read_bytes()
        for p in layout.session_dir.rglob("*")
        if p.is_file() and p.parent.name not in names
    }
    before = datetime.datetime.now(datetime.UTC)
    assert entry.main(["sessions", "prune", "--history", "--older-than", "7"]) == 0
    assert all(not (layout.session_dir / name).exists() for name in names)
    assert {p: p.read_bytes() for p in kept} == kept
    receipt = json.loads((layout.session_dir / "pruned.json").read_text())
    assert receipt["counts"] == counts
    assert receipt["last_transcript_seq"] == 2
    assert datetime.datetime.fromisoformat(receipt["pruned_at"]) >= before
    out = capsys.readouterr().out
    assert layout.session_id in out and all(f"{name}/" in out for name in names)
    assert "outputs/ (2 files)" in out
    stamp = receipt["pruned_at"]
    for args in (["transcript", layout.session_id], ["transcript"]):
        assert entry.main(["sessions", *args]) == 0
        shown = capsys.readouterr()
        assert stamp in shown.err and all(f"{name}/" in shown.err for name in names)
        assert shown.out == f"no transcripts in session {layout.session_id}.\n"
    assert entry.main(["sessions", "transcript", "--json"]) == 2
    shown = capsys.readouterr()
    assert stamp in shown.err and shown.out == ""
    assert entry.main(["fork", layout.session_id, "--at-turn", "1", "--no-run"]) == 2
    assert stamp in capsys.readouterr().err
    assert loop_snapshot.load_session_snapshot(layout.session_dir / "loop_state.json").messages
    resumed = provider_types.TranscriptSink(layout.transcripts_dir, objects_dir=layout.objects_dir)
    attempt = resumed.open(
        request_headers={}, request_body={"messages": [{"role": "user", "content": "again"}]}
    )
    assert attempt.seq == 3
    assert entry.main(["sessions", "transcript", layout.session_id, "--json", "--seq", "3"]) == 0
    captured = capsys.readouterr()
    assert stamp in captured.err and json.loads(captured.out)[0]["seq"] == 3
    assert entry.main(["sessions", "prune", "--history", "--older-than", "7"]) == 0
    assert (
        provider_types.TranscriptSink(layout.transcripts_dir, objects_dir=layout.objects_dir)
        .open(request_headers={}, request_body={})
        .seq
        == 4
    )


def test_prune_notice_names_only_the_stores_in_the_receipt(tmp_path: pathlib.Path) -> None:
    """An old receipt must not claim that pruning removed saved outputs."""
    receipt = {
        "pruned_at": "2026-01-01T00:00:00Z",
        "counts": {"transcripts": 1, "checkpoints": 1, "objects": 2},
        "last_transcript_seq": 1,
    }
    (tmp_path / "pruned.json").write_text(json.dumps(receipt))
    record = retention.read_pruned(tmp_path)
    assert record is not None
    notice = record.notice("old-run")
    assert "outputs" not in notice
    assert all(f"{name}/" in notice for name in record.counts)


def test_prune_uses_last_execution_end_across_buckets_and_respects_writer_lock(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A recent resume, unfinished execution or held worker lock protects old artifacts."""
    monkeypatch.chdir(tmp_path)
    old = _session(tmp_path, "old-ask", age=10, bucket="asks")
    recent = _session(tmp_path, "recent-run", age=1)
    resumed = _session(tmp_path, "resumed-run", age=10)
    active = _session(tmp_path, "active-run", age=10)
    held = _session(tmp_path, "held-run", age=10)
    for layout in (resumed, active):
        with layout.logs_path.open("a") as log:
            log.write(
                json.dumps(
                    {
                        "type": "session.resume",
                        "ts": datetime.datetime.now(datetime.UTC).isoformat(),
                    }
                )
                + "\n"
            )
    with resumed.logs_path.open("a") as log:
        log.write(
            json.dumps(
                {"type": "session.stop", "ts": datetime.datetime.now(datetime.UTC).isoformat()}
            )
            + "\n"
        )
    fd = lock.acquire_single_writer(held.session_dir)
    assert fd is not None
    try:
        assert entry.main(["sessions", "prune", "--history", "--older-than", "7"]) == 0
    finally:
        lock.release_single_writer(fd)
    assert not old.transcripts_dir.exists()
    for layout in (recent, resumed, active, held):
        assert layout.transcripts_dir.is_dir()
        assert not (layout.session_dir / "pruned.json").exists()


def _nothing(age: str) -> str:
    return (
        f"[agent6] nothing to prune: no session that ended more than {age} ago holds"
        " transcripts, checkpoints, objects or outputs.\n"
    )


@pytest.mark.parametrize(
    ("ages", "older_than", "said"),
    [
        ((), "7", _nothing("7 days")),
        ((), "1", _nothing("1 day")),
        ((3, 6), "7", _nothing("7 days")),
    ],
    ids=["no session", "one day", "too young"],
)
def test_history_pruning_says_that_nothing_is_old_enough(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    ages: tuple[int, ...],
    older_than: str,
    said: str,
) -> None:
    """It printed nothing, so nobody could tell a prune with no work from one that did not run."""
    monkeypatch.chdir(tmp_path)
    for age in ages:
        _session(tmp_path, f"run-{age}", age=age)
    assert entry.main(["sessions", "prune", "--history", "--older-than", older_than]) == 0
    assert capsys.readouterr() == (said, "")


def test_history_pruning_does_not_deny_an_old_session_with_stores(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Such a session is pruned, fails or is kept, and the prune says which; it kept in silence."""
    monkeypatch.chdir(tmp_path)
    prune = ["sessions", "prune", "--history", "--older-than", "7"]
    damaged = _session(tmp_path, "damaged-run", age=10)
    with damaged.logs_path.open("a") as log:
        log.write("{not json\n")
    kept = (
        "[agent6] damaged-run: kept: journal line 3: Expecting property name enclosed in double"
        " quotes: line 1 column 2 (char 1)\n"
    )
    assert entry.main(prune) == 0
    assert capsys.readouterr() == (kept, "")
    assert damaged.transcripts_dir.is_dir()

    _session(tmp_path, "old-run", age=10)
    with monkeypatch.context() as patch:
        patch.setattr(session_prune.shutil, "rmtree", _refuse)
        assert entry.main(prune) == 2
    assert capsys.readouterr() == (kept, "ERROR: could not prune old-run: read-only\n")

    assert entry.main(prune) == 0
    out = capsys.readouterr().out
    assert out.startswith(f"{kept}[agent6] old-run: removed ") and out.count("\n") == 2
    assert damaged.transcripts_dir.is_dir()


def _refuse(_path: pathlib.Path) -> None:
    raise OSError("read-only")


def test_prune_rejects_negative_age(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A negative age cannot turn a retention request into deletion of every finished run."""
    monkeypatch.chdir(tmp_path)
    layout = _session(tmp_path, "recent-run", age=1)
    assert entry.main(["sessions", "prune", "--history", "--older-than", "-1"]) == 2
    assert layout.transcripts_dir.is_dir()


@pytest.mark.parametrize(
    ("argv", "said"),
    [
        (["--older-than", "7"], "add --history"),
        (["--history"], "--history needs --older-than DAYS"),
        (
            ["--history", "--older-than", "7", "--delete-squashed"],
            "does not combine with --history",
        ),
    ],
)
def test_history_pruning_needs_both_flags_and_no_git_flag(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    argv: list[str],
    said: str,
) -> None:
    """A bare `--older-than` once switched prune from git cleanup to deleting history."""
    monkeypatch.chdir(tmp_path)
    layout = _session(tmp_path, "old-run", age=10)
    assert entry.main(["sessions", "prune", *argv]) == 2
    assert said in capsys.readouterr().err
    assert layout.transcripts_dir.is_dir()

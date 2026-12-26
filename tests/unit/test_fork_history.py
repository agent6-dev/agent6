# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""The rows of a fork's sources, up to where each fork left its source."""

from __future__ import annotations

import json
import pathlib
from typing import Any

from agent6.sessions import manifest
from agent6.viewmodel import fork_history


def _row(text: str) -> dict[str, Any]:
    return {"type": "steer.injected", "text": text}


def _session(
    bucket: pathlib.Path,
    name: str,
    *texts: str,
    source: str | None = None,
    held: list[str] | None = None,
) -> pathlib.Path:
    """Write a session whose journal has a row per text; a fork holds the rows of its source."""
    session_dir = bucket / name
    session_dir.mkdir(parents=True)
    (session_dir / "logs.jsonl").write_bytes(_lines(texts))
    record = manifest.SessionManifest(
        session_id=name,
        mode="run",
        forked_from_session_id=source,
        forked_from_journal_size=None if held is None else len(_lines(held)),
    )
    (session_dir / manifest.MANIFEST_NAME).write_text(record.model_dump_json(), encoding="utf-8")
    return session_dir


def _lines(texts: tuple[str, ...] | list[str]) -> bytes:
    rows = (json.dumps(_row(text), ensure_ascii=False) + "\n" for text in texts)
    return "".join(rows).encode()


def _read(session_dir: pathlib.Path) -> list[tuple[str, list[str]]]:
    """Return each source's name with the texts of its rows."""
    sources = fork_history.source_rows(session_dir)
    return [(s.session_dir.name, [str(row["text"]) for row in s.rows]) for s in sources]


def test_a_session_that_is_no_fork_has_no_source_rows(tmp_path: pathlib.Path) -> None:
    assert _read(_session(tmp_path, "alone", "task")) == []
    (tmp_path / "bare").mkdir()
    assert _read(tmp_path / "bare") == []  # no manifest


def test_a_fork_holds_its_source_up_to_the_fork_and_nothing_after(tmp_path: pathlib.Path) -> None:
    """The source went on after the fork; its later rows are not in the fork's conversation."""
    source = _session(tmp_path, "source", "tâsk", "one", "later")
    fork = _session(tmp_path, "fork", "own", source="source", held=["tâsk", "one"])
    assert _read(fork) == [("source", ["tâsk", "one"])]
    with (source / "logs.jsonl").open("ab") as logs:
        logs.write(_lines(["much later"]))
    assert _read(fork) == [("source", ["tâsk", "one"])]


def test_a_fork_of_a_fork_holds_each_source_oldest_first(tmp_path: pathlib.Path) -> None:
    _session(tmp_path, "first", "task", "one", "not in second")
    _session(tmp_path, "second", "two", "not in third", source="first", held=["task", "one"])
    third = _session(tmp_path, "third", "own", source="second", held=["two"])
    assert _read(third) == [("first", ["task", "one"]), ("second", ["two"])]


def test_a_fork_from_a_forks_seed_holds_the_rows_before_that_fork(tmp_path: pathlib.Path) -> None:
    """Nothing the forked fork did itself is in the seed it started from."""
    _session(tmp_path, "first", "task", "one")
    _session(tmp_path, "second", "two", source="first", held=["task"])
    third = _session(tmp_path, "third", source="second", held=[])
    assert _read(third) == [("first", ["task"]), ("second", [])]


def test_an_unknown_size_ends_the_history(tmp_path: pathlib.Path) -> None:
    """What was read until then stands: the source's own fork says nothing of the first one."""
    _session(tmp_path, "first", "task")
    second = _session(tmp_path, "second", "two", source="first")
    third = _session(tmp_path, "third", source="second", held=["two"])
    assert _read(second) == []
    assert _read(third) == [("second", ["two"])]


def test_a_removed_source_ends_the_history(tmp_path: pathlib.Path) -> None:
    _session(tmp_path, "second", "two", source="gone", held=["task"])
    third = _session(tmp_path, "third", source="second", held=["two"])
    assert _read(tmp_path / "second") == []
    assert _read(third) == [("second", ["two"])]


def test_a_lineage_that_cycles_ends_at_the_first_session_seen_again(
    tmp_path: pathlib.Path,
) -> None:
    first = _session(tmp_path, "first", "one", source="second", held=["two"])
    _session(tmp_path, "second", "two", source="first", held=["one"])
    own = _session(tmp_path, "own", "loop", source="own", held=["loop"])
    assert _read(first) == [("second", ["two"])]
    assert _read(own) == []

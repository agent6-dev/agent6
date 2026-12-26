"""The long-horizon benchmark takes its metrics from the journal a run writes."""

from __future__ import annotations

import pathlib

from bench.longhorizon import run

from agent6.sessions import event_log, journal_context, layout


def test_a_session_counts_its_dropped_results(tmp_path: pathlib.Path) -> None:
    """The total read a field that the event does not hold, so it was 0 for every session."""
    session = layout.SessionLayout(tmp_path / "agent6" / "repo", "s1")
    session.ensure()
    event_log.EventSink(session.logs_path).emit(
        journal_context.CompactDropped(count=3, calls=("read_file a.py",))
    )
    metrics = run._extract_metrics(tmp_path, "s1", traps=())
    assert (metrics["drop_events"], metrics["drops_total"]) == (1, 3)

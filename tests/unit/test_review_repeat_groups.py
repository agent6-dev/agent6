"""Keep one panel's repeat decision out of the next review."""

from __future__ import annotations

import dataclasses
import json
from unittest import mock

import pytest

from agent6 import review_records
from agent6.harness.review import repeats
from tests import review_env


def observation(
    fid: str, title: str, index: int, path: str = "retry.py"
) -> review_records.FindingObservation:
    return review_records.FindingObservation(
        fid,
        "p",
        review_records.Finding(
            severity="block",
            title=title,
            location=review_records.ReviewLocation(path=path, side="head"),
        ),
        (index,),
    )


_LOOP = observation("loop", "the retry loop never stops", 0)
_LOCK = observation("lock", "the retry sleeps while it holds the lock", 1)


def _merge(
    answer: str,
    observations: tuple[review_records.FindingObservation, ...],
    stop_reason: str = "end_turn",
) -> review_records.RepeatMerge:
    provider = mock.MagicMock()
    provider.call.return_value.text = answer
    provider.call.return_value.stop_reason = stop_reason
    result = repeats.merge(review_env.ResponseAdapter(provider), observations)
    provider.call.assert_called_once()
    args = provider.call.call_args.kwargs
    assert args["tools"] is None
    rows = json.loads(args["messages"][0]["content"])
    assert [row["id"] for row in rows] == [o.finding_id for o in observations]
    for row in rows:
        assert set(row) == {"id", "severity", "title", "detail", "location", "suggestion"}
    return result


@pytest.mark.parametrize(
    ("stop_reason", "skipped"),
    [
        ("length", "the reviewer's reply ended on the output cap"),
        (
            "model_context_window_exceeded",
            "the reviewer's reply ended at the end of the context window",
        ),
    ],
)
def test_a_cut_repeat_list_merges_nothing(stop_reason: str, skipped: str) -> None:
    """A list that closes before the cut was used as the whole answer."""
    result = _merge('[{"id":"lock","repeat_of":"loop"}]', (_LOOP, _LOCK), stop_reason)
    assert (result.skipped, result.groups) == (skipped, ())


def test_repeat_count_counts_reviewers_not_reports() -> None:
    result = _merge(
        '[{"id":"lock","repeat_of":"loop"}]',
        (_LOOP, _LOCK, dataclasses.replace(_LOCK, finding_id="another")),
    )
    assert [(g.kept, g.folded, g.reviewer_count) for g in result.groups] == [
        ("loop", ("lock",), 2),
        ("another", (), 1),
    ]


@pytest.mark.parametrize(
    "answer",
    [
        "not JSON",
        '[{"id":"unknown","repeat_of":"lock"}]',
        '[{"id":"lock","repeat_of":"loop"},{"id":"loop","repeat_of":"lock"}]',
        '[{"id":"lock","repeat_of":"loop"}]',
        '[{"id":"loop","repeat_of":"loop"}]',
        '[{"id":"loop","repeat_of":"lock","extra":2}]',
    ],
)
def test_invalid_repeat_answer_skips_the_whole_merge(answer: str) -> None:
    result = _merge(answer, (_LOOP, observation("lock", "lock held", 1, "other.py")))
    assert result.skipped and not result.groups

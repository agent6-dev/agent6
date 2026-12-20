"""Capped tool results report the byte limit and a prefix in well-formed JSON."""

from __future__ import annotations

import json

import pytest

from agent6.harness.compaction import elision as compaction_elision


def test_small_payload_passes_through_unchanged() -> None:
    payload = json.dumps({"content": "hello", "size": 5})
    assert compaction_elision.cap_tool_result(payload, tool_name="read_file") == payload


def test_payload_at_cap_passes_through_unchanged() -> None:
    payload = "x" * compaction_elision.TOOL_RESULT_CAP_BYTES
    assert compaction_elision.cap_tool_result(payload, tool_name="read_file") == payload


@pytest.mark.parametrize(
    ("tool_name", "guidance"),
    [
        (
            "read_file",
            "The result exceeded 2000 bytes. For text, `start_line` and `limit` select lines.",
        ),
        ("run_command", "The result exceeded 2000 bytes."),
        ("run_verify_command", "The result exceeded 2000 bytes."),
        ("some_new_tool", "The result exceeded 2000 bytes."),
    ],
)
def test_truncation_reports_the_byte_limit_and_counts_characters(
    tool_name: str, guidance: str
) -> None:
    """Only read_file describes line selection. The cap applies to the entire UTF-8 envelope."""
    raw = json.dumps({"content": "界" * 1_200}, ensure_ascii=False)
    assert len(raw) < 2_000 < len(raw.encode())
    capped = compaction_elision.cap_tool_result(raw, tool_name=tool_name, cap=2_000)
    assert len(capped.encode()) <= 2_000
    parsed = json.loads(capped)
    assert parsed["_tool_result_truncated"] is True
    assert parsed["tool"] == tool_name
    assert parsed["total_chars"] == len(raw)
    assert 0 < parsed["shown_chars"] == len(parsed["head"]) < len(raw)
    assert raw.startswith(parsed["head"])
    assert parsed["guidance"] == guidance


def test_cap_total_envelope_size_stays_under_cap() -> None:
    """The envelope respects the cap, with the head sized by encoded length.

    json.dumps re-escapes quotes and backslashes, so a raw-char budget overshot the cap on
    escape-heavy content (118k chars emitted against the 60k cap).
    """
    for big in (
        "C" * (compaction_elision.TOOL_RESULT_CAP_BYTES * 5),  # no escaping: raw == encoded
        '"\\' * (compaction_elision.TOOL_RESULT_CAP_BYTES * 2),  # every char doubles when encoded
        ('He said "use \\n"\n' * 20_000),  # mixed quotes/backslashes/newlines
    ):
        capped = compaction_elision.cap_tool_result(big, tool_name="grep")
        assert len(capped.encode()) <= compaction_elision.TOOL_RESULT_CAP_BYTES
        parsed = json.loads(capped)  # still a well-formed envelope
        assert parsed["_tool_result_truncated"] is True
        assert parsed["total_chars"] == len(big)
        # A useful amount of head survives; big.startswith proves it is a
        # clean prefix, not a mid-escape cut.
        assert parsed["shown_chars"] > compaction_elision.TOOL_RESULT_CAP_BYTES // 4
        assert big.startswith(parsed["head"])


def test_the_cap_is_a_parameter() -> None:
    """A provider with a tighter window gets a tighter bound through the same envelope."""
    content = json.dumps({"content": "x" * 3_000})
    assert compaction_elision.cap_tool_result(content, tool_name="read_file") == content
    capped = compaction_elision.cap_tool_result(content, tool_name="read_file", cap=2_000)
    assert len(capped) <= 2_000 and json.loads(capped) != json.loads(content)


def test_the_cap_is_a_byte_budget() -> None:
    """The cap measures bytes, not characters.

    A 45,000-character CJK result passed at 135,000 bytes and hit Claude Code's 50,000-byte
    persistence threshold as a fatal provider error.
    """
    wide = "\u6f22" * 45_000
    capped = compaction_elision.cap_tool_result(wide, tool_name="read_file", cap=49_000)
    assert len(capped.encode()) <= 49_000
    parsed = json.loads(capped)
    assert parsed["_tool_result_truncated"] is True
    assert parsed["total_chars"] == 45_000 and 0 < parsed["shown_chars"] < 45_000

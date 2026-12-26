# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""Tier-1 gist elision decays large reads to distilled gists before the bare marker.

Hot and small reads are never gisted, and continued pressure demotes gists so the byte bound still
holds.
"""

from __future__ import annotations

import dataclasses
import json
from typing import Any

import pytest

from agent6.harness import loop_conversation, result_fit
from agent6.harness.compaction import elision as compaction_elision
from agent6.harness.compaction import rules as compaction_rules
from agent6.tools import results


def _add_call(
    conv: loop_conversation.Conversation, name: str, tool_input: dict[str, Any], content: str
) -> None:
    """One (assistant tool_use, result) exchange."""
    message = conv.assistant(
        [{"type": "tool_use", "id": f"t{len(conv)}", "name": name, "input": tool_input}]
    )
    conv.results(
        [
            loop_conversation.ToolResultItem(
                tool_use_id=message.tool_uses[0].id, content=content, for_call=message.tool_uses[0]
            )
        ]
    )


def _add_read(conv: loop_conversation.Conversation, path: str, text: str) -> None:
    """A read_file exchange whose result carries the real JSON envelope."""
    _add_call(conv, "read_file", {"path": path}, json.dumps({"content": text, "size": len(text)}))


def _contents(conv: loop_conversation.Conversation) -> list[str]:
    return [
        item.content
        for message in conv.messages
        if isinstance(message, loop_conversation.UserMessage)
        for item in message.items
        if isinstance(item, loop_conversation.ToolResultItem)
    ]


class _SpyGister:
    def __init__(self, replies: dict[str, str]) -> None:
        self.replies = replies
        self.calls: list[tuple[compaction_elision.GistRequest, ...]] = []

    def __call__(self, requests: tuple[compaction_elision.GistRequest, ...]) -> dict[str, str]:
        self.calls.append(requests)
        return {r.path: self.replies[r.path] for r in requests if r.path in self.replies}


def test_large_read_decays_to_gist_placeholder() -> None:
    doc = "R01 requires headers under 80 chars. END: lines are exempt (R10). " * 60
    conv = loop_conversation.Conversation()
    _add_read(conv, "rules/r01.md", doc)
    _add_read(conv, "b.py", "x" * 500)
    _add_read(conv, "c.py", "y" * 500)
    gist = "R01: headers <80 chars; END: lines exempt (R10)"
    gister = _SpyGister({"rules/r01.md": gist})
    stats = compaction_rules.compact_old_tool_results(
        conv, max_total_bytes=1500, keep_recent=2, gister=gister
    )
    assert stats.elided_calls == ("read_file rules/r01.md",)
    assert stats.gist_paths == ("rules/r01.md",)
    # The kept tail alone exceeds the target, but demoting this short gist would grow the result.
    assert stats.demoted_paths == ()
    assert _contents(conv)[0] == (
        "<elided by context compaction (distilled): the result of read_file rules/r01.md "
        f"was replaced by this distilled gist.\ngist: {gist}"
        " Full text not saved: no session folder.>"
    )
    # The distiller saw the unwrapped file text, not the JSON envelope.
    assert gister.calls[0][0].content.startswith("R01 requires headers")


def test_no_gister_and_failed_gister_fall_back_to_bare() -> None:
    doc = "spec " * 1000
    for gister in (None, _SpyGister({})):
        conv = loop_conversation.Conversation()
        _add_read(conv, "docs/spec.md", doc)
        _add_read(conv, "b.py", "x" * 500)
        _add_read(conv, "c.py", "y" * 500)
        stats = compaction_rules.compact_old_tool_results(
            conv, max_total_bytes=1500, keep_recent=2, gister=gister
        )
        assert len(stats.elided_calls) == 1
        assert len(stats.gist_paths) == 0
        got = _contents(conv)[0]
        assert got.startswith(compaction_elision.ELISION_PREFIX)
        assert not got.startswith(compaction_elision.ELISION_GIST_PREFIX)


def test_small_protected_and_non_read_results_are_never_gisted() -> None:
    conv = loop_conversation.Conversation()
    _add_read(conv, "./hot.py", "h" * 5000)  # protected: actively edited
    _add_read(conv, "tiny.md", "t" * 300)  # below GIST_MIN_SOURCE_CHARS
    _add_call(conv, "grep", {"pattern": "q"}, "g" * 5000)  # not a read_file
    _add_read(conv, "b.py", "x" * 500)
    _add_read(conv, "c.py", "y" * 500)
    gister = _SpyGister({"hot.py": "nope", "tiny.md": "nope", "grep": "nope"})
    stats = compaction_rules.compact_old_tool_results(
        conv,
        max_total_bytes=1000,
        keep_recent=2,
        protect_paths=frozenset({"hot.py"}),
        gister=gister,
    )
    assert len(stats.elided_calls) == 3
    assert len(stats.gist_paths) == 0
    assert gister.calls == []  # nothing eligible: the distiller is never dialled


@pytest.mark.parametrize("cut", [False, True], ids=["whole", "in the cut envelope"])
def test_a_folders_listing_gets_the_bare_marker(cut: bool) -> None:
    """A listing is names alone: `read_file` returns it, and no model is asked to gist it."""
    names = tuple(f"module_{i:04}.py" for i in range(400))
    listing = results.ListingResult(entries=names, lines_total=len(names))
    raw = json.dumps(listing.to_wire(), ensure_ascii=False)
    if cut:
        cap = dataclasses.replace(result_fit.TOOL_RESULT_CAP, limit=4_000)
        raw, _ = result_fit.cap_tool_result(raw, tool_name="read_file", cap=cap)
        assert len(json.loads(raw)["head"]) > compaction_elision.GIST_MIN_SOURCE_CHARS
    conv = loop_conversation.Conversation()
    _add_call(conv, "read_file", {"path": "src"}, raw)
    _add_read(conv, "b.py", "x" * 500)
    _add_read(conv, "c.py", "y" * 500)
    gister = _SpyGister({"src": "nope"})
    stats = compaction_rules.compact_old_tool_results(
        conv, max_total_bytes=1500, keep_recent=2, gister=gister
    )
    assert gister.calls == []
    assert (stats.elided_calls, stats.gist_paths) == (("read_file src",), ())
    bare = compaction_elision.elision_placeholder("read_file", {"path": "src"})
    assert _contents(conv)[0].startswith(bare.removesuffix(">"))


def test_newest_read_per_path_wins_the_gist() -> None:
    doc_v1 = "OLD spec text. " * 300
    doc_v2 = "NEW spec text. " * 300
    conv = loop_conversation.Conversation()
    _add_read(conv, "docs/spec.md", doc_v1)
    _add_read(conv, "docs/spec.md", doc_v2)
    _add_read(conv, "b.py", "x" * 500)
    _add_read(conv, "c.py", "y" * 500)
    gister = _SpyGister({"docs/spec.md": "the spec facts"})
    stats = compaction_rules.compact_old_tool_results(
        conv, max_total_bytes=1200, keep_recent=2, gister=gister
    )
    assert len(stats.elided_calls) == 2
    assert len(stats.gist_paths) == 1
    assert len(gister.calls) == 1 and len(gister.calls[0]) == 1
    assert gister.calls[0][0].content.startswith("NEW spec text")
    # The newer read keeps the gist; the older one gets the bare marker.
    contents = _contents(conv)
    assert contents[0].startswith(compaction_elision.ELISION_PREFIX)
    assert not contents[0].startswith(compaction_elision.ELISION_GIST_PREFIX)
    assert contents[1].startswith(compaction_elision.ELISION_GIST_PREFIX)


def test_continued_pressure_demotes_gists_oldest_first() -> None:
    doc = "authoritative spec. " * 300
    conv = loop_conversation.Conversation()
    _add_read(conv, "docs/spec.md", doc)
    _add_read(conv, "b.py", "x" * 500)
    _add_read(conv, "c.py", "y" * 500)
    gister = _SpyGister({"docs/spec.md": "spec facts " * 30})
    first = compaction_rules.compact_old_tool_results(
        conv, max_total_bytes=3600, keep_recent=2, gister=gister
    )
    assert (len(first.gist_paths), len(first.demoted_paths)) == (1, 0)
    gist_ph = _contents(conv)[0]
    assert gist_ph.startswith(compaction_elision.ELISION_GIST_PREFIX)
    # Re-running under the same budget is a no-op (idempotent).
    again = compaction_rules.compact_old_tool_results(
        conv, max_total_bytes=3600, keep_recent=2, gister=gister
    )
    assert (len(again.elided_calls), len(again.gist_paths), len(again.demoted_paths)) == (0, 0, 0)
    assert _contents(conv)[0] == gist_ph
    # A tighter budget demotes the gist to the bare marker; the bound holds.
    tighter = compaction_rules.compact_old_tool_results(
        conv, max_total_bytes=1100, keep_recent=2, gister=gister
    )
    assert len(tighter.demoted_paths) == 1
    got = _contents(conv)[0]
    assert got.startswith(compaction_elision.ELISION_PREFIX)
    assert not got.startswith(compaction_elision.ELISION_GIST_PREFIX)
    assert "docs/spec.md" in got


def test_gist_longer_than_content_stays_bare() -> None:
    # A gist placeholder that would not shrink the block is pointless.
    text = "z" * 4100  # above GIST_MIN_SOURCE_CHARS
    conv = loop_conversation.Conversation()
    # raw (non-JSON) read result: read_file_text_from_result falls back verbatim
    _add_call(conv, "read_file", {"path": "a.md"}, text)
    _add_read(conv, "b.py", "x" * 500)
    _add_read(conv, "c.py", "y" * 500)
    gister = _SpyGister({"a.md": "g" * 3000})  # clipped to GIST_MAX_CHARS, still fits
    stats = compaction_rules.compact_old_tool_results(
        conv, max_total_bytes=4000, keep_recent=2, gister=gister
    )
    assert len(stats.gist_paths) == 1
    assert len(_contents(conv)[0]) < 4100


def test_the_headroom_goes_to_the_newest_read() -> None:
    """`demote` drops gists oldest-first, so headroom for one gist goes to the newest read."""
    conv = loop_conversation.Conversation()
    _add_read(conv, "old.py", "o" * 4000)
    _add_read(conv, "new.py", "n" * 4000)
    _add_read(conv, "tail1.py", "a" * 300)
    _add_read(conv, "tail2.py", "b" * 300)
    gister = _SpyGister({"old.py": "OLD " + "g" * 380, "new.py": "NEW " + "g" * 380})

    stats = compaction_rules.compact_old_tool_results(
        conv, max_total_bytes=3200, keep_recent=2, gister=gister
    )

    assert stats.gist_paths == ("new.py",)
    assert stats.demoted_paths == ()


def test_a_short_gist_frees_headroom_for_an_older_gist() -> None:
    conv = loop_conversation.Conversation()
    _add_read(conv, "old.py", "o" * 4_000)
    _add_read(conv, "new.py", "n" * 4_000)
    _add_read(conv, "tail1.py", "a" * 300)
    _add_read(conv, "tail2.py", "b" * 300)
    before = _contents(conv)
    target = (
        len(compaction_elision.elision_placeholder("read_file", {"path": "old.py"}))
        + len(compaction_elision.elision_placeholder("read_file", {"path": "new.py"}))
        + 2 * len(" Full text not saved: no session folder.")
        + len(before[2])
        + len(before[3])
    )
    # The newer gist saves 48 characters, exactly what the older gist costs over its bare marker.
    gister = _SpyGister({"old.py": "o" * 97, "new.py": "n"})

    stats = compaction_rules.compact_old_tool_results(
        conv, max_total_bytes=2 * target, keep_recent=2, gister=gister
    )

    assert stats.gist_paths == ("old.py", "new.py")
    assert stats.demoted_paths == ()
    assert sum(map(len, _contents(conv))) == target


def test_a_gist_the_budget_cannot_hold_is_never_reported_as_kept() -> None:
    """A gist demoted in the same pass it was applied is not counted as kept."""
    conv = loop_conversation.Conversation()
    _add_call(conv, "read_file", {"path": "a.md"}, "z" * 2100)
    _add_read(conv, "b.py", "x" * 500)
    _add_read(conv, "c.py", "y" * 500)
    gister = _SpyGister({"a.md": "g" * 3000})

    stats = compaction_rules.compact_old_tool_results(
        conv, max_total_bytes=1500, keep_recent=2, gister=gister
    )

    assert (len(stats.gist_paths), len(stats.demoted_paths)) == (0, 0)
    assert not _contents(conv)[0].startswith(compaction_elision.ELISION_GIST_PREFIX)


def test_elision_gist_placeholder_shares_the_elision_prefix() -> None:
    ph = compaction_elision.elision_gist_placeholder("docs/a.md", "facts")
    assert ph.startswith(compaction_elision.ELISION_PREFIX)
    assert ph.startswith(compaction_elision.ELISION_GIST_PREFIX)
    assert "docs/a.md" in ph and "gist: facts" in ph


def test_parse_gist_lines_is_tolerant() -> None:
    text = (
        "- `docs/a.md`: A requires X; threshold 80\n"
        "docs/b.md: B forbids Y\n"
        "unknown.md: ignored\n"
        "no separator line\n"
        "docs/c.md:\n"  # empty gist: skipped
    )
    got = compaction_elision.parse_gist_lines(text, paths=["docs/a.md", "docs/b.md", "docs/c.md"])
    assert got == {"docs/a.md": "A requires X; threshold 80", "docs/b.md": "B forbids Y"}


def test_read_file_text_from_result_unwraps_shapes() -> None:
    assert (
        compaction_elision.read_file_text_from_result(json.dumps({"content": "text", "size": 4}))
        == "text"
    )
    truncated = json.dumps(
        {"_tool_result_truncated": True, "head": "the head", "tool": "read_file"}
    )
    assert compaction_elision.read_file_text_from_result(truncated) == "the head"
    assert (
        compaction_elision.read_file_text_from_result(json.dumps({"error": "Not a file: x"})) == ""
    )
    assert (
        compaction_elision.read_file_text_from_result("plain non-json payload")
        == "plain non-json payload"
    )


def test_stats_carry_gist_and_demotion_identities() -> None:
    doc = "authoritative spec. " * 300
    conv = loop_conversation.Conversation()
    _add_read(conv, "docs/spec.md", doc)
    _add_read(conv, "b.py", "x" * 500)
    _add_read(conv, "c.py", "y" * 500)
    gister = _SpyGister({"docs/spec.md": "spec facts " * 30})
    first = compaction_rules.compact_old_tool_results(
        conv, max_total_bytes=3600, keep_recent=2, gister=gister
    )
    assert first.elided_calls == ("read_file docs/spec.md",)
    assert first.gist_paths == ("docs/spec.md",)
    assert first.demoted_paths == ()
    tighter = compaction_rules.compact_old_tool_results(
        conv, max_total_bytes=1100, keep_recent=2, gister=gister
    )
    assert tighter.demoted_paths == ("docs/spec.md",)
    assert tighter.elided_calls == ()
    assert tighter.gist_paths == ()


def test_gist_placeholder_identity_matches_bare_for_long_paths() -> None:
    """The gist placeholder names the call by the same truncated identity as the bare marker."""
    import re

    long_path = "docs/" + "d" * 130 + ".md"
    ident = re.compile(r": the result of (.+?) was replaced")
    label = compaction_elision.call_label("read_file", {"path": long_path})
    gist_m = ident.search(compaction_elision.elision_gist_placeholder(label, "the gist"))
    bare_m = ident.search(compaction_elision.elision_placeholder("read_file", {"path": long_path}))
    assert gist_m is not None and bare_m is not None
    assert (
        gist_m.group(1)
        == bare_m.group(1)
        == compaction_elision.call_label("read_file", {"path": long_path})
    )


def test_gist_demotion_preserves_the_read_range() -> None:
    conv = loop_conversation.Conversation()
    _add_call(conv, "read_file", {"path": "a.py", "start_line": 100, "limit": 500}, "z" * 4000)
    _add_read(conv, "b.py", "y" * 500)
    _add_read(conv, "c.py", "y" * 500)
    label = "read_file a.py (start_line=100, limit=500)"
    gist = "The parser accepts an optional header before the first record."
    compaction_rules.compact_old_tool_results(
        conv, max_total_bytes=3600, keep_recent=2, gister=_SpyGister({"a.py": gist})
    )
    assert _contents(conv)[0] == (
        f"<elided by context compaction (distilled): the result of {label} was replaced "
        f"by this distilled gist.\ngist: {gist} Full text not saved: no session folder.>"
    )

    stats = compaction_rules.compact_old_tool_results(conv, max_total_bytes=1100, keep_recent=2)
    assert stats.demoted_paths == ("a.py",)
    assert _contents(conv)[0] == (
        f"<elided by context compaction: the result of {label} was replaced with a short marker "
        "to limit cumulative input. For text, start_line and limit select lines."
        " Full text not saved: no session folder.>"
    )

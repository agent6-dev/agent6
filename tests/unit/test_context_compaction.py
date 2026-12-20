# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""Unit tests for context compaction (oldest tool_result elision)."""

from __future__ import annotations

import pathlib
from typing import Any
from unittest import mock

import pydantic
import pytest

from agent6 import kinds
from agent6.harness import loop_conversation, loop_state, run_chain
from agent6.harness.compaction import driver
from agent6.harness.compaction import elision as compaction_elision
from agent6.harness.compaction import rules as compaction_rules
from agent6.harness.compaction import window as compaction_window


def _add_exchange(
    conv: loop_conversation.Conversation, *calls: tuple[str, dict[str, Any], str]
) -> None:
    """One assistant message of (tool name, input, result content) calls plus its results message.

    Ids are unique per conversation position.
    """
    base = len(conv)
    message = conv.assistant(
        [
            {"type": "tool_use", "id": f"t{base}-{i}", "name": name, "input": tool_input}
            for i, (name, tool_input, _content) in enumerate(calls)
        ]
    )
    conv.results(
        [
            loop_conversation.ToolResultItem(tool_use_id=tu.id, content=content, for_call=tu)
            for tu, (_name, _input, content) in zip(message.tool_uses, calls, strict=True)
        ]
    )


def _reads(conv: loop_conversation.Conversation, *contents: str, name: str = "read_file") -> None:
    """One single-call exchange per content string."""
    for c in contents:
        _add_exchange(conv, (name, {"path": "x.py"}, c))


def _result_contents(conv: loop_conversation.Conversation) -> list[str]:
    return [
        item.content
        for message in conv.messages
        if isinstance(message, loop_conversation.UserMessage)
        for item in message.items
        if isinstance(item, loop_conversation.ToolResultItem)
    ]


def test_parse_checkoff_valid_block() -> None:
    text = (
        "Progress summary here.\n\n"
        '```checkoff\n{"completed_ids": ["01A", "01B"], "new_tasks": ["fix the parser", ""]}\n```'
    )
    completed, new_tasks = compaction_window.parse_checkoff(text)
    assert completed == ["01A", "01B"]
    assert new_tasks == ["fix the parser"]  # empty title filtered


def test_parse_checkoff_absent_or_malformed() -> None:
    assert compaction_window.parse_checkoff("no block at all") == ([], [])
    assert compaction_window.parse_checkoff("```checkoff\nnot json\n```") == ([], [])
    assert compaction_window.parse_checkoff('```checkoff\n["not", "a", "dict"]\n```') == ([], [])
    # non-string ids/titles are dropped
    assert compaction_window.parse_checkoff(
        '```checkoff\n{"completed_ids": [1, "ok"], "new_tasks": [2]}\n```'
    ) == (
        ["ok"],
        [],
    )


def test_a_checkoff_block_that_nests_deeply_is_a_bad_summary() -> None:
    """A 100,000-deep check-off block escaped `parse_checkoff` as RecursionError, ending the run."""
    deep = "[" * 100_000 + "]" * 100_000
    text = f'the summary\n\n```checkoff\n{{"completed_ids": {deep}}}\n```'
    assert compaction_window.parse_checkoff(text) == ([], [])


def test_parse_checkoff_present_but_non_list_field_is_total() -> None:
    # A present but non-list value (null, a number, a bool) yields [] instead of a TypeError.
    for bad in ("null", "0", "false", '"a string"'):
        assert compaction_window.parse_checkoff(
            f'```checkoff\n{{"completed_ids": {bad}, "new_tasks": {bad}}}\n```'
        ) == (
            [],
            [],
        )


def test_strip_checkoff_removes_block() -> None:
    text = 'the summary\n\n```checkoff\n{"completed_ids": []}\n```'
    assert compaction_window.strip_checkoff(text) == "the summary"
    assert compaction_window.strip_checkoff("no block") == "no block"


def test_context_chars_counts_text_tool_use_and_tool_results() -> None:
    # The tier-2 trigger sees content tier-1 does not cap: assistant prose and tool_use inputs.
    conv = loop_conversation.Conversation()
    conv.notice("abcd")  # 4
    message = conv.assistant(
        [
            {"type": "text", "text": "hello"},  # 5
            {"type": "tool_use", "id": "t1", "name": "grep", "input": {"q": "x"}},
        ]
    )
    conv.results(
        [
            loop_conversation.ToolResultItem(
                tool_use_id="t1", content="RESULT", for_call=message.tool_uses[0]
            )
        ]  # 6
    )
    total = compaction_window.context_chars(conv)
    # Every value of the tool_use block counts: id and name go on the wire with the input.
    assert total == 4 + 5 + 6 + len("t1") + len("grep") + len(str({"q": "x"}))
    assert total > 6


def test_compact_skips_tool_result_smaller_than_placeholder() -> None:
    # Eliding a result smaller than the placeholder would grow the size; such blocks stay intact.

    tiny = "x" * 50  # smaller than the placeholder, so eliding it would grow the context
    big = "y" * 5000
    # keep_recent=2 and the exempt final message leave the first message eligible.
    conv = loop_conversation.Conversation()
    _add_exchange(conv, ("grep", {}, tiny), ("grep", {}, big))
    _add_exchange(conv, ("grep", {}, big), ("grep", {}, big))
    compaction_rules.compact_old_tool_results(conv, max_total_bytes=100, keep_recent=2)
    contents = _result_contents(conv)
    # The oldest (tiny) block is skipped, not ballooned; its eligible sibling is elided.
    assert contents[0] == tiny
    assert "elided" in contents[1]
    assert len(tiny) < len(compaction_elision.ELISION_PLACEHOLDER)  # the premise the skip guards


def test_an_operator_answer_is_never_elided() -> None:
    """An `ask_user` result is never elided.

    The operator's ruling exists nowhere else in the context.
    """
    # Long enough that eliding it frees bytes.
    answer = '{"answers": ["' + "use the v2 table only. " * 300 + '"]}'
    big = "y" * 5000
    conv = loop_conversation.Conversation()
    _add_exchange(conv, ("ask_user", {"questions": [{"question": "which table?"}]}, answer))
    _add_exchange(conv, ("grep", {}, big), ("grep", {}, big))
    _add_exchange(conv, ("grep", {}, big), ("grep", {}, big))

    compaction_rules.compact_old_tool_results(conv, max_total_bytes=100, keep_recent=2)

    contents = _result_contents(conv)
    assert contents[0] == answer
    assert any("elided" in c for c in contents), "the rest still compacts"


def test_an_operator_answer_is_never_deduped_either() -> None:
    """An `ask_user` result is never deduped either; the dedup pass runs before elision."""
    answer = '{"answers": ["' + "use the v2 table only. " * 30 + '"]}'
    big = "y" * 1000
    conv = loop_conversation.Conversation()
    _add_exchange(conv, ("ask_user", {"questions": [{"question": "which table?"}]}, answer))
    _add_exchange(conv, ("grep", {}, big))
    _add_exchange(conv, ("ask_user", {"questions": [{"question": "which table?"}]}, answer))
    _add_exchange(conv, ("grep", {}, big))
    _add_exchange(conv, ("grep", {}, big))

    compaction_rules.compact_old_tool_results(conv, max_total_bytes=100, keep_recent=1)

    contents = _result_contents(conv)
    assert contents[0] == answer, "the older ask_user copy must survive whole, not as a pointer"


def test_tier2_measures_the_request_not_just_the_conversation() -> None:
    """The tier-2 threshold measures the whole request.

    System prompt and tool definitions included.
    """
    from agent6.providers import provider_types

    tools = (
        provider_types.ToolDefinition(
            name="read_file",
            description="Read a file.",
            input_schema={"type": "object", "properties": {"path": {"type": "string"}}},
        ),
    )
    system = "s" * 4096

    prefix = compaction_window.request_prefix_chars(system, tools)

    assert prefix > len(system), "the tool definitions ride in every request too"
    assert compaction_window.request_prefix_chars("", ()) == 0


def test_compact_noop_when_under_threshold() -> None:
    conv = loop_conversation.Conversation()
    _reads(conv, "small")
    stats = compaction_rules.compact_old_tool_results(conv, max_total_bytes=1000)
    assert len(stats.elided_calls) == 0
    assert _result_contents(conv) == ["small"]


def test_compact_elides_oldest_when_over_threshold() -> None:
    # Distinct payloads: identical ones would be deduplicated before elision.
    a, b, c = "a" * 1000, "b" * 1000, "c" * 1000
    conv = loop_conversation.Conversation()
    _reads(conv, a, b, c)  # oldest first
    stats = compaction_rules.compact_old_tool_results(conv, max_total_bytes=1500, keep_recent=2)
    assert len(stats.elided_calls) == 1
    contents = _result_contents(conv)
    # Oldest replaced with marker; the newer two kept.
    assert "elided" in contents[0]
    assert contents[1] == b
    assert contents[2] == c


@pytest.mark.parametrize("read_path,edit_path", [("./hot.py", "hot.py"), ("hot.py", "./hot.py")])
def test_cold_drop_keeps_edited_reads_and_can_distill_other_victims(
    read_path: str, edit_path: str
) -> None:
    conv = loop_conversation.Conversation()
    hot = "hot evidence " * 1000
    for path in (read_path, read_path, "other/hot.py"):
        _add_exchange(conv, ("read_file", {"path": path}, hot))
    _add_exchange(conv, ("apply_edit", {"path": edit_path}, "edited"))
    _add_exchange(conv, *(("run_command", {}, c * 1000) for c in "xyz"))
    stats = compaction_rules.compact_old_tool_results(
        conv,
        max_total_bytes=None,
        protect_paths=compaction_rules.recently_edited_paths(conv),
        gister=lambda batch: {read.path: "file facts" for read in batch},
    )
    contents = _result_contents(conv)
    assert contents[:2] == [hot, hot] and contents[-3:] == [c * 1000 for c in "xyz"]
    assert stats.gist_paths == ("other/hot.py",) and "file facts" in contents[2]


def test_compact_drops_to_half_the_bound_then_leaves_room_to_grow() -> None:
    """A drop frees several turns of headroom instead of trimming each turn."""
    conv = loop_conversation.Conversation()
    _reads(conv, *(ch * 1000 for ch in "abcdefg"))
    stats = compaction_rules.compact_old_tool_results(conv, max_total_bytes=6801)
    contents = _result_contents(conv)
    assert len(stats.elided_calls) == 5
    assert sum(map(len, contents)) <= 3400
    assert contents[-2:] == ["f" * 1000, "g" * 1000]
    for ch in "hi":
        _reads(conv, ch * 1000)
        assert (
            compaction_rules.compact_old_tool_results(conv, max_total_bytes=6801)
            == compaction_rules.CompactionStats()
        )


def test_dedup_does_not_stop_the_drop_above_half_the_bound() -> None:
    """Duplicate savings count toward the same half-bound target as elision."""
    conv = loop_conversation.Conversation()
    _reads(conv, *(ch * 1000 for ch in "aabcdef"))
    stats = compaction_rules.compact_old_tool_results(conv, max_total_bytes=6801)
    assert len(stats.deduped_calls) == 1
    assert len(stats.elided_calls) == 4
    assert sum(map(len, _result_contents(conv))) <= 3400


def test_dedup_leaves_history_unchanged_at_the_bound() -> None:
    conv = loop_conversation.Conversation()
    _reads(conv, *("a" * 1000 for _ in range(4)))
    before = conv.to_wire()
    assert (
        compaction_rules.compact_old_tool_results(conv, max_total_bytes=4000)
        == compaction_rules.CompactionStats()
    )
    assert conv.to_wire() == before


def test_thinking_is_not_stripped_without_a_tool_result_rewrite(tmp_path: pathlib.Path) -> None:
    """Whole-context pressure alone must not cause rolling thinking rewrites."""
    from agent6.config import model as config_model
    from agent6.harness import loop, loop_state

    wf = loop.Harness(
        chain=run_chain.RunChain(tmp_path),
        config=config_model.Config(),
        provider=mock.MagicMock(),
        dispatcher=mock.MagicMock(
            last_verification=None, execution_id="execution", verify_withheld=False
        ),
        logger=lambda _m: None,
        compaction=compaction_window.CompactionSettings(
            drop_at_chars=3000,
            summarize_at_chars=10**9,
            keep_thinking_turns=1,
            elision_gists=False,
        ),
    )
    conv = loop_conversation.Conversation()
    conv.notice("task")
    for _ in range(3):
        conv.assistant([{"type": "thinking", "thinking": "reasoning" * 1000}])
        _reads(conv, "small")
    before = conv.to_wire()
    assert wf.compactor is not None
    wf.compactor.compact(
        wf.compaction_context(conv, loop_state.LoopState(original_task="task", tool_calls=3), [])
    )
    assert conv.to_wire() == before


def test_compact_preserves_keep_recent_floor() -> None:
    """Even when over threshold, the newest `keep_recent` entries are never elided."""
    bodies = [ch * 10_000 for ch in "abcde"]  # distinct: dedup must not fire
    conv = loop_conversation.Conversation()
    _reads(conv, *bodies)
    stats = compaction_rules.compact_old_tool_results(conv, max_total_bytes=100, keep_recent=2)
    # 3 oldest elided, 2 most recent preserved.
    assert len(stats.elided_calls) == 3
    contents = _result_contents(conv)
    assert all("elided" in c for c in contents[:3])
    assert contents[3] == bodies[3]
    assert contents[4] == bodies[4]


def test_compact_with_no_recent_floor_still_elides_seen_results() -> None:
    bodies = [ch * 1_000 for ch in "abc"]
    conv = loop_conversation.Conversation()
    _reads(conv, *bodies)

    stats = compaction_rules.compact_old_tool_results(conv, max_total_bytes=100, keep_recent=0)

    assert len(stats.elided_calls) == 2
    contents = _result_contents(conv)
    assert all("elided" in content for content in contents[:2])
    assert contents[2] == bodies[2]  # the final, undelivered result stays whole

    duplicates = _conv_with_repeated_reads("d" * 1_000)
    duplicate_stats = compaction_rules.compact_old_tool_results(
        duplicates, max_total_bytes=2_500, keep_recent=0
    )
    assert len(duplicate_stats.deduped_calls) == 2


def test_compact_idempotent_on_already_elided() -> None:
    """Running compaction twice doesn't double-elide or churn."""
    bodies = [ch * 1000 for ch in "abcd"]  # distinct: dedup must not fire
    conv = loop_conversation.Conversation()
    _reads(conv, *bodies)
    e1 = compaction_rules.compact_old_tool_results(conv, max_total_bytes=1500, keep_recent=2)
    e2 = compaction_rules.compact_old_tool_results(conv, max_total_bytes=1500, keep_recent=2)
    assert len(e1.elided_calls) == 2  # oldest 2 elided
    assert len(e2.elided_calls) == 0  # no further work needed on second pass


def test_compact_never_elides_unseen_results_in_final_message() -> None:
    """Compaction never elides the final message's results, which the model has not seen yet.

    It runs at top-of-message, before the provider call that delivers them.
    """
    big = "x" * 10_000
    conv = loop_conversation.Conversation()
    conv.notice("task")
    _add_exchange(conv, *[("read_file", {}, big)] * 3)
    stats = compaction_rules.compact_old_tool_results(conv, max_total_bytes=100, keep_recent=2)
    assert len(stats.elided_calls) == 0
    assert _result_contents(conv) == [big, big, big]


def test_compact_elides_seen_results_but_protects_final_message() -> None:
    # Results the model has consumed stay eligible; only the undelivered final message is exempt.
    seen = [(f"s{i}" * 5_000) for i in range(3)]  # distinct: dedup must not fire
    fresh = [(f"f{i}" * 5_000) for i in range(3)]
    conv = loop_conversation.Conversation()
    conv.notice("task")
    _add_exchange(conv, *[("read_file", {}, c) for c in seen])  # seen: answered below
    _add_exchange(conv, *[("read_file", {}, c) for c in fresh])  # unseen: awaiting delivery
    stats = compaction_rules.compact_old_tool_results(conv, max_total_bytes=100, keep_recent=2)
    assert len(stats.elided_calls) == 3
    contents = _result_contents(conv)
    assert all("elided" in c for c in contents[:3])
    assert contents[3:] == fresh


def test_compact_never_elides_undelivered_results_behind_a_steer_message() -> None:
    """Undelivered results behind a trailing steer message are exempt too.

    The exemption tracks the last tool_result-bearing message, not the final index.
    """
    big = "x" * 10_000
    conv = loop_conversation.Conversation()
    conv.notice("task")
    _add_exchange(conv, *[("read_file", {}, big)] * 3)  # unseen: awaiting delivery
    conv.notice("steer: focus on the parser")
    stats = compaction_rules.compact_old_tool_results(conv, max_total_bytes=100, keep_recent=2)
    assert len(stats.elided_calls) == 0
    assert _result_contents(conv) == [big, big, big]


def test_compact_can_elide_the_last_result_batch_after_it_was_consumed() -> None:
    bodies = [ch * 10_000 for ch in "abc"]
    conv = loop_conversation.Conversation()
    conv.notice("task")
    _add_exchange(conv, *[("read_file", {}, body) for body in bodies])
    conv.assistant([{"type": "text", "text": "I have read those results."}])
    conv.notice("[harness] Continue working.")

    stats = compaction_rules.compact_old_tool_results(conv, max_total_bytes=100, keep_recent=2)

    assert len(stats.elided_calls) == 1
    contents = _result_contents(conv)
    assert "elided" in contents[0]
    assert contents[1:] == bodies[1:]

    duplicates = loop_conversation.Conversation()
    duplicates.notice("task")
    _add_exchange(duplicates, *[("read_file", {}, "d" * 10_000)] * 4)
    duplicates.assistant([{"type": "text", "text": "I consumed the duplicate results."}])
    duplicates.notice("[harness] Continue working.")
    duplicate_stats = compaction_rules.compact_old_tool_results(
        duplicates, max_total_bytes=35_000, keep_recent=2
    )
    assert len(duplicate_stats.deduped_calls) == 2


def test_restart_notice_is_dag_aware() -> None:
    """The tier-2 restart notice points the worker at its durable task DAG."""
    from agent6.prompts import compaction

    for mode in ("run", "plan"):
        notice = compaction.context_restart_notice(mode)
        # The real tool is `list_tasks`; a `dag_` prefix in the notice would 404 the recovery call.
        assert "list_tasks" in notice
        assert "dag_list_tasks" not in notice
        assert "DAG" in notice
        # `list_tasks` returns tasks and a count; the focus banner carries the cursor.
        assert "cursor" not in notice
        # Still tells the worker not to start over.
        assert "the task continues from it" in notice
    # ask, machine and agent have no DAG tools, so the DAG paragraph is absent.
    for mode in ("ask", "read_only"):
        notice = compaction.context_restart_notice(mode)
        assert "list_tasks" not in notice
        assert "the task continues from it" in notice
        assert notice.endswith('<harness topic="summary">PROGRESS SUMMARY:\n</harness>')
    assert "VERIFICATION" not in compaction.context_restart_notice("run")


def test_restart_notice_carries_the_verify_fact_before_the_summary() -> None:
    """The harness's verification record heads the restart, apart from the model's summary."""
    from agent6.prompts import compaction

    fact = "Last verification: `make check` passed on tree abc; the tree has changed since."
    notice = compaction.context_restart_notice("run", verification=fact)
    assert f"VERIFICATION (the harness's record, not the summary's):\n{fact}\n" in notice
    assert notice.index("VERIFICATION") < notice.index("PROGRESS SUMMARY:")


# --- read-waste reduction: identity placeholders + hot-file protection ------


def test_restart_notice_omits_dag_recovery_without_a_curator() -> None:
    """Without a curator the restart notice does not tell the worker to call list_tasks."""
    from agent6.prompts import compaction

    notice = compaction.context_restart_notice("run", dag_available=False)
    assert "list_tasks" not in notice
    assert "DAG" not in notice
    assert "the task continues from it" in notice


def test_elision_placeholder_names_the_call() -> None:
    p = compaction_elision.elision_placeholder(
        "read_file", {"path": "src/x.py", "start_line": 10, "limit": 50}
    )
    assert p.startswith(compaction_elision.ELISION_PREFIX)
    assert "read_file src/x.py (start_line=10, limit=50)" in p
    g = compaction_elision.elision_placeholder("find_definition", {"symbol": "foo"})
    assert "find_definition foo" in g
    # Unknown pairing (orphan result) falls back to the generic marker.

    assert (
        compaction_elision.elision_placeholder("", None) == compaction_elision.ELISION_PLACEHOLDER
    )
    assert "read_file" not in compaction_elision.ELISION_PLACEHOLDER
    assert (
        compaction_elision.elision_placeholder("read_file", "not-a-dict")
        == compaction_elision.ELISION_PLACEHOLDER
    )
    # A pathological arg is clipped, keeping the placeholder short.
    long = compaction_elision.elision_placeholder("read_file", {"path": "x" * 5000})
    assert len(long) < 500


@pytest.mark.parametrize(
    ("args", "label"),
    [
        ({"name": "CONFIG", "limit": 10}, "limit=10"),
        ({"name": "CONFIG", "start_line": 382}, "start_line=382"),
        ({"name": "CONFIG", "limit": None}, "limit=null"),
    ],
)
def test_elision_placeholder_names_an_agent6_docs_page_and_a_range_retry(
    args: dict[str, Any], label: str
) -> None:
    """An elided docs page names only the range arguments sent and suggests a retry by range."""
    p = compaction_elision.elision_placeholder("agent6_docs", args)
    assert f"agent6_docs CONFIG ({label})" in p
    assert "(agent6_docs with a targeted start_line/limit)" in p


def test_recently_edited_paths_extraction() -> None:
    unified = (
        "diff --git a/pkg/mod.py b/pkg/mod.py\n"
        "--- a/pkg/mod.py\n+++ b/pkg/mod.py\n@@ -1,1 +1,1 @@\n-a\n+b\n"
        "diff --git a/pkg/other.py b/pkg/other.py\n"
        "--- a/pkg/other.py\n+++ b/pkg/other.py\n@@ -1,1 +1,1 @@\n-c\n+d\n"
    )
    v4a = "*** Begin Patch\n*** Update File: pkg/v4a.py\n@@\n-a\n+b\n*** End Patch\n"
    conv = loop_conversation.Conversation()
    _add_exchange(conv, ("apply_edit", {"path": "edited.py", "edits": []}, "ok"))
    _add_exchange(conv, ("apply_patch", {"path": "explicit.py", "patch": "x"}, "ok"))
    _add_exchange(conv, ("apply_patch", {"path": "", "patch": unified}, "ok"))
    _add_exchange(conv, ("apply_patch", {"patch": v4a}, "ok"))
    _add_exchange(conv, ("read_file", {"path": "only-read.py"}, "ok"))
    got = compaction_rules.recently_edited_paths(conv)
    assert got == frozenset(
        {"edited.py", "explicit.py", "pkg/mod.py", "pkg/other.py", "pkg/v4a.py"}
    )
    # The window is per assistant TURN: an edit older than last_messages drops out.
    conv2 = loop_conversation.Conversation()
    _add_exchange(conv2, ("apply_edit", {"path": "old.py", "edits": []}, "ok"))
    _add_exchange(conv2, ("read_file", {"path": "a"}, "ok"))
    _add_exchange(conv2, ("read_file", {"path": "b"}, "ok"))
    assert compaction_rules.recently_edited_paths(conv2, last_messages=2) == frozenset()


def test_compact_elides_protected_reads_last_but_bound_still_holds() -> None:
    def build() -> loop_conversation.Conversation:
        conv = loop_conversation.Conversation()
        _add_exchange(conv, ("read_file", {"path": "hot.py"}, "H" * 1000))
        _add_exchange(conv, ("read_file", {"path": "cold.py"}, "C" * 5000))
        _add_exchange(conv, ("grep", {"pattern": "x"}, "G" * 1000))
        _add_exchange(conv, ("list_dir", {"path": "."}, "L" * 1000))
        return conv

    # The budget forces one elision: with hot.py protected, the cold read goes first.
    conv = build()
    n = compaction_rules.compact_old_tool_results(
        conv, max_total_bytes=7000, keep_recent=2, protect_paths=frozenset({"hot.py"})
    )
    assert len(n.elided_calls) == 1
    contents = _result_contents(conv)
    assert contents[0] == "H" * 1000
    assert "cold.py" in contents[1]
    # Tighter budget: protection is a priority, not an exemption; the hot read is elided too.
    conv2 = build()
    n2 = compaction_rules.compact_old_tool_results(
        conv2, max_total_bytes=2500, keep_recent=2, protect_paths=frozenset({"hot.py"})
    )
    assert len(n2.elided_calls) == 2
    assert "hot.py" in _result_contents(conv2)[0]


def test_compact_placeholder_carries_tool_identity() -> None:
    conv = loop_conversation.Conversation()
    _add_exchange(conv, ("read_file", {"path": "src/lib.py"}, "X" * 1000))
    _add_exchange(conv, ("grep", {"pattern": "q"}, "Y" * 1000))
    _add_exchange(conv, ("list_dir", {"path": "."}, "Z" * 1000))
    _add_exchange(conv, ("outline", {"path": "a.py"}, "W" * 1000))
    n = compaction_rules.compact_old_tool_results(conv, max_total_bytes=3000, keep_recent=2)
    assert len(n.elided_calls) >= 1
    elided = _result_contents(conv)[0]
    assert elided.startswith("<elided by context compaction")
    assert "read_file src/lib.py" in elided


def test_call_label_identities() -> None:
    assert (
        compaction_elision.call_label("read_file", {"path": "src/foo.py"}) == "read_file src/foo.py"
    )
    assert (
        compaction_elision.call_label("read_file", {"path": "a.py", "start_line": 10, "limit": 40})
        == "read_file a.py (start_line=10, limit=40)"
    )
    assert compaction_elision.call_label("list_dir", {"path": "src"}) == "list_dir src"
    # Every tool with an identifying argument: a compacted run_command with no command says nothing.
    assert compaction_elision.call_label(
        "run_command", {"argv": ["pytest", "-x", "tests/t.py"]}
    ) == ("run_command pytest -x tests/t.py")
    assert (
        compaction_elision.call_label("apply_edit", {"path": "src/a.py", "edits": []})
        == "apply_edit src/a.py"
    )
    assert (
        compaction_elision.call_label("use_skill", {"name": "debugging"}) == "use_skill debugging"
    )
    assert compaction_elision.call_label("read_background", {"id": "bg1"}) == "read_background bg1"
    assert (
        compaction_elision.call_label("fetch", {"url": "https://x.test/s"})
        == "fetch https://x.test/s"
    )
    assert compaction_elision.call_label("read_session", {"query": "parser regression"}) == (
        "read_session parser regression"
    )
    # An argv is rendered as a command line, so a quoted pattern stays readable.
    assert compaction_elision.call_label("run_command", {"argv": ["rg", "-n", "def f"]}) == (
        "run_command rg -n 'def f'"
    )
    # Nothing identifying: the bare name, not an invented hint.
    assert compaction_elision.call_label("finish_session", {"summary": "done"}) == "finish_session"
    assert (
        compaction_elision.call_label("find_definition", {"symbol": "Foo"}) == "find_definition Foo"
    )
    assert compaction_elision.call_label("frobnicate", {"x": 1}) == "frobnicate"
    assert compaction_elision.call_label("frobnicate", None) == "frobnicate"
    assert compaction_elision.call_label("", None) == ""
    long_path = "d/" * 80
    assert (
        compaction_elision.call_label("read_file", {"path": long_path})
        == f"read_file {long_path[:120]}..."
    )


def test_elision_placeholder_unchanged_by_label_refactor() -> None:
    """The elision placeholder's exact bytes are pinned.

    The idempotency walk and the model key on them.
    """
    assert compaction_elision.elision_placeholder("read_file", {"path": "src/foo.py"}) == (
        "<elided by context compaction: the result of read_file src/foo.py was"
        " replaced with this short marker to keep the loop's cumulative input"
        " bounded. If you still need it, re-read only the part you need"
        " (read_file with a targeted start_line/limit); do not re-issue the"
        " identical call.>"
    )


def test_stats_carry_elided_identities() -> None:
    big = "x" * 1000
    conv = loop_conversation.Conversation()
    _add_exchange(conv, ("read_file", {"path": "a.py"}, big))
    _add_exchange(conv, ("read_file", {"path": "b.py"}, big))
    _add_exchange(conv, ("read_file", {"path": "c.py"}, big))
    stats = compaction_rules.compact_old_tool_results(conv, max_total_bytes=1500, keep_recent=2)
    assert stats.elided_calls == ("read_file a.py",)
    assert stats.gist_paths == ()
    assert stats.demoted_paths == ()


def test_context_chars_counts_a_reasoning_model_s_thinking() -> None:
    """Context chars count a reasoning model's thinking blocks.

    `Conversation.to_wire` sends an assistant message's raw blocks verbatim, so the thinking is in
    every later request; the tier-2 trigger has to measure it.
    """
    conv = loop_conversation.Conversation()
    conv.assistant(
        [
            {"type": "thinking", "thinking": "R" * 10_000, "signature": "sig"},
            {"type": "text", "text": "ok"},
        ]
    )
    total = compaction_window.context_chars(conv)
    assert total >= 10_000, f"thinking is on the wire but counted as {total}"


def test_context_chars_counts_an_unknown_block_type() -> None:
    """Context chars count a block type nobody has met yet."""
    conv = loop_conversation.Conversation()
    conv.assistant([{"type": "something_new", "payload": "P" * 5_000}])
    assert compaction_window.context_chars(conv) >= 5_000


def _conv_with_repeated_reads(payload: str) -> loop_conversation.Conversation:
    conv = loop_conversation.Conversation()
    conv.notice("task")
    for tid in ("t1", "t2", "t3"):
        conv.assistant(
            [{"type": "tool_use", "id": tid, "name": "read_file", "input": {"path": "a.py"}}]
        )
        last = conv.messages[-1]
        conv.results(
            [
                loop_conversation.ToolResultItem(
                    tool_use_id=tid,
                    content=payload,
                    for_call=last.tool_uses[0],  # pyrefly: ignore[missing-attribute]
                )
            ]
        )
    return conv


def test_tier1_dedupes_identical_results_keeping_the_newest() -> None:
    """Tier 1 dedupes identical results, keeping the newest whole; lossless, so no knob."""
    payload = "x" * 1_000
    conv = _conv_with_repeated_reads(payload)
    stats = compaction_rules.compact_old_tool_results(conv, max_total_bytes=1_500, keep_recent=1)
    # Both older copies dedupe; only the newest (t3) keeps the bytes.
    assert len(stats.deduped_calls) == 2
    result_messages = [
        t for t in conv.messages if isinstance(t, loop_conversation.UserMessage) and t.items
    ]
    contents = [
        item.content
        for t in result_messages
        for item in t.items
        if isinstance(item, loop_conversation.ToolResultItem)
    ]
    assert sum(c == payload for c in contents) == 1  # only the newest copy keeps the bytes
    assert any(c.startswith(f"{compaction_elision.ELISION_PREFIX} (duplicate)") for c in contents)
    assert stats.deduped_calls == ("read_file a.py", "read_file a.py")


def test_a_duplicate_marker_claims_no_copy_the_same_pass_elides() -> None:
    """A duplicate marker never points at a copy the same pass elides."""
    payload = "x" * 4_000
    conv = loop_conversation.Conversation()
    conv.notice("task")
    calls = [("t1", "read_file", {"path": "a.py"}), ("t2", "read_file", {"path": "a.py"})]
    calls += [(f"c{i}", "run_command", {"command": f"echo {i}"}) for i in range(3)]
    for tid, name, args in calls:
        conv.assistant([{"type": "tool_use", "id": tid, "name": name, "input": args}])
        last = conv.messages[-1]
        assert isinstance(last, loop_conversation.AssistantMessage)
        conv.results(
            [
                loop_conversation.ToolResultItem(
                    tool_use_id=tid, content=payload, for_call=last.tool_uses[0]
                )
            ]
        )
    # The duplicated read is older than the kept tail, so its newest copy is eligible too.
    compaction_rules.compact_old_tool_results(conv, max_total_bytes=9_000, keep_recent=2)

    result_messages = [
        t for t in conv.messages if isinstance(t, loop_conversation.UserMessage) and t.items
    ]
    contents = [
        item.content
        for t in result_messages
        for item in t.items
        if isinstance(item, loop_conversation.ToolResultItem)
    ]
    assert any(c.startswith(f"{compaction_elision.ELISION_PREFIX} (duplicate)") for c in contents)
    assert payload not in contents[:2], "the deduped read still holds a full copy"
    assert not any("newer result" in c for c in contents)


def test_a_duplicate_marker_never_grows_the_result_it_replaces() -> None:
    """A duplicate marker never grows the result it replaces."""
    payload = "z" * 210  # over _DEDUP_MIN_CHARS, under the marker's own length
    conv = loop_conversation.Conversation()
    conv.notice("task")
    for tid in ("t1", "t2", "t3"):
        conv.assistant(
            [{"type": "tool_use", "id": tid, "name": "read_file", "input": {"path": "a.py"}}]
        )
        last = conv.messages[-1]
        assert isinstance(last, loop_conversation.AssistantMessage)
        conv.results(
            [
                loop_conversation.ToolResultItem(
                    tool_use_id=tid, content=payload, for_call=last.tool_uses[0]
                )
            ]
        )
    before = sum(
        len(item.content)
        for message in conv.messages
        if isinstance(message, loop_conversation.UserMessage)
        for item in message.items
        if isinstance(item, loop_conversation.ToolResultItem)
    )

    stats = compaction_rules.compact_old_tool_results(conv, max_total_bytes=100, keep_recent=1)

    after = sum(
        len(item.content)
        for message in conv.messages
        if isinstance(message, loop_conversation.UserMessage)
        for item in message.items
        if isinstance(item, loop_conversation.ToolResultItem)
    )
    assert after <= before, f"compaction grew the conversation: {before} -> {after}"
    assert len(stats.deduped_calls) == 0


def test_tier1_dedup_alone_can_satisfy_the_budget() -> None:
    """When freeing duplicates gets the total under the threshold, nothing real is elided."""
    payload = "y" * 1_000
    conv = _conv_with_repeated_reads(payload)
    stats = compaction_rules.compact_old_tool_results(conv, max_total_bytes=2_500, keep_recent=1)
    assert len(stats.deduped_calls) >= 1
    assert len(stats.elided_calls) == 0


def test_tier1_dedup_skips_small_and_different_results() -> None:
    conv = loop_conversation.Conversation()
    conv.notice("task")
    for tid, body in (("t1", "tiny"), ("t2", "tiny"), ("t3", "z" * 900), ("t4", "w" * 900)):
        conv.assistant(
            [{"type": "tool_use", "id": tid, "name": "read_file", "input": {"path": "b.py"}}]
        )
        last = conv.messages[-1]
        conv.results(
            [
                loop_conversation.ToolResultItem(
                    tool_use_id=tid,
                    content=body,
                    for_call=last.tool_uses[0],  # pyrefly: ignore[missing-attribute]
                )
            ]
        )
    stats = compaction_rules.compact_old_tool_results(conv, max_total_bytes=100, keep_recent=1)
    # "tiny" is under the dedup floor; the 900-char bodies differ: no dedup.
    assert len(stats.deduped_calls) == 0


@pytest.mark.parametrize(
    ("keep_messages", "retained"),
    [
        (None, [True, True, True]),
        (-1, [True, True, True]),
        (1, [False, False, True]),
        (2, [False, True, True]),
        (0, None),
        (-2, None),
    ],
)
def test_tier1_thinking_retention_uses_minus_one_for_unlimited(
    tmp_path: pathlib.Path, keep_messages: int | None, retained: list[bool] | None
) -> None:
    """Tier 1 keeps all thinking for -1, the newest N for positive N, and refuses other counts."""
    from unittest import mock

    from agent6.config import model as config_model
    from agent6.harness import loop, loop_state

    compaction = {} if keep_messages is None else {"keep_thinking_turns": keep_messages}
    if retained is None:
        with pytest.raises(
            pydantic.ValidationError,
            match=r"keep_thinking_turns\n.*must be 1 or more, or exactly -1",
        ):
            config_model.Config.model_validate({"compaction": compaction})
        return
    cfg = config_model.Config.model_validate({"compaction": compaction})
    if keep_messages is None:
        assert cfg.compaction.keep_thinking_turns == -1
        assert compaction_window.CompactionSettings().keep_thinking_turns == -1
    wf = loop.Harness(
        chain=run_chain.RunChain(tmp_path),
        config=cfg,
        provider=mock.MagicMock(),
        dispatcher=mock.MagicMock(
            last_verification=None, execution_id="execution", verify_withheld=False
        ),
        logger=lambda _m: None,
        compaction=compaction_window.CompactionSettings(
            drop_at_chars=1500,
            summarize_at_chars=10**9,
            keep_thinking_turns=cfg.compaction.keep_thinking_turns,
            elision_gists=False,
        ),
    )
    conv = loop_conversation.Conversation()
    conv.notice("task")
    for i, ch in enumerate("abc"):
        message = conv.assistant(
            [
                {"type": "thinking", "thinking": f"reasoning {i}", "signature": f"sig{i}"},
                {"type": "tool_use", "id": f"t{i}", "name": "read_file", "input": {"path": ch}},
            ]
        )
        conv.results(
            [
                loop_conversation.ToolResultItem(
                    tool_use_id=f"t{i}", content=ch * 1000, for_call=message.tool_uses[0]
                )
            ]
        )

    assert wf.compactor is not None
    assert (
        wf.compactor.compact(
            wf.compaction_context(
                conv, loop_state.LoopState(original_task="task", tool_calls=3), []
            )
        )
        is False
    )
    assert "elided" in _result_contents(conv)[0], "tier 1 must fire"
    assistants = [t for t in conv.messages if isinstance(t, loop_conversation.AssistantMessage)]
    assert [any(b["type"] == "thinking" for b in t.raw_content) for t in assistants] == retained
    assert assistants[-1].raw_content[0] == {
        "type": "thinking",
        "thinking": "reasoning 2",
        "signature": "sig2",
    }


def test_strip_old_thinking_clears_all_but_the_newest_messages() -> None:
    """Old assistant messages lose their thinking blocks.

    The newest keep_thinking_turns keep theirs.
    """
    conv = loop_conversation.Conversation()
    conv.notice("task")
    for i in range(3):
        conv.assistant(
            [
                {"type": "thinking", "thinking": f"reasoning {i} " + "t" * 100},
                {"type": "text", "text": f"answer {i}"},
            ]
        )
    n_messages, n_chars = compaction_window.strip_old_thinking(conv, keep_messages=1)
    assert n_messages == 2 and n_chars > 200
    assistants = [t for t in conv.messages if isinstance(t, loop_conversation.AssistantMessage)]
    kinds = [[b["type"] for b in t.raw_content] for t in assistants]
    assert kinds == [["text"], ["text"], ["thinking", "text"]]
    # Idempotent: nothing left to strip on the older messages.
    assert compaction_window.strip_old_thinking(conv, keep_messages=1) == (0, 0)


def test_strip_thinking_preserves_tool_use_pairing() -> None:
    conv = loop_conversation.Conversation()
    conv.notice("task")
    conv.assistant(
        [
            {"type": "thinking", "thinking": "hmm"},
            {"type": "tool_use", "id": "t1", "name": "read_file", "input": {"path": "a"}},
        ]
    )
    last = conv.messages[-1]
    conv.results(
        [
            loop_conversation.ToolResultItem(
                tool_use_id="t1",
                content="body",
                for_call=last.tool_uses[0],  # pyrefly: ignore[missing-attribute]
            )
        ]
    )
    conv.assistant([{"type": "text", "text": "done"}])
    removed = conv.strip_thinking(1)
    assert removed > 0
    wire = conv.to_wire()
    # The tool_use block and its result still pair on the wire.
    assert any(
        b.get("type") == "tool_use" and b.get("id") == "t1"
        for m in wire
        if isinstance(m.get("content"), list)
        for b in m["content"]
    )


def test_restart_summary_parser_ignores_marker_text_inside_a_pin() -> None:
    """The restart summary parser ignores the restart label inside a verbatim operator pin."""
    from agent6.prompts import compaction

    notice = compaction.context_restart_notice(
        "run", pins=("Preserve PROGRESS SUMMARY:\nverbatim",), summary="actual prior progress"
    )
    summary = "actual prior progress"
    assert compaction.progress_summary_from_notice(notice) == summary


def test_restart_notice_re_shows_the_operator_rulings() -> None:
    """A compaction restart re-shows decisions.md between the pins and the summary."""
    from agent6.prompts import compaction

    notice = compaction.context_restart_notice(
        "run", pins=("pin one",), decisions="- Q: modal?\n  A: no"
    )
    head, rulings, summary = notice.partition("OPERATOR RULINGS (recorded, still binding):")
    assert "pin one" in head and rulings and "- Q: modal?\n  A: no" in summary
    assert summary.index("A: no") < summary.index("PROGRESS SUMMARY")
    assert "OPERATOR RULINGS" not in compaction.context_restart_notice("run")


def test_a_refused_checkoff_id_does_not_drop_the_rest(tmp_path: pathlib.Path) -> None:
    """A refused check-off id does not drop the ids and new tasks after it."""
    from unittest import mock

    from agent6.config import model as config_model
    from agent6.graph import curator as graph_curator
    from agent6.graph import models
    from agent6.harness import loop
    from agent6.sessions import layout

    def draft(title: str) -> models.TaskNodeDraft:
        return models.TaskNodeDraft(title=title, depends_on=(), created_by="planner")

    curator = graph_curator.GraphCurator(
        layout.SessionLayout(state_dir=tmp_path / ".agent6", session_id="run1")
    )
    root = curator.add_subtask(models.AddSubtaskIntent(parent_id=None, draft=draft("run root")))
    container = curator.add_subtask(
        models.AddSubtaskIntent(parent_id=root.id, draft=draft("container"))
    )
    curator.add_subtask(models.AddSubtaskIntent(parent_id=container.id, draft=draft("open child")))
    done = curator.add_subtask(models.AddSubtaskIntent(parent_id=root.id, draft=draft("finished")))
    wf = loop.Harness(
        chain=run_chain.RunChain(tmp_path),
        config=config_model.Config(),
        provider=mock.MagicMock(),
        dispatcher=mock.MagicMock(
            last_verification=None, execution_id="execution", verify_withheld=False
        ),
        logger=lambda _m: None,
        mode="run",
        curator=curator,
    )
    valid = {nid for nid, node in curator.nodes().items() if node.parent_id is not None}
    summary = (
        "progress so far\n\n```checkoff\n"
        f'{{"completed_ids": ["{container.id}", "{done.id}"],'
        ' "new_tasks": ["a newly discovered task"]}\n```\n'
    )

    driver.apply_checkoff(
        wf.compaction_context(
            loop_conversation.Conversation(),
            loop_state.LoopState("task", 0, root_task_id=root.id),
            [],
        ),
        summary,
        valid_ids=valid,
    )

    nodes = curator.nodes()
    assert nodes[container.id].status != "passed"  # the container refusal stands
    assert nodes[done.id].status == "passed"
    assert "a newly discovered task" in {node.title for node in nodes.values()}


@pytest.mark.parametrize("media_type", ["image/png", "application/pdf"])
def test_compaction_elides_delivered_images_without_gisting_pixels(media_type: str) -> None:
    """Image context is reserved separately, and only delivered images may be elided."""
    conv = loop_conversation.Conversation()
    image = kinds.MediaAttachment(b"pixels" * 20000, media_type, "page.png")
    for tid in ("old", "fresh"):
        assistant = conv.assistant(
            [{"type": "tool_use", "id": tid, "name": "read_file", "input": {"path": "page.png"}}]
        )
        conv.results(
            [loop_conversation.ToolResultItem(tid, image.summary(), assistant.tool_uses[0], image)]
        )
    text_size = sum(len(c) for c in _result_contents(conv))
    assert compaction_window.context_chars(conv) >= text_size + 2 * 6400
    gister = mock.Mock()
    stats = compaction_rules.compact_old_tool_results(
        conv, max_total_bytes=100, keep_recent=0, gister=gister
    )
    assert len(stats.elided_calls) == 1
    old, fresh = conv.messages[1], conv.messages[3]
    assert isinstance(old, loop_conversation.UserMessage) and isinstance(
        fresh, loop_conversation.UserMessage
    )
    assert isinstance(old.items[0], loop_conversation.ToolResultItem)
    assert old.items[0].attachment is None and "page.png" in old.items[0].content
    assert isinstance(fresh.items[0], loop_conversation.ToolResultItem)
    assert fresh.items[0].attachment is image
    gister.assert_not_called()


def test_recovered_summary_keeps_quoted_headings_and_whitespace() -> None:
    from agent6.prompts import compaction

    prose = "  quoted PROGRESS SUMMARY:\nlast line\n"
    restart = compaction.unsigned_summary_notice(prose)
    assert compaction.progress_summary_from_notice(restart) == prose
    assert restart.endswith('<harness topic="summary">PROGRESS SUMMARY:\n' + prose + "</harness>")
    cleared = compaction.context_restart_notice("run", truncated=True, pins=(restart,))
    assert compaction.progress_summary_from_notice(cleared) == ""

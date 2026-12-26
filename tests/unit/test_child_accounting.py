from __future__ import annotations

import pytest

from agent6 import budget, budget_children, budget_summary, budget_usage, token_usage


def test_a_continued_child_charges_only_its_new_usage() -> None:
    """Cumulative child readings do not charge its stopped execution twice."""
    tracker = budget.BudgetTracker(max_usd=10, max_tokens_fallback=1000, max_plan_points=-1)
    prior = budget_usage.UsageSettlement(
        usd=2, usd_partial=False, tokens=100, model_tokens=token_usage.TokenCounts(90, 10)
    )
    budget_children.settle_child(tracker, "child", prior)
    budget_children.child_execution(tracker, "child", "child:1", prior)
    later = budget_usage.UsageSettlement(
        usd=3, usd_partial=False, tokens=150, model_tokens=token_usage.TokenCounts(120, 30)
    )
    budget_children.note_running(tracker, "child", later)
    assert tracker.available().usd == 7
    assert tracker.available().tokens == 850
    budget_children.settle_child(tracker, "child", later)
    budget_children.settle_child(tracker, "child", later)
    assert tracker.available().usd == 7
    assert tracker.available().tokens == 850
    assert tracker.snapshot().settled_children == frozenset({"child", "child:1"})
    assert "Children: in=120 out=30" in budget_summary.format_summary(tracker)
    budget_children.child_execution(tracker, "child", "child:2", later)
    budget_children.settle_child(
        tracker, "child", budget_usage.UsageSettlement(usd=4, usd_partial=False, tokens=200)
    )
    assert tracker.available().usd == 6
    assert tracker.available().tokens == 800
    assert "Children: in=unreported out=unreported" in budget_summary.format_summary(tracker)


def test_recovery_charges_only_the_unaccounted_child_execution() -> None:
    """An earlier settlement key cannot suppress a continued child's new charge."""
    tracker = budget.BudgetTracker(max_usd=10, max_tokens_fallback=1000, max_plan_points=-1)
    prior = budget_usage.UsageSettlement(usd=2, usd_partial=False, tokens=100)
    budget_children.mark_settled(tracker, ["child"])
    budget_children.child_execution(tracker, "child", "child:1", prior)
    budget_children.settle_child(
        tracker, "child", budget_usage.UsageSettlement(usd=3, usd_partial=False, tokens=150)
    )
    assert tracker.available().usd == 9
    assert tracker.available().tokens == 950
    replay = budget.BudgetTracker(max_usd=10, max_tokens_fallback=1000, max_plan_points=-1)
    budget_children.mark_settled(replay, ["child", "child:1"])
    budget_children.child_execution(replay, "child", "child:1", prior)
    budget_children.settle_child(
        replay, "child", budget_usage.UsageSettlement(usd=3, usd_partial=False, tokens=150)
    )
    assert replay.available().usd == 10


@pytest.mark.parametrize(
    ("children", "unknown", "ran"),
    [
        (token_usage.ZERO, 0, False),
        (token_usage.TokenCounts(1, 0), 0, True),
        (token_usage.TokenCounts(0, 1), 0, True),
        (token_usage.UNKNOWN, 0, True),
        (token_usage.TokenCounts(0, None), 0, True),
        (token_usage.ZERO, 1, True),
    ],
)
def test_the_parent_and_its_children_print_apart_only_once_a_child_ran(
    children: token_usage.TokenCounts, unknown: int, ran: bool
) -> None:
    """Every session ended on `Parent` with the total's own counts and `Children: in=0 out=0`.

    An unreported count is not zero, and neither is a child whose usage is unknown.
    """
    counts = token_usage.TokenBreakdown(token_usage.TokenCounts(30, 15), children)
    lines = counts.lines(unknown=unknown)
    names = [line.partition(":")[0] for line in lines]
    assert names == ["Parent", "Children", "Total"][0 if ran else 2 :]
    assert lines[-1] == f"Total: {counts.total.label()}"

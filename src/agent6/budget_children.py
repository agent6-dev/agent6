# SPDX-License-Identifier: Apache-2.0
"""Charge running and settled children to their parent's budget."""

from __future__ import annotations

import dataclasses
from collections.abc import Iterable
from typing import TYPE_CHECKING

from agent6 import budget_usage, credit_usage

if TYPE_CHECKING:
    from agent6 import budget

# Child updates must fold the plan readings and check every cap before releasing the lock.


def child_execution(
    tracker: budget.BudgetTracker, child: str, key: str, prior: budget_usage.UsageSettlement
) -> None:
    """Register a continued child's accounting key and already charged usage.

    Args:
        tracker: The parent execution's budget.
        child: The child's session id, as its watch and settlement use it.
        key: The durable key for this continuation's settlement.
        prior: The cumulative usage charged before this execution started.
    """
    with tracker.lock:
        tracker.child_executions[child] = budget_usage.ChildAccount(key, prior)


def child_reading(
    tracker: budget.BudgetTracker, child: str, usage: budget_usage.UsageSettlement
) -> tuple[str, budget_usage.UsageSettlement]:
    """Return a child's accounting key and new spend, with the lock held.

    Args:
        tracker: The parent execution's budget.
        child: The child's session id.
        usage: Its cumulative usage across executions.

    Returns:
        The key and usage beyond its continuation's baseline.
    """
    account = tracker.child_executions.get(child)
    if account is None:
        return child, usage
    prior_readings = set(account.prior.credit_readings)
    return account.key, dataclasses.replace(
        usage,
        usd=max(0.0, usage.usd - account.prior.usd),
        usd_observed_credits=max(
            0.0, usage.usd_observed_credits - account.prior.usd_observed_credits
        ),
        credit_readings=tuple(r for r in usage.credit_readings if r not in prior_readings),
        tokens=max(0, usage.tokens - account.prior.tokens),
        model_tokens=usage.model_tokens.since(account.prior.model_tokens),
    )


def note_running(
    tracker: budget.BudgetTracker, child: str, usage: budget_usage.UsageSettlement
) -> None:
    """Count a running child's spend so far against the caps, replacing its last reading.

    The reading is the child's cumulative usage, its own running children included, so each
    call replaces the one before. Its plan readings fold through the window rule the
    run's own readings use.

    Args:
        tracker: The parent execution's budget.
        child: The child's session id.
        usage: What the child has used so far.
    """
    with tracker.lock:
        child, usage = child_reading(tracker, child, usage)
        if child in tracker.charged_children:
            return
        tracker.running[child] = usage
        tracker.credits.observe(
            usage.credit_readings, origins=tracker.recovered_children.get(child)
        )
        provider = ""
        for provider, plan in usage.plan_readings:
            tracker._note_plan_usage(provider, plan)  # pyrefly: ignore[protected-access]
        tracker._check_fallback_locked()  # pyrefly: ignore[protected-access]
        tracker._check_ceilings(provider)  # pyrefly: ignore[protected-access]


def restore_child_credits(
    tracker: budget.BudgetTracker,
    child: str,
    account: str,
    origin: int,
    readings: set[credit_usage.Reading],
) -> None:
    """Bind one account in the recovered settlement to its recorded series.

    Args:
        tracker: The parent execution's budget.
        child: The settlement key, including the sequence for a continuation.
        account: The account the child observed.
        origin: The execution that started this account series.
        readings: The balances already journaled for the series.
    """
    with tracker.lock:
        tracker.recovered_children.setdefault(child, {})[account] = origin
        tracker.credits.restore(origin, account, readings)


def mark_settled(tracker: budget.BudgetTracker, children: Iterable[str]) -> None:
    """Take children an earlier execution of the session charged as settled.

    Their usage is inside the session's banked spend, so this tracker charges none of it.

    Args:
        tracker: The parent execution's budget.
        children: The children's session ids.
    """
    with tracker.lock:
        tracker.charged_children.update(children)


def settle_child(
    tracker: budget.BudgetTracker, child: str, usage: budget_usage.UsageSettlement | None
) -> None:
    """Charge a child's final usage once; unknown usage leaves its last reading counted.

    Idempotent per child: a second settlement changes nothing. The plan readings fold
    through the window rule the run's own readings use, so movement two children both saw
    counts once.

    Args:
        tracker: The parent execution's budget.
        child: The child's session id.
        usage: What the child used; None when it ended with its usage unknown.
    """
    with tracker.lock:
        if usage is None:
            if child not in tracker.charged_children:
                tracker.unknown_children.add(child)
            return
        tracker.unknown_children.discard(child)
        child, usage = child_reading(tracker, child, usage)
        if child in tracker.charged_children:
            return
        tracker.running.pop(child, None)
        tracker.children_usd += usage.additive_usd
        tracker.children_unpriced |= usage.usd_partial and not usage.cut_off
        tracker.child_cut_off |= usage.cut_off
        tracker.children_io += usage.model_tokens
        tracker.unmetered_tokens += max(usage.tokens, 0)
        tracker.charged_children.add(child)
        tracker.credits.observe(
            usage.credit_readings, origins=tracker.recovered_children.get(child)
        )
        provider = ""
        for provider, plan in usage.plan_readings:
            tracker._note_plan_usage(provider, plan)  # pyrefly: ignore[protected-access]
        tracker._check_fallback_locked()  # pyrefly: ignore[protected-access]
        tracker._check_ceilings(provider)  # pyrefly: ignore[protected-access]

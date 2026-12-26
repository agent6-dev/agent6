# SPDX-License-Identifier: Apache-2.0
"""Describe budget readings, settlements and costs shared across surfaces."""

from __future__ import annotations

import dataclasses
import decimal
import math
import time
from typing import Any

from agent6 import credit_usage, kinds, token_usage


@dataclasses.dataclass(frozen=True, slots=True)
class PlanWindow:
    """One rate-limit window of a subscription plan.

    Attributes:
        name: The backend's label: `primary`, `secondary`, a per-model family.
        used_percent: Percent of the included allowance used.
        window_minutes: The window's length; 0 when the backend gave none.
        resets_at: When the window resets, as a Unix time.
    """

    name: str
    used_percent: float
    window_minutes: int
    resets_at: float


# Purchased credits sell in 1,000-credit packs at $40.
CREDITS_PER_USD = 25


@dataclasses.dataclass(frozen=True, slots=True)
class PlanUsage:
    """One plan-usage reading from a subscription provider.

    Every percent-of-plan reading means the binding window, the one closest to its cap.

    Attributes:
        windows: Every window the backend reported, the primary first.
        has_credits: The account holds purchased credits, drawn on past the included
            window: real money.
        credits_unlimited: The credits are unlimited.
        credits_balance: The balance as the backend sent it.
        account_id: The account that owns the balance; empty when the backend names none.
        observed_ns: When the observer received the reading, in Unix nanoseconds.
        limit_reached: The backend's own verdict that a window is exhausted.
    """

    windows: tuple[PlanWindow, ...]
    has_credits: bool = False
    credits_unlimited: bool = False
    credits_balance: str = ""
    limit_reached: bool = False
    account_id: str = ""
    observed_ns: int = dataclasses.field(default_factory=time.time_ns, compare=False)

    @classmethod
    def single(
        cls,
        used_percent: float,
        window_minutes: int,
        resets_at: float,
        *,
        secondary_used_percent: float | None = None,
        **rest: Any,
    ) -> PlanUsage:
        """Return a reading with one primary window and an optional secondary.

        Args:
            used_percent: The primary window's used percent.
            window_minutes: The primary window's length.
            resets_at: When the primary window resets.
            secondary_used_percent: The secondary window's used percent, when reported.
            **rest: The remaining fields.

        Returns:
            The reading.
        """
        windows = [PlanWindow("primary", used_percent, window_minutes, resets_at)]
        if secondary_used_percent is not None:
            windows.append(PlanWindow("secondary", secondary_used_percent, 0, resets_at))
        return cls(windows=tuple(windows), **rest)

    @property
    def binding(self) -> PlanWindow:
        """The window closest to its cap: the one that stops the next call."""
        return max(self.windows, key=lambda w: w.used_percent)

    @property
    def used_percent(self) -> float:
        """The binding window's used percent."""
        return self.binding.used_percent

    @property
    def window_minutes(self) -> int:
        """The binding window's length."""
        return self.binding.window_minutes

    @property
    def resets_at(self) -> float:
        """When the binding window resets."""
        return self.binding.resets_at

    @property
    def window_exhausted(self) -> bool:
        """Whether the next call draws past the included allowance."""
        return self.limit_reached or self.used_percent >= 100.0

    @property
    def credits_usd(self) -> float | None:
        """The purchased-credit balance in dollars; a bare number is credits, converted."""
        raw = self.credits_balance.strip()
        try:
            balance = decimal.Decimal(raw.removeprefix("$").replace(",", ""))
            if not balance.is_finite() or balance < 0:
                return None
            usd = float(balance if raw.startswith("$") else balance / CREDITS_PER_USD)
        except decimal.DecimalException:
            return None
        return usd if math.isfinite(usd) and (usd != 0 or balance == 0) else None


@dataclasses.dataclass(slots=True)
class ModelUsage:
    """One route's usage totals: the tracker's live counters, and a snapshot row when copied.

    Attributes:
        input_tokens: Input tokens over every call.
        output_tokens: Output tokens over every call.
        cache_read_tokens: Cache-read tokens over every call.
        cache_write_tokens: Cache-write tokens over every call.
        calls: How many calls.
        reported_cost_usd: The sum of provider-reported per-call cost, authoritative
            for the calls that carried one.
        reported_calls: How many calls carried a reported cost or a plan reading.
        estimated_cost_usd: The calls priced from a matching quote, at each call's rates.
        estimated_calls: The number of calls priced that way.
        price_source: The listing route behind those estimates.
        cache_assumed: Cache tokens used the fallback cache rates.
        served_models: Reported models that differed from the requested id.
        percent_metered: A plan reading metered a call under this route.
        web_searches: Hosted web searches the provider billed over every call.
        search_fee_unpriced: A search ran on a priced call whose listing gave no search rate.
    """

    input_tokens: int = 0
    output_tokens: int = 0
    cache_read_tokens: int = 0
    cache_write_tokens: int = 0
    served_models: frozenset[str] = frozenset()
    calls: int = 0
    reported_cost_usd: float = 0.0
    reported_calls: int = 0
    estimated_cost_usd: float = 0.0
    estimated_calls: int = 0
    price_source: kinds.ModelRoute | None = None
    cache_assumed: bool = False
    percent_metered: bool = False
    web_searches: int = 0
    search_fee_unpriced: bool = False


@dataclasses.dataclass(frozen=True, slots=True)
class ModelCost:
    """One route's resolved cost.

    Attributes:
        usd: The figure.
        reported: Provider-reported dollars fed it.
        estimated: A price-table estimate fed it.
        partial: Some calls were priced by neither, so the figure is a lower bound.
        cache_assumed: Cache tokens were priced by the multipliers, not a listed rate.
        search_unpriced: A hosted search's fee was priced by nothing, which also makes the
            figure a lower bound.
    """

    usd: float
    reported: bool
    estimated: bool
    partial: bool = False
    cache_assumed: bool = False
    search_unpriced: bool = False


def format_usd(usd: float, *, partial: bool = False) -> str:
    """Return a dollar figure as every surface prints it.

    Args:
        usd: The figure.
        partial: The figure is a known under-estimate, marked with a leading "~".

    Returns:
        `$0` for nothing spent, `$?` for a lower bound of nothing, an unknown cost; cents from
        one cent up, four decimals below it, so a sub-cent spend is never $0.00.
    """
    if not usd:
        return "$?" if partial else "$0"
    mark = "~" if partial else ""
    return f"{mark}${usd:.2f}" if usd >= 0.01 else f"{mark}${usd:.4f}"


def billed_apart_from_plan(t: ModelUsage) -> bool:
    """Return whether a plan-metered bucket also holds calls that cost money.

    A route can carry both plan readings and dollar charges.

    Args:
        t: The bucket.

    Returns:
        True when it holds a reported cost or unreported tokens.
    """
    return bool(t.reported_cost_usd or t.reported_calls < t.calls)


def model_cost_usd(t: ModelUsage) -> ModelCost | None:
    """Return the known dollars and whether any call in the total was unpriced."""
    priced = t.reported_calls + t.estimated_calls
    if not priced:
        return None
    return ModelCost(
        t.reported_cost_usd + t.estimated_cost_usd,
        reported=t.reported_calls > 0,
        estimated=t.estimated_calls > 0,
        partial=priced < t.calls,
        cache_assumed=t.cache_assumed,
        search_unpriced=t.search_fee_unpriced,
    )


@dataclasses.dataclass(frozen=True, slots=True)
class BudgetAllowance:
    """One allowance in the three currencies, each with the cap's meaning.

    Attributes:
        usd: The USD cap: -1 unlimited, 0 refuse, > 0 the amount.
        tokens: The fallback-token cap, the same way.
        plan_points: The plan percentage-point cap, the same way.
    """

    usd: float
    tokens: int
    plan_points: float


@dataclasses.dataclass(frozen=True, slots=True)
class UsageSettlement:
    """What a child used, as its parent charges it.

    Attributes:
        usd: The child's cumulative USD cap reading, including observed credit movement.
        usd_observed_credits: The part of `usd` that the parent folds from balances instead.
        credit_readings: Balances observed in the subtree, with their original times.
        usd_partial: Some of the child's calls were unpriced or cut off, so `usd` is a lower
            bound.
        cut_off: The one call `usd` leaves out is the last, which the child's stop cut off.
        tokens: The child's fallback-ledger tokens.
        plan_readings: The provider entry and reading of each plan observation the child
            made, oldest first: account-global movement the parent folds, not spend.
        model_tokens: Fresh input and output across the child and its settled children.
    """

    usd: float
    usd_partial: bool
    tokens: int
    plan_readings: tuple[tuple[str, PlanUsage], ...] = ()
    model_tokens: token_usage.TokenCounts = token_usage.UNKNOWN
    usd_observed_credits: float = 0.0
    credit_readings: tuple[credit_usage.Reading, ...] = ()
    cut_off: bool = False

    @property
    def additive_usd(self) -> float:
        """The dollars charged whole, excluding movement the parent observes itself."""
        return max(0.0, self.usd - self.usd_observed_credits)


@dataclasses.dataclass(frozen=True, slots=True)
class ChildAccount:
    """A continued child's settlement key and already charged usage.

    Attributes:
        key: The durable settlement key for this continuation.
        prior: The cumulative usage before the continuation.
    """

    key: str
    prior: UsageSettlement


@dataclasses.dataclass(frozen=True, slots=True)
class PlanSpend:
    """One subscription plan's latest reading and observed window movement.

    Attributes:
        usage: The latest reading.
        observed_points: Accumulated window movement in percentage points, including other
            consumers.
    """

    usage: PlanUsage
    observed_points: float


@dataclasses.dataclass(frozen=True, slots=True)
class BudgetSnapshot:
    """A point-in-time copy of a tracker's counters.

    Attributes:
        input_total: Input tokens over every call.
        output_total: Output tokens over every call.
        cache_read_total: Cache-read tokens over every call.
        cache_write_total: Cache-write tokens over every call.
        unmetered_tokens: Tokens of the calls the fallback ledger counts.
        max_usd: The USD cap.
        max_tokens_fallback: The fallback token cap.
        max_plan_points: The plan percentage-point cap.
        plans: One entry per provider entry that reported a plan, the latest last.
        plan_binding: The provider entry and window that moved most, such as
            `claude, 7-day window`; "" without a reading.
        exhausted: A ledger crossed its cap.
        exhausted_reason: Why, or "".
        per_model: The usage totals by provider/model route.
        usd_own_calls: The cost of this execution's priced calls, excluding children and balances.
        usd_partial: Unpriced calls, search fees or a call a child's stop cut off make the USD
            reading a lower bound.
        search_fee_unpriced: A hosted search's fee is among what `usd_partial` leaves out.
        children_unpriced: A settled child's unpriced calls are among it.
        child_cut_off: A call a settled child's stop cut off is among it.
        usd_observed_credits: The credit declines charged to this execution's cap.
        credits: The unpublished balance observations and their parent executions.
        credit_reading_count: How many balance readings the credit ledger keeps.
        usd_running_children: The running children's USD outside the credit series. The cap
            holds it until settlement.
        tokens_running_children: Their fallback tokens so far, the same way.
        usd_settled_children: What the settled children spent, inside the USD total.
        available: What is left to spend in each currency, running children taken out, with the
            cap's meaning.
        settled_children: Child sessions charged to this execution's cumulative totals.
        child_model_tokens: Fresh input and output charged through those settlements.
        unknown_children: Ended child sessions whose usage is unknown, so none is charged.
    """

    input_total: int
    output_total: int
    cache_read_total: int
    cache_write_total: int
    unmetered_tokens: int
    max_usd: float
    max_tokens_fallback: int
    max_plan_points: float
    plans: dict[str, PlanSpend]
    plan_binding: str
    exhausted: bool
    exhausted_reason: str
    per_model: dict[kinds.ModelRoute, ModelUsage]
    usd_own_calls: float
    usd_partial: bool
    search_fee_unpriced: bool
    usd_observed_credits: float
    credits: credit_usage.Batch
    credit_reading_count: int
    usd_running_children: float
    tokens_running_children: int
    usd_settled_children: float
    available: BudgetAllowance
    settled_children: frozenset[str] = frozenset()
    child_model_tokens: token_usage.TokenCounts = token_usage.ZERO
    unknown_children: frozenset[str] = frozenset()
    children_unpriced: bool = False
    child_cut_off: bool = False

    @property
    def usd_total(self) -> float:
        """The USD cap reading, outside the running child hold."""
        return self.usd_own_calls + self.usd_settled_children + self.usd_observed_credits

    @property
    def web_searches(self) -> int:
        """The hosted web searches billed on this tracker's own calls."""
        return sum(usage.web_searches for usage in self.per_model.values())

    @property
    def plan_latest(self) -> PlanUsage | None:
        """The last plan reading any provider reported."""
        return next(reversed(self.plans.values())).usage if self.plans else None

    @property
    def plan_observed_points(self) -> float:
        """The movement observed this run on the plan that moved most, what the cap bounds."""
        return max((spend.observed_points for spend in self.plans.values()), default=0.0)


def format_plan_window(window: PlanWindow, windows: tuple[PlanWindow, ...]) -> str:
    """Label a window by duration, distinguishing equal durations by their keys' suffixes.

    Args:
        window: The window to label.
        windows: The provider's reported windows, including this window.

    Returns:
        The duration with a distinguishing suffix when durations collide.
    """
    minutes = window.window_minutes
    if minutes >= 1440:
        duration = f"{minutes / 1440:g}-day "
    elif minutes >= 60:
        duration = f"{minutes / 60:g}-hour "
    elif minutes > 0:
        duration = f"{minutes}-minute "
    else:
        duration = ""
    names = {w.name for w in windows if w.window_minutes == minutes}
    suffix = ""
    if len(names) > 1:
        parts = [name.split("_") for name in names]
        common = 0
        for words in zip(*parts, strict=False):
            if len(set(words)) != 1:
                break
            common += 1
        distinguishing = "_".join(window.name.split("_")[common:])
        if distinguishing:
            suffix = f" ({distinguishing})"
    return f"{duration}window{suffix}"


def format_plan_reading(route: str, usage: PlanUsage) -> str:
    """Return a plan's reading with no observed movement, as a group prints its children's newest.

    Args:
        route: The provider entry's name.
        usage: The reading.

    Returns:
        The line.
    """
    resets_h = max(0.0, (usage.resets_at - time.time()) / 3600)
    return (
        f"plan usage ({route}): {usage.used_percent:g}% of the"
        f" {format_plan_window(usage.binding, usage.windows)} (resets in {resets_h:.0f}h)"
    )


def format_plan_usage(route: str, spend: PlanSpend, max_plan_points: float) -> str:
    """Return the plan-usage line every surface prints for one provider entry.

    Args:
        route: The provider entry.
        spend: Its latest reading and observed window movement.
        max_plan_points: The cap the observed movement is printed against; -1 prints none.

    Returns:
        The line.
    """
    plan = spend.usage
    cap = "" if max_plan_points == -1 else f" of max_plan_points {max_plan_points:g}"
    resets_h = max(0.0, (plan.resets_at - time.time()) / 3600)
    return (
        f"plan usage ({route}): {plan.used_percent:g}% of the"
        f" {format_plan_window(plan.binding, plan.windows)}"
        f" (window moved ~{spend.observed_points:g} points{cap} during this run;"
        f" resets in {resets_h:.0f}h)"
        + (
            f"; purchased credits balance {plan.credits_balance or 'present'}"
            if plan.has_credits and not plan.credits_unlimited
            else ""
        )
    )

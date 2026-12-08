# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""Meter spend and stop it hard at a cap.

A tracker counts from the session's start or its latest resume and never persists, so a
resume gets a full ceiling again: a circuit breaker against runaway spend, not a ledger across a
task. Once a ledger crosses its cap the next provider call raises
`BudgetExceededError`, and the process exits with its own exit code.

Every call is bounded in one currency. A call the meter can price (a reported
cost, else price times tokens at the model's fetched rates, cache tokens
included) counts against `max_usd`; a call carrying a plan reading counts
percentage points against `max_plan_points`; a call with neither counts its tokens
against `max_tokens_fallback`. Each cap: -1 unlimited, 0 refuse that ledger, >
0 the cap.

Running children share the remaining allowance. Settlement charges each child once, with its
plan readings folded through the same high-water rule as the parent's own.
"""

from __future__ import annotations

import dataclasses
import decimal
import hashlib
import math
import threading
import time
from collections.abc import Callable, Iterable, Mapping
from typing import Any

from agent6 import credit_usage, kinds, terminal, token_usage
from agent6.config import provider_config
from agent6.models import pricing

# No static price table: an unknown price is honest, an outdated hardcoded one is wrong.


# A reported reset time that moves later by more than this is a new window; the backend's
# times jitter by a second between readings.
RESET_SLACK_S = 60.0


class BudgetExceededError(Exception):
    """A configured limit is exceeded; raised by `BudgetTracker.check`."""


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
_CREDITS_PER_USD = 25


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
            usd = float(balance if raw.startswith("$") else balance / _CREDITS_PER_USD)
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
class _ModelCost:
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


def _billed_apart_from_plan(t: ModelUsage) -> bool:
    """Return whether a plan-metered bucket also holds calls that cost money.

    A route can carry both plan readings and dollar charges.

    Args:
        t: The bucket.

    Returns:
        True when it holds a reported cost or unreported tokens.
    """
    return bool(t.reported_cost_usd or t.reported_calls < t.calls)


def _model_cost_usd(t: ModelUsage) -> _ModelCost | None:
    """Return the known dollars and whether any call in the total was unpriced."""
    priced = t.reported_calls + t.estimated_calls
    if not priced:
        return None
    return _ModelCost(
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
        usd_partial: Some of the child's calls were unpriced, so `usd` is a lower bound.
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
        exhausted: A ledger crossed its cap.
        exhausted_reason: Why, or "".
        per_model: The usage totals by provider/model route.
        usd_own_calls: The cost of this execution's priced calls, excluding children and balances.
        usd_partial: Unpriced calls or search fees make the USD reading a lower bound.
        search_fee_unpriced: A hosted search's fee is among what `usd_partial` leaves out.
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


@dataclasses.dataclass(slots=True)
class BudgetTracker:
    """The thread-safe spend accumulator; every call is bounded in one currency.

    The call that brings a ledger to or over its cap trips `BudgetExceededError` on
    the next `check`, so one call may cross the line and no further call is issued.
    `max_plan_points` meters observed movement: the rise in the account's reported used percent
    across this run's readings, accumulated across window resets; a window counts as reset
    when its reported reset time moves later by more than `RESET_SLACK_S`, and a lower
    reading whose reset time has not moved is out of order and counts nothing. The reading
    is account-global, so it includes other runs' spend. The sum can pass 100 and belongs to
    no single window, so every surface prints it in points (`3pt`), never as a percent of the plan.
    `settle` reads each metered plan once more, so the run's last calls count.

    Attributes:
        max_usd: The USD cap; required, so the tracker never carries its own default.
        max_tokens_fallback: The fallback token cap.
        max_plan_points: The plan percentage-point cap.
        providers: The entries whose listings price the configured routes.
        journal_lock: Orders cumulative meter snapshots and their appends across writers.
        allow_plan_overage: Whether a call may use purchased credits or extra usage after
            the included plan window is spent; an omitted value is the safe one.
    """

    max_usd: float
    max_tokens_fallback: int
    max_plan_points: float
    allow_plan_overage: bool = False
    providers: Mapping[str, provider_config.ProviderEntry] = dataclasses.field(default_factory=dict)
    journal_lock: threading.RLock = dataclasses.field(
        default_factory=threading.RLock, init=False, repr=False
    )
    _lock: threading.Lock = dataclasses.field(default_factory=threading.Lock)
    _quotes: dict[tuple[kinds.ModelRoute, str | None], pricing.Quote | None] = dataclasses.field(
        default_factory=dict
    )
    _per_model: dict[kinds.ModelRoute, ModelUsage] = dataclasses.field(default_factory=dict)
    _input_total: int = 0
    _output_total: int = 0
    _cache_read_total: int = 0
    _cache_write_total: int = 0
    _unmetered_tokens: int = 0
    _exceeded_reason: str = ""
    # Provider entry to its latest plan reading, the most recently reported last.
    _plans: dict[str, PlanUsage] = dataclasses.field(default_factory=dict)
    # Per (provider entry, window): the high-water reading, and the movement observed this run.
    _plan_last_window: dict[tuple[str, str], PlanWindow] = dataclasses.field(default_factory=dict)
    _plan_observed_by_window: dict[tuple[str, str], float] = dataclasses.field(default_factory=dict)
    # Provider entry to its plan reader, the request the preflight makes.
    _plan_readers: dict[str, Callable[[], PlanUsage | None]] = dataclasses.field(
        default_factory=dict
    )
    _settled: bool = False
    # Purchased credits seen leaving each account this run, in dollars; folds into the USD meter.
    _credits: credit_usage.Ledger = dataclasses.field(default_factory=credit_usage.Ledger)
    # Each recovered child uses the series its launching execution recorded for each account.
    _recovered_children: dict[str, dict[str, int]] = dataclasses.field(default_factory=dict)
    # The spend the settled children's usage charged, and each running child's last reading.
    _children_usd: float = 0.0
    _children_partial: bool = False
    _children_io: token_usage.TokenCounts = token_usage.ZERO
    _charged_children: set[str] = dataclasses.field(default_factory=set)
    _unknown_children: set[str] = dataclasses.field(default_factory=set)
    _running: dict[str, UsageSettlement] = dataclasses.field(default_factory=dict)
    _child_executions: dict[str, ChildAccount] = dataclasses.field(default_factory=dict)

    def record(
        self,
        *,
        route: kinds.ModelRoute,
        input_tokens: int,
        output_tokens: int,
        cache_read_tokens: int,
        cache_write_tokens: int,
        cost_usd: float | None = None,
        serving: kinds.Serving = kinds.UNREPORTED,
        plan_usage: PlanUsage | None = None,
        web_searches: int = 0,
    ) -> None:
        """Add one provider response's usage to the running totals.

        Args:
            route: The requested provider and model.
            serving: The serving facts the backend reported.
            input_tokens: The call's input tokens.
            output_tokens: The call's output tokens.
            cache_read_tokens: The call's cache-read tokens.
            cache_write_tokens: The call's cache-write tokens.
            cost_usd: The provider-reported cost, including zero; None uses a table price,
                or the fallback ledger when there is none.
            plan_usage: A plan reading, which meters the call in percentage points at an
                authoritative $0; a call that would use purchased credits or extra usage
                refuses unless `allow_plan_overage` is set.
            web_searches: The hosted web searches the provider billed for the call. A
                reported cost or a plan reading already covers their fee; a table price adds
                the listing's search rate, and without one the fee stays unpriced.
        """
        with self._lock:
            # A negative count from a gateway would subtract from the ledger, so signs are clamped.
            input_tokens = max(input_tokens, 0)
            output_tokens = max(output_tokens, 0)
            cache_read_tokens = max(cache_read_tokens, 0)
            cache_write_tokens = max(cache_write_tokens, 0)
            if cost_usd is not None:
                cost_usd = max(cost_usd, 0.0)
            totals = self._per_model.setdefault(route, ModelUsage())
            metered = True
            totals.input_tokens += input_tokens
            totals.output_tokens += output_tokens
            totals.cache_read_tokens += cache_read_tokens
            totals.cache_write_tokens += cache_write_tokens
            totals.calls += 1
            totals.web_searches += max(web_searches, 0)
            if serving.model and serving.model != route.model:
                totals.served_models |= {serving.model}
            if plan_usage is not None:
                totals.reported_calls += 1
                totals.percent_metered = True
                self._note_plan_usage(route.provider, plan_usage)
            elif cost_usd is not None:
                totals.reported_cost_usd += cost_usd
                totals.reported_calls += 1
            else:
                quote = self._call_quote(route, serving)
                metered = quote is not None
                if quote is not None:
                    totals.price_source = quote.source
                    totals.estimated_calls += 1
                    totals.estimated_cost_usd += quote.rates.estimate(
                        input_tokens, output_tokens, cache_read_tokens, cache_write_tokens
                    )
                    totals.cache_assumed |= bool(
                        (cache_read_tokens and quote.rates.cache_read is None)
                        or (cache_write_tokens and quote.rates.cache_write is None)
                    )
                    if quote.web_search_usd is not None:
                        totals.estimated_cost_usd += max(web_searches, 0) * quote.web_search_usd
                    elif web_searches > 0:
                        totals.search_fee_unpriced = True
            self._input_total += input_tokens
            self._output_total += output_tokens
            self._cache_read_total += cache_read_tokens
            self._cache_write_total += cache_write_tokens
            if not metered:
                self._unmetered_tokens += input_tokens + output_tokens
            if plan_usage is None and metered and self.max_usd == 0.0:
                self._exceeded_reason = (
                    "USD budget is 0: metered calls are refused"
                    f" (route {route.spec!r} is priced; raise [budget].max_usd)"
                )
            if not metered and self.max_tokens_fallback == 0:
                self._exceeded_reason = (
                    f"unmetered call refused: route {route.spec!r} has no reported cost and no"
                    " price data, and [budget].max_tokens_fallback is 0"
                )
            else:
                self._check_fallback_locked()
            self._check_ceilings(route.provider, plan_usage)

    def record_unreported(self, route: kinds.ModelRoute) -> None:
        """Count an answer that came back without a usage reading.

        The provider billed it at a cost nobody knows, so the route's spend reads as a lower
        bound, or as unknown when nothing else on it was priced.

        Args:
            route: The requested provider and model.
        """
        with self._lock:
            self._per_model.setdefault(route, ModelUsage()).calls += 1

    def _call_quote(self, route: kinds.ModelRoute, serving: kinds.Serving) -> pricing.Quote | None:
        """Return the served tier's quote, or None for an unconfirmed non-standard request."""
        if serving.requested_tier not in (None, "default") and serving.tier is None:
            return None
        key = (route, serving.canonical_tier)
        if key not in self._quotes:
            self._quotes[key] = pricing.lookup_price(
                route, self.providers, served_tier=serving.canonical_tier
            )
        return self._quotes[key]

    def _check_fallback_locked(self) -> None:
        """Trip the fallback-token ledger at its cap, with the lock held."""
        used = self._unmetered_tokens + self._running_tokens_locked()
        if self.max_tokens_fallback > 0 and used >= self.max_tokens_fallback:
            self._exceeded_reason = (
                f"fallback token budget exhausted: {used} unmetered"
                f" tokens >= {self.max_tokens_fallback}"
            )

    def _running_usd_locked(self) -> float:
        """Return what the running children have spent so far, with the lock held."""
        return math.fsum(usage.additive_usd for usage in self._running.values())

    def _running_tokens_locked(self) -> int:
        """Return the running children's fallback tokens so far, with the lock held."""
        return sum(max(usage.tokens, 0) for usage in self._running.values())

    def available(self) -> BudgetAllowance:
        """Return what is left to spend in each currency, running children's spend taken out.

        A child starts under this as its own caps. Children share it: the run stops them once
        their spend together reaches a cap, so the total can pass it by what was in flight.

        Returns:
            The allowance, each currency with its cap's meaning: -1 unlimited, 0 nothing.
        """
        with self._lock:
            return self._available_locked()

    def _available_locked(self) -> BudgetAllowance:
        usd = self.max_usd
        if usd > 0.0:
            spent = self._estimate_usd_locked()[0] + self._running_usd_locked()
            usd = max(0.0, usd - spent)
        tokens = self.max_tokens_fallback
        if tokens > 0:
            tokens = max(0, tokens - self._unmetered_tokens - self._running_tokens_locked())
        points = self.max_plan_points
        if points > 0.0:
            points = max(0.0, points - self._plan_observed_points())
        return BudgetAllowance(usd=usd, tokens=tokens, plan_points=points)

    def child_execution(self, child: str, key: str, prior: UsageSettlement) -> None:
        """Register a continued child's accounting key and already charged usage.

        Args:
            child: The child's session id, as its watch and settlement use it.
            key: The durable key for this continuation's settlement.
            prior: The cumulative usage charged before this execution started.
        """
        with self._lock:
            self._child_executions[child] = ChildAccount(key, prior)

    def _child_reading(self, child: str, usage: UsageSettlement) -> tuple[str, UsageSettlement]:
        """Return a child's accounting key and new spend, with the lock held.

        Args:
            child: The child's session id.
            usage: Its cumulative usage across executions.

        Returns:
            The key and usage beyond its continuation's baseline.
        """
        account = self._child_executions.get(child)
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

    def note_running(self, child: str, usage: UsageSettlement) -> None:
        """Count a running child's spend so far against the caps, replacing its last reading.

        The reading is the child's cumulative usage, its own running children included, so each
        call replaces the one before. Its plan readings fold through the window rule the
        run's own readings use.

        Args:
            child: The child's session id.
            usage: What the child has used so far.
        """
        with self._lock:
            child, usage = self._child_reading(child, usage)
            if child in self._charged_children:
                return
            self._running[child] = usage
            self._credits.observe(
                usage.credit_readings, origins=self._recovered_children.get(child)
            )
            provider = ""
            for provider, plan in usage.plan_readings:
                self._note_plan_usage(provider, plan)
            self._check_fallback_locked()
            self._check_ceilings(provider)

    def restore_child_credits(
        self, child: str, account: str, origin: int, readings: set[credit_usage.Reading]
    ) -> None:
        """Bind one account in the recovered settlement to its recorded series.

        Args:
            child: The settlement key, including the sequence for a continuation.
            account: The account the child observed.
            origin: The execution that started this account series.
            readings: The balances already journaled for the series.
        """
        with self._lock:
            self._recovered_children.setdefault(child, {})[account] = origin
            self._credits.restore(origin, account, readings)

    def mark_settled(self, children: Iterable[str]) -> None:
        """Take children an earlier execution of the session charged as settled.

        Their usage is inside the session's banked spend, so this tracker charges none of it.

        Args:
            children: The children's session ids.
        """
        with self._lock:
            self._charged_children.update(children)

    def settle_child(self, child: str, usage: UsageSettlement | None) -> None:
        """Charge a child's final usage once; unknown usage leaves its last reading counted.

        Idempotent per child: a second settlement changes nothing. The plan readings fold
        through the window rule the run's own readings use, so movement two children both saw
        counts once.

        Args:
            child: The child's session id.
            usage: What the child used; None when it ended with its usage unknown.
        """
        with self._lock:
            if usage is None:
                if child not in self._charged_children:
                    self._unknown_children.add(child)
                return
            self._unknown_children.discard(child)
            child, usage = self._child_reading(child, usage)
            if child in self._charged_children:
                return
            self._running.pop(child, None)
            self._children_usd += usage.additive_usd
            self._children_partial |= usage.usd_partial
            self._children_io += usage.model_tokens
            self._unmetered_tokens += max(usage.tokens, 0)
            self._charged_children.add(child)
            self._credits.observe(
                usage.credit_readings, origins=self._recovered_children.get(child)
            )
            provider = ""
            for provider, plan in usage.plan_readings:
                self._note_plan_usage(provider, plan)
            self._check_fallback_locked()
            self._check_ceilings(provider)

    def _plan_observed_points(self, route: str = "") -> float:
        """Return the movement observed on the binding window this run, one route when given."""
        return self._plan_observation_binding(route)[2]

    def _plan_observation_binding(self, route: str = "") -> tuple[str, str, float]:
        """Return the provider entry, window and observed points nearest the cap."""
        return max(
            (
                (entry, window, points)
                for (entry, window), points in self._plan_observed_by_window.items()
                if not route or entry == route
            ),
            key=lambda row: row[2],
            default=("", "", 0.0),
        )

    def _note_plan_usage(self, route: str, plan: PlanUsage) -> None:
        """Fold one reading into the window's observed movement and the credits into the USD meter.

        A window's first reading is its baseline. A rise within the window is movement. A
        reset time later by more than `RESET_SLACK_S` is a new window, whose reading counts
        whole. A reading out of order (another reviewer read the account first) counts nothing:
        a lower percent on the same window, or any reading from a window already left.
        The USD cap counts credit declines in observation order. The provider's latest reading
        is the one agent6 received last: a settled child's older reading does not replace it.
        The lock is held.

        Args:
            route: The provider entry the reading came from.
            plan: The reading.
        """
        for w in plan.windows:
            key = (route, w.name)
            last = self._plan_last_window.get(key)
            if last is None:
                self._plan_last_window[key] = w
                continue
            if last.resets_at - w.resets_at > RESET_SLACK_S:
                continue
            if w.resets_at - last.resets_at > RESET_SLACK_S:
                delta = w.used_percent
            elif w.used_percent >= last.used_percent:
                delta = w.used_percent - last.used_percent
            else:
                continue
            self._plan_observed_by_window[key] = self._plan_observed_by_window.get(key, 0.0) + delta
            self._plan_last_window[key] = w
        balance = plan.credits_usd
        if balance is not None:
            account = f"provider:{route}"
            if plan.account_id:
                account = "account:" + hashlib.sha256(plan.account_id.encode()).hexdigest()
            self._credits.observe((credit_usage.Reading(account, plan.observed_ns, balance),))
        held = self._plans.get(route)
        if held is None or plan.observed_ns >= held.observed_ns:
            self._plans.pop(route, None)
            self._plans[route] = plan

    def _check_ceilings(self, provider: str, plan_usage: PlanUsage | None = None) -> None:
        """Check the combined USD and plan-point ledgers with the lock held."""
        would_spend_credits = (
            plan_usage is not None
            and plan_usage.has_credits
            and not plan_usage.credits_unlimited
            and plan_usage.window_exhausted
        )
        if plan_usage is not None and would_spend_credits and not self.allow_plan_overage:
            balance = plan_usage.credits_balance or "unknown"
            usd = plan_usage.credits_usd
            if usd is not None and not plan_usage.credits_balance.strip().startswith("$"):
                balance = f"{balance} credits (~${usd:.2f})"
            self._exceeded_reason = (
                "the plan window is exhausted and the account holds purchased"
                f" credits (balance {balance}): continuing would spend them."
                " Set [budget].allow_plan_overage = true to allow that"
            )
        elif would_spend_credits and self.max_usd == 0.0:
            self._exceeded_reason = (
                "USD budget is 0: purchased-credit calls are refused (raise [budget].max_usd)"
            )
        elif plan_usage is not None and self.max_plan_points == 0.0:
            self._exceeded_reason = (
                "percent budget is 0: plan-metered calls are refused"
                f" (provider {provider!r} draws on a subscription plan;"
                " raise [budget].max_plan_points)"
            )
        elif self.max_plan_points > 0.0 and self._plan_observed_points() >= self.max_plan_points:
            route, window, observed = self._plan_observation_binding()
            reading = self._plan_last_window[(route, window)]
            windows = tuple(w for (r, _), w in self._plan_last_window.items() if r == route)
            self._exceeded_reason = (
                f"plan budget exhausted: the plan moved ~{observed:.1f}"
                f" percentage points >= max_plan_points {self.max_plan_points:g}"
                f" ({route}: account at {reading.used_percent:g}% on its"
                f" {format_plan_window(reading, windows)})"
            )
        elif self.max_usd > 0.0:
            running = self._running_usd_locked()
            cost = self._estimate_usd_locked()[0] + running
            if cost >= self.max_usd:
                children = f", {format_usd(running)} of it in running children" if running else ""
                self._exceeded_reason = (
                    f"USD budget exhausted: ~{format_usd(cost)} >= {format_usd(self.max_usd)}"
                    f" (includes cache_read/cache_write cost and purchased credits{children})"
                )

    def register_plan_reader(self, provider: str, reader: Callable[[], PlanUsage | None]) -> None:
        """Keep the request that reads a provider's plan, for `settle`.

        Args:
            provider: The provider entry.
            reader: Returns a fresh reading, or None when the plan cannot be read.
        """
        with self._lock:
            self._plan_readers[provider] = reader

    def settle(self) -> bool:
        """Read each metered plan once more, so the run's last calls count.

        A reading otherwise comes from a response header or the preflight, before the
        calls it meters finish. One read per plan per tracker; a plan with no metered
        call is not read. The requests run outside the lock.

        Returns:
            Whether a reading landed.
        """
        with self._lock:
            if self._settled:
                return False
            self._settled = True
            metered = {route for route, _window in self._plan_last_window}
            readers = [
                (provider, reader)
                for provider, reader in self._plan_readers.items()
                if provider in metered
            ]
        landed = False
        for provider, reader in readers:
            plan = reader()
            if plan is not None:
                landed = True
                with self._lock:
                    self._note_plan_usage(provider, plan)
                    self._check_ceilings(provider, plan)
        return landed

    def record_plan_preflight(self, provider: str, plan: PlanUsage) -> None:
        """Record a reading taken before the first plan-metered call.

        It is the baseline every later delta counts from, and the credit guard's first
        look, so a run that would draw on purchased credits refuses before its first call.

        Args:
            provider: The provider entry.
            plan: The reading.
        """
        with self._lock:
            self._note_plan_usage(provider, plan)
            self._check_ceilings(provider, plan)

    def check(self) -> None:
        """Stop the next call when a ledger update crossed a ceiling.

        Raises:
            BudgetExceededError: A ledger is over its cap.
        """
        with self._lock:
            reason = self._exceeded_reason
        if reason:
            raise BudgetExceededError(reason)

    def is_exhausted(self) -> bool:
        """Return whether a ledger crossed its cap."""
        with self._lock:
            return bool(self._exceeded_reason)

    def fraction_remaining(self) -> float:
        """Return the fraction of the budget still available, against the nearest ceiling.

        A run that burned 90% of one ceiling and 10% of another reports 0.10, the
        figure the harness winds down on. An unlimited or refuse cap contributes
        nothing.

        Returns:
            A number in [0.0, 1.0].
        """
        with self._lock:
            if self._exceeded_reason:
                return 0.0
            used = 0.0
            if self.max_usd > 0.0:
                usd_spent = self._estimate_usd_locked()[0] + self._running_usd_locked()
                used = max(used, usd_spent / self.max_usd)
            if self.max_tokens_fallback > 0:
                tokens = self._unmetered_tokens + self._running_tokens_locked()
                used = max(used, tokens / self.max_tokens_fallback)
            if self.max_plan_points > 0.0:
                used = max(used, self._plan_observed_points() / self.max_plan_points)
        return max(0.0, 1.0 - used)

    def credit_readings_published(self, batch: credit_usage.Batch) -> None:
        """Confirm the readings a budget row wrote, leaving concurrent observations pending."""
        with self._lock:
            self._credits.published(batch)

    def snapshot(self, *, for_journal: bool = False) -> BudgetSnapshot:
        """Return a point-in-time copy of every counter.

        Args:
            for_journal: Include the unpublished balance observations.

        Returns:
            The counters read under one lock.
        """
        with self._lock:
            per_model = {
                route: dataclasses.replace(t)
                for route, t in sorted(self._per_model.items(), key=lambda row: row[0].spec)
            }
            own_usd, partial = self._own_cost_locked()
            return BudgetSnapshot(
                credit_reading_count=len(self._credits),
                credits=self._credits.unpublished if for_journal else credit_usage.Batch((), {}),
                usd_own_calls=own_usd,
                usd_partial=partial or self._children_partial,
                search_fee_unpriced=any(t.search_fee_unpriced for t in per_model.values()),
                usd_observed_credits=self._credits.spent_usd,
                input_total=self._input_total,
                output_total=self._output_total,
                cache_read_total=self._cache_read_total,
                cache_write_total=self._cache_write_total,
                unmetered_tokens=self._unmetered_tokens,
                max_usd=self.max_usd,
                max_tokens_fallback=self.max_tokens_fallback,
                max_plan_points=self.max_plan_points,
                plans={
                    route: PlanSpend(plan, self._plan_observed_points(route))
                    for route, plan in self._plans.items()
                },
                exhausted=bool(self._exceeded_reason),
                exhausted_reason=self._exceeded_reason,
                per_model=per_model,
                usd_running_children=self._running_usd_locked(),
                tokens_running_children=self._running_tokens_locked(),
                usd_settled_children=self._children_usd,
                available=self._available_locked(),
                settled_children=frozenset(self._charged_children),
                child_model_tokens=self._children_io,
                unknown_children=frozenset(self._unknown_children),
            )

    def estimate_usd(self) -> tuple[float, bool]:
        """Estimate the cumulative USD spend over every recorded call.

        The live cost meter, the enforced ceiling and the summary's total all read this.

        Returns:
            The total, and whether any call could not be priced, which makes it a lower
            bound.
        """
        with self._lock:
            return self._estimate_usd_locked()

    def _estimate_usd_locked(self) -> tuple[float, bool]:
        own, partial = self._own_cost_locked()
        return own + self._children_usd + self._credits.spent_usd, partial or self._children_partial

    def _own_cost_locked(self) -> tuple[float, bool]:
        total_usd = 0.0
        any_unknown = False
        for t in self._per_model.values():
            cost = _model_cost_usd(t)
            if cost is None:
                any_unknown = True
                continue
            any_unknown = any_unknown or cost.partial or cost.search_unpriced
            total_usd += cost.usd
        return total_usd, any_unknown

    def _model_lines(self, snap: BudgetSnapshot) -> tuple[list[str], int, int, bool]:
        """Return one summary line per provider/model route.

        Args:
            snap: The counters to print.

        Returns:
            The lines, how many routes were priced, how many the USD ledger meters (a
            plan's calls cost dollars nowhere), and whether any figure is an estimate.
        """
        lines: list[str] = []
        priced = 0
        metered = 0
        any_estimated = False
        for route, totals in snap.per_model.items():
            cost = _model_cost_usd(totals)
            subscription = totals.percent_metered and not _billed_apart_from_plan(totals)
            if cost is None:
                cost_str = "$? (unknown price)"
            else:
                priced += 1
                metered += 0 if subscription else 1
                any_estimated = any_estimated or cost.estimated
                if cost.partial:
                    origin = (
                        "reported + estimated"
                        if cost.reported and cost.estimated
                        else "reported"
                        if cost.reported
                        else "estimated"
                    )
                    note = f" ({origin}, some calls unpriced)"
                elif cost.reported and cost.estimated:
                    note = " (reported + estimated)"
                elif subscription:
                    note = " (subscription)"
                elif cost.reported:
                    note = " (reported)"
                else:
                    note = ""
                if cost.estimated and totals.price_source and totals.price_source != route:
                    note += f" (price from {terminal.printable_name(totals.price_source.spec)})"
                if cost.cache_assumed:
                    note += " (cache rates assumed: 0.1x read, 1.25x write)"
                if cost.search_unpriced:
                    note += " (search fee unpriced)"
                lower_bound = cost.partial or cost.search_unpriced
                cost_str = f"{format_usd(cost.usd, partial=lower_bound)}{note}"
            name = route.spec
            if totals.served_models:
                served = ", ".join(terminal.printable_name(m) for m in sorted(totals.served_models))
                name = f"{route.provider}: asked {route.model}, served {served}"
            searches = f"searches={totals.web_searches} " if totals.web_searches else ""
            lines.append(
                f"  {name}: "
                f"in={totals.input_tokens} out={totals.output_tokens} "
                f"cache_r={totals.cache_read_tokens} "
                f"cache_w={totals.cache_write_tokens} "
                f"calls={totals.calls} {searches}{cost_str}"
            )
        return lines, priced, metered, any_estimated

    def format_summary(self, *, include_stop_reason: bool = True) -> str:
        """Return the end-of-run token and cost summary.

        Args:
            include_stop_reason: Print the budget stop unless the caller already printed it.

        Returns:
            The summary.

        Attributes:
            route: Each usage line starts with the provider/model route, such as
                `chatgpt/gpt-6-astra`.
            in: Fresh input tokens. The total includes the parent and its settled children.
            out: Output tokens over the same calls as `in`.
            cache_r: Cache-read tokens for the route.
            cache_w: Cache-write tokens for the route.
            calls: Calls recorded for the route.
            searches: Hosted web searches billed on the route; printed when above zero.
            cost: USD spend, reported or estimated from that route's prices.
                The total includes the observed decline in account credits.
                `=` marks an exact total, `~` an estimate or lower bound, and `+` unpriced calls
                or search fees; a total of unpriced calls over nothing priced is `$?`.
            of: The USD cap when a route is USD-metered; `unlimited` means no cap.
            unmetered: Tokens counted against the fallback cap, followed by that cap.
            plan: One plan usage line per provider, with its binding window's used percent,
                observed window movement in points, optional cap, reset time and credit balance.
                Account-wide movement includes other consumers.
            STATUS: The budget stop reason, when exhausted and requested by the caller.
        """
        snap = self.snapshot()
        lines = ["Token + cost summary:"]
        total_usd, any_unknown = snap.usd_total, snap.usd_partial
        model_lines, priced, metered, any_estimated = self._model_lines(snap)
        lines.extend(model_lines)
        any_unknown = any_unknown or priced < len(snap.per_model)
        approx = "~" if any_unknown or any_estimated else "="
        # A search fee is the one cause the snapshot names apart from unpriced calls.
        causes = ["search fee unpriced"] if snap.search_fee_unpriced else []
        costs = [_model_cost_usd(usage) for usage in snap.per_model.values()]
        if not causes or any(cost is None or cost.partial for cost in costs):
            causes.insert(0, "some calls unpriced")
        if any_unknown and not total_usd:
            # Unpriced calls over nothing priced: no figure to bound.
            total, note = format_usd(total_usd, partial=True), f" ({'; '.join(causes)})"
        else:
            total = format_usd(total_usd) + ("+" if any_unknown else "")
            note = f" ({'; '.join(causes)}; figure is a lower bound)" if any_unknown else ""
        # `of <cap>` names what meters this spend; with nothing USD-metered, max_usd meters none.
        cap = ""
        if metered or snap.usd_observed_credits:
            usd_cap = "unlimited" if snap.max_usd == -1 else format_usd(snap.max_usd)
            cap = f" of {usd_cap}"
        own = token_usage.TokenCounts(snap.input_total, snap.output_total)
        parent, children, totals = token_usage.TokenBreakdown(own, snap.child_model_tokens).lines(
            unknown=len(snap.unknown_children)
        )
        lines.extend((f"  {parent}", f"  {children}"))
        budget_line = f"  {totals} cost{approx}{total}{cap}"
        if snap.unmetered_tokens:
            fb_cap = (
                "unlimited"
                if snap.max_tokens_fallback == -1
                else f"{snap.max_tokens_fallback:,}"  # as the preflight NOTE prints it
            )
            budget_line += f" (unmetered: {snap.unmetered_tokens}/{fb_cap} fallback tokens)"
        if snap.usd_observed_credits:
            note += (
                f" (includes {format_usd(snap.usd_observed_credits)} in observed credit declines)"
            )
        lines.append(budget_line + note)
        if snap.usd_running_children or snap.tokens_running_children:
            parts = [format_usd(snap.usd_running_children)] if snap.usd_running_children else []
            if snap.tokens_running_children:
                parts.append(f"{snap.tokens_running_children} fallback tokens")
            lines.append("  in children still running: " + ", ".join(parts))
        for route, spend in snap.plans.items():
            lines.append("  " + format_plan_usage(route, spend, snap.max_plan_points))
        if snap.exhausted and include_stop_reason:
            lines.append(f"  STATUS: {snap.exhausted_reason}")
        return "\n".join(lines)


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

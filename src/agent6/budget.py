# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""Meter spend and stop it hard at a cap.

A tracker counts from the session's start or its latest resume and never persists, so a
resume gets a full ceiling again: a circuit breaker against runaway spend, not a ledger across a
task. Once a ledger crosses its cap the next provider call raises
`BudgetExceededError`, and the process exits with its own exit code.

Every call is bounded in one currency. A call the meter can price (a reported
cost, else price times tokens at the model's fetched rates for the prompt's
length, cache tokens included) counts against `max_usd`; a call carrying a plan
reading counts percentage points against `max_plan_points`; a call with neither
counts its tokens against `max_tokens_fallback`. Each cap: -1 unlimited, 0 refuse
that ledger, > 0 the cap.

Running children share the remaining allowance. Settlement charges each child once, with its
plan readings folded through the same rule as the parent's own.
"""

from __future__ import annotations

import dataclasses
import hashlib
import math
import threading
from collections.abc import Callable, Mapping

from agent6 import budget_usage, credit_usage, kinds, token_usage
from agent6.config import provider_config
from agent6.models import pricing

# No static price table: an unknown price is honest, an outdated hardcoded one is wrong.


# Reset times this close are one window's: the backend's times jitter by a second.
# Readings received this close can be out of order: calls in flight answer in any order.
RESET_SLACK_S = 60.0


class BudgetExceededError(Exception):
    """A configured limit is exceeded; raised by `BudgetTracker.check`."""


@dataclasses.dataclass(frozen=True, slots=True)
class _WindowMeter:
    """One plan window's last reading and the movement observed on it this run.

    Attributes:
        reading: The window as last read.
        observed_ns: When agent6 received that reading, in Unix nanoseconds.
        points: The movement, in percentage points.
    """

    reading: budget_usage.PlanWindow
    observed_ns: int
    points: float = 0.0


@dataclasses.dataclass(slots=True)
class BudgetTracker:
    """The thread-safe spend accumulator; every call is bounded in one currency.

    The call that brings a ledger to or over its cap trips `BudgetExceededError` on
    the next `check`, so one call may cross the line and no further call is issued.
    `max_plan_points` meters observed movement: the rise in the account's reported used percent
    across this run's readings, accumulated across window resets. A reading that agent6 received
    before the window's last one counts nothing. A reset time later by more than `RESET_SLACK_S`
    is a new window. A lower percent, or a reset time earlier by that much, is a plan reset in
    place, and the count goes on from there; within `RESET_SLACK_S` of the last reading it is an
    answer out of order and counts nothing. The reading is account-global, so it includes other
    runs' spend. The sum spans a window's resets and can pass 100, so every surface prints it in
    points (`3pt`), never as a percent of the plan.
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
    lock: threading.Lock = dataclasses.field(default_factory=threading.Lock)
    _quotes: dict[tuple[kinds.ModelRoute, str | None], pricing.Quote | None] = dataclasses.field(
        default_factory=dict
    )
    _per_model: dict[kinds.ModelRoute, budget_usage.ModelUsage] = dataclasses.field(
        default_factory=dict
    )
    _input_total: int = 0
    _output_total: int = 0
    _cache_read_total: int = 0
    _cache_write_total: int = 0
    unmetered_tokens: int = 0
    _exceeded_reason: str = ""
    # Provider entry to its latest plan reading, the most recently reported last.
    _plans: dict[str, budget_usage.PlanUsage] = dataclasses.field(default_factory=dict)
    # Provider entry and window name to the window's last reading and observed movement.
    _plan_windows: dict[tuple[str, str], _WindowMeter] = dataclasses.field(default_factory=dict)
    # Provider entry to its plan reader, the request the preflight makes.
    _plan_readers: dict[str, Callable[[], budget_usage.PlanUsage | None]] = dataclasses.field(
        default_factory=dict
    )
    _settled: bool = False
    # Purchased credits seen leaving each account this run, in dollars; folds into the USD meter.
    credits: credit_usage.Ledger = dataclasses.field(default_factory=credit_usage.Ledger)
    # Each recovered child uses the series its launching execution recorded for each account.
    recovered_children: dict[str, dict[str, int]] = dataclasses.field(default_factory=dict)
    # The spend the settled children's usage charged, and each running child's last reading.
    children_usd: float = 0.0
    children_unpriced: bool = False
    child_cut_off: bool = False
    children_io: token_usage.TokenCounts = token_usage.ZERO
    charged_children: set[str] = dataclasses.field(default_factory=set)
    unknown_children: set[str] = dataclasses.field(default_factory=set)
    running: dict[str, budget_usage.UsageSettlement] = dataclasses.field(default_factory=dict)
    child_executions: dict[str, budget_usage.ChildAccount] = dataclasses.field(default_factory=dict)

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
        plan_usage: budget_usage.PlanUsage | None = None,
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
        with self.lock:
            # A negative count from a gateway would subtract from the ledger, so signs are clamped.
            input_tokens = max(input_tokens, 0)
            output_tokens = max(output_tokens, 0)
            cache_read_tokens = max(cache_read_tokens, 0)
            cache_write_tokens = max(cache_write_tokens, 0)
            if cost_usd is not None:
                cost_usd = max(cost_usd, 0.0)
            totals = self._per_model.setdefault(route, budget_usage.ModelUsage())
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
            elif (quote := self._call_quote(route, serving)) is None:
                metered = False
            else:
                rates = quote.rates.at(input_tokens + cache_read_tokens + cache_write_tokens)
                totals.price_source = quote.source
                totals.estimated_calls += 1
                totals.estimated_cost_usd += rates.estimate(
                    input_tokens, output_tokens, cache_read_tokens, cache_write_tokens
                )
                totals.cache_assumed |= bool(
                    (cache_read_tokens and rates.cache_read is None)
                    or (cache_write_tokens and rates.cache_write is None)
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
                self.unmetered_tokens += input_tokens + output_tokens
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
        with self.lock:
            self._per_model.setdefault(route, budget_usage.ModelUsage()).calls += 1

    def _call_quote(self, route: kinds.ModelRoute, serving: kinds.Serving) -> pricing.Quote | None:
        """Return the served tier's quote, or None for an unconfirmed tier other than `default`."""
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
        used = self.unmetered_tokens + self._running_tokens_locked()
        if self.max_tokens_fallback > 0 and used >= self.max_tokens_fallback:
            self._exceeded_reason = (
                f"fallback token budget exhausted: {used} unmetered"
                f" tokens >= {self.max_tokens_fallback}"
            )

    def _running_usd_locked(self) -> float:
        """Return what the running children have spent so far, with the lock held."""
        return math.fsum(usage.additive_usd for usage in self.running.values())

    def _running_tokens_locked(self) -> int:
        """Return the running children's fallback tokens so far, with the lock held."""
        return sum(max(usage.tokens, 0) for usage in self.running.values())

    def available(self) -> budget_usage.BudgetAllowance:
        """Return what is left to spend in each currency, running children's spend taken out.

        A child starts under this as its own caps. Children share it: the run stops them once
        their spend together reaches a cap, so the total can pass it by what was in flight.

        Returns:
            The allowance, each currency with its cap's meaning: -1 unlimited, 0 nothing.
        """
        with self.lock:
            return self._available_locked()

    def _available_locked(self) -> budget_usage.BudgetAllowance:
        usd = self.max_usd
        if usd > 0.0:
            spent = self._estimate_usd_locked()[0] + self._running_usd_locked()
            usd = max(0.0, usd - spent)
        tokens = self.max_tokens_fallback
        if tokens > 0:
            tokens = max(0, tokens - self.unmetered_tokens - self._running_tokens_locked())
        points = self.max_plan_points
        if points > 0.0:
            points = max(0.0, points - self._plan_observed_points())
        return budget_usage.BudgetAllowance(usd=usd, tokens=tokens, plan_points=points)

    def _plan_observed_points(self, route: str = "") -> float:
        """Return the movement observed on the binding window this run, one route when given."""
        return self._plan_observation_binding(route)[2]

    def _plan_observation_binding(self, route: str = "") -> tuple[str, str, float]:
        """Return the provider entry, window and observed points nearest the cap."""
        return max(
            (
                (entry, window, meter.points)
                for (entry, window), meter in self._plan_windows.items()
                if not route or entry == route
            ),
            key=lambda row: row[2],
            default=("", "", 0.0),
        )

    def _plan_window_label(self, route: str, window: str) -> str:
        """Return a read window's label, told apart from its provider entry's other windows."""
        windows = tuple(m.reading for (r, _), m in self._plan_windows.items() if r == route)
        return budget_usage.format_plan_window(self._plan_windows[(route, window)].reading, windows)

    def _note_plan_usage(self, route: str, plan: budget_usage.PlanUsage) -> None:
        """Fold one reading into the window's observed movement and the credits into the USD meter.

        A window's first reading is its baseline. One older than the last (a continued child's)
        counts nothing and replaces nothing. A rise within the window is movement. A reset time
        later by more than `RESET_SLACK_S` is a new window, whose reading counts whole. A fall
        is a lower percent, or a reset time earlier by more than `RESET_SLACK_S`. More than
        `RESET_SLACK_S` after the last reading, a fall is a plan reset in place: the reading is
        the new baseline and counts nothing itself. Sooner, it is two calls in flight that
        answered out of order: it counts nothing and replaces nothing.
        The USD cap counts credit declines in observation order. The provider's latest reading
        is the one agent6 received last: a settled child's older reading does not replace it.
        The lock is held.

        Args:
            route: The provider entry the reading came from.
            plan: The reading.
        """
        for w in plan.windows:
            key = (route, w.name)
            last = self._plan_windows.get(key)
            if last is None:
                self._plan_windows[key] = _WindowMeter(w, plan.observed_ns)
                continue
            newer_s = (plan.observed_ns - last.observed_ns) / 1e9
            reset_moved_s = w.resets_at - last.reading.resets_at
            rise = w.used_percent - last.reading.used_percent
            if newer_s < 0:
                continue
            if reset_moved_s > RESET_SLACK_S:
                rise = w.used_percent
            elif reset_moved_s < -RESET_SLACK_S or rise < 0:
                if newer_s <= RESET_SLACK_S:
                    continue
                rise = 0.0
            self._plan_windows[key] = _WindowMeter(w, plan.observed_ns, last.points + rise)
        balance = plan.credits_usd
        if balance is not None:
            account = f"provider:{route}"
            if plan.account_id:
                account = "account:" + hashlib.sha256(plan.account_id.encode()).hexdigest()
            self.credits.observe((credit_usage.Reading(account, plan.observed_ns, balance),))
        held = self._plans.get(route)
        if held is None or plan.observed_ns >= held.observed_ns:
            self._plans.pop(route, None)
            self._plans[route] = plan

    def _check_ceilings(
        self, provider: str, plan_usage: budget_usage.PlanUsage | None = None
    ) -> None:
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
            used_percent = self._plan_windows[(route, window)].reading.used_percent
            self._exceeded_reason = (
                f"plan budget exhausted: the plan moved ~{observed:.1f}"
                f" percentage points >= max_plan_points {self.max_plan_points:g}"
                f" ({route}: account at {used_percent:g}% on its"
                f" {self._plan_window_label(route, window)})"
            )
        elif self.max_usd > 0.0:
            running = self._running_usd_locked()
            cost = self._estimate_usd_locked()[0] + running
            if cost >= self.max_usd:
                children = (
                    f", {budget_usage.format_usd(running)} of it in running children"
                    if running
                    else ""
                )
                self._exceeded_reason = (
                    f"USD budget exhausted: ~{budget_usage.format_usd(cost)}"
                    f" >= {budget_usage.format_usd(self.max_usd)}"
                    f" (includes cache_read/cache_write cost and purchased credits{children})"
                )

    def register_plan_reader(
        self, provider: str, reader: Callable[[], budget_usage.PlanUsage | None]
    ) -> None:
        """Keep the request that reads a provider's plan, for `settle`.

        Args:
            provider: The provider entry.
            reader: Returns a fresh reading, or None when the plan cannot be read.
        """
        with self.lock:
            self._plan_readers[provider] = reader

    def settle(self) -> bool:
        """Read each metered plan once more, so the run's last calls count.

        A reading otherwise comes from a response header or the preflight, before the
        calls it meters finish. One read per plan per tracker; a plan with no metered
        call is not read. The requests run outside the lock.

        Returns:
            Whether a reading landed.
        """
        with self.lock:
            if self._settled:
                return False
            self._settled = True
            metered = {route for route, _window in self._plan_windows}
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
                with self.lock:
                    self._note_plan_usage(provider, plan)
                    self._check_ceilings(provider, plan)
        return landed

    def record_plan_preflight(self, provider: str, plan: budget_usage.PlanUsage) -> None:
        """Record a reading taken before the first plan-metered call.

        It is the baseline every later delta counts from, and the credit guard's first
        look, so a run that would draw on purchased credits refuses before its first call.

        Args:
            provider: The provider entry.
            plan: The reading.
        """
        with self.lock:
            self._note_plan_usage(provider, plan)
            self._check_ceilings(provider, plan)

    def check(self) -> None:
        """Stop the next call when a ledger update crossed a ceiling.

        Raises:
            BudgetExceededError: A ledger is over its cap.
        """
        with self.lock:
            reason = self._exceeded_reason
        if reason:
            raise BudgetExceededError(reason)

    def is_exhausted(self) -> bool:
        """Return whether a ledger crossed its cap."""
        with self.lock:
            return bool(self._exceeded_reason)

    def fraction_remaining(self) -> float:
        """Return the fraction of the budget still available, against the nearest ceiling.

        A run that burned 90% of one ceiling and 10% of another reports 0.10, the
        figure the harness winds down on. An unlimited or refuse cap contributes
        nothing.

        Returns:
            A number in [0.0, 1.0].
        """
        with self.lock:
            if self._exceeded_reason:
                return 0.0
            used = 0.0
            if self.max_usd > 0.0:
                usd_spent = self._estimate_usd_locked()[0] + self._running_usd_locked()
                used = max(used, usd_spent / self.max_usd)
            if self.max_tokens_fallback > 0:
                tokens = self.unmetered_tokens + self._running_tokens_locked()
                used = max(used, tokens / self.max_tokens_fallback)
            if self.max_plan_points > 0.0:
                used = max(used, self._plan_observed_points() / self.max_plan_points)
        return max(0.0, 1.0 - used)

    def credit_readings_published(self, batch: credit_usage.Batch) -> None:
        """Confirm the readings a budget row wrote, leaving concurrent observations pending."""
        with self.lock:
            self.credits.published(batch)

    def snapshot(self, *, for_journal: bool = False) -> budget_usage.BudgetSnapshot:
        """Return a point-in-time copy of every counter.

        Args:
            for_journal: Include the unpublished balance observations.

        Returns:
            The counters read under one lock.
        """
        with self.lock:
            per_model = {
                route: dataclasses.replace(t)
                for route, t in sorted(self._per_model.items(), key=lambda row: row[0].spec)
            }
            own_usd, partial = self._own_cost_locked()
            entry, window, _ = self._plan_observation_binding()
            return budget_usage.BudgetSnapshot(
                credit_reading_count=len(self.credits),
                credits=self.credits.unpublished if for_journal else credit_usage.Batch((), {}),
                usd_own_calls=own_usd,
                usd_partial=partial or self.children_unpriced or self.child_cut_off,
                children_unpriced=self.children_unpriced,
                child_cut_off=self.child_cut_off,
                search_fee_unpriced=any(t.search_fee_unpriced for t in per_model.values()),
                usd_observed_credits=self.credits.spent_usd,
                input_total=self._input_total,
                output_total=self._output_total,
                cache_read_total=self._cache_read_total,
                cache_write_total=self._cache_write_total,
                unmetered_tokens=self.unmetered_tokens,
                max_usd=self.max_usd,
                max_tokens_fallback=self.max_tokens_fallback,
                max_plan_points=self.max_plan_points,
                plans={
                    route: budget_usage.PlanSpend(plan, self._plan_observed_points(route))
                    for route, plan in self._plans.items()
                },
                plan_binding=f"{entry}, {self._plan_window_label(entry, window)}" if entry else "",
                exhausted=bool(self._exceeded_reason),
                exhausted_reason=self._exceeded_reason,
                per_model=per_model,
                usd_running_children=self._running_usd_locked(),
                tokens_running_children=self._running_tokens_locked(),
                usd_settled_children=self.children_usd,
                available=self._available_locked(),
                settled_children=frozenset(self.charged_children),
                child_model_tokens=self.children_io,
                unknown_children=frozenset(self.unknown_children),
            )

    def estimate_usd(self) -> tuple[float, bool]:
        """Estimate the cumulative USD spend over every recorded call.

        The live cost meter, the enforced ceiling and the summary's total all read this.

        Returns:
            The total, and whether any call could not be priced, which makes it a lower
            bound.
        """
        with self.lock:
            return self._estimate_usd_locked()

    def _estimate_usd_locked(self) -> tuple[float, bool]:
        own, partial = self._own_cost_locked()
        partial = partial or self.children_unpriced or self.child_cut_off
        return own + self.children_usd + self.credits.spent_usd, partial

    def _own_cost_locked(self) -> tuple[float, bool]:
        total_usd = 0.0
        any_unknown = False
        for t in self._per_model.values():
            cost = budget_usage.model_cost_usd(t)
            if cost is None:
                any_unknown = True
                continue
            any_unknown = any_unknown or cost.partial or cost.search_unpriced
            total_usd += cost.usd
        return total_usd, any_unknown

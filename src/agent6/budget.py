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
import hashlib
import math
import threading
from collections.abc import Callable, Iterable, Mapping

from agent6 import budget_usage, credit_usage, kinds, terminal, token_usage
from agent6.config import provider_config
from agent6.models import pricing

# No static price table: an unknown price is honest, an outdated hardcoded one is wrong.


# A reported reset time that moves later by more than this is a new window; the backend's
# times jitter by a second between readings.
RESET_SLACK_S = 60.0


class BudgetExceededError(Exception):
    """A configured limit is exceeded; raised by `BudgetTracker.check`."""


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
    _per_model: dict[kinds.ModelRoute, budget_usage.ModelUsage] = dataclasses.field(
        default_factory=dict
    )
    _input_total: int = 0
    _output_total: int = 0
    _cache_read_total: int = 0
    _cache_write_total: int = 0
    _unmetered_tokens: int = 0
    _exceeded_reason: str = ""
    # Provider entry to its latest plan reading, the most recently reported last.
    _plans: dict[str, budget_usage.PlanUsage] = dataclasses.field(default_factory=dict)
    # Per (provider entry, window): the high-water reading, and the movement observed this run.
    _plan_last_window: dict[tuple[str, str], budget_usage.PlanWindow] = dataclasses.field(
        default_factory=dict
    )
    _plan_observed_by_window: dict[tuple[str, str], float] = dataclasses.field(default_factory=dict)
    # Provider entry to its plan reader, the request the preflight makes.
    _plan_readers: dict[str, Callable[[], budget_usage.PlanUsage | None]] = dataclasses.field(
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
    _running: dict[str, budget_usage.UsageSettlement] = dataclasses.field(default_factory=dict)
    _child_executions: dict[str, budget_usage.ChildAccount] = dataclasses.field(
        default_factory=dict
    )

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
        with self._lock:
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
            self._per_model.setdefault(route, budget_usage.ModelUsage()).calls += 1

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

    def available(self) -> budget_usage.BudgetAllowance:
        """Return what is left to spend in each currency, running children's spend taken out.

        A child starts under this as its own caps. Children share it: the run stops them once
        their spend together reaches a cap, so the total can pass it by what was in flight.

        Returns:
            The allowance, each currency with its cap's meaning: -1 unlimited, 0 nothing.
        """
        with self._lock:
            return self._available_locked()

    def _available_locked(self) -> budget_usage.BudgetAllowance:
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
        return budget_usage.BudgetAllowance(usd=usd, tokens=tokens, plan_points=points)

    def child_execution(self, child: str, key: str, prior: budget_usage.UsageSettlement) -> None:
        """Register a continued child's accounting key and already charged usage.

        Args:
            child: The child's session id, as its watch and settlement use it.
            key: The durable key for this continuation's settlement.
            prior: The cumulative usage charged before this execution started.
        """
        with self._lock:
            self._child_executions[child] = budget_usage.ChildAccount(key, prior)

    def _child_reading(
        self, child: str, usage: budget_usage.UsageSettlement
    ) -> tuple[str, budget_usage.UsageSettlement]:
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

    def note_running(self, child: str, usage: budget_usage.UsageSettlement) -> None:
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

    def settle_child(self, child: str, usage: budget_usage.UsageSettlement | None) -> None:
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

    def _note_plan_usage(self, route: str, plan: budget_usage.PlanUsage) -> None:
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
            reading = self._plan_last_window[(route, window)]
            windows = tuple(w for (r, _), w in self._plan_last_window.items() if r == route)
            self._exceeded_reason = (
                f"plan budget exhausted: the plan moved ~{observed:.1f}"
                f" percentage points >= max_plan_points {self.max_plan_points:g}"
                f" ({route}: account at {reading.used_percent:g}% on its"
                f" {budget_usage.format_plan_window(reading, windows)})"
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

    def record_plan_preflight(self, provider: str, plan: budget_usage.PlanUsage) -> None:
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

    def snapshot(self, *, for_journal: bool = False) -> budget_usage.BudgetSnapshot:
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
            return budget_usage.BudgetSnapshot(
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
                    route: budget_usage.PlanSpend(plan, self._plan_observed_points(route))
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
            cost = budget_usage.model_cost_usd(t)
            if cost is None:
                any_unknown = True
                continue
            any_unknown = any_unknown or cost.partial or cost.search_unpriced
            total_usd += cost.usd
        return total_usd, any_unknown

    def _model_lines(self, snap: budget_usage.BudgetSnapshot) -> tuple[list[str], int, int, bool]:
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
            cost = budget_usage.model_cost_usd(totals)
            subscription = totals.percent_metered and not budget_usage.billed_apart_from_plan(
                totals
            )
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
                cost_str = f"{budget_usage.format_usd(cost.usd, partial=lower_bound)}{note}"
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
        costs = [budget_usage.model_cost_usd(usage) for usage in snap.per_model.values()]
        if not causes or any(cost is None or cost.partial for cost in costs):
            causes.insert(0, "some calls unpriced")
        if any_unknown and not total_usd:
            # Unpriced calls over nothing priced: no figure to bound.
            total, note = (
                budget_usage.format_usd(total_usd, partial=True),
                f" ({'; '.join(causes)})",
            )
        else:
            total = budget_usage.format_usd(total_usd) + ("+" if any_unknown else "")
            note = f" ({'; '.join(causes)}; figure is a lower bound)" if any_unknown else ""
        # `of <cap>` names what meters this spend; with nothing USD-metered, max_usd meters none.
        cap = ""
        if metered or snap.usd_observed_credits:
            usd_cap = "unlimited" if snap.max_usd == -1 else budget_usage.format_usd(snap.max_usd)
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
                f" (includes {budget_usage.format_usd(snap.usd_observed_credits)}"
                " in observed credit declines)"
            )
        lines.append(budget_line + note)
        if snap.usd_running_children or snap.tokens_running_children:
            parts = (
                [budget_usage.format_usd(snap.usd_running_children)]
                if snap.usd_running_children
                else []
            )
            if snap.tokens_running_children:
                parts.append(f"{snap.tokens_running_children} fallback tokens")
            lines.append("  in children still running: " + ", ".join(parts))
        for route, spend in snap.plans.items():
            lines.append("  " + budget_usage.format_plan_usage(route, spend, snap.max_plan_points))
        if snap.exhausted and include_stop_reason:
            lines.append(f"  STATUS: {snap.exhausted_reason}")
        return "\n".join(lines)

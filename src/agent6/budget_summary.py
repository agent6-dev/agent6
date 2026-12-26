# SPDX-License-Identifier: Apache-2.0
"""Format the token and cost summary from one budget snapshot."""

from __future__ import annotations

from typing import TYPE_CHECKING

from agent6 import budget_usage, terminal, token_usage

if TYPE_CHECKING:
    from agent6 import budget


def model_lines(
    tracker: budget.BudgetTracker, snap: budget_usage.BudgetSnapshot
) -> tuple[list[str], int, int, bool]:
    """Return one summary line per provider/model route.

    Args:
        tracker: The tracker that supplied the snapshot.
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
        subscription = totals.percent_metered and not budget_usage.billed_apart_from_plan(totals)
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


def format_summary(tracker: budget.BudgetTracker, *, include_stop_reason: bool = True) -> str:
    """Return the end-of-run token and cost summary.

    Args:
        tracker: The budget to summarize.
        include_stop_reason: Print the budget stop unless the caller already printed it.

    Returns:
        The summary.

    Attributes:
        route: Each usage line starts with the provider/model route, such as
            `chatgpt/gpt-6-astra`.
        in: Fresh input tokens. The total includes the parent and its settled children, which
            print apart as `Parent` and `Children` when a child ran.
        out: Output tokens over the same calls as `in`.
        cache_r: Cache-read tokens for the route.
        cache_w: Cache-write tokens for the route.
        calls: Calls recorded for the route.
        searches: Hosted web searches billed on the route; printed when above zero.
        cost: USD spend, reported or estimated from that route's prices.
            The total includes the observed decline in account credits.
            `=` marks an exact total, `~` an estimate or lower bound, and `+` unpriced calls,
            search fees or a call a child's stop cut off; with nothing priced, those leave `$?`.
        of: The USD cap when a route is USD-metered; `unlimited` means no cap.
        unmetered: Tokens counted against the fallback cap, followed by that cap.
        plan: One plan usage line per provider, with its binding window's used percent,
            observed window movement in points, optional cap, reset time and credit balance.
            Account-wide movement includes other consumers.
        STATUS: The budget stop reason, when exhausted and requested by the caller.
    """
    snap = tracker.snapshot()
    lines = ["Token + cost summary:"]
    total_usd, any_unknown = snap.usd_total, snap.usd_partial
    route_lines, priced, metered, any_estimated = model_lines(tracker, snap)
    lines.extend(route_lines)
    any_unknown = any_unknown or priced < len(snap.per_model)
    approx = "~" if any_unknown or any_estimated else "="
    # The causes the snapshot names apart from unpriced calls.
    causes = ["search fee unpriced"] if snap.search_fee_unpriced else []
    if snap.child_cut_off:
        causes.append("a child was cut off during a model call")
    costs = [budget_usage.model_cost_usd(usage) for usage in snap.per_model.values()]
    unpriced = snap.children_unpriced or any(cost is None or cost.partial for cost in costs)
    if unpriced or not causes:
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
    *split, totals = token_usage.TokenBreakdown(own, snap.child_model_tokens).lines(
        unknown=len(snap.unknown_children)
    )
    lines.extend(f"  {line}" for line in split)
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

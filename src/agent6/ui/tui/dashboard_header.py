# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""The dashboard's run widget.

The session id on the border; the status, the cost, the budget and the plan on line
one; the actor and the task on line two; then the lines a run has (where its
commands run when not on the local host, lineage, branch, pins, serving, a child's
compare), each cached as long as it can hold. Every line ends in an ellipsis rather
than wraps, so a long model id never pushes the status onto a line of its own.
"""

from __future__ import annotations

import math
import pathlib
import textwrap
import time
from typing import TYPE_CHECKING, cast

from rich import markup, text
from textual import widgets

from agent6 import errors, kinds
from agent6.sessions import manifest, process
from agent6.ui.tui import theme
from agent6.viewmodel import comparison, format, policy, wire
from agent6.viewmodel.session import records as state_types
from agent6.viewmodel.session import status as session_status

if TYPE_CHECKING:
    from agent6.ui.tui import app

# What a status leaves beside it: `usage: 12.4pt + ~$10.20`.
_USAGE_COLS = 24


def _elsewhere(ds: state_types.SessionState) -> tuple[str, ...]:
    """Return the lines that say where commands run, for a run not on the plain local host.

    Args:
        ds: The state the details are as of.

    Returns:
        The environment and its roots, then a container's line; () on the local host with
        one root, where the launch block and `sessions show` hold the full record.
    """
    current = ds.targets.current
    container = policy.environment_lines(ds.environment)
    if current is None:
        return container
    target = current.target
    if target.transport == "local" and target.host_root == target.command_root:
        return container
    where = f"environment: {target.transport} · commands {target.command_root}"
    if target.host_root != target.command_root:
        where += f" · host {target.host_root}"
    return (where, *container)


class RunHeader(widgets.Static):
    """The `#top` lines, repainted by `refresh_lines`."""

    def __init__(self) -> None:
        """Create the header with every cached line empty."""
        super().__init__("", id="top")
        self.border_title = "run"
        self._compare_line: str | None = None  # a child's compare header, once stamped
        self._branch_line: str | None = None
        self._branch_finished = False  # the run state the branch line was read under
        self._branch_recheck_at = 0.0  # when the cached branch line is read again
        self._lineage_line: str | None = None  # the fork lineage, which never changes
        self._recorded: tuple[str, str, str] | None = None  # an execution, and its `_driver`

    @property
    def _tui(self) -> app.Agent6TUI:
        """The host app; only the dashboard, on `Agent6TUI`, composes this."""
        return cast("app.Agent6TUI", self.app)

    def refresh_lines(
        self,
        s: state_types.SessionState,
        ds: state_types.SessionState,
        as_of: str,
        *,
        active: bool,
    ) -> None:
        """Repaint the header.

        Args:
            s: The app's fold.
            ds: The state the details are as of: the selected commit's, or the live one.
            as_of: The suffix naming the selected commit, or "".
            active: A model call is in flight, which earns the spinner and the seconds
                since the last event; a live worker between calls is not a working model.
        """
        tui = self._tui
        call = s.last_model_call
        beat = ""
        if active and call is not None:
            spinner = format.spinner_frame(tui.spin)
            beat = f" {spinner} {tui.seconds_since_event()}s"
        actor_line, role = self._driver()
        if call is not None:
            side = kinds.is_side_actor(call.actor, mode=s.mode)
            model = format.format_driver(call.model, "" if side else role)
            actor_line = f"{call.actor} / {model}{beat}"
        # The cost is as of the selected commit.
        b = ds.budget
        cell = session_status.usage_cell(
            b.usd_so_far,
            partial=b.session.usd_partial,
            plan_observed_points=b.session.plan_observed_points,
            plan_used_percent=b.account.used_percent if b.account else 0.0,
        )
        segments = [f"usage: [b]{cell}[/]"]
        # This execution's metered spend against its cap; the session figure stays cumulative.
        run = b.tracker
        if run.usd_cap is not None and run.usd_cap > 0:
            segments.append(f"budget: {min(run.usd / run.usd_cap, 1.0):.0%}")
        if (
            run.unmetered_tokens
            and run.tokens_fallback_cap is not None
            and run.tokens_fallback_cap > 0
        ):
            unmet = min(run.unmetered_tokens / run.tokens_fallback_cap, 1.0)
            segments.append(f"unmetered: {unmet:.0%}")
        if b.account is not None and b.account.used_percent > 0:
            plan = "plan: " + format.plan_readout(
                b.account.used_percent,
                b.account.resets_at,
                now=time.time(),
                observed_at=b.account.observed_at,
            )
            if run.plan_cap is not None and run.plan_cap > 0:
                plan += f" (moved {run.plan_observed_points:g}/{run.plan_cap:g}pt this run)"
            segments.append(plan)
        if as_of:
            segments.append(as_of.strip().removeprefix("· "))
        lead = f"actor: {actor_line} · task: "
        task = markup.escape(
            tui.task_label().line(max_chars=120).replace("\n", "\n" + " " * len(lead))
        )
        self.border_title = f"session: {markup.escape(tui.session_dir.name)}"
        header = text.Text.from_markup(
            "  ".join(segments) + "\n"
            f"actor: {markup.escape(actor_line)} · task: {task}"
            + "".join(f"\n{markup.escape(line)}" for line in _elsewhere(ds))
            + f"{markup.escape(self._lineage_top())}{markup.escape(self._branch_top())}"
            f"{markup.escape(self._pins_top(s))}{markup.escape(self._serving_top())}"
            f"{markup.escape(self._compare_top())}"
        )
        usage, *details = header.split("\n")
        lines = [*self._status_lines(usage), *details]
        if width := self.content_size.width:
            for line in lines:
                line.truncate(width, overflow="ellipsis")
        self.update(text.Text("\n").join(lines))

    def _status_lines(self, usage: text.Text) -> list[text.Text]:
        """Return the status with the usage beside it, or below a status too long for that.

        A queued steer makes a status long. The lists cut it, so here it reads whole, in up to
        three lines; a short terminal has one.

        Args:
            usage: The usage, the budget and the plan on one line.

        Returns:
            The lines.
        """
        style = f"bold {theme.status_style(self._tui.dir_status[0])}"
        label = " ".join(self._tui.status_label.split())
        width = self.content_size.width
        if not width or len(label) + 2 + min(usage.cell_len, _USAGE_COLS) <= width:
            return [text.Text("  ").join((text.Text(label, style=style), usage))]
        rows = 1 if self.screen.has_class("-compact") else 3
        wrapped = textwrap.wrap(
            label, width, max_lines=rows, placeholder="…", break_on_hyphens=False
        )
        return [*(text.Text(line, style=style) for line in wrapped), usage]

    def _compare_top(self) -> str:
        """Return a child's compare line, cached once stamped; "" for a non-child run."""
        if self._compare_line is not None:
            return self._compare_line
        formatted = format.format_compare(
            comparison.session_placement(self._tui.session_dir),
            comparison.session_comparison(self._tui.session_dir),
        )
        if formatted is None:
            return ""  # not cached: a live child is stamped after its import
        headline, rationale = formatted
        rat = f": {rationale[:100]}" if rationale else ""
        self._compare_line = f"\ncompare: {headline}{rat}"
        return self._compare_line

    def _driver(self) -> tuple[str, str]:
        """Return the actor line before a model call, and the role the session runs as.

        Read once per execution, since a resume can pick another role or model. A launching run
        has no manifest for a moment, so nothing is cached until it exists.

        Returns:
            The line as `actor / model`, or "(unknown)" without a manifest or a driver; and the
            role the session runs as, "" for its mode's own.
        """
        execution = self._tui.state.execution_id
        if self._recorded is None or self._recorded[0] != execution:
            try:
                m = manifest.read_manifest(self._tui.session_dir)
            except manifest.ManifestError:
                return "(unknown)", ""
            line, driver = "(unknown)", m.models.driver
            if driver is not None and m.mode in kinds.SESSION_KINDS:
                model = format.format_driver(driver.model, m.picked_role)
                line = f"{kinds.SESSION_KINDS[m.mode].role} / {model}"
            self._recorded = (execution, line, m.picked_role)
        return self._recorded[1], self._recorded[2]

    def _lineage_top(self) -> str:
        """Return the fork lineage line, read once; the web header and `sessions show` share it."""
        if self._lineage_line is None:
            lineage = wire.manifest_header(self._tui.session_dir).get("forked_from", "")
            self._lineage_line = f"\nforked from: {lineage}" if lineage else ""
        return self._lineage_line

    def _branch_top(self) -> str:
        """Return the branch line: the run branch and its base, or the branch merged.

        Cached while the run lives. A finished run re-reads it every few seconds,
        since the auto-merge happens after the end while a held screen keeps
        repainting; a resume in place drops the cache, since a commit past the stamp
        unmakes the merge. Where agent6's git cannot run in the checkout's jail, the
        line is the manifest's word and says so, re-read every few seconds too.

        Returns:
            The line, starting with a newline; "" while the run has no manifest or no branch.
        """
        finished = self._tui.state.finished
        if finished != self._branch_finished:
            self._branch_finished = finished
            self._branch_line = None
        now = time.monotonic()
        if self._branch_line is not None and now < self._branch_recheck_at:
            return self._branch_line
        recheck_s, unchecked = 5.0 if finished else math.inf, ""
        session_dir = self._tui.session_dir
        try:
            facts = wire.manifest_branches(session_dir, repo=pathlib.Path.cwd())
        except errors.GitJailUnavailableError as exc:
            recheck_s, unchecked = 5.0, f" (not checked: {exc})"
            facts = wire.manifest_branches(session_dir)
        line = facts.get("branch_line", "")
        if not line:
            return ""  # not cached: a launching run has no manifest yet
        self._branch_line = f"\nbranch: {line}{unchecked}"
        self._branch_recheck_at = now + recheck_s
        return self._branch_line

    @staticmethod
    def _pins_top(s: state_types.SessionState) -> str:
        """Return the pinned instructions line."""
        return f"\npins: {' | '.join(s.pins)}" if s.pins else ""

    def _serving_top(self) -> str:
        """Return the serving line: the listening ports and the `agent6 forward` line.

        Returns:
            The line, starting with a newline; "" while nothing listens.
        """
        ports = process.listening_ports(self._tui.session_dir)
        if not ports:
            return ""
        listed = ", ".join(str(p) for p in ports)
        return f"\nserving: {listed} · agent6 forward {self._tui.session_dir.name} {ports[0]}"

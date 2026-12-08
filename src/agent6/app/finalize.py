# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""The end of a run.

The composed end block, the exit code, the auto-merge and auto-stash finalizers,
and the operator notify hook.
"""

from __future__ import annotations

import collections
import contextlib
import json
import pathlib
import shlex
from collections.abc import Callable, Collection

from agent6 import budget as agent6_budget
from agent6 import errors, terminal
from agent6.app import merge
from agent6.app import reporter as app_reporter
from agent6.config import model as config_model
from agent6.harness import advice, loop_snapshot
from agent6.sessions import budget_events, event_log
from agent6.sessions import layout as sessions_layout
from agent6.sessions import manifest as sessions_manifest
from agent6.vcs.git import ops as git_ops
from agent6.vcs.git import read as git_read
from agent6.viewmodel import format, listing, wire
from agent6.viewmodel.session import log as session_log
from agent6.viewmodel.session import status as session_status

# The run stopped at its budget; resumable from its snapshot once the cap is raised.
_EXIT_BUDGET_EXHAUSTED = 3
# The agent finished but the gate was red, or unverified under a harness gate; the group and a
# BLOCK verdict too.
EXIT_VERIFY_FAILED = 4
# The run finished with edits in the working tree but made no commit.
EXIT_NO_COMMIT = 5
# The operator stopped the run: Ctrl-C, `agent6 stop`, the pause menu, the commit hook.
EXIT_OPERATOR_STOP = 130


def session_exit_code(
    result: loop_snapshot.SessionResult, *, harness_gate: bool, stranded: bool = False
) -> int:
    """Map a finished run to its process exit code.

    A non-zero exit says something went wrong. A red gate is wrong; an unverified finish is
    wrong only under a harness gate (`harness.verify.when` other than `never`), where the
    harness promised a verdict it could not give; with the harness gate off, the model's own
    verification is its business and an unverified finish exits 0, still labelled
    `unverified`. A red gate outranks stranded edits. An operator stop exits 130 whatever
    the gate said, so a script tells it from a crash.

    Args:
        result: The session's result.
        harness_gate: Whether the harness runs the gate (`harness.verify.when` is not `never`).
        stranded: Whether the run left edits in the working tree without making a commit.

    Returns:
        0 for a green, gateless or unjudged finish, 130 an operator stop, 3 budget, 4 red or
        unverified under a harness gate and a `run --parallel` run whose children's gates crowned
        none, 5 stranded, 1 else.
    """
    if result.reason in session_status.OPERATOR_STOPS:
        return EXIT_OPERATOR_STOP
    if result.reason == "no_child_passed":
        return EXIT_VERIFY_FAILED
    if result.completed:
        if result.verification == "failed" or (
            result.verification == "unverified" and harness_gate
        ):
            return EXIT_VERIFY_FAILED
        return EXIT_NO_COMMIT if stranded else 0
    if result.reason == "budget_exhausted":
        return _EXIT_BUDGET_EXHAUSTED
    return 1


def stranded_edits(
    result: loop_snapshot.SessionResult,
    layout: sessions_layout.SessionLayout,
    cwd: pathlib.Path,
    hidden: frozenset[str] = frozenset(),
) -> bool:
    """Tell whether a completed run left edits in the working tree without making a commit.

    A run with no chain to commit to, or one configured never to commit, leaves the
    tree as it is by design. The exit code and the end banner read this one predicate.

    Args:
        result: The session's result.
        layout: The session's layout.
        cwd: The checkout.
        hidden: The run's hidden paths inside the repository, left out like its
            untracked files.

    Returns:
        Whether the edits are stranded.
    """
    if not result.completed:
        return False
    try:
        manifest = sessions_manifest.read_manifest(layout.session_dir)
    except sessions_manifest.ManifestError:
        return False
    if manifest.mode != "run" or manifest.git_control == "model":
        return False
    if not manifest.policy.commit_per_turn:
        return False
    merged = manifest.merged is not None and git_read.merge_stamp_holds(
        cwd, manifest.session_id, manifest.run_branch or "", manifest.merged.tip
    )
    if merged or wire.commits_ref(manifest, cwd):
        return False
    dirty = False
    with contextlib.suppress(errors.GitError):
        exclude = sessions_layout.read_untracked_at_start(layout.session_dir) | hidden
        dirty = not git_read.status(cwd, exclude=exclude).is_clean
    return dirty


AUTO_MERGE_ENDS = ("finish_session", "children_ranked")


def auto_merge_eligible(result: loop_snapshot.SessionResult) -> bool:
    """Tell whether the run qualifies for an automatic checkout merge.

    Args:
        result: The session's result.

    Returns:
        Whether the run finished with its own passing gate or no gate.
    """
    return (
        result.completed
        and result.reason in AUTO_MERGE_ENDS
        and result.verification in ("passed", "not_applicable")
        and result.child_verification is None
    )


def _sandbox_unreachable_tools(layout: sessions_layout.SessionLayout) -> list[str]:
    """List the binaries the run flagged as present on the host but unreachable in the jail.

    Args:
        layout: The session's layout.

    Returns:
        The binaries, in first-seen order.
    """
    out: list[str] = []
    try:
        for line in layout.logs_path.read_text(encoding="utf-8").splitlines():
            if '"jail.tool_unreachable"' not in line:
                continue
            try:
                binary = json.loads(line).get("binary")
            except ValueError:
                continue
            if isinstance(binary, str) and binary and binary not in out:
                out.append(binary)
    except OSError:
        pass
    return out


def _print_next_session(
    layout: sessions_layout.SessionLayout, *, completed: bool, reporter: app_reporter.Reporter
) -> None:
    """Print the next step after a plan or ask that produced something to act on.

    A plan's hints follow its plan.md, which only `finish_planning` writes; an ask's
    hint follows a completed session.

    Args:
        layout: The session's layout.
        completed: Whether the session finished deliberately.
        reporter: Receives the lines.
    """
    with contextlib.suppress(sessions_manifest.ManifestError):
        mode = sessions_manifest.read_manifest(layout.session_dir).mode
        session_id = layout.session_id
        if mode == "plan":
            # The plan is the deliverable, printed like an ask prints its answer.
            with contextlib.suppress(OSError):
                plan = (layout.session_dir / "plan.md").read_text(encoding="utf-8").rstrip()
                if plan:
                    reporter.out(f"\n{plan}")
                    reporter.out(f"\nedit:     agent6 plan edit {session_id}")
                    reporter.out(f'revise:   agent6 resume {session_id} --steer "<what to change>"')
                    reporter.out(f"execute:  agent6 run --from {session_id}")
        elif mode == "ask" and completed:
            reporter.out(f'\nnext:  agent6 run --from {session_id} "<what to do with it>"')


def _print_red_gate(
    result: loop_snapshot.SessionResult,
    *,
    layout: sessions_layout.SessionLayout,
    reporter: app_reporter.Reporter,
) -> None:
    """Explain a red gate from the session's recorded baseline.

    A gate that ran out its limit gave no verdict, so the block names the limit to raise.
    Only an unknown baseline needs the recipe for checking the base.

    Args:
        result: The session's result.
        layout: The session's layout.
        reporter: Receives the lines.
    """
    if result.verification != "failed" or result.reason == "gate_red_at_base":
        return
    scan = session_log.scan_session_log(layout.logs_path)
    if limit := scan.verify_timeout_s:
        reporter.out(
            f"\nthe verify gate ran out its {limit:.0f}s limit (harness.verify.timeout_s),"
            " so it gave no verdict on the final tree."
        )
        reporter.out(
            "  raise the limit:  agent6 config set --repo harness.verify.timeout_s <seconds>"
        )
        return
    gate = ()
    base = ""
    with contextlib.suppress(sessions_manifest.ManifestError):
        m = sessions_manifest.read_manifest(layout.session_dir)
        gate, base = m.harness.gate.command, (m.forked_from_sha or m.base_sha)
    if not (gate and base):
        return
    if scan.baseline_ok is not None:
        if scan.gate_swapped:
            # Another gate's verdict says nothing about this one.
            reporter.out(
                f"\nthe gate changed since the base ({base[:12]}) was checked, so nothing says"
                " what this gate did there."
            )
        elif scan.baseline_ok:
            reporter.out(
                f"\nthe gate was green at the base ({base[:12]}); this run's edits made it red."
            )
        else:
            reporter.out(
                f"\nthe gate was red at the base ({base[:12]}) and red at the finish; the"
                " failures were not compared."
            )
        return
    reporter.out(
        f"\nthe gate is red, and nothing checked it before this run started ({base[:12]})."
    )
    # A worktree, not a stash: the run's work is committed, so a stash would exclude nothing.
    reporter.out("  to see whether this run caused it, check out the base commit somewhere else:")
    reporter.out(f"    git worktree add /tmp/agent6-base {base[:12]} \\")
    reporter.out(f"      && (cd /tmp/agent6-base && {shlex.join(gate)})")


def _left_no_tree_of_its_own(
    manifest: sessions_manifest.SessionManifest | None,
    layout: sessions_layout.SessionLayout,
    cwd: pathlib.Path,
    hidden: frozenset[str],
) -> bool:
    """Return whether the run left no tree of its own to inspect or verify.

    Args:
        manifest: The session's manifest, or None when it cannot be read.
        layout: The session's layout.
        cwd: The checkout.
        hidden: The run's hidden paths inside the repository.

    Returns:
        True only with no run commits, HEAD at the known base and no visible changes.
    """
    if manifest is None or not manifest.base_sha:
        return False
    try:
        if wire.commits_ref(manifest, cwd):
            return False
        exclude = sessions_layout.read_untracked_at_start(layout.session_dir) | hidden
        st = git_read.status(cwd, exclude=exclude)
    except errors.GitError:
        return False
    return st.head_sha == manifest.base_sha and st.is_clean


def _print_unverified(
    result: loop_snapshot.SessionResult,
    *,
    layout: sessions_layout.SessionLayout,
    cwd: pathlib.Path,
    reporter: app_reporter.Reporter,
    hidden: frozenset[str],
) -> None:
    """Say what is missing after a gated end nothing observed.

    A run that left no tree of its own has nothing to verify. The verify errand is a
    finished run's: a steer redirects an unfinished one, whose plain resume runs the gate
    at its end.

    Args:
        result: The session's result.
        layout: The session's layout.
        cwd: The checkout.
        reporter: Receives the lines.
        hidden: The run's hidden paths inside the repository.
    """
    if result.verification != "unverified":
        return
    manifest = None
    with contextlib.suppress(sessions_manifest.ManifestError):
        manifest = sessions_manifest.read_manifest(layout.session_dir)
    if _left_no_tree_of_its_own(manifest, layout, cwd, hidden):
        return
    reporter.out(
        "\nnothing verified the final tree: no verify ran this execution, or the tree changed"
        " after the last green."
    )
    if result.completed:
        reporter.out(
            f'  resume and run the gate:  agent6 resume {layout.session_id} --steer "verify"'
        )


def _print_stale_gate(
    result: loop_snapshot.SessionResult, *, reporter: app_reporter.Reporter
) -> None:
    """Print the worker's proposed gate replacement, and that nothing moved.

    Applying the proposal is the operator's call: agent6 cannot tell a gate that judges the
    work from one that always passes, so it offers no command to install it. A proposal over
    a green gate is not shown: nothing found fault with that gate.

    Args:
        result: The session's result.
        reporter: Receives the lines.
    """
    if not result.stale_gate or result.verification not in ("failed", "unverified"):
        return
    reporter.out("\nthe worker says this run's verify gate no longer matches the task:")
    note = " ".join(result.stale_gate.split())
    clipped = "..." if len(note) > STALE_GATE_NOTE_MAX_CHARS else ""
    reporter.out(f"  it says: {note[:STALE_GATE_NOTE_MAX_CHARS]}{clipped}")
    reporter.out(
        "  nothing changed; if it is right, set the gate yourself:"
        ' agent6 config set --repo harness.verify.command \'["<runner>", "<arg>"]\''
    )


# A proposal is printed on one line; a longer one is the worker's prose, clipped.
STALE_GATE_NOTE_MAX_CHARS = 200


def _print_settled(
    result: loop_snapshot.SessionResult,
    *,
    layout: sessions_layout.SessionLayout,
    reporter: app_reporter.Reporter,
) -> None:
    """Say the harness ended the run over a green gate, and how to go on with it.

    The run exits 0, so this block tells the operator the worker declared nothing done.

    Args:
        result: The session's result.
        layout: The session's layout.
        reporter: Receives the lines.
    """
    if result.reason != "verify_settled":
        return
    reporter.out(
        "\nthe worker never called finish_session: the harness ended the run"
        " when the tree stopped changing."
    )
    reporter.out(f"  if the task is unfinished:  agent6 resume {layout.session_id}")


def settle_budget(budget: agent6_budget.BudgetTracker, events: event_log.EventSink) -> None:
    """Read each metered plan once more and journal the figure every end block and listing shows.

    Args:
        budget: The execution's tracker.
        events: The session journal.
    """
    if budget.settle():
        budget_events.emit_budget_update(budget, events.emit)


def print_child_config_notes(
    session_dir: pathlib.Path, *, reporter: app_reporter.Reporter, prefix: str = ""
) -> None:
    """Print recorded snapshot losses without inferring selections from the child config.

    Args:
        session_dir: The child's current or imported session directory.
        reporter: Receives the lines.
        prefix: The child label in a parent's report.
    """
    with contextlib.suppress(sessions_manifest.ManifestError):
        lineage = sessions_manifest.read_manifest(session_dir).parallel
        if lineage is not None:
            for note in lineage.config_notes:
                reporter.out(f"  {prefix}config note: {note}")


def _print_outcome(
    result: loop_snapshot.SessionResult,
    summary: listing.SessionSummary,
    *,
    console_stream: bool,
    reporter: app_reporter.Reporter,
) -> None:
    word, reason = summary.status, summary.detail
    if not console_stream:
        # Headless: this block is the only end output.
        headline = format.status_label(word, reason)
        reporter.out(f"\n{headline}")
        if result.summary:
            reporter.out(f"  {result.summary}")
    elif result.reason == "silent_finish":
        # The stream showed the model's closing text; the open-task note is the harness's own.
        if note := advice.open_tasks_note(result.summary):
            reporter.out(f"  {note}")
    elif result.summary and result.reason not in ("finish_session", "finish_planning"):
        # The stream's done line carries a clean finish's summary only; a failure's reason
        # reaches the operator here alone.
        reporter.out(f"  {result.summary}")


def print_session_end(
    result: loop_snapshot.SessionResult,
    *,
    layout: sessions_layout.SessionLayout,
    cwd: pathlib.Path,
    budget: agent6_budget.BudgetTracker,
    console_stream: bool,
    reporter: app_reporter.Reporter,
    hidden: frozenset[str] = frozenset(),
) -> None:
    """Print the run's outcome, summary, cost, review and next step.

    Args:
        result: The session's result.
        layout: The session's layout.
        cwd: The checkout.
        hidden: The run's hidden paths inside the repository, left out like its
            untracked files.
        budget: The execution's tracker.
        console_stream: Whether a live console view already rendered the done line.
        reporter: Receives the lines.
    """
    summary = listing.summarize_session_dir(layout.session_dir)
    if not reporter.end_in_transcript:
        _print_outcome(result, summary, console_stream=console_stream, reporter=reporter)
    if result.child_verification:
        reporter.out(f"  final tree {result.child_verification.label}")
    if unreachable := _sandbox_unreachable_tools(layout):
        # One remedy for the set, not one per binary.
        names = ", ".join(f"`{b}`" for b in unreachable)
        verb = "is" if len(unreachable) == 1 else "are"
        reporter.out(
            f"\nWARNING: {names} {verb} installed on this machine but did not work"
            " inside agent6's sandbox."
        )
        reporter.out(
            "  Likely a per-user or version-manager install (rustup, pyenv, nvm)"
            " whose toolchain the sandbox does not expose. Fix options:"
        )
        reporter.out("    - run them from a clean shell (a system-wide install)")
        reporter.out("    - install them into a standard bin dir (~/.local/bin, /usr/local/bin)")
        reporter.out("    - grant their real directories via [sandbox].extra_read_paths")
        reporter.out("    - run with --disable-sandbox")
    print_child_config_notes(layout.session_dir, reporter=reporter)
    _print_next_session(layout, completed=result.completed, reporter=reporter)
    _print_red_gate(result, layout=layout, reporter=reporter)
    _print_unverified(result, layout=layout, cwd=cwd, reporter=reporter, hidden=hidden)
    _print_stale_gate(result, reporter=reporter)
    _print_settled(result, layout=layout, reporter=reporter)
    reporter.out("")
    reporter.cost(budget.format_summary(include_stop_reason=result.reason != "budget_exhausted"))
    scan = session_log.scan_session_log(layout.logs_path)
    print_session_usage(scan, emit=reporter.cost)
    for panel in reversed(scan.review.panels):
        if panel.execution_id != scan.execution_id or panel.result is None:
            continue
        # The gate counts blocking model routes; two reviewers can share a route.
        votes: collections.Counter[str] = collections.Counter(
            reviewer.verdict for reviewer in panel.reviewers
        )
        labels = {"block": "with block findings", "pass": "passed", "abstain": "abstained"}
        counted = ", ".join(f"{votes[v]} {label}" for v, label in labels.items() if votes[v])
        outcome = counted or "no reviewer replies recorded"
        if panel.completion == "inconclusive":
            outcome = f"inconclusive ({outcome})"
        reporter.out(f"  last review panel: {outcome}")
        break
    if findings := summary.merge_note():
        reporter.out(f"  {findings}")
    reporter.out(f"  evidence:    agent6 sessions receipt {layout.session_id}")
    _print_run_branch_footer(result, layout=layout, cwd=cwd, reporter=reporter, hidden=hidden)


_LEFT_OUT_CAP = 10  # paths the end summary's left-out line names before it counts the rest


def _print_run_branch_footer(
    result: loop_snapshot.SessionResult,
    *,
    layout: sessions_layout.SessionLayout,
    cwd: pathlib.Path,
    reporter: app_reporter.Reporter,
    hidden: frozenset[str] = frozenset(),
) -> None:
    """Print where the run's changes are, every claim checked against git.

    Args:
        result: The session's result.
        layout: The session's layout.
        cwd: The checkout.
        hidden: The run's hidden paths inside the repository, left out like its
            untracked files.
        reporter: Receives the lines.
    """
    run_branch = ""
    base_branch = ""
    merged_into = ""
    manifest: sessions_manifest.SessionManifest | None = None
    with contextlib.suppress(sessions_manifest.ManifestError):
        manifest = sessions_manifest.read_manifest(layout.session_dir)
        run_branch = manifest.run_branch or ""
        base_branch = manifest.base_branch
        if manifest.merged is not None and git_read.merge_stamp_holds(
            cwd, manifest.session_id, run_branch, manifest.merged.tip
        ):
            merged_into = manifest.merged.into or base_branch
    if result.completed and manifest is not None and manifest.git_control == "model":
        _print_model_git_footer(manifest, layout=layout, cwd=cwd, reporter=reporter, hidden=hidden)
    elif result.completed and merged_into:
        # The merge stamp survives pruning of the run branch.
        reporter.out(f"\nchanges merged into {merged_into}")
        reporter.out(f"  inspect:     agent6 sessions diff {layout.session_id}")
    elif result.completed and manifest is not None and (where := wire.commits_ref(manifest, cwd)):
        # The run branch, or the chain ref a branchless run commits to.
        reporter.out(f"\nchanges are on {where}")
        reporter.out(f"  merge with:  {merge.merge_command(layout.session_id, base_branch)}")
        reporter.out(f"  inspect:     agent6 sessions diff {layout.session_id}")
        # An operator who checked the run branch out should know how to leave it.
        current = ""
        with contextlib.suppress(errors.GitError):
            current = git_read.head_commit(cwd)[1]
        if run_branch and current == run_branch and base_branch and base_branch != run_branch:
            reporter.out(f"  you are on {run_branch}; return with: git switch {base_branch}")
    elif result.completed and manifest is not None and not manifest.policy.commit_per_turn:
        where = f"the worktree {manifest.worktree}" if manifest.worktree else "the working tree"
        reporter.out(
            "\nnothing was committed ([git].commit_per_turn = false): the run's edits are in"
            f" {where}"
        )
    elif result.completed and (manifest is None or manifest.mode not in ("plan", "ask")):
        # A plan or an ask never commits: its deliverable is printed above.
        _print_no_commit_footer(
            result,
            layout=layout,
            cwd=cwd,
            run_branch=run_branch,
            reporter=reporter,
            hidden=hidden,
        )
    elif (
        not result.completed
        and result.turns == 0
        and not (layout.session_dir / "loop_state.json").is_file()
    ):
        # A fresh run that never reached a turn has no snapshot for a resume to continue.
        fix = " once the setup command works" if result.reason == "setup_command_failed" else ""
        reporter.out(f"\nno turn ran, so there is nothing to resume: start the run again{fix}")
    elif not result.completed:
        reporter.out(f"\nresume with:  agent6 resume {layout.session_id}")
    ref = merged_into or (wire.commits_ref(manifest, cwd) if manifest is not None else "")
    _print_left_out(layout, cwd=cwd, ref=ref, reporter=reporter)


def _print_model_git_footer(
    manifest: sessions_manifest.SessionManifest,
    *,
    layout: sessions_layout.SessionLayout,
    cwd: pathlib.Path,
    reporter: app_reporter.Reporter,
    hidden: frozenset[str],
) -> None:
    """Say where a model-controlled run's work is: an imported child's ref, else the checkout.

    Args:
        manifest: The session's manifest.
        layout: The session's layout.
        cwd: The checkout.
        reporter: Receives the lines.
        hidden: The run's hidden paths inside the repository.
    """
    if _left_no_tree_of_its_own(manifest, layout, cwd, hidden):
        return
    st: git_read.GitStatus | None = None
    with contextlib.suppress(errors.GitError):
        exclude = sessions_layout.read_untracked_at_start(layout.session_dir) | hidden
        st = git_read.status(cwd, exclude=exclude)
    where = wire.commits_ref(manifest, cwd) or _checkout_name(st, manifest.worktree)
    reporter.out(f'\ngit was model-controlled ([git].control = "model"); its work is on {where}')
    if st is not None and st.modified_count:
        reporter.out(f"  tracked files with uncommitted changes: {st.modified_count}")
    if st is not None and st.untracked_count:
        reporter.out(f"  new untracked files: {st.untracked_count}")
    reporter.out("  inspect it with plain git (status/log/diff); sessions merge does not apply")


def _checkout_name(st: git_read.GitStatus | None, worktree: pathlib.Path | None) -> str:
    """Name a checkout by its branch, else by its detached commit and its worktree.

    Args:
        st: The checkout's status, or None when git could not read it.
        worktree: The run's worktree, when it has one.

    Returns:
        The name the footer prints after "its work is on".
    """
    if st is None or not st.head_sha:
        return "the current checkout"
    if st.branch:
        return st.branch
    commit = f"commit {st.head_sha[:12]} (detached HEAD)"
    return f"{commit} in {worktree}" if worktree else commit


def _print_left_out(
    layout: sessions_layout.SessionLayout,
    *,
    cwd: pathlib.Path,
    ref: str,
    reporter: app_reporter.Reporter,
) -> None:
    """Print the edited paths the run's commits leave out, each checked against git.

    Args:
        layout: The session's layout.
        cwd: The checkout.
        ref: The ref holding the run's commits; "" when it recorded none.
        reporter: Receives the line.
    """
    left_out = session_log.scan_session_log(layout.logs_path).left_out
    if not left_out:
        return
    try:
        held = git_read.tree_paths(cwd, ref) if ref else frozenset[str]()
    except errors.GitError:
        return
    reasons = {"ignored": "ignored by git", "untracked": "untracked before the run"}
    # A path a later commit holds, or one gone from disk, is no longer left out.
    items = [
        f"{terminal.printable_name(path)} ({reasons[why]})"
        for path, why in left_out
        if path not in held and (cwd / path).is_file()
    ]
    if len(items) > _LEFT_OUT_CAP:
        items[_LEFT_OUT_CAP:] = [f"... {len(items) - _LEFT_OUT_CAP} more"]
    if items:
        reporter.out(f"  not in the run's commits: {', '.join(items)}")


def _print_no_commit_footer(
    result: loop_snapshot.SessionResult,
    *,
    layout: sessions_layout.SessionLayout,
    cwd: pathlib.Path,
    run_branch: str,
    reporter: app_reporter.Reporter,
    hidden: frozenset[str] = frozenset(),
) -> None:
    """Print the footer for a run that recorded no commit.

    Stranded edits are a failure, a clean tree means the run recorded nothing, and a
    tree git cannot read gets an honest unknown.

    Args:
        result: The session's result.
        layout: The session's layout.
        cwd: The checkout.
        hidden: The run's hidden paths inside the repository, left out like its
            untracked files.
        run_branch: The promised branch, or "".
        reporter: Receives the lines.
    """
    try:
        exclude = sessions_layout.read_untracked_at_start(layout.session_dir) | hidden
        tree_clean: bool | None = git_read.status(cwd, exclude=exclude).is_clean
    except errors.GitError as exc:
        tree_clean = None
        reporter.out(
            f"\ncould not check the working tree (git failed: {exc}); inspect it manually."
        )
    if tree_clean is not None and stranded_edits(result, layout, cwd, hidden=hidden):
        where = f" on {run_branch}, so the branch was never created" if run_branch else ""
        reporter.out(f"\nWARNING: the run finished with no commit{where}.")
        reporter.out(
            "  Edits are left uncommitted in the working tree (the commit failed; see the run log)."
        )
        reporter.out(f"  retry after fixing the cause:  agent6 resume {layout.session_id}")
    elif tree_clean is True:
        reporter.out("\nno changes were committed")


def print_session_usage(scan: session_log.LogScan, *, emit: Callable[[str], None]) -> None:
    """Print session-wide cache use and spend across executions.

    Args:
        scan: The session's journal fold.
        emit: Receives the lines on the caller's cost channel.
    """
    for line in scan.cache_usage.lines():
        emit(f"  {line}")
    if scan.executions > 1 and scan.budget_seen:
        emit(f"  RUN TOTAL (all {scan.executions} executions): {scan.usage_cell}")


def print_interrupt_end(
    *,
    layout: sessions_layout.SessionLayout,
    cwd: pathlib.Path,
    budget: agent6_budget.BudgetTracker,
    reporter: app_reporter.Reporter,
) -> None:
    """Print the cost so far and the resume and branch-return hints after an interrupt.

    Args:
        layout: The session's layout.
        cwd: The checkout.
        budget: The execution's tracker.
        reporter: Receives the lines.
    """
    reporter.out("")
    reporter.cost(budget.format_summary())
    print_session_usage(session_log.scan_session_log(layout.logs_path), emit=reporter.cost)
    reporter.out(f"\nresume with:  agent6 resume {layout.session_id}")
    run_branch = ""
    base_branch = ""
    with contextlib.suppress(sessions_manifest.ManifestError):
        manifest = sessions_manifest.read_manifest(layout.session_dir)
        run_branch = manifest.run_branch or ""
        base_branch = manifest.base_branch
    if run_branch:
        current = ""
        with contextlib.suppress(errors.GitError):
            current = git_read.head_commit(cwd)[1]
        if current == run_branch and base_branch and base_branch != run_branch:
            reporter.out(f"  you are on {run_branch}; return with: git switch {base_branch}")


def finalize_auto_merge(
    cwd: pathlib.Path,
    *,
    layout: sessions_layout.SessionLayout,
    cfg: config_model.Config,
    reporter: app_reporter.Reporter,
    budget: agent6_budget.BudgetTracker | None = None,
    events: event_log.EventSink | None = None,
    worker_lock_fd: int | None = None,
) -> None:
    """Merge the run branch into its base with `git.merge_method`, best-effort.

    Ref plumbing only: the checkout is never switched. On a conflict or error the
    run's refs stay intact and the note says how to merge by hand.

    Args:
        cwd: The repository holding the target branch: the checkout, or the
            repository a session's clone belongs to.
        layout: The session's layout.
        cfg: The run's config.
        reporter: Receives the notes.
        budget: The tracker a squash message's model call bills, when one runs.
        events: The sink the merge's events go to.
        worker_lock_fd: The executing lifecycle's held session writer lock.
    """
    try:
        manifest = sessions_manifest.read_manifest(layout.session_dir)
    except sessions_manifest.ManifestError:
        return
    base_branch = manifest.base_branch
    # The visible branch, else the chain ref; an unborn ref has nothing to merge.
    run_branch = manifest.run_branch or git_read.chain_ref_for(manifest.session_id)
    if not base_branch or git_read.chain_tip(cwd, run_branch) is None:
        return
    identity = merge.commit_identity(cfg, layout.session_dir, manifest)
    try:
        git_read.verify_git_identity(cwd, identity)
    except errors.GitError as exc:
        reporter.note(
            f"auto_merge skipped: {exc}",
        )
        return
    outcome = merge.execute_merge(
        cwd,
        layout=layout,
        manifest=manifest,
        run_branch=run_branch,
        target=base_branch,
        base_sha=manifest.base_sha,
        method=cfg.git.merge_method,
        message=None,
        cfg=cfg,
        identity=identity,
        budget=budget,
        events=events,
        warn=reporter.note,
        worker_lock_fd=worker_lock_fd,
    )
    if outcome.status == "merged":
        reporter.note(
            f"auto_merged {run_branch} into {base_branch} "
            f"({cfg.git.merge_method}) -> {outcome.merged_sha[:12]}"
        )
        if kept := merge.left_behind_line(base_branch, outcome):
            reporter.note(kept)
    elif outcome.status == "noop":
        reporter.note(f"{merge.noop_merge_line(run_branch, base_branch, outcome)}.")
    elif outcome.status == "conflict":
        reporter.note(
            f"auto_merge into {base_branch} hit conflicts "
            f"({', '.join(outcome.conflicts)}); nothing was moved and {run_branch} is "
            f"intact. Merge by hand:\n    git merge {run_branch}"
        )
    else:
        reporter.note(
            f"auto_merge failed: {outcome.error}",
        )
    if outcome.stamp_error:
        reporter.note(
            f"merge record could not be written: {outcome.stamp_error};"
            " `sessions prune` will call this branch unmerged"
        )
    # auto_prune is a branch verb: the chain ref stays as the run's record.
    merged = outcome.status == "merged" or outcome.recorded
    if merged and cfg.git.auto_prune and manifest.run_branch:
        if git_ops.delete_branch_if_merged(cwd, run_branch):
            reporter.note(f"auto_pruned {run_branch}")
        else:
            reporter.note(
                f"auto_prune kept {run_branch} (squash-merged, unreachable; "
                f"remove with: git branch -D {run_branch})"
            )


def _stash_apply_cmd(cwd: pathlib.Path, sha: str, base_branch: str, *, in_worktree: bool) -> str:
    """Word the manual-recovery command for a stash, by sha since a position rots.

    Args:
        cwd: The checkout.
        sha: The stash commit.
        base_branch: The base branch, used for a run without a worktree.
        in_worktree: Whether cwd is the session's own worktree.

    Returns:
        The worktree's apply command, or an apply on the base branch for a checkout run.
    """
    if in_worktree:
        return shlex.join(["git", "-C", str(cwd), "stash", "apply", sha])
    apply = f"git stash apply {sha}"
    current = ""
    with contextlib.suppress(errors.GitError):
        current = git_read.head_commit(cwd)[1]
    return f"git checkout {base_branch} && {apply}" if current != base_branch else apply


def stash_recovery_hint(
    cwd: pathlib.Path, *, session_id: str, base_branch: str, in_worktree: bool = False
) -> str | None:
    """Word how to restore the run's pre-run auto-stash by hand.

    Args:
        cwd: The checkout.
        session_id: The run whose stash it is.
        base_branch: The base branch, used for a run without a worktree.
        in_worktree: Whether cwd is the session's own worktree.

    Returns:
        The command, or None when the run pushed no stash.
    """
    entry = git_read.find_stash(cwd, git_ops.auto_stash_message(session_id))
    if entry is None:
        return None
    return _stash_apply_cmd(cwd, entry.sha, base_branch, in_worktree=in_worktree)


def finalize_auto_stash(
    cwd: pathlib.Path,
    *,
    base_branch: str,
    run_branch: str | None,
    auto_pop: bool,
    session_id: str,
    in_worktree: bool = False,
    exclude: Collection[str] = (),
    reporter: app_reporter.Reporter,
) -> None:
    """Restore the pre-run auto-stash when that is safe, else say how to.

    The stash is found by the run-id message it was pushed with and restored by its
    sha, never by position: a stash pushed during the run sits at stash@{0}.

    Args:
        cwd: The checkout.
        base_branch: The base branch, used for a run without a worktree.
        run_branch: The run's branch, or None.
        auto_pop: Whether to restore it; off prints the command instead.
        session_id: The run whose stash it is.
        in_worktree: Whether cwd is the session's own worktree.
        exclude: The operator's untracked files, left out of the status check.
        reporter: Receives the notes.
    """
    message = git_ops.auto_stash_message(session_id)
    entry = git_read.find_stash(cwd, message)
    if entry is None:
        reporter.note("pre-run auto-stash not found (already restored?); nothing to pop")
        return
    # apply by sha keeps the stash; the operator drops it once confirmed.
    apply = f"git stash apply {entry.sha}"
    recover = _stash_apply_cmd(cwd, entry.sha, base_branch, in_worktree=in_worktree)
    if not auto_pop:
        reporter.note(f"pre-run changes are stashed; restore them with: {recover}")
        return
    try:
        st = git_read.status(cwd, exclude=exclude)
    except errors.GitError as exc:
        reporter.note(f"could not read the worktree ({exc}); restore with: {recover}")
        return
    if not in_worktree and run_branch and st.branch == run_branch:
        if not git_read.branch_exists(cwd, base_branch):
            reporter.note(
                f"base branch {base_branch} no longer exists; pre-run changes left "
                f"stashed (recover with: {apply})"
            )
            return
        try:
            git_ops.create_branch(cwd, base_branch)  # checks out the existing base branch
        except errors.GitError as exc:
            reporter.note(
                f"could not switch to {base_branch} to restore the stash ({exc}); "
                f"restore with: {recover}"
            )
            return
    where = f"in the worktree {cwd}" if in_worktree else f"onto {base_branch}"
    try:
        restored = git_ops.restore_stash(cwd, entry)
    except errors.GitError as exc:
        # The stash applied, but restoring a concurrent stash displaced by the drop failed.
        reporter.note(f"restored your pre-run changes {where}, but {exc}")
        return
    if restored:
        reporter.note(
            f"restored your pre-run changes {where}",
        )
    else:
        reporter.note(
            "could not restore your pre-run changes; your stash is preserved."
            f" Check git status for conflicts, then restore with: {recover}"
        )


def end_auto_stash(
    cwd: pathlib.Path,
    *,
    detached: bool,
    base_branch: str,
    run_branch: str | None,
    auto_pop: bool,
    session_id: str,
    in_worktree: bool = False,
    exclude: Collection[str] = (),
    reporter: app_reporter.Reporter,
) -> None:
    """Settle the stash an execution pushed at its start, when that execution ends.

    A detach leaves it stashed: a pop would feed the stashed files into the continuation's
    commits. The hint names the stash by sha, since a positional pop rots.

    Args:
        cwd: The checkout.
        detached: Whether the run continues in the background.
        base_branch: The base branch, used for a run without a worktree.
        run_branch: The run's branch, or None.
        auto_pop: Whether to restore it; off prints the command instead.
        session_id: The run whose stash it is.
        in_worktree: Whether cwd is the session's own worktree.
        exclude: The operator's untracked files, left out of the status check.
        reporter: Receives the notes.
    """
    if not detached:
        finalize_auto_stash(
            cwd,
            base_branch=base_branch,
            run_branch=run_branch,
            auto_pop=auto_pop,
            session_id=session_id,
            in_worktree=in_worktree,
            exclude=exclude,
            reporter=reporter,
        )
        return
    hint = stash_recovery_hint(
        cwd, session_id=session_id, base_branch=base_branch, in_worktree=in_worktree
    )
    reporter.note(
        "pre-run changes remain stashed while the run continues"
        f" in the background; after it ends, restore them with: {hint}"
        if hint
        else "pre-run changes remain stashed while the run continues"
        " in the background, but the stash could not be located; check"
        " `git stash list`"
    )

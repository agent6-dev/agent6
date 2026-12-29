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
from agent6 import budget_summary, errors, paths, terminal
from agent6.app import fork_worktrees, merge
from agent6.app import reporter as app_reporter
from agent6.config import model as config_model
from agent6.harness import loop_snapshot
from agent6.sessions import budget_events, child_dispatch, event_log, ipc_approvals
from agent6.sessions import layout as sessions_layout
from agent6.sessions import manifest as sessions_manifest
from agent6.vcs.git import history, ref_read, status_read, tree_read, worktree_ops
from agent6.vcs.git import read as git_read
from agent6.viewmodel import format, listing, wire
from agent6.viewmodel.session import log as session_log
from agent6.viewmodel.session import status as session_status


def session_exit_code(
    result: loop_snapshot.SessionResult, *, harness_gate: bool, stranded: bool = False
) -> int:
    """Return a finished run's process exit code.

    Args:
        result: The session's result.
        harness_gate: Whether the harness runs the gate (the role's `verify` is not `never`).
        stranded: Whether the run left edits in the working tree without making a commit.

    Returns:
        The code `session_status.exit_code` maps the result to.
    """
    return session_status.exit_code(
        verification=result.verification,
        stop_reason=result.reason,
        harness_gate=harness_gate,
        stranded=stranded,
    )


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
    merged = manifest.merged is not None and ref_read.merge_stamp_holds(
        cwd, manifest.session_id, manifest.run_branch or "", manifest.merged.tip
    )
    if merged or wire.commits_ref(manifest, cwd):
        return False
    dirty = False
    with contextlib.suppress(errors.GitError):
        exclude = sessions_layout.read_untracked_at_start(layout.session_dir) | hidden
        dirty = not status_read.status(cwd, exclude=exclude).is_clean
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


def _unreachable_tools(layout: sessions_layout.SessionLayout) -> list[str]:
    """List the host's executables that `run_command` failed to start twice in a row.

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
    scan: session_log.LogScan,
    *,
    layout: sessions_layout.SessionLayout,
    reporter: app_reporter.Reporter,
) -> None:
    """Explain a red gate from the session's recorded baseline.

    Args:
        scan: The session's journal fold.
        layout: The session's layout.
        reporter: Receives the lines.
    """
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
    commits = "; this session's commits came after that base" if scan.source_tip else ""
    reporter.out(
        f"\nthe gate is red, and no gate result was recorded for the base ({base[:12]}){commits}."
    )


def _own_clone(manifest: sessions_manifest.SessionManifest) -> pathlib.Path | None:
    """Return the session's own worktree when it is a clone, whose refs are not the repository's."""
    worktree = manifest.worktree
    return worktree if worktree is not None and fork_worktrees.is_clone(worktree) else None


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
    # Under model control the session's ref in a clone is a resume's copy: HEAD has the commits.
    head_only = manifest.git_control == "model" and _own_clone(manifest) is not None
    try:
        if not head_only and wire.commits_ref(manifest, cwd):
            return False
        exclude = sessions_layout.read_untracked_at_start(layout.session_dir) | hidden
        st = status_read.status(cwd, exclude=exclude)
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
    manifest = None
    with contextlib.suppress(sessions_manifest.ManifestError):
        manifest = sessions_manifest.read_manifest(layout.session_dir)
    if _left_no_tree_of_its_own(manifest, layout, cwd, hidden):
        return
    reporter.out(
        "\nnothing verified the final tree: no verify ran this execution, or the tree changed"
        " after the last green."
    )
    if not result.completed:
        return
    if (
        manifest is not None
        and manifest.policy.run_commands == "ask"
        and ipc_approvals.standing_answer(layout.session_dir, ipc_approvals.COMMAND_SCOPE)
        == "session-deny"
    ):
        reporter.out(
            '  This session\'s "deny all" blocks commands on resume while sandbox.run_commands'
            ' resolves to "ask".'
        )
    else:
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


def settle_budget(budget: agent6_budget.BudgetTracker, events: event_log.EventSink) -> None:
    """Read each metered plan once more and journal the figure every end block and listing shows.

    Args:
        budget: The execution's tracker.
        events: The session journal.
    """
    if budget.settle():
        budget_events.emit_budget_update(budget, events.emit)


def _print_outcome(
    result: loop_snapshot.SessionResult,
    summary: listing.SessionSummary,
    *,
    scan: session_log.LogScan,
    console_stream: bool,
    reporter: app_reporter.Reporter,
) -> None:
    if not console_stream:
        # No view showed the run: this block is the only end output.
        reporter.out(f"\n{format.status_label(summary.status, summary.detail)}")
        if result.summary:
            reporter.out(f"  {result.summary}")
    elif (
        result.summary
        and result.reason not in ("finish_session", "finish_planning")
        and result.summary.strip() != scan.end_summary
    ):
        # The stream showed the sentence the journal holds; this one is not there.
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
    block_on: str = "none",
    repo: pathlib.Path | None = None,
) -> None:
    """Print the run's outcome, summary, cost, review and next step.

    Args:
        result: The session's result.
        layout: The session's layout.
        cwd: The checkout.
        hidden: The run's hidden paths inside the repository, left out like its
            untracked files.
        budget: The execution's tracker.
        console_stream: Whether a console view already rendered the done line.
        reporter: Receives the lines.
        block_on: The run's `review.block_on`, under which a merge is offered.
        repo: The repository that a run in a clone belongs to; None for a run in the repository.
    """
    summary = listing.summarize_session_dir(layout.session_dir)
    scan = session_log.scan_session_log(layout.logs_path)
    if not reporter.end_in_transcript:
        _print_outcome(result, summary, scan=scan, console_stream=console_stream, reporter=reporter)
    if result.child_verification:
        reporter.out(f"  final tree {result.child_verification.label}")
    if unreachable := _unreachable_tools(layout):
        names = ", ".join(f"`{b}`" for b in unreachable)
        what, which = (
            ("is an executable file", "it")
            if len(unreachable) == 1
            else ("are executable files", "each of them")
        )
        reporter.out(
            f"\nWARNING: {names} {what} on this machine."
            f" `run_command` failed to start {which} twice in a row."
        )
    _print_next_session(layout, completed=result.completed, reporter=reporter)
    limit = scan.verify_timeout_s
    gate = session_status.gate_word(result.verification, timed_out=limit > 0)
    if gate == "timed_out":
        reporter.out(
            f"\nthe verify gate ran out its {limit:g}s limit (harness.verify.timeout_s),"
            " so it gave no verdict on the final tree."
        )
        reporter.out(
            "  raise the limit:  agent6 config set --repo harness.verify.timeout_s <seconds>"
        )
    elif gate == "failed" and result.reason != "gate_red_at_base":
        _print_red_gate(scan, layout=layout, reporter=reporter)
    elif gate == "unverified":
        _print_unverified(result, layout=layout, cwd=cwd, reporter=reporter, hidden=hidden)
    _print_stale_gate(result, reporter=reporter)
    reporter.out("")
    reporter.cost(
        budget_summary.format_summary(
            budget, include_stop_reason=result.reason != "budget_exhausted"
        )
    )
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
        if panel.reason:
            outcome += f"; {panel.reason}"
        reporter.out(f"  last review panel: {outcome}")
        break
    if findings := summary.merge_note():
        reporter.out(f"  {findings}")
    _print_run_branch_footer(
        result,
        layout=layout,
        cwd=cwd,
        repo=repo or cwd,
        offer=not merge.review_refusal(scan.review.merge_guard, block_on),
        reporter=reporter,
        hidden=hidden,
    )


_LEFT_OUT_CAP = 10  # paths the end summary's left-out line names before it counts the rest


def _print_run_branch_footer(
    result: loop_snapshot.SessionResult,
    *,
    layout: sessions_layout.SessionLayout,
    cwd: pathlib.Path,
    repo: pathlib.Path,
    offer: bool,
    reporter: app_reporter.Reporter,
    hidden: frozenset[str] = frozenset(),
) -> None:
    """Print where the run's changes are, every claim checked against git.

    The commits are those the repository holds; the working files are the checkout's.

    Args:
        result: The session's result.
        layout: The session's layout.
        cwd: The checkout.
        repo: The repository the checkout belongs to, itself or the origin of a clone.
        offer: Whether the review record permits the merge, so the command is named.
        hidden: The run's hidden paths inside the repository, left out like its
            untracked files.
        reporter: Receives the lines.
    """
    run_branch = ""
    base_branch = ""
    merged_into = ""
    manifest: sessions_manifest.SessionManifest | None = None
    uncopied: fork_worktrees.UncopiedCommits | None = None
    with contextlib.suppress(sessions_manifest.ManifestError):
        manifest = sessions_manifest.read_manifest(layout.session_dir)
        run_branch = manifest.run_branch or ""
        base_branch = manifest.base_branch
        if manifest.merged is not None and ref_read.merge_stamp_holds(
            repo, manifest.session_id, run_branch, manifest.merged.tip
        ):
            merged_into = manifest.merged.into or base_branch
        uncopied = fork_worktrees.uncopied_commits(repo, layout.session_dir, manifest)
    if uncopied is not None:
        reporter.out(f"\n{uncopied.text}")
    if not result.completed:
        print_resume(layout, reporter=reporter, provider_error=result.reason == "provider_error")
    elif manifest is not None and manifest.git_control == "model":
        _print_model_git_footer(manifest, layout=layout, cwd=cwd, reporter=reporter, hidden=hidden)
    elif uncopied is not None:
        pass  # the line above is where the changes are
    elif merged_into:
        # The merge stamp survives pruning of the run branch.
        reporter.out(f"\nchanges merged into {merged_into}")
        reporter.out(f"  inspect:     agent6 sessions diff {layout.session_id}")
    elif manifest is not None and (where := wire.commits_ref(manifest, repo)):
        # The run branch, or the chain ref a branchless run commits to.
        reporter.out(f"\nchanges are on {where}")
        if offer:
            reporter.out(f"  merge with:  {merge.merge_command(layout.session_id, base_branch)}")
        reporter.out(f"  inspect:     agent6 sessions diff {layout.session_id}")
        # An operator who checked the run branch out should know how to leave it.
        current = ""
        with contextlib.suppress(errors.GitError):
            current = status_read.head_commit(cwd)[1]
        if run_branch and current == run_branch and base_branch and base_branch != run_branch:
            reporter.out(f"  you are on {run_branch}; return with: git switch {base_branch}")
    elif manifest is not None and not manifest.policy.commit_per_turn:
        where = f"the worktree {manifest.worktree}" if manifest.worktree else "the working tree"
        reporter.out(
            "\nnothing was committed ([git].commit_per_turn = false): the run's edits are in"
            f" {where}"
        )
    elif manifest is None or manifest.mode not in ("plan", "ask"):
        # A plan or an ask never commits: its deliverable is printed above.
        _print_no_commit_footer(
            result,
            layout=layout,
            cwd=cwd,
            run_branch=run_branch,
            reporter=reporter,
            hidden=hidden,
        )
    ref = merged_into or (wire.commits_ref(manifest, cwd) if manifest is not None else "")
    _print_left_out(layout, cwd=cwd, ref=ref, reporter=reporter)


def print_undone(new_id: str, undone_text: str, *, reporter: app_reporter.Reporter) -> None:
    """Print the command that continues the fork `/undo` made, with the message taken back.

    Args:
        new_id: The fork's id.
        undone_text: The message taken back.
        reporter: Receives the lines.
    """
    reporter.out(f"\n[agent6] undone: continue as {new_id} with your message back to edit:")
    reporter.out(f"    agent6 resume {new_id} --steer {undone_text!r}")


def print_resume(
    layout: sessions_layout.SessionLayout,
    *,
    reporter: app_reporter.Reporter,
    provider_error: bool = False,
) -> None:
    """Print the command that resumes the session, or why none can.

    An end before the first model call comes before the first snapshot, and a snapshot that could
    not be written is missing after any turn.

    Args:
        layout: The session's layout.
        reporter: Receives the lines.
        provider_error: The provider call failed, so show how to change models too.
    """
    if blocker := listing.resume_blocker(layout.session_dir):
        reporter.out(f"\ncannot resume: {blocker}")
    else:
        command = f"agent6 resume {layout.session_id}"
        reporter.out(f"\nresume with:  {command}")
        if provider_error:
            reporter.out(f"  if the provider refused the model:  {command} --model PROVIDER/MODEL")


def _print_model_git_footer(
    manifest: sessions_manifest.SessionManifest,
    *,
    layout: sessions_layout.SessionLayout,
    cwd: pathlib.Path,
    reporter: app_reporter.Reporter,
    hidden: frozenset[str],
) -> None:
    """Say where a model-controlled run's work is: an imported child's ref, else the checkout.

    A session in a clone gets the repository's ref, the clone's path, or both.

    Args:
        manifest: The session's manifest.
        layout: The session's layout.
        cwd: The checkout.
        reporter: Receives the lines.
        hidden: The run's hidden paths inside the repository.
    """
    clone = _own_clone(manifest)
    if clone is None and _left_no_tree_of_its_own(manifest, layout, cwd, hidden):
        return
    st: status_read.GitStatus | None = None
    with contextlib.suppress(errors.GitError):
        exclude = sessions_layout.read_untracked_at_start(layout.session_dir) | hidden
        st = status_read.status(cwd, exclude=exclude)
    if clone is None:
        where = f"on {wire.commits_ref(manifest, cwd) or _checkout_name(st, manifest.worktree)}"
    elif not (where := _place_of_clone_work(manifest, st, clone, layout.session_dir)):
        return
    reporter.out(f'\ngit was model-controlled ([git].control = "model"); its work is {where}')
    if st is not None and st.modified_count:
        reporter.out(f"  tracked files with uncommitted changes: {st.modified_count}")
    if st is not None and st.untracked_count:
        reporter.out(f"  new untracked files: {st.untracked_count}")
    reporter.out("  inspect it with plain git (status/log/diff); sessions merge does not apply")


def _place_of_clone_work(
    manifest: sessions_manifest.SessionManifest,
    st: status_read.GitStatus | None,
    clone: pathlib.Path,
    session_dir: pathlib.Path,
) -> str:
    """Say where a model-controlled session in a clone left its work, checked against git.

    An execution ends by copying the clone's HEAD, and nothing else, onto the session's ref in
    the repository. The clone's own ref of that name is as old as the last resume.

    Args:
        manifest: The session's manifest.
        st: The clone's status, or None when git could not read it.
        clone: The session's own worktree.
        session_dir: The session's directory, whose dispatch records name its children's refs.

    Returns:
        The place, worded to follow "its work is": the repository's ref while it holds the
        clone's HEAD, the clone's path for what that ref does not hold, or both; "" when the
        session left nothing.
    """
    in_clone = f"in the worktree {clone}"
    ref, origin = ref_read.chain_ref_for(manifest.session_id), paths.session_clone_origin(clone)
    if st is None or origin is None:
        return in_clone
    committed = st.head_sha != manifest.base_sha
    try:
        copied = committed and ref_read.chain_tip(origin, ref) == st.head_sha
        children = {
            child.end.ref
            for record in child_dispatch.read_records(session_dir)
            for child in record.children
            if child.end is not None
        }
        more = not st.is_clean or any(
            not ref_read.commit_is_reachable(origin, held.sha)
            for held in history.list_refs(clone)
            if held.kind == "branch" or held.full in children
        )
    except (errors.GitError, child_dispatch.DispatchRecordError):
        return in_clone
    if copied:
        return f"on {ref} in {origin}" + (f", with more {in_clone}" if more else "")
    return in_clone if committed or more else ""


def _checkout_name(st: status_read.GitStatus | None, worktree: pathlib.Path | None) -> str:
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
        held = tree_read.tree_paths(cwd, ref) if ref else frozenset[str]()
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
        reporter.out(f"  not in the session's commits: {', '.join(items)}")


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
        tree_clean: bool | None = status_read.status(cwd, exclude=exclude).is_clean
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
    repo: pathlib.Path | None = None,
) -> None:
    """Print the cost so far, commits not copied, and the resume and branch-return hints.

    Args:
        layout: The session's layout.
        cwd: The checkout.
        budget: The execution's tracker.
        reporter: Receives the lines.
        repo: The repository that a run in a clone belongs to; None for a run in the repository.
    """
    reporter.out("")
    reporter.cost(budget_summary.format_summary(budget))
    print_session_usage(session_log.scan_session_log(layout.logs_path), emit=reporter.cost)
    run_branch = ""
    base_branch = ""
    with contextlib.suppress(sessions_manifest.ManifestError):
        manifest = sessions_manifest.read_manifest(layout.session_dir)
        run_branch = manifest.run_branch or ""
        base_branch = manifest.base_branch
        if lost := fork_worktrees.uncopied_commits(repo or cwd, layout.session_dir, manifest):
            reporter.out(f"\n{lost.text}")
    print_resume(layout, reporter=reporter)
    if run_branch:
        current = ""
        with contextlib.suppress(errors.GitError):
            current = status_read.head_commit(cwd)[1]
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
    run_branch = wire.commits_ref(manifest, cwd)
    if not base_branch or not run_branch:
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
            f"intact. Merge by hand:\n    {merge.by_hand_command(run_branch, outcome)}"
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
    # auto_delete_branch takes the branch alone: the chain ref stays as the run's record.
    merged = outcome.status == "merged" or outcome.recorded
    if merged and cfg.git.auto_delete_branch and run_branch == manifest.run_branch:
        if worktree_ops.delete_branch_if_merged(cwd, run_branch):
            reporter.note(f"auto_delete_branch deleted {run_branch}")
        else:
            reporter.note(
                f"auto_delete_branch kept {run_branch} (squash-merged, unreachable; "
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
        current = status_read.head_commit(cwd)[1]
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
    entry = ref_read.find_stash(cwd, worktree_ops.auto_stash_message(session_id))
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
    message = worktree_ops.auto_stash_message(session_id)
    entry = ref_read.find_stash(cwd, message)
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
        st = status_read.status(cwd, exclude=exclude)
    except errors.GitError as exc:
        reporter.note(f"could not read the worktree ({exc}); restore with: {recover}")
        return
    if not in_worktree and run_branch and st.branch == run_branch:
        if not ref_read.branch_exists(cwd, base_branch):
            reporter.note(
                f"base branch {base_branch} no longer exists; pre-run changes left "
                f"stashed (recover with: {apply})"
            )
            return
        try:
            worktree_ops.create_branch(cwd, base_branch)  # checks out the existing base branch
        except errors.GitError as exc:
            reporter.note(
                f"could not switch to {base_branch} to restore the stash ({exc}); "
                f"restore with: {recover}"
            )
            return
    where = f"in the worktree {cwd}" if in_worktree else f"onto {base_branch}"
    try:
        restored = worktree_ops.restore_stash(cwd, entry)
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

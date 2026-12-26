# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""Merge imported children and project their dispatch outcomes into the task graph."""

from __future__ import annotations

import pathlib
import time
from collections.abc import Callable, Sequence

import pydantic

from agent6 import budget_usage, child_records, errors, grammar, task_text, terminal
from agent6.graph import curator as graph_curator
from agent6.graph import models as graph_models
from agent6.harness.tasks import focus as dag_focus
from agent6.prompts import notices
from agent6.sessions import child_dispatch
from agent6.vcs.git import merge_ops, ref_read
from agent6.vcs.git import read as git_read
from agent6.viewmodel import format
from agent6.viewmodel.session import records as state_types

# Whether the commands of the run whose model reads a text can read a folder.
type Reads = Callable[[pathlib.Path], bool]


def merge_ref(
    root: pathlib.Path,
    work: str,
    *,
    ref: str,
    fallback_parent: str | None,
    identity: git_read.CommitIdentity | None,
    also_branch: str | None,
) -> child_records.ChildMerge:
    """Merge the ref that holds one child's work onto the parent's chain.

    `chain_merge` leaves HEAD and the operator's checkout alone; the worktree gains the child's
    files.

    Args:
        root: The repository root.
        work: The ref that holds the child's commits.
        ref: The chain ref that receives the merge.
        fallback_parent: The parent an unborn ref merges onto, or None.
        identity: The merge commit's identity, or None for the repo's.
        also_branch: A checked-out branch to move with the ref, or None.

    Returns:
        `merged` with the sha, `conflict` naming the files, or `failed` with git's error.
    """
    try:
        sha = merge_ops.chain_merge(
            root,
            work,
            f"merge {work}",
            ref=ref,
            fallback_parent=fallback_parent,
            identity=identity,
            also_branch=also_branch,
        )
    except (errors.GitError, OSError) as exc:
        return child_records.ChildMerge("failed", error=str(exc))
    if sha is None:
        try:
            tip = ref_read.chain_tip(root, ref) or fallback_parent
            paths = merge_ops.merge_conflicts(root, tip, work) if tip else ()
        except (errors.GitError, OSError):
            paths = ()  # the conflict stands, its files unnamed
        names = tuple(terminal.printable_name(path) for path in paths)
        return child_records.ChildMerge("conflict", conflicts=names)
    return child_records.ChildMerge("merged", sha=sha)


def _commits(count: int) -> str:
    return grammar.plural(count, "commit")


def _uncommitted(end: child_records.ChildEnd | None, steer: str, form: str = "; {}") -> str:
    """Return the clause for the files of a child that no commit holds, or "" for none.

    Args:
        end: The child's end; None when the parent holds none.
        steer: The child's id in a text for the parent's model, which can continue it; "" in one
            for the operator, which names no tool.
        form: The clause's punctuation in its text.

    Returns:
        How many files, and what keeps them.
    """
    words = child_records.uncommitted_words(end.uncommitted_files) if end is not None else ""
    if words and steer:
        words += f" for a continuation (steer_child {steer})"
    return form.format(words) if words else ""


def _held(end: child_records.ChildEnd) -> str:
    """Return what holds a child's work, with its commit count when it is known."""
    if end.commits is None:
        return f"{end.ref} holds its work"
    return f"{end.ref} holds {_commits(end.commits)}"


def _named_clone(end: child_records.ChildEnd, reads: Reads | None) -> str:
    """Return the child's kept clone as a text names it: "" where its reader cannot read it.

    Args:
        end: The child's end.
        reads: What the commands of the parent's model can read; None in a text for the
            operator.

    Returns:
        The clone, or "" when none was kept or the parent's commands cannot read the folder.
    """
    if end.kept_clone and reads is not None and not reads(pathlib.Path(end.kept_clone)):
        return ""
    return end.kept_clone


def _import_error(error: str, end: child_records.ChildEnd, reads: Reads | None) -> str:
    """Return a failed import's error inside a sentence: no final period, then a readable clone."""
    return child_records.error_with_clone(error, _named_clone(end, reads)).removesuffix(".")


def _stop_work(end: child_records.ChildEnd, reads: Reads | None = None) -> str:
    """Return what holds a stopped child's work, as its notice and its note say it."""
    held = f"imported ref: {end.ref}" if end.commits is None else _held(end)
    return child_records.stopped_work(held if end.ref else "", _named_clone(end, reads))


def stopped_words(end: child_records.ChildEnd, steer: str = "", reads: Reads | None = None) -> str:
    """Return how a stopped child stands: what stopped it, and what holds its work.

    Args:
        end: The child's end.
        steer: The child's id for the parent's model, "" for the operator.
        reads: Tells the parent's model whether its commands can read the kept clone; None in
            a text for the operator.

    Returns:
        The words every surface of the parent uses for a stopped child.
    """
    context = end.context
    size = f"{context.tokens} tokens" if context.tokens is not None else "unknown"
    age = (
        f"last ran {format.format_age(time.time() - context.last_run_at, minute_unit='m')} ago"
        if context.last_run_at is not None
        else "last ran: unknown"
    )
    stop = child_records.STOP_WORDS[end.stopped_by]
    work = _stop_work(end, reads) + _uncommitted(end, steer)
    return f"{stop}, {work}; input of its last request: {size}; {age}"


def _failed_held(end: child_records.ChildEnd) -> str:
    """Return what holds a failed child's commits."""
    return _held(end) if end.ref else "no branch (the run made no commit)"


def _unfinished(end: child_records.ChildEnd, steer: str, reads: Reads | None) -> str:
    """Return how a child that did not finish ended, and what holds the work of one that ran."""
    if end.status == "stopped":
        return stopped_words(end, steer, reads)
    if end.status == "never_started":
        return end.words
    return f"{end.words}; {_failed_held(end)}{_uncommitted(end, steer)}"


def merge_words(
    child: child_records.ReturnedChild,
    rank: str = "",
    reads: Reads | None = None,
    *,
    operator: bool = False,
    steers: bool = True,
) -> str:
    """Return where a returned child's work stands, as the background roster states it.

    Args:
        child: The child's end and merge.
        rank: Its place in its task's ranking; "" when it was not ranked.
        reads: What the parent's commands can read; see `stopped_words`.
        operator: The operator reads the words, not the parent's model: they name no tool.
        steers: Whether the parent's model is offered `steer_child`; a text for a model
            without it names no tool either.

    Returns:
        Its merge, or for a child that did not finish, how it ended.
    """
    end, merge = child.end, child.merge
    steer = child.session_id if steers and not operator else ""
    status = merge.status if merge is not None else ""
    if merge is not None and status == "merged":
        return f"merged into parent chain at {merge.sha[:12]}"
    if end is None:
        return "ended, task pending"
    prefix = f"{rank}; " if rank else ""
    if merge is not None and status in ("conflict", "failed"):
        why = f"{merge.conflict_words}; {end.ref} holds its work" if status == "conflict" else ""
        return prefix + (why or f"not merged: {_import_error(merge.error, end, reads)}")
    if end.status != "finished":
        return _unfinished(end, steer, reads)
    loose = _uncommitted(end, steer)
    if status == "retained":
        # Under model-owned git the model may have merged its chain ref itself.
        models_git = end.ref == ref_read.chain_ref_for(child.session_id)
        unknown = "; merge unknown" if models_git and end.commits != 0 else ""
        count = f" ({_commits(end.commits)})" if end.commits is not None else ""
        return f"{prefix}retained on {end.ref}{count}{loose}{unknown}"
    kept = f"{prefix}no changes to merge{loose}"
    return kept if status == "no_changes" else "ended, task pending"


def child_note(
    child: child_records.ReturnedChild,
    rank: str = "",
    reads: Reads | None = None,
    steers: bool = True,
) -> str:
    """Return one child's outcome as a DAG note line.

    Args:
        child: The child's end and merge.
        rank: Its place in its task's ranking; "" when it was not ranked.
        reads: What the parent's commands can read; see `stopped_words`.
        steers: Whether the parent's model is offered `steer_child`; see `merge_words`.

    Returns:
        The line.
    """
    sid, end, merge = child.session_id, child.end, child.merge
    loose = _uncommitted(end, sid if steers else "")
    if end is None or not end.has_result:
        work = f"{end.ref} not merged" if end is not None and end.ref else "no work imported"
        words = end.words if end is not None else "no end recorded"
        return f"{sid} ended; {work}: {words}{loose}"
    if end.status == "stopped" and (merge is None or merge.status != "merged"):
        stop = child_records.STOP_WORDS[end.stopped_by]
        return f"{sid} {stop}; {_stop_work(end, reads)}{loose}"
    if merge is not None and merge.status == "no_changes":
        ranked = f" ({rank})" if rank else ""
        return f"{sid} finished with no changes to merge{ranked}{loose}"
    return f"{sid} finished; {merge_words(child, rank, reads, steers=steers)}"


def delivery(message: str) -> str:
    """Return a dispatch report for the model, leaving the shared record alone."""
    return notices.render(notices.Topic.PARALLEL, message.removeprefix("[parallel] "))


def budget_text(whose: str, allowance: budget_usage.BudgetAllowance | None) -> str:
    """Return the sentence that states the caps a started child took from its parent's budget.

    Args:
        whose: The sentence's subject.
        allowance: What the parent had left at the launch; None for a call that launched none.

    Returns:
        The sentence after a space, or "" when no cap above 0 is left: -1 and 0 are the
        configuration's own, not a remainder.
    """
    if allowance is None:
        return ""
    usd = budget_usage.format_usd(allowance.usd)
    caps = (
        f"max_plan_points {allowance.plan_points:g}" if allowance.plan_points > 0 else "",
        f"max_usd {usd}" if allowance.usd > 0 else "",
        f"max_tokens_fallback {allowance.tokens}" if allowance.tokens > 0 else "",
    )
    left = ", ".join(cap for cap in caps if cap)
    return f" {whose} is what this session had left: {left}." if left else ""


def started_text(
    children: Sequence[str],
    *,
    states: Sequence[str],
    task: str = "",
    allowance: budget_usage.BudgetAllowance | None = None,
) -> str:
    """Return the dispatch notice with each child's session id.

    Args:
        children: The dispatched children's session ids, in child order.
        states: Each child's state at admission.
        task: The task of an operator's dispatch; "" for the model's own, which wrote it.
        allowance: The caps of the children this call launched; None when it launched none.

    Returns:
        The tool's answer, or a steer's notice: who asked, and the whole task under it.
    """
    rows = ", ".join(f"{sid} ({state})" for sid, state in zip(children, states, strict=True))
    what = "child" if len(children) == 1 else f"{len(children)} attempts at one task:"
    who = "the operator " if task else ""
    started = any(state not in ("queued", "never_started") for state in states)
    caps = budget_text("The budget of a started child", allowance) if started else ""
    line = (
        f"[parallel] {who}dispatched {what} {rows}.{caps}"
        " A notice arrives when the dispatch completes."
    )
    return f"{line}\ntask: " + task.replace("\n", "\n  ") if task else line


def end_notice(
    res: child_records.ChildResult, reads: Reads | None = None, steers: bool = True
) -> str:
    """Return the notice that tells a parent's model one child has ended.

    Args:
        res: The child's result.
        reads: What the parent's commands can read; see `stopped_words`.
        steers: Whether the parent's model is offered `steer_child`; see `merge_words`.

    Returns:
        How it ended, with its finish summary under it as its journal holds it (2,000
        characters at most). A stopped child's line says it did not merge and what holds
        its work.
    """
    sid, end = res.spec.session_id, res.end
    steer = sid if steers else ""
    if res.import_error:
        failed = child_records.error_with_clone(res.import_error, _named_clone(end, reads))
        return f"[parallel] child {sid} {end.words}; {failed}"
    if end.status == "never_started":
        return f"[parallel] child {sid} ended without a result: {end.words}"
    if end.status == "failed":
        stop = f", {child_records.STOP_WORDS[end.stopped_by]}" if end.stopped_by else ""
        why = f" ({end.error})" if end.error else ""
        held = _failed_held(end) + _uncommitted(end, steer, ". {}.")
        return f"[parallel] child {sid} ended without a result{stop}{why}; {held}"
    how = "finished" if end.status == "finished" else stopped_words(end, steer, reads)
    head = f"[parallel] child {sid} {how}."
    if end.status == "finished":
        head += f" {_held(end)}." if end.ref and end.commits != 0 else ""
        head += _uncommitted(end, steer, " {}.")
    report = res.report.strip()
    return f"{head}\nsummary: " + report.replace("\n", "\n  ") if report else head


def question_opening(child: str, question_id: str) -> str:
    """Return how the question notice opens in both its forms: the child and the question's id."""
    return f"child {child} asked {question_id} and "


def question_notice(child: str, question: state_types.QuestionPrompt) -> str:
    """Return the notice that tells a parent's model its child asked a question.

    Args:
        child: The child's session id.
        question: The prompt, as the child's journal holds it.

    Returns:
        Whether the child waits for the answer or keeps working, then each question under
        its number with the options it offers. A later line of a question's own text is
        indented, so only a question starts a line with its number.
    """
    how = "waits for the answer" if question.blocking else "keeps working"
    lines = [f"[parallel] {question_opening(child, question.id)}{how}."]
    for number, asked in enumerate(question.questions, start=1):
        options = f" (options: {' | '.join(asked.options)})" if asked.options else ""
        lines.append(f"{number}. {asked.question}{options}".replace("\n", "\n  "))
    return "\n".join(lines)


def ranked_by(ranking: child_dispatch.RankRecord) -> str:
    """Return the line that says how a task's attempts were ranked.

    Args:
        ranking: The task's ranking.

    Returns:
        The judges' reason, or that the mechanical order ranked and why.
    """
    if ranking.ranked_by == "judge":
        return "Ranked by the judges: " + ranking.rationale.replace("\n", "\n  ")
    return f"Ranked by verify result, then cost: {ranking.fallback or 'no judge ranked'}."


def summary_text(
    record: child_dispatch.DispatchRecord,
    children: Sequence[child_records.ReturnedChild],
    *,
    task_id: str | None = None,
    reads: Reads | None = None,
    steers: bool = True,
) -> str:
    """Return the one notice that says how each child of a completed dispatch ended and merged.

    Args:
        record: The dispatch, whose ranking places its attempts.
        children: Each child's end and merge, in dispatch order.
        task_id: The attached task awaiting the parent's mark, if any.
        reads: What the parent's commands can read; see `stopped_words`.
        steers: Whether the parent's model is offered `steer_child`; see `merge_words`.

    Returns:
        One line per child, any ranking, a note if agent6 made no merge and any task
        awaiting a mark.
    """
    ranking = record.ranking
    lines = [f"[parallel] group {record.identity} complete ({format.child_count(len(children))}):"]
    lines.extend(
        f"  - {_summary_line(c, record.place(c.session_id), reads, steers)}" for c in children
    )
    if ranking is not None and ranking.order:
        lines.append(ranked_by(ranking))
    statuses = {child.merge.status for child in children if child.merge is not None}
    if "merged" not in statuses:
        if children and all(c.end is not None and c.end.status == "stopped" for c in children):
            lines.append("Every child stopped: nothing merged.")
        else:
            lines.append("Agent6 made no merge." if "retained" in statuses else "Nothing merged.")
    if task_id and any(c.end is not None and c.end.status != "never_started" for c in children):
        lines.append(f"Task {task_id} awaits your mark.")
    return "\n".join(lines)


def _summary_line(
    child: child_records.ReturnedChild, rank: str, reads: Reads | None, steers: bool
) -> str:
    """Return one child's line of a dispatch's notice, without its leading dash."""
    sid, end, merge = child.session_id, child.end, child.merge
    steer = sid if steers else ""
    status = merge.status if merge is not None else ""
    named = f"{sid} ({end.ref})" if end is not None and end.ref else sid
    if merge is not None and status == "merged":
        return f"{named}: merged into parent chain at {merge.sha[:12]}"
    if end is None or not end.has_result:
        words = end.words if end is not None else "no end recorded"
        loose = _uncommitted(end, steer, " {}.")
        return f"{named}: FAILED -- {words}; nothing merged.{loose}"
    if merge is not None and status in ("conflict", "failed"):
        # Git is agent6's in this run and `.git` is read-only in the jail: the operator merges.
        conflict = (
            f"CONFLICT -- {merge.conflict_words}; nothing merged. The branch holds its"
            f" work (`git merge {end.ref}` for the operator); continue without it."
        )
        failed = f"FAILED -- {_import_error(merge.error, end, reads)}; nothing merged."
        return f"{named}: " + (conflict if status == "conflict" else failed)
    if end.status == "stopped":
        return f"{sid}: {stopped_words(end, steer, reads)}."
    if status == "no_changes":
        ranked = f" ({rank})" if rank else ""
        loose = _uncommitted(end, steer)
        return f"{sid}: {end.words} with no changes to merge{ranked}{loose}."
    return f"{sid}: {merge_words(child, rank, steers=steers)}."


def rank_summary(record: child_dispatch.DispatchRecord) -> str:
    """Return what a rank merge did, for the operator: one line per child, by rank.

    A child without a rank follows the ranked ones, in child order.

    Args:
        record: The completed dispatch.

    Returns:
        The count line and each child's outcome: merged, changed nothing, its place with the
        ref that holds its work, stopped, or how it ended without a result.
    """
    children = record.children
    ranked = sum(1 for c in children if c.end is not None and c.end.status == "finished")
    lines = [f"{ranked} of {format.child_count(len(children))} ranked:"]
    order = record.ranking.order if record.ranking is not None else ()
    places = {sid: place for place, sid in enumerate(order)}
    for child in sorted(children, key=lambda c: places.get(c.session_id, len(places))):
        end, merge = child.end, child.merge
        status = merge.status if merge is not None else ""
        rank = record.place(child.session_id)
        if merge is not None and status == "merged":
            what = f"first; merged into parent chain at {merge.sha[:12]}"
        elif end is None or end.status != "finished":
            what = merge_words(child.returned, operator=True)
        elif status == "no_changes":
            left = child_records.uncommitted_words(end.uncommitted_files)
            what = f"{rank or 'first'}; {left or 'it changed nothing'}"
        elif status == "conflict":
            what = f"first; its merge conflicted, {end.ref} holds its work"
        else:
            what = merge_words(child.returned, rank, operator=True)
        lines.append(f"  {child.session_id}: {what}")
    return "\n".join(lines)


def parallel_parent_id(
    curator: graph_curator.GraphCurator | None, root_task_id: str | None
) -> str | None:
    """Return the parent for a dispatched subtask: the cursor's open node, else the run root."""
    if curator is None:
        return root_task_id
    return dag_focus.current_task_id(curator.nodes(), curator.cursor()) or root_task_id


def add_parallel_node(
    curator: graph_curator.GraphCurator | None,
    task: str,
    parent_id: str | None,
    *,
    source: child_records.DispatchSource = "operator",
    log: Callable[[str], None],
) -> str | None:
    """Add a DAG node for one dispatched task.

    Args:
        curator: The graph, or None.
        task: The task text; its first line is the title.
        parent_id: The parent node, or None.
        source: Who dispatched it: an operator's task is one the operator queued, which the
            model cannot retire.
        log: The run's text logger.

    Returns:
        The node's id, or None when no curator is wired or the add failed; the dispatch
        proceeds either way.
    """
    if curator is None:
        return None
    title = task_text.clip_title(next((ln.strip() for ln in task.splitlines() if ln.strip()), ""))
    if source == "operator":
        # The focus banner quotes an operator task's rationale as the operator's words.
        rationale = task if task.strip() != title else ""
    else:
        rationale = f"dispatched through /parallel by the {source}"
    try:
        node = curator.add_subtask(
            graph_models.AddSubtaskIntent(
                parent_id=parent_id,
                draft=graph_models.TaskNodeDraft(
                    title=title or "(parallel task)",
                    rationale=rationale,
                    created_by="user" if source == "operator" else "steering",
                ),
            )
        )
        return node.id
    except (graph_curator.CuratorError, OSError, pydantic.ValidationError) as exc:
        log(f"PARALLEL: DAG node add failed: {exc}")
        return None


def record_work(
    curator: graph_curator.GraphCurator | None,
    node_id: str | None,
    note: str,
    *,
    sha: str,
    log: Callable[[str], None],
) -> None:
    """Record what happened to the attached work without marking the task.

    Args:
        curator: The graph, or None.
        node_id: The attached task, or None.
        note: The returned attempts or the result of a requested merge.
        sha: The commit on the parent chain, empty if nothing merged.
        log: The run's text logger.
    """
    if curator is None or node_id is None or not note:
        return
    try:
        if sha and sha != curator.get(node_id).commit_sha:
            curator.record_commit(graph_models.RecordCommitIntent(id=node_id, sha=sha))
        curator.append_note(node_id, note)
    except (graph_curator.CuratorError, OSError, pydantic.ValidationError) as exc:
        log(f"PARALLEL: could not record child work on task {node_id}: {exc}")

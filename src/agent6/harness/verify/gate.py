# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""Run the verify gate the harness owes a turn, per the driving role's `verify`.

`finish` certifies the tree a run ends on; `turn` also judges every editing turn; `never`
leaves every gate run to the model. With `harness.verify.at_start`, a fresh run under `finish` or
`turn` also runs the gate once before its first turn, which records the baseline. A tree the run
already holds a verdict for is never judged twice. `VerifyGate` runs the gate and its scoped
follow-up and keeps the verdict bookkeeping.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Callable
from typing import TYPE_CHECKING, Literal

from agent6 import errors, kinds, terminal
from agent6.harness import loop_conversation, nudges, result_fit, run_chain
from agent6.harness.prompt import repo_context
from agent6.harness.verify import scope as verify_scope
from agent6.harness.verify import verdict as verify_verdict
from agent6.prompts import notices
from agent6.sessions import journal_context, journal_gates
from agent6.tools import dispatch, results, tool_errors, verify_infer
from agent6.vcs.git import status_read, tree_read

if TYPE_CHECKING:
    from agent6.harness import loop_state

HarnessVerifyWhy = Literal["finish", "turn", "start"]


def harness_verify_due(
    *,
    when: kinds.VerifyWhen,
    gate_present: bool,
    tree_judged: bool,
    changed_this_turn: bool,
    finishing: bool,
) -> HarnessVerifyWhy | None:
    """Return why the harness runs the gate after this turn, or None.

    Args:
        when: The driving role's `verify`.
        gate_present: Whether a gate can judge the run.
        tree_judged: Whether the run holds a verdict, green or red, for the tree as it stands.
        changed_this_turn: Whether the turn edited the tree.
        finishing: Whether the run is ending.

    Returns:
        `turn` after an editing turn, `finish` when the run ends over an unjudged tree, else None.
    """
    if when == "never" or not gate_present or tree_judged:
        return None
    if finishing:
        return "finish"
    if when == "turn" and changed_this_turn:
        return "turn"
    return None


def harness_verify_notice(
    result: results.ExecResult,
    why: HarnessVerifyWhy,
    store: result_fit.OutputStore = result_fit.NO_SESSION,
) -> loop_conversation.Notice:
    """Return the notice for a gate run the harness started: the verdict and output.

    Args:
        result: The gate's result.
        why: What triggered the run.
        store: Where a cut saves the joined output.

    Returns:
        The notice and any saved output it names.
    """
    verdict = "passed" if result.returncode == 0 else f"exit {result.returncode}"
    head = f"{why}: verify_command {verdict} ({result.duration_s:.0f}s)."
    return _notice(head, result, store)


def scoped_verify_notice(
    result: results.ExecResult,
    *,
    timeout_s: float,
    paths: tuple[str, ...],
    store: result_fit.OutputStore = result_fit.NO_SESSION,
) -> loop_conversation.Notice:
    """Return the notice for a scoped gate run, which names its paths and what a scoped green means.

    Args:
        result: The gate's result.
        timeout_s: The budget the full command overran.
        paths: The test paths the gate ran.
        store: Where a cut saves the joined output.

    Returns:
        The notice and any saved output it names.
    """
    verdict = "passed" if result.returncode == 0 else f"exit {result.returncode}"
    head = (
        f"verify_command overran its {timeout_s:.0f}s budget;"
        f" the gate ran scoped to the tests nearest the run's change ({', '.join(paths)}):"
        f" {verdict} ({result.duration_s:.0f}s). A scoped green is not a full-suite pass."
    )
    return _notice(head, result, store)


def _notice(
    head: str, result: results.ExecResult, store: result_fit.OutputStore
) -> loop_conversation.Notice:
    output, refs = result_fit.verify_output(result, store)
    text = notices.render(notices.Topic.VERIFY, f"{head}\n{output}" if output else head)
    return loop_conversation.Notice(text, outputs=refs)


def gate_withheld_notice(head: str, exc: Exception) -> str:
    """Return the notice for a gate run an approval denied: withheld for the rest of the run.

    Args:
        head: The notice's label.
        exc: The denial.

    Returns:
        The notice text.
    """
    return notices.render(
        notices.Topic.VERIFY,
        f"{head}: not run: {exc}."
        " The gate is withheld for the rest of the run; the run ends unverified.",
    )


def finish_red_notice(*, used: int, retries: int) -> str:
    """Return the notice for a finish the gate did not certify, with the returns left.

    Args:
        used: The red finishes so far.
        retries: The red finishes allowed.

    Returns:
        The notice text.
    """
    left = retries - used
    ending = (
        "the next red finish ends the run, reported as finished, not passed"
        if left == 0
        else (
            f"{left} more red finish{'es return' if left != 1 else ' returns'}"
            " before the run ends red"
        )
    )
    return notices.render(
        notices.Topic.FINISH,
        f"finish_session not honoured: the verify gate did not certify the tree"
        f" (return {used} of {retries}); {ending}.",
    )


@dataclasses.dataclass(slots=True)
class VerifyGate:
    """Own the run's verify gate: whether one is present, what a result means, and the harness runs.

    Attributes:
        configured: The configured command, () when none.
        when: The driving role's `verify`.
        role: The role the session runs as, which holds that key.
        at_start: `[harness.verify].at_start`: a fresh run's gate runs once before its first turn.
        retries: The red finishes allowed.
        timeout_s: The gate's budget.
        infer: Whether a gateless run adopts an inferred command at a commit.
        hide: `[sandbox].hide_paths`, which the inference reads nothing from.
        mode: The loop mode; only a run is gated.
        chain: The run's chain.
        dispatcher: The run's dispatcher, which runs the gate.
        log: The run's text logger.
        emit: The run's event emitter.
        store: Where a cut saves the joined output.
    """

    configured: tuple[str, ...]
    when: kinds.VerifyWhen
    role: str
    at_start: bool
    retries: int
    timeout_s: float
    infer: bool
    hide: tuple[str, ...]
    mode: kinds.LoopMode
    chain: run_chain.RunChain
    dispatcher: dispatch.ToolDispatcher
    log: Callable[[str], None]
    emit: Callable[..., None]
    store: result_fit.OutputStore = result_fit.NO_SESSION

    def judged_the_base_commit(
        self, verdict: verify_verdict.VerifyVerdict, result: results.ExecResult
    ) -> bool:
        """Return whether this verify judged the commit the run started from.

        HEAD must be the base commit on a clean tree (a resumed execution opens on its
        predecessor's commits), the gate must have produced a verdict (an absent or timed-out
        runner judged nothing), and a run that ever went green answers for a later red.
        Fails closed: an unreadable git records nothing.

        Args:
            verdict: The run's verify bookkeeping.
            result: The verify's result.

        Returns:
            True when the result is the base commit's own.
        """
        if (
            verdict.ever_passed
            or result.exec_failed
            or result.timed_out
            or nudges.verify_did_not_run(result.stdout, result.stderr, result.duration_s)
            or not self.chain.base_sha
        ):
            return False
        try:
            status = status_read.status(self.chain.root, exclude=self.chain.excluded)
        except (errors.GitError, OSError):
            return False
        return status.is_clean and status.head_sha == self.chain.base_sha

    def note_result(
        self, state: loop_state.LoopState, turn: loop_state.TurnState, result: results.ExecResult
    ) -> None:
        """Record a verify result: the flags, the grounding tail, the no-progress streak.

        Args:
            state: The execution's state.
            turn: The turn the verify ran in.
            result: The verify's result.
        """
        rc = result.returncode
        verdict = state.verify
        if not verdict.observe(result.verification):
            record = result.verification
            if record and record.tree_before and record.tree_after and not record.stable_tree:
                turn.tool_results.append(
                    loop_conversation.Notice(
                        notices.render(
                            notices.Topic.VERIFY,
                            "The verification command changed the tree. "
                            "Its result does not certify the resulting tree.",
                        )
                    )
                )
            return
        if rc == 0:
            turn.verify_just_passed = True
            if verdict.last_ok is False and (
                paths := self.test_only_paths_since_red(verdict.red_tree)
            ):
                turn.tool_results.append(
                    loop_conversation.Notice(nudges.test_only_green_notice(paths))
                )
                shown = " ".join(map(terminal.printable_name, paths))
                self.log(f"  verify flipped green over test-only edits: {shown}")
                self.emit(journal_gates.VerifyTestOnlyGreen(turn=turn.number, paths=list(paths)))
            turn.edit_since_verify_pass = False
        else:
            turn.verify_just_failed = True
            if verdict.adopted and (
                why := nudges.unrunnable_signature(
                    verdict.adopted, rc, result.stdout, result.stderr
                )
            ):
                # An adopted gate that cannot run here is un-adopted; a configured one stays red.
                cmd, dropped = " ".join(verdict.adopted), verdict.adopted
                verdict.unadoptable.add(verdict.adopted)
                verdict.adopted = ()
                turn.verify_just_failed = False  # no verdict was produced

                self.dispatcher.drop_verify_command()
                self.log(f"LOOP: verify un-adopted ({why}): {cmd}")
                self.emit(
                    # `command` stays empty: the manifest's pin of the gate is read from it.
                    journal_gates.VerifyInferred(
                        command=[],
                        source="unadopted",
                        adopted_at=turn.number,
                        dropped=list(dropped),
                        why=why,
                    )
                )
                turn.tool_results.append(
                    loop_conversation.Notice(
                        notices.render(
                            notices.Topic.VERIFY,
                            nudges.VERIFY_UNADOPTED_NOTICE.format(cmd=cmd, why=why),
                        )
                    )
                )
                return
            if not verdict.broken_warned and nudges.verify_did_not_run(
                result.stdout, result.stderr, result.duration_s
            ):
                verdict.broken_warned = True
                turn.tool_results.append(loop_conversation.Notice(nudges.VERIFY_BROKEN_NUDGE))
                self.emit(journal_context.NudgeVerifyBroken(turn=turn.number))
        judged_base = self.judged_the_base_commit(verdict, result)
        if judged_base and verdict.baseline_ok is None:
            verdict.baseline_ok = rc == 0
            self.emit(
                journal_gates.VerifyBaseline(
                    ok=rc == 0, turn=turn.number, verify_id=verdict.final_verify_id
                )
            )
            if rc != 0:
                turn.tool_results.append(loop_conversation.Notice(nudges.BASELINE_RED_NOTICE))
        tail = f"{result.stdout}\n{result.stderr}"
        verdict.last_tail = tail.strip()[-2000:]
        self._record_verdict(state, result, judged_base=judged_base)

    def _record_verdict(
        self, state: loop_state.LoopState, result: results.ExecResult, *, judged_base: bool
    ) -> None:
        """Record the verdict's flags and streak.

        Args:
            state: The execution's state.
            result: The verify's result.
            judged_base: Whether the verdict is on the untouched base. Such a verdict is the
                baseline's, whoever ran it. The settled guard waits for a pass of the run's
                own, and a red base verdict starts no streak.
        """
        verdict = state.verify
        ok = result.returncode == 0
        if judged_base:
            verdict.note_baseline(ok=ok)
        elif ok:
            verdict.note_pass()
        else:
            verdict.note_fail(nudges.verify_failure_signature(result.stdout, result.stderr))
        if not ok:
            verdict.red_tree = self.chain.tree_sha()
        # A green, or a new stuck point, re-arms the nudges.
        if ok or verdict.fail_streak == 1:
            state.no_progress.rearm()

    def maybe_adopt(self, state: loop_state.LoopState, turn: loop_state.TurnState) -> None:
        """Adopt a verify command a gateless run's commit makes inferable.

        The deterministic inference tiers (an AGENTS.md fence, repo signals; never the model
        tier) run at each gateless commit until a command is found. Its adoption is reported.
        `harness.verify.command = []` pins gatelessness.

        Args:
            state: The execution's state.
            turn: The turn that committed.
        """
        if not self.infer:
            return
        inferred = verify_infer.infer_verify_command(
            self.chain.root,
            repo_context.agents_md_chain(self.chain.root, self.hide),
            available=self.dispatcher.executable_available,
            llm_call=None,
            hide=self.hide,
        )
        if not inferred.argv:
            # A runner the jail cannot execute stays unadopted: the run settles, no abort.
            passed = verify_infer.passed_over_text(inferred)
            if passed and passed != state.verify.declined:
                state.verify.declined = passed
                self.log(f"LOOP: verify inference declined; {passed}")
            return
        if inferred.argv in state.verify.unadoptable:
            return
        if not self.dispatcher.adopt_verify_command(inferred.argv):
            return
        state.verify.adopted = inferred.argv
        cmd = " ".join(inferred.argv)
        self.log(f"LOOP: verify adopted from {inferred.source}: {cmd}")
        self.emit(
            journal_gates.VerifyInferred(
                command=list(inferred.argv),
                source=inferred.source,
                adopted_at=turn.number,
            )
        )
        turn.tool_results.append(
            loop_conversation.Notice(
                notices.render(
                    notices.Topic.VERIFY,
                    f"A verify command was adopted: `{cmd}`. "
                    f'`models.{self.role}.verify` is `"{self.when}"`.',
                )
            )
        )

    def may_run(self) -> bool:
        """Return whether anyone may run a verify command in this run.

        `run_commands = "deny"` and a denied gate withhold it from the harness as from the model.

        Returns:
            True when the gate may run.
        """
        return self.dispatcher.command_policy() != "deny" and not self.dispatcher.verify_withheld

    def command(self, verdict: verify_verdict.VerifyVerdict) -> tuple[str, ...]:
        """Return the command in force: the configured one, else the adopted one, else ()."""
        return self.configured or verdict.adopted

    def present(self, verdict: verify_verdict.VerifyVerdict) -> bool:
        """Return whether a gate can judge this run: a command is in force and someone may run it.

        Args:
            verdict: The run's verify bookkeeping.

        Returns:
            The one answer the harness gate, the per-turn commit, the nudges and the prompt read.
        """
        return bool(self.command(verdict)) and self.may_run()

    def start_baseline(self, state: loop_state.LoopState) -> list[loop_conversation.Notice]:
        """Run the gate on the unedited tree before a fresh run's first turn; record the baseline.

        The settled guard waits for a pass of the run's own. A gate that produced no verdict
        records nothing. An unexecutable operator command raises
        `OperatorCommandUnexecutableError` for the loop to end on.

        Args:
            state: The execution's state.

        Returns:
            The first turn's notices: a red gate's verdict and the base-red notice, or the
            withheld notice after a denial; none after a green.
        """
        verdict = state.verify
        runs = self.at_start and self.mode == "run" and self.when != "never"
        if not (runs and self.present(verdict)):
            return []
        self.log("LOOP: harness verify (start)")
        self.emit(journal_gates.VerifyRequested(reason="start", turn=0))
        try:
            result = self.dispatcher.run_verify()
        except tool_errors.ToolDeniedError as exc:
            self.dispatcher.verify_withheld = True
            return [loop_conversation.Notice(gate_withheld_notice("start", exc))]
        except tool_errors.ToolError:
            return []
        observed = verdict.observe(result.verification)
        ok = result.returncode == 0
        no_verdict = (
            not observed
            or result.exec_failed
            or result.timed_out
            or nudges.verify_did_not_run(result.stdout, result.stderr, result.duration_s)
        )
        if no_verdict:
            return []  # nothing to record or tell
        word = "green" if ok else f"red (exit {result.returncode})"
        judged = self.judged_the_base_commit(verdict, result)
        if judged:
            verdict.note_baseline(ok=ok)
            self.emit(
                journal_gates.VerifyBaseline(ok=ok, turn=0, verify_id=verdict.final_verify_id)
            )
            self.log(f"LOOP: gate {word} before the run")
            verdict.last_tail = f"{result.stdout}\n{result.stderr}".strip()[-2000:]
            if not ok:
                verdict.red_tree = self.chain.tree_sha()
        else:
            # The tree is past the base commit (an included dirty tree, a setup command that
            # rewrote a tracked file): the verdict is no baseline, and the model still reads it.
            self.log(f"LOOP: gate {word} before the run, on a tree past the base: no baseline")
        if ok:
            return []
        baseline = [harness_verify_notice(result, "start", self.store)]
        if judged:
            baseline.append(loop_conversation.Notice(nudges.BASELINE_RED_NOTICE))
        return baseline

    def after_rank_merge(self, state: loop_state.LoopState) -> None:
        """Run the gate on the tree a rank merge left, as the run's own verdict.

        A run that ends on its opening dispatch has no turn to verify in. A denied gate is
        withheld and one that cannot run records nothing, so the run ends unverified. An
        unexecutable operator command raises `OperatorCommandUnexecutableError`.

        Args:
            state: The execution's state.
        """
        verdict = state.verify
        if not (self.mode == "run" and self.when != "never" and self.present(verdict)):
            return
        self.log("LOOP: harness verify (finish) on the merged tree")
        self.emit(journal_gates.VerifyRequested(reason="finish", turn=0))
        try:
            result = self.dispatcher.run_verify()
        except tool_errors.ToolDeniedError:
            self.dispatcher.verify_withheld = True
            return
        except tool_errors.ToolError:
            return
        if verdict.observe(result.verification):
            verdict.last_tail = f"{result.stdout}\n{result.stderr}".strip()[-2000:]
            self._record_verdict(state, result, judged_base=False)

    def harness_verify(
        self, state: loop_state.LoopState, turn: loop_state.TurnState, *, ending: bool = False
    ) -> None:
        """Run the gate the harness owes this turn, per `harness_verify_due`.

        A denied gate is withheld for the rest of the run. An unexecutable operator command
        raises `OperatorCommandUnexecutableError` out of the dispatcher for the loop to end on.

        Args:
            state: The execution's state.
            turn: The turn that ended.
            ending: Whether the harness declares an end this turn.
        """
        why = harness_verify_due(
            when=self.when,
            gate_present=self.mode == "run" and self.present(state.verify),
            tree_judged=state.verify.judged_and_untouched,
            changed_this_turn=turn.edit_since_verify_pass,
            finishing=ending or (turn.finish is not None and turn.finish.kind == "finish_session"),
        )
        if why is None:
            return
        self.log(f"LOOP: harness verify ({why}) at turn {turn.number}")
        self.emit(journal_gates.VerifyRequested(reason=why, turn=turn.number))
        try:
            scope = self.scope_paths(state.verify) if state.verify.scoped else ()
            result = self.dispatcher.run_verify(extra_argv=scope)
            state.stagnation.harness_gate_s += result.duration_s
        except tool_errors.ToolDeniedError as exc:
            self.dispatcher.verify_withheld = True
            turn.tool_results.append(loop_conversation.Notice(gate_withheld_notice(why, exc)))
            return
        except tool_errors.ToolError as exc:
            turn.tool_results.append(
                loop_conversation.Notice(
                    notices.render(notices.Topic.VERIFY, f"{why}: not run: {exc}")
                )
            )
            return
        if (
            result.timed_out
            and not state.verify.scoped
            and self.scoped_followup(state, turn) is not None
        ):
            return
        self.note_result(state, turn, result)
        notice = (
            scoped_verify_notice(result, timeout_s=self.timeout_s, paths=scope, store=self.store)
            if scope
            else harness_verify_notice(result, why, self.store)
        )
        turn.tool_results.append(notice)

    def scope_paths(self, verdict: verify_verdict.VerifyVerdict) -> tuple[str, ...]:
        """Return the tests nearest the run's diff, for a scoped gate run.

        Args:
            verdict: The run's verify bookkeeping.

        Returns:
            The test paths; () unless the gate is a bare pytest argv, when nothing is near, or
            when git cannot read the diff, which the log names.
        """
        if not verify_scope.is_bare_pytest(self.command(verdict)):
            return ()
        try:
            diff = self.chain.diff_since_base()
        except (errors.GitError, OSError) as exc:
            self.log(f"LOOP: the gate cannot be scoped: git could not read the run's diff: {exc}")
            return ()
        return verify_scope.nearest_test_paths(
            self.chain.root, verify_scope.diff_changed_paths(diff), hide=self.hide
        )

    def scoped_followup(
        self, state: loop_state.LoopState, turn: loop_state.TurnState
    ) -> results.ExecResult | None:
        """Re-run a gate that overran its budget over the tests nearest the run's diff.

        Arms `verdict.scoped`, so later harness gates skip the full run. The result is noted
        and noticed like any gate run.

        Args:
            state: The execution's state.
            turn: The turn the gate ran in.

        Returns:
            The scoped result; None when the gate cannot be scoped or the run was refused.
        """
        scope = self.scope_paths(state.verify)
        if not scope:
            return None
        state.verify.scoped = True
        self.log(f"LOOP: verify overran; gate scoped to {len(scope)} test files")
        self.emit(journal_gates.VerifyScoped(paths=list(scope), turn=turn.number))
        try:
            result = self.dispatcher.run_verify(extra_argv=scope)
            state.stagnation.harness_gate_s += result.duration_s
        except tool_errors.ToolDeniedError as exc:
            self.dispatcher.verify_withheld = True
            turn.tool_results.append(
                loop_conversation.Notice(gate_withheld_notice("scoped re-run", exc))
            )
            return None
        except tool_errors.ToolError as exc:
            turn.tool_results.append(
                loop_conversation.Notice(
                    notices.render(notices.Topic.VERIFY, f"scoped re-run not run: {exc}")
                )
            )
            return None
        self.note_result(state, turn, result)
        turn.tool_results.append(
            scoped_verify_notice(result, timeout_s=self.timeout_s, paths=scope, store=self.store)
        )
        return result

    def test_only_paths_since_red(self, red_tree: str) -> tuple[str, ...]:
        """Return the paths changed since the last red verify when every one is a test file.

        Asked of git, so a run_command edit counts like an apply_edit.

        Args:
            red_tree: The tree sha at the last red verify.

        Returns:
            The sorted test paths; () when a tree is unknown, nothing changed or a non-test did.
        """
        if not red_tree:
            return ()
        tree = self.chain.tree_sha()
        if not tree:
            return ()
        try:
            paths = tree_read.tree_diff_paths(self.chain.root, red_tree, tree)
        except (errors.GitError, OSError):
            return ()
        if paths and all(nudges.is_test_path(p) for p in paths):
            return tuple(sorted(terminal.printable_name(p) for p in paths))
        return ()

    def sync_evidence(self, verdict: verify_verdict.VerifyVerdict) -> None:
        """Carry attempts that raised before returning a tool result.

        Args:
            verdict: The execution's current observation.
        """
        record = self.dispatcher.last_verification
        if record is not None and record.verify_id != verdict.final_verify_id:
            verdict.observe(record)

    def tree_green(self, verdict: verify_verdict.VerifyVerdict) -> bool | None:
        """Return whether the tree is verified green, None when no command is in force.

        Args:
            verdict: The run's verify bookkeeping.

        Returns:
            True when the last verify was green and nothing was edited since.
        """
        self.sync_evidence(verdict)
        if not self.command(verdict):
            return None
        if verdict.verify_tree:
            # Edits made and undone leave the verified tree standing.
            verdict.note_tree(self.chain.tree_sha())
        return verdict.green_and_untouched

    def verification(self, verdict: verify_verdict.VerifyVerdict) -> kinds.Verification:
        """Return the gate's word for the session result.

        Only a run is gated. `failed` claims an observed red, so an execution where no verify
        ran or edits landed after the last green reads `unverified`.

        Args:
            verdict: The run's verify bookkeeping.

        Returns:
            The verification word.
        """
        self.sync_evidence(verdict)
        if self.mode != "run":
            return "not_applicable"
        green = self.tree_green(verdict)
        if green is None:
            return "not_applicable"
        if green:
            return "passed"
        return "failed" if verdict.last_ok is False else "unverified"

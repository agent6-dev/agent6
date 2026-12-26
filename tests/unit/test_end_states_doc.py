# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""The end-state table in docs/cli.md is rendered from the code's own list of end reasons.

One row per `SessionEndReason`: its headline from `session_status.status_word`, its exit code from
`finalize.session_exit_code`. A new reason, a moved label or a moved exit code turns this red
until the page moves with it. Print the table to paste:

uv run python tests/unit/test_end_states_doc.py

The severity of each end's telemetry record is pinned here too: it follows from the exit code.
"""

from __future__ import annotations

import itertools
import pathlib
from typing import get_args

import pytest

from agent6 import kinds
from agent6.app import finalize
from agent6.config import model as config_model
from agent6.harness import loop_snapshot
from agent6.sessions import journal
from agent6.viewmodel import execution_settings, format, telemetry
from agent6.viewmodel.session import status as session_status

_CLI = pathlib.Path(__file__).resolve().parents[2] / "docs" / "cli.md"

# Exit cell text, gate_red, gate_timed_out, session.stop verification, harness_gate.
_Gate = tuple[str, bool, bool, kinds.Verification, bool]
_GREEN: _Gate = ("gate green", False, False, "passed", True)
_NO_GATE: _Gate = ("no gate", False, False, "not_applicable", False)
_RED: _Gate = ("gate red", True, False, "failed", True)
_TIMED_OUT: _Gate = ("gate timed out with `finish` or `turn`", True, True, "unverified", True)
_MODEL_TIMEOUT: _Gate = ("gate timed out with `never`", True, True, "unverified", False)
_UNVERIFIED: _Gate = ("unverified with `finish` or `turn`", False, False, "unverified", True)
_UNJUDGED: _Gate = ("unverified with `never`", False, False, "unverified", False)
_NOT_GREEN = (_RED, _TIMED_OUT, _MODEL_TIMEOUT, _UNVERIFIED, _UNJUDGED)
_ANY_GATE = (_GREEN, _NO_GATE, *_NOT_GREEN)

# The ends built `completed=True`, each with the gate states it can stand over. Every other
# end is unfinished: no gate state moves its headline or its exit code.
_COMPLETED: dict[str, tuple[_Gate, ...]] = {
    "finish_session": _ANY_GATE,
    "finish_planning": (_NO_GATE,),
    "answered": (_NO_GATE,),
    "silent_finish": _ANY_GATE,
    "metric_plateau": _ANY_GATE,
    "interactive_stop": _ANY_GATE,
    "gate_stale": _NOT_GREEN,
    "gate_red_at_base": _NOT_GREEN,
    # The ranked opening replaces the model call, so `never` leaves no parent gate attempt.
    "children_ranked": (_GREEN, _NO_GATE, _RED, _TIMED_OUT, _UNVERIFIED, _UNJUDGED),
}
# Exit codes another owner decides: the CLI for a refused sandbox and a closed output pipe.
_OTHER_EXITS: dict[str, dict[int, list[str]]] = {
    "sandbox_unavailable": {2: []},
    "interrupted": {130: [], 141: ["closed output pipe"]},
}
# When a detach records an end; one whose background resume starts records none and exits 0.
_DETACH_ENDS = "background resume refused"

_Reasons = tuple[loop_snapshot.SessionEndReason, ...]
_FINISHED: _Reasons = (
    "finish_session",
    "silent_finish",
    "metric_plateau",
    "gate_stale",
    "gate_red_at_base",
    "children_ranked",
)
_STOPPED: _Reasons = ("detached", "interactive_stop", "interrupted", "steer_abort", "steer_exit")
_FAILED: _Reasons = (
    "went_quiet",
    "reply_cut",
    "provider_error",
    "no_progress",
    "tool_error_stuck",
    "verify_command_unexecutable",
    "setup_command_failed",
    "loop_guard_killed",
    "crashed",
    "plan_unreadable",
    "no_child_result",
)
_WORDS: tuple[kinds.Verification, ...] = get_args(kinds.Verification)
_SETTINGS: tuple[kinds.VerifyWhen, ...] = get_args(kinds.VerifyWhen)
# Per end reason, final gate word and `verify` setting: the exit code, and the severity of the
# end's telemetry record. A gate that timed out leaves the word `unverified`.
_RECORDS: tuple[
    tuple[_Reasons, tuple[kinds.Verification, ...], tuple[kinds.VerifyWhen, ...], int, str], ...
] = (
    (_FINISHED, ("passed", "not_applicable"), _SETTINGS, 0, "INFO"),
    (_FINISHED, ("unverified",), ("never",), 0, "INFO"),
    (_FINISHED, ("unverified",), ("finish", "turn"), 4, "WARN"),
    (_FINISHED, ("failed",), _SETTINGS, 4, "ERROR"),
    (("finish_planning", "answered"), ("not_applicable",), _SETTINGS, 0, "INFO"),
    (("undone",), _WORDS, _SETTINGS, 0, "INFO"),
    (_STOPPED, ("passed", "not_applicable", "unverified"), _SETTINGS, 130, "WARN"),
    (_STOPPED, ("failed",), _SETTINGS, 130, "ERROR"),
    (("budget_exhausted",), ("passed", "not_applicable", "unverified"), _SETTINGS, 3, "WARN"),
    (("budget_exhausted",), ("failed",), _SETTINGS, 3, "ERROR"),
    (("max_turns",), ("passed", "not_applicable", "unverified"), _SETTINGS, 1, "WARN"),
    (("max_turns",), ("failed",), _SETTINGS, 1, "ERROR"),
    (("no_child_passed",), _WORDS, _SETTINGS, 4, "ERROR"),
    (("sandbox_unavailable",), _WORDS, _SETTINGS, 2, "ERROR"),
    (_FAILED, _WORDS, _SETTINGS, 1, "ERROR"),
)


def _exit_code(
    reason: loop_snapshot.SessionEndReason, verification: kinds.Verification, *, harness_gate: bool
) -> int:
    """Return a recorded end's exit code: another owner's, else the one its result maps to."""
    if reason in _OTHER_EXITS:
        return next(iter(_OTHER_EXITS[reason]))
    result = loop_snapshot.SessionResult(
        completed=reason in _COMPLETED,
        reason=reason,
        summary="",
        turns=1,
        tool_calls=0,
        verification=verification,
    )
    return finalize.session_exit_code(result, harness_gate=harness_gate)


def _severity(
    reason: loop_snapshot.SessionEndReason,
    verification: kinds.Verification,
    verify: kinds.VerifyWhen,
) -> str:
    """Return the severity of an end's telemetry record, under a config's own settings rows."""
    config = config_model.Config.model_validate({"models": {"default": {"verify": verify}}})
    settings = journal.ExecutionSettings(
        execution_id="e", settings=execution_settings.observations(config, None)
    )
    fold = telemetry.TelemetryFold("run-AAAAAA")
    fold.feed({"type": "session.start", "mode": "run", "execution_id": "e"})
    fold.feed({"type": settings.TYPE, **settings.model_dump(mode="json")})
    end = {"type": "session.stop", "reason": reason, "verification": verification}
    (record,) = fold.feed(end).logs
    return record.severity


def _row(reason: loop_snapshot.SessionEndReason) -> str:
    """Return one end reason's table row."""
    gates = _COMPLETED.get(reason, (_UNVERIFIED,))
    labels: list[str] = []
    exits: dict[int, list[str]] = {}
    for name, gate_red, gate_timed_out, verification, harness_gate in gates:
        word, detail = session_status.status_word(
            finished=True,
            verification=verification,
            stop_reason=reason,
            gate_red=gate_red,
            gate_timed_out=gate_timed_out,
        )
        label = format.status_label(word, detail)
        if label not in labels:
            labels.append(label)
        code = _exit_code(reason, verification, harness_gate=harness_gate)
        exits.setdefault(code, []).append(name)
    exits = _OTHER_EXITS.get(reason, exits)
    headline = ", ".join(f"`{label}`" for label in labels)
    if reason == "detached":
        headline = f"none: no end is recorded, {headline} ({_DETACH_ENDS})"
        exits = {0: [], **{code: [_DETACH_ENDS] for code in exits}}
    codes = (
        f"`{next(iter(exits))}`"
        if len(exits) == 1
        else ", ".join(
            f"`{code}`" + (f" ({', '.join(names)})" if names else "")
            for code, names in exits.items()
        )
    )
    return f"| `{reason}` | {headline} | {codes} |"


def end_states_table() -> str:
    """Return the table docs/cli.md holds, one row per end reason in declaration order."""
    rows = [_row(reason) for reason in get_args(loop_snapshot.SessionEndReason)]
    return "\n".join(["| End reason | Headline | Exit code |", "|---|---|---|", *rows])


def test_the_end_state_table_matches_the_code() -> None:
    """The command-line page's end-state table is the one the code renders.

    A label or an exit code that moves without its row would leave the page naming an end the
    surfaces no longer show.
    """
    assert set(_COMPLETED) | set(_OTHER_EXITS) <= set(get_args(loop_snapshot.SessionEndReason))
    assert end_states_table() in _CLI.read_text(encoding="utf-8"), (
        "docs/cli.md is stale; paste the table printed by:"
        " uv run python tests/unit/test_end_states_doc.py"
    )


def test_interrupted_row_names_the_closed_output_pipe_exit() -> None:
    """An interrupted run can leave through the CLI's closed-pipe exit."""
    assert _row("interrupted") == (
        "| `interrupted` | `stopped` | `130`, `141` (closed output pipe) |"
    )


def test_only_a_finish_call_over_a_green_gate_is_headlined_passed() -> None:
    """A harness-declared end over a green gate must not read passed."""
    passed = [
        reason
        for reason in get_args(loop_snapshot.SessionEndReason)
        if "`passed`" in _row(reason).split("|")[2]
    ]
    assert passed == ["finish_session"]


@pytest.mark.parametrize(("reasons", "words", "settings", "code", "severity"), _RECORDS)
def test_an_end_logs_info_when_it_exits_0_and_error_when_its_span_is_one(
    reasons: _Reasons,
    words: tuple[kinds.Verification, ...],
    settings: tuple[kinds.VerifyWhen, ...],
    code: int,
    severity: str,
) -> None:
    """A finish with the harness gate off, the default, exited 0 and logged a warning."""
    for end in itertools.product(reasons, words, settings):
        reason, word, verify = end
        exit_code = _exit_code(reason, word, harness_gate=verify != "never")
        assert (exit_code, _severity(reason, word, verify)) == (code, severity), end


def test_each_recorded_end_has_an_exit_code_and_a_severity() -> None:
    """An end reason missing from the table would log a severity nothing pins."""
    recorded = set(get_args(loop_snapshot.SessionEndReason))
    assert {reason for reasons, *_ in _RECORDS for reason in reasons} == recorded


if __name__ == "__main__":
    print(end_states_table())

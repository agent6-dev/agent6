"""Handle review commands in the ACP front end without model interpretation."""

from __future__ import annotations

import argparse
import pathlib
import shlex
import uuid
from collections.abc import Iterable, Iterator
from typing import NoReturn, override

from agent6 import grammar, review_records
from agent6.app.review import actions as review_actions
from agent6.sessions import ipc_questions, process
from agent6.ui.acp import model, prompt, rpc, session, updates
from agent6.viewmodel import format, receipt, review, tail, transcript
from agent6.viewmodel.session import state as session_state


class _CommandParser(argparse.ArgumentParser):
    @override
    def error(self, message: str) -> NoReturn:
        raise rpc.RpcError(rpc.INVALID_PARAMS, f"{self.prog}: {message}")


def _parse(command: str, text: str) -> argparse.Namespace | None:
    parser = _CommandParser(prog=command, add_help=False, allow_abbrev=False)
    if command == "/receipt":
        return parser.parse_args(shlex.split(text)[1:])
    if command == "/answer":
        parser.add_argument("question_id")
        parser.add_argument("answers", nargs="+")
        return parser.parse_args(shlex.split(text)[1:])
    if command == "/findings":
        parser.add_argument("--all", action="store_true")
    elif command == "/fix":
        parser.add_argument("finding_ids", nargs="*")
        parser.add_argument("--all", action="store_true")
        parser.add_argument("--resume", action="store_true")
    elif command in {"/resolve", "/reopen"}:
        parser.add_argument("finding_id")
        parser.add_argument("--reason", required=True)
        if command == "/resolve":
            parser.add_argument("--as", dest="disposition", required=True)
            parser.add_argument("--duplicate-of")
    else:
        return None
    args = parser.parse_args(shlex.split(text)[1:])
    if command == "/fix" and bool(args.finding_ids) == args.all:
        parser.error("name the finding IDs to fix, or --all for every open one without a Fix")
    return args


def _findings_text(view: review.ReviewView, *, include_resolved: bool) -> str:
    lines: list[str] = []
    for finding in view.listed_findings:
        if finding.status != "open" and not include_resolved:
            continue
        brief = review_actions.finding_brief(finding)
        body = (
            f"{brief.id} · {brief.status} · {brief.severity} · {brief.location}\n"
            f"{brief.title}\n{brief.detail}\nFix: {finding.fix_state}"
        )
        if brief.suggestion:
            body += f"\nSuggestion: {brief.suggestion}"
        if brief.pre_existing:
            body += (
                f"\n  Pre-existing line: {brief.pre_existing}"
                f"\n  Blame: {', '.join(finding.line_origin.commits)}"
            )
        if brief.resolution:
            body += f"\n{brief.resolution}"
        lines.append(body)
    return "\n\n".join(lines) or "No recorded findings."


def _read_only_reply(
    command: str, sessions: session.Sessions, current: session.Session, args: argparse.Namespace
) -> str | None:
    """Return the text a read-only command answers with.

    Args:
        command: The slash command.
        sessions: The session manager.
        current: The current conversation.
        args: The command's parsed arguments.

    Returns:
        The reply, or None for a command that acts on a finding.

    Raises:
        RpcError: A per-run command arrived in a conversation with no recorded run, or the
            directory's config does not load.
    """
    if command not in {"/receipt", "/findings"}:
        return None
    if not current.session_id:
        raise rpc.RpcError(rpc.INVALID_PARAMS, "this conversation has no recorded run")
    saved = current.layout(sessions.state_dir_for(current.cwd))
    if command == "/receipt":
        with sessions.git_under_config(current.cwd):
            return receipt.render(receipt.read_receipt(saved.session_dir, current.cwd))
    return _findings_text(review_actions.read_review(saved.session_dir), include_resolved=args.all)


def _answer_reply(
    sessions: session.Sessions, current: session.Session, args: argparse.Namespace
) -> str:
    """Write the answers to one pending question set and say when the run reads them.

    Args:
        sessions: The session manager.
        current: The current conversation.
        args: The parsed `/answer` arguments.

    Returns:
        The reply.

    Raises:
        RpcError: No recorded run, no such pending question, a count mismatch, or a question
            already answered.
    """
    if not current.session_id:
        raise rpc.RpcError(rpc.INVALID_PARAMS, "this conversation has no recorded run")
    saved = current.layout(sessions.state_dir_for(current.cwd))
    prompts = session_state.pending_questions(saved.session_dir)
    prompt = next((p for p in prompts if p.id == args.question_id), None)
    if prompt is None:
        pending = ", ".join(p.id for p in prompts) or "none"
        raise rpc.RpcError(
            rpc.INVALID_PARAMS, f"no pending question {args.question_id!r}; pending: {pending}"
        )
    answers: list[str] = list(args.answers)
    if len(answers) != len(prompt.questions):
        raise rpc.RpcError(
            rpc.INVALID_PARAMS,
            f"{prompt.id} has {grammar.plural(len(prompt.questions), 'question')};"
            f" {grammar.plural(len(answers), 'answer')} given",
        )
    if not ipc_questions.write_question_answers(saved.session_dir, prompt.id, answers):
        taken = f"{prompt.id} is already answered; the first answer stands"
        raise rpc.RpcError(rpc.INVALID_PARAMS, taken)
    given = f"answered {prompt.id}"
    if not (current.is_running() or process.worker_is_alive(saved.session_dir)):
        given += "; saved: the next prompt resumes the run and delivers it"
    elif not prompt.blocking:
        given += "; the run reads it at its next turn"
    return format.answered_lines(given, answers)


def _fix_targets(
    current: session.Session,
    session_dir: pathlib.Path,
    view: review.ReviewView,
    args: argparse.Namespace,
) -> tuple[str, ...]:
    """Return the findings a confirmed idle `/fix` takes, refusing anything else.

    Args:
        current: The current conversation.
        session_dir: The session directory.
        view: The session's review fold.
        args: The parsed `/fix` arguments.

    Returns:
        The named finding ids, or every open one without a queued Fix under `--all`.

    Raises:
        RpcError: The session is busy, the resume is unconfirmed, the run has no resume
            point, or no finding qualifies.
    """
    if current.is_running() or process.worker_is_alive(session_dir):
        raise rpc.RpcError(
            rpc.INVALID_PARAMS, "Fix requires an idle session; wait for its prompt to finish"
        )
    if not args.resume:
        raise rpc.RpcError(
            rpc.INVALID_PARAMS, "Resume to fix requires confirmation; use /fix ID --resume"
        )
    if not (session_dir / "loop_state.json").is_file():
        raise rpc.RpcError(
            rpc.INVALID_PARAMS, "this run has no resume point; Fix cannot start a new run"
        )
    finding_ids = (
        review_actions.fixable_findings(session_dir, view) if args.all else tuple(args.finding_ids)
    )
    if not finding_ids:
        raise rpc.RpcError(rpc.INVALID_PARAMS, "no open finding without a queued Fix")
    return finding_ids


def _recorded_updates(
    logs: pathlib.Path, before: int | None, request_id: str
) -> Iterator[model.Update]:
    fold = transcript.TranscriptFold()
    ids = updates.MessageIds()
    for event in tail.tail_events(logs, follow=False, start_at=before):
        if event.get("request_id") == request_id:
            for index, item in enumerate(fold.feed(event)):
                yield from updates.updates_for(item, message_id=ids.of(item, event, index))


def _answered(
    current: session.Session, turn: prompt.Turn, text: str, said: Iterable[model.Update]
) -> None:
    """Report a command answered here: its message, what it said, and its end.

    Args:
        current: The current conversation.
        turn: How the turn reaches the editor.
        text: The command as typed.
        said: The updates the command answers with.
    """
    # A run in flight owns the session's state: its own end reports `idle`.
    busy = current.is_running()
    turn.begin(text)
    if not busy:
        turn.notify(model.StateUpdate("running"))
    for update in said:
        turn.notify(update)
    if busy:
        turn.finish("end_turn")
    else:
        turn.end("end_turn")


def handle_command(
    sessions: session.Sessions,
    current: session.Session,
    text: str,
    *,
    turn: prompt.Turn,
) -> bool:
    """Handle an advertised review command before the prompt reaches the worker.

    A command answered here is a turn of its own: its message is in the conversation, an
    idle session runs while it is answered, and it ends `end_turn`.

    Args:
        sessions: The session manager.
        current: The current conversation.
        text: The prompt text.
        turn: How the turn reaches the editor.

    Returns:
        True when this command was handled; False for an ordinary prompt.

    Raises:
        RpcError: The command is invalid or its action was refused.
    """
    if not text.startswith("/"):
        return False
    command = text.split(maxsplit=1)[0]
    try:
        if (args := _parse(command, text)) is None:
            return False
        body = (
            _answer_reply(sessions, current, args)
            if command == "/answer"
            else _read_only_reply(command, sessions, current, args)
        )
        if body is not None:
            _answered(current, turn, text, [updates.notice(body)])
            return True
        if not current.session_id:
            raise rpc.RpcError(rpc.INVALID_PARAMS, "this conversation has no recorded run")
        saved = current.layout(sessions.state_dir_for(current.cwd))
        view = review_actions.read_review(saved.session_dir)
        finding_ids: tuple[str, ...] = (
            _fix_targets(current, saved.session_dir, view, args)
            if command == "/fix"
            else (args.finding_id,)
        )
        resolution = (
            review_records.FindingResolution.model_validate(
                dict(
                    disposition=args.disposition,
                    reason=args.reason,
                    duplicate_of=args.duplicate_of,
                )
            )
            if command == "/resolve"
            else None
        )
        action = review_records.FindingAction.model_validate(
            dict(
                request_id=uuid.uuid4().hex,
                expected_version=view.version,
                action=command[1:],
                resolution=resolution,
                reason=args.reason if command == "/reopen" else None,
                resume=command == "/fix",
            )
        )
        before = tail.journal_size(saved.logs_path)
        live = current.is_running() or process.worker_is_alive(saved.session_dir)

        def resume(steer: str) -> str:
            sessions.start_execution(current, steer, turn=turn, require_resume=True)
            return ""

        (result, *_more) = review_actions.act_many(
            saved.session_dir,
            finding_ids,
            action,
            source="acp",
            resume=resume,
            wait_s=0,
        )
        if command == "/fix":
            return True
        # A live execution's tail owns its notices; idle dispositions have no tail.
        said = (
            [updates.notice(f"{result.message} (request {result.request_id})")]
            if live
            else _recorded_updates(saved.logs_path, before, action.request_id)
        )
        _answered(current, turn, text, said)
        return True
    except (review_actions.ReviewActionError, OSError, ValueError) as exc:
        raise rpc.RpcError(rpc.INVALID_PARAMS, str(exc)) from exc

# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""Act on a composer line: a directive beside the run, or the steer it is.

`/btw`, `/task`, `/standing`, `/metric`, `/model`, `/effort`, `/retire`, `/compact`, `/clear`
and `/stop ID` never reach the model as a message. `/now` is a steer that interrupts the model
call or moves the running command to the background. Every entry point that takes a typed line
routes it through here, so the same words do the same thing wherever they are typed. `/pin`,
`/parallel` and `/review` are steers the loop parses itself; one it would refuse is not sent.
"""

from __future__ import annotations

import contextlib
import dataclasses
import pathlib
import re
from collections.abc import Callable, Sequence

from agent6 import directive as agent6_directive
from agent6 import kinds, task_text
from agent6.app import stop
from agent6.graph import order, storage
from agent6.models import validate
from agent6.sessions import id, ipc, ipc_requests, ipc_steer, layout, lineage, manifest, process
from agent6.ui import btw, directive_completion, operator_images, typed_picks
from agent6.viewmodel import events, format
from agent6.viewmodel.session import log as session_log


@dataclasses.dataclass(frozen=True, slots=True)
class _Directive:
    """One directive.

    Attributes:
        parse: Recognizes it, returning its argument or None.
        empty: What to say when it arrives bare; "" when it is complete on its own.
        act: Does it, given the front-end's `--config` path, reporting whether it did and
            what to say.
    """

    parse: Callable[[str], str | None]
    empty: str
    act: Callable[[pathlib.Path, str, tuple[pathlib.Path, ...]], tuple[bool, str]]


def _btw(
    session_dir: pathlib.Path, question: str, config_paths: tuple[pathlib.Path, ...]
) -> tuple[bool, str]:
    """Open a side question beside the run, on the front-end's config.

    Args:
        session_dir: The live session.
        question: The text after `/btw`.
        config_paths: The front-end's `--config` files.

    Returns:
        Whether it opened, and what to say.
    """
    opened, line = btw.open_btw(session_dir, question, config_paths=config_paths)
    return opened, line.removeprefix("[agent6] ")


def _task(
    session_dir: pathlib.Path, text: str, _config_paths: tuple[pathlib.Path, ...]
) -> tuple[bool, str]:
    """Queue work into the task graph.

    Args:
        session_dir: The live session.
        text: The work, as typed after `/task`.

    Returns:
        True, and what to say.
    """
    ipc_requests.queue_request(session_dir, "task", text)
    return True, "task queued; it runs once the open tasks drain"


def _metric(
    session_dir: pathlib.Path, text: str, _config_paths: tuple[pathlib.Path, ...]
) -> tuple[bool, str]:
    """Return the applied metric or confirmation of a queued change."""
    if (bucket := session_dir.parent.name) != "runs":
        mode = next((m for m in kinds.SESSION_KINDS if kinds.session_bucket(m) == bucket), "")
        # A bucket of no mode is no live session.
        return False, agent6_directive.no_metric(mode) if mode else "/metric needs a live session"
    if not text:
        record = session_log.read_metric(session_dir / layout.LOGS_NAME)
        return True, f"metric: {record.spec if record and record.spec else 'off'}"
    if text != "off":
        try:
            text = agent6_directive.parse_metric_spec(text).text()
        except agent6_directive.DirectiveError as exc:
            return False, str(exc)
    ipc_requests.queue_request(session_dir, "metric", text)
    return True, f"metric at the next step: {text}"


def _standing(
    session_dir: pathlib.Path, goal: str, _config_paths: tuple[pathlib.Path, ...]
) -> tuple[bool, str]:
    """Set the run's standing goal.

    Args:
        session_dir: The live session.
        goal: The text after `/standing`.

    Returns:
        True, and what to say.
    """
    ipc_requests.queue_request(session_dir, "standing", goal)
    return True, "standing goal set; it replaces any the session had, at the next step"


def _retire(
    session_dir: pathlib.Path, named: str, _config_paths: tuple[pathlib.Path, ...]
) -> tuple[bool, str]:
    """Retire a task, by the id the task tree prints.

    Args:
        session_dir: The live session.
        named: The id as typed after `/retire`, short or in full.

    Returns:
        Whether the task was found, and what to say.
    """
    wanted = named.strip().upper()
    nodes = storage.load_graph(layout.layout_of(session_dir))
    matches = [nid for nid in nodes if format.short_task_id(nid) == wanted or nid == wanted]
    if not matches:
        if not nodes:
            return False, "this session has no tasks yet"
        shown = "  ".join(
            f"{format.short_task_id(nid)} {task_text.clip_title(nodes[nid].title, 30)}"
            for nid in sorted(nodes, key=order.id_order)
        )
        return False, f"no task {named!r} here. This session has: {shown}"
    task_id = matches[0]
    ipc_requests.queue_request(session_dir, "retire", task_id)
    return True, f"retiring {task_text.clip_title(nodes[task_id].title, 60)!r} at the next step"


NOT_LIVE = "nothing to stop: the session is not live"
_COMMAND_ID = re.compile(r"bg[0-9]+")


def stop_refusal(typed: str) -> str:
    """Return the refusal for a `/stop` argument that names no running or queued target."""
    return (
        f'"{typed}" is not a running or queued child session or background command of this session.'
        " /stop alone stops the whole session; /stop followed by an id stops only that child"
        " session (its id or a unique prefix) or background command (bgN)."
    )


_EXECUTION_BOUNDARIES = frozenset({"session.start", "session.resume", "session.stop"})


def _waits_on_command(session_dir: pathlib.Path) -> bool:
    """Return whether the worker's newest tool call is an unreturned wait on a background command.

    A pending command stop ends that wait; any other call runs to its own end first.

    Args:
        session_dir: The live session.

    Returns:
        True for a `read_background` of a command id with no result yet; False for any other
        call, and when this execution has made none.
    """
    returned: set[object] = set()
    for event in session_log.events_backward(session_dir / layout.LOGS_NAME):
        kind = event.get("type")
        if kind in _EXECUTION_BOUNDARIES:
            break
        if event.get("panel_id") is not None:
            continue  # a reviewer's call, beside the worker's own
        if kind == "tool.result":
            returned.add(event.get("call_id"))
        elif kind == "tool.call":
            return (
                event.get("call_id") not in returned
                and event.get("name") == "read_background"
                and _COMMAND_ID.fullmatch(str(events.call_args(event).get("id"))) is not None
            )
    return False


def waits_on_question(session_dir: pathlib.Path) -> bool:
    """Return whether the worker is paused on a question that has no answer yet.

    Its own question names its `ask_user` call. One that names no call is agent6's, asked before
    an execution, or a child's: it holds a worker that has taken no turn, as one that opens with
    its children. A worker that takes turns reads the steer beside its child's question.

    Args:
        session_dir: The live session.

    Returns:
        True when the worker reads no steer until a question has its answer.
    """
    answered: set[object] = set()
    uncalled = took_turn = False
    for event in session_log.events_backward(session_dir / layout.LOGS_NAME):
        kind = event.get("type")
        if kind == "question.answer":
            answered.add(event.get("id"))
        elif kind == "question.prompt":
            if event.get("wait") is not False and event.get("id") not in answered:
                if event.get("call_id") is not None:
                    return True
                uncalled = True
        elif kind in _EXECUTION_BOUNDARIES:
            break
        elif event.get("panel_id") is None:
            if kind in ("tool.call", "tool.result"):
                return False  # the worker's newest tool row: no older question holds it
            took_turn = took_turn or kind == "model.call"
    return uncalled and not took_turn


def _child_named(session_dir: pathlib.Path, typed: str) -> str:
    """Return the whole id of the session that `/stop ID` names, a queued child's included.

    Args:
        session_dir: The session the line was sent to.
        typed: The id or its prefix.

    Returns:
        The id.

    Raises:
        SessionIdError: No session matches, or several do.
    """
    state_dir = layout.layout_of(session_dir).state_dir
    queued = lineage.queued_children_of(session_dir)
    return id.resolve_session(state_dir, typed, queued=queued).session_id


def waits_for_worker(session_dir: pathlib.Path, text: str) -> bool:
    """Return whether the line just sent waits for the session's worker to read it.

    Args:
        session_dir: The live session.
        text: The line, as `submit_composer_line` took it.

    Returns:
        False for a line that showed a value or opened a session of its own, for a stop of the
        session, which ends any wait, and for the stop of a running child, which reads its own.

    Raises:
        StopError: The record of the stops that wait is malformed or unreadable.
    """
    pick = agent6_directive.parse_pick(text)
    if pick is not None and not pick[1]:
        return False
    if agent6_directive.parse_background(text) is not None:
        return False
    if agent6_directive.parse_metric(text) == "" or agent6_directive.parse_btw(text) is not None:
        return False
    if (typed := agent6_directive.parse_stop(text)) is not None:
        held = ipc.read_background_stops(session_dir)
        with contextlib.suppress(id.SessionIdError):  # a command's id names no session
            typed = _child_named(session_dir, typed)
        return typed in held
    said = agent6_directive.parse_now(text) or text
    return said.strip().lower() != "abort"


def _stop(
    session_dir: pathlib.Path, typed: str, _config_paths: tuple[pathlib.Path, ...]
) -> tuple[bool, str]:
    """Return the outcome for one running command, or running or queued child, of this session."""
    if process.read_live_worker_identity(session_dir) is None:
        return False, NOT_LIVE
    stoppable = directive_completion.stoppable_ids(session_dir)
    if typed in stoppable and _COMMAND_ID.fullmatch(typed):
        # Read before the request lands: the request itself ends the wait.
        when = (
            "at once, because the model is waiting on a background command"
            if _waits_on_command(session_dir)
            else "when the model's current reply ends"
        )
        try:
            requested = ipc.request_background_stop(session_dir, typed)
        except ipc.StopError as exc:
            return False, str(exc)
        said = f"stop requested for background command {typed}: it stops {when}"
        return requested, said if requested else NOT_LIVE
    try:
        child = _child_named(session_dir, typed)
    except id.SessionIdError as exc:
        return False, stop_refusal(typed) if exc.no_match else str(exc)
    # A prefix can find an unrelated --session-id bg2 when the roster holds command bg2.
    if child not in stoppable or _COMMAND_ID.fullmatch(child):
        return False, stop_refusal(typed)
    outcome = stop.stop_child(session_dir, child, request_only=True)
    return (outcome.ok, outcome.message) if outcome else (False, stop_refusal(typed))


NO_FOREGROUND = "No foreground command can move to the background."


def background_command(
    session_dir: pathlib.Path,
    arg: str,
    _config_paths: tuple[pathlib.Path, ...] = (),
    *,
    target: str | None = None,
) -> tuple[bool, str]:
    """Return the request's outcome for the displayed call, or the current one when typed."""
    if arg:
        return False, "/background takes no argument"
    if target is None:
        target = ipc.foreground_target(session_dir)
    try:
        if target and ipc.request_background(session_dir, target):
            return True, "Background requested for the running command."
    except ipc.StopError as exc:
        return False, str(exc)
    return False, NO_FOREGROUND


def _compact(
    session_dir: pathlib.Path, focus: str, _config_paths: tuple[pathlib.Path, ...]
) -> tuple[bool, str]:
    """Ask for a compaction before the next model call.

    Args:
        session_dir: The live session.
        focus: The summary focus, as typed after `/compact`; "" is a plain compact.

    Returns:
        Whether the request was written, and what to say.
    """
    if reason := ipc.context_refusal(session_dir, "compact"):
        return False, reason
    if not ipc.request_compact(session_dir, focus=focus):
        return False, "could not write the compaction request"
    return True, "compaction requested; it applies before the next model call"


def _clear(
    session_dir: pathlib.Path, arg: str, _config_paths: tuple[pathlib.Path, ...]
) -> tuple[bool, str]:
    """Return the result of a live run's context clear request."""
    if arg:
        return False, "/clear takes no argument"
    if reason := ipc.context_refusal(session_dir, "clear"):
        return False, reason
    if not ipc.request_clear(session_dir):
        return False, "could not write the clear request"
    return True, "clear requested; it applies before the next model call"


_DIRECTIVES: tuple[_Directive, ...] = (
    _Directive(agent6_directive.parse_btw, "/btw needs a question: /btw <question>", _btw),
    _Directive(agent6_directive.parse_metric, "", _metric),
    _Directive(agent6_directive.parse_task, "/task needs the work: /task <text>", _task),
    _Directive(
        agent6_directive.parse_standing,
        "/standing needs the goal: /standing <text> (the task pane shows the current one)",
        _standing,
    ),
    _Directive(
        agent6_directive.parse_retire,
        "/retire needs the task: /retire <task id>, the number /tasks prints",
        _retire,
    ),
    _Directive(agent6_directive.parse_stop, "", _stop),
    _Directive(agent6_directive.parse_background, "", background_command),
    _Directive(agent6_directive.parse_compact, "", _compact),
    _Directive(agent6_directive.parse_clear, "", _clear),
)


def children_refusal(session_dir: pathlib.Path, text: str) -> str:
    """Return why a live session starts no child for a `/parallel` line, or "".

    Args:
        session_dir: The live session, whose record holds its mode.
        text: The line as the operator typed it.

    Returns:
        The refusal of a plan or an ask; "" for another session, another line and no record.
    """
    if not agent6_directive.is_parallel(text):
        return ""
    try:
        return agent6_directive.no_children(text, manifest.read_manifest(session_dir).mode)
    except manifest.ManifestError:
        return ""


def steer_refusal(
    session_dir: pathlib.Path, text: str, config_paths: tuple[pathlib.Path, ...] = ()
) -> str | None:
    """Return why a line is not sent: an empty `/now`, or a directive the loop would refuse.

    The loop's own refusal comes a turn later, in the run's log. A `/parallel` route missing from
    its provider's cached listing waits for a fetch, which gives up after 1.5 s.

    Args:
        session_dir: The live session, whose recorded preset and model the children take.
        text: The line as the operator typed it.
        config_paths: The front-end's `--config` files.

    Returns:
        The refusal; None for an instruction, and for a directive `act_on_directive` takes.
    """
    sent = agent6_directive.parse_now(text)
    if sent == "":
        return "/now needs the instruction: /now <text>"
    sent = sent or text
    if refusal := children_refusal(session_dir, sent):
        return refusal
    try:
        agent6_directive.parse_pin(sent)
        agent6_directive.parse_review(sent)
        segments = agent6_directive.parse_directive(sent)
    except agent6_directive.DirectiveError as exc:
        return str(exc)
    if segments is None:
        return None
    cwd = pathlib.Path.cwd()
    try:
        recorded = manifest.read_manifest(session_dir)
    except manifest.ManifestError:
        return validate.directive_model_refusal(cwd, segments, config_paths)
    return validate.directive_model_refusal(
        cwd,
        segments,
        config_paths,
        preset=recorded.harness.ranked_preset,
        model=recorded.recorded_driver,
    )


def submit_composer_line(
    session_dir: pathlib.Path,
    text: str,
    *,
    now: bool = False,
    config_paths: tuple[pathlib.Path, ...] = (),
    images: Sequence[operator_images.EncodedImage] = (),
) -> tuple[bool, str]:
    """Act on a composer line: a directive when it is one, else the steer it is.

    Args:
        session_dir: The live session.
        text: The line as the operator typed it.
        now: Force the urgency `/now` spells, for `agent6 steer --now`.
        config_paths: The front-end's `--config` files, for `/btw` and a `/parallel` spec.
        images: The images sent with the line, which only an ordinary steer carries.

    Returns:
        Whether it acted, and what to say.
    """
    if images and (word := _takes_no_image(text)):
        return False, f"`{word}` takes no image; send the image with an ordinary instruction"
    handled = act_on_directive(session_dir, text, config_paths=config_paths)
    if handled is not None:
        return handled
    if (problem := steer_refusal(session_dir, text, config_paths)) is not None:
        return False, problem
    urgent = agent6_directive.parse_now(text)
    now = now or urgent is not None
    try:
        message = operator_images.accept(session_dir, urgent or text, images)
    except (operator_images.ImageRefusedError, OSError) as exc:
        return False, f"not sent: {exc}"
    sent, refs = message.text, message.images
    ahead = int(ipc_steer.steer_request_pending(session_dir)) + len(
        ipc_steer.queued_steers(session_dir)
    )
    stop = sent.strip().lower() == "abort"
    if not ipc_steer.submit_steer(session_dir, sent, now=now, images=refs):
        return False, (
            f"could not write the stop request for {session_dir.name}"
            if stop
            else "could not write the steer request"
        )
    asked = waits_on_question(session_dir)  # only an answer or a stop ends that wait
    if stop:
        said = f"{session_dir.name} stop requested"
    elif now and not asked:
        said = (
            "urgent steer queued: it can "
            + next(c.help for c in agent6_directive.COMMANDS if c.name == "/now")
            + " (approvals, verify and metric commands still hold the turn)"
            + ("; the steer that waited follows it" if ahead else "")
        )
    else:
        behind = ["a waiting question"] if asked else []
        # An urgent steer, as a verb, goes ahead of the steers that wait.
        if ahead and not now and sent.strip().lower() not in ipc_steer.STEER_VERBS:
            behind.append(f"{ahead} other{'s' if ahead > 1 else ''}")
        said = (
            f"steer queued behind {' and '.join(behind)}; not yet delivered"
            if behind
            else "steer queued, not yet delivered"
        )
    # A token inside the sent text travelled as words, in case it was meant as a directive.
    if (stray := agent6_directive.stray_directive(sent)) is not None:
        said += f" (`{stray}` mid-line is text; a slash command has to start the line)"
    return True, said


def _takes_no_image(text: str) -> str:
    """Return the directive or verb a line is, which takes no image; "" for an ordinary steer."""
    sent = agent6_directive.parse_now(text) or text
    word = sent.split(maxsplit=1)[0] if sent.strip() else ""
    return (
        word
        if word.startswith("/") or sent.strip().lower() in ipc_steer.STEER_VERBS | {"abort"}
        else ""
    )


def act_on_directive(
    session_dir: pathlib.Path, text: str, *, config_paths: tuple[pathlib.Path, ...] = ()
) -> tuple[bool, str] | None:
    """Act on the line when it is a directive that works beside the run.

    Args:
        session_dir: The live session.
        text: The line.
        config_paths: The front-end's `--config`, which a `/btw` asks on.

    Returns:
        Whether it acted and what to say, as bare prose; None for an ordinary steer.
    """
    if (pick := agent6_directive.parse_pick(text)) is not None:
        return typed_picks.live_pick(
            session_dir, *pick, cwd=pathlib.Path.cwd(), config_paths=config_paths
        )
    for directive in _DIRECTIVES:
        arg = directive.parse(text)
        if arg is None:
            continue
        if not arg and directive.empty:
            return False, directive.empty
        return directive.act(session_dir, arg, config_paths)
    return None

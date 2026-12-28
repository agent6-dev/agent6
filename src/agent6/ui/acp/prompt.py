# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""Read one `session/prompt`, and tell the editor how its turn goes.

v2 answers a prompt once its message is in the conversation and v1 when its turn ends:
`Answer` holds that difference, and `Turn` is the form the rest of the front-end calls.
"""

from __future__ import annotations

import dataclasses
import json
import pathlib
import re
import threading
import uuid
from collections.abc import Callable, Iterable
from typing import TYPE_CHECKING, Any, Protocol

from agent6 import directive, json_shape, operator_input
from agent6.app.parallel import launch as child_launch
from agent6.app.session import setup as session_setup
from agent6.config import layer, validation
from agent6.context import skills
from agent6.models import choices, validate
from agent6.sessions import ipc_steer, manifest
from agent6.tools import skill_tools
from agent6.ui import directive_actions, operator_images, typed_picks
from agent6.ui.acp import model, rpc, updates
from agent6.vcs.git import policy as git_policy

if TYPE_CHECKING:
    from agent6.ui.acp import session as acp_session

# A prompt of one slash word names a command or a skill; a second slash makes it a path.
_SLASH_WORD = re.compile(r"/[^\s/]*")


@dataclasses.dataclass(frozen=True, slots=True)
class Turn:
    """How one prompt's turn reaches the editor.

    v2 answers a prompt once its message is in the conversation and reports the work
    through the session's state; v1 answers when the work ends.

    Attributes:
        finish: Answers for the end of the turn's work: once, with the stop reason or the
            failed turn's error, `cancelled` after a cancel whatever the run returned.
        inserted: Says the prompt's message is in the conversation; safe to repeat.
        notify: Sends an update to the prompt's conversation.
        message_id: The id of the prompt's message.
    """

    finish: Callable[[acp_session.TurnEnd], None]
    inserted: Callable[[], None] = lambda: None
    notify: Callable[[model.Update], None] = lambda _update: None
    message_id: str = ""

    def begin(self, text: str) -> None:
        """Report a prompt whose message is in the conversation as its work begins.

        Args:
            text: The prompt's text.
        """
        self.inserted()
        if text:
            message = updates.printable(text)
            self.notify(model.Message("user", self.message_id, message, prompt=True))

    def end(self, end: acp_session.TurnEnd) -> None:
        """Report that the turn's work ended, then answer for it.

        Args:
            end: The stop reason, or the error that ended the work.
        """
        if isinstance(end, rpc.RpcError):
            self.notify(model.StateUpdate("idle", "error", end))
        else:
            self.notify(model.StateUpdate("idle", end))
        self.finish(end)


@dataclasses.dataclass(frozen=True, slots=True)
class Sent:
    """One prompt as the editor sent it.

    Attributes:
        text: The words, as `words` joined them.
        images: The image blocks, as `image_blocks` read them.
        turn: How the turn reaches the editor.
    """

    text: str
    images: tuple[operator_images.EncodedImage, ...]
    turn: Turn


class Reply(Protocol):
    """Send the reply to one request."""

    def __call__(
        self,
        req_id: object,
        *,
        result: dict[str, Any] | None = None,
        error: rpc.RpcError | None = None,
    ) -> None:
        """Send the reply to one request: its result, or its error.

        Args:
            req_id: The request the reply answers.
            result: The result of a request that succeeded.
            error: The error of one that did not.
        """
        ...


@dataclasses.dataclass
class Answer:
    """Answer one `session/prompt` as the connection's version orders it.

    v1 answers when the turn's work ends, with its stop reason or its error. v2 answers
    once the prompt's message is in the conversation, with the message's id; an error
    answers only a prompt whose message never got in. A retry that arrives before the
    answer shares it.

    Attributes:
        version: The connection's protocol version.
        session: The session the prompt came on.
        message_id: The id of the prompt's message.
        request_ids: The requests the answer goes to: the prompt's, then each retry's.
        reply: Sends the answer to one request.
        answered: Called once, as the answer goes out.
    """

    version: int
    session: acp_session.Session
    message_id: str
    request_ids: list[object]
    reply: Reply
    answered: Callable[[], object]
    _lock: threading.Lock = dataclasses.field(default_factory=threading.Lock)
    _answered: bool = False

    def inserted(self) -> None:
        """Record the prompt's message as in the conversation, and answer a v2 prompt."""
        if self.version >= 2:
            self._once(result={"messageId": self.message_id})
        else:
            self.session.messages.add(self.message_id)

    def ended(self, end: acp_session.TurnEnd) -> None:
        """Answer a v1 prompt for its turn's end, or a v2 prompt whose message never got in."""
        if isinstance(end, rpc.RpcError):
            self._once(error=end)
        elif self.version == 1:
            self._once(result={"stopReason": end})
        elif end == "cancelled":
            why = "the prompt was cancelled before its message was added"
            self._once(error=rpc.RpcError(rpc.REQUEST_CANCELLED, why))
        else:
            self.inserted()

    def join(self, request_id: object) -> bool:
        """Add a retry's request to the answer.

        Args:
            request_id: The retry's request.

        Returns:
            False when the answer already went out.
        """
        with self._lock:
            if not self._answered:
                self.request_ids.append(request_id)
            return not self._answered

    def cancel_request(self, request_id: object) -> bool:
        """Withdraw one request, leaving shared work running for the other requests.

        Args:
            request_id: The editor's request id.

        Returns:
            True only for the sole remaining request. Its turn still owes the reply.
        """
        with self._lock:
            if self._answered or request_id not in self.request_ids:
                return False
            if len(self.request_ids) == 1:
                if self.version >= 2:
                    self.session.dropped.add(self.message_id)
                # Claim cancellation before insertion can answer. Only the reader starts turns.
                self.session.cancelled = True
                return True
            self.request_ids.remove(request_id)
        self.reply(request_id, error=rpc.RpcError(rpc.REQUEST_CANCELLED, "request cancelled"))
        return False

    def _once(
        self, *, result: dict[str, Any] | None = None, error: rpc.RpcError | None = None
    ) -> None:
        with self._lock:
            if self._answered:
                return
            if self.version >= 2 and result is not None:
                self.session.messages.add(self.message_id)
            self._answered = True
        self.answered()
        for request_id in self.request_ids:
            self.reply(request_id, result=result, error=error)


def answered(
    current: acp_session.Session, turn: Turn, text: str, said: Iterable[model.Update]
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


def message_id(acp_session_id: str, key: object) -> str:
    """Return the id of a prompt's message, derived from its idempotency key when it has one.

    The same key on the same session names the same message, across restarts too, and
    the key itself is never stored.

    Args:
        acp_session_id: The session the prompt came on.
        key: The prompt's `idempotencyKey`, or None.

    Returns:
        A fresh id for a prompt without a key.

    Raises:
        RpcError: The key is not a string of 1 to 255 characters.
    """
    if key is None:
        return uuid.uuid4().hex
    if not isinstance(key, str) or not 1 <= len(key) <= 255:
        raise rpc.RpcError(
            rpc.INVALID_PARAMS, "idempotencyKey must be a string of 1 to 255 characters"
        )
    return uuid.uuid5(uuid.NAMESPACE_OID, f"agent6.acp.prompt\n{acp_session_id}\n{key}").hex


def surface(session: acp_session.Session, state_dir: pathlib.Path) -> directive.Surface:
    """Return the registry surface of the session's next prompt: its first, or a later one."""
    return "acp" if session.recorded(state_dir) else "acp start"


def _record(
    session: acp_session.Session, state_dir: pathlib.Path
) -> manifest.SessionManifest | None:
    """Return the record of the session's run; None before its first prompt, or unreadable."""
    if not session.recorded(state_dir):
        return None
    try:
        return manifest.read_manifest(session.layout(state_dir).session_dir)
    except manifest.ManifestError:
        return None


def refusal(
    session: acp_session.Session,
    text: str,
    state_dir: pathlib.Path,
    config_paths: tuple[pathlib.Path, ...],
) -> str | None:
    """Return why no execution takes the text, and what to send instead.

    Args:
        session: The session the prompt came on.
        text: The prompt, as `words` joined it.
        state_dir: The state dir of the session's repository.
        config_paths: The `--config FILE` layers in command-line order.

    Returns:
        The refusal, or None for ordinary text, a well-formed directive and an enabled skill.

    Raises:
        ConfigError: The config that enables a skill does not load.
    """
    at = surface(session, state_dir)
    names = [
        command.name
        for command in directive.commands_for(at)
        if command.name != "/background" or session.steerable
    ]
    offered = ", ".join(names)
    word = text.split(maxsplit=1)[0].lower() if text.strip() else ""
    if (problem := directive.steer_problem(text, at)) is not None:
        if any(at in c.refuses and c.name == word for c in directive.COMMANDS):
            return f"{problem}; send an instruction in plain text, or use {offered}"
        return problem  # a malformed directive's own sentence shows its form
    if not _SLASH_WORD.fullmatch(text) or word in names:
        return None
    record = _record(session, state_dir)
    preset = record.harness.ranked_preset if record is not None else ""
    try:
        cfg = layer.load_effective(session.cwd, config_paths, preset=preset).config
    except validation.RecordedChoiceError as exc:
        return f"cannot resume {session.session_id}: {exc}"
    if skills.skill_command(text, skill_tools.configured_skills(cfg)) is not None:
        return None
    return (
        f"{text} is neither a command nor an enabled skill here, so it was not sent;"
        f" use {offered}, or add words to send it as text"
    )


def start_refusal(
    session: acp_session.Session,
    text: str,
    state_dir: pathlib.Path,
    config_paths: tuple[pathlib.Path, ...],
) -> str | None:
    """Return why a prompt can start no execution, and what to send instead.

    A `/parallel` route its provider's cached listing lacks waits for a fetch, so the read
    loop never calls this.

    Args:
        session: The session the prompt came on.
        text: The prompt, as `words` joined it.
        state_dir: The state dir of the session's repository.
        config_paths: The `--config FILE` layers in command-line order.

    Returns:
        The refusal, or None for a prompt that can start one.

    Raises:
        ConfigError: The config that enables a skill does not load.
    """
    if directive.parse_background(text) is not None:
        return directive_actions.NO_FOREGROUND
    if (problem := refusal(session, text, state_dir, config_paths)) is not None:
        return problem
    segments = directive.parse_directive(text)
    if segments is None:
        return None
    record = _record(session, state_dir)
    problem = validate.directive_model_refusal(
        session.cwd,
        segments,
        config_paths,
        preset=record.harness.ranked_preset if record is not None else "",
        model=session.model or (record.recorded_driver if record is not None else ""),
    )
    if problem is not None:
        remedy = "send `/parallel 2 -- TASK`, or `/parallel TASK` for one child"
        return f"{problem.rstrip('.')}; {remedy}"
    if session.recorded(state_dir):
        return None  # the run's children start from its own commits
    cfg = layer.load_effective(session.cwd, config_paths).config
    with git_policy.use(session_setup.git_ops_policy(cfg)):
        return child_launch.parallel_message_refusal(session.cwd)


def _require_steerable(session: acp_session.Session) -> None:
    """Refuse a prompt that arrives before the session's execution has chosen its run.

    Args:
        session: The session, with an execution in flight.

    Raises:
        RpcError: The execution has not chosen its run yet.
    """
    if not session.steerable:
        raise rpc.RpcError(
            rpc.INTERNAL_ERROR, "this session's run is still starting; send the prompt again"
        )


def pick(
    session: acp_session.Session,
    state_dir: pathlib.Path,
    text: str,
    *,
    turn: Turn,
    config_paths: tuple[pathlib.Path, ...],
    choose: Callable[[str, str], None],
) -> bool:
    """Answer a typed `/model` or `/effort`, which picks as the option does; refuse a `/preset`.

    It takes every role and model that `--model` takes, also one that the option does not list.

    Args:
        session: The session the prompt came on.
        state_dir: The state dir of the session's repository.
        text: The prompt, as `words` joined it.
        turn: How the turn reaches the editor.
        config_paths: The `--config FILE` layers in command-line order.
        choose: Takes the pick, for the running execution or for the next one.

    Returns:
        True when the line was answered here; False for any other prompt.

    Raises:
        RpcError: The pick is refused, or the execution has not chosen its run yet.
    """
    typed = directive.parse_pick(text)
    if typed is None:
        return False
    name, value = typed
    if name == "preset":
        refusal = (
            "/preset is not available over ACP, which has no preset option: set agent6.preset in"
            " the config"
        )
        if session.recorded(state_dir):
            resume = f"agent6 resume {session.session_id} --preset {value or 'NAME'}"
            refusal += f", or run {resume}"
        raise rpc.RpcError(rpc.INVALID_PARAMS, refusal)
    session_dir = session.layout(state_dir).session_dir
    if session.is_running():
        _require_steerable(session)
        did, said = typed_picks.live_pick(
            session_dir, name, value, cwd=session.cwd, config_paths=config_paths, choose=choose
        )
    else:
        outcome = typed_picks.next_pick(
            name,
            value,
            choices.Picks(model=session.model, effort=session.effort or ""),
            cwd=session.cwd,
            config_paths=config_paths,
            session_dir=session_dir if session.recorded(state_dir) else None,
        )
        did, said = outcome.did, outcome.said
        if did and value:
            choose(name, value)
    if not did:
        raise rpc.RpcError(rpc.INVALID_PARAMS, said)
    answered(session, turn, text, [updates.notice(said)])
    return True


def enqueue(session_dir: pathlib.Path, sent: Sent) -> operator_input.OperatorInput:
    """Put a prompt at the tail of a run's steer queue, under its message id.

    Args:
        session_dir: The run's directory, which stores the prompt's images.
        sent: The prompt.

    Returns:
        The message as stored: the words, then a reference per image.

    Raises:
        RpcError: An image is refused, or the steer could not be written.
    """
    # Terminal verbs have no ACP meaning; only session/cancel stops the execution.
    verb = sent.text.strip().lower() in ipc_steer.STEER_VERBS | {"abort"}
    task = f"Task: {sent.text}" if verb else sent.text
    try:
        message = operator_images.accept(session_dir, task, sent.images)
    except (operator_images.ImageRefusedError, OSError) as exc:
        raise rpc.RpcError(rpc.INVALID_PARAMS, f"not sent: {exc}") from exc
    if not ipc_steer.submit_steer(
        session_dir, message.text, images=message.images, message_id=sent.turn.message_id
    ):
        raise rpc.RpcError(rpc.INTERNAL_ERROR, "could not write the steer request")
    return message


def steer(
    session: acp_session.Session,
    state_dir: pathlib.Path,
    text: str,
    *,
    turn: Turn,
    config_paths: tuple[pathlib.Path, ...] = (),
    images: tuple[operator_images.EncodedImage, ...] = (),
) -> None:
    """Deliver a prompt that arrived during the session's run as a steer.

    The prompt joins the run's steer queue, as a message typed during a run does on
    every other surface, and is in the conversation from then: the run takes it at its
    next turn boundary, or a later execution does when this one ends first.

    Args:
        session: The session the prompt came on, with an execution in flight.
        state_dir: The state dir of the session's repository.
        text: The prompt, as `words` joined it.
        turn: How the turn reaches the editor.
        config_paths: The `--config FILE` layers in command-line order.
        images: The prompt's image blocks, as `image_blocks` read them.

    Raises:
        RpcError: The execution has not chosen its run yet, no execution takes the text
            (`refusal`), an image is refused, or the steer could not be written.
        ConfigError: The config that enables a skill does not load.
    """
    if (arg := directive.parse_background(text)) is not None:
        if not session.steerable:
            raise rpc.RpcError(rpc.INVALID_PARAMS, directive_actions.NO_FOREGROUND)
        ok, said = directive_actions.background_command(session.layout(state_dir).session_dir, arg)
        if not ok:
            raise rpc.RpcError(rpc.INVALID_PARAMS, said)
        answered(session, turn, text, [updates.notice(said)])
        return
    _require_steerable(session)
    if (problem := refusal(session, text, state_dir, config_paths)) is not None:
        raise rpc.RpcError(rpc.INVALID_PARAMS, problem)
    sent = Sent(text, images, turn)
    message = enqueue(session.layout(state_dir).session_dir, sent)
    session.waiting.append(sent)
    turn.begin(message.text)


def holds(
    session: acp_session.Session,
    state_dir_for: Callable[[pathlib.Path], pathlib.Path],
    message_id: str,
) -> bool:
    """Return whether the conversation holds the message a prompt's id names.

    Args:
        session: The session the prompt came on.
        state_dir_for: The state dir for a working directory, read for a recorded run.
        message_id: The id, which a prompt with an idempotency key derives from the key.

    Returns:
        True for a message this connection added, one the run's journal records, or
        one still waiting in the run's steer queue: a retry of its prompt adds nothing.
    """
    if message_id in session.messages:
        return True
    if not session.session_id:
        return False
    saved = session.layout(state_dir_for(session.cwd))
    if any(entry.message_id == message_id for entry in ipc_steer.queued_steers(saved.session_dir)):
        return True
    needle = message_id.encode()
    try:
        slot = (saved.session_dir / ipc_steer.STEER_MESSAGE_ID_FILE).read_bytes()
    except OSError:
        slot = b""
    if slot == needle:
        return True
    try:
        with saved.logs_path.open("rb") as rows:
            # The id is 32 hex digits: a row without those bytes cannot hold it.
            hits = [row for row in rows if needle in row]
    except OSError:
        return False
    return any(_row_names(row, message_id) for row in hits)


def _row_names(row: bytes, message_id: str) -> bool:
    """Return whether a journal row records the message with this id."""
    try:
        event = json.loads(row)
    except ValueError:
        return False
    return json_shape.is_object(event) and event.get("message_id") == message_id


def _block_string(block: dict[str, object], index: int, field: str) -> str:
    """Read a required string from a prompt block.

    Args:
        block: The content block.
        index: Its position in the prompt, starting at 1.
        field: The required key.

    Returns:
        The field's text, including an empty string.

    Raises:
        RpcError: The field is missing or not a string.
    """
    value = block.get(field)
    if not isinstance(value, str):
        raise rpc.RpcError(
            rpc.INVALID_PARAMS, f"prompt content block {index} {field} must be a string"
        )
    return value


def image_blocks(params: dict[str, Any]) -> tuple[operator_images.EncodedImage, ...]:
    """Return the prompt's image blocks, in order, as the editor sent them.

    A block's `uri` is the editor's and is never opened: only the inline `data` is read.

    Args:
        params: The `session/prompt` params.

    Returns:
        Each image's declared media type and base64 data; `operator_images` checks them.

    Raises:
        RpcError: An image block lacks its `mimeType` or its `data`.
    """
    blocks = params.get("prompt")
    if not json_shape.is_array(blocks):
        return ()
    images: list[operator_images.EncodedImage] = []
    for index, b in enumerate(blocks, start=1):
        if not json_shape.is_object(b) or b.get("type") != "image":
            continue
        images.append((_block_string(b, index, "mimeType"), _block_string(b, index, "data")))
    return tuple(images)


def words(params: dict[str, Any], *, allow_empty: bool = False, strict: bool = False) -> str:
    """Join the prompt's text and resource_link blocks into the task.

    A `resource_link` renders as its uri, which the model reads through the
    ordinary tools; an image block is read by `image_blocks`.

    Args:
        params: The `session/prompt` params.
        allow_empty: The prompt carries images, so it needs no text.
        strict: Refuse a block of a type `initialize` did not offer, as v2 rules; v1
            drops one.

    Returns:
        The task text.

    Raises:
        RpcError: The blocks are malformed, carry no text, or under `strict` hold a type
            agent6 does not take.
    """
    blocks = params.get("prompt")
    if not json_shape.is_array(blocks):
        raise rpc.RpcError(rpc.INVALID_PARAMS, "prompt must be a list of content blocks")
    parts: list[str] = []
    for index, b in enumerate(blocks, start=1):
        if not json_shape.is_object(b):
            raise rpc.RpcError(
                rpc.INVALID_PARAMS, f"prompt content block {index} must be an object"
            )
        if b.get("type") == "text":
            text = _block_string(b, index, "text")
            if text:
                parts.append(text)
        elif b.get("type") == "resource_link":
            uri = _block_string(b, index, "uri")
            if uri:
                parts.append(f"Attached: {uri}")
        elif strict and b.get("type") != "image":
            raise rpc.RpcError(
                rpc.INVALID_PARAMS,
                f"prompt content block {index} is {b.get('type')!r};"
                " agent6 takes text, resource_link and image blocks",
            )
    text = "\n\n".join(parts).strip()
    if not text and not allow_empty:
        raise rpc.RpcError(rpc.INVALID_PARAMS, "the prompt carried no text")
    return text

# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""Parse the steer directives the harness and the composers share.

    /parallel [SPEC --] TASK [/parallel [SPEC --] TASK]...
    /pin <instruction that must survive context compaction>
    /compact [focus text for the summary]
    /background
    /clear
    /review [REF | A..B | A...B]

A message is a directive only when it starts with the exact token.
A whitespace-delimited `/parallel` token starts each segment.
A segment's spec lists counts, roles or `provider/model` entries separated by commas.
An `EFFORT:` prefix applies to one role or route.
A whitespace-delimited `--` token ends it.
Without `--`, the whole segment is task text for one default child.
Without `--`, a segment that starts with a number is refused: it could be a count or the task.
Task text keeps its internal whitespace and newlines, including later `--` tokens.
Its one agent6 import is `task_text`, which has none: a leaf both layers sit above.
"""

from __future__ import annotations

import dataclasses
import math
import re
import shlex
from collections.abc import Sequence
from typing import Literal

from agent6 import task_text

# A whitespace-delimited `/parallel` token; not MULTILINE, so the anchors are the whole string's.
_SEPARATOR = re.compile(r"(?:\A|(?<=\s))/parallel(?=\s|\Z)", re.IGNORECASE)
_SPEC_SEPARATOR = re.compile(r"(?:\A|(?<=\s))--(?=\s|\Z)")


class DirectiveError(ValueError):
    """A directive or spec is malformed: a bare token, a missing task, a bad child count."""


class LeadingNumberError(DirectiveError):
    """A `/parallel` segment starts with a number and has no `--`."""


METRIC_SYNTAX = 'maximize|minimize ["capture pattern"] [target NUMBER] -- command'
METRIC_POLICY = (
    "The metric can refuse a finish up to three times while more than a quarter of the budget "
    "remains. A plateau can end the run. Once the best score reaches or passes the target, "
    "the metric allows a finish or a plateau stop at any budget."
)
_METRIC_TOKEN = re.compile(r"\A\s*/metric(?=\s|\Z)", re.IGNORECASE)


@dataclasses.dataclass(frozen=True, slots=True)
class MetricSpec:
    """The operator's score direction, capture pattern, jailed argv and optional target."""

    goal: Literal["maximize", "minimize"]
    pattern: str | None
    command: tuple[str, ...]
    target: float | None = None

    def text(self) -> str:
        """Return the spec as input the operator can reuse."""
        pattern = (self.pattern,) if self.pattern is not None else ()
        target = ("target", str(self.target).removesuffix(".0")) if self.target is not None else ()
        return shlex.join((self.goal, *pattern, *target, "--", *self.command))


# What a line picks for the session: each word is the name of a flag and of a picker. A pick waits
# for the next model call, so a `/now` before the word has no call to cut.
_PICK_TOKEN = re.compile(r"\A\s*(?:/now\s+)?/(effort|model|preset)(?=\s|\Z)", re.IGNORECASE)


def parse_pick(text: str) -> tuple[str, str] | None:
    """Return what a `/model`, `/effort` or `/preset` line picks, with or without `/now`.

    Args:
        text: The line.

    Returns:
        `model`, `effort` or `preset`, then the value as typed, empty to show the present one;
        None for any other line.
    """
    match = _PICK_TOKEN.match(text)
    return (match[1].lower(), text[match.end() :].strip()) if match else None


def parse_metric(text: str) -> str | None:
    """Return the text after a leading `/metric`, empty to show the current metric."""
    match = _METRIC_TOKEN.match(text)
    return text[match.end() :].strip() if match else None


def parse_metric_spec(text: str) -> MetricSpec:
    """Parse a metric flag or directive as argv, without shell evaluation.

    Args:
        text: The spec after `--metric` or `/metric`.

    Returns:
        The operator's metric.

    Raises:
        DirectiveError: The spec, capture pattern or argv is invalid.
    """
    if "\r" in text:
        raise DirectiveError("metric commands cannot contain a carriage return")
    try:
        text.encode("utf-8")
    except UnicodeEncodeError as exc:
        raise DirectiveError("the metric must be UTF-8 text") from exc
    refusal = f"metric expects: {METRIC_SYNTAX}"
    parts = text.strip().split(maxsplit=1)
    if len(parts) != 2 or parts[0] not in ("maximize", "minimize"):
        raise DirectiveError(refusal)
    goal, rest = parts
    try:
        args = shlex.split(rest)
    except ValueError as exc:
        raise DirectiveError(f"{refusal} ({exc})") from exc
    pattern = None
    if rest.startswith(("'", '"')):
        pattern = args.pop(0)
        try:
            groups = re.compile(pattern).groups
        except (re.error, OverflowError, RecursionError, ValueError) as exc:
            raise DirectiveError(f"invalid metric pattern: {exc}") from exc
        if not groups:
            raise DirectiveError("metric pattern needs a capture group for the score")
    target = None
    if args[:1] == ["target"]:
        try:
            target = float(args[1])
        except (IndexError, ValueError) as exc:
            raise DirectiveError("metric target must be a finite number") from exc
        if not math.isfinite(target):
            raise DirectiveError("metric target must be a finite number")
        args = args[2:]
    if len(args) < 2 or args[0] != "--" or any(not a.strip() or "\x00" in a for a in args[1:]):
        raise DirectiveError(refusal)
    return MetricSpec(
        "maximize" if goal == "maximize" else "minimize", pattern, tuple(args[1:]), target
    )


@dataclasses.dataclass(frozen=True, slots=True)
class Segment:
    """One parsed `/parallel` task.

    Attributes:
        spec: The child spec; "" is one default child.
        task: The task text, internal whitespace and newlines preserved.
        node_id: The listed task the model handed off, None for a text brief.
    """

    spec: str
    task: str
    node_id: str | None = None


MAX_CHILDREN_PER_REQUEST = 1024


def counted_selectors(
    entries: Sequence[str], *, default: str, prior: int = 0, more: bool = False
) -> list[tuple[str, int]]:
    """Count one roster without building a list of its children.

    Args:
        entries: The individual counts or selectors, in roster order.
        default: The selector a count repeats.
        prior: Children counted in earlier segments of this request.
        more: Another segment follows this roster.

    Returns:
        One (selector, count) per nonblank entry.

    Raises:
        DirectiveError: A count is invalid or the roster exceeds the limit.
    """
    counted: list[tuple[str, int]] = []
    limit = MAX_CHILDREN_PER_REQUEST
    total = prior
    for index, entry in enumerate(entries, 1):
        selector = entry.strip()
        if not selector:
            continue
        count = 1
        if selector.isdecimal():
            try:
                count = int(selector)
            except ValueError as exc:
                raise DirectiveError(
                    f"parallel child count is too long; request 1 to {limit}"
                ) from exc
            if not count:
                raise DirectiveError("parallel child count must be >= 1")
            selector = default
        total += count
        if total > limit:
            qualifier = "at least " if more or index < len(entries) else ""
            raise DirectiveError(
                f"parallel request includes {qualifier}{total} children."
                f" The limit is {limit} children per request."
            )
        counted.append((selector, count))
    return counted


def split_selector(text: str) -> tuple[str | None, str]:
    """Split an optional effort from a child selector, keeping colons in model ids.

    Args:
        text: One selector or completion fragment.

    Returns:
        The effort word or None, and the role or route, both unvalidated.
    """
    if ":" not in text.partition("/")[0]:
        return None, text
    effort, _, selector = text.partition(":")
    return effort, selector


def parse_specs(specs: Sequence[str]) -> list[list[str | None]]:
    """Count the entire submission before expanding any segment.

    Args:
        specs: Each segment's comma-separated counts and selectors.

    Returns:
        The selectors per segment, with None for the worker's own settings.

    Raises:
        DirectiveError: An invalid count, an empty list or an oversized submission.
    """
    groups: list[list[tuple[str, int]]] = []
    total = 0
    for index, spec in enumerate(specs, 1):
        entries = spec.split(",") if spec.strip() else ["1"]
        counted = counted_selectors(entries, default="", prior=total, more=index < len(specs))
        if not counted:
            raise DirectiveError(f"parallel spec {spec!r} names no models")
        groups.append(counted)
        total += sum(count for _, count in counted)
    return [
        [selector or None for selector, count in group for _ in range(count)] for group in groups
    ]


def parse_spec(spec: str) -> list[str | None]:
    """Return one task's selectors, with one worker for the empty spec."""
    return parse_specs([spec])[0]


# A leading `/pin` token; everything after it is one pinned instruction.
_PIN_TOKEN = re.compile(r"\A\s*/pin(?=\s|\Z)", re.IGNORECASE)


def parse_pin(text: str) -> str | None:
    """Parse a `/pin` steer.

    Args:
        text: The steer text.

    Returns:
        The instruction, or None when the text is not a pin directive.

    Raises:
        DirectiveError: The `/pin` is bare.
    """
    m = _PIN_TOKEN.match(text)
    if m is None:
        return None
    instruction = text[m.end() :].strip()
    if not instruction:
        raise DirectiveError("pin needs an instruction: /pin <text that must survive compaction>")
    return instruction


# The composers and the pause menu turn these commands into markers.
_BACKGROUND_TOKEN = re.compile(r"\A\s*/background(?=\s|\Z)", re.IGNORECASE)
_CLEAR_TOKEN = re.compile(r"\A\s*/clear(?=\s|\Z)", re.IGNORECASE)
_COMPACT_TOKEN = re.compile(r"\A\s*/compact(?=\s|\Z)", re.IGNORECASE)


def parse_background(text: str) -> str | None:
    """Return the suffix of `/background` for the composer to refuse, or None for other text."""
    match = _BACKGROUND_TOKEN.match(text)
    return text[match.end() :].strip() if match else None


def parse_clear(text: str) -> str | None:
    """Return the suffix for the composer to refuse, empty for a bare clear, else None."""
    match = _CLEAR_TOKEN.match(text)
    return text[match.end() :].strip() if match else None


def parse_compact(text: str) -> str | None:
    """Return the focus a `/compact` message carries ("" when bare), or None when it is not one."""
    m = _COMPACT_TOKEN.match(text)
    if m is None:
        return None
    return text[m.end() :].strip()


# A question asked beside the run, never steer text.
_BTW_TOKEN = re.compile(r"\A\s*/btw(?=\s|\Z)", re.IGNORECASE)


def parse_btw(text: str) -> str | None:
    """Return the question a `/btw` message carries ("" when bare), or None when it is not one."""
    m = _BTW_TOKEN.match(text)
    if m is None:
        return None
    return text[m.end() :].strip()


# A task queued into the run's graph, never steer text.
_TASK_TOKEN = re.compile(r"\A\s*/task(?=\s|\Z)", re.IGNORECASE)


def parse_task(text: str) -> str | None:
    """Return the task a `/task` message carries ("" when bare), or None when it is not one."""
    m = _TASK_TOKEN.match(text)
    if m is None:
        return None
    return text[m.end() :].strip()


_REVIEW_TOKEN = re.compile(r"\A\s*/review(?=\s|\Z)", re.IGNORECASE)


def parse_review(text: str) -> str | None:
    """Return a review's target, empty for the working tree, or None for ordinary text.

    Args:
        text: The operator's message.

    Returns:
        The target as typed, without surrounding whitespace.

    Raises:
        DirectiveError: The message has flags, several targets or a malformed range.
    """
    match = _REVIEW_TOKEN.match(text)
    if match is None:
        return None
    target = text[match.end() :].strip()
    if (
        any(char.isspace() for char in target)
        or any(part.startswith("-") for part in re.split(r"\.\.\.?", target))
        or "...." in target
        or target.count("..") > 1
    ):
        raise DirectiveError("/review accepts one ref or A..B or A...B, with no flags")
    return target


# The run's standing goal, set by the operator alone; never steer text.
_STANDING_TOKEN = re.compile(r"\A\s*/standing(?=\s|\Z)", re.IGNORECASE)


def parse_standing(text: str) -> str | None:
    """Return the goal a `/standing` message carries ("" when bare), or None when it is not one."""
    m = _STANDING_TOKEN.match(text)
    if m is None:
        return None
    return text[m.end() :].strip()


# A task the operator retires, named by the id every task tree leads with.
_RETIRE_TOKEN = re.compile(r"\A\s*/retire(?=\s|\Z)", re.IGNORECASE)


def parse_retire(text: str) -> str | None:
    """Return the task id a `/retire` message names ("" when bare), or None when it is not one."""
    m = _RETIRE_TOKEN.match(text)
    if m is None:
        return None
    return text[m.end() :].strip()


_STOP_TOKEN = re.compile(r"\A\s*/stop\s+", re.IGNORECASE)


def parse_stop(text: str) -> str | None:
    """Return the entire nonempty remainder of `/stop`, leaving a bare stop to the surface."""
    match = _STOP_TOKEN.match(text)
    return (text[match.end() :].strip() or None) if match else None


# The urgency the CLI spells `steer --now`; parsed by the composers, carried by the request marker.
_NOW_TOKEN = re.compile(r"\A\s*/now(?=\s|\Z)", re.IGNORECASE)


def parse_now(text: str) -> str | None:
    """Return the steer a `/now` message carries ("" when bare), or None when it is not one."""
    m = _NOW_TOKEN.match(text)
    if m is None:
        return None
    return text[m.end() :].strip()


def stray_directive(text: str) -> str | None:
    """Return the first directive token sitting somewhere other than the start, or None.

    A token further in travels to the model as ordinary text; naming it tells a
    mistyped command from a sentence that mentions one.

    Args:
        text: The steer text.

    Returns:
        The registry name, such as `/pin`, of a token in any letter case; None without one.
    """
    m = _STRAY.search(text)
    return m.group(1).lower() if m is not None else None


def steer_problem(text: str, surface: Surface = "start", mode: str = "") -> str | None:
    """Explain why the text cannot start an execution from the surface.

    A malformed directive or a command the surface refuses: an execution spent on a
    directive the loop can only decline reads as a silent finish.

    Args:
        text: The task or steer.
        surface: Where the text was sent; `next` for any `agent6 resume --steer`.
        mode: The mode of the session that goes on with it; "" for a first task, which is text in a
            plan and an ask.

    Returns:
        The refusal, or None for ordinary text and a well-formed directive.
    """
    if (pick := parse_pick(text)) is not None:
        # A front-end that takes one acts on it before the text becomes a task or a steer.
        return f"/{pick[0]} is not an instruction: pass --{pick[0]} instead"
    # Any letter case, as the parsers above read each command.
    word = next(iter(text.split(maxsplit=1)), "").lower()
    if any(c.name == word and surface in c.refuses for c in COMMANDS):
        return f"{word} is a composer command, not an instruction"
    bare_task = "/task needs the work: /task <text>" if parse_task(text) == "" else ""
    if refusal := no_children(text, mode) or bare_task:
        return refusal
    try:
        parse_pin(text)
        parse_directive(text)
        parse_review(text)
    except LeadingNumberError as exc:
        # Where `/parallel` is text, no form that the refusal gives starts a child.
        return str(exc) if surface in _PARALLEL_ACTS else None
    except DirectiveError as exc:
        return str(exc)
    return None


def is_parallel(text: str) -> bool:
    """Return whether a line starts with `/parallel`, whatever follows."""
    return _SEPARATOR.match(text.lstrip()) is not None


def parse_directive(text: str) -> list[Segment] | None:
    """Split a `/parallel` message into its task segments.

    Args:
        text: The steer text.

    Returns:
        One segment per `/parallel` token, or None when the text is not a directive.

    Raises:
        DirectiveError: A segment has no task, a bare separator, or a number first and no
            separator; the parse is all or nothing.
    """
    body = text.lstrip()
    matches = list(_SEPARATOR.finditer(body))
    if not matches or matches[0].start() != 0:
        return None
    segments: list[Segment] = []
    for i, m in enumerate(matches):
        end = matches[i + 1].start() if i + 1 < len(matches) else len(body)
        segments.append(_parse_segment(body[m.end() : end]))
    return segments


def _parse_segment(raw: str) -> Segment:
    """Parse one segment's spec and task.

    Args:
        raw: The segment's text after its `/parallel` token.

    Returns:
        The segment.

    Raises:
        DirectiveError: The segment has no task or a bare separator.
        LeadingNumberError: The segment starts with a number and has no separator.
    """
    body = raw.strip()
    if not body:
        raise DirectiveError(
            "/parallel needs a task, e.g. `/parallel fix the bug` or `/parallel 2 -- fix the bug`"
        )
    separator = _SPEC_SEPARATOR.search(body)
    if separator is None:
        spec, *rest = body.split(maxsplit=1)
        if not spec.isdecimal():
            return Segment(spec="", task=body)
        if rest:
            raise LeadingNumberError(_number_refusal(spec, rest[0]))
        task = ""
    else:
        spec = body[: separator.start()].strip()
        task = body[separator.end() :].strip()
    if not spec:
        raise DirectiveError("/parallel needs a spec before --, e.g. `/parallel 2 -- fix the bug`")
    if not task:
        raise DirectiveError(
            f"/parallel {spec} needs a task after --, e.g. `/parallel {spec} -- fix the bug`"
        )
    return Segment(spec=spec, task=task)


def _number_refusal(number: str, task: str) -> str:
    """Return the refusal of a segment that starts with a number and has no `--`.

    Args:
        number: The segment's first word.
        task: The text after it.

    Returns:
        The refusal, with the form that reads the number as a count and the form that reads it
        as task text; the first is left out for a number a spec refuses as a count.
    """
    quote = task_text.clip_title(task.splitlines()[0].rstrip(), 60)
    try:
        ((_, count),) = counted_selectors([number], default="")
    except DirectiveError:
        counted = ""
    else:
        children = "one child" if count == 1 else f"{count} children"
        counted = f'`/parallel {number} -- {quote}` starts {children} on "{quote}"; '
    return (
        f"/parallel needs `--` after a number: {counted}"
        f'`/parallel 1 -- {number} {quote}` starts one child on "{number} {quote}".'
    )


CommandKind = Literal[
    "starts a session", "starts children", "sets state", "controls the run", "opens a view"
]
# `parent`: a steer sent by a parent to a child, always text. `child`: the task in its launch file.
Surface = Literal[
    "start",
    "plan/ask",
    "pause",
    "steer",
    "resume",
    "script",
    "acp start",
    "acp",
    "parent",
    "child",
    "run -i",
    "ask -i",
    "next",
]


# `models` completes each item of a `/parallel` spec; every other kind is one word.
Completes = Literal["", "efforts", "models", "presets", "running", "selectors"]


@dataclasses.dataclass(frozen=True, slots=True)
class SlashCommand:
    """Describe one slash command without importing its handler.

    Attributes:
        usage: The command word and its arguments.
        help: One line for the operator.
        kind: What the command does.
        accepts: Where a well-formed command acts rather than travelling as text.
        handler: The dotted path of a function that carries out the command.
        refuses: Where a task or steer explicitly refuses this command word.
        completes: What to offer after the command word.
    """

    usage: str
    help: str
    kind: CommandKind
    accepts: frozenset[Surface]
    handler: str
    refuses: frozenset[Surface] = frozenset()
    completes: Completes = ""

    @property
    def name(self) -> str:
        """Return the word a menu completes."""
        return self.usage.partition(" ")[0]


def _at(*surfaces: Surface) -> frozenset[Surface]:
    return frozenset(surfaces)


_LIVE = _at("pause", "steer", "script")
_STEER = _LIVE | _at("acp", "resume", "next", "ask -i")
_VIEW = _at("pause", "steer", "resume")
_FIRST = _at("start", "plan/ask", "acp start", "child")
_TASK_REFUSAL = _FIRST | _at("acp", "next", "ask -i")

_LIVE_ONLY = _TASK_REFUSAL | _at("resume")
_VIEW_ONLY = _TASK_REFUSAL | _at("script")

# Where a message starts an execution, which takes the picks.
_NEXT = _at("start", "plan/ask", "resume", "next", "ask -i")
_PICK = _LIVE | _NEXT | _at("run -i", "acp start", "acp")

# Registry order is the completion order for a bare slash.
COMMANDS: tuple[SlashCommand, ...] = (
    SlashCommand(
        "/status",
        "run status: tasks, tools, cost, context, preset",
        "opens a view",
        _at("pause"),
        "agent6.ui.cli.steer_menu._print_status",
    ),
    SlashCommand(
        "/tasks",
        "the task graph with statuses",
        "opens a view",
        _at("pause"),
        "agent6.ui.cli.steer_menu._print_tasks",
    ),
    SlashCommand(
        "/pin <text>",
        "pin an instruction that survives compaction: /pin <text>",
        "sets state",
        _STEER,
        "agent6.harness.operator_bridge.Steering.pin",
        _FIRST,
    ),
    SlashCommand(
        "/answer <question-id> <text>...",
        "answer a question (pause menu: /answer lists questions, /answer ID asks one)",
        "sets state",
        _at("pause", "acp"),
        "agent6.ui.acp.review._answer_reply",
        _at("acp start"),
    ),
    SlashCommand(
        "/background",
        "move the running command to the background",
        "controls the run",
        _LIVE | _at("acp"),
        "agent6.ui.directive_actions.background_command",
        _LIVE_ONLY - _at("acp") | _at("run -i"),
    ),
    SlashCommand(
        "/compact [focus]",
        "compact the context now; /compact <focus> steers the summary",
        "controls the run",
        _LIVE,
        "agent6.ui.directive_actions._compact",
        _LIVE_ONLY,
    ),
    SlashCommand(
        "/clear",
        "drop the conversation, keep the session (tasks, files, memory). "
        "A new session starts empty",
        "controls the run",
        _LIVE,
        "agent6.ui.directive_actions._clear",
        _LIVE_ONLY,
    ),
    SlashCommand(
        "/parallel [SPEC --] TASK",
        "dispatch children: /parallel [SPEC --] TASK (SPEC: count or comma-separated"
        " [EFFORT:]role or [EFFORT:]provider/model; repeat to queue more)",
        "starts children",
        _STEER - _at("ask -i") | _at("start", "acp start", "run -i"),
        "agent6.harness.operator_bridge.Steering.directive",
        completes="models",
    ),
    SlashCommand(
        "/restate",
        "restate the conversation since your last message (local, no model call)",
        "opens a view",
        _VIEW,
        "agent6.viewmodel.transcript.restate",
        _VIEW_ONLY,
    ),
    SlashCommand(
        "/review [TARGET]",
        "review changes in this session: /review [TARGET] (a ref or A..B or A...B)",
        "starts a session",
        _STEER | _at("start", "plan/ask", "acp start", "child"),
        "agent6.app.review.directive.build",
    ),
    SlashCommand(
        "/undo",
        "fork back to before your last message (the text returns to edit and resend)",
        "starts a session",
        _VIEW | _at("run -i", "next", "ask -i"),
        "agent6.app.undo.undo_fork",
        _FIRST - _at("acp start") | _at("script"),
    ),
    SlashCommand(
        "/btw <question>",
        "ask a question beside the run: /btw <question> (answers inline, later)",
        "starts a session",
        _LIVE,
        "agent6.ui.btw.open_btw",
        _LIVE_ONLY,
    ),
    SlashCommand(
        "/task <text>",
        "queue work into the task graph: /task <text> (worked when the queue drains)",
        "sets state",
        _LIVE | _at("resume", "next"),
        "agent6.ui.directive_actions._task",
        _TASK_REFUSAL - _at("next"),
    ),
    SlashCommand(
        "/metric [off | SPEC]",
        "show, set, or turn off the run metric",
        "sets state",
        _LIVE,
        "agent6.ui.directive_actions._metric",
        _LIVE_ONLY,
    ),
    SlashCommand(
        "/model [SELECTOR]",
        "show or set the session's model: a role or provider/model",
        "sets state",
        _PICK,
        "agent6.ui.typed_picks.live_pick",
        _at("child"),
        completes="selectors",
    ),
    SlashCommand(
        "/effort [LEVEL]",
        "show or set the session's reasoning effort",
        "sets state",
        _PICK,
        "agent6.ui.typed_picks.live_pick",
        _at("child"),
        completes="efforts",
    ),
    SlashCommand(
        "/preset [NAME]",
        "show or set the preset of the next start",
        "sets state",
        _NEXT,
        "agent6.ui.typed_picks.live_pick",
        _PICK - _NEXT | _at("child"),
        completes="presets",
    ),
    SlashCommand(
        "/standing <text>",
        "set the goal the run returns to when the queue drains: /standing <text>",
        "sets state",
        _LIVE,
        "agent6.ui.directive_actions._standing",
        _LIVE_ONLY,
    ),
    SlashCommand(
        "/retire <task id>",
        "drop a task from the graph: /retire <task id>, the number the task tree shows",
        "sets state",
        _LIVE,
        "agent6.ui.directive_actions._retire",
        _LIVE_ONLY,
    ),
    SlashCommand(
        "/now <text>",
        "interrupt the model call or, if harness.command_checkin_s > 0, background run_command",
        "controls the run",
        _LIVE,
        "agent6.ui.directive_actions.submit_composer_line",
        _LIVE_ONLY,
    ),
    SlashCommand(
        "/continue",
        "resume the run unchanged (same as Enter)",
        "controls the run",
        _at("pause", "run -i"),
        "agent6.ui.cli.steer_menu._answer_line",
    ),
    SlashCommand(
        "/stop [ID]",
        "stop the run now, as `agent6 stop` does (resumable); with ID, one running or queued"
        " child session or background command (bgN)",
        "controls the run",
        _LIVE | _at("run -i"),
        "agent6.app.stop.stop_session",
        _LIVE_ONLY,
        completes="running",
    ),
    SlashCommand(
        "/shells",
        "background commands this run started, and how they ended",
        "opens a view",
        _VIEW,
        "agent6.ui.cli.steer_menu._print_shells",
        _VIEW_ONLY,
    ),
    SlashCommand(
        "/<skill> [args]",
        "use an enabled skill as the instruction",
        "sets state",
        _STEER,
        "agent6.harness.operator_bridge.Steering.skill",
    ),
    SlashCommand(
        "/exit",
        "stop the session and leave the prompt",
        "controls the run",
        _at("pause", "run -i", "ask -i", "next"),
        "agent6.ui.cli.session_prompt.end_of_session_prompt",
    ),
    SlashCommand(
        "/detach",
        "keep the run going in the background",
        "controls the run",
        _at("pause"),
        "agent6.ui.cli.steer_menu._answer_line",
    ),
    SlashCommand(
        "/help",
        "list the commands at this prompt",
        "opens a view",
        _at("pause", "run -i", "start", "plan/ask", "steer", "resume"),
        "agent6.ui.cli.steer_menu._print_help",
    ),
    SlashCommand(
        "/cost",
        "print the token and cost summary",
        "opens a view",
        _at("run -i", "ask -i"),
        "agent6.budget_summary.format_summary",
    ),
    SlashCommand(
        "/diff",
        "show the diff from the base commit to the run branch tip",
        "opens a view",
        _at("run -i"),
        "agent6.ui.cli.repl.repl_run_diff",
    ),
    SlashCommand(
        "/watch",
        "show the last 20 audit events from this run",
        "opens a view",
        _at("run -i"),
        "agent6.ui.cli.repl.repl_show_recent_events",
    ),
    SlashCommand(
        "/mcp",
        "list the MCP servers and tools in this run",
        "opens a view",
        _at("run -i"),
        "agent6.ui.cli.repl.repl_list_mcp",
    ),
    SlashCommand(
        "/init",
        "run the setup wizard in the current directory",
        "sets state",
        _at("run -i"),
        "agent6.ui.cli.repl.repl_run_init",
    ),
    SlashCommand(
        "/quit",
        "stop at this prompt",
        "controls the run",
        _at("run -i", "ask -i"),
        "agent6.ui.cli.repl.build_repl_hook",
    ),
    SlashCommand(
        "/reset",
        "start a new session with the next question",
        "sets state",
        _at("ask -i"),
        "agent6.ui.cli.session_prompt.ask_prompt",
    ),
    SlashCommand(
        "/receipt",
        "inspect recorded testing, review and reversal evidence",
        "opens a view",
        _at("acp"),
        "agent6.ui.acp.review._read_only_reply",
        _at("acp start"),
    ),
    SlashCommand(
        "/findings [--all]",
        "list this run's open review findings",
        "opens a view",
        _at("acp"),
        "agent6.ui.acp.review._read_only_reply",
        _at("acp start"),
    ),
    SlashCommand(
        "/fix <finding-id>... --resume | --all --resume",
        "resume an idle session to reproduce stored findings; leaves them open",
        "starts a session",
        _at("acp"),
        "agent6.ui.acp.review.handle_command",
        _at("acp start"),
    ),
    SlashCommand(
        "/resolve <finding-id> --as <disposition> --reason <text> [--duplicate-of <id>]",
        "resolve a finding with the operator's disposition and reason",
        "sets state",
        _at("acp"),
        "agent6.ui.acp.review.handle_command",
        _at("acp start"),
    ),
    SlashCommand(
        "/reopen <finding-id> --reason <text>",
        "reopen a finding with a reason",
        "sets state",
        _at("acp"),
        "agent6.ui.acp.review.handle_command",
        _at("acp start"),
    ),
)


def commands_for(surface: Surface) -> tuple[SlashCommand, ...]:
    """Return the built-ins for a surface. Installed skills supply their own names and help."""
    return tuple(c for c in COMMANDS if surface in c.accepts and c.name != "/<skill>")


VIEW_COMMANDS = frozenset(
    c.name for c in COMMANDS if "script" in c.refuses and c.kind != "sets state"
)
_PARALLEL_ACTS = next(c.accepts for c in COMMANDS if c.name == "/parallel")

# A directive token inside a line; `/parallel` is excluded, since a later one separates tasks.
_STRAY = re.compile(
    r"(?<=\s)("
    + "|".join(re.escape(c.name) for c in commands_for("steer") if c.name != "/parallel")
    + r")(?=\s|\Z)",
    re.IGNORECASE,
)


def _a_session(mode: str) -> str:
    """Return the start of a sentence on every session of a mode."""
    return f"{'an' if mode[:1] in 'aeiou' else 'a'} {mode} session"


def no_metric(mode: str) -> str:
    """Return why a session of a mode that measures nothing refuses `/metric`."""
    return f"{_a_session(mode)} has no metric"


def no_children(text: str, mode: str) -> str:
    """Return why a plan or an ask refuses a `/parallel` line of any form.

    Args:
        text: The line.
        mode: The mode of the session that takes it.

    Returns:
        The refusal; "" for any other line and any other mode.
    """
    if mode not in ("ask", "plan") or not is_parallel(text):
        return ""
    return f'{_a_session(mode)} starts no children; agent6 run "/parallel TASK" starts them'

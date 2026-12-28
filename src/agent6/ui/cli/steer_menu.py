# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""The pause menu of a foreground CLI run: Ctrl-C, then decide.

Line input comes from `menu_input` where termios can own the line: editing,
history recall seeded from the session journal, and a Tab preview of the slash
commands; elsewhere the plain one-line prompt. A command fires only when it is
the whole line, typed in full. A line with text after its word is answered here when its
word is `/compact`, `/clear`, `/model`, `/effort`, `/preset`, `/btw` or a skill; `/pin`, `/parallel`
and `/review` travel with their word lowercased; any other line goes to the run verbatim as the
steering instruction, so no quoting is needed. Info commands print and re-prompt.
"""

from __future__ import annotations

import dataclasses
import pathlib
from collections.abc import Callable

from agent6 import directive, grammar, terminal
from agent6.config import layer
from agent6.graph import order
from agent6.models import choices
from agent6.sessions import ipc, ipc_questions, ipc_steer, layout, manifest, shells
from agent6.tools import schema, skill_tools
from agent6.ui import directive_actions, directive_completion
from agent6.ui.cli import menu_input
from agent6.viewmodel import format, tail, transcript
from agent6.viewmodel.session import records as state_types
from agent6.viewmodel.session import state as session_state
from agent6.viewmodel.session import status as session_status
from agent6.viewmodel.session import view as state_view

PROMPT = "[agent6] paused: Enter=continue · type to steer · /help: "
# What the pause of a command says once an urgent instruction waits in the steer slot.
STEER_MOVES_COMMAND = "[agent6] your steer moves the running command to the background"

MENU_COMMANDS = {c.name: c.help for c in directive.commands_for("pause")}
# `/now` takes an argument, and its bare word stays available to a skill. The menu does not offer
# `/preset`, which applies at a start, but answers it.
BARE_MENU_COMMANDS = MENU_COMMANDS.keys() - {"/now"} | {"/preset"}


def _offered(session_dir: pathlib.Path, btw_runner: BtwRunner | None) -> dict[str, str]:
    """Return only commands this session can accept."""
    offered = MENU_COMMANDS.copy()
    if btw_runner is None:
        offered.pop("/btw", None)
    if ipc.context_refusal(session_dir, "clear"):
        offered.pop("/clear")
        offered.pop("/compact")
    return offered


def menu_choices(
    config_paths: tuple[pathlib.Path, ...] = (),
) -> tuple[dict[str, tuple[str, str]], tuple[str, ...]]:
    """Load skills and `/parallel` selectors from the same effective config.

    A built-in command wins a name collision. A broken config or store degrades to
    no skill commands, loudly.

    Args:
        config_paths: The invocation's `--config`.

    Returns:
        The skill commands with descriptions and text, then the roles and routes.
    """
    models: tuple[str, ...] = ()
    try:
        effective = layer.load_effective(pathlib.Path.cwd(), config_paths)
        models = tuple(choices.selector_choices(effective.config))
        resolved = skill_tools.configured_skills(effective.config)
    except Exception as exc:  # the pause prompt survives any config error
        print(f"[agent6] skill commands unavailable: {exc}")
        return {}, models
    return {
        f"/{s.name}": (s.description, s.text)
        for s in (*resolved.enabled, *resolved.always)
        if f"/{s.name}" not in BARE_MENU_COMMANDS
    }, models


@dataclasses.dataclass(slots=True)
class _Recall:
    """The pause prompt's history, seeded once per session from its journal, then grown."""

    lines: list[str] = dataclasses.field(default_factory=list)
    seeded_from: str | None = None

    def seed(self, session_dir: pathlib.Path) -> None:
        """Seed the task and every steer, once; reseeding would drop the lines accepted since."""
        if self.seeded_from == str(session_dir):
            return
        self.seeded_from = str(session_dir)
        recorded = transcript.operator_inputs(
            tail.tail_events(session_dir / layout.LOGS_NAME, follow=False)
        )
        self.lines[:] = [menu_input.message_text(text) for text in recorded]


_RECALL = _Recall()


def _fold(session_dir: pathlib.Path) -> state_types.SessionState:
    """Return the session's state, folded from its log."""
    return session_state.fold_session(
        tail.tail_events(session_dir / layout.LOGS_NAME, follow=False)
    )


def _print_status(session_dir: pathlib.Path, config_paths: tuple[pathlib.Path, ...]) -> None:
    """Print the run's status line: tasks, tools, cost, context and preset."""
    s = _fold(session_dir)
    # The dir's probes too: a gone worker reads as running from the fold alone.
    label = format.status_label(
        *session_status.status_for_session_dir(session_dir, state_view.status_facts(s))
    )
    done = sum(1 for t in s.tasks if t.status in order.DONE_STATUSES)
    tasks = f"{done}/{len(s.tasks)}" if s.tasks else "—"
    call = s.last_model_call
    model = f"{call.actor}/{call.model}" if call else "—"
    b = s.budget
    cost = session_status.usage_cell(
        b.usd_so_far,
        partial=b.session.usd_partial,
        plan_observed_points=b.session.plan_observed_points,
        plan_used_percent=b.account.used_percent if b.account else 0.0,
    )
    ctx = ""
    if call is not None and call.context_tokens > 0:
        fill = state_view.context_fill(s, config_paths)
        pct = f" ({fill}%)" if fill is not None else ""
        ctx = f" · ctx {call.context_tokens:,} tok{pct}"
    if s.compact_elided:
        ctx += f" · elided {s.compact_elided} ({s.compact_gists_live} gists)"
    if s.pins:
        ctx += f" · pins {len(s.pins)}"
    preset, fallback_task, fallback_continued = "", "", ""
    try:
        saved = manifest.read_manifest(session_dir)
        preset, fallback_task = saved.harness.preset, saved.user_task
        fallback_continued = saved.continued_task
    except manifest.ManifestError:
        pass
    prof = f" · preset {preset}" if preset else ""
    calls = grammar.plural(len(s.tool_calls), "tool")
    print(f"[agent6] {label} · tasks {tasks} · {calls} · cost {cost}{ctx}{prof}")
    lead = f"         model {model} · task: "
    task = s.task_label.fallback(fallback_task, fallback_continued).line(max_chars=80)
    print(lead + task.replace("\n", "\n" + " " * len(lead)))


def _print_pins(session_dir: pathlib.Path) -> None:
    """Print the recorded pins for a bare `/pin`; `/pin <text>` travels as a steer."""
    s = _fold(session_dir)
    if not s.pins:
        print("[agent6] no pinned instructions; pin one with `/pin <text>`")
        return
    print(f"[agent6] {len(s.pins)} pinned:")
    for i, pin in enumerate(s.pins, start=1):
        print(f"  {i}. {pin}")


def _answer_pending(session_dir: pathlib.Path, question_id: str = "") -> str:
    """Ask one pending question set on this terminal and write its answers; bare, list them.

    Args:
        session_dir: The run's dir.
        question_id: The set to ask; "" lists the pending sets.

    Returns:
        The line to print.
    """
    from agent6.ui.cli import interact  # noqa: PLC0415  # `steer_tty` imports this module through it

    prompts = session_state.pending_questions(session_dir)
    if not prompts:
        return "[agent6] no pending question"
    if not question_id:
        lines = [f"[agent6] {len(prompts)} pending; `/answer ID` asks one here:"]
        for prompt in prompts:
            asked = " | ".join(terminal.escape_unprintable(q.question) for q in prompt.questions)
            drafted = ipc_questions.read_question_draft(
                session_dir, prompt.id, len(prompt.questions)
            )
            mark = f"; {ipc_questions.DRAFT_SAVED}" if drafted is not None else ""
            lines.append(f"  {prompt.id} ({prompt.kind()}{mark}): {asked}")
        return "\n".join(lines)
    prompt = next((p for p in prompts if p.id == question_id), None)
    if prompt is None:
        pending = ", ".join(p.id for p in prompts)
        return f"[agent6] no pending question {question_id!r}; pending: {pending}"
    questions = tuple(
        schema.UserQuestion(question=q.question, options=q.options) for q in prompt.questions
    )
    answers = interact.default_stdin_questioner(
        questions, session_dir=session_dir, question_id=prompt.id
    )
    if answers is None:
        drafted = ipc_questions.read_question_draft(session_dir, prompt.id, len(questions))
        return f"[agent6] {prompt.id} left unanswered" + (
            f"; {ipc_questions.DRAFT_SAVED}" if drafted is not None else ""
        )
    if not ipc_questions.write_question_answers(session_dir, prompt.id, answers):
        return f"[agent6] {prompt.id}: {ipc.ANSWERED_ELSEWHERE}"
    head = f"[agent6] answered {prompt.id}; the session reads it at its next turn"
    return terminal.escape_unprintable(format.answered_lines(head, answers))


def _print_tasks(session_dir: pathlib.Path) -> None:
    """Print the task tree with statuses."""
    s = _fold(session_dir)
    if not s.tasks:
        print("[agent6] (no tasks yet)")
        return
    # The fold's views carry their depth; the id leads the line, as `/retire` names a task.
    for tv in s.tasks:
        icon = format.TASK_STATUS_GLYPH.get(tv.status, "·")
        print(f"  {format.short_task_id(tv.id):>3}  {'  ' * tv.depth}{icon} {tv.title}")


def _print_help(offered: dict[str, str]) -> None:
    """Print the offered commands and the key hints."""
    width = max(len(c) for c in offered)
    for cmd, what in offered.items():
        print(f"  {cmd:<{width}}  {what}")
    print("  A bare /pin lists pinned instructions.")
    print("  anything else is sent to the session as a steering instruction")
    print("  Up recalls this session's messages · Ctrl-R searches them · Tab previews commands")


# Starts a btw and delivers its answer to the console view; None makes `/btw` say so.
BtwRunner = Callable[[str, pathlib.Path], tuple[bool, str]]


def _print_shells(session_dir: pathlib.Path) -> None:
    """Print the run's background commands, read off disk like every other surface."""
    # The rows alone: a fold of a long journal takes seconds, and this a tenth of them.
    stopped = {
        str(row.get("background_id"))
        for row in tail.tail_events(session_dir / layout.LOGS_NAME, follow=False)
        if row.get("type") == "command.ended" and row.get("state") == "stopped"
    }
    lines = shells.roster_from_dir(session_dir / shells.SHELLS_DIR, stopped)
    if not lines:
        print("[agent6] no background commands this run")
        return
    for line in lines:
        print(f"  {line}")


def _start_btw(cmd: str, session_dir: pathlib.Path, runner: BtwRunner | None) -> str:
    """Return the line to print after starting a btw through the runner."""
    question = directive.parse_btw(cmd)
    if not question:
        return "[agent6] ask something: `/btw <question>`"
    if runner is None:
        return "[agent6] /btw needs a live session with a terminal"
    return runner(question, session_dir)[1]


# Commands that end the menu, mapped to the canonical steer action.
_ACTIONS: dict[str, str] = {
    "/continue": "",
    "/exit": "exit",
    "/detach": "detach",
    # Verbatim: the harness parses the directive itself.
    "/undo": "/undo",
}


def _run_info_command(
    cmd: str,
    session_dir: pathlib.Path,
    btw_runner: BtwRunner | None = None,
    config_paths: tuple[pathlib.Path, ...] = (),
) -> None:
    """Run a command that prints and re-prompts (everything not in `_ACTIONS`)."""
    if cmd == "/help":
        _print_help(_offered(session_dir, btw_runner))
    elif cmd == "/status":
        _print_status(session_dir, config_paths)
    elif cmd == "/tasks":
        _print_tasks(session_dir)
    elif cmd == "/pin":
        _print_pins(session_dir)
    elif cmd == "/answer":
        print(_answer_pending(session_dir))
    elif cmd == "/parallel":
        print("[agent6] /parallel needs a task: `/parallel [SPEC --] TASK`")
    elif cmd == "/shells":
        _print_shells(session_dir)
    elif cmd == "/restate":
        print(
            transcript.restate(list(tail.tail_events(session_dir / layout.LOGS_NAME, follow=False)))
        )
    elif cmd.startswith("/btw"):
        print(_start_btw(cmd, session_dir, btw_runner))
    elif cmd.startswith(("/task", "/standing", "/retire", "/metric")):
        # The one owner of what a composer line does; `/btw` stays local for its runner.
        _did, said = directive_actions.act_on_directive(session_dir, cmd) or (False, "")
        print(f"[agent6] {said}")


def steer_arrived(session_dir: pathlib.Path, held: tuple[str, bool] | None) -> bool:
    """Return whether the answer in the steer slot differs from `held` in text or urgency.

    Args:
        session_dir: The run's dir.
        held: The text and urgency when the prompt opened, or None for an empty slot.

    Returns:
        False for an empty slot or for the same text at the same urgency.
    """
    answer = ipc_steer.peek_steer_answer(session_dir)
    return answer is not None and (answer, ipc_steer.steer_interrupt_pending(session_dir)) != held


def _line_reader(
    session_dir: pathlib.Path,
    offered: dict[str, str],
    skills: dict[str, tuple[str, str]],
    models: tuple[str, ...],
    held: tuple[str, bool] | None,
) -> Callable[[str], str]:
    """Return the terminal's line reader: the menu, polling the session's steer file.

    Args:
        session_dir: The run's dir.
        offered: The commands and their help.
        skills: The skill commands.
        models: The roles and routes a child's selector can name.
        held: The text and urgency in the steer slot when the menu opened.

    Returns:
        Reads one line for a prompt; raises `LineSuperseded` once the slot holds a steer answer
        other than `held`, and `DamagedStopError` once the session's stop record is damaged.
    """
    stop = ipc.TerminalWaitStop(session_dir)

    def arrived() -> bool:
        return stop() or steer_arrived(session_dir, held)

    def arguments(kind: str) -> tuple[str, ...]:
        if kind in ("models", "selectors"):
            return models
        return directive_completion.complete_arguments(
            kind, cwd=pathlib.Path.cwd(), config_paths=(), session_dir=session_dir
        )

    _RECALL.seed(session_dir)
    display = {**offered, **{c: d[:70] for c, (d, _t) in skills.items()}}

    def read(prompt: str) -> str:
        try:
            return menu_input.read_line(
                prompt, display, _RECALL.lines, arguments=arguments, until=arrived
            )
        except menu_input.LineSuperseded:
            # The menu's rows are erased and the terminal is restored: the error can print.
            stop.check()
            raise

    return read


def pause_menu(
    session_dir: pathlib.Path,
    *,
    input_fn: Callable[[str], str] | None = None,
    btw_runner: BtwRunner | None = None,
    config_paths: tuple[pathlib.Path, ...] = (),
    held: tuple[str, bool] | None = None,
    during_command: bool = False,
) -> str | None:
    """Run the pause menu until a line ends it.

    A steer a front-end writes while the menu is open ends it and is the answer.

    Args:
        session_dir: The run's dir.
        input_fn: Reads one line for a prompt; the terminal's reader when None.
        btw_runner: Starts a btw; None withholds `/btw`.
        config_paths: The invocation's `--config`.
        held: The text and urgency in the steer slot when the menu opened. An unchanged
            answer stays there and does not end the menu.
        during_command: Whether a command wait opened the menu: it then files `/now TEXT`
            itself, with the urgency that moves the command to the background.

    Returns:
        The steer action: "" or None returns to the loop, "exit" stops and leaves,
        "detach" backgrounds, anything else is the instruction sent verbatim.
    """
    skills, models = menu_choices(config_paths)
    # A surface that cannot spawn a sibling session never offers `/btw`.
    offered = _offered(session_dir, btw_runner)
    if input_fn is None:
        input_fn = _line_reader(session_dir, offered, skills, models, held)
    while True:
        try:
            line = input_fn(PROMPT)
        except EOFError:
            return None
        except menu_input.LineSuperseded:
            if not steer_arrived(session_dir, held):
                return None
            print("[agent6] a steer arrived from a front-end; taking it")
            return ipc_steer.take_steer_answer(session_dir) or ""
        answer = _answer_line(
            line, session_dir, btw_runner, skills, config_paths, print if during_command else None
        )
        if not isinstance(answer, _Again):
            return answer


@dataclasses.dataclass(frozen=True, slots=True)
class _Again:
    """A line that printed: the menu asks again, the plain prompt continues the run."""


AGAIN = _Again()
# Parsed out of steer text by case-sensitive parsers, so their word travels lowercased.
_LOOP_DIRECTIVES = ("/pin", "/parallel", "/review")


def _answer_line(  # noqa: PLR0911, PLR0912
    line: str,
    session_dir: pathlib.Path,
    btw_runner: BtwRunner | None,
    skills: dict[str, tuple[str, str]],
    config_paths: tuple[pathlib.Path, ...],
    tty_message: Callable[[str], None] | None,
) -> str | _Again:
    """Return one typed line's answer. Only a command pause supplies the writer for `/now`."""
    stripped = line.strip()
    if not stripped:
        return ""
    if stripped.lower() in ("abort", "/stop"):
        if not ipc_steer.submit_steer(session_dir, "abort"):
            print(f"[agent6] could not write the stop request for {session_dir.name}")
        return ""
    if not stripped.startswith("/"):
        return stripped
    # A pasted line can hold a tab or a line break after its word.
    first, *rest = stripped.split(maxsplit=1)
    args = rest[0] if rest else ""
    word = first.lower()
    if word in ("/h", "/?"):
        word = "/help"
    if refusal := directive_actions.children_refusal(session_dir, stripped):
        print(f"[agent6] {refusal}")
        return AGAIN
    background = directive.parse_background(stripped) is not None
    if background or word in ("/compact", "/clear") or directive.parse_pick(stripped) is not None:
        # Complete with or without an argument; the owner composers share acts on it.
        acted = directive_actions.act_on_directive(session_dir, stripped, config_paths=config_paths)
        assert acted is not None
        print(f"[agent6] {acted[1]}")
        return "" if background and acted[0] else AGAIN
    if args or directive.parse_stop(stripped) is not None:
        # `/btw` is the menu's own; every other directive belongs to the owner composers share.
        if word == "/btw":
            print(_start_btw(stripped, session_dir, btw_runner))
            return AGAIN
        if word == "/answer":
            print(_answer_pending(session_dir, args))
            return AGAIN
        acted = directive_actions.act_on_directive(session_dir, stripped)
        if acted is not None:
            print(f"[agent6] {acted[1]}")
            return AGAIN
        if word in skills:
            # A skill command travels as typed; the harness expands it.
            return stripped
        if word in _LOOP_DIRECTIVES:
            return f"{word} {args}"
        if word == "/now":
            if tty_message is not None and args.lower() not in ipc_steer.STEER_VERBS | {"abort"}:
                # Only the steer slot's marker carries the urgency, so the menu files the steer.
                sent = ipc_steer.submit_steer(session_dir, args, now=True)
                tty_message(
                    STEER_MOVES_COMMAND if sent else "[agent6] could not write the steer request"
                )
                return ""
            # No call is in flight at a boundary, so the steer lands at once without the word.
            return args
        return stripped
    if word == "/review":
        return word
    if word not in BARE_MENU_COMMANDS and word not in skills:
        # A prefix drives Tab completion, never an action, so a new command re-points no habit.
        near = sorted(c for c in (*BARE_MENU_COMMANDS, *skills) if c.startswith(word) and c != word)
        hint = f"; did you mean {'  '.join(near)}?" if near else "; /help lists them"
        print(f"[agent6] unknown command {word!r}{hint} (a line with spaces is sent as a steer)")
        return AGAIN
    if word in _ACTIONS:
        return _ACTIONS[word]
    if word in skills:
        return word
    _run_info_command(word, session_dir, btw_runner, config_paths)
    return AGAIN


def pause_line(
    line: str | None,
    session_dir: pathlib.Path,
    *,
    btw_runner: BtwRunner | None = None,
    config_paths: tuple[pathlib.Path, ...] = (),
    during_command: bool = False,
) -> str | None:
    """Return the plain prompt's answer for one line; a line that printed continues the run.

    Args:
        line: The typed line; None on EOF continues.
        session_dir: The run's dir.
        btw_runner: Starts a btw; None withholds `/btw`.
        config_paths: The invocation's `--config`.
        during_command: Whether a command wait opened the prompt, as for `pause_menu`.

    Returns:
        The steer action, as `pause_menu` returns it.
    """
    if line is None:
        return None
    from agent6.ui.cli import steer_tty  # noqa: PLC0415  # `steer_tty` imports this module

    skills, _models = menu_choices(config_paths)
    answer = _answer_line(
        line,
        session_dir,
        btw_runner,
        skills,
        config_paths,
        (lambda text: steer_tty.tty_message(f"{text}\n")) if during_command else None,
    )
    return "" if isinstance(answer, _Again) else answer

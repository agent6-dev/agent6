# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""The open question sets of a repository, across its sessions and its machines' agent states.

The one read model behind the web Questions page, the TUI Questions screen and `agent6 answer`
with no session, which lists the open approvals too. A `Folds` holder keeps what it read of each
journal between refreshes, so a refresh reads only the lines a journal gained since the last one.
"""

from __future__ import annotations

import contextlib
import dataclasses
import json
import pathlib
import threading

from agent6 import json_shape, paths
from agent6.sessions import ipc_approvals, ipc_questions, layout, process
from agent6.sessions import manifest as sessions_manifest
from agent6.viewmodel import format, listing, tail
from agent6.viewmodel.machine import logs as machine_logs
from agent6.viewmodel.machine import state as machine_state
from agent6.viewmodel.session import records as state_types
from agent6.viewmodel.session import state as session_state
from agent6.viewmodel.session import status as session_status
from agent6.viewmodel.session import view as session_view

NONE_OPEN = "No question is open."
# The status of a set whose run has ended, beside `waiting` and `queued`.
ENDED = "ended"
# The line where an ended run's set is answered: the answer waits on disk for the resume.
ENDED_NOTE = "the session has ended; a resume reads the answer"
# The line where a live child's set is answered while its parent's model can answer it too.
PARENT_NOTE = "its parent can answer"


@dataclasses.dataclass(frozen=True, slots=True)
class OpenSet:
    """One question set the operator can answer, and who asked it.

    Attributes:
        session_id: The run that asked; "" for a machine's agent state.
        machine: The machine instance that asked; "" for a run.
        state: The agent state's dir name (`0001-work`); "" for a run.
        title: The run's task headline; "" for a machine's agent state.
        live: Whether the run's worker reads an answer now.
        parent_answers: Whether the model of the run that dispatched it can answer the set now.
        answer_dir: The dir the answer and the draft go in.
        prompt: The set: its id, its questions with their options, and whether it waits.
        drafted: Whether a draft is saved.
    """

    session_id: str
    machine: str
    state: str
    title: str
    live: bool
    parent_answers: bool
    answer_dir: pathlib.Path
    prompt: state_types.QuestionPrompt
    drafted: bool

    @property
    def waits(self) -> bool:
        """Whether the run is paused on this set now."""
        return self.live and self.prompt.blocking

    @property
    def asker(self) -> str:
        """Return the run's id, or the machine and its agent state."""
        return machine_asker(self.machine, self.state) if self.machine else self.session_id

    def status(self) -> str:
        """Return the word every surface shows: the prompt's own word, or `ended`."""
        return self.prompt.kind() if self.live else ENDED

    @property
    def note(self) -> str:
        """Return the line where the set is answered: `ENDED_NOTE`, `PARENT_NOTE` or ""."""
        if not self.live:
            return ENDED_NOTE
        return PARENT_NOTE if self.parent_answers else ""

    def age(self, now: float) -> str:
        """Return how long ago the set was asked (`12min`), "" when the journal has no time."""
        asked = self.prompt.asked_at
        return format.format_age(now - asked) if asked is not None else ""


@dataclasses.dataclass(frozen=True, slots=True)
class OpenApproval:
    """One approval a live run waits on, and who asked it.

    Attributes:
        asker: The run's id, or the machine and its agent state.
        session_id: The run that asked; "" for a machine's agent state.
        machine: The machine instance that asked; "" for a run.
        prompt: The approval: its id, its text and the answers on offer.
    """

    asker: str
    session_id: str
    machine: str
    prompt: state_types.ApprovalPrompt


def machine_asker(machine: str, state: str) -> str:
    """Return a machine and the agent state that asked, its dir name's number left out."""
    return f"machine {machine} · state {state.split('-', 1)[-1]}"


@dataclasses.dataclass(slots=True)
class _Journal:
    """What a holder read of one journal.

    Attributes:
        scanned: The end of the last complete line the question scan read.
        asked: The ids of the prompts no answer has followed, by the scan.
        fold: The session fold, held only while `asked` is not empty.
    """

    scanned: int = 0
    asked: dict[str, None] = dataclasses.field(default_factory=dict)
    fold: tuple[tail.LogTail, state_types.SessionState] | None = None

    def scan(self, logs: pathlib.Path) -> None:
        """Read the question events among the complete lines the journal gained."""
        try:
            size = logs.stat().st_size
            if size < self.scanned:  # rewritten: start over
                self.scanned, self.fold = 0, None
                self.asked.clear()
            if size == self.scanned:
                return
            with logs.open("rb") as fh:
                fh.seek(self.scanned)
                chunk = fh.read(size - self.scanned)
        except OSError:
            return
        end = chunk.rfind(b"\n") + 1
        self.scanned += end
        for line in chunk[:end].splitlines():
            if b"question.prompt" not in line and b"question.answer" not in line:
                continue
            try:
                event = json.loads(line)
            except ValueError:
                continue
            if not json_shape.is_object(event):
                continue
            kind = event.get("type")
            if kind == "question.prompt":
                self.asked[str(event.get("id"))] = None
            elif kind == "question.answer":
                self.asked.pop(str(event.get("id")), None)


class Folds:
    """What one surface read of each journal, kept between its refreshes.

    A refresh reads only the complete lines a journal gained; a rewritten journal starts over.
    A journal is folded whole only while a prompt in it has no answer: most never ask, and
    folding them is the cost a scan of their question lines avoids. The lock lets a threaded
    server share one holder.
    """

    def __init__(self) -> None:
        self.lock = threading.Lock()
        self._held: dict[pathlib.Path, _Journal] = {}

    def fold(self, logs: pathlib.Path) -> state_types.SessionState | None:
        """Return the journal's fold while a prompt in it has no answer, else None.

        Args:
            logs: The journal.

        Returns:
            The folded state, or None for a journal with no unanswered prompt.
        """
        held = self._held.setdefault(logs, _Journal())
        held.scan(logs)
        if not held.asked:
            held.fold = None
            return None
        reader, state = held.fold or (tail.LogTail(logs), session_state.initial_state())
        events = reader.read()
        if reader.rewound:
            state = session_state.initial_state()
        for event in events:
            state = session_state.apply_event(state, event)
        held.fold = (reader, state)
        return state

    def keep(self, journals: set[pathlib.Path]) -> None:
        """Drop the folds of journals a refresh no longer reads."""
        for gone in self._held.keys() - journals:
            del self._held[gone]


def open_sets(cwd: pathlib.Path, folds: Folds) -> tuple[OpenSet, ...]:
    """Return a repository's open question sets, those a run waits on first, then oldest first.

    A set is open while nobody answered it and no answer file waits for it. A child's set that
    its live parent relays shows once, as the parent's own set; one that goes to the parent's
    model shows once, as the child's.

    Args:
        cwd: The repository.
        folds: The caller's holder, kept between refreshes; a fresh one reads every journal.

    Returns:
        The sets; empty when no question is open.
    """
    state_dir = paths.state_dir(cwd)
    with folds.lock:
        journals: set[pathlib.Path] = set()
        found = [
            *_session_sets(state_dir, folds, journals),
            *_machine_sets(state_dir, folds, journals),
        ]
        folds.keep(journals)
    return tuple(sorted(found, key=lambda s: (not s.waits, s.prompt.asked_at or 0.0)))


def open_approvals(cwd: pathlib.Path) -> tuple[OpenApproval, ...]:
    """Return the approvals a repository's live runs wait on, oldest first.

    An approval is open while its run lives, nobody answered it and no answer file waits for it.
    A child's approval that its live parent relays shows once, as the parent's own.

    Args:
        cwd: The repository.

    Returns:
        The approvals; empty when no run waits on one.
    """
    state_dir = paths.state_dir(cwd)
    dirs = {d.name: d for d in listing.listed_dirs(state_dir)}
    found: list[OpenApproval] = []
    for name, session_dir in dirs.items():
        # The pid first: it spares reading the journal of every ended run.
        live = process.worker_is_alive(session_dir) and listing.session_is_live(session_dir)
        if not live or _parent_is_live(session_dir, dirs):
            continue
        if (prompt := _unanswered_approval(session_dir)) is not None:
            found.append(OpenApproval(asker=name, session_id=name, machine="", prompt=prompt))
    for machine_dir in machine_state.machine_instance_dirs(state_dir):
        logs = machine_logs.newest_state_log(machine_dir)
        if logs is None or not process.worker_is_alive(machine_dir):
            continue
        agent_state, machine = logs.parent, machine_dir.name
        if not process.worker_is_alive(agent_state):
            continue
        if (prompt := _unanswered_approval(agent_state)) is not None:
            asker = machine_asker(machine, agent_state.name)
            found.append(OpenApproval(asker=asker, session_id="", machine=machine, prompt=prompt))
    return tuple(sorted(found, key=lambda a: a.prompt.asked_at or 0.0))


def _unanswered_approval(answer_dir: pathlib.Path) -> state_types.ApprovalPrompt | None:
    """Return a journal's open approval, None once an answer file waits for the run."""
    prompt = session_state.open_approval(answer_dir)
    if prompt is None or ipc_approvals.answer_written(answer_dir, prompt.id):
        return None
    return prompt


def _session_sets(
    state_dir: pathlib.Path, folds: Folds, journals: set[pathlib.Path]
) -> list[OpenSet]:
    """Return the open sets of the sessions the session list shows."""
    dirs = {d.name: d for d in listing.listed_dirs(state_dir)}
    found: list[OpenSet] = []
    for session_dir in dirs.values():
        logs = session_dir / layout.LOGS_NAME
        journals.add(logs)
        state = folds.fold(logs)
        if state is None:
            continue
        unanswered = session_state.open_questions(state, process.worker_is_alive(session_dir))
        if not unanswered:
            continue
        facts = session_view.status_facts(state)
        word, _ = session_status.status_for_session_dir(session_dir, facts)
        live = word in session_status.LIVE_STATUS_WORDS
        parent_lives = live and _parent_is_live(session_dir, dirs)
        title = session_status.task_snippet(state.task_label.task)
        for prompt in unanswered:
            parent_answers = live and parent_can_answer(session_dir, prompt)
            # A live parent puts any other waiting set to its own operator, as its own set.
            relayed = parent_lives and prompt.blocking and not parent_answers
            if relayed or ipc_questions.question_answers_written(session_dir, prompt.id):
                continue
            found.append(
                _open_set(
                    session_dir,
                    prompt,
                    session_id=session_dir.name,
                    live=live,
                    title=title,
                    parent_answers=parent_answers,
                )
            )
    return found


def _lineage(session_dir: pathlib.Path) -> sessions_manifest.ParallelLineage | None:
    """Return a child's place, None for a session no other dispatched."""
    with contextlib.suppress(sessions_manifest.ManifestError):
        return sessions_manifest.read_manifest(session_dir).parallel
    return None


def _parent_is_live(session_dir: pathlib.Path, dirs: dict[str, pathlib.Path]) -> bool:
    """Return whether the session that dispatched this one runs: it relays the child's prompts."""
    lineage = _lineage(session_dir)
    parent = dirs.get(lineage.parent) if lineage is not None else None
    return parent is not None and process.worker_is_alive(parent)


def parent_can_answer(session_dir: pathlib.Path, prompt: state_types.QuestionPrompt) -> bool:
    """Return whether the model of the live run that dispatched a session can answer its set.

    Its launch file holds this from the start; the parent's `asked` row comes up to a poll later.

    Args:
        session_dir: The asking session's dir.
        prompt: The set; one agent6 itself asked goes to the parent's operator.

    Returns:
        True under `harness.parallel.parent_answers`, while the parent runs.
    """
    lineage = None if prompt.from_harness else _lineage(session_dir)
    # Only a run's model answers its children, and their records lie beside the run's own.
    if lineage is None or not process.worker_is_alive(session_dir.parent / lineage.parent):
        return False
    launches = layout.launch_dir(layout.layout_of(session_dir).state_dir, lineage.group)
    try:
        launch = json.loads((launches / f"child-{lineage.number}.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False
    return json_shape.is_object(launch) and launch.get("parent_answers") is True


def waits_on_parent(session_dir: pathlib.Path) -> bool:
    """Return whether a session is paused on a question its parent's model can answer."""
    return any(
        prompt.blocking and parent_can_answer(session_dir, prompt)
        for prompt in session_state.pending_questions(session_dir)
    )


def _machine_sets(
    state_dir: pathlib.Path, folds: Folds, journals: set[pathlib.Path]
) -> list[OpenSet]:
    """Return the open sets of each running machine's newest agent state."""
    found: list[OpenSet] = []
    for machine_dir in machine_state.machine_instance_dirs(state_dir):
        if not process.worker_is_alive(machine_dir):
            continue
        logs = machine_logs.newest_state_log(machine_dir)
        if logs is None:
            continue
        journals.add(logs)
        agent_state = logs.parent
        state = folds.fold(logs)
        if state is None:
            continue
        unanswered = session_state.open_questions(state, process.worker_is_alive(agent_state))
        found.extend(
            _open_set(
                agent_state, prompt, machine=machine_dir.name, state=agent_state.name, live=True
            )
            for prompt in unanswered
            if not ipc_questions.question_answers_written(agent_state, prompt.id)
        )
    return found


def _open_set(
    answer_dir: pathlib.Path,
    prompt: state_types.QuestionPrompt,
    *,
    live: bool,
    session_id: str = "",
    machine: str = "",
    state: str = "",
    title: str = "",
    parent_answers: bool = False,
) -> OpenSet:
    """Return one open set, with whether a draft is saved for it."""
    drafted = (
        ipc_questions.read_question_draft(answer_dir, prompt.id, len(prompt.questions)) is not None
    )
    return OpenSet(
        session_id=session_id,
        machine=machine,
        state=state,
        title=title,
        live=live,
        parent_answers=parent_answers,
        answer_dir=answer_dir,
        prompt=prompt,
        drafted=drafted,
    )

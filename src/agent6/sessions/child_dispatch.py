# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""The durable record of one child dispatch: what was granted, launched, merged and settled.

Written atomically before any child launches and advanced at each boundary, so a resumed
execution finishes or diagnoses a dispatch its predecessor left behind: one file per
dispatch under `<session_dir>/dispatch/`. The harness writes it; every other reader reads.
"""

from __future__ import annotations

import dataclasses
import pathlib
import re
from collections.abc import Collection
from typing import Literal

import pydantic

from agent6 import child_records, credit_usage, kinds, portable, token_usage

# 0 while the project is alpha: the record shape changes without a bump.
RECORD_VERSION = 0
DIR_NAME = "dispatch"
_COMMIT_COUNT = "commits_beyond_start"
DispatchState = Literal["prepared", "running", "settling", "ranking", "merging", "complete"]


def read_commit_count(child_dir: pathlib.Path, child: ChildRecord | None = None) -> int | None:
    """Return a work child's measured count beyond start.

    Args:
        child_dir: The child's session directory.
        child: Its dispatch entry, when one records it.

    Returns:
        The count its recorded end holds once that names a ref and counts it, else the live
        observation; None without a measurement.
    """
    end = child.end if child is not None else None
    if end is not None and end.ref and end.commits is not None:
        return end.commits
    try:
        count = int((child_dir / _COMMIT_COUNT).read_text(encoding="ascii"))
    except (OSError, ValueError):
        merge = child.merge if child is not None else None
        return 0 if merge is not None and merge.status == "no_changes" else None
    return count if count >= 0 else None


def write_commit_count(child_dir: pathlib.Path, count: int) -> None:
    """Keep the parent's observation with the child's session, outside its clone."""
    if count != read_commit_count(child_dir):
        portable.atomic_write(child_dir / _COMMIT_COUNT, f"{count}\n")


class DispatchRecordError(Exception):
    """A dispatch record cannot be read or reconciled.

    Attributes:
        field: The first field a record of another shape fails on; "" for any other fault.
    """

    def __init__(self, message: str, *, field: str = "") -> None:
        """Keep the message and the field it names."""
        super().__init__(message)
        self.field = field


class MergeRequest(pydantic.BaseModel, frozen=True, extra="forbid"):
    """A child's requested merge and its delivery state.

    Attributes:
        result: The merge outcome; None while the request awaits a turn boundary.
        delivered: Whether the parent's conversation holds the outcome.
    """

    result: child_records.ChildMerge | None = None
    delivered: bool = False


class UsageRecord(pydantic.BaseModel, frozen=True, extra="forbid"):
    """What a child used, as settled against the parent.

    Attributes:
        usd: The child's USD cap reading.
        usd_observed_credits: Balance declines inside that reading.
        credit_readings: Account balances folded into the parent's reading.
        usd_partial: Whether unpriced calls make it a lower bound.
        tokens: Its fallback-ledger tokens.
        model_tokens: Its cumulative fresh input and output, including settled descendants.
    """

    usd: float
    usd_observed_credits: float = 0.0
    credit_readings: tuple[credit_usage.Reading, ...] = ()
    usd_partial: bool = False
    tokens: int = 0
    model_tokens: token_usage.TokenCounts = token_usage.UNKNOWN


class RankRecord(pydantic.BaseModel, frozen=True, extra="forbid"):
    """The ranking recorded before the first merge, so a resume never ranks twice.

    Attributes:
        order: The ranked children's session ids, best first; empty when no child had a result.
        ranked_by: `judge` or `mechanical`.
        rationale: The judges' words; "" for the mechanical order.
        winner: The child selected to merge; "" when the order crowns none.
        fallback: Why the mechanical order ranked; "" when judges did.
    """

    order: tuple[str, ...]
    ranked_by: Literal["judge", "mechanical"] = "mechanical"
    rationale: str = ""
    winner: str = ""
    fallback: str = ""


class ContinuationRecord(pydantic.BaseModel, frozen=True, extra="forbid"):
    """The latest continuation's instruction and accounting baseline.

    Attributes:
        sequence: The continuation number, starting at 1.
        owner: The parent execution that started the continuation.
        instruction: The parent's next instruction.
        usage_before: The cumulative child usage charged before this continuation.
    """

    sequence: int = pydantic.Field(ge=1)
    owner: str = ""
    instruction: str
    usage_before: UsageRecord


class ChildRecord(pydantic.BaseModel, frozen=True, extra="forbid"):
    """One child of the dispatch.

    Attributes:
        session_id: The child's session id, fixed before launch.
        number: Its number in the group.
        task: Its task text.
        queue_order: Its place in the execution's submission order; zero on older records.
        submitted: Whether the parent handed this launch to the spawner.
        prior: The child a waiting continuation replaces if submitted.
        settings: The resolved selector, None for the worker's own settings.
        pins: The instructions in force when work was accepted.
        model: Its selector, None for the worker's own settings.
        limits: Its turn cap and deadline, None for the config's own.
        continuation: The latest continuation, or None for the initial execution.
        detached: Whether this child's follow-up leaves the dispatch's final task alone.
        end: How its latest execution ended, as the parent recorded it; None until it ended.
        import_error: Why its work did not import, independent of how it ended.
        continue_error: Why a resumed parent cannot continue it; empty when it can, or when no
            resume has looked.
        report: What it said at its end, its finish summary; "" until its end was recorded
            or when it gave none.
        reported: Whether its parent's conversation holds the notice of its end.
        usage: What it used, None until settled with known usage.
        settled: Whether its usage was charged; False while it is unknown.
        merge: What the parent did with its work; None until the merge step handled it.
        merge_request: The explicit request to merge retained work; None before one.
    """

    session_id: str
    number: int
    task: str
    queue_order: int = 0
    submitted: bool = False
    prior: ChildRecord | None = None
    settings: kinds.ModelSettings | None = None
    pins: tuple[str, ...] = ()
    model: str | None = None
    limits: child_records.ChildLimits | None = None
    continuation: ContinuationRecord | None = None
    detached: bool = False
    end: child_records.ChildEnd | None = None
    import_error: str = ""
    continue_error: str = ""
    report: str = ""
    reported: bool = False
    usage: UsageRecord | None = None
    settled: bool = False
    merge: child_records.ChildMerge | None = None
    merge_request: MergeRequest | None = None

    @pydantic.field_validator("end")
    @classmethod
    def _read_end(cls, end: child_records.ChildEnd | None) -> child_records.ChildEnd | None:
        if end is not None and end.status == "failed":
            return dataclasses.replace(end, error=child_records.failure_label(end.error))
        return end

    @property
    def queued(self) -> bool:
        """Whether this execution is waiting for a place."""
        return bool(self.queue_order) and not self.submitted and self.end is None

    @property
    def account_id(self) -> str:
        """The settlement key, unique to this child's execution."""
        suffix = f":{self.continuation.sequence}" if self.continuation is not None else ""
        return self.session_id + suffix

    @property
    def stopped_unmerged(self) -> bool:
        """Whether the child was stopped and its work has not merged since."""
        stopped = self.end is not None and self.end.status == "stopped"
        return stopped and (self.merge is None or self.merge.status != "merged")

    @property
    def returned(self) -> child_records.ReturnedChild:
        """Return its end and merge, as a dispatch returns them."""
        return child_records.ReturnedChild(self.session_id, self.end, self.merge)


class DispatchRecord(pydantic.BaseModel, frozen=True, extra="forbid"):
    """The record of one dispatch: one task's children, or one panel's reviewers.

    **Support: durable but private.** Written by the dispatching execution, read by a resume.

    Attributes:
        version: The record's shape; a newer one refuses the read.
        identity: The dispatch's id, the group id `<parent>-p<n>`.
        source: Who asked.
        merge_policy: How the work merges: a task's one child merged, a panel's records
            imported and nothing merged, or the best-ranked of a task's attempts alone.
        ranking: A rank merge's order; None before it ranked and under the other policies.
        owner: The execution that made it.
        turn: The turn it was dispatched after.
        base: The chain tip the children were cut from.
        spec: The task's child spec as given; "" for one default child and for a panel.
        parent_node: The DAG node the task was dispatched under; None without a graph and
            for a panel.
        node_id: The task held at acceptance, None without a task node.
        children: The children, in child order.
        state: How far the dispatch got; `ranking` while a task's judges run.
        message: The notice of what merged, "" until complete.
        delivered: Whether that notice reached the conversation.
        written_at: When this version of the record was written, as epoch seconds.
    """

    version: int = RECORD_VERSION
    identity: str
    source: child_records.DispatchSource
    merge_policy: child_records.MergePolicy = "merge"
    ranking: RankRecord | None = None
    owner: str
    turn: int
    base: str
    spec: str = ""
    parent_node: str | None = None
    node_id: str | None = None
    children: tuple[ChildRecord, ...]
    state: DispatchState = "prepared"
    message: str = ""
    delivered: bool = False
    written_at: float = 0.0

    @property
    def holders(self) -> tuple[str, ...]:
        """Return the children holding this node until the parent records their outcome."""
        if not self.node_id:
            return ()
        return tuple(
            c.session_id
            for c in self.children
            if not c.detached
            and (
                (self.state != "complete" and c.merge is None)
                or (c.merge_request is not None and c.merge_request.result is None)
            )
        )

    @property
    def launching(self) -> set[str]:
        """Return the first attempts of an open dispatch that have no end yet."""
        return {
            c.session_id
            for c in self.children
            if self.state != "complete" and c.continuation is None and c.end is None
        }

    def outranked(self, session_id: str) -> bool:
        """Return whether the ranking placed this child below another, or crowned none."""
        ranking = self.ranking
        return ranking is not None and session_id in ranking.order and session_id != ranking.winner

    def place(self, session_id: str) -> str:
        """Return the child's place in the ranking (`rank 2 of 3`); "" when it was not ranked."""
        if self.ranking is None or session_id not in self.ranking.order:
            return ""
        order = self.ranking.order
        return f"rank {order.index(session_id) + 1} of {len(order)}"

    def child(self, session_id: str) -> ChildRecord:
        """Return the child with this session id.

        Args:
            session_id: The child's session id.

        Returns:
            Its record.

        Raises:
            KeyError: No child has it.
        """
        for child in self.children:
            if child.session_id == session_id:
                return child
        raise KeyError(session_id)

    def with_child(self, child: ChildRecord) -> DispatchRecord:
        """Return the record with this child's entry replaced."""
        return self.model_copy(
            update={
                "children": tuple(
                    child if c.session_id == child.session_id else c for c in self.children
                )
            }
        )

    def never_started(self, ids: Collection[str], error: str = "") -> DispatchRecord:
        """Return the record with these children's ends recorded as never started.

        Args:
            ids: The children whose workers never reported a start.
            error: Why they never started, "" when unknown.

        Returns:
            The record; a child whose end is recorded keeps it.
        """
        record = self
        end = child_records.ChildEnd("never_started", error=error)
        for child in self.children:
            if child.session_id in ids and child.end is None:
                record = record.with_child(child.model_copy(update={"end": end}))
        return record

    def interrupted(self, unreported: Collection[str] = ()) -> DispatchRecord:
        """Return the record once the execution that dispatched it is gone.

        The next resume writes this; until it does, the views show it.

        Args:
            unreported: The `launching` children with no worker and no sign that they ran.

        Returns:
            The record: a waiting continuation gives back the attempt it would have replaced;
            every other waiting child, and each unreported one, never started.
        """
        record = self
        for child in self.children:
            if child.queued and child.prior is not None:
                record = record.with_child(child.prior).advanced("complete")
        waiting = [child.session_id for child in record.children if child.queued]
        record = record.never_started(waiting, "parent execution interrupted")
        return record.never_started(unreported, child_records.INTERRUPTED_LAUNCH)

    def advanced(self, state: DispatchState, *, message: str | None = None) -> DispatchRecord:
        """Return the record in a later state, with its message when given."""
        update: dict[str, object] = {"state": state}
        if message is not None:
            update["message"] = message
        return self.model_copy(update=update)


def records_dir(session_dir: pathlib.Path) -> pathlib.Path:
    """Return the dir a session's dispatch records live in."""
    return session_dir / DIR_NAME


def record_path(session_dir: pathlib.Path, identity: str) -> pathlib.Path:
    """Return a dispatch's record file."""
    return records_dir(session_dir) / f"{identity}.json"


def write_record(session_dir: pathlib.Path, record: DispatchRecord, *, now: float) -> None:
    """Write the record atomically, stamped with the time.

    Args:
        session_dir: The dispatching session's dir.
        record: The record.
        now: The wall clock.

    Raises:
        OSError: The dir or file cannot be written; the caller refuses to launch.
    """
    path = record_path(session_dir, record.identity)
    path.parent.mkdir(parents=True, exist_ok=True)
    stamped = record.model_copy(update={"version": RECORD_VERSION, "written_at": now})
    portable.atomic_write(path, stamped.model_dump_json(indent=2) + "\n")


_GROUP_NUMBER = re.compile(r"-(r?)p(\d+)$")


def read_records(session_dir: pathlib.Path) -> tuple[DispatchRecord, ...]:
    """Return a session's dispatch records in dispatch order; none for a session without any.

    Args:
        session_dir: The session's dir; an older session has no records dir.

    Returns:
        The records, the earliest group first.

    Raises:
        DispatchRecordError: A record is malformed or written by a newer agent6.
    """
    directory = records_dir(session_dir)
    if not directory.is_dir():
        return ()
    records: list[DispatchRecord] = []
    for path in sorted(directory.glob("*.json")):
        records.append(read_record(path))
    return tuple(sorted(records, key=lambda record: order_key(record.identity, record.turn)))


def read_record(path: pathlib.Path) -> DispatchRecord:
    """Return one record.

    Args:
        path: The record file.

    Returns:
        The record.

    Raises:
        DispatchRecordError: The file is malformed, unreadable or written by a newer agent6.
    """
    try:
        record = DispatchRecord.model_validate_json(path.read_bytes())
    except OSError as exc:
        raise DispatchRecordError(f"invalid dispatch record {path}: {exc}") from exc
    except pydantic.ValidationError as exc:
        first, *rest = exc.errors(include_input=False, include_url=False)
        field = ".".join(str(part) for part in first["loc"]) or "record"
        more = f" (and {len(rest)} more)" if rest else ""
        raise DispatchRecordError(
            f"invalid dispatch record {path}: {field}: {first['msg']}{more}", field=field
        ) from exc
    if record.version > RECORD_VERSION:
        raise DispatchRecordError(
            f"dispatch record {path} is version {record.version}; this agent6 reads"
            f" version {RECORD_VERSION}"
        )
    return record


def order_key(identity: str, turn: int | None) -> tuple[bool, int, int, bool, str]:
    """Return the sort key that puts dispatches in dispatch order.

    A panel's id is random and says nothing about its place, so the turn leads. In one turn a
    task's attempts come before the judges that rank them, and `p2` before `p10`.

    Args:
        identity: The dispatch's id.
        turn: The turn it was dispatched after; None for an unreadable record, which goes last.

    Returns:
        The key, unique to the id.
    """
    match = _GROUP_NUMBER.search(identity)
    number, judges = (int(match[2]), bool(match[1])) if match else (0, False)
    return turn is None, turn or 0, number, judges, identity

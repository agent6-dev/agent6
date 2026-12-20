# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""`agent6 ps`: live agent6 sessions across every repository on this machine.

`sessions list` is per-repo; this walks the whole state base so a detached run is
findable from anywhere, with the directory to cd to and the id to attach.
"""

from __future__ import annotations

import dataclasses
import json
import pathlib

from agent6 import paths
from agent6.sessions import layout, process
from agent6.viewmodel import format, listing
from agent6.viewmodel.machine import state as machine_state


@dataclasses.dataclass(frozen=True, slots=True)
class _Row:
    """One live session or machine instance.

    Attributes:
        directory: The absolute checkout path, or None when the id does not lead back to one.
        repo_id: The state dir's name for the repo.
        id: The session id or machine name.
        mode: The session mode, or "machine".
        status: The raw status word in JSON, the status label in the table.
        status_detail: The detail explaining the status, or "" when there is none.
        pid: The worker pid, when readable.
        attached: A front end is live on the session.
        parent: For a child, the live parent row it nests under.
        children: The group's live children, nested.
        worktree: The linked worktree the run works in, None for a run in the checkout.
    """

    directory: str | None
    repo_id: str
    id: str
    mode: str
    status: str
    status_detail: str
    pid: int | None
    attached: bool
    parent: str = ""
    children: tuple[_Row, ...] = ()
    worktree: str | None = None

    def cells(self, id_cell: str) -> tuple[str, ...]:
        """Return the table cells, with the id cell as given."""
        where = (
            paths.home_contracted(self.directory)
            if self.directory is not None
            else f"? ({self.repo_id})"
        )
        return (
            where,
            id_cell,
            self.mode,
            self.status,
            str(self.pid) if self.pid is not None else "?",
            "attached" if self.attached else "",
            paths.home_contracted(self.worktree) if self.worktree else "",
        )


@dataclasses.dataclass(frozen=True, slots=True)
class _Live:
    """The live sessions (rows and summaries, by real dir) and machine rows.

    Attributes:
        rows: The session rows by their real directory.
        summaries: The session summaries by their real directory.
        machines: The machine rows.
    """

    rows: dict[pathlib.Path, _Row]
    summaries: dict[pathlib.Path, listing.SessionSummary]
    machines: list[_Row]

    def nested(self) -> list[_Row]:
        """Return the session rows with a group's live children under it, then the machines."""
        summaries_by_repo: dict[str, list[listing.SessionSummary]] = {}
        rows_by_repo: dict[str, dict[str, _Row]] = {}
        for real, own in self.rows.items():
            summaries_by_repo.setdefault(own.repo_id, []).append(self.summaries[real])
            rows_by_repo.setdefault(own.repo_id, {})[own.id] = own

        def tree(row: listing.ListingRow, own_rows: dict[str, _Row]) -> _Row:
            """Return the row with its children nested, from the listing fold's tree."""
            if row.summary.status == "queued":
                parent = own_rows[row.summary.parent]
                return _Row(
                    parent.directory,
                    parent.repo_id,
                    row.summary.session_id,
                    row.summary.mode,
                    "queued",
                    "",
                    None,
                    False,
                    parent=parent.id,
                )
            own = own_rows[row.summary.session_id]
            return dataclasses.replace(
                own, children=tuple(tree(child, own_rows) for child in row.children)
            )

        session_rows: list[tuple[float, _Row]] = []
        for repo_id, summaries in summaries_by_repo.items():
            own_rows = rows_by_repo[repo_id]
            session_rows.extend(
                (row.group_last_activity, tree(row, own_rows))
                for row in listing.nested_rows(summaries)
            )
        session_rows.sort(key=lambda item: item[0], reverse=True)

        return [*(row for _mtime, row in session_rows), *self.machines]


def _live_rows(*, as_json: bool) -> _Live:
    """Return every live session and machine instance under the state base, one row each."""
    base = paths.state_base()
    rows_by_dir: dict[pathlib.Path, _Row] = {}
    summaries_by_dir: dict[pathlib.Path, listing.SessionSummary] = {}
    rows: list[_Row] = []
    if base.is_dir():
        for repo_dir in sorted(base.iterdir()):
            root = paths.repo_root_of_id(repo_dir.name)
            # An elided-hash id is not reversible to a path; the cell says so.
            where = str(root) if root is not None else None
            for bucket in layout.SESSION_BUCKETS:
                bucket_path = repo_dir / "sessions" / bucket
                if not bucket_path.is_dir():
                    continue
                for sdir in sorted(bucket_path.iterdir()):
                    real = sdir.resolve()
                    if not sdir.is_dir() or not process.worker_is_alive(sdir):
                        continue
                    summary = listing.summarize_session_dir(sdir)
                    summaries_by_dir[real] = summary
                    rows_by_dir[real] = _Row(
                        where,
                        repo_dir.name,
                        sdir.name,
                        summary.mode,
                        summary.status
                        if as_json
                        else format.status_label(summary.status, summary.detail),
                        str(summary.detail),
                        process.read_worker_pid(sdir),
                        process.frontend_is_live(sdir),
                        parent=summary.parent,
                        worktree=summary.worktree or None,
                    )
            # A machine instance is a live session too: its worker.pid sits at the instance root.
            machines = repo_dir / "machines"
            if machines.is_dir():
                for mdir in sorted(machines.iterdir()):
                    if not mdir.is_dir() or not process.worker_is_alive(mdir):
                        continue
                    machine = machine_state.summarize_machine_dir(mdir)
                    rows.append(
                        _Row(
                            where,
                            repo_dir.name,
                            mdir.name,
                            "machine",
                            machine.status
                            if as_json
                            else format.status_label(machine.status, machine.reason),
                            machine.reason,
                            process.read_worker_pid(mdir),
                            False,
                        )
                    )
    return _Live(
        rows=rows_by_dir,
        summaries=summaries_by_dir,
        machines=rows,
    )


def cmd_ps(*, as_json: bool = False, children: bool = False) -> int:
    """Print one row per live session: directory, id, mode, status, pid, front end, worktree.

    Liveness is the worker-pid rule every listing uses (a foreign-owned or reused pid reads
    dead). Live and queued children nest under the parent: folded into a count, or listed
    indented with `children`; the JSON row always nests them.

    Args:
        as_json: Print the rows as JSON.
        children: List each group's children.

    Returns:
        The exit code, 0.
    """
    rows = _live_rows(as_json=as_json).nested()
    if as_json:
        print(json.dumps([dataclasses.asdict(r) for r in rows], indent=2))
        return 0
    if not rows:
        print("no live agent6 sessions.")
        return 0
    headers = ("directory", "id", "mode", "status", "pid", "front-end", "worktree")
    cells: list[tuple[str, ...]] = []

    def emit(r: _Row, depth: int) -> None:
        """Append the row's cells, then its children's when listing them."""
        if depth:
            cells.append(r.cells(format.child_id_cell(r.id, depth)))
        else:
            folded = (
                f" ({format.child_count(len(r.children))})" if r.children and not children else ""
            )
            cells.append(r.cells(r.id + folded))
        if children:
            for child in r.children:
                emit(child, depth + 1)

    for r in rows:
        emit(r, 0)
    widths = [max(len(headers[i]), *(len(c[i]) for c in cells)) for i in range(len(headers))]
    print("  ".join(h.ljust(widths[i]) for i, h in enumerate(headers)).rstrip())
    for c in cells:
        print("  ".join(v.ljust(widths[i]) for i, v in enumerate(c)).rstrip())
    print(
        "\nattach with: cd <directory> && agent6 attach <id>"
        "  (a machine: agent6 machine status <id>;"
        " ? = directory not recoverable from the id)"
    )
    return 0

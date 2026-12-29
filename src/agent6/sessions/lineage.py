# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""Discover child sessions across imported records and live clone links."""

from __future__ import annotations

import contextlib
import json
import pathlib
from collections.abc import Collection

from agent6 import json_shape
from agent6.sessions import child_dispatch, layout, manifest, process


def fork_source(session_dir: pathlib.Path) -> pathlib.Path | None:
    """Find the session a fork was cut from, in the same bucket.

    Args:
        session_dir: The session's directory.

    Returns:
        The source's directory, or None when the manifest names no fork source.
    """
    try:
        parent = manifest.read_manifest(session_dir).forked_from_session_id
    except manifest.ManifestError:
        return None
    return session_dir.parent / parent if parent else None


def live_launch(session_dir: pathlib.Path) -> dict[str, object]:
    """Read the launch file of a child whose parent runs.

    A child that is resumed on its own, after its parent has ended, runs under none of it.

    Args:
        session_dir: The session's directory.

    Returns:
        The file's keys; {} for a session that no other dispatched, one whose parent has ended
        and one whose file cannot be read.
    """
    try:
        place = manifest.read_manifest(session_dir).parallel
    except manifest.ManifestError:
        return {}
    if place is None:
        return {}
    state = layout.layout_of(session_dir).state_dir
    parents = (layout.bucket_dir(state, b) / place.parent for b in layout.SESSION_BUCKETS)
    if not any(process.worker_is_alive(parent) for parent in parents):
        return {}
    path = layout.launch_dir(state, place.group) / f"child-{place.number}.json"
    try:
        launch = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return launch if json_shape.is_object(launch) else {}


def children_of(session_dir: pathlib.Path) -> tuple[pathlib.Path, ...]:
    """Find the sessions a session dispatched: every record lives in one repository's state.

    Args:
        session_dir: The dispatching session's directory.

    Returns:
        The children's dirs across every session bucket, in name order, ended ones included.
    """
    state = layout.layout_of(session_dir).state_dir
    found: dict[str, pathlib.Path] = {}
    for bucket in layout.SESSION_BUCKETS:
        directory = layout.bucket_dir(state, bucket)
        if not directory.is_dir():
            continue
        for child in sorted(directory.iterdir()):
            try:
                saved = manifest.read_manifest(child)
            except manifest.ManifestError:
                continue
            if saved.parallel is not None and saved.parallel.parent == session_dir.name:
                found[child.name] = child
    return tuple(found[key] for key in sorted(found))


def queued_children_of(session_dir: pathlib.Path) -> tuple[pathlib.Path, ...]:
    """Find the children a session's dispatch records hold for a free place.

    Args:
        session_dir: The dispatching session's directory.

    Returns:
        The dir each one's session takes, in dispatch order; a child that never ran has none yet.
        A record that cannot be read adds none.
    """
    state = layout.layout_of(session_dir).state_dir
    records: list[child_dispatch.DispatchRecord] = []
    for path in child_dispatch.records_dir(session_dir).glob("*.json"):
        with contextlib.suppress(child_dispatch.DispatchRecordError):
            records.append(child_dispatch.read_record(path))
    records.sort(key=lambda r: child_dispatch.order_key(r.identity, r.turn))
    found: list[pathlib.Path] = []
    for record in records:
        bucket = layout.EVIDENCE_BUCKET if record.source == "panel" else "runs"
        directory = layout.bucket_dir(state, bucket)
        found.extend(directory / child.session_id for child in record.children if child.queued)
    return tuple(found)


def descendants_of(session_dir: pathlib.Path) -> tuple[pathlib.Path, ...]:
    """Find descendants through live links and dead intermediaries, without revisiting a record.

    Args:
        session_dir: The ancestor directory.

    Returns:
        Descendants in parent-before-child order.
    """
    seen = {session_dir.resolve()}
    found: list[pathlib.Path] = []
    pending = list(children_of(session_dir))
    while pending:
        child = pending.pop(0)
        resolved = child.resolve()
        if resolved in seen:
            continue
        seen.add(resolved)
        found.append(child)
        pending.extend(children_of(child))
    return tuple(found)


def reviewer_records(state_dir: pathlib.Path, parents: Collection[str]) -> tuple[pathlib.Path, ...]:
    """Find the reviewers the named sessions dispatched.

    Reviewers have no top-level row, so whatever removes a parent removes its reviewers too.

    Args:
        state_dir: The repository's state dir.
        parents: The dispatching sessions' ids.

    Returns:
        The reviewer records, in name order.
    """
    directory = layout.bucket_dir(state_dir, layout.EVIDENCE_BUCKET)
    if not parents or not directory.is_dir():
        return ()
    found: list[pathlib.Path] = []
    for child in sorted(directory.iterdir()):
        try:
            saved = manifest.read_manifest(child)
        except manifest.ManifestError:
            continue
        if saved.parallel is not None and saved.parallel.parent in parents:
            found.append(child)
    return tuple(found)

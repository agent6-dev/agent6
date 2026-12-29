# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""Friendly session ids and prefix resolution.

An id is `<adjective>-<noun>-<suffix>`, the suffix six Crockford base32 characters: four
from a fresh ULID's timestamp tail (the low 20 bits of the millisecond, wrapping every 17
minutes) and two random. Nothing parses an id except the prefix resolver here.
"""

from __future__ import annotations

import os
import pathlib
from collections.abc import Sequence
from typing import Literal

from agent6 import paths, words
from agent6.graph import ulid
from agent6.sessions import layout, process
from agent6.vcs.git import ref_read

_CROCKFORD = "0123456789ABCDEFGHJKMNPQRSTVWXYZ"


class SessionIdError(Exception):
    """A user-supplied session id cannot be resolved.

    Attributes:
        no_match: Nothing matched the query. A caller with somewhere else to look (`attach`
            tries machine names next) falls through on this alone; every other refusal (an
            ambiguous prefix, a husk) reaches the operator.
    """

    def __init__(self, message: str, *, no_match: bool = False) -> None:
        """Record the message and whether nothing matched.

        Args:
            message: The refusal.
            no_match: Nothing matched the query.
        """
        super().__init__(message)
        self.no_match = no_match


def validate_explicit_session_id(session_id: str) -> str:
    """Refuse an explicit session id that cannot name both a directory and a git ref.

    Checked before any state is created: a separator or `..` would place state outside the
    state dir, and a name git's ref grammar rejects makes every commit's `update-ref` fail.
    Generated ids are safe by construction and skip this.

    Args:
        session_id: The `--session-id` value.

    Returns:
        The id unchanged.

    Raises:
        SessionIdError: The id is not a single path component or not a valid branch name.
    """
    if not layout.is_safe_session_id(session_id):
        raise SessionIdError(
            f"invalid --session-id {session_id!r}: must be a single name with no '/', '\\', or '..'"
        )
    if not ref_read.valid_branch_name(session_id):
        raise SessionIdError(
            f"invalid --session-id {session_id!r}: must be usable as a git branch name "
            "(no spaces or any of ~^:?*[\\, no '..' or '@{', "
            "no leading '-'/'.', no trailing '.' or '.lock')"
        )
    return session_id


def friendly_token() -> str:
    """Mint a fresh `<adj>-<noun>-<suffix>` token.

    A session directory is named through `unused_session_id`, which also checks the
    buckets; this is for any other readable unique string (an ACP connection, a group).

    Returns:
        The token.
    """
    rand = os.urandom(6)
    adj = words.ADJECTIVES[(rand[0] << 8 | rand[1]) % len(words.ADJECTIVES)]
    noun = words.NOUNS[(rand[2] << 8 | rand[3]) % len(words.NOUNS)]
    # Four timestamp chars, then two random ones for in-millisecond uniqueness.
    ts_part = ulid.new_ulid()[6:10]
    rnd_part = _CROCKFORD[rand[4] % 32] + _CROCKFORD[rand[5] % 32]
    return f"{adj}-{noun}-{ts_part}{rnd_part}"


def session_id_bucket(state_dir: pathlib.Path, session_id: str) -> str | None:
    """Return the bucket whose directory already holds the id, or None.

    Ids are one namespace across every bucket: every surface addresses a session by bare
    id, so an id living in two buckets is ambiguous everywhere.

    Args:
        state_dir: The repo's state dir.
        session_id: The id.

    Returns:
        The bucket name, or None when no bucket holds it.
    """
    for bucket in layout.SESSION_BUCKETS:
        if (layout.bucket_dir(state_dir, bucket) / session_id).exists():
            return bucket
    return None


def unused_session_id(state_dir: pathlib.Path, bucket: str) -> str:
    """Mint an id whose directory exists in no session bucket.

    Two ids minted in the same millisecond collide about once in 30 million.

    Args:
        state_dir: The repo's state dir.
        bucket: The bucket the id is destined for, named in the failure.

    Returns:
        The id.

    Raises:
        RuntimeError: Eight mints in a row collided.
    """
    for _ in range(8):
        candidate = friendly_token()
        if session_id_bucket(state_dir, candidate) is None:
            return candidate
    raise RuntimeError(
        f"could not mint an unused session id under {layout.bucket_dir(state_dir, bucket)}"
    )


def live_elsewhere(query: str, kind: Literal["session", "machine"] = "session") -> str:
    """Return the refusal of an id that is live in another directory, for the operator.

    `resolve_session` never names that directory: an MCP client reads its refusals.

    Args:
        query: The session id or prefix, or the machine's full name, that matched nothing in
            this directory.
        kind: What the command takes.

    Returns:
        The refusal, naming each directory; "" when no directory `agent6 ps` can name has a
        live match. A full id wins over the longer ids that start with it.
    """

    def matches(state: pathlib.Path) -> list[pathlib.Path]:
        if kind == "machine":
            return [d for d in layout.machines_root(state).glob("*") if d.name == query]
        return [match.session_dir for match in layout.session_matches(state, query)]

    live = [
        (root, found.name)
        for state in paths.state_base().glob("*")
        if (root := paths.repo_root_of_id(state.name)) is not None
        for found in matches(state)
        if process.worker_is_alive(found)
    ]
    roots = {root for root, name in live if name == query} or {root for root, _ in live}
    if not roots:
        return ""
    where = ", ".join(sorted(paths.home_contracted(str(root)) for root in roots))
    there = "there" if len(roots) == 1 else "in one of them"
    return f"{kind} {query!r} is live in {where}: run this command {there}"


def resolve_session(
    state_dir: pathlib.Path,
    query: str,
    *,
    buckets: Sequence[str] = layout.SESSION_BUCKETS,
    queued: Sequence[pathlib.Path] = (),
) -> layout.SessionLayout:
    """Resolve an id or prefix, preferring a parent over its own children and reviewers.

    A parent wins only over matches in its own bucket and over the read-only bucket, where
    its reviewers' records live under ids that extend its own.

    Args:
        state_dir: The repo's state dir.
        query: The id or prefix.
        buckets: The buckets to search.
        queued: The dirs children that wait to start will take, matched before they exist.

    Returns:
        The one matching session.

    Raises:
        SessionIdError: The query is empty or ambiguous, or, with `no_match` set, matches
            nothing; an ambiguous prefix never reads as "no such session".
    """
    if not query:
        raise SessionIdError("empty run id")
    matches = layout.session_matches(state_dir, query, buckets=buckets, queued=queued)
    if len(matches) > 1:
        shortest = min(matches, key=lambda match: len(match.session_id))
        if matches.count(shortest) == 1 and all(
            match.subdir in (shortest.subdir, layout.EVIDENCE_BUCKET)
            and match.session_id.startswith(shortest.session_id)
            for match in matches
        ):
            return shortest
        preview = ", ".join(f"{m.subdir}/{m.session_id}" for m in matches[:5])
        raise SessionIdError(f"run id {query!r} is ambiguous ({len(matches)} matches): {preview}")
    if not matches:
        raise SessionIdError(
            f"no session matches {query!r} (looked under {state_dir})."
            " `agent6 sessions` lists this repository's sessions.",
            no_match=True,
        )
    return matches[0]

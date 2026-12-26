# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""Hold conversation ids and the completed-call counts that decide `is_first_turn`.

Each actor's calls to one provider form a conversation; reviewers use panel id and reviewer index.
Its id is minted here, never derived from a path, a name or a host.
The ids and counts persist in `conversations.json` beside the session.
A resume continues the same conversations; a fork starts new ones.
"""

from __future__ import annotations

import dataclasses
import json
import pathlib
import threading
import uuid
from collections.abc import Callable

from agent6 import json_shape, kinds, portable
from agent6.providers import request_headers

FILE_NAME = "conversations.json"


@dataclasses.dataclass(slots=True)
class _Route:
    """One conversation.

    Attributes:
        id: The opaque id.
        completed: How many of its calls have completed.
        adapted: What its provider learned from a refusal; never persisted.
    """

    id: str
    completed: int = 0
    adapted: set[str] = dataclasses.field(default_factory=set)


def _route_key(actor: str, provider: str, call_context: kinds.CallContext | None) -> str:
    """Return the panel reviewer key or the actor and provider key."""
    if (
        call_context is not None
        and call_context.panel_id is not None
        and call_context.reviewer_index is not None
    ):
        return f"review:{call_context.panel_id}:{call_context.reviewer_index}"
    return f"{actor}@{provider}"


@dataclasses.dataclass(slots=True)
class Conversations:
    """A session's conversations, one per actor and provider or reviewer.

    Attributes:
        path: Where the state persists; None keeps it in memory for one process.
        is_subagent: The session is a child.
    """

    path: pathlib.Path | None = None
    is_subagent: bool = False
    _routes: dict[str, _Route] = dataclasses.field(default_factory=dict)
    _lock: threading.Lock = dataclasses.field(default_factory=threading.Lock)

    def __post_init__(self) -> None:
        """Load the persisted state; a missing or unreadable file starts empty."""
        if self.path is None or not self.path.is_file():
            return
        try:
            data: object = json.loads(self.path.read_text(encoding="utf-8"))
            routes = data.get("routes") if json_shape.is_object(data) else None
            if not json_shape.is_object(routes):
                return
            loaded: dict[str, _Route] = {}
            for key, route in routes.items():
                if not json_shape.is_object(route) or not (route_id := route.get("id")):
                    continue
                completed = route.get("completed", 0)
                if not isinstance(completed, (int, float, str)):
                    self._routes = {}
                    return
                loaded[key] = _Route(str(route_id), int(completed))
            self._routes = loaded
        except (OSError, ValueError, OverflowError):
            self._routes = {}

    def context(
        self,
        actor: str,
        provider: str,
        *,
        initiator: str,
        observe: Callable[[request_headers.RequestFacts], None] | None = None,
        call_context: kinds.CallContext | None = None,
    ) -> request_headers.RequestContext:
        """Return the context of one model call, minting the conversation on first use.

        Args:
            actor: The calling actor.
            provider: The provider entry's name.
            initiator: `user` or `agent`.
            observe: Receives each HTTP attempt's facts; None observes nothing.
            call_context: The call's identity; reviewers have separate conversations.

        Returns:
            The context.
        """
        with self._lock:
            key = _route_key(actor, provider, call_context)
            route = self._routes.get(key)
            if route is None:
                route = _Route(uuid.uuid4().hex)
                self._routes[key] = route
                self._persist()
            return request_headers.RequestContext(
                conversation_id=route.id,
                is_first_turn=route.completed == 0,
                is_subagent=self.is_subagent,
                initiator=initiator,
                observe=observe,
                call_context=call_context,
                adapted=route.adapted,
            )

    def completed(
        self, actor: str, provider: str, *, call_context: kinds.CallContext | None = None
    ) -> None:
        """Record one answered call of a conversation.

        Args:
            actor: The calling actor.
            provider: The provider entry's name.
            call_context: The answered call's identity.
        """
        with self._lock:
            route = self._routes.get(_route_key(actor, provider, call_context))
            if route is not None:
                route.completed += 1
                self._persist()

    def _persist(self) -> None:
        """Write the state under the lock; nothing without a path."""
        if self.path is not None:
            routes = {k: {"id": r.id, "completed": r.completed} for k, r in self._routes.items()}
            blob = json.dumps({"routes": routes}, indent=1).encode("utf-8")
            portable.atomic_write(self.path, blob)

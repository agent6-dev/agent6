# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""Load MCP definitions from one conversation's admitted tools."""

from __future__ import annotations

import dataclasses
from typing import TYPE_CHECKING, Any

import pydantic

from agent6.tools import mcp_catalog, mcp_client, results, schema, tool_errors

if TYPE_CHECKING:
    from agent6.tools import dispatch

NOT_OFFERED = "MCP tool not offered in this request"
_LIMIT = 5


class Identity(pydantic.BaseModel):
    """The spelling the server listed, before dots became underscores."""

    model_config = pydantic.ConfigDict(frozen=True, extra="forbid")

    origin: mcp_client.MCPOrigin
    server_name: str
    tool_name: str


type Catalog = dict[Identity, mcp_catalog.MCPToolDescriptor]


@dataclasses.dataclass(frozen=True, slots=True)
class Offer:
    """The names one request lets the model call and search, each in presentation order."""

    definitions: dict[str, Identity]
    searchable: dict[str, Identity] = dataclasses.field(default_factory=dict)

    def description(self) -> str:
        """Return the search description with qualified names in search order."""
        servers: dict[str, list[str]] = {}
        for name, key in self.searchable.items():
            servers.setdefault(key.server_name, []).append(name)
        lines = [f"{server}: {', '.join(names)}" for server, names in servers.items()]
        return "\n".join([schema.MCPSearchInput.TOOL_DESCRIPTION, *lines])


@dataclasses.dataclass(slots=True)
class State:
    """Keep first-load order separate from the names the current reply can call."""

    loaded: dict[Identity, None] = dataclasses.field(default_factory=dict)
    offer: Offer | None = None

    def prepare(self, catalog: Catalog, threshold: int) -> Offer:
        """Return and keep the offer until the next request."""
        if 0 < threshold < len(catalog):
            searchable = {
                catalog[key].qualified_name: key
                for key in sorted(catalog, key=lambda k: (k.server_name, catalog[k].qualified_name))
            }
            definitions = {catalog[k].qualified_name: k for k in self.loaded if k in catalog}
            self.offer = Offer(definitions, searchable)
        else:
            self.offer = Offer({d.qualified_name: k for k, d in catalog.items()})
        return self.offer

    def record(self, name: str, result: results.ToolResult) -> tuple[Identity, ...]:
        """Record the identities a completed call establishes, never the server's text.

        Args:
            name: The name the model called.
            result: The successful result of that call.

        Returns:
            The identities to carry with the result until the next snapshot.
        """
        if self.offer is None:
            return ()
        if name == schema.MCPSearchInput.TOOL_NAME and isinstance(result, results.MCPSearchResult):
            keys = tuple(self.offer.searchable[n] for n in result.loaded)
        elif name in self.offer.definitions:
            keys = (self.offer.definitions[name],)
        else:
            return ()
        self.loaded.update(dict.fromkeys(keys))
        return keys


def mcp_tool_search(ctx: dispatch.ToolContext, raw: dict[str, Any]) -> results.MCPSearchResult:
    """Match literal words against names and descriptions without contacting a server.

    Args:
        ctx: The call's offer and the live catalog reader.
        raw: The model's arguments.

    Returns:
        Up to five names, with an exact name first even on a repeat.

    Raises:
        ToolError: The request did not offer search.
        ValidationError: The arguments do not fit the schema.
    """
    offer = ctx.mcp.offer
    if offer is None or not offer.searchable:
        raise tool_errors.ToolError(NOT_OFFERED)
    query = schema.MCPSearchInput.model_validate(raw).query.strip()
    words = query.casefold().split()
    live = ctx.mcp_descriptors()
    matches: list[str] = []
    if offer.searchable.get(query) in live:
        matches.append(query)
    for name, key in offer.searchable.items():
        if name == query or key in ctx.mcp.loaded or key not in live:
            continue
        text = f"{name} {live[key].description}".casefold()
        if all(word in text for word in words):
            matches.append(name)
            if len(matches) > _LIMIT:
                break
    return results.MCPSearchResult(tuple(matches[:_LIMIT]), more=len(matches) > _LIMIT)

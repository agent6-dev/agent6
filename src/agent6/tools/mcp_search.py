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

    definitions: dict[str, Identity] = dataclasses.field(default_factory=dict)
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
    """One conversation's loads, in first-load order, beside the offer its last request made."""

    loaded: dict[Identity, None] = dataclasses.field(default_factory=dict)
    offer: Offer = dataclasses.field(default_factory=Offer)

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

    def record(self, name: str, result: results.ToolResult) -> None:
        """Load what a completed call names: the tools a search found, or the tool called.

        Args:
            name: The name the model called.
            result: The call's result, whose server text names nothing.
        """
        if isinstance(result, results.MCPSearchResult):
            self.loaded.update(dict.fromkeys(self.offer.searchable[n] for n in result.loaded))
        elif name in self.offer.definitions:
            self.loaded[self.offer.definitions[name]] = None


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
    if not offer.searchable:
        name = schema.MCPSearchInput.TOOL_NAME
        raise tool_errors.ToolError(f"not available ({name} was not offered in this request)")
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
            if len(matches) > schema.MCP_SEARCH_MAX:
                break
    return results.MCPSearchResult(
        tuple(matches[: schema.MCP_SEARCH_MAX]), more=len(matches) > schema.MCP_SEARCH_MAX
    )

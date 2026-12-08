"""The protocol revisions agent6 speaks and their per-request metadata."""

from __future__ import annotations

from typing import Any, Literal, get_args

from agent6 import __version__

VersionSetting = Literal[
    "auto", "2026-07-28", "2025-11-25", "2025-06-18", "2025-03-26", "2024-11-05"
]
PROTOCOL_VERSIONS: tuple[str, ...] = tuple(v for v in get_args(VersionSetting) if v != "auto")
_FIRST_STATELESS = "2026-07-28"


def stateless(version: str) -> bool:
    """Return whether the revision uses per-request metadata instead of a handshake."""
    return version >= _FIRST_STATELESS


HANDSHAKE_VERSIONS = tuple(v for v in PROTOCOL_VERSIONS if not stateless(v))
# The one revision with JSON-RPC batches.
BATCH_VERSION = "2025-03-26"
VERSION = "io.modelcontextprotocol/protocolVersion"
CLIENT_CAPABILITIES = "io.modelcontextprotocol/clientCapabilities"
CLIENT_INFO = "io.modelcontextprotocol/clientInfo"
# How long a stdio server gets to answer `server/discover` before agent6 tries the handshake.
DISCOVER_WAIT_S = 10.0
HEADER_MISMATCH = -32020
MISSING_CAPABILITY = -32021
UNSUPPORTED_VERSION = -32022


def client_info() -> dict[str, str]:
    """Return the implementation identity for either era."""
    return {"name": "agent6", "version": __version__}


def metadata(version: str) -> dict[str, Any]:
    """Return the revision, identity and empty capabilities for a stateless request."""
    return {VERSION: version, CLIENT_CAPABILITIES: {}, CLIENT_INFO: client_info()}

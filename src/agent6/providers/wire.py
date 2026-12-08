# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""Build the auth header and the request URL every provider dials.

Three knobs stay orthogonal: `backend` selects the wire dialect (the provider
modules own body shaping, parsing and SSE), `deployment` decides the URL shape and
whether the model id rides in the path or the body, and `auth` decides the header.
This is the one place a credential becomes a header and `base_url` becomes the URL
dialled, so the egress allow-list (derived from the same host) and the redaction
set stay honest.
"""

from __future__ import annotations

import re
from collections.abc import Iterator, Mapping
from typing import Any, Literal, cast
from urllib import parse

from agent6 import kinds
from agent6.providers import provider_types

Backend = Literal["anthropic", "openai", "chatgpt", "responses"]
Deployment = Literal["direct", "vertex", "azure"]
AuthStyle = Literal["x_api_key", "bearer", "api_key_header", "none"]

# RFC 7230 field-value bytes minus obs-text; real credentials (JWT, hex, base64) are ASCII.
_HEADER_SAFE_VALUE = re.compile(r"[\t\x20-\x7e]*")


def taken_settings(backend: str, extra_body: Mapping[str, object]) -> frozenset[str]:
    """Return the settings a provider's `extra_body` takes over for its calls.

    Args:
        backend: The provider's wire dialect.
        extra_body: The provider's extra request fields.

    Returns:
        The setting names, `effort`, `output_cap` or `temperature`, that agent6 then leaves out.
    """
    return frozenset(
        setting
        for setting in kinds.SETTING_WIRE_PATHS.get(backend, {})
        if taking_leaf(backend, extra_body, setting) is not None
    )


def taking_leaf(
    backend: str, extra_body: Mapping[str, object], setting: str
) -> tuple[tuple[str, ...], object] | None:
    """Return the `extra_body` leaf that takes a setting over, with its value.

    A leaf takes a setting when it lies on one of the setting's request paths
    (`kinds.SETTING_WIRE_PATHS`): the path itself, a table above it, or a key below it.

    Args:
        backend: The provider's wire dialect.
        extra_body: The provider's extra request fields.
        setting: `effort`, `output_cap` or `temperature`.

    Returns:
        The leaf's path and value, or None when `extra_body` leaves the setting to agent6.
    """
    paths = kinds.SETTING_WIRE_PATHS.get(backend, {}).get(setting, ())
    for leaf, value in _leaves(extra_body):
        if any(_on_one_path(leaf, tuple(path.split("."))) for path in paths):
            return leaf, value
    return None


def merge_extra_body(body: dict[str, Any], extra_body: Mapping[str, object]) -> None:
    """Merge a provider's `extra_body` into a request key by key at every depth.

    A table merges into agent6's table, so an empty one changes nothing; any other value
    replaces agent6's.

    Args:
        body: The request, updated in place.
        extra_body: The provider's extra request fields.
    """
    for key, value in extra_body.items():
        if not isinstance(value, Mapping):
            body[key] = value
            continue
        current = body.get(key)
        merged = dict(cast("dict[str, Any]", current)) if isinstance(current, dict) else {}
        merge_extra_body(merged, cast("Mapping[str, object]", value))
        if merged or isinstance(current, dict):
            body[key] = merged


def _leaves(
    table: Mapping[str, object], prefix: tuple[str, ...] = ()
) -> Iterator[tuple[tuple[str, ...], object]]:
    """Yield every leaf of a nested table with its path; an empty table holds none."""
    for key, value in table.items():
        path = (*prefix, key)
        if isinstance(value, Mapping):
            yield from _leaves(cast("Mapping[str, object]", value), path)
        else:
            yield path, value


def _on_one_path(a: tuple[str, ...], b: tuple[str, ...]) -> bool:
    """Return whether one path lies on the other: equal, or one a prefix of the other."""
    n = min(len(a), len(b))
    return a[:n] == b[:n]


def auth_header(style: AuthStyle, token: str) -> tuple[str, str] | None:
    """Turn a credential into its auth header.

    The name is lowercased here so callers and the transcript redaction set agree
    on the spelling. This is the one place a credential is checked header-safe,
    before a transport error could echo it.

    Args:
        style: The auth style.
        token: The credential; "" sends no header.

    Returns:
        The `(name, value)` pair, or None for the `none` style or an empty token.

    Raises:
        ProviderError: The token holds a control, newline or non-ASCII byte (the
            message never shows the value).
    """
    if style == "none" or not token:
        return None
    if not _HEADER_SAFE_VALUE.fullmatch(token):
        raise provider_types.ProviderError(
            "provider credential is not a valid HTTP header value: it holds a"
            " control character, newline, or non-ASCII byte (a stray newline"
            " from copy-paste is the usual cause). The value is not shown, to"
            " keep it out of logs."
        )
    if style == "bearer":
        return ("authorization", f"Bearer {token}")
    if style == "x_api_key":
        return ("x-api-key", token)
    if style == "api_key_header":
        return ("api-key", token)
    return None  # pragma: no cover - exhaustive over AuthStyle


def _merge_query(url: str, extra_query: dict[str, str]) -> str:
    """Return the URL with the extra query parameters merged in."""
    if not extra_query:
        return url
    parts = parse.urlsplit(url)
    query = dict(parse.parse_qsl(parts.query, keep_blank_values=True))
    query.update(extra_query)
    return parse.urlunsplit(parts._replace(query=parse.urlencode(query)))


def request_url(
    *,
    backend: Backend,
    deployment: Deployment,
    base_url: str,
    model: str,
    streaming: bool,
    extra_query: dict[str, str] | None = None,
) -> tuple[str, bool]:
    """Build the request URL and say whether the model id goes in the body.

    Args:
        backend: The wire dialect.
        deployment: The URL profile.
        base_url: The endpoint's base URL.
        model: The model or deployment id.
        streaming: Selects the streaming verb where the deployment has one.
        extra_query: Query parameters merged into the URL.

    Returns:
        `(url, model_in_body)`; when the model id rides in the URL path (Vertex
        `:rawPredict`, Azure `/deployments/{model}`) it must be left out of the body.
    """
    base = base_url.rstrip("/")
    # A path-carried id is quoted to one segment so it cannot reshape the URL off the base host.
    if deployment == "vertex" and backend == "anthropic":
        verb = "streamRawPredict" if streaming else "rawPredict"
        url, model_in_body = f"{base}/{parse.quote(model, safe='')}:{verb}", False
    elif deployment == "azure":
        # backend is validated to be "openai" for azure at config load.
        seg = parse.quote(model, safe="")
        url, model_in_body = f"{base}/openai/deployments/{seg}/chat/completions", False
    elif backend == "anthropic":
        url, model_in_body = f"{base}/messages", True
    elif backend in ("chatgpt", "responses"):
        url, model_in_body = f"{base}/responses", True
    else:
        url, model_in_body = f"{base}/chat/completions", True
    return _merge_query(url, extra_query or {}), model_in_body

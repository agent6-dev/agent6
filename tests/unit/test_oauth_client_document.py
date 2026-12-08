# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""The client file agent6 signs in with, `docs/oauth/client-v1.json`, pinned to the code.

A sign-in service that fetches client metadata documents reads the file at
`CLIENT_METADATA_URL`; one that registers clients gets the body `_register_dynamically` sends.
The two must describe one client.
"""

from __future__ import annotations

import json
import pathlib
from collections.abc import Mapping
from typing import Any

import httpx2

from agent6.providers import oauth_discovery, oauth_guard

_DOCS = pathlib.Path(__file__).resolve().parents[2] / "docs"
_FILE = _DOCS / "oauth" / "client-v1.json"


def _registration_request() -> dict[str, Any]:
    """Return the body dynamic registration sends."""
    sent: list[bytes] = []

    def sender(
        method: str,
        url: httpx2.URL,
        *,
        address: str | None,
        headers: Mapping[str, str],
        content: bytes | None = None,
        timeout_s: float = 30.0,
        trust_env: bool = False,
    ) -> httpx2.Response:
        sent.append(content or b"")
        return httpx2.Response(201, json={"client_id": "registered"})

    found = oauth_discovery.AuthServer(
        issuer="https://auth.example.com",
        authorization_endpoint="https://auth.example.com/authorize",
        token_endpoint="https://auth.example.com/token",
        registration_endpoint="https://auth.example.com/register",
        revocation_endpoint="",
        iss_supported=True,
        cimd_supported=False,
        auth_methods=("none",),
        scopes_supported=None,
    )
    guard = oauth_guard.Guard(resolve=lambda host, port: ["93.184.216.34"], sender=sender)
    assert oauth_discovery.register(found, guard).client_id == "registered"
    return json.loads(sent[0])


def test_the_published_client_file_describes_the_client_dynamic_registration_sends() -> None:
    document = json.loads(_FILE.read_text(encoding="utf-8"))
    request = _registration_request()
    assert document["client_id"] == oauth_discovery.CLIENT_METADATA_URL
    assert document["client_name"] == request["client_name"] == "agent6"
    assert document["redirect_uris"] == request["redirect_uris"] == [oauth_discovery.REDIRECT_URI]
    assert document["grant_types"] == request["grant_types"]
    # RFC 7591, section 2: a registration that names no response types uses `code` only.
    assert document["response_types"] == request.get("response_types", ["code"]) == ["code"]
    assert document["token_endpoint_auth_method"] == request["token_endpoint_auth_method"]
    assert document["token_endpoint_auth_method"] == "none"
    assert sorted(document) == [
        "client_id",
        "client_name",
        "grant_types",
        "redirect_uris",
        "response_types",
        "token_endpoint_auth_method",
    ]


def test_the_docs_site_serves_the_file_at_the_client_id() -> None:
    """The site publishes `docs/` at the host `docs/CNAME` names, so the path is the URL's."""
    host = (_DOCS / "CNAME").read_text(encoding="utf-8").strip()
    path = _FILE.relative_to(_DOCS).as_posix()
    assert f"https://{host}/{path}" == oauth_discovery.CLIENT_METADATA_URL

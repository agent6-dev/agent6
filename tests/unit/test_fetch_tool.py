# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""`fetch`: the one way a worker with no network reads a URL.

It is an egress channel a model drives, so every check here is a default-deny and the operator's
allow-list is what makes a read silent.
"""

from __future__ import annotations

import gzip
import pathlib
import socket
from collections.abc import Iterator
from typing import Any, override

import httpx2
import pytest

from agent6 import kinds, portable
from agent6.config import model as config_model
from agent6.tools import dispatch, fetch, operator_prompts, tool_errors
from agent6.ui.cli import steer_tty


class _Body(httpx2.SyncByteStream):
    """A streamed response body, fresh per response."""

    def __init__(self, data: bytes) -> None:
        self._data = data

    @override
    def __iter__(self) -> Iterator[bytes]:
        yield self._data


def _fetch_serving(
    monkeypatch: pytest.MonkeyPatch, *, headers: dict[str, str], content: bytes
) -> None:
    """Point `fetch` at an in-memory server answering one GET on a name that resolves public."""
    from agent6.tools import fetch as fetch_mod

    def _public(*_a: object, **_k: object) -> list[tuple[int, int, int, str, tuple[str, int]]]:
        return [(0, 0, 0, "", ("93.184.216.34", 443))]

    monkeypatch.setattr(socket, "getaddrinfo", _public)

    def _handler(_request: httpx2.Request) -> httpx2.Response:
        return httpx2.Response(200, headers=headers, stream=_Body(content))

    real_client = httpx2.Client

    def _client(**kwargs: Any) -> httpx2.Client:
        return real_client(transport=httpx2.MockTransport(_handler), **kwargs)

    monkeypatch.setattr(fetch_mod.httpx2, "Client", _client)


@pytest.mark.parametrize(
    "url",
    [
        "http://docs.python.org/3/",  # plaintext: a MITM would feed the model
        "file:///etc/passwd",
        "ftp://example.com/x",
        "/etc/passwd",
        "https:///nohost",
        # urlsplit itself refuses this one; the catch-all relabelled it "failed:", unlike a refusal.
        "https://[::1",
    ],
)
def test_only_https_with_a_host_is_fetched(url: str) -> None:
    with pytest.raises(fetch.FetchRefusedError):
        fetch.check_url(url)


@pytest.mark.parametrize(
    "host",
    [
        "127.0.0.1",  # a loopback admin port
        "169.254.169.254",  # the cloud metadata endpoint
        "10.0.0.1",
        "192.168.1.1",
        "[::1]",
        "[64:ff9b::a9fe:a9fe]",  # the metadata endpoint through a NAT64 translator
        "[::7f00:1]",  # a loopback in the IPv4-compatible form
    ],
)
def test_a_literal_address_off_the_public_internet_is_refused(host: str) -> None:
    """A literal address is refused before anyone is asked: SSRF is the whole threat."""
    with pytest.raises(fetch.FetchRefusedError, match="not a public address"):
        fetch.check_url(f"https://{host}/x")


# The second answer reaches 169.254.169.254 through a NAT64 translator.
@pytest.mark.parametrize("answer", ["127.0.0.1", "64:ff9b::a9fe:a9fe"])
def test_a_name_resolving_off_the_public_internet_is_refused(
    monkeypatch: pytest.MonkeyPatch, answer: str
) -> None:
    """A name resolves only inside `fetch`, behind the gate; a non-public answer is refused."""

    def _local(*_a: object, **_k: object) -> list[tuple[int, int, int, str, tuple[str, int]]]:
        return [(0, 0, 0, "", (answer, 443))]

    monkeypatch.setattr(socket, "getaddrinfo", _local)
    with pytest.raises(fetch.FetchRefusedError, match="not a public address"):
        fetch.fetch_url(fetch.check_url("https://localhost/x"))


def test_a_host_the_operator_never_named_is_asked_about(tmp_path: pathlib.Path) -> None:
    """The list is the standing approval; a host off it is the operator's call.

    The ask shows the parsed host plus the full path and query (a GET's exfil channel), never the
    raw URL.
    """
    asked: list[str] = []

    def _deny(request: operator_prompts.ApprovalRequest, /) -> operator_prompts.ApprovalAnswer:
        asked.append(request.prompt)
        return operator_prompts.ApprovalAnswer("no", "stdin")

    d = dispatch.ToolDispatcher(
        root=tmp_path,
        config=config_model.Config(),
        isolation="full",
        prompts=operator_prompts.OperatorPrompts(approver=_deny),
    )
    with pytest.raises(tool_errors.ToolDeniedError, match="fetch not approved"):
        d.dispatch("fetch", {"url": "https://example.com/x?k=v"})
    assert asked == ["Allow fetch: example.com /x?k=v"]


def test_an_allowed_host_is_never_prompted_for(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:

    def _loud(_request: operator_prompts.ApprovalRequest, /) -> operator_prompts.ApprovalAnswer:
        return pytest.fail("an allowed host must not prompt")

    def _fetched(checked: fetch.Checked) -> fetch.Fetched:
        return fetch.Fetched(
            url=str(checked.url), status=200, content_type="text/plain", body="hello"
        )

    monkeypatch.setattr(fetch, "fetch_url", _fetched)
    cfg = config_model.Config.model_validate({"sandbox": {"hosts": ["example.com"]}})
    d = dispatch.ToolDispatcher(
        root=tmp_path,
        config=cfg,
        isolation="full",
        prompts=operator_prompts.OperatorPrompts(approver=_loud),
    )
    assert d.dispatch("fetch", {"url": "https://example.com/x"}).to_wire()["body"] == "hello"


@pytest.mark.parametrize(
    ("url", "ascii_host"),
    [
        ("https://bücher.de/x", "xn--bcher-kva.de"),
        # The standard library's IDNA2003 spells this one `sseta.example.com`.
        ("https://ßeta.example.com/x", "xn--eta-4ka.example.com"),
    ],
)
def test_an_international_host_is_checked_in_the_form_the_request_sends(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, url: str, ascii_host: str
) -> None:
    """The listed entry, the name looked up, and the Host and SNI sent are one ASCII name."""
    looked_up: list[object] = []
    sent: list[httpx2.Request] = []

    def _resolve(host: object, port: int, **_k: object) -> list[tuple[Any, ...]]:
        looked_up.append(host)
        return [(0, 0, 0, "", ("93.184.216.34", port))]

    def _handler(request: httpx2.Request) -> httpx2.Response:
        sent.append(request)
        return httpx2.Response(200, headers={"content-type": "text/plain"}, stream=_Body(b"hi"))

    real_client = httpx2.Client

    def _client(**kwargs: Any) -> httpx2.Client:
        return real_client(transport=httpx2.MockTransport(_handler), **kwargs)

    monkeypatch.setattr(socket, "getaddrinfo", _resolve)
    monkeypatch.setattr(fetch.httpx2, "Client", _client)

    def _loud(_request: operator_prompts.ApprovalRequest, /) -> operator_prompts.ApprovalAnswer:
        return pytest.fail("a listed host must not prompt")

    cfg = config_model.Config.model_validate({"sandbox": {"hosts": [ascii_host]}})
    d = dispatch.ToolDispatcher(
        root=tmp_path,
        config=cfg,
        isolation="full",
        prompts=operator_prompts.OperatorPrompts(approver=_loud),
    )
    assert d.dispatch("fetch", {"url": url}).to_wire()["body"] == "hi"
    assert looked_up == [ascii_host]
    (request,) = sent
    assert request.url.host == "93.184.216.34"
    assert request.headers["host"] == ascii_host
    assert request.extensions["sni_hostname"] == ascii_host


def test_the_tool_is_hidden_when_commands_already_have_the_network(tmp_path: pathlib.Path) -> None:
    """With `sandbox.network = "host"` the worker can run curl, so `fetch` is not offered."""
    blocked = dispatch.ToolDispatcher(root=tmp_path, config=config_model.Config(), isolation="full")
    allowed = dispatch.ToolDispatcher(
        root=tmp_path,
        config=config_model.Config.model_validate({"sandbox": {"network": "host"}}),
        isolation="full",
    )
    assert "fetch" in blocked.available_tool_names()
    assert "fetch" not in allowed.available_tool_names()


def test_a_url_naming_one_host_and_dialling_another_is_refused() -> None:
    """Userinfo in a URL is refused: `@` chooses a credential and hides the real host."""
    with pytest.raises(fetch.FetchRefusedError, match="credentials"):
        fetch.check_url("https://docs.python.org@evil.example/exfil?k=SECRET")


def test_the_approval_prompt_shows_the_full_path_and_query() -> None:
    """The consent line carries the full path and query, a GET's exfiltration channel."""
    secret = "SECRET_EXFIL_TOKEN"
    long_path = "/" + "p" * 300
    prompt = fetch.check_url(f"https://example.com{long_path}?leak={secret}").prompt()
    assert secret in prompt, "the query string is the exfil channel; it must be shown"
    assert long_path in prompt, "a clipped path hides where the GET really goes"


def test_allowing_every_command_does_not_allow_the_network(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An "s" answered at a run_command prompt never auto-approves later fetches."""
    from agent6.sessions import event_log, ipc_approvals
    from agent6.ui.cli import interact

    session_dir = tmp_path / "run"
    (session_dir / "approvals").mkdir(parents=True)
    ipc_approvals.set_session_allow(session_dir, ipc_approvals.COMMAND_SCOPE)
    approve = operator_prompts.OperatorPrompts(
        approver=interact.build_approver(session_dir),
        journal=event_log.EventSink(session_dir / "logs.jsonl").emit,
        session_dir=session_dir,
    ).approve

    assert approve("Allow run_command: ls", scope=ipc_approvals.COMMAND_SCOPE).approved is True
    # away-mode deny, so the opted-out call refuses instead of polling for a front-end.
    ipc_approvals.set_away_mode(session_dir, "deny")
    assert approve("Allow fetch: evil.example /x").approved is False


def test_answering_allow_all_on_a_fetch_prompt_allows_no_commands(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An "a" typed at a fetch prompt grants nothing: the prompt asks again for what it offers."""
    from agent6.sessions import event_log, ipc_approvals
    from agent6.ui.cli import interact

    session_dir = tmp_path / "run"
    (session_dir / "approvals").mkdir(parents=True)
    shown: list[str] = []
    lines = iter(["a", "y", "a"])  # the first "allow all" meets a prompt that offers no such thing

    def _typed(prompt: str, **_kw: object) -> str:
        shown.append(prompt)
        return next(lines)

    monkeypatch.setattr(portable, "has_controlling_tty", lambda: True)
    monkeypatch.setattr(steer_tty, "tty_prompt", _typed)
    approve = operator_prompts.OperatorPrompts(
        approver=interact.build_approver(session_dir),
        journal=event_log.EventSink(session_dir / "logs.jsonl").emit,
        session_dir=session_dir,
    ).approve

    assert approve("Allow fetch: evil.example /x").approved
    assert not ipc_approvals.session_allow_set(session_dir, ipc_approvals.COMMAND_SCOPE)
    # The prompt never offered it: an "allow all" covering one call would lie about itself.
    approve("Allow run_command: ls", scope=ipc_approvals.COMMAND_SCOPE)
    assert "[y/N]" in shown[0] and "allow all" not in shown[0]
    assert "give one option: [y/N]: " in shown[1] and "allow all" not in shown[1]
    assert "allow all" in shown[2]


def test_a_hidden_fetch_cannot_still_be_dispatched(tmp_path: pathlib.Path) -> None:
    """Every hiding rule has a matching refusal in dispatch, so exposure and enforcement agree."""
    cfg = config_model.Config.model_validate({"sandbox": {"network": "host"}})
    d = dispatch.ToolDispatcher(root=tmp_path, config=cfg, isolation="full")
    assert "fetch" not in d.available_tool_names()
    with pytest.raises(tool_errors.ToolError, match="not available"):
        d.dispatch("fetch", {"url": "https://example.com/x"})


@pytest.mark.parametrize("isolation", ["partial", "none"])
def test_fetch_is_hidden_wherever_a_command_reaches_the_network(
    tmp_path: pathlib.Path, isolation: kinds.IsolationLevel
) -> None:
    """The rule reads the resolved isolation: only `full` has network namespaces."""
    d = dispatch.ToolDispatcher(
        root=tmp_path,
        config=config_model.Config.model_validate({"sandbox": {"network": "auto"}}),
        isolation=isolation,
    )
    assert "fetch" not in d.available_tool_names()
    with pytest.raises(tool_errors.ToolError, match="not available"):
        d.dispatch("fetch", {"url": "https://example.com/x"})


def test_a_plain_text_response_streams_back(monkeypatch: pytest.MonkeyPatch) -> None:
    _fetch_serving(monkeypatch, headers={"content-type": "text/plain"}, content=b"hello")
    got = fetch.fetch_url(fetch.check_url("https://example.com/x"))
    assert (got.status, got.body) == (200, "hello")


def test_a_compressed_response_is_refused_not_decoded(monkeypatch: pytest.MonkeyPatch) -> None:
    """A `Content-Encoding` other than identity is refused, never decoded.

    Httpx picks its decoder from the response header, so a hostile body expands before the size cap
    counts it (8 KiB of zstd measured out at 256 MiB in one chunk).
    """
    _fetch_serving(
        monkeypatch,
        headers={"content-type": "text/plain", "content-encoding": "gzip"},
        content=gzip.compress(b"a" * 4096),
    )
    with pytest.raises(fetch.FetchRefusedError, match="content-encoding"):
        fetch.fetch_url(fetch.check_url("https://example.com/x"))


def test_an_oversized_body_is_refused_while_it_arrives(monkeypatch: pytest.MonkeyPatch) -> None:
    _fetch_serving(
        monkeypatch, headers={"content-type": "text/plain"}, content=b"x" * (fetch.MAX_BYTES + 1)
    )
    with pytest.raises(fetch.FetchRefusedError, match="larger than"):
        fetch.fetch_url(fetch.check_url("https://example.com/x"))


def test_a_denied_fetch_never_touches_the_resolver(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A URL's host is not resolved before the gate approves the fetch.

    A DNS query for `<data>.attacker.example` delivers its label to that name's server: an egress
    channel no allow-list ever saw.
    """
    resolved: list[object] = []

    def _spy(*args: object, **kwargs: object) -> list[object]:
        resolved.append(args)
        raise OSError("the resolver must not be reached")

    monkeypatch.setattr(socket, "getaddrinfo", _spy)

    def _deny(_request: operator_prompts.ApprovalRequest, /) -> operator_prompts.ApprovalAnswer:
        return operator_prompts.ApprovalAnswer("no", "stdin")

    d = dispatch.ToolDispatcher(
        root=tmp_path,
        config=config_model.Config(),
        isolation="full",
        prompts=operator_prompts.OperatorPrompts(approver=_deny),
    )
    with pytest.raises(tool_errors.ToolDeniedError, match="fetch not approved"):
        d.dispatch("fetch", {"url": "https://payload.exfil.attacker.example/x"})
    assert resolved == []


def test_a_machine_state_gets_no_network(tmp_path: pathlib.Path) -> None:
    """`fetch` answers about its input; a page it fetched is not the operator's deliverable."""
    from agent6.tools import schema

    assert "fetch" in schema.mode_tools("run").names
    assert "fetch" in schema.mode_tools("ask").names
    assert "fetch" not in schema.mode_tools("machine").names
    assert "fetch" not in schema.mode_tools("read_only").names


def test_a_port_out_of_range_is_a_fetch_refusal_and_a_note_needs_a_30x() -> None:
    """`check_url` refuses an out-of-range port, and the redirect note rides only on a redirect."""
    from agent6.tools import results

    with pytest.raises(fetch.FetchRefusedError, match="cannot be read"):
        fetch.check_url("https://example.com:99999/x")
    created = results.FetchResult(
        url="https://x", status=201, content_type="text/plain", body="", location="/new"
    )
    assert "note" not in created.to_wire() and "location" not in created.to_wire()
    moved = results.FetchResult(
        url="https://x", status=302, content_type="text/plain", body="", location="/new"
    )
    assert "redirects are not followed" in moved.to_wire()["note"]


def test_an_over_long_label_is_a_fetch_refusal() -> None:
    """A label past 63 characters reads "does not resolve", not a tool failure."""
    with pytest.raises(fetch.FetchRefusedError, match="does not resolve"):
        fetch.fetch_url(fetch.check_url("https://" + "a" * 64 + ".example/x"))


def test_the_approval_line_names_a_port_other_than_443() -> None:
    """The consent line names the port: the operator consents to `h.example:8443`, not to a host."""
    assert fetch.check_url("https://h.example:8443/admin").prompt() == "h.example:8443 /admin"
    assert fetch.check_url("https://h.example/admin").prompt() == "h.example /admin"

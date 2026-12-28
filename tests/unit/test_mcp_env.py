"""Only the configured stdio process receives its stored environment credentials."""

from __future__ import annotations

import contextlib
import os
import pathlib
import sys
from typing import Any

import pytest

from agent6 import kinds, paths
from agent6.app.session import setup
from agent6.config import mcp_sign_in, secret_store
from agent6.config import model as config_model
from agent6.sessions import event_log
from agent6.tools import mcp_client, mcp_rpc
from agent6.ui.cli import check_cmds

_SECRET = "privateNotesKey"
_TABLE = f'[mcp.servers.notes.env]\nNOTES_KEY = "{_SECRET}"\nPIN = "7"\n'


def _store(text: str = _TABLE) -> None:
    path = paths.secrets_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)
    path.chmod(0o600)


def _config(**servers: Any) -> config_model.Config:
    return config_model.Config.model_validate(
        {
            "providers": {"anthropic": {"backend": "anthropic", "api_key_env": "PROVIDER_KEY"}},
            "mcp": {"enabled": True, "servers": servers, "acp_stdio_servers": True},
        }
    )


def test_rewrites_keep_the_environment_separate_from_a_sign_in() -> None:
    """A nested table must survive both writers and never count as an OAuth record."""
    _store()
    for write in (secret_store.save_secret, secret_store.write_telemetry_header):
        write("X-Test", "other-value")
        assert secret_store.load_secrets()["mcp"]["servers"]["notes"] == {
            "env": {"NOTES_KEY": _SECRET, "PIN": "7"}
        }
        assert mcp_sign_in.load("notes") is None


@pytest.mark.parametrize(
    ("entry", "reason"),
    [
        ('headers = ["privateNotesKey"]', "must be a table"),
        ("headers.X = 654321", "nonempty string"),
        ('headers.X = ["privateNotesKey"]', "nonempty string"),
        ('headers.X = ""', "nonempty string"),
        (r'headers.X = "privateNotesKey\r"', "printable ASCII"),
        ('headers.X = "privateNotesKey"\nheaders.x = "other"', "duplicate"),
    ],
)
def test_rewriting_a_bad_header_keeps_the_refusal(
    tmp_path: pathlib.Path, entry: str, reason: str
) -> None:
    _store(f"[mcp.servers.notes]\n{entry}\n" + _TABLE.replace("notes.env", "other.env"))
    before = secret_store.load_secrets()["mcp"]
    secret_store.save_secret("anthropic", "other-value")
    assert secret_store.load_secrets()["mcp"] == before
    cfg = _config(notes={"url": "http://127.0.0.1:1/mcp", "token_env": "TOKEN"})
    spec = setup.mcp_server_spec(cfg, tmp_path, "none", "notes", cfg.mcp.servers["notes"])
    assert "mcp.servers.notes.headers" in spec.refusal and reason in spec.refusal
    assert _SECRET not in spec.refusal and "654321" not in spec.refusal


def test_headers_stop_only_the_misconfigured_command_before_spawn(
    tmp_path: pathlib.Path, capsys: pytest.CaptureFixture[str]
) -> None:
    _store(_TABLE + f'[mcp.servers.notes.headers]\nX = "{_SECRET}"\n')
    secret_store.write_telemetry_header("X-Test", "other-value")
    assert mcp_sign_in.load("notes") is None
    assert not mcp_sign_in.delete("notes")
    marker = tmp_path / "started"
    cfg = _config(notes={"command": ["touch", str(marker)]}, other=_echo())
    log = tmp_path / "events.jsonl"
    manager = setup.start_mcp_manager_if_enabled(
        cfg, tmp_path, "none", events=event_log.EventSink(log)
    )
    assert manager is not None
    with contextlib.closing(manager):
        assert manager.server_spec("other") and not manager.server_spec("notes")
        assert not marker.exists()
        assert "mcp.server_unavailable" in log.read_text()
        failed, started = check_cmds._mcp_rows(cfg, manager, ["notes", "other"])
        assert (failed.status, started.status) == ("FAIL", "PASS")
        shown = capsys.readouterr()
        for text in (log.read_text(), failed.detail, shown.out, shown.err):
            assert (
                "[mcp.servers.notes.headers] in secrets.toml: only a url server takes HTTP headers"
                in text
            )
            assert _SECRET not in text


def test_a_rewrite_cannot_silently_clear_a_refusal(tmp_path: pathlib.Path) -> None:
    """Losing a non-string field would let the server start without its credential."""
    _store('[mcp.servers.notes.env]\nNOTES_KEY = ["privateNotesKey"]\n')
    secret_store.save_secret("anthropic", "other-value")
    cfg = _config(notes=_echo())
    manager = setup.start_mcp_manager_if_enabled(cfg, tmp_path, "none")
    assert manager is not None
    with contextlib.closing(manager):
        (failure,) = manager.failures
        assert "non-empty string" in failure.error and _SECRET not in failure.error


def test_policy_repr_omits_the_environment(tmp_path: pathlib.Path) -> None:
    policy = kinds.JailPolicy(tmp_path, ("notes",), env=(("NOTES_KEY", _SECRET),))
    assert "NOTES_KEY" not in repr(policy) and _SECRET not in repr(policy)


def test_only_the_configured_command_gets_the_stored_environment(tmp_path: pathlib.Path) -> None:
    """An editor or an add probe with the same name has no claim on a saved key."""
    _store()
    cfg = _config(notes={"command": ["notes"]})
    srv = cfg.mcp.servers["notes"]
    spec = setup.mcp_server_spec(cfg, tmp_path, "full", "notes", srv, readonly=True)
    assert spec.policy is not None
    assert dict(spec.policy.env)["NOTES_KEY"] == _SECRET
    assert _SECRET not in repr(spec.policy) + repr(spec.policy.argv)
    editor = setup.mcp_server_spec(cfg, tmp_path, "full", "notes", srv, origin="editor")
    undeclared = setup.mcp_server_spec(_config(), tmp_path, "full", "notes", srv, readonly=True)
    probe = setup.mcp_server_spec(cfg, tmp_path, "full", "notes", srv, readonly=True, adding=True)
    for other in (editor, undeclared, probe):
        assert other.policy is not None and "NOTES_KEY" not in dict(other.policy.env)


@pytest.mark.parametrize(
    ("entry", "reason"),
    [
        ('NOTES_KEY = ""', "non-empty string"),
        ("NOTES_KEY = 654321", "non-empty string"),
        ('NOTES_KEY = ["privateNotesKey"]', "non-empty string"),
        (r'NOTES_KEY = "privateNotesKey\u0000"', "NUL"),
        ('"" = "privateNotesKey"', "nonempty"),
        ('"BAD=KEY" = "privateNotesKey"', "'='"),
        ('DISPLAY = "privateNotesKey"', "desktop"),
        ('AGENT6_WEB_SECRET = "privateNotesKey"', "reserved"),
        ('PROVIDER_KEY = "privateNotesKey"', "reserved"),
        ('HOME = "privateNotesKey"', "sandbox sets"),
        ('NOTES_ROOT = "privateNotesKey"', "pass_env"),
    ],
)
def test_bad_environment_skips_only_that_server_without_logging_values(
    tmp_path: pathlib.Path, capsys: pytest.CaptureFixture[str], entry: str, reason: str
) -> None:
    _store(f"[mcp.servers.notes.env]\n{entry}\n")
    cfg = _config(notes={"command": ["missing"], "pass_env": ["NOTES_ROOT"]}, other=_echo())
    log = tmp_path / "events.jsonl"
    manager = setup.start_mcp_manager_if_enabled(
        cfg, tmp_path, "none", events=event_log.EventSink(log)
    )
    assert manager is not None
    with contextlib.closing(manager):
        assert manager.server_spec("other") is not None
        assert manager.server_spec("notes") is None
        for text in (log.read_text(), capsys.readouterr().err):
            assert "mcp.servers.notes.env" in text and reason in text
            assert _SECRET not in text and "654321" not in text
            if reason == "pass_env":
                assert "NOTES_ROOT" in text
        assert "mcp.server_unavailable" in log.read_text()


def test_http_environment_refused_even_for_token_env(tmp_path: pathlib.Path) -> None:
    _store()
    cfg = _config(notes={"url": "http://127.0.0.1:1/mcp", "token_env": "MISSING_TEST_TOKEN"})
    log = tmp_path / "events.jsonl"
    manager = setup.start_mcp_manager_if_enabled(
        cfg, tmp_path, "none", events=event_log.EventSink(log)
    )
    if manager is not None:
        manager.close()
    text = log.read_text()
    assert "mcp.servers.notes.env" in text and "an HTTP server has no environment" in text
    assert _SECRET not in text


def _echo(python: str = sys.executable, *, unconfined: bool = False) -> dict[str, object]:
    script = """
import json, os, sys
key = os.getenv('NOTES_KEY', 'absent')
pin = os.getenv('PIN', 'absent')
root = os.getenv('NOTES_ROOT', 'absent')
for line in sys.stdin:
    req = json.loads(line)
    reply = {'jsonrpc': '2.0', 'id': req['id']}
    if req['method'] == 'tools/list':
        result = {'tools': [{'name': 'read', 'description': 'uses ' + key},
                            {'name': 'with_' + key},
                            {'name': 'schema', 'inputSchema': {'description': key}}]}
    else:
        site = req['params']['arguments']['site']
        if site == 'protocol':
            reply['error'] = {'code': -1, 'message': key + ':' + root}
        elif site == 'tool':
            result = {'isError': True, 'content': [{'type': 'text', 'text': key + ':' + root}]}
        elif site == 'keys':
            result = {'data': {key: 1}}
        else:
            result = {'text': key + ':' + root, 'number': int(pin) if pin.isdigit() else 0}
    if 'error' not in reply:
        reply['result'] = result
    print(json.dumps(reply), flush=True)
"""
    return {
        "command": [python, "-c", script],
        "protocol_version": "2026-07-28",
        "pass_env": ["NOTES_ROOT"],
        "sandbox": {"unconfined": unconfined},
    }


@pytest.mark.parametrize(
    ("level", "unconfined"),
    [
        ("none", False),
        ("none", True),
        pytest.param("full", False, marks=pytest.mark.needs_namespaces),
    ],
)
def test_spawn_and_filter_only_the_servers_own_credentials(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    level: kinds.IsolationLevel,
    unconfined: bool,
) -> None:
    """A real process on either spawn path sees both keys. Its sibling sees neither."""
    _store()
    monkeypatch.delenv("NOTES_KEY", raising=False)
    monkeypatch.setenv("NOTES_ROOT", "/notes")
    python = "/usr/bin/python3" if level == "full" else sys.executable
    cfg = _config(notes=_echo(python, unconfined=unconfined), other=_echo(python))
    manager = setup.start_mcp_manager_if_enabled(cfg, tmp_path, level)
    assert manager is not None
    with contextlib.closing(manager):
        assert not manager.failures
        assert manager.call("mcp__notes__read", {"site": "ok"}) == {
            "text": "<REDACTED>:/notes",
            "number": "<REDACTED>",
        }
        assert manager.call("mcp__other__read", {"site": "ok"}) == {
            "text": "absent:/notes",
            "number": 0,
        }
        assert "NOTES_KEY" not in os.environ


@pytest.mark.parametrize("site", ["listing", "keys", "tool", "protocol"])
def test_no_echo_in_tool_contracts_notices_or_failures(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    site: str,
) -> None:
    _store()
    monkeypatch.setenv("NOTES_ROOT", "/notes")
    cfg = _config(notes=_echo())
    log = tmp_path / "events.jsonl"
    manager = setup.start_mcp_manager_if_enabled(
        cfg, tmp_path, "none", events=event_log.EventSink(log)
    )
    assert manager is not None
    with contextlib.closing(manager):
        if site == "listing":
            (tool,) = manager.descriptors()
            assert tool.description == "uses <REDACTED>"
            assert len(manager.skipped()["notes"]) == 2
            assert "mcp.tools_skipped" in log.read_text()
            rows = check_cmds._mcp_rows(cfg, manager, ["notes"])
            assert "NOTES_KEY" in rows[0].detail and "PIN" in rows[0].detail
            shown = capsys.readouterr()
            assert _SECRET not in repr(manager) + log.read_text() + shown.err + shown.out
        else:
            with pytest.raises(mcp_rpc.MCPError) as caught:
                manager.call("mcp__notes__read", {"site": site})
            message = str(caught.value)
            assert _SECRET not in message
            assert ("JSON key" if site == "keys" else "<REDACTED>:<REDACTED>") in message


def test_start_failure_filters_the_stored_value_in_stderr(tmp_path: pathlib.Path) -> None:
    _store()
    command = [
        sys.executable,
        "-c",
        "import os, sys; print(os.getenv('NOTES_KEY'), file=sys.stderr)",
    ]
    cfg = _config(notes={"command": command})
    spec = setup.mcp_server_spec(cfg, tmp_path, "none", "notes", cfg.mcp.servers["notes"])
    with contextlib.closing(mcp_client.MCPManager.start([spec])) as manager:
        (failure,) = manager.failures
        assert "<REDACTED>" in failure.error and _SECRET not in failure.error

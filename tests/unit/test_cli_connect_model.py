# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""Tests for `agent6 connect` / `agent6 model` / `agent6 config` CLI flows."""

from __future__ import annotations

import dataclasses
import io
import json
import pathlib
import stat
import subprocess
import sys
import time
import tomllib
from collections.abc import Callable

import httpx2
import pytest

from agent6 import paths
from agent6.app.session import setup as session_setup
from agent6.config import layer, provider_config, secret_store
from agent6.models import cache
from agent6.providers import oauth, oauth_chatgpt, oauth_protocol, provider_types, transport
from agent6.ui.cli import common, connect_oauth
from agent6.ui.cli import entry as cli_entry
from agent6.ui.cli import model as modelmod
from tests import provider_endpoint

_REAL_PROBE = cache.probe_provider_key


@pytest.fixture
def iso(monkeypatch: pytest.MonkeyPatch, tmp_path: pathlib.Path) -> pathlib.Path:
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "g"))
    monkeypatch.chdir(tmp_path)
    # An interactive terminal by default: the masked-input path runs only when stdin is a TTY.
    monkeypatch.setattr("sys.stdin.isatty", lambda: True)
    # The post-save key probe is stubbed so no test makes a network call; probe tests re-patch it.
    monkeypatch.setattr(
        "agent6.models.cache.probe_provider_key",
        lambda *a, **k: cache.KeyProbeResult(  # pyrefly: ignore[implicit-any-lambda]
            ok=True, status="ok", detail="provider returned 1 models"
        ),
    )
    return tmp_path / "g"


def test_connect_stores_key_and_provider_and_never_execs(
    iso: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: pathlib.Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setattr("sys.stdin", io.StringIO("sk-ant-FAKE\n"))
    # Security: connect must NEVER run a subprocess (no remote-supplied command).
    calls: list[object] = []

    def _record_run(*args: object, **kwargs: object) -> None:
        calls.append(args)

    monkeypatch.setattr("subprocess.run", _record_run)

    rc = cli_entry.main(["connect", "anthropic"])
    assert rc == 0

    sp = tmp_path / "g" / "agent6" / "secrets.toml"
    assert sp.is_file()
    assert stat.S_IMODE(sp.stat().st_mode) == 0o600
    assert secret_store.resolve_api_key("anthropic", None) == "sk-ant-FAKE"

    gc = (tmp_path / "g" / "agent6" / "config.toml").read_text(encoding="utf-8")
    assert "[providers.anthropic]" in gc
    assert calls == []
    assert "agent6 model default anthropic/<model>" in capsys.readouterr().out
    assert cli_entry.main(["model", "default", "anthropic/claude-x"]) == 0
    configured = tomllib.loads(paths.global_config_path().read_text())
    assert configured["models"] == {"default": {"model": "anthropic/claude-x"}}


def test_connect_openai_writes_the_responses_endpoint(
    iso: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The OpenAI preset uses the Responses tools and reasoning wire."""
    monkeypatch.setattr("sys.stdin", io.StringIO("sk-test\n"))
    _scripted_input(monkeypatch, "")
    assert cli_entry.main(["connect", "openai"]) == 0
    entry = tomllib.loads(paths.global_config_path().read_text())["providers"]["openai"]
    assert entry == {"backend": "responses", "base_url": "https://api.openai.com/v1"}


def test_connect_preserves_hand_edited_provider_keys(
    iso: pathlib.Path, monkeypatch: pytest.MonkeyPatch, tmp_path: pathlib.Path
) -> None:
    """Re-running connect for a key rotation keeps the operator's hand-added sibling keys."""
    gc = tmp_path / "g" / "agent6" / "config.toml"
    gc.parent.mkdir(parents=True, exist_ok=True)
    gc.write_text(
        "[providers.openrouter]\n"
        'backend = "openai"\n'
        'base_url = "https://openrouter.ai/api/v1"\n'
        "# hand-added\n"
        "http_timeout_s = 120\n"
        'extra_body = { provider = { sort = "throughput" } }\n',
        encoding="utf-8",
    )
    monkeypatch.setattr("sys.stdin", io.StringIO("sk-or-FAKE\n"))
    monkeypatch.setattr("builtins.input", lambda prompt="": "")  # accept the preset base_url
    rc = cli_entry.main(["connect", "openrouter"])
    assert rc == 0
    text = gc.read_text(encoding="utf-8")
    assert "[providers.openrouter]" in text
    assert 'backend = "openai"' in text
    assert "http_timeout_s = 120" in text
    assert "extra_body" in text
    assert "# hand-added" in text


def test_config_set_changes_the_backend_of_a_complete_entry(iso: pathlib.Path) -> None:
    """Changing to Responses validates the entry with its configured URL."""
    gc = paths.global_config_path()
    gc.parent.mkdir(parents=True)
    gc.write_text('[providers.p]\nbackend = "openai"\nbase_url = "http://localhost:8000"\n')
    assert cli_entry.main(["config", "set", "providers.p.backend", "responses"]) == 0
    assert tomllib.loads(gc.read_text())["providers"]["p"]["backend"] == "responses"


_AZURE_BLOCK = (
    "[providers.az]\n"
    'backend = "openai"\n'
    'deployment = "azure"\n'
    'base_url = "https://res.openai.azure.com"\n'
    'extra_query = { "api-version" = "2024-10-21" }\n'
)


def _scripted_input(monkeypatch: pytest.MonkeyPatch, *answers: str) -> list[str]:
    """Answer each `input()` prompt in turn.

    Args:
        monkeypatch: The test's patcher.
        *answers: The replies, one per prompt.

    Returns:
        The prompts as asked, filled in as the run goes.
    """
    prompts: list[str] = []
    replies = iter(answers)

    def answer(prompt: str = "") -> str:
        prompts.append(prompt)
        return next(replies)

    monkeypatch.setattr("builtins.input", answer)
    return prompts


@pytest.mark.parametrize(
    ("block", "host"),
    [
        (_AZURE_BLOCK, "https://res.openai.azure.com"),
        (_AZURE_BLOCK + "[budget]\nbogus_key = 1\n", "https://res.openai.azure.com"),
        ("", "https://api.openai.com/v1"),
        (
            '[providers.az]\nbackend = "anthropic"\nbase_url = "https://proxy.example/v1"\n',
            "https://api.openai.com/v1",
        ),
    ],
    ids=["existing", "broken-config", "new", "format-change"],
)
def test_enter_at_the_base_url_prompt_keeps_the_url_it_shows(
    iso: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: pathlib.Path,
    block: str,
    host: str,
) -> None:
    """Enter at the base URL prompt keeps the URL the prompt shows, and the key check probes it.

    Over an existing block the prompt showed `https://api.openai.com/v1` while Enter kept the
    block's own host, and the key check probed the generic host.
    """
    if block:
        gc = iso / "agent6" / "config.toml"
        gc.parent.mkdir(parents=True)
        gc.write_text(block, encoding="utf-8")
    prompts = _scripted_input(monkeypatch, "openai", "", "")
    monkeypatch.setattr("sys.stdin", io.StringIO("sk-az\n"))
    probed: list[str] = []

    def probe(entry: provider_config.OpenAIProviderEntry, api_key: str) -> cache.KeyProbeResult:
        probed.append(entry.base_url)
        return cache.KeyProbeResult(ok=True, status="ok", detail="provider accepted the key")

    monkeypatch.setattr("agent6.models.cache.probe_provider_key", probe)
    assert cli_entry.main(["connect", "az"]) == 0
    saved = tomllib.loads(paths.global_config_path().read_text())["providers"]["az"]
    assert (prompts[1], saved.get("base_url", "https://api.openai.com/v1"), probed) == (
        f"Base URL [{host}]: ",
        host,
        [] if "bogus_key" in block else [host],
    )


@pytest.mark.parametrize("broken", [False, True])
def test_enter_at_the_backend_prompt_keeps_an_existing_blocks_format(
    iso: pathlib.Path, monkeypatch: pytest.MonkeyPatch, tmp_path: pathlib.Path, broken: bool
) -> None:
    """Enter at the backend prompt keeps an existing block's format, which the prompt shows.

    The prompt offered `anthropic`, so Enter refused the azure block.
    """
    gc = iso / "agent6" / "config.toml"
    gc.parent.mkdir(parents=True)
    gc.write_text(_AZURE_BLOCK + ("[budget]\nbogus_key = 1\n" if broken else ""), encoding="utf-8")
    prompts = _scripted_input(monkeypatch, "", "", "")
    monkeypatch.setattr("sys.stdin", io.StringIO("sk-az\n"))
    rc = cli_entry.main(["connect", "az"])
    backend = tomllib.loads(gc.read_text())["providers"]["az"]["backend"]
    assert (rc, backend, prompts[0]) == (
        0,
        "openai",
        "Backend for 'az' (anthropic/openai/chatgpt/responses/claude_code) [openai]: ",
    )


@pytest.mark.parametrize("to_repo", [False, True])
@pytest.mark.parametrize("replacement", ["", "https://api.openai.com/v1"])
def test_connect_checks_effective_host_after_target_layer_edit(
    iso: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: pathlib.Path,
    capsys: pytest.CaptureFixture[str],
    to_repo: bool,
    replacement: str,
) -> None:
    """The prompt offers the URL a run reads; a value the repo layer keeps over the target is said.

    Enter writes the shown URL to the target unless the target holds it; the probe follows the
    effective value. Writing the global file under a repo override wrote nothing and said nothing.
    """
    global_path = paths.global_config_path()
    repo_path = paths.repo_config_path(tmp_path)
    for path, host in ((global_path, "global"), (repo_path, "repo")):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            f'[providers.custom]\nbackend = "openai"\nbase_url = "https://{host}.example/v1"\n'
        )
    prompts = _scripted_input(monkeypatch, "", replacement, "")
    monkeypatch.setattr("sys.stdin", io.StringIO("sk-test\n"))
    monkeypatch.setattr(cache, "probe_provider_key", _REAL_PROBE)
    requested: list[str] = []

    def get(method: str, url: str, **kwargs: object) -> httpx2.Response:
        requested.append(url)
        return httpx2.Response(200, json={"data": [{"id": "model"}]})

    monkeypatch.setattr(transport, "http_request", get)
    assert cli_entry.main(["connect", "custom", *(["--repo"] if to_repo else [])]) == 0
    out = capsys.readouterr().out
    assert prompts[1] == "Base URL [https://repo.example/v1]: "
    notice = (
        "note: the repo config sets base_url = https://repo.example/v1, above the global config"
        " this command writes; a run here keeps reading it."
    )
    assert (notice in out) is bool(replacement and not to_repo)
    shown = replacement or "https://repo.example/v1"
    for path, host in ((global_path, "global"), (repo_path, "repo")):
        expected = shown if (path == repo_path) == to_repo else f"https://{host}.example/v1"
        assert tomllib.loads(path.read_text())["providers"]["custom"] == {
            "backend": "openai",
            "base_url": expected,
        }
    assert ("already holds" in out) is (to_repo and not replacement)
    effective_url = replacement if replacement and to_repo else "https://repo.example/v1"
    assert requested == [effective_url + "/models"]


def test_connect_says_when_a_typed_url_is_kept_out_by_the_repo_layer(
    iso: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: pathlib.Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Global and repo held the same URL, so no notice said the typed one never reaches a run."""
    same = '[providers.custom]\nbackend = "openai"\nbase_url = "https://same.example/v1"\n'
    for path in (paths.global_config_path(), paths.repo_config_path(tmp_path)):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(same)
    _scripted_input(monkeypatch, "", "https://typed.example/v1", "")
    monkeypatch.setattr("sys.stdin", io.StringIO("sk-test\n"))
    assert cli_entry.main(["connect", "custom"]) == 0
    out = capsys.readouterr().out
    assert (
        "note: the repo config sets base_url = https://same.example/v1, above the global config"
        " this command writes; a run here keeps reading it." in out
    )
    saved = tomllib.loads(paths.global_config_path().read_text())["providers"]["custom"]
    assert saved["base_url"] == "https://typed.example/v1"


def test_a_broken_config_still_offers_the_default_url_for_a_bare_openai_block(
    iso: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """With the config not loading, a block without base_url offered `Base URL []`; Enter failed."""
    gc = paths.global_config_path()
    gc.parent.mkdir(parents=True)
    gc.write_text('[providers.az]\nbackend = "openai"\n[budget]\nbogus_key = 1\n')
    prompts = _scripted_input(monkeypatch, "", "")
    monkeypatch.setattr("sys.stdin", io.StringIO("sk-az\n"))
    assert cli_entry.main(["connect", "az"]) == 0
    assert prompts[-1] == "Base URL [https://api.openai.com/v1]: "
    saved = tomllib.loads(gc.read_text())["providers"]["az"]
    assert "base_url" not in saved


def test_connect_writes_a_repo_only_providers_url_to_the_global_file(
    iso: pathlib.Path, monkeypatch: pytest.MonkeyPatch, tmp_path: pathlib.Path
) -> None:
    """A provider only the repo config held got a global block with no URL: Enter wrote nothing."""
    repo_path = paths.repo_config_path(tmp_path)
    repo_path.parent.mkdir(parents=True, exist_ok=True)
    repo_path.write_text(
        '[providers.custom]\nbackend = "openai"\nbase_url = "https://repo.example/v1"\n'
    )
    _scripted_input(monkeypatch, "", "", "")
    monkeypatch.setattr("sys.stdin", io.StringIO("sk-test\n"))
    assert cli_entry.main(["connect", "custom"]) == 0
    saved = tomllib.loads(paths.global_config_path().read_text())["providers"]["custom"]
    assert saved == {"backend": "openai", "base_url": "https://repo.example/v1"}


def test_a_preset_name_keeps_an_existing_blocks_other_format(
    iso: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """`connect claude` over an anthropic-format `[providers.claude]` rewrote it to claude_code."""
    gc = paths.global_config_path()
    gc.parent.mkdir(parents=True)
    gc.write_text('[providers.claude]\nbackend = "anthropic"\n')
    prompts = _scripted_input(monkeypatch, "")
    monkeypatch.setattr("sys.stdin", io.StringIO("sk-ant\n"))
    assert cli_entry.main(["connect", "claude"]) == 0
    assert prompts == [
        "Backend for 'claude' (anthropic/openai/chatgpt/responses/claude_code) [anthropic]: "
    ]
    assert tomllib.loads(gc.read_text())["providers"]["claude"] == {"backend": "anthropic"}
    assert "already holds these values" in capsys.readouterr().out


def test_logout_reads_the_blocks_format_not_the_preset_name(
    iso: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """`--logout` on a custom-named claude_code block said "No stored credentials"."""
    gc = paths.global_config_path()
    gc.parent.mkdir(parents=True)
    gc.write_text('[providers.cc]\nbackend = "claude_code"\n')
    assert cli_entry.main(["connect", "cc", "--logout"]) == 2
    assert "claude auth logout" in capsys.readouterr().err


def test_connect_over_a_non_table_provider_entry_does_not_crash(
    iso: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """A `providers.az` that is a string, not a table, crashed the broken-config fallback."""
    gc = paths.global_config_path()
    gc.parent.mkdir(parents=True)
    gc.write_text('[providers]\naz = "bad"\n')
    _scripted_input(monkeypatch, "openai", "")
    monkeypatch.setattr("sys.stdin", io.StringIO("sk-az\n"))
    rc = cli_entry.main(["connect", "az"])
    err = capsys.readouterr().err
    assert rc == 2
    assert "providers.az" in err and "Traceback" not in err


def test_connect_auth_none_skips_key_check(
    iso: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """An auth-none block cannot validate a key it never sends."""
    gc = paths.global_config_path()
    gc.parent.mkdir(parents=True)
    gc.write_text('[providers.local]\nbackend = "openai"\nauth_style = "none"\n')
    _scripted_input(monkeypatch, "", "", "")
    monkeypatch.setattr("sys.stdin", io.StringIO("sk-test\n"))
    monkeypatch.setattr(cache, "probe_provider_key", _REAL_PROBE)
    requested: list[str] = []

    def get(method: str, url: str, **kwargs: object) -> httpx2.Response:
        requested.append(url)
        return httpx2.Response(200, json={"data": [{"id": "model"}]})

    monkeypatch.setattr(transport, "http_request", get)
    assert cli_entry.main(["connect", "local"]) == 0
    out = capsys.readouterr().out
    assert requested == []
    assert "Key validated" not in out
    assert "(key check skipped: auth_style 'none' sends no key)" in out


def test_connect_validates_key_and_reports_ok(
    iso: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr("sys.stdin", io.StringIO("sk-ant-REAL\n"))
    rc = cli_entry.main(["connect", "anthropic"])  # iso stubs the probe -> ok
    assert rc == 0
    out = capsys.readouterr().out
    assert "Checking the key against the provider" in out
    assert "Key validated" in out


def test_connect_warns_when_provider_rejects_key(
    iso: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr("sys.stdin", io.StringIO("sk-ant-BAD\n"))
    monkeypatch.setattr(
        "agent6.models.cache.probe_provider_key",
        lambda *a, **k: cache.KeyProbeResult(ok=False, status="auth_failed", detail="HTTP 401"),  # pyrefly: ignore[implicit-any-lambda]
    )
    rc = cli_entry.main(["connect", "anthropic"])
    assert rc == 0  # the key is saved anyway; the warning is advisory
    err = capsys.readouterr().err
    assert "REJECTED this key" in err
    assert "HTTP 401" in err
    # The key was still written (the user may fix it later).
    assert secret_store.resolve_api_key("anthropic", None) == "sk-ant-BAD"


def test_connect_no_verify_skips_the_probe(
    iso: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr("sys.stdin", io.StringIO("sk-ant-REAL\n"))

    def _boom(*_a: object, **_k: object) -> cache.KeyProbeResult:
        raise AssertionError("--no-verify must not probe the provider")

    monkeypatch.setattr("agent6.models.cache.probe_provider_key", _boom)
    rc = cli_entry.main(["connect", "anthropic", "--no-verify"])
    assert rc == 0
    assert "Checking the key" not in capsys.readouterr().out


def test_connect_non_tty_reads_plain_input_without_getpass(
    iso: pathlib.Path, monkeypatch: pytest.MonkeyPatch, tmp_path: pathlib.Path
) -> None:
    # With no controlling terminal the key is one line of stdin, never getpass.
    def _boom(*_a: object, **_k: object) -> str:
        raise AssertionError("getpass must not be called on the non-TTY path")

    monkeypatch.setattr("getpass.getpass", _boom)
    monkeypatch.setattr("sys.stdin", io.StringIO("sk-ant-PIPED\n"))

    rc = cli_entry.main(["connect", "anthropic"])
    assert rc == 0
    assert secret_store.resolve_api_key("anthropic", None) == "sk-ant-PIPED"


def test_connect_rejects_non_bare_key_provider_name(
    iso: pathlib.Path, tmp_path: pathlib.Path, capsys: pytest.CaptureFixture[str]
) -> None:
    # A name with a space would corrupt `[providers.<name>]`; rejected before any write.
    rc = cli_entry.main(["connect", "my provider"])
    assert rc == 2
    err = capsys.readouterr().err
    assert "not a valid TOML bare key" in err
    # Nothing was written.
    assert not (tmp_path / "g" / "agent6" / "config.toml").exists()
    assert not (tmp_path / "g" / "agent6" / "secrets.toml").exists()


def test_connect_prints_post_entry_key_summary(
    iso: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    # Off a terminal nothing shows while typing, so the helper prints the length captured.
    monkeypatch.setattr("sys.stdin", io.StringIO("sk-ant-0123456789wxyz\n"))
    rc = cli_entry.main(["connect", "anthropic"])
    assert rc == 0
    out = capsys.readouterr().out
    assert "Captured key: 21 chars." in out
    assert "wxyz" not in out  # no fragment of the key reaches the terminal
    # The key itself is never echoed in full.
    assert "sk-ant-0123456789wxyz" not in out


def test_connect_short_key_summary_omits_tail(
    iso: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr("sys.stdin", io.StringIO("short\n"))
    rc = cli_entry.main(["connect", "anthropic"])
    assert rc == 0
    out = capsys.readouterr().out
    assert "Captured key: 5 chars." in out
    assert "ending" not in out


def test_connect_masked_echo_skips_summary(
    iso: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    # On a terminal the key shows as stars while typing, so no summary follows.
    monkeypatch.setattr("sys.stdin.isatty", lambda: True)
    monkeypatch.setattr(
        "agent6.ui.cli.connect.common.read_secret", lambda prompt="": "sk-ant-0123456789wxyz"
    )
    rc = cli_entry.main(["connect", "anthropic"])
    assert rc == 0
    out = capsys.readouterr().out
    assert "Captured key:" not in out


def test_connect_local_endpoint_no_key(
    iso: pathlib.Path, monkeypatch: pytest.MonkeyPatch, tmp_path: pathlib.Path
) -> None:
    monkeypatch.setattr("sys.stdin", io.StringIO("\n"))
    monkeypatch.setattr("builtins.input", lambda prompt="": "")  # accept default base_url
    rc = cli_entry.main(["connect", "ollama"])
    assert rc == 0
    gc = (tmp_path / "g" / "agent6" / "config.toml").read_text(encoding="utf-8")
    assert "[providers.ollama]" in gc
    # No key entered -> no secrets file required.
    assert not (tmp_path / "g" / "agent6" / "secrets.toml").is_file()


def test_a_blank_key_keeps_the_saved_key_and_says_so(
    iso: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """A blank said "blank for none" and "assuming an unauthenticated/local endpoint"."""
    secret_store.save_secret("ollama", "sk-saved")
    monkeypatch.setattr("sys.stdin", io.StringIO("\n"))
    monkeypatch.setattr("builtins.input", lambda prompt="": "")  # accept default base_url
    assert cli_entry.main(["connect", "ollama"]) == 0
    output = capsys.readouterr()
    assert "input masked, blank keeps the key from secrets.toml" in output.err
    assert "No key entered; the key from secrets.toml stays in use." in output.out
    assert "unauthenticated" not in output.out
    assert secret_store.resolve_api_key("ollama", None) == "sk-saved"


@pytest.mark.parametrize("backend", ["openai", "anthropic"])
def test_a_blank_key_reads_the_credential_a_run_sends(
    iso: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    backend: str,
) -> None:
    """An env key read "blank for none"; a keyless Anthropic endpoint read as unusable."""
    config = paths.global_config_path()
    config.parent.mkdir(parents=True, exist_ok=True)
    auth = 'api_key_env = "CST_BLANK_KEY"' if backend == "openai" else 'auth_style = "none"'
    config.write_text(
        f'[providers.work]\nbackend = "{backend}"\nbase_url = "http://127.0.0.1:1"\n{auth}\n'
    )
    monkeypatch.setenv("CST_BLANK_KEY", "sk-env-key")
    monkeypatch.setattr("sys.stdin", io.StringIO("\n"))
    monkeypatch.setattr("builtins.input", lambda prompt="": "")
    assert cli_entry.main(["connect", "work"]) == 0
    output = capsys.readouterr()
    if backend == "openai":
        assert "input masked, blank keeps the key from CST_BLANK_KEY" in output.err
        assert "No key entered; the key from CST_BLANK_KEY stays in use." in output.out
    else:
        assert "input masked, blank for none" in output.err
        assert "No key entered; assuming an unauthenticated/local endpoint." in output.out
        assert "WARNING" not in output.err


@pytest.mark.parametrize(
    ("entry", "refused"),
    [
        ('backend = "openai"\napi_key_env = "CST_UNSET_KEY"', True),
        ('backend = "anthropic"', True),
        ('backend = "openai"', False),
    ],
    ids=["variable-unset", "anthropic", "keyless"],
)
def test_a_blank_key_warns_when_a_run_refuses_the_provider(
    iso: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    entry: str,
    refused: bool,
) -> None:
    """An unset `api_key_env` read as an unauthenticated endpoint, and every run refused it."""
    config = paths.global_config_path()
    config.parent.mkdir(parents=True)
    config.write_text(
        f'[providers.work]\n{entry}\nbase_url = "http://127.0.0.1:1/v1"\n'
        '[models.default]\nmodel = "work/m"\n'
    )
    monkeypatch.setattr("sys.stdin", io.StringIO("\n"))
    monkeypatch.setattr("builtins.input", lambda prompt="": "")
    monkeypatch.setattr("agent6.models.cache.list_models", _models_stub([]))
    assert cli_entry.main(["connect", "work"]) == 0
    output = capsys.readouterr()
    refusal = session_setup.check_provider_keys(layer.load_effective(pathlib.Path.cwd()).config)
    assert (refusal is not None) is refused
    assert output.err.partition("blank for none): ")[2] == (
        f"[agent6] WARNING: {refusal}\n" if refused else ""
    )
    keyless = "No key entered; assuming an unauthenticated/local endpoint."
    assert (keyless in output.out) is not refused


@pytest.mark.parametrize(
    ("block", "repo_block", "line"),
    [
        (
            '[providers.work]\nbackend = "anthropic"\n[budget]\nbogus_key = 1\n',
            "",
            "No key entered. The config does not load; `agent6 check config` says why.",
        ),
        (
            "",
            '[providers.work]\nbackend = "claude_code"\n',
            "No key entered; a run here uses Claude Code's own login.",
        ),
    ],
    ids=["config-does-not-load", "claude-code-here"],
)
def test_a_blank_key_without_a_keyed_entry_says_what_the_config_holds(
    iso: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: pathlib.Path,
    capsys: pytest.CaptureFixture[str],
    block: str,
    repo_block: str,
    line: str,
) -> None:
    """The report read the format just typed, not the entry a run here reads."""
    repo = paths.repo_config_path(tmp_path)
    for path, text in ((paths.global_config_path(), block), (repo, repo_block)):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)
    _scripted_input(monkeypatch, "anthropic", "")
    monkeypatch.setattr("sys.stdin", io.StringIO("\n"))
    assert cli_entry.main(["connect", "work"]) == 0
    output = capsys.readouterr()
    assert [text for text in output.out.splitlines() if "No key entered" in text] == [line]
    assert "WARNING" not in output.err


@pytest.mark.parametrize(
    ("route", "refusal"),
    [
        ("missing/m", "unknown provider 'missing'"),
        ("missing", "name the provider as provider/model"),
    ],
)
def test_model_refuses_a_route_without_any_provider(
    iso: pathlib.Path, capsys: pytest.CaptureFixture[str], route: str, refusal: str
) -> None:
    """The refusal listed "(configured providers: (none))" and not the command to type."""
    assert cli_entry.main(["model", "worker", route]) == 2
    assert capsys.readouterr().err == (
        f"ERROR: {route!r}: {refusal}: none is configured, run `agent6 connect`.\n"
    )
    assert not (iso / "agent6" / "config.toml").exists()


def test_model_set_and_show(
    iso: pathlib.Path, tmp_path: pathlib.Path, capsys: pytest.CaptureFixture[str]
) -> None:
    cfg = iso / "agent6" / "config.toml"
    cfg.parent.mkdir(parents=True, exist_ok=True)
    cfg.write_text('[providers.anthropic]\nbackend = "anthropic"\n')
    rc = cli_entry.main(["model", "worker", "anthropic/claude-x", "--effort", "medium"])
    assert rc == 0
    gc = (tmp_path / "g" / "agent6" / "config.toml").read_text(encoding="utf-8")
    assert "[models.worker]" in gc
    assert "claude-x" in gc
    assert "medium" in gc

    capsys.readouterr()
    rc = cli_entry.main(["model"])
    assert rc == 0
    out = capsys.readouterr().out
    assert "worker" in out
    assert "claude-x" in out
    assert out.endswith(
        "\nSet one with: agent6 model default provider/model [--effort LEVEL]"
        "  (prompted if omitted on a terminal)\n"
    )

    assert cli_entry.main(["model", "default", "anthropic/claude-x"]) == 0
    capsys.readouterr()
    assert cli_entry.main(["model"]) == 0
    assert "Set one with" not in capsys.readouterr().out, "the required default is set"


def test_model_saves_effort_auto(iso: pathlib.Path, tmp_path: pathlib.Path) -> None:
    """`--effort auto` was refused, so a role could not return to its model's own level."""
    cfg = iso / "agent6" / "config.toml"
    cfg.parent.mkdir(parents=True, exist_ok=True)
    cfg.write_text('[providers.anthropic]\nbackend = "anthropic"\n')
    assert cli_entry.main(["model", "worker", "anthropic/claude-x", "--effort", "auto"]) == 0
    saved = tomllib.loads((tmp_path / "g" / "agent6" / "config.toml").read_text())
    assert saved["models"]["worker"]["effort"] == "auto"


@pytest.mark.parametrize("to_repo", [False, True])
@pytest.mark.parametrize("effort", [None, "medium"])
def test_model_change_preserves_the_target_layers_other_fields(
    iso: pathlib.Path, tmp_path: pathlib.Path, to_repo: bool, effort: str | None
) -> None:
    """Changing a route keeps temperature and effort unless --effort explicitly replaces it."""
    cfg = iso / "agent6" / "config.toml"
    cfg.parent.mkdir(parents=True, exist_ok=True)
    cfg.write_text(
        '[providers.a]\nbackend = "openai"\nbase_url = "http://localhost:1"\n'
        '[providers.b]\nbackend = "openai"\nbase_url = "http://localhost:2"\n'
        '[models.worker]\nmodel = "a/old"\neffort = "high"\n'
        "temperature = 0.4\n"
    )
    repo_cfg = paths.repo_config_path(tmp_path)
    repo_cfg.parent.mkdir(parents=True, exist_ok=True)
    repo_cfg.write_text('[models.worker]\neffort = "low"\ntemperature = 0.8\n')
    args = ["model", "worker", "b/new"]
    if to_repo:
        args.append("--repo")
    if effort:
        args.extend(["--effort", effort])
    assert cli_entry.main(args) == 0
    role = tomllib.loads((repo_cfg if to_repo else cfg).read_text())["models"]["worker"]
    assert role == {
        "model": "b/new",
        "effort": effort or ("low" if to_repo else "high"),
        "temperature": 0.8 if to_repo else 0.4,
    }


def test_model_all_sets_every_built_in_role(
    iso: pathlib.Path, tmp_path: pathlib.Path, capsys: pytest.CaptureFixture[str]
) -> None:
    # The target layer receives the default and the four other built-in roles.
    cfg = iso / "agent6" / "config.toml"
    cfg.parent.mkdir(parents=True, exist_ok=True)
    cfg.write_text('[providers.anthropic]\nbackend = "anthropic"\n')
    rc = cli_entry.main(["model", "all", "anthropic/claude-x"])
    assert rc == 0
    gc = (tmp_path / "g" / "agent6" / "config.toml").read_text(encoding="utf-8")
    assert "[models.planner]" in gc
    assert "[models.worker]" in gc
    assert "[models.reviewer]" in gc
    assert gc.count("claude-x") == 5
    assert "(the five built-in roles)" in capsys.readouterr().out


def test_model_invalid_provider_refuses_and_rolls_back(
    iso: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: pathlib.Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    # A role on an unconfigured provider refuses at rc 2 and leaves config.toml byte for byte.
    monkeypatch.setattr("sys.stdin", io.StringIO("sk-ant-FAKE\n"))
    assert cli_entry.main(["connect", "anthropic"]) == 0
    assert cli_entry.main(["model", "worker", "anthropic/good-x"]) == 0
    capsys.readouterr()
    cfg = tmp_path / "g" / "agent6" / "config.toml"
    before = cfg.read_text(encoding="utf-8")

    def _invalid(*_a: object, **_k: object) -> str:
        return "models.worker.provider: no such provider"

    monkeypatch.setattr("agent6.config.write.set_config_leaves", _invalid)
    assert cli_entry.main(["model", "worker", "anthropic/bad-x"]) == 2
    assert capsys.readouterr().err.startswith("REFUSING:")
    after = cfg.read_text(encoding="utf-8")
    assert after == before  # rolled back exactly
    assert "bad-x" not in after
    assert cli_entry.main(["model"]) == 0  # config still loads (not bricked)


def test_connect_config_rollback_uses_the_shared_refusal_without_saving_the_key(
    iso: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr("sys.stdin", io.StringIO("sk-ant-FAKE\n"))

    def bad_combination(*_args: object, **_kwargs: object) -> str:
        return "bad combination"

    monkeypatch.setattr("agent6.config.write.set_config_leaves", bad_combination)

    assert cli_entry.main(["connect", "anthropic", "--no-verify"]) == 2
    err = capsys.readouterr().err
    assert err.startswith("REFUSING:") and "bad combination" in err
    assert secret_store.resolve_api_key("anthropic", None) is None


def test_connect_config_rollback_precedes_oauth_sign_in(
    iso: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """The provider block is validated and written before the ChatGPT sign-in stores any token."""
    signed_in: list[str] = []

    def bad_combination(*_args: object, **_kwargs: object) -> str:
        return "bad combination"

    def _sign_in(name: str, *_args: object) -> int:
        signed_in.append(name)
        return 0

    monkeypatch.setattr("agent6.config.write.set_config_leaves", bad_combination)
    monkeypatch.setattr("agent6.ui.cli.connect_credential._sign_in", _sign_in)

    assert cli_entry.main(["connect", "chatgpt"]) == 2
    assert "bad combination" in capsys.readouterr().err
    assert signed_in == []


def test_model_rejects_unknown_role(iso: pathlib.Path) -> None:
    # argparse `choices` validates the role positional (and feeds argcomplete).
    with pytest.raises(SystemExit) as exc:
        cli_entry.main(["model", "bogus", "anthropic", "claude-x"])
    assert exc.value.code == 2


def _models_stub(models: list[str]) -> Callable[..., list[str]]:
    """A typed list_models stand-in (strict pyrefly rejects bare lambdas here)."""

    def _list(*_a: object, **_k: object) -> list[str]:
        return models

    return _list


def _key_stub(key: str | None) -> Callable[..., str | None]:
    """A typed resolve_api_key stand-in returning a fixed key (or None)."""

    def _resolve(*_a: object, **_k: object) -> str | None:
        return key

    return _resolve


def test_a_refused_model_listing_prints_the_status_and_reason(
    iso: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """The operator sees the scope the provider requires, not a network failure."""
    monkeypatch.setattr("sys.stdin.isatty", lambda: False)
    reason = "Missing scope: api.models.read"
    with provider_endpoint.serve({"error": {"message": reason}}, status=403) as (url, calls):
        gc = paths.global_config_path()
        gc.parent.mkdir(parents=True)
        gc.write_text(f'[providers.work]\nbackend = "responses"\nbase_url = "{url}"\n')
        assert cli_entry.main(["model", "worker", "work"]) == 2
    error = capsys.readouterr().err
    assert len(calls) == 1
    assert "HTTP 403" in error and reason in error
    assert "no listing reached" not in error


def test_model_piped_without_model_lists_the_catalog(
    iso: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: pathlib.Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    # No tty and no model named: a listing, one id per line at exit 0, and nothing else.
    (tmp_path / "g" / "agent6").mkdir(parents=True, exist_ok=True)
    (tmp_path / "g" / "agent6" / "config.toml").write_text(
        '[providers.anthropic]\nbackend = "anthropic"\n', encoding="utf-8"
    )
    monkeypatch.setattr("sys.stdin.isatty", lambda: False)
    monkeypatch.setattr("agent6.models.cache.list_models", _models_stub(["claude-a", "claude-b"]))
    rc = cli_entry.main(["model", "worker", "anthropic"])
    assert rc == 0
    captured = capsys.readouterr()
    assert captured.out == "claude-a\nclaude-b\n"
    assert "set one with" not in captured.err
    # Nothing was written: the listing never touches config.
    assert "[models.worker]" not in (tmp_path / "g" / "agent6" / "config.toml").read_text(
        encoding="utf-8"
    )


@pytest.mark.parametrize(
    ("entry", "refused"),
    [
        ('backend = "anthropic"', True),
        ('backend = "openai"\nbase_url = "https://x/v1"\napi_key_env = "UNSET_KEY"', True),
        ('backend = "openai"\nbase_url = "http://localhost:11434/v1"', False),
    ],
    ids=["anthropic", "api_key_env", "keyless"],
)
def test_model_set_warns_when_a_run_refuses_the_missing_key(
    iso: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    entry: str,
    refused: bool,
) -> None:
    """A keyless endpoint, which a run accepts, drew a warning about its missing key."""
    config = paths.global_config_path()
    config.parent.mkdir(parents=True)
    config.write_text(f"[providers.p]\n{entry}\n", encoding="utf-8")
    monkeypatch.setattr("agent6.models.cache.list_models", _models_stub([]))
    assert cli_entry.main(["model", "default", "p/m"]) == 0
    err = capsys.readouterr().err
    refusal = session_setup.check_provider_keys(layer.load_effective(pathlib.Path.cwd()).config)
    assert (refusal is not None) is refused
    assert err == (f"[agent6] WARNING: {refusal}\n" if refused else "")


@pytest.mark.parametrize(
    ("args", "shown"),
    [
        (["model"], "p/old  effort=auto  [global]"),
        (["model", "default", "p"], "listed\n"),
        (["model", "default", "p/new"], "Set [models.default] = p/new in "),
    ],
    ids=["show", "list", "set"],
)
def test_model_warns_about_a_malformed_secrets_file(
    iso: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    args: list[str],
    shown: str,
) -> None:
    """A malformed secrets.toml ended every form of the command in a crash file at exit 1."""
    config = paths.global_config_path()
    config.parent.mkdir(parents=True)
    config.write_text(
        '[providers.p]\nbackend = "openai"\nbase_url = "http://localhost:1/v1"\n'
        '[models.default]\nmodel = "p/old"\n'
    )
    secrets = paths.secrets_path()
    secrets.write_text("not toml\n")
    secrets.chmod(0o600)
    monkeypatch.setattr("agent6.models.cache.list_models", _models_stub(["listed"]))
    with pytest.raises(secret_store.SecretsError) as refused:
        secret_store.load_secrets()
    assert cli_entry.main(args) == 0
    output = capsys.readouterr()
    assert output.err.startswith(f"[agent6] WARNING: {refused.value}\n")
    assert shown in output.out


def test_model_set_stays_quiet_when_the_key_resolves(
    iso: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: pathlib.Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    (tmp_path / "g" / "agent6").mkdir(parents=True, exist_ok=True)
    (tmp_path / "g" / "agent6" / "config.toml").write_text(
        '[providers.anthropic]\nbackend = "anthropic"\n', encoding="utf-8"
    )
    monkeypatch.setattr("agent6.config.secret_store.resolve_api_key", _key_stub("sk-x"))
    rc = cli_entry.main(["model", "worker", "anthropic/claude-x"])
    assert rc == 0
    assert capsys.readouterr().err == ""


def test_model_set_requires_the_provider_before_an_openrouter_slug(
    iso: pathlib.Path, tmp_path: pathlib.Path
) -> None:
    """A slash inside a model id splits only when its head names a configured provider."""
    config = tmp_path / "g" / "agent6" / "config.toml"
    config.parent.mkdir(parents=True, exist_ok=True)
    config.write_text(
        '[providers.openrouter]\nbackend = "openai"\nbase_url = "https://x/v1"\n'
        '[models.worker]\nmodel = "openrouter/old"\n',
        encoding="utf-8",
    )

    assert cli_entry.main(["model", "worker", "moonshotai/kimi-k2.6"]) == 2
    assert cli_entry.main(["model", "worker", "openrouter/moonshotai/kimi-k2.6"]) == 0
    text = config.read_text(encoding="utf-8")
    assert "provider =" not in text
    assert 'model = "openrouter/moonshotai/kimi-k2.6"' in text


@pytest.mark.parametrize(
    ("entry", "piped", "prompted"),
    [
        (
            'backend = "claude_code"',
            "no known models for sub: Claude Code lists none and resolves the id itself. Set one"
            " with: agent6 model reviewer sub/<model>, an id its --model flag accepts",
            "No known models for sub: Claude Code lists none. Type an id its --model flag accepts.",
        ),
        (
            'backend = "openai"\nbase_url = "http://localhost:1/v1"',
            "no known models for sub: none listed or configured for a role."
            " Set one with: agent6 model reviewer sub/<model>",
            "No known models for sub.",
        ),
    ],
    ids=["claude_code", "openai"],
)
def test_an_empty_model_list_says_what_to_type(
    iso: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    entry: str,
    piped: str,
    prompted: str,
) -> None:
    """Claude Code never lists a model, and neither text said so or which ids it takes."""

    def signed_in(binary: str) -> str | None:
        return None

    config = paths.global_config_path()
    config.parent.mkdir(parents=True)
    config.write_text(f"[providers.sub]\n{entry}\n", encoding="utf-8")
    monkeypatch.setattr("agent6.providers.claude_code.login_status", signed_in)
    monkeypatch.setattr("agent6.models.cache.list_models", _models_stub([]))
    monkeypatch.setattr("builtins.input", lambda prompt="": "")
    monkeypatch.setattr("sys.stdin.isatty", lambda: False)
    assert cli_entry.main(["model", "reviewer", "sub"]) == 2
    assert capsys.readouterr() == ("", f"ERROR: {piped}\n")

    monkeypatch.setattr("sys.stdin.isatty", lambda: True)
    monkeypatch.setattr("sys.stdout.isatty", lambda: True)
    assert cli_entry.main(["model", "reviewer", "sub"]) == 2
    assert capsys.readouterr() == (f"{prompted}\n", "ERROR: no model given.\n")


def test_model_piped_unknown_provider_errors(
    iso: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr("sys.stdin.isatty", lambda: False)
    monkeypatch.setattr("agent6.models.cache.list_models", _models_stub([]))
    rc = cli_entry.main(["model", "worker", "nosuch"])
    assert rc == 2
    assert "name the provider as provider/model" in capsys.readouterr().err


def test_model_stdout_piped_lists_even_with_a_tty_stdin(
    iso: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: pathlib.Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    # Stdin stays a tty while stdout is piped: the listing triggers on the piped stdout.
    (tmp_path / "g" / "agent6").mkdir(parents=True, exist_ok=True)
    (tmp_path / "g" / "agent6" / "config.toml").write_text(
        '[providers.anthropic]\nbackend = "anthropic"\n', encoding="utf-8"
    )
    monkeypatch.setattr("agent6.models.cache.list_models", _models_stub(["claude-a"]))
    rc = cli_entry.main(["model", "worker", "anthropic"])
    assert rc == 0
    assert capsys.readouterr().out == "claude-a\n"


def test_model_piped_without_provider_errors_without_prompt_dump(
    iso: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    # The provider prompt is interactive-only; piped, it is a listing.
    monkeypatch.setattr("sys.stdin.isatty", lambda: False)
    rc = cli_entry.main(["model", "worker"])
    assert rc == 2
    captured = capsys.readouterr()
    assert "no provider given" in captured.err
    assert "Connected providers" not in captured.out


def test_model_whitespace_route_names_the_value(
    iso: pathlib.Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert cli_entry.main(["model", "worker", "   "]) == 2
    assert "'   ': no model id" in capsys.readouterr().err


def test_model_piped_listing_notes_an_ignored_thinking_flag(
    iso: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: pathlib.Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    (tmp_path / "g" / "agent6").mkdir(parents=True, exist_ok=True)
    (tmp_path / "g" / "agent6" / "config.toml").write_text(
        '[providers.anthropic]\nbackend = "anthropic"\n', encoding="utf-8"
    )
    monkeypatch.setattr("sys.stdin.isatty", lambda: False)
    monkeypatch.setattr("agent6.models.cache.list_models", _models_stub(["claude-a"]))
    rc = cli_entry.main(["model", "worker", "anthropic", "--effort", "high"])
    assert rc == 0
    assert "--effort ignored" in capsys.readouterr().err


def test_model_aborts_without_provider(iso: pathlib.Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # Role given, provider omitted, none connected: refuse instead of writing bad config.
    monkeypatch.setattr("builtins.input", lambda prompt="": "")
    assert cli_entry.main(["model", "worker"]) == 2


def test_model_interactive_prefill(
    iso: pathlib.Path, monkeypatch: pytest.MonkeyPatch, tmp_path: pathlib.Path
) -> None:
    # The operator picks the provider by default and the model by number from a mocked live list.
    (tmp_path / "g" / "agent6").mkdir(parents=True, exist_ok=True)
    (tmp_path / "g" / "agent6" / "config.toml").write_text(
        '[providers.anthropic]\nbackend = "anthropic"\n', encoding="utf-8"
    )

    def fake_list_models(*a: object, **k: object) -> list[str]:
        return ["claude-a", "claude-b"]

    monkeypatch.setattr("agent6.models.cache.list_models", fake_list_models)
    monkeypatch.setattr("sys.stdout.isatty", lambda: True)  # interactive = both ttys
    answers = iter(["", "2"])  # provider default, then model #2
    monkeypatch.setattr("builtins.input", lambda prompt="": next(answers))
    rc = cli_entry.main(["model", "worker"])
    assert rc == 0
    gc = (tmp_path / "g" / "agent6" / "config.toml").read_text(encoding="utf-8")
    assert "[models.worker]" in gc
    assert "claude-b" in gc


def test_model_all_interactive_prompts_once(
    iso: pathlib.Path, monkeypatch: pytest.MonkeyPatch, tmp_path: pathlib.Path
) -> None:
    # "all" prompts ONCE for provider/model (not per role), then applies to each.
    (tmp_path / "g" / "agent6").mkdir(parents=True, exist_ok=True)
    (tmp_path / "g" / "agent6" / "config.toml").write_text(
        '[providers.anthropic]\nbackend = "anthropic"\n', encoding="utf-8"
    )

    def _models(*_a: object, **_k: object) -> list[str]:
        return ["claude-a", "claude-b"]

    monkeypatch.setattr("agent6.models.cache.list_models", _models)
    monkeypatch.setattr("sys.stdout.isatty", lambda: True)  # interactive = both ttys
    calls = {"n": 0}
    answers = iter(["", "2"])  # provider default, model #2: once, not 3x

    def _input(prompt: str = "") -> str:
        calls["n"] += 1
        return next(answers)

    monkeypatch.setattr("builtins.input", _input)
    rc = cli_entry.main(["model", "all"])
    assert rc == 0
    assert calls["n"] == 2  # one provider prompt + one model prompt, total
    gc = (tmp_path / "g" / "agent6" / "config.toml").read_text(encoding="utf-8")
    for role in ("default", "helper", "planner", "worker", "reviewer"):
        assert f"[models.{role}]" in gc
    assert gc.count("claude-b") == 5


def test_model_repo_scope_writes_repo(iso: pathlib.Path, tmp_path: pathlib.Path) -> None:
    cfg = iso / "agent6" / "config.toml"
    cfg.parent.mkdir(parents=True, exist_ok=True)
    cfg.write_text('[providers.anthropic]\nbackend = "anthropic"\n')
    rc = cli_entry.main(["model", "reviewer", "anthropic/claude-o", "--repo"])
    assert rc == 0
    repo_cfg = (paths.state_dir(tmp_path) / "config.toml").read_text(encoding="utf-8")
    assert "[models.reviewer]" in repo_cfg


def test_config_fill_writes_global(iso: pathlib.Path, tmp_path: pathlib.Path) -> None:
    rc = cli_entry.main(["config", "fill"])
    assert rc == 0
    gc = (tmp_path / "g" / "agent6" / "config.toml").read_text(encoding="utf-8")
    assert "[sandbox]" in gc
    assert "[budget]" in gc


def test_config_show_runs(iso: pathlib.Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert cli_entry.main(["config", "show"]) == 0
    out = capsys.readouterr().out
    assert "[sandbox]" in out
    assert "source:" in out


def test_config_path_runs(iso: pathlib.Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert cli_entry.main(["config", "path"]) == 0
    out = capsys.readouterr().out
    assert "global config" in out
    assert "secrets" in out


def _grant_jwt() -> str:
    import base64
    import json

    claims = {
        "https://api.openai.com/auth": {
            "chatgpt_account_id": "acct-7",
            "chatgpt_plan_type": "plus",
        }
    }
    payload = base64.urlsafe_b64encode(json.dumps(claims).encode()).rstrip(b"=").decode()
    return f"h.{payload}.s"


@pytest.mark.parametrize("filtered", [False, True])
def test_connect_status_lists_local_credentials_without_secrets(
    iso: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    filtered: bool,
) -> None:
    """Status checks by name, filters names and never exposes or writes credentials."""
    config = paths.global_config_path()
    config.parent.mkdir(parents=True, exist_ok=True)
    config.write_text(
        '[providers.keyed]\nbackend = "anthropic"\napi_key_env = "CST_API_KEY"\n'
        '[providers.chatgpt]\nbackend = "chatgpt"\n'
        '[providers.old_format]\nbackend = "chatgpt"\n'
        '[providers.issuer]\nbackend = "openai"\n'
        '[providers.issuer.oauth]\nissuer = "https://login.example"\n'
        'client_id = "agent6"\nauthorization_endpoint = "https://login.example/auth"\n'
        'token_endpoint = "https://login.example/token"\n'
        '[providers.claude]\nbackend = "claude_code"\n'
        '[providers.stored]\nbackend = "anthropic"\n'
        '[providers.command]\nbackend = "anthropic"\ntoken_command = ["mint-token"]\n'
        '[providers.local]\nbackend = "openai"\nauth_style = "none"\n'
        '[providers.unset]\nbackend = "anthropic"\napi_key_env = "CST_UNSET_KEY"\n'
    )
    monkeypatch.setenv("CST_API_KEY", "sk-env-secret")
    monkeypatch.delenv("CST_UNSET_KEY", raising=False)
    # The sign-in's own clock is the real one, so the grant is issued now.
    start = time.time()
    monkeypatch.setattr(time, "time", lambda: start)
    grant = oauth.stored_grant_for(
        oauth_protocol.TokenGrant(_grant_jwt(), "refresh-secret", 42 * 60),
        provider_config.ChatGPTProviderEntry(backend="chatgpt"),
        now=start,
    )
    secret_store.save_oauth_grant("chatgpt", grant)
    secret_store.save_secret("old_format", "", extra={"oauth_access_token": "old-format-secret"})
    secret_store.save_secret("stored", "sk-stored-secret")
    before = (config.read_bytes(), paths.secrets_path().read_bytes())

    checked: list[str] = []

    def request(method: str, url: str, **kwargs: object) -> httpx2.Response:
        checked.append(url)
        assert method == "GET" and kwargs["timeout"] == 7.0
        body: dict[str, object] = {"data": [], "models": []}
        if url.endswith("/usage"):
            body = {
                "rate_limit": {"primary_window": {"used_percent": 73, "reset_after_seconds": 7800}}
            }
        return httpx2.Response(200, json=body, request=httpx2.Request(method, url))

    def run(
        argv: list[str], **kwargs: object
    ) -> subprocess.CompletedProcess[str] | subprocess.CompletedProcess[bytes]:
        checked.append(argv[0])
        assert kwargs["timeout"] == 7.0
        if argv == ["mint-token"]:
            return subprocess.CompletedProcess(argv, 0, stdout="command-secret\n", stderr="")
        assert argv == ["claude", "auth", "status", "--json"]
        return subprocess.CompletedProcess(argv, 0, stdout=b'{"loggedIn": true}', stderr=b"")

    def forbidden(*_args: object, **_kwargs: object) -> None:
        pytest.fail("status must not prompt or read the model cache")

    monkeypatch.setattr(cache, "probe_provider_key", _REAL_PROBE)
    monkeypatch.setattr(transport, "http_request", request)
    monkeypatch.setattr(cache, "list_models", forbidden)
    monkeypatch.setattr("subprocess.run", run)
    monkeypatch.setattr("builtins.input", forbidden)
    monkeypatch.setattr("getpass.getpass", forbidden)
    assert cli_entry.main(["connect", "--status", *(["chatgpt"] if filtered else [])]) == 0
    captured = capsys.readouterr()
    lines = captured.out.splitlines()
    rows = [line.split() for line in lines[1:] if line.strip()]
    expected = [
        ["chatgpt", "chatgpt", "ChatGPT", "sign-in", "ok", "acct-7", "expires", "in", "42min"],
        ["claude", "claude_code", "none", "ok"],
        ["command", "anthropic", "token", "command", "ok"],
        ["issuer", "openai", "login.example", "missing"],
        ["keyed", "anthropic", "CST_API_KEY", "ok"],
        ["local", "openai", "none", "ok"],
        ["old_format", "chatgpt", "ChatGPT", "sign-in", "missing"],
        ["stored", "anthropic", "secrets.toml", "ok"],
        ["unset", "anthropic", "CST_UNSET_KEY", "key", "unset"],
    ]
    for row, live in zip(
        expected,
        (
            "verified",
            "verified",
            "verified",
            "skipped: missing",
            "verified",
            "verified",
            "skipped: missing",
            "verified",
            "skipped: key unset",
        ),
        strict=True,
    ):
        row.extend(live.split())
    # The verified ChatGPT sign-in adds its plan reading from the free usage read.
    expected[0].extend(["73%", "·", "resets", "in", "2h", "10min"])
    assert rows == ([expected[0]] if filtered else expected)
    endpoints = [
        "https://chatgpt.com/backend-api/codex/models?client_version=1.0.0",
        "https://chatgpt.com/backend-api/codex/usage",
        "claude",
        "mint-token",
        "https://api.anthropic.com/v1/models",
        "https://api.anthropic.com/v1/models",
        "https://api.openai.com/v1/models",
        "https://api.anthropic.com/v1/models",
    ]
    assert checked == (endpoints[:2] if filtered else endpoints)
    for secret in (
        "sk-env-secret",
        "sk-stored-secret",
        _grant_jwt(),
        "refresh-secret",
        "old-format-secret",
        "command-secret",
    ):
        assert secret not in captured.out + captured.err
    assert (config.read_bytes(), paths.secrets_path().read_bytes()) == before


@pytest.mark.parametrize(
    ("state", "expected"),
    [
        ("rebound", "rebound"),
        ("contradiction", "account mismatch"),
        ("expired", "ok acct-7 refreshes on use"),
        ("unrefreshable", "expired acct-7"),
    ],
)
def test_connect_status_names_bound_grant_causes(
    iso: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    state: str,
    expected: str,
) -> None:
    """Status shares binding and account checks; an expired refreshable grant remains usable."""
    config = paths.global_config_path()
    config.parent.mkdir(parents=True, exist_ok=True)
    config.write_text('[providers.work]\nbackend = "chatgpt"\n')
    monkeypatch.setattr(time, "time", lambda: 5000.0)
    grant = oauth.stored_grant_for(
        oauth_protocol.TokenGrant(_grant_jwt(), "refresh-secret", 3600),
        provider_config.ChatGPTProviderEntry(backend="chatgpt"),
        now=1000.0,
    )
    secret_store.save_oauth_grant(
        "work",
        dataclasses.replace(
            grant,
            binding="other" if state == "rebound" else grant.binding,
            account_id="other-account" if state == "contradiction" else grant.account_id,
            refresh_token="" if state == "unrefreshable" else grant.refresh_token,
        ),
    )
    requests: list[str] = []

    def request(method: str, url: str, **kwargs: object) -> httpx2.Response:
        requests.append(url)
        assert state == "expired"
        if method == "POST":
            renewed = {"access_token": _grant_jwt(), "refresh_token": "refresh-secret-2"}
            return httpx2.Response(
                200, json={**renewed, "expires_in": 3600}, request=httpx2.Request(method, url)
            )
        return httpx2.Response(401, request=httpx2.Request(method, url))

    monkeypatch.setattr(transport, "http_request", request)
    assert cli_entry.main(["connect", "--status", "work"]) == 0
    output = capsys.readouterr()
    assert expected in " ".join(output.out.split())
    live = f"skipped: {expected}" if state != "expired" else "refused: HTTP 401"
    assert output.out.splitlines()[1].endswith(live)
    # The renewal, the refused listing, the one rotation a 401 earns and the listing again.
    assert len(requests) == (4 if state == "expired" else 0)
    assert _grant_jwt() not in output.out + output.err
    assert "refresh-secret" not in output.out + output.err


@pytest.mark.parametrize("option", ["--logout", "--flow", "--verify", "--no-verify", "--repo"])
def test_connect_status_refuses_sign_in_options(
    iso: pathlib.Path, capsys: pytest.CaptureFixture[str], option: str
) -> None:
    """Status refuses every write or sign-in option, including an explicit default flow."""
    assert (
        cli_entry.main(["connect", "--status", option, *(["auto"] if option == "--flow" else [])])
        == 2
    )
    error = capsys.readouterr().err
    assert "--status" in error and option in error and "cannot combine" in error


def test_connect_status_reads_explicit_config(
    iso: pathlib.Path,
    tmp_path: pathlib.Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The read-only status mode honors the same explicit config layers as model listings."""
    config = tmp_path / "extra.toml"
    config.write_text('[providers.extra]\nbackend = "openai"\nauth_style = "none"\n')

    def request(method: str, url: str, **kwargs: object) -> httpx2.Response:
        assert kwargs["headers"] == {}
        return httpx2.Response(200, json={"data": []}, request=httpx2.Request(method, url))

    monkeypatch.setattr(transport, "http_request", request)
    assert cli_entry.main(["--config", str(config), "connect", "--status"]) == 0
    assert "extra openai none ok verified" in " ".join(capsys.readouterr().out.split())


@pytest.mark.parametrize("state", ["old_format", "rebound"])
def test_logout_unbound_chatgpt_is_local_only(
    iso: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    state: str,
) -> None:
    """Logout removes old-format and rebound entries locally and keeps the provider config."""
    config = paths.global_config_path()
    config.parent.mkdir(parents=True, exist_ok=True)
    config.write_text('[providers.work]\nbackend = "chatgpt"\n')
    if state == "old_format":
        secret_store.save_secret(
            "work",
            "",
            extra={
                "oauth_access_token": "AT",
                "oauth_refresh_token": "RT",
                "oauth_expires_at": "9999999999",
            },
        )
    else:
        grant = oauth.stored_grant_for(
            oauth_protocol.TokenGrant("AT", "RT", 3600),
            provider_config.ChatGPTProviderEntry(backend="chatgpt"),
            now=time.time(),
        )
        secret_store.save_oauth_grant("work", dataclasses.replace(grant, binding="other"))
    requests: list[str] = []

    def request(method: str, url: str, **kwargs: object) -> httpx2.Response:
        requests.append(url)
        return httpx2.Response(200)

    monkeypatch.setattr(transport, "http_request", request)
    assert cli_entry.main(["connect", "work", "--logout"]) == 0
    assert requests == []
    output = capsys.readouterr()
    assert "locally only" in output.out + output.err
    assert "Revoked" not in output.out
    if state == "old_format":
        assert (
            "No ChatGPT sign-in stored for provider 'work';"
            " run `agent6 connect work` to sign in again. Not revoked."
        ) in output.err
    assert secret_store.load_secrets().get("providers", {}) == {}
    assert config.read_text() == '[providers.work]\nbackend = "chatgpt"\n'


def test_chatgpt_connect_replaces_old_format_entry_atomically_with_bound_grant(
    iso: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """The published replacement is bound and contains no obsolete fields or id token."""
    secret_store.save_secret(
        "chatgpt",
        "",
        extra={
            "oauth_access_token": "old",
            "oauth_refresh_token": "old-refresh",
            "obsolete_field": "discard",
        },
    )
    secret_store.save_secret("sibling", "keep")
    old = paths.secrets_path().read_bytes()
    published: list[str] = []
    real_write = secret_store.portable.atomic_write

    def publish(path: pathlib.Path, text: str, **kwargs: object) -> None:
        if path == paths.secrets_path():
            assert path.read_bytes() == old
            published.append(text)
        real_write(path, text, **kwargs)  # pyrefly: ignore[bad-argument-type]

    monkeypatch.setattr(secret_store.portable, "atomic_write", publish)
    monkeypatch.setattr("sys.stdin.isatty", lambda: False)

    def paste(*_args: object, **_kwargs: object) -> str:
        return "code"

    def exchange(*_args: object, **_kwargs: object) -> _TokenResp:
        return _TokenResp()

    monkeypatch.setattr(connect_oauth, "paste_callback", paste)
    monkeypatch.setattr(oauth_protocol, "post_form", exchange)
    assert cli_entry.main(["connect", "chatgpt", "--no-verify"]) == 0
    assert len(published) == 1 and "obsolete_field" not in published[0]
    grant = secret_store.load_oauth_grant("chatgpt")
    assert grant is not None
    assert grant.binding == oauth.binding_fingerprint(
        provider_config.ChatGPTProviderEntry(backend="chatgpt")
    )
    assert secret_store.resolve_api_key("sibling", None) == "keep"
    output = capsys.readouterr().out
    assert "(0600), bound to [providers.chatgpt]" in output
    assert "plus plan" in output and "Data controls" in output
    assert "validated" not in output and "Checking" not in output


def test_logout_without_config_reports_local_removal(
    iso: pathlib.Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """An old-format entry without provider config can only be removed locally."""
    secret_store.save_secret("chatgpt", "", extra={"oauth_access_token": "old"})
    assert cli_entry.main(["connect", "chatgpt", "--logout"]) == 0
    output = capsys.readouterr()
    assert "locally only" in output.out
    assert "Revoked" not in output.out
    assert secret_store.load_secrets().get("providers", {}) == {}


class _TokenResp:
    status_code = 200
    text = ""

    @property
    def content(self) -> bytes:
        grant = {
            "access_token": _grant_jwt(),
            "refresh_token": "RT1",
            "expires_in": 3600,
            "id_token": "",
        }
        return json.dumps(grant).encode()


def test_connect_chatgpt_paste_flow_signs_in_and_writes_config(
    iso: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: pathlib.Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """The headless ChatGPT paste flow signs in and writes the config.

    Paste the callback URL, exchange the code, store tokens 0600, write the provider block, print
    the training-data notice; no subprocess, no browser.
    """
    monkeypatch.setattr("sys.stdin.isatty", lambda: False)
    monkeypatch.setattr("agent6.ui.cli.connect_oauth.secrets.token_urlsafe", lambda n=24: "STATE1")
    exchanges: list[dict[str, str]] = []

    def fake_post(url: str, data: dict[str, str], timeout_s: float, **_kw: object) -> _TokenResp:
        exchanges.append(data)
        return _TokenResp()

    monkeypatch.setattr("agent6.providers.oauth_protocol.post_form", fake_post)
    monkeypatch.setattr(
        "sys.stdin", io.StringIO("http://localhost:1455/auth/callback?code=C1&state=STATE1\n")
    )
    opened: list[str] = []
    monkeypatch.setattr("webbrowser.open", opened.append)
    execs: list[object] = []

    def record_run(*args: object, **kwargs: object) -> None:
        execs.append(args)

    monkeypatch.setattr("subprocess.run", record_run)

    rc = cli_entry.main(["connect", "chatgpt"])
    assert rc == 0
    assert opened == [] and execs == []
    assert exchanges[0]["grant_type"] == "authorization_code"
    assert exchanges[0]["code"] == "C1"

    sp = tmp_path / "g" / "agent6" / "secrets.toml"
    assert stat.S_IMODE(sp.stat().st_mode) == 0o600
    tokens = secret_store.load_oauth_grant("chatgpt")
    assert tokens is not None and tokens.account_id == "acct-7"

    gc = (tmp_path / "g" / "agent6" / "config.toml").read_text(encoding="utf-8")
    assert "[providers.chatgpt]" in gc and 'backend = "chatgpt"' in gc
    out = capsys.readouterr().out
    assert "Signed in (plus plan)" in out
    assert "Data controls" in out and "never sends feedback" in out


def test_connect_claude_writes_the_format_only_and_stores_no_secret(
    iso: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: pathlib.Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """`connect claude` writes `backend` and no secret.

    A signed-out binary warns with the remedy; `--logout` refuses, since agent6 holds no Claude Code
    credential.
    """

    def signed_in(binary: str) -> str | None:
        return None

    def signed_out(binary: str) -> str | None:
        return "not signed in; run `claude auth login`"

    monkeypatch.setattr("agent6.providers.claude_code.login_status", signed_in)
    assert cli_entry.main(["connect", "claude"]) == 0
    gc = (tmp_path / "g" / "agent6" / "config.toml").read_text(encoding="utf-8")
    assert "[providers.claude]" in gc and 'backend = "claude_code"' in gc
    assert not (tmp_path / "g" / "agent6" / "secrets.toml").exists()
    assert "Claude Code (`claude` on PATH): signed in." in capsys.readouterr().out

    monkeypatch.setattr("agent6.providers.claude_code.login_status", signed_out)
    assert cli_entry.main(["connect", "claude"]) == 0
    err = capsys.readouterr().err
    assert "WARNING: not signed in; run `claude auth login`" in err and "not usable yet" in err

    assert cli_entry.main(["connect", "claude", "--logout"]) == 2
    assert "claude auth logout" in capsys.readouterr().err


def test_connect_chatgpt_state_mismatch_refuses(
    iso: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("sys.stdin.isatty", lambda: False)
    monkeypatch.setattr("agent6.ui.cli.connect_oauth.secrets.token_urlsafe", lambda n=24: "STATE1")
    monkeypatch.setattr(
        "sys.stdin", io.StringIO("http://localhost:1455/auth/callback?code=C1&state=EVIL\n")
    )
    rc = cli_entry.main(["connect", "chatgpt"])
    assert rc == 2
    assert secret_store.load_oauth_grant("chatgpt") is None


def test_oauth_callback_server_round_trip() -> None:
    """The localhost receiver answers the redirect, hands over the code and 404s every other path.

    A state-mismatch hit is a 400, not a capture.
    """
    import urllib.error
    import urllib.request

    srv = connect_oauth.CallbackServer("S1", port=0)
    try:
        base = f"http://127.0.0.1:{srv.port}"
        with pytest.raises(urllib.error.HTTPError) as e404:
            urllib.request.urlopen(f"{base}/favicon.ico", timeout=5)
        assert e404.value.code == 404
        with pytest.raises(urllib.error.HTTPError) as e400:
            urllib.request.urlopen(f"{base}/auth/callback?code=X&state=EVIL", timeout=5)
        assert e400.value.code == 400
        assert srv.wait(timeout_s=0.3) is None
        with urllib.request.urlopen(f"{base}/auth/callback?code=OK&state=S1", timeout=5) as resp:
            assert resp.status == 200
        assert srv.wait(timeout_s=5.0) == "OK"
    finally:
        srv.close()


def test_connect_logout_revokes_and_removes_tokens(
    iso: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """--logout revokes a ChatGPT grant at the issuer and removes the secrets entry."""
    config = paths.global_config_path()
    config.parent.mkdir(parents=True, exist_ok=True)
    config.write_text('[providers.chatgpt]\nbackend = "chatgpt"\n')
    secret_store.save_oauth_grant(
        "chatgpt",
        oauth.stored_grant_for(
            oauth_protocol.TokenGrant("AT", "RT", 3600),
            provider_config.ChatGPTProviderEntry(backend="chatgpt"),
            now=time.time(),
        ),
    )
    revoked: list[dict[str, object]] = []

    class _RevokeResp:
        status_code = 200
        text = ""

    def fake_request(
        method: str, url: str, *, json: dict[str, object] | None = None, **_kw: object
    ) -> _RevokeResp:
        revoked.append({"url": url, **(json or {})})
        return _RevokeResp()

    monkeypatch.setattr("agent6.providers.transport.http_request", fake_request)
    rc = cli_entry.main(["connect", "chatgpt", "--logout"])
    assert rc == 0
    assert revoked[0]["url"] == "https://auth.openai.com/oauth/revoke"
    assert revoked[0]["token"] == "RT" and revoked[0]["token_type_hint"] == "refresh_token"
    assert secret_store.load_oauth_grant("chatgpt") is None
    assert "Removed stored credentials" in capsys.readouterr().out

    rc = cli_entry.main(["connect", "chatgpt", "--logout"])
    assert rc == 0
    output = capsys.readouterr()
    assert "No stored credentials for 'chatgpt'." in output.out
    assert output.err == ""


def test_connect_chatgpt_headless_terminal_uses_the_device_flow(
    iso: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """A tty without a display signs in by device code: no browser, no localhost server.

    No paste.
    """
    monkeypatch.delenv("DISPLAY", raising=False)
    monkeypatch.delenv("WAYLAND_DISPLAY", raising=False)
    monkeypatch.setattr("sys.platform", "linux")

    from agent6.providers import oauth_chatgpt, oauth_protocol

    def fake_start(issuer: str, client_id: str) -> oauth_chatgpt.DeviceAuth:
        return oauth_chatgpt.DeviceAuth(device_auth_id="da_1", user_code="AB-12", interval_s=5.0)

    def fake_poll(
        issuer: str, client_id: str, device: oauth_chatgpt.DeviceAuth, *, provider: str
    ) -> oauth_protocol.TokenGrant:
        assert provider == "chatgpt"
        return oauth_protocol.TokenGrant(_grant_jwt(), "RT9", 3600.0)

    monkeypatch.setattr("agent6.providers.oauth_chatgpt.start_device_auth", fake_start)
    monkeypatch.setattr("agent6.providers.oauth_chatgpt.poll_device_auth", fake_poll)

    def no_input(prompt: str = "") -> str:
        pytest.fail("device path must not prompt for a paste")

    monkeypatch.setattr("builtins.input", no_input)
    opened: list[str] = []
    monkeypatch.setattr("webbrowser.open", opened.append)

    rc = cli_entry.main(["connect", "chatgpt"])
    assert rc == 0 and opened == []
    tokens = secret_store.load_oauth_grant("chatgpt")
    assert tokens is not None and tokens.refresh_token == "RT9"
    out = capsys.readouterr().out
    assert "enter the code:  AB-12" in out and "/codex/device" in out


def test_connect_chatgpt_format_under_another_name_signs_in_as_itself(
    iso: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A chatgpt-format provider under another name signs in and stores tokens as itself."""
    monkeypatch.delenv("DISPLAY", raising=False)
    monkeypatch.delenv("WAYLAND_DISPLAY", raising=False)
    monkeypatch.setattr("sys.platform", "linux")

    from agent6.providers import oauth_chatgpt, oauth_protocol

    def fake_start(issuer: str, client_id: str) -> oauth_chatgpt.DeviceAuth:
        return oauth_chatgpt.DeviceAuth(device_auth_id="da_1", user_code="AB-12", interval_s=5.0)

    told: list[str] = []

    def fake_poll(
        issuer: str, client_id: str, device: oauth_chatgpt.DeviceAuth, *, provider: str
    ) -> oauth_protocol.TokenGrant:
        told.append(provider)
        return oauth_protocol.TokenGrant(_grant_jwt(), "RT9", 3600.0)

    monkeypatch.setattr("agent6.providers.oauth_chatgpt.start_device_auth", fake_start)
    monkeypatch.setattr("agent6.providers.oauth_chatgpt.poll_device_auth", fake_poll)

    def no_browser(_url: str) -> None:
        return

    prompts = _scripted_input(monkeypatch, "chatgpt", "")
    monkeypatch.setattr("webbrowser.open", no_browser)

    assert cli_entry.main(["connect", "codex"]) == 0
    assert prompts[-1] == "Base URL [https://chatgpt.com/backend-api/codex]: "
    assert told == ["codex"]
    tokens = secret_store.load_oauth_grant("codex")
    assert tokens is not None and tokens.refresh_token == "RT9"


@pytest.mark.parametrize("failure", ["disabled", "start-error", "poll-error", "interrupt"])
def test_connect_chatgpt_device_failure_falls_back_to_paste(
    iso: pathlib.Path, monkeypatch: pytest.MonkeyPatch, failure: str
) -> None:
    monkeypatch.delenv("DISPLAY", raising=False)
    monkeypatch.delenv("WAYLAND_DISPLAY", raising=False)
    monkeypatch.setattr("sys.platform", "linux")

    def start(issuer: str, client_id: str) -> oauth_chatgpt.DeviceAuth | None:
        if failure == "disabled":
            return None
        if failure == "start-error":
            raise provider_types.ProviderError("unavailable")
        return oauth_chatgpt.DeviceAuth("device", "AB-CD", 5)

    def poll(*_args: object, **_kwargs: object) -> oauth_protocol.TokenGrant:
        if failure == "interrupt":
            raise KeyboardInterrupt
        raise provider_types.ProviderError("poll refused")

    def no_listener(*_args: object, **_kwargs: object) -> None:
        pytest.fail("a failed device flow must fall back to paste, not a listener")

    monkeypatch.setattr(connect_oauth, "CallbackServer", no_listener)
    monkeypatch.setattr(oauth_chatgpt, "start_device_auth", start)
    monkeypatch.setattr(oauth_chatgpt, "poll_device_auth", poll)
    monkeypatch.setattr("agent6.ui.cli.connect_oauth.secrets.token_urlsafe", lambda n=24: "STATE1")

    def fake_post(
        url: str, data: dict[str, str], timeout_s: float, headers: dict[str, str] | None = None
    ) -> _TokenResp:
        return _TokenResp()

    monkeypatch.setattr("agent6.providers.oauth_protocol.post_form", fake_post)
    monkeypatch.setattr(
        "sys.stdin", io.StringIO("http://localhost:1455/auth/callback?code=C1&state=STATE1\n")
    )
    rc = cli_entry.main(["connect", "chatgpt"])
    assert rc == 0
    assert secret_store.load_oauth_grant("chatgpt") is not None


def test_connect_eof_at_the_backend_prompt_says_why(
    iso: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """EOF at the backend prompt names the abort: a custom provider name has no preset format."""

    def _eof(prompt: str = "") -> str:
        raise EOFError

    monkeypatch.setattr("builtins.input", _eof)
    assert cli_entry.cli_main(["connect", "mycustom"]) == 2
    assert capsys.readouterr().err == "ERROR: no input.\n"


_DEFAULT_ONLY = """\
[providers.anthropic]
backend = "anthropic"

[models.default]
model = "anthropic/claude-sonnet-4-5"
"""


def test_a_role_that_inherits_the_default_says_so(
    iso: pathlib.Path, tmp_path: pathlib.Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """An unset role shows the default model with an origin naming the fallback."""
    gpath = tmp_path / "g" / "agent6" / "config.toml"
    gpath.parent.mkdir(parents=True, exist_ok=True)
    gpath.write_text(_DEFAULT_ONLY, encoding="utf-8")

    assert cli_entry.main(["model"]) == 0
    lines = capsys.readouterr().out.splitlines()
    worker = next(line for line in lines if line.strip().startswith("worker"))
    planner = next(line for line in lines if line.strip().startswith("planner"))
    assert "anthropic/claude-sonnet-4-5" in worker and worker.endswith(
        "[models.default.model (global)]"
    )
    assert "anthropic/claude-sonnet-4-5" in planner and planner.endswith(
        "[models.default.model (global)]"
    )


def test_a_number_outside_the_model_list_is_refused(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], tmp_path: pathlib.Path
) -> None:
    """A number past the picker's list is refused, not written as a model id."""
    typed = ["7", "2"]

    def models(config_paths: tuple[pathlib.Path, ...], provider: str) -> list[str]:
        return ["a", "b"]

    def answer(prompt: str) -> str:
        return typed.pop(0)

    monkeypatch.setattr(modelmod, "_models_for", models)
    monkeypatch.setattr(common, "safe_input", answer)
    assert modelmod._prompt_for_model((), "p") is None
    assert "no model 7: the list has 2" in capsys.readouterr().err
    assert modelmod._prompt_for_model((), "p") == "b"

    # The verb prints the picker's one refusal, never a second line contradicting it.
    monkeypatch.setattr("sys.stdin.isatty", lambda: True)
    monkeypatch.setattr("sys.stdout.isatty", lambda: True)
    typed[:] = ["7"]
    # A provider name alone is that provider with the model still to pick.
    cfg = tmp_path / "custom.toml"
    cfg.write_text('[providers.anthropic]\nbackend = "anthropic"\n', encoding="utf-8")
    assert cli_entry.main(["--config", str(cfg), "model", "worker", "anthropic"]) == 2
    err = capsys.readouterr().err
    assert err.count("ERROR") == 1 and "no model 7" in err


@pytest.mark.parametrize(
    ("typed", "picked", "refusal"),
    [
        ("9" * (sys.get_int_max_str_digits() + 1), None, "no model 999"),
        ("123456", None, "no model 123456: the list has 2"),
        ("\u00b2", "\u00b2", ""),
    ],
    ids=["past the int digit limit", "past 5 digits", "a digit int does not read"],
)
def test_a_typed_model_reads_as_a_number_only_in_ascii_digits(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    typed: str,
    picked: str | None,
    refusal: str,
) -> None:
    """A choice `isdigit` passed and `int` refused raised ValueError out of the picker."""

    def models(config_paths: tuple[pathlib.Path, ...], provider: str) -> list[str]:
        return ["a", "b"]

    def answer(prompt: str) -> str:
        return typed

    monkeypatch.setattr(modelmod, "_models_for", models)
    monkeypatch.setattr(common, "safe_input", answer)
    assert modelmod._prompt_for_model((), "p") == picked
    assert refusal in capsys.readouterr().err


def _connect_terminal(
    monkeypatch: pytest.MonkeyPatch, lines: str, models: list[str] | None = None
) -> None:
    """Make both channels a terminal and feed the key and the pick."""
    monkeypatch.setattr("sys.stdout.isatty", lambda: True)
    monkeypatch.setattr("sys.stdin", io.StringIO(lines))
    monkeypatch.setattr("sys.stdin.isatty", lambda: True)

    def _models(*_a: object, **_k: object) -> list[str]:
        return list(models or [])

    monkeypatch.setattr(modelmod, "_models_for", _models)


def test_connect_offers_the_default_model_on_a_terminal(
    iso: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Setup is two commands: the picker `agent6 model default` runs comes up after the key."""
    _connect_terminal(monkeypatch, "sk-ant-FAKE\n2\n", ["claude-a", "claude-b"])
    assert cli_entry.main(["connect", "anthropic"]) == 0
    out = capsys.readouterr().out
    assert "No default model yet" in out and "Set [models.default] = anthropic/claude-b" in out
    configured = tomllib.loads(paths.global_config_path().read_text())
    assert configured["models"] == {"default": {"model": "anthropic/claude-b"}}


def test_connect_keeps_the_credentials_when_the_pick_is_skipped(
    iso: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Enter at the pick leaves no default and prints the command; the key stays stored."""
    _connect_terminal(monkeypatch, "sk-ant-FAKE\n\n", ["claude-a"])
    assert cli_entry.main(["connect", "anthropic"]) == 0
    assert "agent6 model default anthropic/<model>" in capsys.readouterr().out
    assert secret_store.resolve_api_key("anthropic", None) == "sk-ant-FAKE"
    assert "models" not in tomllib.loads(paths.global_config_path().read_text())


@pytest.mark.parametrize(("key", "pick", "rc"), [("saved", "1", 0), ("saved", "", 2), ("", "1", 2)])
def test_acp_connect_needs_a_default_and_its_key(
    iso: pathlib.Path, monkeypatch: pytest.MonkeyPatch, key: str, pick: str, rc: int
) -> None:
    """The editor takes a zero exit code as permission to open a session."""
    _connect_terminal(monkeypatch, f"anthropic\n{key}\n{pick}\n", ["claude-a"])
    assert cli_entry.main(["acp", "connect"]) == rc
    assert secret_store.resolve_api_key("anthropic", None) == (key or None)
    configured = tomllib.loads(paths.global_config_path().read_text())
    assert ("models" in configured) == bool(pick)
    with pytest.raises(SystemExit, match="2"):
        cli_entry.main(["acp", "connect", "anthropic"])


def test_acp_connect_checks_the_overlaid_default_not_the_provider_just_saved(
    iso: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """The editor repeats its launch flags before the two verbs."""
    pathlib.Path("first.toml").write_text(
        '[providers.locked]\nbackend = "anthropic"\n'
        '[providers.local]\nbackend = "openai"\nauth_style = "none"\n'
    )
    default = pathlib.Path("last.toml")
    argv = ["--config", "first.toml", "--config", str(default), "acp", "connect"]
    for provider, rc in (("locked", 2), ("local", 0)):
        default.write_text(f'[models.default]\nmodel = "{provider}/x"\n')
        _connect_terminal(monkeypatch, "anthropic\nsaved\n")
        assert cli_entry.main(argv) == rc
        assert f"Default model: {provider}/x" in capsys.readouterr().out


def test_acp_connect_refuses_a_sign_in_the_editors_launch_config_contradicts(
    iso: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """The launch config's api_key_env rules out an issuer: the global config stays as it was."""
    pathlib.Path("editor.toml").write_text('[providers.work]\napi_key_env = "WORK_KEY"\n')
    config = paths.global_config_path()
    config.parent.mkdir(parents=True)
    config.write_text(
        '[providers.work]\nbackend = "anthropic"\nbase_url = "https://models.example"\n'
    )
    before = config.read_text()
    issuer = "https://login.example"
    answers = ["work", "", "", "oauth", issuer, "abc", f"{issuer}/token", f"{issuer}/auth", "", ""]
    _connect_terminal(monkeypatch, "\n".join(answers) + "\n")
    assert cli_entry.main(["--config", "editor.toml", "acp", "connect"]) == 2
    assert config.read_text() == before
    assert "api_key_env" in capsys.readouterr().err


_WORK_ENTRY = '[providers.work]\nbackend = "openai"\nbase_url = "https://models.example"\n'


@pytest.mark.parametrize(
    ("launch", "held", "answers", "reason"),
    [
        pytest.param(
            '[providers.work]\ndeployment = "vertex"\n',
            _WORK_ENTRY,
            ["responses", "https://models.example"],
            "backend 'responses' supports deployment 'direct' only",
            id="over a complete entry",
        ),
        pytest.param(
            '[providers.work]\nservice_tier = "flex"\n',
            "",
            ["anthropic", "https://models.example"],
            "providers.work.service_tier: unknown key",
            id="completing an entry the launch config starts",
        ),
        pytest.param(
            '[models.default]\neffort = "high"\ntemperature = 0.3\n',
            _WORK_ENTRY.replace("openai", "anthropic"),
            ["", "", "none", "claude-x"],
            "models.default.temperature = 0.3",
            id="the default model",
        ),
    ],
)
def test_acp_connect_refuses_leaves_the_editors_launch_config_contradicts(
    iso: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    launch: str,
    held: str,
    answers: list[str],
    reason: str,
) -> None:
    """Leaves checked against the files alone landed, and the editor's config no longer loaded."""
    pathlib.Path("editor.toml").write_text(launch)
    config = paths.global_config_path()
    config.parent.mkdir(parents=True)
    config.write_text(held)
    _connect_terminal(monkeypatch, "\n".join(["work", *answers]) + "\n")
    assert cli_entry.main(["--config", "editor.toml", "acp", "connect"]) == 2
    assert config.read_text() == held
    assert not paths.secrets_path().exists()
    err = capsys.readouterr().err
    assert "REFUSING:" in err and reason in err


@pytest.mark.parametrize(
    ("launch", "held"),
    [
        pytest.param("[review]\nstale = 1\n", "", id="a stale launch value"),
        pytest.param(
            '[models.default]\neffort = "high"\n',
            "[providers.work]\nstale = 1\n",
            id="a stale value in the written file",
        ),
    ],
)
def test_acp_connect_writes_into_a_config_the_leaves_did_not_break(
    iso: pathlib.Path, monkeypatch: pytest.MonkeyPatch, launch: str, held: str
) -> None:
    """Under launch layers as without them, a config broken before the write takes it."""
    pathlib.Path("editor.toml").write_text(launch)
    config = paths.global_config_path()
    config.parent.mkdir(parents=True)
    config.write_text(held)
    _connect_terminal(monkeypatch, "work\nopenai\nhttps://models.example\nsaved\n")
    assert cli_entry.main(["--config", "editor.toml", "acp", "connect"]) == 2
    entry = tomllib.loads(config.read_text())["providers"]["work"]
    assert (entry["backend"], entry["base_url"]) == ("openai", "https://models.example")


def test_acp_connect_uses_the_editors_credential_source(
    iso: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A token command in the launch config rules out prompting for and storing a key."""
    pathlib.Path("editor.toml").write_text(
        '[providers.anthropic]\nbackend = "anthropic"\ntoken_command = ["supply-token"]\n'
        '[models.default]\nmodel = "anthropic/x"\n'
    )
    _connect_terminal(monkeypatch, "anthropic\nnot-a-key\n")
    assert cli_entry.main(["--config", "editor.toml", "acp", "connect"]) == 0
    assert not paths.secrets_path().exists()


def test_connect_names_a_configured_default_instead_of_prompting(
    iso: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """A default already set is reported, never replaced by a prompt."""
    cfg = paths.global_config_path()
    cfg.parent.mkdir(parents=True, exist_ok=True)
    cfg.write_text('[models.default]\nmodel = "anthropic/claude-x"\n')
    _connect_terminal(monkeypatch, "sk-ant-FAKE\n", ["claude-a"])
    assert cli_entry.main(["connect", "anthropic"]) == 0
    out = capsys.readouterr().out
    assert out.endswith("\nDefault model: anthropic/claude-x.\n")
    assert "No default model yet" not in out
    assert tomllib.loads(cfg.read_text())["models"] == {"default": {"model": "anthropic/claude-x"}}


def test_the_next_step_after_a_connect_is_the_missing_default_alone(
    iso: pathlib.Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """The line named `agent6 config show` too, which no first run needs."""
    modelmod.offer_default_model((), "anthropic")
    assert capsys.readouterr().out == (
        "Next: `agent6 model default anthropic/<model>` to set the required default.\n"
    )


def test_connect_repo_writes_the_picked_default_to_the_repo_config(
    iso: pathlib.Path, monkeypatch: pytest.MonkeyPatch, tmp_path: pathlib.Path
) -> None:
    """`--repo` carries through to the picked default, as it does to the provider block."""
    subprocess.run(["git", "init", "-q", str(tmp_path)], check=True)
    _connect_terminal(monkeypatch, "sk-ant-FAKE\n1\n", ["claude-a"])
    assert cli_entry.main(["connect", "--repo", "anthropic"]) == 0
    repo_cfg = tomllib.loads(paths.repo_config_path(tmp_path).read_text())
    assert repo_cfg["models"] == {"default": {"model": "anthropic/claude-a"}}
    global_cfg = paths.global_config_path()
    assert not global_cfg.exists() or "models" not in tomllib.loads(global_cfg.read_text())

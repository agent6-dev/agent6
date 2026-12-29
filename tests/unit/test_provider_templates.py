"""The provider names, config entries and consent displayed by connect."""

from __future__ import annotations

import contextlib
import io
import os
import pathlib
import pty
import subprocess
import sys
import tomllib
from collections.abc import Generator
from unittest import mock

import pytest

from agent6 import paths
from agent6.config import model, provider_config, provider_templates, secret_store
from agent6.ui.cli import completers, connect, connect_credential, connect_entry
from agent6.ui.cli import entry as cli_entry
from tests.unit import test_sessions_remove_confirm as terminal


@pytest.fixture
def config(tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch) -> pathlib.Path:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("HOME", str(tmp_path))
    for key in ("CONFIG", "CACHE", "STATE", "DATA"):
        monkeypatch.setenv(f"XDG_{key}_HOME", str(tmp_path / key.lower()))
    path = tmp_path / "config/agent6/config.toml"
    path.parent.mkdir(parents=True)
    return path


def test_templates_load_and_hold_only_connection_settings() -> None:
    templates = provider_templates.PROVIDER_TEMPLATES
    assert sorted(templates) == [
        "ant",
        "anthropic",
        "bedrock-claude",
        "bedrock-openai",
        "chatgpt",
        "claude",
        "ollama",
        "openai",
        "openrouter",
    ]
    for name, template in templates.items():
        fields = dict(template)
        assert fields.keys() <= {
            "api_key_env",
            "auth_style",
            "backend",
            "base_url",
            "token_command",
        }
        if isinstance(url := fields.get("base_url"), str):
            fields["base_url"] = url.replace("{region}", "us-east-1")
        cfg = model.Config.model_validate({"providers": {name: fields}})
        assert cfg.providers[name].backend == fields["backend"]


def test_connect_lists_and_completes_the_templates(
    config: pathlib.Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("builtins.input", mock.Mock(return_value="ant"))
    assert connect._resolve_provider_name("") == "ant"
    assert capsys.readouterr().out.strip() == (
        "Templates: ant, anthropic, bedrock-claude, bedrock-openai, chatgpt, claude, "
        "ollama, openai, openrouter (or any custom name)."
    )
    assert "ant" in completers._complete_providers("an")
    assert completers._complete_providers("bedrock-") == ["bedrock-claude", "bedrock-openai"]


def test_only_a_name_without_a_template_is_offered_the_openai_backend(
    config: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Enter gave vLLM, llama.cpp and LM Studio, which have no template, the `anthropic` backend."""
    url = "http://localhost:8000/v1"
    asked = mock.Mock(side_effect=["", url, "none"])
    monkeypatch.setattr("builtins.input", asked)
    assert cli_entry.main(["connect", "mylocal", "--no-verify"]) == 0
    assert asked.call_args_list[0] == mock.call(
        "Backend for 'mylocal' (anthropic/openai/chatgpt/responses/claude_code) [openai]: "
    )
    assert tomllib.loads(config.read_text())["providers"]["mylocal"] == {
        "backend": "openai",
        "base_url": url,
    }
    asked.reset_mock()
    for name, template in provider_templates.PROVIDER_TEMPLATES.items():
        backend = str(template["backend"])
        assert connect_entry.prompt_backend(name, backend, "") == backend
    asked.assert_not_called()


@contextlib.contextmanager
def _connect_on_terminal(
    *args: str, setup: str = ""
) -> Generator[tuple[int, subprocess.Popen[bytes]]]:
    master, slave = pty.openpty()
    proc = subprocess.Popen(
        [
            sys.executable,
            "-c",
            setup + "\nfrom agent6.ui.cli import entry; raise SystemExit(entry.main())",
            "connect",
            *args,
        ],
        stdin=slave,
        stdout=slave,
        stderr=slave,
    )
    os.close(slave)
    try:
        yield master, proc
    finally:
        os.close(master)
        if proc.poll() is None:
            proc.kill()
            proc.wait()


@pytest.mark.parametrize("answer", ["n", "y"])
def test_ant_consent_on_a_terminal(config: pathlib.Path, answer: str) -> None:
    config.write_text("# keep\n")
    with _connect_on_terminal("ant") as (master, proc):
        shown = terminal.read_pty(master, b"Write it? [y/N]: ")
        assert "api.anthropic.com" in shown and "outside the sandbox" in shown
        assert "ant auth print-credentials --access-token" in shown
        assert "Write it? [y/N]:" in shown
        assert config.read_text() == "# keep\n"
        os.write(master, f"{answer}\n".encode())
        if answer == "y":
            after = terminal.read_pty(master, b"Model: ")
            assert "gets its token from its token_command" in after
            assert "API key for" not in after and "No default model yet; pick one for ant" in after
            os.write(master, b"\n")
        code = proc.wait(timeout=20)
    if answer == "n":
        assert code == 2 and config.read_text() == "# keep\n"
    else:
        assert code == 0
        assert tomllib.loads(config.read_text())["providers"]["ant"] == {
            "backend": "anthropic",
            "auth_style": "bearer",
            "token_command": ["ant", "auth", "print-credentials", "--access-token"],
        }
    assert not config.with_name("secrets.toml").exists()


@pytest.mark.parametrize("answer", ["n", "", EOFError()])
def test_declining_the_command_says_nothing_was_written(
    config: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    answer: str | EOFError,
) -> None:
    """A no, Enter or end of input exits 2 with the reason, not in silence."""
    config.write_text("# keep\n")
    monkeypatch.setattr("builtins.input", mock.Mock(side_effect=[answer]))
    assert cli_entry.main(["connect", "ant"]) == 2
    assert capsys.readouterr().err == (
        "[providers.ant] not written: its token_command was declined.\n"
    )
    assert config.read_text() == "# keep\n"


def test_approval_names_the_effective_host_and_preserves_existing_values(
    config: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    config.write_text(
        '[providers.ant]\nbackend = "anthropic"\n'
        'base_url = "https://models.example/v1"\nauth_style = "x_api_key"\n'
    )
    monkeypatch.setattr("builtins.input", mock.Mock(return_value="yes"))
    assert cli_entry.main(["connect", "ant"]) == 0
    assert "sends the token it prints to models.example:" in capsys.readouterr().out
    assert tomllib.loads(config.read_text())["providers"]["ant"]["auth_style"] == "x_api_key"


def test_approval_names_the_host_the_written_config_sends_to(
    config: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """A repo base_url over a global gateway: the global write also reaches the gateway."""
    config.write_text(
        '[providers.ant]\nbackend = "anthropic"\nbase_url = "https://gateway.example/v1"\n'
    )
    repo = paths.repo_config_path(pathlib.Path.cwd())
    repo.parent.mkdir(parents=True)
    repo.write_text('[providers.ant]\nbase_url = "https://api.anthropic.com/v1"\n')
    monkeypatch.setattr("builtins.input", mock.Mock(return_value="yes"))
    assert cli_entry.main(["connect", "ant"]) == 0
    assert (
        "sends the token it prints to api.anthropic.com here, where the repo config sets"
        " base_url above the global config this command writes, and to gateway.example where"
        " the repo config does not set base_url:"
    ) in capsys.readouterr().out
    assert "token_command" in tomllib.loads(config.read_text())["providers"]["ant"]


def test_existing_command_needs_no_new_consent_or_key(
    config: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    original = '[providers.ant]\nbackend = "anthropic"\ntoken_command = ["other"]\n'
    config.write_text(original)
    monkeypatch.setattr("builtins.input", pytest.fail)
    assert cli_entry.main(["connect", "ant"]) == 0
    assert config.read_text() == original


def test_repo_connect_keeps_a_global_sign_in(
    config: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config.write_text(
        '[providers.ant]\nbackend = "anthropic"\nauth_style = "bearer"\n'
        '[providers.ant.oauth]\nissuer = "https://login.example"\nclient_id = "abc"\n'
        'token_endpoint = "https://login.example/token"\n'
        'authorization_endpoint = "https://login.example/auth"\n'
    )
    sign_in = mock.Mock(return_value=0)
    monkeypatch.setattr(connect_credential, "_sign_in", sign_in)
    monkeypatch.setattr("builtins.input", pytest.fail)
    assert cli_entry.main(["connect", "ant", "--repo"]) == 0
    sign_in.assert_called_once()


def test_connect_on_a_terminal_warns_of_the_missing_key_once(
    config: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """The warning came after the blank key, before the model list and after the pick."""
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    setup = """
from unittest import mock
from agent6.models import choices
choices.provider_model_choices = mock.Mock(return_value=["m1", "m2"])
"""
    with _connect_on_terminal("anthropic", setup=setup) as (master, proc):
        shown = terminal.read_pty(master, b"blank for none): ")
        os.write(master, b"\n")
        shown += terminal.read_pty(master, b"Model (name or number): ")
        os.write(master, b"2\n")
        with contextlib.suppress(OSError):  # the terminal closed
            while chunk := os.read(master, 4096):
                shown += chunk.decode()
        assert proc.wait(timeout=20) == 0
    warning = "WARNING: no API key for [providers.anthropic] (Anthropic)."
    assert "Set [models.default] = anthropic/m2" in shown, shown
    assert shown.count(warning) == 1, shown
    # Each later command warns again.
    for args in (["model"], ["model", "default", "anthropic/m1"]):
        assert cli_entry.cli_main(args) == 0
        assert capsys.readouterr().err.count(warning) == 1


@pytest.mark.parametrize(
    ("name", "backend"), [("bedrock-claude", "anthropic"), ("bedrock-openai", "openai")]
)
def test_bedrock_connect_on_a_terminal(
    config: pathlib.Path, monkeypatch: pytest.MonkeyPatch, name: str, backend: str
) -> None:
    """Both formats need a regional endpoint before the key and default model prompts."""
    monkeypatch.delenv("AWS_BEARER_TOKEN_BEDROCK", raising=False)
    setup = """
from unittest import mock
from agent6.models import cache
cache.fetch_models_live = mock.Mock(return_value=[])
"""
    offered = f"https://bedrock-runtime.{{region}}.amazonaws.com/{backend}/v1"
    url = offered.replace("{region}", "us-east-1")
    with _connect_on_terminal(name, "--no-verify", setup=setup) as (master, proc):
        assert f"Base URL [{offered}]: " in terminal.read_pty(master, b"]: ")
        os.write(master, f"{url}\n".encode())
        shown = terminal.read_pty(master, b"): ")
        assert f"Wrote [providers.{name}] to {config}." in shown
        assert f"API key for {name} (input masked, blank for none): " in shown
        os.write(master, b"test-key\n")
        assert f"No known models for {name}." in terminal.read_pty(master, b"Model: ")
        os.write(master, b"\n")
        assert proc.wait(timeout=20) == 0
    saved = tomllib.loads(config.read_text())["providers"][name]
    assert saved == {
        "backend": backend,
        "base_url": url,
        "api_key_env": "AWS_BEARER_TOKEN_BEDROCK",
    }
    assert secret_store.resolve_api_key(name, saved["api_key_env"]) == "test-key"
    monkeypatch.setenv("AWS_BEARER_TOKEN_BEDROCK", "env-key")
    assert secret_store.resolve_api_key(name, saved["api_key_env"]) == "env-key"


@pytest.mark.parametrize(
    ("answer", "refusal"),
    [("\n", "base_url '{url}' has '{{region}}' in its host"), ("", "no input.")],
    ids=["enter", "eof"],
)
def test_bedrock_refuses_the_placeholder_before_any_write(
    config: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    answer: str,
    refusal: str,
) -> None:
    config.write_text("# keep\n")
    monkeypatch.setattr(sys, "stdin", io.StringIO(answer))
    assert cli_entry.cli_main(["connect", "bedrock-claude", "--no-verify"]) == 2
    output = capsys.readouterr()
    offered = "https://bedrock-runtime.{region}.amazonaws.com/anthropic/v1"
    assert output.out.count("Base URL [") == 1
    assert output.err == f"ERROR: {refusal.format(url=offered)}\n"
    assert "model default" not in output.out
    assert config.read_text() == "# keep\n"
    assert not config.with_name("secrets.toml").exists()


@pytest.mark.parametrize(
    ("name", "backend"), [("bedrock-claude", "anthropic"), ("bedrock-openai", "openai")]
)
def test_bedrock_keeps_an_explicit_url_and_key_variable(
    config: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    name: str,
    backend: str,
) -> None:
    url = "https://gateway.example/v1"
    original = (
        f'[providers.{name}]\nbackend = "{backend}"\nbase_url = "{url}"\napi_key_env = "MY_KEY"\n'
    )
    config.write_text(original)
    monkeypatch.setattr(sys, "stdin", io.StringIO("\n\n"))
    assert cli_entry.main(["connect", name, "--no-verify"]) == 0
    out = capsys.readouterr().out
    assert "Backend for" not in out and "Credential for" not in out
    if backend == "openai":
        assert f"Base URL [{url}]: " in out
    else:
        assert "Base URL" not in out
    assert config.read_text() == original


def test_bedrock_template_precedes_an_implicit_backend_url(
    config: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """A backend alone must not point a Bedrock key at the backend's default host."""
    config.write_text('[providers.bedrock-claude]\nbackend = "anthropic"\napi_key_env = "MY_KEY"\n')
    url = "https://bedrock-runtime.us-east-1.amazonaws.com/anthropic/v1"
    monkeypatch.setattr(sys, "stdin", io.StringIO(f"{url}\n\n"))
    assert cli_entry.main(["connect", "bedrock-claude", "--repo", "--no-verify"]) == 0
    assert "Base URL [https://bedrock-runtime.{region}." in capsys.readouterr().out
    repo = paths.repo_config_path(pathlib.Path.cwd())
    assert tomllib.loads(repo.read_text())["providers"]["bedrock-claude"] == {
        "backend": "anthropic",
        "base_url": url,
    }


def test_bedrock_keeps_the_endpoint_outside_the_repo(
    config: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """A URL in the repo alone left the global key pointed at the backend's default host."""
    repo = paths.repo_config_path(pathlib.Path.cwd())
    repo.parent.mkdir(parents=True)
    url = "https://bedrock-runtime.us-east-1.amazonaws.com/anthropic/v1"
    repo.write_text(f'[providers.bedrock-claude]\nbackend = "anthropic"\nbase_url = "{url}"\n')
    monkeypatch.setattr(sys, "stdin", io.StringIO("\n"))
    assert cli_entry.main(["connect", "bedrock-claude", "--no-verify"]) == 0
    assert "Base URL" not in capsys.readouterr().out
    assert tomllib.loads(config.read_text())["providers"]["bedrock-claude"] == {
        "backend": "anthropic",
        "base_url": url,
        "api_key_env": "AWS_BEARER_TOKEN_BEDROCK",
    }


@pytest.mark.parametrize("url", ["", "https://models.example/v1"])
def test_custom_anthropic_url_only_pins_an_explicit_answer(
    config: pathlib.Path, monkeypatch: pytest.MonkeyPatch, url: str
) -> None:
    prompts = mock.Mock(side_effect=["anthropic", url, "key"])
    monkeypatch.setattr("builtins.input", prompts)
    monkeypatch.setattr(connect.common, "read_secret", mock.Mock(return_value=""))
    assert cli_entry.main(["connect", "gateway"]) == 0
    assert prompts.call_args_list[1] == mock.call("Base URL [https://api.anthropic.com/v1]: ")
    saved = tomllib.loads(config.read_text())["providers"]["gateway"]
    assert saved == ({"backend": "anthropic", "base_url": url} if url else {"backend": "anthropic"})
    entry = connect_entry.current_entry("gateway", ())
    assert isinstance(entry, provider_config.AnthropicProviderEntry)
    assert entry.server_compaction is (not url)


@pytest.mark.parametrize("issuer", ["https://login.example", ""])
def test_custom_oauth_walk_on_a_terminal(config: pathlib.Path, issuer: str) -> None:
    """Only the grant exchange and the model picker are offline doubles."""
    setup = """
from unittest import mock
from agent6.ui.cli import connect, connect_oauth
from agent6.providers import oauth_protocol
connect_oauth.sign_in_grant = mock.Mock(
    return_value=oauth_protocol.TokenGrant('test-access', 'test-refresh', 3600.0)
)
connect.model.offer_default_model = mock.Mock()
"""
    with _connect_on_terminal("work", "--no-verify", setup=setup) as (master, proc):

        def reply(prompt: str, answer: str) -> None:
            seen = terminal.read_pty(master, prompt.encode())
            assert prompt in seen
            os.write(master, (answer + "\n").encode())

        reply(
            "Backend for 'work' (anthropic/openai/chatgpt/responses/claude_code) [openai]: ",
            "anthropic",
        )
        reply("Base URL [https://api.anthropic.com/v1]: ", "https://models.example/v1")
        reply("Credential for work (key/oauth/none) [key]: ", "oauth")
        reply("issuer (blank for a key): ", issuer)
        if issuer:
            reply("client_id: ", "example-client")
            reply("token_endpoint: ", issuer + "/token")
            reply("authorization_endpoint (blank for device): ", "")
            reply("device_authorization_endpoint (blank for none): ", issuer + "/device")
            reply("scopes (space-separated, blank for none): ", "read write")
            assert "Signed in; the grant is saved" in terminal.read_pty(master, b"(0600)")
        else:
            reply("API key for work (input masked, blank for none): ", "")
        assert proc.wait(timeout=20) == 0
    saved = tomllib.loads(config.read_text())["providers"]["work"]
    assert config.with_name("secrets.toml").exists() == bool(issuer)
    if issuer:
        assert saved["auth_style"] == "bearer"
        assert saved["oauth"] == {
            "issuer": issuer,
            "client_id": "example-client",
            "token_endpoint": issuer + "/token",
            "device_authorization_endpoint": issuer + "/device",
            "scopes": ["read", "write"],
        }
    else:
        assert "oauth" not in saved and "auth_style" not in saved


_WORK = '[providers.work]\nbackend = "openai"\nbase_url = "https://old.example/v1"\n'
_SAVED = "A key for 'work' is saved in secrets.toml; `none` removes it."
_REMOVED = "Removed stored credentials for 'work' from secrets.toml (locally only)."


def test_none_removes_the_saved_key_before_a_request_leaves(config: pathlib.Path) -> None:
    """After `none`, the model picker of the same command sent the saved key to the new URL."""
    config.write_text(_WORK)
    secret_store.save_secret("work", "sk-old")
    setup = """
import httpx2
from agent6.config import secret_store
from agent6.providers import transport

def request(method, url, *, headers, **_):
    saved = secret_store.resolve_api_key("work", None)
    print(f"SENT {url} authorization={headers.get('authorization')} saved={saved}")
    return httpx2.Response(200, json={"data": [{"id": "m1"}]}, request=httpx2.Request(method, url))

transport.http_request = request
"""
    with _connect_on_terminal("work", setup=setup) as (master, proc):
        terminal.read_pty(master, b"[openai]: ")
        os.write(master, b"\n")
        terminal.read_pty(master, b"Base URL [https://old.example/v1]: ")
        os.write(master, b"https://new.example/v1\n")
        asked = terminal.read_pty(master, b"Credential for work (key/oauth/none) [key]: ")
        os.write(master, b"none\n")
        after = terminal.read_pty(master, b"Model (name or number): ")
        os.write(master, b"\n")
        assert proc.wait(timeout=20) == 0
    assert _SAVED in asked
    sent = "SENT https://new.example/v1/models authorization=None saved=None"
    assert [line for line in after.splitlines() if line in (_REMOVED, sent)] == [_REMOVED, sent]
    assert after.count("SENT ") == 1
    assert secret_store.resolve_api_key("work", None) is None


_VARIABLE_KEY = (
    "[agent6] WARNING: the variable CST_NONE_KEY still supplies a key for 'work'"
    " (api_key_env in [providers.work])."
)
_VARIABLE_UNSET = (
    "[agent6] WARNING: no API key for [providers.work]: its api_key_env, CST_NONE_KEY, is not set."
    " Set it, run `agent6 connect`, or remove api_key_env when the endpoint takes no key."
)
_NEEDS_KEY = "[agent6] WARNING: no API key for [providers.work] (Anthropic). Run `agent6 connect`."
_KEYLESS = "No key entered; assuming an unauthenticated/local endpoint."


@pytest.mark.parametrize(
    ("backend", "stored", "variable", "out", "err"),
    [
        ("openai", "key", None, [_SAVED, _REMOVED], ""),
        ("openai", "key", "sk-env", [_SAVED, _REMOVED], _VARIABLE_KEY),
        ("openai", "", "sk-env", [], _VARIABLE_KEY),
        ("openai", "key", "", [_SAVED, _REMOVED], _VARIABLE_UNSET),
        ("openai", "", "", [], _VARIABLE_UNSET),
        ("anthropic", "key", None, [_SAVED, _REMOVED], _NEEDS_KEY),
        ("openai", "sign-in", None, [_REMOVED], ""),
        ("openai", "", None, [_KEYLESS], ""),
    ],
    ids=[
        "key",
        "key-and-variable",
        "variable",
        "key-and-unset-variable",
        "unset-variable",
        "key-required",
        "old-sign-in",
        "nothing",
    ],
)
def test_none_says_what_it_removed_and_what_a_run_still_sends(
    config: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    backend: str,
    stored: str,
    variable: str | None,
    out: list[str],
    err: str,
) -> None:
    """`none` read "No key entered; the key from secrets.toml stays in use." and kept the key."""
    named = 'api_key_env = "CST_NONE_KEY"\n' if variable is not None else ""
    config.write_text(_WORK.replace("openai", backend) + named)
    monkeypatch.setenv("CST_NONE_KEY", variable or "")
    if stored == "key":
        secret_store.save_secret("work", "sk-old")
    elif stored:
        secret_store.save_oauth_grant(
            "work", secret_store.StoredGrant("b1", "AT", "RT", 1.0, None, "", 0.0, None)
        )
    monkeypatch.setattr("builtins.input", mock.Mock(side_effect=["", "", "none"]))
    monkeypatch.setattr(connect.model, "offer_default_model", mock.Mock())
    assert cli_entry.main(["connect", "work"]) == 0
    shown = capsys.readouterr()
    held, *said = shown.out.splitlines()
    assert held == f"[providers.work] in {config} already holds these values."
    assert said == out
    assert shown.err.removesuffix("\n") == err
    assert "work" not in secret_store.load_secrets().get("providers", {})


@pytest.mark.parametrize("refusal", ["unsafe permissions", "could not take the lock"])
def test_a_key_none_cannot_remove_ends_the_command(
    config: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    refusal: str,
) -> None:
    """The model picker never runs beside a key `none` left; an unreadable file asks nothing."""
    config.write_text(_WORK)
    path = secret_store.save_secret("work", "sk-old")
    if refusal == "unsafe permissions":
        path.chmod(0o644)
    else:
        path.with_name("secrets.toml.lock").mkdir()  # no process can open it as a file
    asked = mock.Mock(side_effect=["", "https://new.example/v1", "none"])
    monkeypatch.setattr("builtins.input", asked)
    offer = mock.Mock()
    monkeypatch.setattr(connect.model, "offer_default_model", offer)
    assert cli_entry.main(["connect", "work"]) == 2
    shown = capsys.readouterr()
    assert refusal in shown.err and _REMOVED not in shown.out
    assert asked.call_count == (2 if refusal == "unsafe permissions" else 3)
    offer.assert_not_called()


@pytest.mark.parametrize(
    ("block", "repo_url", "answers", "hosts"),
    [
        (_WORK, "", ["", "https://new.example/v1", ""], "new.example"),
        (_WORK, "", ["", "https://old.example/v1", ""], ""),
        (_WORK, "", ["", "", ""], ""),
        ('[providers.work]\nbackend = "anthropic"\n', "", ["openai", "", ""], "api.openai.com"),
        (
            _WORK,
            "https://repo.example/v1",
            ["", "https://new.example/v1", ""],
            "repo.example here, where the repo config sets base_url above the global config this"
            " command writes, and to new.example where the repo config does not set base_url",
        ),
        (_WORK, "https://repo.example/v1", ["", "", ""], "repo.example"),
        (_WORK, "https://repo.example/v1", ["", "https://old.example/v1", ""], ""),
        (_WORK + "[budget]\nbogus = 1\n", "", ["", "https://new.example/v1"], "new.example"),
    ],
    ids=[
        "typed",
        "typed-same",
        "enter",
        "backend",
        "shadowed",
        "shadowed-enter",
        "shadowed-same",
        "config-does-not-load",
    ],
)
def test_the_blank_key_prompt_names_the_new_host_of_a_kept_key(
    config: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    block: str,
    repo_url: str,
    answers: list[str],
    hosts: str,
) -> None:
    """A blank kept the saved key for the endpoint just typed, and no prompt named its host."""
    config.write_text(block)
    if repo_url:
        repo = paths.repo_config_path(pathlib.Path.cwd())
        repo.parent.mkdir(parents=True)
        repo.write_text(f'[providers.work]\nbase_url = "{repo_url}"\n')
    secret_store.save_secret("work", "sk-old")
    monkeypatch.setattr("builtins.input", mock.Mock(side_effect=answers))
    read = mock.Mock(return_value="")
    monkeypatch.setattr(connect.common, "read_secret", read)
    monkeypatch.setattr(connect.model, "offer_default_model", mock.Mock())
    assert cli_entry.main(["connect", "work"]) == 0
    kept = "blank keeps the key from secrets.toml" + f" and sends it to {hosts}" * bool(hosts)
    read.assert_called_once_with(f"API key for work (input masked, {kept}): ")
    assert "No key entered; the key from secrets.toml stays in use." in capsys.readouterr().out
    assert secret_store.resolve_api_key("work", None) == "sk-old"


@pytest.mark.parametrize(
    ("block", "typed"),
    [(_WORK, "https://new.example/v1"), ('[providers.work]\nbackend = "anthropic"\n', "")],
    ids=["changed", "unchanged"],
)
def test_the_blank_key_prompt_names_the_host_a_config_file_sends_a_kept_key_to(
    config: pathlib.Path, monkeypatch: pytest.MonkeyPatch, block: str, typed: str
) -> None:
    """The model picker reads `--config`: it sent the kept key to a host no prompt named."""
    config.write_text(block)
    overlay = config.with_name("overlay.toml")
    overlay.write_text('[providers.work]\nbase_url = "https://overlay.example/v1"\n')
    secret_store.save_secret("work", "sk-old")
    monkeypatch.setattr("builtins.input", mock.Mock(side_effect=["", typed, ""]))
    read = mock.Mock(return_value="")
    monkeypatch.setattr(connect.common, "read_secret", read)
    monkeypatch.setattr(connect.model, "offer_default_model", mock.Mock())
    assert cli_entry.main(["--config", str(overlay), "connect", "work"]) == 0
    hosts = (
        f" and sends it to overlay.example here, where --config {overlay} sets base_url above the"
        f" global config this command writes, and to new.example where --config {overlay} does not"
        " set base_url"
    )
    read.assert_called_once_with(
        "API key for work (input masked, blank keeps the key from secrets.toml"
        f"{hosts * bool(typed)}): "
    )


def test_a_template_names_the_new_host_of_a_key_its_variable_supplies(
    config: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A template name has no `none`, so its key prompt alone says where the kept key goes."""
    monkeypatch.setenv("AWS_BEARER_TOKEN_BEDROCK", "env-key")
    url = "https://bedrock-runtime.us-east-1.amazonaws.com/openai/v1"
    config.write_text(
        f'[providers.bedrock-openai]\nbackend = "openai"\nbase_url = "{url}"\n'
        'api_key_env = "AWS_BEARER_TOKEN_BEDROCK"\n'
    )
    moved = url.replace("us-east-1", "eu-west-1")
    monkeypatch.setattr("builtins.input", mock.Mock(side_effect=[moved]))
    read = mock.Mock(return_value="")
    monkeypatch.setattr(connect.common, "read_secret", read)
    monkeypatch.setattr(connect.model, "offer_default_model", mock.Mock())
    assert cli_entry.main(["connect", "bedrock-openai"]) == 0
    read.assert_called_once_with(
        "API key for bedrock-openai (input masked, blank keeps the key from"
        " AWS_BEARER_TOKEN_BEDROCK and sends it to bedrock-runtime.eu-west-1.amazonaws.com): "
    )


def test_refusing_an_insecure_issuer_leaves_the_auth_style_alone(
    config: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    answers = [
        "anthropic",
        "",
        "oauth",
        "https://issuer.example",
        "client",
        "http://issuer.example/token",
        "https://issuer.example/auth",
        "",
        "",
    ]
    monkeypatch.setattr("builtins.input", mock.Mock(side_effect=answers))
    monkeypatch.setattr(connect_credential, "_sign_in", mock.Mock(side_effect=AssertionError))
    assert cli_entry.main(["connect", "work"]) == 2
    assert "is plain http off a loopback address" in capsys.readouterr().err
    assert tomllib.loads(config.read_text())["providers"]["work"] == {"backend": "anthropic"}

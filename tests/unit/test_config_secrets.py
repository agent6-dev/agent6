# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""The config secret target writes credentials without exposing their values."""

from __future__ import annotations

import argparse
import pathlib
import stat
import tomllib

import pytest

from agent6 import paths
from agent6.config import secret_store, validation
from agent6.ui.cli import completers, entry


def _run(argv: list[str]) -> int:
    try:
        return entry.main(argv)
    except SystemExit as exc:
        return int(exc.code or 0)


def test_private_mcp_headers_follow_the_server_name_not_its_address(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.chdir(tmp_path)
    url = "mcp.servers.notes.url"
    assert _run(["config", "set", url, "https://example.org/mcp"]) == 0
    key = 'mcp.servers.notes.headers."X.Scope"'
    other = "mcp.servers.notes.headers.X-Key"
    value = 'literal ${NOTES_KEY} "quoted"\\key'
    assert _run(["config", "set", "--secret", key.lower(), "first-private-value"]) == 0
    assert _run(["config", "set", "--secret", other, "private-sibling"]) == 0
    assert _run(["config", "set", "--secret", key, value]) == 0
    path = paths.secrets_path()
    assert stat.S_IMODE(path.stat().st_mode) == 0o600
    assert "[mcp.servers.notes.headers]" in path.read_text()
    assert _run(["config", "set", url, "https://example.com/mcp"]) == 0
    assert secret_store.load_secrets()["mcp"]["servers"]["notes"]["headers"] == {
        "X.Scope": value,
        "X-Key": "private-sibling",
    }
    for verb in ("set", "unset"):
        args = argparse.Namespace(config_command=verb, secret=True, key=key)
        assert completers._complete_config_keys("mcp.", parsed_args=args) == [key, other]
        assert completers._complete_config_values("", args) == []
    before = paths.global_config_path().read_bytes()
    assert _run(["config", "set", other, "not-public"]) == 2
    assert paths.global_config_path().read_bytes() == before
    written = capsys.readouterr()
    assert f"Set {key} in {path}" in written.out
    for flag in ((), ("--json",)):
        assert _run(["config", "show", "mcp", *flag]) == 0
        shown = capsys.readouterr()
        assert "example.com" in shown.out and "mcp.servers.notes.headers" not in shown.out
        assert "X.Scope" not in shown.out and "X-Key" not in shown.out
        for secret in ("first-private-value", "private-sibling", "NOTES_KEY"):
            assert secret not in written.out + written.err + shown.out + shown.err
    assert _run(["config", "unset", "--secret", key.lower()]) == 0
    assert secret_store.load_secrets()["mcp"]["servers"]["notes"] == {
        "headers": {"X-Key": "private-sibling"}
    }
    assert _run(["mcp", "remove", "notes"]) == 0
    assert "notes" not in secret_store.load_secrets().get("mcp", {}).get("servers", {})
    assert "private-sibling" not in capsys.readouterr().out


def test_secret_header_help_and_public_table_refusal(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.chdir(tmp_path)
    for verb in ("set", "unset"):
        assert _run(["config", verb, "--help"]) == 0
        help_text = " ".join(capsys.readouterr().out.split())
        assert "mcp.servers.<name>.headers.<HEADER>" in help_text
        assert "shell history" in help_text and "process list" in help_text
    overlay = tmp_path / "notes.toml"
    overlay.write_text(
        '[mcp.servers.notes]\nurl = "https://example.org"\n'
        '[mcp.servers.notes.headers]\nX = "test"\n'
    )
    with pytest.raises(validation.ConfigError, match=r"mcp\.servers\.notes\.headers: unknown key"):
        _run(["--config", str(overlay), "config", "show"])


@pytest.mark.parametrize(
    ("field", "reason"),
    [
        ('""', "HTTP field-name token"),
        ('"bad name"', "HTTP field-name token"),
        (
            "aUthOrization",
            "use mcp.servers.notes.token_env or agent6 connect mcp.notes for Authorization",
        ),
        *[
            (key, "the MCP client owns this header")
            for key in (
                "aCCept",
                "Accept-X",
                "Connection",
                "Content-X",
                "Expect",
                "Host",
                "Keep-Alive",
                "Last-Event-Id",
                "McP-X",
                "Origin",
                "Proxy-Authenticate",
                "Proxy-Authorization",
                "Proxy-Connection",
                "Te",
                "Trailer",
                "Transfer-Encoding",
                "Upgrade",
                "User-Agent",
            )
        ],
    ],
)
def test_private_mcp_header_name_refusal_on_write_and_read(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    field: str,
    reason: str,
) -> None:
    monkeypatch.chdir(tmp_path)
    path = secret_store.save_secret("anthropic", "kept")
    paths.global_config_path().write_text('[mcp.servers.notes]\nurl = "https://example.org"\n')
    key = f"mcp.servers.notes.headers.{field}"
    before = path.read_bytes()
    assert _run(["config", "set", "--secret", key, "private-value"]) == 2
    assert path.read_bytes() == before
    path.write_text(f'[mcp.servers.notes.headers]\n{field} = "private-value"\n')
    assert _run(["mcp", "list"]) == 0
    shown = capsys.readouterr()
    for text in (shown.err, shown.out):
        assert key in text and reason in text and "private-value" not in text
    assert "sign-in unreadable" not in shown.out


@pytest.mark.parametrize(
    "value", ["", " private", "private ", "privaté", *("private" + c for c in "\0\r\n\t\x1b\x7f")]
)
def test_private_mcp_header_value_refusal_leaves_the_file_alone(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    value: str,
) -> None:
    monkeypatch.chdir(tmp_path)
    path = secret_store.save_secret("anthropic", "kept")
    paths.global_config_path().write_text('[mcp.servers.notes]\nurl = "https://example.org"\n')
    key = "mcp.servers.notes.headers.X-Key"
    before = path.read_bytes()
    assert _run(["config", "set", "--secret", key, value]) == 2
    shown = capsys.readouterr()
    assert key in shown.err and ("printable ASCII" if value else "nonempty") in shown.err
    assert "privat" not in shown.out + shown.err and path.read_bytes() == before


def test_a_conflict_does_not_prevent_unsetting_the_last_header(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.chdir(tmp_path)
    path = secret_store.save_secret("anthropic", "kept")
    paths.global_config_path().write_text('[mcp.servers.notes]\ncommand = ["notes"]\n')
    key = "mcp.servers.notes.headers.X-Key"
    assert _run(["config", "set", "--secret", key, "private-value"]) == 2
    assert "only a url server takes HTTP headers" in capsys.readouterr().err
    path.write_text(
        '[mcp.servers.notes.env]\nKEEP = "kept"\n'
        '[mcp.servers.notes.headers]\nx-key = "private-value"\n'
    )
    assert _run(["config", "unset", "--secret", key]) == 0
    assert secret_store.load_secrets()["mcp"]["servers"]["notes"] == {"env": {"KEEP": "kept"}}


def test_a_header_for_a_name_that_is_not_configured_names_the_server(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """A mistyped name read as a server of the wrong transport."""
    monkeypatch.chdir(tmp_path)
    path = secret_store.save_secret("anthropic", "kept")
    paths.global_config_path().write_text('[mcp.servers.notes]\nurl = "https://example.org"\n')
    before = path.read_bytes()
    key = "mcp.servers.note.headers.X-Key"
    assert _run(["config", "set", "--secret", key, "private-value"]) == 2
    assert capsys.readouterr().err == (
        "ERROR: [mcp.servers.note.headers] in secrets.toml: no MCP server named 'note';"
        " set mcp.servers.note.url first\n"
    )
    assert path.read_bytes() == before


def test_stdio_secrets_are_private_literal_entries_listed_by_name_only(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.chdir(tmp_path)
    key = "mcp.servers.notes.env.NOTES_KEY"
    value = '  privateNotesKey"notes\\key  '
    assert _run(["config", "set", "--secret", key, value]) == 0
    path = paths.secrets_path()
    assert stat.S_IMODE(path.stat().st_mode) == 0o600
    assert tomllib.loads(path.read_text())["mcp"]["servers"]["notes"]["env"] == {"NOTES_KEY": value}
    assert not paths.global_config_path().exists()
    paths.global_config_path().write_text(
        '[mcp.servers.notes]\ncommand = ["true"]\npass_env = ["ROOT"]\n'
    )
    sibling = 'mcp.servers.notes.env."notes.region"'
    assert _run(["config", "set", "--secret", sibling, "sibling-value"]) == 0
    assert _run(["config", "unset", "--secret", sibling]) == 0
    output = capsys.readouterr()
    assert f"Set {key} in {path}" in output.out and f"Unset {sibling} in {path}" in output.out
    assert (
        "privateNotesKey" not in output.out + output.err
        and "sibling-value" not in output.out + output.err
    )
    args = argparse.Namespace(config_command="unset", secret=True)
    assert completers._complete_config_keys("mcp.", parsed_args=args) == [key]
    for argv in (["config", "show", "mcp"], ["config", "show", "--json"], ["connect", "--status"]):
        assert _run(argv) == 0
        shown = capsys.readouterr()
        assert "NOTES_KEY" not in shown.out and "privateNotesKey" not in shown.out + shown.err
    assert _run(["mcp", "list"]) == 0
    listed = capsys.readouterr()
    assert "env ROOT" in listed.out and "secrets.toml: NOTES_KEY" in listed.out
    assert "privateNotesKey" not in listed.out + listed.err and "notes.region" not in listed.out
    assert _run(["config", "unset", "--secret", key]) == 0
    assert "notes" not in secret_store.load_secrets().get("mcp", {}).get("servers", {})


def test_mcp_remove_deletes_only_that_servers_credentials(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.chdir(tmp_path)
    path = secret_store.save_secret("anthropic", "private-provider-key")
    path.write_text(
        path.read_text()
        + '[mcp.servers.notes.env]\nKEY = "private-key"\n[mcp.servers.keep.env]\nKEY = "sibling"\n'
    )
    paths.global_config_path().write_text('[mcp.servers.notes]\ncommand = ["true"]\n')
    assert _run(["mcp", "remove", "notes"]) == 0
    shown = capsys.readouterr()
    assert "private-key" not in shown.out + shown.err
    assert "notes" not in paths.global_config_path().read_text()
    assert secret_store.load_secrets()["mcp"]["servers"] == {"keep": {"env": {"KEY": "sibling"}}}
    assert secret_store.resolve_api_key("anthropic", None) == "private-provider-key"


def test_mcp_remove_keeps_the_server_when_its_keys_cannot_be_deleted(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.chdir(tmp_path)
    path = secret_store.save_secret("anthropic", "private-provider-key")
    path.write_text(path.read_text() + '[mcp.servers.notes.env]\nKEY = "private-key"\n')
    paths.global_config_path().write_text('[mcp.servers.notes]\ncommand = ["true"]\n')
    path.with_name(path.name + ".lock").mkdir()
    assert _run(["mcp", "remove", "notes"]) == 1
    shown = capsys.readouterr()
    assert "server credentials could not be deleted" in shown.err and "lock" in shown.err
    assert "private-key" not in shown.out + shown.err
    assert "notes" in paths.global_config_path().read_text() and "private-key" in path.read_text()


@pytest.mark.parametrize(
    ("config", "repo_config", "refusal"),
    [
        (
            '[mcp]\nservers.notes = { command = ["true"] }\n',
            "",
            "notes is not written as a [mcp.servers.notes] table",
        ),
        (
            '[mcp.servers.notes]\ncommand = ["true"]\n',
            "[mcp.servers.notes]\nenabled = false\n",
            "removing notes would leave an invalid config",
        ),
    ],
    ids=["inline-table", "repo-entry-needs-it"],
)
def test_a_refused_mcp_remove_leaves_the_servers_saved_keys(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    config: str,
    repo_config: str,
    refusal: str,
) -> None:
    """The keys went before the refusal, and no line said so."""
    monkeypatch.chdir(tmp_path)
    path = secret_store.save_secret("anthropic", "private-provider-key")
    path.write_text(path.read_text() + '[mcp.servers.notes.env]\nKEY = "private-key"\n')
    paths.global_config_path().write_text(config)
    if repo_config:
        repo = paths.repo_config_path(tmp_path)
        repo.parent.mkdir(parents=True, exist_ok=True)
        repo.write_text(repo_config)
    before = path.read_text(), paths.global_config_path().read_text()
    assert _run(["mcp", "remove", "notes"]) == 2
    assert refusal in capsys.readouterr().err
    assert (path.read_text(), paths.global_config_path().read_text()) == before


def test_a_malformed_environment_is_neither_printed_nor_overwritten(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.chdir(tmp_path)
    path = secret_store.save_secret("anthropic", "private-provider-key")
    path.write_text(path.read_text() + '[mcp.servers.notes]\nenv = "private-key"\n')
    paths.global_config_path().write_text('[mcp.servers.notes]\ncommand = ["true"]\n')
    message = "[mcp.servers.notes.env] in secrets.toml must be a table"
    assert _run(["mcp", "list"]) == 0
    assert _run(["config", "set", "--secret", "mcp.servers.notes.env.KEY", "new-key"]) == 2
    shown = capsys.readouterr()
    assert f"environment unreadable: {message}" in shown.out and message in shown.err
    for value in ("private-key", "new-key"):
        assert value not in shown.out + shown.err
    assert "private-key" in path.read_text()


@pytest.mark.parametrize(
    ("server", "value", "reason"),
    [
        ('command = ["notes"]', "", "non-empty string"),
        ('command = ["notes"]\npass_env = ["KEY"]', "private-value", "pass_env"),
        ('url = "https://example.org/mcp"', "private-value", "an HTTP server has no environment"),
    ],
)
def test_secret_set_checks_the_effective_server_before_writing(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    server: str,
    value: str,
    reason: str,
) -> None:
    monkeypatch.chdir(tmp_path)
    overlay = tmp_path / "mcp.toml"
    overlay.write_text(f"[mcp.servers.notes]\n{server}\n")
    assert (
        _run(
            [
                "--config",
                str(overlay),
                "config",
                "set",
                "--secret",
                "mcp.servers.notes.env.KEY",
                value,
            ]
        )
        == 2
    )
    shown = capsys.readouterr()
    assert "mcp.servers.notes.env" in shown.err and reason in shown.err
    assert "private-value" not in shown.out + shown.err
    assert not paths.secrets_path().exists()


# The digit-only value is longer than any counter pytest puts in the temporary path it prints.
@pytest.mark.parametrize(
    "value", ["Bearer private-telemetry-token", "1234567890123", 'a"quoted"value']
)
def test_secret_set_round_trips_without_touching_config_or_printing_the_value(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    value: str,
) -> None:
    """A secret is a literal string in a private file, not an effective-config leaf."""
    monkeypatch.chdir(tmp_path)
    assert entry.main(["config", "set", "telemetry.headers", '["Authorization"]']) == 0
    config = paths.global_config_path().read_bytes()
    capsys.readouterr()
    assert _run(["config", "set", "--secret", "telemetry.headers.Authorization", value]) == 0
    result = capsys.readouterr()
    assert value not in result.out + result.err
    path = paths.secrets_path()
    assert stat.S_IMODE(path.stat().st_mode) == 0o600
    assert stat.S_IMODE(path.parent.stat().st_mode) == 0o700
    assert tomllib.loads(path.read_text())["telemetry"]["headers"] == {"Authorization": value}
    assert secret_store.telemetry_headers(("Authorization",)) == {"Authorization": value}
    assert paths.global_config_path().read_bytes() == config
    assert not paths.repo_config_path(tmp_path).exists()
    flags: list[str]
    for flags in ([], ["--json"]):
        assert entry.main(["config", "show", "telemetry", *flags]) == 0
        shown = capsys.readouterr()
        assert "Authorization" in shown.out
        assert value not in shown.out + shown.err


def test_secret_unset_preserves_other_headers_and_provider_credentials(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Removing one quoted header leaves its siblings and provider keys intact."""
    monkeypatch.chdir(tmp_path)
    path = secret_store.save_secret("anthropic", "private-provider-key")
    path.write_text(
        path.read_text()
        + '[telemetry.headers]\n"X.Scope" = "private-scope"\nAuthorization = "Bearer sibling"\n'
    )
    assert _run(["config", "unset", "--secret", 'telemetry.headers."X.Scope"']) == 0
    assert secret_store.telemetry_headers(("Authorization",)) == {"Authorization": "Bearer sibling"}
    assert secret_store.resolve_api_key("anthropic", None) == "private-provider-key"
    assert "X.Scope" not in tomllib.loads(path.read_text())["telemetry"]["headers"]
    result = capsys.readouterr()
    assert "private-scope" not in result.out + result.err
    assert stat.S_IMODE(path.stat().st_mode) == 0o600


def test_secret_unset_on_a_fresh_home_creates_no_file_or_directory(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A no-op unset does not create an open config directory through the lock writer."""
    monkeypatch.chdir(tmp_path)
    assert _run(["config", "unset", "--secret", "telemetry.headers.Authorization"]) == 0
    assert not paths.secrets_path().parent.exists()


@pytest.mark.parametrize("verb", ["set", "unset"])
@pytest.mark.parametrize(
    "key",
    [
        "sandbox.network",
        "providers.anthropic.api_key",
        "telemetry.headers",
        "telemetry.headers.Authorization.extra",
        'telemetry.headers.""',
        "telemetry.headers.Content-Type",
    ],
)
def test_secret_target_refuses_other_keys_without_writes(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    verb: str,
    key: str,
) -> None:
    """The secret target cannot redirect an arbitrary config key into the secrets file."""
    monkeypatch.chdir(tmp_path)
    argv = ["config", verb, "--secret", key, *(["private-value"] if verb == "set" else [])]
    assert _run(argv) == 2
    error = capsys.readouterr().err
    assert "--secret accepts only telemetry.headers.<name>" in error
    assert "private-value" not in error
    assert not paths.secrets_path().exists()
    assert not paths.global_config_path().exists()


@pytest.mark.parametrize("value", ["", "a\r\nInjected: yes", "non-ascii-\u00e9"])
def test_secret_set_rejects_unusable_header_values_without_echoing_them(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    value: str,
) -> None:
    """An unusable HTTP header is refused before any secrets file is written."""
    monkeypatch.chdir(tmp_path)
    assert _run(["config", "set", "--secret", "telemetry.headers.Authorization", value]) == 2
    error = capsys.readouterr().err
    assert "telemetry header" in error
    if value:
        assert value not in error
    assert not paths.secrets_path().exists()


@pytest.mark.parametrize(
    ("barrier", "reason"), [("mode", "unsafe permissions"), ("link", "symlink"), ("lock", "lock")]
)
@pytest.mark.parametrize("verb", ["set", "unset"])
@pytest.mark.parametrize(
    "key", ["telemetry.headers.Authorization", "mcp.servers.notes.headers.X-Key"]
)
def test_secret_target_uses_the_secrets_files_security_checks(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    barrier: str,
    reason: str,
    verb: str,
    key: str,
) -> None:
    """Both edits refuse an unsafe secrets file or an unavailable lock without changing it."""
    monkeypatch.chdir(tmp_path)
    path = secret_store.save_secret("anthropic", "keep-provider-key")
    paths.global_config_path().write_text('[mcp.servers.notes]\nurl = "https://example.org"\n')
    path.write_text(
        path.read_text() + '[telemetry.headers]\nAuthorization = "Bearer keep"\n'
        '[mcp.servers.notes.headers]\nX-Key = "keep"\n'
    )
    before = path.read_bytes()
    if barrier == "mode":
        path.chmod(0o644)
    elif barrier == "link":
        real = tmp_path / "real-secrets.toml"
        path.rename(real)
        path.symlink_to(real)
    else:
        path.with_name(path.name + ".lock").mkdir()
    argv = [
        "config",
        verb,
        "--secret",
        key,
        *(["private-new-value"] if verb == "set" else []),
    ]
    assert _run(argv) == 2
    error = capsys.readouterr().err
    assert reason in error
    assert "private-new-value" not in error
    assert path.read_bytes() == before


def test_secret_completion_offers_configured_and_saved_header_names_only(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Secret completion offers quoted header keys, never ordinary keys or credential values."""
    monkeypatch.chdir(tmp_path)
    overlay = tmp_path / "headers.toml"
    overlay.write_text('[telemetry]\nheaders = ["Authorization", "X.Scope"]\n')
    path = secret_store.save_secret("anthropic", "hidden-provider-value")
    path.write_text(path.read_text() + '[telemetry.headers]\nX-Saved = "hidden-header-value"\n')
    for verb in ("set", "unset"):
        args = argparse.Namespace(config_command=verb, secret=True, config_after=[overlay])
        keys = completers._complete_config_keys("", parsed_args=args)
        assert keys == [
            'telemetry.headers."X.Scope"',
            "telemetry.headers.Authorization",
            "telemetry.headers.X-Saved",
        ]
        assert completers._complete_config_keys("telemetry.headers.A", parsed_args=args) == [
            "telemetry.headers.Authorization"
        ]
        for key in ("telemetry.headers.Authorization", "sandbox.isolation"):
            args.key = key
            assert completers._complete_config_values("", args) == []

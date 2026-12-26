# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""Tests for agent6.config, strict pydantic loading from TOML."""

from __future__ import annotations

import datetime
import pathlib
import re
from typing import get_args

import pydantic
import pytest

from agent6 import kinds
from agent6.config import layer, provider_config, validation
from agent6.config import model as config_model

_VALID_TOML = (
    """
[models.default]
model = "anthropic/claude-x"
"""
    + """
[agent6]
config_version = 1

[providers.anthropic]
backend = "anthropic"
api_key_env = "ANTHROPIC_API_KEY"
prompt_caching = true

[models.worker]
model = "anthropic/claude-x"

[models.reviewer]
model = "anthropic/claude-x"

[sandbox]
isolation = "auto"
run_commands = "ask"
protect_git = "on"

[git]
dirty_tree = "ask"
branch_per_run = true

[harness]
verify.command = ["true"]
[budget]
max_tokens_fallback = 100000
"""
)


def _write(tmp_path: pathlib.Path, body: str) -> pathlib.Path:
    p = tmp_path / "agent6.toml"
    p.write_text(body, encoding="utf-8")
    return p


def test_loads_valid_config(tmp_path: pathlib.Path) -> None:
    cfg = config_model.load_config(_write(tmp_path, _VALID_TOML))
    assert cfg.agent6.config_version == 1
    assert cfg.sandbox.isolation == "auto"
    assert cfg.harness.verify.command == ("true",)


@pytest.mark.parametrize("extra", ["", 'backend = "anthropic"\n'])
def test_old_provider_discriminator_names_replacement(tmp_path: pathlib.Path, extra: str) -> None:
    """The old provider key refuses even beside its replacement."""
    with pytest.raises(validation.ConfigError) as exc:
        config_model.load_config(
            _write(tmp_path, '[providers.p]\napi_format = "anthropic"\n' + extra)
        )
    assert '[providers.p] api_format was renamed: backend = "anthropic"' in str(exc.value)


def test_old_provider_discriminator_quotes_a_date_as_its_literal(tmp_path: pathlib.Path) -> None:
    """The refusal quoting `api_format = 2026-01-01` failed instead: `cannot serialize`."""
    with pytest.raises(validation.ConfigError) as exc:
        config_model.load_config(_write(tmp_path, "[providers.p]\napi_format = 2026-01-01\n"))
    assert "[providers.p] api_format was renamed: backend = 2026-01-01" in str(exc.value)


def test_missing_file_raises(tmp_path: pathlib.Path) -> None:
    with pytest.raises(validation.ConfigError, match="not found"):
        config_model.load_config(tmp_path / "nope.toml")


def test_extra_key_forbidden(tmp_path: pathlib.Path) -> None:
    body = _VALID_TOML.replace("[git]", "[git]\nextra_key = true")
    with pytest.raises(validation.ConfigError, match="extra"):
        config_model.load_config(_write(tmp_path, body))


@pytest.mark.parametrize(
    ("body", "field"),
    [
        ("[git]\ncommit_per_step = false\n", r"git\.commit_per_step"),
        ('[models.default]\nverify = "step"\n', r"models\.default\.verify"),
    ],
)
def test_turn_boundary_config_refuses_step_spellings(
    tmp_path: pathlib.Path, body: str, field: str
) -> None:
    """Turn-boundary settings reject the step spellings when loading a config file."""
    with pytest.raises(validation.ConfigError, match=field):
        config_model.load_config(_write(tmp_path, body))
    cfg = config_model.load_config(
        _write(tmp_path, '[git]\ncommit_per_turn = false\n[models.default]\nverify = "turn"\n')
    )
    assert cfg.git.commit_per_turn is False
    assert cfg.models.effective("worker").verify == "turn"


def test_telemetry_is_off_by_default_and_a_selected_signal_needs_its_destination() -> None:
    """Nothing is exported unless a signal is selected; a selection names a safe destination."""
    telemetry = config_model.Config().telemetry
    assert (telemetry.traces, telemetry.metrics, telemetry.logs) == ("none", "none", "none")
    assert telemetry.capture == "metadata" and telemetry.otlp is False
    with pytest.raises(pydantic.ValidationError, match="without an endpoint"):
        config_model.Config.model_validate({"telemetry": {"traces": "otlp"}})
    with pytest.raises(pydantic.ValidationError, match="plaintext to a non-loopback"):
        config_model.Config.model_validate(
            {"telemetry": {"logs": "otlp", "endpoint": "http://collector:4318"}}
        )
    with pytest.raises(pydantic.ValidationError, match=r"not an http\(s\) URL"):
        config_model.Config.model_validate(
            {"telemetry": {"metrics": "otlp", "endpoint": "collector:4318"}}
        )
    with pytest.raises(pydantic.ValidationError, match=r"absolute telemetry\.prometheus_file"):
        config_model.Config.model_validate({"telemetry": {"metrics": "prometheus"}})
    with pytest.raises(pydantic.ValidationError, match="not a header the export may set"):
        config_model.Config.model_validate(
            {"telemetry": {"traces": "otlp", "endpoint": "https://c", "headers": ["Host"]}}
        )
    loopback = config_model.Config.model_validate(
        {
            "telemetry": {
                "traces": "otlp",
                "endpoint": "http://127.0.0.1:4318",
                "headers": ["Authorization", "X-Scope-OrgID"],
            }
        }
    ).telemetry
    assert loopback.otlp and loopback.headers == ("Authorization", "X-Scope-OrgID")


def test_security_field_defaults_to_safe_value(tmp_path: pathlib.Path) -> None:
    # protect_git is a security field: omitted, it defaults to the safe value.
    body = _VALID_TOML.replace('protect_git = "on"\n', "")
    cfg = config_model.load_config(_write(tmp_path, body))
    assert cfg.sandbox.protect_git == "auto"


def test_with_sandbox_overrides_disable_forces_none() -> None:
    cfg = config_model.Config()
    assert cfg.sandbox.isolation == "auto"
    assert cfg.with_sandbox_overrides(disable_sandbox=True).sandbox.isolation == "none"


def test_with_sandbox_overrides_auto_approve_upgrades_ask_only() -> None:
    assert config_model.Config().sandbox.run_commands == "auto"
    for asking in ("ask", "auto"):
        ask = config_model.Config.model_validate({"sandbox": {"run_commands": asking}})
        assert ask.with_sandbox_overrides(auto_approve=True).sandbox.run_commands == "allow"
    # A per-invocation flag must not resurrect a withheld capability.
    withheld = config_model.Config.model_validate({"sandbox": {"run_commands": "deny"}})
    assert withheld.with_sandbox_overrides(auto_approve=True).sandbox.run_commands == "deny"


def test_with_sandbox_overrides_noop_returns_self() -> None:
    cfg = config_model.Config()
    assert cfg.with_sandbox_overrides() is cfg


def test_invalid_enum_literal(tmp_path: pathlib.Path) -> None:
    body = _VALID_TOML.replace('isolation = "auto"', 'isolation = "lax"')
    with pytest.raises(validation.ConfigError, match=r"sandbox\.isolation"):
        config_model.load_config(_write(tmp_path, body))


@pytest.mark.parametrize(
    ("table", "leaf", "old", "new"),
    [
        ("sandbox", "run_commands", "yes", "allow"),
        ("sandbox", "run_commands", "no", "deny"),
        ("mcp.servers.files", "approve", "yes", "allow"),
    ],
)
def test_permission_values_refuse_old_spellings(
    tmp_path: pathlib.Path, table: str, leaf: str, old: str, new: str
) -> None:
    """Permission values accept allow and deny, with no yes or no aliases."""
    body = f'[{table}]\n{leaf} = "{old}"\n'
    if table.startswith("mcp."):
        body += 'command = ["true"]\n'
    with pytest.raises(validation.ConfigError, match=rf"{table}\.{leaf}"):
        config_model.load_config(_write(tmp_path, body))
    cfg = config_model.load_config(_write(tmp_path, body.replace(f'"{old}"', f'"{new}"')))
    assert (
        cfg.sandbox.run_commands if table == "sandbox" else cfg.mcp.servers["files"].approve
    ) == new


def test_auto_merge_works_without_branch_per_run(tmp_path: pathlib.Path) -> None:
    """auto_merge without branch_per_run is valid: it merges the hidden chain ref."""
    body = "[git]\nauto_merge = true\nbranch_per_run = false\n"
    cfg = config_model.load_config(_write(tmp_path, body))
    assert cfg.git.auto_merge and not cfg.git.branch_per_run


def test_auto_delete_branch_requires_auto_merge(tmp_path: pathlib.Path) -> None:
    body = "[git]\nauto_delete_branch = true\nauto_merge = false\n"
    with pytest.raises(validation.ConfigError, match="auto_delete_branch requires"):
        config_model.load_config(_write(tmp_path, body))


@pytest.mark.parametrize(
    ("key", "stdio", "http"),
    [("acp_stdio_servers", True, False), ("acp_http_servers", False, True)],
)
def test_acp_mcp_switches_are_independent(
    tmp_path: pathlib.Path, key: str, stdio: bool, http: bool
) -> None:
    """Opting into one transport turns on neither the other nor MCP itself."""
    mcp = config_model.load_config(_write(tmp_path, f"[mcp]\n{key} = true\n")).mcp
    assert (mcp.acp_stdio_servers, mcp.acp_http_servers) == (stdio, http)
    assert not mcp.enabled


@pytest.mark.parametrize("key", ["acp_stdio_servers", "acp_http_servers"])
@pytest.mark.parametrize("value", ['"true"', "1", "[]"])
def test_acp_mcp_switches_require_booleans(tmp_path: pathlib.Path, key: str, value: str) -> None:
    with pytest.raises(validation.ConfigError, match=rf"mcp\.{key}.*valid boolean"):
        config_model.load_config(_write(tmp_path, f"[mcp]\n{key} = {value}\n"))


def test_mcp_server_name_rejects_double_underscore(tmp_path: pathlib.Path) -> None:
    # `__` separates server from tool in mcp__<server>__<tool>, so a name containing it is rejected.
    body = _VALID_TOML + ('\n[mcp.servers.bad__name]\ncommand = ["true"]\n')
    with pytest.raises(validation.ConfigError, match="__"):
        config_model.load_config(_write(tmp_path, body))


def test_mcp_server_name_is_ascii_only() -> None:
    """An MCP server name is ASCII `[A-Za-z0-9_-]+`.

    `str.isalnum()` alone admits Unicode homoglyphs.

    The name guards a TOML table header and the mcp__<server>__ prefix.
    """
    from agent6.config import sandbox_config

    assert sandbox_config.mcp_server_name_refusal("good-name_9") == ""
    assert sandbox_config.mcp_server_name_refusal("\u0430dmin")  # Cyrillic a + "dmin"
    assert sandbox_config.mcp_server_name_refusal("srv\u00b2")  # superscript two
    assert sandbox_config.mcp_server_name_refusal("name\n")  # terminal newline a bare $ admits
    assert sandbox_config.mcp_server_name_refusal("")  # empty stays refused


@pytest.mark.parametrize("name", ["private name", "private__name", "private_"])
def test_only_the_config_diagnostic_quotes_the_refused_mcp_name(name: str) -> None:
    from agent6.config import sandbox_config
    from agent6.mcp import names

    problem = names.server_name_problem(name)
    assert problem and "private" not in problem
    assert sandbox_config.mcp_server_name_refusal(name) == f"{problem}: {name!r}"


def test_extra_read_paths_accepts_clean_absolute(tmp_path: pathlib.Path) -> None:
    body = _VALID_TOML.replace(
        'protect_git = "on"',
        'protect_git = "on"\nextra_read_paths = ["/opt/toolchain", "/usr/local/go"]',
    )
    cfg = config_model.load_config(_write(tmp_path, body))
    assert cfg.sandbox.extra_read_paths == ("/opt/toolchain", "/usr/local/go")


def test_extra_read_paths_rejects_relative(tmp_path: pathlib.Path) -> None:
    body = _VALID_TOML.replace(
        'protect_git = "on"', 'protect_git = "on"\nextra_read_paths = ["opt/toolchain"]'
    )
    with pytest.raises(validation.ConfigError, match=r"extra_read_paths"):
        config_model.load_config(_write(tmp_path, body))


def test_skills_extra_dirs_refuses_a_relative_entry(tmp_path: pathlib.Path) -> None:
    """A relative entry resolved against the folder agent6 started in: skills varied by folder."""
    body = f'{_VALID_TOML}\n[skills]\nextra_dirs = ["/opt/skills", "~/skills", "~"]\n'
    cfg = config_model.load_config(_write(tmp_path, body))
    assert cfg.skills.extra_dirs == ("/opt/skills", "~/skills", "~")
    for bad in ("skills", "./skills", "../skills"):
        body = f'{_VALID_TOML}\n[skills]\nextra_dirs = ["{bad}"]\n'
        with pytest.raises(
            validation.ConfigError,
            match=rf"skills\.extra_dirs must be absolute or start with ~: '{re.escape(bad)}'",
        ):
            config_model.load_config(_write(tmp_path, body))


_NO_USER = "~nosuchuser9/p"
_SERVER = (
    '[mcp]\nenabled = true\n[mcp.servers.fs]\ncommand = ["/bin/true"]\n[mcp.servers.fs.sandbox]'
)


@pytest.mark.parametrize(
    ("table", "refusal"),
    [
        (
            f'[skills]\nextra_dirs = ["{_NO_USER}"]',
            f"  - skills.extra_dirs: no user named in '{_NO_USER}'",
        ),
        (
            f'[harness.prompt]\nsystem_prompt_file = "{_NO_USER}"',
            f"  - harness.prompt.system_prompt_file: no user named in '{_NO_USER}'",
        ),
        (
            f'{_SERVER}\nextra_read_paths = ["{_NO_USER}"]',
            "  - mcp.servers.fs.sandbox.extra_read_paths:"
            f" extra_read_paths: no user named in '{_NO_USER}'",
        ),
        (
            f'{_SERVER}\nextra_write_paths = ["{_NO_USER}"]',
            "  - mcp.servers.fs.sandbox.extra_write_paths:"
            f" extra_write_paths: no user named in '{_NO_USER}'",
        ),
    ],
)
def test_a_path_that_names_an_unknown_user_is_refused_at_load(
    tmp_path: pathlib.Path, table: str, refusal: str
) -> None:
    """A `~user` entry for no such user loaded, then `expanduser` crashed agent6."""
    with pytest.raises(validation.ConfigError, match=re.escape(refusal)):
        config_model.load_config(_write(tmp_path, f"{_VALID_TOML}\n{table}\n"))


@pytest.mark.parametrize("key", ["extra_read_paths", "extra_write_paths", "hide_paths"])
def test_a_sandbox_path_naming_a_user_keeps_its_absolute_path_refusal(
    tmp_path: pathlib.Path, key: str
) -> None:
    """These keys refuse any entry that does not start with `/`, a `~user` one included."""
    body = _VALID_TOML.replace('protect_git = "on"', f'protect_git = "on"\n{key} = ["{_NO_USER}"]')
    with pytest.raises(
        validation.ConfigError, match=re.escape(f"sandbox.{key} must be absolute: '{_NO_USER}'")
    ):
        config_model.load_config(_write(tmp_path, body))


def test_extra_write_paths_accepts_absolute_rejects_relative_and_traversal(
    tmp_path: pathlib.Path,
) -> None:
    body = _VALID_TOML.replace(
        'protect_git = "on"', 'protect_git = "on"\nextra_write_paths = ["/var/cache/shared"]'
    )
    cfg = config_model.load_config(_write(tmp_path, body))
    assert cfg.sandbox.extra_write_paths == ("/var/cache/shared",)
    for bad in ("var/cache", "/var/../etc"):
        body = _VALID_TOML.replace(
            'protect_git = "on"', f'protect_git = "on"\nextra_write_paths = ["{bad}"]'
        )
        with pytest.raises(validation.ConfigError, match=r"extra_write_paths"):
            config_model.load_config(_write(tmp_path, body))


def test_sandbox_hosts_refuses_an_entry_that_is_not_a_host(tmp_path: pathlib.Path) -> None:
    """A URL or a port in the list matched no host and said nothing."""
    for bad in ("https://pypi.org", "pypi.org:443"):
        body = _VALID_TOML.replace('protect_git = "on"', f'protect_git = "on"\nhosts = ["{bad}"]')
        with pytest.raises(validation.ConfigError, match=rf"hosts.*'{bad}'"):
            config_model.load_config(_write(tmp_path, body))
    body = _VALID_TOML.replace(
        'protect_git = "on"', 'protect_git = "on"\nhosts = ["*", ".PyPI.org."]'
    )
    cfg = config_model.load_config(_write(tmp_path, body))
    assert cfg.sandbox.hosts == ("*", ".PyPI.org.")


def test_an_international_host_entry_is_refused_naming_its_ascii_form() -> None:
    """An entry matches the ASCII host a fetch sends, so the refusal names that form."""
    from agent6.config import sandbox_config

    for entry, ascii_form in (
        ("bücher.de", "xn--bcher-kva.de"),
        (".bücher.de", ".xn--bcher-kva.de"),
    ):
        with pytest.raises(pydantic.ValidationError, match=f"'{ascii_form}'"):
            sandbox_config.SandboxConfig(hosts=(entry,))


def test_extra_read_paths_rejects_dotdot_traversal(tmp_path: pathlib.Path) -> None:
    # extra_read_paths are bind-mounted read and execute, so a `..` component is rejected.
    body = _VALID_TOML.replace(
        'protect_git = "on"', 'protect_git = "on"\nextra_read_paths = ["/opt/../etc/shadow"]'
    )
    with pytest.raises(validation.ConfigError, match=r"extra_read_paths.*'\.\.'"):
        config_model.load_config(_write(tmp_path, body))


def test_memory_limit_defaults_off(tmp_path: pathlib.Path) -> None:
    """The memory limit defaults off.

    A memory bomb is the kernel's problem and a cap costs real builds.
    """
    cfg = config_model.load_config(_write(tmp_path, _VALID_TOML))
    assert cfg.sandbox.memory_limit_mib == -1


def test_memory_limit_accepts_a_cap(tmp_path: pathlib.Path) -> None:
    body = _VALID_TOML.replace('protect_git = "on"', 'protect_git = "on"\nmemory_limit_mib = 2048')
    assert config_model.load_config(_write(tmp_path, body)).sandbox.memory_limit_mib == 2048


@pytest.mark.parametrize("limit", [0, -2])
def test_memory_limit_rejects_zero_and_below_minus_one(tmp_path: pathlib.Path, limit: int) -> None:
    """Only -1 spells no cap: 0 and other negatives are refused with the key named."""
    body = _VALID_TOML.replace(
        'protect_git = "on"', f'protect_git = "on"\nmemory_limit_mib = {limit}'
    )
    with pytest.raises(validation.ConfigError, match=r"memory_limit_mib"):
        config_model.load_config(_write(tmp_path, body))


def test_openai_base_url_accepts_http_and_https(tmp_path: pathlib.Path) -> None:
    body = _VALID_TOML.replace(
        "[models.worker]",
        '[providers.local]\nbackend = "openai"\nbase_url = "http://localhost:11434/v1"\n\n[models.worker]',
    )
    cfg = config_model.load_config(_write(tmp_path, body))
    entry = cfg.providers["local"]
    assert isinstance(entry, provider_config.OpenAIProviderEntry)
    assert entry.base_url == "http://localhost:11434/v1"


def test_openai_base_url_rejects_schemeless(tmp_path: pathlib.Path) -> None:
    # The classic paste error: an API key dropped into the base_url field.
    body = _VALID_TOML.replace(
        "[models.worker]",
        '[providers.bad]\nbackend = "openai"\nbase_url = "sk-or-v1-not-a-url"\n\n[models.worker]',
    )
    with pytest.raises(validation.ConfigError, match=r"base_url"):
        config_model.load_config(_write(tmp_path, body))


def test_openai_base_url_rejects_hostless(tmp_path: pathlib.Path) -> None:
    body = _VALID_TOML.replace(
        "[models.worker]",
        '[providers.bad]\nbackend = "openai"\nbase_url = "https://"\n\n[models.worker]',
    )
    with pytest.raises(validation.ConfigError, match=r"base_url"):
        config_model.load_config(_write(tmp_path, body))


def test_role_temperature_defaults_to_unset(tmp_path: pathlib.Path) -> None:
    cfg = config_model.load_config(_write(tmp_path, _VALID_TOML))
    assert cfg.models.worker is not None
    assert cfg.models.reviewer is not None
    assert cfg.models.worker.temperature is None
    assert cfg.models.reviewer.temperature is None


def test_role_temperature_override(tmp_path: pathlib.Path) -> None:
    body = _VALID_TOML.replace(
        '[models.worker]\nmodel = "anthropic/claude-x"',
        '[models.worker]\nmodel = "anthropic/claude-x"\ntemperature = 0.7',
    )
    cfg = config_model.load_config(_write(tmp_path, body))
    assert cfg.models.worker is not None
    assert cfg.models.reviewer is not None
    assert cfg.models.worker.temperature == 0.7
    assert cfg.models.reviewer.temperature is None  # unchanged


def test_role_temperature_nan_rejected(tmp_path: pathlib.Path) -> None:
    # None (the provider's default) is reachable via the Python API; nan and out-of-range fail loud.
    from agent6.config import harness_config

    assert harness_config.RoleModel(provider="p", model="m", temperature=None).temperature is None
    body = _VALID_TOML.replace(
        '[models.reviewer]\nmodel = "anthropic/claude-x"',
        '[models.reviewer]\nmodel = "anthropic/claude-x"\ntemperature = nan',
    )
    # nan is rejected by the bounds; the provider default is reached by omitting the field or None.
    with pytest.raises(validation.ConfigError):
        config_model.load_config(_write(tmp_path, body))


def test_role_temperature_out_of_range(tmp_path: pathlib.Path) -> None:
    body = _VALID_TOML.replace(
        '[models.worker]\nmodel = "anthropic/claude-x"',
        '[models.worker]\nmodel = "anthropic/claude-x"\ntemperature = 3.0',
    )
    with pytest.raises(validation.ConfigError):
        config_model.load_config(_write(tmp_path, body))


def test_empty_verify_command_loads_and_is_runnable(tmp_path: pathlib.Path) -> None:
    # A gate is optional: `[]` runs gateless, so require_runnable allows it.
    body = _VALID_TOML.replace('verify.command = ["true"]', "verify.command = []")
    cfg = config_model.load_config(_write(tmp_path, body))
    assert cfg.harness.verify.command == ()
    cfg.require_runnable("worker")  # does not raise


def test_with_verify_command_injects_in_memory(tmp_path: pathlib.Path) -> None:
    # An inferred verify command is injected in memory for one run, never mutating the config.
    body = _VALID_TOML.replace('verify.command = ["true"]', "verify.command = []")
    cfg = config_model.load_config(_write(tmp_path, body))
    injected = cfg.with_verify_command(("pytest", "-q"))
    assert injected.harness.verify.command == ("pytest", "-q")
    assert cfg.harness.verify.command == ()  # original untouched
    assert cfg.with_verify_command(()).harness.verify.command == ()


def test_verify_timeout_s_defaults_to_600(tmp_path: pathlib.Path) -> None:
    """Default verify_timeout_s matches jail default (600s)."""
    cfg = config_model.load_config(_write(tmp_path, _VALID_TOML))
    assert cfg.harness.verify.timeout_s == 600.0


def test_verify_timeout_s_overridable(tmp_path: pathlib.Path) -> None:
    """Bench configs set verify.timeout_s = 30 for fast failure on infinite-loop edits."""
    body = _VALID_TOML.replace(
        'verify.command = ["true"]',
        'verify.command = ["true"]\nverify.timeout_s = 30.0',
    )
    cfg = config_model.load_config(_write(tmp_path, body))
    assert cfg.harness.verify.timeout_s == 30.0


def test_verify_timeout_s_must_be_positive(tmp_path: pathlib.Path) -> None:
    """0 or negative timeout is rejected (gt=0.0 constraint)."""
    body = _VALID_TOML.replace(
        'verify.command = ["true"]',
        'verify.command = ["true"]\nverify.timeout_s = 0.0',
    )
    with pytest.raises(validation.ConfigError):
        config_model.load_config(_write(tmp_path, body))


def test_role_routes_to_unconfigured_provider_rejected(tmp_path: pathlib.Path) -> None:
    body = _VALID_TOML.replace(
        '[models.reviewer]\nmodel = "anthropic/claude-x"',
        '[models.reviewer]\nmodel = "openrouter/gpt-x"',
    )
    with pytest.raises(validation.ConfigError, match="openrouter"):
        config_model.load_config(_write(tmp_path, body))


def test_no_providers_loads_but_not_runnable(tmp_path: pathlib.Path) -> None:
    # A config with no providers is valid; require_runnable refuses to start without one.
    body = _VALID_TOML.replace(
        '[providers.anthropic]\nbackend = "anthropic"\n'
        'api_key_env = "ANTHROPIC_API_KEY"\nprompt_caching = true\n',
        "",
    )
    cfg = config_model.load_config(_write(tmp_path, body))
    assert cfg.providers == {}
    with pytest.raises(validation.ConfigError):
        cfg.require_runnable("worker")


def test_openai_provider_with_no_api_key_env_loads(tmp_path: pathlib.Path) -> None:
    """Ollama-style local endpoint: api_key_env is omitted entirely."""
    body = _VALID_TOML.replace(
        '[providers.anthropic]\nbackend = "anthropic"\n'
        'api_key_env = "ANTHROPIC_API_KEY"\nprompt_caching = true\n',
        '[providers.ollama]\nbackend = "openai"\nbase_url = "http://localhost:11434/v1"\n',
    )
    # Re-route every role to the ollama provider since anthropic is now gone.
    body = body.replace('model = "anthropic/', 'model = "ollama/')
    cfg = config_model.load_config(_write(tmp_path, body))
    ollama = cfg.providers["ollama"]
    from agent6.config import provider_config

    assert isinstance(ollama, provider_config.OpenAIProviderEntry)
    assert ollama.api_key_env is None


def test_chatgpt_provider_defaults_and_refusals(tmp_path: pathlib.Path) -> None:
    """A bare backend = "chatgpt" fills the Codex defaults.

    The other formats' knobs are refused by name.
    """
    body = _VALID_TOML.replace(
        '[providers.anthropic]\nbackend = "anthropic"\n'
        'api_key_env = "ANTHROPIC_API_KEY"\nprompt_caching = true\n',
        '[providers.chatgpt]\nbackend = "chatgpt"\n',
    )
    body = body.replace('model = "anthropic/', 'model = "chatgpt/')
    cfg = config_model.load_config(_write(tmp_path, body))
    from agent6.config import provider_config

    entry = cfg.providers["chatgpt"]
    assert isinstance(entry, provider_config.ChatGPTProviderEntry)
    assert entry.base_url == "https://chatgpt.com/backend-api/codex"
    assert entry.auth_style == "bearer"

    for extra, named in (
        ('deployment = "vertex"\nbase_url = "https://x.example/v1"\n', "direct"),
        ('api_key_env = "OPENAI_API_KEY"\n', "api_key_env"),
        ('token_command = ["mint"]\n', "token_command"),
        ('auth_style = "none"\n', "auth_style"),
        ('oauth_issuer = "https://auth.example.com"\n', "oauth_issuer"),
    ):
        bad = body.replace(
            '[providers.chatgpt]\nbackend = "chatgpt"\n',
            '[providers.chatgpt]\nbackend = "chatgpt"\n' + extra,
        )
        with pytest.raises(validation.ConfigError) as exc:
            config_model.load_config(_write(tmp_path, bad))
        assert named in str(exc.value)


def test_claude_code_provider_entry_has_no_transport_fields(tmp_path: pathlib.Path) -> None:
    """A bare backend = "claude_code" validates with binary "claude".

    HTTP and auth knobs are refused.
    """
    body = _VALID_TOML.replace(
        '[providers.anthropic]\nbackend = "anthropic"\n'
        'api_key_env = "ANTHROPIC_API_KEY"\nprompt_caching = true\n',
        '[providers.claude]\nbackend = "claude_code"\n',
    )
    body = body.replace('model = "anthropic/', 'model = "claude/')
    cfg = config_model.load_config(_write(tmp_path, body))
    from agent6.config import provider_config

    entry = cfg.providers["claude"]
    assert isinstance(entry, provider_config.ClaudeCodeProviderEntry)
    assert entry.binary == "claude"
    assert provider_config.plan_metered(entry)
    assert not hasattr(entry, "base_url")
    assert cfg.cleartext_credential_endpoints() == ()

    for extra, named in (
        ('base_url = "https://x.example/v1"\n', "base_url"),
        ('api_key_env = "ANTHROPIC_API_KEY"\n', "api_key_env"),
        ('auth_style = "none"\n', "auth_style"),
        ('deployment = "vertex"\n', "deployment"),
        ('token_command = ["mint"]\n', "token_command"),
        ('extra_headers = { x = "y" }\n', "extra_headers"),
        ("http_timeout_s = 5.0\n", "http_timeout_s"),
        ('binary = ""\n', "binary"),
    ):
        bad = body.replace(
            '[providers.claude]\nbackend = "claude_code"\n',
            '[providers.claude]\nbackend = "claude_code"\n' + extra,
        )
        with pytest.raises(validation.ConfigError) as exc:
            config_model.load_config(_write(tmp_path, bad))
        assert named in str(exc.value)


def test_multiple_openai_providers_load(tmp_path: pathlib.Path) -> None:
    """Both OpenAI and OpenRouter side-by-side, distinct keys, routed per role."""
    body = _VALID_TOML.replace(
        '[providers.anthropic]\nbackend = "anthropic"\n'
        'api_key_env = "ANTHROPIC_API_KEY"\nprompt_caching = true\n',
        (
            '[providers.openai]\nbackend = "openai"\n'
            'api_key_env = "OPENAI_API_KEY"\n\n'
            '[providers.openrouter]\nbackend = "openai"\n'
            'api_key_env = "OPENROUTER_API_KEY"\n'
            'base_url = "https://openrouter.ai/api/v1"\n'
        ),
    )
    body = body.replace(
        '[models.worker]\nmodel = "anthropic/claude-x"',
        '[models.worker]\nmodel = "openai/gpt-x"',
    )
    body = body.replace('model = "anthropic/', 'model = "openrouter/')
    cfg = config_model.load_config(_write(tmp_path, body))
    assert set(cfg.providers) == {"openai", "openrouter"}
    assert cfg.models.worker is not None
    assert cfg.models.reviewer is not None
    assert cfg.models.worker.provider == "openai"
    assert cfg.models.reviewer.provider == "openrouter"


def test_operational_fields_have_defaults(tmp_path: pathlib.Path) -> None:
    """Every field has a default, security fields the safe one, so a minimal TOML loads.

    Completeness is enforced per command by require_runnable, never at load time.
    """
    body = """
[providers.anthropic]
backend = "anthropic"
api_key_env = "ANTHROPIC_API_KEY"

[models.worker]
model = "anthropic/claude-x"

[models.reviewer]
model = "anthropic/claude-x"

[sandbox]
isolation = "auto"
run_commands = "ask"
protect_git = "on"

[git]

[harness]
verify.command = ["true"]

[budget]
max_tokens_fallback = 100000
"""
    cfg = config_model.load_config(_write(tmp_path, body))
    # Defaulted fields:
    assert cfg.agent6.config_version == 1
    assert cfg.git.dirty_tree == "ask"
    assert cfg.git.branch_per_run is True
    assert cfg.git.merge_method == "tasks"
    assert cfg.harness.verify.timeout_s == 600.0
    anthro = cfg.providers["anthropic"]
    from agent6.config import provider_config

    assert isinstance(anthro, provider_config.AnthropicProviderEntry)
    assert anthro.prompt_caching is True
    assert anthro.http_timeout_s == 600.0


def test_compaction_defaults(tmp_path: pathlib.Path) -> None:
    # `auto` is sized from the worker model's context window.
    cfg = config_model.load_config(_write(tmp_path, _VALID_TOML))
    assert cfg.compaction.drop_at_chars == "auto"
    assert cfg.compaction.summarize_at_chars == "auto"
    assert cfg.compaction.summary_max_tokens == 2048


def test_compaction_both_or_neither(tmp_path: pathlib.Path) -> None:
    # A lone threshold is ambiguous, so the loader rejects setting only one.
    body = _VALID_TOML + "\n[compaction]\ndrop_at_chars = 100000\n"
    with pytest.raises(validation.ConfigError) as exc:
        config_model.load_config(_write(tmp_path, body))
    assert 'both to "auto"' in str(exc.value)


def test_compaction_thresholds_overridable(tmp_path: pathlib.Path) -> None:
    body = (
        _VALID_TOML
        + "\n[compaction]\n"
        + "drop_at_chars = 100000\n"
        + "summarize_at_chars = 300000\n"
        + "summary_max_tokens = 1024\n"
    )
    cfg = config_model.load_config(_write(tmp_path, body))
    assert cfg.compaction.drop_at_chars == 100000
    assert cfg.compaction.summarize_at_chars == 300000
    assert cfg.compaction.summary_max_tokens == 1024


@pytest.mark.parametrize("layered", [False, True])
@pytest.mark.parametrize("new_table", ["", "[compaction]\nsummary_max_tokens = 1024\n"])
@pytest.mark.parametrize("old_settings", ["", "summary_max_tokens = 512\n"])
def test_compaction_refuses_the_old_table_with_a_migration_hint(
    tmp_path: pathlib.Path, layered: bool, new_table: str, old_settings: str
) -> None:
    """Both loaders refuse the old table, even beside the new one, and name its replacement."""
    old_section = "context"
    path = _write(tmp_path, f"{new_table}[{old_section}]\n{old_settings}")
    with pytest.raises(validation.ConfigError, match=r"\[compaction\]") as exc:
        if layered:
            layer.load_effective(tmp_path, (path,))
        else:
            config_model.load_config(path)
    assert "  - context: rename the context table to [compaction]" in str(exc.value)


def test_compaction_threshold_must_be_positive(tmp_path: pathlib.Path) -> None:
    body = _VALID_TOML + "\n[compaction]\ndrop_at_chars = 0\n"
    with pytest.raises(validation.ConfigError):
        config_model.load_config(_write(tmp_path, body))


@pytest.mark.parametrize("key", ["keep_operator_messages", "keep_recent_turns"])
def test_compaction_count_accepts_zero_but_not_negative_two_or_a_bool(
    tmp_path: pathlib.Path, key: str
) -> None:
    body = _VALID_TOML + f"\n[compaction]\n{key} = "
    for value in (0, 3, -1):
        assert (
            getattr(config_model.load_config(_write(tmp_path, body + str(value))).compaction, key)
            == value
        )
    for invalid in ("-2", "true", '"2"'):
        with pytest.raises(validation.ConfigError, match=key):
            config_model.load_config(_write(tmp_path, body + invalid))


def test_compaction_summarize_must_exceed_drop(tmp_path: pathlib.Path) -> None:
    """The refusal ends after the two numbers; it went on about tier-2 and tier-1."""
    path = _write(
        tmp_path,
        _VALID_TOML + "\n[compaction]\ndrop_at_chars = 300000\nsummarize_at_chars = 200000\n",
    )
    with pytest.raises(validation.ConfigError) as exc:
        config_model.load_config(path)
    why = "compaction.summarize_at_chars (200000) must be greater than drop_at_chars (300000)."
    assert str(exc.value) == (
        f"Config validation failed: {path}\n"
        f"  - compaction.drop_at_chars: {why}\n  - compaction.summarize_at_chars: {why}"
    )


def test_compaction_summarize_must_exceed_the_verbatim_tail(tmp_path: pathlib.Path) -> None:
    """A tier-2 threshold at or under keep_recent_chars is rejected.

    The tail alone would re-trigger it.
    """
    body = _VALID_TOML + "\n[compaction]\ndrop_at_chars = 20000\nsummarize_at_chars = 40000\n"
    with pytest.raises(validation.ConfigError, match="keep_recent_chars"):
        config_model.load_config(_write(tmp_path, body))


def test_auto_stash_pop_requires_the_stash_choice(tmp_path: pathlib.Path) -> None:
    # A pop with nothing ever stashed is inert; rejected with a pointer, like auto_merge.
    body = _VALID_TOML.replace('dirty_tree = "ask"', 'dirty_tree = "ask"\nauto_stash_pop = true')
    with pytest.raises(validation.ConfigError, match="auto_stash_pop"):
        config_model.load_config(_write(tmp_path, body))


def test_with_budget_overrides(tmp_path: pathlib.Path) -> None:
    cfg = config_model.load_config(_write(tmp_path, _VALID_TOML))
    out = cfg.with_budget_overrides(max_usd=5.0, max_tokens_fallback=7)
    assert out.budget.max_usd == 5.0
    assert out.budget.max_tokens_fallback == 7
    # Original is unchanged (frozen, returns a copy).
    assert cfg.budget.max_tokens_fallback == 100000


def test_with_budget_overrides_noop_returns_self(tmp_path: pathlib.Path) -> None:
    cfg = config_model.load_config(_write(tmp_path, _VALID_TOML))
    assert cfg.with_budget_overrides() is cfg


def test_budget_max_usd_rejects_non_finite(tmp_path: pathlib.Path) -> None:
    # TOML nan and inf parse as floats and a non-finite cap never binds; refused at the boundary.
    for literal in ("nan", "-nan", "inf", "-inf"):
        body = _VALID_TOML.replace("[budget]", "[budget]\nmax_usd = " + literal)
        with pytest.raises(validation.ConfigError, match="finite"):
            config_model.load_config(_write(tmp_path, body))


def test_budget_flag_override_rejects_non_finite(tmp_path: pathlib.Path) -> None:
    # --max-usd routes through the same validation, so `--max-usd inf` cannot disable the meter.
    cfg = config_model.load_config(_write(tmp_path, _VALID_TOML))
    with pytest.raises(pydantic.ValidationError, match="finite"):
        cfg.with_budget_overrides(max_usd=float("inf"))


def test_string_for_bool_rejected(tmp_path: pathlib.Path) -> None:
    # Strict mode: a quoted "true" is a typo, not a bool.
    body = _VALID_TOML.replace("prompt_caching = true", 'prompt_caching = "true"')
    with pytest.raises(validation.ConfigError, match=r"prompt_caching.*valid boolean"):
        config_model.load_config(_write(tmp_path, body))


def test_string_for_int_rejected(tmp_path: pathlib.Path) -> None:
    body = _VALID_TOML.replace("max_tokens_fallback = 100000", 'max_tokens_fallback = "100000"')
    with pytest.raises(validation.ConfigError, match=r"max_tokens_fallback.*valid integer"):
        config_model.load_config(_write(tmp_path, body))


def test_bool_for_number_rejected(tmp_path: pathlib.Path) -> None:
    body = _VALID_TOML.replace("[budget]", "[budget]\nmax_usd = true")
    with pytest.raises(validation.ConfigError, match=r"max_usd.*valid number"):
        config_model.load_config(_write(tmp_path, body))


def test_provider_timeout_rejects_non_finite(tmp_path: pathlib.Path) -> None:
    # TOML parses inf as a float; an infinite HTTP timeout is a config error, not an OverflowError.
    body = _with_openai_provider(
        '[providers.gw]\nbackend = "openai"\nbase_url = "https://gw.example.com/v1"\n'
        "http_timeout_s = inf"
    )
    with pytest.raises(validation.ConfigError, match="http_timeout_s"):
        config_model.load_config(_write(tmp_path, body))


def test_extra_body_keeps_python_keys_and_checks_their_values() -> None:
    """Nested Python dictionaries need not have TOML keys, even inside arrays of tables."""
    body = {"routes": [{3: "fast"}]}
    entry = {"backend": "openai", "extra_body": body}
    cfg = config_model.validate_config({"providers": {"gw": entry}})
    gw = cfg.providers["gw"]
    assert isinstance(gw, provider_config.OpenAIProviderEntry)
    assert gw.extra_body == body
    assert '[[providers.gw.extra_body.routes]]\n3 = "fast"\n' in layer.materialize(cfg)
    with pytest.raises(validation.ConfigError, match=r"extra_body.routes\[0\]\[3\].*non-finite"):
        config_model.validate_config(
            {"providers": {"gw": {**entry, "extra_body": {"routes": [{3: float("inf")}]}}}}
        )


def test_extra_body_reports_the_python_key_at_the_bad_value() -> None:
    """The error location uses the key's repr, the explanation its display text."""
    key = datetime.date(2026, 1, 1)
    entry = {"backend": "openai", "extra_body": {"weights": {key: float("inf")}}}
    with pytest.raises(validation.ConfigError) as exc:
        config_model.validate_config({"providers": {"gw": entry}})
    assert f'providers.gw.extra_body.weights."{key!r}"' in str(exc.value)
    assert f"extra_body.weights.{key} holds a non-finite float" in str(exc.value)


@pytest.mark.parametrize(
    ("entry", "message"),
    [
        ({"api_format": "openai", 1: False}, "api_format was renamed"),
        ({"backend": "responses", 1: False}, "base_url is required for backend 'responses'"),
        (
            {
                "backend": "openai",
                "deployment": "azure",
                "base_url": "https://example.com",
                "extra_query": {1: "v"},
            },
            "deployment 'azure' requires extra_query['api-version']",
        ),
    ],
)
def test_provider_diagnostics_precede_key_validation(entry: object, message: str) -> None:
    """An unrelated non-text key cannot hide a provider's settings error."""
    with pytest.raises(validation.ConfigError) as exc:
        config_model.validate_config({"providers": {"gw": entry}})
    assert message in str(exc.value)


def test_extra_body_rejects_a_toml_date(tmp_path: pathlib.Path) -> None:
    # TOML parses bare dates into objects JSON cannot carry; refused at load, not at serialization.
    body = _with_openai_provider(
        '[providers.gw]\nbackend = "openai"\nbase_url = "https://gw.example.com/v1"\n'
        "[providers.gw.extra_body]\nsince = 2026-01-01\n"
    )
    with pytest.raises(validation.ConfigError, match=r"extra_body\.since.*date"):
        config_model.load_config(_write(tmp_path, body))


@pytest.mark.parametrize("literal", ["inf", "-inf", "nan"])
def test_extra_body_rejects_nested_non_finite_floats(tmp_path: pathlib.Path, literal: str) -> None:
    """Config loading refuses non-finite extra_body floats with their full nested path."""
    body = _with_openai_provider(
        '[providers.gw]\nbackend = "openai"\nbase_url = "https://gw.example.com/v1"\n'
        "[providers.gw.extra_body]\n"
        f"routing = {{ weights = [0.5, {{ value = {literal} }}] }}\n"
    )
    with pytest.raises(
        validation.ConfigError, match=r"extra_body\.routing\.weights\[1\]\.value.*finite"
    ):
        config_model.load_config(_write(tmp_path, body))


def test_argv_rejects_blank_element(tmp_path: pathlib.Path) -> None:
    for literal in (
        'verify.command = ["uv", " "]',
        '[notify]\non_event = ["notify-send", ""]',
    ):
        body = _VALID_TOML.replace('verify.command = ["true"]', literal)
        with pytest.raises(validation.ConfigError, match="argv elements"):
            config_model.load_config(_write(tmp_path, body))


def _with_openai_provider(block: str) -> str:
    return _VALID_TOML.replace("[models.worker]", f"{block}\n\n[models.worker]")


def test_token_command_parses(tmp_path: pathlib.Path) -> None:
    body = _with_openai_provider(
        '[providers.gw]\nbackend = "openai"\nbase_url = "https://gw.example.com/v1"\n'
        'token_command = ["mint-token", "--json"]\ntoken_command_ttl_s = 60.0'
    )
    cfg = config_model.load_config(_write(tmp_path, body))
    entry = cfg.providers["gw"]
    assert isinstance(entry, provider_config.OpenAIProviderEntry)
    assert entry.token_command == ("mint-token", "--json")
    assert entry.token_command_ttl_s == 60.0


def test_token_command_ttl_defaults_to_300(tmp_path: pathlib.Path) -> None:
    body = _with_openai_provider(
        '[providers.gw]\nbackend = "openai"\ntoken_command = ["mint-token"]'
    )
    cfg = config_model.load_config(_write(tmp_path, body))
    entry = cfg.providers["gw"]
    assert isinstance(entry, provider_config.OpenAIProviderEntry)
    assert entry.token_command_ttl_s == 300.0


def test_token_command_empty_reads_as_unset_and_a_blank_element_refuses(
    tmp_path: pathlib.Path,
) -> None:
    """An empty `token_command` reads as unset; an empty element is refused as a typo."""
    body = _with_openai_provider('[providers.gw]\nbackend = "openai"\ntoken_command = []')
    entry = config_model.load_config(_write(tmp_path, body)).providers["gw"]
    assert isinstance(entry, provider_config.OpenAIProviderEntry)
    assert entry.token_command == ()
    body = _with_openai_provider('[providers.gw]\nbackend = "openai"\ntoken_command = [""]')
    with pytest.raises(validation.ConfigError, match="token_command"):
        config_model.load_config(_write(tmp_path, body))


def test_token_command_rejects_blank_arg(tmp_path: pathlib.Path) -> None:
    body = _with_openai_provider(
        '[providers.gw]\nbackend = "openai"\ntoken_command = ["mint", "  "]'
    )
    with pytest.raises(validation.ConfigError, match="token_command"):
        config_model.load_config(_write(tmp_path, body))


def test_token_command_ttl_must_be_positive(tmp_path: pathlib.Path) -> None:
    body = _with_openai_provider(
        '[providers.gw]\nbackend = "openai"\ntoken_command = ["mint"]\ntoken_command_ttl_s = 0'
    )
    with pytest.raises(validation.ConfigError, match="token_command_ttl_s"):
        config_model.load_config(_write(tmp_path, body))


_VERTEX_CLAUDE = (
    "https://us-east5-aiplatform.googleapis.com/v1/projects/p/locations/us-east5"
    "/publishers/anthropic/models"
)


def test_deployment_and_auth_defaults(tmp_path: pathlib.Path) -> None:
    cfg = config_model.load_config(_write(tmp_path, _VALID_TOML))
    a = cfg.providers["anthropic"]
    assert isinstance(a, provider_config.AnthropicProviderEntry)
    assert a.deployment == "direct"
    assert a.auth_style == "x_api_key"
    assert a.base_url == "https://api.anthropic.com/v1"


def test_vertex_anthropic_defaults_bearer(tmp_path: pathlib.Path) -> None:
    body = _with_openai_provider(
        '[providers.v]\nbackend = "anthropic"\ndeployment = "vertex"\n'
        f'base_url = "{_VERTEX_CLAUDE}"'
    )
    cfg = config_model.load_config(_write(tmp_path, body))
    v = cfg.providers["v"]
    assert isinstance(v, provider_config.AnthropicProviderEntry)
    assert v.deployment == "vertex"
    assert v.auth_style == "bearer"


def test_non_direct_deployment_requires_base_url(tmp_path: pathlib.Path) -> None:
    body = _with_openai_provider('[providers.v]\nbackend = "anthropic"\ndeployment = "vertex"')
    with pytest.raises(validation.ConfigError, match="base_url is required"):
        config_model.load_config(_write(tmp_path, body))


def test_azure_requires_openai_format(tmp_path: pathlib.Path) -> None:
    body = _with_openai_provider(
        '[providers.a]\nbackend = "anthropic"\ndeployment = "azure"\n'
        'base_url = "https://r.openai.azure.com"\nextra_query = { "api-version" = "2024-06-01" }'
    )
    with pytest.raises(validation.ConfigError, match="backend 'openai'"):
        config_model.load_config(_write(tmp_path, body))


def test_azure_requires_api_version_query(tmp_path: pathlib.Path) -> None:
    body = _with_openai_provider(
        '[providers.a]\nbackend = "openai"\ndeployment = "azure"\nbase_url = "https://r.openai.azure.com"'
    )
    with pytest.raises(validation.ConfigError, match="extra_query"):
        config_model.load_config(_write(tmp_path, body))


def test_azure_reports_the_wrong_extra_query_type(tmp_path: pathlib.Path) -> None:
    body = _with_openai_provider(
        '[providers.a]\nbackend = "openai"\ndeployment = "azure"\n'
        'base_url = "https://r.openai.azure.com"\nextra_query = 5'
    )
    with pytest.raises(validation.ConfigError, match="extra_query"):
        config_model.load_config(_write(tmp_path, body))


def test_azure_defaults_api_key_header(tmp_path: pathlib.Path) -> None:
    body = _with_openai_provider(
        '[providers.a]\nbackend = "openai"\ndeployment = "azure"\n'
        'base_url = "https://r.openai.azure.com"\nextra_query = { "api-version" = "2024-06-01" }'
    )
    cfg = config_model.load_config(_write(tmp_path, body))
    entry = cfg.providers["a"]
    assert isinstance(entry, provider_config.OpenAIProviderEntry)
    assert entry.auth_style == "api_key_header"


def test_unknown_deployment_rejected(tmp_path: pathlib.Path) -> None:
    body = _with_openai_provider(
        '[providers.x]\nbackend = "openai"\ndeployment = "bedrock"\nbase_url = "https://x.example.com"'
    )
    with pytest.raises(validation.ConfigError, match="deployment"):
        config_model.load_config(_write(tmp_path, body))


def test_explicit_auth_style_preserved(tmp_path: pathlib.Path) -> None:
    body = _with_openai_provider('[providers.x]\nbackend = "openai"\nauth_style = "none"')
    cfg = config_model.load_config(_write(tmp_path, body))
    entry = cfg.providers["x"]
    assert isinstance(entry, provider_config.OpenAIProviderEntry)
    assert entry.auth_style == "none"


@pytest.mark.parametrize(
    "cred_line",
    ['api_key_env = "OPENAI_API_KEY"', 'token_command = ["mint-token"]'],
)
def test_none_auth_with_a_credential_source_is_refused(
    tmp_path: pathlib.Path, cred_line: str
) -> None:
    """auth_style = 'none' with api_key_env or token_command is refused as a contradiction."""
    body = _with_openai_provider(
        f'[providers.x]\nbackend = "openai"\nauth_style = "none"\n{cred_line}'
    )
    with pytest.raises(validation.ConfigError, match="auth_style"):
        config_model.load_config(_write(tmp_path, body))


def test_skills_defaults() -> None:
    cfg = config_model.Config()
    assert cfg.skills.enabled is True
    assert cfg.skills.extra_dirs == ()
    assert cfg.skills.state == {}


def test_skills_state_map_loads(tmp_path: pathlib.Path) -> None:
    body = _VALID_TOML + '\n[skills.state]\ncaveman = "always"\ntidy = "disabled"\n'
    cfg = config_model.load_config(_write(tmp_path, body))
    assert cfg.skills.state == {"caveman": "always", "tidy": "disabled"}


def test_skills_state_rejects_unknown_value(tmp_path: pathlib.Path) -> None:
    # One value per skill; only the three states exist.
    body = _VALID_TOML + '\n[skills.state]\ncaveman = "sometimes"\n'
    with pytest.raises(validation.ConfigError, match="skills"):
        config_model.load_config(_write(tmp_path, body))


def test_skills_rejects_unknown_key(tmp_path: pathlib.Path) -> None:
    body = _VALID_TOML + "\n[skills]\nallow_repo_skills = true\n"
    with pytest.raises(validation.ConfigError, match="skills"):
        config_model.load_config(_write(tmp_path, body))


def test_extra_paths_never_target_the_private_dirs(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An extra grant at or inside a private dir is refused at load.

    One merely containing it is valid.
    """
    cfg_home = tmp_path / "home" / ".config" / "agent6"
    cfg_home.mkdir(parents=True, exist_ok=True)
    monkeypatch.setenv("XDG_CONFIG_HOME", str(cfg_home.parent))
    body = f'[sandbox]\nextra_read_paths = ["{cfg_home}"]\n'
    with pytest.raises(validation.ConfigError, match="agent6-private"):
        config_model.load_config(_write(tmp_path, body))
    body = f'[sandbox]\nextra_write_paths = ["{cfg_home / "sub"}"]\n'
    with pytest.raises(validation.ConfigError, match="agent6-private"):
        config_model.load_config(_write(tmp_path, body))
    body = f'[sandbox]\nextra_read_paths = ["{tmp_path / "home"}"]\n'
    assert config_model.load_config(_write(tmp_path, body)).sandbox.extra_read_paths


def test_a_symlink_to_a_private_dir_is_refused_like_the_dir_itself(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A grant naming a symlink to a private dir is refused like the dir itself.

    The mount follows the link.
    """
    cfg_home = tmp_path / "home" / ".config" / "agent6"
    cfg_home.mkdir(parents=True, exist_ok=True)
    monkeypatch.setenv("XDG_CONFIG_HOME", str(cfg_home.parent))
    link = tmp_path / "link-to-private"
    link.symlink_to(cfg_home)
    body = f'[sandbox]\nextra_read_paths = ["{link}"]\n'
    with pytest.raises(validation.ConfigError, match="agent6-private"):
        config_model.load_config(_write(tmp_path, body))


def test_hide_paths_validate_like_the_other_path_lists(tmp_path: pathlib.Path) -> None:
    with pytest.raises(validation.ConfigError, match="absolute"):
        config_model.load_config(_write(tmp_path, '[sandbox]\nhide_paths = ["relative/x"]\n'))
    with pytest.raises(validation.ConfigError, match=r"\.\."):
        config_model.load_config(_write(tmp_path, '[sandbox]\nhide_paths = ["/a/../b"]\n'))


def test_the_skills_dir_can_be_granted_to_the_jail(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The skills data dir and its cache are grantable to the jail, unlike config and state."""
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "data"))
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "cfg"))
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "state"))
    skills = tmp_path / "data" / "agent6" / "skills"
    body = f'[sandbox]\nextra_read_paths = ["{skills}", "{tmp_path / "cache"}"]\n'
    assert len(config_model.load_config(_write(tmp_path, body)).sandbox.extra_read_paths) == 2
    # config and state stay refused.
    body = f'[sandbox]\nextra_read_paths = ["{tmp_path / "state" / "agent6" / "repo"}"]\n'
    with pytest.raises(validation.ConfigError, match="agent6-private"):
        config_model.load_config(_write(tmp_path, body))


def test_backend_discriminates_the_provider_entry(tmp_path: pathlib.Path) -> None:
    """`backend` routes a `[providers.*]` block to its entry class.

    Declared on the shared base so it leads every entry's order; each subclass's annotation stays
    the single-value literal the union discriminates on and `config/write.py` reflects over.
    """
    cfg = config_model.load_config(_write(tmp_path, _VALID_TOML))
    assert isinstance(cfg.providers["anthropic"], provider_config.AnthropicProviderEntry)

    body = _VALID_TOML.replace('backend = "anthropic"', 'backend = "openai"').replace(
        "prompt_caching = true\n", ""
    )
    cfg = config_model.load_config(_write(tmp_path, body))
    assert isinstance(cfg.providers["anthropic"], provider_config.OpenAIProviderEntry)

    assert get_args(provider_config.AnthropicProviderEntry.model_fields["backend"].annotation) == (
        "anthropic",
    )
    assert get_args(provider_config.OpenAIProviderEntry.model_fields["backend"].annotation) == (
        "openai",
    )
    assert next(iter(provider_config.AnthropicProviderEntry.model_fields)) == "backend"
    assert next(iter(provider_config.OpenAIProviderEntry.model_fields)) == "backend"


def test_a_provider_block_without_backend_names_the_key(tmp_path: pathlib.Path) -> None:
    """A provider block without backend is refused naming the key and its values."""
    cfg = tmp_path / "config.toml"
    cfg.write_text('[providers.anthropic]\napi_key_env = "K"\n', encoding="utf-8")
    with pytest.raises(validation.ConfigError) as exc:
        config_model.load_config(cfg)
    assert 'set backend = "anthropic", "openai", "chatgpt", "responses" or "claude_code"' in str(
        exc.value
    )


def test_chatgpt_oauth_endpoints_are_constants_not_config() -> None:
    """The ChatGPT issuer and client id are constants.

    A config setting them is refused as an unknown key.
    """
    from agent6.config import provider_config
    from agent6.providers import oauth_chatgpt

    assert oauth_chatgpt.CHATGPT_ISSUER == "https://auth.openai.com"
    assert oauth_chatgpt.CHATGPT_CLIENT_ID != ""
    with pytest.raises(ValueError, match="oauth_issuer"):
        provider_config.ChatGPTProviderEntry.model_validate(
            {"backend": "chatgpt", "oauth_issuer": "https://auth.example.com"}
        )


def test_extra_device_paths_must_live_under_dev() -> None:
    """A device grant lives under /dev, and traversal is refused."""
    from agent6.config import sandbox_config

    ok = sandbox_config.SandboxConfig(
        extra_device_paths=("/dev/nvidia0", "/dev/nvidiactl", "/dev/..x")
    )
    assert ok.extra_device_paths == ("/dev/nvidia0", "/dev/nvidiactl", "/dev/..x")
    assert sandbox_config.SandboxConfig().extra_device_paths == ()
    for bad in ("/etc/passwd", "dev/null", "/dev/../etc", "/dev/..", "/dev/x/../y"):
        with pytest.raises(ValueError, match="must live under /dev"):
            sandbox_config.SandboxConfig(extra_device_paths=(bad,))


def test_model_git_control_requires_git_writes(tmp_path: pathlib.Path) -> None:
    """git.control = "model" with protect_git = "on" is refused naming both keys."""
    body = _VALID_TOML.replace("[git]\n", '[git]\ncontrol = "model"\n')
    with pytest.raises(validation.ConfigError, match="protect_git"):
        config_model.load_config(_write(tmp_path, body))
    ok = config_model.load_config(
        _write(tmp_path, body.replace('protect_git = "on"', 'protect_git = "off"'))
    )
    assert ok.git.control == "model"


def test_max_turns_defaults_to_unlimited(tmp_path: pathlib.Path) -> None:
    cfg = config_model.load_config(_write(tmp_path, _VALID_TOML))
    assert cfg.harness.max_turns == -1
    assert cfg.budget.max_usd == 10


def test_max_turns_unlimited_is_minus_one(tmp_path: pathlib.Path) -> None:
    body = _VALID_TOML.replace(
        'verify.command = ["true"]',
        'verify.command = ["true"]\nmax_turns = -1',
    )
    assert config_model.load_config(_write(tmp_path, body)).harness.max_turns == -1


def test_max_turns_zero_is_rejected(tmp_path: pathlib.Path) -> None:
    """0 would end every execution before its first call; the sentinel is exactly -1."""
    body = _VALID_TOML.replace(
        'verify.command = ["true"]',
        'verify.command = ["true"]\nmax_turns = 0',
    )
    with pytest.raises(validation.ConfigError, match="exactly -1 for unlimited"):
        config_model.load_config(_write(tmp_path, body))


def test_cleartext_rejection_is_scheme_case_insensitive(tmp_path: pathlib.Path) -> None:
    """The cleartext check on the chatgpt endpoints is scheme case-insensitive.

    `HTTP://` is cleartext.
    """
    for field, extra in (("base_url", 'base_url = "HTTP://api.example.com/codex"'),):
        body = _VALID_TOML + f'\n[providers.gpt]\nbackend = "chatgpt"\n{extra}\n'
        d = tmp_path / field
        d.mkdir()
        with pytest.raises(validation.ConfigError, match="https"):
            config_model.load_config(_write(d, body))


def test_auto_stash_pop_needs_the_stash_choice() -> None:
    """auto_stash_pop needs the stash choice: one knob answers the dirty tree."""
    import pytest

    from agent6.config import git_config

    assert git_config.GitConfig(dirty_tree="stash", auto_stash_pop=True).auto_stash_pop
    with pytest.raises(ValueError, match='dirty_tree = "stash"'):
        git_config.GitConfig(dirty_tree="include", auto_stash_pop=True)


def test_model_selectors_split_at_the_first_slash(tmp_path: pathlib.Path) -> None:
    """A bare or unknown provider cannot silently charge the role's account."""
    body = (
        _VALID_TOML.replace(
            '[models.worker]\nmodel = "anthropic/claude-x"\n',
            '[models.worker]\nmodel = "anthropic/claude-x"\neffort = "high"\n',
        )
        + '\n[providers.openrouter]\nbackend = "openai"\nbase_url = "https://x/v1"\n'
    )
    cfg = config_model.load_config(_write(tmp_path, body))
    route = cfg.model_route("openrouter/moonshotai/kimi-k2.6")
    out = cfg.with_model_route("worker", route)
    assert out.models.worker is not None
    assert (out.models.worker.provider, out.models.worker.model) == (
        "openrouter",
        "moonshotai/kimi-k2.6",
    )
    assert out.models.worker.effort == "high"
    for spec in ("claude-y", "openrouter", "moonshotai/kimi-k2.6"):
        with pytest.raises(
            validation.ConfigError, match="configured providers: anthropic, openrouter"
        ):
            cfg.model_route(spec)
    # An unset planner falls back to the worker: the flag sets the planner, the worker untouched.
    planned = cfg.with_model_route("planner", cfg.model_route("openrouter/m"))
    assert planned.models.planner is not None
    assert planned.models.planner.provider == "openrouter"
    assert planned.models.worker == cfg.models.worker
    assert cfg.models.worker is not None and cfg.models.worker.model == "claude-x"


@pytest.mark.parametrize("spec", ["anthropic/", "", "   ", "/claude-y", "claude-y"])
def test_model_route_refuses_an_incomplete_selector(tmp_path: pathlib.Path, spec: str) -> None:
    cfg = config_model.load_config(_write(tmp_path, _VALID_TOML))
    with pytest.raises(validation.ConfigError, match="configured providers: anthropic"):
        cfg.model_route(spec)


@pytest.mark.parametrize("spec", ["claude-y", "vendor/claude-y"])
def test_judge_selectors_refuse_an_unknown_provider(tmp_path: pathlib.Path, spec: str) -> None:
    body = _VALID_TOML + f'\n[harness.parallel]\njudges = ["{spec}"]\n'
    with pytest.raises(
        validation.ConfigError, match=r"harness.parallel.judges.*configured providers: anthropic"
    ):
        config_model.load_config(_write(tmp_path, body))


@pytest.mark.parametrize("backend", ["chatgpt", "claude_code", "openai", "responses"])
def test_other_backends_refuse_server_compaction(tmp_path: pathlib.Path, backend: str) -> None:
    """Server compaction belongs to the Anthropic entry."""
    url = 'base_url = "https://example.invalid"\n' if backend == "responses" else ""
    with pytest.raises(validation.ConfigError, match="server_compaction"):
        config_model.load_config(
            _write(
                tmp_path, f'[providers.p]\nbackend = "{backend}"\n{url}server_compaction = true\n'
            )
        )


@pytest.mark.parametrize(
    ("entry", "reason"),
    [
        ('backend = "openai"\n', "backend 'openai' has no hosted web search"),
        ('backend = "claude_code"\n', "backend 'claude_code' has no hosted web search"),
        (
            'backend = "anthropic"\nbase_url = "https://gateway.example/v1"\n',
            "this entry dials gateway.example",
        ),
        (
            'backend = "anthropic"\ndeployment = "vertex"\n'
            'base_url = "https://vertex.example/v1"\n',
            "this entry dials vertex.example",
        ),
        (
            'backend = "responses"\nbase_url = "https://gateway.example/v1"\n',
            "this entry dials gateway.example",
        ),
    ],
)
def test_web_search_refuses_an_entry_that_hosts_no_search(
    tmp_path: pathlib.Path, entry: str, reason: str
) -> None:
    """`web_search = true` refuses at load where the vendor hosts no search.

    The refusal names the entry's key and the change.
    """
    with pytest.raises(validation.ConfigError) as exc:
        config_model.load_config(_write(tmp_path, f"[providers.p]\n{entry}web_search = true\n"))
    message = str(exc.value)
    assert "providers.p.web_search: web_search = true: " in message
    assert reason in message
    assert "set web_search = false" in message
    off = config_model.load_config(_write(tmp_path, f"[providers.p]\n{entry}"))
    assert off.providers["p"].web_search is False


@pytest.mark.parametrize(
    "entry",
    [
        'backend = "anthropic"\n',
        'backend = "responses"\nbase_url = "https://api.openai.com/v1"\n',
        'backend = "chatgpt"\n',
    ],
)
def test_web_search_reaches_only_the_workers_run_and_ask_turns(
    tmp_path: pathlib.Path, entry: str
) -> None:
    """The key is off by default and binds the worker's entry in run and ask alone."""
    routes = '[models.default]\nmodel = "p/m"\n[models.reviewer]\nmodel = "q/m"\n'
    other = f"[providers.q]\n{entry}"
    off = config_model.load_config(_write(tmp_path, f"{routes}[providers.p]\n{entry}{other}"))
    assert not any(off.offers_web_search(mode) for mode in ("run", "ask"))
    on = config_model.load_config(
        _write(tmp_path, f"{routes}[providers.p]\n{entry}web_search = true\n{other}")
    )
    assert [m for m in kinds.SESSION_KINDS if on.offers_web_search(m)] == ["run", "ask"]
    reviewer_only = config_model.load_config(
        _write(tmp_path, f"{routes}[providers.p]\n{entry}{other}web_search = true\n")
    )
    assert not any(reviewer_only.offers_web_search(m) for m in kinds.SESSION_KINDS)

# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""Every config leaf is auditable through `agent6 config show`.

A field the renderer does not walk into cannot be seen or audited.
"""

from __future__ import annotations

import json
import pathlib
from typing import Any

import pydantic
import pytest

from agent6.config import harness_config, layer, layer_data
from agent6.config import model as config_model
from agent6.viewmodel import config_view

# Sections keyed by an operator-chosen name; a leaf under them exists only once an entry does.
_POPULATED: dict[str, Any] = {
    "providers": {
        "acme": {
            "backend": "openai",
            "base_url": "https://example.invalid/v1",
            "extra_body": {"routing": {"order": ["fast"]}},
            "extra_headers": {"X-Example": "value"},
            "extra_query": {"api-version": "v1"},
        }
    },
    "skills": {"state": {"alpha": "enabled"}},
    "mcp": {
        "enabled": True,
        "servers": {
            "notes": {
                "command": ["true"],
                "sandbox": {"extra_read_paths": ["/usr"], "network": "session"},
            }
        },
    },
}


def _leaf_paths(model: pydantic.BaseModel, prefix: str = "") -> set[str]:
    """Every dotted leaf path of a populated model instance."""
    leaves: set[str] = set()
    for name, field in type(model).model_fields.items():
        if field.exclude:
            continue
        value = getattr(model, name)
        path = f"{prefix}{name}"
        if value is None and prefix == "models.":
            value = harness_config.RoleModel()  # a role no layer sets runs with these
        if isinstance(value, pydantic.BaseModel):
            leaves |= _leaf_paths(value, f"{path}.")
        elif isinstance(value, dict) and value:
            for key, entry in value.items():
                if isinstance(entry, pydantic.BaseModel):
                    leaves |= _leaf_paths(entry, f"{path}.{key}.")
                else:
                    leaves.add(f"{path}.{key}")
        else:
            leaves.add(path)
    return leaves


def _rendered_keys(config: config_model.Config) -> set[str]:
    """Return the leaf paths the view-model walks to, keyed exactly.

    A substring scan would let a dropped `sandbox.network` row hide behind
    `mcp.servers.notes.sandbox.network`.
    """
    view = config_view.build_config_view(
        layer_data.EffectiveConfig(config=config, sources={}, layers=())
    )
    return {s.key for s in view.settings}


def test_every_leaf_of_a_populated_config_is_rendered() -> None:
    config = config_model.Config.model_validate(_POPULATED)
    missing = sorted(_leaf_paths(config) - _rendered_keys(config))
    assert not missing, f"`config show` does not render these leaves: {missing}"


def test_the_new_mcp_network_knob_is_among_them() -> None:
    """The renderer reaches a nested leaf two levels under a name-keyed section."""
    config = config_model.Config.model_validate(_POPULATED)
    assert "mcp.servers.notes.sandbox.network" in _rendered_keys(config)


@pytest.mark.parametrize(
    ("path", "safe"),
    [
        ("sandbox.run_commands", "auto"),
        ("sandbox.network", "auto"),
        ("sandbox.isolation", "auto"),
        ("sandbox.protect_git", "auto"),
        ("mcp.enabled", False),
        ("mcp.acp_stdio_servers", False),
        ("mcp.acp_http_servers", False),
    ],
)
def test_security_sensitive_defaults_are_the_safe_value(path: str, safe: object) -> None:
    """Security-sensitive defaults are the safe value; a change to any of them changes this list."""
    node: Any = config_model.Config()
    for part in path.split("."):
        node = getattr(node, part)
    assert node == safe


def test_config_show_distinguishes_the_two_acp_mcp_permissions(tmp_path: pathlib.Path) -> None:
    path = tmp_path / "config.toml"
    path.write_text("[mcp]\nacp_http_servers = true\n", encoding="utf-8")
    eff = layer.load_effective(tmp_path, (path,))
    view = json.loads(config_view.render_show(eff, as_json=True))
    assert view["mcp.acp_stdio_servers"]["value"] is False
    assert view["mcp.acp_http_servers"]["value"] is True
    assert "before tool approval" in view["mcp.acp_stdio_servers"]["description"]
    assert "before tool approval" in view["mcp.acp_http_servers"]["description"]
    assert "plain HTTP" in view["mcp.acp_http_servers"]["description"]
    for key in ("mcp.acp_stdio_servers", "mcp.acp_http_servers"):
        assert view[key]["default"] is False
        assert "mcp.enabled" in view[key]["description"]


def test_every_rendered_leaf_carries_its_meaning() -> None:
    """The JSON view describes every leaf it renders, unset section holders included."""
    for config in (config_model.Config(), config_model.Config.model_validate(_POPULATED)):
        eff = layer_data.EffectiveConfig(config=config, sources={}, layers=())
        view = json.loads(config_view.render_show(eff, as_json=True))
        undescribed = sorted(k for k, leaf in view.items() if not leaf["description"])
        assert not undescribed, f"leaves with no description: {undescribed}"

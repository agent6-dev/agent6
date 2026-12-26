# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""`agent6 prompt` subcommands: preview a session's first model call."""

from __future__ import annotations

import json
import pathlib
from typing import Any, Literal

from agent6 import paths
from agent6.app import worktree_setup
from agent6.config import layer
from agent6.harness.prompt import preview as prompt_preview


def _cmd_prompt_show(
    config_paths: tuple[pathlib.Path, ...],
    *,
    mode: Literal["run", "plan", "ask", "read_only"],
    as_json: bool = False,
) -> int:
    """Preview a session's first model call without discovering MCP tools.

    Print the system prompt, built-in tools and first message with a task placeholder
    for this repo and the effective config in the given mode.

    Args:
        config_paths: The `--config` files in command-line order, if any.
        mode: The session kind whose prompt to show.
        as_json: Print one JSON object instead of text.

    Returns:
        The exit code, 0.
    """
    cwd = pathlib.Path.cwd()
    eff = layer.load_effective(cwd, config_paths)
    cfg = eff.config
    # The gate shapes the prompt, so infer it as a run does; the LLM tier spends, so not here.
    if (
        mode in ("run", "plan")
        and cfg.harness.verify.auto
        and (inferred := worktree_setup.inferred_gate(cfg, cwd).argv)
    ):
        cfg = cfg.with_verify_command(inferred)
    exchange = prompt_preview.model_exchange_for(cfg, cwd, mode, state_dir=paths.state_dir(cwd))
    print(json.dumps(_as_json(exchange), indent=2) if as_json else _as_text(exchange))
    return 0


def _as_json(x: prompt_preview.ModelExchange) -> dict[str, Any]:
    """Return the exchange as one JSON-ready object.

    Attributes:
        mode: The mode, as `--mode` names it.
        system: The system prompt.
        tools: The built-in tools the call offers.
        tools[].name: The tool's name.
        tools[].description: The tool's description.
        tools[].input_schema: The JSON schema of the tool's arguments.
        first_message: The first user message, with a placeholder for the task text.
        mcp_tools_pending: Whether, in `run` mode, enabled MCP servers add tools at the start,
            which this output leaves out.

    Args:
        x: The exchange.

    Returns:
        The object `--json` prints.
    """
    return {
        "mode": x.mode,
        "system": x.system,
        "tools": [
            {"name": t.name, "description": t.description, "input_schema": t.input_schema}
            for t in x.tools
        ],
        "first_message": x.first_message,
        "mcp_tools_pending": x.mcp_pending,
    }


def _as_text(x: prompt_preview.ModelExchange) -> str:
    """Return the exchange as sectioned text."""
    out = [
        f"=== system prompt ({x.mode} mode, {len(x.system):,} chars) ===",
        x.system.rstrip(),
        "",
        f"=== tools ({len(x.tools)}; the API's `tools` field: name, description, input schema) ===",
    ]
    for t in x.tools:
        out.append(f"--- {t.name}")
        out.append(t.description)
        out.append("schema: " + json.dumps(t.input_schema, indent=2))
    if x.mcp_pending:
        out.append("--- (plus the tools of the enabled MCP servers, discovered at run start)")
    out += ["", "=== first user message ===", x.first_message]
    return "\n".join(out)

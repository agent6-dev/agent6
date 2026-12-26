# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""Preview the first exchange a run would send."""

from __future__ import annotations

import dataclasses
import pathlib
from typing import Never

from agent6 import kinds
from agent6.config import model as config_model
from agent6.context import memory, skills
from agent6.harness import toolset
from agent6.harness.prompt import blocks as prompt_blocks
from agent6.harness.prompt import repo_context
from agent6.harness.tasks import focus as dag_focus
from agent6.providers import provider_types
from agent6.sandbox import detect, jail_launcher
from agent6.tools import dispatch, tool_errors
from agent6.tools import policy as tools_policy


def system_prompt_for(
    config: config_model.Config,
    root: pathlib.Path,
    mode: kinds.LoopMode = "run",
    *,
    state_dir: pathlib.Path | None = None,
) -> str:
    """Assemble the system prompt agent6 builds from this root, config and mode.

    The memory index and the installed skills load on the loop's own rules:
    no recall in read_only mode, skills in run mode only. A run's metric and its container's
    paths are left out. So is what a `claude_code` provider adds: agent6's paragraph on the
    working directory, and Claude Code's own text in the system prompt and the first message.

    Args:
        config: The run's config.
        root: The repo root.
        mode: The loop mode.
        state_dir: The per-repo state dir the memory lives under.

    Returns:
        The system prompt text.
    """
    repo = repo_context.load_repo_summary(root, config.sandbox.hide_paths)
    # Agent mode assembles without repo context: one gate for every recall block.
    recall = None if mode == "read_only" or config.harness.memory == "off" else state_dir
    return prompt_blocks.build_system_prompt(
        config=config,
        repo=repo,
        mode=mode,
        memory_index=memory.index_text(recall) if recall is not None else "",
        memory_dir_path=str(memory.memory_dir(recall)) if recall is not None else "",
        skills=_installed_skills(root, config, mode),
        base=prompt_blocks.read_base_override(config, mode),
        git_link=(root / ".git").is_file(),
        isolation=_shown_isolation(config),
        web_search=config.offers_web_search(mode),
    )


@dataclasses.dataclass(frozen=True, slots=True)
class ModelExchange:
    """Hold a first-call preview without MCP tools, for `agent6 prompt show`.

    Attributes:
        mode: The loop mode.
        system: The system prompt.
        tools: The tool definitions, the API's `tools` field.
        first_message: The first user message with a placeholder for the task text.
        mcp_pending: Whether enabled MCP servers add tools at run start, unseen here.
    """

    mode: str
    system: str
    tools: tuple[provider_types.ToolDefinition, ...]
    first_message: str
    mcp_pending: bool


class _PreviewChildren:
    """Represent the empty roster the loop installs before its first call."""

    def roster(self) -> tuple[()]:
        return ()

    def asked(self) -> bool:
        return False

    def _refuse(self, *args: object, **kwargs: object) -> Never:
        raise tool_errors.ToolError("a prompt preview cannot dispatch child tools")

    start = wait = stop = steer = merge = answer = _refuse


def model_exchange_for(
    config: config_model.Config,
    root: pathlib.Path,
    mode: kinds.LoopMode = "run",
    *,
    state_dir: pathlib.Path | None = None,
) -> ModelExchange:
    """Build a first-call preview with a task placeholder and no MCP tool discovery.

    The built-in tool list comes from a dispatcher on this config, at the level a start here
    would select: `fetch` is on the list only where that level gives commands no network.

    Args:
        config: The run's config.
        root: The repo root.
        mode: The loop mode.
        state_dir: The per-repo state dir.

    Returns:
        The system prompt, the tools and the first message.
    """
    system = system_prompt_for(config, root, mode, state_dir=state_dir)
    dispatcher = dispatch.ToolDispatcher(
        root=root,
        config=config,
        isolation=tools_policy.startup_isolation(config.sandbox.isolation),
        mode="machine" if mode == "read_only" else mode,
        state_dir=state_dir,
    )
    if mode == "run":
        dispatcher.children = _PreviewChildren()
    tools = tuple(toolset.tool_definitions(dispatcher, mode=mode))
    header = prompt_blocks.initial_instructions(mode)
    hint = dag_focus.initial_dag_hint(
        "<root task id>",
        mode,
        config.models.effective(kinds.session_kind(mode).role).decompose,
    )
    return ModelExchange(
        mode=mode,
        system=system,
        tools=tools,
        first_message=f"TASK:\n<the task text>\n\n{header}{hint}",
        mcp_pending=bool(config.mcp.enabled_servers),
    )


def _shown_isolation(config: config_model.Config) -> kinds.IsolationLevel:
    """Return the isolation level a run here would resolve, "none" when the host cannot honor it."""
    try:
        return detect.resolve_isolation(config.sandbox.isolation, detect.probed_environment())
    except (detect.IsolationUnavailableError, jail_launcher.JailUnavailableError):
        return "none"


def _installed_skills(
    root: pathlib.Path, config: config_model.Config, mode: kinds.LoopMode
) -> skills.ResolvedSkills | None:
    """Return the skills the loop would show: run mode only, None when nothing is installed."""
    if mode != "run":
        return None
    resolved = dispatch.ToolDispatcher(root=root, config=config).resolved_skills()
    return resolved if (resolved.enabled or resolved.always) else None

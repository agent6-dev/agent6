# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""Build the tool surface each mode exposes to the model.

The list comes from the dispatcher's availability plus the mode's extras.
"""

from __future__ import annotations

from agent6 import kinds
from agent6.config import harness_config
from agent6.config import model as config_model
from agent6.providers import provider_types
from agent6.tools import dispatch as tools_dispatch
from agent6.tools import fs_tools, mcp_search, output_copies, text_pages
from agent6.tools import schema as tools_schema

# The tools that start and steer children, offered together.
CHILD_TOOLS = (tools_schema.ParallelInput, tools_schema.SteerChildInput)
# The task-graph tools, offered only where a curator backs them.
DAG_TOOLS = (
    tools_schema.DagAddTaskInput,
    tools_schema.DagUpdateTaskInput,
    tools_schema.DagListTasksInput,
)


def tool_definitions(
    dispatcher: tools_dispatch.ToolDispatcher,
    *,
    mode: kinds.SessionMode = "run",
    policy: str | None = None,
    driver_config: config_model.Config | None = None,
    mcp: mcp_search.State | None = None,
    fixed_tools: bool = False,
) -> list[provider_types.ToolDefinition]:
    """Build the tool list the loop exposes in a mode.

    Args:
        dispatcher: The run's dispatcher, whose availability filters the mode's surface.
        mode: The loop mode.
        policy: The command policy to judge by; None reads the live one.
        driver_config: The config with the driver in force, whose roles `parallel` describes; None
            takes the dispatcher's, which keeps the driver of the start.
        mcp: The conversation's loads, which keep this offer for its calls; None lists the tools
            of a first request.
        fixed_tools: The driver needs the full list to keep its worker.

    Returns:
        The tool definitions, with the mode's MCP tools appended.
    """
    catalog = dispatcher.mcp_descriptors(mode)
    config = driver_config or dispatcher.config
    threshold = config.mcp.tool_search_threshold if len(catalog) and not fixed_tools else 0
    offer = (mcp or mcp_search.State()).prepare(catalog, threshold)
    available = set(dispatcher.available_tool_names(policy))
    surface = tools_schema.mode_tools(mode)
    descriptions = {
        tools_schema.MCPSearchInput.TOOL_NAME: offer.description(),
        tools_schema.ReadFileInput.TOOL_NAME: tools_schema.ReadFileInput.TOOL_DESCRIPTION.format(
            file_chars=fs_tools.MAX_READ_CHARS,
            folder=output_copies.DIR_NAME,
            page_bytes=tools_schema.DOCS_PAGE_BYTES,
            line_chars=text_pages._OUTPUT_LINE_CHARS,
        ),
        tools_schema.ReadSessionInput.TOOL_NAME: (
            tools_schema.ReadSessionInput.FAMILY_DESCRIPTION
            if dispatcher.config.harness.memory == "off"
            else tools_schema.ReadSessionInput.TOOL_DESCRIPTION
        ),
        tools_schema.AskUserInput.TOOL_NAME: tools_schema.AskUserInput.TOOL_DESCRIPTION
        + (tools_schema.AskUserInput.PARENT_NOTE if dispatcher.parent_may_answer else ""),
    }
    out: list[provider_types.ToolDefinition] = []
    for cls in (*surface.base, *surface.extras):
        if cls.TOOL_NAME not in available and cls not in surface.extras:
            continue  # the extras are exposed without being in ALL_TOOLS
        if dispatcher.tool_is_withheld(cls.TOOL_NAME, policy):
            continue
        if cls in DAG_TOOLS and not dispatcher.dag_available:
            continue  # no curator: every task-graph call errors
        if (
            cls.TOOL_NAME == tools_schema.RunMetricInput.TOOL_NAME
            and not dispatcher.metric_configured()
        ):
            continue  # no metric: the tool could only answer that none is configured
        if (
            cls.TOOL_NAME == tools_schema.UseSkillInput.TOOL_NAME
            and not dispatcher.skills_available()
        ):
            continue  # no skills: the tool could only error
        if (
            (cls in CHILD_TOOLS and not dispatcher.parallel_available())
            or (cls is tools_schema.MergeChildInput and not dispatcher.merge_child_available())
            or (cls is tools_schema.AnswerChildInput and not dispatcher.answer_child_available())
            or (cls is tools_schema.MCPSearchInput and not offer.searchable)
        ):
            continue
        description = descriptions.get(cls.TOOL_NAME, cls.TOOL_DESCRIPTION).replace(
            "the run's configured check-in interval",
            f"`harness.command_checkin_s` ({dispatcher.config.harness.command_checkin_s:g}s)",
        )
        if cls is tools_schema.ListFindingsInput and dispatcher.session_id:
            description = description.replace("steer ID", f"steer {dispatcher.session_id}")
        if cls is tools_schema.ParallelInput:
            description = parallel_description(
                config,
                answer_child=dispatcher.answer_child_available(),
            )
        if (
            cls in (tools_schema.ReadBackgroundInput, tools_schema.StopBackgroundInput)
            and dispatcher.background_children_available()
        ):
            child_stop = (
                cls is tools_schema.StopBackgroundInput
                and tools_schema.RunCommandInput.TOOL_NAME not in available
            )
            description = (
                cls.CHILDREN_NOTE.lstrip() if child_stop else description + cls.CHILDREN_NOTE
            )
        out.append(
            provider_types.ToolDefinition(
                name=cls.TOOL_NAME,
                description=description,
                input_schema=tools_schema.wire_schema(cls),
            )
        )
    for key in offer.definitions.values():
        desc = catalog[key]
        schema = dict(desc.input_schema)
        schema.setdefault("type", "object")
        out.append(
            provider_types.ToolDefinition(
                name=desc.qualified_name,
                description=desc.description or f"MCP tool {desc.tool_name!r}",
                input_schema=schema,
            )
        )
    return out


def parallel_description(cfg: config_model.Config, *, answer_child: bool = False) -> str:
    """Return the `parallel` tool's description with the run's resolved roles and providers.

    Args:
        cfg: The run's config.
        answer_child: Whether the run's model is offered `answer_child`, a tool a child lacks.

    Returns:
        The contract, the spec grammar, every role's route, effort and temperature with where
        an inherited value comes from, its harness keys off their defaults, the provider names
        (never their settings), the child limits, and that a child edits like any run.
    """
    roles: list[str] = []
    unset = harness_config.RoleModel().model_dump(exclude={"model", "effort", "temperature"})
    for role in cfg.models.roles:
        resolved = cfg.models.resolve(role)
        if resolved is None:
            continue
        effort = resolved.level if resolved.level is not None else "the backend's default"
        temperature = (
            f"{resolved.temperature:g}"
            if resolved.temperature is not None
            else "the provider's default"
        )
        inherited = [
            field
            for field in ("model", "effort", "temperature")
            if role != "default" and cfg.models.source_role(role, field) == "default"
        ]
        if role != "default" and len(inherited) == 3:
            origin = " (as default)"
        elif inherited:
            origin = f" ({' and '.join(inherited)} from default)"
        else:
            origin = ""
        keys = ""
        for key in sorted(unset):
            if (value := getattr(resolved, key)) != unset[key]:
                word = isinstance(value, (bool, str))
                keys += f", {key} {str(value).lower() if word else format(value, 'g')}"
        roles.append(
            f"{role}: {resolved.provider}/{resolved.model}, effort {effort},"
            f" temperature {temperature}{origin}{keys}"
        )
    providers = ", ".join(sorted(cfg.providers)) or "none"
    lacks = (
        "`parallel`, `steer_child`, `merge_child` and `answer_child`"
        if answer_child
        else "`parallel`, `steer_child` and `merge_child`"
    )
    return (
        tools_schema.ParallelInput.TOOL_DESCRIPTION
        + " Roles: "
        + "; ".join(roles)
        + f". Configured providers: {providers}. Each child is an ordinary run, a worker with"
        f" this run's guards and limits and without {lacks},"
        " that may edit its clone; the children share this"
        f" run's remaining budget, at most {cfg.harness.parallel.concurrency} run at once"
        " (`harness.parallel.concurrency`), and `read_session` reads a child's journal entries."
    )

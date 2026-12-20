# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""Skill content lookup (use_skill).

A skill directory and its SKILL.md may be links (an operator's dotfiles tree); a file inside the
directory may not. A file or folder inside it whose name starts with a dot is never served.
Every read resolves the path first, refuses one that lands under the workspace's hidden paths,
and opens the resolved path through the component-walked descriptor the workspace tools use.
"""

from __future__ import annotations

import os
import pathlib
from typing import TYPE_CHECKING, Any

from agent6 import path_safety, paths
from agent6.config import model as config_model
from agent6.context import skills
from agent6.tools import results, schema, tool_errors

if TYPE_CHECKING:
    from agent6.tools import dispatch


def configured_skills(
    cfg: config_model.Config, resolved: skills.ResolvedSkills | None = None
) -> skills.ResolvedSkills:
    """Return the skills a session under this config has, hidden trees left out.

    Args:
        cfg: The effective config: `[skills]` and `sandbox.hide_paths`.
        resolved: Skills already discovered for this execution, if any.

    Returns:
        The enabled and always-on skills; none when `[skills].enabled` is false.
    """
    return skills.operator_skills(
        cfg.skills.enabled,
        cfg.skills.extra_dirs,
        cfg.skills.state,
        paths.data_dir() / "skills",
        hidden=paths.hidden_paths(pathlib.Path(p) for p in cfg.sandbox.hide_paths),
        resolved=resolved,
    )


def served_skills(resolved: skills.ResolvedSkills, mode: str) -> tuple[skills.Skill, ...]:
    """Return the skills `use_skill` serves in a session of this mode.

    Args:
        resolved: The execution's skills.
        mode: The session mode.

    Returns:
        The enabled and always-on skills; none in a mode without the tool.
    """
    if schema.UseSkillInput.TOOL_NAME not in schema.mode_tools(mode).names:
        return ()
    return (*resolved.enabled, *resolved.always)


def use_skill(ctx: dispatch.ToolContext, raw: dict[str, Any]) -> results.SkillResult:
    """Return a skill's instructions, or one of its files, for the model's context.

    Args:
        ctx: The workspace and its configured skills.
        raw: The tool call's arguments.

    Returns:
        The skill's SKILL.md text, or the named file's content, as the file reads now.

    Raises:
        ToolError: The skill is unknown or disabled, the file is missing, escapes the skill
            directory, has a dot-prefixed component, lands under a hidden path, is not a
            regular file, cannot be read, or exceeds 256 KiB.
    """
    args = schema.UseSkillInput.model_validate(raw)
    resolved = ctx.resolved_skills()
    by_name = {s.name: s for s in (*resolved.enabled, *resolved.always)}
    skill = by_name.get(args.name)
    if skill is None:
        raise tool_errors.ToolError(
            f"unknown or disabled skill {args.name!r};"
            f" available: {', '.join(sorted(by_name)) or '(none)'}"
        )
    name = args.file or "SKILL.md"
    try:
        if args.file is None:
            real = (skill.dir / name).resolve()
        else:
            inside = path_safety.contain(skill.dir.resolve(), args.file)
            # What sits beside a skill's content: its origin record, a `.git`, an `.env`.
            if any(part.startswith(".") for part in inside.rel_path.parts):
                raise tool_errors.ToolError(
                    f"{name!r} is not served: use_skill reads no file or folder of a skill"
                    ' whose name starts with "."'
                )
            real = inside.abs_path
    except path_safety.ContainmentError as exc:  # absolute or `..`
        raise tool_errors.ToolError(f"{name!r} escapes the skill directory") from exc
    if ctx.workspace.is_denied(real):
        raise tool_errors.ToolError(
            f"Path is hidden from this run: {name!r} of skill {skill.name!r} is under a path in"
            " sandbox.hide_paths or one of agent6's private directories"
        )
    # The check and the read are one lookup: the resolved path is walked from the filesystem
    # root with no symlink hop, so `reference.md -> secrets.toml` serves a refusal.
    anchor = pathlib.Path(real.anchor)
    try:
        fd = path_safety.open_contained(
            path_safety.contain(anchor, real.relative_to(anchor)), os.O_RDONLY
        )
    except FileNotFoundError:
        raise tool_errors.ToolError(f"no such file in skill {skill.name!r}: {name!r}") from None
    except path_safety.NotRegularFileError:
        # A directory or a FIFO a hostile skill dir planted: refused by the open itself.
        raise tool_errors.ToolError(f"no such file in skill {skill.name!r}: {name!r}") from None
    except path_safety.ContainmentError as exc:  # a symlink component
        raise tool_errors.ToolError(f"{name!r} escapes the skill directory") from exc
    try:
        with os.fdopen(fd, "rb") as handle:
            data = handle.read(262_145)
    except OSError as exc:
        raise tool_errors.ToolError(f"cannot read {name!r}: {exc}") from exc
    if len(data) > 262_144:
        raise tool_errors.ToolError(f"{name!r} exceeds the 256 KiB cap")
    # No command session, no folder to name: a bare dispatcher runs no command.
    reach = ctx.skill_reach.of(skill) if ctx.skill_reach is not None else None
    return results.SkillResult(
        skill=skill.name,
        file=name,
        content=data.decode("utf-8", errors="replace"),
        dir=str(reach.dir or "") if reach else "",
        note=reach.note if reach else "",
    )

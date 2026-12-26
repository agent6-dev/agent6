# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""Build an ACP session's config options: a model picker and an effort picker.

An ACP session only opens runs, so it offers no mode.
"""

from __future__ import annotations

import pathlib
import typing
from typing import Any

import pydantic

from agent6 import kinds
from agent6.config import harness_config
from agent6.models import choices
from agent6.ui.acp import rpc
from agent6.viewmodel import config_view

if typing.TYPE_CHECKING:
    from agent6.ui.acp import session as acp_session

MODEL = "model"
EFFORT = "effort"
# The effort value that takes the config's own.
INHERIT = "inherit"
# The setting each other effort value names: the values a role's `effort` allows.
EFFORT_LEVELS: dict[str, kinds.EffortSetting] = {
    level: level for level in typing.get_args(kinds.EffortSetting)
}


def config_options(
    cwd: pathlib.Path,
    config_paths: tuple[pathlib.Path, ...],
    session_dir: pathlib.Path | None,
    *,
    mode: str,
    model: str,
    effort: kinds.EffortSetting | None,
) -> list[dict[str, Any]]:
    """Return a session's complete `configOptions` list: the model, then the effort.

    Args:
        cwd: The session's directory, whose layered config applies.
        config_paths: The `--config FILE` layers in command-line order.
        session_dir: The session's recorded run; None before its first prompt.
        mode: The session mode, whose role the options set.
        model: The role or route picked for the next prompt, or "".
        effort: The effort picked for the session; None takes the config's.

    Returns:
        Two flat selects. The model's current value is what the next prompt runs: the picked
        role or route, else what the run recorded, else the config's route. No option when
        none of the three names one.
    """
    current, values = choices.model_values(
        cwd, config_paths, mode=mode, session_dir=session_dir, picked=model
    )
    if not current:
        return []
    schema = config_view.field_schema(harness_config.RoleModel, ["effort"])
    meanings: dict[str, str] = schema.choice_meanings if schema is not None else {}
    return [
        {
            "configId": MODEL,
            "name": "Model",
            "description": (
                "The role you added or the provider/model the session runs, from the next prompt."
            ),
            "category": "model",
            "type": "select",
            "currentValue": current,
            "options": [
                {"value": value, "name": value} | ({"description": about} if about else {})
                for value, about in values.items()
            ],
        },
        {
            "configId": EFFORT,
            "name": "Effort",
            "description": "The worker's reasoning effort, from the next prompt.",
            "category": "thought_level",
            "type": "select",
            "currentValue": effort or INHERIT,
            "options": [
                {"value": INHERIT, "name": INHERIT, "description": "Take the config's effort"},
                *(
                    {"value": level, "name": level, "description": meanings.get(level, "")}
                    for level in EFFORT_LEVELS
                ),
            ],
        },
    ]


class _Initial(pydantic.BaseModel, strict=True):
    config_id: str = pydantic.Field(alias="configId")
    type: str = "id"
    value: Any


def initial(raw: object, version: int) -> dict[str, str]:
    """Validate the entire list before returning its ordered select picks.

    Args:
        raw: The array, or None when absent or null.
        version: Only v1 defaults a missing type to id.

    Returns:
        The string picks in request order.

    Raises:
        RpcError: A malformed entry or repeated id invalidates the request.
    """
    if raw is None:
        return {}
    try:
        entries = pydantic.TypeAdapter(list[_Initial]).validate_python(raw, strict=True)
    except pydantic.ValidationError as exc:
        raise rpc.RpcError(
            rpc.INVALID_PARAMS, "configOptions must be an array of configId and value pairs"
        ) from exc
    seen: set[str] = set()
    picks: dict[str, str] = {}
    for entry in entries:
        key = entry.config_id
        if key in seen:
            raise rpc.RpcError(rpc.INVALID_PARAMS, f"duplicate configId {key!r}")
        seen.add(key)
        if version >= 2 and "type" not in entry.model_fields_set:
            raise rpc.RpcError(rpc.INVALID_PARAMS, f"missing type for {key!r}")
        if entry.type == "boolean":
            if not isinstance(entry.value, bool):
                raise rpc.RpcError(rpc.INVALID_PARAMS, f"expected a boolean value for {key!r}")
        elif version == 1 or entry.type == "id":
            if not isinstance(entry.value, str):
                raise rpc.RpcError(rpc.INVALID_PARAMS, f"expected a string value for {key!r}")
            picks[key] = entry.value
    return picks


def pick(
    session: acp_session.Session,
    available: list[dict[str, Any]],
    config_id: object,
    value: object,
    *,
    initial: bool = False,
) -> None:
    """Apply one offered pick, ignoring unsupported picks only during setup.

    Args:
        session: The conversation.
        available: Its options after any earlier picks.
        config_id: The option id.
        value: The value id.
        initial: Whether this is a setup request.

    Raises:
        RpcError: An explicit set names an unknown option or value.
    """
    offered = {
        option["configId"]: [choice["value"] for choice in option["options"]]
        for option in available
    }
    if not isinstance(config_id, str) or config_id not in offered:
        if initial:
            return
        known = ", ".join(offered) or "none"
        raise rpc.RpcError(
            rpc.INVALID_PARAMS,
            f"unknown config option {config_id!r}; this session offers: {known}",
        )
    if not isinstance(value, str) or value not in offered[config_id]:
        if initial:
            return
        raise rpc.RpcError(
            rpc.INVALID_PARAMS,
            f"{value!r} is not one of the {len(offered[config_id])} values {config_id!r} offers",
        )
    if config_id == MODEL:
        session.model = value
    else:
        session.effort = EFFORT_LEVELS.get(value)

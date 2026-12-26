# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""A `TurnContext` for advisor pins: no gate, no budget and no tasks unless a test says so."""

from __future__ import annotations

from typing import Any

from agent6.config import harness_config, model_roles
from agent6.harness import advice, loop_state

# A run's guards under `[harness]`.
GUARD_DEFAULTS = harness_config.HarnessConfig().model_dump(
    include={"loop_guard_kill_threshold", "went_quiet_max_nudges"}
)
# The driving role's keys that a turn reads.
_ROLE_DEFAULTS = harness_config.RoleModel().model_dump(
    include={"settled_notice_after_turns", "stagnation_notice_after_s", "task_finish_retries"}
)


def role_models(**keys: Any) -> model_roles.ModelsConfig:
    """`[models]` with these harness keys in `models.default`, for a stub config."""
    return model_roles.ModelsConfig(default=harness_config.RoleModel(**keys))


def _never_rejected(_turn: loop_state.TurnState, _ending: str) -> bool:
    return False


def _no_standing_task(_reason: str, _turn: int) -> None:
    return None


def turn_context(**overrides: Any) -> advice.TurnContext:
    facts: dict[str, Any] = {
        "mode": "run",
        "turn": 1,
        "execution_start": 1,
        **GUARD_DEFAULTS,
        **_ROLE_DEFAULTS,
        "verify": "finish",
        "verify_retries": 2,
        "finish_validator": None,
        "metric": None,
        "gate_present": lambda: False,
        "tree_sha": lambda: "",
        "tree_green": lambda: None,
        "budget_remaining": lambda: None,
        "operator_wait_s": lambda: 0.0,
        "open_subtasks": list,
        "end_rejected": _never_rejected,
        "standing_absorb": _no_standing_task,
    }
    facts.update(overrides)
    return advice.TurnContext(**facts)

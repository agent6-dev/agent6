# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""The CLI adapter for `agent6 run --parallel` and the parent `/parallel` dispatch.

The CLI checks the `--parallel` spec and supplies `ui.spawn.spawn_child` to the
`ChildRuntime` in `agent6.app.parallel.child_runtime`.
"""

from __future__ import annotations

from agent6 import directive
from agent6.app.parallel import child_runtime as app_child_runtime
from agent6.config import model as config_model
from agent6.config import validation
from agent6.models import validate
from agent6.ui import spawn as ui_spawn
from agent6.ui.cli import common


def child_runtime() -> app_child_runtime.ChildRuntime:
    """Return the child runtime with the CLI's detached spawn.

    Injected so `agent6.app` never imports `agent6.ui`.

    Returns:
        The CLI's child runtime.
    """
    return app_child_runtime.ChildRuntime(spawn=ui_spawn.spawn_child)


def spec_refusal(cfg: config_model.Config, spec: str) -> str | None:
    """Return why a `--parallel` spec cannot run, before any session exists.

    A model the cache cannot check warns and proceeds.

    Args:
        cfg: The effective config.
        spec: The `--parallel` child spec.

    Returns:
        The refusal: a bad count, an oversized request, or a selector
        that names no model; None when the spec can run.
    """
    try:
        settings = app_child_runtime.child_settings(cfg, directive.parse_spec(spec))
    except (validation.ConfigError, directive.DirectiveError) as exc:
        return str(exc)
    verdict = validate.validate_spec_models(
        [chosen.route if chosen is not None else None for chosen in settings], cfg
    )
    if verdict.refused:
        return validate.refusal_message(verdict, directive=False)
    if verdict.warned:
        common.warn(f"{validate.warning_message(verdict)}")
    return None

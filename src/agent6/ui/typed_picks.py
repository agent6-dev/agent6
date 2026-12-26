# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""What a typed `/model`, `/effort` or `/preset` does, for every front-end that takes the line.

In a running session the model and the effort are a request that the loop takes before its next
model call. Between two executions each word sets the pick that the picker of the place holds, and
the next message carries it as its flag.
"""

from __future__ import annotations

import contextlib
import dataclasses
import pathlib
from collections.abc import Callable
from typing import get_args

from agent6 import kinds
from agent6.app.session import setup as session_setup
from agent6.config import model as config_model
from agent6.config import validation
from agent6.models import choices, validate
from agent6.sessions import ipc_requests, manifest
from agent6.viewmodel import format


def effort_refusal(level: str) -> str:
    """Return why `/effort` takes no such level, or "" for one that `--effort` takes."""
    levels: tuple[str, ...] = get_args(kinds.EffortSetting)
    if level in levels:
        return ""
    return f"{level!r}: /effort takes {', '.join(levels[:-1])} or {levels[-1]}"


def _recorded_pick(session_dir: pathlib.Path, name: str) -> tuple[bool, str]:
    """Return the line of what a session runs under, as its record holds it.

    Args:
        session_dir: The session.
        name: `model`, `effort` or `preset`.

    Returns:
        True and `NAME: VALUE`; False and why the record cannot be read.
    """
    try:
        record = manifest.read_manifest(session_dir)
    except manifest.ManifestError as exc:
        return False, str(exc)
    driver = record.models.driver
    if name == "model":
        value = format.format_driver(format.format_model_route(driver), record.picked_role)
    elif name == "effort":
        value = (driver.effort if driver is not None else "") or "auto"
    else:
        value = record.harness.preset
    return True, f"{name}: {value or 'none'}"


def live_pick(
    session_dir: pathlib.Path,
    name: str,
    value: str,
    *,
    cwd: pathlib.Path,
    config_paths: tuple[pathlib.Path, ...],
    choose: Callable[[str, str], None] | None = None,
) -> tuple[bool, str]:
    """Show what a live session runs under, or queue a pick of its model or its effort.

    The credential, the temperature and the price need the loop, which writes a row for a refusal.

    Args:
        session_dir: The live session.
        name: `model`, `effort` or `preset`.
        value: The value as typed; "" shows the present one.
        cwd: The session's repository, whose layered config names the roles.
        config_paths: The front-end's `--config` files.
        choose: Takes the pick of a front-end that has a way of its own; None queues it.

    Returns:
        Whether the pick was taken or the value shown, and what to say.
    """
    if not value:
        return _recorded_pick(session_dir, name)
    if name == "preset":
        return False, (
            "/preset applies at a start, and the session is running: stop it, then resume it with"
            f" --preset {value}, or type /preset {value} before its next message"
        )
    if name == "effort":
        refusal = effort_refusal(value)
    else:
        preset: str | kinds.RankedPreset = ""
        with contextlib.suppress(manifest.ManifestError):
            preset = manifest.read_manifest(session_dir).harness.ranked_preset
        refusal = validate.selector_refusal(cwd, value, config_paths, preset=preset)
    if refusal:
        return False, refusal
    if choose is not None:
        choose(name, value)
    else:
        ipc_requests.request_driver(session_dir, **{name: value})
    return True, f"{name} {value}: applies before the next model call"


@dataclasses.dataclass(frozen=True, slots=True)
class NextPick:
    """The outcome of a line that picks for the next execution.

    Attributes:
        did: False for a refused line, which its composer keeps.
        said: The refusal, or the line of the pick or of the present value.
        picks: What the pickers of the place hold after it.
        label: What the picker of the word shows then; "" after a refusal.
    """

    did: bool
    said: str
    picks: choices.Picks
    label: str = ""


def next_pick(
    name: str,
    value: str,
    picks: choices.Picks,
    *,
    cwd: pathlib.Path,
    config_paths: tuple[pathlib.Path, ...],
    mode: str = "run",
    session_dir: pathlib.Path | None = None,
) -> NextPick:
    """Set a pick of the next execution, or show what the picker of the word shows.

    Args:
        name: `model`, `effort` or `preset`.
        value: The value as typed; "" shows the present one.
        picks: What the pickers of the place hold.
        cwd: The repository.
        config_paths: The front-end's `--config` files.
        mode: The mode of a new session; a resume keeps the recorded one.
        session_dir: The session that the next message resumes; None for a new one.

    Returns:
        The outcome.
    """
    after = dataclasses.replace(picks, **{name: value}) if value else picks
    if value and (
        refusal := _next_refusal(name, value, after, cwd, config_paths, mode, session_dir)
    ):
        return NextPick(False, refusal, picks)
    if name == "preset":
        rows = [choices.Row("", choices.resume_preset_label(cwd, config_paths, session_dir))]
    elif name == "model":
        rows = choices.model_rows(
            cwd,
            config_paths,
            mode=mode,
            preset=after.preset,
            picked=after.model,
            session_dir=session_dir,
        )
    else:
        rows = choices.effort_rows(
            cwd,
            config_paths,
            mode=mode,
            preset=after.preset,
            model=after.model,
            session_dir=session_dir,
        )
    held: str = getattr(after, name)
    label = next((row.label for row in rows if row.value == held), held)
    said = f"{name} {value}: goes out with the next message" if value else f"{name}: {label}"
    return NextPick(True, said, after, label)


def _next_refusal(
    name: str,
    value: str,
    picks: choices.Picks,
    cwd: pathlib.Path,
    config_paths: tuple[pathlib.Path, ...],
    mode: str,
    session_dir: pathlib.Path | None,
) -> str:
    """Return why a start refuses a new pick among its flags, by the functions that it checks with.

    A provider without its key refuses the start itself: it says nothing on the pick.

    Args:
        name: The word that was typed.
        value: Its value.
        picks: The picks, the new one included.
        cwd: The repository.
        config_paths: The front-end's `--config` files.
        mode: The mode of a new session.
        session_dir: The session that the next message resumes; None for a new one.

    Returns:
        The flag's own refusal, or "".
    """
    typed = (
        config_model.effort_prefix_refusal(value, typed="/model", effort="/effort")
        if name == "model"
        else effort_refusal(value)
        if name == "effort"
        else ""
    )
    if typed:
        return typed
    preset: str | kinds.RankedPreset = picks.preset
    driver: str | kinds.SessionDriver = picks.model
    try:
        if session_dir is not None:
            record = manifest.read_manifest(session_dir)
            mode = record.session_mode()
            preset, driver = (
                preset or record.harness.ranked_preset,
                driver or record.recorded_driver,
            )
        cfg = session_setup.load_session_config(
            cwd,
            config_paths,
            mode=mode,
            preset=preset,
            model=driver,
            effort=picks.effort_flag,
            sets_git_policy=False,
        ).config
    except (manifest.ManifestError, validation.ConfigError) as exc:
        return str(exc)
    if name != "model":
        return ""
    own = kinds.session_kind(mode).role
    verdict = validate.validate_configured_model(cfg, own)
    if not verdict.refused:
        return ""
    if session_setup.route_text(value):
        return validate.flag_model_refusal(verdict, cfg, own, value)
    return validate.configured_model_refusal(verdict, cfg, own)

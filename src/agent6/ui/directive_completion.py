"""Complete the argument under the caret according to the command registry."""

from __future__ import annotations

import contextlib
import dataclasses
import pathlib
import re
from typing import get_args

from agent6 import directive, kinds
from agent6.config import layer, layer_presets, validation
from agent6.models import choices
from agent6.sessions import lineage, manifest, process, shells


def stoppable_ids(session_dir: pathlib.Path) -> tuple[str, ...]:
    """Return the ids of the session's live and queued children and its live execution's commands.

    Args:
        session_dir: The session.

    Returns:
        The live children, the queued children, then the commands the live worker's execution
        started that have no recorded end.
    """
    live = tuple(
        child.name
        for child in lineage.children_of(session_dir)
        if process.read_live_worker_identity(child) is not None
    )
    # A dead parent starts none of the children its records still hold as queued.
    worker = process.read_live_worker_identity(session_dir)
    waiting = lineage.queued_children_of(session_dir) if worker is not None else ()
    queued = tuple(child.name for child in waiting)
    # A start record that an earlier execution left has no end until the next one builds its tools.
    commands = (
        shells.unfinished_ids(session_dir / shells.SHELLS_DIR, worker.execution)
        if worker is not None and worker.execution
        else ()
    )
    return live + queued + commands


def complete_arguments(
    kind: str,
    *,
    cwd: pathlib.Path,
    config_paths: tuple[pathlib.Path, ...],
    session_dir: pathlib.Path | None,
    preset: str = "",
) -> tuple[str, ...]:
    """Return the choices for a completion kind.

    Args:
        kind: The registry's completion kind.
        cwd: The repository.
        config_paths: The invocation's `--config` files.
        session_dir: The attached session, absent for new work.
        preset: The preset picked beside the composer; "" for the one the session's record holds,
            else the config's.

    Returns:
        The choices before filtering, empty for an unknown kind and a config that does not load.
    """
    if kind == "running" and session_dir is not None:
        return stoppable_ids(session_dir)
    if kind == "efforts":
        return get_args(kinds.EffortSetting)
    if kind == "presets":
        return tuple(layer_presets.available_preset_names(cwd, config_paths))
    if kind in ("models", "selectors"):
        recorded = ""
        if session_dir is not None:
            with contextlib.suppress(manifest.ManifestError):
                recorded = manifest.read_manifest(session_dir).harness.ranked_preset
        try:
            effective = layer.load_effective(cwd, config_paths, preset=preset or recorded)
        except validation.ConfigError:
            return ()
        return tuple(choices.selector_choices(effective.config))
    return ()


# What a hint names each kind, and what it says when nothing matches.
HINTS: dict[directive.Completes, tuple[str, str]] = {
    "efforts": ("efforts", "no matching effort"),
    "models": ("models", "no matching role or model id"),
    "presets": ("presets", "no matching preset"),
    "running": ("running", "no matching ids"),
    "selectors": ("models", "no matching role or model id"),
}


@dataclasses.dataclass(frozen=True, slots=True)
class Fragment:
    """The replacement range and its prefix up to the caret."""

    kind: directive.Completes
    start: int
    end: int
    text: str

    def matches(self, values: tuple[str, ...]) -> list[str]:
        """Return matching values with prefix matches first."""
        query = self.text.lower()
        return sorted(
            (v for v in values if query in v.lower()), key=lambda v: not v.lower().startswith(query)
        )


def argument_fragment(text: str, caret: int, mode: directive.Surface) -> Fragment | None:
    """Find the argument under the caret, keeping any effort prefix outside the edit.

    Args:
        text: The full composer line.
        caret: Character offset in the line.
        mode: Which registry rows apply.

    Returns:
        The fragment to replace, or None outside a completable argument.
    """
    first = re.match(r"\s*(/\S+)\s", text)
    if not first or caret < first.end():
        return None
    word = first[1].lower()
    kind = next((c.completes for c in directive.commands_for(mode) if c.name == word), None)
    if not kind:
        return None
    if kind == "models":
        bounds = _model_item(text, caret, word)
        if bounds is None:
            return None
        start, end = bounds
    else:
        start, end = first.end(), len(text)
        if len(text[start:].split()) > 1:
            return None
    while start < end and text[start].isspace():
        start += 1
    while end > start and text[end - 1].isspace():
        end -= 1
    if kind == "models" and (effort := re.match(r"[^/:]*:", text[start:end])):
        start += effort.end()
    if caret < start:
        return None
    return Fragment(kind, start, end, text[start : min(caret, end)])


def _model_item(text: str, caret: int, word: str) -> tuple[int, int] | None:
    """Return the current comma item's bounds before the task separator."""
    start, end = 0, len(text)
    for marker in re.finditer(rf"(?<!\S){re.escape(word)}(?=\s|$)", text, re.I):
        if marker.end() < caret:
            start = marker.end()
        elif marker.start() >= caret:
            end = marker.start()
            break
        else:
            return None
    if separator := re.search(r"(?<!\S)--(?!\S)", text[start:end]):
        end = start + separator.start()
    if caret > end:
        return None
    if any(len(item.split()) > 1 for item in text[start:end].split(",")):
        return None  # a selector is one word: words a space separates are task text
    start = max(start, text.rfind(",", start, caret) + 1)
    end = caret + len(text[caret:end].partition(",")[0])
    if text[start:end].strip().isdecimal():
        return None  # a child count
    return start, end

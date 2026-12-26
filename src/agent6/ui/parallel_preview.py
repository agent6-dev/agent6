# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""Describe an unsent parallel directive without starting work."""

from __future__ import annotations

import contextlib
import dataclasses
import itertools
import pathlib

from agent6 import directive, terminal
from agent6.config import layer, validation
from agent6.sessions import manifest


@dataclasses.dataclass(frozen=True, slots=True)
class ParallelPreview:
    """The lines to display and whether the draft has a complete spec and task."""

    text: str
    ready: bool


def describe(
    text: str,
    cwd: pathlib.Path,
    config_paths: tuple[pathlib.Path, ...] = (),
    *,
    preset: str = "",
    new_work: bool = False,
    session_dir: pathlib.Path | None = None,
) -> ParallelPreview | None:
    """Describe each task and its attempts under the selected child limit.

    Args:
        text: The unsent composer text.
        cwd: The repository.
        config_paths: The explicit config files in load order.
        preset: The selected preset.
        new_work: Each task starts its own parent rather than sharing a child limit.
        session_dir: An existing run, whose recorded driver its children read, and whose recorded
            preset applies where none is selected.

    Returns:
        The requested work, or the error in its spec, a selector or the config. Ordinary text has
        no preview.
    """
    if not directive.is_parallel(text):
        return None
    record = None
    if session_dir is not None:
        with contextlib.suppress(manifest.ManifestError):
            record = manifest.read_manifest(session_dir)
    if record is not None and (refusal := directive.no_children(text, record.mode)):
        return ParallelPreview(refusal, ready=False)
    try:
        tasks = directive.parse_directive(text) or []
        recorded = record.harness.ranked_preset if record is not None else ""
        cfg = layer.load_effective(cwd, config_paths, preset=preset or recorded).config
        if record is not None and record.mode == "run":
            cfg = cfg.with_session_driver("worker", record.recorded_driver)
        groups = directive.parse_specs([t.spec for t in tasks])
        for selector in itertools.chain.from_iterable(groups):
            _, name = directive.split_selector(selector or "")
            # A role the config leaves without a model can still get one from `--model`.
            if name not in cfg.models.roles or cfg.models.resolve(name) is not None:
                cfg.child_settings(selector)
    except (directive.DirectiveError, validation.ConfigError) as exc:
        return ParallelPreview(terminal.scrub_terminal_controls(str(exc)), False)
    limit = cfg.harness.parallel.concurrency
    counts = [len(group) for group in groups]
    total = sum(counts)
    children = "child" if total == 1 else "children"
    noun = "task" if len(tasks) == 1 else "tasks"
    lines = [f"Parallel request: {total} {children} for {len(tasks)} {noun}"]
    if (max(counts) if new_work else total) > limit:
        lines.append(
            f"Each session executes at most {limit} children at once. The rest wait in order."
        )
    for index, (task, count) in enumerate(zip(tasks, counts, strict=True), 1):
        attempts = "attempt" if count == 1 else "attempts"
        lines.append(f"{index}. {count} {attempts} ({task.spec or 'default'}): {task.task}")
    return ParallelPreview(terminal.scrub_terminal_controls("\n".join(lines)), True)

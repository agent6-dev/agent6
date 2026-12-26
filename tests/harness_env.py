# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""Build and rebuild the parts a test's harness builds from its driver."""

from __future__ import annotations

import functools
import inspect
from typing import Any

from agent6.harness import driver_parts, loop, loop_opening, loop_snapshot

# What `driver_parts.assemble` takes beside the harness.
_ASSEMBLED = frozenset(inspect.signature(driver_parts.assemble).parameters) - {"harness"}

# What a first start saw, for a snapshot that a test writes itself.
OBSERVED = loop_snapshot.StartObservations(
    branch="main",
    head_sha="a" * 40,
    file_count=3,
    is_git=True,
    top_level=("src/", "README.md"),
    top_level_omitted=2,
    recent_log="aaaaaaaaa first\n",
    memory_index="- fact: A fact.",
)


def fixed_prompt(
    harness: loop.Harness, observed: loop_snapshot.StartObservations | None = None
) -> loop_opening.Prompt:
    """Stand in for `loop_opening.prepare_prompt` in a test that is not about the prompt.

    A resume renders its prompt from the config and the dispatcher, which a stand-in for either
    does not hold in full.

    Args:
        harness: The execution's harness, unread.
        observed: What the first start saw, handed back as it came.

    Returns:
        The one-word prompt.
    """
    del harness
    return loop_opening.Prompt("system", observed)


def build(**arguments: Any) -> loop.Harness:
    """Build a harness from a helper's table of arguments.

    Args:
        **arguments: The arguments of `driver_parts.assemble` and of `loop.Harness`, together.

    Returns:
        The harness.
    """
    assembled = {key: arguments.pop(key) for key in tuple(arguments) if key in _ASSEMBLED}
    return loop.Harness(
        build_parts=functools.partial(driver_parts.assemble, **assembled), **arguments
    )


def rebuild(wf: loop.Harness, **inputs: Any) -> None:
    """Rebuild a harness's parts with some of what `driver_parts.assemble` takes replaced.

    Args:
        wf: The harness.
        **inputs: The arguments of `assemble` to replace; each other one keeps its value.
    """
    kept = {key: getattr(wf.parts, key) for key in _ASSEMBLED}
    wf.parts = driver_parts.assemble(wf, **(kept | inputs))

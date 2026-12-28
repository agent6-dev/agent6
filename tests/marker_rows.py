# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""Journal rows of a change of the driver, the gate or git's errors, each with its whole line."""

from __future__ import annotations

from typing import Any

_DEEP = {"role": "deep", "provider": "anthropic", "model": "claude-opus-5-6", "effort": "high"}
_BASE = {"role": "worker", "provider": "anthropic", "model": "claude-base", "effort": None}
_PIN = {"kind": "pin", "error": "over the 8000-char pin cap"}
_COLD = "Cold start: route changed from anthropic/claude-base to anthropic/claude-opus-5-6."

ROWS: tuple[tuple[dict[str, Any], str], ...] = (
    (
        {"type": "driver.set", "mode": "run", **_DEEP, "was": _BASE},
        "now anthropic/claude-opus-5-6 (deep), effort high"
        " (was anthropic/claude-base, effort auto)",
    ),
    ({"type": "compact.cold_start", "message": _COLD}, _COLD),
    (
        {"type": "directive.refused", "text": "keep it", **_PIN},
        "pin request refused (keep it): over the 8000-char pin cap",
    ),
    (
        {"type": "directive.refused", "text": "", **_PIN},
        "pin request refused: over the 8000-char pin cap",
    ),
    (
        {
            "type": "verify.resolved",
            "turn": 2,
            "source": "AGENTS.md",
            "command": ["make", "test"],
        },
        "verify gate adopted from AGENTS.md: make test",
    ),
    (
        {
            "type": "verify.resolved",
            "turn": 3,
            "source": "unadopted",
            "command": [],
            "dropped": ["make", "test"],
            "why": "it cannot run",
        },
        "WARNING: verify gate dropped (it cannot run): make test",
    ),
    (
        {"type": "verify.scoped", "paths": ["tests/a.py", "tests/b.py"]},
        "WARNING: verify gate overran; it now runs 2 test files",
    ),
    (
        {"type": "verify.swapped", "was": ["make", "test"], "now": None},
        "verify gate changed on resume: was make test, now none",
    ),
    (
        {
            "type": "git.errors",
            "command": "git add",
            "errors": ["filter failed 1", "filter failed"],
        },
        "WARNING: git add succeeded with errors: filter failed 1; filter failed",
    ),
)
IDS = [
    "driver",
    "cold-start",
    "refused",
    "refused-bare",
    "gate-adopted",
    "gate-dropped",
    "gate-scoped",
    "gate-swapped",
    "git-errors",
]

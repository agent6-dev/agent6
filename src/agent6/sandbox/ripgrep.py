# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""Find `rg`: the one a release wheel bundles, else the one on PATH.

`ripgrep_fetch.py` fills the folder before that wheel is built; a source install has none.
"""

from __future__ import annotations

import pathlib
import shutil

DIR = pathlib.Path(__file__).resolve().parent / "_ripgrep"
ARGS = ("--no-config", "--text")  # no operator config, no binary-file skip


def bundled() -> pathlib.Path | None:
    """Return the wheel's `rg`, or None in an install without one."""
    rg = DIR / "rg"
    return rg if rg.is_file() else None


def path() -> str | None:
    """Return the `rg` agent6's own searches start: the wheel's, else PATH's, else None."""
    rg = bundled()
    return shutil.which("rg") if rg is None else str(rg)

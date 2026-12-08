# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""The installed machines: `<data-dir>/machines/<name>/machine.asm.toml` and its `scripts/`.

`agent6 machine install` copies a bundle there; its install record is `.origin/<name>.toml`.
Any repository runs an installed machine by its name, the name of its folder.
"""

from __future__ import annotations

import pathlib

from agent6 import name_rule, paths

FILE = "machine.asm.toml"


def root() -> pathlib.Path:
    """Return the installed machines' folder, which may not exist yet."""
    return paths.data_dir() / "machines"


def is_installed(file: pathlib.Path) -> bool:
    """Return whether a machine file is an installed machine's; a staging copy's is not."""
    folder = file.resolve().parent
    return (
        file.name == FILE and name_rule.is_valid(folder.name) and folder.parent == root().resolve()
    )


def machine_files() -> list[pathlib.Path]:
    """Return each installed machine's file, by name; a folder the name rule refuses holds none."""
    base = root()
    if not base.is_dir():
        return []
    return sorted(
        d / FILE for d in base.iterdir() if name_rule.is_valid(d.name) and (d / FILE).is_file()
    )

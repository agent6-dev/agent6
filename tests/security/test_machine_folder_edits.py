# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""The edit tools of a machine's state write nothing in the folder that its jail keeps read-only.

At `full` that is the whole first-level folder with the machine's files in it. Only the files were
kept, so an edit could add a script beside them that the jail's list refuses to a command.
"""

from __future__ import annotations

import pathlib
from typing import Any

import pytest

from agent6.app.machine import host_preflight
from agent6.config import model as config_model
from agent6.tools import dispatch, tool_errors


@pytest.fixture
def machine(tmp_path: pathlib.Path) -> pathlib.Path:
    """Write a bundle in `machines/nightly`, a file beside it and one elsewhere."""
    folder = tmp_path.resolve() / "machines/nightly"
    (folder / "scripts").mkdir(parents=True)
    (folder / "nightly.asm.toml").write_text("made up\n", encoding="utf-8")
    (folder.parent / "notes.md").write_text("kept\n", encoding="utf-8")
    (tmp_path / "code.py").write_text("kept\n", encoding="utf-8")
    return folder / "nightly.asm.toml"


def _state(machine: pathlib.Path, isolation: Any) -> dispatch.ToolDispatcher:
    """Return the dispatcher of a `mode = "run"` state at a level, with that level's list."""
    root = machine.parents[2]
    files = host_preflight.machine_protect_paths(machine, root)
    return dispatch.ToolDispatcher(
        root=root,
        config=config_model.Config(),
        isolation=isolation,
        extra_protect_paths=host_preflight.protected_at(isolation, files, root),
    )


def _edit(path: str, kind: str) -> dict[str, Any]:
    old = "" if kind == "create" else "kept"
    return {"path": path, "edits": [{"kind": kind, "old_string": old, "new_string": "changed"}]}


@pytest.mark.parametrize(
    ("path", "kind"),
    [
        ("machines/notes.md", "replace"),
        ("machines/new.md", "create"),
        ("machines/other/new.sh", "create"),
        ("machines/nightly/scripts/new.sh", "create"),
    ],
)
def test_an_edit_in_the_first_level_folder_of_a_machine_is_refused(
    machine: pathlib.Path, path: str, kind: str
) -> None:
    root = machine.parents[2]
    before = sorted(root.rglob("*"))
    with pytest.raises(tool_errors.ToolError) as refused:
        _state(machine, "full").dispatch("apply_edit", _edit(path, kind))
    assert str(refused.value) == (
        f"Refusing to write to a protected path (machine bundle): {path!r} resolves under"
        f" {root / 'machines'}"
    )
    assert sorted(root.rglob("*")) == before
    assert (root / "machines/notes.md").read_text(encoding="utf-8") == "kept\n"


def test_an_edit_elsewhere_and_below_full_works_as_before(machine: pathlib.Path) -> None:
    root = machine.parents[2]
    _state(machine, "full").dispatch("apply_edit", _edit("code.py", "replace"))
    assert (root / "code.py").read_text(encoding="utf-8") == "changed\n"
    _state(machine, "partial").dispatch("apply_edit", _edit("machines/notes.md", "replace"))
    assert (root / "machines/notes.md").read_text(encoding="utf-8") == "changed\n"
    with pytest.raises(tool_errors.ToolError, match="protected path"):
        new = _edit("machines/nightly/scripts/new.sh", "create")
        _state(machine, "partial").dispatch("apply_edit", new)

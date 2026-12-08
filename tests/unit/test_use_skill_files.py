# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""use_skill serves supplementary files through one walked descriptor, with no symlink components.

The containment check and the read are the same lookup, so `reference.md -> secrets.toml`
serves a refusal even when the target sits inside the skill directory.
"""

from __future__ import annotations

import pathlib

import pytest

from agent6.config import model as config_model
from agent6.tools import dispatch, skill_tools, tool_errors


def _skill_context(tmp_path: pathlib.Path) -> tuple[dispatch.ToolContext, pathlib.Path]:
    d = tmp_path / "skills" / "helper"
    d.mkdir(parents=True)
    (d / "SKILL.md").write_text(
        "---\nname: helper\ndescription: Use when testing helper.\n---\n\nBODY\n",
        encoding="utf-8",
    )
    config = config_model.Config.model_validate(
        {"skills": {"extra_dirs": [str(tmp_path / "skills")]}}
    )
    return dispatch.ToolDispatcher(root=tmp_path, config=config).tool_context(), d


def test_serves_a_real_file_and_names_a_missing_one(tmp_path: pathlib.Path) -> None:
    ctx, d = _skill_context(tmp_path)
    sub = d / "notes"
    sub.mkdir()
    (sub / "tips.md").write_text("the tips\n", encoding="utf-8")
    out = skill_tools.use_skill(ctx, {"name": "helper", "file": "notes/tips.md"})
    assert out.content == "the tips\n"
    with pytest.raises(tool_errors.ToolError, match="no such file"):
        skill_tools.use_skill(ctx, {"name": "helper", "file": "notes/absent.md"})
    with pytest.raises(tool_errors.ToolError, match="no such file"):
        skill_tools.use_skill(ctx, {"name": "helper", "file": "notes"})  # a directory


def test_any_symlink_component_is_refused(tmp_path: pathlib.Path) -> None:
    ctx, d = _skill_context(tmp_path)
    secret = tmp_path / "secrets.toml"
    secret.write_text('api_key = "sk-OPERATOR"\n', encoding="utf-8")
    (d / "leak.md").symlink_to(secret)
    (d / "inside.md").symlink_to(d / "SKILL.md")  # target inside: still a link
    for name in ("leak.md", "inside.md"):
        with pytest.raises(tool_errors.ToolError, match="escapes the skill directory"):
            skill_tools.use_skill(ctx, {"name": "helper", "file": name})


def test_traversal_and_absolute_paths_are_refused(tmp_path: pathlib.Path) -> None:
    ctx, _d = _skill_context(tmp_path)
    for path in ("../secrets.toml", "/etc/hostname"):
        with pytest.raises(tool_errors.ToolError, match="escapes the skill directory"):
            skill_tools.use_skill(ctx, {"name": "helper", "file": path})


@pytest.mark.parametrize(
    "path",
    [".origin.toml", ".env", ".git/config", "notes/.draft.md", "./.env", "notes/./.git/HEAD"],
)
def test_a_hidden_file_or_folder_is_refused(tmp_path: pathlib.Path, path: str) -> None:
    """A dot-prefixed entry holds what is not content: the install address, a `.git/config`."""
    ctx, d = _skill_context(tmp_path)
    for name in (".origin.toml", ".env", ".git/config", ".git/HEAD", "notes/.draft.md"):
        (d / name).parent.mkdir(parents=True, exist_ok=True)
        (d / name).write_text("url = https://user:token@example.invalid/x\n", encoding="utf-8")
    with pytest.raises(tool_errors.ToolError, match=r'starts with "\."'):
        skill_tools.use_skill(ctx, {"name": "helper", "file": path})


def test_a_dot_inside_a_name_is_served(tmp_path: pathlib.Path) -> None:
    """Only a leading dot hides a name: `v1.2/notes.md` is an ordinary path."""
    ctx, d = _skill_context(tmp_path)
    (d / "v1.2").mkdir()
    (d / "v1.2" / "notes.md").write_text("NOTES\n", encoding="utf-8")
    out = skill_tools.use_skill(ctx, {"name": "helper", "file": "./v1.2/notes.md"})
    assert out.content == "NOTES\n"


def test_the_size_cap_holds(tmp_path: pathlib.Path) -> None:
    ctx, d = _skill_context(tmp_path)
    (d / "big.md").write_text("x" * 262_145, encoding="utf-8")
    with pytest.raises(tool_errors.ToolError, match="256 KiB cap"):
        skill_tools.use_skill(ctx, {"name": "helper", "file": "big.md"})

# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""Tests for the per-run repo-map prior in `repo_context.py`."""

from __future__ import annotations

import os
import pathlib
import subprocess

import pytest

from agent6.harness.prompt import blocks as prompt_blocks
from agent6.harness.prompt import repo_context
from agent6.vcs.git import read as git_read


def _repo_map(root: pathlib.Path) -> str:
    return repo_context._build_repo_map(git_read.tracked_files(root))


def _init_repo(root: pathlib.Path, files: dict[str, str]) -> None:
    subprocess.run(["git", "init", "-q"], cwd=root, check=True)
    subprocess.run(["git", "config", "user.email", "t@t"], cwd=root, check=True)
    subprocess.run(["git", "config", "user.name", "t"], cwd=root, check=True)
    for rel, body in files.items():
        path = root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(body, encoding="utf-8")
    subprocess.run(["git", "add", "-A"], cwd=root, check=True)
    subprocess.run(["git", "commit", "-qm", "init"], cwd=root, check=True)


def test_repo_map_empty_outside_git(tmp_path: pathlib.Path) -> None:
    assert _repo_map(tmp_path) == ""


def test_repo_map_lists_directories_with_files(tmp_path: pathlib.Path) -> None:
    _init_repo(
        tmp_path,
        {
            "README.md": "x",
            "src/a.py": "x",
            "src/b.py": "x",
            "tests/test_a.py": "x",
        },
    )
    out = _repo_map(tmp_path)
    assert "./" in out
    assert "src/" in out
    assert "tests/" in out
    assert "a.py" in out
    assert "test_a.py" in out


def test_repo_map_truncates_long_file_lists(tmp_path: pathlib.Path) -> None:
    files = {f"pkg/m{i}.py": "x" for i in range(20)}
    _init_repo(tmp_path, files)
    out = _repo_map(tmp_path)
    assert "pkg/" in out
    # Only 6 names shown, rest counted.
    assert "+14 more" in out


@pytest.mark.parametrize("count", [80])
def test_repo_map_caps_total_rows(tmp_path: pathlib.Path, count: int) -> None:
    files = {f"d{i:03d}/x.py": "x" for i in range(count)}
    _init_repo(tmp_path, files)
    out = _repo_map(tmp_path)
    rows = out.splitlines()
    # 60-line cap (LINES) + 1 trailing "more directories" summary line.
    assert len(rows) <= 61
    assert "more directories" in rows[-1]


def test_repo_prior_labels_the_filtered_top_level_listing(tmp_path: pathlib.Path) -> None:
    _init_repo(tmp_path, {"visible.txt": "x", ".hidden": "x"})

    summary = repo_context.load_repo_summary(tmp_path)
    prompt = prompt_blocks.repo_priors_block(summary)

    assert summary.top_level == ("visible.txt",)
    assert "Top-level (dot-prefixed entries omitted):" in prompt


@pytest.mark.parametrize("stem", ["entry-number-", "雪" * 8, "🌍" * 8])
def test_top_level_keeps_the_longest_whole_prefix(tmp_path: pathlib.Path, stem: str) -> None:
    """The marker shares the byte limit and counts only entries the model could see."""
    names = tuple(f"{stem}{i:03d}.txt" for i in range(648))
    for name in names:
        (tmp_path / name).touch()
    (tmp_path / ".private").mkdir()
    hidden = tmp_path / "hidden"
    hidden.mkdir()
    (tmp_path / "alias").symlink_to(hidden)

    summary = repo_context.load_repo_summary(tmp_path, (str(hidden),))
    block = prompt_blocks.repo_priors_block(summary)
    listing = block.split("Top-level (dot-prefixed entries omitted): ")[1].splitlines()[0]
    assert len(listing.encode()) <= 4096
    shown = len(summary.top_level)
    assert summary.top_level == names[:shown]
    omitted = len(names) - shown
    assert summary.top_level_omitted == omitted > 0
    assert listing == ", ".join((*names[:shown], f"... ({omitted} more entries)"))
    longer = ", ".join((*names[: shown + 1], f"... ({omitted - 1} more entries)"))
    assert len(longer.encode()) > 4096


def test_top_level_exact_fit_lists_folders_first_without_a_marker(tmp_path: pathlib.Path) -> None:
    """The trailing slash does not sort a folder after a longer name with the same prefix."""
    for folder in ("b!", "b"):
        (tmp_path / folder).mkdir()
    files = (*(f"a{i:02d}" + "x" * 250 for i in range(16)), "z" * 7)
    for name in files:
        (tmp_path / name).touch()
    summary = repo_context.load_repo_summary(tmp_path)
    assert summary.top_level == ("b/", "b!/", *files)
    listing = ", ".join(summary.top_level)
    assert len(listing.encode()) == 4096
    assert summary.top_level_omitted == 0
    assert f": {listing}\n" in prompt_blocks.repo_priors_block(summary)


def test_repo_map_escapes_a_name_that_is_not_utf8(tmp_path: pathlib.Path) -> None:
    """A latin-1 file name reads escaped in the map; raw, the snapshot's JSON refused the prompt."""
    _init_repo(tmp_path, {"a.py": "", os.fsdecode(b"caf\xe9.txt"): ""})
    repo_map = _repo_map(tmp_path)
    repo_map.encode("utf-8")
    assert '"caf\\udce9.txt"' in repo_map
    prompt = prompt_blocks.repo_priors_block(repo_context.load_repo_summary(tmp_path))
    prompt.encode("utf-8")
    assert prompt.count('"caf\\udce9.txt"') == 2  # the top-level listing and the map

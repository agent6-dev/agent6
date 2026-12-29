# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""The repository block of the system prompt: its header, its top-level listing, its commits."""

from __future__ import annotations

import os
import pathlib
import subprocess

import pytest

from agent6.config import model as config_model
from agent6.harness.prompt import blocks as prompt_blocks
from agent6.harness.prompt import preview, repo_context
from agent6.vcs.git import status_read, tree_read

_SEEN = (
    "<repo-priors>\n"
    "Repository or directory, top-level names and recent commits, as seen at the\n"
    "first start and not read again since:\n"
)
_TOP_LEVEL = (
    "Top-level (dot-prefixed entries and entries the workspace boundary withholds omitted): "
)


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


def test_the_system_prompt_names_no_folder_below_the_top_level(tmp_path: pathlib.Path) -> None:
    """The model reads the tree below with its tools; the prompt names the top level alone."""
    _init_repo(tmp_path, {"README.md": "x", "pkg/deep/m.py": "x"})
    head, branch = status_read.head_commit(tmp_path)
    prompt = preview.system_prompt_for(config_model.Config(), tmp_path)
    assert "pkg/deep" not in prompt and "m.py" not in prompt
    assert (
        f"{_SEEN}"
        f"Repository: branch={branch}, head={head[:12]}, files=2\n"
        f"{_TOP_LEVEL}pkg/, README.md\n"
        f"Recent commits:\n{head[:7]}"
    ) in prompt


def test_unreadable_history_is_not_an_empty_history(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A known HEAD and a failed log read produced conflicting claims about commits."""

    def missing(path: pathlib.Path, n: int) -> str:
        return ""

    _init_repo(tmp_path, {"README.md": "x"})
    monkeypatch.setattr(tree_read, "recent_log", missing)
    prompt = preview.system_prompt_for(config_model.Config(), tmp_path)
    assert "Recent commits:\n(unavailable)" in prompt


def test_the_agents_md_that_a_resume_reads_again_follows_the_first_start(
    tmp_path: pathlib.Path,
) -> None:
    """Its text stood between two facts of the first start, as if it were one of them."""
    _init_repo(tmp_path, {"AGENTS.md": "RULES\n"})
    summary = repo_context.load_repo_summary(tmp_path)
    block = prompt_blocks.repo_priors_block(summary)
    first_start, _, after = block.partition(f"\nRecent commits:\n{summary.recent_log}\n\n")
    assert first_start.startswith(f"{_SEEN}Repository: branch=")
    assert "AGENTS.md (project" not in first_start
    assert after.startswith("AGENTS.md (project conventions):\n")
    assert after.endswith("RULES\n\n\n</repo-priors>\n")


def test_repo_prior_labels_the_filtered_top_level_listing(tmp_path: pathlib.Path) -> None:
    _init_repo(tmp_path, {"visible.txt": "x", ".hidden": "x"})

    summary = repo_context.load_repo_summary(tmp_path)
    prompt = prompt_blocks.repo_priors_block(summary)

    assert summary.top_level == ("visible.txt",)
    assert f"\n{_TOP_LEVEL}visible.txt\n" in prompt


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
    listing = block.split(_TOP_LEVEL)[1].splitlines()[0]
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


@pytest.mark.parametrize(
    "name", ["notes", os.fsdecode(b"caf\xe9"), "a\nb"], ids=["plain", "not utf-8", "line break"]
)
@pytest.mark.parametrize("folder", [True, False])
def test_a_name_hidden_since_the_first_start_leaves_the_saved_listing(
    tmp_path: pathlib.Path, name: str, folder: bool
) -> None:
    """A resume went on naming an entry that `sandbox.hide_paths` hides since the first start."""
    (tmp_path / "README.md").touch()
    entry = tmp_path / name
    entry.mkdir() if folder else entry.touch()
    observed = repo_context.observe_start(tmp_path).model_copy(update={"top_level_omitted": 7})
    assert len(observed.top_level) == 2
    shown = repo_context.load_repo_summary(tmp_path, observed=observed)
    assert shown.top_level == observed.top_level
    hidden = repo_context.load_repo_summary(tmp_path, (str(entry),), observed)
    assert hidden.top_level == ("README.md",)
    assert hidden.top_level_omitted == 7


def test_the_listing_escapes_a_name_that_is_not_utf8(tmp_path: pathlib.Path) -> None:
    """A latin-1 file name reads escaped; raw, the snapshot's JSON refused the prompt."""
    _init_repo(tmp_path, {"a.py": "", os.fsdecode(b"caf\xe9.txt"): ""})
    prompt = prompt_blocks.repo_priors_block(repo_context.load_repo_summary(tmp_path))
    prompt.encode("utf-8")
    assert prompt.count('"caf\\udce9.txt"') == 1

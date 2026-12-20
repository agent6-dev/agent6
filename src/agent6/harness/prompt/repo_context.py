# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""Repo context for the system prompt: AGENTS.md discovery and the repo summary.

The summary holds the header line, the top-level listing, the file map and
recent commits.
"""

from __future__ import annotations

import dataclasses
import os
import pathlib
from collections.abc import Iterable

from agent6 import errors, kinds, path_safety, review_records, terminal
from agent6.vcs import review_rule_reader
from agent6.vcs.git import read as git_read
from agent6.vcs.git import status_read, tree_read

_REPO_MAP_MAX_LINES = 60
_REPO_MAP_MAX_FILES_PER_DIR = 6
_TOP_LEVEL_BYTES = 4096
# AGENTS.md is injected whole; past this size the operator is warned at session start.
AGENTS_MD_WARN_CHARS = 40_000


def ancestor_directories(root: pathlib.Path) -> tuple[pathlib.Path, tuple[pathlib.PurePath, ...]]:
    """Return the git root and its relative directories through the working directory."""
    base, directories = root, [pathlib.PurePath()]
    top = git_read.toplevel(root)
    if top is not None and root.resolve().is_relative_to(top.resolve()):
        base = top.resolve()
        for part in root.resolve().relative_to(base).parts:
            directories.append(directories[-1] / part)
    return base, tuple(directories)


def review_rules(
    root: pathlib.Path, base_tree: str, hide: tuple[str, ...] = ()
) -> review_records.ReviewRules:
    """Load each AGENTS.md blob whole from the base tree, git root through cwd.

    Args:
        root: The review's working directory.
        base_tree: The immutable reviewed base tree.
        hide: `[sandbox].hide_paths`.

    Returns:
        The complete rule set, or an incomplete set with a named reason.
    """
    base, directories = ancestor_directories(root)
    workspace = path_safety.host_workspace(base, hide)
    # A checkout symlink cannot move a denial away from its historical path.
    lexical_hidden = tuple(pathlib.Path(os.path.abspath(p)) for p in hide)  # noqa: PTH100
    workspace = dataclasses.replace(workspace, denied=(*workspace.denied, *lexical_hidden))
    sources: list[review_records.RuleSource] = []
    texts: list[str] = []
    remaining = 64 * 1024
    name = "base tree"
    try:
        for directory in directories:
            name = (directory / "AGENTS.md").as_posix()
            entry = review_rule_reader.rule_blob(workspace, base_tree, name, max_bytes=remaining)
            if entry is None:
                continue
            source, text = entry
            sources.append(source)
            texts.append(f"{name} (blob {source.blob_id}):\n{text}")
            remaining -= source.supplied_bytes
    except (errors.GitError, OSError, UnicodeError) as exc:
        reason = exc.safe_message if isinstance(exc, errors.GitError) else str(exc)
        return review_records.ReviewRules(
            complete=False, reason=f"review rules incomplete: {name}: {reason}"
        )
    return review_records.ReviewRules(tuple(sources), "\n\n".join(texts))


def read_agents_md(
    base: pathlib.Path,
    directories: Iterable[pathlib.PurePath],
    hide: tuple[str, ...],
    *,
    at: str | None = None,
) -> tuple[tuple[str, str], ...]:
    """Return the readable AGENTS.md files of the given directories, in their order.

    A file whose real path leaves the base, or enters `.git` or a hidden path, reads as absent.

    Args:
        base: The git root, or the run's working directory outside git.
        directories: The directories, relative to the base.
        hide: `[sandbox].hide_paths`.
        at: Read this commit's copies, each only where the checkout's path passes the same
            checks; None reads the checkout.

    Returns:
        (name, text) pairs, each name relative to the base.

    Raises:
        GitError: `at` cannot be read or git fails.
    """
    names = [(directory / "AGENTS.md").as_posix() for directory in directories]
    if at is None:
        read = [(name, path_safety.read_workspace_text(base, name, hide)) for name in names]
    else:
        read = [(name, _read_at(base, at, name, hide)) for name in names]
    return tuple((name, text) for name, text in read if text)


def _read_at(base: pathlib.Path, at: str, name: str, hide: tuple[str, ...]) -> str:
    """Return a file's text at a commit, "" when the checkout's path is out of bounds."""
    try:
        path_safety.host_workspace(base, hide).resolve_read(name)
    except (OSError, path_safety.ContainmentError):
        return ""
    return tree_read.read_file_at(base, at, name)


def agents_md_chain(
    root: pathlib.Path, hide: tuple[str, ...] = (), *, at: str | None = None
) -> tuple[tuple[str, str], ...]:
    """Return the readable AGENTS.md files from the git root through `root`, root first.

    Args:
        root: The run's working directory.
        hide: `[sandbox].hide_paths`.
        at: Read this commit's copies; None reads the checkout.

    Returns:
        (name, text) pairs, each name relative to the git root.

    Raises:
        GitError: `at` cannot be read or git fails.
    """
    base, directories = ancestor_directories(root)
    return read_agents_md(base, directories, hide, at=at)


def _joined(start: pathlib.PurePath, sources: tuple[tuple[str, str], ...]) -> str:
    """Return the start chain's texts joined, a file below the root under a heading naming it.

    Args:
        start: The run's working directory, relative to the git root.
        sources: The chain, root first, from `read_agents_md`.

    Returns:
        The texts joined by blank lines.
    """
    parts: list[str] = []
    for name, text in sources:
        directory = pathlib.PurePosixPath(name).parent
        if directory == pathlib.PurePosixPath():
            parts.append(text)
            continue
        label = f"{directory.as_posix()}/"
        if directory.as_posix() == start.as_posix():
            label += " (this run's working directory)"
        parts.append(f"# AGENTS.md in {label}\n\n{text}")
    return "\n\n".join(parts)


def agents_md_text(root: pathlib.Path, hide: tuple[str, ...] = ()) -> str:
    """Return the AGENTS.md text a session at root injects, whole.

    When root sits below a git toplevel, every ancestor file loads from the
    toplevel down; a file below the toplevel carries a heading naming its
    directory.

    Args:
        root: The run's working directory.
        hide: `[sandbox].hide_paths`.

    Returns:
        The files' texts joined by blank lines, "" when none is readable.
    """
    base, directories = ancestor_directories(root)
    return _joined(directories[-1], read_agents_md(base, directories, hide))


def agents_md_notices(root: pathlib.Path, hide: tuple[str, ...] = ()) -> tuple[str, ...]:
    """Return the session-start operator lines about the injected AGENTS.md.

    They name the files loaded when starting from a subdirectory, and warn on an
    oversize total (the text is injected whole; the remedy is trimming the file).

    Args:
        root: The run's working directory.
        hide: `[sandbox].hide_paths`.

    Returns:
        The lines, empty when there is nothing to say.
    """
    out: list[str] = []
    base, directories = ancestor_directories(root)
    sources = read_agents_md(base, directories, hide)
    start = (directories[-1] / "AGENTS.md").as_posix()
    if len(directories) > 1:
        own = any(name == start for name, _ in sources)
        ancestors = [name for name, _ in sources if name != start]
        if ancestors:
            also = " plus this directory's" if own else ""
            location = (
                f", including the repo root's ({base})"
                if "AGENTS.md" in ancestors
                else f" below the repo root ({base})"
            )
            files = f"{len(ancestors)} ancestor AGENTS.md file{'s' if len(ancestors) != 1 else ''}"
            out.append(f"loading {files}{location}{also}")
    total = len(_joined(directories[-1], sources))
    if total > AGENTS_MD_WARN_CHARS:
        out.append(
            f"WARNING: AGENTS.md totals {total // 1000}k chars and rides in the"
            " system prompt of every model call; consider trimming it."
        )
    return tuple(out)


def _build_repo_map(tracked: tuple[str, ...]) -> str:
    """Return the compact `path/  (N files: a, b, ...)` directory map.

    The map is capped at `_REPO_MAP_MAX_LINES` rows plus one summary line past
    the cap, so it never dominates the system prompt.

    Args:
        tracked: The git-tracked paths, resolved once and shared with `file_count`.

    Returns:
        One row per directory, "" for an empty list.
    """
    if not tracked:
        return ""
    by_dir: dict[str, list[str]] = {}
    for rel in tracked:
        # Escaped: a name that is not UTF-8 would fail the snapshot's and the wire's JSON.
        parent, _, name = terminal.printable_name(rel).rpartition("/")
        key = parent or "."
        by_dir.setdefault(key, []).append(name)
    keys = sorted(by_dir.keys(), key=lambda k: (k != ".", k))
    rows: list[str] = []
    for idx, key in enumerate(keys):
        files = sorted(by_dir[key])
        shown = files[:_REPO_MAP_MAX_FILES_PER_DIR]
        suffix = (
            ""
            if len(files) <= _REPO_MAP_MAX_FILES_PER_DIR
            else f", +{len(files) - _REPO_MAP_MAX_FILES_PER_DIR} more"
        )
        rows.append(f"  {key}/  ({len(files)} files: {', '.join(shown)}{suffix})")
        if len(rows) >= _REPO_MAP_MAX_LINES:
            remaining = len(keys) - idx - 1
            if remaining > 0:
                rows.append(f"  ... ({remaining} more directories)")
            break
    return "\n".join(rows)


def top_level_listing(entries: tuple[str, ...], omitted: int) -> str:
    """Render the listing measured against the prompt's byte limit.

    Args:
        entries: The names that fit.
        omitted: The number left out for space.

    Returns:
        The comma-separated names and any omission marker.
    """
    if omitted:
        entries = (*entries, f"... ({omitted} more entries)")
    return ", ".join(entries)


def _top_level(workspace: path_safety.Workspace) -> tuple[tuple[str, ...], int]:
    """Make room for the count only if the full listing overflows.

    Args:
        workspace: The root and its hidden paths.

    Returns:
        The longest prefix of whole entries that fits and the remaining count.
    """
    entries = sorted(
        (not p.is_dir(), terminal.printable_name(p.name))
        for p in workspace.root.iterdir()
        if not p.name.startswith(".") and not workspace.is_denied(p.resolve())
    )
    shown: list[str] = []
    size = 0
    for is_file, name in entries:
        entry = name if is_file else name + "/"
        size += len(entry.encode()) + (2 if shown else 0)
        if size > _TOP_LEVEL_BYTES:
            break
        shown.append(entry)
    omitted = len(entries) - len(shown)
    while omitted and len(top_level_listing(tuple(shown), omitted).encode()) > _TOP_LEVEL_BYTES:
        shown.pop()
        omitted += 1
    return tuple(shown), omitted


def load_repo_summary(root: pathlib.Path, hide: tuple[str, ...] = ()) -> kinds.RepoSummary:
    """Build the workspace's `RepoSummary`, shared by every mode.

    Outside a git repository (`agent6 ask` runs anywhere; run and plan refuse up
    front) the git-derived fields stay empty and the top-level listing is the
    model's starting point. There is no recursive walk substitute: an unbounded
    crawl of an arbitrary directory is what the tracked-files count avoids.

    Args:
        root: The workspace directory.
        hide: `[sandbox].hide_paths`, omitted from file counts, listings and AGENTS.md reads.

    Returns:
        The layout, AGENTS.md, recent commits and the repo map.
    """
    in_git = git_read.is_git_repo(root)
    head_sha, branch = status_read.head_commit(root) if in_git else ("", "")
    base, directories = ancestor_directories(root)
    sources = read_agents_md(base, directories, hide)
    workspace = path_safety.host_workspace(root, hide)
    top, omitted = _top_level(workspace)
    # An unfiltered rglob would count .git/.venv/build junk and walk the tree every startup.
    tracked = tuple(
        name
        for name in (git_read.tracked_files(root) if in_git else ())
        if not workspace.is_denied((root / name).resolve())
    )
    return kinds.RepoSummary(
        root=root,
        branch=branch,
        head_sha=head_sha,
        file_count=len(tracked),
        top_level=top,
        top_level_omitted=omitted,
        agents_md=_joined(directories[-1], sources),
        agents_md_files=tuple(name for name, _ in sources),
        recent_log=tree_read.recent_log(root, n=20) if in_git else "",
        repo_map=_build_repo_map(tracked),
        is_git=in_git,
    )

# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""Content handlers: agent6_docs, read_file, list_dir, apply_edit and apply_patch.

All run in-process, never through the jail, so the write handlers carry their own
protected-path guard (`refuse_protected_writes`): `.git` under `protect_git`, an in-repo
virtualenv or installed-package tree, and the operator's `extra_protect_paths`.
"""

from __future__ import annotations

import json
import os
import pathlib
import stat
from typing import TYPE_CHECKING, Any, Literal

from agent6 import media, path_safety, terminal
from agent6.config import model as config_model
from agent6.tools import (
    docs_bundle,
    edit_diag,
    media_files,
    patch_apply,
    results,
    schema,
    tool_errors,
)

if TYPE_CHECKING:
    from agent6.tools import dispatch

# What read_file pulls into memory; a bigger file returns its capped prefix with truncated=True.
MAX_READ_CHARS = 5_000_000


def agent6_docs(ctx: dispatch.ToolContext, raw: dict[str, Any]) -> results.ToolResult:
    """Return the index of agent6's bundled docs, or one page of a doc.

    A page holds whole lines from `start_line`, at most `limit` of them and `DOCS_PAGE_BYTES`.

    Args:
        ctx: Unused for bundled docs.
        raw: The tool call's arguments.

    Returns:
        The index when no name is given, else the page.

    Raises:
        ToolError: The name is not a bundled doc.
    """
    args = schema.Agent6DocsInput.model_validate(raw)
    available = docs_bundle.list_agent6_docs()
    if not args.name:
        return results.DocsIndexResult(available=tuple(available))
    content = docs_bundle.read_agent6_doc(args.name)
    if content is None:
        raise tool_errors.ToolError(
            f"unknown agent6 doc {args.name!r}; available: {', '.join(available) or '(none)'}"
        )
    lines = content.splitlines(keepends=True)
    first = args.start_line - 1
    end = len(lines) if args.limit is None else min(len(lines), first + args.limit)
    last, used = first, 0
    while last < end:
        # The quotes json.dumps adds are not part of the line.
        used += len(json.dumps(lines[last], ensure_ascii=False).encode()) - 2
        # The first line always goes in, so every page moves on.
        if last > first and used > schema.DOCS_PAGE_BYTES:
            break
        last += 1
    return results.DocsContentResult(
        name=args.name,
        content="".join(lines[first:last]),
        start_line=args.start_line,
        lines_returned=last - first,
        lines_total=len(lines),
    )


def resolve_read_path(
    ws: path_safety.Workspace, path: str, kind: Literal["file", "directory"]
) -> path_safety.SafePath:
    """Resolve a tool's path and check its kind after containment.

    Args:
        ws: The workspace to read from.
        path: The requested path, kept as given in errors.
        kind: The kind the tool accepts.

    Returns:
        The contained path.

    Raises:
        ToolError: The path is missing, cannot be inspected or has the wrong kind.
    """
    sp = ws.resolve_read(path)
    if not sp.rel_path.parts and sp.base != ws.root:
        # An exact grant can be a file. Use its resolved name as the no-follow leaf.
        sp = path_safety.contain(sp.base.parent, sp.base.name)
    parent = path_safety.contain(sp.base, sp.rel_path.parent)
    try:
        fd = path_safety.open_contained(parent, path_safety.directory_lookup_flags())
        try:
            mode = os.lstat(sp.rel_path.name or ".", dir_fd=fd).st_mode
        finally:
            os.close(fd)
    except (FileNotFoundError, NotADirectoryError, path_safety.NotDirectoryError) as exc:
        raise tool_errors.ToolError(f"No such {kind}: {path}") from exc
    except OSError as exc:
        raise tool_errors.ToolError(f"{path}: {exc.strerror}") from exc
    if stat.S_ISLNK(mode):
        raise tool_errors.ToolError(f"Path became a symlink while it was being used: {path}")
    matches = stat.S_ISREG(mode) if kind == "file" else stat.S_ISDIR(mode)
    if not matches:
        raise tool_errors.ToolError(f"Not a {kind}: {path}")
    return sp


def read_file(
    ctx: dispatch.ToolContext, raw: dict[str, Any]
) -> results.ReadFileResult | results.ReadMediaResult:
    """Read bounded text or deliver one inspected static image or PDF.

    Args:
        ctx: The run's workspace boundary.
        raw: The tool call's arguments.

    Returns:
        Text with line counts, or media with a separate in-memory attachment.

    Raises:
        ToolError: The path is not a file, or its content or range is unsupported.
    """
    args = schema.ReadFileInput.model_validate(raw)
    sp = resolve_read_path(ctx.workspace, args.path, "file")
    data = path_safety.read_bytes_contained(sp, limit_bytes=media.DOCUMENT_MAX_BYTES + 1)
    if data.startswith((b"%PDF-", b"\x89PNG\r\n\x1a\n", b"\xff\xd8", b"GIF87a", b"GIF89a")) or (
        data.startswith(b"RIFF") and data[8:12] == b"WEBP"
    ):
        return results.ReadMediaResult(
            media_files.inspect_media(data, args.path, start_line=args.start_line)
        )
    del data
    try:
        # One char past the cap detects the overflow; pagination works on the capped prefix.
        full = path_safety.read_contained(sp, limit_chars=MAX_READ_CHARS + 1)
    except UnicodeDecodeError as exc:
        raise tool_errors.ToolError(f"File is not UTF-8 text: {args.path}") from exc
    read_truncated = len(full) > MAX_READ_CHARS
    if read_truncated:
        full = full[:MAX_READ_CHARS]
    # Some binary payloads decode as UTF-8; a NUL byte is what binary means in practice.
    if "\x00" in full:
        raise tool_errors.ToolError(f"File is binary (contains NUL bytes): {args.path}")
    # One split owns every line count, so a full read and a later page of the file agree.
    lines = full.splitlines(keepends=True)
    if args.start_line == 1 and args.limit is None:
        return results.ReadFileResult(
            content=full,
            size=len(full.encode("utf-8")),
            lines_total=len(lines),
            truncated=read_truncated,
        )
    first = args.start_line - 1  # 1-based on the wire, 0-based slice
    end = len(lines) if args.limit is None else min(len(lines), first + args.limit)
    sliced = lines[first:end]
    slice_text = "".join(sliced)
    return results.ReadFileResult(
        content=slice_text,
        size=len(slice_text.encode("utf-8")),
        lines_total=len(lines),
        start_line=args.start_line,
        lines_returned=len(sliced),
        truncated=read_truncated,
    )


def list_dir(ctx: dispatch.ToolContext, raw: dict[str, Any]) -> results.ListDirResult:
    """List a directory's entries, sorted, capped at `LIST_DIR_CAP`.

    Args:
        ctx: The run's workspace boundary.
        raw: The tool call's arguments.

    Returns:
        The visible names (directories with a trailing slash), how many entries are hidden,
        and whether the list was cut.

    Raises:
        ToolError: The path is not a directory.
    """
    args = schema.ListDirInput.model_validate(raw)
    sp = resolve_read_path(ctx.workspace, args.path, "directory")
    listing = sorted(path_safety.list_contained(sp), key=lambda e: e.name)
    # A hidden entry is dropped from the names but counted, so the listing stays true.
    visible = [e for e in listing if not ctx.workspace.is_denied(sp.abs_path / e.name)]
    # Escaped: a name that is not UTF-8 would fail the snapshot's and the wire's JSON.
    names = ((terminal.printable_name(e.name), e.is_dir) for e in visible[: schema.LIST_DIR_CAP])
    return results.ListDirResult(
        entries=tuple(name + "/" if is_dir else name for name, is_dir in names),
        hidden=len(listing) - len(visible),
        truncated=len(visible) > schema.LIST_DIR_CAP,
    )


def _under_project_dir(path: pathlib.Path, dir_name: str) -> bool:
    """Return whether the workspace-relative path is the top-level directory or lies under it."""
    return path_safety.path_within(path, pathlib.Path(dir_name))


def _refuse_protected_write(
    candidate: str, dir_name: str, *, why: str, resolved: path_safety.SafePath | None = None
) -> None:
    """Refuse an in-process edit into the workspace's own top-level directory.

    The edit tools write outside the jail, so without this an LLM could rewrite `.git/hooks/*`
    or `.git/config` and get code executed on the next `git` invocation; the `full` jail's
    read-only bind of `.git` never covers an in-process write. A nested `.git` (a vendored
    repo, a submodule gitlink) is content. Reads stay allowed. Both the raw candidate and the
    post-symlink relative path are checked, so `./decoy -> .git` cannot launder a write.

    Args:
        candidate: The path the model gave.
        dir_name: The top-level directory refused.
        why: The reason named in the refusal.
        resolved: The contained path, when the caller has resolved it.

    Raises:
        ToolError: The candidate or its resolution lies under the directory.
    """
    if _under_project_dir(pathlib.Path(candidate), dir_name):
        raise tool_errors.ToolError(f"Refusing to write under {dir_name}/ ({why}): {candidate!r}")
    if resolved is not None and _under_project_dir(resolved.rel_path, dir_name):
        raise tool_errors.ToolError(
            f"Refusing to write under {dir_name}/ ({why}) via symlink: {candidate!r} "
            f"resolves to {resolved.rel_path!s}"
        )


def _refuse_env_write(candidate: str, resolved: path_safety.SafePath) -> None:
    """Refuse an in-process edit into an in-repo virtualenv or installed-package tree.

    These are the operator's environment, not source: a run rewriting an editable-install
    `.pth` to make a verify pass corrupts the venv, and the damage never shows in the diff
    because venvs are gitignored. A directory holding `pyvenv.cfg` is a virtualenv root; a
    `site-packages` ancestor is an installed tree. Reads stay allowed. The check walks the
    post-symlink path so a decoy symlink cannot launder the write.

    Args:
        candidate: The path the model gave.
        resolved: The contained path.

    Raises:
        ToolError: The path lies inside a virtualenv or a `site-packages` tree.
    """
    ancestors = [resolved.abs_path, *resolved.abs_path.parents]
    for anc in ancestors:
        if path_safety.fold_name(anc.name) == "site-packages":
            raise tool_errors.ToolError(
                f"Refusing to write into an installed-package tree (site-packages): "
                f"{candidate!r}. Installed packages are environment, not source; "
                f"editing them corrupts the operator's virtualenv."
            )
    # Ancestors only: the target itself is the file being written.
    for anc in resolved.abs_path.parents:
        try:
            if (anc / "pyvenv.cfg").is_file():
                raise tool_errors.ToolError(
                    f"Refusing to write inside a virtualenv ({anc.name}/): {candidate!r}. "
                    f"A venv is environment, not source; editing it corrupts the "
                    f"operator's setup and never shows in the run's diff."
                )
        except OSError:
            continue


def refuse_protected_writes(
    path: str,
    config: config_model.Config,
    extra_protect_paths: tuple[pathlib.Path, ...],
    resolved: path_safety.SafePath | None = None,
) -> None:
    """Refuse an in-process edit into a protected location, at both isolation levels.

    `.git` under `protect_git`, a virtualenv or installed-package tree, and the extra protect
    paths (a machine bundle's `.asm.toml` and `scripts/`), which the jail marks read-only for
    `run_command` but an in-process edit would otherwise rewrite.

    Args:
        path: The path the model gave.
        config: The run's config.
        extra_protect_paths: The operator's and the machine's protected paths.
        resolved: The contained path, when the caller has resolved it.

    Raises:
        ToolError: The path lies in a protected location.
    """
    if config.protects_git:
        _refuse_protected_write(path, ".git", why="git history/metadata", resolved=resolved)
    if resolved is not None:
        _refuse_env_write(path, resolved)
    if resolved is not None and extra_protect_paths:
        target = resolved.abs_path
        for prot in extra_protect_paths:
            if path_safety.path_within(target, prot):
                raise tool_errors.ToolError(
                    f"Refusing to write to a protected path (machine bundle): {path!r} "
                    f"resolves under {prot}"
                )


def _existing_text(sp: path_safety.SafePath, rel_path: str) -> str | None:
    """Return the file's current text, or None when it does not exist yet.

    Args:
        sp: The contained path.
        rel_path: The path the model gave, named in the errors.

    Returns:
        The whole text, or None when there is no file yet.

    Raises:
        ToolError: The path exists but is not a file (an OSError would leak the host path into
            the transcript), or the file is larger than the edit tools take.
    """
    if not sp.abs_path.exists():
        return None
    if not sp.abs_path.is_file():
        raise tool_errors.ToolError(f"Not a file: {rel_path}")
    # Refused rather than truncated: a partial read must never become a whole-file write.
    text = path_safety.read_contained(sp, limit_chars=MAX_READ_CHARS + 1)
    if len(text) > MAX_READ_CHARS:
        raise tool_errors.ToolError(
            f"{rel_path} is larger than the edit tools take ({MAX_READ_CHARS:,} chars);"
            " change it with run_command"
        )
    return text


def _preview(
    sp: path_safety.SafePath,
    path: str,
    existing: str | None,
    new_content: str,
    *,
    applied: list[str] | None = None,
    deleting: bool = False,
    healed: tuple[str, ...] = (),
) -> results.PreviewResult:
    """Return the dry-run result, its byte counts measured as the write would land on disk."""
    like = None if existing is None else path_safety.read_bytes_contained(sp)
    return edit_diag.preview_result(
        path,
        existing,
        new_content,
        bytes_before=0 if like is None else len(like),
        bytes_after=len(path_safety.disk_bytes(new_content, like=like)),
        applied=applied,
        deleting=deleting,
        healed=healed,
    )


def _change_path(ws: path_safety.Workspace, sp: path_safety.SafePath) -> str:
    """Return the path a write is recorded under.

    A path under a write grant is relative to that grant, so only its absolute form names
    the file.

    Args:
        ws: The workspace.
        sp: The contained path.

    Returns:
        The workspace-relative path, or the absolute path of a file outside the workspace.
    """
    return str(sp.rel_path) if sp.base == ws.root else str(sp.abs_path)


def apply_edit(ctx: dispatch.ToolContext, raw: dict[str, Any]) -> results.ToolResult:
    """Apply string replacements or a whole-file write to one file.

    Args:
        ctx: The workspace, write policy and optional symbol index.
        raw: The tool call's arguments.

    Returns:
        The edits applied, or the preview when `preview` is set.

    Raises:
        ToolError: The path is protected, a create targets an existing file, a replace targets
            a missing one, an `old_string` is absent or not unique, or nothing would be written.
    """
    args = schema.ApplyEditInput.model_validate(raw)
    refuse_protected_writes(args.path, ctx.config, ctx.extra_protect_paths)
    sp = ctx.workspace.resolve_write(args.path)
    refuse_protected_writes(args.path, ctx.config, ctx.extra_protect_paths, sp)
    applied: list[str] = []
    existing = _existing_text(sp, args.path)
    new_content = existing
    for i, edit in enumerate(args.edits):
        if edit.kind in schema.WHOLE_FILE_KINDS:
            if edit.kind == "create" and existing is not None:
                raise tool_errors.ToolError(
                    f"create requested but file already exists: {args.path}"
                    ' (kind="overwrite" replaces it whole)'
                )
            new_content = edit.new_string
            applied.append(edit.kind)
        else:
            if new_content is None:
                raise tool_errors.ToolError(
                    f"replace requested but file does not exist: {args.path}"
                )
            first = new_content.find(edit.old_string)
            if first == -1:
                # A uniform indent shift is healed; anything else gets the closest on-disk text.
                fuzzy = edit_diag.indent_tolerant_replacement(
                    new_content, edit.old_string, edit.new_string
                )
                if fuzzy is not None:
                    new_content = fuzzy
                    applied.append("replace~indent")
                    continue
                raise tool_errors.ToolError(
                    edit_diag.edit_mismatch_error(args.path, i, new_content, edit.old_string)
                )
            second = new_content.find(edit.old_string, first + 1)
            if second != -1:
                detail = (
                    "overlapping matches"
                    if second < first + len(edit.old_string)
                    else f"{new_content.count(edit.old_string)} matches"
                )
                raise tool_errors.ToolError(
                    f"old_string is not unique in {args.path} "
                    f"(edit #{i}, {detail}); add more surrounding "
                    f"context to make it unique"
                )
            new_content = new_content.replace(edit.old_string, edit.new_string, 1)
            applied.append("replace")
    if new_content is None:
        raise tool_errors.ToolError("No content to write")
    if args.preview:
        return _preview(sp, args.path, existing, new_content, applied=applied)
    path_safety.write_contained(sp, new_content)
    if ctx.built_index is not None:
        ctx.built_index.mark_changed(sp.abs_path)
    changes = (results.FileChange(_change_path(ctx.workspace, sp), existing, new_content),)
    fits = results.within_diff_budget(changes)
    return results.EditResult(
        applied=tuple(applied),
        path=changes[0].path,
        created=existing is None,
        changes=changes if fits else (),
        diff_omitted=not fits,
    )


def _first_repeated(paths: list[pathlib.Path]) -> pathlib.Path | None:
    """Return the first path two sections of one patch both target, or None."""
    seen: set[pathlib.Path] = set()
    for path in paths:
        if path in seen:
            return path
        seen.add(path)
    return None


def _stage_patch_section(
    ws: path_safety.Workspace,
    config: config_model.Config,
    extra_protect_paths: tuple[pathlib.Path, ...],
    *,
    path_arg: str,
    section: str,
) -> tuple[path_safety.SafePath, str, str | None, str | None, tuple[str, ...]]:
    """Resolve, security-check and apply one single-file patch section in memory.

    Args:
        ws: The workspace the path resolves in.
        config: The run's config.
        extra_protect_paths: The operator's and the machine's protected paths.
        path_arg: The explicit `path` argument, or "" to take the patch header's.
        section: The section's text.

    Returns:
        The contained path, the target as named, the existing text (None for a new file), the
        new text (None when the section deletes the file), and the healed hunks.

    Raises:
        ToolError: The header names no path, the target is protected, an explicit `path`
            disagrees with the header, the patch does not apply, or a delete targets no file.
    """
    # The target is resolved and protected-path-checked either way, so deriving it never widens.
    try:
        derived_path = patch_apply.patch_target_path(section)
    except patch_apply.PatchError as exc:
        raise tool_errors.ToolError(
            f"apply_patch failed for {path_arg or '<unknown>'}: {exc}"
        ) from exc
    target = path_arg or derived_path
    # Security checks on the write location come before the header-agreement check.
    refuse_protected_writes(target, config, extra_protect_paths)
    sp = ws.resolve_write(target)
    refuse_protected_writes(target, config, extra_protect_paths, sp)
    if path_arg and path_arg != derived_path:
        raise tool_errors.ToolError(
            f"apply_patch: `path` argument {path_arg!r} disagrees with the patch "
            f"header path {derived_path!r}; emit them consistently or omit `path`"
        )
    existing = _existing_text(sp, target)
    try:
        applier = (
            patch_apply.apply_v4a_text
            if patch_apply.is_v4a_patch(section)
            else patch_apply.apply_patch_text
        )
        _, new_content, healed = applier(section, existing)
    except patch_apply.PatchError as exc:
        raise tool_errors.ToolError(f"apply_patch failed for {target}: {exc}") from exc
    if new_content is None and existing is None:
        raise tool_errors.ToolError(f"cannot delete {target}: not a file")
    return sp, target, existing, new_content, healed


def apply_patch(ctx: dispatch.ToolContext, raw: dict[str, Any]) -> results.ToolResult:
    """Apply a unified or V4A patch over one or more files, all or nothing.

    Nothing is written until every section applied cleanly in memory.

    Args:
        ctx: The workspace, write policy and optional symbol index.
        raw: The tool call's arguments.

    Returns:
        The bytes written per file and the files deleted, or the preview when `preview` is set.

    Raises:
        ToolError: `path` is given for a multi-file patch, a section fails to stage, one file
            appears in several sections, or a write fails (naming what already changed).
    """
    args = schema.ApplyPatchInput.model_validate(raw)
    sections = patch_apply.split_patch_files(args.patch)
    if len(sections) > 1 and args.path:
        raise tool_errors.ToolError(
            f"apply_patch: `path` argument {args.path!r} is ambiguous for a "
            f"{len(sections)}-file patch; omit `path` (each file names itself)"
        )
    staged: list[tuple[path_safety.SafePath, results.FileChange]] = []
    seen_paths: list[pathlib.Path] = []
    previews: list[results.PreviewResult] = []
    healed_all: list[str] = []
    for section in sections:
        sp, target, existing, new_content, healed = _stage_patch_section(
            ctx.workspace, ctx.config, ctx.extra_protect_paths, path_arg=args.path, section=section
        )
        healed_all.extend(healed)
        seen_paths.append(sp.abs_path)
        if args.preview:
            # A deletion previews as the full-removal diff (bytes_after 0).
            previews.append(
                _preview(
                    sp,
                    target,
                    existing,
                    new_content or "",
                    deleting=new_content is None,
                    healed=healed,
                )
            )
            continue
        staged.append(
            (sp, results.FileChange(_change_path(ctx.workspace, sp), existing, new_content))
        )
    if (dupe := _first_repeated(seen_paths)) is not None:
        # Each section stages from disk, so over one file the last write would win silently.
        count = sum(1 for path in seen_paths if path == dupe)
        raise tool_errors.ToolError(
            f"apply_patch: {dupe} appears in {count} sections of one patch;"
            " a section reads the file as it is on disk, so only the last would"
            " land. Send one section per file, with every hunk for it inside."
        )
    if args.preview:
        if len(previews) == 1:
            return previews[0]
        return results.PreviewResult(
            path=previews[0].path,
            diff="".join(pv.diff for pv in previews),
            hunks=sum(pv.hunks for pv in previews),
            bytes_before=sum(pv.bytes_before for pv in previews),
            bytes_after=sum(pv.bytes_after for pv in previews),
            truncated=any(pv.truncated for pv in previews),
            files=tuple(pv.path for pv in previews),
            healed=tuple(healed_all),
        )
    # The writes are not all-or-nothing, so a failure part way names what already changed.
    landed: list[str] = []
    written: dict[str, int] = {}
    for sp, change in staged:
        try:
            if change.after is None:
                path_safety.unlink_contained(sp)
                if ctx.built_index is not None:
                    ctx.built_index.mark_deleted(sp.abs_path)
            else:
                written[change.path] = path_safety.write_contained(sp, change.after)
                if ctx.built_index is not None:
                    ctx.built_index.mark_changed(sp.abs_path)
        except (OSError, path_safety.ContainmentError) as exc:
            detail = (exc.strerror or str(exc)) if isinstance(exc, OSError) else str(exc)
            changed = f"; already changed: {', '.join(landed)}" if landed else ""
            raise tool_errors.ToolError(f"apply_patch: {change.path}: {detail}{changed}") from exc
        landed.append(change.path)
    rows = tuple(written.items())
    changes = tuple(change for _sp, change in staged)
    fits = results.within_diff_budget(changes)
    return results.PatchResult(
        path=changes[0].path,
        bytes_written=sum(b for _p, b in rows),
        files=rows if len(staged) > 1 else (),
        deleted=tuple(change.path for change in changes if change.after is None),
        healed=tuple(healed_all),
        changes=changes if fits else (),
        diff_omitted=not fits,
    )

"""Page bundled docs and the current session's saved outputs by encoded size."""

from __future__ import annotations

import json
import pathlib
import re

from agent6 import path_safety
from agent6.sessions import outputs
from agent6.tools import output_copies, results, schema, tool_errors

# At six bytes per JSON escape, even the first piece fits the page.
_OUTPUT_LINE_CHARS = 5_000


def page(lines: list[str], start_line: int, limit: int | None) -> list[str]:
    """Take whole lines up to the JSON byte budget, always including the first.

    Args:
        lines: The text split into lines with their endings.
        start_line: The first line, numbered from one.
        limit: The maximum number of lines, or None for the byte budget alone.

    Returns:
        The lines on the page.
    """
    first = start_line - 1
    end = len(lines) if limit is None else min(len(lines), first + limit)
    last, used = first, 0
    while last < end:
        # The quotes json.dumps adds are not part of the line.
        used += len(json.dumps(lines[last], ensure_ascii=False).encode()) - 2
        if last > first and used > schema.DOCS_PAGE_BYTES:
            break
        last += 1
    return lines[first:last]


def saved_output(
    session_dir: pathlib.Path | None, args: schema.ReadFileInput
) -> results.ReadFileResult | None:
    """Read a saved output by name, never opening the supplied path.

    Args:
        session_dir: The run's session directory, if any.
        args: The file and range requested.

    Returns:
        A page, or None for an ordinary workspace or grant path.

    Raises:
        ToolError: The saved output is missing or unreadable.
    """
    path = pathlib.Path(args.path)
    if not (
        path.is_absolute()
        and path.parent.name == output_copies.DIR_NAME
        and re.fullmatch(r"[0-9a-f]{64}\.txt", path.name)
    ):
        return None
    missing = f"No such saved output: {args.path}"
    if session_dir is None:
        raise tool_errors.ToolError(missing)
    # Walk from the session so the no-follow open covers outputs/ too.
    sp = path_safety.contain(session_dir, pathlib.Path(outputs.DIR_NAME) / path.name)
    try:
        text = path_safety.read_bytes_contained(sp).decode("utf-8")
    except (FileNotFoundError, NotADirectoryError, path_safety.NotDirectoryError) as exc:
        raise tool_errors.ToolError(missing) from exc
    except OSError as exc:
        raise tool_errors.ToolError(f"{args.path}: {exc.strerror}") from exc
    except UnicodeDecodeError as exc:
        raise tool_errors.ToolError(f"File is not UTF-8 text: {args.path}") from exc
    lines = [
        line[i : i + _OUTPUT_LINE_CHARS]
        for line in text.splitlines(keepends=True)
        for i in range(0, len(line), _OUTPUT_LINE_CHARS)
    ]
    selected = page(lines, args.start_line, args.limit)
    content = "".join(selected)
    return results.ReadFileResult(
        content=content,
        size=len(content.encode()),
        lines_total=len(lines),
        start_line=args.start_line,
        lines_returned=len(selected),
    )

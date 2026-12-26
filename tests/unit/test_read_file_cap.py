# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""read_file caps workspace reads but pages saved outputs to the end."""

from __future__ import annotations

import contextlib
import hashlib
import json
import pathlib
import stat
from collections.abc import Iterator

import pytest

from agent6 import path_safety, paths
from agent6.config import model as config_model
from agent6.sessions import layout, outputs
from agent6.tools import dispatch, fs_tools, output_copies, results, tool_errors


def _read(root: pathlib.Path, **args: object) -> dict[str, object]:
    d = dispatch.ToolDispatcher(root=root, config=config_model.Config(), isolation="none")
    try:
        return d.dispatch("read_file", {"path": "f.txt", **args}).to_wire()
    finally:
        d.close()


def test_read_file_passes_a_bounded_limit_to_read_contained(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The memory bound is `limit_chars` handed to read_contained, not the post-read slice.

    A spy pins it so an unbounded read (limit_chars=None) fails here even though the output cap
    would still look right.
    """
    from agent6 import path_safety

    seen: list[int | None] = []
    real = path_safety.read_contained

    def spy(sp: path_safety.SafePath, *, limit_chars: int | None = None) -> str:
        seen.append(limit_chars)
        return real(sp, limit_chars=limit_chars)

    (tmp_path / "f.txt").write_text("a" * (fs_tools.MAX_READ_CHARS + 5000), encoding="utf-8")
    monkeypatch.setattr(path_safety, "read_contained", spy)
    _read(tmp_path)
    assert seen and seen[0] is not None and seen[0] <= fs_tools.MAX_READ_CHARS + 1


def test_a_file_over_the_cap_is_output_capped(tmp_path: pathlib.Path) -> None:
    # The output is clipped to the cap (a separate guarantee from the memory
    # bound pinned above).
    (tmp_path / "f.txt").write_text("a" * (fs_tools.MAX_READ_CHARS + 5000), encoding="utf-8")
    out = _read(tmp_path)
    content = out["content"]
    assert out["truncated"] is True
    assert isinstance(content, str) and len(content) == fs_tools.MAX_READ_CHARS, "read not bounded"


def test_a_ranged_read_of_a_huge_file_is_output_capped(tmp_path: pathlib.Path) -> None:
    # Even with start_line/limit, the served window comes from the capped
    # prefix.
    (tmp_path / "f.txt").write_text(
        ("x\n") * (fs_tools.MAX_READ_CHARS), encoding="utf-8"
    )  # ~2*cap bytes
    out = _read(tmp_path, start_line=1, limit=3)
    assert out["truncated"] is True
    assert out["lines_returned"] == 3  # the window is served from the capped prefix


def test_a_normal_file_is_untouched(tmp_path: pathlib.Path) -> None:
    (tmp_path / "f.txt").write_text("hello\nworld\n", encoding="utf-8")
    out = _read(tmp_path)
    assert out["content"] == "hello\nworld\n"
    assert "truncated" not in out  # the flag is omitted on a full read


def test_a_file_exactly_at_the_cap_is_not_flagged(tmp_path: pathlib.Path) -> None:
    (tmp_path / "f.txt").write_text("a" * fs_tools.MAX_READ_CHARS, encoding="utf-8")
    out = _read(tmp_path)
    content = out["content"]
    assert "truncated" not in out
    assert isinstance(content, str) and len(content) == fs_tools.MAX_READ_CHARS


@pytest.fixture
def session_dir(tmp_path: pathlib.Path) -> pathlib.Path:
    session = layout.SessionLayout(paths.state_dir(tmp_path), "current")
    session.ensure()
    return session.session_dir


def test_saved_output_is_private_and_stored_once_per_digest(session_dir: pathlib.Path) -> None:
    text = "café\r\n"
    digest = hashlib.sha256(text.encode()).hexdigest()
    assert outputs.store(session_dir, text) == digest
    folder = session_dir / "outputs"
    file = folder / f"{digest}.txt"
    assert file.read_bytes() == text.encode()
    assert stat.S_IMODE(folder.stat().st_mode) == 0o700
    assert stat.S_IMODE(file.stat().st_mode) == 0o600
    inode = file.stat().st_ino
    assert outputs.store(session_dir, text) == digest
    assert file.stat().st_ino == inode
    assert list(folder.iterdir()) == [file]


@pytest.fixture
def reader(tmp_path: pathlib.Path, session_dir: pathlib.Path) -> Iterator[dispatch.ToolDispatcher]:
    dispatcher = dispatch.ToolDispatcher(
        root=tmp_path, config=config_model.Config(), isolation="none", session_dir=session_dir
    )
    with contextlib.closing(dispatcher):
        yield dispatcher


def _check_pages(
    reader: dispatch.ToolDispatcher, session_dir: pathlib.Path, lines: list[str]
) -> None:
    digest = outputs.store(session_dir, "".join(lines))
    path = f"/agent6-outputs/{digest}.txt"
    first = 0
    while first < len(lines):
        page = reader.dispatch("read_file", {"path": path, "start_line": first + 1})
        assert isinstance(page, results.ReadFileResult)
        assert not page.truncated and page.lines_total == len(lines)
        assert page.start_line == first + 1 and page.lines_returned
        end = first + page.lines_returned
        assert first < end <= len(lines) and page.content == "".join(lines[first:end])
        assert page.size == len(page.content.encode())
        assert len(json.dumps(page.content, ensure_ascii=False).encode()) - 2 <= 32_000
        assert len(json.dumps(page.to_wire(), ensure_ascii=False).encode()) <= 34_000
        first = end


def test_read_file_follows_the_copy_folder_name(
    reader: dispatch.ToolDispatcher, session_dir: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A cut's path stopped working when the copy folder name changed."""
    from agent6.harness import result_fit

    monkeypatch.setattr(output_copies, "DIR_NAME", "copies")
    saved = result_fit.OutputStore(session_dir).save("call", "stdout", "original")
    assert isinstance(saved, outputs.OutputRef)
    assert pathlib.Path(saved.path).parent.name == "copies"
    page = reader.dispatch("read_file", {"path": saved.path})
    assert isinstance(page, results.ReadFileResult) and page.content == "original"


def test_saved_output_pages_past_the_file_cap(
    reader: dispatch.ToolDispatcher, session_dir: pathlib.Path
) -> None:
    _check_pages(reader, session_dir, [f"{n:0199}\n" for n in range(30_000)])


def test_saved_output_pages_one_long_line_in_pieces(
    reader: dispatch.ToolDispatcher, session_dir: pathlib.Path
) -> None:
    _check_pages(reader, session_dir, [f"{n:05}" * 1000 for n in range(600)])


@pytest.mark.parametrize("char", ["\x1f", "\U00010000"])
def test_saved_output_pages_fit_after_json_escaping(
    reader: dispatch.ToolDispatcher, session_dir: pathlib.Path, char: str
) -> None:
    _check_pages(reader, session_dir, [char * 5000, char * 5000, char * 3000 + "\n", char * 2])


def test_saved_output_range_counts_pieces_and_keeps_line_endings(
    reader: dispatch.ToolDispatcher, session_dir: pathlib.Path
) -> None:
    digest = outputs.store(session_dir, "x" * 5000 + "tail\r\nlast")
    path = f"/tmp/agent6-outputs/{digest}.txt"
    page = reader.dispatch("read_file", {"path": path, "start_line": 2, "limit": 1})
    assert page == results.ReadFileResult(
        content="tail\r\n", size=6, lines_total=3, start_line=2, lines_returned=1
    )


@pytest.mark.parametrize("text", ["%PDF-not a document", "a\x00b"])
def test_saved_output_is_always_text(
    reader: dispatch.ToolDispatcher, session_dir: pathlib.Path, text: str
) -> None:
    _check_pages(reader, session_dir, [text])


@pytest.mark.parametrize("source", ["missing", "other session", "no session"])
def test_saved_output_needs_a_file_in_this_session(
    reader: dispatch.ToolDispatcher, tmp_path: pathlib.Path, session_dir: pathlib.Path, source: str
) -> None:
    digest = "0" * 64
    if source == "other session":
        digest = outputs.store(session_dir.with_name("other"), "private")
    path = f"/agent6-outputs/{digest}.txt"
    with pytest.raises(tool_errors.ToolError) as raised:
        if source == "no session":
            _read(tmp_path, path=path)
        else:
            reader.dispatch("read_file", {"path": path})
    assert str(raised.value) == f"No such saved output: {path}"


def test_only_an_absolute_saved_output_name_bypasses_workspace_resolution(
    reader: dispatch.ToolDispatcher, tmp_path: pathlib.Path, session_dir: pathlib.Path
) -> None:
    digest = outputs.store(session_dir, "saved")
    relative = f"x/agent6-outputs/{digest}.txt"
    copy = tmp_path / relative
    copy.parent.mkdir(parents=True)
    copy.write_text("workspace")
    assert reader.dispatch("read_file", {"path": relative}).to_wire()["content"] == "workspace"
    for path in (f"/other/{digest}.txt", f"/agent6-outputs/{digest.upper()}.txt"):
        with pytest.raises(tool_errors.ToolError, match="Absolute paths are only allowed"):
            reader.dispatch("read_file", {"path": path})
    assert reader.dispatch("read_file", {"path": str(copy)}).to_wire()["content"] == "saved"


@pytest.mark.parametrize("link_folder", [False, True])
def test_saved_output_refuses_links_into_another_session(
    reader: dispatch.ToolDispatcher, session_dir: pathlib.Path, *, link_folder: bool
) -> None:
    other = session_dir.with_name("other")
    name = f"{outputs.store(other, 'private')}.txt"
    folder = session_dir / "outputs"
    if link_folder:
        folder.symlink_to(other / "outputs")
    else:
        folder.mkdir()
        (folder / name).symlink_to(other / "outputs" / name)
    with pytest.raises(tool_errors.ToolError, match="symlink"):
        reader.dispatch("read_file", {"path": f"/agent6-outputs/{name}"})

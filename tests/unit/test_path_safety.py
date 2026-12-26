# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""The in-process tools' path containment (`agent6/path_safety`)."""

from __future__ import annotations

import os
import pathlib
import signal

import pytest

from agent6 import path_safety


def test_contain_refuses_an_uncontained_relative_path(tmp_path: pathlib.Path) -> None:
    """Containment is the walk, and the walk cannot express `..`.

    The SafePath holds the invariant, not a per-caller convention, so a caller that forgets to
    resolve is refused instead of walking out.
    """
    (tmp_path / "root").mkdir()
    (tmp_path / "outside.txt").write_text("host\n", encoding="utf-8")
    with pytest.raises(path_safety.ContainmentError, match=r"\.\."):
        path_safety.contain(tmp_path / "root", "../outside.txt")


def test_contain_refuses_an_absolute_path(tmp_path: pathlib.Path) -> None:
    """`contain` refuses an absolute path.

    An absolute rel_path drops the base entirely (pathlib's join rule), so the fd would be on a host
    file no containment check ever saw.
    """
    (tmp_path / "root").mkdir()
    with pytest.raises(path_safety.ContainmentError, match="Absolute"):
        path_safety.contain(tmp_path / "root", "/etc/hostname")


@pytest.mark.parametrize("rel", ["/etc/hostname", "../outside.txt"])
def test_open_contained_re_checks_a_hand_built_safe_path(tmp_path: pathlib.Path, rel: str) -> None:
    """The walk keeps its own `..`/absolute guard rather than trusting the SafePath.

    Containment must hold even for one built directly, since the type is constructible without going
    through `contain` or a `Workspace`.
    """
    (tmp_path / "root").mkdir()
    forged = path_safety.SafePath(
        base=tmp_path / "root", rel_path=pathlib.Path(rel), abs_path=pathlib.Path(rel)
    )
    with pytest.raises(path_safety.ContainmentError):
        path_safety.open_contained(forged, os.O_RDONLY)


def test_open_contained_reads_a_contained_path(tmp_path: pathlib.Path) -> None:
    (tmp_path / "root" / "sub").mkdir(parents=True)
    (tmp_path / "root" / "sub" / "f.txt").write_text("ok\n", encoding="utf-8")
    fd = path_safety.open_contained(
        path_safety.contain(tmp_path / "root", "sub/f.txt"), os.O_RDONLY
    )
    with os.fdopen(fd, encoding="utf-8") as handle:
        assert handle.read() == "ok\n"


def test_a_leaf_swapped_for_a_fifo_cannot_block_a_read(tmp_path: pathlib.Path) -> None:
    """`is_file()` then open is two lookups, and O_NOFOLLOW stops a symlink but not a FIFO.

    A jailed background command can swap a regular file for a FIFO in that
    window; the read tools run IN-PROCESS as the operator, so opening one with
    no writer parked the whole agent with nothing to show for it. The open is
    O_NONBLOCK now and the kind is checked by `fstat` on the descriptor just
    opened, one lookup, so there is no window to swap in.
    """
    root = tmp_path / "ws"
    root.mkdir()
    os.mkfifo(root / "notes.txt")
    ws = path_safety.Workspace(root=root)

    def _timeout(*_a: object) -> None:
        raise AssertionError("the contained read blocked on a FIFO")

    signal.signal(signal.SIGALRM, _timeout)
    signal.alarm(5)
    try:
        with pytest.raises(path_safety.ContainmentError, match="Not a regular file"):
            path_safety.read_contained(ws.resolve_read("notes.txt"))
        # The write side blocks the same way (O_WRONLY on a reader-less FIFO).
        with pytest.raises(path_safety.ContainmentError, match="Not a regular file"):
            path_safety.write_contained(ws.resolve_write("notes.txt"), "payload")
    finally:
        signal.alarm(0)

    # Regular files and directory listings are untouched.
    (root / "ok.txt").write_text("hello\n", encoding="utf-8")
    assert path_safety.read_contained(ws.resolve_read("ok.txt")) == "hello\n"
    (root / "sub").mkdir()
    assert [e.name for e in path_safety.list_contained(ws.resolve_read("sub"))] == []


def test_a_folder_with_a_looping_link_lists_every_name(tmp_path: pathlib.Path) -> None:
    """The question whether `loop` is a folder raised, so the listing gave no name at all."""
    from agent6.config import model as config_model
    from agent6.tools import dispatch, results, tool_errors

    folder = tmp_path / "folder"
    (folder / "sub").mkdir(parents=True)
    (folder / "a.txt").write_text("a\n", encoding="utf-8")
    for name, target in (("dangling", "no"), ("loop", "loop"), ("one", "two"), ("two", "one")):
        (folder / name).symlink_to(target)
    listed = path_safety.list_contained(path_safety.contain(tmp_path, "folder"))
    assert sorted((e.name, e.is_dir, e.is_symlink) for e in listed) == [
        ("a.txt", False, False),
        ("dangling", False, True),
        ("loop", False, True),
        ("one", False, True),
        ("sub", True, False),
        ("two", False, True),
    ]
    tools = dispatch.ToolDispatcher(root=tmp_path, config=config_model.Config())
    result = tools.dispatch("read_file", {"path": "folder"})
    assert isinstance(result, results.ListingResult)
    assert result.entries == ("a.txt", "dangling", "loop", "one", "sub/", "two")
    for name in ("loop", "one", "two"):
        with pytest.raises(tool_errors.ToolError, match="Path is a symlink loop"):
            tools.dispatch("read_file", {"path": f"folder/{name}"})


def test_the_use_record_lives_outside_the_memory_write_grant(tmp_path: pathlib.Path) -> None:
    """The memory grant has no per-file exemption; the record of who wrote a fact is outside it.

    A write to it refuses because no grant holds it, through a symlinked state dir too.
    """
    from agent6.config import model as config_model
    from agent6.context import memory
    from agent6.tools import policy

    root = tmp_path / "repo"
    root.mkdir()
    state = tmp_path / "state"
    mem = memory.memory_dir(state)
    mem.mkdir(parents=True)
    record = memory.use_path(state)
    record.write_text("{}\n", encoding="utf-8")
    ws = policy.workspace_for(config_model.Config(), root, memory_dir=mem)
    assert not record.is_relative_to(mem)
    ws.resolve_write(str(mem / "fact.md"))
    with pytest.raises(path_safety.ContainmentError, match="only allowed inside a granted path"):
        ws.resolve_write(str(record))
    link = tmp_path / "link"
    link.symlink_to(state, target_is_directory=True)
    ws = policy.workspace_for(config_model.Config(), root, memory_dir=link / "memory")
    with pytest.raises(path_safety.ContainmentError, match="only allowed inside a granted path"):
        ws.resolve_write(str(link / record.name))


def test_the_use_record_is_hidden_even_where_a_grant_reaches_it(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """With the state base under the workspace, the use record is still refused, read or write.

    The state-dir denial refuses it; the memory dir beside it stays readable and writable
    through its exemption.
    """
    from agent6 import paths
    from agent6.config import model as config_model
    from agent6.context import memory
    from agent6.tools import policy

    root = tmp_path / "home"
    root.mkdir()
    monkeypatch.setenv("XDG_STATE_HOME", str(root / ".local" / "state"))
    state = paths.state_base() / "repo-id"
    mem = memory.memory_dir(state)
    mem.mkdir(parents=True)
    (mem / "fact.md").write_text("- a fact\n", encoding="utf-8")
    record = memory.use_path(state)
    record.write_text("{}\n", encoding="utf-8")
    ws = policy.workspace_for(config_model.Config(), root, memory_dir=mem)
    assert ws.resolve_read(str(mem / "fact.md")).abs_path == (mem / "fact.md").resolve()
    ws.resolve_write(str(mem / "fact.md"))
    with pytest.raises(path_safety.ContainmentError, match="hidden from this run"):
        ws.resolve_read(str(record))
    with pytest.raises(path_safety.ContainmentError, match="hidden from this run"):
        ws.resolve_write(str(record))
    with pytest.raises(path_safety.ContainmentError, match="hidden from this run"):
        ws.resolve_read(str(record.relative_to(root)))


def test_unlink_walks_to_the_parent_like_a_write(tmp_path: pathlib.Path) -> None:
    """The patch delete was the one mutation that unlinked by full path.

    A component swapped for a symlink between staging and the write loop sent the delete outside the
    workspace, where the write walk refuses it.
    """
    root = tmp_path / "root"
    outside = tmp_path / "outside"
    (root / "sub").mkdir(parents=True)
    outside.mkdir()
    (root / "sub" / "victim.txt").write_text("in repo\n", encoding="utf-8")
    (outside / "victim.txt").write_text("operator file\n", encoding="utf-8")
    sp = path_safety.Workspace(root=root).resolve_write("sub/victim.txt")
    # A jailed command swaps the parent component after staging.
    (root / "sub" / "victim.txt").unlink()
    (root / "sub").rmdir()
    (root / "sub").symlink_to(outside)

    with pytest.raises(path_safety.ContainmentError, match="symlink"):
        path_safety.write_contained(sp, "x")
    with pytest.raises(path_safety.ContainmentError, match="symlink"):
        path_safety.unlink_contained(sp)
    assert (outside / "victim.txt").read_text(encoding="utf-8") == "operator file\n"


def test_write_contained_keeps_the_files_line_ending(tmp_path: pathlib.Path) -> None:
    """write_contained keeps the file's line ending.

    The file's first line ending decides; a new file gets LF, and CRLF in the text is normalized
    first. A text read translating CRLF to LF with a write emitting LF rewrites every line ending of
    a CRLF file for one edited word, and the run's diff and `sessions diff` carry the churn.
    """
    root = tmp_path / "ws"
    root.mkdir()
    (root / "crlf.txt").write_bytes(b"alpha\r\nbeta\r\ngamma\r\n")
    (root / "lf.txt").write_bytes(b"alpha\nbeta\n")
    ws = path_safety.Workspace(root=root)
    text = path_safety.read_contained(ws.resolve_read("crlf.txt"))
    assert text == "alpha\nbeta\ngamma\n"
    path_safety.write_contained(ws.resolve_write("crlf.txt"), text.replace("beta", "BETA"))
    assert (root / "crlf.txt").read_bytes() == b"alpha\r\nBETA\r\ngamma\r\n"
    path_safety.write_contained(ws.resolve_write("crlf.txt"), "one\r\ntwo\n")
    assert (root / "crlf.txt").read_bytes() == b"one\r\ntwo\r\n"
    path_safety.write_contained(ws.resolve_write("lf.txt"), "alpha\nBETA\n")
    assert (root / "lf.txt").read_bytes() == b"alpha\nBETA\n"
    assert path_safety.write_contained(ws.resolve_write("new.txt"), "x\ny\n") == 4
    assert (root / "new.txt").read_bytes() == b"x\ny\n"
    # A new file keeps the content's own endings: a CRLF fixture can be made.
    path_safety.write_contained(ws.resolve_write("new-crlf.txt"), "x\r\ny\r\n")
    assert (root / "new-crlf.txt").read_bytes() == b"x\r\ny\r\n"


def _granted(
    tmp_path: pathlib.Path, read: pathlib.Path, write: pathlib.Path
) -> path_safety.Workspace:
    from agent6.config import model as config_model
    from agent6.tools import policy

    # Pinned to `full`: pytest's tmp_path sits in /tmp, where a link counts under auto.
    grants = {
        "isolation": "full",
        "extra_read_paths": [str(read)],
        "extra_write_paths": [str(write)],
    }
    repo = tmp_path / "repo"
    repo.mkdir(exist_ok=True)
    return policy.workspace_for(config_model.Config.model_validate({"sandbox": grants}), repo)


def test_a_grant_repointed_below_a_write_grant_is_dropped(tmp_path: pathlib.Path) -> None:
    """A jailed command swapped a read grant inside a write grant for a link out of every grant.

    The next Workspace resolved the read root to the link's target, and the read tools read it.
    A read grant inside a write grant is never a root of its own: the write grant covers it.
    """
    shared, outside = tmp_path / "shared", tmp_path / "outside"
    (shared / "inbox").mkdir(parents=True)
    outside.mkdir()
    (outside / "secret.txt").write_text("host\n", encoding="utf-8")
    (shared / "inbox" / "note.txt").write_text("granted\n", encoding="utf-8")
    ws = _granted(tmp_path, shared / "inbox", shared)
    note = ws.resolve_read(str(shared / "inbox" / "note.txt"))
    assert note.base == shared and path_safety.read_contained(note) == "granted\n"

    (shared / "inbox" / "note.txt").unlink()
    (shared / "inbox").rmdir()
    (shared / "inbox").symlink_to(outside, target_is_directory=True)
    ws = _granted(tmp_path, shared / "inbox", shared)
    assert outside not in ws.read_roots
    for path in (outside / "secret.txt", shared / "inbox" / "secret.txt"):
        with pytest.raises(
            path_safety.ContainmentError, match="only allowed inside a granted path"
        ):
            ws.resolve_read(str(path))


def test_a_grant_through_a_link_of_the_systems_outside_every_writable_region_resolves(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Dropping a re-pointable grant must not cost a grant at a symlinked toolchain dir."""
    from tests import link_env

    real, link = tmp_path / "toolchain-1.2", tmp_path / "toolchain"
    real.mkdir()
    (real / "VERSION").write_text("1.2\n", encoding="utf-8")
    link.symlink_to(real, target_is_directory=True)
    link_env.system_links(monkeypatch, link)
    (tmp_path / "shared").mkdir()
    ws = _granted(tmp_path, link, tmp_path / "shared")
    assert path_safety.read_contained(ws.resolve_read(str(link / "VERSION"))) == "1.2\n"
    assert ws.write_roots == (tmp_path / "shared",)


def test_a_repointed_grant_never_reaches_the_jail_launcher(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A re-pointed grant the file tools drop never reaches the next jail launch."""
    from agent6.config import model as config_model
    from agent6.tools import policy

    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    shared, outside, repo = tmp_path / "shared", tmp_path / "outside", tmp_path / "repo"
    for made in (shared, outside, repo / "out"):
        made.mkdir(parents=True)
    (shared / "inbox").symlink_to(outside, target_is_directory=True)
    (repo / "out").rmdir()
    (repo / "out").symlink_to(outside, target_is_directory=True)
    grants = {
        "isolation": "full",
        "extra_read_paths": [str(shared / "inbox")],
        "extra_write_paths": [str(shared), str(repo / "out")],
    }
    config = config_model.Config.model_validate({"sandbox": grants})
    jail = policy.jail_policy(repo, config, "full", ("true",))
    assert shared / "inbox" not in jail.extra_ro_paths
    assert shared in jail.extra_rw_paths and repo / "out" not in jail.extra_rw_paths


def test_an_absolute_symlink_loop_under_a_grant_is_refused(tmp_path: pathlib.Path) -> None:
    """A looping link under a read grant raised RuntimeError out of the tool, not a refusal."""
    grant = tmp_path / "grant"
    grant.mkdir()
    (grant / "loop").symlink_to("loop")
    ws = path_safety.Workspace(root=tmp_path / "root", read_roots=(grant,))
    with pytest.raises(path_safety.ContainmentError, match="symlink loop"):
        ws.resolve_read(str(grant / "loop"))


def test_host_workspace_takes_a_looping_hidden_path(tmp_path: pathlib.Path) -> None:
    """A `hide_paths` entry that loops through a symlink raised RuntimeError at run start."""
    (tmp_path / "loop").symlink_to("loop")
    ws = path_safety.host_workspace(tmp_path, hide=(str(tmp_path / "loop"),))
    assert ws.is_denied(tmp_path / "loop")


def test_bounded_byte_read_never_returns_more_than_the_limit(tmp_path: pathlib.Path) -> None:
    """The byte reader can probe one byte past a media cap without reading the file to EOF."""
    (tmp_path / "file").write_bytes(b"x" * 10000)
    sp = path_safety.Workspace(root=tmp_path).resolve_read("file")
    assert path_safety.read_bytes_contained(sp, limit_bytes=17) == b"x" * 17
    assert path_safety.read_bytes_contained(sp, limit_bytes=0) == b""

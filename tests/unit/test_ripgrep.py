# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""Where agent6 and the jail find `rg`: in the folder a wheel bundles, and on PATH."""

from __future__ import annotations

import pathlib

import pytest

from agent6.sandbox import ripgrep, tool_paths


def _program(path: pathlib.Path) -> pathlib.Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("#!/bin/sh\n", encoding="utf-8")
    path.chmod(0o755)
    return path


@pytest.mark.parametrize(
    ("present", "found"),
    [(("wheel", "PATH"), "wheel"), (("wheel",), "wheel"), (("PATH",), "PATH"), ((), None)],
)
def test_agent6_takes_the_wheels_rg_before_the_one_on_path(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    ripgrep_dir: pathlib.Path,
    present: tuple[str, ...],
    found: str | None,
) -> None:
    programs = {"wheel": ripgrep_dir / "rg", "PATH": tmp_path / "rg"}
    for place in present:
        _program(programs[place])
    monkeypatch.setenv("PATH", str(tmp_path))

    assert ripgrep.bundled() == (programs["wheel"] if "wheel" in present else None)
    assert ripgrep.path() == (None if found is None else str(programs[found]))


def test_a_bundle_adds_the_last_path_entry_and_one_mount(
    monkeypatch: pytest.MonkeyPatch, ripgrep_dir: pathlib.Path
) -> None:
    """The host's own `rg` wins, and a folder without `rg` changes nothing."""
    monkeypatch.setenv("PATH", "/usr/bin:/bin")
    fixed, mounts = tool_paths.operator_tool_paths()
    search = tool_paths.jail_search_path()
    rows = tool_paths.operator_tool_mounts()
    assert str(ripgrep_dir) not in f"{fixed}:{search}".split(":")
    assert ripgrep_dir not in mounts

    _program(ripgrep_dir / "rg")

    assert tool_paths.operator_tool_paths() == (
        f"{fixed}:{ripgrep_dir}",
        tuple(sorted((*mounts, ripgrep_dir))),
    )
    assert tool_paths.jail_search_path() == f"{search}:{ripgrep_dir}"
    bundle = tool_paths.ToolMount(ripgrep_dir, on_path=True)
    assert set(tool_paths.operator_tool_mounts()) == {*rows, bundle}


def test_a_bundle_inside_a_uv_tool_install_keeps_the_installs_root_mounted(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A scanned PATH folder inside the root refuses it: the jail had `bin/` without `lib/`."""
    home = tmp_path / "home"
    root = home / ".local/share/uv/tools/agent6"
    link = home / ".local/bin/agent6"
    link.parent.mkdir(parents=True)
    link.symlink_to(_program(root / "bin/agent6"))
    folder = root / "lib/python3.13/site-packages/agent6/sandbox/_ripgrep"
    _program(folder / "rg")
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setattr(ripgrep, "DIR", folder)

    mounts = {mount.path: mount for mount in tool_paths.operator_tool_mounts()}

    assert mounts[root] == tool_paths.ToolMount(
        root, links=(tool_paths.ToolLink(link),), root_refusal=""
    )
    assert mounts[folder] == tool_paths.ToolMount(folder, on_path=True)


def test_a_bundle_under_a_system_root_is_on_path_and_adds_no_mount(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The jail shows `/usr` at every level, so a folder there needs no mount of its own."""
    folder = pathlib.Path("/usr/lib/python3/dist-packages/agent6/sandbox/_ripgrep")
    monkeypatch.setattr(ripgrep, "DIR", folder)
    monkeypatch.setattr(ripgrep, "bundled", lambda: folder / "rg")

    path, mounts = tool_paths.operator_tool_paths()

    assert path.endswith(f":{folder}")
    assert folder not in mounts
    assert folder not in {mount.path for mount in tool_paths.operator_tool_mounts()}

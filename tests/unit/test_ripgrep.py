# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""Where agent6 and the jail find `rg`: in the folder a wheel bundles, and on PATH."""

from __future__ import annotations

import pathlib

import pytest

from agent6.config import model as config_model
from agent6.sandbox import ripgrep, tool_paths
from agent6.tools import policy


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
    fixed, search = tool_paths.fixed_path(), tool_paths.jail_search_path()
    assert str(ripgrep_dir) not in f"{fixed}:{search}".split(":")
    assert tool_paths.bound(()) == ()

    _program(ripgrep_dir / "rg")

    assert tool_paths.fixed_path() == f"{fixed}:{ripgrep_dir}"
    assert tool_paths.jail_search_path() == f"{search}:{ripgrep_dir}"
    assert tool_paths.bound(()) == (ripgrep_dir,)


def test_a_bundle_inside_a_uv_tool_install_is_bound_beside_the_folder_that_holds_it(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The jail had the install's `bin/` without its `lib/`, where the wheel's `rg` lies."""
    home = tmp_path / "home"
    root = home / ".local/share/uv/tools/agent6"
    link = home / ".local/bin/agent6"
    link.parent.mkdir(parents=True)
    link.symlink_to(_program(root / "bin/agent6"))
    folder = root / "lib/python3.13/site-packages/agent6/sandbox/_ripgrep"
    _program(folder / "rg")
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setattr(ripgrep, "DIR", folder)
    # Pinned to `full`: pytest's tmp_path sits in /tmp, which commands hold under auto.
    cfg = config_model.Config.model_validate({"sandbox": {"isolation": "full"}})

    bound = policy.jail_policy(tmp_path / "ws", cfg, "full", ("true",)).tool_paths

    assert {link.parent, root.parent, folder} <= set(bound)
    assert root not in bound, "the entry that holds the install is the grant"


def test_a_bundle_under_a_system_root_is_on_path_and_adds_no_mount(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The jail shows `/usr` at every level, so a folder there needs no mount of its own."""
    folder = pathlib.Path("/usr/lib/python3/dist-packages/agent6/sandbox/_ripgrep")
    monkeypatch.setattr(ripgrep, "DIR", folder)
    monkeypatch.setattr(ripgrep, "bundled", lambda: folder / "rg")

    assert tool_paths.fixed_path().endswith(f":{folder}")
    assert folder not in tool_paths.bound(())

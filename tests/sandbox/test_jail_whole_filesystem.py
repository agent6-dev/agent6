# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""The launcher refuses a jail on the whole filesystem."""

from __future__ import annotations

import pathlib

import pytest

from agent6 import kinds
from agent6.sandbox import jail, jail_launcher
from tests import jail_cases


@pytest.mark.parametrize("isolation", jail_cases.CONFINED)
@pytest.mark.parametrize("whole", ["workspace", "write grant", "link"])
def test_the_launcher_refuses_a_workspace_or_write_grant_of_root(
    tmp_path: pathlib.Path, isolation: kinds.IsolationLevel, whole: str
) -> None:
    """A workspace or write grant of / let a `partial` command write every folder of the host.

    The policy is built by hand: `jail_policy` refuses first, and this pins the launcher's own
    refusal behind it, a grant through a link to `/` included.
    """
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    outside = tmp_path / "outside"
    outside.mkdir()
    marker = outside / "written"
    link = tmp_path / "everything"
    link.symlink_to("/", target_is_directory=True)
    root = pathlib.Path("/")
    cwd, grants, named = {
        "workspace": (root, (), "workspace /"),
        "write grant": (workspace, (root,), "write grant /"),
        "link": (workspace, (link,), f"write grant {link}"),
    }[whole]
    built = kinds.JailPolicy(
        cwd=cwd,
        argv=("/bin/sh", "-c", f"echo x > {marker}"),
        isolation=isolation,
        network="none",
        timeout_s=30.0,
        extra_rw_paths=grants,
        grant_sources=((link, root),),
    )
    with pytest.raises(jail_launcher.JailUnavailableError) as refused:
        jail.run_in_jail(built)
    assert f"{named} is the whole filesystem" in str(refused.value)
    assert not marker.exists()

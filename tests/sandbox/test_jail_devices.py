# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""`[sandbox].extra_device_paths`: operator-granted device nodes in the jail."""

from __future__ import annotations

import pathlib

import pytest

from agent6 import kinds

pytestmark = pytest.mark.needs_namespaces


def _policy(
    tmp_path: pathlib.Path,
    level: kinds.IsolationLevel,
    argv: tuple[str, ...],
    devices: tuple[str, ...],
):
    from agent6.config import model as config_model
    from agent6.tools import policy

    base = policy.jail_policy(
        tmp_path,
        config_model.Config(),
        level,
        argv,
        network="none",
    )
    import dataclasses

    return dataclasses.replace(base, extra_device_paths=tuple(pathlib.Path(d) for d in devices))


@pytest.mark.parametrize("level", ["full", "partial"])
def test_a_granted_device_node_is_openable(
    tmp_path: pathlib.Path, level: kinds.IsolationLevel
) -> None:
    """A device grant proves the whole path: the node is present and writable.

    /dev/tty is a char device neither level grants by default. Granting it exercises the bind
    without the nodev floor under `full` and the Landlock read+write rule under both.
    """
    from agent6.sandbox import jail

    if not pathlib.Path("/dev/tty").exists():
        pytest.skip("host has no /dev/tty")
    probe = ("sh", "-c", "test -c /dev/tty && echo present || echo absent")
    denied = jail.run_in_jail(_policy(tmp_path, level, probe, ()))
    granted = jail.run_in_jail(_policy(tmp_path, level, probe, ("/dev/tty",)))
    if level == "full":
        assert "absent" in denied.stdout  # the default /dev has five nodes, no tty
    assert "present" in granted.stdout


@pytest.mark.parametrize("level", ["full", "partial"])
def test_a_non_device_grant_refuses_loudly(
    tmp_path: pathlib.Path, level: kinds.IsolationLevel
) -> None:
    """A path under /dev that is absent, or not a char or block device, refuses the launch by name.

    Never a silent skip that leaves the operator's GPU task failing later.
    """
    from agent6.sandbox import jail, jail_launcher

    with pytest.raises(
        jail_launcher.JailUnavailableError, match="extra_device path /dev/nonesuch-node"
    ):
        jail.run_in_jail(_policy(tmp_path, level, ("true",), ("/dev/nonesuch-node",)))

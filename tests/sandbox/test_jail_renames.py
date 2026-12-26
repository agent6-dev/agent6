# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""At `full` no command renames a hidden path, a protected one or the folder of a machine's files.

A mount pins the name it lies on, so what agent6 hides or protects at the first level of the
workspace stays there. A start refuses a hidden path that lies deeper.
"""

from __future__ import annotations

import pathlib

import pytest

from agent6 import kinds
from agent6.app.machine import host_preflight, run, state_configs
from agent6.config import model as config_model
from agent6.sandbox import jail

pytestmark = pytest.mark.needs_namespaces

_BUSY = "Device or resource busy"


def _tree(root: pathlib.Path) -> dict[str, str]:
    """Return each file below a folder with its text."""
    files = (path for path in root.rglob("*") if path.is_file())
    return {str(f.relative_to(root)): f.read_text(encoding="utf-8") for f in files}


@pytest.mark.parametrize("name", ["app.env", "keys", "ops"])
def test_no_command_renames_a_hidden_path_or_a_protected_folder(
    tmp_path: pathlib.Path, name: str
) -> None:
    ws = tmp_path.resolve() / "ws"
    for file in ("app.env", "keys/key", "ops/spec"):
        (ws / file).parent.mkdir(parents=True, exist_ok=True)
        (ws / file).write_text("made up\n", encoding="utf-8")
    before = _tree(ws)
    done = jail.run_in_jail(
        kinds.JailPolicy(
            cwd=ws,
            argv=("mv", name, "moved"),
            isolation="full",
            hide_paths=(ws / "app.env", ws / "keys"),
            extra_protect_paths=(ws / "ops",),
            timeout_s=20.0,
        )
    )
    assert done.returncode != 0 and _BUSY in done.stderr, done
    assert _tree(ws) == before


@pytest.mark.parametrize("kept", ["machines", "ops"])
def test_a_states_command_changes_nothing_in_the_folder_of_the_machines_files(
    tmp_path: pathlib.Path, kept: str
) -> None:
    """After `mv m m2` a new `m/r/scripts/check.sh` was made at the old name.

    `machines` holds the bundle, and `ops` nothing but a `--config` file.
    """
    ws = tmp_path.resolve() / "ws"
    machine = ws / "machines/nightly/nightly.asm.toml"
    for file in (machine, machine.parent / "scripts/check.sh", ws / "ops/env/prod.toml"):
        file.parent.mkdir(parents=True, exist_ok=True)
        file.write_text("made up\n", encoding="utf-8")
    before = _tree(ws)
    files = host_preflight.machine_protect_paths(machine, ws, (ws / "ops/env/prod.toml",))
    build = run.machine_tool_policy_factory(
        {"check": state_configs.StateConfig(config_model.Config(), "full")},
        ws,
        protect_paths=files,
        data_dir=None,
        in_place=False,
        shared_writes=(),
    )
    script = (
        f"echo x > {kept}/new; mkdir {kept}/folder; mv {kept} moved; mv {kept}/* .;"
        " echo made > elsewhere && mkdir more && echo made > more/made"
    )
    done = jail.run_in_jail(build("check", ("sh", "-c", script), 20.0, ()))
    assert done.returncode == 0, done
    assert done.stderr.count("Read-only file system") >= 2 and _BUSY in done.stderr, done
    assert _tree(ws) == {**before, "elsewhere": "made\n", "more/made": "made\n"}
    assert not (ws / "moved").exists()

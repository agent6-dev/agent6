# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""The in-process file boundary (`Workspace`).

The tools run in-process, outside the jail, and ask no approval, so `sandbox.hide_paths`
binds them as it binds the jail policy: `read_file` never returns a hidden secret nor
names it in a folder, `apply_edit` never writes into one. With a workspace root
containing agent6's own config dir (root=$HOME) that covers `secrets.toml` and
`config.toml`, whose next load sets isolation and run_commands. The tools are the front
door of the file axis and the jail is the fence, so the boundary is derived from config
values and holds at every isolation level: a degradation (auto falling back, macOS having
no jail) never widens it.
"""

from __future__ import annotations

import pathlib
import sys
from typing import Any

import pytest

from agent6 import kinds
from agent6.config import model as config_model
from agent6.tools import dispatch, tool_errors
from tests import tool_env

_SECRET = "AWS_SECRET_ACCESS_KEY=leaked-xyz"


def _dispatcher(
    root: pathlib.Path, cfg: config_model.Config, isolation: kinds.IsolationLevel = "none"
) -> dispatch.ToolDispatcher:
    return dispatch.ToolDispatcher(root=root, config=cfg, isolation=isolation)


def _hiding(root: pathlib.Path, *rel: str) -> config_model.Config:
    return config_model.Config.model_validate(
        {"sandbox": {"hide_paths": [str(root / r) for r in rel]}}
    )


def _dispatch(
    root: pathlib.Path, cfg: config_model.Config, tool: str, args: dict[str, Any]
) -> dict[str, Any]:
    d = _dispatcher(root, cfg)
    try:
        return d.dispatch(tool, args).to_wire()
    finally:
        d.close()


def test_read_file_refuses_a_hidden_path(tmp_path: pathlib.Path) -> None:
    (tmp_path / ".env").write_text(_SECRET, encoding="utf-8")
    with pytest.raises(tool_errors.ToolError, match="hidden from this run"):
        _dispatch(tmp_path, _hiding(tmp_path, ".env"), "read_file", {"path": ".env"})


def test_a_listing_hides_the_entry_but_says_how_many(tmp_path: pathlib.Path) -> None:
    """Filtered, not named: the listing stays true without disclosing what is hidden.

    "Something is hidden" is enough, and the model stops probing.
    """
    (tmp_path / ".env").write_text(_SECRET, encoding="utf-8")
    (tmp_path / "main.py").write_text("x = 1\n", encoding="utf-8")
    out = _dispatch(tmp_path, _hiding(tmp_path, ".env"), "read_file", {"path": "."})
    assert out["entries"] == ["main.py"]
    assert out["hidden"] == 1


def test_a_listing_omits_the_count_when_nothing_is_hidden(tmp_path: pathlib.Path) -> None:
    (tmp_path / "main.py").write_text("x = 1\n", encoding="utf-8")
    out = _dispatch(tmp_path, config_model.Config(), "read_file", {"path": "."})
    assert out["entries"] == ["main.py"]
    assert "hidden" not in out


@pytest.mark.parametrize(
    ("path", "reason"),
    [
        pytest.param(
            "{outside}",
            "Absolute paths are only allowed inside a granted path: '{outside}'",
            id="absolute and outside",
        ),
        pytest.param("../outside", "Path contains '..': '../outside'", id="a parent component"),
        pytest.param(
            "vault",
            "Path is absent (hidden from this run): 'vault' (under {root}/vault)",
            id="a hidden folder",
        ),
        pytest.param("way-out", "Path escapes repo root: 'way-out'", id="a link that leads out"),
        pytest.param(
            "{granted}/beside",
            "Absolute paths are only allowed inside a granted path: '{granted}/beside'",
            id="a folder beside a granted file",
        ),
    ],
)
def test_a_listing_obeys_the_path_rules_with_their_reasons(
    tmp_path: pathlib.Path, path: str, reason: str
) -> None:
    """A folder is refused where a file would be, and the refusal names the rule it breaks."""
    root, outside, granted = (tmp_path / name for name in ("repo", "outside", "granted"))
    for folder in (root / "vault", outside, granted / "beside"):
        folder.mkdir(parents=True)
        (folder / "credentials").write_text(_SECRET, encoding="utf-8")
    (root / "way-out").symlink_to(outside, target_is_directory=True)
    (granted / "note.md").write_text("granted\n", encoding="utf-8")
    cfg = config_model.Config.model_validate(
        {
            "sandbox": {
                "hide_paths": [str(root / "vault")],
                "extra_read_paths": [str(granted / "note.md")],
            }
        }
    )
    places = {"root": root, "outside": outside, "granted": granted}
    with pytest.raises(tool_errors.ToolError) as refused:
        _dispatch(root, cfg, "read_file", {"path": path.format(**places)})
    assert str(refused.value) == reason.format(**places)


def test_apply_edit_refuses_to_write_a_hidden_path(tmp_path: pathlib.Path) -> None:
    """The write half: a hidden path cannot be written either.

    Refusing the read while allowing the write would let the model plant content in a path
    the operator hid.
    """
    secret = tmp_path / ".env"
    secret.write_text(_SECRET, encoding="utf-8")
    with pytest.raises(tool_errors.ToolError, match="hidden from this run"):
        _dispatch(
            tmp_path,
            _hiding(tmp_path, ".env"),
            "apply_edit",
            {"path": ".env", "edits": [{"old_string": "leaked-xyz", "new_string": "PWNED"}]},
        )
    assert secret.read_text(encoding="utf-8") == _SECRET


def test_a_normal_path_is_untouched(tmp_path: pathlib.Path) -> None:
    (tmp_path / "main.py").write_text("x = 1\n", encoding="utf-8")
    out = _dispatch(tmp_path, _hiding(tmp_path, ".env"), "read_file", {"path": "main.py"})
    assert out["content"] == "x = 1\n"


@pytest.mark.parametrize("isolation", ["full", "partial", "none"])
def test_the_boundary_holds_at_every_isolation_level(
    tmp_path: pathlib.Path, isolation: kinds.IsolationLevel
) -> None:
    """Config values define the boundary, never the isolation level.

    `none` has no jail at all (and is what macOS resolves to), so a boundary that tracked
    the level would vanish exactly where it is the only one left.
    """
    (tmp_path / ".env").write_text(_SECRET, encoding="utf-8")
    d = _dispatcher(tmp_path, _hiding(tmp_path, ".env"), isolation)
    try:
        with pytest.raises(tool_errors.ToolError, match="hidden from this run"):
            d.dispatch("read_file", {"path": ".env"})
    finally:
        d.close()


def test_agent6s_own_secrets_are_denied_when_the_workspace_contains_them(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The builtin private dirs are denied under a workspace root that contains the config dir.

    root=$HOME would put `secrets.toml`, the provider keys, inside the tree the tools may
    reach with no hide_paths entry naming it.
    """
    root = tmp_path / "home"
    root.mkdir()
    monkeypatch.setenv("XDG_CONFIG_HOME", str(root / ".config"))
    monkeypatch.setenv("XDG_STATE_HOME", str(root / ".local" / "state"))
    cfg_dir = root / ".config" / "agent6"
    cfg_dir.mkdir(parents=True)
    (cfg_dir / "secrets.toml").write_text('[fake]\nKEY="fake-not-real"\n', encoding="utf-8")

    with pytest.raises(tool_errors.ToolError, match="hidden from this run"):
        _dispatch(root, config_model.Config(), "read_file", {"path": ".config/agent6/secrets.toml"})


def test_the_config_a_later_run_loads_cannot_be_written(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Persistence, not just disclosure.

    Editing `~/.config/agent6/config.toml` sets `isolation` / `run_commands` for the next run.
    """
    root = tmp_path / "home"
    root.mkdir()
    monkeypatch.setenv("XDG_CONFIG_HOME", str(root / ".config"))
    monkeypatch.setenv("XDG_STATE_HOME", str(root / ".local" / "state"))
    cfg_dir = root / ".config" / "agent6"
    cfg_dir.mkdir(parents=True)
    conf = cfg_dir / "config.toml"
    conf.write_text('[sandbox]\nisolation = "full"\n', encoding="utf-8")

    with pytest.raises(tool_errors.ToolError, match="hidden from this run"):
        _dispatch(
            root,
            config_model.Config(),
            "apply_edit",
            {
                "path": ".config/agent6/config.toml",
                "edits": [{"old_string": '"full"', "new_string": '"none"'}],
            },
        )
    assert 'isolation = "full"' in conf.read_text(encoding="utf-8")


def test_a_workspace_inside_a_private_dir_refuses_at_preflight(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A run every tool call would refuse is told why up front.

    One exactly-known case, not an enumeration.
    """
    from agent6.app import confine

    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "cfg"))
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "state"))
    inside = tmp_path / "state" / "agent6" / "somerepo"
    inside.mkdir(parents=True)
    refusal = confine.check_workspace_outside_private_dirs(inside)
    assert refusal is not None and "private" in refusal

    ordinary = tmp_path / "project"
    ordinary.mkdir()
    assert confine.check_workspace_outside_private_dirs(ordinary) is None


def test_a_state_dir_inside_the_workspace_refuses_at_preflight(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Preflight refuses a state base relocated inside the workspace.

    `XDG_STATE_HOME` pointing into it exposes transcripts and keys to jailed commands and
    stages them into commits; masking alone does not stop the auto-commit from staging them.
    """
    from agent6.app import confine

    workspace = tmp_path / "project"
    workspace.mkdir()
    monkeypatch.setenv("XDG_STATE_HOME", str(workspace / ".a6state"))

    refusal = confine.check_workspace_outside_private_dirs(workspace)
    assert refusal == (
        f"agent6's private directory {str(workspace / '.a6state' / 'agent6')!r} is inside the"
        f" workspace {str(workspace)!r}: its transcripts and keys would be readable by jailed"
        " commands and staged into commits. Start agent6 in a folder that does not hold it, such"
        " as a project's folder."
    )


def _install_at(
    monkeypatch: pytest.MonkeyPatch, environment: pathlib.Path, package: pathlib.Path
) -> None:
    """Stand this process's agent6 at a Python environment and a package folder."""
    from agent6 import host_path

    monkeypatch.setenv(host_path.ALLOW_INSTALL_ENV, "")
    monkeypatch.setattr(sys, "prefix", str(environment))
    monkeypatch.setattr(host_path, "__file__", str(package / "host_path.py"))


def test_a_run_refuses_an_agent6_installed_inside_the_workspace(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A jailed command writes the workspace, so it could rewrite an agent6 installed there.

    What it writes runs outside the jail when agent6 next starts.
    """
    from agent6 import host_path
    from agent6.app import confine

    workspace, outside = tmp_path / "project", tmp_path / "tools" / "agent6"
    (workspace / ".venv").mkdir(parents=True)
    outside.mkdir(parents=True)

    _install_at(monkeypatch, workspace / ".venv", workspace / ".venv" / "lib" / "agent6")
    refusal = host_path.install_refusal(workspace)
    assert refusal is not None and f"agent6 runs from {workspace / '.venv'}," in refusal
    assert "agent6 --allow-workspace-install <command>" in refusal

    # An editable install keeps the package apart from its environment.
    _install_at(monkeypatch, outside, workspace / "src" / "agent6")
    refusal = host_path.install_refusal(workspace)
    assert refusal is not None and f"agent6 runs from {workspace / 'src' / 'agent6'}," in refusal

    _install_at(monkeypatch, outside, outside / "lib" / "agent6")
    assert host_path.install_refusal(workspace) is None
    # A run started in a folder of the checkout writes the whole checkout.
    (workspace / ".git").mkdir()
    (workspace / "docs").mkdir()
    _install_at(monkeypatch, workspace / ".venv", outside / "lib" / "agent6")
    assert host_path.install_refusal(workspace / "docs") is not None
    # The refusal is one of a run's startup checks.
    _install_at(monkeypatch, workspace / ".venv", outside / "lib" / "agent6")
    startup = confine.config_refusal(config_model.Config(), "none", workspace)
    assert startup is not None and "--allow-workspace-install" in startup


def test_an_install_reached_through_a_link_in_the_workspace_refuses(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A link inside the workspace is workspace content: a command can point it anywhere."""
    from agent6 import host_path

    workspace, outside = tmp_path / "project", tmp_path / "tools" / "agent6"
    workspace.mkdir()
    outside.mkdir(parents=True)
    (workspace / "env").symlink_to(outside)

    _install_at(monkeypatch, workspace / "env", outside / "lib" / "agent6")
    assert host_path.install_refusal(workspace) is not None


def test_the_operator_allows_an_install_inside_the_workspace(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`AGENT6_ALLOW_WORKSPACE_INSTALL=1` is the opt-in, as `AGENT6_ALLOW_ROOT=1` is for root."""
    from agent6 import host_path

    workspace = tmp_path / "project"
    (workspace / ".venv").mkdir(parents=True)
    _install_at(monkeypatch, workspace / ".venv", workspace / ".venv" / "lib" / "agent6")
    assert host_path.install_refusal(workspace) is not None
    monkeypatch.setenv(host_path.ALLOW_INSTALL_ENV, "1")
    assert host_path.install_refusal(workspace) is None


@pytest.mark.parametrize("isolation", ["full", "partial", "none"])
def test_a_workspace_under_a_hidden_path_refuses_at_preflight(
    tmp_path: pathlib.Path, isolation: kinds.IsolationLevel
) -> None:
    """A workspace under a `sandbox.hide_paths` entry refuses before anything runs.

    Launched, the rootfs setup fails under the mask; with a write grant on the workspace the
    jailed command could write `.git/config` through it, and the in-process tools refuse
    every path there.
    """
    from agent6.app import confine

    hidden = tmp_path / "vault"
    workspace = hidden / "repo"
    workspace.mkdir(parents=True)
    for entry in (hidden, workspace):
        cfg = config_model.Config.model_validate({"sandbox": {"hide_paths": [str(entry)]}})
        refusal = confine.config_refusal(cfg, isolation, workspace)
        assert refusal is not None
        assert f"the workspace {str(workspace)!r} is under {str(entry)!r}" in refusal
        assert "Drop the entry from sandbox.hide_paths, or work in a directory outside" in refusal
    # An entry inside the workspace is what the key is for.
    inside = config_model.Config.model_validate(
        {"sandbox": {"hide_paths": [str(workspace / ".env")]}}
    )
    assert confine.check_workspace_outside_hidden_paths(inside, workspace) is None


# --- operator grants ---------------------------------------------------------


def _granting(
    read: pathlib.Path | None = None, write: pathlib.Path | None = None
) -> config_model.Config:
    sb: dict[str, Any] = {}
    if read is not None:
        sb["extra_read_paths"] = [str(read)]
    if write is not None:
        sb["extra_write_paths"] = [str(write)]
    return config_model.Config.model_validate({"sandbox": sb})


def test_an_absolute_path_inside_a_grant_is_readable(tmp_path: pathlib.Path) -> None:
    """The tools reach the trees the jail mounts for commands, by absolute path.

    An absolute path is the only way to name one, so grants would otherwise be unreachable.
    """
    root = tmp_path / "repo"
    root.mkdir()
    sdk = tmp_path / "sdk"
    sdk.mkdir()
    (sdk / "h.h").write_text("granted header\n", encoding="utf-8")
    out = _dispatch(root, _granting(read=sdk), "read_file", {"path": str(sdk / "h.h")})
    assert out["content"] == "granted header\n"


def test_a_granted_folder_is_listed_by_its_absolute_path(tmp_path: pathlib.Path) -> None:
    """The grant itself lists, and so does a folder below it."""
    root = tmp_path / "repo"
    root.mkdir()
    sdk = tmp_path / "sdk"
    (sdk / "include").mkdir(parents=True)
    (sdk / "include" / "h.h").write_text("granted header\n", encoding="utf-8")
    cfg = _granting(read=sdk)
    assert _dispatch(root, cfg, "read_file", {"path": str(sdk)}) == {"entries": ["include/"]}
    below = _dispatch(root, cfg, "read_file", {"path": str(sdk / "include")})
    assert below == {"entries": ["h.h"]}


@pytest.mark.parametrize("target", ["ungranted", "/etc/passwd"])
def test_an_absolute_path_outside_every_grant_is_refused(
    tmp_path: pathlib.Path, target: str
) -> None:
    root = tmp_path / "repo"
    root.mkdir()
    sdk = tmp_path / "sdk"
    sdk.mkdir()
    outside = tmp_path / "ungranted"
    outside.mkdir()
    (outside / "secret.txt").write_text("NOT granted\n", encoding="utf-8")
    path = "/etc/passwd" if target.startswith("/") else str(outside / "secret.txt")
    with pytest.raises(tool_errors.ToolError, match="Absolute"):
        _dispatch(root, _granting(read=sdk), "read_file", {"path": path})


def test_a_read_grant_is_not_writable(tmp_path: pathlib.Path) -> None:
    """`extra_read_paths` grants reading only, exactly as the jail mounts it."""
    root = tmp_path / "repo"
    root.mkdir()
    sdk = tmp_path / "sdk"
    sdk.mkdir()
    target = sdk / "h.h"
    target.write_text("granted header\n", encoding="utf-8")
    with pytest.raises(tool_errors.ToolError, match="Absolute"):
        _dispatch(
            root,
            _granting(read=sdk),
            "apply_edit",
            {"path": str(target), "edits": [{"old_string": "granted", "new_string": "PWNED"}]},
        )
    assert target.read_text(encoding="utf-8") == "granted header\n"


def test_a_write_grant_is_writable_and_readable(tmp_path: pathlib.Path) -> None:
    root = tmp_path / "repo"
    root.mkdir()
    out_dir = tmp_path / "artifacts"
    out_dir.mkdir()
    target = out_dir / "report.txt"
    target.write_text("before\n", encoding="utf-8")
    cfg = _granting(write=out_dir)
    _dispatch(
        root,
        cfg,
        "apply_edit",
        {"path": str(target), "edits": [{"old_string": "before", "new_string": "after"}]},
    )
    assert target.read_text(encoding="utf-8") == "after\n"
    assert _dispatch(root, cfg, "read_file", {"path": str(target)})["content"] == "after\n"


def test_denied_beats_a_grant(tmp_path: pathlib.Path) -> None:
    """A hide inside a granted region wins.

    The same precedence the jail uses when it masks a hidden path out of a broader mount.
    """
    root = tmp_path / "repo"
    root.mkdir()
    granted = tmp_path / "granted"
    (granted / "keys").mkdir(parents=True)
    (granted / "keys" / "id_rsa").write_text("PRIVATE\n", encoding="utf-8")
    cfg = config_model.Config.model_validate(
        {
            "sandbox": {
                "extra_read_paths": [str(granted)],
                "hide_paths": [str(granted / "keys")],
            }
        }
    )
    with pytest.raises(tool_errors.ToolError, match="hidden from this run"):
        _dispatch(root, cfg, "read_file", {"path": str(granted / "keys" / "id_rsa")})


def _hide_on_partial(
    root: pathlib.Path, path: str, extra: dict[str, object] | None = None
) -> str | None:
    from agent6.app import confine

    data: dict[str, object] = {"sandbox": {"hide_paths": [path], **(extra or {})}}
    return confine.check_hide_paths_support(
        config_model.Config.model_validate(data), "partial", root
    )


def test_hide_paths_refuses_the_launcher_grant_regions(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Preflight's region set covers everything the launcher grants, not only cwd and the extras.

    The launcher also grants /tmp, the system roots and the operator tool dirs; a hide_paths
    entry under those would otherwise pass preflight and stay readable, a silently inert
    explicit setting.
    """
    monkeypatch.chdir(tmp_path)
    tool_dir = pathlib.Path("/nonexistent-tools/bin")
    tool_env.tool_folders(monkeypatch, tool_dir)
    r = _hide_on_partial(tmp_path, "/tmp/secret-cache")
    assert r is not None and "/tmp" in r
    r = _hide_on_partial(tmp_path, "/etc/agent6-private")
    assert r is not None and "system dir" in r
    r = _hide_on_partial(tmp_path, str(tool_dir / "sub"))
    assert r is not None and f"{str(tool_dir)!r} (sandbox.tool_paths)" in r
    assert _hide_on_partial(tmp_path, "/nonexistent-elsewhere/private") is None


def test_hide_paths_under_dev_refuses_only_the_granted_device_nodes(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`partial` grants five /dev nodes and `sandbox.extra_device_paths`, not /dev itself.

    The region set held all of /dev, so a hide_paths entry on the host's /dev/shm refused the
    run. No jailed command can open /dev/shm.
    """
    monkeypatch.chdir(tmp_path)
    assert _hide_on_partial(tmp_path, "/dev/shm") is None
    assert _hide_on_partial(tmp_path, "/dev/shm/vault-token") is None
    r = _hide_on_partial(tmp_path, "/dev/null")
    assert r is not None and "device node" in r
    r = _hide_on_partial(tmp_path, "/dev")
    assert r is not None and "'/dev/null'" in r
    r = _hide_on_partial(tmp_path, "/dev/fuse", {"extra_device_paths": ["/dev/fuse"]})
    assert r is not None and "extra_device_paths" in r


def test_hide_paths_resolves_aliases_and_refuses_inner_grants(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A literal `..` refuses at config validation; a symlink alias resolves before containment.

    A grant inside the hidden tree exposes part of it and refuses too.
    """
    monkeypatch.chdir(tmp_path)
    with pytest.raises(Exception, match="'\\.\\.'"):
        _hide_on_partial(tmp_path, "/opt/../etc/shadow-file")
    link = tmp_path / "alias"
    link.symlink_to("/etc")
    assert _hide_on_partial(tmp_path, str(link / "agent6-private")) is not None
    hidden_tree = pathlib.Path("/nonexistent-vault")
    r = _hide_on_partial(
        tmp_path, str(hidden_tree), {"extra_read_paths": [str(hidden_tree / "inner")]}
    )
    assert r is not None and "extra_read_paths" in r


def test_full_refuses_a_grant_inside_a_hidden_path_and_masks_one_inside_a_grant(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Under `full` a grant inside a hidden path refuses; a hidden path inside a grant is masked.

    The launcher binds a grant through the mask above it, so the grant exposed part of the
    hidden tree to jailed commands while the file tools refused it.
    """
    from agent6.app import confine

    monkeypatch.chdir(tmp_path)
    vault = pathlib.Path("/nonexistent-vault")
    inside = config_model.Config.model_validate(
        {"sandbox": {"hide_paths": [str(vault)], "extra_read_paths": [str(vault / "inner")]}}
    )
    r = confine.check_hide_paths_support(inside, "full", tmp_path)
    assert r is not None and "lies inside it" in r and "extra_read_paths" in r
    holds = config_model.Config.model_validate(
        {"sandbox": {"hide_paths": [str(vault / "secret")], "extra_read_paths": [str(vault)]}}
    )
    assert confine.check_hide_paths_support(holds, "full", tmp_path) is None


def test_hide_paths_refuses_an_mcp_server_grant(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Each enabled server's own policy regions join the preflight set."""
    from agent6.app import confine

    monkeypatch.chdir(tmp_path)
    mcp_dir = pathlib.Path("/nonexistent-mcp-data")
    cfg = config_model.Config.model_validate(
        {
            "sandbox": {"hide_paths": [str(mcp_dir / "creds")]},
            "mcp": {
                "enabled": True,
                "servers": {
                    "srv": {
                        "command": ["fake-server"],
                        "sandbox": {"extra_read_paths": [str(mcp_dir)]},
                    }
                },
            },
        }
    )
    r = confine.check_hide_paths_support(cfg, "partial", tmp_path)
    assert r is not None and "mcp.servers.srv" in r

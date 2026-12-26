# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""`warn_sandbox_gaps`: the run-entry warning when the isolation confines less than its name.

`none`, `full` without Landlock, or `partial` on Landlock below ABI 3, where truncation is
unconfined.
"""

from __future__ import annotations

import os
import pathlib
import sys
import tempfile
from typing import Literal

import pytest

from agent6 import host_path, kinds, paths
from agent6.app import confine, reporter, sandbox_paths
from agent6.config import git_config, sandbox_config
from agent6.config import model as config_model
from agent6.sandbox import detect, tool_paths
from agent6.tools import policy
from tests import link_env


@pytest.fixture(autouse=True)
def _system_path(monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep the host's ungranted PATH folders out of tests that count warnings.

    A host can have `/snap/bin`, which agent6 adds to the PATH and no default grant shows.
    """
    monkeypatch.setenv("PATH", "/usr/bin:/bin")
    monkeypatch.setattr(tool_paths, "_tool_bin_dirs", tuple)


def _env(landlock_abi: int) -> detect.Environment:
    return detect.Environment(
        in_container=False,
        container_signals=(),
        kernel=detect.KernelInfo(raw="6.14.0", major=6, minor=14),
        userns_supported=True,
        landlock_abi=landlock_abi,
        seccomp_arch_supported=True,
        sandbox_available=True,
    )


def _cfg(
    tool_network: Literal["auto", "host", "session"] = "auto",
    isolation: kinds.IsolationLevel | Literal["auto", "container"] = "auto",
) -> config_model.Config:
    return config_model.Config(
        sandbox=sandbox_config.SandboxConfig(network=tool_network, isolation=isolation)
    )


@pytest.mark.parametrize("control", ["agent6", "model"])
def test_git_control_without_sandbox(
    control: Literal["agent6", "model"], tmp_path: pathlib.Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Unconfined agent6 git control warns and runs; the word names who manages history.

    Whether the model can also commit is the sandbox's business, so the warning rides the
    `none` banner and nothing refuses: the same config behaves the same however it was written.
    """
    cfg = config_model.Config(git=git_config.GitConfig(control=control))
    assert confine.config_refusal(cfg, "none", tmp_path) is None
    confine.warn_sandbox_gaps("none", _env(4), cfg, root=tmp_path)
    err = capsys.readouterr().err
    warning = (
        "git.control = 'agent6' is not enforced without the sandbox; "
        "a commit the model makes goes on the checkout's branch."
    )
    assert err.count(warning) == (1 if control == "agent6" else 0)


def test_an_allowed_install_inside_the_workspace_warns_at_every_start(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """The opt-in runs with a warning that names the path and the cost; no opt-in, no warning."""
    monkeypatch.setattr(sys, "prefix", str(tmp_path / ".venv"))
    monkeypatch.setenv(host_path.ALLOW_INSTALL_ENV, "1")
    confine.warn_sandbox_gaps("full", _env(4), _cfg(), root=tmp_path)
    err = capsys.readouterr().err
    assert f"agent6 runs from {tmp_path / '.venv'}, inside this workspace" in err
    assert "AGENT6_ALLOW_WORKSPACE_INSTALL" in err

    monkeypatch.setenv(host_path.ALLOW_INSTALL_ENV, "")
    confine.warn_sandbox_gaps("full", _env(4), _cfg(), root=tmp_path)
    assert "agent6 runs from" not in capsys.readouterr().err


@pytest.mark.parametrize("isolation", ["partial", "none"])
def test_every_auto_knob_names_its_degradation_below_full(
    isolation: kinds.IsolationLevel, tmp_path: pathlib.Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """`auto` network and `auto` protect_git each name what they resolve to, under `none` too.

    `none` printed the unsandboxed banner alone, so neither knob said where it had landed.
    """
    confine.warn_sandbox_gaps(isolation, _env(4), _cfg(), root=tmp_path)
    err = capsys.readouterr().err
    assert "sandbox.network = 'auto' requires sandbox.isolation = 'full'" in err
    assert "sandbox.protect_git = 'auto': bind-remounting .git read-only needs" in err
    assert err.count(f"resolved to '{isolation}'") >= 2


def test_none_warns_unsandboxed(tmp_path: pathlib.Path, capsys: pytest.CaptureFixture[str]) -> None:
    """The list of what is absent has to be complete, and the memory cap is not on it.

    The launcher applies the rlimit with confinement off, and the one-shot and detached paths
    set it in the child (`tests/sandbox/test_jail_unsandboxed.py`).
    """
    confine.warn_sandbox_gaps("none", _env(4), _cfg(), root=tmp_path)
    err = capsys.readouterr().err
    assert "UNSANDBOXED" in err
    assert "memory_limit_mib" in err


def test_full_without_landlock_warns(
    tmp_path: pathlib.Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """`full` on a Landlock-less kernel (ABI 0) silently lost a documented layer.

    The launcher's best-effort ruleset enforces nothing and no surface said so, breaking the "no
    silent downgrade, always loudly" contract.
    """
    confine.warn_sandbox_gaps("full", _env(0), _cfg(), root=tmp_path)
    err = capsys.readouterr().err
    assert "WARNING" in err
    assert "Landlock" in err


def test_full_with_landlock_is_silent(
    tmp_path: pathlib.Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(tool_paths, "linked_tools", tuple)
    confine.warn_sandbox_gaps("full", _env(2), _cfg(), root=tmp_path)
    assert capsys.readouterr().err == ""


@pytest.fixture
def tool_bins(tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch) -> pathlib.Path:
    """Provide the `.local/bin` of a HOME of the test's own, the one tool folder on the PATH."""
    folder = tmp_path / "home" / ".local" / "bin"
    folder.mkdir(parents=True)
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setattr(tool_paths, "_tool_bin_dirs", lambda: (folder,))
    return folder


def _program(path: pathlib.Path) -> pathlib.Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("#!/bin/sh\n", encoding="utf-8")
    path.chmod(0o755)
    return path


def test_a_start_says_nothing_of_a_link_that_leads_out_of_the_jail(
    tmp_path: pathlib.Path, tool_bins: pathlib.Path
) -> None:
    """Each start named the links its commands could not start, and what to grant for each.

    The grant it named was the folder a link ended in. `check sandbox` lists such links.
    """
    in_home = _program(tmp_path / "home" / "x.sh")
    (tool_bins / "x").symlink_to(in_home)
    middle = tmp_path / "links" / "y"
    middle.parent.mkdir()
    middle.symlink_to(_program(tmp_path / "opt" / "y"))
    (tool_bins / "y").symlink_to(middle)
    root = tmp_path / "repo"
    root.mkdir()
    cfg = _cfg(isolation="full")
    warnings: list[str] = []
    output = reporter.Reporter(out=print, err=warnings.append)
    for _start in range(2):
        confine.warn_sandbox_gaps("full", _env(2), cfg, root=root, reporter=output)
    assert warnings == []
    assert sandbox_paths.program_lookup(cfg, root, selected="full").hidden_tools() == [
        tool_paths.HiddenTool(tool_bins / "x", in_home),
        tool_paths.HiddenTool(tool_bins / "y", middle),
    ]


@pytest.mark.parametrize("isolation", ["partial", "full"])
def test_run_names_hidden_path_folders_in_search_order(
    isolation: kinds.IsolationLevel, tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Only existing folders outside the command grants need a notice, once per folder."""
    root, home, _ = _private_dirs_under(tmp_path, monkeypatch)
    monkeypatch.setattr(policy, "HOST_TMP", tmp_path / "host-tmp")
    first, second = home / "venv/bin", home / "custom"
    scanned = home / ".local/bin"
    for path in (first, second, scanned, root / "relative"):
        path.mkdir(parents=True)
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv(
        "PATH", f"{first}:relative::{home}/missing:{scanned}:/usr/bin:{second}:{first}/"
    )
    warnings: list[str] = []
    output = reporter.Reporter(out=print, err=warnings.append)

    def notices(cfg: config_model.Config) -> list[str]:
        warnings.clear()
        level = "none" if cfg.sandbox.isolation in ("none", "container") else isolation
        confine.warn_sandbox_gaps(level, _env(6), cfg, root=root, reporter=output)
        return [line for line in warnings if " on PATH;" in line]

    assert notices(_cfg(isolation=isolation)) == [
        f"[agent6] WARNING: Commands cannot run programs from {path} on PATH; "
        "add the folder of their installation to sandbox.tool_paths."
        for path in (first, second)
    ]
    granted = sandbox_config.SandboxConfig(
        isolation=isolation, extra_read_paths=(str(first.parent), str(second))
    )
    assert notices(config_model.Config(sandbox=granted)) == []
    assert notices(_cfg(isolation="none")) == []
    assert notices(_cfg(isolation="container")) == []


def test_run_checks_path_links_and_targets_including_the_fixed_tail(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Neither a visible target nor a mounted link alone makes a PATH entry usable."""
    root, home, _ = _private_dirs_under(tmp_path, monkeypatch)
    link = home / "link"
    link.symlink_to(root)
    tail = home / ".local/bin"
    tail.parent.mkdir()
    target = home / "tools"
    target.mkdir()
    tail.symlink_to(target)
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("PATH", f"/usr/bin:{link}")
    monkeypatch.setattr(tool_paths, "_tool_bin_dirs", lambda: (tail,))

    confine.warn_sandbox_gaps("full", _env(6), _cfg(isolation="full"), root=root)
    said = capsys.readouterr().err.splitlines()
    assert [line for line in said if " on PATH;" in line] == [
        f"[agent6] WARNING: Commands cannot run programs from {link} on PATH; "
        "add the folder of their installation to sandbox.tool_paths."
    ]
    # The fixed tail is a default tool folder: its one warning says what to list in its place.
    assert [line for line in said if str(tail) in line] == [
        "[agent6] WARNING: sandbox.tool_paths default entry ~/.local/bin is not granted: it goes"
        f" through a link you can change: {tail} -> {target}. To run its programs in the jail,"
        f" put {target} in its place in sandbox.tool_paths, and add it to PATH."
    ]


def test_run_checks_path_folders_of_a_linked_grant_where_full_binds_it(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """The PATH check read a linked grant at its target, which a full jail does not mount.

    The launcher binds the target at the configured name: the run asked to grant that name,
    already granted, and said nothing of the target's own spelling.
    """
    root, home, _ = _private_dirs_under(tmp_path, monkeypatch)
    real, link = home / "tool-1.2", home / "tool"
    (real / "bin").mkdir(parents=True)
    link.symlink_to(real, target_is_directory=True)
    link_env.system_links(monkeypatch, link)
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("PATH", f"/usr/bin:{link / 'bin'}:{real / 'bin'}")
    granted = sandbox_config.SandboxConfig(isolation="full", extra_read_paths=(str(link),))

    confine.warn_sandbox_gaps("full", _env(6), config_model.Config(sandbox=granted), root=root)
    assert [line for line in capsys.readouterr().err.splitlines() if " on PATH;" in line] == [
        f"[agent6] WARNING: Commands cannot run programs from {real / 'bin'} on PATH; "
        "add the folder of their installation to sandbox.tool_paths."
    ]


def test_each_unshown_folder_has_one_key_that_adds_it_or_the_reason_why_none_does(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Four texts each chose a key, and two of them named one that does not work.

    The launcher binds no tool folder in /etc or /dev, as spelled or where a link leads.
    """
    usr = tmp_path / "usr"
    usr.mkdir()
    (tmp_path / "var").mkdir()
    (usr / "local").symlink_to(tmp_path / "var", target_is_directory=True)
    (tmp_path / "shm").symlink_to("/dev/shm", target_is_directory=True)
    monkeypatch.setattr(tool_paths, "SYSTEM_BINDS", (usr,))
    snap = tool_paths.FolderAdvice(reason="snap programs do not start in a jail")
    read = tool_paths.FolderAdvice(key="sandbox.extra_read_paths")
    tool = tool_paths.FolderAdvice(key="sandbox.tool_paths")
    for folder, advice in {
        "/snap/bin": snap,
        "/var/lib/snapd/snap/bin": snap,
        "/dev/shm/x/bin": read,
        tmp_path / "shm" / "x": read,
        "/etc/x/bin": read,
        "/opt/x/bin": tool,
        usr / "local" / "bin": tool,
    }.items():
        assert tool_paths.folder_advice(pathlib.Path(folder)) == advice, folder


_BIN_DIRS = tool_paths._tool_bin_dirs


@pytest.mark.parametrize("isolation", ["partial", "full"])
@pytest.mark.parametrize("on_path", [True, False])
def test_a_start_says_nothing_of_the_folder_of_snap_programs(
    isolation: kinds.IsolationLevel,
    on_path: bool,
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Each start said to grant `/snap/bin`, and no snap program starts with it granted.

    agent6 searches the folder where the user's PATH does not name it, too. It said so of the
    folder that snapd has on Fedora and Arch as well, which only the user's PATH names.
    """
    root, home, _ = _private_dirs_under(tmp_path, monkeypatch)
    monkeypatch.setattr(policy, "HOST_TMP", tmp_path / "host-tmp")
    snap, other = tmp_path / "snap" / "bin", tmp_path / "venv" / "bin"
    snapd = tmp_path / "snapd" / "snap" / "bin"
    for folder in (snap, snapd, other):
        folder.mkdir(parents=True)
    monkeypatch.setattr(tool_paths, "SNAP_BINS", (snap, snapd))
    monkeypatch.setattr(tool_paths, "_tool_bin_dirs", _BIN_DIRS)
    monkeypatch.setenv("HOME", str(home))
    path = [*([str(snap)] * on_path), *([str(snapd)] * on_path), str(other), "/usr/bin:/bin"]
    monkeypatch.setenv("PATH", ":".join(path))
    said: list[str] = []
    output = reporter.Reporter(out=print, err=said.append)
    cfg = _cfg(isolation=isolation)
    confine.warn_sandbox_gaps(isolation, _env(6), cfg, root=root, reporter=output)
    searched = tool_paths.jail_search_path().split(":")
    assert str(snap) in searched and (str(snapd) in searched) is on_path
    assert not [line for line in said if str(snap) in line or str(snapd) in line]
    assert [line for line in said if str(other) in line] == [
        f"[agent6] WARNING: Commands cannot run programs from {other} on PATH; "
        "add the folder of their installation to sandbox.tool_paths."
    ]


@pytest.mark.parametrize("isolation", ["partial", "full"])
def test_a_path_folder_in_dev_shm_is_named_with_the_key_that_adds_it(
    isolation: kinds.IsolationLevel, tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The launcher binds no tool folder in /dev, so `sandbox.tool_paths` adds nothing there."""
    shm = pathlib.Path("/dev/shm")
    if not os.access(shm, os.W_OK):
        pytest.skip("needs a writable /dev/shm")
    said: list[str] = []
    output = reporter.Reporter(out=print, err=said.append)
    with tempfile.TemporaryDirectory(prefix="agent6-warned-", dir=shm) as folder:
        monkeypatch.setenv("PATH", f"{folder}:/usr/bin:/bin")
        cfg = _cfg(isolation=isolation)
        confine.warn_sandbox_gaps(isolation, _env(6), cfg, root=tmp_path, reporter=output)
    assert [line for line in said if folder in line] == [
        f"[agent6] WARNING: Commands cannot run programs from {folder} on PATH; "
        "add the folder of their installation to sandbox.extra_read_paths."
    ]


def test_a_tool_dragging_a_home_dir_into_the_jail_is_not_a_per_run_warning(
    tmp_path: pathlib.Path, capsys: pytest.CaptureFixture[str], tool_bins: pathlib.Path
) -> None:
    """A tool dragging a home dir into the jail is not a per-run warning.

    `~/bin/x -> ~/.ssh/helper` mounts ~/.ssh read-only into the jail, which stays allowed: the
    operator placed the symlink, and guessing which dirs hold keys would be enumerating badness. On
    a normal machine every uv-installed tool in ~/.local/bin points into ~/.local/share, so a per-
    run warning fires a dozen times and buries the messages that matter; `agent6 check sandbox`
    lists the mount, where someone is asking.
    """
    (tool_bins / "x").symlink_to(_program(tmp_path / "home" / ".ssh" / "helper"))
    root = tmp_path / "repo"
    root.mkdir()
    confine.warn_sandbox_gaps("full", _env(2), _cfg(), root=root)
    assert capsys.readouterr().err == ""


def test_partial_auto_warns_tool_network_degrade(
    tmp_path: pathlib.Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """`partial` with network='auto' says it degrades to the host network, and what that reaches.

    The secure default cannot be offline on `partial` (no netns); the degrade is never silent.
    """
    confine.warn_sandbox_gaps("partial", _env(4), _cfg("auto"), root=tmp_path)
    err = capsys.readouterr().err
    assert "WARNING" in err and "jailed commands share this host's network" in err
    assert "including 127.0.0.1 and the cloud metadata address 169.254.169.254" in err


@pytest.mark.parametrize("abi", [1, 2])
def test_partial_below_abi3_warns_truncate_unconfined(
    tmp_path: pathlib.Path, capsys: pytest.CaptureFixture[str], abi: int
) -> None:
    """`partial` below Landlock ABI 3 warns that truncate is unconfined.

    ABI 1 and 2 do not confine truncate, so a jailed command can truncate files outside its write
    grants; `auto` still resolves to `partial` there, so the over-promise is said once per run,
    naming ABI 3 and Linux 6.2.
    """
    confine.warn_sandbox_gaps("partial", _env(abi), _cfg("host"), root=tmp_path)
    err = capsys.readouterr().err
    assert "WARNING" in err and "truncat" in err
    assert "ABI 3" in err and "6.2" in err


def test_partial_abi3_plus_is_silent_on_truncate(
    tmp_path: pathlib.Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """From ABI 3 up Landlock confines truncation, so no truncate warning."""
    confine.warn_sandbox_gaps("partial", _env(3), _cfg("host"), root=tmp_path)
    assert "truncat" not in capsys.readouterr().err


def test_partial_allow_says_nothing_about_the_network(
    tmp_path: pathlib.Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    # An operator who set network='host' asked for the tool to have the
    # network, so no degrade warning for it. `.git` is a separate degrade and
    # is expected here: `partial` cannot protect it at all.
    confine.warn_sandbox_gaps("partial", _env(4), _cfg("host"), root=tmp_path)
    err = capsys.readouterr().err
    assert "network" not in err.lower().split("jailed commands can write .git")[-1]
    assert "jailed commands can write .git" in err


def test_partial_warning_names_shared_tmp_and_persistent_home(
    tmp_path: pathlib.Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """The `partial` warnings name the shared /tmp and the persistent HOME.

    `full` gives each run a private /tmp tmpfs with HOME (/tmp/agent6-home) inside it, gone when the
    run ends; `partial` has no mount namespace, so /tmp is the host's and HOME is the persistent
    cache dir. The HOME warning stands on its own rather than riding the .git warning, which
    `protect_git = "off"` removes.
    """
    for cfg in (
        _cfg(),
        config_model.Config(sandbox=sandbox_config.SandboxConfig(protect_git="off")),
    ):
        confine.warn_sandbox_gaps("partial", _env(4), cfg, root=tmp_path)
        err = capsys.readouterr().err
        assert str(paths.jail_cache_home(tmp_path)) in err
        assert "/tmp/agent6-home" not in err
        assert "persists across runs" in err and "executable" in err
        assert ("jailed commands can write .git" in err) == cfg.protects_git


def test_full_cache_home_warns_naming_the_cost(
    tmp_path: pathlib.Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """`home = "cache"` under `full` is an explicit widening.

    It runs, with a loud warning naming the persistence and the executable grant. The default HOME
    under `full` warns nothing.
    """
    confine.warn_sandbox_gaps(
        "full",
        _env(4),
        config_model.Config(sandbox=sandbox_config.SandboxConfig(home="cache")),
        root=tmp_path,
    )
    err = capsys.readouterr().err
    assert "sandbox.home = 'cache'" in err and str(paths.jail_cache_home(tmp_path)) in err
    assert "persists across runs" in err and "executable" in err
    confine.warn_sandbox_gaps("full", _env(4), _cfg(), root=tmp_path)
    assert str(paths.jail_cache_home(tmp_path)) not in capsys.readouterr().err


def test_a_cleartext_credential_endpoint_warns_at_run_entry(
    tmp_path: pathlib.Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """A cleartext credential endpoint warns once at run entry and never refuses.

    Sending a credential over plaintext http to a non-loopback host is explicit but discouraged
    config: the warning names the endpoint and the cost. A clean config warns nothing.
    """
    cfg = config_model.Config.model_validate(
        {
            "providers": {
                "corp": {
                    "backend": "openai",
                    "base_url": "http://llm.corp.internal/v1",
                    "api_key_env": "K",
                }
            }
        }
    )
    confine.warn_cleartext_credential_endpoints(cfg)
    err = capsys.readouterr().err
    assert "WARNING" in err and "[providers.corp]" in err and "plaintext http" in err
    confine.warn_cleartext_credential_endpoints(config_model.Config())
    assert capsys.readouterr().err == ""


def test_explicit_block_refuses_on_partial(tmp_path: pathlib.Path) -> None:
    """network='session' is an ENFORCE setting.

    It needs a netns only `full` provides, so on `partial` we refuse (name what's unsupported + the
    fix) rather than run silently under-confined. 'auto' degrades instead.
    """
    err = confine.check_network_support(_cfg("session"), "partial")
    assert err is not None
    assert "sandbox.network = 'session'" in err and "auto" in err and "full" in err
    # auto is NOT refused (it degrades with a warning) -> None.
    assert confine.check_network_support(_cfg("auto"), "partial") is None
    # On `full`, `session` is enforceable -> no refusal.
    assert confine.check_network_support(_cfg("session"), "full") is None


def test_the_lookup_names_only_links_whose_program_the_jail_does_not_show(
    tmp_path: pathlib.Path, tool_bins: pathlib.Path
) -> None:
    """A link that starts, starts nowhere, or lies in a hidden folder gets no line of its own.

    `x` leads into $HOME itself and `y` into a folder beside the tool folder, which no jail
    shows. `z` leads into the tool folder, `sh` into /usr, `data` to a file nothing executes,
    and `gone` to no file.
    """
    home = tmp_path / "home"
    in_home = _program(home / "x.sh")
    (home / "data.txt").write_text("data\n", encoding="utf-8")
    for name, target in {
        "x": in_home,
        "y": _program(home / "tools" / "y.sh"),
        "z": _program(tool_bins / "z.sh"),
        "sh": pathlib.Path("/bin/sh"),
        "data": home / "data.txt",
        "gone": home / "gone.sh",
    }.items():
        (tool_bins / name).symlink_to(target)
    root = tmp_path / "repo"
    root.mkdir()

    def named(cfg: config_model.Config) -> list[tool_paths.HiddenTool]:
        return sandbox_paths.program_lookup(cfg, root, selected="full").hidden_tools()

    assert named(_cfg(isolation="full")) == [
        tool_paths.HiddenTool(tool_bins / "x", in_home),
        tool_paths.HiddenTool(tool_bins / "y", home / "tools" / "y.sh"),
    ]
    hiding = sandbox_config.SandboxConfig(isolation="full", hide_paths=(str(tool_bins),))
    assert named(config_model.Config(sandbox=hiding)) == []


def test_partial_warns_loudly_when_a_grant_exposes_the_private_dirs(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Granting a region containing the config dir is a choice the operator may mean.

    Real protection remains on `partial` (writes stay confined, seccomp applies), so refusing would
    be paternalism. It warns instead and names what becomes readable. `full` masks the same grant
    and says nothing.
    """
    home = tmp_path / "home"
    cfg_dir = home / ".config" / "agent6"
    (cfg_dir / "agent6").mkdir(parents=True, exist_ok=True)
    monkeypatch.setenv("XDG_CONFIG_HOME", str(cfg_dir))
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "state"))
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(tool_paths, "linked_tools", tuple)
    cfg = config_model.Config(sandbox=sandbox_config.SandboxConfig(extra_read_paths=(str(home),)))

    confine.warn_sandbox_gaps("partial", _env(4), cfg, root=tmp_path)
    err = capsys.readouterr().err
    assert "WARNING" in err and "can read" in err
    assert str(cfg_dir) in err and str(home) in err
    assert confine.check_hide_paths_support(cfg, "partial", tmp_path) is None  # warned, not refused

    confine.warn_sandbox_gaps("full", _env(4), cfg, root=tmp_path)
    assert str(cfg_dir) not in capsys.readouterr().err


def _private_dirs_under(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> tuple[pathlib.Path, pathlib.Path, pathlib.Path]:
    """Return the workspace, a home holding the config dir, and the config dir."""
    ws = tmp_path / "ws"
    home = tmp_path / "home"
    (home / ".config" / "agent6").mkdir(parents=True)
    ws.mkdir()
    monkeypatch.setenv("XDG_CONFIG_HOME", str(home / ".config"))
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "state"))
    monkeypatch.chdir(ws)
    monkeypatch.setattr(tool_paths, "linked_tools", tuple)
    # A host keeps its home outside /tmp; pytest's default temp folder is inside it.
    monkeypatch.setattr(sandbox_paths, "PARTIAL_SYSTEM_RW", ())
    return ws, home, paths.global_config_dir()


def _exposures(
    cfg: config_model.Config, root: pathlib.Path, capsys: pytest.CaptureFixture[str]
) -> list[str]:
    confine.warn_sandbox_gaps("partial", _env(4), cfg, root=root)
    return [
        line.removeprefix("[agent6] WARNING: ")
        for line in capsys.readouterr().err.splitlines()
        if line.startswith("[agent6] WARNING: jailed commands can read")
    ]


def test_a_read_grant_over_the_config_dir_keeps_its_warning(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """A read grant holding the config dir warns that commands can read it, and no more."""
    ws, home, cfg_dir = _private_dirs_under(tmp_path, monkeypatch)
    cfg = config_model.Config(sandbox=sandbox_config.SandboxConfig(extra_read_paths=(str(home),)))
    assert _exposures(cfg, ws, capsys) == [
        f"jailed commands can read {cfg_dir}, because it sits inside {home}"
        " (sandbox.extra_read_paths). Every command this run starts can read what agent6 keeps"
        " there (provider keys, transcripts, notes, run history). Hiding it under that grant"
        " requires sandbox.isolation = 'full', but this run resolved to 'partial'."
    ]


@pytest.mark.parametrize("also_read", [False, True])
def test_a_write_grant_over_the_config_dir_says_commands_can_change_it(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    also_read: bool,
) -> None:
    """Under `partial` a write grant holding the config dir warned only that commands could read it.

    A command could rewrite `config.toml`, which every later run loads. A read grant over the
    same folder, listed before the write grant, hid the write too.
    """
    ws, home, cfg_dir = _private_dirs_under(tmp_path, monkeypatch)
    reads = (str(home),) if also_read else ()
    cfg = config_model.Config(
        sandbox=sandbox_config.SandboxConfig(
            extra_read_paths=reads, extra_write_paths=(str(home / ".config"),)
        )
    )
    assert _exposures(cfg, ws, capsys) == [
        f"jailed commands can read and write {cfg_dir}, because it sits inside {home / '.config'}"
        " (sandbox.extra_write_paths). Every command this run starts can read and change what"
        " agent6 keeps there (provider keys, transcripts, notes, run history). A command can"
        " change agent6's config, which every later run loads, hooks and MCP servers included."
        " Hiding it under that grant requires sandbox.isolation = 'full', but this run resolved"
        " to 'partial'."
    ]


def test_a_write_grant_over_the_state_base_says_commands_can_change_it(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """A write grant holding the state base says commands can write it, without the config cost."""
    ws, _home, _cfg_dir = _private_dirs_under(tmp_path, monkeypatch)
    shared = tmp_path / "shared"
    shared.mkdir()
    monkeypatch.setenv("XDG_STATE_HOME", str(shared / "state"))
    base = paths.state_base()
    cfg = config_model.Config(
        sandbox=sandbox_config.SandboxConfig(extra_write_paths=(str(shared),))
    )
    assert _exposures(cfg, ws, capsys) == [
        f"jailed commands can read and write {base}, because it sits inside {shared}"
        " (sandbox.extra_write_paths). Every command this run starts can read and change what"
        " agent6 keeps there (provider keys, transcripts, notes, run history). Hiding it under"
        " that grant requires sandbox.isolation = 'full', but this run resolved to 'partial'."
    ]


def test_the_workspace_itself_counts_as_a_granted_region(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Verified live before this existed.

    With the config dir INSIDE the workspace, a jailed `cat` on `partial` printed secrets.toml. The
    workspace is granted implicitly, so it has to be checked like any other region.
    """
    cfg_dir = tmp_path / ".config" / "agent6"
    (cfg_dir / "agent6").mkdir(parents=True, exist_ok=True)
    monkeypatch.setenv("XDG_CONFIG_HOME", str(cfg_dir))
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "state"))
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(tool_paths, "linked_tools", tuple)

    confine.warn_sandbox_gaps("partial", _env(4), config_model.Config(), root=tmp_path)
    assert str(cfg_dir) in capsys.readouterr().err


def test_partial_refuses_an_explicit_hide_entry_it_cannot_mask(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`partial` refuses an explicit hide_paths entry it cannot mask.

    An operator who wrote hide_paths down asked explicitly: a default degrades with a warning, an
    explicit value refuses rather than being silently ineffective.
    """
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "cfg"))
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "state"))
    ws = tmp_path / "ws"
    ws.mkdir()
    monkeypatch.chdir(ws)
    hidden = ws / "cred.txt"
    cfg = config_model.Config(sandbox=sandbox_config.SandboxConfig(hide_paths=(str(hidden),)))
    err = confine.check_hide_paths_support(cfg, "partial", ws)
    assert err is not None and str(hidden) in err
    assert confine.check_hide_paths_support(cfg, "full", ws) is None


@pytest.mark.parametrize("server_network", ["host", "session"])
def test_a_server_s_network_files_are_named_as_what_they_are(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, server_network: str
) -> None:
    """A host-network server's resolver and TLS files were named as its `extra_read_paths`."""
    if not policy.host_network_reads():
        pytest.skip("this host has no resolver or TLS files")
    netfile = policy.host_network_reads()[0]
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "cfg"))
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "state"))
    monkeypatch.setattr(tool_paths, "linked_tools", tuple)
    server = {"command": ["/bin/true"], "sandbox": {"network": server_network}}
    cfg = config_model.Config.model_validate(
        {
            "sandbox": {"network": "session", "hide_paths": [str(netfile)]},
            "mcp": {"enabled": True, "servers": {"fs": server}},
        }
    )
    err = confine.check_hide_paths_support(cfg, "full", tmp_path)
    if server_network == "session":
        assert err is None
        return
    assert err == (
        f"sandbox.hide_paths lists {str(netfile)!r}, and {str(netfile)!r} (what name resolution"
        " and TLS verification read for [mcp.servers.fs]) lies inside it: a grant inside a"
        " hidden path is bound through the mask and exposes that part of it. Drop the grant or"
        " the entry."
    )


def test_a_plain_partial_run_neither_warns_nor_refuses(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    # Private homes OUTSIDE every `partial` grant region (/tmp is granted RW,
    # so a tmp-based home is genuinely exposed there -- the twin below pins
    # that as a true positive). The normal ~/.local layout is this case. The
    # cache stays where the suite put it: the jail's HOME lives there, and the
    # policy build creates it.
    for var in ("CONFIG", "STATE", "DATA"):
        monkeypatch.setenv(f"XDG_{var}_HOME", f"/nonexistent-private/{var.lower()}")
    ws = tmp_path / "ws"
    ws.mkdir()
    monkeypatch.chdir(ws)
    monkeypatch.setattr(tool_paths, "linked_tools", tuple)
    cfg = config_model.Config(
        sandbox=sandbox_config.SandboxConfig(network="host", protect_git="off")
    )
    confine.warn_sandbox_gaps("partial", _env(6), cfg, root=tmp_path)
    err = capsys.readouterr().err
    # `partial`'s persistent HOME is the one notice every such run carries;
    # nothing here is an exposure.
    assert err.count("WARNING") == 1 and str(paths.jail_cache_home(tmp_path)) in err, err
    assert "can read" not in err
    assert confine.check_hide_paths_support(cfg, "partial", tmp_path) is None


@pytest.mark.parametrize(
    ("isolation", "network", "abi", "reachable"),
    [
        ("partial", "host", 5, True),
        ("partial", "host", 6, False),
        ("full", "host", 5, True),
        ("full", "host", 0, True),
        ("full", "session", 5, False),
    ],
)
def test_unscoped_sockets_and_signals_are_warned_where_the_host_is_shared(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    isolation: kinds.IsolationLevel,
    network: Literal["session", "host"],
    abi: int,
    reachable: bool,
) -> None:
    """Below Landlock ABI 6, a host daemon's socket stays in reach, and under `partial` a signal."""
    for var in ("CONFIG", "STATE", "DATA"):
        monkeypatch.setenv(f"XDG_{var}_HOME", f"/nonexistent-private/{var.lower()}")
    monkeypatch.setattr(tool_paths, "linked_tools", tuple)
    cfg = config_model.Config(
        sandbox=sandbox_config.SandboxConfig(network=network, protect_git="off")
    )
    confine.warn_sandbox_gaps(isolation, _env(abi), cfg, root=tmp_path)
    err = capsys.readouterr().err
    assert ("host daemon on an abstract unix socket" in err) is reachable, err
    assert ("signal any process of yours" in err) is (reachable and isolation == "partial"), err


def test_partial_warns_when_private_state_sits_in_a_granted_region(
    tmp_path: pathlib.Path,
    host_tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """`partial` warns when private state sits in a granted region.

    The launcher under `partial` grants the host's shared /tmp read-write, so private dirs
    under it are readable by every command; a preflight that sees only cwd and the extra
    grants misses them.
    """
    config_home = host_tmp_path / "config"
    state_home = host_tmp_path / "state"
    monkeypatch.setenv("XDG_CONFIG_HOME", str(config_home))
    monkeypatch.setenv("XDG_STATE_HOME", str(state_home))
    ws = tmp_path / "ws"
    ws.mkdir()
    monkeypatch.chdir(ws)
    config_dir = paths.global_config_dir().resolve()
    state_dir = paths.state_base().resolve()
    assert config_dir == config_home / "agent6"
    assert state_dir == state_home / "agent6"
    for private in (config_dir, state_dir):
        private.mkdir(parents=True)
        assert private.is_relative_to(pathlib.Path("/tmp").resolve())
        assert not private.is_relative_to(ws.resolve())
    monkeypatch.setattr(tool_paths, "linked_tools", tuple)
    cfg = config_model.Config(
        sandbox=sandbox_config.SandboxConfig(network="host", protect_git="off")
    )
    confine.warn_sandbox_gaps("partial", _env(4), cfg, root=ws)
    err = capsys.readouterr().err
    for private in (config_dir, state_dir):
        assert (
            f"jailed commands can read and write {private}, because it sits inside /tmp"
            " (the host's shared /tmp)."
        ) in err
    assert err.count("A command can change agent6's config") == 1


def test_partial_names_the_workspace_when_it_sits_inside_a_private_dir(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """A workspace inside the state dir was told the state dir "sits inside" the workspace.

    Jailed commands read the workspace, the granted part of the private dir, not the dir.
    """
    for var in ("CONFIG", "STATE", "DATA", "CACHE"):
        monkeypatch.setenv(f"XDG_{var}_HOME", str(tmp_path / var.lower()))
    ws = paths.state_base() / "ws"
    ws.mkdir(parents=True)
    monkeypatch.chdir(ws)
    monkeypatch.setattr(tool_paths, "linked_tools", tuple)
    cfg = config_model.Config(
        sandbox=sandbox_config.SandboxConfig(network="host", protect_git="off")
    )
    confine.warn_sandbox_gaps("partial", _env(4), cfg, root=ws)
    err = capsys.readouterr().err
    expected = (
        f"jailed commands can read and write {ws}, which sits inside {paths.state_base()}"
        " (the workspace)."
    )
    assert expected in err, err
    assert f"write {paths.state_base()}," not in err


def test_the_unsandboxed_warning_names_the_variable_that_disabled_the_jail(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Under AGENT6_DISABLE_SANDBOX=1 the warning blamed `auto` for finding no mechanism."""
    monkeypatch.setenv("AGENT6_DISABLE_SANDBOX", "1")
    monkeypatch.setattr(tool_paths, "linked_tools", tuple)
    confine.warn_sandbox_gaps("none", _env(4), config_model.Config(), root=tmp_path)
    err = capsys.readouterr().err
    banner = next(line for line in err.splitlines() if "UNSANDBOXED" in line)
    assert "running UNSANDBOXED (AGENT6_DISABLE_SANDBOX=1 is set)" in banner, err
    assert "resolved to 'none'" not in banner and "found no confinement" not in banner


def test_root_on_partial_names_what_it_costs(
    tmp_path: pathlib.Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Root on `partial` warns and names what it costs.

    Running as root is the operator's explicit widening, so it warns rather than refuses, and the
    warning names the cost, not just the choice. Verified as real uid 0: under `partial` a jailed
    command reads /etc/shadow, /etc/sudoers and the host's ssh private keys, because Landlock grants
    the documented read-only system set and root stops file permissions narrowing it. The root
    banner names running as root; it does not name this.
    """
    monkeypatch.setattr(tool_paths, "linked_tools", tuple)
    monkeypatch.setattr("agent6.paths.is_root", lambda: True)
    confine.warn_sandbox_gaps(
        "partial",
        _env(4),
        config_model.Config(sandbox=sandbox_config.SandboxConfig(protect_git="off")),
        root=tmp_path,
    )
    err = capsys.readouterr().err
    assert "running as root" in err
    assert "/etc/shadow" in err and "ssh private keys" in err


def test_root_on_full_says_nothing_about_it(
    tmp_path: pathlib.Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Root on `full` says nothing about it.

    `full` pivots into a minimal rootfs: verified as real uid 0, its /etc holds a single entry and
    none of those files exist. A warning there would name a cost the operator is not paying.
    """
    monkeypatch.setattr(tool_paths, "linked_tools", tuple)
    monkeypatch.setattr("agent6.paths.is_root", lambda: True)
    confine.warn_sandbox_gaps("full", _env(4), config_model.Config(), root=tmp_path)
    assert capsys.readouterr().err == ""


def test_a_normal_user_on_partial_is_not_told_about_root(
    tmp_path: pathlib.Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(tool_paths, "linked_tools", tuple)
    monkeypatch.setattr("agent6.paths.is_root", lambda: False)
    confine.warn_sandbox_gaps(
        "partial",
        _env(4),
        config_model.Config(sandbox=sandbox_config.SandboxConfig(protect_git="off")),
        root=tmp_path,
    )
    assert "running as root" not in capsys.readouterr().err


def test_auto_degrade_warns_with_the_reason(
    tmp_path: pathlib.Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    """The degrade ITSELF is loud, not only its consequences.

    Auto landing on `partial` printed the network/protect_git consequences but never why `full` was
    skipped. One owner (detect.degrade_reason) feeds this line, check sandbox, and check config.
    """
    monkeypatch.setattr(tool_paths, "linked_tools", tuple)

    def _why(_env: object) -> str:
        return "userns blocked (test)"

    monkeypatch.setattr("agent6.sandbox.detect.degrade_reason", _why)
    confine.warn_sandbox_gaps("partial", _env(4), _cfg(), root=tmp_path)
    err = capsys.readouterr().err
    assert "'auto' resolved to 'partial', not 'full', because userns blocked (test)" in err


def test_explicit_partial_has_no_degrade_line(
    tmp_path: pathlib.Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    """An operator who WROTE `partial` chose it; nothing degraded."""
    monkeypatch.setattr(tool_paths, "linked_tools", tuple)

    def _why(_env: object) -> str:
        return "userns blocked (test)"

    monkeypatch.setattr("agent6.sandbox.detect.degrade_reason", _why)
    confine.warn_sandbox_gaps("partial", _env(4), _cfg(isolation="partial"), root=tmp_path)
    err = capsys.readouterr().err
    assert "not 'full'" not in err


def test_unsandboxed_origin_says_auto_or_the_operator(
    tmp_path: pathlib.Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    """The UNSANDBOXED banner attributes `isolation = 'none'` to the host or to the operator.

    `auto` resolves there on a host with no confinement mechanism, and the banner names that
    cause; the operator's own `none` is named as the setting.
    """
    monkeypatch.setattr(tool_paths, "linked_tools", tuple)

    def _why(_env: object) -> str:
        return "nothing here (test)"

    monkeypatch.setattr("agent6.sandbox.detect.degrade_reason", _why)
    confine.warn_sandbox_gaps("none", _env(0), _cfg(), root=tmp_path)
    err = capsys.readouterr().err
    assert "running UNSANDBOXED (nothing here (test))" in err
    assert "sandbox.isolation = none" not in err
    confine.warn_sandbox_gaps("none", _env(0), _cfg(isolation="none"), root=tmp_path)
    err = capsys.readouterr().err
    assert "running UNSANDBOXED (sandbox.isolation = none)" in err


def test_a_grant_of_the_home_directory_or_above_it_warns(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A read or write grant of `$HOME` exposed other tools' credential files with no warning."""
    home = tmp_path / "home" / "me"
    (home / "sdk").mkdir(parents=True)
    monkeypatch.setenv("HOME", str(home))

    def lines(read: tuple[str, ...] = (), write: tuple[str, ...] = ()) -> tuple[str, ...]:
        sandbox = sandbox_config.SandboxConfig(extra_read_paths=read, extra_write_paths=write)
        return confine.home_grant_warnings(config_model.Config(sandbox=sandbox))

    (line,) = lines(read=(str(home),))
    assert line.startswith(f"sandbox.extra_read_paths grants {str(home)!r}, your home directory:")
    assert "can read what is under it, the credentials other tools keep there included" in line
    assert "Under sandbox.isolation = 'full', sandbox.hide_paths hides the paths you list" in line
    (line,) = lines(write=(str(home.parent),))
    assert line.startswith(
        f"sandbox.extra_write_paths grants {str(home.parent)!r},"
        f" which holds your home directory ({home}):"
    )
    assert "can read and write what is under it" in line
    assert len(lines(read=(str(home),), write=(str(home),))) == 1, "the write grant carries it"
    assert lines(read=(str(home / "sdk"),), write=(str(tmp_path / "elsewhere"),)) == ()


def test_a_run_start_prints_the_home_grant_warning(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A run, a resume and a fork started under a `$HOME` grant without a word about it."""
    from agent6.app import reporter as app_reporter
    from agent6.app.session import runtime as session_runtime

    def _detected() -> detect.Environment:
        return _env(4)

    def _confirmed(_level: str, _cfg: config_model.Config) -> bool:
        return True

    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setattr(detect, "probed_environment", _detected)
    workspace = tmp_path / "repo"
    workspace.mkdir()
    said: list[str] = []
    cfg = config_model.Config(
        sandbox=sandbox_config.SandboxConfig(isolation="full", extra_read_paths=(str(tmp_path),))
    )
    session_runtime.select_isolation(
        cfg,
        cwd=workspace,
        confirm_unconfined=_confirmed,
        reporter=app_reporter.Reporter(out=said.append, err=said.append),
    )
    (line,) = (line for line in said if "sandbox.extra_read_paths grants" in line)
    assert line.startswith(f"[agent6] WARNING: sandbox.extra_read_paths grants {str(tmp_path)!r}")


def test_a_grant_whose_target_sits_in_the_workspace_is_dropped_and_the_run_says_so(
    tmp_path: pathlib.Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    """A link outside the workspace, pointing into it, was bound as it resolved.

    A jailed command writes the workspace, so it can swap the target for a link out of every
    grant. The grant is dropped from the file tools and the jail, and the run names it once.
    """
    monkeypatch.setattr(tool_paths, "linked_tools", tuple)
    repo, link = tmp_path / "repo", tmp_path / "link"
    (repo / "data").mkdir(parents=True)
    link.symlink_to(repo / "data", target_is_directory=True)
    link_env.system_links(monkeypatch, link)
    cfg = config_model.Config.model_validate({"sandbox": {"extra_read_paths": [str(link)]}})
    built = policy.jail_policy(repo, cfg, "full", ("true",))
    assert link not in built.extra_ro_paths
    assert policy.workspace_for(cfg, repo).read_roots == ()
    confine.warn_sandbox_gaps("full", _env(4), cfg, root=repo)
    (line,) = capsys.readouterr().err.strip().splitlines()
    assert f"sandbox.extra_read_paths entry {link} (it resolves to {repo / 'data'})" in line
    assert f"it sits inside {repo}, which jailed commands write" in line

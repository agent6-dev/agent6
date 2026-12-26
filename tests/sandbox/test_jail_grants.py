# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""What the jail does with an operator grant: the failure it names, the tree it binds."""

from __future__ import annotations

import dataclasses
import os
import pathlib
import re
import shutil
import tempfile
from collections.abc import Callable, Iterator

import pytest

from agent6 import kinds
from agent6.config import model as config_model
from agent6.sandbox import jail, jail_launcher, jail_session, tool_paths
from agent6.tools import dispatch
from agent6.tools import policy as tools_policy
from tests import jail_cases, link_env


@pytest.fixture
def scratch() -> Iterator[pathlib.Path]:
    """A directory no isolation level grants: partial grants the host's /tmp wholesale."""
    base = pathlib.Path("/var/tmp")
    if not (base.is_dir() and os.access(base, os.W_OK)):
        pytest.skip("/var/tmp is not writable here")
    made = pathlib.Path(tempfile.mkdtemp(prefix="agent6-jail-grants-", dir=base)).resolve()
    try:
        yield made
    finally:
        shutil.rmtree(made, ignore_errors=True)


def _granted(cwd: pathlib.Path, grant: pathlib.Path, *, write: bool) -> kinds.JailPolicy:
    return kinds.JailPolicy(
        cwd=cwd,
        argv=("true",),
        isolation="full",
        extra_ro_paths=() if write else (grant,),
        extra_rw_paths=(grant,) if write else (),
        timeout_s=10.0,
    )


def _launch_errors(policy: kinds.JailPolicy) -> tuple[str, str]:
    """Return the error a one-shot launch and a session open each raise for the policy."""
    with pytest.raises(jail_launcher.JailUnavailableError) as one_shot:
        jail.run_in_jail(policy)
    with pytest.raises(jail_launcher.JailUnavailableError) as served:
        jail_session.JailSession.open(policy)
    return str(one_shot.value), str(served.value)


@pytest.mark.parametrize(
    ("grant", "write", "why"),
    [
        ("/", False, "the root directory cannot be granted"),
        ("/dev", False, "/dev cannot be granted"),
        ("/dev", True, "/dev cannot be granted"),
    ],
    ids=["root-read", "dev-read", "dev-write"],
)
@pytest.mark.needs_namespaces
def test_a_grant_on_the_root_or_on_dev_fails_the_launch_by_name(
    tmp_path: pathlib.Path, grant: str, why: str, write: bool
) -> None:
    """A grant on `/` or `/dev` fails the launch with a sentence that names the grant.

    The root failed a later mount with a bare errno ("Read-only file system", "Operation not
    permitted"), and `/dev` bound, after which every command exited 127.
    A write grant of `/` refuses before the mounts (`test_jail_whole_filesystem.py`).
    """
    kind = "write" if write else "read"
    for error in _launch_errors(_granted(tmp_path, pathlib.Path(grant), write=write)):
        assert f"{kind} grant {grant}: {why}" in error


def _read_only_submounts() -> dict[pathlib.Path, pathlib.Path]:
    """Return each folder of this host that a grant can name and that holds a read-only mount.

    Returns:
        Per folder, the first read-only mount below it in the order of the paths, part by part.
    """
    live: dict[pathlib.Path, bool] = {}
    for line in reversed(pathlib.Path("/proc/self/mountinfo").read_bytes().splitlines()):
        fields = line.split()
        name = re.sub(rb"\\([0-7]{3})", lambda found: bytes([int(found[1], 8)]), fields[4])
        mount = pathlib.Path(os.fsdecode(name))
        # A later mount at the name or above it covers this one, and the launcher leaves it out.
        if live.keys().isdisjoint((mount, *mount.parents)):
            # The mount's own options. Those of its file system follow a hyphen.
            live[mount] = b"ro" in fields[5].split(b",")
    mounts = [mount for mount, read_only in live.items() if read_only]
    named: dict[pathlib.Path, pathlib.Path] = {}
    for folder in sorted({mount.parent for mount in mounts}):
        if str(folder) in ("/", "/dev") or tool_paths.in_system_bind(folder):
            continue
        if folder.is_dir() and os.access(folder, os.R_OK | os.X_OK):
            named[folder] = min(mount for mount in mounts if folder in mount.parents)
    return named


@pytest.mark.needs_namespaces
def test_a_write_grant_holding_a_read_only_mount_names_the_grant_and_the_mount(
    tmp_path: pathlib.Path,
) -> None:
    """A write grant over a read-only mount fails naming the grant, the step and the mount.

    The kernel refuses to make the nested mount writable, and the launch failed with a bare
    "Operation not permitted" that named neither. Of several mounts the first by path is named.
    """
    found = _read_only_submounts()
    if not found:
        pytest.skip("this host has no read-only mount nested in a grantable directory")
    for grant, mount in found.items():
        nested = mount.relative_to(grant)
        for error in _launch_errors(_granted(tmp_path, grant, write=True)):
            assert f"write grant {grant}: remount of submount {nested}: EPERM" in error


@pytest.mark.parametrize("isolation", jail_cases.CONFINED)
def test_a_grant_repointed_between_two_launches_keeps_the_tree_the_run_started_with(
    scratch: pathlib.Path,
    isolation: kinds.IsolationLevel,
    build_dispatcher: Callable[..., dispatch.ToolDispatcher],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A symlinked grant is the same tree for every launch of a run, whoever re-points it.

    The policy re-read the grant on each launch and the launcher's bind followed the link, so
    a link re-pointed mid-run gave the next command a directory outside every grant. A start
    follows a link of the system's alone, so the link is re-pointed here from outside the jail.
    """
    repo, first, secret = scratch / "repo", scratch / "first", scratch / "secret"
    for made, said in ((first, "first"), (secret, "secret")):
        made.mkdir()
        (made / "name").write_text(f"{said}\n", encoding="utf-8")
    repo.mkdir()
    grant = scratch / "grant"
    grant.symlink_to(first)
    link_env.system_links(monkeypatch, grant)
    cfg = config_model.Config.model_validate(
        {
            "sandbox": {
                "isolation": isolation,
                "run_commands": "allow",
                "extra_read_paths": [str(grant)],
            }
        }
    )
    run = build_dispatcher(root=repo, config=cfg, isolation=isolation)
    try:
        before = run.dispatch("run_command", {"argv": ["cat", f"{grant}/name"]}).to_wire()
        assert before["returncode"] == 0 and before["stdout"] == "first\n", before
        grant.unlink()
        grant.symlink_to(secret)
        after = run.dispatch("run_command", {"argv": ["cat", f"{grant}/name"]}).to_wire()
        direct = run.dispatch("run_command", {"argv": ["cat", f"{secret}/name"]}).to_wire()
    finally:
        run.close()
    assert "secret" not in str(after["stdout"]), after
    assert direct["returncode"] != 0 and "secret" not in str(direct["stdout"]), direct
    if isolation == "full":
        # The mount at the grant's name still holds the first tree.
        assert after["returncode"] == 0 and after["stdout"] == "first\n", after
    else:
        # No mount holds the name: it follows the new link, into a tree no rule grants.
        assert after["returncode"] != 0, after


@pytest.mark.parametrize("isolation", jail_cases.CONFINED)
def test_a_symlinked_grant_is_readable_at_its_spelled_name(
    scratch: pathlib.Path, isolation: kinds.IsolationLevel, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A grant on a symlinked toolchain directory works through the name the config gives.

    Bound from its resolved path, the grant must stay at the spelled one: a toolchain is
    configured, and finds itself, by that name.
    """
    real, link, repo = scratch / "tool-1.2", scratch / "tool", scratch / "repo"
    real.mkdir()
    (real / "VERSION").write_text("1.2\n", encoding="utf-8")
    link.symlink_to(real, target_is_directory=True)
    link_env.system_links(monkeypatch, link)
    repo.mkdir()
    cfg = config_model.Config.model_validate({"sandbox": {"extra_read_paths": [str(link)]}})
    built = tools_policy.jail_policy(
        repo, cfg, isolation, ("cat", f"{link}/VERSION"), network="none", timeout_s=10.0
    )
    assert built.extra_ro_paths[0] == link and built.grant_sources[0] == (link, real)
    res = jail.run_in_jail(built)
    assert res.returncode == 0 and res.stdout == "1.2\n", res


@pytest.mark.parametrize("shape", ["duplicate", "nested"])
@pytest.mark.needs_namespaces
def test_a_file_grant_binds_over_a_mount_point_an_earlier_grant_made(
    tmp_path: pathlib.Path, shape: str
) -> None:
    """A file granted twice, or inside a granted directory, binds over the earlier mount.

    The launcher created every file grant's mount point, and creating one that an earlier
    read-only bind already held failed the launch with "Read-only file system".
    """
    held = tmp_path / "held"
    held.mkdir()
    granted = held / "ca.crt"
    granted.write_text("cert\n", encoding="utf-8")
    ws = tmp_path / "ws"
    ws.mkdir()
    probe = f"cat {granted}; {{ echo x >> {granted}; }} 2>/dev/null && echo WRITTEN || echo refused"
    res = jail.run_in_jail(
        kinds.JailPolicy(
            cwd=ws,
            argv=("sh", "-c", probe),
            isolation="full",
            extra_ro_paths=(granted if shape == "duplicate" else held, granted),
            timeout_s=10.0,
        )
    )
    assert res.returncode == 0 and res.stdout == "cert\nrefused\n", res
    assert granted.read_text(encoding="utf-8") == "cert\n"


@pytest.mark.needs_namespaces
def test_a_grant_is_never_mounted_through_a_link_an_earlier_grant_shows(
    tmp_path: pathlib.Path,
) -> None:
    """A symlink already at a grant's mount point is left as the earlier grant shows it.

    The launcher created the mount point through the link, which emptied the host file the
    link points to. A read grant there adds nothing to the link; a write grant fails by name.
    """
    held, target, ws = tmp_path / "held", tmp_path / "target.txt", tmp_path / "ws"
    held.mkdir()
    ws.mkdir()
    target.write_text("host content\n", encoding="utf-8")
    link = held / "link.txt"
    link.symlink_to(target)
    base = kinds.JailPolicy(
        cwd=ws,
        argv=("readlink", str(link)),
        isolation="full",
        grant_sources=((link, target),),
    )
    res = jail.run_in_jail(dataclasses.replace(base, extra_ro_paths=(held, link)))
    assert res.returncode == 0 and res.stdout.strip() == str(target), res
    assert target.read_text(encoding="utf-8") == "host content\n"
    with pytest.raises(jail_launcher.JailUnavailableError) as refused:
        jail.run_in_jail(dataclasses.replace(base, extra_ro_paths=(held,), extra_rw_paths=(link,)))
    assert f"write grant {link} (bound from {target}): a symbolic link" in str(refused.value)
    assert target.read_text(encoding="utf-8") == "host content\n"


@pytest.mark.needs_namespaces
def test_a_hidden_path_is_masked_under_a_grants_spelled_name_too(
    scratch: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A hidden path inside a symlinked grant stayed readable through the grant's name.

    The grant is bound from its resolved tree at its spelled name, and the mask sat only where
    the hidden path itself points, a place the jail does not show.
    """
    real, link, repo = scratch / "tool-1.2", scratch / "tool", scratch / "repo"
    (real / "secret").mkdir(parents=True)
    (real / "secret" / "key").write_text("HIDDEN\n", encoding="utf-8")
    (real / "VERSION").write_text("1.2\n", encoding="utf-8")
    link.symlink_to(real, target_is_directory=True)
    link_env.system_links(monkeypatch, link)
    repo.mkdir()
    cfg = config_model.Config.model_validate(
        {
            "sandbox": {
                "extra_read_paths": [str(link)],
                "hide_paths": [str(real / "secret")],
            }
        }
    )
    script = f"cat {link}/VERSION; cat {link}/secret/key; ls {link}/secret | wc -l"
    built = tools_policy.jail_policy(
        repo, cfg, "full", ("sh", "-c", script), network="none", timeout_s=10.0
    )
    res = jail.run_in_jail(built)
    assert "HIDDEN" not in res.stdout + res.stderr, res
    assert res.stdout.splitlines() == ["1.2", "0"], res


@pytest.mark.needs_namespaces
def test_the_git_dir_is_read_only_by_every_name_a_linked_write_grant_gives(
    scratch: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A write grant above the workspace, spelled through a link, showed `.git` writable there.

    The grant is mounted at its real path alone, so the jail has no such name.
    """
    disk, alias = scratch / "disk", scratch / "alias"
    repo = disk / "repo"
    (repo / ".git").mkdir(parents=True)
    alias.symlink_to(disk, target_is_directory=True)
    link_env.system_links(monkeypatch, alias)
    cfg = config_model.Config.model_validate(
        {"sandbox": {"isolation": "full", "extra_write_paths": [str(alias)]}}
    )
    script = (
        f"touch {disk}/beside && echo grant-written; "
        f"for name in {repo} {alias}/repo; do "
        '[ -e "$name" ] || { echo absent; continue; }; '
        'touch "$name/.git/new" 2>/dev/null && echo git-written || echo git-refused; '
        "done"
    )
    built = tools_policy.jail_policy(
        repo, cfg, "full", ("sh", "-c", script), network="none", timeout_s=10.0
    )
    res = jail.run_in_jail(built)
    assert res.stdout.splitlines() == ["grant-written", "git-refused", "absent"], res
    assert not (repo / ".git" / "new").exists()


# Debian and Ubuntu keep the folder of the certificates in /etc, behind a link in /usr.
_CERTS_LINK, _CERTS = pathlib.Path("/usr/lib/ssl/certs"), pathlib.Path("/etc/ssl/certs")


def _certs_config(**sandbox: object) -> config_model.Config:
    """Return a config that grants the certificates by the link; skip where none leads there."""
    if tools_policy.walk_links(_CERTS_LINK) != _CERTS or not _CERTS.is_dir():
        pytest.skip(f"{_CERTS_LINK} is no link of the system's to {_CERTS} on this host")
    granted = {"isolation": "full", "extra_read_paths": [str(_CERTS_LINK)], **sandbox}
    return config_model.Config.model_validate({"sandbox": granted})


def _said(repo: pathlib.Path, cfg: config_model.Config, *argv: str) -> str:
    """Return what a command prints in a `full` jail of the config."""
    built = tools_policy.jail_policy(repo, cfg, "full", argv, network="none", timeout_s=10.0)
    res = jail.run_in_jail(built)
    assert res.returncode == 0, res
    return res.stdout


@pytest.mark.needs_namespaces
def test_a_read_grant_behind_a_link_in_usr_opens_by_both_paths(tmp_path: pathlib.Path) -> None:
    """The launcher mounts no read grant below `/usr`, and the grant opened by neither path."""
    cfg = _certs_config()
    names = sorted(path.name for path in _CERTS.iterdir() if not path.name.startswith("."))
    for folder in (_CERTS_LINK, _CERTS):
        assert sorted(_said(tmp_path, cfg, "ls", f"{folder}/").splitlines()) == names, folder


@pytest.mark.needs_namespaces
@pytest.mark.parametrize("spelled", [_CERTS_LINK, _CERTS])
def test_a_hidden_file_behind_a_link_in_usr_reads_empty_by_both_paths(
    tmp_path: pathlib.Path, spelled: pathlib.Path
) -> None:
    """The grant's mount stands at the path the link leads to, and so does the mask in it."""
    hidden = "ca-certificates.crt"
    cfg = _certs_config(hide_paths=[str(spelled / hidden)])
    others = (path for path in sorted(_CERTS.glob("*.pem")) if os.access(path, os.R_OK))
    other = next(others, None)
    if (_CERTS / hidden).is_symlink() or not (_CERTS / hidden).is_file() or other is None:
        pytest.skip(f"{_CERTS} lacks {hidden} or a second file")
    for folder in (_CERTS_LINK, _CERTS):
        assert _said(tmp_path, cfg, "cat", str(folder / hidden)) == ""
        assert _said(tmp_path, cfg, "cat", str(folder / other.name)) == other.read_text()

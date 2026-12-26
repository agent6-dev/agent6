# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""What the policy builder grants a jailed command beyond the workspace."""

from __future__ import annotations

import pathlib

import pytest

from agent6 import kinds, path_safety, paths
from agent6.config import model as config_model
from agent6.sandbox import jail_launcher, tool_paths
from agent6.tools import policy
from tests import link_env


def _host_cfg() -> config_model.Config:
    return config_model.Config.model_validate({"sandbox": {"network": "host"}})


@pytest.mark.parametrize("isolation", ["full", "partial"])
def test_the_host_network_grants_the_resolver_and_trust_store_files(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, isolation: kinds.IsolationLevel
) -> None:
    """A jail on the host network had no resolver file and no CA store, so no name resolved.

    The grants cover the resolver and trust-store paths that exist, a symlink's target included,
    and never a missing one.
    """
    hosts, trust, target, resolv, missing = (
        tmp_path / name for name in ("hosts", "ssl", "resolver", "resolv.conf", "missing")
    )
    hosts.touch()
    trust.mkdir()
    target.touch()
    resolv.symlink_to(target)
    monkeypatch.setattr(
        policy, "_HOST_NETWORK_FILES", tuple(str(p) for p in (hosts, trust, resolv, missing))
    )
    reads = policy.host_network_reads()
    assert set(reads) == {hosts, trust, resolv, target}
    granted = policy.jail_policy(
        tmp_path / "repo", _host_cfg(), isolation, ("true",)
    ).extra_ro_paths
    assert set(reads) <= set(granted)
    assert missing not in granted


def test_a_session_or_absent_network_grants_no_host_network_file(tmp_path: pathlib.Path) -> None:
    """The resolver and trust-store grants follow the host network only."""
    reads = set(policy.host_network_reads())
    for network in ("session", "none"):
        built = policy.jail_policy(
            tmp_path, config_model.Config(), "full", ("true",), network=network
        )
        assert built.network == network
        assert not reads & set(built.extra_ro_paths)


def test_a_host_network_file_is_listed_once(monkeypatch: pytest.MonkeyPatch) -> None:
    """A resolver file that is no symlink is its own target, granted once."""
    real = pathlib.Path("/etc/hosts")
    monkeypatch.setattr(policy, "_HOST_NETWORK_FILES", (str(real),))
    assert policy.host_network_reads() == ((real,) if real.exists() else ())


@pytest.mark.parametrize("isolation", ["full", "partial"])
def test_a_workspace_or_write_grant_of_root_is_refused(
    tmp_path: pathlib.Path, isolation: kinds.IsolationLevel
) -> None:
    """A jail on `/` let a `partial` command write every folder of the host.

    The workspace, a configured write grant and a caller's grant through a link to `/` refuse.
    """

    def refusal(
        root: pathlib.Path,
        cfg: config_model.Config,
        extra: tuple[pathlib.Path, ...] = (),
    ) -> str:
        with pytest.raises(
            jail_launcher.JailUnavailableError, match="is the whole filesystem"
        ) as info:
            policy.jail_policy(root, cfg, isolation, ("true",), extra_rw_paths=extra)
        return str(info.value)

    link = tmp_path / "everything"
    link.symlink_to("/", target_is_directory=True)
    plain = config_model.Config()
    granted = config_model.Config.model_validate({"sandbox": {"extra_write_paths": ["/"]}})
    assert refusal(pathlib.Path("/"), plain).startswith("workspace / ")
    assert refusal(tmp_path, granted).startswith("write grant / ")
    assert refusal(tmp_path, plain, (link,)).startswith(f"write grant {link} ")


def test_a_symlinked_grant_reaches_the_launcher_under_both_names(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The launcher bound whatever a symlinked grant pointed to at each launch.

    The policy carries the path the grant resolved to, so the launcher follows no link.
    """
    real, link, plain = tmp_path / "tool-1.2", tmp_path / "tool", tmp_path / "data"
    real.mkdir()
    plain.mkdir()
    link.symlink_to(real, target_is_directory=True)
    link_env.system_links(monkeypatch, link)
    # Pinned to `full`: pytest's tmp_path sits in /tmp, where a link counts under auto.
    grants = {
        "isolation": "full",
        "extra_read_paths": [str(link)],
        "extra_write_paths": [str(plain)],
    }
    cfg = config_model.Config.model_validate({"sandbox": grants})
    built = policy.jail_policy(tmp_path / "repo", cfg, "full", ("true",))
    assert link in built.extra_ro_paths and plain in built.extra_rw_paths
    assert built.grant_sources == ((link, real),)


@pytest.mark.parametrize("isolation", ["full", "partial"])
def test_a_resolver_file_that_is_a_link_is_handed_over_with_its_target(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, isolation: kinds.IsolationLevel
) -> None:
    """`/etc/resolv.conf` is a link on many hosts, and the launcher follows none."""
    target, resolv = tmp_path / "stub-resolv.conf", tmp_path / "resolv.conf"
    target.touch()
    resolv.symlink_to(target)
    monkeypatch.setattr(policy, "_HOST_NETWORK_FILES", (str(resolv),))
    built = policy.jail_policy(tmp_path / "repo", _host_cfg(), isolation, ("true",))
    assert resolv in built.extra_ro_paths
    assert built.grant_sources == ((resolv, target),)


@pytest.mark.parametrize("isolation", ["full", "partial"])
def test_a_linked_tool_folder_is_handed_over_with_its_target(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, isolation: kinds.IsolationLevel
) -> None:
    """The launcher followed the link of a tool folder itself, at each launch."""
    real, link = tmp_path / "tools-1.2", tmp_path / "tools"
    real.mkdir()
    link.symlink_to(real, target_is_directory=True)
    link_env.system_links(monkeypatch, link)
    # Pinned to `full`: pytest's tmp_path sits in /tmp, where a tool folder is left out under auto.
    cfg = config_model.Config.model_validate(
        {"sandbox": {"isolation": "full", "tool_paths": [str(link)]}}
    )
    built = policy.jail_policy(tmp_path / "repo", cfg, isolation, ("true",))
    assert link in built.tool_paths
    assert (link, real) in built.grant_sources


def test_agent6s_own_paths_through_a_link_are_handed_over_with_their_targets(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A cache folder on another disk put HOME behind a link, which the launcher then followed.

    The temporary folder, a linked worktree's git dir and a machine's data folder go the same way.
    """
    disk, link = tmp_path / "disk", tmp_path / "link"
    for name in ("data", "repo.git", "temp"):
        (disk / name).mkdir(parents=True)
    link.symlink_to(disk, target_is_directory=True)

    def recorded(_root: pathlib.Path) -> pathlib.Path:
        return link / "repo.git"

    monkeypatch.setenv("XDG_CACHE_HOME", str(link))
    monkeypatch.setattr(paths, "linked_worktree_git_dir", recorded)
    built = policy.jail_policy(
        tmp_path / "repo",
        config_model.Config(),
        "partial",
        ("true",),
        extra_rw_paths=(link / "data",),
        temp_dir=link / "temp",
        worktree_git_dir=link / "repo.git",
    )
    sources = dict(built.grant_sources)
    assert [sources[link / name] for name in ("data", "repo.git", "temp")] == [
        disk / name for name in ("data", "repo.git", "temp")
    ]
    home = pathlib.Path(dict(built.env)["HOME"])
    assert home in built.extra_rw_paths
    assert sources[home] == disk / home.relative_to(link)


def test_a_read_path_the_caller_checked_is_not_resolved_again(tmp_path: pathlib.Path) -> None:
    """A skill's folder and a machine's `scripts/` are resolved and checked by their callers.

    Resolved again for a launch, a link made since the check would choose what commands read.
    """
    checked, secret = tmp_path / "skill", tmp_path / "secret"
    secret.mkdir()
    checked.symlink_to(secret, target_is_directory=True)
    built = policy.jail_policy(
        tmp_path / "repo", config_model.Config(), "full", ("true",), extra_ro_paths=(checked,)
    )
    assert checked in built.extra_ro_paths
    assert checked not in dict(built.grant_sources)


@pytest.mark.parametrize("key", ["extra_read_paths", "extra_write_paths", "tool_paths"])
def test_a_grant_whose_target_became_a_link_keeps_the_path_it_resolved_to(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, key: str
) -> None:
    """A second resolve would follow a link that another session's command made since.

    The launcher refuses such a path. Resolved again, the new target would be bound in its place.
    """
    repo, real, link, plain, secret = (
        tmp_path / name for name in ("repo", "tool-1.2", "tool", "data", "secret")
    )
    for made in (repo, real, plain, secret):
        made.mkdir()
    link.symlink_to(real, target_is_directory=True)
    link_env.system_links(monkeypatch, link)
    cfg = config_model.Config.model_validate(
        {"sandbox": {"isolation": "full", key: [str(link), str(plain)]}}
    )
    grants = policy.resolve_grants(cfg, repo)
    for became in (real, plain):
        became.rename(became.with_name(f"{became.name}-away"))
        became.symlink_to(secret, target_is_directory=True)
    built = policy.jail_policy(repo, cfg, "full", ("true",), grants=grants)
    assert {link, plain} <= {*built.extra_ro_paths, *built.extra_rw_paths, *built.tool_paths}
    sources = dict(built.grant_sources)
    assert (sources.get(link), sources.get(plain, plain)) == (real, plain)


def test_a_write_grant_is_judged_by_the_path_it_resolved_to(tmp_path: pathlib.Path) -> None:
    """A second resolve judged where a link made since leads, which no jail would bind."""
    repo, held = tmp_path / "repo", tmp_path / "held"
    repo.mkdir()
    held.mkdir()
    cfg = config_model.Config.model_validate(
        {"sandbox": {"isolation": "full", "extra_write_paths": [str(held)]}}
    )
    grants = policy.resolve_grants(cfg, repo)
    held.rmdir()
    held.symlink_to("/", target_is_directory=True)
    built = policy.jail_policy(repo, cfg, "full", ("true",), grants=grants)
    # The launcher refuses the path for the link on it.
    assert (built.extra_rw_paths, built.grant_sources) == ((held,), ())


def test_a_grant_that_links_through_the_workspace_is_in_no_grant(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A grant resolved through a link inside the workspace was kept when it ended outside.

    A jailed command of one run can re-point that link, and the next run would bind wherever
    it then leads. The walk stops at it; a chain of the system's own links is kept.
    """
    repo, tools, real = tmp_path / "repo", tmp_path / "tools", tmp_path / "real"
    for made in (repo, tools, real):
        made.mkdir()
    (repo / "current").symlink_to(real, target_is_directory=True)
    (tools / "through").symlink_to(repo / "current", target_is_directory=True)
    (tools / "direct").symlink_to(real, target_is_directory=True)
    link_env.system_links(monkeypatch, tools / "through", tools / "direct")
    # Pinned to `full`: pytest's tmp_path sits in /tmp, where a grant is dropped under auto.
    cfg = config_model.Config.model_validate(
        {
            "sandbox": {
                "isolation": "full",
                "extra_read_paths": [str(tools / "through"), str(tools / "direct")],
            }
        }
    )

    grants = policy.resolve_grants(cfg, repo)

    assert grants.read == ((tools / "direct", real),)
    assert grants.dropped == ()
    assert grants.stopped == (
        policy.StoppedGrant(
            "sandbox.extra_read_paths", str(tools / "through"), repo / "current", real, real
        ),
    )


def test_dropped_tmp_grant_names_command_reach_and_file_tool_refusal(
    tmp_path: pathlib.Path,
    host_tmp_path: pathlib.Path,
) -> None:
    """The dropped-grant notice does not promise /tmp access through the file tools."""
    repo, held = tmp_path / "repo", host_tmp_path / "held"
    repo.mkdir()
    held.mkdir()
    assert not held.is_relative_to(repo.resolve())
    note = held / "notes.txt"
    note.write_text("hi", encoding="utf-8")
    cfg = config_model.Config.model_validate(
        {"sandbox": {"isolation": "partial", "extra_read_paths": [str(held)]}}
    )
    grants = policy.resolve_grants(cfg, repo)
    workspace = policy.workspace_for(cfg, repo, grants=grants)
    assert not workspace.read_roots
    with pytest.raises(
        path_safety.ContainmentError, match="Absolute paths are only allowed inside a granted path"
    ):
        workspace.resolve_read(str(note))
    (dropped,) = grants.dropped
    host_tmp = pathlib.Path("/tmp").resolve()
    assert (dropped.path, dropped.region) == (held, host_tmp)
    assert (
        f"Jailed commands still reach it through {host_tmp}; file tools do not." in dropped.line()
    )


def test_a_grant_in_tmp_is_dropped_and_one_through_a_link_there_is_in_no_grant(
    tmp_path: pathlib.Path,
) -> None:
    """Commands under `partial` write the host's `/tmp`, so a grant there is re-pointable.

    Spelled inside it, the grant is dropped; jailed commands still reach it through `/tmp`, but
    file tools do not. Under `full` it is kept. A link there stops the walk at both levels: a
    session at another level, or another user's, writes that `/tmp`.
    """
    import os

    repo, real = tmp_path / "repo", tmp_path / "real"
    repo.mkdir()
    real.mkdir()
    link = pathlib.Path("/tmp") / f"agent6-grant-link-{os.getpid()}"
    link.symlink_to(real, target_is_directory=True)
    spelled = pathlib.Path("/tmp") / f"agent6-grant-dir-{os.getpid()}"
    spelled.mkdir()
    try:
        paths = [str(link / "data"), str(spelled)]
        partial = config_model.Config.model_validate(
            {"sandbox": {"isolation": "partial", "extra_read_paths": paths}}
        )
        (real / "data").mkdir()
        grants = policy.resolve_grants(partial, repo)
        full = config_model.Config.model_validate(
            {"sandbox": {"isolation": "full", "extra_read_paths": paths}}
        )
        kept = policy.resolve_grants(full, repo)
    finally:
        link.unlink()
        spelled.rmdir()
    assert grants.read == ()
    (inside,) = grants.dropped
    tmp = pathlib.Path("/tmp").resolve()
    assert (inside.path, inside.region) == (spelled, tmp)
    assert "which this run's commands write" in inside.line()
    assert "'full' to keep it" in inside.line()
    assert kept.read == ((spelled, spelled.resolve()),)
    assert not kept.dropped
    linked = policy.StoppedGrant(
        "sandbox.extra_read_paths", str(link / "data"), link, real, real / "data"
    )
    assert grants.stopped == kept.stopped == (linked,)


def test_a_grant_that_is_the_workspace_under_another_name_is_dropped(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A write grant whose link resolves to the workspace root was bound as a second copy.

    The launcher re-binds `.git` read-only under the workspace path alone, so a jailed command
    wrote `.git` through the alias.
    """
    repo, alias = tmp_path / "repo", tmp_path / "alias"
    repo.mkdir()
    alias.symlink_to(repo, target_is_directory=True)
    link_env.system_links(monkeypatch, alias)
    cfg = config_model.Config.model_validate(
        {"sandbox": {"isolation": "full", "extra_write_paths": [str(alias)]}}
    )

    grants = policy.resolve_grants(cfg, repo)

    assert grants.write == ()
    (dropped,) = grants.dropped
    assert (dropped.real, dropped.region) == (repo, repo)
    assert f"it is {repo} itself" in dropped.line()


def test_a_dropped_link_that_leads_out_of_its_region_names_the_targets_own_path(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The region does not hold what the grant held, so the line says to grant the target."""
    repo, outside = tmp_path / "repo", tmp_path / "outside"
    repo.mkdir()
    outside.mkdir()
    (repo / "out").symlink_to(outside, target_is_directory=True)
    link_env.system_links(monkeypatch, repo / "out")
    cfg = config_model.Config.model_validate(
        {"sandbox": {"isolation": "full", "extra_read_paths": [str(repo / "out")]}}
    )
    (dropped,) = policy.resolve_grants(cfg, repo).dropped
    assert dropped.real == outside and dropped.region == repo
    assert "stays reachable" not in dropped.line()
    assert f"Grant {outside} by its own path" in dropped.line()


@pytest.mark.parametrize("isolation", ["full", "partial"])
@pytest.mark.parametrize("left_out", ["dropped", "stopped"])
def test_a_write_grant_the_run_leaves_out_is_no_region_for_the_others(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    isolation: kinds.IsolationLevel,
    left_out: str,
) -> None:
    """A grant left out for a link in the workspace shadowed a grant of its target's child.

    `/data/subdir` was dropped as "inside /data, which jailed commands write", a region the
    run never held.
    """
    host_tmp = tmp_path / "host-tmp"
    host_tmp.mkdir()
    monkeypatch.setattr(policy, "HOST_TMP", host_tmp)
    repo = tmp_path / "repo"
    repo.mkdir()
    (tmp_path / "data" / "subdir").mkdir(parents=True)
    (repo / "hop").symlink_to(tmp_path / "data")
    if left_out == "dropped":
        # The system's own link: the walk follows it, and the entry is spelled in the workspace.
        link_env.system_links(monkeypatch, repo / "hop")
    cfg = config_model.Config.model_validate(
        {
            "sandbox": {
                "isolation": isolation,
                "extra_write_paths": [str(repo / "hop"), str(tmp_path / "data" / "subdir")],
            }
        }
    )
    grants = policy.resolve_grants(cfg, repo)
    assert [str(real) for _p, real in grants.write] == [str(tmp_path / "data" / "subdir")]
    assert [str(d.path) for d in grants.dropped] == [str(repo / "hop")] * (left_out == "dropped")
    assert [s.entry for s in grants.stopped] == [str(repo / "hop")] * (left_out == "stopped")


def test_a_grant_inside_a_region_another_state_writes_is_dropped(tmp_path: pathlib.Path) -> None:
    """A machine state's grant under a folder another state writes followed that state's link.

    State A writes `shared`; state B reads `shared/inbox`. A's jailed command replaced `inbox`
    with a link to `private`, and B's bind followed it. The planted link stops the walk, and a
    grant below a shared write region is dropped, exists or not; the region itself stays
    grantable, since replacing it needs a write on its parent.
    """
    repo, shared, private = tmp_path / "repo", tmp_path / "shared", tmp_path / "private"
    for made in (repo, shared, private):
        made.mkdir()
    (shared / "inbox").symlink_to(private, target_is_directory=True)
    cfg = config_model.Config.model_validate(
        {
            "sandbox": {
                "isolation": "full",
                "extra_read_paths": [str(shared / "inbox"), str(shared / "later"), str(shared)],
            }
        }
    )

    grants = policy.resolve_grants(cfg, repo, shared_writes=(shared,))

    assert grants.read == ((shared, shared),)
    planted = policy.StoppedGrant(
        "sandbox.extra_read_paths", str(shared / "inbox"), shared / "inbox", private, private
    )
    assert grants.stopped == (planted,)
    (later,) = grants.dropped
    assert (later.path, later.region, later.shared) == (shared / "later", shared, True)
    assert "which the machine's jailed commands write" in later.line()
    assert f"Grant {shared} itself to this state instead." in later.line()
    assert "stays reachable" not in later.line()
    alone = policy.resolve_grants(cfg, repo)
    assert alone.dropped == (), "one run alone drops nothing here"
    assert alone.stopped == (planted,), "and stops at the link all the same"


def test_a_shared_region_this_run_writes_is_its_own(tmp_path: pathlib.Path) -> None:
    """State A's own write region, named shared too, reads as the run's own in its drop line."""
    repo, shared = tmp_path / "repo", tmp_path / "shared"
    for made in (repo, shared, shared / "inbox"):
        made.mkdir()
    cfg = config_model.Config.model_validate(
        {
            "sandbox": {
                "isolation": "full",
                "extra_write_paths": [str(shared)],
                "extra_read_paths": [str(shared / "inbox")],
            }
        }
    )
    grants = policy.resolve_grants(cfg, repo, shared_writes=(shared,))
    assert grants.write == ((shared, shared),)
    (dropped,) = grants.dropped
    assert not dropped.shared
    assert "which jailed commands write" in dropped.line()


@pytest.fixture
def system(tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch) -> pathlib.Path:
    """Stand a folder in for `/usr`, with the system's link `local -> ../var/local` in it."""
    usr = tmp_path / "usr"
    usr.mkdir()
    (tmp_path / "var" / "local" / "data").mkdir(parents=True)
    (usr / "local").symlink_to("../var/local", target_is_directory=True)
    link_env.system_links(monkeypatch, usr / "local")
    monkeypatch.setattr(tool_paths, "SYSTEM_BINDS", (usr,))
    # No entry of these tests lies in a region a session writes, wherever pytest keeps its files.
    monkeypatch.setattr(policy, "HOST_TMP", tmp_path / "host-tmp")
    return usr


_SERVER = "mcp.servers.notes."


def _entry_cfg(
    key: str, *entries: pathlib.Path, isolation: str = "full", **sandbox: object
) -> config_model.Config:
    """Return a config that lists the entries under a sandbox key, or that of server `notes`."""
    listed = {key.rpartition(".")[2]: [str(entry) for entry in entries]}
    base: dict[str, object] = {"isolation": isolation, "tool_paths": [], **sandbox}
    if not key.startswith(_SERVER):
        return config_model.Config.model_validate({"sandbox": {**base, **listed}})
    server = {"command": ["notes-server"], "sandbox": listed}
    mcp = {"enabled": True, "servers": {"notes": server}}
    return config_model.Config.model_validate({"sandbox": base, "mcp": mcp})


def _entry_grants(cfg: config_model.Config, root: pathlib.Path) -> policy.Grants:
    """Resolve the config's grants, with those of server `notes` where the config has it."""
    if (server := cfg.mcp.servers.get("notes")) is None or server.sandbox is None:
        return policy.resolve_grants(cfg, root)
    own = server.sandbox
    return policy.resolve_grants(
        cfg, root, server=("notes", own.extra_read_paths, own.extra_write_paths)
    )


@pytest.mark.parametrize("isolation", ["full", "partial", "none"])
@pytest.mark.parametrize(
    ("key", "held"),
    [
        ("sandbox.tool_paths", "tools"),
        ("sandbox.extra_read_paths", "read"),
        ("sandbox.extra_write_paths", "write"),
        (f"{_SERVER}sandbox.extra_read_paths", "read"),
        (f"{_SERVER}sandbox.extra_write_paths", "write"),
    ],
)
def test_an_entry_in_a_system_folder_that_leads_out_is_granted_where_it_leads(
    tmp_path: pathlib.Path,
    system: pathlib.Path,
    key: str,
    held: str,
    isolation: kinds.IsolationLevel,
) -> None:
    """The mount or the rule was due at a name that lies behind a link in `/usr`.

    A tool folder was in no jail, a read grant opened by neither path, and a write grant failed
    the start at `full`.
    """
    repo, entry, real = tmp_path / "repo", system / "local" / "data", tmp_path / "var/local/data"
    repo.mkdir()
    cfg = _entry_cfg(key, entry, isolation=isolation)
    grants = _entry_grants(cfg, repo)
    assert getattr(grants, held) == ((real, real),)
    assert (grants.names, grants.dropped, grants.stopped) == (((key, real, entry),), (), ())
    built = policy.jail_policy(repo, cfg, isolation, ("true",), grants=grants)
    launched = {
        "tools": built.tool_paths,
        "read": built.extra_ro_paths,
        "write": built.extra_rw_paths,
    }
    assert real in launched[held]
    assert entry not in {path for paths in launched.values() for path in paths}
    assert not {entry, real} & dict(built.grant_sources).keys()


def test_a_servers_write_folder_behind_a_link_of_the_systems_stays_among_the_write_grants(
    tmp_path: pathlib.Path, system: pathlib.Path
) -> None:
    """The start's warnings and refusals are made from this list, by the entry as configured."""
    repo, entry, real = tmp_path / "repo", system / "local" / "data", tmp_path / "var/local/data"
    repo.mkdir()
    for key in ("sandbox.extra_write_paths", f"{_SERVER}sandbox.extra_write_paths"):
        cfg = _entry_cfg(key, entry)
        grants = policy.resolve_grants(cfg, repo)
        assert policy.write_grants(cfg, repo, grants) == (policy.WriteGrant(key, entry, real),)
    # The config lists the folder by its own path: each key keeps the name it lists.
    cfg = _entry_cfg(f"{_SERVER}sandbox.extra_write_paths", entry, extra_write_paths=[str(real)])
    assert policy.write_grants(cfg, repo, policy.resolve_grants(cfg, repo)) == (
        policy.WriteGrant("sandbox.extra_write_paths", real, real),
        policy.WriteGrant(f"{_SERVER}sandbox.extra_write_paths", entry, real),
    )


@pytest.mark.parametrize("key", ["sandbox.extra_read_paths", "sandbox.extra_write_paths"])
def test_an_entry_in_a_system_folder_that_leads_below_the_home_keeps_its_link_there(
    tmp_path: pathlib.Path, system: pathlib.Path, monkeypatch: pytest.MonkeyPatch, key: str
) -> None:
    """The links are made for the config's own entries, found by their configured paths."""
    repo, home = tmp_path / "repo", tmp_path / "var"
    repo.mkdir()
    monkeypatch.setenv("HOME", str(home))
    built = policy.jail_policy(repo, _entry_cfg(key, system / "local" / "data"), "full", ("true",))
    assert built.home_links == ((pathlib.Path("local/data"), home / "local" / "data"),)


def test_an_entry_that_stays_in_the_system_folders_or_is_spelled_elsewhere_keeps_its_name(
    tmp_path: pathlib.Path, system: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The jail shows the first with the system folder, and mounts the second at its name."""
    repo, lib, opt = tmp_path / "repo", tmp_path / "lib", tmp_path / "opt"
    for made in (repo, lib / "x", opt):
        made.mkdir(parents=True)
    monkeypatch.setattr(tool_paths, "SYSTEM_BINDS", (system, lib))
    (system / "x").symlink_to(lib / "x", target_is_directory=True)
    (opt / "tool").symlink_to(tmp_path / "var" / "local", target_is_directory=True)
    link_env.system_links(monkeypatch, system / "x", opt / "tool")
    key = "sandbox.extra_read_paths"
    grants = policy.resolve_grants(_entry_cfg(key, system / "x", opt / "tool"), repo)
    assert grants.read == ((system / "x", lib / "x"), (opt / "tool", tmp_path / "var" / "local"))
    assert grants.names == ()


def test_a_link_in_a_system_folder_that_the_user_can_change_is_still_refused(
    tmp_path: pathlib.Path, system: pathlib.Path
) -> None:
    """The rule on links comes first: whoever changes such a link would decide the grant."""
    repo, real = tmp_path / "repo", tmp_path / "var" / "local"
    repo.mkdir()
    mine = system / "share"
    mine.mkdir()
    (mine / "mine").symlink_to(real, target_is_directory=True)
    key = "sandbox.extra_read_paths"
    grants = policy.resolve_grants(_entry_cfg(key, mine / "mine"), repo)
    assert (grants.read, grants.names) == ((), ())
    assert grants.stopped == (
        policy.StoppedGrant(key, str(mine / "mine"), mine / "mine", real, real),
    )


@pytest.mark.parametrize("key", ["sandbox.extra_read_paths", "sandbox.extra_write_paths"])
def test_the_file_tools_hold_the_same_folder_for_either_spelling(
    tmp_path: pathlib.Path, system: pathlib.Path, key: str
) -> None:
    """The file tools always checked the resolved path."""
    repo = tmp_path / "repo"
    repo.mkdir()
    spelled, real = (
        policy.workspace_for(_entry_cfg(key, entry), repo)
        for entry in (system / "local" / "data", tmp_path / "var" / "local" / "data")
    )
    assert spelled == real
    assert tmp_path / "var" / "local" / "data" in spelled.read_roots


@pytest.fixture
def linked(tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch) -> pathlib.Path:
    """Make `disk/repo/.git` and `beside`, with the system's links `alias` and `side` to them."""
    (tmp_path / "disk" / "repo" / ".git").mkdir(parents=True)
    (tmp_path / "beside").mkdir()
    alias, side = tmp_path / "alias", tmp_path / "side"
    alias.symlink_to(tmp_path / "disk", target_is_directory=True)
    side.symlink_to(tmp_path / "beside", target_is_directory=True)
    link_env.system_links(monkeypatch, alias, side)
    # Off `full`, `/tmp` is a region a session writes, and pytest's folders can lie there.
    monkeypatch.setattr(policy, "HOST_TMP", tmp_path / "host-tmp")
    return tmp_path


@pytest.mark.parametrize("isolation", ["full", "partial", "none"])
@pytest.mark.parametrize(
    "key", ["sandbox.extra_write_paths", f"{_SERVER}sandbox.extra_write_paths"]
)
def test_a_write_grant_that_holds_the_workspace_is_granted_where_it_leads(
    linked: pathlib.Path, key: str, isolation: kinds.IsolationLevel
) -> None:
    """A `full` jail showed the workspace a second time, with a writable `.git`."""
    disk, alias = linked / "disk", linked / "alias"
    repo = disk / "repo"
    cfg = _entry_cfg(key, alias, isolation=isolation)
    grants = _entry_grants(cfg, repo)
    assert grants.write == ((disk, disk),)
    assert (grants.names, grants.dropped, grants.stopped) == (((key, disk, alias),), (), ())
    built = policy.jail_policy(repo, cfg, isolation, ("true",), grants=grants)
    assert disk in built.extra_rw_paths
    assert alias not in built.extra_rw_paths
    assert not {alias, disk} & dict(built.grant_sources).keys()
    own = policy.resolve_grants(cfg, repo)
    assert policy.write_grants(cfg, repo, own) == (policy.WriteGrant(key, alias, disk),)


def test_a_write_grant_that_holds_the_workspace_keeps_its_link_in_the_home(
    linked: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The link led to the configured path, which the jail does not show."""
    disk, alias = linked / "disk", linked / "alias"
    repo = disk / "src" / "proj"
    repo.mkdir(parents=True)
    monkeypatch.setenv("HOME", str(alias))
    cfg = _entry_cfg("sandbox.extra_write_paths", alias / "src")
    built = policy.jail_policy(repo, cfg, "full", ("true",))
    assert built.home_links == ((pathlib.Path("src"), disk / "src"),)


@pytest.mark.parametrize(
    ("key", "held", "name", "target"),
    [
        ("sandbox.extra_write_paths", "write", "side", "beside"),
        ("sandbox.extra_read_paths", "read", "alias", "disk"),
        ("sandbox.tool_paths", "tools", "alias", "disk"),
    ],
)
def test_any_other_linked_grant_keeps_its_configured_name(
    linked: pathlib.Path, key: str, held: str, name: str, target: str
) -> None:
    """Only a write grant that holds the workspace is granted at its resolved path."""
    grants = _entry_grants(_entry_cfg(key, linked / name), linked / "disk" / "repo")
    assert getattr(grants, held) == ((linked / name, linked / target),)
    assert (grants.names, grants.dropped, grants.stopped) == ((), (), ())

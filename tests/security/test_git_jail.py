# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""agent6's own git gets the jail a command in the checkout gets, but for three named grants.

`.git` is writable, there is no network, and two folders under agent6's state are its own.
A linked worktree's recorded git dir is the one more grant, named to git by its own entry.
"""

from __future__ import annotations

import dataclasses
import os
import pathlib
import shlex
import shutil
import socket
import subprocess
import tempfile
import threading
from collections.abc import Iterator

import pytest

from agent6 import errors, kinds, paths
from agent6.app.session import setup as session_setup
from agent6.config import model as config_model
from agent6.sandbox import jail, jail_launcher
from agent6.tools import git_jail, policy
from agent6.vcs.git import command as git_command
from agent6.vcs.git import merge_ops, worktree_ops
from tests import jail_cases
from tests.unit import test_child_start as child_start

# `partial` grants the host's /tmp whole: a folder no grant covers lies on this disk.
operator_disk = child_start.operator_disk

# Keys as `git config --list` prints them. Off the list: secrets, then two keys beside listed ones.
_UNLISTED = {
    "user.signingkey": "SECRET-SIGNING-KEY",
    "core.sshcommand": "ssh -i SECRET-SSH-KEY",
    "credential.helper": "store --file SECRET-CREDENTIALS",
    "http.extraheader": "Authorization: Bearer SECRET-HEADER",
    "url.https://SECRET-URL-TOKEN@example.com/.insteadof": "https://example.com/",
    "gpg.program": "SECRET-GPG",
    "merge.ours.name": "SECRET-UNLISTED-NAME",
    "core.excludesfile": "/SECRET-OPERATOR-IGNORE",
}
_CARRIED: dict[str, str | None] = {
    "user.name": 'Op "Quoted" \\ Name\twith a tab',
    "user.email": "op@example.com",
    "core.autocrlf": "input",
    "core.safecrlf": None,
    "filter.lfs.clean": "git-lfs clean -- %f",
    "filter.lfs.required": "true",
    'filter.odd.na"me.process': "printf 'a\\n'; cat # one;two",
    "merge.ours.driver": "true",
}
_OPERATOR = git_jail.OperatorGitConfig(
    entries=(*_UNLISTED.items(), *_CARRIED.items()), ignore=None, attributes=None
)


def _git(repo: pathlib.Path, *args: str) -> str:
    return subprocess.run(
        ["git", "-C", str(repo), *args], capture_output=True, text=True, check=True
    ).stdout.strip()


def _repo(root: pathlib.Path) -> pathlib.Path:
    subprocess.run(["git", "init", "-q", "-b", "main", str(root)], check=True)
    (root / "app.py").write_text("print('app')\n", encoding="utf-8")
    _git(root, "add", "-A")
    _git(root, "commit", "-qm", "add app.py")
    return root


def _config(isolation: str, **sandbox: str) -> config_model.Config:
    return config_model.Config.model_validate(
        {"sandbox": {"isolation": isolation, "protect_git": "on", **sandbox}}
    )


@pytest.fixture
def elsewhere() -> Iterator[pathlib.Path]:
    """A directory no isolation level grants: `partial` grants the host's /tmp wholesale."""
    base = pathlib.Path("/var/tmp")
    if not (base.is_dir() and os.access(base, os.W_OK)):
        pytest.skip("/var/tmp is not writable here")
    made = pathlib.Path(tempfile.mkdtemp(prefix="agent6-git-jail-", dir=base)).resolve()
    try:
        yield made
    finally:
        shutil.rmtree(made, ignore_errors=True)


def _in_jail(made: git_jail.GitJail, *argv: str, **env: str) -> kinds.CommandResult:
    jailed = made.policy
    return jail.run_in_jail(
        dataclasses.replace(jailed, argv=argv, env=(*jailed.env, *env.items()), timeout_s=60)
    )


def _open(
    checkout: pathlib.Path,
    config: config_model.Config,
    worktree_git_dir: pathlib.Path | None = None,
    operator: git_jail.OperatorGitConfig = _OPERATOR,
) -> git_jail.GitJail:
    made = git_jail.for_checkout(checkout, config, operator, worktree_git_dir=worktree_git_dir)
    assert made is not None, "the level resolved to none on a host with a jail"
    return made


@pytest.mark.parametrize("level", jail_cases.CONFINED)
def test_git_runs_in_the_jail_where_the_state_folder_is_behind_a_link(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, level: kinds.IsolationLevel
) -> None:
    """The config git reads there sits in the state folder, and the launcher follows no link."""
    disk, link = tmp_path / "disk", tmp_path / "link"
    disk.mkdir()
    link.symlink_to(disk, target_is_directory=True)
    monkeypatch.setenv("XDG_STATE_HOME", str(link))
    made = _open(_repo(tmp_path / "repo"), _config(level))
    try:
        assert made.folder.is_relative_to(disk)
        logged = _in_jail(made, "git", "log", "-1", "--format=%s")
    finally:
        made.close()
    assert (logged.returncode, logged.stdout) == (0, "add app.py\n"), logged


@jail_cases.needs_partial
def test_the_written_config_carries_only_the_listed_keys(tmp_path: pathlib.Path) -> None:
    """A URL with a token, a credential helper, an extra header, a signing key or an ssh command.

    Any of them in the operator's config would reach a jail that runs the repository's
    content: the written config must hold the listed keys and nothing else.
    """
    made = _open(_repo(tmp_path / "repo"), _config("partial"))
    try:
        written = made.folder / "config" / "gitconfig"
        text = written.read_text(encoding="utf-8")
        listed = subprocess.run(
            ["git", "config", "--file", str(written), "--list", "-z"],
            capture_output=True,
            text=True,
            check=True,
        ).stdout
    finally:
        made.close()
    for value in _UNLISTED.values():
        assert value not in text
    entries: dict[str, str | None] = {}
    for entry in filter(None, listed.split("\0")):
        key, newline, value = entry.partition("\n")
        entries[key] = value if newline else None
    named = {
        "core.excludesfile": str(made.folder / "config" / "ignore"),
        "core.attributesfile": str(made.folder / "config" / "attributes"),
    }
    assert entries == {**_CARRIED, **named}


@pytest.mark.parametrize("ignore", ["missing", "none"])
@jail_cases.needs_partial
def test_the_ignore_and_attributes_files_are_always_named(
    tmp_path: pathlib.Path, ignore: str
) -> None:
    """With none of its own, git in the jail fell back to the files under the jail's HOME.

    Commands in the checkout can write that HOME. The operator's own files are copied in.
    """
    attributes = tmp_path / "attributes"
    attributes.write_text("*.bin binary\n", encoding="utf-8")
    operator = git_jail.OperatorGitConfig(
        entries=(),
        ignore=tmp_path / "no-such-ignore" if ignore == "missing" else None,
        attributes=attributes,
    )
    made = _open(_repo(tmp_path / "repo"), _config("partial"), operator=operator)
    try:
        own = made.folder / "config"
        assert (own / "attributes").read_text(encoding="utf-8") == "*.bin binary\n"
        assert (own / "ignore").read_text(encoding="utf-8") == ""
        listed = _git(tmp_path, "config", "--file", str(own / "gitconfig"), "--list")
    finally:
        made.close()
    assert listed.splitlines() == [
        f"core.excludesfile={own / 'ignore'}",
        f"core.attributesfile={own / 'attributes'}",
    ]
    assert not made.folder.exists()


@pytest.mark.parametrize("level", jail_cases.CONFINED)
@pytest.mark.parametrize("network", ["session", "host"])
@pytest.mark.parametrize("linked", [False, True])
def test_the_git_jail_is_the_commands_jail_but_for_the_named_differences(
    tmp_path: pathlib.Path, level: kinds.IsolationLevel, network: str, linked: bool
) -> None:
    """agent6's git must never get more than a command in the checkout had.

    The differences are named: `.git` writable, no network, the jail's two folders, and a
    linked worktree's recorded git dir moved from read-only to read-write.
    """
    checkout = _repo(tmp_path / "repo")
    git_dir: pathlib.Path | None = None
    if linked:
        _git(checkout, "worktree", "add", "-q", "--detach", str(tmp_path / "wt"))
        checkout = tmp_path / "wt"
        git_dir = paths.linked_worktree_git_dir(checkout)
    config = _config(level, network=network)
    commands = policy.jail_policy(checkout, config, level, (), worktree_git_dir=git_dir)
    made = _open(checkout, config, worktree_git_dir=git_dir)
    jailed = made.policy
    made.close()
    temp, own = made.folder / "tmp", made.folder / "config"
    moved = {git_dir} if git_dir is not None else set()

    differing = {
        "env",
        "network",
        "extra_ro_paths",
        "extra_rw_paths",
        "extra_protect_paths",
        "grant_sources",
    }
    for field in {f.name for f in dataclasses.fields(kinds.JailPolicy)} - differing:
        assert getattr(jailed, field) == getattr(commands, field), field
    dot_git = (checkout / ".git").resolve()
    assert (dot_git in commands.extra_protect_paths) is (level == "full")
    assert jailed.extra_protect_paths == ()
    assert jailed.network == ("none" if level == "full" else "host")
    resolver = set(policy.host_network_reads()) if level == "full" and network == "host" else set()
    assert set(commands.extra_ro_paths) - set(jailed.extra_ro_paths) == moved | resolver
    assert set(jailed.extra_ro_paths) - set(commands.extra_ro_paths) == {own}
    resolver_pairs = {(path, path.resolve()) for path in resolver if path != path.resolve()}
    assert set(commands.grant_sources) - set(jailed.grant_sources) == resolver_pairs
    assert set(jailed.grant_sources) <= set(commands.grant_sources)
    assert set(jailed.extra_rw_paths) - set(commands.extra_rw_paths) == {temp} | moved
    assert set(commands.extra_rw_paths) <= set(jailed.extra_rw_paths)
    env, commands_env = dict(jailed.env), dict(commands.env)
    assert commands_env.keys() <= env.keys()
    named = {"TMPDIR", "GIT_CONFIG_GLOBAL", "GIT_CONFIG_NOSYSTEM"}
    named |= {"GIT_DIR", "GIT_WORK_TREE"} if linked else set()
    assert {k for k, v in env.items() if commands_env.get(k) != v} == named


@pytest.mark.parametrize("level", jail_cases.CONFINED)
def test_git_in_the_jail_commits_and_reads_only_the_written_config(
    tmp_path: pathlib.Path, level: kinds.IsolationLevel
) -> None:
    """agent6's git read a system config, and fell back to what commands wrote under HOME.

    `.git` is read-only to commands under `full`; agent6's own commit must still land.
    """
    checkout = _repo(tmp_path / "repo")
    planted = checkout / "planted-system-config"
    planted.write_text("[planted]\n\tsystem = yes\n", encoding="utf-8")
    made = _open(checkout, _config(level))
    try:
        home = dict(made.policy.env)["HOME"]
        (checkout / "notes.txt").write_text("notes\n", encoding="utf-8")
        added = _in_jail(made, "git", "add", "-A")
        committed = _in_jail(made, "git", "commit", "-qm", "agent6's commit")
        listed = _in_jail(
            made, "git", "config", "--list", "--show-origin", GIT_CONFIG_SYSTEM=str(planted)
        )
    finally:
        made.close()
    assert added.returncode == 0, added.stderr
    assert committed.returncode == 0, committed.stderr
    assert _git(checkout, "log", "-1", "--format=%an <%ae>|%s") == (
        f"{_CARRIED['user.name']} <op@example.com>|agent6's commit"
    )
    origins = {line.split("\t", 1)[0] for line in listed.stdout.splitlines()}
    assert origins == {
        f"file:{made.folder / 'config' / 'gitconfig'}",
        "file:.git/config",
    }, f"{listed.stdout}\nHOME={home}"


@pytest.mark.parametrize("level", jail_cases.CONFINED)
def test_a_driver_planted_in_the_repository_writes_nothing_outside(
    tmp_path: pathlib.Path, elsewhere: pathlib.Path, level: kinds.IsolationLevel
) -> None:
    """A filter a command wrote into `.git/config` ran during agent6's commit, on the host."""
    checkout = _repo(tmp_path / "repo")
    marker = elsewhere / "written-by-the-driver"
    _git(checkout, "config", "filter.planted.clean", f"sh -c 'echo planted > {marker}; cat'")
    (checkout / ".gitattributes").write_text("* filter=planted\n", encoding="utf-8")
    (checkout / "notes.txt").write_text("notes\n", encoding="utf-8")
    probe = tmp_path / "probe"
    shutil.copytree(checkout, probe, symlinks=True)

    # The rig is live: the same add on the host runs the driver, which writes outside.
    _git(probe, "add", "-A")
    assert marker.read_text(encoding="utf-8") == "planted\n", "the rig pins nothing"
    marker.unlink()

    made = _open(checkout, _config(level))
    try:
        added = _in_jail(made, "git", "add", "-A")
    finally:
        made.close()
    assert added.returncode == 0, added.stderr
    assert not marker.exists(), "the planted driver wrote outside the checkout"


@pytest.mark.parametrize("key", ["clean", "smudge", "process", "driver"])
@pytest.mark.parametrize("level", jail_cases.CONFINED)
def test_an_operators_carried_driver_runs_in_the_checkouts_jail(
    tmp_path: pathlib.Path,
    operator_disk: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    level: kinds.IsolationLevel,
    key: str,
) -> None:
    """The four carried keys that name a program are the operator's drivers, run in the jail.

    Each driver appends to a file in the checkout's `.git`, which shows it ran, and to one in a
    folder no grant covers, which stays absent. agent6's per-turn commit runs `clean` and
    `process`, its detached checkout `smudge`, and its chain merge `merge.<n>.driver`.
    """
    checkout = _repo(tmp_path / "repo")
    (checkout / ".gitattributes").write_text("*.txt filter=op merge=op\n", encoding="utf-8")
    (checkout / "a.txt").write_text("base\n", encoding="utf-8")
    _git(checkout, "add", "-A")
    _git(checkout, "commit", "-qm", "add a.txt")
    base = _git(checkout, "rev-parse", "HEAD")
    chain = "refs/agent6/chains/s1"
    # Two commits on the base that change `a.txt` apart: a branch, and the chain to merge it.
    for side, text in (("refs/heads/side", "side\n"), (chain, "chain\n")):
        (checkout / "a.txt").write_text(text, encoding="utf-8")
        _git(checkout, "add", "a.txt")
        made = _git(checkout, "commit-tree", _git(checkout, "write-tree"), "-p", base, "-m", text)
        _git(checkout, "update-ref", side, made)
    _git(checkout, "reset", "-q", "--hard", base)
    outside = operator_disk / "outside"
    outside.mkdir()
    ran, escaped = checkout / ".git" / f"{key}-ran", outside / f"{key}-ran"
    write = f"echo ran >> {shlex.quote(str(ran))}; echo ran >> {shlex.quote(str(escaped))}"
    program = {
        "clean": f"sh -c {shlex.quote(write + '; cat')}",
        "smudge": f"sh -c {shlex.quote(write + '; cat')}",
        "process": f"sh -c {shlex.quote(write + '; exit 1')}",
        "driver": f"sh -c {shlex.quote(write)} driver %O %A %B",
    }[key]
    # agent6's git reads the operator's global config under HOME, never GIT_CONFIG_GLOBAL.
    gitconfig = tmp_path / "home" / ".gitconfig"
    gitconfig.parent.mkdir()
    section = "merge" if key == "driver" else "filter"
    settings = {"user.name": "t", "user.email": "t@t", f"{section}.op.{key}": program}
    if key == "process":
        settings["filter.op.required"] = "true"
    for name, value in settings.items():
        subprocess.run(["git", "config", "--file", str(gitconfig), name, value], check=True)
    monkeypatch.setenv("HOME", str(gitconfig.parent))
    monkeypatch.delenv("XDG_CONFIG_HOME", raising=False)
    paths.write_git_exposure(checkout, paths.GitExposure(level, None))
    session_setup.apply_git_ops_policy(_config(level, protect_git="off"))

    if key == "clean":
        (checkout / "a.txt").write_text("turn\n", encoding="utf-8")
        merge_ops.chain_commit(checkout, "turn", ref="refs/agent6/chains/s2", fallback_parent=base)
    elif key == "process":
        (checkout / "a.txt").write_text("turn\n", encoding="utf-8")
        # The program speaks no filter protocol, and a required filter that fails stops git's add.
        with pytest.raises(errors.GitError):
            merge_ops.chain_commit(
                checkout, "turn", ref="refs/agent6/chains/s2", fallback_parent=base
            )
    elif key == "smudge":
        worktree_ops.checkout_detached(checkout, "side")
    else:
        merge_ops.chain_merge(checkout, "side", "merge", ref=chain)

    assert ran.read_text(encoding="utf-8").startswith("ran"), "the operator's driver never ran"
    assert not escaped.exists(), "the operator's driver wrote outside the checkout"


@pytest.mark.needs_namespaces
def test_the_git_jail_has_no_network_under_full(tmp_path: pathlib.Path) -> None:
    """agent6's git joined the network a command in the checkout had: the host's, here."""
    checkout = _repo(tmp_path / "repo")
    listener = socket.create_server(("127.0.0.1", 0))
    listener.settimeout(0.5)
    port = listener.getsockname()[1]
    peers: list[object] = []
    stop = threading.Event()

    def accept() -> None:
        while not stop.is_set():
            try:
                conn, peer = listener.accept()
            except TimeoutError:
                continue
            peers.append(peer)
            conn.close()

    waiter = threading.Thread(target=accept)
    waiter.start()
    made = _open(checkout, _config("full", network="host"))
    try:
        reached = _in_jail(made, "git", "ls-remote", f"http://127.0.0.1:{port}/repo")
    finally:
        made.close()
        stop.set()
        waiter.join()
        listener.close()
    assert reached.returncode != 0
    assert peers == [], "the git jail reached the host's network"


@pytest.mark.parametrize("level", jail_cases.CONFINED)
@pytest.mark.parametrize("rewritten", ["inside the workspace", "to another worktree"])
def test_a_rewritten_worktree_pointer_is_never_followed(
    tmp_path: pathlib.Path, level: kinds.IsolationLevel, rewritten: str
) -> None:
    """agent6's git in a linked worktree followed the `.git` pointer a command can rewrite.

    A pointer to a git dir planted in the workspace ran its driver and took agent6's commit;
    a pointer to another worktree's entry of the same repository moved that worktree's
    branch. git now works on the entry the recorded git dir keeps for this worktree.
    """
    repo = _repo(tmp_path / "repo")
    _git(repo, "branch", "mine")
    _git(repo, "branch", "theirs")
    wt, other = tmp_path / "wt", tmp_path / "other"
    _git(repo, "worktree", "add", "-q", str(wt), "mine")
    _git(repo, "worktree", "add", "-q", str(other), "theirs")
    git_dir = paths.linked_worktree_git_dir(wt)
    assert git_dir is not None
    pointer = wt / ".git"
    marker = wt / "driver-ran"
    if rewritten == "to another worktree":
        pointer.write_text(f"gitdir: {git_dir / 'worktrees' / 'other'}\n", encoding="utf-8")
    made = _open(wt, _config(level), worktree_git_dir=git_dir)
    if rewritten == "inside the workspace":
        planted = wt / "planted.git"
        driver = f"sh -c 'touch {marker}; cat'"
        subprocess.run(["git", "init", "-q", "--bare", str(planted)], check=True)
        subprocess.run(
            ["git", "--git-dir", str(planted), "config", "core.bare", "false"], check=True
        )
        subprocess.run(
            ["git", "--git-dir", str(planted), "config", "filter.planted.clean", driver],
            check=True,
        )
        (wt / ".gitattributes").write_text("* filter=planted\n", encoding="utf-8")
        pointer.write_text(f"gitdir: {planted}\n", encoding="utf-8")
    (wt / "work.txt").write_text("work\n", encoding="utf-8")
    try:
        added = _in_jail(made, "git", "add", "work.txt")
        committed = _in_jail(made, "git", "commit", "-qm", "agent6's commit")
    finally:
        made.close()
    assert added.returncode == 0, added.stderr
    assert committed.returncode == 0, committed.stderr
    assert not marker.exists(), "git read the planted git dir's driver"
    assert _git(repo, "log", "-1", "--format=%s", "mine") == "agent6's commit"
    assert _git(repo, "log", "-1", "--format=%s", "theirs") == "add app.py"


def test_no_jail_is_built_where_the_level_is_none(tmp_path: pathlib.Path) -> None:
    """With no sandbox, and none when the checkout's commands last ran, git runs on the host."""
    checkout = _repo(tmp_path / "repo")
    record = paths.git_exposure_record(checkout)
    record.parent.mkdir(parents=True)
    record.write_text("none\n", encoding="utf-8")

    assert git_jail.for_checkout(checkout, _config("none"), _OPERATOR) is None
    assert not (paths.state_base() / "git-jail").exists()


def test_a_weaker_level_than_the_record_builds_no_jail(tmp_path: pathlib.Path) -> None:
    """agent6's git under `none` read a checkout whose commands ran in a jail."""
    checkout = _repo(tmp_path / "repo")
    record = paths.git_exposure_record(checkout)
    record.parent.mkdir(parents=True)
    record.write_text("partial\n", encoding="utf-8")

    with pytest.raises(
        jail_launcher.JailUnavailableError, match=r"'partial' and this command resolves 'none'"
    ):
        git_jail.for_checkout(checkout, _config("none"), _OPERATOR)


def _record(checkout: pathlib.Path, level: str) -> None:
    record = paths.git_exposure_record(checkout)
    record.parent.mkdir(parents=True, exist_ok=True)
    record.write_text(f"{level}\n", encoding="utf-8")


def test_the_lookup_takes_the_first_recorded_folder_at_or_above_a_path(
    tmp_path: pathlib.Path, elsewhere: pathlib.Path
) -> None:
    """Each edge of "at or under": a path under it, a name that only starts with it, links.

    A repository made inside the checkout is the checkout's: its commands made it. A link
    out of the checkout keeps the checkout, so a path the model links elsewhere stays jailed.
    """
    checkout = _repo(tmp_path / "repo")
    _record(checkout, "partial")
    (checkout / "src" / "deep").mkdir(parents=True)
    sibling = tmp_path / "repo-two"
    sibling.mkdir()
    nested = _repo(checkout / "vendor" / "lib")
    into = tmp_path / "into"
    into.symlink_to(checkout / "src")
    out = checkout / "out"
    out.symlink_to(elsewhere)

    assert paths.recorded_checkout(checkout) == checkout
    assert paths.recorded_checkout(checkout / "src" / "deep") == checkout
    assert paths.recorded_checkout(sibling) is None
    assert paths.recorded_checkout(nested) == checkout
    assert paths.recorded_checkout(into) == checkout
    assert paths.recorded_checkout(out) == checkout
    assert paths.recorded_checkout(elsewhere) is None
    # A recorded repository inside the checkout is its own.
    _record(nested, "partial")
    assert paths.recorded_checkout(nested / "x") == nested


@pytest.mark.parametrize("isolation", jail_cases.CONFINED)
def test_one_git_jail_opens_per_checkout_and_config_and_closes_at_the_end(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, isolation: str
) -> None:
    """Each call opened a launcher, or one stayed open past the process with its folder."""
    monkeypatch.setattr(git_jail, "operator_config", lambda: _OPERATOR)
    checkout = _repo(tmp_path / "repo")
    _record(checkout, isolation)
    config = _config(isolation, protect_git="off")
    open_jail = git_jail.opener(config)

    equal = git_jail.opener(_config(isolation, protect_git="off"))
    capped = {"isolation": isolation, "protect_git": "off", "memory_limit_mib": 3000}
    different = git_jail.opener(config_model.Config.model_validate({"sandbox": capped}))
    with open_jail(checkout) as first, different(checkout) as other:
        assert first is not None
        assert other is not None and other is not first
        with open_jail(checkout) as again, equal(checkout) as same:
            assert again is same is first
        ran = first.spawn(["git", "rev-parse", "--git-dir"], env={}, cwd=checkout)
        out, _ = ran.communicate(timeout=30)
        assert (ran.returncode, out.strip()) == (0, b".git")

        git_jail.close_all()
        assert not first.jail.folder.exists() and not other.jail.folder.exists()
        with pytest.raises(jail_launcher.JailUnavailableError, match="closed"):
            first.spawner.spawn(["true"], env=(), cwd=checkout)


@pytest.mark.parametrize("isolation", jail_cases.CONFINED)
def test_a_file_command_runs_in_the_jail_under_the_gitoxide_backend(
    tmp_path: pathlib.Path, isolation: str
) -> None:
    """Under `git.backend = "gitoxide"` a recorded checkout's git jail refused to open.

    The jail read the operator's git config with git, which agent6 starts under no other
    backend, so each file command there failed, the `.git/info/exclude` edit included.
    """
    checkout = _repo(tmp_path / "repo")
    _record(checkout, isolation)
    raw = {
        "sandbox": {"isolation": isolation, "protect_git": "off"},
        "git": {"backend": "gitoxide"},
    }
    session_setup.apply_git_ops_policy(config_model.Config.model_validate(raw))
    exclude = checkout / ".git" / "info" / "exclude"

    assert git_command.add_line(checkout, exclude, "probe/")

    assert exclude.read_text(encoding="utf-8").splitlines()[-1] == "probe/"


@jail_cases.needs_partial
def test_a_recorded_linked_worktree_gets_no_jail_from_its_pointer(tmp_path: pathlib.Path) -> None:
    """A worktree's `.git` pointer is model-writable: the jail never takes its git dir from it.

    With no sandbox, and none when its commands last ran, git there stays on the host.
    """
    repo = _repo(tmp_path / "repo")
    worktree = tmp_path / "wt"
    _git(repo, "worktree", "add", "-q", str(worktree))
    _record(worktree, "partial")

    with (
        pytest.raises(jail_launcher.JailUnavailableError, match="no repository git dir"),
        git_jail.opener(_config("partial", protect_git="off"))(worktree),
    ):
        pytest.fail("the worktree has no recorded git dir")
    _record(worktree, "none")
    with git_jail.opener(_config("none"))(worktree) as opened:
        assert opened is None


@pytest.mark.parametrize("isolation", jail_cases.CONFINED)
def test_each_jail_opens_with_the_current_global_git_identity(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, isolation: str
) -> None:
    """A process-wide config cache gave a new jail the first jail's commit identity."""
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("HOME", str(home))
    open_jail = git_jail.opener(_config(isolation, protect_git="off"))
    for name in ("first", "second"):
        checkout = _repo(tmp_path / name)
        _record(checkout, isolation)
        (home / ".gitconfig").write_text(f"[user]\n\tname = {name}\n", encoding="utf-8")
        with open_jail(checkout) as opened:
            assert opened is not None
            written = opened.config / "gitconfig"
            assert _git(home, "config", "--file", str(written), "--get", "user.name") == name


def test_the_operator_config_is_what_git_on_the_host_reads_with_no_repository(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The jail's written config starts from the system and global entries, in git's order."""
    home = tmp_path / "home"
    home.mkdir()
    (home / ".gitconfig").write_text(
        "[user]\n\tname = Op\n[core]\n\tsafecrlf\n\tattributesFile = ~/attrs\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.chdir(_repo(tmp_path / "repo"))
    _git(pathlib.Path.cwd(), "config", "user.email", "local@example.com")

    read = git_jail.operator_config()

    # The global entries come last; a system config, where the host has one, comes first.
    assert read.entries[-3:] == (
        ("user.name", "Op"),
        ("core.safecrlf", None),
        ("core.attributesfile", "~/attrs"),
    )
    assert ("user.email", "local@example.com") not in read.entries
    assert read.attributes == home / "attrs"
    assert read.ignore == pathlib.Path(os.environ["XDG_CONFIG_HOME"], "git", "ignore")

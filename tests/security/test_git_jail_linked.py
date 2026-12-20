# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""agent6's git in a linked worktree whose commands can write `.git` works on the recorded git dir.

The checkout's `.git` access record holds the repository git dir from the first start. agent6's
git, the commands' jail and the manifest take it from there, never from the `.git` file a
command can rewrite. Each pin drives `agent6 run` through the real launcher with a scripted model.
"""

from __future__ import annotations

import json
import os
import pathlib
import shutil
import subprocess
import sys
import tempfile
from collections.abc import Iterator, Sequence
from typing import Any

import pytest

from agent6 import paths
from agent6.config import model as config_model
from agent6.sandbox import jail_launcher
from agent6.tools import policy as tools_policy
from tests import launch_env

_AGENT6 = pathlib.Path(sys.executable).with_name("agent6")
# The two ways a run's commands can write `.git`: (sandbox.isolation, sandbox.protect_git).
_LEVELS = [
    pytest.param(("full", "off"), marks=pytest.mark.needs_namespaces, id="full"),
    pytest.param(("partial", "auto"), id="partial"),
]
_CREATE = ("apply_edit", {"path": "note.txt", "old_string": "", "new_string": "hello\n"})
_TASK = "create note.txt"


def _git(repo: pathlib.Path, *args: str) -> str:
    return subprocess.run(
        ["git", "-C", str(repo), *args], capture_output=True, text=True, check=True
    ).stdout.strip()


def _repo(root: pathlib.Path, branch: str = "main") -> pathlib.Path:
    subprocess.run(["git", "init", "-q", "-b", branch, str(root)], check=True)
    (root / "base.md").write_text("base\n", encoding="utf-8")
    _git(root, "add", "-A")
    _git(root, "commit", "-qm", "init")
    return root.resolve()


def _linked(repo: pathlib.Path, worktree: pathlib.Path) -> pathlib.Path:
    _git(repo, "worktree", "add", "-q", "-b", f"feature-{worktree.name}", str(worktree))
    return worktree.resolve()


@pytest.fixture
def elsewhere() -> Iterator[pathlib.Path]:
    """A directory no isolation level grants: `partial` grants the host's /tmp wholesale."""
    base = pathlib.Path("/var/tmp")
    if not (base.is_dir() and os.access(base, os.W_OK)):
        pytest.skip("/var/tmp is not writable here")
    made = pathlib.Path(tempfile.mkdtemp(prefix="agent6-git-linked-", dir=base)).resolve()
    try:
        yield made
    finally:
        shutil.rmtree(made, ignore_errors=True)


def _configure(url: str, level: tuple[str, str], extra: str = "") -> None:
    """Write the operator's global config: the scripted model and the level."""
    isolation, protect = level
    paths.global_config_path().parent.mkdir(parents=True, exist_ok=True)
    paths.global_config_path().write_text(
        f'[providers.fake]\nbackend = "openai"\nbase_url = "{url}"\nauth_style = "none"\n\n'
        '[models.default]\nmodel = "fake/fake-1"\n\n'
        f'[sandbox]\nisolation = "{isolation}"\nprotect_git = "{protect}"\n{extra}',
        encoding="utf-8",
    )


def _agent6(cwd: pathlib.Path, *args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [str(_AGENT6), *args],
        cwd=cwd,
        env={**os.environ, "AGENT6_DETACHED_AWAY": "deny"},
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        timeout=300,
        check=False,
    )


def _run(
    cwd: pathlib.Path,
    replies: Sequence[tuple[str, dict[str, Any]]],
    level: tuple[str, str],
    *args: str,
    extra: str = "",
) -> tuple[subprocess.CompletedProcess[str], list[dict[str, Any]]]:
    """Run `agent6 run` in a checkout, the scripted model answering each turn with a reply."""
    with launch_env.scripted_provider(replies) as (url, calls):
        _configure(url, level, extra)
        proc = _agent6(cwd, "run", *args, "--auto-approve", _TASK)
    return proc, calls


def _sessions(repo: pathlib.Path) -> list[str]:
    runs = paths.state_base() / paths.repo_id(repo) / "sessions" / "runs"
    return sorted(d.name for d in runs.iterdir()) if runs.is_dir() else []


def _record(checkout: pathlib.Path) -> str:
    return paths.git_exposure_record(checkout).read_text(encoding="utf-8")


def _command_output(calls: list[dict[str, Any]]) -> dict[str, Any]:
    """Return the last command result the model was sent."""
    results = [m["content"] for m in calls[-1]["messages"] if m["role"] == "tool"]
    return json.loads(results[-1])


@pytest.mark.parametrize("level", _LEVELS)
def test_a_run_in_a_linked_worktree_commits_its_turn(
    tmp_path: pathlib.Path, level: tuple[str, str]
) -> None:
    """A run in a linked worktree whose commands could write `.git` crashed before its first call.

    agent6's git there refused: the jail held no repository git dir for the `.git` file.
    """
    main = _repo(tmp_path / "main")
    wt = _linked(main, tmp_path / "wt")

    proc, calls = _run(wt, [_CREATE, launch_env.FINISH], level)

    assert proc.returncode == 0, proc.stderr
    assert calls, "the run never reached the model"
    (session,) = _sessions(main)
    assert _git(main, "show", f"agent6/{session}:note.txt") == "hello"
    assert _record(wt) == f"{level[0]}\n{main / '.git'}\n"


def test_a_worktree_run_in_a_linked_worktree_of_its_own_runs_and_merges(
    tmp_path: pathlib.Path,
) -> None:
    """`run --worktree` with a linked worktree crashed under `partial` and left it listed."""
    main = _repo(tmp_path / "main")
    extra = '\n[git]\ncontrol = "agent6"\n\n[git.worktree]\nkind = "linked"\n'

    proc, calls = _run(
        main, [_CREATE, launch_env.FINISH], ("partial", "auto"), "--worktree", extra=extra
    )

    assert proc.returncode == 0, proc.stderr
    assert calls, "the run never reached the model"
    (session,) = _sessions(main)
    merged = _agent6(main, "sessions", "merge", session)
    assert merged.returncode == 0, merged.stderr
    assert (main / "note.txt").read_text(encoding="utf-8") == "hello\n"
    pruned = _agent6(main, "sessions", "prune")
    assert pruned.returncode == 0, pruned.stderr
    assert _git(main, "worktree", "list", "--porcelain").count("worktree ") == 1


def test_a_worktree_run_from_a_recorded_repository_works_in_a_linked_worktree(
    tmp_path: pathlib.Path,
) -> None:
    """A `run --worktree` from a repository an earlier run recorded could not add its worktree.

    git ran the add in the repository's git jail, which could not write the new folder.
    """
    main = _repo(tmp_path / "main")
    first, _calls = _run(main, [launch_env.FINISH], ("partial", "auto"))
    assert first.returncode == 0, first.stderr
    assert _record(main) == "partial\n"
    extra = '\n[git]\ncontrol = "agent6"\n\n[git.worktree]\nkind = "linked"\n'

    proc, calls = _run(
        main, [_CREATE, launch_env.FINISH], ("partial", "auto"), "--worktree", extra=extra
    )

    assert proc.returncode == 0, proc.stderr
    assert calls, "the run never reached the model"
    runs = paths.state_dir(main) / "sessions" / "runs"
    manifests = {
        name: json.loads((runs / name / "manifest.json").read_text()) for name in _sessions(main)
    }
    # Session ids are random words: the run with a worktree is found by its manifest.
    ((session, manifest),) = [(n, m) for n, m in manifests.items() if m["worktree"] is not None]
    worktree = pathlib.Path(manifest["worktree"])
    assert manifest["worktree_git_dir"] == str(main / ".git")
    assert _record(worktree) == f"partial\n{main / '.git'}\n"
    assert _git(main, "show", f"agent6/{session}:note.txt") == "hello"


# Plants a repository with a worktree entry for this checkout, whose filter leaves a marker, and
# points `.git` at the entry.
_PLANT = (
    "set -e; git init -q -b main planted; entry=$PWD/planted/.git/worktrees/stolen;"
    " git -C planted -c user.name=p -c user.email=p@p commit -q --allow-empty -m planted;"
    ' mkdir -p "$entry"; echo ../.. > "$entry/commondir"; echo "$PWD/.git" > "$entry/gitdir";'
    ' echo "ref: refs/heads/main" > "$entry/HEAD";'
    ' git -C planted config filter.planted.clean "touch $PWD/planted/ran; cat";'
    " echo '* filter=planted' > .gitattributes;"
    ' printf "gitdir: %s\\n" "$entry" > .git'
)


@pytest.mark.parametrize("level", _LEVELS)
def test_a_pointer_a_command_rewrites_leaves_agent6s_git_on_the_recorded_dir(
    tmp_path: pathlib.Path, level: tuple[str, str]
) -> None:
    """A command pointed `.git` at a repository it planted, whose filter agent6's git would run.

    The jail grants that repository, as it is in the workspace: only the recorded git dir keeps
    agent6's next git call off it, in the run and in a second process. The turn's commits land
    in the recorded repository.
    """
    main = _repo(tmp_path / "main")
    wt = _linked(main, tmp_path / "wt")
    planted = wt / "planted"

    plant = ("run_command", {"argv": ["sh", "-c", _PLANT]})
    drivers = "\n[git]\nrun_repo_drivers = true\n"
    proc, _calls = _run(wt, [plant, _CREATE, launch_env.FINISH], level, extra=drivers)

    assert proc.returncode == 0, proc.stderr
    # The rig is live: git there now follows the planted repository.
    assert _git(wt, "rev-parse", "--absolute-git-dir") == str(planted / ".git/worktrees/stolen")
    (session,) = _sessions(main)
    assert _git(main, "show", f"agent6/{session}:note.txt") == "hello"
    diff = _agent6(wt, "sessions", "diff", session)
    assert diff.returncode == 0, diff.stderr
    assert "+hello" in diff.stdout
    assert not (planted / "ran").exists(), "agent6's git ran the planted repository's filter"
    refs = _git(planted, "for-each-ref", "--format=%(refname) %(subject)")
    assert refs == "refs/heads/main planted", "agent6's git wrote the planted repository"


def _point_at_another_repository(wt: pathlib.Path, elsewhere: pathlib.Path) -> pathlib.Path:
    """Rewrite `.git` as a command could, to an entry of a repository no jail grants."""
    other = _repo(elsewhere / "other", branch="other-branch")
    entry = other / ".git" / "worktrees" / "stolen"
    entry.mkdir(parents=True)
    (entry / "commondir").write_text("../..\n", encoding="utf-8")
    (entry / "HEAD").write_text("ref: refs/heads/other-branch\n", encoding="utf-8")
    (entry / "gitdir").write_text(f"{wt / '.git'}\n", encoding="utf-8")
    (wt / ".git").write_text(f"gitdir: {entry}\n", encoding="utf-8")
    return other


@pytest.mark.parametrize("level", _LEVELS)
def test_a_pointer_rewritten_between_starts_grants_nothing_at_the_next(
    tmp_path: pathlib.Path, elsewhere: pathlib.Path, level: tuple[str, str]
) -> None:
    """The next start read the rewritten `.git` file, and its commands' jail granted what it named.

    The second start's manifest and its commands' jail carry the recorded git dir.
    """
    main = _repo(tmp_path / "main")
    wt = _linked(main, tmp_path / "wt")
    first, _calls = _run(wt, [_CREATE, launch_env.FINISH], level)
    assert first.returncode == 0, first.stderr
    other = _point_at_another_repository(wt, elsewhere)

    look = f"cat {main}/.git/HEAD; cat {other}/.git/HEAD"
    second, calls = _run(
        wt, [("run_command", {"argv": ["sh", "-c", look]}), launch_env.FINISH], level
    )

    assert second.returncode == 0, second.stderr
    seen = _command_output(calls)
    assert seen["stdout"] == "ref: refs/heads/main\n", seen
    _first, latest = _sessions(main)
    manifest = json.loads(
        (paths.state_dir(main) / "sessions" / "runs" / latest / "manifest.json").read_text()
    )
    assert manifest["worktree_git_dir"] == str(main / ".git")
    assert _record(wt) == f"{level[0]}\n{main / '.git'}\n"


@pytest.mark.parametrize("level", _LEVELS)
def test_a_record_an_older_agent6_wrote_takes_the_git_dir_once(
    tmp_path: pathlib.Path, elsewhere: pathlib.Path, level: tuple[str, str]
) -> None:
    """A record holding the level alone made agent6's git refuse in the linked worktree.

    The next start takes the git dir its `.git` file names, once: a later rewrite changes
    nothing.
    """
    main = _repo(tmp_path / "main")
    wt = _linked(main, tmp_path / "wt")
    record = paths.git_exposure_record(wt)
    record.parent.mkdir(parents=True)
    record.write_text(f"{level[0]}\n", encoding="utf-8")

    first, _calls = _run(wt, [_CREATE, launch_env.FINISH], level)
    assert first.returncode == 0, first.stderr
    assert _record(wt) == f"{level[0]}\n{main / '.git'}\n"
    _point_at_another_repository(wt, elsewhere)
    second, _calls = _run(wt, [launch_env.FINISH], level)

    assert second.returncode == 0, second.stderr
    assert _record(wt) == f"{level[0]}\n{main / '.git'}\n"
    assert len(_sessions(main)) == 2


@pytest.mark.parametrize("stale", ["gone", "re-added"])
def test_a_stale_record_refuses_naming_the_record_to_delete(
    tmp_path: pathlib.Path, stale: str
) -> None:
    """A record whose git dir is gone, or keeps no entry for the worktree, has one way out.

    The start and a later `sessions diff` refuse with the sentence that names it.
    """
    main = _repo(tmp_path / "main")
    wt = _linked(main, tmp_path / "wt")
    first, _calls = _run(wt, [_CREATE, launch_env.FINISH], ("partial", "auto"))
    assert first.returncode == 0, first.stderr
    (session,) = _sessions(main)
    if stale == "gone":
        main.rename(tmp_path / "moved")
        what = "is gone"
    else:
        _git(main, "worktree", "remove", "--force", str(wt))
        _linked(_repo(tmp_path / "other"), wt)
        what = "keeps no worktree entry for it"
    sentence = (
        f"the repository git dir agent6 recorded for {wt} ({main / '.git'}) {what}: delete"
        f" {paths.git_exposure_record(wt)}, and the next start there reads the dir from its"
        " .git file, which a command run there could have changed"
    )

    start, calls = _run(wt, [_CREATE, launch_env.FINISH], ("partial", "auto"))
    diff = _agent6(wt, "sessions", "diff", session)

    assert (start.returncode, calls) == (2, []), start.stderr
    assert sentence in start.stderr
    assert diff.returncode == 2, diff.stderr
    assert sentence in diff.stderr


def test_a_plain_checkouts_record_keeps_one_line_and_each_reader_its_level(
    tmp_path: pathlib.Path,
) -> None:
    """A second line in the record hid its level: its reader counted the record as `full`."""
    main = _repo(tmp_path / "main")
    wt = _linked(main, tmp_path / "wt")
    for checkout in (main, wt):
        proc, _calls = _run(checkout, [_CREATE, launch_env.FINISH], ("partial", "auto"))
        assert proc.returncode == 0, proc.stderr
    assert _record(main) == "partial\n"
    assert _record(wt) == f"partial\n{main / '.git'}\n"

    unconfined = config_model.Config.model_validate({"sandbox": {"isolation": "none"}})
    for checkout in (main, wt):
        with pytest.raises(
            jail_launcher.JailUnavailableError,
            match=r"ran under sandbox\.isolation = 'partial' and this command resolves 'none'",
        ):
            tools_policy.workspace_isolation(checkout, unconfined)

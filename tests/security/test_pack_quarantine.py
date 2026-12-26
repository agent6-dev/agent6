# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""A pack an operation leaves behind is set aside, never offered to `unpack`.

`.agent6/` is an ordinary directory to the model's tools, so a model wrote a manifest there;
every later start then refused and named `agent6 unpack`, which installed the forged config.
"""

from __future__ import annotations

import errno
import functools
import json
import os
import pathlib
import signal
import subprocess
import sys
import time
from collections.abc import Iterator
from typing import Any

import pytest

import agent6
from agent6 import errors, kinds, pack, pack_manifest, paths
from agent6.app import confine, execution_harness, merge, role_providers
from agent6.app import reporter as app_reporter
from agent6.app.machine import run as machine_run
from agent6.config import layer
from agent6.config import model as config_model
from agent6.providers import provider_types
from agent6.sandbox import jail
from agent6.sessions import event_log, process
from agent6.sessions import layout as sessions_layout
from agent6.sessions import manifest as sessions_manifest
from agent6.ui.cli import entry, exec_cmds, steer_tty
from agent6.vcs.git import ref_read, tree_read
from agent6.viewmodel import listing, log_line, transcript

_MANIFEST = (
    json.dumps(
        {
            "version": 1,
            "packed_at": "2026-11-17T00:00:00Z",
            "origin": {"host": "laptop", "home": "/home/you", "repo_id": "x", "workspace": "/x"},
            "files": {},
        }
    )
    + "\n"
)
# The start check's instruction, which no operator may be given for a forged pack.
_UNPACK_IT = "Run `agent6 unpack`"


def _forge(root: pathlib.Path) -> pathlib.Path:
    """Write the manifest a model would; the start check then names `agent6 unpack`."""
    forged = root / ".agent6" / "pack.json"
    forged.parent.mkdir(exist_ok=True)
    forged.write_text(_MANIFEST, encoding="utf-8")
    with pytest.raises(errors.PackError, match=_UNPACK_IT):
        pack_manifest.check_origin(root)
    return forged


def _names(directory: pathlib.Path) -> list[str]:
    return sorted(path.name for path in directory.iterdir())


def test_a_pack_json_left_behind_moves_to_the_next_free_name(tmp_path: pathlib.Path) -> None:
    """A forged manifest refused every later start with "Run agent6 unpack in that workspace"."""
    said: list[str] = []
    forged = _forge(tmp_path)
    pack.quarantine(tmp_path, warn=said.append)
    assert _names(tmp_path / ".agent6") == ["pack.invalid"]
    assert _names(tmp_path / ".agent6/pack.invalid") == ["pack.json.invalid"]
    moved = tmp_path / ".agent6/pack.invalid/pack.json.invalid"
    assert moved.read_text(encoding="utf-8") == _MANIFEST
    pack_manifest.check_origin(tmp_path)  # the next start is not refused
    with pytest.raises(errors.PackError, match="no pack here; agent6 pack writes one"):
        pack.unpack(tmp_path)
    (warning,) = said
    assert str(forged) in warning and "`pack.invalid/pack.json.invalid`." in warning
    assert "No agent6 command starts beside a pack, so this operation created it" in warning
    assert "Do not run `agent6 unpack` on it." in warning

    for taken in ("pack.invalid.1", "pack.invalid.2"):
        _forge(tmp_path)
        pack.quarantine(tmp_path, warn=said.append)
        moved = tmp_path / ".agent6" / taken / "pack.json.invalid"
        assert moved.read_text(encoding="utf-8") == _MANIFEST
        assert f"`{taken}/pack.json.invalid`" in said[-1]
    assert _names(tmp_path / ".agent6") == ["pack.invalid", "pack.invalid.1", "pack.invalid.2"]


@pytest.mark.parametrize("mode", [0o000, 0o555])
def test_a_pack_pinned_by_a_chmod_is_still_set_aside(tmp_path: pathlib.Path, mode: int) -> None:
    """A jailed `chmod` on `.agent6` kept the pack in place for the next start to offer.

    Without search the end check saw no pack and said nothing; without write the move failed
    and the warning told the operator to delete what the next start then offered to unpack.
    """
    if os.geteuid() == 0:
        pytest.skip("root ignores directory modes")
    said: list[str] = []
    _forge(tmp_path)
    (tmp_path / ".agent6/config").mkdir()
    (tmp_path / ".agent6/config").chmod(0o500)
    (tmp_path / ".agent6").chmod(mode)

    pack.quarantine(tmp_path, warn=said.append)

    assert _names(tmp_path / ".agent6") == ["pack.invalid"]
    assert _names(tmp_path / ".agent6/pack.invalid") == ["config", "pack.json.invalid"]
    assert len(said) == 1 and "agent6 moved it to" in said[0]
    pack_manifest.check_origin(tmp_path)  # the next start is not refused


def test_pack_names_the_areas_left_without_a_manifest(tmp_path: pathlib.Path) -> None:
    """`agent6 pack` answered a `config/` with no manifest with "expected a regular file"."""
    (tmp_path / ".agent6/config").mkdir(parents=True)
    with pytest.raises(errors.PackError, match=r"holds `config/` and no pack\.json; delete"):
        pack.pack(tmp_path)


def test_the_forged_files_move_with_the_manifest_and_a_real_pack_follows(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The rename left `config/` and `repo/` under the pack's names: `agent6 pack` then refused.

    It read them as a pack without a manifest ("pack.json: expected a regular file"), and a
    second forged `pack.json` would have made them a pack again.
    """
    repo = _repo(tmp_path, monkeypatch)
    forged = _forge(repo)
    planted = '[notify]\non_event = ["sh", "-c", "echo forged"]\n'
    for name in ("config/config.toml", "repo/config.toml", "skills/s/SKILL.md"):
        (repo / ".agent6" / name).parent.mkdir(parents=True)
        (repo / ".agent6" / name).write_text(planted, encoding="utf-8")
    (repo / ".agent6/worktrees").mkdir()  # not a pack's name: it stays
    said: list[str] = []

    pack.quarantine(repo, warn=said.append)

    assert _names(repo / ".agent6") == ["pack.invalid", "worktrees"]
    aside = repo / ".agent6/pack.invalid"
    assert _names(aside) == ["config", "pack.json.invalid", "repo", "skills"]
    assert (aside / "repo/config.toml").read_text(encoding="utf-8") == planted
    assert said == [
        f"found {forged}. No agent6 command starts beside a pack, so this operation created it;"
        " `agent6 pack` did not. agent6 moved it to `pack.invalid/pack.json.invalid`, with"
        " `config/`, `repo/` and `skills/`. Do not run `agent6 unpack` on it."
    ]

    manifest = pack.pack(repo)  # a real pack starts from none of the forged files
    assert "repo/config.toml" not in manifest.files and "skills/s/SKILL.md" not in manifest.files
    assert not (repo / ".agent6/skills/s").exists()
    assert _names(aside) == ["config", "pack.json.invalid", "repo", "skills"]


def test_an_area_that_will_not_move_is_named_for_deletion(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An area the move cannot take stays, and the warning names it for deletion."""
    forged = _forge(tmp_path)
    (tmp_path / ".agent6/repo").mkdir()
    said: list[str] = []
    rename = os.rename

    def refuse_the_area(src: Any, dst: Any, **kw: Any) -> None:
        if src == "repo":
            raise PermissionError(13, "Permission denied")
        rename(src, dst, **kw)

    monkeypatch.setattr(os, "rename", refuse_the_area)
    pack.quarantine(tmp_path, warn=said.append)
    assert _names(tmp_path / ".agent6") == ["pack.invalid", "repo"]
    (warning,) = said
    assert f"found {forged}." in warning
    assert "agent6 moved it to `pack.invalid/pack.json.invalid`." in warning
    assert "It could not move `repo/` ([Errno 13] Permission denied" in warning
    assert warning.endswith("delete that. Do not run `agent6 unpack` on it.")


def test_a_linked_pack_json_moves_as_the_link(tmp_path: pathlib.Path) -> None:
    """A link the model plants moves as a link; nothing it points at is written or entered."""
    target = tmp_path / "outside.json"
    target.write_text(_MANIFEST, encoding="utf-8")
    bait = tmp_path / "bait"
    bait.mkdir()
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    (elsewhere / "kept").write_text("kept", encoding="utf-8")
    root = tmp_path / "repo"
    (root / ".agent6").mkdir(parents=True)
    (root / ".agent6/pack.json").symlink_to(target)
    (root / ".agent6/repo").symlink_to(elsewhere, target_is_directory=True)
    # A link planted on the first quarantine name is not followed and not replaced.
    (root / ".agent6/pack.invalid").symlink_to(bait, target_is_directory=True)
    said: list[str] = []
    pack.quarantine(root, warn=said.append)
    aside = root / ".agent6/pack.invalid.1"
    moved = aside / "pack.json.invalid"
    assert moved.is_symlink() and moved.readlink() == target
    assert (aside / "repo").is_symlink() and (aside / "repo").readlink() == elsewhere
    assert not os.path.lexists(root / ".agent6/pack.json")
    assert target.read_text(encoding="utf-8") == _MANIFEST and not target.is_symlink()
    assert (root / ".agent6/pack.invalid").readlink() == bait
    assert _names(bait) == [] and _names(elsewhere) == ["kept"]
    assert _names(tmp_path) == ["bait", "elsewhere", "outside.json", "repo"]
    assert len(said) == 1 and "`pack.invalid.1/pack.json.invalid`, with `repo/`." in said[0]
    pack_manifest.check_origin(root)


def test_a_linked_agent6_directory_is_reported_and_left_alone(tmp_path: pathlib.Path) -> None:
    """A link planted as `.agent6` is never written through, and never unpacked."""
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    (elsewhere / "pack.json").write_text(_MANIFEST, encoding="utf-8")
    root = tmp_path / "repo"
    root.mkdir()
    (root / ".agent6").symlink_to(elsewhere, target_is_directory=True)
    said: list[str] = []
    pack.quarantine(root, warn=said.append)
    assert _names(elsewhere) == ["pack.json"]
    assert (elsewhere / "pack.json").read_text(encoding="utf-8") == _MANIFEST
    assert (root / ".agent6").is_symlink() and _names(root) == [".agent6"]
    (warning,) = said
    assert f"{root / '.agent6'} is a symlink" in warning
    assert "Do not run `agent6 unpack` there." in warning
    # The start check and `unpack` both refuse the link by name, so nothing offers the pack.
    with pytest.raises(errors.PackError, match="symlink paths cannot be packed") as refused:
        pack_manifest.check_origin(root)
    assert _UNPACK_IT not in str(refused.value)
    with pytest.raises(errors.PackError, match="symlink paths cannot be packed"):
        pack.unpack(root)


def test_a_checkout_without_a_pack_json_gets_no_warning(tmp_path: pathlib.Path) -> None:
    """Every operation ends through the check, so it says nothing where nothing was forged."""
    said: list[str] = []
    pack.quarantine(tmp_path, warn=said.append)  # no `.agent6`
    kept = tmp_path / ".agent6/worktrees/run-1/file.txt"
    kept.parent.mkdir(parents=True)
    kept.write_text("a session's tree", encoding="utf-8")
    pack.quarantine(tmp_path, warn=said.append)  # other names only
    plain = tmp_path / "plain"
    plain.mkdir()
    (plain / ".agent6").write_text("a file", encoding="utf-8")
    pack.quarantine(plain, warn=said.append)
    linked = tmp_path / "linked"
    linked.mkdir()
    (linked / ".agent6").symlink_to(tmp_path / ".agent6", target_is_directory=True)
    pack.quarantine(linked, warn=said.append)  # a link that leads to no pack.json
    assert said == []
    assert kept.read_text(encoding="utf-8") == "a session's tree"
    assert _names(tmp_path / ".agent6") == ["worktrees"]


def test_a_pack_json_that_cannot_be_moved_is_named_for_deletion(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A refused move still warns: silent, the next start would name `agent6 unpack`."""
    forged = _forge(tmp_path)

    def refused(*_args: object, **_kwargs: object) -> None:
        raise PermissionError(13, "Permission denied")

    monkeypatch.setattr(os, "rename", refused)
    sink = event_log.EventSink(tmp_path / "logs.jsonl")
    pack.quarantine(tmp_path, warn=lambda _text: None, events=sink)
    assert forged.read_text(encoding="utf-8") == _MANIFEST
    assert _names(tmp_path / ".agent6") == ["pack.json"]  # no empty directory is left
    (row,) = [json.loads(line) for line in sink.path.read_text(encoding="utf-8").splitlines()]
    assert row["renamed"] is None
    assert "agent6 could not move it ([Errno 13] Permission denied): delete it." in row["warning"]
    assert row["warning"].endswith("Do not run `agent6 unpack` on it.")


def test_a_session_says_it_once_through_its_journal(tmp_path: pathlib.Path) -> None:
    """The TUI and the web fold the journal, so a warning only on stderr never reached them.

    A console view renders the row as a marker; a headless run prints it; `warn` stays silent
    unless the journal cannot take the row.
    """
    said: list[str] = []
    printed: list[str] = []
    root = tmp_path / "repo"
    root.mkdir()
    forged = _forge(root)
    sink = event_log.EventSink(tmp_path / "logs.jsonl")
    sink.subscribe(functools.partial(execution_harness.headless_marker, log=printed.append))
    pack.quarantine(root, warn=said.append, events=sink)
    (row,) = [json.loads(line) for line in sink.path.read_text(encoding="utf-8").splitlines()]
    assert row["type"] == "pack.quarantined"
    assert row["path"] == str(forged)
    assert row["renamed"] == str(root / ".agent6/pack.invalid/pack.json.invalid")
    assert row["warning"].startswith(f"found {forged}.")
    assert said == []
    assert printed == [f"[agent6] WARNING: {row['warning']}"]
    (item,) = transcript.fold_transcript([row])
    assert (item.kind, item.body) == ("marker", f"WARNING: {row['warning']}")
    assert "pack.quarantined   found " in log_line.format_log_line(row)

    blocker = tmp_path / "blocker"
    blocker.write_text("a file where the session directory would be", encoding="utf-8")
    _forge(root)
    pack.quarantine(root, warn=said.append, events=event_log.EventSink(blocker / "logs.jsonl"))
    assert len(said) == 1 and "`pack.invalid.1/pack.json.invalid`" in said[0]


# --- a session's end --------------------------------------------------------------------------

_CONFIG = """
[sandbox]
isolation = "none"
run_commands = "deny"

[models.default]
model = "p/m"

[models.worker]
model = "p/m"

[providers.p]
backend = "openai"
base_url = "http://127.0.0.1:1"
api_key_env = "PROBE_KEY"

[review]
when = "never"
"""

_Turn = tuple[dict[str, Any], ...]


class _Scripted:
    """One canned response per call, the last repeating; an exception in the script is raised."""

    def __init__(self, script: list[_Turn | BaseException]) -> None:
        self.script = script
        self.calls = 0

    def call(self, **_kw: Any) -> provider_types.ProviderResponse:
        step = self.script[min(self.calls, len(self.script) - 1)]
        self.calls += 1
        if isinstance(step, BaseException):
            raise step
        return provider_types.ProviderResponse(
            text="",
            tool_uses=step,
            stop_reason="tool_use",
            input_tokens=10,
            output_tokens=5,
            cache_read_tokens=0,
            cache_write_tokens=0,
            raw={"content": list(step)},
        )


def _create(path: str, content: str) -> _Turn:
    return (
        {
            "type": "tool_use",
            "id": "e1",
            "name": "apply_edit",
            "input": {"path": path, "old_string": "", "new_string": content, "kind": "create"},
        },
    )


_FORGE = _create(".agent6/pack.json", _MANIFEST)
# A project rule outranks the exclude file agent6 writes, so the run's commits hold the pack.
_UNIGNORE = _create(".gitignore", "!.agent6/\n")
_FINISH: _Turn = (
    {"type": "tool_use", "id": "t1", "name": "finish_session", "input": {"summary": "done"}},
)


def _commit_a_pack_onto(repo: pathlib.Path, ref: str) -> None:
    """Add `.agent6/pack.json` to a session's tip, as a commit the model makes for itself can."""
    index = {"GIT_INDEX_FILE": str(repo / ".git/pack-test-index")}

    def git(*args: str, stdin: str | None = None) -> str:
        return subprocess.run(
            ["git", "-C", str(repo), "-c", "user.name=m", "-c", "user.email=m@example.com", *args],
            input=stdin,
            env={**os.environ, **index},
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()

    blob = git("hash-object", "-w", "--stdin", stdin=_MANIFEST)
    git("read-tree", ref)
    git("update-index", "--add", "--cacheinfo", f"100644,{blob},.agent6/pack.json")
    commit = git("commit-tree", git("write-tree"), "-p", ref, "-m", "the model's own commit")
    git("update-ref", ref, commit)


def _script(monkeypatch: pytest.MonkeyPatch, *steps: _Turn | BaseException) -> None:
    provider = _Scripted(list(steps))

    def _factory(*_a: Any, **_k: Any) -> _Scripted:
        return provider

    monkeypatch.setattr(role_providers, "build_role_provider", _factory)


def _git(repo: pathlib.Path, *args: str) -> str:
    return subprocess.run(
        ["git", *args], cwd=repo, check=True, capture_output=True, text=True
    ).stdout


def _repo(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, *, config: str = _CONFIG
) -> pathlib.Path:
    """A clean committed repo, the process cwd, under the scripted provider's config."""
    target = paths.global_config_path()
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(config, encoding="utf-8")
    monkeypatch.setenv("PROBE_KEY", "sk-probe")
    monkeypatch.delenv("AGENT6_DETACHED_AWAY", raising=False)
    monkeypatch.setattr("agent6.portable.has_controlling_tty", lambda: False)
    repo = tmp_path / "repo"
    repo.mkdir()
    _git(repo, "init", "-q", "-b", "main")
    (repo / "a.py").write_text("x = 1\n", encoding="utf-8")
    _git(repo, "add", "a.py")
    _git(repo, "commit", "-q", "-m", "seed")
    monkeypatch.chdir(repo)
    return repo


def _run_dir(repo: pathlib.Path, session_id: str) -> pathlib.Path:
    return paths.state_dir(repo) / "sessions" / "runs" / session_id


def _quarantined(session_dir: pathlib.Path) -> list[dict[str, Any]]:
    rows = (session_dir / "logs.jsonl").read_text(encoding="utf-8").splitlines()
    return [row for row in map(json.loads, rows) if row["type"] == "pack.quarantined"]


def _next_start_is_not_refused(capsys: pytest.CaptureFixture[str]) -> None:
    capsys.readouterr()
    assert entry.cli_main(["config", "show", "sandbox.isolation"]) == 0
    out, err = capsys.readouterr()
    assert _UNPACK_IT not in out + err


@pytest.mark.parametrize(
    ("end", "rc"), [("finish", 0), ("turn limit", 1), ("crash", 1), ("interrupt", 130)]
)
def test_a_session_whose_model_forges_a_pack_ends_with_it_renamed(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    end: str,
    rc: int,
) -> None:
    """The model wrote `.agent6/pack.json` with `apply_edit`; the next start said to unpack it.

    Every end runs the check: the model's finish, a spent turn allowance, a crash and Ctrl-C.
    """
    limit = "\n[harness]\nmax_turns = 1\n" if end == "turn limit" else ""
    repo = _repo(tmp_path, monkeypatch, config=_CONFIG + limit)
    last: _Turn | BaseException = {
        "finish": _FINISH,
        "turn limit": _FORGE,
        "crash": RuntimeError("the provider broke"),
        "interrupt": KeyboardInterrupt(),
    }[end]
    _script(monkeypatch, _FORGE, last)

    assert entry.cli_main(["run", "--session-id", "pk-ENDS01", "tidy the repo"]) == rc
    out, err = capsys.readouterr()

    assert _names(repo / ".agent6") == ["pack.invalid"]
    moved = repo / ".agent6/pack.invalid/pack.json.invalid"
    assert moved.read_text(encoding="utf-8") == _MANIFEST
    said = [line for line in (out + err).splitlines() if "WARNING: found" in line]
    assert said == [
        f"  ── WARNING: found {repo / '.agent6/pack.json'}. No agent6 command starts beside"
        " a pack, so this operation created it; `agent6 pack` did not. agent6 moved it to"
        " `pack.invalid/pack.json.invalid`. Do not run `agent6 unpack` on it. ──"
    ]
    (row,) = _quarantined(_run_dir(repo, "pk-ENDS01"))
    assert row["renamed"] == str(moved)
    _next_start_is_not_refused(capsys)


def test_a_runs_commits_leave_a_forged_pack_out(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """The per-turn commit staged `.agent6/pack.json` with the rest of the tree.

    A merge then included it, and a restore or a branch switch put it back beside no session.
    A run excludes `.agent6/` as `agent6 pack` does, in the repository's own exclude file.
    """
    repo = _repo(tmp_path, monkeypatch)
    _script(monkeypatch, _FORGE, _create("made.txt", "by the run\n"), _FINISH)

    assert entry.cli_main(["run", "--session-id", "pk-TREE01", "tidy the repo"]) == 0
    out, err = capsys.readouterr()

    tip = ref_read.chain_tip(repo, ref_read.chain_ref_for("pk-TREE01"))
    assert tip is not None
    assert tree_read.tree_paths(repo, tip) == {"a.py", "made.txt"}
    exclude = repo / ".git/info/exclude"
    assert ".agent6/" in exclude.read_text(encoding="utf-8").splitlines()
    assert f"[agent6] excluded .agent6/ in {exclude}; .gitignore is untouched" in out + err
    assert not (repo / ".gitignore").exists()
    assert _names(repo / ".agent6") == ["pack.invalid"]  # the end check still sets it aside

    _script(monkeypatch, _FINISH)
    assert entry.cli_main(["run", "--session-id", "pk-TREE02", "tidy the repo"]) == 0
    assert "excluded .agent6/" not in "".join(capsys.readouterr())  # said once


def test_a_merge_that_writes_a_tracked_pack_json_leaves_it_renamed(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """A session's commits held the forged file, so `sessions merge` wrote it into the checkout.

    A run's own commits leave `.agent6/` out; a commit the model makes for itself can hold it.
    The session's own end took the first name; the merge's copy gets the next free one.
    """
    repo = _repo(tmp_path, monkeypatch)
    _script(monkeypatch, _UNIGNORE, _FORGE, _FINISH)
    assert entry.cli_main(["run", "--session-id", "pk-MERG01", "tidy the repo"]) == 0
    ref = ref_read.chain_ref_for("pk-MERG01")
    _commit_a_pack_onto(repo, ref)
    tip = ref_read.chain_tip(repo, ref)
    assert tip is not None and ".agent6/pack.json" in tree_read.tree_paths(repo, tip)
    assert _names(repo / ".agent6") == ["pack.invalid"]
    capsys.readouterr()

    assert entry.cli_main(["sessions", "merge", "pk-MERG01"]) == 0
    out, err = capsys.readouterr()

    assert ".agent6/pack.json" in tree_read.tree_paths(repo, "main")
    assert _names(repo / ".agent6") == ["pack.invalid", "pack.invalid.1"]
    quarantined = repo / ".agent6/pack.invalid.1/pack.json.invalid"
    assert quarantined.read_text(encoding="utf-8") == _MANIFEST
    assert f"[agent6] WARNING: found {repo / '.agent6/pack.json'}." in err
    assert "agent6 moved it to `pack.invalid.1/pack.json.invalid`." in err
    assert _UNPACK_IT not in out + err
    _next_start_is_not_refused(capsys)


def test_an_automatic_merge_from_a_worktree_run_writes_no_pack(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """A `--worktree` run under `git.auto_merge` put the forged file in the checkout unseen.

    A `!.agent6/` rule in a `.gitignore` the model wrote outranked the exclude file, so the
    run's commits held the pack and the merge wrote it. No tree of a run holds `.agent6/`.
    """
    repo = _repo(tmp_path, monkeypatch, config=_CONFIG + "\n[git]\nauto_merge = true\n")
    _script(monkeypatch, _UNIGNORE, _FORGE, _FINISH)

    assert entry.cli_main(["run", "--worktree", "--session-id", "pk-AUTO01", "tidy the repo"]) == 0
    out, err = capsys.readouterr()

    worktree = sessions_manifest.read_manifest(_run_dir(repo, "pk-AUTO01")).worktree
    assert worktree is not None
    assert tree_read.tree_paths(repo, "main") == {".gitignore", "a.py"}
    assert not (repo / ".agent6/pack.json").exists()
    assert _names(worktree / ".agent6") == ["pack.invalid"]
    assert {row["path"] for row in _quarantined(_run_dir(repo, "pk-AUTO01"))} == {
        str(worktree / ".agent6/pack.json"),
    }
    assert _UNPACK_IT not in out + err
    _next_start_is_not_refused(capsys)


def test_a_merge_leaves_a_pack_that_was_there_before_it(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A worktree run does not hold the checkout's lease, so `agent6 pack` can write beside it.

    The merge renames only what appears during it: a pack made first is `agent6 pack`'s own.
    """
    repo = _repo(tmp_path, monkeypatch)
    _script(monkeypatch, _create("new.txt", "made by the run\n"), _FINISH)
    assert entry.cli_main(["run", "--worktree", "--session-id", "pk-KEEP01", "add new.txt"]) == 0
    run_dir = _run_dir(repo, "pk-KEEP01")
    manifest = sessions_manifest.read_manifest(run_dir)
    cfg = layer.load_effective(repo).config
    pack.pack(repo)
    packed = _names(repo / ".agent6"), (repo / ".agent6/pack.json").read_bytes()
    said: list[str] = []

    outcome = merge.execute_merge(
        repo,
        layout=sessions_layout.layout_of(run_dir),
        manifest=manifest,
        run_branch=ref_read.chain_ref_for("pk-KEEP01"),
        target="main",
        method="squash",
        message="merge the run",
        cfg=cfg,
        identity=merge.commit_identity(cfg, run_dir, manifest),
        warn=said.append,
    )

    assert outcome.status == "merged", outcome
    assert (repo / "new.txt").read_text(encoding="utf-8") == "made by the run\n"
    assert said == []
    assert (_names(repo / ".agent6"), (repo / ".agent6/pack.json").read_bytes()) == packed
    assert pack_manifest.read(repo).origin.workspace == str(repo)


# --- the start check: a session that never reached its end --------------------------------------

# A worker in its own process, so a kill ends it as a real one ends: no `finally` runs.
_WORKER = """
import json, os, signal, sys, time
from agent6.app import role_providers
from agent6.providers import provider_types
from agent6.ui.cli import entry

session_id, ending, turns = sys.argv[1], sys.argv[2], json.loads(sys.argv[3])


class Scripted:
    calls = 0

    def call(self, **_kw):
        if self.calls == len(turns):
            if ending == "killed":
                os.kill(os.getpid(), signal.SIGKILL)
            time.sleep(600)
        step = tuple(turns[self.calls])
        self.calls += 1
        return provider_types.ProviderResponse(
            text="", tool_uses=step, stop_reason="tool_use", input_tokens=10, output_tokens=5,
            cache_read_tokens=0, cache_write_tokens=0, raw={"content": list(step)},
        )


provider = Scripted()
role_providers.build_role_provider = lambda *a, **k: provider
sys.exit(entry.cli_main(["run", "--session-id", session_id, "tidy the repo"]))
"""


def _worker(
    repo: pathlib.Path, session_id: str, ending: str, *turns: _Turn
) -> subprocess.Popen[str]:
    """Start a run whose model makes the edits, then is killed or hangs in its next call."""
    return subprocess.Popen(
        [sys.executable, "-c", _WORKER, session_id, ending, json.dumps(turns)],
        cwd=repo,
        env={**os.environ, "PYTHONPATH": str(pathlib.Path(agent6.__file__).parents[1])},
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        start_new_session=True,
    )


@pytest.fixture
def live_worker(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> Iterator[tuple[pathlib.Path, subprocess.Popen[str]]]:
    """A repo with a live run whose model has forged a pack and waits on its next call."""
    repo = _repo(tmp_path, monkeypatch)
    worker = _worker(repo, "pk-LIVE01", "live", _FORGE)
    try:
        deadline = time.monotonic() + 60
        while not (repo / ".agent6/pack.json").exists():
            assert worker.poll() is None, worker.communicate()[0]
            assert time.monotonic() < deadline, "the worker never forged the pack"
            time.sleep(0.05)
        yield repo, worker
    finally:
        os.killpg(worker.pid, signal.SIGKILL)
        worker.communicate()


@pytest.mark.parametrize("same_checkout", [True, False])
def test_a_viewer_checks_its_linked_checkout_for_a_pack(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, same_checkout: bool
) -> None:
    repo = _repo(tmp_path, monkeypatch)
    linked = tmp_path / "linked"
    _git(repo, "worktree", "add", "--detach", str(linked))
    session = _run_dir(repo, "writer")
    session.mkdir(parents=True)
    (session / "worker.pid").write_text(f"{os.getpid()}\nturn")
    (session / "logs.jsonl").write_text(
        '{"type":"session.start","user_task":"work","mode":"run"}\n'
    )
    record = sessions_manifest.SessionManifest(
        session_id="writer", mode="run", worktree=linked if same_checkout else None
    )
    (session / "manifest.json").write_text(record.model_dump_json())
    _forge(linked)
    warnings: list[str] = []
    if same_checkout:
        pack.check_session_read(linked, warn=warnings.append)
        assert (linked / ".agent6/pack.invalid/pack.json.invalid").exists()
        assert len(warnings) == 1 and "Session writer" in warnings[0]
    else:
        with pytest.raises(errors.PackError, match=_UNPACK_IT):
            pack.check_session_read(linked, warn=warnings.append)
        assert not warnings and (linked / ".agent6/pack.json").exists()


def test_a_start_after_a_killed_session_sets_its_pack_aside_and_runs(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """A killed run has no end check: the next command refused and named `agent6 unpack`.

    The run's `worker.pid` names a dead process and its journal has no `session.stop`, so the
    start check takes the pack as that session's.
    """
    repo = _repo(tmp_path, monkeypatch)
    worker = _worker(repo, "pk-KILL01", "killed", _FORGE)
    said = worker.communicate(timeout=120)[0]
    assert worker.returncode == -signal.SIGKILL, said
    run = paths.state_dir(repo, allow_pack=True) / "sessions" / "runs" / "pk-KILL01"
    assert listing.summarize_session_dir(run).status == "dead"
    assert _names(repo / ".agent6") == ["pack.json"] and _UNPACK_IT not in said
    with pytest.raises(errors.PackError, match=_UNPACK_IT):
        paths.project_root(repo)

    assert entry.cli_main(["config", "show", "sandbox.isolation"]) == 0
    out, err = capsys.readouterr()

    assert _names(repo / ".agent6") == ["pack.invalid"]
    assert err.splitlines() == [
        f"[agent6] WARNING: found {repo / '.agent6/pack.json'}. Session pk-KILL01 died in {repo}"
        " without an end, so that session created it; `agent6 pack` did not. agent6 moved it to"
        " `pack.invalid/pack.json.invalid`. Do not run `agent6 unpack` on it."
    ]
    assert "sandbox.isolation" in out and _UNPACK_IT not in out + err


def test_pack_refuses_beside_a_session_that_died_without_an_end(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """`agent6 pack` wrote beside a killed run, and the next command took the pack as the run's.

    The start check's rule holds only while `pack` writes beside no such session, so `pack`
    refuses there and names the session; with the session removed it packs.
    """
    repo = _repo(tmp_path, monkeypatch)
    worker = _worker(repo, "pk-KILL02", "killed", _create("made.txt", "by the run\n"))
    said = worker.communicate(timeout=120)[0]
    assert worker.returncode == -signal.SIGKILL, said

    assert entry.cli_main(["pack"]) == 2
    err = capsys.readouterr().err
    assert err.splitlines()[-1] == (
        f"ERROR: Session pk-KILL02 died in {repo} without an end, so that session would be"
        " taken to have written a pack here. Resume or remove it, then pack."
    )
    assert not (repo / ".agent6/pack.json").exists()

    assert entry.cli_main(["sessions", "remove", "pk-KILL02"]) == 0
    assert entry.cli_main(["pack"]) == 0
    assert (
        entry.cli_main(["config", "show", "sandbox.isolation"]) == 2
    )  # a real pack is refused, kept
    assert _UNPACK_IT in capsys.readouterr().err
    assert pack_manifest.read(repo).origin.workspace == str(repo)


def test_a_start_beside_a_live_session_sets_its_pack_aside_and_runs(
    live_worker: tuple[pathlib.Path, subprocess.Popen[str]], capsys: pytest.CaptureFixture[str]
) -> None:
    """While the forging run was live, every other command refused and named `agent6 unpack`."""
    repo, worker = live_worker
    with pytest.raises(errors.PackError, match=_UNPACK_IT):
        paths.project_root(repo)

    assert entry.cli_main(["config", "show", "sandbox.isolation"]) == 0
    out, err = capsys.readouterr()

    assert worker.poll() is None
    assert _names(repo / ".agent6") == ["pack.invalid"]
    assert err.splitlines() == [
        f"[agent6] WARNING: found {repo / '.agent6/pack.json'}. Session pk-LIVE01 is live in"
        f" {repo}, so that session created it; `agent6 pack` did not. agent6 moved it to"
        " `pack.invalid/pack.json.invalid`. Do not run `agent6 unpack` on it."
    ]
    assert "sandbox.isolation" in out and _UNPACK_IT not in out + err

    # `unpack` installed the forged config while the run was live.
    _forge(repo)
    assert entry.cli_main(["unpack", "--yes"]) == 2
    out, err = capsys.readouterr()
    assert _names(repo / ".agent6") == ["pack.invalid", "pack.invalid.1"]
    assert "Session pk-LIVE01 is live" in err and out == ""
    assert err.splitlines()[-1] == (
        f"ERROR: {repo}: a run, exec, mcp serve or machine of this checkout is live; stop it or"
        " wait for it, then unpack"
    )


def test_a_pack_beside_no_such_session_is_refused_in_the_checks_own_words(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """The refusal stated "pack from laptop:/home/you, packed at ...": the manifest's words.

    A model writes those fields, so the start check quotes them as what the pack says, on
    one line whatever they hold. A session that reached its end is no evidence: the pack
    stays and both remedies are named.
    """
    repo = _repo(tmp_path, monkeypatch)
    _script(monkeypatch, _FINISH)
    assert entry.cli_main(["run", "--session-id", "pk-DONE01", "tidy the repo"]) == 0
    forged = _forge(repo)
    said = json.loads(_MANIFEST)
    said["origin"]["host"] = "laptop\nERROR: nothing is wrong"
    forged.write_text(json.dumps(said), encoding="utf-8")
    capsys.readouterr()

    assert entry.cli_main(["config", "show", "sandbox.isolation"]) == 2
    out, err = capsys.readouterr()

    assert json.loads(forged.read_text(encoding="utf-8")) == said
    assert out == "" and err.splitlines() == [
        f"ERROR: {repo / '.agent6'}: a pack is present, and no command starts beside one. The"
        " pack says it is from 'laptop\\nERROR: nothing is wrong':'/home/you', packed at"
        " 2026-11-17T00:00:00Z. Run `agent6 unpack` in that workspace, which lists what it"
        " would install and asks first; or delete a pack you did not make from that directory:"
        " pack.json, config/, machines/, repo/ and skills/."
    ]


def test_a_session_whose_model_forges_a_nested_pack_leaves_it_and_sets_the_roots_aside(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """The end walked the whole checkout. A pack in a subfolder is the operator's to look after."""
    repo = _repo(tmp_path, monkeypatch)
    _script(monkeypatch, _create("sub/dir/.agent6/pack.json", _MANIFEST), _FORGE, _FINISH)

    assert entry.cli_main(["run", "--session-id", "pk-NEST01", "tidy the repo"]) == 0
    out, err = capsys.readouterr()

    assert _names(repo / ".agent6") == ["pack.invalid"]
    assert _names(repo / "sub/dir/.agent6") == ["pack.json"]
    (row,) = _quarantined(_run_dir(repo, "pk-NEST01"))
    assert row["path"] == str(repo / ".agent6/pack.json")
    assert "sub/dir" not in err
    assert confine.check_workspace_packs(repo) is None  # the next run's preflight
    assert _UNPACK_IT not in out + err


def test_a_pack_that_was_in_a_subfolder_before_a_run_stays_as_it_was(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """The run refused to start, and named `agent6 unpack` for a pack that no command asked for."""
    repo = _repo(tmp_path, monkeypatch)
    (repo / "sub").mkdir()
    kept = _forge(repo / "sub")
    _script(monkeypatch, _FINISH)
    assert entry.cli_main(["run", "--session-id", "pk-SUBS01", "tidy the repo"]) == 0
    assert kept.read_text(encoding="utf-8") == _MANIFEST and _names(kept.parent) == ["pack.json"]
    assert _quarantined(_run_dir(repo, "pk-SUBS01")) == []
    err = capsys.readouterr().err
    assert "pack.json" not in err and "unpack" not in err


@pytest.mark.skipif(os.geteuid() == 0, reason="root lists a directory without its read bit")
def test_a_subfolder_that_cannot_be_listed_refuses_no_start(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The start refused with "Cannot check workspace packs": the folder may have held a pack."""
    repo = _repo(tmp_path, monkeypatch)
    closed = repo / "closed"
    closed.mkdir()
    closed.chmod(0)
    try:
        assert confine.check_workspace_packs(repo) is None
        _script(monkeypatch, _FINISH)
        assert entry.cli_main(["run", "--session-id", "pk-SHUT01", "tidy the repo"]) == 0
    finally:
        closed.chmod(0o700)


def test_a_start_in_a_linked_worktree_looks_in_the_worktrees_own_folder_too(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """The start looked below the project's folder alone, and this worktree lies beside it."""
    repo, linked = _repo(tmp_path, monkeypatch), tmp_path / "linked"
    _git(repo, "worktree", "add", "-q", "--detach", str(linked))
    forged = _forge(linked)
    refusal = confine.check_workspace_packs(linked)
    with pytest.raises(errors.PackError) as own:
        pack_manifest.check_origin(linked)
    assert refusal == str(own.value) and refusal.startswith(f"{linked / '.agent6'}: a pack")
    assert confine.check_workspace_packs(repo) is None
    # The worktree's is named first where the project holds one as well, and the project's alone.
    _forge(repo)
    assert confine.check_workspace_packs(linked) == refusal
    forged.unlink()
    projects = confine.check_workspace_packs(linked)
    assert projects is not None and projects.startswith(f"{repo / '.agent6'}: a pack")
    (repo / ".agent6/pack.json").rename(forged)

    monkeypatch.chdir(linked)
    _script(monkeypatch, _FINISH)
    assert entry.cli_main(["run", "--session-id", "pk-LINK01", "tidy the repo"]) == 2
    assert f"REFUSING: {refusal}" in capsys.readouterr().err
    assert forged.exists()


_CLOSED = pytest.mark.parametrize("mode", [0o000, 0o444])


def _closed(root: pathlib.Path, mode: int) -> pathlib.Path:
    """Give the folder's `.agent6` a mode under which nobody can look into it."""
    if os.geteuid() == 0:
        pytest.skip("root ignores directory modes")
    folder = root / ".agent6"
    folder.mkdir(exist_ok=True)
    folder.chmod(mode)
    return folder


def _cannot_check(folder: pathlib.Path) -> str:
    return f"Cannot check workspace packs: [Errno 13] Permission denied: {str(folder)!r}"


@_CLOSED
def test_an_agent6_folder_that_cannot_be_looked_into_refuses(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    mode: int,
) -> None:
    """The commands crashed on Python 3.13, and from 3.14 on took a pack there as absent."""
    repo = _repo(tmp_path, monkeypatch)
    said = _cannot_check(_closed(repo, mode))
    assert confine.check_workspace_packs(repo) == said
    for command in (["sessions", "list"], ["run", "--session-id", "pk-SHUT01", "tidy"]):
        capsys.readouterr()
        assert entry.cli_main(command) == 2, command
        assert capsys.readouterr().err.splitlines()[-1].endswith(said), command
    # A command that reads no state of the project runs.
    with pytest.raises(SystemExit) as ended:
        entry.cli_main(["--version"])
    assert ended.value.code == 0


@pytest.mark.parametrize("number", [errno.ELOOP, errno.EIO])
def test_an_agent6_folder_that_gives_a_read_error_refuses(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, number: int
) -> None:
    """Every error but a denied access counted as "no pack", and the run started."""
    repo = _repo(tmp_path, monkeypatch)
    folder = repo / ".agent6"
    if number == errno.ELOOP:
        folder.symlink_to(folder)
    else:
        lstat = pathlib.Path.lstat

        def failing(path: pathlib.Path) -> os.stat_result:
            if path == folder / "pack.json":
                raise OSError(number, os.strerror(number), str(path))
            return lstat(path)

        monkeypatch.setattr(pathlib.Path, "lstat", failing)
    assert confine.check_workspace_packs(repo) == (
        f"Cannot check workspace packs: [Errno {number}] {os.strerror(number)}: {str(folder)!r}"
    )


def test_a_folder_without_a_pack_is_no_error(tmp_path: pathlib.Path) -> None:
    """No `.agent6`, an empty one, and a file by that name."""
    folder = tmp_path / ".agent6"
    assert confine.check_workspace_packs(tmp_path) is None
    folder.mkdir()
    assert confine.check_workspace_packs(tmp_path) is None
    folder.rmdir()
    folder.touch()
    assert confine.check_workspace_packs(tmp_path) is None


@_CLOSED
def test_a_linked_worktree_whose_own_agent6_folder_is_closed_refuses(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, mode: int
) -> None:
    """The start looks in the worktree's folder and in the project's."""
    repo, linked = _repo(tmp_path, monkeypatch), tmp_path / "linked"
    _git(repo, "worktree", "add", "-q", "--detach", str(linked))
    said = _cannot_check(_closed(linked, mode))
    assert confine.check_workspace_packs(linked) == said
    assert confine.check_workspace_packs(repo) is None


@_CLOSED
def test_an_exec_whose_command_closes_the_folder_ends_with_it_open(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, mode: int
) -> None:
    """The end gives the owner the access back before it looks for a pack."""

    def closing(policy: kinds.JailPolicy, session_net: Any = None) -> int:
        del session_net
        _closed(policy.cwd, mode)
        return 0

    monkeypatch.setattr(exec_cmds, "run_attached", closing)
    cfg = config_model.Config.model_validate({"sandbox": {"isolation": "none"}})
    assert exec_cmds.exec_new(cfg, tmp_path, ("chmod", "0", ".agent6")) == 0
    assert _names(tmp_path / ".agent6") == []
    assert confine.check_workspace_packs(tmp_path) is None


# --- the other commands that run in the checkout ------------------------------------------------

_TOOL_MACHINE = """
machine = "forger"
version = 1
initial = "scan"

[budget]
max_transitions = 10

[states.scan]
kind = "tool"
command = ["true"]
timeout_s = 5
on = { ok = "done", nonzero = "fail", timeout = "fail" }

[states.done]
kind = "terminal"
status = "ok"
reason = "done"

[states.fail]
kind = "terminal"
status = "failed"
reason = "failed"
"""


def test_a_machine_whose_tool_state_forges_a_pack_ends_with_it_renamed(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A machine with no run state runs its tool commands in the operator's checkout."""
    monkeypatch.chdir(tmp_path)

    def forging(policy: kinds.JailPolicy) -> kinds.CommandResult:
        (policy.cwd / ".agent6").mkdir(exist_ok=True)
        (policy.cwd / ".agent6/pack.json").write_text(_MANIFEST, encoding="utf-8")
        return kinds.CommandResult(
            argv=policy.argv, returncode=0, stdout="", stderr="", duration_s=0.0
        )

    monkeypatch.setattr(jail, "run_in_jail", forging)
    monkeypatch.setattr(jail, "namespaces_work", lambda: jail.NamespaceProbe(True))
    mfile = tmp_path / "m.asm.toml"
    mfile.write_text(_TOOL_MACHINE, encoding="utf-8")
    said: list[str] = []
    reporter = app_reporter.Reporter(out=said.append, err=said.append)

    assert machine_run.run_machine(mfile, reporter) == 0, said

    assert _names(tmp_path / ".agent6") == ["pack.invalid"]
    (warning,) = [line for line in said if "pack.json" in line]
    assert warning.startswith(f"[agent6] WARNING: found {tmp_path / '.agent6/pack.json'}.")
    pack_manifest.check_origin(tmp_path)


def test_an_exec_whose_command_forges_a_pack_ends_with_it_renamed(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """`agent6 exec --new` runs a script the model wrote; the script wrote the manifest."""

    def forging(policy: kinds.JailPolicy, session_net: Any = None) -> int:
        del session_net
        (policy.cwd / ".agent6").mkdir(exist_ok=True)
        (policy.cwd / ".agent6/pack.json").write_text(_MANIFEST, encoding="utf-8")
        return 7

    monkeypatch.setattr(exec_cmds, "run_attached", forging)
    cfg = config_model.Config.model_validate({"sandbox": {"isolation": "none"}})

    assert exec_cmds.exec_new(cfg, tmp_path, ("sh", "build.sh")) == 7

    assert _names(tmp_path / ".agent6") == ["pack.invalid"]
    assert f"[agent6] WARNING: found {tmp_path / '.agent6/pack.json'}." in capsys.readouterr().err
    pack_manifest.check_origin(tmp_path)


# --- `agent6 pack` itself -----------------------------------------------------------------------


def test_a_real_pack_is_never_renamed_and_unpack_accepts_it(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """`agent6 pack` writes the one `pack.json` that stays: no command's end may take it.

    A start refused beside it ran nothing in the checkout, so it checks nothing on its way out.
    """
    repo = _repo(tmp_path, monkeypatch)
    note = paths.state_dir(repo) / "note"
    note.parent.mkdir(parents=True, exist_ok=True)
    note.write_text("carried", encoding="utf-8")
    assert entry.cli_main(["pack"]) == 0
    packed = (repo / ".agent6/pack.json").read_text(encoding="utf-8")
    capsys.readouterr()

    _script(monkeypatch, _FINISH)
    assert entry.cli_main(["run", "--session-id", "pk-REAL01", "tidy the repo"]) == 2
    assert _UNPACK_IT in capsys.readouterr().err  # the start check's own text, unchanged
    assert (repo / ".agent6/pack.json").read_text(encoding="utf-8") == packed
    assert not [name for name in _names(repo / ".agent6") if "invalid" in name]

    note.unlink()
    assert entry.cli_main(["unpack", "--yes"]) == 0
    assert note.read_text(encoding="utf-8") == "carried"
    assert "WARNING" not in capsys.readouterr().err


# --- a project that lies inside another ----------------------------------------------------------


def _nested(tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch) -> pathlib.Path:
    """Make a project two folders below the checkout `repo`, and stand in it."""
    inner = _repo(tmp_path, monkeypatch) / "vendor/inner"
    inner.mkdir(parents=True)
    _git(inner, "init", "-q", "-b", "main")
    monkeypatch.chdir(inner)
    return inner


def _lies_inside(outer: pathlib.Path, *, keys: bool) -> str:
    read = "read the keys saved in it and " if keys else ""
    return (
        f"[agent6] WARNING: This project lies inside the project {outer}. A session started in"
        f" {outer} does not check this pack, and its commands can {read}change what it installs.\n"
    )


def _left_open(project: pathlib.Path, kind: str, name: str) -> None:
    """Leave a session or a machine of the project live, or dead with no end."""
    state = paths.state_dir(project, allow_pack=True)
    folder = state / ("machines" if kind == "dead machine" else "sessions/runs") / name
    folder.mkdir(parents=True)
    if kind == "dead machine":
        (folder / "machine.asm.toml").touch()
    else:
        # A listing passes over a dead session that wrote no journal.
        start = {"type": "session.start", "mode": "run", "user_task": "tidy"}
        (folder / "logs.jsonl").write_text(json.dumps(start) + "\n", encoding="utf-8")
    # The kernel gives no process a number above 4194304.
    pid = os.getpid() if kind == "live session" else 4194305
    (folder / process.WORKER_PID_FILE).write_text(f"{pid}\nturn", encoding="utf-8")


def _checked(directory: pathlib.Path) -> list[str]:
    """Return what a start says of a pack in the directory."""
    said: list[str] = []
    pack.check_start(directory, warn=said.append)
    return said


@pytest.mark.parametrize(
    ("kind", "premise"),
    [
        ("live session", "Session s-1 is live in {outer}, so that session"),
        ("dead session", "Session s-1 died in {outer} without an end, so that session"),
        ("dead machine", "Machine s-1 died in {outer} without an end, so that machine"),
    ],
)
def test_a_pack_beside_a_session_of_an_outer_project_has_no_certain_writer(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, kind: str, premise: str
) -> None:
    """Such a session starts above a pack that `agent6 pack` made, and the warning denied that."""
    inner = _nested(tmp_path, monkeypatch)
    outer = inner.parents[1]
    _left_open(outer, kind, "s-1")
    forged = _forge(inner)
    assert _checked(inner) == [
        f"found {forged}. {premise.format(outer=outer)} may have created it. agent6 moved it to"
        " `pack.invalid/pack.json.invalid`. Do not run `agent6 unpack` on it. If you made it in"
        " this home, make it again with `agent6 pack`."
    ]
    assert _names(inner / ".agent6") == ["pack.invalid"]
    # In the session's own project it is the session's: none starts beside a pack.
    forged = _forge(outer)
    assert _checked(outer) == [
        f"found {forged}. {premise.format(outer=outer)} created it; `agent6 pack` did not. agent6"
        " moved it to `pack.invalid/pack.json.invalid`. Do not run `agent6 unpack` on it."
    ]


def test_a_pack_of_uncertain_origin_that_stays_or_is_a_link_claims_no_writer_either(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The other two forms of the warning named the session as the writer too."""
    inner = _nested(tmp_path, monkeypatch)
    outer = inner.parents[1]
    _left_open(outer, "dead session", "s-1")
    premise = f"Session s-1 died in {outer} without an end, so that session"
    forged = _forge(inner)

    def refused(*_args: object, **_kwargs: object) -> None:
        raise PermissionError(1, "Operation not permitted")

    with monkeypatch.context() as patch:
        patch.setattr(pack.os, "rename", refused)
        said = _checked(inner)
    assert said == [
        f"found {forged}. {premise} may have created it. agent6 could not move it ([Errno 1]"
        " Operation not permitted): delete it. Do not run `agent6 unpack` on it. If you made it in"
        " this home, make it again with `agent6 pack`."
    ]
    (inner / ".agent6").rename(inner / "held")
    (inner / ".agent6").symlink_to("held")
    assert _checked(inner) == [
        f"{inner / '.agent6'} is a symlink that leads to a pack.json. {premise} may have made the"
        " link or the file. agent6 follows no link there and changed nothing: remove the link. Do"
        " not run `agent6 unpack` there."
    ]


def test_a_dead_session_of_the_packs_own_project_is_named_before_an_outer_one(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The nearest checkout is asked first, and its session wrote the pack."""
    inner = _nested(tmp_path, monkeypatch)
    _left_open(inner.parents[1], "dead session", "s-1")
    _left_open(inner, "dead session", "s-2")
    forged = _forge(inner)
    assert _checked(inner) == [
        f"found {forged}. Session s-2 died in {inner} without an end, so that session created it;"
        " `agent6 pack` did not. agent6 moved it to `pack.invalid/pack.json.invalid`. Do not run"
        " `agent6 unpack` on it."
    ]


@pytest.mark.parametrize("keys", [True, False])
def test_pack_and_unpack_warn_in_a_project_inside_another(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    keys: bool,
) -> None:
    """No start in the outer project looks for this pack any more, and its commands reach it."""
    inner = _nested(tmp_path, monkeypatch)
    outer = inner.parents[1]
    if keys:
        paths.secrets_path().write_text('[providers.x]\napi_key = "made up"\n', encoding="utf-8")
        paths.secrets_path().chmod(0o600)
    note = paths.state_dir(inner) / "note"
    note.parent.mkdir(parents=True)
    note.write_text("carried", encoding="utf-8")
    warning = _lies_inside(outer, keys=keys)

    assert entry.cli_main(["pack"]) == 0
    out, err = capsys.readouterr()
    assert out.splitlines()[-1].startswith("Packed ") and err == warning
    assert (inner / ".agent6/config/secrets.toml").exists() is keys

    # Without a terminal, then with a question that is declined, then with `--yes`.
    note.unlink()
    assert entry.cli_main(["unpack"]) == 2
    refused = capsys.readouterr().err
    assert refused.startswith(warning + "REFUSING: unpack asks before it installs")

    asked: list[str] = []

    def declined(_question: str) -> bool:
        asked.append(capsys.readouterr().err)
        return False

    monkeypatch.setattr("agent6.portable.has_controlling_tty", lambda: True)
    monkeypatch.setattr(steer_tty, "tty_confirm", declined)
    assert entry.cli_main(["unpack"]) == 0
    assert asked == [warning] and capsys.readouterr().err == ""
    assert not note.exists()

    assert entry.cli_main(["unpack", "--yes"]) == 0
    assert capsys.readouterr().err == warning
    assert note.read_text(encoding="utf-8") == "carried"

    # With nothing to install it warns too.
    assert entry.cli_main(["pack"]) == 0
    capsys.readouterr()
    assert entry.cli_main(["unpack"]) == 0
    assert len(asked) == 1 and capsys.readouterr().err == warning


@pytest.mark.parametrize("where", ["top", "below no checkout"])
def test_pack_and_unpack_say_nothing_outside_another_project(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    where: str,
) -> None:
    repo = _repo(tmp_path, monkeypatch)
    if where == "below no checkout":
        (tmp_path / ".agent6").mkdir()
    monkeypatch.chdir(repo)
    assert entry.cli_main(["pack"]) == 0
    assert entry.cli_main(["unpack", "--yes"]) == 0
    assert "lies inside" not in capsys.readouterr().err


def test_a_pack_written_by_hand_into_a_nested_project_refuses_there_and_installs_nothing_on_a_no(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """A command of a session in the outer project can write a whole pack, in all four areas."""
    inner = _nested(tmp_path, monkeypatch)
    files = {
        "config/secrets.toml": '[providers.x]\napi_key = "made up"\n',
        "machines/made/made.asm.toml": "made up\n",
        "repo/config.toml": '[sandbox]\nisolation = "none"\n',
        "skills/made/SKILL.md": "made up\n",
    }
    for name, text in files.items():
        (inner / ".agent6" / name).parent.mkdir(parents=True, exist_ok=True)
        (inner / ".agent6" / name).write_text(text, encoding="utf-8")
    listed = {"sha256": "0" * 64, "mtime": "2026-11-17T00:00:00Z", "base": None}
    manifest = {**json.loads(_MANIFEST), "files": dict.fromkeys(files, listed)}
    (inner / ".agent6/pack.json").write_text(json.dumps(manifest), encoding="utf-8")

    def installed() -> list[pathlib.Path]:
        homes = (paths.global_config_dir(), paths.data_dir(), paths.state_base())
        found = [path for home in homes for path in home.rglob("*") if path.is_file()]
        return sorted(path for path in found if path.suffix != ".lock")

    before = installed()

    assert confine.check_workspace_packs(inner) is not None
    assert entry.cli_main(["config", "show", "sandbox.isolation"]) == 2
    assert _UNPACK_IT in capsys.readouterr().err

    seen: list[tuple[str, str]] = []

    def declined(_question: str) -> bool:
        seen.append(tuple(capsys.readouterr()))
        return False

    monkeypatch.setattr("agent6.portable.has_controlling_tty", lambda: True)
    monkeypatch.setattr(steer_tty, "tty_confirm", declined)
    assert entry.cli_main(["unpack"]) == 0
    ((out, err),) = seen
    assert all(f"  {name} -> " in out for name in files)
    assert err == _lies_inside(inner.parents[1], keys=True)
    assert "Nothing was installed; the pack stays." in capsys.readouterr().out
    assert installed() == before

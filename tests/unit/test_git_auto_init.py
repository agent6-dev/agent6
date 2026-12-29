# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""A start in a directory outside every git repository: `--git-init` and `[git].auto_init`.

Each session is a real `agent6 run`, `plan` or `ask` in this process, answered by a scripted
provider.
"""

from __future__ import annotations

import json
import os
import pathlib
import subprocess
from collections.abc import Mapping, Sequence
from typing import Any

import pytest

from agent6 import host_path, paths
from agent6.app import preflight
from agent6.app import reporter as app_reporter
from agent6.app.session import setup as session_setup
from agent6.config import layer
from agent6.config import model as config_model
from agent6.ui.acp import rpc
from agent6.ui.acp import session as acp_session
from agent6.ui.cli import entry
from agent6.vcs.git import read as git_read
from agent6.vcs.gitoxide import helper
from tests import launch_env
from tests.acp import test_runner as editor

TASK = "Change the notes and make a file."
# The model's turns in a run: change the file that was there, create one, finish.
EDITS: list[launch_env.Reply] = [
    [("apply_edit", {"path": "notes.txt", "old_string": "one\n", "new_string": "two\n"})],
    [
        (
            "apply_edit",
            {"path": "made.py", "kind": "create", "old_string": "", "new_string": "made = 1\n"},
        )
    ],
    [("finish_session", {"summary": "Changed the notes and made a file."})],
]
CREATED = "[agent6] created a git repository in {}: the first commit holds {}\n"
NO_REPOSITORY = "REFUSING: {} is not a git repository.\n"
# The second line of the error for a repository that got no first commit.
WAY_ON = (
    '  Fix: commit there yourself (`git add -- FILE... && git commit -m "initial commit"`), then'
    " start again. Where git refuses that too, its error names what to change first.\n"
)
BACKENDS = [
    "git",
    pytest.param(
        "gitoxide",
        marks=pytest.mark.skipif(
            not helper.HELPER.is_file(), reason="the agent6-gitoxide helper is not built"
        ),
    ),
]


def _git(repo: pathlib.Path, *args: str) -> str:
    return subprocess.run(
        ["git", "-C", str(repo), *args], check=True, capture_output=True, text=True
    ).stdout.strip()


class Folder:
    """A directory with two files, the config beside it and the sessions started in it."""

    def __init__(
        self, root: pathlib.Path, config: pathlib.Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Make the directory where it is missing, write its two files, and enter it."""
        self.root, self.config = root, config
        # The model calls of the last start.
        self.requests = 0
        root.mkdir(parents=True, exist_ok=True)
        (root / "notes.txt").write_text("one\n", encoding="utf-8")
        (root / "app.py").write_text("app = 1\n", encoding="utf-8")
        monkeypatch.chdir(root)

    def configure(
        self,
        url: str,
        git: Mapping[str, object],
        *,
        run_commands: str = "allow",
        sandbox: Mapping[str, object] | None = None,
    ) -> None:
        """Write the config: a provider at the URL, the `[git]` keys and the `[sandbox]` ones."""
        cfg = config_model.Config.model_validate(
            {
                "providers": {"p": {"backend": "openai", "base_url": url}},
                "models": {"default": {"model": "p/m"}},
                "git": dict(git),
                "sandbox": {"isolation": "none", "run_commands": run_commands, **(sandbox or {})},
                "harness": {"verify": {"command": []}},
                "review": {"when": "never"},
            }
        )
        self.config.write_text(layer.materialize(cfg, explicit_leaves=frozenset()))

    def agent6(self, *argv: str) -> int:
        """Run one command of the CLI under the config."""
        return entry.cli_main(["--config", str(self.config), *argv])

    def start(
        self,
        *argv: str,
        replies: Sequence[launch_env.Reply] = EDITS,
        sandbox: Mapping[str, object] | None = None,
        **git: object,
    ) -> int:
        """Start one session on the scripted replies, and return its exit code.

        Args:
            *argv: The command and its arguments.
            replies: A run's turns; a plan and an ask get their one closing reply.
            sandbox: The `[sandbox]` keys of the session's config beside its isolation level.
            **git: The `[git]` keys of the session's config.

        Returns:
            The exit code.
        """
        steps = iter(replies)

        def answer(body: dict[str, Any]) -> launch_env.Reply:
            tools = {tool["function"]["name"] for tool in body.get("tools", ())}
            if "finish_planning" in tools:
                return ("finish_planning", {"summary": "Planned.", "plan_markdown": "1. Do it."})
            return next(steps) if "finish_session" in tools else "The notes say one."

        with launch_env.scripted_provider(reply_for=answer) as (url, calls):
            self.configure(url, git, sandbox=sandbox)
            code = self.agent6(*argv)
        self.requests = len(calls)
        return code

    def run_id(self) -> str:
        """Return the id of the one run started here."""
        (run,) = (paths.state_dir(self.root) / "sessions" / "runs").iterdir()
        return run.name

    def names(self) -> list[str]:
        """Return the names in the directory, sorted."""
        return sorted(entry.name for entry in self.root.iterdir())

    def tree(self) -> list[str]:
        """Return every path below the directory, sorted: a `.git` and its files too."""
        return sorted(str(path.relative_to(self.root)) for path in self.root.rglob("*"))

    def has_commit(self) -> bool:
        """Return whether HEAD names a commit."""
        argv = ["git", "-C", str(self.root), "rev-parse", "--verify", "--quiet", "HEAD"]
        return subprocess.run(argv, check=False, capture_output=True).returncode == 0


@pytest.fixture
def folder(host_tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch) -> Folder:
    """A directory outside every repository, whatever encloses pytest's basetemp."""
    made = Folder(host_tmp_path / "folder", host_tmp_path / "config.toml", monkeypatch)
    assert not git_read.is_git_repo(made.root)
    return made


@pytest.fixture
def home(host_tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch) -> pathlib.Path:
    """A home folder as on a machine with no XDG setting: agent6's config and state are in it.

    Its keys are dummies: agent6's `secrets.toml` and an ssh key.
    """
    made = host_tmp_path / "above" / "home"
    config = made / ".config" / "agent6"
    for key, text in (
        (config / "secrets.toml", '[providers.p]\napi_key = "dummy"\n'),
        (made / ".ssh" / "id_dummy", "a dummy key\n"),
    ):
        key.parent.mkdir(parents=True)
        key.write_text(text, encoding="utf-8")
        key.chmod(0o600)
    monkeypatch.setenv("HOME", str(made))
    monkeypatch.delenv("XDG_CONFIG_HOME")
    monkeypatch.delenv("XDG_STATE_HOME")
    assert paths.private_dirs() == (config, made / ".local" / "state" / "agent6")
    return made


@pytest.fixture
def no_identity(tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A machine whose git names nobody, as a new container: an empty home and no variable."""
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("HOME", str(home))
    for role in ("AUTHOR", "COMMITTER"):
        monkeypatch.delenv(f"GIT_{role}_NAME")
        monkeypatch.delenv(f"GIT_{role}_EMAIL")


def test_the_default_refuses_and_names_the_flag_first(
    folder: Folder, capfd: pytest.CaptureFixture[str]
) -> None:
    """Without the flag and the key the start refuses as before, and nothing is created."""
    assert folder.start("run", TASK) == 2

    refusal = capfd.readouterr().err
    assert refusal.startswith(NO_REPOSITORY.format(folder.root))
    assert refusal.partition("  Fix: ")[2] == (
        "pass --git-init to `agent6 run` or `agent6 plan`, or set [git].auto_init = true\n"
        "       (agent6 then runs `git init` and commits the files here), or\n"
        "       run `agent6 init` (it offers to set up git for you), or\n"
        '       `git init && git add -- FILE... && git commit -m "initial commit"`.\n'
    )
    assert folder.names() == ["app.py", "notes.txt"]


@pytest.mark.parametrize("how", ["flag", "key"])
def test_the_flag_and_the_key_each_create_the_repository(
    folder: Folder, capfd: pytest.CaptureFixture[str], how: str
) -> None:
    """The start says what it created, and the run goes on as in any repository."""
    argv = ("run", "--git-init", TASK) if how == "flag" else ("run", TASK)

    assert folder.start(*argv, auto_init=how == "key") == 0

    assert CREATED.format(folder.root, "2 files") in capfd.readouterr().err
    assert _git(folder.root, "rev-parse", "--is-inside-work-tree") == "true"
    assert _git(folder.root, "show", f"agent6/{folder.run_id()}:made.py") == "made = 1"


@pytest.mark.parametrize("backend", BACKENDS)
def test_the_first_commit_holds_the_files_that_were_there(folder: Folder, backend: str) -> None:
    """One commit of every file, a binary one too, and agent6 writes no ignore file."""
    (folder.root / "data.bin").write_bytes(bytes(range(256)))

    assert folder.start("run", "--git-init", TASK, backend=backend) == 0

    # HEAD stays where the start left it: the run's commits are on its own branch.
    made = _git(folder.root, "log", "--format=%s|%an <%ae>|%cn <%ce>").splitlines()
    assert made == ["initial commit|t <t@t>|t <t@t>"]
    held = _git(folder.root, "ls-tree", "-r", "--name-only", "HEAD").splitlines()
    assert held == ["app.py", "data.bin", "notes.txt"]
    assert _git(folder.root, "show", "HEAD:notes.txt") == "one"
    assert not (folder.root / ".gitignore").exists()


def test_the_folders_own_ignore_rules_decide_what_the_first_commit_leaves_out(
    folder: Folder, capfd: pytest.CaptureFixture[str]
) -> None:
    """The count in the start's line is the count of the files in the commit."""
    (folder.root / ".gitignore").write_text("*.log\n", encoding="utf-8")
    (folder.root / "debug.log").write_text("noise\n", encoding="utf-8")

    assert folder.start("run", "--git-init", TASK) == 0

    assert CREATED.format(folder.root, "3 files") in capfd.readouterr().err
    held = _git(folder.root, "ls-tree", "-r", "--name-only", "HEAD").splitlines()
    assert held == [".gitignore", "app.py", "notes.txt"]


@pytest.mark.parametrize("backend", BACKENDS)
def test_the_first_commit_leaves_out_the_paths_that_hide_paths_names(
    folder: Folder, capfd: pytest.CaptureFixture[str], backend: str
) -> None:
    """A hidden file and a hidden folder were committed, and `git show HEAD:` printed each."""
    hidden = {"hidden.txt": "a dummy secret\n", "private/key.txt": "a dummy key\n"}
    (folder.root / "private").mkdir()
    for name, text in hidden.items():
        (folder.root / name).write_text(text, encoding="utf-8")
    hide = {"hide_paths": [str(folder.root / "hidden.txt"), str(folder.root / "private")]}

    assert folder.start("run", "--git-init", TASK, sandbox=hide, backend=backend) == 0

    # The count in the start's line is the count of the commit.
    assert CREATED.format(folder.root, "2 files") in capfd.readouterr().err
    held = _git(folder.root, "ls-tree", "-r", "--name-only", "HEAD").splitlines()
    assert held == ["app.py", "notes.txt"]
    # The session's commit, which starts from the first one, holds neither.
    session = _git(folder.root, "ls-tree", "-r", "--name-only", f"agent6/{folder.run_id()}")
    assert session.splitlines() == ["app.py", "made.py", "notes.txt"]
    for name, text in hidden.items():
        assert (folder.root / name).read_text(encoding="utf-8") == text
        # No object holds the file's content, under any name.
        blob = _git(folder.root, "hash-object", name)
        stored = ["git", "-C", str(folder.root), "cat-file", "-e", blob]
        assert subprocess.run(stored, check=False, capture_output=True).returncode == 1


@pytest.mark.parametrize("ignore", ["", "!.agent6/\n"], ids=["no-rule", "unignored"])
def test_the_first_commit_leaves_out_agent6s_own_folder(
    folder: Folder, capfd: pytest.CaptureFixture[str], ignore: str
) -> None:
    """`.agent6/plan.md` was committed: the exclude line follows, and loses to `!.agent6/`."""
    plan = folder.root / ".agent6" / "plan.md"
    plan.parent.mkdir()
    plan.write_text("1. Do it.\n", encoding="utf-8")
    if ignore:
        (folder.root / ".gitignore").write_text(ignore, encoding="utf-8")
    kept = [".gitignore", "app.py", "notes.txt"] if ignore else ["app.py", "notes.txt"]

    assert folder.start("run", "--git-init", TASK) == 0

    assert CREATED.format(folder.root, f"{len(kept)} files") in capfd.readouterr().err
    assert _git(folder.root, "ls-tree", "-r", "--name-only", "HEAD").splitlines() == kept
    session = _git(folder.root, "ls-tree", "-r", "--name-only", f"agent6/{folder.run_id()}")
    assert session.splitlines() == sorted([*kept, "made.py"])
    assert plan.read_text(encoding="utf-8") == "1. Do it.\n"


@pytest.mark.parametrize("ignored", [".agent6", "secret.key"])
def test_a_path_left_out_that_git_ignores_too_does_not_fail_the_first_commit(
    folder: Folder, capfd: pytest.CaptureFixture[str], ignored: str
) -> None:
    """The first commit failed where git ignored a path left out and warned on the same add."""
    (folder.root / ".agent6").mkdir()
    (folder.root / ".agent6" / "plan.md").write_text("1. Do it.\n", encoding="utf-8")
    (folder.root / "secret.key").write_text("a dummy key\n", encoding="utf-8")
    (folder.root / ".gitignore").write_text(f"{ignored}\n", encoding="utf-8")
    # A line-ending warning is git's other output on the same `git add`.
    (folder.root / ".gitattributes").write_text("*.txt text\n", encoding="utf-8")
    (folder.root / "crlf.txt").write_bytes(b"one\r\ntwo\r\n")
    hide = {"hide_paths": [str(folder.root / "secret.key")]}

    assert folder.start("run", "--git-init", TASK, sandbox=hide) == 0

    assert CREATED.format(folder.root, "5 files") in capfd.readouterr().err
    held = _git(folder.root, "ls-tree", "-r", "--name-only", "HEAD").splitlines()
    assert held == [".gitattributes", ".gitignore", "app.py", "crlf.txt", "notes.txt"]


def test_an_edit_of_a_file_that_was_there_shows_in_the_sessions_diff(
    folder: Folder, capfd: pytest.CaptureFixture[str]
) -> None:
    """A run commits no file that was untracked at its start: `git init` alone hid the edit."""
    assert folder.start("run", "--git-init", TASK) == 0
    session = folder.run_id()
    capfd.readouterr()

    assert folder.agent6("sessions", "diff", session) == 0
    diff = capfd.readouterr().out
    assert "-one\n+two\n" in diff and "+made = 1\n" in diff
    assert folder.agent6("sessions", "diff", session, "--stat") == 0
    stat = capfd.readouterr().out
    assert "made.py" in stat and "notes.txt" in stat and "2 files changed" in stat


def test_a_folder_inside_a_repository_is_left_alone(
    host_tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capfd: pytest.CaptureFixture[str]
) -> None:
    """A subdirectory is in its repository: the start refuses, and no second one is made."""
    outer = host_tmp_path / "outer"
    outer.mkdir()
    _git(outer, "init", "-q", "-b", "main")
    (outer / "top.txt").write_text("top\n", encoding="utf-8")
    _git(outer, "add", "top.txt")
    _git(outer, "commit", "-qm", "seed")
    inner = Folder(outer / "inner", host_tmp_path / "config.toml", monkeypatch)
    finish = [("finish_session", {"summary": "Nothing to do."})]

    assert inner.start("run", "--git-init", TASK, replies=[finish], auto_init=True) == 2

    err = capfd.readouterr().err
    assert f"this is a subdirectory of {outer.resolve()}. Run it from there." in err
    assert "created a git repository" not in err
    assert inner.names() == ["app.py", "notes.txt"]
    assert _git(outer, "log", "--format=%s", "--all").splitlines() == ["seed"]
    assert _git(outer, "status", "--porcelain").splitlines() == ["?? inner/"]


def test_a_start_under_a_git_that_git_cannot_read_creates_no_repository(
    host_tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capfd: pytest.CaptureFixture[str]
) -> None:
    """No work tree is read there, so a second repository was made inside the first."""
    unread = host_tmp_path / "outer" / ".git"
    unread.mkdir(parents=True)
    inner = Folder(unread.parent / "inner", host_tmp_path / "config.toml", monkeypatch)
    assert not git_read.is_git_repo(inner.root)

    assert inner.start("run", "--git-init", TASK, auto_init=True) == 2

    refusal = capfd.readouterr().err
    assert refusal.startswith(NO_REPOSITORY.format(inner.root))
    assert refusal.partition("  Fix: ")[2] == (
        "run `agent6 init` (it offers to set up git for you), or\n"
        '       `git init && git add -- FILE... && git commit -m "initial commit"`.\n'
        f"  --git-init and [git].auto_init create no repository here: {unread} exists.\n"
    )
    # A resumed parked start reaches the creation without the wall.
    said: list[str] = []
    reporter = app_reporter.Reporter(out=said.append, err=said.append)
    preflight.create_git_repo(
        inner.root, config_model.Config(), checks=lambda: said.append("checked"), reporter=reporter
    )
    assert (said, inner.names()) == ([], ["app.py", "notes.txt"])


def test_the_wall_reads_the_key_only_where_no_repository_is(tmp_path: pathlib.Path) -> None:
    """A start in a repository would load its config a second time to answer the wall."""
    _git(tmp_path, "init", "-q")

    def unasked() -> bool:
        raise AssertionError("the wall read the key in a repository")

    assert preflight.git_repo_refusal(tmp_path, auto_init=unasked) is None


def test_a_broken_worktree_pointer_still_refuses(
    folder: Folder, capfd: pytest.CaptureFixture[str]
) -> None:
    """A `.git` file that names no git dir refuses as before, with the flag and the key on."""
    pointer = folder.root / ".git"
    pointer.write_text("gitdir: /nonexistent/worktrees/gone\n", encoding="utf-8")

    assert folder.start("run", "--git-init", TASK, auto_init=True) == 2

    said = capfd.readouterr().err
    assert f"REFUSING: {pointer} is not a valid linked worktree pointer" in said
    assert "created a git repository" not in said
    assert pointer.read_text(encoding="utf-8") == "gitdir: /nonexistent/worktrees/gone\n"


def test_an_empty_folder_gets_the_repository_and_no_commit(
    folder: Folder, capfd: pytest.CaptureFixture[str]
) -> None:
    """`git add -A` adds nothing there, and git refuses a commit of nothing."""
    for name in folder.names():
        (folder.root / name).unlink()
    make = [EDITS[1], EDITS[2]]

    assert folder.start("run", "--git-init", TASK, replies=make) == 0

    line = "[agent6] created a git repository in {} with no commit: `git add -A` added no file\n"
    assert line.format(folder.root) in capfd.readouterr().err
    assert not folder.has_commit()
    assert _git(folder.root, "show", f"agent6/{folder.run_id()}:made.py") == "made = 1"


@pytest.mark.usefixtures("no_identity")
def test_the_first_commit_carries_the_configured_identity_where_git_names_nobody(
    folder: Folder,
) -> None:
    """`[git.commit]` is the only identity in a new container, and the run's commits carry it."""
    commit = {"name": "Op", "email": "op@example.com"}

    assert folder.start("run", "--git-init", TASK, commit=commit) == 0

    made = _git(folder.root, "log", "--format=%s|%an <%ae>|%cn <%ce>").splitlines()
    assert made == ["initial commit|Op <op@example.com>|Op <op@example.com>"]


@pytest.mark.usefixtures("no_identity")
def test_a_machine_with_no_identity_still_gets_the_first_commit(
    folder: Folder, capfd: pytest.CaptureFixture[str]
) -> None:
    """A commit with no author fails in git; the run's own identity check then refuses."""
    assert folder.start("run", "--git-init", TASK) == 2

    made = _git(folder.root, "log", "--format=%s|%an <%ae>|%cn <%ce>").splitlines()
    assert made == ["initial commit|agent6 <agent6@localhost>|agent6 <agent6@localhost>"]
    said = capfd.readouterr().err
    assert CREATED.format(folder.root, "2 files") in said
    assert "ERROR: Git identity not configured: missing user.name and user.email." in said
    assert not (paths.state_dir(folder.root) / "sessions" / "runs").exists()


def test_the_new_repositorys_path_entries_leave_agent6s_own_path(
    folder: Folder, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Outside a repository the wall drops no entry, so the drop follows `git init`."""
    inside = folder.root / "bin"
    inside.mkdir()
    monkeypatch.setenv("PATH", f"{inside}{os.pathsep}{os.environ['PATH']}")
    assert preflight.git_repo_refusal(folder.root, auto_init=lambda: True) is None
    assert str(inside) in os.environ["PATH"].split(os.pathsep)
    said: list[str] = []
    reporter = app_reporter.Reporter(out=said.append, err=said.append)

    preflight.create_git_repo(
        folder.root, config_model.Config(), checks=lambda: None, reporter=reporter
    )

    assert said == [CREATED.format(folder.root, "2 files").rstrip("\n")]
    assert str(inside) not in os.environ["PATH"].split(os.pathsep)
    assert host_path.skipped_entries() == [str(inside)]


@pytest.mark.skipif(os.geteuid() == 0, reason="root reads a file whatever its mode")
def test_a_first_commit_that_git_cannot_make_is_reported_with_the_way_on(
    folder: Folder, capfd: pytest.CaptureFixture[str]
) -> None:
    """The repository stays, without a commit, and the start says so with git's own error."""
    (folder.root / "notes.txt").chmod(0)

    assert folder.start("run", "--git-init", TASK) == 2

    said = capfd.readouterr().err
    failed = f"ERROR: created a git repository in {folder.root}, but not its first commit: git add"
    assert failed in said and "notes.txt" in said
    assert WAY_ON in said
    assert (folder.root / ".git").is_dir() and not folder.has_commit()
    assert not (paths.state_dir(folder.root) / "sessions" / "runs").exists()


def test_the_way_on_from_a_failed_first_commit_works_where_git_refuses_the_operator_too(
    folder: Folder, capfd: pytest.CaptureFixture[str]
) -> None:
    """A nested repository with no commit: the printed commands failed, with no word on why."""
    nested = folder.root / "n0"
    nested.mkdir()
    _git(nested, "init", "-q")

    assert folder.start("run", "--git-init", TASK) == 2

    said = capfd.readouterr().err
    assert "error: 'n0/' does not have a commit checked out" in said and WAY_ON in said
    files = ["app.py", "n0", "notes.txt"]
    add = ["git", "-C", str(folder.root), "add", "--", *files]
    refused = subprocess.run(add, check=False, capture_output=True, text=True)
    assert refused.returncode != 0 and "'n0/' does not have a commit checked out" in refused.stderr
    # What git's error names is changed, and the printed commands and the next start pass.
    _git(nested, "commit", "-q", "--allow-empty", "-m", "first")
    _git(folder.root, "add", "--", *files)
    _git(folder.root, "commit", "-qm", "initial commit")
    assert folder.start("run", TASK) == 0
    assert _git(folder.root, "show", f"agent6/{folder.run_id()}:made.py") == "made = 1"


def test_a_first_commit_that_git_made_before_it_failed_is_not_reported_as_missing(
    folder: Folder, capfd: pytest.CaptureFixture[str]
) -> None:
    """A `.gitmodules` value that git refuses once the commit is made: the start said no commit."""
    nested = folder.root / "x"
    nested.mkdir()
    (nested / "sub.txt").write_text("sub\n", encoding="utf-8")
    _git(nested, "init", "-q")
    _git(nested, "add", "-A")
    _git(nested, "commit", "-qm", "sub")
    modules = '[submodule "x"]\n\tpath = x\n\turl = ./x\n\tupdate = !true\n'
    (folder.root / ".gitmodules").write_text(modules, encoding="utf-8")

    assert folder.start("run", "--git-init", TASK) == 0

    said = capfd.readouterr().err
    warned = f"[agent6] WARNING: git made the first commit in {folder.root} and then reported: git"
    assert warned in said and "fatal: invalid value for 'submodule.x.update'" in said
    assert "but not its first commit" not in said
    assert CREATED.format(folder.root, "4 files") in said
    assert _git(folder.root, "log", "--format=%s").splitlines() == ["initial commit"]
    assert _git(folder.root, "show", f"agent6/{folder.run_id()}:made.py") == "made = 1"


@pytest.mark.skipif(os.geteuid() == 0, reason="root writes a directory whatever its mode")
def test_a_folder_git_cannot_write_gets_no_repository(
    folder: Folder, capfd: pytest.CaptureFixture[str]
) -> None:
    """`git init` fails first, so nothing is there to commit into."""
    folder.root.chmod(0o555)
    try:
        assert folder.start("run", "--git-init", TASK) == 2
    finally:
        folder.root.chmod(0o755)

    said = capfd.readouterr().err
    failed = f"ERROR: could not create a git repository in {folder.root}: git init failed: "
    # The start ends there: a second error would be a later check's, of a folder with no `.git`.
    assert failed in said and said.count("ERROR: ") == 1
    assert folder.names() == ["app.py", "notes.txt"]


def test_a_plan_takes_the_flag(folder: Folder, capfd: pytest.CaptureFixture[str]) -> None:
    """A plan needs a repository as a run does."""
    assert folder.start("plan", "--git-init", "--no-commands", "Plan the change.") == 0

    assert CREATED.format(folder.root, "2 files") in capfd.readouterr().err
    assert _git(folder.root, "log", "--format=%s").splitlines() == ["initial commit"]


def test_a_start_refused_for_a_reason_that_needs_no_repository_creates_none(
    folder: Folder, capfd: pytest.CaptureFixture[str]
) -> None:
    """A plan nobody can answer was refused with the repository and its commit already made."""
    assert folder.start("plan", "--git-init", "Plan the change.") == 2

    said = capfd.readouterr().err
    assert said.startswith("REFUSING: sandbox.run_commands = 'ask' needs someone to answer")
    assert folder.names() == ["app.py", "notes.txt"]


@pytest.mark.parametrize("how", ["flag", "key", "worktree"])
@pytest.mark.parametrize("place", [".", "..", ".config/agent6"], ids=["home", "above", "config"])
def test_a_start_at_agent6s_own_folders_is_refused_before_a_repository_is_created(
    home: pathlib.Path,
    host_tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    capfd: pytest.CaptureFixture[str],
    place: str,
    how: str,
) -> None:
    """The first commit held agent6's keys there, and `--worktree` gave its commands a copy."""
    started = Folder((home / place).resolve(), host_tmp_path / "config.toml", monkeypatch)
    held = started.tree()
    assert any(path.endswith("secrets.toml") for path in held)
    argv = {
        "flag": ("run", "--git-init", TASK),
        "key": ("run", TASK),
        "worktree": ("run", "--git-init", "--worktree", TASK),
    }[how]

    assert started.start(*argv, auto_init=how == "key") == 2

    said = capfd.readouterr().err
    assert said.startswith("REFUSING: ") and "private directory" in said
    assert "created a git repository" not in said
    # No `.git`, so no commit; and no worktree that holds a copy.
    assert started.tree() == held
    assert not paths.worktree_base("auto").exists()
    assert started.requests == 0


@pytest.mark.parametrize(
    ("argv", "sandbox", "refusal"),
    [
        pytest.param(
            (),
            {"network": "listed"},
            "sandbox.network = 'listed' requires sandbox.isolation = 'full'",
            id="network",
        ),
        pytest.param(
            ("--worktree",),
            {"network": "listed"},
            "sandbox.network = 'listed' requires sandbox.isolation = 'full'",
            id="network-worktree",
        ),
        pytest.param(
            ("--max-tokens-fallback", "0"),
            {},
            "[budget].max_tokens_fallback is 0 (unmetered calls refused)",
            id="budget",
        ),
        pytest.param(
            ("--session-id", "taken"),
            {},
            "--session-id 'taken' already names a session under asks/",
            id="session-id",
        ),
    ],
)
def test_a_start_refused_after_the_isolation_level_creates_no_repository(
    folder: Folder,
    capfd: pytest.CaptureFixture[str],
    argv: tuple[str, ...],
    sandbox: dict[str, object],
    refusal: str,
) -> None:
    """Each of these was refused with the repository and its commit already made."""
    if "--session-id" in argv:
        # An ask needs no repository, so a folder without one can hold its session.
        (paths.state_dir(folder.root) / "sessions" / "asks" / argv[1]).mkdir(parents=True)

    assert folder.start("run", "--git-init", *argv, TASK, sandbox=sandbox) == 2

    said = capfd.readouterr().err
    assert said.startswith(f"REFUSING: {refusal}")
    assert said.count("REFUSING: ") == 1 and "created a git repository" not in said
    assert folder.names() == ["app.py", "notes.txt"]


def test_the_checks_before_the_repository_write_no_note_twice(
    folder: Folder, capfd: pytest.CaptureFixture[str]
) -> None:
    """The budget is judged before `git init` and again with the level: its note is said once."""
    assert folder.start("run", "--git-init", TASK) == 0

    said = capfd.readouterr().err
    assert said.count("'p/m' (default) has no price data.") == 1
    assert said.count("[agent6] WARNING: running UNSANDBOXED") == 1


def test_a_plain_folder_still_starts_in_a_worktree_of_its_new_repository(
    folder: Folder, capfd: pytest.CaptureFixture[str]
) -> None:
    """The folder is judged before `git init`, and the worktree where it always was."""
    assert folder.start("run", "--git-init", "--worktree", TASK) == 0

    said = capfd.readouterr().err
    assert CREATED.format(folder.root, "2 files") in said
    (worktree,) = paths.worktree_base("auto").glob("*/*")
    assert f"[agent6] working in the worktree {worktree} (at " in said
    assert (worktree / "made.py").read_text(encoding="utf-8") == "made = 1\n"
    # The folder itself gets the repository and keeps its files as they were.
    assert _git(folder.root, "log", "--format=%s").splitlines() == ["initial commit"]
    assert folder.names() == [".git", "app.py", "notes.txt"]
    assert (folder.root / "notes.txt").read_text(encoding="utf-8") == "one\n"


def test_an_ask_creates_no_repository(folder: Folder, capfd: pytest.CaptureFixture[str]) -> None:
    """An ask works anywhere, so the key gives it nothing to create."""
    assert folder.start("ask", "--no-commands", "What do the notes say?", auto_init=True) == 0

    assert "The notes say one." in capfd.readouterr().out
    assert folder.names() == ["app.py", "notes.txt"]


def test_the_flag_sets_the_key_for_one_start_and_names_its_source(folder: Folder) -> None:
    """The flag and the key meet in the session's config, which the start reads."""
    folder.configure("http://127.0.0.1:9/v1", {})
    load = session_setup.load_session_config

    flagged = load(folder.root, (folder.config,), mode="run", git_init=True)
    plain = load(folder.root, (folder.config,), mode="run")

    assert (flagged.config.git.auto_init, flagged.applied_sources["git.auto_init"]) == (
        True,
        "flag",
    )
    assert (plain.config.git.auto_init, "git.auto_init" in plain.applied_sources) == (False, False)


def test_an_editors_session_opens_in_the_folder_and_its_first_prompt_creates_the_repository(
    folder: Folder,
) -> None:
    """Opening a session creates nothing; the prompt's run does, and the editor reads the line."""
    heard: list[dict[str, Any]] = []
    with launch_env.scripted_provider(EDITS) as (url, _calls):
        # The editor is asked before an unconfined run that approves its own commands.
        folder.configure(url, {"auto_init": True}, run_commands="auto")
        wire = editor._Wire(config_paths=(folder.config,))
        try:
            session = wire.new_session(folder.root)
            wire.send(id=9, method="session/options", params={"cwd": str(folder.root)})
            assert "result" in wire.recv()
            assert folder.names() == ["app.py", "notes.txt"]
            wire.prompt(session, TASK)
            while (message := wire.recv(timeout=60)).get("id") != 3:
                heard.append(message)
        finally:
            wire.close()

    assert message["result"]["stopReason"] == "end_turn"
    line = CREATED.format(folder.root, "2 files").removeprefix("[agent6] ").rstrip("\n")
    assert line in json.dumps(heard)
    assert _git(folder.root, "log", "--format=%s").splitlines() == ["initial commit"]


def test_an_editor_resumes_no_run_in_a_folder_without_a_repository(folder: Folder) -> None:
    """A recorded run's commits are in the repository that is gone: the key creates no other."""
    folder.configure("http://127.0.0.1:9/v1", {"auto_init": True})
    sessions = acp_session.Sessions(
        run=lambda _session, _text: "end_turn",
        state_dir_for=paths.state_dir,
        config_paths=(folder.config,),
    )

    with pytest.raises(rpc.RpcError) as refused:
        sessions.resume(
            {"sessionId": "run-AAAAAA", "cwd": str(folder.root)}, notify=lambda _id, _update: None
        )

    assert refused.value.message.startswith(
        NO_REPOSITORY.format(folder.root).removeprefix("REFUSING: ")
    )
    assert folder.names() == ["app.py", "notes.txt"]

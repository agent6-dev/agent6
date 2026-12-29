# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""Shared pytest fixtures."""

from __future__ import annotations

import contextlib
import ctypes
import fcntl
import gc
import importlib
import os
import pathlib
import shutil
import tempfile
import termios
import warnings
from collections.abc import Callable, Generator, Iterator, Sequence
from typing import Any

import pytest
import tree_sitter_language_pack
from xdist import workermanage

from agent6 import host_path, kinds
from agent6.app import reporter as app_reporter
from agent6.app import sandbox_paths
from agent6.app.session import runtime as session_runtime
from agent6.app.session import setup as session_setup
from agent6.config import model as config_model
from agent6.sandbox import jail_sweep, ripgrep, tool_paths
from agent6.sessions import lock
from agent6.tools import dispatch, git_jail
from agent6.vcs.git import policy as git_policy
from tests.browser_env import require_browser
from tests.collector_env import require_collector
from tests.jail_env import require_userns_jail

# Resolved once, with the operator's own environment: the grammars already downloaded.
_GRAMMAR_CACHE = str(pathlib.Path(tree_sitter_language_pack.Pack.default().cache_dir()).absolute())

_XDG_HOMES = ("XDG_STATE_HOME", "XDG_CONFIG_HOME", "XDG_CACHE_HOME", "XDG_DATA_HOME")
# `git bisect run`, `git rebase --exec` and hooks export these; a test's git would act on that repo.
_GIT_REDIRECTS = (
    "GIT_ALTERNATE_OBJECT_DIRECTORIES",
    "GIT_COMMON_DIR",
    "GIT_DIR",
    "GIT_INDEX_FILE",
    "GIT_NAMESPACE",
    "GIT_OBJECT_DIRECTORY",
    "GIT_PREFIX",
    "GIT_WORK_TREE",
)
_SESSION_HOMES = pytest.StashKey[pathlib.Path]()
_SESSION_GRAMMAR_CACHE = pytest.StashKey[str]()


def pytest_configure(config: pytest.Config) -> None:
    """Run the whole session on throwaway XDG homes, under the per-test ones, and no caller repo.

    A thread that outlives its test runs after the per-test environment is restored; it
    lands here, never in the operator's config or state. The git variables that point at
    another repository go before any fixture runs git.
    """
    for name in _GIT_REDIRECTS:
        os.environ.pop(name, None)
    config.stash[_SESSION_GRAMMAR_CACHE] = getattr(config, "workerinput", {}).get(
        "grammar_cache", _GRAMMAR_CACHE
    )
    # Without one of its flags, tach's plugin still works out per test what `--tach` would skip.
    if not any(config.getoption(flag, None) for flag in ("tach", "tach_base", "tach_head")):
        config.pluginmanager.set_blocked("tach")
    base = pathlib.Path(tempfile.mkdtemp(prefix="agent6-test-session-"))
    config.stash[_SESSION_HOMES] = base
    for name in _XDG_HOMES:
        home = base / name.lower()
        home.mkdir()
        os.environ[name] = str(home)
        if name == "XDG_CACHE_HOME":
            _link_grammars(home, config.stash[_SESSION_GRAMMAR_CACHE])


def _link_grammars(cache_home: pathlib.Path, grammar_cache: str) -> None:
    """Link the original grammars into a throwaway cache home.

    The pack finds its grammars under `XDG_CACHE_HOME` on every load.
    """
    # The cache is tree-sitter-language-pack/<version>/libs.
    grammars = pathlib.Path(grammar_cache).parents[1]
    grammars.mkdir(parents=True, exist_ok=True)
    (cache_home / grammars.name).symlink_to(grammars)


def pytest_configure_node(node: workermanage.WorkerController) -> None:
    """Pass the original grammar cache to workers before their XDG homes are isolated."""
    node.workerinput["grammar_cache"] = node.config.stash[_SESSION_GRAMMAR_CACHE]


@pytest.hookimpl(wrapper=True)
def pytest_report_to_serializable() -> Generator[None, object, object]:
    """Let a worker send a failure whose message is not UTF-8.

    execnet refuses a lone surrogate: the run then ends without the failure, and can pass.
    """
    return _escape_surrogates((yield))


@pytest.hookimpl(tryfirst=True)
def pytest_warning_recorded(warning_message: warnings.WarningMessage) -> None:
    """Let a worker send a warning whose text is not UTF-8: a refused one ends the whole run."""
    text = str(warning_message.message)
    escaped = _escape_surrogates(text)
    if escaped != text:
        warning_message.message = str(escaped)


def _escape_surrogates(value: object) -> object:
    """Return a report's or a warning's data with each lone surrogate written as an escape."""
    match value:
        case str():
            return value.encode("utf-8", "backslashreplace").decode("utf-8")
        case dict():
            return {_escape_surrogates(k): _escape_surrogates(v) for k, v in value.items()}
        case list():
            return [_escape_surrogates(item) for item in value]
        case tuple():
            return tuple(_escape_surrogates(item) for item in value)
        case _:
            return value


def pytest_sessionstart(session: pytest.Session) -> None:
    """Detach the session from its controlling terminal.

    A test that reaches a `/dev/tty` prompt (`sessions remove` without `--yes`) then gets the
    headless path instead of waiting on the developer's keyboard. A pty test forks its own
    session leader, which takes the pty as its terminal unaffected.
    """
    detach_controlling_tty()


def detach_controlling_tty() -> None:
    """Drop the controlling terminal, unless this process leads the session that holds it.

    `TIOCNOTTY` from a session leader hangs up the terminal's foreground group, the leader
    included, so a pytest started as its own session leader on a pty keeps its terminal.
    """
    if os.getsid(0) == os.getpid():
        return
    with contextlib.suppress(OSError):
        fd = os.open("/dev/tty", os.O_RDWR | os.O_NOCTTY)
        try:
            fcntl.ioctl(fd, termios.TIOCNOTTY)
        finally:
            os.close(fd)


def pytest_unconfigure(config: pytest.Config) -> None:
    """Remove the session's throwaway homes."""
    shutil.rmtree(config.stash.get(_SESSION_HOMES, pathlib.Path(os.devnull)), ignore_errors=True)


@pytest.hookimpl(wrapper=True)
def pytest_collection(session: pytest.Session) -> Generator[None, object, object]:
    """Collect with the garbage collector off, then keep the collected tests out of its walks.

    A walk of the whole suite's tests takes half a second and frees nothing.
    """
    gc.disable()
    try:
        _import_share(session.config)
        return (yield)
    finally:
        gc.freeze()
        gc.set_threshold(20_000)
        gc.enable()


def _import_share(config: pytest.Config) -> None:
    """Import this worker's share of a whole run's test files before it collects them all.

    An import saves the bytecode: each worker compiles a share and loads the others'.
    """
    worker = getattr(config, "workerinput", None)
    if worker is None or config.args != config.getini("testpaths"):
        return
    tests = pathlib.Path(__file__).parent
    files = sorted(tests.rglob("test_*.py"))
    for path in files[int(worker["workerid"].removeprefix("gw")) :: worker["workercount"]]:
        name = ".".join(path.relative_to(tests.parent).with_suffix("").parts)
        # The collection imports a file that fails here once more, and reports it.
        with contextlib.suppress(Exception):
            importlib.import_module(name)


def pytest_runtest_setup(item: pytest.Item) -> None:
    """Skip capability-marked tests with the environment's actual reason."""
    if item.get_closest_marker("needs_namespaces") is not None:
        require_userns_jail()
    if item.get_closest_marker("browser") is not None:
        require_browser()
    if marker := item.get_closest_marker("collector"):
        require_collector(marker.kwargs.get("binary", "otelcol-contrib"))
    needs_dev_tty = item.get_closest_marker("needs_dev_tty") is not None
    if needs_dev_tty or item.get_closest_marker("needs_pty") is not None:
        try:
            master, slave = os.openpty()
        except OSError as exc:
            pytest.skip(f"PTY unavailable: {exc}")
        else:
            os.close(master)
            os.close(slave)
    if needs_dev_tty and not pathlib.Path("/dev/tty").exists():
        pytest.skip("no /dev/tty node here: a prompt on the controlling terminal cannot run")
    if marker := item.get_closest_marker("needs_grammar"):
        language = marker.kwargs["language"]
        cache = item.config.stash[_SESSION_GRAMMAR_CACHE]
        if language not in tree_sitter_language_pack.Pack.default().downloaded_languages():
            pytest.skip(f"tree-sitter grammar {language!r} is not cached at {cache}")


@pytest.fixture(autouse=True)
def _hermetic_git(
    monkeypatch: pytest.MonkeyPatch, tmp_path_factory: pytest.TempPathFactory
) -> None:
    """Pin a suite-owned Git identity and blank the system and global git config.

    The tests' own git calls read the fixture's global config; agent6's git passes only the
    author and committer variables through, so the identity rides those too. HOME stays the
    operator's: rustup and the home rows of `check sandbox` read it. Maintenance is off: a test
    process that became a subreaper keeps each detached maintenance run as a zombie.
    """
    cfg = tmp_path_factory.mktemp("git-identity") / "gitconfig"
    cfg.write_text(
        "[user]\n\tname = t\n\temail = t@t\n[maintenance]\n\tauto = false\n", encoding="utf-8"
    )
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", str(cfg))
    monkeypatch.setenv("GIT_CONFIG_SYSTEM", os.devnull)
    for role in ("AUTHOR", "COMMITTER"):
        monkeypatch.setenv(f"GIT_{role}_NAME", "t")
        monkeypatch.setenv(f"GIT_{role}_EMAIL", "t@t")


@pytest.fixture(autouse=True)
def _fresh_git_policy(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """Start each test under the default git policy, with nothing deferred and no git jail open.

    `main` defers its config's `git.backend` and a run sets the whole policy; in one process
    the next test would otherwise run its git under them, built from the last test's directory.
    """
    monkeypatch.setattr(git_policy, "_process", {"policy": git_policy.GitPolicy()})
    monkeypatch.setattr(git_policy, "_deferred", {})
    yield
    git_jail.close_all()


@pytest.fixture(autouse=True)
def _fresh_warnings() -> None:
    """Start each test with no warning given: `main` alone keeps what `cli_main` clears."""
    app_reporter.STDIO_REPORTER.warned.clear()


@pytest.fixture(autouse=True)
def _no_subreaper() -> None:
    """Start each test in a process that is no subreaper.

    One `partial` launch in this process makes it one for life. A later test's orphans would
    then land here, where nothing reaps them, and a zombie keeps its process group.
    """
    if jail_sweep.subreaper.is_set():
        libc = ctypes.CDLL(None, use_errno=True)
        done = libc.prctl(jail_sweep.PR_SET_CHILD_SUBREAPER, 0, 0, 0, 0)
        assert done == 0, os.strerror(ctypes.get_errno())
        jail_sweep.subreaper.clear()


@pytest.fixture(autouse=True)
def _own_path(monkeypatch: pytest.MonkeyPatch) -> None:
    """Give each test its own PATH: `main` and the workspace wall drop entries from it."""
    if (path := os.environ.get("PATH")) is not None:
        monkeypatch.setenv("PATH", path)
    monkeypatch.delenv(host_path.SKIPPED_ENV, raising=False)
    monkeypatch.delenv(host_path.OPERATOR_PATH_ENV, raising=False)
    monkeypatch.setattr(host_path, "_start", {})


@pytest.fixture
def jail_bin(
    monkeypatch: pytest.MonkeyPatch, tmp_path_factory: pytest.TempPathFactory
) -> pathlib.Path:
    """Pin the commands' PATH to one directory holding every runner verify inference names.

    Inference passes over a command whose runner that PATH lacks, so a test asserting an
    inferred gate pins the PATH here; unlinking a runner makes it missing. `partial` would
    leave the directory out, so the lookup of its commands' programs is pinned too.
    """
    bindir = tmp_path_factory.mktemp("jail-bin")
    for name in ("cargo", "go", "make", "node", "npm", "pytest", "python3", "sh"):
        runner = bindir / name
        runner.write_text("#!/bin/sh\n", encoding="utf-8")
        runner.chmod(0o755)

    def _lookup(
        _cfg: config_model.Config, root: pathlib.Path, *_args: object, **_kwargs: object
    ) -> sandbox_paths.ProgramLookup:
        return sandbox_paths.ProgramLookup(root, str(bindir), (), lambda _path: None)

    monkeypatch.setattr(tool_paths, "jail_search_path", lambda: str(bindir))
    monkeypatch.setattr(sandbox_paths, "program_lookup", _lookup)
    return bindir


@pytest.fixture
def ripgrep_dir(
    monkeypatch: pytest.MonkeyPatch, tmp_path_factory: pytest.TempPathFactory
) -> pathlib.Path:
    """Put an empty folder in place of the one a wheel bundles `rg` in.

    A checkout has no bundle and an installed wheel has one: a test of exact PATH entries,
    mounts or program rows asks for this folder, and writes `rg` there to have a bundle.
    Every other test sees the install's own: on a wheel it can be the only `rg`.
    """
    folder = tmp_path_factory.mktemp("ripgrep")
    monkeypatch.setattr(ripgrep, "DIR", folder)
    return folder


@pytest.fixture
def linked_worktrees(monkeypatch: pytest.MonkeyPatch) -> None:
    """Make every session worktree a linked one, whatever `[git.worktree].kind` says.

    For the tests that pin the linked kind's own facts (the recorded git dir, `git worktree
    list`, refs written by hand in the worktree): a module asks for it with `pytestmark`.
    """
    from agent6.app import fork_worktrees

    make = fork_worktrees.add_session_worktree

    def linked(
        repo: pathlib.Path,
        path: pathlib.Path,
        sha: str,
        _kind: str,
        *,
        refs: Sequence[tuple[str, str]] = (),
        base: str | None = None,
        copy_objects: bool = True,
    ) -> fork_worktrees.Checkout:
        return make(repo, path, sha, "linked", refs=refs, base=base, copy_objects=copy_objects)

    monkeypatch.setattr(fork_worktrees, "add_session_worktree", linked)


@pytest.fixture(autouse=True)
def _release_workspace_leases() -> Iterator[None]:
    """Drop the workspace leases a test's run, exec or machine held; a real process exits."""
    yield
    lock.release_workspaces()


@pytest.fixture(autouse=True)
def _allow_this_checkout(monkeypatch: pytest.MonkeyPatch) -> None:
    """Let a test use this checkout as its workspace: the suite runs agent6 from inside it."""
    monkeypatch.setenv("AGENT6_ALLOW_WORKSPACE_INSTALL", "1")


@pytest.fixture(autouse=True)
def _isolate_state(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path_factory: pytest.TempPathFactory,
    pytestconfig: pytest.Config,
) -> None:
    """Point agent6's per-repo state base and global config at throwaway dirs.

    Run state and the per-repo config live under ``$XDG_STATE_HOME/agent6``; isolating that
    base keeps tests off the real ``~/.local/state``, and an empty ``$XDG_CONFIG_HOME/agent6``
    keeps operator config and secrets out. The cache and data homes are isolated too: a
    developer's model-price cache or installed skills would otherwise reach a test. A test
    that needs a price or a skill seeds its own dir, and may override any of these itself.
    The cache home keeps the session's grammars.
    """
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path_factory.mktemp("agent6-state")))
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path_factory.mktemp("agent6-config")))
    cache = tmp_path_factory.mktemp("agent6-cache")
    _link_grammars(cache, pytestconfig.stash[_SESSION_GRAMMAR_CACHE])
    monkeypatch.setenv("XDG_CACHE_HOME", str(cache))
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path_factory.mktemp("agent6-data")))


@pytest.fixture
def host_tmp_path() -> Iterator[pathlib.Path]:
    """Provide private storage under the host's /tmp, independent of basetemp and TMPDIR."""
    with tempfile.TemporaryDirectory(prefix="agent6-host-tmp-", dir="/tmp") as directory:
        yield pathlib.Path(directory).resolve()


@pytest.fixture
def short_repo() -> Iterator[pathlib.Path]:
    """Provide a repository path short enough for a reversible repository ID."""
    with tempfile.TemporaryDirectory(prefix="repo-") as directory:
        repo = pathlib.Path(directory).resolve()
        assert len(str(repo).encode()) < 100
        yield repo


@pytest.fixture
def tool_context(tmp_path: pathlib.Path) -> dispatch.ToolContext:
    """Provide a bare dispatcher's context for a direct tool call."""
    return dispatch.ToolDispatcher(root=tmp_path, config=config_model.Config()).tool_context()


@pytest.fixture
def build_dispatcher() -> Iterator[Callable[..., dispatch.ToolDispatcher]]:
    """Build dispatchers over a prepared local command session; teardown closes them all.

    `root`, `config` and `isolation` (default `none`) prepare the session; every other keyword
    argument goes to `ToolDispatcher`. agent6's git runs under the config's policy, as in a run.
    """
    built: list[dispatch.ToolDispatcher] = []

    def build(
        *,
        root: pathlib.Path,
        config: config_model.Config,
        isolation: kinds.IsolationLevel = "none",
        **kwargs: Any,
    ) -> dispatch.ToolDispatcher:
        session_setup.apply_git_ops_policy(config)
        access = session_runtime.prepare_local_execution(config, root, isolation)
        try:
            dispatcher = dispatch.ToolDispatcher(
                root=root, config=config, isolation=isolation, command_access=access, **kwargs
            )
        except BaseException:
            access.close()
            raise
        built.append(dispatcher)
        return dispatcher

    yield build
    for dispatcher in built:
        dispatcher.close()

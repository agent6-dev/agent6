# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""The seam between agent6's git operations and `git.backend`, pinned without a helper.

A public function of `agent6.vcs` that starts git is marked `@backend.routed`. Under
`git.backend = "gitoxide"` a routed call runs its twin in `agent6.vcs.gitoxide`, and
`git_policy.git()` refuses to start git, so a path that slipped past the routing fails loudly.
"""

from __future__ import annotations

import ast
import dataclasses
import importlib
import inspect
import os
import pathlib
import re
import sys
import types
from collections.abc import Callable
from typing import Any

import pytest

import agent6
from agent6 import errors, paths
from agent6.app.session import setup as session_setup
from agent6.config import layer
from agent6.vcs.git import command as git_command
from agent6.vcs.git import policy as git_policy
from agent6.vcs.git import read as git_read
from agent6.vcs.gitoxide import helper

_SRC = pathlib.Path(agent6.__file__).resolve().parent
_VCS = _SRC / "vcs"
# The runner and the dispatch: they start git, or refuse to, for every routed function.
_RUNNER = {"agent6.vcs.backend", "agent6.vcs.git.command", "agent6.vcs.git.policy"}
_GITOXIDE = _VCS / "gitoxide"
# The routed functions with no twin yet, by module: each refuses under `git.backend = "gitoxide"`.
_MISSING: dict[str, tuple[str, ...]] = {
    "agent6.vcs.commit_graph": ("commit_parents", "merged_commits"),
    "agent6.vcs.git.fetch": (
        "list_remotes",
        "valid_ref_name",
        "remote_names",
        "move_tracking_refs",
        "scratch_fetch",
        "clone_shallow",
        "refs",
    ),
    "agent6.vcs.git.files": (
        "read_blob",
        "blame_rows",
        "tree_files",
        "ignored_paths",
        "worktree_tree_files",
    ),
    "agent6.vcs.git.grep": ("search",),
    "agent6.vcs.git.history": (
        "list_refs",
        "resolve_commit",
        "ahead_behind",
        "log_commits",
        "search_log",
        "commit_info",
        "changed_files",
        "worktree_files",
        "worktree_entry",
        "file_patch",
        "worktree_patch",
    ),
    "agent6.vcs.git.ops": (
        "stash_tracked_changes",
        "restore_stash",
        "exclude_file",
        "delete_branch_if_merged",
        "force_delete_squash_merged_branch",
        "create_branch",
        "set_ref",
        "delete_ref",
        "checkout_detached",
        "add_worktree",
        "remove_worktree",
        "add_branch",
        "init_repo",
        "clone_repo",
        "commit_paths",
        "unstage_paths",
        "restore_worktree_file",
        "commit_index",
        "switch_branch",
        "chain_commit",
        "chain_merge",
        "merge_conflicts",
        "chain_merge_with_markers",
        "chain_continue_from",
        "restore_child_trees",
        "sync_worktree",
        "tree_with_paths_from",
        "mirror_session",
        "fetch_session_refs",
        "fetch_branch",
        "holds_content",
        "plumb_merge",
        "merge_commit",
    ),
    "agent6.vcs.git.snapshots": ("snapshot_commit",),
    "agent6.vcs.review": (
        "classify_line_origin",
        "has_parent",
        "merge_base_of",
        "selection",
        "comparison_diff",
    ),
    "agent6.vcs.review_submodules": ("dirty_paths",),
}


@dataclasses.dataclass(frozen=True, slots=True)
class _Module:
    """One module of `agent6.vcs`, read as source.

    Attributes:
        imports: Each imported name and the module or object it names.
        functions: The module-level functions by name.
    """

    imports: dict[str, str]
    functions: dict[str, ast.FunctionDef]


def _modules() -> dict[str, _Module]:
    """Return every module of `agent6.vcs` outside the gitoxide package, by dotted name."""
    found: dict[str, _Module] = {}
    for path in sorted(_VCS.rglob("*.py")):
        if path.name == "__init__.py" or _GITOXIDE in path.parents:
            continue
        tree = ast.parse(path.read_text(encoding="utf-8"))
        imports: dict[str, str] = {}
        for node in tree.body:
            if isinstance(node, ast.ImportFrom) and node.module:
                imports.update({a.asname or a.name: f"{node.module}.{a.name}" for a in node.names})
            elif isinstance(node, ast.Import):
                imports.update({a.asname or a.name: a.name for a in node.names})
        functions = {n.name: n for n in tree.body if isinstance(n, ast.FunctionDef)}
        name = ".".join(path.relative_to(_SRC.parent).with_suffix("").parts)
        found[name] = _Module(imports, functions)
    return found


def _is_routed(function: ast.FunctionDef) -> bool:
    return any(ast.unparse(d) == "backend.routed" for d in function.decorator_list)


def _routed() -> list[tuple[str, str]]:
    """Return each routed function's module and name, in source order."""
    return [
        (module, name)
        for module, read in _modules().items()
        for name, function in read.functions.items()
        if _is_routed(function)
    ]


def _routed_callables() -> list[tuple[str, Callable[..., Any]]]:
    return [
        (f"{module}.{name}", getattr(importlib.import_module(module), name))
        for module, name in _routed()
    ]


def test_no_git_module_imports_the_gitoxide_package() -> None:
    """The git modules hold no edge to the other backend, so one change removes it.

    `backend.py` loads a twin by name, so `tach.toml` shows no edge to `agent6.vcs.gitoxide`;
    this pin keeps every module under `agent6/vcs/git` from importing or naming it.
    """
    offenders: list[str] = []
    for path in sorted((_VCS / "git").rglob("*.py")):
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if isinstance(node, ast.Import):
                names = [a.name for a in node.names]
            elif isinstance(node, ast.ImportFrom) and node.module:
                names = [node.module, *(f"{node.module}.{a.name}" for a in node.names)]
            elif isinstance(node, ast.Constant) and isinstance(node.value, str):
                names = [node.value]
            else:
                continue
            if any(n.startswith("agent6.vcs.gitoxide") for n in names):
                offenders.append(f"{path.relative_to(_SRC)}:{node.lineno}")
    assert offenders == []


def test_every_public_function_that_reaches_the_runner_is_routed() -> None:
    """A public function of `agent6.vcs` reaches git only through a routed function.

    A function reaches the runner when it uses `subprocess`, or refers to a function of
    `agent6.vcs` that reaches it and is not routed: one of its own module, or one an import
    names. The runner's own modules are exempt: the guard in `git_policy.git()` covers them.
    """
    modules = _modules()
    edges: dict[tuple[str, str], set[tuple[str, str]]] = {}
    reached: set[tuple[str, str]] = set()
    for module, read in modules.items():
        for name, function in read.functions.items():
            out: set[tuple[str, str]] = set()
            for node in ast.walk(function):
                if isinstance(node, ast.Name) and node.id in read.functions:
                    out.add((module, node.id))
                    continue
                if isinstance(node, ast.Name):
                    target = read.imports.get(node.id, "")
                elif isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name):
                    target = f"{read.imports.get(node.value.id, '')}.{node.attr}"
                else:
                    continue
                owner, _, attr = target.rpartition(".")
                if owner == "subprocess":
                    reached.add((module, name))
                elif owner in modules and attr in modules[owner].functions:
                    out.add((owner, attr))
            edges[(module, name)] = out - {(module, name)}
    grew = True
    while grew:
        grew = False
        for caller, callees in edges.items():
            if caller not in reached and any(
                callee in reached and not _is_routed(modules[callee[0]].functions[callee[1]])
                for callee in callees
            ):
                reached.add(caller)
                grew = True
    unrouted = sorted(
        f"{module}.{name}"
        for module, name in reached
        if module not in _RUNNER
        and not name.startswith("_")
        and not _is_routed(modules[module].functions[name])
    )
    assert unrouted == []
    assert len(_routed()) > 100, "the scan found no routed functions: it reads the wrong tree"


def test_every_routed_function_has_a_twin_with_its_signature() -> None:
    """Each routed function has a twin of its name and signature in `agent6.vcs.gitoxide`.

    The expected value is `_MISSING`, the functions without a twin yet. The twin of
    `agent6.vcs.<path>.<module>.<name>` is `agent6.vcs.gitoxide.<module>.<name>`, so no two
    routed functions share a module and name. Signatures compare with their annotations
    evaluated, so `git_read.CommitIdentity` and `CommitIdentity` are one type.
    """
    routed = _routed()
    assert all(not name.startswith("_") for _, name in routed)
    keys = [(module.rpartition(".")[2], name) for module, name in routed]
    assert len(set(keys)) == len(keys), "two routed functions would share one twin"
    missing: list[str] = []
    for qualified, function in _routed_callables():
        module, _, name = qualified.rpartition(".")
        try:
            twin_module = importlib.import_module(
                f"agent6.vcs.gitoxide.{module.rpartition('.')[2]}"
            )
        except ModuleNotFoundError:
            missing.append(qualified)
            continue
        twin = getattr(twin_module, name, None)
        if twin is None or inspect.signature(twin, eval_str=True) != inspect.signature(
            function, eval_str=True
        ):
            missing.append(qualified)
    assert missing == [f"{module}.{name}" for module, names in _MISSING.items() for name in names]


def _shim(tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch) -> pathlib.Path:
    """Put a `git` first on PATH that records each call; return the record."""
    bindir = tmp_path / "bin"
    bindir.mkdir()
    record = tmp_path / "git-calls"
    shim = bindir / "git"
    shim.write_text(f'#!/bin/sh\necho "$@" >> {record}\nexit 1\n', encoding="utf-8")
    shim.chmod(0o755)
    monkeypatch.setenv("PATH", f"{bindir}{os.pathsep}{os.environ['PATH']}")
    return record


def test_under_gitoxide_a_routed_call_without_a_twin_refuses_naming_the_helper(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Each routed call with no twin raises one OperatorError and starts no git."""
    record = _shim(tmp_path, monkeypatch)
    wrong: list[str] = []
    untwinned = {f"{module}.{name}" for module, names in _MISSING.items() for name in names}
    with git_policy.use(git_policy.GitPolicy(backend="gitoxide")):
        for qualified, function in _routed_callables():
            if qualified not in untwinned:
                continue
            params = inspect.signature(function).parameters.values()
            args = [
                None for p in params if p.default is p.empty and p.kind <= p.POSITIONAL_OR_KEYWORD
            ]
            kwargs = {
                p.name: None for p in params if p.default is p.empty and p.kind == p.KEYWORD_ONLY
            }
            try:
                function(*args, **kwargs)
            except errors.OperatorError as exc:
                if "agent6-gitoxide helper" not in str(exc):
                    wrong.append(f"{qualified}: {exc}")
            else:
                wrong.append(f"{qualified}: returned")
    assert wrong == []
    assert not record.exists(), record.read_text(encoding="utf-8")


def test_under_gitoxide_a_twin_without_its_helper_refuses_and_starts_no_git(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An installation without the helper program refuses; it never falls back to git."""
    record = _shim(tmp_path, monkeypatch)
    monkeypatch.setattr(helper, "HELPER", tmp_path / "absent")
    with (
        git_policy.use(git_policy.GitPolicy(backend="gitoxide")),
        pytest.raises(errors.OperatorError, match="needs the agent6-gitoxide helper"),
    ):
        git_read.toplevel(tmp_path)
    assert not record.exists()


# Each way the runner starts git, called on a directory.
_STARTS: dict[str, Callable[[pathlib.Path], object]] = {
    "run": lambda root: git_command.run(root, "status"),
    "nul_fields": lambda root: git_command.nul_fields(root, "ls-files", "-z"),
    "hardening": git_policy.hardening,
    "work_tree": git_policy.work_tree,
    "installed_version": lambda _root: git_policy.installed_version.__wrapped__(),
}


@pytest.mark.parametrize("start", sorted(_STARTS))
def test_under_gitoxide_the_runner_refuses_to_start_git(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, start: str
) -> None:
    """A path that slipped past the routing reaches the guard, which starts no git."""
    record = _shim(tmp_path, monkeypatch)
    with (
        git_policy.use(git_policy.GitPolicy(backend="gitoxide")),
        pytest.raises(
            errors.OperatorError,
            match=re.escape('agent6 starts no git under git.backend = "gitoxide"'),
        ),
    ):
        _STARTS[start](tmp_path)
    assert not record.exists()


def test_a_command_reads_its_git_policy_from_its_config_on_its_first_git_operation(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The CLI's default policy loads the config once, at the first read, with its `[git]` keys."""
    (tmp_path / ".git").mkdir()
    config = paths.repo_config_path(tmp_path)
    config.parent.mkdir(parents=True, exist_ok=True)
    config.write_text('[git]\nbackend = "gitoxide"\nrun_repo_hooks = true\n', encoding="utf-8")
    loads: list[pathlib.Path] = []
    load = layer.load_effective

    def counted(root: pathlib.Path, *args: Any, **kwargs: Any) -> Any:
        loads.append(root)
        return load(root, *args, **kwargs)

    monkeypatch.setattr(layer, "load_effective", counted)
    session_setup.defer_git_ops_policy(tmp_path, ())
    assert loads == []
    assert git_policy.current_policy() == git_policy.GitPolicy(
        honor_repo_hooks=True, backend="gitoxide"
    )
    assert git_policy.current_policy().backend == "gitoxide"
    assert loads == [tmp_path]


def test_a_failed_config_load_raises_at_every_read_and_never_falls_back() -> None:
    def broken() -> git_policy.GitPolicy:
        raise errors.OperatorError("config does not parse")

    git_policy.defer_policy(broken)
    for _ in range(2):
        with pytest.raises(errors.OperatorError, match="does not parse"):
            git_policy.current_policy()


def test_a_run_policy_replaces_the_deferred_default_unbuilt() -> None:
    built: list[str] = []
    git_policy.defer_policy(lambda: built.append("x") or git_policy.GitPolicy(backend="gitoxide"))
    run = git_policy.GitPolicy(honor_repo_hooks=True)
    git_policy.set_policy(run)
    assert git_policy.current_policy() == run
    assert built == []


def test_a_backend_module_without_the_twin_refuses_and_names_the_function(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A twin module that lacks a routed name refuses the call, never an AttributeError."""
    monkeypatch.setitem(sys.modules, "agent6.vcs.stub", types.ModuleType("agent6.vcs.stub"))
    monkeypatch.setitem(
        sys.modules, "agent6.vcs.stub.read", types.ModuleType("agent6.vcs.stub.read")
    )
    with (
        git_policy.use(git_policy.GitPolicy(backend="stub")),  # pyrefly: ignore[bad-argument-type]
        pytest.raises(errors.OperatorError, match=r"runs no read\.is_git_repo: the agent6-stub"),
    ):
        git_read.is_git_repo(pathlib.Path("/"))

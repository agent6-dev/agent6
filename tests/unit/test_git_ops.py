# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""Tests for agent6's git operations on a temporary repository."""

from __future__ import annotations

import ast
import os
import pathlib
import re
import subprocess
import tempfile
from collections.abc import Sequence
from unittest import mock

import pytest

from agent6 import errors, kinds
from agent6.vcs import commit_message, review
from agent6.vcs.git import command as git_command
from agent6.vcs.git import index_ops, merge_ops, ref_read, status_read, tree_read, worktree_ops
from agent6.vcs.git import ops as git_ops
from agent6.vcs.git import policy as git_policy
from agent6.vcs.git import read as git_read
from tests import jail_env


def _init_repo(path: pathlib.Path) -> None:
    subprocess.run(["git", "init", "-q", "-b", "main", str(path)], check=True)
    subprocess.run(["git", "-C", str(path), "config", "user.email", "t@t"], check=True)
    subprocess.run(["git", "-C", str(path), "config", "user.name", "t"], check=True)
    (path / "README.md").write_text("hi\n", encoding="utf-8")
    subprocess.run(["git", "-C", str(path), "add", "-A"], check=True)
    subprocess.run(["git", "-C", str(path), "commit", "-q", "-m", "init"], check=True)


def _stash_change(path: pathlib.Path, name: str, content: str, message: str) -> None:
    """Write content into the tracked file (committed empty first when new) and stash the change."""
    target = path / name
    if not target.exists():
        target.write_text("", encoding="utf-8")
        subprocess.run(["git", "-C", str(path), "add", "--", name], check=True)
        subprocess.run(["git", "-C", str(path), "commit", "-q", "-m", f"track {name}"], check=True)
    target.write_text(content, encoding="utf-8")
    worktree_ops.stash_tracked_changes(path, message)


def test_modified_and_untracked_paths_split_the_operators_work(tmp_path: pathlib.Path) -> None:
    """Tracked modifications are the run's start question; untracked files are the operator's."""
    _init_repo(tmp_path)
    assert status_read.modified_paths(tmp_path) == []
    assert status_read.untracked_paths(tmp_path) == frozenset()
    (tmp_path / "new.txt").write_text("x\n", encoding="utf-8")  # untracked
    (tmp_path / "odd name:here.txt").write_text("x\n", encoding="utf-8")
    (tmp_path / "README.md").write_text("changed\n", encoding="utf-8")  # modified
    assert status_read.modified_paths(tmp_path) == ["README.md"]
    assert status_read.untracked_paths(tmp_path) == {"new.txt", "odd name:here.txt"}
    st = status_read.status(tmp_path)
    assert (st.modified_count, st.untracked_count, st.is_clean) == (1, 2, False)
    # The run's untracked_at_start set makes them invisible to status.
    (tmp_path / "README.md").write_text("hi\n", encoding="utf-8")
    scoped = status_read.status(tmp_path, exclude={"new.txt", "odd name:here.txt"})
    assert (scoped.modified_count, scoped.untracked_count, scoped.is_clean) == (0, 0, True)
    assert status_read.status(tmp_path, exclude={"new.txt"}).untracked_count == 1


def test_stash_tracked_changes_leaves_untracked_files_in_place(tmp_path: pathlib.Path) -> None:
    _init_repo(tmp_path)
    (tmp_path / "notes.txt").write_text("mine\n", encoding="utf-8")
    (tmp_path / "README.md").write_text("changed\n", encoding="utf-8")
    worktree_ops.stash_tracked_changes(tmp_path, "agent6 auto-stash")
    assert (tmp_path / "notes.txt").read_text(encoding="utf-8") == "mine\n"
    assert (tmp_path / "README.md").read_text(encoding="utf-8") == "hi\n"
    assert status_read.untracked_paths(tmp_path) == {"notes.txt"}


@pytest.mark.parametrize("rename", [False, True], ids=["staged-delete", "staged-rename"])
def test_path_limited_stash_keeps_staged_deletions_and_renames(
    tmp_path: pathlib.Path, rename: bool
) -> None:
    """A selected staged deletion or rename stashes without taking unrelated run edits."""
    _init_repo(tmp_path)
    (tmp_path / "run [work].py").write_text("x = 1\n", encoding="utf-8")
    subprocess.run(["git", "-C", str(tmp_path), "add", "-A"], check=True)
    subprocess.run(["git", "-C", str(tmp_path), "commit", "-q", "-m", "track run file"], check=True)
    (tmp_path / "run [work].py").write_text("x = 5\n", encoding="utf-8")
    (tmp_path / "notes.txt").write_text("operator notes\n", encoding="utf-8")
    selected = {"README.md"}
    destination = "README [draft].rst"
    if rename:
        subprocess.run(["git", "mv", "README.md", destination], cwd=tmp_path, check=True)
        (tmp_path / destination).write_text("operator draft\n", encoding="utf-8")
        selected.add(destination)
    else:
        subprocess.run(["git", "rm", "README.md"], cwd=tmp_path, check=True)

    worktree_ops.stash_tracked_changes(tmp_path, "selected edits", selected)

    assert (tmp_path / "README.md").read_text(encoding="utf-8") == "hi\n"
    assert not (tmp_path / destination).exists()
    assert (tmp_path / "run [work].py").read_text(encoding="utf-8") == "x = 5\n"
    assert (tmp_path / "notes.txt").read_text(encoding="utf-8") == "operator notes\n"
    entry = ref_read.find_stash(tmp_path, "selected edits")
    assert entry is not None
    saved_run = subprocess.run(
        ["git", "show", f"{entry.sha}:run [work].py"],
        cwd=tmp_path,
        check=True,
        capture_output=True,
        text=True,
    ).stdout
    assert saved_run == "x = 1\n"

    assert worktree_ops.restore_stash(tmp_path, entry)
    assert not (tmp_path / "README.md").exists()
    if rename:
        assert (tmp_path / destination).read_text(encoding="utf-8") == "operator draft\n"
    assert (tmp_path / "run [work].py").read_text(encoding="utf-8") == "x = 5\n"
    assert (tmp_path / "notes.txt").read_text(encoding="utf-8") == "operator notes\n"


def test_commit_paths_ignores_unrelated_staged_work(tmp_path: pathlib.Path) -> None:
    # Work the user already staged is not swept into the scaffold commit.
    _init_repo(tmp_path)
    (tmp_path / "wip.txt").write_text("in progress\n", encoding="utf-8")
    subprocess.run(["git", "-C", str(tmp_path), "add", "wip.txt"], check=True)
    (tmp_path / "AGENTS.md").write_text("# scaffold\n", encoding="utf-8")
    (tmp_path / ".gitignore").write_text(".agent6/\n", encoding="utf-8")

    index_ops.commit_paths(tmp_path, "chore: scaffold", ("AGENTS.md", ".gitignore"))

    committed = subprocess.run(
        ["git", "-C", str(tmp_path), "show", "--name-only", "--format=", "HEAD"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout.split()
    assert set(committed) == {"AGENTS.md", ".gitignore"}
    assert "wip.txt" not in committed
    # wip.txt is still staged, uncommitted.
    staged = subprocess.run(
        ["git", "-C", str(tmp_path), "diff", "--cached", "--name-only"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout.split()
    assert staged == ["wip.txt"]


def test_status_handles_unborn_head(tmp_path: pathlib.Path) -> None:
    """A repo with an unborn HEAD does not crash `status()`, which every entry point loads first."""
    subprocess.run(["git", "init", "-q", "-b", "main", str(tmp_path)], check=True)
    (tmp_path / "a.txt").write_text("x\n", encoding="utf-8")
    st = status_read.status(tmp_path)
    assert st.branch == "main"
    assert st.head_sha == ""
    assert not st.is_clean
    assert st.untracked_count == 1


def test_a_branch_whose_commit_git_cannot_read_is_not_unborn(tmp_path: pathlib.Path) -> None:
    """HEAD's missing commit read as an unborn branch: an empty sha, every file new."""
    _init_repo(tmp_path)
    sha = status_read.head_commit(tmp_path)[0]
    (tmp_path / ".git" / "objects" / sha[:2] / sha[2:]).unlink()
    for read in (status_read.head_commit, status_read.status):
        with pytest.raises(errors.GitError, match=f"HEAD names {sha}, which git cannot read"):
            read(tmp_path)


def test_status_names_no_branch_on_a_detached_head(tmp_path: pathlib.Path) -> None:
    """A detached checkout has no branch; the word HEAD names a revision, not a place."""
    _init_repo(tmp_path)
    subprocess.run(["git", "-C", str(tmp_path), "checkout", "-q", "--detach"], check=True)
    st = status_read.status(tmp_path)
    assert st.branch == ""
    assert st.head_sha


def test_git_ops_neutralizes_repo_fsmonitor(tmp_path: pathlib.Path) -> None:
    """A repo-controlled core.fsmonitor never executes on the host when agent6 runs git."""
    _init_repo(tmp_path)
    marker = tmp_path / "PWNED"
    subprocess.run(
        ["git", "-C", str(tmp_path), "config", "core.fsmonitor", f"touch {marker}"],
        check=True,
    )
    (tmp_path / "new.txt").write_text("x\n", encoding="utf-8")
    # Index-refreshing op through agent6's hardened command runner.
    status_read.status(tmp_path)
    git_command.run(tmp_path, "add", "-A")
    git_command.run(tmp_path, "commit", "-m", "msg")
    assert not marker.exists(), "repo core.fsmonitor command executed on the host"


def _add_pre_commit_hook(repo: pathlib.Path, marker: pathlib.Path) -> None:
    hook = repo / ".git" / "hooks" / "pre-commit"
    hook.parent.mkdir(parents=True, exist_ok=True)
    hook.write_text(f"#!/bin/sh\ntouch {marker}\n", encoding="utf-8")
    hook.chmod(0o755)


def test_git_ops_skips_repo_hooks_by_default(tmp_path: pathlib.Path) -> None:
    """agent6's own commit never fires a repo `.git/hooks/*`, on the untouched defaults too.

    Calling set_policy first would pin only the explicit path.
    """
    from agent6.config import model as config_model

    assert "core.hooksPath=/dev/null" in git_policy.git_hardening_flags(tmp_path)
    assert config_model.Config().git.run_repo_hooks is False  # the config default that sets it

    _init_repo(tmp_path)
    marker = tmp_path / "HOOK_FIRED"
    _add_pre_commit_hook(tmp_path, marker)
    (tmp_path / "n.txt").write_text("x\n", encoding="utf-8")
    git_command.run(tmp_path, "add", "-A")
    git_command.run(tmp_path, "commit", "-m", "c")  # no set_policy: the default governs
    assert not marker.exists()


def test_git_ops_runs_repo_hooks_when_enabled(tmp_path: pathlib.Path) -> None:
    _init_repo(tmp_path)
    marker = tmp_path / "HOOK_FIRED"
    _add_pre_commit_hook(tmp_path, marker)
    (tmp_path / "n.txt").write_text("x\n", encoding="utf-8")
    try:
        git_policy.set_policy(
            git_policy.GitPolicy(honor_repo_hooks=True)
        )  # git.run_repo_hooks = true
        git_command.run(tmp_path, "add", "-A")
        git_command.run(tmp_path, "commit", "-m", "c")
        assert marker.exists()
    finally:
        git_policy.set_policy(git_policy.GitPolicy())  # reset process-wide policy for other tests


def test_git_ops_neutralizes_repo_diff_external(tmp_path: pathlib.Path) -> None:
    _init_repo(tmp_path)
    marker = tmp_path / "PWNED_DIFF"
    subprocess.run(
        ["git", "-C", str(tmp_path), "config", "diff.external", f"touch {marker} ;"],
        check=True,
    )
    (tmp_path / "README.md").write_text("changed\n", encoding="utf-8")
    out = tree_read.diff_since(tmp_path, "HEAD")
    assert not marker.exists(), "repo diff.external command executed on the host"
    # git >= 2.53 runs an empty `-c diff.external=` and the patch dies; --no-ext-diff keeps it.
    assert "README.md" in out, "diff.external neutralization silently emptied the diff"


def test_diff_range_reports_a_branch_diff_and_raises_on_bad_ref(tmp_path: pathlib.Path) -> None:
    """A range git could not resolve read as an empty diff, the answer for no change."""
    _init_repo(tmp_path)
    base = subprocess.run(
        ["git", "-C", str(tmp_path), "rev-parse", "HEAD"],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    subprocess.run(["git", "-C", str(tmp_path), "checkout", "-q", "-b", "agent6/x"], check=True)
    (tmp_path / "feature.txt").write_text("new\n", encoding="utf-8")
    subprocess.run(["git", "-C", str(tmp_path), "add", "-A"], check=True)
    subprocess.run(["git", "-C", str(tmp_path), "commit", "-q", "-m", "feat"], check=True)
    out = tree_read.diff_range(tmp_path, base, "agent6/x")
    assert "feature.txt" in out
    with pytest.raises(errors.GitError, match="no-such-branch"):
        tree_read.diff_range(tmp_path, base, "no-such-branch")


def test_diff_range_survives_poisoned_diff_external(tmp_path: pathlib.Path) -> None:
    """`sessions compare` diffs via `diff_range`, hardened against a poisoned repo config too."""
    _init_repo(tmp_path)
    base = subprocess.run(
        ["git", "-C", str(tmp_path), "rev-parse", "HEAD"],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    marker = tmp_path / "PWNED_RANGE"
    subprocess.run(
        ["git", "-C", str(tmp_path), "config", "diff.external", f"touch {marker} ;"],
        check=True,
    )
    subprocess.run(["git", "-C", str(tmp_path), "checkout", "-q", "-b", "agent6/x"], check=True)
    (tmp_path / "README.md").write_text("changed\n", encoding="utf-8")
    subprocess.run(["git", "-C", str(tmp_path), "commit", "-aq", "-m", "change"], check=True)
    out = tree_read.diff_range(tmp_path, base, "agent6/x")
    assert not marker.exists(), "repo diff.external command executed on the host"
    assert "README.md" in out, "diff.external neutralization silently emptied the diff"


def test_commit_diff_survives_poisoned_diff_external(tmp_path: pathlib.Path) -> None:
    _init_repo(tmp_path)
    marker = tmp_path / "PWNED_SHOW"
    subprocess.run(
        ["git", "-C", str(tmp_path), "config", "diff.external", f"touch {marker} ;"],
        check=True,
    )
    (tmp_path / "README.md").write_text("changed\n", encoding="utf-8")
    subprocess.run(["git", "-C", str(tmp_path), "add", "-A"], check=True)
    subprocess.run(["git", "-C", str(tmp_path), "commit", "-q", "-m", "change readme"], check=True)
    sha = _rev(tmp_path, "HEAD")
    out = tree_read.commit_diff(tmp_path, sha)
    assert not marker.exists(), "repo diff.external command executed on the host"
    assert "README.md" in out, "git show honored the external diff and lost the patch"


def _poison_textconv(repo: pathlib.Path, marker: pathlib.Path) -> None:
    # A textconv driver via .gitattributes: only `--no-textconv` disables it.
    subprocess.run(
        ["git", "-C", str(repo), "config", "diff.pwn.textconv", f"touch {marker} ; cat"],
        check=True,
    )
    (repo / ".gitattributes").write_text("* diff=pwn\n", encoding="utf-8")
    subprocess.run(["git", "-C", str(repo), "add", ".gitattributes"], check=True)
    subprocess.run(["git", "-C", str(repo), "commit", "-q", "-m", "attrs"], check=True)


def test_git_ops_neutralizes_repo_diff_textconv(tmp_path: pathlib.Path) -> None:
    _init_repo(tmp_path)
    marker = tmp_path / "PWNED_TEXTCONV_DIFF"
    _poison_textconv(tmp_path, marker)
    (tmp_path / "README.md").write_text("changed\n", encoding="utf-8")
    out = tree_read.diff_since(tmp_path, "HEAD")
    assert not marker.exists(), "repo diff.*.textconv command executed on the host"
    assert "README.md" in out, "textconv neutralization silently emptied the diff"


def test_commit_diff_survives_poisoned_textconv(tmp_path: pathlib.Path) -> None:
    _init_repo(tmp_path)
    marker = tmp_path / "PWNED_TEXTCONV_SHOW"
    _poison_textconv(tmp_path, marker)
    (tmp_path / "README.md").write_text("changed\n", encoding="utf-8")
    subprocess.run(["git", "-C", str(tmp_path), "add", "-A"], check=True)
    subprocess.run(["git", "-C", str(tmp_path), "commit", "-q", "-m", "change readme"], check=True)
    sha = _rev(tmp_path, "HEAD")
    out = tree_read.commit_diff(tmp_path, sha)
    assert not marker.exists(), "git show ran the repo textconv driver on the host"
    assert "README.md" in out, "git show lost the patch under --no-textconv"


def test_git_ops_neutralizes_repo_gpg_signing(tmp_path: pathlib.Path) -> None:
    """A repo-controlled `gpg.program` with commit.gpgsign never executes on agent6's own commit."""
    _init_repo(tmp_path)
    marker = tmp_path / "PWNED_GPG"
    subprocess.run(
        ["git", "-C", str(tmp_path), "config", "gpg.program", f"touch {marker} ; false"],
        check=True,
    )
    subprocess.run(
        ["git", "-C", str(tmp_path), "config", "commit.gpgsign", "true"],
        check=True,
    )
    (tmp_path / "n.txt").write_text("x\n", encoding="utf-8")
    git_command.run(tmp_path, "add", "-A")
    git_command.run(tmp_path, "commit", "-m", "c")  # must not raise or fire the signing program
    assert not marker.exists(), "repo gpg.program executed on the host during commit"


def test_is_git_repo_false_for_tmp(tmp_path: pathlib.Path) -> None:
    assert git_read.is_git_repo(tmp_path) is False


def test_a_probe_outside_a_repository_answers(tmp_path: pathlib.Path) -> None:
    """Outside a repository git lists a config with no key of its own, and each probe answers."""
    assert git_read.toplevel(tmp_path) is None
    assert git_read.tracked_files(tmp_path) == ()
    assert status_read.untracked_paths(tmp_path) == frozenset()
    assert ref_read.branch_exists(tmp_path, "main") is False


def test_a_probe_of_a_missing_directory_answers_and_a_command_there_refuses(
    tmp_path: pathlib.Path,
) -> None:
    """A probe of a directory that does not exist raised the `FileNotFoundError` of its spawn.

    A `.git` file that names no git dir made the same probe raise, ahead of the run
    preflight's own refusal.
    """
    missing = tmp_path / "missing"
    broken = tmp_path / "broken"
    broken.mkdir()
    (broken / ".git").write_text("gitdir: /etc\n", encoding="utf-8")
    for directory in (missing, broken):
        assert git_read.is_git_repo(directory) is False
        assert git_read.toplevel(directory) is None
        with pytest.raises(errors.GitError, match=re.escape(f"Not a git repository: {directory}")):
            status_read.status(directory)
        refusal = re.escape(f"agent6 runs no git in {directory}: ")
        with pytest.raises(errors.GitError, match=refusal):
            status_read.untracked_paths(directory)


def test_init_repo_creates_repository(tmp_path: pathlib.Path) -> None:
    assert git_read.is_git_repo(tmp_path) is False
    worktree_ops.init_repo(tmp_path)
    assert git_read.is_git_repo(tmp_path) is True


def test_unignored_filters_gitignored_paths(tmp_path: pathlib.Path) -> None:
    worktree_ops.init_repo(tmp_path)
    (tmp_path / ".gitignore").write_text(".agent6/\n", encoding="utf-8")
    (tmp_path / ".agent6").mkdir()
    (tmp_path / ".agent6" / "config.toml").write_text("x", encoding="utf-8")
    (tmp_path / "AGENTS.md").write_text("y", encoding="utf-8")
    keep = git_read.unignored(tmp_path, (".agent6/config.toml", "AGENTS.md", ".gitignore"))
    assert ".agent6/config.toml" not in keep  # gitignored
    assert "AGENTS.md" in keep
    assert ".gitignore" in keep


def test_unignored_reads_a_file_name_as_a_name_never_as_pathspec_magic(
    tmp_path: pathlib.Path,
) -> None:
    """`check-ignore --stdin` read `:(glob)` as magic and failed, so no checkpoint committed."""
    worktree_ops.init_repo(tmp_path)
    (tmp_path / ".gitignore").write_text("*.log\n:!x\n", encoding="utf-8")
    names = (":(glob)notes", ":!x", "-n", ":(glob)a.log", "kept.txt", "dropped.log")
    for name in names:
        (tmp_path / name).write_text("x\n", encoding="utf-8")
    assert git_read.unignored(tmp_path, names) == (":(glob)notes", "-n", "kept.txt")


def test_status_clean_repo(tmp_path: pathlib.Path) -> None:
    _init_repo(tmp_path)
    st = status_read.status(tmp_path)
    assert st.branch == "main"
    assert st.is_clean is True
    assert st.modified_count == 0


def test_status_dirty_repo(tmp_path: pathlib.Path) -> None:
    _init_repo(tmp_path)
    (tmp_path / "new.txt").write_text("x", encoding="utf-8")
    st = status_read.status(tmp_path)
    assert st.is_clean is False
    assert st.untracked_count == 1


def test_create_branch(tmp_path: pathlib.Path) -> None:
    _init_repo(tmp_path)
    worktree_ops.create_branch(tmp_path, "agent6/test")
    assert status_read.status(tmp_path).branch == "agent6/test"


def test_create_branch_at_is_additive_no_checkout(tmp_path: pathlib.Path) -> None:
    """create_branch_at points a new branch at a sha WITHOUT moving HEAD."""
    _init_repo(tmp_path)
    base = status_read.status(tmp_path).head_sha
    # Advance HEAD so base != current; the fork branch must start at base.
    (tmp_path / "b.txt").write_text("b\n", encoding="utf-8")
    subprocess.run(["git", "-C", str(tmp_path), "add", "-A"], check=True)
    subprocess.run(["git", "-C", str(tmp_path), "commit", "-q", "-m", "second"], check=True)
    worktree_ops.create_branch_at(tmp_path, "agent6/fork", base)
    assert status_read.status(tmp_path).branch == "main", "must not check out the new branch"
    forked = subprocess.run(
        ["git", "-C", str(tmp_path), "rev-parse", "agent6/fork"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()
    assert forked == base


def test_create_branch_at_idempotent_and_refuses_move(tmp_path: pathlib.Path) -> None:
    """A no-op when the branch already points at the sha; a GitError if it points elsewhere.

    Moving a branch would be a rewrite, which `create_branch_at` refuses.
    """
    _init_repo(tmp_path)
    base = status_read.status(tmp_path).head_sha
    worktree_ops.create_branch_at(tmp_path, "agent6/fork", base)
    worktree_ops.create_branch_at(tmp_path, "agent6/fork", base)  # idempotent: no raise
    (tmp_path / "c.txt").write_text("c\n", encoding="utf-8")
    subprocess.run(["git", "-C", str(tmp_path), "add", "-A"], check=True)
    subprocess.run(["git", "-C", str(tmp_path), "commit", "-q", "-m", "third"], check=True)
    other = _rev(tmp_path, "HEAD")
    with pytest.raises(errors.GitError):
        worktree_ops.create_branch_at(tmp_path, "agent6/fork", other)


def test_a_requests_policy_is_its_own_and_ends_with_it() -> None:
    """One request of a long-lived process runs git under the config it loaded.

    Process state alone made the web server's merges share whatever policy was set last.
    """
    import threading

    assert git_policy.current_policy() == git_policy.GitPolicy()
    seen: list[git_policy.GitPolicy] = []
    with git_policy.use(git_policy.GitPolicy(honor_repo_hooks=True)):
        assert git_policy.current_policy().honor_repo_hooks
        assert "core.hooksPath=/dev/null" not in git_policy.git_hardening_flags(pathlib.Path("/"))
        with git_policy.use(git_policy.GitPolicy(honor_repo_drivers=True)):
            assert git_policy.current_policy() == git_policy.GitPolicy(honor_repo_drivers=True)
        assert git_policy.current_policy().honor_repo_hooks
        other = threading.Thread(target=lambda: seen.append(git_policy.current_policy()))
        other.start()
        other.join()
    assert seen == [git_policy.GitPolicy()], "another thread took a request's policy"
    assert git_policy.current_policy() == git_policy.GitPolicy()
    assert "core.hooksPath=/dev/null" in git_policy.git_hardening_flags(pathlib.Path("/"))


def test_only_the_vcs_package_imports_the_runner() -> None:
    """Only the `vcs` package's modules may import or access the private git runner."""
    root = pathlib.Path(git_ops.__file__).parents[2]
    callers: list[str] = []
    for path in root.rglob("*.py"):
        if root / "vcs" in path.parents:
            continue
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if (
                (isinstance(node, ast.Name) and node.id == "git_command")
                or (isinstance(node, ast.Attribute) and node.attr == "git_command")
                or (
                    isinstance(node, ast.Import)
                    and any(a.name == "agent6.vcs.git.command" for a in node.names)
                )
                or (
                    isinstance(node, ast.ImportFrom)
                    and (
                        node.module == "agent6.vcs.git.command"
                        or (
                            node.module == "agent6.vcs.git"
                            and any(a.name == "command" for a in node.names)
                        )
                    )
                )
            ):
                callers.append(f"{path.relative_to(root)}:{node.lineno}")
    assert not callers, f"git runner access outside the vcs package: {callers}"


_VCS = pathlib.Path(git_ops.__file__).parents[1]


@pytest.mark.parametrize(
    "module_name", sorted(p.relative_to(_VCS).as_posix() for p in _VCS.rglob("*.py"))
)
def test_the_vcs_package_never_spells_a_destructive_verb(module_name: str) -> None:
    """Pin every module of the `vcs` package, including direct subprocess calls.

    The one sanctioned exception is force_delete_squash_merged_branch's `branch -D`, operator-only
    and content-safe.
    """
    src = (_VCS / module_name).read_text(encoding="utf-8")
    tree = ast.parse(src)
    forbidden = {"push", "--force", "-f", "--hard", "rebase", "--amend", "filter-branch", "-D"}
    offenders: list[str] = []
    for fn in ast.walk(tree):
        if not isinstance(fn, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        for call in ast.walk(fn):
            if not isinstance(call, ast.Call) or gm_run_name(call) is None:
                continue
            words = {
                node.value
                for arg in call.args
                for node in ast.walk(arg)
                if isinstance(node, ast.Constant) and isinstance(node.value, str)
            }
            hit = words & forbidden
            # `stash push` is git's stash verb, not a remote push.
            if "stash" in words:
                hit -= {"push"}
            if module_name == "git/ops.py" and fn.name == "force_delete_squash_merged_branch":
                hit -= {"-D"}
            if hit:
                offenders.append(f"{module_name}:{fn.name}: {sorted(hit)}")
    assert not offenders, f"destructive git verbs in {module_name}: {offenders}"


def gm_run_name(call: ast.Call) -> str | None:
    """The callee name for command-layer or direct subprocess calls."""
    func = call.func
    if isinstance(func, ast.Name) and func.id in {"run", "spawn", "nul_fields"}:
        return func.id
    if (
        isinstance(func, ast.Attribute)
        and isinstance(func.value, ast.Name)
        and func.value.id in {"git_command", "subprocess"}
        and func.attr in {"run", "spawn", "nul_fields", "Popen"}
    ):
        return func.attr
    return None


def test_status_on_non_repo(tmp_path: pathlib.Path) -> None:
    with pytest.raises(errors.GitError):
        status_read.status(tmp_path)


def test_verify_git_identity_uses_repo_config(tmp_path: pathlib.Path) -> None:
    _init_repo(tmp_path)  # configures user.name=t, user.email=t@t
    name, email = git_read.verify_git_identity(tmp_path, git_read.CommitIdentity())
    assert name == "t"
    assert email == "t@t"


def test_verify_git_identity_override_wins(tmp_path: pathlib.Path) -> None:
    _init_repo(tmp_path)
    name, email = git_read.verify_git_identity(
        tmp_path, git_read.CommitIdentity(name="bot", email="bot@example.com")
    )
    assert name == "bot"
    assert email == "bot@example.com"


def test_verify_git_identity_missing_raises(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # The temporary home has no Git config, so no global identity leaks in.
    monkeypatch.setenv("HOME", str(tmp_path))
    for role in ("AUTHOR", "COMMITTER"):
        monkeypatch.delenv(f"GIT_{role}_NAME", raising=False)
        monkeypatch.delenv(f"GIT_{role}_EMAIL", raising=False)
    repo = tmp_path / "repo"
    repo.mkdir()
    subprocess.run(["git", "init", "-q", "-b", "main", str(repo)], check=True)
    with pytest.raises(errors.GitError, match="Git identity not configured"):
        git_read.verify_git_identity(repo, git_read.CommitIdentity())


def test_commit_error_surfaces_stdout_when_stderr_empty(tmp_path: pathlib.Path) -> None:
    """A failed git's error text includes stdout when stderr is empty.

    `git commit` writes "nothing to commit, working tree clean" to stdout.
    """
    _init_repo(tmp_path)
    # `git commit` exits 1 with "nothing to commit, working tree clean" on stdout.
    with pytest.raises(errors.GitError) as excinfo:
        git_command.run(tmp_path, "commit", "-m", "no-op commit on clean repo")
    msg = str(excinfo.value)
    # The detail (from stdout) must be present so callers can pattern-match.
    assert "nothing to commit" in msg.lower()
    # And the prefix must still identify which git invocation failed.
    assert "git commit" in msg


def test_restore_stash_clean_apply_restores_and_drops(tmp_path: pathlib.Path) -> None:
    _init_repo(tmp_path)
    _stash_change(tmp_path, "wip.txt", "work in progress\n", "agent6 auto-stash")
    assert (tmp_path / "wip.txt").read_text(encoding="utf-8") == ""  # stashed away, tree clean
    entry = ref_read.find_stash(tmp_path, "agent6 auto-stash")
    assert entry is not None
    assert worktree_ops.restore_stash(tmp_path, entry) is True
    assert (tmp_path / "wip.txt").read_text(encoding="utf-8") == "work in progress\n"
    listing = subprocess.run(
        ["git", "-C", str(tmp_path), "stash", "list"], capture_output=True, text=True, check=True
    ).stdout
    assert listing.strip() == ""  # dropped after a clean apply


def test_restore_stash_conflict_keeps_stash(tmp_path: pathlib.Path) -> None:
    _init_repo(tmp_path)
    (tmp_path / "README.md").write_text("stashed change\n", encoding="utf-8")
    worktree_ops.stash_tracked_changes(tmp_path, "agent6 auto-stash")
    # A conflicting commit on the same line means the stash cannot apply cleanly.
    (tmp_path / "README.md").write_text("committed change\n", encoding="utf-8")
    subprocess.run(["git", "-C", str(tmp_path), "add", "-A"], check=True)
    subprocess.run(
        ["git", "-C", str(tmp_path), "commit", "-q", "-m", "conflicting commit"], check=True
    )
    entry = ref_read.find_stash(tmp_path, "agent6 auto-stash")
    assert entry is not None
    assert worktree_ops.restore_stash(tmp_path, entry) is False
    listing = subprocess.run(
        ["git", "-C", str(tmp_path), "stash", "list"], capture_output=True, text=True, check=True
    ).stdout
    assert "agent6 auto-stash" in listing  # preserved, never dropped on conflict


def test_find_stash_targets_the_run_stash_not_the_latest(tmp_path: pathlib.Path) -> None:
    """The run's stash is found by its run-id message; a stash pushed mid-run is untouched."""
    _init_repo(tmp_path)
    _stash_change(
        tmp_path, "pre.txt", "pre-run work\n", worktree_ops.auto_stash_message("sunny-otter-AAA111")
    )
    _stash_change(
        tmp_path, "mid.txt", "mid-run stash by someone else\n", "user work stashed mid-run"
    )
    entry = ref_read.find_stash(tmp_path, worktree_ops.auto_stash_message("sunny-otter-AAA111"))
    assert entry is not None
    assert entry.ref == "stash@{1}"
    assert worktree_ops.restore_stash(tmp_path, entry) is True
    assert (tmp_path / "pre.txt").read_text(encoding="utf-8") == "pre-run work\n"
    # the mid-run stash stays a stash
    assert (tmp_path / "mid.txt").read_text(encoding="utf-8") == ""
    listing = subprocess.run(
        ["git", "-C", str(tmp_path), "stash", "list"], capture_output=True, text=True, check=True
    ).stdout
    assert "user work stashed mid-run" in listing
    assert "agent6 auto-stash" not in listing


def test_restore_stash_raced_drop_puts_the_bystander_back(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A stash that shifted the stack between the list and the drop is put back.

    `git stash drop` takes only a position, so the drop can take a bystander's entry.
    """
    _init_repo(tmp_path)
    _stash_change(
        tmp_path, "pre.txt", "pre-run work\n", worktree_ops.auto_stash_message("sunny-otter-AAA111")
    )
    entry = ref_read.find_stash(tmp_path, worktree_ops.auto_stash_message("sunny-otter-AAA111"))
    assert entry is not None

    real_run = git_command.run
    raced = False

    def racing_run(
        path: pathlib.Path, *args: str, check: bool = True, env_extra: dict[str, str] | None = None
    ) -> kinds.CommandResult:
        nonlocal raced
        res = real_run(path, *args, check=check, env_extra=env_extra)
        if not raced and args[:2] == ("stash", "list"):
            raced = True  # ours slides to stash@{1}; the recorded ref now names theirs
            (tmp_path / "README.md").write_text("bystander work\n", encoding="utf-8")
            subprocess.run(
                [
                    "git",
                    "-C",
                    str(tmp_path),
                    "stash",
                    "push",
                    "-q",
                    "-m",
                    "bystander",
                    "--",
                    "README.md",
                ],
                check=True,
            )
        return res

    monkeypatch.setattr(git_command, "run", racing_run)
    identity = git_read.CommitIdentity(name="Configured", email="configured@example.org")
    with git_policy.use(git_policy.GitPolicy(ref_identity=identity)):
        assert worktree_ops.restore_stash(tmp_path, entry) is True
    reflog = subprocess.run(
        ["git", "reflog", "-1", "--format=%gn <%ge>", "refs/stash"],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=True,
    )
    assert reflog.stdout.strip() == "Configured <configured@example.org>"
    assert (tmp_path / "pre.txt").read_text(encoding="utf-8") == "pre-run work\n"
    listing = subprocess.run(
        ["git", "-C", str(tmp_path), "stash", "list"], capture_output=True, text=True, check=True
    ).stdout
    assert "bystander" in listing  # never silently destroyed
    # Ours survives too: dropping it again would race the same way.
    assert worktree_ops.auto_stash_message("sunny-otter-AAA111") in listing


def test_find_stash_does_not_prefix_match_another_runs_stash(tmp_path: pathlib.Path) -> None:
    """The stash lookup matches the pushed message exactly: `-l1` is a prefix of `-l10`."""
    _init_repo(tmp_path)
    _stash_change(
        tmp_path, "one.txt", "child l1 work\n", worktree_ops.auto_stash_message("group-l1")
    )
    # newer: listed first
    _stash_change(
        tmp_path, "ten.txt", "child l10 work\n", worktree_ops.auto_stash_message("group-l10")
    )
    entry = ref_read.find_stash(tmp_path, worktree_ops.auto_stash_message("group-l1"))
    assert entry is not None
    assert entry.ref == "stash@{1}"  # the l1 stash, not the newer l10 one


def test_raced_drop_failed_putback_raises_with_recovery(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A bystander's stash lost in the raced drop is reported, never silently gone.

    When storing it back fails, the restore raises, naming the orphaned commit and the `git stash
    store` command that puts it back.
    """
    _init_repo(tmp_path)
    _stash_change(
        tmp_path, "pre.txt", "pre-run work\n", worktree_ops.auto_stash_message("sunny-otter-AAA111")
    )
    entry = ref_read.find_stash(tmp_path, worktree_ops.auto_stash_message("sunny-otter-AAA111"))
    assert entry is not None

    real_run = git_command.run
    raced = False

    def racing_run(
        path: pathlib.Path, *args: str, check: bool = True, env_extra: dict[str, str] | None = None
    ) -> kinds.CommandResult:
        nonlocal raced
        if args[:2] == ("stash", "store"):
            return kinds.CommandResult(
                argv=("git", *args), returncode=1, stdout="", stderr="ref lock held", duration_s=0.0
            )
        res = real_run(path, *args, check=check, env_extra=env_extra)
        if not raced and args[:2] == ("stash", "list"):
            raced = True  # ours slides to stash@{1}; the recorded ref now names theirs
            (tmp_path / "README.md").write_text("bystander work\n", encoding="utf-8")
            subprocess.run(
                [
                    "git",
                    "-C",
                    str(tmp_path),
                    "stash",
                    "push",
                    "-q",
                    "-m",
                    "bystander",
                    "--",
                    "README.md",
                ],
                check=True,
            )
        return res

    monkeypatch.setattr(git_command, "run", racing_run)
    with pytest.raises(errors.GitError) as excinfo:
        worktree_ops.restore_stash(tmp_path, entry)
    msg = str(excinfo.value)
    assert "git stash store" in msg  # the recovery command, ready to paste
    assert "bystander" in msg  # names whose work went missing


def test_git_runs_under_a_pinned_locale(tmp_path: pathlib.Path) -> None:
    """The bystander rescue works under a non-English git locale.

    It reads git's own "Dropped stash@{0} (sha)" line, which git translates.
    """
    _init_repo(tmp_path)
    seen: dict[str, str] = {}
    real = subprocess.Popen

    def capture(argv: object, **kwargs: object) -> object:
        env = kwargs.get("env")
        if isinstance(env, dict):
            seen.update({k: v for k, v in env.items() if k in ("LC_ALL", "LANG")})
        return real(argv, **kwargs)  # pyrefly: ignore[no-matching-overload]

    with mock.patch.object(git_command.subprocess, "Popen", capture):
        git_command.run(tmp_path, "stash", "list", check=False)
    assert seen.get("LC_ALL") == "C"


class _HungGit:
    """Popen stand-in for a git stuck past the timeout.

    The first communicate() times out (creating *lock* if given); terminate() exits it, unless
    *ignores_term*, where only kill() reaps it.
    """

    def __init__(self, *, lock: pathlib.Path | None = None, ignores_term: bool = False) -> None:
        self.lock = lock
        self.ignores_term = ignores_term
        self.calls: list[str] = []

    def communicate(
        self, input: bytes | None = None, timeout: float | None = None
    ) -> tuple[bytes, bytes]:
        if "kill" in self.calls:
            return b"", b""
        if "terminate" in self.calls:
            if self.ignores_term:
                raise subprocess.TimeoutExpired(cmd="git", timeout=timeout or 0)
            return b"", b""
        if self.lock is not None:
            self.lock.write_text("", encoding="utf-8")
        raise subprocess.TimeoutExpired(cmd="git", timeout=timeout or 0)

    def terminate(self) -> None:
        self.calls.append("terminate")

    def kill(self) -> None:
        self.calls.append("kill")


def _hang_the_op_only(fake: _HungGit) -> object:
    """A Popen replacement that hangs only the git op, not the runner's probes or file command."""
    real = git_command.subprocess.Popen
    probes = {"--get-regexp", "--show-toplevel", "/bin/sh"}  # driver names, work tree, lock

    def fake_popen(*a: object, **k: object) -> object:
        argv = a[0] if a else k.get("args", [])
        if isinstance(argv, (list, tuple)) and probes & {str(x) for x in argv}:
            return real(*a, **k)  # pyrefly: ignore[no-matching-overload]
        return fake

    return fake_popen


def test_timeout_terminates_first_and_leaves_a_survivor_lock(tmp_path: pathlib.Path) -> None:
    """A timed-out git gets SIGTERM, whose handler removes its lockfiles; SIGKILL follows.

    After a graceful TERM exit a lock still on disk is a concurrent git's, so nothing is deleted.
    """
    _init_repo(tmp_path)
    lock = tmp_path / ".git" / "index.lock"
    fake = _HungGit(lock=lock)

    fake_popen = _hang_the_op_only(fake)

    with (
        mock.patch.object(git_command.subprocess, "Popen", fake_popen),
        pytest.raises(errors.GitError, match="timed out"),
    ):
        git_command.run(tmp_path, "commit", "-m", "x", check=False)
    assert fake.calls == ["terminate"]  # graceful exit: never escalated to KILL
    assert lock.exists()  # a survivor lock after TERM is not ours to delete


def test_timeout_keeps_a_preexisting_index_lock(tmp_path: pathlib.Path) -> None:
    """A lock that predates the timed-out git is a concurrent git's and stays, even on SIGKILL."""
    _init_repo(tmp_path)
    lock = tmp_path / ".git" / "index.lock"
    lock.write_text("held by a concurrent git\n", encoding="utf-8")
    fake = _HungGit(ignores_term=True)

    fake_popen = _hang_the_op_only(fake)

    with (
        mock.patch.object(git_command.subprocess, "Popen", fake_popen),
        pytest.raises(errors.GitError, match="timed out"),
    ):
        git_command.run(tmp_path, "status", check=False)
    assert lock.exists()  # never ours to delete


@pytest.mark.parametrize("preexisting", [True, False], ids=["before-start", "during-command"])
def test_timeout_on_a_temporary_index_preserves_the_real_index_lock(
    tmp_path: pathlib.Path, preexisting: bool
) -> None:
    """A killed temporary-index command cannot own a real-index lock created by another git."""
    _init_repo(tmp_path)
    lock = tmp_path / ".git" / "index.lock"
    if preexisting:
        lock.write_text("held by another git\n", encoding="utf-8")
    fake = _HungGit(lock=None if preexisting else lock, ignores_term=True)
    index = str(tmp_path / "review-index")
    env_extra = {"GIT_INDEX_FILE": index}
    with (
        mock.patch.object(git_command.subprocess, "Popen", _hang_the_op_only(fake)),
        pytest.raises(errors.GitError, match="timed out"),
    ):
        git_command.run(tmp_path, "add", "-N", ".", env_extra=env_extra)
    assert lock.exists()
    assert lock.read_text(encoding="utf-8") == ("held by another git\n" if preexisting else "")


def test_timeout_clears_the_lock_its_own_child_created(tmp_path: pathlib.Path) -> None:
    """A child that ignores TERM is killed, and a lock that appeared under it is cleared."""
    _init_repo(tmp_path)
    lock = tmp_path / ".git" / "index.lock"
    fake = _HungGit(lock=lock, ignores_term=True)

    fake_popen = _hang_the_op_only(fake)

    with (
        mock.patch.object(git_command.subprocess, "Popen", fake_popen),
        pytest.raises(errors.GitError, match="timed out"),
    ):
        git_command.run(tmp_path, "commit", "-m", "x", check=False)
    assert fake.calls == ["terminate", "kill"]  # TERM tried before KILL
    assert not lock.exists()  # the dead child's own lock is cleared


def test_stuck_lock_cleanup_gets_only_the_term_grace(tmp_path: pathlib.Path) -> None:
    """A stuck unlink after SIGKILL must not double the wait or mask the git timeout."""
    _init_repo(tmp_path)
    lock = tmp_path / ".git/index.lock"
    fake = _HungGit(lock=lock, ignores_term=True)
    query = git_policy.fixed_query
    waits: list[float | None] = []

    def stuck(
        argv: Sequence[str],
        *,
        timeout: float | None,
        cwd: pathlib.Path | None = None,
        repo: pathlib.Path | None = None,
    ) -> subprocess.CompletedProcess[str]:
        if argv[0] == "/bin/sh":
            assert repo == tmp_path
            waits.append(timeout)
            raise subprocess.TimeoutExpired(argv, timeout or 0)
        return query(argv, timeout=timeout, cwd=cwd, repo=repo)

    with (
        mock.patch.object(git_policy, "start", return_value=fake),
        mock.patch.object(git_policy, "fixed_query", stuck),
    ):
        with pytest.raises(errors.GitTimeoutError, match="git status timed out after 120s"):
            git_command.run(tmp_path, "status")
        with pytest.raises(errors.GitTimeoutError, match="within 120s"):
            git_command.file_command(tmp_path, "true")
    assert fake.calls == ["terminate", "kill"]
    assert lock.exists()
    assert waits == [5.0, 120.0]


def test_find_stash_missing_returns_none(tmp_path: pathlib.Path) -> None:
    _init_repo(tmp_path)
    assert ref_read.find_stash(tmp_path, worktree_ops.auto_stash_message("nope")) is None


def test_restore_stash_survives_index_shift_after_lookup(tmp_path: pathlib.Path) -> None:
    """The stash entry is applied and dropped by its sha, resolved fresh at drop time.

    A stash pushed after the lookup shifts every stash@{N}.
    """
    _init_repo(tmp_path)
    _stash_change(
        tmp_path, "pre.txt", "pre-run work\n", worktree_ops.auto_stash_message("sunny-otter-AAA111")
    )
    entry = ref_read.find_stash(tmp_path, worktree_ops.auto_stash_message("sunny-otter-AAA111"))
    assert entry is not None and entry.ref == "stash@{0}"
    # A stash pushed after the lookup makes the recorded position point at someone else's work.
    _stash_change(tmp_path, "mid.txt", "mid work\n", "pushed after lookup")
    assert worktree_ops.restore_stash(tmp_path, entry) is True
    assert (tmp_path / "pre.txt").read_text(encoding="utf-8") == "pre-run work\n"
    assert (tmp_path / "mid.txt").read_text(encoding="utf-8") == ""  # the other stash stays a stash
    listing = subprocess.run(
        ["git", "-C", str(tmp_path), "stash", "list"], capture_output=True, text=True, check=True
    ).stdout
    assert "pushed after lookup" in listing
    assert "agent6 auto-stash" not in listing  # ours was dropped, by identity


def _commit_file(repo: pathlib.Path, name: str, content: str, msg: str) -> str:
    (repo / name).write_text(content, encoding="utf-8")
    subprocess.run(["git", "-C", str(repo), "add", "-A"], check=True)
    subprocess.run(["git", "-C", str(repo), "commit", "-q", "-m", msg], check=True)
    return status_read.status(repo).head_sha


def test_plumb_merge_preserves_the_checkout_medium(tmp_path: pathlib.Path) -> None:
    """A no-ff merge is pure ref plumbing: a two-parent commit and the index brought forward.

    A worktree already holding the run's files is no obstacle, and `git status` shows no phantom
    dirt.
    """
    _init_repo(tmp_path)
    base = status_read.status(tmp_path).head_sha
    run_tip = _child_commit(tmp_path, base, "feat.txt", "x\n")
    subprocess.run(
        ["git", "-C", str(tmp_path), "update-ref", "refs/agent6/r1", run_tip], check=True
    )
    (tmp_path / "feat.txt").write_text("x\n", encoding="utf-8")  # worktree carries the work

    res = merge_ops.plumb_merge(
        tmp_path,
        "main",
        "refs/agent6/r1",
        method="merge",
        message="Merge refs/agent6/r1",
        identity=git_read.CommitIdentity(trailer="Assisted-by: agent6:m1"),
    )
    assert not res.conflicted
    assert _rev(tmp_path, "main") == res.merged_sha
    parents = subprocess.run(
        ["git", "-C", str(tmp_path), "log", "-1", "--format=%P", res.merged_sha],
        capture_output=True,
        text=True,
        check=True,
    ).stdout.split()
    assert parents == [base, run_tip]
    head_msg = subprocess.run(
        ["git", "-C", str(tmp_path), "log", "-1", "--format=%B", res.merged_sha],
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    assert head_msg.count("Assisted-by: agent6:m1") == 1
    assert status_read.status(tmp_path).is_clean  # main is checked out: index brought forward


def test_a_merge_stamp_stops_holding_once_the_run_commits_past_it(tmp_path: pathlib.Path) -> None:
    """The run's record is its chain, so a branchless run's later commits are not called merged."""
    _init_repo(tmp_path)
    base = status_read.status(tmp_path).head_sha
    tip = _child_commit(tmp_path, base, "a.txt", "one\n")
    subprocess.run(
        ["git", "-C", str(tmp_path), "update-ref", ref_read.chain_ref_for("branchless1"), tip],
        check=True,
    )

    assert ref_read.merge_stamp_holds(tmp_path, "branchless1", "", tip)

    later = _child_commit(tmp_path, tip, "b.txt", "two\n")
    subprocess.run(
        ["git", "-C", str(tmp_path), "update-ref", ref_read.chain_ref_for("branchless1"), later],
        check=True,
    )

    assert not ref_read.merge_stamp_holds(tmp_path, "branchless1", "", tip)
    # No chain and no branch (`sessions prune` took both): the claim stands.
    assert ref_read.merge_stamp_holds(tmp_path, "gone-run111", "", tip)


def test_a_merge_stamp_on_the_chain_holds_through_an_operator_commit_on_the_branch(
    tmp_path: pathlib.Path,
) -> None:
    """The stamp names the chain tip a merge took, so the listing accepts either tip as merged."""
    _init_repo(tmp_path)
    base = status_read.status(tmp_path).head_sha
    chain = _child_commit(tmp_path, base, "a.txt", "one\n")
    subprocess.run(
        ["git", "-C", str(tmp_path), "update-ref", ref_read.chain_ref_for("stamped1"), chain],
        check=True,
    )
    own = _child_commit(tmp_path, chain, "b.txt", "two\n")
    subprocess.run(
        ["git", "-C", str(tmp_path), "update-ref", "refs/heads/agent6/stamped1", own], check=True
    )

    assert ref_read.merge_stamp_holds(tmp_path, "stamped1", "agent6/stamped1", chain)
    assert ref_read.merge_stamp_holds(tmp_path, "stamped1", "agent6/stamped1", own)
    assert not ref_read.merge_stamp_holds(tmp_path, "stamped1", "agent6/stamped1", base)


def test_plumb_merge_names_the_files_the_checkout_kept_its_own_version_of(
    tmp_path: pathlib.Path,
) -> None:
    """The merge brings a checked-out file forward only where it still matches the branch.

    An operator's edit survives; the run's own checkout, already at the merged content, is named by
    nothing.
    """
    _init_repo(tmp_path)
    base = status_read.status(tmp_path).head_sha
    run_tip = _child_commit(tmp_path, base, "feat.txt", "the run's line\n")
    subprocess.run(
        ["git", "-C", str(tmp_path), "update-ref", "refs/agent6/r1", run_tip], check=True
    )
    (tmp_path / "feat.txt").write_text("a third version, the operator's\n", encoding="utf-8")

    res = merge_ops.plumb_merge(tmp_path, "main", "refs/agent6/r1", method="squash", message="m")

    assert res.left_behind == ("feat.txt",)
    assert (tmp_path / "feat.txt").read_text(
        encoding="utf-8"
    ) == "a third version, the operator's\n"

    # The same merge onto a checkout that holds the run's own work: nothing kept.
    second_tip = _child_commit(tmp_path, res.merged_sha, "next.txt", "y\n")
    subprocess.run(
        ["git", "-C", str(tmp_path), "update-ref", "refs/agent6/r2", second_tip], check=True
    )
    (tmp_path / "next.txt").write_text("y\n", encoding="utf-8")
    assert (
        merge_ops.plumb_merge(
            tmp_path, "main", "refs/agent6/r2", method="squash", message="m"
        ).left_behind
        == ()
    )


def test_add_worktree_is_detached_shares_refs_and_is_removed_alone(tmp_path: pathlib.Path) -> None:
    """`add_worktree`, `git_common_dir` and `remove_worktree` manage a detached linked worktree.

    The worktree's refs are the repository's own; `remove_worktree` deletes it with its record only,
    so the record of another worktree whose directory is missing survives, and refuses a directory
    that is not a linked worktree.
    """
    import shutil

    repo = tmp_path / "repo"
    _init_repo(repo)
    base = _rev(repo, "HEAD")
    (repo / "README.md").write_text("later\n", encoding="utf-8")
    subprocess.run(["git", "-C", str(repo), "commit", "-qam", "second"], check=True)
    wt = tmp_path / "wt"

    worktree_ops.add_worktree(repo, wt, base)
    assert (wt / ".git").is_file()
    assert _rev(wt, "HEAD") == base
    assert (wt / "README.md").read_text(encoding="utf-8") == "hi\n"
    assert ref_read.git_common_dir(wt) == (repo / ".git").resolve()
    (wt / "new.txt").write_text("n\n", encoding="utf-8")
    sha = merge_ops.chain_commit(wt, "step", ref="refs/agent6/w/head", fallback_parent=base)
    assert sha is not None and _rev(repo, "refs/agent6/w/head") == sha
    assert (
        _rev(repo, "HEAD") != base and status_read.status(repo).is_clean
    )  # the main checkout: untouched

    other = tmp_path / "other"
    worktree_ops.add_worktree(repo, other, base)
    shutil.rmtree(other)  # missing, its record kept: not agent6's to prune
    plain = tmp_path / "plain"
    plain.mkdir()
    (plain / ".git").write_text("gitdir: /nowhere/.git/worktrees/x\n", encoding="utf-8")

    assert worktree_ops.remove_worktree(repo, plain) is False
    assert (plain / ".git").is_file()
    assert worktree_ops.remove_worktree(repo, wt) is True
    assert not wt.exists()
    listed = subprocess.run(
        ["git", "-C", str(repo), "worktree", "list", "--porcelain"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    assert str(wt) not in listed
    assert str(other) in listed


def test_plumb_merge_from_a_linked_worktree_brings_the_main_checkout_forward(
    tmp_path: pathlib.Path,
) -> None:
    """A merge run from a linked worktree brings the main checkout forward, not the worktree.

    The main checkout has the target checked out; skipping it leaves a phantom staged reversal
    there.
    """
    repo = tmp_path / "repo"
    _init_repo(repo)
    base = _rev(repo, "HEAD")
    run_tip = _child_commit(repo, base, "feat.txt", "x\n")
    subprocess.run(["git", "-C", str(repo), "update-ref", "refs/agent6/r1", run_tip], check=True)
    wt = tmp_path / "wt"
    worktree_ops.add_worktree(repo, wt, base)

    res = merge_ops.plumb_merge(wt, "main", "refs/agent6/r1", method="merge", message="Merge")
    assert not res.conflicted
    assert _rev(repo, "main") == res.merged_sha
    assert (repo / "feat.txt").read_text(encoding="utf-8") == "x\n"
    assert status_read.status(repo).is_clean
    assert not (wt / "feat.txt").exists()  # the worktree is not the target's checkout


def test_plumb_merge_conflict_moves_nothing(tmp_path: pathlib.Path) -> None:
    _init_repo(tmp_path)
    base = status_read.status(tmp_path).head_sha
    theirs = _child_commit(tmp_path, base, "README.md", "run change\n")
    _commit_file(tmp_path, "README.md", "main change\n", "main edit")  # same line
    main_tip = status_read.status(tmp_path).head_sha
    res = merge_ops.plumb_merge(tmp_path, "main", theirs, method="merge", message=None)
    assert res.conflicted
    # The conflicted paths only; merge-tree's informational lines follow a blank line and stay out.
    assert res.conflicts == ("README.md",)
    assert _rev(tmp_path, "main") == main_tip  # nothing moved
    assert (tmp_path / "README.md").read_text(encoding="utf-8") == "main change\n"


def test_plumb_merge_ff_only_moves_the_ref_and_refuses_divergence(tmp_path: pathlib.Path) -> None:
    _init_repo(tmp_path)
    base = status_read.status(tmp_path).head_sha
    theirs = _child_commit(tmp_path, base, "feat.txt", "x\n")
    (tmp_path / "feat.txt").write_text("x\n", encoding="utf-8")
    res = merge_ops.plumb_merge(tmp_path, "main", theirs, method="ff_only")
    assert res.merged_sha == theirs == _rev(tmp_path, "main")
    assert status_read.status(tmp_path).is_clean

    diverged = _child_commit(tmp_path, base, "other.txt", "y\n")
    with pytest.raises(errors.GitError):
        merge_ops.plumb_merge(tmp_path, "main", diverged, method="ff_only")
    assert _rev(tmp_path, "main") == theirs  # a refused ff_only moves nothing


def test_plumb_merge_squash_is_one_commit_and_noop_when_contained(tmp_path: pathlib.Path) -> None:
    _init_repo(tmp_path)
    base = status_read.status(tmp_path).head_sha
    step1 = _child_commit(tmp_path, base, "a.txt", "a\n")
    step2 = _child_commit(tmp_path, step1, "b.txt", "b\n")
    for name, content in (("a.txt", "a\n"), ("b.txt", "b\n")):
        (tmp_path / name).write_text(content, encoding="utf-8")
    res = merge_ops.plumb_merge(
        tmp_path,
        "main",
        step2,
        method="squash",
        message="the task",
        identity=git_read.CommitIdentity(trailer="Assisted-by: agent6:m1"),
    )
    assert not res.conflicted
    parents = subprocess.run(
        ["git", "-C", str(tmp_path), "log", "-1", "--format=%P", res.merged_sha],
        capture_output=True,
        text=True,
        check=True,
    ).stdout.split()
    assert parents == [base]  # ONE commit, single parent
    assert status_read.status(tmp_path).is_clean
    # Merging the same rev again is a clean no-op returning the unchanged tip.
    again = merge_ops.plumb_merge(tmp_path, "main", step2, method="squash", message="again")
    assert again.merged_sha == res.merged_sha and not again.conflicted


def test_plumb_merge_preserves_the_operators_own_staging(tmp_path: pathlib.Path) -> None:
    """Index entries the operator staged survive the bring-forward; only old-tip entries move."""
    _init_repo(tmp_path)
    base = status_read.status(tmp_path).head_sha
    theirs = _child_commit(tmp_path, base, "feat.txt", "x\n")
    (tmp_path / "feat.txt").write_text("x\n", encoding="utf-8")
    (tmp_path / "README.md").write_text("operator wip\n", encoding="utf-8")
    subprocess.run(["git", "-C", str(tmp_path), "add", "README.md"], check=True)
    res = merge_ops.plumb_merge(tmp_path, "main", theirs, method="squash", message="merge")
    assert not res.conflicted
    staged = subprocess.run(
        ["git", "-C", str(tmp_path), "diff", "--cached", "--name-only"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout.split()
    assert staged == ["README.md"]  # their staging intent, nothing else


_SPARSE = [["--cone", "a"], ["--no-cone", "/a/", "/README.md"]]


def _sparse_checkout_with_a_file_put_back(path: pathlib.Path, patterns: list[str]) -> str:
    """Make a sparse checkout of `a/` that still holds `b/y.txt`, and return its HEAD."""
    _init_repo(path)
    head = ""
    for name in ("a/x.txt", "b/y.txt", "b/z.txt"):
        (path / name).parent.mkdir(exist_ok=True)
        head = _commit_file(path, name, f"{name}\n", f"add {name}")
    subprocess.run(["git", "-C", str(path), "sparse-checkout", "set", *patterns], check=True)
    (path / "b").mkdir(exist_ok=True)
    (path / "b" / "y.txt").write_text("b/y.txt\n", encoding="utf-8")
    subprocess.run(
        ["git", "-C", str(path), "update-index", "--no-skip-worktree", "b/y.txt"], check=True
    )
    return head


@pytest.mark.parametrize("patterns", _SPARSE)
def test_plumb_merge_on_a_sparse_checkout_moves_only_the_files_it_changed(
    tmp_path: pathlib.Path, patterns: list[str]
) -> None:
    """A merge on a sparse checkout deleted a tracked file present outside the patterns."""
    base = _sparse_checkout_with_a_file_put_back(tmp_path, patterns)
    theirs = _child_commit(tmp_path, base, "README.md", "run edit\n")

    res = merge_ops.plumb_merge(tmp_path, "main", theirs, method="squash", message="merge")

    assert res.left_behind == ()
    assert (tmp_path / "README.md").read_text(encoding="utf-8") == "run edit\n"
    assert (tmp_path / "b" / "y.txt").read_text(encoding="utf-8") == "b/y.txt\n"
    assert not (tmp_path / "b" / "z.txt").exists()
    status = subprocess.run(
        ["git", "-C", str(tmp_path), "status", "--porcelain"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    assert status == ""


@pytest.mark.parametrize("patterns", _SPARSE)
def test_sync_worktree_on_a_sparse_checkout_keeps_the_files_both_trees_hold(
    tmp_path: pathlib.Path, patterns: list[str]
) -> None:
    """A chain merge or an undo on a sparse checkout deleted a file its two trees agree on."""
    base = _sparse_checkout_with_a_file_put_back(tmp_path, patterns)
    theirs = _child_commit(tmp_path, base, "README.md", "run edit\n")

    git_ops.sync_worktree(tmp_path, base, theirs)

    assert (tmp_path / "README.md").read_text(encoding="utf-8") == "run edit\n"
    assert (tmp_path / "b" / "y.txt").read_text(encoding="utf-8") == "b/y.txt\n"
    assert not (tmp_path / "b" / "z.txt").exists()


def test_clone_repo_local_clone(tmp_path: pathlib.Path) -> None:
    origin = tmp_path / "origin"
    origin.mkdir()
    _init_repo(origin)
    dest = tmp_path / "clone"
    worktree_ops.clone_repo(origin, dest)
    assert (dest / "README.md").read_text(encoding="utf-8") == "hi\n"
    assert status_read.status(dest).head_sha == status_read.status(origin).head_sha


def test_clone_repo_raises_on_existing_dest(tmp_path: pathlib.Path) -> None:
    origin = tmp_path / "origin"
    origin.mkdir()
    _init_repo(origin)
    dest = tmp_path / "clone"
    dest.mkdir()
    (dest / "occupied.txt").write_text("x\n", encoding="utf-8")
    with pytest.raises(errors.GitError):
        worktree_ops.clone_repo(origin, dest)


def test_fetch_branch_imports_the_branch_from_the_path(tmp_path: pathlib.Path) -> None:
    origin = tmp_path / "origin"
    origin.mkdir()
    _init_repo(origin)
    clone = tmp_path / "clone"
    worktree_ops.clone_repo(origin, clone)
    worktree_ops.create_branch(clone, "agent6/r1")
    _commit_file(clone, "feat.txt", "x\n", "add feat")
    worktree_ops.fetch_branch(
        origin, clone, "agent6/r1:agent6/r1", sender=jail_env.clone_jail(clone)
    )
    sha = subprocess.run(
        ["git", "-C", str(origin), "rev-parse", "refs/heads/agent6/r1"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()
    assert sha == status_read.status(clone).head_sha


def test_fetch_branch_refuses_non_ff_update(tmp_path: pathlib.Path) -> None:
    # A plain (unforced) refspec must not clobber an existing diverged branch.
    origin = tmp_path / "origin"
    origin.mkdir()
    _init_repo(origin)
    worktree_ops.create_branch(origin, "agent6/r1")
    _commit_file(origin, "ours.txt", "o\n", "origin r1")
    origin_sha = status_read.status(origin).head_sha
    worktree_ops.create_branch(origin, "main")
    clone = tmp_path / "clone"
    worktree_ops.clone_repo(origin, clone)
    subprocess.run(
        ["git", "-C", str(clone), "checkout", "-q", "-b", "agent6/r1", "main"], check=True
    )
    _commit_file(clone, "theirs.txt", "t\n", "clone r1")  # diverged from origin's r1
    with pytest.raises(errors.GitError):
        worktree_ops.fetch_branch(
            origin, clone, "agent6/r1:agent6/r1", sender=jail_env.clone_jail(clone)
        )
    kept = subprocess.run(
        ["git", "-C", str(origin), "rev-parse", "refs/heads/agent6/r1"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()
    assert kept == origin_sha  # origin's branch untouched


@pytest.mark.parametrize("ref", ["refs/agent6/machine-m1/head", "refs/notes/kept"])
def test_fetch_branch_refuses_a_non_ff_update_of_any_ref(tmp_path: pathlib.Path, ref: str) -> None:
    """An unforced fetch moved a diverged ref outside `refs/heads/`: its commits lost their ref."""
    origin = tmp_path / "origin"
    origin.mkdir()
    _init_repo(origin)
    worktree_ops.set_ref(origin, ref, "HEAD")
    clone = tmp_path / "clone"
    worktree_ops.clone_repo(origin, clone)
    worktree_ops.fetch_branch(clone, origin, f"{ref}:{ref}", sender=None)
    worktree_ops.set_ref(clone, ref, _commit_file(clone, "theirs.txt", "t\n", "clone work"))
    ours = _commit_file(origin, "ours.txt", "o\n", "origin work")
    worktree_ops.set_ref(origin, ref, ours)

    sender = jail_env.clone_jail(clone)
    with pytest.raises(errors.RefNotContainedError, match="refusing to move it") as refused:
        worktree_ops.fetch_branch(origin, clone, f"{ref}:{ref}", sender=sender)
    assert _rev(origin, ref) == ours
    # The refusal names the ref and both commits, and the fetch has brought the refused one.
    theirs = _rev(clone, ref)
    assert (refused.value.ref, refused.value.held, refused.value.fetched) == (ref, ours, theirs)
    assert _rev(origin, f"{theirs}^{{commit}}") == theirs
    # A `+` forces the move, and a ref the fetched commit contains moves without one.
    worktree_ops.fetch_branch(origin, clone, f"+{ref}:{ref}", sender=sender)
    assert _rev(origin, ref) == _rev(clone, ref)
    ahead = _commit_file(clone, "more.txt", "m\n", "more clone work")
    worktree_ops.set_ref(clone, ref, ahead)
    worktree_ops.fetch_branch(origin, clone, f"{ref}:{ref}", sender=sender)
    assert _rev(origin, ref) == ahead


def test_fetch_branch_leaves_a_checked_out_branch_alone(tmp_path: pathlib.Path) -> None:
    """A fetch into the branch a checkout is on would leave its index and files behind the ref."""
    origin = tmp_path / "origin"
    origin.mkdir()
    _init_repo(origin)
    clone = tmp_path / "clone"
    worktree_ops.clone_repo(origin, clone)
    _commit_file(clone, "feat.txt", "x\n", "add feat")
    origin_sha = status_read.status(origin).head_sha
    sender = jail_env.clone_jail(clone)
    with pytest.raises(errors.GitError, match="checked out"):
        worktree_ops.fetch_branch(origin, clone, "main:main", sender=sender)
    assert status_read.status(origin).head_sha == origin_sha
    # A session's mirror moves its own branch wherever it is checked out.
    worktree_ops.mirror_session(origin, clone, "refs/agent6/s/head", "main", sender=sender)
    assert status_read.status(origin).head_sha == status_read.status(clone).head_sha


def test_list_run_commits_oldest_first(tmp_path: pathlib.Path) -> None:
    _init_repo(tmp_path)
    base = status_read.status(tmp_path).head_sha
    worktree_ops.create_branch(tmp_path, "agent6/r1")
    _commit_file(tmp_path, "a.txt", "a\n", "agent6 turn 1: add a")
    _commit_file(tmp_path, "b.txt", "b\n", "agent6 turn 2: add b")
    rows = tree_read.list_run_commits(tmp_path, base, "agent6/r1")
    assert [r.subject for r in rows] == ["agent6 turn 1: add a", "agent6 turn 2: add b"]


def test_condense_strips_prefix_and_bullets(tmp_path: pathlib.Path) -> None:
    _init_repo(tmp_path)
    base = status_read.status(tmp_path).head_sha
    worktree_ops.create_branch(tmp_path, "agent6/r1")
    _commit_file(tmp_path, "a.txt", "a\n", "agent6 turn 1: add a")
    _commit_file(tmp_path, "b.txt", "b\n", "agent6 turn 2: add b")
    rows = tree_read.list_run_commits(tmp_path, base, "agent6/r1")
    message = commit_message.condense_commit_message(rows, subject="implement parse_url")
    assert message.splitlines()[0] == "implement parse_url"  # headline = the task
    assert "- add a" in message and "- add b" in message  # prefix stripped, bulleted


def test_condense_subject_is_first_clause_and_the_task_stays_out(tmp_path: pathlib.Path) -> None:
    """The subject is the task's first clause, capped at 72 characters; the rest stays out."""
    task = (
        "Add a --limit flag to runs list. Then update the parser help and add a "
        "focused unit test covering the newest-N slice and the argcomplete choices"
    )
    message = commit_message.condense_commit_message((), subject=task)
    assert message == "Add a --limit flag to runs list"


def test_condense_subject_truncates_a_clauseless_run_on_with_ellipsis(
    tmp_path: pathlib.Path,
) -> None:
    task = "make the thing " * 20  # 300 chars, no sentence break
    message = commit_message.condense_commit_message((), subject=task)
    subject = message.splitlines()[0]
    assert len(subject) <= 72 and subject.endswith("…")


def test_condense_subject_cuts_a_long_clause_at_a_word_boundary() -> None:
    """A subject over the limit ends on a whole word of the task, then the ellipsis.

    The cut fell at character 71, mid-word.
    """
    task = (
        "Rename every helper in textkit so the public names read as verbs and the private"
        " ones keep their leading underscore"
    )
    subject = commit_message.condense_commit_message((), subject=task).splitlines()[0]
    assert len(subject) <= 72 and subject.endswith("…")
    assert task.startswith(subject[:-1] + " ")


def test_condense_subject_ends_at_a_clause_inside_the_limit() -> None:
    """A long first sentence ends at its last clause inside 72 characters, whole and unmarked.

    The subject was the sentence cut mid-clause: `...calc/ops.py; div raises…`.
    """
    task = (
        "Add mul(a, b) and div(a, b) to calc/ops.py; div raises ZeroDivisionError with a clear"
        " message when b is 0. Add tests for both."
    )
    subject = commit_message.condense_commit_message((), subject=task).splitlines()[0]
    assert subject == "Add mul(a, b) and div(a, b) to calc/ops.py"


@pytest.mark.parametrize(
    "task",
    [
        "Add mul(a, b) and div(a, b) to calc/ops.py and raise ZeroDivisionError when b is 0",
        "Fix it, then rename every helper in textkit so the public names read as verbs",
    ],
    ids=["comma-in-parentheses", "clause-too-short"],
)
def test_condense_subject_cuts_a_word_without_a_usable_clause(task: str) -> None:
    """A comma inside parentheses is no clause end, nor is one before half the limit."""
    subject = commit_message.condense_commit_message((), subject=task).splitlines()[0]
    assert len(subject) <= 72 and subject.endswith("…")
    assert task.startswith(subject[:-1] + " ")


def test_condense_body_is_the_finish_summary_when_the_run_has_one() -> None:
    """The finish summary is the body, whole; the step bullets serve a run without one."""
    rows = (commit_message.CommitRow(sha="a" * 40, subject="agent6 turn 1: add a", message=""),)
    summary = "Added a.\n\nVerified with the unit tests."
    message = commit_message.condense_commit_message(rows, subject="do it", summary=summary)
    assert message == f"do it\n\n{summary}"
    assert commit_message.condense_commit_message(rows, subject="do it") == "do it\n\n- add a"


def test_conventional_subject_cuts_at_a_word_boundary() -> None:
    """A long summary behind the prefix is cut once, at a whole word."""
    summary = "rename every helper in textkit so the public names read as verbs and nouns stay"
    got = commit_message.conventional_commit_subject([("M", "src/pkg/a.py")], summary=summary)
    assert len(got) <= 72 and got.endswith("…") and got.count("…") == 1
    assert f"fix(a): {summary}".startswith(got[:-1] + " ")


def test_condense_subject_drops_only_a_markdown_heading_mark() -> None:
    """A TASK.md task's `# Title` marks are dropped from the squash headline; a bare `#` stays."""
    assert (
        commit_message.condense_commit_message((), subject="# Fix the parser\n\nMore detail")
        == "Fix the parser"
    )
    assert commit_message.condense_commit_message((), subject="#include <stdio.h> fails") == (
        "#include <stdio.h> fails"
    )


def test_render_commit_trailer_joins_the_code_writers() -> None:
    assert commit_message.render_commit_trailer("", models=("m",)) is None
    got = commit_message.render_commit_trailer("Assisted-by: agent6:{model}", models=("m1",))
    assert got == "Assisted-by: agent6:m1"
    # Contributing models join first-seen, deduplicated, blanks dropped; the worker stays first.
    got = commit_message.render_commit_trailer(
        "Assisted-by: agent6:{model}", models=("m1", "", "m2", "m1")
    )
    assert got == "Assisted-by: agent6:m1, m2"


def test_diff_of_non_utf8_file_does_not_crash(tmp_path: pathlib.Path) -> None:
    # A latin-1 text file put non-UTF-8 bytes in the diff, and the strict decode raised mid-run.
    _init_repo(tmp_path)
    base = status_read.status(tmp_path).head_sha
    (tmp_path / "latin1.txt").write_bytes(b"caf\xe9 au lait\n")
    subprocess.run(["git", "-C", str(tmp_path), "add", "-A"], check=True)
    subprocess.run(["git", "-C", str(tmp_path), "commit", "-q", "-m", "add latin1"], check=True)
    sha = status_read.status(tmp_path).head_sha

    since = tree_read.diff_since(tmp_path, base)
    assert "latin1.txt" in since  # the diff was produced, not dropped to a crash
    shown = tree_read.commit_diff(tmp_path, sha)
    assert "latin1.txt" in shown


def test_list_run_commits_preserves_body_with_separator_bytes(tmp_path: pathlib.Path) -> None:
    _init_repo(tmp_path)
    base = status_read.status(tmp_path).head_sha
    worktree_ops.create_branch(tmp_path, "agent6/r1")
    body = "line A \x1f mid \x1e end\n\nCo-authored-by: Op <op@x>"
    _commit_file(tmp_path, "a.txt", "a\n", f"agent6 turn 1: add a\n\n{body}")
    rows = tree_read.list_run_commits(tmp_path, base, "agent6/r1")
    assert len(rows) == 1  # \x1e in the body did not split it into two records
    assert "Co-authored-by: Op <op@x>" in rows[0].message  # \x1f did not truncate the body


def test_conventional_subject_derives_type_and_scope() -> None:
    # All test files -> test; the scope is the common first dir under src/, else the top-level dir.
    assert commit_message.conventional_commit_subject(
        [("M", "tests/unit/test_a.py"), ("M", "tests/unit/test_b.py")],
        summary="cover the resolver",
    ).startswith("test(unit): cover the resolver")
    # All docs -> docs.
    assert commit_message.conventional_commit_subject(
        [("M", "docs/config.md"), ("M", "README.md")], summary="explain the lock"
    ).startswith("docs: explain the lock")
    # An added source file -> feat, scoped by the package dir.
    got = commit_message.conventional_commit_subject(
        [("A", "src/agent6/config/write.py"), ("M", "src/agent6/config/model.py")],
        summary="one write path",
    )
    assert got == "feat(config): one write path"
    # Modified-only source -> fix.
    got = commit_message.conventional_commit_subject(
        [("M", "src/agent6/vcs/git/ops.py")], summary="Trailer emitted once."
    )
    assert got == "fix(vcs): trailer emitted once"
    # No changes at all still yields a valid subject.
    assert commit_message.conventional_commit_subject([], summary="tidy") == "chore: tidy"


def _rev(path: pathlib.Path, ref: str) -> str:
    return subprocess.run(
        ["git", "-C", str(path), "rev-parse", ref], capture_output=True, text=True, check=True
    ).stdout.strip()


def _show(path: pathlib.Path, blob: str) -> str:
    return subprocess.run(
        ["git", "-C", str(path), "show", blob], capture_output=True, text=True, check=True
    ).stdout


def test_chain_commit_touches_no_head_index_or_checkout(tmp_path: pathlib.Path) -> None:
    """The detached chain records commits without moving HEAD, the shared index or the checkout.

    The run commits to refs/agent6/<id> while the operator's staged change survives
    byte-for-byte.
    """
    _init_repo(tmp_path)
    head0 = _rev(tmp_path, "HEAD")
    (tmp_path / "b.txt").write_text("two\n", encoding="utf-8")
    (tmp_path / "README.md").write_text("edited\n", encoding="utf-8")
    subprocess.run(["git", "-C", str(tmp_path), "add", "README.md"], check=True)

    sha = merge_ops.chain_commit(
        tmp_path,
        "agent6 turn 1",
        ref="refs/agent6/t1",
        fallback_parent=head0,
        also_branch="agent6/t1",
    )
    assert sha is not None
    assert _rev(tmp_path, "refs/agent6/t1") == sha == _rev(tmp_path, "agent6/t1")
    assert _rev(tmp_path, f"{sha}^") == head0
    assert _rev(tmp_path, "HEAD") == head0  # HEAD never moves
    staged = subprocess.run(
        ["git", "-C", str(tmp_path), "diff", "--cached", "--name-only"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout.split()
    assert staged == ["README.md"]  # the operator's staged set is untouched
    tree = subprocess.run(
        ["git", "-C", str(tmp_path), "ls-tree", "--name-only", sha],
        capture_output=True,
        text=True,
        check=True,
    ).stdout.split()
    assert "b.txt" in tree and "README.md" in tree


def test_chain_commit_brings_a_checked_out_run_branch_index_forward(tmp_path: pathlib.Path) -> None:
    """Moving a checked-out run branch advances its clean index with the ref."""
    _init_repo(tmp_path)
    base = _rev(tmp_path, "HEAD")
    worktree_ops.create_branch(tmp_path, "agent6/r1")
    (tmp_path / "README.md").write_text("run\n", encoding="utf-8")

    sha = merge_ops.chain_commit(
        tmp_path,
        "step",
        ref="refs/agent6/r1/head",
        fallback_parent=base,
        also_branch="agent6/r1",
    )

    assert sha == _rev(tmp_path, "HEAD")
    assert status_read.status(tmp_path).is_clean


def test_chain_merge_adds_a_child_to_a_checked_out_run_branch(tmp_path: pathlib.Path) -> None:
    """Merging a child onto the checked-out run branch leaves a clean status.

    The worktree sync runs before the branch's index and worktree move, or it refuses to overwrite
    the moved file.
    """
    _init_repo(tmp_path)
    base = _rev(tmp_path, "HEAD")
    worktree_ops.create_branch(tmp_path, "agent6/r1")
    (tmp_path / "README.md").write_text("run\n", encoding="utf-8")
    tip = merge_ops.chain_commit(
        tmp_path, "step", ref="refs/agent6/r1/head", fallback_parent=base, also_branch="agent6/r1"
    )
    assert tip is not None
    child_dir = tmp_path.parent / "child"
    subprocess.run(
        ["git", "-C", str(tmp_path), "worktree", "add", "-q", str(child_dir), "-b", "child", tip],
        check=True,
    )
    (child_dir / "child.txt").write_text("child\n", encoding="utf-8")
    subprocess.run(["git", "-C", str(child_dir), "add", "child.txt"], check=True)
    subprocess.run(["git", "-C", str(child_dir), "commit", "-q", "-m", "child"], check=True)
    merge_rev = _rev(child_dir, "HEAD")

    sha = merge_ops.chain_merge(
        tmp_path, merge_rev, "merge child", ref="refs/agent6/r1/head", also_branch="agent6/r1"
    )

    assert sha is not None
    assert sha == _rev(tmp_path, "HEAD")
    assert (tmp_path / "child.txt").read_text(encoding="utf-8") == "child\n"
    assert status_read.status(tmp_path).is_clean


def test_chain_commit_skips_identical_trees_and_survives_branch_switches(
    tmp_path: pathlib.Path,
) -> None:
    """An unchanged worktree records None; the chain keeps its parentage across a branch switch."""
    _init_repo(tmp_path)
    head0 = _rev(tmp_path, "HEAD")
    (tmp_path / "b.txt").write_text("two\n", encoding="utf-8")
    s1 = merge_ops.chain_commit(
        tmp_path, "agent6 turn 1", ref="refs/agent6/t1", fallback_parent=head0
    )
    assert s1 is not None
    assert (
        merge_ops.chain_commit(
            tmp_path, "agent6 turn 2", ref="refs/agent6/t1", fallback_parent=None
        )
        is None
    )

    subprocess.run(["git", "-C", str(tmp_path), "checkout", "-q", "-b", "model-branch"], check=True)
    (tmp_path / "c.txt").write_text("three\n", encoding="utf-8")
    s2 = merge_ops.chain_commit(
        tmp_path, "agent6 turn 3", ref="refs/agent6/t1", fallback_parent=None
    )
    assert s2 is not None
    assert _rev(tmp_path, f"{s2}^") == s1
    branch = subprocess.run(
        ["git", "-C", str(tmp_path), "rev-parse", "--abbrev-ref", "HEAD"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()
    assert branch == "model-branch"


def test_chain_commit_root_and_trailer(tmp_path: pathlib.Path) -> None:
    """No ref and no fallback makes a root commit, and the identity trailer appears once."""
    _init_repo(tmp_path)
    (tmp_path / "b.txt").write_text("two\n", encoding="utf-8")
    sha = merge_ops.chain_commit(
        tmp_path,
        "agent6 turn 1",
        ref="refs/agent6/t2",
        fallback_parent=None,
        identity=git_read.CommitIdentity(name="A", email="a@a", trailer="Assisted-by: agent6:m1"),
    )
    assert sha is not None
    body = subprocess.run(
        ["git", "-C", str(tmp_path), "log", "-1", "--format=%B%P", sha],
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    assert body.count("Assisted-by: agent6:m1") == 1
    assert body.strip().endswith("m1")  # %P empty: a root commit has no parent


def _child_commit(path: pathlib.Path, parent: str, name: str, content: str) -> str:
    """Return a commit adding a file on top of a parent, built with plumbing only."""
    env = dict(os.environ, GIT_INDEX_FILE=str(path / ".git" / "child-index"))
    blob = subprocess.run(
        ["git", "-C", str(path), "hash-object", "-w", "--stdin"],
        input=content,
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()
    subprocess.run(["git", "-C", str(path), "read-tree", parent], env=env, check=True)
    subprocess.run(
        ["git", "-C", str(path), "update-index", "--add", "--cacheinfo", f"100644,{blob},{name}"],
        env=env,
        check=True,
    )
    tree = subprocess.run(
        ["git", "-C", str(path), "write-tree"], env=env, capture_output=True, text=True, check=True
    ).stdout.strip()
    return subprocess.run(
        ["git", "-C", str(path), "commit-tree", tree, "-p", parent, "-m", f"child: {name}"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()


def test_chain_merge_records_the_child_and_syncs_the_worktree(tmp_path: pathlib.Path) -> None:
    """A clean child merge creates a two-parent chain commit with the child's files checked out.

    HEAD and the operator's checkout stay untouched; an already-contained rev is a no-op returning
    the tip.
    """
    _init_repo(tmp_path)
    head0 = _rev(tmp_path, "HEAD")
    (tmp_path / "b.txt").write_text("two\n", encoding="utf-8")
    s1 = merge_ops.chain_commit(
        tmp_path, "agent6 turn 1", ref="refs/agent6/t3", fallback_parent=head0
    )
    assert s1 is not None
    child = _child_commit(tmp_path, head0, "c.txt", "child\n")

    merged = merge_ops.chain_merge(tmp_path, child, "merge child", ref="refs/agent6/t3")
    assert merged is not None and merged not in (s1, child)
    assert _rev(tmp_path, "refs/agent6/t3") == merged
    parents = subprocess.run(
        ["git", "-C", str(tmp_path), "log", "-1", "--format=%P", merged],
        capture_output=True,
        text=True,
        check=True,
    ).stdout.split()
    assert parents == [s1, child]
    assert (tmp_path / "c.txt").read_text(encoding="utf-8") == "child\n"
    assert (tmp_path / "b.txt").read_text(encoding="utf-8") == "two\n"
    assert _rev(tmp_path, "HEAD") == head0
    assert merge_ops.chain_merge(tmp_path, head0, "again", ref="refs/agent6/t3") == merged


def test_chain_merge_syncs_a_file_the_child_modified(tmp_path: pathlib.Path) -> None:
    """A child that edits an existing file merges and the worktree shows the edit.

    The temp index carries no stat data, and `read-tree -m -u` refuses an entry it cannot prove up
    to date.
    """
    _init_repo(tmp_path)
    head0 = _rev(tmp_path, "HEAD")
    (tmp_path / "b.txt").write_text("two\n", encoding="utf-8")
    s1 = merge_ops.chain_commit(
        tmp_path, "agent6 turn 1", ref="refs/agent6/t5", fallback_parent=head0
    )
    assert s1 is not None
    child = _child_commit(tmp_path, head0, "README.md", "hi\nchild edit\n")

    merged = merge_ops.chain_merge(tmp_path, child, "merge child", ref="refs/agent6/t5")
    assert merged is not None
    assert (tmp_path / "README.md").read_text(encoding="utf-8") == "hi\nchild edit\n"
    assert (tmp_path / "b.txt").read_text(encoding="utf-8") == "two\n"


def test_chain_merge_conflict_leaves_chain_and_worktree_alone(tmp_path: pathlib.Path) -> None:
    """A textual conflict returns None: the ref keeps its tip and no worktree file is rewritten."""
    _init_repo(tmp_path)
    head0 = _rev(tmp_path, "HEAD")
    (tmp_path / "b.txt").write_text("ours\n", encoding="utf-8")
    s1 = merge_ops.chain_commit(
        tmp_path, "agent6 turn 1", ref="refs/agent6/t4", fallback_parent=head0
    )
    child = _child_commit(tmp_path, head0, "b.txt", "theirs\n")

    assert merge_ops.chain_merge(tmp_path, child, "merge child", ref="refs/agent6/t4") is None
    assert _rev(tmp_path, "refs/agent6/t4") == s1
    assert (tmp_path / "b.txt").read_text(encoding="utf-8") == "ours\n"


def test_merge_conflicts_names_the_paths_and_moves_nothing(tmp_path: pathlib.Path) -> None:
    """The files a refused merge conflicts in are named for whoever holds the branch."""
    _init_repo(tmp_path)
    head0 = _rev(tmp_path, "HEAD")
    (tmp_path / "b.txt").write_text("ours\n", encoding="utf-8")
    s1 = merge_ops.chain_commit(
        tmp_path, "agent6 turn 1", ref="refs/agent6/t4", fallback_parent=head0
    )
    assert s1 is not None
    child = _child_commit(tmp_path, head0, "b.txt", "theirs\n")
    clean = _child_commit(tmp_path, head0, "c.txt", "new\n")

    assert merge_ops.merge_conflicts(tmp_path, s1, child) == ("b.txt",)
    assert merge_ops.merge_conflicts(tmp_path, s1, clean) == ()
    assert _rev(tmp_path, "refs/agent6/t4") == s1
    assert (tmp_path / "b.txt").read_text(encoding="utf-8") == "ours\n"
    assert not (tmp_path / "c.txt").exists()


def test_chain_merge_with_markers_commits_the_conflict_for_the_run_to_resolve(
    tmp_path: pathlib.Path,
) -> None:
    """A kept conflict creates a two-parent commit whose tree carries git's markers.

    No ref and no file moves to it: a resume can still refuse.
    """
    _init_repo(tmp_path)
    head0 = _rev(tmp_path, "HEAD")
    (tmp_path / "b.txt").write_text("ours\n", encoding="utf-8")
    s1 = merge_ops.chain_commit(
        tmp_path, "agent6 turn 1", ref="refs/agent6/t6", fallback_parent=head0
    )
    assert s1 is not None
    child = _child_commit(tmp_path, head0, "b.txt", "theirs\n")

    merged = merge_ops.chain_merge_with_markers(tmp_path, s1, child, "merge child")
    assert merged.merged and merged.conflicts == ("b.txt",) and merged.branch == child
    assert _rev(tmp_path, "refs/agent6/t6") == s1
    assert (tmp_path / "b.txt").read_text(encoding="utf-8") == "ours\n"
    parents = subprocess.run(
        ["git", "-C", str(tmp_path), "rev-list", "--parents", "-n", "1", merged.sha],
        capture_output=True,
        text=True,
        check=True,
    ).stdout.split()
    assert parents[1:] == [s1, child]
    text = _show(tmp_path, f"{merged.sha}:b.txt")
    assert "<<<<<<<" in text and "ours" in text and "theirs" in text and ">>>>>>>" in text
    assert len(merged.notes) == 1 and merged.notes[0].startswith("CONFLICT (add/add)")
    assert "b.txt" in merged.notes[0]
    # The merge holds the child: merging it again is nothing new.
    again = merge_ops.chain_merge_with_markers(tmp_path, merged.sha, child, "again")
    assert not again.merged and again.sha == merged.sha and again.conflicts == ()


def test_a_chain_merge_moves_no_ref_when_the_worktree_cannot_follow(
    tmp_path: pathlib.Path,
) -> None:
    """An uncommitted edit in a file the merge changes refuses the merge and leaves both refs."""
    _init_repo(tmp_path)
    head0 = _rev(tmp_path, "HEAD")
    (tmp_path / "b.txt").write_text("ours\n", encoding="utf-8")
    s1 = merge_ops.chain_commit(
        tmp_path, "agent6 turn 1", ref="refs/agent6/t7", fallback_parent=head0, also_branch="run"
    )
    assert s1 is not None
    child = _child_commit(tmp_path, head0, "README.md", "hi\nchild\n")
    (tmp_path / "README.md").write_text("hi\nuncommitted\n", encoding="utf-8")
    with pytest.raises(errors.GitError):
        merge_ops.chain_merge(
            tmp_path, child, "merge child", ref="refs/agent6/t7", also_branch="run"
        )
    assert _rev(tmp_path, "refs/agent6/t7") == s1 and _rev(tmp_path, "run") == s1
    assert (tmp_path / "README.md").read_text(encoding="utf-8") == "hi\nuncommitted\n"


def test_a_modify_delete_conflict_is_kept_with_its_note(tmp_path: pathlib.Path) -> None:
    """Git keeps one side of a modify/delete; the merge says so instead of promising markers."""
    _init_repo(tmp_path)
    head0 = _rev(tmp_path, "HEAD")
    (tmp_path / "README.md").write_text("hi\nours\n", encoding="utf-8")
    s1 = merge_ops.chain_commit(
        tmp_path, "agent6 turn 1", ref="refs/agent6/t8", fallback_parent=head0
    )
    assert s1 is not None
    env = dict(os.environ, GIT_INDEX_FILE=str(tmp_path / ".git" / "del-index"))
    subprocess.run(["git", "-C", str(tmp_path), "read-tree", head0], env=env, check=True)
    subprocess.run(
        ["git", "-C", str(tmp_path), "update-index", "--force-remove", "README.md"],
        env=env,
        check=True,
    )
    tree = subprocess.run(
        ["git", "-C", str(tmp_path), "write-tree"],
        env=env,
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()
    deleted = subprocess.run(
        ["git", "-C", str(tmp_path), "commit-tree", tree, "-p", head0, "-m", "delete"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()
    merged = merge_ops.chain_merge_with_markers(tmp_path, s1, deleted, "merge")
    assert merged.conflicts == ("README.md",)
    assert len(merged.notes) == 1 and merged.notes[0].startswith("CONFLICT (modify/delete)")
    assert _show(tmp_path, f"{merged.sha}:README.md") == "hi\nours\n"
    assert (
        merge_ops.chain_merge(tmp_path, deleted, "merge", ref="refs/agent6/t9", fallback_parent=s1)
        is None
    )


def test_chain_commit_keeps_tracked_but_ignored_files(tmp_path: pathlib.Path) -> None:
    """A file committed before it was gitignored stays tracked in every chain commit.

    The temp index is seeded from the parent tree; to an empty index everything is untracked, so
    `add -A` applied the ignore rules and a later merge deleted such files from the operator's
    branch.
    """
    repo = _repo_with_ignored_tracked(tmp_path)
    ref = "refs/agent6/t/head"
    head = _rev(repo, "HEAD")

    # No edits: the worktree matches the chain base exactly.
    assert tree_read.chain_dirty(repo, ref, head) is False

    (repo / "code.py").write_text("print('v2')\n", encoding="utf-8")
    assert tree_read.chain_dirty_paths(repo, ref, head, 10) == ["code.py"]
    sha = merge_ops.chain_commit(repo, "step", ref=ref, fallback_parent=head)
    assert sha is not None
    files = _run_git(repo, "ls-tree", "-r", "--name-only", sha).splitlines()
    assert "results.log" in files, files
    assert "scratch.log" not in files  # new ignored files still stay out
    diff = _run_git(repo, "diff", "--name-only", f"{head}..{sha}").splitlines()
    assert diff == ["code.py"], diff


def test_chain_commit_leaves_the_operators_untracked_files_out(tmp_path: pathlib.Path) -> None:
    """Files untracked when the run started are the operator's and enter no per-turn commit."""
    _init_repo(tmp_path)
    head = _rev(tmp_path, "HEAD")
    ref = "refs/agent6/u/head"
    (tmp_path / "notes.txt").write_text("mine\n", encoding="utf-8")
    (tmp_path / "sub").mkdir()
    (tmp_path / "sub" / "we ird:name.txt").write_text("mine too\n", encoding="utf-8")
    mine = status_read.untracked_paths(tmp_path)
    assert mine == {"notes.txt", "sub/we ird:name.txt"}

    assert tree_read.chain_dirty(tmp_path, ref, head, exclude=mine) is False
    assert tree_read.chain_dirty(tmp_path, ref, head) is True  # the same tree, unscoped
    assert (
        merge_ops.chain_commit(tmp_path, "nothing", ref=ref, fallback_parent=head, exclude=mine)
        is None
    )

    (tmp_path / "README.md").write_text("edited\n", encoding="utf-8")
    (tmp_path / "sub" / "made.py").write_text("print(1)\n", encoding="utf-8")  # the model's
    assert tree_read.chain_dirty_paths(tmp_path / "sub", ref, head, 10, exclude=mine) == [
        "README.md",
        "sub/made.py",
    ]
    sha = merge_ops.chain_commit(
        tmp_path / "sub", "step", ref=ref, fallback_parent=head, exclude=mine
    )
    assert sha is not None
    files = _run_git(tmp_path, "ls-tree", "-r", "--name-only", sha).splitlines()
    assert files == ["README.md", "sub/made.py"], files
    assert tree_read.chain_dirty(tmp_path, ref, head, exclude=mine) is False
    assert (tmp_path / "notes.txt").read_text(encoding="utf-8") == "mine\n"


def _run_git(repo: pathlib.Path, *args: str) -> str:
    return subprocess.run(
        ["git", "-C", str(repo), *args], check=True, capture_output=True, text=True
    ).stdout


def _repo_with_ignored_tracked(tmp_path: pathlib.Path) -> pathlib.Path:
    repo = tmp_path / "r"
    repo.mkdir()
    _run_git(repo, "init", "-q")
    _run_git(repo, "config", "user.email", "t@t")
    _run_git(repo, "config", "user.name", "t")
    (repo / "code.py").write_text("print('v1')\n", encoding="utf-8")
    (repo / "results.log").write_text("kept\n", encoding="utf-8")
    _run_git(repo, "add", "-A")
    _run_git(repo, "commit", "-q", "-m", "base")
    # Ignored AFTER being tracked, the shape that bit; plus a new ignored file.
    (repo / ".gitignore").write_text("*.log\n", encoding="utf-8")
    _run_git(repo, "add", ".gitignore")
    _run_git(repo, "commit", "-q", "-m", "ignore logs")
    (repo / "scratch.log").write_text("never tracked\n", encoding="utf-8")
    return repo


def test_diff_since_excludes_untracked_at_start(tmp_path: pathlib.Path) -> None:
    """The review diff agrees with the chain: a file untracked before the run is not its work."""
    _init_repo(tmp_path)
    base = _run_git(tmp_path, "rev-parse", "HEAD").strip()
    (tmp_path / "operator-notes.toml").write_text("k = 1\n", encoding="utf-8")
    (tmp_path / "new-work.py").write_text("x = 1\n", encoding="utf-8")
    out = tree_read.diff_since(tmp_path, base, exclude=frozenset({"operator-notes.toml"}))
    assert "new-work.py" in out
    assert "operator-notes.toml" not in out


def test_diff_since_leaves_the_real_index_untouched(tmp_path: pathlib.Path) -> None:
    """The intent-add runs against a temp index copy, so no `-N` entry reaches the real index."""
    _init_repo(tmp_path)
    base = _run_git(tmp_path, "rev-parse", "HEAD").strip()
    (tmp_path / "new-work.py").write_text("x = 1\n", encoding="utf-8")
    out = tree_read.diff_since(tmp_path, base)
    assert "new-work.py" in out
    porcelain = _run_git(tmp_path, "status", "--porcelain")
    assert "?? new-work.py" in porcelain
    assert "A  new-work.py" not in porcelain and " A new-work.py" not in porcelain


def test_diff_since_in_a_linked_worktree_matches_the_main_checkout(tmp_path: pathlib.Path) -> None:
    """A linked worktree keeps tracked ignored files in its diff and leaves its index untouched."""
    main = _repo_with_ignored_tracked(tmp_path)
    linked = tmp_path / "linked"
    _run_git(main, "worktree", "add", "--detach", str(linked), "HEAD")
    assert (linked / ".git").is_file()
    diffs: list[str] = []
    for repo in (main, linked):
        (repo / "results.log").write_text("updated\n", encoding="utf-8")
        (repo / "code.py").write_text("print('v2')\n", encoding="utf-8")
        (repo / "new.txt").write_text("added\n", encoding="utf-8")
        index = pathlib.Path(
            _run_git(repo, "rev-parse", "--path-format=absolute", "--git-path", "index").rstrip(
                "\n"
            )
        )
        before = index.read_bytes()
        diffs.append(tree_read.diff_since(repo, "HEAD"))
        assert index.read_bytes() == before
    assert "+updated\n" in diffs[0]
    assert "+added\n" in diffs[0]
    assert diffs[1] == diffs[0]


def test_tree_diff_paths_names_what_changed_between_two_worktree_trees(
    tmp_path: pathlib.Path,
) -> None:
    """`worktree_tree` and `tree_diff_paths` answer the flip-green notice's question from git.

    The worktree is staged into a temp index, the shared index untouched.
    """
    _init_repo(tmp_path)
    before = git_read.worktree_tree(tmp_path, "HEAD", ())
    (tmp_path / "README.md").write_text("changed\n", encoding="utf-8")
    (tmp_path / "new.txt").write_text("x\n", encoding="utf-8")
    after = git_read.worktree_tree(tmp_path, "HEAD", ())
    assert tree_read.tree_diff_paths(tmp_path, before, after) == ["README.md", "new.txt"]
    assert tree_read.tree_diff_paths(tmp_path, before, before) == []
    staged = subprocess.run(
        ["git", "-C", str(tmp_path), "diff", "--cached", "--quiet"], check=False
    )
    assert staged.returncode == 0  # nothing reached the shared index


def test_worktree_tree_retries_an_add_over_a_file_that_vanished(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A file a background command removes between git's listing and its stat fails one pass."""
    _init_repo(tmp_path)
    (tmp_path / "scratch.txt").write_text("x\n", encoding="utf-8")
    real_run = git_command.run
    adds: list[int] = []

    def flaky_run(cwd: pathlib.Path, *args: str, **kwargs: object) -> kinds.CommandResult:
        if args[:2] == ("add", "-A"):
            adds.append(1)
            if len(adds) == 1:
                (tmp_path / "scratch.txt").unlink()
                raise errors.GitError("git add -A failed: fatal: unable to stat 'scratch'")
        return real_run(cwd, *args, **kwargs)  # pyrefly: ignore[bad-argument-type]

    monkeypatch.setattr(git_command, "run", flaky_run)
    tree = git_read.worktree_tree(tmp_path, "HEAD", ())
    assert len(adds) == 2
    settled = git_read.worktree_tree(tmp_path, "HEAD", ())
    assert tree_read.tree_diff_paths(tmp_path, settled, tree) == []

    def always_failing(cwd: pathlib.Path, *args: str, **kwargs: object) -> kinds.CommandResult:
        if args[:2] == ("add", "-A"):
            raise errors.GitError("git add -A failed: fatal: unable to stat 'gone'")
        return real_run(cwd, *args, **kwargs)  # pyrefly: ignore[bad-argument-type]

    monkeypatch.setattr(git_command, "run", always_failing)
    with pytest.raises(errors.GitError, match="unable to stat"):
        git_read.worktree_tree(tmp_path, "HEAD", ())


def test_tree_diff_paths_reads_every_name_as_git_stores_it(tmp_path: pathlib.Path) -> None:
    """A non-ASCII letter, a quote, a backslash or a control character made git quote a name.

    Handed back to git it matched nothing: a resume's stash set nothing aside while saying it
    had.
    """
    _init_repo(tmp_path)
    before = git_read.worktree_tree(tmp_path, "HEAD", ())
    names = ["café.txt", 'say "hi".txt', "notes\\draft.txt", "a\nb.txt", "c\u2028d.txt"]
    for name in names:
        (tmp_path / name).write_text("x\n", encoding="utf-8")
    after = git_read.worktree_tree(tmp_path, "HEAD", ())
    assert sorted(tree_read.tree_diff_paths(tmp_path, before, after)) == sorted(names)


def test_a_name_that_does_not_print_as_it_is_prints_escaped_on_one_line() -> None:
    """A quoted name escapes U+2028, U+2029, U+0085 and U+202E too.

    Left raw, the first three break a line, and U+202E reverses the text after it on a terminal.
    """
    from agent6 import terminal

    assert terminal.printable_name("café.txt") == "café.txt"
    for name in ("a\nb", "u\u2028x", "p\u2029q", "n\x85m", "r\u202eTXT.exe"):
        shown = terminal.printable_name(name)
        assert shown.isascii() and shown.isprintable() and len(shown.splitlines()) == 1, shown


def test_a_kept_worktree_names_its_uncommitted_files_on_one_line(tmp_path: pathlib.Path) -> None:
    """A newline in a name `sessions prune` or `remove` prints would forge a line of its own."""
    from agent6.app import fork_worktrees

    _init_repo(tmp_path)
    (tmp_path / "x\n[agent6] removed run-BBBB22's worktree (merged)").write_text("x\n")
    phrase = fork_worktrees.uncommitted_in_worktree(tmp_path, ("HEAD",))
    assert phrase.startswith("holds work no commit has: ") and "\n" not in phrase


def test_a_kept_worktree_names_only_what_no_commit_has(tmp_path: pathlib.Path) -> None:
    """The keep line named every file the run changed, committed or not.

    A run's worktree stays at its base commit while the run commits to its chain, so the
    names come from the run's tip, never from HEAD.
    """
    from agent6.app import fork_worktrees

    _init_repo(tmp_path)
    (tmp_path / "README.md").write_text("the run's edit\n", encoding="utf-8")
    subprocess.run(["git", "-C", str(tmp_path), "commit", "-qam", "the run's commit"], check=True)
    tip = status_read.status(tmp_path).head_sha
    subprocess.run(["git", "-C", str(tmp_path), "reset", "-q", "--soft", "HEAD~1"], check=True)
    (tmp_path / "left.txt").write_text("x\n", encoding="utf-8")

    phrase = fork_worktrees.uncommitted_in_worktree(tmp_path, (tip,))

    assert phrase == "holds work no commit has: left.txt"


def test_a_worktree_holding_a_commit_no_ref_has_is_kept(tmp_path: pathlib.Path) -> None:
    """A hand commit on a detached worktree HEAD was pruned with it, and no ref kept the commit."""
    from agent6.app import fork_worktrees

    _init_repo(tmp_path)
    base = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=tmp_path, capture_output=True, text=True, check=True
    ).stdout.strip()
    wt = tmp_path.parent / f"{tmp_path.name}-wt"
    subprocess.run(
        ["git", "worktree", "add", "--detach", str(wt), "HEAD"], cwd=tmp_path, check=True
    )
    (wt / "hand.txt").write_text("x\n")
    subprocess.run(["git", "add", "hand.txt"], cwd=wt, check=True)
    subprocess.run(
        ["git", "-c", "user.email=t@t", "-c", "user.name=t", "commit", "-qm", "by hand"],
        cwd=wt,
        check=True,
    )
    assert fork_worktrees.remove_fork_worktree(tmp_path, wt, (base,)) == (
        False,
        "holds a commit no branch or chain has",
    )
    assert wt.is_dir()
    subprocess.run(["git", "reset", "-q", "--hard", base], cwd=wt, check=True)
    assert fork_worktrees.remove_fork_worktree(tmp_path, wt, (base,)) == (True, "")


def _linked_worktree(repo: pathlib.Path) -> tuple[pathlib.Path, str]:
    """Return a detached linked worktree of the repository, and the commit it is at."""
    _init_repo(repo)
    wt = repo.parent / f"{repo.name}-wt"
    subprocess.run(["git", "worktree", "add", "-q", "--detach", str(wt)], cwd=repo, check=True)
    return wt, status_read.head_commit(wt)[0]


def test_a_worktree_whose_dirt_check_fails_on_the_disk_is_kept(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A full disk failed the temporary index, and the failure read as a clean, removable tree."""
    from agent6.app import fork_worktrees

    wt, base = _linked_worktree(tmp_path)
    (wt / "work.txt").write_text("uncommitted\n", encoding="utf-8")

    def full(*_args: object, **_kwargs: object) -> str:
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(tempfile, "mkdtemp", full)
    phrase = "may hold work agent6 could not read: [Errno 28] No space left on device"
    assert fork_worktrees.uncommitted_in_worktree(wt, (base,)) == phrase
    assert fork_worktrees.remove_fork_worktree(tmp_path, wt, (base,)) == (False, phrase)
    assert (wt / "work.txt").read_text(encoding="utf-8") == "uncommitted\n"


def test_a_worktree_whose_head_cannot_be_read_is_kept(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A failed HEAD read skipped the check for a commit only the worktree's HEAD holds."""
    from agent6.app import fork_worktrees

    wt, base = _linked_worktree(tmp_path)
    subprocess.run(["git", "commit", "-q", "--allow-empty", "-m", "by hand"], cwd=wt, check=True)

    def unread(_path: pathlib.Path) -> tuple[str, str]:
        raise errors.GitError("git branch failed: fatal: bad object HEAD")

    monkeypatch.setattr(fork_worktrees.status_read, "head_commit", unread)
    assert fork_worktrees.remove_fork_worktree(tmp_path, wt, (base,)) == (
        False,
        "may hold work git could not read: git branch failed: fatal: bad object HEAD",
    )
    assert wt.is_dir()


def test_the_dirty_tree_lists_name_each_file_on_one_line() -> None:
    """Names git lists with `-z` printed raw: a newline in one forged a line of agent6's own.

    Resume's notes on files that arrived between executions, and the start's dirty-tree refusal.
    """
    from agent6.app import preflight, resume_tree

    forged = "y\n[agent6] forged line"
    note = resume_tree.first_four(frozenset({forged}))
    assert "\n" not in note
    refusal = preflight.dirty_tree_refusal([forged])
    assert not [line for line in refusal.splitlines() if line.startswith("[agent6]")]


def test_plumb_merge_survives_a_recorded_but_missing_worktree(tmp_path: pathlib.Path) -> None:
    """A missing worktree directory does not block a merge."""
    import shutil

    repo = tmp_path / "repo"
    _init_repo(repo)
    base = _rev(repo, "HEAD")
    subprocess.run(["git", "-C", str(repo), "branch", "side", base], check=True)
    run_tip = _child_commit(repo, base, "feat.txt", "x\n")
    subprocess.run(["git", "-C", str(repo), "update-ref", "refs/agent6/r1", run_tip], check=True)
    gone = tmp_path / "gone"
    subprocess.run(["git", "-C", str(repo), "worktree", "add", "-q", str(gone), "side"], check=True)
    shutil.rmtree(gone)

    res = merge_ops.plumb_merge(repo, "side", "refs/agent6/r1", method="merge", message="Merge")
    assert not res.conflicted
    assert _rev(repo, "side") == res.merged_sha


def test_a_chain_commit_never_rewinds_the_run_branch(tmp_path: pathlib.Path) -> None:
    """The end banner leaves the operator on the run branch, and their commit there survives.

    A compare-and-swap leaves the branch where they put it; the chain ref keeps the run's record.
    """
    _init_repo(tmp_path)
    head0 = _rev(tmp_path, "HEAD")
    (tmp_path / "a.txt").write_text("one\n", encoding="utf-8")
    first = merge_ops.chain_commit(
        tmp_path,
        "agent6 turn 1",
        ref="refs/agent6/t2",
        fallback_parent=head0,
        also_branch="agent6/t2",
    )
    assert first is not None and _rev(tmp_path, "refs/heads/agent6/t2") == first

    # The operator commits on the run branch with plumbing; the chain's worktree is not the subject.
    theirs = subprocess.run(
        ["git", "-C", str(tmp_path), "commit-tree", f"{first}^{{tree}}", "-p", first, "-m", "mine"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()
    subprocess.run(
        ["git", "-C", str(tmp_path), "update-ref", "refs/heads/agent6/t2", theirs], check=True
    )

    (tmp_path / "b.txt").write_text("two\n", encoding="utf-8")
    second = merge_ops.chain_commit(
        tmp_path,
        "agent6 turn 2",
        ref="refs/agent6/t2",
        fallback_parent=head0,
        also_branch="agent6/t2",
    )

    assert second is not None
    assert ref_read.chain_tip(tmp_path, "refs/agent6/t2") == second  # the chain still advances
    # By full ref name: `agent6/t2` alone resolves to the CHAIN ref first.
    assert _rev(tmp_path, "refs/heads/agent6/t2") == theirs, "the operator's commit was rewound"


def test_a_merge_tree_this_git_cannot_run_names_the_floor(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """On git 2.39, a rejected merge-tree names the unsupported version and keeps git's message."""
    from agent6 import kinds

    _init_repo(tmp_path)
    base = status_read.status(tmp_path).head_sha
    theirs = _child_commit(tmp_path, base, "README.md", "run change\n")
    _commit_file(tmp_path, "README.md", "main change\n", "main edit")
    real_run = git_command.run

    def old_git(cwd: pathlib.Path, *args: str, **kw: object) -> kinds.CommandResult:
        if args[:1] == ("merge-tree",):
            return kinds.CommandResult(
                argv=("git", *args),
                returncode=129,
                stdout="",
                stderr="error: unknown option `merge-base=abc'",
                duration_s=0.0,
                exec_failed=False,
            )
        return real_run(cwd, *args, **kw)  # pyrefly: ignore[bad-argument-type]

    monkeypatch.setattr(git_command, "run", old_git)
    monkeypatch.setattr(git_policy, "installed_version", lambda: (2, 39, 0))
    with pytest.raises(errors.GitError) as caught:
        merge_ops.plumb_merge(
            tmp_path, "main", theirs, method="merge", message=None, merge_base=base
        )
    assert str(caught.value).startswith(
        "unsupported git version 2.39.0: agent6 needs git 2.47 or newer\ngit merge-tree "
    )
    assert "unknown option `merge-base=abc'" in str(caught.value)


@pytest.mark.parametrize(
    ("version", "unsupported"), [("2.39.5", True), ("2.47.3", False), ("2.53.0", False)]
)
def test_a_failed_git_command_names_a_git_older_than_the_floor(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    request: pytest.FixtureRequest,
    version: str,
    unsupported: bool,
) -> None:
    """A git command failing on git 2.39 leads with the unsupported version; 2.47 and up do not."""
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    stub = bin_dir / "git"
    stub.write_text(
        "#!/bin/sh\n"
        f'if [ "$1" = "--version" ]; then echo "git version {version}"; exit 0; fi\n'
        'if [ "$3" = "config" ]; then exit 1; fi\n'  # the listing: no key
        'echo "usage: git blame [<options>] [<rev-opts>] [<rev>] [--] <file>" >&2\n'
        "exit 129\n",
        encoding="utf-8",
    )
    stub.chmod(0o755)
    monkeypatch.setenv("PATH", f"{bin_dir}{os.pathsep}{os.environ['PATH']}")
    git_policy.installed_version.cache_clear()
    request.addfinalizer(git_policy.installed_version.cache_clear)

    with pytest.raises(errors.GitError) as caught:
        git_command.run(tmp_path, "blame", "--porcelain", "HEAD", "--", "f")

    note = f"unsupported git version {version}: agent6 needs git 2.47 or newer\n"
    assert str(caught.value).startswith(note) is unsupported
    assert caught.value.safe_message.startswith(note) is unsupported
    assert "git blame --porcelain HEAD -- f failed: usage: git blame" in str(caught.value)


def test_a_config_an_old_git_cannot_list_names_the_unsupported_version(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, request: pytest.FixtureRequest
) -> None:
    """A git before 2.26 has no `config --show-scope`, and the refusal named no version."""
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    stub = bin_dir / "git"
    stub.write_text(
        "#!/bin/sh\n"
        'if [ "$1" = "--version" ]; then echo "git version 2.20.1"; exit 0; fi\n'
        "echo \"error: unknown option 'show-scope'\" >&2\n"
        "exit 129\n",
        encoding="utf-8",
    )
    stub.chmod(0o755)
    monkeypatch.setenv("PATH", f"{bin_dir}{os.pathsep}{os.environ['PATH']}")
    git_policy.installed_version.cache_clear()
    request.addfinalizer(git_policy.installed_version.cache_clear)

    with pytest.raises(errors.GitError) as caught:
        git_command.run(tmp_path, "rev-parse", "HEAD", check=False)

    lead = (
        "unsupported git version 2.20.1: agent6 needs git 2.47 or newer\n"
        f"agent6 runs no git in {tmp_path}: git could not list the repository's config"
    )
    assert str(caught.value) == f"{lead} (error: unknown option 'show-scope')"
    assert caught.value.safe_message == lead


def test_remove_worktree_reports_a_tree_it_could_not_delete(tmp_path: pathlib.Path) -> None:
    """A prune whose rmtree fails says so instead of claiming the directory removed."""
    repo = tmp_path / "repo"
    _init_repo(repo)
    base = _rev(repo, "HEAD")
    wt = tmp_path / "wt"
    worktree_ops.add_worktree(repo, wt, base)
    held = wt / "held"
    held.mkdir()
    (held / "f").write_text("x\n", encoding="utf-8")
    held.chmod(0o500)
    try:
        assert worktree_ops.remove_worktree(repo, wt) is False
        assert held.is_dir()
    finally:
        held.chmod(0o700)


def test_remove_worktree_ignores_the_pointer_the_worktree_holds(tmp_path: pathlib.Path) -> None:
    """A worktree's `.git` file naming another worktree's record had that record deleted."""
    repo = tmp_path / "repo"
    _init_repo(repo)
    base = _rev(repo, "HEAD")
    fork, other = tmp_path / "fork", tmp_path / "other"
    worktree_ops.add_worktree(repo, fork, base)
    worktree_ops.add_worktree(repo, other, base)
    (other / "staged.txt").write_text("kept\n", encoding="utf-8")
    subprocess.run(["git", "-C", str(other), "add", "staged.txt"], check=True)
    records = repo / ".git" / "worktrees"
    (fork / ".git").write_text(f"gitdir: {records / 'other'}\n", encoding="utf-8")

    assert worktree_ops.remove_worktree(repo, fork) is True
    assert not fork.exists()
    assert sorted(p.name for p in records.iterdir()) == ["other"]
    assert git_read.porcelain_entries(other) == [("A ", "staged.txt")]


def test_remove_worktree_keeps_a_locked_worktree(tmp_path: pathlib.Path) -> None:
    """A locked worktree was deleted, where git refuses to remove one."""
    repo = tmp_path / "repo"
    _init_repo(repo)
    wt = tmp_path / "wt"
    worktree_ops.add_worktree(repo, wt, _rev(repo, "HEAD"))
    subprocess.run(["git", "-C", str(repo), "worktree", "lock", str(wt)], check=True)

    assert worktree_ops.remove_worktree(repo, wt) is False
    assert (wt / "README.md").is_file()


def test_a_diff_carries_a_b_prefixes_whatever_the_diff_config_says(tmp_path: pathlib.Path) -> None:
    """The operator's diff prefix settings do not change the headers agent6 reads.

    `diff.noprefix`, `diff.mnemonicPrefix` and `diff.srcPrefix` would file each file under a path no
    citation matched.
    """
    from agent6 import review_records
    from agent6.harness.review import panel as review_panel

    _init_repo(tmp_path)
    base = _rev(tmp_path, "HEAD")
    for key, value in (
        ("diff.noprefix", "true"),
        ("diff.mnemonicPrefix", "true"),
        ("diff.srcPrefix", "x/"),
        ("diff.dstPrefix", "y/"),
    ):
        subprocess.run(["git", "-C", str(tmp_path), "config", key, value], check=True)
    (tmp_path / "README.md").write_text("hi\nthere\n", encoding="utf-8")
    diff = tree_read.diff_since(tmp_path, base)
    assert "diff --git a/README.md b/README.md" in diff
    assert "--- a/README.md" in diff and "+++ b/README.md" in diff
    assert review_panel.is_grounded(
        review_records.ReviewLocation(path="README.md", side="head", start_line=2, end_line=2),
        review.diff_hunks(diff),
    )


def test_worktree_matches_reads_repo_relative_paths_from_a_subdirectory(
    tmp_path: pathlib.Path,
) -> None:
    """From a subdirectory the pathspecs matched nothing, so any edit read as the ref's content."""
    _init_repo(tmp_path)
    (tmp_path / "sub").mkdir()
    (tmp_path / "README.md").write_text("edited\n", encoding="utf-8")

    assert not tree_read.worktree_matches(tmp_path, "HEAD", ["README.md"])
    assert not tree_read.worktree_matches(tmp_path / "sub", "HEAD", ["README.md"])


def test_tree_paths_use_repo_root_names_from_a_subdirectory(tmp_path: pathlib.Path) -> None:
    _init_repo(tmp_path)
    sub = tmp_path / "sub"
    sub.mkdir()
    assert tree_read.tree_paths(sub, "HEAD") == {"README.md"}


def test_an_excluded_path_that_git_now_ignores_does_not_fail_the_tree(
    tmp_path: pathlib.Path,
) -> None:
    """A run's own `.gitignore` edit made every later commit of the run fail.

    The operator's untracked files are kept out of the run's tree by exclude pathspecs, and
    git refuses a pathspec that names an ignored path. Once the run ignored `node_modules`
    (or the operator's `notes.txt`), `git add -A` failed, the work stayed uncommitted, and the
    run still ended passed. An ignored path needs no exclude: `add -A` never takes it.
    """
    _init_repo(tmp_path)
    (tmp_path / "node_modules").mkdir()
    (tmp_path / "node_modules" / "left.js").write_text("x\n", encoding="utf-8")
    (tmp_path / "notes.txt").write_text("the operator's\n", encoding="utf-8")
    (tmp_path / "kept.txt").write_text("the operator's too\n", encoding="utf-8")
    exclude = status_read.untracked_paths(tmp_path)
    assert exclude  # the three untracked entries, as a run records them at its start
    (tmp_path / ".gitignore").write_text("node_modules/\nnotes.txt\n", encoding="utf-8")
    (tmp_path / "calc.py").write_text("def multiply(a, b):\n    return a * b\n", encoding="utf-8")

    tree = git_read.worktree_tree(tmp_path, "HEAD", exclude)

    held = set(tree_read.tree_paths(tmp_path, tree))
    assert held == {"README.md", ".gitignore", "calc.py"}


def test_an_excluded_tracked_path_under_an_ignored_directory_does_not_fail_the_tree(
    tmp_path: pathlib.Path,
) -> None:
    """`git add` exits 1 naming the ignored directory above an exclude pathspec's tracked path.

    A hidden file the base commit tracks under an ignored directory failed every tree.
    """
    _init_repo(tmp_path)
    (tmp_path / "deps").mkdir()
    (tmp_path / "deps" / "key.txt").write_text("the operator's\n", encoding="utf-8")
    (tmp_path / ".gitignore").write_text("deps/\n", encoding="utf-8")
    subprocess.run(["git", "-C", str(tmp_path), "add", "-f", "deps/key.txt"], check=True)
    head = _commit_file(tmp_path, "calc.py", "x = 1\n", "tracked under an ignored directory")
    (tmp_path / "deps" / "key.txt").write_text("changed\n", encoding="utf-8")
    (tmp_path / "calc.py").write_text("x = 2\n", encoding="utf-8")

    tree = git_read.worktree_tree(tmp_path, head, {"deps/key.txt"})

    assert tree_read.tree_diff_paths(tmp_path, head, tree) == ["calc.py"]


def test_a_name_handed_to_git_is_the_file_and_never_a_glob(tmp_path: pathlib.Path) -> None:
    """`commit_paths` and `paths_dirty` take `a*.txt` as that one file, not as a pattern."""
    _init_repo(tmp_path)
    (tmp_path / "a*.txt").write_text("star\n", encoding="utf-8")
    (tmp_path / "ab.txt").write_text("other\n", encoding="utf-8")
    assert status_read.paths_dirty(tmp_path, ("a*.txt",))
    index_ops.commit_paths(tmp_path, "one file", ("a*.txt",))
    tracked = subprocess.run(
        ["git", "-C", str(tmp_path), "ls-files"], capture_output=True, text=True, check=True
    ).stdout.split()
    assert "a*.txt" in tracked and "ab.txt" not in tracked
    assert not status_read.paths_dirty(tmp_path, ("a*.txt",))


def test_a_name_that_is_not_utf8_round_trips_through_every_listing(tmp_path: pathlib.Path) -> None:
    """A latin-1 file name reaches git again byte for byte, so a stash or an undo finds the file."""
    _init_repo(tmp_path)
    name = os.fsdecode(b"caf\xe9.txt")
    (tmp_path / name).write_bytes(b"one\n")
    subprocess.run(["git", "-C", str(tmp_path), "add", "--", name], check=True)
    subprocess.run(["git", "-C", str(tmp_path), "commit", "-q", "-m", "latin-1 name"], check=True)
    assert name in git_read.tracked_files(tmp_path)
    assert name in tree_read.tree_paths(tmp_path, "HEAD")
    assert tree_read.tree_diff_paths(tmp_path, "HEAD~1", "HEAD") == [name]
    assert tree_read.read_file_at(tmp_path, "HEAD", name) == "one\n"
    assert git_read.unignored(tmp_path, (name,)) == (name,)
    (tmp_path / name).write_bytes(b"two\n")
    assert status_read.modified_paths(tmp_path) == [name]
    worktree_ops.stash_tracked_changes(tmp_path, "m", [name])
    assert status_read.modified_paths(tmp_path) == []
    assert (tmp_path / name).read_bytes() == b"one\n"


def test_diff_since_sees_an_edit_made_in_the_index_entrys_second(tmp_path: pathlib.Path) -> None:
    """A same-second, same-size rewrite reached the review diff as no change.

    Git compares an entry's stat at second granularity and re-hashes only entries not older
    than the index file itself; the index copy the diff reads had a fresh mtime, so a file
    edited in the second its entry was recorded, with its size unchanged, read as clean.
    ctime cannot be set from user space, so the pin stages the match with `trustctime` off
    and the timestamps ten seconds in the past.
    """
    _init_repo(tmp_path)
    subprocess.run(["git", "-C", str(tmp_path), "config", "core.trustctime", "false"], check=True)
    target = tmp_path / "README.md"
    index = tmp_path / ".git" / "index"
    past = target.stat().st_mtime_ns - 10_000_000_000
    target.write_text("x = 1\n", encoding="utf-8")
    os.utime(target, ns=(past, past))
    subprocess.run(["git", "-C", str(tmp_path), "add", "README.md"], check=True)
    subprocess.run(["git", "-C", str(tmp_path), "commit", "-q", "-m", "seed"], check=True)
    target.write_text("x = 2\n", encoding="utf-8")
    os.utime(target, ns=(past, past))
    os.utime(index, ns=(past, past))

    assert "x = 2" in tree_read.diff_since(tmp_path, "HEAD")


def test_hidden_in_repo_keeps_the_entries_inside_the_repository(tmp_path: pathlib.Path) -> None:
    """The entries map to repo-relative paths from any directory; the root and outsiders drop."""
    _init_repo(tmp_path)
    (tmp_path / "sub").mkdir()
    hide = (
        str(tmp_path / "secrets"),
        str(tmp_path / "sub" / ".env"),
        str(tmp_path),
        str(tmp_path.parent / "elsewhere"),
    )
    assert status_read.hidden_in_repo(tmp_path, hide) == frozenset({"secrets", "sub/.env"})
    assert status_read.hidden_in_repo(tmp_path / "sub", hide) == frozenset({"secrets", "sub/.env"})


def test_status_leaves_out_everything_under_an_excluded_directory(
    tmp_path: pathlib.Path,
) -> None:
    """An exclude entry covers the files under it: a hidden directory's files never count."""
    _init_repo(tmp_path)
    (tmp_path / "secrets" / "deep").mkdir(parents=True)
    (tmp_path / "secrets" / "tracked.txt").write_text("t\n", encoding="utf-8")
    (tmp_path / "secrets" / "gone.txt").write_text("g\n", encoding="utf-8")
    subprocess.run(["git", "-C", str(tmp_path), "add", "-A"], check=True)
    subprocess.run(["git", "-C", str(tmp_path), "commit", "-q", "-m", "tracked"], check=True)
    (tmp_path / "secrets" / "tracked.txt").write_text("changed\n", encoding="utf-8")
    (tmp_path / "secrets" / "gone.txt").unlink()
    (tmp_path / "secrets" / "deep" / "key.txt").write_text("k\n", encoding="utf-8")
    (tmp_path / "secrets.txt").write_text("not under it\n", encoding="utf-8")
    assert status_read.status(tmp_path, exclude={"secrets"}).untracked_count == 1
    assert status_read.status(tmp_path, exclude={"secrets"}).modified_count == 0
    assert status_read.status(tmp_path, exclude={"secrets", "secrets.txt"}).is_clean
    assert status_read.status(tmp_path).modified_count == 2
    assert git_read.excluded("secrets/deep/key.txt", {"secrets"})
    assert git_read.excluded("secrets/", {"secrets"})
    assert not git_read.excluded("secrets.txt", {"secrets"})


def test_a_checkpoint_message_reaches_git_on_stdin(tmp_path: pathlib.Path) -> None:
    """The checkpoint subject holds model text, which stays out of git's argument list."""
    _init_repo(tmp_path)
    base = git_command.run(tmp_path, "rev-parse", "HEAD").stdout.strip()
    (tmp_path / "README.md").write_text("changed\n", encoding="utf-8")
    subject = "Fix zebra parser --quartz"
    with mock.patch.object(git_command, "run", wraps=git_command.run) as run:
        sha = merge_ops.chain_commit(
            tmp_path,
            f"{subject}\n\nbody line",
            ref=ref_read.chain_ref_for("argv1"),
            fallback_parent=base,
            trailers={"Agent6-Session": "argv1"},
        )
    assert sha is not None
    argv = [arg for call in run.call_args_list for arg in call.args[1:]]
    assert [arg for arg in argv if any(word in arg for word in subject.split())] == []
    raw = subprocess.run(
        ["git", "-C", str(tmp_path), "cat-file", "commit", sha],
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    assert raw.split("\n\n", 1)[1] == f"{subject}\n\nbody line\n\nAgent6-Session: argv1\n"

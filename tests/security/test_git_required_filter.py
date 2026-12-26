# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""A required filter agent6 does not run fails each git read loudly, with its cause.

agent6 blanks the filter commands a repository's own `.git/config` defines
(`git.run_repo_drivers = false`). A filter marked `required` then fails every git call that
reads an edited file through it: `git diff` and `git status` exit 128. A repository set up
with `git lfs install --local` does this, and so can a model that can write `.git`.
"""

from __future__ import annotations

import functools
import json
import os
import pathlib
import shlex
import subprocess
import tempfile
from collections.abc import Iterator, Sequence
from typing import Any
from unittest import mock

import pytest

from agent6 import errors, kinds, paths
from agent6.app import fork_worktrees
from agent6.config import model as config_model
from agent6.harness import (
    driver_parts,
    loop,
    loop_conversation,
    loop_state,
    loop_tools,
    run_chain,
    run_checkpoint,
)
from agent6.harness.parallel import dispatch as parallel_dispatch
from agent6.harness.prompt import repo_context
from agent6.harness.verify import verdict as verify_verdict
from agent6.providers import provider_types
from agent6.ui.cli import entry as cli_entry
from agent6.ui.web import git_model
from agent6.vcs.git import command as git_command
from agent6.vcs.git import files as git_files
from agent6.vcs.git import history as git_history
from agent6.vcs.git import index_ops, status_read, tree_read
from agent6.vcs.git import ops as git_ops
from agent6.vcs.git import policy as git_policy
from agent6.vcs.git import read as git_read


@pytest.fixture(autouse=True)
def _reset() -> Iterator[None]:
    yield
    git_policy.set_policy(git_policy.GitPolicy())


def _git(root: pathlib.Path, *args: str) -> str:
    return subprocess.run(
        ["git", "-C", str(root), *args], capture_output=True, text=True, check=True
    ).stdout


def _rigged(root: pathlib.Path) -> pathlib.Path:
    """Return a repository whose own config marks filter `x` required, with `f.txt` edited.

    The edit keeps the file's size, so `git status` has to read it through the filter too.
    """
    root.mkdir(parents=True)
    _git(root, "init", "-q")
    (root / ".gitattributes").write_text("*.txt filter=x\n", encoding="utf-8")
    (root / "f.txt").write_text("a\n", encoding="utf-8")
    _git(root, "add", "-A")
    _git(root, "commit", "-qm", "base")
    with (root / ".git" / "config").open("a", encoding="utf-8") as config:
        config.write('[filter "x"]\n\tclean = cat\n\tsmudge = cat\n\trequired = true\n')
    (root / "f.txt").write_text("b\n", encoding="utf-8")
    return root


def test_a_failed_required_filter_names_its_cause_and_the_remedies(
    tmp_path: pathlib.Path,
) -> None:
    """The error quoted git alone: `clean filter 'x' failed`, with no word of why or what to do."""
    root = _rigged(tmp_path / "r")
    with pytest.raises(errors.GitError) as caught:
        git_history.worktree_files(root, "HEAD")
    for said in (str(caught.value), caught.value.safe_message):
        assert "filter 'x' is marked required" in said
        assert "git.run_repo_drivers = false" in said
        assert "agent6 config set --repo git.run_repo_drivers true" in said
        assert "git config --local --remove-section filter.x" in said
    assert "clean filter 'x' failed" in str(caught.value)


def test_a_failed_smudge_names_the_filter_too(tmp_path: pathlib.Path) -> None:
    """A smudge failure, which git words without quotes, carried no note either."""
    root = _rigged(tmp_path / "r")
    with pytest.raises(errors.GitError) as caught:
        git_command.run(root, "cat-file", "--filters", ":f.txt")
    assert "smudge filter x failed" in str(caught.value)
    assert "filter 'x' is marked required" in str(caught.value)


def test_a_failing_filter_agent6_did_not_blank_gets_no_note(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A filter from the operator's global config runs as defined: its failure is its own."""
    home = tmp_path / "home"
    home.mkdir()
    (home / ".gitconfig").write_text(
        '[filter "y"]\n\tclean = false\n\trequired = true\n', encoding="utf-8"
    )
    monkeypatch.setenv("HOME", str(home))
    root = _rigged(tmp_path / "r")
    (root / ".gitattributes").write_text("*.txt filter=y\n", encoding="utf-8")
    with pytest.raises(errors.GitError) as caught:
        git_history.worktree_files(root, "HEAD")
    assert "clean filter 'y' failed" in str(caught.value)
    assert "marked required" not in str(caught.value)


_ESCAPING_NAME = "x\x1b]0;owned\x07\x1b[31m"


def test_a_filter_name_reaches_the_refusal_escaped(tmp_path: pathlib.Path) -> None:
    """The repository's filter name put its terminal escapes into the restore's refusal.

    git prints `?` for a control character in its own message, so only a name agent6 reads
    from git's output, as the precheck does from `check-attr -z`, carries the escapes.
    """
    root = tmp_path / "r"
    root.mkdir()
    _git(root, "init", "-q")
    (root / ".gitattributes").write_text(f"*.txt filter={_ESCAPING_NAME}\n", encoding="utf-8")
    (root / "f.txt").write_text("a\n", encoding="utf-8")
    _git(root, "add", "-A")
    _git(root, "commit", "-qm", "base")
    with (root / ".git" / "config").open("a", encoding="utf-8") as config:
        config.write(f'[filter "{_ESCAPING_NAME}"]\n\tclean = cat\n\trequired = true\n')
    (root / "f.txt").write_text("longer\n", encoding="utf-8")
    with pytest.raises(errors.GitError) as caught:
        index_ops.restore_worktree_file(root, "f.txt")
    said = caught.value.safe_message
    assert all(line.isprintable() for line in said.splitlines()), said
    assert f"filter '{json.dumps(_ESCAPING_NAME)}' is marked required" in said


@pytest.mark.parametrize("name", [_ESCAPING_NAME, "f" * 4000], ids=["escape", "long"])
def test_a_filter_name_the_note_had_to_change_gets_no_command(
    tmp_path: pathlib.Path, name: str
) -> None:
    """A name escaped or cut for display names no section, so the note names the file."""
    _git(tmp_path, "init", "-q")
    with (tmp_path / ".git" / "config").open("a", encoding="utf-8") as config:
        config.write(f'[filter "{name}"]\n\tclean = cat\n')
    blank = (f"--config-env=filter.{name}.clean={git_policy.BLANK_ENV}",)
    note = git_policy.required_filter_note(blank, name, tmp_path)
    assert note.isprintable()
    assert name not in note
    assert len(note) < 600
    assert note.endswith("remove it from the repository's config: the section in .git/config")
    assert "--remove-section" not in note


def _required_x(root: pathlib.Path, *where: str) -> pathlib.Path:
    """Return a repository whose config marks filter `x` required with `git config *where`."""
    root.mkdir()
    _git(root, "init", "-q")
    (root / ".gitattributes").write_text("*.txt filter=x\n", encoding="utf-8")
    (root / "f.txt").write_text("a\n", encoding="utf-8")
    _git(root, "add", "-A")
    _git(root, "commit", "-qm", "base")
    _git(root, "config", "extensions.worktreeConfig", "true")
    for key, value in (("clean", "cat"), ("smudge", "cat"), ("required", "true")):
        _git(root, "config", *where, f"filter.x.{key}", value)
    (root / "f.txt").write_text("b\n", encoding="utf-8")
    return root


@pytest.mark.parametrize("scope", ["local", "worktree"])
def test_the_printed_command_removes_the_filter_where_it_is_defined(
    tmp_path: pathlib.Path, scope: str
) -> None:
    """The command edited `.git/config`: a filter in `config.worktree` stayed, and reads failed."""
    root = _required_x(tmp_path / "r", f"--{scope}")
    with pytest.raises(errors.GitError) as caught:
        git_history.worktree_files(root, "HEAD")
    command = caught.value.safe_message.rsplit("repository's config: ", 1)[1]
    assert command == f"git config --{scope} --remove-section filter.x"
    subprocess.run(shlex.split(command), cwd=root, check=True)
    assert [f.path for f in git_history.worktree_files(root, "HEAD")] == ["f.txt"]


def test_a_filter_in_an_included_file_gets_that_file_and_no_command(
    tmp_path: pathlib.Path,
) -> None:
    """A filter from an `[include]` got a `--remove-section` that answers "no such section"."""
    root = _required_x(tmp_path / "r", "--file", str(tmp_path / "r" / ".git" / "x.cfg"))
    _git(root, "config", "include.path", "x.cfg")
    with pytest.raises(errors.GitError) as caught:
        git_history.worktree_files(root, "HEAD")
    said = caught.value.safe_message
    assert said.endswith("remove it from the repository's config: the section in .git/x.cfg")
    assert "--remove-section" not in said


def _trust_drivers(root: pathlib.Path) -> None:
    """Set both `[git]` keys in the repository's agent6 config, as `config set --repo` does."""
    config = paths.repo_config_path(root)
    config.parent.mkdir(parents=True, exist_ok=True)
    config.write_text("[git]\nrun_repo_hooks = true\nrun_repo_drivers = true\n", encoding="utf-8")


def _blanked(argv: Sequence[str]) -> bool:
    """Return whether a git argv runs with the repository's hooks or filter `x` switched off."""
    return "core.hooksPath=/dev/null" in argv or (
        f"--config-env=filter.x.clean={git_policy.BLANK_ENV}" in argv
    )


def test_a_command_runs_git_under_its_configs_hook_and_driver_keys(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A command that sets no policy ran git with hooks and drivers off, whatever its config set."""
    root = _rigged(tmp_path / "r")
    _trust_drivers(root)
    monkeypatch.chdir(root)
    seen: list[tuple[str, ...]] = []
    invocation = git_command.invocation

    def recorded(*args: Any, **kwargs: Any) -> tuple[tuple[str, ...], dict[str, str]]:
        argv, env = invocation(*args, **kwargs)
        seen.append(argv)
        return argv, env

    monkeypatch.setattr(git_command, "invocation", recorded)
    assert cli_entry.main(["config", "show"]) == 0
    assert seen
    assert not [argv for argv in seen if _blanked(argv)]


def test_each_remedy_the_note_names_lets_the_read_run(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Trusting the repository's drivers, or the filter moved to the global config, reads."""
    root = _rigged(tmp_path / "r")
    git_policy.set_policy(git_policy.GitPolicy(honor_repo_drivers=True))
    assert [f.path for f in git_history.worktree_files(root, "HEAD")] == ["f.txt"]
    git_policy.set_policy(git_policy.GitPolicy())
    home = tmp_path / "home"
    home.mkdir()
    (home / ".gitconfig").write_text(
        '[filter "x"]\n\tclean = cat\n\tsmudge = cat\n\trequired = true\n', encoding="utf-8"
    )
    monkeypatch.setenv("HOME", str(home))
    # Defined in both, the repository's definition blanks the global one as well.
    with pytest.raises(errors.GitError, match="marked required"):
        git_history.worktree_files(root, "HEAD")
    _git(root, "config", "--remove-section", "filter.x")
    assert [f.path for f in git_history.worktree_files(root, "HEAD")] == ["f.txt"]


def test_the_worktree_status_fails_instead_of_reading_clean(tmp_path: pathlib.Path) -> None:
    """`git status` exited 128 and its empty output read as a clean worktree.

    The run's start gate, its dirty-tree question and the Files tab all read it: an edited
    file read unchanged.
    """
    root = _rigged(tmp_path / "r")
    reads = (
        lambda: status_read.status(root),
        lambda: status_read.modified_paths(root),
        lambda: status_read.untracked_paths(root),
        lambda: status_read.paths_dirty(root, ("f.txt",)),
        lambda: git_files.worktree_tree_files(root),
    )
    for read in reads:
        with pytest.raises(errors.GitError, match="filter 'x' is marked required"):
            read()


def test_a_status_git_fails_reads_outside_git_only_where_no_repository_is(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A filter that printed git's "not a git repository" line made an edited tree read clean."""
    home = tmp_path / "home"
    home.mkdir()
    helper = home / "helper.sh"
    helper.write_text(
        "#!/bin/sh\necho 'fatal: not a git repository (or any of the parent directories): .git'"
        " >&2\nexit 1\n",
        encoding="utf-8",
    )
    helper.chmod(0o755)
    (home / ".gitconfig").write_text(
        f'[filter "h"]\n\tclean = {helper}\n\trequired = true\n', encoding="utf-8"
    )
    monkeypatch.setenv("HOME", str(home))
    root = tmp_path / "r"
    root.mkdir()
    _git(root, "init", "-q")
    (root / "f.txt").write_text("a\n", encoding="utf-8")
    _git(root, "add", "-A")
    _git(root, "commit", "-qm", "base")
    (root / ".gitattributes").write_text("*.txt filter=h\n", encoding="utf-8")
    (root / "f.txt").write_text("b\n", encoding="utf-8")
    for read in (lambda: status_read.status(root), lambda: git_read.porcelain_entries(root)):
        with pytest.raises(errors.GitError, match="clean filter 'h' failed"):
            read()
    assert git_read.porcelain_entries(tmp_path / "home") == []


def test_the_run_diff_fails_instead_of_reading_empty(tmp_path: pathlib.Path) -> None:
    """The run's diff since its base read "" when git failed, as if nothing changed."""
    root = _rigged(tmp_path / "r")
    head = _git(root, "rev-parse", "HEAD").strip()
    with pytest.raises(errors.GitError, match="filter 'x' is marked required"):
        tree_read.diff_since(root, head)
    with pytest.raises(errors.GitError, match="filter 'x' is marked required"):
        run_chain.RunChain(root, base_sha=head).diff_since_base()


def test_a_worktree_comparison_git_cannot_make_raises(tmp_path: pathlib.Path) -> None:
    """`diff --quiet` exited 128 and read as "differs", the same answer as an edit."""
    root = _rigged(tmp_path / "r")
    with pytest.raises(errors.GitError, match="filter 'x' is marked required"):
        tree_read.worktree_matches(root, "HEAD", ["f.txt"])
    # A file the filter does not cover still compares.
    assert tree_read.worktree_matches(root, "HEAD", [".gitattributes"])


def test_an_ignore_check_git_refuses_raises(tmp_path: pathlib.Path) -> None:
    """`check-ignore` exited 128 and every candidate read as not ignored."""
    root = _rigged(tmp_path / "r")
    (root / "d").mkdir()
    (root / "link").symlink_to("d")
    with pytest.raises(errors.GitError, match="beyond a symbolic link"):
        git_read.unignored(root, ("link/x",))
    assert git_read.unignored(root, ("d/x",)) == ("d/x",)


def test_a_scoped_gate_over_an_unreadable_diff_says_why(tmp_path: pathlib.Path) -> None:
    """The run's diff read empty when git failed, and the gate went unscoped without a word."""
    root = _rigged(tmp_path / "r")
    head = _git(root, "rev-parse", "HEAD").strip()
    logged: list[str] = []
    dispatcher = mock.MagicMock(last_verification=None, verify_withheld=False)
    dispatcher.command_policy.return_value = "allow"
    harness = loop.Harness(
        build_parts=functools.partial(
            driver_parts.assemble,
            chain=run_chain.RunChain(root, base_sha=head),
            config=config_model.Config.model_validate(
                {"harness": {"verify": {"command": ["pytest"]}}}
            ),
            provider=mock.MagicMock(),
        ),
        dispatcher=dispatcher,
        logger=logged.append,
        mode="run",
    )
    assert harness.parts.gate.scope_paths(verify_verdict.VerifyVerdict()) == ()
    assert any(
        "git could not read the run's diff" in line and "filter 'x' is marked required" in line
        for line in logged
    )


def test_the_final_checkpoint_says_why_it_did_not_commit(tmp_path: pathlib.Path) -> None:
    """The run's last commit read the unreadable worktree as clean and skipped without a word."""
    root = _rigged(tmp_path / "r")
    head = _git(root, "rev-parse", "HEAD").strip()
    chain = run_chain.RunChain(root, ref="refs/agent6/s/head", fallback_parent=head)
    logged: list[str] = []
    points = run_checkpoint.Checkpoints(
        chain=chain,
        style="agent6",
        enabled=True,
        provider=mock.MagicMock(),
        log=logged.append,
        emit=mock.MagicMock(),
    )
    points.final(turn=1)
    assert any(
        "final checkpoint commit failed" in line and "filter 'x' is marked required" in line
        for line in logged
    )


def test_a_stop_summary_names_a_worktree_git_cannot_read(tmp_path: pathlib.Path) -> None:
    """A stopped run's summary said nothing of its worktree when git could not read it."""
    root = _rigged(tmp_path / "r")
    head = _git(root, "rev-parse", "HEAD").strip()
    chain = run_chain.RunChain(root, ref="refs/agent6/s/head", fallback_parent=head)
    assert "git could not read the worktree" in chain.dirty_note()


def test_a_worktree_git_cannot_read_is_kept_with_the_reason(tmp_path: pathlib.Path) -> None:
    """`sessions remove` and `prune` read the fault as no dirt and deleted the worktree."""
    root = _rigged(tmp_path / "r")
    _git(root, "checkout", "-q", "--", "f.txt")
    head = _git(root, "rev-parse", "HEAD").strip()
    wt = tmp_path / "wt"
    _git(root, "worktree", "add", "-q", "--detach", str(wt))
    (wt / "f.txt").write_text("work\n", encoding="utf-8")
    dirt = fork_worktrees.uncommitted_in_worktree(wt, (head,))
    assert dirt.startswith("may hold work git could not read: ")
    assert "filter 'x' is marked required" in dirt and "\n" not in dirt
    assert fork_worktrees.remove_fork_worktree(root, wt, (head,)) == (False, dirt)
    assert (wt / "f.txt").read_text(encoding="utf-8") == "work\n"


def test_a_read_of_head_alone_does_not_need_the_worktree(tmp_path: pathlib.Path) -> None:
    """HEAD and the branch were read with the whole status, so git's failure on a file failed it.

    `agent6 ask`'s repository summary stopped on it, as did `sessions prune`.
    """
    root = _rigged(tmp_path / "r")
    head = _git(root, "rev-parse", "HEAD").strip()
    branch = _git(root, "branch", "--show-current").strip()
    with pytest.raises(errors.GitError, match="filter 'x' is marked required"):
        status_read.status(root)
    assert status_read.head_commit(root) == (head, branch)
    summary = repo_context.load_repo_summary(root)
    assert (summary.head_sha, summary.branch) == (head, branch)


def _chain(tmp_path: pathlib.Path, *, per_turn: bool = True) -> run_chain.RunChain:
    """Return a run's chain over a worktree git cannot read; a command, not an edit, changed it."""
    root = _rigged(tmp_path / "r")
    head = _git(root, "rev-parse", "HEAD").strip()
    return run_chain.RunChain(
        root, ref="refs/agent6/s/head", fallback_parent=head, per_turn=per_turn
    )


@pytest.mark.parametrize("per_turn", [True, False], ids=["commit_per_turn", "no_commit_per_turn"])
def test_a_turn_over_an_unreadable_worktree_reports_why_it_did_not_commit(
    tmp_path: pathlib.Path, per_turn: bool
) -> None:
    """The turn read the fault as an unchanged tree and skipped its checkpoint without a word.

    Read as an edit instead, it armed the settled nudge for a run that never edited, and
    under `git.commit_per_turn = false` nothing said why.
    """
    logged: list[str] = []
    events = mock.MagicMock()
    harness = loop.Harness(
        build_parts=functools.partial(
            driver_parts.assemble,
            chain=_chain(tmp_path, per_turn=per_turn),
            config=config_model.Config(),
            provider=mock.MagicMock(),
        ),
        dispatcher=mock.MagicMock(last_verification=None, verify_withheld=False, execution_id="e"),
        logger=logged.append,
        events=events,
        mode="run",
    )
    resp = provider_types.ProviderResponse(
        text="",
        tool_uses=(),
        stop_reason="end_turn",
        input_tokens=1,
        output_tokens=1,
        cache_read_tokens=0,
        cache_write_tokens=0,
    )
    turn = loop_state.TurnState(
        number=1, resp=resp, assistant=loop_conversation.AssistantMessage((), ())
    )
    state = loop_state.LoopState(original_task="t", tool_calls=0)
    loop_tools.turn_auto_commit_and_metric(harness, state, turn)
    (said,) = [line for line in logged if "filter 'x' is marked required" in line]
    assert said.startswith("[agent6]   worktree read failed: ")
    (failed,) = [c.args[0] for c in events.emit.call_args_list]
    assert type(failed).__name__ == "CheckpointFailed" and "marked required" in failed.error
    assert state.settled.gateless_ever_edited is False


def test_children_are_not_cut_from_a_worktree_git_cannot_read(tmp_path: pathlib.Path) -> None:
    """The dispatch read the fault as a committed tree and went on to cut children from it."""
    logged: list[str] = []
    dispatcher = parallel_dispatch.ParallelDispatcher(
        chain=_chain(tmp_path),
        curator=None,
        max_children=1,
        child_spawner=None,
        save_snapshot=mock.MagicMock(),
        log=logged.append,
        emit=mock.MagicMock(),
        emit_graph_snapshot=mock.MagicMock(),
    )
    assert "git could not read the working tree" in dispatcher.ensure_clean(
        1, "the parallel tool dispatch"
    )
    assert any("filter 'x' is marked required" in line for line in logged)


def test_a_discard_git_would_turn_into_a_delete_is_refused(tmp_path: pathlib.Path) -> None:
    """The web Git page's discard left the file deleted: git removes it, then the smudge fails."""
    root = _rigged(tmp_path / "r")
    # A new size reads as changed without the clean filter, so git goes on to the smudge.
    (root / "f.txt").write_text("longer\n", encoding="utf-8")
    with pytest.raises(git_model.GitRequestError, match="filter 'x' is marked required"):
        git_model.discard(root, "f.txt")
    assert (root / "f.txt").read_text(encoding="utf-8") == "longer\n"
    # A file the filter does not cover still restores.
    (root / ".gitattributes").write_text("*.txt filter=x\n# edited\n", encoding="utf-8")
    assert git_model.discard(root, ".gitattributes") == "restored .gitattributes"
    assert (root / ".gitattributes").read_text(encoding="utf-8") == "*.txt filter=x\n"


def _restore_fails(root: pathlib.Path, rel: str) -> errors.GitError:
    """Run a restore that git fails; return its error after checking it left no trace."""
    before = {p.name: p.read_bytes() for p in (root / rel).parent.iterdir() if p.is_file()}
    with pytest.raises(errors.GitError) as caught:
        index_ops.restore_worktree_file(root, rel)
    after = {p.name: p.read_bytes() for p in (root / rel).parent.iterdir() if p.is_file()}
    assert after == before
    for said in (str(caught.value), caught.value.safe_message):
        assert said.startswith(f"{rel} was not restored and is as it was.\n")
    return caught.value


def test_a_restore_git_fails_on_a_filter_leaves_the_file_as_it_was(tmp_path: pathlib.Path) -> None:
    """A failed smudge left the file deleted, and the precheck let both cases through.

    A `.gitattributes` edit that stops covering itself reads unfiltered to the precheck, while
    git restores it under the index's copy; a required filter in the global config runs.
    """
    root = _rigged(tmp_path / "r")
    (root / ".gitattributes").write_text("* filter=x\n", encoding="utf-8")
    _git(root, "add", ".gitattributes")
    _git(root, "commit", "-qm", "cover the attributes too")
    (root / ".gitattributes").write_text("*.md filter=x\n# edited\n", encoding="utf-8")
    assert "filter 'x' is marked required" in str(_restore_fails(root, ".gitattributes"))

    home = tmp_path / "home"
    home.mkdir()
    (home / ".gitconfig").write_text(
        '[filter "g"]\n\tclean = cat\n\tsmudge = false\n\trequired = true\n', encoding="utf-8"
    )
    other = tmp_path / "g"
    other.mkdir()
    _git(other, "init", "-q")
    (other / ".gitattributes").write_text("*.txt filter=g\n", encoding="utf-8")
    (other / "f.txt").write_text("a\n", encoding="utf-8")
    _git(other, "add", "-A")
    _git(other, "commit", "-qm", "base")
    (other / "f.txt").write_text("longer edit\n", encoding="utf-8")
    with mock.patch.dict("os.environ", {"HOME": str(home)}):
        assert "external filter 'false' failed" in str(_restore_fails(other, "f.txt"))


def test_a_restore_that_succeeds_leaves_no_copy_behind(tmp_path: pathlib.Path) -> None:
    root = _rigged(tmp_path / "r")
    (root / "sub").mkdir()
    (root / "sub" / "g.md").write_text("one\n", encoding="utf-8")
    _git(root, "add", "sub")
    _git(root, "commit", "-qm", "sub")
    (root / "sub" / "g.md").write_text("two\n", encoding="utf-8")
    index_ops.restore_worktree_file(root, "sub/g.md")
    assert [p.name for p in (root / "sub").iterdir()] == ["g.md"]
    assert (root / "sub" / "g.md").read_text(encoding="utf-8") == "one\n"


def _edited_sub(tmp_path: pathlib.Path) -> pathlib.Path:
    """Return a rigged repository with `sub/g.md` committed and then edited."""
    root = _rigged(tmp_path / "r")
    (root / "sub").mkdir()
    (root / "sub" / "g.md").write_text("one\n", encoding="utf-8")
    _git(root, "add", "sub")
    _git(root, "commit", "-qm", "sub")
    (root / "sub" / "g.md").write_text("two\n", encoding="utf-8")
    return root


@pytest.mark.skipif(os.geteuid() == 0, reason="root writes into a read-only directory")
def test_a_restore_in_a_directory_that_takes_no_new_name_is_refused(
    tmp_path: pathlib.Path,
) -> None:
    """Setting the file aside raised `PermissionError`, which the Git page answered with 500."""
    root = _edited_sub(tmp_path)
    (root / "sub").chmod(0o555)
    try:
        with pytest.raises(errors.GitError) as caught:
            index_ops.restore_worktree_file(root, "sub/g.md")
    finally:
        (root / "sub").chmod(0o755)
    assert str(caught.value) == (
        "sub/g.md was not restored and is as it was.\n"
        "It could not be moved aside: Permission denied."
    )
    assert [p.name for p in (root / "sub").iterdir()] == ["g.md"]
    assert (root / "sub" / "g.md").read_text(encoding="utf-8") == "two\n"


def test_a_restore_whose_file_goes_away_is_refused_and_leaves_no_copy(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The file went away before it moved aside: `FileNotFoundError`, and an empty copy stayed."""
    root = _edited_sub(tmp_path)
    mkstemp = tempfile.mkstemp

    def gone(*args: Any, **kwargs: Any) -> tuple[int, str]:
        made = mkstemp(*args, **kwargs)
        (root / "sub" / "g.md").unlink()
        return made

    monkeypatch.setattr(tempfile, "mkstemp", gone)
    with pytest.raises(errors.GitError, match="It could not be moved aside: No such file"):
        index_ops.restore_worktree_file(root, "sub/g.md")
    assert list((root / "sub").iterdir()) == []


@pytest.mark.skipif(os.geteuid() == 0, reason="root writes into a read-only directory")
def test_a_restore_that_cannot_put_the_file_back_says_where_it_is(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Putting the file back raised `PermissionError` over git's failure, and hid the copy."""
    root = _edited_sub(tmp_path)
    run = git_command.run

    def failing(repo: pathlib.Path, *args: str, **kwargs: Any) -> kinds.CommandResult:
        if args[:1] != ("restore",):
            return run(repo, *args, **kwargs)
        (root / "sub").chmod(0o555)
        raise errors.GitError("git restore failed")

    monkeypatch.setattr(git_command, "run", failing)
    try:
        with pytest.raises(errors.GitError) as caught:
            index_ops.restore_worktree_file(root, "sub/g.md")
    finally:
        (root / "sub").chmod(0o755)
    (copy,) = (root / "sub").iterdir()
    assert str(caught.value) == (
        f"sub/g.md was not restored, and could not be put back (Permission denied):"
        f" it is at sub/{copy.name}.\ngit restore failed"
    )
    assert copy.read_text(encoding="utf-8") == "two\n"


def test_a_discard_whose_status_read_fails_is_refused(tmp_path: pathlib.Path) -> None:
    """A same-size edit failed the discard's status read, which escaped as HTTP 500.

    The read's error is the page's refusal, its safe reason the 422's text.
    """
    root = _rigged(tmp_path / "r")
    with pytest.raises(errors.GitError) as caught:
        git_model.discard(root, "f.txt")
    said = caught.value.safe_message
    assert said.startswith("git status failed (exit 128); its diagnostic is withheld")
    assert "filter 'x' is marked required" in said
    assert (root / "f.txt").read_text(encoding="utf-8") == "b\n"


@pytest.mark.parametrize("switch", [False, True], ids=["sync", "switch"])
@pytest.mark.parametrize("attributes", ["destination", "worktree"])
def test_a_checkout_refuses_a_required_filter_before_moving_files(
    tmp_path: pathlib.Path, switch: bool, attributes: str
) -> None:
    """A failed smudge can leave even a clean worktree half checked out."""
    root = tmp_path
    _git(root, "init", "-q")
    _git(root, "config", "filter.rig.required", "true")
    _git(root, "config", "filter.rig.clean", "cat")
    _git(root, "config", "filter.rig.smudge", "cat")
    attrs = root / ".gitattributes"
    if attributes == "destination":
        attrs.write_text("*.bin filter=rig\n", encoding="utf-8")
    asset = root / "asset.bin"
    asset.write_bytes(b"old")
    _git(root, "add", ".")
    _git(root, "commit", "-qm", "old content")
    _git(root, "branch", "previous")
    asset.unlink()
    attrs.unlink(missing_ok=True)
    other = root / "other"
    other.write_bytes(b"new")
    _git(root, "add", "-A")
    _git(root, "commit", "-qm", "replace asset")
    if attributes == "worktree":
        attrs.write_text("*.bin filter=rig\n", encoding="utf-8")
    with pytest.raises(git_model.GitRequestError if switch else errors.GitError) as caught:
        if switch:
            git_model.switch(root, "previous")
        else:
            git_ops.sync_worktree(root, "HEAD", "previous")
    assert other.exists(), str(caught.value)
    assert other.read_bytes() == b"new"
    assert not asset.exists()
    assert "filter 'rig' is marked required" in str(caught.value)
    assert "asset.bin" in str(caught.value)

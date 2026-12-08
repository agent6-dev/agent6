# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""`agent6 init`: scaffold a workspace and offer the git setup."""

from __future__ import annotations

import pathlib
import sys

from agent6 import errors, paths
from agent6.config import layer, validation
from agent6.config import model as config_model
from agent6.ui.cli import common, init_wizard
from agent6.vcs.git import ops as git_ops
from agent6.vcs.git import read as git_read

_SCAFFOLD_COMMIT_MESSAGE = "chore: scaffold agent6 config"


def _workspace_rel_paths(root: pathlib.Path, created: tuple[pathlib.Path, ...]) -> tuple[str, ...]:
    """Return the created paths that exist under the root, relative to it."""
    return tuple(
        str(p.relative_to(root)) for p in created if p.exists() and root in p.resolve().parents
    )


def _scaffold_rel_paths(root: pathlib.Path, created: tuple[pathlib.Path, ...]) -> tuple[str, ...]:
    """Return the repo-relative scaffold files git would record.

    The per-repo config lives under the state dir, never here. `unignored` drops what the
    just-written .gitignore covers, so nothing is ever `git add -f`; a path with nothing
    pending is dropped too, so the commit line names what the commit holds.

    Args:
        root: The workspace.
        created: The paths init wrote.

    Returns:
        The paths; empty when nothing is left to commit.
    """
    candidates = git_read.unignored(root, _workspace_rel_paths(root, created))
    return tuple(rel for rel in candidates if git_read.paths_dirty(root, (rel,)))


def _offer_git_setup(
    root: pathlib.Path, created: tuple[pathlib.Path, ...], *, interactive: bool
) -> None:
    """Leave the repo ready for `agent6 run`.

    In a non-repo, offer to `git init` and commit the scaffold (non-interactively, print the
    commands); in a repo, offer to commit the uncommitted scaffold, which would otherwise
    make `agent6 run` refuse on a dirty tree.

    Args:
        root: The workspace.
        created: The paths init wrote.
        interactive: Ask before acting.
    """
    if git_read.is_git_repo(root):
        _offer_scaffold_commit(root, created, interactive=interactive)
        return
    print()
    if not interactive:
        print(f"Note: {root} is not a git repository; `agent6 run`/`plan` need one.")
        rel = _workspace_rel_paths(root, created)
        if rel:
            print(f'  Run: git init && git add {" ".join(rel)} && git commit -m "initial commit"')
        else:
            print("  Run: git init, then review and commit the files you want tracked.")
        return
    if not init_wizard._ask(
        "This directory is not a git repository. Initialise one now?", default=True
    ):
        print("  Skipped. `agent6 run` needs a repo; run `git init` here first.")
        return
    try:
        git_ops.init_repo(root)
    except errors.GitError as exc:
        print(f"  git init failed: {exc}")
        return
    print("  created: .git/  (git init)")
    rel = _scaffold_rel_paths(root, created)
    if not rel:
        print("  (nothing to commit; the created files are all gitignored)")
        return
    if not init_wizard._ask("Commit the files agent6 just created?", default=True):
        print(f"  Not committed. When ready: git add {' '.join(rel)} && git commit")
        return
    try:
        git_ops.commit_paths(root, _SCAFFOLD_COMMIT_MESSAGE, rel)
        print(f"  committed the agent6 scaffold ({', '.join(rel)})")
    except errors.GitError as exc:
        # Most likely a missing git identity, actionable, not fatal.
        print(f"  commit skipped: {exc}")
        print(f"  Set git user.name / user.email, then: git add {' '.join(rel)} && git commit")


def _offer_scaffold_commit(
    root: pathlib.Path, created: tuple[pathlib.Path, ...], *, interactive: bool
) -> None:
    """Offer to commit the scaffold in an existing repo.

    Auto-yes when non-interactive; when declined or the commit fails, print the exact
    command so the advertised next step works.

    Args:
        root: The repo.
        created: The paths init wrote.
        interactive: Ask before committing.
    """
    rel = _scaffold_rel_paths(root, created)
    if not rel:
        return
    try:
        if not git_read.paths_dirty(root, rel):
            # Already committed; a whole-tree check would false-trigger on unrelated work.
            return
    except errors.GitError:
        return
    manual = f"git add {' '.join(rel)} && git commit -m '{_SCAFFOLD_COMMIT_MESSAGE}'"
    print()
    if interactive and not init_wizard._ask(
        "Commit the agent6 scaffold now (`agent6 run` needs a clean tree)?", default=True
    ):
        print(f"  Not committed. Before `agent6 run`: {manual}")
        return
    try:
        git_ops.commit_paths(root, _SCAFFOLD_COMMIT_MESSAGE, rel)
    except errors.GitError as exc:
        print(f"  commit failed: {exc}")
        print(f"  Commit it yourself before `agent6 run`: {manual}")
        return
    print(f"  committed the agent6 scaffold ({', '.join(rel)})")


def _print_next_steps(cwd: pathlib.Path, config_paths: tuple[pathlib.Path, ...]) -> None:
    """Print the commands still between this repo and a first run.

    `connect` and `model` appear only while the effective config lacks a provider or a
    worker model.

    Args:
        cwd: The repo.
        config_paths: The `--config` files in command-line order, if any.
    """
    try:
        cfg: config_model.Config | None = layer.load_effective(cwd, config_paths).config
    except validation.ConfigError:
        cfg = None
    print()
    print("Next:")
    if cfg is None or not cfg.providers:
        print("  agent6 connect                 # add a provider + API key (global)")
    if cfg is None or cfg.models.resolve("default") is None:
        print("  agent6 model default <provider>/<model>  # set the required default")
    print("  agent6 config show             # audit the effective config")
    gated = cfg is not None and bool(cfg.harness.verify.argv)
    print('  agent6 run "<task>"' + ("" if gated else "            # verify is inferred per run"))


def _cmd_init(
    *, ecosystem: str, assume_yes: bool = False, config_paths: tuple[pathlib.Path, ...] = ()
) -> int:
    """Scaffold the workspace, offer the git setup, and print the next steps.

    Args:
        ecosystem: The language ecosystem the scaffold targets.
        assume_yes: Take every default without a TTY.
        config_paths: The `--config` files in command-line order, if any.

    Returns:
        The exit code; 2 without a TTY or `--yes`.

    Raises:
        OperatorError: The effective config is invalid; the message names the way out.
    """
    cwd = pathlib.Path.cwd()
    target = paths.repo_config_path(cwd)
    if not assume_yes and not sys.stdin.isatty():
        # Consent to write files comes from a TTY or --yes.
        common.error("no input. stdin is not a TTY; re-run with --yes to accept every default.")
        return 2
    interactive = not assume_yes
    # A scaffold path init leaves untouched is the operator's: excluded from the commit, reported.
    scaffold_all = (cwd / "AGENTS.md", cwd / ".gitignore")
    missing_before = tuple(p for p in scaffold_all if not p.exists())
    try:
        try:
            # agent6's first git call reads the config, so it sits under the same handler.
            if git_read.is_git_repo(cwd):
                theirs = tuple(
                    p for p in scaffold_all if git_read.paths_dirty(cwd, (str(p.relative_to(cwd)),))
                )
            else:
                theirs = tuple(p for p in scaffold_all if p.exists())
            rc = init_wizard.init_workspace(
                cwd,
                ecosystem=ecosystem,
                repo_config_target=target,
                interactive=interactive,
                config_paths=config_paths,
            )
        except validation.ConfigError as exc:
            # init is also the command that repairs a setup, so the refusal carries the way out.
            raise errors.OperatorError(
                f"{exc}\nFix or delete the invalid config, following the error above,"
                " then re-run `agent6 init`."
            ) from exc
        if rc == 0:
            # Only the repo-tracked scaffold; the per-repo config lives under the state dir.
            _offer_git_setup(
                cwd, tuple(p for p in scaffold_all if p not in theirs), interactive=interactive
            )
            # Only where a scaffold commit was on the table: outside a repo nothing was left out.
            dirty = (
                tuple(p for p in theirs if git_read.paths_dirty(cwd, (str(p.relative_to(cwd)),)))
                if git_read.is_git_repo(cwd)
                else ()
            )
            if dirty:
                names = ", ".join(sorted(p.name for p in dirty))
                print(f"  left uncommitted (already edited): {names}")
            _print_next_steps(cwd, config_paths)
        return rc
    finally:
        # Under sudo, nothing root-owned stays in the real user's trees, even after a failed step.
        paths.chown_to_real_user(target.parent)
        for path in missing_before:
            if path.exists():
                paths.chown_to_real_user(path)

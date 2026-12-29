# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""Pre-loop guards shared by `agent6 run` and `resume`.

Refusals, startup warnings, branch-base resolution and per-run verify-command
resolution. The interactive confirm prompts live in `ui/cli/preflight_prompts` and are
injected by the front-end.
"""

from __future__ import annotations

import contextlib
import dataclasses
import pathlib
import shlex
from collections.abc import Callable, Collection, Iterable, Sequence
from typing import Literal

from agent6 import budget as agent6_budget
from agent6 import errors, grammar, host_path, kinds, paths, terminal
from agent6.app import reporter as app_reporter
from agent6.app import role_providers
from agent6.app.session import setup as session_setup
from agent6.config import model as config_model
from agent6.config import provider_config
from agent6.harness import run_chain
from agent6.harness.prompt import repo_context
from agent6.models import pricing, validate
from agent6.providers import provider_types
from agent6.sessions import event_log, ipc_approvals, journal_gates, manifest
from agent6.tools import schema, target_policy, verify_infer
from agent6.vcs.git import index_ops, ref_read, status_read, tree_read, worktree_ops
from agent6.vcs.git import read as git_read
from agent6.viewmodel import format, listing


class SessionRefusedError(Exception):
    """A preflight refusal already reported; the caller exits with `rc`.

    Attributes:
        rc: The process exit code.
    """

    def __init__(self, rc: int) -> None:
        super().__init__(f"session refused (exit {rc})")
        self.rc = rc


def _by_model(pairs: Iterable[tuple[str, str]]) -> list[str]:
    """Return one entry per model with the roles that use it: `'m' (planner, worker)`.

    Args:
        pairs: The `(role, model)` pairs; a role may be "".

    Returns:
        The entries, sorted by model; a model with no role reads `'m'`.
    """
    roles: dict[str, set[str]] = {}
    for role, model in pairs:
        roles.setdefault(model, set()).update({role} if role else ())
    return [
        f"{model!r} ({', '.join(sorted(used))})" if used else repr(model)
        for model, used in sorted(roles.items())
    ]


def budget_preflight(
    cfg: config_model.Config,
    routes: Iterable[tuple[str, str]] | None = None,
    *,
    reporter: app_reporter.Reporter = app_reporter.STDIO_REPORTER,
    announced_plans: set[kinds.ModelRoute] | None = None,
) -> str | None:
    """Judge the budget config against every statically reachable model, before any spend.

    A zero `max_tokens_fallback` refuses an unpriced model, a zero `max_usd` refuses a
    priced one, a zero `max_plan_points` refuses a plan-metered one; otherwise each unpriced
    or plan-metered model gets a notice naming its bound and the roles that bring its route. A
    model chosen later (a `/parallel` child spec) is caught by the tracker's runtime backstop.

    Args:
        cfg: The run's config.
        routes: The exact `(provider, model)` routes to judge; None uses the config's
            roles and reviewers.
        reporter: Receives the notices.
        announced_plans: The plan routes already announced in this execution, updated after
            each note. None checks and announces independently.

    Returns:
        The refusal, or None when the budget admits every route.
    """
    if routes is None:
        own = {
            role: kinds.ModelRoute(rm.provider, rm.model)
            for role, rm in cfg.models.configured().items()
        }
        reachable = {
            (role, route)
            for role, route in own.items()
            # `default` stands for a role on its route: a resume sets the recorded route on a role.
            if role == "default" or route != own.get("default")
        }
        for entry in cfg.review.reviewers:
            # One without a model brings no route beside the reviewer role's.
            if entry.model and (rm := cfg.models.resolve_reviewer(entry)) is not None:
                reachable.add((f"reviewer {entry.focus}", kinds.ModelRoute(rm.provider, rm.model)))
    else:
        # A machine's states carry routes with no role of the run's config.
        reachable = {("", kinds.ModelRoute(prov, m)) for prov, m in routes if m}

    # Plan-metered routes live in the percent ledger, never in the fallback spend.
    plans = {
        (role, route)
        for role, route in reachable
        if provider_config.plan_metered(cfg.providers.get(route.provider))
    }
    if cfg.budget.max_plan_points == 0.0 and plans:
        plan_models = _by_model((role, route.model) for role, route in plans)
        return (
            "the plan cap is 0 (plan-metered calls refused), but "
            f"{', '.join(plan_models)} route"
            f"{'s' if len(plan_models) == 1 else ''} through a subscription plan."
            " Raise --max-plan-points or [budget].max_plan_points, or reroute those roles."
        )
    priced_roles: list[tuple[str, str]] = []
    unpriced_roles: list[tuple[str, str]] = []
    sources: set[str] = set()
    for role, route in reachable - plans:
        if pricing.lookup_price(route, cfg.providers) is not None:
            priced_roles.append((role, route.spec))
            continue
        unpriced_roles.append((role, route.spec))
        entry = cfg.providers.get(route.provider)
        if isinstance(entry, provider_config.PricedProviderEntry) and entry.price_list_fallback:
            read = pricing.price_list_read(entry.price_list_fallback)
            reason = "no matching price" if read else "the list could not be read"
            sources.add(
                f"providers.{route.provider}.price_list_fallback ="
                f" {entry.price_list_fallback!r} ({reason})"
            )
    priced = _by_model(priced_roles)
    unpriced = _by_model(unpriced_roles)
    detail = " " + "; ".join(sorted(sources)) + "." if sources else ""
    if cfg.budget.max_tokens_fallback == 0 and unpriced:
        return (
            "[budget].max_tokens_fallback is 0 (unmetered calls refused), but "
            f"{', '.join(unpriced)} carr{'ies' if len(unpriced) == 1 else 'y'}"
            f" no price data.{detail} Raise max_tokens_fallback or use priced models."
        )
    if cfg.budget.max_usd == 0.0 and priced:
        return (
            "[budget].max_usd is 0 (metered calls refused), but "
            f"{', '.join(priced)} {'is' if len(priced) == 1 else 'are'} priced."
            " Raise max_usd or use unpriced/local models."
        )
    if unpriced:
        fb = cfg.budget.max_tokens_fallback
        bound = "unlimited tokens" if fb == -1 else f"{fb:,} fallback tokens"
        reporter.note(
            f"{', '.join(unpriced)} ha"
            f"{'s' if len(unpriced) == 1 else 've'} no price data.{detail}"
            f" Reported costs count toward max_usd. Without a reported cost: {bound}."
        )
    announced = set() if announced_plans is None else announced_plans
    fresh = {(role, route) for role, route in plans if route not in announced}
    if fresh:
        plan_models = _by_model((role, route.model) for role, route in fresh)
        pct = cfg.budget.max_plan_points
        point = "point" if pct == 1 else "points"
        bound = "the plan itself" if pct == -1 else f"max_plan_points {pct:g} {point} per run"
        tick = (
            " The account reports whole percents, so a cap this small can end the run on"
            " its first tick."
            if 0 < pct < 3
            else ""
        )
        reporter.note(
            f"If called, {', '.join(plan_models)} draw"
            f"{'s' if len(plan_models) == 1 else ''} on a subscription plan"
            f" (bounded by {bound}).{tick} Observed credit declines count toward max_usd."
        )
        announced.update(route for _, route in fresh)
    return None


def note_unpriced_search(
    cfg: config_model.Config,
    mode: str,
    *,
    reporter: app_reporter.Reporter = app_reporter.STDIO_REPORTER,
) -> None:
    """Say once that the hosted web search's fee is unpriced, when the mode offers the search.

    A plan covers its searches and a listed per-search rate prices them; without either the
    searches are counted and the USD total is a lower bound.

    Args:
        cfg: The run's config.
        mode: The session mode.
        reporter: Receives the notice.
    """
    worker = cfg.models.resolve("worker")
    if worker is None or not cfg.offers_web_search(mode):
        return
    route = kinds.ModelRoute(worker.provider, worker.model)
    quote = pricing.lookup_price(route, cfg.providers)
    if provider_config.plan_metered(cfg.providers[worker.provider]) or (
        quote is not None and quote.web_search_usd is not None
    ):
        return
    reporter.note(
        f"providers.{worker.provider}.web_search: no per-search price for {route.spec!r}."
        " Searches are counted; their fee is not, so the USD total is a lower bound."
    )


def warn_if_prompt_override_incomplete(
    cfg: config_model.Config, *, reporter: app_reporter.Reporter = app_reporter.STDIO_REPORTER
) -> None:
    """Warn when a custom `harness.prompt.system_prompt_file` omits a core tool contract.

    `finish_session` is the only clean exit and an edit primitive is needed to do
    work; the override is operator-owned, so this warns rather than blocks.

    Args:
        cfg: The run's config.
        reporter: Receives the warning.
    """
    path = cfg.harness.prompt.system_prompt_file
    if not path:
        return
    try:
        text = pathlib.Path(path).expanduser().read_text(encoding="utf-8")
    except OSError:
        return  # config validation enforces existence
    missing = [t for t in ("finish_session",) if t not in text]
    if "apply_edit" not in text and "apply_patch" not in text:
        missing.append("apply_edit/apply_patch")
    if missing:
        # Name every absent capability, not the first one.
        actions = []
        if "finish_session" in missing:
            actions.append("terminate")
        if "apply_edit/apply_patch" in missing:
            actions.append("make edits")
        reporter.warn(
            f"custom system_prompt_file ({path}) does not mention "
            f"{', '.join(missing)}; the worker may not know how to "
            f"{' or '.join(actions)}. The override "
            "replaces the built-in run-mode base, so the tool contracts are yours "
            "to preserve. Inspect the assembled prompt with `agent6 prompt show`."
        )


@dataclasses.dataclass(frozen=True, slots=True)
class GitPreflight:
    """Where the run starts.

    Attributes:
        base_sha: HEAD at submission; empty for ask.
        base_branch: The checked-out branch at submission; empty for ask.
    """

    base_sha: str
    base_branch: str


def git_preflight(
    cwd: pathlib.Path,
    cfg: config_model.Config,
    mode: str,
    *,
    confirm_run_on_run_branch: Callable[[str], bool],
    reporter: app_reporter.Reporter,
) -> GitPreflight:
    """Run the git checks a session needs before it creates anything.

    The git ops policy is applied from the lifecycle's own config, so a repo that
    opted into its own hooks gets them on every surface.

    Args:
        cwd: The workspace.
        cfg: The run's config.
        mode: The session mode; ask skips the commit-oriented checks.
        confirm_run_on_run_branch: Asked whether to start on another run's branch.
        reporter: Receives each refusal.

    Returns:
        The base commit and branch.

    Raises:
        SessionRefusedError: A check refused; the refusal is already reported.
    """
    session_setup.apply_git_ops_policy(cfg)
    identity = git_read.CommitIdentity(name=cfg.git.commit.name, email=cfg.git.commit.email)
    # ask is read-only and may run outside a git repo.
    if mode == "ask":
        return GitPreflight(base_sha="", base_branch="")
    try:
        git_read.verify_git_identity(cwd, identity)
        # Captured before a run branch exists: `sessions diff` needs the start point.
        pre_status = status_read.status(cwd)
    except errors.GitError as exc:
        reporter.error(str(exc))
        raise SessionRefusedError(2) from exc
    # A run started on another run's branch piles onto unmerged work: confirm first.
    if (
        mode == "run"
        and pre_status.branch.startswith("agent6/")
        and not confirm_run_on_run_branch(pre_status.branch)
    ):
        reporter.note(
            "aborted. Merge (agent6 sessions merge) or switch branches first, then re-run."
        )
        raise SessionRefusedError(2)
    return GitPreflight(base_sha=pre_status.head_sha, base_branch=pre_status.branch)


# What a run does with uncommitted changes to tracked files; untracked files stay out.
DirtyTreeChoice = Literal["stash", "include", "cancel"]
DIRTY_TREE_OPTIONS: tuple[DirtyTreeChoice, ...] = ("stash", "include", "cancel")


def unmerged_run_holding_the_tree(
    cwd: pathlib.Path, state_dir: pathlib.Path, *, except_id: str, modified: Sequence[str]
) -> str:
    """Find the unmerged run whose chain tip holds the working tree's modified files.

    A run's edits sit uncommitted on the checkout until its branch is merged; naming
    that run points the dirty-tree question at the merge. The match is per file, so a
    later commit on the base does not hide it.

    Args:
        cwd: The workspace.
        state_dir: The repo's state directory.
        except_id: The session id to skip.
        modified: The modified tracked paths.

    Returns:
        The newest such run's id, or "".
    """
    if not modified:
        return ""
    for d in listing.session_dirs(state_dir, buckets=("runs",))[:10]:
        if d.name == except_id:
            continue
        with contextlib.suppress(manifest.ManifestError):
            if manifest.read_manifest(d).merged is not None:
                continue
        tip = ref_read.chain_tip(cwd, ref_read.chain_ref_for(d.name))
        if tip is None:
            continue
        try:
            if tree_read.worktree_matches(cwd, tip, modified):
                return d.name
        except errors.GitError:
            return ""
    return ""


def included_run(
    cwd: pathlib.Path, session_id: str, *, base_sha: str, exclude: Collection[str]
) -> manifest.IncludedRun | None:
    """Return the unmerged run a new run takes in whole, when its start tree is that run's tip.

    A tree holding more or less than the tip (an operator edit on top, a file the commits
    leave out) records nothing: the run then stays unmerged.

    Args:
        cwd: The workspace.
        session_id: The unmerged run whose work the tree holds.
        base_sha: The commit the new run starts on, the seed of its first commit's tree.
        exclude: The new run's `untracked_at_start` and its hidden paths.

    Returns:
        The run and its chain tip, or None.
    """
    try:
        tip = ref_read.chain_tip(cwd, ref_read.chain_ref_for(session_id))
        if tip is None:
            return None
        start = git_read.worktree_tree(cwd, base_sha or None, exclude)
        if tree_read.tree_diff_paths(cwd, tip, start):
            return None
    except errors.GitError:
        return None
    return manifest.IncludedRun(session_id=session_id, tip=tip)


def _dirty_tree_listing(paths: Sequence[str], *, cap: int = 10, unmerged_run: str = "") -> str:
    # No leading indentation: a modal's text pane drops it.
    n = len(paths)
    head = f"{n} tracked {'file has' if n == 1 else 'files have'} uncommitted changes"
    head += (
        f" (they match the unmerged work of session {unmerged_run},"
        f" on {ref_read.run_branch_for(unmerged_run)}):"
        if unmerged_run
        else ":"
    )
    lines = [f"- {terminal.printable_name(p)}" for p in paths[:cap]]
    if n > cap:
        lines.append(f"- ... {n - cap} more")
    return "\n".join([head, *lines])


def dirty_tree_question(paths: Sequence[str], *, unmerged_run: str = "") -> schema.UserQuestion:
    """Build the start question a run with uncommitted tracked changes asks.

    Args:
        paths: The modified tracked paths.
        unmerged_run: The earlier run whose branch holds these changes, when one does.

    Returns:
        The question, for `ask_dirty_tree_choice`.
    """
    merge_hint = (
        f"cancel: park this run, merge the changes with `agent6 sessions merge {unmerged_run}`,"
        " then resume this run"
        if unmerged_run
        else "cancel: park the run; resume it once they are committed or stashed"
    )
    return schema.UserQuestion(
        question=(
            f"{_dirty_tree_listing(paths, unmerged_run=unmerged_run)}\n"
            "How should this run treat them?\n"
            "stash: set them aside for the run (applied back over the run's work at the end;"
            " a failed apply keeps the stash and prints the restore command)\n"
            "include: the run's first commit records them with its own work\n"
            f"{merge_hint}"
        ),
        options=DIRTY_TREE_OPTIONS,
    )


def ask_dirty_tree_choice(
    ask: Callable[[schema.UserQuestion], str], question: schema.UserQuestion
) -> DirtyTreeChoice:
    """Ask what to do with uncommitted changes until an answer's first word is a choice.

    Args:
        ask: Asks the operator one question and returns the answer.
        question: The question that names the changes.

    Returns:
        The choice; an empty answer, or none at all, cancels.
    """
    while answer := ask(question).strip():
        word = answer.split(maxsplit=1)[0].rstrip(":").lower()
        for option in DIRTY_TREE_OPTIONS:
            if word == option:
                return option
        question = schema.UserQuestion(question="give one option:", options=DIRTY_TREE_OPTIONS)
    return "cancel"


def dirty_tree_refusal(paths: Sequence[str], *, unmerged_run: str = "") -> str:
    """Build the refusal for when nobody can answer the dirty-tree question.

    Args:
        paths: The modified tracked paths.
        unmerged_run: The earlier run whose branch holds these changes, when one does.

    Returns:
        The refusal text.
    """
    settle = (
        f" Merge the changes with `agent6 sessions merge {unmerged_run}`, or"
        if unmerged_run
        else " Commit or stash them first, or"
    )
    return (
        f"{_dirty_tree_listing(paths, unmerged_run=unmerged_run)}\n"
        "This run has no terminal and no front-end to ask how to treat them."
        f'{settle} decide in config: [git].dirty_tree = "stash" stashes them for the run;'
        ' "include" lets the run\'s first commit record them.'
    )


# The subject of the commit `create_git_repo` makes: the words the refusal gives the operator.
FIRST_COMMIT_SUBJECT = "initial commit"


def git_repo_refusal(
    cwd: pathlib.Path, *, auto_init: Callable[[], bool] = lambda: False
) -> str | None:
    """Refuse a workspace that is not a git repository, naming the fix.

    This is also the wall on the model's workspace: the run's directory is what the
    jail mounts writable, so every front-end passes its choice through here, before agent6's
    git runs there. The workspace's PATH entries leave agent6's own PATH here (`host_path`).
    A linked worktree's `.git` access record that an older agent6 wrote holds no git dir: it
    takes this start's read of the `.git` file here, once. That agent6 read the file at every
    git call, so this one read trusts no more than it did.
    A `.git` at or above the directory that git reads no work tree from (an owner git distrusts,
    a config it cannot parse) is a repository still: one created below it would nest in it.

    Args:
        cwd: The workspace.
        auto_init: Says whether the start creates the repository a directory lacks
            (`[git].auto_init`, `create_git_repo`). It is asked only of a directory with no
            `.git` at or above it, which is then usable.

    Returns:
        The refusal, or None when the workspace is usable; a git jail that cannot open there
        refuses with its reason.
    """
    if not cwd.is_dir():
        # git cannot chdir into a missing directory; the error would read as internal.
        return f"{cwd} is not a directory."
    host_path.drop_workspace(cwd)
    held = paths.git_exposure(cwd)
    # With no git dir in the record, `linked_worktree_git_dir` reads the `.git` file.
    if held is not None and held.git_dir is None and (read := paths.linked_worktree_git_dir(cwd)):
        paths.write_git_exposure(cwd, dataclasses.replace(held, git_dir=read))
    try:
        is_repo = git_read.is_git_repo(cwd)
    except errors.GitJailUnavailableError as exc:
        return str(exc)
    if not is_repo and (cwd / ".git").is_file():
        return f"{cwd / '.git'} is not a valid linked worktree pointer; no git dir is granted."
    if is_repo:
        return None
    by_hand = (
        "run `agent6 init` (it offers to set up git for you), or\n"
        f'       `git init && git add -- FILE... && git commit -m "{FIRST_COMMIT_SUBJECT}"`.'
    )
    # The filesystem's answer: a `.git` on the path counts where git reads no work tree from it.
    found = paths.checkout_root(cwd) / ".git"
    if found.exists():
        fix = (
            f"{by_hand}\n"
            f"  --git-init and [git].auto_init create no repository here: {found} exists."
        )
    elif auto_init():
        return None
    else:
        fix = (
            "pass --git-init to `agent6 run` or `agent6 plan`, or set [git].auto_init = true\n"
            "       (agent6 then runs `git init` and commits the files here), or\n"
            f"       {by_hand}"
        )
    return (
        f"{cwd} is not a git repository.\n"
        "agent6 needs git here to create a run branch, commit each step, and let"
        " you review or revert what the agent did.\n"
        f"  Fix: {fix}"
    )


def require_git_repo(
    cwd: pathlib.Path,
    *,
    auto_init: Callable[[], bool] = lambda: False,
    reporter: app_reporter.Reporter = app_reporter.STDIO_REPORTER,
) -> bool:
    """Report the git-repository refusal, if any.

    Args:
        cwd: The workspace.
        auto_init: Says whether the start creates the repository a directory lacks, as
            `git_repo_refusal` takes it.
        reporter: Receives the refusal.

    Returns:
        Whether the workspace is usable.
    """
    refusal = git_repo_refusal(cwd, auto_init=auto_init)
    if refusal is None:
        return True
    reporter.refuse(refusal)
    return False


def create_git_repo(
    cwd: pathlib.Path,
    cfg: config_model.Config,
    *,
    checks: Callable[[], None],
    reporter: app_reporter.Reporter,
) -> None:
    """Create the repository `[git].auto_init` asks for, where no `.git` is at or above `cwd`.

    `git init`, then `git add -A`, then one commit: a run commits no file that was untracked at
    its start, so without that commit its diff would hold no edit of a file that was there.
    The commit holds every file the directory's own ignore rules leave in, except the paths
    that a session's own commits leave out (`RunChain.excluded`): the `[sandbox].hide_paths`
    entries inside the directory, and `.agent6`. No object is written for a file left out.
    `git add -A` adds no file in an empty directory, which then gets no commit.
    The three run as agent6's other git calls in a workspace do.
    The commit carries the identity of a run's commits where one resolves (`[git.commit]`, then
    `GIT_COMMITTER_*`, then git's config), else the one of agent6's review snapshot commits: a
    machine whose git names nobody still gets the commit.

    Args:
        cwd: The workspace the front-end's wall passed (`git_repo_refusal`).
        cfg: The start's config, for the `[git.commit]` identity and the hidden paths.
        checks: Runs the start's checks that need no repository, and raises their refusal.
            Called before `git init`, so a start that one of them refuses leaves `cwd` as
            it was.
        reporter: Receives the line that says what was created, or git's error.

    Raises:
        SessionRefusedError: A check refused, or git could not create the repository or its
            first commit.
    """
    # A repository, or a `.git` git cannot read, as the wall decides; no git starts to tell.
    if (paths.checkout_root(cwd) / ".git").exists():
        return
    checks()
    try:
        worktree_ops.init_repo(cwd)
    except errors.GitError as exc:
        reporter.error(f"could not create a git repository in {cwd}: {exc}")
        raise SessionRefusedError(2) from exc
    # A checkout from here: outside one, the wall's `drop_workspace` dropped no PATH entry.
    host_path.drop_workspace(cwd)
    files = 0
    try:
        # Left out as in a session's own commits: the chain owns the set.
        hidden = status_read.hidden_in_repo(cwd, cfg.sandbox.hide_paths)
        left_out = run_chain.RunChain(root=cwd, hidden=hidden).excluded
        # `git add` exits 1 on a pathspec that names an ignored path, which it never adds.
        left_out = git_read.unignored(cwd, tuple(sorted(left_out)))
        git_read.add_to_index(cwd, "-A", exclude=left_out)
        files = len(git_read.tracked_files(cwd))
        if files:
            commit = cfg.git.commit
            identity = git_read.CommitIdentity(name=commit.name, email=commit.email)
            try:
                git_read.verify_git_identity(cwd, identity)
            except errors.GitError:
                # A git that failed for another reason fails the commit below.
                identity = git_read.CommitIdentity(name="agent6", email="agent6@localhost")
            index_ops.commit_index(cwd, FIRST_COMMIT_SUBJECT, identity=identity)
    except errors.GitError as exc:
        # git can exit with an error once the commit is made: a `.gitmodules` value it refuses.
        if not ref_read.object_exists(cwd, "HEAD"):
            reporter.error(
                f"created a git repository in {cwd}, but not its first commit: {exc}\n"
                "  Fix: commit there yourself"
                f' (`git add -- FILE... && git commit -m "{FIRST_COMMIT_SUBJECT}"`), then'
                " start again. Where git refuses that too, its error names what to change first."
            )
            raise SessionRefusedError(2) from exc
        reporter.warn(f"git made the first commit in {cwd} and then reported: {exc}")
    made = (
        f": the first commit holds {grammar.plural(files, 'file')}"
        if files
        else " with no commit: `git add -A` added no file"
    )
    reporter.note(f"created a git repository in {cwd}{made}")


def headless_approval_refusal(
    cfg: config_model.Config,
    *,
    isolation: kinds.IsolationLevel | None,
    tui_enabled: bool,
    away: str,
    can_ask: bool,
    clamped: bool = False,
    configured: str = "",
) -> str | None:
    """Refuse a run whose first command approval would wait forever.

    A `run_commands` that resolves to "ask" needs someone to answer, and the verify gate is
    a command too. An away value outside `AWAY_MODES` names no intent, so it refuses on every
    surface.

    Args:
        cfg: The run's config.
        isolation: The resolved isolation level; None where the host cannot provide the
            configured one. An `auto` outside the mode's clamp then leaves the refusal to the
            step that selects the level, which names the cause.
        tui_enabled: Whether a TUI can answer.
        away: The `AGENT6_DETACHED_AWAY` value.
        can_ask: The front-end's own declaration that it can ask; the tty is not tested
            here, since `agent6 acp` asks over its protocol pipe.
        clamped: Whether the mode's clamp was applied: the session kind clamps a standing
            `allow` or `auto` to `ask` and its jail leaves the workspace writable. The remedy
            then names the flag rather than the config value.
        configured: `sandbox.run_commands` before that clamp; "" reads the config's own.

    Returns:
        The refusal, or None when approval is answerable.
    """
    if away and away not in ipc_approvals.AWAY_MODES:
        return (
            f"AGENT6_DETACHED_AWAY={away!r} is not an away-mode, so an absent operator's"
            " intent is unknown and an approval would wait forever.\n"
            f"  - set AGENT6_DETACHED_AWAY={'|'.join(ipc_approvals.AWAY_MODES)}"
        )
    if target_policy.resolve_run_commands(cfg, isolation) != "ask":
        return None
    if tui_enabled or can_ask or away:
        return None
    if (configured or cfg.sandbox.run_commands) != "auto":
        lead = "sandbox.run_commands = 'ask' needs"
    elif clamped:
        lead = (
            "sandbox.run_commands = 'auto' asks in ask and plan modes where commands can write"
            " the workspace. That needs"
        )
    elif isolation is None:
        return None
    else:
        level = "container" if cfg.sandbox.isolation == "container" else isolation
        network = target_policy.resolve_network(cfg, isolation)
        lead = (
            f"sandbox.run_commands = 'auto' asks under isolation {level}, network {network}."
            " That needs"
        )
    unattended = (
        "--auto-approve (plan and ask treat sandbox.run_commands = 'allow' as 'ask' where"
        " commands can write the workspace)"
        if clamped
        else "sandbox.run_commands = 'allow' (or --auto-approve)"
    )
    gate = "" if clamped else ", the verify gate included,"
    return (
        f"{lead} someone to answer, and this run has no"
        f" TUI and no away-mode. Every command{gate} would wait forever.\n"
        f"  - unattended: {unattended}\n"
        "  - no commands: sandbox.run_commands = 'deny'"
        " (or --no-commands on run, resume and fork)\n"
        "  - attended: start it from a terminal, or set an away-mode"
        f" (AGENT6_DETACHED_AWAY={'|'.join(ipc_approvals.AWAY_MODES)}) so an absent operator's "
        "intent is known"
    )


def headless_parking_note(
    cfg: config_model.Config,
    *,
    isolation: kinds.IsolationLevel,
    tui_enabled: bool,
    away: str,
    can_ask: bool,
) -> str | None:
    """Note that a host or MCP approval would park a run nobody can answer.

    Commands are settled where `run_commands` resolves to `allow` or `deny`, but a call to an
    enabled MCP server whose
    `approve` is "ask" still asks, and so does a fetch outside `sandbox.hosts` under
    `sandbox.hosts_unlisted = "ask"` when the run has `fetch`, and under
    `sandbox.network = "listed"` a command's connection outside it; that approval parks the run
    until a front-end attaches.

    Args:
        cfg: The run's config.
        isolation: The resolved isolation level, which decides whether the run has `fetch`.
        tui_enabled: Whether a TUI can answer.
        away: The `AGENT6_DETACHED_AWAY` value.
        can_ask: The front-end's own declaration that it can ask.

    Returns:
        The note, or None when the run can be asked, an away-mode decides, or nothing asks.
    """
    run_commands = target_policy.resolve_run_commands(cfg, isolation)
    if run_commands == "ask" or tui_enabled or can_ask or away:
        return None
    mcp_asks = any(srv.approve == "ask" for srv in cfg.mcp.enabled_servers.values())
    has_fetch = target_policy.fetch_refusal(cfg, isolation) is None
    commands_reach = (
        target_policy.resolve_network(cfg, isolation) == "listed" and run_commands == "allow"
    )
    reach = "a fetch or a command's connection" if commands_reach else "a fetch"
    host_asks = has_fetch and cfg.sandbox.hosts_unlisted == "ask"
    if mcp_asks:
        waiting = f"an MCP call, or {reach} outside sandbox.hosts," if host_asks else "an MCP call"
    elif host_asks:
        waiting = f"{reach} outside sandbox.hosts"
    else:
        return None
    return f"no terminal: {waiting} waits for agent6 attach"


def route_preflight(
    cfg: config_model.Config,
    role: kinds.BuiltinRole,
    *,
    reporter: app_reporter.Reporter,
    model_flag: str = "",
) -> bool:
    """Check the run's model route before any state exists.

    Every reachable provider needs its key or sign-in, and the configured model is
    checked against the provider's listing so a typo refuses with a did-you-mean.
    A model the listing lacks whose live re-check failed warns and proceeds.

    Args:
        cfg: The run's config.
        role: The role whose route to check.
        reporter: Receives the refusal or warning.
        model_flag: The `--model` value that set the role, so the refusal names the
            flag rather than a config entry the operator never wrote.

    Returns:
        Whether the route can run.
    """
    missing = session_setup.check_provider_keys(cfg)
    if missing is not None:
        reporter.err(missing)
        return False
    verdict = validate.validate_configured_model(cfg, role)
    if verdict.refused:
        if model_flag:
            reporter.refuse(validate.flag_model_refusal(verdict, cfg, role, model_flag))
            return False
        reporter.refuse(validate.configured_model_refusal(verdict, cfg, role))
        return False
    if verdict.warned:
        reporter.warn(validate.warning_message(verdict))
    return True


# A verify argv on one console line: an operator's gate can run to kilobytes.
GATE_TEXT_WIDTH = 120


def gate_text(argv: tuple[str, ...]) -> str:
    """Render a verify command for one console line.

    Args:
        argv: The command; empty for no gate.

    Returns:
        The clipped command line, or "none".
    """
    return format.clip_cell(" ".join(argv), GATE_TEXT_WIDTH) or "none"


def drop_gate_if_unrunnable(
    cfg: config_model.Config,
    isolation: kinds.IsolationLevel,
    *,
    session_dir: pathlib.Path,
    reporter: app_reporter.Reporter,
) -> config_model.Config:
    """Empty the verify command when this execution cannot run one.

    Every command tool is withheld when the effective policy is `deny`, and the gate is
    a command; keeping it would make the execution unwinnable. Decided once per
    execution, last at its start: a deny that lands mid-execution withdraws the tools
    without unmaking a gate that already ran.

    Args:
        cfg: The execution's config.
        isolation: The resolved isolation level.
        session_dir: The session directory holding any session deny.
        reporter: Receives the gateless note.

    Returns:
        The config, gateless when commands are withheld.
    """
    resolved = target_policy.resolve_run_commands(cfg, isolation)
    if ipc_approvals.effective_run_commands(resolved, session_dir) != "deny":
        return cfg
    if cfg.harness.verify.argv:
        reporter.note(
            "commands are withheld, and the verify gate is a command"
            f" ({gate_text(cfg.harness.verify.argv)}): running gateless, with no green gate."
        )
    return cfg.with_verify_command(())


def infer_verify_if_unset(
    cfg: config_model.Config,
    cwd: pathlib.Path,
    *,
    available: Callable[[str], bool],
    mode: str,
    events: event_log.EventSink,
    transcript_sink: provider_types.TranscriptSink,
    budget: agent6_budget.BudgetTracker,
    reporter: app_reporter.Reporter = app_reporter.STDIO_REPORTER,
) -> config_model.Config:
    """Infer a verify command for a run or plan whose config sets none.

    The inferred command lives in memory only; runs never mutate config. Inference
    is layered cheapest first (AGENTS.md, repo signals, then a helper-role call
    over the manifests), see `agent6.tools.verify_infer`; nothing inferred means gateless.
    `drop_gate_if_unrunnable` runs after this and has the last word.

    Args:
        cfg: The run's config.
        cwd: The workspace.
        mode: The session mode; only run and plan infer.
        available: Says whether the run's commands have an executable.
        events: Receives `verify.resolved`.
        transcript_sink: The recorder the inference call goes to.
        budget: The tracker the inference call bills.
        reporter: Receives the note naming what was picked.

    Returns:
        The config with the verify command set, or unchanged.
    """
    if mode not in ("run", "plan") or cfg.harness.verify.argv:
        return cfg
    if not cfg.harness.verify.auto:
        # Pinned gateless: mid-run adoption reads the same value and stays off too.
        events.emit(journal_gates.VerifyResolved(command=[], source="disabled"))
        if mode == "run":
            reporter.note(
                "harness.verify.command = []: running gateless"
                " (per-turn commits, no green gate; nothing is inferred or adopted)."
            )
        return cfg
    hide = cfg.sandbox.hide_paths
    agents_md = repo_context.agents_md_chain(cwd, hide)

    def _llm_call(context: str) -> str:
        inner = role_providers.build_role_provider(
            cfg,
            "helper",
            transcript_sink=transcript_sink,
            budget=budget,
            actor="helper:verify_inferer",
            events=events,
        )
        rm = cfg.models.resolve("helper")
        provider = role_providers.InstrumentedProvider(
            inner=inner,
            actor="helper:verify_inferer",
            model=rm.model if rm else "",
            provider_name=rm.provider if rm else "",
            events=events,
            budget=budget,
        )
        resp = provider.call(
            system=verify_infer.VERIFY_INFER_SYSTEM_PROMPT,
            messages=[{"role": "user", "content": context}],
            tools=[],
            max_tokens=512,
            temperature=rm.temperature if rm is not None else None,
        )
        return resp.text or ""

    inferred = verify_infer.infer_verify_command(
        cwd, agents_md, available=available, llm_call=_llm_call, hide=hide
    )
    events.emit(journal_gates.VerifyResolved(command=list(inferred.argv), source=inferred.source))
    passed = verify_infer.passed_over_text(inferred)
    passed_line = f"\n         passed over: {passed}" if passed else ""
    if not inferred.argv:
        if mode == "run":
            reporter.note(f"no verify command found: no gate (harness.verify.command){passed_line}")
        return cfg
    reporter.note(
        f"gate: {shlex.join(inferred.argv)}, inferred from {inferred.source}"
        f" (harness.verify.command){passed_line}"
    )
    return cfg.with_verify_command(inferred.argv)

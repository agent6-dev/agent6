# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""Build the isolation, providers, dispatcher and tools a run and a resume share.

The lifecycles keep their own workspace steps and Harness wiring.
"""

from __future__ import annotations

import dataclasses
import functools
import pathlib
import shlex
import shutil
from collections.abc import Callable

import agent6
from agent6 import budget as agent6_budget
from agent6 import errors, evidence, kinds, paths
from agent6.app import (
    confine,
    conversation_state,
    environment_lease,
    frontend,
    preflight,
    role_providers,
    sandbox_paths,
    stamps,
    worktrees,
)
from agent6.app import reporter as app_reporter
from agent6.app.review import actions as review_actions
from agent6.app.session import setup as session_setup
from agent6.config import model as config_model
from agent6.config import provider_config
from agent6.context import skills
from agent6.graph import curator as graph_curator
from agent6.harness import result_fit
from agent6.harness.review import gate as review_gate
from agent6.providers import claude_code_wire, provider_calls, provider_types
from agent6.sandbox import (
    container,
    detect,
    jail_launcher,
    jail_network,
    jail_session,
    jail_spawn,
)
from agent6.sessions import event_log, journal
from agent6.sessions import layout as sessions_layout
from agent6.tools import (
    command_tools,
    dispatch,
    host_gate,
    mcp_client,
    operator_prompts,
    output_copies,
    skill_folders,
    skill_tools,
    target_policy,
)
from agent6.tools import policy as tools_policy
from agent6.vcs.git import worktree_ops
from agent6.viewmodel.session import status as session_status


def resolve_isolation_or_refuse(
    cfg: config_model.Config, env: detect.Environment, *, reporter: app_reporter.Reporter
) -> kinds.IsolationLevel:
    """Return the isolation level the config resolves to on this host.

    An `auto` degrades inside `resolve_isolation`.

    Args:
        cfg: The resolved config.
        env: The detected host environment.
        reporter: Where the refusal goes.

    Returns:
        The isolation level.

    Raises:
        SessionRefusedError: An explicit level is unavailable on this host.
    """
    try:
        return detect.resolve_isolation(cfg.sandbox.isolation, env)
    except detect.IsolationUnavailableError as exc:
        reporter.refuse(str(exc))
        raise preflight.SessionRefusedError(2) from exc


def tool_result_cap(
    cfg: config_model.Config, role: kinds.BuiltinRole
) -> provider_types.ToolResultCap:
    """Return the bound on one tool result entering the conversation of the role's provider.

    Args:
        cfg: The resolved config.
        role: The role that drives the session.

    Returns:
        The loop's default; for a role on Claude Code, its persist threshold.
    """
    rm = cfg.models.resolve(role)
    entry = cfg.providers.get(rm.provider) if rm is not None else None
    if isinstance(entry, provider_config.ClaudeCodeProviderEntry):
        return claude_code_wire.TOOL_RESULT_CAP
    return result_fit.TOOL_RESULT_CAP


def judge_workspace(
    cfg: config_model.Config,
    *,
    cwd: pathlib.Path,
    reporter: app_reporter.Reporter,
    worktree_git_dir: pathlib.Path | None = None,
) -> tuple[detect.Environment, kinds.IsolationLevel]:
    """Resolve the isolation level of a workspace and refuse what the level cannot honor there.

    These are the refusals of `select_isolation` that come before its warnings. A start that
    creates its repository also runs them before `git init`, on the directory as it is.

    Args:
        cfg: The resolved config.
        cwd: The workspace.
        reporter: Where the refusals go.
        worktree_git_dir: The linked worktree's git dir, when the run is in one.

    Returns:
        The detected host environment and the isolation level.

    Raises:
        SessionRefusedError: The host, the config or the workspace refused the run.
    """
    try:
        env = detect.probed_environment()
    except jail_launcher.JailUnavailableError as exc:
        # The jail binary cannot run, so no jailed command can either.
        reporter.refuse(str(exc))
        raise preflight.SessionRefusedError(2) from exc
    selected = resolve_isolation_or_refuse(cfg, env, reporter=reporter)
    controls = (
        target_policy.container_controls(cfg)
        if cfg.sandbox.isolation == "container"
        else target_policy.effective_controls(cfg, selected)
    )
    cfg_err = (
        confine.startup_refusal(
            cfg, selected, cwd, worktree_git_dir=worktree_git_dir, reporter=reporter
        )
        or _container_checkout_refusal(cfg, cwd, worktree_git_dir)
        or git_file_refusal(cwd, controls, paths.linked_worktree_git_dir(cwd))
    )
    if cfg_err is not None:
        reporter.refuse(cfg_err)
        raise preflight.SessionRefusedError(2)
    return env, selected


def select_isolation(
    cfg: config_model.Config,
    *,
    cwd: pathlib.Path,
    confirm_unconfined: Callable[[kinds.IsolationLevel, config_model.Config], bool],
    reporter: app_reporter.Reporter,
    worktree_git_dir: pathlib.Path | None = None,
    resolved_skills: skills.ResolvedSkills | None = None,
    announced_plans: set[kinds.ModelRoute] | None = None,
) -> kinds.IsolationLevel:
    """Pick the sandbox isolation and refuse what it cannot honor.

    Confirms an unconfined autorun; refuses a network mode, egress or budget the isolation
    cannot honor, or a workspace no tool could read.

    Args:
        cfg: The resolved config.
        cwd: The workspace.
        confirm_unconfined: Confirms an unconfined autorun with the operator.
        reporter: Where the refusals go.
        worktree_git_dir: The linked worktree's git dir, when the run is in one.
        resolved_skills: Skills discovered for this execution, if any.
        announced_plans: Collects the plan routes the budget check announces, if supplied.

    Returns:
        The isolation level.

    Raises:
        SessionRefusedError: The host, the config or the operator refused the run.
    """
    env, selected = judge_workspace(
        cfg, cwd=cwd, reporter=reporter, worktree_git_dir=worktree_git_dir
    )
    try:
        confine.warn_sandbox_gaps(
            selected,
            env,
            cfg,
            root=cwd,
            worktree_git_dir=worktree_git_dir,
            reporter=reporter,
            resolved_skills=resolved_skills,
        )
    except jail_launcher.JailUnavailableError as exc:
        # The exposure scan builds the jail policy, which creates the jail's HOME.
        reporter.refuse(str(exc))
        raise preflight.SessionRefusedError(2) from exc
    confine.warn_cleartext_credential_endpoints(cfg, reporter=reporter)
    # A container is the boundary the operator chose; the unconfined confirm is for `none`.
    if cfg.sandbox.isolation != "container" and not confirm_unconfined(selected, cfg):
        reporter.note("aborted.")
        raise preflight.SessionRefusedError(2)
    budget_err = preflight.budget_preflight(cfg, reporter=reporter, announced_plans=announced_plans)
    if budget_err is not None:
        reporter.refuse(budget_err)
        raise preflight.SessionRefusedError(2)
    return selected


def require_read_only_workspace(
    cfg: config_model.Config,
    mode: str,
    isolation: kinds.IsolationLevel,
    policy: kinds.JailPolicy,
    root: pathlib.Path,
    *,
    auto_approved: bool,
) -> None:
    """Fail a start whose `ask` or `plan` would run a command unasked in a writable workspace.

    The mode's clamp is lifted before the level is selected, and the jail is built after: the
    two read one function, and this checks that they agreed on the session as it stands.

    Args:
        cfg: The session's config.
        mode: The session mode.
        isolation: The resolved isolation level.
        policy: The policy of the session's jail.
        root: The workspace.
        auto_approved: Whether this invocation carries `--auto-approve`, the operator's own
            grant of unasked commands.

    Raises:
        JailUnavailableError: The mode clamps commands, `run_commands` resolves to "allow"
            without the flag, and the policy does not bind the workspace read-only.
    """
    if not kinds.session_kind(mode).clamps_commands or auto_approved:
        return
    if target_policy.resolve_run_commands(cfg, isolation) != "allow":
        return
    if root.resolve() in policy.extra_protect_paths:
        return
    raise jail_launcher.JailUnavailableError(
        f"{mode} mode runs a command unasked only where the workspace is read-only to it, and"
        f" the jail of this session leaves {root.resolve()} writable while sandbox.run_commands"
        " resolves to 'allow'. No command ran. Run with --auto-approve to accept that, or set"
        " sandbox.run_commands = 'ask'."
    )


def note_state_disk_space(state_dir: pathlib.Path, *, reporter: app_reporter.Reporter) -> None:
    """Report low free space on the state filesystem without refusing the execution.

    Args:
        state_dir: The existing state directory whose filesystem holds the session.
        reporter: Receives the note below ten percent free, or an inspection error.
    """
    try:
        usage = shutil.disk_usage(state_dir)
    except OSError as exc:
        reporter.note(f"could not inspect free space at {state_dir}: {exc}")
        return
    if usage.free * 10 < usage.total:
        percent = 100 * usage.free / usage.total
        free_space = (
            f"{usage.free / 1024**3:.1f}GiB"
            if usage.free >= 1024**3
            else f"{usage.free / 1024**2:.0f}MiB"
        )
        reporter.note(f"low disk space: {free_space} free ({percent:.1f}%) at {state_dir}")


def install_inside_workspace(cwd: pathlib.Path) -> pathlib.Path | None:
    """Return agent6's install root when it sits inside the workspace, else None.

    An in-tree install is inside the jail's writable workspace, so a jailed command can
    rewrite the running agent.

    Args:
        cwd: The workspace.

    Returns:
        The resolved package directory, or None when it is outside the workspace.
    """
    root = pathlib.Path(agent6.__file__).resolve().parent
    return root if root.is_relative_to(cwd.resolve()) else None


def warn_install_inside_workspace(cwd: pathlib.Path, *, reporter: app_reporter.Reporter) -> None:
    """Warn when agent6 is installed inside the workspace; agent6 developing agent6 is that."""
    if (root := install_inside_workspace(cwd)) is not None:
        reporter.warn(
            f"agent6 is installed inside this workspace ({root});"
            " a jailed command can rewrite the running agent. Install it outside"
            " the project (pipx / uv tool)."
        )


@dataclasses.dataclass(frozen=True, slots=True)
class SessionProviders:
    """Hold the run's providers, all metering into one tracker.

    Attributes:
        budget: The run's tracker.
        provider: The driving role's instrumented provider.
        summarizer_provider: The summarizer provider, when one is configured.
        reviewers: The in-loop review panel.
        repeat_provider: The provider that merges repeats for a panel resolved at startup.
        repeat_client: Builds the repeat merger for a panel first requested by a steer.
        driver_client: Builds the driving role's provider for another config of the run.
        changed: The providers added during the execution, oldest first.
    """

    budget: agent6_budget.BudgetTracker
    provider: provider_calls.Provider
    summarizer_provider: provider_calls.Provider | None
    reviewers: list[review_gate.Reviewer]
    driver_client: Callable[[config_model.Config], provider_calls.Provider]
    repeat_provider: provider_calls.Provider | None = None
    repeat_client: Callable[[], provider_calls.Provider] | None = None
    changed: list[provider_calls.Provider] = dataclasses.field(default_factory=list)

    def close(self) -> None:
        """Release every provider's held process (a `claude_code` session)."""
        for driver in (self.provider, *self.changed):
            provider_calls.close_provider(driver)
        if self.summarizer_provider is not None:
            provider_calls.close_provider(self.summarizer_provider)
        if self.repeat_provider is not None:
            provider_calls.close_provider(self.repeat_provider)


def driver_provider(
    cfg: config_model.Config,
    *,
    role: kinds.BuiltinRole,
    actor: str,
    events: event_log.EventSink,
    transcript_sink: provider_types.TranscriptSink,
    budget: agent6_budget.BudgetTracker,
    conversations: conversation_state.Conversations,
) -> provider_calls.Provider:
    """Build the driving role's instrumented provider.

    Args:
        cfg: The resolved config.
        role: The driving role.
        actor: The actor to record.
        events: The run's event sink.
        transcript_sink: Where every provider call is transcribed.
        budget: The run's tracker, which the provider bills.
        conversations: The session's conversation state.

    Returns:
        The provider, with the role's effort as its default reasoning effort.

    Raises:
        ProviderError: The role has no model, or its provider entry lacks a credential.
    """
    inner = role_providers.build_role_provider(
        cfg, role, actor=actor, transcript_sink=transcript_sink, budget=budget, events=events
    )
    rm_role = cfg.models.resolve(role)
    assert rm_role is not None  # require_runnable validated this
    return role_providers.InstrumentedProvider(
        inner=inner,
        actor=actor,
        model=rm_role.model,
        provider_name=rm_role.provider,
        events=events,
        budget=budget,
        # The journal has the reasoning of a reply only from its deltas.
        stream_text=True,
        conversations=conversations,
    )


def build_session_providers(
    cfg: config_model.Config,
    *,
    role: kinds.BuiltinRole,
    actor: str = "",
    review_requested: bool = False,
    events: event_log.EventSink,
    transcript_sink: provider_types.TranscriptSink,
    reporter: app_reporter.Reporter = app_reporter.STDIO_REPORTER,
    conversations: conversation_state.Conversations | None = None,
) -> SessionProviders:
    """Build the driving role's provider and the summarizer and reviewers.

    Args:
        cfg: The resolved config.
        role: The driving role.
        actor: The actor to record, or the role name when empty.
        review_requested: An operator requested a panel on the opening comparison.
        events: The run's event sink.
        transcript_sink: Where every provider call is transcribed.
        reporter: Where the prompt-override warning goes.
        conversations: The session's conversation state; None holds it for this process.

    Returns:
        The providers, metering into one tracker.
    """
    conversations = conversations or conversation_state.Conversations()
    budget = session_setup.budget_tracker(cfg)
    driver_client = functools.partial(
        driver_provider,
        role=role,
        actor=actor or role,
        events=events,
        transcript_sink=transcript_sink,
        budget=budget,
        conversations=conversations,
    )
    provider = driver_client(cfg)
    preflight.warn_if_prompt_override_incomplete(cfg, reporter=reporter)
    side_actor = functools.partial(
        role_providers.side_actor_provider,
        cfg,
        transcript_sink=transcript_sink,
        budget=budget,
        events=events,
        conversations=conversations,
    )
    summarizer_provider = side_actor("helper:summarizer")
    repeat_client = (
        functools.partial(side_actor, "reviewer:repeats", role="reviewer")
        if cfg.review.merge_repeats
        else None
    )
    reviewers = (
        role_providers.resolve_reviewers(cfg)
        if review_requested or cfg.review.when != "never"
        else []
    )
    return SessionProviders(
        budget=budget,
        provider=provider,
        summarizer_provider=summarizer_provider,
        reviewers=reviewers,
        driver_client=driver_client,
        repeat_provider=repeat_client() if repeat_client is not None and reviewers else None,
        repeat_client=repeat_client,
    )


@dataclasses.dataclass(frozen=True, slots=True)
class SessionTools:
    """Hold the curator and dispatcher pair.

    Attributes:
        curator: The run's DAG curator.
        dispatcher: The run's tool dispatcher.
    """

    curator: graph_curator.GraphCurator
    dispatcher: dispatch.ToolDispatcher


def record_git_exposure(
    checkout: pathlib.Path,
    controls: tuple[kinds.EffectiveControl, ...],
    *,
    reporter: app_reporter.Reporter,
) -> None:
    """Record that commands in a checkout could write its `.git`, before they get the access.

    The record is the checkout's, in agent6's state. Line 1 names the `sandbox.isolation` the
    commands run under; line 2 holds a linked worktree's repository git dir. Each start that
    leaves `.git` writable writes it again. The git dir is read from the `.git` file when the
    record first takes one and kept from then on: commands could have rewritten that file.
    A later config that protects `.git` leaves the record as it is.

    Under a sandbox (`evidence.git_writable_in_sandbox`), each such start then copies every
    object file of the checkout that has another hard link, so a command's write to it stays in
    the checkout. A clone under the same config holds copies from the start
    (`harness.parallel.repo.copies_objects`).

    Args:
        checkout: The workspace the commands run in.
        controls: The effective controls the commands run under.
        reporter: Receives the line that states what the start copied, when it copied a file.

    Raises:
        JailUnavailableError: `git_file_refusal` refuses the checkout, or the copy failed. A
            failed copy leaves the record, and the next start copies again.
    """
    if not evidence.git_writable(controls):
        return
    # The record's own git dir comes first, so one it holds stays.
    git_dir = paths.linked_worktree_git_dir(checkout)
    if (refusal := git_file_refusal(checkout, controls, git_dir)) is not None:
        raise jail_launcher.JailUnavailableError(refusal)
    level = str({c.leaf: c.effective for c in controls}["sandbox.isolation"])
    paths.write_git_exposure(checkout, paths.GitExposure(level, git_dir))
    if not evidence.git_writable_in_sandbox(controls):
        return
    root = checkout.resolve()
    try:
        copied = worktree_ops.copy_shared_objects(root, (git_dir or root / ".git") / "objects")
    except (OSError, errors.GitError, errors.GitJailMissingError) as exc:
        raise jail_launcher.JailUnavailableError(
            f"{root}: cannot copy the object files that have another hard link: {exc}"
        ) from exc
    if copied.files:
        noun = "object file" if copied.files == 1 else "object files"
        reporter.note(
            f"{root}: copied {copied.files} {noun} that had another hard link"
            f" ({copied.size:,} bytes); the model's commands can now write this checkout's .git"
        )


def git_file_refusal(
    checkout: pathlib.Path,
    controls: tuple[kinds.EffectiveControl, ...],
    git_dir: pathlib.Path | None,
) -> str | None:
    """Return why commands that could write `.git` cannot start in a checkout, else None.

    agent6's git then runs in a jail that is told the git dir. A `.git` file names it, and
    agent6 reads that file for a linked worktree only.

    Args:
        checkout: The workspace the commands would run in.
        controls: The effective controls they would run under.
        git_dir: The checkout's repository git dir, as `paths.linked_worktree_git_dir` read it.

    Returns:
        The refusal; None for a `.git` directory, a linked worktree, commands that cannot
        write `.git`, and `sandbox.isolation = "none"`, where git runs in no jail.
    """
    level = {c.leaf: c.effective for c in controls}["sandbox.isolation"]
    if not evidence.git_writable(controls) or level == "none":
        return None
    if not confine.git_file_names_no_worktree(checkout, git_dir):
        return None
    return (
        f"{checkout / '.git'} is a file that names no linked worktree (a submodule's, or a"
        " separate git dir's). Where commands can write .git, agent6's git needs a .git"
        " directory or a linked worktree. Set sandbox.isolation = 'full' with"
        " sandbox.protect_git = 'auto' or 'on': commands then cannot write .git."
    )


def prepare_local_execution(
    cfg: config_model.Config,
    root: pathlib.Path,
    isolation: kinds.IsolationLevel,
    *,
    name: str = "run",
    session_net: jail_network.SessionNetwork | None = None,
    noted: host_gate.Noted | None = None,
    session_dir: pathlib.Path | None = None,
    worktree_git_dir: pathlib.Path | None = None,
    extra_protect_paths: tuple[pathlib.Path, ...] = (),
    shared_writes: tuple[pathlib.Path, ...] = (),
    mode: kinds.SessionMode | None = None,
    resolved_skills: skills.ResolvedSkills | None = None,
    reporter: app_reporter.Reporter = app_reporter.STDIO_REPORTER,
) -> command_tools.JailAccess:
    """Resolve local permissions and prepare a session before any workspace command.

    The returned access owns its temporary directory and any network it creates.
    Preparation failure releases both and propagates, never choosing another transport.
    The jail takes its grants once, here, so every skill `use_skill` serves is granted now.
    Where copies of saved command output have a folder, the launcher takes a spawn socket
    for their writer. An `ask` or a `plan` at `full` gets the whole workspace read-only, by
    `target_policy.workspace_protected`.

    Args:
        cfg: The resolved config.
        root: The host workspace.
        isolation: The resolved local isolation level.
        name: The session's temporary-directory label.
        session_net: An existing network shared with MCP servers; None creates one if needed.
        noted: Where `session_net`'s proxy notes what it refused; None for a network made here.
        session_dir: Where the session's answers live, which the door of a network made here
            reads; None passes the list alone.
        worktree_git_dir: The recorded repository git directory.
        extra_protect_paths: Additional read-only command paths.
        shared_writes: Other machine states' writable regions for grant resolution.
        mode: The session's mode, which decides whether it offers `use_skill` and whether
            its commands get the workspace read-only; None grants no skill and protects
            nothing.
        resolved_skills: Skills discovered for this execution, if any.
        reporter: Receives the line that states what the start copied.

    Returns:
        The policy, prepared session and owned resources.
    """
    noted = host_gate.Noted() if noted is None else noted
    grants = tools_policy.resolve_grants(cfg, root, shared_writes=shared_writes)
    served = ()
    if mode is not None:
        resolved_skills = skill_tools.configured_skills(cfg, resolved_skills)
        served = skill_tools.served_skills(resolved_skills, mode)
    reach = skill_folders.resolve(cfg, root, isolation, grants, served, shared_writes=shared_writes)
    confine.check_skill_grants(cfg, isolation, root, worktree_git_dir, reach)
    if mode is not None and target_policy.workspace_protected(cfg, isolation, mode):
        # The file tools of these modes edit nothing, so the dispatcher's own paths stay.
        extra_protect_paths = (*extra_protect_paths, root.resolve())
    temp = tools_policy.command_temp(isolation, name)
    own_net = False
    try:
        policy = tools_policy.jail_policy(
            root.resolve(),
            cfg,
            isolation,
            (),
            search_path=sandbox_paths.command_search_path(
                cfg,
                root,
                grants,
                isolation,
                git_grant=worktree_git_dir,
                resolved_skills=resolved_skills,
            ),
            env_base=tools_policy.command_env(cfg, isolation),
            grants=grants,
            temp_dir=pathlib.Path(temp.name) if temp is not None else None,
            worktree_git_dir=worktree_git_dir,
            extra_protect_paths=extra_protect_paths,
            extra_ro_paths=reach.grants,
        )
        if policy.network in ("session", "listed") and session_net is None:
            session_net = session_setup.open_session_network(cfg, isolation, noted, session_dir)
            own_net = True
        controls = target_policy.effective_controls(cfg, isolation)
        record_git_exposure(root, controls, reporter=reporter)
        folder = output_copies.folder(policy, temp.name if temp is not None else None)
        copier = None
        if folder is None:
            session = jail_session.JailSession.open(
                policy, session_net=session_net, controls=controls
            )
        else:
            spawner = jail_spawn.Spawner.open(policy, session_net=session_net, controls=controls)
            session, copier = spawner.session, output_copies.OutputCopier(spawner, folder, policy)
    except BaseException:
        if temp is not None:
            temp.cleanup()
        if own_net and session_net is not None:
            session_net.close()
        raise
    return command_tools.JailAccess(
        policy=policy,
        session=session,
        grants=grants,
        temp=temp,
        network=session_net,
        owns_network=own_net,
        skill_reach=reach,
        resolved_skills=resolved_skills,
        noted=noted,
        output_copier=copier,
    )


def container_options(cfg: config_model.Config) -> container.ContainerOptions:
    """Return the `[container]` table as the sandbox's typed selection.

    Args:
        cfg: The resolved config.

    Returns:
        The options; an `auto` key is left empty, for discovery to work out.
    """
    c = cfg.container
    return container.ContainerOptions(
        exec=() if c.exec == "auto" else c.exec,
        runtime=() if c.runtime == "auto" else c.runtime,
        workspace=None if c.workspace == "auto" else pathlib.Path(c.workspace),
        start=cfg.container.start,
        stop=cfg.container.stop,
    )


def _container_checkout_refusal(
    cfg: config_model.Config, cwd: pathlib.Path, worktree_git_dir: pathlib.Path | None
) -> str | None:
    """Return why a running container cannot hold a linked worktree, before the session starts.

    Args:
        cfg: The resolved config.
        cwd: The checkout commands would run in.
        worktree_git_dir: The checkout's repository git dir, when it is a linked worktree.

    Returns:
        The mapping refusal; None for another checkout or isolation, and while no container
        runs or discovery fails, which the acquisition reports itself.
    """
    if cfg.sandbox.isolation != "container" or worktree_git_dir is None:
        return None
    try:
        found = container.discover(mounted_root(cfg, cwd, worktree_git_dir), container_options(cfg))
        container.check_checkout(found, cwd, worktree_git_dir)
    except container.ContainerMappingError as exc:
        return str(exc)
    except container.ContainerError:
        return None
    return None


def mounted_root(
    cfg: config_model.Config, cwd: pathlib.Path, worktree_git_dir: pathlib.Path | None
) -> pathlib.Path:
    """Return the workspace a dev container mounts for a checkout.

    A linked worktree's is its repository's; a child's clone's is the checkout its base sits in.

    Args:
        cfg: The resolved config.
        cwd: The checkout commands run in.
        worktree_git_dir: The repository's `.git` recorded for a linked worktree, or None.

    Returns:
        The host root discovery looks up by label.
    """
    if worktree_git_dir is not None and worktree_git_dir.name == ".git":
        cwd = worktree_git_dir.parent
    return worktrees.mounted_workspace(cfg, cwd)


@dataclasses.dataclass(frozen=True, slots=True)
class ContainerReport:
    """What `check sandbox` says about the container a run would select, inspected only.

    Attributes:
        detail: The container, user and workspace path, or the opaque prefix.
        program: The executable at the head of the selected exec prefix.
        exposures: Host paths and sockets the container mounts from outside the workspace.
        skipped: Each runtime discovery could not ask, why, and the runtime it used.
        writable: The host folders the container mounts writable; None behind a manual exec
            prefix, whose mounts are not inspected.
    """

    detail: str
    program: str
    exposures: tuple[str, ...]
    skipped: tuple[str, ...] = ()
    writable: tuple[str, ...] | None = None


def describe_container(cfg: config_model.Config, root: pathlib.Path) -> ContainerReport:
    """Inspect the container the config selects, starting and stopping nothing.

    Args:
        cfg: The resolved config.
        root: The host workspace.

    Returns:
        The report.

    Raises:
        jail_launcher.JailUnavailableError: Discovery refused; the message names the fix.
    """
    found = container.discover(root, container_options(cfg))
    target = found.target
    detail = (
        f"container {target.container_id or 'behind the exec prefix'}; user"
        f" {target.user or 'unknown'}; workspace {target.command_root}"
    )
    writable = (
        tuple(source for source, _destination, rw in found.mounts if rw)
        if target.container_id is not None
        else None
    )
    return ContainerReport(
        detail, found.exec[0], container.exposures(found), found.skipped, writable
    )


def prepare_container_execution(
    cfg: config_model.Config,
    root: pathlib.Path,
    options: container.ContainerOptions,
    *,
    state_dir: pathlib.Path,
    session_id: str,
    execution_id: str,
    checkout: pathlib.Path | None = None,
    worktree_git_dir: pathlib.Path | None = None,
    controls: tuple[kinds.EffectiveControl, ...] = (),
    reporter: app_reporter.Reporter = app_reporter.STDIO_REPORTER,
    emit: Callable[[journal.Event], None] | None = None,
    mode: kinds.SessionMode | None = None,
    resolved_skills: skills.ResolvedSkills | None = None,
) -> command_tools.JailAccess:
    """Acquire the container, check the checkout and the hidden paths, and prepare the transport.

    `sandbox.isolation = "container"` selects this path. A failure after the acquisition
    releases the lease, which stops a container this run started.
    agent6 adds no mount to the container, so no skill's folder is granted there.

    Args:
        cfg: The resolved config.
        root: The host workspace the container mounts; a child's origin, not its clone.
        options: The operator's container selection, start and stop commands included.
        state_dir: The repository's state directory, where the lease lives; a child's origin's.
        session_id: The acquiring session.
        execution_id: Its current execution.
        checkout: The checkout commands run in; None means the workspace itself.
        worktree_git_dir: The checkout's repository git dir, when it is a linked worktree.
        controls: Effective controls the caller resolved.
        reporter: Receives the ownership line, what the container exposes and what the start
            copied.
        emit: Journals the start command as it begins and the lease the run holds; None
            journals nothing.
        mode: The session's mode, which decides whether it offers `use_skill`.
        resolved_skills: Skills discovered for this execution, if any.

    Returns:
        The prepared access, whose lifecycle hook releases the lease at close.

    Raises:
        container.ContainerError: Discovery, start, the mapping check, a hidden path a mount
            exposes, or preparation refused.
        jail_launcher.JailUnavailableError: Recording the checkout's `.git` access, or copying
            its object files, failed.
        environment_lease.LeaseError: The lease record is malformed.
        OSError: The host side of the mapping proof failed.
    """

    def on_start(argv: tuple[str, ...]) -> None:
        # Said before it runs: a start can take a minute, and nothing else shows it.
        reporter.note(f"container: starting: {shlex.join(argv)}")
        if emit is not None:
            emit(journal.EnvironmentStarting(execution_id=execution_id, command=list(argv)))

    resolved_skills = skill_tools.configured_skills(cfg, resolved_skills)
    acquired = environment_lease.acquire(
        state_dir,
        root,
        options,
        session_id=session_id,
        execution_id=execution_id,
        on_start=on_start,
    )
    reporter.note(f"container: {acquired.reason}")
    if emit is not None:
        emit(
            journal.EnvironmentAcquired(
                execution_id=execution_id,
                lifecycle_ref=acquired.ref,
                role=acquired.role,
                reason=acquired.reason,
                started=acquired.started,
                start_s=acquired.start_s,
            )
        )
    for line in acquired.discovery.skipped:
        reporter.warn(f"container: {line}")
    for line in container.exposures(acquired.discovery):
        reporter.warn(f"the container exposes a {line}")
    if acquired.discovery.target.container_id is not None:
        # Inspected mounts: the start warned before it knew them, for the workspace alone.
        writable = [source for source, _destination, rw in acquired.discovery.mounts if rw]
        for _noun, line in skill_folders.mount_warnings(
            cfg, checkout or root, writable, resolved_skills
        ):
            reporter.warn(line)
    served = skill_tools.served_skills(resolved_skills, mode) if mode is not None else ()
    if served:
        reporter.note(
            "container: agent6 adds no mount to it, so commands reach a skill's folder only"
            " if the container mounts it"
        )
    settle = functools.partial(
        environment_lease.release,
        state_dir,
        acquired.ref,
        session_id=session_id,
        host_root=root,
        options=options,
    )
    try:
        # The container mounts the workspace: a clone's commands can write its `.git` as well.
        for exposed in dict.fromkeys((root, checkout or root)):
            record_git_exposure(exposed, controls, reporter=reporter)
        container.check_checkout(acquired.discovery, checkout or root, worktree_git_dir)
        container.check_hidden_paths(acquired.discovery, cfg.sandbox.hide_paths)
        # Commands run in the session's own checkout, at its path under the mounted workspace.
        mounted = acquired.discovery.target
        below = (checkout or root).resolve().relative_to(mounted.host_root.resolve())
        discovery = dataclasses.replace(
            acquired.discovery,
            target=dataclasses.replace(
                mounted,
                lifecycle_ref=acquired.ref,
                host_root=mounted.host_root / below,
                command_root=mounted.command_root / below,
            ),
        )
        session = container.prepare(
            discovery, memory_limit_mib=cfg.sandbox.memory_limit_mib, controls=controls
        )
    except BaseException:
        # Every failure after the acquisition releases the lease; JailAccess holds it on success.
        settle()
        raise
    return command_tools.JailAccess(
        policy=kinds.JailPolicy(
            cwd=discovery.target.command_root,
            argv=(),
            isolation="none",
            network="host",
            memory_limit_mib=cfg.sandbox.memory_limit_mib,
        ),
        session=session,
        grants=tools_policy.resolve_grants(cfg, checkout or root),
        lifecycle=settle,
        environment_state=lambda: environment_lease.presence(root, options)[1],
        skill_reach=skill_folders.in_container(served),
        resolved_skills=resolved_skills,
    )


def build_session_tools(
    cfg: config_model.Config,
    *,
    cwd: pathlib.Path,
    state_dir: pathlib.Path,
    layout: sessions_layout.SessionLayout,
    isolation: kinds.IsolationLevel,
    mode: kinds.LoopMode,
    events: event_log.EventSink,
    prompts: operator_prompts.OperatorPrompts,
    loop_log: Callable[[str], None],
    mcp_manager: mcp_client.MCPManager | None,
    command_access: command_tools.JailAccess | None = None,
    execution_id: str | None = None,
    session_net: jail_network.SessionNetwork | None = None,
    worktree_git_dir: pathlib.Path | None = None,
) -> SessionTools:
    """Build the curator and the dispatcher.

    Args:
        cfg: The resolved config.
        cwd: The workspace.
        state_dir: The repo's state directory.
        layout: The session's directory layout.
        isolation: The isolation level.
        command_access: An already-prepared session; None prepares the local target here.
        execution_id: The lifecycle's execution identity, or None to allocate one.
        mode: The run mode.
        events: The run's event sink.
        prompts: The operator prompt gate.
        loop_log: The loop's logger.
        mcp_manager: The MCP servers, when enabled.
        session_net: The session's network namespace, when one exists.
        worktree_git_dir: The linked worktree's git dir, when the run is in one.

    Returns:
        The tools.
    """
    # The curator runs in-process: the run's worker.lock already makes this the sole writer.
    curator = graph_curator.GraphCurator(layout)
    access = command_access or prepare_local_execution(
        cfg,
        cwd,
        isolation,
        name=layout.session_id,
        session_net=session_net,
        worktree_git_dir=worktree_git_dir,
        mode=mode,
    )
    stamps.track_execution_targets(layout.session_dir, events, note=loop_log)
    try:
        dispatcher = dispatch.ToolDispatcher(
            root=cwd,
            config=cfg,
            isolation=isolation,
            prompts=prompts,
            events=events,
            curator=curator,
            run_root_node_id=None,  # Harness seeds the root + calls set_run_root_node_id
            mcp_manager=mcp_manager,
            mode=mode,
            state_dir=state_dir,
            session_dir=layout.session_dir,
            findings=functools.partial(review_actions.findings_result, layout.session_dir),
            command_access=access,
            execution_id=execution_id,
        )
    except BaseException:
        access.close()
        raise
    return SessionTools(curator=curator, dispatcher=dispatcher)


def session_facts_provider(
    budget: agent6_budget.BudgetTracker,
    model: Callable[[], str],
    run_commands: str,
    isolation: str,
    network: str,
) -> Callable[[], frontend.SessionFacts]:
    """Return the thunk the pause banner reads; the spend and the model read live."""

    def facts() -> frontend.SessionFacts:
        usd, partial = budget.estimate_usd()
        snap = budget.snapshot()
        plan = snap.plan_latest
        return frontend.SessionFacts(
            spend=session_status.usage_cell(
                usd,
                partial=partial,
                plan_observed_points=snap.plan_observed_points,
                plan_used_percent=plan.used_percent if plan else 0.0,
            ),
            model=model(),
            run_commands=run_commands,
            isolation=isolation,
            network=network,
        )

    return facts

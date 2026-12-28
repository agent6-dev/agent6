# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""Compose the engine and drive a machine to completion, for `agent6 machine run`.

Resolves one config per state, the isolation, egress, provider-key, budget and git-identity
preflight, builds the per-`agent`-state runner and the `LiveWorld`, and calls `drive`.
"""

from __future__ import annotations

import collections
import contextlib
import dataclasses
import os
import pathlib
import shlex
import shutil
import uuid
from collections.abc import Callable, Mapping

from agent6 import budget_usage, errors, grammar, kinds, pack, paths
from agent6.app import confine, preflight, sandbox_paths, worktree_setup, worktrees
from agent6.app import frontend as app_frontend
from agent6.app import reporter as app_reporter
from agent6.app.machine import agent, bundle, crash_spend, host_preflight, state_configs, workspace
from agent6.app.session import runtime as session_runtime
from agent6.app.session import setup as session_setup
from agent6.config import sandbox_config, validation
from agent6.harness.parallel import repo as child_repo
from agent6.machine import contracts, live_world, schema, semantics
from agent6.machine import engine as machine_engine
from agent6.machine import journal as machine_journal
from agent6.sandbox import detect, jail, jail_launcher
from agent6.sessions import ipc_approvals, layout, lock, process
from agent6.tools import git_jail, result_format, target_policy
from agent6.tools import policy as tools_policy
from agent6.vcs.git import read as git_read
from agent6.vcs.git import ref_read, status_read, worktree_ops
from agent6.viewmodel.machine import logs as machine_logs
from agent6.viewmodel.machine import state as machine_state


def _fail(
    reporter: app_reporter.Reporter, path: pathlib.Path, problems: list[str], label: str = ""
) -> int:
    """Return the exit code 1 after printing a FAIL header and the problems."""
    suffix = f" ({label})" if label else ""
    reporter.err(f"FAIL: {path}{suffix}")
    for problem in problems:
        reporter.err(f"  - {problem}")
    return 1


def _asks(word: str) -> str:
    """Name the setting that asks for a state's commands.

    Args:
        word: The state's configured `sandbox.run_commands`, which resolves to "ask".

    Returns:
        The words for `ask`, or for an `auto` that asks at the state's isolation.
    """
    if word == "auto":
        return "sandbox.run_commands='auto' asks here"
    return "sandbox.run_commands='ask'"


def _transitions(n: int) -> str:
    """Return the transition count with its noun."""
    return f"{n} transition{'' if n == 1 else 's'}"


def uncommitted_refusal(
    path: pathlib.Path,
    cwd: pathlib.Path,
    *,
    reporter: app_reporter.Reporter = app_reporter.STDIO_REPORTER,
) -> str | None:
    """Return the refusal when the machine's bundle has uncommitted changes, else None.

    A tool or agent executes the bundle as trusted logic, so an uncommitted piece is
    unreviewed; `machine test` is the ungated iteration loop. Skipped outside a git repo and
    for pieces that resolve outside the repo tree.

    Args:
        path: The `.asm.toml`, checked with its sibling `scripts/` when one exists.
        cwd: A directory inside the repository, or outside git to skip the check.
        reporter: Receives the warning when git cannot answer.

    Returns:
        The refusal naming the first uncommitted piece, or None.
    """
    root = git_read.toplevel(cwd)
    if root is None:
        return None
    scripts = path.parent / "scripts"
    pieces = [(path, "machine")] + ([(scripts, "scripts bundle")] if scripts.exists() else [])
    for piece, label in pieces:
        try:
            # Resolving the entry itself would turn a retargeted symlink into its clean target.
            rel = (piece.parent.resolve() / piece.name).relative_to(root.resolve()).as_posix()
        except ValueError:
            continue
        try:
            dirty = status_read.paths_dirty(root, (rel,))
        except errors.GitError as exc:
            # A review-discipline gate, not a security boundary: fail open, never silently.
            reporter.warn(f"could not check {rel} for uncommitted changes: {exc}")
            continue
        if dirty:
            return (
                f"{piece} has uncommitted changes; `machine run` only accepts a"
                f" committed {label}. Review and commit the bundle first."
            )
    return None


def _in_clone(policy: kinds.JailPolicy, dest: pathlib.Path, cwd: pathlib.Path) -> kinds.JailPolicy:
    """Return the policy with the clone as its cwd and the bundle protect paths remapped into it."""
    protect = tuple(
        dest / p.relative_to(cwd) if p.is_relative_to(cwd) else p
        for p in policy.extra_protect_paths
    )
    return dataclasses.replace(policy, cwd=dest, extra_protect_paths=protect)


def machine_tool_runner(
    cwd: pathlib.Path,
    machine_id: str,
    clone_root: pathlib.Path,
    states: Mapping[str, state_configs.StateConfig],
    reporter: app_reporter.Reporter,
    *,
    tool_policy: live_world.ToolPolicyFactory,
) -> Callable[[str, kinds.JailPolicy, pathlib.Path | None], kinds.CommandResult]:
    """Return a jail runner that executes each tool policy in a fresh clone at the chain tip.

    Run states commit to the machine chain and never touch the checkout, so a tool state
    jailed there could not see their work. Tree writes are scratch, discarded with the clone;
    the durable channels are the blackboard and `$AGENT6_MACHINE_DATA_DIR`.

    Args:
        cwd: The repository.
        machine_id: The machine whose chain the clones start from.
        clone_root: Where the per-call clones are made.
        states: The resolved config for each state.
        reporter: Receives setup output.
        tool_policy: The builder the live world builds each tool's policy with; the setup
            command takes the same policy built with no `pass_env`.

    Returns:
        The runner.
    """

    def run(
        state: str, policy: kinds.JailPolicy, events_log: pathlib.Path | None
    ) -> kinds.CommandResult:
        """Run the policy in a fresh clone, with the protect paths remapped into it.

        Args:
            state: The tool state's name, which selects the config the workspace setup reads.
            policy: The tool command's jail policy, built for the repository.
            events_log: The state's log, for the `worktree.setup` event; None writes none.

        Returns:
            The command's result, or the setup command's when workspace setup fails.

        Raises:
            JailUnavailableError: The clone or jail is unavailable.
            EngineError: The caller named an unknown state.
        """
        resolved = states.get(state)
        if resolved is None:
            raise contracts.EngineError(f"no config was resolved for state {state!r}")
        dest = clone_root / f"tool-{uuid.uuid4().hex[:12]}"
        try:
            agent.clone_at_machine_chain(
                cwd,
                dest,
                ref_read.machine_chain_ref_for(machine_id),
                copy_objects=child_repo.copies_objects(resolved.config, resolved.isolation),
            )
        except (child_repo.ChildRepoError, errors.GitError) as exc:
            git_jail.close_checkout(dest)
            shutil.rmtree(dest, ignore_errors=True)
            raise jail_launcher.JailUnavailableError(f"machine tree clone failed: {exc}") from exc
        try:
            # Setup runs the tree's code at the chain tip, which a run state can edit: it gets
            # the tool's policy with none of its pass_env, and the state's timeout_s.
            setup_policy = tool_policy(state, policy.argv, policy.timeout_s, ())
            session_runtime.record_git_exposure(
                dest,
                target_policy.effective_controls(resolved.config, resolved.isolation),
                reporter=reporter,
            )
            failed = workspace.tool_setup_failure(
                resolved.config, _in_clone(setup_policy, dest, cwd), events_log, reporter
            )
            if failed is not None:
                return failed
            return jail.run_in_jail(_in_clone(policy, dest, cwd))
        finally:
            agent.drop_clone(dest)

    return run


def machine_tool_policy_factory(
    states: Mapping[str, state_configs.StateConfig],
    cwd: pathlib.Path,
    *,
    protect_paths: tuple[pathlib.Path, ...],
    data_dir: pathlib.Path | None,
    bundle_dir: pathlib.Path | None = None,
    in_place: bool = True,
    shared_writes: tuple[pathlib.Path, ...],
    reporter: app_reporter.Reporter = app_reporter.STDIO_REPORTER,
) -> live_world.ToolPolicyFactory:
    """Return the per-call tool-jail policy builder for a machine.

    The one shared `jail_policy` over the state's own config, plus the machine deltas (the
    bundle's protect paths, the read grant on the `scripts/` of a bundle outside `cwd`, the data
    dir's grant and `$AGENT6_MACHINE_DATA_DIR`), so operator grants, `protect_git`, hidden
    paths, env and tool mounts hold in a tool jail as in a run command.

    Args:
        states: The resolved config of each state, bounded at startup.
        cwd: The repository.
        protect_paths: The bundle's files; each state's level decides what keeps them read-only.
        data_dir: The machine's writable scratch, when it has one.
        bundle_dir: The directory holding the machine file, which a command's `scripts/`
            path names; None when it is the repository.
        in_place: Whether commands run in the repository rather than a per-call clone.
        shared_writes: The regions any state of the machine may write; a state's grant inside
            one is dropped as inside its own.
        reporter: Receives the line that states what an in-place call's start copied.

    Returns:
        The builder.
    """
    env_base = result_format.passthrough_env()
    scripts = None if bundle_dir is None else bundle.scripts_path(bundle_dir, cwd)
    # A bundle outside `cwd` is outside every jail: its tool jails read its `scripts/` alone.
    scripts_grant = (scripts,) if scripts is not None and scripts.is_absolute() else ()
    extra_rw: tuple[pathlib.Path, ...] = ()
    if data_dir is not None:
        # extra_rw_paths mount at their real locations on every isolation level.
        env_base["AGENT6_MACHINE_DATA_DIR"] = str(data_dir)
        extra_rw = (data_dir,)
    # Resolved once per state: every tool jail of the run binds the same directories.
    grants = {
        name: tools_policy.resolve_grants(sc.config, cwd, shared_writes=shared_writes)
        for name, sc in states.items()
    }

    def build(
        state: str, argv: tuple[str, ...], timeout_s: float, pass_env: tuple[str, ...]
    ) -> kinds.JailPolicy:
        """Return one call's policy; the pass_env names were allowed at startup.

        Args:
            state: The tool state's name, which selects its resolved config.
            argv: The rendered command.
            timeout_s: The command's wall-clock cap.
            pass_env: The operator environment variables the command receives, when set.

        Returns:
            The policy, with the repository as the command's working directory.

        Raises:
            JailUnavailableError: No config was resolved for the state.
        """
        resolved = states.get(state)
        if resolved is None:
            raise jail_launcher.JailUnavailableError(f"no config was resolved for state {state!r}")
        cfg, isolation = resolved.config, resolved.isolation
        if scripts is not None:
            argv = bundle.anchored_argv(argv, scripts)
        env = {**env_base, **{k: os.environ[k] for k in pass_env if k in os.environ}}
        # A tool's processes die with its state, so its network is its own, never a shared one.
        network = target_policy.resolve_network(cfg, isolation)
        policy = tools_policy.jail_policy(
            cwd,
            cfg,
            isolation,
            argv,
            timeout_s=timeout_s,
            network="host" if network == "host" else "none",
            extra_ro_paths=scripts_grant,
            extra_rw_paths=extra_rw,
            extra_protect_paths=host_preflight.protected_at(isolation, protect_paths, cwd),
            env_base=env,
            search_path=sandbox_paths.command_search_path(cfg, cwd, grants[state], isolation),
            grants=grants[state],
        )
        if in_place:
            session_runtime.record_git_exposure(
                cwd, target_policy.effective_controls(cfg, isolation), reporter=reporter
            )
        return policy

    return build


def _state_policies(
    spec: schema.MachineSpec,
    configs: state_configs.MachineConfigs,
    cwd: pathlib.Path,
    *,
    protect_paths: tuple[pathlib.Path, ...],
    data_dir: pathlib.Path,
    bundle_dir: pathlib.Path,
    shared_writes: tuple[pathlib.Path, ...],
) -> list[kinds.JailPolicy]:
    """Return the jail policy each state that runs commands gets, built as the run builds it.

    A tool state's comes from `machine_tool_policy_factory`; an agent state's commands get the
    shared `jail_policy` over the state's config.

    Args:
        spec: The machine.
        configs: The run's resolved configs.
        cwd: The repository.
        protect_paths: The bundle's read-only paths.
        data_dir: The instance's writable scratch.
        bundle_dir: The directory holding the machine file.
        shared_writes: The regions any state of the machine may write by config.

    Returns:
        One policy per tool or agent state.
    """
    # Built to read, not to run: `in_place=False` records no git exposure.
    tool_policy = machine_tool_policy_factory(
        configs.states,
        cwd,
        protect_paths=protect_paths,
        data_dir=data_dir,
        bundle_dir=bundle_dir,
        in_place=False,
        shared_writes=shared_writes,
    )
    policies: list[kinds.JailPolicy] = []
    for name, state in spec.states.items():
        if isinstance(state, schema.ToolState):
            policies.append(tool_policy(name, ("true",), 1.0, ()))
        elif isinstance(state, schema.AgentState):
            resolved = configs.states[name]
            granted = tools_policy.resolve_grants(resolved.config, cwd)
            policies.append(
                tools_policy.jail_policy(
                    cwd,
                    resolved.config,
                    resolved.isolation,
                    ("true",),
                    search_path=sandbox_paths.command_search_path(
                        resolved.config, cwd, granted, resolved.isolation
                    ),
                    grants=granted,
                )
            )
    return policies


def _unmerged_chain(cwd: pathlib.Path, machine_id: str) -> str | None:
    """Return the remedy when the machine's chain holds work HEAD lacks, else None.

    The chain ref and the visible branch both outlive an instance directory.

    Args:
        cwd: The repository.
        machine_id: The machine a fresh instance would start.

    Returns:
        The sentence naming the branch, the merge and the discard, or None when HEAD holds
        both tips.
    """
    ref = ref_read.machine_chain_ref_for(machine_id)
    branch = ref_read.machine_branch_for(machine_id)
    tips = (ref_read.chain_tip(cwd, ref), ref_read.chain_tip(cwd, branch))
    if all(tip is None or ref_read.is_ancestor(cwd, tip, "HEAD") for tip in tips):
        return None
    return (
        f"its chain branch {branch!r} exists with a previous instance's work."
        f" Keep it (`git merge {branch}`) or discard it"
        f" (`git branch -D {branch}` and `git update-ref -d {ref}`), then rerun."
    )


def _archive_for_restart(
    root: pathlib.Path,
    cwd: pathlib.Path,
    machine_id: str,
    reporter: app_reporter.Reporter,
    *,
    starting: bool,
) -> int | None:
    """Archive a stopped instance for `--restart`, once nothing else can refuse the start.

    Args:
        root: The instance directory.
        cwd: The repository.
        machine_id: The machine.
        reporter: Receives the archive's path, or the refusal.
        starting: The run starts next. False only refuses a running instance and unmerged work,
            before the start's advice, and leaves the instance in place.

    Returns:
        None to go on. Else the exit code: 2 when the chain holds unmerged work, with the
        instance left in place; 1 when the instance runs, or cannot be read or moved.
    """
    journal = machine_journal.MachineJournal(root)
    if not journal.exists():
        return None
    try:
        with machine_journal.machine_lock(root):
            unmerged = _unmerged_chain(cwd, machine_id)
            if unmerged is not None:
                reporter.refuse(f"cannot restart {machine_id}: {unmerged}")
                return 2
            if not starting:
                return None
            archive = machine_journal.archive_instance(root, journal.end_event())
    except machine_journal.JournalError as exc:
        reporter.error(str(exc))
        return 1
    reporter.note(f"archived the previous run to {archive}")
    return None


def _labelled(reporter: app_reporter.Reporter, where: str) -> app_reporter.Reporter:
    """Return a reporter whose stderr lines name the overlay they are about.

    Args:
        reporter: The reporter to wrap.
        where: The overlay's label, such as `[states.<name>.config]`.

    Returns:
        A copy whose stderr lines end in `(<where>)`; `reporter` itself when `where` is empty.
    """
    if not where:
        return reporter

    def err(msg: str) -> None:
        reporter.err(f"{msg} ({where})")

    return dataclasses.replace(reporter, err=err)


def _unrepeated(reporter: app_reporter.Reporter, said: set[str]) -> app_reporter.Reporter:
    """Return a reporter that drops a stderr line already in `said`, recording the rest.

    Args:
        reporter: The reporter to wrap.
        said: The lines printed so far, shared across the wrapped reporters.

    Returns:
        A copy whose stderr skips a repeat.
    """

    def err(msg: str) -> None:
        if msg not in said:
            said.add(msg)
            reporter.err(msg)

    # A set of its own: two states with the same folder each name it under their label.
    return dataclasses.replace(reporter, err=err, warned=set())


def run_machine(  # noqa: C901, PLR0911, PLR0912, PLR0915  # the refusals, one per surface, in order
    path: pathlib.Path,
    reporter: app_reporter.Reporter,
    *,
    invoked_as: str | None = None,
    config_paths: tuple[pathlib.Path, ...] = (),
    exit_on_wait: bool = False,
    restart: bool = False,
    disable_sandbox: bool = False,
    auto_approve: bool = False,
    no_commands: bool = False,
) -> int:
    """Run a machine to its end, wait or stop.

    Args:
        path: The `.asm.toml`.
        reporter: The two output channels.
        invoked_as: The name or file to repeat in the restart command.
        config_paths: The `--config` files, part of the operator's ceiling.
        exit_on_wait: Return at the first wait state instead of blocking through it.
        restart: Archive the stopped instance, if any, and start a fresh run.
        disable_sandbox: Run unconfined.
        auto_approve: Approve every run_command in the agent states.
        no_commands: Withhold the command tools from the agent states.

    Returns:
        The exit code: 0 when the machine ended ok, waits or stopped, 1 on a failure, 2 on a
        refusal.
    """
    try:
        spec = semantics.load_machine(path)
    except schema.MachineError as exc:
        return _fail(reporter, path, list(exc.problems))
    # A security boundary: `load_machine` does not validate the bundle, so run does, like check.
    bundle_problems = bundle.validate_bundle(spec, path)
    if bundle_problems:
        return _fail(reporter, path, bundle_problems, "bundle")
    cwd = pathlib.Path.cwd()
    uncommitted = uncommitted_refusal(path, cwd, reporter=reporter)
    if uncommitted is not None:
        reporter.refuse(uncommitted)
        return 2
    agent_states = {n: s for n, s in spec.states.items() if isinstance(s, schema.AgentState)}
    # mode="run" agent states edit and commit; they need a resolved git identity.
    has_run_agent = any(s.mode == "run" for s in agent_states.values())
    has_tool_state = any(isinstance(s, schema.ToolState) for s in spec.states.values())
    agent_runner: (
        Callable[[contracts.AgentRequest, pathlib.Path | None], contracts.AgentExecResult] | None
    ) = None
    env = detect.probed_environment()
    # The machine's own file and scripts are read-only in every jail: no state rewrites them.
    protect_paths = host_preflight.machine_protect_paths(path, cwd, config_paths)
    # Every machine resolves its configs: a pure wait/branch machine still reads keep_snapshots.
    # The three flags travel in them, to each agent state as its overlay and resolved isolation.
    try:
        configs = state_configs.resolve_configs(
            spec,
            cwd,
            env,
            config_paths=config_paths,
            disable_sandbox=disable_sandbox,
            auto_approve=auto_approve,
            no_commands=no_commands,
        )
    except state_configs.ConfigWidenedError as exc:
        for problem in exc.problems:
            reporter.refuse(problem)
        return 2
    except detect.IsolationUnavailableError as exc:
        reporter.refuse(str(exc))
        return 2
    except validation.ConfigError as exc:
        reporter.error(str(exc))
        return 2
    cfg = configs.machine.config
    # Every state's grants are judged against the regions any state may write.
    shared_writes = state_configs.shared_write_regions(configs, cwd)
    root = layout.machines_root(paths.state_dir(cwd)) / spec.machine
    if restart:
        code = _archive_for_restart(root, cwd, spec.machine, reporter, starting=False)
        if code is not None:
            return code
    # Counted by the configured word: an `auto` that asks here is named as that.
    asking: collections.Counter[str] = collections.Counter()
    for name, state in agent_states.items():
        granted = agent.apply_operator_env_grants(configs.states[name].config)
        resolved = target_policy.resolve_run_commands(granted, configs.states[name].isolation)
        if state.mode == "run" and resolved == "ask":
            asking[granted.sandbox.run_commands] += 1
    if asking:
        # Preview the launcher's default without writing a grant before the last refusal.
        standing, away = "", ipc_approvals.spawned_away()
        if not restart:  # the instance that a restart archives answers nothing for the next one
            standing = ipc_approvals.standing_answer(root, ipc_approvals.COMMAND_SCOPE)
            if standing == "session" and process.worker_died(root):
                standing = ""  # the dead supervisor's allows expire under the lock below
            away = ipc_approvals.away_mode(root) or away
        if standing == "session-deny":
            outcome = "the session denial withholds the command tools."
        elif standing == "session" or away == "approve":
            outcome = "run_command is approved until the machine stops or ends."
        elif away == "wait":
            outcome = "run_command waits for a front-end to answer."
        else:
            always = (
                f'set sandbox.run_commands = "allow" in {config_paths[-1]}'
                if config_paths
                else "run `agent6 config set --repo sandbox.run_commands allow`"
            )
            outcome = (
                "an unattended machine auto-denies run_command."
                f" Approve for this invocation with --auto-approve, or {always} to always allow."
                " Edits and the auto-commit need no approval. Verify shares run_command's gate."
            )
        for word, states in sorted(asking.items()):
            reporter.note(
                f"this machine has {grammar.plural(states, "mode='run' agent state")} and"
                f" {_asks(word)}; {outcome}"
            )
    base_commit = None
    # has_run_agent supplies both clone arguments: every tool and agent state then runs in a clone.
    if has_run_agent:
        try:
            # A restart starts from HEAD: it reads no journal that it is about to archive.
            if not restart and (events := machine_journal.MachineJournal(root).read()):
                begin = events[0]
                if not isinstance(begin, machine_journal.MachineBegin) or not begin.base_commit:
                    reporter.refuse(
                        "this machine's journal has no starting commit.\n"
                        + machine_journal.fresh_start_remedy(root)
                    )
                    return 2
                base_commit = begin.base_commit
            else:
                base_commit = status_read.head_commit(cwd)[0]
        except (errors.GitError, machine_journal.JournalError) as exc:
            reporter.refuse(f"cannot resolve the machine's starting commit: {exc}")
            return 2
        if not base_commit:
            reporter.refuse("machine clones need a committed starting point")
            return 2
        cfg = worktree_setup.read_if_unset(cfg, cwd, reporter=reporter, at=base_commit)
        if cfg is not configs.machine.config:
            # parallel.* is machine-wide: a state with no config table shares the machine's config.
            machine = dataclasses.replace(configs.machine, config=cfg)
            setup = cfg.git.worktree.setup_command
            configs = dataclasses.replace(
                configs,
                machine=machine,
                states={
                    name: machine
                    if resolved is configs.machine
                    else dataclasses.replace(
                        resolved, config=resolved.config.with_setup_command(setup)
                    )
                    for name, resolved in configs.states.items()
                },
            )
        for name, resolved in configs.states.items():
            state_cfg = resolved.config
            asks = target_policy.resolve_run_commands(state_cfg, resolved.isolation) == "ask"
            if state_cfg.git.worktree.setup_argv and asks:
                reporter.refuse(
                    f"state {name!r} needs workspace setup, but"
                    f" {_asks(state_cfg.sandbox.run_commands)}; "
                    "use --auto-approve or set sandbox.run_commands='allow' to allow setup"
                )
                return 2
    keep_snapshots = cfg.machine.keep_snapshots
    # One clone base for the agent states' per-state clones and the tool states' per-call trees.
    clone_root = worktrees.child_worktree_root(cfg, cwd, f"machine-{spec.machine}")

    if agent_states or has_tool_state:
        try:
            for name in agent_states:
                configs.states[name].config.require_runnable("worker")
        except validation.ConfigError as exc:
            reporter.error(str(exc))
            return 2
        # The allowlist is the operator's own: no overlay is merged into it.
        denied = host_preflight.machine_pass_env_refusal(configs.operator.config, spec.states)
        if denied is not None:
            reporter.refuse(denied)
            return 2
        if not lock.hold_workspace(cwd):
            reporter.refuse(lock.WORKSPACE_PACKING.format(root=cwd))
            return 2
        # Each config refuses as it would for a plain run with no MCP server: a machine starts none.
        for label, resolved in state_configs.labelled_configs(configs):
            judged = resolved.config.model_copy(update={"mcp": sandbox_config.MCPConfig()})
            refusal = confine.startup_refusal(
                judged, resolved.isolation, cwd, cloned=has_run_agent, reporter=reporter
            )
            if refusal is not None:
                reporter.refuse(f"{label}{refusal}")
                return 2
        refusal = host_preflight.hidden_data_refusal(
            root / "data", spec.states, configs
        ) or host_preflight.cloned_repository_refusal(cwd, spec.states, configs)
        if refusal is not None:
            reporter.refuse(refusal)
            return 2
        scripts = bundle.scripts_path(path.parent, cwd)
        if has_tool_state and scripts.is_absolute():
            try:
                policies = _state_policies(
                    spec,
                    configs,
                    cwd,
                    protect_paths=protect_paths,
                    data_dir=root / "data",
                    bundle_dir=path.parent,
                    shared_writes=shared_writes,
                )
            except jail_launcher.JailUnavailableError as exc:
                reporter.refuse(str(exc))
                return 2
            refusal = host_preflight.scripts_grant_refusal(
                scripts, configs, spec.states, cwd, shared_writes, policies
            )
            if refusal is not None:
                reporter.refuse(refusal)
                return 2
        if agent_states:
            # A state can inherit roles besides its worker; the ceiling itself makes no calls.
            for name in agent_states:
                state_cfg = state_configs.agent_config(
                    configs.states[name].config, remaining_usd=spec.budget.max_usd
                )
                missing = session_setup.check_provider_keys(state_cfg)
                if missing is not None:
                    reporter.err(missing)
                    return 2
                routes = {
                    (route.provider, route.model)
                    for route in state_cfg.models.configured().values()
                }
                # The state's own budget: its config may set a cap the machine's does not. After
                # check_provider_keys, which refreshed the price cache.
                budget_err = preflight.budget_preflight(state_cfg, routes=routes, reporter=reporter)
                if budget_err is not None:
                    reporter.refuse(f"{name}: {budget_err}")
                    return 2
            # Resolved on the host: a confined agent cannot read ~/.gitconfig.
            commit_identity: git_read.CommitIdentity | None = None
            if has_run_agent:
                base = git_read.CommitIdentity(name=cfg.git.commit.name, email=cfg.git.commit.email)
                try:
                    name, email = git_read.verify_git_identity(cwd, base)
                except errors.GitError as exc:
                    reporter.error(str(exc))
                    return 2
                commit_identity = git_read.CommitIdentity(name=name, email=email)
            agent_runner = agent.build_machine_agent_runner(
                {
                    state_name: agent.state_overlay(configs.states[state_name], path)
                    for state_name in agent_states
                },
                cwd,
                root / "agent_transcripts",
                protect_paths,
                commit_identity,
                # A machine that writes never touches the checkout: each state works a fresh clone.
                machine_id=spec.machine if has_run_agent else None,
                clone_root=clone_root if has_run_agent else None,
                shared_writes=shared_writes,
            )
    try:
        # The machine's warnings print once; a state's own table adds, under its label, the
        # ones it does not inherit.
        inherited: set[str] = set()
        for label, resolved in state_configs.labelled_configs(configs):
            if resolved is configs.operator:
                continue  # the ceiling runs nothing itself
            said = inherited if resolved is configs.machine else set(inherited)
            confine.warn_sandbox_gaps(
                resolved.isolation,
                env,
                resolved.config,
                root=cwd,
                cloned=has_run_agent,
                reporter=_unrepeated(_labelled(reporter, label.removesuffix(": ")), said),
            )
    except jail_launcher.JailUnavailableError as exc:
        # The exposure scan builds the jail policy, which creates the jail's HOME.
        reporter.refuse(str(exc))
        return 2
    for line in host_preflight.movable_warnings(path, cwd, config_paths, spec.states, configs):
        reporter.warn(line)
    confine.warn_cleartext_credential_endpoints(cfg, reporter=reporter)
    if restart:
        code = _archive_for_restart(root, cwd, spec.machine, reporter, starting=True)
        if code is not None:
            return code
    journal = machine_journal.MachineJournal(root, keep_snapshots=keep_snapshots)
    data_dir = root / "data"
    try:
        with machine_journal.machine_lock(root):
            journal.ensure_dirs()
            # Refused before any worker.pid stamp: a stamped pid would read "started" and then
            # "running" forever in `machine status`.
            events = journal.read()
            if journal.exists():
                try:
                    semantics.load_machine(journal.source_path)
                except schema.OldOutputKeysError:
                    reporter.refuse(machine_journal.old_keys_refusal(root))
                    return 2
                except schema.MachineError:
                    pass  # a recorded file that differs from `path` fails the drift check below
                if events and isinstance(events[-1], machine_journal.MachineEnd):
                    end = events[-1]
                    rerun = shlex.join(
                        ("agent6", "machine", "run", str(invoked_as or path), "--restart")
                    )
                    reporter.refuse(
                        f"{spec.machine} already ended in {end.state!r}"
                        f" ({end.status}: {end.reason})."
                        f" Replay it with `agent6 machine replay {spec.machine}`,"
                        f" or start a fresh run with `{rerun}`."
                    )
                    return 2
                # A live instance runs the bundle it recorded.
                drift = machine_journal.bundle_drift(root, path)
                if drift is not None:
                    reporter.refuse(
                        f"{drift}. A live instance runs the bundle it recorded."
                        f" {machine_journal.fresh_start_remedy(journal.root)}"
                    )
                    return 2
            paths.mkdir_for_real_user(data_dir)
            # A leftover stop marker would park this invocation at its first boundary.
            machine_journal.clear_stop_request(root)
            # Before the drive re-runs the state, which starts a fresh log over the crashed one.
            crash_spend.book_crashed_attempt(journal, root)
            # A grant lasts until the machine stops: a killed supervisor's allows end with it.
            if process.worker_died(root):
                ipc_approvals.clear_session_grants(root)
            if not journal.exists():
                unmerged = _unmerged_chain(cwd, spec.machine) if has_run_agent else None
                if unmerged is not None:
                    reporter.refuse(f"no journal for {spec.machine!r}, but {unmerged}")
                    return 2
                ref = ref_read.machine_chain_ref_for(spec.machine)
                if has_run_agent and ref_read.chain_tip(cwd, ref) is not None:
                    worktree_ops.delete_ref(cwd, ref)
                    reporter.note(
                        "the previous instance's work on"
                        f" {ref_read.machine_branch_for(spec.machine)!r} is in HEAD;"
                        " this instance starts from HEAD"
                    )
                machine_journal.write_bundle(root, path)
            operator_hook = host_preflight.build_machine_notify_hook(
                cfg, spec.machine, root, reporter=reporter
            )

            def surface_notify(kind: str, state: str, message: str, level: str) -> None:
                """Show a notify here, where the foreground run is its own watcher, then hook.

                Args:
                    kind: `notify`, or `end`, which only the hook gets.
                    state: The state entered, or the one the machine ended in.
                    message: The notify message, or the end's reason.
                    level: The notify's level, or the end's status.
                """
                # Presentation never affects control flow: a dead stderr is swallowed.
                if kind == "notify":
                    with contextlib.suppress(OSError):
                        reporter.note(f"notify [{level}] {state!r}: {message}")
                if operator_hook is not None:
                    operator_hook(kind, state, message, level)

            poke_hint_shown = False

            def say_where_it_parked() -> None:
                """Print the wait line; a silent in-process wait reads as a hang."""
                nonlocal poke_hint_shown
                pending = journal.read_pending_wait()
                if pending is not None:
                    # This process is the worker, so the wait is live.
                    reporter.note(
                        machine_state.wait_line(
                            spec.machine,
                            pending.state,
                            pending.wake_at,
                            alive=True,
                            include_poke=not poke_hint_shown,
                        )
                    )
                    poke_hint_shown = True

            def say_tool_failure(state: str, outcome: contracts.ToolExecResult) -> None:
                """Name a failed tool step here: a bare `nonzero` edge reads as progress.

                Args:
                    state: The tool state's name.
                    outcome: Its result, shown as its exit code or timeout and last output line.
                """
                detail = machine_state.tool_failure(
                    outcome.exit_code, outcome.timed_out, outcome.stderr or outcome.stdout
                )
                reporter.note(f"state {state!r}: {detail}")

            tool_policy = machine_tool_policy_factory(
                configs.states,
                cwd,
                protect_paths=protect_paths,
                data_dir=data_dir,
                bundle_dir=path.parent,
                in_place=not has_run_agent,
                shared_writes=shared_writes,
                reporter=reporter,
            )
            world = live_world.LiveWorld(
                cwd=cwd,
                journal=journal,
                agent_runner=agent_runner,
                tool_policy=tool_policy,
                # A machine that writes runs its tool states in its own tree,
                # so an edit-then-check loop sees the run states' commits.
                jail_runner=(
                    machine_tool_runner(
                        cwd,
                        spec.machine,
                        clone_root,
                        configs.states,
                        reporter,
                        tool_policy=tool_policy,
                    )
                    if has_run_agent
                    else None
                ),
                data_dir=data_dir,
                state_log_root=root / "states",
                keep_state_logs=cfg.machine.keep_state_logs,
                notify_hook=surface_notify,
                on_wait=say_where_it_parked,
                on_tool_failure=say_tool_failure,
                on_launcher_warning=lambda state, text: reporter.warn(f"state {state!r}: {text}"),
            )
            result = None
            # Stamped after the last refusal; the finally always clears it.
            process.write_worker_pid(root, os.getpid())
            try:
                app_frontend.apply_spawned_away_default(root, app_frontend.approval_scopes(cfg))
                result = machine_engine.drive(
                    spec,
                    journal,
                    world,
                    live=True,
                    exit_on_wait=exit_on_wait,
                    base_commit=base_commit,
                )
            finally:
                try:
                    if agent_states or has_tool_state:
                        # Under the lease: a tool state's command can write a pack.json in the
                        # checkout. Before the pid goes: a kill here leaves the start check its
                        # evidence that this machine wrote it.
                        pack.quarantine(paths.checkout_root(cwd), warn=reporter.warn)
                finally:
                    # A scheduler resumes the same execution after --exit-on-wait. The grants go
                    # before the pid, so a kill between them leaves a pid the next start acts on.
                    if result is None or result.status != "waiting":
                        ipc_approvals.clear_session_grants(root)
                    process.clear_worker_pid(root)
    except (machine_journal.JournalError, contracts.EngineError) as exc:
        reporter.error(str(exc))
        return 1
    spend, _ = machine_logs.machine_spend(journal.read(), root, alive=False)
    spend_line = (
        f"spent {budget_usage.format_usd(spend.usd, partial=spend.partial)}"
        f" (in={spend.input_tokens} tok, out={spend.output_tokens} tok)"
    )
    if result.status == "waiting":
        reporter.out(
            f"WAITING: {spec.machine} paused in {result.state!r}"
            f" after {_transitions(result.transitions)} ({result.reason}); {spend_line}"
        )
    elif result.status == "stopped":
        reporter.out(
            f"STOPPED: {spec.machine} parked in {result.state!r}"
            f" after {_transitions(result.transitions)} ({result.reason});"
            f" resume with `agent6 machine run {spec.machine}`. {spend_line}"
        )
    else:
        reporter.out(
            f"{result.status.upper()}: {spec.machine} ended in {result.state!r}"
            f" after {_transitions(result.transitions)} ({result.reason});"
            f" {spend_line}"
        )
    # A machine with run states commits to its own branch: the ending names it, as a run's does.
    if branch := machine_state.unmerged_branch(cwd, spec):
        reporter.out(f"\nchanges are on {branch}")
        reporter.out(f"  merge with:  git merge {branch}")
        reporter.out(f"  inspect:     git diff HEAD...{branch}")
    return 0 if result.status in ("ok", "waiting", "stopped") else 1

# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""`agent6 run`, `plan` and `ask`: adapt argv, build the config and the presentation seam.

The lifecycle is `agent6.app.run.run_task`.
"""

from __future__ import annotations

import dataclasses
import os
import pathlib
import shutil
import sys
import time
import uuid
from collections.abc import Callable, Sequence

from agent6 import budget as agent6_budget
from agent6 import directive, errors, kinds, paths, portable
from agent6.app import frontend, preflight, run
from agent6.app.parallel import children as app_children
from agent6.app.session import setup as session_setup
from agent6.config import layer
from agent6.config import model as config_model
from agent6.sessions import event_log, id, ipc_steer
from agent6.sessions import layout as sessions_layout
from agent6.tools import operator_prompts, skill_tools
from agent6.ui import btw, notify, operator_images, spawn, steer
from agent6.ui.cli import (
    ask,
    common,
    console_render,
    interact,
    live,
    preflight_prompts,
    repl,
    steer_tty,
)
from agent6.ui.cli import parallel as cli_parallel
from agent6.viewmodel import listing


def _skills_task_prefix(cfg: config_model.Config, names: tuple[str, ...]) -> tuple[str, str]:
    """Return the task-prompt prefix for the `--skill` names, and an error text or ""."""
    resolved = skill_tools.configured_skills(cfg)
    by_name = {s.name: s for s in (*resolved.enabled, *resolved.always)}
    blocks: list[str] = []
    for n in names:
        skill = by_name.get(n)
        if skill is None:
            if not cfg.skills.enabled:
                return "", (
                    f"--skill: skills are disabled, so {n!r} cannot load"
                    " (agent6 config set skills.enabled true)"
                )
            available = ", ".join(sorted(by_name)) or "(none installed)"
            return "", f"--skill: unknown or disabled skill {n!r}; available: {available}"
        blocks.append(f'<skill name="{skill.name}">\n{skill.text.rstrip()}\n</skill>')
    joined = "\n\n".join(blocks)
    return (
        f"Apply the operator-installed skill(s) below to this task.\n\n{joined}\n\n---\n\n",
        "",
    )


def session_frontend(
    config_paths: tuple[pathlib.Path, ...] = (),
    budget_overrides: session_setup.BudgetOverrides | None = None,
) -> frontend.SessionFrontend:
    """Return the presentation seam the run and resume lifecycles drive.

    The console view is created lazily on `attach_console_view`, and the builders that need
    it close over its cell, so the lifecycle never holds a UI type. The lifecycle owns egress
    itself; only the two exe-spawn primitives it cannot reach (`ui.spawn`) are injected.

    Args:
        config_paths: The `--config` files in command-line order, if any.
        budget_overrides: The budget flags, which hold for the dashboard's follow-ups too.

    Returns:
        A new seam for one invocation.
    """
    # Late-bound: the approver and questioner are built before the view or steer state exists.
    console_cell: list[console_render.ConsoleView | None] = [None]
    steer_cell: list[steer.SteerState | None] = [None]
    tui_enabled = False

    def should_spawn_tui(tui: bool, interactive: bool, mode: str) -> bool:
        nonlocal tui_enabled
        tui_enabled = live.should_spawn_tui(tui=tui, interactive=interactive, mode=mode)
        return tui_enabled

    def build_approver(session_dir: pathlib.Path) -> operator_prompts.Approver:
        """Remember the session record before any run prompts or model calls.

        Args:
            session_dir: The run's record directory.

        Returns:
            The terminal approver.
        """
        common.crash_session.set(session_dir)
        return interact.build_approver(session_dir, console_cell, steer_cell)

    def build_questioner(session_dir: pathlib.Path) -> operator_prompts.Questioner:
        ask = interact.build_questioner(session_dir, console_cell)

        def question(
            request: operator_prompts.QuestionRequest, /
        ) -> operator_prompts.QuestionAnswer:
            if console_cell[0] is not None or tui_enabled:
                return ask(request)
            with notify.preflight(session_dir / sessions_layout.LOGS_NAME):
                return ask(request)

        return question

    def attach_console_view(events: event_log.EventSink, mode: str) -> None:
        """Create the console view on the run's event sink.

        Args:
            events: The run's event sink, whose path names the session dir.
            mode: The session mode, which picks the view's stream.
        """
        view = live.console_view(mode, session_id=events.path.parent.name)
        console_cell[0] = view
        events.subscribe(view)
        if activity := notify.watch(events.path.parent):
            events.subscribe(activity)

    def close_console_view() -> None:
        """Close the console view, if one was attached."""
        view = console_cell[0]
        if view is not None:
            view.close()

    dashboard = live.View(
        config_paths, budget_overrides.argv() if budget_overrides is not None else ()
    )

    def make_steer_state(
        events: event_log.EventSink,
        session_dir: pathlib.Path,
        facts: Callable[[], frontend.SessionFacts],
    ) -> steer.SteerState:
        # The console subscriber is skipped when the command plans to open the dashboard.
        if console_cell[0] is None and (activity := notify.watch(session_dir)):
            dashboard.on_failure = lambda: events.subscribe(activity)
        state = steer_tty.make_steer_state(
            events,
            session_dir,
            console_cell[0],
            facts,
            btw.make_btw_runner(
                session_dir.name,
                launch=btw.direct_launch,
                list_asks=lambda: (
                    [d for d in btw.asks_dir(session_dir).iterdir() if d.is_dir()]
                    if btw.asks_dir(session_dir).is_dir()
                    else []
                ),
                events=events,
                config_paths=config_paths,
            ),
            config_paths=config_paths,
        )
        steer_cell[0] = state
        return state

    return frontend.SessionFrontend(
        # The CLI asks on the terminal, so a piped stdin means it cannot ask.
        # The terminal prompts read /dev/tty, so a redirected stdin under a terminal still asks.
        capabilities=frontend.FrontendCapabilities(
            can_ask=sys.stdin.isatty() or portable.has_controlling_tty()
        ),
        should_spawn_tui=should_spawn_tui,
        console_stream=lambda tui_enabled: live.console_stream(tui_enabled=tui_enabled),
        attach_console_view=attach_console_view,
        close_console_view=close_console_view,
        loop_logger=lambda mode: live.loop_logger(mode, console_cell[0]),
        tui_session=dashboard.over,
        leave_view=dashboard.leave,
        build_approver=build_approver,
        build_questioner=build_questioner,
        make_steer_state=make_steer_state,
        confirm_unconfined_autorun=preflight_prompts.confirm_unconfined_autorun,
        confirm_run_on_run_branch=preflight_prompts.confirm_run_on_run_branch,
        prompt_detach_away_mode=interact.prompt_detach_away_mode,
        build_repl_hook=lambda cwd, budget, session_id, mcp_manager: repl.build_repl_hook(
            cwd,
            budget,
            session_id=session_id,
            config_paths=config_paths,
            mcp_manager=mcp_manager,
            console_view=console_cell[0],
            steer_cell=steer_cell,
        ),
        save_ask_transcript=lambda layout, question, answer: ask.save_ask_transcript(
            layout, question=question, answer=answer
        ),
        build_parent_spawner=(
            lambda cfg, leaves, cwd, state, mode, sid, execution, cap, approve, events, watch: (
                app_children.build_parent_spawner(
                    cfg,
                    cwd,
                    state,
                    explicit_leaves=leaves,
                    mode=mode,
                    session_id=sid,
                    execution_id=execution,
                    runtime=cli_parallel.child_runtime(),
                    max_usd=cap,
                    auto_approve=approve,
                    child_away=interact.child_away_mode(),
                    watch=watch,
                    parent_events=events,
                )
            )
        ),
        agent6_exe=spawn.agent6_exe,
        spawn_detached_resume=lambda cwd, sid, flags: spawn.spawn_detached_resume(
            cwd, sid, config_paths=config_paths, flags=flags
        ),
    )


@dataclasses.dataclass(frozen=True, slots=True)
class ComposedTask:
    """The prompt a session starts from.

    Attributes:
        text: The prompt.
        source_session_id: The session `--from` seeded it from, or "".
    """

    text: str
    source_session_id: str = ""


def _compose_task(
    task: str,
    cfg: config_model.Config,
    *,
    skills: tuple[str, ...],
    seed_from: str,
    context: str = "",
) -> ComposedTask:
    """Assemble the prompt the session starts from.

    In order: another session's context when `--from` seeds this one, the skills prefix, the
    caller's context, then the task as typed.
    `--from` starts a new session and leaves the source untouched; `fork` keeps a session's
    mode, while this takes the mode from the command the operator typed.

    Args:
        task: The task as typed.
        cfg: The effective config.
        skills: The `--skill` names.
        seed_from: The `--from` session, or "".
        context: Text the caller read for the task to follow: a plan to run, a seeded
            session, `--file` contents.

    Returns:
        The composed task.

    Raises:
        OperatorError: A skill or the seed cannot be resolved.
    """
    task = "\n\n".join(part for part in (context, task) if part)
    if skills:
        prefix, skills_err = _skills_task_prefix(cfg, skills)
        if skills_err:
            raise errors.OperatorError(skills_err)
        task = prefix + task
    if not seed_from:
        return ComposedTask(task)
    seed = ask.build_session_seed(pathlib.Path.cwd(), seed_from, latest=False)
    if seed is None:
        raise errors.OperatorError(f"could not seed from {seed_from!r}")
    return ComposedTask(f"{seed.text}\n\n{task}" if task else seed.text, seed.source_session_id)


def _attach_images(  # noqa: PLR0911
    mode: kinds.ResumableMode, session_id: str, words: str, image_paths: Sequence[pathlib.Path]
) -> tuple[pathlib.Path, str] | None:
    """Store the `--image` files in the new session's directory, where its start finds them.

    Args:
        mode: The session's mode, which names its bucket.
        session_id: The new session's id; "" mints one.
        words: The task as typed; "" for images alone.
        image_paths: The `--image` files, in order.

    Returns:
        The session's directory and its task with a label per image; None after printing
        why the images cannot be stored there.
    """
    if words.lstrip().startswith("/"):
        common.error("a slash command takes no image; send the image with an ordinary instruction")
        return None
    try:
        images = operator_images.read(image_paths)
    except operator_images.ImageRefusedError as exc:
        common.error(f"--image: {exc}")
        return None
    state = paths.state_dir(pathlib.Path.cwd())
    if session_id:
        try:
            id.validate_explicit_session_id(session_id)
        except id.SessionIdError as exc:
            common.error(str(exc))
            return None
        if id.session_id_bucket(state, session_id) is not None:
            common.error(
                f"--session-id {session_id!r} already names a session; --image needs a new one"
            )
            return None
    bucket = kinds.session_bucket(mode)
    session_dir = sessions_layout.SessionLayout(
        state, session_id or id.unused_session_id(state, bucket), subdir=bucket
    ).session_dir
    try:
        session_dir.parent.mkdir(parents=True, exist_ok=True)
        session_dir.mkdir()  # claims the id: a second launch with it stops here
    except FileExistsError:
        common.error(f"--image: another launch took session {session_dir.name!r} first")
        return None
    except OSError as exc:
        common.error(f"--image: cannot store the images in {session_dir}: {exc}")
        return None
    try:
        message = operator_images.attach(session_dir, words, images)
        ipc_steer.write_launch_input(session_dir, message)
    except OSError as exc:
        shutil.rmtree(session_dir, ignore_errors=True)
        common.error(f"--image: cannot store the images in {session_dir}: {exc}")
        return None
    return session_dir, message.text


def _ended_before_start(
    mode: kinds.ResumableMode,
    surface: directive.Surface,
    task: str,
    *,
    auto_init: Callable[[], bool],
) -> int | None:
    """Return the exit code of a first task that starts no execution, or None to start it.

    Args:
        mode: `run`, `plan` or `ask`.
        surface: Where the task was sent.
        task: The task as typed.
        auto_init: Says whether the start creates the repository its directory lacks.

    Returns:
        0 after `/help`, 2 after a refusal, None to start.
    """
    if task.strip() == "/help":
        # As a composer's `/help` lists them, without the picks: this command line has their flags.
        rows = [r for r in directive.commands_for(surface) if directive.parse_pick(r.name) is None]
        width = max(len(row.name) for row in rows)
        for row in rows:
            print(f"  {row.name:<{width}}  {row.help}")
        return 0
    # The git wall first, so a scratch dir does not clear every other wall before hitting it.
    if mode != "ask" and not preflight.require_git_repo(pathlib.Path.cwd(), auto_init=auto_init):
        return 2
    # The operator's words, before image labels, `--file` text or a seed join them.
    if (problem := common.steer_problem(task, surface)) is not None:
        common.error(problem)
        return 2
    return None


def _cmd_run(
    config_paths: tuple[pathlib.Path, ...],
    task: str,
    *,
    session_id: str = "",
    context: str = "",
    operator_task: str | None = None,
    interactive: bool = False,
    tui: bool = False,
    mode: kinds.ResumableMode = "run",
    seed_from: str = "",
    source_session_id: str = "",
    skills: tuple[str, ...] = (),
    budget_overrides: session_setup.BudgetOverrides | None = None,
    sandbox_overrides: session_setup.SandboxOverrides | None = None,
    preset: str = "",
    parallel_spec: str = "",
    worktree: bool = False,
    metric: directive.MetricSpec | None = None,
    standing_goal: str = "",
    pins: tuple[str, ...] = (),
    model: str = "",
    effort: kinds.EffortSetting | None = None,
    images: Sequence[pathlib.Path] = (),
    git_init: bool = False,
    budget_settled: Callable[[agent6_budget.BudgetTracker], None] = lambda _budget: None,
) -> int:
    """Adapt `agent6 run`, `plan` and `ask` argv and drive the lifecycle.

    Builds the effective config, applies the flag overrides, resolves skills, routes
    `--parallel`, then hands off to `app.run.run_task` with the injected seam.

    Args:
        config_paths: The `--config` files in command-line order, if any.
        task: The task as typed.
        session_id: A session id to use; "" allocates one.
        context: Text the caller read for the task to follow: a plan to run, a seeded
            session, `--file` contents.
        operator_task: The words before composition; None means the task.
        interactive: Stay attached for a conversation.
        tui: Open the dashboard.
        mode: `run`, `plan` or `ask`.
        seed_from: The `--from` session, or "".
        source_session_id: The lineage to record when not seeded.
        skills: The `--skill` names.
        budget_overrides: The budget flags.
        sandbox_overrides: The sandbox flags.
        preset: The `--preset` name.
        parallel_spec: The `--parallel` child spec, or "".
        worktree: Give the run its own git worktree.
        metric: The operator's metric for this run, or None.
        standing_goal: The `--standing` goal, or "".
        pins: The pinned session ids.
        model: The `--model` selector.
        effort: The `--effort` value.
        images: The `--image` files, sent with the task.
        git_init: The `--git-init` flag: `git.auto_init` for this start.
        budget_settled: Receives the execution's budget tracker once its spend is settled.

    Returns:
        The exit code; 2 on a refusal.
    """
    surface: directive.Surface = "start" if mode == "run" else "plan/ask"

    def auto_init() -> bool:
        """Return whether this start creates the repository its directory lacks."""
        if git_init:
            return True
        # The wall asks only where no `.git` is on the directory's path; the session's load follows.
        loaded = layer.load_effective(pathlib.Path.cwd(), config_paths, preset=preset)
        return loaded.config.git.auto_init

    if (ended := _ended_before_start(mode, surface, task, auto_init=auto_init)) is not None:
        return ended
    if operator_task is None:
        operator_task = task
    reserved: pathlib.Path | None = None
    if images:
        attached = _attach_images(mode, session_id, task, images)
        if attached is None:
            return 2
        reserved, task = attached
        operator_task, session_id = task, reserved.name
    try:
        effective = session_setup.load_session_config(
            pathlib.Path.cwd(),
            config_paths,
            mode=mode,
            preset=preset,
            budget_overrides=budget_overrides,
            sandbox_overrides=sandbox_overrides,
            model=model,
            effort=effort,
            git_init=git_init,
        )
        cfg, explicit_leaves = effective.config, effective.explicit_leaves
        try:
            composed = _compose_task(task, cfg, skills=skills, seed_from=seed_from, context=context)
        except errors.OperatorError as exc:
            common.error(f"{exc}")
            return 2
        task = composed.text
        source_session_id = composed.source_session_id or source_session_id

        # `--parallel` is a run that opens with a dispatch merged by rank; run mode only.
        opening: directive.Segment | None = None
        if parallel_spec and mode == "run":
            # Depth 1: a child (AGENT6_CHILD) never dispatches work itself.
            if os.environ.get("AGENT6_CHILD"):
                common.refuse(
                    "--parallel is unavailable inside a child (parallel dispatch is depth 1)."
                )
                return 2
            # Before any session exists: a spec that cannot run names its reason here.
            if (refusal := cli_parallel.spec_refusal(cfg, parallel_spec)) is not None:
                common.refuse(refusal)
                return 2
            opening = directive.Segment(task=task, spec=parallel_spec)

        return run.run_task(
            cfg,
            task,
            frontend=dataclasses.replace(
                session_frontend(config_paths, budget_overrides), budget_settled=budget_settled
            ),
            started_at=time.time(),
            execution_id=uuid.uuid4().hex,
            operator_task=operator_task,
            session_id=session_id,
            source_session_id=source_session_id or None,
            interactive=interactive,
            tui=tui,
            mode=mode,
            budget_overrides=budget_overrides,
            sandbox_overrides=sandbox_overrides,
            pins=pins,
            metric=metric,
            standing_goal=standing_goal,
            model=model,
            explicit_leaves=explicit_leaves,
            worktree=worktree,
            config_paths=config_paths,
            effective=effective,
            opening=opening,
            surface=surface,
        )
    finally:
        # The images of a session that never started.
        if reserved is not None and listing.is_session_husk(reserved):
            shutil.rmtree(reserved, ignore_errors=True)

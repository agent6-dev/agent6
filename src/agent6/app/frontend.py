# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""Define the seam a front-end injects into the run and resume lifecycles.

`SessionFrontend` with its capability and steer contracts, and the away-mode policy applied
when a launcher spawns a run detached.
"""

from __future__ import annotations

import contextlib
import dataclasses
import os
import pathlib
from collections.abc import Callable, Sequence
from typing import Protocol

from agent6 import budget, kinds, portable
from agent6.app.parallel import children, relay
from agent6.app.session import mcp_roster
from agent6.config import model as config_model
from agent6.sessions import event_log, ipc_approvals, layout
from agent6.tools import mcp_client, operator_prompts


@dataclasses.dataclass(frozen=True, slots=True)
class SessionFacts:
    """Hold the live facts the CLI pause banner shows.

    Read inside a signal handler, so every field is already in memory.

    Attributes:
        spend: The run's spend so far as the listings spell it: points, dollars or both.
        model: The model in use.
        run_commands: The run-commands policy word.
        isolation: The isolation level word.
        network: The network the run's commands join.
    """

    spend: str
    model: str
    run_commands: str
    isolation: str
    network: str


class SteerHooks(Protocol):
    """Declare what the lifecycle needs of the front-end's steer state.

    `ui/steer.SteerState` satisfies it structurally.
    """

    requested: Callable[[], bool]
    clear: Callable[[], None]
    prompt: Callable[[], str | None]
    restore: Callable[[], None]
    interrupt: Callable[[], bool]
    reset_stage: Callable[[], None]
    command_pause: Callable[[], None]


def approval_scopes(cfg: config_model.Config) -> tuple[str, ...]:
    """Return the command and configured MCP scopes, never a host or an editor server.

    A grant is per scope, so an approve-all with only the command scope granted would block
    on the first MCP call.

    Args:
        cfg: The resolved config.

    Returns:
        `command`, then `mcp.<name>` for each enabled server in config.
    """
    servers = tuple(f"{ipc_approvals.MCP_SCOPE_PREFIX}{name}" for name in cfg.mcp.enabled_servers)
    return (ipc_approvals.COMMAND_SCOPE, *servers)


def settle_away_mode(
    session_dir: pathlib.Path,
    cfg: config_model.Config,
    *,
    can_ask: bool,
    from_next_prompt: bool = False,
) -> None:
    """Settle the away mode at an execution's start.

    A front-end that can ask (a terminal, an ACP client) drops a stale detach answer, since
    someone is there to answer; a start nobody can answer for honours the away marker the
    launcher set. The first execution of a terminal command drops all grants. An allow lasts
    through follow-ups at `next` until the command exits. An ACP turn keeps its session's grants.

    Args:
        session_dir: The session dir holding the away marker and the grants.
        cfg: The resolved config, for the scopes `AGENT6_DETACHED_AWAY=approve` grants.
        can_ask: Whether approvals and questions reach a human.
        from_next_prompt: Whether this execution continues the same terminal command.
    """
    if can_ask:
        ipc_approvals.clear_away_mode(session_dir)
        if not from_next_prompt and portable.has_controlling_tty():
            ipc_approvals.clear_session_grants(session_dir)
    else:
        apply_spawned_away_default(session_dir, approval_scopes(cfg))


def apply_spawned_away_default(session_dir: pathlib.Path, scopes: tuple[str, ...]) -> None:
    """Honor AGENT6_DETACHED_AWAY, set by a launcher that spawns a run detached.

    Without it a spawned run with no terminal waits on every approval for a viewer; `deny`
    answers them. An away mode on the session dir is the operator's own detach answer and wins:
    overwriting a chosen 'deny' with 'wait' would block the run on an approval nobody answers.
    A standing answer is the operator's own too: `approve` grants only a scope that holds none.

    Args:
        session_dir: The session dir.
        scopes: The approval scopes `AGENT6_DETACHED_AWAY=approve` grants.
    """
    away = os.environ.get("AGENT6_DETACHED_AWAY", "")
    if not away or ipc_approvals.away_mode(session_dir):
        return
    if away == "approve":
        # approve is never stored in away.mode (deny|wait): it is an allow marker per scope.
        for scope in scopes:
            if not ipc_approvals.standing_answer(session_dir, scope):
                ipc_approvals.set_session_allow(session_dir, scope)
    elif away in ipc_approvals.AWAY_MODES:
        ipc_approvals.set_away_mode(session_dir, away)


@dataclasses.dataclass(frozen=True, slots=True)
class FrontendCapabilities:
    """Declare what a surface can do, so a headless run denies rather than fabricates answers.

    Attributes:
        can_ask: Approvals and ask_user reach a human; `ui/cli` sets it from `isatty()`.
    """

    can_ask: bool = True


@dataclasses.dataclass(frozen=True, slots=True)
class SessionFrontend:
    """Hold the presentation and process-spawn callables `ui/cli` injects into the lifecycles.

    The console view lives cli-side and the lifecycle only signals attach and close; the
    lifecycle owns the session-dir bridge. One value serves both `run_task` and `resume_task`;
    resume never calls the run-only fields.

    Attributes:
        capabilities: What this surface can do at all.
        should_spawn_tui: Whether to open the TUI for this invocation.
        console_stream: Whether a console view shows the session, by whether the TUI is on.
        attach_console_view: Attaches the console view to the event sink of a run in this mode.
        close_console_view: Closes the console view.
        loop_logger: Builds the loop's logger for a run id.
        tui_session: The context a TUI-backed run runs inside. It ends with the execution, before
            the operator leaves the view; what is printed after it waits for `leave_view`.
        build_approver: Answers the approvals the gate journals on the session dir's bridge.
        build_questioner: Answers the questions the gate journals on the session dir's bridge.
        make_steer_state: Builds the steer state over the sink, the session dir and the facts.
        confirm_unconfined_autorun: Confirms running commands unconfined.
        confirm_run_on_run_branch: Confirms starting on a run branch.
        prompt_detach_away_mode: Asks the away mode when the run detaches.
        build_repl_hook: Builds the hook a run with `-i` calls after each commit.
        save_ask_transcript: Saves an ask's transcript.
        build_parent_spawner: Builds the dispatch spawner or None, from the session's id and its
            execution's. The parent sink records child activity. The watch answers child prompts
            and counts spend.
        agent6_exe: The agent6 executable to spawn.
        worker_registered: Runs once the execution registered its worker, before it builds a tool:
            delivers a cancel that arrived earlier, drops editor answers that are not its own and
            links the run it replaces.
        leave_view: Waits, for the command it names, until the operator left the view that
            `tui_session` opened, then prints what was kept for the terminal.
        mcp_servers: Editor servers for this execution only.
        spawn_detached_resume: (cwd, session_id, flags) -> spawns the detached execution under
            this invocation's overrides as CLI options (see `session_setup.override_flags`).
        budget_settled: Receives the execution's budget tracker once its spend is settled.
    """

    capabilities: FrontendCapabilities
    should_spawn_tui: Callable[[bool, bool, str], bool]
    console_stream: Callable[[bool], bool]
    attach_console_view: Callable[[event_log.EventSink, str], None]
    close_console_view: Callable[[], None]
    loop_logger: Callable[[str], Callable[[str], None]]
    tui_session: Callable[[pathlib.Path, bool], contextlib.AbstractContextManager[None]]
    build_approver: Callable[[pathlib.Path], operator_prompts.Approver]
    build_questioner: Callable[[pathlib.Path], operator_prompts.Questioner]
    make_steer_state: Callable[
        [event_log.EventSink, pathlib.Path, Callable[[], SessionFacts]], SteerHooks
    ]
    confirm_unconfined_autorun: Callable[[kinds.IsolationLevel, config_model.Config], bool]
    confirm_run_on_run_branch: Callable[[str], bool]
    prompt_detach_away_mode: Callable[[pathlib.Path, tuple[str, ...]], None]
    build_repl_hook: Callable[
        [pathlib.Path, budget.BudgetTracker, str, mcp_client.MCPManager | None],
        Callable[[int, str], kinds.AutoCommitDirective],
    ]
    save_ask_transcript: Callable[[layout.SessionLayout, str, str], None]
    build_parent_spawner: Callable[
        [
            config_model.Config,
            frozenset[str],
            pathlib.Path,
            pathlib.Path,
            str,
            str,
            str,
            float | None,
            bool,
            event_log.EventSink,
            relay.ChildWatch,
        ],
        children.GroupSpawner | None,
    ]
    agent6_exe: Callable[[], str]
    spawn_detached_resume: Callable[[pathlib.Path, str, Sequence[str]], str]
    worker_registered: Callable[[], None] = lambda: None
    leave_view: Callable[[str], None] = lambda _label: None
    mcp_servers: tuple[mcp_roster.EditorEntry, ...] = ()
    budget_settled: Callable[[budget.BudgetTracker], None] = lambda _budget: None

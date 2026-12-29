# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""Tool dispatch: validate each LLM tool call and execute it.

File reads and writes resolve through the workspace boundary: the repo root plus the operator's
extra grants and the per-repo memory dir. Commands run jailed, in the run's `JailSession` or a
per-command `run_in_jail`. The `run_commands` gate ("deny", "ask", "allow") is enforced here,
on the word `target_policy.resolve_run_commands` gives.
"""

from __future__ import annotations

import dataclasses
import itertools
import json
import os
import pathlib
import shlex
import threading
import time
import uuid
from collections.abc import Callable
from typing import Any

import pydantic

from agent6 import directive, errors, evidence, kinds, media, path_safety, paths
from agent6.config import model as config_model
from agent6.context import memory, skills
from agent6.graph import curator as graph_curator
from agent6.sessions import (
    event_log,
    ipc,
    ipc_approvals,
    ipc_steer,
    journal,
    journal_gates,
    journal_tools,
    shells,
)
from agent6.tools import (
    arguments,
    background,
    child_tools,
    command_tools,
    control_tools,
    dag_tools,
    fetch,
    fs_tools,
    mcp_catalog,
    mcp_client,
    mcp_rpc,
    mcp_search,
    operator_prompts,
    output_copies,
    result_format,
    results,
    schema,
    sessions,
    skill_folders,
    skill_tools,
    target_policy,
    tool_errors,
)
from agent6.tools import policy as tools_policy
from agent6.vcs.git import read as git_read
from agent6.vcs.git import status_read

# An MCP approval prompt carries the full arguments up to this bound, then a session-dir file.
_PAYLOAD_IDS = itertools.count(1)
_APPROVAL_PROMPT_MAX_CHARS = 4096


# Every tool that runs a command in the jail, governed by the one `run_commands` knob: the
# verify and metric commands are inferred from or run at the model's asking in the same sandbox.
_COMMAND_TOOLS = frozenset(
    {
        schema.RunCommandInput.TOOL_NAME,
        schema.RunVerifyInput.TOOL_NAME,
        schema.RunMetricInput.TOOL_NAME,
    }
)

# Why commands did not run, as the model reads it: one statement of state per cause.
_CONFIG_DENY = 'sandbox.run_commands = "deny"'
_DENY_ALL = 'the operator answered "deny all" for commands this session'
_AWAY_DENY = "the away mode denies commands"
_UNANSWERED = "nobody answered the approval within its time limit"

_BACKGROUND_TOOLS = frozenset(
    {schema.ReadBackgroundInput.TOOL_NAME, schema.StopBackgroundInput.TOOL_NAME}
)

# The tools that start and steer children: offered and refused on the same grounds.
_CHILD_TOOLS = frozenset({schema.ParallelInput.TOOL_NAME, schema.SteerChildInput.TOOL_NAME})


@dataclasses.dataclass(frozen=True, slots=True)
class ToolContext:
    """Run state and dispatcher gates for one built-in tool call."""

    workspace: path_safety.Workspace
    config: config_model.Config
    git_dirs: tuple[pathlib.Path, ...]
    extra_protect_paths: tuple[pathlib.Path, ...]
    resolved_skills: Callable[[], skills.ResolvedSkills]
    skill_reach: skill_folders.SessionReach | None
    curator: graph_curator.GraphCurator | None
    run_root_node_id: str | None
    children: child_tools.Children | None
    state_dir: pathlib.Path | None
    session_dir: pathlib.Path | None
    session_id: str
    execution_id: str
    findings: Callable[[], results.FindingsResult] | None
    prompts: operator_prompts.OperatorPrompts
    call_id: int | None
    metric: directive.MetricSpec | None
    shells: background.BackgroundShells | None
    get_background: Callable[[], background.BackgroundShells]
    background_wait_interrupted: Callable[[], bool]
    operator_wants_out_now: Callable[[], bool]
    command_pause: Callable[[], None]
    check_approval_stop: Callable[[str], None]
    emit: Callable[[journal.Event], None]
    approve_command: Callable[[str, tuple[str, ...]], None]
    policy_refusal: Callable[[str], str | None]
    jail_access: Callable[[str], command_tools.JailAccess]
    run_verify: Callable[[], results.ExecResult]
    mcp: mcp_search.State
    mcp_descriptors: Callable[[], mcp_search.Catalog]


_HANDLERS: dict[str, Callable[[ToolContext, dict[str, Any]], results.ToolResult]] = {
    schema.Agent6DocsInput.TOOL_NAME: fs_tools.agent6_docs,
    schema.ReadFileInput.TOOL_NAME: fs_tools.read_file,
    schema.ApplyEditInput.TOOL_NAME: fs_tools.apply_edit,
    schema.ApplyPatchInput.TOOL_NAME: fs_tools.apply_patch,
    schema.RunVerifyInput.TOOL_NAME: command_tools.run_verify_command,
    schema.RunCommandInput.TOOL_NAME: command_tools.run_command,
    schema.ReadSessionInput.TOOL_NAME: sessions.read_session,
    schema.FetchInput.TOOL_NAME: fetch.fetch,
    schema.MCPSearchInput.TOOL_NAME: mcp_search.mcp_tool_search,
    schema.ReadBackgroundInput.TOOL_NAME: command_tools.read_background,
    schema.StopBackgroundInput.TOOL_NAME: command_tools.stop_background,
    schema.RunMetricInput.TOOL_NAME: command_tools.run_metric_command,
    schema.FinishSessionInput.TOOL_NAME: control_tools.finish_session,
    schema.FinishPlanningInput.TOOL_NAME: control_tools.finish_planning,
    schema.AskUserInput.TOOL_NAME: control_tools.ask_user,
    schema.ListFindingsInput.TOOL_NAME: sessions.list_findings,
    schema.ParallelInput.TOOL_NAME: child_tools.parallel,
    schema.SteerChildInput.TOOL_NAME: child_tools.steer_child,
    schema.MergeChildInput.TOOL_NAME: child_tools.merge_child,
    schema.AnswerChildInput.TOOL_NAME: child_tools.answer_child,
    schema.DagAddTaskInput.TOOL_NAME: dag_tools.add_task,
    schema.DagUpdateTaskInput.TOOL_NAME: dag_tools.update_task,
    schema.DagListTasksInput.TOOL_NAME: dag_tools.list_tasks,
    schema.UseSkillInput.TOOL_NAME: skill_tools.use_skill,
}


class ToolDispatcher:
    """The tool dispatcher of one execution, or of a bare caller such as a reviewer.

    Args:
        root: The workspace root.
        config: The run's config.
        isolation: The resolved isolation level, read by the prompt builder too; None where
            no level was selected, which reads `sandbox.run_commands = "auto"` as "ask" and
            gives nothing that `full` alone gives.
        prompts: The operator gate; a bare dispatcher gets one over its own journal.
        events: The run's event sink; None emits nothing.
        curator: The task graph; None answers "no curator" from the DAG tools.
        run_root_node_id: The parent `add_task` falls back to.
        mcp_manager: The MCP servers; None routes no `mcp__` name.
        extra_protect_paths: Paths every jail re-binds read-only and the edit tools refuse,
            such as a running machine's own bundle; read by the prompt assembly too.
        mode: The mode whose tool surface the dispatcher enforces as its backstop.
        state_dir: The per-repo state dir, for the sessions roster and the memory grant.
        session_dir: The run's dir, for background commands, the file bridge and the
            effective command policy; None leaves them unwired.
        findings: The session's findings reader behind `list_findings`; None refuses the tool.
        command_access: The prepared command session this dispatcher owns; None runs no
            command.
        execution_id: The lifecycle's identity, or None to allocate one before setup.
    """

    def __init__(
        self,
        *,
        root: pathlib.Path,
        config: config_model.Config,
        isolation: kinds.IsolationLevel | None = None,
        prompts: operator_prompts.OperatorPrompts | None = None,
        events: event_log.EventSink | None = None,
        curator: graph_curator.GraphCurator | None = None,
        run_root_node_id: str | None = None,
        mcp_manager: mcp_client.MCPManager | None = None,
        extra_protect_paths: tuple[pathlib.Path, ...] = (),
        mode: kinds.SessionMode = "run",
        state_dir: pathlib.Path | None = None,
        session_dir: pathlib.Path | None = None,
        findings: Callable[[], results.FindingsResult] | None = None,
        command_access: command_tools.JailAccess | None = None,
        execution_id: str | None = None,
    ) -> None:
        self._root = root.resolve()
        self.verify_tree: Callable[[], str] = self._verification_tree
        self._execution_id = execution_id or uuid.uuid4().hex
        self.target_id: str | None = None
        self._closed = False
        self.last_verification: evidence.VerificationEvidence | None = None
        self.verify_withheld = False
        self.metric: directive.MetricSpec | None = None
        self._config = config
        # Memory files are read and edited with the ordinary tools, in-process only.
        mem = memory.memory_dir(state_dir) if state_dir is not None else None
        if mem is not None and config.harness.memory == "write":
            # The grant's target must exist: the model cannot mkdir outside the jail.
            paths.mkdir_for_real_user(mem)
        # Resolved once: the session's commands and the file tools hold the same directories.
        self._grants = (
            command_access.grants
            if command_access is not None
            else tools_policy.resolve_grants(config, self._root)
        )
        self._ws = tools_policy.workspace_for(
            config, self._root, memory_dir=mem, grants=self._grants
        )
        self.isolation: kinds.IsolationLevel | None = isolation
        self._mode: kinds.SessionMode = mode
        # A contract's list, the tools its parent handed down; None outside a contract.
        self.allowed_tools: tuple[str, ...] | None = None
        self._call_seq = itertools.count(1)
        self.extra_protect_paths = extra_protect_paths
        # Read once, as the commands' jail does: a command can rewrite a `.git` file below `full`.
        self._git_dirs = paths.git_dirs(paths.checkout_root(self._root))
        self._events = events
        self._prompts = prompts or operator_prompts.OperatorPrompts(
            journal=self._emit, session_dir=session_dir
        )
        # The call being dispatched, per thread: concurrent reviewers share one dispatcher.
        self._gating = threading.local()
        self._curator = curator
        # Read by the tool list: the DAG tools answer "no curator" for a run built without one.
        self.dag_available = curator is not None
        self._run_root_node_id = run_root_node_id
        self._mcp_manager = mcp_manager
        self._state_dir = state_dir
        self._findings = findings
        # Background commands live under the session dir so they die with the run.
        self._shells = (
            background.BackgroundShells(
                session_dir / shells.SHELLS_DIR, self._emit, execution=self.execution_id
            )
            if session_dir is not None
            else None
        )
        self._command_access = command_access
        self._session_dir = session_dir
        self._stop = ipc.StopReader(session_dir, self.execution_id)
        self.command_pause: Callable[[], None] = lambda: None
        # The loop installs the run's children here; None where no dispatch can happen.
        self.children: child_tools.Children | None = None
        # A child's launch file says that its parent's model answers its `ask_user` questions.
        self.parent_may_answer = False
        if (
            command_access is not None
            and command_access.session.startup_stderr
            and not command_tools.in_container(command_access.session.target)
        ):
            self._emit(journal.JailDegraded(detail=command_access.session.startup_stderr))
        # A bare dispatcher has no command preparation and discovers on first use.
        seed = command_access.resolved_skills if command_access is not None else None
        self._skills_cache = (
            skill_tools.configured_skills(config, seed) if seed is not None else None
        )
        self._record_target(self.execution_target)

    @property
    def execution_id(self) -> str:
        """The execution identity, assigned before setup can run."""
        return self._execution_id

    def stop(self) -> ipc.StopRequest | None:
        """Return the current execution's stop."""
        return self._stop()

    def _record_target(self, target: kinds.ExecutionTarget | None) -> None:
        """Assign a host evidence reference, not an inferred launcher instance."""
        self.target_id = None
        if target is not None:
            self.target_id = uuid.uuid4().hex
            stamp = evidence.target_record(self.target_id, self.execution_id, target)
            self._emit(journal.ExecutionTarget(**evidence.TARGET.dump_python(stamp, mode="json")))

    @property
    def session_id(self) -> str:
        """Return the run's session id, or an empty string for a bare dispatcher."""
        return self._session_dir.name if self._session_dir is not None else ""

    def set_run_root_node_id(self, node_id: str | None) -> None:
        """Set the parent `add_task` falls back to, once the harness has seeded the root task."""
        self._run_root_node_id = node_id

    def command_policy(self) -> str:
        """Return the run's command policy right now: "deny", "ask" or "allow".

        Re-read rather than cached: an operator who denies for the session mid-run withdraws
        the tools from the next turn.

        Returns:
            `[sandbox].run_commands` at this dispatcher's isolation, as
            `ipc_approvals.effective_run_commands` settles it for the session; without a session
            dir, the resolved word alone.
        """
        resolved = self._run_commands()
        if self._session_dir is None:
            return resolved
        return ipc_approvals.effective_run_commands(resolved, self._session_dir)

    def _run_commands(self) -> kinds.RunCommands:
        """Return `[sandbox].run_commands` with `auto` resolved at this dispatcher's isolation."""
        return target_policy.resolve_run_commands(self._config, self.isolation)

    def metric_configured(self) -> bool:
        """Return whether this session has an operator-set metric."""
        return self.metric is not None

    def tool_is_withheld(self, name: str, policy: str | None = None) -> bool:
        """Return whether the model is denied the tool, extras included.

        Args:
            name: The tool's name.
            policy: The command policy to judge by; None reads the live one.

        Returns:
            Whether a contract, the policy or a withheld gate denies it.
        """
        return self._policy_refusal(name, policy) is not None

    def _policy_refusal(self, name: str, policy: str | None = None) -> str | None:
        if self.allowed_tools is not None and name not in self.allowed_tools:
            return "not available in this conversation contract"
        if name in _BACKGROUND_TOOLS:
            if (
                name == schema.ReadBackgroundInput.TOOL_NAME
                and self._shells is not None
                and self._shells.has_commands
            ):
                return None
            refusal = self._policy_refusal(schema.RunCommandInput.TOOL_NAME, policy)
            return refusal if refusal and not self.background_children_available() else None
        if name == schema.RunVerifyInput.TOOL_NAME and self.verify_withheld:
            return "not available (verify gate withheld for the rest of the run after denial)"
        if name in _COMMAND_TOOLS and (policy or self.command_policy()) == "deny":
            return f"not available ({self._command_denial()})"
        return None

    def _command_denial(self) -> str:
        """Return what withholds commands: the setting, a "deny all" or the away mode."""
        if self._session_dir is None or self._run_commands() == "deny":
            return _CONFIG_DENY
        if (
            ipc_approvals.standing_answer(self._session_dir, ipc_approvals.COMMAND_SCOPE)
            == "session-deny"
        ):
            return _DENY_ALL
        return _AWAY_DENY

    @property
    def config(self) -> config_model.Config:
        """The run's config, as the tool list reads it."""
        return self._config

    def parallel_available(self) -> bool:
        """Return whether the model is offered the `parallel` tool: both gates open, run mode."""
        return self._mode == "run" and self._tool_refusal(schema.ParallelInput.TOOL_NAME) is None

    def background_children_available(self) -> bool:
        """Return whether this run can start a child or has one on its roster."""
        return self.parallel_available() or (
            self.children is not None and bool(self.children.roster())
        )

    def answer_child_available(self) -> bool:
        """Return whether this run's model answers the questions its children ask.

        Returns:
            True when `harness.parallel.parent_answers` is on and the model is offered the
            child tools.
        """
        return self._config.harness.parallel.parent_answers and self.parallel_available()

    def merge_child_available(self) -> bool:
        """Return whether this parent has child work awaiting an explicit merge."""
        return (
            self._mode == "run"
            and not os.environ.get("AGENT6_CHILD")
            and self._config.git.control == "agent6"
            and self.children is not None
            and any(child.mergeable for child in self.children.roster())
        )

    def _parallel_refusal(self) -> str | None:
        """Return why the tools that start and steer children are withheld.

        Returns:
            The knob, the depth or the missing dispatcher; None when they are offered.
        """
        if not self._config.harness.parallel.tool:
            return "not available (harness.parallel.tool is off)"
        if os.environ.get("AGENT6_CHILD"):
            return "not available inside a child (parallel dispatch is depth 1)"
        if self.children is None:
            return "not available (no child dispatcher in this front-end)"
        return None

    def _answer_child_refusal(self) -> str | None:
        """Return why `answer_child` is withheld: a withheld child tool first, then the key."""
        if why := self._parallel_refusal():
            return why
        if not self._config.harness.parallel.parent_answers:
            return "not available (harness.parallel.parent_answers is off)"
        return None

    def _tool_refusal(self, name: str, policy: str | None = None) -> str | None:
        """Return why a built-in tool is withheld right now, or None when it is offered."""
        if name == schema.MergeChildInput.TOOL_NAME and not self.merge_child_available():
            return "not available (requires unmerged child work and git.control = agent6)"
        if name in _CHILD_TOOLS and (why := self._parallel_refusal()):
            return why
        if name == schema.AnswerChildInput.TOOL_NAME and (why := self._answer_child_refusal()):
            return why
        if why := self._policy_refusal(name, policy):
            return why
        if name == schema.FetchInput.TOOL_NAME and (
            why := target_policy.fetch_refusal(self._config, self.isolation)
        ):
            return why
        return None

    def available_tool_names(self, policy: str | None = None) -> tuple[str, ...]:
        """Return the base tools on offer right now and the admitted MCP tools, sorted.

        Args:
            policy: The command policy to judge by; None reads the live one.

        Returns:
            The tools' names.
        """
        names = [
            cls.TOOL_NAME
            for cls in schema.ALL_TOOLS
            if self._tool_refusal(cls.TOOL_NAME, policy) is None
        ]
        # A gateless run hides run_verify_command rather than offer a tool that would error.
        if not self._config.harness.verify.argv:
            names = [n for n in names if n != schema.RunVerifyInput.TOOL_NAME]
        names.extend(d.qualified_name for d in self.mcp_descriptors().values())
        return tuple(sorted(names))

    def mcp_denied(self, server: str) -> bool:
        """Return whether the operator answered "deny all" for the server this session.

        Read at both gates: the tool list drops the server, and the call gate refuses it, since
        the model still has the previous turn's list in context.

        Args:
            server: The server's name in this execution.

        Returns:
            Whether its session deny marker is set; False when no session dir is wired.
        """
        if self._session_dir is None or self._mcp_manager is None:
            return False
        spec = self._mcp_manager.server_spec(server)
        return (
            spec is not None
            and ipc_approvals.standing_answer(self._session_dir, spec.scope) == "session-deny"
        )

    def mcp_descriptors(self, mode: kinds.SessionMode | None = None) -> mcp_search.Catalog:
        """Return the MCP tools by identity, narrowed by the requested mode and any denials."""
        manager = self._mcp_manager
        if manager is None or self.allowed_tools is not None:
            return {}
        access = kinds.session_kind(self._mode).mcp, kinds.session_kind(mode or self._mode).mcp
        if "off" in access:
            return {}
        return {
            mcp_search.Identity(
                origin=spec.origin, server_name=d.server_name, tool_name=d.tool_name
            ): d
            for d in manager.descriptors()
            if (spec := manager.server_spec(d.server_name)) is not None
            and (spec.origin == "config" or access == ("all", "all"))
            and not self.mcp_denied(d.server_name)
        }

    def dispatch(
        self,
        name: str,
        raw_input: dict[str, Any],
        *,
        origin: kinds.ToolCallOrigin | None = None,
        media_budget: media.AttachmentBudget | None = None,
        mcp: mcp_search.State | None = None,
    ) -> results.ToolResult:
        """Execute one tool call, journaling a `tool.call` and `tool.result` pair around it.

        The pair is emitted here, before any guard and outside the model's reach, so a
        rejected call still produces its result and a prompt injection cannot fake success.

        Args:
            name: The tool's name.
            raw_input: The model's arguments.
            origin: The model call and tool-use block the call answers; None for a call the
                harness makes itself.
            media_budget: The turn allowance shared by MCP tools and file reads.
            mcp: The conversation's loads and offer, which takes what this call loads; None
                offers no MCP tool.

        Returns:
            The typed result; the caller serializes it at the wire boundary.

        Raises:
            ToolError: The call was refused, its arguments invalid, or the handler failed.
            ToolInternalError: An exception other than a tool error escaped the handler.
            OperatorCommandUnexecutableError: An operator verify or metric command cannot run in
                the jail; the loop aborts rather than surface it to the model.
        """
        # The preview keeps up to 2,000 characters of the finish tools' `summary`.
        max_chars = 2000 if name in ("finish_session", "finish_planning") else 200
        preview = result_format.truncate_args(raw_input, max_value_chars=max_chars)
        # Concurrent reviewers interleave events, and name-based pairing cross-stamps calls.
        cid = next(self._call_seq)
        identity: dict[str, Any] = {
            **(origin.event_fields() if origin is not None else {}),
            "call_id": cid,
            "execution_id": self.execution_id,
        }
        self._emit(journal_tools.ToolCall(name=name, args_preview=preview, **identity))
        outer = self._gating_call_id()
        self._gating.call_id = cid
        self._gating.origin = origin
        mcp = mcp or mcp_search.State()
        try:
            result = self._dispatch_inner(name, raw_input, media_budget, mcp)
        except tool_errors.ToolError as exc:
            if isinstance(exc, tool_errors.ApprovalStoppedError):
                identity["stopped_by_operator"] = True
            self._emit(journal_tools.ToolResult(name=name, ok=False, summary=str(exc), **identity))
            raise
        except path_safety.ContainmentError as exc:
            # The boundary's refusal reaches the model as the tool's.
            self._emit(journal_tools.ToolResult(name=name, ok=False, summary=str(exc), **identity))
            raise tool_errors.ToolError(str(exc)) from exc
        except tool_errors.OperatorCommandUnexecutableError as exc:
            self._emit(journal_tools.ToolResult(name=name, ok=False, summary=str(exc), **identity))
            raise
        except pydantic.ValidationError as exc:
            message = arguments.invalid_arguments(exc)
            self._emit(journal_tools.ToolResult(name=name, ok=False, summary=message, **identity))
            raise tool_errors.ToolError(message) from exc
        except Exception as exc:
            self._emit(journal_tools.ToolResult(name=name, ok=False, summary=str(exc), **identity))
            raise tool_errors.ToolInternalError(f"failed: {exc}") from exc
        finally:
            self._gating.call_id = outer
        objects_dir = self._session_dir / "objects" if self._session_dir is not None else None
        self._emit(
            journal_tools.ToolResult(
                name=name,
                ok=True,
                summary=result.summary(),
                **identity,
                **result_format.tool_result_fields(name, result, objects_dir),
            )
        )
        mcp.record(name, result)
        return result

    def _dispatch_inner(
        self,
        name: str,
        raw_input: dict[str, Any],
        media_budget: media.AttachmentBudget | None,
        state: mcp_search.State,
    ) -> results.ToolResult:
        """Resolve and execute a tool; `dispatch` owns the events around it.

        Args:
            name: The tool's name; an `mcp__` name routes to its MCP server.
            raw_input: The model's arguments.
            media_budget: The turn allowance for MCP images.
            state: The conversation's MCP loads and offer.

        Returns:
            The handler's result.

        Raises:
            ToolError: The tool is unknown, withheld, outside the mode's surface, or failed.
        """
        mcp = name.startswith(mcp_catalog.MCP_TOOL_PREFIX)
        if self.allowed_tools is not None and (mcp or name not in self.allowed_tools):
            raise tool_errors.ToolError("not available in this conversation contract")
        if mcp:
            if kinds.session_kind(self._mode).mcp == "off":
                raise tool_errors.ToolError(f"not available in {self._mode} mode")
            if self._mcp_manager is None:
                raise tool_errors.ToolError("MCP is not configured")
            self._approve_mcp_call(name, raw_input, state)
            try:
                images = mcp_rpc.Images(name, media_budget or media.AttachmentBudget())
                payload = self._mcp_manager.call(name, raw_input, images=images)
                return results.RawResult(payload, tuple(images.accepted), images.summary)
            except mcp_rpc.MCPError as exc:
                raise tool_errors.ToolError(str(exc)) from exc
        if name not in _HANDLERS:
            raise tool_errors.ToolError(f"Unknown tool: {name}")
        if name == schema.RunVerifyInput.TOOL_NAME and self.tool_is_withheld(name):
            return self.run_verify()  # records the denied attempt as evidence, then refuses
        if (refusal := self._tool_refusal(name)) is not None:
            raise tool_errors.ToolError(refusal)
        if name not in schema.mode_tools(self._mode).permitted:
            # The backstop: a hallucinated name must not mutate the repo from a read-only mode.
            raise tool_errors.ToolError(f"not available in {self._mode} mode")
        return self._run_handler(name, raw_input, state)

    def tool_context(self, mcp: mcp_search.State | None = None) -> ToolContext:
        """Bind a tool call to the current run state.

        Args:
            mcp: The conversation's loads and offer; None offers no MCP tool.

        Returns:
            The handler's context. Skill lookups stay lazy.
        """
        access = self._command_access
        return ToolContext(
            workspace=self._ws,
            config=self._config,
            git_dirs=self._git_dirs,
            extra_protect_paths=self.extra_protect_paths,
            resolved_skills=self.resolved_skills,
            skill_reach=access.skill_reach if access is not None else None,
            curator=self._curator,
            run_root_node_id=self._run_root_node_id,
            children=self.children,
            state_dir=self._state_dir,
            session_dir=self._session_dir,
            session_id=self.session_id,
            execution_id=self.execution_id,
            findings=self._findings,
            prompts=self._prompts,
            call_id=self._gating_call_id(),
            metric=self.metric,
            shells=self._shells,
            get_background=self._background,
            background_wait_interrupted=self._background_wait_interrupted,
            operator_wants_out_now=self._operator_wants_out_now,
            command_pause=self.command_pause,
            check_approval_stop=self._check_approval_stop,
            emit=self._emit,
            approve_command=self._approve_command,
            policy_refusal=self._policy_refusal,
            jail_access=self._jail_access,
            run_verify=self.run_verify,
            mcp=mcp or mcp_search.State(),
            mcp_descriptors=self.mcp_descriptors,
        )

    def _run_handler(
        self, name: str, raw_input: dict[str, Any], state: mcp_search.State
    ) -> results.ToolResult:
        """Execute the handler, retrying once with stringified JSON arguments coerced.

        Args:
            name: The built-in tool's name, a key of `_HANDLERS`.
            raw_input: The model's arguments, or `{"_raw_arguments": text}` when the provider
                could not parse them as a JSON object.
            state: The conversation's MCP loads and offer.

        Returns:
            The handler's result.

        Raises:
            ToolError: The provider could not parse the arguments as JSON.
            ValidationError: The arguments do not fit the schema, after the coercion too.
        """
        # The provider left the `_raw_arguments` sentinel; a schema error about it would misdirect.
        if set(raw_input) == {"_raw_arguments"}:
            raw = raw_input.get("_raw_arguments")
            raw_len = len(raw) if isinstance(raw, str) else 0
            if raw_len > 20_000:
                # The arguments ran away to the output-token ceiling; "resend" would repeat that.
                raise tool_errors.ToolError(
                    "the arguments were cut off mid-generation"
                    f" ({raw_len // 1000} KB, truncated before the JSON closed)."
                    " Do NOT resend the same call. Emit a much smaller call:"
                    " short literal values only (keep any pattern or argument"
                    " under a couple hundred characters), and split broad work"
                    " into several small calls."
                )
            raise tool_errors.ToolError(
                "the arguments were not a JSON object. Resend the call with a"
                " single valid JSON object of arguments."
            )
        handler = _HANDLERS[name]
        ctx = self.tool_context(state)
        try:
            return handler(ctx, raw_input)
        except pydantic.ValidationError as exc:
            coerced = arguments.coerce_stringified_args(raw_input, exc)
            if coerced is None:
                raise
            try:
                return handler(ctx, coerced)
            except pydantic.ValidationError:
                # The coercion guessed wrong; the original error is the honest one.
                raise exc from None

    def _emit(self, event: journal.Event) -> None:
        """Write one record to the sink, when there is one."""
        if self._events is not None:
            self._events.emit(event)

    def _gating_call_id(self) -> int | None:
        """Return the call this thread is dispatching, or None outside a dispatch."""
        return getattr(self._gating, "call_id", None)

    def running_commands(self) -> int:
        """Return the number of running background commands in this execution."""
        return self._shells.running() if self._shells is not None else 0

    def take_command_ends(self) -> tuple[journal_tools.CommandEnded, ...]:
        """Return the ends to report at this model call."""
        return self._shells.take_ends() if self._shells is not None else ()

    def stop_requested_commands(self) -> tuple[background.ShellView, ...]:
        """Apply operator stops of commands on the loop thread; a child's stays for its parent.

        Returns:
            Confirmed and failed stops, in roster order.
        """
        if self._session_dir is None:
            return ()
        requested = ipc.read_background_stops(self._session_dir)
        pending = [item for item in requested if shells.seq_of(item)]
        if not pending:
            return ()
        outcomes: list[background.ShellView] = []
        if self._shells is not None:
            for command in self._shells.roster():
                if command.id not in pending or not command.running:
                    continue
                outcome = self._shells.stop(command.id)
                if outcome.state in ("stopped", "stop failed"):
                    outcomes.append(outcome)
        for shell_id in pending:
            ipc.discard_background_stop(self._session_dir, shell_id)
        return tuple(outcomes)

    def settle_background(self) -> None:
        """Write down the ending of any background command that has finished.

        Called at the turn boundary: only an observed exit reaches disk.
        """
        if self._shells is not None:
            self._shells.settle()

    def close(self) -> None:
        """Stop owned jobs and record settlement separately from environment lifecycle.

        A persistence failure retains capture and resources for a later close attempt.

        Raises:
            BackgroundError: Background output could not be persisted; close can retry it.
            OSError: Resource cleanup failed.
        """
        if self._closed:
            return
        error = "job settlement not confirmed"
        try:
            if self._shells is not None:
                self._shells.stop_all()
            error = self._command_access.close() if self._command_access is not None else ""
            self._closed = True
        except (background.BackgroundError, OSError) as exc:
            error = f"job settlement not confirmed: {exc}"
            raise
        finally:
            if error:
                self._emit(journal.JailDegraded(detail=error))
            if self.target_id is not None:
                reason = error
                self._emit(
                    journal.ExecutionJobs(
                        execution_id=self.execution_id,
                        target_id=self.target_id,
                        outcome="unknown" if reason else "settled",
                        reason=reason,
                    )
                )
                environment = (
                    self._command_access.settle_environment()
                    if self._command_access is not None
                    else kinds.EnvironmentOutcome(
                        "not_applicable", "Local host lifecycle is not managed by agent6."
                    )
                )
                self._emit(
                    journal.ExecutionEnvironment(
                        execution_id=self.execution_id,
                        target_id=self.target_id,
                        outcome=environment.outcome,
                        reason=environment.reason,
                    )
                )
            if self._session_dir is not None:
                ipc.drop_background_stops(self._session_dir)

    def adopt_verify_command(self, argv: tuple[str, ...]) -> bool:
        """Adopt a verify command mid-run, once a gateless run's tree has materialized.

        The same trust as preflight's injection: derived from the repo's own AGENTS.md fence or
        project signals, never persisted.

        Args:
            argv: The command.

        Returns:
            Whether it was adopted; False when commands are withheld or the target cannot
            resolve a bare argv[0], since a gate it cannot run would abort the run.
        """
        if self.command_policy() == "deny":
            return False
        if not self.executable_available(argv[0]):
            return False
        self._config = self._config.with_verify_command(argv)
        return True

    def drop_verify_command(self) -> None:
        """Drop the verify command: the gate proved unrunnable, so the run is gateless again."""
        self._config = self._config.with_verify_command(())

    def _check_mcp_offer(self, server: str, name: str, state: mcp_search.State) -> None:
        """Match the server's current tool to the identity the model saw.

        Args:
            server: The server named by the call.
            name: The qualified name the model called.
            state: The conversation's MCP loads and offer.

        Raises:
            ToolError: The server was denied, the name disappeared or the offer does not match.
        """
        if self.mcp_denied(server):
            raise tool_errors.ToolError(f"not available ({server!r} was denied for this session)")
        live = self.mcp_descriptors()
        if not any(d.qualified_name == name for d in live.values()):
            raise tool_errors.ToolError(f"server {server!r} did not advertise {name!r}")
        if state.offer.definitions.get(name) not in live:
            if name in state.offer.definitions:
                raise tool_errors.ToolError(
                    f"not available ({name} now refers to a different tool)"
                )
            reason = f"not available ({name} was not offered in this request)"
            if state.offer.searchable.get(name) in live:
                reason += (
                    f"; {schema.MCPSearchInput.TOOL_NAME} with this exact name loads it"
                    " for the next request"
                )
            raise tool_errors.ToolError(reason)

    def _approve_mcp_call(
        self, name: str, raw_input: dict[str, Any], state: mcp_search.State
    ) -> None:
        """Gate one MCP tool call on its server's `approve`.

        A server's tools are asked about like a command, on their own scope: "allow all" for one
        server grants that server alone. The prompt holds the arguments whole. In a run, past
        `_APPROVAL_PROMPT_MAX_CHARS`, it shows their start and names the session-dir file that holds
        them all: a clipped argument is consent to an operation the operator never saw.

        Args:
            name: The `mcp__<server>__<tool>` name the model called.
            raw_input: The model's arguments.
            state: The conversation's MCP loads and offer.

        Raises:
            ToolError: The server did not start (the scope becomes a filename, and the LLM
                chooses tool names), the server did not advertise the tool, or consent was denied
                for the session.
            ToolDeniedError: The operator did not approve.
            ApprovalStoppedError: A stop ended the approval.
        """
        server = mcp_catalog.server_of(name)
        spec = self._mcp_manager.server_spec(server) if self._mcp_manager else None
        if spec is None:
            raise tool_errors.ToolError(f"unknown MCP server in {name!r}")
        guarded = kinds.session_kind(self._mode).mcp == "guarded"
        if guarded and spec.origin == "editor":
            raise tool_errors.ToolError(f"not available in {self._mode} mode")
        self._check_mcp_offer(server, name, state)
        if spec.approve == "allow":
            return
        args = json.dumps(raw_input, ensure_ascii=False, sort_keys=True)
        if len(args) > _APPROVAL_PROMPT_MAX_CHARS and self._session_dir is not None:
            # A wall of text is as unread as a clip: the complete payload goes to a file a jailed
            # command cannot reach, one per prompt since reviewers share a dispatcher.
            full = self._session_dir / f"approval_payload-{next(_PAYLOAD_IDS)}.json"
            full.write_text(args, encoding="utf-8")
            args = (
                f"{args[:_APPROVAL_PROMPT_MAX_CHARS]}"
                f" ...[{len(args)} chars total; full payload: {full}]"
            )
        answer = self._prompts.approve(
            f"Allow {name}: {args}",
            scope=spec.scope,
            call_id=self._gating_call_id(),
        )
        if answer.approved:
            self._check_approval_stop(name)
            self._check_mcp_offer(server, name, state)
            return
        if answer.stopped:
            raise tool_errors.ApprovalStoppedError(name)
        if answer.standing or answer.source == "session":
            raise tool_errors.ToolDeniedError(
                f'{name} not approved: the operator answered "deny all" for server'
                f" {server!r} this session"
            )
        if guarded or spec.origin == "editor":
            raise tool_errors.ToolDeniedError(f"{name} not approved")
        raise tool_errors.ToolDeniedError(
            f"{name} not approved (set [mcp.servers.{server}].approve = 'allow' to stop asking)"
        )

    @property
    def operator_wait_s(self) -> float:
        """Seconds this execution's prompts spent blocked on the operator."""
        return self._prompts.waited_s

    def _check_approval_stop(self, name: str) -> None:
        """Refuse an approved tool when the operator also asked for an immediate stop.

        Args:
            name: The tool awaiting approval.

        Raises:
            ApprovalStoppedError: A stop arrived while the prompt was open.
        """
        if self._operator_wants_out_now():
            raise tool_errors.ApprovalStoppedError(name)

    def _not_approved(
        self, name: str, answer: operator_prompts.ApprovalAnswer
    ) -> tool_errors.ToolDeniedError:
        """Return the refusal for an unapproved command, naming who or what denied it.

        Args:
            name: What the refusal calls the command, such as `run_command`.
            answer: The gate's answer.

        Returns:
            The error to raise.
        """
        if answer.stopped:
            return tool_errors.ApprovalStoppedError(name)
        causes = {
            "session": _DENY_ALL,
            "away-deny": _AWAY_DENY,
            "timeout": _UNANSWERED,
            "headless": "nobody can answer its approval",
        }
        cause = _DENY_ALL if answer.standing else causes.get(answer.source, "it was answered no")
        return tool_errors.ToolDeniedError(f"{name} not approved: {cause}")

    def run_verify(self, extra_argv: tuple[str, ...] = ()) -> results.ExecResult:
        """Run the gate; the model's `run_verify_command` and the harness share this path.

        Args:
            extra_argv: Appended to the configured command (the harness's scoped fallback
                passes the selected test paths).

        Returns:
            The outcome, its `command` naming the argv that ran so the worker can tell which
            gate judged it.

        Raises:
            KeyboardInterrupt: The command was interrupted.
            ToolError: No command is configured or the jail is unavailable.
            ToolDeniedError: The operator did not approve.
            OperatorCommandUnexecutableError: The command cannot run in the jail.
        """
        argv = self._config.harness.verify.argv + extra_argv
        timeout_s = self._config.harness.verify.timeout_s
        record = evidence.VerificationEvidence(
            verify_id=uuid.uuid4().hex,
            execution_id=self.execution_id,
            target_id=self.target_id,
            command=argv,
            tree_before=self.verify_tree() or None,
            tree_after=None,
            scoped=bool(extra_argv),
            selected_paths=extra_argv,
            outcome="unavailable",
            exit_code=None,
            duration_s=0.0,
            timeout_s=timeout_s,
            stdout_tail="",
            stderr_tail="",
            stdout_truncated=False,
            stderr_truncated=False,
        )
        self._emit(
            journal_gates.VerifyStart(
                approval_required=self.command_policy() == "ask",
                call_id=self._gating_call_id(),
                verify_id=record.verify_id,
                execution_id=record.execution_id,
                target_id=record.target_id,
                tree_before=record.tree_before,
                command=list(argv),
                scoped=record.scoped,
                selected_paths=list(extra_argv),
                timeout_s=timeout_s,
            )
        )
        started = time.monotonic()
        try:
            if refusal := self._tool_refusal(schema.RunVerifyInput.TOOL_NAME):
                raise tool_errors.ToolDeniedError(refusal)
            if not self._config.harness.verify.argv:
                raise tool_errors.ToolError("no verify command configured")
            self._approve_command("run_verify_command", argv)
            access = self._jail_access("verify_command")
            record = dataclasses.replace(record, target_id=self.target_id)
            res = command_tools.run_argv_in_jail(
                argv,
                label="verify_command",
                timeout_s=timeout_s,
                access=access,
            )
        except (tool_errors.ToolError, KeyboardInterrupt) as exc:
            outcome = "interrupted" if isinstance(exc, KeyboardInterrupt) else "unavailable"
            refused = isinstance(exc, tool_errors.ToolDeniedError)
            if refused:
                self.verify_withheld = True
                stopped = isinstance(exc, tool_errors.ApprovalStoppedError)
                outcome = "interrupted" if stopped else "denied"
            record = dataclasses.replace(
                record,
                outcome=outcome,
                tree_after=self.verify_tree() or None,
                duration_s=time.monotonic() - started,
                reason=str(exc)[:2000] + (" (truncated)" if len(str(exc)) > 2000 else ""),
                stdout_truncated=False if refused else None,
                stderr_truncated=False if refused else None,
            )
            self.last_verification = record
            self._emit(journal_gates.VerifyEnd(**dataclasses.asdict(record)))
            raise
        outcome = "passed" if res.returncode == 0 else "failed"
        if res.exec_failed:
            outcome = "unavailable"
        elif res.stopped_by_operator or res.returncode is None or res.returncode < 0:
            outcome = "interrupted"
        elif res.timed_out:
            outcome = "timed_out"
        record = dataclasses.replace(
            record,
            outcome=outcome,
            tree_after=self.verify_tree() or None,
            exit_code=res.returncode,
            duration_s=res.duration_s,
            stdout_tail=res.stdout[-2000:],
            stderr_tail="" if res.exec_failed else res.stderr[-2000:],
            reason=res.stderr if res.exec_failed else "",
            stdout_truncated=result_format.tail_truncated(res.stdout, res.stdout_truncated),
            stderr_truncated=(
                False
                if res.exec_failed
                else result_format.tail_truncated(res.stderr, res.stderr_truncated)
            ),
        )
        self.last_verification = record
        res = dataclasses.replace(res, command=argv, verification=record)
        self._emit(journal_gates.VerifyEnd(**dataclasses.asdict(record)))
        if res.exec_failed:
            raise tool_errors.OperatorCommandUnexecutableError(
                f"verify_command {list(argv)} could not be executed in the sandbox: "
                f"{res.stderr}{command_tools.search_path_note(access)}"
            )
        return res

    def _verification_tree(self) -> str:
        """Return a bare dispatcher's content identity; a harness supplies its chain reader.

        Returns:
            The worktree's tree, hidden paths left out so no blob of theirs enters the object
            store; "" when git cannot say.
        """
        try:
            return git_read.worktree_tree(
                self._root,
                status_read.head_commit(self._root)[0] or None,
                status_read.hidden_in_repo(self._root, self._config.sandbox.hide_paths),
            )
        except (errors.GitError, OSError):
            return ""

    def run_setup(self, argv: tuple[str, ...]) -> kinds.CommandResult:
        """Run a worktree's setup command under the policy a run command gets.

        Args:
            argv: The setup command.

        Returns:
            The unclipped outcome, its `argv` naming the command that ran.

        Raises:
            ToolDeniedError: The operator did not approve.
            ToolError: The jail is unavailable.
        """
        self._approve_command("setup_command", argv)
        res, _timeout = command_tools.run_argv_raw(
            argv,
            label="setup_command",
            access=self._jail_access("setup_command"),
        )
        self._emit(
            journal.WorktreeSetup(
                execution_id=self.execution_id,
                target_id=self.target_id,
                **kinds.worktree_setup_fields(res),
            )
        )
        return res

    def _approve_command(self, name: str, argv: tuple[str, ...]) -> None:
        """Gate a command on the run's policy.

        Where `sandbox.run_commands` resolves to `ask` every command goes through the gate, so
        the journal records each verdict, the ones a standing "allow all" gives included.

        Args:
            name: What the prompt and the refusal call the command, such as `run_command`.
            argv: The command.

        Raises:
            ToolDeniedError: The policy is "ask" and the operator did not approve.
        """
        if self._run_commands() != "ask":
            return
        answer = self._prompts.approve(
            f"Allow {name}: {shlex.join(argv)}",
            scope=ipc_approvals.COMMAND_SCOPE,
            call_id=self._gating_call_id(),
        )
        if not answer.approved:
            raise self._not_approved(name, answer)
        self._check_approval_stop(name)

    def _background_wait_interrupted(self) -> bool:
        """Return whether a pending stop or steer, or a child's question, ends a background wait.

        A background wait loses no partial work; the loop reads the request at its boundary,
        where it also tells the model of the question.

        Returns:
            True for a pending stop, steer or abort, and for a question a child asked that no
            notice has told this run's model of.
        """
        return (
            self.stop() is not None
            or (
                self._session_dir is not None
                and (
                    ipc_steer.steer_request_pending(self._session_dir)
                    or bool(ipc.read_background_stops(self._session_dir))
                )
            )
            or (self.children is not None and self.children.asked())
        )

    def _operator_wants_out_now(self) -> bool:
        """Return whether a stop cuts the current command short."""
        return bool((stop := self.stop()) and stop.now)

    def _background(self) -> background.BackgroundShells:
        """Return the background roster.

        Returns:
            The roster.

        Raises:
            ToolError: No session directory was wired.
        """
        if self._shells is None:
            raise tool_errors.ToolError(
                "background commands need a session directory; none was wired"
            )
        return self._shells

    def resolved_skills(self) -> skills.ResolvedSkills:
        """Return the operator's skills, resolved once per dispatcher.

        The same source as the system prompt's index: `[skills].extra_dirs`, then the installed
        dir under the user data dir.

        Returns:
            The skills; empty when `[skills].enabled` is false.
        """
        if self._skills_cache is None:
            self._skills_cache = skill_tools.configured_skills(self._config)
        return self._skills_cache

    def skills_available(self) -> bool:
        """Return whether at least one enabled or always skill exists."""
        resolved = self.resolved_skills()
        return bool(resolved.enabled or resolved.always)

    def _jail_access(self, label: str) -> command_tools.JailAccess:
        """Return the prepared command session, the one transport every command uses.

        Args:
            label: The command's name, for the refusal.

        Returns:
            The command policy and its prepared session.

        Raises:
            ToolError: This dispatcher has no prepared session (a run, a machine state and
                `agent6 mcp serve` prepare one before dispatch exists).
        """
        if self._command_access is None:
            raise tool_errors.ToolError(
                f"{label}: this dispatcher has no prepared command session; commands run in a"
                " run, a machine state or `agent6 mcp serve`"
            )
        return self._command_access

    @property
    def execution_target(self) -> kinds.ExecutionTarget | None:
        """Return the prepared session's target; None for a dispatcher without one."""
        access = self._command_access
        return access.session.target if access is not None else None

    def commands_read(self, folder: pathlib.Path) -> bool:
        """Return whether the session's commands can read a host folder at its own path.

        Args:
            folder: The folder.

        Returns:
            `policy.commands_read` of the prepared session's policy; True without a session.
        """
        access = self._command_access
        return access is None or tools_policy.commands_read(access.policy, folder)

    @property
    def output_copier(self) -> output_copies.OutputCopier | None:
        """Return the writer of copies the prepared session's commands read; None without one."""
        access = self._command_access
        return access.output_copier if access is not None else None

    def executable_available(self, executable: str) -> bool:
        """Return whether the prepared session finds the executable; False without a session."""
        access = self._command_access
        return access is not None and access.session.executable_available(executable)

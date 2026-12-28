# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""Hold the internal value types: frozen dataclasses agent6 constructs itself.

The pydantic models sit at the trust boundaries instead: `config.model`,
`tools.schema`, `machine.schema`.
"""

from __future__ import annotations

import dataclasses
import hashlib
import pathlib
import uuid
from collections.abc import Mapping
from typing import Any, Literal

from agent6 import review_records

# The gate's word at the end: `failed` is an observed red, `unverified` a tree no verdict covers.
Verification = Literal["passed", "failed", "unverified", "not_applicable"]

TernaryMode = Literal["deny", "ask", "allow"]
ColdStart = Literal["resend", "drop", "summarize", "truncate"]
# `none` runs commands as plain subprocesses: a host with no confinement, or an operator opt-out.
IsolationLevel = Literal["full", "partial", "none"]
NetworkMode = Literal["host", "session", "listed", "none"]
# `sandbox.run_commands` as a run resolves it: `auto` is one of the first two.
RunCommands = Literal["allow", "ask", "deny"]
# The roles every config has; `ModelsConfig.roles` adds the operator's own.
BuiltinRole = Literal["default", "helper", "planner", "reviewer", "worker"]
BUILTIN_ROLES: tuple[BuiltinRole, ...] = ("default", "helper", "planner", "reviewer", "worker")
# The provider's reasoning setting; its meaning depends on the backend.
EffortLevel = Literal["off", "low", "medium", "high", "xhigh", "max"]
# A written effort: a level, or `auto` for the level each backend works out for the model.
EffortSetting = Literal["auto", "off", "low", "medium", "high", "xhigh", "max"]
# What can be picked for a session: a written effort, or `inherit` for its role's in the config.
EffortPick = Literal["inherit", "auto", "off", "low", "medium", "high", "xhigh", "max"]
# When the harness runs the verify gate itself.
VerifyWhen = Literal["finish", "turn", "never"]
# The API's own words, sent, logged and priced as written.
ServiceTier = Literal["default", "flex", "priority", "auto"]
# Per backend, the request paths each agent6 setting writes. A provider's `extra_body` that
# names one of a setting's paths takes that setting over for the provider's calls.
SETTING_WIRE_PATHS: dict[str, dict[str, tuple[str, ...]]] = {
    "anthropic": {
        "effort": ("output_config.effort", "thinking.budget_tokens", "thinking.type"),
        "output_cap": ("max_tokens",),
        "temperature": ("temperature",),
    },
    "chatgpt": {"effort": ("reasoning.effort",)},
    "openai": {
        "effort": (
            "reasoning.effort",
            "reasoning.enabled",
            "reasoning.max_tokens",
            "reasoning_effort",
        ),
        "output_cap": ("max_completion_tokens", "max_tokens"),
        "temperature": ("temperature",),
    },
    "responses": {
        "effort": ("reasoning.effort",),
        "output_cap": ("max_output_tokens",),
        "temperature": ("temperature",),
    },
}
# The request paths whose value is an effort word, which every surface may print.
EFFORT_WORD_PATHS = frozenset({"output_config.effort", "reasoning.effort", "reasoning_effort"})
# Per backend, the request keys agent6 owns: a provider's `extra_body` naming one does not load.
# Another value there would change the model's tools, the response shape the parser reads,
# or what the endpoint keeps.
_RESPONSES_OWNED = frozenset(
    {
        "background",
        "conversation",
        "include",
        "input",
        "instructions",
        "model",
        "parallel_tool_calls",
        "previous_response_id",
        "response_format",
        "store",
        "stream",
        "text",
        "tool_choice",
        "tools",
    }
)
EXTRA_BODY_OWNED: dict[str, frozenset[str]] = {
    "anthropic": frozenset(
        {"anthropic_version", "messages", "model", "stream", "system", "tool_choice", "tools"}
    ),
    "chatgpt": _RESPONSES_OWNED | {"max_output_tokens", "prompt_cache_key"},
    "openai": frozenset(
        {
            "messages",
            "model",
            "n",
            "response_format",
            "stream",
            "stream_options",
            "tool_choice",
            "tools",
        }
    ),
    "responses": _RESPONSES_OWNED,
}
# The modes `agent6 resume` accepts; `session_kind` answers the wider "is this a known mode".
ResumableMode = Literal["run", "plan", "ask"]
# The modes `run_task` starts and the Harness drives; `machine` is driven by the machine agent.
LoopMode = Literal["run", "plan", "ask", "read_only", "reviewer"]
# Every session mode, the tool surface's vocabulary.
SessionMode = Literal["run", "plan", "ask", "machine", "read_only", "reviewer"]
# What the REPL's after-commit hook tells the loop to do next; `exit` stops with no prompt.
AutoCommitDirective = Literal["continue", "stop", "undo", "exit"]
# What set the compaction limits: the config, the model's context window or the fixed values.
LimitsFrom = Literal["configured", "window", "default"]
# What gave a model's context window: its provider's list, the bundled table or the price list.
WindowSource = Literal["listing", "bundled", "price_list"]
# What cut a model's reply off before the model ended it.
ReplyCut = Literal["context_window", "output_cap"]
REPLY_CUT_WORDS: dict[ReplyCut, str] = {
    "context_window": "ended at the end of the context window",
    "output_cap": "ended on the output cap",
}


class MediaAttachmentError(ValueError):
    """A media attachment has an invalid media type."""


@dataclasses.dataclass(frozen=True, slots=True)
class MediaAttachment:
    """Hold media bytes in memory and derive their identifying metadata.

    Attributes:
        data: The original bytes, excluded from diagnostic representations.
        media_type: One of the supported image or document media types.
        source_label: The file path or the name of the tool that supplied the media.
        result_block: The position of the label in an MCP reply, absent for other media.
    """

    data: bytes = dataclasses.field(repr=False)
    media_type: str
    source_label: str
    result_block: int | None = dataclasses.field(default=None, compare=False)

    def __post_init__(self) -> None:
        if self.media_type not in {
            "image/png",
            "image/jpeg",
            "image/gif",
            "image/webp",
            "application/pdf",
        }:
            raise MediaAttachmentError(f"unsupported media type: {self.media_type!r}")

    @property
    def byte_size(self) -> int:
        """The number of original bytes."""
        return len(self.data)

    @property
    def sha256(self) -> str:
        """The digest of the original bytes."""
        return hashlib.sha256(self.data).hexdigest()

    def metadata(self) -> dict[str, str | int | bool]:
        """Return persistence-safe metadata with an explicit omission marker."""
        return {
            "source_label": self.source_label,
            "media_type": self.media_type,
            "byte_size": self.byte_size,
            "sha256": self.sha256,
            "payload_omitted": True,
        }

    @property
    def modality(self) -> Literal["image", "document"]:
        """The input modality described by this media type."""
        return "document" if self.media_type == "application/pdf" else "image"

    def summary(self) -> str:
        """Return the shared text label without payload bytes."""
        return f"{self.modality}: {self.source_label}, {(self.byte_size + 1023) // 1024} KiB"


@dataclasses.dataclass(frozen=True, slots=True)
class SessionKind:
    """What a mode may do, in one record.

    The one owner, derived from the persisted mode string at read time and never
    written, so a change to what a mode may do reinterprets old sessions.

    Attributes:
        name: The mode string.
        role: The model role that drives it.
        edits: May mutate the workspace in-process.
        mcp: `off` withholds MCP. `guarded` takes configured servers with approval and
            workspace limits. `all` takes configured and editor servers.
        runs_commands: May execute commands, in the foreground or as background commands.
        clamps_commands: Forces approval even where config says "allow".
        resumable: `agent6 resume` can pick it up; a machine's states are driven by the
            machine agent instead.
        bucket: The directory under `sessions/` its sessions get, named after the mode.
    """

    name: str
    role: BuiltinRole
    edits: bool
    mcp: Literal["off", "guarded", "all"]
    runs_commands: bool
    clamps_commands: bool
    resumable: bool
    bucket: str

    def protects_mcp_workspace(self, isolation: IsolationLevel) -> bool:
        """Return whether a spawned server must get a read-only workspace."""
        return self.mcp == "guarded" and isolation == "full"


SESSION_KINDS: dict[str, SessionKind] = {
    kind.name: kind
    for kind in (
        SessionKind(
            name="run",
            role="worker",
            edits=True,
            mcp="all",
            runs_commands=True,
            clamps_commands=False,
            resumable=True,
            bucket="runs",
        ),
        # Operator-present like ask, so it clamps commands to ask.
        SessionKind(
            name="plan",
            role="planner",
            edits=False,
            mcp="guarded",
            runs_commands=True,
            clamps_commands=True,
            resumable=True,
            bucket="plans",
        ),
        # No edit or graph tools; a jailed command may write the workspace, so it is approval-gated.
        SessionKind(
            name="ask",
            role="worker",
            edits=False,
            mcp="guarded",
            runs_commands=True,
            clamps_commands=True,
            resumable=True,
            bucket="asks",
        ),
        # A read-only machine state: the deliverable is the finish payload.
        SessionKind(
            name="machine",
            role="worker",
            edits=False,
            mcp="off",
            runs_commands=False,
            clamps_commands=False,
            resumable=False,
            bucket="machines",
        ),
        # A machine `agent` state's reading loop; its record lives in the machine's instance.
        SessionKind(
            name="read_only",
            role="worker",
            edits=False,
            mcp="off",
            runs_commands=False,
            clamps_commands=False,
            resumable=False,
            bucket="machines",
        ),
        # A child whose task is a review: it investigates under its parent's policy and
        # answers with a verdict. It edits nothing and dispatches nothing.
        SessionKind(
            name="reviewer",
            role="reviewer",
            edits=False,
            mcp="off",
            runs_commands=True,
            clamps_commands=False,
            resumable=False,
            bucket="reviewers",
        ),
    )
}


# Only resumable modes start outside the machine supervisor.
OPERATOR_MODES: tuple[str, ...] = tuple(k.name for k in SESSION_KINDS.values() if k.resumable)

# The roles that drive sessions, before a call adds detail.
DRIVING_ROLES: frozenset[str] = frozenset(k.role for k in SESSION_KINDS.values())


def is_side_actor(actor: str, *, mode: str = "") -> bool:
    """Return whether the model output belongs to a side call.

    Args:
        actor: The calling actor.
        mode: The session mode. A reviewer speaks for its own session only.

    Returns:
        True for a side call, including a reviewer called within another session.
    """
    if actor.partition(":")[0] == "reviewer":
        return mode != "reviewer"
    return bool(actor) and actor not in DRIVING_ROLES


class UnknownSessionKindError(ValueError):
    """A mode string this agent6 does not know."""


def session_kind(name: str) -> SessionKind:
    """Return the record for a mode string.

    Args:
        name: The mode, such as `run`.

    Returns:
        What the mode may do and the role that drives it.

    Raises:
        UnknownSessionKindError: The mode is unknown; a damaged manifest must never
            escalate a read-only session to the write tools.
    """
    kind = SESSION_KINDS.get(name)
    if kind is None:
        raise UnknownSessionKindError(f"unknown session mode {name!r}")
    return kind


def session_bucket(name: str) -> str:
    """Return the bucket a mode's sessions get their directories in, derived and never stored.

    Args:
        name: The mode, such as `run`.

    Returns:
        The kind's bucket, such as `runs`.

    Raises:
        UnknownSessionKindError: The mode is unknown.
    """
    return session_kind(name).bucket


def bucket_mode(bucket: str) -> str:
    """Return the mode whose sessions a bucket holds.

    Args:
        bucket: A directory name under `sessions/`, such as `runs`.

    Returns:
        The mode, such as `run`.

    Raises:
        UnknownSessionKindError: No mode has the bucket.
    """
    for kind in SESSION_KINDS.values():
        if kind.bucket == bucket:
            return kind.name
    raise UnknownSessionKindError(f"no session mode has the bucket {bucket!r}")


@dataclasses.dataclass(frozen=True, slots=True)
class ConversationContract:
    """Bound one conversation the Harness drives in place of a worker's.

    The session it drives is a `reviewer`. It investigates with the tools its parent hands
    down and passes a judgement up; it makes no edit and dispatches no child.

    Attributes:
        system: The system prompt, in place of the worker's assembled one.
        opening: The first user message, in place of the task block.
        max_turns: The turns allowed, each told which it is; a last turn that still asks
            for tools ends the conversation `max_turns` with its text kept and those tools
            not run.
        actor: Who makes the calls. An empty label takes the driving role.
        review_binding: Parent-owned review provenance, or None for other conversations.
        allowed_tools: The tools the parent hands down: the ones its own model is offered
            now, within the `reviewer` mode's surface.
    """

    system: str
    opening: str
    max_turns: int
    review_binding: review_records.ReviewBinding | None = None
    allowed_tools: tuple[str, ...] = ()
    actor: str = ""

    def __post_init__(self) -> None:
        if self.max_turns < 1:
            raise ValueError("a conversation contract allows at least one turn")


@dataclasses.dataclass(frozen=True, slots=True)
class CommandResult:
    """The result of running a command, in or out of the jail.

    Attributes:
        argv: The command.
        returncode: Its exit code.
        stdout: Its stdout, decoded.
        stderr: Its stderr, decoded.
        duration_s: How long it ran.
        exec_failed: The binary could not be executed at all, as distinct from a
            non-zero exit: an operator command that cannot execute is surfaced loudly.
        timed_out: The runner ended the command at its deadline.
        launcher_stderr: The launcher's own diagnostics, also appended to stderr.
    """

    argv: tuple[str, ...]
    returncode: int
    stdout: str
    stderr: str
    duration_s: float
    exec_failed: bool = False
    timed_out: bool = False
    launcher_stderr: str = ""

    @property
    def ok(self) -> bool:
        """Whether the command exited 0."""
        return self.returncode == 0


@dataclasses.dataclass(frozen=True, slots=True)
class BackgroundHandoff:
    """A command that outlived its check-in and is still running.

    Its own type: a return code invented for a running command would be a lie every
    caller has to ignore.

    Attributes:
        argv: The command.
        handle: Its launcher-instance-scoped job handle.
        stdout: What it printed before the hand-off.
        stderr: What it printed to stderr before the hand-off.
        duration_s: How long it had run at the hand-off.
    """

    argv: tuple[str, ...]
    handle: str
    stdout: str
    stderr: str
    duration_s: float


@dataclasses.dataclass(frozen=True, slots=True, repr=False)
class AcpMcpServer:
    """An MCP server supplied by the ACP client for one conversation.

    Attributes:
        name: The server's tool namespace.
        transport: The MCP transport.
        command: The absolute executable path for stdio.
        args: The arguments after the executable.
        env: The stdio environment entries, one pair per name.
        url: The HTTP endpoint.
        headers: The HTTP header pairs in request order, including repeats.
    """

    name: str
    transport: Literal["stdio", "http"]
    command: str = ""
    args: tuple[str, ...] = ()
    env: tuple[tuple[str, str], ...] = ()
    url: str = ""
    headers: tuple[tuple[str, str], ...] = ()


@dataclasses.dataclass(frozen=True, slots=True)
class JailPolicy:
    """What the jail allows one child invocation.

    Attributes:
        cwd: The child's working directory, the workspace.
        argv: The command.
        isolation: The isolation level.
        env: The child's environment.
        network: The network the child joins: the machine's, the run's own shared
            with its siblings, or an empty one of its own.
        extra_ro_paths: Trees bound read-only at their own paths.
        extra_rw_paths: Trees bound read-write at their own paths.
        grant_sources: For each path of those two and of `tool_paths` whose resolved path
            differs from the path itself, (the path, the resolved path): the launcher binds the
            resolved tree at the path and puts the Landlock rule on it, following no link.
        home_links: For each granted path below the operator's home, (its place there, its path
            in the jail): before the first command the launcher makes a link to the path at
            that place in the jail's HOME, which `env` names.
        extra_device_paths: Device nodes bound into the jail's `/dev`; each must be a
            char or block device on the host or the launcher refuses.
        extra_protect_paths: Paths inside the workspace made read-only from the child's
            view, so a model-driven command cannot rewrite `.git`.
        tool_paths: The `sandbox.tool_paths` folders that exist outside the system dirs, and
            the folder of the wheel's `rg`, bound read-only and executable at their
            configured paths.
        hide_paths: The operator's additions to the hidden set, masked last, after
            every bind; agent6's own private dirs are unioned in at serialization.
        timeout_s: The command's deadline.
        memory_limit_mib: The per-process data-segment cap (RLIMIT_DATA) in MiB, inherited
            by every descendant; -1 disables, since capping costs real builds more than it buys.
    """

    cwd: pathlib.Path
    argv: tuple[str, ...]
    isolation: IsolationLevel = "full"
    env: tuple[tuple[str, str], ...] = dataclasses.field(default=(), repr=False)
    network: NetworkMode = "none"
    extra_ro_paths: tuple[pathlib.Path, ...] = ()
    extra_rw_paths: tuple[pathlib.Path, ...] = ()
    grant_sources: tuple[tuple[pathlib.Path, pathlib.Path], ...] = ()
    home_links: tuple[tuple[pathlib.Path, pathlib.Path], ...] = ()
    extra_device_paths: tuple[pathlib.Path, ...] = ()
    extra_protect_paths: tuple[pathlib.Path, ...] = ()
    tool_paths: tuple[pathlib.Path, ...] = ()
    hide_paths: tuple[pathlib.Path, ...] = ()
    timeout_s: float = 600.0
    memory_limit_mib: int = -1


ControlValue = str | int | tuple[str, ...]
EnforcementOwner = Literal["agent6", "container", "host file tools", "unsupported"]
ProbeState = Literal["not probed", "resolved", "prepared"]


@dataclasses.dataclass(frozen=True, slots=True)
class EffectiveControl:
    """One configured sandbox leaf and the enforcement actually selected for it.

    Attributes:
        leaf: The sandbox configuration field.
        configured: Its configured value before target resolution.
        effective: Its resolved value for this target.
        behaviour: The control's effective behaviour.
        owner: What enforces the control, or unsupported when it is not enforced.
        probe: How far target preparation confirmed the control.
        reason: The refusal or warning reason, if any.
    """

    leaf: str
    configured: ControlValue
    effective: ControlValue
    behaviour: str
    owner: EnforcementOwner
    probe: ProbeState = "resolved"
    reason: str = ""


@dataclasses.dataclass(frozen=True, slots=True)
class ApprovalSandbox:
    """The command sandbox of the child whose approval its parent relays.

    Attributes:
        isolation: The child's effective sandbox.isolation.
        network: The child's effective sandbox.network.
    """

    isolation: str
    network: str


@dataclasses.dataclass(frozen=True, slots=True)
class ExecutionEnvironment:
    """The command environment, independent of the transport that carries it."""

    variables: tuple[tuple[str, str], ...]
    inherit: bool = False


EnvironmentLifecycle = Literal["left_running", "stopped", "unknown", "not_applicable"]


@dataclasses.dataclass(frozen=True, slots=True)
class EnvironmentOutcome:
    """What became of a prepared environment when its execution ended.

    Attributes:
        outcome: The observed lifecycle state; `not_applicable` means agent6 manages no lifecycle.
        reason: The observation's explanation, never an authorization to stop anything.
    """

    outcome: EnvironmentLifecycle
    reason: str


@dataclasses.dataclass(frozen=True, slots=True)
class ExecutionTarget:
    """Immutable execution facts; None means unobserved, never an inferred identity.

    Local `user` is the decimal UID inherited by commands as their real and effective UID.

    Lifecycle ownership refers to an external lease, not mutable job or cleanup state.
    """

    transport: str
    host_root: pathlib.Path
    command_root: pathlib.Path
    user: str | None
    home: str | None
    environment: ExecutionEnvironment
    controls: tuple[EffectiveControl, ...] = ()
    runtime_id: str | None = None
    container_id: str | None = None
    launcher_instance: str | None = None
    protocol_version: int | None = None
    launcher_digest: str | None = None
    lifecycle_ref: str | None = None


@dataclasses.dataclass(frozen=True, slots=True)
class ExecutionEnvironmentPolicy:
    """Persist environment policy and variable names, never their potentially secret values.

    Attributes:
        inherit: Whether commands inherit the target environment before applying variables.
        variable_names: Names explicitly supplied to commands, sorted; values are omitted.
    """

    inherit: bool
    variable_names: tuple[str, ...]


@dataclasses.dataclass(frozen=True, slots=True)
class ExecutionTargetStamp:
    """The persistence-safe projection of an ExecutionTarget, with unknown facts preserved.

    Attributes:
        transport: The recorded command transport, distinct from local confinement.
        host_root: The host workspace used by file tools.
        command_root: The workspace used by commands.
        user: The selected command user, or None when unobserved.
        home: The command HOME, or None when unobserved.
        environment: Inheritance policy and variable names, without values.
        controls: Configured and effective controls with their enforcement owners.
        runtime_id: Observed runtime identity, or None when unknown.
        container_id: Observed container identity, or None when unknown.
        launcher_instance: Supervisor-reported instance identity, or None when unknown.
        protocol_version: Observed supervisor protocol version, or None without a handshake.
        launcher_digest: The launcher binary's `sha256:<hex>` where it was transferred, or None
            when unobserved.
        lifecycle_ref: Recorded lifecycle ownership reference, or None when unknown.
    """

    transport: str
    host_root: pathlib.Path
    command_root: pathlib.Path
    user: str | None
    home: str | None
    environment: ExecutionEnvironmentPolicy
    controls: tuple[EffectiveControl, ...] = ()
    runtime_id: str | None = None
    container_id: str | None = None
    launcher_instance: str | None = None
    protocol_version: int | None = None
    launcher_digest: str | None = None
    lifecycle_ref: str | None = None


@dataclasses.dataclass(frozen=True, slots=True)
class StreamLimits:
    """The silences, in seconds, after which agent6 ends a streaming reply.

    Attributes:
        first_token_timeout_s: The silence allowed before the reply's first content block starts.
        idle_timeout_s: The silence allowed between events once content has started.
        block_idle_timeout_s: The silence allowed inside an open thinking or tool-call block.
    """

    first_token_timeout_s: float = 120.0
    idle_timeout_s: float = 45.0
    # Thinking and tool calls can pause: 61 s of pings preceded a 25,206-character tool input.
    block_idle_timeout_s: float = 300.0


@dataclasses.dataclass(frozen=True, slots=True)
class CallContext:
    """Identify one logical model call across its request attempts.

    Attributes:
        model_call_id: The call's id, shared by its events and transcripts.
        panel_id: The review panel's id; None outside a panel.
        reviewer_index: The reviewer's zero-based roster position; None outside a reviewer.
        execution_id: The execution the call runs in; None for a call outside one.
    """

    model_call_id: str = dataclasses.field(default_factory=lambda: uuid.uuid4().hex)
    panel_id: str | None = None
    reviewer_index: int | None = None
    execution_id: str | None = None

    def event_fields(self) -> dict[str, Any]:
        """Return the call identity, omitting absent reviewer and execution fields."""
        fields: dict[str, Any] = {"model_call_id": self.model_call_id}
        if self.panel_id is not None:
            fields["panel_id"] = self.panel_id
        if self.reviewer_index is not None:
            fields["reviewer_index"] = self.reviewer_index
        if self.execution_id is not None:
            fields["execution_id"] = self.execution_id
        return fields


@dataclasses.dataclass(frozen=True, slots=True)
class ToolCallOrigin:
    """The model call a tool call answers, and the provider's id for its tool-use block.

    Attributes:
        call: The model call whose response holds the block.
        provider_tool_call_id: The provider's tool-use id, the one the result is returned under.
        turn: The turn the call belongs to; None outside the turn loop.
    """

    call: CallContext
    provider_tool_call_id: str
    turn: int | None = None

    def event_fields(self) -> dict[str, Any]:
        """Return the origin's fields for a tool.call or tool.result row."""
        fields = {**self.call.event_fields(), "provider_tool_call_id": self.provider_tool_call_id}
        if self.turn is not None:
            fields["turn"] = self.turn
        return fields


def _serving_text(frame: Mapping[object, object], key: str) -> str | None:
    """Return a text field reported by the endpoint."""
    value = frame.get(key)
    return value if isinstance(value, str) else None


@dataclasses.dataclass(frozen=True, slots=True)
class Serving:
    """The serving facts the endpoint reported for this attempt."""

    model: str | None = None
    requested_tier: str | None = None
    tier: str | None = None

    def observe(self, response: object) -> Serving:
        """Read serving facts from a response or stream frame.

        Args:
            response: The response object, or None for a frame without one.

        Returns:
            The reported facts, retaining fields absent in this frame.
        """
        if not isinstance(response, dict):
            return self
        return dataclasses.replace(
            self,
            model=_serving_text(response, "model") or self.model,
            tier=_serving_text(response, "service_tier") or self.tier,
        )

    @property
    def canonical_tier(self) -> str | None:
        """The reported tier for matching a request or a price."""
        return "priority" if self.tier == "fast" else self.tier

    def wire_fields(self) -> dict[str, str]:
        """Return the observed fields for a reconstructed response."""
        fields = {"model": self.model} if self.model is not None else {}
        if self.tier is not None:
            fields["service_tier"] = self.tier
        return fields

    def event_fields(self) -> dict[str, str]:
        """Return the observed fields for this call's journal rows."""
        fields = {"served_model": self.model} if self.model is not None else {}
        if self.requested_tier is not None:
            fields["requested_service_tier"] = self.requested_tier
        if self.tier is not None:
            fields["served_service_tier"] = self.tier
        return fields


UNREPORTED = Serving()


@dataclasses.dataclass(frozen=True, slots=True)
class ModelRoute:
    """A provider and a model on it, the pair every model choice resolves to.

    Attributes:
        provider: The provider entry.
        model: The model id.
    """

    provider: str
    model: str

    @property
    def spec(self) -> str:
        """The pair as `provider/model`, the one spelling every surface accepts."""
        return f"{self.provider}/{self.model}"


# What named the preset of a start: the global or the repo config, `--preset`, or nothing.
PresetSource = Literal["default", "global", "repo", "flag"]


@dataclasses.dataclass(frozen=True, slots=True)
class RankedPreset:
    """A preset with the source that named it, whose place among the config layers it keeps.

    Attributes:
        name: The preset; `none` for no preset.
        source: What named it.
    """

    name: str
    source: PresetSource


NO_PRESET = RankedPreset("none", "default")


@dataclasses.dataclass(frozen=True, slots=True)
class SessionDriver:
    """What drives a session: a role by name, on the role's model and effort or on others.

    Attributes:
        role: The role whose keys the mode's own role takes.
        route: The provider and model in place of the role's; None for the role's.
        effort: The reasoning effort in place of the role's; None for the role's.
        effort_source: What set that effort; "" for the role's.
    """

    role: str
    route: ModelRoute | None = None
    effort: EffortSetting | None = None
    effort_source: str = ""


@dataclasses.dataclass(frozen=True, slots=True)
class ModelSettings:
    """What a role runs with, as a child's record carries it.

    A harness key has its config key's name and default, so a record without the key still reads.

    Attributes:
        route: The provider and model.
        effort: The reasoning effort, None for the backend's default.
        temperature: The sampling temperature, None for the provider's default.
        verify: When the harness runs the verify gate.
        decompose: Whether the run prompt asks for a plan of subtasks first.
        task_checkoff: Whether a summary can complete and add tasks.
        settled_notice_after_turns: The idle turns before the reminder to finish; 0 for none.
        stagnation_notice_after_s: The seconds with no edit or verify before the notice; 0 for none.
        task_finish_retries: The finish requests returned for open model-created tasks.
        task_stuck_notice_after_turns: The turns between reminders on one task; 0 for none.
    """

    route: ModelRoute
    effort: EffortLevel | None = None
    temperature: float | None = None
    verify: VerifyWhen = "never"
    decompose: bool = False
    task_checkoff: bool = True
    settled_notice_after_turns: int = 0
    stagnation_notice_after_s: float = 0.0
    task_finish_retries: int = 3
    task_stuck_notice_after_turns: int = 0


@dataclasses.dataclass(frozen=True, slots=True)
class RepoSummary:
    """The compact view of a repository the prompt carries.

    Attributes:
        root: The repository root.
        branch: The checked-out branch; "" outside git.
        head_sha: HEAD's sha; "" outside git.
        file_count: How many tracked files.
        top_level: The top-level entries shown in the prompt.
        agents_md: The AGENTS.md text.
        recent_log: The recent one-line log; "" outside git.
        is_git: The root is a repository; `agent6 ask` runs anywhere, and the prompt
            names the situation instead of a fake repo header.
        agents_md_files: The AGENTS.md files `agents_md` holds, relative to the git root,
            root first.
        top_level_omitted: Visible entries left out to fit the listing.
    """

    root: pathlib.Path
    branch: str
    head_sha: str
    file_count: int
    top_level: tuple[str, ...]
    agents_md: str
    recent_log: str
    is_git: bool = True
    agents_md_files: tuple[str, ...] = ()
    top_level_omitted: int = 0


@dataclasses.dataclass(frozen=True, slots=True)
class DoctorCheck:
    """One `agent6 check` summary row.

    Attributes:
        name: The check.
        status: PASS, FAIL, WARN or INFO, carried to the summary line unchanged.
        detail: The one-line finding.
    """

    name: str
    status: Literal["PASS", "FAIL", "WARN", "INFO"]
    detail: str


@dataclasses.dataclass(frozen=True, slots=True)
class SandboxReport:
    """The result of one sandbox self-test.

    Attributes:
        name: The test's name.
        status: PASS, FAIL, WARN for a jail that runs degraded, or SKIP when the probe does
            not apply.
        detail: What it found.
    """

    name: str
    status: Literal["PASS", "FAIL", "WARN", "SKIP"]
    detail: str


def worktree_setup_fields(result: CommandResult) -> dict[str, Any]:
    """Return the shared worktree.setup event body.

    Args:
        result: The setup command's result.

    Returns:
        The command, its exit code, duration and exec failure, and its stdout and stderr,
        each cut to its last 2000 characters.
    """
    return {
        "command": list(result.argv),
        "exit_code": result.returncode,
        "duration_s": result.duration_s,
        "exec_failed": result.exec_failed,
        "stdout_tail": result.stdout[-2000:],
        "stderr_tail": result.stderr[-2000:],
    }

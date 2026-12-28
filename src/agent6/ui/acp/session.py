# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""Serve the session lifecycle: new, list, resume, close, prompt and cancel.

A prompt runs on a worker thread: a blocked read loop could not receive the
`session/cancel` ACP requires to work during one. A conversation's id is the run id its
first prompt records under, so the id an editor keeps across a restart names the run
`session/resume` reopens, or leads to the run that replaced it.
"""

from __future__ import annotations

import builtins
import contextlib
import dataclasses
import pathlib
import sys
import threading
import time
from collections.abc import Callable, Generator
from typing import Any

from agent6 import json_shape, kinds, paths
from agent6.app import preflight, stop
from agent6.app.session import mcp_roster
from agent6.app.session import setup as session_setup
from agent6.config import layer, validation
from agent6.config import model as config_model
from agent6.sessions import id, ipc_approvals, ipc_requests, ipc_steer, process
from agent6.sessions import layout as sessions_layout
from agent6.ui import operator_images
from agent6.ui.acp import auth, history, mcp_servers, model, options, prompt, rpc, updates
from agent6.vcs.git import policy as git_policy
from agent6.viewmodel import fork_history, format, listing, tail
from agent6.viewmodel.session import log as session_log

# What a prompt answers; `cancelled` is the operator's act, not a failure.
StopReason = str
# How a turn ends: its stop reason, or the error a failed or refused turn answers with.
TurnEnd = StopReason | rpc.RpcError
# Every ACP session is an `agent6 run`; the editor cannot ask for another mode.
ACP_MODE = "run"


@dataclasses.dataclass(slots=True)
class Session:
    """One ACP session: a working directory, and at most one live execution.

    Attributes:
        acp_id: ACP's id for the conversation: the run id `session/new` reserved for its
            first prompt, or the id `session/resume` reopened it by.
        cwd: The working directory.
        session_id: agent6's run id; "" until the first prompt mints it. Later prompts
            resume it, following an undo to its continuation.
        replaces: The recorded run that `session_id` replaces once it is recorded itself; ""
            for none.
        thread: The execution's worker.
        cancelled: The operator cancelled the execution.
        execution_id: The running prompt's execution, empty while queued or idle.
        last_execution: The last execution this conversation registered; "" before its first.
        execution_live: Cleared before the prompt answers, since the thread is still alive
            while `finish` runs and an editor may prompt again the instant it reads
            the reply.
        require_resume: Refuse a missing resume point instead of starting new work.
        images: The images of the prompt in flight, as the editor sent them.
        turn: The prompt in flight, as the editor hears of it.
        steerable: The execution in flight has chosen its run, so a steer has a session
            directory to land in.
        messages: The ids of the messages this connection's prompts added to the
            conversation; the journal's echo of one is not news to the editor that sent
            it, and a retry of one adds nothing.
        waiting: The prompts this connection queued behind an execution since the editor's last
            cancel, oldest first.
        dropped: The ids of the messages that a v2 editor's cancel ended, the live prompt's too:
            those no execution has read leave the run's queue as the live one ends.
        closed: The editor closed the conversation while a prompt was in flight; the
            cancelled prompt still answers, then the entry goes.
        settled: Called once a closed conversation's execution has ended.
        model: The role or route the editor picked for the next prompt; "" runs the recorded or
            configured one. An execution that starts records it, and it is cleared.
        effort: The effort the editor picked for the next prompt, cleared as the model is; None
            runs the recorded or configured one.
        pending_title: The editor title until the run directory exists.
        title_lock: Orders a rename against the journal tail announcing the title.
        asked: A pick waits in the running execution's queue, or its outcome is not told yet.
        config_options: The config options the editor holds, as last sent to it.
        mcp_servers: The ACP client's MCP servers for this conversation only.
        warned: The warnings this conversation gets once (`Reporter.warned`).
    """

    acp_id: str
    cwd: pathlib.Path
    session_id: str = ""
    replaces: str = ""
    thread: threading.Thread | None = None
    cancelled: bool = False
    execution_id: str = ""
    last_execution: str = ""
    execution_live: bool = False
    require_resume: bool = False
    images: tuple[operator_images.EncodedImage, ...] = ()
    turn: prompt.Turn | None = None
    steerable: bool = False
    messages: set[str] = dataclasses.field(default_factory=set[str])
    waiting: list[prompt.Sent] = dataclasses.field(default_factory=list[prompt.Sent])
    dropped: set[str] = dataclasses.field(default_factory=set[str])
    closed: bool = False
    settled: Callable[[], None] = lambda: None
    model: str = ""
    effort: kinds.EffortPick | None = None
    pending_title: str = ""
    title_lock: threading.Lock = dataclasses.field(default_factory=threading.Lock)
    asked: bool = False
    config_options: list[dict[str, Any]] = dataclasses.field(default_factory=list[dict[str, Any]])
    mcp_servers: tuple[mcp_roster.EditorEntry, ...] = ()
    warned: set[str] = dataclasses.field(default_factory=set[str])

    def is_running(self) -> bool:
        """Return whether an execution is in flight."""
        return self.execution_live

    def layout(self, state_dir: pathlib.Path) -> sessions_layout.SessionLayout:
        """Return the run's agent6 session dir, under ACP's own bucket."""
        return sessions_layout.SessionLayout(
            state_dir=state_dir, session_id=self.session_id, subdir=kinds.session_bucket(ACP_MODE)
        )

    def recorded(self, state_dir: pathlib.Path) -> bool:
        """Return whether the run id names a recorded run, which no prompt starts again."""
        return bool(self.session_id) and self.layout(state_dir).manifest_path.exists()


@dataclasses.dataclass
class Sessions:
    """The connection's sessions, and how a prompt becomes a run.

    Attributes:
        run: Runs a prompt on a session and returns the stop reason, or raises the `RpcError`
            a failed turn answers with; injected so the transport tests without a provider
            and the lifecycle stays in `app`.
        state_dir_for: The state dir for a working directory.
        check: Raises the `RpcError` that answers a prompt no execution takes, on the worker
            thread and before its turn begins; refuses none by default.
        build_options: Builds a session's complete config option list; none by default.
        config_paths: The `--config FILE` layers each directory's config loads with.
    """

    run: Callable[[Session, str], StopReason]
    state_dir_for: Callable[[pathlib.Path], pathlib.Path]
    check: Callable[[Session, str], None] = lambda _session, _text: None
    build_options: Callable[[Session], builtins.list[dict[str, Any]]] = lambda _session: []
    config_paths: tuple[pathlib.Path, ...] = ()
    _by_id: dict[str, Session] = dataclasses.field(default_factory=dict)
    _listed: dict[str, set[pathlib.Path]] = dataclasses.field(default_factory=dict)
    _ending: threading.Lock = dataclasses.field(default_factory=threading.Lock)
    _closing: bool = False  # under `_ending`; the connection starts nothing more

    def new(
        self, params: dict[str, Any], *, version: int = 1, declared: tuple[str, ...] = ()
    ) -> dict[str, Any]:
        """Serve `session/new`.

        Args:
            params: The setup request.
            version: The protocol version for MCP servers and initial config options.
            declared: The MCP transports in the initialize reply.

        Returns:
            The reply with the new session's id, its config options and its commands.

        Raises:
            RpcError: The cwd is relative or not a git repository, its config does not load,
                its default is not ready, or the setup parameters are invalid.
        """
        cwd, servers = self._opening(params, version, declared=declared, starts=True)
        # The conversation's id is the run id its first prompt records under (the runner adopts
        # it unless a run took it meanwhile), so the id an editor keeps across a restart is one
        # `session/resume` and `session/list` know.
        session = Session(acp_id=id.friendly_token(), cwd=cwd)
        setup = self._register(session, params, version, servers)
        return {"sessionId": session.acp_id, **setup}

    def _register(
        self,
        session: Session,
        params: dict[str, Any],
        version: int,
        servers: tuple[mcp_roster.EditorEntry, ...],
    ) -> dict[str, Any]:
        """Return setup after committing the picks and replacing the entire editor list."""
        candidate = dataclasses.replace(session, mcp_servers=servers)
        for key, value in options.initial(params.get("configOptions"), version).items():
            chosen = options.offered_pick(self.build_options(candidate), key, value, initial=True)
            if chosen is not None:
                self.choose(candidate, *chosen)
        setup = self._setup(candidate)
        # A new session has no run directory until its first prompt.
        if session.session_id:
            ipc_approvals.clear_editor_mcp_answers(
                session.layout(self.state_dir_for(session.cwd)).session_dir
            )
        session.model = candidate.model
        session.effort = candidate.effort
        session.config_options = candidate.config_options
        session.mcp_servers = servers
        self._by_id[session.acp_id] = session
        return setup

    def preview(self, params: dict[str, Any]) -> dict[str, Any]:
        """Return setup without registering a session or changing the editor's last snapshot."""
        _check_editor_extras(params, preview=True)
        cwd, _cfg = self._repository(params, starts=params.get("sessionId") is None)
        if params.get("sessionId") is None:
            return self._setup(Session(acp_id="", cwd=cwd))
        # A preview opens nothing, so the resume refusals do not apply.
        session_id = self._recorded_layout(cwd, params).session_id
        acp_id: str = params["sessionId"]
        known = self._by_id.get(acp_id)
        if known is None or known.closed or known.cwd.resolve() != cwd.resolve():
            return self._setup(Session(acp_id=acp_id, cwd=cwd, session_id=session_id))
        return self._setup(dataclasses.replace(known))

    @contextlib.contextmanager
    def git_under_config(self, cwd: pathlib.Path) -> Generator[config_model.Config]:
        """Run this thread's git in the block under the `[git]` keys of the directory's config.

        A prompt's run sets the process policy; a request keeps its own directory's.

        Args:
            cwd: The directory whose config the block's git runs under.

        Yields:
            The directory's effective config.

        Raises:
            RpcError: The directory's config does not load; the block does not run.
        """
        cfg = self._load_config(cwd)
        with git_policy.use(session_setup.git_ops_policy(cfg)):
            yield cfg

    def _load_config(self, cwd: pathlib.Path) -> config_model.Config:
        """Return the directory's effective config.

        Args:
            cwd: The directory.

        Returns:
            The config.

        Raises:
            RpcError: It does not load.
        """
        try:
            return layer.load_effective(cwd, self.config_paths).config
        except validation.ConfigError as exc:
            raise rpc.RpcError(rpc.INTERNAL_ERROR, str(exc)) from exc

    def _opening(
        self, params: dict[str, Any], version: int, *, declared: tuple[str, ...], starts: bool
    ) -> tuple[pathlib.Path, tuple[mcp_roster.EditorEntry, ...]]:
        """Return the workspace and servers checked under the same config as authentication."""
        cwd, cfg = self._repository(params, starts=starts)
        _check_editor_extras(params)
        servers = mcp_servers.for_session(params.get("mcpServers"), version, cfg, declared=declared)
        auth.for_config(cfg).require_ready()
        return cwd, servers

    def _repository(
        self, params: dict[str, Any], *, starts: bool
    ) -> tuple[pathlib.Path, config_model.Config]:
        """Return the request's repository and effective config.

        Args:
            params: The request's params.
            starts: The request is for a new run, whose first prompt creates the repository
                that a directory lacks under `[git].auto_init`.

        Returns:
            The cwd and its config.

        Raises:
            RpcError: The cwd is relative, its config does not load, or a workspace or
                session check refuses it.
        """
        cwd = _cwd(params)
        # This directory becomes the jail's.
        with self.git_under_config(cwd) as cfg:
            refusal = preflight.git_repo_refusal(
                cwd, auto_init=lambda: starts and cfg.git.auto_init
            )
        if refusal is not None:
            raise rpc.RpcError(rpc.INVALID_PARAMS, refusal)
        return cwd, cfg

    def _setup(self, session: Session) -> dict[str, Any]:
        """Return what a setup reply tells the editor: the config options and the commands."""
        return {
            "configOptions": self._options(session),
            "availableCommands": self.commands(session),
        }

    def commands(self, session: Session) -> tuple[model.Command, ...]:
        """Return the commands the session's next prompt can use."""
        surface = prompt.surface(session, self.state_dir_for(session.cwd))
        return updates.available_commands(ACP_MODE, surface)

    def _options(self, session: Session) -> builtins.list[dict[str, Any]]:
        """Return the session's complete config options, recorded as what the editor holds."""
        session.config_options = self.build_options(session)
        return session.config_options

    def set_config_option(self, params: dict[str, Any]) -> dict[str, Any]:
        """Serve `session/set_config_option`: pick the session's model or effort.

        The pick is the session's own and writes no config file. During a run it applies before
        the next model call, else from the next prompt.

        Args:
            params: The `sessionId`, the option's `configId`, its new `value` and the value's
                `type`, which is `id` for a select.

        Returns:
            The reply with the complete config options.

        Raises:
            RpcError: No such session, the id or the value is not one the session offers, the
                value is not typed as an `id`, or a prompt is running and the option is neither
                the model nor the effort.
        """
        session = self.get(params)
        if params.get("type") != "id":
            raise rpc.RpcError(
                rpc.INVALID_PARAMS, 'type must be "id": every option of this session is a select'
            )
        config_id = params.get("configId")
        if session.is_running() and config_id not in (options.MODEL, options.EFFORT):
            raise rpc.RpcError(
                rpc.INVALID_PARAMS,
                "a prompt is running on this session; an option applies from the next prompt,"
                " so set it once this one ends",
            )
        chosen = options.offered_pick(self.build_options(session), config_id, params.get("value"))
        if chosen is not None:
            self.choose(session, *chosen)
        return {"configOptions": self._options(session)}

    def choose(self, session: Session, name: str, value: str) -> None:
        """Pick the model or the effort of a session, for its running execution or its next one.

        A prompt that has not started its execution yet still reads the picks for its flags.

        Args:
            session: The session.
            name: `model` or `effort`.
            value: The role, the `provider/model` or the effort.
        """
        if session.execution_id:
            session_dir = session.layout(self.state_dir_for(session.cwd)).session_dir
            ipc_requests.request_driver(session_dir, **{name: value})
            session.asked = True
        elif name == options.MODEL:
            session.model = value
        else:
            session.effort = options.EFFORT_PICKS[value]

    def list(self, params: dict[str, Any]) -> dict[str, Any]:
        """Serve `session/list`: the recorded runs an editor can resume, newest first.

        The `.git` on its path says whether a folder is in a repository, so no git starts.

        Args:
            params: An optional absolute `cwd` to list; without it, every repository this
                connection has a session open in.

        Returns:
            The reply: `sessions`, each with agent6's run id as its `sessionId`, its `cwd`,
            its display title as `title` and its last activity as `updatedAt`; one page, no cursor.
            A folder outside a repository has none.

        Raises:
            RpcError: The cwd is relative or no directory, a repository's config does not
                load, or a cursor was passed.
        """
        if params.get("cursor") is not None:
            raise rpc.RpcError(rpc.INVALID_PARAMS, "the listing is one page; it takes no cursor")
        if params.get("cwd") is None:
            cwds = sorted({s.cwd for s in self._by_id.values()})
        else:
            cwd = _cwd(params)
            if not cwd.is_dir():
                raise rpc.RpcError(rpc.INVALID_PARAMS, f"{cwd} is not a directory.")
            cwds = [cwd] if (paths.checkout_root(cwd) / ".git").exists() else []
        bucket = kinds.session_bucket(ACP_MODE)
        ranked: list[tuple[float, dict[str, Any]]] = []
        for cwd in cwds:
            state_dir = self.state_dir_for(cwd)
            self._load_config(cwd)  # a repository whose config does not load refuses
            for row in _recorded_rows(state_dir):
                saved = sessions_layout.SessionLayout(
                    state_dir, row.summary.session_id, subdir=bucket
                )
                if listing.resume_blocker(saved.session_dir):
                    continue  # a parent, a child, a run without a checkpoint: not reopened
                self._listed.setdefault(saved.session_id, set()).add(saved.session_dir)
                activity = row.group_last_activity
                info = history.info(row, saved.session_dir)
                entry = {
                    "sessionId": row.summary.session_id,
                    "cwd": str(cwd),
                    "title": info.title,
                    "updatedAt": info.updated_at,
                }
                ranked.append((activity, entry))
        ranked.sort(key=lambda pair: pair[0], reverse=True)
        return {"sessions": [entry for _, entry in ranked]}

    def set_title(self, params: dict[str, Any]) -> dict[str, Any]:
        """Rename an open or listed session.

        Args:
            params: The sessionId and title.

        Returns:
            The stored title.

        Raises:
            RpcError: The title is blank or the id names no unique session.
        """
        sid, title = params.get("sessionId"), params.get("title")
        if not isinstance(title, str) or not title.strip():
            raise rpc.RpcError(rpc.INVALID_PARAMS, "title must be a non-blank string")
        title = title.strip()
        if not isinstance(sid, str) or not sid:
            raise rpc.RpcError(rpc.INVALID_PARAMS, "sessionId must be a non-empty string")
        session = self._by_id.get(sid)
        if session is not None and not session.closed:
            with session.title_lock:
                saved = session.layout(self.state_dir_for(session.cwd))
                # A queued prompt cancelled or refused before recording leaves the run unrecorded.
                if not session.session_id or not saved.manifest_path.exists():
                    session.pending_title = title
                    return {"title": title}
                if saved.manifest_path.is_file():
                    history.store_title(saved.session_dir, title)
                    session.pending_title = ""
                    return {"title": title}
                directories = set()
        else:
            directories = self._listed.get(sid, set())
        matches = {d for d in directories if (d / "manifest.json").is_file()}
        if len(matches) != 1:
            raise rpc.RpcError(
                rpc.RESOURCE_NOT_FOUND, f"no unique session {sid!r}", {"sessionId": sid}
            )
        history.store_title(matches.pop(), title)
        return {"title": title}

    def resume(
        self,
        params: dict[str, Any],
        *,
        notify: Callable[[str, model.Update], None],
        version: int = 1,
        declared: tuple[str, ...] = (),
    ) -> dict[str, Any]:
        """Serve `session/resume`: open a conversation on a recorded run.

        The id sent stays the conversation's; the next prompt resumes the run it reaches
        with its text as the steering instruction, as every follow-up prompt does. With
        `replayFrom: {"type": "start"}` the run's conversation is replayed before returning.

        Args:
            params: The run's `sessionId`, the repository's absolute `cwd`, and an optional
                `replayFrom` cursor.
            notify: Sends each replayed update to the conversation it names.
            version: The protocol version for MCP servers and initial config options.
            declared: The MCP transports in the initialize reply.

        Returns:
            The reply with the session's config options and commands, after the replay's
            end mark and a snapshot of the session's state: idle, since a run with a live
            worker or a prompt in flight is refused.

        Raises:
            RpcError: The cwd is not a repository, its config does not load, its default is
                not ready, the id names no run, the record is a plan or an ask, its worker is
                alive, this connection has it open for another directory or with a prompt in
                flight, or the cursor is not one agent6 replays from.
        """
        replay = _replays(params)
        cwd, servers = self._opening(params, version, declared=declared, starts=False)
        session = self._recorded(cwd, params)
        state_dir = self.state_dir_for(session.cwd)
        saved = session.layout(state_dir)
        rows = _recorded_rows(state_dir)
        setup = self._register(session, params, version, servers)
        row = next((r for r in rows if r.summary.session_id == session.session_id), None)
        if row is None:
            row = listing.ListingRow(listing.summarize_session_dir(saved.session_dir))
        if replay:
            self._replay(session, saved, row.summary, lambda update: notify(session.acp_id, update))
        notify(session.acp_id, history.info(row, saved.session_dir))
        notify(session.acp_id, model.StateUpdate("idle"))
        return setup

    def _replay(
        self,
        session: Session,
        saved: sessions_layout.SessionLayout,
        summary: listing.SessionSummary,
        notify: Callable[[model.Update], None],
    ) -> None:
        """Replay the run's journal, then say what it does not record.

        Args:
            session: The conversation.
            saved: The run's layout.
            summary: The run's listing row.
            notify: Sends each update to the conversation.
        """
        last = updates.replay(
            tail.tail_events(saved.logs_path, follow=False),
            session_id=session.session_id,
            cwd=session.cwd,
            objects_dir=saved.objects_dir,
            notify=notify,
            config_paths=self.config_paths,
            history=fork_history.source_rows(saved.session_dir),
        )
        with self.git_under_config(session.cwd) as cfg:
            work = history.work(summary, saved.session_dir, session.cwd, cfg.review.block_on)
        # A killed worker journaled no end.
        dead, _action = format.dead_run_note(summary.status, summary.detail)
        for part, line in (("work", work), ("dead", dead)):
            if line:
                notify(updates.notice(line, f"{last}:{part}" if last else ""))
        notify(model.ReplayComplete())

    def _recorded(self, cwd: pathlib.Path, params: dict[str, Any]) -> Session:
        """Return the conversation `session/resume` opens on a recorded run.

        Args:
            cwd: The checked repository.
            params: The request naming the run's `sessionId`.

        Returns:
            The conversation, new or already open on this connection.

        Raises:
            RpcError: The resume checks refuse the run.
        """
        saved = self._recorded_layout(cwd, params)
        session_id = saved.session_id
        if process.worker_is_alive(saved.session_dir):
            raise rpc.RpcError(
                rpc.INVALID_PARAMS,
                f"run {session_id} is running; `agent6 attach {session_id}` follows it",
            )
        if blocker := listing.resume_blocker(saved.session_dir):
            raise rpc.RpcError(rpc.INVALID_PARAMS, f"cannot resume {session_id}: {blocker}")
        acp_id: str = params["sessionId"]
        known = self._by_id.get(acp_id)
        if known is not None and not known.closed:
            if known.cwd.resolve() != cwd.resolve():
                raise rpc.RpcError(
                    rpc.INVALID_PARAMS,
                    f"{acp_id} is open for {known.cwd}; close it before resuming it here",
                )
            if known.is_running():
                raise rpc.RpcError(
                    rpc.INVALID_PARAMS, "that session already has a prompt in flight"
                )
            # The conversation is open already; its counters and picked options carry on.
            return known
        return Session(acp_id=acp_id, cwd=cwd, session_id=session_id)

    def _recorded_layout(
        self, cwd: pathlib.Path, params: dict[str, Any]
    ) -> sessions_layout.SessionLayout:
        """Return the layout of the recorded run the request's `sessionId` reaches.

        The id of a replaced run reaches the last run that took its place.

        Args:
            cwd: The checked repository.
            params: The request naming the run's `sessionId`.

        Returns:
            The run's layout.

        Raises:
            RpcError: The id is not a non-empty string or reaches no recorded run in `cwd`, or
                the record is a plan or an ask.
        """
        acp_id = params.get("sessionId")
        if not isinstance(acp_id, str) or not acp_id:
            raise rpc.RpcError(rpc.INVALID_PARAMS, "sessionId must be a non-empty string")
        state_dir = self.state_dir_for(cwd)
        session_id, seen = acp_id, {""}
        while True:
            saved = sessions_layout.session_layout(state_dir, session_id)
            if saved is None or saved.session_id != session_id or not saved.manifest_path.exists():
                raise rpc.RpcError(
                    rpc.RESOURCE_NOT_FOUND,
                    f"no recorded run {session_id!r} in {cwd}",
                    {"sessionId": acp_id},
                )
            seen.add(session_id)
            session_id = session_log.scan_session_log(saved.logs_path).replaced_by
            if session_id in seen:  # none, or a damaged journal that leads back
                break
        bucket = saved.session_dir.parent.name
        if bucket != kinds.session_bucket(ACP_MODE):
            mode = "an ask" if bucket == "asks" else f"a {kinds.bucket_mode(bucket)}"
            raise rpc.RpcError(
                rpc.INVALID_PARAMS, f"{saved.session_id} is {mode}; an editor resumes runs"
            )
        return saved

    def close(self, params: dict[str, Any], *, settled: Callable[[], None]) -> None:
        """Serve `session/close`: end a conversation, cancelling a prompt in flight.

        Args:
            params: The `sessionId`.
            settled: Called once the conversation is gone: at once when it is idle, else
                after the cancelled execution has ended and said so.

        Raises:
            RpcError: No such session.
        """
        session = self.get(params)
        with self._ending:
            running = session.is_running()
            if running:
                session.closed = True  # the cancelled prompt still answers, then the entry goes
                session.settled = settled
        if running:
            self.cancel(session)
            return
        del self._by_id[session.acp_id]
        settled()

    def get(self, params: dict[str, Any]) -> Session:
        """Return the session the params name.

        Args:
            params: The request's `sessionId`.

        Returns:
            The session.

        Raises:
            RpcError: No such session.
        """
        acp_session_id = params.get("sessionId")
        session = self._by_id.get(acp_session_id) if isinstance(acp_session_id, str) else None
        if session is None or session.closed:
            raise rpc.RpcError(
                rpc.RESOURCE_NOT_FOUND,
                f"no session {acp_session_id!r}",
                {"sessionId": acp_session_id},
            )
        return session

    def start_execution(
        self,
        session: Session,
        text: str,
        *,
        turn: prompt.Turn,
        require_resume: bool = False,
        images: tuple[operator_images.EncodedImage, ...] = (),
    ) -> None:
        """Run the prompt on a worker, reporting the session `running` and then `idle`.

        A prompt `check` refuses was no turn: its reply alone says so. After a cancel the worker
        goes on with a prompt sent since.

        Args:
            session: The session the prompt came on.
            text: The prompt, as `prompt.words` joined it.
            turn: How the turn reaches the editor.
            require_resume: Refuse instead of starting new work if the resume point is missing.
            images: The prompt's image blocks, as `prompt.image_blocks` read them.

        Raises:
            RpcError: The session has an execution in flight.
            RuntimeError: The worker thread could not start.
        """
        if session.is_running():
            raise rpc.RpcError(rpc.INVALID_PARAMS, "that session already has a prompt in flight")
        session.cancelled = False
        session.require_resume = require_resume
        session.images = images
        session.turn = turn
        session.execution_live = True
        session.thread = threading.Thread(
            target=self._work,
            args=(session, prompt.Sent(text, images, turn)),
            name=f"acp-{session.acp_id}",
            daemon=True,
        )
        try:
            session.thread.start()
        except RuntimeError:
            # A thread that never ran would leave the session busy and EOF's join raising.
            session.execution_live = False
            session.thread = None
            session.turn = None
            raise

    def _work(self, session: Session, first: prompt.Sent) -> None:
        """Run a prompt, then each one that goes on after a cancel, and end the execution.

        Args:
            session: The session, with its execution marked live.
            first: The prompt that started the worker.
        """
        sent: prompt.Sent | None = first
        closed = False
        while sent is not None:
            turn, waited = sent.turn, sent is not first
            end: TurnEnd
            answer_with = turn.finish
            try:
                if not waited:
                    self.check(session, sent.text)
                answer_with = turn.end
                turn.notify(model.StateUpdate("running"))
                if waited:  # answered as it was queued: only its `idle` can tell a refusal
                    self.check(session, sent.text)
                end = self.run(session, sent.text)
            except rpc.RpcError as exc:
                end = exc
            except Exception as exc:  # a run that dies must still end the execution
                end = rpc.RpcError(rpc.INTERNAL_ERROR, f"{type(exc).__name__}: {exc}")
            # One step against `close` and `steer`: each meets a live execution or finds it over.
            with self._ending:
                answer = "cancelled" if session.cancelled else end
                sent = self._next(session)
                session.execution_live = sent is not None
                session.require_resume = False
                session.images = sent.images if sent is not None else ()
                session.turn = sent.turn if sent is not None else None
                session.steerable = False
                session.dropped.clear()
                answer_with(answer)
                if sent is not None:  # answered: no late `$/cancel_request` can stop the next one
                    session.cancelled = False
                closed = session.closed
        if closed:
            self._by_id.pop(session.acp_id, None)
            session.settled()

    def _next(self, session: Session) -> prompt.Sent | None:
        """Settle the steer queue after a cancel, and take the prompt that goes on.

        A run with a resume point goes on with the last one, since it reads the others first;
        without one, the first starts a run and the others follow it there.

        Args:
            session: The session, whose execution has ended; the caller holds `_ending`.

        Returns:
            The prompt, off the queue. None when none waits, when no cancel ended the execution,
            and when the conversation or the connection is closing.
        """
        if not (session.cancelled and session.session_id and (session.dropped or session.waiting)):
            return None
        try:
            session_dir = session.layout(self.state_dir_for(session.cwd)).session_dir
            ipc_steer.demote_steer(session_dir)  # the run moves an entry into its slot to read it
            queued = {entry.message_id for entry in ipc_steer.queued_steers(session_dir)}
            for message_id in queued & session.dropped:
                ipc_steer.withdraw_steer(session_dir, message_id)
            if session.closed or self._closing:
                return None
            session.waiting = [sent for sent in session.waiting if sent.turn.message_id in queued]
            if not session.waiting:
                return None
            index = -1 if (session_dir / "loop_state.json").is_file() else 0
            ipc_steer.withdraw_steer(session_dir, session.waiting[index].turn.message_id)
            return session.waiting.pop(index)
        except OSError as exc:  # the cancelled prompt must still be answered
            print(f"[agent6] no queued prompt started: {exc}", file=sys.stderr)
            return None

    def steer(
        self,
        session: Session,
        text: str,
        *,
        turn: prompt.Turn,
        images: tuple[operator_images.EncodedImage, ...] = (),
    ) -> bool:
        """Queue a prompt behind the session's live execution (`prompt.steer`).

        Args:
            session: The session the prompt came on.
            text: The prompt, as `prompt.words` joined it.
            turn: How the turn reaches the editor.
            images: The prompt's image blocks, as `prompt.image_blocks` read them.

        Returns:
            False when no execution is live, so that the prompt starts one.

        Raises:
            RpcError: The live execution cannot take the prompt.
            ConfigError: The config that enables a skill does not load.
        """
        with self._ending:
            if not session.is_running():
                return False
            prompt.steer(
                session,
                self.state_dir_for(session.cwd),
                text,
                turn=turn,
                config_paths=self.config_paths,
                images=images,
            )
            return True

    def wait_for_executions(self, *, timeout_s: float) -> None:
        """Cancel live executions and let them finish before the process goes.

        A daemon worker torn down mid-git holds the repo locks and the session-dir pid.

        Args:
            timeout_s: One deadline across every join.
        """
        with self._ending:
            self._closing = True
        live = [s for s in self._by_id.values() if s.is_running()]
        for session in live:
            self.cancel(session)
        deadline = time.monotonic() + timeout_s
        for session in live:
            if session.thread is not None:
                session.thread.join(timeout=max(0.0, deadline - time.monotonic()))

    def cancel(self, session: Session, *, drop_waiting: bool = False) -> None:
        """Cut a model call in flight and end a running foreground command at once.

        What the run had not committed stays in the tree for the next prompt. The worker is
        the ACP server, so the cancel never waits for or signals it.

        Args:
            session: The session to cancel; nothing happens when no execution is in flight.
            drop_waiting: End every message sent so far that no execution has read, too.
        """
        with self._ending:
            if not session.is_running():
                return
            session.cancelled = True
            if drop_waiting:
                session.waiting.clear()
                session.dropped |= session.messages
                if session.turn is not None:  # its start row may not be read yet
                    session.dropped.add(session.turn.message_id)
            execution = session.execution_id
            if not execution:
                return
            session_dir = session.layout(self.state_dir_for(session.cwd)).session_dir
            # The runner rechecks cancellation on registration. A cancel creates no state.
            if not session_dir.is_dir():
                return
        out = stop.stop_session(session_dir, execution=execution, request_only=True)
        if not out.ok:
            # A notification has no reply: stderr is the one channel left.
            print(f"[agent6] {out.message}", file=sys.stderr)


def _cwd(params: dict[str, Any]) -> pathlib.Path:
    """Return the request's `cwd`.

    Args:
        params: The request's params.

    Returns:
        The path, existing or not.

    Raises:
        RpcError: It is missing or relative.
    """
    raw_cwd = params.get("cwd")
    if not isinstance(raw_cwd, str) or not pathlib.Path(raw_cwd).is_absolute():
        raise rpc.RpcError(rpc.INVALID_PARAMS, "cwd must be an absolute path")
    return pathlib.Path(raw_cwd)


def _recorded_rows(state_dir: pathlib.Path) -> list[listing.ListingRow]:
    """Return a repository's runs and their children, each once, in listing order.

    No reply has a field for the unmerged mark, so the rows are read without git.

    Args:
        state_dir: The repository's state dir.

    Returns:
        The rows.
    """
    dirs = listing.session_dirs(state_dir, (kinds.session_bucket(ACP_MODE),))
    return history.flat(listing.nested_rows(listing.summarize_session_dir(d) for d in dirs))


def _replays(params: dict[str, Any]) -> bool:
    """Return whether the request asks for the conversation to be replayed from its start.

    Args:
        params: The `session/resume` params.

    Returns:
        False without a `replayFrom` cursor.

    Raises:
        RpcError: The cursor is malformed, or of a type other than `start`.
    """
    cursor = params.get("replayFrom")
    if cursor is None:
        return False
    if not json_shape.is_object(cursor) or cursor.get("type") != "start":
        raise rpc.RpcError(
            rpc.INVALID_PARAMS, 'replayFrom must be {"type": "start"}: agent6 replays from there'
        )
    return True


def _check_editor_extras(params: dict[str, Any], *, preview: bool = False) -> None:
    """Check workspace roots and the editor server list's shape.

    Args:
        params: The request's params.
        preview: Only session opens take servers.

    Raises:
        RpcError: Malformed lists, extra roots or servers on a preview.
    """
    servers = params.get("mcpServers")
    if servers is not None and not json_shape.is_array(servers):
        raise rpc.RpcError(rpc.INVALID_PARAMS, "mcpServers must be a list")
    if servers and preview:
        raise rpc.RpcError(rpc.INVALID_PARAMS, "omit mcpServers from session/options")
    additional = params.get("additionalDirectories")
    if additional is not None and not json_shape.is_array(additional):
        raise rpc.RpcError(rpc.INVALID_PARAMS, "additionalDirectories must be a list")
    if additional:
        raise rpc.RpcError(
            rpc.INVALID_PARAMS,
            "agent6 does not support additionalDirectories; remove them from this session",
        )

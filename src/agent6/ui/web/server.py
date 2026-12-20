# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""Serve the web page and its JSON and SSE endpoints from a stdlib threading server.

The GET endpoints return the wire form `agent6 attach --json` prints; the SSE streams
push a fresh snapshot on each change. The server binds loopback by default (a
non-loopback bind is opt-in under `[web]`), renders folded read state, drives the
`agent6.sessions.ipc` contracts, serves no secret and executes no arbitrary input.
State routes require the sign-in token (`auth`) as a bearer header. The opt-in `/metrics`
route requires the secret itself as a bearer header.
"""

from __future__ import annotations

import functools
import http.server
import ipaddress
import json
import os
import pathlib
import socket
import sys
import threading
from collections.abc import Callable
from typing import Any, Literal, override
from urllib import parse

import pydantic

from agent6 import __version__, errors, grammar, json_input, json_shape, kinds, pack
from agent6.app.session import setup as session_setup
from agent6.config import layer, provider_templates, surface_config, validation, write_entries
from agent6.machine import schema
from agent6.sessions import process
from agent6.ui import directive_completion, operator_images, parallel_preview, spawn
from agent6.ui.telemetry import export
from agent6.ui.web import (
    actions,
    auth,
    files_edit,
    files_preview,
    git_model,
    model,
    page,
    question_sets,
    review_routes,
    sse,
)
from agent6.vcs.git import policy as git_policy
from agent6.viewmodel import questions, wire

# The typed bodies are a few strings; an uncapped Content-Length would buffer arbitrary bytes.
_MAX_BODY_BYTES = 1 << 20
# A message's images: 4 MiB of them as base64, beside the megabyte of text.
_MAX_IMAGE_BODY_BYTES = _MAX_BODY_BYTES + operator_images.ENCODED_TOTAL_MAX
# The verbs under `/api/session/<id>/` whose body may carry images.
_IMAGE_VERBS = ("resume", "steer")
# The public routes hold no state: the page shell, static assets and sign-in.
PUBLIC_GET = frozenset(
    {"/", "/favicon.svg", "/icon.svg", "/manifest.webmanifest", "/service_worker.js"}
)
PUBLIC_POST = frozenset({"/api/login"})
# The views and verbs under `/api/session/<id>/` that start git in this process, "" the run's
# own view; the rest start none, or start the CLI, which loads its own config.
_SESSION_GIT_VIEWS = frozenset({"", "diff", "events", "merge", "receipt"})
_SESSION_GIT_VERBS = frozenset({"fork", "merge", "undo"})
_DRAFT_GIT_VIEWS = frozenset({"diff", "events"})
_FILES_PREVIEW_PATHS = frozenset(
    {
        "/api/files/preview",
        "/api/files/preview/answers",
        "/api/files/preview/close",
        "/api/files/preview/remote",
        "/api/files/preview/renew",
        "/api/files/preview/scripts",
    }
)


def _config_invalid(action: str, exc: validation.ConfigError) -> str:
    """Return the config page's refusal for a config that does not load, in the TUI's words."""
    return (
        f"Config is invalid, so it can't be {action}. Run `agent6 config fix` in a terminal"
        f" to drop invalid entries, then try again.\n{exc}"
    )


def _body_limit(path: str) -> int:
    """Return the most bytes a POST to the path may carry."""
    if path == "/api/files/text":
        return files_edit.MAX_BODY_BYTES
    parts = path.strip("/").split("/")
    session_verb = parts[3] if parts[:2] == ["api", "session"] and len(parts) == 4 else ""
    carries_images = path == "/api/session/new" or session_verb in _IMAGE_VERBS
    return _MAX_IMAGE_BODY_BYTES if carries_images else _MAX_BODY_BYTES


class _Body(pydantic.BaseModel):
    """A typed POST body; an extra key is refused so a misspelled field fails loudly."""

    model_config = pydantic.ConfigDict(extra="forbid")


class ImageBody(_Body):
    """One image sent with a message, inline.

    Attributes:
        media_type: The image's type as the browser read it.
        data: The image's bytes in base64.
    """

    media_type: str
    data: str


def _encoded(images: list[ImageBody]) -> list[operator_images.EncodedImage]:
    """Return a body's images as the intake takes them."""
    return [(image.media_type, image.data) for image in images]


class NewWorkBody(_Body):
    """The `/api/session/new` body: a session of `mode` on `task`, under a preset and a model.

    Attributes:
        mode: The session mode to start.
        task: The operator's task text; empty only with `seed_from` or `images`.
        preset: The preset override, empty for configured selection.
        model: The provider/model override, empty for configured selection.
        worktree: Work in a new git worktree (`run --worktree`); run mode only.
        seed_from: The session whose context seeds the run (`run --from`); a plan becomes
            the task when `task` is empty.
        max_usd: The metered spend ceiling (`--max-usd`), or null for the config's.
        images: The images sent with the task; a run's or a plan's task carries them.
    """

    mode: str
    task: str
    preset: str = ""
    model: str = ""
    worktree: bool = False
    seed_from: str = ""
    max_usd: float | None = None
    images: list[ImageBody] = []


class ParallelPreviewBody(_Body):
    """A composer draft to parse without dispatching its tasks.

    Attributes:
        text: The unsent text.
        preset: The selected preset override.
        session_id: The run to steer or resume. An empty id starts new work.
    """

    text: str
    preset: str = ""
    session_id: str = ""


class SteerBody(_Body):
    """A steer body.

    Attributes:
        text: The instruction.
        state: For a machine, the state dir the prompt was rendered from; "" is the newest.
        images: The images sent with the instruction; a session's ordinary steer carries them.
    """

    text: str = ""
    state: str = ""
    images: list[ImageBody] = []


class ApproveBody(_Body):
    """An approval answer.

    Attributes:
        id: The prompt's id.
        answer: The operator's literal choice.
            The asking side decides what a session answer grants.
        state: For a machine, the state dir the prompt was rendered from; "" is the newest.
    """

    id: str
    answer: Literal["yes", "no", "session", "session-deny", "deny-unlisted"]
    state: str = ""


class AnswerBody(_Body):
    """An `ask_user` answer: one entry per question, by index.

    Attributes:
        id: The question prompt identifier.
        answers: One answer per question in prompt order.
        state: The machine execution directory, empty to select the newest.
        images: Refused when present: an answer is text.
    """

    id: str
    answers: list[str]
    state: str = ""
    images: list[ImageBody] = []


class DraftBody(_Body):
    """An `ask_user` draft: the operator's unsent answers, one entry per question, by index.

    Attributes:
        id: The question prompt identifier.
        draft: One entry per question in prompt order, "" for one not drafted.
        state: The machine execution directory, empty to select the newest.
    """

    id: str
    draft: list[str]
    state: str = ""


class MergeBody(_Body):
    """A merge body; an empty method takes the config's.

    Attributes:
        method: The merge method override, empty to use config.
    """

    method: str = ""


class PruneBody(_Body):
    """A prune body; `delete_squashed` is the CLI's own opt-in flag.

    Attributes:
        delete_squashed: Whether to delete branches confirmed squash-merged by their manifests.
    """

    delete_squashed: bool = False


class StopBody(_Body):
    """A stop body; `after_turn` lets the current turn's results and auto-commit land.

    Attributes:
        after_turn: Whether to let the current turn finish before stopping.
    """

    after_turn: pydantic.StrictBool = False


class ResumeBody(_Body):
    """A resume body; each empty field means as the run recorded.

    Attributes:
        text: The continuation instruction, empty to continue without new work.
        preset: The preset override, empty to use the recorded selection.
        model: The provider/model override, empty to use the recorded selection.
        merge: The branch to merge into the run's work before its first turn, empty for none.
        images: The images sent with the instruction.
    """

    text: str = ""
    preset: str = ""
    model: str = ""
    merge: str = ""
    images: list[ImageBody] = []


class MachineCreateBody(_Body):
    """A `machine create` body.

    Attributes:
        task: The machine-authoring task.
    """

    task: str


class MachineRunBody(_Body):
    """A `machine run` body naming a listed machine file.

    Attributes:
        file: The path of a listed machine definition.
        restart: Archive the stopped instance before the run.
    """

    file: str
    restart: pydantic.StrictBool = False


class MachinePokeBody(_Body):
    """A poke body; a JSON `data` payload wins over a `message` string.

    Attributes:
        message: The text message, used when data is null.
        data: The JSON message payload, or null to use message.
    """

    message: str = ""
    data: Any = None


class EntryBody(_Body):
    """The add-entry form's table, name and string fields.

    Attributes:
        table: The named config table's dotted path.
        name: The entry name.
        fields: Entry field values as strings.
        repo: Whether to write repo config rather than global config.
    """

    table: str
    name: str
    fields: dict[str, str]
    repo: bool = False


class EntryRemoveBody(_Body):
    """The entry, preset and layer named in the removal confirmation.

    Attributes:
        table: The named config table's dotted path.
        name: The entry to remove.
        preset: The confirmed preset name, or an empty string for no preset.
        repo: Whether to remove from repo config rather than global config.
    """

    table: str
    name: str
    preset: str
    repo: bool


class ReviewerBody(_Body):
    """The add-reviewer form's four fields and save target.

    Attributes:
        focus: The reviewer's required focus text.
        model: A provider/model route, empty to inherit the reviewer role.
        effort: The reasoning effort override, empty for the default.
        temperature: The sampling temperature as text, empty for the default.
        repo: Whether to write repo config rather than global config.
    """

    focus: str
    model: str = ""
    effort: str = ""
    temperature: str = ""
    repo: bool = False


class RemoveReviewerBody(_Body):
    """Remove a reviewer only from the roster and destination the operator confirmed.

    Attributes:
        index: The zero-based reviewer position to remove.
        repo: Whether to write repo config rather than global config.
        preset: The selected preset, or an empty string for no preset.
        expected: The ordered reviewers and the source shown when confirming.
    """

    index: int = pydantic.Field(strict=True, ge=0)
    repo: bool
    preset: str
    expected: write_entries.ReviewerSnapshot


class LoginBody(_Body):
    """A sign-in body: the secret as typed, normalized before it is compared.

    Attributes:
        secret: The server secret as typed, normalized before comparison.
    """

    secret: str


class PresetBody(_Body):
    """A preset table to create or remove.

    Attributes:
        name: The preset name.
        repo: Whether to create it in the repo config rather than the global one.
    """

    name: str
    repo: bool = False


class FixManyBody(_Body):
    """A Fix of several findings, or of every open one without a queued Fix.

    Attributes:
        finding_ids: The findings to fix, in order; empty with `all_open`.
        all_open: Fix every open finding without a queued Fix.
        request_id: The caller's retry identity.
        resume: Whether the operator confirmed resuming an idle session to fix.
    """

    finding_ids: tuple[str, ...] = ()
    all_open: bool = False
    request_id: str
    resume: bool = False


class GitPathsBody(_Body):
    """Files for a Git page stage or unstage.

    Attributes:
        paths: The repo-relative paths, at least one.
    """

    paths: tuple[str, ...] = pydantic.Field(min_length=1)


class GitPathBody(_Body):
    """One tracked file for a Git page discard.

    Attributes:
        path: The repo-relative path.
    """

    path: str


class GitCommitBody(_Body):
    """A Git page commit of the index.

    Attributes:
        message: The commit message.
    """

    message: str


class GitBranchBody(_Body):
    """A Git page branch to create or switch to.

    Attributes:
        name: The branch name.
        start_point: For a new branch, the revision to cut from; "" is HEAD.
    """

    name: str
    start_point: str = ""


class GitFetchBody(_Body):
    """A Git page fetch from one remote.

    Attributes:
        remote: The remote's name.
        pull: A pull request's number: its `refs/pull/<n>/head` lands at `<remote>/pr/<n>`.
            None fetches the remote's branches.
    """

    remote: str
    pull: int | None = pydantic.Field(default=None, ge=1)


class ConfigSetBody(_Body):
    """A config write; `unset` removes the key from the target layer instead.

    Attributes:
        key: The dotted config key.
        value: The string value parsed by the config writer.
        repo: Whether to write repo config rather than global config.
        unset: Whether to remove the setting instead of assigning value.
    """

    key: str
    value: str = ""
    repo: bool = False
    unset: bool = False


def _validation_message(exc: pydantic.ValidationError) -> str:
    """Return the failed fields as one line (`task: field required`)."""
    clauses: list[str] = []
    for err in exc.errors():
        field = ".".join(str(part) for part in err["loc"]) or "body"
        msg = err["msg"]
        clauses.append(f"{field}: {msg[:1].lower()}{msg[1:]}")
    return "; ".join(clauses)


class WebServer(http.server.ThreadingHTTPServer):
    """The threading server, carrying the repo its handlers read from.

    It counts the browsers watching each run so the process registers as an
    answering front-end only while someone is looking.
    """

    daemon_threads = True
    allow_reuse_address = True

    def __init__(
        self,
        addr: tuple[str, int],
        cwd: pathlib.Path,
        target: str,
        config_paths: tuple[pathlib.Path, ...] = (),
        *,
        secret: str,
    ) -> None:
        super().__init__(addr, _Handler)
        self.cwd = cwd
        self.target = target
        self.config_paths = config_paths
        self.session_token = auth.session_token(secret)
        self.previews = files_preview.Store(cwd)
        self.question_folds = questions.Folds()
        self._pid_lock = threading.Lock()
        self._watch_counts: dict[str, int] = {}

    @override
    def handle_error(self, request: Any, client_address: Any) -> None:
        """Keep the stdlib traceback for every error but a client vanishing mid-request."""
        exc = sys.exc_info()[1]
        if isinstance(exc, (BrokenPipeError, ConnectionResetError)):
            return
        super().handle_error(request, client_address)

    def claim_session(self, session_dir: pathlib.Path) -> None:
        """Register as the run's answer front-end on its first viewer.

        The claim file is per process, so other front-ends are never displaced.

        Args:
            session_dir: The run's directory, or a machine's instance directory.
        """
        key = str(session_dir)
        with self._pid_lock:
            n = self._watch_counts.get(key, 0)
            if n == 0:
                process.register_frontend(session_dir, os.getpid())
            self._watch_counts[key] = n + 1

    def release_session(self, session_dir: pathlib.Path) -> None:
        """Drop the claim when the run's last viewer leaves.

        The count and the claim change under one lock, so a concurrent claim cannot
        interleave.

        Args:
            session_dir: The directory given to `claim_session`.
        """
        key = str(session_dir)
        with self._pid_lock:
            n = self._watch_counts.get(key, 1) - 1
            if n > 0:
                self._watch_counts[key] = n
                return
            self._watch_counts.pop(key, None)
            process.unregister_frontend(session_dir, os.getpid())


class _IPv6WebServer(WebServer):
    """The server bound to an IPv6 literal."""

    address_family = socket.AF_INET6


def _bind_host(host: str) -> str:
    """Return the socket bind address for a host, unbracketing an IPv6 literal."""
    stripped = host.strip()
    if stripped.startswith("[") and stripped.endswith("]"):
        return stripped[1:-1]
    return stripped


def _is_ipv6_literal(host: str) -> bool:
    """Return whether the host is an IPv6 literal."""
    try:
        return ipaddress.ip_address(_bind_host(host)).version == 6
    except ValueError:
        return False


def _display_host(host: str) -> str:
    """Return the host as a browser can open it; a wildcard bind shows loopback."""
    if host == "0.0.0.0":  # noqa: S104  # display only
        return "127.0.0.1"
    if host == "::":
        return "[::1]"
    return f"[{host}]" if _is_ipv6_literal(host) else host


def _create_web_server(
    host: str,
    port: int,
    cwd: pathlib.Path,
    target: str,
    config_paths: tuple[pathlib.Path, ...] = (),
    *,
    secret: str,
) -> WebServer:
    """Return a server bound to the host and port, IPv6 when the host is an IPv6 literal."""
    bind_host = _bind_host(host)
    server_cls: type[WebServer] = _IPv6WebServer if _is_ipv6_literal(bind_host) else WebServer
    return server_cls((bind_host, port), cwd, target, config_paths, secret=secret)


class _Handler(http.server.BaseHTTPRequestHandler):
    """One request's handler."""

    _streaming = False  # the SSE headers went out; an error is a frame now
    _pack_warning = ""
    _body_length = 0  # this request's Content-Length, parsed once per request
    protocol_version = "HTTP/1.1"
    # Seconds one socket read or one response write may block; an idle event stream is in neither.
    timeout = 60.0
    server: WebServer  # pyrefly: ignore[bad-override-mutable-attribute, uninitialized-instance-variable]  # narrows what BaseRequestHandler.__init__ sets

    @override
    def log_message(self, format: str, *args: Any) -> None:
        """Log nothing; the signature is the stdlib's."""

    @property
    def cwd(self) -> pathlib.Path:
        """The repository the server reads."""
        return self.server.cwd

    def _warn_pack(self, message: str) -> None:
        """Encode the warning for the signed-in viewer's response header."""
        self._pack_warning = parse.quote(message)

    @override
    def end_headers(self) -> None:
        """Return the pack warning once on the read that found it."""
        if self._pack_warning:
            self.send_header("X-Agent6-Pack-Warning", self._pack_warning)
            self._pack_warning = ""
        super().end_headers()

    @property
    def config_paths(self) -> tuple[pathlib.Path, ...]:
        """The `--config` files in command-line order."""
        return self.server.config_paths

    # -- routing --------------------------------------------------------------

    def _parse_body_length(self) -> bool:
        """Parse the request's one Content-Length, or send 400 and close the connection.

        Two values, or one that is not a plain decimal (`1_0`, `+2` and non-ASCII
        digits pass `int()`), leave the framing ambiguous. A length has at most 19 digits,
        the most a signed 64-bit byte count prints.

        Returns:
            Whether the header parsed.
        """
        lengths: list[str] = self.headers.get_all("Content-Length", [])
        raw = "0" if not lengths else (lengths[0].strip() if len(lengths) == 1 else "")
        if not (raw.isascii() and raw.isdigit() and len(raw) <= 19):
            self.close_connection = True
            self._send_json({"error": "bad Content-Length"}, status=400)
            return False
        self._body_length = int(raw)
        return True

    @override
    def send_error(self, code: int, message: str | None = None, explain: str | None = None) -> None:
        """Keep preview refusals sandboxed even for unsupported HTTP methods."""
        if parse.unquote(parse.urlsplit(getattr(self, "path", "")).path).startswith("/preview/"):
            self.close_connection = True
            self._send_bytes(
                files_preview.REFUSAL.encode(), "text/plain; charset=utf-8", status=403
            )
        else:
            super().send_error(code, message, explain)

    def do_GET(self) -> None:
        """Route a GET; the method name is the stdlib's dispatch contract.

        Raises:
            TimeoutError: The socket stalled past `timeout`; the stdlib handler drops the
                connection.
        """
        path = parse.unquote(parse.urlsplit(self.path).path)
        if not self._parse_body_length():
            return
        if self._body_length:
            # A GET body is never read; on keep-alive it would parse as the next request.
            self.close_connection = True
            self._send_json({"error": "a GET carries no body"}, status=400)
            return
        try:
            if path.startswith("/preview/"):
                self._route_preview(path)
            elif path == "/metrics":
                self._send_metrics()
            elif path not in PUBLIC_GET and not self._signed_in():
                self._send_sign_in_required()
            else:
                self._route(path)
        except errors.PackError as exc:
            self._send_json({"error": str(exc)}, status=409)
        except (BrokenPipeError, ConnectionResetError):
            pass  # client went away mid-response
        except TimeoutError:
            raise
        except Exception as exc:  # one bad request never takes the server down
            if self._streaming:
                # The status line went out; a second one would land inside the event body.
                self._sse_send({"type": "error", "error": str(exc)})
            else:
                self._send_json({"error": str(exc)}, status=500)

    def do_POST(self) -> None:
        """Route a POST; the method name is the stdlib's dispatch contract.

        Raises:
            TimeoutError: The socket stalled past `timeout`; the stdlib handler drops the
                connection.
        """
        path = parse.unquote(parse.urlsplit(self.path).path)
        # Parsed first: a bad header meets one refusal before anything is read.
        if not self._parse_body_length():
            return
        try:
            if self.headers.get("Transfer-Encoding"):
                # Only Content-Length bodies are read; a chunked one would sit unread.
                self.close_connection = True
                self._send_json({"error": "chunked bodies are not supported"}, status=411)
                return
            limit = _body_limit(path)
            if self._body_length > limit:
                self.close_connection = True
                self._send_json({"error": f"body larger than {limit} bytes"}, status=413)
                return
            if path.startswith("/preview/"):
                self._preview_form(path)
                return
            if path not in PUBLIC_POST and not self._signed_in():
                self.close_connection = True
                self._send_sign_in_required()
                return
            self._route_post(path)
        except (BrokenPipeError, ConnectionResetError):
            pass
        except TimeoutError:
            raise
        except pydantic.ValidationError as exc:
            # The body was read, so the framing is intact and the connection may stay open.
            self._send_json({"error": _validation_message(exc)}, status=400)
        except files_preview.PreviewError as exc:
            self.close_connection = True
            self._send_bytes(str(exc).encode(), "text/plain; charset=utf-8", status=exc.status)
        except ValueError as exc:
            # Not JSON or not an object; the body was consumed, so the connection may stay open.
            self._send_json({"error": f"bad request: {exc}"}, status=400)
        except Exception as exc:  # one bad request never takes the server down
            # The body may be unread; a keep-alive reuse would parse it as the next request.
            self.close_connection = True
            self._send_json({"error": str(exc)}, status=500)

    def _send_metrics(self) -> None:
        """Serve a fresh Prometheus reading with the web opt-in and a bearer secret."""
        config = layer.load_effective(self.cwd, self.config_paths).config
        if not config.web.metrics_route:
            self._send_json({"error": "not found: /metrics"}, status=404)
            return
        scheme, _, secret = (self.headers.get("Authorization") or "").strip().partition(" ")
        if scheme.lower() != "bearer" or not auth.token_matches(
            auth.session_token(secret), self.server.session_token
        ):
            self._send_json(
                {"error": "metrics requires Authorization: Bearer <secret> with the web secret"},
                status=401,
            )
            return
        self._send_bytes(
            export.prometheus_text(self.cwd).encode("utf-8"),
            "text/plain; version=0.0.4; charset=utf-8",
        )

    def _signed_in(self) -> bool:
        """Return whether the request carries the token a sign-in with the secret answered.

        The token rides a header the page adds, never a cookie: a browser sends a cookie to
        every port of the host, so a page a jailed command serves on another port would get
        it; a cross-origin page cannot add the header without a preflight this server never
        answers.

        Returns:
            True when the header is `Bearer <token>`.
        """
        return auth.bearer_matches(self.headers.get("Authorization"), self.server.session_token)

    def _send_sign_in_required(self) -> None:
        """Send 401; `login` tells the page to show its sign-in form.

        Attributes:
            error: The authentication refusal reason.
            login: Whether the client must sign in.
        """
        error = "not signed in: this server needs the secret `agent6 web` printed (POST /api/login)"
        self._send_json({"error": error, "login": True}, status=401)

    def _read_body(self) -> dict[str, Any]:
        """Read the request body as a JSON object.

        Returns:
            The object; empty for an empty body.

        Raises:
            ValueError: The body is not a JSON object.
        """
        n = self._body_length
        raw = self.rfile.read(n) if n > 0 else b""
        if not raw:
            return {}
        obj = json_input.loads(raw)
        if not json_shape.is_object(obj):
            raise ValueError("request body must be a JSON object")
        return obj

    def _route_post(self, path: str) -> None:  # noqa: PLR0911
        """Dispatch a POST by path.

        Attributes:
            message: The action's result text.
            draft: The machine-authoring draft identifier.

        Args:
            path: The requested route path.
        """
        parts = path.strip("/").split("/")
        if path == "/api/login":
            self._login()
            return
        if path in _FILES_PREVIEW_PATHS:
            self._preview_action(path)
            return
        if path == "/api/files/text":
            self._route_file_text(write=True)
            return
        if path.startswith("/api/git/"):
            self._under_git_policy(
                functools.partial(self._route_git_post, path.removeprefix("/api/git/"))
            )
            return
        if path in ("/api/parallel_preview", "/api/session/new"):
            self._route_composer_post(path)
            return
        if path in ("/api/sessions/prune", "/api/sessions/remove_asks"):
            self._route_sessions_post(path)
            return
        if path in (
            "/api/config",
            "/api/config/entry",
            "/api/config/entry/remove",
            "/api/config/preset",
            "/api/config/preset/remove",
            "/api/config/reviewer",
            "/api/config/reviewer/remove",
        ):
            self._route_config_post(path)
            return
        if path == "/api/machine/create":
            body = MachineCreateBody.model_validate(self._read_body())
            draft, err = actions.spawn_machine_create(self.cwd, body.task, self.config_paths)
            self._ok_or_err(draft is not None, {"draft": draft}, err)
            return
        if path == "/api/machine/run":
            body = MachineRunBody.model_validate(self._read_body())
            ok, msg = actions.spawn_machine_run(
                self.cwd, body.file, self.config_paths, restart=body.restart
            )
            self._ok_or_err(ok, {"message": msg}, msg)
            return
        if len(parts) in (5, 6) and parts[:2] == ["api", "session"] and parts[3] == "findings":
            self._route_findings_post(parts[2], parts[4:])
            return
        if len(parts) == 4 and parts[0] == "api" and parts[1] == "session":
            self._route_session_post(parts[2], parts[3])
            return
        if len(parts) == 4 and parts[0] == "api" and parts[1] == "machine":
            self._route_machine_post(parts[2], parts[3])
            return
        self._post_not_found(f"not found: {path}")

    def _route_composer_post(self, path: str) -> None:
        """Preview a composer draft or start it as new work.

        Attributes:
            session_id: The session created by new work.
            preview: The requested tasks and attempts, or the reason the draft cannot start.

        Args:
            path: The requested route path.
        """
        if path == "/api/parallel_preview":
            draft = ParallelPreviewBody.model_validate(self._read_body())
            preview = parallel_preview.describe(
                draft.text,
                self.cwd,
                self.config_paths,
                preset=draft.preset,
                new_work=not draft.session_id,
                session_dir=model.session_dir_for(self.cwd, draft.session_id)
                if draft.session_id
                else None,
            )
            self._send_json({"preview": preview.text if preview is not None else ""})
            return
        body = NewWorkBody.model_validate(self._read_body())
        session_dir, message = spawn.spawn_new_work(
            self.cwd,
            body.mode,
            body.task,
            preset=body.preset,
            model=body.model,
            options=spawn.RunOptions(
                worktree=body.worktree, seed_from=body.seed_from, max_usd=body.max_usd
            ),
            config_paths=self.config_paths,
            images=_encoded(body.images),
        )
        session_id = session_dir.name if session_dir is not None else None
        payload = {"session_id": session_id}
        if session_id and message:
            payload["message"] = message
        self._ok_or_err(session_id is not None, payload, message)

    def _route_findings_post(self, session_id: str, rest: list[str]) -> None:
        """Dispatch a finding action: `<finding-id>/<action>`, or `fix` for several findings."""
        session_dir = model.session_dir_for(self.cwd, session_id)
        if session_dir is None:
            self._post_not_found(f"no session {session_id!r}")
            return
        if rest == ["fix"]:
            body = FixManyBody.model_validate(self._read_body())
            status, payload = review_routes.fix_many(
                self.cwd,
                session_dir,
                body.finding_ids,
                all_open=body.all_open,
                request_id=body.request_id,
                resume=body.resume,
                config_paths=self.config_paths,
            )
        elif len(rest) == 2:
            status, payload = review_routes.act(
                self.cwd, session_dir, rest[0], rest[1], self._read_body(), self.config_paths
            )
        else:
            self._post_not_found(f"not found: /api/session/{session_id}/findings/{'/'.join(rest)}")
            return
        self._send_json(payload, status=status)

    def _route_sessions_post(self, path: str) -> None:
        """Dispatch the session-store maintenance writes."""
        if path == "/api/sessions/remove_asks":
            self._read_body()  # drains the body for keep-alive framing
            ok, msg = actions.remove_asks(self.cwd, self.config_paths)
        else:
            body = PruneBody.model_validate(self._read_body())
            ok, msg = actions.prune_sessions(
                self.cwd, delete_squashed=body.delete_squashed, config_paths=self.config_paths
            )
        self._ok_or_err(ok, {"message": msg}, msg)

    def _under_git_policy(self, route: Callable[[], None]) -> None:
        """Run a route under the git policy this request's config gives, as a run's setup does.

        A config that does not load answers 422 with its error, and the route does not run.
        An event stream keeps the policy it started with for the stream's life.

        Args:
            route: The route; its git runs on this thread.
        """
        try:
            cfg = layer.load_effective(self.cwd, self.config_paths).config
        except validation.ConfigError as exc:
            if self.command == "POST":
                # The route reads the body; left unread, it would parse as the next request.
                self.close_connection = True
            self._send_json({"error": str(exc)}, status=422)
            return
        with git_policy.use(session_setup.git_ops_policy(cfg)):
            route()

    def _route_git_post(self, sub: str) -> None:
        """Dispatch a Git page write; a live session answers 409, git's own refusal 422.

        Attributes:
            message: The one-line outcome.
            sha: The commit a `commit` created.

        Args:
            sub: The verb after `/api/git/`.
        """
        body = self._read_body()
        cwd = self.cwd
        try:
            if sub == "stage":
                payload = {"message": git_model.stage(cwd, GitPathsBody.model_validate(body).paths)}
            elif sub == "unstage":
                payload = {
                    "message": git_model.unstage(cwd, GitPathsBody.model_validate(body).paths)
                }
            elif sub == "discard":
                payload = {"message": git_model.discard(cwd, GitPathBody.model_validate(body).path)}
            elif sub == "commit":
                payload = git_model.commit(cwd, GitCommitBody.model_validate(body).message)
            elif sub == "branch":
                branch = GitBranchBody.model_validate(body)
                payload = {"message": git_model.create_branch(cwd, branch.name, branch.start_point)}
            elif sub == "switch":
                name = GitBranchBody.model_validate(body).name
                payload = {"message": git_model.switch(cwd, name)}
            elif sub == "fetch":
                wanted = GitFetchBody.model_validate(body)
                payload = {"message": git_model.fetch(cwd, wanted.remote, wanted.pull)}
            else:
                self._send_json({"error": f"not found: /api/git/{sub}"}, status=404)
                return
        except git_model.GitWriteRefusedError as exc:
            self._send_json({"ok": False, "error": str(exc)}, status=409)
            return
        except git_model.GitRequestError as exc:
            self._send_json({"ok": False, "error": str(exc)}, status=422)
            return
        except errors.GitError as exc:
            # A read before the write's guard; the write's own failure is a GitRequestError.
            self._send_json({"ok": False, "error": exc.safe_message}, status=422)
            return
        self._send_json({"ok": True, **payload})

    def _route_config_post(self, path: str) -> None:
        """Dispatch config leaf, entry and roster writes; an invalid config answers 422."""
        try:
            ok, msg = self._config_write(path)
        except validation.ConfigError as exc:
            self._send_json({"ok": False, "error": _config_invalid("saved", exc)}, status=422)
            return
        self._ok_or_err(ok, {"message": msg}, msg)

    def _config_write(self, path: str) -> tuple[bool, str]:
        """Return a config write's outcome: whether it landed, and its message."""
        if path == "/api/config/entry":
            body = EntryBody.model_validate(self._read_body())
            ok, msg = actions.add_entry(
                self.cwd,
                body.table,
                body.name,
                body.fields,
                repo=body.repo,
                config_paths=self.config_paths,
            )
        elif path == "/api/config/entry/remove":
            body = EntryRemoveBody.model_validate(self._read_body())
            ok, msg = actions.remove_entry(
                self.cwd,
                body.table,
                body.name,
                preset=body.preset,
                repo=body.repo,
                config_paths=self.config_paths,
            )
        elif path == "/api/config/reviewer":
            rb = ReviewerBody.model_validate(self._read_body())
            ok, msg = actions.add_reviewer(
                self.cwd,
                rb.model_dump(exclude={"repo"}),
                repo=rb.repo,
                config_paths=self.config_paths,
            )
        elif path == "/api/config/reviewer/remove":
            removal = RemoveReviewerBody.model_validate(self._read_body())
            ok, msg = actions.remove_reviewer(
                self.cwd,
                removal.index,
                repo=removal.repo,
                preset=removal.preset,
                expected=removal.expected,
                config_paths=self.config_paths,
            )
        elif path == "/api/config/preset":
            pb = PresetBody.model_validate(self._read_body())
            ok, msg = actions.add_preset(self.cwd, pb.name, repo=pb.repo)
        elif path == "/api/config/preset/remove":
            pb = PresetBody.model_validate(self._read_body())
            ok, msg = actions.remove_preset(self.cwd, pb.name)
        else:
            body = ConfigSetBody.model_validate(self._read_body())
            if body.unset:
                ok, msg = actions.unset_config(
                    self.cwd, body.key, repo=body.repo, config_paths=self.config_paths
                )
            else:
                ok, msg = actions.set_config(
                    self.cwd, body.key, body.value, repo=body.repo, config_paths=self.config_paths
                )
        return ok, msg

    def _login(self) -> None:
        """Answer a sign-in: the token for the server's secret, 403 for any other.

        Attributes:
            ok: Whether the secret was accepted.
            error: The refusal reason on a failed login.
            token: The bearer token on a successful login.
        """
        body = LoginBody.model_validate(self._read_body())
        token = self.server.session_token
        if not auth.token_matches(auth.session_token(body.secret), token):
            refusal = "that is not the secret this `agent6 web` was started with"
            self._send_json({"ok": False, "error": refusal}, status=403)
            return
        self._send_json({"ok": True, "token": token})

    def _post_not_found(self, message: str) -> None:
        """Send 404 for a POST whose body was never read, closing the connection."""
        self.close_connection = True
        self._send_json({"error": message}, status=404)

    def _route_session_post(self, session_id: str, verb: str) -> None:
        """Dispatch `/api/session/<id>/<verb>`."""
        if model.session_dir_for(self.cwd, session_id) is None:
            self._post_not_found(f"no session {session_id!r}")
            return
        if verb in _SESSION_GIT_VERBS:
            self._under_git_policy(functools.partial(self._session_git_verb, session_id, verb))
            return
        if verb == "steer":
            body = SteerBody.model_validate(self._read_body())
            ok, msg = actions.steer(
                self.cwd,
                session_id,
                body.text,
                config_paths=self.config_paths,
                images=_encoded(body.images),
            )
        elif verb == "approve":
            ab = ApproveBody.model_validate(self._read_body())
            ok, msg = actions.approve(self.cwd, session_id, ab.id, ab.answer)
        elif verb in ("answer", "draft"):
            ok, msg = self._question_post(session_id, verb)
        elif verb == "resume":
            rb = ResumeBody.model_validate(self._read_body())
            ok, msg = actions.resume_run(
                self.cwd,
                session_id,
                rb.text,
                preset=rb.preset,
                route=rb.model,
                merge=rb.merge,
                config_paths=self.config_paths,
                images=_encoded(rb.images),
            )
        elif verb == "stop":
            sb = StopBody.model_validate(self._read_body())
            ok, msg = actions.stop_run(self.cwd, session_id, after_turn=sb.after_turn)
        elif verb == "compact":
            self._read_body()
            ok, msg = actions.compact_run(self.cwd, session_id)
        elif verb == "clear":
            self._read_body()
            ok, msg = actions.steer(self.cwd, session_id, "/clear")
        elif verb == "remove":
            self._read_body()
            ok, msg = actions.remove_session(self.cwd, session_id, self.config_paths)
        elif verb == "review":
            self._read_body()
            payload, err = actions.review_run(self.cwd, session_id, self.config_paths)
            self._ok_or_err(payload is not None, payload or {}, err)
            return
        else:
            self._post_not_found(f"not found: run/{session_id}/{verb}")
            return
        self._ok_or_err(ok, {"message": msg}, msg)

    def _question_post(self, session_id: str, verb: str) -> tuple[bool, str]:
        """Send the answers to a pending question set, or save them as its draft.

        Args:
            session_id: The run.
            verb: `answer` sends; `draft` saves the unsent answers.

        Returns:
            Whether the write landed, and the note or the refusal.
        """
        if verb == "draft":
            db = DraftBody.model_validate(self._read_body())
            return actions.save_question_draft(self.cwd, session_id, db.id, db.draft)
        qb = AnswerBody.model_validate(self._read_body())
        if qb.images:
            return False, "an answer takes no image; send the image as an instruction"
        return actions.answer_question(self.cwd, session_id, qb.id, qb.answers)

    def _session_git_verb(self, session_id: str, verb: str) -> None:
        """Merge, undo or fork a run, each starting git in this process."""
        if verb == "merge":
            self._post_merge(session_id)
            return
        self._read_body()
        payload, err = (
            actions.undo_session(self.cwd, session_id, self.config_paths)
            if verb == "undo"
            else actions.fork_run(self.cwd, session_id, self.config_paths)
        )
        self._ok_or_err(payload is not None, payload or {}, err)

    def _route_machine_post(self, name: str, verb: str) -> None:
        """Dispatch `/api/machine/<name>/<verb>`."""
        if model.machine_dir_for(self.cwd, name) is None:
            self._post_not_found(f"no machine {name!r}")
            return
        if verb == "poke":
            pb = MachinePokeBody.model_validate(self._read_body())
            ok, msg = actions.machine_poke(self.cwd, name, data=pb.data, message=pb.message)
        elif verb == "stop":
            self._read_body()
            ok, msg = actions.machine_stop(self.cwd, name)
        elif verb == "steer":
            body = SteerBody.model_validate(self._read_body())
            ok, msg = actions.machine_steer(self.cwd, name, body.text, state=body.state)
        elif verb == "approve":
            ab = ApproveBody.model_validate(self._read_body())
            ok, msg = actions.machine_approve(self.cwd, name, ab.id, ab.answer, state=ab.state)
        elif verb == "answer":
            qb = AnswerBody.model_validate(self._read_body())
            ok, msg = actions.machine_answer(self.cwd, name, qb.id, qb.answers, state=qb.state)
        elif verb == "draft":
            db = DraftBody.model_validate(self._read_body())
            ok, msg = actions.machine_save_draft(self.cwd, name, db.id, db.draft, state=db.state)
        else:
            self._post_not_found(f"not found: machine/{name}/{verb}")
            return
        self._ok_or_err(ok, {"message": msg}, msg)

    def _post_merge(self, session_id: str) -> None:
        """Merge the run; a conflict the run can resolve is a 422 naming the branch to merge in.

        Attributes:
            ok: Whether the merge succeeded or had nothing to merge.
            message: What the merge said when it did.
            error: What the merge said when it did not.
            resume_merge: The branch a resume merges into the run's work to resolve a conflict;
                present only on a conflict in a run with its own worktree.

        Args:
            session_id: The run.
        """
        body = MergeBody.model_validate(self._read_body())
        end, msg = actions.merge_run(
            self.cwd, session_id, body.method, config_paths=self.config_paths
        )
        if end.resolve_with:
            self._send_json(
                {"ok": False, "error": msg, "resume_merge": end.resolve_with}, status=422
            )
        else:
            self._ok_or_err(end.code == 0, {"message": msg}, msg)

    def _ok_or_err(self, ok: bool, payload: dict[str, Any], err: str) -> None:
        """Send the payload under `ok`, or the error as 422.

        Attributes:
            ok: Whether the requested action succeeded.
            error: The failure reason when the action failed.

        Args:
            ok: Whether the action succeeded.
            payload: The successful response fields.
            err: The refusal diagnostic.
        """
        if ok:
            self._send_json({"ok": True, **payload})
        else:
            self._send_json({"ok": False, "error": err}, status=422)

    def _send_model_routes(self) -> None:
        """Send model routes for a mode and preset; an unknown mode is 422."""
        q = parse.parse_qs(parse.urlsplit(self.path).query)
        mode = (q.get("mode") or ["run"])[0]
        if mode not in kinds.OPERATOR_MODES:
            self._send_json({"error": f"unknown mode {mode!r}"}, status=422)
            return
        self._send_json(
            model.model_routes_payload(
                self.cwd, self.config_paths, mode=mode, preset=(q.get("preset") or [""])[0]
            )
        )

    def _send_directive_completions(self, kind: str) -> None:
        """Send directive argument completions for a composer, optionally in a session."""
        q = parse.parse_qs(parse.urlsplit(self.path).query, keep_blank_values=True)
        session_id = (q.get("session") or [""])[0]
        session_dir = model.session_dir_for(self.cwd, session_id) if session_id else None
        if session_id and session_dir is None:
            self._send_json({"error": f"no session {session_id!r}"}, status=404)
            return
        values = directive_completion.complete_arguments(
            kind, cwd=self.cwd, config_paths=self.config_paths, session_dir=session_dir
        )
        self._send_json({"values": values})

    def _send_path_completions(self) -> None:
        """Send `@path` completions for a session or, without one, for new work."""
        q = parse.parse_qs(parse.urlsplit(self.path).query, keep_blank_values=True)
        session_id = (q.get("session") or [""])[0]
        session_dir = model.session_dir_for(self.cwd, session_id) if session_id else None
        if session_id and session_dir is None:
            self._send_json({"error": f"no session {session_id!r}"}, status=404)
            return
        try:
            payload = model.path_completions(
                self.cwd, (q.get("q") or [""])[0], self.config_paths, session_dir=session_dir
            )
        except validation.ConfigError as exc:
            self._send_json({"error": str(exc)}, status=422)
            return
        self._send_json(payload)

    def _route(self, path: str) -> None:  # noqa: PLR0911, PLR0912
        """Dispatch a GET by path.

        Attributes:
            version: The running agent6 version.
            target: The target selected when the server started.
            target_kind: Whether the target is a session, machine or draft.
            tables: The supported named config tables.
            tables[].path: The table's dotted config path.
            tables[].label: The table's display name.
            tables[].leaf: Whether each entry is a scalar instead of a subtable.
            tables[].fields: The editable fields of an entry.
            tables[].fields[].name: The field name accepted by the config writer.
            tables[].fields[].choices: Choices for the field.
            tables[].fields[].description: The config model's field meaning.
            tables[].templates: Provider templates, only on the providers table.
            values: Completions for the requested config key.

        Args:
            path: The requested route path.
        """
        if path.startswith("/api/"):
            pack.check_session_read(self.cwd, warn=self._warn_pack)
        if path == "/":
            self._send_bytes(
                page.PAGE_HTML.encode("utf-8"),
                "text/html; charset=utf-8",
                # A browser that signed in before the token kept a cookie it sends to every port.
                headers=(("Set-Cookie", auth.expired_cookie(self.server.server_port)),),
                csp="frame-ancestors 'none'; frame-src "
                + files_preview.sources(self.headers.get("Host", ""), "/preview/"),
            )
            return
        if path == "/manifest.webmanifest":
            self._send_bytes(page.MANIFEST_JSON.encode("utf-8"), "application/manifest+json")
            return
        if path == "/service_worker.js":
            self._send_bytes(
                page.SERVICE_WORKER_JS.encode("utf-8"), "text/javascript; charset=utf-8"
            )
            return
        if path == "/icon.svg":
            self._send_bytes(page.ICON_SVG.encode("utf-8"), "image/svg+xml")
            return
        if path == "/favicon.svg":
            self._send_bytes(page.FAVICON_SVG.encode("utf-8"), "image/svg+xml")
            return
        if path == "/api/server_metadata":
            self._send_json(
                {
                    "version": __version__,
                    "target": self.server.target,
                    "target_kind": self._target_kind(),
                }
            )
            return
        reads = {
            "/api/hub": lambda: self._send_json(model.hub_payload(self.cwd, self.config_paths)),
            "/api/model_routes": self._send_model_routes,
            "/api/path/completion": functools.partial(
                self._under_git_policy, self._send_path_completions
            ),
            "/api/questions": lambda: self._send_json(
                question_sets.payload(self.cwd, self.server.question_folds)
            ),
        }
        if read := reads.get(path):
            read()
            return
        if path == "/api/config":
            self._send_config()
            return
        if path == "/api/config/entry_tables":
            self._send_json(
                {
                    "tables": [
                        {
                            "path": table.path,
                            "label": table.label,
                            "leaf": table.leaf,
                            "fields": [
                                {
                                    "name": field,
                                    "choices": write_entries.entry_choices(table).get(field, []),
                                    "description": write_entries.entry_field_description(
                                        table, field
                                    ),
                                }
                                for field in table.fields
                            ],
                            **(
                                {"templates": provider_templates.PROVIDER_TEMPLATES}
                                if table.path == "providers"
                                else {}
                            ),
                        }
                        for table in write_entries.ENTRY_TABLES
                    ]
                }
            )
            return
        if path == "/api/config/reviewer_choices":
            self._send_json(write_entries.reviewer_choices())
            return
        if path.startswith("/api/directive/completion/"):
            kind = path.removeprefix("/api/directive/completion/")
            self._under_git_policy(functools.partial(self._send_directive_completions, kind))
            return
        if path.startswith("/api/config/completion/"):
            key = path.removeprefix("/api/config/completion/")
            query = parse.parse_qs(parse.urlsplit(self.path).query, keep_blank_values=True)
            provider = query.get("provider", [None])[0]
            self._send_json(
                {
                    "values": model.config_completions(
                        self.cwd, key, self.config_paths, provider=provider
                    )
                }
            )
            return
        if path == "/api/files/text":
            self._route_file_text(write=False)
            return
        if path.startswith("/api/git/"):
            self._under_git_policy(
                functools.partial(self._route_git, path.removeprefix("/api/git/"))
            )
            return
        parts = path.strip("/").split("/")
        if len(parts) in (3, 4) and parts[0] == "api" and parts[1] == "session":
            self._route_session(parts[2], parts[3] if len(parts) > 3 else "")
            return
        if (len(parts) == 3 or (len(parts) == 4 and parts[3] in {"diff", "file"})) and parts[
            :2
        ] == ["api", "reviews"]:
            review = parts[2], parts[3] if len(parts) > 3 else ""
            self._under_git_policy(functools.partial(self._send_review_panel, *review))
            return
        if len(parts) in (3, 4) and parts[0] == "api" and parts[1] == "machine":
            self._route_machine(parts[2], parts[3] if len(parts) > 3 else "")
            return
        if len(parts) in (3, 4) and parts[0] == "api" and parts[1] == "draft":
            self._route_draft(parts[2], parts[3] if len(parts) > 3 else "")
            return
        self._send_json({"error": f"not found: {path}"}, status=404)

    def _send_config(self) -> None:
        """Send the config page's rows; a config that does not load answers 422."""
        try:
            self._send_json(model.config_payload(self.cwd, self.config_paths))
        except validation.ConfigError as exc:
            self._send_json({"error": _config_invalid("opened", exc)}, status=422)

    def _send_review_panel(self, review_id: str, sub: str) -> None:
        """Send a review panel: its summary, a file's diff, or a file's text."""
        query = parse.parse_qs(parse.urlsplit(self.path).query)
        status, payload = review_routes.panel(
            self.cwd,
            review_id,
            sub,
            path=(query.get("path") or [""])[0],
            side=(query.get("side") or [""])[0],
            whole=(query.get("whole") or [""])[0] == "1",
        )
        self._send_json(payload, status=status)

    def _preview_action(self, path: str) -> None:
        """Change a preview's lease or permissions only for the signed-in UI."""
        try:
            if path == "/api/files/preview":
                body = files_preview.OpenPreviewBody.model_validate(self._read_body())
                self._send_json(self.server.previews.open(body))
            else:
                key = files_preview.PreviewKeyBody.model_validate(self._read_body()).key
                if path.endswith("/answers"):
                    self._send_json(self.server.previews.take_answers(key))
                    return
                if path.endswith("/renew"):
                    self._send_json({"ok": True, "changed": self.server.previews.renew(key)})
                    return
                if path.endswith("/close"):
                    self.server.previews.close(key)
                elif path.endswith("/remote"):
                    self.server.previews.allow_remote(key)
                else:
                    self.server.previews.allow_scripts(key)
                self._send_json({"ok": True})
        except git_model.BlobTooLargeError as exc:
            self._send_json({"error": str(exc)}, status=413)
        except files_edit.FileEditError as exc:
            self._send_json({"error": str(exc)}, status=exc.status)
        except files_preview.READ_ERRORS as exc:
            self._send_json({"error": str(exc)}, status=getattr(exc, "status", 422))

    def _preview_form(self, path: str) -> None:
        """Accept field data from a sandboxed form, without granting a file write.

        Args:
            path: The request path, `/preview/<key>/<file>`.

        Raises:
            PreviewError: The page, destination or field encoding is refused.
        """
        if self.headers.get("Sec-Fetch-Dest") != "iframe" or self.headers.get("Origin") != "null":
            raise files_preview.PreviewError(files_preview.REFUSAL, 403)
        if self.headers.get_content_type() != "application/x-www-form-urlencoded":
            raise files_preview.PreviewError("Submit URL-encoded form fields.", 415)
        self.server.previews.submit(path, self.rfile.read(self._body_length))
        # No Content keeps the page in the frame, with everything typed in it.
        self._send_bytes(b"", "", status=204)

    def _route_preview(self, path: str) -> None:
        """Serve a read capability with browser metadata and an opaque origin."""
        try:
            response = self.server.previews.read(
                path, self.headers.get("Sec-Fetch-Dest", ""), self.headers.get("Host", "")
            )
        except git_model.BlobTooLargeError as exc:
            self._send_bytes(str(exc).encode(), "text/plain; charset=utf-8", status=413)
        except files_preview.READ_ERRORS as exc:
            self._send_bytes(
                str(exc).encode(), "text/plain; charset=utf-8", status=getattr(exc, "status", 422)
            )
        else:
            self._send_bytes(response.data, response.content_type, csp=response.csp)

    def _route_file_text(self, *, write: bool) -> None:
        """Read or save working-tree text for the signed-in operator."""
        try:
            if write:
                body = files_edit.FileTextBody.model_validate(self._read_body())
                payload = files_edit.save(self.cwd, body)
            else:
                query = parse.parse_qs(parse.urlsplit(self.path).query)
                payload = files_edit.read(self.cwd, query.get("path", [""])[0])
        except files_edit.FileEditError as exc:
            self._send_json({"error": str(exc)}, status=exc.status)
            return
        self._send_json(payload)

    def _route_git(self, sub: str) -> None:
        """Dispatch `/api/git/<sub>`; a malformed or unknown rev, ref or path answers 422."""
        q = parse.parse_qs(parse.urlsplit(self.path).query, keep_blank_values=True)

        def arg(name: str) -> str:
            return (q.get(name) or [""])[0]

        cwd = self.cwd
        # One `refs=` per ref; present and blank is an empty selection, absent the default walk.
        refs = [r for r in q["refs"] if r] if "refs" in q else None
        reads: dict[str, Callable[[], dict[str, Any]]] = {
            "blame": lambda: git_model.blame_payload(
                cwd,
                arg("rev"),
                arg("path"),
                whole=arg("whole") == "1",
                ignored=arg("ignored") == "1",
            ),
            "compare": lambda: git_model.compare_payload(cwd, arg("base"), arg("head")),
            "findings": lambda: review_routes.comparison(cwd, arg("base"), arg("head")),
            "diff": lambda: git_model.diff_payload(
                cwd,
                arg("base"),
                arg("head"),
                arg("path"),
                arg("old_path"),
                whole=arg("whole") == "1",
                full_context=arg("full_context") == "1",
            ),
            "graph": lambda: git_model.graph_payload(
                cwd, refs, limit=arg("limit"), skip=arg("skip")
            ),
            "grep": lambda: git_model.grep_payload(cwd, arg("rev"), arg("q")),
            "refs": lambda: git_model.refs_payload(cwd),
            "search": lambda: git_model.search_payload(cwd, arg("q")),
            "text": lambda: git_model.text_payload(
                cwd,
                arg("rev"),
                arg("path"),
                whole=arg("whole") == "1",
                ignored=arg("ignored") == "1",
            ),
            "tree": lambda: git_model.tree_payload(cwd, arg("rev"), ignored=arg("ignored") == "1"),
            "worktree": lambda: git_model.worktree_payload(cwd),
        }
        try:
            if sub.startswith("commit/"):
                payload = git_model.commit_payload(cwd, sub.removeprefix("commit/"))
            elif sub == "blob":
                self._send_blob(
                    git_model.blob_payload(
                        cwd, arg("rev"), arg("path"), ignored=arg("ignored") == "1"
                    )
                )
                return
            elif sub in reads:
                payload = reads[sub]()
            else:
                self._send_json({"error": f"not found: /api/git/{sub}"}, status=404)
                return
        except git_model.BlobTooLargeError as exc:
            self._send_json({"error": str(exc)}, status=413)
            return
        except (git_model.GitRequestError, errors.GitError) as exc:
            self._send_json({"error": str(exc)}, status=422)
            return
        self._send_json(payload)

    def _send_blob(self, blob: git_model.BlobResponse) -> None:
        """Send a repository file's bytes so the browser can render them only as an image.

        The sandbox CSP gives a blob opened as a document (an SVG with a script) no origin,
        so it can never read the page's token; `nosniff` keeps the declared type.

        Args:
            blob: The bytes and the type they are served under.
        """
        headers = [("X-Content-Type-Options", "nosniff")]
        if blob.attachment:
            headers.append(("Content-Disposition", "attachment"))
        self._send_bytes(
            blob.data,
            blob.content_type,
            headers=tuple(headers),
            csp="sandbox; default-src 'none'; frame-ancestors 'none'",
        )

    def _target_kind(self) -> str:
        """Return the view the CLI target deep-links to, resolved per request.

        Returns:
            "session", "draft" or "machine", or "" with no target or no match.
        """
        t = self.server.target
        if not t:
            return ""
        if model.session_dir_for(self.cwd, t) is not None:
            return "session"
        if model.draft_dir_for(self.cwd, t) is not None:
            return "draft"
        if model.machine_dir_for(self.cwd, t) is not None:
            return "machine"
        return ""

    def _route_draft(self, name: str, sub: str) -> None:
        """Dispatch `/api/draft/<name>[/<sub>]`, a `machine create` draft watched as a run."""
        draft_dir = model.draft_dir_for(self.cwd, name)
        if draft_dir is None:
            self._send_json({"error": f"no draft {name!r}"}, status=404)
            return
        if sub in _DRAFT_GIT_VIEWS:
            self._under_git_policy(functools.partial(self._draft_git_view, name, draft_dir, sub))
        elif sub == "":
            self._send_session_snapshot(draft_dir)
        elif sub == "conversation":
            self._send_json(model.conversation_payload(draft_dir))
        else:
            self._send_json({"error": f"not found: draft/{name}/{sub}"}, status=404)

    def _draft_git_view(self, name: str, draft_dir: pathlib.Path, sub: str) -> None:
        """Send a draft's commit diff, or stream it; each starts git in this process."""
        if sub == "events":
            self._sse_session(draft_dir)
            return
        q = parse.parse_qs(parse.urlsplit(self.path).query)
        workspace = model.draft_workspace(self.cwd, name, self.config_paths)
        if workspace is None:
            gone = "the drafting workspace is gone (removed with a published draft)"
            payload, why = None, gone
        else:
            payload, why = model.draft_commit_diff_payload(
                workspace,
                draft_dir,
                (q.get("sha") or [""])[0],
                cumulative=(q.get("cumulative") or ["0"])[0] in ("1", "true"),
            )
        if payload is None:
            self._send_json({"error": why}, status=422)
        else:
            self._send_json(payload)

    def _send_session_snapshot(
        self, session_dir: pathlib.Path, *, repo: pathlib.Path | None = None
    ) -> None:
        """Send the live or commit-selected snapshot, refusing unknown query parameters."""
        query = parse.parse_qs(parse.urlsplit(self.path).query, keep_blank_values=True)
        unknown = sorted(query.keys() - {"commit"})
        if unknown:
            names = ", ".join(repr(name) for name in unknown)
            count = grammar.plural(len(unknown), "unknown query parameter")
            self._send_json({"error": f"{count}: {names}; expected 'commit'"}, status=422)
            return
        commit = (query.get("commit") or [""])[0]
        try:
            self._send_json(wire.session_snapshot(session_dir, repo=repo, commit=commit))
        except wire.UnknownCommitError as exc:
            self._send_json({"error": str(exc)}, status=422)

    def _route_session(self, session_id: str, sub: str) -> None:
        """Dispatch `/api/session/<id>[/<sub>]`."""
        session_dir = model.session_dir_for(self.cwd, session_id)
        if session_dir is None:
            self._send_json({"error": f"no session {session_id!r}"}, status=404)
            return
        if sub in _SESSION_GIT_VIEWS:
            self._under_git_policy(functools.partial(self._session_git_view, session_dir, sub))
        elif sub == "findings":
            query = parse.parse_qs(parse.urlsplit(self.path).query)
            status, payload = review_routes.findings(
                session_dir, (query.get("status") or ["open"])[0]
            )
            self._send_json(payload, status=status)
        elif sub == "conversation":
            query = parse.parse_qs(parse.urlsplit(self.path).query)
            self._send_json(
                model.recent_conversation(session_dir)
                if query.get("recent") == ["1"]
                else model.conversation_payload(session_dir)
            )
        elif sub == "restate":
            self._send_json(model.restate_payload(session_dir))
        elif sub == "draft":
            question = (parse.parse_qs(parse.urlsplit(self.path).query).get("id") or [""])[0]
            self._send_json(actions.question_draft_payload(session_dir, question))
        elif sub == "resume_defaults":
            preset = (parse.parse_qs(parse.urlsplit(self.path).query).get("preset") or [""])[0]
            self._send_json(
                model.resume_defaults_payload(
                    self.cwd, self.config_paths, session_dir, preset=preset
                )
            )
        else:
            self._send_json({"error": f"not found: /api/session/{session_id}/{sub}"}, status=404)

    def _session_git_view(self, session_dir: pathlib.Path, sub: str) -> None:
        """Send a run's snapshot, diff, merge preview or receipt, or stream it; each runs git."""
        if sub == "":
            self._send_session_snapshot(session_dir, repo=self.cwd)
        elif sub == "events":
            self._sse_session(session_dir)
        elif sub == "merge":
            self._send_json(model.merge_preview_payload(self.cwd, session_dir))
        elif sub == "receipt":
            self._send_json(review_routes.receipt_payload(self.cwd, session_dir))
        else:
            q = parse.parse_qs(parse.urlsplit(self.path).query)
            payload, why = model.commit_diff_payload(
                self.cwd,
                session_dir,
                (q.get("sha") or [""])[0],
                cumulative=(q.get("cumulative") or ["0"])[0] in ("1", "true"),
            )
            self._send_json(
                payload if payload is not None else {"error": why},
                status=200 if payload is not None else 422,
            )

    def _route_machine(self, name: str, sub: str) -> None:
        """Dispatch `/api/machine/<name>[/<sub>]`."""
        machine_dir = model.machine_dir_for(self.cwd, name)
        if machine_dir is None:
            self._send_json({"error": f"no machine {name!r}"}, status=404)
            return
        try:
            if sub == "":
                self._send_json(wire.machine_snapshot(machine_dir))
            elif sub == "reasoning":
                self._send_json(model.machine_reasoning_snapshot(machine_dir))
            elif sub == "conversation":
                self._send_json(model.machine_conversation_payload(machine_dir))
            elif sub == "events":
                self._sse_machine(machine_dir)
            elif sub == "draft":
                q = parse.parse_qs(parse.urlsplit(self.path).query)
                state = actions.machine_state_dir(self.cwd, name, (q.get("state") or [""])[0])
                self._send_json(actions.question_draft_payload(state, (q.get("id") or [""])[0]))
            else:
                self._send_json({"error": f"not found: machine/{name}/{sub}"}, status=404)
        except schema.MachineError as exc:
            self._send_json({"error": f"machine {name!r}: {'; '.join(exc.problems)}"}, status=422)

    # -- plain responses ------------------------------------------------------

    def _send_json(self, payload: Any, *, status: int = 200) -> None:
        """Send a JSON response."""
        self._send_bytes(
            json.dumps(payload).encode("utf-8"), "application/json; charset=utf-8", status=status
        )

    def _send_bytes(
        self,
        body: bytes,
        ctype: str,
        *,
        status: int = 200,
        headers: tuple[tuple[str, str], ...] = (),
        csp: str = "frame-ancestors 'none'",
    ) -> None:
        """Send one uncached response with UI or preview frame restrictions.

        Args:
            body: The response bytes.
            ctype: The Content-Type.
            status: The status code.
            headers: More headers, name and value.
            csp: The Content-Security-Policy; a page another local server serves could
                otherwise frame the signed-in UI.
        """
        self.send_response(status)
        if status != 204:  # No Content carries neither header
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        for name, value in headers:
            self.send_header(name, value)
        if parse.unquote(parse.urlsplit(self.path).path).startswith("/preview/"):
            if csp == "frame-ancestors 'none'":
                csp = files_preview.DENY_CSP
            self.send_header("Referrer-Policy", "no-referrer")
            self.send_header("X-DNS-Prefetch-Control", "off")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Access-Control-Allow-Origin", "null")
        self.send_header("Content-Security-Policy", csp)
        if "frame-ancestors 'none'" in csp:
            self.send_header("X-Frame-Options", "DENY")
        if self.close_connection:
            # Without the header a keep-alive client reuses the socket about to shut.
            self.send_header("Connection", "close")
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(body)

    # -- SSE ------------------------------------------------------------------

    def _begin_sse(self) -> None:
        """Send the event-stream headers; the socket closing is what ends the stream."""
        self.close_connection = True
        self._streaming = True
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream; charset=utf-8")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Connection", "close")
        self.send_header("X-Accel-Buffering", "no")  # a proxy must not buffer the stream
        self.end_headers()

    def _sse_send(self, obj: Any) -> bool:
        """Write one data frame.

        Args:
            obj: The frame's payload, written as JSON.

        Returns:
            False once the client has gone.
        """
        try:
            self.wfile.write(f"data: {json.dumps(obj)}\n\n".encode())
            self.wfile.flush()
        except OSError:
            return False
        return True

    def _sse_ping(self) -> bool:
        """Write a heartbeat comment.

        Returns:
            False once the client has gone.
        """
        try:
            self.wfile.write(b": ping\n\n")
            self.wfile.flush()
        except OSError:
            return False
        return True

    def _sse_session(self, session_dir: pathlib.Path) -> None:
        """Stream a run, registered as its answer front-end while connected."""
        self._begin_sse()
        self.server.claim_session(session_dir)
        try:
            sse.stream_session(self._channel(), session_dir, repo=self.cwd)
        finally:
            self.server.release_session(session_dir)

    def _sse_machine(self, machine_dir: pathlib.Path) -> None:
        """Stream a machine, registered as the answer front-end on its instance dir.

        A state's answer files live in its per-state dir; the liveness gate probes
        the instance dir.

        Args:
            machine_dir: The machine instance's directory.
        """
        self._begin_sse()
        self.server.claim_session(machine_dir)
        try:
            sse.stream_machine(self._channel(), machine_dir)
        finally:
            self.server.release_session(machine_dir)

    def _channel(self) -> sse.SseChannel:
        """Return this handler's socket writes as a channel."""
        return sse.SseChannel(send=self._sse_send, ping=self._sse_ping)


def _launch_lines(url: str, secret: auth.Secret) -> list[str]:
    """Return what a launch prints: the URL, then how to sign in.

    A minted secret is shown, and rides the URL's fragment so the first browser signs in
    on load; an operator's own secret is named by where it was set, never shown.

    Args:
        url: The `http://host:port` a browser opens.
        secret: The secret a browser signs in with, and where it came from.

    Returns:
        The lines, without the `agent6 web: ` prefix the caller adds.
    """
    if secret.origin == "minted":
        return [
            f"serving on {url}/#secret={secret.value}  (Ctrl-C to stop)",
            f"secret: {secret.value} (type it once per browser;"
            f" --secret or {auth.SECRET_ENV} sets your own)",
        ]
    lines = [f"serving on {url}  (Ctrl-C to stop)"]
    if secret.origin == "env":
        lines.append(f"secret: the one {auth.SECRET_ENV} holds (type it once per browser)")
    else:
        lines.append("secret: the one --secret set (type it once per browser)")
        lines.append(
            "note: a --secret value shows in the process list;"
            f" {auth.SECRET_ENV} keeps it out of there"
        )
    return lines


def run_web(
    target: str,
    *,
    host: str,
    port: int,
    secret: auth.Secret,
    cwd: pathlib.Path | None = None,
    config_paths: tuple[pathlib.Path, ...] = (),
) -> int:
    """Serve the web UI until interrupted.

    Args:
        target: A run id, machine name or draft the page opens on; "" opens the hub.
        host: The bind host.
        port: The bind port.
        secret: The secret a browser signs in with.
        cwd: The repository; None is the process cwd.
        config_paths: The `--config` files in command-line order.

    Returns:
        The exit code: 2 when the bind failed.
    """
    workdir = cwd or pathlib.Path.cwd()
    bind_host = _bind_host(host)
    try:
        server = _create_web_server(
            bind_host, port, workdir, target, config_paths, secret=secret.value
        )
    except OSError as exc:
        print(f"agent6 web: cannot bind {bind_host}:{port}: {exc}", file=sys.stderr)
        return 2
    for line in _launch_lines(f"http://{_display_host(bind_host)}:{port}", secret):
        print(f"agent6 web: {line}", file=sys.stderr)
    if not surface_config.is_loopback_host(bind_host):
        print(
            "agent6 web: WARNING bound to a non-loopback address; the secret and the sign-in"
            f" token cross the network to {bind_host}:{port} in plain HTTP, and anyone who"
            " reads them can drive this agent. Prefer `tailscale serve` in front of a loopback"
            " bind.",
            file=sys.stderr,
        )
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nagent6 web: stopped", file=sys.stderr)
    finally:
        server.server_close()
    return 0

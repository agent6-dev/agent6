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
from typing import Any, override
from urllib import parse

import pydantic

from agent6 import errors, json_input, json_shape
from agent6.config import surface_config
from agent6.sessions import process
from agent6.ui.web import (
    auth,
    files_preview,
    server_bodies,
    server_files,
    server_get,
    server_post,
    sse,
)
from agent6.viewmodel import questions

# The public routes hold no state: the page shell, static assets and sign-in.
PUBLIC_GET = frozenset(
    {"/", "/favicon.svg", "/icon.svg", "/manifest.webmanifest", "/service_worker.js"}
)
PUBLIC_POST = frozenset({"/api/login"})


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
        """Register as the run's answer front-end, for one more viewer.

        The claim file is per process, so other front-ends are never displaced. Each viewer
        writes it: a machine's restart moves the last one away with the old instance.

        Args:
            session_dir: The run's directory, or a machine's instance directory.
        """
        key = str(session_dir)
        with self._pid_lock:
            process.register_frontend(session_dir, os.getpid())
            self._watch_counts[key] = self._watch_counts.get(key, 0) + 1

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


def _error_status(exc: Exception) -> int:
    """Return the status for an error that no route answered.

    agent6's git without its jail is a refusal, as on the command line; any other is a fault.

    Args:
        exc: The error.

    Returns:
        The status code.
    """
    return 422 if isinstance(exc, errors.GitJailUnavailableError) else 500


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
    _warnings: tuple[str, ...] = ()
    body_length = 0  # this request's Content-Length, parsed once per request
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

    def warn(self, message: str) -> None:
        """Encode a warning for the signed-in viewer's response headers."""
        self._warnings += (parse.quote(message),)

    @override
    def end_headers(self) -> None:
        """Return each warning once, on the read that found it."""
        for warning in self._warnings:
            self.send_header("X-Agent6-Warning", warning)
        self._warnings = ()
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
            self.send_json({"error": "bad Content-Length"}, status=400)
            return False
        self.body_length = int(raw)
        return True

    @override
    def send_error(self, code: int, message: str | None = None, explain: str | None = None) -> None:
        """Keep preview refusals sandboxed even for unsupported HTTP methods."""
        if parse.unquote(parse.urlsplit(getattr(self, "path", "")).path).startswith("/preview/"):
            self.close_connection = True
            self.send_bytes(files_preview.REFUSAL.encode(), "text/plain; charset=utf-8", status=403)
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
        if self.body_length:
            # A GET body is never read; on keep-alive it would parse as the next request.
            self.close_connection = True
            self.send_json({"error": "a GET carries no body"}, status=400)
            return
        try:
            if path.startswith("/preview/"):
                server_files.route_preview(self, path)
            elif path == "/metrics":
                server_get.send_metrics(self)
            elif path not in PUBLIC_GET and not self._signed_in():
                self._send_sign_in_required()
            else:
                server_get.route(self, path)
        except errors.PackError as exc:
            self.send_json({"error": str(exc)}, status=409)
        except (BrokenPipeError, ConnectionResetError):
            pass  # client went away mid-response
        except TimeoutError:
            raise
        except Exception as exc:  # one bad request never takes the server down
            if self._streaming:
                # The status line went out; a second one would land inside the event body.
                self._sse_send({"type": "error", "error": str(exc)})
            else:
                self.send_json({"error": str(exc)}, status=_error_status(exc))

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
                self.send_json({"error": "chunked bodies are not supported"}, status=411)
                return
            limit = server_bodies.body_limit(path)
            if self.body_length > limit:
                self.close_connection = True
                self.send_json({"error": f"body larger than {limit} bytes"}, status=413)
                return
            if path.startswith("/preview/"):
                server_files.preview_form(self, path)
                return
            if path not in PUBLIC_POST and not self._signed_in():
                self.close_connection = True
                self._send_sign_in_required()
                return
            server_post.route_post(self, path)
        except (BrokenPipeError, ConnectionResetError):
            pass
        except TimeoutError:
            raise
        except pydantic.ValidationError as exc:
            # The body was read, so the framing is intact and the connection may stay open.
            self.send_json({"error": errors.validation_words(exc)}, status=400)
        except files_preview.PreviewError as exc:
            self.close_connection = True
            self.send_bytes(str(exc).encode(), "text/plain; charset=utf-8", status=exc.status)
        except ValueError as exc:
            # Not JSON or not an object; the body was consumed, so the connection may stay open.
            self.send_json({"error": f"bad request: {exc}"}, status=400)
        except Exception as exc:  # one bad request never takes the server down
            # The body may be unread; a keep-alive reuse would parse it as the next request.
            self.close_connection = True
            self.send_json({"error": str(exc)}, status=_error_status(exc))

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
        self.send_json({"error": error, "login": True}, status=401)

    def read_body(self) -> dict[str, Any]:
        """Read the request body as a JSON object.

        Returns:
            The object; empty for an empty body.

        Raises:
            ValueError: The body is not a JSON object.
        """
        n = self.body_length
        raw = self.rfile.read(n) if n > 0 else b""
        if not raw:
            return {}
        obj = json_input.loads(raw)
        if not json_shape.is_object(obj):
            raise ValueError("request body must be a JSON object")
        return obj

    # -- plain responses ------------------------------------------------------

    def send_json(self, payload: Any, *, status: int = 200) -> None:
        """Send a JSON response."""
        self.send_bytes(
            json.dumps(payload).encode("utf-8"), "application/json; charset=utf-8", status=status
        )

    def send_bytes(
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
        """Write one data frame; the first starts the stream, so an error before it has a status.

        Args:
            obj: The frame's payload, written as JSON.

        Returns:
            False once the client has gone.
        """
        try:
            if not self._streaming:
                self._begin_sse()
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

    def sse_session(self, session_dir: pathlib.Path) -> None:
        """Stream a run, registered as its answer front-end while connected."""
        self.server.claim_session(session_dir)
        try:
            sse.stream_session(
                self._channel(), session_dir, repo=self.cwd, config_paths=self.config_paths
            )
        finally:
            self.server.release_session(session_dir)

    def sse_machine(self, machine_dir: pathlib.Path) -> None:
        """Stream a machine, registered as the answer front-end on its instance dir.

        A state's answer files live in its per-state dir; the liveness gate probes
        the instance dir.

        Args:
            machine_dir: The machine instance's directory.
        """
        self.server.claim_session(machine_dir)
        try:
            claim = functools.partial(process.register_frontend, machine_dir, os.getpid())
            sse.stream_machine(
                self._channel(),
                machine_dir,
                repo=self.cwd,
                claim=claim,
                config_paths=self.config_paths,
            )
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
            f"secret: {secret.value} (type it once per browser)",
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

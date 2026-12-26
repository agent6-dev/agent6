# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""Dispatch web GET requests for assets, JSON, metrics and event streams."""

from __future__ import annotations

import functools
import pathlib
from typing import TYPE_CHECKING
from urllib import parse

from agent6 import __version__, grammar, kinds, pack
from agent6.config import layer, provider_templates, validation, write_entries
from agent6.machine import schema
from agent6.ui import directive_completion
from agent6.ui.telemetry import export
from agent6.ui.web import (
    actions,
    auth,
    files_preview,
    model,
    page,
    question_sets,
    review_routes,
    server_bodies,
    server_files,
)
from agent6.viewmodel import wire

if TYPE_CHECKING:
    from agent6.ui.web import server

# These views start git in this process. The empty string names the run's own view.
SESSION_GIT_VIEWS = frozenset({"", "diff", "events", "merge", "receipt"})
DRAFT_GIT_VIEWS = frozenset({"diff", "events"})
MACHINE_GIT_VIEWS = frozenset({"", "events"})


def send_metrics(handler: server._Handler) -> None:
    """Serve a fresh Prometheus reading with the web opt-in and a bearer secret."""
    config = layer.load_effective(handler.cwd, handler.config_paths).config
    if not config.web.metrics_route:
        handler.send_json({"error": "not found: /metrics"}, status=404)
        return
    scheme, _, secret = (handler.headers.get("Authorization") or "").strip().partition(" ")
    if scheme.lower() != "bearer" or not auth.token_matches(
        auth.session_token(secret), handler.server.session_token
    ):
        handler.send_json(
            {"error": "metrics requires Authorization: Bearer <secret> with the web secret"},
            status=401,
        )
        return
    handler.send_bytes(
        export.prometheus_text(handler.cwd).encode("utf-8"),
        "text/plain; version=0.0.4; charset=utf-8",
    )


def send_model_routes(handler: server._Handler) -> None:
    """Send the new-work rows for a mode, a preset and a model; an unknown mode is 422."""
    q = parse.parse_qs(parse.urlsplit(handler.path).query)
    mode = (q.get("mode") or ["run"])[0]
    if mode not in kinds.OPERATOR_MODES:
        handler.send_json({"error": f"unknown mode {mode!r}"}, status=422)
        return
    handler.send_json(
        model.model_routes_payload(
            handler.cwd,
            handler.config_paths,
            mode=mode,
            preset=(q.get("preset") or [""])[0],
            model=(q.get("model") or [""])[0],
        )
    )


def send_directive_completions(handler: server._Handler, kind: str) -> None:
    """Send directive argument completions for a composer, optionally in a session."""
    q = parse.parse_qs(parse.urlsplit(handler.path).query, keep_blank_values=True)
    session_id = (q.get("session") or [""])[0]
    session_dir = model.session_dir_for(handler.cwd, session_id) if session_id else None
    if session_id and session_dir is None:
        handler.send_json({"error": f"no session {session_id!r}"}, status=404)
        return
    values = directive_completion.complete_arguments(
        kind,
        cwd=handler.cwd,
        config_paths=handler.config_paths,
        session_dir=session_dir,
        preset=(q.get("preset") or [""])[0],
    )
    handler.send_json({"values": values})


def send_path_completions(handler: server._Handler) -> None:
    """Send `@path` completions for a session or, without one, for new work."""
    q = parse.parse_qs(parse.urlsplit(handler.path).query, keep_blank_values=True)
    session_id = (q.get("session") or [""])[0]
    session_dir = model.session_dir_for(handler.cwd, session_id) if session_id else None
    if session_id and session_dir is None:
        handler.send_json({"error": f"no session {session_id!r}"}, status=404)
        return
    try:
        payload = model.path_completions(
            handler.cwd, (q.get("q") or [""])[0], handler.config_paths, session_dir=session_dir
        )
    except validation.ConfigError as exc:
        handler.send_json({"error": str(exc)}, status=422)
        return
    handler.send_json(payload)


def route(handler: server._Handler, path: str) -> None:  # noqa: PLR0911, PLR0912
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
        handler: The current request handler.
        path: The requested route path.
    """
    if path.startswith("/api/"):
        pack.check_session_read(handler.cwd, warn=handler.warn)
    if path == "/":
        handler.send_bytes(
            page.PAGE_HTML.encode("utf-8"),
            "text/html; charset=utf-8",
            # A browser that signed in before the token kept a cookie it sends to every port.
            headers=(("Set-Cookie", auth.expired_cookie(handler.server.server_port)),),
            csp="frame-ancestors 'none'; frame-src "
            + files_preview.sources(handler.headers.get("Host", ""), "/preview/"),
        )
        return
    if path == "/manifest.webmanifest":
        handler.send_bytes(page.MANIFEST_JSON.encode("utf-8"), "application/manifest+json")
        return
    if path == "/service_worker.js":
        handler.send_bytes(page.SERVICE_WORKER_JS.encode("utf-8"), "text/javascript; charset=utf-8")
        return
    if path == "/icon.svg":
        handler.send_bytes(page.ICON_SVG.encode("utf-8"), "image/svg+xml")
        return
    if path == "/favicon.svg":
        handler.send_bytes(page.FAVICON_SVG.encode("utf-8"), "image/svg+xml")
        return
    if path == "/api/server_metadata":
        handler.send_json(
            {
                "version": __version__,
                "target": handler.server.target,
                "target_kind": target_kind(handler),
            }
        )
        return
    reads = {
        "/api/hub": lambda: handler.send_json(
            model.hub_payload(handler.cwd, handler.config_paths, warn=handler.warn)
        ),
        "/api/model_routes": functools.partial(send_model_routes, handler),
        "/api/path/completion": functools.partial(
            server_files.under_git_policy,
            handler,
            functools.partial(send_path_completions, handler),
        ),
        "/api/questions": lambda: handler.send_json(
            question_sets.payload(handler.cwd, handler.server.question_folds)
        ),
    }
    if read := reads.get(path):
        read()
        return
    if path == "/api/config":
        send_config(handler)
        return
    if path == "/api/config/entry_tables":
        handler.send_json(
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
                                "description": write_entries.entry_field_description(table, field),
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
        handler.send_json(write_entries.reviewer_choices())
        return
    if path.startswith("/api/directive/completion/"):
        kind = path.removeprefix("/api/directive/completion/")
        server_files.under_git_policy(
            handler, functools.partial(send_directive_completions, handler, kind)
        )
        return
    if path.startswith("/api/config/completion/"):
        key = path.removeprefix("/api/config/completion/")
        query = parse.parse_qs(parse.urlsplit(handler.path).query, keep_blank_values=True)
        provider = query.get("provider", [None])[0]
        handler.send_json(
            {
                "values": model.config_completions(
                    handler.cwd, key, handler.config_paths, provider=provider
                )
            }
        )
        return
    if path == "/api/files/text":
        server_files.route_file_text(handler, write=False)
        return
    if path.startswith("/api/git/"):
        server_files.under_git_policy(
            handler,
            functools.partial(server_files.route_git, handler, path.removeprefix("/api/git/")),
        )
        return
    parts = path.strip("/").split("/")
    if len(parts) in (3, 4) and parts[0] == "api" and parts[1] == "session":
        route_session(handler, parts[2], parts[3] if len(parts) > 3 else "")
        return
    if (len(parts) == 3 or (len(parts) == 4 and parts[3] in {"diff", "file"})) and parts[:2] == [
        "api",
        "reviews",
    ]:
        review = parts[2], parts[3] if len(parts) > 3 else ""
        server_files.under_git_policy(
            handler, functools.partial(send_review_panel, handler, *review)
        )
        return
    if len(parts) in (3, 4) and parts[0] == "api" and parts[1] == "machine":
        route_machine(handler, parts[2], parts[3] if len(parts) > 3 else "")
        return
    if len(parts) in (3, 4) and parts[0] == "api" and parts[1] == "draft":
        route_draft(handler, parts[2], parts[3] if len(parts) > 3 else "")
        return
    handler.send_json({"error": f"not found: {path}"}, status=404)


def send_config(handler: server._Handler) -> None:
    """Send the config page's rows; a config that does not load answers 422."""
    try:
        handler.send_json(model.config_payload(handler.cwd, handler.config_paths))
    except validation.ConfigError as exc:
        handler.send_json({"error": server_bodies.config_invalid("opened", exc)}, status=422)


def send_review_panel(handler: server._Handler, review_id: str, sub: str) -> None:
    """Send a review panel: its summary, a file's diff, or a file's text."""
    query = parse.parse_qs(parse.urlsplit(handler.path).query)
    status, payload = review_routes.panel(
        handler.cwd,
        review_id,
        sub,
        path=(query.get("path") or [""])[0],
        side=(query.get("side") or [""])[0],
        whole=(query.get("whole") or [""])[0] == "1",
    )
    handler.send_json(payload, status=status)


def target_kind(handler: server._Handler) -> str:
    """Return the view the CLI target deep-links to, resolved per request.

    Args:
        handler: The current request handler.

    Returns:
        "session", "draft" or "machine", or "" with no target or no match.
    """
    t = handler.server.target
    if not t:
        return ""
    if model.session_dir_for(handler.cwd, t) is not None:
        return "session"
    if model.draft_dir_for(handler.cwd, t) is not None:
        return "draft"
    if model.machine_dir_for(handler.cwd, t) is not None:
        return "machine"
    return ""


def route_draft(handler: server._Handler, name: str, sub: str) -> None:
    """Dispatch `/api/draft/<name>[/<sub>]`, a `machine create` draft watched as a run."""
    draft_dir = model.draft_dir_for(handler.cwd, name)
    if draft_dir is None:
        handler.send_json({"error": f"no draft {name!r}"}, status=404)
        return
    if sub in DRAFT_GIT_VIEWS:
        server_files.under_git_policy(
            handler, functools.partial(draft_git_view, handler, name, draft_dir, sub)
        )
    elif sub == "":
        send_session_snapshot(handler, draft_dir)
    elif sub == "conversation":
        handler.send_json(model.conversation_payload(draft_dir))
    else:
        handler.send_json({"error": f"not found: draft/{name}/{sub}"}, status=404)


def draft_git_view(handler: server._Handler, name: str, draft_dir: pathlib.Path, sub: str) -> None:
    """Send a draft's commit diff, or stream it; each starts git in this process."""
    if sub == "events":
        handler.sse_session(draft_dir)
        return
    q = parse.parse_qs(parse.urlsplit(handler.path).query)
    workspace = model.draft_workspace(handler.cwd, name, handler.config_paths)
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
        handler.send_json({"error": why}, status=422)
    else:
        handler.send_json(payload)


def send_session_snapshot(
    handler: server._Handler, session_dir: pathlib.Path, *, repo: pathlib.Path | None = None
) -> None:
    """Send the live or commit-selected snapshot, refusing unknown query parameters."""
    query = parse.parse_qs(parse.urlsplit(handler.path).query, keep_blank_values=True)
    unknown = sorted(query.keys() - {"commit"})
    if unknown:
        names = ", ".join(repr(name) for name in unknown)
        count = grammar.plural(len(unknown), "unknown query parameter")
        handler.send_json({"error": f"{count}: {names}; expected 'commit'"}, status=422)
        return
    commit = (query.get("commit") or [""])[0]
    try:
        handler.send_json(
            wire.session_snapshot(
                session_dir, repo=repo, commit=commit, config_paths=handler.config_paths
            )
        )
    except wire.UnknownCommitError as exc:
        handler.send_json({"error": str(exc)}, status=422)


def route_session(handler: server._Handler, session_id: str, sub: str) -> None:
    """Dispatch `/api/session/<id>[/<sub>]`."""
    session_dir = model.session_dir_for(handler.cwd, session_id)
    if session_dir is None:
        handler.send_json({"error": f"no session {session_id!r}"}, status=404)
        return
    if sub in SESSION_GIT_VIEWS:
        server_files.under_git_policy(
            handler, functools.partial(session_git_view, handler, session_dir, sub)
        )
    elif sub == "findings":
        query = parse.parse_qs(parse.urlsplit(handler.path).query)
        status, payload = review_routes.findings(session_dir, (query.get("status") or ["open"])[0])
        handler.send_json(payload, status=status)
    elif sub == "conversation":
        query = parse.parse_qs(parse.urlsplit(handler.path).query)
        handler.send_json(
            model.recent_conversation(session_dir)
            if query.get("recent") == ["1"]
            else model.conversation_payload(session_dir)
        )
    elif sub == "restate":
        handler.send_json(model.restate_payload(session_dir))
    elif sub == "draft":
        question = (parse.parse_qs(parse.urlsplit(handler.path).query).get("id") or [""])[0]
        handler.send_json(actions.question_draft_payload(session_dir, question))
    elif sub == "resume_defaults":
        query = parse.parse_qs(parse.urlsplit(handler.path).query)
        handler.send_json(
            model.resume_defaults_payload(
                handler.cwd,
                handler.config_paths,
                session_dir,
                preset=(query.get("preset") or [""])[0],
                model=(query.get("model") or [""])[0],
            )
        )
    else:
        handler.send_json({"error": f"not found: /api/session/{session_id}/{sub}"}, status=404)


def session_git_view(handler: server._Handler, session_dir: pathlib.Path, sub: str) -> None:
    """Send a run's snapshot, diff, merge preview or receipt, or stream it; each runs git."""
    if sub == "":
        send_session_snapshot(handler, session_dir, repo=handler.cwd)
    elif sub == "events":
        handler.sse_session(session_dir)
    elif sub == "merge":
        handler.send_json(
            model.merge_preview_payload(handler.cwd, session_dir, handler.config_paths)
        )
    elif sub == "receipt":
        handler.send_json(review_routes.receipt_payload(handler.cwd, session_dir))
    else:
        q = parse.parse_qs(parse.urlsplit(handler.path).query)
        payload, why = model.commit_diff_payload(
            handler.cwd,
            session_dir,
            (q.get("sha") or [""])[0],
            cumulative=(q.get("cumulative") or ["0"])[0] in ("1", "true"),
        )
        handler.send_json(
            payload if payload is not None else {"error": why},
            status=200 if payload is not None else 422,
        )


def route_machine(handler: server._Handler, name: str, sub: str) -> None:
    """Dispatch `/api/machine/<name>[/<sub>]`."""
    machine_dir = model.machine_dir_for(handler.cwd, name)
    if machine_dir is None:
        handler.send_json({"error": f"no machine {name!r}"}, status=404)
        return
    try:
        if sub in MACHINE_GIT_VIEWS:
            server_files.under_git_policy(
                handler, functools.partial(machine_git_view, handler, machine_dir, sub)
            )
        elif sub == "session":
            handler.send_json(
                model.machine_session_snapshot(machine_dir, config_paths=handler.config_paths)
            )
        elif sub == "conversation":
            handler.send_json(model.machine_conversation_payload(machine_dir))
        elif sub == "draft":
            q = parse.parse_qs(parse.urlsplit(handler.path).query)
            shown = (q.get("state_dir") or [""])[0]
            state_dir = actions.machine_state_dir(handler.cwd, name, shown)
            handler.send_json(actions.question_draft_payload(state_dir, (q.get("id") or [""])[0]))
        else:
            handler.send_json({"error": f"not found: machine/{name}/{sub}"}, status=404)
    except schema.MachineError as exc:
        handler.send_json({"error": f"machine {name!r}: {'; '.join(exc.problems)}"}, status=422)


def machine_git_view(handler: server._Handler, machine_dir: pathlib.Path, sub: str) -> None:
    """Send a machine's snapshot, or stream it; each runs git."""
    if sub == "":
        handler.send_json(wire.machine_snapshot(machine_dir, repo=handler.cwd))
    else:
        handler.sse_machine(machine_dir)

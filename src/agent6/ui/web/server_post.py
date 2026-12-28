# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""Dispatch web POST requests after the server checks framing and sign-in."""

from __future__ import annotations

import functools
from typing import TYPE_CHECKING, Any

from agent6 import directive
from agent6.config import validation
from agent6.models import choices
from agent6.ui import parallel_preview, spawn, typed_picks
from agent6.ui.web import actions, auth, model, review_routes, server_bodies, server_files

if TYPE_CHECKING:
    from agent6.ui.web import server

# These session verbs start git in this process. A child CLI loads its own config.
SESSION_GIT_VERBS = frozenset({"fork", "merge", "undo"})
FILES_PREVIEW_PATHS = frozenset(
    {
        "/api/files/preview",
        "/api/files/preview/answers",
        "/api/files/preview/close",
        "/api/files/preview/remote",
        "/api/files/preview/renew",
        "/api/files/preview/scripts",
    }
)


def route_post(handler: server._Handler, path: str) -> None:  # noqa: PLR0911
    """Dispatch a POST by path.

    Attributes:
        message: The action's result text.
        draft: The machine-authoring draft identifier.

    Args:
        handler: The current request handler.
        path: The requested route path.
    """
    parts = path.strip("/").split("/")
    if path == "/api/login":
        login(handler)
        return
    if path in FILES_PREVIEW_PATHS:
        server_files.preview_action(handler, path)
        return
    if path == "/api/files/text":
        server_files.route_file_text(handler, write=True)
        return
    if path.startswith("/api/git/"):
        server_files.under_git_policy(
            handler,
            functools.partial(server_files.route_git_post, handler, path.removeprefix("/api/git/")),
        )
        return
    if path in ("/api/parallel_preview", "/api/pick", "/api/session/new"):
        route_composer_post(handler, path)
        return
    if path in ("/api/sessions/prune", "/api/sessions/remove_asks"):
        route_sessions_post(handler, path)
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
        route_config_post(handler, path)
        return
    if path == "/api/machine/create":
        body = server_bodies.MachineCreateBody.model_validate(handler.read_body())
        draft, err = actions.spawn_machine_create(handler.cwd, body.task, handler.config_paths)
        ok_or_err(handler, draft is not None, {"draft": draft}, err)
        return
    if path == "/api/machine/run":
        body = server_bodies.MachineRunBody.model_validate(handler.read_body())
        ok, msg = actions.spawn_machine_run(
            handler.cwd, body.file, handler.config_paths, restart=body.restart
        )
        ok_or_err(handler, ok, {"message": msg}, msg)
        return
    if len(parts) in (5, 6) and parts[:2] == ["api", "session"] and parts[3] == "findings":
        route_findings_post(handler, parts[2], parts[4:])
        return
    if len(parts) == 4 and parts[0] == "api" and parts[1] == "session":
        route_session_post(handler, parts[2], parts[3])
        return
    if len(parts) == 4 and parts[0] == "api" and parts[1] == "machine":
        route_machine_post(handler, parts[2], parts[3])
        return
    post_not_found(handler, f"not found: {path}")


def route_composer_post(handler: server._Handler, path: str) -> None:
    """Preview a composer draft, take a typed pick, or start new work.

    Attributes:
        session_id: The session created by new work.
        preview: The requested tasks and attempts, or the reason the draft cannot start.

    Args:
        handler: The current request handler.
        path: The requested route path.
    """
    if path == "/api/pick":
        post_pick(handler)
        return
    if path == "/api/parallel_preview":
        draft = server_bodies.ParallelPreviewBody.model_validate(handler.read_body())
        preview = parallel_preview.describe(
            draft.text,
            handler.cwd,
            handler.config_paths,
            preset=draft.preset,
            new_work=not draft.session_id,
            session_dir=model.session_dir_for(handler.cwd, draft.session_id)
            if draft.session_id
            else None,
        )
        handler.send_json({"preview": preview.text if preview is not None else ""})
        return
    body = server_bodies.NewWorkBody.model_validate(handler.read_body())
    session_dir, message = spawn.spawn_new_work(
        handler.cwd,
        body.mode,
        body.task,
        preset=body.preset,
        model=body.model,
        effort=body.effort,
        options=spawn.RunOptions(
            worktree=body.worktree, seed_from=body.seed_from, max_usd=body.max_usd
        ),
        config_paths=handler.config_paths,
        images=server_bodies.encoded(body.images),
    )
    session_id = session_dir.name if session_dir is not None else None
    payload = {"session_id": session_id}
    if session_id and message:
        payload["message"] = message
    ok_or_err(handler, session_id is not None, payload, message)


def post_pick(handler: server._Handler) -> None:
    """Answer a `/model`, `/effort` or `/preset` line; the page sets the picker that it names.

    Attributes:
        picker: The picker: `model`, `effort` or `preset`.
        value: The value it takes; empty on its row that adds no flag.
        label: The text of that row.
        text: The line to show: the pick, or the present value for a word alone.

    Args:
        handler: The current request handler.
    """
    body = server_bodies.PickBody.model_validate(handler.read_body())
    session_dir = model.session_dir_for(handler.cwd, body.session_id) if body.session_id else None
    if body.session_id and session_dir is None:
        handler.send_json({"error": f"no session {body.session_id!r}"}, status=404)
        return
    if (typed := directive.parse_pick(body.text)) is None:
        ok_or_err(handler, False, {}, f"{body.text!r} is no /model, /effort or /preset line")
        return
    outcome = typed_picks.next_pick(
        *typed,
        choices.Picks(body.preset, body.model, body.effort),
        cwd=handler.cwd,
        config_paths=handler.config_paths,
        mode=body.mode,
        session_dir=session_dir,
    )
    name = typed[0]
    row = {"picker": name, "value": getattr(outcome.picks, name), "label": outcome.label}
    ok_or_err(handler, outcome.did, {**row, "text": outcome.said}, outcome.said)


def route_findings_post(handler: server._Handler, session_id: str, rest: list[str]) -> None:
    """Dispatch a finding action: `<finding-id>/<action>`, or `fix` for several findings."""
    session_dir = model.session_dir_for(handler.cwd, session_id)
    if session_dir is None:
        post_not_found(handler, f"no session {session_id!r}")
        return
    if rest == ["fix"]:
        body = server_bodies.FixManyBody.model_validate(handler.read_body())
        status, payload = review_routes.fix_many(
            handler.cwd,
            session_dir,
            body.finding_ids,
            all_open=body.all_open,
            request_id=body.request_id,
            resume=body.resume,
            config_paths=handler.config_paths,
        )
    elif len(rest) == 2:
        status, payload = review_routes.act(
            handler.cwd, session_dir, rest[0], rest[1], handler.read_body(), handler.config_paths
        )
    else:
        post_not_found(handler, f"not found: /api/session/{session_id}/findings/{'/'.join(rest)}")
        return
    handler.send_json(payload, status=status)


def route_sessions_post(handler: server._Handler, path: str) -> None:
    """Dispatch the session-store maintenance writes."""
    if path == "/api/sessions/remove_asks":
        handler.read_body()  # drains the body for keep-alive framing
        ok, msg = actions.remove_asks(handler.cwd, handler.config_paths)
    else:
        body = server_bodies.PruneBody.model_validate(handler.read_body())
        ok, msg = actions.prune_sessions(
            handler.cwd, delete_squashed=body.delete_squashed, config_paths=handler.config_paths
        )
    ok_or_err(handler, ok, {"message": msg}, msg)


def route_config_post(handler: server._Handler, path: str) -> None:
    """Dispatch config leaf, entry and roster writes; an invalid config answers 422."""
    try:
        ok, msg = config_write(handler, path)
    except validation.ConfigError as exc:
        handler.send_json(
            {"ok": False, "error": server_bodies.config_invalid("saved", exc)}, status=422
        )
        return
    ok_or_err(handler, ok, {"message": msg}, msg)


def config_write(handler: server._Handler, path: str) -> tuple[bool, str]:
    """Return a config write's outcome: whether it landed, and its message."""
    if path == "/api/config/entry":
        body = server_bodies.EntryBody.model_validate(handler.read_body())
        ok, msg = actions.add_entry(
            handler.cwd,
            body.table,
            body.name,
            body.fields,
            repo=body.repo,
            config_paths=handler.config_paths,
        )
    elif path == "/api/config/entry/remove":
        body = server_bodies.EntryRemoveBody.model_validate(handler.read_body())
        ok, msg = actions.remove_entry(
            handler.cwd,
            body.table,
            body.name,
            preset=body.preset,
            repo=body.repo,
            config_paths=handler.config_paths,
        )
    elif path == "/api/config/reviewer":
        rb = server_bodies.ReviewerBody.model_validate(handler.read_body())
        ok, msg = actions.add_reviewer(
            handler.cwd,
            rb.model_dump(exclude={"repo"}),
            repo=rb.repo,
            config_paths=handler.config_paths,
        )
    elif path == "/api/config/reviewer/remove":
        removal = server_bodies.RemoveReviewerBody.model_validate(handler.read_body())
        ok, msg = actions.remove_reviewer(
            handler.cwd,
            removal.index,
            repo=removal.repo,
            preset=removal.preset,
            expected=removal.expected,
            config_paths=handler.config_paths,
        )
    elif path == "/api/config/preset":
        pb = server_bodies.PresetBody.model_validate(handler.read_body())
        ok, msg = actions.add_preset(handler.cwd, pb.name, repo=pb.repo)
    elif path == "/api/config/preset/remove":
        pb = server_bodies.PresetBody.model_validate(handler.read_body())
        ok, msg = actions.remove_preset(handler.cwd, pb.name)
    else:
        body = server_bodies.ConfigSetBody.model_validate(handler.read_body())
        if body.unset:
            ok, msg = actions.unset_config(
                handler.cwd, body.key, repo=body.repo, config_paths=handler.config_paths
            )
        else:
            ok, msg = actions.set_config(
                handler.cwd, body.key, body.value, repo=body.repo, config_paths=handler.config_paths
            )
    return ok, msg


def login(handler: server._Handler) -> None:
    """Answer a sign-in: the token for the server's secret, 403 for any other.

    Attributes:
        ok: Whether the secret was accepted.
        error: The refusal reason on a failed login.
        token: The bearer token on a successful login.

    Args:
        handler: The current request handler.
    """
    body = server_bodies.LoginBody.model_validate(handler.read_body())
    token = handler.server.session_token
    if not auth.token_matches(auth.session_token(body.secret), token):
        refusal = "that is not the secret this `agent6 web` was started with"
        handler.send_json({"ok": False, "error": refusal}, status=403)
        return
    handler.send_json({"ok": True, "token": token})


def post_not_found(handler: server._Handler, message: str) -> None:
    """Send 404 for a POST whose body was never read, closing the connection."""
    handler.close_connection = True
    handler.send_json({"error": message}, status=404)


def route_session_post(handler: server._Handler, session_id: str, verb: str) -> None:
    """Dispatch `/api/session/<id>/<verb>`."""
    if model.session_dir_for(handler.cwd, session_id) is None:
        post_not_found(handler, f"no session {session_id!r}")
        return
    if verb in SESSION_GIT_VERBS:
        server_files.under_git_policy(
            handler, functools.partial(session_git_verb, handler, session_id, verb)
        )
        return
    if verb == "steer":
        body = server_bodies.SteerBody.model_validate(handler.read_body())
        ok, msg = actions.steer(
            handler.cwd,
            session_id,
            body.text,
            foreground_target=body.foreground_target,
            config_paths=handler.config_paths,
            images=server_bodies.encoded(body.images),
        )
    elif verb == "approve":
        ab = server_bodies.ApproveBody.model_validate(handler.read_body())
        ok, msg = actions.approve(handler.cwd, session_id, ab.id, ab.answer)
    elif verb in ("answer", "draft"):
        ok, msg = question_post(handler, session_id, verb)
    elif verb == "resume":
        rb = server_bodies.ResumeBody.model_validate(handler.read_body())
        ok, msg = actions.resume_run(
            handler.cwd,
            session_id,
            rb.text,
            preset=rb.preset,
            route=rb.model,
            effort=rb.effort,
            merge=rb.merge,
            config_paths=handler.config_paths,
            images=server_bodies.encoded(rb.images),
        )
    elif verb == "stop":
        post_stop(handler, session_id)
        return
    elif verb == "stop_child":
        cb = server_bodies.StopChildBody.model_validate(handler.read_body())
        ok, msg = actions.stop_child(handler.cwd, session_id, cb.child)
    elif verb in ("compact", "clear"):
        handler.read_body()
        ok, msg = (
            actions.compact_run(handler.cwd, session_id)
            if verb == "compact"
            else actions.steer(handler.cwd, session_id, "/clear")
        )
    elif verb == "remove":
        handler.read_body()
        ok, msg = actions.remove_session(handler.cwd, session_id, handler.config_paths)
    elif verb == "review":
        handler.read_body()
        payload, err = actions.review_run(handler.cwd, session_id, handler.config_paths)
        ok_or_err(handler, payload is not None, payload or {}, err)
        return
    else:
        post_not_found(handler, f"not found: run/{session_id}/{verb}")
        return
    ok_or_err(handler, ok, {"message": msg}, msg)


def question_post(handler: server._Handler, session_id: str, verb: str) -> tuple[bool, str]:
    """Send the answers to a pending question set, or save them as its draft.

    Args:
        handler: The current request handler.
        session_id: The run.
        verb: `answer` sends; `draft` saves the unsent answers.

    Returns:
        Whether the write landed, and the note or the refusal.
    """
    if verb == "draft":
        db = server_bodies.DraftBody.model_validate(handler.read_body())
        return actions.save_question_draft(handler.cwd, session_id, db.id, db.draft)
    qb = server_bodies.AnswerBody.model_validate(handler.read_body())
    if qb.images:
        return False, "an answer takes no image; send the image as an instruction"
    return actions.answer_question(handler.cwd, session_id, qb.id, qb.answers)


def post_stop(handler: server._Handler, session_id: str) -> None:
    """Stop the run; a stop that did not land is a 422.

    Attributes:
        ok: Whether the stop landed.
        message: What the stop did, when it landed.
        error: Why it did not.
        how: `stopped`, `killed`, `requested`, `after_turn`, `dead` (no answer and nothing left to
            signal) or `children_stopped` (the run had ended, its live children were stopped) when
            it landed; `not_live` or `failed` when it did not.

    Args:
        handler: The current request handler.
        session_id: The run.
    """
    body = server_bodies.StopBody.model_validate(handler.read_body())
    out = actions.stop_run(handler.cwd, session_id, after_turn=body.after_turn)
    if out.ok:
        handler.send_json({"ok": True, "message": out.message, "how": out.how})
    else:
        handler.send_json({"ok": False, "error": out.message, "how": out.how}, status=422)


def session_git_verb(handler: server._Handler, session_id: str, verb: str) -> None:
    """Merge, undo or fork a run, each starting git in this process."""
    if verb == "merge":
        post_merge(handler, session_id)
        return
    handler.read_body()
    payload, err = (
        actions.undo_session(handler.cwd, session_id, handler.config_paths)
        if verb == "undo"
        else actions.fork_run(handler.cwd, session_id, handler.config_paths)
    )
    ok_or_err(handler, payload is not None, payload or {}, err)


def route_machine_post(handler: server._Handler, name: str, verb: str) -> None:
    """Dispatch `/api/machine/<name>/<verb>`."""
    if model.machine_dir_for(handler.cwd, name) is None:
        post_not_found(handler, f"no machine {name!r}")
        return
    if verb == "poke":
        pb = server_bodies.MachinePokeBody.model_validate(handler.read_body())
        ok, msg = actions.machine_poke(handler.cwd, name, data=pb.data, message=pb.message)
    elif verb == "stop":
        handler.read_body()
        ok, msg = actions.machine_stop(handler.cwd, name)
    elif verb == "steer":
        body = server_bodies.SteerBody.model_validate(handler.read_body())
        ok, msg = actions.machine_steer(handler.cwd, name, body.text, state_dir=body.state_dir)
    elif verb == "approve":
        ab = server_bodies.ApproveBody.model_validate(handler.read_body())
        ok, msg = actions.machine_approve(
            handler.cwd, name, ab.id, ab.answer, state_dir=ab.state_dir
        )
    elif verb == "answer":
        qb = server_bodies.AnswerBody.model_validate(handler.read_body())
        ok, msg = actions.machine_answer(
            handler.cwd, name, qb.id, qb.answers, state_dir=qb.state_dir
        )
    elif verb == "draft":
        db = server_bodies.DraftBody.model_validate(handler.read_body())
        ok, msg = actions.machine_save_draft(
            handler.cwd, name, db.id, db.draft, state_dir=db.state_dir
        )
    else:
        post_not_found(handler, f"not found: machine/{name}/{verb}")
        return
    ok_or_err(handler, ok, {"message": msg}, msg)


def post_merge(handler: server._Handler, session_id: str) -> None:
    """Merge the run; a conflict the run can resolve is a 422 naming the branch to merge in.

    Attributes:
        ok: Whether the merge succeeded or had nothing to merge.
        message: What the merge said when it did.
        error: What the merge said when it did not.
        resume_merge: The branch a resume merges into the run's work to resolve a conflict;
            present only on a conflict in a run with its own worktree.

    Args:
        handler: The current request handler.
        session_id: The run.
    """
    body = server_bodies.MergeBody.model_validate(handler.read_body())
    end, msg = actions.merge_run(
        handler.cwd,
        session_id,
        body.method,
        config_paths=handler.config_paths,
        titles=body.titles,
    )
    if end.resolve_with:
        handler.send_json({"ok": False, "error": msg, "resume_merge": end.resolve_with}, status=422)
    else:
        ok_or_err(handler, end.code == 0, {"message": msg}, msg)


def ok_or_err(handler: server._Handler, ok: bool, payload: dict[str, Any], err: str) -> None:
    """Send the payload under `ok`, or the error as 422.

    Attributes:
        ok: Whether the requested action succeeded.
        error: The failure reason when the action failed.

    Args:
        handler: The current request handler.
        ok: Whether the action succeeded.
        payload: The successful response fields.
        err: The refusal diagnostic.
    """
    if ok:
        handler.send_json({"ok": True, **payload})
    else:
        handler.send_json({"ok": False, "error": err}, status=422)

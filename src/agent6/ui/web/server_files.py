# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""Serve file, preview and git requests under the web server's route policies."""

from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING, Any
from urllib import parse

from agent6 import errors
from agent6.app.session import setup as session_setup
from agent6.config import layer, validation
from agent6.ui.web import files_edit, files_preview, git_model, review_routes, server_bodies
from agent6.vcs.git import policy as git_policy

if TYPE_CHECKING:
    from agent6.ui.web import server


def under_git_policy(handler: server._Handler, route: Callable[[], None]) -> None:
    """Run a route under the git policy this request's config gives, as a run's setup does.

    A config that does not load answers 422 with its error, and the route does not run.
    An event stream keeps the policy it started with for the stream's life.

    Args:
        handler: The current request handler.
        route: The route; its git runs on this thread.
    """
    try:
        cfg = layer.load_effective(handler.cwd, handler.config_paths).config
    except validation.ConfigError as exc:
        if handler.command == "POST":
            # The route reads the body; left unread, it would parse as the next request.
            handler.close_connection = True
        handler.send_json({"error": str(exc)}, status=422)
        return
    with git_policy.use(session_setup.git_ops_policy(cfg)):
        route()


def route_git_post(handler: server._Handler, sub: str) -> None:
    """Dispatch a Git page write; `GitWriteRefusedError` answers 409, git's own refusal 422.

    Attributes:
        message: The one-line outcome.
        sha: The commit a `commit` created.

    Args:
        handler: The current request handler.
        sub: The verb after `/api/git/`.
    """
    body = handler.read_body()
    cwd = handler.cwd
    try:
        if sub == "stage":
            payload = {
                "message": git_model.stage(
                    cwd, server_bodies.GitPathsBody.model_validate(body).paths
                )
            }
        elif sub == "unstage":
            payload = {
                "message": git_model.unstage(
                    cwd, server_bodies.GitPathsBody.model_validate(body).paths
                )
            }
        elif sub == "discard":
            payload = {
                "message": git_model.discard(
                    cwd, server_bodies.GitPathBody.model_validate(body).path
                )
            }
        elif sub == "commit":
            payload = git_model.commit(
                cwd, server_bodies.GitCommitBody.model_validate(body).message
            )
        elif sub == "branch":
            branch = server_bodies.GitBranchBody.model_validate(body)
            payload = {"message": git_model.create_branch(cwd, branch.name, branch.start_point)}
        elif sub == "switch":
            name = server_bodies.GitBranchBody.model_validate(body).name
            payload = {"message": git_model.switch(cwd, name)}
        elif sub == "fetch":
            wanted = server_bodies.GitFetchBody.model_validate(body)
            payload = {"message": git_model.fetch(cwd, wanted.remote, wanted.url, wanted.pull)}
        else:
            handler.send_json({"error": f"not found: /api/git/{sub}"}, status=404)
            return
    except git_model.GitWriteRefusedError as exc:
        handler.send_json({"ok": False, "error": str(exc)}, status=409)
        return
    except git_model.GitRequestError as exc:
        handler.send_json({"ok": False, "error": str(exc)}, status=422)
        return
    except errors.GitError as exc:
        # A read before the write's guard; the write's own failure is a GitRequestError.
        handler.send_json({"ok": False, "error": exc.safe_message}, status=422)
        return
    handler.send_json({"ok": True, **payload})


def preview_action(handler: server._Handler, path: str) -> None:
    """Change a preview's lease or permissions only for the signed-in UI."""
    try:
        if path == "/api/files/preview":
            body = files_preview.OpenPreviewBody.model_validate(handler.read_body())
            handler.send_json(handler.server.previews.open(body))
        else:
            key = files_preview.PreviewKeyBody.model_validate(handler.read_body()).key
            if path.endswith("/answers"):
                handler.send_json(handler.server.previews.take_answers(key))
                return
            if path.endswith("/renew"):
                handler.send_json({"ok": True, "changed": handler.server.previews.renew(key)})
                return
            if path.endswith("/close"):
                handler.server.previews.close(key)
            elif path.endswith("/remote"):
                handler.server.previews.allow_remote(key)
            else:
                handler.server.previews.allow_scripts(key)
            handler.send_json({"ok": True})
    except git_model.BlobTooLargeError as exc:
        handler.send_json({"error": str(exc)}, status=413)
    except files_edit.FileEditError as exc:
        handler.send_json({"error": str(exc)}, status=exc.status)
    except files_preview.READ_ERRORS as exc:
        handler.send_json({"error": str(exc)}, status=getattr(exc, "status", 422))


def preview_form(handler: server._Handler, path: str) -> None:
    """Accept field data from a sandboxed form, without granting a file write.

    Args:
        handler: The current request handler.
        path: The request path, `/preview/<key>/<file>`.

    Raises:
        PreviewError: The page, destination or field encoding is refused.
    """
    if handler.headers.get("Sec-Fetch-Dest") != "iframe" or handler.headers.get("Origin") != "null":
        raise files_preview.PreviewError(files_preview.REFUSAL, 403)
    if handler.headers.get_content_type() != "application/x-www-form-urlencoded":
        raise files_preview.PreviewError("Submit URL-encoded form fields.", 415)
    handler.server.previews.submit(path, handler.rfile.read(handler.body_length))
    # No Content keeps the page in the frame, with everything typed in it.
    handler.send_bytes(b"", "", status=204)


def route_preview(handler: server._Handler, path: str) -> None:
    """Serve a read capability with browser metadata and an opaque origin."""
    try:
        response = handler.server.previews.read(
            path, handler.headers.get("Sec-Fetch-Dest", ""), handler.headers.get("Host", "")
        )
    except git_model.BlobTooLargeError as exc:
        handler.send_bytes(str(exc).encode(), "text/plain; charset=utf-8", status=413)
    except files_preview.READ_ERRORS as exc:
        handler.send_bytes(
            str(exc).encode(), "text/plain; charset=utf-8", status=getattr(exc, "status", 422)
        )
    else:
        handler.send_bytes(response.data, response.content_type, csp=response.csp)


def route_file_text(handler: server._Handler, *, write: bool) -> None:
    """Read or save working-tree text for the signed-in operator."""
    try:
        if write:
            body = files_edit.FileTextBody.model_validate(handler.read_body())
            payload = files_edit.save(handler.cwd, body)
        else:
            query = parse.parse_qs(parse.urlsplit(handler.path).query)
            payload = files_edit.read(handler.cwd, query.get("path", [""])[0])
    except files_edit.FileEditError as exc:
        handler.send_json({"error": str(exc)}, status=exc.status)
        return
    handler.send_json(payload)


def route_git(handler: server._Handler, sub: str) -> None:
    """Dispatch `/api/git/<sub>`; a malformed or unknown rev, ref or path answers 422."""
    q = parse.parse_qs(parse.urlsplit(handler.path).query, keep_blank_values=True)

    def arg(name: str) -> str:
        return (q.get(name) or [""])[0]

    cwd = handler.cwd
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
        "graph": lambda: git_model.graph_payload(cwd, refs, limit=arg("limit"), skip=arg("skip")),
        "grep": lambda: git_model.grep_payload(
            cwd, arg("rev"), arg("q"), regex=arg("regex") == "1"
        ),
        "refs": lambda: git_model.refs_payload(cwd),
        "refusal": lambda: git_model.write_refusal_payload(cwd),
        "search": lambda: git_model.search_payload(cwd, arg("q"), regex=arg("regex") == "1"),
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
            send_blob(
                handler,
                git_model.blob_payload(cwd, arg("rev"), arg("path"), ignored=arg("ignored") == "1"),
            )
            return
        elif sub in reads:
            payload = reads[sub]()
        else:
            handler.send_json({"error": f"not found: /api/git/{sub}"}, status=404)
            return
    except git_model.BlobTooLargeError as exc:
        handler.send_json({"error": str(exc)}, status=413)
        return
    except (git_model.GitRequestError, errors.GitError) as exc:
        handler.send_json({"error": str(exc)}, status=422)
        return
    handler.send_json(payload)


def send_blob(handler: server._Handler, blob: git_model.BlobResponse) -> None:
    """Send a repository file's bytes so the browser can render them only as an image.

    The sandbox CSP gives a blob opened as a document (an SVG with a script) no origin,
    so it can never read the page's token; `nosniff` keeps the declared type.

    Args:
        handler: The current request handler.
        blob: The bytes and the type they are served under.
    """
    headers = [("X-Content-Type-Options", "nosniff")]
    if blob.attachment:
        headers.append(("Content-Disposition", "attachment"))
    handler.send_bytes(
        blob.data,
        blob.content_type,
        headers=tuple(headers),
        csp="sandbox; default-src 'none'; frame-ancestors 'none'",
    )

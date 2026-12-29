# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""Each git a web request starts runs under the config that request loaded.

The routes in `SERVER_CONFIG` keep the config the server started with. The test drives every name
the handler's dispatchers compare a path, view or verb with, so a new route fails it until a
request here reaches it.
"""

from __future__ import annotations

import ast
import dataclasses
import inspect
import json
import pathlib
import threading
import types
from collections.abc import Callable
from http import client
from typing import Any
from urllib import parse

import pytest

from agent6 import paths
from agent6.app import merge, worktrees
from agent6.app.session import setup as session_setup
from agent6.config import layer
from agent6.config import model as config_model
from agent6.sessions import layout, manifest
from agent6.ui import spawn
from agent6.ui.web import server as web_server
from agent6.ui.web import server_bodies, server_files, server_get, server_post
from agent6.vcs.git import command as git_command
from agent6.vcs.git import policy as git_policy
from agent6.vcs.git import read as git_read
from tests import review_helpers
from tests.unit import test_cli_sessions_list, test_machine_cli
from tests.unit import test_cli_sessions_merge as merge_tests
from tests.web import signin, test_web_server

RUN = "merged-run"
REVIEWED = "review-run"  # the session `review_helpers.reviewed_repo` records
DRAFT = "draft-AAAAAAAA"
MACHINE = "sweep-machine"
STATE = "0000-review"
PREVIEW_ACTIONS = ("answers", "renew", "remote", "scripts", "close")
# The hub, file editor, file previews and config page: their git keeps the server's startup config.
SERVER_CONFIG = ("/api/hub", "/api/files/text", "/api/files/preview", "/preview/", "/api/config")
# The names a dispatcher routes by, and the prefix tests it routes with.
ROUTED = {"path", "sub", "verb", "rest"}
PREFIXED = {"path.startswith", "sub.startswith"}
# Each dispatcher: the method, and the path below which it routes by the rest.
DISPATCHERS = {
    "do_GET": ("GET", ""),
    "do_POST": ("POST", ""),
    "route": ("GET", ""),
    "route_composer_post": ("POST", ""),
    "route_config_post": ("POST", ""),
    "route_draft": ("GET", f"/api/draft/{DRAFT}"),
    "route_file_text": ("GET", ""),
    "route_findings_post": ("POST", f"/api/session/{REVIEWED}/findings"),
    "route_git": ("GET", "/api/git"),
    "route_git_post": ("POST", "/api/git"),
    "route_machine": ("GET", f"/api/machine/{MACHINE}"),
    "route_machine_post": ("POST", f"/api/machine/{MACHINE}"),
    "route_post": ("POST", ""),
    "route_preview": ("GET", ""),
    "route_session": ("GET", f"/api/session/{RUN}"),
    "route_session_post": ("POST", f"/api/session/{RUN}"),
    "route_sessions_post": ("POST", ""),
}


def _strings(node: ast.AST) -> set[str]:
    return {
        n.value for n in ast.walk(node) if isinstance(n, ast.Constant) and isinstance(n.value, str)
    }


def _names(dispatcher: ast.FunctionDef, module: types.ModuleType) -> set[str]:
    """Return what a dispatcher compares its path, view or verb with: a name or a `/` prefix."""
    found: set[str] = set()
    for node in ast.walk(dispatcher):
        if isinstance(node, ast.Compare) and ast.unparse(node.left) in ROUTED:
            # A module table, such as `SESSION_GIT_VIEWS`, or literals.
            for right in node.comparators:
                table = getattr(module, ast.unparse(right), None)
                found |= set(table) if isinstance(table, frozenset) else _strings(right)
        elif isinstance(node, ast.Call) and ast.unparse(node.func) in PREFIXED:
            found |= _strings(node.args[0])
        elif isinstance(node, ast.AnnAssign | ast.Assign) and isinstance(node.value, ast.Dict):
            target = node.target if isinstance(node, ast.AnnAssign) else node.targets[0]
            if ast.unparse(target) == "reads":
                found |= {s for key in node.value.keys if key is not None for s in _strings(key)}
    return found


def _dispatchers() -> dict[str, set[str]]:
    """Resolve each dispatcher's route tables in the module that defines it."""
    found: dict[str, set[str]] = {}
    for module in (web_server, server_files, server_get, server_post):
        for node in ast.walk(ast.parse(inspect.getsource(module))):
            if not isinstance(node, ast.FunctionDef):
                continue
            if node.name.lstrip("_").startswith(("do_", "route")):
                assert node.name not in found
                found[node.name] = _names(node, module)
    return found


def _unswept(driven: list[tuple[str, str]]) -> set[tuple[str, str]]:
    """Return each dispatcher's names that no driven method and path reaches."""
    dispatchers = _dispatchers()
    assert set(dispatchers) == set(DISPATCHERS)
    unswept: set[tuple[str, str]] = set()
    for dispatcher, (method, under) in DISPATCHERS.items():
        rests = {
            path[len(under) :].removeprefix("/") if under else path
            for m, path in driven
            if m == method and path.startswith(under)
        }
        unswept |= {
            (dispatcher, name)
            for name in dispatchers[dispatcher]
            if not any(r == name or (name.endswith("/") and r.startswith(name)) for r in rests)
        }
    return unswept


def _repository(tmp_path: pathlib.Path, config: pathlib.Path) -> tuple[pathlib.Path, str, str]:
    """Return a repository holding a review, a merged run, a draft and a machine.

    Returns:
        The repository, the run's commit and the draft's commit.
    """
    root = tmp_path / "r"
    root.mkdir()
    review_helpers.reviewed_repo(root)
    merge_tests._setup_run(root, RUN, commits=[("a.txt", "one\n", "turn 1")])
    sha = merge_tests._git(root, "rev-parse", f"agent6/{RUN}")
    run = layout.SessionLayout(state_dir=paths.state_dir(root), session_id=RUN)
    events = (
        {"type": "session.start", "mode": "run", "user_task": "t"},
        {"type": "checkpoint.committed", "turn": 1, "sha": sha, "subject": "turn 1"},
        {"type": "question.prompt", "id": "question-1", "questions": [{"question": "Go?"}]},
    )
    run.logs_path.write_text("".join(json.dumps(e) + "\n" for e in events), encoding="utf-8")
    record = manifest.read_manifest(run.session_dir)
    merged = merge.execute_merge(
        root,
        layout=run,
        manifest=record,
        run_branch=f"agent6/{RUN}",
        target="main",
        method="merge",
        message="merge",
        cfg=config_model.Config(),
        identity=git_read.CommitIdentity(),
    )
    assert merged.status == "merged"
    (root / "page.html").write_text("<p>page</p>\n", encoding="utf-8")
    cfg = layer.load_effective(root, (config,)).config
    workspace = worktrees.child_worktree_root(cfg, root, DRAFT)
    workspace.mkdir(parents=True)
    merge_tests._git(workspace, "init", "-q")
    (workspace / "machine.asm.toml").write_text(test_web_server.TINY, encoding="utf-8")
    merge_tests._git(workspace, "add", "-A")
    merge_tests._git(workspace, "commit", "-qm", "draft it")
    draft_sha = merge_tests._git(workspace, "rev-parse", "HEAD")
    draft = layout.bucket_dir(paths.state_dir(root), "machines") / DRAFT
    draft.mkdir(parents=True)
    events = (
        {"type": "session.start", "mode": "machine", "user_task": "draft one"},
        {"type": "checkpoint.committed", "turn": 1, "sha": draft_sha, "subject": "draft it"},
    )
    (draft / "logs.jsonl").write_text(
        "".join(json.dumps(e) + "\n" for e in events), encoding="utf-8"
    )
    instance, _ = test_web_server._make_machine_with_state(root, MACHINE, STATE)
    # Only a machine with a run state commits, so only its page starts git.
    (instance / "machine.asm.toml").write_text(
        test_machine_cli.PARKED_RUN_MACHINE, encoding="utf-8"
    )
    return root, sha, draft_sha


def _requests(sha: str, draft_sha: str) -> list[tuple[str, str, dict[str, Any] | None]]:
    """Return a request for every route but a preview's, the ones that remove state last."""
    gets = [
        *(
            "/",
            "/favicon.svg",
            "/icon.svg",
            "/manifest.webmanifest",
            "/service_worker.js",
            "/metrics",
        ),
        *(
            "/api/server_metadata",
            "/api/hub",
            "/api/questions",
            "/api/path/completion?q=a",
            "/api/model_routes?mode=run",
        ),
        *("/api/config", "/api/config/entry_tables", "/api/config/reviewer_choices"),
        "/api/config/completion/model",
        "/api/directive/completion/models",
        f"/api/directive/completion/running?session={RUN}",
        "/api/files/text?path=README.md",
        "/api/git/blame?rev=HEAD&path=README.md",
        "/api/git/blob?rev=HEAD&path=README.md",
        f"/api/git/commit/{sha}",
        "/api/git/compare?base=HEAD~1&head=HEAD",
        "/api/git/diff?base=HEAD~1&head=HEAD&path=a.txt",
        "/api/git/findings?base=HEAD~1&head=HEAD",
        "/api/git/graph",
        "/api/git/grep?rev=HEAD&q=one",
        "/api/git/refs",
        "/api/git/refusal",
        "/api/git/search?q=turn",
        "/api/git/text?rev=HEAD&path=README.md",
        "/api/git/tree?rev=HEAD",
        "/api/git/worktree",
        *(f"/api/session/{RUN}{sub}" for sub in ("", "/conversation", "/events", "/findings")),
        f"/api/session/{RUN}/diff?sha={sha}",
        f"/api/session/{RUN}/draft?id=question-1",
        *(f"/api/session/{RUN}/{sub}" for sub in ("merge", "receipt", "restate")),
        f"/api/session/{RUN}/resume_defaults",
        *(f"/api/reviews/panel{sub}" for sub in ("", "/diff?path=new.txt")),
        "/api/reviews/panel/file?side=head&path=new.txt",
        *(f"/api/machine/{MACHINE}{sub}" for sub in ("", "/session", "/conversation", "/events")),
        f"/api/machine/{MACHINE}/draft?id=question-1&state_dir={STATE}",
        *(f"/api/draft/{DRAFT}{sub}" for sub in ("", "/conversation", "/events")),
        f"/api/draft/{DRAFT}/diff?sha={draft_sha}",
    ]
    question = {"id": "question-1", "state_dir": STATE}
    resolution = {"disposition": "intentional", "reason": "by design"}
    provider = {"table": "providers", "name": "local", "repo": False}
    posts: list[tuple[str, dict[str, Any]]] = [
        ("/api/login", {"secret": signin.SECRET}),
        ("/api/parallel_preview", {"text": "do it"}),
        ("/api/pick", {"text": "/model"}),
        ("/api/session/new", {"mode": "run", "task": "do it"}),
        ("/api/machine/create", {"task": "a machine"}),
        ("/api/machine/run", {"file": "machine.asm.toml"}),
        ("/api/config", {"key": "ui.theme", "value": "dark"}),
        ("/api/config/preset", {"name": "fast"}),
        ("/api/config/entry", {**provider, "fields": {"backend": "openai"}}),
        ("/api/config/reviewer", {"focus": "tests"}),
        ("/api/config/entry/remove", {**provider, "preset": ""}),
        ("/api/config/reviewer/remove", {"index": 0, "repo": False, "preset": "", "expected": {}}),
        ("/api/config/preset/remove", {"name": "fast"}),
        ("/api/files/text", {"path": "made.txt", "text": "x\n", "digest": None}),
        ("/api/git/stage", {"paths": ["new.txt"]}),
        ("/api/git/unstage", {"paths": ["new.txt"]}),
        ("/api/git/discard", {"path": "README.md"}),
        ("/api/git/commit", {"message": "nothing staged"}),
        ("/api/git/branch", {"name": "side"}),
        ("/api/git/switch", {"name": "main"}),
        ("/api/git/fetch", {"remote": "nowhere"}),
        *((f"/api/machine/{MACHINE}/{verb}", {}) for verb in ("poke", "stop")),
        (f"/api/machine/{MACHINE}/steer", {"text": "go", "state_dir": STATE}),
        (
            f"/api/machine/{MACHINE}/approve",
            {"id": "approval-1", "answer": "yes", "state_dir": STATE},
        ),
        (f"/api/machine/{MACHINE}/answer", {**question, "answers": ["yes"]}),
        (f"/api/machine/{MACHINE}/draft", {**question, "draft": ["y"]}),
        (
            f"/api/session/{REVIEWED}/findings/rename/resolve",
            {"request_id": "r1", "expected_version": 2, "resolution": resolution},
        ),
        (
            f"/api/session/{REVIEWED}/findings/fix",
            {"request_id": "r2", "all_open": True, "resume": True},
        ),
        (f"/api/session/{RUN}/steer", {"text": "go"}),
        (f"/api/session/{RUN}/approve", {"id": "approval-1", "answer": "yes"}),
        (f"/api/session/{RUN}/draft", {"id": "question-1", "draft": ["y"]}),
        (f"/api/session/{RUN}/answer", {"id": "question-1", "answers": ["yes"]}),
        (f"/api/session/{RUN}/resume", {"text": "more", "merge": "main"}),
        (f"/api/session/{RUN}/stop_child", {"child": f"{RUN}-p1-l1"}),
        *(
            (f"/api/session/{RUN}/{verb}", {})
            for verb in ("stop", "compact", "clear", "review", "merge")
        ),
        *((f"/api/session/{RUN}/{verb}", {}) for verb in ("fork", "undo", "remove")),
        ("/api/sessions/remove_asks", {}),
        ("/api/sessions/prune", {}),
    ]
    return [("GET", path, None) for path in gets] + [("POST", p, body) for p, body in posts]


def _send(port: int, method: str, path: str, body: Any, **headers: str) -> tuple[int, bytes]:
    """Send one request; an event stream is read up to its first event."""
    conn = client.HTTPConnection("127.0.0.1", port, timeout=30)
    try:
        payload = body if isinstance(body, bytes) or body is None else json.dumps(body)
        conn.request(method, path, payload, {"Content-Type": "application/json", **headers})
        resp = conn.getresponse()
        if not resp.getheader("Content-Type", "").startswith("text/event-stream"):
            return resp.status, resp.read()
        read = b""
        while b"data:" not in read:
            chunk = resp.read1(4096)
            assert chunk, f"{path} ended before its first event"
            read += chunk
        return resp.status, b""
    finally:
        conn.close()


def _drive(port: int, requests: list[tuple[str, str, Any]]) -> dict[tuple[str, str], int]:
    """Send every request, then open a preview and send its own; return each status."""
    signed = {"Authorization": signin.bearer(port)}
    secret = {"Authorization": f"Bearer {signin.SECRET}"}  # `/metrics` takes the web secret
    answered = {
        (method, path): _send(
            port, method, path, body, **(secret if path == "/metrics" else signed)
        )[0]
        for method, path, body in requests
    }
    page = {"rev": "WORKTREE", "path": "page.html"}
    status, opened = _send(port, "POST", "/api/files/preview", page, **signed)
    answered["POST", "/api/files/preview"] = status
    url, key = json.loads(opened)["url"], json.loads(opened)["key"]
    frame = {"Sec-Fetch-Dest": "iframe", "Origin": "null"}
    answered["GET", "/preview/"] = _send(port, "GET", url, None, **frame)[0]
    form = {"Content-Type": "application/x-www-form-urlencoded", **frame}
    answered["POST", "/preview/"] = _send(port, "POST", url, b"field=1", **form)[0]
    for action in PREVIEW_ACTIONS:
        path = f"/api/files/preview/{action}"
        answered["POST", path] = _send(port, "POST", path, {"key": key}, **signed)[0]
    return answered


def _keys(policy: git_policy.GitPolicy) -> git_policy.GitPolicy:
    """Return a policy's `[git]` keys, its jail opener set aside."""
    return dataclasses.replace(policy, jail=None)


@pytest.fixture
def git_starts(monkeypatch: pytest.MonkeyPatch) -> list[tuple[str, git_policy.GitPolicy]]:
    """Record each git start: the request it ran for, and the policy in force."""
    starts: list[tuple[str, git_policy.GitPolicy]] = []
    request = threading.local()
    for name in ("do_GET", "do_POST"):
        handle = getattr(web_server._Handler, name)

        def labelled(self: web_server._Handler, handle: Callable[..., None] = handle) -> None:
            request.route = f"{self.command} {parse.urlsplit(self.path).path}"
            handle(self)

        monkeypatch.setattr(web_server._Handler, name, labelled)
    invocation = git_command.invocation

    def recorded(*args: Any, **kwargs: Any) -> tuple[tuple[str, ...], dict[str, str]]:
        starts.append((getattr(request, "route", "no request"), git_policy.current_policy()))
        return invocation(*args, **kwargs)

    monkeypatch.setattr(git_command, "invocation", recorded)

    # A child agent6 loads its own config; only this process's git is under test.
    def run_no_child(*_args: object, **_kwargs: object) -> str:
        return "no child in this test"

    def start_no_child(*_args: object, **_kwargs: object) -> tuple[None, int, str]:
        return None, 0, "no child in this test"

    monkeypatch.setattr(spawn, "_run_cli", run_no_child)
    monkeypatch.setattr(spawn, "_spawn_and_wait", start_no_child)
    return starts


@pytest.fixture
def sweep(
    tmp_path: pathlib.Path, git_starts: list[tuple[str, git_policy.GitPolicy]]
) -> tuple[set[tuple[str, str]], git_policy.GitPolicy]:
    """Return the dispatched method/path pairs and the policy their git should use."""
    config = tmp_path / "web.toml"
    config.write_text("[web]\nmetrics_route = true\n", encoding="utf-8")
    root, sha, draft_sha = _repository(tmp_path, config)
    started = layer.load_effective(root, (config,)).config
    git_policy.set_policy(session_setup.git_ops_policy(started))  # as `agent6 web` does
    config.write_text(
        "[web]\nmetrics_route = true\n[git]\nrun_repo_drivers = true\n", encoding="utf-8"
    )
    # The `[git]` keys alone: each loaded config brings a jail opener of its own.
    wanted = _keys(session_setup.git_ops_policy(layer.load_effective(root, (config,)).config))
    assert wanted != _keys(git_policy.current_policy())
    srv = web_server.WebServer(("127.0.0.1", 0), root, "", (config,), secret=signin.SECRET)
    thread = threading.Thread(target=srv.serve_forever, daemon=True)
    thread.start()
    try:
        git_starts.clear()
        answered = _drive(srv.server_port, _requests(sha, draft_sha))
    finally:
        srv.shutdown()
        srv.server_close()
        thread.join(timeout=10)
    assert {route: status for route, status in answered.items() if status in (404, 500)} == {}
    return {(method, parse.urlsplit(path).path) for method, path in answered}, wanted


def test_route_sets_name_dispatched_routes(
    sweep: tuple[set[tuple[str, str]], git_policy.GitPolicy],
) -> None:
    """A stale gate can match a fallback handler, so check the HTTP sweep's independent names."""
    routes, _ = sweep
    gets = {path for method, path in routes if method == "GET"}
    posts = {path for method, path in routes if method == "POST"}
    assert gets >= web_server.PUBLIC_GET
    assert posts >= web_server.PUBLIC_POST
    assert posts >= server_post.FILES_PREVIEW_PATHS
    for sub in server_get.DRAFT_GIT_VIEWS:
        assert f"/api/draft/{DRAFT}/{sub}" in gets
    for sub in server_get.SESSION_GIT_VIEWS:
        assert f"/api/session/{RUN}" + (f"/{sub}" if sub else "") in gets
    for sub in server_get.MACHINE_GIT_VIEWS:
        assert f"/api/machine/{MACHINE}" + (f"/{sub}" if sub else "") in gets
    for verb in (*server_bodies.IMAGE_VERBS, *server_post.SESSION_GIT_VERBS):
        assert f"/api/session/{RUN}/{verb}" in posts
    assert _unswept(list(routes)) == set()


def test_every_route_runs_its_git_under_the_config_its_request_loads(
    sweep: tuple[set[tuple[str, str]], git_policy.GitPolicy],
    git_starts: list[tuple[str, git_policy.GitPolicy]],
) -> None:
    """A merged run's receipt ran its git under the config the server started with."""
    _, wanted = sweep
    started = {route for route, _ in git_starts}
    assert started >= {f"GET /api/session/{RUN}/receipt", f"GET /api/machine/{MACHINE}"}
    wrong = {
        route
        for route, policy in git_starts
        if _keys(policy) != wanted and not route.partition(" ")[2].startswith(SERVER_CONFIG)
    }
    assert wrong == set()


@pytest.mark.usefixtures("git_starts")  # it keeps the POSTs from starting an agent6
def test_a_closed_git_jail_is_a_refusal_with_its_reason(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A session, its events and merge, the config and a file's text answered 500 without the jail.

    The command line prints the reason. A view that needs no git answers as before.
    """
    config = tmp_path / "web.toml"
    config.write_text("[web]\nmetrics_route = true\n", encoding="utf-8")
    root, sha, draft_sha = _repository(tmp_path, config)
    started = layer.load_effective(root, (config,)).config
    git_policy.set_policy(session_setup.git_ops_policy(started))
    test_cli_sessions_list._close_git_jail(root, tmp_path, monkeypatch)
    srv = web_server.WebServer(("127.0.0.1", 0), root, "", (config,), secret=signin.SECRET)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    signed = {"Authorization": signin.bearer(srv.server_port)}
    try:
        answered = {
            f"{method} {parse.urlsplit(path).path}": _send(
                srv.server_port, method, path, body, **signed
            )
            for method, path, body in _requests(sha, draft_sha)
        }
    finally:
        srv.shutdown()
        srv.server_close()
    reason = f"agent6's git cannot run in the jail of {root}: "
    refused = {route: r[0] for route, r in answered.items() if reason in r[1].decode("utf-8")}
    assert {route: status for route, status in refused.items() if status != 422} == {}
    session, text = f"/api/session/{RUN}", "/api/files/text"
    assert set(refused) >= {
        *(f"GET {session}{sub}" for sub in ("", "/events", "/merge", "/diff")),
        *("GET /api/config", f"GET {text}", f"POST {text}", f"POST {session}/merge"),
    }
    needs_none = ("/conversation", "/findings", "/restate", "/draft", "/resume_defaults")
    works = {*(f"GET {session}{sub}" for sub in needs_none), "GET /api/hub", "GET /api/questions"}
    assert {answered[route][0] for route in works} == {200}
    assert {route: r[1] for route, r in answered.items() if r[0] == 500} == {}

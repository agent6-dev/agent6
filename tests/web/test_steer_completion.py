# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""Web completion offers the registered commands and matching workspace paths."""

from __future__ import annotations

import json
import pathlib
import subprocess
import threading

from agent6 import directive
from agent6.sessions import manifest
from agent6.ui.web import page, server
from tests.web import session_logs, signin


def test_the_served_page_offers_the_registered_commands_for_each_composer() -> None:
    encoded = page.CLIENT_JS.split("const composerCommands = ", 1)[1].split(";\n", 1)[0]
    assert json.loads(encoded) == {
        mode: [
            [
                c.name,
                "interrupt the model call, or move the running command to the background:"
                " Ctrl+Enter with plain text"
                if c.name == "/now"
                else c.help,
                c.completes,
            ]
            for c in directive.commands_for(mode)
        ]
        for mode in ("start", "plan/ask", "steer", "resume")
    }


def test_help_opens_locally_with_the_same_rows_as_completion() -> None:
    encoded = page.CLIENT_JS.split("const composerCommands = ", 1)[1].split(";\n", 1)[0]
    for rows in json.loads(encoded).values():
        assert ["/help", "list the commands at this prompt", ""] in rows
    for script in ("client_docks.js", "client_composer.js"):
        assert "openCommandHelp(commandRows())" in page.client_script(script)


def test_a_typed_stop_posts_the_one_stop() -> None:
    """`/stop` in the web composer calls the stop route, not a steer text."""
    assert "if (text === '/stop') {" in page.CLIENT_JS
    assert "postStop('/api/session/' + encodeURIComponent(id))" in page.CLIENT_JS


def test_the_client_copies_only_the_spinner() -> None:
    """The heartbeat frames are pinned: the client animates locally between polls.

    Every other field is rendered by the server; a static client cannot import the frames.
    """
    from agent6.viewmodel import format

    assert f"'{format.SPINNER_FRAMES}'" in page.CLIENT_JS
    # The timestamp is rendered by the server, in the timezone every other surface shows.
    assert "function when(" not in page.CLIENT_JS


def test_path_completion_lists_the_files_of_the_workspace_a_composer_writes_to(
    tmp_path: pathlib.Path,
) -> None:
    """New work completes in the repository; a worktree session completes in its worktree."""
    worktree = tmp_path / "wt"
    for root, name in ((tmp_path, "notes.md"), (worktree, "notes-wt.md")):
        subprocess.run(["git", "init", "-q", str(root)], check=True)
        (root / name).write_text("", encoding="utf-8")
    session = session_logs.write_run(tmp_path, "wt-run-AAAAAA", [], live=True)
    (session / manifest.MANIFEST_NAME).write_text(
        manifest.SessionManifest(mode="run", worktree=worktree).model_dump_json(),
        encoding="utf-8",
    )
    srv = server.WebServer(("127.0.0.1", 0), tmp_path, "", secret=signin.SECRET)
    threading.Thread(target=srv.serve_forever, daemon=True).start()

    def get(path: str) -> tuple[int, dict[str, object]]:
        conn = signin.SignedIn(srv.server_address[1])
        try:
            conn.request("GET", path)
            resp = conn.getresponse()
            return resp.status, json.loads(resp.read())
        finally:
            conn.close()

    try:
        assert get("/api/path/completion?q=no") == (
            200,
            {"paths": ["notes.md"], "more": 0, "common": "notes.md"},
        )
        assert get("/api/path/completion?q=no&session=wt-run-AAAAAA")[1]["paths"] == ["notes-wt.md"]
        assert get("/api/path/completion?q=no&session=gone")[0] == 404
    finally:
        srv.shutdown()
        srv.server_close()


def test_the_client_matches_the_shared_fragment_syntax() -> None:
    """The client's fragment and the Python one accept the same characters before and after `@`."""
    assert "/(?<![\\p{L}\\p{N}_@/])@([A-Za-z0-9_./-]*)$/u" in page.CLIENT_JS

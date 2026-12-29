from __future__ import annotations

import contextlib
import json
import os
import pathlib
import shutil
import socket
import subprocess
import sys
import time
from collections.abc import Callable, Generator, Iterator
from typing import TYPE_CHECKING
from urllib import parse

import pytest
from docs.screenshots import parallel_repo, seed

from tests import browser_env
from tests.web import signin

if TYPE_CHECKING:
    from playwright.sync_api import Browser, ConsoleMessage, Page, Playwright, Route


@pytest.fixture(scope="package")
def pw() -> Iterator[Playwright]:
    """One Playwright for the tests of this folder that a worker runs in a row.

    Its event loop runs in this thread until it closes: no test outside could start its own.
    """
    from playwright.sync_api import sync_playwright

    with sync_playwright() as playwright:
        yield playwright


@pytest.fixture(scope="package")
def chromium(pw: Playwright) -> Iterator[Browser]:
    """One Chromium for those tests: each opens a context of its own."""
    with pw.chromium.launch() as instance:
        yield instance


@pytest.fixture(scope="package")
def firefox(pw: Playwright) -> Iterator[Browser]:
    """One Firefox for those tests."""
    browser_env.require_installed(pw.firefox)
    with pw.firefox.launch() as instance:
        yield instance


@pytest.fixture
def browser(chromium: Browser) -> Browser:
    """The browser of a module that asks for no other."""
    return chromium


@contextlib.contextmanager
def _reserved_port() -> Generator[int]:
    """Keep the port out of other workers' ephemeral allocations until the server binds."""
    with socket.socket() as sock:
        # Both HTTP servers set SO_REUSEADDR, so they can bind over this non-listening socket.
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        sock.bind(("127.0.0.1", 0))
        yield int(sock.getsockname()[1])


def _homes(tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch) -> dict[str, str]:
    """Point this process and the server it starts at throwaway homes, with no provider key."""
    root = pathlib.Path(__file__).resolve().parents[2]
    home = tmp_path / "home"
    home.mkdir()
    env = {"PATH": os.environ["PATH"], "HOME": str(home), "PYTHONPATH": str(root / "src")}
    for name in ("XDG_CONFIG_HOME", "XDG_STATE_HOME", "XDG_DATA_HOME"):
        env[name] = str(tmp_path / name.lower())
        monkeypatch.setenv(name, env[name])
    # The test's cache home links the grammars already downloaded; an empty one downloads them.
    env["XDG_CACHE_HOME"] = os.environ["XDG_CACHE_HOME"]
    env["AGENT6_WEB_SECRET"] = signin.SECRET
    return env


# What a seeded tour may write: a preview, a file save, a stage and a commit.
_TOUR_WRITES = frozenset(
    {
        "/api/files/preview",
        "/api/files/preview/answers",
        "/api/files/preview/close",
        "/api/files/preview/renew",
        "/api/files/text",
        "/api/git/commit",
        "/api/git/stage",
    }
)


def _tour_request(method: str, path: str) -> bool:
    return method == "GET" or (method == "POST" and path in _TOUR_WRITES)


def _blocked_preview_script(text: str, _url: str) -> bool:
    """Chromium reports each script an HTML preview's sandbox refuses as a console error."""
    return text.startswith("Blocked script execution in ")


def _live_child_diff(text: str, url: str) -> bool:
    """A live child's commit is still in its clone, so its view's diff request answers 422."""
    return "422" in text and "/diff?sha=" in url


def _signed_in(
    repo: pathlib.Path,
    env: dict[str, str],
    tmp_path: pathlib.Path,
    browser: Browser,
    allowed: Callable[[str, str], bool],
    expected: Callable[[str, str], bool],
) -> Iterator[Page]:
    """Serve the repository through the real CLI and yield a signed-in page.

    Args:
        repo: The checkout `agent6 web` starts in.
        env: The server's whole environment.
        tmp_path: Where `server.log` goes.
        browser: The module's browser.
        allowed: Whether a request to the server, by method and path, may pass.
        expected: Whether a console error, by its text and source address, is the tour's own.

    Yields:
        The page; a refused request, a page error or any other console error fails the test
        at its end.
    """
    log = tmp_path / "server.log"
    with _reserved_port() as port, log.open("w") as output:
        base = f"http://127.0.0.1:{port}"
        server = subprocess.Popen(
            [
                sys.executable,
                str(pathlib.Path(sys.executable).with_name("agent6")),
                "--allow-root",
                "web",
                "--host",
                "127.0.0.1",
                "--port",
                str(port),
            ],
            cwd=repo,
            env=env,
            stdout=output,
            stderr=subprocess.STDOUT,
        )
        try:
            deadline = time.monotonic() + 20
            while True:
                assert server.poll() is None, log.read_text()
                try:
                    token = signin.token(port)
                    break
                except ConnectionRefusedError:
                    assert time.monotonic() < deadline, log.read_text()
                    time.sleep(0.1)
            with browser.new_context(viewport={"width": 1440, "height": 1000}) as context:
                context.add_init_script(
                    "if (window === top && location.pathname === '/') "
                    f"localStorage.setItem('a6-token', {json.dumps(token)})"
                )
                errors: list[str] = []

                def filtered(route: Route) -> None:
                    request = route.request
                    url = parse.urlsplit(request.url)
                    if url.netloc == f"127.0.0.1:{port}" and allowed(request.method, url.path):
                        route.continue_()
                    else:
                        errors.append(f"Unexpected request: {request.method} {request.url}")
                        route.abort()

                context.route("**/*", filtered)
                page = context.new_page()
                page.on("pageerror", lambda error: errors.append(str(error)))

                def console(message: ConsoleMessage) -> None:
                    address = message.location.get("url", "")
                    if message.type == "error" and not expected(message.text, address):
                        errors.append(message.text)

                page.on("console", console)
                page.goto(base)
                yield page
                assert not errors, errors
        finally:
            server.terminate()
            try:
                server.wait(timeout=10)
            except subprocess.TimeoutExpired:
                server.kill()
                server.wait(timeout=10)


@pytest.fixture
def tour_page(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, browser: Browser
) -> Iterator[Page]:
    """Serve the docs sessions and bundled Git history through the real CLI, without keys.

    The browser may save a file, stage it and commit it, as the recorded tour does; every
    other write is refused, so no tour starts or resumes a run.
    """
    seeds = pathlib.Path(__file__).resolve().parents[2] / "docs" / "screenshots" / "seed"
    repo = tmp_path / "repo"
    bundle = seeds / "stats-demo.bundle"
    subprocess.run(["git", "clone", "--quiet", str(bundle), str(repo)], check=True)
    subprocess.run(
        ["git", "-C", str(repo), "fetch", "--quiet", str(bundle), "+refs/agent6/*:refs/agent6/*"],
        check=True,
    )
    for key, value in (("user.name", "agent6 demo"), ("user.email", "demo@agent6.dev")):
        subprocess.run(["git", "-C", str(repo), "config", key, value], check=True)
    for page_file in (seeds / "pages").iterdir():
        shutil.copy(page_file, repo)
    env = _homes(tmp_path, monkeypatch)
    monkeypatch.setenv("AGENT6_DEMO_REPO", str(repo))
    seed.main()
    yield from _signed_in(repo, env, tmp_path, browser, _tour_request, _blocked_preview_script)


@pytest.fixture
def parallel_page(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    browser: Browser,
    request: pytest.FixtureRequest,
) -> Iterator[Page]:
    """Serve the live tours: one tape for the task and review, or one replay per child."""
    screenshots = pathlib.Path(__file__).resolve().parents[2] / "docs" / "screenshots"
    task = getattr(request, "param", "parallel") == "task"
    tape = "task-cassette.jsonl" if task else "temps-cassette.jsonl"
    repo = tmp_path / "repo"
    env = _homes(tmp_path, monkeypatch)
    monkeypatch.setenv("AGENT6_DEMO_REPO", str(repo))
    with _reserved_port() as proxy_port:
        parallel_repo.main(proxy_port, task=task)
        proxy = subprocess.Popen(
            [sys.executable, str(screenshots / "llm_proxy.py")],
            env={
                "AGENT6_PROXY_MODE": "replay",
                "AGENT6_PROXY_CASSETTE": str(screenshots / "seed" / tape),
                "AGENT6_PROXY_PORT": str(proxy_port),
                "AGENT6_PROXY_PER_CONVERSATION": "0" if task else "1",
                "AGENT6_PROXY_CHUNK_MS": "100",
            },
        )
        try:
            yield from _signed_in(
                repo, env, tmp_path, browser, lambda _method, _path: True, _live_child_diff
            )
        finally:
            # A tour that failed midway leaves its run and children live.
            agent6 = str(pathlib.Path(sys.executable).with_name("agent6"))
            subprocess.run(
                [sys.executable, agent6, "--allow-root", "stop", "--all"],
                cwd=repo,
                env=env,
                capture_output=True,
                check=False,
            )
            proxy.terminate()
            proxy.wait(timeout=10)

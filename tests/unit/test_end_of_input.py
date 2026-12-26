# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""A command whose input ends at a prompt: what it prints, its exit code and what it left behind."""

from __future__ import annotations

import io
import pathlib
import subprocess
import tomllib

import pytest

from agent6 import paths
from agent6.models import cache
from agent6.sessions import ipc_questions
from agent6.ui.cli import common, entry, model, steer_tty
from tests.unit import test_answer_cmd

_NO_INPUT = "ERROR: no input.\n"


@pytest.fixture(autouse=True)
def folder(tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch) -> pathlib.Path:
    """Return the working directory, empty, with nothing asked of the network."""
    repo = tmp_path / "repo"
    repo.mkdir()
    monkeypatch.chdir(repo)

    def no_models(*_args: object, **_kwargs: object) -> list[str]:
        return []

    def unreachable(*_args: object, **_kwargs: object) -> cache.KeyProbeResult:
        return cache.KeyProbeResult(ok=False, status="unreachable", detail="no network in a test")

    monkeypatch.setattr(model, "_models_for", no_models)
    monkeypatch.setattr(cache, "probe_provider_key", unreachable)
    return repo


def _typing(monkeypatch: pytest.MonkeyPatch, *answers: str) -> list[str]:
    """Answer each prompt in turn, end the input after the last; return the prompts asked.

    A test calls this itself: standard output is another stream while the fixtures run.
    """
    monkeypatch.setattr("sys.stdin.isatty", lambda: True)
    monkeypatch.setattr("sys.stdout.isatty", lambda: True)
    asked: list[str] = []
    left = iter(answers)

    def read(prompt: str = "") -> str:
        asked.append(prompt)
        for line in left:
            return line
        raise EOFError

    monkeypatch.setattr("builtins.input", read)
    return asked


def _config() -> dict[str, object]:
    """Return the global config file's tables, none for no file."""
    path = paths.global_config_path()
    return tomllib.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def test_mcp_add_writes_nothing(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Ctrl-D at `Add anyway?` ended as a crash: `unexpected EOFError` and a traceback file."""
    asked = _typing(monkeypatch)
    url = ["--url", "http://mcp.corp.example/mcp", "--token-env", "TOK"]
    assert entry.cli_main(["mcp", "add", "srv", *url]) == 1
    out, err = capsys.readouterr()
    assert (asked, out) == (["Add anyway? [y/N]: "], "")
    warning, last = err.splitlines()
    assert "plaintext http" in warning and last == "nothing was written to config."
    assert _config() == {}


_WORK_ANSWERS = ("work", "openai", "https://models.example/v1")
_BLOCK = {"providers": {"work": {"backend": "openai", "base_url": "https://models.example/v1"}}}
_SIGN_IN = {
    "issuer (blank for a key): ": "https://id.example",
    "client_id: ": "client",
    "token_endpoint: ": "https://id.example/token",
    "authorization_endpoint (blank for device): ": "https://id.example/auth",
    "device_authorization_endpoint (blank for none): ": "",
    "scopes (space-separated, blank for none): ": "",
}


@pytest.mark.parametrize(
    ("answers", "at", "held"),
    [
        ((), "Provider name [anthropic]: ", {}),
        (
            _WORK_ANSWERS[:1],
            "Backend for 'work' (anthropic/openai/chatgpt/responses/claude_code) [anthropic]: ",
            {},
        ),
        (_WORK_ANSWERS[:2], "Base URL [https://api.openai.com/v1]: ", {}),
        (_WORK_ANSWERS, "Credential for work (key/oauth/none) [key]: ", _BLOCK),
        *(
            ((*_WORK_ANSWERS, "oauth", *list(_SIGN_IN.values())[:i]), prompt, _BLOCK)
            for i, prompt in enumerate(_SIGN_IN)
        ),
    ],
    ids=lambda value: value.partition(" ")[0].strip(":") if isinstance(value, str) else "",
)
def test_connect_stops_and_takes_no_default(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    answers: tuple[str, ...],
    at: str,
    held: dict[str, object],
) -> None:
    """It took the URL shown, `key`, or an empty value, and went on to the next prompt."""
    asked = _typing(monkeypatch, *answers)
    assert entry.cli_main(["connect"]) == 2
    out, err = capsys.readouterr()
    assert (asked[-1], err) == (at, _NO_INPUT)
    assert "Next: " not in out and "Default model" not in out
    assert _config() == held
    assert not paths.secrets_path().exists()


@pytest.mark.parametrize("in_use", [False, True], ids=["no key", "a key in use"])
def test_connect_stores_no_key(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], in_use: bool
) -> None:
    """The end of the input at the key read as a blank line, which keeps or skips the key."""
    if in_use:
        monkeypatch.setenv("WORK_KEY", "sk-env")
        path = paths.global_config_path()
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text('[providers.work]\nbackend = "openai"\napi_key_env = "WORK_KEY"\n')
    _typing(monkeypatch, *_WORK_ANSWERS, "key")
    monkeypatch.setattr("sys.stdin", io.StringIO(""))
    assert entry.cli_main(["connect"]) == 2
    out, err = capsys.readouterr()
    assert err.startswith("API key for work (input masked, blank ") and err.endswith(_NO_INPUT)
    assert "No key entered" not in out and "Next: " not in out
    held = _config()["providers"]
    assert held == {
        "work": _BLOCK["providers"]["work"] | ({"api_key_env": "WORK_KEY"} if in_use else {})
    }
    assert not paths.secrets_path().exists()


@pytest.mark.parametrize("listed", [[], ["big", "tiny"]], ids=["no list", "a list"])
def test_connect_keeps_the_key_when_the_input_ends_at_the_model(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], listed: list[str]
) -> None:
    """The model was skipped with exit 0; the line that names the next command stays."""

    def models(*_args: object) -> list[str]:
        return listed

    def typed(_prompt: str) -> str:
        return "sk-typed"

    monkeypatch.setattr(model, "_models_for", models)
    monkeypatch.setattr(common, "read_secret", typed)
    asked = _typing(monkeypatch, *_WORK_ANSWERS, "key")
    assert entry.cli_main(["connect", "--no-verify"]) == 2
    out, err = capsys.readouterr()
    assert (asked[-1], err) == ("Model (name or number): " if listed else "Model: ", _NO_INPUT)
    assert out.splitlines()[-1] == (
        "Next: `agent6 model default work/<model>` to set the required default."
    )
    assert _config() == _BLOCK
    assert "sk-typed" in paths.secrets_path().read_text(encoding="utf-8")


@pytest.mark.parametrize(
    ("answers", "at"),
    [((), "Provider [work]: "), (("work",), "Model: ")],
    ids=["provider", "model"],
)
def test_model_stops(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    answers: tuple[str, ...],
    at: str,
) -> None:
    """It said `no provider given` or `no model given`, as after Enter."""
    path = paths.global_config_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text('[providers.work]\nbackend = "openai"\nbase_url = "http://localhost:1/v1"\n')
    before = _config()
    asked = _typing(monkeypatch, *answers)
    assert entry.cli_main(["model", "default"]) == 2
    assert (asked[-1], capsys.readouterr().err) == (at, _NO_INPUT)
    assert _config() == before


def test_answer_picks_no_set(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """The end of the input was Enter, none of the sets, with exit 0."""
    home = tmp_path / "home"
    home.mkdir()
    saved = test_answer_cmd._run_with_question(
        home, monkeypatch, questions=[{"question": "Which port?"}]
    )
    _typing(monkeypatch)
    typed: list[str | None] = [None, ""]

    def terminal(_text: str) -> str | None:
        return typed.pop(0)

    monkeypatch.setattr(steer_tty, "tty_prompt", terminal)
    assert entry.cli_main(["answer"]) == 2
    assert capsys.readouterr().err == _NO_INPUT
    assert entry.cli_main(["answer"]) == 0
    assert capsys.readouterr().err == ""
    assert not ipc_questions.saved_question_answers(saved.session_dir)


def _repository(repo: pathlib.Path) -> None:
    for args in (["init", "-qb", "main"], ["commit", "-q", "--allow-empty", "-m", "first"]):
        subprocess.run(["git", *args], cwd=repo, check=True)


def test_init_skips_every_step(
    folder: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Ctrl-D at a `[Y/n]` was a yes: it wrote the files, made a repository and committed."""
    repo = folder
    (repo / "Makefile").write_text("test:\n\ttrue\n", encoding="utf-8")
    config = paths.repo_config_path(repo)
    asked = _typing(monkeypatch)
    assert entry.cli_main(["init"]) == 0
    said = capsys.readouterr().out.splitlines()
    assert [prompt.partition(" to `")[0] for prompt in asked] == [
        f"Create the per-repo config file at {config}? [Y/n]: ",
        "  Set harness.verify.command",
        "Create a starter AGENTS.md (how agents should work in this repo)? [Y/n]: ",
        "This directory is not a git repository. Initialise one now? [Y/n]: ",
    ]
    for line in (
        "  skipped; using the global config + built-in defaults.",
        "  skipped harness.verify.command.",
        "  skipped AGENTS.md",
        "  Skipped. `agent6 run` needs a repo; run `git init` here first.",
    ):
        assert line in said, said
    assert [p.name for p in repo.iterdir()] == ["Makefile"] and not config.exists()


@pytest.mark.parametrize("tracked", [False, True], ids=["a new repository", "a repository"])
def test_init_commits_nothing(
    folder: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    tracked: bool,
) -> None:
    repo = folder
    if tracked:
        _repository(repo)
    asked = _typing(monkeypatch, "y", "y", *(() if tracked else ("y",)))
    assert entry.cli_main(["init"]) == 0
    said = capsys.readouterr().out.splitlines()
    if tracked:
        assert asked[-1] == (
            "Commit the agent6 scaffold now (`agent6 run` needs a clean tree)? [Y/n]: "
        )
        assert (
            "  Not committed. Before `agent6 run`: git add AGENTS.md"
            " && git commit -m 'chore: scaffold agent6 config'"
        ) in said
    else:
        assert asked[-1] == "Commit the files agent6 just created? [Y/n]: "
        assert "  Not committed. When ready: git add AGENTS.md && git commit" in said
    status = subprocess.run(
        ["git", "status", "--porcelain"], cwd=repo, check=True, capture_output=True, text=True
    )
    assert status.stdout == "?? AGENTS.md\n"


def test_init_keeps_what_is_there(folder: pathlib.Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The two `[y/N]` questions of `init`: the end of the input is a no there too."""
    repo = folder
    _repository(repo)
    (repo / "AGENTS.md").write_text("# Rules\n", encoding="utf-8")
    config = paths.repo_config_path(repo)
    config.parent.mkdir(parents=True, exist_ok=True)
    config.write_text('[harness.verify]\ncommand = ["true"]\n', encoding="utf-8")
    asked = _typing(monkeypatch)
    assert entry.cli_main(["init"]) == 0
    assert asked == [
        "  Re-infer and replace it? [y/N]: ",
        "AGENTS.md has no '## Verify command' section; append one? [y/N]: ",
    ]
    assert (repo / "AGENTS.md").read_text(encoding="utf-8") == "# Rules\n"
    assert config.read_text(encoding="utf-8") == '[harness.verify]\ncommand = ["true"]\n'

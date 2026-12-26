# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""Tests for the `agent6 init` setup wizard (granular + idempotent)."""

from __future__ import annotations

import pathlib

import pytest

from agent6 import paths
from agent6.config import layer
from agent6.tools import verify_infer
from agent6.ui.cli import init_wizard
from agent6.vcs.git import worktree_ops


@pytest.fixture(autouse=True)
def isolated_state(tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # Keep the per-repo config (out of the workspace) inside tmp_path.
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "state"))
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "cfg"))


def _repo(tmp_path: pathlib.Path, name: str = "repo") -> pathlib.Path:
    p = tmp_path / name
    p.mkdir()
    return p


def test_init_empty_dir_creates_scaffold(tmp_path: pathlib.Path) -> None:
    repo = _repo(tmp_path)
    rc = init_wizard.init_workspace(repo)  # default is non-interactive: accept defaults
    assert rc == 0
    assert paths.repo_config_path(repo).is_file()  # config lives OUT of the workspace
    assert not (repo / ".agent6").exists()
    assert (repo / "AGENTS.md").is_file()


def test_cmd_init_reports_invalid_config_cleanly(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """An invalid but parseable config makes `agent6 init` exit 2 with a repair pointer."""
    from agent6.ui.cli import entry as cli_entry

    repo = _repo(tmp_path)
    # A valid global with a provider, so the validator has a known-providers set to reject the typo.
    global_cfg = tmp_path / "cfg" / "agent6" / "config.toml"
    global_cfg.parent.mkdir(parents=True, exist_ok=True)
    global_cfg.write_text(
        '[providers.openrouter]\nbackend = "openai"\nbase_url = "https://openrouter.ai/api/v1"\n',
        encoding="utf-8",
    )
    # Invalid per-repo config: worker references a provider that does not exist.
    cfgp = paths.repo_config_path(repo)
    cfgp.parent.mkdir(parents=True, exist_ok=True)
    cfgp.write_text('[models.default]\nmodel = "typoprovider/x/y"\n', encoding="utf-8")

    monkeypatch.chdir(repo)
    monkeypatch.delenv("AGENT6_DEBUG", raising=False)
    rc = cli_entry.cli_main(["init", "--yes"])
    assert rc == 2
    err = capsys.readouterr().err
    assert err.startswith("ERROR: ")
    assert "typoprovider" in err  # the precise validation reason is surfaced
    assert "Fix or delete" in err  # init's own repair pointer survives
    assert "report this" not in err


def test_cmd_init_does_not_blame_repo_config_for_an_invalid_explicit_config(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    from agent6.ui.cli import entry as cli_entry

    repo = _repo(tmp_path)
    explicit = tmp_path / "broken.toml"
    explicit.write_text("not = [valid", encoding="utf-8")
    monkeypatch.chdir(repo)

    assert cli_entry.cli_main(["--config", str(explicit), "init", "--yes"]) == 2

    err = capsys.readouterr().err
    repair = err.splitlines()[-1]
    assert str(explicit) in err
    assert str(paths.repo_config_path(repo)) not in repair


def test_init_infers_verify_for_python_repo(tmp_path: pathlib.Path) -> None:
    repo = _repo(tmp_path)
    (repo / "pyproject.toml").write_text("[project]\nname='x'\n", encoding="utf-8")
    init_wizard.init_workspace(repo)
    cfg = layer.load_effective(repo).config
    # No .venv in this fresh repo, so python3 on PATH (see verify_infer).
    assert cfg.harness.verify.command == ("python3", "-m", "pytest", "-q")


@pytest.mark.usefixtures("jail_bin")
@pytest.mark.parametrize("flags", [[], ["--ecosystem", "go"]])
def test_init_go_uses_go_advice(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, flags: list[str]
) -> None:
    """A Go scaffold must not give Python advice or reject the explicit Go ecosystem."""
    from agent6.ui.cli import entry as cli_entry

    repo = _repo(tmp_path)
    (repo / "go.mod").write_text("module example.com/probe\n\ngo 1.22\n", encoding="utf-8")
    monkeypatch.chdir(repo)

    assert cli_entry.main(["init", "--yes", *flags]) == 0

    assert layer.load_effective(repo).config.harness.verify.command == ("go", "test", "./...")
    text = (repo / "AGENTS.md").read_text(encoding="utf-8")
    assert "Go toolchain" in text
    assert "go test ./..." in text
    assert "sandbox.home" in text
    assert "uv run" not in text and "python" not in text


@pytest.mark.parametrize(
    ("ecosystem", "advice"),
    [
        ("py", "uv run"),
        (
            "rust",
            "Use a system Rust toolchain, or explicitly grant the rustup directory.\n"
            "Keep Cargo dependencies available offline.\n",
        ),
        ("node", "package manager"),
        ("", ""),
    ],
)
def test_init_verify_advice_matches_the_ecosystem(
    tmp_path: pathlib.Path, ecosystem: str, advice: str
) -> None:
    """Python runner advice belongs only in a Python scaffold, not in every template."""
    repo = _repo(tmp_path)
    assert init_wizard.init_workspace(repo, ecosystem=ecosystem) == 0
    text = (repo / "AGENTS.md").read_text(encoding="utf-8")
    assert advice in text
    if ecosystem != "py":
        assert "uv run" not in text and "python" not in text


def test_init_of_a_rust_repository_names_no_rustup_variable(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The jail links a granted folder of the home at its place, so a gate needs no RUSTUP_HOME."""
    from agent6.ui.cli import entry as cli_entry

    repo = _repo(tmp_path)
    (repo / "Cargo.toml").write_text('[package]\nname = "probe"\n', encoding="utf-8")
    monkeypatch.chdir(repo)
    assert cli_entry.main(["init", "--yes"]) == 0
    text = (repo / "AGENTS.md").read_text(encoding="utf-8")
    assert (
        "full isolation has no route off this machine.\n"
        "Use a system Rust toolchain, or explicitly grant the rustup directory.\n"
        "Keep Cargo dependencies available offline.\n"
        "\n```bash\n"
    ) in text
    assert "RUSTUP_HOME" not in text


@pytest.mark.usefixtures("jail_bin")
def test_init_verify_from_agents_md(tmp_path: pathlib.Path) -> None:
    repo = _repo(tmp_path)
    (repo / "AGENTS.md").write_text("## Verify\n\n```bash\nmake test\n```\n", encoding="utf-8")
    init_wizard.init_workspace(repo)
    assert layer.load_effective(repo).config.harness.verify.command == ("make", "test")


def test_init_saves_no_gate_the_sandbox_cannot_run(
    tmp_path: pathlib.Path, capsys: pytest.CaptureFixture[str], jail_bin: pathlib.Path
) -> None:
    """A manifest whose runner the sandbox lacks is named with the reason, and nothing is saved.

    Saved unchecked, `npm test` aborted every later run at its first gate.
    """
    (jail_bin / "npm").unlink()
    repo = _repo(tmp_path)
    (repo / "package.json").write_text('{"scripts": {"test": "jest"}}', encoding="utf-8")
    init_wizard.init_workspace(repo)
    assert layer.load_effective(repo).config.harness.verify.command == "auto"
    out = capsys.readouterr().out
    assert (
        "passed over: package.json names `npm test --silent`, and the sandbox has no `npm`" in out
    )
    assert "no verify command could be inferred" in out


def test_init_never_overwrites_or_writes_suggested(tmp_path: pathlib.Path) -> None:
    repo = _repo(tmp_path)
    (repo / "pyproject.toml").write_text("[project]\nname='x'\n", encoding="utf-8")
    cfgp = paths.repo_config_path(repo)
    cfgp.parent.mkdir(parents=True, exist_ok=True)
    cfgp.write_text('[harness]\nverify.command = ["my-test"]\n', encoding="utf-8")
    (repo / "AGENTS.md").write_text("# mine\n", encoding="utf-8")

    init_wizard.init_workspace(repo)

    # Existing content untouched, NO .suggested siblings, verify not clobbered.
    assert (repo / "AGENTS.md").read_text(encoding="utf-8") == "# mine\n"
    assert not cfgp.with_name("config.toml.suggested").is_file()
    assert not (repo / "AGENTS.md.suggested").is_file()
    assert layer.load_effective(repo).config.harness.verify.command == ("my-test",)


def test_init_yes_keeps_an_explicit_empty_verify_command(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """`init --yes` read `[]` as unset and wrote the inferred pytest gate over it."""
    from agent6.ui.cli import entry as cli_entry

    repo = _repo(tmp_path)
    (repo / "pyproject.toml").write_text("[project]\nname='x'\n", encoding="utf-8")
    cfgp = paths.repo_config_path(repo)
    cfgp.parent.mkdir(parents=True, exist_ok=True)
    cfgp.write_text("[harness.verify]\ncommand = []\n", encoding="utf-8")
    monkeypatch.chdir(repo)

    assert cli_entry.main(["init", "--yes"]) == 0

    assert layer.load_effective(repo).config.harness.verify.command == ()
    assert "harness.verify.command already set (repo): []" in capsys.readouterr().out


@pytest.mark.parametrize("before", [None, b"build/\n.env"])
def test_init_never_touches_the_gitignore(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, before: bytes | None
) -> None:
    """`init --yes` appended agent6's entries to the repository's `.gitignore`, or created one."""
    from agent6.ui.cli import entry as cli_entry

    repo = _repo(tmp_path)
    worktree_ops.init_repo(repo)
    gitignore = repo / ".gitignore"
    if before is not None:
        gitignore.write_bytes(before)
    monkeypatch.chdir(repo)

    assert cli_entry.main(["init", "--yes"]) == 0

    assert (gitignore.read_bytes() if gitignore.exists() else None) == before


def test_init_never_rewrites_an_agents_md_it_cannot_decode(tmp_path: pathlib.Path) -> None:
    """The AGENTS.md append keeps non-UTF-8 bytes instead of writing U+FFFD back."""
    p = tmp_path / "AGENTS.md"
    original = "# Notes pour l'\xe9quipe\n".encode("latin-1")
    p.write_bytes(original)
    init_wizard._setup_agents_md(tmp_path, ecosystem="python", ask=lambda _p, _d: True)
    assert p.read_bytes() == original


def test_init_still_appends_to_a_utf8_agents_md(tmp_path: pathlib.Path) -> None:
    """The converse: a legitimate file keeps its accents and gains the section."""
    p = tmp_path / "AGENTS.md"
    p.write_text("# Team notes\n\nCafé.\n", encoding="utf-8")
    init_wizard._setup_agents_md(tmp_path, ecosystem="python", ask=lambda _p, _d: True)
    text = p.read_text(encoding="utf-8")
    assert "Verify command" in text
    assert "Café" in text


def test_init_next_steps_name_only_what_is_still_missing(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """The "Next:" block lists only what the effective config still lacks."""
    from agent6.ui.cli import entry as cli_entry

    repo = _repo(tmp_path)
    monkeypatch.chdir(repo)
    assert cli_entry.main(["init", "--yes"]) == 0
    out = capsys.readouterr().out
    assert "agent6 connect" in out and "agent6 model default" in out
    assert "verify is inferred per run" in out
    global_cfg = tmp_path / "cfg" / "agent6" / "config.toml"
    global_cfg.parent.mkdir(parents=True, exist_ok=True)
    global_cfg.write_text(
        '[providers.openrouter]\nbackend = "openai"\n'
        'base_url = "https://openrouter.ai/api/v1"\n'
        '[models.default]\nmodel = "openrouter/m"\n'
        "[harness]\nverify.command = ['true']\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("OPENROUTER_API_KEY", "k")
    assert cli_entry.main(["init", "--yes"]) == 0
    out = capsys.readouterr().out
    assert "agent6 connect" not in out and "agent6 model default" not in out
    assert out.endswith('\nNext:\n  agent6 run "<task>"\n')


def test_init_states_the_setup_command_a_lockfile_makes_obvious(tmp_path: pathlib.Path) -> None:
    """A starter AGENTS.md with no setup block left a `run --worktree` with no environment."""
    repo = _repo(tmp_path)
    (repo / "pyproject.toml").write_text("[project]\nname='x'\n", encoding="utf-8")
    (repo / "uv.lock").write_text("version = 1\n", encoding="utf-8")

    assert init_wizard.init_workspace(repo) == 0

    text = (repo / "AGENTS.md").read_text(encoding="utf-8")
    assert verify_infer.setup_from_agents_md(text) == ("uv", "sync")
    assert text.index("## Setup command") < text.index("## Verify command")


def test_init_writes_no_setup_block_without_a_lockfile(tmp_path: pathlib.Path) -> None:
    """A guessed setup command would fail every new worktree's first step."""
    repo = _repo(tmp_path)
    (repo / "pyproject.toml").write_text("[project]\nname='x'\n", encoding="utf-8")

    assert init_wizard.init_workspace(repo) == 0

    text = (repo / "AGENTS.md").read_text(encoding="utf-8")
    assert "## Setup command" not in text
    assert verify_infer.setup_from_agents_md(text) is None


def test_the_starter_agents_md_quotes_the_inferred_command(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A verify block is read back as a shell line, so an argv with spaces lands quoted."""
    repo = _repo(tmp_path)

    def _inferred(*_a: object, **_k: object) -> verify_infer.InferredVerify:
        return verify_infer.InferredVerify(
            ("sh", "-c", "pytest -q && ruff check"), "pyproject.toml", ()
        )

    monkeypatch.setattr(verify_infer, "infer_verify_command", _inferred)
    init_wizard._setup_agents_md(repo, ecosystem="python", ask=lambda _p, _d: True)
    text = (repo / "AGENTS.md").read_text(encoding="utf-8")
    assert "sh -c 'pytest -q && ruff check'" in text
    assert "sh -c pytest -q && ruff check" not in text

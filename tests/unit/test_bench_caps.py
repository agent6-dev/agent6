from __future__ import annotations

import pathlib
import subprocess

import pytest
from bench.coreagent import run as coreagent
from bench.longhorizon import run as longhorizon


@pytest.fixture
def launches(tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch) -> list[list[str]]:
    commands: list[list[str]] = []

    def capture(argv: list[str], **_kwargs: object) -> subprocess.CompletedProcess[str]:
        if argv[1] == "run":
            commands.append(argv)
        return subprocess.CompletedProcess(argv, 0, stdout="", stderr="")

    monkeypatch.setattr(subprocess, "run", capture)
    monkeypatch.setattr(coreagent, "RUNS_ROOT", tmp_path)
    monkeypatch.setattr(longhorizon, "RUNS_ROOT", tmp_path)
    return commands


def test_coreagent_passes_both_anthropic_caps(launches: list[list[str]]) -> None:
    """The fallback token limit left priced requests without the supplied dollar limit."""
    coreagent.one_run(
        task="textkit",
        model="test",
        provider="anthropic",
        condition="baseline",
        rep=1,
        budget=0.73,
        label="caps",
    )
    (argv,) = launches
    assert argv[-4:] == ["--max-usd", "0.73", "--max-tokens-fallback", "4400000"]


def test_longhorizon_scales_both_anthropic_caps(launches: list[list[str]]) -> None:
    """The scale reached the fallback token limit alone, not the session's dollar limit."""
    longhorizon.one_sequence(
        task="relay",
        model="test",
        provider="anthropic",
        condition="baseline",
        rep=1,
        budget_scale=0.624,
        timeout_scale=1,
        label="caps",
    )
    (argv,) = launches
    assert argv[-4:] == ["--max-usd", "1.25", "--max-tokens-fallback", "1372800"]

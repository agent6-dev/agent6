from __future__ import annotations

import json
import pathlib
import subprocess

import pytest
from bench import compare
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


@pytest.mark.parametrize("mark", ["=", "~"])
@pytest.mark.parametrize("name", ["run_perf", "run_perf_chatgpt", "run_perf_openrouter"])
def test_a_perf_script_reads_an_exact_and_an_estimated_cost(
    tmp_path: pathlib.Path, name: str, mark: str
) -> None:
    """An exact total, which the summary marks `=`, was recorded as 0."""
    script = pathlib.Path(__file__).parents[2] / "bench" / "perf" / f"{name}.sh"
    (line,) = [row for row in script.read_text().splitlines() if row.startswith("cost=$(")]
    output = tmp_path / "agent6.stdout"
    output.write_text(f"  Total: in=10 out=5 cost{mark}$1.23 of $5.00\n")
    done = subprocess.run(
        ["bash", "-euo", "pipefail", "-c", f'combined="$1"\n{line}\necho "$cost"', "bash", output],
        capture_output=True,
        text=True,
        check=True,
    )
    assert done.stdout == "1.23\n"


@pytest.mark.parametrize(("cost", "read"), [("=$1.23", 1.23), ("~$1.23", 1.23), ("~$?", 0.0)])
def test_compare_reads_an_exact_and_an_estimated_cost(
    tmp_path: pathlib.Path, cost: str, read: float
) -> None:
    """`bench/compare.py` read the estimate alone; a summary without a number stays 0."""
    summary = f"  Total: in=10 out=5 cost{cost} of $5.00"
    result = {"verify_pass": True, "wall_seconds": 2, "cost_summary": summary}
    (tmp_path / "result.json").write_text(json.dumps(result), encoding="utf-8")
    assert compare._read_result(tmp_path) == (True, read, 2.0)

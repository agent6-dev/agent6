from __future__ import annotations

import json
import pathlib

import pytest
from bench.coreagent import run

from agent6.config import model as config_model


@pytest.mark.parametrize("condition", sorted({*run.CONDITIONS, "verify_finish"}))
def test_every_condition_loads_with_a_default_route(tmp_path: pathlib.Path, condition: str) -> None:
    """Benchmark configs use qualified routes and current condition values."""
    path = tmp_path / "config.toml"
    path.write_text(
        run._provider_block("chatgpt", "test-model", ["bash", "verify.sh"], "high")
        + run.CONDITIONS[condition].format(ROOT=run.ROOT),
        encoding="utf-8",
    )
    cfg = config_model.load_config(path)
    assert cfg.models.default is not None
    assert cfg.models.default.provider == "chatgpt"
    assert cfg.models.default.model == "test-model"
    assert cfg.models.default.effort == "high"
    assert cfg.models.worker is None
    assert cfg.models.helper is None
    assert cfg.harness.parallel.tool is False
    assert cfg.harness.verify.command == ("bash", "verify.sh")
    worker = cfg.models.effective("worker")
    assert worker.verify == ("finish" if condition == "verify_finish" else "never")
    assert worker.decompose == ("on" if condition == "decompose" else "off")


def test_dry_run_builds_config_without_agent_or_grader(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Dry runs seed repos and configs without launching the installed agent."""
    monkeypatch.setattr(run, "RUNS_ROOT", tmp_path)
    monkeypatch.setattr(run, "AGENT6_BIN", "/no-agent-must-run")
    row = run.one_run(
        task="textkit",
        model="test-model",
        provider="chatgpt",
        condition="verify_finish",
        rep=0,
        budget=0.6,
        label="dry",
        effort="high",
        dry_run=True,
    )
    assert row["dry_run"] is True
    cfg = pathlib.Path(row["config"])
    assert config_model.load_config(cfg).models.effective("worker").verify == "finish"
    assert (cfg.parent / ".git").is_dir()
    assert not (cfg.parent / "agent.log").exists()
    assert "score" not in row
    assert not pathlib.Path(row["state_home"]).is_relative_to(cfg.parent)
    assert json.loads(json.dumps(row))["condition"] == "verify_finish"

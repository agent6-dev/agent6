from __future__ import annotations

import pathlib

import pydantic
import pytest

from agent6.config import (
    git_config,
    harness_config,
    model,
    model_roles,
    provider_config,
    sandbox_config,
)

_ROOT = pathlib.Path(__file__).resolve().parents[2]


@pytest.mark.parametrize(
    ("section", "field", "phrases"),
    [
        (
            harness_config.RoleModel,
            "effort",
            (
                "`auto`: `low` on openai-compatible reasoning models",
                "the model's own default elsewhere",
            ),
        ),
        (
            harness_config.VerifyConfig,
            "timeout_s",
            ("`run_command` uses `harness.command_checkin_s`",),
        ),
        (
            harness_config.HarnessConfig,
            "command_checkin_s",
            (
                "also caps each `read_background` wait",
                "`0`: no hand-back, no wait cap, and a foreground command dies at 600 s",
            ),
        ),
        (
            harness_config.RoleModel,
            "temperature",
            (
                "unset sends none",
                "refused at load on `chatgpt` and `claude_code`",
            ),
        ),
        (provider_config.OpenAIProviderEntry, "base_url", ('and for `backend = "responses"`',)),
        (
            provider_config.OpenAIProviderEntry,
            "base_url",
            (
                "The endpoint's address and path prefix",
                'required for `deployment = "vertex"` or `"azure"`',
            ),
        ),
        (
            git_config.GitConfig,
            "commit_per_turn",
            (
                "without moving HEAD",
                "resume from git, `sessions diff` and `sessions merge` degrade",
            ),
        ),
        (
            git_config.GitCommitConfig,
            "name",
            ("unset: `GIT_COMMITTER_NAME`, then the repository's `user.name`",),
        ),
        (
            sandbox_config.SandboxConfig,
            "hide_paths",
            ("skips these paths when staging changes", "keeps files the parent commit tracks"),
        ),
        (
            model_roles.ModelsConfig,
            "worker",
            (
                "`agent6 ask`",
                "their resumes",
                "machine agent states",
                "model-written squash message",
            ),
        ),
        (
            model_roles.ModelsConfig,
            "reviewer",
            (
                "`sessions review`",
                "`sessions compare`",
                "`--parallel` judge",
                "in-loop reviewers without a route",
            ),
        ),
        (model_roles.ModelsConfig, "planner", ("plan resumes",)),
        (
            model.Agent6Section,
            "preset",
            ("`none` (no preset, and lookup stops here)", "a `[presets.<name>]` table"),
        ),
    ],
    ids=[
        "effort-default",
        "verify-command-checkin",
        "command-timeout",
        "temperature",
        "responses-url",
        "deployment-url",
        "commit-history",
        "git-name",
        "hidden-tracked-files",
        "worker-consumers",
        "reviewer-consumers",
        "planner-resumes",
        "preset-lookup",
    ],
)
def test_field_description_matches_its_consumers(
    section: type[pydantic.BaseModel], field: str, phrases: tuple[str, ...]
) -> None:
    description = section.model_fields[field].description or ""
    for phrase in phrases:
        assert phrase in description


def test_commit_identity_docstring_names_environment_precedence() -> None:
    text = " ".join((git_config.GitCommitConfig.__doc__ or "").split())
    assert "`GIT_COMMITTER_NAME` and `GIT_COMMITTER_EMAIL`, then" in text


def test_settled_nudge_prose_arms_on_editing_progress() -> None:
    for path in ("guards.py", "nudges.py"):
        text = " ".join((_ROOT / "src/agent6/harness" / path).read_text().split())
        assert "a green verify or an editing step" in text
        assert "gateless run took an editing step" not in text.lower()
        assert "never re-runs verify leaves the settled detector unable to engage" not in text


def test_timeout_description_keeps_model_scoping_independent_of_gate_policy() -> None:
    """The scoped retry belongs to the model's timed-out call even under `never`."""
    description = harness_config.VerifyConfig.model_fields["timeout_s"].description or ""
    assert "harness call or model's `run_verify_command`" in description
    assert ".verify`" not in description


def test_finish_description_uses_any_verdict_not_only_a_green_one() -> None:
    description = harness_config.RoleModel.model_fields["verify"].description or ""
    assert harness_config.RoleModel().verify == "never"
    assert "uncovered final tree" in description
    extra = harness_config.RoleModel.model_fields["verify"].json_schema_extra
    assert isinstance(extra, dict)
    meanings = extra["choice_meanings"]
    assert isinstance(meanings, dict)
    assert meanings["finish"] == "Verify uncovered final tree at finish"
    assert "last green" not in description

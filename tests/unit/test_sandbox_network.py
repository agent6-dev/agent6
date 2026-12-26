# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""sandbox.network: isolation compatibility, machine refusals, and the self-confined supervisor.

The supervisor subprocess runs a machine `agent` state self-confined.
"""

from __future__ import annotations

import os
import pathlib
from typing import Any
from unittest import mock

import pytest

from agent6 import kinds
from agent6.app import confine, role_providers
from agent6.app.machine import agent
from agent6.config import model as config_model
from agent6.config import validation
from agent6.harness import loop as harness_loop
from agent6.machine import contracts
from agent6.sandbox import jail_launcher, jail_network
from agent6.tools import dispatch, target_policy
from agent6.vcs.git import read as git_read


def _cfg(network: str = "session") -> config_model.Config:
    return config_model.validate_config({"sandbox": {"network": network}})


# --- _is_loopback ----------------------------------------------------------


# --- check_network_support (isolation compatibility) ------------------------


def test_check_network_support_allows_session_under_full() -> None:
    assert confine.check_network_support(_cfg("session"), "full") is None


@pytest.mark.parametrize("isolation", ["partial", "none"])
def test_check_network_support_refuses_an_explicit_session_below_full(
    isolation: kinds.IsolationLevel,
) -> None:
    """An explicit `session` refuses wherever there is no network namespace; `auto` degrades.

    `none` ran a `session` config connected to the host network with nothing refused.
    """
    msg = confine.check_network_support(_cfg("session"), isolation)
    assert msg is not None and "'session'" in msg and f"'{isolation}'" in msg
    assert confine.check_network_support(_cfg("auto"), isolation) is None


def test_listed_is_the_value_auto_never_resolves_to() -> None:
    assert target_policy.resolve_network(_cfg("listed"), "full") == "listed"
    assert target_policy.resolve_network(_cfg("auto"), "full") == "session"


@pytest.mark.parametrize("isolation", ["partial", "none"])
def test_listed_refuses_below_full(isolation: kinds.IsolationLevel) -> None:
    """Below `full` nothing forces a command through the proxy."""
    assert confine.check_network_support(_cfg("listed"), "full") is None
    assert confine.check_network_support(_cfg("listed"), isolation) == (
        "sandbox.network = 'listed' requires sandbox.isolation = 'full': under"
        f" {isolation!r} a command shares this host's network, so the proxy would be advice a"
        " command can skip. Set sandbox.isolation = 'full', or sandbox.network = 'auto' or"
        " 'host' to accept that network."
    )


def test_listed_refuses_under_a_container() -> None:
    cfg = config_model.validate_config({"sandbox": {"network": "listed", "isolation": "container"}})
    assert confine.check_network_support(cfg, "none") == (
        "sandbox.network = 'listed' requires sandbox.isolation = 'full': a container's network"
        " is the runtime's, so the proxy would be advice a command can skip. Set"
        " sandbox.isolation = 'full', or sandbox.network = 'auto' or 'host' to accept that"
        " network."
    )


def test_a_listed_child_joins_the_session_network_as_a_session_child() -> None:
    """The word stays in Python: the launcher knows no `listed`."""
    policy = kinds.JailPolicy(cwd=pathlib.Path("/w"), argv=("true",), network="listed")
    assert jail_launcher.policy_spec(policy)["network"] == "session"
    with pytest.raises(jail_launcher.JailUnavailableError, match="session network"):
        jail_network.network_join_args(policy, None)


def test_only_explicit_states_fails_naming_sandbox_network() -> None:
    """`only_explicit_states` is refused: a state sets its own network in its config table."""
    with pytest.raises(validation.ConfigError, match=r"sandbox\.network"):
        _cfg("only_explicit_states")


# --- supervisor subprocess: machine_agent.run_one -------------------------


@pytest.fixture
def iso(monkeypatch: pytest.MonkeyPatch, tmp_path: pathlib.Path) -> pathlib.Path:
    gdir = tmp_path / "g"
    (gdir / "agent6").mkdir(parents=True, exist_ok=True)
    (gdir / "agent6" / "config.toml").write_text(
        '[providers.anthropic]\nbackend = "anthropic"\n'
        '[models.default]\nmodel = "anthropic/claude-x"\n',
        encoding="utf-8",
    )
    monkeypatch.setenv("XDG_CONFIG_HOME", str(gdir))
    return tmp_path


class _Dispatcher:
    """Stand in for the dispatcher; the agent closes it on its way out."""

    def __init__(self, **_kw: object) -> None:
        pass

    def close(self) -> None:
        pass


def test_run_one_returns_finish_payload(
    iso: pathlib.Path, tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from agent6.harness import loop_snapshot

    class _FakeWf:
        turns_reached = 1

        def __init__(self, **_kw: object) -> None:
            pass

        def run(
            self, _prompt: str, *, operator_task: str | None = None
        ) -> loop_snapshot.SessionResult:
            return loop_snapshot.SessionResult(
                reason="finish_session",
                completed=True,
                summary="done",
                turns=1,
                tool_calls=0,
                finish_payload={"label": "ok"},
            )

    def _fake(*_a: object, **_k: object) -> object:
        return object()

    monkeypatch.setattr(harness_loop, "Harness", _FakeWf)
    monkeypatch.setattr(role_providers, "build_role_provider", _fake)
    monkeypatch.setattr(role_providers, "side_actor_provider", _fake)
    monkeypatch.setattr(dispatch, "ToolDispatcher", _Dispatcher)

    req = agent.MachineAgentRequest(
        cwd=iso,
        root=iso,
        overlay={"models": {"default": {"model": "anthropic/claude-x"}}},
        isolation="none",  # no real sandbox: landlock is a no-op
        transcript_dir=tmp_path / "t",
        request=contracts.AgentRequest(prompt="go", timeout_s=5.0),
    )
    out = agent.run_one(req)
    assert out.reason == "finish_session"
    assert out.payload == {"label": "ok"}


def test_run_one_names_the_field_a_request_sets_wrong(
    iso: pathlib.Path, tmp_path: pathlib.Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """The refusal held the validation library's report: a class name, the input and a link."""
    req = agent.MachineAgentRequest(
        cwd=iso,
        root=iso,
        overlay={"models": {"default": {"model": "anthropic/claude-x"}}},
        isolation="none",
        transcript_dir=tmp_path / "t",
        request=contracts.AgentRequest(prompt="go", timeout_s=5.0, effort="bogus"),
    )
    assert agent.run_one(req).reason == "error"
    err = capsys.readouterr().err
    assert err.startswith("REFUSING: machine agent config error: models.worker.effort: Input")
    assert err.count("\n") == 1 and "input_value=" not in err


def _stub_loop(monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    """Stub the agent loop in machine_agent; return a dict capturing dispatcher kwargs."""
    from agent6.harness import loop_snapshot

    class _FakeWf:
        turns_reached = 1

        def __init__(self, **_kw: object) -> None:
            pass

        def run(
            self, _prompt: str, *, operator_task: str | None = None
        ) -> loop_snapshot.SessionResult:
            return loop_snapshot.SessionResult(
                reason="finish_session",
                completed=True,
                summary="d",
                turns=1,
                tool_calls=0,
                finish_payload={},
            )

    captured: dict[str, Any] = {}

    class _CapturingWf(_FakeWf):
        def __init__(self, **kw: object) -> None:
            super().__init__(**kw)
            captured["harness"] = kw

    def _disp(**kw: object) -> _Dispatcher:
        captured.update(kw)
        return _Dispatcher()

    def _prov(*_a: object, **_k: object) -> object:
        return object()

    monkeypatch.setattr(harness_loop, "Harness", _CapturingWf)
    monkeypatch.setattr(role_providers, "build_role_provider", _prov)
    monkeypatch.setattr(role_providers, "side_actor_provider", _prov)
    monkeypatch.setattr(dispatch, "ToolDispatcher", _disp)
    return captured


def test_run_one_drops_out_of_cwd_protect_paths(
    iso: pathlib.Path, tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    captured = _stub_loop(monkeypatch)
    inside = iso / "m.asm.toml"
    inside.write_text("x", encoding="utf-8")
    outside = tmp_path.parent / "evil.asm.toml"
    outside.write_text("x", encoding="utf-8")
    req = agent.MachineAgentRequest(
        cwd=iso,
        root=iso,
        overlay={"models": {"default": {"model": "anthropic/claude-x"}}},
        isolation="none",
        transcript_dir=tmp_path / "t",
        protect_paths=(inside, outside),
        request=contracts.AgentRequest(prompt="go", timeout_s=5.0),
    )
    agent.run_one(req)
    # Only the in-cwd path survives the subprocess-boundary re-validation.
    assert captured["extra_protect_paths"] == (inside.resolve(),)


_GIT_IDENTITY_KEYS = (
    "GIT_AUTHOR_NAME",
    "GIT_COMMITTER_NAME",
    "GIT_AUTHOR_EMAIL",
    "GIT_COMMITTER_EMAIL",
)


def test_run_one_hands_the_commit_identity_to_the_chain_and_the_jail_not_the_process(
    iso: pathlib.Path, tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The host-resolved identity is the state's `[git.commit]`; `os.environ` never carries it."""
    captured = _stub_loop(monkeypatch)
    for key in _GIT_IDENTITY_KEYS:
        monkeypatch.delenv(key, raising=False)
    req = agent.MachineAgentRequest(
        cwd=iso,
        root=iso,
        overlay={"models": {"default": {"model": "anthropic/claude-x"}}},
        isolation="none",
        transcript_dir=tmp_path / "t",
        commit_identity=git_read.CommitIdentity(name="Machine Bot", email="bot@example.com"),
        request=contracts.AgentRequest(prompt="go", timeout_s=5.0, mode="run"),
    )
    out = agent.run_one(req)
    assert out.reason == "finish_session"
    assert not any(key in os.environ for key in _GIT_IDENTITY_KEYS)
    chain = captured["harness"]["build_parts"](mock.MagicMock(mode="run", contract=None)).chain
    assert (chain.identity.name, chain.identity.email) == ("Machine Bot", "bot@example.com")
    # The dispatcher's config is what the jail policy reads its GIT_* env from.
    commit = captured["config"].git.commit
    assert (commit.name, commit.email) == ("Machine Bot", "bot@example.com")

# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""`probed_environment` asks the jail launcher itself whether `full` works.

`probe_userns_supported` runs `/usr/bin/unshare`, which is wrong in both directions: an AppArmor
profile can grant the jail binary userns but not unshare, and inside Docker with a relaxed seccomp
profile unshare succeeds while AppArmor denies the jail's mount.
"""

from __future__ import annotations

import dataclasses
import pathlib
import re

import pytest

from agent6 import kinds
from agent6.config import model as config_model
from agent6.sandbox import detect, jail, jail_launcher
from agent6.tools import policy


def _env(userns: bool, *, sandbox: bool = True) -> detect.Environment:
    return detect.Environment(
        in_container=False,
        container_signals=(),
        kernel=detect.KernelInfo(raw="7.0.0", major=7, minor=0),
        userns_supported=userns,
        landlock_abi=4 if sandbox else 0,
        seccomp_arch_supported=True,
        sandbox_available=sandbox,
    )


def _fail_probe() -> bool:
    pytest.fail("namespaces_work should not be called here")


def test_trial_launch_failure_reaches_refusal_and_degrade_reason(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A failed full-jail launch keeps its error, even when the unshare probe succeeds."""
    fake = tmp_path / "failjail"
    failure = "agent6-jail: fork failed: EAGAIN"
    fake.write_text(f"#!/bin/sh\necho '{failure}' >&2\nexit 1\n", encoding="utf-8")
    fake.chmod(0o755)
    monkeypatch.setenv("AGENT6_JAIL_BIN", str(fake))
    monkeypatch.delenv("AGENT6_DISABLE_SANDBOX", raising=False)
    monkeypatch.setattr(detect, "environment", lambda: _env(True))
    monkeypatch.setattr(detect, "apparmor_userns_restricted", lambda: True)
    jail.namespaces_work.cache_clear()
    try:
        env = detect.probed_environment()
        assert detect.resolve_isolation("auto", env) == "partial"
        reason = detect.degrade_reason(env) or ""
        assert "trial full jail launch" in reason
        assert repr(f"agent6-jail launcher exited 1: {failure}") in reason
        assert "AppArmor" not in reason
        with pytest.raises(detect.IsolationUnavailableError) as caught:
            detect.resolve_isolation("full", env)
        assert reason in str(caught.value)
    finally:
        jail.namespaces_work.cache_clear()


def _fake_launch(
    monkeypatch: pytest.MonkeyPatch, returncode: int, stderr: str = "", *, exec_failed: bool = False
) -> list[kinds.JailPolicy]:
    """Answer the probe's one launch with this outcome and record the policy it asked for."""
    launched: list[kinds.JailPolicy] = []

    def _run(policy: kinds.JailPolicy) -> kinds.CommandResult:
        launched.append(policy)
        return kinds.CommandResult(
            argv=policy.argv,
            returncode=returncode,
            stdout="",
            stderr=stderr,
            duration_s=0.0,
            exec_failed=exec_failed,
        )

    monkeypatch.setattr(jail, "run_in_jail", _run)
    jail.namespaces_work.cache_clear()
    return launched


_NO_PROC_REFUSAL = (
    "sandbox.isolation = 'full' is unavailable because the trial full jail launch failed:"
    ' "the jail has no /proc of its own (cat /proc/self/status exited 1), as in a container that'
    " masks /proc paths: Docker's `--security-opt systempaths=unconfined` or Podman's"
    " `--security-opt 'unmask=/proc/*'` lets the jail mount it\". Set sandbox.isolation ="
    " 'partial' (or 'auto') to run without namespaces while keeping Landlock + seccomp +"
    " NO_NEW_PRIVS."
)


def test_the_full_probe_reads_the_jails_own_proc(monkeypatch: pytest.MonkeyPatch) -> None:
    """The one launch that settles `full` ran `/usr/bin/true`, which passes with an empty /proc.

    In a container that masks /proc paths `auto` resolved `full`, and a run then died at start.
    """
    launched = _fake_launch(monkeypatch, 0)
    try:
        assert jail.namespaces_work() == jail.NamespaceProbe(True)
    finally:
        jail.namespaces_work.cache_clear()
    (policy,) = launched
    assert policy.argv == ("/usr/bin/cat", "/proc/self/status")
    assert (policy.isolation, policy.network) == ("full", "none")


def test_a_full_jail_without_its_own_proc_resolves_partial_and_refuses_full(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A `full` jail that cannot read /proc/self/status is not a `full` that works."""
    _fake_launch(monkeypatch, 1, "cat: /proc/self/status: No such file or directory")
    monkeypatch.setattr(detect, "environment", lambda: _env(True))
    monkeypatch.delenv("AGENT6_DISABLE_SANDBOX", raising=False)
    try:
        env = detect.probed_environment()
    finally:
        jail.namespaces_work.cache_clear()
    assert env.userns_supported is False
    assert detect.resolve_isolation("auto", env) == "partial"
    with pytest.raises(detect.IsolationUnavailableError) as caught:
        detect.resolve_isolation("full", env)
    assert str(caught.value) == _NO_PROC_REFUSAL
    assert (detect.degrade_reason(env) or "") in str(caught.value)


@pytest.mark.parametrize(
    ("returncode", "exec_failed"), [(127, True), (2, False), (124, False)], ids=str
)
def test_a_probe_failure_that_is_not_proc_keeps_its_own_text(
    monkeypatch: pytest.MonkeyPatch, returncode: int, exec_failed: bool
) -> None:
    """Only cat's own exit 1 means /proc is unreadable; another failure reports what it said."""
    _fake_launch(monkeypatch, returncode, "what the jail said", exec_failed=exec_failed)
    try:
        assert jail.namespaces_work() == jail.NamespaceProbe(False, "what the jail said")
    finally:
        jail.namespaces_work.cache_clear()


def _failed(failure: str, *signals: str) -> detect.Environment:
    """Return an environment with these signs of a container, whose trial `full` jail failed so."""
    return dataclasses.replace(
        _env(False),
        in_container=bool(signals),
        container_signals=signals,
        full_jail_failure=failure,
    )


_NAMESPACES = "agent6-jail launcher exited 2: agent6-jail: namespace setup failed: {}"
_EPERM = _NAMESPACES.format("EPERM: Operation not permitted")
_EACCES = _NAMESPACES.format("EACCES: Permission denied")


@pytest.mark.parametrize("signal", ["/.dockerenv", "/run/.containerenv"])
@pytest.mark.parametrize("failure", [_EPERM, _EACCES], ids=["EPERM", "EACCES"])
def test_a_container_without_namespaces_is_told_where_its_flags_are(
    failure: str, signal: str
) -> None:
    """The cause gave no way out. The error code does not tell which flags are missing."""
    env = _failed(failure, signal)
    cause = (
        f"the trial full jail launch failed: '{failure}'; this is a container, and"
        " https://agent6.dev/security/#known-limitations lists the flags that allow `full`"
    )
    assert detect.degrade_reason(env) == cause
    with pytest.raises(detect.IsolationUnavailableError) as caught:
        detect.resolve_isolation("full", env)
    assert str(caught.value) == (
        f"sandbox.isolation = 'full' is unavailable because {cause}. Set sandbox.isolation ="
        " 'partial' (or 'auto') to run without namespaces while keeping Landlock + seccomp +"
        " NO_NEW_PRIVS."
    )


@pytest.mark.parametrize(
    ("failure", "signals"),
    [
        (_EPERM, ()),
        ("the jail has no /proc of its own", ("/.dockerenv",)),
        (_EPERM, ("agent6-jail", "/.dockerenv")),
    ],
    ids=["no container", "no /proc", "an agent6 jail"],
)
def test_any_other_failed_trial_launch_keeps_its_text(
    failure: str, signals: tuple[str, ...]
) -> None:
    """No flag helps outside a container or in an agent6 jail, and the /proc text names its own."""
    env = _failed(failure, *signals)
    assert detect.degrade_reason(env) == f"the trial full jail launch failed: '{failure}'"


def test_the_security_page_lists_the_flags_where_the_cause_says() -> None:
    page = pathlib.Path(__file__).parents[2] / "docs" / "security.md"
    limits = page.read_text(encoding="utf-8").partition("\n## Known limitations\n")[2]
    listed = limits.partition("\n## ")[0].partition("flags allow `full`:\n")[2]
    for flag in ("seccomp=unconfined", "apparmor=unconfined", "systempaths=unconfined", "unmask="):
        assert flag in listed, flag


def test_probe_does_not_probe_where_there_is_no_sandbox(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A non-Linux host has no jail to ask."""
    monkeypatch.setattr(detect, "environment", lambda: _env(False, sandbox=False))
    monkeypatch.setattr(jail, "namespaces_work", _fail_probe)
    assert detect.probed_environment().detected_isolation == "none"


def test_probe_keeps_userns_when_the_jail_agrees(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(detect, "environment", lambda: _env(True))
    monkeypatch.setattr(jail, "namespaces_work", lambda: jail.NamespaceProbe(True))
    assert detect.probed_environment().userns_supported is True


def test_probe_drops_to_partial_when_the_jail_cannot_do_full(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A jail that fails its own probe resolves `auto` down, never announces `full` and then dies.

    The Docker case: `unshare` succeeds under a relaxed seccomp profile and AppArmor then denies the
    jail's `mount`.
    """
    monkeypatch.setattr(detect, "environment", lambda: _env(True))
    monkeypatch.setattr(jail, "namespaces_work", lambda: jail.NamespaceProbe(False, "trial failed"))
    env = detect.probed_environment()
    assert env.userns_supported is False
    assert env.detected_isolation == "partial"


def test_probe_upgrades_to_full_via_jail_probe(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # The AppArmor-isolation case: unshare blocked, but the jail binary can userns.
    monkeypatch.setattr(detect, "environment", lambda: _env(False))
    monkeypatch.setattr(jail, "namespaces_work", lambda: jail.NamespaceProbe(True))
    assert detect.probed_environment().userns_supported is True


def test_probe_refuses_over_a_binary_it_cannot_run(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The probe answers only the namespace question; an unusable binary's own refusal propagates.

    A 0644 or wrong-architecture AGENT6_JAIL_BIN is not "userns supported: False".
    """
    from agent6.app import preflight
    from agent6.app import reporter as app_reporter
    from agent6.app.session import runtime as session_runtime
    from agent6.config import model as config_model

    fake = tmp_path / "agent6-jail"
    fake.write_text("#!/bin/sh\n", encoding="utf-8")
    fake.chmod(0o644)
    monkeypatch.setenv("AGENT6_JAIL_BIN", str(fake))
    jail.namespaces_work.cache_clear()
    try:
        with pytest.raises(jail_launcher.JailUnavailableError, match=re.escape(str(fake))):
            detect.probed_environment()
        said: list[str] = []
        reporter = app_reporter.Reporter(out=said.append, err=said.append)
        with pytest.raises(preflight.SessionRefusedError):
            session_runtime.select_isolation(
                config_model.Config(),
                cwd=tmp_path,
                confirm_unconfined=lambda _level, _cfg: True,
                reporter=reporter,
            )
        assert any(str(fake) in line and "uv sync --reinstall-package" in line for line in said)
    finally:
        jail.namespaces_work.cache_clear()


def test_probe_stays_partial_when_jail_probe_fails(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(detect, "environment", lambda: _env(False))
    monkeypatch.setattr(jail, "namespaces_work", lambda: jail.NamespaceProbe(False, "trial failed"))
    assert detect.probed_environment().userns_supported is False


def test_probe_skips_probe_off_linux(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(detect, "environment", lambda: _env(False, sandbox=False))
    monkeypatch.setattr(jail, "namespaces_work", _fail_probe)  # not consulted
    assert detect.probed_environment().userns_supported is False


def test_degrade_reason_full_strength_is_none() -> None:
    assert detect.degrade_reason(_env(True)) is None


def test_degrade_reason_names_the_blocking_mechanism(monkeypatch: pytest.MonkeyPatch) -> None:
    """The degrade reason names the mechanism, since each has a different fix.

    AppArmor sysctl, max_user_namespaces or container policy; every reporting surface prints the
    line.
    """
    e = _env(False)
    monkeypatch.setattr(detect, "apparmor_userns_restricted", lambda: True)
    assert "apparmor_restrict_unprivileged_userns" in (detect.degrade_reason(e) or "")
    assert "agent6 system apparmor install" in (detect.degrade_reason(e) or "")

    monkeypatch.setattr(detect, "apparmor_userns_restricted", lambda: False)
    monkeypatch.setattr(detect, "_read_max_userns", lambda: "0")
    assert "user.max_user_namespaces = 0" in (detect.degrade_reason(e) or "")

    monkeypatch.setattr(detect, "_read_max_userns", lambda: "58135")
    import dataclasses

    assert "container" in (detect.degrade_reason(dataclasses.replace(e, in_container=True)) or "")
    assert "unshare -U -r true" in (detect.degrade_reason(e) or "")


def test_degrade_reason_covers_the_landlock_less_floor(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(detect, "apparmor_userns_restricted", lambda: False)
    monkeypatch.setattr(detect, "_read_max_userns", lambda: None)
    import dataclasses

    no_landlock = dataclasses.replace(_env(False), landlock_abi=0)
    reason = detect.degrade_reason(no_landlock) or ""
    assert "no Landlock" in reason
    assert detect.degrade_reason(_env(False, sandbox=False)) is not None


def test_unsupported_seccomp_arch_degrades_auto_and_refuses_explicit() -> None:
    """With no seccomp filter (off x86_64 and aarch64) `auto` degrades to `none`, `full` refuses."""
    import dataclasses

    e = dataclasses.replace(_env(True), seccomp_arch_supported=False)
    assert e.detected_isolation == "none"
    assert "seccomp filter" in (detect.degrade_reason(e) or "")
    for requested in ("full", "partial"):
        with pytest.raises(detect.IsolationUnavailableError, match="seccomp filter"):
            detect.resolve_isolation(requested, e)
    # auto and the explicit opt-out still resolve.
    assert detect.resolve_isolation("auto", e) == "none"
    assert detect.resolve_isolation("none", e) == "none"


def test_a_missing_launcher_degrades_auto_and_refuses_the_real_levels(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """No launcher: `auto` and `none` run unsandboxed with the cause; the real levels refuse."""
    monkeypatch.delenv("AGENT6_DISABLE_SANDBOX", raising=False)
    monkeypatch.setattr(detect, "environment", lambda: _env(True))
    monkeypatch.setattr(jail_launcher, "locate_jail_binary", lambda: None)
    monkeypatch.setattr(jail, "namespaces_work", _fail_probe)
    env = detect.probed_environment()
    assert env.launcher_found is False
    assert detect.resolve_isolation("none", env) == "none"
    assert detect.resolve_isolation("auto", env) == "none"
    assert "agent6-jail launcher" in (detect.degrade_reason(env) or "")
    for level in ("full", "partial"):
        with pytest.raises(detect.IsolationUnavailableError, match="agent6-jail launcher"):
            detect.resolve_isolation(level, env)


def test_a_disabled_sandbox_never_launches_the_probe(monkeypatch: pytest.MonkeyPatch) -> None:
    """`AGENT6_DISABLE_SANDBOX=1` needs no launcher at all."""
    monkeypatch.setenv("AGENT6_DISABLE_SANDBOX", "1")
    monkeypatch.setattr(detect, "environment", lambda: _env(True))
    monkeypatch.setattr(jail_launcher, "locate_jail_binary", lambda: None)
    monkeypatch.setattr(jail, "namespaces_work", _fail_probe)
    assert detect.resolve_isolation("auto", detect.probed_environment()) == "none"


def test_grants_follow_the_launchers_verdict_on_namespaces(
    tmp_path: pathlib.Path, host_tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`unshare` says `full`, the launcher says `partial`: a grant under the host's /tmp drops."""
    monkeypatch.delenv("AGENT6_DISABLE_SANDBOX", raising=False)
    monkeypatch.setattr(detect, "environment", lambda: _env(True))
    monkeypatch.setattr(jail_launcher, "locate_jail_binary", lambda: pathlib.Path("/usr/bin/true"))
    monkeypatch.setattr(jail, "namespaces_work", lambda: jail.NamespaceProbe(False, "trial failed"))
    root = tmp_path / "repo"
    root.mkdir()
    grant = host_tmp_path / "grant"
    grant.mkdir()
    assert not grant.is_relative_to(root.resolve())
    cfg = config_model.Config.model_validate({"sandbox": {"extra_write_paths": [str(grant)]}})
    grants = policy.resolve_grants(cfg, root)
    assert grants.write == ()
    (dropped,) = grants.dropped
    host_tmp = pathlib.Path("/tmp").resolve()
    assert (dropped.path, dropped.real, dropped.region) == (grant, grant, host_tmp)
    assert f"it sits inside {host_tmp}, which this run's commands write" in dropped.line()

    monkeypatch.setattr(jail, "namespaces_work", lambda: jail.NamespaceProbe(True))
    kept = policy.resolve_grants(cfg, root)
    assert kept.write == ((grant, grant),)
    assert not kept.dropped

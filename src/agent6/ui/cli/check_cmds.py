# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""The `agent6 check` pre-flight: sandbox, config, MCP and verify."""

from __future__ import annotations

import contextlib
import pathlib
import shlex

from agent6 import kinds
from agent6.app import confine, sandbox_paths, worktree_setup
from agent6.app.session import setup as session_setup
from agent6.config import layer, sandbox_config, validation
from agent6.config import model as config_model
from agent6.sandbox import detect, jail_launcher, tool_paths
from agent6.tools import host_gate, mcp_catalog, mcp_client, verify_infer
from agent6.ui.cli import check_render, check_sandbox, common, connect_mcp
from agent6.vcs.git import policy as git_policy
from agent6.viewmodel import config_view


def _cmd_check(config_paths: tuple[pathlib.Path, ...], *, section: str) -> int:
    """Run the selected pre-flight sections and print a summary.

    Nothing writes to the repo: MCP servers start as a run starts them, with the
    workspace read-only, just long enough to list their tools. The one network call
    is the provider's model listing, refreshed for pricing and never fatal.

    Args:
        config_paths: The invocation's `--config`.
        section: The section to run, or "all".

    Returns:
        0 when every selected check passes, 1 otherwise.
    """
    print(f"agent6 check: {'all sections' if section == 'all' else section}")
    print()

    checks: list[kinds.DoctorCheck] = []
    # Every section needs the config: the sandbox probes run under the isolation it selects.
    cfg: config_model.Config | None = None
    load_error: str | None = None
    try:
        cfg = layer.load_effective(pathlib.Path.cwd(), config_paths).config
    except (validation.ConfigError, OSError) as exc:
        load_error = str(exc)

    if load_error is not None:
        print(f"== config ==\n[FAIL] cannot load config: {load_error}\n")
        checks.append(kinds.DoctorCheck(name="config_load", status="FAIL", detail=load_error))

    if cfg is not None and section in {"all", "sandbox"}:
        print(common.sgr("== sandbox ==", "1"))
        checks.extend(check_sandbox.check_sandbox_section(cfg))
        print()

    if cfg is not None and section in {"all", "config"}:
        print("== config ==")
        checks.extend(_doctor_check_config(cfg))
        print()

    if cfg is not None and section in {"all", "mcp"}:
        print("== mcp ==")
        checks.extend(_doctor_check_mcp(cfg))
        print()

    if cfg is not None and section in {"all", "verify"}:
        print("== verify ==")
        checks.extend(_doctor_check_verify(cfg))
        print()

    print(common.sgr("== summary ==", "1"))
    failed = False
    for c in checks:
        check_render.result(c.status, c.name, c.detail)
        failed = failed or c.status == "FAIL"
    return 1 if failed else 0


def _probe_refusal(
    cfg: config_model.Config,
    env: detect.Environment,
    name: str,
    srv: sandbox_config.MCPServerEntry,
    isolation: kinds.IsolationLevel,
) -> str | None:
    """Return why the diagnostic leaves the server unstarted, or None when a read-only probe holds.

    A diagnostic never starts a server outside a run's confinement, so a write grant
    of any kind, or no jail at all, means no probe.

    Args:
        cfg: The config.
        env: The detected host.
        name: The server's key under `mcp.servers`.
        srv: The server's config entry.
        isolation: The resolved isolation level.

    Returns:
        The reason; None to probe it.
    """
    if srv.url:
        return None
    if isolation == "none":
        return (
            f"not probed: no jail ({session_setup.no_jail_cause(cfg, env)}); "
            "a run starts it unconfined"
        )
    sb = srv.sandbox
    if sb is not None and sb.unconfined:
        return (
            f"not probed: mcp.servers.{name}.sandbox.unconfined = true; a run starts it"
            " as configured, unconfined"
        )
    grants = (
        (f"mcp.servers.{name}.sandbox.extra_write_paths", sb.extra_write_paths if sb else ()),
        ("sandbox.extra_write_paths", cfg.sandbox.extra_write_paths),
        ("sandbox.extra_device_paths", cfg.sandbox.extra_device_paths),
    )
    for leaf, paths in grants:
        if paths:
            return (
                f"not probed: {leaf} grants writes ({', '.join(paths)}); a run starts it"
                " as configured"
            )
    return None


def _doctor_check_mcp(cfg: config_model.Config) -> list[kinds.DoctorCheck]:
    """Start each enabled MCP server as a run would, list its tools, then close it.

    A server a run would refuse is a FAIL row; one the diagnostic must not start is a
    WARN row; neither starts. A disabled or empty `[mcp]` is one PASS row.

    Args:
        cfg: The config.

    Returns:
        One row per server.
    """
    if not cfg.mcp.enabled or not cfg.mcp.servers:
        cause = "[mcp].enabled = false" if not cfg.mcp.enabled else "no servers configured"
        print(f"  (no MCP servers to check: {cause})")
        return [kinds.DoctorCheck(name="mcp", status="PASS", detail=f"not configured ({cause})")]
    try:
        env = detect.probed_environment()
        isolation = detect.resolve_isolation(cfg.sandbox.isolation, env)
    except (detect.IsolationUnavailableError, jail_launcher.JailUnavailableError) as exc:
        print(f"[FAIL] mcp: {exc}")
        return [kinds.DoctorCheck(name="mcp", status="FAIL", detail=str(exc))]
    root = pathlib.Path.cwd()
    out: list[kinds.DoctorCheck] = []
    probed: dict[str, sandbox_config.MCPServerEntry] = {}
    # The same refusals a run applies first: a probe never starts a server under a config
    # the run would refuse, such as `home = "tmp"` below `full`.
    servers: dict[str, sandbox_config.MCPServerEntry] = cfg.mcp.enabled_servers
    if (refusal := confine.startup_refusal(cfg, isolation, root, mcp_network=False)) is not None:
        detail = f"a run would refuse: {refusal}"
        print(f"  {detail}")
        out.append(kinds.DoctorCheck(name="mcp", status="FAIL", detail=detail))
        servers = {}
    for name, srv in sorted(servers.items()):
        if (refusal := confine.mcp_network_refusal(name, srv, isolation)) is not None:
            detail = f"a run would refuse: {refusal}"
            print(f"  {name}: {detail}")
            out.append(kinds.DoctorCheck(name=f"mcp.{name}", status="FAIL", detail=detail))
        elif (reason := _probe_refusal(cfg, env, name, srv, isolation)) is not None:
            print(f"  {name}: {reason}")
            out.append(kinds.DoctorCheck(name=f"mcp.{name}", status="WARN", detail=reason))
        else:
            probed[name] = srv
    if not probed:
        return out or [kinds.DoctorCheck(name="mcp", status="PASS", detail="no enabled servers")]
    with contextlib.ExitStack() as stack:
        # A server set to `session` joins the run's network, so one is opened for it.
        try:
            session_net = (
                stack.enter_context(
                    contextlib.closing(
                        session_setup.open_session_network(cfg, isolation, host_gate.Noted(), None)
                    )
                )
                if isolation == "full"
                and any(srv.effective_network == "session" for srv in probed.values())
                else None
            )
        except jail_launcher.JailUnavailableError as exc:
            print(f"[FAIL] mcp: {exc}")
            return [*out, kinds.DoctorCheck(name="mcp", status="FAIL", detail=str(exc))]
        try:
            specs = [
                session_setup.mcp_server_spec(cfg, root, isolation, name, srv, readonly=True)
                for name, srv in probed.items()
            ]
        except jail_launcher.JailUnavailableError as exc:
            # The jail's HOME cannot be made.
            print(f"[FAIL] mcp: {exc}")
            return [*out, kinds.DoctorCheck(name="mcp", status="FAIL", detail=str(exc))]
        confine.warn_cleartext_credential_endpoints(cfg)
        manager = mcp_client.MCPManager.start(specs, session_net=session_net)
        stack.callback(manager.close)
        out.extend(_mcp_rows(cfg, manager, sorted(probed)))
    return out


def _mcp_rows(
    cfg: config_model.Config, manager: mcp_client.MCPManager, names: list[str]
) -> list[kinds.DoctorCheck]:
    """Return and print the outcome of each server's probe."""
    out: list[kinds.DoctorCheck] = []
    by_server: dict[str, list[str]] = {}
    for d in manager.descriptors():
        by_server.setdefault(d.server_name, []).append(d.tool_name)
    why_missing = {f.name: f.error for f in manager.failures}
    for name in names:
        tools = by_server.get(name, [])
        ok = bool(tools)
        # A server that never started names its spawn error, not "no tools".
        if name in why_missing:
            detail = why_missing[name]
        else:
            count = (
                mcp_catalog.tool_count(len(tools)) if ok else "started but exposed no usable tools"
            )
            detail = (
                f"{count}, protocol {manager.protocol_version(name)},"
                f" network: {manager.networks[name]},"
                f" approve: {cfg.mcp.servers[name].approve}"
            )
            if notice := manager.probe_notice(name):
                print(f"  {notice}")
        # Read after the probe: the probe refreshes a stale token as a run does.
        if state := connect_mcp.credential_summary(cfg, name, failed=name in why_missing):
            detail += f", {state}"
        skips = mcp_catalog.skip_notices(manager.skipped().get(name, ()))
        print("\n".join([f"  {name}: {detail}", *(f"    {line}" for line in skips)]))
        out.append(
            kinds.DoctorCheck(name=f"mcp.{name}", status="PASS" if ok else "FAIL", detail=detail)
        )
    return out


def _doctor_check_verify(cfg: config_model.Config) -> list[kinds.DoctorCheck]:
    """Check the verify command without running it: argv non-empty, a command starts its head.

    Args:
        cfg: The config.

    Returns:
        The rows.
    """
    argv = list(cfg.harness.verify.argv)
    if not argv and not cfg.harness.verify.auto:
        detail = "[]: a run here goes gateless"
        print(f"  {detail}")
        return [kinds.DoctorCheck(name="verify.argv", status="INFO", detail=detail)]
    if not argv:
        # A run infers one from the deterministic tiers or goes gateless; say what this repo infers.
        inferred = worktree_setup.inferred_gate(cfg, pathlib.Path.cwd())
        passed = verify_infer.passed_over_text(inferred)
        nothing = "nothing here a run can use" if passed else "nothing here to infer from"
        detail = (
            f"auto; a run here infers {shlex.join(inferred.argv)} from {inferred.source}"
            if inferred.argv
            else f"auto; {nothing} (a run asks the helper model over the"
            " manifests, else goes gateless)"
        )
        if passed:
            detail += f"; passed over: {passed}"
        print(f"  {detail}")
        return [kinds.DoctorCheck(name="verify.argv", status="INFO", detail=detail)]
    head = argv[0]
    found = sandbox_paths.program_lookup(cfg, pathlib.Path.cwd()).find(head)
    ok = isinstance(found, str)
    if isinstance(found, tool_paths.HiddenTool):
        advice = found.advice
        remedy = advice.reason or (f"{advice.key} adds {found.target.parent}" if advice.key else "")
        detail = f"{found.link} leads to {found.target}, which commands cannot see"
        detail += f"; {remedy}" if remedy else ""
    else:
        detail = f"resolves to {found}" if ok else f"not found on the command PATH: {head!r}"
    print(f"  {head}: {detail}")
    print(f"  argv = {config_view.format_leaf('harness.verify.command', argv)}")
    print(f"  timeout = {cfg.harness.verify.timeout_s}s")
    return [kinds.DoctorCheck(name="verify.head", status="PASS" if ok else "FAIL", detail=detail)]


def _doctor_check_config(cfg: config_model.Config) -> list[kinds.DoctorCheck]:
    """Check the static config and the host's git: keys, default model, git policy and version.

    Args:
        cfg: The config.

    Returns:
        The rows.
    """
    out: list[kinds.DoctorCheck] = []
    if not cfg.providers:
        # With no provider, "every key resolves" is vacuously true, but a run would reject.
        detail_env = (
            "no providers configured yet; run `agent6 connect` (required before `agent6 run`)"
        )
        out.append(kinds.DoctorCheck(name="config.provider_keys", status="INFO", detail=detail_env))
    else:
        env_err = session_setup.check_provider_keys(cfg)
        ok_env = env_err is None
        detail_env = (
            "all referenced provider credentials resolve locally;"
            " remote authentication is not verified"
            if ok_env
            else env_err or ""
        )
        out.append(
            kinds.DoctorCheck(
                name="config.provider_keys",
                status="PASS" if ok_env else "FAIL",
                detail=detail_env,
            )
        )

    print(f"  provider keys: {detail_env}")
    if cfg.providers and cfg.models.resolve("default") is None:
        detail_model = (
            "no default model set; run `agent6 model default PROVIDER/MODEL`"
            " (required before `agent6 run`)"
        )
        print(f"  default model: {detail_model}")
        out.append(
            kinds.DoctorCheck(name="config.default_model", status="INFO", detail=detail_model)
        )
    detail_git = "push, --force and history rewrites are always refused; no setting enables them"
    print(f"  git policy: {detail_git}")
    out.append(kinds.DoctorCheck(name="config.git_policy", status="PASS", detail=detail_git))
    version = git_policy.installed_version()
    floor = ".".join(map(str, git_policy.GIT_FLOOR))
    if version is None:
        detail_version = f"cannot read the git version; agent6 needs git {floor} or newer"
    else:
        found = ".".join(map(str, version))
        detail_version = git_policy.unsupported_note() or (
            f"{found}; agent6 needs git {floor} or newer"
        )
    supported = version is not None and not git_policy.unsupported_note()
    print(f"  git version: {detail_version}")
    out.append(
        kinds.DoctorCheck(
            name="config.git_version",
            status="PASS" if supported else "FAIL",
            detail=detail_version,
        )
    )
    return out

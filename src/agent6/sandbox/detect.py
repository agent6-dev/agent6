# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""Detect the host's kernel, container and confinement capabilities.

A read-only leaf: imports only `agent6.kinds` and the sibling `landlock` probe.
Probes shell out with fixed argv only.
"""

from __future__ import annotations

import dataclasses
import functools
import os
import pathlib
import platform
import re
import subprocess
import sys

from agent6 import kinds
from agent6.sandbox import jail, jail_launcher, landlock

MACOS_NO_SANDBOX = "macOS has no local sandbox"
MACOS_ACCESS = (
    "Local commands have your filesystem, process and network access."
    " The native command supervisor cannot stop processes that leave the command's process group."
    " Killing the supervisor's worker can leave the whole group running."
)


@dataclasses.dataclass(frozen=True, slots=True)
class KernelInfo:
    """Parsed Linux kernel version."""

    raw: str
    major: int
    minor: int


@dataclasses.dataclass(frozen=True, slots=True)
class Environment:
    """The detected execution environment.

    Attributes:
        in_container: A container indicator is present; an agent6 jail counts as one.
        container_signals: The names of the indicators present.
        kernel: The running kernel's version.
        userns_supported: This process can create an unprivileged user namespace.
        landlock_abi: The probed Landlock ABI version, 0 without Landlock; the syscall
            probe, not a kernel-version guess, since a kernel can ship with the LSM
            compiled out or disabled via `lsm=`.
        seccomp_arch_supported: The jail's seccomp filter exists for this CPU.
            Both `full` and `partial` require an architecture supported by
            `apply_seccomp` in `jail/src/linux/seccomp.rs`.
        sandbox_available: The host is Linux.
        launcher_found: The `agent6-jail` launcher is installed; both `full` and `partial`
            run through it.
        full_jail_failure: The trial full-jail launch's failure text, when it failed.
    """

    in_container: bool
    container_signals: tuple[str, ...]
    kernel: KernelInfo
    userns_supported: bool
    landlock_abi: int
    seccomp_arch_supported: bool
    sandbox_available: bool
    launcher_found: bool = True
    full_jail_failure: str | None = None

    @property
    def detected_isolation(self) -> kinds.IsolationLevel:
        """The strongest jail isolation this environment can run.

        `full` needs user namespaces; without them `partial` keeps Landlock,
        seccomp and NO_NEW_PRIVS, and since Landlock is its only filesystem boundary
        it needs the Landlock probe to succeed. A host with neither, or no Linux
        kernel, resolves to `none`: unsandboxed and loudly warned by the caller,
        never a `partial` label that confines nothing.
        """
        if not self.sandbox_available or not self.seccomp_arch_supported:
            return "none"
        if not self.launcher_found:
            return "none"
        if self.userns_supported:
            return "full"
        return "partial" if self.landlock_abi >= 1 else "none"


_KERNEL_VERSION_RE = re.compile(r"^(\d+)\.(\d+)")


def _parse_kernel(raw: str) -> KernelInfo:
    """Return the major and minor version parsed from an osrelease string."""
    match = _KERNEL_VERSION_RE.match(raw)
    if match is None:
        return KernelInfo(raw=raw, major=0, minor=0)
    return KernelInfo(raw=raw, major=int(match.group(1)), minor=int(match.group(2)))


def read_kernel() -> KernelInfo:
    """Return the running kernel version from `/proc/sys/kernel/osrelease`."""
    try:
        raw = pathlib.Path("/proc/sys/kernel/osrelease").read_text(encoding="utf-8").strip()
    except OSError:
        return KernelInfo(raw="unknown", major=0, minor=0)
    return _parse_kernel(raw)


def read_init_comm() -> str:
    """Return pid 1's command name, or "" when /proc does not say."""
    try:
        return pathlib.Path("/proc/1/comm").read_text(encoding="utf-8").strip()
    except OSError:
        return ""


def detect_container_signals() -> tuple[str, ...]:
    """Return the names of the container indicators present; empty on a bare host."""
    signals: list[str] = []
    # Inside an agent6 jail pid 1 is the launcher; the jail refuses nested namespaces.
    if read_init_comm() == "agent6-jail":
        signals.append("agent6-jail")
    if pathlib.Path("/.dockerenv").exists():
        signals.append("/.dockerenv")
    # Rootless podman often lacks a "podman" token in /proc/1/cgroup; this file is its marker.
    if pathlib.Path("/run/.containerenv").exists():
        signals.append("/run/.containerenv")
    if os.environ.get("REMOTE_CONTAINERS") == "true":
        signals.append("REMOTE_CONTAINERS")
    if os.environ.get("CODESPACES") == "true":
        signals.append("CODESPACES")
    try:
        cgroup = pathlib.Path("/proc/1/cgroup").read_text(encoding="utf-8")
    except OSError:
        cgroup = ""
    if any(token in cgroup for token in ("docker", "containerd", "kubepods", "podman")):
        signals.append("cgroup")
    return tuple(signals)


def sandbox_disabled_by_env() -> bool:
    """Return whether `AGENT6_DISABLE_SANDBOX=1` is set.

    The env form of `--disable-sandbox`, read by `resolve_isolation`.
    A `machine run` supervisor resolves once and passes `none` to each agent
    subprocess in its request, which does not re-resolve. The LLM cannot set the
    launcher's environment.

    Returns:
        True only for the exact value `1`.
    """
    return os.environ.get("AGENT6_DISABLE_SANDBOX") == "1"


@functools.lru_cache(maxsize=1)
def probe_userns_supported() -> bool:
    """Return whether this process can create an unprivileged user namespace.

    `unshare -U -r true` is the side-effect-free probe; `full` needs it to succeed.
    Cached for the process lifetime.

    Returns:
        True when the probe exits 0 within 2 seconds; False otherwise, including
        without `/usr/bin/unshare`.
    """
    unshare = "/usr/bin/unshare"
    if not pathlib.Path(unshare).is_file():
        return False
    try:
        result = subprocess.run(  # fixed argv, no LLM input
            [unshare, "-U", "-r", "/usr/bin/true"],
            capture_output=True,
            timeout=2.0,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired):
        return False
    return result.returncode == 0


@functools.lru_cache(maxsize=1)
def probe_landlock_abi() -> int:
    """Return the kernel's Landlock ABI version, 0 when unavailable.

    Cached for the process lifetime.

    Returns:
        The version, 0 off Linux or without Landlock. A probe error also returns 0, so
        resolution refuses `partial`, and `auto` without user namespaces falls to `none`
        with a warning.
    """
    if not sandbox_available():
        return 0
    try:
        return max(0, landlock.landlock_abi())
    except landlock.LandlockError:
        return 0


def apparmor_userns_restricted() -> bool:
    """Return whether AppArmor restricts unprivileged user namespaces.

    Ubuntu 23.10+ ships `kernel.apparmor_restrict_unprivileged_userns=1`, so
    `full` can be unavailable with `unprivileged_userns_clone = 1`; the fix is
    `agent6 system apparmor install` or the sysctl at 0.

    Returns:
        True when the sysctl reads 1; False when its proc file cannot be read. The proc
        file is absent on non-AppArmor kernels.
    """
    try:
        raw = pathlib.Path("/proc/sys/kernel/apparmor_restrict_unprivileged_userns").read_text(
            encoding="utf-8"
        )
    except OSError:
        return False
    return raw.strip() == "1"


def sandbox_available() -> bool:
    """Return whether the host is Linux, the only platform with the kernel sandbox."""
    return sys.platform.startswith("linux")


def _read_max_userns() -> str | None:
    """Return `user.max_user_namespaces`, or None when unreadable."""
    try:
        return (
            pathlib.Path("/proc/sys/user/max_user_namespaces").read_text(encoding="utf-8").strip()
        )
    except OSError:
        return None


def _userns_block_cause(env: Environment) -> str:
    """Return the trial launch failure, or the standalone userns probe's diagnosis."""
    if env.full_jail_failure is not None:
        cause = f"the trial full jail launch failed: {env.full_jail_failure!r}"
        signals = env.container_signals
        blocked = "namespace setup failed" in env.full_jail_failure
        if blocked and signals and "agent6-jail" not in signals:
            # The error code does not tell which flags are missing, so none is named.
            cause += (
                "; this is a container, and https://agent6.dev/security/#known-limitations"
                " lists the flags that allow `full`"
            )
        return cause
    if apparmor_userns_restricted():
        return (
            "unprivileged user namespaces are blocked by AppArmor "
            "(kernel.apparmor_restrict_unprivileged_userns=1, the Ubuntu 23.10+ default); "
            "`agent6 system apparmor install` grants userns to just the jail binary"
        )
    if _read_max_userns() == "0":
        return (
            "unprivileged user namespaces are disabled (user.max_user_namespaces = 0); "
            "raise it to allow sandbox.isolation = 'full'"
        )
    if "agent6-jail" in env.container_signals:
        return "this process already runs inside an agent6 jail, which refuses nested namespaces"
    if env.in_container:
        return (
            "unprivileged user namespaces are blocked in this container "
            "(the runtime's seccomp/AppArmor policy)"
        )
    return "unprivileged user namespaces are blocked on this host (`unshare -U -r true` fails)"


def degrade_reason(env: Environment) -> str | None:
    """Return why `auto` resolves below `full` here, or None when it resolves to `full`.

    Every surface reporting an auto-selected level below `full` prints this, so a
    degraded level never appears without its cause.

    Args:
        env: The detected environment.

    Returns:
        The cause, as a clause to embed in a sentence, or None.
    """
    if not env.sandbox_available:
        return (
            MACOS_NO_SANDBOX
            if sys.platform == "darwin"
            else f"there is no Linux kernel sandbox on {sys.platform!r}"
        )
    if not env.seccomp_arch_supported:
        return (
            f"the jail's seccomp filter does not exist for {platform.machine()!r} "
            "(filters exist for x86_64 and aarch64)"
        )
    if not env.launcher_found:
        return (
            "the agent6-jail launcher was not found (reinstall the wheel, or set AGENT6_JAIL_BIN)"
        )
    if env.userns_supported:
        return None
    cause = _userns_block_cause(env)
    if env.landlock_abi < 1:
        return (
            f"{cause}; this kernel offers no Landlock either "
            "(needs Linux >= 5.13 with the Landlock LSM enabled)"
        )
    return cause


def environment() -> Environment:
    """Return the host's kernel, container indicators and confinement capabilities."""
    signals = detect_container_signals()
    return Environment(
        in_container=bool(signals),
        container_signals=signals,
        kernel=read_kernel(),
        userns_supported=probe_userns_supported(),
        landlock_abi=probe_landlock_abi(),
        seccomp_arch_supported=platform.machine() in ("x86_64", "aarch64"),
        sandbox_available=sandbox_available(),
    )


def probed_environment() -> Environment:
    """Return the environment with the jail launcher settling whether `full` works.

    The `unshare -U -r true` probe is wrong in both directions: an AppArmor profile can grant
    the launcher userns but not `unshare`, and Docker with a relaxed seccomp profile lets
    `unshare` succeed while AppArmor denies the launcher's `mount`. One launch of a `full` jail
    that reads its own /proc, cached for the process, settles it. No launch happens where no
    level could use the launcher: no Linux sandbox, no seccomp filter for this CPU, or
    `AGENT6_DISABLE_SANDBOX=1`.

    What `auto` resolves to in `mcr.microsoft.com/devcontainers/base:ubuntu` on an Ubuntu 26.04
    host with `kernel.apparmor_restrict_unprivileged_userns = 0` (measured 2026-12-25):

    - Docker 29.1.3: `partial`, and `full` only with all three of `--security-opt
      seccomp=unconfined`, `--security-opt apparmor=unconfined` and `--security-opt
      systempaths=unconfined`
    - rootful Podman 5.7.0: `partial`, and `full` with both `--security-opt
      apparmor=unconfined` and `--security-opt 'unmask=/proc/*'`
    - rootless Podman 5.7.0: `partial`, and `full` with `--security-opt 'unmask=/proc/*'`

    Returns:
        The environment, with `launcher_found` and `userns_supported` as the launcher found them.

    Raises:
        JailBinaryError: The launcher is installed but the kernel cannot execute it.
    """
    env = environment()
    if not env.sandbox_available or not env.seccomp_arch_supported or sandbox_disabled_by_env():
        return env
    if jail_launcher.locate_jail_binary() is None:
        return dataclasses.replace(env, userns_supported=False, launcher_found=False)
    probe = jail.namespaces_work()
    return dataclasses.replace(env, userns_supported=probe.works, full_jail_failure=probe.failure)


class IsolationUnavailableError(Exception):
    """The host cannot provide the requested `[sandbox] isolation`.

    A distinct type, so the refusal sites catch exactly this and no unrelated fault.
    """


def _non_linux_refusal(requested: str) -> str:
    """Return the Linux features the requested level needs and the alternatives here."""
    if sys.platform == "darwin":
        needs = "namespaces and seccomp" if requested == "full" else "Landlock and seccomp"
        return (
            f"sandbox.isolation = {requested!r} requires the Linux kernel sandbox ({needs})."
            f" {MACOS_NO_SANDBOX}. Set sandbox.isolation = 'auto' or explicitly choose 'none'"
            " to run unconfined. Choose 'container' for commands in a Linux container,"
            " or run agent6 on Linux."
        )
    return (
        f"sandbox.isolation = {requested!r} requires the Linux kernel sandbox "
        f"(Landlock + seccomp + namespaces), which is not available on "
        f"{sys.platform!r}. Set sandbox.isolation = 'auto' to run unsandboxed on this "
        f"platform, or run agent6 on Linux for kernel-enforced isolation."
    )


def resolve_isolation(requested: str, env: Environment) -> kinds.IsolationLevel:
    """Resolve `[sandbox] isolation` against the host.

    `auto` degrades to the strongest level the host offers; an explicit level the
    host cannot honor is refused, never downgraded.

    Args:
        requested: "auto", "full", "partial", "none" or "container".
        env: The detected environment.

    Returns:
        The level to run.

    Raises:
        IsolationUnavailableError: The host cannot provide the requested level, or the
            level is unknown.
    """
    if sandbox_disabled_by_env():
        requested = "none"
    # `container`: the launcher runs its `none` branch inside the container; the runtime is the
    # boundary, so no host namespace probe decides anything here.
    if not env.sandbox_available:
        if requested in ("auto", "none", "container"):
            return "none"
        raise IsolationUnavailableError(_non_linux_refusal(requested))
    if requested == "auto":
        # `none` is never silent: callers warn, and with auto-approved run_command a confirm
        # gate fires too.
        return env.detected_isolation
    if requested in ("none", "container"):
        # Self-authorizing: the config key, the flag and the env var are all operator-only.
        return "none"
    if requested in ("full", "partial") and not env.seccomp_arch_supported:
        raise IsolationUnavailableError(
            f"sandbox.isolation = {requested!r} requires the jail's seccomp filter, "
            f"which does not exist for {platform.machine()!r} (filters exist for "
            "x86_64 and aarch64). Set sandbox.isolation = 'auto' to run unsandboxed on "
            "this machine, or 'none' to opt out explicitly."
        )
    if not env.launcher_found:
        raise IsolationUnavailableError(
            f"sandbox.isolation = {requested!r} requires the agent6-jail launcher, which was not"
            " found. Install agent6 from a built wheel (it bundles the launcher), or build it with"
            " `cargo build --release --locked --manifest-path src/agent6/jail/Cargo.toml` and set"
            " AGENT6_JAIL_BIN to it; sandbox.isolation = 'auto' (or 'none') runs unsandboxed."
        )
    if requested == "full":
        if not env.userns_supported:
            raise IsolationUnavailableError(
                f"sandbox.isolation = 'full' is unavailable because {_userns_block_cause(env)}. "
                "Set sandbox.isolation = 'partial' (or 'auto') to run without namespaces "
                "while keeping Landlock + seccomp + NO_NEW_PRIVS."
            )
        return "full"
    if requested == "partial":
        if env.landlock_abi < 1:
            raise IsolationUnavailableError(
                "sandbox.isolation = 'partial' requires Landlock (Linux >= 5.13 "
                "with the Landlock LSM enabled), which this kernel does not provide. "
                "Set sandbox.isolation = 'auto', or 'none' to run unsandboxed."
            )
        if env.landlock_abi < 3:
            raise IsolationUnavailableError(
                "sandbox.isolation = 'partial' requires Landlock ABI 3 (Linux 6.2) "
                "to confine file truncation, but this kernel's Landlock is ABI "
                f"{env.landlock_abi}: a jailed command could truncate "
                "(truncate/ftruncate) files outside its write grants. Set "
                "sandbox.isolation = 'auto' to run with a warning, or upgrade the kernel."
            )
        return "partial"
    raise IsolationUnavailableError(f"unknown sandbox.isolation: {requested!r}")

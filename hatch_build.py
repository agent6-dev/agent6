# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""Build the host command launcher for standard and editable installs.

Linux builds agent6-jail. Release builds set AGENT6_JAIL_TARGET to a static
musl target so the jail does not depend on the build host's glibc.
Apple silicon builds agent6-launcher, an unconfined supervisor. The published
Mac wheel also carries two static Linux launchers for container transfer.

AGENT6_SKIP_JAIL_BUILD=1 or missing Cargo skips compilation. Without a host
binary the wheel stays pure Python. If Cargo fails, no wheel is built.

AGENT6_RIPGREP_FETCH=1 fetches the pinned ripgrep before compilation.
A wheel with a host binary also carries sandbox/_ripgrep/ if rg is there.
"""

from __future__ import annotations

import hashlib
import http.client
import io
import os
import platform
import shutil
import subprocess
import sys
import tarfile
import tomllib
import urllib.request
from pathlib import Path
from typing import Any, TypedDict, override

from hatchling.builders.hooks.plugin.interface import BuildHookInterface
from hatchling.builders.wheel import WheelBuilderConfig

_BIN = Path("src/agent6/sandbox/_bin")
_RIPGREP = Path("src/agent6/sandbox/_ripgrep")
_RIPGREP_FILES = ("COPYING", "LICENSE-MIT", "UNLICENSE", "rg")
_MACOS_MINIMUM = "11.0"


class RipgrepPin(TypedDict):
    """The `[tool.agent6.ripgrep]` table of `pyproject.toml`."""

    url: str
    version: str
    sha256: dict[str, str]


class FetchError(Exception):
    """A fetch that wrote nothing; the message says why."""


def fetch_ripgrep(root: Path, target: str) -> None:
    """Replace the bundled ripgrep and its licences with the pinned release.

    Args:
        root: The project directory.
        target: The target triple for the ripgrep archive.

    Raises:
        FetchError: No pin, a failed download, a hash mismatch or a missing file.
    """
    config = tomllib.loads((root / "pyproject.toml").read_text(encoding="utf-8"))
    pin: RipgrepPin = config["tool"]["agent6"]["ripgrep"]
    hashes = pin["sha256"]
    if target not in hashes:
        raise FetchError(
            f"no ripgrep pin for {target} in pyproject.toml; pinned targets: {', '.join(hashes)}"
        )
    url = pin["url"].format(version=pin["version"], target=target)
    try:
        with urllib.request.urlopen(url, timeout=60) as response:  # noqa: S310 - the pinned link
            data = response.read()
    except (OSError, http.client.HTTPException) as exc:
        raise FetchError(f"download failed: {url}: {exc}") from exc
    want, got = hashes[target], hashlib.sha256(data).hexdigest()
    if got != want:
        raise FetchError(
            f"SHA-256 mismatch for {url}: pyproject.toml pins {want}, the download has {got}; "
            "nothing written"
        )
    files: dict[str, bytes] = {}
    with tarfile.open(fileobj=io.BytesIO(data), mode="r:gz") as archive:
        # `extractfile` follows a link, so only regular files are looked up.
        regular = {member.name: member for member in archive if member.isfile()}
        for name in _RIPGREP_FILES:
            path = f"ripgrep-{pin['version']}-{target}/{name}"
            source = archive.extractfile(regular[path]) if path in regular else None
            if source is None:
                raise FetchError(f"{url} holds no {path}")
            files[name] = source.read()
    dest = root / _RIPGREP
    if dest.exists():
        shutil.rmtree(dest)
    dest.mkdir()
    for name, content in files.items():
        (dest / name).write_bytes(content)
    (dest / "rg").chmod(0o755)
    print(f"[hatch_build] wrote {_RIPGREP} (ripgrep {pin['version']}, {target})", file=sys.stderr)


class JailBuildHook(BuildHookInterface[WheelBuilderConfig]):
    PLUGIN_NAME = "custom"

    @override
    def initialize(self, version: str, build_data: dict[str, Any]) -> None:
        root = Path(self.root)
        machine = platform.machine()
        env = os.environ.copy()
        fetch = env.get("AGENT6_RIPGREP_FETCH") == "1"
        if sys.platform == "linux":
            names = ("agent6-jail",)
            target = env.get("AGENT6_JAIL_TARGET", "").strip()
            tag = f"linux_{machine}"
        elif sys.platform == "darwin" and machine == "arm64":
            names = ("agent6-launcher", "agent6-jail-aarch64", "agent6-jail-x86_64")
            target = "aarch64-apple-darwin"
            env["MACOSX_DEPLOYMENT_TARGET"] = _MACOS_MINIMUM
            tag = f"macosx_{_MACOS_MINIMUM.replace('.', '_')}_arm64"
        else:
            reason = f"[hatch_build] no launcher for {sys.platform} {machine}"
            if fetch:
                self.app.abort(reason)
            print(f"{reason}, skipping cargo build", file=sys.stderr)
            return

        if fetch:
            try:
                fetch_ripgrep(root, target or f"{machine}-unknown-linux-musl")
            except FetchError as exc:
                self.app.abort(f"[hatch_build] {exc}")

        if self._prepare_launcher(names[0], target, env):
            # Only the host's artifacts can override the wheel's _bin exclusion.
            artifacts = build_data.setdefault("artifacts", [])
            artifacts.extend(str(_BIN / name) for name in names)
            if (root / _RIPGREP / "rg").is_file():
                artifacts.append(str(_RIPGREP))
            else:
                print(f"[hatch_build] no {_RIPGREP}/rg, bundling no ripgrep", file=sys.stderr)
            build_data["pure_python"] = False
            build_data["infer_tag"] = False
            build_data["tag"] = f"py3-none-{tag}"

    def _prepare_launcher(self, name: str, target: str, env: dict[str, str]) -> bool:
        """Build the launcher or check for a prebuilt copy when compilation is skipped."""
        root = Path(self.root)
        dest = root / _BIN / name
        manifest = root / "src/agent6/jail/Cargo.toml"
        if env.get("AGENT6_SKIP_JAIL_BUILD") == "1":
            print(
                "[hatch_build] AGENT6_SKIP_JAIL_BUILD=1, skipping cargo build",
                file=sys.stderr,
            )
        elif not manifest.is_file():
            print(f"[hatch_build] {manifest} not found, skipping cargo build", file=sys.stderr)
        elif (cargo := shutil.which("cargo")) is None:
            print(
                "[hatch_build] cargo not on PATH, skipping; install a Rust toolchain and rebuild, "
                "or set AGENT6_JAIL_BIN (see docs/installation.md)",
                file=sys.stderr,
            )
        else:
            cmd = [cargo, "build", "--release", "--locked", "--manifest-path", str(manifest)]
            if target:
                cmd += ["--target", target]
            print(f"[hatch_build] {' '.join(cmd[1:])}", file=sys.stderr)
            subprocess.run(cmd, check=True, env=env)
            built = manifest.parent / "target" / target / "release/agent6-jail"
            if not built.is_file():
                print(
                    f"[hatch_build] cargo build succeeded but {built} is missing",
                    file=sys.stderr,
                )
                return False
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(built, dest)
            dest.chmod(0o755)
            print(f"[hatch_build] bundled {dest.relative_to(root)}", file=sys.stderr)
        return dest.is_file()

# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""Build the host command launcher for standard and editable installs.

Linux builds agent6-jail. Release builds set AGENT6_JAIL_TARGET to a static
musl target so the jail does not depend on the build host's glibc.
Apple silicon builds agent6-launcher, an unconfined supervisor. The published
Mac wheel also carries two static Linux launchers for container transfer.

AGENT6_SKIP_JAIL_BUILD=1 or missing Cargo skips compilation. Without a host
binary the wheel stays pure Python. If Cargo fails, no wheel is built.

A wheel with a host binary also carries sandbox/_ripgrep/ if ripgrep_fetch.py
has put rg there.
"""

from __future__ import annotations

import os
import platform
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any, override

from hatchling.builders.hooks.plugin.interface import BuildHookInterface
from hatchling.builders.wheel import WheelBuilderConfig

_BIN = Path("src/agent6/sandbox/_bin")
_RIPGREP = Path("src/agent6/sandbox/_ripgrep")
_MACOS_MINIMUM = "11.0"


class JailBuildHook(BuildHookInterface[WheelBuilderConfig]):
    PLUGIN_NAME = "custom"

    @override
    def initialize(self, version: str, build_data: dict[str, Any]) -> None:
        root = Path(self.root)
        machine = platform.machine()
        env = os.environ.copy()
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
            print(
                f"[hatch_build] no launcher for {sys.platform} {machine}, skipping cargo build",
                file=sys.stderr,
            )
            return

        dest = root / _BIN / names[0]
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
                return
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(built, dest)
            dest.chmod(0o755)
            print(f"[hatch_build] bundled {dest.relative_to(root)}", file=sys.stderr)

        if dest.is_file():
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

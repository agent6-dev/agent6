# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""The jail build hook is host-gated: non-Linux hosts skip the crate and install the pure wheel.

Keyed on cargo's presence alone, a mac with cargo failed the sdist install on Linux-only symbols.
"""

from __future__ import annotations

import importlib.util
import pathlib
import sys
import tomllib
import types
from typing import Any

import pytest

_ROOT = pathlib.Path(__file__).resolve().parents[2]


def test_sdist_includes_name_files_at_the_project_root() -> None:
    """A nested README or AGENTS file is not a source distribution input."""
    config = tomllib.loads((_ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    includes = config["tool"]["hatch"]["build"]["targets"]["sdist"]["include"]
    assert all(pattern.startswith("/") for pattern in includes)


def _load_hook_module() -> types.ModuleType:
    # hatchling is absent from the dev venv; the subject is the hook's gate, so a bare base does.
    iface = types.ModuleType("hatchling.builders.hooks.plugin.interface")
    iface.BuildHookInterface = object  # pyrefly: ignore[missing-attribute]
    for name in (
        "hatchling",
        "hatchling.builders",
        "hatchling.builders.hooks",
        "hatchling.builders.hooks.plugin",
    ):
        sys.modules.setdefault(name, types.ModuleType(name))
    sys.modules["hatchling.builders.hooks.plugin.interface"] = iface
    spec = importlib.util.spec_from_file_location("hatch_build", _ROOT / "hatch_build.py")
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def test_missing_cargo_warning_points_to_source_install_instructions(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    mod = _load_hook_module()
    monkeypatch.setattr(mod.sys, "platform", "linux")

    def no_cargo(name: str) -> None:
        return None

    monkeypatch.setattr(mod.shutil, "which", no_cargo)
    monkeypatch.delenv("AGENT6_SKIP_JAIL_BUILD", raising=False)
    monkeypatch.delenv("AGENT6_JAIL_BIN", raising=False)
    hook = mod.JailBuildHook.__new__(mod.JailBuildHook)
    hook.__dict__["root"] = str(_ROOT)
    hook.initialize("standard", {})
    text = capsys.readouterr().err
    assert "install a Rust toolchain and rebuild, or set AGENT6_JAIL_BIN" in text
    assert "docs/installation.md" in text


def test_a_non_linux_host_never_invokes_cargo(
    monkeypatch: pytest.MonkeyPatch, tmp_path: pathlib.Path
) -> None:
    mod = _load_hook_module()
    monkeypatch.setattr(mod.sys, "platform", "darwin")

    def _boom(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("cargo must not run on a non-linux host")

    monkeypatch.setattr(mod.subprocess, "run", _boom)

    def _cargo_present(name: str) -> str:
        return "/usr/local/bin/cargo"

    monkeypatch.setattr(mod.shutil, "which", _cargo_present)
    monkeypatch.delenv("AGENT6_SKIP_JAIL_BUILD", raising=False)
    hook = mod.JailBuildHook.__new__(mod.JailBuildHook)
    hook.__dict__["root"] = str(_ROOT)
    build_data: dict[str, Any] = {}
    hook.initialize("standard", build_data)  # returns without touching cargo


def test_arch_named_launchers_alone_leave_the_wheel_pure(
    monkeypatch: pytest.MonkeyPatch, tmp_path: pathlib.Path
) -> None:
    """The macOS wheel holds only `agent6-jail-<arch>`; the hook must not tag it for Linux."""
    mod = _load_hook_module()
    bundle = tmp_path / "src" / "agent6" / "sandbox" / "_bin"
    bundle.mkdir(parents=True)
    for arch in ("x86_64", "aarch64"):
        (bundle / f"agent6-jail-{arch}").write_bytes(b"\x7fELF")
    monkeypatch.setenv("AGENT6_SKIP_JAIL_BUILD", "1")
    hook = mod.JailBuildHook.__new__(mod.JailBuildHook)
    hook.__dict__["root"] = str(tmp_path)
    build_data: dict[str, Any] = {}
    hook.initialize("standard", build_data)
    assert build_data == {}
    (bundle / "agent6-jail").write_bytes(b"\x7fELF")
    hook.initialize("standard", build_data)
    assert build_data["tag"].startswith("py3-none-linux_")

# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""Checks the glibc floor of the runtime packages in uv.lock."""

from __future__ import annotations

import pathlib
import re
import tomllib
from typing import Any

_ROOT = pathlib.Path(__file__).resolve().parents[2]
_ARCHES = ("x86_64", "aarch64")
# PEP 600 names the glibc version behind each legacy manylinux tag.
_LEGACY_TAGS = {"manylinux1": (2, 5), "manylinux2010": (2, 12), "manylinux2014": (2, 17)}
_TAG = re.compile(r"manylinux_(\d+)_(\d+)_(\w+)|(manylinux1|manylinux2010|manylinux2014)_(\w+)")


def _documented_floor() -> tuple[int, int]:
    text = (_ROOT / "docs" / "installation.md").read_text(encoding="utf-8")
    found = re.findall(r"glibc (\d+)\.(\d+) and newer", text)
    assert len(found) == 1, f"docs/installation.md states {len(found)} glibc floors, not one"
    return int(found[0][0]), int(found[0][1])


def _runtime_packages(lock: dict[str, Any]) -> list[dict[str, Any]]:
    packages = {package["name"]: package for package in lock["package"]}
    pending: list[dict[str, Any]] = list(packages["agent6"]["dependencies"])
    seen: set[str] = set()
    while pending:
        dependency = pending.pop()
        package = packages[dependency["name"]]
        pending.extend(
            nested
            for extra in dependency.get("extra", [])
            for nested in package["optional-dependencies"][extra]
        )
        if dependency["name"] not in seen:
            seen.add(dependency["name"])
            pending.extend(package.get("dependencies", []))
    return [packages[name] for name in sorted(seen)]


def _wheel_glibc(filename: str, arch: str) -> tuple[int, int] | None:
    platform_tags = filename.removesuffix(".whl").split("-")[-1].split(".")
    versions: list[tuple[int, int]] = []
    for tag in platform_tags:
        match = _TAG.fullmatch(tag)
        if match is None:
            continue
        major, minor, tag_arch, legacy, legacy_arch = match.groups()
        if legacy is None and tag_arch == arch:
            versions.append((int(major), int(minor)))
        elif legacy is not None and legacy_arch == arch:
            versions.append(_LEGACY_TAGS[legacy])
    return min(versions, default=None)


def test_runtime_wheels_install_on_the_documented_glibc_floor() -> None:
    """A runtime package whose lowest Linux wheel needs a newer glibc than the docs state.

    Below that floor the installer builds the package from source, which needs a compiler
    toolchain; tree-sitter-language-pack 2.1.0 and newer ship wheels for glibc 2.38 only.
    """
    floor = _documented_floor()
    lock = tomllib.loads((_ROOT / "uv.lock").read_text(encoding="utf-8"))
    above: list[str] = []
    for package in _runtime_packages(lock):
        filenames = [wheel["url"].rsplit("/", 1)[-1] for wheel in package.get("wheels", [])]
        if any(name.endswith("-none-any.whl") for name in filenames):
            continue
        for arch in _ARCHES:
            needs = [v for name in filenames if (v := _wheel_glibc(name, arch)) is not None]
            if needs and min(needs) > floor:
                lowest = min(needs)
                above.append(
                    f"{package['name']} {package['version']} on {arch}: "
                    f"glibc {lowest[0]}.{lowest[1]}"
                )
    assert not above, f"glibc floor {floor[0]}.{floor[1]} (docs/installation.md): {above}"

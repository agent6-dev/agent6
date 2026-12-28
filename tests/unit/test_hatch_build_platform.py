# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""Build distributions with the real Hatch hook and a stand-in for Cargo."""

from __future__ import annotations

import pathlib
import platform
import shutil
import subprocess
import sys
import tarfile
import tomllib
import zipfile

import pytest
from hatchling import build

_ROOT = pathlib.Path(__file__).resolve().parents[2]
_CRATE = pathlib.Path("src/agent6/jail")
_BIN = "agent6/sandbox/_bin/"
_RIPGREP = "agent6/sandbox/_ripgrep/"
_LICENCES = {"COPYING": 0o644, "LICENSE-MIT": 0o644, "UNLICENSE": 0o644}
_FETCHED = _LICENCES | {"rg": 0o755}
_MAC = "py3-none-macosx_11_0_arm64"
_SKIPPED = "[hatch_build] AGENT6_SKIP_JAIL_BUILD=1, skipping cargo build\n"
_PREBUILT = pytest.mark.parametrize(
    ("system", "arch", "name", "tag"),
    [
        ("linux", "x86_64", "agent6-jail", "py3-none-linux_x86_64"),
        ("darwin", "arm64", "agent6-launcher", _MAC),
    ],
)


def test_sdist_includes_name_files_at_the_project_root() -> None:
    """A nested README or AGENTS file is not a source distribution input."""
    config = tomllib.loads((_ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    includes = config["tool"]["hatch"]["build"]["targets"]["sdist"]["include"]
    assert all(pattern.startswith("/") for pattern in includes)


@pytest.fixture
def bundle(tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch) -> pathlib.Path:
    """Isolate hook output from the checkout's installed launchers."""
    monkeypatch.chdir(tmp_path)
    config = tomllib.loads((_ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    docs = config["tool"]["hatch"]["build"]["targets"]["wheel"]["force-include"]
    for source in ("LICENSE", "hatch_build.py", "pyproject.toml", "src/agent6/__init__.py", *docs):
        dest = tmp_path / source
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(_ROOT / source, dest)
    shutil.copytree(_ROOT / _CRATE, _CRATE, ignore=shutil.ignore_patterns("target"))
    for key in (
        "AGENT6_JAIL_TARGET",
        "AGENT6_RIPGREP_FETCH",
        "AGENT6_SKIP_JAIL_BUILD",
        "MACOSX_DEPLOYMENT_TARGET",
    ):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv("PATH", str(tmp_path))
    directory = tmp_path / "src" / _BIN
    directory.mkdir(parents=True)
    return directory


def _host(monkeypatch: pytest.MonkeyPatch, system: str, machine: str) -> None:
    monkeypatch.setattr(sys, "platform", system)
    monkeypatch.setattr(platform, "machine", lambda: machine)


def _cargo(script: str = "exit 1") -> None:
    cargo = pathlib.Path("cargo")
    cargo.write_text(f"#!/bin/sh\nset -eu\n{script}\n", encoding="utf-8")
    cargo.chmod(0o755)


# Encode the effective build and deployment targets in the output the hook copies.
_COMPILE = """\
test "$1 $2 $3 $4" = "build --release --locked --manifest-path"
test "$5" = "$PWD/src/agent6/jail/Cargo.toml"
output="${5%/*}/target"
if [ "$#" -gt 5 ]; then
    test "$6" = "--target"
    output="$output/$7"
fi
/bin/mkdir -p "$output/release"
printf '%s:%s' "${7:-native}" "${MACOSX_DEPLOYMENT_TARGET:-}" > "$output/release/agent6-jail"
"""


def _write_ripgrep(modes: dict[str, int]) -> None:
    """Write a folder like the one the build hook fetches for a release wheel."""
    directory = pathlib.Path("src") / _RIPGREP
    directory.mkdir()
    for name, mode in modes.items():
        (directory / name).write_text(name, encoding="utf-8")
        (directory / name).chmod(mode)


def _check_wheel(
    tag: str, binaries: dict[str, bytes], ripgrep: dict[str, int] | None = None
) -> None:
    name = build.build_wheel("dist")
    assert name.endswith(f"-{tag}.whl")
    with zipfile.ZipFile(pathlib.Path("dist") / name) as archive:
        files = archive.namelist()
        assert "agent6/_docs/README.md" in files
        assert not {"AGENTS.md", "DECISIONS.md"} & {pathlib.Path(f).name for f in files}
        metadata = archive.read(next(f for f in files if f.endswith(".dist-info/WHEEL"))).decode()
        assert f"Tag: {tag}" in metadata.splitlines()
        pure = "false" if binaries else "true"
        assert f"Root-Is-Purelib: {pure}" in metadata.splitlines()
        assert not any(f.startswith("agent6/jail/") for f in files)
        assert {f for f in files if f.startswith(_BIN)} == {_BIN + b for b in binaries}
        for binary, data in binaries.items():
            assert archive.read(_BIN + binary) == data
            assert (archive.getinfo(_BIN + binary).external_attr >> 16) & 0o777 == 0o755
        modes = {
            f.removeprefix(_RIPGREP): (archive.getinfo(f).external_attr >> 16) & 0o777
            for f in files
            if f.startswith(_RIPGREP)
        }
        assert modes == (ripgrep or {})


@pytest.mark.parametrize("published", [False, True])
def test_mac_wheel_builds_the_supervisor_for_the_tagged_minimum(
    bundle: pathlib.Path, monkeypatch: pytest.MonkeyPatch, published: bool
) -> None:
    """A stale host jail or Linux build target must not turn the Mac supervisor into a jail."""
    _host(monkeypatch, "darwin", "arm64")
    _cargo(_COMPILE)
    monkeypatch.setenv("AGENT6_JAIL_TARGET", "x86_64-unknown-linux-musl")
    monkeypatch.setenv("MACOSX_DEPLOYMENT_TARGET", "15.0")
    (bundle / "agent6-jail").write_bytes(b"stale")
    binaries = {"agent6-launcher": b"aarch64-apple-darwin:11.0"}
    if published:
        shutil.copyfile(_ROOT / ".gitignore", ".gitignore")
        for arch in ("x86_64", "aarch64"):
            name = f"agent6-jail-{arch}"
            binaries[name] = b"\x7fELF" + arch.encode()
            (bundle / name).write_bytes(binaries[name])
            (bundle / name).chmod(0o755)
    _check_wheel(_MAC, binaries)
    assert (bundle / "agent6-launcher").stat().st_mode & 0o777 == 0o755


@pytest.mark.parametrize("arch", ["x86_64", "aarch64"])
@pytest.mark.parametrize("musl", [False, True])
def test_linux_wheel_contains_only_the_host_jail(
    bundle: pathlib.Path, monkeypatch: pytest.MonkeyPatch, arch: str, musl: bool
) -> None:
    """Mac wheel inputs must not leak into native or static Linux builds."""
    _host(monkeypatch, "linux", arch)
    _cargo(_COMPILE)
    (bundle / "agent6-launcher").write_bytes(b"stale")
    (bundle / "agent6-jail-aarch64").write_bytes(b"stale")
    target = f"{arch}-unknown-linux-musl" if musl else "native"
    if musl:
        shutil.copyfile(_ROOT / ".gitignore", ".gitignore")
        monkeypatch.setenv("AGENT6_JAIL_TARGET", target)
    _check_wheel(f"py3-none-linux_{arch}", {"agent6-jail": f"{target}:".encode()})


@pytest.mark.parametrize(
    ("system", "stale"), [("darwin", "agent6-jail"), ("linux", "agent6-launcher")]
)
def test_missing_cargo_warning_points_to_source_install_instructions(
    bundle: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    system: str,
    stale: str,
) -> None:
    """Without Cargo the wrong platform's executable must not ship in the fallback wheel."""
    _host(monkeypatch, system, "arm64" if system == "darwin" else "x86_64")
    (bundle / stale).touch()
    _check_wheel("py3-none-any", {})
    text = capsys.readouterr().err
    assert "install a Rust toolchain and rebuild, or set AGENT6_JAIL_BIN" in text
    assert "docs/installation.md" in text


@pytest.mark.parametrize("system", ["darwin", "freebsd"])
def test_unsupported_hosts_never_run_cargo_or_ship_stale_binaries(
    bundle: pathlib.Path, monkeypatch: pytest.MonkeyPatch, system: str
) -> None:
    _host(monkeypatch, system, "x86_64")
    _cargo()
    (bundle / "agent6-jail").touch()
    (bundle / "agent6-launcher").touch()
    _check_wheel("py3-none-any", {})


@_PREBUILT
def test_skip_uses_the_prebuilt_host_binary_for_the_platform_tag(
    bundle: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    system: str,
    arch: str,
    name: str,
    tag: str,
) -> None:
    _host(monkeypatch, system, arch)
    _cargo()
    monkeypatch.setenv("AGENT6_SKIP_JAIL_BUILD", "1")
    (bundle / "agent6-jail-x86_64").write_bytes(b"container")
    _check_wheel("py3-none-any", {})
    (bundle / "agent6-jail-x86_64").unlink()
    (bundle / name).write_bytes(b"prebuilt")
    (bundle / name).chmod(0o755)
    _check_wheel(tag, {name: b"prebuilt"})


@_PREBUILT
@pytest.mark.parametrize(
    ("folder", "notice"),
    [
        (_FETCHED, ""),
        (_LICENCES, "[hatch_build] no src/agent6/sandbox/_ripgrep/rg, bundling no ripgrep\n"),
    ],
    ids=["rg", "no rg"],
)
def test_platform_wheel_carries_the_ripgrep_folder_only_with_rg_in_it(
    bundle: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    system: str,
    arch: str,
    name: str,
    tag: str,
    folder: dict[str, int],
    notice: str,
) -> None:
    """Hatch leaves out what git ignores, unless the hook names it."""
    _host(monkeypatch, system, arch)
    monkeypatch.setenv("AGENT6_SKIP_JAIL_BUILD", "1")
    shutil.copyfile(_ROOT / ".gitignore", ".gitignore")
    (bundle / name).write_bytes(b"prebuilt")
    (bundle / name).chmod(0o755)
    _write_ripgrep(folder)
    _check_wheel(tag, {name: b"prebuilt"}, {} if notice else folder)
    assert capsys.readouterr().err == _SKIPPED + notice


def test_pure_python_wheel_carries_no_ripgrep(
    bundle: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """A wheel for every platform must not carry one platform's program."""
    _host(monkeypatch, "linux", "x86_64")
    monkeypatch.setenv("AGENT6_SKIP_JAIL_BUILD", "1")
    _write_ripgrep(_FETCHED)
    _check_wheel("py3-none-any", {})
    assert capsys.readouterr().err == _SKIPPED


def test_failed_mac_build_does_not_reuse_an_old_supervisor(
    bundle: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _host(monkeypatch, "darwin", "arm64")
    _cargo()
    (bundle / "agent6-launcher").touch()
    with pytest.raises(subprocess.CalledProcessError):
        build.build_wheel("dist")
    assert not list(pathlib.Path("dist").glob("*.whl"))


def test_missing_linux_output_keeps_the_source_install_diagnostic(
    bundle: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """A Linux build with output outside the crate must still explain the missing jail."""
    _host(monkeypatch, "linux", "x86_64")
    _cargo("exit 0")
    (bundle / "agent6-launcher").touch()
    _check_wheel("py3-none-any", {})
    assert "target/release/agent6-jail is missing" in capsys.readouterr().err


def test_sdist_carries_both_rust_backends_without_build_products(bundle: pathlib.Path) -> None:
    for name in ("agent6-jail", "agent6-jail-aarch64", "agent6-jail-x86_64", "agent6-launcher"):
        (bundle / name).touch()
    target = _CRATE / "target/release"
    target.mkdir(parents=True)
    (target / "agent6-jail").touch()
    _write_ripgrep(_FETCHED)
    with tarfile.open(pathlib.Path("dist") / build.build_sdist("dist")) as archive:
        files = {name.split("/", 1)[-1] for name in archive.getnames()}
    assert {"src/agent6/jail/Cargo.lock", "src/agent6/jail/Cargo.toml"} <= files
    for source in (_CRATE / "src").rglob("*.rs"):
        assert str(source) in files
    assert not any("/_bin/" in f or "/_ripgrep/" in f or "/target/" in f for f in files)

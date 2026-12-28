# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""Build wheels with the pinned ripgrep from archives these tests write."""

from __future__ import annotations

import hashlib
import http.client
import io
import pathlib
import re
import shutil
import tarfile
import tomllib
import urllib.request
from unittest import mock

import hatch_build
import pytest
from hatchling import build

from tests.unit import test_hatch_build_platform as wheels

bundle = wheels.bundle

_ROOT = pathlib.Path(__file__).resolve().parents[2]
_DEST = "src/agent6/sandbox/_ripgrep"
_TARGET = "x86_64-unknown-linux-musl"
_TOP = f"ripgrep-1.2.3-{_TARGET}"
_FILES = {name: name.encode() for name in ("COPYING", "LICENSE-MIT", "UNLICENSE", "rg")}


def test_the_pin_has_one_hash_for_each_wheel_target() -> None:
    config = tomllib.loads((_ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    hashes = config["tool"]["agent6"]["ripgrep"]["sha256"]
    assert list(hashes) == [
        "aarch64-apple-darwin",
        "aarch64-unknown-linux-musl",
        "x86_64-unknown-linux-musl",
    ]
    assert all(re.fullmatch(r"[0-9a-f]{64}", pinned) for pinned in hashes.values())


@pytest.fixture
def checkout(
    bundle: pathlib.Path, tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> pathlib.Path:
    """Request ripgrep in a Linux wheel build with no ripgrep folder."""
    wheels._host(monkeypatch, "linux", "x86_64")
    monkeypatch.setenv("AGENT6_RIPGREP_FETCH", "1")
    shutil.copyfile(_ROOT / ".gitignore", tmp_path / ".gitignore")
    return tmp_path


def _archive(files: dict[str, bytes], *empty: tarfile.TarInfo) -> bytes:
    """Return a release archive with these files, then the members that hold no data."""
    out = io.BytesIO()
    with tarfile.open(fileobj=out, mode="w:gz") as archive:
        for name, data in files.items():
            member = tarfile.TarInfo(name)
            member.size = len(data)
            archive.addfile(member, io.BytesIO(data))
        for member in empty:
            archive.addfile(member)
    return out.getvalue()


def _members(*left_out: str, target: str = _TARGET) -> dict[str, bytes]:
    return {
        f"ripgrep-1.2.3-{target}/{name}": data
        for name, data in _FILES.items()
        if name not in left_out
    }


def _publish(
    root: pathlib.Path, download: bytes, sha256: str | None = None, *, target: str = _TARGET
) -> str:
    """Write the download and its pin, by default with the true hash; return the link."""
    path = root / f"ripgrep-1.2.3-{target}.tar.gz"
    path.write_bytes(download)
    project = root / "pyproject.toml"
    config = project.read_text(encoding="utf-8").partition("[tool.agent6.ripgrep]")[0]
    project.write_text(
        f"{config}[tool.agent6.ripgrep]\n"
        f'url = "{root.as_uri()}/ripgrep-{{version}}-{{target}}.tar.gz"\n'
        'version = "1.2.3"\n'
        f'sha256.{target} = "{sha256 or hashlib.sha256(download).hexdigest()}"\n',
        encoding="utf-8",
    )
    return path.as_uri()


def _folder(root: pathlib.Path) -> dict[str, bytes]:
    return {path.name: path.read_bytes() for path in (root / _DEST).iterdir()}


def test_each_fetch_leaves_only_the_four_files(
    checkout: pathlib.Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Neither an extra member nor a file of an earlier fetch may reach a wheel."""
    extra = {f"{_TOP}/README.md": b"", "../escape": b""}
    _publish(checkout, _archive(_members() | extra))
    before = set(checkout.rglob("*"))
    for _ in range(2):
        hatch_build.fetch_ripgrep(checkout, _TARGET)
        assert capsys.readouterr() == (
            "",
            f"[hatch_build] wrote {_DEST} (ripgrep 1.2.3, {_TARGET})\n",
        )
        assert _folder(checkout) == _FILES
        dest = checkout / _DEST
        assert (dest / "rg").stat().st_mode & 0o777 == 0o755
        assert set(checkout.rglob("*")) - before == {dest, *(dest / name for name in _FILES)}
        (dest / "rg").write_bytes(b"earlier")
        (dest / "old").touch()


def _check_refused(root: pathlib.Path, capsys: pytest.CaptureFixture[str], message: str) -> None:
    """A failed fetch stops the build before Cargo and leaves an earlier folder untouched."""
    wheels._cargo()
    (root / _DEST).mkdir()
    (root / _DEST / "rg").write_bytes(b"earlier")
    with pytest.raises(SystemExit) as refused:
        build.build_wheel("dist")
    assert refused.value.code == 1
    assert capsys.readouterr() == ("", f"[hatch_build] {message}\n")
    assert _folder(root) == {"rg": b"earlier"}


@pytest.mark.parametrize("download", [_archive(_members()), b"<html>"], ids=["archive", "page"])
def test_a_download_without_the_pinned_hash_is_never_opened(
    checkout: pathlib.Path, download: bytes, capsys: pytest.CaptureFixture[str]
) -> None:
    pinned = "0" * 64
    url = _publish(checkout, download, pinned)
    _check_refused(
        checkout,
        capsys,
        f"SHA-256 mismatch for {url}: pyproject.toml pins {pinned}, "
        f"the download has {hashlib.sha256(download).hexdigest()}; nothing written",
    )


def test_an_archive_without_a_licence_file_is_refused(
    checkout: pathlib.Path, capsys: pytest.CaptureFixture[str]
) -> None:
    url = _publish(checkout, _archive(_members("UNLICENSE")))
    _check_refused(checkout, capsys, f"{url} holds no {_TOP}/UNLICENSE")


@pytest.mark.parametrize(
    ("kind", "link"),
    [(tarfile.SYMTYPE, "COPYING"), (tarfile.LNKTYPE, f"{_TOP}/COPYING"), (tarfile.DIRTYPE, "")],
    ids=["symbolic link", "hard link", "folder"],
)
def test_an_rg_that_is_no_regular_file_counts_as_missing(
    checkout: pathlib.Path, kind: bytes, link: str, capsys: pytest.CaptureFixture[str]
) -> None:
    """`extractfile` follows a link inside the archive and would write COPYING as `rg`."""
    rg = tarfile.TarInfo(f"{_TOP}/rg")
    rg.type, rg.linkname = kind, link
    url = _publish(checkout, _archive(_members("rg"), rg))
    _check_refused(checkout, capsys, f"{url} holds no {_TOP}/rg")


def test_no_file_at_the_link_is_a_failed_download(
    checkout: pathlib.Path, capsys: pytest.CaptureFixture[str]
) -> None:
    url = _publish(checkout, b"")
    path = checkout / f"{_TOP}.tar.gz"
    path.unlink()
    reason = f"<urlopen error [Errno 2] No such file or directory: '{path}'>"
    _check_refused(checkout, capsys, f"download failed: {url}: {reason}")


def test_a_download_that_ends_early_is_a_failed_download(
    checkout: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`IncompleteRead` is no `OSError`, so catching that alone ends in a traceback."""
    urlopen = mock.MagicMock()
    response = urlopen.return_value.__enter__.return_value
    response.read.side_effect = http.client.IncompleteRead(b"abc", 5)
    monkeypatch.setattr(urllib.request, "urlopen", urlopen)
    url = _publish(checkout, b"abc")
    with pytest.raises(hatch_build.FetchError) as refused:
        hatch_build.fetch_ripgrep(checkout, _TARGET)
    urlopen.assert_called_once_with(url, timeout=60)
    reason = "IncompleteRead(3 bytes read, 5 more expected)"
    assert str(refused.value) == f"download failed: {url}: {reason}"
    assert not (checkout / _DEST).exists()


def test_an_unknown_target_names_the_pinned_ones(
    checkout: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv("AGENT6_JAIL_TARGET", "sparcv9-sun-solaris")
    monkeypatch.delattr(urllib.request, "urlopen")
    _check_refused(
        checkout,
        capsys,
        "no ripgrep pin for sparcv9-sun-solaris in pyproject.toml; pinned targets: "
        "aarch64-apple-darwin, aarch64-unknown-linux-musl, x86_64-unknown-linux-musl",
    )


def test_a_fetch_without_a_launcher_fails(
    checkout: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    wheels._host(monkeypatch, "darwin", "x86_64")
    monkeypatch.delattr(urllib.request, "urlopen")
    _check_refused(checkout, capsys, "no launcher for darwin x86_64")


@pytest.mark.parametrize("value", [None, "0", "true"])
def test_without_an_explicit_one_the_hook_neither_downloads_nor_writes_ripgrep(
    checkout: pathlib.Path, monkeypatch: pytest.MonkeyPatch, value: str | None
) -> None:
    if value is None:
        monkeypatch.delenv("AGENT6_RIPGREP_FETCH")
    else:
        monkeypatch.setenv("AGENT6_RIPGREP_FETCH", value)
    monkeypatch.delattr(urllib.request, "urlopen")
    wheels._cargo(wheels._COMPILE)
    wheels._check_wheel("py3-none-linux_x86_64", {"agent6-jail": b"native:"})
    assert not (checkout / _DEST).exists()


def test_the_linux_release_wheel_fetches_for_the_jail_target(
    checkout: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    wheels._cargo(wheels._COMPILE)
    monkeypatch.setenv("AGENT6_JAIL_TARGET", _TARGET)
    _publish(checkout, _archive(_members()))
    binaries = {"agent6-jail": f"{_TARGET}:".encode()}
    wheels._check_wheel("py3-none-linux_x86_64", binaries, wheels._FETCHED)
    assert _folder(checkout) == _FILES


def test_the_mac_wheel_ignores_a_linux_target_for_ripgrep_too(
    checkout: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    wheels._host(monkeypatch, "darwin", "arm64")
    wheels._cargo(wheels._COMPILE)
    monkeypatch.setenv("AGENT6_JAIL_TARGET", _TARGET)
    target = "aarch64-apple-darwin"
    _publish(checkout, _archive(_members(target=target)), target=target)
    wheels._check_wheel(
        wheels._MAC, {"agent6-launcher": b"aarch64-apple-darwin:11.0"}, wheels._FETCHED
    )
    assert _folder(checkout) == _FILES


@pytest.mark.parametrize("skip", [False, True])
def test_without_compilation_the_hook_still_fetches_but_bundling_needs_a_launcher(
    checkout: pathlib.Path, monkeypatch: pytest.MonkeyPatch, skip: bool
) -> None:
    wheels._host(monkeypatch, "linux", "aarch64")
    target = "aarch64-unknown-linux-musl"
    _publish(checkout, _archive(_members(target=target)), target=target)
    if skip:
        monkeypatch.setenv("AGENT6_SKIP_JAIL_BUILD", "1")
        wheels._cargo()
        launcher = checkout / "src" / wheels._BIN / "agent6-jail"
        launcher.write_bytes(b"prebuilt")
        launcher.chmod(0o755)
        wheels._check_wheel("py3-none-linux_aarch64", {"agent6-jail": b"prebuilt"}, wheels._FETCHED)
    else:
        wheels._check_wheel("py3-none-any", {})
    assert _folder(checkout) == _FILES

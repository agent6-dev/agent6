# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""Run `ripgrep_fetch.py` as the wheel workflows do, on archives these tests write."""

from __future__ import annotations

import hashlib
import http.client
import io
import pathlib
import re
import shutil
import subprocess
import sys
import tarfile
import tomllib
import urllib.request
from unittest import mock

import pytest
import ripgrep_fetch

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
def checkout(tmp_path: pathlib.Path) -> pathlib.Path:
    """Return a scratch checkout with the script and no ripgrep folder."""
    root = tmp_path / "checkout"
    (root / _DEST).parent.mkdir(parents=True)
    shutil.copy(_ROOT / "ripgrep_fetch.py", root)
    return root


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


def _members(*left_out: str) -> dict[str, bytes]:
    return {f"{_TOP}/{name}": data for name, data in _FILES.items() if name not in left_out}


def _publish(root: pathlib.Path, download: bytes, sha256: str | None = None) -> str:
    """Write the download and its pin, by default with the true hash; return the link."""
    (root / f"{_TOP}.tar.gz").write_bytes(download)
    (root / "pyproject.toml").write_text(
        "[tool.agent6.ripgrep]\n"
        f'url = "{root.as_uri()}/ripgrep-{{version}}-{{target}}.tar.gz"\n'
        'version = "1.2.3"\n'
        f'sha256.{_TARGET} = "{sha256 or hashlib.sha256(download).hexdigest()}"\n',
        encoding="utf-8",
    )
    return f"{root.as_uri()}/{_TOP}.tar.gz"


def _run(root: pathlib.Path, target: str = _TARGET) -> subprocess.CompletedProcess[str]:
    """Run the script with no installed package in reach, as before any install."""
    return subprocess.run(
        [sys.executable, "-I", "-S", "ripgrep_fetch.py", target],
        cwd=root,
        capture_output=True,
        text=True,
        check=False,
    )


def _folder(root: pathlib.Path) -> dict[str, bytes]:
    return {path.name: path.read_bytes() for path in (root / _DEST).iterdir()}


def test_each_fetch_leaves_only_the_four_files(
    checkout: pathlib.Path, tmp_path: pathlib.Path
) -> None:
    """Neither an extra member nor a file of an earlier fetch may reach a wheel."""
    extra = {f"{_TOP}/README.md": b"", "../escape": b""}
    _publish(checkout, _archive(_members() | extra))
    before = set(tmp_path.rglob("*"))
    for _ in range(2):
        run = _run(checkout)
        assert (run.returncode, run.stderr) == (0, "")
        assert run.stdout == f"ripgrep_fetch: wrote {_DEST} (ripgrep 1.2.3, {_TARGET})\n"
        assert _folder(checkout) == _FILES
        dest = checkout / _DEST
        assert (dest / "rg").stat().st_mode & 0o777 == 0o755
        assert set(tmp_path.rglob("*")) - before == {dest, *(dest / name for name in _FILES)}
        (dest / "rg").write_bytes(b"earlier")
        (dest / "old").touch()


def _check_refused(root: pathlib.Path, message: str) -> None:
    """Check the whole message, and that an earlier folder stays as it was."""
    (root / _DEST).mkdir()
    (root / _DEST / "rg").write_bytes(b"earlier")
    run = _run(root)
    assert (run.returncode, run.stdout, run.stderr) == (1, "", f"ripgrep_fetch: {message}\n")
    assert _folder(root) == {"rg": b"earlier"}


@pytest.mark.parametrize("download", [_archive(_members()), b"<html>"], ids=["archive", "page"])
def test_a_download_without_the_pinned_hash_is_never_opened(
    checkout: pathlib.Path, download: bytes
) -> None:
    pinned = "0" * 64
    url = _publish(checkout, download, pinned)
    _check_refused(
        checkout,
        f"SHA-256 mismatch for {url}: pyproject.toml pins {pinned}, "
        f"the download has {hashlib.sha256(download).hexdigest()}; nothing written",
    )


def test_an_archive_without_a_licence_file_is_refused(checkout: pathlib.Path) -> None:
    url = _publish(checkout, _archive(_members("UNLICENSE")))
    _check_refused(checkout, f"{url} holds no {_TOP}/UNLICENSE")


@pytest.mark.parametrize(
    ("kind", "link"),
    [(tarfile.SYMTYPE, "COPYING"), (tarfile.LNKTYPE, f"{_TOP}/COPYING"), (tarfile.DIRTYPE, "")],
    ids=["symbolic link", "hard link", "folder"],
)
def test_an_rg_that_is_no_regular_file_counts_as_missing(
    checkout: pathlib.Path, kind: bytes, link: str
) -> None:
    """`extractfile` follows a link inside the archive and would write COPYING as `rg`."""
    rg = tarfile.TarInfo(f"{_TOP}/rg")
    rg.type, rg.linkname = kind, link
    url = _publish(checkout, _archive(_members("rg"), rg))
    _check_refused(checkout, f"{url} holds no {_TOP}/rg")


def test_no_file_at_the_link_is_a_failed_download(checkout: pathlib.Path) -> None:
    url = _publish(checkout, b"")
    path = checkout / f"{_TOP}.tar.gz"
    path.unlink()
    reason = f"<urlopen error [Errno 2] No such file or directory: '{path}'>"
    _check_refused(checkout, f"download failed: {url}: {reason}")


def test_a_download_that_ends_early_is_a_failed_download(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`IncompleteRead` is no `OSError`, so catching that alone ends in a traceback."""
    urlopen = mock.MagicMock()
    response = urlopen.return_value.__enter__.return_value
    response.read.side_effect = http.client.IncompleteRead(b"abc", 5)
    monkeypatch.setattr(urllib.request, "urlopen", urlopen)
    pin: ripgrep_fetch.Pin = {
        "url": "https://example.invalid/{version}/{target}",
        "version": "1.2.3",
        "sha256": {_TARGET: "0" * 64},
    }
    with pytest.raises(ripgrep_fetch.FetchError) as refused:
        ripgrep_fetch.fetch(pin, _TARGET, tmp_path / "_ripgrep")
    url = f"https://example.invalid/1.2.3/{_TARGET}"
    urlopen.assert_called_once_with(url, timeout=60)
    reason = "IncompleteRead(3 bytes read, 5 more expected)"
    assert str(refused.value) == f"download failed: {url}: {reason}"
    assert not (tmp_path / "_ripgrep").exists()


def test_an_unknown_target_names_the_pinned_ones() -> None:
    run = _run(_ROOT, "sparcv9-sun-solaris")
    # Python releases differ in the quotes, and 3.15 adds a guess when a choice is close.
    assert (run.returncode, run.stdout, run.stderr.replace("'", "")) == (
        2,
        "",
        "usage: ripgrep_fetch.py [-h] TARGET\n"
        "ripgrep_fetch.py: error: argument TARGET: invalid choice: sparcv9-sun-solaris"
        " (choose from aarch64-apple-darwin, aarch64-unknown-linux-musl,"
        " x86_64-unknown-linux-musl)\n",
    )

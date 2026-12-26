# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""Fetch the pinned ripgrep for one target into `src/agent6/sandbox/_ripgrep/`."""

from __future__ import annotations

import argparse
import hashlib
import http.client
import io
import pathlib
import shutil
import sys
import tarfile
import tomllib
import urllib.request
from typing import TypedDict

_DEST = "src/agent6/sandbox/_ripgrep"
_FILES = ("COPYING", "LICENSE-MIT", "UNLICENSE", "rg")


class Pin(TypedDict):
    """The `[tool.agent6.ripgrep]` table of `pyproject.toml`."""

    url: str
    version: str
    sha256: dict[str, str]


class FetchError(Exception):
    """A fetch that wrote nothing; the message says why."""


def fetch(pin: Pin, target: str, dest: pathlib.Path) -> None:
    """Replace a folder with ripgrep and its licence files.

    Args:
        pin: The release, its link and its hashes.
        target: A target the pin has a hash for.
        dest: The folder; a `FetchError` leaves it as it was.

    Raises:
        FetchError: The download failed, its hash is not the pinned one, or it lacks a file.
    """
    url = pin["url"].format(version=pin["version"], target=target)
    try:
        with urllib.request.urlopen(url, timeout=60) as response:  # noqa: S310 - the pinned link
            data = response.read()
    except (OSError, http.client.HTTPException) as exc:
        raise FetchError(f"download failed: {url}: {exc}") from exc
    want, got = pin["sha256"][target], hashlib.sha256(data).hexdigest()
    if got != want:
        raise FetchError(
            f"SHA-256 mismatch for {url}: pyproject.toml pins {want}, the download has {got}; "
            "nothing written"
        )
    files: dict[str, bytes] = {}
    with tarfile.open(fileobj=io.BytesIO(data), mode="r:gz") as archive:
        # `extractfile` follows a link, so only regular files are looked up.
        regular = {member.name: member for member in archive if member.isfile()}
        for name in _FILES:
            path = f"ripgrep-{pin['version']}-{target}/{name}"
            source = archive.extractfile(regular[path]) if path in regular else None
            if source is None:
                raise FetchError(f"{url} holds no {path}")
            files[name] = source.read()
    if dest.exists():
        shutil.rmtree(dest)
    dest.mkdir()
    for name, content in files.items():
        (dest / name).write_bytes(content)
    (dest / "rg").chmod(0o755)


def main() -> None:
    """Fetch the target the command line names into this checkout."""
    root = pathlib.Path(__file__).resolve().parent
    config = tomllib.loads((root / "pyproject.toml").read_text(encoding="utf-8"))
    pin: Pin = config["tool"]["agent6"]["ripgrep"]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("target", metavar="TARGET", choices=pin["sha256"])
    target: str = parser.parse_args().target
    try:
        fetch(pin, target, root / _DEST)
    except FetchError as exc:
        sys.exit(f"ripgrep_fetch: {exc}")
    print(f"ripgrep_fetch: wrote {_DEST} (ripgrep {pin['version']}, {target})")


if __name__ == "__main__":
    main()

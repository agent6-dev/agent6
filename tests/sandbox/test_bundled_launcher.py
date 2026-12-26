from __future__ import annotations

import hashlib
import pathlib
import subprocess
import sys
import tempfile
import tomllib
from typing import TYPE_CHECKING

from agent6 import kinds
from agent6.sandbox import container, container_install, jail_launcher, jail_session, ripgrep

if TYPE_CHECKING:
    import pytest


def check_bundled_launcher(root: pathlib.Path) -> None:
    """Run the installed package's launcher and check its reported identity."""
    bundled = pathlib.Path(jail_launcher.__file__).resolve().parent / "_bin"
    host = bundled / "agent6-jail"
    digest = None
    if sys.platform == "darwin":
        assert jail_launcher.macos_supervisor() == bundled / "agent6-launcher"
        assert not host.exists()
        for arch in ("x86_64", "aarch64"):
            assert (
                container_install.launcher(arch) == (bundled / f"agent6-jail-{arch}").read_bytes()
            )
        session = jail_session.JailSession.open(
            kinds.JailPolicy(cwd=root, argv=(), isolation="none", network="host")
        )
    else:
        assert jail_launcher.require_jail_binary() == host
        digest = "sha256:" + hashlib.sha256(host.read_bytes()).hexdigest()
        selected = container.discover(
            root,
            container.ContainerOptions(
                exec=("/usr/bin/env", "-i", "HOME=/tmp", "PATH=/usr/bin:/bin")
            ),
        )
        session = container.prepare(selected)
    try:
        result = session.run(("/bin/echo", "bundled-launcher"))
        assert isinstance(result, kinds.CommandResult), result
        assert result.returncode == 0 and result.stdout == "bundled-launcher\n", result
        assert session.target is not None and session.target.launcher_instance
        if digest is not None:
            assert session.target.launcher_digest == digest
    finally:
        assert not session.close()


def check_bundled_ripgrep() -> None:
    """Run the installed package's `rg` and compare its version with the checkout's pin."""
    rg = ripgrep.bundled()
    assert rg is not None, f"{ripgrep.DIR} holds no rg"
    checkout = pathlib.Path(__file__).resolve().parents[2]
    config = tomllib.loads((checkout / "pyproject.toml").read_text(encoding="utf-8"))
    said = subprocess.check_output((str(rg), "--version"), text=True)
    assert said.split()[:2] == ["ripgrep", config["tool"]["agent6"]["ripgrep"]["version"]], said


def test_bundled_launcher(
    tmp_path: pathlib.Path, static_launcher: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The selected launcher comes from the package, not an environment override."""
    import pytest

    if static_launcher.parent != pathlib.Path(jail_launcher.__file__).resolve().parent / "_bin":
        pytest.skip("the static launcher is outside the package")
    monkeypatch.delenv("AGENT6_JAIL_BIN", raising=False)
    check_bundled_launcher(tmp_path)


def test_bundled_ripgrep() -> None:
    """An installed wheel's `rg` is the release that `pyproject.toml` pins."""
    import pytest

    if ripgrep.bundled() is None:
        pytest.skip("this install bundles no rg")
    check_bundled_ripgrep()


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as directory:
        check_bundled_launcher(pathlib.Path(directory))
    check_bundled_ripgrep()

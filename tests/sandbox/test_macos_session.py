"""macOS uses the local supervisor without a Linux sandbox."""

from __future__ import annotations

import pathlib
import sys
from unittest import mock

import pytest

from agent6 import kinds
from agent6.app import reporter
from agent6.app.session import runtime
from agent6.config import model as config_model
from agent6.sandbox import jail, jail_spawn
from agent6.tools import git_jail
from agent6.ui.cli import check_sandbox


@pytest.fixture
def darwin(tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch) -> pathlib.Path:
    """Install a real serving peer under the Mac package name on Linux."""
    if sys.platform != "linux":
        pytest.skip("simulated macOS with the Linux supervisor")
    binary = jail.require_jail_binary().resolve()
    package = tmp_path / "sandbox"
    bundled = package / "_bin" / "agent6-launcher"
    bundled.parent.mkdir(parents=True)
    bundled.symlink_to(binary)
    (bundled.parent / "agent6-jail-aarch64").symlink_to(binary)
    monkeypatch.setattr(jail, "__file__", str(package / "jail.py"))
    monkeypatch.delenv("AGENT6_JAIL_BIN", raising=False)
    monkeypatch.delenv("AGENT6_DISABLE_SANDBOX", raising=False)
    monkeypatch.setattr(sys, "platform", "darwin")
    monkeypatch.setattr(
        jail, "locate_jail_binary", mock.Mock(side_effect=AssertionError("Linux lookup"))
    )
    monkeypatch.setattr(
        jail_spawn.Spawner, "open", mock.Mock(side_effect=AssertionError("git spawner"))
    )
    return bundled


def _serve(root: pathlib.Path, binary: pathlib.Path) -> None:
    cfg = config_model.Config()
    selected = runtime.select_isolation(
        cfg, cwd=root, confirm_unconfined=lambda *_: True, reporter=reporter.STDIO_REPORTER
    )
    assert selected == "none"
    access = runtime.prepare_local_execution(cfg, root, selected)
    try:
        session = access.session
        assert session._proc.args == [str(binary)]
        assert session.target is not None and session.target.transport == "local"
        assert session.target.launcher_instance and not session.spawn
        assert git_jail.opener(cfg)(root) is None
        result = session.run(("/bin/echo", "served"))
        assert isinstance(result, kinds.CommandResult) and result.ok and result.stdout == "served\n"
    finally:
        assert not access.close()


@pytest.mark.parametrize("override", [False, True])
def test_auto_prepares_only_the_native_supervisor(
    darwin: pathlib.Path, tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, override: bool
) -> None:
    """The override is a path, even without a slash, and the launcher inherits no environment."""
    monkeypatch.chdir(tmp_path)
    binary = darwin
    if override:
        binary = tmp_path / "my launcher"
        darwin.rename(binary)
        monkeypatch.setenv("AGENT6_JAIL_BIN", binary.name)
    with mock.patch.object(jail.subprocess, "Popen", wraps=jail.subprocess.Popen) as spawn:
        _serve(tmp_path, binary)
    calls = [c for c in spawn.call_args_list if c.args[0] == [str(binary)]]
    assert len(calls) == 1 and calls[0].kwargs["env"] == {}


@pytest.mark.skipif(sys.platform != "darwin", reason="requires the installed macOS supervisor")
def test_installed_macos_supervisor_serves_a_command(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("AGENT6_JAIL_BIN", raising=False)
    monkeypatch.delenv("AGENT6_DISABLE_SANDBOX", raising=False)
    _serve(tmp_path, pathlib.Path(jail.__file__).resolve().parent / "_bin" / "agent6-launcher")


@pytest.mark.parametrize(
    "failure", ["missing", "permissions", "format", "interpreter", "handshake"]
)
def test_unusable_supervisor_names_the_path_and_remedy_without_fallback(
    darwin: pathlib.Path, tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, failure: str
) -> None:
    """A broken override cannot fall through to the bundle, nor the bundle to a Linux binary."""
    binary = darwin
    if failure == "missing":
        binary.unlink()
    else:
        binary = tmp_path / "override"
        monkeypatch.setenv("AGENT6_JAIL_BIN", str(binary))
        binary.write_text(
            {
                "permissions": "#!/bin/sh\n",
                "format": "not executable",
                "interpreter": "#!/no/such/interpreter\n",
                "handshake": "#!/bin/sh\nread -r policy\necho '{}'\n",
            }[failure]
        )
        binary.chmod(0o600 if failure == "permissions" else 0o700)
    before = jail.live_launchers.copy()
    with pytest.raises(jail.JailUnavailableError) as info:
        runtime.prepare_local_execution(config_model.Config(), tmp_path, "none").close()
    text = str(info.value)
    assert str(binary) in text and "install" in text.lower() and "AGENT6_JAIL_BIN" in text
    if failure == "handshake":
        assert "handshake" in text
    assert jail.live_launchers == before


@pytest.mark.parametrize("missing", [False, True])
def test_check_identifies_the_unconfined_supervisor(
    darwin: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: pathlib.Path,
    capsys: pytest.CaptureFixture[str],
    missing: bool,
) -> None:
    monkeypatch.chdir(tmp_path)
    if missing:
        darwin.unlink()
    checks = check_sandbox.check_sandbox_section(config_model.Config())
    output = capsys.readouterr().out
    assert str(darwin) in output and "no sandbox" in output
    if missing:
        assert any(row.status == "FAIL" and str(darwin) in row.detail for row in checks)
    else:
        assert "commands run unconfined" in output

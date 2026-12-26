# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""A foreground answer whose cleanup is unconfirmed fails the command."""

from __future__ import annotations

import pytest

from agent6.sandbox import jail_launcher, jail_session


def test_an_exit_zero_answer_with_a_cleanup_error_fails_with_the_code_and_reason(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An exit-0 answer with a cleanup error and no survivors read as a success.

    The macOS supervisor reports a process group it could not confirm empty in `error` alone,
    so a verify gate passed while the command's processes could still run.
    """
    session = jail_session.JailSession.__new__(jail_session.JailSession)
    for name, value in (("_memory_limit_mib", 0), ("target", None)):
        monkeypatch.setattr(session, name, value, raising=False)
    error = "process group cleanup unconfirmed: SIGKILL: Operation not permitted"
    survivors: list[int] = []
    answer: dict[str, object] = {
        "returncode": 0,
        "stdout": "",
        "stderr": "",
        "survivors": survivors,
        "error": error,
    }

    def request(*_args: object, **_kwargs: object) -> dict[str, object]:
        return answer

    monkeypatch.setattr(jail_session.JailSession, "_request", request)
    with pytest.raises(jail_launcher.JailUnavailableError) as raised:
        session.run(("true",))
    assert str(raised.value) == f"command cleanup unconfirmed (exit code 0): {error}"

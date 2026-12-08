# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""How agent6 starts the agent6-gitoxide helper and what it accepts back.

Stub helpers stand in for the program, so these run without a built helper: each is a script
that records how it was started or answers a reply a hostile or broken helper could write.
"""

from __future__ import annotations

import base64
import json
import os
import pathlib
import sys
import textwrap
import time

import pydantic
import pytest

from agent6 import errors
from agent6.vcs.gitoxide import helper

_TEXT = pydantic.TypeAdapter(str)
_HEAD = pydantic.TypeAdapter(helper.Head)
_SHA = "a" * 40


def _stub(tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, body: str) -> pathlib.Path:
    """Install a Python stub as the helper; return the folder it may write a record to."""
    stub = tmp_path / "agent6-gitoxide"
    stub.write_text(f"#!{sys.executable}\n" + textwrap.dedent(body), encoding="utf-8")
    stub.chmod(0o755)
    monkeypatch.setattr(helper, "HELPER", stub)
    return tmp_path


def _answering(tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, reply: object) -> None:
    """Install a stub that reads the request and writes `reply` as JSON."""
    _stub(
        tmp_path,
        monkeypatch,
        f"""
        import sys
        sys.stdin.buffer.read()
        sys.stdout.write({json.dumps(json.dumps(reply))})
        """,
    )


def test_the_helper_starts_with_no_argument_no_environment_and_root_as_its_directory(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The helper gets no argument and no variable, so no secret and no git override."""
    record = tmp_path / "started.json"
    _stub(
        tmp_path,
        monkeypatch,
        f"""
        import json, os, sys
        request = json.load(sys.stdin)
        with open({str(record)!r}, "w") as f:
            json.dump({{"argv": sys.argv[1:], "env": dict(os.environ), "cwd": os.getcwd(),
                       "request": request}}, f)
        sys.stdout.write(json.dumps({{"results": ["ok"], "checked_graphs": []}}))
        """,
    )
    monkeypatch.setenv("OPENAI_API_KEY", "sk-secret")
    monkeypatch.setenv("GIT_DIR", "/elsewhere")
    assert helper.run(tmp_path, "toplevel", _TEXT, name=b"\xff/x", sha="abc") == "ok"
    started = json.loads(record.read_text(encoding="utf-8"))
    assert started["argv"] == []
    # Python adds LC_CTYPE when it starts with none; the helper itself gets nothing.
    assert set(started["env"]) <= {"LC_CTYPE"}
    assert started["cwd"] == "/"
    request = started["request"]
    assert request["protocol"] == helper.PROTOCOL
    assert base64.b64decode(request["repository"]) == os.fsencode(tmp_path.absolute())
    assert request["identity"] == {"name": None, "email": None}
    assert request["excludes"] is None
    operation = request["operations"][0]
    assert operation == {
        "op": "toplevel",
        "name": base64.b64encode(b"\xff/x").decode(),
        "sha": "abc",
    }


def test_a_name_that_is_not_utf8_crosses_both_ways_unchanged(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    raw = b"caf\xe9/\x00\xff"
    _answering(
        tmp_path,
        monkeypatch,
        {
            "results": [{"referent": base64.b64encode(raw).decode(), "sha": None}],
            "checked_graphs": [],
        },
    )
    head = helper.run(tmp_path, "head", _HEAD)
    assert (head.referent, head.sha) == (raw, None)


def test_a_helper_past_its_limit_is_stopped_and_the_error_names_the_timeout(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A hung helper gets TERM; one that ignores it gets KILL after the grace."""
    _stub(
        tmp_path,
        monkeypatch,
        """
        import signal, time
        signal.signal(signal.SIGTERM, signal.SIG_IGN)
        time.sleep(60)
        """,
    )
    monkeypatch.setattr(helper, "TIMEOUT_S", 0.5)
    monkeypatch.setattr(helper, "TERM_GRACE_S", 0.5)
    started = time.monotonic()
    with pytest.raises(errors.GitTimeoutError, match="agent6-gitoxide head timed out after"):
        helper.run(tmp_path, "head", _HEAD)
    assert time.monotonic() - started < 10


def test_a_missing_helper_refuses_naming_the_fix(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(helper, "HELPER", tmp_path / "absent")
    with pytest.raises(errors.OperatorError, match=r'needs the agent6-gitoxide helper.*"git"'):
        helper.run(tmp_path, "head", _HEAD)


def test_a_helper_ended_by_a_signal_is_a_git_error_with_its_stderr_escaped(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The stderr a failure quotes is bounded and escaped; the safe message holds none of it."""
    _stub(
        tmp_path,
        monkeypatch,
        """
        import os, signal, sys
        sys.stdin.buffer.read()
        sys.stderr.write("\\x1b]0;owned\\x07panicked at " + "x" * 100000)
        sys.stderr.flush()
        os.kill(os.getpid(), signal.SIGBUS)
        """,
    )
    with pytest.raises(errors.GitError) as caught:
        helper.run(tmp_path, "head", _HEAD)
    message = str(caught.value)
    assert message.startswith("agent6-gitoxide head ended by SIGBUS: ")
    assert "\x1b" not in message and "\\x1b]0;owned\\x07panicked" in message
    assert len(message) < helper.STDERR_KEPT + 200
    assert "panicked" not in caught.value.safe_message
    assert type(caught.value) is errors.GitError


@pytest.mark.parametrize(
    ("kind", "raised"),
    [
        ("no_answer", helper.NoAnswer),
        ("not_a_repository", helper.NotARepository),
        ("refused", errors.UnreadableRepositoryError),
        ("failed", errors.GitError),
        ("bad_request", errors.GitError),
    ],
)
def test_each_error_kind_raises_the_git_error_kin_the_git_runner_raises(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    kind: str,
    raised: type[errors.GitError],
) -> None:
    error = {"kind": kind, "message": "bad \x1b[2J name", "operation": 0}
    _answering(tmp_path, monkeypatch, {"results": [], "error": error})
    with pytest.raises(errors.GitError) as caught:
        helper.run(tmp_path, "head", _HEAD)
    assert type(caught.value) is raised
    assert str(caught.value) == "agent6-gitoxide head failed: bad \\x1b[2J name"
    assert "name" not in caught.value.safe_message


@pytest.mark.parametrize(
    ("reply", "named"),
    [
        ({"results": [{"referent": None, "sha": 7}], "checked_graphs": []}, "result.sha"),
        ({"results": [{"referent": None, "sha": "HEAD"}], "checked_graphs": []}, "result.sha"),
        ({"results": [{"referent": "not base64!", "sha": None}], "checked_graphs": []}, "referent"),
        ({"results": [{"referent": None}], "checked_graphs": []}, "result.sha"),
        (
            {"results": [{"referent": None, "sha": None, "extra": 1}], "checked_graphs": []},
            "result.extra",
        ),
        ({"results": [{"referent": None, "sha": None}], "checked_graphs": ["x"]}, "checked_graphs"),
        ({"results": [], "error": {"kind": "boom", "message": "", "operation": 0}}, "error.kind"),
        ({"results": [{"referent": None, "sha": None}]}, "no result and no error"),
        ({"results": [], "checked_graphs": []}, "no result and no error"),
        ([], "reply"),
        ({"results": [], "error": {"kind": "failed", "message": "", "operation": 3}}, "another"),
    ],
)
def test_a_reply_that_fails_a_check_is_a_git_error_naming_the_field(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, reply: object, named: str
) -> None:
    _answering(tmp_path, monkeypatch, reply)
    with pytest.raises(errors.GitError, match=named) as caught:
        helper.run(tmp_path, "head", _HEAD)
    assert type(caught.value) is errors.GitError


@pytest.mark.parametrize(
    "stdout",
    [b"not json", b'{"results": [' * 200 + b"]" * 200 + b"}", b"\xff\xfe"],
)
def test_a_reply_that_is_not_json_is_a_git_error(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, stdout: bytes
) -> None:
    _stub(
        tmp_path,
        monkeypatch,
        f"""
        import sys
        sys.stdin.buffer.read()
        sys.stdout.buffer.write({stdout!r})
        """,
    )
    with pytest.raises(errors.GitError, match="agent6-gitoxide head: the reply"):
        helper.run(tmp_path, "head", _HEAD)


def test_a_reply_past_the_limit_kills_the_helper(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _stub(
        tmp_path,
        monkeypatch,
        """
        import sys, time
        sys.stdin.buffer.read()
        while True:
            sys.stdout.write("x" * 65536)
        """,
    )
    monkeypatch.setattr(helper, "REPLY_LIMIT", 1 << 20)
    with pytest.raises(errors.GitError, match=f"the reply passed {1 << 20} bytes"):
        helper.run(tmp_path, "head", _HEAD)


def test_checked_commit_graphs_travel_to_the_next_request(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    record = tmp_path / "request.json"
    _stub(
        tmp_path,
        monkeypatch,
        f"""
        import json, sys
        request = json.load(sys.stdin)
        open({str(record)!r}, "w").write(json.dumps(request["checked_graphs"]))
        print(json.dumps({{"results": ["ok"], "checked_graphs": [{_SHA!r}]}}))
        """,
    )
    monkeypatch.setattr(helper, "_checked_graphs", {})
    helper.run(tmp_path, "toplevel", _TEXT)
    assert json.loads(record.read_text(encoding="utf-8")) == []
    helper.run(tmp_path, "toplevel", _TEXT)
    assert json.loads(record.read_text(encoding="utf-8")) == [_SHA]


def test_the_remembered_graphs_keep_the_newest_64(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The checked graphs grew without bound in a long-lived process."""
    graphs = tmp_path / "graphs.json"
    _stub(
        tmp_path,
        monkeypatch,
        f"""
        import json, sys
        json.load(sys.stdin)
        graphs = json.load(open({str(graphs)!r}))
        print(json.dumps({{"results": ["ok"], "checked_graphs": graphs}}))
        """,
    )
    monkeypatch.setattr(helper, "_checked_graphs", {})
    names = [f"{n:040x}" for n in range(65)]
    for reply in (names[:64], names[:1], names[64:]):
        graphs.write_text(json.dumps(reply), encoding="utf-8")
        helper.run(tmp_path, "toplevel", _TEXT)
    assert list(helper._checked_graphs) == [*names[2:64], names[0], names[64]]


def test_an_argument_named_op_cannot_replace_the_operation(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The operation's name went first, so an argument named `op` replaced it."""
    record = tmp_path / "request.json"
    _stub(
        tmp_path,
        monkeypatch,
        f"""
        import json, sys
        request = json.load(sys.stdin)
        open({str(record)!r}, "w").write(json.dumps(request["operations"]))
        print(json.dumps({{"results": ["ok"], "checked_graphs": []}}))
        """,
    )
    helper.run(tmp_path, "toplevel", _TEXT, op="init_repo")
    assert json.loads(record.read_text(encoding="utf-8")) == [{"op": "toplevel"}]

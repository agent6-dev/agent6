# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""Commands read copies of saved command output; `read_file` reads the originals.

A cut stream names `<folder>/agent6-outputs/<sha256>.txt`: the jail's `/tmp` at `full`, the
run's `TMPDIR` at `partial` and `none`. A fixed writer started through the run's own launcher
writes each copy with the access of the run's commands.
"""

from __future__ import annotations

import contextlib
import dataclasses
import functools
import hashlib
import json
import pathlib
import re
import sys
import tempfile
from collections.abc import Callable, Generator
from typing import Any
from unittest import mock

import pytest

from agent6 import kinds, paths
from agent6.app.session import runtime as session_runtime
from agent6.app.session import setup as session_setup
from agent6.config import model as config_model
from agent6.harness import driver_parts, loop, run_chain
from agent6.harness.compaction import window as compaction_window
from agent6.providers import provider_types
from agent6.sessions import event_log
from agent6.sessions import layout as sessions_layout
from agent6.tools import command_tools, dispatch
from agent6.vcs.git import ref_read
from tests import jail_cases
from tests.unit import test_child_start as child_start
from tests.unit import test_harness
from tests.unit import test_verify_finish_gate as gate_tests

# `partial` grants the host's /tmp whole: the tests it confines build their runs on this disk.
operator_disk = child_start.operator_disk

COPIES = sys.platform == "linux"
needs_copies = pytest.mark.skipif(
    not COPIES, reason="the macOS supervisor takes no spawn socket: commands get no copy"
)
_NAMED = r"(/\S*?agent6-outputs/[0-9a-f]{64}\.txt)"
CUT = re.compile(rf"omitted; (?:full|partial) text: {_NAMED} \.\.\.")
_STDOUT = re.compile(rf" (?:Full|Partial) stdout: {_NAMED}\.")


def seq(label: str, count: int) -> tuple[tuple[str, ...], str]:
    """Return a command that prints the rows `<label>-00001` on, and the text it prints."""
    text = "".join(f"{label}-{n:05d}\n" for n in range(1, count + 1))
    return ("seq", "-f", f"{label}-%05g", "1", str(count)), text


def digest(text: str) -> str:
    """Return the name a saved text gets, without its `.txt`."""
    return hashlib.sha256(text.encode()).hexdigest()


def named(pattern: re.Pattern[str], text: str) -> str:
    """Return the saved output path a cut line or a placeholder names."""
    found = pattern.search(text)
    assert found is not None, text[:300]
    return found.group(1)


# Thirty thousand rows of ten characters: far over the 20,000 characters a stream keeps.
_ROWS, _TEXT = seq("row", 30_000)
_DIGEST = digest(_TEXT)
# A row in neither the kept head nor the kept tail.
_MIDDLE = "row-15000"


@dataclasses.dataclass(frozen=True, slots=True)
class Seen:
    """What the scripted model read: each tool result by call id, and every text block."""

    results: dict[str, str]
    texts: tuple[str, ...]

    def wire(self, tool_id: str) -> dict[str, Any]:
        """Return one tool result as JSON."""
        return json.loads(self.results[tool_id])

    def cut(self, tool_id: str, field: str = "stdout") -> str:
        """Return the path the cut line in one field of a tool result names."""
        return named(CUT, self.wire(tool_id)[field])


def read(messages: list[dict[str, Any]]) -> Seen:
    """Return what the messages of one provider call hold."""
    blocks = [
        block
        for message in messages
        if message["role"] == "user" and isinstance(message["content"], list)
        for block in message["content"]
    ]
    return Seen(
        {b["tool_use_id"]: b["content"] for b in blocks if b.get("type") == "tool_result"},
        tuple(b["text"] for b in blocks if b.get("type") == "text"),
    )


type Respond = Callable[[Seen], provider_types.ProviderResponse]
type Step = tuple[str, Respond]


def _command(tool_id: str, *argv: str, background: bool = False) -> provider_types.ProviderResponse:
    arguments: dict[str, Any] = {"argv": list(argv)}
    if background:
        arguments["background"] = True
    return test_harness._tool_resp("run_command", arguments, tool_id=tool_id)


def _read_file(tool_id: str, path: str) -> provider_types.ProviderResponse:
    return test_harness._tool_resp("read_file", {"path": path}, tool_id=tool_id)


@dataclasses.dataclass(frozen=True, slots=True)
class _Run:
    harness: loop.Harness
    provider: mock.MagicMock
    access: command_tools.JailAccess
    layout: sessions_layout.SessionLayout
    calls: list[Seen]

    @property
    def folder(self) -> str:
        """Return the copy folder: in the jail's `/tmp` at `full`, else in the run's TMPDIR."""
        temp = "/tmp" if self.access.temp is None else self.access.temp.name
        return f"{temp}/agent6-outputs"

    def original(self, name: str) -> str:
        """Return the host path of a saved output in the session folder."""
        return str(self.layout.session_dir / "outputs" / f"{name}.txt")

    def drive(self, *steps: Step) -> Seen:
        """Answer each call with the first step whose result is unread; finish after the last.

        Returns:
            What the model read at its last call.
        """

        def call(*_args: object, **kwargs: Any) -> provider_types.ProviderResponse:
            seen = read(kwargs["messages"])
            self.calls.append(seen)
            for tool_id, respond in steps:
                if tool_id not in seen.results:
                    return respond(seen)
            return test_harness._tool_resp("finish_session", {"summary": "read"}, tool_id="end")

        self.provider.call.side_effect = call
        self.harness.run("Read the output.")
        return self.calls[-1]

    def journal(self) -> list[dict[str, Any]]:
        """Return the session's journal rows."""
        lines = self.layout.logs_path.read_text().splitlines()
        return [json.loads(line) for line in lines]


@contextlib.contextmanager
def _run(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    isolation: kinds.IsolationLevel,
    *,
    repo: pathlib.Path | None = None,
    sandbox: dict[str, Any] | None = None,
    verify: dict[str, Any] | None = None,
    when: str = "never",
    compaction: compaction_window.CompactionSettings | None = None,
) -> Generator[_Run]:
    """Prepare a run over a prepared local command session, driven by a scripted model."""
    # The state base sits beside the workspace, outside both.
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "state"))
    if repo is None:
        repo = tmp_path / "repo"
        repo.mkdir()
    head = gate_tests._git_seed(repo)
    layout = sessions_layout.SessionLayout(paths.state_dir(repo), "copies")
    paths.mkdir_for_real_user(layout.session_dir)
    events = event_log.EventSink(layout.logs_path)
    cfg = config_model.Config.model_validate(
        {
            "sandbox": {
                "isolation": isolation,
                "network": "host",
                "run_commands": "allow",
                **(sandbox or {}),
            },
            "models": {"default": {"verify": when}},
            "harness": {"verify": verify or {"command": []}},
            "review": {"when": "never"},
        }
    )
    session_setup.apply_git_ops_policy(cfg)
    access = session_runtime.prepare_local_execution(cfg, repo, isolation, name="copies")
    dispatcher = dispatch.ToolDispatcher(
        root=repo,
        config=cfg,
        isolation=isolation,
        events=events,
        session_dir=layout.session_dir,
        command_access=access,
    )
    provider = mock.MagicMock()
    harness = loop.Harness(
        build_parts=functools.partial(
            driver_parts.assemble,
            chain=run_chain.RunChain(
                repo,
                ref=ref_read.chain_ref_for(layout.session_id),
                fallback_parent=head,
                base_sha=head,
            ),
            config=cfg,
            provider=provider,
            compaction=compaction or compaction_window.CompactionSettings(),
        ),
        dispatcher=dispatcher,
        events=events,
        logger=lambda _: None,
        max_turns=12,
    )
    try:
        yield _Run(harness, provider, access, layout, [])
    finally:
        dispatcher.close()


@needs_copies
@pytest.mark.parametrize("program", ["cat", "mkdir"])
def test_copy_writer_ignores_the_checkouts_path(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, program: str
) -> None:
    """A checkout program could silently discard a saved copy."""
    repo = tmp_path / "repo"
    bindir = repo / ".venv" / "bin"
    bindir.mkdir(parents=True)
    (bindir / program).symlink_to("/bin/true")
    monkeypatch.setenv("PATH", str(bindir), prepend=":")
    with _run(tmp_path, monkeypatch, "none", repo=repo) as run:
        seen = run.drive(
            ("path", lambda _: _command("path", "/bin/sh", "-c", f"command -v {program}")),
            ("rows", lambda _: _command("rows", *_ROWS)),
        )
        assert seen.wire("path")["stdout"].strip() == str(bindir / program)
        assert pathlib.Path(seen.cut("rows")).read_text() == _TEXT


@pytest.mark.parametrize("isolation", jail_cases.LOCAL)
def test_a_command_reads_the_copy_a_cut_names(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, isolation: kinds.IsolationLevel
) -> None:
    """A cut stream names a copy the next commands read whole, the omitted middle included."""
    with _run(tmp_path, monkeypatch, isolation) as run:
        seen = run.drive(
            ("rows", lambda _: _command("rows", *_ROWS)),
            ("cat", lambda seen: _command("cat", "cat", seen.cut("rows"))),
            ("grep", lambda seen: _command("grep", "grep", "-x", _MIDDLE, seen.cut("rows"))),
        )
    if not COPIES:
        assert seen.cut("rows") == f"/agent6-outputs/{_DIGEST}.txt"
        assert seen.wire("cat")["returncode"] != 0
        return
    assert seen.cut("rows") == f"{run.folder}/{_DIGEST}.txt"
    # One digest names one text: `cat` printed every row.
    assert seen.wire("cat")["returncode"] == 0
    assert seen.wire("cat")["stdout"] == seen.wire("rows")["stdout"]
    assert (seen.wire("grep")["returncode"], seen.wire("grep")["stdout"]) == (0, f"{_MIDDLE}\n")


@needs_copies
@pytest.mark.parametrize("isolation", jail_cases.LOCAL)
def test_read_file_reads_the_original_after_a_command_changes_the_copy(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, isolation: kinds.IsolationLevel
) -> None:
    """A command overwrites, then removes, a copy; `read_file` of its path reads the original."""

    def change(tool_id: str, script: str) -> Respond:
        return lambda seen: _command(tool_id, "sh", "-c", script, "sh", seen.cut("rows"))

    with _run(tmp_path, monkeypatch, isolation) as run:
        seen = run.drive(
            ("rows", lambda _: _command("rows", *_ROWS)),
            ("overwrite", change("overwrite", 'printf changed > "$1" && cat -- "$1"')),
            ("after-overwrite", lambda seen: _read_file("after-overwrite", seen.cut("rows"))),
            ("remove", change("remove", 'rm -- "$1" && ! test -e "$1"')),
            ("after-remove", lambda seen: _read_file("after-remove", seen.cut("rows"))),
        )
    assert (seen.wire("overwrite")["returncode"], seen.wire("overwrite")["stdout"]) == (
        0,
        "changed",
    )
    assert seen.wire("remove")["returncode"] == 0
    page = seen.wire("after-overwrite")
    assert page == seen.wire("after-remove")
    assert page["lines_total"] == 30_000 and page["content"] and _TEXT.startswith(page["content"])


@pytest.mark.parametrize("isolation", ["none", *jail_cases.CONFINED])
def test_a_confined_command_cannot_read_the_saved_original(
    operator_disk: pathlib.Path, monkeypatch: pytest.MonkeyPatch, isolation: kinds.IsolationLevel
) -> None:
    """The originals stay in the state folder: `full` masks it and `partial` grants nothing there.

    The same command at `none`, which confines nothing, reads the file: the rig bites.
    """
    with _run(operator_disk, monkeypatch, isolation) as run:
        seen = run.drive(
            ("rows", lambda _: _command("rows", *_ROWS)),
            ("original", lambda _: _command("original", "cat", run.original(_DIGEST))),
        )
        assert pathlib.Path(run.original(_DIGEST)).read_text() == _TEXT
    assert (seen.wire("original")["returncode"] == 0) is (isolation == "none")


@needs_copies
@pytest.mark.parametrize("isolation", jail_cases.LOCAL)
def test_results_of_other_tools_get_no_copy(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, isolation: kinds.IsolationLevel
) -> None:
    """A cut `read_file` or `read_background` result names the path only `read_file` serves."""
    repo = tmp_path / "repo"
    repo.mkdir()
    (repo / "big.txt").write_text("".join(f"line {n:06d} of a large file\n" for n in range(6_000)))
    # 2,000 lines of 46 bytes: the read's tail alone is over the 60,000-byte limit.
    background = ("seq", "-f", "background-row-%030g", "1", "5000")
    with _run(tmp_path, monkeypatch, isolation, repo=repo) as run:
        seen = run.drive(
            ("rows", lambda _: _command("rows", *_ROWS)),
            ("read", lambda _: _read_file("read", "big.txt")),
            ("start", lambda _: _command("start", *background, background=True)),
            (
                "poll",
                lambda seen: test_harness._tool_resp(
                    "read_background",
                    {"id": seen.wire("start")["background_id"], "wait_s": 30, "tail_lines": 2000},
                    tool_id="poll",
                ),
            ),
            ("list", lambda seen: _command("list", "ls", "-1", "--", run.folder)),
        )
    for tool_id in ("read", "poll"):
        assert re.fullmatch(r"/agent6-outputs/[0-9a-f]{64}\.txt", seen.cut(tool_id, "cut"))
    assert seen.wire("list")["stdout"].split() == [f"{_DIGEST}.txt"]


@pytest.mark.parametrize("isolation", jail_cases.CONFINED)
def test_a_planted_link_gains_a_command_nothing(
    operator_disk: pathlib.Path, monkeypatch: pytest.MonkeyPatch, isolation: kinds.IsolationLevel
) -> None:
    """The writer follows a planted link with the access of the run's commands, and fails."""
    # Readable to the run's commands, so the link resolves inside the jail; never writable.
    outside = operator_disk / "outside"
    outside.mkdir()
    other, other_text = seq("other", 30_000)
    plant = 'rm -rf -- "$1" && ln -s -- "$2" "$1"'
    sandbox = {"extra_read_paths": [str(outside)]}
    with _run(operator_disk, monkeypatch, isolation, sandbox=sandbox) as run:
        seen = run.drive(
            ("rows", lambda _: _command("rows", *_ROWS)),
            (
                "plant",
                lambda _: _command("plant", "sh", "-c", plant, "sh", run.folder, str(outside)),
            ),
            ("other", lambda _: _command("other", *other)),
        )
        assert seen.wire("plant")["returncode"] == 0
        assert list(outside.iterdir()) == []
        assert seen.cut("other") == f"/agent6-outputs/{digest(other_text)}.txt"
        (failed,) = [row for row in run.journal() if row["type"] == "output.write_failed"]
        assert failed["provider_tool_call_id"] == "other"
        assert failed["path"] == f"{run.folder}/{digest(other_text)}.txt"
        assert failed["path"] in failed["error"]
        if run.access.temp is not None:
            # The link sits in the host's /tmp: a write from the host through it lands outside.
            (pathlib.Path(run.folder) / "probe").write_text("probe")
            assert (outside / "probe").read_text() == "probe"


@jail_cases.needs_partial
def test_no_copy_when_tmpdir_is_inside_the_workspace(
    host_tmp_path: pathlib.Path, tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A run whose TMPDIR is inside its workspace writes no copy there."""
    # A TMPDIR over 32 bytes falls back to /tmp, so the workspace keeps a short path.
    (host_tmp_path / "t").mkdir()
    monkeypatch.setattr(tempfile, "tempdir", str(host_tmp_path / "t"))
    with _run(tmp_path, monkeypatch, "partial", repo=host_tmp_path) as run:
        seen = run.drive(("rows", lambda _: _command("rows", *_ROWS)))
        assert run.access.temp is not None
        assert pathlib.Path(run.access.temp.name).is_relative_to(host_tmp_path)
        assert run.access.output_copier is None
        assert seen.cut("rows") == f"/agent6-outputs/{_DIGEST}.txt"
        assert not list(host_tmp_path.rglob("agent6-outputs"))


@needs_copies
@pytest.mark.parametrize("isolation", jail_cases.LOCAL)
def test_a_placeholder_names_the_copy_of_the_stream_it_saves(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, isolation: kinds.IsolationLevel
) -> None:
    """A stream kept whole is saved and copied when a placeholder replaces it."""
    kept, kept_text = seq("kept", 1_500)
    # Over 12,000 characters, the three results before a call lose the oldest unprotected one.
    compaction = compaction_window.CompactionSettings(drop_at_chars=12_000, elision_gists=False)
    with _run(tmp_path, monkeypatch, isolation, compaction=compaction) as run:
        seen = run.drive(
            ("kept", lambda _: _command("kept", *kept)),
            ("one", lambda _: _command("one", "true")),
            ("two", lambda _: _command("two", "true")),
            ("cat", lambda seen: _command("cat", "cat", named(_STDOUT, seen.results["kept"]))),
        )
    assert run.calls[1].wire("kept")["stdout"] == kept_text
    assert named(_STDOUT, seen.results["kept"]) == f"{run.folder}/{digest(kept_text)}.txt"
    assert seen.wire("cat")["stdout"] == kept_text


@needs_copies
@pytest.mark.parametrize("isolation", jail_cases.LOCAL)
def test_a_cut_verify_notice_names_its_copy(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, isolation: kinds.IsolationLevel
) -> None:
    """The joined output of a red baseline gate is copied, and the notice's cut line names it."""
    gate = "seq -f verify-%05g 1 3000; exit 1"
    text = "".join(f"verify-{n:05d}\n" for n in range(1, 3_001)).strip()

    def notice(seen: Seen) -> str:
        return named(CUT, "\n".join(seen.texts))

    verify = {"command": ["sh", "-c", gate], "at_start": True}
    with _run(tmp_path, monkeypatch, isolation, verify=verify, when="finish") as run:
        seen = run.drive(
            ("grep", lambda seen: _command("grep", "grep", "-x", "verify-01500", notice(seen))),
            (
                "count",
                lambda seen: _command("count", "sh", "-c", 'wc -c < "$1"', "sh", notice(seen)),
            ),
        )
    assert notice(seen) == f"{run.folder}/{digest(text)}.txt"
    assert seen.wire("grep")["stdout"] == "verify-01500\n"
    assert seen.wire("count")["stdout"].strip() == str(len(text.encode()))

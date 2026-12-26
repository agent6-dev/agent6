# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""Completion sees the verb a command line gets when it names none (`ask` is `ask query`)."""

from __future__ import annotations

import os
import pathlib
import subprocess
import sys

import pytest

import agent6

_AGENT6 = pathlib.Path(sys.executable).with_name("agent6")


def _complete(tmp_path: pathlib.Path, line: str) -> list[str]:
    """Return what the installed `agent6` offers at the end of the line, as a shell asks."""
    out = tmp_path / "completions.txt"
    env = {
        **os.environ,
        "XDG_CONFIG_HOME": str(tmp_path / "config"),
        "XDG_STATE_HOME": str(tmp_path / "state"),
        "_ARGCOMPLETE": "1",
        "_ARGCOMPLETE_IFS": "\n",
        "_ARGCOMPLETE_STDOUT_FILENAME": str(out),
        "COMP_LINE": line,
        "COMP_POINT": str(len(line)),
    }
    subprocess.run([str(_AGENT6)], cwd=tmp_path, env=env, check=True, timeout=60)
    # A lone completion carries the space the shell types after it.
    return [word.removesuffix(" ") for word in out.read_text(encoding="utf-8").split("\n")]


@pytest.fixture
def workdir(tmp_path: pathlib.Path) -> pathlib.Path:
    if not _AGENT6.exists():
        pytest.skip(f"no agent6 script beside {sys.executable}")
    (tmp_path / "shots").mkdir()
    (tmp_path / "shots" / "a.png").write_bytes(b"")
    return tmp_path


@pytest.mark.parametrize("complete", [False, True], ids=["version", "tab"])
def test_simple_queries_skip_run_preparation(workdir: pathlib.Path, complete: bool) -> None:
    """Importing the resume reader at parser startup loaded the run loop on every Tab."""
    env = os.environ.copy()
    out = workdir / "completions.txt"
    args = [sys.executable, "-X", "importtime", str(_AGENT6)]
    if complete:
        env.update(
            _ARGCOMPLETE="1",
            _ARGCOMPLETE_STDOUT_FILENAME=str(out),
            COMP_LINE="agent6 ru",
            COMP_POINT="9",
        )
    else:
        args.append("--version")
    done = subprocess.run(
        args, cwd=workdir, env=env, capture_output=True, text=True, check=True, timeout=60
    )
    if complete:
        assert out.read_text(encoding="utf-8") == "run "
    else:
        assert done.stdout.strip() == f"agent6 {agent6.__version__}"
    assert "agent6.ui.cli.entry" in done.stderr
    for module in ("agent6.app.resume_record", "agent6.app.session.prepare", "agent6.harness.loop"):
        assert module not in done.stderr


@pytest.mark.parametrize(
    ("line", "offered"),
    [
        ("agent6 ask --image sh", "shots/"),
        ("agent6 ask --file shots/", "shots/a.png"),
        ("agent6 ask --preset ", "review"),
        ("agent6 plan --preset ", "review"),
        ("agent6 ask --im", "--image"),
        ("agent6 --config c.toml ask --image sh", "shots/"),
        ('agent6 "ask" --image sh', "shots/"),
        ("agent6 'plan' --preset ", "review"),
    ],
)
def test_a_flag_after_an_implied_verb_completes(
    workdir: pathlib.Path, line: str, offered: str
) -> None:
    """The completer parsed `ask --image` without `query`, so the flag was unknown there."""
    assert offered in _complete(workdir, line)


@pytest.mark.parametrize(
    ("line", "offered"),
    [
        ("agent6 config show --nosuch --desc", ["--descriptions"]),
        ("agent6 sessions show a b --js", ["--json"]),
    ],
)
def test_a_flag_after_an_unknown_argument_completes(
    workdir: pathlib.Path, line: str, offered: list[str]
) -> None:
    """The command that refuses the argument at Enter still offers its flags at Tab."""
    assert _complete(workdir, line) == offered


@pytest.mark.parametrize(
    ("line", "offered"),
    [
        ("agent6 plan sh", ["show"]),
        ("agent6 ask ", ["-h", "--help", "query"]),
        ("agent6 ask query --image sh", ["shots/"]),
    ],
)
def test_a_verb_and_an_explicit_verb_complete_as_typed(
    workdir: pathlib.Path, line: str, offered: list[str]
) -> None:
    """The implied verb stays out while the cursor is on the verb or the verb is typed."""
    assert _complete(workdir, line) == offered


@pytest.mark.parametrize(
    ("line", "offered"),
    [
        ("agent6 model sm", ["small"]),
        ("agent6 model small p/", ["p/smart"]),
        ("agent6 model brandnew p/", ["p/smart"]),
        ("agent6 run --parallel low:sm", ["low:small"]),
    ],
)
def test_an_added_role_completes_as_a_shell_asks(
    workdir: pathlib.Path, line: str, offered: list[str]
) -> None:
    """Each positional offers its own values: a role never shows where the route goes."""
    config = workdir / "config" / "agent6" / "config.toml"
    config.parent.mkdir(parents=True)
    config.write_text(
        '[providers.p]\nbackend = "openai"\nbase_url = "http://localhost:1/v1"\n'
        '[models.default]\nmodel = "p/smart"\n[models.small]\neffort = "low"\n'
    )
    assert _complete(workdir, line) == offered


@pytest.mark.parametrize(
    "point",
    ["9" * (sys.get_int_max_str_digits() + 1), "1234567", "\u00b2"],
    ids=["past the int digit limit", "past 6 digits", "a digit int does not read"],
)
def test_a_completion_point_that_is_not_a_short_number_offers_nothing(
    workdir: pathlib.Path, point: str
) -> None:
    """A `COMP_POINT` `int` refused ended a completion with "unexpected ValueError" on stderr."""
    out = workdir / "completions.txt"
    env = {
        **os.environ,
        "TMPDIR": str(workdir),
        "XDG_CONFIG_HOME": str(workdir / "config"),
        "XDG_STATE_HOME": str(workdir / "state"),
        "_ARGCOMPLETE": "1",
        "_ARGCOMPLETE_IFS": "\n",
        "_ARGCOMPLETE_STDOUT_FILENAME": str(out),
        "COMP_LINE": "agent6 ",
        "COMP_POINT": point,
    }
    done = subprocess.run(
        [str(_AGENT6)],
        check=False,
        cwd=workdir,
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert (done.returncode, done.stdout, done.stderr, out.exists()) == (1, "", "", False)

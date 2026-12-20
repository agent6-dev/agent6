# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""Checks for the project's type policy."""

from __future__ import annotations

import json
import pathlib
import shutil
import subprocess
import sys

_CONFIG = pathlib.Path(__file__).resolve().parents[2] / "pyproject.toml"

_PROBE = """\
from __future__ import annotations
import typing

def read(data: object) -> str:
    assert isinstance(data, list)
    first = data[0]
    print(first)
    first.strip()
    return first

def explicit(value: typing.Any) -> int:
    return value

def inferred(data: object):
    assert isinstance(data, list)
    return data[0]

class Box:
    _value = 1

print(Box._value)
missing = Box.missing
print(missing)
"""


def test_an_untyped_dependency_needs_a_local_exception(tmp_path: pathlib.Path) -> None:
    """An exception for the schema tests hid every untyped third-party import."""
    source = tmp_path / "consumer.py"
    source.write_text("import jsonschema\n", encoding="utf-8")

    result = subprocess.run(
        [sys.executable, "-m", "pyrefly", "check", "--config", _CONFIG, source],
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode == 1, result
    assert "[untyped-import]" in result.stdout


def test_pyrefly_checks_unknown_values_and_any_returns_by_path(tmp_path: pathlib.Path) -> None:
    """The CLI exception for protected access must not hide unknown values."""
    global_errors = {"missing-attribute", "unknown-from-error", "unknown-return-type"}
    source_errors = global_errors | {
        "no-any-return-explicit",
        "no-any-return-implicit",
        "unknown-argument-type",
        "unknown-attribute-access",
        "unknown-variable-type",
    }
    expected = {
        "bench/run.py": global_errors | {"protected-access"},
        "docs/generate.py": global_errors | {"protected-access"},
        "docs/screenshots/capture.py": global_errors | {"protected-access"},
        "src/agent6/probe.py": source_errors | {"protected-access"},
        "src/agent6/ui/cli/probe.py": source_errors,
        "tests/test_probe.py": global_errors,
    }
    shutil.copy(_CONFIG, tmp_path)
    for path in expected:
        module = tmp_path / path
        module.parent.mkdir(parents=True, exist_ok=True)
        module.write_text(_PROBE, encoding="utf-8")

    result = subprocess.run(
        [sys.executable, "-m", "pyrefly", "check", "--output-format", "json"],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode == 1, result
    actual: dict[str, set[str]] = {}
    for error in json.loads(result.stdout)["errors"]:
        assert error["severity"] == "error", error
        actual.setdefault(error["path"], set()).add(error["name"])
    assert actual == expected

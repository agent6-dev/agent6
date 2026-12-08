# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""No module reaches a PyYAML loader that constructs objects, or the C extension.

A skill's frontmatter may come from a cloned repository. `context/skills.py` reads it from
the pure-Python parser's events, which build nothing; `yaml.load` with the full or unsafe
loader can run code, and the C loaders bypass the parser that pass reads.
"""

from __future__ import annotations

import pathlib
import re

import pytest

import agent6

_PATTERN = re.compile(
    r"yaml\.(load|load_all|full_load|full_load_all|unsafe_load|unsafe_load_all)\("
    r"|yaml\.(Loader|FullLoader|UnsafeLoader)\b"
    r"|from yaml import .*\b(load|load_all|full_load|unsafe_load|Loader|FullLoader|UnsafeLoader)\b"
    r"|\bC(Base|Safe|Full|Unsafe)?Loader\b"
    r"|\bcyaml\b|\b_yaml\b"
)

# Each spelling that reaches a constructing loader or the C extension.
_FORBIDDEN_FORMS = (
    "yaml.load(text, Loader=yaml.SafeLoader)",
    "yaml.load_all(text, Loader=loader)",
    "yaml.full_load(text)",
    "yaml.unsafe_load(text)",
    "yaml.parse(text, Loader=yaml.Loader)",
    "yaml.compose(text, Loader=yaml.FullLoader)",
    "loader = yaml.UnsafeLoader(text)",
    "from yaml import Loader",
    "from yaml import full_load",
    "yaml.CLoader(text)",
    "yaml.CBaseLoader(text)",
    "yaml.CSafeLoader(text)",
    "from yaml import cyaml",
    "import _yaml",
)


@pytest.mark.parametrize("form", _FORBIDDEN_FORMS)
def test_the_pattern_matches_every_forbidden_spelling(form: str) -> None:
    assert _PATTERN.search(form)


def test_the_pattern_leaves_the_base_parser_alone() -> None:
    assert not _PATTERN.search("yaml.parse(block, Loader=yaml.BaseLoader)")


def test_no_module_spells_a_constructing_or_c_loader() -> None:
    src = pathlib.Path(agent6.__file__).resolve().parent
    found = {
        f"{path.relative_to(src).as_posix()}:{number}: {line.strip()}"
        for path in src.rglob("*.py")
        for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1)
        if _PATTERN.search(line)
    }
    assert not found, sorted(found)

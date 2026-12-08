# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""Tests for agent6.context.skills (SKILL.md discovery, frontmatter parsing, states)."""

from __future__ import annotations

import os
import pathlib
import sys

import pytest

from agent6.context import skills


def _write_skill(root: pathlib.Path, dirname: str, text: str) -> pathlib.Path:
    d = root / dirname
    d.mkdir(parents=True)
    (d / "SKILL.md").write_text(text, encoding="utf-8")
    return d


PLAIN = """---
name: tidy
description: Use when output should be terse.
---

Body text here.
"""

FOLDED = """---
name: caveman
description: >
  Ultra-compressed communication mode. Cuts output tokens
  while keeping full technical accuracy.
extra_key: ignored-value
---

Respond terse like smart caveman.
"""


class TestParseFrontmatter:
    def test_plain_fields(self) -> None:
        fields, warnings = skills.parse_frontmatter(PLAIN)
        assert fields["name"] == "tidy"
        assert fields["description"] == "Use when output should be terse."
        assert warnings == []

    def test_folded_description_joins_lines(self) -> None:
        fields, warnings = skills.parse_frontmatter(FOLDED)
        assert fields["name"] == "caveman"
        assert (
            fields["description"] == "Ultra-compressed communication mode. Cuts output tokens "
            "while keeping full technical accuracy."
        )
        # unknown keys are surfaced, not errors (ecosystem skills carry extras)
        assert fields["extra_key"] == "ignored-value"
        assert warnings == []

    def test_quoted_value(self) -> None:
        text = '---\nname: x\ndescription: "Use when, quoted."\n---\n'
        fields, _ = skills.parse_frontmatter(text)
        assert fields["description"] == "Use when, quoted."

    def test_literal_block(self) -> None:
        text = "---\nname: x\ndescription: |\n  line one\n  line two\n---\n"
        fields, _ = skills.parse_frontmatter(text)
        assert fields["description"] == "line one\nline two"

    def test_indented_separator_inside_literal_description_is_content(self) -> None:
        text = (
            "---\nname: x\ndescription: |\n"
            "  Use when prose contains a divider.\n  ---\n  Keep this line too.\n---\nbody\n"
        )
        fields, warnings = skills.parse_frontmatter(text)
        assert fields["description"] == (
            "Use when prose contains a divider.\n---\nKeep this line too."
        )
        assert warnings == []

    def test_missing_frontmatter_warns(self) -> None:
        fields, warnings = skills.parse_frontmatter("no frontmatter at all\n")
        assert fields == {}
        assert warnings

    def test_unclosed_frontmatter_warns(self) -> None:
        fields, warnings = skills.parse_frontmatter("---\nname: x\n")
        assert fields == {}
        assert warnings


class TestDiscoverSkills:
    def test_discovers_and_reads(self, tmp_path: pathlib.Path) -> None:
        _write_skill(tmp_path, "tidy", PLAIN)
        found, warnings = skills.discover_skills([tmp_path])
        assert warnings == ()
        assert [s.name for s in found] == ["tidy"]
        assert found[0].description == "Use when output should be terse."
        assert found[0].dir == tmp_path / "tidy"
        assert "Body text here." in found[0].text

    @pytest.mark.parametrize(
        ("dirname", "name"),
        [
            ("Upper", "Upper"),
            ("tail-", "tail-"),
            ("two--parts", "two--parts"),
            ("x" * 65, "x" * 65),
            ("wrong-dir-name", "tidy"),
        ],
        ids=["uppercase", "trailing-hyphen", "double-hyphen", "too-long", "mismatch"],
    )
    def test_name_rule_skips_with_one_warning(
        self, tmp_path: pathlib.Path, dirname: str, name: str
    ) -> None:
        path = _write_skill(tmp_path, dirname, PLAIN.replace("tidy", name)) / "SKILL.md"
        found, warnings = skills.discover_skills([tmp_path])
        assert found == ()
        assert len(warnings) == 1
        assert str(path) in warnings[0]
        assert repr(name) in warnings[0]
        assert skills.SKILL_NAME_RULE in warnings[0]

    def test_name_length_boundary(self, tmp_path: pathlib.Path) -> None:
        name = "x" * 64
        _write_skill(tmp_path, name, PLAIN.replace("tidy", name))
        _write_skill(tmp_path, name + "x", PLAIN.replace("tidy", name + "x"))
        found, warnings = skills.discover_skills([tmp_path])
        assert [s.name for s in found] == [name]
        assert len(warnings) == 1

    def test_missing_required_fields_skips_with_warning(self, tmp_path: pathlib.Path) -> None:
        _write_skill(tmp_path, "broken", "---\nname: broken\n---\nno description\n")
        found, warnings = skills.discover_skills([tmp_path])
        assert found == ()
        assert any("broken" in w for w in warnings)

    def test_invalid_name_skips(self, tmp_path: pathlib.Path) -> None:
        _write_skill(tmp_path, "bad", "---\nname: bad name!\ndescription: Use when.\n---\n")
        found, warnings = skills.discover_skills([tmp_path])
        assert found == ()
        assert any("bad name!" in w for w in warnings)

    def test_first_dir_wins_duplicate_names(self, tmp_path: pathlib.Path) -> None:
        a, b = tmp_path / "a", tmp_path / "b"
        _write_skill(a, "tidy", PLAIN)
        _write_skill(b, "tidy", PLAIN.replace("terse", "verbose"))
        found, warnings = skills.discover_skills([a, b])
        assert len(found) == 1
        assert "terse" in found[0].description  # from dir a
        assert any("duplicate" in w for w in warnings)

    def test_single_skill_dir_direct(self, tmp_path: pathlib.Path) -> None:
        # extra_dirs may point AT one skill dir (SKILL.md directly inside)
        d = _write_skill(tmp_path, "tidy", PLAIN)
        found, warnings = skills.discover_skills([d])
        assert [s.name for s in found] == ["tidy"]
        assert warnings == ()

    def test_dotfiles_and_plain_files_ignored(self, tmp_path: pathlib.Path) -> None:
        # A dotted dir holding a VALID SKILL.md is the case the dot rule exists
        # for: without it a .backup/ copy would be discovered and its
        # instructions injected into every run's system prompt. An empty
        # .hidden/ proves nothing (the SKILL.md check already excludes it).
        _write_skill(tmp_path, "tidy", PLAIN)
        (tmp_path / "tidy" / ".origin.toml").write_text("url='x'\n")
        (tmp_path / "README.md").write_text("not a skill\n")
        _write_skill(tmp_path, ".backup", PLAIN)
        found, warnings = skills.discover_skills([tmp_path])
        assert [s.name for s in found] == ["tidy"]
        assert warnings == ()  # skipped silently, not reported as broken

    def test_a_description_past_the_specification_limit_warns(self, tmp_path: pathlib.Path) -> None:
        """A description the index cuts loads with a warning that names both lengths."""
        _write_skill(tmp_path, "wordy", f"---\nname: wordy\ndescription: {'x' * 1025}\n---\n")
        _write_skill(tmp_path, "exact", f"---\nname: exact\ndescription: {'x' * 1024}\n---\n")
        found, warnings = skills.discover_skills([tmp_path])
        assert [s.name for s in found] == ["exact", "wordy"]
        assert len(warnings) == 1
        assert "wordy" in warnings[0] and "1025 characters" in warnings[0]
        assert "first 1024" in warnings[0]

    def test_missing_dir_is_fine(self, tmp_path: pathlib.Path) -> None:
        found, warnings = skills.discover_skills([tmp_path / "nope"])
        assert found == ()
        assert warnings == ()


class TestResolveStates:
    def _skills(self, tmp_path: pathlib.Path) -> tuple[skills.Skill, ...]:
        _write_skill(tmp_path, "a", PLAIN.replace("tidy", "a"))
        _write_skill(tmp_path, "b", PLAIN.replace("tidy", "b"))
        _write_skill(tmp_path, "c", PLAIN.replace("tidy", "c"))
        found, _ = skills.discover_skills([tmp_path])
        return found

    def test_default_all_enabled(self, tmp_path: pathlib.Path) -> None:
        r = skills.resolve_states(self._skills(tmp_path), {})
        assert [s.name for s in r.enabled] == ["a", "b", "c"]
        assert r.always == ()
        assert r.warnings == ()

    def test_disabled_dropped_always_promoted(self, tmp_path: pathlib.Path) -> None:
        r = skills.resolve_states(
            self._skills(tmp_path), {"a": "disabled", "b": "always", "c": "enabled"}
        )
        assert [s.name for s in r.enabled] == ["c"]
        assert [s.name for s in r.always] == ["b"]

    def test_unknown_name_warns(self, tmp_path: pathlib.Path) -> None:
        r = skills.resolve_states(self._skills(tmp_path), {"ghost": "disabled"})
        assert any("ghost" in w for w in r.warnings)


def test_unreadable_skill_dir_warns_instead_of_crashing_every_run(tmp_path: pathlib.Path) -> None:
    """An unlistable skills dir degrades to a warning instead of killing every run.

    A permission-denied `iterdir()` crashed discovery before a healthy sibling skill loaded.
    """
    if os.geteuid() == 0:
        pytest.skip("root lists through a 000 mode")
    base = tmp_path / "extra"
    base.mkdir()
    base.chmod(0o000)
    good = tmp_path / "healthy"
    good.mkdir()
    (good / "SKILL.md").write_text(
        "---\nname: healthy\ndescription: works\n---\nbody\n", encoding="utf-8"
    )
    try:
        found, warnings = skills.discover_skills([base, good])
    finally:
        base.chmod(0o700)
    assert [s.name for s in found] == ["healthy"]
    assert any("extra" in w for w in warnings)
    # A dir whose PARENT denies search fails one step earlier, at the stat
    # that decides whether it is a dir: the same class, and it sat one line
    # outside the guard (and `Path.is_dir()` hides it on Python 3.13+).
    outer = tmp_path / "outer"
    inner = outer / "myskill"
    inner.mkdir(parents=True)
    outer.chmod(0o000)
    try:
        found, warnings = skills.discover_skills([inner, good])
    finally:
        outer.chmod(0o700)
    assert [s.name for s in found] == ["healthy"]
    assert any("myskill" in w for w in warnings)


def test_unreadable_skill_warns_instead_of_crashing_every_run(tmp_path: pathlib.Path) -> None:
    """A SKILL.md with a non-UTF-8 byte or an unreadable file degrades to a warning.

    Discovery runs at startup, so every `agent6 run` died with a bare UnicodeDecodeError naming
    no file, between session.start and any session.stop.
    """
    bad = tmp_path / "broken"
    bad.mkdir()
    (bad / "SKILL.md").write_bytes(b"---\nname: broken\ndescription: caf\xe9\n---\nbody\n")
    good = tmp_path / "healthy"
    good.mkdir()
    (good / "SKILL.md").write_text(
        "---\nname: healthy\ndescription: works\n---\nbody\n", encoding="utf-8"
    )

    found, warnings = skills.discover_skills([tmp_path])
    assert [s.name for s in found] == ["healthy"]
    assert any("broken" in w for w in warnings)


@pytest.mark.skipif(sys.version_info < (3, 13), reason="3.12's Path.is_dir raises here itself")
def test_a_skill_dir_the_operator_cannot_search_warns_instead_of_vanishing(
    tmp_path: pathlib.Path,
) -> None:
    """A candidate with mode 0600 under an extra dir warns instead of vanishing silently.

    `Path.is_dir()` and `is_file()` report it absent from Python 3.13 on; the explicit stats
    raise into the same warning as an unlistable dir.
    """
    if os.geteuid() == 0:
        pytest.skip("root searches through a 0600 dir")
    base = tmp_path / "extra"
    inner = base / "myskill"
    inner.mkdir(parents=True)
    (inner / "SKILL.md").write_text(
        "---\nname: myskill\ndescription: x\n---\nbody\n", encoding="utf-8"
    )
    inner.chmod(0o600)
    try:
        found, warnings = skills.discover_skills([base])
    finally:
        inner.chmod(0o700)
    assert not found
    assert any("myskill" in w for w in warnings)


def test_a_skill_that_resolves_under_a_hidden_path_is_not_loaded(tmp_path: pathlib.Path) -> None:
    """A skill linked under a hidden path put its name, description and text in the prompt.

    `use_skill` refused the read, but discovery had already read the file for the index and
    for an `always` skill's injected text. A linked skill elsewhere still loads.
    """
    hidden, store, installed = tmp_path / "hidden", tmp_path / "dotfiles", tmp_path / "skills"
    secret = _write_skill(hidden, "vault", PLAIN.replace("name: tidy", "name: vault"))
    plain = _write_skill(hidden, "linked", PLAIN.replace("name: tidy", "name: linked"))
    kept = _write_skill(store, "tidy", PLAIN)
    installed.mkdir()
    (installed / "vault").symlink_to(secret)  # the skill directory is a link
    (installed / "linked").mkdir()
    (installed / "linked" / "SKILL.md").symlink_to(plain / "SKILL.md")  # the file is a link
    (installed / "tidy").symlink_to(kept)

    resolved = skills.operator_skills(True, (), {"vault": "always"}, installed, hidden=(hidden,))

    assert [s.name for s in resolved.enabled] == ["tidy"]
    assert resolved.always == ()
    blocked = [w for w in resolved.warnings if "hidden from runs" in w]
    assert len(blocked) == 2 and all(str(hidden) in w for w in blocked), resolved.warnings
    # With nothing hidden the same three load, so the filter is the only reason they went.
    assert len(skills.operator_skills(True, (), {}, installed).enabled) == 3

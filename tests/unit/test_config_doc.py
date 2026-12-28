# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""Staleness pin for the generated config page.

``docs/config.md`` is rendered from ``docs/config_template.md`` plus the config model by
``docs/gen_config.py``; this re-renders it in memory and asserts the committed file matches. The fix
is never to edit the page: run ``uv run python docs/gen_config.py``.
"""

from __future__ import annotations

import importlib.util
import pathlib
import re
import sys
import types

import pydantic
import pytest

from agent6.config import layer, model

_ROOT = pathlib.Path(__file__).resolve().parents[2]


def _load_generator() -> types.ModuleType:
    spec = importlib.util.spec_from_file_location("gen_config", _ROOT / "docs" / "gen_config.py")
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def test_config_page_is_not_stale() -> None:
    gen = _load_generator()
    template = (_ROOT / "docs" / "config_template.md").read_text(encoding="utf-8")
    generated: str = gen.render(template)
    committed = (_ROOT / "docs" / "config.md").read_text(encoding="utf-8")
    assert generated == committed, (
        "docs/config.md is stale; regenerate it with: uv run python docs/gen_config.py"
    )


def test_config_template_lists_tables_by_name() -> None:
    """Only the table sections sort by name, between the introduction and the reference."""
    template = (_ROOT / "docs" / "config_template.md").read_text(encoding="utf-8")
    headings = re.findall(r"^## (.+)$", template, re.MULTILINE)
    assert headings[:2] == ["Rules", "Where config lives"]
    assert headings[-1] == "Environment variables"
    tables = []
    for heading in headings[2:-1]:
        match = re.match(r"`\[(\w+)", heading)
        assert match, heading
        tables.append(match[1])
    assert tables == sorted(model.Config.model_fields)


def _sections(page: str) -> dict[str, str]:
    """Return the rendered page's sections by heading, each up to the next heading of any level."""
    parts = re.split(r"(?m)^(?=#+ )", page)
    return {part.splitlines()[0]: part for part in parts if part.startswith("#")}


def _summary_lines(section: str) -> list[str]:
    """Return a section's prose lines: no heading, table row, list item or fenced example.

    A line that ends in a colon directly above a fenced example belongs to the example.
    """
    lines: list[str] = []
    fenced = False
    above_is_prose = False
    for line in section.splitlines()[1:]:
        if line.startswith("```"):
            fenced = not fenced
            if fenced and above_is_prose and lines[-1].endswith(":"):
                lines.pop()
            above_is_prose = False
        elif not fenced and line.strip():
            above_is_prose = not line.startswith(("|", "- ", "  "))
            if above_is_prose:
                lines.append(line)
    return lines


def _row(section: str, key: str) -> str:
    (row,) = [line for line in section.splitlines() if line.startswith(f"| `{key}` |")]
    return row


def test_each_section_has_at_most_one_summary_line() -> None:
    """The introduction and each table section carry one line of prose at most.

    `[models.<role>]` had three, and `[review]` one on each side of its first table.
    """
    sections = _sections((_ROOT / "docs" / "config.md").read_text(encoding="utf-8"))
    reference = {"## Rules", "## Where config lives"}
    extra = {
        heading: lines
        for heading, section in sections.items()
        if heading not in reference and len(lines := _summary_lines(section)) > 1
    }
    assert not extra


def test_a_summary_line_counts_no_table_row_list_item_or_example() -> None:
    section = (
        "## `[x]`\n\nOne line.\n\n| Field | Default | Meaning |\n|---|---|---|\n"
        "| `a` | `1` | A. |\n\n- an item\n  and its second line\n\n"
        "An example:\n\n```toml\na = 2\n```\n\nA second line.\n"
    )
    assert _summary_lines(section) == ["One line.", "A second line."]


def test_the_facts_of_the_cut_summary_lines_are_in_their_rows() -> None:
    """Each key's row holds what its section's extra summary lines said about it."""
    sections = _sections((_ROOT / "docs" / "config.md").read_text(encoding="utf-8"))
    assert _summary_lines(sections["# Configuration"]) == [
        "The [security model](security.md) covers what `[sandbox]` and `[git]` enforce."
    ]
    roles = sections["## `[models.<role>]`"]
    assert _summary_lines(roles) == []
    assert "required route for every model call" in _row(roles, "default")
    added = _row(roles, "<name>")
    for fact in (
        "`--model`",
        "`agent6 model <name> PROVIDER/MODEL` adds one",
        "starts with an ASCII letter, then holds only ASCII letters, digits, `-` and `_`",
        "is not `all`",
        "unset fields take `models.default`",
    ):
        assert fact in added
    assert "ASCII" not in _row(roles, "model")
    notify = sections["## `[notify]` (optional)"]
    assert _summary_lines(notify) == [
        "The hook runs on the host with the notification's `AGENT6_*` variables,"
        " not your whole environment:"
        " [Notify hook environment](formats.md#notify-hook-environment)."
    ]
    hook = _row(notify, "on_event")
    for fact in ("argv, no shell", "every notification", "empty: no hook"):
        assert fact in hook
    templates = sections["### Provider templates"]
    assert _summary_lines(templates) == [
        "`agent6 connect <name>` copies the template's settings into `[providers.<name>]`."
    ]
    url = _row(sections["## `[providers.<name>]`"], "<name>.base_url")
    assert "`agent6 connect` asks for it if the template's URL contains a placeholder" in url
    review = sections["## `[review]`"]
    assert _summary_lines(review) == [
        "A reviewer blocks when it reports a new grounded `block` finding."
    ]
    roster = _row(review, "reviewers")
    for fact in ("in order", "`focus`", "optional `model` and `effort`", "one `security` reviewer"):
        assert fact in roster
    assert "open blocks prevent a merge unless this is `none`" in _row(review, "block_on")
    for key in ("focus", "model", "effort"):
        assert _row(review, key)


@pytest.mark.parametrize("key", ["sandbox.isolation", "git.control", "review.block_on"])
def test_choices_render_as_a_list_below_the_description(key: str) -> None:
    """The generated page keeps each short meaning in its own list item."""
    from agent6.viewmodel import config_view

    schema = config_view.field_schema(model.Config, key.split("."))
    assert schema is not None
    description = _load_generator().leaves()[key][1]
    assert description.startswith(schema.description + "<ul>")
    for value in schema.choices or ():
        assert f"<li><code>{value}</code>: {schema.choice_meanings[value]}</li>" in description
    assert description.endswith("</ul>")


def test_every_leaf_has_a_description() -> None:
    """Every leaf has a description; an empty Meaning cell looks complete and says nothing."""
    gen = _load_generator()
    undescribed = sorted(path for path, (_, desc) in gen.leaves().items() if not desc.strip())
    assert not undescribed, f"config leaves with no Field(description=...): {undescribed}"


def test_every_leaf_reaches_the_page() -> None:
    """Every config leaf appears as a row in the rendered page.

    The staleness pin re-renders the same template, so a `<!-- config-table: ... -->` marker that
    stops matching loses the same rows on both sides.
    """
    gen = _load_generator()
    page = (_ROOT / "docs" / "config.md").read_text(encoding="utf-8")

    def documented(path: str) -> bool:
        parts = path.split(".")
        return any(f"`{'.'.join(parts[i:])}`" in page for i in range(len(parts)))

    missing = sorted(path for path in gen.leaves() if not documented(path))
    assert not missing, f"config leaves with no row on the page: {missing}"


@pytest.mark.parametrize(
    ("path", "section", "phrase"),
    [
        (
            "mcp.tool_search_threshold",
            "mcp",
            "0 turns search off; Claude Code always gets the full list",
        ),
        (
            "mcp.servers.<name>.tools",
            "mcp.servers.<name>",
            '"all" for every usable tool or [] for none',
        ),
        ("providers", "providers", "provider endpoints by name"),
        (
            "providers.<name>.extra_headers",
            "providers.<name>",
            "the config file is not `0600`, so no secrets",
        ),
        (
            "providers.<name>.oauth",
            "providers.<name>",
            'needs `auth_style = "bearer"` and refuses `api_key_env` and `token_command`',
        ),
        ("models.worker", "models", "machine agent states"),
    ],
)
def test_model_fields_keep_their_own_descriptions(path: str, section: str, phrase: str) -> None:
    """Walking model fields must not discard the containing field's constraints."""
    gen = _load_generator()
    rows = gen.leaves()
    assert path in rows
    assert phrase in rows[path][1]
    assert phrase in gen.render(f"<!-- config-table: {section} -->")
    page = gen.render((_ROOT / "docs/config_template.md").read_text(encoding="utf-8"))
    assert phrase in page


def test_model_field_defaults_render_as_json(monkeypatch: pytest.MonkeyPatch) -> None:
    """A described model with a default factory has a serializable table default."""

    class Section(pydantic.BaseModel):
        count: int = pydantic.Field(default=3, description="The count.")

    class Config(pydantic.BaseModel):
        section: Section = pydantic.Field(default_factory=Section, description="The section.")

    gen = _load_generator()
    monkeypatch.setattr(gen.config_model, "Config", Config)
    assert gen.leaves() == {
        "section": ('`{"count": 3}`', "The section."),
        "section.count": ("`3`", "The count."),
    }


def test_layer_table_names_the_config_file_layer_as_config_show_does(
    tmp_path: pathlib.Path,
) -> None:
    """The layer table names the `--config FILE` layer as `config show` and `config get` print it.

    The page called it `explicit`, a name no surface prints.
    """
    explicit = tmp_path / "x.toml"
    explicit.write_text('[sandbox]\nnetwork = "session"\n', encoding="utf-8")
    printed = layer.load_effective(tmp_path, (explicit,)).sources["sandbox.network"]
    assert str(explicit) in printed, "the source column must name the file"
    page = (_ROOT / "docs" / "config.md").read_text(encoding="utf-8")
    rows = [line.split("|") for line in page.splitlines() if line.startswith("|")]
    assert [row[1].strip() for row in rows if row[2].strip() == "`--config FILE`"] == [
        printed.replace(str(explicit), "FILE")
    ]

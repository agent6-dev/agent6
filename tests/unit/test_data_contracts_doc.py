# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""Staleness pin for the generated data-contracts page.

`docs/data-contracts.md` is derived from the contract modules' docstrings by
`docs/gen_contracts.py`; this regenerates it in memory and asserts the committed file matches. The
fix is never to edit the page: run `uv run python docs/gen_contracts.py`.
"""

from __future__ import annotations

import importlib.util
import pathlib
import re
import sys
import types
from collections.abc import Iterator

import pytest

_ROOT = pathlib.Path(__file__).resolve().parents[2]


@pytest.fixture(scope="module")
def generator() -> Iterator[types.ModuleType]:
    """Load the generator once: importing it scans every source and test module."""
    spec = importlib.util.spec_from_file_location(
        "gen_contracts", _ROOT / "docs" / "gen_contracts.py"
    )
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    # Registered before exec so the module's stringized dataclass annotations resolve.
    with pytest.MonkeyPatch.context() as patch:
        patch.setitem(sys.modules, spec.name, module)
        spec.loader.exec_module(module)
        yield module


@pytest.fixture(scope="module")
def page(generator: types.ModuleType) -> str:
    return generator.build_markdown()


def test_data_contracts_page_is_not_stale(page: str) -> None:
    committed = (_ROOT / "docs" / "data-contracts.md").read_text(encoding="utf-8")
    assert page == committed, (
        "docs/data-contracts.md is stale; regenerate it with: uv run python docs/gen_contracts.py"
    )


def test_every_contract_has_one_support_level(generator: types.ModuleType, page: str) -> None:
    """Every contract card is classified once in the support policy."""
    assert "## Support levels\n\n" in page
    support = page.split("## Support levels\n\n", 1)[1].split("\n## ", 1)[0]
    assert re.findall(r"^- \*\*([^*]+):\*\*", support, re.MULTILINE) == [
        "Public",
        "Durable but private",
        "Disposable",
    ]
    classified = re.findall(r"\[([^]]+)\]\(#[^)]+\)", support)
    assert sorted(classified) == sorted(contract.title for contract in generator.CONTRACTS)


def test_cards_that_link_to_formats_hold_no_field_table(page: str) -> None:
    """A card whose fields Formats lists links to them instead of copying their table."""
    linked_cards = [card for card in page.split("\n## ") if "\nSerialized fields: " in card]
    assert len(linked_cards) >= 7
    assert all("| Field | Type | Default |" not in card for card in linked_cards)


def test_every_table_row_has_as_many_cells_as_its_header(page: str) -> None:
    """GitHub ends a cell at a bar, inside a code span too: `str | None` read as two cells."""
    tables = re.findall(r"^\|.*(?:\n\|.*)*", page, re.MULTILINE)
    assert tables
    for table in tables:
        header, *rows = [len(re.findall(r"(?<!\\)\|", line)) for line in table.splitlines()]
        assert rows and all(row == header for row in rows), table


def test_the_html_cards_link_their_fields_without_calling_them_public(
    generator: types.ModuleType,
) -> None:
    """An HTML card linked its fields as a "Public format", that of a private record too."""
    page: str = generator.build_html()
    assert "Public format" not in page
    link = "https://agent6.dev/formats/#agent6-ps-json-row"
    assert f'<p>Serialized fields: <a href="{link}">Formats</a></p>' in page


def test_function_only_module_has_no_class_kind(generator: types.ModuleType) -> None:
    """A function-only wire builder must not be described as a plain class."""
    facts = generator._module_facts("agent6.viewmodel.session.view")
    assert not facts.class_fields
    assert "session_state_as_dict" in facts.class_docs
    assert generator._kind(facts, "session_state_as_dict") == ""


def test_function_only_card_has_no_kind_separator(page: str) -> None:
    """A function-only card's module link has no empty kind or trailing whitespace."""
    link = next(
        line for line in page.splitlines() if line.startswith("[`agent6.viewmodel.session.view`]")
    )
    assert link == (
        "[`agent6.viewmodel.session.view`](https://github.com/agent6-dev/agent6/"
        "blob/master/src/agent6/viewmodel/session/view.py)"
    )
    assert all(line == line.rstrip() for line in page.splitlines())

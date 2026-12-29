# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""The wheel bundles every doc the agent6_docs tool advertises.

The force-include list is the one source of what ships, so it is held to the advertised surface.
"""

from __future__ import annotations

import json
import pathlib
import re
import tomllib

import pytest

from agent6.tools import docs_bundle, schema

_ROOT = pathlib.Path(__file__).resolve().parents[2]


def _bundled() -> dict[str, str]:
    data = tomllib.loads((_ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    return data["tool"]["hatch"]["build"]["targets"]["wheel"]["force-include"]


def _sdist_entries() -> list[str]:
    data = tomllib.loads((_ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    carried = data["tool"]["hatch"]["build"]["targets"]["sdist"]["include"]
    return [entry.removeprefix("/") for entry in carried]


def test_every_bundled_doc_source_exists() -> None:
    for src, dest in _bundled().items():
        assert (_ROOT / src).is_file(), f"{src} is force-included but missing"
        assert dest.startswith("agent6/_docs/"), f"{src} bundles outside _docs: {dest}"


def test_every_bundled_doc_line_fits_a_page() -> None:
    """A start_line cannot recover the tail of a single oversized line."""
    for src in _bundled():
        text = (_ROOT / src).read_text(encoding="utf-8")
        for number, line in enumerate(text.splitlines(keepends=True), 1):
            size = len(json.dumps(line, ensure_ascii=False).encode()) - 2
            assert size <= schema.DOCS_PAGE_BYTES, f"{src}:{number}: {size} JSON-escaped bytes"


def test_the_sdist_carries_every_file_the_wheel_force_includes() -> None:
    """A wheel built from the sdist alone finds each force-included source there.

    Building both from the checkout never sees a file the sdist lacks: the wheel build from
    the sdist fails with "Forced include not found".
    """
    root_entries = _sdist_entries()
    missing = [
        src
        for src in _bundled()
        if not any(
            src == entry or src.startswith(entry.rstrip("/") + "/") for entry in root_entries
        )
    ]
    assert not missing, f"force-included in the wheel but absent from the sdist: {missing}"


def test_the_sdist_carries_no_development_file() -> None:
    """The sdist listed AGENTS.md after the wheel had stopped carrying it."""
    assert not {"AGENTS.md", "DECISIONS.md", "tach.toml"} & set(_sdist_entries())


def test_the_wheel_maps_neither_development_page() -> None:
    bundled = _bundled()
    names = {pathlib.Path(path).name for path in (*bundled, *bundled.values())}
    assert not names & {"AGENTS.md", "DECISIONS.md"}


@pytest.mark.parametrize("name", ["AGENTS", "DECISIONS"])
def test_checkout_does_not_serve_development_pages(name: str) -> None:
    """The checkout has both files at its root, where the reader looks for README.md."""
    assert (_ROOT / f"{name}.md").is_file()
    assert name not in docs_bundle.list_agent6_docs()
    assert docs_bundle.read_agent6_doc(name) is None
    assert docs_bundle.read_agent6_doc(f"{name}.md") is None


def test_the_advertised_docs_are_bundled() -> None:
    """Every doc name the tool description offers as an example ships."""
    names = {pathlib.Path(dest).stem for dest in _bundled().values()}
    import re

    advertised = set(re.findall(r"[A-Z][A-Z-]+", schema.Agent6DocsInput.TOOL_DESCRIPTION))
    advertised -= {"OWN", "USE", "CLI"}  # emphasis and prose, not doc names
    missing = advertised - names
    assert not missing, f"description advertises unbundled docs: {sorted(missing)}"
    assert {"USAGE", "STATE-MACHINES", "ACP", "INSTALLATION", "WEB"} <= names


def test_the_reader_serves_every_bundled_doc() -> None:
    """The reader's name list covers every bundled doc."""
    bundled = {pathlib.Path(dest).name for dest in _bundled().values()}
    assert bundled == set(docs_bundle.AGENT6_DOC_FILES), (
        "bundle and reader disagree: only bundled"
        f" {sorted(bundled - set(docs_bundle.AGENT6_DOC_FILES))}, "
        f"only in the reader {sorted(set(docs_bundle.AGENT6_DOC_FILES) - bundled)}"
    )


def test_every_operator_facing_nav_page_is_servable() -> None:
    """Every page in mkdocs.yml's nav is a name the reader serves.

    index.md (the home page) is not a name the reader carries.
    """
    mkdocs = (_ROOT / "mkdocs.yml").read_text(encoding="utf-8")
    nav_pages = re.findall(r"^\s*-\s+.+:\s*(\S+\.md)\s*$", mkdocs, re.M)
    assert nav_pages
    assert "glossary.md" not in nav_pages
    for page in {p for p in nav_pages if p != "index.md"}:
        assert docs_bundle.read_agent6_doc(pathlib.Path(page).stem.upper()) is not None, (
            f"{page} is not servable"
        )

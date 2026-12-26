# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""The generated architecture diagrams stay parseable by mermaid.

Node ids are data (package, method and tool names), and mermaid reserves bare words like `graph`,
`call` and `end` in a flowchart body, so every emitted id is prefixed and the raw name rides only
inside a quoted label.
"""

from __future__ import annotations

import importlib.util
import pathlib
import re
import subprocess
import sys
import tempfile
import types
from typing import Any

import pytest

_ROOT = pathlib.Path(__file__).resolve().parents[2]

# Words mermaid's flowchart lexer claims anywhere; a node id equal to one kills the diagram.
_MERMAID_KEYWORDS = {
    "call",
    "class",
    "classDef",
    "click",
    "direction",
    "end",
    "flowchart",
    "graph",
    "linkStyle",
    "style",
    "subgraph",
}


def _load_generator() -> types.ModuleType:
    spec = importlib.util.spec_from_file_location(
        "gen_diagrams", _ROOT / "docs" / "gen_diagrams.py"
    )
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _ids_in(diagram: str) -> set[str]:
    """Every token in node-id position, with labels stripped first in every shape mermaid has."""
    ids: set[str] = set()
    for line in diagram.splitlines()[1:]:
        stripped = line.strip()
        if stripped in ("end",) or stripped.startswith("subgraph "):
            continue
        bare = re.sub(r'"[^"]*"', "", stripped)
        bare = re.sub(r"\|[^|]*\|", "", bare)
        bare = re.sub(r"\[[^\]]*\]", "", bare)
        bare = re.sub(r"\{[^}]*\}", "", bare)
        for token in re.findall(r"[A-Za-z_]\w*", bare):
            ids.add(token)
    return ids


def test_no_emitted_node_id_is_a_mermaid_keyword() -> None:
    """Rendered over the real tree, every diagram's ids stay off the keyword list."""
    gen = _load_generator()
    page = gen.render((_ROOT / "docs" / "architecture_template.md").read_text(encoding="utf-8"))
    blocks = re.findall(r"```mermaid\n(.*?)```", page, re.S)
    assert blocks, "no diagrams rendered"
    for block in blocks:
        clashes = _ids_in(block) & _MERMAID_KEYWORDS
        assert not clashes, f"bare mermaid keyword(s) emitted as node ids: {sorted(clashes)}"


def test_a_tier_member_named_like_a_keyword_is_safe(tmp_path: pathlib.Path) -> None:
    """The callgraph extractor survives a source function named `end` or `call`."""
    gen = _load_generator()
    src = tmp_path / "mod.py"
    src.write_text(
        "def call() -> None:\n    end()\n\ndef end() -> None:\n    pass\n",
        encoding="utf-8",
    )
    # An absolute path: `_ROOT / abs` resolves to abs, so the extractor reads the fixture.
    diagram = gen._tier_callgraph(str(src), ("call", "end"))
    clashes = _ids_in(diagram) & _MERMAID_KEYWORDS
    assert not clashes, f"bare mermaid keyword(s) emitted as node ids: {sorted(clashes)}"
    assert '["call"]' in diagram and '["end"]' in diagram


def test_run_lifecycle_includes_the_loop_and_finally_stash_cleanup() -> None:
    """The lifecycle must show the loop hand-off and the cleanup run from finally."""
    gen = _load_generator()
    diagram = gen._run_lifecycle_mermaid()
    stages = re.findall(r'^    n_\w+\["([^"]+)"\]$', diagram, re.M)
    assert "end_auto_stash" in stages
    assert stages.index("build_session_tools") < stages.index("wf.resume")
    assert stages.index("wf.resume") < stages.index("wf.run")
    assert stages.index("wf.run") < stages.index("finalize_auto_merge")
    assert stages[-1] == "end_auto_stash"


def test_lifecycle_refuses_an_unmatched_tier_member(monkeypatch: pytest.MonkeyPatch) -> None:
    """A stale tier name must fail generation rather than silently omit a stage."""
    gen = _load_generator()
    monkeypatch.setattr(gen, "_RUN_LIFECYCLE_TIER", (*gen._RUN_LIFECYCLE_TIER, "missing_stage"))
    with pytest.raises(SystemExit, match=r"run-lifecycle tier matched no calls:.*missing_stage"):
        gen._run_lifecycle_mermaid()


def test_qualified_loop_calls_do_not_match_another_objects_run(tmp_path: pathlib.Path) -> None:
    gen = _load_generator()
    source = tmp_path / "calls.py"
    source.write_text(
        "def execute():\n    other.run()\n    wf.resume()\n    wf.run()\n    wf.run()\n",
        encoding="utf-8",
    )
    assert gen._calls_in_order(str(source), "execute", ("wf.run", "wf.resume")) == [
        "wf.resume",
        "wf.run",
    ]


def test_a_stage_stands_for_its_calls_and_a_context_manager_comes_where_its_block_ends(
    tmp_path: pathlib.Path,
) -> None:
    """The lifecycle calls its stages, and its teardown is a context manager's exit.

    Reading only the lifecycle's own body drew no stage, and reading a `with` item where it
    is written drew the teardown first.
    """
    gen = _load_generator()
    source = tmp_path / "stages.py"
    source.write_text(
        "def lifecycle():\n"
        "    with hold():\n"
        "        opened = stage(check())\n"
        "        drive()\n"
        "\n"
        "def stage(checked):\n"
        "    claim()\n"
        "    def later():\n"
        "        never()\n"
        "    return later\n"
        "\n"
        "def hold():\n"
        "    release()\n",
        encoding="utf-8",
    )
    tier = ("check", "claim", "drive", "never", "release")
    assert gen._calls_in_order(str(source), "lifecycle", tier) == [
        "check",
        "claim",
        "drive",
        "release",
    ]


def test_the_generator_never_spawns_uv() -> None:
    """The layering diagram invokes tach from the running interpreter's environment, never `uv`.

    `uv run` re-syncs the project, which swaps a wheel-installed agent6 for the checkout mid-suite.
    """
    src = (_ROOT / "docs" / "gen_diagrams.py").read_text(encoding="utf-8")
    assert '"uv"' not in src and "'uv'" not in src


def test_the_generated_tool_list_names_tools_a_model_can_call() -> None:
    """Every tool name the page lists resolves through the schema's TOOL_NAME constants."""
    from agent6.tools import schema

    gen = _load_generator()
    listed = re.findall(r"`([a-z0-9_]+)`", gen._tool_names())
    real = {
        obj.TOOL_NAME
        for obj in vars(schema).values()
        if isinstance(obj, type) and getattr(obj, "TOOL_NAME", "")
    }
    assert listed, "no tools listed"
    assert not set(listed) - real, sorted(set(listed) - real)
    assert "run_verify_command" in listed


def test_the_package_list_names_every_package() -> None:
    """Every package under `src/agent6` is listed, the root first and the layers before the rest."""
    gen = _load_generator()
    src = _ROOT / "src" / "agent6"
    listed = re.findall(r"^- \*\*\[`([\w/]+)`\]", gen._packages(), re.M)
    packages = [init.parent.relative_to(src).as_posix() for init in src.rglob("__init__.py")]
    assert sorted(listed) == sorted("agent6" if name == "." else name for name in packages)
    assert listed[:2] == ["agent6", "ui"]


@pytest.mark.parametrize(
    ("source", "refusal"),
    [
        ("from __future__ import annotations\n", "agent6/__init__.py has no docstring"),
        ('"""Own a thing."""\n', "does not end with `Main modules:`"),
        ('"""Own a thing.\n\nMain modules: `gone`.\n"""\n', "names no such module: gone"),
    ],
)
def test_a_package_docstring_the_page_cannot_list_stops_generation(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, source: str, refusal: str
) -> None:
    """A package with no docstring, or one that names a module it lacks, fails the page."""
    gen = _load_generator()
    package = tmp_path / "agent6"
    package.mkdir()
    (package / "__init__.py").write_text(source, encoding="utf-8")
    monkeypatch.setattr(gen, "_SRC", package)
    with pytest.raises(SystemExit, match=re.escape(refusal)):
        gen._packages()


def test_a_package_prints_its_summary_and_its_main_modules(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The page listed every sentence of each package docstring, a wrapped one joined."""
    gen = _load_generator()
    package = tmp_path / "agent6"
    package.mkdir()
    (package / "loop.py").touch()
    (package / "__init__.py").write_text(
        '"""Own a thing\nand no other.\n\nIt imports one layer.\nMain modules: `loop`.\n"""\n',
        encoding="utf-8",
    )
    monkeypatch.setattr(gen, "_SRC", package)
    assert gen._packages().splitlines() == [
        f"- **[`agent6`]({gen._TREE_URL})**: Own a thing and no other.",
        "    - Main modules: `loop`.",
    ]


def test_every_asset_the_site_config_references_exists() -> None:
    """Deleting a docs asset leaves no dangling `extra_css` or `extra_javascript` entry."""
    config = (_ROOT / "mkdocs.yml").read_text(encoding="utf-8")
    refs = re.findall(r"^\s*-\s+(assets/\S+)$", config, re.M)
    assert refs, "no asset references found in the site config"
    assert not [r for r in refs if not (_ROOT / "docs" / r).is_file()]


def test_architecture_page_is_not_stale() -> None:
    """`docs/architecture.md` is rendered from the template plus the current source, committed.

    A changed package docstring makes it stale. Regenerate with `uv run python
    docs/gen_diagrams.py`.
    """
    gen = _load_generator()
    template = (_ROOT / "docs" / "architecture_template.md").read_text(encoding="utf-8")
    committed = (_ROOT / "docs" / "architecture.md").read_text(encoding="utf-8")
    assert gen.render(template) == committed


def test_tach_graph_uses_a_regular_output_file(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Tach writes a regular file under the chosen temp root; /dev/stdout fails under `full`."""
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
    gen = _load_generator()
    run = subprocess.run

    def regular_output(argv: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        output = pathlib.Path(argv[argv.index("-o") + 1])
        assert output.is_relative_to(tmp_path)
        result = run(argv, **kwargs)
        assert output.is_file(follow_symlinks=False)
        return result

    monkeypatch.setattr(subprocess, "run", regular_output)
    assert "-->" in gen._tach_graph()

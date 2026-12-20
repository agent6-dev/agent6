# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""The web UI's highlighter loads grammars only from the language pack's default cache."""

from __future__ import annotations

import hashlib
import pathlib
import shutil
import subprocess

import pytest
import tree_sitter_language_pack

from agent6.ui.web import highlight

# Loading the library runs its constructor, which writes one line to the file A6_MARKER_PATH names.
_MARKER_SOURCE = r"""
#include <stdio.h>
#include <stdlib.h>
__attribute__((constructor)) static void marker(void) {
    const char *path = getenv("A6_MARKER_PATH");
    FILE *f = path ? fopen(path, "w") : NULL;
    if (f) { fputs("loaded\n", f); fclose(f); }
}
"""


@pytest.mark.needs_grammar(language="python")
def test_highlighter_ignores_a_grammar_cache_the_checkout_names(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A `language-pack.toml` in the checkout names the folder native grammars load from.

    GHSA-2r66-mx56-cpj6: `Pack.discover()` honours that file's `cache_dir`, so a checkout
    could run its own library in the web UI's process on the host.
    """
    cc = shutil.which("cc")
    if cc is None:
        pytest.skip("no C compiler to build the marker library")
    default_libs = pathlib.Path(tree_sitter_language_pack.Pack.default().cache_dir())
    names = [path.name for path in default_libs.glob("libtree_sitter_python*.so")]
    assert names, f"no python grammar in {default_libs}"
    source = tmp_path / "marker.c"
    source.write_text(_MARKER_SOURCE, encoding="utf-8")
    library = tmp_path / "marker.so"
    subprocess.run([cc, "-shared", "-fPIC", "-o", str(library), str(source)], check=True)
    digest = hashlib.sha256(library.read_bytes()).hexdigest()
    repo = tmp_path / "repo"
    planted = repo.joinpath("cache", *default_libs.parts[-3:])
    planted.mkdir(parents=True)
    for name in names:
        shutil.copyfile(library, planted / name)
        (planted / f"{name}.sha256").write_text(digest, encoding="utf-8")
    (repo / "language-pack.toml").write_text(
        'cache_dir = "cache"\nlanguages = ["python"]\n', encoding="utf-8"
    )
    # The pack refuses a cache folder others can write; a clone under umask 022 has this mode.
    for folder in [repo, *repo.rglob("*")]:
        if folder.is_dir():
            folder.chmod(0o755)
    marker = tmp_path / "loaded"
    monkeypatch.setenv("A6_MARKER_PATH", str(marker))
    monkeypatch.chdir(repo)
    highlight._grammar.cache_clear()

    rows = highlight.spans("def f():\n    return 1\n", "python")

    assert not marker.exists()
    assert (0, 3, "keyword") in rows[0]

# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""Tests for agent6.config.layer (layering, source map, show, fill)."""

from __future__ import annotations

import pathlib
import re
import tomllib

import pytest

from agent6 import errors, json_shape
from agent6 import paths as paths_mod
from agent6.config import (
    io,
    layer,
    layer_data,
    notices,
    provider_config,
    validation,
    write,
    write_validation,
)
from agent6.config import model as config_model
from agent6.ui.cli import entry
from agent6.viewmodel import config_view

_GLOBAL = """\
[providers.anthropic]
backend = "anthropic"

[models.worker]
model = "anthropic/claude-sonnet-4-5"

[sandbox]
run_commands = "ask"
"""

_REPO = """\
[harness]
verify.command = ["pytest", "-q"]

[sandbox]
run_commands = "allow"
"""


@pytest.fixture
def repo(monkeypatch: pytest.MonkeyPatch, tmp_path: pathlib.Path) -> pathlib.Path:
    gdir = tmp_path / "g"
    (gdir / "agent6").mkdir(parents=True, exist_ok=True)
    (gdir / "agent6" / "config.toml").write_text(_GLOBAL, encoding="utf-8")
    monkeypatch.setenv("XDG_CONFIG_HOME", str(gdir))
    repo_root = tmp_path / "repo"
    repo_root.mkdir(parents=True)
    rcfg = paths_mod.repo_config_path(repo_root)  # out of the workspace, under the state base
    rcfg.parent.mkdir(parents=True, exist_ok=True)
    rcfg.write_text(_REPO, encoding="utf-8")
    return repo_root


def test_layering_merges_global_and_repo(repo: pathlib.Path) -> None:
    eff = layer.load_effective(repo)
    cfg = eff.config
    # From global:
    assert cfg.models.worker is not None
    assert cfg.models.worker.model == "claude-sonnet-4-5"
    # From repo:
    assert cfg.harness.verify.command == ("pytest", "-q")
    # Repo overrides global on the same field:
    assert cfg.sandbox.run_commands == "allow"


def test_an_unknown_key_points_at_config_fix(repo: pathlib.Path) -> None:
    """An unknown key points at `config fix`, which drops it.

    A bad value still points at `config set`.
    """
    gcfg = pathlib.Path(repo).parent / "g" / "agent6" / "config.toml"
    gcfg.write_text('[sandbox]\nnonexistent_key = 1\nisolation = "srtict"\n', encoding="utf-8")
    with pytest.raises(validation.ConfigError) as exc:
        layer.load_effective(repo)
    text = str(exc.value)
    assert "sandbox.nonexistent_key" in text and "fix: agent6 config fix" in text
    assert "fix: agent6 config set sandbox.isolation <value>" in text


@pytest.mark.parametrize(("name", "option"), [("global", ""), ("repo", "--repo ")])
def test_a_refused_temperature_points_at_unset(
    repo: pathlib.Path, monkeypatch: pytest.MonkeyPatch, name: str, option: str
) -> None:
    """No replacement temperature works with thinking enabled."""
    key = "models.worker.temperature"
    text = _GLOBAL.replace("[models.worker]", '[models.worker]\ntemperature = 1\neffort = "high"')
    _, lines = _error_hint(repo, name, text, key)
    assert lines[-1] == f"    fix: agent6 config unset {option}{key}"
    monkeypatch.chdir(repo)
    assert entry.main(lines[-1].removeprefix("    fix: agent6 ").split()) == 0
    layer.load_effective(repo)


def test_an_unknown_key_in_a_provider_entry_points_at_the_file(repo: pathlib.Path) -> None:
    """An unknown provider key pointed at `config fix`, which drops nothing in a provider entry."""
    gcfg = pathlib.Path(repo).parent / "g" / "agent6" / "config.toml"
    gcfg.write_text('[providers.p]\nbackend = "openai"\nbase_ulr = "https://c"\n', encoding="utf-8")
    with pytest.raises(validation.ConfigError) as exc:
        layer.load_effective(repo)
    assert "  - providers.p.base_ulr: unknown key\n" in str(exc.value)
    assert f"fix: edit {gcfg}\n" in f"{exc.value}\n"


def _error_hint(
    repo: pathlib.Path, name: str, text: str, leaf: str
) -> tuple[pathlib.Path, list[str]]:
    """Load `text` as one layer; return its file and the lines under the leaf's error."""
    flag = repo / "flag.toml"
    path = {
        "global": paths_mod.global_config_path(),
        "repo": paths_mod.repo_config_path(repo),
        "flag": flag,
    }[name]
    path.write_text(text, encoding="utf-8")
    with pytest.raises(validation.ConfigError) as exc:
        layer.load_effective(repo, (flag,) if name == "flag" else ())
    lines = str(exc.value).splitlines()
    at = next(i for i, line in enumerate(lines) if line.startswith(f"  - {leaf}: "))
    return path, lines[at + 1 :]


@pytest.mark.parametrize("name", ["global", "repo", "flag"])
@pytest.mark.parametrize(
    ("text", "leaf", "command"),
    [
        ("[review.gate]\n", "review.gate", "agent6 config fix"),
        ("[review.gate]\nx = 1\n", "review.gate", "agent6 config fix"),
        ("[review.gate.deep]\nx = 1\n", "review.gate", "agent6 config fix"),
        ('[models.all]\nmodel = "p/m"\n', "models.all", "agent6 config fix"),
        (
            '[providers.p]\nbackend = "openai"\n[providers.p.bogus]\nx = 1\n',
            "providers.p.bogus",
            "",
        ),
    ],
    ids=["empty", "one key", "nested", "reserved role", "in a provider entry"],
)
def test_a_table_refused_whole_names_the_file_that_holds_it(
    repo: pathlib.Path, name: str, text: str, leaf: str, command: str
) -> None:
    """The locator knew a table by its keys alone, so a refused one named no file unless empty."""
    path, hint = _error_hint(repo, name, text, leaf)
    fix = command if command and name != "flag" else f"edit {path}"
    assert hint == [f"    set in the {name} config: {path}", f"    fix: {fix}"]


def _write_layers(repo: pathlib.Path, texts: dict[str, str]) -> dict[str, pathlib.Path]:
    """Write each named layer's file, the other ones empty; return them all by name."""
    files = {
        "global": paths_mod.global_config_path(),
        "repo": paths_mod.repo_config_path(repo),
        "flag": repo / "flag.toml",
    }
    for name, path in files.items():
        path.write_text(texts.get(name, ""), encoding="utf-8")
    return files


_NO_BACKEND = '[providers.p]\nbase_url = "http://localhost:1/v1"\n'
_ALSO_P = "[providers.p]\nhttp_timeout_s = 5.0\n"
_IN_A_PRESET_TOO = (
    f'[agent6]\npreset = "x"\n{_NO_BACKEND}[presets.x.providers.p]\nweb_search = false\n'
)


@pytest.mark.parametrize(
    ("texts", "holder"),
    [
        ({"global": _NO_BACKEND}, "global"),
        ({"repo": _NO_BACKEND}, "repo"),
        ({"flag": _NO_BACKEND}, "flag"),
        ({"global": _NO_BACKEND, "repo": _ALSO_P}, "repo"),
        ({"global": _NO_BACKEND, "repo": _ALSO_P, "flag": _ALSO_P}, "flag"),
        ({"global": _IN_A_PRESET_TOO}, "global"),
        ({"global": "[providers.p]\n"}, "global"),
        ({"global": '[providers.p]\nbackend = "opnai"\n', "repo": _NO_BACKEND}, "global"),
    ],
    ids=["global", "repo", "flag", "global+repo", "all", "preset", "empty", "unknown-backend"],
)
def test_a_provider_without_a_known_backend_names_its_file_and_a_fix_that_works(
    repo: pathlib.Path, monkeypatch: pytest.MonkeyPatch, texts: dict[str, str], holder: str
) -> None:
    """The error is at the entry, a table that the locator knew by no key.

    With keys of the entry in more than one file, the highest one is named.
    """
    files = _write_layers(repo, texts)
    flags = (files["flag"],) if "flag" in texts else ()
    with pytest.raises(validation.ConfigError) as exc:
        layer.load_effective(repo, flags)
    _, error, where, fix = str(exc.value).splitlines()
    assert error.startswith("  - providers.p: ") and "'openai'" in error.replace('"', "'")
    assert where == f"    set in the {holder} config: {files[holder]}"
    if holder == "flag":
        assert fix == f"    fix: edit {files['flag']}"
        return
    option = "--repo " if holder == "repo" else ""
    assert fix == f"    fix: agent6 config set {option}providers.p.backend <value>"
    monkeypatch.chdir(repo)
    program, *args = fix.removeprefix("    fix: ").replace("<value>", "openai").split()
    assert program == "agent6" and entry.main(args) == 0
    assert layer.load_effective(repo, flags).config.providers["p"].backend == "openai"


def test_a_badly_named_provider_without_a_backend_points_at_the_file(repo: pathlib.Path) -> None:
    """`config set` refuses the name, so it cannot add the `backend`."""
    files = _write_layers(repo, {"global": _NO_BACKEND.replace("providers.p", 'providers."a b"')})
    with pytest.raises(validation.ConfigError) as exc:
        layer.load_effective(repo)
    assert str(exc.value).splitlines()[2:] == [
        f"    set in the global config: {files['global']}",
        f"    fix: edit {files['global']}",
    ]


def test_a_provider_without_a_backend_in_a_preset_alone_names_the_preset(
    repo: pathlib.Path,
) -> None:
    """No file holds the entry outside the preset, so there is no line to change by command."""
    preset = _NO_BACKEND.replace("[providers", "[presets.x.providers")
    _write_layers(repo, {"global": f'[agent6]\npreset = "x"\n{preset}'})
    with pytest.raises(validation.ConfigError) as exc:
        layer.load_effective(repo)
    assert str(exc.value).splitlines()[2:] == ["    set by the preset layer"]


def test_a_refused_new_provider_names_no_file_as_holding_it(repo: pathlib.Path) -> None:
    """The edit's own table is in no file, as for a refused value."""
    error = write.set_config_value(repo, "providers.p.base_url", "http://localhost:1/v1")
    assert error is not None and '  - providers.p: set backend = "anthropic"' in error
    assert "set in the" not in error and "fix:" not in error


def test_an_unknown_table_in_two_files_names_the_higher_one(repo: pathlib.Path) -> None:
    """The first key found named the lower file, or the higher one when it repeated a key."""
    files = _write_layers(
        repo, {"global": "[review.gate]\nx = 1\n", "repo": "[review.gate]\ny = 1\n"}
    )
    with pytest.raises(validation.ConfigError) as exc:
        layer.load_effective(repo)
    assert str(exc.value).splitlines()[2:] == [
        f"    set in the repo config: {files['repo']}",
        "    fix: agent6 config fix",
    ]


@pytest.mark.parametrize("name", ["global", "repo", "flag"])
@pytest.mark.parametrize(
    ("text", "leaf", "command"),
    [
        (
            '[[review.reviewers]]\nfocus = "a"\n[[review.reviewers]]\nfocus = "b"\nbogus = 1\n',
            "review.reviewers.1.bogus",
            "",
        ),
        (
            '[[review.reviewers]]\nfocus = "a"\n[[review.reviewers]]\nfocus = "b"\neffort = "x"\n',
            "review.reviewers.1.effort",
            "agent6 config set {repo}review.reviewers <value>",
        ),
        (
            '[sandbox]\nhosts = ["a.example", 1]\n',
            "sandbox.hosts.1",
            "agent6 config set {repo}sandbox.hosts <value>",
        ),
    ],
    ids=["unknown key", "bad value", "bad item"],
)
def test_an_error_inside_a_list_names_the_file_that_set_the_list(
    repo: pathlib.Path, name: str, text: str, leaf: str, command: str
) -> None:
    """The locator knew a list by its own key alone, so an error inside one named no file.

    An unknown key points at the file: `config fix` drops no key from a list.
    """
    path, hint = _error_hint(repo, name, text, leaf)
    fix = command.format(repo="--repo " if name == "repo" else "")
    if name == "flag" or not command:
        fix = f"edit {path}"
    assert hint == [f"    set in the {name} config: {path}", f"    fix: {fix}"]


@pytest.mark.parametrize(
    ("key", "value", "why"),
    [
        ("providers.anthropic.extra_query.x", "1", "Input should be a valid string"),
        ("providers.anthropic.extra_body.stream", "false", "agent6 controls stream"),
    ],
)
def test_a_refused_write_names_no_file_as_holding_the_value(
    repo: pathlib.Path, key: str, value: str, why: str
) -> None:
    """A refused `config set` said `set in the global config: <path>`, which never took it."""
    gcfg = pathlib.Path(repo).parent / "g" / "agent6" / "config.toml"
    error = write.set_config_value(repo, key, value)
    assert error is not None and f"  - {key}: " in error and why in error
    assert "set in the" not in error and str(gcfg) not in error and "fix:" not in error
    assert gcfg.read_text(encoding="utf-8") == _GLOBAL


def test_source_map_attribution(repo: pathlib.Path) -> None:
    eff = layer.load_effective(repo)
    assert eff.sources["models.worker.model"] == "global"
    assert eff.sources["harness.verify.command"] == "repo"
    assert eff.sources["sandbox.run_commands"] == "repo"  # repo wins
    # Untouched secure default:
    assert eff.sources["git.run_repo_hooks"] == "default"


@pytest.mark.parametrize("name", ["alpha", "beta"])
def test_mapping_entry_write_reports_only_its_masking_layer(repo: pathlib.Path, name: str) -> None:
    """An entry edit names its masking layer without blaming a sibling's override."""
    paths_mod.repo_config_path(repo).write_text(
        '[skills.state]\nalpha = "enabled"\n', encoding="utf-8"
    )
    key = f"skills.state.{name}"
    assert write.set_config_value(repo, key, '"disabled"') is None

    message = notices.write_message(repo, [key], "Saved")

    assert message == (
        "Saved\nnote: the repo config overrides skills.state.alpha; a run here reads its value."
        if name == "alpha"
        else "Saved"
    )


@pytest.mark.parametrize("field", ["extra_body", "extra_headers", "extra_query"])
def test_provider_mapping_entries_keep_their_values_and_origins(
    repo: pathlib.Path, field: str
) -> None:
    """Provider mappings keep each entry whole and attribute it independently."""
    assert write.set_config_value(repo, f"providers.anthropic.{field}.beta", '"global"') is None
    alpha = "{ nested = { flag = true }, steps = [1, 2] }" if field == "extra_body" else '"repo"'
    assert (
        write.set_config_value(repo, f"providers.anthropic.{field}.alpha", alpha, to_repo=True)
        is None
    )
    eff = layer.load_effective(repo)
    prefix = f"providers.anthropic.{field}"
    leaves = layer_data.config_leaves(eff.config)
    assert {key: val for key, val in leaves.items() if key.startswith(prefix)} == {
        f"{prefix}.alpha": io.parse_cli_value(alpha),
        f"{prefix}.beta": "global",
    }
    assert eff.sources[f"{prefix}.alpha"] == "repo"
    assert eff.sources[f"{prefix}.beta"] == "global"


def test_machine_overlay_attributes_only_the_mapping_entry_it_sets(repo: pathlib.Path) -> None:
    """A machine override masks one entry without claiming its siblings."""
    assert (
        write.set_config_value(repo, "skills.state", '{ alpha = "disabled", beta = "always" }')
        is None
    )
    eff = layer.load_effective_with_overlay(repo, {"skills": {"state": {"alpha": "enabled"}}})
    assert eff.sources["skills.state.alpha"] == "machine"
    assert eff.sources["skills.state.beta"] == "global"
    above = layer.shadowing_layer(eff, "skills.state.alpha", "global")
    assert above is not None and above.described == "the machine overlay"
    assert layer.shadowing_layer(eff, "skills.state.beta", "global") is None


def test_the_source_column_alone_says_what_a_layer_set(repo: pathlib.Path) -> None:
    """A `*` and its legend repeated the source column, in the table and in a key's detail."""
    eff = layer.load_effective(repo)
    lines = config_view.render_show(eff).splitlines()
    assert "*" not in {line[:1] for line in lines}
    row = next(line for line in lines if line.startswith("models.worker.model "))
    assert row.split()[-1] in ("global", "repo")
    assert lines[-1].startswith("source: default | ")
    detail = config_view.render_key_detail(eff, ["models.worker.model", "budget.max_usd"])
    heads = [line for line in detail.splitlines() if line and not line.startswith("    ")]
    assert heads == ["models.worker.model", "budget.max_usd"]


@pytest.mark.parametrize(
    ("old", "new"),
    [
        ('preset = "review"\n', "agent6.preset"),
        ("[git]\nauto_prune = true\nauto_merge = true\n", "git.auto_delete_branch"),
        ('[git.commit.checkpoint]\nmessage = "model"\n', "git.commit.checkpoint_message"),
        ('[git.commit.squash]\nmessage = "model"\n', "git.commit.squash_message"),
        ('[prompt]\ndecompose = "on"\n', "[harness.prompt]"),
        ("[parallel]\nconcurrency = 2\n", "[harness.parallel]"),
        ("[harness.parallel]\nmax_children = 2\n", "harness.parallel.concurrency"),
        ("[harness.parallel]\nmax_lanes = 2\n", "harness.parallel.concurrency"),
        ('[machine]\npass_env = ["X_TOKEN"]\n', "machine.allowed_env"),
        ('[workspace]\nbase_dir = "/tmp/x"\n', "[git.worktree]"),
        ('[harness]\nverify_command = ["true"]\n', "harness.verify.command"),
        ("[harness]\nverify_timeout_s = 5\n", "harness.verify.timeout_s"),
        ('[harness]\nverify_when = "turn"\n', "models.default.verify"),
        ("[harness]\nverify_at_start = true\n", "harness.verify.at_start"),
        ("[harness]\nverify_retries = 1\n", "harness.verify.retries"),
        ('[sandbox]\nfetch_approved_hosts = ["pypi.org"]\n', "sandbox.hosts"),
    ],
)
def test_loader_names_the_new_home_of_a_moved_key(repo: pathlib.Path, old: str, new: str) -> None:
    """A key written before its move is refused with the place to write it now."""
    paths_mod.repo_config_path(repo).write_text(old, encoding="utf-8")
    with pytest.raises(validation.ConfigError) as exc:
        layer.load_effective(repo)
    assert f"use {new}\n" in str(exc.value)


@pytest.mark.parametrize("beside", ["", "task_checkoff = false\n"])
def test_a_config_that_follows_the_context_advice_loads(repo: pathlib.Path, beside: str) -> None:
    """The advice kept every key, `summarise_at_chars` too, and the next load refused that name.

    The table holds every key that a release took in `[context]`.
    """
    path = paths_mod.repo_config_path(repo)
    path.write_text(
        "[context]\ndrop_at_chars = 200000\nsummarise_at_chars = 400000\nkeep_recent_chars = 1000\n"
        f"keep_thinking_turns = 2\nsummary_max_tokens = 512\nelision_gists = false\n{beside}",
        encoding="utf-8",
    )
    with pytest.raises(validation.ConfigError, match=r"  - context: rename the context table"):
        layer.load_effective(repo)
    held = layer_data.read_toml(path)["context"]
    assert json_shape.is_object(held)
    advice = config_model.REPLACED_KEYS["context"]
    (table,) = re.findall(r"\[(\w+)\]", advice)
    renamed = dict(re.findall(r"for (\w+) use ([\w.]+)", advice))
    text = ""
    for key, value in held.items():
        text = io.upsert_leaf_text(text, renamed.get(key, f"{table}.{key}"), value, path=path)
    path.write_text(text, encoding="utf-8")
    config = layer.load_effective(repo).config
    assert (config.compaction.drop_at_chars, config.compaction.summarize_at_chars) == (
        200000,
        400000,
    )
    assert config.models.effective("worker").task_checkoff is (not beside)


@pytest.mark.parametrize(
    "old", ["[harness]\nverify_infer = false\n", "[harness.verify]\ninfer = true\n"]
)
def test_removed_infer_key_names_both_gate_settings(repo: pathlib.Path, old: str) -> None:
    """A migration hint naming only [] would turn off an enabled gate."""
    paths_mod.repo_config_path(repo).write_text(old, encoding="utf-8")
    with pytest.raises(validation.ConfigError) as exc:
        layer.load_effective(repo)
    assert (
        'removed config key; harness.verify.command = "auto" infers the gate, [] runs gateless'
        in str(exc.value)
    )


@pytest.mark.parametrize("layered", [False, True])
@pytest.mark.parametrize("key", ["settled_stop_after", "verify_settled_stop_after"])
def test_loader_refuses_a_settled_stop_key(repo: pathlib.Path, layered: bool, key: str) -> None:
    """Both loaders name the removed key and how a run ends without it."""
    path = paths_mod.repo_config_path(repo)
    path.write_text(f"[harness]\n{key} = 3\n", encoding="utf-8")
    with pytest.raises(validation.ConfigError) as exc:
        if layered:
            layer.load_effective(repo)
        else:
            config_model.load_config(path)
    text = str(exc.value)
    assert f"harness.{key}: removed config key; a run ends when the model finishes" in text


def test_loader_names_what_replaces_two_filled_defaults_of_0_0_47(repo: pathlib.Path) -> None:
    """A config `config fill` wrote at 0.0.47 got generic refusals for these two keys."""
    paths_mod.repo_config_path(repo).write_text(
        '[harness]\nmemory_advisory = true\n\n[harness.prompt]\ndecompose = "auto"\n',
        encoding="utf-8",
    )
    with pytest.raises(validation.ConfigError) as exc:
        layer.load_effective(repo)
    text = str(exc.value)
    assert (
        "harness.memory_advisory: removed config key; a passing verify sends no reminder to save"
        " a memory\n"
    ) in text
    assert "harness.prompt.decompose: moved config key; use models.default.decompose" in text


def test_render_show_json(repo: pathlib.Path) -> None:
    eff = layer.load_effective(repo)
    import json

    data = json.loads(config_view.render_show(eff, as_json=True))
    assert data["harness.verify.command"]["source"] == "repo"


# --- the UI-agnostic config view-model (shared by config show / TUI / web) ---


def _by_key(view: config_view.ConfigView) -> dict[str, config_view.ConfigSetting]:
    return {s.key: s for s in view.settings}


def test_build_config_view_provenance_type_choices(repo: pathlib.Path) -> None:
    settings = _by_key(config_view.build_config_view(layer.load_effective(repo)))
    rc = settings["sandbox.run_commands"]
    assert rc.source == "repo" and rc.modified is True
    # enum field -> a dropdown's worth of choices, typed "choice"
    assert rc.py_type == "choice" and rc.choices is not None and "allow" in rc.choices
    ap = settings["git.run_repo_hooks"]
    assert ap.source == "default" and ap.modified is False
    assert ap.py_type == "bool" and ap.default is False


def test_build_config_view_unset_nested_section_is_typed_table(repo: pathlib.Path) -> None:
    """An unset optional nested section reads as py_type "table", never the pydantic class name."""
    s = _by_key(config_view.build_config_view(layer.load_effective(repo)))[
        "providers.anthropic.oauth"
    ]
    assert s.value is None and s.source == "default"
    assert s.py_type == "table"


def test_build_config_view_keeps_the_written_value_beside_the_used_one(
    repo: pathlib.Path,
) -> None:
    view = config_view.build_config_view(
        layer.load_effective(repo),
        resolved={"compaction.drop_at_chars": config_view.Resolved(999_999)},
    )
    s = _by_key(view)["compaction.drop_at_chars"]
    assert s.value == "auto"
    assert s.effective_value == 999_999
    assert config_view.used_value(s) == "999999"
    assert s.py_type == "int"
    assert s.modified is False  # a worked-out default is not a user modification


def test_a_repo_layer_returns_the_compaction_thresholds_to_auto(repo: pathlib.Path) -> None:
    """A repo could not undo global compaction numbers: `"auto"` was refused as not an integer."""
    assert (
        write.set_config_value(
            repo, "compaction", "{ drop_at_chars = 200000, summarize_at_chars = 400000 }"
        )
        is None
    )
    assert (
        write.set_config_value(
            repo,
            "compaction",
            '{ drop_at_chars = "auto", summarize_at_chars = "auto" }',
            to_repo=True,
        )
        is None
    )
    eff = layer.load_effective(repo)
    assert (eff.config.compaction.drop_at_chars, eff.config.compaction.summarize_at_chars) == (
        "auto",
        "auto",
    )
    assert eff.sources["compaction.drop_at_chars"] == "repo"


def test_render_show_json_is_full_view(repo: pathlib.Path) -> None:
    import json

    data = json.loads(config_view.render_show(layer.load_effective(repo), as_json=True))
    entry = data["sandbox.run_commands"]
    assert set(entry) >= {
        "value",
        "effective",
        "default",
        "source",
        "modified",
        "uses",
        "type",
        "choices",
    }
    assert entry["type"] == "choice" and "allow" in entry["choices"]


def test_render_show_text_prints_the_used_value(repo: pathlib.Path) -> None:
    text = config_view.render_show(
        layer.load_effective(repo),
        resolved={"compaction.drop_at_chars": config_view.Resolved(471859)},
    )
    assert '"auto"  (471859)' in text


# --- shared edit path (the CLI + TUI/web editors write through this) ---


def test_config_write_keeps_the_edit_when_another_layer_was_already_invalid(
    repo: pathlib.Path, tmp_path: pathlib.Path
) -> None:
    """An edit is rolled back only when it broke a valid config.

    `agent6 connect` saves the API key before writing the provider block, so a rollback on a stale
    value in another layer would strand the key.
    """
    # A pre-existing, unrelated error in the GLOBAL layer.
    (tmp_path / "g" / "agent6" / "config.toml").write_text('[cli]\ninput = "x"\n', encoding="utf-8")

    err = write.set_config_value(repo, "sandbox.run_commands", "deny", to_repo=True)

    assert err is None, "a pre-existing error elsewhere must not refuse this edit"
    assert "run_commands" in paths_mod.repo_config_path(repo).read_text(encoding="utf-8")


def test_a_dynamic_leaf_in_an_unselected_preset_is_readable(repo: pathlib.Path) -> None:
    global_path = repo.parent / "g" / "agent6" / "config.toml"
    global_path.write_text(
        global_path.read_text(encoding="utf-8")
        + "\n[presets.demo.models.reviewer]\n"
        + 'model = "anthropic/claude-haiku"\n',
        encoding="utf-8",
    )

    assert layer.effective_leaf(
        layer.load_effective(repo), "presets.demo.models.reviewer.model"
    ) == (
        "anthropic/claude-haiku",
        "preset demo (global)",
    )


def test_set_then_unset_config_value(repo: pathlib.Path) -> None:
    # repo config starts with run_commands="allow"; global has "ask".
    err = write.set_config_value(repo, "sandbox.run_commands", "deny", to_repo=True)
    assert err is None
    eff = layer.load_effective(repo)
    assert eff.config.sandbox.run_commands == "deny"
    assert eff.sources["sandbox.run_commands"] == "repo"
    # unset removes the repo override -> falls through to the global "ask".
    res = write.unset_config_value(repo, "sandbox.run_commands", to_repo=True)
    assert res.removed and res.error is None
    assert layer.load_effective(repo).config.sandbox.run_commands == "ask"


def test_unset_reports_whether_anything_was_removed(repo: pathlib.Path) -> None:
    """`config unset` says "nothing to unset" only when nothing was removed."""
    res = write.unset_config_value(repo, "sandbox.run_commands", to_repo=True)
    assert res.removed and res.error is None
    again = write.unset_config_value(repo, "sandbox.run_commands", to_repo=True)
    assert not again.removed and again.error is None


def test_unset_refuses_a_shape_the_surgery_cannot_carve(repo: pathlib.Path) -> None:
    """Unset refuses a dotted top-level key as an OperatorError, never a returned string."""
    rcfg = paths_mod.repo_config_path(repo)
    before = 'sandbox.run_commands = "allow"\n'
    rcfg.write_text(before, encoding="utf-8")
    with pytest.raises(errors.OperatorError):
        write.unset_config_value(repo, "sandbox.run_commands", to_repo=True)
    assert rcfg.read_text(encoding="utf-8") == before


def test_set_config_value_invalid_rolls_back(repo: pathlib.Path) -> None:
    err = write.set_config_value(repo, "sandbox.run_commands", "bogus_value", to_repo=True)
    assert err is not None  # invalid enum -> rejected
    # the repo file was rolled back to its prior contents (run_commands="allow").
    assert layer.load_effective(repo).config.sandbox.run_commands == "allow"


def test_set_config_value_rejects_a_value_masked_by_a_higher_layer(repo: pathlib.Path) -> None:
    """An engine writer rejects a value invalid on its own even when a higher layer masks it.

    The repo layer sets sandbox.run_commands="allow", so a bad global enum merges valid; only the
    standalone written-value check catches it, shared with the CLI's guard.
    """
    gpath = repo.parent / "g" / "agent6" / "config.toml"
    before = gpath.read_text(encoding="utf-8")

    err = write.set_config_value(repo, "sandbox.run_commands", "garbage_not_an_enum", to_repo=False)

    assert err is not None and "sandbox.run_commands" in err
    assert gpath.read_text(encoding="utf-8") == before  # the masked bad value rolled back
    assert layer.load_effective(repo).config.sandbox.run_commands == "allow"  # repo layer intact


def test_set_config_value_rejects_a_masked_invalid_provider_base_url(repo: pathlib.Path) -> None:
    """A provider leaf a @field_validator rejects is caught on a masked write.

    The check validates the leaf against the provider model; a bare TypeAdapter of the annotation
    drops the validator.
    """
    paths_mod.repo_config_path(repo).write_text(
        '[providers.x]\nbackend = "openai"\nbase_url = "https://good.example/v1"\n',
        encoding="utf-8",
    )
    gpath = repo.parent / "g" / "agent6" / "config.toml"
    before = gpath.read_text(encoding="utf-8")

    err = write.set_config_value(repo, "providers.x.base_url", "not a url", to_repo=False)

    assert err is not None and "base_url" in err
    assert gpath.read_text(encoding="utf-8") == before  # the masked bad base_url rolled back


def test_written_value_error_catches_an_invalid_container_element(tmp_path: pathlib.Path) -> None:
    """An error under `sandbox.hosts.0` is the written value's own."""
    assert (
        write_validation.written_value_error("sandbox.hosts", [5], repo_root=tmp_path) is not None
    )
    assert (
        write_validation.written_value_error("providers.x.token_command", [1], repo_root=tmp_path)
        is not None
    )
    assert (
        write_validation.written_value_error("sandbox.hosts", ["ok.example"], repo_root=tmp_path)
        is None
    )
    assert (
        write_validation.written_value_error(
            "providers.x.token_command", ["gcloud"], repo_root=tmp_path
        )
        is None
    )


def test_a_scalar_written_to_a_list_leaf_names_both_ways_to_write_one(
    tmp_path: pathlib.Path,
) -> None:
    """A scalar written to a list leaf names the array form and `config add`."""
    err = write_validation.written_value_error(
        "harness.verify.command", "python -m pytest", repo_root=tmp_path
    )
    assert err is not None
    assert "expected a list" in err
    assert "config add harness.verify.command" in err


def test_setting_a_section_keeps_its_other_leaves_and_comments(
    monkeypatch: pytest.MonkeyPatch, tmp_path: pathlib.Path
) -> None:
    """`config set compaction '{ ... }'` keeps the table's other leaves and comments."""
    gdir = tmp_path / "g"
    (gdir / "agent6").mkdir(parents=True, exist_ok=True)
    (gdir / "agent6" / "config.toml").write_text(
        "[compaction]\n# my tuning\nkeep_recent_chars = 50000\nsummary_max_tokens = 4096\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("XDG_CONFIG_HOME", str(gdir))
    repo_root = tmp_path / "repo"
    repo_root.mkdir()

    err = write.set_config_value(
        repo_root, "compaction", "{ drop_at_chars = 200000, summarize_at_chars = 400000 }"
    )

    assert err is None, err
    text = (gdir / "agent6" / "config.toml").read_text(encoding="utf-8")
    assert "# my tuning" in text
    assert "keep_recent_chars = 50000" in text
    assert "summary_max_tokens = 4096" in text
    # Both halves land under one revalidation, so the spanning rule sees its sibling.
    assert "drop_at_chars = 200000" in text and "summarize_at_chars = 400000" in text


def test_a_dict_typed_leaf_is_replaced_whole(
    monkeypatch: pytest.MonkeyPatch, tmp_path: pathlib.Path
) -> None:
    """`providers.<name>.extra_body` is one value, replaced whole."""
    gdir = tmp_path / "g"
    (gdir / "agent6").mkdir(parents=True, exist_ok=True)
    (gdir / "agent6" / "config.toml").write_text(
        "[providers.openrouter]\n"
        'backend = "openai"\n'
        'base_url = "https://openrouter.ai/api/v1"\n'
        'extra_body = { provider = { sort = "throughput" } }  # prefer fast backends\n',
        encoding="utf-8",
    )
    monkeypatch.setenv("XDG_CONFIG_HOME", str(gdir))
    repo_root = tmp_path / "repo"
    repo_root.mkdir()

    err = write.set_config_value(repo_root, "providers.openrouter.extra_body", '{ order = ["x"] }')

    assert err is None, err
    text = (gdir / "agent6" / "config.toml").read_text(encoding="utf-8")
    assert 'extra_body = { order = ["x"] }' in text
    assert "sort" not in text, "the old value was merged into, not replaced"
    assert "# prefer fast backends" in text


def test_an_unquoted_non_bare_key_is_refused_before_writing(
    monkeypatch: pytest.MonkeyPatch, tmp_path: pathlib.Path
) -> None:
    """A non-bare key component requires quotes and cannot alter the config when unquoted."""
    gdir = tmp_path / "g"
    (gdir / "agent6").mkdir(parents=True, exist_ok=True)
    before = '[sandbox]\nnetwork = "none"\n'
    (gdir / "agent6" / "config.toml").write_text(before, encoding="utf-8")
    monkeypatch.setenv("XDG_CONFIG_HOME", str(gdir))
    repo_root = tmp_path / "repo"
    repo_root.mkdir()

    with pytest.raises(validation.ConfigError, match=r"invalid config key.*X Title"):
        write.set_config_value(repo_root, "providers.openai.extra_headers.X Title", "b")
    assert (gdir / "agent6" / "config.toml").read_text(encoding="utf-8") == before


def test_written_value_error_catches_a_section_wide_rule(tmp_path: pathlib.Path) -> None:
    """A section-wide rule reported at the parent of the written key is the write's own error.

    The standalone dict holds only the written key, so a complaint about its section can only be
    about this write.
    """
    for key, value in (
        ("compaction.drop_at_chars", 200_000),  # pair: both or neither
        ("git.auto_stash_pop", True),  # needs auto_stash
        ("web.host", "0.0.0.0"),  # non-loopback needs the opt-in
    ):
        assert write_validation.written_value_error(key, value, repo_root=tmp_path) is not None, (
            f"{key} slipped through"
        )
    # A provider filled in over several sets still validates field by field.
    assert (
        write_validation.written_value_error(
            "providers.x.base_url", "https://api.example", repo_root=tmp_path
        )
        is None
    )


def test_set_config_table_rejects_a_masked_invalid_leaf(repo: pathlib.Path) -> None:
    """set_config_table validates each leaf, not the table dict as one."""
    # The repo layer masks models.worker.effort, so only the per-leaf check catches the bad value.
    paths_mod.repo_config_path(repo).write_text(
        '[models.worker]\nmodel = "anthropic/claude"\nthinking = "off"\n',
        encoding="utf-8",
    )
    gpath = repo.parent / "g" / "agent6" / "config.toml"
    before = gpath.read_text(encoding="utf-8")

    err = write.set_config_table(
        repo,
        "models.worker",
        {"model": "anthropic/claude", "effort": "garbage_level"},
        to_repo=False,
    )

    assert err is not None and "effort" in err
    assert gpath.read_text(encoding="utf-8") == before  # the masked bad leaf rolled back


def test_flag_layer_wins(repo: pathlib.Path, tmp_path: pathlib.Path) -> None:
    flag = tmp_path / "flag.toml"
    flag.write_text('[sandbox]\nrun_commands = "deny"\n', encoding="utf-8")
    eff = layer.load_effective(repo, (flag,))
    assert eff.config.sandbox.run_commands == "deny"
    assert eff.sources["sandbox.run_commands"] == f"flag ({flag})"


def test_repeated_flag_layers_land_in_order(repo: pathlib.Path, tmp_path: pathlib.Path) -> None:
    """Both `--config` files land, the later wins a shared key, and each value names its file."""
    first = tmp_path / "first.toml"
    second = tmp_path / "second.toml"
    first.write_text("[review]\ninterval_turns = 7\n[budget]\nmax_usd = 2\n", encoding="utf-8")
    second.write_text("[budget]\nmax_usd = 3\n", encoding="utf-8")
    eff = layer.load_effective(repo, (first, second))
    assert [lyr.path for lyr in eff.layers if lyr.name == "flag"] == [first, second]
    assert eff.config.review.interval_turns == 7
    assert eff.config.budget.max_usd == 3
    assert eff.sources["review.interval_turns"] == f"flag ({first})"
    assert eff.sources["budget.max_usd"] == f"flag ({second})"


def test_overlay_is_highest_layer(repo: pathlib.Path) -> None:
    overlay: dict[str, object] = {
        "sandbox": {"run_commands": "deny"},
        "review": {"when": "periodic"},
    }
    eff = layer.load_effective_with_overlay(repo, overlay)
    # Overlay beats the repo value.
    assert eff.config.sandbox.run_commands == "deny"
    assert eff.sources["sandbox.run_commands"] == "machine"
    # Overlay sets a brand-new value.
    assert eff.config.review.when == "periodic"
    assert eff.sources["review.when"] == "machine"
    # Lower layers still read through where the overlay is silent.
    assert eff.config.harness.verify.command == ("pytest", "-q")


def test_empty_overlay_matches_load_effective(repo: pathlib.Path) -> None:
    eff = layer.load_effective_with_overlay(repo, {})
    assert eff.config.sandbox.run_commands == "allow"


def test_a_bad_leaf_from_a_machine_overlay_names_its_layer(repo: pathlib.Path) -> None:
    """A validator error names the layer holding the bad value.

    A machine overlay with no file path is named too.
    """
    with pytest.raises(validation.ConfigError) as exc:
        layer.load_effective_with_overlay(repo, {"sandbox": {"isolation": "bogus"}})
    text = str(exc.value)
    assert "sandbox.isolation" in text
    assert "machine" in text.split("sandbox.isolation", 1)[1]


def test_deep_merge_replaces_provider_when_kind_changes() -> None:
    # A lower layer's kind-specific keys do not survive a kind change.

    base = {"providers": {"p": {"backend": "anthropic", "api_key_env": "X"}}}
    override = {"providers": {"p": {"backend": "openai", "base_url": "Y"}}}
    merged = layer_data.deep_merge(base, override)
    assert merged == {"providers": {"p": {"backend": "openai", "base_url": "Y"}}}


def test_deep_merge_still_merges_when_kind_unchanged() -> None:
    base = {"providers": {"p": {"backend": "openai", "base_url": "Y", "api_key_env": "X"}}}
    override = {"providers": {"p": {"base_url": "Z"}}}
    merged = layer_data.deep_merge(base, override)
    assert merged == {
        "providers": {"p": {"backend": "openai", "base_url": "Z", "api_key_env": "X"}}
    }


def test_fix_finds_a_preset_definition_that_is_not_a_table(repo: pathlib.Path) -> None:
    global_path = repo.parent / "g" / "agent6" / "config.toml"
    global_path.write_text('[presets]\ndemo = "no_review"\n', encoding="utf-8")

    diagnosis = layer.find_invalid_entries(repo)

    assert [(entry.leaf, entry.value, entry.path) for entry in diagnosis.removable] == [
        ("presets.demo", "no_review", global_path)
    ]


def test_fix_finds_an_unknown_table_in_an_unselected_preset(repo: pathlib.Path) -> None:
    global_path = repo.parent / "g" / "agent6" / "config.toml"
    global_path.write_text('[presets.demo.cli]\ninput = "task"\n', encoding="utf-8")

    diagnosis = layer.find_invalid_entries(repo)

    assert [
        (entry.leaf, entry.layer, entry.path, entry.is_table) for entry in diagnosis.removable
    ] == [("presets.demo.cli", "global", global_path, True)]


def test_fix_finds_a_stale_value_masked_by_the_selected_preset(
    repo: pathlib.Path,
) -> None:
    global_path = repo.parent / "g" / "agent6" / "config.toml"
    global_path.write_text(
        '[agent6]\npreset = "no_review"\n\n[review]\nwhen = "banana"\n', encoding="utf-8"
    )

    diagnosis = layer.find_invalid_entries(repo)

    assert [(entry.leaf, entry.layer, entry.path) for entry in diagnosis.removable] == [
        ("review.when", "global", global_path)
    ]


_PROVIDER = 'backend = "openai"\nbase_url = "http://127.0.0.1:1/v1"\n'


@pytest.mark.parametrize(
    "text",
    [
        pytest.param(
            f'[agent6]\npreset = "p"\n[providers.a]\n{_PROVIDER}[models.default]\nmodel = "b/m"\n'
            f"[presets.p.providers.b]\n{_PROVIDER}",
            id="the-preset-holds-the-provider",
        ),
        pytest.param(
            f'[agent6]\npreset = "p"\n[providers.a]\n{_PROVIDER}[presets.p.providers.b]\n'
            f'{_PROVIDER}[presets.p.models.default]\nmodel = "a/m"\n',
            id="the-file-holds-the-provider",
        ),
        pytest.param(
            f'[agent6]\npreset = "p"\n[providers.a]\n{_PROVIDER}[presets.p.providers.b]\n'
            f'{_PROVIDER}[presets.p.review]\nreviewers = [{{ focus = "tests", model = "a/m" }}]\n',
            id="a-reviewer",
        ),
        pytest.param(
            f"[providers.a]\n{_PROVIDER}[presets.p.providers.b]\n{_PROVIDER}"
            '[presets.p.models.default]\nmodel = "nowhere/m"\n',
            id="an-unselected-preset",
        ),
    ],
)
def test_fix_keeps_a_route_of_a_config_that_loads(
    repo: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    text: str,
) -> None:
    """`config fix` dropped a route whose provider another part of the config holds."""
    path = paths_mod.global_config_path()
    path.write_text(text, encoding="utf-8")
    monkeypatch.chdir(repo)
    layer.load_effective(repo)
    assert entry.main(["config", "fix"]) == 0
    assert capsys.readouterr().out == "Config is valid; nothing to fix.\n"
    assert path.read_bytes() == text.encode()


def test_fix_drops_a_route_to_a_provider_no_part_holds(
    repo: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """The whole config's check still finds the route that the check of each part leaves."""
    path = paths_mod.global_config_path()
    path.write_text(
        f'[agent6]\npreset = "p"\n[providers.a]\n{_PROVIDER}[models.default]\nmodel = "c/m"\n'
        f"[presets.p.providers.b]\n{_PROVIDER}",
        encoding="utf-8",
    )
    monkeypatch.chdir(repo)
    assert entry.main(["config", "fix"]) == 0
    assert "models.default.model" in capsys.readouterr().out
    assert '"c/m"' not in path.read_text(encoding="utf-8")
    layer.load_effective(repo)


@pytest.mark.parametrize("first", ["", '{ focus = "tests", model = "p/a" }, '])
def test_fix_keeps_a_reviewer_roster_whose_entry_sets_temperature(
    repo: pathlib.Path, first: str
) -> None:
    """Dropping the array for one removed key loses even a lone reviewer's focus and model."""
    global_path = repo.parent / "g" / "agent6" / "config.toml"
    global_path.write_text(
        '[providers.p]\nbackend = "openai"\n\n[providers.c]\nbackend = "chatgpt"\n\n'
        '[models.default]\nmodel = "p/m"\n\n[review]\n'
        f'reviewers = [{first}{{ focus = "security", model = "c/b", temperature = 0.2 }}]\n',
        encoding="utf-8",
    )

    diagnosis = layer.find_invalid_entries(repo)

    assert diagnosis.removable == ()
    assert diagnosis.blocked is not None
    assert "removed config key temperature; set models.reviewer.temperature" in diagnosis.blocked


def test_materialize_roundtrips(repo: pathlib.Path, tmp_path: pathlib.Path) -> None:
    eff = layer.load_effective(repo)
    text = layer.materialize(eff.config)
    out = tmp_path / "full.toml"
    out.write_text(text, encoding="utf-8")
    # The materialized file must be a complete, valid config on its own.
    reloaded = config_model.load_config(out)
    assert reloaded.harness.verify.command == ("pytest", "-q")
    assert reloaded.sandbox.run_commands == "allow"
    assert reloaded.providers["anthropic"].backend == "anthropic"


@pytest.mark.parametrize(
    ("explicit_leaves", "writes_protect_git", "writes_home"),
    [
        (None, True, True),
        (frozenset(), False, False),
        (frozenset({"sandbox.protect_git"}), True, False),
    ],
)
def test_materialize_distinguishes_explicit_defaults_from_unset_leaves(
    explicit_leaves: frozenset[str] | None, writes_protect_git: bool, writes_home: bool
) -> None:
    """Selective materialization keeps explicit defaults and post-load non-default values."""
    cfg = config_model.Config().with_budget_overrides(max_usd=3.5)

    written = tomllib.loads(layer.materialize(cfg, explicit_leaves=explicit_leaves))

    assert ("protect_git" in written.get("sandbox", {})) is writes_protect_git
    assert ("home" in written.get("sandbox", {})) is writes_home
    assert written["budget"]["max_usd"] == 3.5
    if writes_protect_git:
        assert written["sandbox"]["protect_git"] == "auto"


def test_materialize_selective_keeps_named_models_and_dict_values() -> None:
    """Selective materialization preserves named providers and whole extra_body leaves."""
    cfg = config_model.Config.model_validate(
        {
            "providers": {
                "team-provider": {
                    "backend": "openai",
                    "base_url": "https://p.example/v1",
                    "extra_body": {"nested": {"enabled": True}, "steps": [{"count": 2}]},
                }
            },
            "models": {"worker": {"model": "team-provider/child-model"}},
        }
    )

    written = tomllib.loads(layer.materialize(cfg, explicit_leaves=frozenset()))
    reloaded = config_model.Config.model_validate(written)

    assert reloaded.models.worker is not None
    assert reloaded.models.worker.provider == "team-provider"
    provider = reloaded.providers["team-provider"]
    assert isinstance(provider, provider_config.OpenAIProviderEntry)
    assert provider.extra_body == {"nested": {"enabled": True}, "steps": [{"count": 2}]}


def test_materialize_roundtrips_nested_objects_in_arrays(
    repo: pathlib.Path, tmp_path: pathlib.Path
) -> None:
    """Every JSON-shaped extra_body value survives materialize then parse.

    Dicts inside arrays included.
    """
    gpath = repo.parent / "g" / "agent6" / "config.toml"
    gpath.write_text(
        gpath.read_text(encoding="utf-8")
        + "\n[providers.gw]\n"
        + 'backend = "openai"\n'
        + 'base_url = "https://gw.example.com/v1"\n'
        + "[providers.gw.extra_body]\n"
        + 'models = [{name = "a", options = {weight = 2, tags = ["x"]}}, {name = "b"}]\n'
        + "mixed = [1, {flag = true}]\n",
        encoding="utf-8",
    )
    eff = layer.load_effective(repo)
    out = tmp_path / "full.toml"
    out.write_text(layer.materialize(eff.config), encoding="utf-8")
    reloaded = config_model.load_config(out)
    gw = reloaded.providers["gw"]
    assert isinstance(gw, provider_config.OpenAIProviderEntry)
    body = gw.extra_body
    assert body["models"] == [
        {"name": "a", "options": {"weight": 2, "tags": ["x"]}},
        {"name": "b"},
    ]
    assert body["mixed"] == [1, {"flag": True}]


def test_missing_flag_file_errors(repo: pathlib.Path, tmp_path: pathlib.Path) -> None:
    with pytest.raises(validation.ConfigError, match="not found"):
        layer.load_effective(repo, (tmp_path / "does-not-exist.toml",))


def test_provenance_survives_a_format_changing_provider_replace(repo: pathlib.Path) -> None:
    """Provenance is stamped in the same walk as the merge.

    _deep_merge replaces a provider entry whole when backend flips between layers, so a separate
    pass would keep the discarded layer's stale source entries.
    """
    gpath = repo.parent / "g" / "agent6" / "config.toml"
    gpath.write_text(
        gpath.read_text(encoding="utf-8")
        + "\n[providers.foo]\n"
        + 'backend = "openai"\n'
        + 'base_url = "https://x.example/v1"\n'
        + "http_timeout_s = 30.0\n",
        encoding="utf-8",
    )
    rpath = paths_mod.repo_config_path(repo)
    rpath.write_text(
        rpath.read_text(encoding="utf-8") + '\n[providers.foo]\nbackend = "anthropic"\n',
        encoding="utf-8",
    )
    eff = layer.load_effective(repo)
    foo = eff.config.providers["foo"]
    assert foo.backend == "anthropic"
    assert foo.base_url == "https://api.anthropic.com/v1"  # refilled default
    assert eff.sources["providers.foo.backend"] == "repo"
    # The refilled defaults are DEFAULTS, not phantom global values.
    assert eff.sources["providers.foo.base_url"] == "default"
    assert eff.sources["providers.foo.http_timeout_s"] == "default"
    stream_keys = (
        "stream_first_token_timeout_s",
        "stream_idle_timeout_s",
        "stream_block_idle_timeout_s",
    )
    assert {eff.sources[f"providers.foo.{key}"] for key in stream_keys} == {"default"}


def test_profile_key_is_rejected_in_flag_and_machine_layers(
    repo: pathlib.Path, tmp_path: pathlib.Path
) -> None:
    """The `preset` key is rejected in a --config file and a machine overlay.

    Neither layer can select a preset.
    """
    explicit = tmp_path / "ci.toml"
    explicit.write_text('[agent6]\npreset = "review"\n', encoding="utf-8")
    with pytest.raises(validation.ConfigError, match="preset"):
        layer.load_effective(repo, (explicit,))
    with pytest.raises(validation.ConfigError, match="preset"):
        layer.load_effective_with_overlay(repo, {"preset": "review"})


def test_materialize_quotes_non_bare_keys(repo: pathlib.Path, tmp_path: pathlib.Path) -> None:
    """Materialize quotes free-form skill names and nested extra_body keys."""
    from agent6.config import model as config_model

    cfg = config_model.Config.model_validate(
        {
            "providers": {
                "local": {
                    "backend": "openai",
                    "extra_body": {"some.options": {"my key": "value"}},
                },
            },
            "skills": {"state": {"org.some.skill": "enabled", "my skill": "always"}},
        }
    )
    out = tmp_path / "materialized.toml"
    out.write_text(layer.materialize(cfg), encoding="utf-8")
    reloaded = config_model.load_config(out)
    provider = reloaded.providers["local"]
    assert isinstance(provider, provider_config.OpenAIProviderEntry)
    assert provider.extra_body == {"some.options": {"my key": "value"}}
    assert reloaded.skills.state == {"org.some.skill": "enabled", "my skill": "always"}


def test_materialize_escapes_control_chars_in_values(
    repo: pathlib.Path, tmp_path: pathlib.Path
) -> None:
    """A control char in a config string value serializes to valid TOML."""
    from agent6.config import model as config_model

    cfg = config_model.Config.model_validate(
        {
            "harness": {
                "verify": {"command": ["echo", "a\x01b\nc"]},
            }
        }
    )
    out = tmp_path / "materialized.toml"
    out.write_text(layer.materialize(cfg), encoding="utf-8")
    reloaded = config_model.load_config(out)
    assert list(reloaded.harness.verify.command) == ["echo", "a\x01b\nc"]


def test_concurrent_writes_lose_no_update(
    repo: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The whole read, validate and write cycle holds locked_file.

    A writer that read the file before a concurrent one wrote would publish over its update.
    """
    import threading
    import time

    a_in_validation = threading.Event()
    b_attempted = threading.Event()
    real_load = layer.load_effective
    calls = {"n": 0}

    def gated_load(
        root: pathlib.Path,
        flag: tuple[pathlib.Path, ...] = (),
        *,
        preset: str = "",
        allow_pack: bool = False,
        candidate: layer_data.Candidate | None = None,
    ) -> object:
        calls["n"] += 1
        if calls["n"] == 1:  # A's validation: hold the cycle open
            a_in_validation.set()
            b_attempted.wait(timeout=5)
            time.sleep(0.4)  # window for B to land (unlocked) or queue (locked)
        return real_load(root, flag, preset=preset, allow_pack=allow_pack, candidate=candidate)

    monkeypatch.setattr(layer, "load_effective", gated_load)
    results: dict[str, str | None] = {}

    def writer_a() -> None:
        results["a"] = write.set_config_value(repo, "sandbox.run_commands", "deny", to_repo=True)

    def writer_b() -> None:
        a_in_validation.wait(timeout=5)
        b_attempted.set()
        results["b"] = write.set_config_value(repo, "git.dirty_tree", "stash", to_repo=True)

    ta = threading.Thread(target=writer_a, daemon=True)
    tb = threading.Thread(target=writer_b, daemon=True)
    ta.start()
    tb.start()
    ta.join(timeout=10)
    tb.join(timeout=10)
    assert results == {"a": None, "b": None}
    eff = layer.load_effective(repo)
    assert eff.config.git.dirty_tree == "stash"  # B's update survived A's write
    assert eff.config.sandbox.run_commands == "deny"
    rcfg = paths_mod.repo_config_path(repo)
    assert not rcfg.with_name(rcfg.name + ".lock").exists()  # the lock is removed on release


def test_prepare_write_target_hands_back_the_created_state_base(
    monkeypatch: pytest.MonkeyPatch, tmp_path: pathlib.Path
) -> None:
    """A sudo config write on a fresh machine hands back the whole created state base.

    Chowning only the deepest dir would leave the base root-owned.
    """
    import os

    from agent6.config import write as write_mod

    # Through sudo the XDG vars are root's: the base is the real user's, two levels not yet there.
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setattr(
        paths_mod,
        "effective_user",
        lambda: paths_mod.RealUser(uid=1234, gid=1234, name="op", home=home, via_sudo=True),
    )
    base = home / ".local" / "state" / "agent6"
    repo_root = tmp_path / "repo"
    repo_root.mkdir()
    monkeypatch.setattr(os, "geteuid", lambda: 0)
    monkeypatch.setenv("SUDO_UID", "1234")
    monkeypatch.setenv("SUDO_GID", "1234")
    chowned: list[pathlib.Path] = []

    def _record(*a: object) -> None:
        chowned.append(pathlib.Path(str(a[0])))

    def _record_at(target: object, _uid: int, _gid: int, **kw: object) -> None:
        chowned.append(pathlib.Path(f"/proc/self/fd/{kw['dir_fd']}").readlink() / str(target))

    monkeypatch.setattr(os, "lchown", _record)
    monkeypatch.setattr(os, "chown", _record_at)
    target = write_mod._prepare_write_target(repo_root, to_repo=True)
    assert target.parent.is_dir()
    assert base in chowned  # the created base is handed back...
    assert home / ".local" in chowned  # ...and every created level above it


def test_config_write_hands_the_dir_over_before_writing(
    repo: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Under sudo the config dir is handed over before the write.

    Whether or not the write succeeds.
    """
    handed: list[pathlib.Path] = []
    monkeypatch.setattr(paths_mod, "mkdir_for_real_user", handed.append)

    def killed(*_args: object, **_kwargs: object) -> None:
        raise KeyboardInterrupt  # stands in for the operator killing the writer

    monkeypatch.setattr(io, "upsert_leaf_text", killed)
    with pytest.raises(KeyboardInterrupt):
        write.set_config_value(repo, "git.dirty_tree", "stash", to_repo=True)
    assert handed[0] == paths_mod.repo_config_path(repo).parent  # before the write, not after it


def test_config_write_hands_the_file_over_after_a_rejected_edit(
    repo: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The file is handed over after a rejected edit too."""
    handed: list[pathlib.Path] = []

    def record(path: pathlib.Path, user: object = None) -> None:
        handed.append(path)

    monkeypatch.setattr(paths_mod, "chown_to_real_user", record)
    assert (
        write.set_config_value(repo, "sandbox.run_commands", "bogus_value", to_repo=True)
        is not None
    )
    assert paths_mod.repo_config_path(repo) in handed


def test_engine_writers_refuse_a_write_into_an_unparseable_target(
    repo: pathlib.Path, tmp_path: pathlib.Path
) -> None:
    """Engine writers refuse a write into an unparseable target with the parse error.

    The CLI gives the same refusal.
    """
    gcfg = tmp_path / "g" / "agent6" / "config.toml"
    gcfg.write_text('[sandbox\nprotect_git = "on"\n', encoding="utf-8")  # missing ]
    before = gcfg.read_text(encoding="utf-8")

    with pytest.raises(validation.ConfigError):
        write.set_config_value(repo, "sandbox.run_commands", "deny")

    assert gcfg.read_text(encoding="utf-8") == before


def test_a_refused_edit_without_the_lock_writes_nothing(
    repo: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Without the lock, a refused edit still never reaches the file.

    The writer published first and could not roll back unserialized, so the bad value stayed.
    """
    from agent6 import portable

    def _no_lock(_p: pathlib.Path) -> int | None:
        return None

    monkeypatch.setattr(portable, "_acquire_lock", _no_lock)
    rcfg = paths_mod.repo_config_path(repo)
    before = rcfg.read_text(encoding="utf-8")
    err = write.set_config_value(repo, "sandbox.run_commands", "bogus_value", to_repo=True)
    assert err is not None and "kept as written" not in err
    assert rcfg.read_text(encoding="utf-8") == before


def test_an_optional_section_is_written_leaf_by_leaf(repo: pathlib.Path) -> None:
    """An optional `[table]` section (`models.worker`) is written leaf by leaf."""
    rcfg = paths_mod.repo_config_path(repo)
    rcfg.write_text(
        '[models.worker]\nmodel = "anthropic/claude-sonnet-4-5"\neffort = "high"\n',
        encoding="utf-8",
    )

    assert (
        write.set_config_value(repo, "models.worker", '{ model = "anthropic/gpt-y" }', to_repo=True)
        is None
    )

    text = rcfg.read_text(encoding="utf-8")
    assert "[models.worker]" in text
    assert 'model = "anthropic/gpt-y"' in text
    assert 'effort = "high"' in text, "a section's other leaves survive"


def test_a_name_keyed_table_is_written_entry_by_entry(repo: pathlib.Path) -> None:
    """`providers` and `mcp.servers` are written entry by entry, never replaced whole."""
    rcfg = paths_mod.repo_config_path(repo)
    rcfg.write_text(
        '[providers.anthropic]\nbackend = "anthropic"\napi_key_env = "A"\n', encoding="utf-8"
    )

    err = write.set_config_value(
        repo,
        "providers",
        '{ ollama = { backend = "openai", base_url = "http://localhost:11434/v1" } }',
        to_repo=True,
    )

    assert err is None
    providers = layer.load_effective(repo).config.providers
    assert set(providers) >= {"anthropic", "ollama"}
    kept = providers["anthropic"]
    assert isinstance(kept, provider_config.AnthropicProviderEntry)
    assert kept.api_key_env == "A"


def test_a_table_valued_leaf_replaces_the_block_it_already_has(repo: pathlib.Path) -> None:
    """A dict-typed leaf written inline replaces its own `[table.leaf]` block."""
    rcfg = paths_mod.repo_config_path(repo)
    rcfg.write_text('[skills.state]\nalpha = "enabled"\n', encoding="utf-8")

    assert (
        write.set_config_value(repo, "skills.state", '{ gamma = "always" }', to_repo=True) is None
    )

    text = rcfg.read_text(encoding="utf-8")
    assert "gamma" in text and "alpha" not in text, text
    assert layer.load_effective(repo).config.skills.state == {"gamma": "always"}


def test_an_invalid_value_is_refused_even_where_its_section_was_broken(repo: pathlib.Path) -> None:
    """An invalid value is refused even where a sibling had already broken its section."""
    rcfg = paths_mod.repo_config_path(repo)
    before = '[web]\nhost = "0.0.0.0"\n'  # already invalid: non-loopback, not opted in
    rcfg.write_text(before, encoding="utf-8")

    err = write.set_config_value(repo, "web.port", "abc", to_repo=True)

    assert err is not None and "valid integer" in err
    assert rcfg.read_text(encoding="utf-8") == before


def test_set_config_leaves_refuses_a_headerless_ancestor(
    repo: pathlib.Path,
) -> None:
    """set_config_leaves refuses a leaf under a header-less ancestor as an OperatorError.

    The file is untouched.
    """
    rcfg = paths_mod.repo_config_path(repo)
    before = '[providers]\nanthropic = { backend = "anthropic" }\n'
    rcfg.write_text(before, encoding="utf-8")

    with pytest.raises(errors.OperatorError, match="not a plain"):
        write.set_config_leaves(
            repo, "providers.anthropic", {"base_url": "https://x/v1"}, to_repo=True
        )

    assert rcfg.read_text(encoding="utf-8") == before  # nothing partially written


@pytest.mark.parametrize("locked", [True, False])
def test_set_config_leaves_writes_nothing_when_a_later_leaf_is_refused(
    repo: pathlib.Path, monkeypatch: pytest.MonkeyPatch, locked: bool
) -> None:
    """One validation and one write cover all the leaves, with or without the lock.

    A later leaf's refusal left the earlier ones written when the lock could not be taken.
    """
    from agent6 import portable

    def _no_lock(_p: pathlib.Path) -> int | None:
        return None

    if not locked:
        monkeypatch.setattr(portable, "_acquire_lock", _no_lock)
    rcfg = paths_mod.repo_config_path(repo)
    before = '[providers.anthropic]\nbackend = "anthropic"\n'
    rcfg.write_text(before, encoding="utf-8")

    real = io.upsert_leaf_text
    calls = {"n": 0}

    def _fail_second(text: str, key: str, value: object, *, path: pathlib.Path) -> str:
        calls["n"] += 1
        if calls["n"] == 2:
            raise validation.ConfigError("second leaf refused")
        return real(text, key, value, path=path)

    monkeypatch.setattr(io, "upsert_leaf_text", _fail_second)

    with pytest.raises(errors.OperatorError, match="second leaf refused") as refusal:
        write.set_config_leaves(
            repo,
            "providers.anthropic",
            {"base_url": "https://x/v1", "api_key_env": "KEY"},
            to_repo=True,
        )

    assert "kept as written" not in str(refusal.value)
    assert rcfg.read_text(encoding="utf-8") == before


def test_load_config_wraps_an_unreadable_file(tmp_path: pathlib.Path) -> None:
    """The single-file loader wraps an unreadable file's OSError as its layered sibling does."""
    p = tmp_path / "c.toml"
    p.write_text("[review]\ninterval_turns = 7\n", encoding="utf-8")
    p.chmod(0o000)
    try:
        with pytest.raises(validation.ConfigError, match="cannot be read"):
            config_model.load_config(p)
    finally:
        p.chmod(0o600)


def test_provider_members_are_derived_from_the_union() -> None:
    """The provider member tuple is derived from the union, so a new entry type is validated."""
    from typing import get_args

    from agent6.config import provider_config

    declared = get_args(get_args(provider_config.ProviderEntry)[0])
    assert set(write_validation.PROVIDER_MEMBERS) == set(declared)
    assert len(write_validation.PROVIDER_MEMBERS) == len(declared) >= 2


def test_the_unknown_key_hint_reads_the_repo_root_not_the_cwd(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The unknown-key hint reads the repo root the write chain holds, not the process cwd."""
    repo, elsewhere = tmp_path / "repo", tmp_path / "elsewhere"
    repo.mkdir()
    elsewhere.mkdir()
    rcfg = paths_mod.repo_config_path(repo)
    rcfg.parent.mkdir(parents=True, exist_ok=True)
    rcfg.write_text('[mcp.servers.notes]\ncommand = ["notes-mcp"]\n', encoding="utf-8")
    monkeypatch.chdir(elsewhere)
    assert "'mcp.servers.notes.command'" in write_validation.unknown_key_error(
        "mcp.servers.notes.comand", repo
    )

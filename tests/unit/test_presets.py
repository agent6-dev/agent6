# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""Config presets: a named preset injected just above the config layer that selected it.

The preset overrides that config (a more specific config layer or a flag still wins); the most
specific preset source wins, and presets never stack.
"""

from __future__ import annotations

import pathlib

import pytest

from agent6 import kinds, paths
from agent6.config import layer, validation


def _write_repo_config(repo: pathlib.Path, toml: str) -> None:
    p = paths.repo_config_path(repo)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(toml, encoding="utf-8")


@pytest.fixture
def repo(tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch) -> pathlib.Path:
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "state"))
    r = tmp_path / "repo"
    r.mkdir()
    return r


def test_preset_via_preset_field_expands_review_knobs(repo: pathlib.Path) -> None:
    _write_repo_config(repo, '[agent6]\npreset = "review"\n')
    cfg = layer.load_effective(repo).config
    assert cfg.review.when == "finish"
    assert [entry.focus for entry in cfg.review.reviewers] == ["security", "correctness", "tests"]
    assert cfg.review.block_on == "any"
    assert cfg.review.concurrency == 3  # reviewers run in parallel, not in series


def test_preset_via_flag_overrides_field(repo: pathlib.Path) -> None:
    _write_repo_config(repo, '[agent6]\npreset = "no_review"\n')
    cfg = layer.load_effective(repo, preset="deep_review").config  # flag wins over the field
    assert len(cfg.review.reviewers) == 5
    assert cfg.review.block_on == "any"
    assert cfg.review.concurrency == 5  # reviewers run in parallel, not in series


def test_repo_selected_preset_beats_same_layer_setting(repo: pathlib.Path) -> None:
    # The preset selected by the repo's top-level `preset` is injected ABOVE the
    # repo config, so it OVERRIDES a conflicting value set in the SAME repo config.
    _write_repo_config(repo, '[agent6]\npreset = "review"\n\n[review]\nblock_on = "none"\n')
    cfg = layer.load_effective(repo).config
    assert cfg.review.block_on == "any"  # repo-selected preset wins
    assert [entry.focus for entry in cfg.review.reviewers] == ["security", "correctness", "tests"]


def test_custom_user_preset(repo: pathlib.Path) -> None:
    _write_repo_config(
        repo,
        '[agent6]\npreset = "myteam"\n[presets.myteam.review]\nwhen = "finish"\nconcurrency = 2\n',
    )
    cfg = layer.load_effective(repo).config
    assert cfg.review.concurrency == 2 and cfg.review.when == "finish"


def test_only_a_flag_selected_preset_is_replayed_on_resume(repo: pathlib.Path) -> None:
    """Only a flag-selected preset is replayed on resume.

    A resumed or forked execution applies the recorded preset again, but must not hand its name back
    as a `--preset`, which outranks both configs: a run whose repo config beat a global preset would
    come back from resume with the preset winning, gaining a blocking review veto the original never
    had. The stamp records what named it.
    """
    from agent6.sessions import manifest

    recorded = manifest.HarnessStamp(preset="t", preset_source="global").ranked_preset
    assert recorded == kinds.RankedPreset("t", "global")

    # Why it matters: the SAME files resolve differently when the name arrives
    # as a flag, which is exactly what the old replay did.
    _write_repo_config(repo, f'[agent6]\npreset = "t"\n\n[review]\nconcurrency = 3\n\n{_PROFILE_T}')
    assert layer.load_effective(repo).config.review.concurrency == 5  # repo-selected preset wins
    _write_repo_config(repo, f"[review]\nconcurrency = 3\n\n{_PROFILE_T}")
    assert layer.load_effective(repo).config.review.concurrency == 3  # no selection: config wins
    assert layer.load_effective(repo, (), preset="t").config.review.concurrency == 5  # as a flag
    kept = layer.load_effective(repo, (), preset=recorded)
    assert (kept.config.review.concurrency, kept.preset) == (3, recorded)  # as recorded


def test_user_preset_replaces_the_builtin(repo: pathlib.Path) -> None:
    """A user preset replaces a same-named built-in instead of merging with it."""
    _write_repo_config(
        repo,
        '[agent6]\npreset = "review"\n'
        '[presets.review]\nreview = { when = "finish", concurrency = 4 }\n',
    )
    cfg = layer.load_effective(repo).config
    assert cfg.review.when == "finish"
    assert cfg.review.concurrency == 4
    assert cfg.review.block_on == "none"


def test_unknown_preset_errors(repo: pathlib.Path) -> None:
    _write_repo_config(repo, '[agent6]\npreset = "nope"\n')
    with pytest.raises(validation.ConfigError, match="unknown preset"):
        layer.load_effective(repo)


def test_a_preset_cannot_select_a_preset(repo: pathlib.Path) -> None:
    """A selector inside a preset body showed as effective while it selected nothing."""
    _write_repo_config(
        repo,
        '[agent6]\npreset = "outer"\n[presets.outer.agent6]\npreset = "review"\n',
    )
    with pytest.raises(validation.ConfigError, match=r"\[presets\.outer\] sets agent6\.preset"):
        layer.load_effective(repo)


def test_preset_table_instead_of_string_is_clear_error(repo: pathlib.Path) -> None:
    """An `[agent6.preset]` table instead of a string is a clear error.

    A mistyped `config set agent6.preset.porifle x` fails as "must be a preset name string",
    never str()-coerced into `unknown preset "{'porifle': 'review'}"`.
    """
    _write_repo_config(repo, '[agent6.preset]\nporifle = "review"\n')
    with pytest.raises(validation.ConfigError, match="must be a preset name string"):
        layer.load_effective(repo)


def test_no_preset_is_plain_defaults(repo: pathlib.Path) -> None:
    _write_repo_config(repo, "[review]\n")
    cfg = layer.load_effective(repo).config
    assert cfg.agent6.preset == "none"
    assert cfg.review.when == "never" and cfg.review.concurrency == 1


# ---------------------------------------------------------------------------
# Scope-nested precedence: a preset OVERRIDES config at its scope, but a
# more-specific config layer (or flag) overrides the preset; most-specific
# preset source wins, presets never stack.
#
# `review.concurrency` is the observable knob: default 1, the custom presets
# below set it to 5, and config layers set it to other distinct values.
# ---------------------------------------------------------------------------

# A custom preset [presets.t] that sets review.concurrency = 5 (distinct from
# both the default 1 and the config values used in each test).
_PROFILE_T = "[presets.t.review]\nconcurrency = 5\n"


@pytest.fixture
def global_config(tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch) -> pathlib.Path:
    """Point the global config at an isolated dir and return its path."""
    gdir = tmp_path / "global"
    (gdir / "agent6").mkdir(parents=True, exist_ok=True)
    monkeypatch.setenv("XDG_CONFIG_HOME", str(gdir))
    return gdir / "agent6" / "config.toml"


def test_a_split_preset_names_the_defining_file_of_each_value(
    repo: pathlib.Path, global_config: pathlib.Path
) -> None:
    """Selecting a preset in one file does not make it the author of every leaf."""
    from agent6.viewmodel import config_view

    global_config.write_text("[presets.t.review]\nconcurrency = 5\n", encoding="utf-8")
    _write_repo_config(repo, '[agent6]\npreset = "t"\n[presets.t.review]\nwhen = "finish"\n')
    view = config_view.build_config_view(layer.load_effective(repo))
    settings = {s.key: s for s in view.settings}
    assert settings["review.concurrency"].source_label == f"preset t ({global_config})"
    chosen = settings["review.when"]
    assert chosen.source_label == f"preset t ({paths.repo_config_path(repo)})"
    assert chosen.edit_layer == "repo" and settings["review.concurrency"].edit_layer == "global"


def test_repo_none_stops_the_global_preset(repo: pathlib.Path, global_config: pathlib.Path) -> None:
    """A repo can turn off a global preset without erasing the global config's own settings."""
    global_config.write_text(
        '[agent6]\npreset = "review"\n[review]\nconcurrency = 2\n', encoding="utf-8"
    )
    _write_repo_config(repo, '[agent6]\npreset = "none"\n')
    effective = layer.load_effective(repo)
    assert effective.config.agent6.preset == "none"
    assert effective.sources["agent6.preset"] == "repo"
    assert effective.config.review.when == "never"
    assert effective.config.review.concurrency == 2
    assert all(source.name != "preset" for source in effective.layers)


def test_flag_none_stops_the_repo_preset(repo: pathlib.Path) -> None:
    """An explicit no-preset flag overrides a repo selection and records its source."""
    _write_repo_config(repo, '[agent6]\npreset = "review"\n')
    effective = layer.load_effective(repo, preset="none")
    assert effective.config.agent6.preset == "none"
    assert effective.sources["agent6.preset"] == "flag"
    assert effective.config.review.when == "never"


@pytest.mark.parametrize("selected", [False, True])
def test_none_is_reserved_even_when_unselected(repo: pathlib.Path, selected: bool) -> None:
    """A user definition cannot turn the no-preset selector into an override."""
    selector = '[agent6]\npreset = "none"\n' if selected else ""
    _write_repo_config(repo, selector + "[presets.none]\n")
    with pytest.raises(validation.ConfigError, match=r"none.*reserved"):
        layer.load_effective(repo)


def test_empty_preset_names_none_as_the_replacement(repo: pathlib.Path) -> None:
    """An empty selector is refused instead of falling through to a lower layer."""
    _write_repo_config(repo, '[agent6]\npreset = ""\n')
    with pytest.raises(validation.ConfigError, match=r"empty.*none"):
        layer.load_effective(repo)


def test_global_selected_preset_loses_to_repo_config(
    repo: pathlib.Path, global_config: pathlib.Path
) -> None:
    # Preset selected by GLOBAL top-level `preset` sits between global and repo
    # config, so a conflicting value in REPO config (more specific) wins.
    global_config.write_text(f'[agent6]\npreset = "t"\n\n{_PROFILE_T}', encoding="utf-8")
    _write_repo_config(repo, "[review]\nconcurrency = 3\n")
    cfg = layer.load_effective(repo).config
    assert cfg.review.concurrency == 3  # repo config beats global-selected preset


def test_repo_selected_preset_beats_same_repo_config(repo: pathlib.Path) -> None:
    # Preset selected by REPO top-level `preset` sits ABOVE the repo config, so
    # a conflicting value in the SAME repo config loses to the preset.
    _write_repo_config(repo, f'[agent6]\npreset = "t"\n\n[review]\nconcurrency = 3\n\n{_PROFILE_T}')
    cfg = layer.load_effective(repo).config
    assert cfg.review.concurrency == 5  # repo-selected preset wins


def test_flag_selected_preset_beats_config(repo: pathlib.Path) -> None:
    # --preset FLAG injects the preset above all config, so it beats a
    # conflicting value in config.
    _write_repo_config(repo, f"[review]\nconcurrency = 3\n\n{_PROFILE_T}")
    cfg = layer.load_effective(repo, preset="t").config
    assert cfg.review.concurrency == 5  # flag-selected preset wins


def test_flag_preset_loses_to_explicit_config_file(
    repo: pathlib.Path, tmp_path: pathlib.Path
) -> None:
    # --preset FLAG + an explicit --config FILE setting the same field: the
    # --config FILE sits ABOVE the flag-selected preset, so the file wins.
    _write_repo_config(repo, _PROFILE_T)  # custom preset defined in repo config
    explicit = tmp_path / "explicit.toml"
    explicit.write_text("[review]\nconcurrency = 7\n", encoding="utf-8")
    cfg = layer.load_effective(repo, (explicit,), preset="t").config
    assert cfg.review.concurrency == 7  # explicit --config FILE beats the preset


def test_no_stacking_only_most_specific_preset_applies(
    repo: pathlib.Path, global_config: pathlib.Path
) -> None:
    # Different presets at global (sets field X) and repo (sets field Y): only
    # the REPO preset applies; X falls back to its DEFAULT (no stacking).
    global_config.write_text(
        '[agent6]\npreset = "g"\n\n[presets.g.review]\nwhen = "finish"\n',
        encoding="utf-8",
    )
    _write_repo_config(
        repo,
        '[agent6]\npreset = "r"\n\n[presets.r.review]\nconcurrency = 5\n',
    )
    cfg = layer.load_effective(repo).config
    assert cfg.review.concurrency == 5  # the repo preset applies
    assert cfg.review.when == "never"  # the global preset does NOT stack (default)


def test_no_preset_anywhere_is_plain_config(
    repo: pathlib.Path, global_config: pathlib.Path
) -> None:
    # Regression: with no preset selected anywhere, the result is identical to
    # plain config (the global/repo layers merge normally, preset is a no-op).
    global_config.write_text("[review]\nconcurrency = 4\n", encoding="utf-8")
    _write_repo_config(repo, '[review]\nwhen = "finish"\n')
    cfg = layer.load_effective(repo).config
    assert cfg.review.concurrency == 4  # from global config
    assert cfg.review.when == "finish"  # from repo config

# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""Tests for `agent6 config get/set/unset/add/remove` + allow_urls egress wiring."""

from __future__ import annotations

import os
import pathlib
import tomllib
from collections.abc import Iterator

import pytest

from agent6 import json_shape, paths
from agent6.config import io, write_validation
from agent6.config import layer as config_layer


@pytest.fixture
def iso(monkeypatch: pytest.MonkeyPatch, tmp_path: pathlib.Path) -> pathlib.Path:
    """Isolated global config home + cwd inside a fresh repo."""
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "g"))
    monkeypatch.chdir(tmp_path)
    return tmp_path


def _run(args: list[str]) -> int:
    from agent6.ui.cli import entry

    return entry.main(args)


def _refuse(args: list[str]) -> int:
    """Run through the guarded entry point, where operator errors present as `ERROR:` and exit 2."""
    from agent6.ui.cli import entry

    return entry.cli_main(args)


def _global_toml(tmp_path: pathlib.Path) -> dict[str, object]:
    return tomllib.loads((tmp_path / "g" / "agent6" / "config.toml").read_text(encoding="utf-8"))


# --- set / get / unset (scalars) -------------------------------------------


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("git.worktree.setup_command", '["sh", "-c", "echo hi"]'),
        ("git.commit.name", r'"A \"quoted\" name"'),
        ("compaction", "{ drop_at_chars = 200000, summarize_at_chars = 400000 }"),
    ],
)
def test_config_set_echo_keeps_the_written_toml(
    iso: pathlib.Path, capsys: pytest.CaptureFixture[str], key: str, value: str
) -> None:
    """The set echo must preserve TOML quotes, escapes and inline-table syntax."""
    assert _run(["config", "set", "--repo", key, value]) == 0
    target = paths.repo_config_path(iso)
    assert capsys.readouterr().out == f"Set {key} = {value} in {target}\n"
    written = io.read_toml_leaf(io.read_toml_file(target), key)
    assert written == tomllib.loads(f"value = {value}")["value"]


@pytest.mark.parametrize(
    ("verb", "initial", "message", "changed"),
    [
        ("add", "[]", 'Added "echo hi" to git.worktree.setup_command in {target}\n', True),
        # A written `auto` holds no list yet: `add` refused it as "not a list field".
        ("add", '"auto"', 'Added "echo hi" to git.worktree.setup_command in {target}\n', True),
        (
            "remove",
            '["echo hi"]',
            'Removed "echo hi" from git.worktree.setup_command in {target}\n',
            True,
        ),
        ("add", '["echo hi"]', '"echo hi" already in git.worktree.setup_command.\n', False),
        ("remove", "[]", '"echo hi" not in git.worktree.setup_command.\n', False),
    ],
)
def test_config_list_edit_echo_keeps_toml_quotes(
    iso: pathlib.Path,
    capsys: pytest.CaptureFixture[str],
    verb: str,
    initial: str,
    message: str,
    changed: bool,
) -> None:
    """Add and remove must quote string entries in success and no-op messages."""
    key = "git.worktree.setup_command"
    assert _run(["config", "set", "--repo", key, initial]) == 0
    target = paths.repo_config_path(iso)
    before = target.read_text(encoding="utf-8")
    capsys.readouterr()

    assert _run(["config", verb, "--repo", key, "echo hi"]) == 0

    assert capsys.readouterr().out == message.format(target=target)
    after = target.read_text(encoding="utf-8")
    if changed:
        expected = '["echo hi"]' if verb == "add" else "[]"
        assert f"setup_command = {expected}\n" in after
    else:
        assert after == before


@pytest.mark.parametrize("verb", ["add", "remove"])
@pytest.mark.parametrize(
    "key",
    [
        "sandbox.isolation",
        "compaction.drop_at_chars",
        "git.commit.name",
        "presets.mine.sandbox.network",
    ],
    ids=["auto-choice", "auto-number", "unset-text", "preset"],
)
def test_a_list_edit_refuses_a_setting_whose_type_is_no_list(
    iso: pathlib.Path, capsys: pytest.CaptureFixture[str], key: str, verb: str
) -> None:
    """`auto` read as an empty list, and the refusal said that sandbox.isolation takes no 'full'."""
    assert _refuse(["config", verb, key, "full"]) == 2
    target = paths.global_config_path()
    assert capsys.readouterr() == ("", f"ERROR: {key} is not a list field in {target}.\n")
    assert not target.exists()


def test_a_list_edit_of_an_unknown_key_names_the_key(
    iso: pathlib.Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A key with no type is refused as unknown, not as no list."""
    assert _refuse(["config", "add", "sandbox.pass_envs", "PATH"]) == 2
    assert "unknown config key 'sandbox.pass_envs'. Did you mean" in capsys.readouterr().err


def test_set_bool_is_typed_not_string(iso: pathlib.Path) -> None:
    assert _run(["config", "set", "git.auto_merge", "true"]) == 0
    git = _global_toml(iso)["git"]
    assert isinstance(git, dict)
    assert git["auto_merge"] is True  # parsed as bool, not the string "true"


@pytest.mark.parametrize("flag", [["--repo"], []])
def test_the_list_hint_keeps_the_target_flag(
    iso: pathlib.Path, capsys: pytest.CaptureFixture[str], flag: list[str]
) -> None:
    """A hint typed as printed writes the layer the operator named, never another one."""
    assert _run(["config", "set", *flag, "sandbox.extra_read_paths", "/etc/ssl"]) == 2
    err = capsys.readouterr().err
    target = "".join(f"{f} " for f in flag)
    assert f'config set {target}sandbox.extra_read_paths \'["a", "b"]\'' in err
    assert f"config add {target}sandbox.extra_read_paths a" in err


def test_get_default_source_for_unset(
    iso: pathlib.Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert _run(["config", "get", "sandbox.protect_git"]) == 0
    out = capsys.readouterr().out
    assert 'sandbox.protect_git = "auto"' in out
    assert "[default]" in out


def test_get_unknown_key_errors(iso: pathlib.Path) -> None:
    assert _run(["config", "get", "sandbox.nope"]) == 2


def test_machine_get_on_malformed_toml_is_clean_error(
    iso: pathlib.Path, tmp_path: pathlib.Path, capsys: pytest.CaptureFixture[str]
) -> None:
    # A malformed --machine-file is a clean ERROR at exit 2, not a TOMLDecodeError traceback.
    bad = tmp_path / "broken.asm.toml"
    bad.write_text("this is = not valid [[[\n", encoding="utf-8")
    assert _refuse(["config", "get", "git.merge_method", "--machine-file", str(bad)]) == 2
    err = capsys.readouterr().err
    assert "invalid TOML" in err
    assert "report this" not in err


def test_unset_refuses_an_unknown_key(
    iso: pathlib.Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """An unknown key is an error, not a successful no-op."""
    assert _run(["config", "unset", "nope.nope"]) == 2
    assert "unknown config key 'nope.nope'" in capsys.readouterr().err


def test_unset_reverts_to_default(iso: pathlib.Path, capsys: pytest.CaptureFixture[str]) -> None:
    _run(["config", "set", "sandbox.protect_git", "off"])
    assert _run(["config", "unset", "sandbox.protect_git"]) == 0
    capsys.readouterr()
    _run(["config", "get", "sandbox.protect_git"])
    assert "[default]" in capsys.readouterr().out


def test_unset_last_leaf_drops_the_empty_table(iso: pathlib.Path) -> None:
    # Unsetting a section's only key leaves no dangling [sandbox] header; a sibling keeps it.

    _run(["config", "set", "git.dirty_tree", "stash"])
    _run(["config", "set", "sandbox.run_commands", "allow"])
    assert _run(["config", "unset", "sandbox.run_commands"]) == 0
    text = paths.global_config_path().read_text(encoding="utf-8")
    assert "[sandbox]" not in text
    assert "[git]" in text  # untouched sibling section survives
    _run(["config", "set", "git.run_repo_hooks", "true"])
    assert _run(["config", "unset", "git.dirty_tree"]) == 0
    text = paths.global_config_path().read_text(encoding="utf-8")
    assert "[git]" in text  # still holds run_repo_hooks
    assert "run_repo_hooks" in text and "dirty_tree" not in text


# --- top-level `preset` (the one section-less leaf) -------------------------


@pytest.mark.parametrize("name", ["quick", "ultra", "paranoid", "standard"])
def test_removed_preset_flag_names_the_known_selectors(
    iso: pathlib.Path, capsys: pytest.CaptureFixture[str], name: str
) -> None:
    """Removed built-in names fail at lookup and list the supported selectors."""
    assert _refuse(["ask", "--preset", name, "explain the code"]) == 2
    error = capsys.readouterr().err
    assert f"unknown preset {name!r}" in error
    assert "Known presets: deep_review, no_review, none, review" in error


def test_empty_preset_flag_names_none(
    iso: pathlib.Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """An explicitly empty flag is refused, not treated as an omitted flag."""
    assert _refuse(["ask", "--preset", "", "explain the code"]) == 2
    error = capsys.readouterr().err
    assert "empty" in error and "none" in error


def test_set_top_level_profile_and_get(
    iso: pathlib.Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert _run(["config", "set", "agent6.preset", "review"]) == 0
    assert _global_toml(iso)["agent6"] == {"preset": "review"}
    capsys.readouterr()
    assert _run(["config", "get", "agent6.preset"]) == 0
    out = capsys.readouterr().out
    assert 'agent6.preset = "review"' in out
    assert "[global]" in out


def test_set_unknown_profile_name_reverts(
    iso: pathlib.Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert _run(["config", "set", "agent6.preset", "review"]) == 0
    assert _run(["config", "set", "agent6.preset", "porifle"]) == 2
    assert "unknown preset" in capsys.readouterr().err
    assert _global_toml(iso)["agent6"] == {"preset": "review"}  # rolled back to the prior value


def test_unset_top_level_profile(iso: pathlib.Path, capsys: pytest.CaptureFixture[str]) -> None:
    _run(["config", "set", "agent6.preset", "no_review"])
    assert _run(["config", "unset", "agent6.preset"]) == 0
    assert "agent6" not in _global_toml(iso)
    capsys.readouterr()
    _run(["config", "get", "agent6.preset"])
    assert "[default]" in capsys.readouterr().out


def test_set_profile_heals_a_profile_table_typo(iso: pathlib.Path) -> None:
    # A leftover `[agent6.preset]` table breaks the config; `config set agent6.preset` heals it.
    (iso / "g" / "agent6").mkdir(parents=True, exist_ok=True)
    (iso / "g" / "agent6" / "config.toml").write_text(
        '[agent6.preset]\nporifle = "review"\n', encoding="utf-8"
    )
    assert _run(["config", "set", "agent6.preset", "review"]) == 0
    assert _global_toml(iso) == {"agent6": {"preset": "review"}}


def test_a_key_under_the_selector_is_refused_before_anything_is_written(
    iso: pathlib.Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """`config set agent6.preset.porifle x` names the selector it cannot nest a key under."""
    assert _run(["config", "set", "agent6.preset", "review"]) == 0
    assert _refuse(["config", "set", "agent6.preset.porifle", "x"]) == 2
    assert "lives inside agent6.preset" in capsys.readouterr().err
    assert _global_toml(iso) == {"agent6": {"preset": "review"}}


def test_set_profile_repo_targets_repo_config(iso: pathlib.Path) -> None:
    assert _run(["config", "set", "agent6.preset", "no_review", "--repo"]) == 0
    repo_cfg = (paths.state_dir(iso) / "config.toml").read_text(encoding="utf-8")
    assert '[agent6]\npreset = "no_review"' in repo_cfg
    assert not (iso / "g" / "agent6" / "config.toml").is_file()


def test_set_profile_machine_file_is_refused(
    iso: pathlib.Path, tmp_path: pathlib.Path, capsys: pytest.CaptureFixture[str]
) -> None:
    # A machine [config] overlay cannot smuggle a preset selection; the write is rolled back.
    mf = tmp_path / "m.asm.toml"
    mf.write_text("[config]\n", encoding="utf-8")
    assert _run(["config", "set", "agent6.preset", "review", "--machine-file", str(mf)]) == 2
    assert "preset" in capsys.readouterr().err
    assert "preset" not in mf.read_text(encoding="utf-8").replace("[config]", "")


# --- presets listing ---------------------------------------------------------


def test_config_profiles_lists_builtins_and_user(
    iso: pathlib.Path, capsys: pytest.CaptureFixture[str]
) -> None:
    (iso / "g" / "agent6").mkdir(parents=True, exist_ok=True)
    (iso / "g" / "agent6" / "config.toml").write_text(
        '[agent6]\npreset = "review"\n\n[presets.myteam.review]\nconcurrency = 2\n',
        encoding="utf-8",
    )
    assert _run(["config", "presets"]) == 0
    out = capsys.readouterr().out
    for builtin in ("no_review", "review", "deep_review"):
        assert builtin in out
    assert "selected" in out  # review marked as the selection, with its source
    assert "global" in out
    assert "review.concurrency = 3" in out  # review's contents are shown
    assert "myteam" in out  # user preset listed with its contents
    assert "review.concurrency = 2" in out


def test_config_profiles_none_selected(
    iso: pathlib.Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert _run(["config", "presets"]) == 0
    out = capsys.readouterr().out
    assert "no preset selected" in out
    assert "no_review" in out  # built-ins still listed


def test_config_profiles_user_shadow_replaces_builtin(
    iso: pathlib.Path, capsys: pytest.CaptureFixture[str]
) -> None:
    # The listing shows the user's body, not the replaced built-in.
    (iso / "g" / "agent6").mkdir(parents=True, exist_ok=True)
    (iso / "g" / "agent6" / "config.toml").write_text(
        "[presets.review.review]\nconcurrency = 9\n", encoding="utf-8"
    )
    assert _run(["config", "presets"]) == 0
    out = capsys.readouterr().out
    assert "review.concurrency = 9" in out
    assert "review.concurrency = 3" not in out  # the built-in body is dead, not shown
    assert "replaces the built-in" in out


def test_config_presets_masks_a_credential_and_nothing_else(
    iso: pathlib.Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A review focus read `***` while a preset's header, token and URL key printed whole."""
    (iso / "g" / "agent6").mkdir(parents=True, exist_ok=True)
    (iso / "g" / "agent6" / "config.toml").write_text(
        """
[presets.mine]
review.reviewers = [{ focus = "error paths", effort = "high" }]
skills.state = { tdd = "always" }

[presets.mine.providers.acme]
backend = "openai"
extra_headers = { X-Api-Key = "secret-header" }
extra_query = { code = "secret-query" }
extra_body = { key = "secret-body" }

[presets.mine.mcp.servers.docs]
url = "https://docs.example/mcp?key=secret-url"

[presets.mine.mcp.servers.local]
command = ["srv", "--stdio"]
env = { TOKEN = "secret-env" }
""",
        encoding="utf-8",
    )
    assert _run(["config", "presets"]) == 0
    out = capsys.readouterr().out
    builtin, _, mine = out.partition("\nmine ")
    assert '{ focus = "' in builtin and "***" not in builtin
    for shown in (
        'review.reviewers = [{ focus = "error paths", effort = "high" }]',
        'skills.state.tdd = "always"',
        'providers.acme.backend = "openai"',
        'mcp.servers.local.command = ["srv", "--stdio"]',
        # What is masked still has its name.
        'providers.acme.extra_headers.X-Api-Key = "***"',
        'providers.acme.extra_query.code = "***"',
        'providers.acme.extra_body.key = "***"',
        'mcp.servers.docs.url = "***"',
        # No setting, so nothing says that its value is safe.
        'mcp.servers.local.env.TOKEN = "***"',
    ):
        assert f"  {shown}\n" in mine
    assert "secret-" not in out


# --- repo target ------------------------------------------------------------


# --- add / remove (list fields) ---------------------------------------------


def test_repo_list_edits_keep_values_inherited_from_global(iso: pathlib.Path) -> None:
    assert _run(["config", "set", "sandbox.hosts", '["one.example", "two.example"]']) == 0

    assert _run(["config", "add", "--repo", "sandbox.hosts", "three.example"]) == 0
    repo = tomllib.loads((paths.state_dir(iso) / "config.toml").read_text(encoding="utf-8"))
    assert repo["sandbox"]["hosts"] == [
        "one.example",
        "two.example",
        "three.example",
    ]

    assert _run(["config", "remove", "--repo", "sandbox.hosts", "one.example"]) == 0
    repo = tomllib.loads((paths.state_dir(iso) / "config.toml").read_text(encoding="utf-8"))
    assert repo["sandbox"]["hosts"] == [
        "two.example",
        "three.example",
    ]


# --- machine [config] overlay target ----------------------------------------


def _machine_file(tmp_path: pathlib.Path) -> pathlib.Path:
    p = tmp_path / "demo.asm.toml"
    p.write_text(
        '[machine]\nname = "demo"\nentry = "s"\n\n[states.s]\nkind = "terminal"\noutcome = "ok"\n',
        encoding="utf-8",
    )
    return p


def test_machine_overlay_set_and_get(iso: pathlib.Path, capsys: pytest.CaptureFixture[str]) -> None:
    mf = _machine_file(iso)
    # A non-security knob is fine in a machine overlay (review tuning).
    assert _run(["config", "set", "review.when", "verify_fail", "--machine-file", str(mf)]) == 0
    data = tomllib.loads(mf.read_text(encoding="utf-8"))
    assert data["config"] == {"review": {"when": "verify_fail"}}
    # The original machine tables survive the edit.
    assert data["machine"]["name"] == "demo"
    capsys.readouterr()
    assert _run(["config", "get", "review.when", "--machine-file", str(mf)]) == 0
    assert "[machine]" in capsys.readouterr().out


def test_config_show_reads_through_a_machine_overlay(
    iso: pathlib.Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """`config show` takes --machine-file like every other config verb."""
    mf = _machine_file(iso)
    assert _run(["config", "set", "review.when", "verify_fail", "--machine-file", str(mf)]) == 0
    capsys.readouterr()
    assert _run(["config", "show", "--machine-file", str(mf)]) == 0
    row = next(line for line in capsys.readouterr().out.splitlines() if "review.when" in line)
    assert "verify_fail" in row and "machine" in row, row
    assert _run(["config", "show", "review.when", "--machine-file", str(mf)]) == 0
    assert "verify_fail" in capsys.readouterr().out
    assert _refuse(["config", "show", "--machine-file", str(iso / "missing.asm.toml")]) == 2


def test_machine_overlay_refuses_a_config_widening_as_check_does(
    iso: pathlib.Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A value `machine check` would refuse is refused at the write, which leaves the file."""
    mf = _machine_file(iso)
    before = mf.read_text(encoding="utf-8")
    assert _run(["config", "set", "sandbox.protect_git", "off", "--machine-file", str(mf)]) == 2
    assert (
        "the machine's [config] sets sandbox.protect_git = \"off\", wider than your config's"
        ' "auto". Grant it in your own config (`agent6 config set --repo sandbox.protect_git off`,'
    ) in capsys.readouterr().err
    assert mf.read_text(encoding="utf-8") == before
    assert (
        _run(["config", "add", "sandbox.extra_read_paths", "/etc/ssl", "--machine-file", str(mf)])
        == 2
    )
    assert "`agent6 config add --repo sandbox.extra_read_paths /etc/ssl`" in capsys.readouterr().err
    assert mf.read_text(encoding="utf-8") == before
    # Any spelling of the key is the same write: the section whole, a quoted leaf.
    whole = ["config", "set", "sandbox", '{ protect_git = "off", network = "session" }']
    for spelled in (whole, ["config", "set", 'sandbox."protect_git"', "off"]):
        assert _run([*spelled, "--machine-file", str(mf)]) == 2
        assert 'the machine\'s [config] sets sandbox.protect_git = "off"' in capsys.readouterr().err
        assert mf.read_text(encoding="utf-8") == before


def test_machine_overlay_write_leaves_a_widening_the_file_already_held(
    iso: pathlib.Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Only the edit's own widening blocks it; one already in the file is `machine check`'s."""
    mf = _machine_file(iso)
    with mf.open("a", encoding="utf-8") as f:
        f.write('\n[config.sandbox]\nprotect_git = "off"\n')
    # Your own `ask`: under the default `auto` an `allow` is no wider at `full`.
    assert _run(["config", "set", "--repo", "sandbox.run_commands", "ask"]) == 0
    assert _run(["config", "set", "review.when", "verify_fail", "--machine-file", str(mf)]) == 0
    assert _run(["config", "set", "sandbox.run_commands", "deny", "--machine-file", str(mf)]) == 0
    assert _run(["config", "set", "sandbox.run_commands", "allow", "--machine-file", str(mf)]) == 2
    err = capsys.readouterr().err
    assert "sandbox.run_commands" in err and "sandbox.protect_git" not in err


def test_machine_overlay_takes_a_sandbox_value_within_the_operators(
    iso: pathlib.Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Narrowing is written, and so is a grant your own layers or `--config FILE` cover."""
    mf = _machine_file(iso)
    assert _run(["config", "set", "sandbox.run_commands", "deny", "--machine-file", str(mf)]) == 0
    assert _run(["config", "add", "--repo", "sandbox.extra_read_paths", "/srv/in"]) == 0
    sub = ["config", "set", "sandbox.extra_read_paths", '["/srv/in/sub"]', "--machine-file"]
    assert _run([*sub, str(mf)]) == 0
    ops = iso / "ops.toml"
    ops.write_text('[sandbox]\nextra_write_paths = ["/srv/out"]\n', encoding="utf-8")
    out = ["config", "add", "sandbox.extra_write_paths", "/srv/out", "--machine-file", str(mf)]
    assert _run(out) == 2
    assert "wider than your config's []" in capsys.readouterr().err
    assert _run(["--config", str(ops), *out]) == 0
    sandbox = tomllib.loads(mf.read_text(encoding="utf-8"))["config"]["sandbox"]
    assert sandbox == {
        "run_commands": "deny",
        "extra_read_paths": ["/srv/in/sub"],
        "extra_write_paths": ["/srv/out"],
    }


def test_machine_overlay_rejects_providers(iso: pathlib.Path) -> None:
    mf = _machine_file(iso)
    assert _run(["config", "set", "providers.x.kind", "anthropic", "--machine-file", str(mf)]) == 2


@pytest.mark.parametrize(
    "command",
    [
        ["config", "show"],
        ["config", "get", "mcp.enabled"],
        ["config", "fix"],
    ],
    ids=["show", "get", "fix"],
)
def test_machine_config_readers_refuse_a_hand_edited_protected_overlay(
    iso: pathlib.Path,
    capsys: pytest.CaptureFixture[str],
    command: list[str],
) -> None:
    machine = iso / "protected.asm.toml"
    machine.write_text("[config.mcp]\nenabled = true\n", encoding="utf-8")

    assert _refuse([*command, "--machine-file", str(machine)]) == 2
    err = capsys.readouterr().err
    assert "machine [config] overlays must not set mcp.*" in err
    assert "operator-only" in err


# --- egress endpoint wiring -------------------------------------------------


def test_config_fill_has_no_repo_flag(iso: pathlib.Path) -> None:
    """`config fill` has no --repo flag.

    Filling the repo layer would shadow the global config permanently, defeating the layering
    `config show` explains; the global fill resolves defaults plus global only.
    """
    with pytest.raises(SystemExit) as exc:
        _run(["config", "fill", "--repo"])
    assert exc.value.code == 2


def test_config_fill_serializes_against_a_concurrent_set(iso: pathlib.Path) -> None:
    """`config fill` holds the target's lock across load and publish.

    A concurrent `config set` blocks and lands after, so its value survives.
    """
    import threading
    import time
    from unittest import mock

    assert _run(["config", "set", "sandbox.memory_limit_mib", "512"]) == 0

    fill_holds_lock = threading.Event()
    release_fill = threading.Event()
    real_read = config_layer.filled_global
    results: dict[str, object] = {}

    def gated_read(repo_root: pathlib.Path) -> str:
        fill_holds_lock.set()  # reached inside `with locked_file(target)`
        release_fill.wait(timeout=5)
        return real_read(repo_root)

    def run_fill() -> None:
        with mock.patch.object(config_layer, "filled_global", gated_read):
            results["fill"] = _run(["config", "fill", "--force"])

    def run_set() -> None:
        fill_holds_lock.wait(timeout=5)
        results["set"] = _run(["config", "set", "sandbox.memory_limit_mib", "1234"])
        results["set_done"] = True

    tf = threading.Thread(target=run_fill)
    ts = threading.Thread(target=run_set)
    tf.start()
    ts.start()
    try:
        assert fill_holds_lock.wait(timeout=5)
        time.sleep(0.3)  # let the set reach (and block on) the target lock
        assert results.get("set_done") is None  # the set is queued behind fill
    finally:
        # Both end inside the test: one that outlived it would write with the restored environment.
        release_fill.set()
        tf.join()
        ts.join()
    assert results["fill"] == 0 and results["set"] == 0
    sandbox = _global_toml(iso)["sandbox"]
    assert isinstance(sandbox, dict)
    assert sandbox["memory_limit_mib"] == 1234  # the set survived


def test_unset_refuses_a_leaf_inside_an_undeclared_table(
    iso: pathlib.Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Unset refuses a leaf inside an undeclared table, as set refuses it and fix reports it.

    The shape: `sandbox.protect_git = "off"` written as a dotted top-level key.
    """
    (iso / "g" / "agent6").mkdir(parents=True, exist_ok=True)
    cfg = iso / "g" / "agent6" / "config.toml"
    cfg.write_text('sandbox.protect_git = "off"\n', encoding="utf-8")
    rc = _refuse(["config", "unset", "sandbox.protect_git"])
    assert rc == 2
    assert "cannot be unset on its own" in capsys.readouterr().err
    # The file is untouched: nothing was silently dropped or rewritten.
    assert cfg.read_text(encoding="utf-8") == 'sandbox.protect_git = "off"\n'


def test_add_rejects_a_value_masked_by_a_higher_layer(
    iso: pathlib.Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """`config add` checks the whole new list as `config set` does.

    Under a masking repo overlay too.
    """
    assert _run(["config", "set", "--repo", "sandbox.hosts", '["ok.example"]']) == 0
    capsys.readouterr()
    rc = _refuse(["config", "add", "sandbox.hosts", "5"])
    assert rc == 2
    assert "hosts" in capsys.readouterr().err
    gcfg = iso / "g" / "agent6" / "config.toml"
    assert not gcfg.is_file() or "5" not in gcfg.read_text(encoding="utf-8")


def test_add_refuses_a_host_entry_that_is_not_a_host(
    iso: pathlib.Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A URL in the host list matched nothing and said nothing; the refusal quotes it."""
    assert _refuse(["config", "add", "sandbox.hosts", "https://pypi.org"]) == 2
    err = capsys.readouterr().err
    assert "sandbox.hosts" in err
    assert "'https://pypi.org' is not a host" in err
    assert not (iso / "g" / "agent6" / "config.toml").is_file()


def test_set_warns_when_another_layer_is_still_broken(
    iso: pathlib.Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A valid write over a config broken in another layer lands.

    Exits 0 and warns with that error.
    """
    (iso / "g" / "agent6").mkdir(parents=True, exist_ok=True)
    (iso / "g" / "agent6" / "config.toml").write_text('[cli]\ninput = "x"\n', encoding="utf-8")
    rc = _run(["config", "set", "--repo", "sandbox.protect_git", "off"])
    assert rc == 0
    assert "a value this edit did not write" in capsys.readouterr().err


def test_get_honours_the_global_config_flag(
    iso: pathlib.Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """`--config FILE` reaches `config get`, so `get` and `show` agree about the same leaf."""
    explicit = iso / "x.toml"
    explicit.write_text("[review]\ninterval_turns = 77\n", encoding="utf-8")
    assert _run(["--config", str(explicit), "config", "get", "review.interval_turns"]) == 0
    out = capsys.readouterr().out
    assert "review.interval_turns = 77" in out
    assert f"[flag ({explicit})]" in out


def test_get_refuses_a_missing_global_config_file(iso: pathlib.Path) -> None:
    """`get` refuses a missing `--config` file, as `show` does.

    Instead of answering from defaults.
    """
    assert (
        _refuse(["--config", str(iso / "nope.toml"), "config", "get", "review.interval_turns"]) == 2
    )


@pytest.mark.parametrize(
    "command",
    [
        ("add", "harness.verify.command", "test"),
        ("fix",),
        ("get", "review.interval_turns"),
        ("remove", "harness.verify.command", "test"),
        ("set", "budget.max_usd", "1"),
        ("show",),
        ("unset", "budget.max_usd"),
    ],
    ids=lambda command: command[0],
)
@pytest.mark.parametrize("path", ["nosuch.asm.toml", "nodir/m.asm.toml", "link.asm.toml"])
def test_every_verb_refuses_a_machine_file_that_does_not_exist(
    iso: pathlib.Path, capsys: pytest.CaptureFixture[str], command: tuple[str, ...], path: str
) -> None:
    """`set` and `add` wrote a new file at a mistyped path, a `[config]` table without a machine."""
    (iso / "link.asm.toml").symlink_to(iso / "gone.asm.toml")
    before = sorted(iso.rglob("*"))
    assert _refuse(["config", *command, "--machine-file", str(iso / path)]) == 2
    assert capsys.readouterr() == (
        "",
        f"ERROR: no such machine file: {iso / path}; create one with"
        ' `agent6 machine create "TASK"`\n',
    )
    assert sorted(iso.rglob("*")) == before


def test_a_machine_file_that_is_not_yet_whole_takes_a_key(iso: pathlib.Path) -> None:
    """The author finishes the machine by hand, so an edit asks for no more than the file."""
    machine = iso / "draft.asm.toml"
    machine.write_text('machine = "draft"\n', encoding="utf-8")
    assert _run(["config", "set", "budget.max_usd", "1", "--machine-file", str(machine)]) == 0
    add = ["config", "add", "harness.verify.command", "test", "--machine-file", str(machine)]
    assert _run(add) == 0
    assert tomllib.loads(machine.read_text(encoding="utf-8")) == {
        "machine": "draft",
        "config": {"budget": {"max_usd": 1}, "harness": {"verify": {"command": ["test"]}}},
    }


def test_set_refuses_a_machine_file_holding_a_protected_table(
    iso: pathlib.Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """`set` refuses a machine file holding a protected table, as get, show and fix do."""
    machine = iso / "protected.asm.toml"
    text = "[config.mcp]\nenabled = true\n"
    machine.write_text(text, encoding="utf-8")

    argv = ["config", "set", "harness.max_turns", "3", "--machine-file", str(machine)]
    assert _refuse(argv) == 2
    assert "operator-only" in capsys.readouterr().err
    assert machine.read_text(encoding="utf-8") == text


def test_a_provider_leaf_error_names_every_valid_value(
    iso: pathlib.Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A provider leaf error names every valid value of the `backend` discriminator."""
    assert _run(["config", "set", "providers.p.backend", "nonsense"]) == 2
    err = capsys.readouterr().err
    assert "anthropic" in err
    assert "openai" in err


def test_an_unreadable_config_refuses_rather_than_crashing(iso: pathlib.Path) -> None:
    """A root-owned config after a sudo run is refused as the operator's file.

    A crash report.
    """
    gdir = iso / "g" / "agent6"
    gdir.mkdir(parents=True, exist_ok=True)
    cfg = gdir / "config.toml"
    cfg.write_text("[review]\ninterval_turns = 7\n", encoding="utf-8")
    cfg.chmod(0o000)
    try:
        assert _refuse(["config", "show"]) == 2
    finally:
        cfg.chmod(0o600)


_CRASH_MARKERS = ("unexpected", "full traceback", "report this")


@pytest.mark.parametrize(
    "argv",
    [
        ["config", "set", "harness.max_turns", "7"],
        ["config", "unset", "review.interval_turns"],
        ["config", "add", "sandbox.allow_urls", "https://example.com"],
        ["config", "remove", "sandbox.allow_urls", "https://example.com"],
    ],
    ids=["set", "unset", "add", "remove"],
)
def test_write_commands_refuse_an_unreadable_target(
    iso: pathlib.Path, capsys: pytest.CaptureFixture[str], argv: list[str]
) -> None:
    """Write commands refuse an unreadable target as the readers do."""
    gdir = iso / "g" / "agent6"
    gdir.mkdir(parents=True, exist_ok=True)
    cfg = gdir / "config.toml"
    cfg.write_text("[review]\ninterval_turns = 7\n", encoding="utf-8")
    cfg.chmod(0o000)
    try:
        assert _refuse(argv) == 2
    finally:
        cfg.chmod(0o600)
    err = capsys.readouterr().err
    assert err.startswith("ERROR: ")
    assert "config.toml" in err
    assert not any(marker in err for marker in _CRASH_MARKERS)


def test_a_write_command_bug_still_crash_reports(
    iso: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """An unexpected exception inside `config set` keeps the crash report at exit 1."""

    def _boom(*_a: object, **_k: object) -> None:
        raise RuntimeError("kaboom")

    monkeypatch.setattr(io, "upsert_leaf_text", _boom)
    monkeypatch.delenv("AGENT6_DEBUG", raising=False)
    assert _refuse(["config", "set", "harness.max_turns", "7"]) == 1
    err = capsys.readouterr().err
    assert "unexpected RuntimeError" in err
    tb_line = next(line for line in err.splitlines() if "full traceback:" in line)
    pathlib.Path(tb_line.split("full traceback:", 1)[1].strip()).unlink()


def test_set_of_an_unserializable_cli_value_refuses(
    iso: pathlib.Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A value the writer cannot serialize (`2024-01-01`, a TOML date) is a refusal, not a crash."""
    assert _refuse(["config", "set", "harness.max_turns", "2024-01-01"]) == 2
    err = capsys.readouterr().err
    assert err.startswith("ERROR: ")
    assert not any(marker in err for marker in _CRASH_MARKERS)


def test_commit_trailer_validates_placeholders_and_shape(
    iso: pathlib.Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """[git.commit].trailer takes a trailer line with {model} as its one placeholder.

    An unknown placeholder or a shapeless string is refused at config set, not at commit time.
    """
    assert _run(["config", "set", "git.commit.trailer", "Assisted-by: agent6:{model}"]) == 0
    capsys.readouterr()
    assert _refuse(["config", "set", "git.commit.trailer", "Assisted-by: {agent}"]) == 2
    assert "agent" in capsys.readouterr().err
    assert _refuse(["config", "set", "git.commit.trailer", "By: {model} ({role})"]) == 2
    assert "role" in capsys.readouterr().err
    assert _refuse(["config", "set", "git.commit.trailer", "no trailer shape"]) == 2
    assert "Key: value" in capsys.readouterr().err


def test_checkpoint_style_refuses_combine(
    iso: pathlib.Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """The checkpoint style refuses `combine`, git's own squash message, while squash accepts it."""
    assert _run(["config", "set", "git.commit.squash_message", "combine"]) == 0
    assert _refuse(["config", "set", "git.commit.checkpoint_message", "combine"]) == 2


def test_coauthor_is_gone(iso: pathlib.Path, capsys: pytest.CaptureFixture[str]) -> None:
    """Replaced by the trailer format string; no migration, pre-1.0."""
    assert _refuse(["config", "set", "git.commit.coauthor", "A <a@b>"]) == 2
    assert "trailer" in capsys.readouterr().err  # the did-you-mean points at it


def test_the_paired_compaction_thresholds_are_settable_together(iso: pathlib.Path) -> None:
    """The paired compaction thresholds move together in one validated inline-table upsert."""
    inline = "{ drop_at_chars = 200000, summarize_at_chars = 400000 }"
    assert _run(["config", "set", "compaction", inline]) == 0
    ctx = _global_toml(iso)["compaction"]
    assert isinstance(ctx, dict)
    assert ctx == {"drop_at_chars": 200000, "summarize_at_chars": 400000}


def test_setting_one_threshold_names_the_command_that_works(
    iso: pathlib.Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Setting one threshold alone refuses and names the inline-table command that works."""
    assert _refuse(["config", "set", "compaction.drop_at_chars", "200000"]) == 2
    err = capsys.readouterr().err
    assert "config set compaction '{ drop_at_chars =" in err
    assert "summarize_at_chars =" in err


def _fill_and_read(iso: pathlib.Path) -> dict[str, object]:
    assert _run(["config", "fill", "--force"]) == 0
    return _global_toml(iso)


def test_fill_never_bakes_the_repo_layer_into_the_global_config(iso: pathlib.Path) -> None:
    """Fill writes the global file from defaults plus global, never this repo's overrides."""
    assert _run(["config", "set", "--repo", "sandbox.memory_limit_mib", "4321"]) == 0
    filled = _fill_and_read(iso)
    assert filled["agent6"] == {"config_version": 1, "preset": "none"}
    sandbox = filled["sandbox"]
    assert isinstance(sandbox, dict)
    assert sandbox["memory_limit_mib"] != 4321, "the repo layer leaked into the global config"


def test_fill_keeps_the_preset_selector_and_does_not_bake_its_effects(iso: pathlib.Path) -> None:
    """Fill keeps a selected preset selected and does not bake its effects."""
    assert _run(["config", "set", "agent6.preset", "no_review"]) == 0
    filled = _fill_and_read(iso)
    assert filled["agent6"] == {"config_version": 1, "preset": "no_review"}, "the selector went"
    review = filled["review"]
    assert isinstance(review, dict)
    # The fill keeps the default; the preset applies on load.
    from agent6.config import model as config_model

    assert review["when"] == config_model.Config().review.when


def test_fill_keeps_authored_preset_bodies(iso: pathlib.Path) -> None:
    (iso / "g" / "agent6").mkdir(parents=True, exist_ok=True)
    (iso / "g" / "agent6" / "config.toml").write_text(
        "[presets.myteam.review]\nconcurrency = 2\n", encoding="utf-8"
    )
    filled = _fill_and_read(iso)
    presets = filled["presets"]
    assert isinstance(presets, dict)
    assert "myteam" in presets


def test_config_path_lists_every_directory_agent6_writes_to(
    iso: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """`config path` lists the config, repo and secrets files plus every directory agent6 writes to.

    Four XDG bases each holding a different thing is correct and unguessable.
    """
    monkeypatch.setenv("XDG_STATE_HOME", str(iso / "st"))
    monkeypatch.setenv("XDG_DATA_HOME", str(iso / "dt"))
    monkeypatch.setenv("XDG_CACHE_HOME", str(iso / "ch"))
    assert _run(["config", "path"]) == 0
    out = capsys.readouterr().out
    for label in ("global config", "repo config", "secrets", "config dir", "cache"):
        assert f"{label}" in out
    assert str(iso / "st") in out  # state base
    assert str(paths.state_dir(iso)) in out  # this repo's own dir
    assert str(iso / "dt" / "agent6" / "skills") in out
    assert str(iso / "ch") in out


def test_top_level_help_names_the_directories(
    iso: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """`agent6 --help` ends with the four XDG dirs, resolved, and points at `config path`."""
    monkeypatch.setenv("XDG_STATE_HOME", str(iso / "st"))
    monkeypatch.setenv("XDG_DATA_HOME", str(iso / "dt"))
    monkeypatch.setenv("XDG_CACHE_HOME", str(iso / "ch"))
    with pytest.raises(SystemExit) as exc:
        _run(["--help"])
    assert exc.value.code == 0
    out = capsys.readouterr().out
    assert "directories" in out
    assert str(iso / "g") in out and str(iso / "st") in out
    assert str(iso / "dt") in out and str(iso / "ch") in out
    assert "agent6 config path" in out


def test_a_preset_leaf_with_a_valid_sibling_can_be_changed(iso: pathlib.Path) -> None:
    config = iso / "g" / "agent6" / "config.toml"
    config.parent.mkdir(parents=True, exist_ok=True)
    config.write_text(
        "[presets.demo.compaction]\ndrop_at_chars = 100000\nsummarize_at_chars = 200000\n",
        encoding="utf-8",
    )

    assert _run(["config", "set", "presets.demo.compaction.drop_at_chars", "120000"]) == 0
    presets = _global_toml(iso)["presets"]
    assert isinstance(presets, dict)
    assert presets["demo"]["compaction"] == {
        "drop_at_chars": 120000,
        "summarize_at_chars": 200000,
    }


def test_a_preset_leaf_is_validated_and_has_an_inverse(
    iso: pathlib.Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A preset leaf is validated on set, seen by fix and removable by unset.

    An invalid `presets.demo.sandbox.network` otherwise surfaces only at `run --preset demo`.
    """
    assert _run(["config", "set", "presets.demo.sandbox.network", "banana"]) == 2
    assert "sandbox.network" in capsys.readouterr().err
    assert _run(["config", "set", "presets.demo.sandbox.nosuch", "1"]) == 2
    capsys.readouterr()
    assert _run(["config", "set", "presets.demo.sandbox.network", "host"]) == 0
    capsys.readouterr()
    assert _run(["config", "get", "presets.demo.sandbox.network"]) == 0
    assert "host" in capsys.readouterr().out
    assert _run(["config", "unset", "presets.demo.sandbox.network"]) == 0
    capsys.readouterr()
    assert _run(["config", "get", "presets.demo.sandbox.network"]) == 0
    assert "unset" in capsys.readouterr().out


_NO_NETWORK = "sandbox.network: Input should be 'auto', 'session', 'listed' or 'host'"
_ROLE_NAME = (
    "role name 'a/b' is not valid (start with an ASCII letter, then use only ASCII letters,"
    " digits, '-', '_')."
)
_NO_SELECTOR = "presets.x.agent6.preset: a preset cannot name another preset"


def _at_each_depth(key: str, value: str) -> Iterator[tuple[str, str]]:
    """Yield a write, then the same write at the key of each table that its table holds alone."""
    yield key, value
    held = io.parse_cli_value(value)
    while json_shape.is_object(held) and len(held) == 1:
        ((name, held),) = held.items()
        key = io.render_key((*io.split_key(key), name))
        if json_shape.is_object(held):
            yield key, io.format_toml_value(held)


@pytest.mark.parametrize(
    ("key", "value", "said"),
    [
        (
            "presets.x",
            '{ harness = { parallel = { judges = ["0"] } } }',
            "harness.parallel.judges: parallel child count must be >= 1",
        ),
        (
            "presets.x",
            "{ nosuch = { a = 1 } }",
            "unknown config key 'nosuch' (see `agent6 config show`)",
        ),
        ("presets.x", '{ sandbox = { network = "banana" } }', _NO_NETWORK),
        ("presets.x", '{ models = { "a/b" = { model = "p/q" } } }', _ROLE_NAME),
        ("presets", '{ x = { sandbox = { network = "banana" } } }', _NO_NETWORK),
        ("presets.x", "5", "presets.x: must be a table, got int"),
        ("presets", "{ x = 5 }", "presets.x: must be a table, got int"),
        ("presets", "5", "presets: must be a table, got int"),
        ("presets", "review", "presets: must be a table, got str"),
        ("presets.x", '{ agent6 = { preset = "review" } }', _NO_SELECTOR),
        ("presets.x.agent6", '{ preset = "review" }', _NO_SELECTOR),
        ("presets.x.agent6.preset", "review", _NO_SELECTOR),
        # A preset can have the name of a section.
        (
            "presets",
            '{ agent6 = { preset = "review" } }',
            "unknown config key 'preset': moved config key; use agent6.preset",
        ),
        # A key after a valid one.
        (
            "presets.x",
            '{ review = { concurrency = 2 }, sandbox = { network = "banana" } }',
            _NO_NETWORK,
        ),
        # A key of an entry that another layer has to complete, and entries that none can.
        (
            "presets.x",
            '{ providers = { acme = { base_url = "h.example/v1" } } }',
            "providers.acme.base_url: base_url 'h.example/v1' must start with http:// or https://",
        ),
        (
            "presets.x",
            '{ providers = { acme = { backend = "nope" } } }',
            write_validation.provider_field_error("providers.acme.backend", "backend", "nope"),
        ),
        (
            "presets.x",
            '{ mcp = { servers = { s = { command = ["a"], url = "https://h.example/x" } } } }',
            "mcp.servers.s: set exactly one of `command` (spawn) or `url` (connect)",
        ),
        # A key of an entry, where the value of that key is a table.
        (
            "presets.x",
            '{ mcp = { servers = { s = { url = "https://h.example", sandbox = {} } } } }',
            "mcp.servers.s.sandbox: a [sandbox] block confines a server agent6 spawns; a `url` one"
            " is your own process, so confine it where you start it",
        ),
        (
            "presets.x",
            '{ providers = { acme = { backend = "openai", base_url = { a = 1 } } } }',
            "providers.acme: Input should be a valid string",
        ),
        (
            "presets.x",
            '{ providers = { acme = { extra_headers = { "a b" = "c" } } } }',
            "providers.acme.extra_headers: extra_headers: 'a b' is not a valid header name",
        ),
        (
            "presets.x",
            '{ models = { worker = { provider = "p", model = "v/m" } } }',
            "models.worker: [models.worker] provider and model are one setting now:"
            ' model = "p/v/m"',
        ),
    ],
)
def test_a_preset_written_as_a_table_is_refused_as_its_key_alone_is(
    iso: pathlib.Path, capsys: pytest.CaptureFixture[str], key: str, value: str, said: str
) -> None:
    """Each was written with exit 0, and selecting the preset then failed.

    A provider written one table deeper got the validation library's text on a discriminator.
    """
    gcfg = iso / "g" / "agent6" / "config.toml"
    gcfg.parent.mkdir(parents=True)
    before = "# mine\n[presets.kept.review]\nconcurrency = 2\n"
    gcfg.write_text(before, encoding="utf-8")
    for at, table in _at_each_depth(key, value):
        assert _run(["config", "set", at, table]) == 2, at
        assert capsys.readouterr() == ("", f"ERROR: {said}\n"), at
        assert gcfg.read_text(encoding="utf-8") == before


@pytest.mark.parametrize(
    "body",
    [
        "{}",
        '{ sandbox = { network = "host" }, review = { reviewers = [{ focus = "tests" }] } }',
        "{ agent6 = { config_version = 1 } }",
        # Another layer can hold the model, the backend, the URL, and the command or the URL.
        '{ models = { worker = { effort = "high" } } }',
        '{ providers = { acme = { base_url = "https://h.example/v1" } } }',
        '{ providers = { acme = { backend = "responses" } } }',
        "{ mcp = { servers = { s = { enabled = false } } } }",
    ],
)
def test_a_preset_written_as_a_table_can_lack_what_another_layer_holds(
    iso: pathlib.Path, body: str
) -> None:
    """The provider and the MCP server were refused where they were written one table deeper."""
    for key, table in _at_each_depth("presets.x", body):
        (iso / "g" / "agent6" / "config.toml").unlink(missing_ok=True)
        assert _run(["config", "set", key, table]) == 0, key
        assert _global_toml(iso) == {"presets": {"x": tomllib.loads(f"value = {body}")["value"]}}


@pytest.mark.parametrize(
    ("body", "held"),
    [
        (
            "{ compaction = { drop_at_chars = 200000 } }",
            "[compaction]\ndrop_at_chars = 100000\nsummarize_at_chars = 400000\n",
        ),
        ('{ web = { host = "0.0.0.0" } }', "[web]\nallow_non_loopback = true\n"),
    ],
)
def test_a_preset_whose_rule_another_layer_completes_is_written(
    iso: pathlib.Path, capsys: pytest.CaptureFixture[str], body: str, held: str
) -> None:
    """A rule over two keys refused the preset, which loads: the config holds the other key.

    Where no layer holds it the preset does not load, and the key gets its own refusal.
    """
    writes = list(_at_each_depth("presets", f"{{ x = {body} }}"))
    (section,) = tomllib.loads(f"value = {body}")["value"]
    assert [key for key, _ in writes] == ["presets", "presets.x", f"presets.x.{section}"]
    for key, table in writes:
        assert _run(["config", "set", key, table]) == 2, key
        assert capsys.readouterr().err.startswith(f"ERROR: {section}."), key
    gcfg = iso / "g" / "agent6" / "config.toml"
    gcfg.parent.mkdir(parents=True, exist_ok=True)
    for key, table in writes:
        gcfg.write_text(held, encoding="utf-8")
        assert _run(["config", "set", key, table]) == 0, key
        assert _run(["config", "set", "agent6.preset", "x"]) == 0, key


def test_the_repo_preset_completes_a_table_of_the_global_one_and_hides_no_refusal(
    iso: pathlib.Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """The repo's body of a preset hid a refused key of the global one, which was then written."""
    rcfg = paths.repo_config_path(iso)
    rcfg.parent.mkdir(parents=True, exist_ok=True)
    rcfg.write_text('[presets.x.sandbox]\nnetwork = "host"\n', encoding="utf-8")
    for key, table in _at_each_depth("presets", '{ x = { sandbox = { network = "banana" } } }'):
        assert _run(["config", "set", key, table]) == 2, key
        assert capsys.readouterr() == ("", f"ERROR: {_NO_NETWORK}\n"), key
    rcfg.write_text("[presets.x.web]\nallow_non_loopback = true\n", encoding="utf-8")
    for key, table in _at_each_depth("presets", '{ x = { web = { host = "0.0.0.0" } } }'):
        (iso / "g" / "agent6" / "config.toml").unlink(missing_ok=True)
        assert _run(["config", "set", key, table]) == 0, key


def test_a_single_key_of_a_preset_is_refused_whatever_the_config_holds(
    iso: pathlib.Path, capsys: pytest.CaptureFixture[str]
) -> None:
    gcfg = iso / "g" / "agent6" / "config.toml"
    gcfg.parent.mkdir(parents=True)
    held = "[web]\nallow_non_loopback = true\n"
    gcfg.write_text(held, encoding="utf-8")
    assert _run(["config", "set", "presets.x.web.host", "0.0.0.0"]) == 2
    assert capsys.readouterr().err.startswith("ERROR: web.host: [web].host = '0.0.0.0' is not")
    assert gcfg.read_text(encoding="utf-8") == held


def test_config_fix_reports_an_entry_it_cannot_auto_remove(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """`config fix` says when an entry is not a leaf it can drop and exits non-zero."""
    from agent6.ui.cli import entry

    gpath = paths.global_config_path()
    gpath.parent.mkdir(parents=True, exist_ok=True)
    gpath.write_text('[agent6]\npreset = "nope"\n', encoding="utf-8")
    monkeypatch.chdir(tmp_path)

    assert entry.main(["config", "fix"]) == 2
    err = capsys.readouterr().err
    assert "not an auto-removable entry" in err and "nope" in err


def test_nonempty_mapping_stays_gettable_and_unsettable(
    iso: pathlib.Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A mapping can be set, inspected per entry and unset as a whole table."""
    assert _run(["config", "set", "providers.demo.backend", "openai"]) == 0
    assert (
        _run(
            [
                "config",
                "set",
                "providers.demo.extra_body",
                '{ route = { order = ["fast", "cheap"] } }',
            ]
        )
        == 0
    )
    capsys.readouterr()

    assert _run(["config", "get", "providers.demo.extra_body"]) == 0
    assert _run(["config", "show", "providers.demo.extra_body"]) == 0
    assert "providers.demo.extra_body.route" in capsys.readouterr().out
    assert _run(["config", "unset", "providers.demo.extra_body"]) == 0
    providers = _global_toml(iso)["providers"]
    assert isinstance(providers, dict)
    demo = providers["demo"]
    assert isinstance(demo, dict)
    assert "extra_body" not in demo


@pytest.mark.parametrize(
    ("target", "key", "first", "second"),
    [
        (target, key, first, second)
        for target in ("global", "repo", "machine")
        for key, first, second in (
            ("skills.state", '"disabled"', '"always"'),
            ("providers.demo.extra_headers", '"secret"', '"other"'),
            ("providers.demo.extra_query", '"secret"', '"other"'),
            ("providers.demo.extra_body", "{ nested = { enabled = true } }", "[1, 2]"),
        )
        if target != "machine" or key == "skills.state"
    ],
)
def test_mapping_entries_can_be_read_written_and_unset(
    iso: pathlib.Path,
    capsys: pytest.CaptureFixture[str],
    target: str,
    key: str,
    first: str,
    second: str,
) -> None:
    """Entry reads and removals preserve siblings in global, repo and machine mappings."""
    machine = _machine_file(iso)
    flags = (
        ["--machine-file", str(machine)]
        if target == "machine"
        else ["--repo"]
        if target == "repo"
        else []
    )
    read_flags = flags if target == "machine" else []
    path = (
        machine
        if target == "machine"
        else paths.repo_config_path(iso)
        if target == "repo"
        else paths.global_config_path()
    )
    prefix = "config." if target == "machine" else ""
    if key.startswith("providers."):
        assert _run(["config", "set", *flags, "providers.demo.backend", "openai"]) == 0
    assert _run(["config", "set", *flags, f"{key}.alpha", first]) == 0
    assert _run(["config", "set", *flags, f"{key}.beta", second]) == 0
    capsys.readouterr()
    assert _run(["config", "get", *read_flags, f"{key}.alpha"]) == 0
    assert f"{key}.alpha = " in capsys.readouterr().out
    assert _run(["config", "unset", *flags, f"{key}.alpha"]) == 0
    assert io.read_toml_leaf(io.read_toml_file(path), prefix + key) == {
        "beta": io.parse_cli_value(second)
    }
    assert _run(["config", "unset", *flags, key]) == 0
    assert io.read_toml_leaf(io.read_toml_file(path), prefix + key) is None


def test_mapping_writes_name_only_the_overridden_entries(
    iso: pathlib.Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """CLI set and unset report a repo override for the entry or its whole mapping."""
    assert _run(["config", "set", "--repo", "skills.state.alpha", '"enabled"']) == 0
    for key, value in (
        ("skills.state.alpha", '"disabled"'),
        ("skills.state", '{ alpha = "disabled", beta = "always" }'),
    ):
        capsys.readouterr()
        assert _run(["config", "set", key, value]) == 0
        assert "note: the repo config overrides skills.state.alpha;" in capsys.readouterr().out
        assert _run(["config", "unset", key]) == 0
        assert "note: the repo config overrides skills.state.alpha;" in capsys.readouterr().out
    assert _run(["config", "set", "skills.state.beta", '"disabled"']) == 0
    assert "note:" not in capsys.readouterr().out


_MACHINE = (
    'machine = "m"\nversion = 1\ninitial = "s"\n'
    "[budget]\nmax_usd = 1.0\nmax_transitions = 10\n"
    '[states.s]\nkind = "terminal"\nstatus = "ok"\nreason = "done"\n'
)


def _files(*roots: pathlib.Path) -> dict[pathlib.Path, tuple[int, bytes]]:
    """Return the mtime and bytes of every file under the roots."""
    files = [p for root in roots for p in sorted(root.rglob("*")) if p.is_file()]
    return {path: (path.stat().st_mtime_ns, path.read_bytes()) for path in files}


def _backdated(*roots: pathlib.Path) -> dict[pathlib.Path, tuple[int, bytes]]:
    """Return `_files` after setting each mtime to a time no write gives."""
    for path in _files(*roots):
        os.utime(path, ns=(10**9, 10**9))
    return _files(*roots)


@pytest.mark.parametrize(
    ("setup", "refused"),
    [
        (["set", "models.worker.effort", "high"], ["set", "--", "models.worker.effort", ""]),
        (
            ["set", "--repo", "sandbox.run_commands", "allow"],
            ["set", "--repo", "sandbox.run_commands", "bogus"],
        ),
        ([], ["set", "--machine-file", "m.asm.toml", "sandbox.run_commands", "bogus"]),
        ([], ["set", "harness.metric.command", '["true"]']),
        (
            [],
            ["set", "--repo", "harness.metric", '{ command = ["true"] }'],
        ),
        ([], ["set", "--machine-file", "m.asm.toml", "harness.metric.goal", "minimize"]),
        (
            ["set", "sandbox.hosts", '["ok.example"]'],
            ["add", "sandbox.hosts", "5"],
        ),
        ([], ["add", "--machine-file", "m.asm.toml", "sandbox.hosts", "5"]),
        ([], ["add", "sandbox.hosts", "https://pypi.org"]),
        (
            ["set", "sandbox.hosts", '["*"]'],
            ["add", "--machine-file", "m.asm.toml", "sandbox.hosts", "pypi.org:443"],
        ),
    ],
)
def test_a_refused_config_edit_writes_nothing(
    iso: pathlib.Path, setup: list[str], refused: list[str]
) -> None:
    """A refused edit leaves every file's bytes and mtime.

    The writer published the edit, validated it and rolled it back, so the mtime moved.
    """
    (iso / "m.asm.toml").write_text(_MACHINE, encoding="utf-8")
    if setup:
        assert _run(["config", *setup]) == 0
    roots = (iso, paths.state_dir(iso))
    before = _backdated(*roots)
    assert _refuse(["config", *refused]) == 2
    assert _files(*roots) == before


def test_a_refused_config_fix_writes_nothing(iso: pathlib.Path) -> None:
    """A fix that cannot carve its entry out of an inline table leaves the file as it was."""
    gcfg = iso / "g" / "agent6" / "config.toml"
    gcfg.parent.mkdir(parents=True)
    gcfg.write_text('sandbox = { run_commands = "bogus" }\n', encoding="utf-8")
    before = _backdated(iso)
    assert _refuse(["config", "fix"]) == 2
    assert _files(iso) == before


def test_fix_removes_the_metric_from_a_machine_overlay(iso: pathlib.Path) -> None:
    machine = _machine_file(iso)
    with machine.open("a", encoding="utf-8") as out:
        out.write('\n[config.harness.metric]\ncommand = ["true"]\n')
    assert _run(["config", "fix", "--machine-file", str(machine)]) == 0
    assert "harness.metric" not in machine.read_text()


_EXTRA_BODY = '[providers.p]\nbackend = "{}"\n\n[providers.p.extra_body]\n{}\ntemperature = 0.7\n'
_CODE_FLOW = (
    '[providers.p]\nbackend = "openai"\n\n[providers.p.oauth]\nissuer = "https://id.example"\n'
    'client_id = "c"\nauthorization_endpoint = "https://id.example/auth"\n'
    'token_endpoint = "https://id.example/token"\n\n[providers.p.oauth.authorization_params]\n'
)
_HEADERS = '[providers.p]\nbackend = "{}"\n\n[providers.p.extra_headers]\n{}X-Good = "y"\n'


@pytest.mark.parametrize(
    ("before", "removed", "kept"),
    [
        (
            '[notify]\non_complete = ["x"]\ntimeout_s = 5.0\n',
            'notify.on_complete = ["x"]',
            {"notify": {"timeout_s": 5.0}},
        ),
        (
            '[machine]\nallowed_env = ["HOME"]\n\n[machine.notify]\non_event = ["x"]\n',
            "[machine.notify]",
            {"machine": {"allowed_env": ["HOME"]}},
        ),
        (
            '[mcp.servers."bad name"]\ncommand = ["x"]\n\n[mcp.servers.good]\ncommand = ["y"]\n',
            '[mcp.servers."bad name"]',
            {"mcp": {"servers": {"good": {"command": ["y"]}}}},
        ),
    ],
)
def test_fix_drops_the_refused_key_of_a_table_and_keeps_its_siblings(
    iso: pathlib.Path,
    capsys: pytest.CaptureFixture[str],
    before: str,
    removed: str,
    kept: dict[str, object],
) -> None:
    """One refused key of a table-valued setting dropped the whole table, valid keys with it."""
    gcfg = iso / "g" / "agent6" / "config.toml"
    gcfg.parent.mkdir(parents=True)
    gcfg.write_text(before, encoding="utf-8")
    assert _run(["config", "fix"]) == 0
    out = capsys.readouterr().out
    assert f"Removed {removed}" in out
    assert "s3cret" not in out
    assert _global_toml(iso) == kept


_MCP = '[mcp.servers.s]\ncommand = ["x"]\nenabled = false\n\n'


@pytest.mark.parametrize(
    ("before", "at", "kept"),
    [
        (
            '[sandbox]\nrun_commands = "allow"\nextra_read_paths = ["{iso}/g/agent6"]\n',
            ("sandbox.extra_read_paths",),
            {"sandbox": {"run_commands": "allow"}},
        ),
        (
            _MCP + '[mcp.servers.s.sandbox]\nunconfined = true\nnetwork = "none"\n',
            ("mcp.servers.s.sandbox.unconfined",),
            {
                "mcp": {
                    "servers": {
                        "s": {"command": ["x"], "enabled": False, "sandbox": {"network": "none"}}
                    }
                }
            },
        ),
        (
            _MCP + '[mcp.servers.s.sandbox]\nunconfined = true\nnetwork = "host"\n',
            ("mcp.servers.s.sandbox.unconfined", "mcp.servers.s.sandbox.network"),
            {"mcp": {"servers": {"s": {"command": ["x"], "enabled": False}}}},
        ),
        (
            _MCP + '[mcp.servers.s.sandbox]\nextra_read_paths = ["rel"]\nnetwork = "none"\n',
            ("mcp.servers.s.sandbox.extra_read_paths",),
            {
                "mcp": {
                    "servers": {
                        "s": {"command": ["x"], "enabled": False, "sandbox": {"network": "none"}}
                    }
                }
            },
        ),
        (
            _MCP + 'token_env = "T"\n',
            ("mcp.servers.s.token_env",),
            {"mcp": {"servers": {"s": {"command": ["x"], "enabled": False}}}},
        ),
        (
            '[mcp.servers.s]\nurl = "https://mcp.example/x"\n'
            'pass_env = ["HOME"]\nenabled = false\n',
            ("mcp.servers.s.pass_env",),
            {"mcp": {"servers": {"s": {"url": "https://mcp.example/x", "enabled": False}}}},
        ),
        (
            '[harness.prompt]\nsystem_prompt_file = "/nonexistent"\n'
            "[models.default]\ndecompose = false\n",
            ("harness.prompt.system_prompt_file",),
            {"models": {"default": {"decompose": False}}},
        ),
        (
            "[compaction]\ndrop_at_chars = 100000\nkeep_recent_chars = 1000\n",
            ("compaction.drop_at_chars",),
            {"compaction": {"keep_recent_chars": 1000}},
        ),
        (
            "[compaction]\ndrop_at_chars = 300000\nsummarize_at_chars = 200000\n"
            "keep_recent_chars = 1000\n",
            ("compaction.drop_at_chars", "compaction.summarize_at_chars"),
            {"compaction": {"keep_recent_chars": 1000}},
        ),
        (
            "[compaction]\ndrop_at_chars = 10000\nsummarize_at_chars = 20000\n",
            ("compaction.summarize_at_chars",),
            {},
        ),
        (
            '[git]\nauto_delete_branch = true\ndirty_tree = "stash"\n',
            ("git.auto_delete_branch",),
            {"git": {"dirty_tree": "stash"}},
        ),
        (
            "[git]\nauto_stash_pop = true\nauto_merge = true\n",
            ("git.auto_stash_pop",),
            {"git": {"auto_merge": True}},
        ),
        (
            '[web]\nhost = "0.0.0.0"\nport = 9000\n',
            ("web.host",),
            {"web": {"port": 9000}},
        ),
        (
            '[telemetry]\ntraces = "otlp"\nmetrics = "prometheus"\n'
            'prometheus_file = "/tmp/m.prom"\n',
            ("telemetry.traces",),
            {"telemetry": {"metrics": "prometheus", "prometheus_file": "/tmp/m.prom"}},
        ),
        (
            '[telemetry]\nmetrics = "prometheus"\ncapture = "content"\n',
            ("telemetry.metrics",),
            {"telemetry": {"capture": "content"}},
        ),
        (
            '[telemetry]\nprometheus_file = "m.prom"\ncapture = "content"\n',
            ("telemetry.prometheus_file",),
            {"telemetry": {"capture": "content"}},
        ),
        (
            '[telemetry]\nendpoint = "notaurl"\ncapture = "content"\n',
            ("telemetry.endpoint",),
            {"telemetry": {"capture": "content"}},
        ),
        (
            '[telemetry]\nendpoint = "http://[::1"\ncapture = "content"\n',
            ("telemetry.endpoint",),
            {"telemetry": {"capture": "content"}},
        ),
        (
            '[telemetry]\ntraces = "none"\nendpoint = "http://ana:made-up-pw@127.0.0.1:4318"\n'
            'headers = ["X-Key"]\n',
            ("telemetry.endpoint",),
            {"telemetry": {"traces": "none", "headers": ["X-Key"]}},
        ),
        (  # the signal goes with the endpoint it needs
            '[telemetry]\ntraces = "otlp"\nendpoint = "https://ana:made/up-pw@otel.example"\n'
            'headers = ["X-Key"]\n',
            ("telemetry.endpoint",),
            {"telemetry": {"headers": ["X-Key"]}},
        ),
        (
            '[telemetry]\nheaders = ["Host"]\nendpoint = "https://otel.example"\n',
            ("telemetry.headers",),
            {"telemetry": {"endpoint": "https://otel.example"}},
        ),
        (
            '[git]\ncontrol = "model"\nauto_merge = true\n\n[sandbox]\nprotect_git = "on"\n',
            ("git.control",),
            {"git": {"auto_merge": True}, "sandbox": {"protect_git": "on"}},
        ),
        (
            '[providers.p]\nbackend = "openai"\napi_key_env = "P_KEY"\n\n'
            + _MCP.replace("enabled", 'pass_env = ["P_KEY"]\nenabled'),
            ("mcp.servers.s.pass_env",),
            {
                "providers": {"p": {"backend": "openai", "api_key_env": "P_KEY"}},
                "mcp": {"servers": {"s": {"command": ["x"], "enabled": False}}},
            },
        ),
        (
            '[providers.p]\nbackend = "openai"\n\n[models.worker]\nmodel = "nope/m"\n'
            'effort = "high"\n',
            ("models.worker.model",),
            {"providers": {"p": {"backend": "openai"}}, "models": {"worker": {"effort": "high"}}},
        ),
        (
            '[harness.parallel]\njudges = ["nope/m"]\nconcurrency = 4\n',
            ("harness.parallel.judges",),
            {"harness": {"parallel": {"concurrency": 4}}},
        ),
    ],
)
def test_fix_drops_the_key_a_section_rule_refuses(
    iso: pathlib.Path,
    capsys: pytest.CaptureFixture[str],
    before: str,
    at: tuple[str, ...],
    kept: dict[str, object],
) -> None:
    """A rule over a section's keys was refused at the section, so `config fix` dropped it whole."""
    gcfg = iso / "g" / "agent6" / "config.toml"
    gcfg.parent.mkdir(parents=True)
    gcfg.write_text(before.replace("{iso}", str(iso)), encoding="utf-8")
    assert _refuse(["config", "show"]) == 2
    err = capsys.readouterr().err
    assert all(f"  - {key}: " in err for key in at), err
    assert _run(["config", "fix"]) == 0
    out = capsys.readouterr().out
    removed = {
        line.split()[1].strip("[]") for line in out.splitlines() if line.startswith("Removed")
    }
    assert removed >= set(at), out
    assert _global_toml(iso) == kept


@pytest.mark.parametrize(
    ("key", "value", "why"),
    [
        ("endpoint", "notaurl", "is not an http(s) URL with a host"),
        (
            "endpoint",
            "http://example.com",
            "is plaintext to a non-loopback host; use https://",
        ),
        ("prometheus_file", "rel.prom", "is not an absolute path"),
    ],
)
def test_set_refuses_a_telemetry_destination_that_no_signal_uses_yet(
    iso: pathlib.Path, capsys: pytest.CaptureFixture[str], key: str, value: str, why: str
) -> None:
    """The set succeeded, and the refusal came at the key of the signal turned on later."""
    assert _run(["config", "set", f"telemetry.{key}", value]) == 2
    assert capsys.readouterr() == (
        "",
        f"ERROR: telemetry.{key}: [telemetry].{key} = {value!r} {why}\n",
    )
    assert not paths.global_config_path().exists()


def test_set_quotes_no_telemetry_endpoint_that_cannot_be_parsed(
    iso: pathlib.Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A part of it could be a password: `http://ana:made/up-pw@host` has no readable port."""
    for value, why in (
        ("http://[::1", "is not an http(s) URL with a host"),
        ("http://ana:made/up-pw@h", "is plaintext to a non-loopback host; use https://"),
    ):
        assert _run(["config", "set", "telemetry.endpoint", value]) == 2
        assert capsys.readouterr() == (
            "",
            f"ERROR: telemetry.endpoint: [telemetry].endpoint {why}\n",
        )


def test_set_refuses_a_telemetry_endpoint_that_carries_a_credential(
    iso: pathlib.Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """The endpoint was taken, and `config show` printed its password."""
    for value, why in (
        (
            "http://ana:made-up-pw@127.0.0.1:4318",
            " = 'http://127.0.0.1:4318' carries userinfo (not shown); credentials never ride a URL:"
            " name a header in telemetry.headers and keep its value under [telemetry.headers] in"
            " secrets.toml",
        ),
        ("https://ana:made/up-pw@otel.example", " is not a URL with a valid port"),
        ("https://otel.example:99999", " is not a URL with a valid port"),
    ):
        assert _run(["config", "set", "telemetry.endpoint", value]) == 2
        assert capsys.readouterr() == (
            "",
            f"ERROR: telemetry.endpoint: [telemetry].endpoint{why}\n",
        )
    assert not paths.global_config_path().exists()


def test_set_takes_a_telemetry_destination_before_its_signal(iso: pathlib.Path) -> None:
    for key, value in (
        ("endpoint", ""),
        ("endpoint", "http://127.0.0.1:4318"),
        ("endpoint", "https://otel.example"),
        ("endpoint", "https://otel.example:4318/@team"),
        ("prometheus_file", ""),
        ("prometheus_file", "/var/lib/node/agent6.prom"),
    ):
        assert _run(["config", "set", f"telemetry.{key}", value]) == 0
        held = io.read_toml_leaf(_global_toml(iso), f"telemetry.{key}")
        assert held == value
    assert _run(["config", "set", "telemetry.metrics", "prometheus"]) == 0
    assert _run(["config", "set", "telemetry.traces", "otlp"]) == 0


@pytest.mark.parametrize(
    ("key", "value", "why"),
    [
        ("harness.parallel.judges", '["0"]', "parallel child count must be >= 1"),
        (
            "harness.prompt.system_prompt_file",
            '"~agent6-no-such-user/p"',
            "no user named in '~agent6-no-such-user/p'",
        ),
        (
            "harness.prompt.system_prompt_file",
            '"/nonexistent"',
            "not a readable file: /nonexistent",
        ),
        (
            "sandbox.tool_paths",
            '["~agent6-no-such-user/p"]',
            "no user named in '~agent6-no-such-user/p'",
        ),
        (
            "skills.extra_dirs",
            '["~agent6-no-such-user/p"]',
            "no user named in '~agent6-no-such-user/p'",
        ),
    ],
)
def test_a_refusal_names_its_key_once(
    iso: pathlib.Path, capsys: pytest.CaptureFixture[str], key: str, value: str, why: str
) -> None:
    """Each line starts with the key, and the text of these validators named it again."""
    assert _run(["config", "set", key, value]) == 2
    assert capsys.readouterr() == ("", f"ERROR: {key}: {why}\n")
    gcfg = iso / "g" / "agent6" / "config.toml"
    assert not gcfg.exists()
    gcfg.parent.mkdir(parents=True, exist_ok=True)
    gcfg.write_text(f"{key} = {value}\n", encoding="utf-8")
    assert _refuse(["config", "show"]) == 2
    assert f"\n  - {key}: {why}\n" in capsys.readouterr().err


@pytest.mark.parametrize(
    ("key", "table", "said"),
    [
        (
            "harness",
            '{ parallel = { judges = ["0"], concurrency = 2 } }',
            "harness.parallel.judges: parallel child count must be >= 1",
        ),
        (
            "presets.x.skills",
            '{ extra_dirs = ["~agent6-no-such-user/p"] }',
            "skills.extra_dirs: no user named in '~agent6-no-such-user/p'",
        ),
        (
            "harness",
            '{ parallel = { concurrency = "x" } }',
            "harness.parallel.concurrency: Input should be a valid integer",
        ),
        # The branch of `auto` or a number, and the place in a list, are no keys.
        (
            "presets.x.compaction",
            '{ drop_at_chars = "x" }',
            "compaction.drop_at_chars: Input should be a valid integer",
        ),
        (
            "presets.x.review",
            '{ reviewers = [{ focus = "a", bogus = 1 }] }',
            "review.reviewers: unknown key",
        ),
    ],
)
def test_a_refusal_inside_a_written_table_names_the_key_there(
    iso: pathlib.Path, capsys: pytest.CaptureFixture[str], key: str, table: str, said: str
) -> None:
    """The line named the table alone, so only a text that held the key told which one it was."""
    assert _run(["config", "set", key, table]) == 2
    assert capsys.readouterr() == ("", f"ERROR: {said}\n")
    assert not (iso / "g" / "agent6" / "config.toml").exists()


def test_fix_drops_a_sign_in_beside_a_fixed_token_with_its_server(
    iso: pathlib.Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """`config fix` dropped `oauth_client_id` alone, which left the fixed token to send."""
    gcfg = iso / "g" / "agent6" / "config.toml"
    gcfg.parent.mkdir(parents=True)
    gcfg.write_text(
        '[mcp.servers.s]\nurl = "https://mcp.example/x"\ntoken_env = "T"\n'
        'oauth_client_id = "c"\nenabled = false\n',
        encoding="utf-8",
    )
    assert _run(["config", "fix"]) == 0
    assert "Removed [mcp.servers.s] (whole table)" in capsys.readouterr().out
    assert _global_toml(iso) == {}


_OAUTH = (
    '[providers.p.oauth]\nissuer = "https://id.example"\nclient_id = "c"\n'
    'token_endpoint = "https://id.example/t"\ndevice_authorization_endpoint = "https://id.example/d"\n'
)


@pytest.mark.parametrize(
    "before",
    [
        '[providers.p]\nbackend = "anthropic"\ndeployment = "azure"\napi_key_env = "AZ_KEY"\n',
        '[providers.p]\nbackend = "openai"\ndeployment = "vertex"\n'
        'token_command = ["gcloud", "auth", "print-access-token"]\n',
        '[providers.p]\nbackend = "openai"\n\n[providers.p.extra_headers.X-T]\n'
        'template = "secret-ish"\ntargets = ["oauth"]\n',
        '[providers.p]\nbackend = "openai"\nbase_url = "http://corp.example/v1"\n\n' + _OAUTH,
        '[providers.p]\nbackend = "anthropic"\n\n' + _OAUTH,
    ],
)
def test_fix_leaves_an_entry_whose_dropped_key_would_repoint_a_credential(
    iso: pathlib.Path, capsys: pytest.CaptureFixture[str], before: str
) -> None:
    """A dropped `deployment`, `oauth` table or header `targets` sent a key or header elsewhere."""
    gcfg = iso / "g" / "agent6" / "config.toml"
    gcfg.parent.mkdir(parents=True)
    gcfg.write_text(before, encoding="utf-8")
    assert _run(["config", "fix"]) == 2
    left = "so config fix drops nothing from it); edit the entry by hand:\n  - providers.p: "
    assert left in capsys.readouterr().err
    assert gcfg.read_bytes() == before.encode()


_KEYED = '[providers.p]\nbackend = "openai"\napi_key_env = "CORP_KEY"\n'


@pytest.mark.parametrize("repo", [False, True], ids=["global", "repo"])
@pytest.mark.parametrize("verb", ["show", "fix"])
def test_renamed_provider_key_offers_a_working_unset(
    iso: pathlib.Path, capsys: pytest.CaptureFixture[str], repo: bool, verb: str
) -> None:
    """Setting the refused key to another value cannot repair it."""
    target = paths.repo_config_path(iso) if repo else iso / "g" / "agent6" / "config.toml"
    target.parent.mkdir(parents=True)
    before = '[providers.p]\napi_format = "anthropic"\n'
    target.write_text(before)
    assert _refuse(["config", verb]) == 2
    diagnostic = capsys.readouterr().err
    assert target.read_text() == before
    assert 'backend = "anthropic"' in diagnostic
    assert "config set" not in diagnostic
    command = f"agent6 config unset {'--repo ' if repo else ''}providers.p.api_format"
    assert f"    fix: {command}\n" in diagnostic
    assert _run(command.split()[1:]) == 0
    assert "api_format" not in target.read_text()
    assert _run(["config", "show"]) == 0


@pytest.mark.parametrize(
    ("before", "key"),
    [
        (_KEYED + 'base_ulr = "https://corp.example/v1"\n', "providers.p.base_ulr"),
        (_KEYED + 'base_url = "https://u:pw@corp.example/v1"\n', "providers.p.base_url"),
        ('[providers.p]\nbackend = "openai"\napi_key_evn = "K"\n', "providers.p.api_key_evn"),
        (_KEYED + "web_search = true\n", "providers.p.web_search"),
        (_KEYED + "\n" + _OAUTH, "providers.p.api_key_env"),
        (_KEYED.replace("backend", 'auth_style = "none"\nbackend'), "providers.p.api_key_env"),
        ('[providers.c]\nbackend = "chatgpt"\napi_key_env = "K"\n', "providers.c.api_key_env"),
        (_KEYED.replace("openai", "opnai"), "providers.p"),
        ('[providers."a b"]\nbackend = "openai"\n', 'providers."a b"'),
        ('[providers.p]\nbackend = "openai"\napi_format = "openai"\n', "providers.p.api_format"),
        (
            _HEADERS.format("openai", 'Authorization = "Bearer s3cret"\n'),
            "providers.p.extra_headers.Authorization",
        ),
        (_HEADERS.format("openai", '"bad name" = "x"\n'), 'providers.p.extra_headers."bad name"'),
        (_HEADERS.format("openai", 'x-good = "z"\n'), "providers.p.extra_headers.X-Good"),
        (_HEADERS.format("chatgpt", 'originator = "x"\n'), "providers.p.extra_headers.originator"),
        (_CODE_FLOW + 'state = "x"\n', "providers.p.oauth.authorization_params.state"),
        (_EXTRA_BODY.format("anthropic", 'stream = "s3cret"'), "providers.p.extra_body.stream"),
        (_EXTRA_BODY.format("anthropic", "top_k = inf"), "providers.p.extra_body.top_k"),
        (_EXTRA_BODY.format("anthropic", "when = 2026-01-01"), "providers.p.extra_body.when"),
        (
            _EXTRA_BODY.format("openai", "service_tier = 'flex'"),
            "providers.p.extra_body.service_tier",
        ),
    ],
)
def test_fix_drops_nothing_inside_a_provider_entry(
    iso: pathlib.Path, capsys: pytest.CaptureFixture[str], before: str, key: str
) -> None:
    """`config fix` dropped a key from a provider entry; what was left sent its key elsewhere."""
    gcfg = iso / "g" / "agent6" / "config.toml"
    gcfg.parent.mkdir(parents=True)
    gcfg.write_text(before, encoding="utf-8")
    assert _run(["config", "fix"]) == 2
    captured = capsys.readouterr()
    assert not captured.out
    assert (
        "ERROR: config still invalid (a provider entry names a credential and where to send it,"
        " so config fix drops nothing from it); edit the entry by hand:\n"
        f"  - {key}: "
    ) in captured.err
    assert f"  [global: {gcfg}]" in captured.err
    assert "s3cret" not in captured.err
    assert gcfg.read_bytes() == before.encode()


def test_fix_drops_nothing_at_the_providers_table(
    iso: pathlib.Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """`config fix` dropped a value at `providers` itself, where a table would lose every entry."""
    gcfg = iso / "g" / "agent6" / "config.toml"
    gcfg.parent.mkdir(parents=True)
    before = "providers = 5\n"
    gcfg.write_text(before, encoding="utf-8")
    assert _run(["config", "fix"]) == 2
    captured = capsys.readouterr()
    assert not captured.out
    assert "  - providers: " in captured.err
    assert f"  [global: {gcfg}]" in captured.err
    assert gcfg.read_bytes() == before.encode()


@pytest.mark.parametrize(
    "literal",
    ["2026-01-01", "07:32:00", "2026-01-01T07:32:00", "2026-01-01T07:32:00Z"],
)
def test_fix_prints_a_removed_date_or_time_as_its_toml_literal(
    iso: pathlib.Path, capsys: pytest.CaptureFixture[str], literal: str
) -> None:
    """`config fix` removed the date, then exited 2: `cannot serialize datetime.date(...)`."""
    gcfg = iso / "g" / "agent6" / "config.toml"
    gcfg.parent.mkdir(parents=True)
    gcfg.write_text(f"[harness]\nbogus = {literal}\n", encoding="utf-8")
    assert _run(["config", "fix"]) == 0
    shown = tomllib.loads(f"v = {literal}")["v"].isoformat()
    assert f"Removed harness.bogus = {shown}  [global: {gcfg}]" in capsys.readouterr().out
    assert "bogus" not in gcfg.read_text(encoding="utf-8")


@pytest.mark.parametrize("hosts", ['"pypi.org"', '"pypi.org", ".python.org"'])
def test_fix_drops_the_renamed_host_list_key_without_moving_its_value(
    iso: pathlib.Path, capsys: pytest.CaptureFixture[str], hosts: str
) -> None:
    """`config fix` names and drops `sandbox.fetch_approved_hosts`; it writes no `sandbox.hosts`."""
    gcfg = iso / "g" / "agent6" / "config.toml"
    gcfg.parent.mkdir(parents=True)
    gcfg.write_text(f"[sandbox]\nfetch_approved_hosts = [{hosts}]\n", encoding="utf-8")
    assert _run(["config", "fix"]) == 0
    assert f"Removed sandbox.fetch_approved_hosts = [{hosts}]" in capsys.readouterr().out
    assert "pypi.org" not in gcfg.read_text(encoding="utf-8")


@pytest.mark.parametrize(
    ("before", "key"),
    [
        (
            '[review]\nreviewers = [{ focus = "security" }, { focus = "tests", bogus = 1 }]\n',
            "review.reviewers.1.bogus",
        ),
        ('[sandbox]\nhide_paths = ["/srv/a", "relative", "/srv/b"]\n', "sandbox.hide_paths"),
    ],
)
def test_fix_drops_no_array_for_one_invalid_item(
    iso: pathlib.Path, capsys: pytest.CaptureFixture[str], before: str, key: str
) -> None:
    """`config fix` dropped a whole array for one invalid item, and its valid items with it."""
    gcfg = iso / "g" / "agent6" / "config.toml"
    gcfg.parent.mkdir(parents=True)
    gcfg.write_text(before, encoding="utf-8")
    assert _run(["config", "fix"]) == 2
    captured = capsys.readouterr()
    assert not captured.out
    assert "ERROR: config still invalid (not an auto-removable entry); fix it by hand:\n" in (
        captured.err
    )
    assert f"  - {key}: " in captured.err
    assert f"  [global: {gcfg}]" in captured.err
    assert gcfg.read_bytes() == before.encode()

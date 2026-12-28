"""Machine help and config text describe the controls the implementation provides."""

from __future__ import annotations

import pathlib
import re

import pytest

from agent6.app import confine
from agent6.app.machine import host_preflight
from agent6.config import layer, surface_config, validation
from agent6.config import model as config_model
from agent6.machine import authoring, predicate
from agent6.machine import schema as machine_schema
from agent6.tools import schema
from agent6.ui.cli import entry


def test_authoring_guide_attributes_commits_to_the_harness() -> None:
    """Run states have edit and verify tools, not a commit tool."""
    text = " ".join(authoring.build_authoring_prompt("Write a machine", attempt=1).split())
    assert "full edit and verify tool set; the harness commits its edits." in text
    assert "commit" not in schema.mode_tools("run").names


def test_authoring_guide_says_which_script_findings_each_command_refuses() -> None:
    """It said that lint and type findings fail `machine test`, which only warns of them."""
    guide = " ".join(authoring.MACHINE_AUTHOR_GUIDE.split())
    assert (
        "Under `full` isolation, `machine create` and `machine test` LINT (ruff), TYPE-CHECK"
        " (pyrefly), and run these tests in a no-network jail: a test that needs the real"
        " network fails in both, and `machine create` sends back a script that isn't typed or"
        " isn't lint-clean. Default to `python3`"
    ) in guide


def test_authoring_guide_examples_read_and_type_only_what_the_guide_declares() -> None:
    """The branch example read `items` after the variables example renamed it `scan`."""
    guide = authoring.MACHINE_AUTHOR_GUIDE
    declared = set(re.findall(r"^ {4}([a-z][a-z0-9_]*) = \{ type = ", guide, re.MULTILINE))
    for source in re.findall(r'\{ if = "([^"]+)"', guide):
        for ref in predicate.parse_predicate(source).references:
            assert ref.root in declared, (source, sorted(declared))
    schemas = set(re.findall(r"^ {4}\[schemas\.([a-z0-9_]+)\]", guide, re.MULTILINE))
    for type_ in re.findall(r'^ {4}[a-z0-9_]+ = \{ type = "([^"]+)"', guide, re.MULTILINE):
        builtin = type_ in machine_schema.BUILTIN_TYPE_NAMES or type_.startswith("list[")
        assert builtin or type_ in schemas, (type_, sorted(schemas))


def test_authoring_guide_says_what_has_the_session_network_and_the_example_do() -> None:
    """It gave `has(x)` one of its two uses, `session` no isolation and the example one record."""
    guide = " ".join(authoring.MACHINE_AUTHOR_GUIDE.split())
    assert "`has(x)` (whether a variable has a value or an optional field is present)," in guide
    board = {"out": {"summary": "s"}}
    for source, holds in (("has(out)", True), ("has(unset)", False), ("has(out.score)", False)):
        assert predicate.evaluate(predicate.parse_predicate(source), board) is holds
    assert (
        '`network = "session"` in `[config.sandbox]` keeps every other state offline under `full`'
        " isolation; under any other isolation, `agent6 machine run` refuses to start."
    ) in guide
    session = config_model.Config.model_validate({"sandbox": {"network": "session"}})
    assert confine.check_network_support(session, "full") is None
    for level in ("partial", "none"):
        assert confine.check_network_support(session, level) is not None
    assert (
        "\n## Worked example: watch a live price feed, record each price at or above a threshold\n"
    ) in authoring.MACHINE_AUTHOR_GUIDE
    assert '{ if = "quote.price >= threshold", goto = "record_buy" }' in guide


def test_pass_env_text_names_explicit_config_layers(tmp_path: pathlib.Path) -> None:
    """The allowlist names forbidden secrets; the refusal and docstring name --config FILE."""
    state = machine_schema.ToolState.model_validate(
        {"kind": "tool", "command": ["true"], "timeout_s": 1, "pass_env": ["TOKEN"], "on": {}}
    )
    refusal = host_preflight.machine_pass_env_refusal(config_model.Config(), {"fetch": state})
    assert refusal is not None
    description = surface_config.MachineConfig.model_fields["allowed_env"].description or ""
    assert (
        "provider `api_key_env` variables and `AGENT6_WEB_SECRET` are never allowed" in description
    )
    for text in (refusal, host_preflight.machine_pass_env_refusal.__doc__ or ""):
        assert "--config FILE" in text
    config = tmp_path / "operator.toml"
    config.write_text('[machine]\nallowed_env = ["TOKEN"]\n', encoding="utf-8")
    resolved = layer.load_effective(tmp_path, (config,)).config
    assert host_preflight.machine_pass_env_refusal(resolved, {"fetch": state}) is None


def test_snapshot_comment_agrees_with_the_field_description() -> None:
    """Snapshot guidance names status as the reader and the journal as recovery's source."""
    source = pathlib.Path(surface_config.__file__).read_text(encoding="utf-8")
    assert "recovery reads the latest" not in source
    assert "recovery folds the journal" in source
    text = surface_config.MachineConfig.model_fields["keep_snapshots"].description or ""
    assert "latest read by `machine status`" in text
    assert "journal folded for recovery" in text


def test_surface_model_docstring_includes_telemetry() -> None:
    """The module lists the telemetry table it defines."""
    assert "`[telemetry]`" in (surface_config.__doc__ or "")


@pytest.mark.parametrize("source", ["machine", "explicit"])
def test_preset_refusal_names_only_commands_that_accept_the_flag(
    tmp_path: pathlib.Path, source: str
) -> None:
    """A refused machine or explicit preset points to config, not a nonexistent machine flag."""
    with pytest.raises(validation.ConfigError) as exc:
        if source == "machine":
            layer.load_effective_with_overlay(tmp_path, {"agent6": {"preset": "demo"}})
        else:
            config = tmp_path / "operator.toml"
            config.write_text('[agent6]\npreset = "demo"\n', encoding="utf-8")
            layer.load_effective(tmp_path, (config,))
    assert "set it in the global or repo config" in str(exc.value)
    assert "pass `--preset` to run, resume or plan" in str(exc.value)


def test_machine_test_help_names_recursive_script_discovery(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """The mock-test glob in help includes nested scripts."""
    with pytest.raises(SystemExit) as exc:
        entry.main(["machine", "test", "--help"])
    assert exc.value.code == 0
    assert "scripts/**/*_test.py" in capsys.readouterr().out


def test_fetch_is_withheld_from_read_only_machine_states() -> None:
    """Fetch belongs to run states' tool set, not read-only machine agent states'."""
    assert "fetch" in schema.mode_tools("run").names
    assert "fetch" not in schema.mode_tools("read_only").names
    assert "fetch" not in schema.mode_tools("machine").names

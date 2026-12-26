from __future__ import annotations

import pathlib
import tomllib

import pydantic
import pytest

from agent6 import paths
from agent6.config import io, layer, validation, write, write_entries
from agent6.config import model as config_model
from agent6.ui.cli import entry


@pytest.mark.parametrize(
    "name", ["bad.name", "bad name", "bad/name", "bad]name", "bad\nname", "\u0430dmin", ""]
)
def test_schema_refuses_names_that_cannot_be_one_bare_key(name: str) -> None:
    """Provider names cannot create extra dotted components or require TOML quoting."""
    with pytest.raises(pydantic.ValidationError) as caught:
        config_model.Config.model_validate({"providers": {name: {"backend": "openai"}}})
    expected = (
        (
            f"provider name {name!r} is not a valid TOML bare key"
            " (use only ASCII letters, digits, '-', '_')."
        )
        if name
        else "provider name is required"
    )
    assert caught.value.errors()[0]["msg"] == f"Value error, {expected}"


@pytest.mark.parametrize(
    "name", ["a", "OpenAI", "123", "-", "_", "team-provider", "team_provider", "two__parts"]
)
def test_bare_provider_names_roundtrip_through_the_editor(
    tmp_path: pathlib.Path, name: str
) -> None:
    """Bare-key names remain valid, including leading digits and double underscores."""
    table = next(t for t in write_entries.ENTRY_TABLES if t.path == "providers")
    assert write_entries.add_entry(tmp_path, table, name, {"backend": "openai"}) is None
    assert (
        write.set_config_value(tmp_path, f"providers.{name}.base_url", "https://p.test/v1") is None
    )
    config = config_model.Config.model_validate(io.read_toml_file(paths.global_config_path()))
    assert config.providers[name].backend == "openai"


@pytest.mark.parametrize("editor", ["add", "remove", "leaf", "table", "leaves", "whole", "preset"])
def test_provider_writers_use_the_schema_name_refusal(tmp_path: pathlib.Path, editor: str) -> None:
    """Every write path refuses an invalid name before TOML surgery can obscure the reason."""
    name = "bad name"
    expected = (
        "provider name 'bad name' is not a valid TOML bare key"
        " (use only ASCII letters, digits, '-', '_')."
    )
    table = next(t for t in write_entries.ENTRY_TABLES if t.path == "providers")
    try:
        match editor:
            case "add":
                error = write_entries.add_entry(tmp_path, table, name, {"backend": "openai"})
            case "remove":
                error = write_entries.remove_entry(tmp_path, table, name).error
            case "leaf":
                error = write.set_config_value(
                    tmp_path, f"providers.{io.toml_key(name)}.backend", "openai"
                )
            case "table":
                error = write.set_config_table(
                    tmp_path, f"providers.{io.toml_key(name)}", {"backend": "openai"}
                )
            case "leaves":
                error = write.set_config_leaves(
                    tmp_path, f"providers.{io.toml_key(name)}", {"backend": "openai"}
                )
            case "whole":
                error = write.set_config_value(
                    tmp_path, "providers", '{ "bad name" = { backend = "openai" } }'
                )
            case _:
                error = write.set_config_value(
                    tmp_path, f"presets.custom.providers.{io.toml_key(name)}.backend", "openai"
                )
    except validation.ConfigError as exc:
        error = str(exc)
    assert error == expected
    assert not paths.global_config_path().exists()


def test_whole_provider_table_refuses_a_dotted_name(tmp_path: pathlib.Path) -> None:
    """A provider map keeps name boundaries while validating keys before serialization."""
    error = write.set_config_value(tmp_path, "providers", '{ "bad.name" = { backend = "openai" } }')
    assert error == (
        "provider name 'bad.name' is not a valid TOML bare key"
        " (use only ASCII letters, digits, '-', '_')."
    )
    assert not paths.global_config_path().exists()


@pytest.mark.parametrize("name", ["a b", "a.b", "a]b", ""])
@pytest.mark.parametrize("where", [(), ("presets", "p")], ids=["global", "preset"])
def test_config_unset_takes_a_badly_named_provider_away(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, where: tuple[str, ...], name: str
) -> None:
    """The name's refusal blocked the unset that mends the config.

    The CLI put `would leave an invalid config` above it. The provider `a` is another table than
    `"a.b"`.
    """
    monkeypatch.chdir(tmp_path)
    path = paths.global_config_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    kept = '[providers.a]\nbackend = "openai"\n[providers.a.extra_headers]\nb = "1"\n'
    key = io.render_key((*where, "providers", name))
    path.write_text(f'{kept}[{key}]\nbackend = "openai"\n[{key}.extra_headers]\nc = "2"\n')

    assert entry.main(["config", "unset", key]) == 0

    assert tomllib.loads(path.read_text(encoding="utf-8")) == tomllib.loads(kept)
    assert list(layer.load_effective(tmp_path).config.providers) == ["a"]


@pytest.mark.parametrize(
    "held",
    [
        '[providers]\n"a b".backend = "openai"\n',
        'providers."a b".backend = "openai"\n[providers.a]\nbackend = "openai"\n',
        '[providers]\n"a b".backend = "openai"\n[providers."a b".extra_headers]\nc = "2"\n',
    ],
    ids=["in-the-table", "above-a-sibling", "beside-a-subtable"],
)
def test_config_unset_says_what_it_cannot_take_away(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    held: str,
) -> None:
    """The line surgery finds no dotted keys: it said `is not set`, or took a subtable alone."""
    monkeypatch.chdir(tmp_path)
    path = paths.global_config_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(held, encoding="utf-8")
    assert entry.cli_main(["config", "unset", 'providers."a b"']) == 2
    captured = capsys.readouterr()
    assert captured.out == ""
    assert captured.err == (
        'ERROR: providers."a b" is not a plain [table] (dotted keys hold it), so it cannot be unset'
        f" on its own. Edit {path} by hand.\n"
    )
    assert path.read_text(encoding="utf-8") == held


def test_an_unquoted_dotted_name_unsets_no_other_provider(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """`providers.a.b` is the key `b` of the provider `a`, never the provider `"a.b"`."""
    monkeypatch.chdir(tmp_path)
    path = paths.global_config_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text('[providers.a]\nbackend = "openai"\n[providers."a.b"]\nbackend = "openai"\n')
    before = path.read_text(encoding="utf-8")
    assert entry.main(["config", "unset", "providers.a.b"]) == 0
    assert capsys.readouterr().out == f"providers.a.b is not set in {path}; nothing to unset.\n"
    assert path.read_text(encoding="utf-8") == before


@pytest.mark.parametrize("command", ["connect", "set"])
def test_cli_provider_names_use_the_schema_refusal(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    command: str,
) -> None:
    """Connect and config set refuse the same provider name without touching config or secrets."""
    monkeypatch.chdir(tmp_path)
    argv = (
        ["connect", "bad name"]
        if command == "connect"
        else ["config", "set", 'providers."bad name".backend', "openai"]
    )
    assert entry.main(argv) == 2
    assert (
        "provider name 'bad name' is not a valid TOML bare key"
        " (use only ASCII letters, digits, '-', '_')."
    ) in capsys.readouterr().err
    assert not paths.global_config_path().exists()

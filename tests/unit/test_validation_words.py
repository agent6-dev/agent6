# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""The CLI words a refused value itself: no text of the validation library reaches the operator."""

from __future__ import annotations

import dataclasses
import pathlib

import pydantic
import pytest

from agent6 import errors, paths
from agent6.ui.cli import entry

_TABLE = "expected a table of keys and values"
_PYDANTIC = ("Value error", "(type=", "Extra inputs", "instance of", "Config:", "Entry")


@pytest.fixture
def config(tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch) -> pathlib.Path:
    """Return the global config's path, its folder made, from inside an empty repository."""
    monkeypatch.chdir(tmp_path)
    path = paths.global_config_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def _refusal(capsys: pytest.CaptureFixture[str], *argv: str) -> str:
    """Run a command that refuses its input and return what it printed."""
    assert entry.cli_main(list(argv)) == 2
    captured = capsys.readouterr()
    assert captured.out == ""
    assert not [word for word in _PYDANTIC if word in captured.err], captured.err
    return captured.err


@pytest.mark.parametrize(
    ("key", "value", "text"),
    [
        ("harness.max_turns", "0", "max_turns is >= 1, or exactly -1 for unlimited"),
        ("budget", "5", _TABLE),
        ("skills.state", "5", _TABLE),
        ("providers", "5", _TABLE),
        ("budget.max_usd", "abc", "Input should be a valid number"),
        ("providers.p.base_url", "ftp://x", "base_url 'ftp://x' must start with http:// or"),
        ("providers.p.extra_body", "5", _TABLE),
        ("providers.p.api_key_env", "5", "Input should be a valid string"),
    ],
)
def test_config_set_refuses_a_value_in_plain_words(
    config: pathlib.Path, capsys: pytest.CaptureFixture[str], key: str, value: str, text: str
) -> None:
    """It printed `Value error, ...` and `valid dictionary or instance of BudgetConfig`."""
    assert _refusal(capsys, "config", "set", key, value).startswith(f"ERROR: {key}: {text}")
    assert not config.exists()


def test_a_config_that_does_not_load_names_each_key_in_plain_words(
    config: pathlib.Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Each line ended with ` (type=...)`, an error type of the validation library."""
    config.write_text(
        'bogus = 1\nskills = 5\n[budget]\nmax_usd = "x"\n[harness]\nmax_turns = 0\n'
        "retries = 1\nverify_retries = 1\n",
        encoding="utf-8",
    )
    lines = _refusal(capsys, "config", "show").splitlines()
    assert lines[0] == "ERROR: Config validation failed: (merged config layers)"
    assert [line for line in lines if line.startswith("  - ")] == [
        "  - harness.max_turns: max_turns is >= 1, or exactly -1 for unlimited",
        "  - harness.retries: unknown key",
        "  - harness.verify_retries: moved config key; use harness.verify.retries",
        f"  - skills: {_TABLE}",
        "  - budget.max_usd: Input should be a valid number",
        "  - bogus: unknown key",
    ]


def test_config_fix_reports_what_it_keeps_in_plain_words(
    config: pathlib.Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """It printed `Extra inputs are not permitted` beside the provider entry it left alone."""
    config.write_text(
        '[providers.p]\nbackend = "anthropic"\nbase_url = "ftp://x"\nbogus = 1\nextra_body = 5\n'
        '[harness.parallel]\njudges = ["worker", "0"]\n',
        encoding="utf-8",
    )
    found = _refusal(capsys, "config", "fix")
    at = f"  [global: {config}]\n"
    assert f"\n  - providers.p.bogus: unknown key{at}" in found
    assert f"\n  - providers.p.extra_body: {_TABLE}{at}" in found
    assert "\n  - providers.p.base_url: base_url 'ftp://x' must start with http:// or" in found
    config.write_text('[harness.parallel]\njudges = ["worker", "0"]\n', encoding="utf-8")
    assert _refusal(capsys, "config", "fix") == (
        "ERROR: config still invalid (not an auto-removable entry); fix it by hand:\n"
        "  - harness.parallel.judges: harness.parallel.judges: parallel child count must be >= 1"
        + at
    )


def test_a_budget_flag_is_refused_in_plain_words(
    config: pathlib.Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """It printed `--max-usd: Value error, a budget cap is finite ...`."""
    assert _refusal(capsys, "ask", "--max-usd", "-5", "--max-tokens-fallback", "-7", "why") == (
        "ERROR: --max-usd: a budget cap is finite and >= 0, or exactly -1 for unlimited;"
        " --max-tokens-fallback: Input should be greater than or equal to -1\n"
    )


def test_mcp_add_refuses_an_entry_in_plain_words(
    config: pathlib.Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """It printed `bad: url: Value error, url 'notaurl' must start with ...`."""
    assert _refusal(capsys, "mcp", "add", "bad", "--url", "notaurl") == (
        "ERROR: bad: url: url 'notaurl' must start with http:// or https://\n"
    )


@dataclasses.dataclass
class _Record:
    path: str


class _FromAttributes(pydantic.BaseModel):
    model_config = pydantic.ConfigDict(from_attributes=True)
    path: str


@pytest.mark.parametrize(
    ("kind", "error_type"),
    [
        (_Record, "dataclass_type"),
        (_FromAttributes, "model_attributes_type"),
        (dict[str, int], "dict_type"),
    ],
)
def test_every_kind_of_table_is_named_as_one(kind: type[object], error_type: str) -> None:
    """The library words four kinds of table, two with the name of a class."""
    with pytest.raises(pydantic.ValidationError) as caught:
        pydantic.TypeAdapter(dict[str, kind]).validate_python({"held": 5})
    (issue,) = caught.value.errors()
    assert issue["type"] == error_type
    assert errors.issue_words(issue) == _TABLE
    assert errors.validation_words(caught.value) == f"held: {_TABLE}"


def test_a_whole_validation_error_is_one_line() -> None:
    """A field is its dotted location; an error of the whole input is its text alone."""

    class Record(pydantic.BaseModel, extra="forbid"):
        count: int = 0

        @pydantic.model_validator(mode="after")
        def _even(self) -> Record:
            if self.count % 2:
                raise ValueError("count is even")
            return self

    with pytest.raises(pydantic.ValidationError) as caught:
        pydantic.TypeAdapter(dict[str, list[Record]]).validate_python(
            {"rows": [{"count": "x", "more": 1}, {"count": 3}]}
        )
    assert errors.validation_words(caught.value) == (
        "rows.0.count: Input should be a valid integer, unable to parse string as an integer;"
        " rows.0.more: unknown key; rows.1: count is even"
    )
    with pytest.raises(pydantic.ValidationError) as whole:
        Record.model_validate({"count": 1})
    assert errors.validation_words(whole.value) == "count is even"

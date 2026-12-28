from __future__ import annotations

import importlib.util
import pathlib
import re
import sys
import types

import pytest

_ROOT = pathlib.Path(__file__).resolve().parents[2]


def _generator() -> types.ModuleType:
    spec = importlib.util.spec_from_file_location("gen_formats", _ROOT / "docs/gen_formats.py")
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def test_formats_page_is_not_stale() -> None:
    """The committed public reference matches its serialized producers."""
    generated = _generator().build_markdown()
    assert "`session.stop` when a run or plan execution ends" in generated
    assert generated == (_ROOT / "docs/formats.md").read_text(encoding="utf-8"), (
        "Regenerate with: uv run python docs/gen_formats.py"
    )


def test_the_page_starts_with_the_command_output_and_holds_no_web_api() -> None:
    """The page opened with the journal's events and listed the web API as a public format."""
    page = _generator().build_markdown()
    assert re.findall(r"^## (.+)$", page, re.MULTILINE) == [
        "Support levels",
        "CLI JSON",
        "CLI text",
        "Session snapshots",
        "Machine snapshots",
        "Journal",
        "Notify hook environment",
        "Typed records",
    ]
    assert not re.search(r"^### .*(/api/|Body$)|^Sources?: ", page, re.MULTILINE)


def test_formats_defines_the_support_levels() -> None:
    """Formats linked to Data contracts for the levels, a page that left the site."""
    page = _generator().build_markdown()
    support = page.split("## Support levels\n\n", 1)[1].split("\n## ", 1)[0]
    assert re.findall(r"^- \*\*([^*]+):\*\*", support, re.MULTILINE) == [
        "Public",
        "Durable but private",
        "Disposable",
    ]


@pytest.mark.parametrize(
    ("heading", "producer"),
    (
        ("`logs.jsonl` event envelope", "sessions.event_log.EventSink.emit"),
        ("`sessions list --json` row", "viewmodel.listing.summary_row"),
        ("`sessions list --json` group fields", "viewmodel.listing.row_json"),
        ("`sessions show --json`", "ui.cli.sessions_show._cmd_status"),
        ("`sessions findings --json` review fields", "viewmodel.review.as_dict"),
        ("`sessions findings --json` finding fields", "viewmodel.review.as_dict"),
        ("`sessions receipt --json`", "viewmodel.receipt.as_dict"),
        ("`config show --json` setting", "viewmodel.config_view._leaf_json"),
        ("`memory list --json` and `memory show --json` fact", "ui.cli.memory_cmds._json_record"),
        ("`prompt show --json`", "ui.cli.prompt_cmds._as_json"),
        (
            "`sessions transcript --json` record",
            "providers.provider_types.TranscriptAttempt.write",
        ),
        (
            "`attach --json` approval and commit fields",
            "viewmodel.session.view.session_state_as_dict",
        ),
        ("`agent6 ps` JSON row", "ui.cli.ps_cmd._Row"),
        ("Token + cost summary", "budget_summary.format_summary"),
        ("`session.stop`", "app.notify_hook.session_end"),
    ),
)
def test_each_surface_has_one_heading_and_a_listed_producer(heading: str, producer: str) -> None:
    """Readers find a surface under one heading, and the generator lists the code that writes it."""
    generator = _generator()
    singles = (generator.BUDGET, generator.ENVELOPE, generator.SUMMARY, generator.TRANSCRIPT)
    producers = (*generator.CLI, *generator.MACHINE, *generator.NOTIFY, *generator.SESSION)
    listed = {p.surface: f"{p.module}.{p.symbol}" for p in (*producers, *singles)}
    listed |= {surface: record for record, surface in generator.RECORD_SURFACES.items()}
    assert generator.build_markdown().count(f"\n### {heading}\n") == 1
    assert listed[heading] == producer


def test_every_command_that_takes_json_has_a_heading() -> None:
    """The page named no output of `memory list`, `memory show` or `prompt show`."""
    from agent6.ui.cli import parser
    from tests.unit import test_cli_help_consistency

    walked = test_cli_help_consistency._walk(parser.build_parser(), "agent6")
    commands = {p.removeprefix("agent6 ") for p, a in walked if "--json" in a.option_strings}
    assert {"attach", "memory show"} <= commands
    headings = re.findall(r"^### (.+)$", _generator().build_markdown(), re.MULTILINE)
    names = {c: f"`{c} --json`" for c in commands} | {"ps": "`agent6 ps` JSON row"}
    missing = sorted(c for c, name in names.items() if not any(name in h for h in headings))
    assert not missing, missing


def test_no_private_record_prints() -> None:
    """The page listed the records agent6 keeps for itself, `manifest.json` among them."""
    import typing

    from agent6.sessions import manifest

    generator = _generator()
    page = generator.build_markdown()
    records = page.split("\n## Typed records\n", 1)[1]
    assert records.startswith("\n**Support: public.**\n")
    names = set(re.findall(r"^### (\w+)$", records, re.MULTILINE))
    assert not names & {"ChildLaunch", "CompletionRecord", "DispatchRecord", "GateStamp"}
    assert not names & {"SessionManifest", "StopRequest"}
    held = any(
        manifest.MergeStamp in generator._types(hint)
        for cls in generator._models()
        for hint in typing.get_type_hints(cls).values()
    )
    assert ("MergeStamp" in names) == held


def test_a_field_events_share_is_described_once(monkeypatch: pytest.MonkeyPatch) -> None:
    """Two events describing a field the same way name it; its meaning is written once."""
    from typing import ClassVar

    import pydantic

    from agent6.sessions import journal, journal_types

    class First(journal.Event):
        """The first event."""

        TYPE: ClassVar[str] = "first.event"
        tally: int = pydantic.Field(description="A tally both events keep.")
        note: str = pydantic.Field(description="The first event's own note.")

    class Second(journal.Event):
        """The second event."""

        TYPE: ClassVar[str] = "second.event"
        tally: int | None = pydantic.Field(default=None, description="A tally both events keep.")

    monkeypatch.setattr(
        journal_types, "EVENT_TYPES", {"first.event": First, "second.event": Second}
    )
    page = _generator()._journal()
    assert page.count("A tally both events keep.") == 1
    assert "- `tally` (`int`): A tally both events keep." in page
    assert "### first.event\nThe first event.\n\nShared fields: `tally`.\n\n" in page
    assert "- `note` (`str`): The first event's own note." in page
    assert "### second.event" not in page
    assert "\n- `second.event`: The second event. Shared fields: `tally` (optional).\n" in page


def test_transcript_reference_lists_the_written_keys(tmp_path: pathlib.Path) -> None:
    """The transcript table follows the writer: it left out the model and tier that served."""
    import json

    from agent6 import kinds
    from agent6.providers import provider_types

    path = provider_types.TranscriptSink(tmp_path, objects_dir=tmp_path / "objects").record(
        request_headers={},
        request_body={},
        response_status=200,
        response_body={"model": "served", "service_tier": "flex"},
        call_context=kinds.CallContext(),
        request_id="attempt",
    )
    page = _generator().build_markdown()
    section = page.split("### `sessions transcript --json` record\n", 1)[1].split("\n##", 1)[0]
    assert "**Support: durable but private.**" in section
    written = json.loads(path.read_text())
    keys = [*written, *(f"response.{key}" for key in written["response"])]
    assert {"response.model", "response.service_tier"} <= set(keys)
    assert [key for key in keys if f"\n- `{key}` (" not in section] == []


def test_type_text_spells_a_private_module_by_its_public_name() -> None:
    """Python 3.13 prints `pathlib._local.Path`; the page spells `pathlib.Path` on every Python."""
    assert _generator()._type_text("pathlib._local.Path | None") == "pathlib.Path | None"


def test_child_activity_lists_its_allowed_words() -> None:
    """The journal reference names every child activity an event can carry."""
    section = (
        _generator()._journal().split("### parallel.child_activity\n", 1)[1].split("\n##", 1)[0]
    )
    assert (
        "Literal['queued', 'started', 'finished', 'failed', 'stopped', 'never_started', 'steered',"
        " 'asked', 'answered']" in section
    )


def test_event_meanings_come_from_the_records(monkeypatch: pytest.MonkeyPatch) -> None:
    """Event field meanings and optionality survive generation."""
    from typing import ClassVar

    import pydantic

    from agent6.sessions import journal, journal_types

    class ExampleEvent(journal.Event):
        """An example event."""

        TYPE: ClassVar[str] = "example.event"
        count: int | None = pydantic.Field(default=None, description="An optional count.")

    monkeypatch.setattr(journal_types, "EVENT_TYPES", {"example.event": ExampleEvent})
    page = _generator().build_markdown()
    assert "### example.event\nAn example event.\n" in page
    assert "An optional count." in page
    assert "optional" in page


def test_dictionary_keys_are_read_from_code(tmp_path: pathlib.Path) -> None:
    """A new serialized key changes the reference without a generator field list."""
    generator = _generator()
    source = tmp_path / "producer.py"
    source.write_text(
        "def payload():\n"
        '    """A payload.\n\n'
        "    Attributes:\n"
        "        added: A newly serialized value.\n"
        '    """\n'
        '    return {"added": 1}\n',
        encoding="utf-8",
    )
    fields = generator.dictionary_fields(source, "payload")
    assert [(f.name, f.meaning) for f in fields] == [("added", "A newly serialized value.")]


def test_local_nested_payload_excludes_unreturned_dicts(tmp_path: pathlib.Path) -> None:
    """Only serialized dictionaries contribute keys, including locally built nested rows."""
    generator = _generator()
    source = tmp_path / "producer.py"
    source.write_text(
        "def payload():\n"
        '    """A payload.\n\n'
        "    Attributes:\n"
        "        rows: The rows.\n"
        "        rows[].added: The added value.\n"
        '    """\n'
        '    internal = {"private": 1}\n'
        '    rows = [{"added": item} for item in internal]\n'
        '    return {"rows": rows}\n',
        encoding="utf-8",
    )
    fields = generator.dictionary_fields(source, "payload")
    assert [f.name for f in fields] == ["rows", "rows[].added"]


def test_session_fields_follow_serialization() -> None:
    """The snapshot reference excludes popped state and includes the serialized additions."""
    from agent6.viewmodel.session import records as state_types
    from agent6.viewmodel.session import view as state_view

    generator = _generator()
    producers = generator.SESSION[:1] + generator.SESSION[2:]
    fields = generator.composed_fields(state_types.SessionState, producers)
    names = {f.name for f in fields}
    actual = state_view.session_state_as_dict(state_types.SessionState())
    assert actual.keys() <= names
    assert "task_label" not in names
    assert {"as_of.turn", "as_of.sha", "placement.line"} <= names
    budget = generator.dictionary_fields(generator.BUDGET.path, "budget_dict", "d")
    assert {f.name for f in budget} == {"usd_text", "plan_text"}


def test_ps_fields_document_separate_status_and_detail() -> None:
    """The ps reference exposes status and its detail as separate string fields."""
    generator = _generator()
    row_type = next(cls for cls in generator._models() if cls.__module__ == "agent6.ui.cli.ps_cmd")
    fields = {field.name: field.kind for field in generator.model_fields(row_type)}
    assert fields["directory"] == "str | None"
    assert fields["status"] == fields["status_detail"] == "str"


def test_model_fields_follow_the_serialized_model() -> None:
    """A model description and an added field come from the model rather than a docs registry."""
    import pydantic

    class Payload(pydantic.BaseModel):
        added: int = pydantic.Field(description="An added serialized value.")

    fields = _generator().model_fields(Payload)
    assert [(f.name, f.meaning) for f in fields] == [("added", "An added serialized value.")]


def test_missing_meaning_refuses_generation(tmp_path: pathlib.Path) -> None:
    """A new field cannot silently acquire an invented description."""
    generator = _generator()
    source = tmp_path / "producer.py"
    source.write_text('def payload():\n    return {"undocumented": 1}\n', encoding="utf-8")
    with pytest.raises(generator.FormatError, match="undocumented"):
        generator.dictionary_fields(source, "payload")


def test_public_row_types_are_not_json_placeholders() -> None:
    """Listing and status fields publish their declared types."""
    generator = _generator()
    for module, symbol in (
        ("viewmodel.listing", "summary_row"),
        ("ui.cli.sessions_show", "_cmd_status"),
    ):
        fields = generator.dictionary_fields(generator.module_path(module), symbol)
        assert fields
        assert all(f.kind != "JSON" for f in fields)

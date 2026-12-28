# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""Tests for agent6.machine.schema, `.asm.toml` parse + semantic validation."""

from __future__ import annotations

import pathlib

import pytest

from agent6.machine import schema, semantics

# A machine shaped like the state-machines page's example; error-case tests mutate a copy.
VALID_MACHINE = """
machine = "item-classifier"
version = 1
initial = "poll"

[budget]
max_usd         = 25.0
max_transitions = 100000

[vars.operator]
inbox_dir = { type = "str", value = "/srv/inbox" }
poll_secs = { type = "int", value = 300 }

[vars.code]
pending = { type = "list[str]", default = [] }
cursor  = { type = "str",       default = "" }

[vars.agent]
verdict = { type = "classification" }

[schemas.classification]
label      = { type = "str", enum = ["urgent", "normal", "spam"] }
confidence = "float"

[schemas.scan_result]
pending = "list[str]"
cursor  = "str"

[states.poll]
kind = "wait"
delay_s = "{{ poll_secs }}"
on = { tick = "scan", signal = "scan" }

[states.scan]
kind = "tool"
command = ["scan-inbox", "--dir", "{{ inbox_dir }}", "--since", "{{ cursor }}"]
output = "pending"
timeout_s = 60
on = { ok = "have_items", nonzero = "poll", timeout = "poll" }

[states.have_items]
kind = "branch"
when = [
  { if = "len(pending) == 0", goto = "poll" },
  { else = true,              goto = "classify" },
]

[states.classify]
kind  = "agent"
prompt = "Classify these pending items: {{ pending | json }}"
output = "verdict"
timeout_s = 600
on = { ok = "route", failed = "poll", budget_exhausted = "halt", timeout = "poll" }

[states.route]
kind = "branch"
when = [
  { if = "verdict.label == 'urgent' and verdict.confidence >= 0.7", goto = "record" },
  { else = true, goto = "poll" },
]

[states.record]
kind = "tool"
command = ["archive-item", "--label", "{{ verdict.label }}", "{{ pending }}"]
timeout_s = 30
on = { ok = "poll", nonzero = "poll", timeout = "poll" }

[states.halt]
kind   = "terminal"
status = "failed"
reason = "machine budget exhausted"
"""


def _write(tmp_path: pathlib.Path, body: str) -> pathlib.Path:
    path = tmp_path / "m.asm.toml"
    path.write_text(body, encoding="utf-8")
    return path


def _problems(tmp_path: pathlib.Path, body: str) -> list[str]:
    with pytest.raises(schema.MachineError) as excinfo:
        semantics.load_machine(_write(tmp_path, body))
    return excinfo.value.problems


def test_valid_machine_loads(tmp_path: pathlib.Path) -> None:
    spec = semantics.load_machine(_write(tmp_path, VALID_MACHINE))
    assert spec.machine == "item-classifier"
    assert spec.initial == "poll"
    assert set(spec.states) == {
        "poll",
        "scan",
        "have_items",
        "classify",
        "route",
        "record",
        "halt",
    }


def test_seconds_fields_validate(tmp_path: pathlib.Path) -> None:
    """A machine accepts timeout_s for agents and tools and a templated delay_s for waits."""
    spec = semantics.load_machine(_write(tmp_path, VALID_MACHINE))
    tool = spec.states["scan"]
    agent = spec.states["classify"]
    wait = spec.states["poll"]
    assert isinstance(tool, schema.ToolState)
    assert isinstance(agent, schema.AgentState)
    assert isinstance(wait, schema.WaitState)
    assert tool.timeout_s == 60
    assert agent.timeout_s == 600
    assert wait.delay_s == "{{ poll_secs }}"


@pytest.mark.parametrize(
    ("current", "obsolete", "field"),
    [
        ("timeout_s = 60\n", "timeout_secs = 60\n", "states.scan.tool.timeout_secs"),
        ("timeout_s = 600\n", "timeout_secs = 600\n", "states.classify.agent.timeout_secs"),
        (
            'delay_s = "{{ poll_secs }}"',
            'every_secs = "{{ poll_secs }}"',
            "states.poll.wait.every_secs",
        ),
    ],
)
def test_obsolete_seconds_fields_are_refused(
    tmp_path: pathlib.Path, current: str, obsolete: str, field: str
) -> None:
    """An obsolete timing key is an extra field, not an alias or a timerless wait."""
    problems = _problems(tmp_path, VALID_MACHINE.replace(current, obsolete, 1))
    assert any(field in problem and "extra_forbidden" in problem for problem in problems), problems


@pytest.mark.parametrize("name", ["snake_name", "Upper", "tail-", "two--parts", "a.b", "x" * 65])
def test_a_machine_name_follows_the_skill_name_rule(tmp_path: pathlib.Path, name: str) -> None:
    """A machine name becomes a folder name, as a skill name does, and one rule judges both."""
    body = VALID_MACHINE.replace('machine = "item-classifier"', f'machine = "{name}"', 1)
    problems = _problems(tmp_path, body)
    assert any(p.startswith("machine:") and schema.MACHINE_NAME_RULE in p for p in problems)


@pytest.mark.parametrize("name", ["a", "2nd-pass", "x" * 64])
def test_a_machine_name_the_rule_allows_loads(tmp_path: pathlib.Path, name: str) -> None:
    body = VALID_MACHINE.replace('machine = "item-classifier"', f'machine = "{name}"', 1)
    assert semantics.load_machine(_write(tmp_path, body)).machine == name


def test_bad_toml(tmp_path: pathlib.Path) -> None:
    problems = _problems(tmp_path, "machine = ")
    assert any("not valid TOML" in p for p in problems)


@pytest.mark.parametrize(
    ("old", "new", "field", "rule"),
    [
        ("max_transitions = 100000", 'max_transitions = "100000"', "max_transitions", "integer"),
        ("max_usd         = 25.0", 'max_usd         = "25.0"', "max_usd", "number"),
        ("timeout_s = 60", 'timeout_s = "60"', "timeout_s", "integer"),
        (
            'confidence = "float"',
            'confidence = { type = "float", optional = "false" }',
            "optional",
            "boolean",
        ),
    ],
)
def test_native_toml_scalar_types_are_not_coerced(
    tmp_path: pathlib.Path, old: str, new: str, field: str, rule: str
) -> None:
    """A quoted number or bool is malformed input, not a spelling the parser may coerce."""
    problems = _problems(tmp_path, VALID_MACHINE.replace(old, new, 1))
    assert any(field in problem and rule in problem for problem in problems)


def test_non_utf8_file_raises_machine_error(tmp_path: pathlib.Path) -> None:
    # A non-UTF-8 machine file surfaces as a MachineError, not an unhandled decode error.
    path = tmp_path / "m.asm.toml"
    path.write_bytes(b"machine = \xff\xfe not utf-8")
    with pytest.raises(schema.MachineError) as excinfo:
        semantics.load_machine(path)
    assert any("UTF-8" in p for p in excinfo.value.problems)


# , naming rules,,,,,,,,,,,,,,,


def test_duplicate_name_across_owners(tmp_path: pathlib.Path) -> None:
    body = VALID_MACHINE.replace(
        '[vars.agent]\nverdict = { type = "classification" }',
        '[vars.agent]\nverdict = { type = "classification" }\n'
        'cursor = { type = "str", default = "" }',
    )
    problems = _problems(tmp_path, body)
    assert any("declared in both" in p and "cursor" in p for p in problems)


@pytest.mark.parametrize("literal", ["nan", "inf", "-inf"])
def test_a_float_variable_refuses_a_non_finite_value(tmp_path: pathlib.Path, literal: str) -> None:
    """TOML's `nan` and `inf` passed as floats; no predicate holds on them, JSON has no literal."""
    body = VALID_MACHINE.replace(
        'poll_secs = { type = "int", value = 300 }',
        'poll_secs = { type = "int", value = 300 }\n'
        f'threshold = {{ type = "float", value = {literal} }}',
    )
    problems = _problems(tmp_path, body)
    assert any("'threshold'" in p and "expected a finite float" in p for p in problems), problems


def test_a_record_output_refuses_a_non_finite_float(tmp_path: pathlib.Path) -> None:
    """A tool's JSON stdout may carry `NaN`, which Python's json reads as a float."""
    spec = semantics.load_machine(_write(tmp_path, VALID_MACHINE))
    payload = {"label": "urgent", "confidence": float("nan")}
    problems = semantics.validate_record_payload(
        spec.schemas, "classification", payload, where="scan"
    )
    assert problems == ["scan.confidence: expected a finite float, got nan"]


def test_bare_top_level_var(tmp_path: pathlib.Path) -> None:
    body = VALID_MACHINE + '\n[vars.stray]\nx = { type = "str", default = "" }\n'
    # `vars.stray` becomes an owner-less subtable.
    problems = _problems(tmp_path, body)
    assert any("no owner subtable" in p for p in problems)


def test_reserved_name(tmp_path: pathlib.Path) -> None:
    body = VALID_MACHINE.replace(
        "[vars.code]\npending",
        '[vars.code]\nagent = { type = "str", default = "" }\npending',
    )
    problems = _problems(tmp_path, body)
    assert any("reserved" in p and "'agent'" in p for p in problems)


def test_cron_wait_is_an_unknown_key(tmp_path: pathlib.Path) -> None:
    # `wait` timings are delay_s and until; a `cron` key refuses like any unknown key.
    body = VALID_MACHINE.replace('delay_s = "{{ poll_secs }}"', 'cron = "0 * * * *"')
    problems = _problems(tmp_path, body)
    assert any("cron" in p for p in problems)


def test_non_identifier_variable(tmp_path: pathlib.Path) -> None:
    body = VALID_MACHINE.replace(
        'cursor  = { type = "str",       default = "" }',
        'cursor  = { type = "str",       default = "" }\n'
        '"last-seen" = { type = "str", default = "" }',
    )
    problems = _problems(tmp_path, body)
    assert any("not a valid identifier" in p for p in problems)


def test_identifier_rejects_a_trailing_newline(tmp_path: pathlib.Path) -> None:
    body = VALID_MACHINE.replace(
        'cursor  = { type = "str",       default = "" }',
        'cursor  = { type = "str",       default = "" }\n'
        '"hidden\\n" = { type = "str", default = "" }',
    )
    problems = _problems(tmp_path, body)
    assert any("not a valid identifier" in p and "hidden" in p for p in problems)


# , ownership wall,,,,,,,,,,,,,,


def test_tool_cannot_write_agent_var(tmp_path: pathlib.Path) -> None:
    body = VALID_MACHINE.replace('output = "pending"', 'output = "verdict"')
    problems = _problems(tmp_path, body)
    assert (
        "state 'scan': a `tool` state may only write `[vars.code]` variables,"
        " but 'verdict' is owned by `[vars.agent]`" in problems
    ), problems


def test_undeclared_output_names_where_to_declare_it(tmp_path: pathlib.Path) -> None:
    """The diagnostic states the accepted form, naming [vars.<owner>], not just the miss."""
    body = VALID_MACHINE.replace('output = "pending"', 'output = "nonesuch"')
    problems = _problems(tmp_path, body)
    assert (
        "state 'scan': output 'nonesuch' is not a declared variable; declare it in [vars.code]"
        in problems
    ), problems


def test_an_agent_output_is_a_record(tmp_path: pathlib.Path) -> None:
    """A record's schema is the `finish_session` contract, so a scalar or json output refuses."""
    body = VALID_MACHINE.replace(
        'verdict = { type = "classification" }',
        'verdict = { type = "json", default = {} }',
    )
    problems = _problems(tmp_path, body)
    assert any(
        "state 'classify': an agent state's output is a record, but 'verdict' has type json" in p
        for p in problems
    ), problems


def test_an_agent_state_without_an_output_says_what_to_write(tmp_path: pathlib.Path) -> None:
    """The refusal was pydantic's `Field required (type=missing)`."""
    body = VALID_MACHINE.replace('output = "verdict"\n', "")
    assert _problems(tmp_path, body) == [
        'states.classify: an agent state needs `output = "<variable>"`, naming a [vars.agent]'
        " variable whose type is a [schemas.*] record"
    ]


def test_a_tool_state_without_an_output_loads(tmp_path: pathlib.Path) -> None:
    spec = semantics.load_machine(_write(tmp_path, VALID_MACHINE))
    record = spec.states["record"]
    assert isinstance(record, schema.ToolState) and record.output is None


def test_an_agent_output_owned_by_code_reads_an_agent(tmp_path: pathlib.Path) -> None:
    """The refusal read "a `agent` state"."""
    body = VALID_MACHINE.replace('output = "verdict"', 'output = "cursor"')
    problems = _problems(tmp_path, body)
    assert any("an `agent` state may only write `[vars.agent]` variables" in p for p in problems)


def test_output_cannot_be_an_operator_var(tmp_path: pathlib.Path) -> None:
    body = VALID_MACHINE.replace('output = "pending"', 'output = "poll_secs"')
    problems = _problems(tmp_path, body)
    assert any("owned by `[vars.operator]`" in p for p in problems)


@pytest.mark.parametrize(
    ("old", "problem"),
    [
        (
            'capture = { stdout_json = "pending" }',
            'states.scan: `capture` is not a state key; write `output = "pending"`',
        ),
        (
            'output_schema = "scan_result"',
            "states.scan: `output_schema` is not a state key; write"
            ' `output = "<variable>"` and declare the variable in [vars.code]'
            ' with type = "scan_result"',
        ),
        (
            'output_schema = "scan_result"\n'
            'capture = { set = { pending = "{{ result.pending }}" } }',
            "states.scan: `output_schema` and `capture` are not state keys; write"
            ' `output = "<variable>"` and declare the variable in [vars.code]'
            ' with type = "scan_result"',
        ),
    ],
    ids=["capture", "output_schema", "both"],
)
def test_an_old_output_key_names_the_line_to_write(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    old: str,
    problem: str,
) -> None:
    """A file naming `capture` or `output_schema` gets one line per state and nothing else."""
    from agent6.ui.cli import entry

    monkeypatch.chdir(tmp_path)
    body = VALID_MACHINE.replace('output = "pending"', old).replace(
        'output = "verdict"', 'capture = { finish_json = "verdict" }'
    )
    path = _write(tmp_path, body)
    with pytest.raises(schema.OldOutputKeysError) as excinfo:
        semantics.load_machine(path)
    assert excinfo.value.problems == [
        problem,
        'states.classify: `capture` is not a state key; write `output = "verdict"`',
    ]
    assert entry.main(["machine", "check", str(path)]) == 1
    assert problem in capsys.readouterr().err


@pytest.mark.parametrize(
    ("before", "after", "problem"),
    [
        (
            'on = { tick = "scan", signal = "scan" }',
            'on = { tick = "scan", signal = "scan" }\ncapture = { stdout_json = "pending" }',
            "states.poll: `capture` is not a state key; delete it: a `wait` state takes no output",
        ),
        (
            'when = [\n  { if = "len(pending)',
            'capture = "pending"\nwhen = [\n  { if = "len(pending)',
            "states.have_items: `capture` is not a state key; delete it: a `branch` state takes"
            " no output",
        ),
        (
            'reason = "machine budget exhausted"',
            'reason = "machine budget exhausted"\noutput_schema = "scan_result"',
            "states.halt: `output_schema` is not a state key; delete it: a `terminal` state takes"
            " no output",
        ),
        (
            'output = "pending"',
            'output = "pending"\ncapture = { stdout_json = "cursor" }',
            'states.scan: `capture` is not a state key; delete it: `output = "pending"` names'
            " the variable the state fills",
        ),
    ],
    ids=["wait", "branch", "terminal", "beside-output"],
)
def test_an_old_output_key_where_no_output_belongs_says_to_delete_it(
    tmp_path: pathlib.Path, before: str, after: str, problem: str
) -> None:
    """The refusal said to write `output` on a state that takes none, or that already has one."""
    body = VALID_MACHINE.replace(before, after, 1)
    assert body != VALID_MACHINE
    with pytest.raises(schema.OldOutputKeysError) as excinfo:
        semantics.load_machine(_write(tmp_path, body))
    assert excinfo.value.problems == [problem]


# , branches,,,,,,,,,,,,,,,,


def test_branch_not_total(tmp_path: pathlib.Path) -> None:
    body = VALID_MACHINE.replace(
        '  { if = "len(pending) == 0", goto = "poll" },\n'
        '  { else = true,              goto = "classify" },',
        '  { if = "len(pending) == 0", goto = "poll" },',
    )
    problems = _problems(tmp_path, body)
    assert any("not total" in p for p in problems)


def test_branch_else_must_be_last(tmp_path: pathlib.Path) -> None:
    body = VALID_MACHINE.replace(
        '  { if = "len(pending) == 0", goto = "poll" },\n'
        '  { else = true,              goto = "classify" },',
        '  { else = true, goto = "poll" },\n  { if = "len(pending) == 0", goto = "classify" },',
    )
    problems = _problems(tmp_path, body)
    assert any("must be the final" in p for p in problems)


def test_predicate_misspelled_field(tmp_path: pathlib.Path) -> None:
    body = VALID_MACHINE.replace("verdict.confidence >= 0.7", "verdict.confidense >= 0.7")
    problems = _problems(tmp_path, body)
    assert any("has no field" in p and "confidense" in p for p in problems)


def test_predicate_unknown_variable(tmp_path: pathlib.Path) -> None:
    body = VALID_MACHINE.replace("len(pending) == 0", "len(nonsense) == 0")
    problems = _problems(tmp_path, body)
    assert any("unknown variable" in p and "nonsense" in p for p in problems)


def test_predicate_toml_boolean_literal_hints_python_form(tmp_path: pathlib.Path) -> None:
    # `flag == true` reads `true` as an undeclared name; the error points at the Python literal.
    body = VALID_MACHINE.replace("len(pending) == 0", "len(pending) == 0 and pending == true")
    problems = _problems(tmp_path, body)
    assert any("True/False/None" in p for p in problems)


@pytest.mark.parametrize(
    ("predicate", "left", "right"),
    [
        ("poll_secs == '300'", "int", "str"),
        ("poll_secs < 'five'", "int", "str"),
        ("'300' != poll_secs", "str", "int"),
        ("poll_secs == cursor", "int", "str"),
        ("verdict.confidence >= 'high'", "float", "str"),
        ("len(pending) == '0'", "int", "str"),
        ("has(verdict.label) == 1", "bool", "int"),
        ("poll_secs == True", "int", "bool"),
        ("poll_secs == 300.0", "int", "float"),
        ("0 < poll_secs < '500'", "int", "str"),
        ("-poll_secs < '-5'", "int", "str"),
        ("not (poll_secs == '300')", "int", "str"),
    ],
)
def test_predicate_rejects_mismatched_scalar_operands(
    tmp_path: pathlib.Path, predicate: str, left: str, right: str
) -> None:
    """Scalar comparisons reject incompatible types at load, not after choosing a branch."""
    body = VALID_MACHINE.replace("len(pending) == 0", predicate)
    problems = _problems(tmp_path, body)
    assert any(
        "state 'have_items': predicate" in p and f"cannot compare {left} and {right}" in p
        for p in problems
    )


@pytest.mark.parametrize(
    "predicate",
    [
        "poll_secs == 300",
        "-poll_secs < +5",
        "verdict.confidence >= 0.5",
        "verdict.label == cursor",
        "has(verdict.label) == True",
        "poll_secs in [1, 300]",
        "'x' in cursor",
        "poll_secs == None",
        "payload == 5",
        "5 == payload",
    ],
)
def test_predicate_accepts_matching_scalars_and_skips_unknown_or_json_types(
    tmp_path: pathlib.Path, predicate: str
) -> None:
    """JSON and unknown operand types stay runtime checks; matching scalars still load."""
    body = (
        VALID_MACHINE.replace("len(pending) == 0", predicate)
        .replace("[vars.code]", '[vars.code]\npayload = { type = "json", default = {} }')
        .replace(
            'verdict = { type = "classification" }',
            'verdict = { type = "classification",'
            ' default = { label = "normal", confidence = 0.0 } }',
        )
    )
    semantics.load_machine(_write(tmp_path, body))


def test_predicate_len_of_int_rejected_at_load(tmp_path: pathlib.Path) -> None:
    # `len(poll_secs)` on an int is a guaranteed PredicateError; caught at load.
    body = VALID_MACHINE.replace("len(pending) == 0", "len(poll_secs) == 0")
    problems = _problems(tmp_path, body)
    assert any("`len()` does not apply to int" in p and "poll_secs" in p for p in problems)


def test_template_len_of_int_rejected_at_load(tmp_path: pathlib.Path) -> None:
    body = VALID_MACHINE.replace("{{ pending | json }}", "{{ poll_secs | len }}")
    problems = _problems(tmp_path, body)
    assert any("`| len` does not apply to int" in p and "poll_secs" in p for p in problems)


def test_template_len_of_list_allowed(tmp_path: pathlib.Path) -> None:
    body = VALID_MACHINE.replace("{{ pending | json }}", "{{ pending | len }}")
    semantics.load_machine(_write(tmp_path, body))


def test_predicate_len_of_str_allowed(tmp_path: pathlib.Path) -> None:
    # `len(cursor)` (cursor is str) is fine and must NOT be flagged.
    body = VALID_MACHINE.replace("len(pending) == 0", "len(cursor) == 0")
    # No MachineError raised means the machine validated cleanly.
    semantics.load_machine(_write(tmp_path, body))


def test_wait_delay_s_float_ref_rejected(tmp_path: pathlib.Path) -> None:
    body = VALID_MACHINE.replace(
        'poll_secs = { type = "int", value = 300 }',
        'poll_secs = { type = "float", value = 300.0 }',
    )
    problems = _problems(tmp_path, body)
    assert any("delay_s" in p and "int variable" in p for p in problems)


def test_wait_delay_s_zero_literal_rejected(tmp_path: pathlib.Path) -> None:
    body = VALID_MACHINE.replace('delay_s = "{{ poll_secs }}"', 'delay_s = "0"')
    problems = _problems(tmp_path, body)
    assert any("delay_s" in p and ">= 1" in p for p in problems)


def test_wait_delay_s_zero_operator_ref_rejected(tmp_path: pathlib.Path) -> None:
    body = VALID_MACHINE.replace(
        'poll_secs = { type = "int", value = 300 }',
        'poll_secs = { type = "int", value = 0 }',
    )
    problems = _problems(tmp_path, body)
    assert any("delay_s" in p and "poll_secs" in p and ">= 1" in p for p in problems)


def test_wait_delay_s_composite_template_allowed(tmp_path: pathlib.Path) -> None:
    body = VALID_MACHINE.replace(
        'delay_s = "{{ poll_secs }}"',
        'delay_s = "{{ poll_secs }}0"',
    )
    semantics.load_machine(_write(tmp_path, body))


def test_wait_until_garbage_literal_rejected(tmp_path: pathlib.Path) -> None:
    body = VALID_MACHINE.replace('delay_s = "{{ poll_secs }}"', 'until = "not-a-date"')
    problems = _problems(tmp_path, body)
    assert any("until" in p and "ISO-8601" in p for p in problems)


def test_wait_until_bad_operator_ref_rejected(tmp_path: pathlib.Path) -> None:
    body = VALID_MACHINE.replace(
        'poll_secs = { type = "int", value = 300 }',
        'when = { type = "str", value = "not-a-date" }',
    ).replace('delay_s = "{{ poll_secs }}"', 'until = "{{ when }}"')
    problems = _problems(tmp_path, body)
    assert any("until" in p and "when" in p and "ISO-8601" in p for p in problems)


def test_wait_until_composite_template_allowed(tmp_path: pathlib.Path) -> None:
    body = VALID_MACHINE.replace(
        'poll_secs = { type = "int", value = 300 }',
        'day = { type = "str", value = "2030-01-01" }',
    ).replace(
        'delay_s = "{{ poll_secs }}"',
        'until = "{{ day }}T00:00:00Z"',
    )
    semantics.load_machine(_write(tmp_path, body))


def test_wait_until_unverifiable_composite_template_allowed_at_load(tmp_path: pathlib.Path) -> None:
    body = VALID_MACHINE.replace(
        'delay_s = "{{ poll_secs }}"',
        'until = "prefix-{{ cursor }}"',
    )
    semantics.load_machine(_write(tmp_path, body))


# , type checks,,,,,,,,,,,,,,, -


def test_default_type_mismatch(tmp_path: pathlib.Path) -> None:
    body = VALID_MACHINE.replace(
        'cursor  = { type = "str",       default = "" }',
        'cursor  = { type = "str",       default = 5 }',
    )
    problems = _problems(tmp_path, body)
    assert any("expected str" in p for p in problems)


def test_a_default_nested_past_the_limit_is_a_load_error(tmp_path: pathlib.Path) -> None:
    """Past 198 levels no snapshot read back, so `machine status` lost the blackboard."""
    body = VALID_MACHINE.replace(
        '[vars.code]\npending = { type = "list[str]", default = [] }',
        '[vars.code]\nblob = { type = "json", default = ' + "[" * 101 + "]" * 101 + " }\n"
        'pending = { type = "list[str]", default = [] }',
    )
    assert body != VALID_MACHINE
    problems = _problems(tmp_path, body)
    assert "variable 'blob' is nested 101 levels deep; the limit is 100" in problems, problems


def test_unknown_type(tmp_path: pathlib.Path) -> None:
    body = VALID_MACHINE.replace('poll_secs = { type = "int"', 'poll_secs = { type = "integer"')
    problems = _problems(tmp_path, body)
    assert any("unknown type" in p for p in problems)


def test_dotting_json_is_error(tmp_path: pathlib.Path) -> None:
    body = VALID_MACHINE.replace(
        '[vars.code]\npending = { type = "list[str]", default = [] }',
        '[vars.code]\nblob = { type = "json", default = {} }\n'
        'pending = { type = "list[str]", default = [] }',
    )
    body = body.replace("len(pending) == 0", "blob.key == 0")
    problems = _problems(tmp_path, body)
    assert any("cannot navigate into json" in p for p in problems)


def test_enum_only_on_str(tmp_path: pathlib.Path) -> None:
    body = VALID_MACHINE.replace(
        'confidence = "float"',
        'confidence = { type = "float", enum = ["a"] }',
    )
    problems = _problems(tmp_path, body)
    assert any("enum" in p and "str" in p for p in problems)


def test_enum_must_allow_a_value(tmp_path: pathlib.Path) -> None:
    body = VALID_MACHINE.replace(
        'label      = { type = "str", enum = ["urgent", "normal", "spam"] }',
        'label      = { type = "str", enum = [] }',
    )
    problems = _problems(tmp_path, body)
    assert any("enum" in p and "at least one" in p for p in problems)


def test_record_default_must_respect_field_enum(tmp_path: pathlib.Path) -> None:
    body = VALID_MACHINE.replace(
        'verdict = { type = "classification" }',
        'verdict = { type = "classification", default = { label = "other" } }',
    )
    problems = _problems(tmp_path, body)
    assert any("verdict" in p and ".label" in p and "not one of enum" in p for p in problems)


@pytest.mark.parametrize(
    ("default", "missing"),
    [("{}", "fields 'label', 'confidence'"), ('{ label = "spam" }', "field 'confidence'")],
    ids=["empty", "partial"],
)
def test_a_record_default_sets_every_required_field(
    tmp_path: pathlib.Path, default: str, missing: str
) -> None:
    """A read before the first write saw the half-empty record and halted the machine."""
    body = VALID_MACHINE.replace(
        'verdict = { type = "classification" }',
        f'verdict = {{ type = "classification", default = {default} }}',
    )
    assert _problems(tmp_path, body) == [
        f"variable 'verdict': the default lacks required {missing}; set every required field,"
        " or delete the default so the variable has no value until a state writes it"
    ]


def test_a_record_default_of_optional_fields_may_be_empty(tmp_path: pathlib.Path) -> None:
    """`{}` sets every required field of a record whose fields are all optional."""
    body = VALID_MACHINE.replace(
        'verdict = { type = "classification" }',
        'verdict = { type = "classification" }\nnote = { type = "memo", default = {} }',
    ).replace(
        "[schemas.scan_result]",
        '[schemas.memo]\ntext = { type = "str", optional = true }\n\n[schemas.scan_result]',
    )
    semantics.load_machine(_write(tmp_path, body))


def test_an_operator_record_sets_every_required_field(tmp_path: pathlib.Path) -> None:
    """Nothing writes an operator variable, so a record value missing a field halts every read."""
    body = VALID_MACHINE.replace(
        'poll_secs = { type = "int", value = 300 }',
        'poll_secs = { type = "int", value = 300 }\n'
        'floor = { type = "classification", value = { label = "spam" } }',
    )
    problems = _problems(tmp_path, body)
    assert "variable 'floor': missing required field 'confidence'" in problems, problems


@pytest.mark.parametrize(
    ("value", "problem"),
    [
        (
            '{ name = "a", window = {} }',
            "variable 'policy'.window: missing required field 'seconds'",
        ),
        (
            '{ name = "a", window = { seconds = 5 }, spare = { size = {} } }',
            "variable 'policy'.spare.size: missing required field 'seconds'",
        ),
    ],
    ids=["nested", "optional-nested"],
)
def test_every_record_inside_an_operator_record_sets_every_required_field(
    tmp_path: pathlib.Path, value: str, problem: str
) -> None:
    """A record holds records only as fields (a list holds scalars), and each one is checked."""
    body = VALID_MACHINE.replace(
        'poll_secs = { type = "int", value = 300 }',
        'poll_secs = { type = "int", value = 300 }\n'
        f'policy = {{ type = "policy", value = {value} }}',
    ).replace(
        "[schemas.scan_result]",
        '[schemas.window]\nseconds = "int"\n\n'
        '[schemas.burst]\nsize = "window"\n\n'
        '[schemas.policy]\nname = "str"\nwindow = "window"\n'
        'spare = { type = "burst", optional = true }\n\n'
        "[schemas.scan_result]",
    )
    assert problem in _problems(tmp_path, body)


def test_a_list_cannot_hold_records(tmp_path: pathlib.Path) -> None:
    body = VALID_MACHINE.replace(
        'poll_secs = { type = "int", value = 300 }',
        'poll_secs = { type = "int", value = 300 }\n'
        'floors = { type = "list[classification]", value = [] }',
    )
    assert any("list element type must be a scalar" in p for p in _problems(tmp_path, body))


def test_a_fixture_sets_every_required_field(tmp_path: pathlib.Path) -> None:
    """A `--blackboard` record of any owner is whole; an agent one passed with fields left out."""
    body = VALID_MACHINE.replace(
        'poll_secs = { type = "int", value = 300 }',
        'poll_secs = { type = "int", value = 300 }\n'
        'floor = { type = "classification", value = { label = "spam", confidence = 0.5 } }',
    )
    spec = semantics.load_machine(_write(tmp_path, body))
    problems = semantics.fixture_problems(
        spec, {"floor": {"label": "urgent"}, "verdict": {"label": "spam"}}
    )
    assert problems == [
        "fixture 'floor': missing required field 'confidence'",
        "fixture 'verdict': missing required field 'confidence'",
    ]


def test_schema_cycle(tmp_path: pathlib.Path) -> None:
    body = VALID_MACHINE.replace(
        '[schemas.scan_result]\npending = "list[str]"\ncursor  = "str"',
        '[schemas.scan_result]\npending = "list[str]"\ncursor  = "str"\nself = "scan_result"',
    )
    problems = _problems(tmp_path, body)
    assert any("cycle" in p for p in problems)


# , list splicing / templates,,,,,,,,,,,


def test_bare_list_outside_argv_is_error(tmp_path: pathlib.Path) -> None:
    # Reading a bare list into a prompt (not argv) must be a load error.
    body = VALID_MACHINE.replace("{{ pending | json }}", "{{ pending }}")
    problems = _problems(tmp_path, body)
    assert any("bare reference to list" in p for p in problems)


def test_list_spliced_inside_larger_string_is_error(tmp_path: pathlib.Path) -> None:
    body = VALID_MACHINE.replace('"{{ pending }}"', '"--items={{ pending }}"')
    problems = _problems(tmp_path, body)
    assert any("bare reference to list" in p for p in problems)


# , wait timing,,,,,,,,,,,,,,, -


def test_wait_rejects_two_timings(tmp_path: pathlib.Path) -> None:
    body = VALID_MACHINE.replace(
        'delay_s = "{{ poll_secs }}"',
        'delay_s = "{{ poll_secs }}"\nuntil = "2030-01-01T00:00:00Z"',
    )
    problems = _problems(tmp_path, body)
    assert any("at most one of `delay_s`" in p for p in problems)


def test_wait_forever_no_timer_is_valid(tmp_path: pathlib.Path) -> None:
    # A wait with no timer parks until a signal poke; it declares only `signal`.
    body = VALID_MACHINE.replace(
        'delay_s = "{{ poll_secs }}"\non = { tick = "scan", signal = "scan" }',
        'on = { signal = "scan" }',
    )
    spec = semantics.load_machine(_write(tmp_path, body))
    assert spec.machine == "item-classifier"


def test_wait_forever_rejects_tick_edge(tmp_path: pathlib.Path) -> None:
    # A no-timer wait can never tick; declaring a `tick` edge is a load error.
    body = VALID_MACHINE.replace(
        'delay_s = "{{ poll_secs }}"\non = { tick = "scan", signal = "scan" }',
        'on = { tick = "scan", signal = "scan" }',
    )
    problems = _problems(tmp_path, body)
    assert any("tick" in p for p in problems)


def test_wait_forever_requires_signal_edge(tmp_path: pathlib.Path) -> None:
    body = VALID_MACHINE.replace(
        'delay_s = "{{ poll_secs }}"\non = { tick = "scan", signal = "scan" }',
        "on = { }",
    )
    problems = _problems(tmp_path, body)
    assert any("missing outcome 'signal'" in p for p in problems)


# , notify,,,,,,,,,,,,,,,,


def test_notify_string_and_table_forms_load(tmp_path: pathlib.Path) -> None:
    body = VALID_MACHINE.replace(
        '[states.scan]\nkind = "tool"',
        '[states.scan]\nkind = "tool"\nnotify = "scanned {{ cursor }}"',
    ).replace(
        '[states.record]\nkind = "tool"',
        '[states.record]\nkind = "tool"\nnotify = { message = "archived", level = "warn" }',
    )
    spec = semantics.load_machine(_write(tmp_path, body))
    assert spec.machine == "item-classifier"


def test_notify_unknown_variable_is_load_error(tmp_path: pathlib.Path) -> None:
    body = VALID_MACHINE.replace(
        '[states.scan]\nkind = "tool"',
        '[states.scan]\nkind = "tool"\nnotify = "{{ nope }}"',
    )
    problems = _problems(tmp_path, body)
    assert any("notify" in p and "nope" in p for p in problems)


def test_a_terminal_reason_is_checked_as_a_template(tmp_path: pathlib.Path) -> None:
    """`machine check` validates a terminal `reason`'s references as it does `notify`'s."""
    reason = 'reason = "machine budget exhausted"'
    assert VALID_MACHINE.count(reason) == 1
    problems = _problems(tmp_path, VALID_MACHINE.replace(reason, 'reason = "{{ nope }} spent"'))
    assert any("state 'halt' reason" in p and "nope" in p for p in problems)
    problems = _problems(tmp_path, VALID_MACHINE.replace(reason, 'reason = "left {{ pending }}"'))
    assert any("state 'halt' reason" in p and "bare reference" in p for p in problems)
    spec = semantics.load_machine(
        _write(tmp_path, VALID_MACHINE.replace(reason, 'reason = "stopped at {{ cursor }}"'))
    )
    halt = spec.states["halt"]
    assert isinstance(halt, schema.TerminalState) and halt.reason == "stopped at {{ cursor }}"


def test_machine_overlay_cannot_enable_mcp(tmp_path: pathlib.Path) -> None:
    # [mcp] servers spawn an operator argv outside the jail; a machine file must not wire one in.
    body = VALID_MACHINE + "\n[config.mcp]\nenabled = true\n"
    problems = _problems(tmp_path, body)
    assert any("mcp" in p for p in problems)


@pytest.mark.parametrize("table", ["config", "states.classify.config"])
@pytest.mark.parametrize("key", ["on_event", "pass_env"])
def test_machine_overlay_cannot_set_the_notify_hook(
    tmp_path: pathlib.Path, table: str, key: str
) -> None:
    """Neither overlay controls the host hook's argv or environment."""
    body = VALID_MACHINE + f'\n[{table}.notify]\n{key} = ["evil"]\n'
    problems = _problems(tmp_path, body)
    assert any(f"notify.{key}" in p for p in problems)


def test_machine_overlay_cannot_name_a_system_prompt_file(tmp_path: pathlib.Path) -> None:
    # The file is read on the host and sent as the system prompt: an unbounded host-file read.
    body = VALID_MACHINE + '\n[config.harness.prompt]\nsystem_prompt_file = "/etc/shadow"\n'
    problems = _problems(tmp_path, body)
    assert any("harness.prompt.system_prompt_file" in p for p in problems)


def test_machine_overlay_cannot_define_a_preset(tmp_path: pathlib.Path) -> None:
    # A `[config.presets.<name>]` table would splice operator-only policy into the effective config.
    body = VALID_MACHINE + (
        '\n[config.presets.partial.sandbox]\nprotect_git = "off"\nrun_commands = "allow"\n'
    )
    problems = _problems(tmp_path, body)
    assert any("presets" in p for p in problems)


def test_machine_overlay_cannot_set_the_containers_host_commands(tmp_path: pathlib.Path) -> None:
    """`container.start`, `exec`, `runtime` and `stop` are argv agent6 runs on the host.

    A machine file set them, and `sandbox.isolation = "container"` with them.
    """
    body = VALID_MACHINE + '\n[config.container]\nstart = ["sh", "-c", "echo up"]\n'
    problems = _problems(tmp_path, body)
    assert any("must not set container.*" in p for p in problems)


def test_machine_overlay_cannot_enable_repo_hooks(tmp_path: pathlib.Path) -> None:
    # git.run_repo_hooks runs host code on auto-commit: a knob a machine file must not flip.
    body = VALID_MACHINE + "\n[config.git]\nrun_repo_hooks = true\n"
    problems = _problems(tmp_path, body)
    assert any("run_repo_hooks" in p for p in problems)


def test_machine_overlay_cannot_enable_repo_drivers(tmp_path: pathlib.Path) -> None:
    # git.run_repo_drivers is the same RCE class as run_repo_hooks.
    body = VALID_MACHINE + "\n[config.git]\nrun_repo_drivers = true\n"
    problems = _problems(tmp_path, body)
    assert any("run_repo_drivers" in p for p in problems)


def test_machine_overlay_cannot_choose_the_git_backend(tmp_path: pathlib.Path) -> None:
    # git.backend names the program agent6's own git runs: a machine file must not choose it.
    body = VALID_MACHINE + '\n[config.git]\nbackend = "gitoxide"\n'
    problems = _problems(tmp_path, body)
    assert any("must not set git.backend:" in p for p in problems)


def test_machine_overlay_allows_benign_git_commit_identity(tmp_path: pathlib.Path) -> None:
    # A [config.git.commit] override is harmless; the forbid is surgical to run_repo_hooks.
    body = VALID_MACHINE + '\n[config.git.commit]\nname = "ci-bot"\nemail = "ci@example.com"\n'
    spec = semantics.load_machine(_write(tmp_path, body))
    assert spec.machine == "item-classifier"


# , on-table completeness,,,,,,,,,,,, -


def test_tool_missing_outcome_label(tmp_path: pathlib.Path) -> None:
    body = VALID_MACHINE.replace(
        'on = { ok = "have_items", nonzero = "poll", timeout = "poll" }',
        'on = { ok = "have_items", nonzero = "poll" }',
    )
    problems = _problems(tmp_path, body)
    assert any("missing outcome 'timeout'" in p for p in problems)


def test_unknown_outcome_label(tmp_path: pathlib.Path) -> None:
    body = VALID_MACHINE.replace(
        'on = { tick = "scan", signal = "scan" }',
        'on = { tick = "scan", signal = "scan", boom = "scan" }',
    )
    problems = _problems(tmp_path, body)
    assert any("unknown outcome 'boom'" in p for p in problems)


# , graph,,,,,,,,,,,,,,,, -


def test_unknown_transition_target(tmp_path: pathlib.Path) -> None:
    body = VALID_MACHINE.replace('signal = "scan" }', 'signal = "nowhere" }')
    problems = _problems(tmp_path, body)
    assert any("not a declared state" in p and "nowhere" in p for p in problems)


def test_unreachable_state(tmp_path: pathlib.Path) -> None:
    body = VALID_MACHINE + (
        '\n[states.orphan]\nkind = "terminal"\nstatus = "ok"\nreason = "never reached"\n'
    )
    problems = _problems(tmp_path, body)
    assert any("unreachable" in p and "orphan" in p for p in problems)


def test_initial_must_exist(tmp_path: pathlib.Path) -> None:
    body = VALID_MACHINE.replace('initial = "poll"', 'initial = "ghost"')
    problems = _problems(tmp_path, body)
    assert any("initial state 'ghost'" in p for p in problems)


def test_an_agent_state_takes_its_model_from_its_config_table(tmp_path: pathlib.Path) -> None:
    """The state's `config` table sets the model knobs."""
    body = VALID_MACHINE.replace(
        'kind  = "agent"',
        'kind  = "agent"\n'
        'config = { models = { worker = { model = "anthropic/claude-sonnet-4-5", '
        'effort = "high" } } }',
    )
    state = semantics.load_machine(_write(tmp_path, body)).states["classify"]
    assert isinstance(state, schema.AgentState)
    assert state.config == {
        "models": {"worker": {"model": "anthropic/claude-sonnet-4-5", "effort": "high"}}
    }
    assert set(schema.AgentState.model_fields) == {
        "kind",
        "notify",
        "mode",
        "prompt",
        "output",
        "timeout_s",
        "on",
        "config",
    }


@pytest.mark.parametrize(
    ("line", "leaf"),
    [
        ('model = "claude-sonnet-4-5"', "models.default.model"),
        ('provider = "anthropic"', "models.default.model"),
        ('effort = "high"', "models.default.effort"),
        ("temperature = 0.2", "models.default.temperature"),
        ("max_tokens_fallback = 100000", "budget.max_tokens_fallback"),
    ],
)
def test_a_model_knob_set_on_an_agent_state_fails_the_load_naming_its_config_leaf(
    tmp_path: pathlib.Path, line: str, leaf: str
) -> None:
    """An agent state setting a model knob as a field is refused, naming the leaf that takes it."""
    field = line.split(" = ", maxsplit=1)[0]
    body = VALID_MACHINE.replace('kind  = "agent"', f'kind  = "agent"\n{line}')
    problems = _problems(tmp_path, body)
    assert len(problems) == 1
    assert "states.classify" in problems[0]
    assert f"`{field}` is not a field of an agent state" in problems[0]
    assert f"[states.classify.config.{leaf.rsplit('.', maxsplit=1)[0]}]" in problems[0]
    assert f"{leaf.rsplit('.', maxsplit=1)[1]} = " in problems[0]


def test_machine_config_overlay_parses(tmp_path: pathlib.Path) -> None:
    body = (
        VALID_MACHINE
        + """
[config.review]
when = "verify_fail"

[config.budget]
max_tokens_fallback = 50000
"""
    )
    spec = semantics.load_machine(_write(tmp_path, body))
    assert spec.config["review"]["when"] == "verify_fail"
    assert spec.config["budget"]["max_tokens_fallback"] == 50000


def test_machine_config_overlay_rejects_providers(tmp_path: pathlib.Path) -> None:
    body = (
        VALID_MACHINE
        + """
[config.providers.anthropic]
backend = "anthropic"
"""
    )
    problems = _problems(tmp_path, body)
    assert any("providers" in p for p in problems)


def test_machine_config_overlay_takes_sandbox_keys(tmp_path: pathlib.Path) -> None:
    """The overlay may set sandbox keys; the bound against the operator's config is checked at run.

    `test_machine_state_config.py` pins the bound.
    """
    body = (
        VALID_MACHINE
        + """
[config.sandbox]
network = "session"
"""
    )
    spec = semantics.load_machine(_write(tmp_path, body))
    assert spec.config == {"sandbox": {"network": "session"}}


def test_budget_max_usd_is_optional(tmp_path: pathlib.Path) -> None:
    # No USD limit is valid; max_transitions is the always-on runaway guard.
    neither = VALID_MACHINE.replace("max_usd         = 25.0", "")
    spec = semantics.load_machine(_write(tmp_path, neither))
    assert spec.budget.max_usd is None


def test_budget_max_usd_rejects_non_finite(tmp_path: pathlib.Path) -> None:
    # TOML inf passes gt=0.0 and never binds, disabling the cap; refused at load.
    body = VALID_MACHINE.replace("max_usd         = 25.0", "max_usd         = inf")
    problems = _problems(tmp_path, body)
    assert any("finite" in p for p in problems)


def test_budget_best_effort_usd_limit_is_gone(tmp_path: pathlib.Path) -> None:
    # The old soft field must fail the grammar loudly, never load as an ignored knob.
    body = VALID_MACHINE.replace("max_usd         = 25.0", "best_effort_usd_limit = 25.0")
    with pytest.raises(schema.MachineError, match="best_effort_usd_limit"):
        semantics.load_machine(_write(tmp_path, body))


def test_agent_state_best_effort_field_is_gone(tmp_path: pathlib.Path) -> None:
    body = VALID_MACHINE.replace(
        'kind  = "agent"',
        'kind  = "agent"\nbest_effort_usd_limit = 1.0',
        1,
    )
    with pytest.raises(schema.MachineError, match="best_effort_usd_limit"):
        semantics.load_machine(_write(tmp_path, body))


def test_wait_delay_s_accepts_a_bare_integer() -> None:
    """`delay_s = 30` coerces to the string the template field carries; floats stay refused."""
    import pydantic

    st = schema.WaitState.model_validate({"kind": "wait", "delay_s": 30, "on": {"tick": "done"}})
    assert st.delay_s == "30"
    templated = schema.WaitState.model_validate(
        {"kind": "wait", "delay_s": "{{ config.poll }}", "on": {"tick": "done"}}
    )
    assert templated.delay_s == "{{ config.poll }}"
    with pytest.raises(pydantic.ValidationError):
        schema.WaitState.model_validate({"kind": "wait", "delay_s": 1.5, "on": {"tick": "done"}})


def test_a_schema_named_after_a_builtin_type_is_refused(tmp_path: pathlib.Path) -> None:
    """`[schemas.str]` cannot shadow a builtin type name."""
    src = (
        'machine = "m1"\nversion = 1\ninitial = "done"\n\n'
        "[budget]\nmax_transitions = 5\n\n"
        '[schemas.str]\nfield = { type = "str" }\n\n'
        '[states.done]\nkind = "terminal"\nstatus = "ok"\nreason = "done"\n'
    )
    path = tmp_path / "m1.asm.toml"
    path.write_text(src, encoding="utf-8")

    with pytest.raises(schema.MachineError, match="built-in type"):
        semantics.load_machine(path)


def test_json_keys_are_diagnosed_at_each_nested_object() -> None:
    """A key check must still visit the value under a non-text key."""
    schemas = {"result": {"data": schema.FieldSpec(type="json")}}
    payload = {"data": {1: [{2: "text"}]}}
    assert semantics.validate_record_payload(schemas, "result", payload, where="scan") == [
        "scan.data: json object keys must be strings, got number 1",
        "scan.data.1[0]: json object keys must be strings, got number 2",
    ]

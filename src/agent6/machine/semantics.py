# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""Load and semantically validate a `.asm.toml` machine.

The shapes are pydantic (`spec`); this module adds the cross-cutting load-time rules (name
uniqueness, the ownership wall, reference and field type checks, total branches,
reachability, reads before writes) plus `load_machine` and the runtime `output_problems`.
Every violation is aggregated into one MachineError.
"""

from __future__ import annotations

import ast
import dataclasses
import datetime
import itertools
import math
import pathlib
import tomllib
from collections.abc import Mapping
from typing import Any, Literal, TypeIs

import pydantic

from agent6 import json_input
from agent6.machine import definite_writes, schema
from agent6.machine import predicate as machine_predicate
from agent6.machine import template as machine_template


def load_machine(path: pathlib.Path) -> schema.MachineSpec:
    """Load, parse and fully validate a `.asm.toml` file.

    Args:
        path: The machine file.

    Returns:
        The validated machine; never a partially valid one.

    Raises:
        OldOutputKeysError: A state names `output_schema` or `capture`; nothing else is checked.
        MachineError: Every diagnostic, aggregated.
    """
    if not path.is_file():
        raise schema.MachineError([f"machine file not found: {path}"])
    try:
        raw = tomllib.loads(path.read_text(encoding="utf-8"))
    except tomllib.TOMLDecodeError as exc:
        raise schema.MachineError([f"not valid TOML ({path}): {exc}"]) from exc
    except UnicodeDecodeError as exc:
        raise schema.MachineError([f"not valid UTF-8 ({path}): {exc}"]) from exc
    except OSError as exc:
        raise schema.MachineError([f"cannot be read ({path}): {exc}"]) from exc
    old_keys = old_output_key_problems(raw)
    if old_keys:
        raise schema.OldOutputKeysError(old_keys)
    precheck = _precheck(raw)
    if precheck:
        raise schema.MachineError(precheck)
    try:
        spec = schema.MachineSpec.model_validate(raw)
    except pydantic.ValidationError as exc:
        raise schema.MachineError(_format_validation_error(exc)) from exc
    problems = validate_semantics(spec)
    if problems:
        raise schema.MachineError(problems)
    return spec


# Keys an agent state does not take, each with the `config` table and key that set the same thing.
_CONFIG_ONLY_AGENT_KEYS: dict[str, tuple[str, str]] = {
    "model": ("models.default", "model"),
    "provider": ("models.default", "model"),
    "effort": ("models.default", "effort"),
    "temperature": ("models.default", "temperature"),
    "max_tokens_fallback": ("budget", "max_tokens_fallback"),
}


def _is_dict(value: object) -> TypeIs[dict[object, object]]:
    # The validator reports non-text keys and continues into their values.
    return isinstance(value, dict)


def _is_list(value: object) -> TypeIs[list[object]]:
    return isinstance(value, list)


def old_output_key_problems(raw: Mapping[str, object]) -> list[str]:
    """Return one refusal per state naming `output_schema` or `capture`, with the edit to make.

    Args:
        raw: The parsed TOML.

    Returns:
        The refusals, in state order; empty when no state names either key.
    """
    problems: list[str] = []
    states = raw.get("states")
    if not _is_dict(states):
        return problems
    for name, state in states.items():
        if not _is_dict(state):
            continue
        old = [key for key in ("output_schema", "capture") if key in state]
        if not old:
            continue
        keys = " and ".join(f"`{key}`" for key in old)
        verb = "are not state keys" if len(old) > 1 else "is not a state key"
        them = "them" if len(old) > 1 else "it"
        lead = f"states.{name}: {keys} {verb}"
        kind, output = state.get("kind"), state.get("output")
        if kind in ("wait", "branch", "terminal"):
            problems.append(f"{lead}; delete {them}: a `{kind}` state takes no output")
            continue
        if isinstance(output, str):
            problems.append(
                f'{lead}; delete {them}: `output = "{output}"` names the variable the state fills'
            )
            continue
        capture = state.get("capture")
        whole = (
            capture.get("finish_json") or capture.get("stdout_json") if _is_dict(capture) else None
        )
        if isinstance(whole, str):
            problems.append(f'{lead}; write `output = "{whole}"`')
            continue
        owner = "agent" if state.get("kind") == "agent" else "code"
        typed = state.get("output_schema")
        with_type = f' with type = "{typed}"' if isinstance(typed, str) else ""
        problems.append(
            f'{lead}; write `output = "<variable>"` and declare the variable in'
            f" [vars.{owner}]{with_type}"
        )
    return problems


def _precheck(raw: Mapping[str, object]) -> list[str]:
    """Return the problems pydantic would report less readably.

    Args:
        raw: The parsed TOML.

    Returns:
        The problems: a var outside an owner table, an agent state without an `output`, and
        an agent state key that belongs in its `config` table.
    """
    problems: list[str] = []
    vars_section = raw.get("vars")
    if _is_dict(vars_section):
        for key in vars_section:
            if key not in ("operator", "code", "agent"):
                problems.append(
                    f"`vars.{key}` has no owner subtable; put it in"
                    " `[vars.operator]`, `[vars.code]`, or `[vars.agent]`"
                )
    states = raw.get("states")
    if _is_dict(states):
        for name, state in states.items():
            if not _is_dict(state) or state.get("kind") != "agent":
                continue
            if "output" not in state:
                problems.append(
                    f'states.{name}: an agent state needs `output = "<variable>"`, naming a'
                    " [vars.agent] variable whose type is a [schemas.*] record"
                )
            for key, (table, leaf) in _CONFIG_ONLY_AGENT_KEYS.items():
                if key in state:
                    problems.append(
                        f"states.{name}: `{key}` is not a field of an agent state; set it in the"
                        f" state's config table: `[states.{name}.config.{table}]` with"
                        f" `{leaf} = ...`"
                    )
    return problems


def _format_validation_error(err: pydantic.ValidationError) -> list[str]:
    """Return one line per pydantic issue, located by its dotted path."""
    problems: list[str] = []
    for issue in err.errors():
        loc = ".".join(str(part) for part in issue["loc"]) or "<root>"
        problems.append(f"{loc}: {issue['msg']} (type={issue['type']})")
    return problems


@dataclasses.dataclass(frozen=True, slots=True)
class _Env:
    """The resolved declarations the state rules read.

    Attributes:
        var_types: Each variable's type.
        var_owner: Each variable's owner subtable.
        var_values: Each variable's declared value or default; one without either is absent.
        schemas: The record schemas, fields resolved to types.
    """

    var_types: dict[str, schema.TypeRef]
    var_owner: dict[str, str]
    var_values: dict[str, Any]
    schemas: dict[str, dict[str, schema.TypeRef]]


def _resolve_env(spec: schema.MachineSpec) -> tuple[_Env, list[str]]:
    """Resolve the schemas and variables.

    Args:
        spec: The parsed machine.

    Returns:
        The env and the problems found.
    """
    schema_names = frozenset(spec.schemas)
    schemas, problems = _resolve_schemas(spec, schema_names)
    var_types, var_owner, var_values, var_problems = _resolve_vars(spec, schema_names, schemas)
    problems.extend(var_problems)
    return _Env(var_types, var_owner, var_values, schemas), problems


def validate_semantics(spec: schema.MachineSpec) -> list[str]:
    """Run every cross-cutting rule the pydantic shape cannot express.

    Args:
        spec: The parsed machine.

    Returns:
        The problems, in order; empty when the machine is valid.
    """
    problems: list[str] = []

    for sname in spec.schemas:
        if not schema.IDENT_RE.fullmatch(sname):
            problems.append(f"schema name {sname!r} is not a valid identifier (^[a-z][a-z0-9_]*$)")
        elif sname in schema.BUILTIN_TYPE_NAMES:
            # `parse_type` resolves the built-ins first, so such a schema could never be named.
            problems.append(
                f"schema name {sname!r} is a built-in type, so nothing could reference it"
            )

    env, env_problems = _resolve_env(spec)
    problems.extend(env_problems)

    if spec.initial not in spec.states:
        problems.append(f"initial state {spec.initial!r} is not a declared state")

    for name, state in spec.states.items():
        if not schema.IDENT_RE.fullmatch(name):
            problems.append(f"state name {name!r} is not a valid identifier (^[a-z][a-z0-9_]*$)")
        problems.extend(_validate_state(name, state, env))

    problems.extend(_validate_graph(spec))
    problems.extend(definite_writes.read_before_write_problems(spec))
    return problems


def _resolve_schemas(
    spec: schema.MachineSpec, schema_names: frozenset[str]
) -> tuple[dict[str, dict[str, schema.TypeRef]], list[str]]:
    """Resolve each schema's field types.

    Args:
        spec: The parsed machine.
        schema_names: The declared schema names.

    Returns:
        The schemas and the problems found.
    """
    problems: list[str] = []
    resolved: dict[str, dict[str, schema.TypeRef]] = {}
    for sname, fields in spec.schemas.items():
        resolved_fields: dict[str, schema.TypeRef] = {}
        for fname, field in fields.items():
            if not schema.IDENT_RE.fullmatch(fname):
                problems.append(f"schema {sname!r}: field name {fname!r} is not a valid identifier")
            try:
                ftype = schema.parse_type(field.type, schema_names)
            except schema.TypeParseError as exc:
                problems.append(f"schema {sname!r}.{fname}: {exc}")
                continue
            if field.enum is not None:
                if not field.enum:
                    problems.append(
                        f"schema {sname!r}.{fname}: `enum` must contain at least one value"
                    )
                if ftype != schema.ScalarT("str"):
                    problems.append(
                        f"schema {sname!r}.{fname}: `enum` is only valid on `str` fields"
                    )
            resolved_fields[fname] = ftype
        resolved[sname] = resolved_fields
    problems.extend(_detect_schema_cycles(resolved))
    return resolved, problems


def _detect_schema_cycles(resolved: dict[str, dict[str, schema.TypeRef]]) -> list[str]:
    """Return one problem per cycle among record schemas."""
    problems: list[str] = []
    visiting: set[str] = set()
    done: set[str] = set()

    def visit(name: str, trail: tuple[str, ...]) -> None:
        """Depth-first visit; a name met while visiting closes a cycle."""
        if name in done or name not in resolved:
            return
        if name in visiting:
            cycle = " -> ".join((*trail, name))
            problems.append(f"record schema cycle: {cycle}")
            return
        visiting.add(name)
        for ftype in resolved[name].values():
            if isinstance(ftype, schema.RecordT):
                visit(ftype.name, (*trail, name))
        visiting.discard(name)
        done.add(name)

    for name in resolved:
        visit(name, ())
    return problems


def _resolve_vars(
    spec: schema.MachineSpec,
    schema_names: frozenset[str],
    schemas: dict[str, dict[str, schema.TypeRef]],
) -> tuple[dict[str, schema.TypeRef], dict[str, str], dict[str, Any], list[str]]:
    """Resolve the three owner tables into one namespace.

    Args:
        spec: The parsed machine.
        schema_names: The declared schema names.
        schemas: The resolved schemas.

    Returns:
        The types, the owners, the values and the problems found.
    """
    problems: list[str] = []
    var_types: dict[str, schema.TypeRef] = {}
    var_owner: dict[str, str] = {}
    var_values: dict[str, Any] = {}

    declared: dict[str, str] = {}
    owners: tuple[tuple[str, dict[str, Any]], ...] = (
        ("operator", dict(spec.vars.operator)),
        ("code", dict(spec.vars.code)),
        ("agent", dict(spec.vars.agent)),
    )
    for owner, table in owners:
        for vname, varspec in table.items():
            if not schema.IDENT_RE.fullmatch(vname):
                problems.append(
                    f"variable name {vname!r} in `[vars.{owner}]` is not a valid identifier"
                    " (^[a-z][a-z0-9_]*$)"
                )
            if vname in schema.RESERVED_NAMES:
                problems.append(f"variable name {vname!r} is reserved and may not be used")
            if vname in declared:
                problems.append(
                    f"variable {vname!r} declared in both `[vars.{declared[vname]}]` and"
                    f" `[vars.{owner}]`; the three owner subtables share one read namespace"
                )
                continue
            declared[vname] = owner
            var_owner[vname] = owner
            try:
                vtype = schema.parse_type(varspec.type, schema_names)
            except schema.TypeParseError as exc:
                problems.append(f"variable {vname!r} in `[vars.{owner}]`: {exc}")
                continue
            var_types[vname] = vtype
            value = varspec.value if owner == "operator" else varspec.default
            if value is None:
                continue  # no default: absent until a state writes it
            var_values[vname] = value
            label = f"variable {vname!r}"
            if owner == "operator":
                problems.extend(_value_problems(spec, value, vtype, label))
            else:
                problems.extend(_default_problems(spec, value, vtype, label))
    return var_types, var_owner, var_values, problems


def _value_problems(
    spec: schema.MachineSpec, value: object, t: schema.TypeRef, label: str
) -> list[str]:
    """Return the problems of a declared value, a default or a fixture value against its type.

    A read sees the value until a state writes the variable, so a record is whole, as an output
    is: every required field present.

    Args:
        spec: The parsed machine.
        value: The value.
        t: The variable's type.
        label: Names the value in each problem.

    Returns:
        The problems; empty when the value fits.
    """
    if isinstance(t, schema.RecordT):
        return validate_record_payload(spec.schemas, t.name, value, where=label)
    problem = json_input.nesting_problem(value)
    if problem is not None:
        return [f"{label} {problem}"]
    return _check_value(value, t, label)


def _default_problems(
    spec: schema.MachineSpec, value: object, t: schema.TypeRef, label: str
) -> list[str]:
    """Return a default's problems; a record default that lacks a field names the way out.

    Args:
        spec: The parsed machine.
        value: The `default`.
        t: The variable's type.
        label: Names the value in each problem.

    Returns:
        The problems; empty when the default fits.
    """
    problems = _value_problems(spec, value, t, label)
    fields = spec.schemas.get(t.name) if isinstance(t, schema.RecordT) else None
    if fields is None or not _is_dict(value):
        return problems
    missing = [name for name, field in fields.items() if not field.optional and name not in value]
    if not missing:
        return problems
    told = {_missing_field(label, name) for name in missing}
    plural = "s" if len(missing) > 1 else ""
    why = (
        f"{label}: the default lacks required field{plural} {', '.join(map(repr, missing))};"
        " set every required field, or delete the default so the variable has no value until a"
        " state writes it"
    )
    return [why, *(problem for problem in problems if problem not in told)]


def fixture_problems(spec: schema.MachineSpec, fixture: dict[str, Any]) -> list[str]:
    """Return the problems in a `--blackboard` fixture.

    Every key names a declared variable and every value satisfies its type, a record whole.

    Args:
        spec: The machine.
        fixture: The fixture's values by variable.

    Returns:
        The problems; empty when the fixture is valid.
    """
    env, _ = _resolve_env(spec)
    problems: list[str] = []
    for name, value in fixture.items():
        if name not in env.var_types:
            problems.append(f"blackboard fixture: {name!r} is not a declared variable")
            continue
        problems.extend(_value_problems(spec, value, env.var_types[name], f"fixture {name!r}"))
    return problems


def _check_value(
    value: object, t: schema.ScalarT | schema.ListT | schema.JsonT, label: str
) -> list[str]:
    """Return the problems of a value against a type that is not a record.

    Args:
        value: The value, from the machine file, a fixture or a state's output.
        t: The type it must satisfy.
        label: Names the value in each problem.

    Returns:
        The problems; empty when the value fits.
    """
    if isinstance(t, schema.ScalarT):
        return _check_scalar(value, t.name, label)
    if isinstance(t, schema.ListT):
        if not _is_list(value):
            return [f"{label}: expected list, got {_json_type(value)}"]
        problems: list[str] = []
        for index, element in enumerate(value):
            problems.extend(_check_scalar(element, t.elem, f"{label}[{index}]"))
        return problems
    return _check_json(value, label)


def _enum_problems(value: object, field: schema.FieldSpec, label: str) -> list[str]:
    """Return the `enum` problem of a value, the check a default and a runtime field share."""
    if field.enum is None or value in field.enum:
        return []
    return [f"{label}: {value!r} is not one of enum {list(field.enum)}"]


def _check_scalar(value: object, name: str, label: str) -> list[str]:
    """Return the problem of a value against a scalar type.

    A bool is never an int, and a float is finite.

    Args:
        value: The value.
        name: The scalar type name.
        label: Names the value in the problem.

    Returns:
        The problems; empty when the value fits.
    """
    if name == "bool":
        ok = isinstance(value, bool)
    elif name == "int":
        ok = isinstance(value, int) and not isinstance(value, bool)
    elif name == "float":
        ok = isinstance(value, (int, float)) and not isinstance(value, bool)
        if isinstance(value, float) and not math.isfinite(value):
            return [f"{label}: expected a finite float, got {value!r}"]
    else:  # str
        ok = isinstance(value, str)
    if not ok:
        return [f"{label}: expected {name}, got {_json_type(value)}"]
    return []


def _check_json(value: object, label: str) -> list[str]:
    """Return the problems of a value against `json`: serializable, string keys."""
    if value is None or isinstance(value, (bool, int, float, str)):
        return []
    if _is_list(value):
        problems: list[str] = []
        for index, element in enumerate(value):
            problems.extend(_check_json(element, f"{label}[{index}]"))
        return problems
    if _is_dict(value):
        problems = []
        for key, sub in value.items():
            if not isinstance(key, str):
                problems.append(f"{label}: json object keys must be strings, got {_json_type(key)}")
            problems.extend(_check_json(sub, f"{label}.{key}"))
        return problems
    return [f"{label}: value is not JSON-serializable ({_json_type(value)})"]


_JSON_TYPES: tuple[tuple[type, str], ...] = ((str, "string"), (list, "array"), (dict, "object"))


def _json_type(value: object) -> str:
    """Return how a problem line names a value: its JSON type, a number or boolean as written."""
    if value is None:
        return "null"
    if isinstance(value, bool):
        return str(value).lower()
    if isinstance(value, (int, float)):
        return f"number {value!r}"
    named = (name for kind, name in _JSON_TYPES if isinstance(value, kind))
    return next(named, type(value).__name__)  # a TOML date or time, which JSON lacks


def validate_record_payload(
    schemas: dict[str, dict[str, schema.FieldSpec]],
    schema_name: str,
    payload: object,
    *,
    where: str,
) -> list[str]:
    """Strictly validate a value against a record schema.

    The one record gate, for a record output (an agent's `finish_session` result, engine side
    and in-run, and a tool's parsed stdout) and the load check of a record's value, default or
    fixture: every required field present, no unknown field, enums enforced, nested records
    recursed.

    Args:
        schemas: The machine's schema table.
        schema_name: The schema the payload must match.
        payload: The value.
        where: Names the value in each problem.

    Returns:
        The problems; empty when the payload conforms.
    """
    problem = json_input.nesting_problem(payload)
    if problem is not None:
        return [f"{where} {problem}"]
    return _check_record_strict(payload, schema_name, schemas, frozenset(schemas), where)


def output_problems(
    spec: schema.MachineSpec, variable: str, value: object, *, where: str
) -> list[str]:
    """Return the problems of a state's output against the type of the variable it fills.

    Args:
        spec: The validated machine.
        variable: The state's `output`.
        value: The output: a tool's parsed stdout or an agent's `finish_session` result.
        where: Names the output in each problem.

    Returns:
        The problems; empty when the output fits.
    """
    try:
        t = schema.parse_type(schema.var_type(spec, variable), frozenset(spec.schemas))
    except schema.TypeParseError as exc:  # pragma: no cover - spec already validated
        return [f"{where}: {exc}"]
    if isinstance(t, schema.RecordT):
        return validate_record_payload(spec.schemas, t.name, value, where=where)
    return _check_value(value, t, where)


def _check_record_strict(
    value: object,
    schema_name: str,
    raw_schemas: dict[str, dict[str, schema.FieldSpec]],
    schema_names: frozenset[str],
    label: str,
) -> list[str]:
    """Return the problems of a value against a schema, every required field present."""
    fields = raw_schemas.get(schema_name)
    if fields is None:
        return [f"{label}: unknown schema {schema_name!r}"]
    if not _is_dict(value):
        return [f"{label}: expected object for record {schema_name!r}, got {_json_type(value)}"]
    problems: list[str] = []
    for fname, field in fields.items():
        if fname not in value:
            if not field.optional:
                problems.append(_missing_field(label, fname))
            continue
        problems.extend(
            _check_field_value(value[fname], field, raw_schemas, schema_names, f"{label}.{fname}")
        )
    for key in value:
        if key not in fields:
            problems.append(f"{label}: unknown field {key!r} for record {schema_name!r}")
    return problems


def _check_field_value(
    value: object,
    field: schema.FieldSpec,
    raw_schemas: dict[str, dict[str, schema.FieldSpec]],
    schema_names: frozenset[str],
    label: str,
) -> list[str]:
    """Return the problems of one field's value, recursing into a record."""
    try:
        ftype = schema.parse_type(field.type, schema_names)
    except schema.TypeParseError as exc:  # pragma: no cover - spec already validated
        return [f"{label}: {exc}"]
    if isinstance(ftype, schema.RecordT):
        return _check_record_strict(value, ftype.name, raw_schemas, schema_names, label)
    return _check_value(value, ftype, label) or _enum_problems(value, field, label)


def _missing_field(label: str, name: str) -> str:
    """Return the problem of a record that lacks a required field."""
    return f"{label}: missing required field {name!r}"


def _resolve_ref_type(
    ref: machine_predicate.Reference, env: _Env
) -> tuple[schema.TypeRef | None, str | None]:
    """Resolve a reference's type.

    Args:
        ref: A variable, with a field path into it.
        env: The resolved declarations.

    Returns:
        The type and None, or None and the problem.
    """
    current = env.var_types.get(ref.root)
    if current is None:
        return None, f"unknown variable {ref.root!r}"
    for key in ref.path:
        if not isinstance(current, schema.RecordT):
            return None, f"cannot navigate into {schema.type_str(current)} at {ref.dotted!r}"
        fields = env.schemas.get(current.name, {})
        if key not in fields:
            return None, f"record {current.name!r} has no field {key!r} (in {ref.dotted!r})"
        current = fields[key]
    return current, None


def _validate_template(text: str, env: _Env, *, allow_splice: bool, where: str) -> list[str]:
    """Return the problems of a template: every reference resolves and every filter applies."""
    try:
        template = machine_template.parse_template(text)
    except machine_template.TemplateError as exc:
        return [f"{where}: {exc}"]
    problems: list[str] = []
    for part in template.parts:
        if not isinstance(part, machine_template.Interp):
            continue
        ref_type, error = _resolve_ref_type(part.ref, env)
        if error is not None:
            problems.append(f"{where}: {error}")
            continue
        assert ref_type is not None
        if part.filt == "json":
            continue
        if part.filt == "len":
            if isinstance(ref_type, schema.ScalarT) and ref_type.name != "str":
                problems.append(
                    f"{where}: `| len` does not apply to {schema.type_str(ref_type)} "
                    f"({part.ref.dotted!r})"
                )
            continue
        # A bare reference must be a scalar, unless a lone list reference is spliced into argv.
        if isinstance(ref_type, schema.ScalarT):
            continue
        if allow_splice and isinstance(ref_type, schema.ListT) and template.is_lone_ref:
            continue
        problems.append(
            f"{where}: bare reference to {schema.type_str(ref_type)} ({part.ref.dotted!r});"
            " apply `| json` or, for a list in argv, splice it as a standalone element"
        )
    return problems


def _validate_state(name: str, state: schema.StateSpec, env: _Env) -> list[str]:
    """Return one state's problems; `notify` and a terminal's `reason` are checked as templates.

    Args:
        name: The state's name, quoted in each problem.
        state: The state, of any kind.
        env: The resolved declarations.

    Returns:
        The problems; empty when the state is valid.
    """
    problems: list[str] = []
    if state.notify is not None:
        problems.extend(
            _validate_template(
                state.notify.message,
                env,
                allow_splice=False,
                where=f"state {name!r} notify",
            )
        )
    if isinstance(state, schema.AgentState):
        problems.extend(_validate_agent(name, state, env))
    elif isinstance(state, schema.ToolState):
        problems.extend(_validate_tool(name, state, env))
    elif isinstance(state, schema.WaitState):
        problems.extend(_validate_wait(name, state, env))
    elif isinstance(state, schema.BranchState):
        problems.extend(_validate_branch(name, state, env))
    else:
        problems.extend(
            _validate_template(
                state.reason,
                env,
                allow_splice=False,
                where=f"state {name!r} reason",
            )
        )
    return problems


def _validate_on(name: str, on: dict[str, str], expected: frozenset[str]) -> list[str]:
    """Return the problems of an `on` table against the kind's outcome labels."""
    got = frozenset(on)
    problems: list[str] = []
    for missing in sorted(expected - got):
        problems.append(f"state {name!r}: `on` is missing outcome {missing!r}")
    for extra in sorted(got - expected):
        problems.append(
            f"state {name!r}: `on` has unknown outcome {extra!r} (allowed: {sorted(expected)})"
        )
    return problems


def _validate_agent(name: str, state: schema.AgentState, env: _Env) -> list[str]:
    """Return an agent state's problems."""
    problems = _validate_on(name, state.on, schema.AGENT_LABELS)
    problems.extend(
        _validate_template(state.prompt, env, allow_splice=False, where=f"state {name!r} prompt")
    )
    problems.extend(_validate_output(name, "agent", state.output, env))
    return problems


def _validate_tool(name: str, state: schema.ToolState, env: _Env) -> list[str]:
    """Return a tool state's problems."""
    problems = _validate_on(name, state.on, schema.TOOL_LABELS)
    for index, element in enumerate(state.command):
        problems.extend(
            _validate_template(
                element,
                env,
                allow_splice=True,
                where=f"state {name!r} command[{index}]",
            )
        )
    if state.output is not None:
        problems.extend(_validate_output(name, "tool", state.output, env))
    return problems


_OUTPUT_OWNER = {"tool": "code", "agent": "agent"}


def _validate_output(name: str, kind: str, output: str, env: _Env) -> list[str]:
    """Return the problems of a state's `output`: the owner wall, and a record for an agent.

    Args:
        name: The state's name.
        kind: `tool` or `agent`.
        output: The variable the state's output fills.
        env: The resolved declarations.

    Returns:
        The problems; empty when the variable may take the output.
    """
    owner = _OUTPUT_OWNER[kind]
    actual = env.var_owner.get(output)
    if actual is None:
        return [
            f"state {name!r}: output {output!r} is not a declared variable;"
            f" declare it in [vars.{owner}]"
        ]
    if actual != owner:
        return [
            f"state {name!r}: {'an' if kind == 'agent' else 'a'} `{kind}` state may only write"
            f" `[vars.{owner}]` variables,"
            f" but {output!r} is owned by `[vars.{actual}]`"
        ]
    declared = env.var_types.get(output)
    if kind == "agent" and declared is not None and not isinstance(declared, schema.RecordT):
        return [
            f"state {name!r}: an agent state's output is a record, but {output!r} has type"
            f" {schema.type_str(declared)}; declare it with a [schemas.*] type"
        ]
    return []


def _validate_wait(name: str, state: schema.WaitState, env: _Env) -> list[str]:
    """Return a wait state's problems; a timerless wait declares only `signal`."""
    timings = [
        timing
        for timing, value in (
            ("delay_s", state.delay_s),
            ("until", state.until),
        )
        if value is not None
    ]
    if len(timings) > 1:
        problems = [
            f"state {name!r}: a `wait` may declare at most one of `delay_s` or"
            f" `until` (found: {timings})"
        ]
    elif not timings:
        problems = _validate_on(name, state.on, schema.WAIT_LABELS - frozenset({"tick"}))
    else:
        problems = _validate_on(name, state.on, schema.WAIT_LABELS)
    for timing, value in (
        ("delay_s", state.delay_s),
        ("until", state.until),
    ):
        if value is None:
            continue
        problems.extend(
            _validate_template(
                value,
                env,
                allow_splice=False,
                where=f"state {name!r} {timing}",
            )
        )
    if state.delay_s is not None:
        problems.extend(_timing_problems(name, "delay_s", state.delay_s, env, kind="int"))
    if state.until is not None:
        problems.extend(_timing_problems(name, "until", state.until, env, kind="iso"))
    return problems


def _timing_literal_problems(
    name: str, key: str, literal: str, kind: Literal["int", "iso"]
) -> list[str]:
    """Return the problems of a constant timing: a positive integer, or an ISO-8601 instant."""
    if kind == "int":
        try:
            seconds = int(literal)
        except ValueError:
            return [
                f"state {name!r}: `{key}` must be an integer literal or an int variable"
                f" reference; got {literal!r}"
            ]
        if seconds < 1:
            return [
                f"state {name!r}: `{key}` must be >= 1; got {seconds}"
                " (a zero or negative interval would busy-loop)"
            ]
        return []
    try:
        datetime.datetime.fromisoformat(literal)
    except ValueError:
        return [
            f"state {name!r}: `{key}` must be an ISO-8601 instant or a str variable"
            f" reference; got {literal!r}"
        ]
    return []


def _timing_problems(
    name: str, key: str, text: str, env: _Env, *, kind: Literal["int", "iso"]
) -> list[str]:
    """Return the value problems of a wait timing template.

    A literal is range or format checked; a lone reference is type checked, and an
    operator-owned constant is checked statically. The engine checks a composite.

    Args:
        name: The state's name.
        key: `delay_s` or `until`.
        text: The timing template.
        env: The resolved declarations.
        kind: `int` for `delay_s`, `iso` for `until`.

    Returns:
        The problems.
    """
    problems: list[str] = []
    try:
        template = machine_template.parse_template(text)
    except machine_template.TemplateError:
        return problems  # `_validate_template` reported it
    if not any(isinstance(part, machine_template.Interp) for part in template.parts):
        literal = "".join(part for part in template.parts if isinstance(part, str))
        return _timing_literal_problems(name, key, literal, kind)
    if not template.is_lone_ref:
        return problems  # composite: the engine validates the rendered value
    interp = template.parts[0]
    assert isinstance(interp, machine_template.Interp)
    ref = interp.ref
    ref_type, error = _resolve_ref_type(ref, env)
    if error is None:
        assert ref_type is not None
        expected = schema.ScalarT("int") if kind == "int" else schema.ScalarT("str")
        if ref_type != expected:
            noun = "an int" if kind == "int" else "a str"
            problems.append(
                f"state {name!r}: `{key}` must reference {noun} variable, not "
                f"{schema.type_str(ref_type)}"
            )
        elif env.var_owner.get(ref.root) == "operator":
            try:
                value = ref.resolve(env.var_values)
            except machine_predicate.PredicateError:
                return problems
            if kind == "int":
                if isinstance(value, int) and not isinstance(value, bool) and value < 1:
                    problems.append(
                        f"state {name!r}: `{key}` must be >= 1; {ref.dotted!r} is {value}"
                        " (a zero or negative interval would busy-loop)"
                    )
            elif isinstance(value, str):  # kind == "iso"
                try:
                    datetime.datetime.fromisoformat(value)
                except ValueError:
                    problems.append(
                        f"state {name!r}: `{key}` must be an ISO-8601 instant;"
                        f" {ref.dotted!r} is {value!r}"
                    )
    return problems


def _validate_branch(name: str, state: schema.BranchState, env: _Env) -> list[str]:
    """Return a branch state's problems: each predicate, and a final `else`."""
    problems: list[str] = []
    last_index = len(state.when) - 1
    for index, clause in enumerate(state.when):
        if clause.else_ is not None and index != last_index:
            problems.append(f"state {name!r}: an `else` clause must be the final `when` clause")
        if clause.if_ is not None:
            problems.extend(_validate_predicate(name, clause.if_, env))
    if state.when[last_index].else_ is None:
        problems.append(
            f"state {name!r}: branch is not total (no final `else`);"
            " add `{ else = true, goto = ... }`"
        )
    return problems


def _validate_predicate(name: str, source: str, env: _Env) -> list[str]:
    """Return a predicate's grammar, reference, length and scalar comparison problems."""
    try:
        predicate = machine_predicate.parse_predicate(source)
    except machine_predicate.PredicateError as exc:
        return [f"state {name!r}: predicate {source!r}: {exc}"]
    problems: list[str] = []
    for ref in predicate.references:
        _, error = _resolve_ref_type(ref, env)
        if error is not None:
            # An author writes TOML's `true`, which the Python parser reads as an undeclared name.
            if not ref.path and ref.root in {"true", "false", "null", "none"}:
                error += (
                    " (predicates use Python literals True/False/None, not TOML"
                    " true/false/null; for a bool var write the bare name, e.g. `flag`)"
                )
            problems.append(f"state {name!r}: predicate {source!r}: {error}")
    problems.extend(_predicate_len_problems(name, source, predicate.tree.body, env))
    for node in ast.walk(predicate.tree.body):
        if not isinstance(node, ast.Compare):
            continue
        types = [_predicate_operand_type(part, env) for part in (node.left, *node.comparators)]
        for left, right in itertools.pairwise(types):
            if (
                isinstance(left, schema.ScalarT)
                and isinstance(right, schema.ScalarT)
                and left != right
            ):
                problems.append(
                    f"state {name!r}: predicate {source!r}: cannot compare"
                    f" {schema.type_str(left)} and {schema.type_str(right)}"
                )
    return problems


def _predicate_operand_type(node: ast.expr, env: _Env) -> schema.TypeRef | None:
    """Resolve a predicate operand's type.

    Args:
        node: An operand in a grammar-validated predicate.
        env: The resolved declarations.

    Returns:
        The declared or inferred type, or None when it is not known.
    """
    if isinstance(node, (ast.Name, ast.Attribute)):
        resolved, _error = _resolve_ref_type(machine_predicate.as_reference(node), env)
        return resolved
    if isinstance(node, ast.Constant) and isinstance(node.value, (str, bool, int, float)):
        return schema.ScalarT(type(node.value).__name__)
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
        return schema.ScalarT("int" if node.func.id == "len" else "bool")
    if isinstance(node, ast.UnaryOp):
        return (
            schema.ScalarT("bool")
            if isinstance(node.op, ast.Not)
            else _predicate_operand_type(node.operand, env)
        )
    if isinstance(node, (ast.Compare, ast.BoolOp)):
        return schema.ScalarT("bool")
    return None


def _predicate_len_problems(name: str, source: str, body: ast.expr, env: _Env) -> list[str]:
    """Return the `len()` calls whose argument has no length, as the `| len` filter check does."""
    problems: list[str] = []
    for node in ast.walk(body):
        if not (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id == "len"
            and len(node.args) == 1
        ):
            continue
        arg = node.args[0]
        ref = (
            machine_predicate.as_reference(arg)
            if isinstance(arg, (ast.Name, ast.Attribute))
            else None
        )
        if ref is not None:
            ftype, error = _resolve_ref_type(ref, env)
            if error is None and isinstance(ftype, schema.ScalarT) and ftype.name != "str":
                problems.append(
                    f"state {name!r}: predicate {source!r}: `len()` does not apply to"
                    f" {schema.type_str(ftype)} ({ref.dotted!r})"
                )
        elif isinstance(arg, ast.Constant) and not isinstance(arg.value, str):
            problems.append(
                f"state {name!r}: predicate {source!r}: `len()` does not apply to literal"
                f" {arg.value!r}"
            )
    return problems


def _validate_graph(spec: schema.MachineSpec) -> list[str]:
    """Return the graph's problems: undeclared targets and unreachable states."""
    problems: list[str] = []
    for edge in schema.edges(spec):
        if edge.dst not in spec.states:
            problems.append(
                f"state {edge.src!r}: transition target {edge.dst!r} is not a declared state"
            )
    reachable = schema.reachable_states(spec)
    for name in spec.states:
        if name not in reachable:
            problems.append(f"state {name!r} is unreachable from initial state {spec.initial!r}")
    return problems

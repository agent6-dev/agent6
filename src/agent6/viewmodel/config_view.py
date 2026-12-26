# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""Shape the effective config into the one view `config show`, the TUI and the web render.

Provenance, defaults, enum choices and the values a run works out live here once, so the
renderers stay thin. Loading, merging and writing config stays in `agent6.config.layer`.
"""

from __future__ import annotations

import dataclasses
import json
import textwrap
import types
from typing import Annotated, Any, Literal, Union, get_args, get_origin

import pydantic
import pydantic_core

from agent6 import json_shape
from agent6.config import io, layer_data, layer_presets, model_roles
from agent6.config import model as config_model
from agent6.models import choices as models_choices
from agent6.models import registry


@dataclasses.dataclass(frozen=True, slots=True)
class Resolved:
    """A value a run works out for a setting, and where it was found.

    Attributes:
        value: The value a run uses.
        found_in: The file it was read from, relative to the git root (`AGENTS.md`,
            `package.json`, `Makefile:test`); "" for a value worked out from the config and
            the host.
    """

    value: Any
    found_in: str = ""


@dataclasses.dataclass(frozen=True, slots=True)
class ConfigSetting:
    """One config leaf, described for display and editing.

    Attributes:
        key: The dotted leaf path, such as "sandbox.run_commands".
        section: The top-level section, such as "sandbox".
        value: The value the layers hold, such as "auto"; None for an unset setting.
        effective_value: The value a run uses; equal to `value` unless a caller resolved it.
        default: The value with no layer setting it, worked out for a named entry; None when
            unknown or not static.
        source: The layer that set it: default, preset, global, repo, flag or machine.
        source_key: The key that holds the value; `models.default.effort` on an inherited
            `models.helper.effort`, else `key`.
        source_label: The source for display: the layer, with the preset name and file where
            applicable, after `source_key` when that is another key.
        replaced_by: The provider `extra_body` key a role's calls send in place of this value;
            "" when none replaces it.
        found_in: The file a worked-out value was read from, as `Resolved.found_in`.
        edit_layer: The layer an editor selects for this setting.
        modified: A layer set it, so `source` is not "default".
        py_type: str, int, bool, float, choice, list or table.
        choices: The enum options for a picker, else None.
        choice_meanings: Short meanings keyed by fixed choice value.
        display_safe: The model permits displaying mapping values.
        mask_value: Hide a mapping entry or an MCP URL with a query.
        description: The leaf's operator-facing meaning, the docs table cell.
    """

    key: str
    section: str
    value: Any
    effective_value: Any
    default: Any
    source: str
    modified: bool
    py_type: str
    choices: tuple[str, ...] | None
    description: str
    display_safe: bool = False
    mask_value: bool = False
    choice_meanings: dict[str, str] = dataclasses.field(default_factory=dict)
    # The role whose model picker the leaf opens; "" for every other leaf.
    model_role: str = ""
    source_key: str = ""
    source_label: str = ""
    replaced_by: str = ""
    found_in: str = ""
    edit_layer: str = "global"


@dataclasses.dataclass(frozen=True, slots=True)
class FieldSchema:
    """A field's editor type, default, meaning and display policy."""

    py_type: str = "str"
    choices: tuple[str, ...] | None = None
    default: Any = None
    description: str = ""
    display_safe: bool = False
    mask_value: bool = False
    choice_meanings: dict[str, str] = dataclasses.field(default_factory=dict)


@dataclasses.dataclass(frozen=True, slots=True)
class ConfigView:
    """The whole effective config as a flat, section-ordered list of settings.

    Attributes:
        settings: Every leaf, section by section.
        sections: The section names in display order.
        layers: The contributing layers, for a provenance legend.
    """

    settings: tuple[ConfigSetting, ...]
    sections: tuple[str, ...]
    layers: tuple[layer_data.Layer, ...]


def _unwrap_optional(ann: object) -> object:
    """Return `X` for `X | None` or `X | Literal["auto"]`, leaving a wider union untouched."""
    origin: object = get_origin(ann)
    if origin in (Union, types.UnionType):
        args: tuple[object, ...] = get_args(ann)
        rest = [a for a in args if a is not type(None) and a != Literal["auto"]]
        if len(rest) == 1:
            return rest[0]
    return ann


def _literal_choices(ann: object) -> tuple[str, ...] | None:
    """Return a Literal annotation's members as strings, None for any other annotation."""
    ann = _unwrap_optional(ann)
    if get_origin(ann) is Literal:
        return tuple(str(a) for a in get_args(ann))
    return None


def _nested_model(ann: object) -> type[pydantic.BaseModel] | None:
    """Return the pydantic model an annotation names, None for any other annotation."""
    ann = _unwrap_optional(ann)
    if isinstance(ann, type) and issubclass(ann, pydantic.BaseModel):
        return ann
    return None


def _value_models(ann: object) -> tuple[type[pydantic.BaseModel], ...]:
    """Return the models a `dict` field's values take.

    Args:
        ann: The field's annotation.

    Returns:
        One model for a plain model value, several for a discriminated union (the
        provider entries), empty when the value is not model-shaped or a union that also
        takes a scalar (a header map whose entries are strings or template tables).
    """
    ann = _unwrap_optional(ann)
    if get_origin(ann) is not dict:
        return ()
    val: object = get_args(ann)[1]
    if get_origin(val) is Annotated:
        val = get_args(val)[0]
    origin: object = get_origin(val)
    if origin in (Union, types.UnionType):
        members: tuple[object, ...] = get_args(val)
        models = tuple(model for m in members if (model := _nested_model(m)) is not None)
        return models if len(models) == len(members) else ()
    model = _nested_model(val)
    return (model,) if model is not None else ()


def _merge_field_schema(
    models: tuple[type[pydantic.BaseModel], ...], parts: list[str]
) -> FieldSchema | None:
    """Resolve a field across discriminated-union members, merging their choices.

    A field shared by every member keeps its choices; the discriminator itself becomes
    the union of every member's literal.

    Args:
        models: The union's members.
        parts: The dotted path below the union.

    Returns:
        The shared schema, or None for an unknown field.
    """
    results = [r for m in models if (r := field_schema(m, parts)) is not None]
    if not results:
        return None
    if len(results) == 1:
        return results[0]
    choices: list[str] = []
    for result in results:
        for c in result.choices or ():
            if c not in choices:
                choices.append(c)
    merged = tuple(choices) or None
    return FieldSchema(
        py_type="choice" if merged else results[0].py_type,
        choices=merged,
        choice_meanings={k: v for r in results for k, v in r.choice_meanings.items()},
        default=next((r.default for r in results if r.default is not None), results[0].default),
        description=next((r.description for r in results if r.description), ""),
        display_safe=all(r.display_safe for r in results),
        mask_value=any(r.mask_value for r in results),
    )


def _type_label(ann: object) -> str:
    """Return the `py_type` word for an annotation."""
    ann = _unwrap_optional(ann)
    if get_origin(ann) is Annotated:
        ann = get_args(ann)[0]
    origin: object = get_origin(ann) or ann
    if origin is Literal:
        return "choice"
    if origin in (list, tuple):
        return "list"
    if origin is dict:
        return "table"
    if isinstance(ann, type) and issubclass(ann, pydantic.BaseModel):
        # An unset optional section groups with the other structured leaves.
        return "table"
    if isinstance(ann, type):
        return ann.__name__
    return "str"


def field_schema(model_cls: type[pydantic.BaseModel], parts: list[str]) -> FieldSchema | None:
    """Walk a model down a dotted path to a leaf field's schema.

    Args:
        model_cls: The model to start from.
        parts: The dotted path's parts.

    Returns:
        The field's schema, or None when the path cannot be resolved.
    """
    fi = model_roles.schema_field(model_cls, parts[0])
    if fi is None or fi.exclude:
        return None
    ann: object = fi.annotation
    extra: object = fi.json_schema_extra
    metadata: dict[str, object] = extra if json_shape.is_object(extra) else {}
    raw = metadata.get("choice_meanings")
    meanings: dict[object, object] = raw if isinstance(raw, dict) else {}
    choice_meanings = {str(k): str(v) for k, v in meanings.items()}
    safe = metadata.get("display_safe") is True
    if len(parts) == 1:
        default = fi.get_default(call_default_factory=True)
        if default is pydantic_core.PydanticUndefined:
            default = None
        return FieldSchema(
            _type_label(ann),
            _literal_choices(ann),
            default,
            fi.description or "",
            safe,
            choice_meanings=choice_meanings,
        )
    nested = _nested_model(ann)
    if nested is not None:
        return field_schema(nested, parts[1:])
    models = _value_models(ann)
    if models and len(parts) >= 3:
        return _merge_field_schema(models, parts[2:])
    if not models and get_origin(ann) is dict:
        value_type: object = get_args(ann)[1]
        return FieldSchema(
            py_type=_type_label(value_type),
            choices=_literal_choices(value_type),
            description=fi.description or "",
            display_safe=safe,
            mask_value=not safe,
            choice_meanings=choice_meanings,
        )
    return None


def _configured_choices(eff: layer_data.EffectiveConfig, leaf: str) -> tuple[str, ...] | None:
    """Return the choices only the effective config can state.

    Every editor's picker and TAB completion read them from here; the model ids of a
    `models.<role>.model` leaf are a fetch, not a choice.

    Args:
        eff: The effective config.
        leaf: The dotted leaf path.

    Returns:
        The preset names for `agent6.preset`, else None.
    """
    if leaf == "agent6.preset":
        return eff.presets or tuple(layer_presets.preset_names(eff.layers))
    return None


def _entry_defaults(eff: layer_data.EffectiveConfig) -> dict[str, Any]:
    """Return the default of each set leaf of a named entry, worked out for that entry.

    An entry fills some defaults from its siblings (a provider's `server_compaction` from its
    `deployment` and `base_url`), so the schema default can be wrong for it: the leaf's default
    is the value the entry takes when validated again without it.

    Args:
        eff: The effective config.

    Returns:
        The default by dotted leaf; a leaf the entry cannot do without is left out.
    """
    merged, _ = layer_data.merge_layers(list(eff.layers))
    out: dict[str, Any] = {}

    def walk(model: pydantic.BaseModel, raw: dict[str, object], prefix: tuple[str, ...]) -> None:
        for name in type(model).model_fields:
            value, sub = getattr(model, name), raw.get(name)
            if not json_shape.is_object(sub):
                continue
            if isinstance(value, pydantic.BaseModel):
                walk(value, sub, (*prefix, name))
            elif json_shape.is_object(value):
                for key, entry in value.items():
                    fields = sub.get(key)
                    if isinstance(entry, pydantic.BaseModel) and json_shape.is_object(fields):
                        entry_defaults(entry, fields, (*prefix, name, key))

    def entry_defaults(
        entry: pydantic.BaseModel, raw: dict[str, object], prefix: tuple[str, ...]
    ) -> None:
        for leaf in layer_data.flatten_leaves(raw):
            try:
                checked = type(entry).model_validate(_without(raw, io.split_key(leaf)))
            except pydantic.ValidationError:
                continue
            key = io.render_key((*prefix, *io.split_key(leaf)))
            out[key] = io.read_toml_leaf(checked.model_dump(), leaf)

    walk(eff.config, merged, ())
    return out


def _without(table: dict[str, object], parts: list[str]) -> dict[str, object]:
    """Return a copy of the table without the leaf at the path."""
    out = dict(table)
    head, *rest = parts
    if rest and json_shape.is_object(sub := out.get(head)):
        out[head] = _without(sub, rest)
    else:
        out.pop(head, None)
    return out


def _has_mcp_query(parts: list[str], value: object) -> bool:
    """Return whether the setting holds an MCP URL with a query."""
    # Mask the whole setting so an editor cannot save a URL with a placeholder query.
    return (
        parts[:2] == ["mcp", "servers"]
        and parts[3:] == ["url"]
        and isinstance(value, str)
        and bool(value.partition("?")[2])
    )


def build_config_view(
    eff: layer_data.EffectiveConfig, *, resolved: dict[str, Resolved] | None = None
) -> ConfigView:
    """Build the flat view every UI renders from the effective config.

    Args:
        eff: The effective config with its provenance.
        resolved: A dotted key to the value a run uses, for a setting a run works out
            (compaction sized from the model's context window); it fills `effective_value`
            and `found_in` only, never provenance or the modified flag.

    Returns:
        The view.
    """
    resolved = resolved or {}
    leaves = layer_data.config_leaves(eff.config)
    entry_defaults = _entry_defaults(eff)
    replaced = _replacements(eff.config)
    # A replacing value of its setting's type prints at its own key too; the rest stays masked.
    shown = {r.leaf for r in replaced.values() if r.value is not None and r.key == r.leaf}
    by_section: dict[str, list[str]] = {}
    for leaf in leaves:
        by_section.setdefault(io.split_key(leaf)[0], []).append(leaf)
    ordered = sorted(by_section)

    settings: list[ConfigSetting] = []
    for section in ordered:
        for leaf in sorted(by_section[section]):
            value = leaves[leaf]
            source = eff.sources.get(leaf, "default")
            origin = eff.origin(leaf)
            label = source
            if source == "preset":
                file = origin.path if origin and origin.path else "built-in"
                label = f"preset {eff.config.agent6.preset} ({file})"
            holder = layer_data.source_key(eff.config, leaf)
            parts = io.split_key(leaf)
            schema = field_schema(eff.config.__class__, parts) or FieldSchema()
            py_type, choices = schema.py_type, schema.choices
            if py_type == "Any":
                py_type = _type_label(type(value))
            if choices is None:
                choices = _configured_choices(eff, leaf)
                if choices is not None:
                    py_type = "choice"
            worked = resolved.get(leaf, Resolved(value))
            eff_val = worked.value
            if (by := replaced.get(leaf)) is not None:
                eff_val = by.value
            # A leaf no layer sets holds its default, which an entry may fill from its siblings.
            default = value if source == "default" else entry_defaults.get(leaf, schema.default)
            settings.append(
                ConfigSetting(
                    key=leaf,
                    section=section,
                    value=value,
                    effective_value=eff_val,
                    default=default,
                    source=source,
                    source_key=holder,
                    source_label=layer_data.source_text(leaf, holder, label),
                    replaced_by=by.key if by is not None else "",
                    found_in=worked.found_in,
                    edit_layer="repo" if origin and origin.name == "repo" else "global",
                    # Provenance, not "differs from the default": a layer may pin that value.
                    modified=source != "default",
                    py_type=py_type,
                    choices=choices,
                    description=schema.description,
                    choice_meanings=schema.choice_meanings,
                    display_safe=schema.display_safe,
                    mask_value=(schema.mask_value and leaf not in shown)
                    or _has_mcp_query(parts, value),
                    model_role=models_choices.model_picker_role(leaf) or "",
                )
            )
    return ConfigView(settings=tuple(settings), sections=tuple(ordered), layers=eff.layers)


# Rendering: `config show`.


def format_value(val: Any, *, display_safe: bool = False, mask_value: bool = False) -> str:
    """Return a config leaf value as every surface prints it.

    Args:
        val: The raw value.
        display_safe: Permit mapping values instead of masking them.
        mask_value: Hide the whole value.

    Returns:
        TOML literals, with mapping values masked unless display-safe; `(unset)` for None.
    """
    if mask_value:
        val = "***"
    if val is None:
        return "(unset)"
    return io.format_toml_value(display_mapping(val, display_safe=display_safe), dates=True)


def format_leaf(leaf: str, value: Any, *, mask_unknown: bool = False) -> str:
    """Return a dotted leaf's value masked as its setting's display policy says.

    Args:
        leaf: The dotted leaf; a preset's leaf reads the setting it overrides.
        value: The raw value.
        mask_unknown: Mask a leaf that is no setting, since nothing says its value is safe.

    Returns:
        The value as `format_value` prints it.
    """
    parts = io.split_key(leaf)
    if parts[0] == "presets":
        parts = parts[2:]
    known = field_schema(config_model.Config, parts) if parts else None
    schema = known or FieldSchema(mask_value=mask_unknown)
    return format_value(
        value,
        display_safe=schema.display_safe,
        mask_value=schema.mask_value or _has_mcp_query(parts, value),
    )


def display_mapping(value: object, *, display_safe: bool = False) -> object:
    """Return mapping keys with masked values unless the model marks them display-safe.

    Args:
        value: The raw setting value.
        display_safe: Permit displaying mapping values.

    Returns:
        The masked mapping, or the original value when no masking is needed.
    """
    if display_safe:
        return value
    if isinstance(value, dict):
        # Python config can carry non-string keys. Mask their values too.
        table: dict[object, object] = value
        return {key: "***" for key in table}
    if json_shape.is_sequence(value):
        return [display_mapping(item) for item in value]
    return value


def _replacements(cfg: config_model.Config) -> dict[str, registry.Replacement]:
    """Return each role setting a provider's `extra_body` replaces, by the role's leaf."""
    out: dict[str, registry.Replacement] = {}
    for role in cfg.models.roles:
        rm = cfg.models.resolve(role)
        for setting in ("effort", "temperature"):
            if (found := registry.replacement(cfg, rm, setting)) is not None:
                out[f"models.{role}.{setting}"] = found
    return out


def _replacing(s: ConfigSetting) -> str:
    """Return the replacing `extra_body` value as text, `***` when it stays masked."""
    value = s.effective_value
    return value if isinstance(value, str) else "***" if value is None else format_value(value)


def _worked_out(s: ConfigSetting) -> str:
    """Return the worked-out value as text when it differs from the written one, else ""."""
    shown = format_value(s.value, display_safe=s.display_safe, mask_value=s.mask_value)
    used = format_value(s.effective_value, display_safe=s.display_safe, mask_value=s.mask_value)
    if used == shown:
        return ""
    return s.effective_value if isinstance(s.effective_value, str) and not s.mask_value else used


def used_value(s: ConfigSetting) -> str:
    """Return the value a run uses when it differs from the written one, else "".

    A string prints bare, as a worked-out word: `"auto"  (full)`. A value read from a file
    or a provider's `extra_body` names it: `["make", "test"] from AGENTS.md`,
    `0.7 from providers.x.extra_body.temperature`.

    Args:
        s: The setting.

    Returns:
        The used value, naming its file or key when it has one; "" when it matches the
        written one.
    """
    if s.replaced_by:
        return f"{_replacing(s)} from {s.replaced_by}"
    used = _worked_out(s)
    return f"{used} from {s.found_in}" if used and s.found_in else used


def display_value(s: ConfigSetting) -> str:
    """Return the value column: the written value, then the value a run uses when it differs.

    A replaced value reads `0.2  (replaced: 0.7)`; `uses` names the replacing key or file.

    Args:
        s: The setting.

    Returns:
        The column's text.
    """
    shown = format_value(s.value, display_safe=s.display_safe, mask_value=s.mask_value)
    if s.replaced_by:
        return f"{shown}  (replaced: {_replacing(s)})"
    used = _worked_out(s)
    return f"{shown}  ({used})" if used else shown


def _truncate(text: str, width: int) -> str:
    """Return the text cut to `width`, an ellipsis marking the cut."""
    if len(text) <= width:
        return text
    if width <= 1:
        return text[:width]
    return text[: width - 1] + "\u2026"


def description_points(description: str) -> tuple[str, ...]:
    """Return a description's points, one per `; ` in the field's text, markdown bold stripped.

    A field description is a chain of points joined by semicolons (the docs table cell is one
    line); every editor shows them one per line.

    Args:
        description: The field's description.

    Returns:
        The points, blanks dropped.
    """
    points = (point.strip() for point in description.replace("**", "").split("; "))
    return tuple(point for point in points if point)


def plain_description(description: str) -> str:
    """Return a leaf's description as a terminal shows it, one point per line."""
    return "\n".join(description_points(description))


def _description_lines(description: str, indent: str) -> list[str]:
    """Return the description wrapped for a terminal at the given indent, one point per line."""
    return [
        line
        for point in description_points(description)
        for line in textwrap.wrap(
            point,
            width=92,
            initial_indent=indent,
            subsequent_indent=indent,
            break_on_hyphens=False,
            break_long_words=False,
        )
    ]


def _leaf_json(s: ConfigSetting) -> dict[str, Any]:
    """Return one leaf's JSON view, shared by the full dump and the single-key path.

    Attributes:
        value: The value the layers hold, masked when secret.
        effective: The value a run uses, masked when secret.
        default: The value with no layer setting it, worked out for a named entry.
        source: The layer that supplied the value.
        source_key: The key that holds the value; another key on an inherited role field.
        source_label: The source for display, with the name and defining file of a preset,
            after `source_key` when that is another key.
        replaced_by: The provider `extra_body` key a role's calls send in place of the value.
        edit_layer: The global or repo config an editor selects for Save.
        modified: Whether a config layer set the value.
        type: The config editor's type name.
        choices: Allowed enum values, or null for open input.
        choice_meanings: Short meanings keyed by fixed choice value.
        description: The config model's field meaning.
        display: The rendered value, then the value a run uses when it differs.
        uses: The value a run uses, then the key or file it came from; "" when it is the
            written value.
        default_display: The rendered default value.
        model_role: The role whose model picker the leaf opens; "" for every other leaf.
        description_points: The description's points, one per line in an editor.

    Args:
        s: The leaf.

    Returns:
        The leaf's fields with mapping values masked unless display-safe, plus
        `display` and `default_display` for text rendering.
    """
    return {
        "value": "***" if s.mask_value else display_mapping(s.value, display_safe=s.display_safe),
        "effective": "***"
        if s.mask_value or (s.replaced_by and s.effective_value is None)
        else display_mapping(s.effective_value, display_safe=s.display_safe),
        "default": display_mapping(s.default, display_safe=s.display_safe),
        "source": s.source,
        "source_key": s.source_key,
        "source_label": s.source_label,
        "replaced_by": s.replaced_by,
        "edit_layer": s.edit_layer,
        "modified": s.modified,
        "type": s.py_type,
        "choices": list(s.choices) if s.choices is not None else None,
        "description": s.description,
        "choice_meanings": s.choice_meanings,
        "display": display_value(s),
        "uses": used_value(s),
        "default_display": format_value(s.default, display_safe=s.display_safe),
        "model_role": s.model_role,
        "description_points": list(description_points(s.description)),
    }


def render_key_detail(
    eff: layer_data.EffectiveConfig,
    keys: list[str],
    *,
    resolved: dict[str, Resolved] | None = None,
    color: bool = False,
    as_json: bool = False,
) -> str:
    """Render the leaves under the given keys untruncated, for `config show <key>...`.

    Args:
        eff: The effective config.
        keys: Leaf paths or section prefixes, in the order to print.
        resolved: The caller-resolved values, as for `build_config_view`.
        color: Bold the key and dim the meaning with ANSI.
        as_json: Print the leaves' JSON views instead.

    Returns:
        Each leaf's value, source, default, choices and meaning.

    Raises:
        KeyError: The first key that matches nothing.
    """
    view = build_config_view(eff, resolved=resolved)
    matched: list[ConfigSetting] = []
    for key in (io.render_key(io.split_key(raw)) for raw in keys):
        hits = [s for s in view.settings if s.key == key or s.key.startswith(key + ".")]
        if not hits:
            raise KeyError(key)
        matched.extend(s for s in hits if s not in matched)
    if as_json:
        return json.dumps({s.key: _leaf_json(s) for s in matched}, indent=2, default=str)
    lines: list[str] = []
    for s in matched:
        value = format_value(s.value, display_safe=s.display_safe, mask_value=s.mask_value)
        header = f"{'*' if s.modified else ' '} {s.key}"
        lines.append(f"\x1b[1m{header}\x1b[0m" if color else header)
        lines.append(f"    value:   {value}")
        if used := used_value(s):
            lines.append(f"    uses:    {used}")
        if s.modified:
            lines.append(f"    default: {format_value(s.default, display_safe=s.display_safe)}")
        lines.append(f"    source:  {s.source_label}")
        if s.choices:
            lines.append(f"    choices: {', '.join(s.choices)}")
        for value in s.choices or ():
            if meaning := s.choice_meanings.get(value):
                lines.append(f"      {value}: {meaning}")
        if s.description:
            wrapped = _description_lines(s.description, "             ")
            wrapped[0] = "    meaning: " + wrapped[0].lstrip()
            lines.extend(f"\x1b[2m{line}\x1b[0m" if color else line for line in wrapped)
    return "\n".join(lines) + "\n"


def render_show(
    eff: layer_data.EffectiveConfig,
    *,
    as_json: bool = False,
    resolved: dict[str, Resolved] | None = None,
    color: bool = False,
    descriptions: bool = False,
) -> str:
    """Render the effective config and its provenance for `config show`.

    Args:
        eff: The effective config.
        as_json: Emit the full per-leaf JSON view instead of the table.
        resolved: The caller-resolved values, as for `build_config_view`.
        color: Dim the default rows with ANSI so the operator-set rows stand out.
        descriptions: Print each leaf's meaning wrapped under its row.

    Returns:
        A section-grouped, fixed-width table of key, value and source with a leading
        `*` on rows a layer set, then the provenance legend.
    """
    view = build_config_view(eff, resolved=resolved)
    if as_json:
        payload = {s.key: _leaf_json(s) for s in view.settings}
        return json.dumps(payload, indent=2, default=str)  # the view's order, which the web keeps

    by_section: dict[str, list[ConfigSetting]] = {}
    for s in view.settings:
        by_section.setdefault(s.section, []).append(s)

    # Room for the longest key of a built-in role; a longer named entry's key is cut.
    key_w = min(max((len(s.key) for s in view.settings), default=10) + 1, 47)
    val_w = 40
    lines: list[str] = []

    def emit(s: ConfigSetting) -> None:
        """Append one leaf's row, and its meaning when asked."""
        value = display_value(s)
        mark = "*" if s.modified else " "
        key, val = _truncate(s.key, key_w), value
        row = f"{mark} {key:<{key_w}} {val:<{val_w}} {s.source_label}"
        lines.append(f"\x1b[2m{row}\x1b[0m" if color and not s.modified else row)
        if descriptions and s.description:
            for line in _description_lines(s.description, "      "):
                lines.append(f"\x1b[2m{line}\x1b[0m" if color else line)

        if descriptions:
            for value in s.choices or ():
                if meaning := s.choice_meanings.get(value):
                    lines.append(f"      {value}: {meaning}")

    # Top-level scalars first and headerless, as TOML requires, so the output pastes back.
    scalars = [s for s in view.settings if "." not in s.key]
    if scalars:
        for s in scalars:
            emit(s)
        lines.append("")
    for section in view.sections:
        rows = [s for s in by_section[section] if "." in s.key]
        if not rows:
            continue
        lines.append(f"[{section}]")
        for s in rows:
            emit(s)
        lines.append("")
    legend_layers = ", ".join(
        f"{lyr.name}={lyr.path}" for lyr in view.layers if lyr.path is not None
    )
    lines.append("source: default | " + (legend_layers or "(no config files; all defaults)"))
    lines.append("* = set by a config layer (see the source column)")
    for layer in eff.layers:
        # The source column's "flag" reads back to the file the operator typed.
        if layer.name == "flag" and layer.path is not None:
            lines.append(f"flag = {layer.path}")
    return "\n".join(lines).rstrip("\n") + "\n"

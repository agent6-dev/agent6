# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""The argcomplete completers for the CLI parser; each offers exactly what its verb accepts."""

from __future__ import annotations

import argparse
import contextlib
import functools
import pathlib
from collections.abc import Callable
from typing import Any

from agent6 import directive, json_shape, paths
from agent6.app.review import actions as review_actions
from agent6.config import (
    io,
    layer,
    layer_data,
    layer_presets,
    provider_config,
    provider_templates,
    validation,
    write_validation,
)
from agent6.config import model as config_model
from agent6.machine import installed
from agent6.models import choices as models_choices
from agent6.sessions import id, layout, process
from agent6.ui.cli import common, config_secrets
from agent6.viewmodel import listing
from agent6.viewmodel import listing as viewmodel_listing
from agent6.viewmodel.machine import state as machine_state
from agent6.viewmodel.session import log as session_log
from agent6.viewmodel.session import state as session_state


def complete_finding_ids(prefix: str, **kw: Any) -> list[str]:
    """Complete finding IDs from the selected session's saved evidence.

    Args:
        prefix: The typed finding ID prefix.
        **kw: The argcomplete context containing parsed_args.

    Returns:
        Matching finding IDs, or an empty list without a readable session.
    """
    parsed = kw.get("parsed_args")
    target = getattr(parsed, "session_id", "") or getattr(parsed, "target", "")
    if not target:
        return []
    try:
        saved = common.resolve_session_layout(pathlib.Path.cwd(), target)
        view = review_actions.read_review(saved.session_dir)
    except (id.SessionIdError, OSError, review_actions.ReviewActionError):
        return []
    return sorted(f.finding_id for f in view.findings if f.finding_id.startswith(prefix))


def _explicit_config(kw: dict[str, object]) -> tuple[pathlib.Path, ...]:
    """Return the `--config FILE` layers already typed on the line, before and after the verb.

    Args:
        kw: A completer's keyword arguments; its `parsed_args` is the line parsed so far.

    Returns:
        The files, those before the verb first.
    """
    parsed = kw.get("parsed_args")
    before = getattr(parsed, "config", None)
    after = getattr(parsed, "config_after", None)
    return tuple(
        path
        for layers in (before, after)
        if json_shape.is_array(layers)
        for path in layers
        if isinstance(path, pathlib.Path)
    )


def _never_raises(fn: Callable[..., list[str]]) -> Callable[..., list[str]]:
    """Return the completer wrapped to answer nothing on any exception.

    A traceback would land on the operator's command line.

    Args:
        fn: The completer to guard.

    Returns:
        The guarded completer.
    """

    @functools.wraps(fn)
    def guarded(*args: Any, **kwargs: Any) -> list[str]:
        """Return the completions, or none."""
        try:
            return fn(*args, **kwargs)
        except Exception:
            return []

    return guarded


@_never_raises
def _complete_providers(prefix: str, **kw: object) -> list[str]:
    """Return the configured providers, the provider templates and `mcp.<name>` per `url` server."""
    names = set(provider_templates.PROVIDER_TEMPLATES)
    with contextlib.suppress(validation.ConfigError):
        cfg = layer.load_effective(pathlib.Path.cwd(), _explicit_config(kw)).config
        names |= set(cfg.providers) | {f"mcp.{n}" for n, srv in cfg.mcp.servers.items() if srv.url}
    return sorted(n for n in names if n.startswith(prefix))


@_never_raises
def _complete_presets(prefix: str, **kw: object) -> list[str]:
    """Return the built-in presets and the configured `[presets.*]` names."""
    names = layer_presets.available_preset_names(pathlib.Path.cwd(), _explicit_config(kw))
    return [n for n in names if n.startswith(prefix)]


@_never_raises
def _complete_skills(prefix: str, **_kw: object) -> list[str]:
    """Return the installed and extra-dir skill names."""
    from agent6.ui.cli import skills_cmds  # noqa: PLC0415

    return [
        n
        for n in skills_cmds.resolved_skill_names_for_completion(pathlib.Path.cwd())
        if n.startswith(prefix)
    ]


@_never_raises
def _complete_memory_names(prefix: str, **_kw: object) -> list[str]:
    """Return the names of this repository's memory facts."""
    from agent6.context import memory  # noqa: PLC0415

    facts = memory.index_entries(paths.state_dir(pathlib.Path.cwd()))
    return [name for name, _first in facts if name.startswith(prefix)]


@_never_raises
def _complete_branches(prefix: str, **kw: object) -> list[str]:
    """Return the local branches, read by agent6's git under the config the command loads."""
    from agent6.app.session import setup as session_setup  # noqa: PLC0415
    from agent6.tools import git_jail  # noqa: PLC0415
    from agent6.vcs.git import history  # noqa: PLC0415

    cwd = pathlib.Path.cwd()
    session_setup.defer_git_ops_policy(cwd, _explicit_config(kw))
    try:
        refs = history.list_refs(cwd)
    finally:
        # argcomplete ends the process without the exit handler that closes a git jail.
        git_jail.close_all()
    return sorted(r.name for r in refs if r.kind == "branch" and r.name.startswith(prefix))


@_never_raises
def _complete_installed_machines(prefix: str, **_kw: object) -> list[str]:
    """Return the installed machine names."""
    return [f.parent.name for f in installed.machine_files() if f.parent.name.startswith(prefix)]


@_never_raises
def _complete_mcp_servers(prefix: str, **kw: object) -> list[str]:
    """Return the configured MCP server names."""
    effective = layer.load_effective(pathlib.Path.cwd(), _explicit_config(kw))
    target = "repo" if getattr(kw.get("parsed_args"), "to_repo", False) else "global"
    from agent6.ui.cli import mcp_add  # noqa: PLC0415

    return sorted(
        name
        for name in effective.config.mcp.servers
        if name.startswith(prefix) and target in mcp_add._layers_holding(effective, name)
    )


@_never_raises
def _complete_model_routes(prefix: str, **kw: object) -> list[str]:
    """Return every `provider/model` route the config can run, for `sessions review --model`."""
    try:
        cfg = layer.load_effective(pathlib.Path.cwd(), _explicit_config(kw)).config
    except validation.ConfigError:
        return []
    return [r for r in models_choices.route_choices(cfg) if r.startswith(prefix)]


def _config_or_defaults(kw: dict[str, object]) -> config_model.Config:
    """Return the typed line's config; the defaults, with the built-in roles, while none loads."""
    try:
        return layer.load_effective(pathlib.Path.cwd(), _explicit_config(kw)).config
    except validation.ConfigError:
        return config_model.Config()


@_never_raises
def _complete_selectors(prefix: str, **kw: object) -> list[str]:
    """Return every role, then every `provider/model`, for a session's `--model`."""
    selectors = models_choices.selector_choices(_config_or_defaults(kw))
    return [s for s in selectors if s.startswith(prefix)]


@_never_raises
def _complete_parallel_models(prefix: str, **kw: object) -> list[str]:
    """Return the selectors for `run --parallel`, completing the entry after the last comma."""
    _, frag = directive.split_selector(prefix.rpartition(",")[2].lstrip())
    lead = prefix.removesuffix(frag)
    selectors = models_choices.selector_choices(_config_or_defaults(kw))
    return [lead + s for s in selectors if s.startswith(frag)]


@_never_raises
def _complete_model_roles(prefix: str, **kw: object) -> list[str]:
    """Return the roles `agent6 model` can set, then `all`."""
    return [r for r in (*_config_or_defaults(kw).models.roles, "all") if r.startswith(prefix)]


def _config_enum_choices(
    config_paths: tuple[pathlib.Path, ...] = (),
) -> dict[str, tuple[str, ...]]:
    """Return every closed-value leaf's allowed values, through the view the config surfaces render.

    A bool completes like an enum: `config set` takes exactly `true` or `false`.

    Args:
        config_paths: The `--config` files already typed on the line.

    Returns:
        The values, keyed by the leaf's dotted key.
    """
    from agent6.viewmodel import config_view  # noqa: PLC0415

    try:
        view = config_view.build_config_view(layer.load_effective(pathlib.Path.cwd(), config_paths))
    except validation.ConfigError:
        # A config that does not load still completes: the schema carries the choices.
        view = config_view.build_config_view(
            layer_data.EffectiveConfig(
                config=config_model.Config(),
                sources={},
                layers=(),
                presets=tuple(
                    layer_presets.available_preset_names(pathlib.Path.cwd(), config_paths)
                ),
            )
        )
    out: dict[str, tuple[str, ...]] = {}
    for setting in view.settings:
        if setting.py_type == "bool":
            out[setting.key] = ("true", "false")
            continue
        if setting.py_type != "choice" or not setting.choices:
            continue
        out[setting.key] = tuple(setting.choices)
    return out


def _config_list_keys(config_paths: tuple[pathlib.Path, ...] = ()) -> set[str]:
    """Return the list leaves `config add` and `config remove` accept."""
    from agent6.viewmodel import config_view  # noqa: PLC0415

    effective = layer.load_effective(pathlib.Path.cwd(), config_paths)
    return {
        setting.key
        for setting in config_view.build_config_view(effective).settings
        if setting.py_type == "list"
    }


def _user_preset_names(config_paths: tuple[pathlib.Path, ...] = ()) -> list[str]:
    """Return the user-defined `[presets.*]` names.

    A built-in the operator has not replaced is withheld: writing `presets.<builtin>.*`
    replaces the built-in table wholesale.

    Args:
        config_paths: The `--config` files already typed on the line.

    Returns:
        The names; none when a config layer is unreadable or malformed.
    """
    try:
        return [
            p.name
            for p in layer_presets.preset_catalog(pathlib.Path.cwd(), config_paths).presets
            if p.origin != "built-in"
        ]
    except validation.ConfigError:
        return []


@_never_raises
def _complete_config_keys(
    prefix: str, *, settable: bool = True, sections: bool = False, **kw: object
) -> list[str]:
    """Return the dotted config keys the verb accepts.

    Args:
        prefix: The typed prefix; from `preset` on, the user's `presets.<name>.<leaf>`
            paths are offered too, without the `[agent6]` table's keys.
        settable: Offer the enum keys and the preset paths, which `config get` rejects.
        sections: Offer section prefixes too, for `config show`.
        **kw: argcomplete's keyword arguments.

    Returns:
        The keys starting with prefix, sorted: only list keys for `config add` and
        `config remove`, and no operator-only key for a `--machine-file` write.
    """
    from agent6.viewmodel import config_view  # noqa: PLC0415

    explicit = _explicit_config(kw)
    if getattr(kw.get("parsed_args"), "secret", False):
        return [key for key in config_secrets.keys(explicit) if key.startswith(prefix)]
    try:
        keys = set(layer.leaf_keys(layer.load_effective(pathlib.Path.cwd(), explicit)))
        parents = {
            io.render_key(parts[:i])
            for key in keys
            for parts in (io.split_key(key),)
            for i in range(1, len(parts))
        }
        keys |= {
            key
            for key in parents
            if (schema := config_view.field_schema(config_model.Config, io.split_key(key)))
            is not None
            and schema.py_type == "table"
            and not write_validation.names_a_section(key)
        }
    except validation.ConfigError:
        keys = set()
    if settable:
        keys |= set(_config_enum_choices(explicit))
    command = getattr(kw.get("parsed_args"), "config_command", "")
    if command in ("add", "remove"):
        keys &= _config_list_keys(explicit)
    if sections:
        keys |= {
            io.render_key(parts[:i])
            for key in keys
            for parts in (io.split_key(key),)
            for i in range(1, len(parts))
        }
    if settable and prefix.startswith("preset"):
        pool = {k for k in keys if io.split_key(k)[0] != "agent6"}
        keys |= {
            io.render_key(("presets", name, *io.split_key(k)))
            for name in _user_preset_names(explicit)
            for k in pool
        }
    if command in ("set", "unset", "add", "remove") and isinstance(
        getattr(kw.get("parsed_args"), "machine_file", None), pathlib.Path
    ):
        from agent6.machine import schema as machine_schema  # noqa: PLC0415

        keys = {key for key in keys if machine_schema.protected_overlay_key_error(key) is None}
    return sorted(k for k in keys if k.startswith(prefix))


# Offered for any `providers.<name>.extra_body` value, matched by suffix; OpenRouter routing.
_EXTRA_BODY_RECIPES: tuple[str, ...] = (
    '{ provider = { sort = "throughput" } }',
    '{ provider = { sort = "latency" } }',
    '{ provider = { sort = "price" } }',
)


@_never_raises
def _complete_config_values(
    prefix: str, parsed_args: argparse.Namespace | None = None, **_kw: object
) -> list[str]:
    """Return the values the config key already typed accepts.

    Args:
        prefix: The text typed so far.
        parsed_args: The line parsed so far; its `key` is the config key.

    Returns:
        The key's enum or configured choices, a role's provider's model ids, or the
        extra_body recipes, those starting with prefix; none for a key the verb refuses.
    """
    if getattr(parsed_args, "secret", False):
        return []
    key = getattr(parsed_args, "key", "") or ""
    if isinstance(getattr(parsed_args, "machine_file", None), pathlib.Path):
        from agent6.machine import schema as machine_schema  # noqa: PLC0415

        if machine_schema.protected_overlay_key_error(key) is not None:
            return []
    parts = io.split_key(key)
    schema_key = io.render_key(parts[2:] if len(parts) > 2 and parts[0] == "presets" else parts)
    config_paths = _explicit_config({"parsed_args": parsed_args})
    if getattr(parsed_args, "config_command", "") in (
        "add",
        "remove",
    ) and schema_key not in _config_list_keys(config_paths):
        return []
    choices = list(_config_enum_choices(config_paths).get(schema_key, ()))
    if key.endswith(".extra_body"):
        choices += list(_EXTRA_BODY_RECIPES)
    if not choices:
        with contextlib.suppress(validation.ConfigError):
            choices = models_choices.config_value_choices(
                layer.load_effective(pathlib.Path.cwd(), config_paths), schema_key
            )
    return [v for v in choices if v.startswith(prefix)]


@_never_raises
def _complete_model_verb_values(
    prefix: str, parsed_args: argparse.Namespace | None = None, **kw: object
) -> list[str]:
    """Return the provider names and routes for `model <role> PROVIDER/MODEL`.

    Only once a role is typed, a new one included: argcomplete bleeds every optional
    positional's completer into the first slot.

    Args:
        prefix: The text typed so far.
        parsed_args: The line parsed so far.
        **kw: The rest of argcomplete's keyword arguments.

    Returns:
        The config's provider names, then its routes, each starting with prefix.
    """
    role = getattr(parsed_args, "role", None)
    if role is None or (role != "all" and provider_config.role_name_refusal(role)):
        return []
    from agent6.ui.cli import model  # noqa: PLC0415

    providers = [
        name
        for name in model._connected_providers(_explicit_config({"parsed_args": parsed_args}))
        if name.startswith(prefix)
    ]
    return providers + _complete_model_routes(prefix, parsed_args=parsed_args, **kw)


@_never_raises
def _complete_session_ids(prefix: str, **_kw: object) -> list[str]:
    """Return the ids across every session bucket, what `--from` accepts."""
    return sorted(
        d.name for d in common.all_session_dirs(pathlib.Path.cwd()) if d.name.startswith(prefix)
    )


@_never_raises
def _complete_session_ports(prefix: str, parsed_args: object = None, **_kw: object) -> list[str]:
    """Return the ports the session is listening on; only something inside its network sees them."""
    target = str(getattr(parsed_args, "target", "") or "")

    layout = common.resolve_or_newest_layout(pathlib.Path.cwd(), target)
    if layout is None:
        return []
    return [
        str(p) for p in process.listening_ports(layout.session_dir) if str(p).startswith(prefix)
    ]


@_never_raises
def _complete_resumable_ids(prefix: str, **_kw: object) -> list[str]:
    """Return the ids `resume` and `fork` pick up: every resumable bucket, not a machine draft."""
    from agent6.app import resume_record  # noqa: PLC0415

    out: list[str] = []
    for bucket in resume_record.resumable_bucket_dirs(paths.state_dir(pathlib.Path.cwd())):
        if not bucket.is_dir():
            continue
        out += [d.name for d in bucket.iterdir() if d.is_dir() and d.name.startswith(prefix)]
    return sorted(out)


@_never_raises
def _complete_answerable_ids(prefix: str, **_kw: object) -> list[str]:
    """Return sessions with pending questions or live approvals."""
    return sorted(
        d.name
        for d in common.all_session_dirs(pathlib.Path.cwd())
        if d.name.startswith(prefix)
        and (
            session_log.scan_session_log(d / layout.LOGS_NAME).pending_questions > 0
            or (viewmodel_listing.session_is_live(d) and session_state.open_approval(d) is not None)
        )
    )


@_never_raises
def _complete_live_session_ids(prefix: str, **_kw: object) -> list[str]:
    """Return the live sessions, through the same gate the verbs reaching a running one use."""
    return sorted(
        d.name
        for d in common.all_session_dirs(pathlib.Path.cwd())
        if d.name.startswith(prefix) and listing.session_is_live(d)
    )


@_never_raises
def complete_steer_ids(prefix: str, parsed_args: object = None, **_kw: object) -> list[str]:
    """Return live sessions, or resumable sessions for a finding action."""
    if getattr(parsed_args, "finding", None) or getattr(parsed_args, "resume", False):
        return _complete_resumable_ids(prefix)
    return _complete_live_session_ids(prefix)


@_never_raises
def _complete_exec_rest(prefix: str, parsed_args: argparse.Namespace, **_kw: object) -> list[str]:
    """Return the live sessions `exec` runs in; none after `--new`, which takes no session."""
    return [] if parsed_args.new else _complete_live_session_ids(prefix)


@_never_raises
def _complete_plan_session_ids(prefix: str, **_kw: object) -> list[str]:
    """Return the plan ids, for `plan show` and `plan edit`."""
    plans = common._plans_dir(pathlib.Path.cwd())
    if not plans.is_dir():
        return []
    return sorted(
        p.name
        for p in plans.iterdir()
        if p.is_dir() and p.name.startswith(prefix) and (p / "plan.md").is_file()
    )


def _machine_instance_dirs(prefix: str) -> list[pathlib.Path]:
    """Return the machine instance dirs matching the prefix."""
    from agent6.sessions import layout as sessions_layout  # noqa: PLC0415

    base = sessions_layout.machines_root(paths.state_dir(pathlib.Path.cwd()))
    if not base.is_dir():
        return []
    return [p for p in base.iterdir() if p.is_dir() and p.name.startswith(prefix)]


@_never_raises
def _complete_machine_ids(prefix: str, **_kw: object) -> list[str]:
    """Return every machine instance id, finished ones included."""
    return sorted(p.name for p in _machine_instance_dirs(prefix))


def _machine_ids_taking(prefix: str, verb: machine_state.MachineVerb) -> list[str]:
    """Return the instances the verb acts on, through the verb's own refusal rule."""
    return sorted(
        p.name
        for p in _machine_instance_dirs(prefix)
        if not machine_state.machine_verb_refusal(p, p.name, verb)
    )


@_never_raises
def _complete_pokable_machine_ids(prefix: str, **_kw: object) -> list[str]:
    """Return the instances `machine poke` accepts: those with an open wait."""
    return _machine_ids_taking(prefix, "poke")


@_never_raises
def _complete_stoppable_machine_ids(prefix: str, **_kw: object) -> list[str]:
    """Return the instances `machine stop` has something to stop in: the running ones."""
    return _machine_ids_taking(prefix, "stop")


@_never_raises
def _complete_watch_targets(prefix: str, **_kw: object) -> list[str]:
    """Return every session id and every machine id, what `attach` accepts."""
    return sorted(set(_complete_session_ids(prefix) + _complete_machine_ids(prefix)))


@_never_raises
def _complete_machine_files(prefix: str, **_kw: object) -> list[str]:
    """Return the `*.asm.toml` files under cwd, spelled as the prefix is, and the machines dir's."""
    from agent6.sessions import layout as sessions_layout  # noqa: PLC0415

    cwd = pathlib.Path.cwd()
    absolute = prefix.startswith("/")
    dotted = "./" if prefix.startswith("./") else ""
    out = {
        str(p) if absolute else dotted + str(p.relative_to(cwd)) for p in cwd.rglob("*.asm.toml")
    }
    machines = sessions_layout.machines_root(paths.state_dir(cwd))
    if machines.is_dir():
        out.update(str(p) for p in machines.rglob("*.asm.toml"))
    return sorted(p for p in out if p.startswith(prefix))


@_never_raises
def _complete_machine_targets(prefix: str, **_kw: object) -> list[str]:
    """Return the machine files `_complete_machine_files` offers, and the names they declare."""
    from agent6.app.machine import listing  # noqa: PLC0415

    cwd = pathlib.Path.cwd()
    names = {name for _path, name, _problem in listing.declared_names(cwd) if name != "-"}
    return sorted({*_complete_machine_files(prefix), *(n for n in names if n.startswith(prefix))})

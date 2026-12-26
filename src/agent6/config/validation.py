# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""Shared config validation policy and operator-facing errors."""

from __future__ import annotations

import json
import pathlib
import shlex
from collections.abc import Iterable
from typing import Annotated, NoReturn, TypeIs
from urllib import parse

import pydantic
import pydantic.fields
import pydantic_core

from agent6 import child_env, errors, kinds


class ConfigError(errors.OperatorError):
    """The config file is missing, malformed or invalid: the operator's file, so a refusal."""


class RecordedChoiceError(ConfigError):
    """The config no longer holds what a session's record names; the caller names the session.

    Attributes:
        fork: The message for a fork, which cannot pick another preset.
    """

    def __init__(self, message: str, *, fork: str = "") -> None:
        super().__init__(message)
        self.fork = fork or message


def check_command(config_paths: tuple[pathlib.Path, ...]) -> str:
    """Return the shell command that shows why a config does not load.

    Args:
        config_paths: The `--config` files the failed read used, in command-line order.

    Returns:
        `agent6 check config`, which reads the same files.
    """
    files = (part for path in config_paths for part in ("--config", str(path)))
    return shlex.join(("agent6", *files, "check", "config"))


# A refused value: its key path inside the validated field, the value and why.
Refusal = tuple[tuple[object, ...], object, str]


def is_input_dict(value: object) -> TypeIs[dict[object, object]]:
    """Return whether the raw input is a dictionary, without assuming text keys."""
    return isinstance(value, dict)


def _refusal_error(title: str, refusals: list[Refusal]) -> pydantic.ValidationError:
    """Return one validation error holding each refusal at its own path.

    Args:
        title: The model's name.
        refusals: The refused values.

    Returns:
        The error.
    """
    errors = [
        pydantic_core.InitErrorDetails(
            type="value_error",
            # Pydantic shows a Python key outside its str | int location type by repr.
            loc=tuple(key if isinstance(key, (str, int)) else repr(key) for key in path),
            input=value,
            ctx={"error": ValueError(why)},
        )
        for path, value, why in refusals
    ]
    return pydantic.ValidationError.from_exception_data(title, errors)


def refuse_at_keys(title: str, refusals: Iterable[Refusal]) -> None:
    """Raise each refusal at its own path, so `config fix` names that key and keeps its siblings.

    Args:
        title: The model's name.
        refusals: The refused values.

    Raises:
        pydantic.ValidationError: One error per refusal, when there is one.
    """
    if found := list(refusals):
        error = _refusal_error(title, found)
        raise error


def refuse_at(model: pydantic.BaseModel, why: str, *keys: str) -> NoReturn:
    """Raise one refusal, in the same words, at each named key of a model.

    A rule over several keys sits at the key that asks for more than its default, so
    `config fix` names that key and keeps the section's other keys.

    Args:
        model: The model being validated.
        why: The refusal.
        *keys: The keys it sits at.

    Raises:
        pydantic.ValidationError: Always.
    """
    error = _refusal_error(type(model).__name__, [((k,), getattr(model, k), why) for k in keys])
    raise error


def shown_url(url: str) -> str | None:
    """Return a URL as a refusal may quote it: without the user and the password in it.

    Args:
        url: The refused URL.

    Returns:
        The URL without the part before the `@` of its authority; one with no authority without
        all up to its last `@`; any other as it is. None for a URL that cannot be parsed, which
        no text may quote: a `/` in a password leaves a part of it where the port stands.
    """
    try:
        parts = parse.urlsplit(url)
        parts.port  # noqa: B018  # raises ValueError on a port that is no number in range
    except ValueError:
        return None
    if not parts.netloc:
        return url.rpartition("@")[2]
    if "@" not in parts.netloc:
        return url
    return parse.urlunsplit(parts._replace(netloc=parts.netloc.rpartition("@")[2]))


def model_route(spec: str) -> kinds.ModelRoute:
    """Parse a persisted, fully qualified route at its first slash.

    Args:
        spec: The provider/model setting.

    Returns:
        The provider and verbatim model id.

    Raises:
        ValueError: The provider or model id is missing.
    """
    provider, slash, model = spec.partition("/")
    if not slash or not provider.strip() or not model.strip():
        raise ValueError('model must be fully qualified: model = "provider/model"')
    return kinds.ModelRoute(provider, model)


def refuse_split_model(data: object, where: str) -> None:
    """Refuse a settings table holding the old provider leaf.

    Args:
        data: The raw settings table.
        where: The table's path.

    Raises:
        ValueError: The table holds provider, with or without model.
    """
    if is_input_dict(data) and "provider" in data:
        route = f"{data['provider']}/{data.get('model', '<model>')}"
        raise ValueError(
            f"[{where}] provider and model are one setting now: model = {json.dumps(route)}"
        )


def refuse_unknown_user(key: str, entry: str) -> None:
    """Refuse a `~user` path whose user does not exist, which `Path.expanduser` raises on.

    Args:
        key: The config key, as the refusal names it.
        entry: The configured path.

    Raises:
        ValueError: `Path.expanduser` cannot expand the entry.
    """
    try:
        pathlib.Path(entry).expanduser()
    except RuntimeError:
        raise ValueError(f"{key}: no user named in {entry!r}") from None


# strict: TOML delivers native types, so a typo must not coerce ("5" is not an int).
# allow_inf_nan=False: an inf timeout raises OverflowError; an inf or nan budget cap never binds.
MODEL_CONFIG = pydantic.ConfigDict(extra="forbid", frozen=True, strict=True, allow_inf_nan=False)

# The validation context of one layer, preset or written value, which can name what another holds.
PART = "part"

# The list-to-tuple conversion is the only one strict mode keeps; items stay uncoerced.
StrTuple = Annotated[tuple[str, ...], pydantic.Field(strict=False)]


def _pass_env(names: tuple[str, ...]) -> tuple[str, ...]:
    """Return the names a child may request.

    Args:
        names: A `pass_env` list.

    Returns:
        The names, unchanged.

    Raises:
        ValueError: The list names the web sign-in secret.
    """
    if child_env.WEB_SECRET_ENV in names:
        raise ValueError(
            f"{child_env.WEB_SECRET_ENV} holds the web sign-in secret; remove it from pass_env"
        )
    return names


PassEnv = Annotated[StrTuple, pydantic.AfterValidator(_pass_env)]


def _no_limit_or_positive(value: int) -> int:
    """Refuse a count that is neither positive nor exactly -1.

    Args:
        value: The configured count.

    Returns:
        The count unchanged.

    Raises:
        ValueError: The count is 0 or below -1.
    """
    if value == -1 or value >= 1:
        return value
    raise ValueError("must be 1 or more, or exactly -1 for no limit")


# A count whose zero has no meaning: -1 spells no limit, as it does for the budget caps.
NoLimitOrPositive = Annotated[int, pydantic.AfterValidator(_no_limit_or_positive)]


def _argv_elements(v: tuple[str, ...]) -> tuple[str, ...]:
    """Refuse an empty argv element.

    Args:
        v: The argv.

    Returns:
        The argv unchanged.

    Raises:
        ValueError: An element is empty or whitespace.
    """
    if any(not arg.strip() for arg in v):
        raise ValueError("argv elements must be non-empty strings")
    return v


# Command argv fields: an empty element is a typo; an empty tuple means "unset".
REMOVED_METRIC = "removed config table; set a session metric with run --metric or /metric"

Argv = Annotated[StrTuple, pydantic.AfterValidator(_argv_elements)]


def is_argv_field(info: pydantic.fields.FieldInfo) -> bool:
    """Return whether a field is an `Argv`, by the validator the alias carries.

    Args:
        info: The field's schema.

    Returns:
        True for an `Argv` field.
    """
    return any(
        isinstance(meta, pydantic.AfterValidator) and meta.func is _argv_elements
        for meta in info.metadata
    )

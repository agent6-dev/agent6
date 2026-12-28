# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""The `[providers.*]` model: one entry per backend."""

from __future__ import annotations

import math
import re
from collections.abc import Iterable, Iterator
from typing import Annotated, Any, Literal, get_args
from urllib import parse

import pydantic

from agent6 import json_shape, kinds
from agent6.config import header_config, oauth_config, sandbox_config, validation

_BACKEND_MEANINGS: dict[str, pydantic.JsonValue] = {
    "anthropic": "Use Anthropic Messages API",
    "openai": "Use OpenAI Chat Completions API",
    "chatgpt": "Use ChatGPT subscription API",
    "responses": "Use OpenAI Responses API",
    "claude_code": "Use installed signed-in Claude Code binary",
}

Backend = Literal["anthropic", "openai", "chatgpt", "responses", "claude_code"]
Deployment = Literal["direct", "vertex", "azure"]
AuthStyle = Literal["x_api_key", "bearer", "api_key_header", "none"]

# The backends whose vendor hosts a web search; anthropic and responses entries also need the
# vendor's own address.
WEB_SEARCH_BACKENDS: frozenset[str] = frozenset({"anthropic", "chatgpt", "responses"})
_WEB_SEARCH_BACKEND_NAMES = " or ".join(
    (", ".join(sorted(WEB_SEARCH_BACKENDS)[:-1]), max(WEB_SEARCH_BACKENDS))
)

_WEB_SEARCH_DESCRIPTION = (
    "Offer the provider's hosted web search on the worker's run and ask turns; needs "
    "`chatgpt`, or `anthropic` or `responses` at the vendor's own address"
)


def provider_name_refusal(name: str) -> str:
    """Return why a provider name cannot be one dotted-key component, or "".

    Args:
        name: The proposed provider key.

    Returns:
        The refusal, or "" for a non-empty TOML bare key.
    """
    if not name:
        return "provider name is required"
    if not re.fullmatch(r"[A-Za-z0-9_-]+", name):
        return (
            f"provider name {name!r} is not a valid TOML bare key"
            " (use only ASCII letters, digits, '-', '_')."
        )
    return ""


def role_name_refusal(name: str) -> str:
    """Return why no role can have a name, or "".

    Args:
        name: The role in `[models.<name>]`.

    Returns:
        The refusal, or "" for a name a role can have, the built-in ones included.
    """
    if not name:
        return "role name is required"
    if not re.fullmatch(r"[A-Za-z][A-Za-z0-9_-]*", name):
        return (
            f"role name {name!r} is not valid"
            " (start with an ASCII letter, then use only ASCII letters, digits, '-', '_')."
        )
    if name == "all":
        return (
            f"role name {name!r} is reserved: `agent6 model all` writes the built-in roles"
            " (use another name)."
        )
    return ""


def file_key(loc: Iterable[int | str]) -> list[str]:
    """Return a validation error's location as the parts of the key a config file holds.

    pydantic names the union member after a provider's name; no file holds that part.

    Args:
        loc: The error's location.

    Returns:
        The key's parts.
    """
    parts = [str(part) for part in loc]
    if len(parts) > 2 and parts[0] == "providers" and parts[2] in get_args(Backend):
        del parts[2]
    return parts


_ANTHROPIC_DEFAULT_BASE_URL = "https://api.anthropic.com/v1"
_OPENAI_DEFAULT_BASE_URL = "https://api.openai.com/v1"
_CHATGPT_DEFAULT_BASE_URL = "https://chatgpt.com/backend-api/codex"


def _default_base_url(backend: str, deployment: object) -> str | None:
    """Return the default `base_url` for a format and deployment.

    Args:
        backend: The wire format.
        deployment: The deployment profile.

    Returns:
        The fixed endpoint of a `direct` deployment; None for vertex and azure, whose URL
        carries the project, resource or region and must be configured.
    """
    if deployment != "direct":
        return None
    if backend == "anthropic":
        return _ANTHROPIC_DEFAULT_BASE_URL
    if backend == "responses":
        return None  # no vendor default: the endpoint is whatever the operator stood up
    return _CHATGPT_DEFAULT_BASE_URL if backend == "chatgpt" else _OPENAI_DEFAULT_BASE_URL


def _default_auth_style(backend: str, deployment: object) -> str:
    """Return the default `auth_style` for a format and deployment.

    Args:
        backend: The wire format.
        deployment: The deployment profile.

    Returns:
        The auth style name.
    """
    if deployment == "azure":
        return "api_key_header"
    if deployment == "vertex":
        return "bearer"
    return "x_api_key" if backend == "anthropic" else "bearer"


_BACKEND_DESCRIPTION = (
    "The wire dialect; `openai` (Chat Completions) also serves OpenRouter, Ollama, vLLM, LM "
    "Studio, llama.cpp and Gemini's OpenAI endpoint"
)


# A refused value under `extra_body`: its path in the table, the value, and why.
def _unjsonable(value: object, path: tuple[object, ...]) -> Iterator[validation.Refusal]:
    """Yield each value JSON cannot carry, recursively.

    Args:
        value: The parsed TOML or Python value.
        path: The value's path under `extra_body`.

    Yields:
        A refusal for a non-finite float or a value of a non-JSON type.
    """
    shown = "".join(f"[{part}]" if isinstance(part, int) else f".{part}" for part in path)
    if isinstance(value, float) and not math.isfinite(value):
        yield path, value, f"extra_body{shown} holds a non-finite float, which JSON cannot carry"
    elif json_shape.is_array(value):
        for i, item in enumerate(value):
            yield from _unjsonable(item, (*path, i))
    elif validation.is_input_dict(value):
        for key, item in value.items():
            yield from _unjsonable(item, (*path, key))
    elif value is not None and not isinstance(value, (str, int, float, bool)):
        yield (
            path,
            value,
            f"extra_body{shown} holds a {type(value).__name__}, which JSON cannot carry"
            " (a TOML date/time is the usual cause); quote it as a string",
        )


def _idle_limit(seconds: float) -> float:
    """Require a positive duration or the no-limit sentinel.

    Args:
        seconds: The configured idle limit.

    Returns:
        The validated limit.

    Raises:
        ValueError: The limit is neither positive nor -1.
    """
    if seconds == -1 or seconds > 0:
        return seconds
    raise ValueError("must be positive, or exactly -1 for no idle limit")


IdleCompactSeconds = Annotated[
    float,
    pydantic.AfterValidator(_idle_limit),
    pydantic.Field(
        allow_inf_nan=False,
        description=(
            "Seconds after a worker request starts before agent6 compacts during the wait, or "
            "treats a resume as cold; `-1`: no limit; default `240` on `anthropic` and "
            "`responses`, `-1` on `openai` and `chatgpt`"
        ),
    ),
]

_STREAM_LIMITS = kinds.StreamLimits()

StreamFirstTokenSeconds = Annotated[
    float,
    pydantic.Field(
        gt=0.0,
        allow_inf_nan=False,
        description=(
            "Seconds a reply may stay silent before its first content block starts; past it, "
            "agent6 ends the attempt"
        ),
    ),
]

StreamIdleSeconds = Annotated[
    float,
    pydantic.Field(
        gt=0.0,
        allow_inf_nan=False,
        description=(
            "Seconds a reply may stay silent between events once content has started; past it, "
            "agent6 ends the attempt"
        ),
    ),
]

StreamBlockIdleSeconds = Annotated[
    float,
    pydantic.Field(
        gt=0.0,
        allow_inf_nan=False,
        description=(
            "Seconds a reply may stay silent inside an open thinking or tool-call block; past "
            "it, agent6 ends the attempt"
        ),
    ),
]


class _ProviderBase(pydantic.BaseModel):
    """The transport and auth fields every HTTP provider shares.

    `backend` selects the wire dialect, `deployment` the URL profile, and the auth fields
    the credential; the three compose freely. `base_url` and `auth_style` default from the
    first two in `_fill_defaults`, so an entry naming only `backend` is usable.
    """

    model_config = validation.MODEL_CONFIG

    # Declared here so backend leads every subclass's model_fields; each subclass narrows it.
    backend: Backend
    idle_compact_s: IdleCompactSeconds = -1
    idle_compact_min_chars: int = pydantic.Field(
        default=240000,
        ge=0,
        description=(
            "Character floor for compaction during a wait, including system and tools; "
            "does not apply on resume"
        ),
    )
    deployment: Deployment = pydantic.Field(
        json_schema_extra={
            "choice_meanings": {
                "direct": "Connect directly to provider",
                "vertex": "Route through Google Vertex AI",
                "azure": "Route through Microsoft Azure",
            }
        },
        default="direct",
        description=(
            "Provider URL shape and placement of model name and API version; Azure supports "
            "only the OpenAI format"
        ),
    )
    # Never empty after validation; the host also feeds the egress allow-list.
    base_url: str = pydantic.Field(
        default="",
        description=(
            "The endpoint's address and path prefix, such as `https://api.anthropic.com/v1`; "
            'required for `deployment = "vertex"` or `"azure"` and for `backend = "responses"`; '
            "for a new entry, `agent6 connect` asks for it if the template's URL contains a "
            "placeholder"
        ),
    )
    auth_style: AuthStyle = pydantic.Field(
        json_schema_extra={
            "choice_meanings": {
                "x_api_key": "Send x-api-key authentication header",
                "bearer": "Send Authorization Bearer header",
                "api_key_header": "Send api-key authentication header",
                "none": "Send no authentication header",
            }
        },
        default="bearer",
        description=(
            "Authentication header style; resolved per format and deployment when omitted; "
            "Anthropic uses x-api-key, compatible APIs use bearer, and Azure uses api-key"
        ),
    )
    # Secrets live here and in token_command, never in base_url, extra_headers or extra_query.
    api_key_env: str | None = pydantic.Field(
        default=None,
        min_length=1,
        description=(
            "The environment variable holding the API key, read before `secrets.toml`; unset: the "
            "key `agent6 connect` stored, or none for a local endpoint"
        ),
    )
    token_command: validation.Argv = pydantic.Field(
        default=(),
        description=(
            "argv command printing a short-lived bearer token to stdout; re-run after "
            "`token_command_ttl_s` and once after a `401` or `403`; precedence over "
            "`api_key_env`"
        ),
    )
    token_command_ttl_s: float = pydantic.Field(
        gt=0.0,
        default=300.0,
        description="Seconds a `token_command` token is reused before the command runs again.",
    )
    extra_headers: dict[str, str | header_config.HeaderTemplate] = pydantic.Field(
        default_factory=dict,
        description=(
            "Extra HTTP headers: a literal string rides every API request, and a template table "
            "renders from request facts; the config file is not `0600`, so no secrets"
        ),
    )
    extra_body: dict[str, Any] = pydantic.Field(
        default_factory=dict,
        description=(
            "JSON fields merged last into each model request for this provider, a table key by "
            "key and any other value replacing agent6's; "
            "fields such as `temperature` and `reasoning.effort` override role settings; "
            "config load refuses keys agent6 controls"
        ),
    )
    extra_query: dict[str, str] = pydantic.Field(
        default_factory=dict,
        description="Extra URL query parameters on every request (Azure's `api-version`).",
    )
    oauth: oauth_config.OAuthConfig | None = pydantic.Field(
        default=None,
        description=(
            "An OAuth issuer and public-client registration that `agent6 connect <name>` signs in "
            'at; needs `auth_style = "bearer"` and refuses `api_key_env` and `token_command`'
        ),
    )
    # The connect phase is bounded by providers.transport.CONNECT_TIMEOUT_S instead.
    http_timeout_s: float = pydantic.Field(
        gt=0.0,
        default=600.0,
        description=(
            "Seconds one HTTP call may take to read or write; the connect phase is capped at 20s."
        ),
    )
    stream_first_token_timeout_s: StreamFirstTokenSeconds = _STREAM_LIMITS.first_token_timeout_s
    stream_idle_timeout_s: StreamIdleSeconds = _STREAM_LIMITS.idle_timeout_s
    stream_block_idle_timeout_s: StreamBlockIdleSeconds = _STREAM_LIMITS.block_idle_timeout_s
    web_search: bool = pydantic.Field(default=False, description=_WEB_SEARCH_DESCRIPTION)

    @pydantic.model_validator(mode="before")
    @classmethod
    def _fill_defaults(cls, data: object) -> object:
        """Fill `base_url` and `auth_style` from the format and deployment, refusing bad pairs.

        Args:
            data: The raw table.

        Returns:
            The table with the defaults filled in; a non-dict value unchanged.

        Raises:
            ValueError: Anthropic on azure, chatgpt off `direct`, a deployment with no default
                `base_url` and none configured, or azure without `extra_query["api-version"]`.
        """
        if not validation.is_input_dict(data):
            return data
        data = dict(data)  # the input is the parsed file, which an edit can still write back
        fmt = data.get("backend")
        dep = data.get("deployment", "direct")
        if fmt == "anthropic" and dep == "azure":
            raise ValueError("deployment 'azure' requires backend 'openai'")
        if fmt in ("chatgpt", "responses") and dep != "direct":
            raise ValueError(f"backend {fmt!r} supports deployment 'direct' only")
        if fmt == "anthropic":
            data.setdefault("server_compaction", dep == "direct" and "base_url" not in data)
        if not data.get("base_url"):
            default = _default_base_url(fmt, dep) if isinstance(fmt, str) else None
            if default is None:
                what = f"backend {fmt!r}" if fmt == "responses" else f"deployment {dep!r}"
                raise ValueError(f"base_url is required for {what}")
            data["base_url"] = default
        if not data.get("auth_style") and isinstance(fmt, str):
            data["auth_style"] = _default_auth_style(fmt, dep)
        extra_query = data.get("extra_query", {})
        if (
            dep == "azure"
            and validation.is_input_dict(extra_query)
            and "api-version" not in extra_query
        ):
            raise ValueError("deployment 'azure' requires extra_query['api-version']")
        return data

    @pydantic.field_validator("base_url")
    @classmethod
    def _check_base_url(cls, v: str) -> str:
        """Validate a configured `base_url`.

        Args:
            v: The URL, or "" before `_fill_defaults` ran.

        Returns:
            The URL unchanged.

        Raises:
            ValueError: The URL fails `sandbox_config.validate_base_url`.
        """
        if v:
            sandbox_config.validate_base_url(v)
        return v

    @pydantic.field_validator("extra_body")
    @classmethod
    def _check_extra_body_json_shaped(cls, v: dict[str, Any]) -> dict[str, Any]:
        """Refuse an `extra_body` value JSON cannot carry, at load instead of mid-request.

        Args:
            v: The table.

        Returns:
            The table unchanged.

        Raises:
            pydantic.ValidationError: A value is non-finite or has a non-JSON type, such as a
                TOML date or time.
        """
        validation.refuse_at_keys(cls.__name__, _unjsonable(v, ()))
        return v

    @pydantic.field_validator("extra_body")
    @classmethod
    def _refuse_owned_keys(cls, v: dict[str, Any], info: pydantic.ValidationInfo) -> dict[str, Any]:
        """Refuse a request key agent6 writes for the call to work, which `extra_body` cannot set.

        Args:
            v: The table.
            info: The entry's fields validated so far, `backend` first.

        Returns:
            The table unchanged.

        Raises:
            pydantic.ValidationError: The table names a key agent6 owns on this backend.
        """
        owned = kinds.EXTRA_BODY_OWNED.get(str(info.data.get("backend", "")), frozenset())
        why = "agent6 controls {} on this backend; remove it from extra_body"
        validation.refuse_at_keys(
            cls.__name__, (((key,), v[key], why.format(key)) for key in sorted(owned & v.keys()))
        )
        return v

    @pydantic.model_validator(mode="after")
    def _none_auth_takes_no_credential(self) -> _ProviderBase:
        """Refuse a credential source beside `auth_style = "none"`, which sends no header.

        Returns:
            The model unchanged.

        Raises:
            pydantic.ValidationError: `api_key_env` or `token_command` is set with
                `auth_style = "none"`, refused at the key that would never be used.
        """
        if self.auth_style == "none" and (self.api_key_env or self.token_command):
            named = "api_key_env" if self.api_key_env else "token_command"
            validation.refuse_at(
                self,
                f"auth_style = 'none' sends no auth header, so {named} would never"
                " be used; drop one or the other",
                named,
            )
        return self

    @pydantic.field_validator("extra_headers")
    @classmethod
    def _headers_are_sendable(
        cls, v: dict[str, str | header_config.HeaderTemplate]
    ) -> dict[str, str | header_config.HeaderTemplate]:
        """Refuse a header the transport owns, an invalid name, a duplicate or an unsendable value.

        Args:
            v: The configured headers.

        Returns:
            The headers unchanged.

        Raises:
            pydantic.ValidationError: Each header `extra_headers_refusals` names, at its key.
        """
        validation.refuse_at_keys(cls.__name__, header_config.extra_headers_refusals(v))
        return v

    @pydantic.model_validator(mode="after")
    def _oauth_is_the_one_credential_source(self) -> _ProviderBase:
        """Refuse credentials or header targets that conflict with the `oauth` setting.

        Returns:
            The model unchanged.

        Raises:
            ValueError: A template targets `oauth` or `exchange` without an `oauth` setting,
                or `oauth` is set with a `base_url` the grant cannot ride or an `auth_style`
                other than `bearer`.
            pydantic.ValidationError: `api_key_env` or `token_command` beside `oauth`, refused
                at that key.
        """
        if self.oauth is None:
            for name, value in self.extra_headers.items():
                if isinstance(value, header_config.HeaderTemplate):
                    for target in value.targets:
                        if target in ("exchange", "oauth"):
                            raise ValueError(
                                f"extra_headers.{name} targets {target!r}, but the entry has"
                                " no oauth setting"
                            )
            return self
        if refusal := oauth_config.credential_url_refusal(self.base_url, field="base_url"):
            raise ValueError(f"with oauth set, the grant rides every request: {refusal}")
        if self.api_key_env or self.token_command:
            named = "api_key_env" if self.api_key_env else "token_command"
            validation.refuse_at(
                self,
                f"oauth signs in at its issuer and stores the grant, so {named} would never"
                " be used; drop one or the other",
                named,
            )
        if self.auth_style != "bearer":
            raise ValueError(
                "oauth sends its grant as a bearer header (`Authorization: Bearer`); auth_style"
                f" {self.auth_style!r} is not honoured, drop it"
            )
        return self

    @pydantic.model_validator(mode="after")
    def _web_search_needs_a_hosting_endpoint(self) -> _ProviderBase:
        if self.web_search and (refusal := web_search_refusal(self)):
            validation.refuse_at(self, refusal, "web_search")
        return self


def is_anthropic_direct(base_url: str, deployment: str) -> bool:
    """Return whether requests go to api.anthropic.com itself."""
    return deployment == "direct" and parse.urlsplit(base_url).hostname == "api.anthropic.com"


def is_openai_direct(base_url: str, deployment: str) -> bool:
    """Return whether requests go to api.openai.com itself, whose parameters differ."""
    return deployment == "direct" and parse.urlsplit(base_url).hostname == "api.openai.com"


_BEDROCK_HOST = re.compile(r"bedrock-runtime\.[^.]+\.amazonaws\.com")  # one per region


def genai_provider_name(name: str, *, backend: str, base_url: str, deployment: str) -> str:
    """Return the `gen_ai.provider.name` of a provider entry, which telemetry exports.

    Args:
        name: The entry's configured name.
        backend: The entry's `backend`.
        base_url: The entry's `base_url`, or "" for a backend without one.
        deployment: The entry's `deployment`, which outranks the host of `base_url`.

    Returns:
        The value OpenTelemetry's GenAI conventions give the vendor, else the configured name.
    """
    if deployment == "azure":
        return "azure.ai.openai"
    if deployment == "vertex":
        return "gcp.vertex_ai"
    if backend == "claude_code" or is_anthropic_direct(base_url, deployment):
        return "anthropic"
    if backend == "chatgpt" or is_openai_direct(base_url, deployment):
        return "openai"
    host = parse.urlsplit(base_url).hostname or ""
    return "aws.bedrock" if _BEDROCK_HOST.fullmatch(host) else name


# OpenRouter's public model list: the rates of every vendor it routes, readable without a key.
DEFAULT_PRICE_LIST = "https://openrouter.ai/api/v1/models"


class PricedProviderEntry(_ProviderBase):
    """An API whose own listing or a fallback price list can price its calls."""

    price_list_fallback: str = pydantic.Field(
        default="",
        description=(
            "Public model list in OpenRouter's format; supplies rates for models the provider's "
            "list does not price; supplies the context window for the context line and helper "
            "limit if neither the provider's list nor agent6's table gives one; empty: none; "
            "default: OpenRouter's list on direct Anthropic and OpenAI endpoints"
        ),
    )

    @pydantic.field_validator("price_list_fallback")
    @classmethod
    def _check_price_list(cls, v: str) -> str:
        """Require an empty string or a listing address that ends in `/models`.

        Args:
            v: The address.

        Returns:
            The address unchanged.

        Raises:
            ValueError: The address fails `sandbox_config.validate_base_url` or names no
                `/models` listing.
        """
        if v:
            sandbox_config.validate_base_url(v, "price_list_fallback")
            if not v.endswith("/models"):
                raise ValueError("price_list_fallback must end in /models, or be empty")
        return v

    @property
    def direct_vendor(self) -> str:
        """The vendor of a direct API endpoint, or an empty string for a gateway."""
        if self.backend != "anthropic":
            return "openai" if is_openai_direct(self.base_url, self.deployment) else ""
        return "anthropic" if is_anthropic_direct(self.base_url, self.deployment) else ""

    @pydantic.model_validator(mode="after")
    def _default_price_list(self) -> PricedProviderEntry:
        if "price_list_fallback" not in self.model_fields_set and self.direct_vendor:
            object.__setattr__(self, "price_list_fallback", DEFAULT_PRICE_LIST)
        return self


class AnthropicProviderEntry(PricedProviderEntry):
    """The Anthropic Messages wire format.

    `direct` dials api.anthropic.com; `vertex` is Claude on Vertex (the model id in the URL,
    `anthropic_version` in the body, a Google OAuth bearer via `token_command`).
    """

    # The narrowing override is sound: the model is frozen, so nothing writes the wider type.
    backend: Literal["anthropic"] = (  # pyrefly: ignore[bad-override-mutable-attribute]
        pydantic.Field(
            json_schema_extra={"choice_meanings": _BACKEND_MEANINGS},
            description=_BACKEND_DESCRIPTION,
        )
    )
    idle_compact_s: IdleCompactSeconds = 240
    prompt_caching: bool = pydantic.Field(
        default=True,
        description=(
            'prompt caching for `backend = "anthropic"` only; system prompt, tools and '
            "growing conversation re-read at 0.1x the input price"
        ),
    )
    server_compaction: bool = pydantic.Field(
        default=True,
        description=(
            "`true`: on a supported model, the endpoint clears old tool results and writes the "
            "summary; `false` or another model: agent6 compacts; default: `true` on a direct "
            "deployment without `base_url`"
        ),
    )


class _TieredProviderEntry(PricedProviderEntry):
    """An OpenAI wire that carries a service tier."""

    service_tier: kinds.ServiceTier | None = pydantic.Field(
        default=None,
        description=(
            "Processing tier for Chat Completions and Responses; unset: `default` for direct "
            "calls to `api.openai.com`, no tier sent elsewhere"
        ),
        json_schema_extra={
            "choice_meanings": {
                "default": "Use standard processing",
                "priority": "Request priority processing",
                "flex": "Request flex processing",
                "auto": "Let the OpenAI project's setting decide",
            }
        },
    )

    @pydantic.field_validator("service_tier", mode="before")
    @classmethod
    def _refuse_renamed_tier(cls, value: object) -> object:
        """Refuse agent6's earlier word for a tier, naming the API's.

        Args:
            value: The raw setting.

        Returns:
            The value unchanged.

        Raises:
            ValueError: The value is `standard` or `fast`.
        """
        if value in ("standard", "fast"):
            new = "default" if value == "standard" else "priority"
            raise ValueError(f'renamed value "{value}"; use "{new}"')
        return value

    @pydantic.field_validator("extra_body")
    @classmethod
    def _tier_has_one_key(cls, v: dict[str, Any]) -> dict[str, Any]:
        """Refuse a tier in `extra_body`, which would bypass the `service_tier` key.

        Args:
            v: The table.

        Returns:
            The table unchanged.

        Raises:
            pydantic.ValidationError: The table holds `service_tier`.
        """
        if "service_tier" in v:
            why = "set this entry's service_tier, not extra_body.service_tier"
            validation.refuse_at_keys(cls.__name__, [(("service_tier",), v["service_tier"], why)])
        return v

    @pydantic.model_validator(mode="after")
    def _default_tier(self) -> _TieredProviderEntry:
        if self.service_tier is None and self.direct_vendor == "openai":
            object.__setattr__(self, "service_tier", "default")
        return self


class OpenAIProviderEntry(_TieredProviderEntry):
    """The OpenAI Chat Completions wire format.

    `direct` serves OpenAI, OpenRouter, Ollama, vLLM, LM Studio, llama.cpp and Gemini's
    OpenAI endpoint; `vertex` is Gemini's Vertex OpenAPI endpoint; `azure` is Azure OpenAI
    (the deployment name in the URL, the api-version query, the `api-key` header).
    """

    backend: Literal["openai"] = (  # pyrefly: ignore[bad-override-mutable-attribute]
        pydantic.Field(
            json_schema_extra={"choice_meanings": _BACKEND_MEANINGS},
            description=_BACKEND_DESCRIPTION,
        )
    )


class ChatGPTProviderEntry(_ProviderBase):
    """The ChatGPT-subscription Codex backend.

    The Responses wire format, authorized by the OAuth tokens `agent6 connect <name>` stores
    in `secrets.toml`; usage draws on the account's plan limits. The provider dials only
    `base_url` and OpenAI's fixed OAuth authority (the issuer and client id are constants).
    """

    backend: Literal["chatgpt"] = (  # pyrefly: ignore[bad-override-mutable-attribute]
        pydantic.Field(
            json_schema_extra={"choice_meanings": _BACKEND_MEANINGS},
            description=_BACKEND_DESCRIPTION,
        )
    )

    @pydantic.field_validator("base_url")
    @classmethod
    def _chatgpt_base_url_is_https(cls, v: str) -> str:
        """Refuse a cleartext URL off loopback: the bearer and account id ride every request.

        Args:
            v: The URL.

        Returns:
            The URL unchanged.

        Raises:
            ValueError: The URL is plain http to a host other than loopback.
        """
        if sandbox_config.is_cleartext_url(v) and not sandbox_config.is_loopback_url(v):
            raise ValueError(
                "a chatgpt base_url must use https (plain http is allowed only"
                " for a loopback test endpoint)"
            )
        return v

    @pydantic.field_validator("extra_headers")
    @classmethod
    def _reserved_headers_stay_structural(
        cls, v: dict[str, str | header_config.HeaderTemplate]
    ) -> dict[str, str | header_config.HeaderTemplate]:
        """Refuse an override of the auth headers, which would re-route or mislabel every call.

        Args:
            v: The extra headers.

        Returns:
            The headers unchanged.

        Raises:
            pydantic.ValidationError: Each header naming chatgpt-account-id, originator or
                session-id in any case, or failing the shared `extra_headers_refusals`, at its key.
        """
        reserved = frozenset({"chatgpt-account-id", "originator", "session-id"})
        refusals = header_config.extra_headers_refusals(v, reserved=reserved)
        validation.refuse_at_keys(cls.__name__, refusals)
        return v

    @pydantic.model_validator(mode="after")
    def _oauth_takes_no_key_source(self) -> ChatGPTProviderEntry:
        """Refuse a key source or a non-bearer auth style beside the stored OAuth tokens.

        Returns:
            The model unchanged.

        Raises:
            pydantic.ValidationError: An `oauth` table, `api_key_env`, `token_command`, or an
                `auth_style` other than `bearer`, refused at that key.
        """
        if self.oauth is not None:
            validation.refuse_at(
                self,
                "backend 'chatgpt' signs in at its fixed issuer; a custom oauth table"
                " belongs on an openai, anthropic or responses entry",
                "oauth",
            )
        if self.api_key_env or self.token_command:
            named = "api_key_env" if self.api_key_env else "token_command"
            validation.refuse_at(
                self,
                f"backend 'chatgpt' authenticates with the OAuth tokens"
                f" `agent6 connect <name>` stores, so {named} would never be used;"
                " drop it",
                named,
            )
        if self.auth_style != "bearer":
            validation.refuse_at(
                self,
                "backend 'chatgpt' always sends its OAuth token as"
                f" `Authorization: Bearer`; auth_style {self.auth_style!r} is not honoured,"
                " drop it",
                "auth_style",
            )
        return self


class ResponsesProviderEntry(_TieredProviderEntry):
    """The Responses API on a configured endpoint.

    `/responses` is appended to `base_url`, which has no vendor default; `direct` is the only
    deployment. A key, a `token_command` or a configured `oauth` issuer authenticates it, and
    its usage meters tokens like any keyed endpoint.
    """

    idle_compact_s: IdleCompactSeconds = 240
    backend: Literal["responses"] = (  # pyrefly: ignore[bad-override-mutable-attribute]
        pydantic.Field(
            json_schema_extra={"choice_meanings": _BACKEND_MEANINGS},
            description=_BACKEND_DESCRIPTION,
        )
    )


class ClaudeCodeProviderEntry(pydantic.BaseModel):
    """The operator's installed Claude Code binary.

    It dials no endpoint and holds no credential, so the transport and auth fields do not
    exist on it and `extra="forbid"` refuses each by name; usage draws on the binary's own
    Claude login.
    """

    model_config = validation.MODEL_CONFIG

    backend: Literal["claude_code"] = pydantic.Field(
        json_schema_extra={"choice_meanings": _BACKEND_MEANINGS}, description=_BACKEND_DESCRIPTION
    )
    binary: str = pydantic.Field(
        default="claude",
        min_length=1,
        description=(
            'executable for `backend = "claude_code"` only; a name on PATH or an absolute path'
        ),
    )
    stream_first_token_timeout_s: StreamFirstTokenSeconds = _STREAM_LIMITS.first_token_timeout_s
    stream_idle_timeout_s: StreamIdleSeconds = _STREAM_LIMITS.idle_timeout_s
    stream_block_idle_timeout_s: StreamBlockIdleSeconds = _STREAM_LIMITS.block_idle_timeout_s
    web_search: bool = pydantic.Field(default=False, description=_WEB_SEARCH_DESCRIPTION)

    @pydantic.model_validator(mode="after")
    def _web_search_needs_a_hosting_endpoint(self) -> ClaudeCodeProviderEntry:
        if self.web_search and (refusal := web_search_refusal(self)):
            validation.refuse_at(self, refusal, "web_search")
        return self


ProviderEntry = Annotated[
    AnthropicProviderEntry
    | OpenAIProviderEntry
    | ChatGPTProviderEntry
    | ResponsesProviderEntry
    | ClaudeCodeProviderEntry,
    pydantic.Discriminator("backend"),
]


def web_search_refusal(entry: _ProviderBase | ClaudeCodeProviderEntry) -> str:
    """Return why the entry cannot offer its provider's hosted web search, or "".

    Args:
        entry: A provider entry.

    Returns:
        The refusal for `web_search = true`, naming the key and how to change it.
    """
    if entry.backend not in WEB_SEARCH_BACKENDS:
        return (
            f"web_search = true: backend {entry.backend!r} has no hosted web search; set"
            f" web_search = false, or use backend {_WEB_SEARCH_BACKEND_NAMES}"
        )
    if isinstance(entry, PricedProviderEntry) and not entry.direct_vendor:
        return (
            "web_search = true: only the vendor's own address hosts the search"
            " (api.anthropic.com for anthropic, api.openai.com for responses) and this entry"
            f" dials {parse.urlsplit(entry.base_url).hostname}; set web_search = false"
        )
    return ""


def plan_metered(entry: object) -> bool:
    """Return whether calls through the entry draw on a subscription plan.

    Args:
        entry: A provider entry.

    Returns:
        True for the plan-metered formats, whose calls count plan percent at an authoritative
        $0 and are never priced per token.
    """
    return isinstance(entry, (ChatGPTProviderEntry, ClaudeCodeProviderEntry))

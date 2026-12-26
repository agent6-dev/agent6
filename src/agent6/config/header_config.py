# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""The `[providers.<name>].extra_headers` grammar: literal headers and request-fact templates.

A literal string rides every API request. A template table names the request classes it
reaches and renders from a fixed fact vocabulary; nothing in it reads the environment, a
file, a secret or the prompt. Every rule here is checked at config load, before any
request exists.
"""

from __future__ import annotations

import dataclasses
import re
import string
from collections.abc import Iterator, Mapping
from typing import Literal

import pydantic

from agent6.config import validation

HeaderTarget = Literal["exchange", "inference", "models", "oauth", "usage"]
BooleanFact = Literal["has_images", "has_tool_results", "is_first_turn", "is_subagent"]

# The facts every request class has.
FACTS_EVERYWHERE: frozenset[str] = frozenset({"agent6_version", "request_id"})
# The facts a model call adds; a listing or a credential request has none of them.
FACTS_INFERENCE: frozenset[str] = frozenset(
    {
        "conversation_id",
        "has_images",
        "has_tool_results",
        "initiator",
        "is_first_turn",
        "is_subagent",
        "model",
    }
)
# The request classes a literal string reaches; a credential request takes templates only.
API_TARGETS: frozenset[str] = frozenset({"inference", "models", "usage"})
# Headers the transport owns: the credential, the framing, the adapter's content negotiation.
PROTECTED_HEADERS: frozenset[str] = frozenset(
    {
        "accept",
        "api-key",
        "authorization",
        "connection",
        "content-length",
        "content-type",
        "cookie",
        "host",
        "proxy-authorization",
        "transfer-encoding",
        "x-api-key",
    }
)
_TOKEN = re.compile(r"[!#$%&'*+.^_`|~0-9A-Za-z-]+")
_FACT_NAME = re.compile(r"[a-z][a-z0-9_]*")
# A header value agent6 sends: visible ASCII and space; a control byte or a newline refuses.
VALUE_OK = re.compile(r"[\x20-\x7e]*")


@dataclasses.dataclass(frozen=True, slots=True)
class Segment:
    """One piece of a parsed template.

    Attributes:
        kind: `text` for literal text, `fact` for a placeholder.
        value: The text, or the fact's name.
    """

    kind: Literal["fact", "text"]
    value: str


def parse_template(template: str) -> tuple[Segment, ...]:
    """Split a template into literal text and fact names.

    `{name}` is a fact; `{{` and `}}` are literal braces. An empty format specification
    (`{name:}`) reads as `{name}`.

    Args:
        template: The template text.

    Returns:
        The segments in order.

    Raises:
        ValueError: An unbalanced brace, or anything inside the braces but a plain name (an
            attribute, an index, a format specification, a conversion, an expression).
    """
    try:
        fields = list(string.Formatter().parse(template))
    except ValueError as exc:
        raise ValueError(f"template {template!r} does not parse: {exc}") from exc
    out: list[Segment] = []
    text = ""
    for literal, name, spec, conversion in fields:
        text += literal
        if name is None:
            continue
        if spec or conversion or not _FACT_NAME.fullmatch(name):
            raise ValueError(
                f"template {template!r}: a placeholder holds a fact name and nothing"
                " else (no attribute, index, format or expression)"
            )
        if text:
            out.append(Segment("text", text))
            text = ""
        out.append(Segment("fact", name))
    if text:
        out.append(Segment("text", text))
    return tuple(out)


class HeaderTemplate(pydantic.BaseModel):
    """A header rendered from request facts, for the request classes it names."""

    model_config = validation.MODEL_CONFIG

    template: str = pydantic.Field(
        description=(
            "Header text with `{fact}` placeholders, `{{` and `}}` for literal braces; facts: "
            "`request_id` (fresh per HTTP attempt), `agent6_version`, and on a model call `model`, "
            "`conversation_id` (an opaque id per actor and provider or per review panel and "
            "reviewer, kept across a resume), `initiator` (`user` or `agent`), `is_first_turn`, "
            "`is_subagent`, `has_tool_results`, `has_images`"
        ),
    )
    targets: tuple[HeaderTarget, ...] = pydantic.Field(
        json_schema_extra={
            "choice_meanings": {
                "exchange": "Configured second token exchange",
                "inference": "Model inference requests",
                "models": "Model catalog listing requests",
                "oauth": "Device, token and revocation requests",
                "usage": "Subscription plan usage requests",
            }
        },
        default=("inference",),
        min_length=1,
        strict=False,  # the list-to-tuple conversion, as `validation.StrTuple`
        description=(
            "Request classes the header reaches; OAuth and exchange targets require an `oauth` "
            "setting on the entry"
        ),
    )
    when: BooleanFact | None = pydantic.Field(
        json_schema_extra={
            "choice_meanings": {
                "has_images": "Request includes image content",
                "has_tool_results": "Request includes tool results",
                "is_first_turn": "Request starts the first turn",
                "is_subagent": "Request comes from a subagent",
            }
        },
        default=None,
        description="a Boolean fact; the header is sent only while it is true (model calls only)",
    )

    @pydantic.model_validator(mode="after")
    def _facts_exist_for_every_target(self) -> HeaderTemplate:
        """Refuse a template its targets cannot render.

        Returns:
            The model unchanged.

        Raises:
            ValueError: A malformed template, an unknown fact, a model-call fact on a
                credential or listing target, a `when` off the inference target, or a
                repeated target.
        """
        segments = parse_template(self.template)
        if any(s.kind == "text" and not VALUE_OK.fullmatch(s.value) for s in segments):
            raise ValueError("template text holds a control character, newline or non-ASCII byte")
        facts = frozenset(s.value for s in segments if s.kind == "fact")
        if "session_id" in facts:
            raise ValueError("template fact {session_id} is not supported; use {conversation_id}")
        unknown = sorted(facts - FACTS_EVERYWHERE - FACTS_INFERENCE)
        if unknown:
            raise ValueError(f"template names no such fact: {', '.join(unknown)}")
        if len(set(self.targets)) != len(self.targets):
            raise ValueError("targets repeats a request class")
        outside = sorted(t for t in self.targets if t != "inference")
        call_facts = sorted(facts & FACTS_INFERENCE)
        if outside and call_facts:
            raise ValueError(
                f"{', '.join(call_facts)}: a model-call fact; a template reaching"
                f" {', '.join(outside)} may use {', '.join(sorted(FACTS_EVERYWHERE))} only"
            )
        if self.when is not None and outside:
            raise ValueError("`when` gates on a model-call fact, so targets must be inference only")
        return self

    def facts(self) -> frozenset[str]:
        """Return the fact names the template renders.

        Returns:
            The names.

        Raises:
            ValueError: The template does not parse.
        """
        return frozenset(seg.value for seg in parse_template(self.template) if seg.kind == "fact")


def extra_headers_refusals(
    headers: Mapping[str, str | HeaderTemplate], *, reserved: frozenset[str] = frozenset()
) -> Iterator[validation.Refusal]:
    """Yield each header the map cannot send, at its own key.

    Args:
        headers: The configured map.
        reserved: Headers the entry's profile owns beyond `PROTECTED_HEADERS`.

    Yields:
        The refusal: an invalid name, a protected or reserved header, the later spelling of
        a header named twice, or a literal value that cannot ride a header.
    """
    seen: dict[str, str] = {}
    for name, value in headers.items():
        low = name.lower()
        if not _TOKEN.fullmatch(name):
            yield (name,), value, f"extra_headers: {name!r} is not a valid header name"
        elif low in PROTECTED_HEADERS or low in reserved:
            why = f"extra_headers may not set {name}: the transport owns that header"
            yield (name,), value, why
        elif low in seen:
            why = f"extra_headers names {seen[low]!r} and {name!r}, the same header twice"
            yield (name,), value, why
        else:
            seen[low] = name
            if isinstance(value, str) and not VALUE_OK.fullmatch(value):
                why = (
                    f"extra_headers.{name}: the value holds a control character, newline or"
                    " non-ASCII byte"
                )
                yield (name,), value, why

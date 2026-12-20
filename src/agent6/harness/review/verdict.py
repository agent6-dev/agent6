# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""Prepare review messages and parse bound child completions."""

from __future__ import annotations

import dataclasses
from typing import Any

import pydantic

from agent6 import llm_json, review_records
from agent6.harness.review import panel as review_panel
from agent6.sessions import completion
from agent6.vcs.git import files as git_files


def build_user_message(ctx: review_panel.ReviewContext) -> str:
    """Return the task, verify result, prior findings and diff for one reviewer."""
    parts: list[str] = [f"TASK:\n{ctx.task.strip()[:4000]}"]
    parts.append(review_panel.rules_message(ctx.rules))
    if ctx.verification is None:
        parts.append("VERIFY: not run.")
    else:
        status = ctx.verification.upper()
        out = ctx.verify_output.strip()[-2000:]
        parts.append(f"VERIFY: {status}\n{out}" if out else f"VERIFY: {status}")
    if ctx.prior_findings:
        already = "; ".join(
            f"{f.location} [{f.category}] {f.title}" for f in ctx.prior_findings[:20]
        )
        parts.append(f"ALREADY RAISED: {already}")
    parts.append(f"DIFF:\n{ctx.diff}")
    return "\n\n".join(parts)


def coerce_findings(raw: object) -> tuple[review_records.Finding, ...]:
    """Return bounded findings, preserving line breaks in suggested patches."""
    out: list[review_records.Finding] = []
    for item in pydantic.TypeAdapter(list[dict[str, Any]]).validate_python(raw, strict=True):
        category = item.get("category")
        if isinstance(category, str):
            category = category.strip()[: review_records.CATEGORY_CHARS]
        suggestion = item.get("suggestion")
        if isinstance(suggestion, str):
            suggestion = suggestion[: review_records.SUGGESTION_CHARS] or None
        severity = str(item.get("severity", "warn"))
        if severity not in ("block", "warn", "nit"):
            severity = "warn"
        location = item.get("location")
        if isinstance(location, dict) and isinstance(location.get("path"), str):
            # A reviewer may cite the path as the diff prints it, in git's quoting; a name that
            # merely starts and ends with a quote holds no escape and stays as cited.
            cited = location["path"]
            if "\\" in cited:
                location = {**location, "path": git_files.unquote_git_path(cited)}
        out.append(
            review_records.Finding.model_validate(
                {
                    "category": category,
                    "suggestion": suggestion,
                    "severity": severity,
                    "location": location,
                    "title": " ".join(str(item.get("title", "")).split())[:200],
                    "detail": " ".join(str(item.get("detail", "")).split())[:1000],
                }
            )
        )
    return tuple(out)


def completion_error(record: completion.CompletionRecord, *, limit_error: str) -> str | None:
    """Return why a reviewer or judge did not finish an answer.

    Args:
        record: The child's completion record.
        limit_error: The diagnostic for a reply cut off at the turn limit.

    Returns:
        None only for an answer without tool calls.
    """
    if record.stop_reason == "answered" and not record.asked_for_tools:
        return None
    if record.stop_reason in ("answered", "max_turns"):
        return limit_error
    return "; ".join(record.diagnostics) or record.text or record.stop_reason or "failed"


def no_verdict_error(resp: completion.CompletionRecord) -> str:
    """Return why a reviewer produced no verdict JSON: the output cap, no content, or junk.

    Args:
        resp: The reviewer's response.

    Returns:
        The error text for the abstaining verdict.
    """
    if resp.response_stop_reason.strip().lower() in ("length", "max_tokens"):
        detail = (
            "before emitting any content (likely all reasoning)"
            if not resp.text.strip()
            else "mid-answer, before the verdict JSON completed"
        )
        return (
            f"output hit the cap {detail}"
            f" (stop_reason={resp.response_stop_reason},"
            f" {resp.response_output_tokens} output tokens);"
            " raise max_tokens or use a model with more output headroom"
        )
    if not resp.text.strip():
        # The reasoning produced tells a starved reasoner from an upstream error.
        thought = resp.reasoning_chars
        channel = f", {thought:,} chars of it in the reasoning channel" if thought else ""
        return (
            f"the reviewer returned no content (stop_reason={resp.response_stop_reason},"
            f" {resp.response_output_tokens} output tokens{channel})"
        )
    return "unparseable reviewer output"


def verdict_from_obj(
    obj: dict[str, Any], reviewer_index: int, focus: str, model_route: str
) -> review_records.ReviewVerdict:
    """Return the parsed verdict, or an abstention for an invalid reply."""
    raw = obj.get("findings")
    if not isinstance(raw, list):
        return review_records.ReviewVerdict(
            reviewer_index,
            focus,
            model_route,
            (),
            error="invalid reviewer findings: expected an array",
        )
    try:
        reply = review_records.ReviewerReply(
            findings=coerce_findings(raw),
            summary=str(obj.get("summary", "")).strip()[:300],
        )
    except pydantic.ValidationError as exc:
        return review_records.ReviewVerdict(
            reviewer_index=reviewer_index,
            focus=focus,
            model_route=model_route,
            findings=(),
            error=f"invalid reviewer findings: {exc}",
        )
    return review_records.ReviewVerdict(
        reviewer_index=reviewer_index,
        focus=focus,
        model_route=model_route,
        findings=reply.findings,
        summary=reply.summary,
    )


def verdict_from_completion(
    record: completion.CompletionRecord | None,
    *,
    binding: review_records.ReviewBinding,
    session_id: str,
    focus: str,
    model_route: str,
    max_turns: int,
    error: str | None = None,
) -> review_records.ReviewVerdict:
    """Validate provenance before parsing any model text.

    Args:
        record: The imported bounded-conversation artifact, never a worker answer.
        binding: The parent's panel, reviewer and target binding.
        session_id: The child assigned by the parent dispatcher.
        focus: The parent's reviewer focus.
        model_route: The parent's resolved route.
        max_turns: The request's turn limit.
        error: A dispatch, timeout or artifact-read failure.

    Returns:
        A verdict or an abstention carrying the actual failure diagnostic.
    """
    if error is None:
        if record is None:
            error = "missing completion artifact"
        elif record.review_binding != binding or record.session_id != session_id:
            error = (
                "completion binding does not match the parent panel, reviewer, target or session"
            )
        else:
            unit = "turn" if max_turns == 1 else "turns"
            error = completion_error(record, limit_error=f"no verdict within {max_turns} {unit}")
    if error is None:
        assert record is not None
        obj = llm_json.extract_json(record.text, prefer=("findings",))
        if obj is not None:
            return dataclasses.replace(
                verdict_from_obj(obj, binding.reviewer_index, focus, model_route),
                session_id=session_id,
            )
        error = no_verdict_error(record)
    return review_records.ReviewVerdict(
        binding.reviewer_index, focus, model_route, (), error=error, session_id=session_id
    )

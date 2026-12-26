"""Inspect findings and submit operator actions through the shared application path."""

from __future__ import annotations

import argparse
import json
import pathlib
import uuid
from typing import Literal

import pydantic

from agent6 import errors, review_records
from agent6.app.review import actions as review_actions
from agent6.sessions import id
from agent6.ui import spawn
from agent6.ui.cli import common, completers
from agent6.viewmodel import review


def add_action_options(parser: argparse.ArgumentParser) -> None:
    """Add retry identity and optimistic concurrency options to an action parser."""
    parser.add_argument("--request-id", default="", help="Retry this action ID. Default: a new ID.")
    parser.add_argument(
        "--expected-version",
        type=int,
        default=None,
        help="Refuse a different review version. Default: the current version.",
    )


def add_parsers(sub: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    """Add findings, resolve and reopen under sessions."""
    findings = common._sub(
        sub, "findings", help="List open review findings and the review version."
    )
    common._add_session_id(findings, completers._complete_session_ids)
    findings.add_argument("--all", action="store_true", help="Include resolved findings.")
    findings.add_argument("--json", action="store_true", help="Print structured review evidence.")
    for verb in ("resolve", "reopen"):
        parser = common._sub(
            sub, verb, help=f"{verb.capitalize()} a finding with an operator reason."
        )
        session = parser.add_argument("session_id", help=common.SESSION_ID)
        common.bind_completer(session, completers._complete_session_ids)
        finding = parser.add_argument("finding_id", help="The finding ID from sessions findings.")
        common.bind_completer(finding, completers.complete_finding_ids)
        parser.add_argument(
            "--reason", required=True, help="A nonblank reason, at most 2,000 characters."
        )
        if verb == "resolve":
            parser.add_argument(
                "--as",
                dest="disposition",
                required=True,
                choices=(
                    "duplicate",
                    "false_positive",
                    "fixed",
                    "intentional",
                    "pre_existing",
                    "wont_fix",
                ),
            )
            duplicate = parser.add_argument(
                "--duplicate-of", default=None, help="Another finding in this session."
            )
            common.bind_completer(duplicate, completers.complete_finding_ids)
        add_action_options(parser)


def cmd_findings(session_id: str, *, all_findings: bool, as_json: bool) -> int:
    """Print the shared review evidence, with resolved findings only when requested.

    Args:
        session_id: The session selector.
        all_findings: Whether to include resolved findings.
        as_json: Whether to print JSON instead of plain text.

    Returns:
        Zero on success, 2 when the session or review evidence is unreadable.
    """
    saved = common.resolve_target(session_id)
    if saved is None:
        return 2
    try:
        view = review_actions.read_review(saved.session_dir)
    except review_actions.ReviewActionError as exc:
        common.error(str(exc))
        return 2
    payload = review.as_dict(view)
    listed = {f.finding_id for f in view.listed_findings if all_findings or f.status == "open"}
    payload["findings"] = [f for f in payload["findings"] if f["finding_id"] in listed]
    if as_json:
        # Panels retain observations of resolved findings; the listing includes only its rows.
        payload.pop("panels")
        print(json.dumps(payload, ensure_ascii=False))
        return 0
    if view.version == 0:
        print(f"no review panel ran in session {saved.session_id}")
        return 0
    print(f"review version {view.version}")
    if not payload["findings"] and not view.legacy_notice:
        if view.completion == "skipped":
            print(view.summary)
        print("no findings" if all_findings else "no open findings")
    for finding in view.listed_findings:
        if all_findings or finding.status == "open":
            brief = review_actions.finding_brief(finding)
            print(f"{brief.id}  {brief.status}  {brief.severity}  {brief.location}: {brief.title}")
            suggestion = f"\n  Suggestion: {brief.suggestion}" if brief.suggestion else ""
            print(f"  {brief.detail}{suggestion}")
            if brief.pre_existing:
                print(f"  Pre-existing line: {brief.pre_existing}")
                print(f"  Blame: {', '.join(finding.line_origin.commits)}")
            if brief.resolution:
                print(f"  {brief.resolution}")
            if brief.fix_state:
                print(f"  Fix: {brief.fix_state}")
    if view.legacy_notice:
        print(view.legacy_notice)
    return 0


# The flag that sets each field of a finding action; the reason has words of its own.
_FLAGS = {
    "disposition": "--as",
    "duplicate_of": "--duplicate-of",
    "expected_version": "--expected-version",
    "request_id": "--request-id",
}


def _flag_error(exc: pydantic.ValidationError) -> str:
    """Return why a finding action is refused, on one line, each fault by the flag to change."""
    parts: list[str] = []
    for issue in exc.errors():
        field = ".".join(str(part) for part in issue["loc"])
        if field == "reason":
            parts.append("--reason must have 1 to 2,000 characters")
        elif not field and exc.title == review_records.FindingResolution.__name__:
            # The resolution's one rule over two flags.
            parts.append("--as duplicate needs --duplicate-of FINDING_ID")
        else:
            words = errors.issue_words(issue)
            parts.append(f"{_FLAGS.get(field, field)}: {words}" if field else words)
    return "; ".join(parts)


def cmd_fix(
    session_id: str,
    finding_ids: tuple[str, ...],
    *,
    all_open: bool = False,
    resume: bool = False,
    request_id: str = "",
    config_paths: tuple[pathlib.Path, ...] = (),
) -> int:
    """Submit one Fix steer for the named findings, or for every open one that has none queued.

    Args:
        session_id: The session selector.
        finding_ids: The findings to fix, in order.
        all_open: Fix every open finding without a queued Fix instead of naming them.
        resume: Whether the operator confirmed resuming to fix.
        request_id: The retry identity, or "" to generate one.
        config_paths: The config overlays for a detached resume, in order.

    Returns:
        Zero for a recorded or queued action, 2 for a refusal or a failed delivery.
    """
    try:
        saved = common.resolve_session_layout(pathlib.Path.cwd(), session_id)
        view = review_actions.read_review(saved.session_dir)
        if all_open:
            finding_ids = review_actions.fixable_findings(saved.session_dir, view)
            if not finding_ids:
                common.error("no open finding without a queued Fix")
                return 2
        request = review_records.FindingAction(
            request_id=request_id or uuid.uuid4().hex,
            expected_version=view.version,
            action="fix",
            resume=resume,
        )
        results = review_actions.act_many(
            saved.session_dir,
            finding_ids,
            request,
            source="cli",
            resume=lambda text: spawn.spawn_detached_resume(
                pathlib.Path.cwd(), saved.session_id, steer=text, config_paths=config_paths
            ),
        )
    except pydantic.ValidationError as exc:
        common.error(_flag_error(exc))
        return 2
    except (review_actions.ReviewActionError, id.SessionIdError, OSError, ValueError) as exc:
        common.error(str(exc))
        return 2
    for result in results:
        who = f"{result.finding_id}: " if len(results) > 1 else ""
        print(
            f"{saved.session_id}: {who}{result.message} "
            f"(request {result.request_id}, version {result.version})"
        )
    return 2 if any(result.status == "failed" for result in results) else 0


def cmd_action(
    session_id: str,
    finding_id: str,
    action: Literal["resolve", "reopen"],
    *,
    reason: str | None = None,
    disposition: str = "",
    duplicate_of: str | None = None,
    request_id: str = "",
    expected_version: int | None = None,
) -> int:
    """Record a Resolve or Reopen and print its delivery result.

    Args:
        session_id: The session selector.
        finding_id: The finding to act on.
        action: The action to submit.
        reason: The reason for resolving or reopening.
        disposition: The resolution category.
        duplicate_of: The original finding ID for a duplicate resolution.
        request_id: The retry identity, or "" to generate one.
        expected_version: The required review version, or None to use the current version.

    Returns:
        Zero for a recorded or queued action, 2 for a refusal or failed delivery.
    """
    try:
        saved = common.resolve_session_layout(pathlib.Path.cwd(), session_id)
        view = review_actions.read_review(saved.session_dir)
        resolution = (
            review_records.FindingResolution.model_validate(
                dict(disposition=disposition, reason=reason, duplicate_of=duplicate_of)
            )
            if action == "resolve"
            else None
        )
        request = review_records.FindingAction(
            request_id=request_id or uuid.uuid4().hex,
            expected_version=view.version if expected_version is None else expected_version,
            action=action,
            resolution=resolution,
            reason=reason if action == "reopen" else None,
        )
        result = review_actions.act(saved.session_dir, finding_id, request, source="cli")
    except pydantic.ValidationError as exc:
        common.error(_flag_error(exc))
        return 2
    except (review_actions.ReviewActionError, id.SessionIdError, OSError, ValueError) as exc:
        common.error(str(exc))
        return 2
    print(
        f"{saved.session_id}: {result.message} "
        f"(request {result.request_id}, version {result.version})"
    )
    return 2 if result.status == "failed" else 0

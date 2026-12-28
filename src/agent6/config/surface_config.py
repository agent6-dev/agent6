# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""The surface models.

`[skills]`, `[machine]`, `[web]`, `[telemetry]` and `[notify]`.
"""

from __future__ import annotations

import ipaddress
import pathlib
import re
import urllib.parse
from typing import Literal

import pydantic

from agent6.config import validation


class SkillsConfig(pydantic.BaseModel):
    """The `[skills]` table: operator-installed SKILL.md packs (agentskills.io).

    Skills live under `<data-dir>/skills/<name>/` plus any `extra_dirs`; installed means
    enabled, and `state` holds only the exceptions. A skill is trusted like config, and the
    loader executes nothing in it.
    """

    model_config = validation.MODEL_CONFIG

    enabled: bool = pydantic.Field(
        default=True,
        description=(
            "Master switch for skills: `false` means no skill index in the prompt, no `use_skill` "
            "tool, and no slash commands."
        ),
    )
    # Each entry may hold skill subdirectories or be a single skill dir itself.
    extra_dirs: validation.StrTuple = pydantic.Field(
        default=(),
        description=(
            "Additional directories scanned for skills, before the installed skills dir; a skill "
            "of the same name in an earlier dir wins; each is absolute or starts with `~`."
        ),
    )

    @pydantic.field_validator("extra_dirs")
    @classmethod
    def _check_extra_dirs(cls, v: tuple[str, ...]) -> tuple[str, ...]:
        """Refuse a relative path: it would resolve against whatever folder agent6 started in.

        Args:
            v: The configured folders.

        Returns:
            The folders unchanged.

        Raises:
            ValueError: A folder is relative, or names a user that does not exist.
        """
        for p in v:
            if not p.startswith(("/", "~")):
                raise ValueError(f"skills.extra_dirs must be absolute or start with ~: {p!r}")
            validation.refuse_unknown_user(p)
        return v

    # One value per skill, so contradictory states are unrepresentable.
    state: dict[str, Literal["enabled", "disabled", "always"]] = pydantic.Field(
        json_schema_extra={
            "choice_meanings": {
                "enabled": "Index skill and load on request",
                "disabled": "Exclude skill from the run",
                "always": "Include full skill in system prompt",
            },
            "display_safe": True,
        },
        default_factory=dict,
        description=(
            "per-skill state by name; layers merged key by key; written by "
            "`agent6 skills enable [--repo]` or `agent6 skills disable [--repo]`"
        ),
    )


class MachineConfig(pydantic.BaseModel):
    """The `[machine]` table: the `agent6 machine run` runtime knobs."""

    model_config = validation.MODEL_CONFIG

    # `machine status` reads the latest snapshot; recovery folds the journal.
    keep_snapshots: validation.NoLimitOrPositive = pydantic.Field(
        default=5,
        description=(
            "blackboard snapshots kept per machine instance; latest read by `machine status`, "
            "journal folded for recovery and `machine replay`; `machine.keep_snapshots = -1`: all "
            "snapshots"
        ),
    )
    keep_state_logs: validation.NoLimitOrPositive = pydantic.Field(
        default=50,
        description=(
            "per-state log dirs kept under `<instance>/states/` (those of the step about to run "
            "always stay); watchable logs of each state's execution; full transition history in "
            "the journal regardless; `machine.keep_state_logs = -1`: all logs"
        ),
    )
    allowed_env: validation.PassEnv = pydantic.Field(
        default=(),
        description=(
            "Environment variables a machine `tool` state may pass in through its own `pass_env`; "
            "a state naming any other refuses to start; provider `api_key_env` variables and "
            "`AGENT6_WEB_SECRET` are never allowed"
        ),
    )


def is_loopback_host(host: str) -> bool:
    """Return whether the host is a loopback bind.

    The one owner of the web UI's secure-by-default gate; a wildcard (`0.0.0.0`, `::`) is
    not loopback.

    Args:
        host: A hostname or address, brackets allowed around an IPv6 address.

    Returns:
        True for `localhost` and any loopback IP.
    """
    normalized = host.strip()
    if normalized.startswith("[") and normalized.endswith("]"):
        normalized = normalized[1:-1]
    if normalized.lower() == "localhost":
        return True
    try:
        return ipaddress.ip_address(normalized).is_loopback
    except ValueError:
        return False


class WebConfig(pydantic.BaseModel):
    """The `[web]` table: the server bind, loopback by default.

    Remote access goes behind `tailscale serve` in front of the loopback bind. The sign-in
    secret is per launch (`ui.web.auth`), never a config key.
    """

    model_config = validation.MODEL_CONFIG

    host: str = pydantic.Field(
        default="127.0.0.1",
        description=(
            "Address `agent6 web` binds; a non-loopback address also needs `allow_non_loopback = "
            "true`."
        ),
    )
    port: int = pydantic.Field(
        ge=1,
        le=65535,
        default=7658,
        description="Port `agent6 web` listens on.",
    )
    allow_non_loopback: bool = pydantic.Field(
        default=False,
        description=(
            "Allow `host` to be a non-loopback address, so a typo can never silently expose the "
            "write surface (approvals, steers, config writes) beyond this machine."
        ),
    )

    metrics_route: bool = pydantic.Field(
        default=False,
        description=(
            "Serve `/metrics` on the web listener; scrapes require the web secret "
            "as `Authorization: Bearer <secret>`, never a cookie or browser sign-in token."
        ),
    )

    @pydantic.model_validator(mode="after")
    def _guard_non_loopback(self) -> WebConfig:
        """Refuse a non-loopback host without the opt-in.

        Returns:
            The model unchanged.

        Raises:
            pydantic.ValidationError: `host` is not loopback and `allow_non_loopback` is off,
                refused at `host`.
        """
        if not is_loopback_host(self.host) and not self.allow_non_loopback:
            validation.refuse_at(
                self,
                f"[web].host = {self.host!r} is not loopback. Binding a non-loopback"
                " address exposes the web UI's write surface; set [web]"
                " allow_non_loopback = true to opt in (and prefer `tailscale serve`"
                " in front of a 127.0.0.1 bind instead).",
                "host",
            )
        return self


# A header name is an RFC 9110 token; the transport owns the framing headers.
_HEADER_TOKEN = re.compile(r"[!#$%&'*+.^_`|~0-9A-Za-z-]+")
_TRANSPORT_HEADERS = frozenset(
    {
        "connection",
        "content-encoding",
        "content-length",
        "content-type",
        "host",
        "transfer-encoding",
    }
)


class TelemetryConfig(pydantic.BaseModel):
    """The `[telemetry]` table: what `agent6 telemetry export` sends, and where.

    Off by default: no signal is selected, no endpoint is dialled, no socket is opened. The
    exporter is a separate operator-started process that reads session journals; a run never
    exports its own events. Header values live in `secrets.toml` under `[telemetry.headers]`.
    """

    model_config = validation.MODEL_CONFIG

    traces: Literal["none", "otlp"] = pydantic.Field(
        json_schema_extra={
            "choice_meanings": {
                "none": "Do not export traces",
                "otlp": "Post traces to telemetry endpoint",
            }
        },
        default="none",
        description="Trace export destination.",
    )
    metrics: Literal["none", "otlp", "prometheus"] = pydantic.Field(
        json_schema_extra={
            "choice_meanings": {
                "none": "Do not export metrics",
                "otlp": "Post metrics to telemetry endpoint",
                "prometheus": "Write textfile metrics",
            }
        },
        default="none",
        description=(
            "Metrics export destination; prometheus writes `prometheus_file` for "
            "node_exporter's textfile collector."
        ),
    )
    logs: Literal["none", "otlp"] = pydantic.Field(
        json_schema_extra={
            "choice_meanings": {
                "none": "Do not export log records",
                "otlp": "Post log records to telemetry endpoint",
            }
        },
        default="none",
        description=("Export destination for significant events as log records."),
    )
    endpoint: str = pydantic.Field(
        default="",
        description=(
            "The OTLP/HTTP base URL; `/v1/traces`, `/v1/metrics` and `/v1/logs` are appended; "
            "`https://`, or `http://` to a loopback host"
        ),
    )
    headers: validation.StrTuple = pydantic.Field(
        default=(),
        description=(
            "Header names sent with every export; each value comes from `[telemetry.headers]` "
            "in `secrets.toml`, written by `agent6 config set --secret telemetry.headers.<name> "
            "<value>`."
        ),
    )
    capture: Literal["metadata", "content"] = pydantic.Field(
        json_schema_extra={
            "choice_meanings": {
                "metadata": "Export outcomes, counts, timings and identifiers",
                "content": "Also export capped content excerpts",
            }
        },
        default="metadata",
        description=(
            "Export detail; content excerpts cover the task, steers, tool arguments, gate "
            "command, reviewer actor, model errors, finding titles and degradation details."
        ),
    )
    prometheus_file: str = pydantic.Field(
        default="",
        description=(
            'The absolute path `metrics = "prometheus"` writes atomically, in a directory '
            "node_exporter's textfile collector reads."
        ),
    )

    @property
    def otlp(self) -> bool:
        """Return whether any signal goes to the OTLP endpoint."""
        return "otlp" in (self.traces, self.metrics, self.logs)

    @pydantic.model_validator(mode="after")
    def _destinations(self) -> TelemetryConfig:
        """Refuse a selected signal without its destination, and a destination no export can take.

        Returns:
            The model unchanged.

        Raises:
            pydantic.ValidationError: Refused at the key that asks for it: each signal that
                selects OTLP without an endpoint, and `metrics = "prometheus"` without its
                textfile; whether or not a signal uses it, an endpoint that is not an http(s)
                URL, is plaintext off loopback, has no valid port or carries userinfo, a
                relative textfile, and a header name the transport owns.
        """
        if self.otlp and not self.endpoint:
            signals = ("traces", "metrics", "logs")
            validation.refuse_at(
                self,
                "[telemetry] selects otlp without an endpoint; set telemetry.endpoint",
                *(name for name in signals if getattr(self, name) == "otlp"),
            )
        if self.endpoint:
            shown = validation.shown_url(self.endpoint)
            said = "[telemetry].endpoint" + ("" if shown is None else f" = {shown!r}")
            try:
                parts = urllib.parse.urlsplit(self.endpoint)
            except ValueError:  # a host in brackets that is no IPv6 address
                parts = urllib.parse.urlsplit("")
            if parts.scheme not in ("http", "https") or not parts.hostname:
                validation.refuse_at(
                    self,
                    f"{said} is not an http(s) URL with a host",
                    "endpoint",
                )
            if parts.scheme == "http" and not is_loopback_host(parts.hostname):
                validation.refuse_at(
                    self,
                    f"{said} is plaintext to a non-loopback host; use https://",
                    "endpoint",
                )
            if shown is None:
                validation.refuse_at(self, f"{said} is not a URL with a valid port", "endpoint")
            if parts.username is not None or parts.password is not None:
                validation.refuse_at(
                    self,
                    f"{said} carries userinfo (not shown); credentials never ride a URL: name a"
                    " header in telemetry.headers and keep its value under [telemetry.headers] in"
                    " secrets.toml",
                    "endpoint",
                )
        if self.prometheus_file and not pathlib.PurePosixPath(self.prometheus_file).is_absolute():
            validation.refuse_at(
                self,
                f"[telemetry].prometheus_file = {self.prometheus_file!r} is not an absolute path",
                "prometheus_file",
            )
        if self.metrics == "prometheus" and not self.prometheus_file:
            validation.refuse_at(
                self,
                '[telemetry].metrics = "prometheus" needs an absolute telemetry.prometheus_file',
                "metrics",
            )
        for name in self.headers:
            if not _HEADER_TOKEN.fullmatch(name) or name.lower() in _TRANSPORT_HEADERS:
                validation.refuse_at(
                    self,
                    f"[telemetry].headers names {name!r}, which is not a header the export may set",
                    "headers",
                )
        return self


class NotifyConfig(pydantic.BaseModel):
    """The `[notify]` table: one hook run on the host for every notification.

    The argv is operator-controlled, never carries LLM output, and runs outside the jail
    with a curated environment plus `pass_env` (never a provider key); a failed hook is logged
    and leaves the exit code unchanged. Its environment carries:

    - `AGENT6_NOTIFY_EVENT`: `session.waiting`, `session.stop`, `machine.notify` or
      `machine.end`
    - `AGENT6_NOTIFY_MESSAGE`: the prompt's first line, the end reason, or the machine's
      notify message
    - `AGENT6_NOTIFY_LEVEL`: `info` for a wait; `ok` or `failed` for an end; `info`, `warn`
      or `error` for a machine notify
    - a session adds `AGENT6_SESSION_ID` (the session id under the per-repo state dir),
      `AGENT6_SESSION_DIR` (the absolute path of the session dir), `AGENT6_SESSION_OK` (`1`
      when the harness finished cleanly, else `0`), `AGENT6_SESSION_REASON` (the end reason:
      `finish_session`, `budget_exhausted`, ...) and `AGENT6_SESSION_VERIFIED` (the gate's
      verdict, `passed`, `failed`, `unverified` or `not_applicable`; a hook wanting green
      reads this, not `OK`)
    - a machine adds `AGENT6_MACHINE_ID`, `AGENT6_MACHINE_DIR` (the absolute path of the
      instance dir) and `AGENT6_MACHINE_STATE` (the state that emitted the event)
    """

    model_config = validation.MODEL_CONFIG

    on_event: validation.Argv = pydantic.Field(
        default=(),
        description=(
            "Command (argv, no shell) run on the host on every notification: a session waiting "
            "for the operator's answer or ending, a machine's notify or end; its limited "
            "environment includes `PATH`, `HOME`, the locale, the desktop session variables and "
            "the notification's `AGENT6_*` variables, never the operator's whole environment; "
            "empty: no hook"
        ),
    )
    pass_env: validation.PassEnv = pydantic.Field(
        default=(),
        description=(
            "Environment variables the notify hook receives by name; provider API keys and "
            "AGENT6_WEB_SECRET are refused."
        ),
    )
    timeout_s: float = pydantic.Field(
        gt=0.0,
        default=30.0,
        description="Seconds the hook may run before it is killed.",
    )

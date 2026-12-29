# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""`agent6 telemetry export`: journals in, OTLP requests and a Prometheus textfile out."""

from __future__ import annotations

import contextlib
import dataclasses
import datetime
import http.server
import json
import os
import pathlib
import signal
import stat
import subprocess
import sys
import threading
import time
import types
from collections.abc import Generator
from typing import Any, override

import httpx2
import pytest

from agent6 import budget as agent6_budget
from agent6 import budget_children, budget_usage, kinds, paths
from agent6.app.parallel import child_results
from agent6.config import surface_config
from agent6.sessions import budget_events, event_log, journal, process
from agent6.ui.cli import entry
from agent6.ui.telemetry import export
from agent6.viewmodel import telemetry_records
from agent6.viewmodel.session import log as session_log
from tests.unit import test_telemetry_fold as fold_tests
from tests.unit import test_telemetry_machine as machine_tests


@dataclasses.dataclass
class _Collector:
    """A fake OTLP endpoint: records every request and answers from a script of statuses."""

    statuses: list[int] = dataclasses.field(default_factory=list)
    refused: dict[str, int] = dataclasses.field(default_factory=dict)  # a signal's own status
    requests: list[tuple[str, dict[str, str], dict[str, Any]]] = dataclasses.field(
        default_factory=list
    )
    slept: list[float] = dataclasses.field(default_factory=list)
    raise_first: int = 0  # transport failures before the first answer
    reply: bytes = b"{}"  # the body of a 200

    def post(self, url: str, headers: dict[str, str], content: bytes) -> httpx2.Response:
        self.requests.append((url, headers, json.loads(content)))
        if self.raise_first:
            self.raise_first -= 1
            raise httpx2.ConnectError("refused", request=httpx2.Request("POST", url))
        status = self.refused.get(self.paths()[-1]) or (
            self.statuses.pop(0) if self.statuses else 200
        )
        reply_headers = {"Retry-After": "0"} if status == 503 else {}
        return httpx2.Response(
            status,
            request=httpx2.Request("POST", url),
            content=self.reply if status == 200 else b"",
            headers=reply_headers,
        )

    def sleep(self, seconds: float) -> None:
        self.slept.append(seconds)

    def paths(self) -> list[str]:
        return [url.rsplit("/v1/", 1)[-1] for url, _headers, _body in self.requests]


@contextlib.contextmanager
def _served(collector: _Collector, folder: pathlib.Path) -> Generator[list[str]]:
    """Serve the collector over HTTP and yield the export command that selects every signal."""

    class Backend(http.server.BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            content = self.rfile.read(int(self.headers["Content-Length"]))
            self.send_response(collector.post(self.path, {}, content).status_code)
            self.send_header("Content-Length", "0")
            self.end_headers()

        @override
        def log_message(self, format: str, *args: object) -> None:
            del format, args

    config = folder / "otlp.toml"
    with http.server.ThreadingHTTPServer(("127.0.0.1", 0), Backend) as backend:
        thread = threading.Thread(target=backend.serve_forever, daemon=True)
        thread.start()
        try:
            config.write_text(
                '[telemetry]\ntraces = "otlp"\nmetrics = "otlp"\nlogs = "otlp"\n'
                f'endpoint = "http://127.0.0.1:{backend.server_port}"\n',
                encoding="utf-8",
            )
            yield ["--config", str(config), "telemetry", "export"]
        finally:
            backend.shutdown()
            thread.join()


def _full_batch() -> list[dict[str, Any]]:
    """Return a session whose spans fill a request before it ends, and one gate's log record."""
    ts = fold_tests._ts
    rows: list[dict[str, Any]] = [
        {"type": "session.start", "ts": ts(0), "execution_id": "e"},
        {"type": "verify.start", "ts": ts(1), "verify_id": "v"},
        {"type": "verify.end", "ts": ts(2), "verify_id": "v", "exit_code": 0},
    ]
    for i in range(export.BATCH):
        tool = {"ts": ts(3), "name": "read_file", "call_id": i}
        rows += [{"type": "tool.call", **tool}, {"type": "tool.result", "ok": True, **tool}]
    rows.append({"type": "session.stop", "ts": ts(4), "reason": "finish_session"})
    return rows


def _write_session(repo: pathlib.Path, session_id: str, rows: list[dict[str, Any]]) -> int:
    d = paths.state_dir(repo) / "sessions" / "runs" / session_id
    d.mkdir(parents=True, exist_ok=True)
    text = "".join(json.dumps(r) + "\n" for r in rows)
    (d / "logs.jsonl").write_text(text, encoding="utf-8")
    return len(text.encode("utf-8"))


def _config(**changes: Any) -> surface_config.TelemetryConfig:
    base: dict[str, Any] = {
        "traces": "otlp",
        "metrics": "otlp",
        "logs": "otlp",
        "endpoint": "http://127.0.0.1:4318",
        "headers": ("Authorization",),
    }
    return surface_config.TelemetryConfig(**{**base, **changes})


def _cursors(repo: pathlib.Path) -> dict[str, int]:
    root = paths.state_dir(repo) / "telemetry"
    return {c.name: int(c.read_text().split()[0]) for c in sorted(root.rglob("*.offset"))}


@pytest.fixture
def repo(tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch) -> pathlib.Path:
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "state"))
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    root = tmp_path / "repo"
    root.mkdir()
    return root


def _resumed() -> list[dict[str, Any]]:
    ts = fold_tests._ts
    return [
        *fold_tests._journal(),
        {"type": "session.resume", "ts": ts(100), "execution_id": "e2", "turn": 2},
        {
            "type": "session.stop",
            "ts": ts(120),
            "reason": "finish_session",
            "verification": "passed",
        },
    ]


@pytest.mark.parametrize("umask", [0o000, 0o022])
def test_cursor_tree_is_private_and_handed_back_under_sudo(
    repo: pathlib.Path, monkeypatch: pytest.MonkeyPatch, umask: int
) -> None:
    """Cursor parents are 0700 and cursor replacements are handed back to the operator."""
    user = paths.RealUser(1234, 5678, "operator", repo.parent / "home", via_sudo=True)
    monkeypatch.setattr(paths, "effective_user", lambda: user)
    monkeypatch.setattr(os, "geteuid", lambda: 0)
    chowned: dict[pathlib.Path, tuple[int, int]] = {}

    def lchown(path: pathlib.Path, uid: int, gid: int) -> None:
        chowned[path] = (uid, gid)

    def chown(name: str, uid: int, gid: int, *, dir_fd: int, follow_symlinks: bool) -> None:
        assert not follow_symlinks
        chowned[pathlib.Path(f"/proc/self/fd/{dir_fd}").readlink() / name] = (uid, gid)

    monkeypatch.setattr(os, "lchown", lchown)
    monkeypatch.setattr(os, "chown", chown)
    state = paths.state_dir(repo)
    paths.mkdir_for_real_user(state)
    _write_session(repo, "run-a", fold_tests._journal())
    chowned.clear()
    previous = os.umask(umask)
    try:
        collector = _Collector()
        report = export.export(repo, _config(logs="none", metrics="none"), post=collector.post)
    finally:
        os.umask(previous)
    assert report.spans > 0 and not report.notes
    (cursor,) = (state / "telemetry").rglob("*.offset")
    for path in (state / "telemetry", cursor.parent, cursor):
        assert stat.S_IMODE(path.stat().st_mode) == (0o700 if path.is_dir() else 0o600)
        assert chowned[path] == (1234, 5678)


def test_a_collector_reply_nested_deeply_reads_as_no_partial_success(repo: pathlib.Path) -> None:
    """A 200 reply nested 100,000 deep escaped the export as RecursionError."""
    _write_session(repo, "run-a", fold_tests._journal())
    collector = _Collector(reply=b"[" * 100_000 + b"]" * 100_000)
    report = export.export(repo, _config(logs="none", metrics="none"), post=collector.post)
    assert report.spans > 0 and report.notes == ()


@pytest.mark.parametrize(
    ("count", "notes"),
    [
        ("3", ("/v1/traces: the collector rejected 3 records",)),
        ("9" * (sys.get_int_max_str_digits() + 1), ()),
    ],
    ids=["a count", "past the int digit limit"],
)
def test_a_rejected_count_is_read_only_as_an_int64(
    repo: pathlib.Path, count: str, notes: tuple[str, ...]
) -> None:
    """A rejected count past `int`'s digit limit escaped the export as ValueError."""
    _write_session(repo, "run-a", fold_tests._journal())
    collector = _Collector(reply=json.dumps({"partialSuccess": {"rejectedSpans": count}}).encode())
    report = export.export(repo, _config(logs="none", metrics="none"), post=collector.post)
    assert report.spans > 0 and report.notes == notes


def test_an_export_posts_every_signal_and_a_rerun_resends_only_the_metrics(
    repo: pathlib.Path,
) -> None:
    """Spans and logs go once, under per-signal cursors; the cumulative metrics go every time."""
    first = fold_tests._journal()
    size_a = _write_session(repo, "run-a", first)
    size_b = _write_session(repo, "run-b", _resumed())
    collector = _Collector()
    report = export.export(
        repo,
        _config(),
        headers={"Authorization": "Bearer t"},
        post=collector.post,
        sleep=collector.sleep,
    )
    assert collector.paths() == ["traces", "logs", "traces", "logs", "metrics"]
    url, headers, body = collector.requests[0]
    assert url == "http://127.0.0.1:4318/v1/traces"
    assert headers == {"Content-Type": "application/json", "Authorization": "Bearer t"}
    resource = {a["key"]: a["value"] for a in body["resourceSpans"][0]["resource"]["attributes"]}
    assert resource["service.name"] == {"stringValue": "agent6"}
    assert resource["agent6.export.scope"] == {"stringValue": "repository"}
    assert len(resource["agent6.repo"]["stringValue"]) == 16
    assert str(repo) not in json.dumps(collector.requests)
    spans_a = len(fold_tests._run(first)[1])
    spans_b = len(fold_tests._run(_resumed())[1])
    assert (report.sessions, report.spans, report.metric_posts) == (2, spans_a + spans_b, 1)
    assert report.logs > 0 and report.notes == ()
    metrics = collector.requests[-1][2]["resourceMetrics"][0]["scopeMetrics"][0]["metrics"]
    sessions_total = next(m for m in metrics if m["name"] == "agent6_sessions_total")
    (point,) = sessions_total["sum"]["dataPoints"]
    assert point["asDouble"] == 2.0
    # The cumulative window starts at the earliest journal event, the same on every run.
    first_ns = telemetry_records.event_ns(fold_tests._ts(0))
    assert point["startTimeUnixNano"] == str(first_ns)
    assert _cursors(repo) == {
        "run-a.logs.offset": size_a,
        "run-a.traces.offset": size_a,
        "run-b.logs.offset": size_b,
        "run-b.traces.offset": size_b,
    }

    again = _Collector()
    report = export.export(
        repo, _config(), headers={"Authorization": "Bearer t"}, post=again.post, sleep=again.sleep
    )
    assert again.paths() == ["metrics"] and (report.spans, report.logs) == (0, 0)
    start_again = again.requests[0][2]["resourceMetrics"][0]["scopeMetrics"][0]["metrics"][0]
    assert start_again["sum"]["dataPoints"][0]["startTimeUnixNano"] == str(first_ns)


@pytest.mark.parametrize(
    ("capture", "focus", "actor"),
    [
        ("metadata", "API design", "reviewer"),
        ("content", "API design", "reviewer:API design"),
        ("content", "a" * 1596 + "tail", "reviewer:" + "a" * 1014 + "…"),
    ],
    ids=["metadata", "content", "content-excerpt"],
)
@pytest.mark.parametrize("index", [None, 2])
def test_a_reviewer_exports_its_focus_only_in_content_capture(
    repo: pathlib.Path, capture: str, focus: str, actor: str, index: int | None
) -> None:
    """Metadata names the role. Content capture includes a capped excerpt of the actor."""
    _write_session(
        repo,
        "reviewer-a",
        [
            {"type": "session.start", "execution_id": "e", "mode": "reviewer"},
            {"type": "model.call", "actor": f"reviewer:{focus}", "reviewer_index": index},
            {"type": "model.result", "ok": True},
            {"type": "session.stop", "reason": "finish_session"},
        ],
    )
    collector = _Collector()
    export.export(repo, _config(capture=capture), post=collector.post)
    (traces,) = [body for url, _, body in collector.requests if url.endswith("/v1/traces")]
    spans = traces["resourceSpans"][0]["scopeSpans"][0]["spans"]
    (call,) = [s for s in spans if s["name"] == "chat"]
    attrs = {a["key"]: a["value"] for a in call["attributes"]}
    assert attrs.get("agent6.reviewer") == ({"intValue": str(index)} if index is not None else None)
    assert attrs["agent6.actor"] == {"stringValue": actor}
    assert (focus in json.dumps(collector.requests)) == actor.endswith(focus)


@pytest.mark.parametrize("capture", ["metadata", "content"])
def test_export_remasks_stored_settings_before_posting(repo: pathlib.Path, capture: str) -> None:
    """A malformed neighbor cannot leak through a settings log or hide a valid observation."""

    def row(key: str, value: object, source: str = "repo", **extra: object) -> dict[str, object]:
        return {"key": key, "value": value, "source": source, **extra}

    marker = "private-marker"
    settings = [
        row("budget.max_usd", 2, "flag"),
        row("web.metrics_route", True, "machine"),
        row("harness.max_turns", 7, "state"),
        row("models.worker.temperature", None, "execution"),
        row("models.worker.effort", "high", f"preset {marker}", file=f"/{marker}.toml"),
        row("models.worker.model", f"provider/{marker}", "mode"),
        row("agent6.preset", marker),
        row("harness.verify.command", marker),
        row("sandbox.network", marker),
        row("telemetry.headers", 123456),
        row("web.port", 123456),
        row("harness.max_turns", True),
        row("harness.max_turns", 0),
        row("budget.max_usd", -2.5),
        row("budget.max_usd", 2**53 + 1),
        row("telemetry.logs", "otlp", "global"),
        row("providers.p.extra_headers.X-Example", marker),
        row(f"providers.{marker}.backend", "openai"),
        row(f'skills.state."{marker}.skill"', "always"),
        row("models.unknown.effort", "high"),
        row(f'"{marker}', 1),
        row("budget.max_usd", 99, f"flag ({marker})"),
        row("budget.max_usd", 98, unknown=marker),
        row("web.port", {"nested": marker}),
        marker,
    ]
    _write_session(
        repo,
        "settings",
        [
            {"type": "session.start", "execution_id": "e", "mode": "run"},
            {"type": "execution.settings", "execution_id": "e", "settings": settings},
        ],
    )
    collector = _Collector()
    report = export.export(repo, _config(capture=capture), post=collector.post)
    assert report.logs == 1 and not report.notes
    assert marker not in json.dumps(collector.requests)
    (body,) = [body for url, _, body in collector.requests if url.endswith("/v1/logs")]
    (record,) = body["resourceLogs"][0]["scopeLogs"][0]["logRecords"]
    (value,) = [
        a["value"]["stringValue"] for a in record["attributes"] if a["key"] == "agent6.settings"
    ]
    observed = json.loads(value)
    assert observed == [
        row("budget.max_usd", 2.0, "flag"),
        row("web.metrics_route", True, "machine"),
        row("harness.max_turns", 7, "state"),
        row("models.worker.temperature", None, "execution"),
        row("models.worker.effort", "high", "preset"),
        row("models.worker.model", "***", "mode"),
        row("agent6.preset", "***"),
        row("harness.verify.command", "***"),
        row("sandbox.network", "***"),
        row("telemetry.headers", "***"),
        row("web.port", "***"),
        row("harness.max_turns", "***"),
        row("harness.max_turns", "***"),
        row("budget.max_usd", "***"),
        row("budget.max_usd", "***"),
        row("telemetry.logs", "otlp", "global"),
    ]
    assert isinstance(observed[0]["value"], float)


def test_a_child_exports_the_settings_its_parent_gave_it(repo: pathlib.Path) -> None:
    """Every row with the source `launch` was dropped, so no export held a child's effort."""

    def row(key: str, value: object, source: str = "launch") -> dict[str, object]:
        return {"key": key, "value": value, "source": source}

    settings = [
        row("models.worker.effort", "high"),
        row("models.worker.verify", "finish"),
        row("models.worker.task_checkoff", False),
        row("models.worker.stagnation_notice_after_s", 60.0),
        row("models.worker.model", "provider/private-marker"),
        row("models.worker.decompose", "private-marker"),
        row("models.private-marker.verify", "finish"),
        row("models.worker.effort", "low", "launch (private-marker)"),
    ]
    events = [
        {"type": "session.start", "execution_id": "e", "mode": "run"},
        {"type": "execution.settings", "execution_id": "e", "settings": settings},
    ]
    _write_session(repo, "child", events)
    collector = _Collector()
    assert export.export(repo, _config(), post=collector.post).logs == 1
    assert "private-marker" not in json.dumps(collector.requests)
    (body,) = [body for url, _, body in collector.requests if url.endswith("/v1/logs")]
    (record,) = body["resourceLogs"][0]["scopeLogs"][0]["logRecords"]
    attributes = {a["key"]: a["value"] for a in record["attributes"]}
    assert json.loads(attributes["agent6.settings"]["stringValue"]) == [
        row("models.worker.effort", "high"),
        row("models.worker.verify", "finish"),
        row("models.worker.task_checkoff", False),
        row("models.worker.stagnation_notice_after_s", 60.0),
        row("models.worker.model", "***"),
        row("models.worker.decompose", "***"),
    ]


def test_a_signal_enabled_later_still_gets_the_history(repo: pathlib.Path) -> None:
    """A metrics-only run moves no span or log cursor, so traces turned on afterwards backfill."""
    _write_session(repo, "run-a", fold_tests._journal())
    only_metrics = _Collector()
    export.export(repo, _config(traces="none", logs="none"), post=only_metrics.post)
    assert only_metrics.paths() == ["metrics"] and _cursors(repo) == {}
    traces_too = _Collector()
    report = export.export(repo, _config(logs="none"), post=traces_too.post)
    assert traces_too.paths() == ["traces", "metrics"] and report.spans > 0
    assert list(_cursors(repo)) == ["run-a.traces.offset"]
    logs_too = _Collector()
    report = export.export(repo, _config(), post=logs_too.post)
    assert logs_too.paths() == ["logs", "metrics"] and report.logs > 0


def test_a_retryable_status_is_retried_and_a_failed_signal_is_off(repo: pathlib.Path) -> None:
    """A 503 and a dropped connection are retried; a 401 or a third failure ends one signal."""
    size = _write_session(repo, "run-a", fold_tests._journal())
    retried = _Collector(statuses=[503, 200], raise_first=1)
    report = export.export(repo, _config(), post=retried.post, sleep=retried.sleep)
    assert retried.paths()[:3] == ["traces", "traces", "traces"]
    assert len(retried.slept) == 2 and retried.slept[1] == 0.0
    assert report.notes == () and report.spans > 0

    refused = _Collector(statuses=[401, 401, 401])
    for cursor in (paths.state_dir(repo) / "telemetry").rglob("*.offset"):
        cursor.unlink()
    report = export.export(repo, _config(), post=refused.post, sleep=refused.sleep)
    assert refused.paths() == ["traces", "logs", "metrics"] and refused.slept == []
    assert (report.spans, report.logs, report.metric_posts) == (0, 0, 0)
    assert report.notes == tuple(
        f"/v1/{signal}: HTTP 401; this signal is off for this export" for signal in refused.paths()
    )
    assert _cursors(repo) == {}

    down = _Collector(raise_first=3)
    report = export.export(repo, _config(), post=down.post, sleep=down.sleep)
    assert down.paths() == ["traces", "traces", "traces", "logs", "metrics"]
    assert report.notes == (
        "/v1/traces: ConnectError after 3 attempts; this signal is off for this export",
    )
    assert _cursors(repo) == {"run-a.logs.offset": size}


def test_a_backend_without_logs_gets_every_span_and_the_metrics(
    repo: pathlib.Path,
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """A 404 on `/v1/logs` also stopped the spans after the first batch, and the metrics."""
    size = _write_session(repo, "run-a", _full_batch())
    collector = _Collector(refused={"logs": 404})
    monkeypatch.chdir(repo)
    with _served(collector, tmp_path) as command:
        assert entry.main(command) == 1
        assert collector.paths() == ["traces", "logs", "traces", "metrics"]
        assert len(_spans(collector)) == export.BATCH + 2  # the gate and the execution
        assert _cursors(repo) == {"run-a.traces.offset": size}
        assert capsys.readouterr().out.splitlines() == [
            f"[telemetry] 1 session, {export.BATCH + 2} spans, 0 log records, 1 metrics posts",
            "[telemetry] /v1/logs: HTTP 404; this signal is off for this export",
        ]

        collector.refused.clear()
        collector.requests.clear()
        assert entry.main(command) == 0
        assert collector.paths() == ["logs", "metrics"]
        assert " 0 spans, 2 log records, " in capsys.readouterr().out
        assert _cursors(repo) == {"run-a.logs.offset": size, "run-a.traces.offset": size}


def test_a_follow_names_a_refused_signal_when_it_happens(
    repo: pathlib.Path, tmp_path: pathlib.Path
) -> None:
    """A follow printed nothing of a refused signal until it ended."""
    _write_session(repo, "run-a", _full_batch())
    cli = "from agent6.ui.cli import entry\nraise SystemExit(entry.cli_main())\n"
    with _served(_Collector(refused={"logs": 404}), tmp_path) as command:
        follow = subprocess.Popen(
            [sys.executable, "-c", cli, *command, "run-a", "--follow"],
            cwd=repo,
            stdout=subprocess.PIPE,
            text=True,
        )
        assert follow.stdout is not None
        # A follow that names nothing would run on: end it, and its first line is the summary.
        late = threading.Timer(30, follow.send_signal, [signal.SIGINT])
        late.start()
        try:
            named = follow.stdout.readline()
            follow.send_signal(signal.SIGINT)
            summary = follow.stdout.read()
            code = follow.wait(timeout=30)
        finally:
            late.cancel()
            follow.kill()
            follow.wait()
            follow.stdout.close()
    assert named == "[telemetry] /v1/logs: HTTP 404; this signal is off for this export\n"
    [last] = summary.splitlines()  # the end does not name it again
    assert last.startswith(f"[telemetry] 1 session, {export.BATCH + 2} spans, 0 log records, ")
    assert code == 1


def test_a_follow_names_each_count_of_rejected_metrics_once(
    repo: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Each metrics request repeats the whole reading, and so did the note of what it rejects."""
    monkeypatch.setattr(export, "FLUSH_S", 0.0)
    monkeypatch.setattr(export, "POLL_S", 0.0)
    _write_session(repo, "run-a", fold_tests._journal())
    journal = paths.state_dir(repo) / "sessions" / "runs" / "run-a" / "logs.jsonl"
    collector = _Collector()
    rejected = [3, 1, 1]
    told: list[str] = []

    def stop() -> bool:
        if not rejected:
            return True
        reply = {"partialSuccess": {"rejectedDataPoints": str(rejected.pop())}}
        collector.reply = json.dumps(reply).encode()
        with journal.open("a") as fh:
            fh.write(json.dumps({"type": "budget.update", "usd_own_calls": 0.0}) + "\n")
        return False

    report = export.export(
        repo,
        _config(traces="none", logs="none"),
        session_id="run-a",
        follow=True,
        post=collector.post,
        should_stop=stop,
        on_note=told.append,
    )
    assert collector.paths() == ["metrics"] * 4
    assert told == [
        "/v1/metrics: the collector rejected 1 records",
        "/v1/metrics: the collector rejected 3 records",
    ]
    assert report.notes == tuple(told)


def test_a_failed_last_batch_keeps_its_cursor_for_the_next_run(repo: pathlib.Path) -> None:
    """When the batch that ends the journal is refused, nothing marks it delivered."""
    ts = fold_tests._ts
    rows: list[dict[str, Any]] = [{"type": "session.start", "ts": ts(0), "execution_id": "e"}]
    for i in range(export.BATCH):
        rows.append({"type": "tool.call", "ts": ts(i), "name": "read_file", "call_id": i})
        rows.append(
            {"type": "tool.result", "ts": ts(i), "name": "read_file", "ok": True, "call_id": i}
        )
    rows.append({"type": "session.stop", "ts": ts(999), "reason": "finish_session"})
    _write_session(repo, "run-a", rows)
    refused = _Collector(statuses=[200, 401])
    report = export.export(repo, _config(logs="none", metrics="none"), post=refused.post)
    assert refused.paths() == ["traces", "traces"]
    assert report.spans == export.BATCH and len(report.notes) == 1
    resent = _Collector()
    report = export.export(repo, _config(logs="none", metrics="none"), post=resent.post)
    assert resent.paths() == ["traces"] and report.spans == 1  # the execution span


def test_the_prometheus_textfile_is_readable_and_nothing_is_dialled(
    repo: pathlib.Path, tmp_path: pathlib.Path
) -> None:
    _write_session(repo, "run-a", fold_tests._journal())
    out = tmp_path / "node" / "agent6.prom"
    out.parent.mkdir()

    def never(url: str, headers: dict[str, str], content: bytes) -> httpx2.Response:
        raise AssertionError(f"dialled {url}")

    config = surface_config.TelemetryConfig(metrics="prometheus", prometheus_file=str(out))
    report = export.export(repo, config, post=never)
    assert report.prometheus_file == str(out) and report.metric_posts == 0
    text = out.read_text(encoding="utf-8")
    assert text.startswith("# HELP agent6_sessions_total ")
    assert 'agent6_verify_attempts_total{outcome="failed"} 1' in text
    assert [p.name for p in out.parent.iterdir()] == ["agent6.prom"]
    assert stat.S_IMODE(out.stat().st_mode) == export.TEXTFILE_MODE


def test_follow_posts_as_the_journal_grows_and_drains_when_told_to_stop(
    repo: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A follow delivers while the run writes, not only at its end; a stop drains the rest."""
    monkeypatch.setattr(export, "FLUSH_S", 0.0)
    monkeypatch.setattr(export, "POLL_S", 0.01)
    ts = fold_tests._ts
    _write_session(repo, "run-a", [{"type": "session.start", "ts": ts(0), "execution_id": "e"}])
    journal = paths.state_dir(repo) / "sessions" / "runs" / "run-a" / "logs.jsonl"
    collector = _Collector()
    stop = threading.Event()
    first_post = threading.Event()
    real_post = collector.post

    def post(url: str, headers: dict[str, str], content: bytes) -> httpx2.Response:
        first_post.set()
        return real_post(url, headers, content)

    def writer() -> None:
        # The first pair is posted before the rest is written, so the follow delivers live.
        with journal.open("a", encoding="utf-8") as fh:
            for i in range(3):
                call = {"type": "tool.call", "ts": ts(i + 1), "name": "f", "call_id": i}
                result = {
                    "type": "tool.result",
                    "ts": ts(i + 1),
                    "name": "f",
                    "ok": True,
                    "call_id": i,
                }
                fh.write(json.dumps(call) + "\n" + json.dumps(result) + "\n")
                fh.flush()
                if i == 0:
                    assert first_post.wait(timeout=5), "nothing was posted for the first pair"
            end = {"type": "session.stop", "ts": ts(9), "reason": "finish_session"}
            fh.write(json.dumps(end) + "\n")
        stop.set()

    thread = threading.Thread(target=writer)
    thread.start()
    with pytest.raises(export.ExportError, match="needs a session id"):
        export.export(repo, _config(), follow=True, post=collector.post)
    report = export.export(
        repo,
        _config(logs="none"),
        session_id="run-a",
        follow=True,
        post=post,
        sleep=collector.sleep,
        should_stop=stop.is_set,
    )
    thread.join(timeout=5)
    assert report.sessions == 1 and report.spans == 4  # three tools and the execution
    assert collector.paths().count("metrics") >= 2  # published with a flush and at the end
    with pytest.raises(export.ExportError, match="no session matches 'run-z'"):
        export.export(repo, _config(), session_id="run-z", post=collector.post)


@pytest.mark.parametrize("metrics", ["otlp", "prometheus"])
@pytest.mark.parametrize("machine", [False, True], ids=["run", "machine"])
def test_a_follow_publishes_metrics_only_when_it_read_an_event(
    repo: pathlib.Path,
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    machine: bool,
    metrics: str,
) -> None:
    """A silent follow published every five seconds, once for each journal of a machine."""
    state = paths.state_dir(repo)
    held = {state / "sessions/runs/demo/logs.jsonl": fold_tests._journal()}
    if machine:
        held = {
            state / "machines/demo/journal.jsonl": machine_tests.journal()[:4],
            state / "machines/demo/states/0003-review/logs.jsonl": machine_tests.worker(),
        }
    for path, rows in held.items():
        path.parent.mkdir(parents=True)
        path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    monkeypatch.setattr(export, "BATCH", 1)  # what the journals hold takes several requests
    textfile = tmp_path / "agent6.prom"
    collector = _Collector()
    now = 0.0
    published: list[float] = []

    def sleep(seconds: float) -> None:
        nonlocal now
        for url, _headers, _body in collector.requests:
            published.extend([now] if url.endswith("/metrics") else [])
        collector.requests.clear()
        if textfile.exists():
            published.append(now)
            textfile.unlink()
        now += seconds

    def stop() -> bool:
        # The last journal grows after a silence, then every journal within one interval.
        for path in {60.0: list(held)[-1:], 62.0: list(held)}.get(now, []):
            with path.open("a") as fh:
                fh.write(json.dumps({"type": "budget.update", "usd_own_calls": now}) + "\n")
        return now == 125.0

    clock = types.SimpleNamespace(monotonic=lambda: now, sleep=sleep, time_ns=time.time_ns)
    monkeypatch.setattr(export, "time", clock)
    export.export(
        repo,
        _config(metrics=metrics, prometheus_file=str(textfile)),
        session_id="demo",
        follow=True,
        post=collector.post,
        should_stop=stop,
    )
    sleep(0.0)
    assert published == [5.0, 60.0, 65.0, 125.0]


def test_a_live_runs_unfinished_work_is_not_sent_as_incomplete(repo: pathlib.Path) -> None:
    """Under a live worker the open spans wait for their end; a dead worker's are sent closed."""
    ts = fold_tests._ts
    rows = [
        {"type": "session.start", "ts": ts(0), "execution_id": "e"},
        {"type": "tool.call", "ts": ts(1), "name": "f", "call_id": 1},
    ]
    _write_session(repo, "run-a", rows)
    session_dir = paths.state_dir(repo) / "sessions" / "runs" / "run-a"
    process.write_worker_pid(session_dir, os.getpid())
    try:
        live = _Collector()
        report = export.export(repo, _config(logs="none", metrics="none"), post=live.post)
    finally:
        process.clear_worker_pid(session_dir)
    assert report.spans == 0 and live.paths() == []
    dead = _Collector()
    report = export.export(repo, _config(logs="none", metrics="none"), post=dead.post)
    assert report.spans == 2 and dead.paths() == ["traces"]
    spans = dead.requests[0][2]["resourceSpans"][0]["scopeSpans"][0]["spans"]
    incomplete = {"key": "agent6.incomplete", "value": {"boolValue": True}}
    assert all(incomplete in s["attributes"] for s in spans)


def _spans(collector: _Collector) -> list[dict[str, Any]]:
    return [
        span
        for url, _, body in collector.requests
        if url.endswith("/traces")
        for span in body["resourceSpans"][0]["scopeSpans"][0]["spans"]
    ]


def test_a_child_exported_without_its_parent_keeps_its_ids(repo: pathlib.Path) -> None:
    """The parent's own export completes the trace: the child already named its root span."""
    ts = fold_tests._ts
    above = [{"session_id": "run-p", "execution_id": "p1"}]
    stop = {"type": "session.stop", "ts": ts(9), "reason": "answered"}
    start = {"type": "session.start", "ts": ts(1)}
    _write_session(repo, "run-p", [{**start, "execution_id": "p1"}, stop])
    _write_session(repo, "run-p-p1-l1", [{**start, "execution_id": "c1", "ancestors": above}, stop])
    config = _config(logs="none", metrics="none")
    sent: list[dict[str, Any]] = []
    for session_id, port in (("run-p-p1-l1", 4318), ("run-p-p1-l1", 4319), ("", 4320)):
        collector = _Collector()
        there = config.model_copy(update={"endpoint": f"http://127.0.0.1:{port}"})
        export.export(repo, there, session_id=session_id, post=collector.post)
        sent += _spans(collector)
    alone, again, *whole = sent
    (child,) = [span for span in whole if "parentSpanId" in span]
    (parent,) = [span for span in whole if "parentSpanId" not in span]
    assert alone == again == child
    assert (alone["traceId"], alone["parentSpanId"]) == (parent["traceId"], parent["spanId"])


@pytest.mark.parametrize("recorded", [True, False], ids=["end recorded", "no end recorded"])
def test_a_background_command_is_sent_once_after_its_ended_execution(
    repo: pathlib.Path, recorded: bool
) -> None:
    """An ended execution closed the fold, so a job that outlived it was never sent."""
    ts = fold_tests._ts
    rows = [
        *fold_tests._backgrounded(),
        {"type": "session.stop", "ts": ts(19), "reason": "answered"},
    ]
    _write_session(repo, "run-a", rows)
    session_dir = paths.state_dir(repo) / "sessions" / "runs" / "run-a"
    config = _config(logs="none", metrics="none")
    job = telemetry_records.SPAN_BACKGROUND_COMMAND
    process.write_worker_pid(session_dir, os.getpid())
    try:
        live = _Collector()
        assert export.export(repo, config, post=live.post).spans == 3
        assert job not in [span["name"] for span in _spans(live)]
    finally:
        process.clear_worker_pid(session_dir)
    if recorded:
        end = {"background_id": "bg1", "state": "exited", "exit_code": 0, "duration_s": None}
        rows.append({"type": "command.ended", "ts": ts(20), **end})
        _write_session(repo, "run-a", rows)
    closed = _Collector()
    assert export.export(repo, config, post=closed.post).spans == 1
    assert [span["name"] for span in _spans(closed)] == [job]
    rows.append({"type": "session.resume", "ts": ts(30), "execution_id": "e2"})
    for _ in range(2):
        again = _Collector()
        export.export(repo, config, post=again.post)
        assert job not in [span["name"] for span in _spans(again)]
        _write_session(repo, "run-a", rows)


@pytest.mark.parametrize("batch", [1, export.BATCH])
@pytest.mark.parametrize("accepted", [True, False])
def test_a_resumed_crash_delivers_each_span_once_per_endpoint(
    repo: pathlib.Path, monkeypatch: pytest.MonkeyPatch, batch: int, accepted: bool
) -> None:
    """A delivered close is not replayed at resume; a refused close gets the journaled end."""
    monkeypatch.setattr(export, "BATCH", batch)
    ts = fold_tests._ts
    crashed = fold_tests._journal()[:3]
    _write_session(repo, "run-a", crashed)
    config = _config(logs="none", metrics="none")
    first = _Collector(statuses=[] if accepted else [401])
    report = export.export(repo, config, post=first.post)
    assert report.spans == (3 if accepted else 0)
    delivered = _spans(first) if accepted else []
    if accepted:
        unchanged = _Collector()
        assert export.export(repo, config, post=unchanged.post).spans == 0
    journal = paths.state_dir(repo) / "sessions" / "runs" / "run-a" / "logs.jsonl"
    with journal.open("a") as fh:
        fh.write(
            json.dumps({"type": "session.resume", "ts": ts(100), "execution_id": "e2", "turn": 2})
            + "\n"
        )
        fh.write(
            json.dumps(
                {
                    "type": "session.stop",
                    "ts": ts(120),
                    "reason": "finish_session",
                    "verification": "passed",
                }
            )
            + "\n"
        )
    resumed = _Collector()
    export.export(repo, config, post=resumed.post)
    delivered.extend(_spans(resumed))
    ids = [s["spanId"] for s in delivered]
    assert len(ids) == len(set(ids)) == 5
    interrupted = [
        s for s in delivered if s["startTimeUnixNano"] == str(telemetry_records.event_ns(ts(0)))
    ]
    assert len(interrupted) == 1
    end = ts(1) if accepted else ts(100)
    assert interrupted[0]["endTimeUnixNano"] == str(telemetry_records.event_ns(end))
    again = _Collector()
    assert export.export(repo, config, post=again.post).spans == 0
    elsewhere = _Collector()
    other = config.model_copy(update={"endpoint": "http://127.0.0.1:4319"})
    assert export.export(repo, other, post=elsewhere.post).spans == 5
    assert len({s["spanId"] for s in _spans(elsewhere)}) == 5


@pytest.mark.parametrize("closed", [False, True])
def test_legacy_cursors_keep_their_offset_and_close_marker(
    repo: pathlib.Path, closed: bool
) -> None:
    """An offset with an optional closed word needs no additional cursor fields."""
    import hashlib

    rows = fold_tests._journal()[:3]
    size = _write_session(repo, "run-a", rows)
    config = _config(logs="none", metrics="none")
    key = hashlib.sha256(config.endpoint.encode()).hexdigest()[:16]
    cursor = paths.state_dir(repo) / "telemetry" / key / "run-a.traces.offset"
    cursor.parent.mkdir(parents=True)
    cursor.write_text(f"{size}{' closed' if closed else ''}\n")
    collector = _Collector()
    assert export.export(repo, config, post=collector.post).spans == (0 if closed else 3)
    assert cursor.read_text().split()[:2] == [str(size), "closed"]


@pytest.mark.parametrize("machine", [True, False])
def test_a_journal_that_replaced_another_exports_from_its_start(
    repo: pathlib.Path, machine: bool
) -> None:
    """A cursor skips nothing in a journal that replaced the one it measured, shorter or longer.

    `machine run --restart` starts a fresh journal under the id of the instance it archives.
    """
    where = "machines/demo/journal.jsonl" if machine else "sessions/runs/run-a/logs.jsonl"
    journal = paths.state_dir(repo) / where
    journal.parent.mkdir(parents=True)
    first, *rest = machine_tests.journal() if machine else fold_tests._journal()
    config = _config(logs="none", metrics="none")
    sizes: list[int] = []
    sent: list[int] = []
    whole: list[int] = []
    trace_ids: set[str] = set()
    span_ids: set[str] = set()
    for day, rows in ((1, rest), (2, rest[-1:]), (3, [*rest[:1], *rest])):
        started = {**first, "ts": f"2026-07-0{day}T00:00:00+00:00"}
        journal.write_text("".join(json.dumps(row) + "\n" for row in [started, *rows]))
        sizes.append(journal.stat().st_size)
        collector = _Collector()
        sent.append(export.export(repo, config, post=collector.post).spans)
        if machine:
            for _, _, body in collector.requests:
                spans = body["resourceSpans"][0]["scopeSpans"][0]["spans"]
                traces = {s["traceId"] for s in spans}
                states = {s["spanId"] for s in spans}
                assert traces.isdisjoint(trace_ids) and states.isdisjoint(span_ids)
                trace_ids.update(traces)
                span_ids.update(states)
        # An endpoint with no cursor takes the whole journal.
        fresh = config.model_copy(update={"endpoint": f"http://127.0.0.1:{4320 + day}"})
        whole.append(export.export(repo, fresh, post=_Collector().post).spans)
    assert sizes[1] < sizes[0] < sizes[2]
    assert sent == whole and all(sent)


@pytest.mark.parametrize("selected", ["", "demo"])
def test_machine_exports_parent_workers_and_do_not_double_count_spend(
    repo: pathlib.Path, selected: str
) -> None:
    """Machine discovery includes worker journals under their state, with separate cursors."""
    root = paths.state_dir(repo) / "machines" / "demo"
    state = root / "states" / "0003-review"
    state.mkdir(parents=True)
    (root / "journal.jsonl").write_text(
        "".join(json.dumps(e) + "\n" for e in machine_tests.journal())
    )
    (state / "logs.jsonl").write_text("".join(json.dumps(e) + "\n" for e in machine_tests.worker()))
    collector = _Collector()
    report = export.export(repo, _config(), session_id=selected, post=collector.post)
    assert report.spans == 7
    spans = [
        s
        for url, _, body in collector.requests
        if url.endswith("/traces")
        for s in body["resourceSpans"][0]["scopeSpans"][0]["spans"]
    ]
    review = next(
        s
        for s in spans
        if {"key": "agent6.machine.state", "value": {"stringValue": "review"}} in s["attributes"]
    )
    execution = next(s for s in spans if s["name"] == "invoke_agent")
    call = next(s for s in spans if s["name"].startswith("chat "))
    assert execution["parentSpanId"] == review["spanId"]
    assert call["parentSpanId"] == execution["spanId"]
    assert execution["traceId"] == call["traceId"] == review["traceId"]
    metrics = collector.requests[-1][2]["resourceMetrics"][0]["scopeMetrics"][0]["metrics"]
    cost = next(m for m in metrics if m["name"] == "agent6_cost_usd_total")
    assert sum(p["asDouble"] for p in cost["sum"]["dataPoints"]) == 0.25
    tokens = next(m for m in metrics if m["name"] == "agent6_tokens_total")
    assert sum(p["asDouble"] for p in tokens["sum"]["dataPoints"]) == 1200
    again = _Collector()
    report = export.export(repo, _config(), session_id=selected, post=again.post)
    assert (report.spans, report.logs) == (0, 0)
    assert again.paths() == ["metrics"]


def test_merged_readings_keep_the_newest_not_the_last_written_session(
    repo: pathlib.Path,
) -> None:
    """A session that wrote last but read the plan first hid the other session's newer reading."""
    ts = fold_tests._ts

    def reading(at: int, used: int, *, partial: bool) -> dict[str, Any]:
        return {
            "type": "budget.update",
            "ts": ts(at),
            "usd_total": 0.0,
            "usd_own_calls": 0.0,
            "usd_partial": partial,
            "account": {"provider": "p", "used_percent": used},
        }

    start = {"type": "session.start", "ts": ts(0), "execution_id": "e"}
    _write_session(repo, "older", [start, reading(600, 40, partial=True)])
    _write_session(repo, "newer", [start, reading(900, 70, partial=False)])
    later = {"type": "tool.call", "ts": ts(1200), "turn": 1, "name": "read_file", "call_id": "c"}
    with (paths.state_dir(repo) / "sessions" / "runs" / "older" / "logs.jsonl").open("a") as log:
        log.write(json.dumps(later) + "\n")
    runs = paths.state_dir(repo) / "sessions" / "runs"
    os.utime(runs / "newer" / "logs.jsonl", (1, 1))
    lines = export.prometheus_text(repo).splitlines()
    assert 'agent6_plan_used_ratio{provider="p"} 0.7' in lines


def test_a_cached_plan_reading_journaled_again_keeps_the_time_it_was_read(
    repo: pathlib.Path,
) -> None:
    """A session's cached reading, journaled again later, hid another session's newer reading."""
    runs = paths.state_dir(repo) / "sessions" / "runs"
    older, newer = (
        agent6_budget.BudgetTracker(max_usd=-1, max_tokens_fallback=-1, max_plan_points=-1)
        for _ in range(2)
    )
    older_sink = event_log.EventSink(runs / "older" / "logs.jsonl")
    newer_sink = event_log.EventSink(runs / "newer" / "logs.jsonl")
    for sink in (older_sink, newer_sink):
        sink.emit(journal.SessionStart(user_task="t", mode="run", execution_id="e"))
    plan = budget_usage.PlanUsage.single
    older.record_plan_preflight("p", plan(40, 300, 0, observed_ns=1_000_000_000))
    budget_events.emit_budget_update(older, older_sink.emit)
    newer.record_plan_preflight("p", plan(70, 300, 0, observed_ns=2_000_000_000))
    budget_events.emit_budget_update(newer, newer_sink.emit)
    budget_events.emit_budget_update(older, older_sink.emit)
    lines = export.prometheus_text(repo).splitlines()
    assert 'agent6_plan_used_ratio{provider="p"} 0.7' in lines


def test_an_older_sessions_unpriced_spend_keeps_the_merged_cost_partial(
    repo: pathlib.Path,
) -> None:
    """The summed cost is a floor while any session's newest reading has unpriced spend."""
    ts = fold_tests._ts

    def reading(at: int, *, partial: bool) -> dict[str, Any]:
        return {"type": "budget.update", "ts": ts(at), "usd_total": 0.1, "usd_partial": partial}

    start = {"type": "session.start", "ts": ts(0), "execution_id": "e"}
    _write_session(repo, "older", [start, reading(600, partial=True)])
    _write_session(repo, "newer", [start, reading(900, partial=False)])
    assert "agent6_cost_partial 1" in export.prometheus_text(repo).splitlines()
    _write_session(repo, "older", [start, reading(600, partial=True), reading(700, partial=False)])
    assert "agent6_cost_partial 0" in export.prometheus_text(repo).splitlines()


def test_a_booked_partial_spend_keeps_the_machine_cost_partial(
    repo: pathlib.Path,
) -> None:
    """A later worker's exact reading does not clear an earlier attempt's unpriced spend."""
    ts = fold_tests._ts

    def step(seq: int, at: int, *, partial: bool) -> dict[str, Any]:
        fact = {"kind": "agent", "outcome": "ok", "usd_own_calls": 0.1, "usd_partial": partial}
        return {"type": "step", "ts": ts(at), "seq": seq, "state": "s", "fact": fact}

    root = paths.state_dir(repo) / "machines" / "demo"
    worker = root / "states" / "0001-s"
    worker.mkdir(parents=True)
    rows = [
        {"type": "machine.begin", "ts": ts(0), "machine": "demo", "version": 1},
        step(0, 1, partial=True),
        step(1, 3, partial=False),
    ]
    (root / "journal.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    rows = [
        {"type": "session.start", "ts": ts(2), "execution_id": "worker"},
        {"type": "budget.update", "ts": ts(2), "usd_own_calls": 0.1, "usd_partial": False},
    ]
    (worker / "logs.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    assert "agent6_cost_partial 1" in export.prometheus_text(repo).splitlines()


def test_a_settled_childs_spend_is_exported_once(repo: pathlib.Path) -> None:
    """A parent's budget rows include its settled child, whose own journal is exported too."""
    runs = paths.state_dir(repo) / "sessions" / "runs"

    def started(session_id: str, usd: float) -> tuple[agent6_budget.BudgetTracker, pathlib.Path]:
        tracker = agent6_budget.BudgetTracker(
            max_usd=-1, max_tokens_fallback=-1, max_plan_points=-1
        )
        tracker.record(
            route=kinds.ModelRoute("p", "m"),
            input_tokens=1,
            output_tokens=1,
            cache_read_tokens=0,
            cache_write_tokens=0,
            cost_usd=usd,
        )
        log = runs / session_id / "logs.jsonl"
        sink = event_log.EventSink(log)
        sink.emit(journal.SessionStart(user_task="t", mode="run", execution_id="e1"))
        budget_events.emit_budget_update(tracker, sink.emit)
        return tracker, log

    _child, child_log = started("child", 0.30)
    parent, parent_log = started("parent", 0.20)
    usage = child_results.child_usage(child_log.parent)
    assert usage is not None and usage.usd == pytest.approx(0.30)
    budget_children.settle_child(parent, "child", usage)
    budget_events.emit_budget_update(parent, event_log.EventSink(parent_log).emit)
    # The parent's own views keep the child's spend.
    assert session_log.scan_session_log(parent_log).budget.session.usd == pytest.approx(0.50)
    lines = export.prometheus_text(repo).splitlines()
    cost = next(line for line in lines if line.startswith("agent6_cost_usd_total "))
    assert float(cost.split()[1]) == pytest.approx(0.50)


def test_observers_of_one_credit_drop_do_not_export_or_settle_two_dollars(
    repo: pathlib.Path,
) -> None:
    """Parent and child see the same $10 to $9 drop, without any priced calls."""
    runs = paths.state_dir(repo) / "sessions" / "runs"
    trackers = [
        agent6_budget.BudgetTracker(max_usd=2, max_tokens_fallback=-1, max_plan_points=-1)
        for _ in range(2)
    ]
    parent, child = trackers
    sinks = [event_log.EventSink(runs / name / "logs.jsonl") for name in ("parent", "child")]
    for sink in sinks:
        sink.emit(journal.SessionStart(user_task="t", mode="run", execution_id="e1"))
    for balance in ("$10", "$9"):
        for tracker, sink in zip(trackers, sinks, strict=True):
            tracker.record_plan_preflight(
                "p",
                budget_usage.PlanUsage.single(
                    20, 300, 0, has_credits=True, credits_balance=balance
                ),
            )
            budget_events.emit_budget_update(tracker, sink.emit)
    assert child.estimate_usd()[0] == 1
    usage = child_results.child_usage(runs / "child")
    assert usage is not None
    budget_children.settle_child(parent, "child", usage)
    budget_events.emit_budget_update(parent, sinks[0].emit)
    assert parent.available().usd == 1
    parent.check()
    lines = export.prometheus_text(repo).splitlines()
    costs = [float(line.split()[1]) for line in lines if line.startswith("agent6_cost_usd_total ")]
    assert sum(costs) == 0


def test_machine_follow_discovers_workers_before_the_next_transition(
    repo: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A worker's records go out while the supervisor journal is idle."""
    monkeypatch.setattr(export, "FLUSH_S", 0.0)
    monkeypatch.setattr(export, "POLL_S", 0.0)
    root = paths.state_dir(repo) / "machines" / "demo"
    root.mkdir(parents=True)
    journal = root / "journal.jsonl"
    rows = machine_tests.journal()
    journal.write_text("".join(json.dumps(e) + "\n" for e in rows[:4]))
    collector = _Collector()
    polls = 0

    def stop() -> bool:
        nonlocal polls
        polls += 1
        if polls == 2:
            state = root / "states" / "0003-review"
            state.mkdir(parents=True)
            (state / "logs.jsonl").write_text(
                "".join(json.dumps(e) + "\n" for e in machine_tests.worker())
            )
        if polls == 3:
            assert "gen_ai.operation.name" in json.dumps(collector.requests)
            with journal.open("a") as fh:
                fh.write("".join(json.dumps(e) + "\n" for e in rows[4:]))
            return True
        return False

    process.write_worker_pid(root, os.getpid())
    try:
        report = export.export(
            repo, _config(), session_id="demo", follow=True, post=collector.post, should_stop=stop
        )
    finally:
        process.clear_worker_pid(root)
    assert report.spans == 7


def test_retry_after_reads_seconds_and_http_dates() -> None:
    assert export.retry_after_s("7") == 7.0
    soon = datetime.datetime.now(datetime.UTC) + datetime.timedelta(seconds=30)
    delay = export.retry_after_s(soon.strftime("%a, %d %b %Y %H:%M:%S GMT"))
    assert delay is not None and 25.0 <= delay <= 30.0
    assert export.retry_after_s("later") is None and export.retry_after_s(None) is None


def test_a_machine_overlay_may_not_select_an_export() -> None:
    """An authored machine picks neither host egress nor content capture: operator-only."""
    from agent6.machine import schema

    refusal = schema.protected_overlay_key_error("telemetry.endpoint")
    assert refusal is not None and "telemetry" in refusal and "operator-only" in refusal
    assert schema.protected_overlay_key_error("telemetry.capture", "review") is not None


def test_the_cli_refuses_an_unselected_export_and_names_a_missing_header_secret(
    repo: pathlib.Path,
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """The command says what to set, where a header's value is missing, and what it delivered."""
    monkeypatch.chdir(repo)
    _write_session(repo, "run-a", fold_tests._journal())
    nothing = tmp_path / "nothing.toml"
    nothing.write_text("[telemetry]\n", encoding="utf-8")
    assert entry.main(["--config", str(nothing), "telemetry", "export"]) == 2
    assert "nothing is selected" in capsys.readouterr().err
    secretless = tmp_path / "otlp.toml"
    secretless.write_text(
        '[telemetry]\ntraces = "otlp"\nendpoint = "https://collector.example"\n'
        'headers = ["Authorization"]\n',
        encoding="utf-8",
    )
    assert entry.main(["--config", str(secretless), "telemetry", "export"]) == 2
    assert "[telemetry.headers]" in capsys.readouterr().err
    out = tmp_path / "agent6.prom"
    textfile = tmp_path / "prom.toml"
    textfile.write_text(
        f'[telemetry]\nmetrics = "prometheus"\nprometheus_file = "{out}"\n', encoding="utf-8"
    )
    assert entry.main(["--config", str(textfile), "telemetry", "export"]) == 0
    assert f"metrics written to {out}" in capsys.readouterr().out
    assert out.read_text(encoding="utf-8").startswith("# HELP ")


@pytest.fixture
def named(repo: pathlib.Path, monkeypatch: pytest.MonkeyPatch) -> pathlib.Path:
    """Return the state directory of a repository with four sessions and eight machines."""
    monkeypatch.chdir(repo)
    for session_id in ("calm-fox-A", "calm-owl-B", "boss-C", "boss-C-p1-l1"):
        _write_session(repo, session_id, fold_tests._journal())
    state = paths.state_dir(repo)
    for name in ("nightly", "release", "release-notes", *(f"bot-{i}" for i in range(6, 0, -1))):
        journal_path = state / "machines" / name / "journal.jsonl"
        journal_path.parent.mkdir(parents=True)
        journal_path.write_text(
            "".join(json.dumps(row) + "\n" for row in machine_tests.journal()), encoding="utf-8"
        )
    return state


@pytest.mark.parametrize(
    ("query", "picked"),
    [
        ("calm-f", "calm-fox-A"),
        ("boss-C", "boss-C"),
        ("bos", "boss-C"),
        ("boss-C-p", "boss-C-p1-l1"),
        ("nightly", "nightly"),
        ("night", "nightly"),
        ("release", "release"),
        ("release-", "release-notes"),
    ],
)
def test_an_export_takes_an_id_as_the_other_commands_do(
    named: pathlib.Path, repo: pathlib.Path, query: str, picked: str
) -> None:
    """`bos` was called ambiguous: a child's id extends its parent's."""
    assert [d.name for d in export._session_dirs(repo, query)] == [picked]


@pytest.mark.usefixtures("named")
@pytest.mark.parametrize(
    ("query", "scope"),
    [
        ("calm-fox-A", "calm-fox-A"),
        ("calm-f", "calm-fox-A"),
        ("bos", "boss-C"),
        ("nightly", "nightly"),
        ("night", "nightly"),
        ("", "repository"),
    ],
)
def test_a_prefix_and_the_full_id_export_one_series(
    repo: pathlib.Path, query: str, scope: str
) -> None:
    """The scope was the id as typed, so one session's metrics were two cumulative series."""
    collector = _Collector()
    export.export(repo, _config(), session_id=query, post=collector.post, sleep=collector.sleep)
    assert {"traces", "metrics"} <= set(collector.paths())
    assert {
        attribute["value"]["stringValue"]
        for _url, _headers, body in collector.requests
        for (signal_body,) in body.values()
        for attribute in signal_body["resource"]["attributes"]
        if attribute["key"] == "agent6.export.scope"
    } == {scope}


@pytest.mark.parametrize(
    ("query", "said"),
    [
        ("calm", "run id 'calm' is ambiguous (2 matches): runs/calm-fox-A, runs/calm-owl-B"),
        (
            "nosuch",
            "no session matches 'nosuch' (looked under {state})."
            " `agent6 sessions` lists this repository's sessions.",
        ),
        ("rel", "machine 'rel' is ambiguous (2 matches): release, release-notes"),
        (
            "bot",
            "machine 'bot' is ambiguous (6 matches): bot-1, bot-2, bot-3, bot-4, bot-5",
        ),
    ],
)
def test_an_unknown_and_an_ambiguous_id_are_two_refusals(
    named: pathlib.Path, capsys: pytest.CaptureFixture[str], query: str, said: str
) -> None:
    """Both read `no session 'ID' in this repository, or the id is ambiguous`."""
    config = named.parent / "prom.toml"
    config.write_text(
        f'[telemetry]\nmetrics = "prometheus"\nprometheus_file = "{named.parent}/a.prom"\n',
        encoding="utf-8",
    )
    assert entry.cli_main(["--config", str(config), "telemetry", "export", query]) == 2
    assert capsys.readouterr() == ("", f"ERROR: {said.format(state=named)}\n")


def _no_handler(_signum: int, _handler: object) -> None:
    """Leave the test process's own signal handlers in place."""


@pytest.mark.parametrize("follow", [False, True], ids=["once", "follow"])
@pytest.mark.parametrize(
    ("held", "reason"),
    [
        ("node/sub/agent6.prom/x", "Is a directory"),
        ("node/sub", "File exists"),
        ("node", "Not a directory"),
    ],
    ids=["a folder at the path", "its folder is a file", "a file above its folder"],
)
def test_a_textfile_that_cannot_be_written_is_an_error_and_no_crash(
    repo: pathlib.Path,
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    held: str,
    reason: str,
    follow: bool,
) -> None:
    """It printed `unexpected IsADirectoryError`, the path of a traceback and "report it"."""
    monkeypatch.chdir(repo)
    monkeypatch.setattr(export, "FLUSH_S", 0.0)
    monkeypatch.setattr(export, "POLL_S", 0.0)
    monkeypatch.setattr(signal, "signal", _no_handler)
    _write_session(repo, "run-a", fold_tests._journal())
    out = tmp_path / "node" / "sub" / "agent6.prom"
    (tmp_path / held).parent.mkdir(parents=True, exist_ok=True)
    (tmp_path / held).write_text("", encoding="utf-8")
    config = tmp_path / "prom.toml"
    config.write_text(
        f'[telemetry]\nmetrics = "prometheus"\nprometheus_file = "{out}"\n', encoding="utf-8"
    )
    argv = ["--config", str(config), "telemetry", "export"]
    assert entry.cli_main([*argv, *(["run-a", "--follow"] if follow else [])]) == 1
    assert capsys.readouterr() == (
        "",
        f"ERROR: telemetry.prometheus_file: cannot write {out}: {reason}\n",
    )
    assert not list(tmp_path.rglob("*.tmp"))

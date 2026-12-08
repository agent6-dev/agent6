from __future__ import annotations

import hashlib
import json
import pathlib
from typing import Any
from unittest import mock

import httpx2
import pytest
from bench.review import recordings, replay, scoring

from agent6 import kinds
from agent6.prompts import review
from agent6.providers import provider_calls, provider_types, transport
from tests import review_replay_env as env


def finding(category: str, title: str, detail: str, severity: str = "block") -> dict[str, Any]:
    return {
        "category": category,
        "title": title,
        "detail": detail,
        "location": {"path": "schema.py", "side": "head", "start_line": 7, "end_line": 7},
        "severity": severity,
    }


def answer(*findings: dict[str, Any], summary: str = "") -> str:
    return json.dumps({"summary": summary, "findings": findings})


@pytest.fixture
def responses_config(tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch) -> pathlib.Path:
    monkeypatch.chdir(tmp_path)
    config = tmp_path / "provider.toml"
    config.write_text(
        '[models.default]\nmodel = "p/other"\neffort = "low"\n[providers.p]\n'
        'backend = "responses"\nbase_url = "https://scripted.invalid/v1"\nauth_style = "none"\n'
    )
    return config


def test_cli_replays_one_call_per_arm_and_reports_only_comparable_pairs(
    tmp_path: pathlib.Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
    responses_config: pathlib.Path,
) -> None:
    """Score the public command using actual provider request bodies but no network."""
    state = tmp_path / "state"
    second = "beta\tcopy\nrow\x01\u202e"
    for sid in ("alpha", second):
        env.record_review(state, sid, env.responses_body())

    reader = finding("security", "Metadata exposed", "An unauthenticated client can read the row.")
    bug = finding("data-loss", "Loses zero", "Zero becomes null.")
    warning = finding("style", "Wrap line", "Long line.", "warn")
    both = answer(reader, warning, bug)
    changed = {**reader, "title": "Row visible", "detail": "Reader: an API client."}
    tool = {"type": "function_call", "call_id": "x", "name": "run_command", "arguments": "{}"}
    # Odd pairs: recorded then tree. Even pairs: tree then recorded.
    script = iter(
        [
            both,
            answer(changed),
            answer(),
            both,
            [tool],
            both,
            answer(),
            answer(),
            "{broken",
            answer(),
            "capped",
            answer(),
        ]
    )
    requests: list[dict[str, Any]] = []

    def post(
        url: str, *, headers: dict[str, str], content: bytes, timeout: float
    ) -> httpx2.Response:
        assert url == "https://scripted.invalid/v1/responses"
        requests.append(json.loads(content))
        item = next(script)
        output = (
            item
            if isinstance(item, list)
            else [
                {
                    "type": "message",
                    "role": "assistant",
                    "content": [{"type": "output_text", "text": item}],
                }
            ]
        )
        reply: dict[str, Any] = {
            "status": "completed",
            "output": output,
            "usage": {"input_tokens": 18, "output_tokens": 9},
        }
        if item == "capped":
            reply.update(status="incomplete", incomplete_details={"reason": "max_output_tokens"})
        return httpx2.Response(200, json=reply)

    monkeypatch.setattr(transport, "http_post", post)
    sink = mock.Mock(wraps=replay.provider_types.TranscriptSink)
    monkeypatch.setattr(replay.provider_types, "TranscriptSink", sink)
    assert (
        replay.main(
            [
                str(state),
                "--config",
                str(responses_config),
                "--model",
                "p/selected",
                "--effort",
                "high",
                "-n",
                "3",
            ]
        )
        == 0
    )
    sink.assert_not_called()
    out, table = capsys.readouterr()
    rows = [json.loads(line) for line in out.splitlines()]
    assert len(rows) == len(requests) == 12
    for sent, row in zip(requests, rows, strict=True):
        assert sent["instructions"] == (
            env.SYSTEM
            if row["arm"] == "recorded"
            else review.panel_prompt("security", max_turns=7, commands=True)
        )
        for field in ("input", "tools", "max_output_tokens", "temperature"):
            assert sent[field] == env.responses_body()[field]
        assert row["system_sha256"] == hashlib.sha256(sent["instructions"].encode()).hexdigest()
        assert sent["model"] == "selected" and sent["reasoning"]["effort"] == "high"
        assert row["model"] == "p/selected" and row["requested_effort"] == "high"
    assert [r["repeat"] for r in rows] == [1, 1, 2, 2, 3, 3] * 2
    assert {r["session"] for r in rows[:6]} == {"alpha"}
    assert {r["session"] for r in rows[6:]} == {second}
    assert [r["outcome"] for r in rows[4:6]] == ["asked for a tool", "block"]
    assert rows[4]["tools_requested"] == ["run_command"]
    assert rows[8]["outcome"] == "invalid reply" and rows[10]["outcome"] == "truncated"
    blocks = rows[0]["blocks"]
    assert [(b["category"], b["names_reader"]) for b in blocks] == [
        ("security", True),
        ("data-loss", False),
    ]
    assert blocks[0]["reader_evidence"] and blocks[0]["detail"] == reader["detail"]
    assert "alpha\trecorded\tblock=2, asked for a tool=1" in table
    assert "alpha\ttree\tblock=2, pass=1" in table
    assert "data-loss=2, security=2" in table
    assert "compared pairs\tverdict changes\tblocks kept\tblocks lost" in table
    label = json.dumps(second)
    assert second not in table and f"{label}\trecorded\t" in table and f"{label}\ttree\t" in table
    assert "alpha\t2/3\t1\t1\t3" in table and f"{label}\t1/3\t0\t0\t0" in table
    assert "Reviews whose verdict changed: 1/2; blocks kept: 1; blocks lost: 3" in table


def test_no_recordings_fail_before_calling_the_provider(
    tmp_path: pathlib.Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert replay.main([str(tmp_path), "--model", "p/model", "--effort", "default"]) != 0
    out, err = capsys.readouterr()
    assert not out and "no finished panel reviewers" in err


@pytest.mark.parametrize("backend", ["anthropic", "openai", "responses"])
def test_no_tools_changes_only_tool_choice_on_both_arms(
    tmp_path: pathlib.Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
    backend: str,
) -> None:
    """Forbidding calls keeps the recorded schemas and does not steer either prompt."""
    monkeypatch.chdir(tmp_path)
    config = tmp_path / "provider.toml"
    config.write_text(
        '[models.default]\nmodel = "p/source-model"\n[providers.p]\n'
        f'backend = "{backend}"\nbase_url = "https://scripted.invalid/v1"\nauth_style = "none"\n'
    )
    tool = {"name": "run_command", "description": "Recorded command description."}
    messages = [{"role": "user", "content": text} for text in (env.OPENING, env.NOTICE)]
    usage = {"input_tokens": 18, "output_tokens": 9}
    sampling = {"model": "source-model", "temperature": 0.25, "max_tokens": 4321}
    if backend == "anthropic":
        cache = {"cache_control": {"type": "ephemeral"}}
        opening = {
            **sampling,
            "system": [{"type": "text", "text": env.SYSTEM, **cache}],
            "messages": messages,
            "tools": [{**tool, "input_schema": env.SCHEMA, **cache}],
        }
        reply = {
            "content": [{"type": "text", "text": answer()}],
            "stop_reason": "end_turn",
            "usage": usage,
        }
    elif backend == "openai":
        opening = {
            **sampling,
            "messages": [{"role": "system", "content": env.SYSTEM}, *messages],
            "tools": [{"type": "function", "function": {**tool, "parameters": env.SCHEMA}}],
        }
        text = answer(summary="A verdict can quote <function=run_command></function>.")
        reply = {
            "choices": [
                {"message": {"role": "assistant", "content": text}, "finish_reason": "stop"}
            ],
            "usage": {"prompt_tokens": 18, "completion_tokens": 9},
        }
    else:
        opening = env.responses_body()
        message = {"type": "message", "content": [{"type": "output_text", "text": answer()}]}
        reply = {"status": "completed", "output": [message], "usage": usage}
    env.record_review(tmp_path, "first", opening)
    requests: list[dict[str, Any]] = []

    def post(url: str, *, content: bytes, **kwargs: Any) -> httpx2.Response:
        requests.append(json.loads(content))
        return httpx2.Response(200, json=reply)

    monkeypatch.setattr(transport, "http_post", post)
    effort = "low" if backend == "responses" else "default"
    args = [str(tmp_path), "--config", str(config), "--model", "p/source-model", "--effort", effort]
    assert replay.main(args) == 0
    assert replay.main([*args, "--no-tools"]) == 0
    recorded, tree, no_tools_recorded, no_tools_tree = requests
    assert recorded == opening
    assert tree["tools"] == opening["tools"]
    for normal, forced in ((recorded, no_tools_recorded), (tree, no_tools_tree)):
        assert forced == {
            **normal,
            "tool_choice": {"type": "none"} if backend == "anthropic" else "none",
        }
    rows = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    assert [r["tool_choice"] for r in rows] == ["auto", "auto", "none", "none"]
    default = "asked for a tool" if backend == "openai" else "pass"
    assert [r["outcome"] for r in rows] == [default, default, "pass", "pass"]


@pytest.mark.parametrize(
    "part",
    ["sessions", "reviewers", "child", "completion", "transcripts", "opening", "objects", "object"],
)
def test_a_link_in_copied_state_stops_replay_before_any_call(
    tmp_path: pathlib.Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
    responses_config: pathlib.Path,
    part: str,
) -> None:
    """A later review cannot draw on files outside the selected copy."""
    state = tmp_path / "copy"
    env.record_review(state, "first", env.responses_body())
    child = env.record_review(state, "second", env.responses_body())
    opening = sorted(child.transcripts_dir.glob("*.json"))[1]
    digest = json.loads(opening.read_text())["request"]["body"]["instructions"]["$object"]
    path = {
        "sessions": state / "sessions",
        "reviewers": child.session_dir.parent,
        "child": child.session_dir,
        "completion": child.session_dir / "completion.json",
        "transcripts": child.transcripts_dir,
        "opening": opening,
        "objects": child.objects_dir,
        "object": child.objects_dir / f"{digest}.json",
    }[part]
    source = path.rename(tmp_path / "fixture-source")
    path.symlink_to(source, target_is_directory=source.is_dir())
    monkeypatch.setattr(
        transport, "http_post", mock.Mock(side_effect=AssertionError("unexpected call"))
    )

    code = replay.main(
        [str(state), "--config", str(responses_config), "--model", "p/m", "--effort", "default"]
    )
    out, err = capsys.readouterr()
    assert code == 1 and not out
    assert "symlink" in err and str(path.relative_to(state)) in err


def test_cli_refuses_a_reasoning_override_before_spending(
    tmp_path: pathlib.Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
    responses_config: pathlib.Path,
) -> None:
    """A Responses body override would send low while the experiment requests high."""
    env.record_review(tmp_path, "first", env.responses_body())
    with responses_config.open("a") as file:
        file.write('[providers.p.extra_body.reasoning]\neffort = "low"\n')
    sent: list[str] = []

    def post(url: str, *, content: bytes, **kwargs: Any) -> httpx2.Response:
        sent.append(json.loads(content)["reasoning"]["effort"])
        message = {"type": "message", "content": [{"type": "output_text", "text": answer()}]}
        return httpx2.Response(
            200,
            json={
                "status": "completed",
                "output": [message],
                "usage": {"input_tokens": 18, "output_tokens": 9},
            },
        )

    monkeypatch.setattr(transport, "http_post", post)
    code = replay.main(
        [str(tmp_path), "--config", str(responses_config), "--model", "p/m", "--effort", "high"]
    )
    out, err = capsys.readouterr()
    assert not sent, f"sent {sent}; calls: {out}"
    assert code == 1 and not out
    assert "extra_body.reasoning.effort" in err and "--effort" in err


def test_cli_replays_beside_an_extra_body_key_that_leaves_the_effort(
    tmp_path: pathlib.Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
    responses_config: pathlib.Path,
) -> None:
    """`extra_body.reasoning.summary`, which leaves the effort to `--effort`, refused a replay."""
    env.record_review(tmp_path, "first", env.responses_body())
    with responses_config.open("a") as file:
        file.write('[providers.p.extra_body.reasoning]\nsummary = "detailed"\n')
    sent: list[dict[str, Any]] = []

    def post(url: str, *, content: bytes, **kwargs: Any) -> httpx2.Response:
        sent.append(json.loads(content)["reasoning"])
        message = {"type": "message", "content": [{"type": "output_text", "text": answer()}]}
        return httpx2.Response(
            200,
            json={
                "status": "completed",
                "output": [message],
                "usage": {"input_tokens": 18, "output_tokens": 9},
            },
        )

    monkeypatch.setattr(transport, "http_post", post)
    code = replay.main(
        [str(tmp_path), "--config", str(responses_config), "--model", "p/m", "--effort", "high"]
    )
    _, err = capsys.readouterr()
    assert code == 0, err
    assert sent and all(r == {"effort": "high", "summary": "detailed"} for r in sent)


def test_a_provider_failure_leaves_a_call_record_not_a_pass(
    tmp_path: pathlib.Path, capsys: pytest.CaptureFixture[str]
) -> None:
    env.record_review(tmp_path, "first", env.responses_body())
    provider = mock.Mock(spec=provider_calls.Provider)
    provider.call.side_effect = provider_types.ProviderError("service unavailable")
    settings = kinds.ModelSettings(kinds.ModelRoute("p", "chosen"))
    with pytest.raises(provider_types.ProviderError, match="service unavailable"):
        replay.replay(recordings.read_reviews(tmp_path), provider, settings=settings, repeats=2)
    row = json.loads(capsys.readouterr().out)
    assert (row["arm"], row["repeat"], row["verdict"]) == ("recorded", 1, None)
    assert row["outcome"] == "call failed" and row["error"] == "service unavailable"
    assert provider.call.call_count == 1


def test_cli_displays_a_gateway_error_as_text(
    tmp_path: pathlib.Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
    responses_config: pathlib.Path,
) -> None:
    env.record_review(tmp_path, "first", env.responses_body())
    failure = mock.Mock(return_value=httpx2.Response(400, text="bad\x01 request"))
    monkeypatch.setattr(transport, "http_post", failure)
    args = [str(tmp_path), "--config", str(responses_config), "--model", "p/m", "--effort", "high"]
    assert replay.main([*args, "--no-tools"]) == 1
    out, err = capsys.readouterr()
    row = json.loads(out)
    assert row["outcome"] == "call failed" and row["tool_choice"] == "none"
    assert "bad request" in err and "\x01" not in err


@pytest.mark.parametrize(
    "reader",
    [
        "A caller can read it",
        "Reader: unknown",
        "Reader: `unknown`",
        "Attacker: ` none `",
        "Consumer: `unspecified`",
        "No reader named",
    ],
)
def test_generic_reader_mentions_do_not_name_one(reader: str) -> None:
    assert scoring.reader_evidence(reader) is None


def test_a_code_span_can_name_a_reader() -> None:
    assert scoring.reader_evidence("Reader: `build bot`") == "Reader: `build bot`"


def test_table_escapes_nonprinting_labels_without_changing_the_reply(
    capsys: pytest.CaptureFixture[str],
) -> None:
    label = "Time\u200bzone"
    reply = scoring.score(
        provider_types.ProviderResponse(
            answer(finding(label, "Offset", "Lost")), (), "stop", 1, 1, 0, 0
        )
    )
    scoring.print_table({"review": [{"recorded": reply, "tree": reply}]})
    assert reply.blocks[0].category == label
    err = capsys.readouterr().err
    assert label not in err and r"Time\u200bzone" in err

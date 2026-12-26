from __future__ import annotations

import concurrent.futures
import dataclasses
import functools
import pathlib
import tempfile
from collections.abc import Sequence
from typing import Any, Protocol

from agent6 import budget_usage, child_records, kinds, media, review_records
from agent6.config import model as config_model
from agent6.harness import driver_parts, loop, operator_bridge, provider_call, run_chain
from agent6.harness.parallel import dispatch as parallel_dispatch
from agent6.harness.review import gate as review_gate
from agent6.harness.review import panel as review_panel
from agent6.providers import provider_types
from agent6.sessions import event_log, journal_tools
from agent6.tools import dispatch as tools_dispatch
from agent6.tools import results
from tests import child_env

_run_panel = review_gate.run_panel
# What a parent whose command policy is `deny` hands a reviewer.
READING_TOOLS = ("list_dir", "read_file")
_providers: dict[int, Any] = {}


def _noop(*_args: object, **_kwargs: object) -> None:
    """Accept any call and do nothing."""


class Dispatch(Protocol):
    def __call__(
        self, name: str, raw: dict[str, Any], /, *, origin: kinds.ToolCallOrigin | None = None
    ) -> results.ToolResult: ...


def reviewer(
    focus: str,
    model: str,
    provider: Any,
    *,
    temperature: float | None = 0.0,
    effort: kinds.EffortLevel | None = None,
    media_input: media.InputCapabilities | None = None,
) -> review_gate.Reviewer:
    entry, sep, name = model.partition("/")
    result = review_gate.Reviewer(
        focus,
        kinds.ModelSettings(
            kinds.ModelRoute(entry if sep else "", name if sep else entry), effort, temperature
        ),
    )
    _providers[id(result)] = (provider, media_input)
    return result


class ResponseAdapter:
    """Give older scripted policy providers the complete common response shape."""

    def __init__(self, provider: Any) -> None:
        self.provider = provider

    def call(self, **kwargs: Any) -> provider_types.ProviderResponse:
        resp = self.provider.call(**kwargs)
        if isinstance(resp, provider_types.ProviderResponse):
            return resp
        tools = tuple(getattr(resp, "tool_uses", ()))
        raw = dict(getattr(resp, "raw", {}))
        if not raw.get("content"):
            raw["content"] = ([{"type": "text", "text": resp.text}] if resp.text else []) + [
                {"type": "tool_use", **t} for t in tools
            ]
        return provider_types.ProviderResponse(
            text=resp.text,
            tool_uses=tools,
            stop_reason=getattr(resp, "stop_reason", "end_turn"),
            input_tokens=10,
            output_tokens=getattr(resp, "output_tokens", 20),
            cache_read_tokens=0,
            cache_write_tokens=0,
            raw=raw,
        )


def run_panel(
    reviewers: Sequence[review_gate.Reviewer],
    ctx: review_panel.ReviewContext,
    *,
    dispatch: Dispatch | None = None,
    **kwargs: Any,
) -> review_panel.PanelResult:
    """Drive policy fixtures through real requests, records and the bounded Harness."""
    recovery = kwargs.pop("recovery", None)
    emit = kwargs.pop("emit", None)
    kwargs.pop("execution_id", None)
    kwargs.setdefault("tools", READING_TOOLS)
    kwargs.pop("media_rejections", None)
    kwargs.pop("executor", None)
    with tempfile.TemporaryDirectory(prefix="review-policy-") as tmp:
        root = pathlib.Path(tmp)
        repo = root / "repo"
        child_env.init_repo(repo)
        directory = child_env.create_record(repo, "parent")
        (repo / "foo.py").write_text("x\n" * 20)
        target = kwargs.pop("target", None) or review_records.ReviewTarget(
            "base", "base-tree", "head", "head-tree", "snapshot", (), "revisions"
        )
        cfg = config_model.Config.model_validate(
            {"sandbox": {"isolation": "none", "protect_git": "off"}}
        )

        @child_env.blocking
        def spawn(
            children: list[child_records.ChildTask], group: str, *, at: str | None = None
        ) -> list[child_records.ChildResult]:
            def one(request: child_records.ChildTask) -> child_records.ChildResult:
                index = request.number
                assert request.contract is not None and request.contract.review_binding is not None
                assert request.settings is not None
                provider, capabilities = _providers[
                    id(reviewers[request.contract.review_binding.reviewer_index])
                ]
                sid = f"parent-{group}-l{index}"
                child = directory.parent.parent / "reviewers" / sid
                child.mkdir(parents=True)
                dispatcher = tools_dispatch.ToolDispatcher(
                    root=repo, config=cfg, isolation="none", mode="reviewer", session_dir=child
                )
                if dispatch is not None:
                    dispatcher.dispatch = dispatch  # pyrefly: ignore[bad-assignment, method-assign]
                harness = loop.Harness(
                    build_parts=functools.partial(
                        driver_parts.assemble,
                        chain=run_chain.RunChain(
                            repo, ref=None, fallback_parent=None, per_turn=False
                        ),
                        config=cfg,
                        provider=ResponseAdapter(provider),
                        call=provider_call.CallSettings(
                            retry_count=0, temperature=request.settings.temperature
                        ),
                        media_input=capabilities
                        or (
                            recovery.capabilities
                            if recovery is not None
                            else media.InputCapabilities()
                        ),
                    ),
                    dispatcher=dispatcher,
                    logger=lambda _m: None,
                    events=event_log.EventSink(child / "logs.jsonl"),
                    resume_state_path=child / "loop_state.json",
                    bridge=operator_bridge.OperatorBridge(),
                    mode="reviewer",
                    contract=request.contract,
                )
                if recovery is not None:
                    harness.media_rejections = {
                        harness.parts.media_input.route: recovery.unsupported
                    }
                if emit is not None:

                    def media_event(row: dict[str, Any]) -> None:
                        if row.get("type") == "media.refused":
                            emit(
                                journal_tools.MediaRefused(
                                    provider_tool_call_id=row["provider_tool_call_id"],
                                    reason=row["reason"],
                                )
                            )

                    assert harness.events is not None
                    harness.events.subscribe(media_event)
                harness.run(request.task)
                return child_records.ChildResult(
                    child_records.ChildSpec(index, sid, repo, request.settings, mode="reviewer"),
                    child,
                    "",
                    child_records.ChildEnd("finished"),
                    usage=budget_usage.UsageSettlement(usd=0, usd_partial=False, tokens=0),
                )

            with concurrent.futures.ThreadPoolExecutor(max_workers=len(children)) as pool:
                return list(pool.map(one, children))

        executor = parallel_dispatch.ParallelDispatcher(
            chain=run_chain.RunChain(repo, ref=None, fallback_parent=None, per_turn=False),
            curator=None,
            max_children=4,
            child_spawner=spawn,
            save_snapshot=_noop,
            log=lambda _m: None,
            emit=_noop,
            emit_graph_snapshot=lambda: None,
            session_id="parent",
            session_dir=directory,
            authority=child_records.DispatchAuthority(panels=True),
        )
        return _run_panel(reviewers, ctx, target=target, executor=executor, **kwargs)


def single_verdict(
    provider: Any,
    ctx: review_panel.ReviewContext,
    *,
    dispatch: Dispatch | None = None,
    **kwargs: Any,
) -> review_records.ReviewVerdict:
    index = kwargs.pop("reviewer_index")
    focus, route = kwargs.pop("focus"), kwargs.pop("model_route")
    resolved = reviewer(focus, route, provider, temperature=kwargs.pop("temperature", 0.0))
    turns = kwargs.pop("max_turns", 20)
    kwargs.pop("max_tokens", None)
    result = run_panel(
        [resolved],
        ctx,
        block_on="none",
        min_blocking_models=2,
        panel_id=kwargs.pop("panel_id", None) or "test",
        max_turns=turns,
        dispatch=dispatch,
        **kwargs,
    )
    return dataclasses.replace(result.per_reviewer[0], reviewer_index=index)

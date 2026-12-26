# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""The loop-behaviour models.

`[harness]` with its parallel, prompt and verify tables, `[review]`, `[compaction]`
and `[budget]`.
"""

from __future__ import annotations

import pathlib
from typing import Literal

import pydantic

from agent6 import directive, kinds
from agent6.config import validation

_EFFORT_MEANINGS: dict[str, pydantic.JsonValue] = {
    "auto": "Use the backend's level for the model",
    "off": "Disable reasoning effort",
    "low": "Use low reasoning effort",
    "medium": "Use medium reasoning effort",
    "high": "Use high reasoning effort",
    "xhigh": "Use extra-high reasoning effort where supported",
    "max": "Use maximum reasoning effort where supported",
}


class RoleModel(pydantic.BaseModel):
    """One role's route, sampling settings and harness keys."""

    model_config = validation.MODEL_CONFIG

    provider: str = pydantic.Field(
        default="",
        min_length=1,
        exclude=True,
        description="A `[providers.<name>]` entry, by name.",
    )
    model: str = pydantic.Field(
        default="",
        min_length=1,
        description=(
            "The `provider/model` route: a `[providers.<name>]` entry, a slash, then the model id "
            "as written; required in `models.default`, inherited by the other roles"
        ),
    )
    temperature: float | None = pydantic.Field(
        default=None,
        ge=0.0,
        le=2.0,
        description=(
            "Sampling temperature, `0.0` to `2.0`; unset sends none; refused at load on "
            "`chatgpt` and `claude_code`, and on `anthropic` when `effort` enables thinking"
        ),
    )
    # Per wire: `reasoning.effort` on OpenAI-family models, `output_config.effort` or a thinking
    # budget on Anthropic ones.
    effort: kinds.EffortSetting | None = pydantic.Field(
        json_schema_extra={"choice_meanings": _EFFORT_MEANINGS},
        default="auto",
        description=(
            "Reasoning effort; an unsupported explicit level refuses the call; `auto`: `low` "
            "on openai-compatible reasoning models, the model's own default elsewhere"
        ),
    )
    verify: kinds.VerifyWhen = pydantic.Field(
        json_schema_extra={
            "choice_meanings": {
                "finish": "Verify uncovered final tree at finish",
                "turn": "Also verify uncovered trees after editing turns",
                "never": "Model calls only, plus scoped retries",
            }
        },
        default="never",
        description=(
            "When the harness runs the gate; the model can still call `run_verify_command`; "
            "if the last gate times out, agent6 records `unverified` for the uncovered final "
            "tree but can show `gate timed out`"
        ),
    )
    decompose: Literal["off", "on"] = pydantic.Field(
        json_schema_extra={
            "choice_meanings": {
                "off": "Add nothing",
                "on": "Ask the model to plan subtasks before editing",
            }
        },
        default="off",
        description=(
            "`on` replaces `<dag-rules>` with `<decompose-first>` in the run prompt, with "
            "planning hints in the first message and the focus banner; `bench/coreagent` "
            "measured a gain on `mistral-small-3.2`"
        ),
    )
    task_checkoff: bool = pydantic.Field(
        default=True,
        description="Request and apply task completions and additions from summaries; `false`: off",
    )
    settled_notice_after_turns: int = pydantic.Field(
        default=3,
        ge=0,
        description=(
            "Idle turns after an edit or a passing verify before one reminder to finish per idle "
            "streak; `0`: off"
        ),
    )
    stagnation_notice_after_s: float = pydantic.Field(
        default=300.0,
        ge=0.0,
        description=(
            "Seconds from the first turn after the start gate with no edit or verify before the "
            "model gets one notice against a recall spiral (few calls, long reasoning); `0`: off; "
            "waits for the operator, a child or a background command do not count"
        ),
    )
    task_finish_retries: int = pydantic.Field(
        default=3,
        ge=0,
        description=(
            "Finish requests returned for open model-created tasks; `0`: off; operator-queued "
            "tasks keep their three returns"
        ),
    )
    task_stuck_notice_after_turns: int = pydantic.Field(
        default=20,
        ge=0,
        description=(
            "Turns between reminders to split or conclude the current task, up to three reminders "
            "per task; `0`: off"
        ),
    )

    @pydantic.field_validator("decompose", mode="before")
    @classmethod
    def _refuse_removed_auto(cls, value: object) -> object:
        """Refuse the removed `auto`, which `config fill` wrote as the default before `off`.

        Args:
            value: The raw setting.

        Returns:
            The value unchanged.

        Raises:
            ValueError: The value is `auto`.
        """
        if value == "auto":
            raise ValueError('removed value "auto"; set "off" (the default) or "on"')
        return value

    @pydantic.field_serializer("model")
    def _serialize_route(self, model: str) -> str:
        """Return the qualified settings leaf."""
        return f"{self.provider}/{model}" if model else ""

    @property
    def level(self) -> kinds.EffortLevel | None:
        """The level a call requests; None for `auto` or unset: the backend works it out."""
        return None if self.effort is None or self.effort == "auto" else self.effort

    @property
    def settings(self) -> kinds.ModelSettings:
        """The role as a child's record carries it."""
        return kinds.ModelSettings(
            kinds.ModelRoute(self.provider, self.model),
            effort=self.level,
            temperature=self.temperature,
            verify=self.verify,
            decompose=self.decompose,
            task_checkoff=self.task_checkoff,
            settled_notice_after_turns=self.settled_notice_after_turns,
            stagnation_notice_after_s=self.stagnation_notice_after_s,
            task_finish_retries=self.task_finish_retries,
            task_stuck_notice_after_turns=self.task_stuck_notice_after_turns,
        )


class ReviewerConfig(pydantic.BaseModel):
    """One reviewer's focus and optional model settings."""

    model_config = validation.MODEL_CONFIG

    focus: str = pydantic.Field(min_length=1, pattern=r"\S", description="A short review stance.")
    model: str | None = pydantic.Field(
        default=None,
        min_length=1,
        description="A provider/model route; inherits the reviewer role when unset.",
    )
    effort: kinds.EffortSetting | None = pydantic.Field(
        json_schema_extra={"choice_meanings": _EFFORT_MEANINGS},
        default=None,
        description=(
            "reasoning effort; the reviewer role's value when unset, `model` pinned or not; "
            '`effort = "off"` an explicit override'
        ),
    )

    @pydantic.model_validator(mode="before")
    @classmethod
    def _check_route(cls, data: object) -> object:
        """Refuse removed keys and validate a qualified model setting.

        Args:
            data: The raw reviewer entry.

        Returns:
            The entry unchanged.

        Raises:
            ValueError: A split or unqualified route.
            pydantic.ValidationError: The entry sets temperature.
        """
        if validation.is_input_dict(data):
            if "temperature" in data:
                why = (
                    "[review.reviewers] removed config key temperature; "
                    "set models.reviewer.temperature"
                )
                validation.refuse_at_keys(
                    cls.__name__, [(("temperature",), data["temperature"], why)]
                )
            validation.refuse_split_model(data, "review.reviewers")
            if isinstance(model := data.get("model"), str):
                validation.model_route(model)
        return data

    def resolve(self, reviewer: RoleModel | None) -> RoleModel | None:
        """Resolve the entry's route and effort over the reviewer role.

        Args:
            reviewer: The resolved reviewer role, or None when unconfigured.

        Returns:
            The reviewer's settings, or None when neither supplies a route.
        """
        route = validation.model_route(self.model) if self.model is not None else reviewer
        if route is None:
            return None
        base = reviewer or RoleModel()
        own = {"provider": route.provider, "model": route.model, "effort": self.effort}
        return base.model_copy(update={key: v for key, v in own.items() if v is not None})


class ParallelConfig(pydantic.BaseModel):
    """The `[harness.parallel]` table: the child limit and the model's `parallel` tool."""

    model_config = validation.MODEL_CONFIG

    tool: bool = pydantic.Field(
        default=True,
        description=(
            "Let a top-level run's model start children with `parallel` and steer or continue "
            "them with `steer_child`; `run --parallel`, the `/parallel` steer and the review "
            "panel work either way"
        ),
    )

    # Static, not CPU-derived: children are I/O-bound and the same config must load on every box.
    max_children: int = pydantic.Field(
        ge=1,
        le=1024,
        default=4,
        description=(
            "The most children a run executes at once, `1` to `1024`; additional children "
            "wait in order; at most 1024 children per request"
        ),
    )

    judges: validation.StrTuple = pydantic.Field(
        default=("reviewer",),
        description=(
            "Who ranks attempts at one task and the candidates of `sessions compare`: per entry a "
            'role, a `provider/model` or a reviewer count such as `"2"`; `[]`: a passed gate '
            "first, then the lower known cost"
        ),
    )

    parent_answers: bool = pydantic.Field(
        default=False,
        description=(
            "Tell this run's model of each question a child asks and offer it `answer_child`; "
            "`false`: the operator is asked; a child's approval always goes to the operator"
        ),
    )

    @pydantic.field_validator("judges")
    @classmethod
    def _each_judge_is_named(cls, v: tuple[str, ...]) -> tuple[str, ...]:
        """Refuse a blank judge, which the child grammar would read as the worker's own model.

        Args:
            v: The configured judges.

        Returns:
            The judges unchanged.

        Raises:
            ValueError: An entry is blank.
        """
        if any(not judge.strip() for judge in v):
            raise ValueError(
                "a judge is a role, a `provider/model` or a positive count; one entry is blank"
            )
        return v

    def judge_counts(self) -> list[tuple[str, int]]:
        """Count all requested judges before validation or scheduling resolves their routes.

        Returns:
            Each entry's selector and judge count, in order.

        Raises:
            ConfigError: A count is invalid or the roster exceeds 1024 judges.
        """
        try:
            return directive.counted_selectors(self.judges, default="reviewer")
        except directive.DirectiveError as exc:
            raise validation.ConfigError(str(exc)) from exc


class PromptConfig(pydantic.BaseModel):
    """The `[harness.prompt]` table: the system-prompt override."""

    model_config = validation.MODEL_CONFIG

    system_prompt_file: str = pydantic.Field(
        default="",
        description=(
            "A file that replaces run mode's built-in base system prompt, tool contracts included; "
            "agent6 still appends its dynamic blocks and warns at start when a core tool goes "
            "unnamed"
        ),
    )

    @pydantic.model_validator(mode="after")
    def _check_system_prompt_file(self) -> PromptConfig:
        """Refuse an override path that is not a file, at config time rather than at run start.

        Returns:
            The model unchanged.

        Raises:
            pydantic.ValidationError: `system_prompt_file` is set and names a user that does not
                exist, or is not a readable file, refused at that key.
        """
        if self.system_prompt_file:
            key = "harness.prompt.system_prompt_file"
            try:
                validation.refuse_unknown_user(key, self.system_prompt_file)
            except ValueError as exc:
                validation.refuse_at(self, str(exc), "system_prompt_file")
            p = pathlib.Path(self.system_prompt_file).expanduser()
            if not p.is_file():
                validation.refuse_at(self, f"{key}: not a readable file: {p}", "system_prompt_file")
        return self


class VerifyConfig(pydantic.BaseModel):
    """The `[harness.verify]` table: the gate command and what every role's gate shares."""

    model_config = validation.MODEL_CONFIG

    # The inference lives in agent6.tools.verify_infer.
    command: validation.Argv | Literal["auto"] = pydantic.Field(
        json_schema_extra={
            "choice_meanings": {"auto": "Inferred and printed per run, else gateless"}
        },
        default="auto",
        description=(
            "Command (argv, no shell) that checks whether a step passed; `auto` on resume "
            "reuses the session's inferred or adopted gate; `[]`: no gate on a run or resume, "
            "none inferred or adopted"
        ),
    )
    # Matches the jail's general 600s; a bench with a 2s gate detects a runaway edit sooner at 30.
    timeout_s: float = pydantic.Field(
        gt=0.0,
        default=600.0,
        description=(
            "Seconds before agent6 stops a verify or metric command, leaving no verdict; "
            "pytest may retry fewer tests (harness call or model's `run_verify_command`); "
            "`run_command` uses `harness.command_checkin_s`"
        ),
    )
    at_start: bool = pydantic.Field(
        default=False,
        description=(
            "Run the gate once before the first turn of a fresh run to check for existing "
            'failures; needs `models.worker.verify = "finish"` or `"turn"` and '
            '`sandbox.run_commands` other than `"deny"`'
        ),
    )
    retries: int = pydantic.Field(
        ge=0,
        default=2,
        description=(
            "How many times the harness returns a failed gate at finish to the model; "
            "`0`: end on the first failure; a gate that failed at the start gets no retries "
            "unless it passed during the run"
        ),
    )

    @property
    def argv(self) -> tuple[str, ...]:
        """The gate a run runs; empty for `[]` and for an unread `auto`."""
        return () if self.command == "auto" else self.command

    @property
    def auto(self) -> bool:
        """Whether agent6 works the gate out: inferred on a start, the recorded one on resume."""
        return self.command == "auto"


class HarnessConfig(pydantic.BaseModel):
    """The `[harness]` table."""

    model_config = validation.MODEL_CONFIG

    # Per execution: a standing run is not capped by the sum of its executions.
    max_turns: int = pydantic.Field(
        default=-1,
        description=(
            "loop turns per execution before stop reason `max_turns`; `harness.max_turns = -1`: "
            "unlimited; fresh allowance on resume"
        ),
    )

    @pydantic.field_validator("max_turns")
    @classmethod
    def _turns_unlimited_is_exactly_minus_one(cls, v: int) -> int:
        """Refuse a cap that is neither positive nor exactly -1.

        Args:
            v: The configured cap.

        Returns:
            The cap unchanged.

        Raises:
            ValueError: The cap is 0 or below -1.
        """
        if v == 0 or v < -1:
            raise ValueError("max_turns is >= 1, or exactly -1 for unlimited")
        return v

    # The loop's guards.
    went_quiet_max_nudges: int = pydantic.Field(
        default=4,
        ge=0,
        description=(
            "Empty turns (no text, no tool call) re-asked per streak, reasoning-starvation "
            "bursts included; 0 ends the run on the first."
        ),
    )
    loop_guard_kill_threshold: validation.NoLimitOrPositive = pydantic.Field(
        default=10,
        description=(
            "This many identical tool calls (same tool, same arguments) in a row end the run as "
            "`loop_guard_killed`; a notice comes every other turn from three on; `-1`: the notice "
            "only"
        ),
    )
    memory: Literal["write", "read", "off"] = pydantic.Field(
        default="write",
        json_schema_extra={
            "choice_meanings": {
                "write": "Read facts and let a run write",
                "read": "Read facts without writing",
                "off": "Skip facts and operator rulings",
            }
        },
        description=(
            "Access to repository memory; agent6 reads and records operator rulings even "
            "when facts are read-only; `off` limits `read_session` to this session and its "
            "direct children"
        ),
    )

    # 900 because the hand-back is non-destructive: handing back early costs one poll cycle.
    command_checkin_s: float = pydantic.Field(
        ge=0.0,
        default=900.0,
        description=(
            "Seconds before the model's `run_command` comes back as a still-running background "
            "job; also caps each `read_background` wait; `0`: no hand-back, no wait cap, and a "
            "foreground command dies at 600 s"
        ),
    )
    standing_patience: int = pydantic.Field(
        ge=-1,
        default=-1,
        description=(
            "Fruitless standing-goal re-entries in a row (no tool call ran) before a soft end "
            "stands; `-1`: never, so only the budget, turn cap or operator ends the run; `0`: the "
            "first one ends it"
        ),
    )
    parallel: ParallelConfig = pydantic.Field(default_factory=ParallelConfig)
    prompt: PromptConfig = pydantic.Field(default_factory=PromptConfig)
    verify: VerifyConfig = pydantic.Field(default_factory=VerifyConfig)


# A validator does not know the file a write targets: `write_validation` adds `--repo` to it.
SET_BOTH_THRESHOLDS = (
    "agent6 config set compaction '{ drop_at_chars = 200000, summarize_at_chars = 400000 }'"
)


class CompactionConfig(pydantic.BaseModel):
    """`[compaction]` section: tiered context-compaction thresholds."""

    model_config = validation.MODEL_CONFIG

    clear_at_task_start: Literal["off", "queued", "top_level", "all"] = pydantic.Field(
        default="off",
        description="Which task starts trigger `/clear` after the opening job passes",
        json_schema_extra={
            "choice_meanings": {
                "off": "Continue the conversation across tasks",
                "queued": "Only tasks you queue with `/task`",
                "top_level": "All top-level tasks, including the model's own",
                "all": "Every task, including nested steps",
            }
        },
    )

    cold_start: kinds.ColdStart = pydantic.Field(
        default="drop",
        description=(
            "local history on resume when the route changes or the provider's idle limit "
            "is reached (not used when the endpoint writes summaries)"
        ),
        json_schema_extra={
            "choice_meanings": {
                "resend": "Send history without a cold-start rewrite",
                "drop": "Replace all eligible old tool results",
                "summarize": "Restart with a helper summary and the selected history",
                "truncate": "Restart with the selected history and no summary",
            }
        },
    )

    summarizer: Literal["worker", "helper"] = pydantic.Field(
        json_schema_extra={
            "choice_meanings": {
                "worker": "Worker continues its own request",
                "helper": "Replaced history with operator answers, without other tool output",
            }
        },
        default="worker",
        description=(
            "Who writes a local summary; `worker` falls back once to `helper` when refused or "
            "unusable, and `claude_code` always uses `helper`, since its live session cannot roll "
            "back"
        ),
    )

    # `auto` thresholds are sized in models.registry.compaction_thresholds.
    drop_at_chars: pydantic.PositiveInt | Literal["auto"] = pydantic.Field(
        json_schema_extra={"choice_meanings": {"auto": "About 45% of the model's context window"}},
        default="auto",
        description=(
            "Total characters (about four per token) of tool output before the endpoint clears "
            "old results or agent6 replaces them with short notes; a number here requires a "
            "number in `compaction.summarize_at_chars`"
        ),
    )
    summarize_at_chars: pydantic.PositiveInt | Literal["auto"] = pydantic.Field(
        json_schema_extra={"choice_meanings": {"auto": "Model's window minus a 16k-token reserve"}},
        default="auto",
        description=(
            "Total context size in characters (about four per token) above which agent6 or the "
            "endpoint can summarize the conversation; a number must exceed "
            "`compaction.drop_at_chars` and `compaction.keep_recent_chars`"
        ),
    )
    keep_operator_messages: int = pydantic.Field(
        ge=-1,
        default=-1,
        description=(
            "At a local restart, keep the newest N messages the run was given (steers, answers and "
            "the task) word for word; `-1`: no limit; `0`: none outside kept turns"
        ),
    )
    keep_recent_turns: int = pydantic.Field(
        ge=-1,
        default=-1,
        description=(
            "Local restart: keep up to N consecutive replies with their inputs and paired "
            "results, newest first; -1: no count limit; "
            "0: keep no optional turns"
        ),
    )
    keep_recent_chars: int = pydantic.Field(
        ge=0,
        default=80_000,
        description=(
            "At a local restart, the character cap shared by kept messages and recent turns; the "
            "newest turn stays whole even past the cap; `0`: keep nothing optional"
        ),
    )
    keep_thinking_turns: validation.NoLimitOrPositive = pydantic.Field(
        default=-1,
        description=(
            "Newest assistant turns that keep their thinking when local compaction rewrites "
            "results or restarts; `-1`: all; else at least `1`, which keeps signed thinking with "
            "an in-flight tool call"
        ),
    )
    summary_max_tokens: int = pydantic.Field(
        gt=0,
        default=2048,
        description=(
            "Output-token cap for either summary writer and for gist distillation; smaller caps "
            "overridden by a reasoning model's per-call floor for reasoning tokens; no cap "
            "accepted by the chatgpt backend"
        ),
    )
    # One batched helper-model call per drop event.
    # Measured on the longhorizon bench: bare elision halves a retention score under a small window.
    elision_gists: bool = pydantic.Field(
        default=True,
        description=(
            "Replace a large `read_file` result with a model-written gist before a bare "
            "placeholder; gists go too under continued pressure; `false`: placeholders at once"
        ),
    )

    @pydantic.model_validator(mode="after")
    def _check_compaction_thresholds(self) -> CompactionConfig:
        """Refuse thresholds that are half set or do not escalate.

        Returns:
            The model unchanged.

        Raises:
            pydantic.ValidationError: One threshold a number and the other `auto`, refused at
                the number; tier 2 at or below tier 1, refused at both; or tier 2 at or below
                the verbatim tail, refused at tier 2.
        """
        drop, summarize = self.drop_at_chars, self.summarize_at_chars
        if (drop == "auto") != (summarize == "auto"):
            validation.refuse_at(
                self,
                "set compaction.drop_at_chars and summarize_at_chars both to numbers,"
                ' or both to "auto" (sized from the worker model\'s context window).'
                f" Both at once: {SET_BOTH_THRESHOLDS}",
                "drop_at_chars" if drop != "auto" else "summarize_at_chars",
            )
        if drop != "auto" and summarize != "auto" and summarize <= drop:
            validation.refuse_at(
                self,
                "compaction.summarize_at_chars"
                f" ({summarize}) must be greater than"
                f" drop_at_chars ({drop}): tier-2"
                " summarize must escalate above tier-1 elision.",
                "drop_at_chars",
                "summarize_at_chars",
            )
        if summarize != "auto" and summarize <= self.keep_recent_chars:
            validation.refuse_at(
                self,
                f"compaction.summarize_at_chars ({summarize}) must be greater than"
                f" keep_recent_chars ({self.keep_recent_chars}): the verbatim tail"
                " alone would re-trigger tier 2 after every restart.",
                "summarize_at_chars",
            )
        return self


class ReviewConfig(pydantic.BaseModel):
    """The `[review]` table: the in-loop review panel and when it sits."""

    model_config = validation.MODEL_CONFIG

    # The findings reach the model as a user message on its next turn.
    when: Literal["never", "verify_fail", "finish", "periodic"] = pydantic.Field(
        json_schema_extra={
            "choice_meanings": {
                "never": "Do not run in-loop review",
                "verify_fail": "Review after each failed verification",
                "finish": "Review when model requests finish",
                "periodic": "Review every configured interval of turns",
            }
        },
        default="never",
        description=(
            "When the in-loop panel reviews the run's diff so far and sends its findings to the "
            "model; only a `finish` panel can block the finish"
        ),
    )
    interval_turns: int = pydantic.Field(
        ge=1,
        default=10,
        description='Turns between panels when `when = "periodic"`.',
    )
    block_on: Literal["none", "any", "model_quorum", "all"] = pydantic.Field(
        json_schema_extra={
            "choice_meanings": {
                "none": "Keep block findings advisory at finish and merge",
                "any": "One blocking reviewer rejects finish",
                "model_quorum": "Require configured number of distinct blocking model routes",
                "all": "Require every reviewer to block",
            }
        },
        default="none",
        description=(
            "Rule for new grounded blocks at finish; quorum counts `review.min_blocking_models` "
            "distinct provider/model routes; open blocks prevent a merge unless this is `none`."
        ),
    )
    merge_repeats: bool = pydantic.Field(
        default=False,
        description=(
            "false (default): findings are shown as the reviewers gave them; true: "
            "one more model call groups repeated findings for that review, and each "
            "finding shows how many reviewers reported it"
        ),
    )
    min_blocking_models: int = pydantic.Field(
        ge=1,
        default=2,
        description=(
            "distinct provider/model routes required to block with `review.block_on = "
            '"model_quorum"`; two reviewers on one route counted once, even with different focus '
            "or effort"
        ),
    )
    max_rejections: int = pydantic.Field(
        ge=1,
        default=4,
        description=(
            "How many times a blocking panel may reject the run's end (`finish_session`, a silent "
            "finish or a plateau stop), counted across resumes; past that, every end stands"
        ),
    )
    min_remaining_budget_fraction: float = pydantic.Field(
        gt=0.0,
        le=1.0,
        default=0.25,
        description=(
            "remaining-budget fraction below which the panel is skipped and the finish "
            "accepted; `review.min_remaining_budget_fraction = 0.25`: no panel in the last "
            "quarter"
        ),
    )
    reviewers: tuple[ReviewerConfig, ...] = pydantic.Field(
        default=(),
        strict=False,
        json_schema_extra={"display_safe": True},
        description=(
            "The panel roster, in order: tables with `focus` and optional `model` and `effort`; "
            "empty: one `security` reviewer"
        ),
    )
    concurrency: int = pydantic.Field(
        ge=1,
        default=1,
        description=(
            "simultaneous reviewers, at most `harness.parallel.max_children`; a longer roster "
            "starts in roster order; `review.concurrency = 1`: one after another"
        ),
    )
    max_turns: int = pydantic.Field(
        ge=1,
        default=20,
        description=(
            "Turns a reviewer may take, tool calls included; a tool call in the last turn is not "
            "run, and no verdict by then counts as an abstention"
        ),
    )


class BudgetConfig(pydantic.BaseModel):
    """The `[budget]` table: every provider call is bounded in exactly one currency.

    A meterable call counts against `max_usd`, a plan-metered call against `max_plan_points`, and
    a call with neither against `max_tokens_fallback`. Each cap reads `-1` as unlimited and
    `0` as refuse up front.
    """

    model_config = validation.MODEL_CONFIG

    max_usd: float = pydantic.Field(
        default=10.0,
        description=(
            "Cap on one execution's metered spend: the reported cost, else tokens at the route's "
            "rates, cache tokens included, plus observed credit declines; at the cap the run ends, "
            "resumable; `-1`: unlimited; `0`: refuses this usage"
        ),
    )
    max_tokens_fallback: int = pydantic.Field(
        ge=-1,
        default=2_000_000,
        description=(
            "Input plus output token cap for calls agent6 cannot price, such as local models and "
            "models without price data; `-1`: unlimited; `0`: refuses this usage"
        ),
    )

    max_plan_points: float = pydantic.Field(
        default=-1.0,  # the float the loader validates it to, so `config fill` is idempotent
        description=(
            "Cap on the plan percentage points one execution moves the account's usage windows, "
            "summed across window resets; other users of the account count too; `-1`: unlimited; "
            "`0`: refuses this usage"
        ),
    )

    # Purchased credits and extra usage are real money after the included window.
    allow_plan_overage: bool = pydantic.Field(
        default=False,
        description=(
            "Let a `chatgpt` or `claude_code` plan draw on purchased credits or extra usage past "
            "its included window; `false` stops the run at the next boundary, a circuit breaker "
            "and not a guarantee"
        ),
    )

    @pydantic.field_validator("max_usd", "max_plan_points")
    @classmethod
    def _usd_unlimited_is_exactly_minus_one(cls, v: float) -> float:
        """Refuse a negative cap other than exactly -1.

        Args:
            v: The configured cap.

        Returns:
            The cap unchanged.

        Raises:
            ValueError: The cap is negative and not -1.
        """
        if v < 0 and v != -1:
            raise ValueError("a budget cap is finite and >= 0, or exactly -1 for unlimited")
        return v

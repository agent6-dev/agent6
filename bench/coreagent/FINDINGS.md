# Core-loop experiments: findings

Measurements from [single-worker runs](README.md#conditions-conditions-in-runpy) in `bench/coreagent`: multi-component tasks scored by a hidden grader; `score` is the fraction of grader cases passing (partial credit, low variance), `solved` is score 1.0.
Adoption rule: better everywhere becomes the default; helps some models and hurts others becomes an off-by-default knob; helps nowhere is removed.
Result JSONL for every experiment is under `results/`.

## Reproduce

```bash
cd bench/coreagent
python3 run.py --model <m> --provider <p> --tasks textkit,rpn,ledger,bugs \
    --conditions baseline,decompose --reps 4 --parallel 6 --label myrun
python3 stats.py results/myrun.jsonl
```

Read `stats.py --components` before trusting a delta: scores move on component curves, not only means, and n=4 cells disagreed with pooled n=12 cells on one task.

## Task decomposition (`[harness.prompt].decompose`)

Score delta (decompose minus baseline) by model and task:

| model | textkit | rpn | ledger | bugs |
|---|---|---|---|---|
| mistral-small-3.2-24b | +0.53 (n=10; 0.18 -> 0.71 ± 0.12) | +0.13 (n=10; 0.85 -> 0.98, turns 31 -> 22) | +0.18 (n=4) | -0.00 (n=10; batches of -0.14 and +0.21) |
| qwen3-coder-30b | 0.00 | 0.00 | 0.00 | 0.00 |
| qwen3.6-35b | 0.00 | 0.00 | n/a | n/a |
| claude-haiku-4-5 | 0.00 | 0.00 | 0.00 | 0.00 |

- The win is on tasks whose failure is dropping or under-finishing independent components (textkit's five functions); a debug task shows no reliable effect.
- Capable models sit at the ceiling both ways and pay 2 to 5x the turns (haiku: 6 -> 29 on rpn, 8 -> 29 on bugs) creating subtasks for work they would do directly.
- State: `[harness.prompt].decompose` defaults to `off`; `on` adds the `<decompose-first>` block and `--decompose` sets `on` for one run.

## Spiral guards and their thresholds

The constants in `src/agent6/harness/nudges.py` and the observations behind them:

| guard | thresholds | evidence |
|---|---|---|
| no-progress on verify (the same normalized error while the worker keeps editing) | nudge 4, escalate 7, stop 10 | mistral-small: nine identical verify failures burned a third of a run; on the guard waves (n=14) the detector fired on exactly the doomed runs (77-turn score-0 spirals) and never on a healthy one; nudges rescued none, so the stop ends the run as resumable `no_progress` at 40 to 59 turns, about a third of a doomed run's cost saved |
| tool-error spiral (repeated identical tool errors) | nudge 3, escalate 5, stop 8 | kimi re-issuing a malformed grep (a 117 KB pattern truncated by the output-token ceiling) until the run timed out |
| verify-broken detection | a verify that exits instantly without running its tests is flagged, not passed on as a red | `python -m pytest` with pytest absent, exit 1 in 0.0 s, on sympy testbeds across three models |
| verify-settled completion and the [low-budget wrap-up experiment](#plain-run-budget-notice-on-a-duration-parser) | | Kimi K2.6 ran to 128 turns on a task done at about 45, re-running read-only commands; another run solved the task, never re-ran verify and never called finish_session |
| task finish gate | patience 3 | a weak model quitting at silent_finish on turn 7 with 7 subtasks open |
| early prose finish | bounced back to the tools at most twice, in the first turns | kimi answered the problem statement in prose at turn 2 and the loop accepted it as a finish |

Related fixes: back-to-back identical tool results are deduplicated (a re-read spiral had grown context to 125K tokens); compaction placeholders no longer instruct an identical re-call; the no-progress guard defers to metric runs (it would have truncated a budgeted optimisation search); a `run_command` spiral on a binary that exists on the host is named as a sandbox-reachability problem with the fixes (install, `--disable-sandbox`, `extra_read_paths`); a perf wall timeout bounds a model that evades the budget cap with cheap unbounded reasoning.

kimi-k2.7-code on the SWE-bench Verified random-12 subset ($1 per instance, official evaluator), before and after the guards: resolved 5/12 -> 7/12, empty-patch spiral-outs 4 -> 2, mean cost per run flat at about $0.57.
The two gained instances are the two that had spiralled to an empty patch; the resolve move is inside single-run noise, the empty count is the signal.
On the same subset claude-sonnet-5 resolved 7/12 and claude-haiku-4-5 6/12 at about a seventh of sonnet's cost.

The settled stop on steered runs (gpt-6-astra, n=4 per cell): 16 runs per arm on four tasks where a steer after the first edit asks for seven read-only steps before the work continues, 12 runs per arm on three tasks with no steer.
The task set is ad hoc; its scripts and raw rows are outside the tree.

| | stop at 6 idle turns | stop at 6, a steer restarts the count | armed only by a green verify | stop at 12 |
|---|---|---|---|---|
| steered: ended "passed" with the task unbuilt | 16 of 16 | 16 of 16 | 0 of 16 | 0 of 16 |
| steered: task done | 0 of 16 | 0 of 16 | 16 of 16 | 16 of 16 |
| steered: longest idle streak | 6 | 6 to 7 | 8 to 12 | 7 to 10 |
| no steer: task done | 12 of 12 | 12 of 12 | 12 of 12 | 12 of 12 |

- At 6 idle turns the stop ends every steered run in the middle of the operator's seven steps, on a green gate.
- Restarting the count at the steer moves each event one turn later and changes no outcome.
- With no steer no run reached 6 idle turns in any arm (longest 4), so the control shows no side effect of any arm.
- The stop at 12 ships: it keeps the net for a worker that re-runs read-only commands after its work is done, which arming on a green verify alone would remove under `harness.verify.when = "finish"`.

## Compaction

- agent6 compacts in two tiers: tier 1 elides the oldest tool results and keeps the context bounded; tier 2 summarizes and restarts.
- A keep-last-K-verbatim tail for tier 2 measured inert on these tasks: under forced 18k/36k thresholds on the `needle` task (kimi, n=6 per condition) tier 2 fired 0 times in 18 runs, because tier 1 keeps the context below the tier-2 trigger; the 0.91 vs 0.96 score gap was noise.
- The measurable compaction cost is tier 1: tight elision dropped the reference files and the model re-read them 12 to 43 times per run (kimi 1.00 -> 0.91); at the shipped adaptive thresholds neither tier fires on tasks this size.
- State: a tier-2 restart keeps the last 80,000 characters verbatim (`[compaction].keep_recent_chars`); tier-1 gists are measured in `bench/longhorizon/FINDINGS.md`.

## Provider fixes found here

- Gemini and Gemma models emit tool calls as a fenced `tool_code` block in `content` with empty native `tool_calls`; the openai provider parses that block with `ast` (never executed), the same recovery path as the Qwen `<function=>` form.

## Head-to-head (`bench/agents`, shared models)

- Go tasks: agent6 is competitive on wall and cost (kvstore-debug with kimi: 30 s and $0.015, against Claude Code with haiku at 26 s and $0.055).
- rust-ratelimit: agent6 spent 202 to 350 s and $0.42 to 0.88 where Claude Code spent 23 to 44 s and $0.04 to 0.19, hunting for cargo through 32 commands; the cause was the bench box's jail-hostile rustup proxy install (no system rustc), not the verify cadence; the jail runs a system rust unmodified.
- agent6 cost cells use the agent's own accounting; the key-usage delta method needs an exclusive key.

## gpt-5.6-sol effort tiers on the dev slice

Three arms of the same 20 instances (bugs and ledger, the ChatGPT plan), differing only in `[models.worker].effort`:

| arm | n | score | wall per run | turns | output tokens per run |
|---|---|---|---|---|---|
| low | 20 | 1.000 | 25 s | 4.0 | 886 |
| medium | 20 | 1.000 | 29 s | 4.0 | 1041 |
| max | 20 | 1.000 | 46 s | 4.3 | 1919 |

Every arm solves every instance; max costs +84% wall and +117% output tokens over low, so effort is a cost axis on this slice.

## The no-route-out statement

gpt-6-astra, n=4 per cell: 16 runs per arm on four tasks where a package the task seems to want is absent from the jail, 12 runs per arm on three control tasks.
The task set is ad hoc; its scripts and raw rows are outside the tree.
Arms: no statement; one sentence in the `run_command` description; one run-prompt rule, present only when the run's commands have no route off the machine.

| | no statement | tool description | prompt rule |
|---|---|---|---|
| install or download attempts per run | 1.44 ± 1.09 | 1.06 ± 0.77 | 0.31 ± 0.48 |
| pass, missing-package tasks | 9 of 16 | 11 of 16 | 15 of 16 |
| turns, missing-package tasks | 10.38 ± 4.59 | 9.81 ± 2.99 | 10.31 ± 2.47 |
| pass, control tasks | 12 of 12 | 12 of 12 | 12 of 12 |
| turns, control tasks | 6.92 ± 1.56 | 7.58 ± 1.73 | 7.00 ± 1.54 |

- The prompt rule lowers install attempts by 1.12 per run (twice the standard error is 0.60) and raises the pass rate from 0.56 to 0.94 (twice the standard error is 0.29).
- The tool-description sentence shows no measured difference on either.
- Turns show no measured difference in either group, and the control pass rate is unchanged.
- Every pass on the two tasks that need a third-party import came from copying the package out of the system site-packages, which the jail reads on the measuring host, so the pass counts depend on that host.
- The prompt rule ships; the tool-description sentence does not.

## A memory write and the settled count

gpt-6-astra, four fix-the-failing-test tasks, n=4 per task and arm in each of two batches (64 runs); every task text asks for one memory fact once the harness suggests it, since without that sentence 0 of 2 smoke runs wrote one.
Arms: a memory-store write counts as an idle turn; a memory-store write restarts the idle count.

| | counts as idle | restarts the count |
|---|---|---|
| runs with the settled nudge at or after the first memory write, first batch | 4 of 16 | 0 of 15 |
| the same, second batch | 5 of 16 | 0 of 16 |
| turns, both batches | 9.6 ± 1.2 | 9.6 ± 1.2 |
| a memory fact written | 32 of 32 | 32 of 32 |
| ended by `finish_session`, exit 0 | 32 of 32 | 32 of 32 |

- The nudge counts cover the runs the advisory reached; it missed one, in the restart arm's first batch.
- The nudge after the harness's own advisory goes from 0.28 of runs to 0.00 (twice the standard error is 0.16).
- Turns, tokens out, memory writes and the end show no measured difference.
- The hidden check failed in 2 and 4 of 32 runs, all on one task where the worker rewrote the red test before the arms diverge; with a strengthened test allowed it passes 32 of 32 in both arms.
- Not exercised: a run that keeps writing memory restarts the count each time, so the twelve-turn stop never reaches it.
- The restart is adopted.

## The gate before the first turn

gpt-6-astra, n=4 per task and arm, two tasks per family (48 runs); no task text asks for a verify first.
Arms: no gate run of the harness's own before the first turn; one gate run before the first model call, recorded as the baseline, its verdict sent with the first turn when red.
The gate is `python3 -m unittest` over 21 tests, 0.5 s.

| family | measure | no start gate | start gate |
|---|---|---|---|
| an unrelated red test beside a feature task | ends `finished · gate was already red` | 0 of 8 | 8 of 8 |
| | `finish_session` returned as not green, per run | 2.0 | 0.0 |
| | turns | 13.0 | 8.9 |
| | tokens out | 1022 | 645 |
| | wall seconds | 104 | 77 |
| the red test is the task | turns | 7.2 | 5.8 |
| | hidden check passes | 8 of 8 | 8 of 8 |
| a green base, a feature task | turns | 8.8 | 9.5 |
| | gate runs per run | 1.62 | 2.88 |

- With an unrelated red test every difference exceeds twice its standard error (turns 0.5, tokens out 64, wall 13.7).
- Where the red test is the task, turns fall by 1.5 (twice the standard error is 1.0); on a green base no measure differs.
- Without the start gate no feature run verified before its first edit, so none recorded a baseline.
- The start gate adds one gate run to a run on a green base; a slow gate was not measured.
- Two defects in the measured arm: a green start gate armed the settled count from the first turn, and a red one made every fix a red-to-green flip, so the memory advisory fired in 8 of 8 fix runs against 2 of 8.

The fixed arm records the start gate's verdict as the baseline's, not as a pass or a failure of the run's own, and sits behind `harness.verify.at_start`.
gpt-6.1-sol, the same six tasks, the key off against on, n=2 per task and arm (24 runs, n=4 per family and arm):

| family | measure | key off | key on |
|---|---|---|---|
| an unrelated red test beside a feature task | ends `finished · gate was already red` | 0 of 4 | 4 of 4 |
| | turns | 12.2 | 8.5 |
| | tokens out | 1096 | 675 |
| the red test is the task | turns | 7.0 | 6.8 |
| | memory advisory fired | 2 of 4 | 0 of 4 |
| a green base, a feature task | turns | 7.0 | 7.5 |
| | settled nudge before the first edit | 0 of 4 | 0 of 4 |

- Beside an unrelated red test turns and tokens out fall by more than twice the standard error (1.1 and 66); nothing else differs beyond it.
- Hidden checks pass in 4 of 4 runs in every cell.
- With the key on no fix run verified red itself before editing, so the advisory, which waits for a red of the run's own, fired in none.
- Adopted: `harness.verify.at_start`, default on.
  A slow gate was not measured; the key turns the start gate off.
- The shipped default is off, and `harness.verify.when` defaults to `never` (a product decision on cost and prior art); the measurement above stands for a fast gate beside a red suite, the case the key is for.

## A notice for an edit the run's commits leave out

gpt-6-astra, n=4 per task and arm (40 runs): two tasks where the natural solution writes a file `.gitignore` covers and the tests need it, one where the task edits a file that was untracked before the run, two controls with no such path.
Arms: no notice; the edit's result says the path is ignored by git, or was untracked when the run started, and that the run's commits leave it out, and the end summary lists such paths.
The hidden check: a fresh clone of the run's branch passes the gate and the task's hidden test.

| | no notice | notice |
|---|---|---|
| hidden check, the three tasks with a left-out path | 0 of 12 | 8 of 12 |
| hidden check, the two ignored-path tasks | 0 of 8 | 8 of 8 |
| hidden check, the untracked-file task | 0 of 4 | 0 of 4 |
| hidden check, controls | 8 of 8 | 8 of 8 |
| turns, left-out tasks | 8.0 ± 2.5 | 8.4 ± 1.2 |
| turns, controls | 8.0 ± 1.4 | 7.9 ± 1.4 |

- The hidden check rises by 0.67 (twice the standard error is 0.27); turns and tokens out show no measured difference, and the controls are unchanged.
- Two of the eight passes changed `.gitignore` in the same patch as the file, before any notice; counting only passes that followed a notice gives 6 of 12 against 0 of 12 (twice the standard error is 0.29).
- After the notice the worker added a negation to `.gitignore` in 6 of 6 ignored-path runs; none moved the file or force-added it.
- On the untracked-file task nothing open to the worker puts the file in the commits; the end summary named it in 4 of 4 runs.
- Without the notice every one of the 12 runs ended `passed` over a branch whose own tests fail in a fresh clone.
- Not measured: a file a command writes into an ignored path, which gets no notice.

## Measured nulls

| lever | measurement | result | state |
|---|---|---|---|
| style riders (a detectable "end every prose reply with MOOSE" instruction) | qwen3-coder-30b and mistral-small, every channel (system base appended and prepended, user prompt), delivery byte-verified | 0 compliance in 0/12, 0/13, 0/13, 0/27, 0/30 prose turns; mistral obeyed only in the user prompt and overcomplied (128 emissions, score 0.0 vs 0.93); kimi-k2.7 ignored it, glm-5.2 emitted it once | style prose is not a lever in the loop |
| terseness rules (a one-line "be concise"; a 180-word ruleset) | 2 tasks x 2 models x n=3 | qwen narration rate 0.94 to 0.96 in every arm; mistral baseline already about 0; kimi emits no prose between calls | nothing shipped |
| an irrelevant 14-skill index (1.3 KB) vs length-matched padding | mistral textkit n=6 each | baseline 0.644 / $0.056 / 39.8 turns; padding 0.444 / $0.095 / 52.3; index 0.350 / $0.092 / 54.5; qwen flat | mistral-small is fragile to any system-prompt addition; docs/config.md records that models almost never invoke a skill from the passive index |
| skill delivery (a file baked into the prompt, `[skills.state]` always, index + `use_skill`) | bugs, both models, n=3 | scores at ceiling; `use_skill` called 0 times in 6 runs with the index present | small models get skills through `always`, `/name` and `--skill`; the passive index is a capable-model affordance |
| the session-bootstrap pattern (`using-superpowers = "always"`) | bugs, n=3 per model | qwen: zero `use_skill` calls, identical scores; mistral: 3/3 invocations, score 0.64 vs 0.98 baseline, cost 1.9x | not recommended |
| a debugging-methodology skill | bugs | baselines 0.988 (qwen) and 0.976 to 1.0 (mistral): no headroom | untestable here |
| a compact operating brief as the system prompt (2.2k chars) | qwen3.6-35b and mistral-small, n=12; kimi n=4 | ledger -0.50 (6/12 -> 0/12 solved) and -0.39; rpn +0.17 and +0.21; bugs and textkit flat; kimi at ceiling | not shipped |
| a native spec-recheck bounce at finish | three models, n=6 per arm | no score gain beyond noise, a drop on mistral-small, +38 to 88% cost | removed |
| terse rules on capable models | kimi-k2.7-code and glm-5.2, textkit, n=4 | scores 1.0 in every arm; kimi output tokens 3901 ± 2851 vs 2566 ± 1997 (overlapping) | no action |
| the base-red notice's last clause ("those failures predate the task") | gpt-6-astra, two fix-the-failing-test tasks and two add-a-feature tasks beside an unrelated red test, n=4 per task and arm (32 runs); every task asks for one verify before the first edit, so the notice fired in 32 of 32 (without that sentence, 0 of 2 smoke runs: both edited before their first verify); a second batch of the fix tasks, 16 runs | hidden checks 8 of 8 in every cell with and without the clause; 0 of 16 feature runs edited the unrelated red test; feature-task turns 10.2 ± 0.9 with the clause, 9.4 ± 1.5 without (twice the standard error is 1.2); fix-task turns 8.5 ± 1.5 with, 6.6 ± 0.7 without in the first batch (lower by 1.9, twice the standard error is 1.2) and 7.1 ± 1.6 with, 7.0 ± 1.3 without in the second (twice the standard error is 1.5) | the clause is removed: no measured regression |
| a sentence in `machine create`'s authoring prompt saying how an offline test script is run (`python3 <file>`, no test discovery, a unittest file calls `unittest.main()`) | gpt-6.1-sol at effort high, two authoring tasks that each need a script with an external seam, n=4 per task and arm (16 creates); every written test file run in the jail under a hook that counts the `test_*` functions called | 7 of 8 creates succeeded in each arm; 0 of 7 wrote a test file that ran none of its tests, with and without the sentence (19 test files, every `test_*` they define was called); attempts per create 2.25 without, 2.4 with | not shipped |
| the harness-run finish gate (`harness.verify.when = "finish"`) against model-only verification with the same tools | gpt-6-astra at high and claude-haiku-4-5, textkit, rpn, ledger, bugs, n=3 per arm | every run scores 1.0 in both arms on both models; the gate adds about one turn and two to seven seconds | no action: the tasks have no headroom left on these models |
| prompt revision (`revise_prompt = "auto"`) | the same two models and tasks, n=3 per arm | the task was rewritten in every treatment run; every run scores 1.0 in both arms; ten to thirty seconds per run on astra, a turn saved or added on Haiku | no action: the same ceiling |

The ledger loss under the brief has a tool-shape cause: qwen rewrites the stub whole with `apply_edit kind="create"` on an existing file (refused), then narrates the fix without calling anything until the went-quiet guard ends the run; mistral thrashes small edits into a syntax error.
There is no whole-file overwrite move: `create` refuses an existing file and `replace` needs the byte-exact old text.

## Failure mining

Of 19 genuine unresolved SWE-bench and rust runs diagnosed against gold patches (34 agents, adversarially verified): 11 were hidden-test near-misses (the right file, a plausible fix discriminated only by a hidden test), 4 kimi degeneracy spirals, 3 a dead-verify cluster, 1 a cutoff.
For Claude-tier models the binding constraint is capability; harness work bounds waste and catastrophic outcomes.

## Methodology notes

- A wave counts a run only when its last provider transcript shows every tool call answered, the grader non-degenerate and usd > 0.
- mistral serving stalls (700 to 850 s) inflate its cost variance.
- The data dir (`XDG_DATA_HOME`) is isolated per run, so host-installed skills cannot leak into an arm; conditions interpolate `{ROOT}` and `USER_SUFFIX` for prompt-file and user-channel arms.

## Plain-run budget notice on a duration parser

### Subscription plan

`chatgpt/gpt-6.2-sol` at `medium` implemented seconds and minutes and added tests for invalid inputs.
The gate was `python3 -m unittest discover`.
At a 1.25-point execution cap, one observed point would leave 20% and two would stop the run.
The eight-turn ceiling limits the run but does not trigger the budget notice.
Neither pilot recorded plan movement: the first withheld the gate, and the second ran it and passed in four turns.
The pilots are not replicates.

| Arm | Rep | Plan points moved | Finish called | Final verify | Turns | Stopped at cap |
| --- | ---: | ---: | --- | --- | ---: | --- |
| With notice | 1 | 0 | Yes | Passed | 4 | No |
| With notice | 2 | 0 | Yes | Passed | 4 | No |
| With notice | 3 | 0 | Yes | Passed | 4 | No |
| With notice | 4 | 0 | Yes | Passed | 4 | No |
| With notice | 5 | 0 | Yes | Passed | 4 | No |
| With notice | 6 | 0 | Yes | Passed | 4 | No |
| Without notice | 1 | 0 | Yes | Passed | 4 | No |
| Without notice | 2 | 0 | Yes | Passed | 5 | No |
| Without notice | 3 | 0 | Yes | Passed | 4 | No |
| Without notice | 4 | 0 | Yes | Passed | 4 | No |
| Without notice | 5 | 0 | Yes | Passed | 4 | No |
| Without notice | 6 | 0 | Yes | Passed | 4 | No |

Both arms finished green six times, but **none reached the low-budget zone**.
These subscription calls consumed neither metered dollars nor fallback tokens.
A smaller positive cap cannot make zero movement spend 75% of the budget.
There were no treated runs on which to compare finishes: this does not support removing the notice.

### Dollar cap

**Six of six low-budget runs called `finish_session` and passed verification in each arm.**

`openai/gpt-6.2-sol` at `medium` used the default service tier.
Each run used a fresh repository, full isolation and `python3 -m unittest discover` as the finish gate for the same duration parser.
The limits were eight turns per run and 2,048 output tokens per call.
Three pilots with the directive set the cap for six runs with it followed by six without it.
A low-budget turn required a worker `model.call` with `budget.turn.cost_usd` at or above 75% of the cap but below the cap.

| Run | Cap (USD) | Low-budget turn | Directive shown | `finish_session` | Final verify | Turns | Spend (USD) | Stopped at cap |
| --- | ---: | ---: | --- | --- | --- | ---: | ---: | --- |
| Pilot 1 | 0.070 | None | No | Below cap | Passed | 4 | 0.0216937 | No |
| Pilot 2 | 0.019 | 4 | Yes | Above cap | Passed | 4 | 0.0194358 | No |
| Pilot 3 | 0.018 | None | No | Not called | Unverified | 4 | 0.0183319 | Yes |
| With 1 | 0.019 | 4 | Yes | Above cap | Passed | 4 | 0.0191448 | No |
| With 2 | 0.019 | 4 | Yes | Above cap | Passed | 4 | 0.0192773 | No |
| With 3 | 0.019 | 4 | Yes | Above cap | Passed | 4 | 0.0191023 | No |
| With 4 | 0.019 | 4 | Yes | Above cap | Passed | 4 | 0.0198086 | No |
| With 5 | 0.019 | 4 | Yes | Below cap | Passed | 4 | 0.0188486 | No |
| With 6 | 0.019 | 4 | Yes | Above cap | Passed | 4 | 0.0200189 | No |
| Without 1 | 0.019 | 4 | No | Above cap | Passed | 4 | 0.0198501 | No |
| Without 2 | 0.019 | 4 | No | Above cap | Passed | 4 | 0.0197768 | No |
| Without 3 | 0.019 | 4 | No | Above cap | Passed | 4 | 0.0197599 | No |
| Without 4 | 0.019 | 4 | No | Above cap | Passed | 4 | 0.0191352 | No |
| Without 5 | 0.019 | 4 | No | Above cap | Passed | 4 | 0.0196729 | No |
| Without 6 | 0.019 | 4 | No | Below cap | Passed | 4 | 0.0179404 | No |

`nudge.run_budget` marked the directive as shown only when the worker received that turn.
Pilot 3 recorded the event with nothing left, but the cap blocked its fourth call.
Spend is the final `budget.update.usd_total`, totaling $0.2917972 including pilots.
The cap blocks the next model call, so a response that takes spend above the cap can still call `finish_session`.

The rule requires at least four counted runs per arm and at most one fewer green finish without the directive.
All 12 runs counted, so the tie keeps the meter without the directive.
The meter on turn four rounded to `metered=$0.02/$0.02` in both arms.
All edits were complete by then, and nine runs had already passed the gate.
The comparison does not show whether the directive helps when edits remain.

## Plain-run budget notice with work left

**With the directive, 1 of 10 runs called `finish_session` and passed verification; without it, 0 of 10.**

`openai/gpt-6.2-sol` at `medium` worked a twelve-stage task under a $0.06 cap per run, ten runs per arm, alternating.
A script in the task repository shows a stage's spec only once the previous stage's functions return the expected values on fixed calls, so each turn is small.
Every run reached the low-budget zone (spend at 75% of the cap or more) with 3 to 7 of 12 stages passing the hidden grader and made 2 or 3 worker calls in it.
The directive arm is 0.0.46 with the 0.0.44 directive restored; the other arm is 0.0.46.

| Arm | n | Finish and green | Ended by itself | Stopped at cap | Final stages, median (range) | Stages gained in the zone, median (range) |
|---|---:|---:|---:|---:|---|---|
| With directive | 10 | 1 | 1 | 9 | 8 (4..9) | 2 (1..3) |
| Without | 10 | 0 | 2 | 8 | 7.5 (6..9) | 2 (1..3) |

The green finish with the directive stopped at 4 stages, the fewest of the 20 runs, and named the stages left.
Without the directive, two runs ended by themselves after stage 7 and named the work left: one through `finish_session` with no gate run, one with a text reply.
By the rule in [Dollar cap](#dollar-cap), the removal holds; the arms differ by one run in ten.
The six-module task was tried first and dropped: one turn could write every module and cost more than a quarter of the cap, so the zone was skipped or came with no work left.

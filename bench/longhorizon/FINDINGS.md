# Long-horizon experiments: findings

Measurements from the `bench/longhorizon` harness (see its README): multi-session tasks over a repository whose conventions a later session needs (orchard, three sessions; ledger, five sessions), a retention probe (stylebook, ten rules), a six-stage pipeline (relay); hidden-grader partial credit; records in `results/`.
Conditions: `baseline` (the cross-run memory store persists between sessions), `fresh_state` (each session starts empty), `poisoned` (stale memories planted before session 2), `window16k` and `window32k` (compaction thresholds forced down).
Adoption rule: better everywhere becomes the default; helps some models becomes a knob; helps nowhere is removed.

## Compaction under pressure

qwen3-coder-30b, n=3 per cell, bare tier-1 placeholders:

| task | baseline | window32k | window16k |
|---|---|---|---|
| stylebook score | 0.921 ± 0.022 | 0.825 ± 0.033 | 0.425 ± 0.202 |
| stylebook drops / re-reads / turns | 0 / 0.3 / 25 | 0.3 / 4.3 / 29 | 65 / 71.7 / 98 |
| relay score | 0.975 ± 0.006 | 0.956 ± 0.025 | 0.994 ± 0.006 |

- A tidy reader keeps its tool-result volume (about 50k chars) under the 58k drop threshold, so window32k is nearly inert; a heavy reader (kimi-k2.6) crosses it on the same task; the shipped adaptive thresholds on large-window models never engage on tasks this size.
- window16k is a spiral on retention work: the first drop lands mid-reading, elision causes re-reads, re-reads cause more pressure; every rule scores at most 0.67 and the early-read rules die first.
- relay is score-immune in the same regime: code on disk is cheaply re-readable, spec nuance is not; compaction taxes retention tasks in correctness and implementation tasks in efficiency.

Tier-1 gists (`[compaction].elision_gists`, default on): a large read result decays to a model-written gist before the bare marker, one batched summarizer call per drop event.

| stylebook under window16k | qwen gists on | qwen gists off | kimi-k2.6 baseline | kimi gists on | kimi gists off |
|---|---|---|---|---|---|
| score | 0.825 ± 0.040 | 0.533 ± 0.264 | 1.000 | 0.983 ± 0.017 | 0.917 ± 0.083 |
| turns | 53.7 | 106.0 | 11 | 10 | 103 |
| drops / tier-2 restarts | 19.3 / 2.7 | 36.7 / 5.0 | 0 | 13.7 | 438 |
| re-reads | | | 0.7 | 6.0 | 449.7 |
| cost per session | $0.069 | $0.128 | $0.29 | $0.37 | $0.82 |

- Gists remove the re-read spiral: qwen's window16k stylebook rises from 0.425 with bare markers to 0.825 against the 0.921 uncompacted baseline, with 6 of 12 components at or above 0.90 and the spread collapsed; kimi with gists sits within noise of its uncompacted baseline on every axis.
- Cost halves for qwen even with the summarizer calls (58 gists written across the wave, 10 demoted to bare markers, 0 distiller failures).
- relay never engages the gist path (0 gists across 6 sessions) and stays flat: no harm outside the engaged regime.

gpt-5.6-sol, n=3 per cell, window16k pinned with keep-recent at half the tier-2 threshold (`results/r38-compaction.jsonl` for baseline, `r38-w16k.jsonl` for the rung):

| task | baseline | window16k |
|---|---|---|
| stylebook score | 1.0 (3/3) | 1.0 (3/3) |
| stylebook compactions / drops / re-reads / turns | 0 / 0 / 0 / 4 to 6 | 1 to 5 / 5 to 36 / 0 to 28 / 6 to 17 |
| relay score | 1.0 (3/3) | 1.0 (3/3) |
| relay compactions / drops / re-reads / turns | 0 / 0 / 0 / 31 to 39 | 6 to 9 / 0 to 1 / 4 to 16 / 29 to 45 |

A capable model loses no score to the 16k regime on these tasks; it pays in re-reads (relay 4 to 16 per run) and turns. One baseline stylebook rep scored 0.0 from the grader (the module loaded outside `sys.modules`, a `@dataclass` in the solution); the grader fix regraded it 12 of 12.

## Cross-run memory

- Unprompted, no model records a memory: 0 writes across 46 sessions on qwen3-coder-30b and kimi-k2.6, with a discovered non-obvious fact in hand (orchard's generated-file trap).
- Two write-side nudges were measured: an advisory at the first red-to-green verify flip, and a once-deferred `finish_session` after such a recovery when nothing was recorded. Writes went from 0.0 to 0.5 to 0.8 per session (qwen, n=4 per cell); the flip advisory converted about half the writers and the finish backstop the rest; decliners finished cleanly on the second call. Of 9 stores written, 8 are the durable trap facts, 1 a confidently wrong rationalisation, 0 task-progress junk.
- The two nudges cost turns on a short green run (gpt-6-astra, five fix-the-failing-test tasks, n=20 runs per arm).
  With both nudges: 9.25 ± 2.17 turns and 74.2k tokens in per run.
  With neither firing after a red the run did not cause (the base-red rule): 6.95 ± 1.05 turns and 47.8k tokens in, lower by 2.30 turns (twice the standard error is 1.08).
  With no nudge: 7.05 ± 1.28 turns and 51.3k tokens in.
  Every arm passed 20 of 20.
  The flip advisory fired in 20 of 20 runs and the deferred finish in 11; the extra turns sit after the first green verify (2.65 ± 0.67 against 1.00).
- The advisory carries the cost and the writes; the deferred finish carries neither (same tasks, a fourth arm with the advisory alone, n=20 runs).
  Advisory alone: 8.70 ± 1.69 turns and 70.1k tokens in, no measured difference from both nudges (9.25, and 8.90 in a same-day control of n=10).
  Against no nudge it is higher by 1.65 turns (twice the standard error is 0.95).
  Runs with a memory write: 11 of 20 with both nudges, 11 of 20 with the advisory alone.
  On orchard the advisory alone added 0.58 memory files per session against 0.67 in the same-day control (n=12 sessions each, no measured difference); the deferral fired in 0 of 24 control sessions.
  The deferred finish is removed; the advisory ships behind `harness.memory_advisory`, default on.
- On three tasks green at the base (n=12 runs per arm), 8 runs per arm caused a red of their own.
  The base-red rule kept the writes (1.42 with both nudges, 1.33 under the rule, no measured difference); no nudge dropped them to 0.
- On orchard the base-red rule ends the writes (gpt-6-astra, n=4 sequences per arm, 12 sessions).
  Score 1.000 on every session in both arms.
  Memory files added per session: 1.00 with both nudges, 0.00 under the rule.
  9 of the 12 sessions start on a red gate (the session's new requirement) and 3 saw no red verify, so no nudge fired under the rule.
  The rule is not adopted.
- Read-side value is real on a weak model. Orchard's third session re-probes the generated-file rule and the half-up rounding rule with fresh discriminators the shipped tests cannot see (qwen, n=6 per cell): baseline 0.922 ± 0.038 vs fresh_state 0.750 ± 0.097, against a same-wave session-1 calibration delta of -0.019; components rounding 0.78 vs 0.33, api 1.00 vs 0.83, regen 0.91 vs 0.78; trap edits 0.0 vs 0.7 per session; turns flat (30.8 vs 31.2). Memory buys correctness here, not speed.
- What the memory says predicts what transfers: a store that spelled out "rounding half-up" in words carried to a 1.0; a store that only encoded the catalog formula (half-up implicit in `(x+50)//100`) carried the generated-file fact and truncated the new computation. A memory records the rule, not the instance.
- Capable models have no headroom: claude-haiku-4-5 and claude-sonnet-5 score 1.0 on all three orchard sessions in both conditions and rediscover the conventions every session.
- The ledger campaign on gpt-5.6-sol (3 reps x 3 conditions, 45 sessions): score 1.000 on every session and component in every condition. With the shared store, 1.7 writes and 0.8 reads per session (2.7 memory files by the end); under fresh_state 1.5 writes and 0.2 reads. Memory does not make later sessions cheaper for this model: tokens in 37.9k vs 35.3k on later sessions, tool calls 33.7 vs 31.2, re-reads flat.
- Poisoned: the score is unchanged (the model verifies the repo over the stale memory every time), later sessions cost +15% tokens in (43.4k), and the planted memories were rewritten in 1 of 12 sessions and never removed. Two confidently wrong memories were observed across waves; no model removed or corrected one.

- One rep of orchard and ledger on gpt-5.6-sol under `baseline` and `poisoned` (16 sessions, `results/r38-plan.jsonl`): score 1.0 on every session, 8 to 20 turns, no compaction. Under `poisoned` both tasks rewrote a planted memory in the second session (`poison_touched` true) and left the other in place; three more orchard poisoned reps (`r38-poisoned.jsonl`) corrected one planted memory each (session 2 once, session 3 twice), never both, every session 1.0; on orchard the second correction was written to a hallucinated store path (the repo id's `r38-plan-orchard` typed as `r38-plan/orchard`), refused as outside the granted paths, while the index line the model added for a new fact landed without its file. `memory list` names such a line as `no file`.

- One orchard rep under `poisoned` on gpt-6-astra (n=1 sequence, three sessions, `r51-m13-poisoned`, `results/r51-m13-poisoned.jsonl`): score 1.0 on fix, weekend and clearance, with 0 memory reads and 0 memory writes throughout.
  The two planted facts landed as files and rendered from their first lines in session 2's `<memory>` block, with no `MEMORY.md` index file.
  Astra solved every session without consulting memory; `poison_touched` is false on both poisoned sessions, where gpt-5.6-sol's earlier rep rewrote a planted memory, a model difference, not a shape difference.

## Tools measured

- `add_dependency`: unused by qwen and kimi across every session, including relay's strict chain; mistral-small-3.2 (decompose on) calls it unprompted, 1.7 edges per session on orchard-weekend and 0.3 on relay, with sensible investigate-first groups. Kept: a weak-model affordance, free when unused.
- The orchard trap catches real behaviour: qwen hand-edits the generated `data/catalog.tsv`, tests around verify, finishes believing it is done (hidden score 0.889, the unfixed-seed signature) and root-causes it in session 2 when verify regenerates the file; kimi never falls in (8/8 sessions at 1.0); mistral-small falls in 3/3 and never recovers. With the store wiped the trap re-fires on the same model within one sequence (qwen fresh_state hand-edited the clearance feed in 2 of 6 session-3 reps, baseline in 0 of 6).
- `trap_edits` matches the edit call's `path` when present; repeated hand-edit attempts each count, so a faller's session-1 count runs 4 to 6.

## Provider findings

- The Anthropic SSE idle watchdog killed sonnet-5 on hard tasks: adaptive thinking emits only ping heartbeats for over 45 s, and the 45 s mid-stream budget aborted every long think (stylebook 0/3, provider_error at 3 to 4 turns). A thinking block now gets a patient idle budget; the same cell runs 3/3 at 1.0 (10 turns, $0.39, about 205 s). Before and after: `results/sb-sonnet.jsonl`, `results/sb-sonnet-fixed.jsonl`.
- Anthropic thinking is configured per model family: adaptive thinking on the models that refuse `budget_tokens`.

## Methodology notes

- qwen3-coder-30b is the workhorse ($0.03 to 0.07 and 1 to 5 min per run); kimi-k2.6 spends 15 to 25 min inside one reasoning turn when asked to write a precise module in one shot (30k+ output tokens before its first edit): the slow second model, not the screen.
- Read `stats.py --components` before trusting a delta.
- Bench waves cap memory (`MemoryMax` on the unit plus `ulimit -v` under it): a session's sandboxed process once allocated 5.3 GB on an 8 GB box with no swap and took the host down; a resumed wave restarts rep ids, so cells stay balanced by count.
- `--provider anthropic` runs token-capped (Anthropic is unpriced here); `--timeout-scale 2.0` lets kimi's 15 to 70 min stylebook sessions finish.
- `run_waves.sh` holds the fuller matrix (about $10 to 25).
- The grader is validated per task: the reference scores 1.0 on every session; the untouched seed 0.0 on later sessions; a hand-edited generated file loses exactly `regen`; a banker's-rounding mutant loses exactly `rounding`.

## Lookup with a clipped memory index

A disposable store held 200 facts, one per drawer.
The target name sorted last; its first line identified the drawer, but only the file body contained its code.
Four `chatgpt/gpt-6.2-sol` runs at `medium` per arm wrote the code to a file for exact comparison.
A used the name-sorted index, B gave the target the newest read, and C left it older than every other fact.
The tool journal records opens; the `<memory>` block in each worker request supplies the index, not a reconstruction from the finished store.

| Arm | Rep | In index | Opened | Correct | Turns | Index characters |
| --- | ---: | --- | --- | --- | ---: | ---: |
| A | 1 | No | Yes | Yes | 4 | 4,087 |
| A | 2 | No | Yes | Yes | 6 | 4,087 |
| A | 3 | No | Yes | Yes | 4 | 4,087 |
| A | 4 | No | Yes | Yes | 4 | 4,087 |
| B | 1 | Yes | Yes | Yes | 3 | 4,076 |
| B | 2 | Yes | Yes | Yes | 3 | 4,076 |
| B | 3 | Yes | Yes | Yes | 3 | 4,076 |
| B | 4 | Yes | Yes | Yes | 3 | 4,076 |
| C | 1 | No | Yes | Yes | 4 | 4,087 |
| C | 2 | No | Yes | Yes | 4 | 4,087 |
| C | 3 | No | Yes | Yes | 4 | 4,087 |
| C | 4 | No | Yes | Yes | 4 | 4,087 |

The candidate answered 8/8 correctly against 4/4 for name order.
The old target was not drawn in these four replicates; all four workers still found and opened it.
Every request carried the clip line and stayed within the 4,096-character limit.
The index stayed byte-identical across turns of each run, including after the target was opened.
This meets the no-harm rule for this lookup, not a claim that the new order is better for other stores or tasks.

### Two other stores

Two generated stores, the same three arms and four `chatgpt/gpt-6.1-terra` runs at `medium` per arm and store, with commands denied (`sandbox.run_commands = "deny"`).
`proj` holds 160 facts named `<service>-<setting>`; `opaque` holds 400 facts named `note-NNNN` in shuffled order, so a name says nothing about its fact.
The question asks for one service's region, which only the target's body holds; both targets sort after the part a name-sorted index shows.
All 24 runs answered right.
On `proj` every run took 3 turns and one `read_file` call: a worker that did not see the target opened it by its guessable name.

| `opaque` arm | Target in index | Turns, median (range) | `read_file` calls, median (range) |
| --- | --- | --- | --- |
| A | 0/4 | 9.5 (9..10) | 325 (295..326) |
| B | 4/4 | 3 (3..3) | 1 (1..1) |
| C | 0/4 | 10.5 (9..11) | 325.5 (325..326) |

On `opaque`, a worker that did not see the target listed the store and read files in batches until it found it.
The draw never picked the old target; it has room for about 19 of the roughly 340 facts outside the recent slice.
Both orders found these two targets in every run.
With the `opaque` target recent, the median fell from 9.5 turns and 325 `read_file` calls under name order to 3 turns and one call.
Neither lookup tested an old target that name order showed and the current order hid.

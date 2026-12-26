<!-- Generated from docs/architecture_template.md by docs/gen_diagrams.py; edit that, then regenerate. -->
# Architecture

What an operator sees is in [Usage](usage.md), every setting in [Configuration](config.md), the threat model in [Security](security.md), and the saved formats in [Formats](formats.md) and [Data contracts](data-contracts.md).

## Layering

The layers are `ui -> app -> harness -> tools -> sandbox`.
A layer imports only the layers below it.

```mermaid
graph TD
    n_ui["ui"]
    n_app["app"]
    n_harness["harness"]
    n_tools["tools"]
    n_sandbox["sandbox"]
    n_ui --> n_app
    n_app --> n_harness
    n_harness --> n_tools
    n_tools --> n_sandbox
```

- An edge means "imports from".
- A dashed edge would mark an import that climbs the stack.
- `harness` is the loop plus every primitive it calls in a turn.
- `app` composes executions into lifecycles.
- Any layer may also import the shared packages and modules: `budget`, `budget_children`, `budget_summary`, `budget_usage`, `child_env`, `child_records`, `config`, `context`, `credit_usage`, `directive`, `errors`, `evidence`, `grammar`, `graph`, `host_path`, `installs`, `journal_tail`, `json_input`, `json_shape`, `kinds`, `llm_json`, `machine`, `mcp`, `media`, `models`, `name_rule`, `net_safety`, `operator_input`, `pack`, `pack_manifest`, `path_safety`, `paths`, `portable`, `prompts`, `providers`, `review_records`, `sessions`, `task_text`, `terminal`, `token_usage`, `unicode_text`, `vcs`, `viewmodel`, `words`.
- [tach](https://docs.gauge.sh/) records every edge in [tach.toml](https://github.com/agent6-dev/agent6/blob/master/tach.toml).

## Packages

- **[`agent6`](https://github.com/agent6-dev/agent6/tree/master/src/agent6)**: agent6 is a coding agent that jails model commands and uses editable state machines.
    - `__version__` here is the one version every surface reads.
    - Main modules: `kinds`, `paths`, `errors`, `budget`, `directive`, `evidence`, `pack`.
- **[`ui`](https://github.com/agent6-dev/agent6/tree/master/src/agent6/ui)**: Present agent6: the four front-ends and the helpers beside them.
    - The top layer and the composition root: it imports every layer, and no layer imports it.
    - The front-ends are `cli`, `tui`, `web` and `acp`, and `telemetry` exports session journals.
    - Main modules: `spawn`, `steer`, `directive_actions`, `directive_completion`, `keymap`, `notify`, `btw`, `mcp_server`.
- **[`ui/acp`](https://github.com/agent6-dev/agent6/tree/master/src/agent6/ui/acp)**: Serve the Agent Client Protocol: agent6 driven by an editor.
    - A front-end: it may import every layer and the shared `ui` helpers, never another front-end.
    - It reports through the viewmodel fold and acts through `SessionFrontend`, like the other three.
    - ACP's `initialize` is a capability exchange, so it maps onto `FrontendCapabilities`.
    - Every path is absolute and line numbers are 1-based, as the spec states.
    - ACP's client-owned `fs/*` and `terminal/*` are not adopted: the operator's jail does that work.
    - Main modules: `server`, `session`, `prompt`, `runner`, `stream`, `updates`, `model`, `wire`.
- **[`ui/cli`](https://github.com/agent6-dev/agent6/tree/master/src/agent6/ui/cli)**: The agent6 command-line interface.
    - The entry point that wires a run: it imports every other `ui` package, and none imports it.
    - `entry` parses argv and looks up the command in `_DISPATCH`.
    - `entry_work` handles `run`, `plan`, `ask`, `resume` and `fork`.
    - `entry_sessions` handles `attach`, `steer`, `stop`, `answer`, `exec`, `forward` and `sessions`.
    - The console script and the tests enter through `entry.main` and `entry.cli_main`.
    - Main modules: `entry`, `run`, `sessions_cmds`, `machine_cmds`, `config_cmds`.
- **[`ui/telemetry`](https://github.com/agent6-dev/agent6/tree/master/src/agent6/ui/telemetry)**: The telemetry exporter: a reader of session journals beside the four front-ends.
    - It imports `viewmodel`, `sessions` and `config`, and no layer below `ui`.
    - `otlp` and `prometheus` encode the projection's records, and neither opens a socket.
    - Main modules: `export`, `otlp`, `prometheus`.
- **[`ui/tui`](https://github.com/agent6-dev/agent6/tree/master/src/agent6/ui/tui)**: The terminal UI: the hub and the run views over a session's event stream.
    - A front-end: it may import every layer and the shared `ui` helpers, never another front-end.
    - It runs outside the worker's process and reads `<session-dir>/logs.jsonl` from disk.
    - The render-ready state and the tailer live in `agent6.viewmodel`.
    - It answers through `agent6.sessions.ipc` and spawns through `agent6.ui.spawn`.
    - Main modules: `app`, `home`, `dashboard`, `conversation`, `composer`.
- **[`ui/web`](https://github.com/agent6-dev/agent6/tree/master/src/agent6/ui/web)**: Serve the browser front-end.
    - A front-end: it may import every layer and the shared `ui` helpers, never another front-end.
    - `agent6 web [target]` serves one page from a stdlib `http.server`, fed by JSON and SSE endpoints.
    - The endpoints use the folds (`agent6.viewmodel`), spawn (`agent6.ui.spawn`) and answer files (`agent6.sessions.ipc`) every other front-end uses.
    - The server binds loopback, and a non-loopback bind is opt-in under `[web]`.
    - Remote access is expected behind `tailscale serve`.
    - No secret is ever served.
    - Main modules: `server`, `server_get`, `server_post`, `page`, `model`, `actions`, `sse`.
- **[`app`](https://github.com/agent6-dev/agent6/tree/master/src/agent6/app)**: Compose executions into the run, resume, fork and machine lifecycles.
    - App owns what spans executions: the manifest, the writer lock and the providers.
    - The loop and every primitive it calls in a turn belong to `harness`.
    - A front-end injects what app cannot do itself: `frontend.SessionFrontend` and `parallel.child_runtime.ChildRuntime`.
    - Output goes through the injected `reporter.Reporter`, never a direct `print`.
    - Main modules: `run`, `resume`, `fork`, `execution`, `parallel`, `merge`, `finalize`, `stop`.
- **[`app/machine`](https://github.com/agent6-dev/agent6/tree/master/src/agent6/app/machine)**: Compose the machine engine behind `agent6 machine run` and `create`.
    - Part of `app`: it imports `agent6.machine`, `harness` and the layers below, never `ui`.
    - It resolves one config per state and runs the sandbox, egress and budget preflight.
    - It spawns the runner of each `agent` state.
    - `ui/cli/machine_cmds.py` keeps argv adaptation and console rendering.
    - Main modules: `run`, `create`, `agent`, `check`, `state_configs`, `scriptcheck`.
- **[`app/parallel`](https://github.com/agent6-dev/agent6/tree/master/src/agent6/app/parallel)**: A group's child sessions: their launch files, spawning, relay, waiting, resume and import.
    - The dispatcher the loop runs is `harness.parallel`.
    - Main modules: `children`, `child_runtime`, `child_results`, `launch`, `relay`, `wait`, `results`, `resume`.
- **[`app/review`](https://github.com/agent6-dev/agent6/tree/master/src/agent6/app/review)**: The reviews an operator starts or acts on: finding actions, `/review` and `sessions review`.
    - The panel the loop runs itself is `harness.review`.
    - Main modules: `actions`, `directive`, `recap`.
- **[`app/session`](https://github.com/agent6-dev/agent6/tree/master/src/agent6/app/session)**: What the run and resume lifecycles share: a session's preparation, runtime, config and pruning.
    - Main modules: `prepare`, `runtime`, `setup`, `prune`.
- **[`harness`](https://github.com/agent6-dev/agent6/tree/master/src/agent6/harness)**: Run the agent loop over one execution of a session.
    - Harness is the loop plus every primitive it calls in a turn.
    - `Harness` in `loop` drives one execution: provider calls, tool dispatch, guards, gates, snapshots.
    - What spans executions belongs to `app`, which composes executions into lifecycles.
    - The package re-exports nothing: import the submodules directly.
    - Main modules: `loop`, `provider_call`, `guards`, `finish_gates`, `parallel`, `run_chain`.
- **[`harness/compaction`](https://github.com/agent6-dev/agent6/tree/master/src/agent6/harness/compaction)**: Context compaction: its driver, the elision of old tool results, its rules and its window.
    - `driver.default_strategy` picks the built-in strategy for the driving route.
    - Main modules: `driver`, `strategy`, `rules`, `elision`, `window`, `retention`, `cold_start`.
- **[`harness/parallel`](https://github.com/agent6-dev/agent6/tree/master/src/agent6/harness/parallel)**: The children a run dispatches: their dispatch, merge, ranking, panels and recovery.
    - `[harness.parallel]` configures it.
    - `app.parallel` clones, spawns, awaits and imports each child.
    - Main modules: `dispatch`, `merge`, `rank`, `panel`, `recovery`, `work`.
- **[`harness/prompt`](https://github.com/agent6-dev/agent6/tree/master/src/agent6/harness/prompt)**: The run's system prompt and first message: the block fillers, the repo context and the preview.
    - The text the fillers render is the leaf package `agent6.prompts`.
    - Main modules: `blocks`, `repo_context`, `preview`.
- **[`harness/review`](https://github.com/agent6-dev/agent6/tree/master/src/agent6/harness/review)**: The review panel the loop runs: its gate, reviewers and history.
    - The reviews an operator starts (`/review`, `sessions review`) are `app.review`.
    - Main modules: `gate`, `panel`, `verdict`, `history`.
- **[`harness/tasks`](https://github.com/agent6-dev/agent6/tree/master/src/agent6/harness/tasks)**: The run's task graph in the loop: the focus, the operator's tasks and the standing goal.
    - Part of `harness`: every module reads `graph`, and none imports `app` or `ui`.
    - Main modules: `focus`, `operator_tasks`, `standing`.
- **[`harness/verify`](https://github.com/agent6-dev/agent6/tree/master/src/agent6/harness/verify)**: The verify gate: when the harness runs it, its scoped retry and its verdict.
    - Main modules: `gate`, `scope`, `verdict`, `child`.
- **[`tools`](https://github.com/agent6-dev/agent6/tree/master/src/agent6/tools)**: Tool dispatch and the schemas exposed to the LLM.
    - The package itself loads nothing: import the submodule you need.
    - Main modules: `schema`, `dispatch`, `command_tools`, `fs_tools`, `policy`, `results`.
- **[`sandbox`](https://github.com/agent6-dev/agent6/tree/master/src/agent6/sandbox)**: Host and kernel detection, the Landlock ABI probe, the jail launcher and the listed-hosts proxy.
    - The bottom layer: every layer may import it, and it imports only root-level modules.
    - Main modules: `jail`, `jail_session`, `detect`, `container`, `landlock`.
- **[`config`](https://github.com/agent6-dev/agent6/tree/master/src/agent6/config)**: The config models, file IO and layered resolve.
    - A shared package: any layer may import it, and it imports no layer.
    - The IO and layering are imported from `agent6.config.io` and `agent6.config.layer`.
    - `write_entries` edits named entries and the reviewer roster through `write`.
    - `write` manages the config lock and preset edits.
    - `write_validation` checks each edit before publishing it atomically.
    - Main modules: `model`, `layer`, `io`, `write`, `secret_store`.
- **[`context`](https://github.com/agent6-dev/agent6/tree/master/src/agent6/context)**: Store repository memory and discover operator-installed skills.
    - A shared package: any layer may import it, and it imports no layer.
    - Main modules: `memory`, `skills`.
- **[`graph`](https://github.com/agent6-dev/agent6/tree/master/src/agent6/graph)**: The task graph: one session's persistent plan.
    - A shared package: any layer may import it, and it imports no layer.
    - The worker, the planner and the operator's steering mutate it through one `GraphCurator`.
    - The curator owns the graph files in the session dir: `graph.jsonl`, `graph/*.md`, `cursor.json`.
    - The `worker.lock` flock keeps one writer, and the per-mutation flock also serialises fork's copy.
    - The session dir lives under the state base, which the jail masks under `full`.
    - Main modules: `curator`, `models`, `storage`, `order`, `replay`.
- **[`machine`](https://github.com/agent6-dev/agent6/tree/master/src/agent6/machine)**: State machines: declarative, replayable mini-agents.
    - A shared package: it imports `sandbox` and no layer above it.
    - The engine drives a machine deterministically over an append-only journal.
    - The journal gives crash recovery and offline replay.
    - An `agent` state runs an agent6 loop through an injected runner.
    - Main modules: `schema`, `semantics`, `engine`, `execution`, `journal`, `live_world`, `graph`.
- **[`mcp`](https://github.com/agent6-dev/agent6/tree/master/src/agent6/mcp)**: MCP wire rules shared by config, client and server.
    - Main modules: `protocol`, `headers`, `credential`, `challenge`.
- **[`models`](https://github.com/agent6-dev/agent6/tree/master/src/agent6/models)**: The provider model catalog: cached listings, prices, capabilities and validation.
    - A shared package: any layer may import it, and it imports no layer.
    - The package re-exports nothing.
    - That keeps `budget -> models.pricing` and `models.cache -> providers -> budget` acyclic.
    - Main modules: `cache`, `pricing`, `registry`, `validate`, `choices`.
- **[`prompts`](https://github.com/agent6-dev/agent6/tree/master/src/agent6/prompts)**: Static prompt text: the strings agent6 sends to models.
    - A shared leaf: any layer may import it, and it imports no other agent6 package.
    - The text is pure, with `{...}` placeholders its callers fill.
    - Main modules: `loop`, `review`, `review_directive`, `compaction`, `machine`.
- **[`providers`](https://github.com/agent6-dev/agent6/tree/master/src/agent6/providers)**: Model providers behind one `provider_calls.Provider` protocol.
    - A shared package: it imports `sandbox` and no layer above it.
    - The providers are interchangeable, and `[models.<role>]` routes each role.
    - Main modules: `anthropic`, `openai`, `responses`, `chatgpt`, `claude_code`, `provider_types`.
- **[`sessions`](https://github.com/agent6-dev/agent6/tree/master/src/agent6/sessions)**: Session identity and on-disk state.
    - A shared package: any layer may import it, and it imports no layer.
    - The package re-exports nothing: import the submodules directly.
    - Main modules: `id`, `layout`, `manifest`, `journal`, `event_log`, `lock`, `ipc`, `process`.
- **[`vcs`](https://github.com/agent6-dev/agent6/tree/master/src/agent6/vcs)**: Version control for agent6's own commits, refs and merges.
    - A shared package: it imports `sandbox` and no layer above it.
    - Git lives in the `git` sub-package, and only this package's modules import its runner.
    - The package spells no push, `--force`, history rewrite or `reset --hard`.
    - A public function that starts git is marked `@backend.routed`: under another `git.backend` it runs the function of its name in `agent6.vcs.<backend>`, and the runner starts no git.
    - During a clone sweep, `sessions prune` supplies `GitPolicy.check_checkout` so the router checks the open directories before calling either backend.
    - Main modules: `backend`, `commit_message`, `commit_graph`, `review`, `review_rule_reader`.
- **[`vcs/git`](https://github.com/agent6-dev/agent6/tree/master/src/agent6/vcs/git)**: agent6's own git: the hardened runner, its policy, reads, writes, diffs and snapshots.
    - Part of `vcs`: it imports `sandbox` and no layer above it.
    - At or under a checkout with a `.git` access record, git starts in that checkout's jail (`jailed`), which the `GitPolicy.jail` the composition root hands over opens (`tools/git_jail.py`).
    - There, agent6 opens no file by name in the checkout, its `.git` or the jail's temp folder: fixed `/bin/sh` scripts do that work in the jail (`command.file_command`).
    - Both backends return the merge results defined in `commit_data`.
    - Main modules: `command`, `policy`, `ops`, `index_ops`, `merge_ops`, `worktree_ops`, `read`, `ref_read`, `status_read`, `tree_read`, `history`, `files`, `fetch`, `snapshots`.
- **[`vcs/gitoxide`](https://github.com/agent6-dev/agent6/tree/master/src/agent6/vcs/gitoxide)**: The gitoxide backend: the twins `git.backend = "gitoxide"` runs, over the helper program.
    - Part of `vcs`: it imports no layer above it.
    - Each module holds the twins of one git module's routed functions, with the same names and signatures.
    - `helper` starts the agent6-gitoxide program and checks its reply.
    - Nothing here starts git, and no module under `agent6.vcs.git` imports this package.
    - Main modules: `helper`, `read`, `ref_read`, `status_read`, `tree_read`, `ops`, `index_ops`, `merge_ops`, `worktree_ops`, `history`, `files`, `fetch`, `review`.
- **[`viewmodel`](https://github.com/agent6-dev/agent6/tree/master/src/agent6/viewmodel)**: Fold the JSONL event stream into the render-ready state every front-end paints.
    - A shared package: any layer may import it, and it imports no layer.
    - The CLI, the TUI, the web UI and ACP fold the same `<session-dir>/logs.jsonl` through it.
    - The folds are pure functions over frozen dataclasses, with no I/O and no async.
    - A viewer in any language mirrors `SessionState` and `MachineState` field for field.
    - Main modules: `transcript`, `listing`, `review`, `receipt`, `wire`, `telemetry`, `tail`.
- **[`viewmodel/machine`](https://github.com/agent6-dev/agent6/tree/master/src/agent6/viewmodel/machine)**: A state machine as the surfaces read it: its logs, its state and its watch stream.
    - Part of `viewmodel`: it imports `agent6.machine` and no layer.
    - Main modules: `state`, `logs`, `watch`.
- **[`viewmodel/session`](https://github.com/agent6-dev/agent6/tree/master/src/agent6/viewmodel/session)**: A session as the surfaces read it: its core fold, its log scan and its status words.
    - Part of `viewmodel`: it imports no layer.
    - Main modules: `core`, `state`, `log`, `status`, `records`, `view`.

## Units of work

| Unit | Meaning | Bound |
|---|---|---|
| machine | a state-machine instance: each of its agent states hands one task to the harness | the `.asm.toml` and its journal |
| group | a `/parallel` group: N sessions on one task | the parent's session |
| session | one task's durable record: its dir, journal, task graph, chain of commits and memory use | the id, which holds several executions |
| execution | one continuous run of the harness over a session, from a `run`, `resume` or `fork` to an end | `max_turns` and the budget cap, re-armed per execution |
| turn | one harness loop iteration: a model call and the tool dispatch, advisors, gates and notices for its answer (a prose-only answer is a turn too) | its number in the session: a resume continues the count, and each execution gets its own `max_turns` allowance |
| tool call | one tool the model asked for inside a turn (a finish is the last one executed) | one dispatch |
| commit | one entry in the session's git history | its sha |
| checkpoint | saved harness state for resume | its checkpoint file |
| task | one node in the task graph | its task id |

An `ask` REPL starts the session with its first question and resumes it with each later one.
`run` is the mode beside `plan` and `ask`, and the command that opens a session.

## The run lifecycle

- `run_task` in `app/run.py` composes a run's stages, and `resume_task` in `app/resume.py` a resume's.
- The steps both take before the execution body live in `app/session/prepare.py`, with `hold`, the one teardown both end in.
- The body both share is `run_execution` in `app/execution.py`.
- `end_auto_stash` is last because `hold` runs it on every exit path.

```mermaid
graph TD
    n_run_task["run_task"]
    n_session_config["session_config"]
    n_headless_check["headless_check"]
    n_route_preflight["route_preflight"]
    n_hold_workspace_and_select_isolation["hold_workspace_and_select_isolation"]
    n_git_preflight["git_preflight"]
    n_write_session_manifest["write_session_manifest"]
    n_build_session_providers["build_session_providers"]
    n_infer_verify_if_unset["infer_verify_if_unset"]
    n_settle_gate["settle_gate"]
    n_build_session_tools["build_session_tools"]
    n_wf_resume["wf.resume"]
    n_wf_run["wf.run"]
    n_finalize_auto_merge["finalize_auto_merge"]
    n_session_exit_code["session_exit_code"]
    n_print_session_end["print_session_end"]
    n_session_end["session_end"]
    n_end_auto_stash["end_auto_stash"]
    n_run_task --> n_session_config
    n_session_config --> n_headless_check
    n_headless_check --> n_route_preflight
    n_route_preflight --> n_hold_workspace_and_select_isolation
    n_hold_workspace_and_select_isolation --> n_git_preflight
    n_git_preflight --> n_write_session_manifest
    n_write_session_manifest --> n_build_session_providers
    n_build_session_providers --> n_infer_verify_if_unset
    n_infer_verify_if_unset --> n_settle_gate
    n_settle_gate --> n_build_session_tools
    n_build_session_tools --> n_wf_resume
    n_wf_resume --> n_wf_run
    n_wf_run --> n_finalize_auto_merge
    n_finalize_auto_merge --> n_session_exit_code
    n_session_exit_code --> n_print_session_end
    n_print_session_end --> n_session_end
    n_session_end --> n_end_auto_stash
```

## A run

- A run is one conversation: one system prompt, one model driving tool calls, a harness around it.
- The harness dispatches the tools, snapshots the state and meters the budget.
- `budget.BudgetTracker` owns the locked counters and copies them into a `budget_usage.BudgetSnapshot` for readers.
- Text enters the conversation and the session as valid Unicode (`unicode_text.py`): a split surrogate pair joins into its character, and a lone surrogate becomes U+FFFD.
- Multi-step work is the next tool call in the same conversation: no planner-to-worker handoff, no separate reviewer by default.
- `harness/loop.py` starts or resumes the execution and owns its cached services.
- `harness/loop_opening.py` builds the opening conversation and seeds the task graph.
- `harness/loop_drive.py` drives the turns, calls the model and checks for operator requests between turns.
- `harness/loop_prepare.py` adds notices, handles compaction and checkpoints the conversation before the call.
- `harness/loop_tools.py` dispatches tool calls and runs the verify, commit, metric and review steps.
- The advisors (`guards`, `metric_rules`, `quiet_turns`) and the finish gates (`finish_gates`) run in a declared order.
- `harness/loop_advice.py` builds the turn context and applies the advisors' answers and gate refusals.
- A run ends through `finish_session` in run mode and `finish_planning` in plan mode.
- The harness writes `plan.md` only after `finish_planning` passes the final stop check.
- Ask mode has neither and ends on its final prose.
- After an accepted finish for the opening job, the run continues with the [operator's queued tasks](#the-curator-and-its-locks).
  The default [`compaction.clear_at_task_start = "off"`](usage.md#compaction) keeps the same conversation across tasks.
- `harness/loop_finish.py` checks stops, hands over queued work and records how the run ended.
- The end of the run emits `session.stop` and returns control to the front-end.

After a finish passes the gates, `loop_finish.handover` applies pending operator requests before checking for queued work:

```mermaid
flowchart TD
    pre["pre-call: snapshot,<br/>nudge, compact"] --> model["provider call, streamed<br/>steer interrupts"]
    model --> tools["tool dispatch"]
    tools --> hgate["harness gate run<br/>(models.worker.verify)"]
    hgate --> commit["auto-commit + metric"]
    commit --> review["review triggers"]
    review --> gates{"finish<br/>requested?"}
    gates -->|accepted| queue{"only work waiting<br/>on the opening job?"}
    queue -->|yes| pass["pass opening job + name queued work"]
    pass --> pre
    queue -->|no| done(["finished"])
    gates -->|deferred| notices["notices + stop checks"]
    gates -->|no| notices
    notices -->|budget, no progress, abort| stopped(["stopped, resumable"])
    notices -->|continue| pre
```

## Snapshots

- `loop_state.json` is rewritten before each model call and again after the turn's tool results land (`loop_resume.save_resume_snapshot`).
- Only the pre-call write also writes `checkpoints/<NNNN>.json`, so `fork --at-turn N` has one meaning.
- `agent6 resume` rehydrates from `loop_state.json`, and `agent6 fork --at-turn N` materializes the matching checkpoint.
- `turn_in_flight.json` records a turn's tool calls, and each result that returned, while they dispatch.
- Snapshots, checkpoints and in-flight results keep [saved output](security.md#saved-outputs) references off the provider wire.
  A fork copies the files its checkpoint names.
- A resume after a stop or a crash during dispatch runs none of that turn's calls again.
  The model gets the results that returned, and one line for each other call saying it was interrupted.

## Verification

- `harness/verify/gate.py` schedules automatic verification according to `models.worker.verify`.
- The harness's run goes through the same dispatcher path as the model's `run_verify_command`, approvals included.
- A pytest gate that overruns `harness.verify.timeout_s` can re-run scoped to the tests nearest the run's diff (`harness/verify/scope.py`).
- A failed gate returns the finish request to the model up to `harness.verify.retries` times.
- In a plain run, after a green verify or an editing step, `models.worker.settled_notice_after_turns` (off by default) idle turns draw one nudge saying `finish_session` ends the run; progress or a command restarts the count.
- `evidence.VerificationEvidence` records each attempt with its command, scope, before and after trees and outcome.
- A pass covers the final tree only when both observations and the end tree match.
- [Verification](usage.md#verification) and [`[harness.verify]`](config.md#harnessverify) state what each setting does.

## Commits and the working tree

- Per-turn commits go through `vcs/git/merge_ops.py`, outside the worker's jail, onto the run's detached chain `refs/agent6/<id>/head` (`harness/run_chain.py`, `harness/run_checkpoint.py`).
- Git runs from the agent's own process, so the read-only bind of `.git` stops the worker without stopping the harness's commits.
- Where the worker's commands can write `.git`, agent6's git runs in that checkout's own jail.
- Each commit is staged through a temp index, so the operator's HEAD never moves during a run.
  Advancing the run's branch updates the index and working tree only where that branch is checked out.
- A turn the gate judged green commits as verified, and every other editing turn commits as a checkpoint.
- `git.branch_per_run` also advances a visible `agent6/<id>` branch.
- `sessions merge` consolidates the chain according to `git.merge_method`.
- `[git].control = "model"` turns the chain off: the model's own commits are the record.
- Files untracked at start are the operator's: the run records them in `untracked-at-start` and never commits them.
- Uncommitted changes to tracked files follow `[git].dirty_tree` at a run's start and on a resume (`app/resume_tree.py`).
- `app/resume_chain.py` decides where a resumed run's chain continues from after a merge.
- [Git](security.md#7-git), [`[git]`](config.md#git) and [Resume and fork](usage.md#resume-and-fork) state the rules.

## The curator and its locks

- An in-process `GraphCurator` (`graph/curator.py`) owns the task graph: `graph.jsonl`, `graph/**/*.md` and `cursor.json`.
- The agent constructs one curator per run.
- The worker, the planner and the operator's steering all mutate through it.
- Every mutation validates against a pydantic schema before it applies.
- Two live curators would cache the graph independently and lose the first writer's parent-child links.
- `run`, `resume` and `fork` take a single-writer flock on `<session-dir>/worker.lock`, and a second process refuses.
- A crashed writer releases on death, so a resume after a crash never blocks.
- A per-mutation flock on the session dir guards a concurrent `fork`'s read of the graph.
- One live run-mode worker per checkout is the level above: a flock on `<state-dir>/locks/<checkout-id>.lock` (`sessions/lock.py`).
- A second `agent6 run` parks: the manifest keeps its task, pins, standing goal and parallel tasks (`parked`), and `agent6 resume ID` starts it once the checkout is free.
- A start that parks moves the steer it was given into `steers/`, where the next start finds it.
- Plan and ask expose no edit tools and spawn freely.
- A run's children work in isolated clones.

The graph is a side store: it never picks the next tool.

- `add_task` and `update_task` write it, with cycle-checked `depends_on` edges, and `list_tasks` reads it back.
- A run starts with the opening job, the root task, `in_progress`.
    - `update_task` cannot mark the root `passed`, `skipped` or `obsolete`.
- A subtask gets a focus banner when focus changes or a summary replaces the history (`harness/tasks/focus.py`).
  The first message already names the opening job.
- `/task`, `/standing` and `run --standing` add children that depend on the root.
- On resume, `/task <text>` travels as `--steer` until preflight passes, then enters the task queue instead of the steer inbox.
- Open subtasks share one count of returned finishes, excluding standing goals and operator tasks waiting on the opening job.
    - Model-created tasks hold a finish until `models.worker.task_finish_retries` returns, operator-queued tasks until three.
- When only that queue remains, an accepted finish passes the root with the summary as its note.
    - The harness lists the waiting tasks before the next focus banner, without spending a refusal.
    - `review.when = "finish"` applies both at this handover and at the end.
    - A resume keeps the root passed, so queued work need not wait for the resume's steer to finish.
- An accepted prose finish with no work left also passes the root before an interactive run parks.
- A standing goal (`run --standing "<goal>"`, `/standing`) is the never-passing fallback: the soft endings re-enter it, and only the operator retires it.
- [`harness.standing_patience`](config.md#harness) limits consecutive rounds of standing work without a tool call.

## Compaction

- The driving route reports what its endpoint does with history (`provider_types.EndpointCompaction`).
- `harness.compaction.driver.default_strategy` picks `driver.Endpoint` or `driver.Tiered` once per execution.
- Both strategies use the same size, manual and idle triggers.
- `Tiered` replaces eligible tool results with placeholders and restarts from a summary when the conversation outgrows the [compaction limits](config.md#compaction).
- `Endpoint` leaves earlier messages intact and asks the endpoint to clear results or write the summary.
- After a [length refusal](usage.md#compaction), `harness/loop_drive.py` retries the worker request at most once per turn, only if a local restart shortens the conversation.
- On a resume, `harness/compaction/cold_start.py` compares the last worker request's route and time with the current route and its idle limit.
- `retention.select` applies the operator, turn and character caps to local restarts.
- Both strategies handle `/clear` locally before the next worker call, ahead of cold-start and summary checks.
  The clear keeps the [current request](usage.md#compaction) outside the quote caps and no optional turns.
  With nothing to drop, a manual clear records `compact.refused`.
- For [task-start clears](usage.md#compaction), `harness/tasks/focus.py` counts the first call on a task and its ancestors once per execution.
  The first call seeds the set of started tasks from task statuses without saving it in the checkpoint.
- A successful clear records `compact.cleared`.
- The task graph survives a restart: the current task re-surfaces.
- `/pin <text>` survives every restart word for word, under a 4000-character total cap.
- A custom strategy is an object with `compact(self, context: strategy.Context) -> bool`, passed as `driver_parts.assemble(compactor=...)`.
- `harness/compaction/strategy.py` defines that protocol and its optional siblings.
- [Compaction](usage.md#compaction), [Anthropic Messages](providers.md#anthropic-messages) and [`[compaction]`](config.md#compaction) state the behaviour.

## Memory and skills

- Repo memory is one fact per markdown file under `<state-dir>/memory/`, with an index rendered from each file's first non-empty line (`context/memory.py`).
- The `<memory>` index stays in name order when it fits.
- Over the cap, about three quarters shows facts by latest read or write; the rest is a random draw from the remaining facts, fixed for the execution.
- The worker writes through the ordinary edit tools under a narrow grant, in-process only.
- The jail never mounts the store.
- Run mode writes, and plan and ask read.
- A machine's `read_only` state gets no index (`loop_opening.load_memory_index`).
- `<state-dir>/memory-use.json` records each fact's writes and reads, and `agent6 memory list` prints it.
- When skills are on, `context/skills.py` discovers them once at execution start.
  It searches `[skills].extra_dirs` before `<data-dir>/skills/`.
- Startup warnings check all discovered skills, including disabled ones.
- Command preparation passes the same discovery result to the dispatcher for the prompt and `use_skill`.
- A fresh run's prompt includes the text of `always` skills and an index of other enabled skills.
  A resume keeps the session's original system prompt.
- `tools/skill_folders.py` prepares [read-only skill grants](security.md#skills) when the jail starts.

## Tool dispatch

- Every tool call passes the same gates: audit events wrap it, the mode backstop refuses an out-of-surface name, MCP calls take an approval, and the handler table routes the rest by name.
- `tools/schema.py` is the fixed tool surface, and `harness/toolset.py` picks the subset each mode exposes.
- `tools/dispatch.py` owns routing, approvals, verification evidence and the jail session lifecycle.
- `app/session/mcp_roster.py` selects the MCP servers for one execution.
  The roster keeps a rejected editor entry's position, transport and reason without its launch data.
  The dispatcher reads each running server's approval policy from the spec `MCPManager` started it with.
- `tools/mcp_client.py` owns the state of each MCP connection and the process for each stdio server.
  `tools/mcp_wire.py` exchanges messages over stdio or HTTP using that state.
  Both transports use `mcp/redaction.py` to remove each server's private inputs from [MCP replies](security.md#mcp-replies).
  `tools/mcp_handshake.py` negotiates the revision and keeps the request deadline across retries.
  `tools/mcp_calls.py` lists tools and shares one call deadline across continuations and roster refreshes.
- Each built-in routes to its family function with a frozen `ToolContext` and the raw arguments.
- Commands and verification share the [execution target](#execution-targets).
  File tools resolve paths on the host through the workspace boundary.
- Under `partial` and `none`, commands share a private `TMPDIR` named `agent6-<session>-*` in the system temp dir (`command_temp` in `tools/policy.py`).
- Under `full` the jail's own tmpfs `/tmp` is the run's.
- Command streams lose terminal escape sequences before their size caps (`terminal.py`).

```mermaid
graph TD
    n_dispatch["dispatch"]
    n_dispatch_inner["dispatch_inner"]
    n_run_handler["run_handler"]
    n_approve_mcp_call["approve_mcp_call"]
    n_dispatch_inner --> n_approve_mcp_call
    n_dispatch_inner --> n_run_handler
    n_dispatch --> n_dispatch_inner
    n_table["handler table: 24 tools"]
    n_run_handler -.->|by name| n_table
```

Built-in tools: `agent6_docs`, `read_file`, `list_dir`, `apply_edit`, `apply_patch`, `run_verify_command`, `run_command`, `read_session`, `fetch`, `read_background`, `stop_background`, `run_metric_command`, `finish_session`, `finish_planning`, `ask_user`, `list_findings`, `parallel`, `steer_child`, `merge_child`, `answer_child`, `add_task`, `update_task`, `list_tasks`, `use_skill`.

## Execution targets

- `prepare_local_execution` in `app/session/runtime.py` resolves the local policy and opens its command session before gate inference or any workspace command.
- `JailAccess` in `tools/command_tools.py` carries that policy, session and the resolved grants into dispatch.
- Where copies of saved command output have a folder (Linux, no container), that session's launcher also takes a spawn socket, and `JailAccess.output_copier` in `tools/output_copies.py` writes each [copy](security.md#copies-for-commands) through it.
- Setup, baseline verification, model commands and later verification use that one session.
- `kinds.ExecutionTarget` holds the immutable facts of where commands run.
- `app/stamps.py` mirrors `kinds.ExecutionTargetStamp` into the manifest as history.
- `tools/policy.py` owns permission and grant assembly, and `tools/target_policy.py` resolves local controls, networking and HOME.
- `app/sandbox_paths.py` mirrors the launcher's grants for `agent6 check sandbox` and the [PATH warnings](security.md#tools-on-path) at run start.
- `sandbox.isolation = "container"` runs commands in a dev container: `sandbox/container.py` discovers it (`discover`) and installs the launcher through its exec prefix (`prepare`).
- `app/environment_lease.py` keeps one lease per environment under `<state-dir>/environments/<key>.json`.
- The run whose own start made the container appear owns it, and every other run is a borrower.
- [Effective controls](security.md#effective-controls), the [container discovery boundary](security.md#container-discovery-boundary) and the [container transport boundary](security.md#container-transport-boundary) state what each target enforces.

## Jail supervisor protocol

- `sandbox/jail_launcher.py` finds the local launcher and builds the policy shared by one-shot commands, spawns and sessions.
- `sandbox/jail.py` starts the launcher and collects one-shot results.
- `sandbox/jail_sweep.py` tracks live launchers and deliberately detached children so cleanup on Linux spares them.
- `sandbox/jail_session.py` owns one serving launcher per run, over local and container process transports.
  Local macOS sessions use the [native supervisor](installation.md#platforms) through the same `spawn_launcher` and `JailSession.connect` handshake as local Linux sessions.
  Preparation failure stops execution with the launcher's error; no other runner takes over.
- `jail/src/main.rs` reads the policy and dispatches commands.
  `ChildSpec` supplies `PATH=/usr/bin:/bin` and `HOME=/home` only for names missing from that command's environment.
  The build selects the `system` module for the target OS.
- `jail/src/linux/` prepares the Linux session.
  In `linux/plan.rs`, `decide` maps the policy's mode and isolation level to a `Plan` without system calls.
  The plan checks resolved paths before the network settings and orders the setup steps for `Session::new`.
  `linux/plan.rs` selects namespaces and Landlock scopes and formats the identity maps.
  For `full`, it orders mounts, protection, masks and rebinds and selects the flags for each bind.
  It orders the filesystem rules and decides where the `partial` workspace walk descends.
  `linux/plan/paths.rs` selects grant sources, protected mounts and the names to mask.
  `linux/sources.rs` opens each configured path once, before the first mount.
  `linux/filesystem.rs` builds the root, pivots into it and removes the stage.
  `linux/filesystem/grants.rs` checks each grant or mask target after applying earlier mounts.
  `linux/filesystem/mount_points.rs` opens and makes each mount point below the handle of the jail's root.
  `linux/filesystem/mounts.rs` makes each bind and file system and attaches it to that handle, through the kernel calls in `linux/filesystem/mount_calls.rs`.
  `linux/filesystem/home_links.rs` links the granted folders of the operator's home into the [command HOME](security.md#command-home).
  `linux/landlock.rs` walks the workspace from handle to handle, opens the system paths and enforces the rules.
  Under `full`, `linux/namespaces.rs` closes each namespace descriptor as soon as its `setns` call returns.
  Under `full` and `partial` the serving launcher checks Landlock enforcement in a child before readiness and applies the filesystem rules in each worker.
  `linux/probe.rs` handles container installation, inspection and workspace mapping.
- `jail/src/macos/` requires a newline-terminated JSON policy object with `mode = "serve"` and `isolation = "none"`.
  The native launcher takes no arguments, joins no namespaces and has no spawn socket, installation, `probe` or `mapping` service.
  Container commands use a Linux launcher inside the container.
- `jail/src/session.rs` owns its newline-delimited JSON protocol on stdin and stdout.
  One nonblocking reader owns stdin even during a foreground command; only the serve loop writes responses to stdout.
  The launcher refuses unknown policy and request fields.
- The initial policy selects `mode = "serve"` and, like a `run` or `background` request, must carry `memory_limit_mib` (0 is no cap).
  The macOS launcher refuses a positive value at startup or before starting a job.
- After setup the launcher sends `{"ready":true,"protocol":5,"instance":"<32 hex digits>","spawn":false}`.
- Python refuses malformed readiness or another protocol version before it sends a command.
- `spawn` says whether the launcher holds a spawn socket: one end of a datagram socket pair, passed as `--spawn-fd N`.
- Each `run`, `background`, `status`, `read`, `stop`, `probe` or `mapping` request carries a positive, increasing `id`.
- Its one response carries the same `id` and the readiness `instance`.
- Only one request is active at a time.
- `{"kind":"cancel","id":N}` has no response of its own and applies only to the active request with that id.
- EOF stops the foreground command without waiting for its deadline or handing it back, then ends the session and its background jobs.
  Malformed input also stops the active job before shutdown (see [job ownership](#jail-job-ownership)).
- Policy and request frames are capped at 1 MiB, readiness at 4 KiB, and responses at 128 MiB.
  Version, id and size checks detect incompatible peers or malformed frames; they do not authenticate the selected launcher or confine commands under `none`.
- Startup writes and readiness share a 10-second deadline.
- `sandbox/jail_protocol.py` frames requests and responses and drains launcher stderr independently, keeping its last 64 KiB so diagnostics cannot block a response.
- Foreground and background commands get `/dev/null` on stdin and separate stdout and stderr pipes.
  They inherit neither protocol streams nor private job channels.
  On Linux both supervisor layers set dumpable to 0; after the capability drop under `full` and `partial` an unprivileged same-user child cannot reopen those descriptors through `/proc/<pid>/fd`.

On Linux a spawn starts one command on the caller's own descriptors.

- Each message on the spawn socket carries exactly four descriptors, each a pipe or a socket: the command's stdin, stdout and stderr, then the call's channel.
  `jail/src/linux/fdpass.rs` receives them close-on-exec.
- The supervisor drops any other message and closes its descriptors.
  It parses nothing of a message, writes nothing on stdout for it, and reaps the worker it forks.
- The worker reads one request frame from the channel: `argv`, `env`, `cwd` (an absolute path), `timeout_s` in seconds and `memory_limit_mib` in MiB.
  Each string is a byte string, one character per byte from U+0000 to U+00FF.
- On the channel, `t` sends the command SIGTERM, and `c` or the channel's end kills it.
- The worker answers with one end frame: `returncode`, `signal`, `timed_out` and `survivors`, or `error` and `survivors`.
  `signal` names the signal that ended the command, or is null.
- `sandbox/jail_spawn.py` is the client: a `Spawner` takes calls from many threads and returns an object shaped like `subprocess.Popen` for each.
  Its `returncode` is minus the signal when the end frame names one, as `subprocess.Popen` gives it.

## Session network holder

- `SessionNetwork.open` in `sandbox/jail_network.py` starts `agent6-jail --hold-netns`, which makes a user and a network namespace, brings the loopback up, prints `ready` and waits for its stdin to close.
- With `--listen PORT --send-fd N`, before `ready`, the holder binds a TCP socket to `127.0.0.1:PORT` in that network, listens, and sends the socket over `N`, one end of a Unix socket pair the agent process made.
  It then closes both.
- `SessionNetwork.open(door=policy)` asks for port 3128 (`proxy.LISTEN_PORT`), receives the socket close-on-exec, and refuses the start unless it is a TCP socket listening on `127.0.0.1:3128`.
  The listed-hosts proxy (`sandbox/proxy.py`) then serves it on a thread of the agent process, outside the network, until `SessionNetwork.close`.
- Under `sandbox.network = "listed"`, `app/session/setup.open_session_network` opens the run's network with that door, whose policy (`tools/host_gate.door`) passes `sandbox.hosts` and the hosts the session allows (`host_gate.passes`), and notes each refusal in a `host_gate.Noted`.
  The command access carries the same `Noted`; the `run_command` and `run_metric_command` handlers take it after the command returns, ask `host_gate.check` once per unlisted host, and put `host_gate.lines` in the result.

## Jail job ownership

- `jail/src/session.rs` builds handles from a random instance nonce and the request id.
  It resolves them in its own job table.
- `status`, `read` and `stop` accept no command pid.
- `jail/src/jobs.rs` starts a worker per job and records status and errors from its private channel.
  Only successful setup gives the worker a `CommandOwner` (`jail/src/owner.rs`) to launch the command.
- `run_child` in `jail/src/main.rs` handles capture, timeouts and check-in.
  The owner observes exit without reaping and uses `jail/src/poll.rs` to wait for control messages or a deadline.
- On Linux each worker opens its own list of children as a subreaper before applying filesystem restrictions.
  `linux/process.rs` ties each command to its parent, drops capabilities under `full` and `partial` and applies the memory limit before exec.
  `linux/wait.rs` uses pidfds to wake the worker on exit.
- A Linux spawn (`jail/src/jobs/spawn.rs`) gets a private subreaper too, which kills what the command left before it writes the end frame.
  The worker receives the channel close-on-exec, so the command never holds it.
- The macOS owner (`jail/src/macos/`) starts a private session and puts the command in its own process group.
  `macos/wait.rs` checks for exit between waits of at most 20 ms, even for background jobs with no pending request.
  The worker signals the group before reaping its leader but cannot stop a descendant that left the group.
  Only tests can use this owner on Linux.
- `jail/src/capture.rs` drains stdout and stderr into the anonymous file the system opens for each captured job.
- A `read` request names a handle, a byte `offset` and a `limit` from 1 to 65,536 bytes.
- `sandbox/jail_jobs.py` copies the capture into the host log and persists the last terminal response.
- An exit code received in a status or stop response stays authoritative after a cleanup failure or transport loss.
- No completion response means an unknown outcome, even if the transport exits successfully.
- `tools/background.py` keeps the host log descriptors, renders scrubbed tails, and stops jobs before closing their sessions.
- [Owned-process cleanup](security.md#owned-process-cleanup) and [Captured output](security.md#captured-output) state the boundary.

## A review

- `harness/review` runs the in-loop panel.
    - `gate` schedules the panel and `history` restores panels on resume.
    - `verdict` parses each reviewer's completion and `panel` aggregates the verdicts.
- `/review [TARGET]` is an ordinary session whose first message is the review instruction: `directive.parse_review` parses it, and `app/review/directive.py` builds the comparison and the message.
- `agent6 sessions review ID` reviews a finished session's record in one provider call (`app/review/recap.py`), and writes nothing to the repo or the memory.

- `review_records.py` owns the findings, verdicts, targets and observations ([Review records](data-contracts.md#review-records)).
- `viewmodel/review.py` folds panel evidence and finding history for the live state and for `scan_session_log`.
- `vcs/review.py` owns diff hunk ranges and line-origin classification.
- A panel's reviewers are children, dispatched through `harness/parallel/panel.py`.
- Panel preparation retains the [review target](formats.md#reviewtarget) under `refs/agent6/<session>/review/<base-tree>-<head-tree>`.
  The ref keeps both trees until the session is removed, even after chain pruning.
- Retention never moves the operator's index, HEAD, visible branches or run chain.
- `app/review/actions.py` owns Fix, Resolve and Reopen for every front-end.
- `app.merge.execute_merge` enforces the merge guard for the CLI, the web, the TUI and auto-merge: an open grounded block refuses the merge unless `review.block_on = "none"`.
- [Review and findings](usage.md#review-and-findings), [`[review]`](config.md#review) and the [finding actions API](web.md#finding-actions-api) state the behaviour.

## Parallel runs

Each child runs in its own clone.

- The parent supplies the config snapshot, task, pins and remaining budget.
  A reviewer also gets a turn cap and deadline.
- The child forwards approval requests, waiting questions and usage to the parent.
- The root handles operator answers, accounts for the whole run and writes to the original repository's branches and memory.

Work starts through `run --parallel`, a composer's `/parallel` directive, a live `/parallel` steer or the model's `parallel` tool.
`harness` and `ui` share the selector parser `directive.parse_specs`.

- `child_records.py` holds the `GroupChildSpawner` and `ChildSpawner` protocols.
- `app/parallel/children.py` implements `GroupChildSpawner` and starts a watch thread for each child.
- `app/parallel/child_runtime.py` runs one child on its watch thread, from launch through import.
  It builds the default `ChildSpawner` by binding `bridge_spawner` to the launch settings and the front-end's `ChildRuntime`.
- `harness/parallel/repo.py` is the git plumbing: `clone_worktree` and `import_run`, with no LLM and no process spawning.
  Its `copies_objects` decides whether a clone copies its repository's object files ([Git](security.md#7-git)).
- `ParallelDispatcher` in `harness/parallel/dispatch.py` holds the run's open groups in acceptance order.
  `harness/parallel/admission.py` fills available places from those records at dispatch, at turn boundaries and during waits.
  Work, continuations, judges and panel reviewers share the same limit.
  A submitted watch holds its place through import and settlement.
- `harness/parallel/rank.py` ranks a task's attempts: a judge is a reviewer child whose verdict is an order.
- `harness/parallel/recovery.py` settles the dispatches an earlier execution left behind, before a resumed one's first provider call.
- `app/parallel/launch.py` writes the child's launch file (`AGENT6_LAUNCH`, mode `0600`): its task, pins, caps, away mode and lineage.
- `app/parallel/results.py` imports a finished child and carries its memory back to the dispatcher's store.
  For a worker's reviewer, the worker receives the changes and the outer run holds the reviewer's session, including conflicts under `memory-held/`.
- `app/parallel/child_results.py` reads the child's outcome and usage from its record at completion and on recovery.
  It also records the dispatcher's ranking of attempts.
- `app/worktrees.py` places the clones (`[git.worktree].base_dir`) and removes imported ones.
- `app/parallel/trees.py` checks the recorded trees and commit tips for both import cleanup and `sessions prune`.
- `app/parallel/directories.py` opens the dispatcher's group directories before the watch threads start and releases them when every launch settles.
- `app/parallel/preparation.py` owns one launch's new clone, state directory and two private files until the worker starts or is reaped.
- `sessions/child_dispatch.py` writes the [dispatch record](formats.md#dispatchrecord) to `<session-dir>/dispatch/<group>.json` before any child launches.
- A dispatch reserves ids, not budget: each child starts under what the parent has left (`BudgetTracker.available`), and its settlement charges its final usage once (`budget_children.settle_child`).
- A child cannot dispatch work: every child bootstrap sets `AGENT6_CHILD=1`, and `app.parallel.launch.dispatch_authority` separates work dispatch from panel scheduling.
- Children end with the execution that started them (`ParallelDispatcher.close`).
- A stopped child never merges by itself.
- A [child's end](formats.md#childend) records how the child stopped, independently of [what the parent did with its work](formats.md#childmerge).
- A completed dispatch releases its task and records the outcome as a note, with the commit if it merged.
- The parent's model marks the task from the report with `update_task`; with no parent model, agent6 marks it from the ranking, the merge and the verify result.
  Compaction leaves tasks awaiting a mark alone.
- Under agent6-owned git, only the sole child or the first-ranked attempt is eligible for an automatic merge into the parent chain.
- Under `git.control = "model"` every child keeps its ref.
- The child bootstrap sends the launch refusal to the parent on stdout, separate from startup messages on stderr.
- After a worker exits without reporting its start, the launcher checks for a start or model call in this execution's journal entries before undoing the launch.
- A refused import leaves the clone in place.
- [Worktrees and parallel attempts](usage.md#worktrees-and-parallel-attempts), [Parallel children](security.md#10-parallel-children) and [`[harness.parallel]`](config.md#harnessparallel) state the behaviour.

## Session state on disk

- Per-repo state lives outside the workspace at `$XDG_STATE_HOME/agent6/<repo-id>/`, written `<state-dir>` on this page.
- A session directory is `<state-dir>/sessions/<bucket>/<session-id>/`.
- The bucket is named for the mode (`kinds.SessionKind.bucket`): `runs/`, `plans/`, `asks/`, `machines/` for `machine create` authoring, and `reviewers/`.
- Ids are one namespace across every bucket, since every surface addresses a session by bare id.
- [Carry your state with the workspace](usage.md#carry-your-state-with-the-workspace) covers the temporary `.agent6/` layout.

| File | Holds |
|---|---|
| `manifest.json` | the [session record and later stamps](formats.md#sessionmanifest) |
| `graph.jsonl` | append-only journal of every task-graph mutation (curator-owned) |
| `graph/**/*.md` | one markdown file per task node, nested under its parent, rewritten atomically (curator-owned) |
| `cursor.json` | the curator's current task pointer |
| `logs.jsonl` | the structured event stream |
| `conversations.json` | opaque conversation ids and completed-call counts |
| `loop_state.json` | the latest resume snapshot |
| `checkpoints/<NNNN>.json` | pre-call snapshots with message references, the run's chain tip (`head_sha`) and the curator `graph_version`, kept until explicit pruning |
| `turn_in_flight.json` | the turn whose tool calls are dispatching, with each result that returned, gone once the snapshot holds the turn or the execution ends itself |
| `plan.md` | the plan itself, in plan sessions |
| `transcripts/<timestamp>-<seq>.json` | provider attempt records with redacted request references, outcomes and response evidence |
| `objects/<sha256 hex>.json` | distinct sanitized JSON values shared by transcripts and numbered checkpoints, and each file's text before and after an edit, referenced by its `tool.result` |
| `outputs/<sha256>.txt` | [saved outputs](security.md#saved-outputs) named by the SHA-256 of their UTF-8 bytes |
| `pruned.json` | explicit artifact pruning time, file counts and last transcript sequence |
| `worker.pid` | the worker process and its [execution id](formats.md#execution-stop), if recorded |
| `approvals/`, `questions/` | one `<id>.answer` file per prompt, whichever front-end answers, in `questions/` also a parent's `answer_child` and the operator's unsent `<id>.draft` ([drafts](usage.md#answer-questions-and-approvals)), and in `approvals/` the session-wide allow and deny marker per scope, a child's in its run's dir |
| `frontends/` | one file per front-end registered to answer this run, named for its pid |
| `review-actions/` | one request and one reply file per finding action (Fix, Resolve, Reopen) a surface put to the run |
| `queue/` | the operator's queued tasks, standing goal and retirements (`/task`, `/standing`, `/retire`) and a pick of the model or the effort, read at the turn boundary |
| `shells/` | the roster of background commands the run started |
| `stop.request` | the last [execution stop](formats.md#execution-stop), inert on resume |
| `background-stop.request` | pending background command and queued child ids for [one execution](formats.md#execution-stop) |
| `steer.request`, `compact.request` | the operator's pending asks, which the loop reads at its turn boundary |
| `steers/` | the instructions queued behind the steer in flight, one file each in the order sent, which the worker moves into the slot oldest first |
| `untracked-at-start` | the files the run treats as the operator's (repo-root-relative, NUL-separated): those untracked when it started, plus those that appeared between executions and it cannot show it wrote |

A fork clones a source run's state as of a checkpoint into a new session dir with a new id (`app/fork.py`).

- A run fork gets a worktree of its own (`[git.worktree].kind`), detached at the turn's sha.
- The fork materializes the checkpoint into its own `loop_state.json` and rebuilds the task graph at the checkpoint's `graph_version` (`graph/replay.py`).
- It cuts the chain ref `refs/agent6/<new>/head` at the turn's sha.
- A plan or ask fork commits nothing and cuts no ref.
- The source run and the operator's checkout are never mutated, except by `/undo`.
- One fork edge per line lands in a per-repo `lineage.jsonl`.
- A fork is a commit plus the conversation up to that turn: no checkpoint holds uncommitted bytes.
- The format pages cover the [provider transcripts](formats.md#provider-transcripts) and the [support levels](data-contracts.md#support-levels) of every saved format.

## Machines

- `agent6 machine` runs a journaled reducer ([machine/engine.py](https://github.com/agent6-dev/agent6/blob/master/src/agent6/machine/engine.py)): each impure step's result is validated and appended before the new blackboard replaces the old.
- A restart after a crash replays the journal and continues from the last completed step.
- `machine replay` reproduces the same path offline.
- `machine/journal.py` owns one instance directory, `<state-dir>/machines/<id>/`: the source the run started from, `journal.jsonl`, the snapshots and the single-writer lock.
- That directory is not the `sessions/machines/` bucket, where `machine create` authoring sessions live.
- `app/machine/check.py` owns the bundle, config and jail-PATH checks that `machine check`, `test` and the create gate share.
- [Workflows](state-machines.md) has the spec and the state kinds.

## Events

- Four front-ends share one headless core: the CLI, the Textual TUI, the browser UI (`agent6 web`) and the ACP agent an editor drives.
- All four fold the same `logs.jsonl` through `viewmodel` and render their own way.
- The read side's wire form is what `agent6 attach --json` and the web endpoints emit.
- `ui/spawn.py` starts detached runs.
- `sessions/ipc.py` handles answer files, stop, clear and compact requests.
- `sessions/ipc_approvals.py` handles approval decisions and away mode.
- `sessions/ipc_questions.py` handles question replies and drafts.
- `sessions/ipc_requests.py` handles the task queue and live finding actions.
- `sessions/ipc_steer.py` handles steers, launch input and stale answers.
- The journal is durable: an append failure on anything but the streaming deltas stops the run (`EventWriteError`), and in-process listeners see an event only after its write landed.
- Journal append order, not timestamps, orders events.
- `sessions/journal_types.py` maps each event type to a record derived from `Event` in `sessions/journal.py`.
  `sessions/journal_model.py` defines the records for model calls, provider requests and budgets.
  `sessions/journal_context.py` defines the records for conversation context, compaction and nudges.
  `sessions/journal_operator.py` defines the records for operator presence, approvals, questions, steers, tasks and parallel children.
  `sessions/journal_tools.py` defines the records for tool calls and results, attachments, checkpoints and MCP servers.
  `sessions/journal_gates.py` defines the records for the finish, metric, review and verify gates.
- [Formats](formats.md#journal) owns the journal envelope, event names and payload fields.
- One gate (`tools/operator_prompts.py`, held by the dispatcher) mints the prompt ids and journals every prompt and answer pair, whichever front-end answers.
- After the front-end stays dead 30 consecutive seconds, the answer poll follows the [away mode](security.md#6-approvals) or falls back to stdin in an interactive terminal run.
- A bare `/stop` in the TUI, the web and `agent6 steer` calls `stop_session` in `app/stop.py`, as do `agent6 stop`, the TUI's Run menu, the web stop route and an ACP cancel.
  The pause menu writes the session's own stop request through `ipc.request_live_stop`.
- `/stop ID` and the stop on a child's row in the TUI and the web call `stop_child` in `app/stop.py`: a running child gets its own stop request, a queued one is cancelled by its parent.
- `/stop bgN` requests a background command stop before the next model call; the worker reports failed command stops to the operator and model.
- `viewmodel/receipt.py` derives `ReceiptView` from the journal and manifest, with no second receipt file.
- [Exit codes and end reasons](cli.md#exit-codes-and-end-reasons) lists every end, and [Session receipts](usage.md#review-and-findings) the receipt.

## Sign-in

- `providers/oauth.py` resolves a configured issuer or the fixed ChatGPT registration through `profile_for(entry)` into a frozen `OAuthProfile`.
- `OAuthCredential` pins the first account and refuses a different account on refresh.
- `app/role_providers.py` injects an observer that writes `provider.auth` to the run's journal.
- `ui/cli/connect_oauth.py` runs the browser, device and paste flows through the resolved profile.
- The CLI and ACP share `providers/logout.py`, which tries to revoke a bound grant before removing the provider's saved credentials.
- `ui/cli/connect_mcp.py` runs `agent6 connect mcp.<name>`, and `ui/cli/mcp_sign_in_flow.py` holds the MCP sign-in's steps, over `connect_oauth`'s listener and paste.
- `agent6 connect` executes nothing a remote returns.
- [Secrets and `connect`](security.md#8-secrets-and-connect) states the bound store's rules.

## Media attachments

- `kinds.MediaAttachment` holds static image or PDF bytes in memory, and a tool result carries it beside unchanged text.
- The journal keeps the metadata, and no surface shows payload bytes.
- `inspect_media` in `tools/media_files.py` checks bounded container bytes without decoding pixels.
- `provider_call.call_with_media_recovery` retries one recognized `MediaInputError` without rerunning tools.
- Missing modality data means unknown: a model's name never implies support.
- [Media retention](security.md#media-retention) lists the image and PDF limits and covers persistence.

## Bench and development switches

- `AGENT6_DEBUG=1`: re-raises an unexpected error with its traceback instead of writing a crash-report file, and adds the loop's log to a run's output, on a terminal and in a file.

agent6 also sets markers for its own children:

- `AGENT6_CHILD=1`: a child of a session (a child, a machine state, a `/btw` question), which cannot dispatch work ([Parallel runs](#parallel-runs)).
- `AGENT6_STREAM_TO_LOG=1`: a detached spawn or child emits its stream deltas as events with no console echo.
- `AGENT6_LAUNCH=<path>`: the child's launch file (`app/parallel/launch.py`), which the bootstrap refuses when it is missing, malformed, foreign-owned or exposed.
- `AGENT6_OPERATOR_PATH=<entries>`: agent6 passes its unfiltered start PATH to the agent6 processes it starts.
  Each child reads and removes the variable at startup for command lookup only (`host_path.py`).
- `AGENT6_SKIPPED_PATH=<entries>`: the PATH entries agent6 dropped from its own PATH (`host_path.py`), which a run's start names.

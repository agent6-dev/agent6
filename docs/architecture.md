<!-- Generated from docs/architecture_template.md by docs/gen_diagrams.py; edit that, then regenerate. -->
# Architecture

What an operator sees is in [Usage](usage.md), every setting in [Configuration](config.md), the threat model in [Security](security.md), and the saved formats in [Formats](formats.md).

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
    - Main modules: `kinds`, `paths`, `errors`, `budget`, `directive`, `evidence`, `pack`.
- **[`ui`](https://github.com/agent6-dev/agent6/tree/master/src/agent6/ui)**: Present agent6: the four front-ends and the helpers beside them.
    - Main modules: `spawn`, `steer`, `directive_actions`, `directive_completion`, `keymap`, `notify`, `btw`, `mcp_server`.
- **[`ui/acp`](https://github.com/agent6-dev/agent6/tree/master/src/agent6/ui/acp)**: Serve the Agent Client Protocol: agent6 driven by an editor.
    - Main modules: `server`, `session`, `prompt`, `runner`, `stream`, `updates`, `model`, `wire`.
- **[`ui/cli`](https://github.com/agent6-dev/agent6/tree/master/src/agent6/ui/cli)**: The agent6 command-line interface.
    - Main modules: `entry`, `run`, `sessions_cmds`, `machine_cmds`, `config_cmds`.
- **[`ui/telemetry`](https://github.com/agent6-dev/agent6/tree/master/src/agent6/ui/telemetry)**: The telemetry exporter: a reader of session journals beside the four front-ends.
    - Main modules: `export`, `otlp`, `prometheus`.
- **[`ui/tui`](https://github.com/agent6-dev/agent6/tree/master/src/agent6/ui/tui)**: The terminal UI: the hub and the run views over a session's event stream.
    - Main modules: `app`, `home`, `dashboard`, `conversation`, `composer`.
- **[`ui/web`](https://github.com/agent6-dev/agent6/tree/master/src/agent6/ui/web)**: Serve the browser front-end.
    - Main modules: `server`, `server_get`, `server_post`, `page`, `model`, `actions`, `sse`.
- **[`app`](https://github.com/agent6-dev/agent6/tree/master/src/agent6/app)**: Compose executions into the run, resume, fork and machine lifecycles.
    - Main modules: `run`, `resume`, `fork`, `execution`, `parallel`, `merge`, `finalize`, `stop`.
- **[`app/machine`](https://github.com/agent6-dev/agent6/tree/master/src/agent6/app/machine)**: Compose the machine engine behind `agent6 machine run` and `create`.
    - Main modules: `run`, `create`, `agent`, `check`, `state_configs`, `scriptcheck`.
- **[`app/parallel`](https://github.com/agent6-dev/agent6/tree/master/src/agent6/app/parallel)**: A group's child sessions: their launch files, spawning, relay, waiting, resume and import.
    - Main modules: `children`, `child_runtime`, `child_results`, `launch`, `relay`, `wait`, `results`, `resume`.
- **[`app/review`](https://github.com/agent6-dev/agent6/tree/master/src/agent6/app/review)**: The reviews an operator starts or acts on: finding actions, `/review` and `sessions review`.
    - Main modules: `actions`, `directive`, `recap`.
- **[`app/session`](https://github.com/agent6-dev/agent6/tree/master/src/agent6/app/session)**: What the run and resume lifecycles share: a session's preparation, runtime, config and pruning.
    - Main modules: `prepare`, `runtime`, `setup`, `prune`.
- **[`harness`](https://github.com/agent6-dev/agent6/tree/master/src/agent6/harness)**: Run the agent loop over one execution of a session.
    - Main modules: `loop`, `provider_call`, `guards`, `finish_gates`, `parallel`, `run_chain`.
- **[`harness/compaction`](https://github.com/agent6-dev/agent6/tree/master/src/agent6/harness/compaction)**: Context compaction: its driver, the elision of old tool results, its rules and its window.
    - Main modules: `driver`, `strategy`, `rules`, `elision`, `window`, `retention`, `cold_start`.
- **[`harness/parallel`](https://github.com/agent6-dev/agent6/tree/master/src/agent6/harness/parallel)**: The children a run dispatches: their dispatch, merge, ranking, panels and recovery.
    - Main modules: `dispatch`, `merge`, `rank`, `panel`, `recovery`, `work`.
- **[`harness/prompt`](https://github.com/agent6-dev/agent6/tree/master/src/agent6/harness/prompt)**: The run's system prompt and first message: the block fillers, the repo context and the preview.
    - Main modules: `blocks`, `repo_context`, `preview`.
- **[`harness/review`](https://github.com/agent6-dev/agent6/tree/master/src/agent6/harness/review)**: The review panel the loop runs: its gate, reviewers and history.
    - Main modules: `gate`, `panel`, `verdict`, `history`.
- **[`harness/tasks`](https://github.com/agent6-dev/agent6/tree/master/src/agent6/harness/tasks)**: The run's task graph in the loop: the focus, the operator's tasks and the standing goal.
    - Main modules: `focus`, `operator_tasks`, `standing`.
- **[`harness/verify`](https://github.com/agent6-dev/agent6/tree/master/src/agent6/harness/verify)**: The verify gate: when the harness runs it, its scoped retry and its verdict.
    - Main modules: `gate`, `scope`, `verdict`, `child`.
- **[`tools`](https://github.com/agent6-dev/agent6/tree/master/src/agent6/tools)**: Tool dispatch and the schemas exposed to the LLM.
    - Main modules: `schema`, `dispatch`, `command_tools`, `fs_tools`, `policy`, `results`.
- **[`sandbox`](https://github.com/agent6-dev/agent6/tree/master/src/agent6/sandbox)**: Host and kernel detection, the Landlock ABI probe, the jail launcher and the listed-hosts proxy.
    - Main modules: `jail`, `jail_session`, `detect`, `container`, `landlock`.
- **[`config`](https://github.com/agent6-dev/agent6/tree/master/src/agent6/config)**: The config models, file IO and layered resolve.
    - Main modules: `model`, `layer`, `io`, `write`, `secret_store`.
- **[`context`](https://github.com/agent6-dev/agent6/tree/master/src/agent6/context)**: Store repository memory and discover operator-installed skills.
    - Main modules: `memory`, `skills`.
- **[`graph`](https://github.com/agent6-dev/agent6/tree/master/src/agent6/graph)**: The task graph: one session's persistent plan.
    - Main modules: `curator`, `models`, `storage`, `order`, `replay`.
- **[`machine`](https://github.com/agent6-dev/agent6/tree/master/src/agent6/machine)**: State machines: declarative, replayable mini-agents.
    - Main modules: `schema`, `semantics`, `engine`, `execution`, `journal`, `live_world`, `graph`.
- **[`mcp`](https://github.com/agent6-dev/agent6/tree/master/src/agent6/mcp)**: MCP wire rules shared by config, client and server.
    - Main modules: `protocol`, `headers`, `credential`, `challenge`.
- **[`models`](https://github.com/agent6-dev/agent6/tree/master/src/agent6/models)**: The provider model catalog: cached listings, prices, capabilities and validation.
    - Main modules: `cache`, `pricing`, `registry`, `validate`, `choices`.
- **[`prompts`](https://github.com/agent6-dev/agent6/tree/master/src/agent6/prompts)**: Static prompt text: the strings agent6 sends to models.
    - Main modules: `loop`, `review`, `review_directive`, `compaction`, `machine`.
- **[`providers`](https://github.com/agent6-dev/agent6/tree/master/src/agent6/providers)**: Model providers behind one `provider_calls.Provider` protocol.
    - Main modules: `anthropic`, `openai`, `responses`, `chatgpt`, `claude_code`, `provider_types`.
- **[`sessions`](https://github.com/agent6-dev/agent6/tree/master/src/agent6/sessions)**: Session identity and on-disk state.
    - Main modules: `id`, `layout`, `manifest`, `journal`, `event_log`, `lock`, `ipc`, `process`.
- **[`vcs`](https://github.com/agent6-dev/agent6/tree/master/src/agent6/vcs)**: Version control for agent6's own commits, refs and merges.
    - Main modules: `backend`, `commit_message`, `commit_graph`, `review`, `review_rule_reader`.
- **[`vcs/git`](https://github.com/agent6-dev/agent6/tree/master/src/agent6/vcs/git)**: agent6's own git: the hardened runner, its policy, reads, writes, diffs and snapshots.
    - Main modules: `command`, `policy`, `ops`, `index_ops`, `merge_ops`, `worktree_ops`, `read`, `ref_read`, `status_read`, `tree_read`, `history`, `files`, `fetch`, `snapshots`.
- **[`vcs/gitoxide`](https://github.com/agent6-dev/agent6/tree/master/src/agent6/vcs/gitoxide)**: The gitoxide backend: the twins `git.backend = "gitoxide"` runs, over the helper program.
    - Main modules: `helper`, `read`, `ref_read`, `status_read`, `tree_read`, `ops`, `index_ops`, `merge_ops`, `worktree_ops`, `history`, `files`, `fetch`, `review`.
- **[`viewmodel`](https://github.com/agent6-dev/agent6/tree/master/src/agent6/viewmodel)**: Fold the JSONL event stream into the render-ready state every front-end paints.
    - Main modules: `transcript`, `listing`, `review`, `receipt`, `wire`, `telemetry`, `tail`.
- **[`viewmodel/machine`](https://github.com/agent6-dev/agent6/tree/master/src/agent6/viewmodel/machine)**: A state machine as the surfaces read it: its logs, its state and its watch stream.
    - Main modules: `state`, `logs`, `watch`.
- **[`viewmodel/session`](https://github.com/agent6-dev/agent6/tree/master/src/agent6/viewmodel/session)**: A session as the surfaces read it: its core fold, its log scan and its status words.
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
- Multi-step work is the next tool call in the same conversation: no planner-to-worker handoff, no separate reviewer by default.
- `harness/loop.py` starts or resumes the execution and owns its cached services.
- `harness/loop_opening.py` builds the opening conversation and seeds the task graph.
- `harness/loop_drive.py` drives the turns, calls the model and checks for operator requests between turns.
- `harness/loop_prepare.py` adds notices, handles compaction and checkpoints the conversation before the call.
- `harness/loop_tools.py` dispatches tool calls and runs the verify, commit, metric and review steps.
- The advisors (`guards`, `metric_rules`, `quiet_turns`) and the finish gates (`finish_gates`) run in a declared order.
- `harness/loop_advice.py` builds the turn context and applies the advisors' answers and gate refusals.
- A run ends through `finish_session` in run mode and `finish_planning` in plan mode.
- Ask mode has neither and ends on its final prose.
- `harness/loop_finish.py` checks stops, hands over queued work and records how the run ended.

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
- A resume after a stop or a crash during dispatch runs none of that turn's calls again.
  The model gets the results that returned, and one line for each other call saying it was interrupted.

## Verification

- `harness/verify/gate.py` schedules automatic verification according to `models.worker.verify`.
- The harness's run goes through the same dispatcher path as the model's `run_verify_command`, approvals included.
- In a plain run, after a green verify or an editing step, `models.worker.settled_notice_after_turns` (off by default) idle turns draw one nudge saying `finish_session` ends the run; progress or a command restarts the count.
- `evidence.VerificationEvidence` records each attempt with its command, scope, before and after trees and outcome.
- A pass covers the final tree only when both observations and the end tree match.
- [Verification](usage.md#verification) and [`[harness.verify]`](config.md#harnessverify) state what each setting does.

## Commits and the working tree

- Per-turn commits go through `vcs/git/merge_ops.py`, outside the worker's jail, onto the run's detached chain `refs/agent6/<id>/head` (`harness/run_chain.py`, `harness/run_checkpoint.py`).
- Git runs from the agent's own process, so the read-only bind of `.git` stops the worker without stopping the harness's commits.
- Where the worker's commands can write `.git`, agent6's git runs in that checkout's own jail.
- Each commit is staged through a temp index, so the operator's HEAD never moves during a run.
- A turn the gate judged green commits as verified, and every other editing turn commits as a checkpoint.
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
- Plan and ask expose no edit tools and spawn freely.
- A run's children work in isolated clones.

The graph is a side store: it never picks the next tool.

- `add_task` and `update_task` write it, with cycle-checked `depends_on` edges, and `list_tasks` reads it back.
- A run starts with the opening job, the root task, `in_progress`.
- `/task`, `/standing` and `run --standing` add children that depend on the root.

## Compaction

- The driving route reports what its endpoint does with history (`provider_types.EndpointCompaction`).
- `harness.compaction.driver.default_strategy` picks `driver.Endpoint` or `driver.Tiered` once per execution.
- Both strategies use the same size, manual and idle triggers.
- Both strategies handle `/clear` locally before the next worker call, ahead of cold-start and summary checks.
- `Tiered` replaces eligible tool results with placeholders and restarts from a summary when the conversation outgrows the [compaction limits](config.md#compaction).
- `Endpoint` leaves earlier messages intact and asks the endpoint to clear results or write the summary.
- After a [length refusal](usage.md#compaction), `harness/loop_drive.py` retries the worker request at most once per turn, only if a local restart shortens the conversation.
- The task graph survives a restart: the current task re-surfaces.
- `/pin <text>` survives every restart word for word, under a 4000-character total cap.
- [Compaction](usage.md#compaction), [Anthropic Messages](providers.md#anthropic-messages) and [`[compaction]`](config.md#compaction) state the behaviour.

## Memory and skills

- Repo memory is one fact per markdown file under `<state-dir>/memory/`, with an index rendered from each file's first non-empty line (`context/memory.py`).
- The worker writes through the ordinary edit tools under a narrow grant, in-process only.
- The jail never mounts the store.
- Run mode writes, and plan and ask read.
- `<state-dir>/memory-use.json` records each fact's writes and reads, and `agent6 memory list` prints it.
- When skills are on, `context/skills.py` discovers them once at execution start.
- A fresh run's prompt includes the text of `always` skills and an index of other enabled skills.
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
    n_table["handler table: 23 tools"]
    n_run_handler -.->|by name| n_table
```

Built-in tools: `agent6_docs`, `read_file`, `apply_edit`, `apply_patch`, `run_verify_command`, `run_command`, `read_session`, `fetch`, `read_background`, `stop_background`, `run_metric_command`, `finish_session`, `finish_planning`, `ask_user`, `list_findings`, `parallel`, `steer_child`, `merge_child`, `answer_child`, `add_task`, `update_task`, `list_tasks`, `use_skill`.

## Execution targets

- `prepare_local_execution` in `app/session/runtime.py` resolves the local policy and opens its command session before gate inference or any workspace command.
- Setup, baseline verification, model commands and later verification use that one session.
- `tools/policy.py` owns permission and grant assembly, and `tools/target_policy.py` resolves local controls, networking and HOME.
- `sandbox.isolation = "container"` runs commands in a dev container: `sandbox/container.py` discovers it (`discover`) and installs the launcher through its exec prefix (`prepare`).
- The run whose own start made the container appear owns it, and every other run is a borrower.
- [Effective controls](security.md#effective-controls), the [container discovery boundary](security.md#container-discovery-boundary) and the [container transport boundary](security.md#container-transport-boundary) state what each target enforces.

## Jail supervisor protocol

- `sandbox/jail_session.py` owns one serving launcher per run, over local and container process transports.
  Local macOS sessions use the [native supervisor](installation.md#platforms) through the same `spawn_launcher` and `JailSession.connect` handshake as local Linux sessions.
  Preparation failure stops execution with the launcher's error; no other runner takes over.
- `jail/src/main.rs` reads the policy and dispatches commands.
- `jail/src/linux/` prepares the Linux session.
- `jail/src/session.rs` owns its newline-delimited JSON protocol on stdin and stdout.
  One nonblocking reader owns stdin even during a foreground command; only the serve loop writes responses to stdout.
- After setup the launcher sends `{"ready":true,"protocol":5,"instance":"<32 hex digits>","spawn":false}`.
- Python refuses malformed readiness or another protocol version before it sends a command.
- Each `run`, `background`, `status`, `read`, `stop`, `probe` or `mapping` request carries a positive, increasing `id`.
- Its one response carries the same `id` and the readiness `instance`.
- Only one request is active at a time.
- `{"kind":"cancel","id":N}` has no response of its own and applies only to the active request with that id.
- EOF stops the foreground command without waiting for its deadline or handing it back, then ends the session and its background jobs.
  Malformed input also stops the active job before shutdown (see [job ownership](#jail-job-ownership)).
- `sandbox/jail_protocol.py` frames requests and responses and drains launcher stderr independently, keeping its last 64 KiB so diagnostics cannot block a response.
- Foreground and background commands get `/dev/null` on stdin and separate stdout and stderr pipes.
  They inherit neither protocol streams nor private job channels.

On Linux a spawn starts one command on the caller's own descriptors.

- On the call's channel, `t` sends the command SIGTERM, and `c` or the channel's end kills it.
- The command's worker answers with one end frame: `returncode`, `signal`, `timed_out` and `survivors`, or `error` and `survivors`.
- `sandbox/jail_spawn.py` is the client: a `Spawner` takes calls from many threads and returns an object shaped like `subprocess.Popen` for each.

### Session network holder

- `SessionNetwork.open` in `sandbox/jail_network.py` starts `agent6-jail --hold-netns`, which makes a user and a network namespace, brings the loopback up, prints `ready` and waits for its stdin to close.
- `SessionNetwork.open(door=policy)` asks for port 3128 (`proxy.LISTEN_PORT`), receives the socket close-on-exec, and refuses the start unless it is a TCP socket listening on `127.0.0.1:3128`.
  The listed-hosts proxy (`sandbox/proxy.py`) then serves it on a thread of the agent process, outside the network, until `SessionNetwork.close`.

### Jail job ownership

- `jail/src/session.rs` builds handles from a random instance nonce and the request id.
- `status`, `read` and `stop` accept no command pid.
- `jail/src/jobs.rs` starts a worker per job and records status and errors from its private channel.
- On Linux each worker opens its own list of children as a subreaper before applying filesystem restrictions.
- A Linux spawn (`jail/src/jobs/spawn.rs`) gets a private subreaper too, which kills what the command left before it writes the end frame.
- The macOS owner (`jail/src/macos/`) starts a private session and puts the command in its own process group.
  The worker signals the group before reaping its leader but cannot stop a descendant that left the group.
- An exit code received in a status or stop response stays authoritative after a cleanup failure or transport loss.
- No completion response means an unknown outcome, even if the transport exits successfully.
- [Owned-process cleanup](security.md#owned-process-cleanup) and [Captured output](security.md#captured-output) state the boundary.

## A review

- `harness/review` runs the in-loop panel.
- `/review [TARGET]` is an ordinary session whose first message is the review instruction: `directive.parse_review` parses it, and `app/review/directive.py` builds the comparison and the message.
- `agent6 sessions review ID` reviews a finished session's record in one provider call (`app/review/recap.py`), and writes nothing to the repo or the memory.
- A panel's reviewers are children, dispatched through `harness/parallel/panel.py`.
- Panel preparation retains the [review target](formats.md#reviewtarget) under `refs/agent6/<session>/review/<base-tree>-<head-tree>`.
  The ref keeps both trees until the session is removed, even after chain pruning.
- Retention never moves the operator's index, HEAD, visible branches or run chain.
- `app.merge.execute_merge` enforces the merge guard for the CLI, the web, the TUI and auto-merge: an open grounded block refuses the merge unless `review.block_on = "none"`.
- [Review and findings](usage.md#review-and-findings) and [`[review]`](config.md#review) state the behaviour.

## Parallel runs

Each child runs in its own clone.

- The parent supplies the config snapshot, task, pins and remaining budget.
  A reviewer also gets a turn cap and deadline.
- The child forwards approval requests, waiting questions and usage to the parent.
- The root handles operator answers, accounts for the whole run and writes to the original repository's branches and memory.

Work starts through `run --parallel`, a composer's `/parallel` directive, a live `/parallel` steer or the model's `parallel` tool.

- `sessions/child_dispatch.py` writes the dispatch record to `<session-dir>/dispatch/<group>.json` before any child launches.
- `harness/parallel/recovery.py` settles the dispatches an earlier execution left behind, before a resumed one's first provider call.
- A dispatch reserves ids, not budget: each child starts under what the parent has left (`BudgetTracker.available`), and its settlement charges its final usage once (`budget_children.settle_child`).
- A child cannot dispatch work: every child bootstrap sets `AGENT6_CHILD=1`, and `app.parallel.launch.dispatch_authority` separates work dispatch from panel scheduling.
- Children end with the execution that started them (`ParallelDispatcher.close`).
- A stopped child never merges by itself.
- A [child's end](formats.md#childend) records how the child stopped, independently of [what the parent did with its work](formats.md#childmerge).
- The parent's model marks the task from the report with `update_task`; with no parent model, agent6 marks it from the ranking, the merge and the verify result.
- Under agent6-owned git, only the sole child or the first-ranked attempt is eligible for an automatic merge into the parent chain.
- Under `git.control = "model"` every child keeps its ref.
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
| `manifest.json` | the session record and later stamps |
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
| `worker.pid` | the worker process and its execution id, if recorded |
| `approvals/`, `questions/` | one `<id>.answer` file per prompt, whichever front-end answers, in `questions/` also a parent's `answer_child` and the operator's unsent `<id>.draft` ([drafts](usage.md#answer-questions-and-approvals)), and in `approvals/` the session-wide allow and deny marker per scope, a child's in its run's dir |
| `frontends/` | one file per front-end registered to answer this run, named for its pid |
| `review-actions/` | one request and one reply file per finding action (Fix, Resolve, Reopen) a surface put to the run |
| `queue/` | the operator's queued tasks, standing goal and retirements (`/task`, `/standing`, `/retire`) and a pick of the model or the effort, read at the turn boundary |
| `shells/` | the roster of background commands the run started |
| `stop.request` | the last execution stop, inert on resume |
| `background-stop.request` | pending background command and queued child ids for one execution |
| `steer.request`, `compact.request` | the operator's pending asks, which the loop reads at its turn boundary |
| `steers/` | the instructions queued behind the steer in flight, one file each in the order sent, which the worker moves into the slot oldest first |
| `untracked-at-start` | the files the run treats as the operator's (repo-root-relative, NUL-separated): those untracked when it started, plus those that appeared between executions and it cannot show it wrote |

A fork clones a source run's state as of a checkpoint into a new session dir with a new id (`app/fork.py`).

- The source run and the operator's checkout are never mutated, except by `/undo`.
- A fork is a commit plus the conversation up to that turn: no checkpoint holds uncommitted bytes.
- [Formats](formats.md) covers the [support levels](formats.md#support-levels) of every saved format.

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
- `sessions/ipc.py` handles answer files, stop, clear and compact requests.
- One gate (`tools/operator_prompts.py`, held by the dispatcher) mints the prompt ids and journals every prompt and answer pair, whichever front-end answers.
- The journal is durable: an append failure on anything but the streaming deltas stops the run (`EventWriteError`), and in-process listeners see an event only after its write landed.
- Journal append order, not timestamps, orders events.
- [Formats](formats.md#journal) owns the journal envelope, event names and payload fields.
- [Exit codes and end reasons](cli.md#exit-codes-and-end-reasons) lists every end, and [Session receipts](usage.md#review-and-findings) the receipt.

## Sign-in

- `providers/oauth.py` resolves a configured issuer or the fixed ChatGPT registration through `profile_for(entry)` into a frozen `OAuthProfile`.
- `ui/cli/connect_oauth.py` runs the browser, device and paste flows through the resolved profile.
- [Secrets and `connect`](security.md#8-secrets-and-connect) states the bound store's rules.

## Media attachments

- `kinds.MediaAttachment` holds static image or PDF bytes in memory, and a tool result carries it beside unchanged text.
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

# Architecture

## Layering

Each layer imports only from lower layers and shared packages.

<!-- diagram: layering -->

- A dashed edge would mark an upward import.
- Shared packages and modules: <!-- generated: substrate-names -->.
- [tach](https://docs.gauge.sh/) tracks the edges in [tach.toml](https://github.com/agent6-dev/agent6/blob/master/tach.toml).

## Packages

<!-- generated: packages -->

## The run lifecycle

| Stage | Owner |
|---|---|
| Start or resume | `app/run.py:run_task` or `app/resume.py:resume_task` |
| Shared preparation and teardown | `app/session/prepare.py` (`hold` ends an opened session and its stash, then releases both locks and drops an unrecorded worktree) |
| Execution | `app/execution.py:run_execution` |

<!-- diagram: run-lifecycle -->

## A run

One model drives tool calls in one conversation under the system prompt.
The harness (`harness/loop.py` and `loop_*.py`) dispatches calls, saves snapshots and meters usage.

- Multi-step work stays in that conversation without a planner handoff or, by default, a separate reviewer.
- Advisors (`guards`, `metric_rules`, `quiet_turns`) and finish gates (`finish_gates`) run in declared order.
- Run mode finishes with `finish_session`, plan with `finish_planning` and ask with final prose.
- After the gates pass, `loop_finish.handover` applies operator requests before checking for queued work.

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

`loop_resume.save_resume_snapshot` writes `loop_state.json` before the worker call and after tool results.
Only the pre-call write creates the numbered checkpoint.

| [Action](usage.md#resume-and-fork) | Source |
|---|---|
| Resume | Latest snapshot and returned results from any interrupted dispatch, marking other calls interrupted without repeating them |
| `fork --at-turn N` (`app/fork.py`) | Checkpoint N in a new session, leaving the source intact (run forks take only committed bytes) |
| `/undo` | Fork in the same checkout |

## Verification

- `harness/verify/gate.py` schedules [automatic verification](usage.md#verification) under `models.worker.verify` through the same dispatcher and approvals as `run_verify_command`.
- `evidence.VerificationEvidence` records each attempt's command, scope, trees and outcome.
- A pass covers the final tree only if it matches both the before and after trees.

## Commits and the working tree

Under [agent6 control](config.md#git), `harness/run_chain.py` and `run_checkpoint.py` commit through `vcs/git/merge_ops.py` on `refs/agent6/<id>/head`.
[agent6's git](security.md#git) uses a temporary index and leaves HEAD in place.

- Editing turns commit as verified on a passing gate, otherwise as checkpoints.
- The run excludes [initially untracked files](#session-state-on-disk) from commits.
- `git.dirty_tree` governs tracked edits on start and resume (`app/resume_tree.py`).
- `app/resume_chain.py` picks the continuation point after a merge.

## The curator and its locks

One in-process `GraphCurator` (`graph/curator.py`) per run validates each worker, planner or operator change against a pydantic schema.
Two writers with separate caches could lose parent-child links.

| Flock | Guards |
|---|---|
| `<session-dir>/worker.lock` | One writer per session, released on process death (`run`, `resume` and `fork` refuse a second writer) |
| Session directory, per mutation | A concurrent fork's read of the graph |
| `<state-dir>/locks/<checkout-id>.lock` (`sessions/lock.py`) | One run-mode writer per checkout (plan and ask have no edit tools) |

A second run on the checkout parks with its task, pins, standing goal and parallel tasks in the manifest until [resume](usage.md#resume-and-fork).

- `add_task` and `update_task` check `depends_on` edges for cycles.
- `list_tasks` reads the graph, which never picks a tool.
- The root starts `in_progress` and `/task`, `/standing` and `run --standing` add children that depend on it.

## Compaction

`harness.compaction.driver.default_strategy` selects from the route's `EndpointCompaction` at the start of an execution and at each live model or effort change.

| Strategy | Above [`drop_at_chars`](config.md#compaction) | Summary |
|---|---|---|
| Local (`Tiered`) | Replace eligible results with placeholders | Restart from a local summary |
| [Signed](providers.md#anthropic-messages) (`Endpoint`) | Ask the endpoint to clear the oldest eligible results, leaving local messages intact | Ask the endpoint for a summary block |

Clearing more results costs a cache miss from the first newly cleared result onward.
After a resume or live model change to a route without signed compaction, a signed summary becomes a text notice.

| Trigger for either strategy | Rule |
|---|---|
| [Manual summary](usage.md#compaction) | At least four messages |
| Size | At least four messages and context including the prefix above `summarize_at_chars` |
| Size or [idle](config.md#providersname) after a restart | Context must also reach 1.25 times the post-restart size (a live model or effort change clears that size) |
| Worker request too long | `harness/loop_drive.py` retries at most once per turn, only if a local restart shortens the conversation |
| `/clear` | Local before the next worker call, ahead of cold-start and summary checks |

The task graph and pins survive a restart, with the current task back in view and pins verbatim (4,000 characters total).

**Anthropic Messages.** HTTP 401, 402, 403 and 429 prevent [fallback to the helper](providers.md#anthropic-messages).
So do fatal provider errors other than media input errors.

| Output | Token cap unless `extra_body.max_tokens` overrides it |
|---|---|
| Worker | Model limit if listed, else 32,000 (65,536 on metric runs until two empty-turn nudges per streak), or the thinking reserve plus 8,192 if larger |
| Opus 5.6 signed summary | Raise `summary_max_tokens` to at least 16,000 (64,000 at `xhigh` or `max`) or the thinking reserve plus 8,192 if larger |

- On a signed prefix mismatch with enabled or adaptive thinking, agent6 retries with `prefix_mismatch_behavior = "drop_block"`, even under local compaction.
  The retry setting lasts for that model and conversation through this execution.
- An explicit `extra_body.thinking.block_binding.prefix_mismatch_behavior` stands.
- `/clear` drops thinking signed for discarded history and logs a warning.
  With `prefix_mismatch_behavior = "error"`, signed thinking in the unread tool turn prevents the clear.

## Memory and skills

- `context/memory.py` indexes `<state-dir>/memory/` by each fact's first nonempty line, one Markdown file per fact.
- The [file tools](security.md#file-access) read memory in run, plan and ask and write in run only, without a jail mount.
- `<state-dir>/memory-use.json` tracks reads and writes for `agent6 memory list`.
- When enabled, `context/skills.py` discovers skills at execution start and `tools/skill_folders.py` prepares read-only grants at jail startup.

## Tool dispatch

`harness/toolset.py` selects each mode's tools from `tools/schema.py`.
`tools/dispatch.py` audits calls, enforces the mode, checks approvals and owns verification evidence and the jail session.

| Call | Path |
|---|---|
| Built-in | Family function with a frozen `ToolContext` and raw arguments |
| File | Host path resolution within the [file boundary](security.md#file-access) |
| Command or verification | Same [execution target](#execution-targets), terminal escapes stripped before output caps (`terminal.py`) |
| MCP | The request's offer, then the approval policy of the running server, from its start spec |

Under `partial` and `none`, a run's commands share a `TMPDIR` named `agent6-<session prefix>-*` (`tools/policy.py:command_temp`).

| [MCP](mcp.md) owner | Responsibility |
|---|---|
| `app/session/mcp_roster.py` | Per-execution server selection, rejected editor entries by position, transport and reason without launch data |
| `tools/mcp_client.py` | Connection state and stdio processes |
| `tools/mcp_wire.py`, `mcp/redaction.py` | Stdio and HTTP messages, private inputs removed from [replies](security.md#mcp) |
| `tools/mcp_handshake.py` | Revision negotiation, one deadline across retries |
| `tools/mcp_calls.py` | Tool listing, one call deadline across continuations and roster refreshes |
| `tools/mcp_search.py` | Tool search, loaded definitions, the offer each call must match |

<!-- diagram: tool-dispatch -->

Built-in tools: <!-- generated: tool-names -->.

## Execution targets

- `app/session/runtime.py:prepare_local_execution` opens one local session before gate inference or workspace commands.
  Setup, baseline verification, model commands and later verification share it.
- `tools/policy.py` assembles permissions and grants.
- `tools/target_policy.py` resolves local controls, network and HOME.
- For [containers](security.md#containers), `sandbox/container.py` discovers the target and installs the launcher through its exec prefix.
  Only the run whose start created the container owns it.

## Jail supervisor protocol

`sandbox/jail_session.py` uses one serving launcher per run over a local or container transport.
Local Linux and [macOS](installation.md#platforms) share the `spawn_launcher` and `JailSession.connect` handshake.
Preparation failure stops execution with the launcher's error.

| Component | Responsibility |
|---|---|
| `jail/src/main.rs`, `jail/src/linux/` | Policy and dispatch, Linux session setup |
| `jail/src/session.rs` | Newline-delimited JSON, one nonblocking stdin reader even during foreground commands, only the serve loop writes stdout |
| `sandbox/jail_protocol.py` | Frame requests and responses, drain stderr independently and retain the last 64 KiB |
| Foreground and background commands | `/dev/null` on stdin, separate stdout and stderr pipes, no protocol streams or private job channels |

| Frame | Rule |
|---|---|
| Ready | Protocol version and random `instance` after setup (Python refuses malformed readiness or version mismatch) |
| Request | One active at a time with a positive, increasing `id`: `run`, `background`, `status`, `read`, `stop`, and on Linux `probe` or `mapping` |
| Response | One per request, same `id` and readiness `instance` |
| `{"kind":"cancel","id":N}` | Only the active request with that id, no separate response |
| EOF | Stop the foreground command without waiting for its deadline or handing it back, then end the session and its jobs |
| Malformed input | Stop the active job before shutdown |

On Linux, `sandbox/jail_spawn.py:Spawner` takes calls from multiple threads, each with the caller's descriptors and a `subprocess.Popen`-like result.

- On the private channel, `t` sends SIGTERM and `c` or channel closure kills the command.
- The worker sends one end frame: `returncode`, `signal`, `timed_out` and `survivors`, or `error` and `survivors`.

### Session network holder

`sandbox/jail_network.py:SessionNetwork.open` starts `agent6-jail --hold-netns`.
The holder creates user and network namespaces, brings up loopback, prints `ready` and waits for stdin to close.

- With `door=policy`, `open` requires a close-on-exec TCP listener on `127.0.0.1:3128` (`proxy.LISTEN_PORT`).
- The [listed-hosts proxy](security.md#network) (`sandbox/proxy.py`) serves it from an agent thread outside the namespace until `SessionNetwork.close`.

### Jail job ownership

`jail/src/session.rs` builds handles from the instance nonce and request id.
`status`, `read` and `stop` take no command pid.

| Owner | Action |
|---|---|
| `jail/src/jobs.rs` | Start a worker per job, record status and errors from its private channel |
| Linux worker | Open its list of children as a subreaper before filesystem restrictions |
| Linux spawn (`jail/src/jobs/spawn.rs`) | Use a private subreaper to kill remaining processes before the end frame |
| macOS worker (`jail/src/macos/`) | Start a private session and signal the command's process group before reaping its leader |

- A status or stop exit code stands after [cleanup failure](security.md#sandbox) or transport loss.
- Without a completion response the outcome stays unknown even if the transport exits successfully.

## A review

| [Review](usage.md#review-and-findings) | Implementation |
|---|---|
| `/review` | Ordinary session with a review instruction from `directive.parse_review` and `app/review/directive.py` |
| `sessions review` | One provider call in `app/review/recap.py`, no repo or memory writes |
| Panel | Reviewer children through `harness/parallel/panel.py` |
| Merge guard | `app.merge.execute_merge` checks `review.block_on` for CLI, web, TUI and auto-merge |

Panel preparation keeps both [target trees](formats.md#reviewtarget) under `refs/agent6/<session>/review/<base-tree>-<head-tree>` until session removal, even after chain pruning.
Retention leaves the index, HEAD, visible branches and run chain untouched.

## Parallel runs

Each [parallel child](usage.md#worktrees-and-parallel-attempts) runs in its own clone.

- The parent supplies the config snapshot, task, pins and remaining budget.
  A reviewer also gets a turn cap and deadline.
- The child forwards approval requests, waiting questions and usage to the parent.
- The root handles operator answers, accounts for the whole run and writes to the original repository's branches and memory.
- `sessions/child_dispatch.py` writes the dispatch record to `<session-dir>/dispatch/<group>.json` before any child launches.
- `harness/parallel/recovery.py` settles the dispatches an earlier execution left behind, before a resumed one's first provider call.
- A dispatch reserves ids, not budget: each child starts under what the parent has left (`BudgetTracker.available`), and its settlement charges its final usage once (`budget_children.settle_child`).
- A child cannot dispatch work: every child bootstrap sets `AGENT6_CHILD=1`, and `app.parallel.launch.dispatch_authority` separates work dispatch from panel scheduling.
- Children end with the execution that started them (`ParallelDispatcher.close`).
- A stopped child never merges by itself.
- A [child's end](formats.md#childend) records how the child stopped, independently of [what the parent did with its work](formats.md#childmerge).
- The parent's model marks the task from the report with `update_task`; with no parent model, agent6 marks it from the ranking, the merge and the verify result.
- Under `git.control = "model"` every child keeps its ref.
- A refused import leaves the clone in place.
- See [Parallel children](security.md#parallel-children) and [`[harness.parallel]`](config.md#harnessparallel).

## Session state on disk

`<state-dir>` is `$XDG_STATE_HOME/agent6/<repo-id>/`, outside the workspace.
Sessions live in `<state-dir>/sessions/<bucket>/<session-id>/`.

- `kinds.SessionKind.bucket` selects `runs/`, `plans/`, `asks/`, `machines/` (authoring) or `reviewers/`.
- Bare session ids share one namespace across buckets.
- [Usage](usage.md#carry-your-state-with-the-workspace) covers the temporary `.agent6/` layout.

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
| `outputs/<sha256>.txt` | [saved outputs](security.md#media) named by the SHA-256 of their UTF-8 bytes |
| `pruned.json` | explicit artifact pruning time, file counts and last transcript sequence |
| `worker.pid` | the worker process and its execution id, if recorded |
| `approvals/` | `<id>.answer` for file replies and standing markers by scope (a child's in its run's directory) |
| `questions/` | `<id>.answer` for file replies including `answer_child`, unsent `<id>.draft` ([drafts](usage.md#answer-questions-and-approvals)) |
| `frontends/` | one file per front-end registered to answer this run, named for its pid |
| `review-actions/` | one request and one reply file per finding action (Fix, Resolve, Reopen) a surface put to the run |
| `queue/` | the operator's queued tasks, standing goal and retirements (`/task`, `/standing`, `/retire`) and a pick of the model or the effort, read at the turn boundary |
| `shells/` | the roster of background commands the run started |
| `stop.request` | the last execution stop, inert on resume |
| `background-stop.request` | pending background command and queued child ids for one execution |
| `steer.request`, `compact.request` | the operator's pending asks, which the loop reads at its turn boundary |
| `steers/` | the instructions queued behind the steer in flight, one file each in the order sent, which the worker moves into the slot oldest first |
| `untracked-at-start` | the files the run treats as the operator's (repo-root-relative, NUL-separated): those untracked when it started, plus those that appeared between executions and it cannot show it wrote |

[Formats](formats.md#support-levels) gives each record's support level.

## Machines

`app/machine/check.py` checks the [bundle](state-machines.md#bundle-validation), config and command `PATH` for `machine check`, `test` and `create`.
`machine/journal.py` keeps the recorded bundle, `journal.jsonl`, [snapshots and logs](config.md#machine), single-writer lock and `data/` (`$AGENT6_MACHINE_DATA_DIR`) under `<state-dir>/machines/<id>/`.

| Operation | Rule |
|---|---|
| Step | `machine/engine.py` validates and journals the result before replacing the blackboard and routes on the recorded outcome |
| Continuation | `machine run` refuses to continue if the definition or scripts differ from the recorded bytes |
| Crash recovery | Resume replays the journal through the last completed step |
| `machine replay` | Follow the recorded path offline, including the poke payload on the wait's `signal` fact (`WaitFact.payload`) |
| `machine run --restart` | Move the entire stopped instance to `<state-dir>/<id>.archived-<UTC time>` and start fresh |

- **External effects can repeat.** A crash after an effect but before its step reaches disk makes resume run the step again.
- If HEAD lacks work on the machine's chain or branch, `--restart` refuses, leaves the instance in place and names the merge and discard commands.
- [Command results and cleanup](formats.md#executionjobs) are separate from the machine's terminal status.

## Events

- The CLI, TUI, web and ACP share the `viewmodel` fold of `logs.jsonl` in append order, not timestamp order.
- `agent6 attach --json` and web endpoints emit the read model's wire form.
- `sessions/ipc.py` handles file replies, stop, clear and compact requests.
- `tools/operator_prompts.py` assigns prompt ids and journals prompts and answers across front-ends.
- In-process listeners see events only after the write.
  Append failures except for streaming deltas stop the run (`EventWriteError`).

See [Formats](formats.md#journal), [exit codes and end reasons](cli.md#exit-codes-and-end-reasons) and [receipts](usage.md#review-and-findings).

## Sign-in

- `providers/oauth.py` resolves a configured issuer or the fixed ChatGPT registration through `profile_for(entry)` into a frozen `OAuthProfile`.
- `ui/cli/connect_oauth.py` runs the browser, device and paste flows through the resolved profile.
- [Secrets](security.md#secrets) states the bound store's rules.

## Media attachments

- `kinds.MediaAttachment` holds static image or PDF bytes in memory, and a tool result carries it beside unchanged text.
- [Media](security.md#media) states what goes upstream.

## Bench and development switches

| Variable | Set by | Effect |
|---|---|---|
| `AGENT6_DEBUG=1` | you | re-raises an unexpected error with its traceback instead of writing a crash-report file, and adds the loop's log to a run's output, on a terminal and in a file |
| `AGENT6_CHILD=1` | agent6 | marks a child of a session (a child, a machine state, a `/btw` question), which cannot dispatch work ([Parallel runs](#parallel-runs)) |
| `AGENT6_STREAM_TO_LOG=1` | agent6 | a detached spawn or child emits its stream deltas as events with no console echo |
| `AGENT6_LAUNCH=<path>` | agent6 | the child's launch file (`app/parallel/launch.py`), which the bootstrap refuses when it is missing, malformed, foreign-owned or exposed |
| `AGENT6_OPERATOR_PATH=<entries>` | agent6 | agent6's unfiltered start PATH, which each agent6 process it starts reads and removes at startup for command lookup only (`host_path.py`) |
| `AGENT6_SKIPPED_PATH=<entries>` | agent6 | the PATH entries agent6 dropped from its own PATH (`host_path.py`), which a run's start names |

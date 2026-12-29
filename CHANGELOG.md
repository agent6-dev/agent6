# Changelog

All notable changes to agent6 are documented in this file, the format is based on [Keep a Changelog](https://keepachangelog.com/en/2.0.0/).

agent6 is at version 0.x and unstable: every release may break config keys, saved formats and commands.
A renamed or removed config key stops the config from loading with a message that names what to write instead.

## [Unreleased]

## [0.0.48] - 2026-12-29

### Added

- `--git-init` on `agent6 run` and `agent6 plan` creates a git repository in a folder outside one, with a first commit of the folder's files; `git.auto_init = true` does so at every start of a run or a plan.
- `notify.pass_env` passes named environment variables to the operator's notification hook.
- `notify.terminal_events = true` sends `terminal.working`, `terminal.blocked`, `terminal.idle` and `terminal.exit` to `notify.on_event`.
- agent6 reads context windows from vLLM and llama.cpp model lists.
- The `ollama` provider reads loaded models' context windows from `/api/ps`.
- Above 10 offered MCP tools, `mcp_tool_search` loads up to five definitions at a time.
  Set `mcp.tool_search_threshold = 0` to turn it off.
  Claude Code keeps the full list.
- `agent6 config set --secret mcp.servers.NAME.headers.HEADER VALUE` sets a private HTTP header for a `url` MCP server.
- `/background`, `Ctrl+B` in the terminal UI and **Background command** on the web move the running command to the background at once.
  `/now TEXT`: interrupt the model call or background `run_command` (with an image, the instruction waits in the queue).
  Moving a command to the background needs `harness.command_checkin_s > 0`, the default.
- `mcp.servers.<name>.tools` selects the tools to offer from that server, by default all its usable tools.
- `/clear` drops earlier turns and summaries before a live run's next model call.
  It keeps the task, opening images, files and memory.
- `compaction.clear_at_task_start` clears the conversation after the opening job passes, at the start of tasks you queue (`"queued"`), top-level tasks (`"top_level"`) or every task (`"all"`).
  The default is `"off"`.
- `agent6 model ROLE PROVIDER/MODEL` adds a role under `[models]`.
  Start the name with an ASCII letter, then use ASCII letters, digits, `-` or `_`.
  `all` names the built-in roles together.
  Each role inherits unset fields from `models.default`.
- `agent6 run`, `plan run`, `ask`, `resume` and `fork` take `--model ROLE` for the role's settings, `--model PROVIDER/MODEL` for the route alone and `--effort LEVEL` for the reasoning effort.
- `/model` and `/effort` show or change a live session's choices before its next model call.
  At a start or resume prompt, `/model`, `/effort` and `/preset` set the choices for the next message.
- If the effective config has no default model, the TUI and web new-session forms save your `provider/model` pick as `models.default.model` in the global config.
  The setting stays even if the session fails to start.
- `agent6 ask --session-id ID` names the session.
- To list available commands, enter `/help` in the pause menu, at the `run -i` prompt or as the first task, plan or question.
  `/help` also works in the TUI and web composers for starting, steering and resuming a session.
- `/task TEXT` at the end of a run resumes it with the task queued.
- `/stop ID` stops one child, queued or running, or one background command such as `bg1`.
- `agent6 run --parallel` and `/parallel` take an effort per attempt, as in `/parallel low:worker,max:reviewer -- compare the designs`.
- `parallel`, `review.reviewers[].model` and `harness.parallel.judges` take roles you add.
  Each attempt uses its role's `verify` setting.
- `harness.parallel.parent_answers = true` lets the parent's model answer a child's questions with `answer_child`.
  `answer_child` takes `question_id` and returns it with `child` and `status`.
  You can still answer first, and only you can approve a call.
  The default is `false`.
- `agent6 answer ID --approval APPROVAL_ID TEXT` answers only the named approval while it remains open.
  `agent6 answer ID` lists the choices and accepts their labels, including `"allow all"`.
- `models.<role>.task_checkoff = false` stops summaries from adding or completing tasks.
- `models.<role>.task_finish_retries` sets how many times agent6 returns a finish request for open tasks the model created (`3` by default, `0` to disable).
- `models.<role>.settled_notice_after_turns` sets the idle turns after an edit or a passing verify before a reminder to finish.
- `models.<role>.task_stuck_notice_after_turns` sets the turns between reminders to split or finish the task.
  Both reminders default to `0` (off).
- `read_session` includes answers to questions and takes `regex = true` to search with a case-sensitive ripgrep pattern on one line.
- A cut tool result shows both ends and a path for `read_file` to page through the saved text, even after compaction.
  On Linux, commands can also read saved command output.
- Linux and macOS wheels include `rg` for searches and jailed commands.
- The macOS wheel for Apple silicon includes a supervisor for local commands without a container.
  They require `sandbox.memory_limit_mib = -1` and run without a jail.
- `sandbox.pass_env` lists environment variables to pass to commands under `full` and `partial` isolation.
  agent6 refuses provider `api_key_env` names and `AGENT6_WEB_SECRET`.
- `agent6 connect bedrock-claude` and `agent6 connect bedrock-openai` ask for the base URL with your region in place of `{region}` and set `api_key_env = "AWS_BEARER_TOKEN_BEDROCK"`.
- `agent6 connect` asks for the base URL and OAuth settings of a custom provider.
  For a provider name without a template it offers the `openai` backend, where 0.0.47 offered `anthropic`.
  At its credential prompt, `none` removes a saved key.
- `agent6 config set --secret mcp.servers.NAME.env.VARIABLE VALUE` saves a stdio server's key in `secrets.toml`.
  `agent6 config unset --secret mcp.servers.NAME.env.VARIABLE` removes it, and `agent6 mcp remove NAME` removes the server's keys.
- `agent6 acp connect` signs in through the editor's terminal and checks the default model.
- ACP `auth/status` checks the current config and credentials in the launch directory.
- ACP editors sign out with `logout` on protocol 1.
  On protocol 2, use `auth/logout` when the handshake offers terminal authentication.
  Sign-out removes the saved credential for the launch directory's current default provider.
  It leaves settings and environment keys alone.
- ACP editors can set a title without changing the task, preview session options and change the model or effort while a prompt runs.
- With `mcp.enabled = true`, `mcp.acp_stdio_servers = true` lets an ACP editor start programs under the run's isolation before tool approval.
  agent6 skips them under `container` and runs them without a jail under `none`.
  `mcp.acp_http_servers = true` lets the editor supply HTTP endpoints and headers for discovery from the host before tool approval.
  Both default to `false`.
- In the TUI, `Ctrl+F` searches the conversation, including collapsed entries; Findings opens from the menu.
- The TUI and web merge dialogs let you edit each commit's title and say why a merge would fail.
- In browsers that support `hidden="until-found"` and `beforematch`, Find reveals matches in collapsed transcript text and thinking.
- With clipboard access, you can now copy a full finding ID from the web transcript as well as the findings view.
- On the web, **regex** searches files and revisions with Perl-compatible patterns under `git.backend = "git"`.
- On the web Git page, `?path=<path>` now also opens a file's diff in the working tree.
- `agent6 sessions graph ID` shows a task's rationale when it differs from the title.
  `agent6 attach ID --json` includes `rationale` on each task.
- `agent6_docs` serves the [glossary](docs/glossary.md).
- The [security page](docs/security.md#the-launchers-rules) states what the launcher guarantees when it plans a jail and what the proofs assume.
  The proofs check system paths against the launcher's bind list and assume the `any` loop only for the protected-path iterator.

### Changed

- **Breaking:** `agent6 resume`, `agent6 fork` and `/undo` refuse sessions saved by 0.0.47, including sessions from a pack.
  You can still read and prune them or start a new run with their context using `agent6 run --from ID "TASK"`.
  For a start that 0.0.47 parked, copy the task from `agent6 sessions show ID` and start again.
- **Breaking:** `agent6 sessions merge ID` refuses a session with a `review.start` or `review.panel` record from 0.0.47, even with no findings and `review.block_on = "none"`.
  You can still merge sessions without those records.
  If `agent6 sessions show ID --json` still lists `agent6/ID` as `run_branch`, run `git merge agent6/ID` on the intended base branch.
- **Breaking:** a config written by `agent6 config fill` in 0.0.47 no longer loads.
  Move the values you want to keep, including those in presets, before `agent6 config fix` drops the old keys.
  Fix provider entries and reviewer lists by hand.
- **Breaking:** rename `git.auto_prune` to `git.auto_delete_branch`.
- **Breaking:** agent6 now uses one name and email for both author and committer on its commits.
  For each field, it checks `[git.commit]`, then `GIT_COMMITTER_NAME` and `GIT_COMMITTER_EMAIL`, then git's `user.name` and `user.email`.
  It keeps `GIT_AUTHOR_DATE` but ignores `GIT_AUTHOR_NAME`, `GIT_AUTHOR_EMAIL` and git's separate `author.*` and `committer.*` name and email settings.
- **Breaking:** rename `harness.parallel.max_children` to `harness.parallel.concurrency`.
  Children beyond that limit wait in order, up to 1,024 children per request.
- **Breaking:** rename `machine.pass_env` to `machine.allowed_env`, keeping `pass_env` in each tool state.
- **Breaking:** move `harness.verify.when` to `models.default.verify` (`"never"`, `"finish"` or `"turn"`).
- **Breaking:** replace `harness.prompt.decompose` with `models.default.decompose`: `true` for `"on"`, `false` for `"off"`, and choose either in place of `"auto"`.
  The default is `false`.
- **Breaking:** move `harness.stagnation_notice_after_s` to `models.default.stagnation_notice_after_s`.
  The notice defaults to `0` (off), down from 300 seconds.
  By default, the worker no longer gets reminders to finish after three idle turns or to split or finish a task after 20 turns without progress.
- **Breaking:** in `providers.<name>.service_tier` on `openai` and `responses`, replace `"standard"` with `"default"` and `"fast"` with `"priority"`.
- **Breaking:** replace `review.reviewers[].temperature` with `models.reviewer.temperature`.
  A judge named by `provider/model` takes the reviewer settings, not the worker's.
- **Breaking:** config load refuses `models.<role>.temperature`, even `0.0`, on `chatgpt` and `claude_code` instead of ignoring it.
  The same applies on Anthropic when `effort` enables thinking.
  Remove `temperature` from the role that sets it, for example with `agent6 config unset models.default.temperature`.
- **Breaking:** `models.<role>.temperature` now defaults to unset.
  When agent6 sends no temperature, the provider chooses one.
  Set `temperature = 0.0` to restore the old default on routes that accept it.
- **Breaking:** if a provider refuses a temperature you set, the call fails.
  agent6 no longer retries without it or drops it on later calls.
- **Breaking:** update moved keys in a machine's `[config]` and its states too.
  A waiting instance cannot continue with a changed machine file.
- **Breaking:** `telemetry.prometheus_file` must be absolute and `telemetry.endpoint` must be a URL without a user or password.
  Put credentials under `[telemetry.headers]` in `secrets.toml`.
  An invalid port in `telemetry.endpoint` stops the config from loading even with telemetry off.
- **Breaking:** `sandbox.run_commands` defaults to `"auto"`: allow commands under `full` isolation without the host network, ask otherwise.
  Where `"auto"` allows commands, `agent6 mcp serve` offers command tools too.
  Set `sandbox.run_commands = "ask"` to restore the prompt.
- **Breaking:** `sandbox.protect_workspace = "auto"` keeps the workspace read-only to commands in `ask` and `plan` under `full`, unless the execution has a worktree setup command to run.
  A read-only workspace uses the same command approvals as `run`.
  Set `"off"` for a writable workspace with a prompt, or `"on"` to require protection under `full`.
- **Breaking:** outside a container, commands search your `PATH` first, then any fixed folders it lacks.
  A checkout entry such as `.venv/bin` can supply a program by name.
  `partial` and `full` skip folders the jail cannot show.
  agent6 still drops workspace entries from its own host `PATH`.
- **Breaking:** `harness.parallel.tool` defaults to `true`, so a top-level run's model can start and steer children.
  Set `harness.parallel.tool = false` to withhold those tools.
- **Breaking:** `agent6 mcp serve` calls its patch tool `apply_patch_and_verify` in place of `apply_patch_in_sandbox`.
- **Breaking:** `read_file` refuses an image wider or taller than 8,000 pixels, even under 2 MiB.
- **Breaking:** a session keeps its model, role, effort and preset across resumes and forks.
  Changing `agent6.preset` no longer selects another preset for an existing session, even for its sandbox settings.
  Use `agent6 resume ID --preset NAME` to switch.
- **Breaking:** budget flags last one invocation.
  At the `ask>` prompt, budget caps apply to each question separately.
  `/cost` shows the latest question's token and cost summary.
  After a follow-up, `RUN TOTAL` covers the whole session.
- **Breaking:** a resume reads `harness.verify.command` from the current config.
  `"auto"` restores only a gate the session inferred or adopted.
- **Breaking:** a number after `/parallel` needs `--` before the task, as in `/parallel 2 -- fix it`.
- **Breaking:** if any standard stream lacks a terminal, `agent6 tui` and `agent6 attach ID --tui` exit 2.
  `agent6 run --tui` and `agent6 plan run --tui` still fall back to CLI mode.
- **Breaking:** sessions stream even to a pipe or file, including the model's reasoning.
  With no terminal on standard error, runs and plans stream to standard output, as do the agent states of `agent6 machine run`.
  `agent6 machine create` streams to standard error.
- The limits on a silent provider reply are config keys.
  Under `[providers.<name>]`, `stream_first_token_timeout_s` defaults to 120 seconds, `stream_idle_timeout_s` to 45 and `stream_block_idle_timeout_s` to 300 inside thinking or tool calls; 0.0.47 applied the 300 seconds to thinking only.
- **Breaking:** `agent6 sessions list --json` and `agent6 sessions show ID --json` replace `model_from_flag` with `role`.
  `sessions show` also replaces `parent_session_id` with `forked_from_session_id`.
- **Breaking:** in `agent6 sessions receipt ID --json`, `cache_usage` replaces `thinking_blocks_dropped` with `thinking_blocks_dropped_peak` and `tool_results_cleared` with `tool_results_cleared_peak`.
- **Breaking:** when a session's worker dies, `agent6 sessions list --json`, `agent6 sessions show ID --json` and `agent6 attach ID --json` report `dead` instead of `stale` in `status`.
- **Breaking:** the web API is no longer a public format and can change in any release.
  This release changes routes and fields.
- **Breaking:** session manifests replace `models.driver_from_flag` with `models.driver_role` and `harness.preset_from_flag` with `harness.preset_source`, and drop `budget`.
  The fork parent moves from `parent_session_id` to `forked_from_session_id`.
  `forked_from_journal_size` counts how many bytes of the source journal the fork's conversation holds.
  It reads `null` if the count is unknown or a new first message replaces the conversation.
  `opening_undone` is `true` when `/undo` took back the first message and nothing has replaced it.
- **Breaking:** manifests group `parked_task`, `parked_operator_task` and `parked_reason` under `parked` as `task`, `operator_task` and `reason`.
  `review_base_tree` and `review_refs` become `review.base_tree` and `review.refs`.
- **Breaking:** `stop.request` now holds JSON naming the execution, not an empty file or `now`.
  If agent6 reports a damaged request, remove the file before resuming.
- **Breaking:** journal readers take the last `execution.settings` per `execution_id` and `directive.refused` in place of `task.request_refused` and `pin.refused`.
- **Breaking:** in `logs.jsonl`, `session.stop` replaces `turns` with `last_turn`, the turn the execution ended on or `0` if it reached none.
  `stopped_by` records what stopped a child.
- **Breaking:** in `logs.jsonl`, `parallel.dispatched` replaces `children` with `child_count`.
  `review.reused` replaces `findings` with `finding_count` and `review.start` replaces `reviewers` with `roster`.
- **Breaking:** in `logs.jsonl`, `review.panel` replaces `n_block` and `n_abstain` with `blocking_model_count` and `abstaining_reviewer_count`.
  In `review.panel.repeat_merge.groups[]`, `reviewers` becomes `reviewer_count`.
- **Breaking:** in `logs.jsonl`, `tool.result` and `media.refused` replace `attachment.source_path` with `attachment.source_label`.
  `agent6 sessions transcript ID --json` replaces `source.source_path` with `source.source_label` for each image and PDF.
- **Breaking:** OpenTelemetry names the root span `invoke_agent` instead of `agent6.execution` and puts children in their parent's trace.
  The root carries `gen_ai.operation.name` and `gen_ai.conversation.id`.
- **Breaking:** `process.exit.code` replaces `agent6.tool.exit_code`.
  A non-zero exit without an operator stop sets `error.type` to the code and `outcome="error"` on `agent6_tool_calls_total`.
  Successful spans leave status unset.
- **Breaking:** read the configured provider name from `agent6.provider` instead of `gen_ai.provider.name`, which uses the OpenTelemetry name where one exists.
  `gen_ai.response.model` names the model the provider reports.
- `agent6 ask` and `agent6 plan` offer configured MCP tools, ask even for a saved `allow` and give spawned servers a read-only workspace under `full`.
- The journal records model changes (`driver.set`), context clears (`compact.cleared`) and errors from git commands that exited 0 (`git.errors`).
- The optional `sizing` object on `compact.deduped`, `compact.dropped`, `compact.summarize.call` and `compact.too_long` records the inputs and limits of the compaction decision, and the source of the limits in `sizing.limits_source`.
  Older records can lack it.
- `parallel.returned.children[].end.kept_clone` gives the path of the clone agent6 kept at a stop or after a failed import, or `""` if agent6 recorded none.
  A child's `end` also includes `kept_clone` in `agent6 sessions list --json`, `agent6 sessions show ID --json` and `agent6 attach ID --json`.
- A background command gets a `command.ended` event and an OpenTelemetry span.
- `diff.updated` includes `additions` and `deletions`.
- **Breaking:** For runs and plans without a configured verify command, `verify.resolved` replaces `verify.inferred` and `turn` replaces `adopted_at` on adoption or removal (`dropped`, `why`).
- `agent6 attach ID --json` includes `answered_by` and `unseen` on questions and `last_model_call.retry_at` while the provider waits to retry.
  `provider.retry` records `delay_s`.
- A session at its budget or turn limit reads `stopped` instead of `failed`.
- A machine whose worker died has `status` `dead` instead of `stopped`.
- Set `AGENT6_DEBUG=1` to see `LOOP:` lines alongside the conversation.
- `agent6 sessions prune` can remove a clean worktree even when the session committed nothing.
- `agent6 sessions merge --method ff_only` refuses `-m`.
- `agent6 sessions show ID` says why a parent cannot continue a child.
  The dispatch record holds the reason in `continue_error`.
- `agent6 plan show`, `sessions graph` and `sessions transcript` exit 0 when the named session has no plan, graph or transcript yet; `sessions transcript --json` still exits 2.
  `sessions transcript --seq` refuses a missing call.
- A follow-up at the `ask>` prompt resumes the conversation, including tool calls and results.
  After `/reset`, the next question starts a new session.
- In the TUI, `Alt+S` opens **Session** in place of `Alt+R` for **Run**.
- In the TUI, a waiting question stays above the message box instead of opening a dialog and taking focus, and a message you send waits behind it.
  Press `Tab` in the box to open the question.
  **Session > Answer a question…** also opens queued questions.
- An approval prompt asks again when you type an answer outside the choices.
- The CLI, TUI and web approval prompts label standing answers "for this session".
- MCP tools send the model static images within `read_file`'s limits and report each image they leave out.
- `agent6 connect mcp.NAME` uses `mcp.servers.NAME.startup_timeout_s` (10 seconds by default) for discovery, the handshake and each page of tools, and exits 1 on an HTTP error.
- `agent6 connect --status [NAME]` exits 2, not 0, when it cannot read the config or `secrets.toml` or when provider NAME is not configured; a failed live check still exits 0.
- On Anthropic, `providers.<name>.extra_body.max_tokens` overrides each worker turn's base cap: the listed output limit or 32,000 tokens without one (65,536 on metric runs until two empty-turn nudges per streak).
- On `responses`, agent6 no longer sends an output cap, even for `compaction.summary_max_tokens`.
  `providers.<name>.extra_body.max_output_tokens` caps every call.
- Claude Code takes up to 50,000 UTF-16 units per tool result.
- For models with adaptive thinking, `claude_code` asks Claude Code for `--thinking-display summarized`.
- Outside bounded reviews and judge calls, the model gets the local date, turn number and elapsed minutes each turn, even without a cap.
  agent6 adds context use when known.
- The context meter and automatic compaction use the window from the provider's model list; for unknown windows the meter, but not automatic compaction, also uses `providers.<name>.price_list_fallback`.
- `harness.went_quiet_max_nudges` also limits retries when replies end at the output or context limit without a complete tool call.
  When retries run out, the run can end with `reply_cut`.
  A complete call before the cut still runs.

### Removed

- **Breaking:** agent6 keeps no file of your answers and no longer reads or sends `decisions.md` in the state folder.
  Put rules that should apply to later sessions in `AGENTS.md`.
  `agent6 memory decisions` and the journal events `decision.recorded`, `decision.unrecorded` and `nudge.memory_flip` are gone.
- **Breaking:** `agent6 unpack` refuses a 0.0.47 pack that lists `repo/decisions.md`, and `agent6 pack` refuses that pack or a `pack-base.json` in the state folder that lists it: remove the entry, and the file from the pack.
- **Breaking:** delete `harness.memory_advisory` from the config.
  A passing verify no longer prompts the model to save a memory.
- **Breaking:** `agent6 run --decompose` is gone.
  Set `models.worker.decompose = true` to ask the worker to plan subtasks before editing.
- **Breaking:** `read_file` on a folder replaces `list_dir`.
  `start_line` and `limit` select entries from the first 1,000.
- **Breaking:** the model no longer has `outline`, `find_definition` or `find_references`.
- **Breaking:** findings no longer have `category`, including in `list_findings`, `review.verdict` and `review.panel`.
  `agent6 sessions findings` refuses saved findings with that field.
- **Breaking:** `agent6 attach ID --json` drops `latest_diff` and keeps `recent_diffs`.
- **Breaking:** child launch files drop `notes` and require `driver_role`, so agent6 cannot import or continue a child from a 0.0.47 launch file.
  Manifests and `agent6 sessions show ID --json` drop `parallel.config_notes`.
- The model no longer gets a map of tracked files.
  It still gets the repository header, top-level listing, recent commits and any `AGENTS.md` instructions.
- `AGENT6_FORCE_STREAM` no longer controls streaming.
- The journal no longer records `steer.aborted`.

### Fixed

- A resume or fork tells the model the rules in force for this execution, not those of the first one.
  A change to the gate, metric or command permissions reaches the next request.
- A stop interrupts a model call even when output goes to a file.
- At `next`, `ask>` and the pause menu, a bracketed paste no longer sends each line separately.
- After `/undo` of the opening message, the model gets your replacement as its task without the text you took back.
- A second `/undo` of a session is refused and names the fork to resume; it used to revert the edits you made after the first.
- `update_task` can no longer mark the root task complete before the run finishes.
- A child uses its parent's preset and git identity, and its approval shows the isolation and network the command gets.
- When a provider error ends a child, you and its parent's model see the HTTP status, if any, and the provider's reason.
- `agent6 sessions compare` waits for every judge it started and marks the spend as partial when a judge's usage is unknown.
- A review panel reports `inconclusive` when a reviewer cannot start.
- The output limit error for reviewers and judges no longer suggests raising `max_tokens`.
- `/review` records the panel's findings as a first message or a steer, even with `review.when = "never"`.
- `agent6 sessions diff`, `sessions compare`, `sessions merge` and `run --from` work with sessions that started before the repository's first commit.
- After a merge, the `agent6` squash title and summary describe only the work since that merge.
- First-commit instructions use `git add -- FILE...` instead of `git add -A`, which can stage files in `sandbox.hide_paths`.
- If `agent6 run --worktree` cannot copy commits back, agent6 reports the failure, skips `git.auto_merge` and keeps the commits for resume.
- `agent6 sessions list` still lists sessions if git cannot run in the jail and says why it omitted the unmerged marks.
- A git process that keeps writing past its output limit no longer grows agent6's memory without bound.
- `agent6 config fix` leaves a list of several items intact when one is invalid and names what to fix by hand.
- `agent6 config set`, `add` and `remove` with `--machine-file` refuse a missing file.
- At a setup prompt, `Ctrl+D` no longer accepts the default.
  `agent6 init` skips the step and `connect`, `model` and `answer` stop.
- `agent6 connect mcp.NAME` and `agent6 mcp add NAME --url URL` handle a sign-in request at any step of startup.
- `agent6 config fix` keeps a preset's key that another config layer completes.
- After a provider refuses a worker request for its length, agent6 compacts once and retries.
- On Claude Code, a reply no longer trails the conversation by one message after a refused tool call.
- After Anthropic rejects the text before a signed thinking block, agent6 retries with `prefix_mismatch_behavior = "drop_block"` unless you set it yourself.
- A model with several price tiers uses the rate for the prompt length.
- A cost estimate uses a listed cache read or write rate even if the price list gives only one of them.
  Estimates for cached input were too low for models such as `openai/gpt-4.1`.
- `budget.max_plan_points` keeps counting when a plan window resets during a run.
- `agent6 machine run --restart` waits until the next run can start before archiving the previous one.
- A machine state can narrow `sandbox.home = "host"` but cannot widen it to `"host"`.
- A background command whose stop failed is no longer recorded as ended, so the stop can be tried again.
- A command that cannot start names the execution error instead of blaming the sandbox.
- A foreground command reports failure if agent6 cannot confirm cleanup, even when the command exited 0.
- agent6 refuses a command deadline outside the clock's range before starting the command.
- The job worker reaps processes that exit while the rest of the job runs.
- Under `sandbox.network = "listed"`, a tunnel keeps carrying the reply after one end stops sending, and closes when the other sends nothing for 30 seconds.
- On Linux 6.12 and later, commands can rename or hard-link files across workspace folders under `partial` and under `full` with `sandbox.network = "host"`.
- Under `sandbox.isolation = "none"`, a missing executable gives an error and exit 2 instead of a crash.
- The TUI accepts a follow-up in `agent6 run --tui` without holding up notifications or automatic merges.
- The web Git page can commit staged files beyond the first 2,000 changed files, and a link opens the diff of a file that a cut list leaves out.
- After you answer `allow all` or `deny all` at a command approval, the TUI's message box shows `run_commands allow (this session)` or `run_commands deny (this session)` on its border instead of `run_commands ask`.
- When you quit the TUI, it names each session it leaves running.
- The TUI's edit dialog stays open with the value you typed when the config refuses it.
- The address `agent6 web` prints signs in from a tab that is already open, and the secret leaves the address bar before the server answers.
- While a session is live in the checkout, the web Git page disables its write buttons and says why.
- The session lists of the TUI and the web UI reuse their reading of a journal that has not changed, instead of reading it at every refresh.
- The TUI's session list keeps its scroll position when a refresh changes nothing.

### Security

- In 0.0.47 and earlier, a jailed command could give later jails read access through a link in a tool folder, but writes still failed and `full` still hid `sandbox.hide_paths`.
  agent6 now takes tool folders from `sandbox.tool_paths` and follows no links to discover more.
- In 0.0.47 and earlier, `agent6 config presets` printed custom presets' `extra_headers`, `extra_query` and `extra_body` values and MCP URLs with keys in the query.
  It now masks them.
- `agent6 config show` and `agent6 mcp list` hide MCP URL queries.
  If you shared output from these commands or `agent6 config presets`, replace the credentials it showed.
- The journal now masks MCP URLs with a query.
  In older sessions, `logs.jsonl` and `agent6 sessions show --json` still expose keys in those queries.
  Replace any keys you shared.
- `agent6 mcp list` and `agent6 check mcp` list the names of a stdio server's private environment variables without their values.
- `agent6 check mcp` warns before it sends a credential over plain HTTP to another host, as a start does.
- Config errors no longer print passwords from provider, MCP, OAuth or telemetry URLs or `sandbox.hosts` entries.
- `agent6 connect` names the hosts that receive a `token_command` token before you accept the command.
  If you decline, agent6 writes no template and exits 2.
- agent6 masks server credentials in MCP replies and other inputs in errors.
  It withholds a tool whose name or schema contains a credential and a result whose JSON key contains one.
- Unless `sandbox.isolation` is `none`, a start warns by name about each server with `mcp.servers.<name>.sandbox.unconfined = true`.
- **Breaking:** agent6 refuses a shortened flag as unknown.
  In 0.0.47 and earlier, `--auto` meant `--auto-approve` and `--disable` meant `--disable-sandbox`.
- **Breaking:** a start in a subdirectory of a repository refuses and names the repository's top level.
  In 0.0.47 and earlier, a command could create `.git` in such a workspace, and agent6's own git then used that repository in place of yours.
- **Breaking:** `sandbox.isolation = "full"` requires Linux 5.12 or later.
- **Breaking:** `sandbox.tool_paths` grants commands read and execute access, not file tools.
  The defaults are `/opt/pipx`, `/usr/local`, `~/.cargo/bin`, `~/.local/bin`, `~/.local/share/pipx`, `~/.local/share/uv/python` and `~/.local/share/uv/tools`.
  If a link points outside the jail, add the installation folder to `sandbox.tool_paths`.
  `agent6 check sandbox` lists those links.
- **Breaking:** in `sandbox.tool_paths`, `sandbox.extra_read_paths`, `sandbox.extra_write_paths` and MCP server grants, replace links you can change with their targets.
  A start refuses such a link in a configured path and skips a default tool folder with a warning.
  A grant that becomes a link during launch fails the launch.
- A grant below a system link such as `/usr/local` now works and stays on `PATH` where the jail shows it.
  Under `partial`, folders outside the jail's grants stay off `PATH`, including virtual environments.
- `agent6 check sandbox` shows where linked grants lead and tests git in its jail under `jail_git`.
  A start that cannot run git there names the folder to grant.
- **Breaking:** under `full` and `partial`, `sandbox.extra_read_paths` and `sandbox.extra_write_paths` below your home also appear at the same paths in the jail's `HOME`.
  Writes there fail for a read grant and reach your own folder for a write grant.
  If a file or non-empty folder blocks a link, the start warns and leaves it in place.
- Under `full`, a link on the way to a mount point prevents the mount of a read grant or tool folder and fails the launch for other mounts.
  A start refuses a configured read or tool folder behind a link in another grant unless the jail shows the target.
- `full` refuses a workspace or write grant where another mount would hide a read-only mount.
- **Breaking:** Under `full` isolation with `git.control = "agent6"`, `sandbox.protect_git = "auto"` refuses write grants that let commands write or replace `.git`.
- `full` masks `sandbox.hide_paths` in every mount that shows them and refuses a start where a command could move a hidden path or change a link in its name.
  This includes children and forks with a write grant over the whole home and a hidden path in the repository.
- A start warns about a workspace link to agent6's config or state folder and a write grant that holds either folder below its first level.
- `partial` refuses a `sandbox.hide_paths` entry below a system link such as `/usr/local` where the target is readable.
- **Breaking:** `sandbox.extra_device_paths` requires device paths without links.
  `full` refuses `/dev/ptmx` and entries under `/dev/pts` or `/dev/shm`, which belong to the jail.
  Hiding `/dev/ptmx` under `full` also fails the launch.
- With `sandbox.isolation = "none"` or `"container"`, a command can keep the Linux capabilities agent6 holds where the command runs.
  The container runtime still sets the container's limits.
- `full` grants read access to `/etc/fonts`.
- Jailed commands cannot create user namespaces, so Chromium cannot start with its own sandbox there.
- On `x86_64`, the jail refuses x32 system calls.
- Under `full`, a machine in a subfolder keeps the whole first-level folder read-only to its states.
  Under `full` and `partial`, a machine with a tool state refuses to start if a `sandbox.hide_paths` entry is its `data/` folder or inside it.
- At a terminal, "allow all" and "allow host" last through follow-ups at `next` until the `agent6` command exits.
  A new command, including `agent6 resume`, clears those grants on its first execution.
  A "deny all" answer lasts for the session.
- A machine's agent states share standing answers for each scope.
  Grants last through state changes and `--exit-on-wait` until the machine stops or ends.
  When a machine supervisor dies, command approvals expire at the next start and denials stand.
- Machine agent states no longer send control sequences from model output to the terminal.
- `agent6 pack` and `agent6 unpack` warn in a project inside another git checkout.
  `unpack` warns before it asks.
- A start checks the linked worktree's own `.agent6/` and refuses commands if it cannot inspect `.agent6/`.
- Under `full`, `sandbox.protect_git = "on"`, or `"auto"` with `git.control = "agent6"`, refuses a write grant from another checkout over the repository or into its git directory.
- `sandbox.protect_git` covers the git directory that a `.git` file or link names inside the workspace: `full` keeps it read-only to commands, and the edit tools refuse it.
  If it lies below the workspace's first level, commands cannot write in the first-level folder that holds it.
- Where jailed commands can write `.git`, a start copies shared git object files and refuses symbolic links in the object store.
- When agent6 has recorded that commands could write a repository's `.git`, local clones and fetches use the source's git jail where it applies.
  `git.backend = "gitoxide"` refuses a clone, fetch or linked worktree that needs that jail.
- agent6 refuses a local fetch when git turns the source into a relative path.
- In 0.0.47 and earlier, a jailed command with write access to `.git` could make the Git page's **Fetch** send commit ids of another repository on the machine to the remote.
  Fetch now sends only the commit ids that the project's own refs lead to.
- In 0.0.47 and earlier, a jailed command with write access to `.git` could change a remote's URL after the Git page showed it, and **Fetch** and **Fetch PR** contacted the new URL; both now refuse a URL that the page does not show.

## [0.0.47] - 2026-12-08

### Added

- `sandbox.network = "listed"` lets a jailed command reach only the hosts in `sandbox.hosts` and the hosts the session allows, over https on port 443 through agent6's proxy; it needs `full` `sandbox.isolation`.
- Under `"listed"`, a command's result lists each connection the proxy refused, and agent6 asks about each refused host once the command returns.
- `sandbox.hosts_unlisted` sets what `fetch`, and a command under `"listed"`, do with a host off `sandbox.hosts`: `"ask"` (the default) or `"deny"`.
- A host prompt offers "allow host", "deny host" and "deny unlisted", and `agent6 answer ID deny-unlisted` gives the last from the command line.
- `git.backend = "gitoxide"` (experimental) runs agent6's own git operations through the agent6-gitoxide helper in place of the `git` program; agent6's wheels do not include the helper.
- `agent6 connect mcp.<name>` signs in to a `url` MCP server that answers `401`, after it prints the server, the sign-in service and the scopes and asks to continue.
  `--status` shows the stored sign-in, and `--logout` revokes it.
- `agent6 mcp add NAME --url URL` signs in when the server asks, with `--oauth-client-id ID` for a client registered by hand, and `agent6 mcp remove` signs out first.
- agent6 speaks MCP revision 2026-07-28 (stateless requests), as a client and in `agent6 mcp serve`, and falls back to the `initialize` handshake of the earlier revisions; `mcp.servers.<name>.protocol_version` pins one.
- Answers to a question set are a draft until you send them, on the web, in the TUI, in a terminal dialog and in `agent6 answer`.
- One list holds every open question set of the repository: the web **Questions** page, the TUI **Questions** screen, and `agent6 answer` with no session.
- `--image PATH` sends up to four images with the task of `agent6 run` or `agent6 plan`, or with an `agent6 ask` question.
- When `read_file`, `list_dir`, `outline`, `apply_edit` or `apply_patch` first touches a folder below the working directory, each `AGENTS.md` between the two is added to that tool's result, once per run.
- The verify and setup commands come from the `AGENTS.md` nearest the working directory that states one.
- `agent6 machine install`, `update` and `remove` keep machines in the data directory, so any repository runs one by name.
  Install takes a file, a folder or a git repository and runs nothing from it.
- Jailed commands can read and run the files of each skill `use_skill` serves.
- `harness.memory` sets what a run does with the memory store: `"write"` (the default), `"read"` or `"off"`.
- On the web, a click copies a commit hash, a session id, a ref name, a path or a command line, and a code block has a copy button.
- On the web Git page, Shift+click or Shift+Enter on a graph row compares it with the opened commit.
- On the web Files page, each line number links to its line, and an HTML preview can open at an element, says when the file changed on disk and fills a page's answer forms from its saved answers.
- On macOS (Apple silicon), `sandbox.isolation = "container"` runs commands in a Linux dev container; the macOS wheel bundles the x86_64 and aarch64 launchers.
- Telemetry: the metric `agent6_cost_partial` is 1 when the cost sum is a lower bound because some spend is unpriced.

### Changed

- **Breaking:** `sandbox.fetch_approved_hosts` is renamed `sandbox.hosts`, and an entry that is not a host name, such as `https://pypi.org` or `pypi.org:443`, stops the config from loading.
  `agent6 config fix` drops the old key without moving its value, so copy the list across by hand.
- **Breaking:** `harness.verify.command` defaults to `"auto"`, which infers the gate each run, and `[]` now runs gateless.
  If your config sets `[]` to infer, delete the line or set `"auto"`.
- **Breaking:** `git.worktree.setup_command` defaults to `"auto"`, which reads the nearest `AGENTS.md` `## Setup command` block, and `[]` now runs nothing.
- **Breaking:** `container.exec`, `container.runtime`, `container.workspace` and `git.worktree.base_dir` default to `"auto"`, and an empty value (`[]` or `""`) stops the config from loading; `agent6 config fix` drops it.
- **Breaking:** a provider's `extra_body` key that agent6 controls (`messages`, `model`, `stream`, `tools`, tool choice, the response shape) stops the config from loading.
- **Breaking:** an MCP server name that contains `__` or ends in `_` is refused at load and by `agent6 mcp add`.
- **Breaking:** a `skills.extra_dirs` entry must be absolute or start with `~`.
- **Breaking:** skill frontmatter is read as YAML, through PyYAML, a new dependency.
  A skill whose frontmatter is not YAML, repeats a key, holds an anchor or alias, or nests past 8 levels is skipped with a warning that names the line.
- **Breaking:** a skill's install record is `.origin/<name>.toml` beside its folder.
  `agent6 skills update` skips a skill an earlier release installed until `agent6 skills install --force` installs it again.
- **Breaking:** a machine's `tool` or `agent` state names the variable its output fills with `output = "<variable>"`, and `capture` and `output_schema` are gone.
  A machine file that names them stops loading, with the `output` line to write, and an instance recorded with them is refused.
- **Breaking:** a machine name follows the skill name rule: 1 to 64 characters of lowercase letters, digits and hyphens, so a name with an underscore stops loading.
- **Breaking:** a machine argument with no `/` or `.` is a machine name: `agent6 machine run fixer` runs the machine named `fixer`, even where a file or folder of that name exists.
- `models.<role>.effort`, `compaction.drop_at_chars` and `compaction.summarize_at_chars` default to `"auto"`, and `config show`, the TUI and the web print the value a run uses beside it: `"auto"  (full)`.
- The squash commit subject is the task's first sentence, cut within 72 characters, and its body is the worker's last closing statement.
- The end-of-run line names every term, zero included (`0pt + $0.03`), and one plan point is one percentage point of the usage window that moved most during the run.
- More actions ask first, in the TUI (`d` unsets a config setting, `f` and `F` fix findings on a live run, `x` stops a machine) and on the web, and each confirmation dialog opens on **Cancel**.
- The jail launcher waits on commands through `pidfd_open` in place of polling: a trivial command took a median of about 8 ms, down from about 85 ms, in the project's measurement.
  Inside a container, the launcher needs Linux 5.3 and a seccomp profile that allows `pidfd_open`, as Docker's and Podman's defaults do.
- On Python 3.15, an install no longer needs a C compiler, since tree-sitter 0.27.0 ships wheels for it.

### Removed

- **Breaking:** `harness.settled_stop_after`, the older `harness.verify_settled_stop_after` and the settled stop are removed: a run ends when the model finishes, when you stop it, or at a limit.
- **Breaking:** `harness.verify.infer` is removed: set `harness.verify.command = "auto"` to infer the gate, or `[]` to run gateless.
- **Breaking:** Intel Macs are not supported: tree-sitter-language-pack 2.0.0 ships no wheel or grammars for them, and the macOS wheel is tagged for Apple silicon only.
- `agent6 init` no longer offers to add entries to `.gitignore`: a project's ignore file is the operator's.

### Fixed

- In a container that masks `/proc`, as Docker and Podman do by default, `sandbox.isolation = "auto"` resolved to `full` and every run failed at start; it now resolves to `partial` with a warning, and an explicit `full` refuses with the reason.
- With `container.runtime` left to discovery, a `docker` without socket access ended discovery before Podman was asked.
- A background command could read as ended before its last output was read.
- A git failure read as a clean tree: `sessions remove` and `sessions prune` deleted a worktree whose edits git could not read, and now keep it with git's reason.
- Under a required filter agent6 does not run, such as Git LFS without `git.run_repo_drivers`, a discard or branch switch on the web Git page could leave a tracked file deleted; agent6 now refuses first and names the filter.
- `sessions diff`, `sessions list`, `pack`, the TUI, the web, ACP and `mcp serve` ran git with the repository's hooks and drivers off, whatever `git.run_repo_hooks` and `git.run_repo_drivers` said; every command now follows both keys.
- agent6's git could wait on an ssh passphrase or host-key question on a terminal nobody watched; a fetch now fails at once, with a line that names the question.
- A call whose answer reported no usage counted as $0; spend now reads as unknown (`$?`), or as a lower bound (`~$0.03`) beside priced calls.
- Tool-call arguments nested hundreds of levels deep crashed the run; JSON nested deeper than 100 levels is now refused as invalid.
- Provider errors that cannot succeed on a retry fail at once: `usage_not_included`, `invalid_prompt`, `credit_balance_exhausted`, and a 429 whose body names a spent balance.
- With `backend = "responses"`, a replayed reasoning item no longer carries its raw text, which made the next request invalid under the Open Responses schema.
- An HTTP MCP server's log or progress event before its response no longer fails the call, a server's `ping` gets an answer, and a stdio server that exited starts again at the next call.
- `agent6 mcp serve` answers `ping`, uses the spec's JSON-RPC error codes, and returns arguments that fail a tool's schema as a tool error the model can correct.
- Deleting a session from the web or the TUI asked again on the terminal `agent6 web` ran in, and held the request for up to 120 s.
- On the web, Enter in an ended run's empty composer resumed the run, a paid run from one key; it now does nothing.

### Security

- `fetch` refuses an IPv6 address that carries a private IPv4 address (IPv4-mapped, IPv4-compatible, NAT64, 6to4, Teredo): on a network with a NAT64 translator, `64:ff9b::a9fe:a9fe` reached the cloud metadata address `169.254.169.254`.
- Where a jailed command or an edit tool can write a clone's `.git`, agent6 makes the clone with copied object files: with hard links, a write to an object in the clone rewrote the repository's stored object.
  A copied clone takes more disk.
- Where a jailed command can write `.git` (`partial` `sandbox.isolation`, `sandbox.protect_git = "off"`, `git.control = "model"`), agent6's own git for that checkout runs in the checkout's jail, so a driver a command writes into `.git/config` runs there, not on the host.
- agent6 drops each PATH entry inside the run's workspace from its own environment, so a `git` that a jailed command writes to `<repo>/.venv/bin` no longer runs on the host.
- **Breaking:** a run refuses to start from an agent6 installed inside its workspace, such as the project's own `.venv`, which a jailed command could rewrite; `--allow-workspace-install` or `AGENT6_ALLOW_WORKSPACE_INSTALL=1` allows it.
- **Breaking:** under `sandbox.isolation = "container"`, `agent6 mcp serve`, `agent6 machine create` and a run's spawned MCP servers ran their commands on the host with no jail, and now refuse.
  To use them, install agent6 inside the container; a server with `unconfined = true` still starts.
- Under `partial` isolation on Landlock ABI 6 (Linux 6.12), a command can signal only the processes of its own jail; on an older kernel, the run warns.
- A workspace or write grant of `/` is refused under `full` and `partial` isolation; under `partial` it made every folder of the host writable.
- A command with no jail (`sandbox.isolation = "none"`, `agent6 exec`) no longer inherits git's repository variables, such as `GIT_DIR` and `GIT_INDEX_FILE`.
- `AGENT6_DETACHED_AWAY=approve` grants only the `command` and `mcp.<server>` scopes that hold no answer, so a standing "deny all" stands, and it never grants a host.
- `agent6 config fix` no longer drops invalid keys inside a `[providers]` entry, and exits 2 instead: a partial drop could send the key `api_key_env` names to the default endpoint.
- `[mcp.servers.*].pass_env` and `[machine].pass_env` refuse `AGENT6_WEB_SECRET`, as they refuse a provider's `api_key_env`.
- A start refuses a workspace that holds the installed skills or machines folder.
- `skills install` leaves `.git`, which holds the remote's address, out of the installed skill, and `use_skill` refuses files whose name starts with a dot, such as `.env`.
- A stdio MCP server that sends requests and never reads the answers can no longer grow agent6's memory without bound.
- `agent6 mcp serve` holds the workspace lease, so `agent6 pack` refuses beside it, and it refuses every config a run or `agent6 exec` refuses.

[Unreleased]: https://github.com/agent6-dev/agent6/compare/v0.0.48...HEAD
[0.0.48]: https://github.com/agent6-dev/agent6/compare/v0.0.47...v0.0.48
[0.0.47]: https://github.com/agent6-dev/agent6/compare/v0.0.46...v0.0.47

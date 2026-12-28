<!-- Generated from docs/config_template.md by docs/gen_config.py; edit those, then regenerate. -->
# Configuration

The [security model](security.md) covers what `[sandbox]` and `[git]` enforce.

## Rules

- **Defaults**: set only the values you want to change.
- **`"auto"`**: a key whose right value depends on what a run meets (the model, the machine, the repository) defaults to `"auto"`, and each run works the value out.
  Any layer can write `"auto"`, so a higher layer can return a key to it.
- **The value a run uses**: `config show`, the TUI and the web print the written value, then the value a run uses when the two differ: `"auto"  (full)`.
- **`"auto"` and explicit values**: for a sandbox setting, `"auto"` takes the strongest option the host supports and warns when it falls back; an explicit value the host cannot honour refuses and names what is missing.
- **Commands**: a command is a list of words run without a shell; write a pipeline as `["sh", "-c", "a && b"]`.
- **Flags**: a per-run flag, such as `--max-usd`, overrides its key for that run.

## Where config lives

The layers, lowest precedence first:

| Layer | Path | Set with |
|---|---|---|
| built-in defaults | (none) | (secure defaults, always present) |
| global *(default location)* | `$XDG_CONFIG_HOME/agent6/config.toml` | `agent6 connect`, `agent6 model`, `agent6 config set` |
| per-repo *(override)* | `$XDG_STATE_HOME/agent6/<repo-id>/config.toml` | `agent6 init`, `agent6 config set --repo` |
| flag (FILE) | `--config FILE` | `agent6 run --config FILE`; may repeat, later files win |
| [machine overlay](state-machines.md#machine-config-overlay-config) | a machine file's `[config]` table | `agent6 config set --machine-file FILE` |

The per-repo config lives in the state dir, out of the workspace: per-machine, never committed.
[Command line](cli.md#config-commands) lists the commands that write and print config.

## `[agent6]`

| Field | Default | Meaning |
|---|---|---|
| `config_version` | `1` | Config schema version; only `1` is accepted. |
| `preset` | `"none"` | The preset this layer selects: `none` (no preset, and lookup stops here), a built-in (`no_review`, `review`, `deep_review`) or a `[presets.<name>]` table; applies above the layer that selects it; a more specific layer, `--config FILE` or a flag still wins; presets never stack |

### Presets

`agent6 config presets` lists them; select with `--preset <name>`, `agent6 config set agent6.preset <name>` (`--repo`), or the preset picker of the TUI and web new-task composers.

| Preset | For | Sets |
|---|---|---|
| `no_review` | turns off automatic review | `review.when = "never"` |
| `review` | three reviewers that can block the finish | `review.when = "finish"`, `review.block_on = "any"`, `review.reviewers = [{ focus = "security" }, { focus = "correctness" }, { focus = "tests" }]`, `review.concurrency = 3` |
| `deep_review` | five reviewers that can block the finish | `review.when = "finish"`, `review.block_on = "any"`, `review.reviewers = [{ focus = "security" }, { focus = "correctness" }, { focus = "tests" }, { focus = "edge-cases" }, { focus = "over-engineering" }]`, `review.concurrency = 5` |

| TUI config | Effect |
|---|---|
| Preset… | Sets `agent6.preset` in the chosen layer, then shows effective values and their layers |
| Save | Writes under `[presets.<name>]` in the chosen layer, or directly in that layer with `none` |
| Unset in a preset | Removes the first override found, repo before global |
| Remove entry… | Confirms name and layer before deleting the entry and its subtables (in the preset's layer if selected) |
| Remove a reviewer | Select by position |
| Add preset… | Creates and selects the table |
| Remove preset… | Deletes the table from both layers and resets `preset` to `none` |

This preset pairs a smaller model with verification at finish:

```toml
[presets.small.models.default]
model = "openrouter/mistralai/mistral-small-3.2-24b-instruct"
verify = "finish"
```

## `[budget]`

Reaching a cap stops the run (exit 3), but calls already in flight can take usage over the cap.

| Field | Default | Meaning |
|---|---|---|
| `max_usd` | `10.0` | Cap on one execution's metered spend: reported costs (otherwise token costs at the route's rates for the prompt length, including cache tokens) plus observed drops in credit balances; at the cap the run stops but can resume; `-1`: unlimited; `0`: refuses metered calls and calls that would spend purchased credits |
| `max_tokens_fallback` | `2000000` | Input plus output token cap for calls agent6 cannot price, such as local models and models without price data; `-1`: unlimited; `0`: refuses this usage |
| `max_plan_points` | `-1.0` | Cap on the plan percentage points one execution moves the account's usage windows, summed across window resets; other users of the account count too; `-1`: unlimited; `0`: refuses this usage |
| `allow_plan_overage` | `false` | Let a `chatgpt` or `claude_code` plan draw on purchased credits or extra usage past its included window; `false` stops the run at the next boundary, a circuit breaker and not a guarantee |

## `[compaction]`

Only local compaction uses `summarizer`, `elision_gists` and the `keep_` settings.

| Field | Default | Meaning |
|---|---|---|
| `clear_at_task_start` | `"off"` | Which task starts trigger `/clear` after the opening job passes<ul><li><code>off</code>: Continue the conversation across tasks</li><li><code>queued</code>: Only tasks you queue with `/task`</li><li><code>top_level</code>: All top-level tasks, including the model&#x27;s own</li><li><code>all</code>: Every task, including nested steps</li></ul> |
| `cold_start` | `"drop"` | local history on resume when the route changes or the provider's idle limit is reached (not used when the endpoint writes summaries)<ul><li><code>resend</code>: Send history without a cold-start rewrite</li><li><code>drop</code>: Replace all eligible old tool results</li><li><code>summarize</code>: Restart with a helper summary and the selected history</li><li><code>truncate</code>: Restart with the selected history and no summary</li></ul> |
| `summarizer` | `"worker"` | Who writes a local summary; `worker` falls back once to `helper` when refused or unusable, and `claude_code` always uses `helper`, since its live session cannot roll back<ul><li><code>worker</code>: Worker continues its own request</li><li><code>helper</code>: Replaced history with operator answers, without other tool output</li></ul> |
| `drop_at_chars` | `"auto"` | Total characters of tool output before the endpoint clears old results or agent6 replaces them with short notes; a number here requires a number in `compaction.summarize_at_chars`; `auto` uses 4 characters per token until the provider counts a request, then the ratio from the last measured request; `auto` uses 256,000 characters if neither the provider's model list nor agent6's table gives the context window<ul><li><code>auto</code>: 45% of the model&#x27;s context window</li></ul> |
| `summarize_at_chars` | `"auto"` | Total context size in characters above which agent6 or the endpoint can summarize the conversation; a number must exceed `compaction.drop_at_chars` and `compaction.keep_recent_chars`; `auto` uses 4 characters per token until the provider counts a request, then the ratio from the last measured request; `auto` uses 768,000 characters if neither the provider's model list nor agent6's table gives the context window<ul><li><code>auto</code>: Model&#x27;s window minus 16,384 tokens</li></ul> |
| `keep_operator_messages` | `-1` | At a local restart, keep the newest N messages the run was given (steers, answers and the task) word for word; `-1`: no limit; `0`: none outside kept turns |
| `keep_recent_turns` | `-1` | Local restart: keep up to N consecutive replies with their inputs and paired results, newest first; -1: no count limit; 0: keep no optional turns |
| `keep_recent_chars` | `80000` | At a local restart, the character cap shared by kept messages and recent turns; the newest turn stays whole even past the cap; `0`: keep nothing optional |
| `keep_thinking_turns` | `-1` | Newest assistant turns that keep their thinking when local compaction rewrites results or restarts; `-1`: all; else at least `1`, which keeps signed thinking with an in-flight tool call |
| `summary_max_tokens` | `2048` | Output token cap for either summary writer and for gists; a model's per-call minimum for reasoning tokens overrides a lower cap; agent6 omits this cap on `chatgpt`, `claude_code` and `responses` |
| `elision_gists` | `true` | Replace a large `read_file` result of a text file with a model-written gist before a bare placeholder; gists go too under continued pressure; `false`: placeholders at once |

- Above `drop_at_chars`, agent6 aims to cut tool output to half that limit.

## `[container]`

The container `sandbox.isolation = "container"` runs every command in; the runtime is the boundary and agent6 adds no confinement there.

| Field | Default | Meaning |
|---|---|---|
| `exec` | `"auto"` | Command prefix (argv, no shell) to run the launcher in a container you choose instead of discovering one; keep stdin open without a tty, as in `["podman", "exec", "-i", "NAME"]`<ul><li><code>auto</code>: Find this workspace&#x27;s running dev container by labels</li></ul> |
| `runtime` | `"auto"` | Command prefix for finding the container and building its `exec` command; an explicit prefix selects only that runtime and the run refuses if agent6 cannot query it<ul><li><code>auto</code>: Docker, then Podman, found on PATH</li></ul> |
| `workspace` | `"auto"` | workspace path inside the container; `auto`: the discovered bind mount's path, or the host path under `container.exec`; set: that path, which creates no mount |
| `worktree_base_dir` | `".agent6/worktrees"` | Where agent6 makes worktrees while commands run in the container, in place of `git.worktree.base_dir`: a relative path under the project root, which the container mounts |
| `start` | `[]` | Command (argv, no shell) that starts the dev container when discovery finds none, before agent6 looks again; with `container.exec` set, it runs at every run start; empty: a run refuses when none runs |
| `stop` | `[]` | Command (argv, no shell) that stops a container this run's `container.start` started, once every run using it has ended; empty: the container keeps running |

## `[git]`

| Field | Default | Meaning |
|---|---|---|
| `auto_init` | `false` | In a directory outside every git repository, start a run or a plan by running `git init` and committing every file there except `.agent6/`, the `sandbox.hide_paths` entries and what an ignore rule excludes, as `initial commit`; `false`: refuse that start; `--git-init` sets `true` for one start |
| `dirty_tree` | `"ask"` | What a run does with uncommitted changes to tracked files at its start, and a resume with the changes made since its last execution; `ask` needs someone to answer<ul><li><code>ask</code>: Ask whether to stash, include or cancel</li><li><code>stash</code>: Stash tracked changes for the run</li><li><code>include</code>: Include tracked changes in first commit</li></ul> |
| `auto_stash_pop` | `false` | At run or resume end, apply the pre-run stash back over the working tree, even over the run's uncommitted work; requires `git.dirty_tree = "stash"` |
| `control` | `"agent6"` | Who owns git during a run; under `model`, agent6 keeps no per-turn chain or run branch, and refuses `sessions diff`, `sessions merge`, `/undo`, `fork` and `sandbox.protect_git = "on"`<ul><li><code>agent6</code>: Harness owns per-turn commits and run branch</li><li><code>model</code>: Model owns commits and branches</li></ul> |
| `branch_per_run` | `true` | Keep a visible `agent6/<run-id>` branch at the run's chain tip; `false`: only the hidden `refs/agent6/<run-id>/head` ref; `--parallel` children always get one, since their work is imported by branch |
| `commit_per_turn` | `true` | Commit each editing turn to the run's own chain without moving HEAD; `false`: no agent6 commits, so resume from git, `sessions diff` and `sessions merge` degrade |
| `merge_method` | `"tasks"` | How `agent6 sessions merge` merges a run into its base; the run's per-turn commits stay on its chain either way; `sessions merge -m` makes one commit with that message, and refuses with `ff_only`<ul><li><code>tasks</code>: Squash consecutive checkpoints by task</li><li><code>squash</code>: Merge as one commit</li><li><code>merge</code>: Merge while preserving per-turn history</li><li><code>ff_only</code>: Require a fast-forward merge</li></ul> |
| `auto_merge` | `false` | Merge the run into its base branch when it ends by `finish_session`, or by `children_ranked` after merging its first-ranked child, with its gate passed or absent |
| `auto_delete_branch` | `false` | After an auto-merge, delete the run's branch where `git branch -d` allows it (`merge` and `ff_only`); after a squash, print the `-D` command instead; requires `git.auto_merge` |
| `run_repo_hooks` | `false` | Run the repository's `.git/hooks/*` during agent6's own git operations; `false` skips them, so repository code does not run on the host |
| `run_repo_drivers` | `false` | Run the repository's filter and merge drivers during agent6's own git operations; `false` switches each off by name, so repository code does not run on the host; repo-local Git LFS needs `true` |
| `backend` | `"git"` | The program agent6 uses for its own git operations; `gitoxide` requires the `agent6-gitoxide` helper and never falls back to git; the model's `git` in the jail is unchanged<ul><li><code>git</code>: Run the installed git program</li><li><code>gitoxide</code>: Run the agent6-gitoxide helper (experimental)</li></ul> |

### `[git.commit]`

A run refuses to start if `[git.commit]`, `GIT_COMMITTER_NAME` and `GIT_COMMITTER_EMAIL`, then the repository's `git config` leave either name or email missing.

| Field | Default | Meaning |
|---|---|---|
| `name` | none | Author and committer name for agent6's commits, also given to jailed commands as `GIT_AUTHOR_NAME` and `GIT_COMMITTER_NAME`; unset: `GIT_COMMITTER_NAME`, then the repository's `user.name` |
| `email` | none | Author and committer email for agent6's commits, also given to jailed commands as `GIT_AUTHOR_EMAIL` and `GIT_COMMITTER_EMAIL`; unset: `GIT_COMMITTER_EMAIL`, then the repository's `user.email` |
| `trailer` | `""` | A trailer line (`Key: value`) on every agent6 commit, such as `"Assisted-by: agent6:{model}"`; `{model}` is the model that wrote the code, several joined with `, `; empty: no trailer |
| `checkpoint_message` | `"agent6"` | Per-turn commit message style: `agent6 turn N: <summary>`, `type(scope): subject`, or one the model writes from git facts, falling back to `agent6` with a warning<ul><li><code>agent6</code>: Generate turn number and summary message</li><li><code>conventional</code>: Derive conventional subject from diff without model</li><li><code>model</code>: Ask model to write commit message</li></ul> |
| `squash_message` | `"agent6"` | Squash commit message style; `model` writes from the run's diff, task and closing statements, and falls back to `agent6` with a warning<ul><li><code>agent6</code>: Generate message from task and run summary</li><li><code>conventional</code>: Derive conventional subject from diff without model</li><li><code>combine</code>: Concatenate the git commit log</li><li><code>model</code>: Ask model to write commit message</li></ul> |

### `[git.worktree]`

| Field | Default | Meaning |
|---|---|---|
| `base_dir` | `"auto"` | Directory for worktrees and clones, grouped by repository; `auto`: `<cache_dir>/worktrees`; container runs use `container.worktree_base_dir` instead |
| `kind` | `"clone"` | The worktree a fork or a `run --worktree` run works in (children and machine states use clones); `linked` saves space for a large repository when `git.worktree.base_dir` is on another filesystem; under `git.control = "model"`, agent6 refuses `linked` for a fork of a run, and for a `run --worktree` run whose `sandbox.isolation` resolves to `full` or `partial`<ul><li><code>clone</code>: Clone of the repository with its own git data</li><li><code>linked</code>: Linked git worktree sharing the repository&#x27;s git data</li></ul> |
| `setup_command` | `"auto"` | Command (argv, no shell) run once in each new worktree before the first turn, in the run's sandbox; `auto`: the AGENTS.md `## Setup command` block; `[]`: skip; a nonzero exit or a 600 s timeout ends the session<ul><li><code>auto</code>: Nearest AGENTS.md setup block, else nothing run</li></ul> |

## `[harness]`

| Field | Default | Meaning |
|---|---|---|
| `max_turns` | `-1` | loop turns per execution before stop reason `max_turns`; `harness.max_turns = -1`: unlimited; fresh allowance on resume |
| `went_quiet_max_nudges` | `4` | Shared nudge limit for consecutive empty turns (no text, no tool call) and replies cut off without a complete tool call; `0` ends the run on the first such turn |
| `loop_guard_kill_threshold` | `10` | This many identical tool calls (same tool, same arguments) in a row end the run as `loop_guard_killed`; a notice comes every other turn from three on; `-1`: the notice only |
| `memory` | `"write"` | Access to repository memory; `off` limits `read_session` to this session and its direct children<ul><li><code>write</code>: Read facts and let a run write</li><li><code>read</code>: Read facts without writing</li><li><code>off</code>: Skip facts</li></ul> |
| `command_checkin_s` | `900.0` | Seconds before the model's `run_command` comes back as a still-running background job; also caps each `read_background` wait; `0`: no hand-back, no wait cap, and a foreground command dies at 600 s |
| `standing_patience` | `-1` | Fruitless standing-goal re-entries in a row (no tool call ran) before a soft end stands; `-1`: never, so only the budget, turn cap or operator ends the run; `0`: the first one ends it |

### `[harness.parallel]`

`concurrency` limits simultaneous work, continuations, judges and review panel members together in one run.

| Field | Default | Meaning |
|---|---|---|
| `tool` | `true` | Let a top-level run's model start children with `parallel` and steer or continue them with `steer_child`; `run --parallel`, the `/parallel` steer and the review panel work either way |
| `concurrency` | `4` | The most children a run executes at once, `1` to `1024`; additional children wait in order; at most 1024 children per request |
| `judges` | `["reviewer"]` | Who ranks attempts at one task and the candidates of `sessions compare`: per entry a role, a `provider/model` with the reviewer role's other settings, or a reviewer count such as `"2"`; `[]`: a passed gate first, then the lower known cost |
| `parent_answers` | `false` | Tell this run's model of each question a child asks and offer it `answer_child`; `false`: the operator is asked; a child's approval always goes to the operator |

### `[harness.prompt]`

| Field | Default | Meaning |
|---|---|---|
| `system_prompt_file` | `""` | A file that replaces run mode's built-in base system prompt, tool contracts included; agent6 still appends its dynamic blocks and warns at start when a core tool goes unnamed |

### `[harness.verify]`

| Field | Default | Meaning |
|---|---|---|
| `command` | `"auto"` | Command (argv, no shell) that checks whether a step passed; `auto` on resume reuses the session's inferred or adopted gate; `[]`: no gate on a run or resume, none inferred or adopted<ul><li><code>auto</code>: Inferred and printed per run, else gateless</li></ul> |
| `timeout_s` | `600.0` | Seconds before agent6 stops a verify or metric command, leaving no verdict; pytest may retry fewer tests (harness call or model's `run_verify_command`); `run_command` uses `harness.command_checkin_s` |
| `at_start` | `false` | Run the gate once before the first turn of a fresh run to check for existing failures; needs `models.worker.verify = "finish"` or `"turn"` and `sandbox.run_commands` other than `"deny"` |
| `retries` | `2` | How many times the harness returns a failed gate at finish to the model; `0`: end on the first failure; a gate that failed at the start gets no retries unless it passed during the run |

## `[machine]`

| Field | Default | Meaning |
|---|---|---|
| `keep_snapshots` | `5` | blackboard snapshots kept per machine instance; latest read by `machine status`, journal folded for recovery and `machine replay`; `machine.keep_snapshots = -1`: all snapshots |
| `keep_state_logs` | `50` | per-state log dirs kept under `<instance>/states/` (those of the step about to run always stay); watchable logs of each state's execution; full transition history in the journal regardless; `machine.keep_state_logs = -1`: all logs |
| `allowed_env` | `[]` | Environment variables a machine `tool` state may pass in through its own `pass_env`; a state naming any other refuses to start; provider `api_key_env` variables and `AGENT6_WEB_SECRET` are never allowed |

## `[mcp]` and `[mcp.servers.<name>]` (optional)

[MCP](mcp.md) covers adding a server, [setting credentials](mcp.md#sign-in-to-a-server), confining it and serving agent6 over MCP.

| Field | Default | Meaning |
|---|---|---|
| `enabled` | `false` | Master switch for MCP servers: `false` means no `mcp__*` tools reach the model, whatever `[mcp.servers]` lists. |
| `acp_stdio_servers` | `false` | Allow the ACP client's stdio programs to start before tool approval; requires `mcp.enabled = true` |
| `acp_http_servers` | `false` | Allow the ACP client to choose HTTP MCP endpoints and headers; requires `mcp.enabled = true`; discovery contacts the endpoints outside the jail before tool approval; anyone on the network path can read plain HTTP requests |
| `tool_search_threshold` | `10` | Above this many offered MCP tools across all servers, load definitions on search; 0 turns search off; Claude Code always gets the full list |
| `servers` | `{}` | Configured servers (`[mcp.servers.<name>]`); enabled tools appear as `mcp__<name>__<tool>` in `run`, `ask` and `plan` |
| `servers.<name>.command` | `[]` | argv of a spawned stdio MCP server; jailed like a command, plus `sandbox` grants; exactly one of `command` or `url` required |
| `servers.<name>.url` | `""` | operator-run http(s) MCP endpoint; connection only, environment and confinement outside agent6's control; exactly one of `command` or `url` required |
| `servers.<name>.token_env` | `""` | The environment variable holding a `url` server's bearer token, never logged; over plain `http://` off this machine the token is readable, so `mcp add` asks and each run warns |
| `servers.<name>.oauth_client_id` | `""` | client id registered by hand at a `url` server's sign-in service; `oauth_client_id = ""`: agent6 registers its own client |
| `servers.<name>.enabled` | `true` | `false` withholds this server's tools from the model without deleting the entry. |
| `servers.<name>.tools` | `"all"` | Server tool names to offer, "all" for every usable tool or [] for none<ul><li><code>all</code>: Offer every usable tool</li></ul> |
| `servers.<name>.pass_env` | `[]` | Variables passed from your environment to a spawned server by name; excludes provider `api_key_env` names, `AGENT6_WEB_SECRET` and names set for this server in `secrets.toml`. |
| `servers.<name>.sandbox` | none | Extra grants for a spawned server; `ask` and `plan` keep its workspace read-only under `full`; a `url` server runs under its own policy |
| `servers.<name>.approve` | `"ask"` | Approval for this server's tool calls; `--auto-approve` skips prompts for this invocation; `enabled = false` withholds the tools<ul><li><code>ask</code>: Prompt before each server tool call</li><li><code>allow</code>: Skip prompts in run only</li></ul> |
| `servers.<name>.protocol_version` | `"auto"` | MCP revision: probe in auto, or require this revision without probing.<ul><li><code>auto</code>: Probe for the newest shared revision</li><li><code>2026-07-28</code>: Use stateless requests</li><li><code>2025-11-25</code>: Require this handshake revision</li><li><code>2025-06-18</code>: Require this handshake revision</li><li><code>2025-03-26</code>: Require this handshake revision</li><li><code>2024-11-05</code>: Require this handshake revision</li></ul> |
| `servers.<name>.startup_timeout_s` | `10.0` | Seconds to wait for discovery, the handshake or a page of tools; a stdio server gets at most 10 seconds to answer discovery. |
| `servers.<name>.call_timeout_s` | `60.0` | Seconds before a `tools/call` fails; each call can restart a spawned server once, after a timeout or if it finds the server has exited |
| `servers.<name>.http_trust_env` | `false` | Let a `url` server's connection and the sign-in metadata on its origin use the environment's `HTTP(S)_PROXY`, `.netrc` and `SSL_CERT_FILE`; `false` keeps a local server's token off any proxy |

### `[mcp.servers.<name>.sandbox]`

| Field | Default | Meaning |
|---|---|---|
| `extra_read_paths` | `[]` | Paths this server may read and run beyond the run's sandbox (absolute or `~`); the workspace, system and tool directories and a writable HOME need no grant |
| `extra_write_paths` | `[]` | Paths this server may write beyond the run's sandbox (absolute or `~`). |
| `network` | `"auto"` | The network this server joins<ul><li><code>auto</code>: Private network where supported, otherwise host with warning</li><li><code>none</code>: Require private disconnected network</li><li><code>session</code>: Join run network without outside access</li><li><code>host</code>: Use the machine network</li></ul> |
| `unconfined` | `false` | Run on the host without a jail; requires empty path lists and `network = "auto"`; `ask` and `plan` refuse an unconfined server under `full` |

## `[models.<role>]`

| Field | Default | Meaning |
|---|---|---|
| `default` | none | required route for every model call; set with `agent6 model default PROVIDER/MODEL`; the only fallback for each role's unset fields |
| `helper` | none | model for helper summaries (`compaction.summarizer`), gisting (`compaction.elision_gists`), and verify-command inference; unset fields take `models.default` |
| `worker` | none | model for `agent6 run`, `agent6 ask`, their resumes, machine agent states and the model-written squash message; unset fields take `models.default` |
| `reviewer` | none | model for in-loop reviewers without a route, the `sessions compare` and `--parallel` judge, and `sessions review`; unset fields take `models.default` |
| `planner` | none | model for `agent6 plan` and plan resumes; unset fields take `models.default` |
| `<name>` | none | model for a session, reviewer, child or judge that names this role (`--model`, `review.reviewers[].model`, the `parallel` tool, `harness.parallel.judges`); `agent6 model <name> PROVIDER/MODEL` adds one; the name starts with an ASCII letter, then holds only ASCII letters, digits, `-` and `_`, and is not `all`; unset fields take `models.default` |

| Field | Default | Meaning |
|---|---|---|
| `model` | `""` | The `provider/model` route: a `[providers.<name>]` entry, a slash, then the model id as written; required in `models.default`, inherited by the other roles |
| `temperature` | none | Sampling temperature, `0.0` to `2.0`; unset sends none; refused at load on `chatgpt` and `claude_code`, and on `anthropic` when `effort` enables thinking |
| `effort` | `"auto"` | Reasoning effort; an unsupported explicit level refuses the call; `auto`: `low` on openai-compatible reasoning models, the model's own default elsewhere<ul><li><code>auto</code>: Use the backend&#x27;s level for the model</li><li><code>off</code>: Disable reasoning effort</li><li><code>low</code>: Use low reasoning effort</li><li><code>medium</code>: Use medium reasoning effort</li><li><code>high</code>: Use high reasoning effort</li><li><code>xhigh</code>: Use extra-high reasoning effort where supported</li><li><code>max</code>: Use maximum reasoning effort where supported</li></ul> |
| `verify` | `"never"` | When the harness runs the gate; the model can still call `run_verify_command`; if the last gate times out, agent6 records `unverified` for the uncovered final tree but can show `gate timed out`<ul><li><code>finish</code>: Verify uncovered final tree at finish</li><li><code>turn</code>: Also verify uncovered trees after editing turns</li><li><code>never</code>: Model calls only, plus scoped retries</li></ul> |
| `decompose` | `false` | Ask the model to plan subtasks before editing: `true` replaces `<dag-rules>` with `<decompose-first>` in the run prompt, with planning hints in the focus banner; `bench/coreagent` measured a gain on `mistral-small-3.2` |
| `task_checkoff` | `true` | Request and apply task completions and additions from summaries; `false`: off |
| `settled_notice_after_turns` | `0` | Idle turns after an edit or a passing verify before one reminder to finish per idle streak; `0`, the default: off |
| `stagnation_notice_after_s` | `0.0` | Seconds from the first turn after the start gate with no edit or verify before the model gets one notice against a recall spiral (few calls, long reasoning); `0`, the default: off; waits for the operator, a child or a background command do not count |
| `task_finish_retries` | `3` | Finish requests returned for open model-created tasks; `0`: off; operator-queued tasks keep their three returns |
| `task_stuck_notice_after_turns` | `0` | Turns between reminders to split or conclude the current task, up to three reminders per task; `0`, the default: off |

- The TUI offers `provider/model` completions and accepts unlisted routes.

## `[notify]` (optional)

The hook runs on the host with the notification's `AGENT6_*` variables, not your whole environment: [Notify hook environment](formats.md#notify-hook-environment).

| Field | Default | Meaning |
|---|---|---|
| `on_event` | `[]` | Command (argv, no shell) run on every notification; empty: no hook. |
| `pass_env` | `[]` | Environment variables the notify hook receives by name; provider API keys and AGENT6_WEB_SECRET are refused. |
| `terminal_events` | `false` | Send the foreground terminal's state changes and exit to on_event. |
| `timeout_s` | `30.0` | Seconds the hook may run before it is killed. |

- **herdr:** `notify.terminal_events = true` lets this hook report the foreground session and reopen it with `agent6 tui ID`.
  Save the script as an executable outside the workspace and set `on_event` to its absolute path.

```toml
[notify]
on_event = ["/home/me/.local/bin/agent6-pane"]
pass_env = ["HERDR_ENV", "HERDR_PANE_ID", "HERDR_BIN_PATH", "HERDR_SOCKET_PATH"]
terminal_events = true
timeout_s = 1
```

```sh
#!/bin/sh
[ "${HERDR_ENV-}" = 1 ] && [ -n "${HERDR_PANE_ID-}" ] &&
  [ -n "${HERDR_BIN_PATH-}" ] && [ -n "${HERDR_SOCKET_PATH-}" ] || exit 0
set -- "$HERDR_PANE_ID" --source agent6 --agent agent6
case $AGENT6_NOTIFY_EVENT in
  terminal.exit) set -- release-agent "$@" ;;
  terminal.working|terminal.blocked|terminal.idle)
    set -- report-agent "$@" --state "${AGENT6_NOTIFY_EVENT#terminal.}"
    id=${AGENT6_SESSION_ID-}
    case $id in
      '') set -- "$@" -- agent6 tui ;;
      *"'"*|*[[:cntrl:]]*) ;;
      *) set -- "$@" --agent-session-id "$id" -- agent6 tui "$id" ;;
    esac ;;
  *) exit 0 ;;
esac
"$HERDR_BIN_PATH" pane "$@" || :
```

- herdr 0.9.2 or later restores the session; add any required `--config FILE` before `tui` in the restore command.

## `[providers.<name>]`

[Providers](providers.md) covers connecting and each provider's setup.

| Field | Default | Meaning |
|---|---|---|
| `providers` | `{}` | provider endpoints by name (`[providers.<name>]`), referenced by `[models.*]` roles; names: one or more ASCII letters, digits, `-` or `_`; written by `agent6 connect` |
| `<name>.backend` | *(required)* | The wire dialect; `openai` (Chat Completions) also serves OpenRouter, Ollama, vLLM, LM Studio, llama.cpp and Gemini's OpenAI endpoint<ul><li><code>anthropic</code>: Use Anthropic Messages API</li><li><code>openai</code>: Use OpenAI Chat Completions API</li><li><code>chatgpt</code>: Use ChatGPT subscription API</li><li><code>responses</code>: Use OpenAI Responses API</li><li><code>claude_code</code>: Use installed signed-in Claude Code binary</li></ul> |
| `<name>.idle_compact_s` | per backend | Seconds after a worker request starts before agent6 compacts during the wait, or treats a resume as cold; `-1`: no limit; default `240` on `anthropic` and `responses`, `-1` on `openai` and `chatgpt` |
| `<name>.idle_compact_min_chars` | `240000` | Character floor for compaction during a wait, including system and tools; does not apply on resume |
| `<name>.deployment` | `"direct"` | Provider URL shape and placement of model name and API version; Azure supports only the OpenAI format<ul><li><code>direct</code>: Connect directly to provider</li><li><code>vertex</code>: Route through Google Vertex AI</li><li><code>azure</code>: Route through Microsoft Azure</li></ul> |
| `<name>.base_url` | by backend and deployment | The endpoint's address and path prefix, such as `https://api.anthropic.com/v1`; required for `deployment = "vertex"` or `"azure"` and for `backend = "responses"`; for a new entry, `agent6 connect` asks for it if the template's URL contains a placeholder |
| `<name>.auth_style` | by backend and deployment | Authentication header style; resolved per format and deployment when omitted; Anthropic uses x-api-key, compatible APIs use bearer, and Azure uses api-key<ul><li><code>x_api_key</code>: Send x-api-key authentication header</li><li><code>bearer</code>: Send Authorization Bearer header</li><li><code>api_key_header</code>: Send api-key authentication header</li><li><code>none</code>: Send no authentication header</li></ul> |
| `<name>.api_key_env` | none | The environment variable holding the API key, read before `secrets.toml`; unset: the key `agent6 connect` stored, or none for a local endpoint |
| `<name>.token_command` | `[]` | argv command printing a short-lived bearer token to stdout; re-run after `token_command_ttl_s` and once after a `401` or `403`; precedence over `api_key_env` |
| `<name>.token_command_ttl_s` | `300.0` | Seconds a `token_command` token is reused before the command runs again. |
| `<name>.extra_headers` | `{}` | Extra HTTP headers: a literal string rides every API request, and a template table renders from request facts; the config file is not `0600`, so no secrets |
| `<name>.extra_body` | `{}` | JSON fields merged last into each model request for this provider, a table key by key and any other value replacing agent6's; fields such as `temperature` and `reasoning.effort` override role settings; config load refuses keys agent6 controls |
| `<name>.extra_query` | `{}` | Extra URL query parameters on every request (Azure's `api-version`). |
| `<name>.oauth` | none | An OAuth issuer and public-client registration that `agent6 connect <name>` signs in at; needs `auth_style = "bearer"` and refuses `api_key_env` and `token_command` |
| `<name>.http_timeout_s` | `600.0` | Seconds one HTTP call may take to read or write; the connect phase is capped at 20s. |
| `<name>.stream_first_token_timeout_s` | `120.0` | Seconds a reply may stay silent before its first content block starts; past it, agent6 ends the attempt |
| `<name>.stream_idle_timeout_s` | `45.0` | Seconds a reply may stay silent between events once content has started; past it, agent6 ends the attempt |
| `<name>.stream_block_idle_timeout_s` | `300.0` | Seconds a reply may stay silent inside an open thinking or tool-call block; past it, agent6 ends the attempt |
| `<name>.web_search` | `false` | Offer the provider's hosted web search on the worker's run and ask turns; needs `chatgpt`, or `anthropic` or `responses` at the vendor's own address |
| `<name>.price_list_fallback` | per endpoint | Public model list in OpenRouter's format; supplies rates for models the provider's list does not price; supplies the context window for the context line and helper limit if neither the provider's list nor agent6's table gives one; empty: none; default: OpenRouter's list on direct Anthropic and OpenAI endpoints |
| `<name>.prompt_caching` | `true` | prompt caching for `backend = "anthropic"` only; system prompt, tools and growing conversation re-read at 0.1x the input price |
| `<name>.server_compaction` | by deployment and base_url | `true`: on a supported model, the endpoint clears old tool results and writes the summary; `false` or another model: agent6 compacts; default: `true` on a direct deployment without `base_url` |
| `<name>.service_tier` | per endpoint | Processing tier for Chat Completions and Responses; unset: `default` for direct calls to `api.openai.com`, no tier sent elsewhere<ul><li><code>default</code>: Use standard processing</li><li><code>priority</code>: Request priority processing</li><li><code>flex</code>: Request flex processing</li><li><code>auto</code>: Let the OpenAI project&#x27;s setting decide</li></ul> |
| `<name>.binary` | `"claude"` | executable for `backend = "claude_code"` only; a name on PATH or an absolute path |

- To compact before cache expiry, set `idle_compact_s` below the endpoint's cache lifetime in seconds.

### Provider templates

`agent6 connect <name>` copies the template's settings into `[providers.<name>]`.

| Name | Settings |
|---|---|
| `ant` | `backend = "anthropic"`, `auth_style = "bearer"`, `token_command = ["ant", "auth", "print-credentials", "--access-token"]` |
| `anthropic` | `backend = "anthropic"` |
| `bedrock-claude` | `backend = "anthropic"`, `base_url = "https://bedrock-runtime.{region}.amazonaws.com/anthropic/v1"`, `api_key_env = "AWS_BEARER_TOKEN_BEDROCK"` |
| `bedrock-openai` | `backend = "openai"`, `base_url = "https://bedrock-runtime.{region}.amazonaws.com/openai/v1"`, `api_key_env = "AWS_BEARER_TOKEN_BEDROCK"` |
| `chatgpt` | `backend = "chatgpt"` |
| `claude` | `backend = "claude_code"` |
| `ollama` | `backend = "openai"`, `base_url = "http://localhost:11434/v1"` |
| `openai` | `backend = "responses"`, `base_url = "https://api.openai.com/v1"` |
| `openrouter` | `backend = "openai"`, `base_url = "https://openrouter.ai/api/v1"` |

### Request headers

`[providers.<name>.extra_headers]` is the one place extra HTTP headers come from.

| Field | Default | Meaning |
|---|---|---|
| `template` | *(required)* | Header text with `{fact}` placeholders, `{{` and `}}` for literal braces; facts: `request_id` (fresh per HTTP attempt), `agent6_version`, and on a model call `model`, `conversation_id` (an opaque id per actor and provider or per review panel and reviewer, kept across a resume), `initiator` (`user` or `agent`), `is_first_turn`, `is_subagent`, `has_tool_results`, `has_images` |
| `targets` | `["inference"]` | Request classes the header reaches; OAuth and exchange targets require an `oauth` setting on the entry<ul><li><code>exchange</code>: Configured second token exchange</li><li><code>inference</code>: Model inference requests</li><li><code>models</code>: Model catalog listing requests</li><li><code>oauth</code>: Device, token and revocation requests</li><li><code>usage</code>: Subscription plan usage requests</li></ul> |
| `when` | none | a Boolean fact; the header is sent only while it is true (model calls only)<ul><li><code>has_images</code>: Request includes image content</li><li><code>has_tool_results</code>: Request includes tool results</li><li><code>is_first_turn</code>: Request starts the first turn</li><li><code>is_subagent</code>: Request comes from a subagent</li></ul> |

### Configured OAuth

For a custom `anthropic`, `openai` or `responses` endpoint without a sign-in or `token_command`, choose `oauth` at the credential prompt.

| Field | Default | Meaning |
|---|---|---|
| `issuer` | *(required)* | the issuer identifier (https, or http on a loopback literal for a local service); names the sign-in and binds the stored grant; never fetched (no discovery) |
| `client_id` | *(required)* | the public-client registration the operator made at the issuer |
| `scopes` | `[]` | the scopes requested, joined with spaces; none are implied |
| `authorization_endpoint` | none | enables authorization code with PKCE: the URL the browser opens |
| `device_authorization_endpoint` | none | enables the device grant (RFC 8628): the URL that mints the user code |
| `token_endpoint` | *(required)* | the URL for the code exchange, the device polling and the refresh |
| `revocation_endpoint` | none | the URL `agent6 connect <name> --logout` revokes the grant at, when set |
| `redirect_uri` | `"http://127.0.0.1:0/auth/callback"` | the loopback redirect the registration names; port 0 takes a free port before the authorization starts; `http://127.0.0.1` or `http://[::1]`, a path, no query |
| `authorization_params` | `{}` | static, non-secret authorization parameters (an audience, a prompt); never `client_id`, `state`, `redirect_uri`, `response_type`, `scope` or a PKCE parameter |
| `request_encoding` | `"form"` | how the device and token requests are encoded<ul><li><code>form</code>: Encode request as form data</li><li><code>json</code>: Encode request as JSON</li></ul> |
| `refresh_skew_s` | `60.0` | seconds before an expiry the grant is refreshed, capped at half the issued lifetime |
| `exchange` | none | one second exchange of the issuer's bearer for the model endpoint's token |
| `exchange.endpoint` | *(required)* | the exact URL the issuer's bearer is sent to for the model endpoint's token |
| `exchange.method` | `"POST"` | the request method; `GET` sends `parameters` as the query<ul><li><code>GET</code>: Send HTTP GET request</li><li><code>POST</code>: Send HTTP POST request</li></ul> |
| `exchange.request_encoding` | `"form"` | how a `POST` body is encoded<ul><li><code>form</code>: Encode request as form data</li><li><code>json</code>: Encode request as JSON</li></ul> |
| `exchange.parameters` | `{}` | static, non-secret request parameters (query for `GET`, body for `POST`) |
| `exchange.access_token_field` | `"access_token"` | the top-level JSON field holding the token the model endpoint takes |
| `exchange.expires_field` | `"expires_in"` | the top-level JSON field holding that token's expiry; required in the answer |
| `exchange.expires_format` | `"relative_seconds"` | whether `expires_field` is a lifetime in seconds or a Unix time<ul><li><code>relative_seconds</code>: Seconds until token expires</li><li><code>unix_seconds</code>: Absolute Unix expiry timestamp</li></ul> |

## `[review]`

A reviewer blocks when it reports a new grounded `block` finding.

| Field | Default | Meaning |
|---|---|---|
| `when` | `"never"` | When the in-loop panel reviews the run's diff so far and sends its findings to the model; only a `finish` panel can block the finish<ul><li><code>never</code>: Do not run in-loop review</li><li><code>verify_fail</code>: Review after each failed verification</li><li><code>finish</code>: Review when model requests finish</li><li><code>periodic</code>: Review every configured interval of turns</li></ul> |
| `interval_turns` | `10` | Turns between panels when `when = "periodic"`. |
| `block_on` | `"none"` | Rule for new grounded blocks at finish; quorum counts `review.min_blocking_models` distinct provider/model routes; open blocks prevent a merge unless this is `none`.<ul><li><code>none</code>: Keep block findings advisory at finish and merge</li><li><code>any</code>: One blocking reviewer rejects finish</li><li><code>model_quorum</code>: Require configured number of distinct blocking model routes</li><li><code>all</code>: Require every reviewer to block</li></ul> |
| `merge_repeats` | `false` | false (default): findings are shown as the reviewers gave them; true: one more model call groups repeated findings for that review, and each finding shows how many reviewers reported it |
| `min_blocking_models` | `2` | distinct provider/model routes required to block with `review.block_on = "model_quorum"`; two reviewers on one route counted once, even with different focus or effort |
| `max_rejections` | `4` | How many times a blocking panel may reject the run's end (`finish_session`, a silent finish or a plateau stop), counted across resumes; past that, every end stands |
| `min_remaining_budget_fraction` | `0.25` | remaining-budget fraction below which the panel is skipped and the finish accepted; `review.min_remaining_budget_fraction = 0.25`: no panel in the last quarter |
| `reviewers` | `[]` | The panel roster, in order: each entry is a table with `focus` and optional `model` and `effort`; empty: one `security` reviewer |
| `concurrency` | `1` | simultaneous reviewers, at most `harness.parallel.concurrency`; a longer roster starts in roster order; `review.concurrency = 1`: one after another |
| `max_turns` | `20` | Turns a reviewer may take, tool calls included; a tool call in the last turn is not run, and no verdict by then counts as an abstention |

| Field | Default | Meaning |
|---|---|---|
| `focus` | *(required)* | A short review stance. |
| `model` | none | A role's name or a provider/model route; inherits the reviewer role when unset. |
| `effort` | none | reasoning effort; when unset, the value of the role that `model` names, else the reviewer role's; `effort = "off"` an explicit override<ul><li><code>auto</code>: Use the backend&#x27;s level for the model</li><li><code>off</code>: Disable reasoning effort</li><li><code>low</code>: Use low reasoning effort</li><li><code>medium</code>: Use medium reasoning effort</li><li><code>high</code>: Use high reasoning effort</li><li><code>xhigh</code>: Use extra-high reasoning effort where supported</li><li><code>max</code>: Use maximum reasoning effort where supported</li></ul> |

## `[sandbox]`

For the controls each isolation level enforces, see [Sandbox](security.md#sandbox) and [Network](security.md#network).

| Field | Default | Meaning |
|---|---|---|
| `isolation` | `"auto"` | How jailed commands are confined; an explicit `full` or `partial` refuses a host that cannot provide it<ul><li><code>auto</code>: Strongest supported isolation, warning below full</li><li><code>full</code>: User and mount namespaces, seccomp and supported Landlock</li><li><code>partial</code>: Landlock and seccomp without namespaces</li><li><code>none</code>: Run commands without confinement</li><li><code>container</code>: Run commands inside the selected container</li></ul> |
| `network` | `"auto"` | The network jailed commands join; `session` and `listed` need `full` isolation and refuse otherwise<ul><li><code>auto</code>: Session under full isolation, otherwise host with warning</li><li><code>session</code>: Run-private network without outside access</li><li><code>listed</code>: Run-private network plus https to sandbox.hosts</li><li><code>host</code>: Use the machine network</li></ul> |
| `run_commands` | `"auto"` | Permission for `run_command`, `run_verify_command` and `run_metric_command`; in `ask` and `plan` modes `allow` and `auto` act as `ask`, unless `sandbox.protect_workspace` keeps the workspace read-only there<ul><li><code>auto</code>: Allow under full isolation without the host network, else ask</li><li><code>allow</code>: Allow command tools and verification</li><li><code>deny</code>: Withhold command tools and verification</li><li><code>ask</code>: Ask permission before each call</li></ul> |
| `hosts` | `[]` | Hosts `fetch` may read without asking and jailed commands may reach over https with `sandbox.network = "listed"`; `pypi.org`: one host; `.pypi.org`: also its subdomains; `*`: any public host |
| `hosts_unlisted` | `"ask"` | Access to hosts outside `sandbox.hosts` for `fetch` and jailed commands with `sandbox.network = "listed"`; `ask` needs an answer even in away mode `approve`; `deny` with an empty list hides `fetch`<ul><li><code>ask</code>: Ask the operator, who may answer for the session</li><li><code>deny</code>: Refuse without asking</li></ul> |
| `protect_git` | `"auto"` | Keep `.git` read-only to jailed commands, so none can plant a filter that agent6's own commit then runs on the host; `on` needs `full` isolation and refuses `git.control = "model"`<ul><li><code>auto</code>: Protect under full isolation unless git is model-owned</li><li><code>on</code>: Require read-only git directory bind-remount</li><li><code>off</code>: Leave git directory writable</li></ul> |
| `protect_workspace` | `"auto"` | Keep the workspace read-only to jailed commands in `ask` and `plan` modes, where `sandbox.run_commands` then applies as in `run` mode; a command that writes a cache or a build folder into the workspace fails; `auto` leaves it writable for an execution that has a worktree setup command to run; `on` needs `full` isolation<ul><li><code>auto</code>: Protect under full isolation</li><li><code>on</code>: Require a read-only workspace in ask and plan modes</li><li><code>off</code>: Leave the workspace writable; commands ask there</li></ul> |
| `home` | `"auto"` | HOME for jailed commands; `tmp` needs `full` isolation and `host` refuses under a jail; a `cache` home persists, so a file one run leaves there reaches later jailed runs in this repository<ul><li><code>auto</code>: Each level&#x27;s own: tmp, cache or host</li><li><code>tmp</code>: Private temporary home removed with the run</li><li><code>cache</code>: Persistent private home for this repository</li><li><code>host</code>: The operator&#x27;s own HOME, no isolation only</li></ul> |
| `memory_limit_mib` | `-1` | Per-process data-segment cap (`RLIMIT_DATA`) in MiB for Linux commands and their children, including in a container; going over it is an ordinary command error; local macOS commands require `-1` (no cap) |
| `pass_env` | `[]` | Environment variables sandboxed commands receive, by name, under `partial` and `full` `sandbox.isolation`; under `none` commands inherit agent6's environment; provider `api_key_env` names and `AGENT6_WEB_SECRET` are refused |
| `tool_paths` | `["/opt/pipx", "/usr/local", "~/.cargo/bin", "~/.local/bin", "~/.local/share/pipx", "~/.local/share/uv/python", "~/.local/share/uv/tools"]` | Folders whose programs jailed commands may read and run, read-only; the default is `/usr/local` and where uv, pipx and cargo put programs; an entry that does not exist is skipped; a link that leads out of these folders does not work in the jail; each must be absolute or start with `~`, with no `..` segment, or config load refuses |
| `extra_read_paths` | `[]` | Paths outside the repository that jailed commands and the file tools may read and run, at their real locations, such as toolchains and shared data; grant only what the build needs; each must be an absolute path with no `..` segment, or config load refuses |
| `extra_write_paths` | `[]` | Paths outside the repository that jailed commands and the file tools may read and write, at their real locations, such as build caches and sibling checkouts; grant only what the task writes; each must be an absolute path with no `..` segment, or config load refuses |
| `extra_device_paths` | `[]` | Device nodes under `/dev` that jailed commands may read and write directly, such as `/dev/nvidiactl`, `/dev/nvidia0` and `/dev/nvidia-uvm` for GPU compute; each must be a path under `/dev`, or config load refuses; each must exist as a character or block device, or the run refuses; `full` refuses `/dev/ptmx` and any path in `/dev/pts` or `/dev/shm`, where the jail has its own |
| `hide_paths` | `[]` | Paths the file tools refuse at every `sandbox.isolation`; for commands, `full` masks them and refuses a start where a command could move one, or change a link in its name, `partial` and `container` refuse a start that would expose one, and `none` leaves them unrestricted; an entry inside the repository also stays out of every tree agent6 commits or compares; each must be an absolute path with no `..` segment, or config load refuses |

- Cached `HOME`: `$XDG_CACHE_HOME/agent6/homes/<repo-id>`.
- In a private `HOME`, agent6 links `extra_read_paths` and `extra_write_paths` below your home at the same relative paths.

## `[skills]`

Operator-installed SKILL.md packs (the agentskills.io format, shared with Claude Code), under `$XDG_DATA_HOME/agent6/skills/<name>/`.

| Field | Default | Meaning |
|---|---|---|
| `enabled` | `true` | Master switch for skills: `false` means no skill index in the prompt, no `use_skill` tool, and no slash commands. |
| `extra_dirs` | `[]` | Additional directories scanned for skills, before the installed skills dir; a skill of the same name in an earlier dir wins; each is absolute or starts with `~`. |
| `state` | `{}` | per-skill state by name; layers merged key by key; written by `agent6 skills enable [--repo]` or `agent6 skills disable [--repo]`<ul><li><code>enabled</code>: Index skill and load on request</li><li><code>disabled</code>: Exclude skill from the run</li><li><code>always</code>: Include full skill in system prompt</li></ul> |

## `[telemetry]`

What `agent6 telemetry export` sends, and where ([Telemetry export](cli.md#telemetry-export)).

| Field | Default | Meaning |
|---|---|---|
| `traces` | `"none"` | Trace export destination.<ul><li><code>none</code>: Do not export traces</li><li><code>otlp</code>: Post traces to telemetry endpoint</li></ul> |
| `metrics` | `"none"` | Metrics export destination; prometheus writes `prometheus_file` for node_exporter's textfile collector.<ul><li><code>none</code>: Do not export metrics</li><li><code>otlp</code>: Post metrics to telemetry endpoint</li><li><code>prometheus</code>: Write textfile metrics</li></ul> |
| `logs` | `"none"` | Export destination for significant events as log records.<ul><li><code>none</code>: Do not export log records</li><li><code>otlp</code>: Post log records to telemetry endpoint</li></ul> |
| `endpoint` | `""` | The OTLP/HTTP base URL; `/v1/traces`, `/v1/metrics` and `/v1/logs` are appended; `https://`, or `http://` to a loopback host |
| `headers` | `[]` | Header names sent with every export; each value comes from `[telemetry.headers]` in `secrets.toml`, written by `agent6 config set --secret telemetry.headers.<name> <value>`. |
| `capture` | `"metadata"` | Export detail; content excerpts cover the task, steers, tool arguments, gate command, reviewer actor, model errors, finding titles and degradation details.<ul><li><code>metadata</code>: Export outcomes, counts, timings and identifiers</li><li><code>content</code>: Also export capped content excerpts</li></ul> |
| `prometheus_file` | `""` | The absolute path `metrics = "prometheus"` writes atomically, in a directory node_exporter's textfile collector reads. |

```toml
[telemetry]
traces = "otlp"
metrics = "prometheus"
logs = "otlp"
endpoint = "https://collector.example:4318"
headers = ["Authorization"]
prometheus_file = "/var/lib/node_exporter/textfile/agent6.prom"
```

```sh
agent6 config set --secret telemetry.headers.Authorization 'Bearer <token>'
```

## `[web]`

Bind and optional metrics route for `agent6 web` ([the web UI](web.md)).

| Field | Default | Meaning |
|---|---|---|
| `host` | `"127.0.0.1"` | Address `agent6 web` binds; a non-loopback address also needs `allow_non_loopback = true`. |
| `port` | `7658` | Port `agent6 web` listens on. |
| `allow_non_loopback` | `false` | Allow `host` to be a non-loopback address, so a typo can never silently expose the write surface (approvals, steers, config writes) beyond this machine. |
| `metrics_route` | `false` | Serve `/metrics` on the web listener; scrapes require the web secret as `Authorization: Bearer <secret>`, never a cookie or browser sign-in token. |

- For `/metrics`, set Prometheus `authorization.credentials` to the web secret.

## Environment variables

| Variable | Effect |
|---|---|
| `XDG_CONFIG_HOME`, `XDG_STATE_HOME`, `XDG_CACHE_HOME`, `XDG_DATA_HOME` | The XDG base directories; agent6 lives in an `agent6/` dir under each (config and secrets; per-repo state; the cache; installed skills and machines). |
| `AGENT6_DETACHED_AWAY` | approval and question handling without a terminal or editor; `AGENT6_DETACHED_AWAY=wait`: both parked for a front-end; `AGENT6_DETACHED_AWAY=deny`: approval refused; `AGENT6_DETACHED_AWAY=approve`: the `command` and `mcp.<server>` scopes that hold no answer granted, a fetch outside `sandbox.hosts` still waits for an answer; `deny`: a waiting question is unanswered at once, counted by `sessions show`; `wait`, `approve` or unset: a waiting question waits for a front-end; a queued question (`ask_user` with `wait` false) queues in every mode; hub and machine spawns: `AGENT6_DETACHED_AWAY=wait`; `--parallel` children: parent's marker, otherwise wait with a terminal to attach from, deny without one |
| `AGENT6_AUTO_APPROVE` | `1` grants every command approval to a machine's agent states, as `--auto-approve` does (a configured `deny` stays deny). |
| `AGENT6_NO_COMMANDS` | `1` withholds every command tool from a machine's agent states, as `--no-commands` does. |
| `AGENT6_JAIL_BIN` | Override the [launcher path](installation.md#from-source): native supervisor for local macOS runs, Linux jail on Linux, static Linux launcher for a container. |
| `AGENT6_DISABLE_SANDBOX` | `1` forces `sandbox.isolation = "none"` for one invocation (same as `--disable-sandbox`). |
| `AGENT6_ALLOW_ROOT` | `1` permits running as root (same as `--allow-root`). |
| `AGENT6_ALLOW_WORKSPACE_INSTALL` | `1` permits a run from an agent6 installed inside its workspace (same as `--allow-workspace-install`). |
| `AGENT6_WEB_SECRET` | browser sign-in secret for `agent6 web`; at least 12 characters after lowercasing and joining words with single hyphens; overridden by `--secret`; unset: fresh secret generated and printed per launch |

The bench and development switches are listed in [architecture.md](architecture.md#bench-and-development-switches).

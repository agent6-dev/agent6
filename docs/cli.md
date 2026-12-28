# Command line

`agent6 --help` lists every command, and `agent6 <command> --help` its flags.
To connect a provider and start your first run, see [Usage](usage.md).

## Run options

`agent6 run` streams in your terminal.
Budget and sandbox flags last one command.
A session keeps its model, effort and preset (initially from config) until you change them.
A parked session keeps the work you give it.

| Flag | Effect |
|---|---|
| `--tui` | Open the [terminal UI](terminal.md). |
| `-i` | Prompt after each automatic commit (Enter continues). |
| `--disable-sandbox` | Run unconfined on the host, only for a disposable or already isolated machine. |
| `--auto-approve` | [Approve commands and configured MCP calls](security.md#approvals) without overriding `sandbox.run_commands = "deny"`. |
| `--no-commands` | Set `sandbox.run_commands = "deny"`, including verification and background commands. |
| `--preset NAME` | Choose a [preset](config.md#presets) (`none` for no preset). |
| `--model SELECTOR` | Use a role by name, or `provider/model` with the worker's settings (the planner's for plans). |
| `--effort LEVEL` | Set `auto`, `off`, `low`, `medium`, `high`, `xhigh` or `max` until another `--effort` or `--model`. |
| `--parallel SPEC` | Start [isolated attempts](usage.md#worktrees-and-parallel-attempts) at one task ([syntax](#parallel-spec)). |
| `--worktree` | From the repository root, start at HEAD in a [worktree](usage.md#worktrees-and-parallel-attempts) under `git.worktree.base_dir`. |
| `--git-init` | In `run` or `plan` outside a git repository, run `git init` and commit the folder's files first, as [`git.auto_init`](config.md#git) does at every start. |
| `--metric SPEC` | [Score the run](#metric-spec). |
| `--standing GOAL` | Return to the goal when the queue drains until you retire it or a [limit](config.md#harness) ends the run. |
| `--pin TEXT` | Repeat the instruction after each compaction. |
| `--from ID` | Start from a session's task, outcome, diff and plan (`seeded from` in `sessions show`), or execute a plan by ID alone. |
| `--skill NAME` | Include the skill in the prompt. |
| `--image PATH` | Attach a [local image](usage.md#files-and-images-in-a-message) in `run` or `plan`. |
| `--session-id ID` | Name the session in `run`, `plan run` or `ask`. |

### Parallel spec

`run --parallel SPEC TASK` and `/parallel [SPEC --] TASK` take a comma-separated list of positive counts or `[EFFORT:]SELECTOR` entries.
`--max-usd` caps children and judges together.
`--auto-approve` applies to every child.

| Entry | Attempt settings |
|---|---|
| Count | Repeat the session's own model. |
| Exact role name (`default`, `worker`, `planner`, `reviewer`, `helper` or [your own](config.md#modelsrole)) | That role's model, effort, temperature and other settings |
| `provider/model` (even `provider/reviewer`) | That model with the worker's other settings |
| `EFFORT:` before either selector, never a count | Replace only that attempt's effort. |

When another role drives the session, `worker` means that role.
Claude Code refuses `off`, and Anthropic models with thinking budgets refuse `xhigh` and `max`.
In `/parallel`, separate the spec from the task with a whitespace-delimited `--`.
For a task starting with a number, use `/parallel 1 -- 2 fix it`, not `/parallel 2 fix it`.

```text
/parallel src/x.py: add a test
/parallel 2 -- fix the parser
/parallel worker,reviewer -- compare the designs
/parallel low:worker,max:p/org/m:free@high -- fix the parser
/parallel 2 -- task A /parallel 3 -- task B
```

### Metric spec

`--metric SPEC` and `/metric SPEC` take `maximize|minimize ["capture pattern"] [target NUMBER] -- command`.
Quote the whole spec as one argument:

```sh
agent6 run --metric "maximize 'score: ([0-9.]+)' target 8 -- python3 bench.py" "Improve the score"
```

| [Metric](usage.md#measure-a-run) | Rule |
|---|---|
| Score | In stdout followed by stderr, take the first capture group or, without a pattern, the last number. |
| Finish | With over a quarter of the budget left, the metric can refuse a finish up to three times. |
| Plateau | A tie with the previous best after at least five parsed readings |
| Best reaches target | A finish or plateau can end the run at any budget. |
| `/metric` | Show the current setting. |
| `/metric SPEC` | Replace it at the next turn boundary and start a new trend. |
| `/metric off` | Retire it. |

## Ask options

```sh
agent6 ask --image shot.png "Why is this button cut off?"
```

- `--image PATH` attaches a local image, with or without a question ([message limits](usage.md#files-and-images-in-a-message)).
- `--file PATH` includes UTF-8 text or reports why it cannot (`--image` for images).

Repeat either flag for more files.

## Foreground runs

| At a terminal | Effect |
|---|---|
| Ctrl-C during a step | Pause during a command that can move to the background, otherwise after the step. |
| Ctrl-C at an approval, question or pause prompt | Stop the run. |
| Tab in the pause menu | Complete [slash commands](slash-commands.md). |
| [`/background`](slash-commands.md) | Hand the running command back now when `harness.command_checkin_s` is positive. |
| `/detach` | Continue in the background after this turn (`agent6 attach` reattaches). |
| Ctrl-Z | Print the run's state without suspending it. |
| `/exit`, `/stop` | Leave the run resumable. |
| `/stop` or `abort` at the pause menu | Stop now. |

<video controls muted loop playsinline preload="metadata" class="no-lightbox">
  <source src="/screenshots/out/temps-demo.webm" type="video/webm">
</video>

## Follow and steer a run

```sh
agent6 attach                 # follow live, --raw for events, --tui full screen, --json one snapshot
agent6 steer ID "focus on X"  # queue an instruction, --now: interrupt the model call or, if harness.command_checkin_s > 0, background run_command
agent6 steer ID /compact      # restart with a summary
agent6 steer ID /clear        # restart without one before the next call
agent6 stop ID                # stop now, signal only a dedicated worker (--all for every live session of this repository)
agent6 stop ID --after-turn   # stop at the turn boundary
agent6 ps                     # live sessions across repositories, --children, --json
```

- Use a session ID or unique prefix.
  Without one, `attach` takes the newest session and `stop` the newest live parent or standalone session.
- `attach` and foreground `run` ring the bell and notify the desktop (`notify-send` if present) when a run waits for an answer or ends.
- See [when instructions arrive and which runs stop](usage.md#follow-and-steer-a-run).

### Answer questions and approvals

| Command | Effect |
|---|---|
| `agent6 answer` | List the repository's open approvals and [question sets](usage.md#answer-questions-and-approvals) (on a terminal, pick a set to answer in order). |
| `agent6 answer ID` | List pending questions and the open approval with options. |
| `agent6 answer ID OPTION` | Answer the approval: `yes`, `no`, or when offered, `session`, `session-deny`, `deny-unlisted`. |
| `agent6 answer ID "allow all"` | Allow the offered scope for this session. |
| `agent6 answer ID --approval AID OPTION` | Answer only if AID is still open. |
| `agent6 answer ID --question QID TEXT...` | Send one answer per question, replacing any draft. |

## Inspect and merge a session

```sh
agent6 sessions show          # status, turn, elapsed time, usage, gate and location of changes
agent6 sessions diff          # git diff, --stat, --path P
agent6 sessions commits       # per-turn commits
agent6 sessions merge         # into the starting branch, --method, --into BRANCH
agent6 resume ID --merge main # merge main into the run first, leaving conflicts for it to resolve
agent6 sessions transcript    # conversation, --no-thinking, --seq N, --tools calls|none
agent6 sessions graph         # task graph with IDs for /retire
agent6 sessions compare A B   # rank runs with harness.parallel.judges, --rejudge
agent6 sessions compare ID    # a parallel group's saved verdict
agent6 sessions dir ID        # session directory, omit ID for repository history
agent6 history search TEXT    # conversations and session records, --regex
```

- `sessions merge` warns if the gate did not certify the work.
  In an empty repository it creates the current branch's first commit and refuses `--method merge`.
- [`git.merge_method = "tasks"`](config.md#git) combines each subtask's consecutive checkpoints into one commit.
  Other checkpoints follow [`git.commit.squash_message`](config.md#gitcommit) (one commit without subtasks).
  After a merge, the first `resume --steer` that contributes to an `agent6` squash sets its title, with later instructions in the body.
- `sessions list`, `sessions show` and rankings show whole-session usage in dollars, plan points or both (`1pt + $0.03`).
- `history search` excludes the system prompt, skill index and tool declarations.
- [Formats](formats.md#cli-json) lists `--json` fields and clipping rules for `sessions show`, `sessions list` and `attach`.

### Review findings

```sh
agent6 sessions findings ID                    # open findings and review version
agent6 sessions findings ID --all --json       # include resolved findings and action history
agent6 steer ID --finding FINDING_ID           # ask a live worker to fix one
agent6 steer ID --finding FINDING_ID --resume  # resume a stopped run to fix it
agent6 steer ID --finding A --finding B        # two findings in one steer
agent6 steer ID --all-findings                 # all open findings without a queued fix
agent6 sessions resolve ID FINDING_ID --as fixed --reason "Reproduced and corrected"
agent6 sessions reopen ID FINDING_ID --reason "Still reproducible"
agent6 sessions receipt ID [--json]            # recorded evidence
agent6 sessions review ID                      # read-only review of a finished run's record
```

- `--as` takes a [disposition](usage.md#review-and-findings) (`duplicate` requires `--duplicate-of FINDING_ID`).
- Fix, resolve and reopen print the request ID and resulting review version.
  Retry with `--request-id ID` to avoid sending the action twice.
  On `resolve` and `reopen`, `--expected-version N` refuses a stale view.
- `sessions review` saves under `<state-dir>/reviews/` and prints the path on stderr.

## Clean up sessions

```sh
agent6 sessions prune          # delete merged agent6/* branches and worktrees, report the rest
agent6 sessions prune --history --older-than 30  # prune history instead, for sessions ended over 30 days ago
agent6 sessions remove ID      # delete one session, --yes skips confirmation
agent6 sessions remove --asks --yes  # clear saved asks
```

- `prune` keeps worktrees with uncommitted work, commits or stashes missing from the repository, or a dependent child clone.
- `--history` deletes transcripts, checkpoints, objects and saved outputs, leaving the manifest, logs, receipt, recovery state and graph store.
- `remove` also deletes review snapshot refs and child and reviewer records.
  It asks for confirmation on a controlling terminal or requires an ID or `--yes` without one.
- Session history has no automatic expiry.

## Run a command in the sandbox

```sh
agent6 exec ID -- pwd    # inside the run's jail and network, on your terminal or pipe
agent6 exec --new        # a shell in a fresh sandbox, or append -- COMMAND
agent6 forward ID 8000   # reach a port in the run's network, --local-port N
agent6 sessions show ID  # what the run serves and how to open it
```

`exec ID` runs in the run's workspace, so the run's next commit can include files your command writes.
The TUI dashboard and web run header also show what the run serves.

### Go build cache

To reuse this repository's compiled packages across runs outside container isolation:

```sh
agent6 config set --repo sandbox.home cache
agent6 exec --new -- go test ./...
```

## Config commands

| Command | Effect |
|---|---|
| `agent6 check [section]` | Check sandbox (isolation, host program paths, boundaries, probes), config (provider keys), MCP or verify. |
| `agent6 init [--yes] [--ecosystem E]` | Set up repository config, verification and `AGENTS.md`, asking before each step unless `--yes`. |
| `agent6 connect --repo` | Save the provider in repository config and keep credentials global. |
| `agent6 model ROLE PROVIDER/MODEL [--effort LEVEL]` | Set a role's model (`all` for all five built-in roles). |
| `agent6 model ROLE PROVIDER` | Choose a known model on a terminal or list models without one. |
| `agent6 config show [--descriptions]` | Print effective values and their layers, optionally with meanings. |
| `agent6 config show KEY...` | Show named keys or sections with meanings and command sources like `uses: ["make", "check"] from packages/api/AGENTS.md`. |
| `agent6 config get KEY` | Print the effective value and its layer, masking sensitive values. |
| <code>agent6 config set&#124;unset&#124;add&#124;remove KEY [VALUE]</code> | Change one setting. |
| `agent6 config fill [--force]` | Write defaults and global settings to the global config (`--force` replaces it). |
| `agent6 config fix` | Name and drop removable errors (unknown keys, stale values) from global and repo configs and presets, even under overrides. |

- `model` assignments and `set`, `unset`, `add` and `remove` write global config unless you pass `--repo`.
- agent6 validates edits before writing and leaves the file untouched on refusal, but `fix` keeps its removals when other errors remain (exit 2).
- `fix` reports entries that need manual repair, including provider settings and known keys with lists of two or more items.
- `--machine-file FILE` on `config show`, `get`, `set`, `unset`, `add`, `remove` or `fix` targets the [machine overlay](state-machines.md#machine-config-overlay-config) under the same restrictions as hand edits.

Quote key components outside `[A-Za-z0-9_-]+` and keep the quotes inside the shell argument.
Set fields that must change together as one inline table:

```sh
agent6 config get 'providers.demo.extra_body."a.b"'
agent6 config set compaction '{ drop_at_chars = 200000, summarize_at_chars = 400000 }'
```

## Machine commands

Use a listed name or a path (contains `/` or `.`) for `FILE`.
If two files declare the same name, agent6 names both and refuses to choose.
Run instance commands in the starting repository.

| Command | Effect |
| --- | --- |
| `agent6 machine`, `agent6 machine list` | Show instance status and state, then [validate](state-machines.md#the-format) repository and [installed machines](state-machines.md#installed-machines) without instances. |
| `agent6 machine create TASK` | [Draft a machine file](state-machines.md#machine-create), scripts and mock tests for review. |
| `agent6 machine check FILE` | [Validate the bundle](state-machines.md#bundle-validation) without running the machine. |
| `agent6 machine test FILE [--blackboard FIXTURE.toml]` | Run validation, offline mock tests under full isolation and a transition simulation. |
| <code>agent6 machine graph FILE [--format mermaid&#124;dot]</code> | Render Mermaid `stateDiagram-v2` (default) or Graphviz DOT for `dot -Tsvg`, `dot -Tpng` or `xdot`. |
| `agent6 machine run FILE` | Lock the instance and start or resume it ([timer and restart options](#a-machine-on-a-timer)). |
| `agent6 machine status ID` | Read the current state, blackboard, spend and next wake. |
| `agent6 attach ID` | Watch transitions and live reasoning (Ctrl-C to leave, `--tui` to [steer](terminal.md#watching-a-state-machine)). |
| <code>agent6 machine poke ID [--data JSON&#124;--message TEXT]</code> | Wake a [waiting instance](state-machines.md#wait) with optional JSON or text. |
| `agent6 machine stop ID` | Park the machine after its current state, or at once in a sleeping `wait`, until the next `machine run`. |
| `agent6 machine replay ID` | Reproduce the recorded path offline. |
| `agent6 machine install SOURCE [--force]` | Copy a bundle, folder or Git repository without running it (`--force` replaces). |
| `agent6 machine update [NAME]` | Fetch from recorded origins (`updated`, `unchanged` or `skipped` per machine). |
| `agent6 machine remove NAME` | Delete the installation, keeping instances' recorded bundles. |

Outside `wait`, `machine run` resumes both `stopped` (worker exited) and `dead` (worker died or host crashed) instances.

## Other commands

| Command | Effect |
|---|---|
| <code>agent6 prompt show [--mode run&#124;plan&#124;ask&#124;read_only] [--json]</code> | Preview the system prompt, built-in tools and first message with a task placeholder, without MCP tools. |
| <code>agent6 memory add&#124;list&#124;show&#124;remove</code> | [Repository memory](security.md#file-access), indexed by each fact's first nonempty line |
| `agent6 memory list --json`, `agent6 memory show NAME --json` | All facts as an array or one fact's object |
| <code>agent6 skills install&#124;update&#124;list</code> | Skills from a repository, directory or `SKILL.md` URL |
| `agent6 skills enable NAME [--always]` | Let the model use a skill or always include it (`disable`, `remove`). |
| <code>agent6 mcp add NAME [--url URL &#124; -- COMMAND...]</code> | Add an [MCP server](mcp.md) (`--pass-env VAR` for a local server, also `list`, `remove`, `serve`). |
| <code>agent6 connect mcp.NAME [--flow auto&#124;browser&#124;paste]</code> | [Sign in](mcp.md#sign-in-to-a-server) (`--status`, `--logout`, `--no-verify`). |
| `agent6 pack [--repo-config]`, `agent6 unpack [--yes]` | [Transfer workspace state](usage.md#carry-your-state-with-the-workspace). |
| `agent6 system apparmor install` | Install the profile `full` needs on some hosts (`status`, `remove`). |
| <code>agent6 completions [bash&#124;zsh&#124;fish&#124;xonsh] [--print]</code> | [Shell completion](installation.md#shell-completion) |

## Scheduled runs

Use cron or a systemd user timer to start agent6 without a terminal or login shell.

- **PATH**: use the full path from `command -v agent6`.
  Jailed commands search the inherited PATH, then tool folders including `/usr/local/bin` and `~/.local/bin`.
- **Repository**: switch from your home directory with `WorkingDirectory=` or `cd`.
- **Credentials**: use `agent6 connect` or a file of `NAME=value` lines with `EnvironmentFile=` instead of a shell profile.

### A machine on a timer

`agent6 machine run FILE --exit-on-wait` prints the wake time at the next [`wait`](state-machines.md#wait) and exits 0.
The next start resumes the machine unless it comes early and exits 0 immediately.

`~/.config/systemd/user/agent6-triage.service`:

```ini
[Service]
Type=oneshot
WorkingDirectory=/home/you/project
ExecStart=/home/you/.local/bin/agent6 machine run triage.asm.toml --exit-on-wait
```

`~/.config/systemd/user/agent6-triage.timer`:

```ini
[Timer]
OnCalendar=hourly

[Install]
WantedBy=timers.target
```

```sh
systemctl --user enable --now agent6-triage.timer   # start the timer and keep it enabled
systemctl --user list-timers                        # the next and the last start
journalctl --user -u agent6-triage.service          # each start's output, and a failed start's exit code
```

To keep the user timer running after logout, check that `loginctl show-user "$USER" --property=Linger` reads `Linger=yes`.

Or in crontab, logging to a file:

```text
0 * * * * cd /home/you/project && /home/you/.local/bin/agent6 machine run triage.asm.toml --exit-on-wait >> /home/you/agent6-triage.log 2>&1
```

- After a terminal state, another start exits 2.
- `--restart` [archives the stopped instance](architecture.md#machines) and starts at the initial state.
  Omit it to continue a waiting machine.
- A [session approval](state-machines.md#agent) for commands in run-mode agent states survives `--exit-on-wait`.
  Use `--auto-approve` for one invocation or `sandbox.run_commands = "allow"` for every start.

### A run on a timer

- Without an [away mode](config.md#environment-variables), a run that needs command approval refuses to start (exit 2).
- `--auto-approve` or `agent6 config set --repo sandbox.run_commands allow` permits commands that would ask.
- `--worktree` gives each start a [separate checkout](usage.md#worktrees-and-parallel-attempts).
  Without it, `git.dirty_tree = "ask"` refuses visible uncommitted changes to tracked files (exit 2) when nobody can answer.

For a daily run at 03:00, change three lines in the service and timer:

```ini
[Service]
Environment=AGENT6_DETACHED_AWAY=deny
ExecStart=/home/you/.local/bin/agent6 run --worktree --auto-approve "your task here"

[Timer]
OnCalendar=*-*-* 03:00:00
```

The crontab line:

```text
0 3 * * * cd /home/you/project && AGENT6_DETACHED_AWAY=deny /home/you/.local/bin/agent6 run --worktree --auto-approve "your task here" >> /home/you/agent6-run.log 2>&1
```

## Unattended chains

| [`AGENT6_DETACHED_AWAY`](config.md#environment-variables) | Approvals and questions |
|---|---|
| `deny` | Refuse approval and return waiting questions unanswered. |
| `approve` | Grant unanswered `command` and `mcp.<server>` scopes, preserving "deny all". |
| Any mode except `deny` | A headless run waits on `ask_user(wait=true)`. |

Even with `approve`, a fetch or command outside `sandbox.hosts` waits under `sandbox.hosts_unlisted = "ask"`.
See [session snapshots](formats.md#session-snapshots) for `attach --json`.

## Commands inside a dev container

Set `sandbox.isolation = "container"` for setup, verification and model commands.
Start the container with VS Code, your CLI or [`container.start`](config.md#container).
agent6 finds the running Docker or Podman container by workspace labels without Node or the devcontainers CLI.
Use `container.workspace` for another internal path and `container.runtime` for another runtime command:

```toml
[sandbox]
isolation = "container"

[container]
runtime = ["sudo", "-n", "docker"]
```

To skip discovery, set `container.exec` to a prefix such as one of these:

- `["docker", "exec", "-i", "--user", "vscode", "agent6-dev"]`
- `["sudo", "-n", "docker", "exec", "-i", "agent6-dev"]`
- `["devcontainer", "exec", "--workspace-folder", "DIR"]`

The launcher needs stdin without a tty, so agent6 refuses `-t`.

| Under container isolation | Restriction |
|---|---|
| Fork or `--worktree` | `git.worktree.kind = "linked"` requires matching host and container paths, unlike the default clone. |
| `agent6 exec` | Use the runtime's own exec instead. |
| `agent6 mcp serve`, `agent6 machine run`, `agent6 machine create` | [Install agent6 inside](#agent6-inside-the-container) instead. |
| Spawned MCP server | Requires `unconfined = true`. |

### OpenSandbox with Podman

Mount a disposable host checkout read-write at `/work` when provisioning the OpenSandbox sandbox.
On the host, find its running container with `podman ps` and replace `sandbox-<id>` with its name:

```toml
[sandbox]
isolation = "container"

[container]
exec = ["podman", "exec", "-i", "sandbox-<id>"]
workspace = "/work"
```

Run agent6 from that checkout with this config and a [static launcher](#static-launcher).
OpenSandbox confines commands and sets their network policy.
agent6 keeps file tools, credentials and session records on the host.

### Static launcher

[Choose or build a launcher](installation.md#static-launcher) for the container's architecture.
After `uname -m` in the container, agent6 selects `AGENT6_JAIL_BIN` if set, otherwise the bundled `agent6-jail-<arch>` or, failing that, `agent6-jail`.
See the [installation trust boundary](security.md#containers).

### agent6 inside the container

[Install as on Linux](installation.md) for spawned MCP servers, `mcp serve`, `machine run` or `machine create`.
`uv tool install --python 3.13 agent6` fetches Python 3.13 if missing.

- Use the container's config, sessions and credentials.
  Supply an API key with `agent6 connect` inside or the `api_key_env` variable (`podman exec -e NAME=value`).
- To keep state across rebuilds, mount a volume at the [state directory](architecture.md#session-state-on-disk) or set `XDG_STATE_HOME` to a volume's mount point.
- Run `agent6 check sandbox` inside to see the isolation level and [what blocks `full`](security.md#known-limitations).

Start the MCP server in the container's workspace:

```sh
podman exec -i -w /workspaces/proj CONTAINER agent6 mcp serve
```

`sandbox.run_commands = "allow"` in the container's config publishes its command tools ([Serve agent6 over MCP](mcp.md#serve-agent6-over-mcp)).
A machine starts the same way: `podman exec -w /workspaces/proj <container> agent6 machine run <name>`.
`docker exec` takes the same `-i`, `-w` and `-e` flags.

## Telemetry export

```sh
agent6 config show telemetry         # settings and origins
agent6 telemetry export              # this repository's session and machine journals, once
agent6 telemetry export ID --follow  # one session as its journal grows
```

`--follow` posts every five seconds while events arrive and again on Ctrl-C.
The exporter sends a live run's unfinished work as the run completes it.

| [Export](config.md#telemetry) | Meaning |
|---|---|
| Spans | Executions, turns, model and tool calls, background commands, verification, review panels, operator waits and completed machine states |
| Cumulative metrics | Tokens, cost, plan points, tool calls, verification outcomes and durations, findings, approvals and waits |
| Logs | Significant events |
| `agent6_cost_usd_total` | Reported or estimated cost of each session's own calls, counting children through their own journals |
| `agent6_cost_partial` | 1 if a session's latest budget reading or machine attempt's booked spend includes unpriced work, making the sum a lower bound |
| `agent6_plan_observed_points_total` | Movement of the account's whole plan window observed by the run, not the run's bill |

See also [`/metrics`](config.md#web).

## Exit codes and end reasons

| Code | Meaning for `run`, `ask` and `resume` |
|---|---|
| `0` | Green gate, no gate, or unverified (including timeout) with `verify = "never"`, also undo or successful detach |
| `1` | Unfinished (out of turns, stuck, provider error or crash) |
| `2` | Bad flag or config, refusal to start or unavailable sandbox |
| `3` | Budget exhausted, including when it stops every `--parallel` child |
| `4` | Red gate, unverified (including timeout) with `verify = "finish"` or `"turn"`, or no child passed |
| `5` | Finished without a commit but left edits under `git.control = "agent6"` with `git.commit_per_turn = true` |
| `130` | Interrupt, operator stop (including pause-menu abort or exit), SIGTERM to `run`, `ask` or `plan`, or refused background resume |
| `141` | Closed output pipe (<code>agent6 ... &#124; head</code>) |

Read `stop_reason` in `agent6 sessions show --json` or `agent6 sessions list --json`.

| End reason | Headline | Exit code |
|---|---|---|
| `finish_session` | `passed`, `finished`, `finished · gate red`, `finished · gate timed out`, `finished · unverified` | `0` (gate green, no gate, gate timed out with `never`, unverified with `never`), `4` (gate red, gate timed out with `finish` or `turn`, unverified with `finish` or `turn`) |
| `finish_planning` | `planned` | `0` |
| `answered` | `answered` | `0` |
| `silent_finish` | `finished · no finish call`, `finished · gate red`, `finished · gate timed out`, `finished · unverified` | `0` (gate green, no gate, gate timed out with `never`, unverified with `never`), `4` (gate red, gate timed out with `finish` or `turn`, unverified with `finish` or `turn`) |
| `went_quiet` | `failed · went quiet` | `1` |
| `reply_cut` | `failed · reply cut` | `1` |
| `budget_exhausted` | `stopped · budget exhausted` | `3` |
| `provider_error` | `failed · provider error` | `1` |
| `metric_plateau` | `finished · metric plateau`, `finished · gate red`, `finished · gate timed out`, `finished · unverified` | `0` (gate green, no gate, gate timed out with `never`, unverified with `never`), `4` (gate red, gate timed out with `finish` or `turn`, unverified with `finish` or `turn`) |
| `no_progress` | `failed · no progress` | `1` |
| `tool_error_stuck` | `failed · tool error stuck` | `1` |
| `verify_command_unexecutable` | `failed · verify command unexecutable` | `1` |
| `setup_command_failed` | `failed · setup command failed` | `1` |
| `sandbox_unavailable` | `failed · sandbox unavailable` | `2` |
| `loop_guard_killed` | `failed · loop guard killed` | `1` |
| `interactive_stop` | `stopped` | `130` |
| `interrupted` | `stopped` | `130`, `141` (closed output pipe) |
| `crashed` | `failed · crashed` | `1` |
| `steer_abort` | `stopped` | `130` |
| `steer_exit` | `stopped` | `130` |
| `undone` | `undone` | `0` |
| `detached` | none: no end is recorded, `stopped` (background resume refused) | `0`, `130` (background resume refused) |
| `plan_unreadable` | `failed · plan unreadable` | `1` |
| `max_turns` | `stopped · max turns` | `1` |
| `gate_stale` | `finished · gate stale` | `4` (gate red, gate timed out with `finish` or `turn`, unverified with `finish` or `turn`), `0` (gate timed out with `never`, unverified with `never`) |
| `gate_red_at_base` | `finished · gate red at base`, `finished · gate timed out` | `4` (gate red, gate timed out with `finish` or `turn`, unverified with `finish` or `turn`), `0` (gate timed out with `never`, unverified with `never`) |
| `children_ranked` | `finished · children ranked`, `finished · gate red`, `finished · gate timed out`, `finished · unverified` | `0` (gate green, no gate, unverified with `never`), `4` (gate red, gate timed out with `finish` or `turn`, unverified with `finish` or `turn`) |
| `no_child_result` | `failed · no child result` | `1` |
| `no_child_passed` | `failed · no child passed` | `4` |

- `passed` means the gate passed, not that the task succeeded.
- `silent_finish`: the model stopped calling tools without `finish_session` and agent6 took its last answer.
- `metric_plateau`: a [plateau](#metric-spec) ended the run.

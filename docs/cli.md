# Command line

`agent6 --help` lists every command, and `agent6 <command> --help` its flags.
To connect a provider and start your first run, see [Usage](usage.md).

## Run options

`agent6 run` streams in your terminal; `--tui` opens the full-screen view ([terminal UI](terminal.md)) and `-i` pauses for input after each automatic commit.

- `--disable-sandbox`: run commands on the host without filesystem, syscall or namespace confinement; use only on a disposable or already-isolated machine.
- `--auto-approve`: approve every sandboxed command and MCP tool call; `sandbox.run_commands = "deny"` still refuses commands.
- `--no-commands`: set `sandbox.run_commands` to `deny`, with no `run_command`, verify gate or background commands.
- `--preset <name>`: a [strategy preset](config.md#presets) (`no_review`, `review`, `deep_review`, or your own; `none` selects no preset), fixed for the execution.
  Flags, including budget caps, last one command, but even a parked session keeps the work you give it.
  A new session takes its default model and preset from config and keeps them until you change them.
- `--model SELECTOR`: a role's name runs the session with that role's model, effort, temperature and settings; `provider/model` runs that model with the settings of the mode's own role (`worker`, or `planner` for a plan).
  A word without a slash is always a role, also when a model has the same name (`provider/small`).
- `--effort LEVEL`: run the session's model at `auto`, `off`, `low`, `medium`, `high`, `xhigh` or `max`; the session keeps it until another `--effort` or `--model`.
- `--parallel SPEC`: start isolated attempts at one task, for example `--parallel 3` or `--parallel low:reviewer,max:provider/model-a`.
  See [selectors, ranking and merge rules](usage.md#worktrees-and-parallel-attempts).
  `--max-usd` caps the children and the judges together; `--auto-approve` forwards to every child.
- `--worktree`: from the repository's top level, the run works in its own git worktree at HEAD's commit, under `[git.worktree].base_dir` ([worktrees](usage.md#worktrees-and-parallel-attempts))
- `--metric SPEC`: [measure a run](usage.md#measure-a-run), for example `--metric 'minimize -- python3 elapsed.py'`
- `--standing "<goal>"`: a fallback goal the run returns to whenever its queue drains; only the operator retires it, and ceilings still end the run (`harness.standing_patience`)
- `--pin "<text>"`: an instruction re-shown after every compaction
- `--from ID`: seed from another session's task, outcome, diff and plan; a plan id alone runs that plan, and `sessions show` prints `seeded from`
- `--skill NAME`: a skill in the prompt
- `--image PATH`: attach a local image to the task in `run` or `plan`.
- `--session-id ID`: name the new session in `run`, `plan run` or `ask`
- `agent6 prompt show [--mode run|plan|ask|read_only] [--json]`: preview the system prompt, built-in tools and first message with a task placeholder; MCP tools are discovered at run start and are not included.

## Ask options

`agent6 ask "<question>"` answers in prose, without edit tools, in any directory.

- `--file PATH`: include the text of the file at PATH in the question; repeat it for more files.
  A file that cannot be read or is not UTF-8 text is refused with the reason; for an image, the reason names `--image`.
- `--image PATH`: attach a local image, for example `agent6 ask --image shot.png "Why is this button cut off?"`.
  You can omit the question or repeat the flag for more images within the [message limits](usage.md#files-and-images-in-a-message).

## Foreground runs

On a terminal, Ctrl-C asks `agent6 run` to pause after the current step, which can take until a command returns or checks in; at an open approval, question or pause prompt, Ctrl-C stops the run.

- Tab completes the pause menu's [slash commands](slash-commands.md).
- `/detach` hands the run to the background after its current turn (`agent6 attach` reattaches); Ctrl-Z prints the run's state and never suspends it
- `/exit` and `/stop` leave the run resumable.
  At the pause menu, `/stop` or `abort` stops the run now, as `agent6 stop ID` does.
- `run -i` prompts after every commit.
  Enter continues the run.

<video controls muted loop playsinline preload="metadata" class="no-lightbox">
  <source src="/screenshots/out/temps-demo.webm" type="video/webm">
</video>

## Follow and steer a run

`agent6 attach [ID]` follows a run's conversation, or a machine's state, live.
It rings the bell and sends a desktop notification (`notify-send`, when present) as the run starts waiting on an answer and as it ends; `run` does the same in the foreground.
Ids are exact or an unambiguous prefix and default to the most recent run.
With `review.merge_repeats = true`, each group shows a finding of the highest severity and the number of reviewers who reported the issue.
The session transcript keeps the other reports under "Also reported" for that panel.
Grouping changes neither a finding's status nor the blocking decision.

```sh
agent6 attach                 # follow live; --raw tails events, --tui full screen, --json one snapshot
agent6 steer ID "focus on X"  # queue an instruction; --now interrupts the call in flight
agent6 steer ID /compact      # restart with a summary
agent6 steer ID /clear        # restart without a summary before the next model call
agent6 answer ID "yes"        # answer a pending question or approval
agent6 answer ID "allow all"  # allow the offered scope for this session
agent6 stop ID                # stop this execution now; signal only a dedicated worker; --all
agent6 stop ID --after-turn   # request a stop at the turn boundary
agent6 ps                     # live sessions of every repository on the machine, by directory and id; --children, --json
```

### Answer questions and approvals

- `agent6 answer` lists the repository's open approvals and [question sets](usage.md#answer-questions-and-approvals).
  On a terminal, choose a set to answer its questions in order.
- `agent6 answer ID` lists the session's pending questions and live approval, including prompts and options.
- `agent6 answer ID OPTION` answers the approval with `yes`, `no`, `session`, `session-deny` or `deny-unlisted` (the last three only when offered).
- `agent6 answer ID --approval AID OPTION` answers that approval only while it is the open one.
- `agent6 answer ID --question QID TEXT...` sends one answer per question, replacing any draft.

See [when answers reach the run](usage.md#answer-questions-and-approvals).

## Inspect and merge a session

```sh
agent6 sessions show          # status, turn, elapsed, usage, the gate's word, where the changes are; --json
agent6 sessions diff          # the git diff the run produced; --stat, --path P
agent6 sessions commits       # the run's per-turn commits
agent6 sessions merge         # merge into the run's starting branch (warns first when the gate did not certify it); --method, --into BRANCH
agent6 resume ID --merge main # merge main into the run's work first; a conflict's markers are the run's first task
agent6 sessions transcript    # the conversation as text; --no-thinking, --seq N, --tools calls|none
agent6 sessions graph         # the task graph, each line led by the id /retire takes
agent6 sessions compare A B   # rank two or more runs with harness.parallel.judges; --rejudge
agent6 sessions dir ID        # this session's directory; omit ID for the repository's run history
agent6 history search TEXT    # search this repository's saved conversations; --regex
```

In a repository with no commit, `sessions merge` makes the first commit of the checked-out branch, and the `merge` method is refused.
For a parallel group's saved verdict, pass its ID alone to `sessions compare`.
If no judge returns a ranking, agent6 [orders the attempts by verification and cost](config.md#harnessparallel).

With `git.merge_method = "tasks"`, `sessions merge` combines each subtask's consecutive checkpoints into one commit.
Checkpoints outside subtasks follow [`git.commit.squash_message`](config.md#gitcommit), so a run without subtasks merges as one commit.

`history search` searches the conversations, not the system prompt, the skill index or the tool declarations.
For `sessions show --json`, `sessions list --json` and `attach --json`, [Formats](formats.md#cli-json) lists every field and the clipping rules.
An unsteered resume clears `continued_task`.

## Clean up sessions

```sh
agent6 sessions prune         # delete merged agent6/* branches and worktrees, report the rest
agent6 sessions prune --history --older-than 30 # delete transcripts, checkpoints, objects and saved outputs of sessions ended more than 30 days ago
agent6 sessions remove ID     # delete one run's history; asks [y/N] on a controlling terminal, otherwise requires an id or --yes; --yes skips the question, --asks clears saved asks
```

`sessions prune` keeps a worktree that holds work no commit has, or a commit or stash the repository lacks, and one that a child's clone still needs.
`sessions remove ID` deletes the session's review snapshot refs, its children's records and its reviewers' records with its record; `sessions remove --asks --yes` does the same for the removed asks, while `sessions prune` leaves review snapshots alone.

`sessions prune --history --older-than DAYS` removes `transcripts/`, `checkpoints/`, `objects/` and `outputs/` together from finished sessions that ended more than DAYS ago.
The manifest, logs, receipt, recovery state and graph store stay.
Nothing is deleted automatically, and there is no retention setting.

## Run a command in the sandbox

```sh
agent6 exec ID -- pwd         # a command inside the run's jail and network, on your terminal or pipe
agent6 exec --new             # your shell in a fresh sandbox; append -- COMMAND to run a command instead
agent6 forward ID 8000        # reach a port inside the run's network; --local-port N
agent6 sessions show ID       # what it is serving, and the command to open it (the TUI dashboard and web run headers say the same)
```

None of them is reachable by the model.

`agent6 exec ID -- COMMAND...` works in the run's workspace: a file your command writes there is in the run's tree, and the run's next commit holds it.

## Machine commands

`agent6 machine` or `agent6 machine list` shows each instance's status and state, then repository files and [installed machines](state-machines.md#installed-machines) with no instance.
It reports whether each [workflow definition](state-machines.md#the-format) is valid.
Outside a [`wait`](state-machines.md#wait), an instance that has not ended reads `stopped` when its worker exited by itself (`machine stop`, Ctrl-C, an error in `machine run`) and `dead` when its worker was killed (SIGTERM, SIGKILL, a host crash); `machine run` resumes both.

For `check`, `test`, `graph` and `run`, use a listed name or a path as `FILE`.
A `/` or `.` marks a path.
If two repository or installed files declare the same name, agent6 names both and refuses to choose.
Run instance commands in the repository where you started the instance.

| Command | Effect |
| --- | --- |
| `agent6 machine create TASK` | [Draft a workflow](state-machines.md#machine-create), scripts and mock tests for review. |
| `agent6 machine check FILE` | [Validate the bundle](state-machines.md#bundle-validation) without running the workflow. |
| `agent6 machine test FILE [--blackboard FIXTURE.toml]` | Validate, run offline mock tests under full isolation and simulate transitions with optional variable values. |
| `agent6 machine graph FILE [--format mermaid\|dot]` | Render the validated graph as Mermaid `stateDiagram-v2` (default) or Graphviz DOT for `dot -Tsvg`, `dot -Tpng` or `xdot`. |
| `agent6 machine run FILE` | Lock the instance and start or resume it ([timer and restart options](#a-machine-on-a-timer)). |
| `agent6 machine status ID` | Read the current state, blackboard, spend and next wake. |
| `agent6 attach ID` | Watch transitions and live reasoning (Ctrl-C to leave, `--tui` to [steer](terminal.md#watching-a-state-machine)). |
| `agent6 machine poke ID [--data JSON\|--message TEXT]` | Wake a [waiting instance](state-machines.md#wait) with optional JSON data or a string message. |
| `agent6 machine stop ID` | Park the machine after its current state, or at once in a sleeping `wait`, until the next `machine run`. |
| `agent6 machine replay ID` | Reproduce the recorded path offline. |
| `agent6 machine install SOURCE [--force]` | Copy a file bundle, folder or Git repository without running it. `--force` replaces an existing installation. |
| `agent6 machine update [NAME]` | Fetch one or all machines from their recorded origins (`updated`, `unchanged` or `skipped` per machine). |
| `agent6 machine remove NAME` | Delete the installation without deleting any instance's recorded bundle. |

Use `--machine-file FILE` with `agent6 config show`, `get`, `set`, `unset`, `add`, `remove` or `fix` to target the [machine overlay](state-machines.md#machine-config-overlay-config).
The same restrictions apply as for hand edits.

`machine run` accepts the [run options](#run-options) `--auto-approve` or `--no-commands`, and `--disable-sandbox`.

## Scheduled runs

agent6 has no scheduler: cron or a systemd user timer starts it, with no terminal and no login shell.

- **PATH** is not your shell's: name agent6 by the full path `command -v agent6` prints.
  A run's own commands get the sandbox's PATH either way.
- **The working directory** is your home directory, and agent6 works on the repository it starts in: `WorkingDirectory=` in the unit, `cd` in the crontab line.
- **Credentials**: a key your shell profile exports is missing.
  Save it with `agent6 connect` (`~/.config/agent6/secrets.toml` is read as from a shell), or name a file of `NAME=value` lines with `EnvironmentFile=` in the unit.

### A machine on a timer

`agent6 machine run <file> --exit-on-wait` runs the machine to its next [`wait`](state-machines.md#wait), prints the wake time and exits 0.
A later start before that time exits 0 at once, and a start after it resumes the machine.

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

A user timer fires while you are logged out only when `loginctl show-user "$USER" --property=Linger` reads `Linger=yes`.

The same start as a crontab line, which keeps the output in a file:

```text
0 * * * * cd /home/you/project && /home/you/.local/bin/agent6 machine run triage.asm.toml --exit-on-wait >> /home/you/agent6-triage.log 2>&1
```

- A machine that reached a terminal state refuses a later start with exit 2.
- `--restart` [archives any stopped instance](state-machines.md#persistence-layout) and starts from the initial state.
  Leave it out of a timer that should continue a waiting machine.
- A [session approval](state-machines.md#agent) for commands in `mode = "run"` agent states survives `--exit-on-wait`.
  Use `--auto-approve` for one invocation or `sandbox.run_commands = "allow"` for every start.

### A run on a timer

Set the away mode, command permissions and checkout for each unattended run:

- `AGENT6_DETACHED_AWAY=deny` answers for the absent operator: an approval is refused and a waiting question returns unanswered, so the run never waits ([approvals](security.md#approvals)).
  With no away mode, a run whose commands are asked for refuses to start (exit 2): `sandbox.run_commands = "ask"`, or `"auto"` below `full` isolation or on the host network.
- `--auto-approve`, or `agent6 config set --repo sandbox.run_commands allow`, lets the run start commands where `sandbox.run_commands` would ask.
- `--worktree` gives each start [its own worktree](usage.md#worktrees-and-parallel-attempts) and leaves the checkout as it is.
  Without it, a start refuses (exit 2) while the last run's unmerged edits to tracked files are in the checkout.

The unit and its timer differ from the machine's in three lines, here for a start every day at 03:00:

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

`AGENT6_DETACHED_AWAY=approve` grants the `command` and `mcp.<server>` scopes that hold no answer, so a "deny all" stands; under `sandbox.hosts_unlisted = "ask"`, a fetch or a command's connection outside `sandbox.hosts` still waits for an answer.
A headless run still waits on `ask_user(wait=true)` unless away mode is `deny`.

An external chain driver polls `agent6 attach ID --json`, as well as watching child exit.
Its parked-question stop condition is `live == true` and a member of `questions` with `answered == false` and `blocking == true`.
The driver reports the session ID and question `id`, stops scheduling subsequent work, and retains the session for an operator to answer with `agent6 answer ID --question QID TEXT` or stop with `agent6 stop ID`.

## Exit codes and end reasons

Exit codes for `agent6 run`, `ask` and `resume`, for scripts to branch on:

| Code | Meaning |
|---|---|
| `0` | finished with a green gate, no gate, or an unverified final tree (including a gate timeout) under `models.worker.verify = "never"` |
| `1` | ended unfinished: out of turns, stuck, a provider error, a crash |
| `2` | operator error (bad flag or config, a refusal before anything ran) |
| `3` | budget exhausted, including a `run --parallel` run whose budget ended every child |
| `4` | finished with a red gate even under `models.worker.verify = "never"`, or an unverified final tree (including a gate timeout) under `"finish"` or `"turn"` |
| `5` | finished, but the run made no commit and left uncommitted edits (a run that changed nothing, or one with `[git].commit_per_turn = false`, stays `0`) |
| `130` | interrupted, or stopped by the operator: Ctrl-C, SIGTERM to a run, ask or plan (`timeout`, CI, the kill `agent6 stop` falls back to), `agent6 stop`, abort or exit at the pause menu, a detach whose background resume was refused, stop after a commit |
| `141` | the output pipe closed (`agent6 ... \| head`) |

`passed` means the model called `finish_session` and the gate was green; it does not certify the task.

Every end has one reason (`stop_reason` in `agent6 sessions show --json` and `sessions list --json`), and each reason one row:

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

- `finish_session` reads `passed` over a green gate and a bare `finished` with no gate
- `silent_finish` means the model stopped calling tools without calling `finish_session`, and the harness took its last answer as the end
- `metric_plateau` means the configured metric stopped improving and the harness ended the run
- a completed run that made no commit and left uncommitted edits exits `5` in place of `0` (automatic commits under `git.control = "agent6"`)

## Telemetry export

`agent6 telemetry export` reads this repository's session and machine journals and delivers what `[telemetry]` selects: spans for each execution, turn, model call, tool call, background command, verification, review panel, operator wait and completed machine state; cumulative metrics (tokens, cost, plan points, tool calls, verification outcomes and durations, findings, approvals, waits); and log records for the significant events.

```toml
[telemetry]
traces = "otlp"               # spans to the endpoint
metrics = "prometheus"        # or "otlp"; the textfile below for node_exporter
logs = "otlp"                 # the significant events as log records
endpoint = "https://collector.example:4318"
headers = ["Authorization"]   # values in secrets.toml under [telemetry.headers]
prometheus_file = "/var/lib/node_exporter/textfile/agent6.prom"
```

```sh
agent6 config set --secret telemetry.headers.Authorization 'Bearer <token>'
agent6 telemetry export                 # every session with a journal, once
agent6 telemetry export ID --follow     # one session, as its journal grows
agent6 config show telemetry            # every key with its origin
```

- The default `capture = "metadata"` exports outcomes, counts, timings and the journal's ids, never the task, arguments, outputs or diffs; `capture = "content"` adds the capped excerpts `telemetry.capture` lists ([config](config.md#telemetry)).
- `--follow` posts what it holds every five seconds while events arrive and once more on Ctrl-C; a live run's unfinished work is sent when the run finishes it, not at the export's end.
- With `web.metrics_route = true` (default: `false`), `agent6 web` serves fresh hub-session metrics at `/metrics` only with `Authorization: Bearer <web-secret>` (Prometheus `authorization.credentials`), never a cookie or browser sign-in token.
- `agent6_cost_usd_total` sums the reported or estimated cost of each session's own calls.
  A child contributes its calls through its own journal.
- `agent6_cost_partial` is 1 when that sum is a floor: a session's newest budget reading, or a machine attempt's booked spend, says some spend is unpriced.
- `agent6_plan_observed_points_total` counts the plan-window movement a run observed, which is the account's whole window; it is not this run's billing.

## Other commands

```text
agent6 check [section]                               # sandbox (isolation, host program paths, boundaries, probes), config (provider keys), MCP, verify
agent6 init [--yes] [--ecosystem E]                  # the setup wizard: per-repo config, verify command, AGENTS.md
agent6 memory add|list|show|remove                   # the index renders each fact's first non-empty line
agent6 memory list --json                           # prints a JSON array
agent6 memory show NAME --json                      # prints that fact's object from memory list --json.
agent6 skills install|update|list                    # skills from a repo, a directory or a SKILL.md URL
agent6 skills enable NAME [--always]                 # a skill the model may use, or one it always gets; disable, remove
agent6 mcp add NAME [--url URL | -- COMMAND...]      # an MCP server; --pass-env VAR passes an environment variable to a local server; list, remove, serve
agent6 connect mcp.NAME [--flow auto|browser|paste]  # sign in to a url MCP server; --status, --logout, --no-verify
agent6 pack [--repo-config]                          # copy this checkout's agent6 state into .agent6/
agent6 unpack [--yes]                                # list what a pack would install, ask, then import it
agent6 system apparmor install                       # the AppArmor profile that full sandbox.isolation needs on some hosts; status, remove
agent6 completions [bash|zsh|fish|xonsh] [--print]
agent6 config fill [--force]                         # write the defaults + global layers as one explicit global config
```

See [workspace state transfer](usage.md#carry-your-state-with-the-workspace) for pack contents and conflict handling.
See [repo memory](security.md#file-access) for what a hostile write can do.
`agent6 connect mcp.NAME` [signs in to a `url` MCP server](mcp.md#sign-in-to-a-server).

## Commands inside a dev container

Set `sandbox.isolation = "container"` to run setup, verification and the model's commands in your dev container.
agent6 finds the running Docker or Podman dev container of this workspace by its labels, without Node or the devcontainers CLI; start it in VS Code, with your own CLI, or with `container.start`.
`container.exec` names another container, `container.workspace` another path inside it, and `container.runtime` the runtime CLI (`["sudo", "-n", "docker"]` where docker needs sudo).
[`[container]`](config.md#container) lists every setting.

With `git.worktree.kind = "linked"`, a fork or a `--worktree` run refuses when the container mounts the workspace at another path than the host's, because a linked worktree names its repository by the host path; a clone, the default, runs at any path.
`agent6 exec`, `agent6 mcp serve`, `agent6 machine run` and `agent6 machine create` refuse under container isolation, and a run refuses a spawned MCP server without `unconfined = true`.
For a shell, use the runtime's own exec.
For the others, [install agent6 inside the container](#agent6-inside-the-container).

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

### OpenSandbox with Podman

Use a running OpenSandbox sandbox backed by Podman that your host's Podman client can reach.
When provisioning the sandbox, mount a disposable host checkout read-write at `/work`.
Run `podman ps` on the host and replace `sandbox-<id>` below with the running container's name.

```toml
[sandbox]
isolation = "container"

[container]
exec = ["podman", "exec", "-i", "sandbox-<id>"]
workspace = "/work"
```

Run agent6 from that checkout with this config and a [static launcher](#static-launcher).
OpenSandbox supplies the command boundary and network policy; agent6's file tools, credentials and session records stay on the host.

### Static launcher

Container transfer requires a static Linux launcher matching the container's architecture, x86-64 or aarch64.
Preparation asks the container for `uname -m`, then takes `AGENT6_JAIL_BIN`, else the bundled `agent6-jail-<arch>`, else the bundled host launcher `agent6-jail`.
The [Linux launchers in the PyPI wheels](installation.md#from-source) are static musl builds.
To build the transferable binary from source on Linux:

```sh
target="$(uname -m)-unknown-linux-musl"
rustup target add "$target"
AGENT6_JAIL_TARGET="$target" uv sync --reinstall-package agent6
```

See the [installation trust boundary](security.md#containers).

### agent6 inside the container

agent6 installed in the container runs there, in its own jail, what container isolation refuses: a run with spawned MCP servers, `agent6 mcp serve`, `agent6 machine run` and `agent6 machine create`.
Install it as on a Linux host ([Installation](installation.md)).
`uv tool install --python 3.13 agent6` fetches Python 3.13 when the image lacks it.
Its config, sessions and provider key are the container's: a run there refuses until the variable its `api_key_env` names is set inside, for example with `podman exec -e NAME=value`.
The level depends on what the container allows ([known limitations](security.md#known-limitations)).
`agent6 check sandbox` inside the container names the level and what blocks `full`.

An MCP client starts the server through the runtime's exec, in the workspace's path inside the container:

```sh
podman exec -i -w /workspaces/proj CONTAINER agent6 mcp serve
```

`sandbox.run_commands = "allow"` in the container's config publishes its command tools ([Serve agent6 over MCP](mcp.md#serve-agent6-over-mcp)).
A machine starts the same way: `podman exec -w /workspaces/proj <container> agent6 machine run <name>`.
`docker exec` takes the same `-i`, `-w` and `-e` flags.

### Go build cache

To reuse compiled packages across runs in this repository:

```sh
agent6 config set --repo sandbox.home cache
agent6 exec --new -- go test ./...
```

The first build fills the private cache; later runs reuse it.

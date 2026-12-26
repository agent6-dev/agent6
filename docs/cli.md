# Command line

`agent6 --help` lists every command, and `agent6 <command> --help` its flags.
To connect a provider and start your first run, see [Usage](usage.md).

## Run options

`agent6 run` streams in your terminal; `--tui` opens the full-screen view ([terminal UI](terminal.md)) and `-i` pauses for input after each automatic commit.
`--tui` without a terminal continues in CLI mode; `-i` requires a foreground terminal and cannot be combined with `--tui`.

- `--disable-sandbox`: run commands on the host without filesystem, syscall or namespace confinement; use only on a disposable or already-isolated machine.
  `run`, `resume`, `fork`, `plan`, `ask`, `exec` (including `--new`) and `machine run` accept this flag.
  Place it before the session or command in `exec`; it overrides recorded isolation for that command only.
  `AGENT6_DISABLE_SANDBOX=1` applies the same opt-out across verbs.

- `--auto-approve`: approve every sandboxed command and MCP tool call for the session; `sandbox.run_commands = "deny"` still refuses commands.
- `--no-commands`: set `sandbox.run_commands` to `deny`, with no `run_command`, verify gate or background commands.
- `--preset <name>`: a [strategy preset](config.md#presets) (`no_review`, `review`, `deep_review`, or your own; `none` selects no preset), fixed for the execution.
  Flags, including budget caps, last one command, but even a parked session keeps the work you give it.
  A new session takes its default model and preset from config and keeps them until you change them.
- `--model SELECTOR`: a role's name runs the session with that role's model, effort, temperature and settings; `provider/model` runs that model with the settings of the mode's own role (`worker`, or `planner` for a plan).
  A word without a slash is always a role, also when a model has the same name (`provider/small`).
  The web and TUI resume composers default to that route and offer the roles you added and the config's routes as choices.
  A resume that changes the role or the model prints both the chosen and the recorded one.
- `--effort LEVEL`: run the session's model at `auto`, `off`, `low`, `medium`, `high`, `xhigh` or `max`; the session keeps it until another `--effort` or `--model`.
- `--parallel SPEC`: start isolated attempts at one task, for example `--parallel 3` or `--parallel low:reviewer,max:provider/model-a`.
  See [selectors, ranking and merge rules](usage.md#worktrees-and-parallel-attempts).
  `sessions list --children` expands the attempts under the parent.
  `--max-usd` caps the children and the judges together; `--auto-approve` forwards to every child.
- `--worktree`: from the repository's top level, the run works in its own git worktree at HEAD's commit, under `[git.worktree].base_dir`
    - your checkout and its uncommitted changes stay as they are and are not carried, and neither is anything git does not track ([worktrees](usage.md#worktrees-and-parallel-attempts)), so you can keep working there or start more runs
    - `sessions merge` merges the run's work into its target branch and `sessions prune` then removes the worktree, as it does for a run that committed nothing and left no edits
- `--metric SPEC`: [measure a run](usage.md#measure-a-run), for example `--metric 'minimize -- python3 elapsed.py'`
- `--standing "<goal>"`: a fallback goal the run returns to whenever its queue drains; only the operator retires it, and ceilings still end the run (`harness.standing_patience`)
  Each re-entry without a tool call prompts the model to try another approach and reports the count; running a tool resets it.
- `--pin "<text>"`: an instruction re-shown after every compaction
- `--from ID`: seed from another session's task, outcome, diff and plan; a plan id alone runs that plan, and `sessions show` prints `seeded from`
    - a plan whose open questions have blank `**A:**` lines still runs, after one warning that names them; `agent6 plan edit ID` answers them first
- `--skill NAME`: a skill in the prompt (a skill whose text waits on a person stalls an unattended run in `ask_user`; `agent6 skills disable NAME` keeps it out)
- `--image PATH`: attach a local image to the task in `run` or `plan`.
  Repeat the flag for each image, subject to the [message limits](usage.md#files-and-images-in-a-message).
- `--session-id ID`: name the new session in `run`, `plan run` or `ask`
- `agent6 prompt show [--mode run|plan|ask|read_only] [--json]`: preview the system prompt, built-in tools and first message with a task placeholder; MCP tools are discovered at run start and are not included.
  What a `claude_code` provider adds is not included either: a paragraph of agent6's, and Claude Code's own text in the system prompt and the first message.
  The prompt lists top-level folders before files in up to 4,096 UTF-8 bytes, including the count of entries left out for space.

### Commands inside a dev container

Set `sandbox.isolation = "container"` to run setup, verification and the model's commands in your dev container.
agent6 finds the running Docker or Podman dev container of this workspace by its labels, without Node or the devcontainers CLI; start it in VS Code, with your own CLI, or with `container.start`.
`git.worktree.setup_command` runs later, inside the prepared workspace.
`container.exec` names another container, `container.workspace` another path inside it, and `container.runtime` the runtime CLI (`["sudo", "-n", "docker"]` where docker needs sudo).
File tools, credentials and session records stay on the host; the start block shows who owns the container, and `agent6 sessions show` both roots, the user, HOME and every control the container does not enforce.
The receipt names the environment each check ran in and whether the container was left running.
Only the run that started the container can run `container.stop`, and only if every attached run has released it when the owner ends.
With `container.exec`, agent6 cannot tell who started the container and leaves it running.
Children, reviewers, forks and `--worktree` runs get their worktrees under `container.worktree_base_dir` (`.agent6/worktrees` in the project), which the container mounts; agent6 keeps that directory out of git through `.git/info/exclude`.
With `git.worktree.kind = "linked"`, a fork or a `--worktree` run refuses when the container mounts the workspace at another path than the host's, because a linked worktree names its repository by the host path; a clone, the default, runs at any path.
`agent6 exec`, `agent6 mcp serve`, `agent6 machine run` and `agent6 machine create` refuse under container isolation, and a run refuses a spawned MCP server without `unconfined = true`.
For a shell, use the runtime's own exec.
For the others, [install agent6 inside the container](#agent6-inside-the-container).
`agent6 machine check`, `agent6 machine test` and `agent6 machine list` report the refusal a machine run gives.

```toml
[sandbox]
isolation = "container"

[container]
runtime = ["sudo", "-n", "docker"]
```

With `container.runtime = "auto"`, agent6 warns if one runtime fails to answer but another finds the container.
If a query fails and no runtime finds a match, discovery fails.

To skip discovery, set `container.exec` to a prefix such as one of these:

- `["docker", "exec", "-i", "--user", "vscode", "agent6-dev"]`
- `["sudo", "-n", "docker", "exec", "-i", "agent6-dev"]`
- `["devcontainer", "exec", "--workspace-folder", "DIR"]`

agent6 resolves the executable, keeps your arguments and appends the launcher setup command.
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
Keep stdin open (`-i`) without a tty.
`workspace` sets the command directory and creates no mount.
OpenSandbox supplies the command boundary and network policy; agent6's file tools, credentials and session records stay on the host.
You start and stop the sandbox.

### Static launcher

Container transfer requires a static Linux launcher matching the container's architecture, x86-64 or aarch64.
Preparation asks the container for `uname -m`, then takes `AGENT6_JAIL_BIN`, else the bundled `agent6-jail-<arch>`, else the bundled host launcher `agent6-jail`.
The [Linux launchers in the PyPI wheels](installation.md#from-source) are static musl builds.
A native editable build may be dynamically linked and is valid for local execution, but container preparation refuses it.
The launcher waits on commands through `pidfd_open`: inside the container it needs Linux 5.3 and a seccomp profile that allows the call, as Docker's and Podman's defaults do, and it refuses by name without them.
To build the transferable binary from source on Linux:

```sh
target="$(uname -m)-unknown-linux-musl"
rustup target add "$target"
AGENT6_JAIL_TARGET="$target" uv sync --reinstall-package agent6
```

The target needs `/bin/sh`, `uname`, `mktemp`, `head -c`, `chmod`, executable writable `/tmp` and readable `/proc/self`.
It needs no Python, Node or Rust toolchain.
Preparation never installs dependencies, downloads a launcher or falls back to the host.
See the [installation trust boundary](security.md#container-transport-boundary).

### agent6 inside the container

agent6 installed in the container runs there, in its own jail, what container isolation refuses: a run with spawned MCP servers, `agent6 mcp serve`, `agent6 machine run` and `agent6 machine create`.
Install it as on a Linux host ([Installation](installation.md)).
`uv tool install --python 3.13 agent6` fetches Python 3.13 when the image lacks it.
Its config, sessions and provider key are the container's: a run there refuses until the variable its `api_key_env` names is set inside, for example with `podman exec -e NAME=value`.

The level depends on what the container allows (measured with rootless Podman 5.7.0 on 2026-12-07):

- default options: `auto` resolves to `partial`, because the jail cannot mount its own `/proc` ([known limitations](security.md#known-limitations)).
  An explicit `sandbox.isolation = "full"` refuses.
- `--security-opt 'unmask=/proc/*'`: `auto` resolves to `full`.

For Docker and rootful Podman, see the [measured levels](security.md#effective-controls).
`agent6 check sandbox` inside the container names the level and what blocks `full`.

An MCP client starts the server through the runtime's exec, in the workspace's path inside the container:

```sh
podman exec -i -w /workspaces/proj CONTAINER agent6 mcp serve
```

`sandbox.run_commands = "allow"` in the container's config publishes its command tools ([Serve agent6 over MCP](mcp.md#serve-agent6-over-mcp)).
A machine starts the same way: `podman exec -w /workspaces/proj <container> agent6 machine run <name>`.
`docker exec` takes the same `-i`, `-w` and `-e` flags.

### Go build cache

Go's build cache lives under the jail's HOME, not your own.
Under `full` `sandbox.isolation`, the default `sandbox.home = "auto"` discards that HOME with the run, so a new run starts with a cold cache.
To reuse compiled packages across runs in this repository:

```sh
agent6 config set --repo sandbox.home cache
agent6 exec --new -- go test ./...
```

The first build fills the private cache; later runs reuse it.
Dependencies must already be available offline, or the operator must populate the cache with a network policy that permits fetching them.
`harness.verify.timeout_s` limits the gate call, not the work already in the cache.
A `go test` gate can pass using results the model's `run_command` cached.
`go test -count=1 ./...` reruns tests while still reusing compiled packages.
Under `partial` or `none` `sandbox.isolation`, `auto` already uses the persistent HOME.
Persistence also lets a poisoned cache or tool configuration reach later runs in this repository; see the [sandbox boundaries](security.md#threat-model).

## Ask options

`agent6 ask "<question>"` answers in prose, without edit tools, in any directory.

- `--file PATH`: include the text of the file at PATH in the question; repeat it for more files.
  A file that cannot be read or is not UTF-8 text is refused with the reason; for an image, the reason names `--image`.
- `--image PATH`: attach a local image, for example `agent6 ask --image shot.png "Why is this button cut off?"`.
  You can omit the question or repeat the flag for more images within the [message limits](usage.md#files-and-images-in-a-message).

## Foreground runs

`agent6 run` executes in the foreground; Ctrl-C opens its pause menu to steer it.
For [`@` path completion](usage.md#files-and-images-in-a-message), use the TUI or web composer.

- Tab completes the pause menu's [slash commands](slash-commands.md).
  Up recalls past messages and Ctrl-R searches them.
  A steer from another surface answers the open prompt.
- `/detach` hands the run to the background after its current turn (`agent6 attach` reattaches); Ctrl-Z prints the run's state and never suspends it
- `/exit` and `/stop` leave the run resumable.
  At the pause menu, `/stop` or `abort` stops the run now, as `agent6 stop ID` does.
  Ctrl-C at the pause menu, an approval prompt or a question prompt stops it now too.
- `run -i` prompts after every commit.
  Enter continues the run.
  A [`/parallel` line](usage.md#worktrees-and-parallel-attempts) previews first.
  Repeat it to send.
- hub-started runs run detached; `agent6 attach` follows them (conversation by default; `--tui`, `--raw`)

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

A prefix selects the single matching session whose full id prefixes every other match, provided the others have its mode or are its reviewers (for example, a parallel parent and its children).
Children remain reachable by their own ids.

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
  `draft saved` marks a set with drafted answers, shown below their questions.
- `agent6 answer ID OPTION` answers the approval with `yes`, `no`, `session`, `session-deny` or `deny-unlisted` (the last three only when offered).
- `agent6 answer ID --approval AID OPTION` answers that approval only while it is the open one.
- `agent6 answer ID --question QID TEXT...` sends one answer per question, replacing any draft.
  Without `--question QID`, a live approval takes priority.

In a foreground run, `agent6 attach` or `/answer`, each answer you type updates the draft.
Enter keeps a drafted answer, and no key clears it.
Ctrl-C keeps the draft and prints `draft saved`.
The last Enter sends the set unless every answer is empty.
At `Send empty answers? [y/N]`, declining starts the set over.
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
By default, the reviewer model ranks the runs.
If no judge returns a ranking, agent6 [orders the attempts by verification and cost](config.md#harnessparallel).

With `git.merge_method = "tasks"`, `sessions merge` combines each subtask's consecutive checkpoints into one commit.
Its message is the subtask title and acceptance criteria, appended to the model's message under `model`.
Checkpoints outside subtasks follow `git.commit.squash_message`, so a run without subtasks merges as one commit:

- `agent6`: the task's first sentence, cut within 72 characters at a clause or else at a word with `…`.
  The body is `continued: <steer>` after `resume --steer`, then the worker's last closing statement (a finish summary, a closing answer or a merged child's), or the commit subjects as bullets.
- `conventional`: `type(scope): subject` with the same body.
- `combine`: the commit log.
- `model`: the model reads up to 64 KiB of the base-to-tip diff (marked if cut), the task, continuation, closing statements and AGENTS.md commit conventions.

`history search` searches the conversations, not the system prompt, the skill index or the tool declarations.
It keeps the matches it read if a file disappears or another search error occurs, prints `search incomplete: some files were not read.` and the error, and exits with code 2.
It does not report `no matches` when the search is incomplete.

`sessions show --json`, `sessions list --json` and `attach --json` return the operator's full words in `task`, the latest resume steer in `continued_task` and their headlines in `task_line`; [Formats](formats.md#cli-json) lists every field and the clipping rules.
An unsteered resume clears `continued_task`.
In `attach --json`, `last_model_call.actor` identifies the [caller](usage.md#model-call-actors) of the latest model call.

## Clean up sessions

```sh
agent6 sessions prune         # delete merged agent6/* branches and worktrees, report the rest
agent6 sessions prune --history --older-than 30 # delete transcripts, checkpoints, objects and saved outputs of sessions ended more than 30 days ago
agent6 sessions remove ID     # delete one run's history; asks [y/N] on a controlling terminal, otherwise requires an id or --yes; --yes skips the question, --asks clears saved asks
```

`sessions prune` removes merged worktrees, including squash and task merges (`tasks` is the default).
It keeps a worktree that holds work no commit has, or a commit or stash the repository lacks, and one that a child's clone still needs.
A run you merged by hand (a squash, a cherry-pick, a rebase) has no merge record: prune records it as merged when its base branch already holds its content, and says so (`<ref>: main already has its content; recorded as merged into main`).
When that base branch is gone, prune checks the checked-out branch.
A later change to the same lines on the base can hide that match: such a run stays unmerged until you delete its ref.
Only deletion of their unreachable branches and chain refs needs `--delete-squashed`.
`sessions remove ID` deletes the session's review snapshot refs, its children's records and its reviewers' records with its record; `sessions remove --asks --yes` does the same for the removed asks, while `sessions prune` leaves review snapshots alone.

`sessions prune --history --older-than DAYS` removes `transcripts/`, `checkpoints/`, `objects/` and `outputs/` together from finished sessions whose last execution ended more than DAYS ago.
It prints each session's id and file counts and leaves a `pruned.json` receipt.
The manifest, logs, receipt, recovery state and graph store stay.
Nothing is deleted automatically, and there is no retention setting.
The [Formats reference](formats.md#provider-transcripts) describes the object store and the receipt.

At launch, a note names the state directory when its filesystem has less than 10% free; low space never refuses a session.

## Run a command in the sandbox

```sh
agent6 exec ID -- pwd         # a command inside the run's jail and network, on your terminal or pipe
agent6 exec --new             # your shell in a fresh sandbox; append -- COMMAND to run a command instead
agent6 forward ID 8000        # reach a port inside the run's network; --local-port N
agent6 sessions show ID       # what it is serving, and the command to open it (the TUI dashboard and web run headers say the same)
```

None of them is reachable by the model.

`agent6 exec` runs your own command on your own stdio.

- with stdin and stdout on a terminal the command gets a terminal of its own, with job control; otherwise stdin, stdout and stderr pass through, so pipes and redirects work
- Ctrl-Z stops a job of the shell you opened; a command you run directly keeps running
- a command a signal ended reports 128 plus the signal, and a program that cannot start reports 2, at every `sandbox.isolation` level
- `agent6 exec ID -- COMMAND...` works in the run's workspace: a file your command writes there is in the run's tree, and the run's next commit holds it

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

**Draft limits and output.** `machine create` allows 3 attempts by default, including the first draft and any repairs.
Use `--max-attempts N` to change the limit.
`--output FILE` (`-o FILE`) overwrites the file and same-named scripts beside it in `scripts/`.
Without it, a collision with `<name>.asm.toml` or its scripts in the current directory prints the definition to stdout and exits nonzero without overwriting files.

`machine create` prints dollars, plan points and input and output tokens across all attempts.
`--max-usd USD` and `--max-plan-points POINTS` cap the totals across attempts.
`--max-tokens-fallback N` caps each attempt separately.
A leading `~` marks a dollar total that omits unpriced usage.

**Run and stop.** `machine run` accepts the [run options](#run-options) `--auto-approve` or `--no-commands`, and `--disable-sandbox`.
Budget checks use the agent states' resolved routes, including inherited roles, not an unused default.
When the instance ends, waits or stops, `run` prints cumulative dollars and input and output tokens, as `status` does.
Neither reports subscription-plan usage.

`machine stop` writes a marker so the current state can finish and record its outcome without a `MachineEnd` event.
A sleeping `wait` wakes but stays armed.
An ended or inactive instance returns a note and exits 0 without a marker.
An unreadable journal prevents the stop.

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

- A start while another still runs the machine exits 1 (`machine <id> is already running`) and names the command that stops it.
- A machine that reached a terminal state refuses a later start with exit 2.
- `--restart` [archives any stopped instance](state-machines.md#persistence-layout) and starts from the initial state.
  Leave it out of a timer that should continue a waiting machine.
- A [session approval](state-machines.md#agent) for commands in `mode = "run"` agent states survives `--exit-on-wait`.
  Use `--auto-approve` for one invocation or `sandbox.run_commands = "allow"` for every start.
- `agent6 machine status triage`, from the repository, shows the state, the spend and the next wake.

### A run on a timer

Set the away mode, command permissions and checkout for each unattended run:

- `AGENT6_DETACHED_AWAY=deny` answers for the absent operator: an approval is refused and a waiting question returns unanswered, so the run never waits ([approvals](security.md#6-approvals)).
  With no away mode, a run under `sandbox.run_commands = "ask"` refuses to start (exit 2).
- `--auto-approve`, or `agent6 config set --repo sandbox.run_commands allow`, lets the run start commands in the sandbox.
  Without either, a run under the `deny` away mode has no command tools and no verify gate.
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

The output names the session (`session id: <id>`) and, when the run committed changes, the command that merges them.
The journal shows a failed start's exit code as `status=2/INVALIDARGUMENT`: the number is agent6's ([exit codes](#exit-codes-and-end-reasons)), the name systemd's.
From the repository, `agent6 sessions list` shows each start's session and how it ended, newest first, and `agent6 sessions show` the latest.

## Unattended chains

Development briefs follow the [unattended-chain rule](https://github.com/agent6-dev/agent6/blob/master/DECISIONS.md).
`AGENT6_DETACHED_AWAY=approve` grants the `command` and `mcp.<server>` scopes that hold no answer, so a "deny all" stands; under `sandbox.hosts_unlisted = "ask"`, a fetch or a command's connection outside `sandbox.hosts` still waits for an answer.
A headless run still waits on `ask_user(wait=true)` unless away mode is `deny`.

An external chain driver polls `agent6 attach ID --json`, as well as watching child exit.
Its parked-question stop condition is `live == true` and a member of `questions` with `answered == false` and `blocking == true`.
The driver reports the session ID and question `id`, stops scheduling subsequent work, and retains the session for an operator to answer with `agent6 answer ID --question QID TEXT` or stop with `agent6 stop ID`.
It must not fabricate an answer or automatically resume the chain.

Queued questions (`wait=false`), answered questions and questions from earlier executions do not meet this condition.
`operator_blocked` alone is insufficient: approvals can also block a run.
The repository includes no external chain driver.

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
Exit `0` also covers harness-declared and gateless ends, including a run that changed nothing.
[`git.auto_merge`](config.md#git) can merge a completed `finish_session` or `children_ranked` run into the checkout when the run passed its own gate or had no gate.
A child's gate pass is evidence about the tree, not permission to merge it into the checkout.
For other results agent6 skips the auto-merge and prints why, unless the run was interrupted.
With `git.branch_per_run = false`, it merges the hidden chain ref.
A conflict moves nothing and prints the command to merge by hand.

The status label prints a stop code such as `max_turns` as "max turns" and keeps names, paths and other detail as written.
Every end has one reason (`stop_reason` in `agent6 sessions show --json` and `sessions list --json`), and each reason one row:

| End reason | Headline | Exit code |
|---|---|---|
| `finish_session` | `passed`, `finished`, `finished · gate red`, `finished · gate timed out`, `finished · unverified` | `0` (gate green, no gate, gate timed out with `never`, unverified with `never`), `4` (gate red, gate timed out with `finish` or `turn`, unverified with `finish` or `turn`) |
| `finish_planning` | `planned` | `0` |
| `answered` | `answered` | `0` |
| `silent_finish` | `finished · no finish call`, `finished · gate red`, `finished · gate timed out`, `finished · unverified` | `0` (gate green, no gate, gate timed out with `never`, unverified with `never`), `4` (gate red, gate timed out with `finish` or `turn`, unverified with `finish` or `turn`) |
| `went_quiet` | `failed · went quiet` | `1` |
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

When a child handles a stop that names its cause, its `session.stop` records `stopped_by` (`parent`, `deadline`, `budget` or `parent_exit`).
An import error does not change that end.
`sessions list --children` shows the child's own headline and [what the parent did with its work](formats.md#childmerge), or the branch a later merge put the work on.
While the parent's stop request stays on disk, repeat requests keep its first count of live descendants.
If the parent reads that list when recording a stop, it names them under `live at stop:`, even on a handled signal.
A failed write can leave the count and the list out of step.
`model reply discarded` means the run saw an immediate stop when it checked the returned reply.
`model call was cut short` means the call or a retry wait was interrupted.

- `finish_session` reads `passed` over a green gate and a bare `finished` with no gate
- `silent_finish` means the model stopped calling tools without calling `finish_session`, and the harness took its last answer as the end
- `metric_plateau` means the configured metric stopped improving and the harness ended the run
- a completed run that made no commit and left uncommitted edits exits `5` in place of `0` (automatic commits under `git.control = "agent6"`)
  - `finish_session` reads `passed · not committed` over a green gate and `finished · not committed` with no gate
  - `silent_finish` and `metric_plateau` also add `· not committed` to their status
- `agent6 resume ID` also continues sessions recorded as `verify_settled` (`finished · settled`) or `settled` (`finished · gate red`, `finished · gate timed out` or `finished · unverified`).

## Telemetry export

`agent6 telemetry export` reads this repository's session and machine journals and delivers what `[telemetry]` selects: spans for each execution, turn, model call, tool call, background command, verification, review panel, operator wait and completed machine state; cumulative metrics (tokens, cost, plan points, tool calls, verification outcomes and durations, findings, approvals, waits); and log records for the significant events.
Each execution records the settings that differ from their defaults.
`sessions show` and `sessions receipt` name their sources and files.
The telemetry log signal carries only the [settings allowed for export](security.md#5-network).
A resume reads settings from the config files, not this record.
Machine worker executions are children of their state spans, and machine waits produce log records.
A child's execution hangs under the one that launched it, in the same trace; an execution that the operator starts or resumes has its own trace.
Execution, model-call and tool spans follow OpenTelemetry's [GenAI semantic conventions](https://github.com/open-telemetry/semantic-conventions-genai/blob/v0.1.0/docs/gen-ai/README.md) (version 0.1.0, status Development): they are named `invoke_agent`, `chat {model}` and `execute_tool {tool}` and carry `gen_ai.*` attributes.
`gen_ai.usage.input_tokens` includes the cached tokens, as the convention defines it.
`gen_ai.provider.name` is the convention's value for Anthropic, OpenAI, Azure OpenAI, Vertex AI and Bedrock, and the configured name for any other provider; `agent6.provider` and the metrics' `provider` label hold the configured name.
A span's status is `Error` if its work ended in an error and unset otherwise, never `Ok`.
A tool call that returns a non-zero exit code is an error in its span and in `agent6_tool_calls_total`, unless an operator's stop ended the command.
A background command's span, `agent6.background_command`, starts at its `run_command` call, and a stop ends it without an error; `agent6.background.watched = false` marks an end that agent6 saw late.
An error span's `error.type` holds the exit code of its tool or background command, else the journal's word for the failure, such as a gate's `timed_out`, else `_OTHER`.
Nothing is exported until a signal is selected; a run never exports its own events.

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

- With `web.metrics_route = true` (default: `false`), `agent6 web` serves fresh hub-session metrics at `/metrics` only with `Authorization: Bearer <web-secret>` (Prometheus `authorization.credentials`), never a cookie or browser sign-in token.
- A session's meter keeps 64 distinct values per free label, such as model, provider or tool, and groups further values under `other`.
  An export that merges sessions can include more than 64 values per label.
- A cursor per endpoint and session keeps a re-run from re-sending delivered spans and log records; the metrics reading is always the whole cumulative snapshot, and the Prometheus file is rewritten whole.
- A model-call span identifies the caller with the `agent6.actor` attribute.
  Metadata capture identifies a reviewer by role and, for a panel call, by index.
  Content capture exports up to 1,024 characters of the reviewer's actor, including the focus.
- The default `capture = "metadata"` exports outcomes, counts, timings and the journal's ids, never the task, arguments, outputs or diffs; `capture = "content"` adds the capped excerpts `telemetry.capture` lists ([config](config.md#telemetry)).
- `--follow` posts what it holds every five seconds while events arrive and once more on Ctrl-C; a live run's unfinished work is sent when the run finishes it, not at the export's end.
  A crashed run's unfinished work, or a background command whose end was not recorded, is sent once, marked incomplete.
- A request the collector answers with 429, 502, 503 or 504 is tried three times with backoff; a third failure or any other refusal turns the request's signal off for that export; the command names it (with `--follow`, when it happens) and exits 1.
  The other signals continue.
- `agent6_cost_usd_total` sums the reported or estimated cost of each session's own calls.
  A child contributes its calls through its own journal.
  Account credit declines affect the USD cap but do not count as call costs.
  A record with only a mixed USD total contributes no cost to this metric.
- `agent6_cost_partial` is 1 when that sum is a floor: a session's newest budget reading, or a machine attempt's booked spend, says some spend is unpriced.
- `agent6_plan_observed_points_total` counts the plan-window movement a run observed, which is the account's whole window; it is not this run's billing.
  Sessions that ran at the same time, a parent and its children among them, each count the movement they saw.
- `agent6_plan_used_ratio` carries a `provider` label: each provider's latest reading is its own series.
  Within a session and across merged sessions, it keeps the reading agent6 received last.

## Other commands

```text
agent6 check [section]                               # sandbox (isolation, host program paths, boundaries, probes), config (provider keys), MCP, verify
agent6 init [--yes] [--ecosystem E]                  # the setup wizard: per-repo config, verify command, AGENTS.md
agent6 memory add|list|show|remove                   # the index renders each fact's first non-empty line
agent6 memory list --json                           # prints a JSON array with name, first_line, written_by, written_at, edited_by, edited_at, reads and last_read_by (unknown provenance is null).
agent6 memory show NAME --json                      # prints that fact's object from memory list --json.
agent6 memory decisions                              # the operator rulings the harness recorded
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

`agent6 init` detects Go (`go.mod`), Node, Python and Rust manifests for its AGENTS.md advice.
`--ecosystem go|node|py|rust` overrides that choice, not verify inference.

See [workspace state transfer](usage.md#carry-your-state-with-the-workspace) for pack contents and conflict handling.
See [repo memory](security.md#3-file-access) for the distinction between facts and rules.

`agent6 connect mcp.NAME` [signs in to a `url` MCP server](mcp.md#sign-in-to-a-server).
It exits `0` when signed in, signed out, or when the server asks for no sign-in; `1` when the sign-in was declined or failed, or the tool listing after it failed (the sign-in stays); `2` on a refusal before anything is dialled.

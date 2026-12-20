# Workflows

A workflow is a TOML state machine that combines agent runs, sandboxed commands, timed waits, and branches.
The `agent6 machine` subcommands run it: `list`, `create`, `check`, `test`, `graph`, `run`, `status`, `poke`, `stop`, and `replay` ([CLI surface](#cli-surface)).
It changes neither the security model nor the tool surface [AGENTS.md](https://github.com/agent6-dev/agent6/blob/master/AGENTS.md) binds; [Security considerations](#security-considerations) records how each invariant holds.

## A first workflow

`code-fixer.asm.toml` is the loop the [Terminal UI guide](terminal.md#watching-a-state-machine) records: an agent state edits the repository until a failing check passes, a tool state re-runs the check, and a branch routes on the result until it is green or the attempt budget is spent.

```toml
machine = "code-fixer"
version = 1
initial = "attempt"

# A real coding loop as a state machine, for the docs demo: an `agent` state
# (mode="run") edits the repo to make a failing check pass, a `tool` state
# verifies with a stdlib-only checker, and a `branch` loops until green or the
# attempt budget is spent. The agent does the work inside one state; the operator
# owns the control flow. The agent state inherits the operator's worker model.

[budget]
max_transitions = 40
max_usd = 4.0

[vars.operator]
max_attempts = { type = "int", value = 4 }

[vars.code]
attempts = { type = "int", default = 0 }  # the count scripts/bump.py prints
check    = { type = "verify_result", default = { passed = false, summary = "" } }  # scripts/verify.py

[vars.agent]
report = { type = "fix_report" }  # the agent's finish_session payload

[schemas.verify_result]
passed  = "bool"
summary = "str"

[schemas.fix_report]
changed   = { type = "bool" }
rationale = { type = "str", optional = true }

[states.attempt]
kind = "agent"
mode = "run"                    # edit + verify + commit tools (not the default read-only)
prompt = """
A test in this repository is failing. Run the check to see the failure:
    python3 scripts/verify.py
It prints a JSON line with "passed" and "summary". The bug is in the SOURCE
module under the repo root (do not edit anything under scripts/ or the test
harness). Fix the source so the check passes, then re-run scripts/verify.py to
confirm. When the check reports passed=true, call finish_session with
{changed: true, rationale: "<one line on what you fixed>"}.
"""
output = "report"
timeout_s = 600
on = { ok = "verify", failed = "verify", budget_exhausted = "giveup", timeout = "verify" }

[states.attempt.config.budget]
max_tokens_fallback = 200000

[states.verify]
kind = "tool"
# Runs in the machine's own tree (a fresh clone at the chain tip), so it sees
# the run state's committed fix; the operator's checkout is never touched.
command = ["python3", "scripts/verify.py"]
output = "check"
timeout_s = 120
on = { ok = "route", nonzero = "route", timeout = "giveup" }

[states.route]
kind = "branch"
when = [
  { if = "check.passed",             goto = "success" },
  { if = "attempts >= max_attempts", goto = "giveup"  },
  { else = true,                     goto = "bump"    },
]

[states.bump]
kind = "tool"
command = ["python3", "scripts/bump.py", "{{ attempts }}"]
output = "attempts"
timeout_s = 30
on = { ok = "attempt", nonzero = "giveup", timeout = "giveup" }

[states.success]
kind   = "terminal"
status = "ok"
reason = "check passes"

[states.giveup]
kind   = "terminal"
status = "failed"
reason = "could not make the check pass within the attempt budget"
```

Its graph, as `agent6 machine graph` draws it:

```mermaid
stateDiagram-v2
    [*] --> attempt
    attempt --> verify: ok
    attempt --> verify: failed
    attempt --> giveup: budget_exhausted
    attempt --> verify: timeout
    verify --> route: ok
    verify --> route: nonzero
    verify --> giveup: timeout
    route --> success: check.passed
    route --> giveup: attempts >= max_attempts
    route --> bump: else
    bump --> attempt: ok
    bump --> giveup: nonzero
    bump --> giveup: timeout
    success --> [*]
    giveup --> [*]
```

The complete bundle, the definition with the two scripts it calls (`scripts/verify.py`, `scripts/bump.py`), is under [docs/screenshots/seed/machine-repo](https://github.com/agent6-dev/agent6/tree/master/docs/screenshots/seed/machine-repo).
Copy it into a repository, review it and commit it: `machine run` reads a definition inside a repository, and the scripts it names, from the committed tree.
Or [install it](#installed-machines) once and run it by name in any repository.

```sh
agent6 machine check code-fixer.asm.toml    # the format, the names and the schemas
agent6 machine graph code-fixer.asm.toml    # the states and transitions as a diagram
agent6 machine run code-fixer.asm.toml      # start an instance; status, poke and stop follow it
```

The rest of this page is the reference.

---

## Non-goals

- Not a general programming language
    - the branch/predicate grammar is non-Turing-complete: no loops inside a predicate, no arbitrary code
    - loops exist only as graph edges
- Not a distributed scheduler
    - one supervisor process per machine (systemd / cron-friendly), each `agent` state a child process; restartable
    - one active state at a time; compose by running independent machines
- Not a new network surface
    - anything that talks to the outside world is a *tool*, gated by the existing audit rules
- Not run unreviewed
    - `machine create` may draft a machine; in a repository `machine run` refuses the draft until the operator commits it

---

## The format

A machine is a single TOML file, suffix `.asm.toml` ("agent6 state machine").

> **Naming.** `load_machine` accepts any path; shell completion globs `*.asm.toml`.

### Top-level shape

```toml
machine = "item-classifier"                # stable id, 1 to 64 of a-z, 0-9 and single hyphens; names the instance dir
version = 1                                # schema version
initial = "poll"                           # name of the entry state

[budget]                  # required; max_transitions always binds
max_usd         = 25.0    # optional cap on metered spend
max_transitions = 100000  # hard stop on total edges taken (runaway guard)

[vars.operator]           # written at author time; immutable at runtime
inbox_dir = { type = "str", value = "/srv/inbox" }
poll_secs = { type = "int", value = 300 }

[vars.code]               # written by a tool state's output
scan = { type = "scan_result", default = { pending = [], cursor = "" } }  # a [schemas.*] record type

[vars.agent]              # written by an agent state's output
verdict = { type = "classification" }  # a [schemas.*] record type; no value until a state writes it

[schemas.<name>]          # named record types; see Record schemas
...

[states.<name>]           # one table per state; see State kinds
...
```

### Variables and write permissions

The key/value store is split into three subtables, named by who may write each variable.

| subtable          | written by                                        | mutability        | declared with | example |
|-------------------|---------------------------------------------------|-------------------|---------------|---------|
| `[vars.operator]` | the human, at author time                         | immutable at runtime | `value`    | `inbox_dir`, `poll_secs`, thresholds, an API base |
| `[vars.code]`     | a `tool` state's [`output`](#outputs)               | mutable (deterministic) | `default` (optional) | `scan` (a `[schemas.*]` record) |
| `[vars.agent]`    | an `agent` state's [`output`](#outputs), its validated `finish_session` result | mutable (LLM)     | `default` (optional) | `verdict` (a `[schemas.*]` record) |

A `[vars.code]` or `[vars.agent]` variable without a `default` has no value until a state writes it.
`machine check` refuses a state that reads it when some path from `initial` reaches that state without a write, and names that path:

- a state writes its `output` on `ok` only, so a `failed` or `nonzero` edge passes the variable on unwritten
- a reference in a `notify`, `prompt`, `command`, `delay_s`, `until`, `if` or `reason` is a read; a reference inside `has()` is not, nor is one after `has()` of the same variable in one `and` (`has(verdict) and verdict.label == "bug"`) or after `not has()` of it in one `or`

Allowed types (all three subtables): `str`, `int`, `float` (finite: `nan` and `inf` refuse), `bool`, `list[<scalar>]`, `json`, and any **named record type** declared in `[schemas.*]` (see [Record schemas](#record-schemas-schemas)).
The two structured types differ on one axis, **navigability**:

- `json` is an **opaque** blob: read or written wholesale only
    - passable to a tool/agent (`{{ x | json }}`) or written whole as an output, never dotted (`x.key` on `json` is a load-time error)
    - use it only when the machine never inspects the value's internals
- a **record type** (e.g. `classification`) is **navigable**
    - every `.field` read in a predicate or template checks against the schema at `machine check` time

### State kinds

Every state has a `kind`.

| kind       | what it does                                              | outcome labels (edges)               |
|------------|-----------------------------------------------------------|--------------------------------------|
| `agent`    | runs one agent6 loop (a `Harness`) on a prompt           | `ok` · `failed` · `budget_exhausted` · `timeout` |
| `tool`     | one sandboxed command via `run_in_jail`                   | `ok` · `nonzero` · `timeout`         |
| `wait`     | sleeps until a wall-clock tick or an external signal      | `tick` · `signal`                    |
| `branch`   | pure predicate over the blackboard → next state           | (chooses a `goto` directly)          |
| `terminal` | ends the machine                                          | (none; absorbing)                    |

- outcome labels are a fixed enum per kind, produced deterministically by the state executor
- a non-terminal, non-branch state declares `on = { ... }` mapping *every* label its kind can emit to a target; an omitted label is a load error

#### `agent`

```toml
[states.classify]
kind   = "agent"
prompt = """
Classify the item at path {{ scan.cursor }}.
Call finish_session with JSON {label, confidence}.
"""
output = "verdict"                  # a [vars.agent] record; its schema is the finish contract
timeout_s = 600
on = { ok = "route", failed = "poll", timeout = "poll", budget_exhausted = "halt" }

# mode = "read_only"                   # "read_only" (default, read-only) | "run"
# config.budget.max_usd = 1.5      # this state's metered-spend cap

# [states.classify.config.models.default]  # this state's baseline for all roles
# model = "anthropic/claude-haiku-4-5"
# effort = "high"                  # off | low | medium | high | xhigh | max
# temperature = 0.2

# [states.classify.config.budget]
# max_tokens_fallback = 100000     # this slice's unmetered-token cap (-1/0/>0)

# [states.classify.config.harness] # any other config key, for this state only
# max_turns = 20
```

An `agent` state spins up a normal agent6 run: its own transcript, budget slice, jail.

- its only control-flow signal is the outcome label
- its structured product is the `finish_session` result, which fills its [`output`](#outputs) variable
    - the state's task states the contract (the variable's schema rendered field by field)
    - the loop refuses a non-conforming `finish_session` with the problems, so the model retries in-run; the engine's own check of the recorded result stays the authority
- the LLM cannot pick the next state; it fills the variable a downstream `branch` reads

`mode` chooses the tool surface.

- `"read_only"` (default): a read-only, structured-output loop: the read and navigation tools (`read_file`, `list_dir`, `outline`, `find_definition`, `find_references`) plus `finish_session`; the same `read_only` session kind a child runs under a conversation contract, driven here by the machine agent inside the instance
    - The state gets no repository rules in its system prompt or on a path tool's first touch.
- `"run"`: coding work (edit + verify tools and the auto-commit), as `agent6 run` has

Where a run state's commits go:

- each run state executes in a fresh clone (the `--parallel` child mechanism, `[git.worktree].base_dir` cache) checked out at the machine chain's tip
- run states require `git.commit_per_turn = true`: the committed chain is the only path out of a clone
- at the end of each state, agent6 fast-forwards the visible `agent6/machine-<id>` branch to include the state's commits without touching your checkout
- merge the branch when you want the work (the run's ending names it and the `git merge` line)
- the hub's machine card shows supervision state only
- configured reviewers use the shared child executor; a machine state cannot claim a child worker's authority without that worker's matching private launch, and a reviewer cannot schedule another panel
- agent6 removes the state's clone after importing its commits; a failed import keeps the clone
- `sessions prune` sweeps leftover `machine-*/state-*` clones when their chain tips are reachable in the origin
  A live machine or unreachable work keeps the group, with a note.
- the chain ref (`refs/agent6/machine-<id>/head`) and visible branch (`agent6/machine-<id>`) outlive the instance dir
    - a fresh instance refuses while either tip is not in HEAD, naming the merge and delete remedies
    - once HEAD contains both tips, it drops any chain ref and starts from HEAD
    - a branch left without its chain ref must also be merged or discarded before a fresh instance starts
- a machine with run states works its own tree everywhere: `tool` and read-only agent states also run in fresh clones at the chain tip
    - setup comes from `[git.worktree].setup_command`, else the AGENTS.md block at `machine.begin.base_commit` (the commit the machine started from), never the writable chain tip
    - setup runs per tool call and gets the state's `timeout_s` before the tool receives its own `timeout_s`
    - each clone runs the [setup command](usage.md#worktrees) before the state executes; setup output tails, argv, exit code and duration are recorded as `worktree.setup` events in the instance's `states/<seq>-<state>/logs.jsonl`, bounded by `machine.keep_state_logs`
    - a failed setup command takes the tool state's `nonzero` edge (`timeout` for a timed-out setup); clone or jail host failures abort the machine instead
    - an agent state's failed setup command takes its `failed` edge (reason `setup_command_failed`)
    - [setup approval policy](security.md#4-commands-and-environment) is checked at preflight
    - setup runs under the tool state's network with none of its `pass_env` ([security](security.md#11-state-machines))
- a `tool` state's tree writes are scratch, discarded with its clone; durable output goes to the blackboard or `$AGENT6_MACHINE_DATA_DIR`
- a machine with no run states runs its tool states in your checkout
- states are sequential continuations of the branch (each starts from the previous state's tree); children are parallel alternatives cut at base
- `machine run` resolves a git commit identity up front (`[git.commit]`, the `GIT_COMMITTER_*` variables or the repo's git config) and hands it to each run state as its `[git.commit]`, so the state's commits and a jailed `git commit` carry it

`run_command` in a `mode = "run"` state is gated by `sandbox.run_commands`:

- under the default `ask`, a session approval covers later agent states in the same machine until it stops or ends, including across `--exit-on-wait`
- `AGENT6_DETACHED_AWAY=approve` grants [unanswered scopes](security.md#6-approvals), never hosts
- a machine spawned from the web or TUI hub parks questions and approvals without a standing answer for the front-end (`AGENT6_DETACHED_AWAY=wait`)
- without a standing answer, a front-end or `wait`, the machine auto-denies the call (`machine run` warns up front)
- grant per invocation with `--auto-approve` or `AGENT6_AUTO_APPROVE=1` (ask upgrades to allow; a configured `deny` stays deny), or set `sandbox.run_commands = "allow"` in the repo config
- `--no-commands` or `AGENT6_NO_COMMANDS=1` withholds every command tool
- an overlay cannot grant it: a `sandbox` key is never wider than your own config ([Machine config overlay](#machine-config-overlay-config))
- edits and the auto-commit need no approval; `run_verify_command` and the `harness.verify.when` certification share the same gate: prefer `tool` states over shelling out

The state's `config` table tunes how that loop runs.

- `[states.<name>.config.models.default]` supplies the required baseline (`model = "provider/model"`, `effort`, `temperature`).
- `[states.<name>.config.models.<role>]` overrides any of `worker`, `planner`, `reviewer` or `helper`, field by field.
  Agent states run the worker role.
  They use `compaction.summarizer` only when the endpoint does not write summaries.
  Agent states have no task graph, so [task-start clears](usage.md#compaction) do not run.
- Legacy state-level `model`, `effort` and `temperature` keys refuse with a remedy pointing to `config.models.default`.
- `[states.<name>.config.budget]` sets `max_tokens_fallback`; most other config keys work the same way.
- a key the table leaves out falls back through the effective config ([Machine config overlay](#machine-config-overlay-config))
- `config.budget.max_usd` bounds this state. The machine's remaining budget also applies.
- secrets are never expressed here, only a `provider` name that must exist in the effective config

#### `tool`

```toml
[states.scan]
kind = "tool"
command = ["scan-inbox", "--dir", "{{ inbox_dir }}", "--since", "{{ scan.cursor }}"]
output = "scan"                        # stdout: one JSON value of type scan_result
timeout_s = 60
on = { ok = "have_items", nonzero = "poll", timeout = "poll" }
```

A single command, argv-style (never a shell string), through the existing `run_in_jail`.

- `nonzero` is any non-zero exit
- with an [`output`](#outputs), stdout is one JSON value that fills that variable; without one, stdout is journaled but not read
- a `list`-typed value spliced as a bare argv element (`"{{ scan.pending }}"`) expands to one argument per element, and an empty list contributes no argument at all ([Templating and list-splicing](#templating-and-list-splicing))
- `scan-inbox` is an illustrative stand-in: a `tool` state runs whatever audited command the operator names

**Network.**

- a state's network is `sandbox.network` in its own `config` table ([Machine config overlay](#machine-config-overlay-config)), for a `tool` and an `agent` state alike
    - `host`: the host network, refused unless your own `sandbox.network` resolves to it
    - `session`: a network of its own, refused below `full` `sandbox.isolation`
    - `listed`: as `session`, plus https to `sandbox.hosts` and the hosts the state's operator allows, through agent6's proxy for an `agent` state's commands; a `tool` state's network has no proxy
    - `auto` (default): its own where the host can give one, the host's with a warning where it cannot
- a `tool` state's network is never shared with another state: its processes die with the state
- the machine's `[config.sandbox] network = "session"` keeps every state's commands offline; one state sets `host` back:

```toml
# your config, or a --config FILE for this machine: the ceiling
[sandbox]
network = "host"

# the machine file
[config.sandbox]
network = "session"                 # each state's commands offline unless overridden

[states.fetch.config.sandbox]
network = "host"                    # except this reviewed tool
```

- a `tool` command is fixed and operator-reviewed; `host` on an `agent` state gives the model's own commands the host network

**Secrets.** A `tool` state receives a secret through `pass_env`: [Secrets](#secrets).

**Script bundles.** A machine is a bundle: the `.asm.toml` plus an optional sibling `scripts/` of operator-reviewed helpers (the kind `machine create` may draft).

- a `tool` references one by a relative path starting `scripts/` (`command = ["bash", "scripts/fetch.sh"]`), which names the bundle's own `scripts/`; every other relative path resolves against the jail's cwd, the directory you run `agent6` from
    - for a bundle outside that directory, agent6 names the script by its full path, and the `tool` state's jail reads the bundle's `scripts/` alone, read-only
    - the run refuses to start when that `scripts/` overlaps a place a state of the machine can write: a `sandbox.extra_write_paths` entry, host `/tmp` below `full` `sandbox.isolation`, the jail's persistent HOME, or the instance's `data/`
    - the run refuses to start when that `scripts/` lies inside a `sandbox.hide_paths` entry, as for every grant
- a bare binary in `command[0]` resolves against the jail PATH (the set `machine check` probes and `run_command` uses), never the host `PATH`; absolute paths for anything elsewhere
- `machine check` validates the bundle: `scripts/` resolves to a folder inside it, and every entry and static command reference resolves inside `scripts/` (escaping symlinks rejected)
- the bundle is read-only in every jail, so a tool or agent cannot rewrite its own machine logic mid-run
    - under `partial` `sandbox.isolation`, a jailed command also cannot create a new top-level entry in a workspace that holds the bundle, so a tool writes its output to `$AGENT6_MACHINE_DATA_DIR`

Cross-iteration persistence: `$AGENT6_MACHINE_DATA_DIR`.

- a per-machine writable dir under the per-repo state dir (`<state-dir>/machines/<id>/data/`, out of the workspace), RW in every tool jail

#### `wait`

```toml
[states.poll]
kind = "wait"
delay_s = "{{ poll_secs }}"   # at most one of: delay_s | until
on = { tick = "scan", signal = "scan" }
```

A `wait` keeps a machine running for a long time without spending CPU or tokens.

- at most one of `delay_s` or `until` (an absolute ISO-8601 instant); both is a load error
- `delay_s` is a one-shot delay from state entry, in positive integer seconds (a bare integer, a string, or a template)
- a wait repeats only when the graph returns to that state
- on entry the engine persists the absolute next-wake instant (`wait.json`) before sleeping and journals it on the `WaitFact` after the wake: replay re-reads it and never sleeps
- resume reuses the persisted deadline instead of restarting the delay
- without `--exit-on-wait` the engine blocks in-process until the instant or an external `signal` (a file/IPC poke)

**Wait-forever (no timer).** Declare *zero* timers to park indefinitely until an operator `signal` poke:

```toml
[states.park]
kind = "wait"
on = { signal = "handle" }        # no timer: a forever wait declares `signal`
```

- a no-timer wait can never `tick`: it declares only `signal` (a `tick` edge is a load error, unreachable)
- under `--exit-on-wait` the engine persists a signal-only pending wait (no wake instant) and resumes on the first `machine run` after a poke

**Poke payloads.** `agent6 machine poke <id> [--data <json> | --message <text>]` carries an optional payload to the waking `wait`.

- one signal pending at a time: a second poke replaces the first, payload included
- the payload is journaled on the `signal` `WaitFact` (replay-safe) and materialized to `$AGENT6_MACHINE_DATA_DIR/poke.json` for the next `tool`
- a `wait` has no `output`: a `tool` reads `poke.json` and prints what a later `branch` needs as its own output

#### `branch`

```toml
[states.route]
kind = "branch"
when = [
  { if = "verdict.label == 'urgent' and verdict.confidence >= 0.7", goto = "record" },
  { else = true, goto = "poll" },
]
```

- `when` is ordered; the first matching `if` wins; a final `else = true` is required (total function, no stuck state)
- the predicate grammar is restricted and non-Turing-complete ([Execution semantics](#execution-semantics)): comparisons, `and`/`or`/`not`, membership, `len()`, `has()`, literals, blackboard references
- comparisons between two known scalar types require the same type; `int` versus `str`, `bool` or `float` fails at load
  JSON and unknown operand types keep their runtime checks.
- `has()` tests presence: the guard an `optional` record field needs before a read (`has(out.score) and out.score > 0` is safe; `and` short-circuits)

#### `terminal`

```toml
[states.halt]
kind   = "terminal"
status = "failed"        # "ok" | "failed"
reason = "machine budget exhausted"
```

- absorbing: emits `machine.end` and returns control to the CLI
- a machine may have many terminal states (success and failure variants)
- `reason` is a blackboard template, as `notify` is: `reason = "stopped after {{ count }} items"` is rendered when the machine ends, and `machine check` validates its references
    - a reference that cannot render at the end (an absent optional field) leaves the template in the reason with the error beside it; the status stands

#### `notify` (any state)

Any state may carry an optional `notify`, a templated message emitted on entry:

```toml
[states.escalate]
kind = "wait"
notify = "needs a human: {{ reason }}"        # or a table with a level
on = { signal = "resume" }

[states.done]
kind = "terminal"
notify = { message = "run finished", level = "info" }   # info | warn | error
status = "ok"
reason = "done"
```

- entering the state journals a `machine.notify` event (message + level) and fires the operator notify hook
- presentation only: no edge, no control-flow effect, no blackboard write
- `machine.end` is also a notify trigger, so a terminal need not set `notify` to be surfaced
- the message is a blackboard template, checked at `machine check`
- a `wait` state emits once per park
    - a resume that re-enters mid-park does not page the operator again
    - every other state kind re-emits on a resume that re-enters it

Two channels render it; agent6 owns no push infrastructure:

- device-present front-ends (`agent6 web`, the TUI watch screen, `agent6 attach`): an ephemeral notification
- out-of-band: `[notify].on_event` ([config.md](config.md#notify-optional)), an operator argv on the host, outside the jail, on every `machine.notify` and `machine.end` (fan out to ntfy/Pushover/email/Telegram)

### Outputs

A `tool` or `agent` state names the one variable its output fills: `output = "<variable>"`.

```toml
[vars.code]
check = { type = "verify_result", default = { passed = false, summary = "" } }

[states.verify]
kind    = "tool"
command = ["python3", "scripts/verify.py"]
output  = "check"
timeout_s = 120
on = { ok = "route", nonzero = "route", timeout = "giveup" }
```

- `output` is optional on a `tool` state and required on an `agent` state; `wait`, `branch` and `terminal` states take none
- the variable's declared type is the output's type
    - a `tool` prints one JSON value of that type on stdout: an object for a record, `3` for an `int`, `"text"` for a `str`, `["a", "b"]` for a `list[str]`, any value for `json`
    - an `agent` state's variable is a record, and its schema is the `finish_session` contract
- a record output, from a tool's stdout or an agent's `finish_session` result alike, carries every required field and no field its schema does not declare, with enums and nested records checked the same way
- the output is written on `ok` only: every other label leaves the blackboard as it was
- an output that is not JSON or does not fit its type halts the machine at a `tool` state; an `agent` state's loop refuses that `finish_session` in-run, so the model retries
- an output nested more than 100 levels deep is refused the same way, and `machine poke` refuses such a payload: the journal reads back at most 198 levels
- the ownership wall: a `tool` state's output is a `[vars.code]` variable and an `agent` state's a `[vars.agent]` one; a `[vars.operator]` or undeclared variable is a load error
- several states may name the same variable, as a retry loop does
- a later state reads the output whole (`{{ check | json }}`) or by field (`check.passed`); `machine check` checks each field against the schema, so `check.pased` is a load error

A state writes one variable. When a step yields more than that one value:

- for several values, make the output a record and read the fields you need
- for a literal on success, a copy of another variable or a field turned into a string, the script prints it, or the template that reads the value builds it (`"run {{ check.summary }}"`)

### Secrets

A secret is never an output and never printed.

- every output is written as plain text to the instance's `journal.jsonl` and `snapshots/`, and `agent6 machine status` prints the blackboard
- a `tool` state's stdout and stderr are journaled whether or not it names an `output`
    - `machine run` shows jail launcher warnings even when the command succeeds and keeps them in the recorded stderr
- a jailed command cannot read the journal or snapshots under `full` or `partial` `sandbox.isolation`; under `none` nothing hides them
- a state also passes a value to a later state through the data dir, the jail's `HOME` or a commit ([security](security.md#11-state-machines))
- a `tool` state gets a secret through `pass_env`, or fetches it inside the one script that uses it
    - `pass_env = ["X_TOKEN"]` names the environment variables its jailed command receives from the operator's environment
    - only names the operator lists in `[machine].pass_env` reach a jail (global/repo config or `--config FILE`, never the machine overlay)
    - a state naming one not listed refuses the run at startup, naming the variable
    - a provider's `api_key_env` and `AGENT6_WEB_SECRET` are never allowed there, as for an MCP server's `pass_env`

### Templating and list-splicing

Strings may contain `{{ ... }}` interpolations.
The templated fields are an agent's `prompt`, each element of a tool's `command`, a wait's `delay_s` and `until`, any state's `notify` message, and a terminal's `reason`; every other string is literal.

- an interpolation is one reference plus at most one filter, nothing more
- anything richer belongs in a `branch` predicate (itself restricted)

There are two filters, both zero-argument:

| filter | applies to | result |
|--------|------------|--------|
| `len`  | `str`, `list`, or a `json`/record container | the integer length |
| `json` | any value | compact JSON, object keys sorted (deterministic) |

- no `join` filter: lists reach argv by **splicing** (below)
- an interpolation renders to a string
- a bare `{{ x }}` is legal only for a scalar (`str`/`int`/`float`/`bool`); a bare `list`/`json`/record reference is a load error (apply `json`, or splice a list in argv)

**List-splicing (argv only).**

- a `command` element that is exactly `"{{ listvar }}"` (lone list reference, no filter, no surrounding text) expands to one argv element per item
- an empty list contributes no argument, so the command runs one element shorter: guard it with a `branch` on `len(x)` where that changes the command's meaning
- each element stays a distinct argument, never shell-re-parsed
- filter and reference grammar are validated at `machine check`

### Names, references, and namespaces

The rules for naming, writing, and reading variables.
`agent6 machine check` enforces each one, `machine run` re-checks them, and a violation is a load-time error.

**Identifier grammar.** A *variable name* and a *state name* each match `^[a-z][a-z0-9_]*$` (ASCII snake_case).
TOML quoted/dotted keys that would smuggle other characters (`"last-seen"`, `"a.b"`) are a load error.

**Three owners, one flat reference namespace.** The `[vars.operator]`, `[vars.code]`, and `[vars.agent]` subtables decide *who may write* a variable.
Every variable is referenced everywhere (templates and predicates alike) by its bare name only: `positions`, never `vars.code.positions` and never `code.positions`.

Three consequences, each a `machine check` error:

- **Global uniqueness across owners.** A name is declared in one of the three subtables only.
- **No bare top-level vars.** Every variable must live under one of the three owner subtables.
- **Reserved names.** The bare names `vars`, `operator`, `code`, and `agent` may not be used as variable names.

**Reference grammar (one grammar, used identically in predicates and templates).**

```
ref  := name ("." key)*
name := an identifier declared in one [vars.*] subtable
key  := an identifier (a declared field of a record type)
```

- the first segment is a declared variable; the validator checks it exists
- a `.key` is legal only into a record type ([Record schemas](#record-schemas-schemas)); each segment checks against the schema at load (a misspelled field is a load error)

**State-name namespace.**

- state names are a separate namespace from variables: referenced only by `initial`, `goto`, and `on`, never in predicates or templates (a state and a variable may share a name)
- every `goto`/`on` target names a declared state; every declared state is reachable from `initial` (each a load error otherwise)

### Record schemas (`[schemas.*]`)

A **record type** is a named, field-typed structure declared once under `[schemas.<name>]`.

- used as a variable's `type`: its fields are navigable, and a state's [output](#outputs) into it is validated at the trust boundary
- each entry is `field = "<type>"` or `field = { type = "<type>", ... }`:

```toml
[schemas.classification]
label      = { type = "str", enum = ["urgent", "normal", "spam"] }
confidence = "float"
note       = { type = "str", optional = true }
```

Rules:

| Rule | Behavior |
|---|---|
| **Field types** | `str`, `int`, `float`, `bool`, `list[<scalar>]`, another **schema name** (recursive; cycles are a load error), or `json` (opaque escape hatch; itself not dottable, [The blackboard](#variables-and-write-permissions)) |
| **Required by default** | a field is required unless `optional = true` ([what an output carries](#outputs)). An absent optional field is absent, not null: reading it unguarded is a runtime halt, `has()` is its predicate guard, and `machine test` exercises absence (dry-run synthesizes required fields only) |
| **`enum`** | string fields only; constrains a `str` to a fixed literal list, checked when an output is written |
| **Variable values** | a variable's `value` or `default` sets every required field, because a read sees it until a state writes the variable: a missing field is a load error. A code or agent variable may leave out `default` instead ([Variables](#variables-and-write-permissions)) |

### Machine config overlay (`[config]`)

A machine file may carry a top-level `[config]` table, and each `agent` or `tool` state a `config` table of its own: agent6 config fragments layered on the effective config.

- the stack: defaults < global < repo < `--config FILE` < the machine's `[config]` < the state's `config`
- most knobs `agent6 config show` lists are valid inside either; the refusals are below
- a list replaces the list beneath it, as in every config layer

```toml
[config.harness.verify]
command = ["uv", "run", "pytest", "-q"]

[config.budget]
max_usd = 5.0

[states.review.config.review]       # this state only
when = "verify_fail"
```

Unset keys read straight through to the lower layers, so a machine only states what it wants to change.

**Operator-only keys.** Refused in both tables, each a load-time error:

- `providers.*`, `presets.*`, `mcp.*`, `telemetry.*`, `container.*`, `agent6.preset`, `budget.allow_plan_overage`, `git.run_repo_hooks`, `git.run_repo_drivers`, `git.backend`, `machine.pass_env`, `notify.on_event`, `git.worktree.base_dir`, `harness.prompt.system_prompt_file`, `skills.extra_dirs`
    - endpoints, key-env names, and secrets live in the global/repo config and the secrets store; presets, MCP servers, the container and its host commands, host-argv hooks, host-side read and work dirs, the program agent6's own git runs, and paid credits are operator decisions in the global/repo config
- a state's table also refuses `machine.*`, `harness.parallel.*`, `git.worktree.*` and `git.commit.*`, which are read once for the whole machine: set them in `[config]`

**Budget caps.** A machine or state may lower `budget.max_usd`, `budget.max_tokens_fallback` and `budget.max_plan_points`.
A state may raise its cap back to the operator's limit.
Zero refuses calls on that meter.
`-1` means unlimited and requires an unlimited operator cap.

**Sandbox keys: never wider than your own config.** An overlay may set any `sandbox` key, bounded by your own layers alone (defaults, global, repo, preset, `--config FILE`).

- the machine's `[config.sandbox]` narrows for every state; a state's `config.sandbox` sets its own value, bounded by your config and not by the machine's, so it can widen back up to yours
- `machine check` and `machine run` refuse every wider value before anything runs, one line per table and key, naming the state, the key, its value, yours and the command that grants it

| key | an overlay may set |
|---|---|
| `extra_read_paths`, `extra_write_paths` | paths at or below one of yours, compared by real path (a symlink that leaves your tree is refused); a read entry may sit under your write list |
| `extra_device_paths` | a subset of your list, entry for entry |
| `hosts` | each host or domain must be covered by your list: `.example.org` covers `.docs.example.org`, but `example.org` does not cover `.example.org` |
| `hide_paths` | every entry of yours, or a directory above it, plus more |
| `network`, `isolation` | yours or tighter, compared by what the value resolves to on this host |
| `run_commands` | yours or tighter (`allow`, then `ask`, then `deny`) |
| `protect_git`, `home` | yours, or a tighter value (`on` over `auto` over `off`; `tmp` over `auto` over `cache`); `protect_git` is compared by what it resolves to, so `git.control = "model"` under your `auto` is wider |
| `memory_limit_mib` | a cap no larger than yours; any value when you set none |

```toml
# your config: the ceiling
[sandbox]
extra_read_paths  = ["/srv/inbox"]
extra_write_paths = ["/srv/outbox"]

# the machine file
[config.sandbox]                    # narrow for every state
extra_read_paths  = []
extra_write_paths = []

[states.scan.config.sandbox]        # only this state reads the inbox
extra_read_paths = ["/srv/inbox"]
```

- the ceiling is your regular config, so a grant a state needs is a grant a plain run under that config gets too; `agent6 --config ops.toml machine run <file>` keeps it to the machine
- a machine file that narrows nothing gets your sandbox in every state, as a plain run does
- a grant bounds what a state touches directly, not what it passes on to later states ([security](security.md#11-state-machines))
- a state's grant below a folder in your write grants is refused, exists or not: a state writing there can replace it with a link; grant the folder itself instead
- the configs are resolved when `machine run` starts and hold until it exits

---

## Execution semantics

A workflow routes on its recorded step outcome.
Within a run, [a task dispatched to a child](usage.md#the-parallel-tool) stays open for the parent's model to mark from the report; with no parent model, agent6 marks it.
A work task holds its node from acceptance through settlement, including while its children wait.
A `queued` child becomes `starting` when the parent records submission, before the spawner starts the watch.
A parent stop, budget exhaustion or execution end closes admission.
Waiting children end as `never_started` with the cause.
A cancelled continuation restores the earlier result.
Resume reconciles the interrupted records without launching waiting children.
`agent6 stop` writes the parent's [stop request](formats.md#execution-stop), then each live descendant's request before waiting for any of them.
It refuses a stop for a worker whose record names no execution.
Each request names one execution, including in an agent state.
The execution keeps the strongest urgency it has seen and the first count of live descendants.
A resume ignores the previous execution's request.
The command reports each failed write.
With `--after-turn`, the parent waits for a running child's turn even if its own turn ends first.
A later immediate stop or a forced shutdown can interrupt that wait.
Closing without a pending parent stop requests an immediate stop, as can a deadline or budget limit.
Before a child reports its start, even a deferred stop can end its process.
When the parent can read the child's `session.stop`, it takes the end from that event, even if it had to signal the child.
The dispatch records an import failure separately in `import_error`.
When the parent closes with finished work still to merge, it leaves the dispatch in `settling` for resume.

### The engine as a pure reducer

```
load(file) -> Machine            # pydantic, extra=forbid, frozen
blackboard = Machine.initial_vars()
state = Machine.initial
while state is not terminal:
    observed = observe(state, blackboard)    # tool, agent or wait; no observation for a branch
    label, goto, fact = next_state(state, blackboard, observed)
    updated = reduce(blackboard, fact)       # a fact that cannot reduce halts
    journal.append(step(state, label, goto, fact))
    state, blackboard = goto, updated
    snapshot(state, blackboard)
```

Replay checks the recorded route with the same `next_state` before applying `reduce`.

### Determinism guarantees and the predicate evaluator

- Branch edges are pure functions of the blackboard; the blackboard is a pure function of journaled events; no branch depends on un-logged state
- The predicate evaluator is a hand-written recursive walk over a small AST
    - `ast.parse(..., mode="eval")`, then a strict node allow-list: `Compare`, `BoolOp` (`and`, `or`), `UnaryOp` (`not`, `-`, `+`), `Name`, `Constant`, `List` and `Tuple` literals of constants, and a fixed-name `Call` list
    - `Attribute` is reinterpreted as record data navigation, never Python attribute access
    - anything outside the allow-list raises at `machine check`
    - it parses but never calls `eval`, `exec`, or `getattr`; an undeclared `Name` is a load error
- Wall-clock, randomness, and external reads are captured as facts
    - `agent6 machine replay <machine-id>` feeds the recorded facts instead of touching the world: a completed run replays to the identical path offline

### Persistence layout

Mirrors the per-run layout under the per-repo state dir, out of the workspace:

```
<state-dir>/machines/<machine-id>/
  machine.asm.toml           # the exact source the run started from (replay, status)
  scripts/                   # the bundle's scripts the run started from
  journal.jsonl              # append-only, fsync'd, one event per line
  snapshots/<n>.json         # blackboard + current state, atomic temp+rename
  agent_transcripts/<utc-iso>-<seq>.json  # one request/response per file
  states/<seq>-<state>/logs.jsonl  # per-execution event stream (model.*/tool.*),
                                   #   the watchable live view; pruned to recent;
                                   #   <seq> is four digits: 0003-classify
  states/<seq>-<state>/worker.pid  # that execution's worker; stale once it exits
  states/<seq>-<state>/approvals/, questions/  # that execution's answer bridge
                                   #   (`<id>.answer` from a front-end), steer files beside them
  data/                      # writable scratch ($AGENT6_MACHINE_DATA_DIR)
  machine.lock               # single-writer guard (one process per machine)
  worker.pid                 # the live worker; absent or stale once it exits
  wait.json                  # the armed wait (state, seq, next wake), written before a
                             #   wait sleeps or parks, cleared when it fires
  signal                     # a poke awaiting the wait's next check (payload inside)
  signal.consuming           # a claimed poke, until the wake's step is acked
  stop                       # a stop request awaiting the next transition boundary
  frontends/<pid>            # live front-end claims (a TUI or web watcher)
  approvals/away.mode        # a hub-spawned instance's away mode ("wait")
```

- each `agent` state execution emits a `logs.jsonl` stream under `states/<seq>-<state>/`, the events a run emits from `session.start` to `session.stop`: a running machine follows live like a run
- the heavy per-state logs prune to the most recent `keep_state_logs` (default 50); the journal stays the complete transition history

Journal spend is the sum of agent facts in step records, `attempt.spend` records and any unbooked slice in `machine.end`.
The dollar and token fields on `machine.end` carry only an agent slice with no step record, such as an output that did not fit its variable; they are not machine totals.
A normal end records zeros because the steps already booked the spend.

Sizing for long-running machines:

- the journal grows one line per transition; a 10-minute-interval machine makes ~150k transitions a year (3 per idle tick)
    - a `wait` or `branch` line is ~200 B; a `tool` line carries the command's stdout and stderr, each cut to its first and last 4 MiB past 8 MiB; an `agent` line carries its payload
- snapshots keep only the most recent `[machine] keep_snapshots` (default 5, `-1` = all)
    - `machine status` reads the newest readable one, falling back through the retained tail when the newest is corrupt
    - replay and recovery fold the whole journal and never read a snapshot
- the journal has no rotation: archive or delete an instance dir when replay no longer needs it; `[budget] max_transitions` is the primary runaway guard

`agent6 machine run <file> --restart` archives a stopped instance and starts a fresh run:

- the instance directory moves whole to `<state-dir>/<machine-id>.archived-<UTC time>`, beside `machines/`
- the archive name uses the `machine.end` time when present and the current time otherwise
- `machine status`, `machine replay` and the listing read `machines/` only: after a restart they show the fresh run
- the archive keeps its journal and recorded bundle; moved into `machines/` under its archive name, it lists and replays under that name
- a running machine holds its lock and refuses the restart
- a machine restarts once HEAD holds its chain: until then the [fresh-instance refusal](#agent) names the merge and the discard, and the instance stays in place

Keep archives outside `machines/`; renaming an instance inside it still lists the renamed directory.
Moving the directory by hand preserves its journal and recorded bundle, but does not remove a run-mode machine's git chain; a fresh run names any chain work that must be merged or discarded.

### Idempotency and crash recovery

- a state runs, then one fsync'd `StepEvent` records its outcome and fact: the commit point
- the output is checked before the StepEvent writes, so the journal never holds a fact a later `reduce` could not replay
    - a tool's malformed stdout halts the machine loudly
    - an agent's non-conforming `finish_session` is refused in-run, so the model retries; an execution that never conforms lands `failed`, `budget_exhausted` or `timeout` and routes on that edge
- on restart the engine folds the journal and continues from the last StepEvent
    - a journal that does not fit the machine or its own replay refuses the instance (archive the directory to start fresh)
- the crash window is side-effect-done to StepEvent-on-disk: a kill there loses the fact and the step re-runs on resume
- the posture is at-least-once: a `tool` with an external side effect must be idempotent (the examples move a file or write `$AGENT6_MACHINE_DATA_DIR`, so a re-run is a no-op)
- the journal is crash-tolerant: a torn final line drops on read and heals on the next append

---

## Command-session jobs

Command-session jobs retain observed exit codes across status and stop.
An exit code and a descendant cleanup or capture failure can coexist; the host records and displays both.
A lost supervisor channel without a completion response leaves the command outcome unknown, not successful or stopped; an earlier observed exit remains known.
The host persists this lost outcome and the first transport failure, so replay cannot turn it into a running or successful command.
Live output and replay keep any earlier capture failure alongside the loss reason, including when no exit was observed.
Copied log bytes remain available; output not copied before channel loss is unavailable, not evidence of completion.
A read failure after confirmed stop is persisted as a capture error alongside the known exit code and any earlier capture failure.
A host copy failure retries from the last written byte while the capture remains available.
These [job states](architecture.md#jail-job-ownership) are separate from the workflow's terminal states.

## Execution lifecycle observations

- `execution.target` records immutable environment facts separately from job and environment lifecycles.
- The journal's target fold clears the current environment at an execution boundary without matching evidence; the manifest's history cannot supply it.
- Every supervisor response must match the prepared launcher instance and request ID; reconnecting after transport loss creates a new instance, never a continuation of old job ownership.
- `execution.jobs` records `settled` only after the prepared supervisor confirms cleanup; a lost launcher or failed settlement records `unknown`.
- Failed host persistence records `unknown` with its reason; a successful close retry can confirm `settled` for the same prepared target and execution.
- `execution.environment` records `left_running`, `stopped`, `unknown` or `not_applicable`, with its reason and target reference.
- An environment lease (`app/environment_lease.py`) moves through acquire, attach, settle and lost: a run that started the container becomes its owner; every other run attaches as a borrower; a release settles the session's entry; an owner whose container was replaced, or whose worker died, has lost ownership and the lease says so.
- The owner's stop runs only when every borrower released, none ended without releasing, and a stop command is set; attaching grants no stop authority.
- Current local execution records `not_applicable`: agent6 does not manage the host's lifecycle.
- A job-settlement observation grants no environment stop authority and cannot imply that an environment stopped.
- `session.stop` ends the workflow; later teardown observations may follow it in the journal.
- Receipt replay keeps these facts separate: "Run jobs settled" and "Environment left running" can both be true.
- An absent lifecycle observation stays unknown; a successful verification cannot supply it.

## CLI surface

| command                                   | effect                                            |
|-------------------------------------------|---------------------------------------------------|
| `agent6 machine create <task> [-o <file>] [--max-attempts N] [--max-usd USD] [--max-plan-points POINTS] [--max-tokens-fallback N]`| LLM-drafted bundle: `.asm.toml` + every `scripts/...` file + a mock test per script (external seam); output: a draft for operator review + commit ([`machine create`](#machine-create)) |
| `agent6 machine check <file>`             | validate: the `[config]` overlay and every state's `config` against the config schema, their refusals and the sandbox bound; parse; type-check vars; every edge target exists; every state reachable; every `branch` total; names unique across owners, each owned by a subtable; every reference declared; every read of a variable without a `default` after a write on every path; every `output` inside the ownership wall, an agent state's a record; `len()` args and `wait` timings well-typed; the script bundle contained; warnings for script findings (ruff with its own config discovery, the nearest `.ruff.toml`, `ruff.toml` or `pyproject.toml` `[tool.ruff]` above the bundle; pyrefly with its `strict` preset and no config file; both in a no-network jail); no execution, no network |
| `agent6 machine test <file> [--blackboard FIXTURE.toml]` | everything `check` validates; the bundle's `scripts/**/*_test.py` mock tests in a no-network jail (`full` `sandbox.isolation` only: elsewhere they count as not run on the verdict line); a pure dry-run (no provider, no clock): per state, synthesize the success fact, push through the real `reduce`, confirm the output fills its variable and the label routes; per `branch`, evaluate each `when` against the declared values, the synthesized output of each variable every path to it writes, and `--blackboard`, print the winning `goto`; the full offline simulation, every seam mocked |
| `agent6 machine graph <file> [--format mermaid\|dot]` | machine diagram; `--format mermaid` (default): `stateDiagram-v2`; `--format dot`: Graphviz DOT for `dot -Tsvg`/`dot -Tpng` and the Graphviz/`xdot` ecosystem; both pure renders of the same validated graph, reachability computed at load |
| `agent6 machine run <file> [--exit-on-wait] [--restart] [--auto-approve\|--no-commands] [--disable-sandbox]` | machine start or resume; lock acquired, loop driven; an ended instance refused (exit 2); `--exit-on-wait`: next wake persisted, exit 0 (status `waiting`) at the first not-ready `wait`, resume by an external scheduler ([a systemd timer or cron](cli.md#scheduled-runs)); `--restart`: any stopped instance [archived](#persistence-layout) and a fresh run started; approval and sandbox flags: same purpose and refusals as the run flags |
| `agent6 machine status <id>`              | current state, blackboard, spend, next wake; read-only |
| `agent6 machine` (`machine list`)         | repo's machines: each instance's status and current state joined with its `.asm.toml`, then the repository's files and the [installed machines](#installed-machines) with no instance run; spec validity per file; read-only |
| `agent6 attach <id>`                       | live instance watcher, same command as for a run; state overview and current state, transitions as they land, active agent state's reasoning from its per-state `logs.jsonl`; read-only, Ctrl-C to stop; `agent6 attach --tui <id>`: watch screen, steer (`s`) for a running agent state as on the web machine page |
| `agent6 machine poke <id> [--data <json>\|--message <text>]` | wake signal for a waiting instance's next check; optional payload for the next `tool` at `$AGENT6_MACHINE_DATA_DIR/poke.json`; journaled, replay-safe |
| `agent6 machine stop <id>`                | park at the next transition boundary through a durable marker; in-flight state completed, fact journaled; sleeping `wait` woken but left armed; no `MachineEnd` journaled, resume with `machine run`; ended/not-running: note and exit 0, no marker; unreadable journal refused; same answers on the web machine page and TUI watch screen (`x`) |
| `agent6 machine replay <id>`              | deterministic journal replay, no world I/O |
| `agent6 machine install <source> [--force]` | [installed machines](#installed-machines): bundles from a `.asm.toml`, a folder or a git repository URL copied to the data dir; nothing run |
| `agent6 machine update [name]`             | installed machines fetched again from their recorded origins; `updated`, `unchanged` or `skipped` per machine |
| `agent6 machine remove <name>`             | an installed machine's folder deleted; each instance keeps the bundle it recorded |
| `agent6 config show/get/set/unset/add/remove/fix --machine-file FILE` | reads and writes of the machine's own `[config]` overlay through the config surfaces; same refusals as hand-edits |

`check`, `test`, `graph` and `run` take the name `agent6 machine` lists or the file's path; an argument with a `/` or a `.` is a path.
A name is looked up among the repository's machine files and the installed ones; a name two files declare refuses, naming both.
Run instance commands from the repo where the instance was started.

`machine run` prints cumulative dollars and input/output tokens when it ends, waits or stops, as `machine status` does.
Its budget preflight judges the agent states' resolved model routes, including inherited roles, not an unused operator default.

`machine create` prints dollars, plan points and input/output tokens summed across all drafting attempts; `--max-usd` and `--max-plan-points` cap those sums, each attempt getting what is left, and `--max-tokens-fallback` caps each attempt as it caps a run.
A leading `~` marks dollar totals that omit unpriced usage; the `run` and `status` summaries do not report subscription-plan usage.

It warns when a `tool` state's binary is not on the jail's PATH.
`check` and `test` print what ruff and pyrefly find in the scripts as warnings under one line that says so.
The findings change neither the exit code nor the verdict line: a machine with an unlinted or untyped script is valid and runnable.
ruff and pyrefly run in a jail with no network, which needs `full` `sandbox.isolation`: at another level a note says the script lint and type check did not run.
The jail shows ruff the scripts and the one config file that governs them: ruff reads no user-level config, and it fails, naming the file, when the governing config extends one elsewhere.
Both checkers are the ones installed beside agent6, else on `PATH`.

`machine test` prints the same jail-PATH warnings and sandbox and environment notes as `check`.
It runs mock tests at the machine's resolved isolation level.
`machine test` runs each `scripts/**/*_test.py` as `python3 <file>`, not through test discovery; a nonzero exit fails the script.
Plain assertions can run at top level; a file using `unittest.TestCase` must call `unittest.main()` after all test definitions, usually under `if __name__ == "__main__":`.
The verdict counts script files that ran and files skipped, not individual test cases.

### `machine create`

Describe a loop in plain language and get a first-cut bundle back.
It is an ordinary agent6 run handed this document's grammar, writing the `.asm.toml` and every `scripts/...` file with `apply_edit` in a drafting workspace of its own.

- The drafting run uses the worker model's configured effort, or `off` when unset.
- `sandbox.run_commands` governs the drafting run: the default (`ask`) requires approval; `deny` withholds command tools
- where `fetch` is available, `sandbox.hosts` lists the hosts it may read without approval (default: none)
- the drafting run starts in its own workspace, under the same sandbox settings as a run

- the workspace is an empty git repo under `[git.worktree].base_dir` (where child clones and fork worktrees live)
    - each turn commits, and a failed create keeps the workspace for the operator to read
- every draft is gated: `machine check`, ruff (the destination's ruff config), pyrefly (`strict`), the `machine test` dry-run, and mock tests in a no-network jail
    - a ruff or pyrefly finding refuses the draft; on a bundle written by hand, `machine check` and `machine test` only warn
    - ruff, pyrefly and the mock tests run under `full` `sandbox.isolation` only: elsewhere agent6 reports them as not run and publishes the draft without them
    - agent6 runs those validators itself between attempts (they need agent6, which no jailed command can reach) and hands the problems back
    - up to `--max-attempts` (default 3); the agent patches the files it wrote
- the result is a draft: `-o <file>` overwrites the file and same-named files in the `scripts/` directory beside it
    - without `-o`, `<name>.asm.toml` in the cwd and its script targets are never clobbered (a collision prints the machine to stdout, exits non-zero)
- for each variable a drafted `tool` state lists in `pass_env` and your `[machine].pass_env` lacks, `create` prints the command that allows it: `agent6 config add machine.pass_env <NAME>`
- each attempt is watchable: a draft dir under the state dir carries the prompt, the transcript, and a `logs.jsonl` the TUI/web follow live
    - the CLI streams in the foreground; the TUI and web start detached and follow the dir
- `create` publishes a draft for review; `machine run` checks for uncommitted bundle pieces inside the cwd's git work tree, including when started from a subdirectory
  Pieces outside that tree skip this review check; a git error warns and continues.

### Installed machines

An installed machine is a bundle in `$XDG_DATA_HOME/agent6/machines/<name>/`, by default `~/.local/share/agent6/machines/`: `machine.asm.toml` and the `scripts/` beside it.
Its install record is `.origin/<name>.toml` beside the folder.
Any repository runs it by name: `agent6 machine run <name>`.

- `agent6 machine install <source> [--force]` takes a `.asm.toml` with the `scripts/` beside it, a folder, or a git repository URL
    - a folder or a clone is read as a repository: the `.asm.toml` files in it and in its `machines/`
    - the copy leaves out every file or folder named `.git` under `scripts/`
    - install runs nothing from the machine: it copies each bundle without following a link, then checks that the copy parses, its types hold, its scripts exist and a start accepts its `[config]` tables; a link or a special file refuses, as does a `machines/` folder that is a link
    - it prints what each machine can do (its states, budget, tool commands, the variables it asks for, the sandbox keys it sets), then `Installed`
    - a name installed already refuses without `--force`, and one refusal installs nothing
- `agent6 machine update [name]` installs again from the recorded origin
    - a password typed into the source URL, and the user of an http(s) URL, serve the install's fetch and are not stored: `update` of such a source reads git's credential helper, or `install --force` takes the URL again
    - a copy edited since install is skipped; `install --force` replaces it
    - it refuses, as install does, an origin where two files declare the name, or where none does and a file does not load
    - an instance started before the update refuses to continue at its next start, since its bundle changed, and names how to archive it
- `agent6 machine remove <name>` deletes the folder and its install record
- while an instance of the machine has a live worker, in any repository, `update`, `remove` and `install --force` refuse and name it: the worker runs the installed `scripts/`
- the folder is named for the machine: a `machine` key that differs from its folder fails `machine check` and the run
- a `tool` state's jail reads the machine's `scripts/`, read-only; an `agent` state's jail sees nothing of the folder
    - under `none` `sandbox.isolation` no jail runs, so nothing holds
- making one by hand: create the folder, copy the file in as `machine.asm.toml` and copy `scripts/` beside it; a folder with no install record works, and `update` skips it

---

## Module boundaries

The layering is `ui → app → harness → tools → sandbox`, with `agent6.machine` a top-level package beside them.

The engine does not import the harness, so the tach graph stays acyclic.

- `engine.drive` takes a `World`; the live one, `LiveWorld`, runs an `agent` state through an `agent_runner` callable (`Callable[[AgentRequest, Path | None], AgentExecResult]`), the path being the per-state event log (`<instance>/states/<seq>-<state>/logs.jsonl`)
- `app/` depends on both packages: it builds that runner (`build_machine_agent_runner` in `app/machine/agent.py`), wires it into the `LiveWorld` in `app/machine/run.py`, and holds the `machine create`/`run` orchestration under `app/machine/`
- `ui/cli` adapts argv and renders

Files:

- `machine/schema.py`: pydantic `MachineSpec`/state/var specs (the parse boundary).
- `machine/semantics.py`: semantic validation and the output check against its variable's type.
- `machine/definite_writes.py`: the variables every path writes before a state, for the read-before-write check and the dry run.
- `machine/dryrun.py`: the pure, no-I/O dry-run behind `agent6 machine test`.
- `machine/predicate.py`: the allow-list AST predicate evaluator.
- `machine/template.py`: the single interpolation/splicing engine shared by the validator and the runtime.
- `machine/graph.py`: the mermaid/DOT renderers.
- `machine/journal.py`: append-only event log, snapshots, locking, and persisted-wake state.
- `machine/engine.py`: the deterministic reducer loop.
- `machine/execution.py`: state execution and the reducer.
- `machine/contracts.py`: the `World` protocol, the execution records and the engine errors.
- `machine/live_world.py`: the production `World` (the jail for a tool state, the injected runner for an agent state, the clock for a wait).
- `machine/authoring.py`: the per-attempt prompt builder for `machine create`, around the grammar guide in `agent6.prompts.machine`; it imports nothing from the harness.

---

## Security considerations

- **No new LLM tool surface**
    - the fixed set in `tools/schema.py` is unchanged; machines orchestrate existing capabilities
    - [`machine create`](#machine-create) is no exception: the drafting agent has the same edit tools any run has, pointed at a drafting workspace of its own
- **No arbitrary code execution from a file**
    - predicates and templates are parsed-then-walked against an allow-list; never `eval`/`exec`, never `getattr`
    - dotted references are agent6-interpreted data navigation
- **All side effects stay jailed**
    - `tool` states go through `run_in_jail`; each `agent` state is an ordinary run in its own subprocess, commands jailed like any run's; like a child, it starts from a fixed `python -P -m` argv with its request in a private file (`request.json` for a state, the launch file for a child), and a state's timeout ends its process as a child's deadline does
    - `mode = "run"` machines never touch the operator's checkout: fresh clones per state, commits on `agent6/machine-<id>`, tool-state tree writes discarded with the clone
    - per-state network and refusals: [security.md, Network](security.md#5-network)
    - an overlay never widens the sandbox: [Machine config overlay](#machine-config-overlay-config)
- **Spend bounds**
    - `[budget].max_transitions` is required and always binds
    - `max_usd` (optional) caps cumulative metered spend; an unpriced model is bounded per state by the agent6 config's `[budget].max_tokens_fallback` (`0` refuses unmetered models outright)
    - a supervisor crash mid-state cannot re-grant its slice: the resume books the orphaned per-state totals as an `attempt.spend` journal event, counted everywhere
    - the caps bind one instance: a `--restart` run counts from zero
- **Machines are operator artifacts**
    - the threat model assumes the file is operator-written and reviewed like code; an LLM may propose (`machine create` drafts), running in a repository requires operator review + commit
    - `create` writes into its own workspace, publishes one validated bundle into the working tree, and never auto-runs
    - `run` records the bundle under the instance dir at first run and refuses a continuation whose bundle drifted from the recorded bytes
    - a live instance runs the logic it recorded; an edit takes effect on a new instance

---

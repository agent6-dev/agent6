# Workflows

A workflow is a TOML state machine that combines agent runs, sandboxed commands, timed waits, and branches.
Use [`agent6 machine`](cli.md#machine-commands) to check, run and monitor a workflow under your [sandbox and budget limits](#machine-config-overlay-config).

## A first workflow

In `code-fixer.asm.toml`, the worker edits the repository and a tool checks the committed fix with Python's standard library.
The `route` state stops on success or when the retry counter reaches `max_attempts`.
Otherwise, `bump` increments the counter before the next attempt.
You can [watch the loop in the terminal](terminal.md#watching-a-state-machine).

```toml
machine = "code-fixer"
version = 1
initial = "attempt"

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

`agent6 machine graph code-fixer.asm.toml`:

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

One supervisor runs one state at a time, each `agent` state in a child process.
Run independent machines for concurrent work, or [schedule starts with systemd or cron](cli.md#a-machine-on-a-timer).

## `machine create`

Describe a loop in plain language.
`agent6 machine create` keeps the worker's `effort` setting, including when unset.
It gives the worker the machine grammar and uses `apply_edit` to draft the `.asm.toml` file and its scripts.

- every draft is gated: `machine check`, ruff (the destination's ruff config), pyrefly (`strict`), the `machine test` dry-run, and mock tests in a no-network jail
- `create` writes into its own workspace, publishes one validated bundle into the working tree, and never auto-runs
- the threat model assumes the file is operator-written and reviewed like code; an LLM may propose (`machine create` drafts), running in a repository requires operator review + commit
- the drafting run asks as your [`sandbox.run_commands` and `sandbox.hosts`](config.md#sandbox) say

## Bundle validation

[Check or test a bundle](cli.md#machine-commands) before you run it.
Both validate the following without running the workflow or contacting a provider:

- The machine and state configurations satisfy the schema, sandbox restrictions and [overlay rules](#machine-config-overlay-config).
- Each edge has a target, every state is reachable and each `branch` covers all cases.
- [Variables and references](#names-references-and-namespaces) have a declared owner and type.
  Every path to a read supplies a value through a default or an earlier write.
- Outputs obey write permissions, and each agent output is a record.
- `len()` arguments and wait timings have the required types.
- Script paths stay in the bundle.

Under `full` isolation, ruff and pyrefly check the scripts in a jail without network access.
Findings are warnings: they change neither the exit code nor the verdict of `check` or `test`.
`machine test` also runs offline mock tests under `full` isolation.
At other isolation levels, both commands report skipped lint and type checks, and the `test` verdict counts mock tests as not run.
`machine test` runs each `scripts/**/*_test.py` as `python3 <file>`, not through test discovery; a nonzero exit fails the script.
Plain assertions can run at top level; a file using `unittest.TestCase` must call `unittest.main()` after all test definitions, usually under `if __name__ == "__main__":`.

## Installed machines

An installed machine is a bundle in `$XDG_DATA_HOME/agent6/machines/<name>/`, by default `~/.local/share/agent6/machines/`: `machine.asm.toml` and the `scripts/` beside it.
Any repository runs it by name: `agent6 machine run <name>`.

- `agent6 machine install <source> [--force]` takes a `.asm.toml` with the `scripts/` beside it, a folder, or a git repository URL
    - a folder or a clone is read as a repository: the `.asm.toml` files in it and in its `machines/`
- `agent6 machine update [name]` installs again from the recorded origin
    - a copy edited since install is skipped; `install --force` replaces it
- `agent6 machine remove <name>` deletes the folder and its install record

## The format

Name the TOML file `*.asm.toml` for shell completion.
The loader accepts other suffixes.

### Top-level shape

```toml
machine = "item-classifier"                # instance directory name, 1 to 64 characters: a-z, 0-9, single hyphens between groups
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

`max_usd` (optional) caps cumulative metered spend; an unpriced model is bounded per state by the agent6 config's `[budget].max_tokens_fallback` (`0` refuses unmetered models outright).
The caps bind one instance: a `--restart` run counts from zero.

### Variables and write permissions

The key/value store is split into three subtables, named by who may write each variable.

| subtable          | written by                                        | mutability        | declared with | example |
|-------------------|---------------------------------------------------|-------------------|---------------|---------|
| `[vars.operator]` | the human, at author time                         | immutable at runtime | `value`    | `inbox_dir`, `poll_secs`, thresholds, an API base |
| `[vars.code]`     | a `tool` state's [`output`](#outputs)               | mutable (deterministic) | `default` (optional) | `scan` (a `[schemas.*]` record) |
| `[vars.agent]`    | an `agent` state's [`output`](#outputs), its validated `finish_session` result | mutable (LLM)     | `default` (optional) | `verdict` (a `[schemas.*]` record) |

A `[vars.code]` or `[vars.agent]` variable without a `default` has no value until a state writes it.
`machine check` refuses a state that reads it when some path from `initial` reaches that state without a write, and names that path.

Allowed types (all three subtables): `str`, `int`, `float` (finite: `nan` and `inf` refuse), `bool`, `list[<scalar>]`, `json`, and any **named record type** declared in `[schemas.*]` (see [Record schemas](#record-schemas-schemas)).

- Use `json` to pass a whole value (`{{ x | json }}`) or store a whole output.
  `x.key` on `json` is a load error.
- Use a record such as `classification` to read individual fields.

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
# model = "anthropic/claude-haiku-5-5"
# effort = "high"                  # off | low | medium | high | xhigh | max

# [states.classify.config.budget]
# max_tokens_fallback = 100000     # this slice's unmetered-token cap (-1/0/>0)

# [states.classify.config.harness] # any other config key, for this state only
# max_turns = 20
```

An `agent` state spins up a normal agent6 run: its own transcript, budget slice, jail.

- its only control-flow signal is the outcome label
- its structured product is the `finish_session` result, which fills its [`output`](#outputs) variable

`mode` chooses the tool surface.

- `"read_only"` (default): a read-only, structured-output loop: `read_file` and `finish_session`
- `"run"`: coding work (edit + verify tools and the auto-commit), as `agent6 run` has

Where a run state's commits go:

- a machine with a `mode = "run"` state uses a fresh clone outside your checkout whenever it runs an `agent` or `tool` state: commits go to `agent6/machine-<id>` and tool states lose their tree changes with the clone
- merge the branch when you want the work (the run's ending names it and the `git merge` line)
- a machine with no run states runs its tool states in your checkout
- each clone runs the [setup command](usage.md#worktrees-and-parallel-attempts) before the state executes
    - a failed setup command takes the tool state's `nonzero` edge (`timeout` for a timed-out setup); clone or jail host failures abort the machine instead
    - an agent state's failed setup command takes its `failed` edge (reason `setup_command_failed`)

`run_command` in a `mode = "run"` state is gated by `sandbox.run_commands`:

- where commands are asked for, a session approval covers later agent states in the same machine until it stops or ends, including across `--exit-on-wait`
- without a standing answer, a front-end or `wait`, the machine auto-denies the call (`machine run` warns up front)
- grant per invocation with `--auto-approve` or `AGENT6_AUTO_APPROVE=1` (ask upgrades to allow; a configured `deny` stays deny), or set `sandbox.run_commands = "allow"` in the repo config

The state's `config` table tunes how that loop runs.

- `[states.<name>.config.models.default]` supplies the required baseline (`model = "provider/model"`, `effort`, `temperature`).
- `[states.<name>.config.models.<role>]` overrides any of `worker`, `planner`, `reviewer` or `helper`, field by field.
  Agent states use the worker role, including its `temperature`.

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

**Network.**

- a state's network is `sandbox.network` in its own `config` table ([Machine config overlay](#machine-config-overlay-config)), for a `tool` and an `agent` state alike
    - `host`: the host network, refused unless your own `sandbox.network` resolves to it
    - `session`: a network of its own, refused below `full` `sandbox.isolation`
    - `listed`: as `session`, plus https to `sandbox.hosts` and the hosts the state's operator allows, through agent6's proxy for an `agent` state's commands; a `tool` state's network has no proxy
    - `auto` (default): its own where the host can give one, the host's with a warning where it cannot
- a `tool` state's network is never shared with another state: its processes die with the state

**Secrets.** A `tool` state receives a secret through `pass_env`: [Secrets](#secrets).

**Script bundles.** A machine is a bundle: the `.asm.toml` plus an optional sibling `scripts/` of operator-reviewed helpers (the kind `machine create` may draft).

- a `tool` references one by a relative path starting `scripts/` (`command = ["bash", "scripts/fetch.sh"]`), which names the bundle's own `scripts/`; every other relative path resolves against the jail's cwd, the directory you run `agent6` from
- a bare binary in `command[0]` resolves against the commands' `PATH`, the one `machine check` probes and `run_command` uses
- the bundle is read-only in every jail, so a tool or agent cannot rewrite its own machine logic mid-run
    - under `full` `sandbox.isolation`, a machine in a subfolder makes that first-level folder read-only for its states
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
- resume reuses the persisted deadline instead of restarting the delay

**Wait-forever (no timer).** Declare *zero* timers to park indefinitely until an operator `signal` poke:

```toml
[states.park]
kind = "wait"
on = { signal = "handle" }        # no timer: a forever wait declares `signal`
```

- a no-timer wait can never `tick`: it declares only `signal` (a `tick` edge is a load error, unreachable)

**Poke payloads.** [`agent6 machine poke`](cli.md#machine-commands) carries an optional payload to the waking `wait`.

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
- Predicates accept comparisons, `and`/`or`/`not`, membership, `len()`, `has()`, literals and blackboard references.
  To loop, route back to a state instead of writing a loop in a predicate.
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

- a machine may have many terminal states (success and failure variants)
- `reason` is a blackboard template, as `notify` is: `reason = "stopped after {{ count }} items"` is rendered when the machine ends, and `machine check` validates its references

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

- entering the state journals a `machine.notify` event (message + level) and fires the [operator notify hook](config.md#notify-optional)
- `machine.end` is also a notify trigger, so a terminal need not set `notify` to be surfaced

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

### Secrets

Never print a secret or return it as an output.

- every output is written as plain text to the instance's `journal.jsonl` and `snapshots/`, and `agent6 machine status` prints the blackboard
- a `tool` state gets a secret through `pass_env`, or fetches it inside the one script that uses it
    - `pass_env = ["X_TOKEN"]` names the environment variables its jailed command receives from the operator's environment
    - a `tool` state can request only names the operator lists in `[machine].allowed_env` (global/repo config or `--config FILE`, never the machine overlay)

### Templating and list-splicing

Strings may contain `{{ ... }}` interpolations.
The templated fields are an agent's `prompt`, each element of a tool's `command`, a wait's `delay_s` and `until`, any state's `notify` message, and a terminal's `reason`; every other string is literal.

- an interpolation is one reference plus at most one filter, nothing more

There are two filters, both zero-argument:

| filter | applies to | result |
|--------|------------|--------|
| `len`  | `str`, `list`, or a `json`/record container | the integer length |
| `json` | any value | compact JSON, object keys sorted (deterministic) |

- a bare `{{ x }}` is legal only for a scalar (`str`/`int`/`float`/`bool`); a bare `list`/`json`/record reference is a load error (apply `json`, or splice a list in argv)

**List-splicing (argv only).**

- a `command` element that is exactly `"{{ listvar }}"` (lone list reference, no filter, no surrounding text) expands to one argv element per item
- an empty list contributes no argument, so the command runs one element shorter: guard it with a `branch` on `len(x)` where that changes the command's meaning
- each element stays a distinct argument, never shell-re-parsed

### Names, references, and namespaces

`agent6 machine check` and `machine run` reject invalid names and references at load time.

**Identifier grammar.** A *variable name* and a *state name* each match `^[a-z][a-z0-9_]*$` (ASCII snake_case).

Declare each variable in exactly one [owner subtable](#variables-and-write-permissions), never directly under `[vars]`.
The names `vars`, `operator`, `code` and `agent` are reserved.
In templates and predicates, use the bare name `positions`, never `vars.code.positions` or `code.positions`.

- a `.key` is legal only into a record type ([Record schemas](#record-schemas-schemas)); each segment checks against the schema at load (a misspelled field is a load error)
- state names are a separate namespace from variables: referenced only by `initial`, `goto`, and `on`, never in predicates or templates (a state and a variable may share a name)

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

```toml
[config.harness.verify]
command = ["uv", "run", "pytest", "-q"]

[config.budget]
max_usd = 5.0

[states.review.config.review]       # this state only
when = "verify_fail"
```

**Operator-only keys.** Refused in both tables, each a load-time error:

- `providers.*`, `presets.*`, `mcp.*`, `telemetry.*`, `container.*`, `agent6.preset`, `budget.allow_plan_overage`, `git.run_repo_hooks`, `git.run_repo_drivers`, `git.backend`, `machine.allowed_env`, `notify.on_event`, `git.worktree.base_dir`, `harness.prompt.system_prompt_file`, `skills.extra_dirs`
- a state's table also refuses `machine.*`, `harness.parallel.*`, `git.worktree.*` and `git.commit.*`, which are read once for the whole machine: set them in `[config]`

**Budget caps.** A machine or state may lower `budget.max_usd`, `budget.max_tokens_fallback` and `budget.max_plan_points`.
A state may raise its cap back to the operator's limit.

**Sandbox keys: never wider than your own config.** An overlay may set any `sandbox` key, bounded by your own layers alone (defaults, global, repo, preset, `--config FILE`).

- the machine's `[config.sandbox]` narrows for every state; a state's `config.sandbox` sets its own value, bounded by your config and not by the machine's, so it can widen back up to yours
- `machine check` and `machine run` refuse every wider value before anything runs, one line per table and key, naming the state, the key, its value, yours and the command that grants it

| key | an overlay may set |
|---|---|
| `extra_read_paths`, `extra_write_paths` | paths at or below one of yours, compared by real path (a symlink that leaves your tree is refused); a read entry may sit under your write list |
| `tool_paths` | folders at or below one of your `tool_paths`, `extra_read_paths` or `extra_write_paths`, compared by real path |
| `extra_device_paths` | a subset of your list, entry for entry |
| `hosts` | each host or domain must be covered by your list: `.example.org` covers `.docs.example.org`, but `example.org` does not cover `.example.org` |
| `hide_paths` | every entry of yours, or a directory above it, plus more |
| `network`, `isolation` | yours or tighter, compared by what the value resolves to on this host |
| `run_commands` | yours or tighter (`allow`, then `ask`, then `deny`); `auto` is compared by what it resolves to |
| `hosts_unlisted` | yours or tighter (`ask`, then `deny`) |
| `pass_env` | your exact list, in the same order |
| `protect_git`, `protect_workspace`, `home` | yours, or a tighter value (`on` over `auto` over `off`; `tmp` over `auto` over `cache` over `host`); `protect_git` is compared by what it resolves to, so `git.control = "model"` under your `auto` is wider |
| `memory_limit_mib` | a cap no larger than yours; any value when you set none |

- the ceiling is your regular config, so a grant a state needs is a grant a plain run under that config gets too; `agent6 --config ops.toml machine run <file>` keeps it to the machine

## Execution semantics

A workflow routes on its recorded step outcome.
For child tasks within a run, see [child dispatch](usage.md#worktrees-and-parallel-attempts) and [stopping a parent](usage.md#follow-and-steer-a-run).
For a machine, use [`machine stop`](cli.md#machine-commands) to park it.
[Command results and cleanup](formats.md#executionjobs) are separate from a workflow's terminal status.

### Persistence layout

An instance mirrors the per-run layout under the per-repo state dir, out of the workspace: `<state-dir>/machines/<machine-id>/`.
Its `data/` is writable scratch (`$AGENT6_MACHINE_DATA_DIR`).
How many snapshots and state logs stay: [`[machine]`](config.md#machine).

`machine run` records the bundle under the instance dir at first run and refuses a continuation whose bundle drifted from the recorded bytes.
A live instance runs the logic it recorded; an edit takes effect on a new instance.

`agent6 machine run <file> --restart` archives a stopped instance and starts a fresh run:

- the instance directory moves whole to `<state-dir>/<machine-id>.archived-<UTC time>`, beside `machines/`
- a machine restarts once HEAD holds its chain: until then the fresh-instance refusal names the merge and the discard, and the instance stays in place

### Idempotency and crash recovery

- the crash window is side-effect-done to StepEvent-on-disk: a kill there loses the fact and the step re-runs on resume
- the posture is at-least-once: a `tool` with an external side effect must be idempotent (the examples move a file or write `$AGENT6_MACHINE_DATA_DIR`, so a re-run is a no-op)

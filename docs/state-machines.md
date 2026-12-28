# Workflows

A workflow is a TOML state machine that combines agent runs, sandboxed commands, timed waits, and branches.
Use [`agent6 machine`](cli.md#machine-commands) to check, run and monitor a workflow under your [sandbox and budget limits](#machine-config-overlay-config).

## A first workflow

In `code-fixer.asm.toml`, the worker edits the repository and a tool checks the committed fix with Python's standard library.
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
mode = "run"                    # edit, verify and commit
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
# A fresh clone at the chain tip sees the run state's committed fix.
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

Copy [this folder's contents](https://github.com/agent6-dev/agent6/tree/master/docs/screenshots/seed/machine-repo) to the repository root: `stats.py` holds the bug.
Review and commit all of it first: `machine run` refuses uncommitted changes it finds in the definition or `scripts/` inside the repository.

```sh
agent6 machine check code-fixer.asm.toml    # the format, the names and the schemas
agent6 machine graph code-fixer.asm.toml    # the states and transitions as a diagram
agent6 machine run code-fixer.asm.toml      # start an instance; status, poke and stop follow it
```

A machine runs one state at a time.
Run independent machines for concurrent work or [schedule starts](cli.md#a-machine-on-a-timer).

## `machine create`

`agent6 machine create TASK` drafts the `.asm.toml` file and scripts in a separate workspace.

- The worker gets the machine grammar, keeps its `effort` and drafts with `apply_edit` under your [sandbox settings](config.md#sandbox).
- The draft must pass `machine check`, the `machine test` dry run and any [script checks and mock tests](#bundle-validation) that run.
- `create` writes one validated bundle into your working tree without starting the machine.
- Review the draft as code before you run it.

## Bundle validation

[`machine check` and `machine test`](cli.md#machine-commands) validate the bundle without running the workflow or contacting a provider:

- Config schema, sandbox restrictions and [overlays](#machine-config-overlay-config)
- Edge targets, reachable states and complete branches
- [Variables](#variables-and-write-permissions), [references](#names-references-and-namespaces), output types and write permissions
- `len()` arguments, wait timings and script paths within the bundle

| Script check | Under `full`, without network access | Other isolation levels |
|---|---|---|
| Python scripts (`check` and `test`) | ruff and pyrefly (`strict`) when installed, lint only on `*_test.py` | report skipped checks |
| Mock tests (`test`) | `python3 <file>` for each `scripts/**/*_test.py`, nonzero exit fails | count as not run |

- Lint and type findings only warn in `check` and `test`, but fail a draft in `create` (destination's ruff config).
- Use top-level assertions or call `unittest.main()` after all test definitions, usually under `if __name__ == "__main__":`.

## Installed machines

`agent6 machine run <name>` runs `$XDG_DATA_HOME/agent6/machines/<name>/machine.asm.toml` with its sibling `scripts/` in any repository.

- [`machine install`](cli.md#machine-commands) takes `.asm.toml` files from a folder or clone and its `machines/` directory.
- The default directory is `~/.local/share/agent6/machines/`.
- `update` skips copies edited since install.
  Use `install --force` to replace a stopped copy.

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

Caps apply per instance and reset on [restart](architecture.md#machines).
[`budget.max_tokens_fallback`](config.md#budget) limits unpriced calls per agent state.

### Variables and write permissions

| Blackboard | Who writes | Initial value |
|---|---|---|
| `[vars.operator]` | Author only | `value` |
| `[vars.code]` | `tool` [output](#outputs) | Optional `default` |
| `[vars.agent]` | `agent` [output](#outputs) | Optional `default` |

Without a `default`, every path from `initial` to an unguarded read must write the variable first.
`machine check` refuses the read and names a path that lacks a write.

- Types: `str`, `int`, finite `float`, `bool`, `list[<scalar>]`, `json` or a [record](#record-schemas-schemas).
- Use `json` for whole values (`{{ x | json }}`), a record for field access (`x.key`).

### State kinds

| kind       | what it does                                              | outcome labels (edges)               |
|------------|-----------------------------------------------------------|--------------------------------------|
| `agent`    | runs one agent6 loop on a prompt                          | `ok` · `failed` · `budget_exhausted` · `timeout` |
| `tool`     | runs one sandboxed command                                | `ok` · `nonzero` · `timeout`         |
| `wait`     | sleeps until the timer expires or a signal arrives        | `signal` and, with a timer, `tick` |
| `branch`   | pure predicate over the blackboard → next state           | (chooses a `goto` directly)          |
| `terminal` | ends the machine                                          | (none; absorbing)                    |

Map every outcome label to a state in `on` or the machine fails to load.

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

# [states.classify.config.models.default]  # baseline for all roles in this state
# model = "anthropic/claude-haiku-5-5"
# effort = "high"
# [states.classify.config.budget]
# max_usd = 1.5
# max_tokens_fallback = 100000
# [states.classify.config.harness]
# max_turns = 20
```

Each agent uses the [`worker` role](config.md#modelsrole) with its own transcript, budget and jail.

| `mode` | Tools |
|---|---|
| `"read_only"` (default) | `read_file` and `finish_session` |
| `"run"` | Edit and verify tools, automatic commits as in `agent6 run` |

With any `run` state, each `agent` or `tool` state gets a fresh clone outside your checkout.
Without one, tools run in your checkout.

| In a clone | `agent` | `tool` |
|---|---|---|
| Changes | Commits on `agent6/machine-<id>` (the run prints the merge command) | Lost with the clone |
| [Setup command](usage.md#worktrees-and-parallel-attempts) fails before the state runs | `failed` (`setup_command_failed`) | `nonzero` or `timeout` (clone or jail host failures abort the machine) |

**[Command approval](security.md#approvals).** When `sandbox.run_commands` asks, `machine run` warns at startup.
Without a standing answer or a front-end, agent6 denies `run_command` unless [away mode](config.md#environment-variables) waits or approves.

#### `tool`

```toml
[states.scan]
kind = "tool"
command = ["scan-inbox", "--dir", "{{ inbox_dir }}", "--since", "{{ scan.cursor }}"]
output = "scan"                        # stdout: one JSON value of type scan_result
timeout_s = 60
on = { ok = "have_items", nonzero = "poll", timeout = "poll" }
```

- `command` takes argv, never a shell string.
- Any nonzero exit gives `nonzero`.
- Without an [output](#outputs), agent6 journals stdout without parsing it.
- Pass [secrets](#secrets) through `pass_env`.
- Make external effects [safe to repeat after a crash](architecture.md#machines).

**Network.** Both `tool` and `agent` states take [`sandbox.network`](security.md#network) from their [effective config](#machine-config-overlay-config).
A `tool` has no proxy under `listed` and shares no private network with another state.
Its processes end with the state under `full`.

**Paths.** A bundle holds the `.asm.toml` and an optional sibling `scripts/`.

| Command path | Resolves against |
|---|---|
| `scripts/fetch.sh` in `["bash", "scripts/fetch.sh"]` | The bundle for any `scripts/` path |
| Other relative paths | The launch directory or its clone |
| Bare binary in `command[0]` | The `PATH` that `machine check` probes and `run_command` uses |

- Under `full`, the bundle stays read-only, including its first-level folder for a machine in a subfolder.
- Under [`partial`](security.md#sandbox), commands cannot write bundle files or create top-level entries in a workspace that holds the bundle.
- All `tool` states can write to `$AGENT6_MACHINE_DATA_DIR` [across iterations](architecture.md#machines).

#### `wait`

```toml
[states.poll]
kind = "wait"
delay_s = "{{ poll_secs }}"   # at most one of: delay_s | until
on = { tick = "scan", signal = "scan" }
```

| Timer (at most one) | Required `on` labels |
|---|---|
| `delay_s`: positive whole seconds from entry (integer, string or template) | `tick`, `signal` |
| `until`: absolute ISO-8601 instant | `tick`, `signal` |
| Neither: wait for a poke | `signal` only |

Resume keeps the recorded deadline.
[`machine poke`](cli.md#machine-commands) replaces any pending signal and payload.
The next `tool` can read the payload in `$AGENT6_MACHINE_DATA_DIR/poke.json` and print what a `branch` needs.

#### `branch`

```toml
[states.route]
kind = "branch"
when = [
  { if = "verdict.label == 'urgent' and verdict.confidence >= 0.7", goto = "record" },
  { else = true, goto = "poll" },
]
```

- The first matching `if` wins, with a required final `else = true`.
- Predicates take comparisons, `and`, `or`, `not`, membership, `len()`, `has()`, literals and blackboard references.
- Comparing different known scalar types fails at load, even `int` against `float`.
  JSON and unknown types get runtime checks.
- Guard an optional field with `has(out.score) and out.score > 0`: `and` stops at the first false condition.

#### `terminal`

```toml
[states.halt]
kind   = "terminal"
status = "failed"        # "ok" | "failed"
reason = "machine budget exhausted"
```

- A machine may have several terminal states.
- `reason` is a template, rendered when the machine ends: `reason = "stopped after {{ count }} items"`.

#### `notify` (any state)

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

- On entry, agent6 records the message and level in `machine.notify` and runs the [notify hook](config.md#notify-optional).
- At machine end, agent6 runs the hook even without `notify`.

### Outputs

| | `tool` | `agent` |
|---|---|---|
| `output = "<variable>"` | Optional | Required |
| Value | One JSON value on stdout of the variable's type | `finish_session` result matching the variable's record schema |
| Invalid JSON or wrong type | Machine halts | Loop refuses `finish_session` for the model to retry |

- Only `ok` writes the variable.
- `wait`, `branch` and `terminal` take no `output`.
- A tool prints an object for a record, `3` for `int`, `"text"` for `str`, `["a", "b"]` for `list[str]` or any JSON value for `json`.

### Secrets

**Never print a secret or return it as output.**
The journal and snapshots store outputs in plain text and `machine status` prints the blackboard.

`pass_env = ["X_TOKEN"]` gives a tool command the variable from your environment.
List each name in [`machine.allowed_env`](config.md#machine) in global or repo config or `--config FILE`.

### Templating and list-splicing

Only `prompt`, `command` elements, `delay_s`, `until`, `notify` messages and `reason` expand `{{ ... }}`.
Use one reference and at most one filter without arguments:

| filter | applies to | result |
|--------|------------|--------|
| `len`  | `str`, `list`, or a `json`/record container | the integer length |
| `json` | any value | compact JSON, object keys sorted (deterministic) |

- A bare `{{ x }}` requires a scalar (`str`, `int`, `float`, `bool`) except for list splicing.
  For lists, `json` or records, use `{{ x | json }}`.
- A `command` element that is exactly `"{{ listvar }}"` expands to one argument per item, and no shell re-parses it.
- An empty list adds no argument: guard it with a `branch` on `len(x)` where that changes the command's meaning.

### Names, references, and namespaces

`machine check` and `machine run` refuse an invalid name or reference at load.

- A variable name and a state name each match `^[a-z][a-z0-9_]*$`.
- Declare each variable in exactly one [owner subtable](#variables-and-write-permissions), never directly under `[vars]`.
  The names `vars`, `operator`, `code` and `agent` are reserved.
- Templates and predicates use the bare name: `positions`, never `vars.code.positions` or `code.positions`.
- `.key` reads a field of a [record](#record-schemas-schemas) only, and each segment is checked against the schema at load.
- State names are a separate namespace: only `initial`, `goto` and `on` name a state, so a state and a variable may share a name.

### Record schemas (`[schemas.*]`)

Use the name in `[schemas.<name>]` as a variable's `type`:

```toml
[schemas.classification]
label      = { type = "str", enum = ["urgent", "normal", "spam"] }
confidence = "float"
note       = { type = "str", optional = true }
```

| Field | Rule |
|---|---|
| Type | Any [variable type](#variables-and-write-permissions), including another record (cycles fail at load) |
| Required by default | Outputs and any `value` or `default` must supply all required fields and no undeclared fields, including in nested records |
| `optional = true` | Missing means absent, not null: an unguarded read halts the machine (see [`has()`](#branch)) |
| `enum` | Only `str`, one of the listed values |

`machine test` supplies only required fields in a dry run.

### Machine config overlay (`[config]`)

Precedence, lowest first: [operator layers](config.md#where-config-lives), machine `[config]`, `agent` or `tool` state's `config`.

```toml
[config.harness.verify]
command = ["uv", "run", "pytest", "-q"]

[config.budget]
max_usd = 5.0

[states.review.config.review]       # this state only
when = "verify_fail"
```

| Refused at load | Keys |
|---|---|
| Both overlays (operator only) | `agent6.preset`, `budget.allow_plan_overage`, `container.*`, `git.backend`, `git.run_repo_drivers`, `git.run_repo_hooks`, `git.worktree.base_dir`, `harness.prompt.system_prompt_file`, `machine.allowed_env`, `mcp.*`, `notify.on_event`, `notify.pass_env`, `presets.*`, `providers.*`, `skills.extra_dirs`, `telemetry.*` |
| State only (set once in `[config]`, except operator-only keys) | `git.commit.*`, `git.worktree.*`, `harness.parallel.*`, `machine.*` |

**Limits.** Both overlays can narrow `sandbox` and lower `budget.max_usd`, `budget.max_tokens_fallback` and `budget.max_plan_points`.
A state can widen the machine's settings back to your limits.
`machine check` and `machine run` refuse wider settings before execution and name the offending overlay, key, values and remedy.
Use `agent6 --config ops.toml machine run <file>` for grants you want to keep out of ordinary runs.

| Sandbox key | Allowed in an overlay |
|---|---|
| `extra_read_paths`, `extra_write_paths` | at or below your grants by real path (no symlinks out), writes only under write grants |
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

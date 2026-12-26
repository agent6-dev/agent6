# Configuration

Set only the values you want to change.
The [security model](security.md) covers what `[sandbox]` and `[git]` enforce.

## Rules

- **`"auto"`**: a key whose right value depends on what a run meets (the model, the machine, the repository) defaults to `"auto"`, and each run works the value out.
  Any layer can write `"auto"`, so a higher layer can return a key to it.
- **The value a run uses**: `config show`, the TUI and the web print the written value, then the value a run uses when the two differ: `"auto"  (full)`.
  `config show <key>` names the file a worked-out command came from: `uses: ["make", "check"] from packages/api/AGENTS.md`.
  A value agent6 works out from the config alone, such as `providers.<name>.server_compaction`, is a plain default and prints as one.
- **`"auto"` and explicit values**: for a sandbox setting, `"auto"` takes the strongest option the host supports and warns when it falls back; an explicit value the host cannot honour refuses and names what is missing.
- **Role fields**: a field a `[models.<role>]` table leaves out takes the `[models.default]` value, and its row names `models.default.<field>` as the key to change.
- **`extra_body`**: a provider's `extra_body` is a layer over the role settings, for that provider's calls only.
  A table merges key by key into agent6's request, and any other value replaces agent6's.
  A key on a request path a role setting writes replaces that setting: the role's row reads `0.2  (replaced: 0.7)`, and `config show <key>` names the replacing key.
  Config load refuses non-finite floats, TOML dates and times, and keys agent6 controls on that backend.
  These include `model`, `stream`, `tools` and `tool_choice` and, depending on the backend, `messages`, `input` or `response_format`.
  On the `anthropic` backend, a request that clears tool results or writes a summary sets `context_management` or `compaction` itself, over `extra_body`.
- **Commands**: a command is a list of words run without a shell; write a pipeline as `["sh", "-c", "a && b"]`.
- **Limits**: use `-1` for no limit only where the setting accepts it.
- **Flags**: a per-run flag, such as `--max-usd`, overrides its key for that run; a provider's `extra_body` still replaces a role setting a flag sets, such as `--effort`.
- **Provider values**: a key that takes a provider's own values keeps the provider's spelling.
  `providers.<name>.service_tier = "auto"` is OpenAI's value (the project's setting decides), not agent6's `"auto"`.

## Where config lives

The layers, lowest precedence first:

| Layer | Path | Set with |
|---|---|---|
| built-in defaults | (none) | (secure defaults, always present) |
| global *(default location)* | `$XDG_CONFIG_HOME/agent6/config.toml` | `agent6 connect`, `agent6 model` |
| per-repo *(override)* | `$XDG_STATE_HOME/agent6/<repo-id>/config.toml` | `agent6 init`, `agent6 config set --repo` |
| flag (FILE) | `--config FILE` | `agent6 run --config FILE` |
| machine overlay | a machine file's `[config]` table | `agent6 config set --machine-file FILE` |

`--config FILE` may repeat; later files win.

A selected preset is inserted above the config layer that selected it; [Presets](#presets) gives the precedence rules.
The per-repo config lives in the state dir, out of the workspace: per-machine, never committed.
It can be empty or absent when the global config supplies a provider and model.

## Creating and inspecting

- `agent6 connect`: add a provider and, when needed, credentials (stored `0600`), global by default; `--repo` writes the provider entry to the repo config while credentials stay global.
  An existing block's format wins over a preset's.
- `agent6 model <role> provider/model [--effort off|low|medium|high|xhigh|max]`: a configured provider name alone opens a model picker on a terminal, or lists its models without one.
  A model change preserves the target layer's other role settings; only an explicit `--effort` replaces effort.
- `agent6 init`: optional setup wizard (per-repo config, inferred `harness.verify.command`, `AGENTS.md`); every step asks first unless `--yes` skips the prompts.
- `agent6 config show`: every effective value and which layer set it.
  `--descriptions` adds each value's meaning under its row; `config show <key>...` prints the named keys (or sections), meaning included.
  Text values on the CLI, TUI and web use TOML literals without truncation, including quoted strings and inline tables, so an unmasked value pastes into `config set` unchanged.
  `(unset)` marks the absence of a value; TOML has no null literal.
  Mapping entry values are masked except for fields marked display-safe (`skills.state`, `review.reviewers`).
- `agent6 config set|unset|add|remove <dotted.key> [value]` (`--repo`, or `--machine-file FILE` for a machine `[config]` overlay); `agent6 config get <dotted.key>` prints the effective value and its layer.
  A key component that is not a bare TOML key (`[A-Za-z0-9_-]+`) is written quoted, as in `providers.demo.extra_body."a.b"` (keep those quotes inside a shell-quoted argument).
  `get` accepts a whole mapping or one entry and prints each entry with its own origin.
  `set` and `unset` accept a whole mapping or one entry, such as `skills.state.alpha`.
  Every edit is validated before it is written; a refused edit leaves the file untouched.
  A sibling pair that must move together is set as one inline table: `agent6 config set compaction '{ drop_at_chars = 200000, summarize_at_chars = 400000 }'`.
- Writes are atomic; failure to take the config lock does not block the write, but concurrent edits can lose updates.
  A symlinked config file is followed only when you own the target, or its nearest existing parent when the target does not exist.
- The [TUI config page](terminal.md#configuration) adds and removes named provider, MCP server and skill state entries through forms.
- `agent6 config set --secret telemetry.headers.<name> <value>` saves a literal header value in the private global `secrets.toml`; `agent6 config unset --secret telemetry.headers.<name>` removes it.
  This target accepts only telemetry header keys and cannot be combined with `--repo` or `--machine-file`.
  Values are never printed by these commands or `config show`, but command-line values can remain in shell history and the process list ([secrets](security.md#8-secrets-and-connect)).
- `agent6 config fill`: materialize defaults + global config into the global file; pass `--force` to replace an existing file.
  The repo layer and any selected preset are left as-is.
- `agent6 config fix`: drop auto-removable invalid entries (unknown keys, stale values; none in `[providers]`) from the global and repo configs and their presets, a global value a repo override masks included, naming each, and report entries that need manual repair; `--machine-file FILE` repairs an overlay instead.
  For `providers.p.api_format`, the diagnostic shows the replacement `backend` line and the `config unset` command for the global or repo file that holds the key.
- `agent6 check`: validate config + sandbox + provider keys without starting an agent run.

## `[agent6]`

<!-- config-table: agent6 -->

### Presets

A preset fills many settings at once.
`agent6 config presets` lists them; select with `--preset <name>`, `agent6 config set agent6.preset <name>` (`--repo`), or the preset picker of the TUI and web new-task composers.
A preset overrides config at the layer that selected it (most-specific source wins, presets never stack); a more-specific config layer, `--config FILE`, or an individual flag still beats it.
`agent6 config show` names the preset and the file that supplied each value.
For a preset value from the global or repo config, the web and terminal editors select that file for Save.
A `--config FILE` or machine overlay cannot select one.

The default `agent6.preset = "none"` selects no preset.
Set `agent6.preset = "none"` in the repo config to stop lookup before a global preset, or pass `--preset none` to override both layers.
This keeps the layers' own settings; it does not reset them to defaults.
An empty string is refused.
The name `none` is reserved, so `[presets.none]` is refused.
The TUI and web config pages edit the selected preset in place: with `agent6.preset` set to a name, a save, an unset or an entry change writes `[presets.<name>]` in the chosen layer; with `agent6.preset = "none"`, the global and repo config.
**Preset…** in the TUI, or **Preset: name…** in the web UI, opens the `agent6.preset` setting, **Add preset…** creates a table and selects it, and **Remove preset…** removes the selected table and resets `agent6.preset`.

<!-- presets-table -->

Define your own with a `[presets.<name>]` table (a partial config); a built-in's name replaces that built-in wholesale:

```toml
[agent6]
preset = "myteam"

[presets.myteam.review]
when = "finish"
block_on = "any"
reviewers = [
  { focus = "security", model = "anthropic/claude-opus-4-8" },
  { focus = "correctness", model = "openrouter/moonshotai/kimi-k2", effort = "high" },
]
```

This preset pairs a smaller model with verification at finish:

```toml
[presets.small.models.default]
model = "openrouter/mistralai/mistral-small-3.2-24b-instruct"

[presets.small.harness.verify]
when = "finish"
```

The first write under a built-in's name (`agent6 config set presets.review.sandbox.network host`, or a page edit with `agent6.preset = "review"`) copies the built-in's values into the table first, so the rest of it stays.

## `[budget]`

Reaching a cap stops the run (exit 3), but calls already in flight can take usage over the cap.
A resume starts with a fresh budget.

- A plan reading counts toward `max_plan_points` in percentage points.
- Without a plan reading, the reported cost or an estimate from cached prices counts toward `max_usd` in dollars.
- Without either reading or a price, input and output tokens count toward `max_tokens_fallback`.

For all three caps, `-1` means unlimited, `0` refuses that kind of usage and a positive value sets the limit.
Before each model call, the worker reads what the execution has used of each cap above `0`, when a figure changed: `<harness topic="budget">this execution: plan moved=8/95pt; metered=$0.42/$10.00; fallback tokens=600/2000000; turn=3/20; context tokens=112000/272000 (41%)</harness>`.
`turn` counts against `harness.max_turns`.
When the model's window is known, `context tokens` shows how much of it the last worker request used, including cache reads and writes.
Without a count or after a history rewrite, `about` marks an estimate from the system prompt, tools and conversation at four characters per token.

<!-- config-table: budget -->

`--max-usd` / `--max-tokens-fallback` / `--max-plan-points` override per run.
A flag's value is recorded with the run: a resume without that flag runs under it again, and a flag on the resume replaces it for later resumes too.

`max_plan_points` counts the largest movement among the account's windows.
When a window's reported reset time advances by more than a minute, the new reading counts in full, so a cap above 100 percentage points can apply.
A lower reading in the same window adds nothing.
With whole-percent readings each tick counts a full point, so the run can stop early; a call in flight still completes.
At the end agent6 requests one last reading for each metered plan it can query.

Priced calls and observed credit declines share the USD ceiling.
The cap counts each call once, including calls made by children.
Within one parent execution, parent and child readings of the same credit balance form one series in observation order.
A fingerprint of the account ID identifies the account, or the provider entry if the backend gives no ID.
The meter converts a balance in credit units to dollars at 25 credits per dollar before recording it.
A top-up raises the balance for the next reading.
The declines include other users of the account; they are not attributed to calls.
On resume, settling an interrupted child charges only the declines it adds to the account series its launching execution used.
The first live reading starts a fresh series, even for the same account.
Rates come from the route's own model listing; a model it does not price takes its rate from the list at `providers.<name>.price_list_fallback`.
Listing refreshes do not run `token_command` or substitute a static key for it.
For `api.anthropic.com` and `api.openai.com` on a direct deployment, the default list is OpenRouter's public one, `https://openrouter.ai/api/v1/models`; elsewhere the default is empty.
A start fetches that list without a key; set `price_list_fallback = ""` to stop the fetch and leave those models unpriced.
A reference listing matches the exact model id first, then its vendor-prefixed id.
For an `anthropic` entry it also accepts the catalog spelling, such as `anthropic/claude-haiku-4.5` for `claude-haiku-4-5-20251001`, if neither literal id matches.
A gateway model without a known vendor needs an unambiguous match among all listed ids, including those without rates.
A missing reference or price leaves the route unpriced.
Provider-reported dollars take precedence, including a reported zero.
The `standard` tier (`default` on the wire) is priced from the listing's rows that name no tier, unless a row names that tier.
To price `flex` or `fast`, a `/models` row must name the wire tier beside `pricing`, for example `{"id":"m","service_tier":"priority","pricing":{"prompt":"0.000002","completion":"0.000008"}}`.
A listing can publish one row per tier for the same model id.
Preflight checks the requested tier. With `auto` it has no tier to price.
After the call the estimate uses the tier the endpoint reports.
A reply that reports no tier is priced only when the request was `standard` or sent no tier.
A `flex` or `fast` tier without listed rates counts against `max_tokens_fallback`.
A cached price under `$XDG_CACHE_HOME/agent6/models/` must match the current provider entry.
At startup, a missing or mismatched binding triggers a listing refresh even if the file is recent.

## `[compaction]`

Both writers use the size thresholds (about four characters per token).
Only local compaction uses `summarizer`, `elision_gists` and the `keep_` settings.
The [usage guide](usage.md#compaction) explains which messages survive a summary restart.

<!-- config-table: compaction -->

## `[container]`

The container `sandbox.isolation = "container"` runs every command in; the runtime is the boundary and agent6 adds no confinement there.
With `exec = "auto"`, agent6 finds this workspace's running Docker or Podman dev container by its labels ([Commands inside a dev container](cli.md#commands-inside-a-dev-container)).
Filling this table alone changes nothing.

<!-- config-table: container -->

## `[git]`

<!-- config-table: git -->

`agent6 sessions merge --method <method>` overrides `git.merge_method` for that merge.

See [Git](security.md#7-git) for where `sandbox.protect_git` enforces `git.control = "agent6"` and which settings warn.

### `[git.commit]`

A run refuses to start if `[git.commit]`, `GIT_COMMITTER_NAME` and `GIT_COMMITTER_EMAIL`, then the repository's `git config` leave either name or email missing.

<!-- config-table: git.commit -->

### `[git.worktree]`

Children and machine states use clones.
For workspaces created by `fork` and `run --worktree`, `git.worktree.kind` selects a clone or a linked worktree.
The default is `clone`.

<!-- config-table: git.worktree -->

## `[harness]`

<!-- config-table: harness -->

For a continuous score beside the pass/fail gate, [give the run a metric](usage.md#measure-a-run).

### `[harness.parallel]`

`max_children` limits simultaneous work, continuations, judges and review panel members together in one run.
`run --parallel SPEC`, a `/parallel` message and a `parallel` call each accept up to 1024 children.
[Parallel runs](architecture.md#parallel-runs) covers the queue, child clones and merges.
`harness.parallel.judges` names who ranks them: each judge is a reviewer child that reads and runs the attempts and answers with an order, and the lowest sum of ranks wins.
A roster holds at most 1024 judges.
`sessions compare` runs them in batches of at most `harness.parallel.max_children`.
A role without a model route judges nothing.
A judge takes at most `review.max_turns` replies; ties and the absence of a usable order go to a passing gate first, then the cheaper of the known costs.
Under agent6-owned git, `git.auto_merge = true` merges the parent's work into the checkout branch.
With `git.auto_merge = false`, `agent6 sessions merge <run id>` makes that merge.
`--max-usd` caps the children and the judges together; `--auto-approve` forwards to every child.
A live run dispatches children the same way via `/parallel [SPEC --] TASK` ([grammar and examples](usage.md#parallel-directive)).
By default, a top-level run's model can [start children](usage.md#the-parallel-tool) without an operator directive.
Set `harness.parallel.tool = false` to withhold `parallel` and `steer_child`.
See [Parallel children](security.md#10-parallel-children) for dispatch permissions and the reviewer exception.
Headless surfaces without a dispatcher answer "not available".

<!-- config-table: harness.parallel -->

### `[harness.prompt]`

<!-- config-table: harness.prompt -->

### `[harness.verify]`

[Verification](usage.md#verification) covers how a run finds the command, retries a failure and handles a timeout.

<!-- config-table: harness.verify -->

## `[machine]`

<!-- config-table: machine -->

## `[mcp]` and `[mcp.servers.<name>]` (optional)

[MCP](mcp.md) covers adding a server, signing in, confining it and serving agent6 over MCP.

<!-- config-table: mcp mcp.servers.<name> -->

### `[mcp.servers.<name>.sandbox]`

<!-- config-table: mcp.servers.<name>.sandbox -->

## `[models.<role>]`

<!-- config-table: models -->

Every model call requires a `models.default.model` route.
When no default is set, submitting a model in the terminal or web new-session form saves it as the global default.
The `--model` flag never writes config.
Unset fields in `worker`, `planner`, `reviewer` and `helper` inherit directly from `models.default`.
A role never inherits from another role.
For example, `[models.planner]` with only `effort = "max"` keeps the default route and temperature.
`agent6 config show` attributes inherited leaves to the layer that supplied the default.
A worker-only config refuses with a remedy; rename `[models.worker]` to `[models.default]` to migrate.
A persisted `model` is fully qualified: `model = "openrouter/openai/gpt-4.1-mini"`.
The first segment names a `[providers.*]` entry; everything after the first slash is the model id verbatim.
`effort` and `temperature` are sibling keys.

<!-- config-table: models.default -->

## `[notify]` (optional)

`on_event` is one operator argv on the host for every notification, with a minimal env (PATH/HOME/locale/desktop-bus), never your full environment.
`AGENT6_NOTIFY_EVENT` names the event (`session.waiting` as a prompt opens, `session.stop`, `machine.notify`, `machine.end`), `AGENT6_NOTIFY_MESSAGE` carries the prompt's first line, the end reason or the machine's message, and `AGENT6_NOTIFY_LEVEL` reads `info` for a wait, `ok` or `failed` for an end and `info`, `warn` or `error` for a machine notify.
A session adds `AGENT6_SESSION_ID/DIR/OK/VERIFIED/REASON`: `OK=1` means the agent stopped deliberately; `VERIFIED` is what the gate said; a hook that wants "green" reads the second.
A machine adds `AGENT6_MACHINE_ID/DIR/STATE`.
Global/repo config only (a machine `[config]` overlay setting `on_event` is rejected).
Fan out to ntfy/Pushover/email/Telegram yourself.

<!-- config-table: notify -->

## `[providers.<name>]`

[Anthropic Messages](providers.md#anthropic-messages) lists the models that support signed compaction.

One backend per block; `<name>` is referenced from `[models.<role>]`.
Provider names must match `[A-Za-z0-9_-]+`: one or more ASCII letters, digits, hyphens or underscores.

Three orthogonal choices describe an HTTP backend: **`backend`** (the wire dialect), **`deployment`** (URL/placement quirks of where it is hosted), and **auth** (`auth_style` + `api_key_env`, `token_command` or `oauth`).
A minimal block is just `backend` (plus `base_url` for a non-default host).

<!-- config-table: providers providers.<name> -->

### Provider templates

`agent6 connect <name>` copies the template's settings into `[providers.<name>]`.
Existing settings take precedence.
The terminal and web Add provider forms show the template settings for you to edit before saving.
For a name without a template, `connect` asks for the backend and, unless you choose `claude_code`, the base URL.
Enter keeps the offered URL and leaves a backend default implicit.
`responses` has no default URL.

<!-- provider-templates-table -->

### Request headers

`[providers.<name>.extra_headers]` is the one place extra HTTP headers come from.
A literal string (`"x-title" = "agent6"`) rides every API request: model calls, the model listing and the plan reading.
A template table renders from request facts for the request classes it names.
Only a template whose `targets` name `oauth` or `exchange` reaches a configured issuer's credential endpoint.

The facts: `request_id` (fresh per HTTP attempt) and `agent6_version` on every request; `model`, `conversation_id` (an opaque id per [actor](usage.md#model-call-actors) and provider or per review panel and reviewer, kept across a resume), `initiator` (`user` or `agent`), `is_first_turn`, `is_subagent`, `has_tool_results` and `has_images` on a model call.
`{{` and `}}` are literal braces; a placeholder holds a fact name and nothing else.

The transport owns `authorization`, `proxy-authorization`, `x-api-key`, `api-key`, `cookie`, `host`, `connection`, `content-length`, `transfer-encoding`, `content-type` and `accept`; naming one refuses at config load, as does a control character, two spellings of one header, or a template its target cannot render.

```toml
[providers.work.extra_headers]
"x-title" = "agent6"
"user-agent" = { template = "agent6/{agent6_version}", targets = ["inference", "models"] }
"x-initiator" = { template = "{initiator}" }
"x-vision" = { template = "true", when = "has_images" }
```

<!-- config-table: providers.<name>.extra_headers.<name> -->

### Configured OAuth

For a custom `anthropic`, `openai` or `responses` endpoint without a sign-in or `token_command`, choose `oauth` at the credential prompt.
Enter the issuer, public client ID, token endpoint and at least one of the browser and device authorization endpoints.
Separate scopes with spaces or leave them blank for none.
A blank issuer returns to the key prompt.
`connect` saves the table before signing in and sets `auth_style = "bearer"` if needed unless you set a different style explicitly.

`[providers.<name>.oauth]` names an issuer and the public-client registration the operator made there; `agent6 connect <name>` signs in with authorization code and PKCE (`authorization_endpoint`, a loopback redirect or a pasted callback) or the device grant (`device_authorization_endpoint`), and stores the grant in `secrets.toml`.
Every endpoint is https, or plain http on `127.0.0.1` or `[::1]` for a local service; nothing is discovered, no client secret exists, and no redirect is followed.
A stored grant is bound to the entry's transport settings (`backend`, `deployment`, `base_url`, `auth_style`, `extra_query`, `extra_headers`) and its issuer settings: change any of them and the next run refuses until `agent6 connect <name>` runs again.
`[providers.<name>.oauth.exchange]` requests one additional token exchange when the model endpoint takes a token other than the issuer's: one `GET` or `POST` with the issuer's bearer, whose named top-level fields are the token and its expiry.

<!-- config-table: providers.<name>.oauth providers.<name>.oauth.exchange -->

```toml
[providers.work]
backend = "openai"
base_url = "https://models.example/v1"

[providers.work.oauth]
issuer = "https://login.example"
client_id = "operator-registered-public-client"
scopes = ["model.invoke"]
authorization_endpoint = "https://login.example/authorize"
device_authorization_endpoint = "https://login.example/device"
token_endpoint = "https://login.example/token"
revocation_endpoint = "https://login.example/revoke"
redirect_uri = "http://127.0.0.1:8765/auth/callback"
```

## `[review]`

<!-- config-table: review -->

The [TUI](terminal.md#configuration) and [web](web.md#config-page) config pages edit the ordered roster with **Add reviewer…** and positional removal.
Each edit writes the whole list to the global or repo config, including `[]` after the last removal.

Each `reviewers` entry has these fields:

<!-- config-table: review.reviewers.<entry> -->

Set `model = "provider/model"` to pin a route; omit it to inherit the resolved reviewer role.
Every omitted field inherits the resolved reviewer role's value, `model` pinned or not.
Explicit `effort = "off"` and `temperature = 0.0` override inherited values.
`model_quorum` requires at least `min_blocking_models` distinct resolved provider/model routes at config validation.
Different focuses or effort levels on one route still count as one blocking model.

```toml
[review]
when = "finish"
max_turns = 20
interval_turns = 10
min_remaining_budget_fraction = 0.25
block_on = "any"
min_blocking_models = 2
reviewers = [
  { focus = "security" },
  { focus = "correctness", model = "openrouter/moonshotai/kimi-k2", effort = "high" },
]
```

A finding grounds on the path, side and lines it cites against the diff; an ungrounded finding is dropped.
A reviewer blocks when it reports a new grounded `block` finding.
The reviewer's category is a label, not a gate.
`warn` and `nit` findings never reject finish or stop a merge.
Findings injected in an earlier round or execution neither repeat nor count toward a later panel's gate while the blob they cite is unchanged.

## `[sandbox]`

For the controls each isolation level enforces, see [Sandbox](security.md#2-sandbox) and [Network](security.md#5-network).
For Go's compiled-package cache, see [Go build cache](cli.md#go-build-cache).

`extra_read_paths`, `extra_write_paths` and `hide_paths` take absolute paths with no `..` segment, and `extra_device_paths` only paths under `/dev`; anything else refuses at config load.

<!-- config-table: sandbox -->

## `[skills]`

Operator-installed SKILL.md packs (the agentskills.io format, shared with Claude Code), under `$XDG_DATA_HOME/agent6/skills/<name>/`.

A skill name is 1 to 64 characters of lowercase ASCII letters, digits and hyphens, with no leading, trailing or doubled hyphen, and equals its skill directory name.
Discovery skips a skill that breaks this rule with a warning.

- `agent6 skills install <url>` takes a SKILL.md URL, a git repo (every `skills/*/SKILL.md`) or a local path; `extra_dirs` points at an existing collection (`~/.claude/skills`, …) instead of copying
- the install record, `.origin/<name>.toml` beside the skill's folder, holds the source `skills update` fetches from again; `skills remove` deletes both
- a password typed into the URL, and the user of an http(s) URL, serve that fetch and are not stored: `skills update` of such a source reads git's credential helper, or `skills install --force` takes the URL again
- installed means enabled: an index in the system prompt, on-demand content via `use_skill`, a `/<name>` pause-menu command, and `run --skill <name>`
- a skill's scripts run as jailed commands: `use_skill` names the skill's folder as commands see it, and they read and execute its files without writing them ([security.md](security.md#skills))
- the index lists each skill's whole description, up to the format's 1,024 characters; a longer one is cut there, and the run and `agent6 skills list` warn
- the frontmatter is YAML: agent6 reads `name` and `description` as text without leading and trailing whitespace, and other keys may hold lists and maps
- discovery skips a skill with a warning that names the line, and `skills install` refuses it, when its frontmatter block:
    - is over 16,384 characters, is not YAML, or is not a map of keys
    - repeats a key, or holds an anchor, an alias or a second document
    - nests lists and maps more than 8 levels deep
    - gives `name` or `description` a list, a map, or a control character other than a line feed or a tab
- repo-local skill dirs are not discovered (repo content is not config); the trust model is in [security.md](security.md)

<!-- config-table: skills -->

When a skill must apply, use `always`, `/name`, or `--skill`.

## `[telemetry]`

What `agent6 telemetry export` sends, and where ([Telemetry export](cli.md#telemetry-export)).
The web scrape route uses its own switch, [`web.metrics_route`](#web).
Off by default: no signal is selected, nothing is dialled, no socket is opened.
Header values live in `secrets.toml` under `[telemetry.headers]`, never in config.
The [`--secret` target](#creating-and-inspecting) writes and removes them; `[telemetry].headers` selects which names the exporter sends.

<!-- config-table: telemetry -->

## `[web]`

Bind and optional metrics route for `agent6 web` ([the web UI](web.md)).
Loopback only by default; remote access is expected behind `tailscale serve`.
Every browser [signs in](web.md#sign-in) with the server's secret.

<!-- config-table: web -->

## Reaching a run's network

When `sandbox.network` resolves to `session`, a run's commands share one network with no route off the box, so a dev server the agent starts is reachable only through these operator-only commands:

```
agent6 sessions show <id>        # what it is serving, and the command to open it (the TUI dashboard and web run headers say the same)
agent6 forward <id>              # list the ports it is listening on
agent6 forward <id> 3000         # bridge that port to one on this machine
agent6 exec <id> -- curl ...     # run a command in the run's sandbox
```

`exec` runs in the whole sandbox (the run's recorded isolation and network, with mounts from your current config), so what you see is what the agent sees.
None of them is reachable by the model.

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

A provider's `api_key_env` names the env var supplying its key; omit it to read `secrets.toml`.
If the named variable is empty or unset, a start refuses without a stored key or `token_command`.
`auth_style = "none"` refuses `api_key_env` at config load.
The bench and development switches are listed in [architecture.md](architecture.md#bench-and-development-switches).

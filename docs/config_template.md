# Configuration

Set only the values you want to change.
The [security model](security.md) covers what `[sandbox]` and `[git]` enforce.

## Rules

- **`"auto"`**: a key whose right value depends on what a run meets (the model, the machine, the repository) defaults to `"auto"`, and each run works the value out.
  Any layer can write `"auto"`, so a higher layer can return a key to it.
- **The value a run uses**: `config show`, the TUI and the web print the written value, then the value a run uses when the two differ: `"auto"  (full)`.
  `config show <key>` names the file a worked-out command came from: `uses: ["make", "check"] from packages/api/AGENTS.md`.
- **`"auto"` and explicit values**: for a sandbox setting, `"auto"` takes the strongest option the host supports and warns when it falls back; an explicit value the host cannot honour refuses and names what is missing.
- **`extra_body`**: a provider's `extra_body` is a layer over the role settings, for that provider's calls only.
  A table merges key by key into agent6's request, and any other value replaces agent6's.
- **Commands**: a command is a list of words run without a shell; write a pipeline as `["sh", "-c", "a && b"]`.
- **Limits**: use `-1` for no limit only where the setting accepts it.
- **Flags**: a per-run flag, such as `--max-usd`, overrides its key for that run; a provider's `extra_body` still replaces a role setting a flag sets, such as `--effort`.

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

## Creating and inspecting

- `agent6 connect`: add a provider and, when needed, credentials (stored `0600`), global by default; `--repo` writes the provider entry to the repo config while credentials stay global.
- `agent6 model <role> provider/model [--effort off|low|medium|high|xhigh|max]`: a configured provider name alone opens a model picker on a terminal, or lists its models without one.
- `agent6 init`: optional setup wizard (per-repo config, inferred `harness.verify.command`, `AGENTS.md`); every step asks first unless `--yes` skips the prompts.
- `agent6 config show`: every effective value and which layer set it.
  `--descriptions` adds each value's meaning under its row; `config show <key>...` prints the named keys (or sections), meaning included.
- `agent6 config set|unset|add|remove <dotted.key> [value]` (`--repo`, or `--machine-file FILE` for a machine `[config]` overlay); `agent6 config get <dotted.key>` prints the effective value and its layer.
  A key component that is not a bare TOML key (`[A-Za-z0-9_-]+`) is written quoted, as in `providers.demo.extra_body."a.b"` (keep those quotes inside a shell-quoted argument).
  Every edit is validated before it is written; a refused edit leaves the file untouched.
  A sibling pair that must move together is set as one inline table: `agent6 config set compaction '{ drop_at_chars = 200000, summarize_at_chars = 400000 }'`.
- `agent6 config fill`: materialize defaults + global config into the global file; pass `--force` to replace an existing file.
- `agent6 config fix`: drop auto-removable invalid entries (unknown keys, stale values; none in `[providers]`) from the global and repo configs and their presets, a global value a repo override masks included, naming each, and report entries that need manual repair; `--machine-file FILE` repairs an overlay instead.
- `agent6 check`: validate config + sandbox + provider keys without starting an agent run.

## `[agent6]`

<!-- config-table: agent6 -->

### Presets

`agent6 config presets` lists them; select with `--preset <name>`, `agent6 config set agent6.preset <name>` (`--repo`), or the preset picker of the TUI and web new-task composers.
A preset overrides config at the layer that selected it (most-specific source wins, presets never stack); a more-specific config layer, `--config FILE`, or an individual flag still beats it.

<!-- presets-table -->

This preset pairs a smaller model with verification at finish:

```toml
[presets.small.models.default]
model = "openrouter/mistralai/mistral-small-3.2-24b-instruct"

[presets.small.harness.verify]
when = "finish"
```

## `[budget]`

Reaching a cap stops the run (exit 3), but calls already in flight can take usage over the cap.
A resume starts with a fresh budget.

For all three caps, `-1` means unlimited, `0` refuses that kind of usage and a positive value sets the limit.

<!-- config-table: budget -->

## `[compaction]`

Both writers use the size thresholds (about four characters per token).
Only local compaction uses `summarizer`, `elision_gists` and the `keep_` settings.

<!-- config-table: compaction -->

## `[container]`

The container `sandbox.isolation = "container"` runs every command in; the runtime is the boundary and agent6 adds no confinement there.

<!-- config-table: container -->

## `[git]`

<!-- config-table: git -->

### `[git.commit]`

A run refuses to start if `[git.commit]`, `GIT_COMMITTER_NAME` and `GIT_COMMITTER_EMAIL`, then the repository's `git config` leave either name or email missing.

<!-- config-table: git.commit -->

### `[git.worktree]`

Children and machine states use clones.

<!-- config-table: git.worktree -->

## `[harness]`

<!-- config-table: harness -->

### `[harness.parallel]`

`max_children` limits simultaneous work, continuations, judges and review panel members together in one run.
`--max-usd` caps the children and the judges together; `--auto-approve` forwards to every child.

<!-- config-table: harness.parallel -->

### `[harness.prompt]`

<!-- config-table: harness.prompt -->

### `[harness.verify]`

<!-- config-table: harness.verify -->

## `[machine]`

<!-- config-table: machine -->

## `[mcp]` and `[mcp.servers.<name>]` (optional)

[MCP](mcp.md) covers adding a server, signing in, confining it and serving agent6 over MCP.

<!-- config-table: mcp mcp.servers.<name> -->

### `[mcp.servers.<name>.sandbox]`

<!-- config-table: mcp.servers.<name>.sandbox -->

## `[models.<role>]`

Every model call requires a `models.default.model` route.

<!-- config-table: models -->

<!-- config-table: models.default -->

## `[notify]` (optional)

`on_event` is one operator argv on the host for every notification, with a minimal env (PATH/HOME/locale/desktop-bus), never your full environment.
`AGENT6_NOTIFY_EVENT` names the event (`session.waiting` as a prompt opens, `session.stop`, `machine.notify`, `machine.end`), `AGENT6_NOTIFY_MESSAGE` carries the prompt's first line, the end reason or the machine's message, and `AGENT6_NOTIFY_LEVEL` reads `info` for a wait, `ok` or `failed` for an end and `info`, `warn` or `error` for a machine notify.
A session adds `AGENT6_SESSION_ID/DIR/OK/VERIFIED/REASON`: `OK=1` means the agent stopped deliberately; `VERIFIED` is what the gate said; a hook that wants "green" reads the second.
A machine adds `AGENT6_MACHINE_ID/DIR/STATE`.

<!-- config-table: notify -->

## `[providers.<name>]`

[Providers](providers.md) covers connecting and each provider's setup.

<!-- config-table: providers providers.<name> -->

`responses` and `chatgpt` use `stream_block_idle_timeout_s` while reasoning or receiving tool arguments.
Chat Completions (`openai`) has no block markers: the first reasoning or tool-call delta starts the block, and visible text or the end of the choice closes it.

### Provider templates

`agent6 connect <name>` copies the template's settings into `[providers.<name>]`.

<!-- provider-templates-table -->

### Request headers

`[providers.<name>.extra_headers]` is the one place extra HTTP headers come from.
The facts: `request_id` (fresh per HTTP attempt) and `agent6_version` on every request; `model`, `conversation_id` (an opaque id per [actor](usage.md#model-call-actors) and provider or per review panel and reviewer, kept across a resume), `initiator` (`user` or `agent`), `is_first_turn`, `is_subagent`, `has_tool_results` and `has_images` on a model call.

<!-- config-table: providers.<name>.extra_headers.<name> -->

### Configured OAuth

For a custom `anthropic`, `openai` or `responses` endpoint without a sign-in or `token_command`, choose `oauth` at the credential prompt.

<!-- config-table: providers.<name>.oauth providers.<name>.oauth.exchange -->

## `[review]`

A finding grounds on the path, side and lines it cites against the diff; an ungrounded finding is dropped.
A reviewer blocks when it reports a new grounded `block` finding.
Findings injected in an earlier round or execution neither repeat nor count toward a later panel's gate while the blob they cite is unchanged.

<!-- config-table: review -->

The [TUI](terminal.md#configuration) and [web](web.md#config-page) config pages edit the ordered roster with **Add reviewer…** and positional removal.
Each edit writes the whole list to the global or repo config, including `[]` after the last removal.

Each `reviewers` entry has these fields:

<!-- config-table: review.reviewers.<entry> -->

Every omitted field inherits the resolved reviewer role's value, `model` pinned or not.

## `[sandbox]`

For the controls each isolation level enforces, see [Sandbox](security.md#2-sandbox) and [Network](security.md#5-network).

`extra_read_paths`, `extra_write_paths` and `hide_paths` take absolute paths with no `..` segment, and `extra_device_paths` only paths under `/dev`; anything else refuses at config load.

<!-- config-table: sandbox -->

## `[skills]`

Operator-installed SKILL.md packs (the agentskills.io format, shared with Claude Code), under `$XDG_DATA_HOME/agent6/skills/<name>/`.

- a password typed into the URL, and the user of an http(s) URL, serve that fetch and are not stored: `skills update` of such a source reads git's credential helper, or `skills install --force` takes the URL again
- discovery skips a skill with a warning that names the line, and `skills install` refuses it, when its frontmatter block:
    - is over 16,384 characters, is not YAML, or is not a map of keys
    - repeats a key, or holds an anchor, an alias or a second document
    - nests lists and maps more than 8 levels deep
    - gives `name` or `description` a list, a map, or a control character other than a line feed or a tab

<!-- config-table: skills -->

## `[telemetry]`

What `agent6 telemetry export` sends, and where ([Telemetry export](cli.md#telemetry-export)).

<!-- config-table: telemetry -->

## `[web]`

Bind and optional metrics route for `agent6 web` ([the web UI](web.md)).

<!-- config-table: web -->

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

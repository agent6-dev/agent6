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

<!-- config-table: agent6 -->

### Presets

`agent6 config presets` lists them; select with `--preset <name>`, `agent6 config set agent6.preset <name>` (`--repo`), or the preset picker of the TUI and web new-task composers.

<!-- presets-table -->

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

<!-- config-table: budget -->

## `[compaction]`

Only local compaction uses `summarizer`, `elision_gists` and the `keep_` settings.

<!-- config-table: compaction -->

- Above `drop_at_chars`, agent6 aims to cut tool output to half that limit.

## `[container]`

The container `sandbox.isolation = "container"` runs every command in; the runtime is the boundary and agent6 adds no confinement there.

<!-- config-table: container -->

## `[git]`

<!-- config-table: git -->

### `[git.commit]`

A run refuses to start if `[git.commit]`, `GIT_COMMITTER_NAME` and `GIT_COMMITTER_EMAIL`, then the repository's `git config` leave either name or email missing.

<!-- config-table: git.commit -->

### `[git.worktree]`

<!-- config-table: git.worktree -->

## `[harness]`

<!-- config-table: harness -->

### `[harness.parallel]`

`concurrency` limits simultaneous work, continuations, judges and review panel members together in one run.

<!-- config-table: harness.parallel -->

### `[harness.prompt]`

<!-- config-table: harness.prompt -->

### `[harness.verify]`

<!-- config-table: harness.verify -->

## `[machine]`

<!-- config-table: machine -->

## `[mcp]` and `[mcp.servers.<name>]` (optional)

[MCP](mcp.md) covers adding a server, [setting credentials](mcp.md#sign-in-to-a-server), confining it and serving agent6 over MCP.

<!-- config-table: mcp mcp.servers.<name> -->

### `[mcp.servers.<name>.sandbox]`

<!-- config-table: mcp.servers.<name>.sandbox -->

## `[models.<role>]`

<!-- config-table: models -->

<!-- config-table: models.default -->

- The TUI offers `provider/model` completions and accepts unlisted routes.

## `[notify]` (optional)

The hook runs on the host with the notification's `AGENT6_*` variables, not your whole environment: [Notify hook environment](formats.md#notify-hook-environment).

<!-- config-table: notify -->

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

<!-- config-table: providers providers.<name> -->

- To compact before cache expiry, set `idle_compact_s` below the endpoint's cache lifetime in seconds.

### Provider templates

`agent6 connect <name>` copies the template's settings into `[providers.<name>]`.

<!-- provider-templates-table -->

### Request headers

`[providers.<name>.extra_headers]` is the one place extra HTTP headers come from.

<!-- config-table: providers.<name>.extra_headers.<name> -->

### Configured OAuth

For a custom `anthropic`, `openai` or `responses` endpoint without a sign-in or `token_command`, choose `oauth` at the credential prompt.

<!-- config-table: providers.<name>.oauth providers.<name>.oauth.exchange -->

## `[review]`

A reviewer blocks when it reports a new grounded `block` finding.

<!-- config-table: review -->

<!-- config-table: review.reviewers.<entry> -->

## `[sandbox]`

For the controls each isolation level enforces, see [Sandbox](security.md#sandbox) and [Network](security.md#network).

<!-- config-table: sandbox -->

- Cached `HOME`: `$XDG_CACHE_HOME/agent6/homes/<repo-id>`.
- In a private `HOME`, agent6 links `extra_read_paths` and `extra_write_paths` below your home at the same relative paths.

## `[skills]`

Operator-installed SKILL.md packs (the agentskills.io format, shared with Claude Code), under `$XDG_DATA_HOME/agent6/skills/<name>/`.

<!-- config-table: skills -->

## `[telemetry]`

What `agent6 telemetry export` sends, and where ([Telemetry export](cli.md#telemetry-export)).

<!-- config-table: telemetry -->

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

<!-- config-table: web -->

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

# Editor integration

Configure your editor to start `agent6 acp` to drive a run or [`agent6 mcp serve`](#as-an-mcp-server) to give another agent access to tools.
Both use stdio.

## Agent Client Protocol

`agent6 acp` runs agent6 as an [Agent Client Protocol](https://agentclientprotocol.com/) agent: an editor spawns it, sends prompts, and renders the run as it happens.
It uses the same engine, config, and jail as `agent6 run`.

```jsonc
// Zed: settings.json
{
  "agent_servers": {
    "agent6": { "type": "custom", "command": "agent6", "args": ["acp"] }
  }
}
```

## Protocol versions

agent6 serves ACP v1 and v2, one version per connection.
Tests check outgoing frames against `schema-v1.39.0` and `schema-v2.0.0-beta.8` (Preview).

- `initialize` takes an integer `protocolVersion` from 0 to 65535; any other value answers `-32602`
- 1 selects v1; 2 through 65535 select v2; 0 answers `-32022` with `data.supported: [1, 2]`
- the editor may repeat `initialize` before its first other request; the latest successful handshake selects the version
- an editor that sends a request before `initialize` is served as v1 and cannot switch to v2 on that connection

Reusing a request id before its reply gets `-32600` under a null id, leaving the original request in flight.
v1 accepts a null request id; v2 refuses one, including on `initialize`.

The message names and examples use v1 unless [v2](#what-v2-changes) is specified.

## Sign-in

`initialize` offers one terminal method, `connect`, only when the editor opts in:

- v1: `clientCapabilities.auth.terminal: true` or `clientCapabilities._meta["terminal-auth"]: true`
- v2: `capabilities.auth.terminal: {}`

The editor appends `connect` to the launch command and runs `agent6 acp connect` in a separate terminal in the launch directory.
This runs `agent6 connect`, which asks for the provider.
Exit zero requires a default model with a locally configured credential or `auth_style = "none"` in the launch directory, including the editor's `--config` files.
Skipping the default model keeps the saved credential but returns a nonzero exit code.

Only the terminal signs in.
If an editor sends `authenticate` (v1) or `auth/login` (v2) with the offered `methodId: "connect"`, agent6 checks the launch directory again.
It answers `{}` when ready, `-32000` otherwise, or `-32602` for a missing or unoffered method id.
The check runs no credential command, refreshes no grant and contacts no provider.

Both versions advertise `auth.status: {}` even without a terminal.
Each `auth/status` request rereads the launch directory's config and reports one `state`:

- `authenticated`: a saved or environment key, a configured `token_command` or Claude Code login source, or a bound OAuth grant that is current or renewable
- `not_required`: the provider sets `auth_style = "none"`
- `unauthenticated`: the default model, its provider or a required credential is missing or unusable
- `unknown`: agent6 cannot read the config or the required secrets file

`session/new`, `session/load` and `session/resume` check the default in the request's `cwd`, which can differ from the launch directory.
If that default is missing or lacks a usable credential, agent6 answers `-32000` before opening a session or replaying history.
After configuring the default or signing in, retry the request on the same connection.

## Sign-out

After `initialize`, send a request with `params: {}`:

- v1: `logout` when `agentCapabilities.auth.logout` is `{}`, even without a terminal
- v2: `auth/logout` only when `authMethods` is nonempty

`agent6 acp` rereads the launch directory's default model, including the launch command's `--config` files.
Sign-out removes that provider's entry from `secrets.toml` without changing settings.
This affects every directory that uses the saved credential.
The request cannot select a session, directory or provider.

The reply is `{}` after local removal or if the entry was already absent, even if [issuer revocation](security.md#8-secrets-and-connect) failed.
An unresolved default, a Claude Code login or a failed secrets rewrite returns `-32603`.
Check `auth/status` again: a key from `api_key_env` stays in use.
A new session checks its own directory's default.

## What the editor sees

ACP sends the editor updates from the same journal as `agent6 attach`: reasoning, each tool call and its outcome, automatic commits and how the run ended.

ACP v1 reports a tool call at dispatch, while it waits and when it ends:

- `tool_call` (`in_progress`) when the run dispatches it, `tool_call_update` (`completed` or `failed`, with the output) when its result lands
- a command cut short by `session/cancel` reads `failed` under v1
- a call names its tool (`name`) beside the call's title; built-in calls carry their ACP kind, and an edit result carries each written or deleted path as an absolute follow-along location, without a line
- a call waiting on an approval or an `ask_user` answer is updated to `pending` while its prompt is open
  - once approved or answered, it goes back to `in_progress`
  - once denied, it stays `pending` with the text `denied`, and its result follows as `failed` with the refusal
- a long verify shows as in progress while it runs; a call the run never returned from settles as `failed` when the run's `session.stop` is written, or when the tail ends without one (a worker killed mid-call)
- `toolCallId` is `<run id>:<execution id>:<call>`, unique for the life of the session; the dispatcher numbers each execution's calls from 1

An edit shows as a diff.

- the `tool_call_update` of a successful `apply_edit` or `apply_patch` carries its text summary, then one `diff` entry per file: the absolute `path`, `oldText` and `newText`
- a created file has `oldText: null`; a deleted file has `newText: ""`, and the summary says `deleted`
- both texts are recorded when the tool writes, so two edits to one file in a turn each show their own diff, and `session/load` replays the diffs the live run showed
- the budget is 64 KiB of UTF-8 per call, both sides of all its files together.
  A call over it carries no diff, and its summary ends `(diff omitted for size)`; a side is never cut to fit.
- a preview, a failed call, a command and an MCP tool carry no diff
- after `sessions prune` removed a run's stored texts, a replayed edit carries its summary and `diff unavailable: its stored text is gone`

Worker text and thinking arrive as they stream; output from side calls stays out of the conversation.
Text chunks carry `messageId` live and on replay.
The worker's text and thinking share the id of their model call.

Session updates:

- `session_info_update`: the editor's title or, by default, the task's headline
- `available_commands_update`: the [slash commands](slash-commands.md) the editor can offer for this run's mode.
  The front end handles [finding actions](#review-findings) without sending their text to the model.
  `abort`, `exit` and `detach` are task text over ACP, not terminal commands.
  The editor cancels through `session/cancel`.
- `usage_update` shows the last call's whole prompt over the model's context window (the `ctx N%` rule); nothing while the window is unknown.
  It includes cumulative USD when every call was priced, even at zero; a run metered only in plan points carries no cost.
- `plan`: the run's task list in depth-first order.
  A v1 editor advertising `clientCapabilities.plan: {}` receives `plan_update` with `planId: "tasks"` instead.
  The editor gets the complete list when the entries change, even to an empty list.
  Clearing the focus at the run's end sends a plan only if the entries change; `session/load` replays those updates.
    - the content is the task's title with its note in parentheses when present; every entry has `medium` priority
    - a pending task reads `pending`; a task in progress, or the one the worker is on, reads `in_progress`; a passed task reads `completed`
    - a failed task reads `pending` with ` (failed)` after its title, since ACP has no failed status
    - skipped and obsolete tasks are left out

## Images in a prompt

`initialize` answers `promptCapabilities.image`: a `session/prompt` may carry `image` blocks.

- the block's inline `data` is read; its `uri` is never opened
- a prompt with images needs no text block
- the images go with the task a first prompt starts, or with the instruction a later prompt resumes the run with, after the prompt's text
- the limits and the refusals are the ones [every image has](usage.md#images-with-a-message); a refused image answers the request with a JSON-RPC error that names it
- a prompt that is a directive (`/review`, `/parallel`) takes no image
- The request line limit is 9,786,712 bytes: 4 MiB plus the space to encode 4 MiB of image data as base64.

## Parallel work

`/parallel [SPEC --] TASK` starts child attempts on the [same terms as a run](usage.md#parallel-directive).
Repeat `/parallel` in the prompt to start another task.
A first prompt can dispatch these tasks without a parent model call.
By default, a run's model can [start and steer children](usage.md#the-parallel-tool) without `/parallel`.
Set `harness.parallel.tool = false` to withhold `parallel` and `steer_child` without disabling the directive.

Child steps appear as labelled messages in the parent conversation while the children run.
Each child budget update shows fresh input tokens, output tokens and spend since the child's execution began.
The parent relays a child's approval request with the child id in the title.
The children run in their own clones under the run's budget and sandbox settings.
They get no editor filesystem, terminal or connection.

## Review findings

Findings and dispositions appear as `[agent6]` transcript notices, not native review threads.
Commands act on the conversation's recorded run.
Use `/findings` to inspect [line-origin evidence](usage.md#session-findings).
[Code-review rules](usage.md#code-review-rules) come from the reviewed base tree.

Use `/fix` with `--resume` to confirm **Resume to fix** when the session is idle.
`--all` selects every open finding without a queued Fix.
Fix uses the stored reports and leaves the findings open.
It refuses a missing resume point rather than starting a new run.

Live disposition actions use the worker's IPC queue; their notices arrive when recorded.
Fix does not support mid-run steering through ACP.

## Receipts

The advertised `/receipt` command reads [testing, review and reversal evidence](usage.md#session-receipts) without calling the worker or rerunning checks.
Ask for a reversal in a subsequent prompt or a new isolated run; displayed git commands are explanations, not executable actions.

## Approvals

Use `/answer` for a [queued question](usage.md#answer-a-parked-prompt).
An ended run receives the answer on its next prompt, which resumes it.

`session/request_permission` carries every approval the CLI would prompt for:

- a command under `run_commands = "ask"`
- an MCP tool call the server's `approve` does not cover
- a `fetch` to a host outside the allow-list
- an unsandboxed autorun
- a new run on another run's branch

The editor renders the buttons; the request names the tool call it gates and carries the prompt as that call's title.
A prompt that gates no call (a pre-run question) announces a tool call of its own and closes it with the answer.
The prompt and its answer go through the same gate every front-end answers through, so `agent6 attach` and the web show the run as waiting; the answer journals `source: "acp"`, `"frontend"` when another surface answered it, or `"headless"` when the client cannot answer it.
The two pre-run questions, an unsandboxed autorun and a new run on another run's branch, come before the run starts and journal no answer.

- an unanswered request denies five minutes after it is sent
  - for a pre-run question, the run does not start
  - for any other approval, the answer journals `source: "timeout"`, and the run continues without it
- a command or an MCP tool call offers the four answers every front-end shares: "allow" (`allow_once`) and "deny" (`reject_once`) answer the one call, "allow all" (`allow_always`) grants that scope's later calls for the session, "deny all" (`reject_always`) withdraws the scope's tools for the session
- the answer journals `standing: true` for "allow all", "deny all" and "deny unlisted"
- an off-list `fetch` host offers "allow" (`allow_once`) for this URL, "allow host" (`allow_always`) and "deny host" (`reject_always`) for that host alone, "deny" (`reject_once`), and "deny unlisted" (`reject_always`) for every host off `sandbox.hosts`
- an off-list host a command reached under `sandbox.network = "listed"` offers the same but "allow"
- a standing "allow all", from the editor or an earlier front-end, answers each later call in that scope without asking the editor, and journals it as `approved: true` with `source: "session"` and the call's `call_id`

## Sessions

A session is one conversation in one directory.

- `session/new` carries an absolute `cwd`, a git repository, whose own layered config applies
  Each execution uses that directory without changing the connection process's cwd.
  A request that runs git in a directory (`session/new`, `session/options`, `session/list`, `session/load`, `session/resume`, `/receipt`) runs it under that directory's [`[git]` keys](security.md#7-git), and answers `-32603` with the error of a config that does not load.
- the first prompt starts an `agent6 run`; every later prompt resumes it with the text as its steering instruction (an execution that died before its first checkpoint leaves nothing to resume: the next prompt starts a new run, and the editor is told)
  After an undo on another surface, the next prompt follows the run's continuation.
- under v1 a busy session refuses a prompt rather than queueing it; under v2 the prompt [steers the run](#a-prompt-during-a-run)
- one connection runs one prompt at a time across its sessions, and a prompt on another session queues and says for which session it waits
- `session/list` (`cwd` optional, absolute) names the repository's resumable runs, newest first: agent6's run id as `sessionId`, the display title as `title`, the last activity as `updatedAt`; one page, no cursor.
  A run with no resumable state (a child, a run whose worktree is gone, a run with no checkpoint) is left out.
  A run with a live worker can be listed, but `session/resume` cannot open it yet.
  Without `cwd` it covers every repository the connection has a session open in.
- `session/set_title` trims and returns the `title` of an open session or a run listed on this connection.
  It stores the title beside the journal when the run exists, without changing the task.
  A blank title gets `-32602`; a missing session gets `-32002`.
- `session/resume` opens a conversation on a recorded run by that id, so an editor reopens its thread after a restart.
  Both `session/resume` and `session/load` send the listing's `title` and `updatedAt` in `session_info_update` after any replay.
  `session/resume` refuses a plan, an ask, a run whose worker is alive, or a run `agent6 resume` would refuse.
  It also refuses a run this connection has open for another directory or with a prompt in flight.
- `session/load` opens the recorded run like `session/resume`, replays its journal as ordered `session/update` notifications, then returns.
- `session/prompt` answers `end_turn` when the run finishes, a red gate included, and `max_turn_requests` at the turn cap.
  Both versions report `max_tokens` or `refusal` only for that explicit final `session.stop` reason.
  The run loop emits neither reason: a provider error or an exhausted budget stays an error.
  Invalid prompt parameters answer `-32602`.
  A failed execution, including a startup refusal such as `/compact` on an idle session, answers `-32603`; the reason arrives first as a message.
- `session/close` ends a conversation; a prompt in flight is cancelled first and answers `cancelled`.
- `$/cancel_request` names one unanswered prompt by `requestId`.
  When two requests share a prompt, cancelling one answers it with `-32800` and leaves the other running.
  Cancelling the last request cancels the prompt.
  After v2 answers with `messageId`, use `session/cancel` to stop the run.
- `session/cancel` cuts a model call in flight and ends a running foreground command at once, without waiting for or signalling the worker (the ACP server itself).
  The prompt answers `cancelled` (ACP's word) and the run's record reads `stopped`, as every operator stop does; what it had not yet committed stays in the tree for the next prompt, which resumes it.
  A prompt still queued answers `cancelled` at once.
  Cancellation releases an open permission wait without waiting for the client's reply.
  Late permission replies and responses to requests the server never sent are ignored.

### MCP servers from the editor

**Only enable this for a trusted editor.**
Set `enabled = true` under [`[mcp]`](config.md#mcp-and-mcpserversname-optional) and opt in to each transport separately.
Each execution, including a follow-up, discovers tools **before** any tool call asks for approval.

- `acp_stdio_servers = true`: the editor supplies programs.
  The [run's isolation](security.md#2-sandbox) applies: `none` leaves the programs unconfined and `container` skips them.
- `acp_http_servers = true`: the editor chooses HTTP or HTTPS endpoints and headers.
  Discovery sends requests [from the host](security.md#5-network), outside the command jail.
  Use HTTPS: plain HTTP exposes the headers, arguments and replies on the network path.

`initialize` advertises only transports enabled in the launch directory, including the `--config` layers.
The session directory's config must also permit each transport at setup and execution.
agent6 never offers the SSE transport.

- **v1:** There is no stdio capability flag.
  Send `name`, an absolute `command`, `args` and `env` (arrays, empty when unused).
  With `agentCapabilities.mcpCapabilities.http: true`, send `type: "http"`, `name`, `url` and `headers` (an array, empty when unused).
  agent6 skips unadvertised HTTP, switched-off or unsupported transports, relative commands and every occurrence of a duplicate name.
  One `[agent6]` notice after the successful reply lists the skipped entries by position and reason.
  The notice is not part of the replay.
- **v2:** With `capabilities.session.mcp.stdio: {}`, send `type: "stdio"`, `name` and an absolute `command`; `args` and `env` are optional.
  With `capabilities.session.mcp.http: {}`, send `type: "http"`, `name` and `url`; `headers` is optional.
  An unadvertised or switched-off transport, a relative command or a duplicate name rejects the request with `-32602` before registration or replay.
- **Both:** An invalid server name or one reserved by config, even for a disabled server, skips that entry alone.
  Each execution reports skips through `mcp.server_unavailable`.

For HTTP, use a URL with a host, an optional port from 1 to 65535 and no userinfo or fragment.
Each `headers` entry has a `name` (an HTTP field-name token) and a `value` (printable ASCII without leading or trailing spaces).
Invalid URLs or headers reject the request with `-32602` without quoting the input.
agent6 sends the editor's `Authorization` but [never uses the operator's sign-in](security.md#mcp-sign-in).
The transport ignores editor values for `Host`, `Accept`, `Accept-*`, `Content-*`, `Mcp-*`, `Origin`, `User-Agent`, `Last-Event-ID` and connection, framing and proxy headers, regardless of case.
This applies even when the transport omits the field.

`session/new`, `session/resume` and v1's `session/load` take the complete list.
Omitting `mcpServers` or sending `[]` means none.
Each successful open clears standing answers for editor servers, even for an identical list.
A refused request or `session/options` preview changes neither the list nor the answers.
The list stays in the ACP conversation: child runs, CLI resumes and detached resumes get none of it.

## Model and effort

`session/new`, `session/load` and `session/resume` answer with `configOptions`: two selects an editor shows as pickers.

- `session/options` previews setup for an absolute `cwd`, with `sessionId` for a recorded run, without opening or changing a session.
  A missing run gets `-32002`.
- Setup accepts `configOptions` in order: each entry names a `configId` and `value` with `type: "id"` (the default in v1).
  A malformed entry or duplicate id rejects setup with `-32602` before any pick applies.
  Unsupported picks are ignored; the reply shows the actual values.
- `model` (category `model`): the routes the configured providers offer, the list every other front-end's picker offers.
  Its current value is the route the next prompt runs: the picked one, else the one the run recorded, else the config's.
- `effort` (category `thought_level`): `inherit`, which takes the config's effort, then `auto`, `off`, `low`, `medium`, `high`, `xhigh` and `max`
- `session/set_config_option` picks a value for that session alone and answers with the complete list.
  The pick applies from the next prompt, a prompt that resumes the run included.
  It changes no running turn and writes no config file.
- a set is refused while a prompt runs on the session, and for an id or a value the session does not offer; the error says which
- `config_option_update` carries the complete list when agent6 changes it: a run cached a provider's listing, or recorded another route
- there is no `mode` option and no `modes`: an ACP session only opens runs
- a session with no route to run offers no option: its config names no model or broke after the session opened, and no run is recorded.
  The first prompt says why it cannot run.
- a run another front-end detaches to the background keeps the picked model and takes the config's effort

## What v2 changes

An editor that requests `protocolVersion: 2` gets the same runs through v2's messages.

### The prompt turn

- `session/prompt` answers `{messageId}` once the prompt's message is in the conversation, not when the run ends.
  A first prompt is in once its run has recorded it as the task.
  A later prompt is in once the resumed run has queued it as its steer.
- a `user_message` update carries the same `messageId` and the prompt's text
- `state_update` reports the session: `running` as work starts, `requires_action` while a permission request is open, `idle` as work ends
- the `idle` that ends the work carries its `stopReason`: `end_turn`, `max_turn_requests`, `max_tokens`, `refusal`, `cancelled` or `error`
- a run that fails after its message is in ends with `stopReason: "error"` and the JSON-RPC error object in `error`.
  A prompt that fails before that answers the request with the error.
- a command agent6 answers itself (`/receipt`, `/findings`, `/answer`, `/resolve`, `/reopen`) is a turn of its own: its message, `running`, its answer, `idle` with `end_turn`.
  Answered during a run, it reports no state.

### A prompt during a run

- a prompt that arrives while the session runs joins the run's steer queue, as [a message typed during a run](usage.md#follow-and-steer-a-run) does on every other surface
- it answers `{messageId}` once it is queued, and the run takes it at its next turn boundary
- if the run ends or is cancelled first, the steer waits in the queue: the next execution delivers the waiting steers in order before its own prompt reaches the model
- a steer the run handles as a directive (`/pin`, `/parallel`, a skill) is reported when it is sent, and a replay does not repeat it as a user message
- `abort`, `exit`, `detach` and `/undo` travel as task text; a composer command (`/compact`) or a malformed directive answers `-32602`
- a prompt that arrives before the execution has chosen its run answers `-32603`; send it again

### Retrying a prompt

- an omitted or null `idempotencyKey` means no key; otherwise it must be a string of 1 to 255 characters or the prompt answers `-32602`
- the message's id is derived from the session and the key, and the run's journal keeps that id with the message; the key itself is not stored
- a prompt whose key names a message the conversation holds answers that `messageId` and adds nothing, after a restart too
- a retry that arrives before the first request is answered shares its answer
- a prompt that answered an error left no message, so its key can be sent again
- the key of a command agent6 answered itself is known only while the session stays open on that connection

### Updates

- every message carries a `messageId`.
  A message from the journal is named by its row, and a prompt's message by the id its reply carried, so a replay names both as the live run did.
  The model's streamed text and thinking are chunks of one message per model call; every other message arrives whole.
- a tool call is created by its first `tool_call_update`, which carries its `title`, `name` and `kind`; there is no `tool_call`
- a call waiting on an approval or an answer reads `paused`, a denied one stays `paused` until its `failed` result, and a call the operator's stop cut short reads `cancelled`
- an edit's diff is one entry: `changes` names each file's `operation` (`add`, `delete`, `modify`) and absolute `path`, and `patch` holds a `git_patch` of them all.
  The patch gives an added or deleted file mode `100644`, since the stored change holds its text alone.
- the task list is a `plan_update` with `planId: "tasks"`
- `usage_update` carries `cost: null` when the run has no priced total
- each command and each command input carries its `type`

### Sessions and requests

- `session/new`, `session/options` and `session/resume` answer with `availableCommands` beside `configOptions`; an option's key is `configId`
- `session/resume` takes `replayFrom: {"type": "start"}` to replay the conversation, then sends `replay_complete`.
  Every resume sends `session_info_update` then an idle `state_update` before its reply.
  There is no `session/load`.
- `session/set_config_option` needs `type: "id"`
- `session/request_permission` carries the prompt as `title` and names the gated call as its `subject`; a prompt that gates no call has no subject.
  A request nobody waits on any more is cancelled with `$/cancel_request`.
- `session/close` replies after the cancelled work's last update, and closing a session that is not open succeeds.
  A close notification sends no reply.
- `session/cancel` ends with `idle` and `stopReason: "cancelled"`; a prompt cancelled before its message is in answers `-32800`
- an unknown session answers `-32002` with `data.sessionId`
- a request with a null `id`, and an `initialize` after another request, answer `-32600`
- a prompt block that is not `text`, `resource_link` or `image` answers `-32602`
- `capabilities.session.prompt.image` advertises image blocks

## Not implemented

- In both versions: the notification `auth/status_update`.
- `session/delete`: the operator removes a run's record (`agent6 sessions remove`).
- Mid-run steering under v1: v1 has no message for a prompt while the previous prompt is running.
- `fs/*` and `terminal/*` (v1): ACP lets the client own the filesystem and the terminal, and agent6 keeps both behind the jail the operator configured.
- Free-text answers to a waiting `ask_user` question: the editor gets option buttons only, so a waiting question without options is unanswered and not queued (see the [frontend cases](#approvals)); `/answer` takes any text.
- A question's [draft](usage.md#drafts): an editor's option button answers at once.
- Embedded resources in a prompt: text, `resource_link` and `image` blocks are read (a link rides in as its uri; the workspace boundary still decides what it reaches)
    - v1 drops an embedded resource, as `promptCapabilities.embeddedContext` says; v2 refuses the prompt
- [MCP servers from the editor](#mcp-servers-from-the-editor).
- Additional workspace roots from the editor: agent6 refuses a nonempty `additionalDirectories` list in both versions.

v2 parts agent6 does not send or serve:

- `notice`, `compaction_update`, `compaction_summary_chunk`, `terminal_update`, `terminal_output_chunk`, `subagent_update`, `session_message`, `session_message_chunk` and the `background` list: agent6's own lines are `[agent6]` agent messages, and child steps are labelled messages in the parent conversation
- `tool_call_content_chunk`: a tool call's content arrives whole in a `tool_call_update`
- `plan_removed`: the task list is the only plan, and it stays
- `tool_call/cancel`, `terminal/cancel`, `elicitation/create`, `elicitation/complete` and `systemPrompt`

v2 rules agent6 does not meet:

- a request before `initialize` is served as v1 instead of answering `-32600`
- `session/resume` of a session with a prompt in flight on the same connection is refused instead of synchronized

## Troubleshooting

- stdout is the protocol stream: nothing but JSON-RPC
- everything agent6 would print goes to stderr (the editor's agent logs)
- a wrapper echoing to stdout before exec'ing `agent6` breaks the connection irrecoverably; write to stderr

## As an MCP server

`agent6 mcp serve` speaks MCP over stdio, so another agent (an editor's own, or a second agent6 with `[mcp.servers]`) can use agent6's jail and run state.
The cwd's config decides everything: the sandbox the commands run in, and which tools exist at all.
At start it refuses a config `agent6 exec` refuses, `sandbox.isolation = "container"` included, and prints a run's sandbox warnings, all on stderr; stdout carries only JSON-RPC.
Under `container`, serve from [agent6 inside the container](cli.md#agent6-inside-the-container).

At revision `2026-07-28`, a client can send `server/discover`, `tools/list` or `tools/call` without a handshake.
Each request needs `io.modelcontextprotocol/protocolVersion` and `io.modelcontextprotocol/clientCapabilities` in `params._meta`.
`server/discover` lists the supported revisions and capabilities; both discovery and the tool list return `ttlMs: 0` and `cacheScope: "private"`.
An unsupported revision gets `-32022` with the requested and supported revisions; missing required metadata gets `-32602`.

For a handshake client, `initialize` answers with the requested revision when it is one of 2025-11-25, 2025-06-18, 2025-03-26 and 2024-11-05, and with 2025-11-25 otherwise.

By default, the server publishes only `get_task_graph` and `list_sessions`.

| Tool | Withheld when |
| --- | --- |
| `get_task_graph` (a run's task graph) | never |
| `list_sessions` (this repository's sessions) | never |
| `run_verify_command` (the configured gate, jailed) | no `[harness.verify] command`, or `[sandbox] run_commands` is not `allow` |
| `run_in_sandbox` (an argv, jailed) | `[sandbox] run_commands` is not `allow` |
| `apply_patch_in_sandbox` (a patch, then the gate) | either of the two above |

`run_commands = "ask"` withholds the command tools: the MCP boundary has no operator to prompt.
A request whose id is not an integer or a string gets `-32600` (invalid request) under a null id.
A call to an unknown or withheld tool gets JSON-RPC error `-32602` (invalid params), which names the reason.
Arguments that fail the tool's published schema come back as a tool result with `isError` set, so the calling model can correct them.
A failure inside agent6 answers `-32603` (internal error) with no detail, and the server keeps serving; the detail goes to stderr.

```jsonc
// Zed: settings.json -- agent6's jail as another agent's tool surface
{
  "context_servers": {
    "agent6": { "command": "agent6", "args": ["mcp", "serve"] }
  }
}
```

The tools reach the repository the server was started in, under that repository's sandbox policy; `list_sessions` and `get_task_graph` read its state dir and nothing else.

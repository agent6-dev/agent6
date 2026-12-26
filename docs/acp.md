# Editor integration

Configure your editor to start `agent6 acp` to drive a run or [`agent6 mcp serve`](mcp.md#serve-agent6-over-mcp) to give another agent access to tools.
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

## Sign-in

The editor appends `connect` to the launch command and runs `agent6 acp connect` in a separate terminal in the launch directory.
This runs `agent6 connect`, which asks for the provider.

`session/new`, `session/load` and `session/resume` check the default model in the request's `cwd`, which can differ from the launch directory.
If that default is missing or lacks a credential it needs, agent6 refuses before opening a session or replaying history.
After configuring the default or signing in, retry the request on the same connection.

Each `auth/status` request rereads the launch directory's config and reports one `state`:

- `authenticated`: a saved or environment key, a configured `token_command` or Claude Code login source, or a bound OAuth grant that is current or renewable
- `not_required`: the provider sets `auth_style = "none"`, or it is an `openai` or `responses` provider with no key, `token_command` or `api_key_env`
- `unauthenticated`: the default model, its provider or a required credential is missing or unusable
- `unknown`: agent6 cannot read the config or the required secrets file

## Sign-out

`agent6 acp` rereads the launch directory's default model, including the launch command's `--config` files.
Sign-out removes that provider's entry from `secrets.toml` without changing settings.
This affects every directory that uses the saved credential.
Check `auth/status` again: a key from `api_key_env` stays in use.

## Sessions

A session is one conversation in one directory.

- `session/new` carries an absolute `cwd`, a git repository, whose own layered config applies
- the first prompt starts an `agent6 run`; every later prompt resumes it with the text as its steering instruction (an execution that died before its first checkpoint leaves nothing to resume: the next prompt starts a new run, and the editor is told)
- under v1 a busy session refuses a prompt rather than queueing it; under v2 the prompt [steers the run](#what-v2-changes)
- one connection runs one prompt at a time across its sessions, and a prompt on another session queues and says for which session it waits
- `session/list` (`cwd` optional, absolute) names the repository's resumable runs, newest first: agent6's run id as `sessionId`, the display title as `title`, the last activity as `updatedAt`; one page, no cursor.
- `session/set_title` trims and returns the `title` of an open session or a run listed on this connection.
- `session/resume` opens a conversation on a recorded run by that id, so an editor reopens its thread after a restart.
  If a later prompt replaced that run, its id opens the replacement.
- `session/load` opens the recorded run like `session/resume`, replays the conversation as ordered `session/update` notifications, then returns.
- `session/prompt` answers `end_turn` when the run finishes, a red gate included, and `max_turn_requests` at the turn cap.
- `session/close` ends a conversation; a prompt in flight is cancelled first and answers `cancelled`.
- `session/cancel` cuts a model call in flight and ends a running foreground command at once, without waiting for or signalling the worker (the ACP server itself).

## What the editor sees

ACP sends the editor updates from the same journal as `agent6 attach`: reasoning, each tool call and its outcome, automatic commits and how the run ended.

ACP v1 reports a tool call at dispatch, while it waits and when it ends:

- `tool_call` (`in_progress`) when the run dispatches it, `tool_call_update` (`completed` or `failed`, with the output) when its result lands
- a call waiting on an approval or an `ask_user` answer is updated to `pending` while its prompt is open

An edit shows as a diff.

Session updates:

- `available_commands_update`: the [slash commands](slash-commands.md) the next prompt can use, sent when a new run starts; under v1 also after each setup reply, and at a start only if the list changed.
  `abort`, `exit` and `detach` are task text over ACP, not terminal commands; a lone `/undo` is refused.
- `usage_update` shows the last request's whole prompt over the model's context window (the `ctx N%` rule); nothing while the window is unknown.
- `plan`: the run's task list in depth-first order.

## Approvals

`session/request_permission` carries every approval the CLI would prompt for:

- a command, where `run_commands` asks
- an MCP tool call the server's `approve` does not cover
- a `fetch` to a host outside the allow-list
- an unsandboxed autorun
- a new run on another run's branch

An unanswered request denies five minutes after it is sent.
A command or an MCP tool call offers the four answers every front-end shares: "allow" (`allow_once`) and "deny" (`reject_once`) answer the one call, "allow all" (`allow_always`) grants that scope's later calls for the session, "deny all" (`reject_always`) withdraws the scope's tools for the session.
An off-list `fetch` host offers "allow" (`allow_once`) for this URL, "allow host" (`allow_always`) and "deny host" (`reject_always`) for that host alone, "deny" (`reject_once`), and "deny unlisted" (`reject_always`) for every host off `sandbox.hosts`.

## Model and effort

`session/new`, `session/load` and `session/resume` answer with `configOptions`: two selects an editor shows as pickers.

- `model` (category `model`): the roles you added, each with its model as the description (for the role the session keeps, the model it runs), then the routes the configured providers offer.
  Its current value is what the next prompt runs: the picked one, else the role or the route the run recorded, else the config's route.
- `effort` (category `thought_level`): `inherit`, which takes the config's effort with the next prompt, then `auto`, `off`, `low`, `medium`, `high`, `xhigh` and `max`.
  The current value is the first that applies: your chosen effort, the recorded effort if you chose no model, or `inherit`.
- `session/set_config_option` picks a value for that session alone and answers with the complete list.
  During a run the pick applies before the next model call; otherwise it applies from the next prompt.
- a run another front-end detaches to the background keeps the picked model and effort

## Images in a prompt

`initialize` answers `promptCapabilities.image`: a `session/prompt` may carry `image` blocks, within the [message limits](usage.md#files-and-images-in-a-message).

## Parallel work

`/parallel [SPEC --] TASK` starts child attempts on the [same terms as a run](usage.md#worktrees-and-parallel-attempts).
Child steps appear as labelled messages in the parent conversation while the children run.

## Review findings

Use `/findings` to inspect [line-origin evidence](formats.md#lineorigin).
Use `/fix` with `--resume` to confirm **Resume to fix** when the session is idle.
`/resolve` takes a [disposition](usage.md#review-and-findings) and a reason.
The advertised `/receipt` command reads [testing, review and reversal evidence](usage.md#review-and-findings) without calling the worker or rerunning checks.

## MCP servers from the editor

Turning these on, and what each trusts: [Servers from the editor](mcp.md#servers-from-the-editor).

`initialize` advertises only transports enabled in the launch directory, including the `--config` layers.
The session directory's config must also permit each transport at setup and execution.
agent6 never offers the SSE transport.
Under v1, one `[agent6]` notice after the successful reply lists the skipped entries by position and reason.
Each execution reports skips through `mcp.server_unavailable`.

## Troubleshooting

- stdout is the protocol stream: nothing but JSON-RPC
- everything agent6 would print goes to stderr (the editor's agent logs)
- a wrapper echoing to stdout before exec'ing `agent6` breaks the connection irrecoverably; write to stderr

## Protocol versions

agent6 serves ACP v1 and v2, one version per connection.
Tests check outgoing frames against `schema-v1.39.0` and `schema-v2.0.0-beta.8` (Preview).
The message names and examples use v1 unless [v2](#what-v2-changes) is specified.

## What v2 changes

An editor that requests `protocolVersion: 2` gets the same runs through v2's messages.

- `session/prompt` answers `{messageId}` once the prompt's message is in the conversation, not when the run ends.
- `state_update` reports the session: `running` as work starts, `requires_action` while a permission request is open, `idle` as work ends
- the `idle` that ends the work carries its `stopReason`: `end_turn`, `max_turn_requests`, `max_tokens`, `refusal`, `cancelled` or `error`
- a run that fails after its message is in ends with `stopReason: "error"` and the JSON-RPC error object in `error`.
  A run that fails before that carries the error in both its `idle` and the prompt's reply.
- a prompt that arrives while the session runs joins the run's steer queue, as [a message typed during a run](usage.md#follow-and-steer-a-run) does on every other surface
  The server returns `{messageId}` when it queues the prompt for the next turn boundary (`session/cancel` ends prompts sent before it, while prompts sent after it proceed once the run ends).
- a prompt whose `idempotencyKey` names a message the conversation holds answers that `messageId` and adds nothing, after a restart too
- a tool call is created by its first `tool_call_update`, which carries its `title`, `name` and `kind`; there is no `tool_call`
- a call waiting on an approval or an answer reads `paused`, a denied one stays `paused` until its `failed` result, and a call the operator's stop cut short reads `cancelled`
- an edit's diff is one entry: `changes` names each file's `operation` (`add`, `delete`, `modify`) and absolute `path`, and `patch` holds a `git_patch` of them all.
- the task list is a `plan_update` with `planId: "tasks"`
- `session/new`, `session/options` and `session/resume` answer with `availableCommands` beside `configOptions`; an option's key is `configId`
- `session/resume` takes `replayFrom: {"type": "start"}` to replay the conversation, then sends `replay_complete`.
  There is no `session/load`.
- `session/set_config_option` needs `type: "id"`
- `session/request_permission` carries the prompt as `title` and names the gated call as its `subject`; a prompt that gates no call has no subject.

## Not implemented

- In both versions: the notification `auth/status_update`.
- `session/delete`: the operator removes a run's record (`agent6 sessions remove`).
- Mid-run steering under v1: v1 has no message for a prompt while the previous prompt is running.
- `fs/*` and `terminal/*` (v1): agent6 keeps both behind the jail the operator configured.
- Free-text answers to a waiting `ask_user` question: the editor gets option buttons only, so a waiting question without options is unanswered and not queued; `/answer` takes any text.
- A question's [draft](usage.md#answer-questions-and-approvals): an editor's option button answers at once.
- Embedded resources in a prompt: text, `resource_link` and `image` blocks are read
- The SSE transport for [MCP servers from the editor](#mcp-servers-from-the-editor).
- Additional workspace roots from the editor: agent6 refuses a nonempty `additionalDirectories` list in both versions.

v2 parts agent6 does not send or serve:

- `notice`, `compaction_update`, `compaction_summary_chunk`, `terminal_update`, `terminal_output_chunk`, `subagent_update`, `session_message`, `session_message_chunk` and the `background` list
- `tool_call_content_chunk`: a tool call's content arrives whole in a `tool_call_update`
- `plan_removed`: the task list is the only plan, and it stays
- `tool_call/cancel`, `terminal/cancel`, `elicitation/create`, `elicitation/complete` and `systemPrompt`

v2 rules agent6 does not meet:

- a request before `initialize` is served as v1
- `session/resume` of a session with a prompt in flight on the same connection is refused instead of synchronized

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

A session is one conversation in one directory whose own layered config applies: a git repository, or a folder that [`git.auto_init`](config.md#git) makes one.
The first task starts an `agent6 run`.
After the run stops, a follow-up resumes it or starts a new run if it left no resume point.
One connection runs one execution at a time across its sessions.
The editor gets updates from the same journal as `agent6 attach`: reasoning, each tool call and its outcome, automatic commits and how the run ended.
The prompt takes [slash commands](slash-commands.md); `abort`, `exit` and `detach` are task text over ACP, not terminal commands, and a lone `/undo` is refused.

## Sign-in

An editor with terminal sign-in runs `agent6 acp connect` in a separate terminal in the launch directory.
This runs `agent6 connect`, which asks for the provider.

`session/new`, `session/load` and `session/resume` check the default model in the request's `cwd`, which can differ from the launch directory.
If that default is missing or lacks a credential it needs, agent6 refuses before opening a session or replaying history.
After configuring the default or signing in, retry the request on the same connection.

Each `auth/status` request rereads the launch directory's config and reports one `state`:

| `state` | When |
|---|---|
| `authenticated` | a saved or environment key, a configured `token_command` or Claude Code login source, or a bound OAuth grant that is current or renewable |
| `not_required` | the provider sets `auth_style = "none"`, or it is an `openai` or `responses` provider with no key, `token_command`, `api_key_env` or `oauth` table |
| `unauthenticated` | the default model, its provider or a required credential is missing or unusable |
| `unknown` | agent6 cannot read the config or the required secrets file |

## Sign-out

In v2, sign-out requires an editor with terminal sign-in.
`agent6 acp` rereads the launch directory's default model, including the launch command's `--config` files.
Sign-out removes that provider's entry from `secrets.toml` without changing settings.
This affects every directory that uses the saved credential.
Check `auth/status` again: a key from `api_key_env` stays in use.
Sign out of [Claude Code](providers.md#claude-code-subscription) separately.

## Approvals

`session/request_permission` carries every approval the CLI would prompt for ([Approvals](security.md#approvals)).
An unanswered request denies five minutes after it is sent.

| Button | ACP kind | Answers |
|---|---|---|
| allow or allow once | `allow_once` | the one call, or the one URL of an off-list `fetch` |
| deny | `reject_once` | the one call |
| allow all for this session | `allow_always` | that scope's later calls, for a command or an MCP tool call |
| deny all for this session | `reject_always` | withdraws the scope's tools |
| allow host for this session | `allow_always` | that host alone, for an off-list `fetch` |
| deny host for this session | `reject_always` | that host alone |
| deny unlisted for this session | `reject_always` | every host off `sandbox.hosts` |

## Model and effort

`session/new`, `session/load` and `session/resume` answer with `configOptions`: two selects an editor shows as pickers.
`session/set_config_option` picks a value for that session alone.
During a run the pick applies before the next model call; otherwise it applies from the next prompt.

| Picker | Offers |
|---|---|
| `model` | the roles you added, each with its model as the description, then the routes the configured providers offer |
| `effort` | `inherit`, which takes the config's effort with the next prompt, then `auto`, `off`, `low`, `medium`, `high`, `xhigh` and `max` |

## Images in a prompt

`initialize` answers `promptCapabilities.image`: a `session/prompt` may carry `image` blocks, within the [message limits](usage.md#files-and-images-in-a-message).

## Parallel work

[`/parallel [SPEC --] TASK`](cli.md#parallel-spec) starts child attempts on the [same terms as a run](usage.md#worktrees-and-parallel-attempts).
Child steps appear as labelled messages in the parent conversation while the children run.

## Review findings

Use `/findings` to inspect [line-origin evidence](formats.md#lineorigin).
Use `/fix` with `--resume` to confirm **Resume to fix** when the session is idle.
`/resolve` takes a [disposition](usage.md#review-and-findings) and a reason.
The advertised `/receipt` command reads [testing, review and reversal evidence](usage.md#review-and-findings) without calling the worker or rerunning checks.

## MCP servers from the editor

Turning these on, and what each trusts: [Servers from the editor](mcp.md#servers-from-the-editor).

## Troubleshooting

- stdout is the protocol stream: nothing but JSON-RPC
- look for diagnostics on stderr (the editor's agent logs)
- a wrapper echoing to stdout before exec'ing `agent6` breaks the connection irrecoverably; write to stderr

## Protocol versions

agent6 serves ACP v1 and v2, one version per connection.
Tests check outgoing frames against `schema-v1.39.0` and `schema-v2.0.0-beta.8` (Preview).
The message names on this page are v1's.
v2 has no `session/load`: `session/resume` takes `replayFrom: {"type": "start"}` to replay the conversation.

## Not implemented

- In both versions: the notification `auth/status_update`.
- `session/delete`: the operator removes a run's record (`agent6 sessions remove`).
- Mid-run steering under v1: a busy session refuses a prompt rather than queueing it; under v2 the prompt [steers the run](usage.md#follow-and-steer-a-run).
- `fs/*` and `terminal/*` (v1): agent6 keeps both behind the jail the operator configured.
- Free-text answers to a waiting `ask_user` question: if any question lacks options, agent6 leaves the set unanswered without queuing it.
  `/answer` takes text for a pending set.
- A question's [draft](usage.md#answer-questions-and-approvals): an editor's option button answers at once.
- Embedded resources in a prompt: text, `resource_link` and `image` blocks are read
- The SSE transport for [MCP servers from the editor](mcp.md#servers-from-the-editor).
- Additional workspace roots from the editor: agent6 refuses a nonempty `additionalDirectories` list in both versions.

v2 parts agent6 does not send or serve:

- `notice`, `compaction_update`, `compaction_summary_chunk`, `terminal_update`, `terminal_output_chunk`, `subagent_update`, `session_message`, `session_message_chunk` and the `background` list
- `tool_call_content_chunk`: a tool call's content arrives whole in a `tool_call_update`
- `plan_removed`: the task list is the only plan, and it stays
- `tool_call/cancel`, `terminal/cancel`, `elicitation/create`, `elicitation/complete` and `systemPrompt`

v2 rules agent6 does not meet:

- a request before `initialize` is served as v1
- `session/resume` of a session with a prompt in flight on the same connection is refused instead of synchronized

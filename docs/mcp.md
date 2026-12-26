# MCP

## Add a server

MCP servers, spawned (`command`) or connected (`url`); tools appear as `mcp__<name>__<tool>` in run mode only (plan, ask, machine and reviewer sessions never offer them: agent6 cannot classify an external tool as read-only).
A server name is ASCII letters, digits, `-` and `_`, without `__` and not ending in `_`, since that tool name splits at the first `__`.
The model chooses the arguments, so each call is approved like a command (`approve`); audit each server like a `run_command` allow-list.
[`mcp.enabled`](config.md#mcp-and-mcpserversname-optional) turns MCP on; that table lists every server setting.

```
agent6 mcp add files -- npx -y @modelcontextprotocol/server-filesystem .
agent6 mcp add browser --url http://127.0.0.1:8931/mcp --token-env PW_TOKEN
agent6 mcp list
agent6 mcp remove files
```

`agent6 mcp remove <name>` deletes the server's stored environment or signs out, then drops the global config entry (`--repo` for the per-repo one): `config unset` cannot, and dropping its `command`/`url` is refused.

## Sign in to a server

For a configured stdio server, `agent6 config set --secret mcp.servers.NAME.env.VARIABLE VALUE` sets one [private environment variable](security.md#mcp-replies); `agent6 config unset --secret mcp.servers.NAME.env.VARIABLE` removes it.
`agent6 mcp list` and a successful `agent6 check mcp` show the variable names only.

A `url` MCP server that answers `401` takes a sign-in in place of `token_env`:

```sh
agent6 connect mcp.tracker              # sign in
agent6 connect mcp.tracker --status     # the stored sign-in; never refreshes
agent6 connect mcp.tracker --logout     # revoke at the sign-in service, then delete
```

- `--flow browser` opens the browser and takes the redirect on `127.0.0.1:10106`.
  `--flow paste` prints the address to open on any machine; paste the address the browser lands on, a page that does not load.
  The default, `auto`, uses the browser when one is available.
- A client registered by hand at the sign-in service goes in `mcp.servers.<name>.oauth_client_id`; agent6 asks for its secret when the service requires one.
- `agent6 mcp add NAME --url URL` signs in the same way when the server answers `401`, lists the tools, and only then writes the entry and the sign-in; `--oauth-client-id ID` sets `oauth_client_id`.
- A run never signs in: without a usable sign-in, a server is skipped at start, or its call fails, with `needs a sign-in: run agent6 connect mcp.<name>`.
- `agent6 mcp list` shows the stored sign-in without dialling: `signed in (expires in 42min, refreshes)`, or `sign-in expired` when it holds no refresh token.
  `agent6 check mcp` adds the same state to a server that passes, and fails one that needs a sign-in.
- What a sign-in dials, and where the tokens live: [MCP sign-in](security.md#mcp-sign-in).

## Confine a spawned server

A spawned server runs as a jailed child by default (its own `[mcp.servers.<name>.sandbox]` policy; `unconfined = true` opts out) with a curated env (never your provider keys; `pass_env` adds named vars); a `url` server is a process you run and confine yourself.
A spawned server's `[sandbox]` block names what it needs on top of the sandbox a `run_command` gets.

```toml
[mcp.servers.notes]
command = ["npx", "-y", "@modelcontextprotocol/server-filesystem", "/home/you/notes"]

[mcp.servers.notes.sandbox]
extra_write_paths = ["~/notes"]   # additive; includes read access
```

What a spawned server can reach: [Sandbox](security.md#2-sandbox) and [Network](security.md#5-network).

## Servers from the editor

Set both `enabled = true` and `acp_stdio_servers = true` under `[mcp]` only if you trust the [editor's programs](acp.md#mcp-servers-from-the-editor).
Each ACP execution starts them before any tool call asks for approval.
They run under the [run's isolation](security.md#2-sandbox), unconfined at `none` and skipped at `container`.
With `enabled = true`, `acp_http_servers = true` separately trusts the editor to choose HTTP or HTTPS endpoints and headers.
Discovery sends requests from the host outside the jail before tool approval.
Plain HTTP exposes headers and tool traffic on the network path.
Editor endpoints get neither your sign-in nor `token_env`.

## When a server fails

For each rejected editor entry or failed server start, agent6 records `mcp.server_unavailable` and shows the reason in the conversation.
The run continues even if no server starts.
A request for elicitation, sampling or roots fails: agent6 supplies none of these inputs.
A run journals one `mcp.tools_skipped` event per server; every surface names the first 20 skipped tools of a server with the reason and counts the rest.
`agent6 check mcp` probes under the run's sandbox with the repository bound read-only and skips a server it cannot hold that way ([the rule](security.md#2-sandbox)).

## Serve agent6 over MCP

`agent6 mcp serve` speaks MCP over stdio, so another agent (an editor's own, or a second agent6 with `[mcp.servers]`) can use agent6's jail and run state.
The cwd's config decides everything: the sandbox the commands run in, and which tools exist at all.
At start it refuses a config `agent6 exec` refuses, `sandbox.isolation = "container"` included, and prints a run's sandbox warnings, all on stderr; stdout carries only JSON-RPC.
Under `container`, serve from [agent6 inside the container](cli.md#agent6-inside-the-container).

By default, the server publishes `get_task_graph` and `list_sessions`, and `run_in_sandbox` only where `run_commands` resolves to `"allow"`.

| Tool | Withheld when |
| --- | --- |
| `get_task_graph` (a run's task graph) | never |
| `list_sessions` (this repository's sessions) | never |
| `run_verify_command` (the configured gate, jailed) | no `[harness.verify] command`, or `[sandbox] run_commands` asks or is `deny` |
| `run_in_sandbox` (an argv, jailed) | `[sandbox] run_commands` asks or is `deny` |
| `apply_patch_in_sandbox` (a patch, then the gate) | either of the two above |

`run_commands = "ask"` withholds the command tools, and so does `"auto"` where it asks: the MCP boundary has no operator to prompt.

```jsonc
// Zed: settings.json -- agent6's jail as another agent's tool surface
{
  "context_servers": {
    "agent6": { "command": "agent6", "args": ["mcp", "serve"] }
  }
}
```

The tools reach the repository the server was started in, under that repository's sandbox policy; `list_sessions` and `get_task_graph` read its state dir and nothing else.

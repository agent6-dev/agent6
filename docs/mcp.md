# MCP

## Add a server

An MCP tool can send the model [static images](security.md#media) within `read_file`'s image limits.

```sh
agent6 config set mcp.enabled true      # turns MCP on
agent6 mcp add files -- npx -y @modelcontextprotocol/server-filesystem .        # spawned (command)
agent6 mcp add browser --url http://127.0.0.1:8931/mcp --token-env PW_TOKEN    # connected (url)
agent6 mcp list
agent6 mcp remove files                 # --repo for the per-repo entry
```

- Configured tools appear as `mcp__<name>__<tool>` in `run`, `ask` and `plan`. Editor tools appear only in `run`.
- [`mcp.servers.<name>.tools = ["read_file"]`](config.md#mcp-and-mcpserversname-optional) offers only the server's `read_file` tool.
- A server name is ASCII letters, digits, `-` and `_`, without `__` and not ending in `_`, since that tool name splits at the first `__`.
- The model chooses the arguments, so audit each server before disabling [approval prompts](security.md#mcp) in `run` with `approve = "allow"`.
- `agent6 mcp remove <name>` signs out and deletes the server's private fields, then drops the config entry: `config unset` cannot, and dropping its `command`/`url` is refused.

## Web search

Exa hosts a search server that takes no key:

```bash
agent6 mcp add search --url https://mcp.exa.ai/mcp
agent6 config set mcp.enabled true
```

The model gets `mcp__search__web_search_exa` and `mcp__search__web_fetch_exa`.
Each call asks first (`approve = "ask"`, the default), and Exa receives each query.
A provider's hosted search needs no server: [Network](security.md#network).

## Sign in to a server

```sh
# A stdio server: one private environment variable.
agent6 config set --secret mcp.servers.NAME.env.VARIABLE VALUE
agent6 config unset --secret mcp.servers.NAME.env.VARIABLE

agent6 config set --secret mcp.servers.NAME.headers.x-api-key VALUE  # a private header for a url server
# If the first request needs the header: agent6 config set mcp.servers.NAME.url URL, then set the header, then agent6 check mcp.

# A url server that answers 401: a sign-in in place of token_env.
agent6 connect mcp.tracker              # sign in
agent6 connect mcp.tracker --status     # show the sign-in and list tools with a current token, without refreshing
agent6 connect mcp.tracker --logout     # try revocation, then delete the local sign-in
```

| `--flow` | Sign-in |
|---|---|
| `auto` (default) | uses the browser when one is available |
| `browser` | opens the browser and takes the redirect on `127.0.0.1:10106` |
| `paste` | prints the address to open on any machine; paste the address the browser lands on, a page that does not load |

- `agent6 mcp add NAME --url URL` signs in the same way when the server answers `401`, lists the tools, and only then writes the entry and the sign-in.
- A client registered by hand at the sign-in service goes in `mcp.servers.<name>.oauth_client_id` (`--oauth-client-id ID` on `mcp add`); agent6 asks for its secret when the service requires one.
- A run never signs in: if a server needs a sign-in, agent6 skips it at start or the call fails with an error that names `agent6 connect mcp.<name>`.
- `agent6 mcp list` shows the stored sign-in without dialling.
  `agent6 check mcp` adds the same state to a server that passes, and fails one that needs a sign-in.
- Both show [private headers](security.md#mcp) and stdio variables by name only, stdio variables on `check mcp` only when it passes.
- What a sign-in dials, and where the tokens live: [MCP](security.md#mcp).

## Confine a spawned server

A spawned server runs as a jailed child by default, with a curated environment: never your provider keys, and `pass_env` adds named variables.
Its `[sandbox]` block names what it needs on top of the sandbox a `run_command` gets, and `unconfined = true` there opts out.
agent6 connects to a [`url` server](security.md#mcp) without confining it.

```toml
[mcp.servers.notes]
command = ["npx", "-y", "@modelcontextprotocol/server-filesystem", "/home/you/notes"]

[mcp.servers.notes.sandbox]
extra_write_paths = ["~/notes"]   # additive; includes read access
```

What a spawned server can reach: [Sandbox](security.md#sandbox) and [Network](security.md#network).

## Servers from the editor

Turn these on only if you trust the editor's programs and endpoints: each ACP execution starts or contacts them before any tool call asks for approval.

| Editor server | Under `[mcp]` | Effect |
|---|---|---|
| stdio program | `enabled = true` and `acp_stdio_servers = true` | It runs under the [run's isolation](security.md#sandbox), unconfined at `none` and skipped at `container`. |
| HTTP or HTTPS endpoint | `enabled = true` and `acp_http_servers = true` | The editor chooses the endpoint and its headers. Discovery sends requests from the host outside the jail. Plain HTTP exposes headers and tool traffic on the network path. |

- Editor endpoints get neither your sign-in nor `token_env`.
- `initialize` checks the launch directory's config (including `--config` layers) before offering HTTP in either version or stdio in v2.
  The session directory's config must permit each transport at setup and execution.
- After successful setup, v1 lists skipped entries by position and reason in one notice.
- agent6 never offers the SSE transport.

## When a server fails

- A server fails to start if `tools/list` omits a name in `mcp.servers.<name>.tools`.
- For each skipped editor entry or failed server start, agent6 records `mcp.server_unavailable` and shows the reason in the conversation.
  The run continues even if no server starts.
- A request for elicitation, sampling or roots fails: agent6 supplies none of these inputs.
- For each server with skipped tools, agent6 records one `mcp.tools_skipped` event per execution.
  Each surface names the first 20 skipped tools with reasons and counts the rest.
- `agent6 check mcp` probes spawned servers under the run's sandbox with the repository read-only and skips those it cannot confine that way.

## Serve agent6 over MCP

`agent6 mcp serve` speaks MCP over stdio, so another agent (an editor's own, or a second agent6 with `[mcp.servers]`) can use agent6's jail and run state.

```jsonc
// Zed: settings.json -- agent6's jail as another agent's tool surface
{
  "context_servers": {
    "agent6": { "command": "agent6", "args": ["mcp", "serve"] }
  }
}
```

- The cwd's config decides the sandbox the commands run in and which tools exist at all.
- The tools reach the repository the server was started in; `list_sessions` and `get_task_graph` read its state dir.
- At start it refuses a config `agent6 exec` refuses, `sandbox.isolation = "container"` included, and prints a run's sandbox warnings, all on stderr; stdout carries only JSON-RPC.
  Under `container`, serve from [agent6 inside the container](cli.md#agent6-inside-the-container).

| Tool | Withheld when |
| --- | --- |
| `get_task_graph` (a run's task graph) | never |
| `list_sessions` (this repository's sessions) | never |
| `run_verify_command` (the configured gate, jailed) | no `[harness.verify] command`, or `[sandbox] run_commands` asks or is `deny` |
| `run_in_sandbox` (an argv, jailed) | `[sandbox] run_commands` asks or is `deny` |
| `apply_patch_and_verify` (a patch, then the gate) | either of the two above |

`run_commands = "ask"` withholds the command tools, and so does `"auto"` where it asks: the MCP boundary has no operator to prompt.

## Keys

[Configuration](config.md#mcp-and-mcpserversname-optional) lists every MCP setting with its default.

| Key | Use |
|---|---|
| `mcp.enabled` | turns MCP on |
| `mcp.acp_stdio_servers`, `mcp.acp_http_servers` | [servers from the editor](#servers-from-the-editor) |
| `mcp.servers.<name>.approve` | whether a call asks first |
| `mcp.servers.<name>.oauth_client_id` | a client registered by hand at the [sign-in service](#sign-in-to-a-server) |
| `mcp.servers.<name>.pass_env` | variables added to a [spawned server's](#confine-a-spawned-server) environment |
| `mcp.servers.<name>.sandbox` | what a spawned server needs beyond a command's sandbox |
| `mcp.servers.<name>.token_env` | a `url` server's token, in place of a sign-in |
| [`mcp.tool_search_threshold`](config.md#mcp-and-mcpserversname-optional) | above this many offered MCP tools across servers (default `10`, `0` disables search), load up to five definitions per `mcp_tool_search` call and keep them across resume and `/clear` |

A load costs a model round trip and changes the tool list, so budget for one more read of the conversation.

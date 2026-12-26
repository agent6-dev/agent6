# Changelog

All notable changes to agent6 are documented in this file, the format is based on [Keep a Changelog](https://keepachangelog.com/en/2.0.0/).

agent6 is at version 0.x and unstable: every release may break config keys, saved formats and commands.
A renamed or removed config key stops the config from loading with a message that names what to write instead.

## [Unreleased]

### Added

- `/clear` drops earlier turns and summaries before a live run's next model call.

### Changed

- Config load refuses `temperature` on Anthropic when `effort` enables thinking.
  Remove `temperature` or set `effort = "off"`.

## [0.0.47] - 2026-12-08

### Added

- `sandbox.network = "listed"` lets a jailed command reach only the hosts in `sandbox.hosts` and the hosts the session allows, over https on port 443 through agent6's proxy; it needs `full` `sandbox.isolation`.
- Under `"listed"`, a command's result lists each connection the proxy refused, and agent6 asks about each refused host once the command returns.
- `sandbox.hosts_unlisted` sets what `fetch`, and a command under `"listed"`, do with a host off `sandbox.hosts`: `"ask"` (the default) or `"deny"`.
- A host prompt offers "allow host", "deny host" and "deny unlisted", and `agent6 answer ID deny-unlisted` gives the last from the command line.
- `git.backend = "gitoxide"` (experimental) runs agent6's own git operations through the agent6-gitoxide helper in place of the `git` program; agent6's wheels do not include the helper.
- `agent6 connect mcp.<name>` signs in to a `url` MCP server that answers `401`, after it prints the server, the sign-in service and the scopes and asks to continue.
  `--status` shows the stored sign-in, and `--logout` revokes it.
- `agent6 mcp add NAME --url URL` signs in when the server asks, with `--oauth-client-id ID` for a client registered by hand, and `agent6 mcp remove` signs out first.
- agent6 speaks MCP revision 2026-07-28 (stateless requests), as a client and in `agent6 mcp serve`, and falls back to the `initialize` handshake of the earlier revisions; `mcp.servers.<name>.protocol_version` pins one.
- Answers to a question set are a draft until you send them, on the web, in the TUI, in a terminal dialog and in `agent6 answer`.
- One list holds every open question set of the repository: the web **Questions** page, the TUI **Questions** screen, and `agent6 answer` with no session.
- `--image PATH` sends up to four images with the task of `agent6 run` or `agent6 plan`, or with an `agent6 ask` question.
- When `read_file`, `list_dir`, `outline`, `apply_edit` or `apply_patch` first touches a folder below the working directory, each `AGENTS.md` between the two is added to that tool's result, once per run.
- The verify and setup commands come from the `AGENTS.md` nearest the working directory that states one.
- `agent6 machine install`, `update` and `remove` keep machines in the data directory, so any repository runs one by name.
  Install takes a file, a folder or a git repository and runs nothing from it.
- Jailed commands can read and run the files of each skill `use_skill` serves.
- `harness.memory` sets what a run does with the memory store: `"write"` (the default), `"read"` or `"off"`.
- On the web, a click copies a commit hash, a session id, a ref name, a path or a command line, and a code block has a copy button.
- On the web Git page, Shift+click or Shift+Enter on a graph row compares it with the opened commit.
- On the web Files page, each line number links to its line, and an HTML preview can open at an element, says when the file changed on disk and fills a page's answer forms from its saved answers.
- On macOS (Apple silicon), `sandbox.isolation = "container"` runs commands in a Linux dev container; the macOS wheel bundles the x86_64 and aarch64 launchers.
- Telemetry: the metric `agent6_cost_partial` is 1 when the cost sum is a lower bound because some spend is unpriced.

### Changed

- **Breaking:** `sandbox.fetch_approved_hosts` is renamed `sandbox.hosts`, and an entry that is not a host name, such as `https://pypi.org` or `pypi.org:443`, stops the config from loading.
  `agent6 config fix` drops the old key without moving its value, so copy the list across by hand.
- **Breaking:** `harness.verify.command` defaults to `"auto"`, which infers the gate each run, and `[]` now runs gateless.
  If your config sets `[]` to infer, delete the line or set `"auto"`.
- **Breaking:** `git.worktree.setup_command` defaults to `"auto"`, which reads the nearest `AGENTS.md` `## Setup command` block, and `[]` now runs nothing.
- **Breaking:** `container.exec`, `container.runtime`, `container.workspace` and `git.worktree.base_dir` default to `"auto"`, and an empty value (`[]` or `""`) stops the config from loading; `agent6 config fix` drops it.
- **Breaking:** a provider's `extra_body` key that agent6 controls (`messages`, `model`, `stream`, `tools`, tool choice, the response shape) stops the config from loading.
- **Breaking:** an MCP server name that contains `__` or ends in `_` is refused at load and by `agent6 mcp add`.
- **Breaking:** a `skills.extra_dirs` entry must be absolute or start with `~`.
- **Breaking:** skill frontmatter is read as YAML, through PyYAML, a new dependency.
  A skill whose frontmatter is not YAML, repeats a key, holds an anchor or alias, or nests past 8 levels is skipped with a warning that names the line.
- **Breaking:** a skill's install record is `.origin/<name>.toml` beside its folder.
  `agent6 skills update` skips a skill an earlier release installed until `agent6 skills install --force` installs it again.
- **Breaking:** a machine's `tool` or `agent` state names the variable its output fills with `output = "<variable>"`, and `capture` and `output_schema` are gone.
  A machine file that names them stops loading, with the `output` line to write, and an instance recorded with them is refused.
- **Breaking:** a machine name follows the skill name rule: 1 to 64 characters of lowercase letters, digits and hyphens, so a name with an underscore stops loading.
- **Breaking:** a machine argument with no `/` or `.` is a machine name: `agent6 machine run fixer` runs the machine named `fixer`, even where a file or folder of that name exists.
- `models.<role>.effort`, `compaction.drop_at_chars` and `compaction.summarize_at_chars` default to `"auto"`, and `config show`, the TUI and the web print the value a run uses beside it: `"auto"  (full)`.
- The squash commit subject is the task's first sentence, cut within 72 characters, and its body is the worker's last closing statement.
- The end-of-run line names every term, zero included (`0pt + $0.03`), and one plan point is one percentage point of the usage window that moved most during the run.
- More actions ask first, in the TUI (`d` unsets a config setting, `f` and `F` fix findings on a live run, `x` stops a machine) and on the web, and each confirmation dialog opens on **Cancel**.
- The jail launcher waits on commands through `pidfd_open` in place of polling: a trivial command took a median of about 8 ms, down from about 85 ms, in the project's measurement.
  Inside a container, the launcher needs Linux 5.3 and a seccomp profile that allows `pidfd_open`, as Docker's and Podman's defaults do.
- On Python 3.15, an install no longer needs a C compiler, since tree-sitter 0.27.0 ships wheels for it.

### Removed

- **Breaking:** `harness.settled_stop_after`, the older `harness.verify_settled_stop_after` and the settled stop are removed: a run ends when the model finishes, when you stop it, or at a limit.
- **Breaking:** `harness.verify.infer` is removed: set `harness.verify.command = "auto"` to infer the gate, or `[]` to run gateless.
- **Breaking:** Intel Macs are not supported: tree-sitter-language-pack 2.0.0 ships no wheel or grammars for them, and the macOS wheel is tagged for Apple silicon only.
- `agent6 init` no longer offers to add entries to `.gitignore`: a project's ignore file is the operator's.

### Fixed

- In a container that masks `/proc`, as Docker and Podman do by default, `sandbox.isolation = "auto"` resolved to `full` and every run failed at start; it now resolves to `partial` with a warning, and an explicit `full` refuses with the reason.
- With `container.runtime` left to discovery, a `docker` without socket access ended discovery before Podman was asked.
- A background command could read as ended before its last output was read.
- A git failure read as a clean tree: `sessions remove` and `sessions prune` deleted a worktree whose edits git could not read, and now keep it with git's reason.
- Under a required filter agent6 does not run, such as Git LFS without `git.run_repo_drivers`, a discard or branch switch on the web Git page could leave a tracked file deleted; agent6 now refuses first and names the filter.
- `sessions diff`, `sessions list`, `pack`, the TUI, the web, ACP and `mcp serve` ran git with the repository's hooks and drivers off, whatever `git.run_repo_hooks` and `git.run_repo_drivers` said; every command now follows both keys.
- agent6's git could wait on an ssh passphrase or host-key question on a terminal nobody watched; a fetch now fails at once, with a line that names the question.
- A call whose answer reported no usage counted as $0; spend now reads as unknown (`$?`), or as a lower bound (`~$0.03`) beside priced calls.
- Tool-call arguments nested hundreds of levels deep crashed the run; JSON nested deeper than 100 levels is now refused as invalid.
- Provider errors that cannot succeed on a retry fail at once: `usage_not_included`, `invalid_prompt`, `credit_balance_exhausted`, and a 429 whose body names a spent balance.
- With `backend = "responses"`, a replayed reasoning item no longer carries its raw text, which made the next request invalid under the Open Responses schema.
- An HTTP MCP server's log or progress event before its response no longer fails the call, a server's `ping` gets an answer, and a stdio server that exited starts again at the next call.
- `agent6 mcp serve` answers `ping`, uses the spec's JSON-RPC error codes, and returns arguments that fail a tool's schema as a tool error the model can correct.
- Deleting a session from the web or the TUI asked again on the terminal `agent6 web` ran in, and held the request for up to 120 s.
- On the web, Enter in an ended run's empty composer resumed the run, a paid run from one key; it now does nothing.

### Security

- `fetch` refuses an IPv6 address that carries a private IPv4 address (IPv4-mapped, IPv4-compatible, NAT64, 6to4, Teredo): on a network with a NAT64 translator, `64:ff9b::a9fe:a9fe` reached the cloud metadata address `169.254.169.254`.
- Where a jailed command or an edit tool can write a clone's `.git`, agent6 makes the clone with copied object files: with hard links, a write to an object in the clone rewrote the repository's stored object.
  A copied clone takes more disk.
- Where a jailed command can write `.git` (`partial` `sandbox.isolation`, `sandbox.protect_git = "off"`, `git.control = "model"`), agent6's own git for that checkout runs in the checkout's jail, so a driver a command writes into `.git/config` runs there, not on the host.
- agent6 drops each PATH entry inside the run's workspace from its own environment, so a `git` that a jailed command writes to `<repo>/.venv/bin` no longer runs on the host.
- **Breaking:** a run refuses to start from an agent6 installed inside its workspace, such as the project's own `.venv`, which a jailed command could rewrite; `--allow-workspace-install` or `AGENT6_ALLOW_WORKSPACE_INSTALL=1` allows it.
- **Breaking:** under `sandbox.isolation = "container"`, `agent6 mcp serve`, `agent6 machine create` and a run's spawned MCP servers ran their commands on the host with no jail, and now refuse.
  To use them, install agent6 inside the container; a server with `unconfined = true` still starts.
- Under `partial` isolation on Landlock ABI 6 (Linux 6.12), a command can signal only the processes of its own jail; on an older kernel, the run warns.
- A workspace or write grant of `/` is refused under `full` and `partial` isolation; under `partial` it made every folder of the host writable.
- A command with no jail (`sandbox.isolation = "none"`, `agent6 exec`) no longer inherits git's repository variables, such as `GIT_DIR` and `GIT_INDEX_FILE`.
- `AGENT6_DETACHED_AWAY=approve` grants only the `command` and `mcp.<server>` scopes that hold no answer, so a standing "deny all" stands, and it never grants a host.
- `agent6 config fix` no longer drops invalid keys inside a `[providers]` entry, and exits 2 instead: a partial drop could send the key `api_key_env` names to the default endpoint.
- `[mcp.servers.*].pass_env` and `[machine].pass_env` refuse `AGENT6_WEB_SECRET`, as they refuse a provider's `api_key_env`.
- A start refuses a workspace that holds the installed skills or machines folder.
- `skills install` leaves `.git`, which holds the remote's address, out of the installed skill, and `use_skill` refuses files whose name starts with a dot, such as `.env`.
- A stdio MCP server that sends requests and never reads the answers can no longer grow agent6's memory without bound.
- `agent6 mcp serve` holds the workspace lease, so `agent6 pack` refuses beside it, and it refuses every config a run or `agent6 exec` refuses.

[Unreleased]: https://github.com/agent6-dev/agent6/compare/v0.0.47...HEAD
[0.0.47]: https://github.com/agent6-dev/agent6/compare/v0.0.46...v0.0.47

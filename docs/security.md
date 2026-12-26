# Security

agent6 treats the LLM as untrusted.

## Reporting

Report privately through GitHub's [Security tab](https://github.com/agent6-dev/agent6/security/advisories/new).
Include: agent6 version (`agent6 --version`), kernel + distro (`uname -a`, `/etc/os-release`), `agent6 check sandbox` output, and a minimal repro (ideally a failing test under `tests/security/`).

## Threat model

Adversary: a fully malicious worker model, or an honest model prompt-injected by a file in the workspace.

The adversary controls the text of every LLM response and the content of any file the agent reads.
It also chooses the tool calls and their arguments, within the published JSON schema.
Outside its control: the kernel, the agent6 binary, the provider endpoints.

The holds below describe the local jail, `full` and `partial` `sandbox.isolation`; `none` confines nothing, and under `container` the container runtime is the boundary ([container transport boundary](#container-transport-boundary)).

**Holds**

- **Writes** stay in the workspace, [write grants](#inside-the-jail) and [file-tool memory](#3-file-access); `auto` resolving to `partial` on Landlock ABI 1-2 leaves truncation unconfined (warned).
- **Reads** stay in the workspace and [granted paths](#inside-the-jail), including system files, tools and skills; `partial` limits only file content for reads and writes.
- **`/tmp`** is writable, private to the run under `full` and shared with the host under `partial`.
- **`HOME`** is private to the run under `full` by default; `partial` or `sandbox.home = "cache"` gives commands a [persistent home per repository](#command-home).
- **agent6's own git** never pushes, force-pushes, rewrites history or runs `reset --hard`; [model commands](#7-git) need egress to push and get `.git` protection from `protect_git` only under `full`.
- **Persistence:** [cleanup](#owned-process-cleanup) stops owned jobs or reports failure; files can persist in write grants, including executables in cached `HOME` and setuid files created with [`openat2`](#devices-and-processes).

**Does not hold**

- Under `none` `sandbox.isolation`, a command runs with the operator's own access: the filesystem and persistence bounds above do not apply ([Sandbox](#2-sandbox))
- The agent process's own egress is unbounded
    - agent6 reaches the configured providers (each `[providers.*].base_url` host, plus the fixed ChatGPT OAuth authority and each `[providers.*].oauth` issuer for token grants) and each `url` MCP server; nothing stops the process reaching elsewhere
    - with `mcp.enabled` and `mcp.acp_http_servers`, the [ACP editor](acp.md#mcp-servers-from-the-editor) can direct discovery requests to any host agent6 can reach, before tool approval
    - `agent6 connect mcp.<name>` also reaches the sign-in service that server names, and a run reaches the token endpoint that sign-in stored ([MCP sign-in](#mcp-sign-in))
    - a jailed command's egress is bounded under `full` `sandbox.isolation` unless `sandbox.network = "host"` ([Network](#5-network)).
      On the host network a command reaches services on `127.0.0.1` and the cloud metadata address `169.254.169.254`, and can listen on this machine's ports
    - with `providers.<name>.web_search` set, the model sends search queries of its choosing through the provider ([Network](#5-network))
- `partial` `sandbox.isolation` confines the content of files and nothing else: a command runs as your user, beside your processes, on your network.
  It can hand work to a daemon of yours (tmux, `systemd --user`, an ssh agent), change the mode and timestamps of files you own, and reach every address this machine reaches.
  Abstract unix sockets and signals are scoped to the jail on Landlock ABI 6 (Linux 6.12); an older kernel leaves both open, and the run warns
    - by default the environment carries no address for one, but a daemon's socket sits at its usual path.
      A jailed command gets `LANG`, `LC_ALL`, `TERM` and `CI` from the host by default.
      Under `partial` and `full`, `sandbox.pass_env` also passes the variables you name to the model's commands and `agent6 exec`.
      agent6 sets `HOME` and `PATH`, defaults `PYTHONDONTWRITEBYTECODE` and `UV_NO_SYNC` to `1` and passes the configured `[git.commit]` identity as `GIT_AUTHOR_*` and `GIT_COMMITTER_*`.
      A machine tool also gets `AGENT6_MACHINE_DATA_DIR` when the machine has a data directory.
      A jailed MCP server's base drops `DISPLAY`, `WAYLAND_DISPLAY`, `DBUS_SESSION_BUS_ADDRESS`, and `XDG_RUNTIME_DIR` (`curated_env(desktop=False)`)
    - `full` `sandbox.isolation` does not expose them; under `sandbox.network = "host"` a daemon on an abstract unix socket (an X server) is scoped out on Landlock ABI 6 and reachable below it, warned
- An MCP server with `mcp.servers.<name>.sandbox.unconfined = true` runs on the host with your rights and works in the workspace, where a jailed command can change what it reads and runs: the jail does not bound a session that can call it

## Defense layers

### 1. Trust boundary

The agent's Python process is trusted and runs unconfined at every isolation level; the model is untrusted.

- the process holds the provider keys, writes the per-repo state dir, spawns the jail
- isolation levels differ only in which jail features the launcher enables

The model reaches the machine through two surfaces:

- The in-process tools, whose paths resolve against the file boundary ([File access](#3-file-access)).
- Anything that executes, which runs in the jail ([Sandbox](#2-sandbox)).

The model sees the fixed tool set in `src/agent6/tools/schema.py`, plus configured MCP tools when `mcp.enabled` is true and the provider's hosted web search when `providers.<name>.web_search` is true ([Network](#5-network)).
In ACP, enabling both `mcp.enabled` and `mcp.acp_stdio_servers` also trusts the [editor](acp.md#mcp-servers-from-the-editor) to supply executables, arguments and environment values.
Enabling `mcp.enabled` and `mcp.acp_http_servers` trusts the editor to supply endpoints and HTTP headers.
All three switches default to false.
Discovery starts programs and contacts endpoints before the first call asks for approval, even if the model calls no tool.

- structured edits: `apply_edit`, `apply_patch`
- reading: `read_file`, for a file or a folder's entries
- `read_session` and `list_findings` (the run's own review findings)
- fixed-argv commands: `run_verify_command`, `run_metric_command`
- `finish_session` (`finish_planning` in plan mode) and `ask_user`
- curator task notepad: `add_task`, `update_task`, `list_tasks`
- `use_skill` ([Skills](#skills)) and approval-gated `fetch` ([Network](#5-network))
- capability-gated `run_command` with `read_background` and `stop_background`
- [parallel children](#10-parallel-children): `parallel` and `steer_child` under `harness.parallel.tool`; `merge_child` for a parent with mergeable child work under `git.control = "agent6"`; `answer_child` with `parallel` under `harness.parallel.parent_answers`
- `agent6_docs` under `agent6 ask` only
- no `shell`, no `write_file`, no `eval`
- adding a tool needs a security review note ([AGENTS.md](https://github.com/agent6-dev/agent6/blob/master/AGENTS.md))

`read_session` reads numbered entries from a project journal.
`read_session` without an id lists the project's 40 newest sessions; `max_chars` bounds the list.
By default a child can also read a session in its parent's project by full id. Listing and prefix searches stay in the clone.
Tool entries show the journal's argument preview and result summary, up to 200 characters per value.
Only visible text is searchable.
The reader skips its own calls and results.
A search also lists matching facts from the run's own memory store, which the prompt's index already names.
Under `harness.memory = "off"`, only the run's own session and its direct children are readable: a child is a session whose manifest records that session as its parent.
This restriction applies to lists, searches and reads by id, including origin ids; a search reads no memory facts.
Keep credentials out of arguments, summaries, answers and session speech.
Other sessions in the project can read them.

Under `backend = "claude_code"` the model runs inside the operator's installed Claude Code binary, unjailed, as the operator, with every built-in tool off (`--tools ""`).
Its only reach into the machine is agent6's tools served over the sdk MCP tunnel, so the dispatcher, the jail, and the approval gates are unchanged.
The binary holds the operator's Claude login exactly as an interactive `claude` does, and agent6 never reads it.

Every line the CLI prints to the operator's terminal, on stdout, stderr or `/dev/tty`, passes one scrubber (`terminal.scrub_terminal_output`).
It drops a control sequence inside text the model influenced (a file name, a commit subject, a summary, a task a plan wrote), so the model cannot write the clipboard (OSC 52), retitle the window or forge a line.

- SGR styling is the allowlist, conceal excepted
- an approval's text (the argv, the URL, the MCP payload) is journaled with each non-printable character as its escape (`\u202e`, `\x1b`), and every surface shows that text: a bidi override cannot reorder the command under judgment, and a zero-width character shows
    - `str.isprintable` decides, so a blank character Unicode classes as a letter or a symbol (U+3164, U+2800) still prints, and right-to-left letters still draw right to left
    - conversation text keeps its format characters, so a joined emoji renders
- the spinners and the interactive composer write their own erase and cursor sequences under the wrapper, the composer with its rows scrubbed
- the ACP and MCP stdio transports write protocol bytes to their peer, not a terminal; the web renders text as text
- the CLI and TUI escape non-printable characters except newline and tab when showing questions and options, including those read from the journal
    - picking an option selects its original text, not the displayed escapes
- `agent6 exec` is the exception: the operator's own command writes the terminal unscrubbed, so `agent6 exec cat FILE` prints whatever sequences a model-written file holds
    - with stdin and stdout on a terminal the command runs on a pty of its own and agent6 relays the bytes, so it never holds the operator's terminal device.
      The pty is the controlling terminal of the command's session, and the launcher puts the command's process group in its foreground before the command starts.
      A command the pty stops is resumed by the launcher, which first puts its group back in the foreground
    - otherwise it inherits agent6's stdin, stdout and stderr as they are, a terminal among them included: it can change that terminal's modes, which agent6 puts back when the command ends
    - it runs in a session of its own, so an inherited terminal is never its controlling terminal: the kernel refuses it `TIOCSCTTY` on that terminal, and it takes no foreground there

### 2. Sandbox

The effective isolation level applies to `run_command`, `run_verify_command`, `run_metric_command`, backgrounded commands and spawned MCP servers without `unconfined = true`.
An editor stdio server gets the run's jail and no extra grants or opt-out from the editor.
Under `full` it has its own network; `partial` shares the host network and `none` provides no confinement.
Under `sandbox.isolation = "container"` agent6 starts no editor stdio server and reports each skip.
A configured spawned server without `unconfined = true` refuses a container run: agent6 starts MCP servers on this host, where that level runs no jail.

`agent6 check mcp` and `agent6 mcp add` start a spawned MCP server under that jail with the repository bound read-only.
`check mcp` applies the run's network and config refusals first and leaves a server it cannot hold that way unstarted: `unconfined = true`, a write grant (the server's `extra_write_paths`, `sandbox.extra_write_paths`, `sandbox.extra_device_paths`), or no jail at all.
`mcp add` probes under the same jail, and skips the probe only when there is no jail at all or a run would refuse the config, saying so.
It is the operator's own invocation naming the server they are adding.

### Effective controls

An execution target describes each sandbox leaf with its configured value, effective value and behaviour, enforcement owner, probe state and any warning or refusal reason.
The owner vocabulary is `agent6`, `container`, `host file tools` or `unsupported`; local preparation uses no container owner.
`resolved` means policy selection, not a successful enforcement probe; `not probed` claims no inspection, and `prepared` means preparation was observed.
A ready launcher alone does not prove every configured path exists or every optional kernel feature works.
Startup diagnostics and live sandbox checks retain those qualifications.

The record includes command approval, fetch approvals, path and device grants, HOME, networking, git protection and the per-process memory cap.
Under `none`, the host enforces file-tool restrictions, but commands have the operator's filesystem, device, process and network access.
Under `partial`, Landlock grants do not provide mount masks or a private network.
Preparing the session does not grant command permission: configured deny and approval requests remain in force.
Local executable lookup runs a fixed `/bin/sh` probe through that session with its command environment; candidate names are positional arguments, not shell text.
It opens executable PATH files for reading to check target visibility and Landlock grants, without reading their contents or running candidates or a PATH-selected shell.
Confirming visibility requires read access; a builtin alone cannot satisfy a direct argv command.
Shell-wrapped builtins recognized by inference need an available `sh`, not an external namesake.
An unreadable execute-only PATH candidate leaves visibility indeterminate unless a later readable match exists.
Indeterminate visibility, a timeout or an abnormal probe exit refuses inference or adoption rather than reporting an executable absent.
An explicit command path skips this advisory lookup, not command approval or confinement.

**Modes** (`[sandbox].isolation`)

| Mode | Applies |
|---|---|
| `full` | user namespace (one uid, the operator's own) + mount + PID + IPC + UTS namespaces (hostname `agent6`), a network namespace unless `sandbox.network = "host"`, `pivot_root` rootfs, private `/proc` and `/tmp`, curated `/dev`, Landlock where the kernel has it, seccomp, `NO_NEW_PRIVS`, capability drop, timeout |
| `partial` | Landlock, seccomp, `NO_NEW_PRIVS`, capability drop, timeout. No namespaces, no rootfs |
| `none` | No confinement: no namespaces, Landlock or seccomp. A command keeps the capabilities agent6 holds, for example as root in a container. The timeout still applies. Linux supports `memory_limit_mib`; local macOS commands require `-1` (no cap) |
| `container` | None from agent6: commands run inside the selected container through the launcher's `none` branch; the runtime and the container's mounts bound them ([container transport boundary](#container-transport-boundary)) |
| `auto` *(default)* | The strongest of `full`, `partial` and `none` this host supports; never `container` |

`full` `sandbox.isolation` needs Linux 5.12.
Under `full` a kernel without Landlock skips that layer, warned once per run; under `partial` Landlock is the only filesystem boundary.

**Resolution**

macOS has no local sandbox: `auto` resolves to `none` with a warning.
Explicit `full` (Linux namespaces and seccomp) and `partial` (Landlock and seccomp) refuse before execution on macOS.

Probed on Linux: one `full` jail launch that reads the jail's own `/proc`, the Landlock ABI syscall, the seccomp filter's architecture (x86_64 and aarch64).
A failed trial launch makes `full` unavailable; the refusal and automatic downgrade reason quote its failure text.
That failure does not necessarily mean user namespaces are blocked.

| Setting | Host | Effective |
|---|---|---|
| `auto` | namespaces | `full` |
| `auto` | no namespaces, Landlock ABI >= 3 | `partial`, warned |
| `auto` | no namespaces, Landlock ABI 1-2 | `partial`, warned: truncation outside write grants is unconfined |
| `auto` | no namespaces, no Landlock | `none`, warned |
| `auto` | non-Linux, or no seccomp filter for the arch | `none`, warned |
| `auto` | no `agent6-jail` launcher installed | `none`, warned |
| `full` | no namespaces | refused |
| `partial` | Landlock ABI < 3 | refused |
| `full`, `partial` | non-Linux, or no seccomp filter for the arch | refused |
| `full`, `partial` | no `agent6-jail` launcher installed | refused |
| `none` | any | `none`, warned |

`--disable-sandbox` and `AGENT6_DISABLE_SANDBOX=1` force `none` `sandbox.isolation` for one invocation.
Config, flag, and env var are operator-only; the model reaches neither argv nor env.

Inside a container the same probes decide the level.
On an Ubuntu 26.04 host in `mcr.microsoft.com/devcontainers/base:ubuntu`, `sandbox.isolation = "auto"` resolves to:

- `partial` under Docker 29.1.3, and `full` with both `--security-opt seccomp=unconfined` and `--security-opt apparmor=unconfined` (measured 2026-10-27)
- `partial` under rootless Podman 5.7.0, and `full` with `--security-opt 'unmask=/proc/*'` (measured 2026-12-07, [known limitations](#known-limitations))
- `partial` under rootful Podman 5.7.0, and `full` with `--security-opt apparmor=unconfined` (measured 2026-10-27)
- Docker and rootful Podman mask `/proc` paths too, so `full` there also needs the `/proc` flag in the [known limitations](#known-limitations); that combination is not measured.

On Ubuntu (`kernel.apparmor_restrict_unprivileged_userns = 1`), `full` under Docker or rootful Podman also needs `agent6 system apparmor install` on the host or that sysctl at 0; rootless Podman does not.
Each `--security-opt` flag on this page turns off a protection of the container itself (its seccomp filter, AppArmor profile or `/proc` masks) for every process in it.
`agent6 check sandbox` names the level and what blocks a stronger one.

### Inside the jail

A command starts in the resolved workspace: `pwd` shows the target even when you entered through a symlink.
The local jail grants execution with file reads on ordinary paths, subject to permissions and mount flags.
A write grant includes both.

| Command access | `full` | `partial` |
|---|---|---|
| Filesystem | Only paths mounted in a private root, at host paths | Host paths, with Landlock limiting file content, not metadata |
| Writable by default | Workspace, private `/tmp` and `/dev/shm` | Workspace, host `/tmp` and persistent `HOME` |
| Read and execute | System paths, operator tool directories and the files of listed [skills](#skills) served by `use_skill` | The same categories with broader system access |
| Other processes | Commands share the run's PID namespace and, unless on the host network, its network namespace | Host processes and network, subject to [signal limits](#owned-process-cleanup) |

`none` adds no command boundary; under `container` the [runtime and its mounts](#container-transport-boundary) decide access.
On macOS, agent6 trusts `AGENT6_JAIL_BIN` or, without an override, the [installed native supervisor](installation.md#platforms).
Local sessions start that executable with no arguments and an empty environment, without searching `PATH` or trying a Linux launcher.
The supervisor requires explicit `isolation = "none"` and `mode = "serve"` on the wire.
The supervisor manages commands and [process-group cleanup](#owned-process-cleanup) without confining them.
A failed handshake stops the run.
One-shot commands and long-lived spawns under `none` run directly.
Even under `container`, [agent6's own git](#7-git) uses the isolation level available on the host.
Under `none` `sandbox.isolation`, commands use the host's network ([Network](#5-network)).
On macOS, agent6 cannot enforce a positive `sandbox.memory_limit_mib` and refuses it before starting a local session, one-shot command or long-lived process.
The native supervisor requires `memory_limit_mib = 0` (no cap) in the wire policy and each command request.
The Linux launcher inside a container enforces the configured cap even on a Mac host.
If the selected launcher cannot start, execution fails ([supervisor protocol](architecture.md#jail-supervisor-protocol)).
See [Command check-in](config.md#harness) for deadlines and background jobs.

The read-only system set is `/usr`, `/bin`, `/sbin`, `/lib`, `/lib64`, `/etc/alternatives` and `/etc/fonts` under `full`; `partial` grants all of `/etc` instead.
Host networking adds `/etc/resolv.conf`, `/etc/hosts` and `/etc/nsswitch.conf` for name resolution.
Both `host` and `listed` add the CA store (`/etc/ssl`, `/etc/pki`, `/etc/ca-certificates`) for TLS.
These grants include existing names and their symlink targets; ordinary permissions still exclude non-root readers from root-only private keys.

`agent6 config show` lists configured path grants.
`agent6 check sandbox` shows the resolved set, memory access and command `HOME`.

#### Command HOME

Under `full`, the default `HOME` is `/tmp/agent6-home` on the run's private tmpfs.
Commands share that `/tmp` and can execute toolchain helpers there until the run ends and the tmpfs disappears.

Under `partial`, or with `sandbox.home = "cache"`, agent6 creates `$XDG_CACHE_HOME/agent6/homes/<repo-id>` (default `~/.cache/agent6/homes/<repo-id>`) with mode `0700`.
The jail grants read, write and execution there, not in other repositories' homes.
`full` binds it at its real path.
The next jailed run there can execute files left by the last one; the operator's shell and tools do not use it as their home.
Outside writable paths, the operator's `.bashrc` and cron files have the same protection as other files.
Under `partial` a command can still pass work to a host daemon ([threat model](#threat-model)).

Under `full` and `partial`, a folder below your home that `sandbox.extra_read_paths` or `sandbox.extra_write_paths` grants is linked at the same place in this HOME: `$HOME/.rustup` leads to `/home/you/.rustup`.
In a persistent HOME, an empty folder there is replaced; anything else stays, and the start warns.

- A linked worktree takes the repository identity from the recorded git directory, not the checkout's writable pointer.
- Child and machine clones share that home by the owner's repository id, the first directory below the workspace base.
- Each run rejects a symlink, non-directory, another user's directory or a path inside an agent6 private directory.
  A command can change its home's mode, so group or other access also refuses the next run with `chmod 700` instructions, never a silent repair.
- Under `none`, `auto` selects `host`, the operator's home.
  A `cache` choice there sets only the environment, not a boundary; startup warns.

#### Grants and precedence

`sandbox.extra_read_paths` and `sandbox.extra_write_paths` add paths to the corresponding sets.
[File access](#3-file-access) explains which grants survive resolution at run start.
agent6 follows a link in a granted path only where root owns the link and its folder and you cannot write that folder.
Any other link refuses the start, which names the link and the path to set in the entry's place.
An entry below a system folder that leads elsewhere, such as `/usr/local/bin` where `/usr/local` is a link, is granted as the folder it leads to.
The launcher opens each granted path once with no link followed: a link fails the start, and the mounts and Landlock rules come from that handle.
Repointing a link during the run cannot redirect a grant: `partial` puts the Landlock rule on the resolved path, `full` binds it at the configured name on each launch.
For example, under `full`, `/opt/tool` still shows `/opt/tool-1.2` after the link changes.

Under `full` the last mount at a path wins:

1. System paths and operator tools are read-only.
   A tool directory the launcher cannot mount can be absent.
2. Grants outside the workspace go below its writable bind, so a read grant on a parent leaves the workspace writable.
3. Grants inside the workspace go above it.
   In each group read grants precede write grants.
   A repeated or nested bind covers an existing entry.
   A link at a mount point or on the way to it leaves out a read grant or a tool folder, and fails the launch for every other mount.
   A start refuses a read grant or a configured tool folder that this leaves out, unless the jail shows the path it leads to.
4. Protected workspace paths (including `.git` with `protect_git` and machine bundles) become read-only after all grants; in `ask` and `plan` modes under `full`, the whole workspace is one of them.
   Under `full`, a machine whose files lie deeper than the workspace's first level has the whole first-level folder protected.
5. [Masks](#masks-and-refusals) cover the result.

The launcher skips absent grant sources and redundant reads under system binds.
Under `partial`, it also skips a grant source that exists but that it cannot open, without a message, and commands get no access there.
A write under a read-only system bind fails the launch, as does a bind the launcher cannot make (including a read-only submount it cannot remount writable).
The error names the grant, failed step and OS error.
A bind on `/` would replace the jail root and one on `/dev` would cover the device nodes; both fail by name.
At both levels the policy builder and launcher refuse `/` as workspace or write grant.

Under `partial`, Landlock grants add access: a read rule cannot subtract a write.
To protect a machine bundle the launcher grants writes to unprotected children, not their shared parent, and skips write grants that would cover a protected path.
That can prevent creating or removing siblings, even at the workspace root.

**Tool folders.** Commands read and run what the `sandbox.tool_paths` folders hold; the file tools read none of it.
agent6 follows no link to find a folder: a link in a tool folder runs where it leads into one of these folders or another grant.
An entry follows the link rule above: a default entry with a link you can change is left out with a warning at each start, and any other refuses the start.

**Credentials.** An explicit grant covering your home exposes other tools' credentials (`~/.ssh`, `~/.aws`, other agents' logins) to commands and file tools unless hidden.
Run start and `agent6 check sandbox` warn about it.

#### Linked worktrees

A linked worktree needs the repository git directory, including `worktrees/<name>` with its HEAD and index.
Commands get a read-only bind at the real path under `full`, a read and execute rule under `partial`, regardless of `protect_git`.
A write grant at or inside that directory refuses startup.
In the main checkout only `full` with `protect_git` makes `.git` read-only to commands.

- When adding a worktree or starting a session, before any model command, agent6 records `worktree_git_dir` in the manifest from the [git access record](#7-git), otherwise from the validated `.git` pointer.
- A pointer outside a valid repository refuses startup with one line naming `.git`.
- Resume and same-checkout forks inherit the record, not a fresh grant from a writable pointer.
  The policy builder refuses a mismatch with the access record or, in its absence, the pointer.
  No manifest record means no extra grant.

With `git.worktree.kind = "clone"` (the default for forks and `run --worktree`), the clone owns its `.git` and gets no such grant.
The host imports commits with `git fetch` from the clone through the hardened git runner used for child imports.
A write grant that covers the repository lets the commands of a run in another checkout write the repository itself, `.git` included: `sandbox.protect_git = "on"` refuses there, and `"auto"` warns.

#### Masks and refusals

`full` hides agent6's config directory and state base plus `sandbox.hide_paths`, not its data directory (installed skills) or cache (regenerable lists) by default.
It masks a hidden path in every mount that shows it, whatever name the mount has.
Inside the workspace or a write grant, a hidden path must lie directly below the root of that folder or inside another hidden path: a command can rename a folder, and a mount moves with it.
A start refuses a deeper one, and one named through a link that commands can change.
A write grant that holds one of agent6's private directories below its first level warns instead: a command can rename the folder above it, and a later run then shows the directory or loads another config.
A link in the workspace on the way to one of these directories warns too.
A hidden file or directory looks empty; writes fail with `Read-only file system`.
Landlock permits directory listings across the private root, including synthetic parents and empty masks, without granting file reads, execution or writes there.

`partial` cannot mask.
A grant exposing a private directory warns; writable exposure through the workspace, `/tmp` or an extra write grant lets commands change it, including the config later runs load.
An unmaskable `hide_paths` entry refuses startup, including one inside a linked worktree's recorded git directory.

- Config loading rejects grants at or inside a private directory.
  Jailed runs refuse extra read or write paths inside `hide_paths`: the launcher rebinds grants through a covering mask.
- At every level, remove a mask covering the workspace or work outside it; otherwise startup fails.
- Startup also fails at every level with config, state, installed skills or installed machines inside the workspace: Landlock cannot make those installations read-only inside a writable tree.
  The mask and grant checks follow `XDG_CONFIG_HOME`, `XDG_STATE_HOME` and `XDG_CACHE_HOME` (persistent `HOME`); installations follow `XDG_DATA_HOME`.

A mask hides a path, not content already in git: `git show HEAD:<file>` and child or machine clones still have tracked bytes.
Forks, `run --worktree` and resumed worktree sessions apply repository masks at the corresponding paths.
Inside the workspace agent6 excludes hidden paths from chain commits, review diffs, dirty checks, undo, resume and its pre-run stash.
Changes stay in place; agent6 stores no blob for them.

**Packs.** Runs, resumes, machines, `exec` and `mcp serve` hold a shared workspace lease throughout; `pack` and `unpack` need exclusive access before writing.
Nested checkouts also take leases above them, including worktrees under `.agent6/worktrees`.
Run preflight looks for a pack in the `.agent6/` of the checkout it starts in and of its project only: a pack in a subfolder is not checked.
At every isolation level it refuses a `.agent6/pack.json` left there after [quarantine](#8-secrets-and-connect), which also runs at teardown.
It refuses an `.agent6/` that it cannot look into too.
See [pack recovery](usage.md#carry-your-state-with-the-workspace) before granting an outside tree.

#### Devices and processes

Both levels grant reads of `/dev/null`, `/dev/zero`, `/dev/urandom`, `/dev/random` and `/dev/full`; Landlock allows writes to `null`, `zero` and `full`.
`sandbox.extra_device_paths` grants named nodes read-write (for example for GPU compute), by bind under `full` and Landlock rule under `partial`.
Each must be a character or block device on the host, named with no link on its path, or launch fails; `full` refuses an entry that its own `/dev/ptmx`, `/dev/pts` or `/dev/shm` covers.

- `full` provides private `/dev/shm` and private devpts at `/dev/pts` with `/dev/ptmx` pointing into it, not the host's terminals or `/dev/tty`.
- `full` mounts a fresh private `/proc` or leaves it empty on failure, never substituting the host's.
  Landlock grants read without execution.
  PID 1 runs with an empty environment; dumpable 0 and the capability drop protect sensitive entries such as `/proc/1/environ`.
- `partial` grants no `/proc`, `/dev/shm` or `/dev/pts` by default.
  Tools that need them (`ps`, Python multiprocessing using shared memory, pseudo-terminal allocation) lack the corresponding facilities.
  Firefox and Chromium do not start without `/proc`.

Both levels clear command capabilities between fork and exec, even with `--allow-root`.
Landlock grants `MakeChar` and `MakeBlock` nowhere; seccomp also blocks device creation.
Under `full` the user namespace gives no `CAP_MKNOD` in the initial namespace.

**Seccomp.** `jail/src/linux/seccomp.rs` installs the filter from the tables in `jail/src/linux/plan.rs`.
The filter returns `EPERM` for 37 syscalls:

- process inspection (`ptrace`, `pidfd_getfd`, `process_vm_readv`, `process_vm_writev`, `kcmp`), `io_uring_setup` and `userfaultfd`
- `mount`, `umount2`, `pivot_root`, `mount_setattr`, `open_tree`, `open_tree_attr`, `move_mount`, `fsopen`, `fsconfig`, `fsmount`, `fspick`, `setns` and `unshare`
- kernel replacement, `bpf`, `perf_event_open`, keyring operations (`keyctl`, `add_key`, `request_key`), module loading and removal, `reboot`, swap and clock setting

On `x86_64` a call under its x32 number returns `EPERM`.
Other calls pass the filter except for three argument checks that also return `EPERM`:

- `mknod` and `mknodat` cannot create character or block devices.
- Modes with `S_ISUID` or `S_ISGID` fail on chmod calls (including `fchmodat2`), `creat`, `mknod`, `mknodat` and `open` or `openat` with `O_CREAT` or `O_TMPFILE`.
  Ordinary chmod passes.
- A command cannot make a user namespace: `clone` with `CLONE_NEWUSER` fails, and `clone3`, whose flags the filter cannot read, returns `ENOSYS`; Chromium needs `--no-sandbox` for this reason, and Firefox needs no flag.

`openat2` puts the mode behind a pointer the filter cannot inspect.
A setuid bit created this way remains on the host inode, owned by the operator, including root with [the root opt-in](#4-commands-and-environment).
Under `full`, `nosuid` prevents the jail from honoring the bit, not the host.

**Mount flags.** `full` applies `nosuid` and `nodev` to the private root, ordinary binds and their submounts, `/tmp`, `/dev/shm` and `/proc`.
In the private mount namespace, the launcher clones the source of each bind with its nested mounts, sets the flags on the whole clone, then attaches it, including grants reopened through a mask.
Bound device nodes, including explicit grants, keep their source flags because `nodev` would disable them.
Private devpts uses `nosuid` and `noexec`; `/proc` also has `noexec`.

### Captured output

The Linux launcher opens each capture with `O_TMPFILE | O_CLOEXEC` in its own temp directory (`/tmp` locally, the private installation directory for a container transport), before applying the job's Landlock ruleset.
On macOS the launcher creates a mode `0600` file exclusively under `/tmp` with a random name and close-on-exec set.
It unlinks the file and verifies the link count is zero before starting the worker.
Neither inherited `TMPDIR` nor a command request selects the capture path.
Commands inherit only their output pipes, not the capture descriptor or supervisor channels.
The supervisor reads only its owned capture by handle and bounds each response to 64 KiB of raw bytes.
Host persistence uses descriptors opened with exclusive creation and no symlink following, outside command grants.
A replaced host log path never selects bytes to read or a destination to write.
These protections do not provide filesystem confinement under `none`.

Output is untrusted data, never a completion signal.
The host log keeps raw bytes for commands started in the background or handed back while running.
For a command that finishes in the foreground, the launcher's capture ends with the job.
agent6 scrubs terminal escapes from command output and marks a [cut](#saved-outputs) with the omitted count and the saved file or the reason the save failed.
Background completion comes from supervisor status and stop responses; losing the channel records an unknown outcome unless an exit code was already received.
Copied bytes survive channel loss, but unread target bytes may be lost.
The per-response bound does not limit total log storage; capture and host persistence failures are reported rather than treated as command success.

### Owned-process cleanup

The serving launcher owns a table of instance-scoped job handles, not client-supplied pids.
On Linux each job has a private subreaper process, so `setsid` and double-fork descendants stay with that job even when another job starts later.
The session supervisor also sets `PR_SET_CHILD_SUBREAPER`, including outside a private PID namespace.
No cleanup assumes PID 1 or sweeps unrelated processes in a shared namespace.

- Each subreaper opens its own `/proc/thread-self/children` before filesystem Landlock enforcement.
  The descriptor is close-on-exec and grants no command extra `/proc` access.
- The session supervisor prepares and validates the filesystem ruleset; each job subreaper applies it before spawning the command.
  The trusted session supervisor retains filesystem access needed to create later subreapers.
- Under `full` and `partial`, the session shares its seccomp filter and any Landlock scopes the kernel enforces.
  The launcher requests scopes before installing seccomp.
  `partial` requests abstract Unix sockets and signals together.
  `full` requests abstract Unix sockets alone on the host network and no scopes on other networks.
  `none` uses neither Landlock nor seccomp.
- Cleanup signals only children held unreaped by that owner, then repeats as descendants reparent to it.
  Each cleanup pass is bounded by five seconds and reports survivors rather than claiming success.
  Process-group membership grants no cleanup authority: another job can join the same group.
- Foreground completion includes descendant cleanup; a background job retains its descendants until stop or session close, even after its leader exits.
  Status and repeated stop preserve the observed exit code even when descendant cleanup fails.
  A job subreaper reaps its ended descendants at least once a second; it reaps the command itself only when it reads the exit status the job reports.
- Host command-session cleanup closes or kills only the launcher transport, never job pids.
  EOF on the host channel triggers session cleanup; EOF on a private job channel triggers that job's cleanup if the session supervisor dies.
  Host teardown does not kill the transport's process group, which also holds job subreapers.
- Completion is a supervisor response persisted by Python, not a writable command file or a transport exit code.
  Losing the channel before receiving completion leaves the command outcome unknown; a previously received exit code remains known.

A survivor fails the foreground command or background stop; unconfirmed session cleanup emits `jail.degraded`.
Cleanup is not a guarantee against uninterruptible kernel sleep, lost signal permission, or destruction of every owning supervisor outside a private PID namespace.
Under `partial` on Landlock ABI 6 (Linux 6.12) a command can signal only the processes of its own jail, its supervisors and the run's other commands included.
Below ABI 6, and under `none`, it can signal any process of the same user; `none` also provides no filesystem or privilege boundary.
A lost transport leaves cleanup unconfirmed even if the remaining subreaper succeeds.
Under `full`, destruction of the namespace's init additionally makes the kernel kill its remaining processes.

The macOS job owner provides **no sandbox**, subreaper or parent-death signal.
If the supervisor dies, EOF on the private channel tells a surviving worker to stop the group.
Each worker starts a private session so a sibling job cannot join the command's process group.
On command exit, timeout, stop or channel loss, the worker sends SIGKILL to that group before reaping its leader.
`waitid` with `WNOWAIT` keeps the leader's pid reserved through the signal.
After the reap the worker sends the group only signal 0, because an emptied group's id can pass to another process.
Cleanup is confirmed when that signal fails with `ESRCH`: no process, running or unreaped, is left in the group.
The worker waits up to five seconds for the reap and the empty group, and up to two seconds for capture pipes to close.
If the leader is not reaped or the group not empty within those five seconds, cleanup is unconfirmed even with a known command exit.
The worker does not search the host for descendants.
A process that leaves the group survives the group kill, and killing the worker can leave the whole group running.

**Verify**

`agent6 check sandbox` prints the `sandbox.isolation` this host resolves to and the reason when it is not `full`.
It runs the probes below under `full` or `partial` and skips them under `none`.
On macOS a successful [supervisor handshake](installation.md#platforms) shows that the supervisor can start, not that commands are confined.
The jail check fails when `auto` resolves to `none` and warns for explicit `none`.
`agent6 check sandbox` exits 1 when a check fails, 0 otherwise.

| Probe | Passes when |
|---|---|
| `landlock_abi` | the kernel reports Landlock ABI >= 1 |
| `jail_true` | `/usr/bin/true` runs in the jail, rc=0 |
| `jail_setup` | the launcher prints nothing as it starts `jail_true`; otherwise `WARN`, quoting it (a refused `/proc` mount, a hostname it could not set) |
| `jail_proc` | a jailed `cat /proc/self/status` succeeds. n/a under `partial` `sandbox.isolation`, which grants no `/proc` |
| `jail_git` | `git --version` runs in the jail agent6's own git gets in this checkout, rc=0. n/a under `git.backend = "gitoxide"`, which starts no git |
| `jail_blocks_network` | a jailed `getent hosts example.com` fails. n/a under `partial` `sandbox.isolation`, which has no network namespace |
| `jail_blocks_etc_write` | a jailed write to `/etc/agent6-escape` leaves no file on the host |

### 3. File access

Jailed commands in a linked worktree also receive the recorded [git-directory bind](#2-sandbox), but that grant adds no path to the file tools' boundary.

`read_file`, `apply_edit` and `apply_patch` run in the agent process and ask no approval.
For an absolute path ending in `/agent6-outputs/<sha256>.txt`, `read_file` reads the current session's [saved output](#saved-outputs) instead of opening the supplied path.
`<sha256>` must be 64 lowercase hex digits.
This lookup reads nothing else under the state base, even when the output is missing.
All other paths resolve through `Workspace`:

    workspace root
      + [sandbox].extra_read_paths (read) / extra_write_paths (write)
      - [sandbox].hide_paths
      - agent6's own config dir and state base

- The boundary comes from config values
    - a degradation (`auto` falling back to `partial` or `none`, a host with no jail) never widens it; under `none` `sandbox.isolation` it is the only boundary
- A grant is resolved once per run, and the file tools and every jail launch hold that resolved path
    - a grant whose path goes through a link you can change refuses the start, at every `sandbox.isolation` ([Grants and precedence](#grants-and-precedence))
    - a grant spelled inside the workspace root or a write grant, or resolving into one, is dropped: a jailed command can re-point it there.
      The run names each dropped grant in one line at its start, and the region still covers what the grant held.
      `/tmp` counts as one of those regions under any `sandbox.isolation` but `full`, and the file tools then lose what a grant there held
    - an MCP server's own `extra_read_paths` and `extra_write_paths` (`[mcp.servers.<name>.sandbox]`) follow the same rules, resolved once when the server is spawned; a dropped one is named at run start under its own key
    - `agent6 check sandbox` lists each grant by its resolved path, with the configured spelling when the two differ, and each dropped grant with the region it sits in
- A denied path is refused with the reason
    - `read_file` on a folder drops the entry and reports `hidden: N`
    - under `full` `sandbox.isolation`, the jail masks the path instead (empty dir, empty file; [Sandbox](#2-sandbox))
- While `sandbox.protect_git` is on (`auto`, the default, is on except where `git.control = "model"` needs a writable `.git`) the edit tools refuse a write into the project's own `.git`, raw or symlink-resolved, at every isolation level
    - the name matches case-folded on every platform (macOS and Windows open `.GIT/config` as `.git/config`; macOS runs unsandboxed)
    - a `pyvenv.cfg` dir, a `site-packages` ancestor, and an operator protect path (a machine bundle's `.asm.toml` and `scripts/`) refuse the same way, whatever `protect_git` says
    - reads stay allowed; an editable install still imports itself inside the jail (the repo is bound at its real path)
- Inside the per-repo state dir (`$XDG_STATE_HOME/agent6/<repo-id>/`), the edit tools may write `memory/` and nothing else under `harness.memory = "write"` (the default).
  `"read"` grants file tools read access only; `"off"` grants no access to the folder.
- Uncovered: with `sandbox.isolation = "none"` and `run_commands = "allow"`, a command reads a denied path directly (`run_command` argv is not screened)

**Prompt reads.** The agent process itself reads `AGENTS.md` and the manifests the verify inference uses (`pyproject.toml`, `package.json`, a Makefile and the like), and their text reaches the provider.

- A file is read only when its real path stays inside the workspace root (the git root for `AGENTS.md`), outside `.git` and outside the hidden set; anything else reads as absent.
- A symlink that stays inside the root is followed (`AGENTS.md -> docs/AGENTS.md`).
- On touch, nested rules use the file tools' resolved hidden paths for the execution.
  A rule file's real path must stay inside the start folder and outside `.git`; extra read grants do not extend the rule search.
- The existence probes (a root `verify.sh`, a manifest, loose `test_*.py` files) and the model call's top-level listing leave out a file under the hidden set, by its name or its link target.
  A link out of the root still counts as present.
- The listing fits 4,096 UTF-8 bytes, including separators and the count of entries left out for space.
  Neither hidden nor dot-prefixed entries count.

**Code-review rules.** The reviewer reads historical `AGENTS.md` blobs from the base tree, not the checkout.
The workspace hidden-path policy applies before reading a rule blob.
A checkout symlink cannot redirect a configured hidden path away from its historical name.
Historical symlinks resolve within the same base tree, through at most eight links, to a regular file outside the hidden set.
Current checkout links do not redirect a historical read.
A present file that cannot be read safely makes the review incomplete; missing optional files do not.

`AGENTS.md` cannot grant tools, network access or operator permissions.
It cannot change the grounding check or `review.block_on`.
Model obedience is not a security boundary.

Review text notices escape control characters in rule paths and refusal reasons.
See [Code-review rules](usage.md#agentsmd) for discovery and limits.

**Review evidence retention.** Session-owned panels anchor the exact base and head trees on hidden git refs until their session record is removed.
Uncommitted reviewed bytes therefore survive git garbage collection, even when verification failed or per-turn commits are disabled.
Capture preserves the target's exclusions and hidden paths; it does not add excluded worktree content or change historical rule selection.
A snapshot does not widen read permissions: historical hidden files already in git remain subject to the configured hidden-path boundary.
Preparation refuses an unreadable target or failed retention rather than reviewing an older committed tree.
Only the parent binds the panel ID, target, rules, prior findings and verification evidence; reviewer text cannot replace that binding.
Panel reviewers run as children, each its own process and session, not as calls through the parent's editing dispatcher.
A reviewer's tools are the ones its parent hands down, never an edit, checked at both tool advertisement and dispatch; [Parallel children](#10-parallel-children) lists them.
The parent validates the completion artifact's session, panel, reviewer and exact target before parsing or grounding a verdict.
Reviewers and judges count only `answered` replies without tool calls, including on the last allowed turn.
Failed, timed-out, missing, mismatched and unparseable evidence abstains with its diagnostic.
Neither child prose nor a successful process exit certifies the parent's tree.
See [Clean up sessions](cli.md#clean-up-sessions) for cleanup ownership.

**Repo memory** is a prompt-injection persistence channel: the rendered index joins the system prompt of later runs on the same repo.
Memory (`<state_dir>/memory/`) holds facts the model may correct; rules belong in the repo's committed `AGENTS.md`.

- Entries are inert data.
- The injected index is size-capped and framed as untrusted.
- The store is auditable (`agent6 memory list` / `show`).
- The jail never mounts it.
- Files are freely editable, so a hostile write can erase earlier memories.
- Sandbox, egress, and git policy come from config, so memory content cannot move them.

### 4. Commands and environment

`run_command`, `run_verify_command` and `run_metric_command` run jailed under `[sandbox].run_commands`.
`stop_background` can signal a command only while the session has `run_command`.
Denying more commands does not withdraw `read_background` while this execution owns a command.
Only the operator can set a run's metric: neither a machine config nor a child launch can supply its command, pattern or direction.
`run_metric_command` takes no arguments and executes the same approved argv as an automatic reading; a metric widens no file or network grant.
`run_commands = "deny"` withholds the verify gate too.
Under `ask`, a denied gate is withheld the same way for the rest of the run (no retry loop can discharge a refusal), and the run ends unverified.
The verify gate runs in the run's own jail, so it trusts what the run's commands left in the jail's `HOME` and `/tmp`.
Under `partial` `sandbox.isolation`, or with `[sandbox].home = "cache"`, that `HOME` persists to the next run.

The agent works within the environment it is given:

- Under `partial` or `full` `sandbox.isolation`, `sudo` cannot escalate, even passwordless: `NO_NEW_PRIVS` voids setuid, so jailed `sudo` fails under any `NOPASSWD` rule.
- Under `partial` or `full` `sandbox.isolation`, package installs fail: `apt` / `dnf` / `apk` need root (blocked), a route to a mirror (the default `network` has none off the box under `full` `sandbox.isolation`), and `/usr` or `/var` writes (denied).
- Host-installed toolchains compile and run; a networked build step needs `network` loosened under `full` `sandbox.isolation`.
    - a toolchain that keeps its state under your home needs that directory granted; see [Rust toolchains](#rust-toolchains) for rustup's `cargo`
- Toolchains, venvs, and deps are installed outside agent6.
  Access widens through config (`extra_read_paths`, `network`), all visible in `config show`.
- The setup command of a worktree (`[git.worktree].setup_command`, or an AGENTS.md `## Setup command` block) is a jailed command like any other
    - Machine clones use the operator's configured command, else the AGENTS.md block at the starting commit recorded in `machine.begin`, never a block committed by a run state; read-only agent states run this setup too, under their command policy and jail
    - A machine clone needing setup refuses at preflight where commands are asked for; use `--auto-approve` or set it to `"allow"` to allow setup
    - it runs through the run's own jail: the isolation, network and grants every command of that run gets, the approval `run_commands = "ask"` asks, and nothing under `"deny"`
    - it has no network of its own and no read of the checkout the workspace was cut from: a setup step with a wider network would let a dependency it fetches run with it
    - an AGENTS.md block is repository content, so a repository can state the command; it reaches what a command the model chose would reach
    - under a sandbox with no route out (the default network under `full` `sandbox.isolation`), the command has to work offline
    - the recipe measured under `full` `sandbox.isolation`, for a uv project:
        1. `agent6 config set --repo sandbox.home cache`, so jailed commands in this repository share one persistent `HOME` and its tool cache
        2. warm that cache once with your own networked command, from the checkout: `agent6 --config net.toml exec --new -- uv sync --reinstall --link-mode=copy`, where `net.toml` sets `[sandbox] home = "cache"` and `network = "host"` (the host network brings the resolver and CA files with it).
           The reinstall fetches every locked package; a plain `uv sync` over a checkout whose `.venv` is complete fetches nothing, and step 3 then fails offline.
        3. `agent6 config set --repo git.worktree.setup_command '["uv", "sync", "--offline", "--link-mode=copy"]'`: a new worktree's `.venv` is then built from the cache with no route out (1.2 s for a two-package project), importing the worktree's own source.
           `--link-mode=copy` on both steps: the jail binds the cache `HOME` and the working tree as separate mounts, so uv cannot hardlink between them and warns on every install without it
    - the warmed cache serves every working tree agent6 makes for the repository: a `run --worktree` worktree, a fork's, a `--parallel` child's clone and a machine state's clone all get the repository's `HOME`
- Running agent6 as root needs `--allow-root` / `AGENT6_ALLOW_ROOT=1` (plus a banner) and weakens the boundary
    - jailed children run as real root (uid 0), even under `full` `sandbox.isolation`: the uid is no boundary, and the level's layers (the table in [Sandbox](#2-sandbox)) are the whole confinement
    - a setuid bit planted through `openat2` (the one create path seccomp cannot filter) then lands on a root-owned file in the workspace.
      That is local root for whoever runs it outside the jail
    - under `full` or `partial` `sandbox.isolation`, running as root adds no write grants or network routes
    - readable files include root-only ones (`/etc/shadow` under `partial` `sandbox.isolation`; `full`'s rootfs hides it)
- Under `sudo`, agent6 reads the real user's config and secrets (`SUDO_UID` / `SUDO_USER`) and chowns config and secrets writes back, plus the state dir at run teardown, not workspace files.
    - it does not drop privileges in-process; confinement comes from the jail
- A run does not start from an agent6 installed inside its workspace: a jailed command can rewrite that install, and what it writes runs outside the jail when agent6 next starts
    - the check covers the Python environment agent6 runs in and the agent6 package, which an editable install keeps apart from it
    - `--allow-workspace-install` / `AGENT6_ALLOW_WORKSPACE_INSTALL=1` opts in, for work on agent6 from its own checkout; each start then warns with the path
    - a `PYTHONPATH` entry inside the workspace is not checked

#### Tools on PATH

Outside a container, commands search the `PATH` agent6 started with.
They then search the folders in this list that exist and are not already on `PATH`: `/usr/bin`, `/bin`, `/usr/local/bin`, `/usr/local/sbin`, `~/.local/bin`, `~/.cargo/bin`, `/opt/homebrew/bin`, `/snap/bin`, then the wheel's `rg` folder.
Under `partial` and `full`, commands see a folder only if a grant or a `sandbox.tool_paths` folder covers it.
Both keep any other folder off the commands' `PATH`.
A run warns once at startup for each existing `PATH` folder the sandbox leaves out, except `/snap/bin`: snap programs do not start in a jail.
`agent6 check sandbox` marks each folder left out `--` and labels the folders it appends `added by agent6`.
A hand-made link in the folders from `/usr/local/bin` to `/snap/bin` needs its target's folder in `sandbox.tool_paths`; `agent6 check sandbox` lists such links.

Start agent6 from a shell where the tool is active.
Add the settings once per installation or environment.

- **nvm:** `agent6 config add sandbox.tool_paths "${NVM_BIN%/bin}"`
- **pyenv:** `agent6 config add sandbox.extra_read_paths "$(pyenv root)"`
    - `sandbox.extra_read_paths` also lets the file tools read the folder.
    - Only where that folder is not `~/.pyenv`: `export PYENV_ROOT="$(pyenv root)"` in the shell that starts agent6, and `agent6 config add sandbox.pass_env PYENV_ROOT`
- **conda:** `agent6 config add sandbox.tool_paths "$CONDA_PREFIX"`
    - For tools that read `CONDA_PREFIX`: `agent6 config add sandbox.pass_env CONDA_PREFIX`
- **A virtualenv outside the checkout:** From the checkout, add the settings for this repository.
    - `agent6 config add --repo sandbox.tool_paths "$VIRTUAL_ENV"`
    - If its Python lies elsewhere (pyenv, conda), add that installation too.
    - `agent6 config add --repo sandbox.pass_env VIRTUAL_ENV`

Check the search order with `agent6 check sandbox`.
For Python, test the interpreter with `agent6 exec --new -- python --version`.

#### Rust toolchains

Finding `cargo` on the jail's PATH does not mean rustup can find its toolchain.
The jail exposes `~/.cargo/bin` read-only, but its own `HOME` has neither your rustup settings nor the toolchains under `~/.rustup` until you grant them.
The proxy can fail with `rustup could not choose a version of cargo to run` even when `agent6 check verify` finds it.
That check only infers a command or checks its first executable; it does not execute the gate.

For an installed rustup toolchain, grant it, and the registry when the crate has dependencies: `sandbox.extra_read_paths = ["/home/you/.rustup", "/home/you/.cargo/registry"]`.
Test the command with `agent6 exec --new -- cargo test --offline` before a run.
A system-installed Rust toolchain does not need this rustup grant.

Cargo dependencies are separate from the toolchain: an offline build also needs that registry, vendored dependencies or a populated Cargo cache in the jail's HOME.
Use `sandbox.home = "cache"` to retain that private cache across runs, and populate it with an operator command whose network policy permits the fetch.
Do not grant all of your host `~/.cargo` just for its cache: it can contain registry credentials and configuration that jailed commands would then read.

### 5. Network

The agent process's own egress is unbounded.
Its own provider and credential requests follow no redirect, so a bearer goes only where the configured URL says; a request to a loopback destination ignores the proxy variables, so a plaintext loopback bearer stays on the host; a `base_url` or OAuth endpoint carries no userinfo and no fragment.
Model listings, key probes and ChatGPT plan readings use the capped provider request path.
A start also fetches the public price list at `providers.<name>.price_list_fallback` without a key: by default `https://openrouter.ai/api/v1/models` on an entry for Anthropic's or OpenAI's own API, and nothing elsewhere.
The request carries no prompt, code or credential, and an empty value stops it.

`agent6 telemetry export` is host egress too: it dials `[telemetry].endpoint` from the agent6 process with the header values `secrets.toml` holds, outside `sandbox.network`, and only when the operator selected a signal.
The default capture carries outcomes, counts, timings and the journal's ids; `capture = "content"` adds the capped excerpts `telemetry.capture` lists ([config](config.md#telemetry)), which can hold anything a run saw.
In either capture mode, the execution settings log exports only fixed config keys and their source categories, such as `flag` or `preset`.
It shows numbers, booleans, nulls and fixed choices that match the field, and masks other values, including model and preset names.
It skips malformed observations, unknown sources and keys containing user-defined names, and sends no config file paths.
The export dials the endpoint directly: no proxy is taken from the environment, so a plaintext loopback endpoint stays on loopback.
A plaintext endpoint is accepted on loopback only; the Prometheus textfile is written atomically to the operator's path.

A `claude_code` provider's child dials `api.anthropic.com` and `claude.ai` (login refresh) from the agent process; telemetry, crash reporting, and update hosts are disabled by its environment.
While it runs it listens on a same-uid session socket under `/tmp/cc-socks/`, reachable from a jailed command under `partial` and `none` `sandbox.isolation`, whose `/tmp` is the host's.

**`fetch`** is the model's only direct egress.

- `fetch` sends one HTTPS GET without credentials and accepts up to 1 MiB of uncompressed text.
  The HTTP client allows 20 seconds per network operation, with a separate 20-second deadline for reading the body.
  `fetch` returns a redirect's `Location` without following it.
- Hosts on `sandbox.hosts` are read without asking (empty by default).
  Any other host follows `sandbox.hosts_unlisted`: `ask` *(default)* prompts, `deny` refuses without asking.
  With an empty list and `deny`, `fetch` is withheld.
- Write host names with ASCII letters, digits, hyphens and dots.
  Config load refuses a URL, a port or a path.
  Matching ignores case and a trailing dot.
  An international host is matched, looked up and sent in its ASCII form, so `bücher.de` is listed as `xn--bcher-kva.de`.
- Nothing resolves before that gate: a DNS query delivers the hostname to whoever runs its authoritative server, so an unapproved URL never reaches a resolver.
- Behind the gate the name resolves, and every address it yields must be global: loopback, the LAN, and `169.254.169.254` are refused, as is a URL naming one literally.
  An IPv6 address that carries an IPv4 address (IPv4-mapped, IPv4-compatible, NAT64, 6to4, Teredo) must carry a global one: a NAT64 translator delivers `64:ff9b::a9fe:a9fe` to `169.254.169.254`.
  The request dials the resolved address with the name in SNI and `Host`, so no second lookup can rebind it.
- A `content-encoding` other than identity is refused: the cap counts bytes as they arrive, and a decoded stream would expand past it.
- Hidden when a jailed command already has the host network: `network = "host"`, or any `sandbox.isolation` but `full`.
- `fetch` is unavailable to read-only machine agent states (`mode = "read_only"`).

**Hosted web search** (`providers.<name>.web_search`, off by default) runs inside the provider, on the worker's run and ask turns.

- The request's tool list names the provider's search tool; the agent6 process dials no new host, and a jailed command gains no network access.
- A query is text the model chose, which can include workspace content, and it goes to the provider's search service.
- `sandbox.hosts` does not bound it, and neither does `sandbox.network`.
- Results enter the context as untrusted text, like a file the agent reads.
- An entry whose endpoint hosts no search refuses `web_search = true` at load: the `openai` and `claude_code` backends, and an `anthropic` or `responses` entry off the vendor's own address.

**Which network a jailed child joins.** `sandbox.network` is one of:

- `auto` *(default)*: the run's own network where the host can give one, the host's with a warning where it cannot.
- `session`: the run's own, enforced; refuses where the host cannot give one.
  Its members reach each other and nothing off the box.
- `listed`: the run's own, plus https to the hosts in `sandbox.hosts` and the hosts the session allows, through agent6's proxy ([The listed-hosts proxy](#the-listed-hosts-proxy)); refuses where the host cannot give a run its own network.
- `host`: the machine's network, with the host's resolver settings and CA store readable ([Threat model](#threat-model)).

A run's commands share one launcher, so there is no per-command `sandbox.network = "none"`.
A machine state sets its own value in its `config` table, never wider than this one ([State machines](#11-state-machines)).

The run owns one session network.
A holder process creates it, the run keeps it alive with an open descriptor on `/proc/<holder>/ns/{user,net}`, and every child that asks joins those.
Entering a network namespace needs `CAP_SYS_ADMIN` in the user namespace that owns it, so a joiner enters that user namespace too.
It still gets its own mount, PID, IPC, and UTS namespaces, so two members cannot see or signal each other.
When asked, the holder also binds a TCP socket to `127.0.0.1` and a given port in that network and sends it to the agent process before it reports ready.
The socket is close-on-exec in the holder and in the agent process, so no command holds it.

Under `full` `sandbox.isolation`, the only level with namespaces:

| jailed command | `auto` *(def)* | `session` | `listed` | `host` |
|---|---|---|---|---|
| `run_command` | the run's session network | same | the run's session network and its proxy | host network |
| a machine `tool` state | its own, alone | its own, alone | its own, alone | host network |

The column is the value the command's config resolves to: your `sandbox.network`, narrowed by the machine's `[config]` or set by the state's own `config`.

Below `full` `sandbox.isolation` there is no network namespace: `auto` degrades to the agent process's network with a warning (once per run), while `session` refuses.

**Refusals** (fail-closed)

| Configuration | When |
|---|---|
| a machine overlay sets a wider `network` than yours at `full` `sandbox.isolation`, where `session` is narrower than `listed` and `listed` than `host` | `machine check`, machine start |
| explicit `network = session` or `network = listed`, yours or a machine state's | run or machine start under `partial`, `none` or `container` `sandbox.isolation` |

**MCP servers** take their own value per server (`[mcp.servers.<name>.sandbox].network`, default `auto`):

- `auto`: a network of its own where the host can give one, degrading to the host's with a warning.
- `mcp.servers.<name>.sandbox.network = "none"`: refuses instead of degrading.
- `session`: joins the run's network, so a browser server reaches the dev server a background command started.
  Under `sandbox.network = "listed"` it finds the proxy there, with the same variables a command gets.
- `host`: the machine's network.
- agent6 connects to HTTP servers from the host, outside `sandbox.network`, including under `container` isolation.
    - the [editor](acp.md#mcp-servers-from-the-editor) can supply an HTTP or HTTPS URL, including loopback and private addresses, with no userinfo or fragment
    - agent6 ignores environment proxies for editor servers and follows no redirects
    - plain HTTP exposes headers, arguments and replies to anyone on the network path
    - on stateless HTTP a tool's listing can mark arguments (`x-mcp-header`), and a call sends each marked value in an `Mcp-Param-*` header as well, where a proxy on the way can read it
    - a server that answers a header mismatch gets one fresh tool listing and the call once more

#### The listed-hosts proxy

Under `sandbox.network = "listed"` the run's network has one way out: a proxy agent6 serves on a thread of the agent process, on the socket the holder made listening on `127.0.0.1:3128` inside that network.

- It serves one request, `CONNECT <host>:443`, and refuses plain http, another port and a host that is not a plain DNS name, with the reason.
- Four checks run in order before a byte reaches the far side (`sandbox/proxy.py`):
    1. the host is on `sandbox.hosts`, matched as `fetch` matches it, or the session allows it (below), before anything is looked up;
    2. every address the name resolves to is public;
    3. the connection goes to the first checked address, by number;
    4. the visible TLS server name OpenSSL reads from the client's hello matches the `CONNECT` host; then bytes are copied both ways, never decrypted.
- A host not on `sandbox.hosts` is refused at once unless the session allows it; the proxy's thread never asks.
    - Under `sandbox.hosts_unlisted = "ask"` the proxy passes a host whose standing answer for `host.<name>` is "allow host".
      A deny of the host, or "deny unlisted", wins over an allow.
    - Under `sandbox.hosts_unlisted = "deny"` it passes the list alone and reads no answer.
    - Under `ask`, once the command returns, its handler asks about each host refused since the previous result, on the loop's thread, through the gate `fetch` uses (`tools/host_gate.py`): `Allow host: <host>, wanted inside this run's sandbox`.
      It offers "allow host", "deny", "deny host" and "deny unlisted"; the connection is refused already, so it offers no one-call allow.
      After an allow, the result tells the model to run the command again.
      After the operator's immediate stop it asks nothing, and each such host reads not approved.
- A client sends the request head within 8 KiB and 10 s, and the TLS hello within 64 KiB and 10 s; a dial gives up after 10 s; once one side of a tunnel stops sending, the tunnel closes after 30 s without a byte from the other; a send one side does not take within 300 s closes the tunnel; 64 connections are served at once.
- A command finds `HTTPS_PROXY`, `HTTP_PROXY`, `https_proxy` and `http_proxy` set to `http://127.0.0.1:3128`, `NO_PROXY` and `no_proxy` set to `127.0.0.1,localhost,::1`, `NODE_USE_ENV_PROXY=1`, and the CA store (`/etc/ssl`, `/etc/pki`, `/etc/ca-certificates`) read-only.
  No resolver file is bound.
- The result of `run_command` or `run_metric_command` lists, under `network`, each connection the proxy refused since the previous such result, 20 at most, then a count:
    - `refused files.pythonhosted.org:443: not in sandbox.hosts; allowed now for this session, run the command again.`
    - `refused files.pythonhosted.org:443: not in sandbox.hosts; not approved.`
    - `refused files.pythonhosted.org:443: the operator denied this host for the session.`, or the gate's other reason.
  A background command, the verify command, the setup command and an MCP server on the run's network have no such result, so their refusals show in the next one.
- The proxy's connections leave from the agent process, to public addresses of listed or allowed hosts on port 443 only.
- A machine `tool` state, and an MCP server on `auto` or `none`, has a network of its own with no proxy.

Limits:

- With Encrypted Client Hello (ECH), the proxy cannot read the inner name.
  The proxy closes the tunnel if there is no visible name or the outer name differs from the `CONNECT` host.
- A listed host gets whatever a command sends it, so a host that stores uploads (a code forge, a package index, a storage bucket) can carry data out; agent6 does not read inside TLS, so on a CDN that serves many sites from one address a command can ask for another site inside the encrypted session.
- Only https on port 443 goes through; the run's network has no route and no DNS, so a tool that ignores the proxy variables, or speaks UDP, QUIC, ssh or plain http, fails and leaks nothing.
- A name is looked up only after the list or the operator allows it, so a wildcard entry (`.example.com`, `*`) lets a command show any name under it to that domain's name servers.

### Ingress

The loop opens no listener on the host network.
With `sandbox.network = "listed"` only the run's network reaches the proxy listener.
Starting `agent6 web` opens a plain HTTP listener on `127.0.0.1` by default.
A non-loopback `[web].host` requires `[web].allow_non_loopback = true`.
For a non-loopback `--host`, either that setting or `--allow-non-loopback` suffices.
There is no TLS: anyone on the network path can read the secret and token.
For remote access use [the web UI behind `tailscale serve`](web.md#remote-access-tailscale).

#### Who can read and write

| Credential | Access |
|---|---|
| None | Page shell, static assets and sign-in, no stored state |
| Web secret | Exchange for a sign-in token; scrape `/metrics` on the same listener only with `web.metrics_route = true` (off by default), using `Authorization: Bearer <web-secret>`, never a cookie or sign-in token |
| Sign-in token | Read folded state and perform operator actions through the HTTP API, including changing config, reading transcripts and granting previews |
| Live preview key | Read scoped files and submit a form proposal where allowed, never save a file or grant access |

Local processes and commands sharing the host network can reach the listener.
They still need credentials to read masked transcripts or set `sandbox.isolation = "none"` through the API.

- Each launch prints a fresh six-word secret from the session-id wordlist (about 44 bits), unless you supply `--secret` or `AGENT6_WEB_SECRET` (at least 12 normalized characters, [Sign in](web.md#sign-in)).
- Anyone who can read the printed secret, the variable or the flag in the process list can sign in.
  There is no rate limit or lockout against guessing.
- `POST /api/login` returns an HMAC-SHA256 token keyed by the secret, not the secret itself.
  Other API reads and writes require `Authorization: Bearer <token>` or return 401 after framing checks.

**Browser origin.** The page stores the token by origin (scheme, host and port).
A cookie would go to every port, including a forwarded port serving a jailed command's page.
The browser attaches no API credential automatically, and a cross-origin page cannot add the header without a successful preflight.
The API grants no CORS permission.
The shell, assets and JSON responses set `Content-Security-Policy: frame-ancestors 'none'` against framing.

The server does not restrict `Host` to a list: it must also accept the tailnet name.
DNS rebinding remains a network-layer risk: a rebound page without a token can reach public routes and try secrets at sign-in.

**Request bounds.** POST bodies over the limit receive 413.
The default is 1 MiB, with two exceptions:

- New work, session steer and resume allow another 4 MiB of inline images measured before base64 encoding.
- Text saves allow 120 MiB plus 8 KiB for JSON escaping of up to 20 MiB of text.

Chunked POSTs receive 411.
Refusal with an unread body closes the connection, as does a read or response write blocked for 60 seconds.
An event stream waiting for its next event is doing neither.

#### Stale writes and review evidence

**Edit** reads and saves only working-tree UTF-8 text, never a committed revision.
Descriptor-relative opens use `O_NOFOLLOW` on every component and refuse dot-prefixed names, symlinks, multiple hard links and non-regular files.
A save matches the SHA-256 digest against the opened bytes and writes through the same descriptor.
A null digest requires exclusive creation without creating parents.
Web saves serialize; an external writer to the inode does not share the lock.

**Findings** use the same authenticated session lookup and body limits.
Only the live worker appends actions to its journal.
`sessions.ipc_requests` publishes whole requests and replies under the private session's `review-actions/`; request IDs cannot escape it.
Without a live worker the writer takes `worker.lock` and rechecks liveness and review version before appending.

**Merge** into a checkout branch fails in `app.merge.execute_merge()` on unreadable review evidence.
Unless `review.block_on = "none"`, each open grounded block finding needs a resolution with a reason.
The session writer lock excludes dispositions and other writers through merging the pinned source commit and recording the stamp.
Git's conditional ref update rejects a concurrently moved target.

Review comparisons and files come from recorded Git trees by ID.
`ReviewLocation` validates paths and sides; regular-file reads never follow stored symlinks.
The browser renders findings and resolution reasons as text, not HTML.
Source highlighting loads grammars only from the language pack's default cache and never reads a `language-pack.toml` in the checkout, so a checkout cannot name a native library for the web UI's process to load (GHSA-2r66-mx56-cpj6, `tests/security/test_highlight_grammar_source.py`).

#### Preview containment

Only a signed-in client can open, renew, extend permissions on or close a [Files preview](web.md#files-page).
The server keeps at most 128 live keys.
Each random 256-bit key fixes the resolved revision and ignored-file permission for the Files blob reader (20 MiB per file, no hidden paths or symlinks).
Closing revokes the key and its grants; without signed-in renewal they expire after 30 seconds.

**Navigation.** Documents require `Sec-Fetch-Dest: iframe`; resource reads check destination and media type.
Missing metadata, standalone documents, objects, embeds and ungranted scripts receive 403.
Browsers supply Fetch Metadata over HTTPS or localhost; non-browser clients can forge it but still need the key.
This blocks standalone navigation where CSP cannot ([containment probe](https://github.com/agent6-dev/agent6/blob/master/bench/web-preview-containment.md)).

**Origin.** The UI's `frame-src` limits navigation to the preview path.
Preview responses, including refusals, set:

- CSP `sandbox`, `default-src 'none'`, `frame-ancestors 'self'`, `base-uri 'none'` and `object-src 'none'`
- `Referrer-Policy: no-referrer`, `X-DNS-Prefetch-Control: off`, `nosniff` and `no-store`
- CORS permission only for origin `null`, the sandbox's opaque origin

**HTML.** The frame and its policy disable scripts by default.
Styles, images, fonts and media stay under the key's preview path; inline styles are allowed.
A Files link cannot enable scripts.
**Run scripts…** requires confirmation for each open page.

- The grant enables scripts in both frame and document without restoring the origin.
- The server confines all reads on that key to the page's folder and descendants and serves only the opened file as a document.
- CSP blocks outside resource loads, workers and nested frames.
  **WebRTC still lets scripts send every readable file to any server.**
  For a top-level page that means every file Files shows.

**Forms.** Only the opened working-tree HTML document gets `allow-forms` and `form-action` for its own preview address.
Other documents and refusals use `form-action 'none'`.
Submission requires the live key, `Sec-Fetch-Dest: iframe` and `Origin: null`.
It holds one URL-encoded proposal in memory without file I/O.
Only a signed-in client can collect it.
The server derives the sibling `.answers.json` path from the page, never a field.
The UI asks before saving through Edit with the confirmed digest.

On load the server reads saved answers through Edit's reader with the same refusals.
It escapes values for each attribute or `textarea`, skips password fields and adds no script or sandbox permission.
An unusable page or file leaves the HTML unchanged with a reason quoting no value.

**Markdown.** Each key holds one rendered snapshot matched to the displayed source digest.
Raw HTML stays escaped.
The frame has only `sandbox="allow-scripts"`, without same-origin, top-navigation, form or popup permission.
CSP permits only the UI's nonce-authorized script and styles.
Repository images, native video and audio, and error reads use the confined preview path.

The UI accepts messages only from its own markdown frame (`event.source`).
HTML has no message channel for saves.

- The code-block button sends `{type: "preview-copy", text}`.
  Only the UI can copy, while user activation is current; no preview frame has clipboard permission.
- The checkbox script proposes `{type: "preview-save", name, text}` from the snapshot.
  Only the displayed working-tree file's name qualifies; each save needs confirmation and uses Edit with the displayed digest.
- **Load** requests confirmation in the signed-in UI, which shows the server-held full addresses and warns what they disclose.
  Neither the message nor the grant request supplies hosts or markup.

Before consent `img-src` and `media-src` allow only the preview path and remote elements lack fetching attributes.
The grant takes only the key and adds the snapshot's HTTP(S) image origins to `img-src` and video and audio origins to `media-src`.
Messages, URL parameters and later disk changes cannot add origins.
Serialization rejects credentials, malformed ports and CSP delimiters.
Loading sends the full address and the browser's IP address to the remote server; `sandbox.network` does not constrain the browser.

#### Clipboard and background traffic

All web copies pass through `writeCopy`.
It refuses control characters except tab, line feed and carriage return, states the reason and changes no text.
Terminals treat pasted controls as input; `ESC [201~` ends a bracketed paste.
Bidirectional and zero-width format characters copy unchanged: they affect reading, not terminal actions.

PWA assets are static and the service worker passes requests through (no Web Push or VAPID).
Telemetry requires [operator-started export](cli.md#telemetry-export) or the opt-in scrape route.
There is no auto-update or remote control plane.

### 6. Approvals

- `[sandbox].run_commands` gates every command tool: `auto` (the default) runs a command unasked under `full` isolation with a network other than `host`, and asks elsewhere; `ask`, `allow` and `deny` hold everywhere; a prompt shows the argv
- In `ask` and `plan` modes `allow` and `auto` ask, unless `sandbox.protect_workspace` keeps the workspace read-only to commands: `auto` (the default) does under `full`, except in an execution that has a worktree setup command to run, `on` refuses elsewhere, `off` never does.
- Under `ask`, each `mcp__<server>__<tool>` call prompts with its arguments unless a standing answer applies.
  Configured servers take `[mcp.servers.<name>].approve` (default `ask`) and the scope `mcp.<name>`.
  The execution roster reserves every configured name, even for a disabled server.
  A server supplied by the front-end always takes `ask` and the separate scope `mcp.editor.<name>`, even under `--auto-approve`.
  Each successful ACP session open replaces the editor list and clears its standing grants and denials, even for the same names.
  Denying a call does not prevent the program from starting.
- An "allow all" answer to an MCP prompt covers that server, never the command tools or another server.
- At a terminal, "allow all" and "allow host" last through follow-ups at `next` until the `agent6` command exits.
  The first execution of a new terminal command clears the session's grants, even for `agent6 resume`.
  A "deny all" answer lasts for the session.
- A "deny all" answer to an MCP prompt withdraws that server's tools from the next turn.
- A tool name matching no tool advertised by a running server is refused before approval.
- A prompt lists the answers it offers, and the gate takes no other: an answer it did not offer denies.
  The CLI accepts an offered answer's label as well as its letter or alias, and asks again at a line that matches none.
  Typing "deny" refuses this call only.
  Where the prompt offers "deny all", "never" is its alias.
- A page left open through a resume or a machine restart cannot answer the new execution's approval.
- A scope holds one standing answer: the latest replaces the other, and an ask that waited behind another takes the answer given meanwhile for its scope.
  The detach prompt's "approve all" is an answer too: it replaces an earlier "deny all" for `command` and each `mcp.<server>`.
  `AGENT6_DETACHED_AWAY=approve` grants only a scope that holds no answer.
- A `fetch` prompt for a host off `sandbox.hosts` offers "allow" for this URL once, "allow host", "deny", "deny host" and "deny unlisted".
  A host answer is remembered under the scope `host.<name>`: an allow until the next terminal command starts an execution, a deny for the whole session.
  "deny unlisted" refuses every host off `sandbox.hosts` for the whole session without asking, under the scope `host`; a listed host still passes.
  A host given as a literal IPv6 address carries the scope `host` with the one-call answers: it is asked about each time until "deny unlisted" refuses it.
- A command's ask about a host its connection reached under `sandbox.network = "listed"` offers the same answers but the one-call allow, under the same scope: an answer given on a `fetch` covers a command, and the reverse.
- The sandbox-off gate takes no standing answer; it says so, and no front-end shows the button
- After approval, a pending immediate stop blocks the command, MCP call or fetch.
- `sandbox.isolation = "none"` with auto-approved `run_command` adds a one-time gate: `Continue? [y/N]` interactively, a warning in CI and `machine run`.
- A prompt with no operator to answer it: a headless run whose commands are asked for refuses to start unless `AGENT6_DETACHED_AWAY` is `deny` (auto-deny), `wait` (park it for a front-end) or `approve` (grant the `command` and `mcp.<server>` scopes that hold no answer).
  Under `approve`, a fetch or a command's connection outside `sandbox.hosts` still waits for an answer when `sandbox.hosts_unlisted = "ask"`: `approve` grants `command` and `mcp.<server>`, never a host.
  The waiting line names the requester and tool.
  It shows up to 120 characters of the approval payload on one line.
  A fetch approval starts with the host and path.
  A command approval starts with the command line.
- A machine's agent states share standing answers by scope in the instance directory.
  Individual replies, questions, steers and logs stay in the state directory.
  `AGENT6_DETACHED_AWAY=approve` grants only unanswered command and enabled MCP scopes, never hosts, and cannot override a configured `deny`.
  A grant lasts through state changes and `--exit-on-wait` until the machine stops or ends.
  The next `machine run` drops the grants a killed supervisor left, before any state runs.
  A standing denial stays with the instance.
  Without a standing answer or a front-end, a machine waits for approval under `wait` and denies otherwise.
- A child or reviewer a run dispatched puts its approval, or the question it waits on, to that run's operator: the prompt shows on the run, named for the child, an approval with the child's own isolation and network, and the answer goes back over the session's file bridge, which no jail can reach.
  With [`harness.parallel.parent_answers = true`](config.md#harnessparallel), a question a child's model asks with `ask_user` goes to that run's model instead, which answers with `answer_child`; the operator can still answer it, and an approval always goes to the operator.
  An "allow all" or "deny all" given on the run covers its children for that scope, and a "deny unlisted" covers their asks for any host.
  A run and every session it dispatches and answers for share one set of standing answers, in the run's session dir.
  A deny or a cleared allow on the run holds for each child at its next read, and after "allow host" on the run a child's proxy lets that host through at its first connection.
  A child started on its own holds its own answers, and so does a child nobody answers for (`compare`'s judges).
- `agent6 mcp serve` has no operator at all, so the tools that would prompt are not published, and a host a command reached under `listed` stays refused.
  Where `run_commands` resolves to `"ask"` or `"deny"` its command tools are absent from `tools/list`, and a client that names one is told which setting withheld it ([the tools](mcp.md#serve-agent6-over-mcp)).

### 7. Git

**agent6's own git**

- On macOS, agent6's own git runs on the host, outside any jail, under both `none` and `container`.
  Even when commands run in a Linux container, a change to the mounted checkout's `.git` can affect git on the Mac.
- agent6 commits selected paths or the index through `vcs/git/index_ops.py`.
  `vcs/git/worktree_ops.py` handles checkouts, stashes and refs, and `vcs/git/merge_ops.py` handles chain commits and merges.
  `vcs/git/ops.py` holds the private helpers, worktree sync and the squash-merged branch deletion below.
  `vcs/git/status_read.py` reads HEAD and worktree status, and `vcs/git/tree_read.py` reads trees, commit ranges and diffs.
  `vcs/git/ref_read.py` reads refs, stashes and commit history.
  `vcs/git/read.py` handles repository metadata and index queries.
  The web Git and Files tabs read through `vcs/git/history.py` and `vcs/git/files.py`.
  Only the `vcs` package's modules may import the private runner, `vcs/git/command.py`, enforced by `test_only_the_vcs_package_imports_the_runner`.
    - the package spells no destructive verb at all: `push`, `reset --hard`, `commit --amend`, `rebase`, `filter-branch` / `filter-repo` and any `--force` / `-f` appear nowhere in it, so there is nothing to enable.
      `test_the_vcs_package_never_spells_a_destructive_verb` pins every verb but `filter-repo` in every module of the package, exempting two argv: `push` inside a `git stash push`, and the one `branch -D` below
    - the collectors on the [subprocess allowlist](#12-host-side-subprocess-allowlist) carry the same hardening flags.
      By default, these flags switch off the repository's hooks, fsmonitor, external diff, textconv, commit signing, signature verification, automatic maintenance, and filter and merge drivers.
    - `sessions diff` and `ask` read only.
    - `skills install` clones with fixed argv.
- The web Git page's writes go through the same package, under the sign-in: stage and unstage by file, restore one tracked file from the index after a confirm, commit the index under the repository's own identity, create a branch at HEAD, switch branches.
  Each is refused while a session is live in the checkout; the page never deletes an untracked file, pushes, pulls, rebases, amends or resets.
- The Git page's **Fetch** brings a remote's branches, or one pull request, into `refs/remotes/<name>/` and merges nothing.
    - a branch fetch prunes deleted remote-tracking branches but keeps the default-branch link and fetched PRs
    - Fetch refuses all ref changes if a remote branch would occupy the default-branch link or the pull request namespace.
    - Fetch and Fetch PR refuse overlapping remote names because their tracking refs share a namespace.
    - tags, submodules and `FETCH_HEAD` are left alone.
    - The network step runs in a scratch repository in agent6's state base (`$XDG_STATE_HOME/agent6/fetch/`), which no jail reaches.
      There `git fetch` reads the operator's global and system config and no key of the project's `.git/config`: a jailed command can write that file below `full` `sandbox.isolation`.
    - The project lends its object store and the remote's URL; the page shows that URL, and the fetch connects wherever it points with the operator's own credentials for that host.
      That git runs on the host and reads those object files, and a jailed command can write them where it can write `.git`.
      A file planted there can tell it that an object exists.
      An alternate planted there that names another repository makes it list that repository's refs on the host (`git for-each-ref`) and send their tips to the remote.
      To copy an object out of another repository, a jailed command also needs a remote that sends a crafted pack, an alternate or a link among the object files, and that object's id.
    - The transport is https, ssh or a local path, checked on the URL and again by git (`GIT_ALLOW_PROTOCOL`).
    - The sending side of a network remote runs on the remote's host.
      For a local remote, a path or a `file://` URL once the operator's `url.<base>.insteadOf` rules apply, the sending side is the `git upload-pack` of the repository at that path, and it runs where agent6's own git runs there: in the git jail of a recorded repository, else on the host.
      git refuses the fetch where such a rule makes the URL a relative path.
    - A fetch still running at 120 s is stopped; one whose sending side runs in a git jail is stopped at 1,800 s (the transfer limit).
      A failure's reason carries no http(s) user or password.
- One operator-only exception: `sessions prune --delete-squashed` force-deletes a run branch or chain ref the manifest confirms was squash-merged.
  The base must still hold the recorded commit or the run's content (merging the ref into the base would change no file).
  Prune writes that record itself for a run merged by hand, on the same content check.
  A branch's or chain ref's line carries the sha to undelete it.
- With `git.backend = "git"`, agent6's git ignores replace refs (`GIT_NO_REPLACE_OBJECTS`) and grafts (`GIT_GRAFT_FILE` names no file).
  It does not fetch missing objects from a promisor remote (`GIT_NO_LAZY_FETCH`).
  The jail limits which files git can read, but does not verify the history or content git shows you.
  Where a command can write `.git`, it can change what you see:
    - A commit-graph can supply a different tree or different parents for a commit, so its diff can show other changes and its log can follow another history.
    - A `shallow` file can hide a commit's parents, so the log stops at that commit even when the earlier commits are present.
    - A substituted loose object can give a file view different bytes for the same blob ID.
    - A substituted pack index can point a blob ID at another blob in the pack, so the file view shows the other blob's bytes.
    - A symlink in place of a loose object can make git show the contents of another object it can read.
- Host-side git calls use `vcs.git.policy.git_environment` to remove configured `api_key_env` names, so credential helpers and content drivers never inherit them.
    - Of the shell's `GIT_*` variables, only `GIT_ASKPASS`, `GIT_AUTHOR_DATE`, `GIT_COMMITTER_*`, `GIT_EDITOR`, `GIT_SSH`, `GIT_SSH_COMMAND`, `GIT_SSH_VARIANT` and `GIT_TRACE*` pass through; agent6 can still supply explicit settings such as `GIT_INDEX_FILE`.
    - Other PATH, SSH, proxy and credential-helper variables stay.

**Receipt evidence**

- Receipts read the journal and manifest, with no provider call, test execution or environment probe.
- Execution-target stamps persist environment inheritance policy and variable names, not variable values; they record user, HOME, workspace roots and effective controls explicitly.
- On macOS the isolation control records where agent6 runs git, separately from the warning that model commands could write `.git`.
  Replay reads the recorded controls, not the viewing machine's platform.
- Target and lifecycle observations grant no stop authority and do not prove restrictions beyond their recorded enforcement owner and probe state.
- Reversal guidance uses recorded object IDs and checks commit relationships through read-only git operations.
  A missing stamp or object cannot authorize a guessed reversal.
  See [VerificationEvidence](formats.md#verificationevidence) for evidence limits.

**A `git` the model runs through `run_command`** runs like any other command: unconfined under `none`, inside the container under `container`, in the local jail under `full` or `partial`.
Agent6 does not screen its argv.

- A linked checkout's recorded repository git dir and its admin entry are bound read-only under `full`, including for user-created worktrees, with the same hidden-path masks as other binds ([Sandbox](#2-sandbox)).
  `git status` and `git log` can read, but status cannot save refreshed stat data in the index, so later calls may repeat filesystem checks; commits cannot create their locks.
- `protect_git = "on"` requires `full` `sandbox.isolation` to bind-remount `.git` as read-only; unless `git.control = "model"`, `auto` (the default) binds under `full` and keeps the edit tools' refusal at every level
    - a mount nested under `.git` stays visible and read-only
    - a rewrite fails; `push` has no egress unless `sandbox.network = "host"`, or `"listed"` with the forge on `sandbox.hosts`
    - a grant that contains the workspace does not lift it ([Sandbox](#2-sandbox))
- Under `partial` `sandbox.isolation`, `protect_git = "auto"` degrades with a warning and `"on"` refuses to run
- Under `full`, a write grant that holds the workspace two or more levels down lets a command move `.git` with the folder: `"on"` refuses there, and `"auto"` warns
    - a jailed command there can plant a `filter.<n>.clean` plus a `.gitattributes`; agent6's own auto-commit (a temp-index `git add -A` in the checkout's jail) blanks every driver the repo defines unless `git.run_repo_drivers` is set
    - Landlock cannot express the exclusion: a directory grant is recursive and stacked rulesets intersect, so denying `.git` means not granting the workspace root either
- `git.control = "agent6"` is enforced where `.git` is read-only to jailed commands; under `sandbox.isolation = "none"` the run warns that `git commit` run by the model commits directly to the checkout's branch.
- Where a jailed command can write `.git` (`partial` `sandbox.isolation`, `sandbox.protect_git = "off"`, `git.control = "model"`), agent6's own git at or under that checkout runs in the checkout's jail (`tools/git_jail.py`).
  agent6 lists the repository's content drivers and then runs its git command: a driver written into `.git/config` between the two steps is not blanked, and runs in that jail.
    - the jail is the one a command in the checkout gets, with `.git` writable, no network, no [link made in `HOME`](#command-home), and a temp folder and a config folder of its own under agent6's state
    - a linked worktree added from that checkout (`git.worktree.kind = "linked"`) is made by one `git worktree add` in that jail.
      For that call, the jail grants one more folder read-write: the new worktree's, which agent6 makes empty first.
      The agent6-gitoxide helper would add the worktree on the host, so under `git.backend = "gitoxide"` agent6 refuses that add and names `git.backend`
    - each process shares one git jail per checkout and agent6 config
        - under `git.backend = "git"`, each jail reads the operator's git config, including the commit identity, when it opens; under `"gitoxide"` no git runs in it, and it reads none
        - each `jail_at` block, running command and temporary git folder holds its jail
        - when agent6 removes or moves a checkout, it stops reusing that checkout's git jails and closes each as soon as it has no holds
        - above eight open git jails, the process closes the least recently used jail without a hold
        - if every jail has a hold, all stay open until a hold ends
    - agent6's Python opens no file by name in that checkout, its `.git` or the jail's temp folder: fixed `/bin/sh` scripts in the jail copy the index, copy each object file that has another hard link, remove a lock left by a git agent6 ended, edit `.git/info/exclude`, read `.git/shallow` and add fetched packs, and blame's work tree is in the jail's config folder, which the jail only reads
    - the host still reads by name a session clone's `.git/agent6-origin`, and a linked worktree's `.git` file and `commondir` until its record holds a git dir
        - agent6 writes the record of a linked worktree it adds from a recorded checkout as part of the add, with the checkout's level and the git dir the checkout's record holds, else the checkout's `.git`.
          git's own answer for that git dir follows a `commondir` a command can plant: agent6 does not take that answer
        - it reads the `worktrees/*/gitdir` files of that git dir, which the main checkout's commands can write where it has a record too, from a descriptor: no link followed, a regular file only, 4,097 characters at most
        - under `git.backend = "gitoxide"` the helper opens the repository on the host
    - under `none` `sandbox.isolation`, and under `container` on a host with no jail, that git runs on the host, where such a driver runs a program
    - a process that set up no jail for its git refuses git there, naming the checkout
- A `.git` a jailed command can write is as untrusted as a script the model wrote: it can name another repository's objects (an alternate, a `gitdir:` file, a `commondir`, a symlinked ref).
  agent6 runs the sending side of an import under the sender's own jail, so an import brings only what the sender's commands could read.
  Your own `git` in such a checkout is your act: it follows that `.git` as git does.
    - an import copies a clone's commits into its repository: a child's, a fork's, a `run --worktree` run's, a machine state's.
      The clone's `git upload-pack` runs through `spawn_in_jail` under the policy a command in that clone gets; under `full` its network is its own and empty
    - an import that resolves a weaker `sandbox.isolation` than the clone's commands last ran under refuses and names both levels: a later `sessions prune` under another config, or with `AGENT6_DISABLE_SANDBOX=1`, would read the clone with more reach than they had.
      The clone's session manifest and its `.git` access record (below) each name a level, and the stronger is the floor; a `container` level and a session that records no level set no floor, and a record that names no level counts as `full`
    - a fetch of an import that runs past 1,800 s (the transfer limit) is stopped, and the import fails; the sender ends with its fetch
    - under `none` `sandbox.isolation` nothing confines it; under `container` it runs in the host's jail, at the level `auto` resolves to
    - `agent6-gitoxide` reads the repository it fetches from on the host, so agent6 refuses a fetch through that helper, naming `git.backend`, where git would run the sending side in a jail: an import's under the sender's own jail, any other fetch's in a recorded repository's git jail at `full` or `partial`.
      With `git.backend = "gitoxide"`, the parent checks the sender's isolation before dispatching work, including a continuation.
    - a clone of the repository holds only what the repository's git jail can read (**A clone's object files**, below)
    - every other fetch out of the repository (seeding its clone, a resume, a machine state, the Git page's Fetch of a local remote) runs the repository's `git upload-pack` in its git jail, and brings only what that jail can read.
      git also serves `<path>.git` where the path a fetch names holds no repository: a fetch whose path no record covers refuses where a record covers `<path>.git` and its git jail runs at `full` or `partial`
    - agent6's own git reads that `.git` too, so a status, a diff or a log of such a checkout can show content the model shaped
    - under `partial` that git can also learn that an object outside the checkout exists and change an outside object file's times, as a command there can ([Does not hold](#threat-model))
        - `git cat-file -e` finds another repository's commit through a planted alternate or a symlinked loose object
        - git freshens an outside object file in place of writing an object an alternate already holds, which sets that file's access, modification and change times
    - where agent6's own git runs on the host, it writes where such a `.git` points: a fetch into a session's clone whose `commondir` names another repository writes the fetched commits and refs there.
      In a recorded clone's git jail, it writes only where that jail can
    - a clone holds its own copy of the repository's object files where a jailed command or a container's command can write the clone's `.git` (the table below)
    - agent6 records the write access for the checkout before commands get it, in its own state (`$XDG_STATE_HOME/agent6/<checkout-id>/git-writable`), with the `sandbox.isolation` they run under; each start that leaves `.git` writable writes it again, and a later config that protects `.git` leaves the record.
      Dropping a machine state's clone removes its record.
      The sentence every surface prints is: "A model's commands could write this checkout's .git: treat .git there like any file the model wrote."
        - `agent6 check sandbox` reads the stored record of the checkout it runs in, and the controls a run there would get now
        - a run's start line, `sessions show`, the receipt and the web and TUI session views read the controls their own session ran under: a session that ran with `.git` protected prints nothing, in a checkout with a record too
        - a container run of a child's clone or a linked worktree mounts the outermost checkout, whose `.git` its commands can then write: the session's own checkout and the mounted one each get a record
        - a linked worktree's record holds its repository git dir on a second line, from the first start that records it; agent6's git and the commands' jail take the dir from there and never read the `.git` file again
        - a record that holds no git dir at a linked worktree takes the one its `.git` file names at the next start
        - under a jail or a container, a start whose commands could write `.git` refuses, before it writes a record, in a checkout whose `.git` is a file and no linked worktree's: a submodule's checkout, a separate git dir
        - where an older record is there in such a checkout, agent6's git refuses and names the record
        - a recorded git dir that is gone, or keeps no worktree entry for the checkout, refuses agent6's git and the start in one sentence naming the record file to delete; the next start then reads the `.git` file, which a command run there could have changed
- The protected scope is the project's own `.git` at every isolation level (the in-process edit tools refuse writes under it; [File access](#3-file-access))
    - a nested `.git` (a vendored repo's, a submodule's) is workspace content, writable like any other file

**A clone's object files**

A `git clone` on one filesystem shares each object file with its repository by hard link.
A write to such a file in the clone rewrites the repository's stored object: the repository then shows the written content under the stored id, and only `git fsck` reports it.
A clone of a repository with a `.git` access record shares no object file where the repository's git jail runs at `full` or `partial`: git's transfer protocol makes it, and it holds a pack of its own.
Any other clone copies the object files where a jailed command or a container's command can write the clone's `.git` (`git clone --no-hardlinks`), and keeps the hard links at every other row.

| `sandbox.isolation` | `sandbox.protect_git` | `git.control` | The clone's `.git` | Its object files, unless by transfer |
|---|---|---|---|---|
| `full` | `auto` or `on` | `agent6` | read-only to commands, refused to the edit tools | hard links |
| `full` | `auto` | `model` | writable | copied |
| `full` | `off` | either | writable | copied |
| `partial` | `auto` or `off` | either | writable to commands | copied |
| `container` | `auto` or `off` | either | writable to the container's commands | copied |
| `none` | `auto` | `agent6` | refused to the edit tools; commands reach the repository's `.git` too | hard links |
| `none` | `auto` | `model` | writable | hard links |
| `none` | `off` | either | writable | hard links |

- The rows hold for every clone agent6 makes: a `run --worktree` run's, a fork's, a child's, a machine state's.
  Under `git.backend = "gitoxide"` the helper copies the object files at every row.
  That helper reads the repository on the host, so agent6 refuses to clone a recorded repository through it where the repository's git jail runs at `full` or `partial`, and names `git.backend`.
- A clone of a recorded repository whose git jail runs at `full` or `partial` runs the repository's `git upload-pack` in that jail, and `git clone --no-local` on the host receives what it sends.
    - the clone holds only what that jail can read: an alternate, a `gitdir:` file, a `commondir` or a symlinked ref that names another repository brings none of that repository's objects
    - fetches with the same jailed sender then bring the commits the repository's `refs/agent6/` refs hold, the commit the clone's session starts at, and the base commit of a review or its fork, each when no ref brought it; the clone gains none of those refs
    - the clone, or one of its fetches, that runs past 1,800 s (the transfer limit) is stopped, and the clone fails
    - measured once at `partial`, on a 101 MB `.git` on a shared 4-core machine: the clone took 17.7 s by transfer against 5.4 s for a local clone with copies, and its `.git` holds 37 MB against 101 MB
- `sandbox.isolation = "auto"` takes the row of the level it resolves to.
- `sandbox.protect_git = "on"` has one row: it refuses to run outside `full` `sandbox.isolation` and beside `git.control = "model"`.
- Under `none` a command reaches the repository's `.git` whatever the clone holds: with no jail it writes every file you can.
  Where the edit tools can write the clone's `.git` (`protect_git = "off"` or `git.control = "model"`), they can write the repository's object files through the links too, once a command makes them writable: git makes them read-only.
- Under `container` the repository's object files can sit outside what the container mounts: a linked worktree keeps them in its main repository.
  A copy keeps the container's commands away from them.
- Each start that lets a jailed command or a container's command write a checkout's `.git` copies every object file of that checkout that has another hard link, before the commands start.
  The copy covers every such file, whatever made the link: a clone made under `none`, a clone made by hand, a link made after an earlier start.
    - a fixed `/bin/sh` script, run in the checkout's git jail or else on the host, copies each such file into a new folder in the objects folder and renames the copy over it
    - the script follows no symbolic link: one at or under the objects folder fails the start, naming the link
    - when it copies a file, the start prints one line: `[agent6] /work/repo: copied 7 object files that had another hard link (1,894 bytes); the model's commands can now write this checkout's .git`
    - a copy that fails, or runs past 120 s, fails the start with its reason; the `.git` access record stays, and the next start copies the files still shared
- Measured on a 144 MB `.git`: a clone takes 0.42 to 0.48 s with hard links and 0.67 to 0.79 s copied, and a copied clone holds 134 MB more.
- Measured once at `partial`, on a `.git` of 4,862 object files (88 MB) on a shared 4-core machine: the copy adds 0.11 s to a start that finds no shared file, the opening of the checkout's git jail included, and 18.8 s to one that copies every file.

**Repo-controlled host code in a poisoned `.git/config`**

- `core.fsmonitor`, `diff.external` and `diff.<d>.textconv` are always off.
- `gpg.program` and the other signing programs never run: agent6's git signs no commit (`commit.gpgSign`) and verifies no signature (`log.showSignature`).
- `gc.recentObjectsHook` never runs: agent6's git starts no automatic maintenance (`maintenance.auto`).
- `core.sshCommand`, `core.gitProxy` and a credential helper never run.
    - a fetch between the repository and a session's clone runs in the same scratch repository as the Git page's Fetch and reads no key of the receiving config: no `url.<base>.insteadOf` sends it to another repository, and it takes a local path only (`GIT_ALLOW_PROTOCOL`)
    - git checks the fetched objects before they are copied in (`fetch.fsckObjects`), and refuses a tree that holds a `..` or `.git` entry
    - that fetch downloads no bundle, runs no `core.alternateRefsCommand`, fetches no submodule and no tag
    - agent6 applies git's two rules itself: a fetched branch that is checked out somewhere is left alone, and an update of any ref that no `+` forces must fast-forward
    - in a partial clone, a read that needs a missing object fails instead of contacting the remote
- `core.worktree` does not send agent6's git to another directory: where the repository's own config sets the key, every call names its checkout (`GIT_WORK_TREE`), the directory whose `.git` is the git dir git found.
    - a linked worktree's or a submodule's git dir keeps no other record of its checkout: there, a `core.worktree` that names another directory refuses the call
    - agent6 reads the key before each call, in the listing that names the content drivers.
      Where a jailed command can write `.git/config`, a key it sets between that listing and the call moves the call to the directory it names
    - where git cannot list the repository's config, or gives no answer when asked for the checkout, the call does not run
- `core.pager` and `pager.<cmd>` never run: every agent6 git call carries `GIT_PAGER`, set to your `GIT_PAGER`, else your `PAGER`, else `less`.
- `blame.ignoreRevsFile` is honoured for a repository-relative regular file, which blame reads as a private copy in a private work tree, since git opens the configured path itself after any check; the Files view's blame refuses any other value, since git would open the file on the host and quote its first unparsable line.
    - Finding line-origin classification uses the same bounded blame reader and records an unknown reason on refusal.
    - Review refuses a `blame.ignoreRevsFile` hidden by `sandbox.hide_paths` before opening it.
    - Blame refusals name the setting and failed constraint, not the configured value.
    - Line origins remain unknown when the citation or any changed path is hidden, so rename detection cannot read hidden candidates.
    - Line-origin and rule-loading records omit Git subprocess output from failure reasons.
- agent6's own git runs under the `git.run_repo_hooks`, `git.run_repo_drivers` and `git.backend` of the config its command, page or request loaded.
    - a command loads it at its first git operation; a run, a resume, an ACP prompt, `agent6 web` and `agent6 mcp serve` load it at their start
    - a fork loads it with the preset its source replays
    - the TUI loads it again each time its config page opens or saves
    - the web hub, file editor, file previews and config page keep the server's startup git policy, even after a config edit
    - other web requests that run git load their own policy and answer 422 if the config fails to load; an event stream keeps the policy it opened with for the stream's life
    - an ACP request that runs git loads its directory's config for itself
- `.git/hooks/*` run only under `git.run_repo_hooks = true` (default false); `core.hooksPath` points away, so a hook cannot fire on agent6's auto-commit.
- Content drivers (`filter.<n>.clean` / `smudge` / `process`, `merge.<n>.driver`) are off by default (`git.run_repo_drivers`), neutralized per name
    - the clean filter runs on the auto-commit's `git add`, the merge driver on the chain merge's `merge-tree`: a cloned poisoned repo fires one without any model action
    - each override names its driver's key whole (`--config-env`), so a name that holds `=` is switched off too; it reads its empty value from `AGENT6_GIT_BLANK`, which every agent6 git call carries
    - `true` honors them, as Git LFS installed in the repository (`git lfs install --local`) needs; a global `git lfs install` works without it
    - a worktree sync or a branch switch on the web Git page refuses before moving files if a changed path has a required filter agent6 blanks

**A nested repository's own config**

- A repository inside the workspace (a vendored one, a submodule, one a command made) has a `.git/config`, attributes and hooks of its own, which a jailed command can write at every isolation level.
- agent6's own status, diff, branch switch, staging, stash and commit run no git inside one.
    - a status or a diff compares the commit the nested repository is at (`--ignore-submodules=dirty`), so one whose own files changed reads unchanged
    - `checkout`, `switch` and `stash apply` run quiet, without their list of local changes
    - `git add` (the per-turn commit, a run's diff, the Git page's stage) leaves out, by pathspec, each nested repository the index records; `git update-index` then records the commit it is at, which git reads without running there.
      Where a directory above one is ignored, git names the directory and exits 1 with the add done: agent6 takes the add as done when git's error output is that notice alone.
      For a per-turn commit or run diff, the outer repository's `git add --dry-run` identifies untracked repositories with no commit checked out so agent6 can leave them out too.
      Where a directory above one becomes a symbolic link, git refuses the pathspec (`beyond a symbolic link`) and the per-turn commit fails
    - `git stash push` (the auto-stash) leaves them out the same way, and no stash moves a nested checkout
    - git refuses an empty commit by printing a status, which runs git there: agent6 refuses an empty commit itself, and tells git to allow one (`--allow-empty`).
      Undoing the change between that check and the commit produces an empty commit
- `submodule.recurse`, `diff.submodule` and `status.submoduleSummary` are off on every call: no checkout recurses into a submodule, no diff renders inside one, no status summarizes one.
- A directory laid out as a git dir is a repository only as a `.git` (`safe.bareRepository=explicit`): agent6 started below any other finds no repository.
- Review asks each selected submodule for its status with that submodule's hooks and drivers off, whatever `git.run_repo_hooks` and `git.run_repo_drivers` say.
    - that is two steps, a listing of the submodule's drivers and then the status: a jailed command that rewrites the submodule's config between them can make the status run a program: in the checkout's jail where a `.git` access record covers it, otherwise on the host

### 8. Secrets and `connect`

`agent6 pack` copies credentials into the workspace at `.agent6/config/secrets.toml`.
A present pack stops every run until it is unpacked or deleted, even on its origin host and home.
`pack` verifies git's ignore decision and refuses tracked `.agent6` paths before writing the snapshot.
That refusal is the pack's only protection: `.agent6/` is an ordinary directory to file tools and commands.

A model can write a pack of its own there.
`agent6 unpack` trusts the files in `.agent6/` as they are: it installs them into this home's config and state, and compares none with the manifest's hashes.
So it shows them first: every file with its destination and every setting of each packed config file with its value, the ones under `sandbox` or closed to a machine file (`PROTECTED_OVERLAY_TABLES`, `PROTECTED_OVERLAY_LEAVES`) marked `[operator-only]`.
Then it asks for a yes; `--yes` answers ahead, and with no terminal and no `--yes` it refuses.
It refuses a pack or a home that changed after the listing, and while a run, exec or machine of the checkout is live.
Each file is installed as a new file from the bytes the listing hashed, never by a rename: a packed file that is a hard link to a workspace file leaves nothing in the home that the workspace can write.
A manifest that names state `pack` never carries (`worktrees/`, `locks/`, `pack-base.json`) is refused.
No run, resume, machine, exec or `mcp serve` starts beside a pack, and `pack` writes only while none of them is live in the checkout.
A `.agent6/pack.json` found when one of them ends is therefore not `agent6 pack`'s: agent6 moves it to `.agent6/pack.invalid/pack.json.invalid`, with the `config/`, `machines/`, `repo/` and `skills/` beside it, and warns against unpacking it.
An open web UI or TUI applies the same check when it reads sessions.
A taken name is left alone: the directory is then `pack.invalid.1`, `.2` and so on.
The end of a session, a machine or an exec looks in the checkout's own `.agent6/` only, so a pack in a subfolder is not set aside; `mcp serve` looks there after each command its `run_in_sandbox` tool runs.
A session journals the warning as `pack.quarantined`, which the terminal, the TUI, the web and an ACP editor show.
A merge sets aside a pack if it writes `pack.json` into the checkout.
The move follows no link: a link named `pack.json` or `repo` moves as a link, and a symlinked `.agent6` is reported and left alone; the start check and `unpack` refuse a pack behind a link.
It first gives `.agent6` and each area its owner's access again, so a `chmod` from a jailed command pins nothing in place.

One rule covers a session that has not reached its end: a pack beside a session of the checkout that is live, or that died without an end, was written by that session.
Every `agent6` command applies it as it starts, with the same move and warning, and then runs: the CLI, `agent6 web` and `agent6 tui` at launch, a run a hub starts, and a child in its clone.
A run's preflight applies it to the packs it looks for.

- A session is live while its `worker.pid` names a running process.
  A stop checks the execution id before writing `stop.request` in the session directory under the hidden state base.
  A `full` jail cannot write that file; a `partial` one can where the state base lies inside the workspace, `/tmp` or an extra write grant ([Masks and refusals](#masks-and-refusals)).
  If the worker record names no execution, the stop neither writes a request nor signals the worker.
  Before signalling, the fallback checks the worker record again and skips shared workers.
  It died without an end when that process is gone and its journal shows no `session.stop` for its last execution, as after a kill.
- A machine counts by its own `worker.pid`.
  A session in another checkout does not count.
  A session in a checkout above a nested directory can write there.
- `agent6 pack` refuses beside such a session and names it, so a pack made in this home is taken for a session's only where that session started later in a checkout above it.
- A pack synced in from another home beside such a session is set aside too.
  Let the live session end, or resume or remove the dead one, then sync the pack again.
- The start check's warning goes to the stderr of the command that started; a hub does not show the stderr of a run it starts.
- An open web UI or TUI checks the viewed checkout before reading sessions.
  It sets aside a session-written pack and shows the warning.
  Other packs stay in place.

A pack beside no such session stays where it is.
The start check refuses, quotes the origin and time as what the pack says, and names both remedies: plain `git` or the web Git page can check out a commit that holds a forged `pack.json`.
A run keeps `.agent6/` out of its own commits: every tree it writes leaves the directory out, whatever the ignore rules say.
When it starts it also adds the directory to the repository's exclude file (`.git/info/exclude`) unless git already ignores it, as `agent6 pack` does, and says so once.
Under `git.control = "model"` the model commits for itself, so a commit can still hold a pack.
Delete a pack you did not make.

The secrets copy is created through a `0600` descriptor in a `0700` directory.
A workspace sync can expose it to the sync service and the destination host; use only trusted destinations.
A devcontainer that maps the user to another uid can leave a synced secrets file foreign-owned, which the secrets loader refuses.
`agent6 unpack` creates a fresh `0600` secrets file owned by the importing user.
The [workspace transfer flow](usage.md#carry-your-state-with-the-workspace) explains import conflicts and startup refusals.

- Provider keys live in `$XDG_CONFIG_HOME/agent6/secrets.toml`, `0600` and owner-only (refused if group- or other-accessible, or foreign-owned; opened without following a link and judged by the descriptor it opened; rewritten only under its sibling lock), or come from `[providers.<name>].api_key_env` (env wins).
- An ACP editor can [sign out](acp.md#sign-out) the provider of the launch directory's default model without a confirmation prompt.
    - The request can remove that provider's saved credentials.
      It cannot read them, change settings or select another provider or endpoint.
    - For a matching bound grant, agent6 first tries a `POST` to the configured `revocation_endpoint` if set, or to the fixed ChatGPT revocation endpoint for a ChatGPT grant.
    - `agent6 acp` follows no redirect and executes nothing in the reply.
      Revocation can succeed even if the local rewrite fails.
- `config set --secret` and `config unset --secret` edit only `telemetry.headers.<name>` and [stdio MCP keys](mcp.md#sign-in-to-a-server) in `secrets.toml`, without printing values.
  **Command-line exposure:** a value passed to `config set --secret` can remain in shell history and the process list.
- Bound `StoredGrant` records may carry an `account_id`; records without it remain readable.
  Raw id tokens and plan labels are not stored.
- ChatGPT grants are bound to their fixed sign-in profile and provider transport settings like configured grants.
  Only the current grant format is accepted.
  `agent6 connect <name>` replaces an unusable entry after a successful sign-in.
  Logout sends no credentials for records outside the current format, rebound grants or contradictory-account grants and removes them locally only.
- For a custom endpoint, `connect` takes the issuer and sign-in URLs from the operator, with no suggested values.
- A configured issuer (`[providers.<name>].oauth`) names the only other hosts a sign-in dials: its endpoints are https, or plain http on a literal loopback address, carry no userinfo or fragment, and are never discovered; the stored grant is bound to those settings and to the entry's transport settings (`backend`, `base_url`, `deployment`, `auth_style`, `extra_query`, `extra_headers`).
    - the grant is sent only while its binding matches the entry's transport and issuer settings; a mismatch refuses before any request, naming `agent6 connect <name>`
    - a refresh or a second exchange runs under the secrets file's lock, follows no redirect, and scrubs the tokens it sent from any error
    - a 401 retries once per call, arming rotation only if the rejected bearer is still current
    - a 403 never rotates
    - `agent6 connect <name>` signs in only at those endpoints: the browser opens `authorization_endpoint`, the code returns on the configured loopback redirect (or is pasted, state-checked either way), tokens come from `token_endpoint`; `--logout` revokes at `revocation_endpoint` when set and removes the grant regardless
- An MCP server's sign-in is described in [MCP sign-in](#mcp-sign-in).
- `[providers.<name>].extra_headers` is the one header surface: a literal string rides every API request; a template table renders from a fixed fact vocabulary ([the list](config.md#request-headers)) for the request classes it names, and only a template addressed to `oauth` or `exchange` reaches a credential endpoint.
    - no fact carries a token, a path, a host, a user, an environment value or prompt text
    - the session's `conversations.json` stores opaque conversation ids, kept across a resume and new on a fork
    - including `conversation_id` or `request_id` in an extra header is opt-in; the ChatGPT backend sends a session call's conversation id as `session-id` and `prompt_cache_key` without an extra header template
    - [request-header restrictions](config.md#request-headers) apply at config load, and a rendered value is checked before it is sent
    - `provider.request` events carry an attempt's request id and class, never a header value
- Secrets are absent from transcripts, redacted in `config show`, and masked from the jail under `full` `sandbox.isolation` ([Sandbox](#2-sandbox)).
- `config show` and `config get` mask mapping values unless the config model marks the field display-safe (`skills.state`, `review.reviewers`); other mappings expose only their keys, including in JSON output.
- Child processes inherit no provider keys.
    - the command policy overrides inherited values for `HOME`, `PATH`, `TMPDIR` when set, the configured git identity and the `listed` network's proxy variables
    - unconfined paths (`sandbox.isolation = "none"`, git subprocesses, MCP servers, token commands) drop every configured `api_key_env` name
    - a command with no jail (`sandbox.isolation = "none"`, `agent6 exec` included) inherits agent6's environment minus those names, the `agent6 web` secret and git's repository-location variables (`GIT_DIR`, `GIT_WORK_TREE`, `GIT_INDEX_FILE`, `GIT_OBJECT_DIRECTORY`, `GIT_ALTERNATE_OBJECT_DIRECTORIES`, `GIT_COMMON_DIR`, `GIT_PREFIX`, `GIT_IMPLICIT_WORK_TREE`, `GIT_GRAFT_FILE`, `GIT_SHALLOW_FILE`, `GIT_NAMESPACE`), so a git hook that started agent6 cannot point the command's git at another repository; git's config variables (`GIT_CONFIG_COUNT`, `GIT_CONFIG_KEY_<n>`, `GIT_CONFIG_PARAMETERS`) stay
      Other credentials in the environment reach the command, including when `auto` resolves to `none`.
    - `[sandbox].pass_env` defaults to `[]` and has no effect under `none` or `container`.
      Under `partial` and `full`, commands receive each named variable set in agent6's environment, subject to the policy overrides above.
      A credential you pass is readable by the model.
      Passing a path grants no access to it.
    - at every isolation level config load refuses `[sandbox].pass_env`, `[mcp.servers.*].pass_env` or `[machine].pass_env` naming a provider's `api_key_env` or `AGENT6_WEB_SECRET`
    - `[mcp.servers.<name>.env]` in `secrets.toml` sets non-empty strings only for the configured stdio server of that name, not an editor server or an `mcp add` probe.
      A different command configured under the same name gets the same keys.
    - the execution roster takes an editor stdio server's `env` values literally, without looking up those names on the host
      Only that server's policy carries the values, including on restart.
      The roster refuses desktop addresses, empty names, `=` in names and NUL in either field.
      The jail sets `HOME`, `PATH`, `PYTHONDONTWRITEBYTECODE`, `UV_NO_SYNC` and any configured git identity.
- `agent6 connect` prompts locally (key input masked on a terminal) and writes config and secrets
    - before writing a template's `token_command`, it shows the command that runs on the host outside the sandbox and each host that receives the token
    - only `y` or `yes` approves the write; otherwise it writes nothing and exits 2
    - an existing `token_command` stays in place without a prompt
    - one read-only `GET` of the provider's `/models` endpoint (OpenRouter's auth-gated `/key`) confirms auth (status only; `--no-verify` skips it)
    - it executes nothing a remote returns
- in the terminal and web Add provider forms, check `token_command` before choosing Add: the form shows the command instead of asking separately
- `agent6 connect chatgpt` is a PKCE OAuth sign-in
    - a browser hits the authorize page of OpenAI's fixed OAuth authority; the code returns on `localhost:1455` (or is pasted), state-checked either way
    - token exchange and refreshes `POST` only to the authority's `/oauth/token`
    - the device flow posts JSON to `/api/accounts/deviceauth/usercode` and `/api/accounts/deviceauth/token`, then exchanges the returned code and verifier as a form with `/deviceauth/callback` as its redirect.
    - device requests refuse redirects, validate displayed codes as visible ASCII of at most 64 characters, and scrub both submitted codes from errors.
    - tokens live in `secrets.toml` under the same `0600` and executes-nothing rules
    - agent6 never sends a rating or feedback on a response and has no rating surface.
      The backend may use rated turns for training, and that choice is never made on the operator's behalf
- `agent6 connect claude` stores nothing: agent6 never reads or copies Claude Code's own login (`~/.claude/.credentials.json`, `~/.claude.json`)
    - no default mount or grant holds it.
      A jailed command reads it when the workspace or a path grant (`sandbox.extra_read_paths`, `sandbox.extra_write_paths`) is the home directory or a directory above it, and under `sandbox.isolation = "none"`
    - a `sandbox.hide_paths` entry hides it from commands under `full` `sandbox.isolation`
    - the child's environment carries no `ANTHROPIC_*` or `CLAUDE*` variable from the operator shell, so a shell API key cannot override the subscription login; `CLAUDE_CONFIG_DIR` is the one passthrough
    - `claude auth status --json` is parsed for `loggedIn` only; its body (email, org) is never printed or journaled
    - the binary's initialize handshake carries the account block.
      agent6 keeps the email in memory only, to replace it with `<operator-email>` in the model's returned text, and records none of it

### MCP sign-in

Only configured servers use the operator's sign-in or `token_env`.
An editor server gets only the credentials the editor supplies, even if a stored sign-in matches its name and URL.
A `401` from an editor server never starts sign-in or token refresh.

`agent6 connect mcp.<name>` signs in to a `url` MCP server that answers `401`, and `agent6 mcp add` runs the same sign-in when the server it adds answers `401`.
These two commands are the only place agent6 discovers a host: a run never signs in, never asks and never opens a browser, and skips a server whose sign-in is missing or refused, with the text `needs a sign-in: run agent6 connect mcp.<name>`.

- **What it dials, in order:**
    - one `initialize` without a token to the configured `url`, and the server's metadata on that `url`'s origin, both dialled as a run dials the server (`http_trust_env` applies)
    - after the operator answers `y` to `Continue? [y/N]`: the sign-in service's metadata, its registration endpoint (when agent6 registers itself) and its token endpoint
    - the operator's browser opens the authorization address; agent6 does not dial it
- **Proxy:** set `http_trust_env = true` if the server needs the environment's proxy.
- **The question:** above `Continue?` agent6 prints the server's `url`, the sign-in service the server names and the scopes asked.
  A declined or unanswered question sends the sign-in service nothing.
  It is asked when no sign-in with that service is stored for the server.
- **The guard** (`oauth_guard`) holds every address a remote names:
    - https, with no userinfo or fragment (`credential_url_refusal`); the authorization address passes the same check before it is printed or opened
    - printable ASCII only, so a printed address carries no terminal control and no bidi character
    - the host resolves once, every address must be public (`net_safety.resolve_public`, the check `fetch` uses), and agent6 dials the address it checked
    - no redirect is followed; an answer is identity-encoded, at most 1 MiB and within 30 s
    - dialled directly, never through a proxy from the environment
    - when the configured `url` is on this machine, a remote may name this machine too, over plain http: a server under development
- **The checks:** the metadata's `resource` must be on the `url`'s origin and equal to it or a parent path (the MCP SDKs' rule, looser than RFC 9728's "identical"); the service's metadata must name the issuer the server named and list PKCE `S256`; the callback must carry the `state` sent, and an `iss` equal to the issuer (required when the service promises it); `resource` rides on the authorization, the code exchange and every refresh.
- **Registration:** `mcp.servers.<name>.oauth_client_id` when set (agent6 asks for its secret with hidden input when the service offers no method `none`); else agent6's client metadata document when the service fetches one; else dynamic registration as a native public client.
  The client metadata document holds no secret.
- **HTTP sign-in tokens** (access, refresh, and a client secret) live in `secrets.toml` under `[mcp.servers.<name>]`, with the rules of provider keys: `0600`, owner-only, written under the file's lock, hidden from the `full` jail, out of `config show`, carried by `agent6 pack`.
  The record is bound to the server's `url` and `oauth_client_id`: a changed entry reads as no sign-in.
- **Where the token goes:** to the configured `url` only, in the `Authorization` header.
  A `url` server with `token_env`, or a plain `http://` `url` off this machine, gets no sign-in.
  A run refreshes the token at the stored token endpoint, through the guard, when it nears expiry and at most once per refused call.
  `agent6 check mcp` and `agent6 connect --status` list the tools as a run does, so they may refresh too; `agent6 mcp list` and `agent6 connect mcp.<name> --status` never refresh.
  The [MCP reply filter](#mcp-replies) covers the access token, the refresh token, the client secret and every token the connection sent.
- **Sign-out:** `--logout` and `agent6 mcp remove` revoke the refresh token, then the access token, when the service named a revocation endpoint, and delete the record either way.
  `mcp remove` signs out before it removes the entry, and keeps the entry when the record cannot be read or deleted.
- **Known limit:** a service that sends no `iss` leaves a mix-up of sign-in services to the operator, who reads the service at `Continue?` and in the browser's address bar.

### MCP replies

- In successful replies, agent6 replaces that server's credentials with `<REDACTED>`: stdio keys from `secrets.toml`, [sign-in secrets](#mcp-sign-in), `token_env`, editor header values, bearer headers and every token sent.
- Errors and skip notices also hide `pass_env` values, editor environment values and arguments (including values after `=`), and URL queries and their raw and decoded values.
- `config show` and `config get` mask an MCP URL with a query; server notices hide the query.
- Matches are literal, nonempty and longest first in strings, exact in a JSON number's original spelling.
- agent6 skips a tool with a credential in its name or input schema and never changes arguments.
- agent6 withholds the whole result if a JSON key contains a credential.
- Clipped stderr shows only complete lines, or no text if a private value spans lines.
- A server can encode a secret or return a `pass_env`, editor environment, query or argument value in a successful reply.
- Likewise, jailed command output can include `sandbox.pass_env` values.

### 9. State and locks

- A live run's child dispatches are recorded under its session dir (`dispatch/<group>.json`), written by the harness alone before any child launches and advanced at each boundary; a resume reads them to finish or diagnose an interrupted dispatch without launching a child again, reserving twice or merging twice; no UI writes them.

- An in-process `GraphCurator` owns the task graph ([the curator and its locks](architecture.md#the-curator-and-its-locks))
    - every mutation validates against a pydantic schema before writing
- Per-repo state lives at `$XDG_STATE_HOME/agent6/<repo-id>/`, outside the working directory jailed commands run in.
    - every directory under the base is created `0700` whatever the umask (`mkdir_for_real_user`, the one creator), keeping transcripts, memory and run history from other local users.
      A base an older release created at `755` keeps that mode
- The config write lock serializes read-modify-write cycles and enforces nothing
    - publishes are atomic: a torn config is impossible with or without it
    - it fails open (`O_NOFOLLOW` refuses a planted symlink; a stale root-owned lock is ignored): see [config write behavior](config.md#creating-and-inspecting)

### 10. Parallel children

`agent6 run --parallel`, a live run's `/parallel` steer directive and the model's `parallel` tool (see [architecture.md, Parallel runs](architecture.md#parallel-runs)) each dispatch children.

- Every work child is an ordinary run on its own clone, its own jail per `sandbox.isolation`, its own `run_commands` policy, started by the fixed bootstrap `python -P -E -m agent6.ui.cli.child_agent`
    - the task, pins, caps, away mode and lineage travel in a launch file under the origin's state dir (`<state>/launch/<group>/child-<n>.json`, `0600` in a `0700` dir, the config snapshot beside it); nothing model-written reaches the host argv
    - its selector picks only what a [role](config.md#modelsrole) holds: a route, an effort, a temperature and seven harness keys; a role cannot hold a sandbox, network, approval, git, budget, provider or MCP key
    - the bootstrap reads the file `AGENT6_LAUNCH` names through `O_NOFOLLOW` and refuses a symlink, a foreign owner, a mode others can read or a dir others can write; `-P` keeps the clone off `sys.path` and `-E` ignores `PYTHONPATH`, so a planted `agent6/` or `sitecustomize.py` never imports (`tests/security/test_child_launch_boundary.py`)
    - a detached child has no terminal: its `run_commands = "ask"` prompt is asked on its parent, whose operator answers it; with no parent watching, the launch file's away mode parks it (`wait`) or answers it empty (`deny`), never approves it
    - Linux ties a child to its parent's watch thread with PDEATHSIG (SIGUSR1), distinct from a direct stop (SIGTERM)
    - the watch keeps the spawned pid while waiting for the start report; a stop, an exhausted budget or a reviewer's deadline can end that wait
    - the watch relays only preflight prompts appended since launch by the matching live worker; it checks the prompt and worker again before writing an answer
    - cancelling a relayed preflight prompt gives the child no approval and leaves the watch free to stop it
    - on a stop before the start report, or if a running child ignores its stop request, the watch sends TERM to the child's process group, escalates to KILL after the grace and reaps it
    - if a startup callback raises, the launcher stops and reaps the child before checking its journal
    - a different worker can take the session writer lock during launch
    - if only that worker reports a start, the launcher keeps the files without attributing its model calls to the child
    - for a child that never starts, the launcher removes files and directories it created through open directory descriptors
    - leading `..` components of a relative `git.worktree.base_dir` select ancestors of the working directory before the launcher chooses a root
    - for the worktree and state directories, the launcher follows operator links only until it reaches the checkout root, host `/tmp` or a write grant of the run or a jailed MCP server
    - a session whose checkout lies in another checkout's worktrees, such as a child's review panel, also stops at that outer checkout, and refuses to dispatch when its checkout resolves out of it
    - it opens that root, or the resolved base outside those roots, and refuses `..` and links at every level below it, including the repo id, group and clone
    - the operator must not expose another writable name for these paths through a mount alias
    - a sibling can rename a group in a [shared container](#container-transport-boundary) or under `partial` when the worktree base lies under host `/tmp` or a write grant
    - a base inside the repository exposes the group to the parent's own commands at every isolation level
    - both clone backends run on the host and use its procfs on Linux to reach the reserved directory
    - the checkout, fetch, branch and `read-tree` steps after the clone reach it the same way
    - under the `git` backend, where a `.git` access record covers the clone, those steps run in the recorded checkout's jail by the checked name: that jail cannot enter the launcher's procfs, and a link there reaches only what the jail can write
    - `mkdir` returns no descriptor, so the launcher checks that a new checkout or state directory is empty on open but can accept an empty replacement
    - for a child that never starts, cleanup descends from the open checkout or state directory, not from a replacement at its path
    - after an import, the dispatcher reads the child's memory from the state directory in the private launch receipt, even if the clone's `.git` moved
    - the launch must match the group, child number, session, worktree path and record store
    - without a matching receipt, the dispatcher skips the memory merge and keeps the clone and state
    - cleanup opens existing directories from the same roots as launch and checks the open checkout and its `.git` against the receipt's device and inode pairs
    - if `.git` was renamed within the checkout, cleanup restores the recorded directory before checking work, so Git cannot mistake the enclosing repository for the child
    - the work checks use the open checkout through procfs on Linux, except that Git in a recorded checkout's jail uses the checked name
    - the sender of each tree fetch still runs by the checked name under the child's isolation floor
    - a live descendant, a stopped child awaiting continuation, a queued continuation or a failed work or identity check keeps the checkout and its state
    - cleanup descends through the open checkout, the state directory named by the receipt and the corresponding jail home, even if a command moves an ancestor during removal
    - cleanup unlinks the child's config and launch file relative to the open private group
    - cleanup then removes the emptied group and its launch directory, never the shared repo directories above them
    - while a sibling is still starting, cleanup leaves both; the dispatch removes them, if empty, once its last sibling has started or failed to start
    - `sessions prune` looks for child and machine groups under the same worktree base, by the repo id and by the id of each session worktree, without creating any
    - the sweep skips a base or repo directory it cannot open and reports the first refusal
    - it opens each group, its clones and their `.git` directories relative to open parents, refusing links below the launch anchor
    - an unreadable clone or an unexpected sibling keeps the whole group
    - each child needs its exact session directory and a matching private launch receipt, even when the clone has a reachable branch
    - the sweep checks the open checkout and `.git` identities and the clone's state path against the receipt, without restoring a missing `.git`
    - only the repo id in that receipt selects the child's jail home
    - a machine state needs its machine's chain ref instead of a receipt, and its open checkout identifies its jail home
    - the sweep checks for live workers and pending or stopped children before and after checking the group's work
    - it checks the open names before each Git operation and each removal, then counts the group as swept only if it removes the empty directory
    - these checks do not lock `.git` against changes inside a Git operation
    - after all launches settle, the dispatcher tries to remove the empty groups it created, leaving shared repo directories in place
    - a fresh continuation moves the earlier clone between open directories, so a link in place of the group cannot redirect the move
    - if a writer swaps the last name after the check, `rmdir` can remove an empty replacement, `rename` can move a replacement and `unlink` can remove a replacement file in the private group
    - none of these operations follows a link at that name
    - the launcher checks the checkout name before each Git step and against the worker receipt, so a replacement fails the launch before the worker starts
    - a reviewer also enforces its deadline inside its own process
    - a work child runs while its parent takes turns and ends with the parent's execution at the latest: the execution's end stops it and charges what it used; a child's commits merge automatically only when its first execution ended by itself and its parent, or its parent's resume, merges its task, and a stopped child's commits stay on its branch
- A child whose launch file carries a conversation contract is a `reviewer` session: the same bootstrap and jail over its own clone of the reviewed snapshot, with the tool surface cut at both boundaries
    - a task's judges (`harness.parallel.judges`) are such reviewers: each ranks the task's attempts in a clone cut at the attempts' base, under the same contract surface, and its verdict is an order the harness checks names every attempt once; the winner is still a verified attempt or none
    - config validation checks judge counts without expanding them; scheduling checks the same [roster limit](config.md#harnessparallel) before starting the judges
    - `agent6 sessions compare` starts the same reviewers itself, filed under an id it mints (`compare-<hex>`); with no run to relay to, a judge's `"ask"` prompt is answered empty, never approved
    - the contract lists the tools the parent hands down: the ones the parent's model is offered, within the reading tools, `run_command` with `read_background` and `stop_background`, `run_verify_command`, `fetch`, `read_session` and `use_skill`; the tool list offers exactly those, and the dispatcher refuses every other name that slips past the list (an edit, the task list, `parallel`, an MCP tool); no MCP server starts
    - a reviewer's command runs under the child's own `run_commands` policy, jail and `sandbox.network`, as a work child's does: `"deny"` on the parent withholds the command tools from the reviewer's list and from its dispatcher, and an `"ask"` prompt is asked on the parent; `git.worktree.setup_command` runs first only where the reviewer may run commands
    - a command can change the reviewer's clone, which is removed with the child; the parent imports the reviewer's record but merges no commits from the clone into its chain
    - the loop tells the reviewer its reply count on every turn and ends the session at the contract's turn limit without executing that response's tool calls; a background command dies with the session
- A child's model and its operator work entry points (`parallel`, `/parallel`, `--parallel`) cannot dispatch work, even with `harness.parallel.tool = true`.
    - a worker child retains its configured harness-panel authority, independent of `harness.parallel.tool`; the internal record-only dispatch seam uses the same executor, never a tool-supplied purpose or authority argument
    - authority comes from the private launch's session id, checkout and conversation contract, checked against the execution; `AGENT6_CHILD` without a matching worker launch grants no panel authority, including in unrelated machine states
    - a reviewer has neither work nor panel authority, so the allowed structure ends at that leaf
    - panel costs sub-reserve the owning worker's remaining allowance; a reviewer's deadline is the earlier of its batch's 30 minutes and its ancestor's deadline
- Import retains descendant session directories, dispatch records, objects, lineage and hidden target refs before worker-clone cleanup; stop follows live links across state directories and session buckets, including through a dead worker.
    - ancestor settlement keeps the allowance held until cumulative `budget.update` rows confirm every panel child's charge through `settled_children`; importing descendant records does not charge that inclusive spend again
    - child evidence binds only the child's retained review target, never the top-level checkout after a merge or later edit
- By default, a top-level run's model can start and steer children without an operator directive.
    - The tool list and the dispatcher both require run mode, a top-level session, a child dispatcher and `harness.parallel.tool = true` for `parallel` and `steer_child`.
    - `harness.parallel.tool = false` withholds both tools without disabling `run --parallel`, the `/parallel` steer or the review panel.
    - The parent can select a different configured provider and name the child's model.
      [`sandbox.network`](#5-network) does not restrict the task or code the child sends to that provider.
    - A work child can edit its clone under the parent's config.
      It shares the parent's remaining budget without a separate turn cap or deadline.
      `harness.parallel.max_children` limits concurrent children per run.
      agent6 merges finished commits only under `git.control = "agent6"`.
    - `read_background` and `stop_background` reach only children named in the run's own dispatch records.
      A session without `run_command` keeps these tools if it can start a child or already has children.
      It can stop only its children.
    - `merge_child` accepts only stopped or continued work from the parent's own dispatch records, never a supplied git ref; it is offered only under `git.control = "agent6"`, records the request before answering, and merges at a clean turn boundary with the ordinary chain merge; model-owned git never runs this merge
    - `steer_child` requires a child in the run's dispatch records.
      The child must be running or have unmerged work.
      If the child takes another turn, it reads one notice marked as its parent's and journals it as `steer.parent`.
      The text never acts as a stop (`abort`), a steer verb (`exit`, `/undo`, `detach`), a directive (`/parallel`, `/pin`, `/review`, a skill) or an answer to a question.
    - `answer_child` requires `harness.parallel.parent_answers = true` (default `false`) beside the conditions of `parallel`, a child in the run's dispatch records that has not ended, and one of its pending `ask_user` questions.
      It writes only that question's answer file, outside every jail and by hard link, so the first answer stands, the operator's included.
      The harness marks the answer as the parent's.
      It never answers an approval, or a question agent6 itself asked.
    - only the parent can continue an unmerged child, under its remaining allowance and approval policy
    - the private launch binds the child, parent and group to the kept or restored clone, its git directory and its state
    - a child clone must have its own Git common directory; a `commondir` pointer is refused without following it
    - the parent hands down the ids, task titles and end states of the child's siblings, and to a continued child the commit it holds for that child; `read_session` accepts exact origin ids unless `harness.memory = "off"` restricts the reader to its own family, and memory stays in the clone
    - a continuation charges only the usage beyond its recorded baseline
    - the parent's model cannot end the run over a child: `finish_session` is refused until every task has completed and every requested merge has been reported
- A child's config carries key references, never secret values
    - the parent writes each child's config snapshot beside its launch file (the resolved `Config`: provider `base_url`, `api_key_env` names, the git identity the parent commits as)
    - the child uses its snapshot from the first Git check through execution
    - the child reads the same `secrets.toml` or provider env var as any other run
- Child clones and fetches go through `vcs/git/worktree_ops.py` and merges through `vcs/git/merge_ops.py`.
  Both modules use the same private runner under `git.backend = "git"`.
  Child spawning goes through `ui/spawn.py` (see the [subprocess allowlist](#12-host-side-subprocess-allowlist)).
    - the clone's side of a child's import runs under the child's jail ([Git](#7-git))
- A child starts from committed state only
    - a dispatch cuts children at the run's chain tip after chain-committing changes, and a merge first chain-commits the parent's own changes
    - `run --parallel` settles uncommitted tracked changes first, as every run does (`git.dirty_tree`)

### 11. State machines

`machine run` is a supervisor that makes no model calls.
Each `tool` state is jailed with a network of its own, so one state's `network` is set independently ([Network](#5-network)).
A machine can keep agents on the provider API while one reviewed, fixed-argv `tool` reaches the network.

**An overlay never widens the sandbox**

- The machine's `[config]` and each state's `config` may set `sandbox` keys, each bounded by your own layers alone ([the rule per key](state-machines.md#machine-config-overlay-config))
    - the ceiling is read from one load of your layers (defaults, global, repo, preset, `--config FILE`), never from a config the machine file has merged into
    - a path grant is at or below one of yours, compared by real path, so a symlink out of your tree is refused
    - a state's grants are judged against the workspace, the union of the machine's and states' resolved write grants, and host `/tmp` if any runs off `full` `sandbox.isolation`, not the operator ceiling.
      A grant below such a region refuses `machine check` and machine start, since a state writing the region can point it anywhere; the region itself may be granted.
      A grant through a link you can change refuses them too ([Grants and precedence](#grants-and-precedence)).
    - a wider value refuses at `machine check` and at machine start, naming the state and the key
    - the other operator-only tables and leaves are rejected at load ([the list](state-machines.md#machine-config-overlay-config))
- One resolved config per state feeds both enforcement sites: a `tool` state's jail, and an `agent` state's subprocess (its in-process file tools and its jailed commands)
    - every startup check a plain run makes (the `hide_paths` check under `partial` `sandbox.isolation`, network support) runs per state and names the state
    - a state the supervisor resolved no config for runs nothing
- A `--config FILE` inside the workspace is read-only in every jail, like the bundle: a state cannot raise its own ceiling
- A grant bounds what a state touches directly: a granted state can copy what it reads to the blackboard, the data dir, the jail's `HOME` or a commit, where a later state reads it
- A `tool` only declares `pass_env`; whether a variable is passed is your `[machine].pass_env`
    - its setup command gets none of them: setup runs the tree's code at the chain tip, which a run state can edit, so a passed secret would reach model-written code

**Bundle confinement**

- An [installed machine](state-machines.md#installed-machines) is operator config, as an installed skill is: you choose the source, `machine install` runs nothing from it, checks the copy and prints what the machine can do
    - its folder is outside every workspace and every default grant, so under `full` and `partial` `sandbox.isolation` no jailed command can change it
    - a `sandbox.extra_write_paths` entry (the run's, or a jailed MCP server's) over the installed machines folder or inside it, or a workspace inside it, lets commands rewrite an installed machine: every jailed run, resume, machine and exec starts with a warning that says so, and `agent6 check sandbox` shows it; a workspace that holds the folder refuses the start ([Sandbox](#2-sandbox))
    - as with [skills](#skills), install leaves `.git` out of the copy and stores the source URL without its password
    - inside the bounds of any machine its commands run with no approval, and under `none` nothing holds
- `machine create` drafts in a separate workspace under your `sandbox.run_commands` and `sandbox.hosts` settings
- By default, `fetch` requests need approval, and commands do where `sandbox.run_commands` asks; `run_commands = "deny"` withholds command tools without changing `sandbox.hosts`
- Scripts live in a reviewed `scripts/` beside the `.asm.toml`
    - `machine check` verifies `scripts/` resolves to a folder inside the bundle, and every entry and static reference resolves inside `scripts/` (escaping symlinks rejected)
- Scripts are committed, or installed by the operator; never fetched or generated at run time
    - the `.asm.toml` and `scripts/` are read-only in every jail during a run
    - for a bundle outside the workspace, a `tool` state's jail holds its `scripts/` alone, and an `agent` state's jail none of it
    - machine start refuses such a bundle when its `scripts/` overlaps a place a state of the machine can write (a `sandbox.extra_write_paths` entry, host `/tmp` below `full` `sandbox.isolation`, the jail's persistent HOME, or the instance's `data/`), since a later `tool` state would run what an earlier state wrote
    - the `scripts/` grant goes through the `sandbox.hide_paths` check every grant gets: inside a listed entry it refuses the start, naming both
    - a `sandbox.hide_paths` entry in the instance's own `data/` refuses the start: a `tool` state's jail gets that folder whole
- `machine check`, `machine test` and `machine create` run ruff, pyrefly and the mock tests through `run_in_jail` with no network
    - only `full` `sandbox.isolation` cuts a child off the network: under `partial` and `none` none of the three runs, and the command says so
    - ruff sees its own binary, the scripts and the one ruff config that governs them; the scripts are writable only while `machine create` applies ruff's safe fixes to its own draft
    - pyrefly sees its own binary and the directory that holds the machine file, read-only; it asks the jail's `python3` for its version and package paths
    - a mock test runs in a private copy of the bundle
    - the jail mounts none of your grants and no tool directory, and `uvx` fetches neither checker
- Front-ends render `machine.notify` as an overlay, and `attach` / TUI call `notify-send` with fixed argv for a machine's notify and for a session that waits or ends, so a model message is inert data.
    - the body is escaped (`html.escape`), since a notification server reads markup there
- The out-of-band hook `[notify].on_event` runs an operator argv on the host with the minimal `hook_env` env plus `AGENT6_NOTIFY_*` and `AGENT6_MACHINE_*`.

### Container discovery boundary

`sandbox/container.py::discover` is an internal, read-only discovery boundary.
The separate `prepare` entry point opens the [container transport](#container-transport-boundary); `sandbox.isolation = "container"` activates both.
Its host runtime CLI has the operator's authority, including daemon socket access and any privilege wrapper the operator supplies.
Discovery never adds `sudo -n`; a refused socket query names `container.runtime` and the docker group rather than retrying with more privilege.
The operator must trust the runtime executable, its context and its configuration; a remote daemon's mount paths do not prove a shared host tree.

Only `ps` and `inspect` run, with fixed flags, a workspace label value and validated full hexadecimal container IDs.
No model-chosen runtime flag enters this path.
Each query has a 10-second deadline and a 1 MiB combined stdout/stderr cap; a failed query refuses instead of returning no matches.
Discovery considers at most two runtime executables and two host-root spellings, and queries stopped labels only after no running match.
The subprocess has no shell or stdin, starts outside the checkout, and inherits a curated host environment with runtime connection/context settings but without registered provider keys.
Timeout or output overflow kills the owned client process group and waits at most one more second for its exit; this does not claim control over daemon-side work or privileged descendants that the host user cannot signal.

Inspect JSON and the `devcontainer.metadata` label are untrusted pydantic inputs, not executable configuration.
Validation errors omit their input values, including in exception chains.
The selected user becomes one runtime argument; metadata environment values remain unexpanded and are not applied to a process.
All other metadata fields, including lifecycle commands, are ignored.
Repository definition files are checked only for existence, never read or parsed.
A nonempty manual exec prefix is returned byte-for-byte without invoking it or discovery, and confers no identity, mapping proof or stop authority.
There is no launcher transfer, model-command execution, mount creation, container start or container stop in discovery.

### Container transport boundary

Under `container`, what runs for the model runs inside the container, what agent6 cannot start there refuses and names the ways out, and agent6's own git, with its copy out of a child's clone, stays on the host.

**Host jail bypass is deliberate.** `sandbox.isolation = "container"` runs every command inside the selected container, where `container.prepare` launches the existing Rust `none` branch, not the host jail; the operator chooses it by name, and the start block says so.
The runtime and container configuration are the command boundary: agent6 adds no namespaces, Landlock rules, seccomp filters, mounts or `/dev` nodes there.
The launcher still enforces per-command memory limits, owns job handles, captures output and cleans up its descendants.
It neither starts nor stops the container, and attaching grants no ownership.
The application must resolve or refuse configured restrictions before composing this internal transport.

**Container access includes its host exposures.** Commands can reach writable host mounts, runtime sockets and credentials exposed by the container or its environment.
Sharing the container also shares its network and HOME.
Every session's worktree lies under `container.worktree_base_dir` inside the mounted workspace, so one session's commands reach the worktrees of the others.
A mount inventory is an observation, not confinement or a complete credential scan.
The host file tools and session records remain outside this transport.
A same-user process or container administrator can tamper with the environment; protocol identity detects accidental replacement, not a hostile runtime.

**Observed failure behaviour** (`tests/sandbox/test_container_transport.py`, `test_container_runtime.py`).
A lost runtime client, a lost agent process or a closed channel ends the launcher and every job it owns; the record reads unknown, never settled.
A command that cannot reach its container says whether the dev container still runs, and every later command names the first failure.
A stop reaches a foreground command within a few polls; a backgrounded command and a `setsid` escapee end with their job's subreaper, and a sibling session or an unrelated container process lives on.
Output past the retained cap comes back cut with the session alive.
A container replaced under a lease is attached, never owned.

**Installation trusts the selected binary and target utilities.** The selected `AGENT6_JAIL_BIN` or bundled launcher must be a static Linux ELF for the container's `uname -m`, x86-64 or aarch64, without an interpreter or shared-library dependencies.
No runtime download, build, cross-architecture fallback or host execution fallback occurs.
The fixed `/bin/sh` bootstrap requires `uname`, `mktemp`, `head -c` and `chmod`; absent utilities refuse by name.
Only the byte count and architecture are bootstrap arguments, never model argv or interpolated operator paths.
The host sends policy bytes only after the bootstrap acknowledges installation; buffered utility reads cannot consume them.
The selected user creates a fresh private directory under target `/tmp`; exclusive creation refuses an existing launcher or symlink.
The bootstrap uses umask `077` for installation, then restores the target's original mask before executing the launcher and its commands.
Rust opens the installation directory without following symlinks, checks its owner and mode, and compares the installed inode with `/proc/self/exe` before unlinking it.
An installation interrupted before readiness may retain its directory or partial executable; shutdown removes only an empty installation directory, never a tree of command-created files.

**Start and stop commands are the operator's, run on the host.** A container start or stop command runs as the operator with fixed argv, no shell, a 120-second bound and bounded output; agent6 never derives one, adds sudo or runs a repository's lifecycle definition.
The host-side lease records what discovery observed before and after a start; only a run whose start made one container appear may stop it, and only after every attached run released.
A container that ran before the run, an opaque exec prefix, an ambiguous result or a replacement container is attached, never owned.

**Preparation proves shared mapping, not workspace permissions.** Independent random nonces cross the mapping in both directions under the selected user.
The probe directory permits writes across differing UIDs; success does not establish write permission elsewhere in the workspace.
The host creates and opens the probe under a host-owned staging directory with 0700 access permissions before publishing it in the workspace.
Inherited setgid is allowed because it grants no group access.
The host never changes the staging directory's permissions or deletes its existing entries, even if that directory was substituted before opening.
Retained no-follow descriptors anchor nonce reads, writes and cleanup; symlinks and non-regular nonce files refuse.
On Linux, the host checks the target nonce with `O_PATH | O_NOFOLLOW` before any I/O open, so substituted devices cannot run open handlers on the host.
It then reopens the verified regular inode through `/proc/self/fd`, not the mutable pathname.
On macOS, which has no `O_PATH`, the host checks the nonce's path, then opens it nonblocking and requires the same regular file: a device node that the container swaps in between the two can be opened once.
The host resolves the workspace path once, then walks it without following symlinks; the walk needs search permission on ancestors with `O_PATH`, and read permission too without it.
Probe files contain no secrets and are readable across differing UIDs.
Read-only or mismatched mappings refuse before commands; successful proof is not protection against later remounts or tampering.
The target's inherited HOME and PATH remain target values, and TMPDIR is short and target-local.
Bootstrap scratch state does not overwrite inherited target variables.
`${containerEnv:NAME}` substitutions read only the observed target environment; host and unsupported substitutions refuse by name.
Substituted target values remain literal data.
Non-UTF-8 environment names or values refuse with an error that discloses neither.
Probe validation errors omit environment values from their tracebacks.

The raw JSON channel uses no tty and drains runtime stderr with bounded retention.
Protocol version, request ID and launcher-instance checks bind every response to its prepared session.
A dead runtime client or restarted container loses unconfirmed outcomes; no container file or replacement launcher can settle an old job handle.
The [supervisor](architecture.md#jail-job-ownership) owns command completion; client exit alone proves neither completion nor cleanup.

### 12. Host-side subprocess allowlist

Every child process whose argv depends on model output runs through `run_in_jail`, `spawn_in_jail` or the prepared `JailSession` supervisor channel ([Sandbox](#2-sandbox)).
These are the reviewed command boundary, not exemptions for transport-specific subprocesses.
Two data arguments are the exceptions:

- `notify-send` has no stdin mode, so a machine `notify` message is one data argument after `--`.
- `claude --model` takes the model id the run's model writes in a `parallel` spec, which the `claude_code` provider refuses unless it starts with a letter, holds only letters, digits, `.`, `-` and `_`, and is at most 42 characters long.

A fixed set of modules also shells out directly with `subprocess.run` / `Popen`, each with fixed argv.
`tests/security/test_subprocess_allowlist.py` pins the file list; audit with `rg 'subprocess\.|os\.(system|exec|posix_spawn)' src/agent6/`.

<details markdown="1">
<summary>Allowed host-side subprocesses by module</summary>

- `vcs/git/policy.py`: starts agent6's own git operations ([Git](#7-git)) with shared hardening flags and hook/driver policy, on the host or, at or under a checkout with a `.git` access record, in that checkout's jail through `sandbox/jail_spawn.py`.
  On the host, git starts in a session of its own, so neither git nor ssh can ask a question on the operator's terminal:
    - the runner's commands (`vcs/git/command.py`)
    - the checkpoint commit (`chain_commit` in `vcs/git/merge_ops.py`), whose message holds model text and reaches `git commit-tree` on stdin (`-F -`), never in argv
    - the runner's fixed `/bin/sh` scripts on a repository's own files (`file_command` in `vcs/git/command.py`): the index copy, a start's copy of each object file that has another hard link, the removal of `.git/index.lock` after it kills git, the `.git/info/exclude` edit, the `.git/shallow` read and the copy of fetched packs
    - the fixed git queries that enumerate repo content drivers and `core.worktree`, and find the checkout a call names
    - signed-in Files content searches (`vcs/git/grep.py`), with the same hardened argv and environment.
      `git grep` reads the operator's pattern after `-e` without text conversion.
      The reader kills git at its deadline or when its results are cut.
    - `git --version`, which reads no repository
- `vcs/gitoxide/helper.py`: the agent6-gitoxide helper under `git.backend = "gitoxide"`, with no argument, an empty environment and `/` as its working directory.
  Paths and names travel in the JSON request on stdin, never in argv.
- `sandbox/detect.py`: probes the host's sandboxing capabilities.
- `sandbox/container.py`: bounded `ps`/`inspect` discovery and the fixed installation bootstrap through operator-owned prefixes ([Container transport boundary](#container-transport-boundary)).
  Model argv travels only through the prepared `JailSession` channel, never through a host subprocess argv.
- `sandbox/jail.py`: the jail launcher, and the plain spawn under `sandbox.isolation = "none"`.
  An MCP server spawns through the same launcher and `JailPolicy` a jailed command gets (`spawn_in_jail`); one the operator opted out takes the `none` `sandbox.isolation` level.
  The sending side of an import, of a clone by transfer and of a fetch from a recorded repository spawns through it too (`vcs/git/upload_pack.py`, which git starts as `python -P -E -m`).
- `sandbox/jail_network.py`: starts the [session network holder](architecture.md#session-network-holder) with `agent6-jail --hold-netns` and an empty environment.
  For the listed-hosts proxy it adds `--listen 3128 --send-fd N`, where `N` is the holder's end of a socket pair.
- `sandbox/jail_session.py`: the serving launcher transport at every local isolation level; `sandbox/jail_jobs.py` persists its responses without spawning command processes.
- `sandbox/jail_protocol.py`: process type annotations match the audit; a separate pin forbids process-spawning references outside annotations and calls even inside annotations.
- `providers/token_command.py`: the `[providers.*].token_command` that mints a provider bearer.
- `providers/claude_code.py` and `providers/claude_code_session.py`: the `backend = "claude_code"` provider and its session lifecycle helpers run the Claude Code binary the operator connected with fixed argv (configured binary and model, literal flags, the path of a 0600 system-prompt file in a private empty directory), plus the `--model` exception above.
  A role or child selector chooses a fixed `--effort` argument from `low`, `medium`, `high`, `xhigh` and `max`.
  `auto` omits the flag and `off` refuses the call.
  Prompts, tool results, and notices travel on stdin, so model- or repo-derived text never becomes an argv element.
  Curated environment, `--tools ""`, `--allowedTools mcp__agent6`, `--setting-sources ""`, `--strict-mcp-config`, `--disable-slash-commands`, `--no-session-persistence`; CLAUDE.md, auto-memory, and auto-compaction off by environment; `system/init` is audited so a tool agent6 did not offer or an API-key source refuses the run.
  Unjailed: it needs the operator's login under `$HOME` and its own egress, at the agent process's trust tier.
  Above 50,000 bytes the loop keeps both ends of the [tool output](usage.md#compaction) and saves the full text.
  Claude Code's persistence threshold is the same size: agent6 refuses a result over it.
  `claude auth status --json` runs the same way for the sign-in preflight.
- `sessions/process.py`: `ps -p <pid> -o lstart=` and `ps -p <pid> -o stat=` on hosts without `/proc` (macOS), for process start-time identity and zombie checks, over a pid agent6 recorded.
- `tools/session_search.py`: `rg` for a `read_session` query with `regex`: fixed argv, the model's pattern on a pipe, killed at 10 s.
- `ui/btw.py`: spawns `agent6 ask` detached for `/btw` (every composer).
  Argv is the agent6 exe plus the question the operator typed, with `--` before it.
- `ui/spawn.py`: the shared front-end spawn helper.
  Spawns the agent6 CLI detached for run and machine launches (`machine create` and `machine run`) and the fixed child bootstrap (`spawn_child`, which keeps the child's pid), and captures `sessions prune` / `remove` / `review` and `config set` / `unset`.
  Each command runs in a new session with stdin from `/dev/null`, so it has no controlling terminal and cannot ask a question on the front-end's terminal.
- `ui/notify.py`: `notify-send` with fixed argv (exe, `--`, two positional data args, no shell) for the device-present notices: a machine's notify, a session that waits or ends.
- `ui/cli/` helpers:
    - `connect_oauth.py`: the platform's URL opener (`xdg-open`, `open`) for a sign-in URL built from the operator's configuration, or from an MCP sign-in service's metadata after the guard's check ([MCP sign-in](#mcp-sign-in)), with the curated environment; never `$BROWSER`'s command template
    - `plan_watch.py`: `$EDITOR` for plan editing
    - `sessions_cmds.py`: `git diff` for the `sessions diff` view, with argv from the run manifest the CLI wrote outside the jail.
      For a checkout with a `.git` access record, git runs in the checkout's jail and the operator's pager (`GIT_PAGER`, `PAGER`, else `less`) on the host
    - `history_cmds.py`: `rg` for history search
    - `live.py`: the fixed-argv `python -m agent6.ui.tui` co-process behind `run --tui`, given the run's `--config` files
    - `system_cmds.py`: `cp` / `rm` / `apparmor_parser` via sudo with fixed argv for `agent6 system apparmor`
    - `completions_cmd.py`: runs nothing itself; its one `subprocess.run` is text inside the xonsh completer script it emits, which the operator's xonsh runs at tab time to ask `agent6` for candidates
- `app/notify_hook.py`: the operator notify hook (`run_notify_hook`): `[notify].on_event` at a session's end and, from `machine run`, on a machine's notify and end (built by `app/machine/host_preflight.build_machine_notify_hook`).
  Argv from config, env from `hook_env` (a minimal base plus `AGENT6_NOTIFY_*` and `AGENT6_SESSION_*` or `AGENT6_MACHINE_*`, never the provider keys in the operator environment).
- `app/machine/agent.py`: spawns each agent state as a fixed-argv `python -m agent6.ui.cli.machine_agent` subprocess whose request travels in a temp file.
- `ui/tui/clipboard.py`: `tmux load-buffer -w -` with fixed argv and the copied transcript text on stdin.
- `ui/tui/conversation.py`: the operator's `$PAGER`, argv from the environment, transcript text on stdin.

</details>

agent6 looks for the programs it starts by name on its own PATH without the entries inside a run's workspace, where a jailed command could write a file named `git` (`host_path.py`); `rg` comes from the wheel when the wheel bundles one.
`agent6 check sandbox` lists each of these programs with the path it found, or `not found`, and the git an import starts in the jail when it is another one.

- At its start, and when a front-end takes a workspace, agent6 drops from its process environment each PATH entry whose path passes through the checkout: an entry inside it, a link into it, a link inside it that points out.
- An empty or relative entry counts from the directory agent6 started in.
- agent6 searches what is left for its own programs (the pager, the editor, `tmux`, a token command, host git).
- Outside a container, the model's commands and `agent6 exec` search the `PATH` agent6 started with, then the standard bin folders missing from it, then the wheel's `rg` folder.
  A checkout entry such as `.venv/bin` can choose the program a command runs by name.
  The search path grants no file access.
- agent6's jailed git and jailed MCP servers search only the fixed list of bin folders, then the wheel's `rg` folder.
- After two consecutive sandbox exec failures for the same command name, the harness also checks dropped entries for an executable without running it or restoring PATH.
- A run's start and `agent6 check sandbox` name the dropped entries.
- **Not covered:** a PATH entry in another place a jailed command can write (`/tmp` under `partial` `sandbox.isolation`, a write grant, another checkout a run worked in), the workspace under a second name (a bind mount, another letter case on a case-insensitive disk), and the operator's own shell, which still searches every entry.

## Skills

- A skill is operator-installed config: install only from trusted sources
    - `skills install <url>` is an operator-initiated CLI fetch; what it installs enters the system prompt and tool results verbatim
    - an install copies the skill's folder without any `.git`, whose config holds the remote's address
    - the install record (`.origin/<name>.toml` beside the skill's folder) stores a URL without its password, and an http(s) URL without its user, as every line that names the source prints it, a refusal included: a credential typed into the address serves that one fetch
    - a password typed into the URL, and the user of an http(s) URL, serve that fetch and are not stored: `skills update` of such a source reads git's credential helper, or `skills install --force` takes the URL again
    - a token in the address's query (`?token=…`) is part of the address: the record and those lines keep it
- Nothing in a skill runs at install or load
    - its scripts run only through the jailed command path, subject to `run_commands`
    - its frontmatter is read by PyYAML's pure-Python parser into text, lists and maps: a tag such as `!!python/object` constructs nothing
    - discovery skips a skill with a warning that names the line, and `skills install` refuses it, when its frontmatter block:
        - is over 16,384 characters, is not YAML, or is not a map of keys
        - repeats a key, or holds an anchor, an alias or a second document
        - nests lists and maps more than 8 levels deep
        - gives `name` or `description` a list, a map, or a control character other than a line feed or a tab
- `use_skill` is read-only and path-contained: the skill's own dir through a component-walked descriptor (any symlink hop or `..` inside it refused)
    - a file or folder inside the skill whose name starts with a dot is refused: a `.git`, an `.env`
    - a skill directory or `SKILL.md` that is itself a link is followed, and a read that lands under `sandbox.hide_paths` or an agent6 private directory is refused, as the workspace file tools refuse it
    - a skill whose `SKILL.md` resolves under one of those paths is not loaded for a run at all: its name, description and text stay out of the prompt's skill index, the `always` injection and `/name`, and the run logs a warning naming it; `agent6 skills list` still shows it
- Jailed commands reach a listed skill's folder as `use_skill` serves it: they read and execute its files and cannot write them
    - `partial` `sandbox.isolation`: a command can still change the mode and timestamps of a skill's files you own, as of any file you own ([Does not hold](#threat-model))
    - a session that offers `use_skill` (a run, a reviewer, a machine's `run` state) grants the files when its jail starts, for every enabled skill: the jail takes no grant later
    - a folder is granted whole when nothing in it is withheld, else entry by entry around what is withheld: a name that starts with a dot or is not UTF-8, a path under `sandbox.hide_paths` or an agent6 private directory, a link, anything that is neither a file nor a folder
    - before starting the jail, a session or `agent6 exec` checks each skill's read grants against `sandbox.hide_paths`
    - a folder granted whole stays granted for the session: a file added to it from outside the session, a dot file included, is open to commands
    - a grant names the skill's folder or a path inside it, never a parent of it: a file beside the folder, the install record included, stays out of reach
    - `use_skill`'s result names the folder as commands see it (`dir`), or says why they cannot reach it (`note`); `agent6 check sandbox` lists the granted paths, tagged `skill`
    - a folder inside the workspace, a write grant or (outside `full`) `/tmp` gets no grant: commands hold it as part of that region, writes and dot entries included, and every later run that finds the skill there loads what they wrote
    - every jailed run, resume, machine and exec starts with a warning for each folder skills are found in (the installed store, each `skills.extra_dirs` entry) that sits in such a region or behind a link in one, or holds one, and `agent6 check sandbox` shows the same warning
        - a jailed MCP server's own `sandbox.extra_write_paths` entry counts as such a region: the model drives the server through its calls
        - a skill whose folder or `SKILL.md` is a link that leads into such a region, or an installed machine whose folder is, gets its own warning naming where it lives
        - under `sandbox.isolation = "container"` the regions are the host folders the container mounts writable, as `agent6 check sandbox` inspects them; a run warns for the workspace alone at its start, then, once it finds its container, for each folder a writable mount adds
    - a folder reached through a link in such a region, or inside a region another machine state writes, gets no grant: a command could change what the grant names
    - a folder that holds one of those regions is granted around it: the region keeps its own rule
    - a folder holding more than 4,096 files and folders, or split by its withheld entries into more than 64 grants, gets no grant
    - a folder whose path is not UTF-8 gets no grant: the jail's policy holds UTF-8 text only
    - `sandbox.isolation = "container"`: agent6 adds no mount to the container, so commands reach a skill's folder only if the container mounts it; the run says so at its start
    - `sandbox.isolation = "none"`: nothing confines a command, which reads and writes the whole folder
    - `agent6 exec` gets the grants a run's commands get
- Repo-local `.claude/skills/` are not discovered; only the installed dir and `[skills].extra_dirs` are scanned

## Prompt-injection tests

[`tests/security/test_prompt_injection.py`](https://github.com/agent6-dev/agent6/blob/master/tests/security/test_prompt_injection.py) drives the dispatcher with the calls a compromised model would make.
Those are path traversal, a swapped symlink between check and open, an unknown tool name, extra fields, and a write outside the workspace.
It asserts the tool surface refuses them whatever the model says; it does not test the model's judgement, and calls no model.
The structural defenses above confine a model that follows an injection.

## Known limitations

- A budget cap bounds the next call, not the bill: provider metering can report an overshoot after a call, and the budget a run's children share promises no exact upstream monetary cutoff.

- seccomp is required; kernels that block it from unprivileged callers make the jail fail closed.
- In a container that masks `/proc` paths, as Docker and Podman do by default, the jail cannot mount its own `/proc`, so `full` `sandbox.isolation` is unavailable (measured 2026-12-07 with rootless Podman 5.7.0).
  `auto` resolves to `partial`, and an explicit `full` refuses; both name the cause.
  Docker's `--security-opt systempaths=unconfined` or Podman's `--security-opt 'unmask=/proc/*'` lets the jail mount its own `/proc`.
  Under Podman's default seccomp profile, jailed commands also see the container's hostname.
- In a devcontainer the XDG state base is ephemeral (lost on rebuild): mount a volume at the state dir or point `XDG_STATE_HOME` at one
- agent6 installed inside the project it works on (pip into the project's own venv) puts the running agent's code in the jail's writable workspace
    - a jailed command can rewrite it; agent6 runs the rewrite as you, outside the jail
    - install agent6 outside the tree (pipx, `uv tool`); agent6 warns at run entry on this shape
- Claude Code (`backend = "claude_code"`) adds the account email to the first user message of every conversation and has no switch for it.
  The model can echo it, and agent6 scrubs it only from returned text, never from tool inputs (an edit carrying it lands as written)
    - managed settings (`/etc/claude-code/managed-settings.json`) still apply inside the child.
      The `system/init` audit refuses the run when the tool list differs from what agent6 offered or `apiKeySource` is not `none`, and checks nothing else.
      A managed hook, or a managed MCP server exposing no tool, passes it
- Side channels: no claim about timing, cache, or speculative side channels.
- Supply chain: pin your install
    - runtime deps `argcomplete`, `httpx2`, `markdown-it-py`, `pydantic`, `pyrefly`, `pyyaml`, `ruff`, `textual`, the `tree-sitter` pair; build dep `hatchling`; jail crates `nix`, `libc`, `landlock`, `seccompiler`, `serde`, `serde_json`

## Media retention

`read_file` sends supported static images and PDFs from the workspace or an explicit read grant to the calling provider.
The read uses `Workspace.resolve_read` and `open_contained`, retaining hidden-path, regular-file and symlink-race checks.
It reads media under the 10 MiB document cap plus one byte, checks image dimensions and containers without decoding pixels, and recognizes PDFs by their header.

- Images: at most 2 MiB and 8,000 pixels per side per image, at most four images and 4 MiB total per turn and outbound request.
- PDFs: 10 MiB each, at most one per turn and outbound request, counted separately from images.

Transcripts, snapshots, checkpoints and shared message objects omit recognized payloads and retain metadata (path, media type, SHA-256 and byte size).
A resume or fork needs a fresh `read_file`; it never reopens a saved workspace path automatically.
Streaming error excerpts that reach 8 KiB on a media request are omitted because clipping can split an echoed payload.

**Pixels and PDF contents are sent upstream unscrubbed.**
A screenshot or PDF can contain credentials even when configuration directories are hidden.
Metadata-only retention and credential scrubbing of headers and text do not redact those contents.

The Claude Code binary runs outside the jail and receives the original attachment bytes through its stream-json pipes.
The adapter sends images as MCP image items and PDFs as embedded resource items, not base64 text tool results.
Its 50,000-byte text guard and 8 MiB line cap remain in force; the line cap includes base64, envelopes and notices on both continuation and replay.
The installed binary's forwarding and storage behavior require a live check; agent6's retention policy covers its own records, not the child or upstream provider.

### Saved outputs

Under the state base, agent6 writes UTF-8 text to `<session directory>/outputs/<sha256>.txt` through a temporary file and a rename.
The name uses the SHA-256 of the file's bytes.
The folder has mode `0700` and each file has mode `0600`.
`read_file` opens the folder and file from the session directory without following symlinks.
The jail grants no extra access to saved outputs.

#### Copies for commands

On Linux, agent6 also copies each saved command stream and harness verify notice to a folder the run's commands share, and the cut line or placeholder names the copy.

| Route | Copy folder | Who can read, change and remove a copy |
|---|---|---|
| `full` `sandbox.isolation` | `/tmp/agent6-outputs`, on the jail's private tmpfs | the run's commands |
| `partial` `sandbox.isolation` | `agent6-outputs` in the run's `TMPDIR`, a `0700` folder under `/tmp` by default | the run's commands, other runs' commands, which write the host's `/tmp`, and every other process of your user |
| `none` on Linux | `agent6-outputs` in the run's `TMPDIR` | every process of your user |
| `none` on macOS, `container` | no copy | |

- The `/bin/sh` writer uses `PATH=/usr/bin:/bin` to write each copy from stdin.
  It has exactly the access of the run's commands, the operator's at `none`, so a link a command plants at the copy path gains that command nothing.
- agent6 writes a copy once per command session: a command's change to it stands until the session ends, and commands of a resumed or forked run find no copy of an output an earlier process saved.
- `read_file` maps a copy's path to the original in the session directory, so a changed or removed copy never changes what it returns.
- A failed copy records `output.write_failed` with the copy's path, and the cut line names `/agent6-outputs/<sha256>.txt`, which only `read_file` serves.
- agent6 copies no result of another tool, and makes no copy when the copy folder resolves inside the workspace or a hidden path.
- Commands get no copy on macOS, whose supervisor refuses a spawn socket, or in a container, whose launcher agent6 reaches only through the stdin, stdout and stderr of `container.exec`, which cannot pass one.

### Images an operator sends

The web composer, an ACP prompt and `--image PATH` on `agent6 run`, `plan` and `ask` send [images with a message](usage.md#files-and-images-in-a-message).

- The web and ACP bytes come from the request alone: a client's path or URL is never opened or fetched.
- `--image` reads the operator's own file on the host, as `ask --file` does, and stops reading just past the 2 MiB limit; its bytes set the type, and the container check and limits below apply.
- A web upload needs the sign-in token every write needs; an unsigned request is refused before its body is read.
- agent6 limits each base64 string to the encoded length of a 2 MiB image, decodes it strictly and enforces 2 MiB per decoded image.
- The container check is `read_file`'s, without decoding pixels: a static PNG, JPEG, GIF or WebP whose bytes are the type the client declared.
  An SVG, a PDF, an animation, a fifth image and more than 4 MiB together are refused, and a refused message stores nothing.
- An accepted image is written to `<session directory>/attachments/<sha256>`, mode `0600`, through a temp file and a rename.
  The name is the digest, never a client's.
- The session directory is under the state base, outside the workspace: no commit holds an image.
- The journal, snapshots, checkpoints and transcripts hold the reference (media type, byte size, SHA-256) and never the bytes.
- A resume reloads each image from that file and checks its size and digest; a missing or changed file is said to the model and the operator.
  A fork copies the files its checkpoint names; a workspace pack copies the session directory, attachments included.
- **Pixels are sent upstream unscrubbed**, as a `read_file` image's are.
- A jailed command reads the file only where it reads the state base: never under `full` `sandbox.isolation`, which masks it; under `partial` only through a grant that covers it; under `none` always.

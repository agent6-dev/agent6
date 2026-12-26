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

- **Writes** stay in the workspace, [write grants](#inside-the-jail) and [file-tool memory](#file-access); `auto` resolving to `partial` on Landlock ABI 1-2 leaves truncation unconfined (warned).
- **Reads** stay in the workspace and [granted paths](#inside-the-jail), including system files, tools and skills; `partial` limits only file content for reads and writes.
- **`/tmp`** is writable, private to the run under `full` and shared with the host under `partial`.
- **`HOME`** is private to the run under `full` by default; `partial` or `sandbox.home = "cache"` gives commands a [persistent home per repository](#command-home).
- **agent6's own git** never pushes, force-pushes, rewrites history or runs `reset --hard`; [model commands](#git) need egress to push and get `.git` protection from `protect_git` only under `full`.
- **Persistence:** [cleanup](#owned-process-cleanup) stops owned jobs or reports failure; files can persist in write grants, including executables in cached `HOME` and setuid files created with [`openat2`](#devices-and-processes).

**Does not hold**

- Under `none` `sandbox.isolation`, a command runs with the operator's own access: the filesystem and persistence bounds above do not apply ([Effective controls](#effective-controls))
- The agent process's own egress is unbounded ([Network](#network))
    - with `mcp.enabled` and `mcp.acp_http_servers`, the [ACP editor](acp.md#mcp-servers-from-the-editor) can direct discovery requests to any host agent6 can reach, before tool approval
    - a jailed command's egress is bounded under `full` `sandbox.isolation` unless `sandbox.network = "host"` ([Network](#network)).
      On the host network a command reaches services on `127.0.0.1` and the cloud metadata address `169.254.169.254`, and can listen on this machine's ports
    - with `providers.<name>.web_search` set, the model sends search queries of its choosing through the provider ([Network](#network))
- `partial` `sandbox.isolation` confines the content of files and nothing else: a command runs as your user, beside your processes, on your network.
  It can hand work to a daemon of yours (tmux, `systemd --user`, an ssh agent), change the mode and timestamps of files you own, and reach every address this machine reaches.
- An MCP server with `mcp.servers.<name>.sandbox.unconfined = true` runs on the host with your rights and works in the workspace, where a jailed command can change what it reads and runs: the jail does not bound a session that can call it

## Trust boundary

The agent's Python process is trusted and runs unconfined at every isolation level; the model is untrusted.

- the process holds the provider keys, writes the per-repo state dir, spawns the jail
- isolation levels differ only in which jail features the launcher enables

The model reaches the machine through two surfaces:

- The in-process tools, whose paths resolve against the file boundary ([File access](#file-access)).
- Anything that executes, which runs in the jail ([Sandbox](#sandbox)).

The model sees the fixed tool set in `src/agent6/tools/schema.py`, plus configured MCP tools when `mcp.enabled` is true and the provider's hosted web search when `providers.<name>.web_search` is true ([Network](#network)).

- structured edits: `apply_edit`, `apply_patch`
- reading: `read_file`, for a file or a folder's entries
- `read_session` and `list_findings` (the run's own review findings)
- fixed-argv commands: `run_verify_command`, `run_metric_command`
- `finish_session` (`finish_planning` in plan mode) and `ask_user`
- curator task notepad: `add_task`, `update_task`, `list_tasks`
- `use_skill` ([Skills](#skills)) and approval-gated `fetch` ([Network](#network))
- capability-gated `run_command` with `read_background` and `stop_background`
- [parallel children](#parallel-children): `parallel` and `steer_child` under `harness.parallel.tool`; `merge_child` for a parent with mergeable child work under `git.control = "agent6"`; `answer_child` with `parallel` under `harness.parallel.parent_answers`
- `agent6_docs` under `agent6 ask` only
- no `shell`, no `write_file`, no `eval`
- adding a tool needs a security review note ([AGENTS.md](https://github.com/agent6-dev/agent6/blob/master/AGENTS.md))

Under `backend = "claude_code"` the model runs inside the operator's installed Claude Code binary, unjailed, as the operator, with every built-in tool off (`--tools ""`).
Its only reach into the machine is agent6's tools served over the sdk MCP tunnel, so the dispatcher, the jail, and the approval gates are unchanged.

`agent6 exec` writes the terminal unscrubbed, so `agent6 exec cat FILE` prints whatever control sequences a model-written file holds.

## Sandbox

The effective isolation level applies to `run_command`, `run_verify_command`, `run_metric_command`, backgrounded commands and spawned MCP servers without `unconfined = true`.
An editor stdio server gets the run's jail and no extra grants or opt-out from the editor.
A configured spawned server without `unconfined = true` refuses a container run: agent6 starts MCP servers on this host, where that level runs no jail.

`agent6 check mcp` and `agent6 mcp add` start a spawned MCP server under that jail with the repository bound read-only.
`check mcp` applies the run's network and config refusals first and leaves a server it cannot hold that way unstarted: `unconfined = true`, a write grant (the server's `extra_write_paths`, `sandbox.extra_write_paths`, `sandbox.extra_device_paths`), or no jail at all.

## Effective controls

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

## Inside the jail

The local jail grants execution with file reads on ordinary paths, subject to permissions and mount flags.
A write grant includes both.

| Command access | `full` | `partial` |
|---|---|---|
| Filesystem | Only paths mounted in a private root, at host paths | Host paths, with Landlock limiting file content, not metadata |
| Writable by default | Workspace, private `/tmp` and `/dev/shm` | Workspace, host `/tmp` and persistent `HOME` |
| Read and execute | System paths, operator tool directories and the files of listed [skills](#skills) served by `use_skill` | The same categories with broader system access |
| Other processes | Commands share the run's PID namespace and, unless on the host network, its network namespace | Host processes and network, subject to [signal limits](#owned-process-cleanup) |

`none` adds no command boundary; under `container` the [runtime and its mounts](#container-transport-boundary) decide access.
If the selected launcher cannot start, execution fails ([supervisor protocol](architecture.md#jail-supervisor-protocol)).
See [Command check-in](config.md#harness) for deadlines and background jobs.

`agent6 config show` lists configured path grants.
`agent6 check sandbox` shows the resolved set, memory access and command `HOME`.

[Proofs about the sandbox launcher](sandbox/proofs.md) states what is proved about its planning code, and what is not.

### Command HOME

Under `full`, the default `HOME` is `/tmp/agent6-home` on the run's private tmpfs.
Under `partial`, or with `sandbox.home = "cache"`, agent6 creates `$XDG_CACHE_HOME/agent6/homes/<repo-id>` (default `~/.cache/agent6/homes/<repo-id>`) with mode `0700`.
The next jailed run there can execute files left by the last one; the operator's shell and tools do not use it as their home.
Under `none`, `auto` selects `host`, the operator's home.

Under `full` and `partial`, a folder below your home that `sandbox.extra_read_paths` or `sandbox.extra_write_paths` grants is linked at the same place in this HOME: `$HOME/.rustup` leads to `/home/you/.rustup`.
In a persistent HOME, an empty folder there is replaced; anything else stays, and the start warns.

### Grants and precedence

`sandbox.extra_read_paths` and `sandbox.extra_write_paths` add paths to the corresponding sets.
[File access](#file-access) explains which grants survive resolution at run start.
agent6 follows a link in a granted path only where root owns the link and its folder and you cannot write that folder.
Any other link refuses the start, which names the link and the path to set in the entry's place.
An entry below a system folder that leads elsewhere, such as `/usr/local/bin` where `/usr/local` is a link, is granted as the folder it leads to.
The launcher opens each granted path once with no link followed: a link fails the start, and the mounts and Landlock rules come from that handle.
Repointing a link during the run cannot redirect a grant: `partial` puts the Landlock rule on the resolved path, `full` binds it at the configured name on each launch, or at the resolved path alone for a write grant that holds the workspace.

Under `full` the last mount at a path wins:

1. System paths and operator tools are read-only.
   A tool directory the launcher cannot mount can be absent.
2. Grants outside the workspace go below its writable bind, so a read grant on a parent leaves the workspace writable.
3. Grants inside the workspace go above it.
   In each group read grants precede write grants.
   A link at a mount point or on the way to it leaves out a read grant or a tool folder, and fails the launch for every other mount.
   A start refuses a read grant or a configured tool folder that this leaves out, unless the jail shows the path it leads to.
4. Protected workspace paths (including `.git` with `protect_git` and machine bundles) become read-only after all grants; where [`sandbox.protect_workspace`](#approvals) protects it, the whole workspace is one of them.
   Under `full`, a machine whose files lie deeper than the workspace's first level has the whole first-level folder protected.
5. [Masks](#masks-and-refusals) cover the result.

The launcher skips absent grant sources and redundant reads under system binds.
A write under a read-only system bind fails the launch, as does a bind the launcher cannot make (including a read-only submount it cannot remount writable).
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

### Linked worktrees

A linked worktree needs the repository git directory, including `worktrees/<name>` with its HEAD and index.
Commands get a read-only bind at the real path under `full`, a read and execute rule under `partial`, regardless of `protect_git`.
From another checkout, a write grant covering the repository lets commands write the whole repository, including `.git`.
A grant at or inside its git directory lets them write there.
With `sandbox.protect_git = "on"`, agent6 refuses to start.
With `sandbox.protect_git = "auto"`, agent6 warns when commands run in a jail and `git.control = "agent6"`.
In a linked worktree, agent6 refuses to start if `sandbox.extra_write_paths` grants write access at or inside the repository's git directory, regardless of `sandbox.protect_git`.

### Masks and refusals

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

A mask hides a path, not content already in git: `git show HEAD:<file>` and child or machine clones still have tracked bytes.

**Packs.** Run preflight looks for a pack in the `.agent6/` of the checkout it starts in and of its project only: a pack in a subfolder is not checked.
At every isolation level it refuses a `.agent6/pack.json` left there after [quarantine](#secrets-and-connect), which also runs at teardown.
It refuses an `.agent6/` that it cannot look into too.
See [pack recovery](usage.md#carry-your-state-with-the-workspace) before granting an outside tree.

### Devices and processes

Both levels grant reads of `/dev/null`, `/dev/zero`, `/dev/urandom`, `/dev/random` and `/dev/full`; Landlock allows writes to `null`, `zero` and `full`.
`sandbox.extra_device_paths` grants named nodes read-write (for example for GPU compute), by bind under `full` and Landlock rule under `partial`.
Each must be a character or block device on the host, named with no link on its path, or launch fails; `full` refuses an entry that its own `/dev/ptmx`, `/dev/pts` or `/dev/shm` covers.

- `full` provides private `/dev/shm` and private devpts at `/dev/pts` with `/dev/ptmx` pointing into it, not the host's terminals or `/dev/tty`.
- `full` mounts a fresh private `/proc` or leaves it empty on failure, never substituting the host's.
  Landlock grants read without execution.
- `partial` grants no `/proc`, `/dev/shm` or `/dev/pts` by default.
  Firefox and Chromium do not start without `/proc`.

Both levels clear command capabilities between fork and exec, even with `--allow-root`.
Landlock grants `MakeChar` and `MakeBlock` nowhere; seccomp also blocks device creation.

**Seccomp.** The filter returns `EPERM` for 37 syscalls:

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
A setuid bit created this way remains on the host inode, owned by the operator, including root with [the root opt-in](#commands-and-environment).

**Mount flags.** `full` applies `nosuid` and `nodev` to the private root, ordinary binds and their submounts, `/tmp`, `/dev/shm` and `/proc`.
In the private mount namespace, the launcher clones the source of each bind with its nested mounts, sets the flags on the whole clone, then attaches it, including grants reopened through a mask.
Bound device nodes, including explicit grants, keep their source flags because `nodev` would disable them.
Private devpts uses `nosuid` and `noexec`; `/proc` also has `noexec`.

## Owned-process cleanup

On Linux each job has a private subreaper process, so `setsid` and double-fork descendants stay with that job even when another job starts later.
Foreground completion includes descendant cleanup; a background job retains its descendants until stop or session close, even after its leader exits.
Each cleanup pass is bounded by five seconds and reports survivors rather than claiming success.
A survivor fails the foreground command or background stop; unconfirmed session cleanup emits `jail.degraded`.
Cleanup is not a guarantee against uninterruptible kernel sleep, lost signal permission, or destruction of every owning supervisor outside a private PID namespace.

Under `full` and `partial`, the session shares its seccomp filter and any Landlock scopes the kernel enforces.
`partial` requests abstract Unix sockets and signals together.
`full` requests abstract Unix sockets alone on the host network and no scopes on other networks.
Under `partial` on Landlock ABI 6 (Linux 6.12) a command can signal only the processes of its own jail, its supervisors and the run's other commands included.
Below ABI 6, and under `none`, it can signal any process of the same user; `none` also provides no filesystem or privilege boundary.

The macOS job owner provides **no sandbox**, subreaper or parent-death signal.
A process that leaves the command's process group survives the group kill, and killing the worker can leave the whole group running.

## File access

`read_file`, `apply_edit` and `apply_patch` run in the agent process and ask no approval.
For an absolute path ending in `/agent6-outputs/<sha256>.txt`, `read_file` reads the current session's [saved output](#saved-outputs) instead of opening the supplied path.
All other paths resolve through `Workspace`:

    workspace root
      + [sandbox].extra_read_paths (read) / extra_write_paths (write)
      - [sandbox].hide_paths
      - agent6's own config dir and state base

- The boundary comes from config values
    - a degradation (`auto` falling back to `partial` or `none`, a host with no jail) never widens it; under `none` `sandbox.isolation` it is the only boundary
- A grant is resolved once per run, and the file tools and every jail launch hold that resolved path
    - a grant spelled inside the workspace root or a write grant, or resolving into one, is dropped: a jailed command can re-point it there.
      The run names each dropped grant in one line at its start, and the region still covers what the grant held.
      `/tmp` counts as one of those regions under any `sandbox.isolation` but `full`, and the file tools then lose what a grant there held
- While `sandbox.protect_git` is on (`auto`, the default, is on except where `git.control = "model"` needs a writable `.git`) the edit tools refuse a write into the project's own `.git`, raw or symlink-resolved, at every isolation level
    - a `pyvenv.cfg` dir, a `site-packages` ancestor, and an operator protect path (a machine bundle's `.asm.toml` and `scripts/`) refuse the same way, whatever `protect_git` says
- Per-repo state lives at `$XDG_STATE_HOME/agent6/<repo-id>/`, outside the working directory jailed commands run in.
    - every directory under the base is created `0700` whatever the umask (`mkdir_for_real_user`, the one creator), keeping transcripts, memory and run history from other local users.
- Inside the per-repo state dir (`$XDG_STATE_HOME/agent6/<repo-id>/`), the edit tools may write `memory/` and nothing else under `harness.memory = "write"` (the default).
  `"read"` grants file tools read access only; `"off"` grants no access to the folder.
- Uncovered: with `sandbox.isolation = "none"` and `run_commands = "allow"`, a command reads a denied path directly (`run_command` argv is not screened)

**Prompt reads.** The agent process itself reads `AGENTS.md` and the manifests the verify inference uses (`pyproject.toml`, `package.json`, a Makefile and the like), and their text reaches the provider.

- A file is read only when its real path stays inside the workspace root (the git root for `AGENTS.md`), outside `.git` and outside the hidden set; anything else reads as absent.
- A symlink that stays inside the root is followed (`AGENTS.md -> docs/AGENTS.md`).
- On touch, nested rules use the file tools' resolved hidden paths for the execution.
  A rule file's real path must stay inside the start folder and outside `.git`; extra read grants do not extend the rule search.

**Code-review rules.** The workspace hidden-path policy applies before reading a rule blob.
A present file that cannot be read safely makes the review incomplete; missing optional files do not.
`AGENTS.md` cannot grant tools, network access or operator permissions.
It cannot change the grounding check or `review.block_on`.
Model obedience is not a security boundary.
See [Code-review rules](usage.md#agentsmd) for discovery and limits.

**Repo memory** is a prompt-injection persistence channel: the rendered index joins the system prompt of later runs on the same repo.
Memory (`<state_dir>/memory/`) holds facts the model may correct; rules belong in the repo's committed `AGENTS.md`.

- Entries are inert data.
- The injected index is size-capped and framed as untrusted.
- The store is auditable (`agent6 memory list` / `show`).
- The jail never mounts it.
- Files are freely editable, so a hostile write can erase earlier memories.
- Sandbox, egress, and git policy come from config, so memory content cannot move them.

## Commands and environment

`run_command`, `run_verify_command` and `run_metric_command` run jailed under `[sandbox].run_commands`.
The verify gate runs in the run's own jail, so it trusts what the run's commands left in the jail's `HOME` and `/tmp`.
agent6 looks for the programs it starts by name on its own PATH without the entries inside a run's workspace, where a jailed command could write a file named `git` (`host_path.py`).
**Not covered:** a PATH entry in another place a jailed command can write (`/tmp` under `partial` `sandbox.isolation`, a write grant, another checkout a run worked in), the workspace under a second name (a bind mount, another letter case on a case-insensitive disk), and the operator's own shell, which still searches every entry.

The agent works within the environment it is given:

- Under `partial` or `full` `sandbox.isolation`, `sudo` cannot escalate, even passwordless: `NO_NEW_PRIVS` voids setuid, so jailed `sudo` fails under any `NOPASSWD` rule.
- Under `partial` or `full` `sandbox.isolation`, package installs fail: `apt` / `dnf` / `apk` need root (blocked), a route to a mirror (the default `network` has none off the box under `full` `sandbox.isolation`), and `/usr` or `/var` writes (denied).
- The setup command of a worktree (`[git.worktree].setup_command`, or an AGENTS.md `## Setup command` block) is a jailed command like any other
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
    - jailed children run as real root (uid 0), even under `full` `sandbox.isolation`: the uid is no boundary, and the level's layers (the table in [Effective controls](#effective-controls)) are the whole confinement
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

### Tools on PATH

Outside a container, commands search the `PATH` agent6 started with.
They then search the folders in this list that exist and are not already on `PATH`: `/usr/bin`, `/bin`, `/usr/local/bin`, `/usr/local/sbin`, `~/.local/bin`, `~/.cargo/bin`, `/opt/homebrew/bin`, `/snap/bin`, then the wheel's `rg` folder.
Under `partial` and `full`, commands see a folder only if a grant or a `sandbox.tool_paths` folder covers it.
Both keep any other folder off the commands' `PATH`.
A run warns once at startup for each existing `PATH` folder the sandbox leaves out, except `/snap/bin` and `/var/lib/snapd/snap/bin`: snap programs do not start in a jail.
It does not name a folder that `sandbox.hide_paths` hides.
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

### Rust toolchains

For an installed rustup toolchain, grant it, and the registry when the crate has dependencies: `sandbox.extra_read_paths = ["/home/you/.rustup", "/home/you/.cargo/registry"]`.
Test the command with `agent6 exec --new -- cargo test --offline` before a run.
Do not grant all of your host `~/.cargo` just for its cache: it can contain registry credentials and configuration that jailed commands would then read.

## Network

The agent process's own egress is unbounded.
agent6 reaches the configured providers (each `[providers.*].base_url` host, plus the fixed ChatGPT OAuth authority and each `[providers.*].oauth` issuer for token grants) and each `url` MCP server; nothing stops the process reaching elsewhere.
Its own provider and credential requests follow no redirect, so a bearer goes only where the configured URL says.
A start also fetches the public price list at `providers.<name>.price_list_fallback` without a key: by default `https://openrouter.ai/api/v1/models` on an entry for Anthropic's or OpenAI's own API, and nothing elsewhere.
The request carries no prompt, code or credential, and an empty value stops it.
A `claude_code` provider's child dials `api.anthropic.com` and `claude.ai` (login refresh) from the agent process; telemetry, crash reporting, and update hosts are disabled by its environment.
While it runs it listens on a same-uid session socket under `/tmp/cc-socks/`, reachable from a jailed command under `partial` and `none` `sandbox.isolation`, whose `/tmp` is the host's.

**`fetch`** is the model's only direct egress.

- `fetch` sends one HTTPS GET without credentials and accepts up to 1 MiB of uncompressed text.
- Hosts on `sandbox.hosts` are read without asking (empty by default).
  Any other host follows `sandbox.hosts_unlisted`: `ask` *(default)* prompts, `deny` refuses without asking.
- Behind the gate the name resolves, and every address it yields must be global: loopback, the LAN, and `169.254.169.254` are refused, as is a URL naming one literally.

**Hosted web search** (`providers.<name>.web_search`, off by default) runs inside the provider, on the worker's run and ask turns.

- A query is text the model chose, which can include workspace content, and it goes to the provider's search service.
- `sandbox.hosts` does not bound it, and neither does `sandbox.network`.

**Which network a jailed child joins.** `sandbox.network` is one of:

- `auto` *(default)*: the run's own network where the host can give one, the host's with a warning where it cannot.
- `session`: the run's own, enforced; refuses where the host cannot give one.
  Its members reach each other and nothing off the box.
- `listed`: the run's own, plus https to the hosts in `sandbox.hosts` and the hosts the session allows, through agent6's proxy ([The listed-hosts proxy](#the-listed-hosts-proxy)); refuses where the host cannot give a run its own network.
- `host`: the machine's network, with the host's resolver settings and CA store readable ([Threat model](#threat-model)).

The run owns one session network.
A holder process creates it, the run keeps it alive with an open descriptor on `/proc/<holder>/ns/{user,net}`, and every child that asks joins those.
Entering a network namespace needs `CAP_SYS_ADMIN` in the user namespace that owns it, so a joiner enters that user namespace too.
It still gets its own mount, PID, IPC, and UTS namespaces, so two members cannot see or signal each other.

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
- `host`: the machine's network.
- agent6 connects to HTTP servers from the host, outside `sandbox.network`, including under `container` isolation.
    - plain HTTP exposes headers, arguments and replies to anyone on the network path

### The listed-hosts proxy

Under `sandbox.network = "listed"` the run's network has one way out: a proxy agent6 serves on a thread of the agent process, on the socket the holder made listening on `127.0.0.1:3128` inside that network.

- It serves one request, `CONNECT <host>:443`, and refuses plain http, another port and a host that is not a plain DNS name, with the reason.
- Four checks run in order before a byte reaches the far side (`sandbox/proxy.py`):
    1. the host is on `sandbox.hosts`, matched as `fetch` matches it, or the session allows it ([Approvals](#approvals)), before anything is looked up;
    2. every address the name resolves to is public;
    3. the connection goes to the first checked address, by number;
    4. the visible TLS server name OpenSSL reads from the client's hello matches the `CONNECT` host; then bytes are copied both ways, never decrypted.

Limits:

- With Encrypted Client Hello (ECH), the proxy cannot read the inner name.
  The proxy closes the tunnel if there is no visible name or the outer name differs from the `CONNECT` host.
- A listed host gets whatever a command sends it, so a host that stores uploads (a code forge, a package index, a storage bucket) can carry data out; agent6 does not read inside TLS, so on a CDN that serves many sites from one address a command can ask for another site inside the encrypted session.
- Only https on port 443 goes through; the run's network has no route and no DNS, so a tool that ignores the proxy variables, or speaks UDP, QUIC, ssh or plain http, fails and leaks nothing.
- A name is looked up only after the list or the operator allows it, so a wildcard entry (`.example.com`, `*`) lets a command show any name under it to that domain's name servers.

## Ingress

The loop opens no listener on the host network.
Starting `agent6 web` opens a plain HTTP listener on `127.0.0.1` by default.
There is no TLS: anyone on the network path can read the secret and token.
For remote access use [the web UI behind `tailscale serve`](web.md#remote-access-tailscale).

### Who can read and write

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
  Other API reads and writes require `Authorization: Bearer <token>` or return 401.

**Browser origin.** The page stores the token by origin (scheme, host and port).
The browser attaches no API credential automatically, and a cross-origin page cannot add the header without a successful preflight.
The API grants no CORS permission.

The server does not restrict `Host` to a list: it must also accept the tailnet name.
DNS rebinding remains a network-layer risk: a rebound page without a token can reach public routes and try secrets at sign-in.

### Stale writes and review evidence

**Edit** reads and saves only working-tree UTF-8 text, never a committed revision.
A save matches the SHA-256 digest against the opened bytes and writes through the same descriptor.

**Merge** into a checkout branch fails in `app.merge.execute_merge()` on unreadable review evidence.

### Preview containment

Only a signed-in client can open, renew, extend permissions on or close a [Files preview](web.md#files-page).
Each random 256-bit key fixes the resolved revision and ignored-file permission for the Files blob reader (20 MiB per file, no hidden paths or symlinks).

**HTML.** The frame and its policy disable scripts by default.
Styles, images, fonts and media stay under the key's preview path; inline styles are allowed.
**Run scripts…** requires confirmation for each open page.

- The grant enables scripts in both frame and document without restoring the origin.
- The server confines all reads on that key to the page's folder and descendants and serves only the opened file as a document.
- CSP blocks outside resource loads, workers and nested frames.
  **WebRTC still lets scripts send every readable file to any server.**
  For a top-level page that means every file Files shows.

**Markdown.** Raw HTML stays escaped.
Before consent `img-src` and `media-src` allow only the preview path and remote elements lack fetching attributes.
**Load** requests confirmation in the signed-in UI, which shows the server-held full addresses and warns what they disclose.
Loading sends the full address and the browser's IP address to the remote server; `sandbox.network` does not constrain the browser.

### Clipboard and background traffic

A web copy refuses control characters except tab, line feed and carriage return, states the reason and changes no text.
Telemetry requires [operator-started export](cli.md#telemetry-export) or the opt-in scrape route.
There is no auto-update or remote control plane.

## Approvals

- `[sandbox].run_commands` gates every command tool: `auto` (the default) runs a command unasked under `full` isolation with a network other than `host`, and asks elsewhere; `ask`, `allow` and `deny` hold everywhere; a prompt shows the argv
- In `ask` and `plan` modes `allow` and `auto` ask, unless `sandbox.protect_workspace` keeps the workspace read-only to commands: `auto` (the default) does under `full`, except in an execution that has a worktree setup command to run, `on` refuses elsewhere, `off` never does.
- Under `ask`, each `mcp__<server>__<tool>` call prompts with its arguments unless a standing answer applies.
  Configured servers take `[mcp.servers.<name>].approve` (default `ask`) and the scope `mcp.<name>`.
  A server supplied by the front-end always takes `ask` and the separate scope `mcp.editor.<name>`, even under `--auto-approve`.
- An "allow all" answer to an MCP prompt covers that server, never the command tools or another server.
- At a terminal, "allow all" and "allow host" last through follow-ups at `next` until the `agent6` command exits.
  The first execution of a new terminal command clears the session's grants, even for `agent6 resume`.
  A "deny all" answer lasts for the session.
- A prompt lists the answers it offers, and the gate takes no other: an answer it did not offer denies.
- A `fetch` prompt for a host off `sandbox.hosts` offers "allow" for this URL once, "allow host", "deny", "deny host" and "deny unlisted".
  A host answer is remembered under the scope `host.<name>`: an allow until the next terminal command starts an execution, a deny for the whole session.
  "deny unlisted" refuses every host off `sandbox.hosts` for the whole session without asking, under the scope `host`; a listed host still passes.
- A command's ask about a host its connection reached under `sandbox.network = "listed"` offers the same answers but the one-call allow, under the same scope: an answer given on a `fetch` covers a command, and the reverse.
- `sandbox.isolation = "none"` with auto-approved `run_command` adds a one-time gate: `Continue? [y/N]` interactively, a warning in CI and `machine run`.
- A prompt with no operator to answer it: a headless run whose commands are asked for refuses to start unless `AGENT6_DETACHED_AWAY` is `deny` (auto-deny), `wait` (park it for a front-end) or `approve` (grant the `command` and `mcp.<server>` scopes that hold no answer).
- A machine's agent states share standing answers by scope in the instance directory.
  A grant lasts through state changes and `--exit-on-wait` until the machine stops or ends.
  Without a standing answer or a front-end, a machine waits for approval under `wait` and denies otherwise.
- A child or reviewer a run dispatched puts its approval, or the question it waits on, to that run's operator: the prompt shows on the run, named for the child, an approval with the child's own isolation and network, and the answer goes back over the session's file bridge, which no jail can reach.
  An "allow all" or "deny all" given on the run covers its children for that scope, and a "deny unlisted" covers their asks for any host.

## Git

**agent6's own git**

- The `vcs` package spells no destructive verb at all: `push`, `reset --hard`, `commit --amend`, `rebase`, `filter-branch` / `filter-repo` and any `--force` / `-f` appear nowhere in it, so there is nothing to enable.
  `test_the_vcs_package_never_spells_a_destructive_verb` pins every verb but `filter-repo` in every module of the package, exempting two argv: `push` inside a `git stash push`, and the one `branch -D` below
- One operator-only exception: `sessions prune --delete-squashed` force-deletes a run branch or chain ref the manifest confirms was squash-merged.
- agent6 commits selected paths or the index through `vcs/git/index_ops.py`, and a run's turns to its own chain ([Commits and the working tree](architecture.md#commits-and-the-working-tree)).
- By default, agent6's git switches off the repository's hooks, fsmonitor, external diff, textconv, commit signing, signature verification, automatic maintenance, and filter and merge drivers.
- `.git/hooks/*` run only under `git.run_repo_hooks = true` (default false); `core.hooksPath` points away, so a hook cannot fire on agent6's auto-commit.
- Content drivers (`filter.<n>.clean` / `smudge` / `process`, `merge.<n>.driver`) are off by default (`git.run_repo_drivers`), neutralized per name
    - the clean filter runs on the auto-commit's `git add`, the merge driver on the chain merge's `merge-tree`: a cloned poisoned repo fires one without any model action
    - `true` honors them, as Git LFS installed in the repository (`git lfs install --local`) needs; a global `git lfs install` works without it
- Review asks each selected submodule for its status with that submodule's hooks and drivers off, whatever `git.run_repo_hooks` and `git.run_repo_drivers` say.
    - that is two steps, a listing of the submodule's drivers and then the status: a jailed command that rewrites the submodule's config between them can make the status run a program: in the checkout's jail where a `.git` access record covers it, otherwise on the host
- On macOS, agent6's own git runs on the host, outside any jail, under both `none` and `container`.
  Even when commands run in a Linux container, a change to the mounted checkout's `.git` can affect git on the Mac.
- The Git page's **Fetch** brings a remote's branches, or one pull request, into `refs/remotes/<name>/` and merges nothing.
    - The project lends its object store and the remote's URL; the page shows that URL, and the fetch connects wherever it points with the operator's own credentials for that host.
    - The transport is https, ssh or a local path, checked on the URL and again by git (`GIT_ALLOW_PROTOCOL`).

**A `git` the model runs through `run_command`** runs like any other command: unconfined under `none`, inside the container under `container`, in the local jail under `full` or `partial`.
Agent6 does not screen its argv.

- `protect_git = "on"` requires `full` `sandbox.isolation` to bind-remount `.git` as read-only; unless `git.control = "model"`, `auto` (the default) binds under `full` and keeps the edit tools' refusal at every level
    - a rewrite fails; `push` has no egress unless `sandbox.network = "host"`, or `"listed"` with the forge on `sandbox.hosts`
    - a grant that contains the workspace does not lift it ([Grants and precedence](#grants-and-precedence))
- Under `partial` `sandbox.isolation`, `protect_git = "auto"` degrades with a warning and `"on"` refuses to run
    - a jailed command there can plant a `filter.<n>.clean` plus a `.gitattributes`; agent6's own auto-commit (a temp-index `git add -A` in the checkout's jail) blanks every driver the repo defines unless `git.run_repo_drivers` is set
    - Landlock cannot express the exclusion: a directory grant is recursive and stacked rulesets intersect, so denying `.git` means not granting the workspace root either
- Under `full`, a write grant that holds the workspace two or more levels down lets a command move `.git` with the folder: `"on"` refuses there, and `"auto"` warns
- The protected scope is the project's own `.git` at every isolation level (the in-process edit tools refuse writes under it; [File access](#file-access))
    - a nested `.git` (a vendored repo's, a submodule's) is workspace content, writable like any other file
- `git.control = "agent6"` is enforced where `.git` is read-only to jailed commands; under `sandbox.isolation = "none"` the run warns that `git commit` run by the model commits directly to the checkout's branch.
- The jail limits which files git can read, but does not verify the history or content git shows you.
  Where a command can write `.git`, it can change what you see.
- Where a jailed command can write `.git` (`partial` `sandbox.isolation`, `sandbox.protect_git = "off"`, `git.control = "model"`), agent6's own git at or under that checkout runs in the checkout's jail (`tools/git_jail.py`); where only a write grant lets commands write or replace `.git`, which `sandbox.protect_git = "auto"` warns of, that git runs on the host.
  agent6 lists the repository's content drivers and then runs its git command: a driver written into `.git/config` between the two steps is not blanked, and runs in that jail.
    - under `none` `sandbox.isolation`, and under `container` on a host with no jail, that git runs on the host, where such a driver runs a program
- A `.git` a jailed command can write is as untrusted as a script the model wrote: it can name another repository's objects (an alternate, a `gitdir:` file, a `commondir`, a symlinked ref).
  agent6 runs the sending side of an import under the sender's own jail, so an import brings only what the sender's commands could read.
  Your own `git` in such a checkout is your act: it follows that `.git` as git does.
  The sentence every surface prints is: "A model's commands could write this checkout's .git: treat .git there like any file the model wrote."
    - under `none` `sandbox.isolation` nothing confines an import's sending side; under `container` it runs in the host's jail, at the level `auto` resolves to

## Secrets and `connect`

- Provider keys live in `$XDG_CONFIG_HOME/agent6/secrets.toml`, `0600` and owner-only (refused if group- or other-accessible, or foreign-owned; opened without following a link and judged by the descriptor it opened; rewritten only under its sibling lock), or come from `[providers.<name>].api_key_env` (env wins).
- Secrets are absent from transcripts, redacted in `config show`, and masked from the jail under `full` `sandbox.isolation` ([Masks and refusals](#masks-and-refusals)).
- Child processes inherit no provider keys.
    - unconfined paths (`sandbox.isolation = "none"`, git subprocesses, MCP servers, token commands) drop every configured `api_key_env` name
    - a command with no jail (`sandbox.isolation = "none"`, `agent6 exec` included) inherits agent6's environment minus those names, the `agent6 web` secret and git's repository-location variables.
      Other credentials in the environment reach the command, including when `auto` resolves to `none`.
    - The jail sets `HOME`, `PATH`, `PYTHONDONTWRITEBYTECODE`, `UV_NO_SYNC` and any configured git identity.
- `agent6 connect` prompts locally (key input masked on a terminal) and writes config and secrets
    - it executes nothing a remote returns
- `agent6 connect chatgpt` is a PKCE OAuth sign-in
    - tokens live in `secrets.toml` under the same `0600` and executes-nothing rules
- A sign-in's grant is sent only while its binding matches the entry's transport and issuer settings; a mismatch refuses before any request, naming `agent6 connect <name>`
- `agent6 connect claude` stores nothing: agent6 never reads or copies Claude Code's own login (`~/.claude/.credentials.json`, `~/.claude.json`)
- **Command-line exposure:** a value passed to `config set --secret` can remain in shell history and the process list.
- Keep credentials out of arguments, summaries, answers and session speech.
  Other sessions in the project can read them.

`agent6 pack` copies credentials into the workspace at `.agent6/config/secrets.toml`.
A present pack stops every run until it is unpacked or deleted, even on its origin host and home.
`pack` verifies git's ignore decision and refuses tracked `.agent6` paths before writing the snapshot.
That refusal is the pack's only protection: `.agent6/` is an ordinary directory to file tools and commands.
The secrets copy is created through a `0600` descriptor in a `0700` directory.
A workspace sync can expose it to the sync service and the destination host; use only trusted destinations.
A run keeps `.agent6/` out of its own commits: every tree it writes leaves the directory out, whatever the ignore rules say.
Under `git.control = "model"` the model commits for itself, so a commit can still hold a pack.

A model can write a pack of its own in `.agent6/`.
`agent6 unpack` trusts the files in `.agent6/` as they are: it installs them into this home's config and state, and compares none with the manifest's hashes.
No run, resume, machine, exec or `mcp serve` starts beside a pack, and `pack` writes only while none of them is live in the checkout.
A `.agent6/pack.json` found when one of them ends is therefore not `agent6 pack`'s: agent6 moves it to `.agent6/pack.invalid/pack.json.invalid`, with the `config/`, `machines/`, `repo/` and `skills/` beside it, and warns against unpacking it.
One rule covers a session that has not reached its end: a pack beside a session of the checkout that is live, or that died without an end, was written by that session.
A pack synced in from another home beside such a session is set aside too.
Let the live session end, or resume or remove the dead one, then sync the pack again.
Delete a pack you did not make.
The [workspace transfer flow](usage.md#carry-your-state-with-the-workspace) explains import conflicts and startup refusals.

## MCP sign-in

- **What a sign-in dials, in order:**
    - the start of a run's connection, without a token, to the configured `url`, and the server's metadata on that `url`'s origin, both dialled as a run dials the server (`http_trust_env` applies)
    - after the operator answers `y` to `Continue? [y/N]`: the sign-in service's metadata, its registration endpoint (when agent6 registers itself) and its token endpoint
    - the operator's browser opens the authorization address; agent6 does not dial it
- **The guard** (`oauth_guard`) holds every address a remote names:
    - https, with no userinfo or fragment (`credential_url_refusal`); the authorization address passes the same check before it is printed or opened
    - the host resolves once, every address must be public (`net_safety.resolve_public`, the check `fetch` uses), and agent6 dials the address it checked
    - when the configured `url` is on this machine, a remote may name this machine too, over plain http: a server under development
- **HTTP sign-in tokens** (access, refresh, and a client secret) live in `secrets.toml` under `[mcp.servers.<name>]`, with the rules of provider keys: `0600`, owner-only, written under the file's lock, hidden from the `full` jail, out of `config show`, carried by `agent6 pack`.
- **Where the token goes:** to the configured `url` only, in the `Authorization` header.
  A run refreshes the token at the stored token endpoint, through the guard, when it nears expiry and at most once per refused call.
- **Known limit:** a service that sends no `iss` leaves a mix-up of sign-in services to the operator, who reads the service at `Continue?` and in the browser's address bar.

## MCP replies

- In successful replies, agent6 replaces that server's credentials with `<REDACTED>`: stdio keys from `secrets.toml`, [sign-in secrets](#mcp-sign-in), `token_env`, editor header values, bearer headers and every token sent.
- A server can encode a secret or return a `pass_env`, editor environment, query or argument value in a successful reply.
- Likewise, jailed command output can include `sandbox.pass_env` values.

## Parallel children

`agent6 run --parallel`, a live run's `/parallel` slash command and the model's `parallel` tool (see [architecture.md, Parallel runs](architecture.md#parallel-runs)) each dispatch children.

- Every work child is an ordinary run on its own clone, its own jail per `sandbox.isolation`, its own `run_commands` policy, started by the fixed bootstrap `python -P -E -m agent6.ui.cli.child_agent`
    - its selector picks only what a [role](config.md#modelsrole) holds: a route, an effort, a temperature and seven harness keys; a role cannot hold a sandbox, network, approval, git, budget, provider or MCP key
- A work child can edit its clone under the parent's config.
  It shares the parent's remaining budget without a separate turn cap or deadline.
  agent6 merges finished commits only under `git.control = "agent6"`.
- A child's model and its operator work entry points (`parallel`, `/parallel`, `--parallel`) cannot dispatch work, even with `harness.parallel.tool = true`.
- The parent can select a different configured provider and name the child's model.
  [`sandbox.network`](#network) does not restrict the task or code the child sends to that provider.

## State machines

**An overlay never widens the sandbox**

- The machine's `[config]` and each state's `config` may set `sandbox` keys, each bounded by your own layers alone ([the rule per key](state-machines.md#machine-config-overlay-config))
    - a state's grants are judged against the workspace, the union of the machine's and states' resolved write grants, and host `/tmp` if any runs off `full` `sandbox.isolation`, not the operator ceiling.
      A grant below such a region refuses `machine check` and machine start, since a state writing the region can point it anywhere; the region itself may be granted.
      A grant through a link you can change refuses them too ([Grants and precedence](#grants-and-precedence)).
- A `--config FILE` inside the workspace is read-only in every jail, like the bundle: a state cannot raise its own ceiling
- A grant bounds what a state touches directly: a granted state can copy what it reads to the blackboard, the data dir, the jail's `HOME` or a commit, where a later state reads it

**Bundle confinement**

- An [installed machine](state-machines.md#installed-machines) is operator config, as an installed skill is: you choose the source, `machine install` runs nothing from it, checks the copy and prints what the machine can do
    - inside the bounds of any machine its commands run with no approval, and under `none` nothing holds
- `machine create` drafts in a separate workspace under your `sandbox.run_commands` and `sandbox.hosts` settings
- By default, `fetch` requests need approval, and commands do where `sandbox.run_commands` asks; `run_commands = "deny"` withholds command tools without changing `sandbox.hosts`
- Scripts are committed, or installed by the operator; never fetched or generated at run time
    - the `.asm.toml` and `scripts/` are read-only in every jail during a run
    - a `sandbox.hide_paths` entry in the instance's own `data/` refuses the start: a `tool` state's jail gets that folder whole

## Container transport boundary

Under `container`, what runs for the model runs inside the container, what agent6 cannot start there refuses and names the ways out, and agent6's own git, with its copy out of a child's clone, stays on the host.

**Host jail bypass is deliberate.** `sandbox.isolation = "container"` runs every command inside the selected container, where `container.prepare` launches the existing Rust `none` branch, not the host jail; the operator chooses it by name, and the start block says so.
The runtime and container configuration are the command boundary: agent6 adds no namespaces, Landlock rules, seccomp filters, mounts or `/dev` nodes there.

**Container access includes its host exposures.** Commands can reach writable host mounts, runtime sockets and credentials exposed by the container or its environment.
Sharing the container also shares its network and HOME.
Every session's worktree lies under `container.worktree_base_dir` inside the mounted workspace, so one session's commands reach the worktrees of the others.
The host file tools and session records remain outside this transport.

**Installation trusts the selected binary and target utilities.** No runtime download, build, cross-architecture fallback or host execution fallback occurs.

**Start and stop commands are the operator's, run on the host.** A container start or stop command runs as the operator with fixed argv, no shell, a 120-second bound and bounded output; agent6 never derives one, adds sudo or runs a repository's lifecycle definition.

Discovery's host runtime CLI has the operator's authority, including daemon socket access and any privilege wrapper the operator supplies.
Only `ps` and `inspect` run, with fixed flags, a workspace label value and validated full hexadecimal container IDs.

## Host-side subprocess allowlist

Every child process whose argv depends on model output runs through `run_in_jail`, `spawn_in_jail` or the prepared `JailSession` supervisor channel ([Sandbox](#sandbox)).
Two data arguments are the exceptions:

- `notify-send` has no stdin mode, so a machine `notify` message is one data argument after `--`.
- `claude --model` takes the model id the run's model writes in a `parallel` spec, which the `claude_code` provider refuses unless it starts with a letter, holds only letters, digits, `.`, `-` and `_`, and is at most 42 characters long.

A fixed set of modules also shells out directly with `subprocess.run` / `Popen`, each with fixed argv.
`tests/security/test_subprocess_allowlist.py` pins the file list; audit with `rg 'subprocess\.|os\.(system|exec|posix_spawn)' src/agent6/`.

<details markdown="1">
<summary>Allowed host-side subprocesses by module</summary>

- `vcs/git/policy.py`: starts agent6's own git operations ([Git](#git)) with shared hardening flags and hook/driver policy, on the host or, at or under a checkout with a `.git` access record, in that checkout's jail through `sandbox/jail_spawn.py`.
    - the runner's commands (`vcs/git/command.py`)
    - the checkpoint commit (`chain_commit` in `vcs/git/merge_ops.py`), whose message holds model text and reaches `git commit-tree` on stdin (`-F -`), never in argv
    - the runner's fixed `/bin/sh` scripts on a repository's own files (`file_command` in `vcs/git/command.py`): the index copy, a start's copy of each object file that has another hard link, the removal of `.git/index.lock` after it kills git, the `.git/info/exclude` edit, the `.git/shallow` read and the copy of fetched packs
    - the fixed git queries that enumerate repo content drivers and `core.worktree`, and find the checkout a call names
    - signed-in Files content searches (`vcs/git/grep.py`), with the same hardened argv and environment.
    - `git --version`, which reads no repository
- `vcs/gitoxide/helper.py`: the agent6-gitoxide helper under `git.backend = "gitoxide"`, with no argument, an empty environment and `/` as its working directory.
- `sandbox/detect.py`: probes the host's sandboxing capabilities.
- `sandbox/container.py`: bounded `ps`/`inspect` discovery and the fixed installation bootstrap through operator-owned prefixes ([Container transport boundary](#container-transport-boundary)).
- `sandbox/jail.py`: the jail launcher, and the plain spawn under `sandbox.isolation = "none"`.
  The sending side of an import, of a clone by transfer and of a fetch from a recorded repository spawns through it too (`vcs/git/upload_pack.py`, which git starts as `python -P -E -m`).
- `sandbox/jail_network.py`: starts the [session network holder](architecture.md#session-network-holder) with `agent6-jail --hold-netns` and an empty environment.
- `sandbox/jail_session.py`: the serving launcher transport at every local isolation level; `sandbox/jail_jobs.py` persists its responses without spawning command processes.
- `sandbox/jail_protocol.py`: process type annotations match the audit; a separate pin forbids process-spawning references outside annotations and calls even inside annotations.
- `providers/token_command.py`: the `[providers.*].token_command` that mints a provider bearer.
- `providers/claude_code.py` and `providers/claude_code_session.py`: the `backend = "claude_code"` provider and its session lifecycle helpers run the Claude Code binary the operator connected with fixed argv (configured binary and model, literal flags, the path of a 0600 system-prompt file in a private empty directory), plus the `--model` exception above.
- `sessions/process.py`: `ps -p <pid> -o lstart=` and `ps -p <pid> -o stat=` on hosts without `/proc` (macOS), for process start-time identity and zombie checks, over a pid agent6 recorded.
- `tools/session_search.py`: `rg` for a `read_session` query with `regex`: fixed argv, the model's pattern on a pipe, killed at 10 s.
- `ui/btw.py`: spawns `agent6 ask` detached for `/btw` (every composer).
- `ui/spawn.py`: the shared front-end spawn helper.
- `ui/notify.py`: `notify-send` with fixed argv (exe, `--`, two positional data args, no shell) for the device-present notices: a machine's notify, a session that waits or ends.
- `ui/cli/` helpers:
    - `connect_oauth.py`: the platform's URL opener (`xdg-open`, `open`) for a sign-in URL built from the operator's configuration, or from an MCP sign-in service's metadata after the guard's check ([MCP sign-in](#mcp-sign-in)), with the curated environment; never `$BROWSER`'s command template
    - `plan_watch.py`: `$EDITOR` for plan editing
    - `sessions_cmds.py`: `git diff` for the `sessions diff` view, with argv from the run manifest the CLI wrote outside the jail.
    - `history_cmds.py`: `rg` for history search
    - `live.py`: the fixed-argv `python -m agent6.ui.tui` co-process behind `run --tui`, given the run's `--config` files
    - `system_cmds.py`: `cp` / `rm` / `apparmor_parser` via sudo with fixed argv for `agent6 system apparmor`
    - `completions_cmd.py`: runs nothing itself; its one `subprocess.run` is text inside the xonsh completer script it emits, which the operator's xonsh runs at tab time to ask `agent6` for candidates
- `app/notify_hook.py`: the operator notify hook (`run_notify_hook`): `[notify].on_event` at a session's end and, from `machine run`, on a machine's notify and end (built by `app/machine/host_preflight.build_machine_notify_hook`).
- `app/machine/agent.py`: spawns each agent state as a fixed-argv `python -m agent6.ui.cli.machine_agent` subprocess whose request travels in a temp file.
- `ui/tui/clipboard.py`: `tmux load-buffer -w -` with fixed argv and the copied transcript text on stdin.
- `ui/tui/conversation.py`: the operator's `$PAGER`, argv from the environment, transcript text on stdin.

</details>

## Skills

- A skill is operator-installed config: install only from trusted sources
    - `skills install <url>` is an operator-initiated CLI fetch; what it installs enters the system prompt and tool results verbatim
- Nothing in a skill runs at install or load
    - its scripts run only through the jailed command path, subject to `run_commands`
- Jailed commands reach a listed skill's folder as `use_skill` serves it: they read and execute its files and cannot write them
    - a folder inside the workspace, a write grant or (outside `full`) `/tmp` gets no grant: commands hold it as part of that region, writes and dot entries included, and every later run that finds the skill there loads what they wrote
- Repo-local `.claude/skills/` are not discovered; only the installed dir and `[skills].extra_dirs` are scanned

## Media retention

`read_file` sends supported static images and PDFs from the workspace or an explicit read grant to the calling provider.
The web composer, an ACP prompt and `--image PATH` on `agent6 run`, `plan` and `ask` send [images with a message](usage.md#files-and-images-in-a-message).
**Pixels and PDF contents are sent upstream unscrubbed.**
A screenshot or PDF can contain credentials even when configuration directories are hidden.

- PDFs: 10 MiB each, at most one per turn and outbound request, counted separately from images.
- Transcripts, snapshots, checkpoints and shared message objects omit recognized payloads and retain metadata (path, media type, SHA-256 and byte size).
- An image sent with a message is written to `<session directory>/attachments/<sha256>`, mode `0600`, through a temp file and a rename.
  The journal, snapshots, checkpoints and transcripts hold the reference (media type, byte size, SHA-256) and never the bytes.

### Saved outputs

Under the state base, agent6 writes UTF-8 text to `<session directory>/outputs/<sha256>.txt` through a temporary file and a rename.
The folder has mode `0700` and each file has mode `0600`.
On Linux, agent6 also copies each saved command stream and harness verify notice to a folder the run's commands share, except in a container run or where that folder resolves inside the workspace or a hidden path.
Under `partial` and `none`, every other process of your user can read, change and remove a copy.

## Known limitations

- A budget cap bounds the next call, not the bill: provider metering can report an overshoot after a call, and the budget a run's children share promises no exact upstream monetary cutoff.
- seccomp is required; kernels that block it from unprivileged callers make the jail fail closed.
- In a Docker or Podman container with default flags, `full` `sandbox.isolation` is unavailable (measured 2026-12-25 with Docker 29.1.3 and Podman 5.7.0).
  `auto` resolves to `partial`, and an explicit `full` refuses; both name the cause.
  These `--security-opt` flags allow `full`:
    - Docker: `seccomp=unconfined`, `apparmor=unconfined` and `systempaths=unconfined`, all three
    - rootful Podman: `apparmor=unconfined` and `'unmask=/proc/*'`, both
    - rootless Podman: `'unmask=/proc/*'`
    - On Ubuntu (`kernel.apparmor_restrict_unprivileged_userns = 1`), `full` under Docker or rootful Podman also needs `agent6 system apparmor install` on the host or that sysctl at 0; rootless Podman does not.
    - Each flag turns off a protection of the container itself (its seccomp filter, AppArmor profile, or masked system paths) for every process in it.
- In a devcontainer the XDG state base is ephemeral (lost on rebuild): mount a volume at the state dir or point `XDG_STATE_HOME` at one
- Claude Code (`backend = "claude_code"`) adds the account email to the first user message of every conversation and has no switch for it.
  The model can echo it, and agent6 scrubs it only from returned text, never from tool inputs (an edit carrying it lands as written)
    - managed settings (`/etc/claude-code/managed-settings.json`) still apply inside the child.
- Side channels: no claim about timing, cache, or speculative side channels.
- Supply chain: pin your install

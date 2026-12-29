# Security

agent6 treats the LLM as untrusted: model obedience is not a security boundary.

## Reporting

Report privately through GitHub's [Security tab](https://github.com/agent6-dev/agent6/security/advisories/new).
Include: agent6 version (`agent6 --version`), kernel + distro (`uname -a`, `/etc/os-release`), `agent6 check sandbox` output, and a minimal repro (ideally a failing test under `tests/security/`).

## Threat model

Adversary: a fully malicious worker model, or an honest model prompt-injected by a file in the workspace.
The adversary controls the text of every LLM response and the content of any file the agent reads.
Outside its control: the kernel, the agent6 binary, the provider endpoints.

| | Holds under `full` and `partial` | Does not hold |
|---|---|---|
| Writes | stay in the workspace, write grants and [file-tool memory](#file-access) | `partial` on Landlock ABI 1-2 leaves truncation unconfined (warned) |
| Reads | stay in the workspace and granted paths, including system files, tools and skills | `partial` limits only file content, not metadata |
| `/tmp` | private to the run under `full` | shared with the host under `partial` |
| `HOME` | private to the run under `full` by default | `partial` or `sandbox.home = "cache"` gives commands a persistent home per repository: the next jailed run there can execute files left by the last one |
| agent6's own git | never pushes, force-pushes, rewrites history or runs `reset --hard` | a model's command pushes where it has egress; `protect_git` protects `.git` only under `full` |
| Persistence | [cleanup](#sandbox) stops the processes a command leaves, or reports failure | files can persist in write grants, including executables in cached `HOME` and setuid files created with [`openat2`](#the-launchers-rules) |
| Egress | a jailed command's is bounded under `full` unless `sandbox.network = "host"` | the agent process's own is unbounded ([Network](#network)) |

`none` confines nothing, and under `container` the container runtime is the boundary.
`partial` `sandbox.isolation` confines the content of files and nothing else: a command runs as your user, beside your processes, on your network.
It can hand work to a daemon of yours (tmux, `systemd --user`, an ssh agent), change the mode and timestamps of files you own, and reach every address this machine reaches.

## Trust boundary

The agent's Python process is trusted and runs unconfined at every isolation level; the model is untrusted.
The process holds the provider keys, writes the per-repo state dir, spawns the jail.

The model reaches the machine through two surfaces:

- The in-process tools, whose paths resolve against the file boundary ([File access](#file-access)).
- Anything that executes, which runs in the jail ([Sandbox](#sandbox)).

The model sees the fixed tool set in `src/agent6/tools/schema.py`, plus configured MCP tools when `mcp.enabled` is true and the provider's hosted web search when `providers.<name>.web_search` is true ([Network](#network)).

| Kind | Tools |
|---|---|
| Edit | `apply_edit`, `apply_patch` |
| Read | `read_file`, `read_session`, `list_findings`, `use_skill`, `mcp_tool_search`, and `agent6_docs` under `agent6 ask` |
| Run | `run_command`, `read_background`, `stop_background`; with fixed argv, `run_verify_command` and `run_metric_command` |
| Fetch | `fetch` |
| Dispatch | `parallel`, `steer_child`, `merge_child`, `answer_child` |
| Plan and end | `add_task`, `update_task`, `list_tasks`, `ask_user`, `finish_session`, `finish_planning` |

## Sandbox

The effective [isolation level](config.md#sandbox) applies to `run_command`, `run_verify_command`, `run_metric_command`, backgrounded commands and spawned MCP servers without `unconfined = true`.

| | `full` | `partial` | `none` | `container` |
|---|---|---|---|---|
| Runs on | Linux 5.12 or later with user namespaces | Linux with Landlock (ABI 3 for an explicit `partial`) | any host; the only local level on macOS | a running container |
| Confinement | namespaces, a private root, seccomp, capability drop, and Landlock where the kernel has it | Landlock, seccomp, capability drop | none | none from agent6 |
| Files | only paths mounted in the private root, whose directories a command can list | host paths, with Landlock limiting file content, not metadata; reads cover all of `/etc` | all of yours | the container's own, and what it mounts |
| agent6's config and state | hidden, and so is `sandbox.hide_paths`; not hidden: its data directory (installed skills) and cache | a grant that holds them exposes them (warned), and a writable one lets commands change the config later runs load | exposed, and so is `sandbox.hide_paths` | exposed by a mount that holds them |
| `.git` | read-only by default ([Git](#git)) | writable | writable | writable |
| Processes | the run's own | yours: below Landlock ABI 6 (Linux 6.12) a command can signal any of them, and from ABI 6 its jail's supervisors and the run's other commands | yours: a command can signal any of them | the container's |
| Network | the run's own ([Network](#network)) | this machine's | this machine's | the container's |

The default, `auto`, takes the strongest of `full`, `partial` and `none` this host supports, and warns below `full`.
`agent6 check sandbox` prints the `sandbox.isolation` this host resolves to and the reason when it is not `full`.
`run_command` argv is not screened.
seccomp is required; kernels that block it from unprivileged callers make the jail fail closed.

`--disable-sandbox` and `AGENT6_DISABLE_SANDBOX=1` force `none` `sandbox.isolation` for one invocation.
Config, flag, and env var are operator-only; the model reaches neither argv nor env.
If the selected launcher cannot start, execution fails ([supervisor protocol](architecture.md#jail-supervisor-protocol)).
See [Command check-in](config.md#harness) for deadlines and background jobs.

Cleanup is not a guarantee against uninterruptible kernel sleep, lost signal permission, or destruction of every owning supervisor outside a private PID namespace.
On macOS, a process that leaves the command's process group survives the group kill, and killing the worker can leave the whole group running.

## The launcher's rules

We prove nine theorems in Lean about how the launcher plans the jail.
[Charon](https://github.com/AeneasVerif/charon) and [Aeneas](https://github.com/AeneasVerif/aeneas) translate the planning functions in `src/agent6/jail/src/linux/plan.rs` and `plan/paths.rs` from Rust to Lean, and [Lean](https://lean-lang.org) checks each proof against that translation.

| Name in a statement | Means |
|---|---|
| `ok x` | the function returned `x` |
| `Early step` | `step` is no grant, protection, mask, home link or pivot, and a tree is read-only |
| `HasSystemPrefix path` | `path.starts_with(dir)` returns `true` for some `dir` in `system_binds()` |
| `BufComponents path l` | `path` has the components `l` |
| `SourceIsNot root policy grant` | the source of the write grant `grant` is not `root`, by `==` |
| `Protected protect_set prot` | `prot` is a protected path: `protect_set.iter()` gives it |
| `atOrAbove prot path`, `atOrBelow prot path` | `path.starts_with(prot)`, `prot.starts_with(path)` |
| `Allowed sets policy protected_ rule` | `rule` carries the protected set, has only read rights, or has a device's file rights |

**Under `full`, the mounts come in this order: system paths and operator tools, grants outside the workspace, the workspace, grants inside it, protected paths, masks, grants inside a mask.**

```lean
theorem root_steps_order (policy : Policy) (stage root : std.path.Path)
    (steps : alloc.vec.Vec RootStep) (h : root_steps policy stage root = ok steps) :
    ∃ early workspace writable cwd hidden_file links old_root,
      steps.val = early ++ [
        .Grants .Outside,
        .Tree workspace writable .Required,
        .Grants .Inside,
        .Protect (alloc.vec.Vec.deref policy.extra_protect_paths) cwd,
        .Mask (alloc.vec.Vec.deref policy.hide_paths) hidden_file,
        .Grants .ThroughMasks,
        .SealMasks,
        .HomeLinks links,
        .Pivot old_root] ∧
      (∀ step ∈ early, Early step) ∧
      RW_FLOOR = ok writable ∧
      std.path.PathBuf.Insts.CoreOpsDerefDerefPath.deref policy.cwd = ok workspace.source ∧
      std.path.PathBuf.Insts.CoreCloneClone.clone workspace.target = ok cwd
```

[`Order.lean`](sandbox/Launcher/Order.lean) assumes `array_into_iter` and `split_first_parts`.
It does not cover the kernel's rule that the last mount at a path wins, whether the launcher runs the steps in this order, what each does, which system folders they list, the grants inside a pass, or whether protection and masks cover the right places.

**System paths and operator tools are read-only.**

```lean
theorem only_the_workspace_is_a_writable_tree (policy : Policy) (stage root : std.path.Path)
    (steps : alloc.vec.Vec RootStep) (h : root_steps policy stage root = ok steps)
    (hflags : RO_FLOOR ≠ RW_FLOOR) (mount : MountSpec) (floor : nix.mount.linux.MsFlags)
    (failure : TreeFailure) (hstep : .Tree mount floor failure ∈ steps.val)
    (hwritable : RW_FLOOR = ok floor) :
    std.path.PathBuf.Insts.CoreOpsDerefDerefPath.deref policy.cwd = ok mount.source
```

[`Order.lean`](sandbox/Launcher/Order.lean) has the same assumptions and limits, and assumes that the two floors differ: a test of the crate covers it, Lean does not.
Write grants and the jail's own `tmpfs` mounts are writable too, and are not trees here.

**A write under a read-only system bind fails the launch.**

```lean
theorem under_system_bind_iff (path : std.path.Path) (b : Bool)
    (h : under_system_bind path = ok b) :
    b = true ↔ HasSystemPrefix path
```

```lean
theorem write_under_system_bind_fails {E : Type}
    (existsInst : core.ops.function.FnMut E std.path.Path Bool) (pass : GrantPass)
    (policy : Policy) (masks : Slice std.path.PathBuf) (exist exist1 : E) (path : std.path.Path)
    (answer : Option (core.result.Result Grant String))
    (h : GrantPass.grant existsInst pass policy masks exist path GrantAccess.Write =
      ok (answer, exist1))
    (hpass : pass ≠ GrantPass.ThroughMasks) (hprefix : HasSystemPrefix path) :
    (∃ message, answer = some (core.result.Result.Err message)) ∨
    (answer = none ∧
      (GrantPass.includes pass policy masks path = ok false ∨
        ∃ source, grant_source policy path = ok source ∧
          existsInst.call_mut exist source = ok (false, exist1)))
```

```lean
theorem write_under_system_bind_fails_in_a_pass {E : Type}
    (existsInst : core.ops.function.FnMut E std.path.Path Bool)
    (policy : Policy) (masks : Slice std.path.PathBuf) (out out1 ins ins1 : E)
    (path : std.path.Path) (outside inside : Option (core.result.Result Grant String))
    (ho : GrantPass.grant existsInst GrantPass.Outside policy masks out path GrantAccess.Write =
      ok (outside, out1))
    (hi : GrantPass.grant existsInst GrantPass.Inside policy masks ins path GrantAccess.Write =
      ok (inside, ins1))
    (hprefix : HasSystemPrefix path)
    (hexists : ∀ source, grant_source policy path = ok source → ∀ state answer,
      existsInst.call_mut state source = ok answer → answer.1 = true) :
    (∃ message, outside = some (core.result.Result.Err message)) ∨
    (∃ message, inside = some (core.result.Result.Err message))
```

[`Grant.lean`](sandbox/Launcher/Grant.lean) assumes `array_into_iter`.
It does not cover what `starts_with` means, whether the launcher checks every grant and stops on the error, `..` or links in a name, or a write grant with another name whose source is a system folder.

**`full` masks a hidden path in every mount that shows it, whatever name the mount has.**

```lean
theorem mask_places_reach_every_bind (hidden : Slice std.path.PathBuf) (binds : Slice Shown)
    (places : alloc.vec.Vec std.path.PathBuf) (h : mask_places hidden binds = ok places) :
    ∀ bind_ ∈ binds.val, ∀ path ∈ hidden.val, ∀ named source rest,
      BufComponents bind_.«name» named → BufComponents bind_.source source → source ≠ [] →
      BufComponents path (source ++ rest) →
      ∃ place ∈ places.val, BufComponents place (named ++ rest)
```

[`Masks.lean`](sandbox/Launcher/Masks.lean) assumes `chain_yields`, `from_iter_components`, `path_buf_as_ref`, `path_buf_eq_components`, `path_into_iter`, `ref_as_ref` and `strip_prefix_components`.
It does not cover whether the launcher lists every bind, whether the paths are real, or whether each place gets a mask.

**At both levels the launcher refuses `/` as workspace or write grant.**

```lean
theorem prepared_plan_never_grants_root {R : Type}
    (resolveInst : core.ops.function.FnMut R std.path.Path (Option std.path.PathBuf))
    (before after : Plan) (cwd : std.path.PathBuf) (resolve : R)
    (h : Plan.prepare_paths resolveInst before cwd resolve =
      ok (core.result.Result.Ok (), after))
    (confined : after.isolation = Isolation.Full ∨ after.isolation = Isolation.Partial) :
    ∃ root, std.path.Path.new Str.Insts.CoreConvertAsRefOsStr (toStr "/") = ok root ∧
      std.path.PathBuf.Insts.CoreCmpPartialEqShared0Path.eq after.policy.cwd root = ok false ∧
      ∀ grant ∈ after.policy.extra_rw_paths.val, SourceIsNot root after.policy grant
```

[`Root.lean`](sandbox/Launcher/Root.lean) assumes `vec_into_iter`.
It does not cover a path that reaches `/` only through `..` or a link, whether `grant_source` finds the right entry, a grant of a folder that holds nearly everything, or read grants.

**To protect a machine bundle, `partial` grants writes to unprotected children, not their shared parent.**

```lean
theorem carve_grant {D : Type} (isDirInst : core.ops.function.FnOnce D Unit Bool)
    (path : std.path.Path) (protect_set : ProtectSet) (is_dir : D)
    (h : system.plan.carve isDirInst path protect_set is_dir = ok system.plan.Carve.Grant) :
    (∀ prot, Protected protect_set prot → atOrAbove prot path = ok false) ∧
    (isDirInst.call_once is_dir () = ok true →
      ∀ prot, Protected protect_set prot → atOrBelow prot path = ok false)
```

[`Carve.lean`](sandbox/Launcher/Carve.lean) assumes `any_unfold` only for the `HashSet<PathBuf>` iterator.
It does not cover the walk itself, the answers `Skip` and `Descend`, what `starts_with` means, links, or whether the answer of `is_dir()` is right.

**`partial` skips write grants that would cover a protected path.**

```lean
theorem partial_rules_no_unchecked_write (sets : LandlockSets) (policy : Policy)
    (protected_ : PathSet) (rules : alloc.vec.Vec FsRule)
    (h : LandlockSets.partial_rules sets policy protected_ = ok rules)
    (hp : std.collections.hash.set.HashSet.is_empty protected_ = ok false) :
    ∀ rule ∈ rules.val, Allowed sets policy protected_ rule
```

[`Rules.lean`](sandbox/Launcher/Rules.lean) assumes `array_into_iter`, `split_first_parts`, `vec_extend_vec` and `vec_into_iter`.
It does not cover which paths get a rule, whether the launcher runs the check, what a right means to the kernel, whether the read set holds only read rights, or whether a path of `extra_device_paths` is a device.

No statement covers these rules:

| | `full` | `partial` |
|---|---|---|
| Links | the launcher opens each granted path once with no link followed: a link fails the start | the same |
| Overlapping grants | read grants precede write grants, and follow them inside a mask | a read rule cannot subtract a write |
| Devices | `/dev/null`, `/dev/zero`, `/dev/full`, `/dev/random`, `/dev/urandom` and `sandbox.extra_device_paths`; private `/dev/shm` and devpts | the same nodes, no `/dev/shm` or `/dev/pts` |
| `/proc` | private, or empty when its mount fails | none: Firefox and Chromium do not start |
| Mount flags | `nosuid` and `nodev`; devpts lacks `nodev`, and device nodes keep the host's flags | no mounts |
| Capabilities | cleared, even with `--allow-root` | the same |
| Syscalls refused | 37 calls (process inspection, mounts, namespaces, `bpf`, `io_uring_setup`, keyrings, kernel modules, clocks and more), new device nodes, `S_ISUID` and `S_ISGID` modes (`fchmodat2` included), and new user namespaces: Chromium needs `--no-sandbox` | the same |

`openat2` puts the mode behind a pointer the filter cannot inspect.
A setuid bit created this way remains on the host inode, owned by the operator.

## What the proofs assume and leave out

The theorems hold under the conditions and assumptions listed here, and only for these functions.
They do not show that the sandbox as a whole is secure.
They rest on Charon, Aeneas and its models of library functions, the Lean kernel, and the axioms in [`Axioms.lean`](sandbox/Launcher/Axioms.lean).
A theorem says nothing when the Rust panics or does not end.

The proofs assume twelve facts about Rust's standard library, the axioms of [`StdFacts.lean`](sandbox/Launcher/StdFacts.lean): `any_unfold`, `array_into_iter`, `chain_yields`, `from_iter_components`, `path_buf_as_ref`, `path_buf_eq_components`, `path_into_iter`, `ref_as_ref`, `split_first_parts`, `strip_prefix_components`, `vec_extend_vec` and `vec_into_iter`.
[`facts.rs`](sandbox/facts.rs) tests all twelve on some types and paths only.

No proof covers:

- The Linux kernel and the launcher code that carries out the plan: mounts, Landlock calls, the seccomp filter, sessions and jobs.
- The policy builder, which gives the launcher its paths.
- The plan's other parts: the choice of level, the setup steps, the mount flags, the devices under `full`, `/proc` and the seccomp tables.
- The Landlock rules under `full` (`full_rules`).
- The startup check that refuses extra read or write paths inside `hide_paths`.
- The launcher on macOS.

At a release or by hand, the [proofs workflow](https://github.com/agent6-dev/agent6/actions/workflows/proofs.yml) runs these commands on GitHub:

```bash
# On Linux x86_64 with glibc 2.34 or later, rustup, curl, git, a C compiler,
# about 14 GB of disk and 6 GB of memory; from the checkout, with a new or
# empty folder for DIR.
docs/sandbox/install.sh DIR
docs/sandbox/extract.sh DIR
docs/sandbox/check-proofs.sh DIR
docs/sandbox/facts.sh DIR
```

## File access

`read_file`, `apply_edit` and `apply_patch` run in the agent process and ask no approval.

| The file tools | |
|---|---|
| read | the workspace, `sandbox.extra_read_paths`, `sandbox.extra_write_paths`, repo memory ([`harness.memory`](config.md#harness)) and this session's saved outputs |
| write | the workspace, `sandbox.extra_write_paths` and repo memory |
| never read or write | `sandbox.hide_paths`, agent6's own config dir and the rest of its state base |
| never write | the project's own `.git` and the git directory it names (unless `sandbox.protect_git = "off"` or `git.control = "model"`), virtualenvs, `site-packages`, a running machine's `.asm.toml` and `scripts/` |

- The boundary comes from config values: a degradation of `auto` never widens it.
- agent6 follows a link in a granted path only where root owns the link and its folder and you cannot write that folder.
  Any other link refuses the start, except that a default `sandbox.tool_paths` entry is left out with a warning.
- An explicit grant covering your home exposes other tools' credentials (`~/.ssh`, `~/.aws`, other agents' logins) to commands and file tools unless hidden.
- A write grant that holds one of agent6's private directories below its first level warns: a command can rename the folder above it, and a later run then shows the directory or loads another config.
  A link in the workspace on the way to one of these directories warns too.
- Every directory under the state base is created `0700`.
- The agent process itself reads `AGENTS.md` and the manifests it infers the verify command from, and their text reaches the provider.
- **Repo memory** is a prompt-injection persistence channel: the rendered index joins the system prompt of later runs on the same repo.
  Files are freely editable, so a hostile write can erase earlier memories.

## Commands and environment

- The verify gate runs in the run's own jail, so it trusts what the run's commands left in `HOME` and `/tmp`.
- agent6 looks for the programs it starts by name on its own PATH without the entries inside a run's workspace.
  **Not covered:** a PATH entry in another place a jailed command can write, the workspace under a second name, and the operator's own shell.
- Under `partial` or `full` `sandbox.isolation`, `sudo` cannot escalate and `apt`, `dnf` and `apk` installs fail.
- Running agent6 as root needs `--allow-root` or `AGENT6_ALLOW_ROOT=1` and weakens the boundary: agent6 never drops privileges, even under `sudo`.
  Jailed children run as real root, even under `full`, and under `partial` they read root-only files such as `/etc/shadow`.
  A setuid bit planted through `openat2` is local root for whoever runs it outside the jail.
- A run starts from an agent6 installed inside its workspace only with `--allow-workspace-install` or `AGENT6_ALLOW_WORKSPACE_INSTALL=1`: a jailed command can rewrite that install.
  A `PYTHONPATH` entry inside the workspace is not checked.
- A repository can state a worktree's setup command, as `## Setup command` in its AGENTS.md.
- Do not grant all of your host `~/.cargo` for its cache: it can contain registry credentials.

```bash
# Rust: grant the rustup toolchain, and the registry when the crate has
# dependencies.
agent6 config add sandbox.extra_read_paths /home/you/.rustup
agent6 config add sandbox.extra_read_paths /home/you/.cargo/registry

# Under full isolation on the default network, a worktree's setup command has no
# route out: it has to work offline.
# For uv, share one HOME and its tool cache in this repository,
# and fill it once over the network: net.toml sets home = "cache" and
# network = "host" under [sandbox].
agent6 config set --repo sandbox.home cache
agent6 --config net.toml exec --new -- uv sync --reinstall --link-mode=copy
agent6 config set --repo git.worktree.setup_command \
  '["uv", "sync", "--offline", "--link-mode=copy"]'
```

## Network

The agent process's own egress is unbounded.
agent6 reaches the configured providers and each `url` MCP server; nothing stops the process reaching elsewhere.
There is no auto-update or remote control plane.
A start also fetches the public price list at [`providers.<name>.price_list_fallback`](config.md#providersname) without a key.
A `claude_code` provider's child dials `api.anthropic.com` and `claude.ai` from the agent process.
While it runs it listens on a same-uid session socket under `/tmp/cc-socks/`, reachable from a jailed command under `partial` and `none`.

`fetch` sends one HTTPS GET without credentials.
Every address the name yields must be global: loopback, the LAN, and `169.254.169.254` are refused.

**Hosted web search** (`providers.<name>.web_search`, off by default) runs inside the provider.
A query is text the model chose, which can include workspace content, and it goes to the provider's search service.
`sandbox.hosts` does not bound it, and neither does `sandbox.network`.

| [`sandbox.network`](config.md#sandbox) | A jailed command reaches |
|---|---|
| `auto` (default) | as `session` under `full`; as `host` under `partial` and `none`, with a warning; the container's network under `container` |
| `session` | the run's other commands, nothing off the box |
| `listed` | the same, and https on port 443 through agent6's proxy: to a host in `sandbox.hosts` or one the session allows, at public addresses only, when the visible TLS server name matches the host |
| `host` | everything this machine reaches, with services on `127.0.0.1` and the cloud metadata address `169.254.169.254`; it can listen on this machine's ports and read its resolver settings and CA store; below Landlock ABI 6 (Linux 6.12) also its daemons on abstract Unix sockets |

- With Encrypted Client Hello (ECH), the proxy cannot read the inner name.
  The proxy closes the tunnel if there is no visible name or the outer name differs from the `CONNECT` host.
- A listed host gets whatever a command sends it, so a host that stores uploads can carry data out.
- agent6 does not read inside TLS, so on a CDN that serves many sites from one address a command can ask for another site inside the encrypted session.
- A wildcard entry (`.example.com`, `*`) lets a command show any name under it to that domain's name servers.

## Approvals

| Asks | Key | "allow all" covers |
|---|---|---|
| A command | [`sandbox.run_commands`](config.md#sandbox) | the command tools |
| An MCP call | [`mcp.servers.<name>.approve`](config.md#mcp-and-mcpserversname-optional); always `ask` for an editor's server, even under `--auto-approve` | that server, never the command tools or another server |
| A host off `sandbox.hosts` | [`sandbox.hosts_unlisted`](config.md#sandbox) | "allow host": that host, for `fetch` and for commands alike |

- At a terminal, "allow all" and "allow host" last through follow-ups at `next` until the `agent6` command exits.
  A "deny all" answer lasts for the session.
- An "allow all" or "deny all" given on the run covers its children for that scope.
- A machine's agent states share standing answers by scope in the instance directory.
  A grant lasts through state changes and `--exit-on-wait` until the machine stops or ends.
- `sandbox.isolation = "none"` with auto-approved `run_command` adds a one-time gate: `Continue? [y/N]` interactively, a warning in CI and `machine run`.
- A headless run whose commands are asked for refuses to start unless [`AGENT6_DETACHED_AWAY`](config.md#environment-variables) is `deny`, `wait` or `approve`.

## Git

By default, agent6's git switches off the repository's hooks, fsmonitor, external diff, textconv, commit signing, signature verification, automatic maintenance, and filter and merge drivers.
`sessions prune --delete-squashed` force-deletes a run branch or chain ref the manifest confirms was squash-merged.
The Git page's **Fetch** connects wherever the remote's URL points with the operator's own credentials for that host, and refuses when the page shows another URL.

| A command can | `sandbox.protect_git = "on"` | `"auto"` with `git.control = "agent6"` |
|---|---|---|
| write `.git`, under `partial`, `none` or `container` | the start refuses | the start warns, but not under `container` |
| move `.git` with its folder, through a write grant that holds the workspace two or more levels down | the start refuses | the start refuses under full isolation |
| from a linked worktree or clone, write the checkout or its source repository, `.git` included, through a write grant that covers it | the start refuses | the start refuses under full isolation |
| write in the checkout's or source repository's git directory outside the workspace, through a write grant that covers it or lies at or inside it | the start refuses | the start refuses under full isolation |

| Commands could write `.git` | agent6's own git runs |
|---|---|
| under `full` or `partial` | in the checkout's jail |
| under `container` | in a jail at the level `auto` gives this host; on the host where that is `none`, as on macOS: there a command's change to the mounted `.git` can affect it |
| under `none` | on the host |
| only through a grant to another repository that has no access record | on the host |
| never | on the host |

A child's or machine's clone sends its commits from its own jail; under `none` nothing confines that git.

- In a linked worktree, agent6 refuses a `sandbox.extra_write_paths` entry at or inside the repository git directory, regardless of `sandbox.protect_git`, unless it drops the entry with a warning because commands already write a folder around it (below `full`, the host's `/tmp` is one).
  A session's local jail grants the recorded git directory read-only.
- Where a command can write `.git`, it can change what you see.
  The jail limits which files git can read, but does not verify the history or content git shows you.
- A `.git` a jailed command can write is as untrusted as a script the model wrote: it can name another repository's objects.
  Your own `git` in such a checkout is your act: it follows that `.git` as git does.
- `git.control = "agent6"` is enforced where `.git` is read-only to jailed commands.
- Where `.git` is read-only, so are the git directory and the common directory that it names in the workspace when a session starts.
  If one lies below the workspace's first level, commands cannot write in the first-level folder that holds it.
  A `.git` file that names a path that is not UTF-8 protects no directory.
  A command can still replace a `.git` that is a link.
- A nested `.git` is workspace content, writable like any other file.

## Secrets

- Provider keys live in `$XDG_CONFIG_HOME/agent6/secrets.toml`, `0600`, or come from `[providers.<name>].api_key_env`.
- Secrets are absent from transcripts, redacted in `config show`, and masked from the jail under `full`.
- Child processes inherit no provider keys.
  With no jail, other credentials in the environment reach the command, including when `auto` resolves to `none`.
  The jail sets `HOME`, `PATH` and any configured `[git.commit]` identity, and defaults `PYTHONDONTWRITEBYTECODE` and `UV_NO_SYNC` to `1`.
- agent6 sends a provider sign-in's token only while that entry's transport and issuer settings are unchanged.
- A value passed to `config set --secret` can remain in shell history and the process list.
- Keep credentials out of arguments, summaries, answers and session speech.
  Other sessions in the project can read them.
- `agent6 pack` copies credentials into the workspace at `.agent6/config/secrets.toml`.
  `.agent6/` is an ordinary directory to file tools and commands.
  A workspace sync can expose it to the sync service and the destination host.
  Under `git.control = "model"` the model commits for itself, so a commit can hold a pack.
- A model can write a pack of its own in `.agent6/`, and `agent6 unpack` trusts the files there as they are.
  A start refuses beside a pack, but misses one in a subfolder.
  See [pack recovery](usage.md#carry-your-state-with-the-workspace) before granting an outside tree.

## MCP

| Server | Runs | Limit |
|---|---|---|
| `command` | in its own jail at the session's level, with its [`sandbox`](config.md#mcpserversnamesandbox) grants | `container` refuses the session. Under `full`, `ask` and `plan` give the server a read-only workspace from startup. |
| `command` with `unconfined = true` | on the host with your rights, in the workspace | Under `full`, `ask` and `plan` refuse this server. A jailed command can change what it reads and runs: the jail does not bound a session that can call it. |
| `url` | where you started it | agent6 connects from the host, outside `sandbox.network`; plain HTTP exposes headers, arguments and replies to anyone on the network path |
| [from the editor](mcp.md#servers-from-the-editor) | a program in the run's jail, or an endpoint agent6 calls from the host | starts before tool approval, and discovery can reach any host agent6 can reach |
| Sign-in service of a `url` | dialled after you answer `y` to `Continue? [y/N]`: its metadata, registration and token endpoints | https at public addresses; this machine too, over plain http, when `url` is on it |

- In `ask` and `plan`, a saved `approve = "allow"` counts as `"ask"` even when commands can run without asking, unless you pass `--auto-approve`.
- An MCP call can change things outside the workspace. Without a terminal, an unanswered approval waits for `agent6 attach` unless an away setting answers it.
- A sign-in's token lives in `secrets.toml` and goes to the configured `url` only.
- `agent6 config show` and new journal entries mask the whole `mcp.servers.<name>.url` when it has a query.
- A `url` server's private headers live in `secrets.toml` and go only to the configured `url`, never to its sign-in service or an editor's server.
- A service that sends no `iss` leaves a mix-up of sign-in services to the operator, who reads the service at `Continue?` and in the browser's address bar.
- In the text of successful replies, agent6 replaces that server's credentials with `<REDACTED>`.
  A server can encode a secret or return a `pass_env`, editor environment, query or argument value in a successful reply.
  Likewise, jailed command output can include `sandbox.pass_env` values.

## Web UI

Starting `agent6 web` opens a plain HTTP listener on `127.0.0.1` by default.
There is no TLS: anyone on the network path can read the secret and token.

| Credential | Access |
|---|---|
| None | Page shell, static assets and sign-in, no stored state |
| Web secret | Exchange for a sign-in token; scrape `/metrics` with `web.metrics_route = true` |
| Sign-in token (HMAC-SHA256, keyed by the secret) | Read folded state and perform operator actions through the HTTP API, including changing config, reading transcripts and granting previews |
| Live preview key (random, 256-bit) | Read scoped files and submit a form proposal where allowed, never save a file or grant access |

- Local processes and commands sharing the host network can reach the listener.
- Anyone who can read the printed secret, `AGENT6_WEB_SECRET` or `--secret` can sign in.
  There is no rate limit or lockout against guessing.
- DNS rebinding remains a network-layer risk: a rebound page without a token can reach public routes and try secrets at sign-in.
- **Run scripts…** in a preview requires confirmation for each open page.
  **WebRTC still lets scripts send every readable file to any server.**
  For a top-level page that means every file Files shows.
- **Load** in a markdown preview sends the full address and the browser's IP address to the remote server; `sandbox.network` does not constrain the browser.

## Parallel children

- Every work child is an ordinary run on its own clone, with its own jail.
- The parent can select a different configured provider.
  `sandbox.network` does not restrict the task or code the child sends to that provider.

## State machines

- A state with a grant can copy what it reads to the blackboard, the data dir, the jail's `HOME` or a commit, where later states read it.
- A machine's `tool` states run with no approval, and under `none` with no bounds.

## Containers

- Commands can reach writable host mounts, runtime sockets and credentials exposed by the container or its environment.
- One session's commands reach the worktrees of the others.
- Sessions in one container share its network and `HOME`.
- Installing the launcher trusts the selected binary and the container's utilities.
- The [`container.runtime`](config.md#container) CLI runs on the host with your authority, including daemon socket access.

## Skills

- A skill is operator-installed config: install only from trusted sources.
  What `skills install <url>` installs enters the system prompt and tool results verbatim.
- Commands can write a skill folder inside the workspace, a write grant or (outside `full`) `/tmp`, and every later run that finds the skill there loads what they wrote.

## Media

- **The provider gets pixels from file reads, operator messages and MCP tools, and PDF contents, credentials included, unscrubbed.**
- For Linux runs outside containers, agent6 copies each saved command stream to a folder the run's commands share.
  Under `partial` and `none`, every other process of your user can read, change and remove a copy.

## Host-side subprocess allowlist

Every child process whose argv depends on model output runs through `run_in_jail`, `spawn_in_jail` or the prepared `JailSession` supervisor channel.
Two data arguments are the exceptions: a machine's `notify` message and the `claude --model` id.
A fixed set of modules also shells out directly, each with fixed argv; `tests/security/test_subprocess_allowlist.py` pins the file list.

<details markdown="1">
<summary>Allowed host-side subprocesses by module</summary>

| Module | Starts |
|---|---|
| `app/machine/agent.py` | `python -m agent6.ui.cli.machine_agent` for each agent state |
| `app/notify_hook.py` | your `[notify].on_event` command |
| `providers/claude_code.py`, `providers/claude_code_session.py` | the Claude Code binary you connected; `claude --model` takes the model id the run's model writes in a `parallel` spec, which starts with a letter, holds only letters, digits, `.`, `-` and `_`, and is at most 42 characters long |
| `providers/token_command.py` | the `[providers.*].token_command` that mints a provider bearer |
| `sandbox/container.py` | `ps` and `inspect` of the container runtime, the fixed installation bootstrap, and your [`container.start` and `container.stop`](config.md#container) commands |
| `sandbox/detect.py` | probes of the host's sandboxing capabilities |
| `sandbox/jail.py` | the jail launcher, and the plain spawn under `sandbox.isolation = "none"` |
| `sandbox/jail_network.py` | the [session network holder](architecture.md#session-network-holder) |
| `sandbox/jail_protocol.py` | nothing: its type annotations match the audit |
| `sandbox/jail_session.py` | the serving launcher at every local isolation level |
| `sessions/process.py` | `ps -p <pid>` on hosts without `/proc` (macOS) |
| `tools/session_search.py` | `rg` for a `read_session` query with `regex`, the model's pattern on a pipe |
| `ui/btw.py` | `agent6 ask`, detached, for `/btw` |
| `ui/cli/completions_cmd.py` | nothing: its one `subprocess.run` is text inside the xonsh completer script it emits |
| `ui/cli/connect_oauth.py` | the platform's URL opener (`xdg-open`, `open`) for a sign-in URL |
| `ui/cli/history_cmds.py` | `rg` for history search |
| `ui/cli/live.py` | `python -m agent6.ui.tui` behind the `--tui` of `run`, `plan`, `resume` and `fork` |
| `ui/cli/plan_watch.py` | `$EDITOR` for plan editing |
| `ui/cli/sessions_cmds.py` | `git diff` for `sessions diff`, and your pager for its output |
| `ui/cli/system_cmds.py` | `cp`, `rm` and `apparmor_parser` via sudo for `agent6 system apparmor` |
| `ui/notify.py` | `notify-send`, which has no stdin mode: a machine `notify` message is one data argument after `--` |
| `ui/spawn.py` | agent6 itself, for the front-ends and a run's children |
| `ui/tui/clipboard.py` | `tmux load-buffer -w -` with fixed argv and the copied transcript text on stdin |
| `ui/tui/conversation.py` | your `$PAGER`, with transcript text on stdin |
| `vcs/git/policy.py` | agent6's own [git](#git) and its fixed `/bin/sh` scripts on a repository's own files; a commit message holds model text and reaches `git commit-tree` on stdin, never in argv |
| `vcs/gitoxide/helper.py` | the agent6-gitoxide helper, with no argument and an empty environment |

</details>

## Known limitations

- A budget cap bounds the next call, not the bill.
- No claim about timing, cache, or speculative side channels.
- Supply chain: pin your install.
- Source highlighting loads grammars only from the language pack's default cache and never reads a `language-pack.toml` in the checkout, so a checkout cannot name a native library for the web UI's process to load (GHSA-2r66-mx56-cpj6).
- `agent6 exec` writes the terminal unscrubbed, so `agent6 exec cat FILE` prints whatever control sequences a model-written file holds.
- A mask hides a path, not content already in git: `git show HEAD:<file>` and child or machine clones have tracked bytes.
- A driver written into `.git/config` between agent6's listing of drivers and its git command runs where that git runs, and in a reviewed submodule that can be the host.
- Where commands can write `.git`, they can link its object store to another repository on the machine.
  A **Fetch** on the Git page then sends the remote the ancestors of any commit of that repository that a branch names, and the remote can copy an object of that repository into the project if it knows the object's id and exact size.
- Under `backend = "claude_code"` the model runs inside the operator's installed Claude Code binary, unjailed, as the operator, with every built-in tool off.
  Claude Code applies managed settings.
  It adds the account email to the first user message of every conversation and has no switch for it.
  agent6 scrubs the email only from returned text, never from tool inputs.
- In a devcontainer the state base is lost on rebuild.
- In a Docker or Podman container with default flags, `full` `sandbox.isolation` is unavailable (measured 2026-12-25 with Docker 29.1.3 and Podman 5.7.0).

These `--security-opt` flags allow `full`:

| Engine | Flags |
|---|---|
| Docker | `seccomp=unconfined`, `apparmor=unconfined` and `systempaths=unconfined`, all three |
| rootful Podman | `apparmor=unconfined` and `'unmask=/proc/*'`, both |
| rootless Podman | `'unmask=/proc/*'` |
| Docker or rootful Podman on Ubuntu | also `agent6 system apparmor install` on the host, or `kernel.apparmor_restrict_unprivileged_userns` at 0 |

Each flag turns off a protection of the container for every process in it.

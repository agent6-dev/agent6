# agent6

A coding agent with sandboxed commands, resumable sessions, and editable workflows.

<table>
  <tr>
    <td align="center" width="50%" valign="top">
      <a href="https://agent6.dev/screenshots/out/hero-tui.gif"><img src="https://agent6.dev/screenshots/out/hero-tui.gif" alt="Terminal UI: a command approved, the fix verified and committed, two children started and one sent a message"></a>
      <br><sub><b>agent6 tui</b><br>terminal interface</sub>
    </td>
    <td align="center" width="50%" valign="top">
      <a href="https://agent6.dev/screenshots/out/hero-web.gif"><img src="https://agent6.dev/screenshots/out/hero-web.gif" alt="Web UI: a session, a Markdown page ticked and edited, an HTML page previewed with scripts off, a commit, and a review's findings"></a>
      <br><sub><b>agent6 web</b><br>browser interface for desktop or phone</sub>
    </td>
  </tr>
</table>

## [Installation][installation]

Sandboxing supports **Linux on x86_64 and aarch64**; macOS runs without it, and Windows users should use WSL.

Install from [PyPI](https://pypi.org/project/agent6) with [uv](https://docs.astral.sh/uv/getting-started/installation/) or [pipx](https://pipx.pypa.io/stable/how-to/install-pipx.html), then connect a provider and select a model:

```sh
uv tool install agent6      # or pipx install agent6
agent6 connect              # configure a provider
agent6 model default        # choose the default model if you skipped the prompt
```

`agent6 completions` installs tab completion for your shell.

## [Features][features]

- **Sandbox:** commands run in a [sandbox](#security), and you set file and network access
- **Web UI for desktop or mobile:** start and steer runs, read diffs, edit files, commit, and fetch pull requests
- **Parallel runs:** a run can start children in clones and keep working
- **Review:** a panel of models reads the diff, and you set whether a blocking finding stops the merge
- **Metric:** a run can track a number from your own command, such as benchmark runtime
- **Resume and verify:** sessions resume or fork from an earlier turn, and a result your verify command did not cover is marked unverified
- **Workflows as state machines:** steps in [TOML][state-machines] that you write, or that agent6 drafts for you to review
- **Models:** hosted, local or a subscription, chosen per role
- **Project rules:** it follows `AGENTS.md` and [SKILL.md packs][skills]; [MCP servers][mcp] stay off until you turn them on
- **Privacy:** no telemetry unless you [export it][telemetry], and no automatic updates

Also available as a [streaming CLI][cli-demo] and through [ACP editor integration][acp].

## [Usage][usage]

```sh
cd your-repo
agent6 tui     # terminal interface
agent6 web     # browser interface
```

Or run one task from the shell:

```sh
agent6 check                # check configuration and sandbox support
agent6 run "your task here"
```

- **Checkout:** `agent6 run` edits your current checkout.
- **Commits:** agent6 records edits on `agent6/<id>` without moving your branch or changing your index.
- **Separate checkout:** `agent6 run --worktree "your task"` starts from committed HEAD without copying uncommitted changes or untracked dependencies.

Commands run without asking in a `full` sandbox, and ask elsewhere.
After the task finishes, enter another instruction or type `/exit`.

Inspect the latest session, then merge its recorded changes when ready:

```sh
agent6 sessions show        # status and verification result
agent6 sessions diff        # recorded changes
agent6 sessions merge       # merge into the run's starting branch
```

Other commands:

| Command | Purpose |
| --- | --- |
| `agent6 plan "task"` | plan a change; `agent6 run --from <plan-id>` carries it out |
| `agent6 ask "question"` | ask about the repository |
| `agent6 attach <id>` | follow a live session |
| `agent6 steer <id> "instruction"` | direct the next steps |
| `agent6 stop <id> --after-turn` | stop after the current turn |
| `agent6 resume <id>` | continue an interrupted run |
| `agent6 fork <id> --at-turn 7` | fork a coding run from an earlier turn into a separate worktree |

To give a finished run more work, use `agent6 resume <id> --steer "next task"`.

## [Providers][providers]

- **API:** Use `agent6 connect` for Anthropic or any OpenAI-compatible endpoint, including OpenAI, OpenRouter, Ollama, vLLM, llama.cpp, and LM Studio.
- **Other options:** Use the Responses API (`providers.<name>.backend = "responses"`) or sign in at a [configured OAuth issuer][oauth].
- **ChatGPT:** `agent6 connect chatgpt` uses your subscription.
- **Claude:** `agent6 connect claude` uses your installed, signed-in Claude Code binary.

## [Configuration][configuration]

`agent6 config show` prints effective settings and where each value came from.
Changes are global unless you add `--repo` for a repository override, for example:

```sh
agent6 config set --repo harness.verify.command '["uv", "run", "pytest"]'
```

To [measure one run](https://agent6.dev/usage/#measure-a-run), pass `--metric 'minimize -- python3 bench.py'` to `agent6 run`.

The worker, planner, reviewer, helper, and any role you add inherit each unset key from the required `models.default`.
Session records identify who made each model call by its [actor](https://agent6.dev/usage/#model-call-actors).
[Budgets][budgets] limit spending, tokens for unpriced calls, and supported subscription usage.

## [Security][security]

agent6 confines only the model's commands: in a jail on your host under `full` and `partial` isolation, or inside the dev container you select; the agent6 process stays trusted, holds your provider credentials, and connects to your configured providers.
The repository stays at its real path, and the jail sees your system toolchains and `~/.local/bin` read-only.

`sandbox.isolation` names the command mode; `auto`, the default, picks the strongest of `full`, `partial` and `none` the host allows and warns when it falls back:

- `full`: commands cannot read your provider keys or the secrets file, `.git` is read-only to them (`sandbox.protect_git = "auto"`, `git.control = "agent6"`), and they get a private network (`sandbox.network = "auto"`).
- `partial`: commands cannot read your keys or the secrets file unless a path you grant contains it, but they share agent6's network and can write `.git`.
- `none`: no confinement.
- `container`: commands run inside the dev container that mounts your workspace, found by its labels or named in `[container]`; the runtime is the boundary, and agent6 adds no confinement there.

Commands run without asking where the sandbox gives them a private filesystem and network (`full`), and ask elsewhere (`sandbox.run_commands = "auto"`).
agent6's own git never pushes, rewrites history or runs `reset --hard`, and no config key turns that on.
`agent6 check sandbox` shows the effective file and command boundaries, network and approval settings, and live probe results.

### Running agent6 itself in Docker or Podman

- Docker and Podman give `partial` by default; the [flags that allow `full`](https://agent6.dev/security/#known-limitations) differ by engine.

On Ubuntu, `full` under Docker also needs the host to allow the jail launcher to use unprivileged user namespaces ([Installation][installation]).

[acp]: https://agent6.dev/acp/
[budgets]: https://agent6.dev/config/#budget
[cli-demo]: https://agent6.dev/screenshots/out/hero-cli.gif "A run fixes a failing test and reads its score, the count of passing tests"
[configuration]: https://agent6.dev/config/
[features]: https://agent6.dev/#features
[installation]: https://agent6.dev/installation/
[mcp]: https://agent6.dev/mcp/
[oauth]: https://agent6.dev/config/#configured-oauth
[providers]: https://agent6.dev/providers/
[security]: https://agent6.dev/security/
[skills]: https://agent6.dev/config/#skills
[state-machines]: https://agent6.dev/state-machines/
[telemetry]: https://agent6.dev/cli/#telemetry-export
[usage]: https://agent6.dev/usage/

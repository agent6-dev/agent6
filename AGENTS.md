# agent6

- Each sentence has one home: a principle here, a decision in `DECISIONS.md`, how something works in `docs/`, why the code is the way it is in a comment, why a change was made in the commit message.
- The operator curates `DECISIONS.md` for agents to use.
  Read it at the start of a session.
- Two registers stay distinct, each binding only itself: how we develop agent6, and how agent6 behaves.

## How we develop agent6

### Design principles

- We follow the **Zen of Python**.
- **Simplicity first.** Less code beats more: inline a one-caller helper, make a stateless class a function, drop pass-through wrappers.
  Every series leaves the shapes it touched simpler.
- **Rip out wrong shapes.** A rename replaces the old name everywhere in one change.
- **Right-shaped data.** Fix the shape first: settle config keys, schema and payload before implementing; fields set together live in one frozen type.
- **One obvious way.** One name per thing, one well-named command, one knob per behaviour, one mechanism per job, one owner per decision that every surface reads; duplicated code is cheaper than an abstraction with one caller.
  [`docs/glossary.md`](docs/glossary.md) defines the units of work.
- **Consistency.** One mental model per concept: learning one command teaches its siblings, and names put the subject first.
- **Least surprise.** A command does the expected thing.
- **The explanation is the test.** Explain a change in a sentence before writing it.
- **Ask when the task forks.** A behaviour tradeoff, a maybe-not-worth-it edge case, growing scope, several reasonable designs, a new dependency: a one-line question beats shipping the wrong or over-built thing.
  Act when these principles already decide.
  Rules bind exactly as written.
- **Touch only what the task needs.** Scope creep is a review blocker.
- **Fix the root cause.** Delete the wrong shape rather than guard it; a recurring problem has a systematic cause.
- **Explicit.** Defaults are real values `agent6 config show` prints with their origin; behaviour follows visible state; a guess is a key's default, which the user sees and can set; errors are loud.
- **Surfaces tell the truth.** Every surface shows state the system actually holds: a failed run reads failed, an error keeps its reason.
- **A surface shows state and actions.** One palette, one icon set and one heading form serve every screen; a design choice that only shows it could be made goes ([LLM UI Smells](https://gist.github.com/birep/bb865b2799d3f86d55fde62d7911afbb)).
- **State, not opinion.** agent6 sets, enforces and shows the state of the world; opinions come from the operator's instructions, the model chooses within what the operator set, and the harness never chooses for it.
- **Secure by default, degrade or refuse.** Every knob ships with a default that is reasonably safe, unsurprising and without friction for the common cases, and the operator loosens; an explicit setting agent6 cannot honor refuses, an implicit one degrades with a warning, and an explicit but discouraged widening (a path holding secrets) runs with a loud warning naming the cost.
  Default-deny beats blocklisting.
- **Pragmatic security.** No security theatre: one simple, well-defined threat model and boundary, applied consistently.
- **Use the platform's guard.** A mechanism the browser, the kernel, git or the standard library provides replaces one of ours.
- **Evidence over churn.** A change that could alter model behaviour joins the release candidate, which is measured once against recorded runs; a failed task is traced with one run without the suspected change.
  A change that only removes or simplifies needs no gain, only no measurable regression against the old best baseline.
- **Structures over scores.** Counts (lines, modules, graph edges) point at where to look.
- **Decompose proactively.** Split a module or a function that has grown past its original purpose or is responsible for too much and can be cleanly separated.

### Project conventions

- Every `.py` file starts with `from __future__ import annotations`.
- **Style**: the select list in `pyproject.toml` is the rule set; docstrings in the Google shape, types in the annotations; a comment is one line.
- **Typing**: pydantic v2 at trust boundaries; everywhere else, `@dataclass(frozen=True, slots=True)`.
- **Imports**: absolute only: `from agent6.pkg import module`, then `module.name`.
- **Errors**: fail loudly, through a custom exception class per subsystem; every `except` names what it catches.
- **A new runtime dependency is discussed first.**
- **Order-free lists stay sorted**, by Python's string order.
- **Keep docs in sync.** A change to architecture, config, the security model or state machines updates the matching file.

### Writing style

- Less is more everywhere: the shortest version that still carries the point wins.
- The tree is the only context: write for someone holding the repo and nothing else.
- Lead with the point, in plain language (ISO 24495-1:2023) and everyday words.
- Plain punctuation: commas, colons, parentheses, periods.
  An overstuffed sentence loses a half or goes, never splits; an em dash marks one.
- Concrete over abstract: name the command, the field, the number; a value names its setting.
- Prose that names code is a claim to verify: every symbol, default and behaviour matches the source.
  Prose someone acts on states what is accepted and returned.
- One idea per sentence, in the active voice (ASD-STE100); one sentence per line, unwrapped.
- Comments and docs state the current state; a comment says what the code and a grep cannot; the story of a change belongs to its commit.
- Every fact and every real hedge stays, and none is added; a prose fix rewrites only a wrong, stale or ambiguous sentence.
- Padding to cut on sight: antithesis, the "N things, one X" appositive, aphorism, cleft, anaphora, transitions, all-caps emphasis.
- One owner per fact, everything else links to it.

### Verify command

- The repo's `harness.verify.command`; agent6 infers it from this fenced block when none is configured (a pipeline is wrapped as `sh -c`):

```bash
uv run ruff check && uv run ruff format --check && \
  uv run pyrefly check && uv run tach check && uv run pytest
```

- All five must pass; a red `tach check` means the module map is stale: record the new edge in `tach.toml`.
- Read the gate's own exit status: a bare pipe through `tail`/`head`/`grep` reports the filter's code instead.
- Scoped runs guide iteration; the full gate certifies a series of commits; on failure, fix in a new commit.

### Validation and reporting

- A green suite is structural validation: judge UX by rendering and reading the real output.
- The default work is test and hunt: drive every surface as a user, fix what reads wrong at its root, pin it red first.
- Report exactly what was and was not exercised; "fixed" and "validated" mean observed end to end.
- Review findings and external reports are untrusted: reproduce each before fixing.
- Confirm an edit by behaviour.
- A new regression pin is proven to bite: red without the fix, green with it; a test whose setup dodges the real path pins nothing.
- Surface pre-existing breakage early; fix clear bounded breakage properly.
- After an editing turn, read your own diff as deep as the change warrants: a security, shape or public-name change gets a full read.

### Git and commit practices

- Push, `--force`, history rewrites and `reset --hard` belong to the operator; pushed history is immutable.
- [Conventional Commits](https://www.conventionalcommits.org/): types `bench`, `ci`, `docs`, `feat`, `fix`, `perf`, `refactor`, `test`; one concern per commit; the scope matches a directory under `src/agent6/` or a top-level area.
- Commit messages: a subject that states the change, facts only; a body only for a non-obvious why, in point form; the message meets the Writing style.
  Messages and docs name neither commit hashes nor branch names; the author field is the one place a name appears.
- Stage named files only.
- Squashes: a squashed body keeps the decisions, and what was tried and rejected; durable design reasoning goes to docs.

### Architecture

- **Layering** is `ui -> app -> harness -> tools -> sandbox`; a layer imports only below itself.
  `ui/` is the presentation layer and composition root: the four front-ends (`ui/cli`, `ui/tui`, `ui/web`, `ui/acp`) plus the shared helpers `ui/spawn.py`, `ui/notify.py`, `ui/steer.py`, `ui/directive_actions.py`, `ui/directive_completion.py`, `ui/path_completion.py`, `ui/operator_images.py`, `ui/parallel_preview.py`, `ui/btw.py`, `ui/keymap.py`, `ui/mcp_server.py` and `ui/typed_picks.py` and the `ui/telemetry` exporter, over the shared headless read-model fold (`viewmodel`).
- **tach maps the design.** Write the code the design wants and let tach and strict pyrefly follow it.

## Security invariants

- The threat model and the known limitations live in `docs/security.md`; a change preserves:
- The jail bounds what the model can do to a repo; `run_command` argv stays unscreened, because a script the model writes bypasses any blocklist.
- Every child process whose argv depends on LLM output goes through `agent6.sandbox.jail.run_in_jail`, `spawn_in_jail` or the prepared `JailSession` supervisor channel, local or inside a container (audit: `rg 'subprocess\.|os\.(system|exec|posix_spawn)' src/agent6/`).
  Two documented data arguments are the only exceptions: the `notify-send` text and the `claude --model` id, which starts with a letter and holds only letters, digits, `.`, `-` and `_`.
  A module shelling out with fixed argv from operator input may call `subprocess` directly; that allowlist lives in `docs/security.md`, pinned by `tests/security/test_subprocess_allowlist.py`.
- Adding a tool (`tools/schema.py`), loosening a security default, or dialling a host not derived from a provider `base_url` each require a `Security review note:` in the commit message.
- Secrets (provider API keys, `$XDG_CONFIG_HOME/agent6/secrets.toml`) stay `0600`: out of `config show`, out of transcripts, out of the `full` jail.
  `pack` carries a private copy in the workspace's hidden, gitignored `.agent6/`; `unpack` recreates it as the importing user.
- The LLM tool surface is the fixed set in `src/agent6/tools/schema.py`, plus configured MCP tools when `mcp.enabled` is set and the provider's hosted web search when `providers.<name>.web_search` is set (both default off).
  Only ACP sessions take editor stdio servers, with `mcp.enabled` and `mcp.acp_stdio_servers` both on (default off).
  Their programs start before tool approval under the run's isolation, unconfined at `none` and skipped at `container`.
  Editor HTTP servers require `mcp.enabled` and `mcp.acp_http_servers` (default off) at launch, session setup and execution.
  Discovery contacts the editor's endpoint from the host before tool approval, without the operator's credentials, environment proxies or redirects.
  Plain HTTP exposes the editor's headers and tool traffic on the network path.
- Config is secure by default: every field has a default, security-sensitive ones default safe, and `agent6 config show` audits every leaf.
  `Config` stays `extra="forbid", frozen=True`; push, force and history rewrites have no knob at all.
  Loosening a security default gets the same scrutiny as adding a tool.
- `agent6 connect` executes nothing a remote returns (OAuth/paste only).
- Running as root takes an explicit opt-in (`--allow-root` / `AGENT6_ALLOW_ROOT=1`); the jail is the boundary.
- A run from an agent6 installed inside its workspace takes an explicit opt-in (`--allow-workspace-install` / `AGENT6_ALLOW_WORKSPACE_INSTALL=1`): a jailed command can rewrite that install.
- `sandbox.network` bounds what a jailed command reaches; the agent process's own egress is unbounded, and the docs say so.
- The `agent6-jail` Rust binary is part of the security boundary: a change to `src/agent6/jail/src/main.rs` or any file under `src/agent6/jail/src/linux/` carries a review note covering mount points, Landlock rules, seccomp syscalls, and `/dev` nodes exposed.

# Usage

After [installation](installation.md), choose how to work:

- `agent6 tui` opens the full-screen hub in this terminal ([Terminal UI](terminal.md))
- `agent6 web` serves the browser UI on 127.0.0.1:7658, behind a secret it prints ([Web UI](web.md))
- `agent6 run "your task"` starts a run in your shell ([commands and flags](cli.md))
- `agent6 acp` speaks the Agent Client Protocol to an editor ([Editor integration](acp.md))

`agent6 config show` prints every effective value with the layer that set it; the [configuration reference](config.md) documents each field.

## Connect a provider

Pick a [provider template](config.md#provider-templates) or name your own [endpoint](config.md#providersname).

```sh
agent6 connect                       # pick a name and set up credentials
agent6 check                         # check the configuration and the provider credentials
agent6 model                         # the role assignments
```

An API key lands in `~/.config/agent6/secrets.toml` (mode `0600`), shared across every repository.
`connect` prompts locally and executes nothing a remote returns.
On a terminal it ends by offering the default model when none is set, so `agent6 model default` is the second command only off a terminal or when you skip the pick.
For subscriptions, use [`agent6 connect chatgpt`](providers.md#chatgpt-subscription) or, with your installed, signed-in Claude Code binary, [`agent6 connect claude`](providers.md#claude-code-subscription).

`connect --status`, sign-in flows and `--logout`: [Connect and sign in](providers.md#connect-and-sign-in).

Every model call requires `[models.default]` with `model = "provider/model"`.

```sh
agent6 model default anthropic/claude-sonnet-5-6
agent6 model helper anthropic/claude-haiku-5-5
agent6 model all openrouter/moonshotai/kimi-k2.6   # write the five built-in roles
```

`agent6 model` writes to the global config; `--repo` selects the repository layer.
The roles and what uses each: [`[models.<role>]`](config.md#modelsrole).

Set a stdio server's keys or sign in to a `url` server: [MCP](mcp.md#sign-in-to-a-server).
`providers.<name>.web_search = true` offers the provider's own hosted web search on the worker's run and ask turns.

### Model call actors

A role selects model settings; `actor` tells you who made a call with them.
The actor is the calling role, optionally followed by `:` and a detail:

- `worker` runs the coding turn; `worker:squash` drafts a squash commit message.
- `helper:verify_inferer` infers a verification command; `helper:summarizer` writes helper summaries and gists.
- A panel review child calls as `reviewer:<focus>`; a review child with no actor specified calls as `reviewer`.
- `reviewer:recap` reviews a finished session's record for `agent6 sessions review ID`.

Read `actor` on `model.*` and `provider.request` journal events and on provider transcripts.

## Your first run

```sh
cd your-repo
agent6 run "your task here"
```

agent6 edits your working tree and commits each editing turn to the run's own chain (an `agent6/<id>` branch by default).
Your branch, HEAD and index stay untouched until you merge the work with [`sessions merge`](cli.md#inspect-and-merge-a-session) or [`git.auto_merge`](config.md#git) merges it for you.
For a separate checkout, use [`agent6 run --worktree "your task"`](#worktrees-and-parallel-attempts).

Files the run creates belong to it.
For uncommitted changes to tracked files, [`git.dirty_tree`](config.md#git) decides.

During the run:

- commands run unasked under `full` isolation with a private network and ask for approval elsewhere (`sandbox.run_commands = "auto"`): allow one call or the whole session
  Under `full` isolation with `sandbox.protect_workspace = "auto"`, `ask` and `plan` commands cannot write to the workspace (tools that cache or build there fail unless pointed at `/tmp`) except in executions with a worktree setup command to run.
- `/task <text>` queues work after the opening job, even if the model added no subtasks
- the run ends when the model finishes the work, the operator stops it (`agent6 stop ID`) or a ceiling (budget, turns) stops it
- at a terminal it then asks for the next input: type to continue, `/exit` to finish
    - at `next`, `/task <text>` resumes the run and adds the work to its task list
- `agent6 resume ID --steer "<what to do next>"` continues a run that ended by `finish_session`

```sh
agent6 plan "refactor the config loader"      # no edit tools; run --from ID executes it
agent6 plan show ID                          # print the plan
agent6 plan edit ID                          # open plan.md in $EDITOR (answer its open questions)
agent6 resume ID --steer "answered"          # the planner re-reads and revises
agent6 ask "how does the task-graph curator work?"
```

`ask` runs in any directory; `run` and `plan` need a git repository.

## Files and images in a message

In the TUI or web composer, type `@` and part of a filename to see up to eight matching paths.
Paths are relative to the session's workspace, or to the repository for new work.

Choosing `src/parser.py` replaces `@par` with `src/parser.py`.
If you send `@par` without choosing a path, it stays as typed.
Neither spelling copies file contents into the message.
The model reads the file itself if needed.

Send images with a task or instruction from the [web](web.md#pages) or [editor](acp.md#images-in-a-prompt), or from the command line with [run or plan](cli.md#run-options) or [ask](cli.md#ask-options).

- a message carries at most four images: static PNG, JPEG, GIF or WebP, each at most 2 MiB and 8,000 pixels per side, 4 MiB together
- the message's text names each image, as `[image image/png, 34 KiB, sha256 1a2b3c4d5e6f]`; the journal, `sessions transcript` and every conversation view show that label
- the TUI and every CLI command other than `run`, `plan` and `ask` send no image: name the file's path and the model reads it with `read_file`, from the workspace or from a folder in `sandbox.extra_read_paths`

## Follow and steer a run

See [Command line](cli.md#follow-and-steer-a-run) to follow a run or send an instruction from a script.
[Slash commands](slash-commands.md) lists what each composer accepts and what `agent6 steer` refuses.
The run reads the instruction at its next turn boundary.
If the run ends first, `agent6 resume ID` delivers queued instructions in order before the `--steer` text.

While a steer waits on disk, `sessions show`, the TUI header and the web session status show `steer queued, not yet delivered` with its text and the count waiting behind it.
`abort` requests an immediate stop without taking a steer slot.

A session's usage covers the whole session, in dollars or in plan points, and in both for a run that spent both (`1pt + $0.03`); `sessions list`, `sessions show` and a ranking's table print the same figure.

`/undo` takes back the last message and creates an unstarted fork in the same checkout.
Continue with `agent6 resume <fork> --steer "<the message, edited>"`.

`agent6 stop ID` requests a stop for the session and its live descendants, including reviewers behind a worker that already ended.
`--after-turn` asks each run to stop at the turn boundary, so the current turn can still finish normally.

A change of model or effort in a running session applies before the next model call; its children and background commands go on.
A new model reads the history without a cache, after the step that compaction.cold_start names.

## Answer questions and approvals

To answer an approval or a question, use [agent6 answer](cli.md#answer-questions-and-approvals) or the prompt in your front end.
An approval also takes its offered label, for example "allow all".
Questions stay pending until answered or closed.
A waiting question pauses the session that asked it.
A message to that session waits behind the question and never answers it.
A queued question or one from an earlier execution does not pause the run.
An answer to a queued question reaches the run at its next turn.
With [`harness.parallel.parent_answers = true`](config.md#harnessparallel), a question a child asks goes to its parent's model, which answers with `answer_child`; you can still answer first, and an approval always comes to you.
Until it has an answer, the lists of open questions show it under the child's ID.

An unsent answer is a draft.
The run never reads a draft.
Continue a draft in the [terminal UI](terminal.md#conversation), in the [web UI](web.md#pages) or on the [command line](cli.md#answer-questions-and-approvals).
[Editor buttons](acp.md#approvals) answer immediately.

Every front-end answers a prompt by writing one file in the session directory, and so can a script.

## Resume and fork

```sh
agent6 resume ID           # continue from the last snapshot; --force past a diverged chain or run branch
agent6 fork ID --at-turn 7 # a new run from turn 7; --steer seeds it, --no-run only creates it
```

State is snapshotted before each model call and checkpointed per turn.
A resume starts with a fresh budget.

- `--at-turn 0` on a run that is itself a fork picks the seed it started from, before anything it did; the fork line says so
- after the run's work is merged, a resume continues from the checkout's HEAD if HEAD contains that merge: the run's next commits, `sessions diff` and its next merge then hold only the new work
- a `sessions merge` that conflicts names `agent6 resume ID --merge <branch>` for a run with its own worktree: the resume merges the branch into the run's work there and leaves conflict markers for the run to resolve before the next `sessions merge`
- a new untracked file is left out of the run's commits as yours, unless the last execution died mid-turn (a kill, a crash): a command of that turn may have written it, so the run keeps it, and the resume names up to four files either way

Every end has one reason and a headline every surface shows; [Exit codes and end reasons](cli.md#exit-codes-and-end-reasons) lists them with the exit codes scripts branch on.
A transient provider error (a 5xx, a 429, a dropped connection) is retried up to 30 times, with about ten minutes of backoff in all, before the run ends `failed · provider error`.

A run whose worker exited without recording an end reads `dead`, for example after SIGKILL or a machine crash.
`agent6 resume ID` continues it from its last snapshot, and `agent6 sessions show ID` prints that command.

## AGENTS.md

- A run puts every `AGENTS.md` from the git root through its working directory in its system prompt, root first.
- When `read_file`, `apply_edit` or `apply_patch` first touches a folder below the working directory, each `AGENTS.md` between the two is added to the end of that tool's result, once per run.
- The verify and setup commands come from the `AGENTS.md` nearest the working directory that states one; the run's notice and `agent6 check verify` name that file.

Write review rules in `AGENTS.md`.
Code reviews read `AGENTS.md` from the reviewed base tree, from the repository root through the working directory.
The combined rule text must fit within 64 KiB of UTF-8 bytes; an oversized set refuses the review rather than supplying a prefix.

## Verification

The verify command is the success gate.

- Pin one with `harness.verify.command` or `agent6 init`; with `"auto"`, the default, each run infers one and prints it, or runs gateless when nothing is inferable.
- `harness.verify.command = []` runs gateless: nothing is inferred or adopted.
- By default (`models.default.verify = "never"`), the model starts the gate with `run_verify_command`.
  If the model skips a configured gate, `finish_session` can read `finished · unverified` and [exit 0](cli.md#exit-codes-and-end-reasons).
- `models.default.verify = "finish"` asks the harness to run the gate at finish if the tree has no verdict.
  `"turn"` also runs it after edits that no verdict covers.
- [`[harness.verify]`](config.md#harnessverify) has the other gate settings.

With `harness.verify.command = "auto"`, each run takes the first command it finds, in this order, and prints it:

1. The `## Verify command` fenced block or inline `Verify:` line of the AGENTS.md nearest the working directory, from the git root down.
2. A `verify.sh` at the repository root.
3. The repository's manifests and loose `test_*.py` files.
4. A model call over those manifests.

AGENTS.md commands run joined with `&&`, one per line; a multiline `for` or `if` is not supported.
`harness.verify.timeout_s` limits each gate call, including a retry.

## Measure a run

Give one run a score to improve, independent of its verify gate and any standing goal:

```sh
agent6 run --metric 'minimize -- python3 elapsed.py' "Reduce elapsed time"
agent6 run --metric "maximize 'score: ([0-9.]+)' target 8 -- python3 bench.py" "Improve the score"
```

The flag and the live `/metric` slash command take the same spec: `maximize|minimize ["capture pattern"] [target NUMBER] -- command`.
Quote the whole spec on the command line so the shell passes one argument.
With a pattern, the first capture group supplies the score; without one, agent6 takes the last printed number from stdout followed by stderr.

- **Finish:** While more than a quarter of the budget remains, the metric can refuse a finish up to three times.
- **Plateau:** After at least five parsed readings, a tie with the prior best counts as a plateau.
  If the best has reached the target, a plateau can end the run at any budget.

`/metric` shows the applied setting; `/metric SPEC` replaces it at the next turn boundary and starts a new trend; `/metric off` retires it.

## Review and findings

`/review [TARGET]` works as a first message or a live steer, with no flags.
`/review` covers staged, unstaged and untracked changes against HEAD; a clean tree answers `no uncommitted changes to review` without calling the model.
`/review REF` reviews the ref's changes from its merge base with HEAD (`HEAD...REF`).
`/review A..B` compares the endpoints; `/review A...B` compares their merge base to B.
The argument always names the reviewed side: use `/review main...HEAD` for the current branch against main, or `/review SHA^..SHA` for one commit (a root commit uses the empty tree).

Start a review with `agent6 ask "/review main...HEAD"` (no edit tools) or `agent6 run "/review feature-x"` (allows fixes too): to record findings, first set `review.when` to a value other than its default (`"never"`).

A finding grounds on the path, side and lines it cites against the diff; an ungrounded finding is dropped.
Findings injected in an earlier round or execution neither repeat nor count toward a later panel's gate while the blob they cite is unchanged.

With `review.block_on = "none"`, a merge reports the open `block` count and proceeds.
With any other value, resolve every open `block` with a reason before merging.
Use the [web UI](web.md#session-view), [terminal UI](terminal.md#findings), [editor](acp.md#review-findings) or the commands below.

```bash
agent6 sessions findings ID                     # open findings and review version
agent6 sessions findings ID --all --json        # include resolved findings and action history
agent6 steer ID --finding FINDING_ID            # submit Fix to a live worker
agent6 steer ID --finding FINDING_ID --resume   # confirm Resume to fix for a stopped run
agent6 steer ID --finding A --finding B         # one steer carrying two findings
agent6 steer ID --all-findings                  # every open finding without a queued Fix
agent6 sessions resolve ID FINDING_ID --as fixed --reason "Reproduced and corrected"
agent6 sessions reopen ID FINDING_ID --reason "Still reproducible"
```

Resolve accepts `fixed`, `false_positive`, `intentional`, `wont_fix`, `duplicate`, or `pre_existing`.
`duplicate` also requires `--duplicate-of <another-finding-id>` in the same session.
Each action prints its request ID and resulting review version.
`--request-id <id>` retries that action without sending it twice; `--expected-version <n>` refuses a stale view instead of using the current version.

The merge note counts open findings by severity, for example `open findings: 2 block, 1 warn`.

`agent6 sessions receipt ID [--json]` reads testing, review, cache use and reversal evidence from the journal and manifest.
It makes no provider call and reruns no checks.
`Worker input cache` is cache-read tokens divided by fresh input, cache-read and cache-write tokens together.
[`execution.jobs`](formats.md#executionjobs) records `settled` only after the prepared supervisor confirms cleanup.

```sh
agent6 sessions review ID                    # read-only review of a finished run's record
```

Every `sessions review` is saved under `<state-dir>/reviews/`; the path prints on stderr.

## Worktrees and parallel attempts

`run --worktree`, a run-mode fork, each `--parallel` child and a run-mode machine state work in a worktree of their own.

- It starts with the repository's tracked files at the commit it was cut from: no uncommitted change, and nothing git does not track (`.venv`, `node_modules`, a build directory).
- `[git.worktree].setup_command` builds what is missing; it runs once in each new worktree, before the first turn:

    ```sh
    agent6 config set --repo git.worktree.setup_command '["uv", "sync"]'
    ```

`/parallel [SPEC --] TASK` runs a task in isolated children, including as the first prompt to `agent6 run`, through the same dispatch as `run --parallel SPEC TASK`.
Inspect the parent with `agent6 sessions list --children`, `agent6 sessions show <parent>` or `agent6 attach <parent>`.
To act on one running child, use `agent6 steer <child-id> "<message>"` or `agent6 stop <child-id>`.

`SPEC` is a comma-separated list of positive counts or `[EFFORT:]SELECTOR` entries, the same as `run --parallel`.
An exact role name (`default`, `worker`, `planner`, `reviewer`, `helper` or [a role you added](config.md#modelsrole)) selects that role's model, effort, temperature and settings together.
`provider/model` uses the worker's effort, temperature and settings, even for a model named like a role (`provider/reviewer`); in a session that runs as another role, `worker` is that role.
Prefix either selector, not a count, with `EFFORT:` to replace only that attempt's effort.
Claude Code refuses `off`; Anthropic models that use a thinking budget refuse `xhigh` and `max`.
The spec ends at a whitespace-delimited `--` token.
`/parallel 2 fix it` is refused: a task that starts with a number needs a spec before it, as in `/parallel 1 -- 2 fix it`.

```text
/parallel src/x.py: add a test
/parallel 2 -- fix the parser
/parallel worker,reviewer -- compare the designs
/parallel low:worker,max:p/org/m:free@high -- fix the parser
/parallel 2 -- task A /parallel 3 -- task B
```

With `git.control = "agent6"`, every entry merges a task once: one child's work is merged onto the run's chain, and several children on one task are attempts, of which the first-ranked merges.
`run --parallel` waits for its children without a model call of its own: [`harness.parallel.judges`](config.md#harnessparallel) rank several children, the first-ranked child follows this merge policy, and the run ends `finished · children ranked`.
Under agent6-owned git, the other children keep their branches, so `agent6 sessions merge <child> --into <branch>` merges one by hand.
`kept clone: <path>` names the checkout that holds any uncommitted edits, even when no commit was imported.
`3 files uncommitted, kept in its end tree (<ref>)` counts the files no commit of a child holds; `git show <ref>:<file>` prints one.

A `run --parallel` parent makes no model call of its own.
Use `agent6 resume ID --steer "..."` to continue it with the worker model from the parent's tree, including any merged child work.

By default, a top-level run's model can start children without an operator's slash command.
Set [`harness.parallel.tool = false`](config.md#harnessparallel) to withhold `parallel` and `steer_child`.
`steer_child` (`id`, `text`), offered with the `parallel` tool, sends an instruction to a running child or continues an unmerged child.
`answer_child` (`id`, `question`, `answers`), offered with them under `harness.parallel.parent_answers = true`, answers a question a child asked with `ask_user`.

## Compaction

**Clear a live conversation.** `/clear` drops earlier turns and summaries without a model call or a new session.
Start a new session for an empty conversation and task list, or use `/compact [focus]` to keep a summary.

**Clear between tasks.** Set `compaction.clear_at_task_start` to `queued` to clear before each task you queue with `/task`.

**Who compacts.** The threshold line at startup names `agent6` or `endpoint`.
With [Anthropic server compaction](providers.md#anthropic-messages), the endpoint clears old tool output and writes a signed summary.

**Tool output.** One result fits in 60,000 UTF-8 bytes (50,000 UTF-16 units on Claude Code).

**Size limits.** Above `compaction.drop_at_chars`, agent6 aims to cut tool output to half that limit.

**Request too long.** When the provider refuses a worker request for its length, agent6 reports `Request too long. Compacting once.`

**Resume with a cold cache.** A resume is cold if the provider or model differs from the last ordinary worker request in the journal.

**Compact before the prompt cache expires.** Set `providers.<name>.idle_compact_s` to a delay in seconds shorter than your endpoint's cache lifetime.
The thresholds and retention settings: [`[compaction]`](config.md#compaction).

## Carry your state with the workspace

Run `agent6 pack` before syncing a checkout to a devcontainer, remote-ssh host or new location.
It copies this home's state into `<project root>/.agent6/` and keeps it out of git through the repository's own exclude file (`.git/info/exclude`), unless git already ignores it; the project's `.gitignore` is never written.
Run `agent6 unpack` in the destination checkout to move the pack into that home's global directories and the state directory keyed to the new project root.

Use `agent6 pack --repo-config` to carry global settings in the repository config instead of exporting global config files.

**The pack contains credentials.** Use a trusted workspace sync and see [Secrets](security.md#secrets).

The pack contains:

- `pack.json`: version 1, UTC pack time, origin host, home, repo id and workspace, and each file's SHA256, UTC mtime and last shared hash.
- `config/`: global `config.toml`, `ui.toml` and `secrets.toml`, or only `secrets.toml` with `--repo-config`.
- `skills/`: installed skills and their install records from the data directory.
- `machines/`: installed machines and their install records from the data directory.
- `repo/`: the entire repository state directory, including repo config, sessions, asks, runs, memory and reviews, except top-level `decisions.md`, `locks/`, `pack-base.json` and `worktrees/`.

`unpack` uses a three-way rule per file: P is the pack's current hash, B is its recorded base hash (possibly null), and H is the home's hash (possibly absent).
Any conflict refuses the entire import with exit 2 before moving files.
Hand-merge the files or delete the side to replace, then rerun `agent6 unpack`.

For the pack the start check names, work in the directory that holds its `.agent6/`:

- For your own pack, run `agent6 unpack` and check the proposed installs before confirming.
- Delete a pack you did not make: remove only `pack.json`, `config/`, `machines/`, `repo/` and `skills/` from that `.agent6/`.

Check subfolders yourself, and outside trees before adding them to `sandbox.extra_read_paths`: the run looks for no pack in either.

For a devcontainer or remote-ssh round trip:

1. Run `agent6 pack` here.
2. Sync the workspace, including the hidden `.agent6/` directory, which git ignores.
3. After the sync, run `agent6 unpack` here as well, which removes your own pack.
4. Run `agent6 unpack` there and work.
5. Run `agent6 pack` there and sync the workspace back, then run `agent6 unpack` there to remove its own pack.
6. Run `agent6 unpack` here.

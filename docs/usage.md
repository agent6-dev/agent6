# Usage

After [installation](installation.md), choose how to work:

| Command | Interface |
|---|---|
| `agent6 tui` | [Full-screen terminal](terminal.md) |
| `agent6 web` | [Browser](web.md) at `127.0.0.1:7658` by default, with the secret agent6 prints |
| `agent6 run "your task"` | [Command line](cli.md) |
| `agent6 acp` | [Editor](acp.md) over the Agent Client Protocol |

## Connect a provider

```sh
agent6 connect    # choose a provider and set up credentials
agent6 check      # check config and credentials
agent6 model      # list role assignments
```

Choose a [template](config.md#provider-templates) or your own [endpoint](config.md#providersname).
For subscriptions, see [ChatGPT](providers.md#chatgpt-subscription) or [Claude Code](providers.md#claude-code-subscription).
`connect` prompts locally and executes nothing a remote returns.

On a terminal, `connect` offers a [default model](config.md#modelsrole) if you have none.
If you skip the choice or connect without a terminal, set one before running:

```sh
agent6 model default anthropic/claude-sonnet-5-6
```

See [sign-in and credential status](providers.md#connect-and-sign-in) and [config commands](cli.md#config-commands).

## Your first run

```sh
cd your-repo
agent6 run "your task here"
```

- By default, agent6 edits your working tree and commits each editing turn to its own `agent6/<id>` branch.
  Your branch, HEAD and index stay untouched until [you merge](cli.md#inspect-and-merge-a-session) or [`git.auto_merge`](config.md#git) merges for you.
- The run owns files it creates.
  [`git.dirty_tree`](config.md#git) governs uncommitted changes to tracked files.
  For a separate checkout, use [`--worktree`](#worktrees-and-parallel-attempts).
- With [`sandbox.run_commands = "auto"`](config.md#sandbox), commands ask for approval except under `full` isolation without the host network.
  Allow one call or the whole session.
- At the terminal's `next` prompt, type to continue or `/exit` to finish.

```sh
agent6 plan "refactor the config loader"     # plan without built-in edit tools
agent6 plan show ID                         # print the plan
agent6 plan edit ID                         # answer open questions in plan.md in $EDITOR
agent6 resume ID --steer "answered"         # ask the planner to revise
agent6 run --from ID                        # execute the plan
agent6 ask "how does the task-graph curator work?"  # answer without built-in edit tools
```

`run` and `plan` need a git repository, which [`--git-init`](cli.md#run-options) creates, but `ask` works anywhere.
Under `full` isolation, [`sandbox.protect_workspace = "auto"`](config.md#sandbox) makes the workspace read-only to `ask` and `plan` commands unless a worktree setup command has to run.
Point caches and builds at `/tmp`.

## Files and images in a message

Type `@` and part of a filename in the TUI or web composer for up to eight paths relative to the session's workspace (the repository for new work).
`@par` stays as typed unless you choose a replacement like `src/parser.py`.
Neither spelling copies file contents into the message.

| To send | Use |
|---|---|
| Images | [Web](web.md#pages), [editor](acp.md#images-in-a-prompt) or [`--image PATH`](cli.md#ask-options) on `run`, `plan` or `ask` |
| A path instead, including in the TUI | Name a file in the workspace or `sandbox.extra_read_paths` for the model to read with `read_file` |
| A PDF | Name its path instead of using `--image`: `read_file` accepts one PDF up to 10 MiB per turn and per request |

- Per message: up to four static PNG, JPEG, GIF or WebP images, 4 MiB total.
- Per image: up to 2 MiB and 8,000 pixels per side.
- In messages, the journal and transcripts: a label like `[image image/png, 34 KiB, sha256 1a2b3c4d5e6f]`.

## Follow and steer a run

Use [command-line controls](cli.md#follow-and-steer-a-run) or [slash commands](slash-commands.md).

| Action | Effect |
|---|---|
| Send an instruction | The run reads it at the next turn boundary. |
| Resume if the run ends first | `resume` delivers queued instructions in order before `--steer` text. |
| Check `sessions show`, the TUI header or web status | `steer queued, not yet delivered` shows the message and the count behind it. |
| `/task TEXT` at `next` | Resume and queue work after the opening job, even without subtasks. |
| `/undo` | Take back the last message and create an unstarted fork in the same checkout for `agent6 resume ID --steer "edited message"`. |
| Change model or effort | Apply the change before the next call without interrupting children or background commands. |
| `agent6 stop ID` | Stop the session and live descendants, including reviewers whose worker ended. |
| `agent6 stop ID --after-turn` | Let each current turn finish first. |

A new model reads history with a [cold cache](config.md#compaction).

## Answer questions and approvals

Use [`agent6 answer`](cli.md#answer-questions-and-approvals) or your front end's prompt.
An [approval](security.md#approvals) also takes its offered label, for example "allow all".
Starting a run on another run's `agent6/` branch asks for confirmation in the editor or at a terminal.

| Question | While unanswered |
|---|---|
| Waiting | Pauses the session that asked, including message delivery. |
| Queued or from an earlier execution | Does not pause the run. |
| From a child with [`harness.parallel.parent_answers = true`](config.md#harnessparallel) | You can answer under the child's ID; the parent model can too, except for opening parallel attempts. |

`answer_child` (`id`, `question_id`, `answers`), offered with `parallel` under `harness.parallel.parent_answers = true`, answers a question a child asked with `ask_user`.
A child's approvals always come to you.
Questions stay open until answered or closed.
A message never answers a waiting question.
An answer to a queued question reaches the run at its next turn.
The run never reads an unsent draft.
Continue a draft in the [terminal UI](terminal.md#conversation), [web UI](web.md#pages) or [command line](cli.md#answer-questions-and-approvals).
[Editor buttons](acp.md#approvals) answer immediately.

## Resume and fork

```sh
agent6 resume ID                       # last snapshot, fresh budget
agent6 resume ID --steer "next task"   # continue after finish_session
agent6 fork ID --at-turn 7             # start from turn 7, --steer seeds it, --no-run only creates it
```

agent6 saves a snapshot before each model call and a checkpoint per turn.

| Case | On resume or fork |
|---|---|
| Diverged chain or run branch | Use `resume --force` to continue. |
| HEAD contains the run's merge | Resume from HEAD so commits, `sessions diff` and the next merge cover only new work. |
| Merge conflict in a run with its own worktree | Follow the `agent6 resume ID --merge <branch>` prompt to leave conflict markers for the run to resolve before the next `sessions merge`. |
| New untracked files (resume names up to four) | agent6 leaves them out of commits unless the last execution died mid-turn and could have created them. |
| `dead` (worker exited without recording an end) | `sessions show` prints the resume command. |
| `fork --at-turn 0` on a fork | Start from that fork's seed, before its own work. |

Before ending with a [provider error](cli.md#exit-codes-and-end-reasons), agent6 retries transient errors (5xx, 429, dropped connection) up to 30 times, with about ten minutes of backoff in all.

## AGENTS.md

| When | Which `AGENTS.md` files |
|---|---|
| Start | The system prompt includes the file at the top of the workspace. |
| `read_file`, `apply_edit` or `apply_patch` first touches a subfolder | The tool appends each intervening file to its result, again on the next touch if compaction drops that result. |
| Infer verify or setup | The run names the nearest file that states the command. |
| Code review | Reviews read the same chain from the reviewed base tree. |

Above 64 KiB of combined UTF-8 rule text, agent6 refuses `/review` and skips in-loop reviews.

## Verification

Set [`harness.verify.command`](config.md#harnessverify) or use `agent6 init` to pin the success gate.
With `"auto"`, agent6 takes the first command whose program the sandbox can find:

1. The `## Verify command` fenced block or inline `Verify:` line in the nearest `AGENTS.md` that states one.
2. `verify.sh` in the working directory.
3. Manifests and loose `test_*.py` files there.
4. A model call over the manifests and `AGENTS.md`.

Use one command per line in the block.
agent6 joins lines with `&&` and cannot run a multiline `for` or `if`.
`agent6 check verify` shows the local inference and its source.
The run prints its choice or runs without a gate.

By default ([`models.default.verify = "never"`](config.md#modelsrole)), the model decides whether to call `run_verify_command`.
If it skips a configured gate, `finish_session` can read `finished · unverified` and [exit 0](cli.md#exit-codes-and-end-reasons).

## Measure a run

```sh
agent6 run --metric 'minimize -- python3 elapsed.py' "Reduce elapsed time"
```

The [metric](cli.md#metric-spec) scores the run independently of its verify gate and standing goal.

## Review and findings

```sh
agent6 ask "/review main...HEAD"   # review without built-in edit tools
agent6 run "/review feature-x"     # allow fixes too
```

Send `/review` as a first message or, for the session's own tree, a live steer.
`/review [TARGET]` records the panel's findings even with `review.when = "never"`.

| Target | Changes to review |
|---|---|
| None | Staged, unstaged and untracked changes against HEAD |
| None, clean tree | `no uncommitted changes to review` without a model call |
| `REF` | `HEAD...REF`, the ref's changes since the merge base with HEAD |
| `A..B` | B against A |
| `A...B` | B against the merge base of A and B, as in `main...HEAD` for the current branch against main |
| `SHA^..SHA` | One commit (a root commit uses the empty tree) |

- agent6 drops findings whose path, side or lines do not match the diff.
- While the cited blob stays unchanged, findings the model already received neither repeat nor count toward later panels' gates.
- With [`review.merge_repeats = true`](config.md#review), each group shows its highest severity and reviewer count.
  The transcript keeps the other reports under "Also reported" without changing status or blocking.
- Listings count open findings by severity.
  Resolve each open `block` with a reason before merging unless `review.block_on = "none"` (report only).
- Dispositions: `fixed`, `false_positive`, `intentional`, `wont_fix`, `duplicate` (name another finding in this session) or `pre_existing`.

Use the [finding commands](cli.md#review-findings), [web UI](web.md#session-view), [terminal UI](terminal.md#findings) or [editor](acp.md#review-findings).

A receipt reads testing, review, cache use and reversal evidence from the journal and manifest without calling a provider or rerunning checks.
`Worker input cache` divides cache-read tokens by fresh input, cache-read and cache-write tokens together.

## Worktrees and parallel attempts

Choose `agent6 run --worktree "your task"` for a separate checkout.
Run-mode forks, parallel work children and each agent or tool state of a machine with a run-mode agent state also get separate checkouts.

Only tracked files at the starting commit come along, without uncommitted changes.
[`git.worktree.setup_command`](config.md#gitworktree) runs once per new worktree before the first turn to build missing files:

```sh
agent6 config set --repo git.worktree.setup_command '["uv", "sync"]'
```

```sh
agent6 run --parallel 3 "fix the parser"       # three attempts at one task
agent6 sessions list --children                # also sessions show ID or attach ID on the parent
agent6 steer ID "message"                      # use a running child's ID, also for stop
agent6 sessions merge ID --into BRANCH         # merge another child by hand
```

[`/parallel` and `--parallel`](cli.md#parallel-spec) take the same selectors.
A `run --parallel` parent waits without a worker call unless you steer it.

| With `git.control = "agent6"` | Result |
|---|---|
| One child on a task | Its work merges onto the run's chain. |
| Several attempts | [Judges](config.md#harnessparallel) rank them for one merge. |
| Any attempt passed verification | Only a passing first-ranked attempt wins. |
| None passed | The first wins unless a gate failed or an attempt with [`verify`](config.md#modelsrole) set to `finish` or `turn` ended unverified. |
| Other children | Keep their branches. |
| `clone kept at child exit: <path>` | Held any uncommitted edits, even without an imported commit. |
| `3 files uncommitted, kept in its end tree (<ref>)` | Read a file no child commit holds with `git show <ref>:<file>`. |

After a merge and no steer, the parent ends with [`children_ranked`](cli.md#exit-codes-and-end-reasons).
`agent6 resume ID --steer "..."` continues from the parent's tree with the merged work.

## Compaction

| To | Use |
|---|---|
| Drop earlier turns and summaries without a model call or a new session | `/clear` |
| Keep a summary | `/compact [focus]` |
| Empty the conversation and task list | A new session |

The startup thresholds name who compacts: agent6 or the [endpoint](providers.md#anthropic-messages).
One tool result fits in 60,000 UTF-8 bytes (50,000 UTF-16 units on Claude Code).
When the provider refuses a worker request for length, agent6 reports `Request too long. Compacting once.`
See [compaction settings](config.md#compaction), [idle limits](config.md#providersname) and [how compaction works](architecture.md#compaction).

## Carry your state with the workspace

**The pack contains [credentials](security.md#secrets).**
Use a trusted sync to a devcontainer, remote host or new location.

1. Run `agent6 pack` to copy this home's state into `<project root>/.agent6/`.
2. Sync the workspace including `.agent6/`, which `pack` excludes through `.git/info/exclude` if needed, without changing `.gitignore`.
3. Run `agent6 unpack` at the destination to import into that home's global directories and the new workspace's state directory.
4. After syncing, remove the source's own pack with `agent6 unpack` there too.

| In the pack | Contents |
|---|---|
| `pack.json` | [Manifest fields](formats.md#packjson) |
| `config/` | Global `config.toml`, `ui.toml` and `secrets.toml` |
| `config/` with `agent6 pack --repo-config` | Only `secrets.toml`, with global settings in the repository config |
| `skills/`, `machines/` | Installed skills and machines with their install records |
| `repo/` | Repository state including config, sessions, asks, runs, memory and reviews, except top-level `decisions.md`, `locks/`, `pack-base.json` and `worktrees/` |

`unpack` uses a three-way rule per file.
Any conflict stops the whole import with exit 2 before moving files.
Hand-merge or delete the side to replace, then rerun `agent6 unpack`.

If a start refuses a pack, work in the directory that holds its `.agent6/`:

- For your own pack, run `agent6 unpack` and check the proposed installs before confirming.
- Delete a pack you did not make: remove only `pack.json`, `config/`, `machines/`, `repo/` and `skills/` from that `.agent6/`.

A start moves a pack to `.agent6/pack.invalid/` when a session or machine of the checkout is live or died without an end, even a pack you synced.
Delete the `pack.invalid` folder the warning names, finish the session (resume or remove dead sessions), then resync.

Check subfolders yourself, and outside trees before adding them to `sandbox.extra_read_paths`: the run checks neither for packs.

## Model call actors

A [role](config.md#modelsrole) selects settings and `actor` identifies the caller.
Read `actor` on provider transcripts and on `provider.request` and `model.*` journal events except `model.reasoning_starvation`.

- `helper:summarizer`: summaries and gists
- `helper:verify_inferer`: verify command inference
- `planner`: planning turn
- `reviewer:<focus>`: panel review child (`reviewer` without a specified actor)
- `reviewer:recap`: review of a finished session's record for `agent6 sessions review ID`
- `reviewer:repeats`: grouping of repeated findings (`review.merge_repeats`)
- `worker`: coding turn
- `worker:squash`: squash commit message

---
title: agent6
hide:
  - footer
  - navigation
  - toc
---

<nav class="a6-links" aria-label="Project links" markdown>
[Docs](installation.md)
[GitHub](https://github.com/agent6-dev/agent6)
[PyPI](https://pypi.org/project/agent6/)
</nav>

<div class="a6-hero" markdown>

# A coding agent you can walk away from.

Context switching is hard, and so is sitting through a long run to answer the next prompt.
I built agent6 so I can hand off a task and leave.
Its commands run in a sandbox with the access I set, so it does not stop to ask.
Its questions queue while it keeps working.
When I come back, the session, the diff and the review are waiting in the terminal, the browser, or on my phone.

```sh
uv tool install agent6
```

[Installation](installation.md) lists the requirements and the other ways to install.

</div>

<figure class="a6-sample">
<video controls muted playsinline preload="metadata" class="no-lightbox"
       poster="screenshots/out/web-task.png">
  <source src="screenshots/out/web-task.webm" type="video/webm">
  <track kind="chapters" srclang="en" src="screenshots/out/web-task.vtt">
  <a href="screenshots/out/web-task.webm">Watch the temperature fix</a>.
</video>
<figcaption>Watch agent6 fix the conversion from 212°F to 100°C.
Ask for a test at 32°F, read the session review and fork the run.</figcaption>
</figure>

<div class="a6-feature" markdown>
<div markdown>

## Set what it can touch

You set the files and the network that the model's commands can reach, and agent6 runs them in a Linux sandbox that applies both and hides agent6's secrets file.
By default, commands in that sandbox run without asking.
On a host that cannot provide it, agent6 warns and asks before each command.
[Security model](security.md)

</div>
<figure class="a6-sample" markdown>

```text
$ agent6 check sandbox
  commands:  auto-approved (sandbox.run_commands = auto)
  network:   session (sandbox.network = auto): the run's own network, no route off this machine
  jailed commands (run_command, the verify gate, the metric command):
    --           /  (empty except /proc, /dev and the paths below)
    rw           …/acme-temps  (workspace)
    rw           …/build-cache  (sandbox.extra_write_paths)
    --           …/config/agent6  (hidden)
    ro           …/datasets  (sandbox.extra_read_paths)
    ro  system   /usr
```

<figcaption markdown>`agent6 check sandbox`, trimmed: the approval and the network of commands, then the workspace, one folder granted for writing, agent6's hidden config folder and one folder granted for reading.</figcaption>
</figure>
</div>

<div class="a6-feature" markdown>
<div markdown>

## Leave it running

You answer a run's questions when you get to them, from the command line, the terminal UI, the browser UI or your editor.
The model can queue a question and keep working, or wait for your answer before it goes on.
[Answer questions](usage.md#answer-questions-and-approvals)

You cap what a run can use: budgets limit spending, tokens for unpriced calls and supported subscription usage, and a run stops at a cap.
[Budgets](config.md#budget)

You resume a session after a crash or an interruption: agent6 saves a snapshot before each model call, and `agent6 resume` continues from the last one.
[Resume a session](usage.md#resume-and-fork)

</div>
<figure class="a6-sample" markdown>

```text
$ agent6 run "round the results. ask if unsure, i'll answer when i'm back"
[agent6] question-1 queued: 'Round the results' — how should I round? I plan to round each…
  → apply_edit  temps.py
    └ 3 edits: replace, replace, replace
  verify: ✓ pass · 0.4s
  ● passed  Rounded all three conversion results to 2 decimal places in temps.py. Also fixed…
$ agent6 answer safe-valley-BW382Q --question question-1 "Round to whole numbers and fix the bug"
answered safe-valley-BW382Q question-1; saved: `agent6 resume safe-valley-BW382Q` delivers it
$ agent6 resume safe-valley-BW382Q
  ── question-1 answered: Round to whole numbers and fix the bug ──
  ● passed  Per your answer: rounding changed to whole numbers (round() with no ndigits) in…
```

<figcaption markdown>A run queues a question and finishes on its own choice; the answer reaches it on resume (trimmed).</figcaption>
</figure>
</div>

<div class="a6-feature" markdown>
<div markdown>

## Come back to it

You find the whole session on record: agent6 saves the conversation, the tool activity and Git checkpoints.
By default, a run commits to its own branch, where its diff waits until you merge it.
[Inspect and merge a session](cli.md#inspect-and-merge-a-session)

You get a review when reviews are on (`review.when`, off by default): a review panel reads the run's diff, and its findings wait with the session.
[Review and findings](usage.md#review-and-findings)

You try another direction from an earlier turn: `agent6 fork` copies the session at a saved turn and leaves the source unchanged.
[Fork a session](usage.md#resume-and-fork)

</div>
<figure class="a6-sample" markdown>

```text
$ agent6 fork rapid-hill-AW359B --at-turn 2 --no-run
[agent6] forked rapid-hill-AW359B@turn 2 -> vibrant-mesa-B4R9N8 …
[agent6] fork created (not started): vibrant-mesa-B4R9N8
  resume it with: agent6 resume vibrant-mesa-B4R9N8
```

<figcaption markdown>`agent6 fork` copies a session at its second turn (trimmed).</figcaption>
</figure>
</div>

<div class="a6-feature" markdown>
<div markdown>

## Workflows

You define a long-running job as a workflow: a TOML state machine you can edit, which combines agent runs, sandboxed commands, timed waits and branches.
A workflow comes with offline tests, crash recovery and replay from recorded results.
[Workflows](state-machines.md)

</div>
<figure class="a6-sample" markdown>

```toml
[states.verify]
kind = "tool"
command = ["python3", "scripts/verify.py"]
output = "check"
timeout_s = 120
on = { ok = "route", nonzero = "route", timeout = "giveup" }

[states.route]
kind = "branch"
when = [
  { if = "check.passed",             goto = "success" },
  { if = "attempts >= max_attempts", goto = "giveup"  },
  { else = true,                     goto = "bump"    },
]
```

<figcaption markdown>Two states of [`code-fixer.asm.toml`](state-machines.md#a-first-workflow): a command, then a branch on its result.</figcaption>
</figure>
</div>

<div class="a6-feature" markdown>
<div markdown>

## More

- **A model for each role:** the worker, the planner and the reviewer can use different [models and reasoning effort](config.md#modelsrole).
- **Parallel attempts:** `--parallel N` or a list of models runs [attempts in isolated clones](usage.md#worktrees-and-parallel-attempts), then ranks the results.
  When agent6 controls git, it merges the winner into the parent's chain; merging that work into your checkout branch is a separate step.
- **Terminal, browser and editor:** the [command line](cli.md), the [terminal UI](terminal.md), the [browser UI](web.md) and the [editor integration](acp.md) share the same engine and session records.
  The browser UI has a phone layout, and also shows the repository's commit graph, diffs and files with blame.
  [Watch a run in the terminal](screenshots/out/hero-cli.webm "A run fixes a failing test and reads its score, the count of passing tests")
- **Instructions, skills and MCP:** agent6 supports repository [`AGENTS.md`](usage.md#agentsmd) instructions, [SKILL.md packs](config.md#skills), [MCP servers](mcp.md), and background commands for development servers and watchers.
  A [pinned instruction](slash-commands.md) survives compaction, and [repository memory](config.md#harness) carries facts across runs.
- **Telemetry and updates:** no telemetry unless you [configure an export](cli.md#telemetry-export), and no automatic updates.

</div>
<figure class="a6-sample">
<video controls muted playsinline preload="metadata" class="no-lightbox"
       poster="screenshots/out/web-workflow.png">
  <source src="screenshots/out/web-workflow.webm" type="video/webm">
  <track kind="chapters" srclang="en" src="screenshots/out/web-workflow.vtt">
  <a href="screenshots/out/web-workflow.webm">Watch the three attempts</a>.
</video>
<figcaption>Follow three attempts at one task: steer one, stop another, read a review, and merge the result.</figcaption>
</figure>
</div>

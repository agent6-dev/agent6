---
title: agent6
hide:
  - toc
---

<div class="a6-hero" markdown>

# agent6

<p class="a6-tagline">A coding agent with sandboxed commands, resumable sessions, and editable workflows.</p>

</div>

<video controls muted playsinline preload="metadata" class="no-lightbox"
       poster="screenshots/out/web-workflow.png">
  <source src="screenshots/out/web-workflow.webm" type="video/webm">
  <track kind="chapters" srclang="en" src="screenshots/out/web-workflow.vtt">
  <a href="screenshots/out/web-workflow.webm">Watch the workflow demo</a>.
</video>

One run starts three children in the browser: steer one, stop one, switch sessions, read a review, merge.

Also available as a [streaming CLI](screenshots/out/hero-cli.webm "A run fixes a failing test and reads its score, the count of passing tests") and through [ACP editor integration](acp.md).

## Features

### Sandboxed commands

Runs the model's commands in a Linux sandbox with the file access you set.
Under `full` isolation, the jail also applies the network access you set and hides agent6's secrets file.
Under `partial`, commands can read the keys stored there if a granted path contains the file.
agent6 warns about that grant.
[Security model](security.md)

### Models and budgets

The worker, planner, and reviewer can use different models and reasoning effort.
Budgets limit spending, tokens for unpriced calls, and supported subscription usage.
[Budgets](config.md#budget)

### Queued questions

The model can queue a question and keep working, or wait for your answer before it goes on.
You answer from the CLI, terminal UI, browser UI, or editor.
[Answer questions](usage.md#answer-questions-and-approvals)

### Verification and review

The model can run a configured or inferred verification command; agent6 reports the result or marks the final tree unverified.
Reviews the diff with a panel of models you configure and keeps each finding open until you resolve it.
[Session findings](usage.md#review-and-findings)

### Resume and fork

Saves conversations, tool activity, and Git checkpoints so you can inspect, resume, or fork a session from an earlier turn.
Pinned instructions survive compaction; repository memory carries facts across runs.
[Session recovery](usage.md#resume-and-fork)

### Terminal, browser, and editor

The CLI, terminal UI, browser UI, and editor integration share the same engine and session records.
The browser also shows the repository's commit graph, diffs, and files with blame.
[Follow and steer a run](usage.md#follow-and-steer-a-run)

### Editable workflows

Defines long-running workflows in editable TOML state machines, combining agent runs, tool calls, waits, and branches with offline tests, crash recovery, and replay from recorded results.
[Agent state machines](state-machines.md)

### Parallel attempts

Runs attempts in isolated clones with `--parallel N` or a list of models, then ranks the results.
When agent6 controls git, it merges the winner into the parent's chain; merging that work into your checkout branch is a separate step.
[Parallel runs](architecture.md#parallel-runs)

### Instructions, skills, and MCP

Supports repository `AGENTS.md` instructions, SKILL.md packs, MCP servers, and background commands for development servers and watchers.
[Skills](config.md#skills)

No telemetry unless you [configure an export](cli.md#telemetry-export), and no automatic updates.

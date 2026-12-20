---
title: agent6
description: Check command access and spending limits, answer questions and review a parser fix before you merge it.
hide:
  - toc
---

<div class="a6-home" markdown>

# What agent6 can reach and spend

**Commands.** With `full` isolation on Linux, commands can't read agent6's keys or reach the internet by default.
agent6 itself contacts your model provider.

Run `agent6 check sandbox` before approving commands.
Linux can fall back to `partial` or `none`.
[macOS defaults to `none`](installation.md#platforms).
At either level, commands share your network.
Read `isolation:` and `network:` in your `agent6 check sandbox` output.
`[SKIP] jail_blocks_network` means the [network test](security.md#5-network) did not run.

**Git.** By default, agent6 edits your working tree but commits on a separate branch.
For the fix below, `git status` showed an unstaged change to `parser.py` and `agent6 sessions show` reported `passed · unmerged`.
The run's commits left the current branch and index untouched.

**Cost.** `agent6 config get budget.max_usd` showed `10.0  [default]`: $10 per execution for metered calls.
Calls in progress can exceed the limit.
[Subscription plans](config.md#budget) count separately in percentage points, unlimited by default.

## Try it

In a clean Git repository, [install agent6](installation.md) with uv, Python 3.13+ and Git 2.47+.

```sh
uv tool install agent6
agent6 connect
```

Choose a [provider](usage.md#connect-a-provider), sign in or enter a key if needed, then pick a default model.
In this example, a test fails because the parser rejects an empty port.

```sh
agent6 run "Fix the parser"
```

By default, agent6 asks before running commands.
You can approve one command or the whole session.

## Waiting and queued questions

The run queued "Update the examples?" and kept working.
It paused for "Default port?"

Run `agent6 web` in the same repository, sign in with the secret it prints and open **Questions**.
Type `9090` and wait for **Draft saved**.
In another terminal, `agent6 answer` lists `waiting` questions before `queued` ones and shows your draft:

```text
  1. Default port?
     draft: 9090
```

Select the question and press Enter to [send the draft](usage.md#answer-a-parked-prompt).
"Update the examples?" stayed open after the run ended.
If you reply then, the run reads your answer on resume.

To queue work yourself, send `/task Add a test` from the live run's page.
The new job waits for "Fix the parser" to pass.

## Review

At `next (/exit to finish):` type `/exit`.
Check the result and read the diff:

```sh
agent6 sessions show
agent6 sessions diff
```

`verify: green on the final tree` means the project's check passed on this change:

```diff
 def parse(port):
-    return int(port)
+    return int(port or 9090)
```

- `finished · unverified`: the project's check didn't cover the final files.
- `verify: no gate`: no check was set or detected.
  [Set one](usage.md#verification) or run your tests yourself.

`agent6 sessions merge` brings the latest run's commits onto your branch.
For an older run, use [its session ID](cli.md#inspect-and-merge-a-session).

## Compare two attempts

To compare fixes, start this way instead:

```sh
agent6 run --parallel 2 "Fix the parser"
```

Both attempts start from the same commit in separate clones.
They share one budget with the reviewer.

Both fixes passed the check.
`agent6 sessions show` gives the [ranking](usage.md#parallel-directive) and the reason.
The reviewer put `port == ""` ahead of `port or 9090`: "Only the empty string gets the default port."

By default, the winner joins the run, not your branch.
The other fix stays on its own branch.
If both checks fail, neither fix joins the run.

The [browser demo](web.md) shows a different run with three children.

<video controls muted playsinline preload="metadata" class="no-lightbox"
       poster="screenshots/out/web-workflow.png">
  <source src="screenshots/out/web-workflow.webm" type="video/webm">
  <track kind="chapters" srclang="en" src="screenshots/out/web-workflow.vtt">
  <a href="screenshots/out/web-workflow.webm">Watch the workflow demo</a>.
</video>

</div>

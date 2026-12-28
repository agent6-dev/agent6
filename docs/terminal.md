# Terminal UI

Run `agent6 tui` for the repository hub or `agent6 tui ID` for one session.
For plain terminal output, use the [command line](cli.md#foreground-runs).

<video controls muted loop playsinline preload="metadata" class="no-lightbox"
       poster="/screenshots/out/02-run-dashboard.png">
  <source src="/screenshots/out/hero-tui.webm" type="video/webm">
  <a href="/screenshots/out/hero-tui.webm">Watch the terminal demo</a>.
</video>

<video controls muted loop playsinline preload="metadata" class="no-lightbox"
       poster="/screenshots/out/01-hub.png">
  <source src="/screenshots/out/tour.webm" type="video/webm">
</video>

## Hub

Press `n` to start work or Enter to open a session's [conversation](#conversation).
Choose the mode, checkout (current or new worktree), preset, model or role, effort, plan and spending cap in USD.
Type [`/parallel [SPEC --] TASK`](cli.md#parallel-spec) to preview selectors and child counts per task.

| From the hub | Action |
|---|---|
| `R` on a non-live run with a branch | Open the composer with `/review <branch>`. |
| Merge | Edit each commit's title before confirming. |
| Delete | Remove the run's history after confirmation. |
| **View > Questions** | Answer any open question set in the repository. |

![The hub](screenshots/out/01-hub.png)

## Conversation

Open a run to follow the task, reasoning and tool calls live.
The composer takes [slash commands](slash-commands.md).

| Action | Effect |
|---|---|
| **Run this plan…** | Open the composer with this plan selected. |
| **Session > Fork this session** | Create an unstarted [fork](usage.md#resume-and-fork) (only a run's fork gets a worktree). |
| Find (Ctrl+F) | Search literal text regardless of case, expanding hidden detail. |
| Copy | Copy the selection or, without one, the whole transcript. |
| Ctrl+B (twice inside tmux) | Send [`/background`](slash-commands.md). |
| Esc or Ctrl+K | Return to the hub if you started there, otherwise close the view. |
| Ctrl+Z in `agent6 run --tui` | Detach a live run after its current turn (`agent6 attach` reattaches). |
| Ctrl+Z from a session opened with `attach --tui` or from the hub | Leave the view while the run continues. |

Waiting questions stay above the message box.
**Session > Answer a question…** also opens queued questions.
If someone answers elsewhere, your text stays read-only until you close the dialog.

![A run transcript](screenshots/out/05-transcript.png)

## Run dashboard

Press Ctrl+D for the task graph, live reasoning, tool calls and results, event log and latest commit diff.

| Select | Action |
|---|---|
| Child with a session | Enter opens it. |
| Live child | Queue a message for its next turn. |
| Live or queued child | Confirm an immediate stop request. |
| Pending or in-progress task | Confirm **Session > Retire task…** to mark it obsolete at the next step without stopping a worker. |
| Commit | View its read-only task graph. |

![The run dashboard](screenshots/out/02-run-dashboard.png)

![The event log](screenshots/out/09-logs.png)

## Findings

Open **View > Findings** from the hub or dashboard, or choose **Findings** in the command palette.
Confirm a fix for one finding or **Fix all open** to steer a live run or resume an ended one.
See [finding actions](usage.md#review-and-findings) and [review rules](usage.md#agentsmd).

![The findings screen](screenshots/out/06-findings.png)

## Receipts

Open **Receipt** in Findings to inspect [recorded evidence](usage.md#review-and-findings).
**Ask a session to revert…** opens a proposed task for you to review and submit.

![A receipt](screenshots/out/07-receipt.png)

## Files

Press `F` in the hub to browse the working tree beside a preview.
Hide the tree for a full-width view.
Markdown opens rendered with its outline hidden.
Show the outline or switch to source.

## Watching a state machine

Select a file on the Machines page and confirm a start:

| Action | Effect |
|---|---|
| **Run** | Start a machine for the first time. |
| **Resume** | Continue a stopped, unfinished machine. |
| **Restart** | Archive a stopped or finished instance and start at the initial state. |

Steer a running agent state or confirm a [stop at the next transition](cli.md#machine-commands).
Open questions with **Machine > Answer a question…**.

In the [`code-fixer` workflow](state-machines.md#a-first-workflow), watch the agent edit the repository and the tool check each attempt:

<video controls muted loop playsinline preload="metadata" class="no-lightbox">
  <source src="/screenshots/out/machine-demo.webm" type="video/webm">
</video>

## Keys

Press `?` for the keys and actions overlay; from a message box, send `/help`.

![The keys and actions overlay](screenshots/out/08-help.png)

| In | Keys |
|---|---|
| Find | Enter or Down for next, Up or Shift+Enter for previous, Esc to return with your draft intact |
| Children | Up and Down to select, Left and Right for more columns |
| Questions | Esc keeps the [draft](usage.md#answer-questions-and-approvals), Ctrl+S sends (asks first if all answers are empty) |
| Machine approvals | Press the answer key, click an answer or Tab to it and press Enter. |

Enter alone sends nothing when all answers are empty.
Confirmations open on **Cancel**, including when you remove a [config](config.md#presets) entry or unset a setting.

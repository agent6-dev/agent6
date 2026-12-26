# Terminal UI

`agent6 tui` opens the full-screen interface on this repository; `agent6 tui ID` opens one session.
For plain terminal output, [run without the full-screen interface](cli.md#foreground-runs).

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

The new-work composer (`n`) picks the mode, the checkout (this one or a new worktree), the preset and the model or a role you added; a second row picks the effort, the plan to run from and a spend cap in USD.
Press Enter to open the conversation.
You can draft your next message while the session starts.
A plan's **Run this plan…** opens the same composer with the plan chosen.
At 140 columns or more the table adds a run's branch.
For a non-live run with a branch, `R` opens the composer with `/review <branch>`.
Before `m` merges a run, the confirmation names up to four other ended, unmerged runs that changed some of the same paths, excluding attempts this run ranked out, and lets you change each commit's title.
On a conflict in a run with its own worktree, the hub offers **Resume and resolve**: `agent6 resume ID --merge <branch>`, which merges the base into the run's work for the run to resolve.
Type [`/parallel [SPEC --] TASK`](usage.md#worktrees-and-parallel-attempts) to preview the selector and child count for each task.
A session that needs your answer or ends is announced with a toast and a desktop notification (`notify-send`, when present).
**View > Questions** lists every open question set of the repository; Enter answers the selected one ([drafts](usage.md#answer-questions-and-approvals)).

![The hub](screenshots/out/01-hub.png)

## Files

The Files screen opens from the hub with `F` and shows the working tree's files.
The tree sits beside the file; `t` folds it away for a full-width preview or restores it.
A Markdown file opens rendered with its outline hidden; `o` shows or hides the outline.
`s` switches between rendered Markdown and source.
The tree and outline choices last until Files closes.
The footer and `?` help list these keys.

## Conversation

Opening a run lands on its conversation: the task, the model's reasoning and every tool call, following live.
`Ctrl+F` finds literal text in this conversation, ignoring case and expanding hidden detail while you search.
`Enter` or `Down` moves to the next match, `Up` or `Shift+Enter` to the previous one.
Use `Up` if your terminal sends `Shift+Enter` as `Enter`.
`Esc` closes find and returns to the previous control without changing your draft.
`Esc` or `Ctrl+K` returns to the hub if you opened the run there; otherwise it closes the view.
The composer takes [slash commands](slash-commands.md).
Tab completes roles and model ids in a `/parallel` spec.
Tab accepts a [path completion](usage.md#files-and-images-in-a-message) in the session and new-session composers.
On an ended child, and on an ended run whose worktree is gone or whose manifest cannot be read, the composer says why, as `agent6 sessions show` does; Enter resumes nothing and **Run > Resume this session** is dimmed.
**Run > Fork this session** continues a child in a worktree of its own.
When the manifest cannot be read, **Run > Fork this session** is dimmed too, as is the hub's **Merge selected session…** for it.

- `Ctrl+C` copies the selection, or the whole transcript when nothing is selected
- `Ctrl+Z` leaves the view.
  A live run started with `agent6 run --tui` detaches after its current turn (`agent6 attach` reattaches); one opened with `attach --tui` or from the hub keeps running as it was.

- A question the run waits on stays over the message box until it has an answer.
  In the message box, Tab opens the question unless Tab completes text or an approval is open.
  An answer the run reads later shows there until then.
  **Run > Answer a question…** also opens queued questions.
  While watching a machine, use **Machine > Answer a question…**.
  If someone answers elsewhere, what you typed stays read-only until you close the dialog.
- Pick an option or type an answer.
  The dialog saves a [draft](usage.md#answer-questions-and-approvals) after 500 milliseconds without input.
  Esc keeps the draft and closes the dialog.
  `Ctrl+S` sends the answers, with a confirmation if all are empty.
  Enter alone sends nothing when all fields are empty.

![A run transcript](screenshots/out/05-transcript.png)

## Run dashboard

`Ctrl+D` toggles the dashboard: task graph beside live reasoning, tool calls with results, event log and latest commit diff side by side.
At full height the panes have border labels: `run: <id>`, `children: N` (when present), `tasks: done/total`, `<actor> output`, `tools: N`, `log` and `diff`.
Below 28 rows the run summary has no border and the task graph keeps two lines beside the output.
`Tab` expands the row containing the focused pane.
The run pane shows the status, usage, budget and plan on its first line and the latest [model call actor](usage.md#model-call-actors), its model and the task on its second.
A status too long for the first line stands above it.
Before the first call it shows the driving role instead.
It adds a line for where commands run only when that is not the local host, and the branch, fork lineage, pins, serving ports and a child's comparison when the run has them.
`agent6 sessions show ID` prints every role's model and the full environment record.
The children table refreshes every second and keeps the same child selected when rows move.
Each row labels the attempt within its task or the reviewer within its panel.
It shows the id, task, model route, status, current tool, turn, tokens, spend and elapsed seconds.
The result column shows a work child's measured commits beyond start and, while it exists, the ref for stopped or retained work.
It also shows why a launch failed or how a reviewer ranked the attempts.
When the status column cuts a status, the result column starts with it whole.
For a child merged into its parent's chain, the status names the parent and the commit on that chain, or the branch a later merge put the work on.

- `Tab` to the table and use `↑` or `↓` to select a child.
- Use `←` or `→` to read columns beyond the edge of the screen.
- `Enter` opens the selected child's session if it has one.
- `m` opens a message for the selected live child.
  Press `Enter` to queue the text for its next turn.
- `x` asks for confirmation before requesting an immediate stop for the selected live or queued child.

Both prompts name the child.
Neither sends a request if the child ends or a live child's worker changes while the prompt is open.
In the composer, `/stop ID` stops a live or queued child without confirmation and `/stop bgN` stops one of this run's background commands.

In the live task graph, press `Enter` on a pending or in-progress task to select it.
Press `r` or choose **Run > Retire task…** and confirm.
Retirement marks the task obsolete at the next step without stopping a worker.
The task graph for a selected commit is read-only.

![The run dashboard](screenshots/out/02-run-dashboard.png)

## Findings

Open Findings from the hub's View menu (`v`) or the run dashboard's View menu or command palette (`Ctrl+P`, then `Findings`).

Press `f` to request a fix for the selected finding or `F` for **Fix all open**.
See [finding actions](usage.md#review-and-findings) and [code-review rules](usage.md#agentsmd).

![The findings screen](screenshots/out/06-findings.png)

## Receipts

Open **Receipt** (`e`) from the Findings screen to inspect [recorded evidence](usage.md#review-and-findings).

**Ask a run to revert…** opens a proposed task for you to review and submit.

![A receipt](screenshots/out/07-receipt.png)

## Event log

![The event log](screenshots/out/09-logs.png)

## Configuration

The config page shows every setting, its effective value, and the layer that set it: `default`, `preset`, `global`, `repo`, or `flag` (a `--config FILE`).
Editing a role's model opens one `provider/model` field with live completions; unlisted routes are accepted.

In a named-entry form, a blank field keeps an existing value or uses the schema default.

**Remove entry…** (`x`) confirms the selected entry's name and config layer before removing the whole entry, including its subtables; on the reviewer roster it picks a reviewer by position.
With no preset selected, it removes from the highest layer holding the entry, and accepts only global or repo config.
With a preset selected, it targets repo config if that file defines the preset, otherwise global config.
If the named entry is absent there, it leaves the other layer alone.
Values from lower layers may become visible.
The edit popup of an entry's row offers the same Add and Remove for its table.

The TUI and [web](web.md#config-page) config pages edit the ordered roster with **Add reviewer…** and positional removal.
Each edit writes the whole list to the global or repo config, including `[]` after the last removal.

**Preset…** (`p`) opens the `agent6.preset` setting: the rows show the config under the selected preset, and a save, an unset or an entry change writes `[presets.<name>]` in the chosen layer; **Add preset…** (`P`) creates a table and selects it; **Remove preset…** removes the selected table and resets `preset` ([Presets](config.md#presets)).
With `none` picked, edits go directly to the chosen global or repo config.

![The config page](screenshots/out/03-config.png)

![Filtering the config by name](screenshots/out/04-config-search.png)

## Keys

![The keys and actions overlay](screenshots/out/08-help.png)

These keys ask before they act:

- Hub: `d` deletes a run's history and `m` merges a run.
- Run dashboard: `x` stops a child and `r` retires a task.
- Findings: [fix requests](#findings) steer a live run or resume an ended one.
- Configuration: `x` removes an entry and `d` unsets a setting.
- Machines: `R` runs, `u` resumes and `S` restarts a machine.
- Machine watch: `x` stops the machine.
- Questions: `Ctrl+S` with every answer empty.

Each dialog opens on **Cancel**, so `Enter` cancels.
To confirm, click the action button or press `Left` then `Enter`.

## Watching a state machine

Press `s` to steer a running agent state, or `x` to request a [stop at the next transition](cli.md#machine-commands).
To answer an approval, press the answer key, click an answer, or Tab to one and press Enter.

On the Machines page, select an authored file to see its start keys; each asks first:

- **Run** (`R`) starts a machine that has never run.
- **Resume** (`u`) continues a stopped machine that has not finished.
- **Restart** (`S`) archives a stopped or finished instance and starts from the initial state.

In the [`code-fixer` workflow](state-machines.md#a-first-workflow), watch the agent edit the repository and the tool check each attempt:

<video controls muted loop playsinline preload="metadata" class="no-lightbox">
  <source src="/screenshots/out/machine-demo.webm" type="video/webm">
</video>

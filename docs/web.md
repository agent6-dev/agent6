# Web UI

Use `agent6 web` to start, watch and steer runs, answer prompts, run state machines and browse commits and files from a desktop or phone.

<video controls muted loop playsinline preload="metadata" class="no-lightbox"
       poster="/screenshots/out/web-shot.png">
  <source src="/screenshots/out/hero-web.webm" type="video/webm">
  <a href="/screenshots/out/hero-web.webm">Watch the browser demo</a>.
</video>

<video controls muted loop playsinline preload="metadata" class="no-lightbox">
  <source src="/screenshots/out/web-desktop.webm" type="video/webm">
</video>

On a phone, navigation sits below a single column:

<video controls muted loop playsinline preload="metadata" class="no-lightbox"
       style="max-width: 390px">
  <source src="/screenshots/out/web-phone.webm" type="video/webm">
</video>

## Start the server

```bash
agent6 web              # serve the hub on http://127.0.0.1:7658
agent6 web ID           # open a session on load
agent6 web MACHINE      # open a machine instance on load
agent6 web DRAFT        # open a machine create draft on load (read-only)
```

`--host` / `--port` override the [`[web]`](config.md#web) config for one invocation.
Stop it with Ctrl-C.
A session started from the page keeps running after the server stops.

The page targets current Chrome and Firefox and uses only features both ship.
Safari and iPhone browsers are untested.

## Sign in

The server requires a secret and prints it when it starts:

```text
agent6 web: serving on http://127.0.0.1:7658/#secret=amber-acorn-agile-alder-alert-arrow  (Ctrl-C to stop)
agent6 web: secret: amber-acorn-agile-alder-alert-arrow (type it once per browser)
```

- Open the printed URL: the page signs in with the secret in the address, then removes it from the address bar.
- On another device, open the server's address and type the six words into the sign-in form.
  Capitals, spaces and hyphens between the words do not matter, so `Amber acorn agile alder alert arrow` from a phone keyboard signs in.

Set your own secret, at least 12 characters after lowercasing and joining words with single hyphens, to keep browsers signed in across restarts:

```bash
export AGENT6_WEB_SECRET='a phrase of your own'   # read when the server starts
agent6 web
agent6 web --secret 'a phrase of your own'        # the flag wins over the variable
```

- A `--secret` value shows in the process list (`ps`); `AGENT6_WEB_SECRET` keeps it out.
- Anyone who can read the terminal, or your environment, has the secret.

## Remote access (Tailscale)

The server binds `127.0.0.1` by default and speaks plain HTTP.
For remote access, put [Tailscale](https://tailscale.com) in front of the loopback bind:

```bash
agent6 web                # keep it on 127.0.0.1:7658
tailscale serve --bg 7658 # HTTPS + WireGuard, reachable on your tailnet
```

- the tailnet decides who reaches the server and `tailscale serve` terminates HTTPS; each browser still [signs in](#sign-in) with the secret
- a non-loopback bind sends the secret and the token over plain HTTP, where anyone on the network path can read them and then drive the agent, so it refuses without an opt-in: [`[web].allow_non_loopback = true`](config.md#web), or `--allow-non-loopback` for a host given with `--host`

## Pages

Answer prompts on any page that shows the run.
A run's approvals and questions wait after its conversation's last line, over the composer, and scroll with the conversation.
In a composer, Enter sends and Shift+Enter types a new line; on a touch screen, Enter types the new line, and a button or Ctrl+Enter sends.
In the Sessions or run composer, type `/` for commands and use the arrow keys to scroll through the choices.
For [path completion](usage.md#files-and-images-in-a-message), press Tab, press Enter on a selected row or click a path.
Paste or drop an image there, or press **Image…** on the entry's label line, to send [images with the message](usage.md#files-and-images-in-a-message); each shows above the entry with a button that removes it.
On the run, machine and **Questions** pages, answers stay in a [draft](usage.md#answer-questions-and-approvals) until **Send**.
The **Questions** link counts the repository's open sets.
Answer each in place, including [queued questions and those from ended runs](usage.md#answer-questions-and-approvals).

### Sessions page

- Choose a run, plan or ask and a preset in the composer.
  Pick a role you added or a model to override the configured model shown.
- For a run, select **worktree** for a new Git worktree or choose **from plan** under **advanced**.
- Under **advanced**, enter a number in **max USD**, for example `2.5` for a 2.5 USD spending limit.
  Leave it blank to use the configured limit.
- **Run this plan…** on a plan's view opens this composer with the plan chosen; Enter on an empty task runs the plan as written
- **Prune merged sessions…** asks before running `agent6 sessions prune`

### Session view

- live over SSE: the conversation, the same folded transcript the CLI and TUI render, with the turn in flight streaming underneath; a detail toggle cycles collapsed, expanded, hidden, and a click on an item with more to show, or Enter on its first line, opens or closes it
- on a phone, **Stop now…** stays visible and **More** holds the other run actions.
- **Stop after turn…** asks before requesting a stop at the end of the current turn
- **Tool calls** rows open to selectable arguments and recorded output
- **Budget** shows labelled meters for capped usage and plain text for uncapped usage
- In a live **Task graph**, select a pending or in-progress task and choose **Retire task…**.
- In **Findings**, choose **Resolve…**, pick a [disposition](usage.md#review-and-findings) and give a reason.
  To request fixes for all eligible findings, choose **Fix all open…** or **Resume to fix all open…**.
- The Findings card's **Receipt** button opens a wide dialog with Testing, Review, Children and How to revert from the [recorded session evidence](usage.md#review-and-findings); each child named links to its own view.
  **Ask a run to revert…** fills the Sessions page's new-work composer with a proposed task; it does not submit the task or run a git command.
- Open the **Children** card to see each task, its status, and its recorded model, tool, turn, tokens, spend and elapsed time.
  Open a row to read the prompt and recent conversation in place.
  **Send** messages the live child.
  **Stop…** asks before stopping a queued child, or a live child and its live descendants.
- The composer takes [slash commands](slash-commands.md) for a live or ended run.
  To resume, choose the preset, model and effort above it (on a phone, open the line that names them).
- **Fork** continues a child in a worktree of its own
- a click on a line number in the diff card quotes that line into the composer, with its path, side and commit; write your words beneath the quote and send it
- Ctrl+K on any page opens the session switcher: live and recent sessions newest first, narrowed as you type by id, task, branch or worktree
- Type `/` in Ctrl+K on any page, then part of a path to find a file in the working tree.
- **?** outside a field lists the keyboard shortcuts; `>` typed into Ctrl+K's box opens the command palette: the pages, the switcher, the theme, new work and the controls the current page shows, each by name

### State machines page

- instances, `machine create` drafts, and authored machine files listed by name and path; the composer creates a new one
- a file that has never run offers **Run…**; a stopped, unfinished instance offers **Resume…** and **Restart…**; a finished instance offers **Restart…**
- **Restart…** asks before it archives the old instance and starts from the initial state

Start a machine on the State machines page and watch the current state stream, answering its approvals and questions in place:

<video controls muted loop playsinline preload="metadata" class="no-lightbox">
  <source src="/screenshots/out/web-machine.webm" type="video/webm">
</video>

### Machine view

- the state overview with the status and its reason, as the list words them, the path taken and when a parked machine wakes, and the conversation of the agent state the machine is in, or last ran; the entry submits as **Steer** (into the current state) or **Message** (a `poke` a waiting machine's next tool reads), and Enter sends the filled one; **Stop…** parks the instance at its next transition, or at once in a sleeping `wait`, and `machine run` resumes it

### Config page

- every setting with value and source, one collapsible section per table, sorted by table name and filterable; click a row to set it, with the choices an enum or a provider's model listing offers, or to add or remove an entry of its table (a provider, an MCP server, a skill, a reviewer) from the same popup; **Preset: name…** sets `preset`, and the page edits the selected preset's table, as a line under the bar says ([Presets](config.md#presets)); secrets never shown
- Removing an entry or reviewer asks inside the editor and names the target layer.

### Git page

- the repository's commit graph, a commit's files and diffs, and a compare of any two revisions, over the repository `agent6 web` was started in
- To compare a range, open one commit, then Shift+click another row, or focus it and press Shift+Enter.
  The ancestor becomes the base, and the working tree is always the head.
  A phone has no Shift key: choose both revisions in **Compare**.
- In the working-tree panel, stage or unstage a file, or commit the index with your message and the repository's Git identity.
- Confirm a discard to restore one tracked file from the index, losing its unstaged edits.
  Discard never deletes untracked files.
- Use the toolbar to switch branches or create one at HEAD.
  **Review…** fills the new-work composer with `/review <branch>`.
- every write is refused while a session is live in this checkout (a worktree run, a fork or a child works elsewhere and does not block); push, pull, rebase, amend and reset stay in your terminal
- **Fetch** brings the chosen remote's branches into `<remote>/<branch>` and prunes deleted branches there ([what a fetch reads and writes](security.md#7-git))
- **Fetch PR** brings one pull request into `<remote>/pr/<number>` (the remote's `refs/pull/<number>/head`, as GitHub, Gitea and Forgejo name it), left selected for **Review…**; nothing is merged, and no branch, tag or checkout moves
    - agent6's git has no terminal to ask on: over ssh, load the key into an ssh agent (`ssh-add`) and connect to the host once yourself to accept its key

### Files page

- opens on the working tree of the checkout where you started `agent6 web`.
- choose a commit in the revision box to read its files instead
- **Search file contents** finds case-sensitive text at the selected revision when you press Enter or choose **Search**.
- **regex**, at that box and at each revision box here and in **Compare**, reads the text as a Perl-compatible pattern, as `git grep -P` does.
- a markdown file opens rendered in a sandboxed frame, with any raw HTML shown as its source; **Source** shows the text; **Show ignored** lists the files every exclude rule hides, badged `I`
- an HTML file opens as **Source**; **Preview** shows it in a sandboxed frame, with repository CSS and images at the listed revision
- HTML scripts are off by default; previews need HTTPS or localhost and refuse direct tabs ([preview containment](security.md#preview-containment))
- **Run scripts…** asks each time the page opens; a page with scripts can read every file under its folder and send them to any server through WebRTC; for a page at the top of the repository that is every file Files shows
- a working-tree HTML form can submit answers with `<form method="post">` and no `action`
- **Answer pages:** an answer page is one form, since a Send writes the file whole
- Save writes `<page name>.answers.json` instead of editing the HTML, and the tree lists it; Cancel writes nothing
- After Save, choose **Tell &lt;session&gt;** to send `Saved form answers from <page> to <answers file>.` as an ordinary message.
- **Saved answers:** each time the frame loads a working-tree page, its answer forms show what `<page name>.answers.json` holds; neither file changes
  - only a control with a `name`, not `disabled`, inside a `<form method="post">` with no `action` shows saved values
- **Checkboxes:** click a `- [ ]` or `- [x]` item in working-tree markdown to change its mark.
  **Save** changes only that mark if the file still matches the displayed version.
- **Edit…** opens working-tree text in a dialog with **Save** and **Cancel**; it loads the complete file, up to 20 MiB, even when the source preview is cut
- a conflict keeps your draft and shows the disk version.
  The footer offers **Load new file**, **Overwrite with mine**, and **Save as new file**.

### Copying

- A click on a commit hash, an id, a ref name, a path or a command copies the whole value, even where the page shows it cut, and **Copied** confirms it.
- Copy controls need HTTPS or localhost, as the browser's clipboard does: over plain HTTP on a LAN address none shows.

## Links

- `#/git/commit/<sha>` opens a commit and scrolls to its graph row when loaded; `?path=<historical path>&line=<original line>` opens and scrolls to that file's diff
- `#/git/compare/<base>..<head>` opens a comparison
- `#/git/worktree` opens the working tree's uncommitted changes
- `#/files/<rev>/<path>` opens a file, with `WORKTREE` for the working tree; the revision is the one picked, so a link to `HEAD` or a branch follows it
- `?line=<number>` on a file link opens Source at that line, counted from 1.
- `?anchor=<id>` on a markdown link opens **Rendered** and scrolls to the heading with that id, without changing the saved view.
- `?view=preview` on an HTML link opens its **Preview**, and `&anchor=<id>` scrolls it to the element with that id, as `#<id>` inside the page does; an id the page lacks opens it at the top.

## Highlighting

By default, `tree-sitter-language-pack` downloads a missing grammar from its GitHub releases on the first request to highlight that language.
Offline, a file in a language not yet cached shows as plain text.

## Notifications and installing (PWA)

The page installs as an app (phone home-screen icon or desktop window).
**Turn on notifications** on the Sessions page or a machine view asks the browser for permission; a session that starts waiting on an answer or ends, `machine.notify` and a machine's end then pop OS notifications on desktop, and the hub keeps watching in a background tab.
For a phone not open on the page, point [`[notify].on_event`](config.md#notify-optional) at a push service.

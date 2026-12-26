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

## Browsers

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
- With browser storage available, a browser signs in once and stays signed in.
  It keeps a keyed digest of the secret, never the secret, in storage scoped to this server's address and port.
  Without browser storage, sign in again after reloading.
- Each launch mints a new secret, and every browser signs in again.

Set your own secret, at least 12 characters after lowercasing and joining words with single hyphens, to keep browsers signed in across restarts:

```bash
export AGENT6_WEB_SECRET='a phrase of your own'   # read when the server starts
agent6 web
agent6 web --secret 'a phrase of your own'        # the flag wins over the variable
```

- With your own secret the printed URL carries no secret, and the terminal names where it was set, never its value.
- A `--secret` value shows in the process list (`ps`); `AGENT6_WEB_SECRET` keeps it out.
- Anyone who can read the terminal, or your environment, has the secret.

## Pages

At the default font size of 16 pixels, the left rail appears above 780 pixels of window width and adds page names to the icons at 1,024 pixels.
The browser's font size and zoom scale these widths with the text, controls and spacing.
The rail's last button folds it to its icons, then hides it; the menu button at the top bar's left brings it back, and the browser remembers the choice.

Answer prompts on any page that shows the run.
A run's approvals and questions wait after its conversation's last line, over the composer, and scroll with the conversation.
On a phone, a run's or a machine's page opens at the conversation's end while a prompt waits there.
While you stay at the page's end, it scrolls on as new lines and prompts land.
A run's page on a phone shows one card at a time, picked from the menu at the top bar's right end.
The Conversation card opens at its end, every other card at its top.
While a prompt waits and another card shows, a dot marks the menu button and its Conversation entry.
In a composer, Enter sends and Shift+Enter types a new line; on a touch screen, Enter types the new line, and a button or Ctrl+Enter sends.
In the Sessions or run composer, type `/` for commands and use the arrow keys to scroll through the choices.
Type [`/parallel [SPEC --] TASK`](usage.md#worktrees-and-parallel-attempts) to preview the selector and child count for each task.
For [path completion](usage.md#files-and-images-in-a-message), press Tab, press Enter on a selected row or click a path.
Paste or drop an image there, or press **Image…** on the entry's label line, to send [images with the message](usage.md#files-and-images-in-a-message); each shows above the entry with a button that removes it.

On the run, machine and **Questions** pages, answers stay in a [draft](usage.md#answer-questions-and-approvals) until **Send**.
The page saves after 600 milliseconds without input or when a field loses focus, then shows **Draft saved** beside **Send**.
Sending an empty set opens a confirmation on **Cancel**.
An answer or a message you are typing stays when the question closes or its child or machine ends: its box turns read-only and says why.
The **Questions** link counts the repository's open sets.
Answer each in place, including [queued questions and those from ended runs](usage.md#answer-questions-and-approvals).

A failure, a warning and Prune's undelete commands stay on screen until dismissed, the newest by Esc; any other message fades 4 seconds after it shows or after the pointer leaves it.
A message that repeats one still on screen takes its place.
When the server stops answering, the Sessions and State machines lists, a session and a machine keep what they last showed, under a line that names the reason and the time of the last update, until the next answer.

### Copying

- A click on a commit hash, an id, a ref name, a path or a command copies the whole value, even where the page shows it cut, and **Copied** confirms it.
- Where a click already opens, selects or toggles something, a copy button beside the text copies the value.
- A copy button in a code block's corner copies the whole block: a plan, a child's prompt, a file's source, a Markdown code block, the receipt and each complete check output.
  A file or an output shown cut has none.
- A click that ends a text selection copies nothing.
- A value that holds a control character other than tab, line feed or carriage return copies nothing, and an error says so; select it to copy it by hand.
- Copy controls need HTTPS or localhost, as the browser's clipboard does: over plain HTTP on a LAN address none shows.
- Copyable text stays out of the Tab order: select it and copy it as usual.
  A row's copy button is a Tab stop only in the focused row of a list that is one Tab stop.
  The list's keys move between rows from it as from its row.
  A copy control that stands alone in its view, such as a commit page's hash, is a Tab stop.

### Sessions page

- every session (mode, status, last activity, usage), newest activity first, a group's children folded under its row, each row carrying its [merge note](usage.md#review-and-findings)
- a row's copy buttons copy its session id; a click elsewhere on the row opens the session
- a run's row names its worktree and its branch while the branch exists; **Review…** fills the composer with `/review <branch>`, and **Merge…** merges the branch as `sessions merge` does when the run holds unmerged commits, after a confirm that names the unmerged runs that changed some of the same paths and lets you change each commit's title; on a conflict in a run with its own worktree it offers **Resume and resolve**, the `agent6 resume ID --merge <branch>` that merges the base into the run's work for the run to resolve
- the list is one Tab stop: ↑ ↓, Home and End move between rows, and Tab reaches the focused row's buttons; a Ctrl, Cmd, Shift or middle click on a row opens it as one on its title does, in a new tab or window
- Choose a run, plan or ask and a preset in the composer.
  Pick a role you added or a model to override the configured model shown.
- For a run, select **worktree** for a new Git worktree or choose **from plan** under **advanced**.
- Under **advanced**, enter a number in **max USD**, for example `2.5` for a 2.5 USD spending limit.
  Leave it blank to use the configured limit.
  A nonnumeric entry keeps **advanced** open and blocks **Start**.
- on a phone the pickers fold behind one line that names the mode, the preset, the model, the effort and any run option set; a tap on it opens them
- In a window under 576 pixels tall at the default text size, the composer sits below the list and messages appear under the top bar on both the Sessions and State machines pages.
- **Run this plan…** on a plan's view opens this composer with the plan chosen; Enter on an empty task runs the plan as written
- on a phone, **Maintenance** folds the notification, prune and clear-saved-asks controls
- **Prune merged sessions…** asks before running `agent6 sessions prune`

### State machines page

- instances, `machine create` drafts, and authored machine files listed by name and path; the composer creates a new one; its lists take the same keys and clicks as the Sessions list
- a file that has never run offers **Run…**; a stopped, unfinished instance offers **Resume…** and **Restart…**; a finished instance offers **Restart…**
- **Restart…** asks before it archives the old instance and starts from the initial state
- the composer keeps the machine description when you leave the page and clears it after a successful create

Start a machine on the State machines page and watch the current state stream, answering its approvals and questions in place:

<video controls muted loop playsinline preload="metadata" class="no-lightbox">
  <source src="/screenshots/out/web-machine.webm" type="video/webm">
</video>

### Session view

- live over SSE: the conversation, the same folded transcript the CLI and TUI render, with the turn in flight streaming underneath; a detail toggle cycles collapsed, expanded, hidden, and a click on an item with more to show, or Enter on its first line, opens or closes it; the conversation is one Tab stop, and the arrow keys, Home and End move between those items
  Browser find (Ctrl+F) opens collapsed conversation text and searches live text the page holds, but skips hidden kinds and cannot recover text never recorded.
- the conversation footer counts only the checkpoint commits recorded by that execution, not its children's commits or earlier executions' checkpoints
- on a phone, **Stop now…** stays visible and **More** holds the other run actions. Press Escape, click outside More or choose an action to close it.
- **Stop after turn…** asks before requesting a stop at the end of the current turn
- **Tool calls** rows open to selectable arguments and recorded output
- **Budget** shows labelled meters for capped usage and plain text for uncapped usage
- In a live **Task graph**, select a pending or in-progress task and choose **Retire task…**.
  Confirm to mark it obsolete at the next step without stopping a worker.
  A graph shown as of a commit is read-only.
- In **Findings**, choose **Resolve…**, pick a disposition and give a reason.
  The form keeps your reason and focus, and turns read-only while a status set elsewhere stands.
  To request fixes for all eligible findings, choose **Fix all open…** or **Resume to fix all open…**.
  Each [finding](usage.md#review-and-findings) links to its reviewed diff and file version.
  A [rule source](usage.md#agentsmd) link opens the recorded base-tree file, not the checkout.
- **Children** folds to one line in Details, such as `children: 1 merged, 1 retained, 1 running`.
  A finished child counts by what became of its work, any other child by its status.
  On a phone, choose **Children** from **Widgets**.
  Open the card to see each task, its status, and its recorded model, tool, turn, tokens, spend and elapsed time.
  The row shows the child's status, then what stopped it and what became of its work, such as `answered · no changes`.
  A merged child names the parent and the commit on its chain, or the branch a later merge put the work on.
  A stopped child shows the commits its ref holds; a model-owned child names its retained ref while the ref exists.
  A work child shows the measured number of commits beyond its start, including while it runs.
  A child that never started shows the reason.
  A reviewer shows its verdict when available.
  Open a row to read the prompt and recent conversation in place.
  A long prompt shows its first lines.
  Open **Full prompt** to read the rest.
  **Send** messages the live child.
  **Stop…** asks before stopping a queued child, or a live child and its live descendants.
  These controls also work on a reviewer.
- The composer takes [slash commands](slash-commands.md) for a live or ended run.
  In a live run, `/stop ID` stops a live or queued child without confirmation and `/stop bgN` stops one of this run's background commands.
  To resume, choose the preset, model and effort above it (on a phone, open the line that names them).
  Enter sends the message, as does **Send** or **Resume** (the send icon on a phone).
  Ctrl+Enter sends a live steer as `/now`.
  Ctrl+R searches past messages.
- an ended child, and an ended run whose worktree is gone or whose manifest cannot be read, closes the composer; the line under it says why, as `agent6 sessions show` does, and **Fork** continues a child in a worktree of its own
- an ended run whose manifest cannot be read also dims **Fork** and **Merge…**, whose tooltips say why
- **?** outside a field lists the keyboard shortcuts; `>` typed into Ctrl+K's box opens the command palette: the pages, the switcher, the theme, new work and the controls the current page shows, each by name
- Type `/` in Ctrl+K on any page, then part of a path to find a file in the working tree.
  Enter opens the highlighted file on the Files page.
  If the tree listing is cut, the picker searches only the listed files and says so.
- Ctrl+K on any page opens the session switcher: live and recent sessions newest first, narrowed as you type by id, task, branch or worktree; each row names its checkout and the ref holding its commits; Enter opens the highlighted one, **Review…** and **Merge…** act as the Sessions page's row buttons do; a draft typed in a composer waits for the way back, the new-work composer's with its picks
- a click on a line number in the diff card quotes that line into the composer, with its path, side and commit; Tab reaches the numbers, ↑ and ↓ move through them, and Enter or Space quotes; write your words beneath the quote and send it

### Machine view

- the state overview with the status and its reason, as the list words them, the path taken and when a parked machine wakes, and the conversation of the agent state the machine is in, or last ran; the entry submits as **Steer** (into the current state) or **Message** (a `poke` a waiting machine's next tool reads), and Enter sends the filled one; **Stop…** parks the instance at its next transition, or at once in a sleeping `wait`, and `machine run` resumes it
- as in a run, the conversation shows its detail button only when it has detail to hide or reveal
- an ended machine replaces its empty composer with the reason it ended

### Config page

- every setting with value and source, one collapsible section per table, sorted by table name and filterable; click a row to set it, with the choices an enum or a provider's model listing offers, or to add or remove an entry of its table (a provider, an MCP server, a skill, a reviewer) from the same popup; **Preset: name…** sets `preset`, and the page edits the selected preset's table, as a line under the bar says ([Presets](config.md#presets)); secrets never shown
- Tab and Shift+Tab keep the focused setting below the sticky toolbar when its buttons wrap.
- Removing an entry or reviewer asks inside the editor and names the target layer.
  Cancel or Escape returns to the draft and its selected layer.
  After you confirm, Config reloads even if the reply is lost.
  A removal cannot switch to a different preset or config layer.
  If the reviewer roster no longer matches your confirmation, nothing is removed.

### Git page

- the repository's commit graph, a commit's files and diffs, and a compare of any two revisions, over the repository `agent6 web` was started in
- follow a graph column down to a commit's first parent; a side line leads to another parent of a merge
- each commit row shows its seven-character hash, and its copy button copies the full hash; an opened commit's ref badge copies the ref's full name, such as `refs/heads/main`
- **Compare** counts the commits between the base and head. If the histories diverge, it shows how many commits the head is ahead and behind.
  A working-tree head counts to `HEAD` and checks for uncommitted changes at the time of the comparison.
  An empty tree or recorded review tree has no commit count.
- To compare a range, open one commit, then Shift+click another row, or focus it and press Shift+Enter.
  The ancestor becomes the base, and the working tree is always the head.
  Of two unrelated commits, the older by author date becomes the base.
  Each further Shift+click compares the commit you opened with the new row.
  A phone has no Shift key: choose both revisions in **Compare**.
- While you compare, the graph keeps every commit and highlights the commits Compare counts.
  Badges mark the base and the head.
  The graph also walks from the base and the head, so a compared commit outside the selected refs shows too.
  When a compare opens, the head's row scrolls into view, unless you scrolled the graph while it loaded.
  While part of the range is below the loaded commits, the toolbar says so and points to **Load more**.
- In the working-tree panel, stage or unstage a file, or commit the index with your message and the repository's Git identity.
- Confirm a discard to restore one tracked file from the index, losing its unstaged edits.
  Discard never deletes untracked files.
- Use the toolbar to switch branches or create one at HEAD.
  **Review…** fills the new-work composer with `/review <branch>`.
- each working-tree row says when its changes are staged or partly staged, and an untracked file reads `U`
- every write is refused while a session is live in this checkout (a worktree run, a fork or a child works elsewhere and does not block); push, pull, rebase, amend and reset stay in your terminal
- **Fetch** brings the chosen remote's branches into `<remote>/<branch>` and prunes deleted branches there
  `HEAD` and `pr/` are reserved for the default branch and pull requests.
  Fetch refuses a branch that collides with either.
  Fetch refuses overlapping remote names, such as `team` and `team/mirror`, because they share tracking refs.
- **Fetch PR** brings one pull request into `<remote>/pr/<number>` (the remote's `refs/pull/<number>/head`, as GitHub, Gitea and Forgejo name it), left selected for **Review…**; nothing is merged, and no branch, tag or checkout moves
    - the fetch goes to the URL shown beside the buttons, over https, ssh or a local path, and reads [none of the repository's own git config](security.md#7-git)
    - agent6's git has no terminal to ask on: over ssh, load the key into an ssh agent (`ssh-add`) and connect to the host once yourself to accept its key
- **blame** uses each line's own side: removed lines use the base, added and inline context lines use the head, split cells use their column, and old/new views use their selected side
- recorded review comparisons preserve their tree identities and Files links; full context and commit blame are unavailable there
- an open diff hides the repository toolbar, and the unselected graph has no empty details pane
- On a narrow screen the side panel takes the graph's place in the Tab order. **Graph** brings the graph and toolbar back.
  While you compare, the graph keeps the highlight, and **Show Compare** in the toolbar brings the panel back.
  **Close Compare** ends the compare.
- split diffs fall back to inline when the diff pane is too narrow, keeping the saved split choice
- a click on a line number in a diff quotes that line, with its path, side and revision, for the new-work composer on the Sessions page; Tab reaches the numbers, ↑ and ↓ move through them, and Enter or Space quotes; several lines queue up before you write and start the run

### Files page

- opens on the working tree of the checkout where you started `agent6 web`.
- choose a commit in the revision box to read its files instead
- **Search file contents** finds case-sensitive text at the selected revision when you press Enter or choose **Search**.
  A working-tree search includes untracked files but excludes ignored files.
  Open a match to read its source line.
  The results say when the search was cut.
- **regex**, at that box and at each revision box here and in **Compare**, reads the text as a Perl-compatible pattern, as `git grep -P` does.
  A revision box then lists only the commits whose message matches, ignoring case.
  Git matches bytes, so `.` is one byte and only ASCII letters ignore case.
  A git built without PCRE2 refuses a pattern, and so does `git.backend = "gitoxide"`.
- a symlink shows its target as a link when the revision lists it and the path is UTF-8
- a markdown file opens rendered in a sandboxed frame, with any raw HTML shown as its source; **Source** shows the text; **Show ignored** lists the files every exclude rule hides, badged `I`
- an HTML file opens as **Source**; **Preview** shows it in a sandboxed frame, with repository CSS and images at the listed revision
- the preview follows the theme: Chrome and Firefox give the page agent6's light or dark theme as its `prefers-color-scheme`; a page that declares no colour scheme shows light
- HTML scripts are off by default; previews need HTTPS or localhost and refuse direct tabs
- **Run scripts…** asks each time the page opens; a page with scripts can read every file under its folder and send them to any server through WebRTC; for a page at the top of the repository that is every file Files shows
- closing the preview ends the grant
- a working-tree HTML form can submit answers with `<form method="post">` and no `action`
- **Save form answers?** shows the sibling file, byte count and whether Save creates or replaces it
- it lists the field names the submit writes, then the saved names Save removes because the submit lacks them; each list shows at most 20 names, cut at 60 characters
- Save writes `<page name>.answers.json` instead of editing the HTML, and the tree lists it; Cancel writes nothing
- after a submit, the page keeps what was typed and ticked, whether you then save or cancel
- After Save, choose **Tell &lt;session&gt;** to send `Saved form answers from <page> to <answers file>.` as an ordinary message.
  Only live sessions working in this checkout appear, the same sessions that block Git page writes.
- one field value becomes a string; repeated names become lists in submission order
- **Saved answers:** each time the frame loads a working-tree page, its answer forms show what `<page name>.answers.json` holds; neither file changes
  - only a control with a `name`, not `disabled`, inside a `<form method="post">` with no `action` shows saved values
  - a text field (an `input` with no `type`, or `text`, `search`, `url`, `tel`, `email`, `number`, `range`, `color`, `date`, `month`, `week`, `time` or `datetime-local`) and a `textarea` show the saved text; a name the file lacks keeps the page's default
  - a checkbox is ticked only when the file holds its value (`on` when it has none), so a box whose name the file lacks shows unticked
  - a radio button follows the file as a checkbox does when the file holds its name; a name the file lacks keeps the page's default
  - a `select` selects each option whose value the file holds; a single select the file lacks keeps the page's default, and a `multiple` select the file lacks selects nothing
  - fields that share a name take a saved list's items in page order, and boxes and options match by value; where the counts differ, the rest keep the page's default
  - `hidden`, `password`, `file`, `submit`, `button`, `reset` and `image` inputs, and a control with a `form` attribute, keep the page's values
  - the page shows none of the saved answers when the form's or a control's tag holds a reference with no semicolon before a letter, digit or `=`, such as `&sect` in `?id=1&section=2`; write `&amp;` for a literal `&`
  - it also shows none when the form's tag, a control's tag or a `select`'s option text holds a numeric reference to a control character (`&#1;` to `&#31;` except tab, line feed and form feed, and `&#127;`) or to a noncharacter such as `&#xFFFE;`
  - the bar names the answers file the page shows; otherwise it says why the page shows none of it, for example a file that is not a JSON object of text and lists of text, a page that is not UTF-8, or a line of markup the fill cannot read
- **Answer pages:** an answer page is one form, since a Send writes the file whole; a Send button can sit in every card, and a tick box per card can mark the card ready
- **Source**, another file, navigation away and tab exit close the preview; an abandoned preview expires after 30 seconds without the UI's renewal
- the UI renews every 10 seconds; a failed renewal is tried again while those 30 seconds run, and the server's refusal closes the preview
- when the file changes on disk, the preview says so and offers **Load new file**, which opens the file again; it never reloads by itself, since a reload loses what was typed in the page
- a closed preview says why and offers **Reopen**, which opens the file again as a fresh preview; what the answers file holds comes back, and text typed and never sent does not
- markdown remote images, video and audio stay blocked until allowed for that open file; the bar inside the frame lists every full address, and **Load** opens a signed-in confirmation ([browser network limits](security.md#5-network))
- the confirmation lists the same addresses and warns what loading them sends; Cancel leaves them blocked, and closing the preview discards the allowance
- an image line naming a repository `.mp4`, `.webm`, `.mp3`, `.wav` or `.ogg` file shows the browser's player, with no autoplay; media keeps the selected revision and the 20 MiB file limit
- **Checkboxes:** click a `- [ ]` or `- [x]` item in working-tree markdown to change its mark.
  The dialog shows the file and byte count.
  **Save** changes only that mark if the file still matches the displayed version.
  Checkboxes at a commit are read-only.
- **Edit…** opens working-tree text in a dialog with **Save** and **Cancel**; it loads the complete file, up to 20 MiB, even when the source preview is cut
- the editor checks the disk every two seconds and the server checks again at Save
- a conflict keeps your draft and shows the disk version.
  The footer offers **Load new file**, **Overwrite with mine**, and **Save as new file**.
  The focus **Save** held moves to the disk version, where a repeated Enter changes nothing.
  Enter a new name to save a copy beside the original.
- Overwrite acknowledges only the disk version shown; another change refuses it again; Save as new file never replaces an existing file
- hidden paths, symlinks, hardlinks, binary files and invalid UTF-8 cannot be edited; saves preserve CRLF line endings and neither stage nor commit
- the tree keeps the folders you open and opens the ones holding a linked file; ↑ and ↓ move through it, → and ← open and close a folder
- each file row links to the file at the selected revision, so you can open it in another browser tab
  A path that is not UTF-8 has no Files URL, so its row shows the reason instead.
- Back and Forward move between the files opened, and the tree keeps its filter and folds
- **Refresh** rereads the tree and the open file at the selected revision, keeping the filter and folder folds

## Receipts

The Findings card's **Receipt** button opens a wide dialog with Testing, Review, Children and How to revert from the [recorded session evidence](usage.md#review-and-findings); each child named links to its own view.
**Ask a run to revert…** fills the Sessions page's new-work composer with a proposed task; it does not submit the task or run a git command.
`GET /api/session/<id>/receipt` returns the same derived receipt as JSON.

## Links

- `#/git/commit/<sha>` opens a commit and scrolls to its graph row when loaded; `?path=<historical path>&line=<original line>` opens and scrolls to that file's diff
- `#/git/compare/<base>..<head>` opens a comparison
- `#/git/worktree` opens the working tree's uncommitted changes
- `#/files/<rev>/<path>` opens a file, with `WORKTREE` for the working tree; the revision is the one picked, so a link to `HEAD` or a branch follows it
- `?line=<number>` on a file link opens Source at that line, counted from 1.
  A click on a Files line number opens that link, and a copy button in the file's header then copies it.
  Search hits at a commit link to its resolved SHA.
- `?anchor=<id>` on a markdown link opens **Rendered** and scrolls to the heading with that id, without changing the saved view.
  If the file is cut, choose **Show the whole file** first.
- `?view=preview` on an HTML link opens its **Preview**, and `&anchor=<id>` scrolls it to the element with that id, as `#<id>` inside the page does; an id the page lacks opens it at the top.
  **Source** and **Preview** update the hash, so the address names the view shown.
- revisions and path components are URL-encoded; selecting a commit, a comparison, the working tree or a file updates the hash for copying, Back restores the selection, and a bare `#/git` shows the graph alone

## Highlighting

Source text on the Git and Files pages is highlighted with the tree-sitter language pack agent6 ships (426 languages).
By default, `tree-sitter-language-pack` downloads a missing grammar from its GitHub releases on the first request to highlight that language.
It caches grammars under `~/.cache/tree-sitter-language-pack/`.
Offline, a file in a language not yet cached shows as plain text.
A plain text file, a file over 512 KiB, or one whose parse runs past a second shows uncoloured.

## Notifications and installing (PWA)

The page installs as an app (phone home-screen icon or desktop window).
**Turn on notifications** on the Sessions page or a machine view asks the browser for permission; a session that starts waiting on an answer or ends, `machine.notify` and a machine's end then pop OS notifications on desktop, and the hub keeps watching in a background tab.
The button then reads **Notifications on**, or **Notifications blocked** when the browser refuses; the browser's site settings turn them off or allow them again.
The hub, a session view and a machine view show the same notice as a toast either way; a prompt on screen raises none.
For a phone not open on the page, point [`[notify].on_event`](config.md#notify-optional) at a push service.

## The HTTP API

The page reads the same wire form as `agent6 attach --json`.
See [request and response fields](formats.md#web-api).

<details markdown="1">
<summary>HTTP endpoints and finding actions</summary>

Sign in with the server's secret, then send the returned token as a bearer header with each other API call.
Replace the example secret, token, session ID and machine name with yours.
[Ingress](security.md#ingress) covers transport, credentials, request limits and preview containment.

```bash
curl -s -H 'Content-Type: application/json' \
  -d '{"secret": "amber-acorn-agile-alder-alert-arrow"}' localhost:7658/api/login
# {"ok": true, "token": "<64 hex characters>"}
A='Authorization: Bearer <token>'
id='<session-id>'
name='<machine-name>'
curl -s -H "$A" localhost:7658/api/hub                       # hub state, sessions by last activity
curl -s -H "$A" "localhost:7658/api/session/$id"             # a run's state, as JSON
curl -s -H "$A" "localhost:7658/api/session/$id/conversation" # the folded conversation
curl -s -H "$A" "localhost:7658/api/machine/$name"           # a machine's state, as JSON
curl -s -H "$A" localhost:7658/api/config                    # effective config
curl -sN -H "$A" "localhost:7658/api/session/$id/events"     # SSE: a snapshot per change
```

- sign-in: `POST` `/api/login` with `{"secret": "<secret>"}` answers the token; a wrong secret answers `403`
- every other `/api/...` route answers `401` with `{"error": ..., "login": true}` without the token
- `GET /metrics` answers Prometheus text when `web.metrics_route = true`, with the web secret as the bearer, not the sign-in token ([telemetry export](cli.md#telemetry-export))
- reads: `/api/server_metadata` (version and launch target), `/api/hub`, `/api/questions` (the open question sets), `/api/model_routes?mode=&preset=&model=` (the pickers' `model_rows` and `effort_rows`, and the spend cap)
- completion (`GET`):
    - `/api/path/completion?q=&session=` lists [workspace paths](usage.md#files-and-images-in-a-message) matching the text after `@`
    - `/api/directive/completion/<kind>?session=&preset=` lists roles and model routes for `models` (under the preset, else the one the session runs under) or live child and unfinished command IDs for `running` (only in a session)
    - `/api/config/completion/<key>?provider=<name>` lists config values with an optional provider filter
- config reads: `/api/config`, `/api/config/entry_tables` and `/api/config/reviewer_choices`
- session reads: `/api/session/<id>` (what `attach --json` prints; `?commit=<sha>` folds up to that commit) with `/conversation` (`?recent=1` reads the live conversation tail), `/restate`, `/diff` (`?sha=&cumulative=1`), `/events`, `/receipt`, `/findings`, `/merge` (merge preview) and `/resume_defaults?preset=&model=`
- reviews: `/api/reviews/<panel_id>` with `/diff` and `/file`
- [draft answers](usage.md#answer-questions-and-approvals): `/api/session/<id>/draft?id=` and `/api/machine/<name>/draft?id=&state=`
- machine reads: `/api/machine/<name>` with `/reasoning`, `/conversation` and `/events`, `/api/draft/<name>` with `/conversation`, `/diff` and `/events`
- git reads, all of the repository the server runs in: `/api/git/refs`, `/api/git/graph` (`?refs=<full ref name or resolved sha>` repeated, `&limit=&skip=`), `/api/git/commit/<rev>`, `/api/git/compare?base=&head=`, `/api/git/diff?base=&head=&path=&old_path=`, `/api/git/search?q=` (`&regex=1` reads `q` as a pattern), `/api/git/worktree`
    - ref graph pages return `tips`, the resolved shas to pass as `refs` with the next `skip`. **Refresh** starts from live refs.
    - a revision is a branch, tag, full ref name, sha prefix or expression git resolves to a commit; the empty tree sha is accepted as a `base`
    - `WORKTREE` names the working tree as the `head` of a compare or diff (an untracked file diffs against nothing); as a `base` or a commit it answers `422`
    - `/api/git/diff` accepts `full_context=1` for all unchanged lines, independently of `whole=1`, which lifts the patch byte cap
    - [Diff payloads](formats.md#apigitdiff-payload) include checked content identities for blame.
    - regular worktree patches and their digests use the same checked bytes, copied privately before Git compares them; diff blame requests `whole=1` to cover hunks beyond the default text range
    - `/api/git/worktree` lists uncommitted files against HEAD: tracked changes first, then untracked files, with `.gitignore` honoured
    - `/api/git/tree?rev=` lists files at a revision or in the working tree, capped at 20000 files; the working tree includes the index and untracked files `.gitignore` does not exclude, omitting tracked files gone from disk; only mode `160000` entries are submodules, including unpopulated gitlinks
    - `/api/git/grep?rev=&q=` searches nonbinary files for one nonempty line of text (up to 4096 UTF-8 bytes, no NUL); `&regex=1` reads it as a pattern.
      The [result](formats.md#apigitgrep-payload) marks truncation at 100 hits or 256 KiB of git output, and when git warns that it could not read part of the tree.
      A grep that takes over three seconds is killed and answers `422`.
    - `/api/git/text?rev=&path=` returns highlighted file text, cut at 1 MiB on a line boundary unless `whole=1`; binary content has no text, and a file over 20 MiB answers `413`
    - `/api/git/blob?rev=&path=` serves a file's bytes at a revision, or from disk for `WORKTREE` (a regular file git lists, never through a symlink); an image is typed by extension, anything else is `application/octet-stream` with `Content-Disposition: attachment`; every blob response carries `Content-Security-Policy: sandbox; default-src 'none'; frame-ancestors 'none'` and `X-Content-Type-Options: nosniff`, so a repository file opened directly runs under no origin; a file over 20 MiB answers `413`
    - `/api/git/blame?rev=&path=` returns per-line attribution; its caps and refusals match `/api/git/text`, including `whole=1`
    - blame preserves historical paths and line numbers, including before a rename
    - a blame date is ISO 8601 at the author's own offset, as `git log --format=%aI` prints it; working-tree blame uses checked file bytes against HEAD, with an empty `sha` and `date` and author `not committed` for uncommitted lines
    - blob, text and blame share a working-tree reader that refuses ancestor and leaf symlinks, paths resolving outside the repository, and non-regular files
    - a revision or path starting with `-`, an unknown revision, a graph ref neither listed in `/api/git/refs` nor a verified full sha, or a path in neither tree answers `422`
- working-tree text: `GET /api/files/text?path=` returns the complete UTF-8 text and its SHA-256 `digest`, with both null when the file is absent
    - `POST` `/api/files/text` accepts `{path, text, digest}`; a matching digest saves the text, and null creates only if absent
    - a mismatch returns 409; no force flag bypasses this check
    - both routes require the sign-in header and refuse hidden path components, symlinks, hardlinks, special files, binary content and invalid UTF-8; files are limited to 20 MiB
    - saves preserve CRLF line endings and create no directories; these routes neither stage nor commit
- preview capabilities: signed-in `POST /api/files/preview` accepts `{rev, path, ignored, digest}` and returns a random `key`, a frame `url`, the resolved `rev`, `kind` and full remote addresses in `images` and `media`
    - markdown requires the digest from `/api/git/text`; a mismatch returns 409, and the server keeps the rendered snapshot until close
    - `POST /api/files/preview/renew` and `POST /api/files/preview/close` take `{key}` and require the sign-in header; a key expires after 30 seconds without renewal
    - a renewal answers `{ok, changed}`; `changed` is true when the working-tree file's bytes differ from the ones the frame shows, or the file no longer reads
    - `GET /preview/<key>/<path>` reads through the Files blob reader with the opened revision and ignored-file permission; query parameters cannot change either
    - HTML and markdown documents require `Sec-Fetch-Dest: iframe`; the reader checks resource destinations and media types
    - missing metadata, standalone documents, objects and embeds receive a plain 403; browser previews need HTTPS or localhost for Fetch Metadata
    - every preview response carries a sandbox CSP and `Referrer-Policy: no-referrer`
    - signed-in `POST /api/files/preview/scripts` takes `{key}` and grants inline and repository scripts to the opened HTML document until close
    - a granted key serves files only from the page's folder and below
    - `POST /preview/<key>/<page>` accepts URL-encoded fields from the opened working-tree HTML frame, up to 1 MiB and 1024 fields, and answers `204 No Content`, so the frame keeps its page
    - this submission holds one proposal in memory and writes nothing
    - signed-in `POST /api/files/preview/answers` takes `{key}` and returns `{pending, shown}`; the UI asks each second while a working-tree HTML preview is open and no dialog is
    - `pending` is null or the Edit route's `{path, text, digest}` for the sibling answers file, plus `dropped`: the names the saved file holds and the submission lacks, and `sessions`: the live sessions working in this checkout; a proposal comes once
    - `shown` is null when the page the frame last loaded has no answers file, else `{path, reason}`, where `reason` is null when the page shows the saved answers and otherwise says why it shows none
    - confirmation sends the displayed proposal to `/api/files/text`; a disk change refuses the save
    - markdown runs only its nonce-authorized owned script and escapes raw HTML
    - signed-in `POST /api/files/preview/remote` accepts only `{key}` and permits the snapshot's remote image origins in `img-src` and video/audio origins in `media-src` until close; it accepts no host list
    - other resource types gain no remote permission; scheme-relative image addresses use HTTPS
- composer preview: `POST` `/api/parallel_preview` reads the draft and returns its tasks and attempt counts without starting a run
- typed picks: `POST` `/api/pick` answers a `/model`, `/effort` or `/preset` line for a message that starts an execution
- Git writes (`POST`): `/api/git/{stage,unstage,discard,commit,branch,switch}` (409 while a session is live in the checkout, 422 for git's own refusal), `/api/git/fetch`
- new work (`POST`): `/api/session/new` starts fixed argv with the task after `--`; `/api/machine/{create,run}` drafts a machine or starts one from the list of authored files
- session writes (`POST`): `/api/session/<id>/{steer,approve,answer,draft,merge,undo,fork,resume,review,stop,stop_child,compact,clear,remove}`
- finding writes (`POST`): `/api/session/<id>/findings/<fid>/{fix,resolve,reopen}`, `/api/session/<id>/findings/fix` ([finding actions](#finding-actions-api))
- machine writes (`POST`): `/api/machine/<name>/{poke,stop,steer,approve,answer,draft}`
    - `poke` leaves inert JSON in the instance's signal file for a waiting machine; `stop` writes its stop marker
    - `steer`, `approve`, `answer` and `draft` target the current agent state's directory
- maintenance (`POST`): `/api/sessions/{prune,remove_asks}`, `/api/config`, `/api/config/entry`, `/api/config/entry/remove`, `/api/config/preset`, `/api/config/preset/remove`, `/api/config/reviewer`, `/api/config/reviewer/remove`
    - prune and config-set use fixed agent6 subcommands
- `/api/session/new`, `/api/session/<id>/steer` and `/api/session/<id>/resume` take `images`, a list of [inline images](formats.md#imagebody)
- session rows, session snapshots and machine snapshots list their fields, the operator's words and the spend among them, on [Formats](formats.md#cli-json)
- roster writes use the [typed request bodies](formats.md#reviewerbody) for additions and [removals](formats.md#removereviewerbody)
- writes use the shared config writer or the CLI's spawn and answer-file contracts; answers write only the addressed run's answer files
    - session ids, machine names, target state directories and answer ids each validate to one path component
- the page and its PWA assets, served without the token (they hold no state): `/`, `/manifest.webmanifest`, `/service_worker.js`, `/icon.svg`, `/favicon.svg`

Session snapshots and streams use the hub's status label, including the mode and the merge state on ended runs.
A child's status names the parent's chain when the parent merge covers its work.
A child with later unmerged commits reads `unmerged`.
A session stream's first frame folds the whole log as it stands at connect.
Idle session streams refresh disk-backed state (shell results, the merge mark) on each heartbeat and send a frame when it changed.
Heartbeats run every 15 seconds, including after the run ends.

A run or draft `/diff` without `sha` returns its latest journaled commit, or 422 with `no commit yet`.
With `cumulative=1`, the patch covers the chain through that commit.
A child whose commit is not yet in the parent's repository serves the single patch from its journal.
The preview has `recorded: true` and a `note` when it is truncated or an older record may be truncated.
A missing preview or a cumulative request before import returns 422 with the reason.

## Finding actions API

`GET /api/session/<id>/findings` returns the shared review evidence and its `version`, with open finding rows.
`?status=all` includes resolved rows.

`POST /api/session/<id>/findings/<finding-id>/{fix,resolve,reopen}` calls the same application path as the [CLI finding actions](usage.md#review-and-findings).
Fix builds steering text from stored evidence, never a request-supplied instruction.
Resolve and Reopen validate reasons and duplicate references before writing.
The [finding action format](formats.md#findingaction) defines concurrency checks and idempotency.

- A completed action returns the [action result](formats.md#actionresult).
  A queued live action returns 202; repeat its request ID to read the result without resending it.
- `POST /api/session/<id>/findings/fix` takes a [batch Fix body](formats.md#fixmanybody): the finding IDs, or `all_open` for every open finding without a queued Fix.
  It answers one result per finding under `results`, 202 while any is queued, and 409 when no finding qualifies.
- Unknown records return 404, stale versions and conflicting actions return 409, and invalid action fields return 422.

`GET /api/git/findings?base=<revision>&head=<revision>` returns recorded findings and whether both displayed trees match each observation.
Working-tree comparisons match no observation.

`GET /api/reviews/<panel_id>` returns the recorded target and changed files.
Its `/diff?path=<path>` and `/file?side=<base-or-head>&path=<path>` routes read those trees, not the checkout.
The diff route accepts either path of a rename.
Both content routes mark truncation and accept `whole=1` with the Git page's size limits.
An unknown panel or file returns 404; invalid paths and sides return 422; unreadable panel evidence returns 409.

Compare links retain `panel`, `finding`, `path` and `side` query parameters across reloads.

Finding routes include `line_origin` on each observation and the latest evidence on each finding.

</details>

## Remote access (Tailscale)

The server binds `127.0.0.1` by default and speaks plain HTTP.
For remote access, put [Tailscale](https://tailscale.com) in front of the loopback bind:

```bash
agent6 web                # keep it on 127.0.0.1:7658
tailscale serve --bg 7658 # HTTPS + WireGuard, reachable on your tailnet
```

- the tailnet decides who reaches the server and `tailscale serve` terminates HTTPS; each browser still [signs in](#sign-in) with the secret
- a non-loopback bind sends the secret and the token over plain HTTP, where anyone on the network path can read them and then drive the agent, so it refuses without an opt-in: [`[web].allow_non_loopback = true`](config.md#web), or `--allow-non-loopback` for a host given with `--host`

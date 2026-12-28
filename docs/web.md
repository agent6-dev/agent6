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

The server requires a secret.
Unless you set your own, it makes one and prints it when it starts:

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
agent6 web --secret 'a phrase of your own'        # wins over the variable, and shows in the process list (ps)
```

## Remote access (Tailscale)

The server binds `127.0.0.1` by default and speaks plain HTTP.
For remote access, put [Tailscale](https://tailscale.com) in front of the loopback bind:

```bash
agent6 web                # keep it on 127.0.0.1:7658
tailscale serve --bg 7658 # HTTPS + WireGuard, reachable on your tailnet
```

- The tailnet decides who reaches the server and `tailscale serve` terminates HTTPS; each browser still [signs in](#sign-in) with the secret.
- A non-loopback bind sends the secret and the token over plain HTTP ([Security](security.md#web-ui)), so it refuses without an opt-in: [`[web].allow_non_loopback = true`](config.md#web), or `--allow-non-loopback` for a host given with `--host`.
- Copy controls need HTTPS or localhost, as the browser's clipboard does: over plain HTTP on a LAN address none shows.

## Pages

Answer prompts on any page that shows the run.
On the run, machine and **Questions** pages, answers stay in a [draft](usage.md#answer-questions-and-approvals) until **Send**.
Paste or drop an image into the Sessions or run composer, or press **Image…**, to send [images with the message](usage.md#files-and-images-in-a-message).
**?** outside a field lists the keyboard shortcuts.

| Page | Shows |
|---|---|
| Sessions | The repository's sessions, and a composer that starts a run, a plan or an ask with a preset, a role or model, a new Git worktree, a plan and a spending limit. |
| Session view | The live conversation, the same folded transcript the CLI and TUI render, with tool calls, budget, task graph, findings, children and diff. Its composer takes [slash commands](slash-commands.md) for a live or ended run. |
| Questions | The repository's open question sets, answered in place, including [queued questions and those from ended runs](usage.md#answer-questions-and-approvals). |
| State machines | Instances, `machine create` drafts and authored machine files, to create, run, resume or restart. |
| Machine view | The state overview with the status and its reason, the path taken, when a parked machine wakes, and the conversation of the agent state the machine is in, or last ran. |
| Config | Every setting with value and source, one section per table. Click a row to set it, or to add or remove an entry of its table (a provider, an MCP server, a skill, a reviewer). Secrets never shown. |
| Git | The commit graph, a commit's files and diffs, a compare of any two revisions and the working tree, over the repository `agent6 web` was started in. |
| Files | The working tree of the checkout where you started `agent6 web`, or the files of a commit chosen in the revision box. |

Start a machine on the State machines page and watch the current state stream, answering its approvals and questions in place:

<video controls muted loop playsinline preload="metadata" class="no-lightbox">
  <source src="/screenshots/out/web-machine.webm" type="video/webm">
</video>

### Session view

- To resume, choose the preset, model and effort above the composer and send a follow-up.
- In **Findings**, choose **Resolve…**, pick a [disposition](usage.md#review-and-findings) and give a reason.
  To request fixes for all eligible findings, choose **Fix all open…** or **Resume to fix all open…**.
- **Receipt** on the Findings card shows Testing, Review, Children and How to revert from the [recorded session evidence](usage.md#review-and-findings).
  **Ask a session to revert…** fills the Sessions page's new-work composer with a proposed task; it does not submit the task or run a git command.
- A click on a line number in the diff card quotes that line into the composer, with its path, side and commit.

### Machine view

The entry submits as **Steer** (into the current state) or **Message** (a `poke` a waiting machine's next tool reads).
**Stop…** parks the instance at its next transition, or at once in a sleeping `wait`, and `machine run` resumes it.

### Git page

- While a session is live in this checkout, agent6 refuses to stage, unstage, discard, commit, switch branches or create a branch at HEAD.
- Push, pull, rebase, amend and reset stay in your terminal.
- A commit takes your message and the repository's Git identity.
- A discard restores one tracked file from the index, losing its unstaged edits, and never deletes untracked files.
- To compare a range, open one commit, then Shift+click another row, or focus it and press Shift+Enter; on a phone, choose both revisions in **Compare**.
  The ancestor becomes the base, and the working tree is always the head.

| Button | Brings |
|---|---|
| **Fetch** | the chosen remote's branches into `<remote>/<branch>`, pruning deleted branches there ([what a fetch contacts](security.md#git)) |
| **Fetch PR** | one pull request into `<remote>/pr/<number>` (the remote's `refs/pull/<number>/head`, as GitHub, Gitea and Forgejo name it), left selected for **Review…**; nothing is merged, and no branch, tag or checkout moves |

agent6's git has no terminal to ask on: over ssh, load the key into an ssh agent (`ssh-add`) and connect to the host once yourself to accept its key.

### Files page

- **Search file contents** finds case-sensitive text at the selected revision; with **regex** it reads the text as a Perl-compatible pattern, as `git grep -P` does.
- Markdown renders in a sandboxed frame, with any raw HTML shown as its source.
  An HTML file's **Preview** shows it in a sandboxed frame, with repository CSS and images at the listed revision.
- HTML scripts are off by default; previews need HTTPS or localhost and refuse direct tabs ([preview containment](security.md#web-ui)).
- In working-tree markdown, click a checkbox and choose **Save** to change only its mark if the file still matches the preview.
- **Edit…** loads the complete working-tree text file, up to 20 MiB, even when the source preview is cut.
  If the file changes on disk, the editor keeps your draft and shows the disk version.
  Choose **Load new file** to replace your draft, **Overwrite with mine** to replace the disk version or **Save as new file** to keep both.

A working-tree HTML page can collect answers:

| Part | Rule |
|---|---|
| The form | `<form method="post">` with no `action`; an answer page is one form, since a Send writes the file whole |
| Save | writes `<page name>.answers.json` instead of editing the HTML; Cancel writes nothing |
| **Tell &lt;session&gt;** | after Save, sends `Saved form answers from <page> to <answers file>.` as an ordinary message to a session live in this checkout |
| Saved answers | each time the frame loads the page, a control with a `name`, not `disabled`, shows what the answers file holds; neither file changes |

## Links

| Link | Opens |
|---|---|
| `#/git/commit/<sha>` | a commit, scrolled to its graph row; `?path=<historical path>&line=<original line>` opens and scrolls to that file's diff |
| `#/git/compare/<base>..<head>` | a comparison |
| `#/git/worktree` | the working tree's uncommitted changes |
| `#/files/<rev>/<path>` | a file, with `WORKTREE` for the working tree; the revision is the one picked, so a link to `HEAD` or a branch follows it |
| `?line=<number>` on a file link | Source at that line, counted from 1 |
| `?anchor=<id>` on a markdown link | **Rendered**, scrolled to the heading with that id, without changing the saved view |
| `?view=preview` on an HTML link | its **Preview**; `&anchor=<id>` scrolls it to the element with that id, as `#<id>` inside the page does, and an id the page lacks opens it at the top |

## Highlighting

By default, `tree-sitter-language-pack` downloads a missing grammar from its GitHub releases on the first request to highlight that language.
Offline, a file in a language not yet cached shows as plain text.

## Notifications and installing (PWA)

The page installs as an app (phone home-screen icon or desktop window).
**Turn on notifications**, under **Maintenance** on the Sessions page or on a machine view, asks the browser for permission.
An open Sessions or State machines page then pops a desktop OS notification when a session starts waiting on an answer or ends, and keeps watching in a background tab.
An open machine view pops one for that machine's `machine.notify` and its end.
For a phone not open on the page, point [`[notify].on_event`](config.md#notify-optional) at a push service.

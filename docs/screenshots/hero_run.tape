# The TUI hero source: one real agent6 run in the run TUI, served from the
# committed CLI cassette by llm_proxy.py (replay, no key). hero_run.sh seeds the
# buggy stats repo, starts the proxy, and records this; hero.sh cuts it.
#
# Arc: the gate's baseline run asks its approval at once (run_commands=ask):
# Tab, then y allows it from the approval row -> conversation with detail on (reasoning
# streams live) -> dashboard -> the model's own verify call docks the approval
# row again; Tab, y -> verify passes, auto-commit, the diff pane fills -> the run
# ends and the TUI holds the payoff; Ctrl+Q leaves -> back in via `agent6 tui`:
# the hub lists the finished run -> a new session whose task is `/parallel 2`
# starts two children -> the dashboard's children table; Tab, m messages the
# first. Each approval pauses its run until its answer, so the beats after it
# are tape-timed, not race-timed: both children wait on their baseline approval
# while the message is typed.
#
# The first run works in a worktree, so the checkout the children are cloned
# from stays clean and still holds the failing test.
#
# 1600x900 at FontSize 17: the hero is read at README width, so fewer, larger
# cells beat the docs tapes' 1280x720/13.
Output docs/screenshots/out/hero-src-tui.webm

Require agent6

Set Shell bash
Set FontFamily "JetBrains Mono"
Set FontSize 17
Set Width 1600
Set Height 900
Set Padding 24
# agent6-dark, the TUI's own branded palette (src/agent6/ui/tui/theme.py):
# a near-black teal, the cyan brand's neutral, so the recordings look like
# the product rather than like a generic terminal theme.
Set Theme {"name": "agent6-dark", "background": "#0f1414", "foreground": "#c0caf5", "cursor": "#06F5F3", "selection": "#1e2626", "black": "#161c1c", "red": "#f7768e", "green": "#9ece6a", "yellow": "#e0af68", "blue": "#7aa2f7", "magenta": "#bb9af7", "cyan": "#06f5f3", "white": "#c0caf5", "brightBlack": "#6e6e78", "brightRed": "#ff8fa3", "brightGreen": "#b4e07f", "brightYellow": "#ffa62b", "brightBlue": "#9cbcff", "brightMagenta": "#d3b4ff", "brightCyan": "#66fffd", "brightWhite": "#f2f4ff"}
Set Framerate 8
# The TUI draws its theme in 256 approximate colours without this.
Env COLORTERM "truecolor"

# The hero opens mid-flight: launch happens hidden, capture starts on the live
# run.
Hide
Type "cd ${AGENT6_DEMO_REPO:-.}" Enter
Type "export PYTHONDONTWRITEBYTECODE=1" Enter
Type "clear" Enter
Type `agent6 run --tui --worktree "A test in tests/test_stats.py is failing. Find and fix the bug in src/stats.py so the whole suite passes. Keep the change minimal."`
Enter
# The worktree is cut and the baseline approval docks while hidden; the run
# waits there for its answer.
Wait+Screen@60s /approval needed/
Show

# Answer the baseline approval from the row.
Sleep 2s
Tab
Sleep 400ms
Type "y"
Sleep 600ms
Ctrl+T
Sleep 10.5s
Ctrl+D
Sleep 9s
# The model's verify call docks the row on the dashboard ~9s after the flip
# and pauses the run; let it rest, then Tab out of the composer (a letter
# typed there is text) and allow. A late row is waited for hidden, so the
# recording keeps the times hero.sh cuts at.
Hide
Wait+Screen@60s /approval needed/
Show
Sleep 1.5s
Tab
Sleep 500ms
Type "y"
Sleep 6s
# The run has ended and the TUI holds the payoff; leave it and come back in
# through the hub.
Ctrl+Q
Sleep 1s
Hide
Type "clear" Enter
Type "agent6 tui" Enter
# The hub lists the finished run before the recording resumes.
Wait+Screen@60s /passed . unmerged/
Sleep 500ms
Show
Sleep 2.5s
Type "n"
Sleep 800ms
Type@40ms "/parallel 2 -- Fix the failing test in tests/test_stats.py"
Sleep 1.5s
Enter
# The children are cloned and started, then each parks on its baseline approval.
Sleep 10s
Hide
Wait+Screen@60s /approval needed/
Show
Ctrl+D
Sleep 2s
Tab
Sleep 600ms
Type "m"
Sleep 800ms
Type@40ms "Keep the change minimal."
Sleep 600ms
Enter
Sleep 3s

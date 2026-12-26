# CLI demo for the docs: a real agent6 run from the terminal fixing a class rename across a package, from a TASK.md.
# Not faked logs -- a real `agent6 run` whose
# LLM calls are served from a recorded cassette by llm_proxy.py (replay mode, no
# key), so the run is real (loop, tools, verify, commit) and deterministic.
# rename_demo.sh starts the proxy, seeds the shop rename task, and records this.
#
# Beats (one continuous scroll, like a real terminal -- no clears): a failing
# test -> hand it to agent6 (it finds + fixes the bug, reasoning streamed) ->
# `sessions diff` (the one-line fix, the payoff) -> `attach --raw --since` (the
# event-log detail: verify passed, auto-commit, finish) -> `sessions show` (status).
#
# This tape is pure typing (no shortcut keys), so rename_demo.sh renders it straight
# with no keystroke-toast overlay pass.
#
# 1280x720 / Framerate 8, matching the other tapes.
Output docs/screenshots/out/rename-demo.webm

Require agent6

Set Shell bash
Set FontFamily "JetBrains Mono"
Set FontSize 13
Set Width 1280
Set Height 720
Set Padding 14
# agent6-dark, the TUI's own branded palette (src/agent6/ui/tui/theme.py):
# a near-black teal, the cyan brand's neutral, so the recordings look like
# the product rather than like a generic terminal theme.
Set Theme {"name": "agent6-dark", "background": "#0f1414", "foreground": "#c0caf5", "cursor": "#06F5F3", "selection": "#1e2626", "black": "#161c1c", "red": "#f7768e", "green": "#9ece6a", "yellow": "#e0af68", "blue": "#7aa2f7", "magenta": "#bb9af7", "cyan": "#06f5f3", "white": "#c0caf5", "brightBlack": "#6e6e78", "brightRed": "#ff8fa3", "brightGreen": "#b4e07f", "brightYellow": "#ffa62b", "brightBlue": "#9cbcff", "brightMagenta": "#d3b4ff", "brightCyan": "#66fffd", "brightWhite": "#f2f4ff"}
Set Framerate 8
# The TUI draws its theme in 256 approximate colours without this.
Env COLORTERM "truecolor"

Hide
Type "cd ${AGENT6_DEMO_REPO:-.}" Enter
# A run warns of each PATH folder its commands cannot run programs from; the caller's stay out.
Type `alias agent6="$(command -v agent6)" && export PATH=/usr/local/bin:/usr/bin:/bin` Enter
# The diff is taller than the screen; a pager would take the later commands as its keys.
Type "export GIT_PAGER=cat" Enter
Type "export PS1='$ '" Enter
# Don't let the pre-show test write __pycache__ (it would dirty the worktree and
# the run would refuse to start under dirty_tree = "ask").
Type "export PYTHONDONTWRITEBYTECODE=1" Enter
Type "clear" Enter
Show

# 1. The failing suite, then hand the bug to agent6.
Sleep 1s
Type@55ms "python3 -m unittest -q"
Enter
Sleep 2.5s
Type@55ms `agent6 run "Complete the task described in TASK.md"`
Enter
# The replayed run streams to its summary, then waits at the follow-up prompt
# ("next (/exit to finish):"); typing the next command earlier would steer the
# run instead of the shell and garble the scroll.
Wait+Screen@90s /next \(.exit to finish\)/
Sleep 2s
Type@55ms "/exit"
Enter
Sleep 1.5s

# 2. The fix it made: base -> run branch, one minimal diff.
Type@55ms "agent6 sessions diff"
Enter
Sleep 5s

# 3. The event log behind it: verify passed, auto-commit, finish_session.
Type@55ms "agent6 attach --raw --since 14"
Enter
Sleep 7s

# 4. Final liveness + cost.
Type@55ms "agent6 sessions show"
Enter
Sleep 4.5s

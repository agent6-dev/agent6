# agent6 TUI tour: captures the release screenshots with vhs
# (https://github.com/charmbracelet/vhs).
#
#   bash docs/screenshots/generate.sh        # seeds fixtures, runs this tape
#
# Drives hub -> config -> search -> help -> log -> findings -> receipt ->
# conversation -> dashboard
# and writes one PNG per stop. Requires `vhs`, `ffmpeg`, and `agent6` on
# PATH. generate.sh exports XDG_STATE_HOME / XDG_CONFIG_HOME / XDG_CACHE_HOME /
# AGENT6_DEMO_REPO (seeded, isolated) before invoking vhs; the tape inherits
# them. Hub stops use its direct key bindings (Enter/l/c/?/q and /); inside the
# run app the composer bar owns plain letters, so only its priority chords
# (Ctrl+D, PageUp, Esc) are used. The config/search/help/log screens are
# captured from the freshly mounted hub BEFORE entering the run, because
# hub<->run are separate apps and the app restart drops the first keystroke
# that follows it.
#
# This tape's job is the PNGs. vhs requires an Output, but this recording is a
# throwaway -- the tour.webm video is recorded separately by reel.tape (no
# Screenshots, so the toast timeline stays accurate). The wide
# 1920x1080 terminal keeps the dashboard's tool table and diff from clipping.
Output docs/screenshots/out/_capture.webm

Require agent6

Set Shell bash
Set FontFamily "JetBrains Mono"
Set FontSize 16
Set Width 1920
Set Height 1080
Set Padding 16
# agent6-dark, the TUI's own branded palette (src/agent6/ui/tui/theme.py):
# a near-black teal, the cyan brand's neutral, so the recordings look like
# the product rather than like a generic terminal theme.
Set Theme {"name": "agent6-dark", "background": "#0f1414", "foreground": "#c0caf5", "cursor": "#06F5F3", "selection": "#1e2626", "black": "#161c1c", "red": "#f7768e", "green": "#9ece6a", "yellow": "#e0af68", "blue": "#7aa2f7", "magenta": "#bb9af7", "cyan": "#06f5f3", "white": "#c0caf5", "brightBlack": "#6e6e78", "brightRed": "#ff8fa3", "brightGreen": "#b4e07f", "brightYellow": "#ffa62b", "brightBlue": "#9cbcff", "brightMagenta": "#d3b4ff", "brightCyan": "#66fffd", "brightWhite": "#f2f4ff"}
# The TUI draws its theme in 256 approximate colours without this.
Env COLORTERM "truecolor"

Hide
Type "cd ${AGENT6_DEMO_REPO:-.}" Enter
Type "clear" Enter
Show

# --- the hub: run history for the repo -----------------------------------
# Wait for the hub to finish scanning runs + render before the shot.
Type "agent6 tui" Enter
Wait+Screen@60s /merry-fountain/
Sleep 1s
Screenshot docs/screenshots/out/01-hub.png

# --- the config page (c): every value + where it came from ---------------
Type "c"
Wait+Screen@30s /agent6 . config/
Sleep 1s
Screenshot docs/screenshots/out/03-config.png

# --- search the settings (/) ---------------------------------------------
Type "/"
Sleep 700ms
Type "sandbox"
Sleep 1.5s
Screenshot docs/screenshots/out/04-config-search.png
Escape
Sleep 500ms
Escape
Sleep 1s

# --- the keys & actions help (?) -----------------------------------------
Type "?"
Sleep 1.5s
Screenshot docs/screenshots/out/08-help.png
Escape
Sleep 1s

# --- the event log of the selected run (l), straight from the hub --------
Type "l"
Sleep 1.5s
Screenshot docs/screenshots/out/09-logs.png
Escape
Sleep 1s

# --- the reviewed run's findings and receipt -----------------------------
# The selection starts on the top row: the hub lists by last activity, and the
# run with two open warnings is the newest.
Type "v"
Sleep 2.5s
Screenshot docs/screenshots/out/06-findings.png
Type "e"
Sleep 2s
Screenshot docs/screenshots/out/07-receipt.png
Escape
Sleep 800ms
Escape
Sleep 1s

# --- open the top run -> the conversation, the run app's primary view ----
# (assistant turns, tool calls, the composer bar). It opens following the
# end; two pages up centers an assistant turn with its reasoning + tool
# calls instead of the run's tail.
Enter
Sleep 3.5s
PageUp
Sleep 300ms
PageUp
Sleep 1s
Screenshot docs/screenshots/out/05-transcript.png

# --- the live dashboard (Ctrl+D toggles conversation <-> dashboard) ------
# (DAG, budget bar, tool table, reasoning stream, log tail, diff)
Ctrl+D
Sleep 3s
Screenshot docs/screenshots/out/02-run-dashboard.png

# --- back to the hub and quit --------------------------------------------
Escape
Sleep 2s
Type "q"
Sleep 1s

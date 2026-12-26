# One agent6 tui session for the tour.webm reel: hub -> open a session (the
# conversation, the run app's primary view) -> dashboard (Ctrl+D) -> back to
# hub -> event log (l) -> findings (v) -> receipt (e) -> config -> search ->
# help -> quit. The whole tour stays inside the TUI (a run is opened with
# Enter, not a new shell command). No Screenshots, which would stall the video
# clock; generate.sh records this and overlays keystroke toasts with
# keystroke_overlay.py to make tour.webm.
#
# Recorded at 1280x720 / Framerate 8: the live dashboard redraws ~5x/s, and at
# this resolution vhs's capture keeps up, so the recording stays at real time
# (~97%). That keeps the overlay's single timeline scale accurate, so the toasts
# match the screen. (The PNGs are captured separately at 1920x1080.)
#
# Holds are paced by how much is on screen: long on the dense conversation,
# dashboard, and config; short on the hub, help, and the transits back. Inside
# the run app the composer bar owns plain letters, so only its priority chords
# (Ctrl+D, Esc) are used. generate.sh exports the seeded AGENT6_* env.
Output docs/screenshots/out/tour-raw.webm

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
Type "clear" Enter
Show

Sleep 1.5s
Type@90ms "agent6 tui"
Enter
Sleep 4s
Enter
Sleep 7s
Ctrl+D
Sleep 6s
Escape
Sleep 3s
Type "l"
Sleep 4.5s
Escape
Sleep 1.5s
Type "v"
Sleep 4s
Type "e"
Sleep 4s
Escape
Sleep 1s
Escape
Sleep 1.5s
Type "c"
Sleep 5.5s
Type "/"
Sleep 700ms
Type@110ms "sandbox"
Sleep 3.5s
Escape
Sleep 0.8s
Escape
Sleep 1.5s
Type "?"
Sleep 3.5s
Escape
Sleep 1.2s
Type "q"
Sleep 1s

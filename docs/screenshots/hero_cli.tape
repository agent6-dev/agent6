# The CLI hero source: the same real run from the plain terminal, served from
# the committed CLI cassette by llm_proxy.py (replay, no key). hero_cli.sh
# seeds the buggy stats repo, starts the proxy, and records this; hero.sh cuts
# it.
#
# Arc: open on the failing suite -> one command hands it to agent6 with a
# metric, the count of passing tests (reasoning and tool calls stream,
# auto-commit, the score reads 3, verify passes) -> `sessions diff` shows the
# fix -> `sessions show` is the receipt.
#
# 1600x900 at FontSize 17, matching the other hero sources.
Output docs/screenshots/out/hero-src-cli.webm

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

# Open on the failing suite, already printed.
Hide
Type "cd ${AGENT6_DEMO_REPO:-.}" Enter
# A run warns of each PATH folder its commands cannot run programs from; the caller's stay out.
Type `alias agent6="$(command -v agent6)" && export PATH=/usr/local/bin:/usr/bin:/bin` Enter
Type "export PS1='$ '" Enter
Type "export PYTHONDONTWRITEBYTECODE=1" Enter
Type "clear" Enter
Type "python3 -m unittest discover -s tests -t . -q"
Enter
Sleep 800ms
Show

Sleep 1.2s
Type@28ms `agent6 run --metric "maximize target 3 -- python3 score.py" "Find and fix the failing test in tests/test_stats.py"`
Enter
# The replayed run streams at model pace (~24s to the summary), then waits at
# the follow-up prompt ("next (/exit to finish):"); typing earlier would steer
# the run instead of the shell. Each late output is waited for hidden, so the
# recording keeps the times hero.sh cuts at.
Sleep 26s
Hide
Wait+Screen@90s /next \(.exit to finish\)/
Show

Type@40ms "/exit"
Enter
Sleep 1.2s

Type@40ms "agent6 sessions diff"
Enter
Sleep 4.5s
Hide
Wait+Screen@60s /return s\[mid\]/
Show

Type@40ms "agent6 sessions show"
Enter
Sleep 4.5s
Hide
Wait+Screen@60s /settings:/
Show
Sleep 1s

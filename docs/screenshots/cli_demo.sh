#!/usr/bin/env bash
# Record the CLI cassette that hero_cli.sh and hero_run.sh replay: a real agent6
# bug-fix run (real loop, tools, verify, commit) whose LLM calls llm_proxy.py
# forwards to OpenRouter and saves.
#
#   bash docs/screenshots/cli_demo.sh record     # live: real key, recaptures the cassette
#
# Writes seed/cli-cassette.jsonl (needs a real key in ~/.config/agent6/secrets.toml).
# The cassette and seed/cli-repo (the buggy stats repo) are committed together;
# the cassette's edits target that exact source.
#
# Needs agent6 and python3 on PATH.
set -euo pipefail

[ "${1:-}" = record ] || { echo "usage: bash docs/screenshots/cli_demo.sh record" >&2; exit 2; }
ROOT="$(git -C "$(dirname "$0")" rev-parse --show-toplevel)"
cd "$ROOT"
SS="$ROOT/docs/screenshots"
PORT=8902
CASSETTE="$SS/seed/cli-cassette.jsonl"

[ -x "$ROOT/.venv/bin/agent6" ] && export PATH="$ROOT/.venv/bin:$PATH"

# The jail needs unprivileged userns; the default Ubuntu 24.04 AppArmor policy blocks it.
sudo sysctl -w kernel.apparmor_restrict_unprivileged_userns=0 >/dev/null 2>&1 || true

TMP="$(mktemp -d)"
DEMO_REPO="/tmp/acme-stats"
trap 'kill "${PROXY_PID:-0}" 2>/dev/null || true; rm -rf "$TMP" "$DEMO_REPO"' EXIT
export XDG_CONFIG_HOME="$TMP/config"
export XDG_STATE_HOME="$TMP/state"
# Tree-sitter grammars stay in the caller's cache home: an empty one downloads each at first use.
export TREE_SITTER_LANGUAGE_PACK_CACHE_DIR="${XDG_CACHE_HOME:-$HOME/.cache}"
# Model listings are cached under the cache home.
export XDG_CACHE_HOME="$TMP/cache"
mkdir -p "$XDG_CONFIG_HOME/agent6"

# The provider points at the proxy; the tool network stays private.
cat > "$XDG_CONFIG_HOME/agent6/config.toml" <<EOF
[sandbox]
network = "session"
run_commands = "allow"
protect_git = "auto"
[git]
dirty_tree = "ask"
branch_per_run = true
[git.commit]
name = "agent6 demo"
email = "demo@agent6.dev"
[budget]
max_usd = 0.50
max_tokens_fallback = 2000000
[harness]
verify.command = ["python3", "-m", "unittest", "discover", "-s", "tests", "-t", "."]
[providers.openrouter]
backend = "openai"
base_url = "http://127.0.0.1:${PORT}/api/v1"
[models.default]
model = "openrouter/moonshotai/kimi-k2.6"
[models.planner]
model = "openrouter/moonshotai/kimi-k2.6"
[models.reviewer]
model = "openrouter/moonshotai/kimi-k2.6"
EOF

# The starting repo: the buggy median() + failing test.
rm -rf "$DEMO_REPO"
mkdir -p "$DEMO_REPO"
cp -r "$SS/seed/cli-repo/." "$DEMO_REPO/"
git -C "$DEMO_REPO" init -q
git -C "$DEMO_REPO" -c user.email=demo@agent6.dev -c user.name="agent6 demo" add -A
git -C "$DEMO_REPO" -c user.email=demo@agent6.dev -c user.name="agent6 demo" commit -qm "stats: mean + median"

TASK="A test in tests/test_stats.py is failing. Find and fix the bug in src/stats.py so the whole suite passes. Keep the change minimal."

command -v agent6 >/dev/null || { echo "cli_demo.sh: missing agent6" >&2; exit 1; }
[ -r "$HOME/.config/agent6/secrets.toml" ] || { echo "cli_demo.sh record: need ~/.config/agent6/secrets.toml" >&2; exit 1; }
cp "$HOME/.config/agent6/secrets.toml" "$XDG_CONFIG_HOME/agent6/secrets.toml"
chmod 600 "$XDG_CONFIG_HOME/agent6/secrets.toml"
echo "cli demo: RECORD -> $CASSETTE"
AGENT6_PROXY_MODE=record AGENT6_PROXY_UPSTREAM=https://openrouter.ai \
  AGENT6_PROXY_CASSETTE="$CASSETTE" AGENT6_PROXY_PORT="$PORT" \
  python3 "$SS/llm_proxy.py" & PROXY_PID=$!
sleep 1
( cd "$DEMO_REPO" && agent6 run "$TASK" )
echo "cli demo: captured $(grep -c . "$CASSETTE") exchanges"
echo "cli demo: the fix the agent made:"
git -C "$DEMO_REPO" --no-pager diff

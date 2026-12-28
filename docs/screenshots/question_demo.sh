#!/usr/bin/env bash
# Record or replay a terminal run that queues a question, the answer to it and the resume that
# reads the answer. The three outputs go to stdout; the home page's sample is cut from a replay.
#
#   bash docs/screenshots/question_demo.sh            # replay (default): no key
#   bash docs/screenshots/question_demo.sh record     # live: real key, recaptures the cassette
#
# record forwards each LLM call to OpenRouter and saves the responses into
# seed/question-cassette.jsonl (QUESTION_CASSETTE names another file). agent6 then reads the
# caller's own config home, which holds the key, with this script's config as a --config layer.
# The model decides whether to ask: when the run queues no question, `agent6 answer` fails and
# the cassette is not one to commit.
#
# Needs agent6 and python3 on PATH.
set -euo pipefail

MODE="${1:-replay}"
ROOT="$(git -C "$(dirname "$0")" rev-parse --show-toplevel)"
SS="$ROOT/docs/screenshots"
PORT=8909
CASSETTE="${QUESTION_CASSETTE:-$SS/seed/question-cassette.jsonl}"
TASK="round the results. ask if unsure, i'll answer when i'm back"
ANSWER="Round to whole numbers and fix the bug"

[ -x "$ROOT/.venv/bin/agent6" ] && export PATH="$ROOT/.venv/bin:$PATH"
# A caller without a terminal can carry its own away mode; this run takes the default.
unset AGENT6_DETACHED_AWAY

TMP="$(mktemp -d)"
trap 'kill "${PROXY_PID:-0}" 2>/dev/null || true; rm -rf "$TMP"' EXIT
CALLER_CONFIG_HOME="${XDG_CONFIG_HOME:-}"
export XDG_CONFIG_HOME="$TMP/config"
export XDG_STATE_HOME="$TMP/state"
export XDG_CACHE_HOME="$TMP/cache"
mkdir -p "$XDG_CONFIG_HOME/agent6"

cat > "$XDG_CONFIG_HOME/agent6/config.toml" <<EOF
[git.commit]
name = "agent6 demo"
email = "demo@agent6.dev"
[git.worktree]
base_dir = "auto"
[budget]
max_usd = 0.50
[providers.openrouter]
backend = "openai"
base_url = "http://127.0.0.1:${PORT}/api/v1"
[models.default]
model = "openrouter/moonshotai/kimi-k3"
[models.planner]
model = "openrouter/moonshotai/kimi-k3"
[models.reviewer]
model = "openrouter/moonshotai/kimi-k3"
EOF

LAYER=""
if [ "$MODE" = record ]; then
  LAYER="$XDG_CONFIG_HOME/agent6/config.toml"
  if [ -n "$CALLER_CONFIG_HOME" ]; then export XDG_CONFIG_HOME="$CALLER_CONFIG_HOME"; else unset XDG_CONFIG_HOME; fi
  echo "question demo: RECORD -> $CASSETTE" >&2
  : > "$CASSETTE"
  AGENT6_PROXY_MODE=record AGENT6_PROXY_UPSTREAM=https://openrouter.ai \
    AGENT6_PROXY_CASSETTE="$CASSETTE" AGENT6_PROXY_PORT="$PORT" \
    python3 "$SS/llm_proxy.py" >&2 & PROXY_PID=$!
else
  [ -s "$CASSETTE" ] || { echo "question_demo.sh: missing cassette $CASSETTE" >&2; exit 1; }
  printf '[providers.openrouter]\napi_key = "unused-in-replay"\n' > "$XDG_CONFIG_HOME/agent6/secrets.toml"
  chmod 600 "$XDG_CONFIG_HOME/agent6/secrets.toml"
  AGENT6_PROXY_MODE=replay AGENT6_PROXY_CASSETTE="$CASSETTE" AGENT6_PROXY_PORT="$PORT" \
    AGENT6_PROXY_CHUNK_MS=1 python3 "$SS/llm_proxy.py" >&2 & PROXY_PID=$!
fi
sleep 1

a6() { agent6 ${LAYER:+--config "$LAYER"} "$@"; }

REPO="$TMP/acme-temps"
mkdir -p "$REPO"
cp -r "$SS/seed/temps-repo/." "$REPO/"
git -C "$REPO" init -q
git -C "$REPO" -c user.email=demo@agent6.dev -c user.name="agent6 demo" add -A
git -C "$REPO" -c user.email=demo@agent6.dev -c user.name="agent6 demo" commit -qm "temps: conversions"
cd "$REPO"

echo "\$ agent6 run \"$TASK\""
a6 run "$TASK" < /dev/null 2>&1 | tee "$TMP/run.txt"
ID="$(sed -n 's/^\[agent6\] session id: //p' "$TMP/run.txt" | head -1)"
echo "\$ agent6 answer $ID \"$ANSWER\""
a6 answer "$ID" "$ANSWER" 2>&1
echo "\$ agent6 resume $ID"
a6 resume "$ID" < /dev/null 2>&1
if [ "$MODE" = record ]; then
  echo "question demo: captured $(grep -c . "$CASSETTE") exchanges" >&2
fi

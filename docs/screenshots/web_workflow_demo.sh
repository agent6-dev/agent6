#!/usr/bin/env bash
# Web workflow tour video: a run starts three children from the browser, one is
# steered and one stopped, the tour switches between sessions, reads a reviewed
# run's findings and merges the result. The children are real runs: each one
# replays the committed temperature-fix cassette through llm_proxy.py. The other
# sessions are the seeded ones. Recorded with Playwright (web_demo.py --mode
# workflow) as out/web-workflow.webm, with its chapter track out/web-workflow.vtt
# and its poster out/web-workflow.png; no API key.
#
#   bash docs/screenshots/web_workflow_demo.sh       # three children
#   bash docs/screenshots/web_workflow_demo.sh task  # one run, its session review and a fork
#
# Needs `agent6`, `python3` with agent6 and Playwright importable, `ffmpeg`, and
# Playwright's Chromium (see web_demo.sh's header).
set -euo pipefail

ROOT="$(git -C "$(dirname "$0")" rev-parse --show-toplevel)"
cd "$ROOT"
SS="$ROOT/docs/screenshots"
OUT="$SS/out"
PROXY_PORT=8907
WEB_PORT="${WEB_WORKFLOW_DEMO_PORT:-8991}"
MODE=${1:-workflow}
case "$MODE" in
  workflow) REPO=acme-stats; TAPE=temps; PER_CONVERSATION=1; CHUNK_MS=250 ;;
  task) REPO=temperatures; TAPE=task; PER_CONVERSATION=0; CHUNK_MS=350 ;;
  *) echo 'usage: web_workflow_demo.sh [workflow|task]' >&2; exit 2 ;;
esac
CASSETTE="$SS/seed/$TAPE-cassette.jsonl"

[ -x "$ROOT/.venv/bin/agent6" ] && export PATH="$ROOT/.venv/bin:$PATH"

for bin in agent6 python3 ffmpeg ffprobe; do
  command -v "$bin" >/dev/null 2>&1 || { echo "web_workflow_demo.sh: missing tool: $bin" >&2; exit 1; }
done
python3 -c "from playwright.sync_api import sync_playwright" 2>/dev/null || {
  echo "web_workflow_demo.sh: python3 has no playwright; see web_demo.sh." >&2; exit 1; }

# The children's commands run jailed; the jail needs unprivileged userns
# (Ubuntu 24.04 AppArmor blocks it by default).
if [ "$MODE" = workflow ]; then
  sudo sysctl -w kernel.apparmor_restrict_unprivileged_userns=0 >/dev/null 2>&1 || true
fi

TMP="$(mktemp -d)"
# A tour that fails midway leaves its run and children live: stop them first.
trap '( cd "$AGENT6_DEMO_REPO" && agent6 stop --all ) >/dev/null 2>&1 || true
  kill "${PROXY_PID:-0}" "${SERVER:-0}" 2>/dev/null || true; rm -rf "$TMP"' EXIT
export XDG_CONFIG_HOME="$TMP/config"
export XDG_STATE_HOME="$TMP/state"
export AGENT6_DEMO_REPO="$TMP/$REPO"
python3 -m docs.screenshots.workflow_repo "$PROXY_PORT" "$MODE"

echo "web $MODE demo: REPLAY proxy on :$PROXY_PORT <- $CASSETTE"
# One replay per conversation, so each child gets the whole cassette. 250ms
# chunks keep a child working about 45s: long enough to be messaged before its
# last turn and stopped on camera. 350ms chunks let the task tour send its follow-up before
# the recorded read of the tests.
AGENT6_PROXY_MODE=replay AGENT6_PROXY_CASSETTE="$CASSETTE" AGENT6_PROXY_PORT="$PROXY_PORT" \
  AGENT6_PROXY_PER_CONVERSATION="$PER_CONVERSATION" AGENT6_PROXY_CHUNK_MS="$CHUNK_MS" python3 "$SS/llm_proxy.py" & PROXY_PID=$!
sleep 1

echo "web $MODE demo: starting agent6 web on :$WEB_PORT"
# The server requires a secret; web_demo.py signs in with this one, fresh for every tour.
AGENT6_WEB_SECRET="$(python3 -c 'import secrets; print(secrets.token_hex(16))')"
export AGENT6_WEB_SECRET
# Tree-sitter grammars stay in the caller's cache home: an empty one downloads each at first use.
export TREE_SITTER_LANGUAGE_PACK_CACHE_DIR="${XDG_CACHE_HOME:-$HOME/.cache}"
# Child clones live under the cache home. Only the server gets a throwaway one: Playwright
# looks for its browser under the real one.
( cd "$AGENT6_DEMO_REPO" && XDG_CACHE_HOME="$TMP/cache" exec agent6 web --host 127.0.0.1 --port "$WEB_PORT" ) \
  > "$TMP/web.log" 2>&1 &
SERVER=$!
for _ in $(seq 1 40); do
  curl -sf "http://127.0.0.1:$WEB_PORT/" >/dev/null 2>&1 && break
  sleep 0.25
done
curl -sf "http://127.0.0.1:$WEB_PORT/" >/dev/null 2>&1 || {
  echo "web_workflow_demo.sh: agent6 web did not answer on :$WEB_PORT within 10s; its output:" >&2
  cat "$TMP/web.log" >&2
  exit 1
}

mkdir -p "$OUT"
rm -f "$OUT/web-$MODE".{webm,vtt,png}
python3 "$SS/web_demo.py" --url "http://127.0.0.1:$WEB_PORT" --out "$OUT/web-$MODE.webm" --mode "$MODE"
if [ "$MODE" = task ]; then
  ffmpeg -loglevel error -y -i "$OUT/web-task.webm" -frames:v 1 "$OUT/web-task.png"
fi
rm -rf "$OUT/_web_${MODE}_raw"
for f in "web-$MODE".{webm,vtt,png}; do
  [ -s "$OUT/$f" ] || { echo "web_workflow_demo.sh: failed to produce $f" >&2; exit 1; }
done
echo "web $MODE demo: done -> $OUT/web-$MODE.webm"

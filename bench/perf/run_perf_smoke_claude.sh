#!/usr/bin/env bash
# Smoke variant of run_perf_claude.sh — $1 budget (vs $5 for the full run).
#
# Usage:
#   ANTHROPIC_API_KEY=... bash bench/perf/run_perf_smoke_claude.sh
set -euo pipefail
export CLAUDE_BUDGET_USD="${CLAUDE_BUDGET_USD:-1.00}"
exec bash "$(dirname "$0")/run_perf_claude.sh" "$@"

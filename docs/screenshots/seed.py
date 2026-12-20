#!/usr/bin/env python3
"""Install the committed seed fixtures into an isolated agent6 home for screenshots.

Reads docs/screenshots/seed/runs/* and copies each session into agent6's own
runs bucket under ``$XDG_STATE_HOME/agent6/<repo-id>/``, where ``<repo-id>`` is computed for the
demo repo (``$AGENT6_DEMO_REPO`` or cwd). Also writes a demo ``config.toml`` and
``ui.toml`` (theme = agent6-dark) into ``$XDG_CONFIG_HOME/agent6`` so the config and
theme are deterministic. No secrets are written; this never touches the real
``~/.config/agent6`` when both env vars point at temp dirs (which generate.sh does).
"""

from __future__ import annotations

import os
import shutil
import sys
from pathlib import Path

from agent6.paths import global_config_dir, state_dir
from agent6.sessions.layout import bucket_dir

SEED = Path(__file__).resolve().parent / "seed" / "runs"

DEMO_CONFIG = """\
# Demo config used only to render the docs screenshots; no secrets here.
[agent6]
preset = "none"

[sandbox]
isolation = "auto"
network = "session"
run_commands = "ask"
protect_git = "auto"

[git]
dirty_tree = "ask"
branch_per_run = true

[budget]
max_usd = 10.0
max_tokens_fallback = 2000000

[harness]
verify.command = ["uv", "run", "pytest", "-x"]

[providers.anthropic]
backend = "anthropic"
api_key_env = "ANTHROPIC_API_KEY"

[providers.openrouter]
backend = "openai"
base_url = "https://openrouter.ai/api/v1"
api_key_env = "OPENROUTER_API_KEY"

[models.default]
model = "openrouter/moonshotai/kimi-k2.6"

[models.reviewer]
model = "anthropic/claude-sonnet-4-6"

[models.planner]
model = "anthropic/claude-sonnet-4-6"
"""

UI_TOML = '[ui]\ntheme = "agent6-dark"\n'


def main() -> None:
    state_base = os.environ.get("XDG_STATE_HOME")
    config_home = os.environ.get("XDG_CONFIG_HOME")
    if not state_base or not config_home:
        sys.exit("set XDG_STATE_HOME and XDG_CONFIG_HOME (generate.sh does this)")

    demo = Path(os.environ.get("AGENT6_DEMO_REPO") or Path.cwd()).resolve()
    # Through agent6's own layout: a second spelling here silently seeds a
    # directory the hub does not read, and every screenshot renders empty.
    runs_dir = bucket_dir(state_dir(demo), "runs")
    if runs_dir.exists():
        shutil.rmtree(runs_dir)
    runs_dir.mkdir(parents=True)

    # The hub lists runs by their last recorded event, so the journals set the order.
    found = sorted(p.name for p in SEED.iterdir() if p.is_dir())
    for session_id in found:
        shutil.copytree(SEED / session_id, runs_dir / session_id)
    print(f"seeded {len(found)} runs -> {runs_dir}")

    cfg = global_config_dir()
    cfg.mkdir(parents=True, exist_ok=True)
    (cfg / "config.toml").write_text(DEMO_CONFIG, encoding="utf-8")
    (cfg / "ui.toml").write_text(UI_TOML, encoding="utf-8")
    print(f"wrote demo config + theme -> {cfg}")


if __name__ == "__main__":
    main()

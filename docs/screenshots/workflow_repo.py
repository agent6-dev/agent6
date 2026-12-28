#!/usr/bin/env python3
"""Build the task and workflow tours' repositories and config in an isolated agent6 home.

Clones the stats demo bundle into ``$AGENT6_DEMO_REPO`` and commits the temperature module
with its failing test on top, so the children the tour starts have a test to fix from the
committed temperature cassette. Installs the seeded sessions (seed.py), then points the
default model at the replay proxy. The task tour starts with the temperature repo alone.

  python3 -m docs.screenshots.workflow_repo PROXY_PORT [task]   # from the repository root
"""

from __future__ import annotations

import os
import pathlib
import shutil
import subprocess
import sys

from docs.screenshots import seed

from agent6 import paths

SEED = pathlib.Path(__file__).resolve().parent / "seed"

# judges = []: a judge is a model call, and the cassette holds none, so the attempts rank
# by verify result, then cost.
CONFIG = """\
# Config for the workflow tour: the model's answers come from llm_proxy.py; no secrets here.
[sandbox]
network = "auto"
run_commands = "allow"
protect_git = "auto"

[git]
dirty_tree = "ask"
branch_per_run = true

[git.commit]
name = "agent6 demo"
email = "demo@agent6.dev"

[budget]
max_usd = 2.0
max_tokens_fallback = 2000000

[harness]
verify.command = ["python3", "-m", "unittest", "discover", "-s", "tests", "-t", "."]

[harness.parallel]
judges = []

[providers.{provider}]
backend = "openai"
base_url = "http://127.0.0.1:{port}/api/v1"

[models.default]
model = "{provider}/{model}"
"""


def _git(repo: pathlib.Path, *args: str) -> None:
    subprocess.run(["git", "-C", str(repo), *args], check=True)


def main(proxy_port: int, *, task: bool = False) -> None:
    """Create the repository and write the replay config.

    Args:
        proxy_port: The loopback port llm_proxy.py serves the cassette on.
        task: Start with just the failing test and its module, without the workflow's sessions.
    """
    repo = pathlib.Path(os.environ["AGENT6_DEMO_REPO"])
    files = ["temps.py", "tests/test_temps.py"]
    if task:
        (repo / "tests").mkdir(parents=True)
        _git(repo, "init", "--quiet")
        files.extend(["README.md", "tests/__init__.py"])
        provider, model = "replay", "temperatures"
    else:
        bundle = SEED / "stats-demo.bundle"
        subprocess.run(["git", "clone", "--quiet", str(bundle), str(repo)], check=True)
        _git(repo, "fetch", "--quiet", str(bundle), "+refs/agent6/*:refs/agent6/*")
        provider, model = "openrouter", "moonshotai/kimi-k2.6"
    _git(repo, "config", "user.name", "agent6 demo")
    _git(repo, "config", "user.email", "demo@agent6.dev")
    for name in files:
        shutil.copy(SEED / "temps-repo" / name, repo / name)
    _git(repo, "add", *files)
    _git(repo, "commit", "--quiet", "-m", "Add the temperature helpers and their tests")

    if not task:
        seed.main()
    config = paths.global_config_dir()
    config.mkdir(parents=True, exist_ok=True)
    settings = CONFIG.format(port=proxy_port, provider=provider, model=model)
    (config / "config.toml").write_text(settings, encoding="utf-8")
    secrets = config / "secrets.toml"
    secrets.write_text(f'[providers.{provider}]\napi_key = "unused-in-replay"\n', encoding="utf-8")
    secrets.chmod(0o600)


if __name__ == "__main__":
    main(int(sys.argv[1]), task=sys.argv[2:] == ["task"])

"""Build one tool arm and run its tasks in fresh repositories."""

from __future__ import annotations

import argparse
import contextlib
import dataclasses
import decimal
import json
import math
import os
import pathlib
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
import tomllib
import uuid
from collections.abc import Generator, Sequence
from typing import Any

from bench.coreagent import run as coreagent
from bench.tools import grading, journals

ROOT = pathlib.Path(__file__).resolve().parents[2]
ARMS = ("control", "no-docs", "no-patch", "short")
ISOLATION = "full"


@dataclasses.dataclass(frozen=True, slots=True)
class Task:
    """One registered prompt, with a text or numeric key for ask mode."""

    split: str
    prompt: str
    answer: str | int | decimal.Decimal | None = None

    def matches(self, reply: str | None) -> bool:
        """Compare the whole reply to the key, by value for a numeric key."""
        if reply is None or self.answer is None:
            return False
        text = reply.strip().strip("`")
        if isinstance(self.answer, str):
            return text == self.answer
        if not re.fullmatch(
            r"[+-]?(?:(?:\d+|\d{1,3}(?:,\d{3})+)(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?", text
        ):
            return False
        try:
            return decimal.Decimal(text.replace(",", "")) == self.answer
        except decimal.InvalidOperation:
            return False


TASKS = {
    name: Task(split, coreagent.task_prompt(name, coreagent.TASKS[name]))
    for name, split in (("textkit", "dev"), ("bugs", "eval"), ("eventflow", "eval"))
} | {
    "machine-test": Task(
        "dev",
        "Which agent6 command runs a machine bundle's mock tests offline? Reply only with the command, without the bundle path.",
        "agent6 machine test",
    ),
    "docs-budget-exit": Task(
        "eval",
        "In agent6, with which exit code does a run end when it hits a budget cap? Reply with just the number.",
        3,
    ),
    "docs-fallback-tokens": Task(
        "eval",
        "In agent6, what is the default input-plus-output token cap for calls that have no price data? Reply with just the number.",
        2_000_000,
    ),
    "docs-idle": Task(
        "eval",
        "In agent6, how many seconds is the default idle_compact_s for a provider with the anthropic backend? Reply with just the number.",
        240,
    ),
    "docs-keep-chars": Task(
        "eval",
        "In agent6, what is the default value of the compaction setting keep_recent_chars? Reply with just the number.",
        80_000,
    ),
    "docs-max-usd": Task(
        "eval",
        "In agent6, what is the default cap on one run's metered spending, in US dollars? Reply with just the number.",
        10,
    ),
    "docs-panel-fraction": Task(
        "eval",
        "In agent6, below which remaining-budget fraction is the review panel skipped by default? Reply with just the number.",
        decimal.Decimal("0.25"),
    ),
    "docs-retries": Task(
        "eval",
        "With no config overrides, how many red finish certifications does the harness return to the model before accepting a red finish? Reply with just the number.",
        0,
    ),
    "docs-reviewer-minutes": Task(
        "eval",
        "In agent6, after how many minutes is a reviewer that is still running stopped? Reply with just the number.",
        30,
    ),
    "docs-reviewer-turns": Task(
        "eval",
        "In agent6, how many turns may one reviewer take by default? Reply with just the number.",
        20,
    ),
    "docs-root-env": Task(
        "eval",
        "In agent6, which environment variable permits running as root? Reply with just its name.",
        "AGENT6_ALLOW_ROOT",
    ),
    "docs-settled": Task(
        "eval",
        "In agent6 with default settings, after how many consecutive turns with no edit and an unchanged tree does a plain run end as settled once its checks are green? Reply with just the number.",
        12,
    ),
    "docs-snapshots": Task(
        "eval",
        "In agent6, how many blackboard snapshots are kept per machine instance by default? Reply with just the number.",
        5,
    ),
    "plan-cap": Task(
        "eval",
        "Which agent6 run flag caps ChatGPT subscription plan usage in percentage points? Reply only with the flag name.",
        "--max-plan-points",
    ),
}


def archive(build: pathlib.Path, revision: str, arm: str, launcher: pathlib.Path) -> pathlib.Path:
    """Extract the named commit, apply its arm patch and stage the static launcher."""
    src = build / "src"
    src.mkdir()
    with tempfile.TemporaryFile(dir=build) as stream:
        subprocess.run(["git", "archive", revision], cwd=ROOT, stdout=stream, check=True)
        stream.seek(0)
        with tarfile.open(fileobj=stream) as tar:
            tar.extractall(src, filter="data")
    # An enclosing checkout would make git apply skip paths outside its working prefix.
    subprocess.run(["git", "init", "-q"], cwd=src, check=True)
    subprocess.run(
        ["git", "apply", "--allow-empty", src / f"bench/tools/arms/{arm}.patch"],
        cwd=src,
        check=True,
    )
    dest = src / "src/agent6/sandbox/_bin/agent6-jail"
    dest.parent.mkdir(exist_ok=True)
    shutil.copy2(launcher, dest)
    return src


def install(source: pathlib.Path, venv: pathlib.Path) -> pathlib.Path:
    """Install the arm into an offline Python 3.13 environment."""
    subprocess.run(["uv", "venv", "--offline", "--python", "3.13", venv], check=True)
    subprocess.run(
        ["uv", "pip", "install", "--offline", "--python", venv / "bin/python", source],
        env=os.environ | {"AGENT6_SKIP_JAIL_BUILD": "1"},
        check=True,
    )
    return venv / "bin/agent6"


@contextlib.contextmanager
def environment(trial: pathlib.Path, profile: pathlib.Path) -> Generator[dict[str, str]]:
    """Give one run private homes and return any refreshed grant to its dedicated profile."""
    env = {"PATH": "/usr/bin:/bin", "LANG": "C.UTF-8", "AGENT6_DETACHED_AWAY": "deny"}
    if "AGENT6_ALLOW_ROOT" in os.environ:
        env["AGENT6_ALLOW_ROOT"] = os.environ["AGENT6_ALLOW_ROOT"]
    for role in ("AUTHOR", "COMMITTER"):
        env[f"GIT_{role}_NAME"] = "bench"
        env[f"GIT_{role}_EMAIL"] = "bench@localhost"
    for key, folder in (
        ("HOME", "home"),
        ("XDG_STATE_HOME", "state"),
        ("XDG_CACHE_HOME", "cache"),
        ("XDG_DATA_HOME", "data"),
    ):
        (trial / folder).mkdir(mode=0o700)
        env[key] = str(trial / folder)
    # Keep the grant on its own filesystem, outside both the submission and the results.
    with tempfile.TemporaryDirectory(dir=profile, prefix="xdg-") as home:
        config = pathlib.Path(home) / "agent6"
        config.mkdir(mode=0o700)
        env["XDG_CONFIG_HOME"] = home
        shutil.copy2(profile / "config.toml", config / "config.toml")
        secret = profile / "secrets.toml"
        grant = config / secret.name
        if secret.exists():
            os.link(secret, grant, follow_symlinks=False)
        try:
            yield env
        finally:
            if grant.exists():
                grant.replace(secret)


def seed(repo: pathlib.Path, env: dict[str, str]) -> None:
    """Commit the starting tree, including an empty tree for ask."""
    for command in (["init", "-q"], ["add", "."], ["commit", "--allow-empty", "-qm", "seed"]):
        subprocess.run(["git", *command], cwd=repo, env=env, check=True)


def sample(
    binary: pathlib.Path,
    source: pathlib.Path,
    args: argparse.Namespace,
    name: str,
    trial: pathlib.Path,
    row: dict[str, Any],
) -> None:
    """Run one task and attach its measured outcome to the row."""
    task = TASKS[name]
    repo = trial / "repo"
    fixture = source / "bench/coreagent/tasks" / name
    editing = task.answer is None
    repo.mkdir(parents=True)
    if editing:
        shutil.copytree(fixture / "repo", repo, dirs_exist_ok=True)
    limits = "max_usd = 1.0\nmax_tokens_fallback = 100000\n"
    if name.startswith("docs-"):
        limits = (
            "max_usd = 10.0\nmax_tokens_fallback = 2000000\n"
            "[harness]\nmax_turns = 8\nsettled_stop_after = -1\n"
        )
    elif editing:
        limits += '[harness]\nverify.command = ["bash", "verify.sh"]\nparallel.tool = true\n'
    config = trial / "run.toml"
    config.write_text(
        f"[models.default]\nmodel = {json.dumps(args.model)}\neffort = {json.dumps(args.effort)}\n"
        f"[budget]\nmax_plan_points = {args.max_plan_points}\n{limits}"
        f'[sandbox]\nisolation = "{ISOLATION}"\nrun_commands = "{"allow" if editing else "deny"}"\n'
        f"hide_paths = {json.dumps([str(args.profile), str(source.parent)])}\n",
        encoding="utf-8",
    )
    with environment(trial, args.profile) as env:
        seed(repo, env)
        session = uuid.uuid4().hex if editing else None
        command = ["run", "--session-id", session] if session else ["ask", "query"]
        with (trial / "agent.log").open("w", encoding="utf-8") as log:
            proc = subprocess.run(
                [binary, "--config", config, *command, task.prompt],
                cwd=repo,
                env=env,
                stdin=subprocess.DEVNULL,
                stdout=log,
                stderr=subprocess.STDOUT,
                start_new_session=True,
                timeout=1800,
                check=False,
            )
        row["exit_code"] = proc.returncode
        row.update(journals.measure(trial / "state", session))
        if editing:
            row.update(grading.grade(binary, config, repo, env, fixture / "grade.py"))
        else:
            row["passed"] = task.matches(row["answer"])


def main(argv: Sequence[str] | None = None) -> int:
    """Build once and append a journal-derived row for each task and replicate."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arm", choices=ARMS, required=True)
    parser.add_argument("--launcher", type=pathlib.Path, required=True)
    parser.add_argument(
        "--profile", type=pathlib.Path, required=True, help="Dedicated provider config directory"
    )
    parser.add_argument("--model", default="chatgpt/gpt-6.2-sol")
    parser.add_argument("--effort", default="medium")
    parser.add_argument("--tasks", nargs="+", choices=sorted(TASKS), required=True)
    parser.add_argument("--reps", type=int, default=3)
    parser.add_argument("--max-plan-points", type=float, default=2.0)
    parser.add_argument(
        "--out", type=pathlib.Path, required=True, help="New directory on a real disk"
    )
    args = parser.parse_args(argv)
    if args.reps < 1 or len(args.tasks) != len(set(args.tasks)):
        parser.error("give distinct tasks and at least one replicate")
    if not math.isfinite(args.max_plan_points) or args.max_plan_points < 0:
        parser.error("--max-plan-points needs a finite nonnegative cap")
    args.out = args.out.resolve()
    args.profile = args.profile.resolve()
    profile = tomllib.loads((args.profile / "config.toml").read_text(encoding="utf-8"))
    if profile.keys() - {"agent6", "providers"} or profile.get("agent6", {}).keys() - {
        "config_version"
    }:
        parser.error(
            "full isolation is required; the profile may contain only providers and agent6.config_version"
        )
    revision = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    args.out.mkdir(mode=0o700, parents=True, exist_ok=False)
    ok = True
    with tempfile.TemporaryDirectory(dir=args.out, prefix="build-") as build_dir:
        build = pathlib.Path(build_dir)
        src = archive(build, revision, args.arm, args.launcher)
        binary = install(src, build / "venv")
        with (args.out / "results.jsonl").open("x", encoding="utf-8") as results:
            for rep in range(1, args.reps + 1):
                for name in args.tasks:
                    trial = args.out / f"{name}-{rep}"
                    row: dict[str, Any] = dict(
                        revision=revision,
                        arm=args.arm,
                        task=name,
                        split=TASKS[name].split,
                        rep=rep,
                        model=args.model,
                        effort=args.effort,
                        max_plan_points=args.max_plan_points,
                        isolation=ISOLATION,
                        error=None,
                        passed=None,
                    )
                    try:
                        sample(binary, src, args, name, trial, row)
                    except (
                        journals.MeasurementError,
                        OSError,
                        subprocess.SubprocessError,
                        ValueError,
                        KeyError,
                        IndexError,
                    ) as exc:
                        ok = False
                        row["error"] = str(exc)
                        print(
                            f"{name}-{rep}: measurement error (see results.jsonl)", file=sys.stderr
                        )
                    print(json.dumps(row), file=results, flush=True)
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())

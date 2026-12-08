# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""Run small real jobs of pip, uv, git, go, node, cargo and curl through the listed-hosts proxy.

Each job runs as the model's `run_command` in a jail on `sandbox.network = "listed"`, twice:
once with `sandbox.hosts` listing the hosts it needs, and once with an empty list under
`sandbox.hosts_unlisted = "ask"`, where a scripted operator answers "allow host" to every ask
and the job runs again until it passes. Each run dials real hosts.

Run with `uv run python bench/listed_hosts_smoke.py --workdir DIR --output FILE`.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import os
import pathlib
import shutil
import sys
import tempfile
import time
from typing import Any

from agent6.app.session import runtime as session_runtime
from agent6.config import model as config_model
from agent6.tools import dispatch, operator_prompts, results

# The most runs of one job under `ask`: an ask per new host, then the run that passes.
RUNS = 6

_PYTHON = ("--python", "/usr/bin/python3")

# Go's caches in the workspace, writable so the workspace can be removed.
_GO_ENV = (
    "GOTOOLCHAIN=local GOFLAGS=-modcacherw GOPATH=$PWD/gopath GOMODCACHE=$PWD/gomod"
    " GOCACHE=$PWD/gocache"
)


@dataclasses.dataclass(frozen=True, slots=True)
class Job:
    """One small real job of one tool.

    Attributes:
        tool: The tool's name.
        binary: The program `shutil.which` must find for the job to run.
        hosts: The hosts the job is expected to need.
        argv: The job, run in the workspace.
        setup: A command run first with no network, such as making a venv.
        files: Files the job reads, written into the workspace first.
        reads: Directories outside the jail's default reads that the tool's files live in.
    """

    tool: str
    binary: str
    hosts: tuple[str, ...]
    argv: tuple[str, ...]
    setup: tuple[str, ...] = ()
    files: tuple[tuple[str, str], ...] = ()
    reads: tuple[str, ...] = ()


def _jobs() -> tuple[Job, ...]:
    home = pathlib.Path.home()
    node = (
        "fetch('https://registry.npmjs.org/is-number/7.0.0')"
        ".then(r => { console.log(r.status); process.exit(r.ok ? 0 : 1) },"
        " e => { console.log(String(e.cause || e)); process.exit(1) })"
    )
    return (
        Job(
            "pip",
            "python3",
            ("pypi.org", "files.pythonhosted.org"),
            ("v/bin/python", "-m", "pip", "download", "--no-deps", "-d", "dl", "six==1.16.0"),
            setup=("/usr/bin/python3", "-m", "venv", "v"),
        ),
        Job(
            "uv",
            "uv",
            ("pypi.org", "files.pythonhosted.org"),
            ("uv", "pip", "install", "--no-cache", "--target", "t", *_PYTHON, "six==1.16.0"),
        ),
        Job(
            "git",
            "git",
            ("github.com",),
            ("git", "clone", "--depth", "1", "https://github.com/octocat/Hello-World.git", "hw"),
        ),
        Job(
            "go",
            "go",
            ("proxy.golang.org", "sum.golang.org"),
            ("sh", "-c", f"{_GO_ENV} go mod download -json rsc.io/quote@v1.5.2"),
        ),
        Job("node", "node", ("registry.npmjs.org",), ("node", "-e", node)),
        Job("npm", "npm", ("registry.npmjs.org",), ("npm", "pack", "is-number@7.0.0")),
        Job(
            "cargo",
            "cargo",
            ("index.crates.io", "static.crates.io"),
            ("sh", "-c", f"CARGO_HOME=$PWD/ch RUSTUP_HOME={home / '.rustup'} cargo fetch"),
            files=(
                (
                    "Cargo.toml",
                    '[package]\nname = "smoke"\nversion = "0.1.0"\nedition = "2021"\n'
                    '\n[dependencies]\nitoa = "=1.0.11"\n',
                ),
                ("src/lib.rs", ""),
            ),
            reads=(str(home / ".cargo"), str(home / ".rustup")),
        ),
        Job(
            "curl",
            "curl",
            ("pypi.org",),
            (
                "curl",
                "-sSf",
                "-o",
                "/dev/null",
                "-w",
                "%{http_code}\\n",
                "https://pypi.org/simple/six/",
            ),
        ),
    )


class _Operator:
    """Answers every ask "allow host" and keeps the lines it was asked."""

    def __init__(self) -> None:
        self.asked: list[str] = []

    def __call__(
        self, request: operator_prompts.ApprovalRequest, /
    ) -> operator_prompts.ApprovalAnswer:
        self.asked.append(request.prompt)
        return operator_prompts.ApprovalAnswer("session", "frontend")


def _dispatcher(
    root: pathlib.Path,
    session_dir: pathlib.Path,
    job: Job,
    hosts: tuple[str, ...],
    operator: _Operator,
) -> dispatch.ToolDispatcher:
    cfg = config_model.Config.model_validate(
        {
            "sandbox": {
                "isolation": "full",
                "network": "listed",
                "hosts": list(hosts),
                "hosts_unlisted": "ask",
                "run_commands": "allow",
                "extra_read_paths": [p for p in job.reads if pathlib.Path(p).exists()],
            },
            "harness": {"command_checkin_s": 0},
        }
    )
    prompts = operator_prompts.OperatorPrompts(approver=operator, session_dir=session_dir)
    access = session_runtime.prepare_local_execution(cfg, root, "full", session_dir=session_dir)
    return dispatch.ToolDispatcher(
        root=root,
        config=cfg,
        isolation="full",
        session_dir=session_dir,
        prompts=prompts,
        command_access=access,
    )


def _run(d: dispatch.ToolDispatcher, argv: tuple[str, ...]) -> results.ExecResult:
    got = d.dispatch("run_command", {"argv": list(argv)})
    assert isinstance(got, results.ExecResult)
    return got


def _measure(workdir: pathlib.Path, job: Job, hosts: tuple[str, ...]) -> dict[str, Any]:
    """Run the job until it passes or `RUNS` runs; return what each run saw."""
    # The answers live beside the workspace, out of the jail's reach, as a run's do.
    run = pathlib.Path(tempfile.mkdtemp(prefix=f"{job.tool}-", dir=workdir))
    root, session_dir = run / "repo", run / "session"
    root.mkdir()
    session_dir.mkdir()
    for name, text in job.files:
        (root / name).parent.mkdir(parents=True, exist_ok=True)
        (root / name).write_text(text, encoding="utf-8")
    operator = _Operator()
    d = _dispatcher(root, session_dir, job, hosts, operator)
    runs: list[dict[str, Any]] = []
    try:
        if job.setup:
            setup = _run(d, job.setup)
            if setup.returncode != 0:
                return {"setup_failed": setup.stderr[-500:], "runs": runs}
        started = time.monotonic()
        for _ in range(RUNS):
            began = time.monotonic()
            got = _run(d, job.argv)
            runs.append(
                {
                    "returncode": got.returncode,
                    "seconds": round(time.monotonic() - began, 2),
                    "network": list(got.network),
                    "tail": (got.stderr or got.stdout)[-300:],
                }
            )
            if got.returncode == 0:
                break
        total = round(time.monotonic() - started, 2)
    finally:
        d.close()
    return {
        "passed": bool(runs) and runs[-1]["returncode"] == 0,
        "runs": runs,
        "asks": operator.asked,
        "seconds": total,
    }


def main() -> int:
    """Run every installed tool's job in both modes and write the report."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workdir", type=pathlib.Path, required=True)
    parser.add_argument("--output", type=pathlib.Path, required=True)
    parser.add_argument("--tools", nargs="*", default=None)
    args = parser.parse_args()
    args.workdir.mkdir(parents=True, exist_ok=True)
    report: dict[str, Any] = {}
    for job in _jobs():
        if args.tools and job.tool not in args.tools:
            continue
        if shutil.which(job.binary) is None:
            report[job.tool] = {"missing": job.binary}
            print(f"{job.tool}: {job.binary} is not installed", flush=True)
            continue
        listed = _measure(args.workdir, job, job.hosts)
        asked = _measure(args.workdir, job, ())
        report[job.tool] = {"hosts": job.hosts, "listed": listed, "ask": asked}
        print(
            f"{job.tool}: listed {'pass' if listed.get('passed') else 'FAIL'}"
            f" in {listed.get('seconds')}s; ask: {len(asked.get('asks', []))} asks,"
            f" {len(asked['runs'])} runs, {asked.get('seconds')}s,"
            f" {'pass' if asked.get('passed') else 'FAIL'}",
            flush=True,
        )
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return 0 if all("missing" in r or r["listed"].get("passed") for r in report.values()) else 1


if __name__ == "__main__":
    os.umask(0o077)
    sys.exit(main())

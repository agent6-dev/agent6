# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""Find the agent6 executable and spawn it detached.

Every front-end shells out to the same CLI an operator would run, never doing
the work in-process.
"""

from __future__ import annotations

import contextlib
import dataclasses
import os
import pathlib
import shutil
import subprocess
import sys
import tempfile
import time
from collections.abc import Callable, Generator, Mapping, Sequence
from typing import IO, Any

from agent6 import directive, errors, host_path, kinds, paths, unicode_text
from agent6.app import preflight
from agent6.app.parallel import launch as child_launch
from agent6.app.parallel import wait as child_wait
from agent6.config import layer, write
from agent6.models import validate
from agent6.sandbox import jail_launcher, jail_sweep
from agent6.sessions import id, ipc_steer, layout, lock, manifest, process
from agent6.ui import operator_images
from agent6.viewmodel import listing, tail


def agent6_path() -> str | None:
    """Return this install's agent6 executable, else the one on PATH, else None."""
    argv0 = pathlib.Path(sys.argv[0])
    if argv0.name.startswith("agent6") and argv0.exists():
        return str(argv0.resolve())
    # Under `python -m agent6.ui.tui` the install's binary sits beside its interpreter.
    beside = pathlib.Path(sys.executable).with_name("agent6")
    if beside.exists():
        return str(beside.resolve())
    return shutil.which("agent6")


def agent6_exe() -> str:
    """Return the executable for a spawn, using the bare name when no path was found."""
    return agent6_path() or "agent6"


def agent6_argv(config_paths: tuple[pathlib.Path, ...]) -> list[str]:
    """Return the argv head every spawn starts from: the exe, plus the front-end's `--config`."""
    argv = [agent6_exe()]
    for path in config_paths:
        argv += ["--config", str(path)]
    return argv


def start_machine(
    cwd: pathlib.Path,
    path: pathlib.Path,
    instance: pathlib.Path,
    config_paths: tuple[pathlib.Path, ...],
    *,
    restart: bool,
) -> str:
    """Start the CLI worker and wait for its pid or refusal.

    Args:
        cwd: The repository.
        path: The authored machine file.
        instance: The directory the worker claims after taking the lock.
        config_paths: The front-end's config files in command-line order.
        restart: Archive the previous run before starting.

    Returns:
        The refusal, or an empty string after the start.
    """
    argv = [*agent6_argv(config_paths), "machine", "run", str(path)]
    if restart:
        argv.append("--restart")
    return spawn_and_confirm(
        argv, cwd, started=lambda pid: process.read_worker_pid(instance) == pid
    )


# Work a front-end drives over the bridge: approvals wait for it, and a run has no console view.
DETACHED_AWAY_ENV: dict[str, str] = {"AGENT6_DETACHED_AWAY": "wait"}
DETACHED_RUN_ENV: dict[str, str] = {"AGENT6_STREAM_TO_LOG": "1", **DETACHED_AWAY_ENV}


@dataclasses.dataclass(frozen=True, slots=True)
class RunOptions:
    """The run options a composer offers beside the mode, preset, model and effort.

    Attributes:
        worktree: Work in a new git worktree (`run --worktree`); run mode only.
        seed_from: The session whose context seeds the run (`run --from`); with it a task
            may be empty, and a plan source becomes the task.
        max_usd: The metered spend ceiling (`--max-usd`), or None for the config's.
    """

    worktree: bool = False
    seed_from: str = ""
    max_usd: float | None = None

    def argv(self) -> list[str]:
        """Return the flags, in the order the help lists them."""
        flags: list[str] = []
        if self.worktree:
            flags.append("--worktree")
        if self.seed_from:
            flags += ["--from", self.seed_from]
        if self.max_usd is not None:
            flags += ["--max-usd", str(self.max_usd)]
        return flags


def spawn_new_work(  # noqa: PLR0911
    cwd: pathlib.Path,
    mode: str,
    task: str,
    *,
    preset: str = "",
    model: str = "",
    effort: str = "",
    options: RunOptions | None = None,
    config_paths: tuple[pathlib.Path, ...] = (),
    images: Sequence[operator_images.EncodedImage] = (),
) -> tuple[pathlib.Path | None, str]:
    """Start a session detached from a hub.

    In run mode a `/parallel` message starts one detached `run --parallel` per
    segment: a malformed directive refuses before any spawn, and any segment's
    failure fails the whole message while naming the children already running. A plain
    run into a checkout another run is driving refuses at once; a group's children
    clone the checkout and a worktree run has a checkout of its own, so neither
    takes that lock.

    Args:
        cwd: The checkout.
        mode: The session mode.
        task: The task text; empty only with a seed session.
        preset: The `--preset` value, when any.
        model: The `--model` value, when any.
        effort: The `--effort` value, when any.
        options: The run options beside the preset, the model and the effort.
        config_paths: The front-end's explicit config, when any.
        images: The images sent with the task, which a run's or a plan's task carries.

    Returns:
        The new session's dir (the first child's for a group) and any save notice, or None and
        why followed by any save notice.
    """
    options = options or RunOptions()
    # The child's argv carries the task, and a lone surrogate has no bytes to give it.
    task = unicode_text.valid_unicode(task)
    if (problem := _refusal(mode, task, options, images=bool(images))) is not None:
        return None, problem
    try:
        segments = directive.parse_directive(task) if mode == "run" else None
    except directive.DirectiveError as exc:
        return None, str(exc)
    if (
        problem := _checkout_refusal(cwd, mode, segments, options, images=bool(images))
    ) is not None:
        return None, problem
    try:
        first_pick = (
            "/" in model
            and "default"
            not in layer.load_effective(cwd, config_paths, preset=preset).config.models.configured()
        )
        if first_pick and (
            problem := write.set_config_leaves(cwd, "models.default", {"model": model})
        ):
            return None, problem
    except errors.OperatorError as exc:
        return None, str(exc)
    found, err = _start(
        cwd,
        mode,
        task,
        segments,
        preset=preset,
        model=model,
        effort=effort,
        options=options,
        config_paths=config_paths,
        images=images,
    )
    if not first_pick:
        return found, err
    # The save stands whether or not the session starts.
    notice = f"Set [models.default] = {model} in {paths.global_config_path()}."
    return found, notice if found is not None else f"{err}\n{notice}"


def _checkout_refusal(
    cwd: pathlib.Path,
    mode: str,
    segments: list[directive.Segment] | None,
    options: RunOptions,
    *,
    images: bool,
) -> str | None:
    """Return why the checkout cannot take the launch, before a first pick is saved."""
    if segments is not None:
        if options.worktree or options.seed_from or images:
            return (
                "/parallel children clone the checkout; drop the worktree, the seed session"
                " and the images"
            )
        return preflight.parallel_message_refusal(cwd)
    if (
        mode == "run"
        and not options.worktree
        and lock.repo_writer_held(state := paths.state_dir(cwd), cwd)
    ):
        holder = lock.repo_writer_holder(state, cwd)
        who = f"session {holder}" if holder else "another session"
        return (
            f"{who} is already driving this checkout; steer it with this task"
            " (or /parallel it) from its session view, start this one in a worktree, or wait"
            " for it to finish"
        )
    return None


def _start(
    cwd: pathlib.Path,
    mode: str,
    task: str,
    segments: list[directive.Segment] | None,
    *,
    preset: str,
    model: str,
    effort: str,
    options: RunOptions,
    config_paths: tuple[pathlib.Path, ...],
    images: Sequence[operator_images.EncodedImage],
) -> tuple[pathlib.Path | None, str]:
    """Spawn the run, or one child group per `/parallel` segment.

    Args:
        cwd: The checkout.
        mode: The session mode.
        task: The task text; a group's children take their segment's instead.
        segments: The task's `/parallel` segments, or None when it has none.
        preset: The `--preset` value, when any.
        model: The `--model` value, when any.
        effort: The `--effort` value, when any.
        options: The run options beside the preset, the model and the effort.
        config_paths: The front-end's explicit config, when any.
        images: The images sent with the task; a group's children take none.

    Returns:
        The new session's dir (the first child's for a group) and "", or None and why.
    """
    if segments is None:
        return _spawn_run(
            cwd,
            mode,
            task,
            preset=preset,
            model=model,
            effort=effort,
            spec="",
            options=options,
            config_paths=config_paths,
            images=images,
        )
    refusal = validate.directive_model_refusal(
        cwd, segments, config_paths, preset=preset, model=model
    )
    if refusal is not None:
        return None, refusal
    first: pathlib.Path | None = None
    lines: list[str] = []
    failed = False
    for i, seg in enumerate(segments, 1):
        session_dir, err = _spawn_run(
            cwd,
            "run",
            seg.task,
            preset=preset,
            model=model,
            effort=effort,
            spec=seg.spec or "1",
            options=options,
            config_paths=config_paths,
        )
        if session_dir is None:
            lines.append(f"child {i} ({seg.task}): {err}")
            failed = True
            continue
        lines.append(f"child {i} ({seg.task}): running as {session_dir.name}")
        if first is None:
            first = session_dir
    if failed:
        # A partial failure must not vanish behind a surviving child.
        return None, "\n".join(lines)
    assert first is not None
    return first, ""


def _refusal(mode: str, task: str, options: RunOptions, *, images: bool = False) -> str | None:
    """Return why the request cannot start, before anything is spawned; None when it can."""
    if mode not in kinds.OPERATOR_MODES:
        return f"unknown mode {mode!r}"
    if images and mode == "ask":
        # `ask` reserves no session id, so nothing holds the image before the session starts.
        return "an ask takes no image; start a run or a plan, or name the image's workspace path"
    if not task.strip() and not options.seed_from and not images:
        return "empty task"
    if (options.worktree or options.seed_from) and mode != "run":
        return f"a worktree and a seed session are run options; this is {mode}"
    # The child refuses this too; refusing here answers before anything is spawned.
    return directive.steer_problem(task, "start" if mode == "run" else "plan/ask")


def _spawn_run(
    cwd: pathlib.Path,
    mode: str,
    task: str,
    *,
    preset: str,
    model: str,
    effort: str,
    spec: str,
    options: RunOptions,
    config_paths: tuple[pathlib.Path, ...],
    images: Sequence[operator_images.EncodedImage] = (),
) -> tuple[pathlib.Path | None, str]:
    """Spawn one detached session and locate it by its new session dir.

    A task with images reserves the session directory first: the images are stored there
    and `--session-id` names it, so the run finds them when it starts.

    Args:
        cwd: The checkout.
        mode: The session mode.
        task: The task text, passed after `--` so it never reads as a flag; "" passes none.
        preset: The `--preset` value, when any.
        model: The `--model` value, when any.
        effort: The `--effort` value, when any.
        spec: The `--parallel` spec of a child; "" for a plain run.
        options: The run options beside the preset, the model and the effort.
        config_paths: The front-end's explicit config, when any.
        images: The images sent with the task.

    Returns:
        The session dir and "", or None and why.
    """
    argv = [*agent6_argv(config_paths), mode]
    if preset:
        argv += ["--preset", preset]
    if model:
        argv.append(f"--model={model}")
    if effort:
        argv.append(f"--effort={effort}")
    if spec:
        argv.append(f"--parallel={spec}")
    argv += options.argv()
    state = paths.state_dir(cwd)
    reserved: pathlib.Path | None = None
    if images:
        bucket = kinds.session_bucket(mode)
        reserved = layout.SessionLayout(
            state, id.unused_session_id(state, bucket), subdir=bucket
        ).session_dir
        try:
            message = operator_images.accept(reserved, task, images)
            ipc_steer.write_launch_input(reserved, message)
        except (operator_images.ImageRefusedError, OSError) as exc:
            shutil.rmtree(reserved, ignore_errors=True)
            return None, f"not started: {exc}"
        task = message.text
        argv += ["--session-id", reserved.name]
    if task.strip():
        argv += ["--", task]
    found, err = spawn_and_locate(
        argv,
        cwd,
        before=set(listing.session_dirs(state)),
        list_dirs=lambda: listing.session_dirs(state),
        env={**os.environ, **DETACHED_RUN_ENV},
    )
    if found is None and reserved is not None and listing.is_session_husk(reserved):
        shutil.rmtree(reserved, ignore_errors=True)  # the images of a run that never started
    return found, err


def spawn_detached_resume(
    cwd: pathlib.Path,
    session_id: str,
    *,
    steer: str = "",
    preset: str = "",
    model: str = "",
    effort: str = "",
    config_paths: tuple[pathlib.Path, ...] = (),
    flags: Sequence[str] = (),
    images: Sequence[operator_images.EncodedImage] = (),
) -> str:
    """Start a detached `agent6 resume` so a run keeps going after the operator detaches.

    The child owns the run once its pid is the run's worker pid, which `resume`
    writes after its preflight; a child that exits before that hands back its own
    refusal. The caller must have released the run's worker lock first. Every argv
    word is the operator's, never model output.

    Args:
        cwd: The checkout whose state dir holds the session: a fork's origin, never
            its worktree.
        session_id: The session to resume.
        steer: The first steering instruction, passed as `--steer=TEXT`; a malformed
            directive refuses here with the message the child would print.
        preset: The `--preset` the execution continues under, when any.
        model: The `--model` the execution continues under, when any.
        effort: The `--effort` the execution continues at, when any.
        config_paths: The front-end's explicit config, when any.
        flags: Further `resume` options.
        images: The images sent with the instruction, stored in the session before the
            resume starts; a directive takes none.

    Returns:
        "" once the child owns the run, else why it did not.
    """
    steer = unicode_text.valid_unicode(steer)  # the child's argv carries it, as the task's does
    state, mode = paths.state_dir(cwd), ""
    with contextlib.suppress(id.SessionIdError, manifest.ManifestError):  # refused below, or there
        mode = manifest.read_manifest(id.resolve_session(state, session_id).session_dir).mode
    if steer and (problem := directive.steer_problem(steer, "next", mode)) is not None:
        return problem
    try:
        session_dir = id.resolve_session(state, session_id).session_dir
    except id.SessionIdError as exc:
        return str(exc)
    if images:
        if steer.lstrip().startswith("/"):
            return "a directive takes no image; send the image with an ordinary instruction"
        try:
            message = operator_images.accept(session_dir, steer, images)
            ipc_steer.write_launch_input(session_dir, message, follow_up=True)
        except (operator_images.ImageRefusedError, OSError) as exc:
            return f"not resumed: {exc}"
        steer = message.text
    argv = [*agent6_argv(config_paths), "resume", session_id]
    if preset:
        argv.append(f"--preset={preset}")
    if model:
        argv.append(f"--model={model}")
    if effort:
        argv.append(f"--effort={effort}")
    if steer:
        argv.append(f"--steer={steer}")
    argv.extend(flags)
    return spawn_and_confirm(
        argv,
        cwd,
        started=lambda pid: process.read_worker_pid(session_dir) == pid,
        extra_env=DETACHED_RUN_ENV,
    )


# Subcommand groups whose verb is the second argv word; every other subcommand is one word.
_COMMAND_GROUPS = frozenset({"machine", "sessions", "config"})


def subcommand_label(argv: list[str]) -> str:
    """Return the subcommand the argv names, for diagnostics: "machine run", not "machine"."""
    if "-m" in argv and argv.index("-m") + 1 < len(argv):
        # A `python -m agent6.ui.cli.child_agent` bootstrap reads as "child agent".
        return argv[argv.index("-m") + 1].rsplit(".", 1)[-1].replace("_", " ")
    if len(argv) < 2:
        return argv[0]
    label = argv[1]
    if label in _COMMAND_GROUPS and len(argv) > 2 and not argv[2].startswith("-"):
        return f"{label} {argv[2]}"
    return label


def capture_message(*streams: str) -> str:
    """Return captured CLI output as message text, its `[agent6] ` and `ERROR: ` marks dropped."""
    lines = [
        ln.removeprefix("[agent6] ").removeprefix("ERROR: ").strip()
        for ln in "\n".join(streams).splitlines()
    ]
    return "\n".join(ln for ln in lines if ln)


def _child_exit_message(label: str, rc: int, capture: IO[str], *, owned: bool) -> str:
    """Return what a front-end shows for a child that ended before it began."""
    if owned:
        capture.seek(0)
        return capture.read().strip() or f"agent6 {label} exited {rc} without a start report"
    said = capture_message(_stderr_tail(capture))
    return said or f"agent6 {label} exited {rc} without a word"


def _not_started_message(label: str, timeout_s: float, captured: str) -> str:
    """Return what a front-end shows when a child never reported starting."""
    said = capture_message(captured)
    return (
        f"agent6 {label} has not reported starting within {timeout_s:.0f}s"
        " (`agent6 ps` shows whether it is running)" + (f":\n{said}" if said else "")
    )


def run_cli_capture(
    argv: list[str], cwd: pathlib.Path, *, timeout_s: float = 120.0
) -> tuple[bool, str]:
    """Run a quick agent6 subcommand synchronously and capture its output.

    For the foreground CLI operations a front-end drives as an operator would; the
    argv is the operator's, never model output.

    Args:
        argv: The command.
        cwd: The checkout.
        timeout_s: How long the command may run.

    Returns:
        Whether it exited 0, and its output as message text or its exit code.
    """
    proc = _run_cli(argv, cwd, timeout_s=timeout_s)
    if isinstance(proc, str):
        return False, proc
    message = capture_message(proc.stdout, proc.stderr)
    return proc.returncode == 0, message or f"exit {proc.returncode}"


def run_cli_output(
    argv: list[str], cwd: pathlib.Path, *, timeout_s: float = 120.0
) -> tuple[bool, str]:
    """Run a subcommand whose stdout is the deliverable, such as a review's markdown.

    Args:
        argv: The command.
        cwd: The checkout.
        timeout_s: How long the command may run.

    Returns:
        Whether it exited 0, and its stdout alone on success or the captured message.
    """
    proc = _run_cli(argv, cwd, timeout_s=timeout_s)
    if isinstance(proc, str):
        return False, proc
    if proc.returncode == 0:
        return True, proc.stdout.strip()
    return False, capture_message(proc.stdout, proc.stderr) or f"exit {proc.returncode}"


def _run_cli(
    argv: list[str], cwd: pathlib.Path, *, timeout_s: float
) -> subprocess.CompletedProcess[str] | str:
    """Return the completed process, or the one-line reason it could not run."""
    try:
        # A new session has no controlling terminal: the command cannot ask on the front-end's.
        return subprocess.run(
            argv,
            cwd=str(cwd),
            stdin=subprocess.DEVNULL,
            start_new_session=True,
            env=host_path.agent6_env(),
            capture_output=True,
            text=True,
            timeout=timeout_s,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        return f"failed to run agent6 {subcommand_label(argv)}: {exc}"


def spawn_and_confirm(
    argv: list[str],
    cwd: pathlib.Path,
    *,
    started: Callable[[int], bool],
    extra_env: Mapping[str, str] | None = None,
    timeout_s: float = 25.0,
) -> str:
    """Spawn the argv detached and wait for the child to take ownership of its work.

    The pid-signalled analogue of `spawn_and_locate`: a refusal printed before the
    child starts is handed back. A child that exits 0 without the signal is a clean
    fast completion.

    Args:
        argv: The command.
        cwd: The checkout.
        started: Whether the child with this pid owns its work.
        extra_env: Environment entries beyond this process's and the away marker.
        timeout_s: How long to wait for ownership.

    Returns:
        "" once the child owns its work, else why it did not.
    """
    _, _pid, err = _spawn_and_wait(
        argv,
        cwd,
        ready=lambda pid: True if started(pid) else None,
        env={**os.environ, **DETACHED_AWAY_ENV, **(extra_env or {})},
        timeout_s=timeout_s,
        clean_exit=True,
    )
    return err


def _stderr_tail(err: IO[str], limit: int = 2000) -> str:
    """Return the end of a spawn's captured stderr, cut at a line start."""
    err.flush()
    size = os.fstat(err.fileno()).st_size
    text = os.pread(err.fileno(), size, 0).decode("utf-8", errors="replace")
    if len(text) <= limit:
        return text
    tail = text[-limit:]
    nl = tail.find("\n")
    return tail[nl + 1 :] if 0 <= nl < len(tail) - 1 else tail


def _located(
    list_dirs: Callable[[], list[pathlib.Path]], before: set[pathlib.Path], pid: int
) -> pathlib.Path | None:
    """Return the new dir the child with this pid owns, or None while none does.

    A parked submission or unstarted fork can have a journal without a worker.

    Args:
        list_dirs: Lists the candidate dirs, newest first.
        before: The dirs that existed before the spawn.
        pid: The spawned child's pid.

    Returns:
        The child's dir, or None while it has not appeared.
    """
    for d in list_dirs():
        if d in before or not (d / layout.LOGS_NAME).exists():
            continue
        owner = process.read_worker_pid(d)
        if owner == pid:
            return d
        if owner is None:
            rows = tail.tail_events(d / layout.LOGS_NAME, follow=False)
            start: dict[str, Any] = next(
                (row for row in rows if row.get("type") == "session.start"), {}
            )
            if start.get("worker_pid") == pid:
                return d
    return None


def spawn_and_locate(
    argv: list[str],
    cwd: pathlib.Path,
    *,
    before: set[pathlib.Path],
    list_dirs: Callable[[], list[pathlib.Path]],
    env: dict[str, str] | None = None,
    timeout_s: float = 25.0,
) -> tuple[pathlib.Path | None, str]:
    """Spawn the argv detached and locate the session dir it creates.

    The session carries no parent tie: it outlives the front-end that started it.

    Args:
        argv: The command.
        cwd: The checkout.
        before: The session dirs that existed before the spawn.
        list_dirs: Lists the session dirs now.
        env: The child's environment; None inherits this process's.
        timeout_s: How long to wait for the dir.

    Returns:
        The new dir and "", or None and why.
    """
    found, _pid, err = _spawn_and_wait(
        argv,
        cwd,
        ready=lambda pid: _located(list_dirs, before, pid),
        env=env,
        timeout_s=timeout_s,
    )
    return found, err


def spawn_child(
    argv: list[str],
    cwd: pathlib.Path,
    *,
    ready: Callable[[int], pathlib.Path | None],
    env: dict[str, str],
    stop_reason: Callable[[int], str],
) -> tuple[pathlib.Path | None, int, str]:
    """Wait on the watch thread for its child's start report, exit or requested stop.

    Args:
        argv: The command.
        cwd: The clone.
        ready: The child's directory once this execution reports its start.
        env: The child's environment.
        stop_reason: Why the parent asks the child to end, empty to keep waiting.

    Returns:
        The directory, pid and empty error, or None, pid and why the launch ended.
    """
    return _spawn_and_wait(
        argv,
        cwd,
        ready=ready,
        env=env,
        stop_reason=stop_reason,
        preexec=jail_launcher.die_with_parent(os.getpid(), child_launch.PARENT_EXIT_SIGNAL),
    )


def _spawn_and_wait[T](  # noqa: PLR0911  # each exit identifies whether a process started
    argv: list[str],
    cwd: pathlib.Path,
    *,
    ready: Callable[[int], T | None],
    env: dict[str, str] | None,
    timeout_s: float | None = None,
    stop_reason: Callable[[int], str] | None = None,
    clean_exit: T | None = None,
    preexec: Callable[[], None] | None = None,
) -> tuple[T | None, int, str]:
    """Spawn the argv detached and poll until the child reports ready.

    Non-TTY stdio and a new session, so the child never opens its own TUI.

    Args:
        argv: The command.
        cwd: The checkout.
        ready: The answer for the child with this pid, or None while not ready.
        env: The child's environment; None inherits this process's.
        timeout_s: The front-end check-in, None on a child watch thread.
        stop_reason: Why to stop and reap the child before handing back a failure.
        clean_exit: The answer for a child that exited 0 without one; None hands back
            its exit instead.
        preexec: Runs in the child before exec; a child's parent tie.

    Returns:
        The answer, the child's pid and "", or None, the pid (0 when nothing started) and
        the worker's refusal or the detached command's stderr tail. A silent exit gives
        the exit code. A timeout gives what the command said so far.
    """
    label = subcommand_label(argv)
    # The child bootstrap reserves stdout for the refusal. A detached CLI has only stderr.
    owned = stop_reason is not None
    try:
        capture = tempfile.TemporaryFile(mode="w+", encoding="utf-8", errors="replace")  # noqa: SIM115
    except OSError as exc:
        channel = "stdout" if owned else "stderr"
        return None, 0, f"failed to capture {channel} for agent6 {label}: {exc}"
    with capture:
        try:
            proc = subprocess.Popen(
                argv,
                cwd=str(cwd),
                stdin=subprocess.DEVNULL,
                stdout=capture if owned else subprocess.DEVNULL,
                stderr=subprocess.DEVNULL if owned else capture,
                start_new_session=True,
                env=host_path.agent6_env(env),
                preexec_fn=preexec,  # noqa: PLW1509  # async-signal-minimal: one prctl
            )
        except (OSError, subprocess.SubprocessError) as exc:
            return None, 0, f"failed to start agent6 {label}: {exc}"
        with _reap_on_error(proc) if owned else contextlib.nullcontext():
            jail_sweep.keep_out_of_the_sweep(proc.pid)
            started = time.monotonic()
            while True:
                if (found := ready(proc.pid)) is not None:
                    return found, proc.pid, ""
                rc = proc.poll()
                if rc is not None:
                    # The child can write its report between the readiness check and exit.
                    if (found := ready(proc.pid)) is not None:
                        return found, proc.pid, ""
                    if rc == 0 and clean_exit is not None:
                        return clean_exit, proc.pid, ""
                    error = _child_exit_message(label, rc, capture, owned=owned)
                    break
                if stop_reason is not None and (reason := stop_reason(proc.pid)):
                    if (found := ready(proc.pid)) is None:
                        how = child_wait.stop_child(proc.pid)
                        proc.wait()
                        if (found := ready(proc.pid)) is None:
                            error = f"{reason} before reporting its start; its process {how}"
                            break
                    return found, proc.pid, ""
                if timeout_s is not None and time.monotonic() - started >= timeout_s:
                    error = _not_started_message(label, timeout_s, _stderr_tail(capture))
                    break
                time.sleep(0.2)
            return None, proc.pid, error


@contextlib.contextmanager
def _reap_on_error(proc: subprocess.Popen[bytes]) -> Generator[None]:
    """Stop the worker before the launcher unwinds a failed callback."""
    try:
        yield
    except BaseException:
        if proc.poll() is None:
            child_wait.stop_child(proc.pid)
            proc.wait()
        raise

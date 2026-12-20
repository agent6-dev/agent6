# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""Build the machines listing `agent6 machine`, the TUI machines page and the web render.

One row per machine: an instance joined with the machine file that declares it, then the files
no instance has run. The files are the repository's, then the installed ones. A machine verb
finds a name among the same files.
"""

from __future__ import annotations

import dataclasses
import functools
import pathlib

from agent6 import errors, installs, paths
from agent6.app.machine import bundle, state_configs
from agent6.config import validation
from agent6.machine import installed, schema, semantics
from agent6.sandbox import detect, jail_launcher
from agent6.viewmodel.machine import state as machine_state


@dataclasses.dataclass(frozen=True, slots=True)
class MachineRow:
    """One listing row: an instance, an authored file, or both.

    Attributes:
        name: The machine's name ("-" for an unparsable file with no instance).
        file: The machine file, when one declares it.
        file_label: The file column: the path under the repository, `installed` and the
            origin it records, or "-" without a file.
        states: The file's state count, or "-".
        spec: The file's validity ("valid", "N issues", "invalid"), or "-" without a file.
        status: The instance's status word; "" for a file no instance ran.
        reason: A failed instance's reason, else "".
        current: The instance's current state; "" without an instance.
        mtime: The instance's last activity; 0.0 without one.
        start_actions: The starts available for the authored file; none for a file that does
            not parse.
    """

    name: str
    file: pathlib.Path | None
    file_label: str
    states: str
    spec: str
    status: str
    reason: str
    current: str
    mtime: float
    start_actions: tuple[str, ...]


def listed_files(cwd: pathlib.Path) -> list[pathlib.Path]:
    """Return the machine files the listing shows: the repository's, then the installed ones."""
    return [*machine_state.machine_files(cwd), *installed.machine_files()]


def declared_names(cwd: pathlib.Path) -> list[tuple[pathlib.Path, str, str]]:
    """Return each listed machine file, the name it declares and why it does not load.

    Args:
        cwd: Where the listing starts.

    Returns:
        One row per file; one that does not load declares "-" and keeps its first problem,
        one that loads keeps "".
    """
    declared: list[tuple[pathlib.Path, str, str]] = []
    for path in listed_files(cwd):
        try:
            declared.append((path, semantics.load_machine(path).machine, ""))
        except schema.MachineError as exc:
            declared.append((path, "-", (exc.problems or [str(exc)])[0]))
        except OSError as exc:
            declared.append((path, "-", str(exc)))
    return declared


def display_path(file: pathlib.Path, cwd: pathlib.Path) -> str:
    """Return a machine file as a message names it: under the repository, or from `~`."""
    try:
        return str(file.relative_to(cwd))
    except ValueError:
        return paths.home_contracted(str(file))


def file_label(file: pathlib.Path, cwd: pathlib.Path) -> str:
    """Return a machine file's column: its path, or `installed` and the origin it records."""
    if not installed.is_installed(file):
        return display_path(file, cwd)
    origin = installs.read_origin(file.parent)
    return (
        f"installed: {installs.short_source(origin.url)}" if origin and origin.url else "installed"
    )


def machine_file(arg: str, cwd: pathlib.Path) -> pathlib.Path:
    """Return the machine file an argument names: a path, or a machine's name.

    A machine name holds neither a `/` nor a `.`, so an argument with either is a path, which
    the loader reads as typed. Any other argument is a name, looked up among the repository's
    machine files and the installed ones.

    Args:
        arg: The argument as typed.
        cwd: The repository.

    Returns:
        The path, or the one file that declares the name.

    Raises:
        OperatorError: No listed file declares the name (each file that does not load named
            with its first problem), or several do.
    """
    if "/" in arg or "." in arg:
        return pathlib.Path(arg)
    declared = declared_names(cwd)
    files = [p for p, name, _ in declared if name == arg]
    if len(files) > 1:
        raise errors.OperatorError(
            f"{arg}: {len(files)} machine files declare this name"
            f" ({', '.join(display_path(f, cwd) for f in files)}); name the file."
        )
    if not files:
        names = ", ".join(sorted({name for _, name, _ in declared if name != "-"})) or "none"
        broken = "".join(
            f"\n  {display_path(p, cwd)} does not load: {problem}"
            for p, _, problem in declared
            if problem
        )
        raise errors.OperatorError(
            f"no machine is named {arg!r} (machines: {names}); a file path holds a `/` or a `.`"
            + broken
        )
    return files[0]


def machine_summaries(state_dir: pathlib.Path) -> list[machine_state.MachineSummary]:
    """Return the summaries of a project's instances, newest first."""
    return [
        machine_state.summarize_machine_dir(d)
        for d in machine_state.machine_instance_dirs(state_dir)
    ]


def machine_rows(
    cwd: pathlib.Path, state_dir: pathlib.Path, config_paths: tuple[pathlib.Path, ...]
) -> list[MachineRow]:
    """List a repository's instances and authored machine files.

    Args:
        cwd: The repository containing the authored files.
        state_dir: The repository's state directory.
        config_paths: The `--config FILE` layers a start would read.

    Returns:
        The instances newest first, then the remaining files.
    """
    return join_machine_rows(cwd, machine_summaries(state_dir), config_paths)


def join_machine_rows(
    cwd: pathlib.Path,
    instances: list[machine_state.MachineSummary],
    config_paths: tuple[pathlib.Path, ...],
) -> list[MachineRow]:
    """List instances newest first, then the machine files no instance ran.

    An instance joins the first file declaring its name, a repository's before an installed
    one; a second file with the same name, or an unparsable one named "-", keeps its own row.

    Args:
        cwd: The repository the authored files are found under.
        instances: The repo's instance summaries, newest first.
        config_paths: The `--config FILE` layers a start would read.

    Returns:
        The rows in listing order.
    """
    # Probed once per listing: cached for the process, and a failed probe is not retried per file.
    try:
        host: detect.Environment | jail_launcher.JailBinaryError = detect.probed_environment()
    except jail_launcher.JailBinaryError as exc:
        host = exc

    @functools.cache
    def load_operator() -> state_configs.OperatorLayers | validation.ConfigError:
        try:
            return state_configs.OperatorLayers.load(cwd, config_paths)
        except validation.ConfigError as exc:
            return exc

    files = [
        (p, bundle.summarize_machine_file(p, cwd, config_paths, host, load_operator))
        for p in listed_files(cwd)
    ]
    rows: list[MachineRow] = []
    joined: set[pathlib.Path] = set()
    starts = {inst.name: inst.start_actions for inst in instances}
    for inst in instances:
        own = next(((p, f) for p, f in files if f.name == inst.name and p not in joined), None)
        if own is not None:
            joined.add(own[0])
        rows.append(
            MachineRow(
                name=inst.name,
                file=own[0] if own else None,
                file_label=file_label(own[0], cwd) if own else "-",
                states=own[1].states if own else "-",
                spec=own[1].spec if own else "-",
                status=inst.status,
                reason=inst.reason,
                current=inst.current,
                mtime=inst.mtime,
                start_actions=inst.start_actions if own else (),
            )
        )
    for path, f in files:
        if path not in joined:
            rows.append(
                MachineRow(
                    name=f.name,
                    file=path,
                    file_label=file_label(path, cwd),
                    states=f.states,
                    spec=f.spec,
                    status="",
                    reason="",
                    current="",
                    mtime=0.0,
                    start_actions=() if f.spec == "invalid" else starts.get(f.name, ("Run",)),
                )
            )
    return rows

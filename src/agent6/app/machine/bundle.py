# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""Validate a machine's script bundle: the `.asm.toml` plus its sibling `scripts/`.

Security boundary: `scripts/` resolves to a folder inside the bundle, every entry under it and
every static tool-command element naming a bundled script resolve inside that folder, and each
named script exists. `machine check` and `test` run it offline; `machine run` and `create` run
it again before any execution, so a symlink escaping the bundle is never read by a tool on an
isolation level that cannot read-only bind the bundle.
"""

from __future__ import annotations

import dataclasses
import pathlib
from collections.abc import Callable

from agent6 import grammar
from agent6.app.machine import state_configs
from agent6.config import validation
from agent6.machine import installed, schema, semantics
from agent6.sandbox import detect, jail_launcher


def _bundle_script_ref(element: str) -> str | None:
    """Return the relative script path a static command element names, else None.

    A reference is a relative path whose first component is `scripts` (`scripts/fetch.sh`,
    `./scripts/fetch.sh`); an absolute path names an interpreter or binary.

    Args:
        element: One element of a tool state's command.

    Returns:
        The path with any leading `./` dropped; None for any other element.
    """
    cleaned = element[2:] if element.startswith("./") else element
    if not cleaned or cleaned.startswith("/"):
        return None
    parts = pathlib.Path(cleaned).parts
    if parts and parts[0] == "scripts":
        return cleaned
    return None


def scripts_path(bundle: pathlib.Path, cwd: pathlib.Path) -> pathlib.Path:
    """Return the bundle's `scripts/` as a tool command spells it from the jail's cwd.

    `validate_bundle` checks `scripts/x` in the bundle, so the run names the same file.

    Args:
        bundle: The directory holding the machine file.
        cwd: The jail's working directory.

    Returns:
        A path relative to `cwd` for a bundle at or under it, so a per-call clone runs its own
        copy; else the resolved absolute path, which the tool jail grants read-only.
    """
    try:
        return bundle.resolve().relative_to(cwd.resolve()) / "scripts"
    except ValueError:
        return (bundle / "scripts").resolve()


def anchored_argv(argv: tuple[str, ...], scripts: pathlib.Path) -> tuple[str, ...]:
    """Return a tool's argv with each bundle script spelled under `scripts`.

    Args:
        argv: The rendered command.
        scripts: The bundle's `scripts/`, from `scripts_path`.

    Returns:
        The argv, every other element unchanged.
    """
    return tuple(
        str(scripts / pathlib.Path(ref).relative_to("scripts"))
        if (ref := _bundle_script_ref(element)) is not None
        else element
        for element in argv
    )


def _check_scripts_dir(scripts_dir: pathlib.Path, bundle: pathlib.Path) -> list[str]:
    """Return a problem when `scripts/` leaves the bundle, or an entry leaves `scripts/`."""
    try:
        real = scripts_dir.resolve(strict=True)
    except (OSError, RuntimeError) as exc:  # RuntimeError: a symlink loop before 3.14
        return [f"scripts: {exc}"]
    # A tool jail of a bundle outside the working directory reads this resolved folder alone.
    if bundle not in real.parents:
        return [f"scripts resolves to {real}, not a folder inside the bundle; refused"]
    if not scripts_dir.is_dir():
        return ["bundle 'scripts' exists but is not a directory"]
    problems: list[str] = []
    for entry in sorted(scripts_dir.rglob("*")):
        rel = entry.relative_to(scripts_dir)
        try:
            resolved = entry.resolve()
            # Python 3.14's resolve() returns a symlink loop; stat() raises ELOOP on it.
            entry.stat()
        except (OSError, RuntimeError) as exc:  # RuntimeError: a symlink loop before 3.14
            problems.append(f"scripts/{rel}: {exc}")
            continue
        if not resolved.is_relative_to(real):
            problems.append(
                f"scripts/{rel} resolves outside the bundle's scripts folder ({resolved}); refused"
            )
    return problems


def _check_command_scripts(name: str, state: schema.ToolState, bundle: pathlib.Path) -> list[str]:
    """Return a problem per static command element whose script is missing or leaves `scripts/`."""
    problems: list[str] = []
    for element in state.command:
        if "{{" in element:
            continue  # templated: resolves only against a blackboard
        ref = _bundle_script_ref(element)
        if ref is None:
            continue
        target = bundle / ref
        try:
            resolved, scripts = target.resolve(), (bundle / "scripts").resolve()
        except (OSError, RuntimeError) as exc:  # RuntimeError: circular symlink
            problems.append(f"state {name!r}: script {element!r}: {exc}")
            continue
        if not resolved.is_relative_to(scripts):
            problems.append(
                f"state {name!r}: script {element!r} resolves outside the bundle's scripts"
                f" folder ({resolved}); refused"
            )
        elif not target.exists():
            problems.append(f"state {name!r}: script {element!r} not found in bundle")
    return problems


def validate_bundle(spec: schema.MachineSpec, machine_path: pathlib.Path) -> list[str]:
    """Validate the script bundle beside a machine file.

    Args:
        spec: The parsed machine.
        machine_path: The `.asm.toml`; the bundle is its directory.

    Returns:
        The problems found, empty when the bundle checks out.
    """
    try:
        bundle = machine_path.parent.resolve()
    except OSError as exc:
        return [f"cannot resolve bundle directory for {machine_path}: {exc}"]
    problems: list[str] = []
    if installed.is_installed(machine_path) and spec.machine != bundle.name:
        # Any repository finds an installed machine by its folder, so the two names agree.
        problems.append(
            f"machine {spec.machine!r} is installed in the folder {bundle.name!r};"
            " an installed machine's folder is named for it"
        )
    scripts_dir = bundle / "scripts"
    if scripts_dir.is_symlink() or scripts_dir.exists():
        problems.extend(_check_scripts_dir(scripts_dir, bundle))
    for name, state in spec.states.items():
        if isinstance(state, schema.ToolState):
            problems.extend(_check_command_scripts(name, state, bundle))
    return problems


@dataclasses.dataclass(frozen=True, slots=True)
class MachineFileSummary:
    """Hold one authored file's columns for a machines listing.

    Attributes:
        name: The declared `machine` name; "-" when the file does not parse.
        states: The state count; "-" when the file does not parse.
        spec: "valid", "N issues", or "invalid" (does not parse).
    """

    name: str
    states: str
    spec: str


def summarize_machine_file(
    path: pathlib.Path,
    cwd: pathlib.Path,
    config_paths: tuple[pathlib.Path, ...],
    host: detect.Environment | jail_launcher.JailBinaryError,
    load_operator: Callable[[], state_configs.OperatorLayers | validation.ConfigError]
    | None = None,
) -> MachineFileSummary:
    """Summarize whether a machine file parses, its bundle holds and a start accepts its config.

    The verdict word is "valid", never "ok" (a machine run's terminal status). A file that does
    not parse has no name to show.

    Args:
        path: The `.asm.toml`.
        cwd: The repository whose config layers apply.
        config_paths: The `--config FILE` layers.
        host: The probed host, or why the probe failed, which a start would report.
        load_operator: The listing's shared config read, if checking several files.

    Returns:
        The file's listing columns.
    """
    try:
        spec = semantics.load_machine(path)
    except (schema.MachineError, OSError):
        return MachineFileSummary("-", "-", "invalid")
    problems = validate_bundle(spec, path)
    if isinstance(host, jail_launcher.JailBinaryError):
        problems.append(str(host))
    elif isinstance(layers := load_operator() if load_operator else None, validation.ConfigError):
        problems.append(str(layers))
    else:
        try:
            state_configs.resolve_configs(
                spec, cwd, host, config_paths=config_paths, operator_layers=layers
            )
        except state_configs.ConfigWidenedError as exc:
            problems.extend(exc.problems)
        except (validation.ConfigError, detect.IsolationUnavailableError) as exc:
            problems.append(str(exc))
    verdict = "valid" if not problems else grammar.plural(len(problems), "issue")
    return MachineFileSummary(spec.machine, str(len(spec.states)), verdict)

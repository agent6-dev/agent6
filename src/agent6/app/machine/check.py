"""Check a machine bundle and its config before check, test or create accepts it."""

from __future__ import annotations

import ast
import dataclasses
import pathlib
from collections.abc import Mapping

from agent6.app import sandbox_paths
from agent6.app.machine import bundle, state_configs
from agent6.config import validation
from agent6.machine import schema, semantics
from agent6.sandbox import detect, tool_paths


class CheckError(Exception):
    """A machine file, bundle or config failed the offline gate."""

    def __init__(self, problems: list[str], label: str = "") -> None:
        self.problems = problems
        self.label = label
        super().__init__("\n".join(problems))


@dataclasses.dataclass(frozen=True, slots=True)
class CheckedBundle:
    """The validated machine, its resolved configs and advisory warnings on the commands' PATH."""

    spec: schema.MachineSpec
    configs: state_configs.MachineConfigs
    warnings: tuple[str, ...]


def check_bundle(
    path: pathlib.Path,
    cwd: pathlib.Path,
    *,
    config_paths: tuple[pathlib.Path, ...] = (),
) -> CheckedBundle:
    """Load a bundle and resolve the configs it will run under.

    Args:
        path: The machine file.
        cwd: The working directory whose operator config applies.
        config_paths: The explicit config layers, in command-line order.

    Returns:
        The validated bundle and its warnings.

    Raises:
        CheckError: The file, bundle or config is invalid.
    """
    try:
        spec = semantics.load_machine(path)
    except schema.MachineError as exc:
        raise CheckError(list(exc.problems)) from exc
    if problems := bundle.validate_bundle(spec, path):
        raise CheckError(problems, "bundle")
    try:
        configs = state_configs.resolve_configs(
            spec, cwd, detect.probed_environment(), config_paths=config_paths
        )
    except state_configs.ConfigWidenedError as exc:
        raise CheckError(exc.problems, "config") from exc
    except (validation.ConfigError, detect.IsolationUnavailableError) as exc:
        raise CheckError([str(exc)], "config") from exc
    return CheckedBundle(
        spec, configs, tuple(tool_reachability_warnings(spec, path, cwd, configs.states))
    )


_SUBPROCESS_CALLS = frozenset({"run", "Popen", "call", "check_call", "check_output"})


def script_binaries(scripts_dir: pathlib.Path) -> set[tuple[str, str]]:
    """Return the literal first-argv string of each subprocess call in the bundle's scripts.

    Best effort: dynamic argv is invisible to this scan, so absence proves nothing; only a
    hit feeds the reachability warning.

    Args:
        scripts_dir: The bundle's scripts directory.

    Returns:
        Each binary with the name of a script that calls it.
    """
    out: set[tuple[str, str]] = set()
    for py in sorted(scripts_dir.glob("*.py")) if scripts_dir.is_dir() else []:
        try:
            tree = ast.parse(py.read_text(encoding="utf-8"))
        except (OSError, SyntaxError):
            continue  # the script linter owns reporting unparseable scripts
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call):
                continue
            func = node.func
            name = func.attr if isinstance(func, ast.Attribute) else getattr(func, "id", "")
            if name not in _SUBPROCESS_CALLS or not node.args:
                continue
            first_arg = node.args[0]
            if isinstance(first_arg, ast.List) and first_arg.elts:
                head = first_arg.elts[0]
                if isinstance(head, ast.Constant) and isinstance(head.value, str):
                    out.add((head.value, py.name))
    return out


def tool_reachability_warnings(
    spec: schema.MachineSpec,
    path: pathlib.Path,
    cwd: pathlib.Path,
    configs: Mapping[str, state_configs.StateConfig],
) -> list[str]:
    """Return a warning for each binary a tool state execs that its commands' PATH lacks.

    Tool-state `command[0]` plus literal subprocess argv in bundle scripts. Offline
    validation mocks subprocess, so without this probe a machine passes check and test
    and dies on its first real state. Advisory: the operator may install the tool later.

    Args:
        spec: The machine.
        path: The machine file.
        cwd: The repository the machine runs in.
        configs: Each state's resolved config, whose sandbox decides its commands' PATH.

    Returns:
        The warnings, sorted by binary name.
    """
    states = {n: s for n, s in spec.states.items() if isinstance(s, schema.ToolState)}
    calls = [(s.command[0], n, f"[states.{n}] command") for n, s in states.items()]
    for binary, script in sorted(script_binaries(path.parent / "scripts")):
        ref = pathlib.PurePath("scripts", script)
        named_by = [n for n, s in states.items() if ref in map(pathlib.PurePath, s.command)]
        # A shell line or another script can start one that no command names, in any tool state.
        calls += [(binary, n, f"scripts/{script} in [states.{n}]") for n in named_by or states]
    searches = {
        name: sandbox_paths.command_search_path(
            configs[name].config, cwd, selected=configs[name].isolation
        )
        for name in states
    }
    missing: dict[str, list[str]] = {}
    for binary, name, called_from in calls:
        if not tool_paths.jail_resolves(binary, searches[name]):
            missing.setdefault(binary, []).append(called_from)
    return [
        f"`{binary}` ({', '.join(called_from)}) does not resolve on the commands' PATH there;"
        " a state that runs it will fail. Install it into a standard bin dir (~/.local/bin,"
        " /usr/local/bin), or add its folder to PATH and to sandbox.extra_read_paths."
        for binary, called_from in sorted(missing.items())
    ]

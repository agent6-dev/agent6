# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""`agent6 machine install`, `update` and `remove`: machines any repository runs by name.

Install copies a machine bundle, the `.asm.toml` and the `scripts/` beside it, into
`<data-dir>/machines/<name>/` with an install record, as `skills install` does for a skill.
Nothing from the machine runs at install: install checks it and prints what it can do.
"""

from __future__ import annotations

import collections
import contextlib
import hashlib
import json
import pathlib
import shlex
import shutil
import stat
import tempfile
from collections.abc import Generator
from typing import Any

from agent6 import budget_usage, errors, grammar, installs, name_rule, paths
from agent6.app.machine import bundle, state_configs
from agent6.config import layer_data
from agent6.machine import installed, schema, semantics
from agent6.sessions import layout, process
from agent6.ui.cli import common
from agent6.viewmodel.machine import state as machine_state


def bundle_digest(folder: pathlib.Path) -> str:
    """Return the digest of an installed bundle: each file, by path.

    A command can name a script directly, so whether a file is executable is part of it.

    Args:
        folder: The installed machine's folder, or its staging copy.

    Returns:
        The SHA-256 of one `<file digest> <x or -> <path>` line per file, in path order.
    """
    lines = [
        f"{hashlib.sha256(p.read_bytes()).hexdigest()}"
        f" {'x' if p.stat().st_mode & 0o111 else '-'} {p.relative_to(folder).as_posix()}\n"
        for p in sorted(folder.rglob("*"), key=pathlib.PurePath.as_posix)
        if p.is_file() and not p.is_symlink()
    ]
    return hashlib.sha256("".join(lines).encode()).hexdigest()


def _not_plain(machine_file: pathlib.Path) -> list[pathlib.Path]:
    """Return what the bundle holds that is not a plain file or folder.

    Install copies the machine file and `scripts/` alone, so nothing else is read.

    Args:
        machine_file: The `.asm.toml`.

    Returns:
        Each symbolic link or special file, in path order.
    """
    scripts = machine_file.parent / "scripts"
    entries = [machine_file]
    if scripts.is_symlink() or scripts.exists():
        entries.append(scripts)
    if scripts.is_dir() and not scripts.is_symlink():
        entries.extend(sorted(scripts.rglob("*")))
    return [
        p for p in entries if not (stat.S_ISREG(mode := p.lstat().st_mode) or stat.S_ISDIR(mode))
    ]


def _refuse_odd(machine_file: pathlib.Path, shown: pathlib.Path) -> None:
    """Refuse a bundle that holds a link or a special file.

    Args:
        machine_file: The `.asm.toml` whose bundle is read.
        shown: The `.asm.toml` the message names.

    Raises:
        OperatorError: The bundle holds one, or cannot be read.
    """
    try:
        odd = _not_plain(machine_file)
    except OSError as exc:
        raise errors.OperatorError(f"could not read {shown}: {exc}") from exc
    if odd:
        names = ", ".join(str(shown.parent / p.relative_to(machine_file.parent)) for p in odd)
        raise errors.OperatorError(
            f"{shown}: a machine bundle holds plain files and folders only; refused: {names}"
        )


def _refuse_live(name: str, verb: str) -> None:
    """Refuse to change an installed machine while any instance of that name has a live worker.

    A live worker runs the installed `scripts/` as they are when each tool state starts, so a
    swap would run code its instance never recorded. A dormant instance meets the bundle drift
    check at its next start instead.

    Args:
        name: The machine.
        verb: The command, as the refusal names it.

    Raises:
        OperatorError: An instance of that name, in any repository, has a live worker.
    """
    for repo_state in sorted(paths.state_base().glob("*")):
        instance = layout.machines_root(repo_state) / name
        if process.worker_is_alive(instance):
            repo = paths.repo_root_of_id(repo_state.name) or repo_state
            raise errors.OperatorError(
                f"{name} is running in {repo} (instance {instance}); {verb} would change the"
                f" scripts it runs. Stop it first: `agent6 machine stop {name}` there."
            )


def _stage(machine_file: pathlib.Path) -> pathlib.Path:
    """Copy one bundle to a new staging folder among the installed ones, following no link.

    Args:
        machine_file: The source `.asm.toml`.

    Returns:
        The staging folder: `machine.asm.toml` and the `scripts/` copy.

    Raises:
        OperatorError: The bundle holds a link or a special file, or the copy failed.
    """
    _refuse_odd(machine_file, machine_file)
    base = installed.root()
    paths.mkdir_for_real_user(base)
    # A dot name fails the name rule, so a crash's leftover is never read as installed.
    staging = pathlib.Path(tempfile.mkdtemp(prefix=".staging-", dir=base))
    scripts = machine_file.parent / "scripts"
    try:
        shutil.copyfile(machine_file, staging / installed.FILE, follow_symlinks=False)
        if scripts.is_dir():
            shutil.copytree(
                scripts, staging / "scripts", symlinks=True, ignore=shutil.ignore_patterns(".git")
            )
    except OSError as exc:
        shutil.rmtree(staging, ignore_errors=True)
        raise errors.OperatorError(f"could not copy {machine_file}: {exc}") from exc
    return staging


def _checked(
    staging: pathlib.Path, source: pathlib.Path, config_paths: tuple[pathlib.Path, ...]
) -> schema.MachineSpec:
    """Return the machine a staged copy declares, once it passes what install checks.

    The copy is checked rather than its source, so the bytes checked are the bytes installed.

    Args:
        staging: The staged bundle.
        source: The source `.asm.toml`, which messages name.
        config_paths: The `--config FILE` layers its `[config]` tables merge over.

    Returns:
        The parsed machine.

    Raises:
        OperatorError: The copy holds a link or a special file, the machine does not load, a
            script it names is missing or leaves its `scripts/` folder, or a start here would
            refuse its `[config]`.
    """
    machine_file = staging / installed.FILE
    _refuse_odd(machine_file, source)
    try:
        spec = semantics.load_machine(machine_file)
    except schema.MachineError as exc:
        problems = exc.problems
    else:
        problems = bundle.validate_bundle(spec, machine_file)
        refusal = state_configs.overlay_error(spec, pathlib.Path.cwd(), config_paths)
        if refusal is not None:
            problems.append(refusal)
        if not problems:
            return spec
    lines = "".join(f"\n  - {p}" for p in problems)
    raise errors.OperatorError(f"{source} is not a valid machine:{lines}")


def _publish(staging: pathlib.Path, name: str, *, url: str, kind: str, source_sha: str) -> None:
    """Swap the staging folder into place with its install record.

    Args:
        staging: The staged bundle.
        name: The machine's name.
        url: The source, for the record.
        kind: How the source was read: `file`, `dir` or `git`.
        source_sha: The cloned commit, or "".

    Raises:
        OperatorError: The write or the swap failed.
    """
    try:
        paths.chown_to_real_user(staging)
        installs.publish_staged(
            staging,
            installed.root() / name,
            url=url,
            kind=kind,
            source_sha=source_sha,
            sha256=bundle_digest(staging),
        )
    except OSError as exc:
        raise errors.OperatorError(f"could not install {name}: {exc}") from exc


def _sandbox_sets(config: dict[str, Any]) -> list[str]:
    """Return each `sandbox` key a config table sets, with its value."""
    if "sandbox" not in config:
        return []
    leaves = layer_data.flatten_leaves({"sandbox": config["sandbox"]})
    return [f"sets {key} = {json.dumps(value, default=str)}" for key, value in leaves.items()]


def _state_line(state: schema.StateSpec) -> str:
    """Return a state's kind and, for a tool state, the command it runs."""
    if isinstance(state, schema.ToolState):
        return f"tool: {shlex.join(state.command)}"
    if isinstance(state, schema.AgentState):
        return f"agent, mode {state.mode}"
    return state.kind


def _print_capabilities(spec: schema.MachineSpec) -> None:
    """Print what a machine can do: its states, budget, commands, variables and sandbox keys.

    Install and update print it for each machine they put in place.

    Args:
        spec: The machine.
    """
    cap = spec.budget.max_usd
    spend = f" or {budget_usage.format_usd(cap)} of spend" if cap is not None else "; no spend cap"
    header = (
        f"{spec.machine}: {grammar.plural(len(spec.states), 'state')}; stops after"
        f" {grammar.plural(spec.budget.max_transitions, 'transition')}{spend}"
    )
    rows: list[tuple[str, str]] = []
    for name, state in spec.states.items():
        rows.append((name, _state_line(state)))
        if isinstance(state, schema.ToolState) and state.pass_env:
            rows.append(("", f"asks for {', '.join(state.pass_env)}"))
        if isinstance(state, (schema.AgentState, schema.ToolState)):
            rows.extend(("", line) for line in _sandbox_sets(state.config))
    rows.extend(("[config]", line) for line in _sandbox_sets(spec.config))
    width = max(len(name) for name, _ in rows)
    print(common.sgr(header, "1"))
    print("\n".join(f"  {name:<{width}}  {text}" for name, text in rows))


def _install(
    files: list[pathlib.Path],
    *,
    url: str,
    kind: str,
    source_sha: str,
    force: bool,
    config_paths: tuple[pathlib.Path, ...],
) -> list[schema.MachineSpec]:
    """Copy every machine a source offers to staging, check each copy, then swap each into place.

    One refusal installs nothing: a bundle that does not check, two files of one name, a name
    installed already without `force`, or one with a live instance.

    Args:
        files: The source's machine files.
        url: The source, for the install record.
        kind: How the source was read: `file`, `dir` or `git`.
        source_sha: The cloned commit, or "".
        force: Replace an installed machine of the same name.
        config_paths: The `--config FILE` layers each machine's `[config]` merges over.

    Returns:
        The installed machines.

    Raises:
        OperatorError: The source offers no machine, or a refusal above.
    """
    if not files:
        raise errors.OperatorError(
            f"no machines found in {installs.without_credential(url)}"
            " (expected *.asm.toml in it or in its machines/)"
        )
    stagings: list[pathlib.Path] = []
    staged: list[tuple[schema.MachineSpec, pathlib.Path]] = []
    try:
        for f in files:
            stagings.append(_stage(f))
            staged.append((_checked(stagings[-1], f, config_paths), stagings[-1]))
        by_name: dict[str, list[pathlib.Path]] = collections.defaultdict(list)
        for f, (spec, _) in zip(files, staged, strict=True):
            by_name[spec.machine].append(f)
        for name, named in by_name.items():
            if len(named) > 1:
                raise errors.OperatorError(
                    f"{len(named)} machine files declare {name!r}"
                    f" ({', '.join(str(f) for f in named)}); nothing was installed"
                )
        if not force and (taken := [n for n in by_name if (installed.root() / n).exists()]):
            raise errors.OperatorError(
                f"already installed: {', '.join(sorted(taken))}; use --force to replace"
                " (nothing was installed)"
            )
        for name in by_name:
            if (installed.root() / name).exists():
                _refuse_live(name, "install --force")
        for spec, staging in staged:
            _publish(staging, spec.machine, url=url, kind=kind, source_sha=source_sha)
    finally:
        # A published folder was renamed away; this removes the rest, refused ones too.
        for staging in stagings:
            shutil.rmtree(staging, ignore_errors=True)
    return [spec for spec, _ in staged]


def cmd_install(source: str, *, force: bool, config_paths: tuple[pathlib.Path, ...]) -> int:
    """Install the machines a file, a folder or a git repository offers.

    A folder, or a clone, is read as `agent6 machine` reads a repository: the `.asm.toml` files
    in it and in its `machines/` folder.

    Args:
        source: A `.asm.toml` file, a folder, or a git URL.
        force: Replace an installed machine of the same name.
        config_paths: The `--config FILE` layers each machine's `[config]` merges over.

    Returns:
        The exit code, 0.

    Raises:
        OperatorError: The clone or a check refused; nothing was installed.
    """
    local = installs.local_source(source, "machine install")
    if local.exists():
        url = str(local.resolve())
        kind = "dir" if local.is_dir() else "file"
        files = _source_files(local, source) if kind == "dir" else [local]
        specs = _install(
            files, url=url, kind=kind, source_sha="", force=force, config_paths=config_paths
        )
    else:
        with tempfile.TemporaryDirectory(prefix="agent6-machine-", dir=paths.private_temp()) as tmp:
            clone = pathlib.Path(tmp) / "repo"
            sha = installs.git_clone(source, clone)
            files = _source_files(clone, installs.without_credential(source))
            specs = _install(
                files,
                url=source,
                kind="git",
                source_sha=sha,
                force=force,
                config_paths=config_paths,
            )
        url = source
    for spec in sorted(specs, key=lambda s: s.machine):
        _print_capabilities(spec)
    names = ", ".join(sorted(s.machine for s in specs))
    print(f"Installed {common.sgr(names, '1')} from {installs.short_source(url)}")
    print(common.sgr("Run one in any repository with `agent6 machine run <name>`.", "2"))
    return 0


def _source_files(folder: pathlib.Path, source: str) -> list[pathlib.Path]:
    """Return the machine files a folder offers, as `agent6 machine` reads a repository.

    Args:
        folder: The source folder or clone.
        source: The source as the operator gave it, for the message.

    Returns:
        The `.asm.toml` files in it and in its `machines/`.

    Raises:
        OperatorError: Its `machines/` is a link, which could reach any folder on this host.
    """
    if (folder / "machines").is_symlink():
        raise errors.OperatorError(
            f"{source}: its machines/ is a link; refused, since install follows no link"
        )
    return machine_state.machine_files(folder)


@contextlib.contextmanager
def _origin_files(origin: installs.Origin) -> Generator[tuple[list[pathlib.Path], str]]:
    """Yield the machine files a recorded origin offers now, and the commit for a clone.

    Args:
        origin: The install record.

    Yields:
        The files, none when a local origin is gone, and the clone's commit or "".

    Raises:
        OperatorError: The clone failed.
    """
    if origin.kind == "git":
        with tempfile.TemporaryDirectory(prefix="agent6-machine-", dir=paths.private_temp()) as tmp:
            clone = pathlib.Path(tmp) / "repo"
            sha = installs.git_clone(origin.url, clone)
            yield _source_files(clone, installs.without_credential(origin.url)), sha
        return
    local = pathlib.Path(origin.url)
    if origin.kind == "dir":
        yield (_source_files(local, origin.url) if local.is_dir() else []), ""
    else:
        yield ([local] if local.is_file() else []), ""


def _declaring(files: list[pathlib.Path], name: str) -> pathlib.Path | None:
    """Return the one file that declares the name, or None when none does and every file loads.

    Args:
        files: The origin's machine files.
        name: The installed machine's name.

    Returns:
        The file, or None.

    Raises:
        OperatorError: Several files declare the name, as install refuses; or none does and a
            file does not load, which may be the machine's own.
    """
    found: list[pathlib.Path] = []
    broken: list[str] = []
    for f in files:
        try:
            if semantics.load_machine(f).machine == name:
                found.append(f)
        except schema.MachineError as exc:
            broken.extend(f"{f}: {problem}" for problem in exc.problems)
    if len(found) > 1:
        raise errors.OperatorError(
            f"{len(found)} machine files declare {name!r} ({', '.join(str(f) for f in found)})"
        )
    if not found and broken:
        lines = "".join(f"\n  - {line}" for line in broken)
        raise errors.OperatorError(f"no file in the origin declares {name!r}; not valid:{lines}")
    return found[0] if found else None


def _update_one(folder: pathlib.Path, config_paths: tuple[pathlib.Path, ...]) -> tuple[str, str]:
    """Install one machine again from its recorded origin when the origin changed it.

    A replaced machine prints what it can do.

    Args:
        folder: The installed machine's folder.
        config_paths: The `--config FILE` layers its `[config]` merges over.

    Returns:
        `updated`, `unchanged` or `skipped`, and the note a skip carries.

    Raises:
        OperatorError: The clone or the origin's bundle refused, the origin holds two files of
            the name or one that does not load, or a live instance runs the installed copy.
    """
    origin = installs.read_origin(folder)
    if origin is None or not origin.url:
        return "skipped", "(no origin recorded)"
    if bundle_digest(folder) != origin.sha256:
        source = installs.without_credential(origin.url)
        command = shlex.join(("agent6", "machine", "install", "--force", source))
        return "skipped", f"(edited since install; `{command}` replaces it)"
    with _origin_files(origin) as (files, sha):
        source = _declaring(files, folder.name)
        if source is None:
            return "skipped", "(gone from origin)"
        staging = _stage(source)
        try:
            spec = _checked(staging, source, config_paths)
            if bundle_digest(staging) == origin.sha256:
                return "unchanged", ""
            _refuse_live(folder.name, "update")
            _publish(staging, folder.name, url=origin.url, kind=origin.kind, source_sha=sha)
        finally:
            shutil.rmtree(staging, ignore_errors=True)
    _print_capabilities(spec)
    return "updated", ""


def _installed_folder(name: str) -> pathlib.Path:
    """Return an installed machine's folder.

    Args:
        name: The machine, as typed.

    Returns:
        The folder.

    Raises:
        OperatorError: The name breaks the name rule, or no machine of that name is installed.
    """
    if not name_rule.is_valid(name):
        raise errors.OperatorError(f"invalid machine name {name!r} ({schema.MACHINE_NAME_RULE})")
    folder = installed.root() / name
    if not folder.is_dir():
        names = ", ".join(f.parent.name for f in installed.machine_files()) or "none"
        raise errors.OperatorError(f"{name!r} is not installed; installed: {names}")
    return folder


def cmd_update(name: str, *, config_paths: tuple[pathlib.Path, ...]) -> int:
    """Fetch one installed machine, or every one, from its origin and print a row for each.

    A copy edited since install is skipped: `install --force` replaces it.

    Args:
        name: The machine, or "" for every installed one.
        config_paths: The `--config FILE` layers each machine's `[config]` merges over.

    Returns:
        The exit code, 0.

    Raises:
        OperatorError: The name is invalid or not installed, or an origin refused.
    """
    targets = [_installed_folder(name)] if name else [f.parent for f in installed.machine_files()]
    if not targets:
        print("no machines installed. Install one with `agent6 machine install <source>`.")
        return 0
    width = max(len(folder.name) for folder in targets)
    counts = {"updated": 0, "unchanged": 0, "skipped": 0}
    for folder in targets:
        try:
            status, note = _update_one(folder, config_paths)
        except errors.OperatorError as exc:
            raise errors.OperatorError(f"{folder.name}: {exc}") from exc
        counts[status] += 1
        line = f"  {folder.name:<{width}}  {f'{status}  {note}'.rstrip()}"
        print(line if status == "updated" else common.sgr(line, "2"))
    print(common.sgr(", ".join(f"{n} {k}" for k, n in counts.items() if n), "1"))
    return 0


def cmd_remove(name: str) -> int:
    """Delete an installed machine and its install record; each instance keeps its bundle.

    Args:
        name: The machine.

    Returns:
        The exit code, 0.

    Raises:
        OperatorError: The name is invalid or not installed, or an instance of it is live.
    """
    folder = _installed_folder(name)
    _refuse_live(name, "remove")
    installs.remove(folder)
    print(f"removed {name}")
    return 0

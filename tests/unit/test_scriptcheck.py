# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""Tests for `machine create`/`check`/`test` script validation (cli/scriptcheck)."""

from __future__ import annotations

import pathlib
import shutil
import subprocess
import tempfile

import pytest

from agent6 import kinds
from agent6.app.machine import scriptcheck
from agent6.sandbox import jail, jail_launcher
from tests.jail_env import require_userns_jail

_CLEAN = "import json\n\n\ndef f(x: int) -> str:\n    return json.dumps({'v': x})\n"


def _write(scripts_dir: pathlib.Path, name: str, body: str) -> None:
    scripts_dir.mkdir(parents=True, exist_ok=True)
    (scripts_dir / name).write_text(body, encoding="utf-8")


def _need(tool: str) -> None:
    """Skip without the tool, then require the jail the tool runs in."""
    if tool not in scriptcheck.available_tools():
        pytest.skip(f"{tool} not installed in this environment")
    require_userns_jail()


# --- static: ruff + pyrefly -------------------------------------------------


def test_lint_typecheck_clean(tmp_path: pathlib.Path) -> None:
    _need("ruff")
    _need("pyrefly")
    _write(tmp_path / "scripts", "ok.py", _CLEAN)
    assert scriptcheck.lint_and_typecheck(tmp_path / "scripts", "full") == []


def _recorded_jail(
    monkeypatch: pytest.MonkeyPatch, tmp_path: pathlib.Path
) -> list[kinds.JailPolicy]:
    """Lay down one clean script and record each policy the check hands the jail."""
    _write(tmp_path / "scripts", "ok.py", _CLEAN)
    seen: list[kinds.JailPolicy] = []

    def _run(policy: kinds.JailPolicy) -> kinds.CommandResult:
        seen.append(policy)
        return kinds.CommandResult(
            argv=policy.argv, returncode=0, stdout="", stderr="", duration_s=0.0
        )

    def _no_child(*_args: object, **_kwargs: object) -> None:
        pytest.fail("a checker started outside the jail")

    monkeypatch.setattr(jail, "run_in_jail", _run)
    monkeypatch.setattr(subprocess, "Popen", _no_child)
    return seen


def test_the_checkers_start_inside_a_jail_with_no_network(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Both checkers started as children of the agent6 process, outside any jail."""
    seen = _recorded_jail(monkeypatch, tmp_path)
    assert scriptcheck.lint_and_typecheck(tmp_path / "scripts", "full") == []
    assert [pathlib.Path(policy.argv[0]).name for policy in seen] == [
        tool for tool in ("ruff", "pyrefly") if tool in scriptcheck.available_tools()
    ]
    for policy in seen:
        assert policy.isolation == "full" and policy.network == "none"
        assert policy.extra_protect_paths == (policy.cwd,)
        assert not policy.extra_rw_paths


@pytest.mark.parametrize(
    ("isolation", "reason"),
    [("none", "no sandbox"), ("partial", "needs sandbox.isolation = 'full'")],
)
def test_the_checkers_do_not_run_below_full_isolation(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    isolation: kinds.IsolationLevel,
    reason: str,
) -> None:
    """Below `full` no jail cuts the network, so the check is noted as not run, never passed."""
    seen = _recorded_jail(monkeypatch, tmp_path)
    assert scriptcheck.lint_and_typecheck(tmp_path / "scripts", isolation) == []
    assert not seen
    assert capsys.readouterr().err == f"note: script lint and type check not run ({reason})\n"


def test_a_jail_that_cannot_start_is_a_problem(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _write(tmp_path / "scripts", "ok.py", _CLEAN)

    def _raise(_policy: object) -> kinds.CommandResult:
        raise jail_launcher.JailUnavailableError("no namespaces")

    monkeypatch.setattr(jail, "run_in_jail", _raise)
    problems = scriptcheck.lint_and_typecheck(tmp_path / "scripts", "full")
    assert problems
    assert all("could not run in a jail (no namespaces)" in problem for problem in problems)


def test_a_checker_writes_nothing_but_the_scripts_ruff_fixes(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The bundle is read-only to both checkers; `fix` opens the scripts to ruff alone."""
    require_userns_jail()
    _write(tmp_path / "scripts", "ok.py", _CLEAN)
    probe = tmp_path / "tools" / "probe"
    probe.parent.mkdir()
    # The second argument tells the checkers apart: ruff's is `--no-cache`, pyrefly's `--config`.
    probe.write_text(
        f'#!/bin/sh\ntouch "{tmp_path}/out$2" "{tmp_path}/scripts/in$2" 2>/dev/null\nexit 0\n',
        encoding="utf-8",
    )
    probe.chmod(0o755)

    def resolve_tool(_name: str) -> pathlib.Path:
        return probe

    monkeypatch.setattr(scriptcheck, "resolve_tool", resolve_tool)
    assert scriptcheck.lint_and_typecheck(tmp_path / "scripts", "full") == []
    written = {path.name for path in (tmp_path, tmp_path / "scripts") for path in path.iterdir()}
    assert written == {"scripts", "tools", "ok.py"}
    assert scriptcheck.lint_and_typecheck(tmp_path / "scripts", "full", fix=True) == []
    assert {path.name for path in (tmp_path / "scripts").iterdir()} == {"ok.py", "in--no-cache"}
    assert {path.name for path in tmp_path.iterdir()} == {"scripts", "tools"}


def test_a_ruff_config_that_is_a_link_is_handed_over_with_its_target(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A repository can link its `ruff.toml` to a shared one, and the launcher follows no link."""
    if scriptcheck.resolve_tool("ruff") is None:
        pytest.skip("ruff is not installed")
    shared, linked = tmp_path / "shared.toml", tmp_path / "ruff.toml"
    shared.write_text("line-length = 100\n", encoding="utf-8")
    linked.symlink_to(shared)
    seen = _recorded_jail(monkeypatch, tmp_path)
    assert scriptcheck.lint_and_typecheck(tmp_path / "scripts", "full") == []
    (lint,) = (policy for policy in seen if "ruff" in policy.argv[0])
    assert linked in lint.extra_ro_paths
    assert lint.grant_sources == ((linked, shared),)


def test_an_offline_tests_data_folder_behind_a_link_is_handed_over_with_its_target(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The bundle's copy sits under `$TMPDIR`, which can be a link."""
    bundle, disk, link = tmp_path / "bundle", tmp_path / "disk", tmp_path / "link"
    disk.mkdir()
    link.symlink_to(disk, target_is_directory=True)
    monkeypatch.setattr(tempfile, "tempdir", str(link))
    seen = _recorded_jail(monkeypatch, bundle)
    _write(bundle / "scripts", "ok_test.py", "print('ok')\n")
    assert scriptcheck.run_offline_tests(bundle, "full").ran == 1
    (data,) = seen[0].extra_rw_paths
    assert data.is_relative_to(link)
    assert seen[0].grant_sources == ((data, disk / data.relative_to(link)),)


def test_lint_catches_undefined_name(tmp_path: pathlib.Path) -> None:
    _need("ruff")
    _write(tmp_path / "scripts", "bad.py", "print(undefined_name)\n")
    problems = scriptcheck.lint_and_typecheck(tmp_path / "scripts", "full")
    assert any("ruff" in p for p in problems)


_TYPED_BUG = "def f(x: str) -> int:\n    return x + 1\n"


def test_typecheck_catches_type_error(tmp_path: pathlib.Path) -> None:
    """An unconfigured pyrefly run uses its `basic` preset, which reports no type error."""
    _need("pyrefly")
    _write(tmp_path / "scripts", "bad.py", _TYPED_BUG)
    problems = scriptcheck.lint_and_typecheck(tmp_path / "scripts", "full")
    assert any("pyrefly" in p and "scripts/bad.py:2" in p for p in problems), problems


def test_typecheck_requires_annotations(tmp_path: pathlib.Path) -> None:
    """The check runs the `strict` preset: the default one passes an unannotated parameter."""
    _need("pyrefly")
    _write(tmp_path / "scripts", "loose.py", "def f(x):\n    return x\n")
    problems = scriptcheck.lint_and_typecheck(tmp_path / "scripts", "full")
    assert any("pyrefly" in p and "scripts/loose.py:1" in p for p in problems), problems


def test_typecheck_ignores_a_pyrefly_config_in_the_bundle(tmp_path: pathlib.Path) -> None:
    """A `pyrefly.toml` beside or above the scripts could switch an error kind off for them."""
    _need("pyrefly")
    _write(tmp_path / "scripts", "bad.py", _TYPED_BUG)
    for directory in (tmp_path, tmp_path / "scripts"):
        (directory / "pyrefly.toml").write_text(
            "[errors]\nunsupported-operation = false\n", encoding="utf-8"
        )
    problems = scriptcheck.lint_and_typecheck(tmp_path / "scripts", "full")
    assert any("pyrefly" in p for p in problems), problems


def test_typecheck_resolves_an_import_of_a_sibling_script(tmp_path: pathlib.Path) -> None:
    """A script imports the module beside it, in a subdirectory too, as it does when it runs."""
    _need("pyrefly")
    helper = "def double(value: int) -> int:\n    return value * 2\n"
    caller = "import helper\n\n\ndef f(x: int) -> int:\n    return helper.double(x)\n"
    for directory in (tmp_path / "scripts", tmp_path / "scripts" / "nested"):
        _write(directory, "helper.py", helper)
        _write(directory, "caller.py", caller)
    problems = scriptcheck.lint_and_typecheck(tmp_path / "scripts", "full")
    assert not any("pyrefly" in p for p in problems), problems


def test_typecheck_skips_test_files(tmp_path: pathlib.Path) -> None:
    """Pyrefly is not run on `*_test.py` (mock internals trip it); ruff still is."""
    _need("pyrefly")
    _write(tmp_path / "scripts", "x_test.py", _TYPED_BUG)
    problems = scriptcheck.lint_and_typecheck(tmp_path / "scripts", "full")
    assert not any("pyrefly" in p for p in problems)


def test_no_python_scripts_is_clean(tmp_path: pathlib.Path) -> None:
    _write(tmp_path / "scripts", "run.sh", "#!/bin/sh\necho hi\n")
    assert scriptcheck.lint_and_typecheck(tmp_path / "scripts", "full") == []


def test_missing_scripts_dir_is_clean(tmp_path: pathlib.Path) -> None:
    assert scriptcheck.lint_and_typecheck(tmp_path / "nope", "full") == []


def test_lint_follows_the_bundles_ruff_config(tmp_path: pathlib.Path) -> None:
    """Lint follows the bundle's ruff config.

    Ruff runs on the real files, so its own discovery applies and the nearest config above the
    machine file (here the bundle's own ruff.toml) pins the rules; under `ruff --isolated` the
    verdict tracks the installed ruff's defaults, and the shipped code-fixer bundle fails on rules a
    newer ruff turns on.
    """
    _need("ruff")
    (tmp_path / "ruff.toml").write_text('[lint]\nignore = ["F401"]\n', encoding="utf-8")
    _write(tmp_path / "scripts", "imports.py", "import json\n")
    assert scriptcheck.lint_and_typecheck(tmp_path / "scripts", "full") == []


def test_create_fix_mode_lints_under_the_destinations_config(tmp_path: pathlib.Path) -> None:
    """`machine create` in fix mode lints under the destination's config.

    The draft lives in a scratch dir outside the repo, where ruff's discovery cannot see the config
    the published bundle will be checked under; `ruff_config_from` resolves it from the publish
    destination so the draft gate and the operator's later `machine check` agree.
    """
    _need("ruff")
    dest = tmp_path / "repo"
    dest.mkdir()
    (dest / "ruff.toml").write_text('[lint]\nignore = ["F401"]\n', encoding="utf-8")
    body = "import json\n"
    _write(tmp_path / "scratch" / "scripts", "imports.py", body)
    problems = scriptcheck.lint_and_typecheck(
        tmp_path / "scratch" / "scripts", "full", fix=True, ruff_config_from=dest
    )
    assert not any("ruff" in p for p in problems)
    # F401 is off in the destination's config: nothing to fix, file untouched.
    assert (tmp_path / "scratch" / "scripts" / "imports.py").read_text(encoding="utf-8") == body


# --- dynamic: offline test execution (jail patched, no fork) ----------------


def _fake_jail(returncode: int, stderr: str = "") -> object:
    def run(policy: object) -> kinds.CommandResult:
        # Real jailed stderr names the TEMP COPY the runner executes in (the
        # real bundle is under the masked state dir); the fake mirrors that by
        # substituting the policy's cwd for a {cwd} placeholder.
        cwd = str(getattr(policy, "cwd", ""))
        return kinds.CommandResult(
            argv=("python3", "scripts/thing_test.py"),
            returncode=returncode,
            stdout="",
            stderr=stderr.replace("{cwd}", cwd),
            duration_s=0.0,
        )

    return run


def _run_python_script(policy: kinds.JailPolicy) -> kinds.CommandResult:
    """Execute a known test fixture at the jail seam, without building a nested sandbox."""
    import os
    import sys

    result = subprocess.run(
        # The mock tests name the jail's `python3`; a checker names its own binary.
        [sys.executable, *policy.argv[1:]] if policy.argv[0] == "python3" else policy.argv,
        cwd=policy.cwd,
        env={**os.environ, **dict(policy.env)},
        capture_output=True,
        text=True,
        timeout=policy.timeout_s,
        check=False,
    )
    return kinds.CommandResult(
        argv=policy.argv,
        returncode=result.returncode,
        stdout=result.stdout,
        stderr=result.stderr,
        duration_s=0.0,
    )


@pytest.mark.parametrize(
    "source",
    [
        "assert 1 + 1 == 2\n",
        "import unittest\n\nclass NeverRun(unittest.TestCase):\n"
        "    def test_failure(self):\n        self.fail('no main call')\n",
    ],
)
def test_offline_tests_count_script_executions_not_discovered_cases(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, source: str
) -> None:
    """Offline tests are scripts: a TestCase with no main call exits zero but is not discovered."""
    _write(tmp_path / "scripts", "thing_test.py", source)
    monkeypatch.setattr(jail, "run_in_jail", _run_python_script)
    outcome = scriptcheck.run_offline_tests(tmp_path, "full")
    assert outcome.problems == ()
    assert outcome.ran == 1
    assert outcome.skipped == 0


def test_offline_tests_pass(tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _write(tmp_path / "scripts", "thing_test.py", "print('ok')\n")
    monkeypatch.setattr(jail, "run_in_jail", _fake_jail(0))
    assert scriptcheck.run_offline_tests(tmp_path, "full").problems == ()


def test_offline_tests_disable_python_bytecode(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _write(tmp_path / "scripts", "thing_test.py", "print('ok')\n")
    seen: list[kinds.JailPolicy] = []

    def _run(policy: kinds.JailPolicy) -> kinds.CommandResult:
        seen.append(policy)
        return kinds.CommandResult(
            argv=policy.argv,
            returncode=0,
            stdout="",
            stderr="",
            duration_s=0.0,
        )

    monkeypatch.setattr(jail, "run_in_jail", _run)

    assert scriptcheck.run_offline_tests(tmp_path, "full").problems == ()
    assert ("PYTHONDONTWRITEBYTECODE", "1") in seen[0].env


def test_offline_tests_fail_surfaces_stderr(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _write(tmp_path / "scripts", "thing_test.py", "raise SystemExit(1)\n")
    monkeypatch.setattr(jail, "run_in_jail", _fake_jail(1, "AssertionError: boom"))
    problems = scriptcheck.run_offline_tests(tmp_path, "full").problems
    assert len(problems) == 1
    assert "thing_test.py" in problems[0]
    assert "boom" in problems[0]


def test_offline_tests_relativize_bundle_paths(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Tracebacks from the jailed test name the absolute bundle dir; the
    # diagnostic is fed back into the authoring prompt, so host paths get
    # stripped down to bundle-relative ones.
    _write(tmp_path / "scripts", "thing_test.py", "raise SystemExit(1)\n")
    stderr = 'File "{cwd}/scripts/thing_test.py", line 1\nNameError: x'
    monkeypatch.setattr(jail, "run_in_jail", _fake_jail(1, stderr))
    problems = scriptcheck.run_offline_tests(tmp_path, "full").problems
    assert "agent6-scripttest" not in problems[0]  # the temp copy's path is stripped
    assert 'File "scripts/thing_test.py"' in problems[0]


def test_offline_tests_skipped_on_none_profile(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _write(tmp_path / "scripts", "thing_test.py", "print('ok')\n")
    called = False

    def _boom(_policy: object) -> kinds.CommandResult:  # pragma: no cover - must not run
        nonlocal called
        called = True
        return kinds.CommandResult(argv=(), returncode=0, stdout="", stderr="", duration_s=0.0)

    monkeypatch.setattr(jail, "run_in_jail", _boom)
    outcome = scriptcheck.run_offline_tests(tmp_path, "none")
    assert outcome.problems == ()
    assert outcome.skipped == 1 and "no sandbox" in outcome.skip_reason
    assert not called


def test_offline_tests_skipped_on_partial_profile(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    # `partial` has a jail but no network namespace, so network="none" cannot
    # be honored: model-authored scripts would reach the host network. They must
    # NOT run, and the outcome carries the skip for the caller's verdict (a
    # stderr aside beside an OK verdict read as "tests ran green").
    _write(tmp_path / "scripts", "thing_test.py", "print('ok')\n")
    called = False

    def _boom(_policy: object) -> kinds.CommandResult:  # pragma: no cover - must not run
        nonlocal called
        called = True
        return kinds.CommandResult(argv=(), returncode=0, stdout="", stderr="", duration_s=0.0)

    monkeypatch.setattr(jail, "run_in_jail", _boom)
    outcome = scriptcheck.run_offline_tests(tmp_path, "partial")
    assert outcome.problems == () and not called
    assert outcome.skipped == 1 and "sandbox.isolation = 'full'" in outcome.skip_reason
    assert capsys.readouterr().err == ""  # the caller owns the rendering


def test_offline_tests_no_test_files(tmp_path: pathlib.Path) -> None:
    _write(tmp_path / "scripts", "real.py", "print('hi')\n")
    assert scriptcheck.run_offline_tests(tmp_path, "full").problems == ()


def test_offline_tests_jail_unavailable_surfaces_diagnostic(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _write(tmp_path / "scripts", "thing_test.py", "print('ok')\n")

    def _raise(_policy: object) -> kinds.CommandResult:
        raise jail_launcher.JailUnavailableError("no namespaces")

    monkeypatch.setattr(jail, "run_in_jail", _raise)
    problems = scriptcheck.run_offline_tests(tmp_path, "full").problems
    assert len(problems) == 1
    assert "could not run offline tests" in problems[0]


def test_static_diagnostics_relativize_temp_paths(tmp_path: pathlib.Path) -> None:
    # ruff diagnostics used to name the private temp copy; they now read as
    # bundle-relative paths, like the offline-test diagnostics.
    _need("ruff")
    _write(tmp_path / "scripts", "bad.py", "print(undefined_name)\n")
    problems = scriptcheck.lint_and_typecheck(tmp_path / "scripts", "full")
    assert problems
    assert "agent6-scriptcheck-" not in problems[0]
    assert "scripts/bad.py" in problems[0]


def test_offline_tests_get_a_fresh_data_dir_per_test(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # The docstring promise: state one test's script leaves in
    # $AGENT6_MACHINE_DATA_DIR must not leak into the next test.
    _write(tmp_path / "scripts", "a_test.py", "pass\n")
    _write(tmp_path / "scripts", "b_test.py", "pass\n")

    def _run(policy: kinds.JailPolicy) -> kinds.CommandResult:
        data = pathlib.Path(policy.extra_rw_paths[0])
        marker = data / "marker"
        rc = 1 if marker.exists() else 0  # a leaked marker fails the later test
        marker.write_text("x", encoding="utf-8")
        return kinds.CommandResult(
            argv=policy.argv, returncode=rc, stdout="", stderr="leaked marker", duration_s=0.0
        )

    monkeypatch.setattr(jail, "run_in_jail", _run)
    assert scriptcheck.run_offline_tests(tmp_path, "full").problems == ()
    assert not (tmp_path / ".scriptcheck_data").exists()  # still cleaned up after


def test_offline_tests_run_from_a_copy_outside_the_state_dir(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The real bundle lives under the per-repo state dir, which the jail MASKS.

    Tests run in place saw an empty tree ('python3: can't open file') or the launcher failed rootfs
    setup. The runner must hand the jail a private temp copy instead (caught by a live machine-
    create run; the old tmp_path fixtures covered the in-place path vacuously).
    """
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "statehome"))
    bundle = tmp_path / "statehome" / "repo-id" / "sessions" / "machines" / "draft"
    _write(bundle / "scripts", "thing_test.py", "print('ok')\n")
    seen_cwds: list[str] = []

    def run(policy: object) -> kinds.CommandResult:
        seen_cwds.append(str(getattr(policy, "cwd", "")))
        return kinds.CommandResult(
            argv=("python3", "scripts/thing_test.py"),
            returncode=0,
            stdout="",
            stderr="",
            duration_s=0.0,
        )

    monkeypatch.setattr(jail, "run_in_jail", run)
    assert scriptcheck.run_offline_tests(bundle, "full").problems == ()
    assert seen_cwds and all("statehome" not in c for c in seen_cwds)


def test_fix_mode_applies_safe_fixes_and_writes_back(tmp_path: pathlib.Path) -> None:
    """Machine create validates its OWN generated bundle.

    A fixable-only problem (an unused import) is fixed in place and does not fail the attempt,
    which would burn a whole authoring round on it. The default (operator-facing check/test) never
    mutates.
    """
    _need("ruff")
    body = "import json\nimport os\n\n\ndef f(x: int) -> str:\n    return json.dumps({'v': x})\n"
    _write(tmp_path / "scripts", "fixable.py", body)
    # Default: reported, file untouched.
    assert scriptcheck.lint_and_typecheck(tmp_path / "scripts", "full")
    assert (tmp_path / "scripts" / "fixable.py").read_text() == body
    # Fix mode: repaired in place, nothing reported for the fixable part.
    problems = scriptcheck.lint_and_typecheck(tmp_path / "scripts", "full", fix=True)
    fixed = (tmp_path / "scripts" / "fixable.py").read_text()
    assert "import os" not in fixed
    assert not any("ruff" in p for p in problems)


def test_the_create_lint_anchors_relative_patterns_where_machine_check_does(
    tmp_path: pathlib.Path,
) -> None:
    """The create lint anchors relative patterns where `machine check` does.

    `--config` anchors a relative per-file-ignores glob to the cwd, so a `scripts/*` ignore in the
    repo's pyproject would silence the draft (linted from its workspace) and fire on the published
    bundle under `machine check`.
    """
    _need("ruff")
    repo = tmp_path / "repo"
    (repo / "machines").mkdir(parents=True)
    (repo / "pyproject.toml").write_text(
        '[tool.ruff]\nline-length = 20\n[tool.ruff.lint]\nselect = ["E501"]\n'
        '[tool.ruff.lint.per-file-ignores]\n"scripts/*" = ["E501"]\n',
        encoding="utf-8",
    )
    workspace = tmp_path / "ws"
    (workspace / "scripts").mkdir(parents=True)
    (workspace / "scripts" / "helper.py").write_text(
        "VALUE = 'a line that is longer than twenty characters'\n", encoding="utf-8"
    )
    drafted = scriptcheck.lint_and_typecheck(
        workspace / "scripts", "full", ruff_config_from=repo / "machines"
    )
    published = repo / "machines" / "m"
    shutil.copytree(workspace, published)
    checked = scriptcheck.lint_and_typecheck(published / "scripts", "full")
    assert any("E501" in p for p in checked), checked
    assert any("E501" in p for p in drafted), drafted
    assert not any(str(workspace) in p for p in drafted), drafted  # bundle-relative paths

# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""`agent6 machine install`, `update` and `remove`: machines kept outside the repository."""

from __future__ import annotations

import dataclasses
import os
import pathlib
import subprocess
from typing import Any

import pytest

from agent6 import errors, installs, paths
from agent6.app.machine import listing
from agent6.config import layer_data
from agent6.machine import installed
from agent6.sandbox import detect
from agent6.sessions import process
from agent6.ui.cli import completers, entry, machine_install

SAY = """
machine = "{name}"
version = 1
initial = "speak"

[budget]
max_usd = 2.0
max_transitions = 5

[config.sandbox]
network = "session"

[states.speak]
kind = "tool"
command = ["python3", "scripts/say.py", "{{{{ word }}}}"]
timeout_s = 30
pass_env = ["SAY_TOKEN"]
on = {{ ok = "done", nonzero = "done", timeout = "done" }}
config.sandbox.network = "host"

[vars.operator]
word = {{ type = "str", value = "hi" }}

[states.done]
kind = "terminal"
status = "ok"
reason = "spoke"
"""


def _bundle(folder: pathlib.Path, name: str = "say", script: str = 'print("hi")\n') -> pathlib.Path:
    """Write `<folder>/<name>.asm.toml` with `scripts/say.py` beside it."""
    (folder / "scripts").mkdir(parents=True, exist_ok=True)
    (folder / "scripts" / "say.py").write_text(script, encoding="utf-8")
    machine = folder / f"{name}.asm.toml"
    machine.write_text(SAY.format(name=name), encoding="utf-8")
    return machine


WAITER = """
machine = "waiter"
version = 1
initial = "poll"

[budget]
max_transitions = 5

[states.poll]
kind = "wait"
delay_s = "3600"
on = { tick = "act", signal = "act" }

[states.act]
kind = "tool"
command = ["sh", "scripts/v.sh"]
timeout_s = 30
on = { ok = "done", nonzero = "done", timeout = "done" }

[states.done]
kind = "terminal"
status = "ok"
reason = "acted"
"""


def _waiter(folder: pathlib.Path) -> pathlib.Path:
    """Write a machine that parks in a wait, then runs `scripts/v.sh`."""
    (folder / "scripts").mkdir(parents=True, exist_ok=True)
    (folder / "scripts" / "v.sh").write_text("echo v1\n", encoding="utf-8")
    machine = folder / "waiter.asm.toml"
    machine.write_text(WAITER, encoding="utf-8")
    return machine


def _home(name: str) -> pathlib.Path:
    return installed.root() / name


def test_install_copies_the_bundle_and_prints_what_it_can_do(
    tmp_path: pathlib.Path, capsys: pytest.CaptureFixture[str]
) -> None:
    machine = _bundle(tmp_path / "src")
    assert machine_install.cmd_install(str(machine), force=False, config_paths=()) == 0
    home = _home("say")
    assert (home / "machine.asm.toml").read_text(encoding="utf-8") == machine.read_text()
    assert (home / "scripts" / "say.py").read_text(encoding="utf-8") == 'print("hi")\n'
    # The folder holds the bundle alone; the record sits beside it.
    assert sorted(p.name for p in home.iterdir()) == ["machine.asm.toml", "scripts"]
    assert installs.record_path(home) == installed.root() / ".origin" / "say.toml"
    origin = installs.read_origin(home)
    assert origin is not None
    assert (origin.url, origin.kind) == (str(machine.resolve()), "file")
    assert origin.sha256 == machine_install.bundle_digest(home)
    out = capsys.readouterr().out
    lines = out.splitlines()
    assert lines[0] == "say: 2 states; stops after 5 transitions or $2.00 of spend"
    assert "  speak     tool: python3 scripts/say.py '{{ word }}'" in lines
    assert "            asks for SAY_TOKEN" in lines
    assert '            sets sandbox.network = "host"' in lines
    assert '  [config]  sets sandbox.network = "session"' in lines
    installed_at = next(i for i, line in enumerate(lines) if line.startswith("Installed say"))
    assert installed_at > lines.index("            asks for SAY_TOKEN")


def test_install_leaves_git_metadata_out_of_the_bundle(
    tmp_path: pathlib.Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A checkout under scripts/ copied its .git/config into the installed machine."""
    machine = _bundle(tmp_path / "src")
    scripts = machine.parent / "scripts"
    (scripts / ".git").mkdir()
    (scripts / ".git" / "config").write_text('[remote "origin"]\n', encoding="utf-8")
    (scripts / "nested").mkdir()
    (scripts / "nested" / ".git").write_text("gitdir: elsewhere\n", encoding="utf-8")

    assert machine_install.cmd_install(str(machine), force=False, config_paths=()) == 0
    assert list(_home("say").rglob(".git")) == []
    assert machine_install.cmd_update("say", config_paths=()) == 0
    assert "  say  unchanged\n" in capsys.readouterr().out


def test_install_from_a_folder_reads_it_as_a_repository(tmp_path: pathlib.Path) -> None:
    """The `.asm.toml` files in the folder and in its `machines/`, each with its own `scripts/`."""
    src = tmp_path / "src"
    _bundle(src, "one", 'print("one")\n')
    _bundle(src / "machines", "two", 'print("two")\n')
    assert machine_install.cmd_install(str(src), force=False, config_paths=()) == 0
    assert (_home("one") / "scripts" / "say.py").read_text(encoding="utf-8") == 'print("one")\n'
    assert (_home("two") / "scripts" / "say.py").read_text(encoding="utf-8") == 'print("two")\n'
    origin = installs.read_origin(_home("two"))
    assert origin is not None and (origin.url, origin.kind) == (str(src.resolve()), "dir")


def test_a_machine_s_install_record_stores_the_address_without_a_password() -> None:
    """A token typed into a machine's source URL reached the install record as typed."""
    staging = installed.root() / ".staging-say"
    staging.mkdir(parents=True)
    (staging / installed.FILE).write_text(SAY.format(name="say"), encoding="utf-8")
    typed = "https://user:s3cret@example.invalid/machines.git"
    machine_install._publish(staging, "say", url=typed, kind="git", source_sha="")
    record = installs.record_path(_home("say")).read_text(encoding="utf-8")
    assert "s3cret" not in record
    origin = installs.read_origin(_home("say"))
    assert origin is not None and origin.url == "https://example.invalid/machines.git"


def test_a_refused_clone_names_the_source_without_its_credential(tmp_path: pathlib.Path) -> None:
    """A refusal naming the source printed the password typed into it; git's own line drops it."""
    typed = f"file://user:s3cret@localhost{tmp_path}/missing.git"
    with pytest.raises(errors.OperatorError) as refused:
        machine_install.cmd_install(typed, force=False, config_paths=())
    assert "s3cret" not in str(refused.value)


def _git_repo(folder: pathlib.Path) -> None:
    for argv in (
        ["git", "init", "-q", "-b", "main"],
        ["git", "config", "user.email", "t@t"],
        ["git", "config", "user.name", "t"],
        ["git", "add", "-A"],
        ["git", "commit", "-qm", "seed"],
    ):
        subprocess.run(argv, cwd=folder, check=True)


def test_install_from_a_git_url_clones_and_records_the_commit(tmp_path: pathlib.Path) -> None:
    src = tmp_path / "gitsrc"
    _bundle(src)
    _git_repo(src)
    head = subprocess.run(
        ["git", "-C", str(src), "rev-parse", "HEAD"], check=True, capture_output=True, text=True
    ).stdout.strip()
    # file:// takes git's local transport; no network is involved.
    assert machine_install.cmd_install(f"file://{src}", force=False, config_paths=()) == 0
    origin = installs.read_origin(_home("say"))
    assert origin is not None
    assert (origin.url, origin.kind, origin.source_sha) == (f"file://{src}", "git", head)


@pytest.mark.parametrize("where", ["script", "scripts", "machine"])
def test_install_refuses_a_bundle_that_holds_a_symlink(tmp_path: pathlib.Path, where: str) -> None:
    src = tmp_path / "src"
    machine = _bundle(src)
    target = tmp_path / "elsewhere"
    target.mkdir()
    (target / "say.py").write_text("print('elsewhere')\n", encoding="utf-8")
    if where == "script":
        (src / "scripts" / "say.py").unlink()
        (src / "scripts" / "say.py").symlink_to(target / "say.py")
    elif where == "scripts":
        (src / "scripts" / "say.py").unlink()
        (src / "scripts").rmdir()
        (src / "scripts").symlink_to(target)
    else:
        real = tmp_path / "real.asm.toml"
        machine.rename(real)
        machine.symlink_to(real)
    with pytest.raises(errors.OperatorError, match="plain files and folders only"):
        machine_install.cmd_install(str(machine), force=False, config_paths=())
    assert not installed.root().exists() or not any(installed.root().iterdir())


@pytest.mark.parametrize("kind", ["dir", "git"])
def test_install_refuses_a_linked_machines_folder(tmp_path: pathlib.Path, kind: str) -> None:
    """A source's `machines/` link to a host folder installed the machines found there."""
    elsewhere = tmp_path / "elsewhere"
    _bundle(elsewhere, "outside")
    src = tmp_path / "src"
    src.mkdir()
    (src / "machines").symlink_to(elsewhere)
    source = str(src)
    if kind == "git":
        _git_repo(src)
        source = f"file://{src}"
    with pytest.raises(errors.OperatorError, match=r": its machines/ is a link; refused"):
        machine_install.cmd_install(source, force=False, config_paths=())
    assert not _home("outside").exists()


def test_update_refuses_an_origin_whose_machines_folder_became_a_link(
    tmp_path: pathlib.Path,
) -> None:
    """Update reads the origin as install does, so a `machines/` link there refuses."""
    src = tmp_path / "src"
    _bundle(src / "machines", "inner")
    assert machine_install.cmd_install(str(src), force=False, config_paths=()) == 0
    (src / "machines").rename(tmp_path / "moved")
    (src / "machines").symlink_to(tmp_path / "moved")
    with pytest.raises(
        errors.OperatorError, match=r"inner: .*/src: its machines/ is a link; refused"
    ):
        machine_install.cmd_update("inner", config_paths=())


def test_install_refuses_a_special_file(tmp_path: pathlib.Path) -> None:
    machine = _bundle(tmp_path / "src")
    os.mkfifo(tmp_path / "src" / "scripts" / "pipe")
    with pytest.raises(errors.OperatorError, match=r"refused: .*scripts/pipe"):
        machine_install.cmd_install(str(machine), force=False, config_paths=())
    assert not _home("say").exists()


# The overlays a start refuses: a network the schema does not know, and a path not absolute.
_REFUSED = {
    "machine": ('network = "session"\n', 'network = "none"\nextra_read_paths = ["~/notes"]\n'),
    "state": ('config.sandbox.network = "host"\n', 'config.sandbox.network = "none"\n'),
}


def _refused_overlay(machine: pathlib.Path, where: str) -> str:
    """Give the machine's or the state's `[config]` a value a start refuses; return its label."""
    old, new = _REFUSED[where]
    text = machine.read_text(encoding="utf-8")
    if where == "machine":
        text = text.replace('config.sandbox.network = "host"\n', "")
    machine.write_text(text.replace(old, new, 1), encoding="utf-8")
    return "the machine's [config]" if where == "machine" else "[states.speak.config]"


@pytest.mark.parametrize("where", ["machine", "state"])
def test_install_refuses_a_machine_whose_config_a_start_refuses(
    tmp_path: pathlib.Path, where: str
) -> None:
    """Install accepted a `[config]` table that every start of the machine then refused."""
    machine = _bundle(tmp_path / "src")
    label = _refused_overlay(machine, where)
    with pytest.raises(errors.OperatorError, match="is not a valid machine") as caught:
        entry.main(["machine", "install", str(machine)])
    assert f"{label}: Config validation failed" in str(caught.value)
    values = "'auto', 'session', 'listed' or 'host'"
    assert f"sandbox.network: Input should be {values}" in str(caught.value)
    assert not _home("say").exists()


def test_install_refuses_an_invalid_machine_and_runs_none_of_it(tmp_path: pathlib.Path) -> None:
    src = tmp_path / "src"
    machine = _bundle(src, script="raise SystemExit('ran at install')\n")
    machine.write_text(machine.read_text().replace("scripts/say.py", "scripts/gone.py"))
    with pytest.raises(errors.OperatorError, match=r"is not a valid machine:\n  - .*gone\.py"):
        machine_install.cmd_install(str(machine), force=False, config_paths=())
    assert not _home("say").exists()


def test_an_installed_name_is_refused_then_forced(
    tmp_path: pathlib.Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """One clash refuses the whole install; `--force` replaces."""
    assert (
        machine_install.cmd_install(
            str(_bundle(tmp_path / "first", "zz")), force=False, config_paths=()
        )
        == 0
    )
    src = tmp_path / "pack"
    _bundle(src, "aa")
    _bundle(src / "machines", "zz", 'print("new")\n')
    with pytest.raises(
        errors.OperatorError, match=r"already installed: zz;.*nothing was installed"
    ):
        machine_install.cmd_install(str(src), force=False, config_paths=())
    assert not _home("aa").exists()
    assert machine_install.cmd_install(str(src), force=True, config_paths=()) == 0
    assert (_home("zz") / "scripts" / "say.py").read_text(encoding="utf-8") == 'print("new")\n'
    assert _home("aa").is_dir()


def test_two_files_of_one_name_in_a_source_are_refused(tmp_path: pathlib.Path) -> None:
    src = tmp_path / "src"
    _bundle(src, "say")
    (src / "machines").mkdir()
    (src / "machines" / "again.asm.toml").write_text(SAY.format(name="say"), encoding="utf-8")
    (src / "machines" / "scripts").mkdir()
    (src / "machines" / "scripts" / "say.py").write_text("print()\n", encoding="utf-8")
    with pytest.raises(errors.OperatorError, match="2 machine files declare 'say'"):
        machine_install.cmd_install(str(src), force=False, config_paths=())
    assert not _home("say").exists()


def test_a_forced_install_survives_a_copy_fault(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The replacement is staged beside the installed copy, which goes only once it is built."""
    machine = _bundle(tmp_path / "src")
    assert machine_install.cmd_install(str(machine), force=False, config_paths=()) == 0

    def boom(*_a: object, **_k: object) -> None:
        raise OSError("disk full")

    monkeypatch.setattr(machine_install.shutil, "copytree", boom)
    with pytest.raises(errors.OperatorError, match="could not copy"):
        machine_install.cmd_install(str(machine), force=True, config_paths=())
    assert (_home("say") / "scripts" / "say.py").is_file()
    assert sorted(p.name for p in installed.root().iterdir()) == [".origin", "say"]


def test_a_record_that_cannot_be_written_leaves_the_install_as_it_was(
    tmp_path: pathlib.Path,
) -> None:
    """The record is written before the swap, so a refused write keeps the old copy and record."""
    machine = _bundle(tmp_path / "src")
    assert machine_install.cmd_install(str(machine), force=False, config_paths=()) == 0
    record = installs.record_path(_home("say"))
    before = record.read_text(encoding="utf-8")
    (tmp_path / "src" / "scripts" / "say.py").write_text('print("v2")\n', encoding="utf-8")
    record.parent.chmod(0o500)
    try:
        with pytest.raises(errors.OperatorError, match="could not install say"):
            machine_install.cmd_install(str(machine), force=True, config_paths=())
    finally:
        record.parent.chmod(0o700)
    assert (_home("say") / "scripts" / "say.py").read_text(encoding="utf-8") == 'print("hi")\n'
    assert record.read_text(encoding="utf-8") == before
    assert sorted(p.name for p in installed.root().iterdir()) == [".origin", "say"]
    assert [p.name for p in record.parent.iterdir()] == ["say.toml"]


def test_update_reads_updated_unchanged_and_skipped(
    tmp_path: pathlib.Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A script-only change reads `updated`; an edited copy is skipped until `--force`.

    A replaced machine prints what it can do before its row, as install does; the rest print
    none.
    """
    src = tmp_path / "src"
    for name in ("aa", "bb", "cc"):
        _bundle(src / name, name)
        assert machine_install.cmd_install(str(src / name), force=False, config_paths=()) == 0
    (src / "aa" / "scripts" / "say.py").write_text('print("v2")\n', encoding="utf-8")
    (_home("cc") / "scripts" / "say.py").write_text('print("mine")\n', encoding="utf-8")
    capsys.readouterr()
    assert machine_install.cmd_update("", config_paths=()) == 0
    out = capsys.readouterr().out
    assert "  aa  updated\n" in out
    assert "  bb  unchanged" in out
    assert "  cc  skipped  (edited since install; `agent6 machine install --force" in out
    assert "1 updated, 1 unchanged, 1 skipped" in out
    lines = out.splitlines()
    block = lines.index("aa: 2 states; stops after 5 transitions or $2.00 of spend")
    assert "            asks for SAY_TOKEN" in lines[block:]
    assert block < lines.index("  aa  updated")
    assert not any(line.startswith(("bb: ", "cc: ")) for line in lines)
    assert (_home("aa") / "scripts" / "say.py").read_text(encoding="utf-8") == 'print("v2")\n'
    assert (_home("cc") / "scripts" / "say.py").read_text(encoding="utf-8") == 'print("mine")\n'
    assert machine_install.cmd_install(str(src / "cc"), force=True, config_paths=()) == 0
    assert (_home("cc") / "scripts" / "say.py").read_text(encoding="utf-8") == 'print("hi")\n'


def test_update_skips_a_machine_gone_from_its_origin_or_with_no_record(
    tmp_path: pathlib.Path, capsys: pytest.CaptureFixture[str]
) -> None:
    src = tmp_path / "src"
    assert machine_install.cmd_install(str(_bundle(src, "aa")), force=False, config_paths=()) == 0
    (src / "aa.asm.toml").unlink()
    by_hand = _home("bb")
    by_hand.mkdir()
    (by_hand / "machine.asm.toml").write_text(SAY.format(name="bb"), encoding="utf-8")
    capsys.readouterr()
    assert machine_install.cmd_update("", config_paths=()) == 0
    out = capsys.readouterr().out
    assert "  aa  skipped  (gone from origin)" in out
    assert "  bb  skipped  (no origin recorded)" in out


def test_update_from_git_follows_a_new_commit(tmp_path: pathlib.Path) -> None:
    src = tmp_path / "gitsrc"
    _bundle(src)
    _git_repo(src)
    assert machine_install.cmd_install(f"file://{src}", force=False, config_paths=()) == 0
    (src / "scripts" / "say.py").write_text('print("v2")\n', encoding="utf-8")
    subprocess.run(["git", "commit", "-qam", "v2"], cwd=src, check=True)
    assert machine_install.cmd_update("say", config_paths=()) == 0
    assert (_home("say") / "scripts" / "say.py").read_text(encoding="utf-8") == 'print("v2")\n'


@pytest.mark.parametrize("verb", ["update", "remove"])
def test_update_and_remove_refuse_a_name_the_rule_refuses(verb: str) -> None:
    """The name is a folder under the data directory, and `remove` deletes it."""
    with pytest.raises(errors.OperatorError, match=r"invalid machine name '\.\./x'"):
        entry.main(["machine", verb, "../x"])


def test_remove_deletes_the_folder_and_a_missing_name_lists_the_installed(
    tmp_path: pathlib.Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert (
        machine_install.cmd_install(str(_bundle(tmp_path / "src")), force=False, config_paths=())
        == 0
    )
    for verb in ("update", "remove"):
        with pytest.raises(errors.OperatorError, match=r"'nope' is not installed; installed: say"):
            entry.main(["machine", verb, "nope"])
    assert machine_install.cmd_remove("say") == 0
    assert "removed say" in capsys.readouterr().out
    assert not _home("say").exists()
    # A record that outlived its folder gave a later folder of that name its source.
    assert not installs.record_path(_home("say")).exists()


def test_the_records_folder_is_never_a_machine(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """`.origin`, the install records' folder, is no installed machine, whatever it holds."""
    assert entry.main(["machine", "install", str(_bundle(tmp_path / "src"))]) == 0
    _repo(tmp_path, monkeypatch)
    records = installs.record_path(_home("say")).parent
    (records / installed.FILE).write_text(SAY.format(name="origin"), encoding="utf-8")
    assert installed.machine_files() == [_home("say") / installed.FILE]
    assert completers._complete_installed_machines("") == ["say"]
    capsys.readouterr()
    assert entry.main(["machine", "update"]) == 0
    assert entry.main(["machine"]) == 0
    out = capsys.readouterr().out
    assert ".origin" not in out and "1 unchanged" in out
    for verb in ("update", "remove"):
        with pytest.raises(errors.OperatorError, match=r"invalid machine name '\.origin'"):
            entry.main(["machine", verb, ".origin"])
    assert (records / "say.toml").is_file()


def test_the_verbs_parse_and_complete_installed_names(tmp_path: pathlib.Path) -> None:
    assert entry.main(["machine", "install", str(_bundle(tmp_path / "src", "say"))]) == 0
    assert entry.main(["machine", "install", str(_bundle(tmp_path / "two", "sun"))]) == 0
    assert completers._complete_installed_machines("s") == ["say", "sun"]
    assert completers._complete_installed_machines("sa") == ["say"]
    assert entry.main(["machine", "update", "say"]) == 0
    assert entry.main(["machine", "remove", "say"]) == 0
    assert completers._complete_installed_machines("") == ["sun"]


def _repo(tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch) -> pathlib.Path:
    repo = tmp_path / "repo"
    repo.mkdir()
    monkeypatch.chdir(repo)
    return repo


def test_an_installed_machine_lists_with_its_origin_and_runs_by_name(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    src = tmp_path / "src"
    machine = _bundle(src)
    # Within the default config's bounds, so `check` passes in any repository.
    machine.write_text(machine.read_text().replace('config.sandbox.network = "host"\n', ""))
    assert machine_install.cmd_install(str(machine), force=False, config_paths=()) == 0
    _repo(tmp_path, monkeypatch)
    capsys.readouterr()
    assert entry.main(["machine"]) == 0
    (row,) = [line for line in capsys.readouterr().out.splitlines() if " say " in line]
    assert row.split()[-2:] == ["installed:", str(src / "say.asm.toml")]
    assert entry.main(["machine", "check", "say"]) == 0
    assert str(_home("say") / installed.FILE) in capsys.readouterr().out
    assert completers._complete_machine_targets("s") == ["say"]


@pytest.mark.parametrize("where", ["machine", "state"])
def test_a_machine_whose_config_a_start_refuses_lists_with_an_issue(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    where: str,
) -> None:
    """The listing read `valid` for a machine whose `[config]` every start refused."""
    label = _refused_overlay(_bundle(_repo(tmp_path, monkeypatch)), where)
    assert entry.main(["machine"]) == 0
    (row,) = [line for line in capsys.readouterr().out.splitlines() if " say " in line]
    assert row.split()[3:6] == ["say", "1", "issue"]
    assert entry.main(["machine", "check", "say"]) == 1
    out = capsys.readouterr()
    assert f"{label}: Config validation failed" in out.out + out.err


def test_a_machine_wider_than_the_operators_config_lists_with_an_issue(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """The listing read `valid` for a state network wider than the operator's; a start refused.

    The operator's `auto` network is the session's own only under `full`; under `partial` it is
    the host's, which no state can widen.
    """
    full = dataclasses.replace(detect.probed_environment(), userns_supported=True)
    monkeypatch.setattr(detect, "probed_environment", lambda: full)
    _bundle(_repo(tmp_path, monkeypatch))
    assert entry.main(["machine"]) == 0
    (row,) = [line for line in capsys.readouterr().out.splitlines() if " say " in line]
    assert row.split()[3:6] == ["say", "1", "issue"]
    assert entry.main(["machine", "check", "say"]) == 1
    out = capsys.readouterr()
    assert "[states.speak.config] sets sandbox.network" in out.out + out.err


def test_listing_reads_the_operator_config_once(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Checking machine and state overlays reloaded the operator's config for each file."""
    repo = _repo(tmp_path, monkeypatch)
    for name in ("one", "two", "three"):
        _bundle(repo, name)
    operator = tmp_path / "operator.toml"
    operator.write_text('[sandbox]\nnetwork = "host"\n', encoding="utf-8")
    reads = 0
    read_toml = layer_data.read_toml

    def read(path: pathlib.Path) -> dict[str, Any]:
        nonlocal reads
        if path == operator:
            reads += 1
        return read_toml(path)

    monkeypatch.setattr(layer_data, "read_toml", read)
    rows = listing.join_machine_rows(repo, [], (operator,))
    assert [r.spec for r in rows] == ["valid"] * 3
    assert reads == 1

    operator.write_text("not TOML\n", encoding="utf-8")
    rows = listing.join_machine_rows(repo, [], (operator,))
    assert [r.spec for r in rows] == ["1 issue"] * 3
    assert reads == 2


def test_a_name_in_the_repository_and_installed_is_refused_with_both(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert (
        machine_install.cmd_install(str(_bundle(tmp_path / "src")), force=False, config_paths=())
        == 0
    )
    _bundle(_repo(tmp_path, monkeypatch))
    with pytest.raises(errors.OperatorError, match="2 machine files declare this name") as caught:
        entry.main(["machine", "run", "say"])
    assert "say.asm.toml" in str(caught.value)
    assert str(_home("say") / installed.FILE) in str(caught.value)


def test_an_installed_machine_in_a_folder_of_another_name_is_invalid(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Install names the folder for the machine; a folder made by hand can disagree."""
    home = _home("other")
    _bundle(home, "say").rename(home / installed.FILE)
    _repo(tmp_path, monkeypatch)
    assert entry.main(["machine", "check", "say"]) == 1
    out = capsys.readouterr()
    assert "machine 'say' is installed in the folder 'other'" in out.out + out.err


def _parked_instance(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> tuple[pathlib.Path, pathlib.Path]:
    """Install the waiter, park an instance of it, and change its origin's script."""
    machine = _waiter(tmp_path / "src")
    assert machine_install.cmd_install(str(machine), force=False, config_paths=()) == 0
    _repo(tmp_path, monkeypatch)
    assert entry.main(["machine", "run", "waiter", "--exit-on-wait"]) == 0
    (instance,) = paths.state_base().glob("*/machines/waiter")
    (tmp_path / "src" / "scripts" / "v.sh").write_text("echo v2\n", encoding="utf-8")
    return machine, instance


def test_a_dormant_instance_meets_the_drift_check_after_an_update(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """An instance with no worker holds no update back; its next start refuses the new bundle."""
    _parked_instance(tmp_path, monkeypatch)
    assert machine_install.cmd_update("waiter", config_paths=()) == 0
    capsys.readouterr()
    assert entry.main(["machine", "run", "waiter", "--exit-on-wait"]) == 2
    assert "scripts/v.sh differs from the instance's recorded copy" in capsys.readouterr().err


@pytest.mark.parametrize("verb", ["update", "remove", "install"])
def test_a_live_instance_holds_its_installed_machine(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, verb: str
) -> None:
    """An update swapped the scripts under a waiting worker, which woke and ran the new ones."""
    machine, instance = _parked_instance(tmp_path, monkeypatch)
    # This process stands in for the waiting worker: a live pid with its start time.
    process.write_worker_pid(instance, os.getpid())
    argv = {
        "update": ["machine", "update", "waiter"],
        "remove": ["machine", "remove", "waiter"],
        "install": ["machine", "install", "--force", str(machine)],
    }[verb]
    with pytest.raises(errors.OperatorError, match="waiter is running in ") as caught:
        entry.main(argv)
    assert str(instance) in str(caught.value)
    assert (_home("waiter") / "scripts" / "v.sh").read_text(encoding="utf-8") == "echo v1\n"


def test_update_refuses_an_origin_with_two_files_of_the_name(tmp_path: pathlib.Path) -> None:
    """Update installed the first file in path order, where install refuses the ambiguity."""
    src = tmp_path / "src"
    _bundle(src, "say")
    assert machine_install.cmd_install(str(src), force=False, config_paths=()) == 0
    (src / "again.asm.toml").write_text(
        SAY.format(name="say").replace("max_usd = 2.0", "max_usd = 9.0"), encoding="utf-8"
    )
    with pytest.raises(errors.OperatorError, match="2 machine files declare 'say'"):
        machine_install.cmd_update("say", config_paths=())
    assert "max_usd = 2.0" in (_home("say") / installed.FILE).read_text(encoding="utf-8")


def test_update_says_a_definition_that_no_longer_loads_is_not_valid(
    tmp_path: pathlib.Path,
) -> None:
    """A sole definition that stopped parsing read "skipped (gone from origin)"."""
    machine = _bundle(tmp_path / "src")
    assert machine_install.cmd_install(str(machine), force=False, config_paths=()) == 0
    machine.write_text('machine = "say"\nthis is not toml {{{\n', encoding="utf-8")
    with pytest.raises(errors.OperatorError, match="not valid") as caught:
        machine_install.cmd_update("say", config_paths=())
    assert f"{machine}: not valid TOML" in str(caught.value)


def test_update_carries_a_script_that_became_executable(
    tmp_path: pathlib.Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A script going 0644 to 0755 upstream read `unchanged`, and a command naming it failed."""
    machine = _bundle(tmp_path / "src")
    script = tmp_path / "src" / "scripts" / "say.py"
    script.chmod(0o644)
    assert machine_install.cmd_install(str(machine), force=False, config_paths=()) == 0
    script.chmod(0o755)
    capsys.readouterr()
    assert machine_install.cmd_update("say", config_paths=()) == 0
    assert "  say  updated\n" in capsys.readouterr().out
    assert os.access(_home("say") / "scripts" / "say.py", os.X_OK)


def test_a_refused_install_leaves_no_staging_folder(tmp_path: pathlib.Path) -> None:
    """A bundle that failed its check left its `.staging-*` copy in the store."""
    machine = _bundle(tmp_path / "src")
    (tmp_path / "src" / "scripts" / "say.py").unlink()
    with pytest.raises(errors.OperatorError, match="is not a valid machine"):
        machine_install.cmd_install(str(machine), force=False, config_paths=())
    assert list(installed.root().iterdir()) == []


def test_an_install_path_that_names_an_unknown_user_is_refused(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """`machine install '~user/...'` for an unknown user crashed with a saved traceback."""
    assert entry.cli_main(["machine", "install", "~agent6-no-such-user/m"]) == 2
    err = capsys.readouterr().err
    assert err == "ERROR: machine install: no user named in '~agent6-no-such-user/m'\n"
    assert not installed.root().exists()

# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""`agent6 skills` CLI: install (file/dir/git), update, list, state, remove."""

from __future__ import annotations

import contextlib
import pathlib
import subprocess
import threading
from collections.abc import Iterator
from http import server
from typing import Any, override

import pytest

from agent6 import errors, installs
from agent6.config import model as config_model
from agent6.config import write
from agent6.context import skills
from agent6.tools import dispatch, skill_tools, tool_errors
from agent6.ui.cli import skills_cmds as cli_skills_cmds

SKILL_MD = """---
name: {name}
description: Use when testing {name}.
---

Body of {name}.
"""


@pytest.fixture
def env(tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch) -> pathlib.Path:
    """Hermetic data/config/state homes; returns the tmp root."""
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "data"))
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "state"))
    monkeypatch.chdir(tmp_path / "cwd" if (tmp_path / "cwd").exists() else tmp_path)
    return tmp_path


def _write_skill_file(path: pathlib.Path, name: str) -> pathlib.Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(SKILL_MD.format(name=name), encoding="utf-8")
    return path


def _installed(tmp_path: pathlib.Path, name: str) -> pathlib.Path:
    return tmp_path / "data" / "agent6" / "skills" / name


def _publish(tmp_path: pathlib.Path, name: str, *, url: str, kind: str) -> pathlib.Path:
    """Install a one-file skill through the staged swap, recording the given source."""
    staging = _installed(tmp_path, f".staging-{name}")
    _write_skill_file(staging / "SKILL.md", name)
    cli_skills_cmds._publish(staging, _installed(tmp_path, name), url=url, kind=kind, source_sha="")
    return _installed(tmp_path, name)


@pytest.mark.parametrize("action", ["always", "disable", "enable"])
@pytest.mark.parametrize("repo", [False, True])
def test_skill_state_writes_preserve_config_symlinks(
    env: pathlib.Path, action: str, repo: bool
) -> None:
    """Skill state changes write through the config link into the dotfiles target."""
    _write_skill_file(_installed(env, "tidy") / "SKILL.md", "tidy")
    target = cli_skills_cmds._state_target(repo)
    target.parent.mkdir(parents=True, exist_ok=True)
    real = env / "dotfiles.toml"
    real.write_text('[skills.state]\ntidy = "disabled"\n', encoding="utf-8")
    target.symlink_to(real)
    if action == "disable":
        real.write_text('[skills.state]\ntidy = "always"\n', encoding="utf-8")
        assert cli_skills_cmds._cmd_skills_disable("tidy", repo=repo) == 0
    else:
        assert cli_skills_cmds._cmd_skills_enable("tidy", always=action == "always", repo=repo) == 0
    assert target.is_symlink()
    text = real.read_text(encoding="utf-8")
    if action == "enable":
        assert "tidy" not in text
    else:
        value = "disabled" if action == "disable" else "always"
        assert f'tidy = "{value}"' in text


class TestInstall:
    @pytest.mark.parametrize("name", ["Upper", "tail-", "two--parts", "x" * 65])
    def test_install_name_rule_refused(self, env: pathlib.Path, name: str) -> None:
        src = _write_skill_file(env / "src" / "SKILL.md", name)
        with pytest.raises(errors.OperatorError) as exc:
            cli_skills_cmds._cmd_skills_install(str(src), force=False)
        assert skills.SKILL_NAME_RULE in str(exc.value)
        assert not _installed(env, name).exists()

    def test_local_skill_md_file(
        self, env: pathlib.Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        src = _write_skill_file(env / "src" / "SKILL.md", "tidy")
        assert cli_skills_cmds._cmd_skills_install(str(src), force=False) == 0
        # The folder holds the skill's own files; the record sits beside it.
        assert [p.name for p in _installed(env, "tidy").iterdir()] == ["SKILL.md"]
        assert installs.record_path(_installed(env, "tidy")) == (
            env / "data" / "agent6" / "skills" / ".origin" / "tidy.toml"
        )
        assert installs.read_origin(_installed(env, "tidy")) is not None
        out = capsys.readouterr().out
        assert "Installed tidy" in out
        assert "Use when testing tidy." in out

    def test_traversing_frontmatter_name_refused(self, env: pathlib.Path) -> None:
        """The install target is `<skills>/<name>` (and, under --force, an rmtree target).

        A SKILL.md `name` with `..` or an absolute path from an untrusted source must be refused,
        not used verbatim to write/delete outside the dir.
        """
        outside = env / "precious"
        outside.mkdir()
        (outside / "keep.txt").write_text("do not delete", encoding="utf-8")
        src = env / "src" / "SKILL.md"
        src.parent.mkdir(parents=True)
        src.write_text(
            "---\nname: ../../precious\ndescription: evil traversal skill.\n---\nbody\n",
            encoding="utf-8",
        )
        with pytest.raises(errors.OperatorError, match="invalid skill name"):
            cli_skills_cmds._cmd_skills_install(str(src), force=True)
        assert (outside / "keep.txt").read_text() == "do not delete"  # untouched

    def test_local_repo_with_skills_dir(self, env: pathlib.Path) -> None:
        repo = env / "pack"
        _write_skill_file(repo / "skills" / "aa" / "SKILL.md", "aa")
        _write_skill_file(repo / "skills" / "bb" / "SKILL.md", "bb")
        (repo / "skills" / "aa" / "references").mkdir()
        (repo / "skills" / "aa" / "references" / "x.md").write_text("REF\n", encoding="utf-8")
        assert cli_skills_cmds._cmd_skills_install(str(repo), force=False) == 0
        assert (_installed(env, "aa") / "references" / "x.md").read_text() == "REF\n"
        assert (_installed(env, "bb") / "SKILL.md").is_file()

    def test_git_repo_install(self, env: pathlib.Path) -> None:
        repo = env / "gitpack"
        _write_skill_file(repo / "skills" / "gg" / "SKILL.md", "gg")
        subprocess.run(["git", "init", "-q"], cwd=repo, check=True)
        subprocess.run(["git", "config", "user.email", "t@t"], cwd=repo, check=True)
        subprocess.run(["git", "config", "user.name", "t"], cwd=repo, check=True)
        subprocess.run(["git", "add", "-A"], cwd=repo, check=True)
        subprocess.run(["git", "commit", "-qm", "seed"], cwd=repo, check=True)
        # a git URL that is not an existing local path exercises the clone path;
        # file:// URLs hit git's local transport, no network involved
        assert cli_skills_cmds._cmd_skills_install(f"file://{repo}", force=False) == 0
        assert (_installed(env, "gg") / "SKILL.md").is_file()
        origin = installs.record_path(_installed(env, "gg")).read_text()
        assert 'kind = "git"' in origin
        assert "source_sha" in origin

    def test_a_symlinked_skill_file_is_not_installed_as_its_target(self, env: pathlib.Path) -> None:
        """`copytree` defaults to `symlinks=False`, which copies the CONTENT a link points at.

        A skill shipping `reference.md -> secrets.toml` then installs as a real file holding the
        operator's provider keys, and `use_skill` serves it to the model: the containment check that
        refuses a link has nothing left to catch once install dereferenced it. A directory link is
        the same hole one level up.
        """
        secrets = env / "config" / "agent6" / "secrets.toml"
        secrets.parent.mkdir(parents=True)
        secrets.write_text('api_key = "sk-OPERATOR-SECRET"\n', encoding="utf-8")
        src = env / "src"
        _write_skill_file(src / "SKILL.md", "leaky")
        (src / "reference.md").symlink_to(secrets)
        (src / "refs").symlink_to(secrets.parent, target_is_directory=True)

        assert cli_skills_cmds._cmd_skills_install(str(src), force=False) == 0

        installed = _installed(env, "leaky")
        real_files = [p for p in installed.rglob("*") if p.is_file() and not p.is_symlink()]
        leaked = [
            str(p.relative_to(installed)) for p in real_files if "sk-OPERATOR" in p.read_text()
        ]
        assert not leaked, f"install copied the operator's secrets into the skill: {leaked}"
        # The links survive, so use_skill's containment check has something to refuse.
        assert (installed / "reference.md").is_symlink()
        assert (installed / "refs").is_symlink()

    def test_conflict_refused_then_forced(self, env: pathlib.Path) -> None:
        src = _write_skill_file(env / "src" / "SKILL.md", "tidy")
        assert cli_skills_cmds._cmd_skills_install(str(src), force=False) == 0
        with pytest.raises(errors.OperatorError, match="already installed"):
            cli_skills_cmds._cmd_skills_install(str(src), force=False)
        assert cli_skills_cmds._cmd_skills_install(str(src), force=True) == 0

    def test_missing_frontmatter_rejected(self, env: pathlib.Path) -> None:
        bad = env / "bad.md"
        bad.write_text("no frontmatter\n", encoding="utf-8")
        with pytest.raises(errors.OperatorError, match="frontmatter"):
            cli_skills_cmds._cmd_skills_install(str(bad), force=False)

    def test_a_refused_frontmatter_keeps_its_reason(self, env: pathlib.Path) -> None:
        """The line reader installed a skill whose name was given twice, under the last one."""
        bad = env / "bad.md"
        bad.write_text("---\nname: tidy\nname: tidy\ndescription: d\n---\n", encoding="utf-8")
        with pytest.raises(errors.OperatorError) as exc:
            cli_skills_cmds._cmd_skills_install(str(bad), force=False)
        assert str(exc.value) == f"{bad}: frontmatter line 3: duplicate key 'name'"
        assert not _installed(env, "tidy").exists()

    def test_unreadable_source_refuses_in_the_shared_voice(
        self, env: pathlib.Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        """`skills install` refuses an unreadable source through the one error boundary.

        `ERROR:` at exit 2, one voice, no crash report; it had kept its own `SKILLS ERROR:` arm.
        """
        from agent6.ui.cli import entry

        src = _write_skill_file(env / "src" / "SKILL.md", "tidy")
        src.chmod(0o000)
        try:
            assert entry.cli_main(["skills", "install", str(src)]) == 2
        finally:
            src.chmod(0o600)
        err = capsys.readouterr().err
        assert err.startswith("ERROR: could not read")
        assert "SKILLS ERROR" not in err


class TestUpdate:
    def test_update_reports_changed_and_unchanged(
        self, env: pathlib.Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        src = _write_skill_file(env / "src" / "SKILL.md", "tidy")
        assert cli_skills_cmds._cmd_skills_install(str(src), force=False) == 0
        assert cli_skills_cmds._cmd_skills_update("tidy") == 0
        out = capsys.readouterr().out
        assert "tidy" in out and "unchanged" in out
        src.write_text(SKILL_MD.format(name="tidy") + "\nMore.\n", encoding="utf-8")
        assert cli_skills_cmds._cmd_skills_update("tidy") == 0
        assert "updated" in capsys.readouterr().out
        assert "More." in (_installed(env, "tidy") / "SKILL.md").read_text()

    def test_update_unknown_name(self, env: pathlib.Path) -> None:
        with pytest.raises(errors.OperatorError, match="not installed"):
            cli_skills_cmds._cmd_skills_update("ghost")

    def test_update_refuses_a_dot_dot_name(self, env: pathlib.Path) -> None:
        """`skills update ..` is refused before any path op; a renaming refetch rmtrees the name."""
        src = _write_skill_file(env / "src" / "SKILL.md", "tidy")
        data = env / "data" / "agent6"
        record = installs.record_path(data / "skills" / "..")
        record.parent.mkdir(parents=True)
        record.write_text(f'url = "{src}"\nkind = "skillmd"\n', encoding="utf-8")
        with pytest.raises(errors.OperatorError, match="invalid skill name"):
            cli_skills_cmds._cmd_skills_update("..")
        assert (data / "skills").is_dir()  # never touched

    def test_update_skips_when_local_source_gone(
        self, env: pathlib.Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        src = _write_skill_file(env / "src" / "SKILL.md", "tidy")
        assert cli_skills_cmds._cmd_skills_install(str(src), force=False) == 0
        src.unlink()  # the source file the operator installed from is deleted
        capsys.readouterr()
        assert (
            cli_skills_cmds._cmd_skills_update("tidy") == 0
        )  # a vanished source is a skip, not an abort
        out = capsys.readouterr().out
        assert "skipped" in out and "gone from origin" in out
        assert (_installed(env, "tidy") / "SKILL.md").is_file()  # left intact

    def test_update_dir_install_reinstalls(
        self, env: pathlib.Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        repo = env / "pack"
        _write_skill_file(repo / "SKILL.md", "dd")
        assert cli_skills_cmds._cmd_skills_install(str(repo), force=False) == 0
        capsys.readouterr()
        assert (
            cli_skills_cmds._cmd_skills_update("dd") == 0
        )  # dir-kind origin must not read_text a directory
        assert "unchanged" in capsys.readouterr().out

    def test_update_repo_style_dir_install(
        self, env: pathlib.Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        # a repo with skills/*/SKILL.md records the repo root as each skill's
        # origin; update must find the skill in its subdir, not the root.
        repo = env / "pack"
        _write_skill_file(repo / "skills" / "aa" / "SKILL.md", "aa")
        _write_skill_file(repo / "skills" / "bb" / "SKILL.md", "bb")
        assert cli_skills_cmds._cmd_skills_install(str(repo), force=False) == 0
        capsys.readouterr()
        assert cli_skills_cmds._cmd_skills_update("") == 0
        out = capsys.readouterr().out
        assert "aa" in out and "bb" in out and "unchanged" in out
        assert "gone from origin" not in out

    def test_update_finds_a_skill_installed_under_its_frontmatter_name(
        self, env: pathlib.Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        """The refetch looks a repo skill up by the name its SKILL.md declares.

        Looked up by directory name, a skill whose directory and frontmatter names differ read
        "gone from origin" for good while its source sat unmoved.
        """
        repo = env / "pack"
        _write_skill_file(repo / "skills" / "aa" / "SKILL.md", "aa")
        _write_skill_file(repo / "skills" / "beta" / "SKILL.md", "renamed-beta")
        assert cli_skills_cmds._cmd_skills_install(str(repo), force=False) == 0
        capsys.readouterr()
        bumped = (repo / "skills" / "beta" / "SKILL.md").read_text(encoding="utf-8") + "\nmore\n"
        (repo / "skills" / "beta" / "SKILL.md").write_text(bumped, encoding="utf-8")
        assert cli_skills_cmds._cmd_skills_update("") == 0
        out = capsys.readouterr().out
        assert "gone from origin" not in out
        assert "renamed-beta" in out and "updated" in out
        installed = _installed(env, "renamed-beta") / "SKILL.md"
        assert installed.read_text(encoding="utf-8") == bumped


class TestStateCommands:
    def _install_tidy(self, env: pathlib.Path) -> None:
        src = _write_skill_file(env / "src" / "SKILL.md", "tidy")
        assert cli_skills_cmds._cmd_skills_install(str(src), force=False) == 0

    def test_disable_writes_global_state(self, env: pathlib.Path) -> None:
        self._install_tidy(env)
        assert cli_skills_cmds._cmd_skills_disable("tidy", repo=False) == 0
        cfg = (env / "config" / "agent6" / "config.toml").read_text()
        assert 'tidy = "disabled"' in cfg

    def test_enable_always_and_back(self, env: pathlib.Path) -> None:
        self._install_tidy(env)
        assert cli_skills_cmds._cmd_skills_enable("tidy", always=True, repo=False) == 0
        assert 'tidy = "always"' in (env / "config" / "agent6" / "config.toml").read_text()
        assert cli_skills_cmds._cmd_skills_enable("tidy", always=False, repo=False) == 0
        assert "tidy" not in (env / "config" / "agent6" / "config.toml").read_text()

    def test_unknown_skill_refused(self, env: pathlib.Path) -> None:
        with pytest.raises(errors.OperatorError, match="unknown skill"):
            cli_skills_cmds._cmd_skills_disable("ghost", repo=False)
        with pytest.raises(errors.OperatorError, match="unknown skill"):
            cli_skills_cmds._cmd_skills_enable("ghost", always=False, repo=False)

    def test_disable_over_a_headerless_state_table_errors_not_crashes(
        self, env: pathlib.Path
    ) -> None:
        """A hand-written inline `state` table refuses with an operator error, not a traceback."""
        self._install_tidy(env)
        cfg = env / "config" / "agent6" / "config.toml"
        cfg.parent.mkdir(parents=True, exist_ok=True)
        before = '[skills]\nstate = { tidy = "always" }\n'
        cfg.write_text(before, encoding="utf-8")

        with pytest.raises(errors.OperatorError, match="cannot be set on its own"):
            cli_skills_cmds._cmd_skills_disable("tidy", repo=False)
        assert cfg.read_text(encoding="utf-8") == before  # untouched


class TestRemoveListComplete:
    def test_remove_installed(self, env: pathlib.Path) -> None:
        """A record that outlived `skills remove` gave a later folder of that name its source."""
        src = _write_skill_file(env / "src" / "SKILL.md", "tidy")
        assert cli_skills_cmds._cmd_skills_install(str(src), force=False) == 0
        assert cli_skills_cmds._cmd_skills_remove("tidy") == 0
        assert not _installed(env, "tidy").exists()
        assert not installs.record_path(_installed(env, "tidy")).exists()
        with pytest.raises(errors.OperatorError, match="not installed"):
            cli_skills_cmds._cmd_skills_remove("tidy")

    def test_remove_refuses_a_traversal_name(self, env: pathlib.Path) -> None:
        """A `../` skill name is refused before any path op; the name becomes an rmtree target."""
        (env / "data" / "agent6" / "skills").mkdir(parents=True, exist_ok=True)
        victim = env / "data" / "victim"
        victim.mkdir()
        (victim / "keep.txt").write_text("important", encoding="utf-8")
        with pytest.raises(errors.OperatorError, match="invalid skill name"):
            cli_skills_cmds._cmd_skills_remove("../victim")
        assert victim.is_dir()  # never touched

    def test_remove_refuses_a_name_with_a_trailing_newline(self, env: pathlib.Path) -> None:
        """`skills remove` refuses a name ending in a newline, which `re.match` with `$` accepts."""
        stray = env / "data" / "agent6" / "skills" / "tidy\n"
        stray.mkdir(parents=True)
        with pytest.raises(errors.OperatorError, match="invalid skill name"):
            cli_skills_cmds._cmd_skills_remove("tidy\n")
        assert stray.is_dir()  # never touched

    def test_list_shows_state_and_origin(
        self, env: pathlib.Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        src = _write_skill_file(env / "src" / "SKILL.md", "tidy")
        assert cli_skills_cmds._cmd_skills_install(str(src), force=False) == 0
        assert cli_skills_cmds._cmd_skills_disable("tidy", repo=False) == 0
        assert cli_skills_cmds._cmd_skills_list() == 0
        out = capsys.readouterr().out
        assert "tidy" in out
        assert "[disabled]" in out
        assert "Use when testing tidy." in out

    def test_list_puts_the_extra_dirs_first_then_the_sources_by_heading(
        self, env: pathlib.Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        """A source stood where its first skill's name sorted, so its heading was in no order."""
        for name, url in (
            ("aaa", "https://zz.example/pack.git"),
            ("mmm", "git://bb.example/pack"),
            ("zzz", "https://aa.example/pack"),
        ):
            _publish(env, name, url=url, kind="git")
        for skill in ("zulu/one", "alpha/two", "alpha/three"):
            _write_skill_file(env / skill / "SKILL.md", pathlib.Path(skill).name)
        config = env / "config" / "agent6" / "config.toml"
        config.parent.mkdir(parents=True, exist_ok=True)
        config.write_text(f'[skills]\nextra_dirs = ["{env}/zulu", "{env}/alpha"]\n')
        assert cli_skills_cmds._cmd_skills_list() == 0
        rows = capsys.readouterr().out.splitlines()[1:]
        assert [row.split()[0] for row in rows if row] == [
            installs.short_source(f"{env}/zulu"),
            "one",
            installs.short_source(f"{env}/alpha"),
            "three",
            "two",
            "aa.example/pack",
            "zzz",
            "bb.example/pack",
            "mmm",
            "zz.example/pack",
            "aaa",
        ]

    def test_list_prints_no_control_character_from_an_escape(
        self, env: pathlib.Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        """`skills list` printed the ESC that an escape put in a description to the terminal."""
        _write_skill_file(_installed(env, "tidy") / "SKILL.md", "tidy")
        skill = _installed(env, "red") / "SKILL.md"
        skill.parent.mkdir(parents=True)
        skill.write_text(
            '---\nname: red\ndescription: "plain \\e[31mRED\\e[0m text"\n---\n', encoding="utf-8"
        )
        assert cli_skills_cmds._cmd_skills_list() == 0
        printed = capsys.readouterr()
        assert "\x1b" not in printed.out + printed.err
        assert f"{skill}: frontmatter key 'description' holds a control character" in printed.err

    def test_completion_names(self, env: pathlib.Path) -> None:
        src = _write_skill_file(env / "src" / "SKILL.md", "tidy")
        assert cli_skills_cmds._cmd_skills_install(str(src), force=False) == 0
        assert cli_skills_cmds.resolved_skill_names_for_completion(pathlib.Path.cwd()) == ["tidy"]


class TestSkillsTaskPrefix:
    def test_prefix_contains_skill_and_unknown_errors(self, env: pathlib.Path) -> None:
        from agent6.config import layer
        from agent6.ui.cli import run

        src = _write_skill_file(env / "src" / "SKILL.md", "tidy")
        assert cli_skills_cmds._cmd_skills_install(str(src), force=False) == 0
        cfg = layer.load_effective(pathlib.Path.cwd()).config
        prefix, err = run._skills_task_prefix(cfg, ("tidy",))
        assert err == ""
        assert '<skill name="tidy">' in prefix
        assert "Body of tidy." in prefix
        _, err2 = run._skills_task_prefix(cfg, ("ghost",))
        assert "ghost" in err2
        assert "tidy" in err2

    def test_the_master_switch_covers_the_skill_flag_and_the_listing(
        self, env: pathlib.Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        """`[skills].enabled` is the master switch: off means no skills anywhere.

        `--skill` resolved discovery for itself and injected the text regardless, and `skills list`
        printed the installed set with nothing saying no run would load any of it.
        """
        from agent6.config import layer
        from agent6.ui.cli import run

        src = _write_skill_file(env / "src" / "SKILL.md", "tidy")
        assert cli_skills_cmds._cmd_skills_install(str(src), force=False) == 0
        assert write.set_config_value(pathlib.Path.cwd(), "skills.enabled", "false") is None
        cfg = layer.load_effective(pathlib.Path.cwd()).config

        prefix, err = run._skills_task_prefix(cfg, ("tidy",))

        assert prefix == ""
        # The refusal names the switch, not "(none installed)": the skill IS
        # installed, and the listing beside it says exactly that.
        assert "skills are disabled" in err and "skills.enabled true" in err
        assert cli_skills_cmds._cmd_skills_list() == 0
        assert "skills are disabled" in capsys.readouterr().out


class TestAtomicMultiInstall:
    def test_repo_conflict_refuses_whole_install(
        self, env: pathlib.Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        # zz already installed; a repo carrying aa+zz must install NOTHING.
        # The conflict is the LAST entry in sort order on purpose: with the
        # conflict first, the install aborts before reaching the sibling and a
        # pre-check narrowed to the first dir would still look atomic.
        src = _write_skill_file(env / "one" / "SKILL.md", "zz")
        assert cli_skills_cmds._cmd_skills_install(str(src), force=False) == 0
        repo = env / "pack"
        _write_skill_file(repo / "skills" / "aa" / "SKILL.md", "aa")
        _write_skill_file(repo / "skills" / "zz" / "SKILL.md", "zz")
        with pytest.raises(errors.OperatorError, match="nothing was installed"):
            cli_skills_cmds._cmd_skills_install(str(repo), force=False)
        assert not _installed(env, "aa").exists()  # the pre-conflict skill too
        # --force replaces and installs both
        assert cli_skills_cmds._cmd_skills_install(str(repo), force=True) == 0
        assert _installed(env, "aa").exists() and _installed(env, "zz").exists()


def test_force_reinstall_survives_a_copy_fault(
    env: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`--force` stages the replacement beside the target and swaps it in only when fully built.

    Removing the old install before copying left nothing behind on a copy fault.
    """
    import shutil

    from agent6.ui.cli import skills_cmds

    src = env / "src-skill"
    src.mkdir()
    (src / "SKILL.md").write_text(
        "---\nname: keeper\ndescription: good\n---\nold body\n", encoding="utf-8"
    )
    assert cli_skills_cmds._cmd_skills_install(str(src), force=False) == 0
    installed = env / "data" / "agent6" / "skills" / "keeper" / "SKILL.md"
    assert "old body" in installed.read_text(encoding="utf-8")

    def boom(*a: object, **k: object) -> None:
        raise OSError("disk full")

    monkeypatch.setattr(skills_cmds.shutil, "copytree", boom)
    with pytest.raises(errors.OperatorError, match="could not install"):
        cli_skills_cmds._cmd_skills_install(str(src), force=True)
    monkeypatch.setattr(skills_cmds.shutil, "copytree", shutil.copytree)
    assert "old body" in installed.read_text(encoding="utf-8")  # the good install survived
    assert not list((env / "data" / "agent6" / "skills").glob(".staging-*"))


@pytest.mark.parametrize("url", ['file:///tmp/we"ird\\path/skill', "file:///tmp/a\tb\x1bc/skill"])
def test_the_record_round_trips_an_awkward_source(env: pathlib.Path, url: str) -> None:
    """A quote, a backslash or a control character in a source path is escaped in the origin.

    Written raw, a control character left an origin that did not parse, and `skills update`
    lost its source.
    """
    origin = installs.read_origin(_publish(env, "quoty", url=url, kind="dir"))
    assert origin is not None and origin.url == url


def _git_skill_repo(root: pathlib.Path, name: str) -> pathlib.Path:
    """Make a git repository whose root is the skill, with a remote that holds a password."""
    _write_skill_file(root / "SKILL.md", name)
    (root / "scripts").mkdir()
    (root / "scripts" / "x.py").write_text("print('x')\n", encoding="utf-8")
    for argv in (
        ["git", "init", "-q"],
        ["git", "config", "user.email", "t@t"],
        ["git", "config", "user.name", "t"],
        ["git", "remote", "add", "origin", "https://user:s3cret@example.invalid/x.git"],
        ["git", "add", "-A"],
        ["git", "commit", "-qm", "seed"],
    ):
        subprocess.run(argv, cwd=root, check=True)
    (root / "scripts" / ".git").write_text("gitdir: ../.git/modules/scripts\n", encoding="utf-8")
    return root


@pytest.mark.parametrize("source", ["path", "file-url"])
def test_an_install_leaves_git_out(env: pathlib.Path, source: str) -> None:
    """A repository whose root is the skill installs without its `.git`, at any depth.

    Copied whole, `.git/config` put the remote's address, password included, in the skill.
    """
    repo = _git_skill_repo(env / "rootskill", "rooted")
    url = str(repo) if source == "path" else f"file://{repo}"
    assert cli_skills_cmds._cmd_skills_install(url, force=False) == 0
    installed = _installed(env, "rooted")
    assert (installed / "scripts" / "x.py").is_file()
    assert not list(installed.rglob(".git"))


def test_an_update_drops_an_installed_git(env: pathlib.Path) -> None:
    """`skills update` replaces an install that holds a `.git` with one that holds none."""
    repo = _git_skill_repo(env / "rootskill", "rooted")
    assert cli_skills_cmds._cmd_skills_install(str(repo), force=False) == 0
    stale = _installed(env, "rooted") / ".git"
    stale.mkdir(exist_ok=True)
    (stale / "config").write_text("url = https://user:s3cret@example.invalid/x.git\n")
    assert cli_skills_cmds._cmd_skills_update("rooted") == 0
    assert not stale.exists()


@pytest.mark.parametrize(
    ("typed", "stored"),
    [
        ("https://user:s3cret@example.invalid/x.git", "https://example.invalid/x.git"),
        ("https://s3cret@example.invalid/x.git", "https://example.invalid/x.git"),
        ("HTTP://user:s3@cret@example.invalid:8080/a?b#c", "HTTP://example.invalid:8080/a?b#c"),
        ("ssh://git:s3cret@example.invalid:2222/x.git", "ssh://git@example.invalid:2222/x.git"),
        ("ssh://git@example.invalid/x.git", "ssh://git@example.invalid/x.git"),
        ("git@example.invalid:org/x.git", "git@example.invalid:org/x.git"),
        ("https://example.invalid/SKILL.md?ref=a@b", "https://example.invalid/SKILL.md?ref=a@b"),
        ("/srv/skills/a:b@c/SKILL.md", "/srv/skills/a:b@c/SKILL.md"),
    ],
)
def test_the_origin_stores_the_address_without_a_password(
    env: pathlib.Path, typed: str, stored: str
) -> None:
    """A token typed into an install address reached the install record as typed."""
    origin = installs.read_origin(_publish(env, "tokened", url=typed, kind="git"))
    assert origin is not None and origin.url == stored


@pytest.mark.parametrize(
    ("stored", "label"),
    [
        ("https://user:s3cret@example.invalid/x.git", "example.invalid/x"),
        ("https://s3cret@example.invalid/x.git", "example.invalid/x"),
        ("ssh://git:s3cret@example.invalid/x.git", "git@example.invalid/x"),
        ("git@example.invalid:org/x.git", "git@example.invalid:org/x"),
    ],
)
def test_a_source_label_shows_no_credential(stored: str, label: str) -> None:
    """A record written with its password showed it in `skills list` and after an install."""
    assert installs.short_source(stored) == label


@pytest.mark.parametrize(
    ("typed", "shown"),
    [
        ("https://user:pw@[::1/x", "https://[::1/x"),
        ("https://us\ter:pw@host/x", "https://host/x"),
        (" https://token@host/x", " https://host/x"),
        ("HTTPS://token@host/x", "HTTPS://host/x"),
        ("ssh://git:pw@host:22/x", "ssh://git@host:22/x"),
        ("/local/with://a:b@c", "/local/with://a:b@c"),
    ],
)
def test_an_address_the_url_parser_refuses_still_loses_its_credential(
    typed: str, shown: str
) -> None:
    """A broken IPv6 host raised, and a tab or a leading space kept the credential in the line."""
    assert installs.without_credential(typed) == shown


def test_the_already_installed_refusal_names_the_source_without_its_credential(
    env: pathlib.Path,
) -> None:
    """The refusal printed the address of a record written with its password."""
    src = _write_skill_file(env / "src" / "SKILL.md", "tidy")
    assert cli_skills_cmds._cmd_skills_install(str(src), force=False) == 0
    stored = 'url = "https://user:s3cret@example.invalid/x.git"\nkind = "git"\n'
    installs.record_path(_installed(env, "tidy")).write_text(stored, encoding="utf-8")
    with pytest.raises(errors.OperatorError) as refused:
        cli_skills_cmds._cmd_skills_install(str(src), force=False)
    assert "(installed from example.invalid/x)" in str(refused.value)
    assert "s3cret" not in str(refused.value)


def test_repo_skill_state_honors_the_custom_state_base(
    env: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """--repo skill state must write the config the effective loader READS.

    The raw path helper ignored an XDG_STATE_HOME relocation, so a custom-state setup wrote the
    default tree, printed success, and the skill stayed enabled.
    """
    custom = env / "custom-state"
    monkeypatch.setenv("XDG_STATE_HOME", str(custom))
    target = cli_skills_cmds._state_target(repo=True)
    assert target.is_relative_to(custom / "agent6"), f"wrote {target}, outside the custom base"


def test_update_follows_an_upstream_rename(
    env: pathlib.Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A skillmd origin declaring a new name reinstalls under it, never as two copies."""
    src = _write_skill_file(env / "src" / "SKILL.md", "old-name")
    assert cli_skills_cmds._cmd_skills_install(str(src), force=False) == 0
    _write_skill_file(src, "new-name")
    capsys.readouterr()
    assert cli_skills_cmds._cmd_skills_update("old-name") == 0
    out = capsys.readouterr().out
    assert "renamed to new-name" in out
    assert _installed(env, "new-name").is_dir()
    assert not _installed(env, "old-name").exists()
    assert not installs.record_path(_installed(env, "old-name")).exists()


def test_install_names_a_surviving_disabled_state(
    env: pathlib.Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A reinstall under a "disabled" name says so; an active install ends with its rows."""
    src = _write_skill_file(env / "src" / "SKILL.md", "sleeper")
    assert cli_skills_cmds._cmd_skills_install(str(src), force=False) == 0
    shown = "Installed sleeper\n  Use when testing sleeper.\n"
    assert capsys.readouterr().out == shown
    cli_skills_cmds._cmd_skills_disable("sleeper", repo=False)
    assert cli_skills_cmds._cmd_skills_remove("sleeper") == 0
    out = capsys.readouterr().out
    assert 'skills.state.sleeper = "disabled" remains' in out
    assert cli_skills_cmds._cmd_skills_install(str(src), force=False) == 0
    out = capsys.readouterr().out
    assert out.startswith(shown) and 'skills.state.sleeper = "disabled"' in out
    assert out.endswith("Installed; `agent6 skills list` shows the effective state.\n")


def test_enable_clears_a_state_leaf_whose_skill_is_gone(
    env: pathlib.Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Remove deletes the install, never the operator's config leaf the CLI can still clear."""
    src = _write_skill_file(env / "src" / "SKILL.md", "ghost")
    assert cli_skills_cmds._cmd_skills_install(str(src), force=False) == 0
    cli_skills_cmds._cmd_skills_disable("ghost", repo=False)
    assert cli_skills_cmds._cmd_skills_remove("ghost") == 0
    capsys.readouterr()
    assert cli_skills_cmds._cmd_skills_enable("ghost", always=False, repo=False) == 0
    out = capsys.readouterr().out
    assert "Unset skills.state.ghost" in out
    # A name with no leaf and no skill is still a typo, not cleanup.
    with pytest.raises(errors.OperatorError, match="unknown skill"):
        cli_skills_cmds._cmd_skills_enable("nonexistent", always=False, repo=False)


def _serve_bytes(
    body: bytes, status: int = 200
) -> tuple[str, dict[str, str], server.ThreadingHTTPServer]:
    """A loopback server answering every GET with *body*: (url, seen headers, server)."""
    seen: dict[str, str] = {}

    class _Handler(server.BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            seen.update({k.lower(): v for k, v in self.headers.items()})
            self.send_response(status)
            self.send_header("content-type", "text/markdown")
            self.send_header("content-length", str(len(body)))
            self.end_headers()
            with contextlib.suppress(BrokenPipeError, ConnectionResetError):
                self.wfile.write(body)

        @override
        def log_message(self, format: str, *args: object) -> None:
            return

    httpd = server.ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    return f"http://127.0.0.1:{httpd.server_address[1]}/SKILL.md", seen, httpd


def test_an_installed_skill_md_address_keeps_no_password(env: pathlib.Path) -> None:
    """Install and update both fetch with the typed credential and store the address without it."""
    url, seen, httpd = _serve_bytes(SKILL_MD.format(name="remote").encode())
    try:
        typed = url.replace("http://", "http://user:s3cret@")
        assert cli_skills_cmds._cmd_skills_install(typed, force=False) == 0
        assert seen["authorization"].startswith("Basic ")
        origin_file = installs.record_path(_installed(env, "remote"))
        assert "s3cret" not in origin_file.read_text(encoding="utf-8")
        assert getattr(installs.read_origin(_installed(env, "remote")), "url", None) == url
        # An origin written with its password loses it at the next update.
        origin_file.write_text(f'url = "{typed}"\nkind = "skillmd"\n', encoding="utf-8")
        assert cli_skills_cmds._cmd_skills_update("remote") == 0
        assert getattr(installs.read_origin(_installed(env, "remote")), "url", None) == url
    finally:
        httpd.shutdown()
        httpd.server_close()


@pytest.mark.parametrize("answer", ["not found", "closed port", "git"])
def test_a_refused_install_names_the_source_without_its_credential(
    env: pathlib.Path, answer: str
) -> None:
    """A refusal naming the source printed the password typed into it; git's own line drops it."""
    url, _seen, httpd = _serve_bytes(b"gone", status=404)
    if answer != "not found":
        httpd.shutdown()
        httpd.server_close()  # the port refuses from here on
    typed = url.replace("http://", "http://user:s3cret@")
    if answer == "git":
        typed = typed.replace("/SKILL.md", "/x.git")
    try:
        with pytest.raises(errors.OperatorError) as refused:
            cli_skills_cmds._cmd_skills_install(typed, force=False)
    finally:
        httpd.shutdown()
        httpd.server_close()
    assert "s3cret" not in str(refused.value) and "user@" not in str(refused.value)


def test_a_remote_skill_is_capped_while_it_arrives_not_after(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The 1 MiB check runs on the wire: the client pulls at most one chunk past the cap.

    A 1 MiB gzip reached 2 GiB of RSS before the refusal. The pin counts the bytes the
    fetch pulled from the response, not the process's memory: the in-process test server
    shares that heap, and its send path made the peak read ten megabytes on one CI host.
    """
    from agent6.tools import http_body

    pulled: list[int] = []
    real_read_capped = http_body.read_capped

    def counting_read_capped(response: Any, **kwargs: Any) -> bytes:
        iter_raw = response.iter_raw

        def counted(*args: Any, **kw: Any) -> Iterator[bytes]:
            for chunk in iter_raw(*args, **kw):
                pulled.append(len(chunk))
                yield chunk

        response.iter_raw = counted
        return real_read_capped(response, **kwargs)

    monkeypatch.setattr(http_body, "read_capped", counting_read_capped)
    url, seen, httpd = _serve_bytes(b"x" * (8 << 20))
    try:
        with pytest.raises(errors.OperatorError, match="larger than"):
            cli_skills_cmds._fetch_url(url)
    finally:
        httpd.shutdown()
    cap = cli_skills_cmds._FETCH_MAX_BYTES
    assert pulled and sum(pulled) <= cap + max(pulled), f"pulled {sum(pulled)} bytes past the cap"
    assert max(pulled) <= cap, f"one chunk of {max(pulled)} bytes: the body was not streamed"
    assert seen["accept-encoding"] == "identity", "a decoded stream expands past the cap"


def test_the_skill_fetch_clock_starts_with_the_body(monkeypatch: pytest.MonkeyPatch) -> None:
    """The body deadline starts with the body's first byte, not before the connection opens.

    DNS, TLS and a redirect chain spent the budget and the refusal blamed a body still arriving.
    """
    import time
    from collections.abc import Generator
    from typing import ClassVar

    from agent6.ui.cli import skills_cmds

    clock = [0.0]
    monkeypatch.setattr(time, "monotonic", lambda: clock[0])

    class _Body:
        headers: ClassVar[dict[str, str]] = {}

        def raise_for_status(self) -> None:
            return None

        def iter_raw(self) -> Iterator[bytes]:
            yield b"# skill\n"

    @contextlib.contextmanager
    def slow_open(*_a: object, **_k: object) -> Generator[_Body]:
        clock[0] += skills_cmds._FETCH_TIMEOUT_S + 1
        yield _Body()

    monkeypatch.setattr(skills_cmds.httpx2, "stream", slow_open)
    assert skills_cmds._fetch_url("https://example.invalid/SKILL.md") == "# skill\n"


def test_a_config_defect_reaches_the_crash_path_and_an_unreadable_config_degrades(
    env: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Only a ConfigError reads as "config unreadable"; anything else reaches the crash reporter.

    A config read that catches every exception makes a defect inside the config subsystem read as
    nothing at all, and `skills install` names no disabled state.
    """
    from agent6.config import validation

    def broken(*_a: object, **_k: object) -> object:
        raise AttributeError("a defect in the config subsystem")

    monkeypatch.setattr("agent6.config.layer.load_effective", broken)
    with pytest.raises(AttributeError):
        cli_skills_cmds._state_map(())
    with pytest.raises(AttributeError):
        cli_skills_cmds._cmd_skills_list()

    def unreadable(*_a: object, **_k: object) -> object:
        raise validation.ConfigError("bad toml")

    monkeypatch.setattr("agent6.config.layer.load_effective", unreadable)
    assert cli_skills_cmds._state_map(()) == {}
    assert cli_skills_cmds._cmd_skills_list() == 0
    assert "config unreadable" in capsys.readouterr().err


def test_the_records_folder_is_never_a_skill(
    env: pathlib.Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """`skills update` took `.origin`, the install records' folder, for an installed skill."""
    src = _write_skill_file(env / "src" / "SKILL.md", "tidy")
    assert cli_skills_cmds._cmd_skills_install(str(src), force=False) == 0
    records = installs.record_path(_installed(env, "tidy")).parent
    _write_skill_file(records / "SKILL.md", "origin")
    capsys.readouterr()
    assert cli_skills_cmds._cmd_skills_update("") == 0
    assert cli_skills_cmds._cmd_skills_list() == 0
    out, err = capsys.readouterr()
    assert ".origin" not in out + err and "1 unchanged" in out and "1 skill\n" in out
    for verb in (cli_skills_cmds._cmd_skills_update, cli_skills_cmds._cmd_skills_remove):
        with pytest.raises(errors.OperatorError, match="invalid skill name"):
            verb(".origin")
    workspace = env / "ws"
    workspace.mkdir()
    ctx = dispatch.ToolDispatcher(root=workspace, config=config_model.Config()).tool_context()
    with pytest.raises(tool_errors.ToolError, match=r"skill '\.origin'; available: tidy$"):
        skill_tools.use_skill(ctx, {"name": ".origin"})


def test_an_install_path_that_names_an_unknown_user_is_refused(
    env: pathlib.Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """`skills install '~user/...'` for an unknown user crashed with a saved traceback."""
    from agent6.ui.cli import entry

    assert entry.cli_main(["skills", "install", "~agent6-no-such-user/s"]) == 2
    err = capsys.readouterr().err
    assert err == "ERROR: skills install: no user named in '~agent6-no-such-user/s'\n"
    assert not _installed(env, "s").parent.exists()

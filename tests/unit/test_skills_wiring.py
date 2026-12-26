# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""Skills wiring: the <skills> system-prompt block and its assembly hook."""

from __future__ import annotations

import functools
import pathlib

from agent6 import kinds
from agent6.config import model as config_model
from agent6.context import skills
from agent6.harness import driver_parts, loop_opening, run_chain
from agent6.harness.prompt import blocks as prompt_blocks

_VALID_TOML = """
[agent6]
config_version = 1
[providers.anthropic]
backend = "anthropic"
api_key_env = "ANTHROPIC_API_KEY"
[models.worker]
model = "anthropic/x"
[models.reviewer]
model = "anthropic/x"
"""


def _config(tmp_path: pathlib.Path, extra: str = "") -> config_model.Config:
    p = tmp_path / "agent6.toml"
    p.write_text(_VALID_TOML + extra, encoding="utf-8")
    return config_model.load_config(p)


def _repo(tmp_path: pathlib.Path) -> kinds.RepoSummary:
    return kinds.RepoSummary(
        root=tmp_path,
        branch="main",
        head_sha="0" * 40,
        file_count=0,
        top_level=(),
        agents_md="",
        recent_log="",
    )


def _skill(name: str, description: str = "Use when testing.", text: str = "") -> skills.Skill:
    body = text or f"---\nname: {name}\ndescription: {description}\n---\n\nBody of {name}.\n"
    return skills.Skill(
        name=name, description=description, dir=pathlib.Path(f"/skills/{name}"), text=body
    )


def _resolved(
    enabled: tuple[skills.Skill, ...] = (), always: tuple[skills.Skill, ...] = ()
) -> skills.ResolvedSkills:
    return skills.ResolvedSkills(enabled=enabled, always=always, warnings=())


class TestSkillsBlock:
    def test_empty_renders_nothing(self) -> None:
        assert prompt_blocks.skills_block(_resolved()) == ""

    def test_index_lists_name_and_description(self) -> None:
        block = prompt_blocks.skills_block(
            _resolved(enabled=(_skill("tidy", "Use when output is verbose."),))
        )
        assert block.startswith("<skills>")
        assert block.rstrip().endswith("</skills>")
        assert "- tidy — Use when output is verbose." in block
        assert "use_skill" in block  # loading guidance

    def test_always_injects_full_text(self) -> None:
        sk = _skill("caveman", text="---\nname: caveman\ndescription: d\n---\n\nGRUNT RULES\n")
        block = prompt_blocks.skills_block(_resolved(always=(sk,)))
        assert '<skill name="caveman">' in block
        assert "GRUNT RULES" in block
        # an always skill is not ALSO indexed
        assert "- caveman —" not in block

    def test_multiline_description_stays_on_one_index_line(self) -> None:
        skill = _skill("tidy", "Use when output is verbose.\nNever add filler.")
        block = prompt_blocks.skills_block(_resolved(enabled=(skill,)))
        index_lines = [line for line in block.splitlines() if line.startswith("- ")]
        assert index_lines == ["- tidy — Use when output is verbose. Never add filler."]

    def test_a_description_is_listed_whole_up_to_the_specification_limit(self) -> None:
        """A 200-character line cut every public skill's description, the "use when" part first."""
        description = ("word " * 205).strip()
        assert len(description) == 1024
        block = prompt_blocks.skills_block(_resolved(enabled=(_skill("big", description),)))
        assert f"- big — {description}\n" in block

    def test_a_description_past_the_specification_limit_says_it_is_cut(self) -> None:
        block = prompt_blocks.skills_block(_resolved(enabled=(_skill("big", "x" * 1025),)))
        line = next(ln for ln in block.splitlines() if ln.startswith("- big"))
        assert line == f"- big — {'x' * 1024} [description cut at 1024 characters]"

    def test_oversized_always_text_clipped(self) -> None:
        sk = _skill("huge", text="x" * 60_000)
        block = prompt_blocks.skills_block(_resolved(always=(sk,)))
        assert len(block) < 40_000
        assert "[clipped]" in block

    def test_index_bounded_with_elision_note(self) -> None:
        # Each line is the longest the skill format allows: a 64-character name, 1024 more.
        many = tuple(_skill(f"skill-{i:03d}-{'n' * 54}", "x" * 1024) for i in range(60))
        block = prompt_blocks.skills_block(_resolved(enabled=many))
        assert block.count("\n- skill-") == 40
        assert "(20 skills elided from this index)" in block
        assert "agent6 skills list" not in block


class TestBuildSystemPromptSkills:
    def test_skills_part_appended_in_run_mode(self, tmp_path: pathlib.Path) -> None:
        out = prompt_blocks.build_system_prompt(
            config=_config(tmp_path),
            repo=_repo(tmp_path),
            mode="run",
            skills=_resolved(enabled=(_skill("tidy"),)),
        )
        assert "<skills>" in out
        assert "- tidy —" in out

    def test_no_skills_no_block(self, tmp_path: pathlib.Path) -> None:
        out = prompt_blocks.build_system_prompt(
            config=_config(tmp_path),
            repo=_repo(tmp_path),
            mode="run",
            skills=None,
        )
        assert "<skills>" not in out

    def test_skills_survive_system_prompt_file_override(self, tmp_path: pathlib.Path) -> None:
        override = tmp_path / "base.md"
        override.write_text("CUSTOM BASE\n", encoding="utf-8")
        cfg = _config(tmp_path, f'[harness.prompt]\nsystem_prompt_file = "{override}"\n')
        out = prompt_blocks.build_system_prompt(
            config=cfg,
            repo=_repo(tmp_path),
            mode="run",
            skills=_resolved(enabled=(_skill("tidy"),)),
            base=prompt_blocks.read_base_override(cfg, "run"),
        )
        assert out.startswith("CUSTOM BASE")
        assert "<skills>" in out


# --- use_skill tool -----------------------------------------------------------


def _skills_env(tmp_path: pathlib.Path, monkeypatch: object) -> pathlib.Path:
    """Point the installed-skills dir at an isolated tmp location."""
    import pytest

    assert isinstance(monkeypatch, pytest.MonkeyPatch)
    data = tmp_path / "data"
    monkeypatch.setenv("XDG_DATA_HOME", str(data))
    return data / "agent6" / "skills"


_SKILL = "---\nname: linked\ndescription: Use when testing.\n---\n\n{}\n"


def _install(skills_dir: pathlib.Path, name: str, text: str = "") -> pathlib.Path:
    d = skills_dir / name
    d.mkdir(parents=True)
    body = text or f"---\nname: {name}\ndescription: Use when testing {name}.\n---\n\nDo {name}.\n"
    (d / "SKILL.md").write_text(body, encoding="utf-8")
    return d


class TestUseSkillTool:
    def test_serves_skill_md(self, tmp_path: pathlib.Path, monkeypatch: object) -> None:
        from agent6.tools import dispatch

        sd = _skills_env(tmp_path, monkeypatch)
        _install(sd, "tidy")
        d = dispatch.ToolDispatcher(root=tmp_path, config=_config(tmp_path))
        out = d.dispatch("use_skill", {"name": "tidy"}).to_wire()
        assert out["skill"] == "tidy"
        assert out["file"] == "SKILL.md"
        assert "Do tidy." in out["content"]

    def test_serves_supplementary_file(self, tmp_path: pathlib.Path, monkeypatch: object) -> None:
        from agent6.tools import dispatch

        sd = _skills_env(tmp_path, monkeypatch)
        skill_dir = _install(sd, "tidy")
        (skill_dir / "references").mkdir()
        (skill_dir / "references" / "extra.md").write_text("EXTRA CONTENT\n", encoding="utf-8")
        d = dispatch.ToolDispatcher(root=tmp_path, config=_config(tmp_path))
        out = d.dispatch("use_skill", {"name": "tidy", "file": "references/extra.md"}).to_wire()
        assert out["content"] == "EXTRA CONTENT\n"

    def test_traversal_refused(self, tmp_path: pathlib.Path, monkeypatch: object) -> None:
        from agent6.tools import dispatch, tool_errors

        sd = _skills_env(tmp_path, monkeypatch)
        _install(sd, "tidy")
        (tmp_path / "data" / "secret.txt").write_text("outside\n", encoding="utf-8")
        d = dispatch.ToolDispatcher(root=tmp_path, config=_config(tmp_path))
        import pytest

        with pytest.raises(tool_errors.ToolError, match="escapes"):
            d.dispatch("use_skill", {"name": "tidy", "file": "../secret.txt"})

    def test_symlink_out_refused(self, tmp_path: pathlib.Path, monkeypatch: object) -> None:
        from agent6.tools import dispatch, tool_errors

        sd = _skills_env(tmp_path, monkeypatch)
        skill_dir = _install(sd, "tidy")
        outside = tmp_path / "outside.txt"
        outside.write_text("outside\n", encoding="utf-8")
        (skill_dir / "link.md").symlink_to(outside)
        d = dispatch.ToolDispatcher(root=tmp_path, config=_config(tmp_path))
        import pytest

        with pytest.raises(tool_errors.ToolError, match="escapes"):
            d.dispatch("use_skill", {"name": "tidy", "file": "link.md"})

    def test_a_read_that_lands_under_a_hidden_path_is_refused(
        self, tmp_path: pathlib.Path, monkeypatch: object
    ) -> None:
        """A skill directory or SKILL.md linked under `sandbox.hide_paths` served hidden text."""
        import pytest

        from agent6.tools import dispatch, tool_errors

        sd = _skills_env(tmp_path, monkeypatch)
        hidden = tmp_path / "hidden"
        vault = _install(hidden, "vault")
        (vault / "notes.md").write_text("HIDDEN NOTES\n", encoding="utf-8")
        sd.mkdir(parents=True)
        (sd / "vault").symlink_to(vault)  # the skill directory is a link
        (sd / "linked").mkdir()
        (sd / "linked" / "SKILL.md").symlink_to(_install(hidden, "linked") / "SKILL.md")
        # Discovered while it named a public file, then re-pointed under the hidden path.
        (sd / "moved").mkdir()
        moved = sd / "moved" / "SKILL.md"
        moved.symlink_to(_install(tmp_path / "public", "moved") / "SKILL.md")
        cfg = _config(tmp_path, f'[sandbox]\nhide_paths = ["{hidden}"]\n')
        (tmp_path / "ws").mkdir()
        d = dispatch.ToolDispatcher(root=tmp_path / "ws", config=cfg)
        # Discovery leaves the two hidden ones out: nothing of them reaches the prompt.
        assert [s.name for s in d.resolved_skills().enabled] == ["moved"]
        for call in ({"name": "vault"}, {"name": "vault", "file": "notes.md"}, {"name": "linked"}):
            with pytest.raises(tool_errors.ToolError, match="unknown or disabled skill"):
                d.dispatch("use_skill", call)
        moved.unlink()
        moved.symlink_to(_install(hidden, "moved") / "SKILL.md")
        with pytest.raises(tool_errors.ToolError, match="hidden from this run"):
            d.dispatch("use_skill", {"name": "moved"})

    def test_a_linked_skill_outside_the_hidden_paths_is_served(
        self, tmp_path: pathlib.Path, monkeypatch: object
    ) -> None:
        """The hidden-path refusal must keep an operator's linked skills (a dotfiles tree)."""
        from agent6.tools import dispatch

        sd = _skills_env(tmp_path, monkeypatch)
        store = tmp_path / "dotfiles"
        tidy = _install(store, "tidy")
        (tidy / "notes.md").write_text("NOTES\n", encoding="utf-8")
        sd.mkdir(parents=True)
        (sd / "tidy").symlink_to(tidy)
        (sd / "linked").mkdir()
        (sd / "linked" / "SKILL.md").symlink_to(_install(store, "linked") / "SKILL.md")
        cfg = _config(tmp_path, f'[sandbox]\nhide_paths = ["{tmp_path / "hidden"}"]\n')
        d = dispatch.ToolDispatcher(root=tmp_path, config=cfg)
        assert "Do tidy." in d.dispatch("use_skill", {"name": "tidy"}).to_wire()["content"]
        assert "Do linked." in d.dispatch("use_skill", {"name": "linked"}).to_wire()["content"]
        out = d.dispatch("use_skill", {"name": "tidy", "file": "notes.md"}).to_wire()
        assert out["content"] == "NOTES\n"

    def test_text_read_at_discovery_is_not_served_after_the_link_is_replaced(
        self, tmp_path: pathlib.Path, monkeypatch: object
    ) -> None:
        """use_skill served the text discovery read through a link, whatever the path named now."""
        from agent6.tools import dispatch

        sd = _skills_env(tmp_path, monkeypatch)
        store = tmp_path / "store"
        (sd / "linked").mkdir(parents=True)
        link = sd / "linked" / "SKILL.md"
        link.symlink_to(_install(store, "linked", text=_SKILL.format("FIRST")) / "SKILL.md")
        (tmp_path / "ws").mkdir()
        d = dispatch.ToolDispatcher(root=tmp_path / "ws", config=_config(tmp_path))
        assert d.resolved_skills().enabled[0].text == _SKILL.format("FIRST")
        link.unlink()
        link.write_text(_SKILL.format("SECOND"), encoding="utf-8")
        assert d.dispatch("use_skill", {"name": "linked"}).to_wire()["content"] == _SKILL.format(
            "SECOND"
        )

    def test_unknown_skill_lists_available(
        self, tmp_path: pathlib.Path, monkeypatch: object
    ) -> None:
        from agent6.tools import dispatch, tool_errors

        sd = _skills_env(tmp_path, monkeypatch)
        _install(sd, "tidy")
        d = dispatch.ToolDispatcher(root=tmp_path, config=_config(tmp_path))
        import pytest

        with pytest.raises(tool_errors.ToolError, match="tidy"):
            d.dispatch("use_skill", {"name": "ghost"})

    def test_disabled_skill_not_servable(self, tmp_path: pathlib.Path, monkeypatch: object) -> None:
        from agent6.tools import dispatch, tool_errors

        sd = _skills_env(tmp_path, monkeypatch)
        _install(sd, "tidy")
        cfg = _config(tmp_path, '[skills.state]\ntidy = "disabled"\n')
        d = dispatch.ToolDispatcher(root=tmp_path, config=cfg)
        import pytest

        with pytest.raises(tool_errors.ToolError, match="unknown or disabled"):
            d.dispatch("use_skill", {"name": "tidy"})

    def test_run_mode_only(self, tmp_path: pathlib.Path, monkeypatch: object) -> None:
        from agent6.tools import dispatch, tool_errors

        sd = _skills_env(tmp_path, monkeypatch)
        _install(sd, "tidy")
        d = dispatch.ToolDispatcher(root=tmp_path, config=_config(tmp_path), mode="plan")
        import pytest

        with pytest.raises(tool_errors.ToolError, match="not available in plan mode"):
            d.dispatch("use_skill", {"name": "tidy"})


class TestUseSkillGating:
    def test_hidden_when_no_skills(self, tmp_path: pathlib.Path, monkeypatch: object) -> None:
        from agent6.harness import toolset
        from agent6.tools import dispatch

        _skills_env(tmp_path, monkeypatch)  # empty data dir
        d = dispatch.ToolDispatcher(root=tmp_path, config=_config(tmp_path))
        assert "use_skill" not in {t.name for t in toolset.tool_definitions(d, mode="run")}

    def test_exposed_when_skills_installed(
        self, tmp_path: pathlib.Path, monkeypatch: object
    ) -> None:
        from agent6.harness import toolset
        from agent6.tools import dispatch

        sd = _skills_env(tmp_path, monkeypatch)
        _install(sd, "tidy")
        d = dispatch.ToolDispatcher(root=tmp_path, config=_config(tmp_path))
        assert "use_skill" in {t.name for t in toolset.tool_definitions(d, mode="run")}

    def test_hidden_when_subsystem_disabled(
        self, tmp_path: pathlib.Path, monkeypatch: object
    ) -> None:
        from agent6.harness import toolset
        from agent6.tools import dispatch

        sd = _skills_env(tmp_path, monkeypatch)
        _install(sd, "tidy")
        cfg = _config(tmp_path, "[skills]\nenabled = false\n")
        d = dispatch.ToolDispatcher(root=tmp_path, config=cfg)
        assert "use_skill" not in {t.name for t in toolset.tool_definitions(d, mode="run")}

    def test_never_exposed_outside_run(self, tmp_path: pathlib.Path, monkeypatch: object) -> None:
        from agent6.harness import toolset
        from agent6.tools import dispatch

        sd = _skills_env(tmp_path, monkeypatch)
        _install(sd, "tidy")
        d = dispatch.ToolDispatcher(root=tmp_path, config=_config(tmp_path))
        for mode in ("plan", "ask", "machine", "read_only"):
            assert "use_skill" not in {t.name for t in toolset.tool_definitions(d, mode=mode)}, mode


class TestWorkflowLoadSkills:
    def test_run_mode_loads_from_dispatcher(
        self, tmp_path: pathlib.Path, monkeypatch: object
    ) -> None:
        from agent6.harness import loop
        from agent6.tools import dispatch

        sd = _skills_env(tmp_path, monkeypatch)
        _install(sd, "tidy")
        cfg = _config(tmp_path)
        d = dispatch.ToolDispatcher(root=tmp_path, config=cfg)
        wf = loop.Harness(
            build_parts=functools.partial(
                driver_parts.assemble,
                chain=run_chain.RunChain(tmp_path),
                config=cfg,
                provider=None,  # pyrefly: ignore[bad-argument-type]
            ),
            dispatcher=d,
            logger=lambda _: None,
        )
        resolved = loop_opening.load_skills(wf)
        assert resolved is not None
        assert [s.name for s in resolved.enabled] == ["tidy"]

    def test_non_run_mode_returns_none(self, tmp_path: pathlib.Path, monkeypatch: object) -> None:
        from agent6.harness import loop
        from agent6.tools import dispatch

        sd = _skills_env(tmp_path, monkeypatch)
        _install(sd, "tidy")
        cfg = _config(tmp_path)
        d = dispatch.ToolDispatcher(root=tmp_path, config=cfg, mode="plan")
        wf = loop.Harness(
            build_parts=functools.partial(
                driver_parts.assemble,
                chain=run_chain.RunChain(tmp_path),
                config=cfg,
                provider=None,  # pyrefly: ignore[bad-argument-type]
            ),
            dispatcher=d,
            logger=lambda _: None,
            mode="plan",
            plan_output_path=tmp_path / "plan.md",
        )
        assert loop_opening.load_skills(wf) is None

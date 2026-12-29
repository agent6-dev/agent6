# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""`sandbox.protect_workspace`: in `ask` and `plan` modes commands cannot write the workspace."""

from __future__ import annotations

import pathlib
from typing import Any, Literal, get_args

import pytest

from agent6 import kinds
from agent6.app import confine, preflight, reporter, resume_record, resume_setup
from agent6.app.session import runtime as session_runtime
from agent6.app.session import setup as session_setup
from agent6.config import model as config_model
from agent6.config import sandbox_config
from agent6.harness.prompt import blocks as prompt_blocks
from agent6.sandbox import jail_launcher
from agent6.sessions import layout, manifest
from agent6.tools import policy as tools_policy
from agent6.tools import target_policy

_LEVELS: tuple[kinds.IsolationLevel, ...] = get_args(kinds.IsolationLevel)
_READ_ONLY_MODES = ("ask", "plan")
_OTHER_MODES = ("run", "reviewer", "machine", "read_only")


def _cfg(**sandbox: Any) -> config_model.Config:
    return config_model.Config.model_validate({"sandbox": sandbox})


@pytest.fixture
def level(monkeypatch: pytest.MonkeyPatch) -> list[kinds.IsolationLevel | None]:
    """Set the level a start resolves to on this host: the cell's one entry, `full` at first."""
    cell: list[kinds.IsolationLevel | None] = ["full"]

    def resolved(requested: str) -> kinds.IsolationLevel | None:
        return "none" if requested in ("none", "container") else cell[0]

    monkeypatch.setattr(tools_policy, "startup_isolation", resolved)
    return cell


def test_the_key_and_its_texts() -> None:
    field = sandbox_config.SandboxConfig.model_fields["protect_workspace"]
    assert field.default == "auto"
    assert field.description == (
        "Keep the workspace read-only to jailed commands in `ask` and `plan` modes, where "
        "`sandbox.run_commands` then applies as in `run` mode; a command that writes a cache or "
        "a build folder into the workspace fails; `auto` leaves it writable for an execution that "
        "has a worktree setup command to run; `on` needs `full` isolation"
    )
    assert isinstance(field.json_schema_extra, dict)
    assert field.json_schema_extra["choice_meanings"] == {
        "auto": "Protect under full isolation",
        "on": "Require a read-only workspace in ask and plan modes",
        "off": "Leave the workspace writable; commands ask there",
    }
    assert sandbox_config.SandboxConfig.model_fields["run_commands"].description == (
        "Permission for `run_command`, `run_verify_command` and `run_metric_command`; in `ask` "
        "and `plan` modes `allow` and `auto` act as `ask`, unless `sandbox.protect_workspace` "
        "keeps the workspace read-only there"
    )


@pytest.mark.parametrize("word", ["auto", "on", "off"])
@pytest.mark.parametrize("isolation", [*_LEVELS, None])
@pytest.mark.parametrize("mode", [*_READ_ONLY_MODES, *_OTHER_MODES])
def test_the_workspace_is_protected_in_ask_and_plan_at_full_unless_off(
    mode: str, isolation: kinds.IsolationLevel | None, word: str
) -> None:
    """One function answers for the jail, the clamp, the refusal and the prompt."""
    protected = mode in _READ_ONLY_MODES and isolation == "full" and word != "off"
    cfg = _cfg(protect_workspace=word)
    assert target_policy.workspace_protected(cfg, isolation, mode) is protected
    # A container's commands run at the launcher's `none` inside: nothing is bound read-only.
    contained = _cfg(protect_workspace=word, isolation="container")
    assert target_policy.workspace_protected(contained, isolation, mode) is False


# --- the refusal of `on` -----------------------------------------------------------------------


@pytest.mark.parametrize(
    ("configured", "isolation", "where"),
    [
        ("auto", "partial", "'partial'"),
        ("auto", "none", "'none'"),
        ("container", "none", "'container'"),
    ],
)
def test_on_refuses_every_start_below_full(
    tmp_path: pathlib.Path, configured: str, isolation: kinds.IsolationLevel, where: str
) -> None:
    """The check takes no mode: a `run` refuses too, as under `protect_git = "on"`."""
    cfg = _cfg(protect_workspace="on", isolation=configured)
    refusal = (
        "sandbox.protect_workspace = 'on' requires sandbox.isolation = 'full' to bind-remount the"
        f" workspace read-only in ask and plan modes, but this run resolved to {where}. Set"
        " sandbox.protect_workspace = 'auto' to run without it where 'full' is unavailable, or"
        " sandbox.isolation = 'full'."
    )
    assert confine.check_protect_workspace_support(cfg, isolation) == refusal
    if configured != "container":
        assert confine.startup_refusal(cfg, isolation, tmp_path) == refusal
    assert confine.check_protect_workspace_support(cfg, "full") is None
    for word in ("auto", "off"):
        assert (
            confine.check_protect_workspace_support(_cfg(protect_workspace=word), isolation) is None
        )


# --- the clamp ---------------------------------------------------------------------------------


@pytest.mark.parametrize("mode", _READ_ONLY_MODES)
def test_the_clamp_is_lifted_where_the_workspace_is_protected(
    level: list[kinds.IsolationLevel | None], mode: str
) -> None:
    """`allow`, and `auto` where it resolves to `allow`, run commands unasked there."""
    assert level == ["full"]
    for word in ("auto", "allow", "ask", "deny"):
        cfg = session_setup.session_config(_cfg(run_commands=word), mode)
        assert cfg.sandbox.run_commands == word
    assert target_policy.resolve_run_commands(
        session_setup.session_config(_cfg(), mode), "full"
    ) == ("allow")
    # On the host network `auto` still asks: the jail does not bound the command's network.
    host = session_setup.session_config(_cfg(network="host"), mode)
    assert target_policy.resolve_run_commands(host, "full") == "ask"


@pytest.mark.parametrize("mode", _READ_ONLY_MODES)
@pytest.mark.parametrize(
    ("resolved", "sandbox", "flags"),
    [
        ("partial", {}, None),
        ("none", {}, None),
        (None, {"isolation": "full"}, None),
        ("full", {"protect_workspace": "off"}, None),
        ("full", {"isolation": "container"}, None),
        ("full", {}, session_setup.SandboxOverrides(disable_sandbox=True)),
    ],
    ids=["partial", "none", "unresolved", "off", "container", "disable-sandbox"],
)
def test_the_clamp_stays_where_commands_can_write_the_workspace(
    level: list[kinds.IsolationLevel | None],
    mode: str,
    resolved: kinds.IsolationLevel | None,
    sandbox: dict[str, str],
    flags: session_setup.SandboxOverrides | None,
) -> None:
    """Below `full`, under `off`, with `--disable-sandbox` and with no level, `allow` asks."""
    level[0] = resolved
    for word, clamped in (("auto", "ask"), ("allow", "ask"), ("ask", "ask"), ("deny", "deny")):
        cfg = session_setup.session_config(_cfg(run_commands=word, **sandbox), mode, flags)
        assert cfg.sandbox.run_commands == clamped
    # The invocation's own flag still lands after the clamp.
    approved = session_setup.SandboxOverrides(
        auto_approve=True, disable_sandbox=bool(flags and flags.disable_sandbox)
    )
    cfg = session_setup.session_config(_cfg(**sandbox), mode, approved)
    assert cfg.sandbox.run_commands == "allow"


def test_a_run_is_never_clamped(level: list[kinds.IsolationLevel | None]) -> None:
    for resolved in (*_LEVELS, None):
        level[0] = resolved
        for word in ("auto", "allow", "ask", "deny"):
            cfg = session_setup.session_config(_cfg(run_commands=word), "run")
            assert cfg.sandbox.run_commands == word


def test_a_loaded_session_names_the_mode_as_the_source_of_a_clamped_word(
    tmp_path: pathlib.Path, level: list[kinds.IsolationLevel | None]
) -> None:
    """Where the clamp is lifted the word keeps its own source; where it stays, it is the mode's."""
    cfg = tmp_path / "models.toml"
    cfg.write_text(
        '[providers.p]\nbackend = "openai"\nbase_url = "http://127.0.0.1:1"\nauth_style = "none"\n'
        '[models.default]\nmodel = "p/m"\n'
    )
    lifted = session_setup.load_session_config(tmp_path, (cfg,), mode="ask", sets_git_policy=False)
    assert lifted.config.sandbox.run_commands == "auto"
    assert "sandbox.run_commands" not in lifted.applied_sources
    level[0] = "partial"
    clamped = session_setup.load_session_config(tmp_path, (cfg,), mode="ask", sets_git_policy=False)
    assert clamped.config.sandbox.run_commands == "ask"
    assert clamped.applied_sources["sandbox.run_commands"] == "mode"
    loaded = session_setup.loaded_config(clamped, clamped.config)
    assert loaded.sandbox.run_commands == "auto"


@pytest.mark.parametrize("mode", ["ask", "plan"])
@pytest.mark.parametrize("isolation", _LEVELS)
def test_the_command_workspace_never_lifts_the_mcp_clamp(
    tmp_path: pathlib.Path,
    level: list[kinds.IsolationLevel | None],
    mode: kinds.ResumableMode,
    isolation: kinds.IsolationLevel,
) -> None:
    """A start and a resume report the mode's change, even when commands keep `allow`."""
    level[0] = isolation
    path = tmp_path / "models.toml"
    path.write_text(
        '[providers.p]\nbackend = "openai"\nbase_url = "http://127.0.0.1:1"\nauth_style = "none"\n'
        '[models.default]\nmodel = "p/m"\n[sandbox]\nrun_commands = "allow"\n'
        '[mcp]\nenabled = true\n[mcp.servers.local]\ncommand = ["local"]\napprove = "allow"\n'
        '[mcp.servers.remote]\nurl = "http://127.0.0.1:1"\napprove = "allow"\n'
        '[mcp.servers.other]\ncommand = ["other"]\napprove = "ask"\n'
    )
    target = resume_record.ResumeTarget(
        repo=tmp_path,
        state=tmp_path,
        layout=layout.SessionLayout(tmp_path, "saved"),
        manifest=manifest.SessionManifest(session_id="saved", mode=mode),
        mode=mode,
        driver="",
        cwd=tmp_path,
    )
    start = session_setup.load_session_config(tmp_path, (path,), mode=mode, sets_git_policy=False)
    for auto in (False, True):
        flags = session_setup.SandboxOverrides(auto_approve=auto)
        resumed = resume_setup.load_config(
            target,
            (path,),
            sandbox_overrides=flags,
            budget_overrides=None,
            preset="",
            effort=None,
            reporter=reporter.STDIO_REPORTER,
        )
        if not auto:
            assert start.config == resumed.config
            assert "mcp.servers.other.approve" not in start.applied_sources
        cfg = resumed.config
        setup = session_setup.session_config(cfg, mode, flags, sets_up=True)
        assert cfg.sandbox.run_commands == ("allow" if auto or isolation == "full" else "ask")
        assert setup.sandbox.run_commands == ("allow" if auto else "ask")
        assert cfg.mcp.servers["other"].approve == ("allow" if auto else "ask")
        for name in ("local", "remote"):
            assert cfg.mcp.servers[name].approve == ("allow" if auto else "ask")
            assert setup.mcp.servers[name].approve == cfg.mcp.servers[name].approve
            key = f"mcp.servers.{name}.approve"
            assert start.applied_sources[key] == "mode"
            assert resumed.applied_sources[key] == ("flag" if auto else "mode")
    assert config_model.load_config(path).mcp.servers["local"].approve == "allow"


# --- an execution with a setup command to run --------------------------------------------------


@pytest.mark.parametrize("word", ["auto", "on", "off"])
@pytest.mark.parametrize("isolation", [*_LEVELS, None])
@pytest.mark.parametrize("mode", [*_READ_ONLY_MODES, *_OTHER_MODES])
def test_auto_leaves_the_workspace_writable_and_asks_where_a_setup_command_is_to_run(
    level: list[kinds.IsolationLevel | None],
    mode: str,
    isolation: kinds.IsolationLevel | None,
    word: str,
) -> None:
    """`auto` at `full`, in `ask` and `plan` alone: every other start keeps the config it had."""
    level[0] = isolation
    cfg = _cfg(protect_workspace=word)
    plain = session_setup.session_config(cfg, mode)
    setting_up = session_setup.session_config(cfg, mode, sets_up=True)
    if mode not in _READ_ONLY_MODES or isolation != "full" or word != "auto":
        assert setting_up == plain
        return
    assert target_policy.workspace_protected(plain, isolation, mode)
    assert not target_policy.workspace_protected(setting_up, isolation, mode)
    assert setting_up.sandbox.protect_workspace == "off"
    assert setting_up.sandbox.run_commands == "ask"
    assert cfg.sandbox.protect_workspace == "auto"  # the operator's config is untouched


@pytest.mark.parametrize("mode", _READ_ONLY_MODES)
@pytest.mark.parametrize(
    ("flags", "protect_workspace", "run_commands"),
    [
        (session_setup.SandboxOverrides(auto_approve=True), "off", "allow"),
        (session_setup.SandboxOverrides(no_commands=True), "off", "deny"),
        (session_setup.SandboxOverrides(disable_sandbox=True), "auto", "ask"),
    ],
    ids=["auto-approve", "no-commands", "disable-sandbox"],
)
def test_the_flags_land_last_where_a_setup_command_is_to_run(
    level: list[kinds.IsolationLevel | None],
    mode: str,
    flags: session_setup.SandboxOverrides,
    protect_workspace: str,
    run_commands: str,
) -> None:
    """A start asks again over the config its first call gave: a flag then lands twice."""
    assert level == ["full"]
    loaded = session_setup.session_config(_cfg(), mode, flags)
    sandbox = session_setup.session_config(loaded, mode, flags, sets_up=True).sandbox
    assert (sandbox.protect_workspace, sandbox.run_commands) == (protect_workspace, run_commands)


# --- the jail ----------------------------------------------------------------------------------


class _PolicyBuiltError(Exception):
    """Stops a preparation once its policy's protect paths are known."""


def _protect_paths(
    monkeypatch: pytest.MonkeyPatch,
    root: pathlib.Path,
    cfg: config_model.Config,
    isolation: kinds.IsolationLevel,
    mode: kinds.SessionMode | None,
) -> tuple[pathlib.Path, ...]:
    """Return the protect paths `prepare_local_execution` asks the policy for; no jail starts."""
    seen: list[tuple[pathlib.Path, ...]] = []

    def capture(*_args: object, **kwargs: Any) -> kinds.JailPolicy:
        seen.append(kwargs["extra_protect_paths"])
        raise _PolicyBuiltError

    monkeypatch.setattr(tools_policy, "jail_policy", capture)
    with pytest.raises(_PolicyBuiltError):
        session_runtime.prepare_local_execution(cfg, root, isolation, mode=mode)
    return seen[0]


@pytest.mark.parametrize("mode", _READ_ONLY_MODES)
@pytest.mark.parametrize("word", ["auto", "on"])
def test_the_session_jail_of_an_ask_or_a_plan_binds_the_workspace_read_only_at_full(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, mode: Literal["ask", "plan"], word: str
) -> None:
    paths = _protect_paths(monkeypatch, tmp_path, _cfg(protect_workspace=word), "full", mode)
    assert paths == (tmp_path.resolve(),)


@pytest.mark.parametrize(
    ("word", "isolation", "mode"),
    [
        ("off", "full", "ask"),
        ("auto", "partial", "ask"),
        ("auto", "none", "plan"),
        ("auto", "full", "run"),
        ("on", "full", "run"),
        ("auto", "full", "reviewer"),
        ("auto", "full", None),
    ],
)
def test_no_other_session_jail_gets_the_workspace_read_only(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    word: str,
    isolation: kinds.IsolationLevel,
    mode: kinds.SessionMode | None,
) -> None:
    """A run writes its workspace under every value, and a jail without a mode stays as it is."""
    cfg = _cfg(protect_workspace=word)
    assert _protect_paths(monkeypatch, tmp_path, cfg, isolation, mode) == ()


# --- the guard ---------------------------------------------------------------------------------


def _policy(root: pathlib.Path, *protect: pathlib.Path) -> kinds.JailPolicy:
    return kinds.JailPolicy(cwd=root, argv=(), extra_protect_paths=protect)


@pytest.mark.parametrize("mode", _READ_ONLY_MODES)
@pytest.mark.parametrize("word", ["auto", "allow"])
def test_a_lifted_clamp_over_a_writable_workspace_fails_the_start(
    tmp_path: pathlib.Path, mode: kinds.LoopMode, word: str
) -> None:
    """The one outcome that must not happen: commands unasked in a workspace they can write."""
    unclamped = _cfg(run_commands=word)
    with pytest.raises(jail_launcher.JailUnavailableError) as failed:
        session_runtime.require_read_only_workspace(
            unclamped, mode, "full", _policy(tmp_path), tmp_path, auto_approved=False
        )
    assert str(failed.value) == (
        f"{mode} mode runs a command unasked only where the workspace is read-only to it, and the"
        f" jail of this session leaves {tmp_path.resolve()} writable while sandbox.run_commands"
        " resolves to 'allow'. No command ran. Run with --auto-approve to accept that, or set"
        " sandbox.run_commands = 'ask'."
    )


@pytest.mark.parametrize("mode", _READ_ONLY_MODES)
def test_the_guard_passes_every_state_a_start_can_reach(
    tmp_path: pathlib.Path, mode: kinds.LoopMode
) -> None:
    protected = _policy(tmp_path, tmp_path.resolve())
    check = session_runtime.require_read_only_workspace
    # Lifted and protected; clamped; withheld; asked on the host network.
    check(_cfg(), mode, "full", protected, tmp_path, auto_approved=False)
    check(_cfg(run_commands="allow"), mode, "full", protected, tmp_path, auto_approved=False)
    for word in ("ask", "deny"):
        check(
            _cfg(run_commands=word),
            mode,
            "partial",
            _policy(tmp_path),
            tmp_path,
            auto_approved=False,
        )
    check(_cfg(), mode, "partial", _policy(tmp_path), tmp_path, auto_approved=False)
    check(_cfg(network="host"), mode, "full", _policy(tmp_path), tmp_path, auto_approved=False)
    # The operator's own flag for this invocation runs commands unasked wherever it is typed.
    check(
        _cfg(run_commands="allow"), mode, "partial", _policy(tmp_path), tmp_path, auto_approved=True
    )
    # A run writes its workspace: nothing to guard.
    check(
        _cfg(run_commands="allow"),
        "run",
        "partial",
        _policy(tmp_path),
        tmp_path,
        auto_approved=False,
    )


# --- what shows it -----------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("word", "isolation", "row"),
    [
        (
            "auto",
            "full",
            ("on", "read-only workspace for commands in ask and plan modes", "agent6", ""),
        ),
        (
            "on",
            "full",
            ("on", "read-only workspace for commands in ask and plan modes", "agent6", ""),
        ),
        ("off", "full", ("off", "protection disabled", "agent6", "")),
        (
            "auto",
            "partial",
            (
                "off",
                "protection disabled",
                "unsupported",
                "command-side workspace protection requires full isolation",
            ),
        ),
        ("off", "none", ("off", "protection disabled", "agent6", "")),
    ],
)
def test_the_controls_have_a_row_for_the_key(
    word: str, isolation: kinds.IsolationLevel, row: tuple[str, str, str, str]
) -> None:
    rows = {
        r.leaf: r for r in target_policy.effective_controls(_cfg(protect_workspace=word), isolation)
    }
    control = rows["sandbox.protect_workspace"]
    assert (control.configured, control.effective) == (word, row[0])
    assert (control.behaviour, control.owner, control.reason) == row[1:]


@pytest.mark.parametrize(
    ("word", "reason"),
    [
        ("auto", "command-side workspace protection is unsupported in a container"),
        ("on", "command-side workspace protection is unsupported in a container"),
        ("off", ""),
    ],
)
def test_a_container_has_a_row_for_the_key(word: str, reason: str) -> None:
    cfg = _cfg(protect_workspace=word, isolation="container")
    control = {r.leaf: r for r in target_policy.container_controls(cfg)}[
        "sandbox.protect_workspace"
    ]
    assert (control.configured, control.effective) == (word, "off")
    assert (control.behaviour, control.reason) == ("protection disabled", reason)


# --- a start nobody can answer -----------------------------------------------------------------


def test_the_refusal_of_a_clamped_ask_or_plan_says_where_the_clamp_holds() -> None:
    """Texts 4: the first sentence and the bracket name the writable workspace."""
    cfg = _cfg().with_run_commands_clamped()
    refusal = preflight.headless_approval_refusal(
        cfg,
        isolation="partial",
        tui_enabled=False,
        away="",
        can_ask=False,
        clamped=True,
        configured="auto",
    )
    assert refusal == (
        "sandbox.run_commands = 'auto' asks in ask and plan modes where commands can write the"
        " workspace. That needs someone to answer, and this run has no TUI and no away-mode."
        " Every command would wait forever.\n"
        "  - unattended: --auto-approve (plan and ask treat sandbox.run_commands = 'allow' as"
        " 'ask' where commands can write the workspace)\n"
        "  - no commands: sandbox.run_commands = 'deny' (or --no-commands on run, resume and"
        " fork)\n"
        "  - attended: start it from a terminal, or set an away-mode"
        " (AGENT6_DETACHED_AWAY=wait|deny|approve) so an absent operator's intent is known"
    )


# --- what the model reads ----------------------------------------------------------------------

_COMMAND_NOTE = (
    "run_command follows this session's command approval policy. Probes run in the workspace"
    " and can write there."
)
_COMMAND_NOTE_PROTECTED = (
    "run_command follows the operator's sandbox.run_commands policy. The jail keeps the workspace"
    " read-only. Probes share a writable /tmp for this execution only."
)
_VERIFY_RULE = (
    "run_verify_command runs the operator's gate; a baseline run records the failures that"
    " predate the execution pass."
)
_VERIFY_RULE_PROTECTED = (
    "run_verify_command runs the operator's gate with the workspace read-only. A gate that"
    " writes into the workspace can fail for that reason alone; any other failure predates the"
    " execution pass."
)


def _prompt(
    root: pathlib.Path, mode: kinds.LoopMode, isolation: kinds.IsolationLevel, **sandbox: str
) -> str:
    """Return the system prompt with runs of whitespace collapsed: its wrapping is not pinned."""
    cfg = config_model.Config.model_validate(
        {"sandbox": sandbox, "harness": {"verify": {"command": ["true"]}}}
    )
    repo = kinds.RepoSummary(
        root=root,
        branch="",
        head_sha="",
        file_count=0,
        top_level=(),
        agents_md="",
        recent_log="",
        is_git=False,
    )
    text = prompt_blocks.build_system_prompt(
        config=cfg, repo=repo, mode=mode, skills=None, isolation=isolation
    )
    return " ".join(text.split())


@pytest.mark.parametrize("mode", _READ_ONLY_MODES)
@pytest.mark.parametrize(
    ("isolation", "sandbox", "protected"),
    [
        ("full", {}, True),
        ("full", {"protect_workspace": "on"}, True),
        ("full", {"protect_workspace": "off"}, False),
        ("partial", {}, False),
        ("none", {}, False),
    ],
)
def test_the_prompt_says_whether_a_command_can_write_the_workspace(
    tmp_path: pathlib.Path,
    mode: kinds.LoopMode,
    isolation: kinds.IsolationLevel,
    sandbox: dict[str, str],
    protected: bool,
) -> None:
    """Both texts, protected and not: each prompt holds the one that is true of its jail."""
    prompt = _prompt(tmp_path, mode, isolation, **sandbox)
    assert (_COMMAND_NOTE_PROTECTED in prompt) is protected
    assert (_COMMAND_NOTE in prompt) is not protected
    if mode == "plan":
        assert (_VERIFY_RULE_PROTECTED in prompt) is protected
        assert (_VERIFY_RULE in prompt) is not protected


def test_a_run_prompt_names_no_read_only_workspace(tmp_path: pathlib.Path) -> None:
    prompt = _prompt(tmp_path, "run", "full")
    assert "the workspace read-only" not in prompt


def test_a_workspace_below_the_top_of_a_checkout_refuses(tmp_path: pathlib.Path) -> None:
    """A workspace is the top of a checkout or a folder in no repository."""
    repo = (tmp_path / "repo").resolve()
    (repo / ".git").mkdir(parents=True)
    (repo / "pkg" / "deep").mkdir(parents=True)
    nested = repo / "vendor"
    nested.mkdir()
    (nested / ".git").write_text("gitdir: ../.git/modules/vendor\n", encoding="utf-8")
    alone = tmp_path / "alone"
    alone.mkdir()

    assert confine.below_top_refusal(repo) is None
    assert confine.below_top_refusal(nested) is None
    assert confine.below_top_refusal(alone) is None
    for below in (repo / "pkg", repo / "pkg" / "deep"):
        assert confine.below_top_refusal(below) == (
            "agent6 starts at the repository's top level, and this is a subdirectory of"
            f" {repo}. Run it from there."
        )

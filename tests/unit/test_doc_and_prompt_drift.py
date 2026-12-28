# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""Drift pins: prose that names code must track the code.

Some pins failed in the wild before they existed: a tool renamed out from under a prompt mention, a
bench config key that did not match the Config field, a dependency count written as a word.
"""

from __future__ import annotations

import ast
import os
import pathlib
import re
import runpy
import subprocess
import tomllib

import pytest

from agent6 import directive, kinds
from agent6.app import confine
from agent6.config import harness_config
from agent6.prompts import loop as prompts
from agent6.tools import patch_apply
from agent6.tools import schema as tool_schema

REPO = pathlib.Path(__file__).resolve().parents[2]


def test_decompose_describes_a_prompt_not_a_gate() -> None:
    field = harness_config.RoleModel.model_json_schema()["properties"]["decompose"]
    assert (field["type"], field["default"]) == ("boolean", False)
    description = field["description"]
    assert "bench/coreagent" in description and "mistral-small-3.2" in description
    assert description.startswith("Ask the model to plan subtasks before editing: ")
    assert "`true` replaces `<dag-rules>` with `<decompose-first>`" in description
    assert "first message" not in description and "focus banner" in description
    assert "require" not in str(field).lower()


def test_decompose_docs_name_the_optional_block() -> None:
    text = (REPO / "bench/coreagent/FINDINGS.md").read_text()
    prefix = "- State: `models.default.decompose`"
    line = next(line for line in text.splitlines() if line.startswith(prefix))
    assert "<decompose-first>" in line and "`true`" in line
    assert "require" not in line.lower() and "auto" not in line


_PROMPT_CONSTANTS = (
    prompts.SYSTEM_PROMPT_BASE,
    prompts.PLAN_SYSTEM_PROMPT_BASE,
    prompts.ASK_SYSTEM_PROMPT_BASE,
    prompts.AGENT_SYSTEM_PROMPT_BASE,
    prompts.GIT_PROTECT_RULE,
    prompts.NETWORK_RULE,
    prompts.LISTED_NETWORK_RULE,
    prompts.NO_AUTO_COMMIT_RULE,
    prompts.PARTIAL_FS_RULE,
    prompts.DAG_RULES_OPTIONAL,
    prompts.DAG_RULES_DECOMPOSE,
    prompts.DECOMPOSE_RETURNS,
    prompts.PLAN_VERIFY_RULE,
    prompts.PLAN_VERIFY_RULE_PROTECTED,
    prompts.READONLY_COMMAND_RULE,
    prompts.READONLY_COMMAND_RULE_PROTECTED,
    prompts.AUTO_COMMIT_RULE,
    prompts.MODEL_GIT_RULE,
    prompts.CHILD_HEAD_RULE,
    prompts.MODEL_GIT_RULE_NO_COMMANDS,
    prompts.CREATE_HINT,
)

# Backticked identifiers in the prompts that are deliberately not tool names.
_NON_TOOL_SPANS = {
    "acceptance",
    "agent",
    "build_system_prompt",
    "depends_on",
    "obsolete",
    "parent_id",
    "result",
    "skipped",
    "summary",
    "stale_gate",
    "title",
    "toml",
    "in_progress",
    "passed",
    "standing",
}


def test_security_docs_name_the_data_argument_exceptions() -> None:
    """The direct-spawn rule names both model-data exceptions and the checkpoint's stdin."""
    doc = (REPO / "docs/security.md").read_text(encoding="utf-8")
    allowlist = doc.split("## Host-side subprocess allowlist", 1)[1].split("\n## ", 1)[0]
    assert "Two data arguments are the exceptions" in allowlist
    assert "no stdin mode" in allowlist
    assert "one data argument after `--`" in allowlist
    assert "`claude --model` takes the model id the run's model writes" in allowlist
    assert "reaches `git commit-tree` on stdin" in allowlist
    assert "`tmux load-buffer -w -` with fixed argv" in allowlist


def test_security_docs_scope_escalation_and_install_claims_to_confined_levels() -> None:
    """The command docs do not promise NO_NEW_PRIVS or blocked system writes under none."""
    doc = (REPO / "docs/security.md").read_text(encoding="utf-8")
    bullets = [line for line in doc.splitlines() if line.startswith("- ")]
    for claim in ("`sudo` cannot escalate", "`apt`, `dnf` and `apk` installs fail"):
        (line,) = [line for line in bullets if claim in line.lower()]
        assert line.startswith("- Under `partial` or `full` `sandbox.isolation`, ")


def test_security_docs_explain_the_visible_name_check_with_ech() -> None:
    """A listed host still needs a matching visible TLS name."""
    doc = (REPO / "docs/security.md").read_text(encoding="utf-8")
    network = doc.split("## Network")[1].split("\n## ")[0]
    assert "visible TLS server name" in network
    assert "Encrypted Client Hello (ECH)" in network
    assert "no visible name" in network
    assert "outer name differs from the `CONNECT` host" in network


def test_security_docs_state_each_theorem_as_lean_checks_it() -> None:
    """An edit to one copy alone leaves the page with a statement that no proof covers."""
    doc = (REPO / "docs/security.md").read_text(encoding="utf-8")
    proofs = [
        " ".join(path.read_text(encoding="utf-8").split())
        for path in (REPO / "docs/sandbox/Launcher").glob("*.lean")
    ]
    blocks = re.findall(r"^```lean\n(.*?)^```$", doc, re.M | re.S)
    assert blocks
    for block in blocks:
        statement = " ".join(block.split()) + " := by"
        assert any(statement in proof for proof in proofs), f"no Lean file proves:\n{block}"


def test_the_proof_scripts_use_only_an_empty_folder_or_one_they_marked(
    tmp_path: pathlib.Path,
) -> None:
    """They deleted `crate`, `gen` and `lean/Launcher` in any folder the operator named."""

    def prepare(folder: pathlib.Path) -> subprocess.CompletedProcess[str]:
        argv = ["bash", "-c", '. "$0"', REPO / "docs/sandbox/env.sh", folder]
        return subprocess.run(argv, capture_output=True, text=True, check=False)

    own = tmp_path / "own"
    own.mkdir()
    (own / ".notes").touch()
    refused = prepare(own)
    refusal = f"{own} holds files but no .agent6-proofs: name a new or empty folder\n"
    assert (refused.returncode, refused.stderr) == (2, refusal)
    own.chmod(0o300)
    assert prepare(own).returncode != 0, "a folder that cannot be listed counted as empty"
    own.chmod(0o700)
    assert [path.name for path in own.iterdir()] == [".notes"]

    new = tmp_path / "new"
    for _ in range(2):
        assert prepare(new).returncode == 0
    assert sorted(path.name for path in new.iterdir()) == [".agent6-proofs", "home", "tmp"]


def test_security_holds_has_one_row_per_boundary() -> None:
    """Keep each promise and its limit in one row and the enforcement details in Sandbox."""
    doc = (REPO / "docs/security.md").read_text()
    holds = doc.split("## Threat model")[1].split("\n## ")[0]
    lines = [line for line in holds.splitlines() if line.startswith("| ")][1:]
    for line, subject in zip(
        lines,
        ("Writes", "Reads", "`/tmp`", "`HOME`", "agent6's own git", "Persistence", "Egress"),
        strict=True,
    ):
        assert line.startswith(f"| {subject} | ") and line.count(" | ") == 2
    assert "ABI 1-2" in lines[0] and "truncation" in lines[0]
    assert "partial" in lines[1] and "protect_git" in lines[4]
    assert "openat2" in lines[5] and "HOME" in lines[5]
    sandbox = doc.split("## Sandbox")[1].split("## File access")[0]
    for term in ("devpts", "nosuid", "nodev", "fchmodat2", "S_ISUID"):
        assert term in sandbox and term not in holds


def test_jail_instructions_and_protocol_have_linked_owners() -> None:
    """A refusal leads to Usage, a hand-back to Configuration, the channel to Architecture."""
    docs = REPO / "docs"
    security = (docs / "security.md").read_text()
    sandbox = security.split("## Sandbox")[1].split("## File access")[0]
    secrets = security.split("## Secrets")[1].split("\n## ")[0]
    usage = (docs / "usage.md").read_text()
    recovery = usage.split("## Carry your state with the workspace")[1].split("\n## ")[0]
    assert "a pack you did not make" in recovery and "extra_read_paths" in recovery
    assert any("Delete" in line and "pack.invalid" in line for line in recovery.splitlines())
    assert "usage.md#carry-your-state-with-the-workspace" in secrets
    config = (docs / "config.md").read_text().splitlines()
    (checkin,) = [line for line in config if line.startswith("| `command_checkin_s` |")]
    assert "600 s" in checkin
    assert "[Command check-in](config.md#harness)" in sandbox
    architecture = (docs / "architecture.md").read_text()
    protocol = architecture.split("## Jail supervisor protocol")[1].split("\n## ")[0]
    for term in ("one serving launcher", "nonblocking", "cancel", "EOF", "/dev/null", "stderr"):
        assert term in protocol
    assert "architecture.md#jail-supervisor-protocol" in sandbox
    assert "command_checkin_s" not in sandbox and "nonblocking reader" not in sandbox


def test_the_web_ui_section_distinguishes_credentials() -> None:
    """Preview keys and scrape credentials do not grant API writes."""
    doc = (REPO / "docs/security.md").read_text()
    web = doc.split("## Web UI")[1].split("\n## ")[0]
    for term in ("HMAC-SHA256", "web.metrics_route", "256-bit"):
        assert term in web
    assert "/api/session/" not in web and "/api/machine/" not in web


def _registered_tool_names() -> set[str]:
    return {name for mode in kinds.SESSION_KINDS for name in tool_schema.mode_tools(mode).names}


def test_security_tool_list_covers_every_builtin() -> None:
    """The trust boundary lists merge_child and every other built-in tool."""
    doc = (REPO / "docs/security.md").read_text(encoding="utf-8")
    listing = doc.split("`src/agent6/tools/schema.py`", 1)[1].split("\n\n", 2)[1]
    missing = _registered_tool_names() - set(re.findall(r"`(\w+)`", listing))
    assert not missing, f"Security tool list omits: {sorted(missing)}"


def test_prompt_templates_remain_an_engine_independent_leaf() -> None:
    """Typed prompt assembly belongs outside the template package."""
    imports = [
        f"{path.name}: {ast.unparse(node)}"
        for path in (REPO / "src/agent6/prompts").glob("*.py")
        for node in ast.walk(ast.parse(path.read_text()))
        if (
            isinstance(node, ast.ImportFrom)
            and (node.module or "").split(".")[0] == "agent6"
            and node.module != "agent6.prompts"
        )
        or (
            isinstance(node, ast.Import)
            and any(alias.name.split(".")[0] == "agent6" for alias in node.names)
        )
    ]
    assert not imports, "\n".join(imports)


def test_only_the_offered_edit_tools_describe_their_contracts(tmp_path: pathlib.Path) -> None:
    """A second copy in the run prompt can disagree with the tool descriptions."""
    from agent6.config import model as config_model
    from agent6.harness.prompt import preview

    exchange = preview.model_exchange_for(config_model.Config(), tmp_path)
    descriptions = {tool.name: tool.description for tool in exchange.tools}
    assert "uniform indent shift" in descriptions["apply_edit"]
    assert "healed and reported as `replace~indent`" in descriptions["apply_edit"]
    patch = (
        "diff --git a/a b/a\n--- a/a\n+++ b/a\n@@ -1 +1 @@\n-a\n+A\n"
        "diff --git a/b b/b\n--- a/b\n+++ b/b\n@@ -1 +1 @@\n-b\n+B\n"
    )
    assert len(patch_apply.split_patch_files(patch)) == 2
    assert "Multi-file patches" in descriptions["apply_patch"]
    assert "`diff --git` separators between files" in descriptions["apply_patch"]
    assert "- apply_edit:" not in exchange.system
    assert "- apply_patch:" not in exchange.system


def test_every_tool_mention_in_the_prompts_is_a_registered_tool() -> None:
    registered = _registered_tool_names()
    for text in _PROMPT_CONSTANTS:
        for span in re.findall(r"`([a-z][a-z0-9_]+)`", text):
            assert span in registered or span in _NON_TOOL_SPANS, (
                f"prompt mentions `{span}`, which is neither a registered tool"
                " nor in the non-tool allowlist: a rename left stale text, or"
                " the allowlist needs the new parameter"
            )


def test_the_commands_the_model_reads_spell_an_id_as_the_cli_does() -> None:
    """Four of them spelled `ID` and `FINDING_ID` as `<run-id>`, `<session_id>` and `<id>`."""
    surfaces = [tool_schema.mode_tools(mode) for mode in kinds.SESSION_KINDS]
    tools = {tool for surface in surfaces for tool in (*surface.base, *surface.extras)}
    texts = (*_PROMPT_CONSTANTS, *(tool.TOOL_DESCRIPTION for tool in tools))
    commands = {c for text in texts for c in re.findall(r"`(agent6 [^`]+)`", text)}
    assert {"agent6 run --from ID", "agent6 plan edit ID"} <= commands
    assert "agent6 steer ID --finding FINDING_ID" in commands
    assert not [command for command in commands if "<" in command]


def test_verify_resolution_change_names_the_old_event_and_field() -> None:
    """A configured verify command skips the resolution event at startup."""
    changes = (REPO / "CHANGELOG.md").read_text().splitlines()
    line = next(line for line in changes if "`verify.resolved`" in line)
    assert "without a configured verify command" in line
    assert "`verify.inferred`" in line and "`turn` replaces `adopted_at`" in line


def test_slash_command_page_matches_the_registry() -> None:
    docs = REPO / "docs"
    generate = runpy.run_path(str(docs / "gen_slash_commands.py"))["build_markdown"]
    assert (docs / "slash-commands.md").read_bytes() == generate().encode("utf-8"), (
        "Regenerate with .venv/bin/python docs/gen_slash_commands.py"
    )
    for page in ("usage.md", "cli.md", "acp.md"):
        assert "(slash-commands.md)" in (docs / page).read_text(encoding="utf-8")
    now = next(c.help for c in directive.COMMANDS if c.name == "/now")
    assert "--now: " + now in (docs / "cli.md").read_text()
    assert "/now TEXT: " + now in (REPO / "CHANGELOG.md").read_text().replace("`", "")


def test_slash_command_page_explains_every_place_its_columns_name() -> None:
    """The columns named `parent` and `child`, where no person types a command."""
    text = (REPO / "docs/slash-commands.md").read_text(encoding="utf-8")
    legend, table = text.split("| Usage | Help | Accepted | Refused |\n", 1)
    cells = [cell for row in table.splitlines()[1:] for cell in row.strip("| ").split(" | ")[2:]]
    places = {place for cell in cells for place in cell.split(", ")} - {"-"}
    assert places == set(re.findall(r"\*\*(.+?)\*\*", legend)) - {"Accepted", "Refused"}
    assert {"steer", "script"} <= places and places.isdisjoint({"child", "parent"})


def test_slash_command_table_marks_the_views_a_scripted_steer_refuses() -> None:
    """The command reference must not offer local views to `agent6 steer`."""
    table = (REPO / "docs/slash-commands.md").read_text(encoding="utf-8").splitlines()
    for name in directive.VIEW_COMMANDS:
        (row,) = [line for line in table if line.startswith(f"| <code>{name}</code> |")]
        assert "script" in row.split("|")[-2].strip().split(", ")


def test_usage_names_an_offered_approval_label() -> None:
    """The parked prompt example uses the session answer's short label."""
    from agent6.sessions import ipc_approvals
    from agent6.ui import keymap

    usage = (REPO / "docs/usage.md").read_text()
    section = usage.split("## Answer questions and approvals", 1)[1].split("\n## ", 1)[0]
    (label,) = [
        a.label for a in keymap.offered(ipc_approvals.SCOPE_ANSWERS) if a.answer == "session"
    ]
    assert f'offered label, for example "{label}"' in section


def test_usage_documents_both_state_transfer_commands() -> None:
    """The workspace transfer instructions name both registered verbs and their boundary."""
    from agent6.ui.cli import parser

    usage = (REPO / "docs/usage.md").read_text()
    assert "## Carry your state with the workspace" in usage
    for verb in ("pack", "unpack"):
        assert parser.build_parser().parse_args([verb]).command == verb
        assert f"agent6 {verb}" in usage
    for item in ("pack.json", "pack-base.json", "secrets.toml", "locks/", "three-way"):
        assert item in usage
    assert ".agent6/" in (REPO / "docs/security.md").read_text()


def test_readme_quoted_security_defaults_match_config() -> None:
    from agent6.config import model as config_model

    cfg = config_model.Config()
    readme = (REPO / "README.md").read_text()
    for quoted, actual in (
        ('network = "auto"', cfg.sandbox.network),
        ('run_commands = "auto"', cfg.sandbox.run_commands),
        ('protect_git = "auto"', cfg.sandbox.protect_git),
    ):
        assert quoted in readme, f"README no longer quotes {quoted!r}"
        want = quoted.split("= ")[1].strip('"')
        assert str(actual).lower() == want, (
            f"README quotes {quoted!r} but the Config default is {actual!r}"
        )


def _demo_configs() -> list[tuple[str, str]]:
    """Return every config the docs demos write: the seed's string and each script's heredoc."""
    seed = (REPO / "docs" / "screenshots" / "seed.py").read_text()
    m = re.search(r'DEMO_CONFIG = """\\\n(.*?)"""', seed, re.S)
    assert m is not None, "DEMO_CONFIG not found in seed.py"
    out = [("seed.py", m.group(1))]
    for script in sorted((REPO / "docs" / "screenshots").glob("*.sh")):
        blocks = re.finditer(
            r'cat > "\$XDG_CONFIG_HOME/agent6/config\.toml" <<EOF\n(.*?)\nEOF\n',
            script.read_text(),
            re.S,
        )
        for block in blocks:
            # A shell expansion inside the heredoc (a port, a path) is one value for the parse.
            body = re.sub(r"\$\{?[A-Za-z_][A-Za-z_0-9]*\}?", "8080", block.group(1))
            out.append((script.name, body))
    return out


@pytest.mark.parametrize(
    ("source", "toml_text"), _demo_configs(), ids=[s for s, _ in _demo_configs()]
)
def test_the_docs_demo_configs_validate(source: str, toml_text: str) -> None:
    """Every config a docs demo writes loads through Config.

    A renamed key or value fails here instead of on the pages build: the tri-state
    `protect_git` refused the demos' `true` when the web tour's server started.
    """
    from agent6.config import model as config_model

    config_model.Config.model_validate(tomllib.loads(toml_text))


def test_bench_container_config_template_validates() -> None:
    """A run accepts in_container.sh's config: it holds no stray key and names a default model."""
    from agent6.config import model as config_model

    script = (REPO / "bench" / "swebench" / "in_container.sh").read_text()
    m = re.search(r"cat > /root/agent6\.toml <<EOF\n(.*?)\nEOF\n", script, re.S)
    assert m is not None, "config heredoc not found in in_container.sh"
    # The two shell-computed blocks run ahead of the heredoc; a stub validates the stub.
    review = re.search(r'^REVIEW_LINES=""\n.*?^fi\n', script, re.S | re.M)
    verify = re.search(
        r'^if \[ "\$\{AGENT6_SB_VERIFY:-\}" = "none" \].*?'
        r'^if \[ -n "\$\{AGENT6_SB_VERIFY:-\}" \].*?\nfi\n',
        script,
        re.S | re.M,
    )
    assert review is not None and verify is not None, "the config blocks moved"
    stub = {
        "PROVIDER_BLOCK": (
            '[providers.openrouter]\nbackend = "openai"\napi_key_env = "K"\n'
            'base_url = "https://openrouter.ai/api/v1"'
        ),
        "PROVIDER": "openrouter",
        "MODEL": "moonshotai/stub",
        "MAX_USD": "1.0",
        "CONDA_PY": "python3",
        "PROMPT_FILE_LINE": "",
    }

    def _render(env: dict[str, str]) -> str:
        # bash renders the heredoc as the container does; a hand-rolled `${VAR:+...}` drifted.
        script = "set -uo pipefail\n" + review.group(0) + verify.group(0)
        script += "cat <<EOF\n" + m.group(1) + "\nEOF\n"
        return subprocess.run(
            ["bash", "-c", script],
            env={"PATH": os.environ.get("PATH", ""), **env},
            capture_output=True,
            text=True,
            check=True,
        ).stdout

    cases = (
        stub,
        {**stub, "AGENT6_SB_EFFORT": "medium"},
        {**stub, "AGENT6_SB_VERIFY_WHEN": "turn"},
        {**stub, "AGENT6_SB_MAX_PLAN_POINTS": "40"},
        {
            **stub,
            "AGENT6_SB_REVIEWERS": (
                '[{ focus = "security", model = "openrouter/a", effort = "high" }, '
                '{ focus = "tests", model = "openrouter/b" }]'
            ),
        },
        {**stub, "AGENT6_SB_VERIFY": "none"},
    )
    for env in cases:
        rendered = _render(env)
        data = tomllib.loads(rendered)
        data.pop("agent6", None)
        cfg = config_model.Config.model_validate(data)
        # A config that validates and then refuses at preflight starts no benchmark run.
        cfg.require_runnable()
        assert cfg.sandbox.isolation == "none"
        assert confine.check_network_support(cfg, "none") is None
        if env.get("AGENT6_SB_EFFORT"):
            assert data["models"]["worker"]["effort"] == "medium"
        if env.get("AGENT6_SB_VERIFY_WHEN"):
            assert data["models"]["worker"]["verify"] == "turn"
        if env.get("AGENT6_SB_MAX_PLAN_POINTS"):
            assert data["budget"]["max_plan_points"] == 40
        if env.get("AGENT6_SB_REVIEWERS"):
            assert data["review"]["reviewers"] == [
                {"focus": "security", "model": "openrouter/a", "effort": "high"},
                {"focus": "tests", "model": "openrouter/b"},
            ]
        if env.get("AGENT6_SB_VERIFY") == "none":
            assert data["harness"]["verify"]["command"] == []
        else:
            assert data["harness"]["verify"]["command"][0] == "python3"


def test_architecture_event_table_has_one_generated_owner() -> None:
    """Architecture points to Formats rather than owning another event table."""
    template = (REPO / "docs" / "architecture_template.md").read_text(encoding="utf-8")
    assert "[Formats](formats.md#journal)" in template
    assert "<!-- generated: journal-events -->" not in template
    assert "| Event |" not in template


def test_install_command_is_on_installation_and_once_on_home() -> None:
    """A third page repeated an install command, or the home page showed more than its one line."""
    commands = ("uv tool install agent6", "pip install agent6", "pipx install agent6", "uvx agent6")
    counts = {
        page.name: sum(page.read_text(encoding="utf-8").count(command) for command in commands)
        for page in sorted((REPO / "docs").glob("*.md"))
    }
    assert {name for name, count in counts.items() if count} == {"index.md", "installation.md"}
    home = (REPO / "docs/index.md").read_text(encoding="utf-8")
    assert (counts["index.md"], home.count("uv tool install agent6")) == (1, 1)


def test_home_page_holds_no_walkthrough() -> None:
    """A rewrite gave the home page the steps that Installation and Usage own."""
    home = (REPO / "docs/index.md").read_text(encoding="utf-8")
    fence = r"^[ \t]*(```|~~~)[^\n]*\n(.*?)^[ \t]*\1[ \t]*$"
    # A sample is a trimmed artifact in its own figure; every other block is one command line.
    outside = re.sub(r'<figure class="a6-sample".*?</figure>', "", home, flags=re.S)
    blocks = [body.splitlines() for _mark, body in re.findall(fence, outside, re.M | re.S)]
    assert [lines for lines in blocks if len(lines) != 1] == []
    prose = re.sub(fence, "", home, flags=re.M | re.S)
    headings = re.findall(r"^#{1,6}[ \t]+([^\n]+)$", prose, re.M)
    headings += re.findall(r"<h[1-6][^>]*>(.*?)</h[1-6]>", prose, re.S)
    walkthrough = re.compile(r"\b(install|usage|get(ting)? started|quick ?start|try it)", re.I)
    assert [name for name in headings if walkthrough.search(name)] == []


def test_documentation_and_source_use_straight_quotes() -> None:
    """Recorded sessions, provider replies and vendored source keep their original text."""
    result = subprocess.run(
        [
            "git",
            "grep",
            "-InE",
            "[\u2018\u2019\u201c\u201d]",
            "--",
            "README.md",
            "docs",
            "src/agent6",
            ":(exclude)docs/screenshots/seed/**",
            ":(exclude)src/agent6/vcs/gitoxide/crate/vendor/**",
        ],
        cwd=REPO,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 1, result.stdout or result.stderr


def test_agents_md_names_every_shared_ui_helper() -> None:
    """The list left out `ui/operator_images.py` and `ui/parallel_preview.py`."""
    listed = set(re.findall(r"`ui/(\w+\.py)`", (REPO / "AGENTS.md").read_text(encoding="utf-8")))
    helpers = {path.name for path in (REPO / "src/agent6/ui").glob("*.py")} - {"__init__.py"}
    assert listed == helpers

"""`agent6 --config FILE connect`: every step reads FILE, as in `agent6 acp connect`."""

from __future__ import annotations

import pathlib
import re
import shlex
import tomllib
from unittest import mock

import pytest

from agent6 import paths
from agent6.config import layer
from agent6.models import cache
from agent6.ui.cli import common, model
from agent6.ui.cli import entry as cli_entry

_GLOBAL = '[providers.work]\nbackend = "openai"\nbase_url = "https://global.example/v1"\n'
_FILE = """\
[providers.work]
backend = "responses"
base_url = "https://file.example/v1"
api_key_env = "CST_FILE_KEY"
[models.default]
model = "work/m"
"""
_BACKENDS = "anthropic/openai/chatgpt/responses/claude_code"
_VERBS = pytest.mark.parametrize("verb", [["connect"], ["acp", "connect"]], ids=" ".join)


@pytest.fixture
def file(tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch) -> pathlib.Path:
    """Write the `--config` file in an empty home, with the variable it names set."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("HOME", str(tmp_path))
    for key in ("CONFIG", "CACHE", "STATE", "DATA"):
        monkeypatch.setenv(f"XDG_{key}_HOME", str(tmp_path / key.lower()))
    monkeypatch.setenv("CST_FILE_KEY", "sk-file")
    paths.global_config_path().parent.mkdir(parents=True)
    path = tmp_path / "file.toml"
    path.write_text(_FILE)
    return path


def _answer(monkeypatch: pytest.MonkeyPatch, *answers: str) -> mock.Mock:
    """Answer the prompts in turn; the mock holds each one asked."""
    asked = mock.Mock(side_effect=answers)
    monkeypatch.setattr("builtins.input", asked)
    return asked


def _providers() -> dict[str, object]:
    return tomllib.loads(paths.global_config_path().read_text()).get("providers", {})


@_VERBS
@pytest.mark.parametrize("held", ["", _GLOBAL], ids=["in FILE alone", "in the global config too"])
def test_the_prompts_offer_the_provider_the_config_file_sets(
    file: pathlib.Path, monkeypatch: pytest.MonkeyPatch, verb: list[str], held: str
) -> None:
    """The prompts offered the global config's provider, and the model picker used FILE's."""
    paths.global_config_path().write_text(held)
    asked = _answer(monkeypatch, "work", "", "", "")
    monkeypatch.setattr(common, "read_secret", mock.Mock(return_value=""))
    assert cli_entry.main(["--config", str(file), *verb]) == 0
    assert asked.call_args_list == [
        mock.call("Provider name [anthropic]: "),
        mock.call(f"Backend for 'work' ({_BACKENDS}) [responses]: "),
        mock.call("Base URL [https://file.example/v1]: "),
        mock.call("Credential for work (key/oauth/none) [key]: "),
    ]
    # Enter writes what the prompt showed; the key's variable stays in FILE.
    shown = {"backend": "responses", "base_url": "https://file.example/v1"}
    assert _providers() == {"work": shown}
    assert file.read_text() == _FILE


@_VERBS
@pytest.mark.parametrize("typed", ["", "sk-typed"], ids=["blank", "typed"])
def test_the_key_step_uses_the_variable_and_the_url_the_config_file_sets(
    file: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    verb: list[str],
    typed: str,
) -> None:
    """The prompt said "blank for none", and the check sent a typed key to the global URL."""
    paths.global_config_path().write_text(_GLOBAL)
    _answer(monkeypatch, "work", "", "https://global.example/v1", "")
    read = mock.Mock(return_value=typed)
    monkeypatch.setattr(common, "read_secret", read)
    probe = mock.Mock(return_value=cache.KeyProbeResult(ok=True, status="ok", detail="1 model"))
    monkeypatch.setattr(cache, "probe_provider_key", probe)
    assert cli_entry.main(["--config", str(file), *verb]) == 0
    read.assert_called_once_with(
        "API key for work (input masked, blank keeps the key from CST_FILE_KEY): "
    )
    kept = "No key entered; the key from CST_FILE_KEY stays in use."
    assert (kept in capsys.readouterr().out) is not bool(typed)
    sent = [(call.args[0].base_url, call.args[1]) for call in probe.call_args_list]
    assert sent == ([("https://file.example/v1", "sk-typed")] if typed else [])


def test_logout_reads_the_backend_the_config_file_sets(
    file: pathlib.Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """`--logout` of a Claude Code entry only FILE holds said "No stored credentials"."""
    file.write_text('[providers.cc]\nbackend = "claude_code"\n')
    assert cli_entry.main(["--config", str(file), "connect", "cc", "--logout"]) == 2
    shown = capsys.readouterr()
    assert "`claude auth logout` signs out" in shown.err and not shown.out


@pytest.mark.parametrize(
    ("contradicts", "answers", "rc", "reason"),
    [
        pytest.param(
            '[providers.work]\nservice_tier = "flex"\n',
            ["anthropic", "https://models.example"],
            2,
            "providers.work.service_tier: Extra inputs are not permitted",
            id="the provider",
        ),
        pytest.param(
            '[models.default]\neffort = "high"\ntemperature = 0.3\n',
            ["anthropic", "https://models.example", "none", "claude-x"],
            0,
            "models.default.temperature = 0.3",
            id="the default model",
        ),
    ],
)
def test_connect_writes_no_setting_the_config_file_contradicts(
    file: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    contradicts: str,
    answers: list[str],
    rc: int,
    reason: str,
) -> None:
    """Checked against the other files alone, the setting landed and FILE stopped loading."""
    file.write_text(contradicts)
    monkeypatch.setattr("sys.stdin.isatty", lambda: True)
    monkeypatch.setattr("sys.stdout.isatty", lambda: True)
    monkeypatch.setattr(model, "_models_for", mock.Mock(return_value=[]))
    _answer(monkeypatch, *answers)
    assert cli_entry.main(["--config", str(file), "connect", "work"]) == rc
    err = capsys.readouterr().err
    assert "REFUSING:" in err and reason in err
    config = paths.global_config_path()
    written = tomllib.loads(config.read_text()) if config.exists() else {}
    assert "models" not in written and ("providers" in written) is (rc == 0)


@pytest.mark.parametrize(
    "second",
    [
        '[models.worker]\nmodel = "two/m"\n',
        '[review]\nreviewers = [{ focus = "tests", model = "two/m" }]\n',
    ],
    ids=["a role", "a reviewer"],
)
def test_acp_connect_adds_the_providers_a_config_file_wants_one_by_one(
    file: pathlib.Path, monkeypatch: pytest.MonkeyPatch, second: str
) -> None:
    """Each of two missing providers was refused, because FILE still wanted the other one."""
    file.write_text(f'[models.default]\nmodel = "one/m"\n{second}')
    monkeypatch.setattr(common, "read_secret", mock.Mock(return_value="sk-typed"))
    probe = mock.Mock(return_value=cache.KeyProbeResult(ok=True, status="ok", detail="1 model"))
    monkeypatch.setattr(cache, "probe_provider_key", probe)
    codes = []
    for name in ("one", "two"):
        _answer(monkeypatch, name, "openai", f"https://{name}.example/v1", "")
        codes.append(cli_entry.main(["--config", str(file), "acp", "connect"]))
    # The first leaves a config that does not load yet, and `acp connect` says so.
    assert codes == [2, 0]
    assert sorted(_providers()) == ["one", "two"]
    loaded = layer.load_effective(pathlib.Path.cwd(), (file,)).config
    assert sorted(loaded.providers) == ["one", "two"]


def test_a_write_that_breaks_a_config_file_that_loaded_is_refused(
    file: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """FILE's temperature rules out the first provider's format, which no later write mends."""
    file.write_text('[models.default]\nmodel = "one/m"\ntemperature = 0.3\n')
    _answer(monkeypatch, "one", "claude_code")
    assert cli_entry.main(["--config", str(file), "acp", "connect"]) == 2
    assert "models.default.temperature = 0.3" in capsys.readouterr().err
    assert not paths.global_config_path().exists()


@pytest.mark.parametrize(
    ("answers", "key"),
    [
        (("one", "openai", "https://one.example/v1"), ""),
        (("one", "openai", "https://one.example/v1"), "sk-typed"),
        (("one", "chatgpt", ""), ""),
    ],
    ids=["no key", "unchecked key", "sign-in"],
)
def test_a_config_file_that_does_not_load_is_named_in_the_check_to_run(
    file: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    answers: tuple[str, ...],
    key: str,
) -> None:
    """`agent6 check config` reads no --config file, so it found nothing wrong."""
    fine, broken = file.with_name("fine.toml"), file.with_name("my file.toml")
    fine.write_text("[budget]\nmax_usd = 1.0\n")
    broken.write_text("[budget]\nbogus_key = 1\n")
    _answer(monkeypatch, *answers)
    monkeypatch.setattr(common, "read_secret", mock.Mock(return_value=key))
    flags = ["--config", fine.name, "--config", broken.name]
    assert cli_entry.main([*flags, "acp", "connect"]) == 2
    shown = capsys.readouterr()
    commands = re.findall(r"`(agent6 [^`]*check config)`", shown.out + shown.err)
    # `acp connect` names it once more when it checks the default model at its end.
    assert commands == ["agent6 --config fine.toml --config 'my file.toml' check config"] * (
        1 if "chatgpt" in answers else 2
    )
    assert cli_entry.main(shlex.split(commands[0])[1:]) == 1
    assert "budget.bogus_key" in capsys.readouterr().out


@_VERBS
def test_a_typed_url_the_config_file_overrides_says_which_runs_ignore_it(
    file: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    verb: list[str],
) -> None:
    """The note said "a run here keeps reading it", and one without the flag does not."""
    _answer(monkeypatch, "work", "", "https://typed.example/v1", "")
    monkeypatch.setattr(common, "read_secret", mock.Mock(return_value=""))
    assert cli_entry.main(["--config", str(file), *verb]) == 0
    assert (
        f"  note: --config {file} sets base_url = https://file.example/v1, above the global config"
        " this command writes; a run with that flag keeps reading it.\n"
    ) in capsys.readouterr().out


def test_without_the_flag_connect_reads_the_other_files_alone(
    file: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """FILE in the directory and not on the command line changes no prompt and no write."""
    paths.global_config_path().write_text(_GLOBAL)
    asked = _answer(monkeypatch, "", "", "")
    read = mock.Mock(return_value="")
    monkeypatch.setattr(common, "read_secret", read)
    assert cli_entry.main(["connect", "work"]) == 0
    assert asked.call_args_list[:2] == [
        mock.call(f"Backend for 'work' ({_BACKENDS}) [openai]: "),
        mock.call("Base URL [https://global.example/v1]: "),
    ]
    read.assert_called_once_with("API key for work (input masked, blank for none): ")
    assert paths.global_config_path().read_text() == _GLOBAL
    assert "already holds these values" in capsys.readouterr().out

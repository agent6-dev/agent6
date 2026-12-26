# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""runs.manifest: the typed SessionManifest reader.

Every failure shape (missing, unreadable, corrupt JSON, torn UTF-8, non-object) degrades through the
typed ManifestError; every older session dir (old ``version: 1`` shapes, the pre-v2 flat merged_*
keys, a placement with a parent's facts) still parses for rendering; and the fork/resume
``session_mode`` gate refuses an unknown mode rather than falling open to write access.
"""

from __future__ import annotations

import json
import pathlib

import pydantic
import pytest

from agent6 import kinds
from agent6.sessions import manifest as sessions_manifest

_DATA = pathlib.Path(__file__).parent / "data"


def _write(session_dir: pathlib.Path, payload: object) -> None:
    (session_dir / "manifest.json").write_text(json.dumps(payload), encoding="utf-8")


def test_reads_a_valid_manifest(tmp_path: pathlib.Path) -> None:
    _write(tmp_path, {"session_id": "r-1", "mode": "plan", "base_sha": "abc"})
    m = sessions_manifest.read_manifest(tmp_path)
    assert m.session_id == "r-1"
    assert m.mode == "plan"
    assert m.base_sha == "abc"


def test_missing_fields_default_so_any_old_dir_renders(tmp_path: pathlib.Path) -> None:
    # An almost-empty manifest still parses: every field defaults.
    _write(tmp_path, {})
    m = sessions_manifest.read_manifest(tmp_path)
    assert m.version == sessions_manifest.MANIFEST_VERSION
    # mode has NO default: it is the privilege gate's input (see the
    # fall-open test below), so an absent key stays absent.
    assert m.mode == ""
    assert m.run_branch is None
    assert m.models.driver is None
    assert m.merged is None and m.placement is None


def test_legacy_version_1_and_missing_profile(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # An older record under a newer build: version 1 of 2, harness without `preset`.
    monkeypatch.setattr(sessions_manifest, "MANIFEST_VERSION", 2)
    _write(
        tmp_path,
        {
            "version": 1,
            "mode": "run",
            "user_task": "do a thing",
            "harness": {"critic": "off"},
        },
    )
    m = sessions_manifest.read_manifest(tmp_path)
    assert m.version == 1
    assert m.user_task == "do a thing"
    assert m.harness.preset == "none"


def test_unknown_keys_are_dropped_never_folded(tmp_path: pathlib.Path) -> None:
    """Superseded or foreign merge keys are ignored, not converted.

    A manifest carrying only flat merged_* keys reads as unmerged, the safe direction.
    """
    _write(
        tmp_path,
        {"run_branch": "agent6/r", "merged_into": "main", "merged_sha": "abc123", "merged_ts": "t"},
    )
    m = sessions_manifest.read_manifest(tmp_path)
    assert m.merged is None
    assert m.run_branch == "agent6/r"


def test_child_placement_keeps_rank_and_group_only(tmp_path: pathlib.Path) -> None:
    """A child keeps its group reference and drops facts owned by the parent."""
    _write(
        tmp_path,
        {"placement": {"group": "fan", "rank": 1, "of": 2, "winner": True, "ranked_by": "judge"}},
    )
    m = sessions_manifest.read_manifest(tmp_path)
    assert m.placement is not None
    assert m.placement.rank == 1 and m.placement.winner is True
    assert m.placement.group == "fan"
    assert set(m.placement.model_dump()) == {"group", "rank", "of", "winner"}


def test_an_older_child_lineage_with_config_notes_still_loads(tmp_path: pathlib.Path) -> None:
    """An older child's manifest holds `parallel.config_notes`; it loads with its lineage."""
    _write(
        tmp_path,
        {"parallel": {"group": "fan", "number": 1, "parent": "co", "config_notes": ["n"]}},
    )
    lineage = sessions_manifest.read_manifest(tmp_path).parallel
    assert lineage is not None
    assert (lineage.group, lineage.number, lineage.parent) == ("fan", 1, "co")


def test_session_mode_accepts_the_two_known_modes(tmp_path: pathlib.Path) -> None:
    for mode in ("run", "plan"):
        _write(tmp_path, {"mode": mode})
        assert sessions_manifest.read_manifest(tmp_path).session_mode() == mode


def test_session_mode_refuses_an_unknown_mode(tmp_path: pathlib.Path) -> None:
    # The security gate: a damaged mode must NOT silently fall open to write
    # ("run") access; session_mode refuses loudly. Rendering still reads it raw.
    _write(tmp_path, {"mode": "wat"})
    m = sessions_manifest.read_manifest(tmp_path)
    assert m.mode == "wat"  # lenient render read
    with pytest.raises(sessions_manifest.ManifestError, match="unknown session mode"):
        m.session_mode()


def test_missing_manifest_raises(tmp_path: pathlib.Path) -> None:
    with pytest.raises(sessions_manifest.ManifestError):
        sessions_manifest.read_manifest(tmp_path)


def test_unreadable_manifest_raises(tmp_path: pathlib.Path) -> None:
    # manifest.json as a directory: read_text raises IsADirectoryError (an
    # OSError) regardless of uid, unlike a chmod-000 probe that root ignores.
    (tmp_path / "manifest.json").mkdir()
    with pytest.raises(sessions_manifest.ManifestError):
        sessions_manifest.read_manifest(tmp_path)


def test_corrupt_json_raises(tmp_path: pathlib.Path) -> None:
    (tmp_path / "manifest.json").write_text("{not json", encoding="utf-8")
    with pytest.raises(sessions_manifest.ManifestError):
        sessions_manifest.read_manifest(tmp_path)


def test_torn_utf8_raises(tmp_path: pathlib.Path) -> None:
    # A torn multibyte write is a UnicodeDecodeError (a ValueError), which the
    # reader folds into the same typed error instead of leaking it.
    (tmp_path / "manifest.json").write_bytes(b'{"session_id": "\x80')
    with pytest.raises(sessions_manifest.ManifestError):
        sessions_manifest.read_manifest(tmp_path)


def test_non_object_manifest_raises(tmp_path: pathlib.Path) -> None:
    for bad in ("[]", "null", '"x"', "3"):
        (tmp_path / "manifest.json").write_text(bad, encoding="utf-8")
        with pytest.raises(sessions_manifest.ManifestError, match="not a JSON object"):
            sessions_manifest.read_manifest(tmp_path)


def test_write_manifest_bytes_fresh(tmp_path: pathlib.Path) -> None:
    # Byte pin of the writer's emitted JSON (the read side is pinned above; this
    # pins the EXACT bytes write_manifest lands on disk: key set, key order,
    # indent, null shape, trailing newline). A fresh run: no fork/merge/compare.
    from agent6.app import stamps

    m = sessions_manifest.SessionManifest(
        agent6_version="0.1.0",
        session_id="r-fresh01",
        mode="run",
        start_ts="2026-07-16T00:00:00.000000+00:00",
        user_task="add a feature",
        base_sha="0" * 40,
        base_branch="master",
        run_branch="agent6/r-fresh01",
        models=sessions_manifest.ModelsBrief(
            driver_role="worker",
            driver=sessions_manifest.ModelBrief(provider="anthropic", model="claude-x"),
            reviewer=sessions_manifest.ModelBrief(provider="anthropic", model="claude-y"),
        ),
        harness=sessions_manifest.HarnessStamp(review_when="off", preset="strict"),
    )
    path = tmp_path / "manifest.json"
    stamps.write_manifest(path, m)
    assert path.read_text(encoding="utf-8") == (_DATA / "golden_manifest_fresh.json").read_text(
        encoding="utf-8"
    )


def test_write_manifest_bytes_stamped_child(tmp_path: pathlib.Path) -> None:
    # Byte pin of a fully-stamped child: fork lineage + merge stamp +
    # parallel lineage + placement, so every optional nested stamp's serialized
    # shape is frozen, not just the fresh subset.
    from agent6.app import stamps

    m = sessions_manifest.SessionManifest(
        agent6_version="0.1.0",
        session_id="r-child02",
        mode="run",
        start_ts="2026-07-16T00:00:00.000000+00:00",
        user_task="child",
        base_sha="1" * 40,
        base_branch="master",
        run_branch="agent6/r-child02",
        models=sessions_manifest.ModelsBrief(
            driver_role="worker",
            driver=sessions_manifest.ModelBrief(provider="openai", model="gpt-z"),
        ),
        harness=sessions_manifest.HarnessStamp(review_when="on", preset="none"),
        parked=sessions_manifest.ParkedStamp(
            task="Apply the skill below.\n\nchild",
            operator_task="child",
            reason="checkout busy",
            pins=("Keep the API.",),
            standing="Hunt for defects",
            parallel=(
                sessions_manifest.ParkedParallel(spec="2", task="Apply the skill below.\n\nchild"),
            ),
        ),
        forked_from_session_id="r-parent",
        forked_from_turn=7,
        forked_from_sha="2" * 40,
        forked_from_journal_size=4096,
        merged=sessions_manifest.MergeStamp(
            into="master",
            sha="3" * 40,
            ts="2026-07-16T01:00:00.000000+00:00",
            tip="4" * 40,
        ),
        parallel=sessions_manifest.ParallelLineage(group="p-abc", number=1, parent="p-abc"),
        placement=sessions_manifest.PlacementStamp(
            rank=1,
            of=3,
            winner=True,
            group="p-abc",
        ),
    )
    path = tmp_path / "manifest.json"
    stamps.write_manifest(path, m)
    golden = (_DATA / "golden_manifest_stamped.json").read_text(encoding="utf-8")
    assert path.read_text(encoding="utf-8") == golden
    # The pinned bytes round-trip back to an equal model (writer <-> reader).
    assert sessions_manifest.read_manifest(tmp_path) == m


def test_reading_a_newer_manifest_is_refused(tmp_path: pathlib.Path) -> None:
    """A manifest a newer agent6 wrote refuses to read, naming both versions and the upgrade.

    `extra="ignore"` read it as a plain older record, so a dead worker read "dead (worker
    exited without finishing)" and a stamp would have silently downgraded the record.
    """
    _write(
        tmp_path,
        {
            "version": sessions_manifest.MANIFEST_VERSION + 1,
            "agent6_version": "99.0.0",
            "session_id": "r-1",
            "future_key": {"x": 1},
        },
    )
    newer = sessions_manifest.MANIFEST_VERSION + 1
    with pytest.raises(
        sessions_manifest.ManifestError,
        match=f"newer record: upgrade agent6 .manifest version {newer} from agent6 99.0.0;"
        f" this agent6 reads version {sessions_manifest.MANIFEST_VERSION}.",
    ):
        sessions_manifest.read_manifest(tmp_path)
    # Untouched on disk: the newer record keeps its version AND its keys.
    on_disk = json.loads((tmp_path / "manifest.json").read_text(encoding="utf-8"))
    assert on_disk["version"] == sessions_manifest.MANIFEST_VERSION + 1
    assert on_disk["future_key"] == {"x": 1}


@pytest.mark.parametrize(
    ("writer", "note"),
    [
        (
            "0.0.44",
            "older record (manifest version 15 from agent6 0.0.44; this agent6 reads version 0)",
        ),
        (
            "",
            "record in another format (manifest version 15 from agent6 unknown;"
            " this agent6 reads version 0)",
        ),
    ],
    ids=["older-agent6", "unknown-agent6"],
)
def test_a_manifest_from_before_the_version_reset_reads_older(
    tmp_path: pathlib.Path, writer: str, note: str
) -> None:
    """A version-15 record from agent6 0.0.44 read "newer record: upgrade agent6"."""
    _write(tmp_path, {"version": 15, "agent6_version": writer, "session_id": "r-1"})
    with pytest.raises(sessions_manifest.ManifestError) as raised:
        sessions_manifest.read_manifest(tmp_path)
    assert str(raised.value) == note


def test_a_manifest_that_fails_validation_names_each_key_and_its_fault(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The reason was pydantic's report: four lines a fault, with its type, value and a link."""
    _write(tmp_path, {"base_sha": 5, "models": {"driver": {"effort": 5}}})
    with pytest.raises(sessions_manifest.ManifestError) as raised:
        sessions_manifest.read_manifest(tmp_path)
    fault = "Input should be a valid string"
    assert str(raised.value) == f"base_sha: {fault}; models.driver.effort: {fault}"

    def whole_record(_data: object) -> object:
        raise pydantic.ValidationError.from_exception_data(
            "SessionManifest", [{"type": "missing", "loc": (), "input": {}}]
        )

    monkeypatch.setattr(sessions_manifest.SessionManifest, "model_validate", whole_record)
    with pytest.raises(sessions_manifest.ManifestError) as raised:
        sessions_manifest.read_manifest(tmp_path)
    assert str(raised.value) == "Field required"


def test_rewriting_an_older_manifest_upgrades_it(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A stamp rewrite of an older manifest upgrades the version claim to the shape it wrote."""
    from agent6.app import stamps

    monkeypatch.setattr(sessions_manifest, "MANIFEST_VERSION", 2)
    _write(tmp_path, {"version": 1, "session_id": "r-old"})
    stamps.write_manifest(tmp_path / "manifest.json", sessions_manifest.read_manifest(tmp_path))
    on_disk = json.loads((tmp_path / "manifest.json").read_text(encoding="utf-8"))
    assert on_disk["version"] == sessions_manifest.MANIFEST_VERSION
    assert on_disk["session_id"] == "r-old"


def test_merge_and_child_stamps_survive_a_newer_manifest(tmp_path: pathlib.Path) -> None:
    """Both rewrite paths degrade on a manifest they may not rewrite, and the child reports it."""
    from agent6.app import merge
    from agent6.app.parallel import results as parallel_results
    from agent6.sessions import layout as sessions_layout

    session_dir = tmp_path / "sessions" / "runs" / "r-newer"
    session_dir.mkdir(parents=True)
    payload = {
        "version": sessions_manifest.MANIFEST_VERSION + 1,
        "session_id": "r-newer",
        "future_key": 1,
    }
    _write(session_dir, payload)

    layout = sessions_layout.SessionLayout(state_dir=tmp_path, session_id="r-newer")
    merge.record_merge_in_manifest(layout, merged_into="main", merged_sha="abc123")
    assert json.loads((session_dir / "manifest.json").read_text(encoding="utf-8")) == payload

    err = parallel_results.stamp(session_dir, number=2)
    assert err is not None and f"version {sessions_manifest.MANIFEST_VERSION + 1}" in err
    assert json.loads((session_dir / "manifest.json").read_text(encoding="utf-8")) == payload


def test_plan_run_stamps_the_planner_as_its_driver(tmp_path: pathlib.Path) -> None:
    """`sessions show` reads one field for "the model that drove this run".

    Reading the worker unconditionally, a plan run (driven by the planner) displays a model that
    never ran, disagreeing with both the web (which reads the role events) and its own cost block.
    """
    from agent6.app import stamps
    from agent6.config import model as config_model
    from agent6.sessions import layout as sessions_layout

    cfg = config_model.Config.model_validate(
        {
            "providers": {"anthropic": {"backend": "anthropic"}},
            "models": {
                "worker": {"model": "anthropic/worker-model"},
                "planner": {"model": "anthropic/planner-model"},
            },
        }
    )
    for mode, expected in (("plan", "planner-model"), ("run", "worker-model")):
        layout = sessions_layout.SessionLayout(state_dir=tmp_path / mode, session_id="r")
        layout.ensure()
        stamps.write_session_manifest(
            layout,
            session_id="r",
            user_task="t",
            base_sha="",
            base_branch="main",
            run_branch=None,
            cfg=cfg,
            mode=mode,
        )
        driver = sessions_manifest.read_manifest(layout.session_dir).models.driver
        assert driver is not None and driver.model == expected


def test_write_session_manifest_stores_the_operators_words(tmp_path: pathlib.Path) -> None:
    """`user_task` is the operator's words, not the composed prompt.

    `run --skill` and `--from` prepend a skill block and a digest to the engine's task, and the
    composed prompt reached every listing as the task.
    """
    from agent6 import task_text
    from agent6.app import stamps
    from agent6.config import model as config_model
    from agent6.sessions import layout as sessions_layout

    words = "fix the parser " * 20  # past the event's 200-char clip
    composed = (
        f'{task_text.SKILLS_PREAMBLE}\n<skill name="tidy">be tidy</skill>\n---\n'
        f'<prior-run id="r-earlier">what it found</prior-run>\n\n{words}'
    )
    layout = sessions_layout.SessionLayout(state_dir=tmp_path, session_id="r-words")
    layout.ensure()
    stamps.write_session_manifest(
        layout,
        session_id="r-words",
        user_task=composed,
        base_sha="",
        base_branch="main",
        run_branch=None,
        cfg=config_model.Config(),
        mode="run",
    )
    assert sessions_manifest.read_manifest(layout.session_dir).user_task == words.strip()


def test_a_manifest_with_no_mode_key_does_not_fall_open_to_run(tmp_path: pathlib.Path) -> None:
    """A manifest with no mode key is refused, like an unknown mode value.

    The field defaulted to "run", so a manifest that lost its mode resumed or forked with the
    write-tool surface, the escalation session_mode exists to stop.
    """
    _write(tmp_path, {"version": 0, "session_id": "r", "user_task": "t"})
    m = sessions_manifest.read_manifest(tmp_path)
    with pytest.raises(sessions_manifest.ManifestError, match="unknown session mode"):
        m.session_mode()


def test_a_plan_manifest_still_gates_as_plan(tmp_path: pathlib.Path) -> None:
    for mode in ("run", "plan"):
        _write(tmp_path, {"version": 0, "mode": mode})
        assert sessions_manifest.read_manifest(tmp_path).session_mode() == mode


def test_the_gate_is_pinned_with_where_it_came_from(tmp_path: pathlib.Path) -> None:
    """A run records the verify gate it is judged by and its origin.

    A later edit to the file an inferred gate came from cannot move it, and any surface can say
    whether an operator or the repo chose it.
    """
    from agent6.app import stamps

    (tmp_path / "manifest.json").write_text(
        json.dumps({"version": 0, "mode": "run", "session_id": "r"}), encoding="utf-8"
    )
    assert (
        sessions_manifest.read_manifest(tmp_path).harness.gate.source == ""
    )  # gateless until pinned
    stamps.stamp_verify_gate(
        tmp_path, sessions_manifest.GateStamp(command=("uv", "run", "pytest"), source="inferred")
    )
    wf = sessions_manifest.read_manifest(tmp_path).harness
    assert wf.gate.command == ("uv", "run", "pytest")
    assert wf.gate.source == "inferred"
    # Re-stamping is what adoption does; it must not disturb the rest.
    assert sessions_manifest.read_manifest(tmp_path).mode == "run"


def test_a_known_mode_is_never_reported_as_an_unknown_one(tmp_path: pathlib.Path) -> None:
    """Known non-resumable modes are not reported as unknown modes."""
    from agent6 import kinds

    for name, kind in kinds.SESSION_KINDS.items():
        session_dir = tmp_path / name
        session_dir.mkdir()
        _write(session_dir, {"mode": name})
        manifest = sessions_manifest.read_manifest(session_dir)
        if kind.resumable:
            assert manifest.session_mode() == name
            continue
        with pytest.raises(sessions_manifest.ManifestError, match="not resumable"):
            manifest.session_mode()


def test_each_mode_gets_its_own_tool_surface() -> None:
    """Read off the record, not re-derived per call site."""
    from agent6 import kinds
    from agent6.tools import schema

    assert schema.mode_tools("machine").extras == schema.MACHINE_EXTRA_TOOLS
    assert schema.mode_tools("read_only").extras == schema.MACHINE_EXTRA_TOOLS
    assert schema.mode_tools("ask").extras == schema.ASK_EXTRA_TOOLS
    for name, kind in kinds.SESSION_KINDS.items():
        names = schema.mode_tools(name).names
        assert ("apply_edit" in names) is kind.edits, name
        assert ("run_command" in names) is kind.runs_commands, name
    with pytest.raises(kinds.UnknownSessionKindError):
        schema.mode_tools("wat")


def test_an_execution_stamps_the_preset_it_runs_under(tmp_path: pathlib.Path) -> None:
    """The config names a preset too; the record takes the applied one with what named it."""
    from agent6.app import stamps
    from agent6.config import model as config_model

    _write(
        tmp_path,
        {
            "version": sessions_manifest.MANIFEST_VERSION,
            "session_id": "executions-preset-A1",
            "mode": "run",
            "harness": {"preset": "old", "preset_source": "global"},
        },
    )

    cfg = config_model.Config.model_validate({"agent6": {"preset": "new"}})
    stamps.stamp_execution(tmp_path, cfg, "run", "full")
    kept = sessions_manifest.read_manifest(tmp_path).harness.ranked_preset
    assert kept == kinds.RankedPreset("old", "global")
    applied = kinds.RankedPreset("new", "flag")
    stamps.stamp_execution(tmp_path, cfg, "run", "full", preset=applied)
    assert sessions_manifest.read_manifest(tmp_path).harness.ranked_preset == applied


def test_a_execution_restamps_the_models_and_policy_it_runs_under(tmp_path: pathlib.Path) -> None:
    """The sandbox and model stamps describe this execution, not execution 1.

    Written once at run start, `agent6 exec` joined a recorded unsandboxed policy against a
    jailed agent, and every policy surface named a model another one answered for.
    """
    from agent6.app import stamps
    from agent6.config import model as config_model

    _write(
        tmp_path,
        {
            "version": sessions_manifest.MANIFEST_VERSION,
            "session_id": "executions-run-A1",
            "mode": "run",
            "user_task": "t",
            "models": {"driver": {"provider": "openai", "model": "old-model"}},
            "policy": {"run_commands": "allow", "isolation": "none", "network": "auto"},
        },
    )
    cfg = config_model.Config.model_validate(
        {
            "models": {"worker": {"model": "anthropic/new-model"}},
            "sandbox": {"run_commands": "ask"},
            "git": {"commit_per_turn": False},
        }
    )

    stamps.stamp_execution(tmp_path, cfg, "run", "full")

    m = sessions_manifest.read_manifest(tmp_path)
    assert m.policy.isolation == "full"
    assert m.policy.run_commands == "ask"
    assert m.policy.commit_per_turn is False
    assert m.models.driver is not None and m.models.driver.model == "new-model"


def test_the_stamp_records_the_network_the_commands_join(tmp_path: pathlib.Path) -> None:
    """`sandbox.network = "auto"` is a rule, not a network: the stamp holds what it resolved to.

    `agent6 exec` joins the recorded network and every header names it, so a stamp of `auto`
    would make both guess from today's config.
    """
    from agent6.app import stamps
    from agent6.config import model as config_model
    from agent6.sessions import layout as sessions_layout

    cfg = config_model.Config.model_validate({"sandbox": {"network": "auto"}})
    layout = sessions_layout.SessionLayout(state_dir=tmp_path, session_id="runs-net-AAAAAA")
    layout.ensure()
    stamps.write_session_manifest(
        layout,
        session_id=layout.session_id,
        user_task="t",
        base_sha="0" * 40,
        base_branch="main",
        run_branch=None,
        cfg=cfg,
        isolation="partial",
    )
    assert sessions_manifest.read_manifest(layout.session_dir).policy.network == "host"

    stamps.stamp_execution(layout.session_dir, cfg, "run", "full")
    assert sessions_manifest.read_manifest(layout.session_dir).policy.network == "session"

    # A parent stamps no level, so it knows no network either.
    stamps.stamp_execution(layout.session_dir, cfg, "run", "")
    assert sessions_manifest.read_manifest(layout.session_dir).policy.network == ""


def test_write_manifest_bytes_parent(tmp_path: pathlib.Path) -> None:
    """The parent golden pins group facts without a child placement."""
    from agent6.app import stamps

    m = sessions_manifest.SessionManifest(
        session_id="fan",
        mode="run",
        comparison=sessions_manifest.ComparisonStamp(
            group="fan",
            ranking=("fan-l2", "fan-l1"),
            ranked_by="judge",
            rationale="covers the edge case",
            judge_cost_usd=0.0123,
            judge_cost_partial=True,
        ),
    )
    path = tmp_path / "manifest.json"
    stamps.write_manifest(path, m)
    assert path.read_text(encoding="utf-8") == (_DATA / "golden_manifest_parent.json").read_text(
        encoding="utf-8"
    )
    assert sessions_manifest.read_manifest(tmp_path) == m

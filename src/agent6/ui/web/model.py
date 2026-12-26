# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""Build the web UI's JSON payloads.

Every payload comes from the shared read side (the viewmodel folds, the config
layer, the machine spec and journal), with no HTTP or threads, so the run and
machine snapshots are the same dicts `agent6 attach --json` prints.
"""

from __future__ import annotations

import dataclasses
import json
import pathlib
import re
from collections.abc import Callable
from typing import Any

from agent6 import errors, paths
from agent6.app import confine, merge_plan, worktrees
from agent6.app.machine import listing as machine_listing
from agent6.config import io, layer, layer_data, layer_presets, validation, write, write_entries
from agent6.models import choices
from agent6.sessions import layout, manifest, process
from agent6.ui import path_completion, spawn
from agent6.ui.web import diff_highlight
from agent6.vcs.git import history as git_history
from agent6.vcs.git import tree_read
from agent6.viewmodel import (
    config_view,
    fork_history,
    format,
    listing,
    tail,
    transcript,
    transcript_style,
)
from agent6.viewmodel.machine import logs as machine_logs
from agent6.viewmodel.machine import state as machine_state
from agent6.viewmodel.session import patches
from agent6.viewmodel.session import state as session_state
from agent6.viewmodel.session import status as session_status
from agent6.viewmodel.session import view as session_view


def session_dir_for(cwd: pathlib.Path, session_id: str) -> pathlib.Path | None:
    """Locate a session dir by its exact id across the hub buckets.

    Husks are skipped so an orphaned dir cannot shadow a real session of the same id.

    Args:
        cwd: The repository.
        session_id: The full id from the hub payload.

    Returns:
        The session dir, or None for an unsafe id, a missing session or an id in two buckets.
    """
    if not layout.is_safe_session_id(session_id):
        return None
    found: pathlib.Path | None = None
    for sub in layout.HUB_BUCKETS:
        d = layout.bucket_dir(paths.state_dir(cwd), sub) / session_id
        if d.is_dir() and not listing.is_session_husk(d):
            if found is not None:
                return None
            found = d
    return found


def machine_dir_for(cwd: pathlib.Path, name: str) -> pathlib.Path | None:
    """Return a machine instance's dir by name, or None for an unsafe or unknown name."""
    if not layout.is_safe_session_id(name):
        return None
    d = layout.machines_root(paths.state_dir(cwd)) / name
    return d if d.is_dir() else None


def draft_dir_for(cwd: pathlib.Path, name: str) -> pathlib.Path | None:
    """Return a `machine create` draft's dir by name, or None when there is none.

    The draft's logs.jsonl is the authoring agent's run-style log, watched through
    the run endpoints.

    Args:
        cwd: The repository.
        name: The draft's dir name.

    Returns:
        The draft's dir, or None for an unsafe name, a missing draft or one that never
        started.
    """
    if not layout.is_safe_session_id(name):
        return None
    d = layout.bucket_dir(paths.state_dir(cwd), "machines") / name
    return d if d.is_dir() and not listing.is_session_husk(d) else None


def draft_workspace(
    cwd: pathlib.Path, name: str, config_paths: tuple[pathlib.Path, ...]
) -> pathlib.Path | None:
    """Return the workspace a `machine create` draft commits in, or None once it is gone.

    The workspace is a repository of its own beside the children's working
    trees; publishing the draft removes it.

    Args:
        cwd: The repository.
        name: The draft's dir name.
        config_paths: The `--config` files in command-line order.

    Returns:
        The workspace, or None once it is gone or when the config does not load.
    """
    try:
        cfg = layer.load_effective(cwd, config_paths).config
    except validation.ConfigError:
        return None
    workspace = worktrees.child_worktree_root(cfg, cwd, name)
    return workspace if (workspace / ".git").exists() else None


def draft_commit_diff_payload(
    workspace: pathlib.Path, session_dir: pathlib.Path, sha: str, *, cumulative: bool
) -> tuple[dict[str, Any] | None, str]:
    """Return the patch one draft commit introduced, or the whole bundle as of that commit.

    A draft starts from the empty tree, so the cumulative patch is the bundle so far.

    Args:
        workspace: The draft's workspace.
        session_dir: The draft's journal directory.
        sha: The commit sha; "" selects the latest journaled commit.
        cumulative: Whole bundle instead of the one commit.

    Returns:
        The payload and "", or None and the reason.
    """
    if not sha:
        commits = session_state.fold_session(
            tail.tail_events(session_dir / layout.LOGS_NAME, follow=False)
        ).commits
        if not commits:
            return None, "no commit yet"
        sha = commits[-1].sha
    return _diff_payload(
        workspace,
        sha,
        base="",
        cumulative=cumulative,
        miss="not a commit of this draft",
    )


def _diff_payload(
    repo: pathlib.Path,
    sha: str,
    *,
    base: str,
    cumulative: bool,
    miss: str,
    session_dir: pathlib.Path | None = None,
) -> tuple[dict[str, Any] | None, str]:
    """Return one commit's patch, or the chain `base..sha` when cumulative.

    Attributes:
        patch: The unified patch for the selected commit or chain.
        old_spans: Base paths to per-line [start, end, class] spans in UTF-16 units.
            Line 1 is index 0; undisplayed lines and unhighlighted sides are empty.
        new_spans: Head paths to per-line [start, end, class] spans in UTF-16 units.
            Line 1 is index 0; undisplayed lines and unhighlighted sides are empty.

        cumulative: Whether the patch covers the chain rather than one commit.

    Args:
        repo: The repository.
        sha: The commit sha.
        base: The chain's base; "" where the chain started with no commit, at the empty tree.
        cumulative: The chain instead of the one commit.
        miss: The reason to give when the sha has no diff.
        session_dir: Where to look for a recorded failure, absent for a draft.

    Returns:
        The payload (saying which it holds) and "", or None and the reason.
    """
    # The shape of one object id, for the page's own message; git refuses an option-shaped rev.
    if not re.fullmatch(r"[0-9a-f]{7,64}", sha):
        return None, f"not a commit sha: {sha!r}"
    failure = ""
    try:
        if cumulative:
            base = base or tree_read.empty_tree(repo)
            patch = tree_read.diff_range(repo, base, sha)
        else:
            patch = tree_read.commit_diff(repo, sha)
    except (errors.GitError, OSError) as exc:
        patch = ""
        failure = f"git could not read the diff of {sha[:12]}: {exc}"
    if not patch:
        if not cumulative and session_dir and (error := patches.recorded_error(session_dir, sha)):
            return None, error
        return None, failure or f"no diff for {sha[:12]} ({miss})"
    if not cumulative:
        parents = git_history.commit_info(repo, sha).parents
        base = parents[0] if parents else tree_read.empty_tree(repo)
    old_spans, new_spans = diff_highlight.revision_spans(repo, base, sha, patch)
    return {
        "cumulative": cumulative,
        "patch": patch,
        "old_spans": old_spans,
        "new_spans": new_spans,
    }, ""


def draft_dir_paths(cwd: pathlib.Path) -> list[pathlib.Path]:
    """Return every `machine create` draft directory."""
    d = layout.bucket_dir(paths.state_dir(cwd), "machines")
    return [p for p in d.iterdir() if p.is_dir()] if d.is_dir() else []


# --- hub listing -------------------------------------------------------------


def _list_sessions(
    cwd: pathlib.Path, warn: Callable[[str], None] | None
) -> list[listing.SummaryRow]:
    """Return every session the hub lists, newest first, a group's children under its row."""
    rows, winners = listing.rows_for(cwd, listing.session_dirs(paths.state_dir(cwd)), warn=warn)
    return [listing.row_json(r, winners=winners) for r in rows]


def _machine_row(s: machine_state.MachineSummary) -> dict[str, Any]:
    """Return one machine-instance row for the hub.

    Attributes:
        name: The machine instance name.
        mtime: The latest activity time in epoch seconds.
        when: The rendered latest activity time.
        status: The machine's status word.
        status_level: The status presentation level.
        machine: The declared machine name, absent for unreadable instances.
        current: The current state, absent for unreadable instances.
        status_label: The rendered status, with its reason when it has one.

    Args:
        s: The machine summary.

    Returns:
        The machine listing row.
    """
    entry: dict[str, Any] = {
        "name": s.name,
        "mtime": s.mtime,
        "when": format.format_when(s.mtime) if s.mtime else "",
        "status": s.status,
        "status_label": format.status_label(s.status, s.reason),
        "status_level": format.status_level(s.status),
    }
    if s.status != "unreadable":
        entry["machine"] = s.machine
        entry["current"] = s.current
    return entry


def _list_drafts(cwd: pathlib.Path) -> list[listing.SummaryRow]:
    """Return the `machine create` drafts as listing rows, newest first."""
    dirs = listing.session_dirs(paths.state_dir(cwd), ("machines",))
    rows, winners = listing.rows_for(cwd, dirs)
    return [listing.row_json(r, winners=winners) for r in rows]


def list_machine_files(rows: list[machine_listing.MachineRow]) -> list[dict[str, Any]]:
    """Return the hub's machine-file rows.

    Attributes:
        path: The path accepted by machine run.
        name: The machine's name, "-" for a file that does not parse.
        file_label: The file column `agent6 machine` prints.
        [].path: The path accepted by machine run.
        [].name: The machine's name, "-" for a file that does not parse.
        [].file_label: The file column `agent6 machine` prints.
        [].actions: The available start buttons, in display order.

    Args:
        rows: Machine files joined with their instances.

    Returns:
        The machine files, by path.
    """
    return [
        {
            "path": str(row.file),
            "name": row.name,
            "file_label": row.file_label,
            "actions": list(row.start_actions),
        }
        for row in sorted(rows, key=lambda row: str(row.file))
        if row.file is not None
    ]


def model_routes_payload(
    cwd: pathlib.Path,
    config_paths: tuple[pathlib.Path, ...],
    *,
    mode: str,
    preset: str,
    model: str,
) -> dict[str, Any]:
    """Return the new-work composer's model and effort rows and USD cap.

    Attributes:
        model_rows: The model picker's rows: the config's model, the roles the operator added,
            then every provider/model.
        model_rows[].value: The role or provider/model a pick starts; empty on the first row.
        model_rows[].label: The row's text.
        effort_rows: The effort picker's rows: the one of the picked or configured model, then every
            level.
        effort_rows[].value: The effort a pick runs at; empty on the first row.
        effort_rows[].label: The row's text.
        cap_label: The USD cap and its source under the selected preset, or `config error`.

    Args:
        cwd: The repository.
        config_paths: The `--config` files in command-line order.
        mode: The session mode the rows are for.
        preset: The preset the rows and the cap are read under.
        model: The picked role or provider/model, which joins the model rows that lack it and which
            the first effort row follows.

    Returns:
        The rows and the cap's label.
    """
    models = choices.model_rows(cwd, config_paths, mode=mode, preset=preset, picked=model)
    efforts = choices.effort_rows(cwd, config_paths, mode=mode, preset=preset, model=model)
    return {
        "model_rows": [{"value": row.value, "label": row.label} for row in models],
        "effort_rows": [{"value": row.value, "label": row.label} for row in efforts],
        "cap_label": choices.cap_label(cwd, config_paths, preset),
    }


def resume_defaults_payload(
    cwd: pathlib.Path,
    config_paths: tuple[pathlib.Path, ...],
    session_dir: pathlib.Path,
    *,
    preset: str,
    model: str,
) -> dict[str, Any]:
    """Return the resume row's no-flag preset label, and its model and effort rows for its picks.

    Attributes:
        preset_label: The resume's no-flag preset label.
        model_rows: The model picker's rows: what the session recorded, the roles the operator
            added, then every provider/model.
        model_rows[].value: The role or provider/model a pick continues as; empty on the first row.
        model_rows[].label: The row's text.
        effort_rows: The effort picker's rows: the recorded one or the picked model's, then every
            level.
        effort_rows[].value: The effort a pick runs at; empty on the first row.
        effort_rows[].label: The row's text.

    Args:
        cwd: The repository.
        config_paths: Config overlays in command-line order.
        session_dir: The session directory.
        preset: The selected preset override.
        model: The selected role or provider/model override, which joins the model rows that lack it
            and which the first effort row follows.

    Returns:
        The label and the rows.
    """
    models = choices.model_rows(
        cwd, config_paths, preset=preset, picked=model, session_dir=session_dir
    )
    efforts = choices.effort_rows(
        cwd, config_paths, preset=preset, model=model, session_dir=session_dir
    )
    return {
        "preset_label": choices.resume_preset_label(cwd, config_paths, session_dir),
        "model_rows": [{"value": row.value, "label": row.label} for row in models],
        "effort_rows": [{"value": row.value, "label": row.label} for row in efforts],
    }


def merge_preview_payload(
    cwd: pathlib.Path, session_dir: pathlib.Path, config_paths: tuple[pathlib.Path, ...] = ()
) -> dict[str, Any]:
    """Return what a merge confirm states about a run before the click.

    Attributes:
        same_paths: The line naming the unmerged runs that changed paths this run changed,
            or "" when there is none.
        titles: The title of each commit the merge would write, in order, null where the
            model writes it at the merge; empty when the merge writes none.
        refusal: Why the merge cannot happen, in the merge's words without the mark of a refusal,
            or null when it can.
        resume_merge: The branch a resume merges into the run's work to resolve a conflict;
            present only on a conflict in a run with its own worktree.

    Args:
        cwd: The repository.
        session_dir: The session directory.
        config_paths: The `--config` files in command-line order.

    Returns:
        The confirm's facts.
    """
    preview = merge_plan.merge_preview(cwd, session_dir, config_paths=config_paths)
    return {
        "same_paths": merge_plan.same_paths_note(cwd, session_dir),
        "titles": preview.titles,
        "refusal": None if preview.refusal is None else spawn.capture_message(preview.refusal),
        **({"resume_merge": preview.resolve_with} if preview.resolve_with else {}),
    }


def hub_payload(
    cwd: pathlib.Path,
    config_paths: tuple[pathlib.Path, ...] = (),
    *,
    warn: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    """Return the hub: sessions, machines, drafts, machine files, presets.

    Attributes:
        sessions: Session listing rows, newest activity first.
        machines: Machine-instance listing rows.
        machine_files: The repository's and the installed machine files available to run.
        drafts: Machine-authoring session listing rows.
        presets: Available preset names.
        preset_default_label: The composer's no-flag preset label.

    Args:
        cwd: The repository.
        config_paths: Config overlays in command-line order.
        warn: Told why the sessions carry no unmerged mark; None tells no one.

    Returns:
        The hub listings and preset choices.
    """
    instances = machine_listing.machine_summaries(paths.state_dir(cwd))
    return {
        "sessions": _list_sessions(cwd, warn),
        "machines": [_machine_row(inst) for inst in instances],
        "machine_files": list_machine_files(
            machine_listing.join_machine_rows(cwd, instances, config_paths)
        ),
        "drafts": _list_drafts(cwd),
        "presets": layer_presets.available_preset_names(cwd, config_paths),
        "preset_default_label": choices.default_label(choices.default_preset(cwd, config_paths)),
    }


# --- run snapshot + conversation ----------------------------------------------


def conversation_items(
    events: list[dict[str, Any]], *, worker_dead: bool = False
) -> list[dict[str, Any]]:
    """Fold events into rendered conversation items.

    Each item carries its `kind`, the collapsed `lines` as `[text, style]` spans from
    the shared renderer, and `full` only when the expanded rendering differs.

    Attributes:
        kind: The transcript item kind.
        lines: Collapsed lines of text/style span pairs.
        full: Expanded lines of text/style span pairs, only when different from lines.
        sha: A commit item's full hash, which its line shows cut; only on a commit.

    Args:
        events: The session's events.
        worker_dead: Settle the calls still open as never returned.

    Returns:
        One entry per transcript item.
    """
    out: list[dict[str, Any]] = []
    for item in transcript.fold_transcript(events, worker_dead=worker_dead):
        collapsed = transcript_style.item_lines(item, detail="collapsed")
        expanded = transcript_style.item_lines(item, detail="expanded")
        entry: dict[str, Any] = {"kind": item.kind, "lines": collapsed}
        if expanded != collapsed:
            entry["full"] = expanded
        if item.sha:
            entry["sha"] = item.sha
        out.append(entry)
    return out


def conversation_payload(session_dir: pathlib.Path) -> dict[str, Any]:
    """Return a run's conversation and the operator's past inputs, from one read of the log.

    For a fork, both start with what it holds of its sources.

    Attributes:
        items: The folded conversation items.
        operator_inputs: The operator's past inputs for composer history.

    Args:
        session_dir: The session directory.

    Returns:
        The conversation and operator input history.
    """
    events = [row for source in fork_history.source_rows(session_dir) for row in source.rows]
    events += tail.tail_events(session_dir / layout.LOGS_NAME, follow=False)
    return {
        "items": conversation_items(events, worker_dead=not process.worker_is_alive(session_dir)),
        "operator_inputs": transcript.operator_inputs(events),
    }


def recent_conversation(session_dir: pathlib.Path) -> dict[str, str | bool]:
    """Return a child's conversation tail, including the reply in progress.

    Attributes:
        live: Whether the session is live.
        text: The tail of the last six items and the reply in progress.

    Args:
        session_dir: The session directory.

    Returns:
        The live flag and the conversation text.
    """
    events = list(tail.tail_events(session_dir / layout.LOGS_NAME, follow=False))
    state = session_state.fold_session(events)
    word, _ = session_status.status_for_session_dir(session_dir, session_view.status_facts(state))
    live = word in session_status.LIVE_STATUS_WORDS
    items = transcript.fold_transcript(events, worker_dead=not process.worker_is_alive(session_dir))
    lines = [
        "".join(text for text, _ in line)
        for item in items[-6:]
        if item.kind != "task"
        for line in transcript_style.item_lines(item, detail="collapsed")
    ]
    if live and (call := state.last_model_call) and call.in_flight and call.streamed_text:
        lines.append(call.streamed_text)
    text = "\n".join(lines)
    return {"live": live, "text": "…" + text[-1600:] if len(text) > 1600 else text}


def restate_payload(session_dir: pathlib.Path) -> dict[str, Any]:
    """Return `/restate` for the web composer, over the session's whole journal.

    Attributes:
        text: The rendered restatement of the session.

    Args:
        session_dir: The session directory.

    Returns:
        The restatement text.
    """
    events = list(tail.tail_events(session_dir / layout.LOGS_NAME, follow=False))
    return {
        "text": transcript.restate(events, worker_dead=not process.worker_is_alive(session_dir))
    }


def machine_conversation_payload(machine_dir: pathlib.Path) -> dict[str, Any]:
    """Return the conversation of the machine's newest agent-state execution, or no items.

    Attributes:
        items: The newest agent-state conversation, empty before any execution.

    Args:
        machine_dir: The machine instance directory.

    Returns:
        The newest agent-state conversation.
    """
    log = machine_logs.newest_state_log(machine_dir)
    if log is None:
        return {"items": []}
    events = list(tail.tail_events(log, follow=False))
    # The machine's worker (one pid for every state) is the one to probe.
    items = conversation_items(events, worker_dead=not process.worker_is_alive(machine_dir))
    return {"items": items}


# --- machine snapshot (structure + watch + session) -------------------------


def machine_session_snapshot(
    machine_dir: pathlib.Path,
    *,
    fold: machine_logs.NewestExecutionFold | None = None,
    config_paths: tuple[pathlib.Path, ...] = (),
) -> dict[str, Any]:
    """Return the session state of the machine's newest agent-state execution.

    The snapshot carries `state_dir` so a client echoes it when answering a prompt
    (question ids reset per state). Its `last_event_at` is a time, not an age, so the
    payload changes only when something happened.

    Attributes:
        state_dir: The agent-state execution directory to echo when answering a prompt.

    Args:
        machine_dir: The machine instance's directory.
        fold: A fold to refresh, or None to fold the newest log afresh.
        config_paths: The server's `--config` files.

    Returns:
        The wire form plus `state_dir`, or empty before any agent state has a log.
    """
    if fold is not None:
        log, state = fold.refresh(machine_dir), fold.state
    else:
        log = machine_logs.newest_state_log(machine_dir)
        state = (
            session_state.fold_session(tail.tail_events(log, follow=False))
            if log is not None
            else None
        )
    if log is None or state is None:
        return {}
    snap = session_view.session_state_as_dict(state, config_paths=config_paths)
    session_view.mark_saved_answers(snap["questions"], log.parent)
    snap["state_dir"] = log.parent.name
    return snap


# --- config ------------------------------------------------------------------


def selected_preset(cwd: pathlib.Path, config_paths: tuple[pathlib.Path, ...] = ()) -> str:
    """Return the preset the config page edits: the effective `agent6.preset`, "" for `none`.

    Args:
        cwd: The repository.
        config_paths: The `--config` files in command-line order.

    Returns:
        The preset whose `[presets.<name>]` table a page write lands in, or "".
    """
    return write.selected_preset(layer.load_effective(cwd, config_paths))


def config_payload(
    cwd: pathlib.Path, config_paths: tuple[pathlib.Path, ...] = ()
) -> dict[str, Any]:
    """Return the effective config per leaf, keyed by dotted key.

    Attributes:
        input: The value formatted for round-trip editing.
        entry: The named config entry, only for entry-table settings.
        entry.table: The entry table's dotted path.
        entry.name: The entry's name.
        entry.source: The highest config layer holding the entry.
        remove_layer: On `agent6.preset` when selected, the layer for entry and reviewer removal.

    Args:
        cwd: The repository.
        config_paths: The `--config` files in command-line order.

    Returns:
        Each leaf's display fields, round-trippable `input`, and named `entry` when present.
        Scalar entry tables get individual rows. No secret is included.
    """
    eff = layer.load_effective(cwd, config_paths)
    resolved = confine.resolved_config_values(eff.config, cwd)
    payload: dict[str, Any] = json.loads(
        config_view.render_show(eff, as_json=True, resolved=resolved)
    )
    entry_sources: dict[tuple[str, str], str] = {}
    for source in eff.layers:
        for key in layer_data.flatten_leaves(source.data):
            if entry := write_entries.entry_of(key):
                table, name = entry
                entry_sources[table.path, name] = source.source
    for key, setting in payload.items():
        if key == "agent6.preset" and (preset := write.selected_preset(eff)):
            setting["remove_layer"] = write.preset_remove_layer(cwd, preset)
        if entry := write_entries.entry_of(key):
            table, name = entry
            setting["entry"] = {
                "table": table.path,
                "name": name,
                "source": entry_sources.get((table.path, name), "default"),
            }
        value = setting["value"]
        setting["input"] = (
            ""
            if value is None
            else value
            if isinstance(value, str)
            else io.format_toml_value(value)
        )
    return payload


def path_completions(
    cwd: pathlib.Path,
    fragment: str,
    config_paths: tuple[pathlib.Path, ...] = (),
    *,
    session_dir: pathlib.Path | None = None,
) -> dict[str, Any]:
    """Return the workspace files an `@fragment` typed in a composer completes to.

    Attributes:
        paths: The first matching files, relative to the session's workspace.
        more: How many matches `paths` leaves out.
        common: The longest prefix shared by every path that starts with the fragment.

    Args:
        cwd: The repository.
        fragment: The characters typed after the `@`.
        config_paths: The `--config` files in command-line order.
        session_dir: The session the composer writes to; None for new work.

    Returns:
        The completions, as `path_completion.PathCompletions`.

    Raises:
        ConfigError: The config does not load, so the hidden paths are unknown.
    """
    root, hide = path_completion.session_workspace(cwd, config_paths, session_dir)
    return dataclasses.asdict(path_completion.complete_paths(root, hide, fragment))


def config_completions(
    cwd: pathlib.Path,
    key: str,
    config_paths: tuple[pathlib.Path, ...] = (),
    *,
    provider: str | None = None,
) -> list[str]:
    """Return value completions for one open-text config leaf.

    Args:
        cwd: The repository.
        key: The leaf's dotted key.
        config_paths: The `--config` files in command-line order.
        provider: The model editor's unsaved provider choice, restricted to configured names.

    Returns:
        The preset names for `agent6.preset`; for any other key, what `config_value_choices`
        offers, or [] on a config error.
    """
    if key == "agent6.preset":
        return layer_presets.available_preset_names(cwd, config_paths)
    try:
        eff = layer.load_effective(cwd, config_paths)
    except validation.ConfigError:
        return []
    if provider is not None and choices.model_picker_role(key) is not None:
        return (
            [
                f"{provider}/{model}"
                for model in choices.provider_model_choices(eff.config, provider)
            ]
            if provider in eff.config.providers
            else []
        )
    return choices.config_value_choices(eff, key)


def commit_diff_payload(
    repo: pathlib.Path, session_dir: pathlib.Path, sha: str, *, cumulative: bool
) -> tuple[dict[str, Any] | None, str]:
    """Return the patch one run commit introduced, or the whole chain up to it.

    Args:
        repo: The repository the run worked in.
        session_dir: The run's directory.
        sha: The commit sha; "" selects the latest journaled commit.
        cumulative: The chain `base..sha` instead of the one commit.

    Returns:
        The payload and "", or None and the reason; a model-controlled run has no chain.
    """
    try:
        m = manifest.read_manifest(session_dir)
    except manifest.ManifestError as exc:
        return None, f"unreadable manifest: {exc}"
    if m.git_control == "model":
        return None, "the model owns git in this session: no commit chain to select from"
    if not sha:
        commits = session_state.fold_session(
            tail.tail_events(session_dir / layout.LOGS_NAME, follow=False)
        ).commits
        if not commits:
            return None, "no commit yet"
        sha = commits[-1].sha
    recorded = patches.child_patch(repo, session_dir, m, sha, cumulative=cumulative)
    if recorded is not None:
        if recorded.error:
            return None, recorded.error
        return {
            "patch": recorded.patch,
            "note": recorded.note,
            "recorded": True,
            "cumulative": False,
            "old_spans": {},
            "new_spans": {},
        }, ""
    return _diff_payload(
        repo,
        sha,
        base=m.base_sha,
        cumulative=cumulative,
        miss="pruned, or not a commit of this session",
        session_dir=session_dir,
    )

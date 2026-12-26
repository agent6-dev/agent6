# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""The dashboard's diff pane.

A commit picker and a cumulative toggle over the latest commit's patch, the verify
output, a selected commit's patch, or the commits made while a selected task was
in focus.
"""

from __future__ import annotations

import contextlib
import pathlib
import re
from typing import override

from rich import text
from textual import app, message, widgets

from agent6 import errors, evidence, review_records, terminal
from agent6.sessions import manifest
from agent6.ui import keymap
from agent6.ui.tui import forms
from agent6.vcs.git import history as git_history
from agent6.vcs.git import ref_read, tree_read
from agent6.viewmodel import format
from agent6.viewmodel.session import patches
from agent6.viewmodel.session import records as state_types


class DiffPane(forms.ScrollPane):
    """The diff pane; a picker change posts `CommitChanged`, since the header follows the commit.

    Attributes:
        commit_sel: The selected commit's sha; "" for the latest commit.
        cumulative: Whether the patch runs from the session's base to the commit.
    """

    DEFAULT_CSS = """
    /* The picker and the toggle share a row; a focus border would make it three lines. */
    DiffPane #diff-cumulative { margin-left: 2; background: transparent; }
    DiffPane #diff-cumulative:focus { border: none; }
    /* The body fills the pane so long content scrolls; selectable text shows an I-beam. */
    DiffPane #diff-body { width: 1fr; height: auto; pointer: text; }
    """

    class CommitChanged(message.Message):
        """The selected commit or the cumulative toggle changed."""

    def __init__(self, session_dir: pathlib.Path, *, id: str) -> None:
        """Bind the pane to a session dir."""
        super().__init__(id=id)
        self._session_dir = session_dir
        self.commit_sel = ""
        self.cumulative = False
        self._nav_commits = -1  # how many commits the selector lists
        self._rendered: tuple[object, ...] | None = None  # the inputs last painted

    @override
    def compose(self) -> app.ComposeResult:
        """Lay out the pane.

        Yields:
            The picker row and the body.
        """
        with forms.PickerRow(id="diff-nav"):
            yield forms.Picker(
                [("latest commit", "")],
                value="",
                allow_blank=False,
                opens="down",
                id="diff-commit",
            )
            yield widgets.Checkbox("cumulative", compact=True, id="diff-cumulative", disabled=True)
        yield widgets.Static("", id="diff-body")

    def git_control(self) -> str:
        """Return the manifest's `git_control`; "agent6" when the manifest is unreadable."""
        with contextlib.suppress(manifest.ManifestError):
            return manifest.read_manifest(self._session_dir).git_control
        return "agent6"

    def sync_nav(self, s: state_types.SessionState) -> None:
        """Refresh the commit selector from the state's commits, newest first.

        Hidden while nothing is committed, and under `[git].control = "model"`, which
        has no chain to select from.

        Args:
            s: The session's fold.
        """
        nav = self.query_one("#diff-nav", forms.PickerRow)
        if self.git_control() == "model" or not s.commits:
            nav.display = False
            return
        nav.display = True
        if len(s.commits) != self._nav_commits:
            self._nav_commits = len(s.commits)
            options = [("latest commit", "")]
            options.extend((st.label, st.sha) for st in reversed(s.commits))
            select = self.query_one("#diff-commit", widgets.Select)
            select.set_options(options)
            select.value = self.commit_sel if any(v == self.commit_sel for _, v in options) else ""
            self._sync_cumulative()

    def _commit_patch(self, sha: str) -> text.Text:
        repo = pathlib.Path.cwd()
        body = text.Text()
        base = None  # until the manifest is read; "" where the session started with no commit
        with contextlib.suppress(manifest.ManifestError):
            run = manifest.read_manifest(self._session_dir)
            try:
                preview = patches.child_patch(
                    repo, self._session_dir, run, sha, cumulative=self.cumulative
                )
            except errors.GitError as exc:
                preview = patches.RecordedPatch("", error=f"git could not read the diff: {exc}")
            if preview is not None:
                # The parent can import the commit without another row in the child's journal.
                self._rendered = None
                if preview.error:
                    body.append(terminal.scrub_terminal_controls(preview.error))
                    return body
                append_colored_diff(body, preview.patch or "(no diff)")
                if preview.note:
                    body.append(terminal.scrub_terminal_controls(preview.note) + "\n", style="dim")
                return body
            base = run.base_sha
        whole = self.cumulative and base is not None
        failure = ""
        try:
            patch = (
                tree_read.diff_range(repo, base or tree_read.empty_tree(repo), sha)
                if whole
                else tree_read.commit_diff(repo, sha)
            )
        except (errors.GitError, OSError) as exc:
            patch = ""
            failure = f"git could not read the diff: {exc}"
        if not patch and not whole:
            failure = patches.recorded_error(self._session_dir, sha) or failure
        if failure:
            body.append(terminal.scrub_terminal_controls(failure))
        else:
            append_colored_diff(body, patch or "(no diff)", cap=4000)
        return body

    def on_select_changed(self, event: widgets.Select.Changed) -> None:
        """Follow the commit picker."""
        if event.select.id != "diff-commit":
            return
        event.stop()
        self.commit_sel = str(event.value or "")
        self._sync_cumulative()
        self.post_message(self.CommitChanged())

    def _sync_cumulative(self) -> None:
        """Disable and clear the cumulative box unless a commit is chosen, as the web does."""
        box = self.query_one("#diff-cumulative", widgets.Checkbox)
        box.disabled = not self.commit_sel
        if not self.commit_sel and box.value:
            box.value = False

    def on_checkbox_changed(self, event: widgets.Checkbox.Changed) -> None:
        """Follow the cumulative toggle."""
        if event.checkbox.id != "diff-cumulative":
            return
        event.stop()
        self.cumulative = event.value
        self.post_message(self.CommitChanged())

    def render_state(self, s: state_types.SessionState, *, sel: str | None, filt: str) -> None:
        """Paint the pane for the state, skipping when none of its inputs changed.

        Built as rich Text, so a diff or verify body holding brackets is never parsed
        as markup.

        Args:
            s: The session's fold.
            sel: The task the panes are filtered to; None for the live view.
            filt: The border title's suffix for the filter.
        """
        self.sync_nav(s)
        key = (
            sel,
            s.recent_diffs,
            s.merged_children,
            s.last_verify,
            self.commit_sel,
            self.cumulative,
        )
        if self._rendered is not None and all(
            a is b for a, b in zip(self._rendered, key, strict=True)
        ):
            return
        self._rendered = key
        self.border_title = (
            "diff · the model owns git" if self.git_control() == "model" else f"diff{filt}"
        )
        self.query_one("#diff-body", widgets.Static).update(self._story(s, sel))

    def show_review(
        self,
        cwd: pathlib.Path,
        target: review_records.ReviewTarget | None,
        location: review_records.ReviewLocation,
    ) -> None:
        """Preview the cited hunk from the recorded trees without reading the checkout."""
        self.query_one("#diff-nav").display = False
        key = (target, location)
        if self._rendered == key:
            return
        self._rendered = key
        body = text.Text(keymap.REVIEW_TEXT["preview"].format(location=location) + "\n")
        if target is None:
            body.append(keymap.REVIEW_TEXT["missing"])
        else:
            try:
                _append_cited(body, cwd, target, location)
            except errors.GitError as exc:
                body.append(str(exc))
        self.query_one("#diff-body", widgets.Static).update(body)
        self.scroll_home(animate=False)

    def _story(self, s: state_types.SessionState, sel: str | None) -> text.Text:
        verify = s.last_verify
        dt = text.Text()
        if self.commit_sel:
            commit = next((st for st in s.commits if st.sha == self.commit_sel), None)
            if commit is not None:
                what = "cumulative to" if self.cumulative else "commit"
                dt.append(f"{what} {commit.label}\n", style="bold")
                dt.append(self._commit_patch(commit.sha))
                return dt
        if sel is not None:
            diffs = [d for d in s.recent_diffs if d.task_id == sel]
            if not diffs:
                return text.Text("(no commits during the selected task yet)", style="dim")
            n = len(diffs)
            dt.append(f"selected task · {n} commit{'s' if n != 1 else ''}\n", style="bold")
            _append_preview(dt, diffs[-1], empty="")
            return dt
        # A running or failed verify outranks the diff, so a failure never hides behind a stale one.
        if verify is not None and verify.outcome is None and verify.exit_code is None:
            dt.append("verify running: ", style="bold")
            dt.append(format.clip_cell(" ".join(verify.command), 200) + "\n")
            dt.append("…", style="dim")
        elif verify is not None and verify.exit_code != 0:
            label = evidence.result_label(
                verify.exit_code, verify.outcome or "unavailable", joiner="="
            )
            dt.append(f"verify {label} ", style="bold red")
            if verify.reason:
                dt.append(f"Reason: {verify.reason}\n")
            dt.append(
                f"({verify.duration_s:.1f}s)  {format.clip_cell(' '.join(verify.command), 160)}\n"
            )
            out = verify.stderr_tail or verify.stdout_tail
            dt.append(out[:2000] or "(no output)")
            if len(out) > 2000:
                dt.append("\n… (truncated)", style="dim")
        elif s.recent_diffs:
            _append_preview(dt, s.recent_diffs[-1], empty="(no diff)")
        elif verify is not None:
            dt.append(f"verify passed ({verify.duration_s:.1f}s)", style="bold green")
        elif merged := s.merged_children:
            who = f"{'child' if len(merged) == 1 else 'children'} {', '.join(merged)}"
            dt.append(f"(merged {who}; `sessions diff` shows the changes)", style="dim")
        else:
            dt.append("(no diffs yet)", style="dim")
        return dt


def _append_cited(
    body: text.Text,
    cwd: pathlib.Path,
    target: review_records.ReviewTarget,
    location: review_records.ReviewLocation,
) -> None:
    """Append the recorded trees' diff of the cited file, cut to the cited lines' hunks."""
    if not all(ref_read.object_exists(cwd, tree) for tree in (target.base_tree, target.head_tree)):
        body.append(keymap.REVIEW_TEXT["trees_missing"])
        return
    files = git_history.changed_files(cwd, target.base_tree, target.head_tree)
    entry = next(
        (
            f
            for f in files
            if (f.old_path or f.path if location.side == "base" else f.path) == location.path
        ),
        None,
    )
    patch, truncated = git_history.file_patch(
        cwd,
        target.base_tree,
        target.head_tree,
        entry.path if entry else location.path,
        entry.old_path if entry else "",
        max_bytes=200_000,
    )
    if location.start_line is not None:
        chunks = re.split(r"(?=^@@ )", patch, flags=re.MULTILINE)
        cited: list[str] = []
        for chunk in chunks[1:]:
            match = re.match(r"@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@", chunk)
            if match is None:
                continue
            offset = 1 if location.side == "base" else 3
            start = int(match[offset])
            end = start + int(match[offset + 1] or "1") - 1
            if start <= (location.end_line or location.start_line) and end >= location.start_line:
                cited.append(chunk)
        patch = chunks[0] + "".join(cited) if cited else ""
    append_colored_diff(body, patch or keymap.REVIEW_TEXT["no_hunk"])
    if truncated:
        body.append(keymap.REVIEW_TEXT["truncated"])


def _append_preview(dt: text.Text, latest: state_types.DiffView, *, empty: str) -> None:
    if latest.error:
        dt.append(terminal.scrub_terminal_controls(latest.error))
    else:
        append_colored_diff(dt, latest.patch or empty, cap=2000)


def append_colored_diff(dt: text.Text, patch: str, *, cap: int = 0) -> None:
    """Append a unified diff with its lines coloured, without markup parsing.

    Args:
        dt: The text to append to.
        patch: The unified diff.
        cap: Clip the patch to this many characters and mark the cut; 0 for no cap.
    """
    shown = patch if not cap or len(patch) <= cap else patch[:cap]
    for line in shown.splitlines():
        if line.startswith("+") and not line.startswith("+++ "):
            dt.append(line + "\n", style="green")
        elif line.startswith("-") and not line.startswith("--- "):
            dt.append(line + "\n", style="red")
        elif line.startswith("@@"):
            dt.append(line + "\n", style="cyan")
        else:
            dt.append(line + "\n")
    if cap and len(patch) > cap:
        dt.append("… (truncated; `sessions diff` for the full patch)\n", style="dim")

# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""A question set's draft: the operator's unsent answers in `questions/<id>.draft`."""

from __future__ import annotations

import concurrent.futures
import json
import pathlib
import stat
import threading

import pytest

from agent6.sessions import ipc_questions


def _draft_file(session_dir: pathlib.Path, question_id: str = "question-1") -> pathlib.Path:
    return session_dir / "questions" / f"{question_id}.draft"


def test_a_draft_is_a_json_list_beside_the_answer_file_with_its_mode(
    tmp_path: pathlib.Path,
) -> None:
    """The draft sits beside the answer file, one entry per question, mode 0600 as the answer's."""
    ipc_questions.write_question_draft(tmp_path, "question-1", ["pg", ""])
    assert json.loads(_draft_file(tmp_path).read_text(encoding="utf-8")) == ["pg", ""]
    assert ipc_questions.read_question_draft(tmp_path, "question-1", 2) == ("pg", "")
    assert ipc_questions.write_question_answers(tmp_path, "question-2", ["x"])
    answer = tmp_path / "questions" / "question-2.answer"
    assert stat.S_IMODE(_draft_file(tmp_path).stat().st_mode) == 0o600
    assert stat.S_IMODE(answer.stat().st_mode) == 0o600


@pytest.mark.parametrize(
    "raw",
    ['{"0": "pg"}', '["pg"]', '["pg", "a", "b"]', '["pg", 1]', '"pg"', "pg", ""],
)
def test_a_draft_of_another_shape_or_length_reads_as_none(tmp_path: pathlib.Path, raw: str) -> None:
    """Only a JSON list of strings, as long as the set, is a draft."""
    _draft_file(tmp_path).parent.mkdir(parents=True)
    _draft_file(tmp_path).write_text(raw, encoding="utf-8")
    assert ipc_questions.read_question_draft(tmp_path, "question-1", 2) is None


@pytest.mark.parametrize(
    ("raw", "reply"),
    [
        ('{"unanswered": "away"}', ipc_questions.QuestionReply((), unanswered="away")),
        ('{"unanswered": 1, "x": 2}', ipc_questions.QuestionReply(("{'unanswered': 1, 'x': 2}",))),
        ('["pg", 4]', ipc_questions.QuestionReply(("pg", "4"))),
        ('"pg"', ipc_questions.QuestionReply(("pg",))),
        ("plain text", ipc_questions.QuestionReply(("plain text",))),
    ],
)
def test_reply_forms_that_are_not_drafts(
    tmp_path: pathlib.Path, raw: str, reply: ipc_questions.QuestionReply
) -> None:
    """A draft requires a list of strings even when a reply accepts the same file contents."""
    directory = ipc_questions.questions_dir(tmp_path)
    _draft_file(tmp_path).write_text(raw, encoding="utf-8")
    assert ipc_questions.read_question_draft(tmp_path, "question-1", 2) is None
    (directory / "question-1.answer").write_text(raw, encoding="utf-8")
    assert ipc_questions.read_question_reply(tmp_path, "question-1", timeout_s=0.0) == reply


@pytest.mark.parametrize("hostile", ["../escape", "a/b", "", "x\x00y"])
def test_a_hostile_id_never_leaves_the_questions_folder(
    tmp_path: pathlib.Path, hostile: str
) -> None:
    """The draft path goes through the answer file's containment check."""
    session_dir = tmp_path / "run"
    with pytest.raises(ValueError, match="unsafe"):
        ipc_questions.write_question_draft(session_dir, hostile, ["x"])
    with pytest.raises(ValueError, match="unsafe"):
        ipc_questions.read_question_draft(session_dir, hostile, 1)
    assert not (tmp_path / "escape.draft").exists()


def test_an_all_empty_draft_is_removed_not_written(tmp_path: pathlib.Path) -> None:
    """Clearing every entry removes the file; an all-empty first save writes none."""
    ipc_questions.write_question_draft(tmp_path, "question-1", ["", ""])
    assert not _draft_file(tmp_path).exists()
    ipc_questions.write_question_draft(tmp_path, "question-1", ["pg", ""])
    ipc_questions.write_question_draft(tmp_path, "question-1", ["", ""])
    assert not _draft_file(tmp_path).exists()
    assert ipc_questions.read_question_draft(tmp_path, "question-1", 2) is None


def test_a_draft_is_replaced_whole_and_the_last_writer_wins(tmp_path: pathlib.Path) -> None:
    """Each save renames a new file into place, so a reader never sees a torn one."""
    ipc_questions.write_question_draft(tmp_path, "question-1", ["first"])
    before = _draft_file(tmp_path).stat().st_ino
    ipc_questions.write_question_draft(tmp_path, "question-1", ["second"])
    assert _draft_file(tmp_path).stat().st_ino != before
    assert ipc_questions.read_question_draft(tmp_path, "question-1", 1) == ("second",)
    assert sorted(p.name for p in (tmp_path / "questions").iterdir()) == ["question-1.draft"]


def test_concurrent_answer_and_unanswered_note_publish_one_reply(tmp_path: pathlib.Path) -> None:
    """A parent's unanswered note and an operator's answer compete for the same file."""
    ipc_questions.write_question_draft(tmp_path, "question-1", ["draft"])
    start = threading.Barrier(2, timeout=5)

    def send(answer: bool) -> bool:
        start.wait()
        if answer:
            return ipc_questions.write_question_answers(tmp_path, "question-1", ["pg"])
        return ipc_questions.write_question_unanswered(tmp_path, "question-1", "away")

    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
        answered, unanswered = pool.map(send, (True, False))

    assert answered != unanswered
    assert not _draft_file(tmp_path).exists()
    expected = (
        ipc_questions.QuestionReply(("pg",))
        if answered
        else ipc_questions.QuestionReply((), unanswered="away")
    )
    assert ipc_questions.read_question_reply(tmp_path, "question-1", timeout_s=0) == expected
    assert not ipc_questions.question_answers_written(tmp_path, "question-1")


def test_send_removes_the_draft_whether_or_not_its_answer_stands(tmp_path: pathlib.Path) -> None:
    """Send writes the answer, first wins, then the draft goes either way."""
    ipc_questions.write_question_draft(tmp_path, "question-1", ["pg"])
    assert ipc_questions.write_question_answers(tmp_path, "question-1", ["pg"])
    assert not _draft_file(tmp_path).exists()
    ipc_questions.write_question_draft(tmp_path, "question-1", ["sqlite"])
    assert not ipc_questions.write_question_answers(tmp_path, "question-1", ["sqlite"])
    assert not _draft_file(tmp_path).exists()
    assert ipc_questions.peek_question_answers(tmp_path, "question-1") == ("pg",)


def test_a_parents_unanswered_outcome_removes_the_draft(tmp_path: pathlib.Path) -> None:
    """The outcome a parent hands down closes the set, so its draft goes."""
    ipc_questions.write_question_draft(tmp_path, "question-1", ["pg"])
    assert ipc_questions.write_question_unanswered(tmp_path, "question-1", "nobody answered")
    assert not _draft_file(tmp_path).exists()


def test_clearing_a_questions_slot_removes_its_draft(tmp_path: pathlib.Path) -> None:
    """The harness clears a set's slot before its prompt and after it closes; the draft goes too."""
    ipc_questions.write_question_draft(tmp_path, "question-1", ["pg"])
    ipc_questions.clear_question_answers(tmp_path, "question-1")
    assert not _draft_file(tmp_path).exists()


def test_a_draft_beside_an_answer_is_ignored_and_removed_by_the_reader(
    tmp_path: pathlib.Path,
) -> None:
    """A crash between Send's two steps leaves a stale draft; the next reader drops it."""
    assert ipc_questions.write_question_answers(tmp_path, "question-1", ["pg"])
    ipc_questions.write_question_draft(tmp_path, "question-1", ["sqlite"])
    assert ipc_questions.read_question_draft(tmp_path, "question-1", 1) is None
    assert not _draft_file(tmp_path).exists()
    assert ipc_questions.peek_question_answers(tmp_path, "question-1") == ("pg",)


def test_no_harness_reader_takes_a_draft_for_an_answer(tmp_path: pathlib.Path) -> None:
    """With a draft and no answer, every reader the run calls finds no answer and waits."""
    ipc_questions.write_question_draft(tmp_path, "question-1", ["pg"])
    assert not ipc_questions.question_answers_written(tmp_path, "question-1")
    assert ipc_questions.peek_question_answers(tmp_path, "question-1") is None
    assert ipc_questions.saved_question_answers(tmp_path) == ()
    reply = ipc_questions.read_question_reply(
        tmp_path, "question-1", timeout_s=0.3, poll_s=0.05, dead_grace_s=10.0
    )
    assert reply is None
    assert ipc_questions.read_question_draft(tmp_path, "question-1", 1) == ("pg",)

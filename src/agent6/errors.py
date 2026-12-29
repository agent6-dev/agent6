# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""Define shared errors and the operator-error boundary.

An `OperatorError` becomes a one-line `ERROR:` refusal at exit 2; any other
fault becomes a crash report. Subsystem errors for operator-owned input
subclass it.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import pydantic
    import pydantic_core

import pathlib


class OperatorError(Exception):
    """The operator's input or file is bad; not an agent6 defect.

    The message is the whole surface: name the flag or file and the bad value,
    and say what a valid one looks like.
    """


class PackError(OperatorError):
    """Refuse an unsafe or conflicting state transfer."""


class GitError(Exception):
    """Generic git failure."""

    def __init__(
        self, message: str, *, safe_message: str | None = None, reason: str | None = None
    ) -> None:
        """Keep a diagnostic and a reason safe to record in model-visible review evidence.

        Args:
            message: The full diagnostic for the operator.
            reason: The failure without the invocation or stdout, for the operator.
            safe_message: A reason without subprocess output, or None for a checked message.
        """
        super().__init__(message)
        self.reason = message if reason is None else reason
        self.safe_message = message if safe_message is None else safe_message


class RefNotContainedError(GitError):
    """A fetch brought a commit that does not contain the commit its ref is at.

    The ref stays, and the repository holds both commits.

    Attributes:
        ref: The ref the fetch would have moved.
        held: The commit the ref is at.
        fetched: The commit the fetch brought.
    """

    def __init__(self, message: str, *, ref: str, held: str, fetched: str) -> None:
        """Keep the ref and both commits beside the diagnostic.

        Args:
            message: The diagnostic.
            ref: The ref the fetch would have moved.
            held: The commit the ref is at.
            fetched: The commit the fetch brought.
        """
        super().__init__(message)
        self.ref, self.held, self.fetched = ref, held, fetched


class RemoteNotShownError(GitError):
    """A fetch contacted nothing: the page showed another URL for the remote, or sent none."""


class GitTimeoutError(GitError):
    """git got no answer within the runner's time bound, and the runner stopped it."""


class UnreadableRepositoryError(GitError):
    """git answered that it cannot read a directory's repository: a broken pointer or config."""


class GitJailUnavailableError(GitError):
    """A recorded checkout's jail cannot open or cannot run agent6's git; the reason says why."""


class GitJailMissingError(Exception):
    """agent6's git reached a recorded checkout in a process that gave it no jail: a defect.

    No `GitError`: a caller that reads git on a best-effort basis must not swallow it.
    """


def read_operator_file(path: pathlib.Path) -> str:
    """Read a file the operator named, the one reader for operator-supplied files.

    Args:
        path: The file, which the refusal names.

    Returns:
        The text.

    Raises:
        OperatorError: The file cannot be read or decoded; a refusal, never a crash.
    """
    try:
        return path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as exc:
        raise OperatorError(f"could not read {path}: {exc}") from exc


_NOT_A_TABLE = "expected a table of keys and values"
# Plain words by pydantic error type; every other type keeps pydantic's message.
_ISSUE_WORDS = {
    "dataclass_type": _NOT_A_TABLE,
    "dict_type": _NOT_A_TABLE,
    "extra_forbidden": "unknown key",
    "model_attributes_type": _NOT_A_TABLE,
    "model_type": _NOT_A_TABLE,
}


def issue_words(issue: pydantic_core.ErrorDetails) -> str:
    """Return what one error of a failed validation says, without its field.

    Args:
        issue: The error, as `ValidationError.errors` lists it.

    Returns:
        The text, in plain words for an unknown key, for a value that is no table and for a
        validator's own message; pydantic's message otherwise.
    """
    return _ISSUE_WORDS.get(issue["type"]) or issue["msg"].removeprefix("Value error, ")


def validation_words(exc: pydantic.ValidationError) -> str:
    """Return what a failed validation says, without its input, its links and its class name.

    Args:
        exc: The failed validation.

    Returns:
        `FIELD: TEXT` for each error, joined by `; `, the text from `issue_words`. The field is the
        dotted location; an error without one is its text alone.
    """
    found = exc.errors(include_url=False, include_context=False, include_input=False)
    return "; ".join(
        ": ".join(filter(None, (".".join(str(part) for part in err["loc"]), issue_words(err))))
        for err in found
    )

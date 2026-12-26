# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""Send a routed git operation to the backend `git.backend` names.

Under `"git"` a routed function runs as written. Under another backend it runs its twin: the
function of the same name in `agent6.vcs.<backend>.<module>`, loaded by name, so no git module
imports the other backend. A missing backend package refuses; nothing falls back to git.
"""

from __future__ import annotations

import functools
import importlib
from collections.abc import Callable

from agent6 import errors
from agent6.vcs.git import policy as git_policy


def lacks_helper(backend: str) -> errors.OperatorError:
    """Return the refusal of a backend whose helper this installation lacks.

    Args:
        backend: The backend's package name under `agent6.vcs`.

    Returns:
        The error, naming the fix.
    """
    return errors.OperatorError(
        f'git.backend = "{backend}" needs the agent6-{backend} helper, which this'
        ' installation lacks; set git.backend = "git" to run git'
    )


def lacks_patterns(backend: str) -> errors.OperatorError:
    """Return the refusal of a backend that searches for literal text only.

    Args:
        backend: The backend's package name under `agent6.vcs`.

    Returns:
        The error, naming the fix.
    """
    return errors.OperatorError(
        f'git.backend = "{backend}" cannot search for a pattern: pattern search needs the git'
        ' backend; set git.backend = "git" to run git'
    )


def _twin[**P, R](backend: str, module: str, func: Callable[P, R]) -> Callable[P, R]:
    """Return the function of a name in a backend's module.

    Args:
        backend: The backend's package name under `agent6.vcs`.
        module: The routed function's module name, its last part only.
        func: The routed function whose signature the twin shares.

    Returns:
        The twin.

    Raises:
        OperatorError: The backend's package is not installed, or it has no twin of the name.
        ModuleNotFoundError: The twin's module imports a module that is missing.
    """
    package = f"agent6.vcs.{backend}"
    try:
        found = importlib.import_module(f"{package}.{module}")
    except ModuleNotFoundError as exc:
        if exc.name == package:
            error = lacks_helper(backend)
            raise error from exc
        if exc.name != f"{package}.{module}":
            raise
        found = None
    name = func.__name__
    twin: Callable[P, R] | None = getattr(found, name, None)
    if twin is None:
        raise errors.OperatorError(
            f'git.backend = "{backend}" runs no {module}.{name}: the agent6-{backend} helper'
            ' offers no such operation yet; set git.backend = "git" to run git'
        )
    return twin


def routed[**P, R](func: Callable[P, R]) -> Callable[P, R]:
    """Mark a function that starts git: under another backend, its twin runs instead.

    Args:
        func: A public function of a git module.

    Returns:
        The function, with the same signature, dispatching on the policy in force.
    """
    module = func.__module__.rpartition(".")[2]

    @functools.wraps(func)
    def dispatch(*args: P.args, **kwargs: P.kwargs) -> R:
        policy = git_policy.current_policy()
        if policy.check_checkout is not None:
            policy.check_checkout()
        if policy.backend == "git":
            return func(*args, **kwargs)
        return _twin(policy.backend, module, func)(*args, **kwargs)

    return dispatch

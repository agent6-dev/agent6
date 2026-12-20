# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""The `[container]` table: which container runs the commands, and how it starts and stops."""

from __future__ import annotations

import pathlib
from typing import Annotated, Literal

import pydantic

from agent6.config import validation


def _container_path(value: str) -> str:
    """Refuse a workspace path that is not `auto` or an absolute, normal container path.

    Args:
        value: The configured path.

    Returns:
        The path unchanged.

    Raises:
        ValueError: The path is empty, relative, holds `..` or a control character.
    """
    if value == "auto":
        return value
    if not value:
        raise ValueError(
            'write container.workspace = "auto" for the discovered path; "" names none'
        )
    path = pathlib.PurePosixPath(value)
    if not path.is_absolute() or ".." in path.parts or any(ord(c) < 32 for c in value):
        raise ValueError("container.workspace must be an absolute container path")
    return value


ContainerPath = Annotated[str, pydantic.AfterValidator(_container_path)]


def _project_path(value: str) -> str:
    """Validate a directory given relative to the project root.

    Args:
        value: The configured path.

    Returns:
        The path unchanged.

    Raises:
        ValueError: The path is empty, absolute, holds `..` or a control character.
    """
    path = pathlib.PurePosixPath(value)
    if (
        not path.parts
        or path.is_absolute()
        or ".." in path.parts
        or any(ord(c) < 32 for c in value)
    ):
        raise ValueError(
            "container.worktree_base_dir must be a path under the project root, such as"
            ' ".agent6/worktrees": the container reaches only the workspace it mounts'
        )
    return value


ProjectPath = Annotated[str, pydantic.AfterValidator(_project_path)]


class ContainerConfig(pydantic.BaseModel):
    """The `[container]` table; `sandbox.isolation = "container"` selects it."""

    model_config = validation.MODEL_CONFIG

    exec: validation.Argv | Literal["auto"] = pydantic.Field(
        json_schema_extra={
            "choice_meanings": {"auto": "Find this workspace's running dev container by labels"}
        },
        default="auto",
        description=(
            "Command prefix (argv, no shell) to run the launcher in a container you choose "
            "instead of discovering one; keep stdin open without a tty, as in "
            '`["podman", "exec", "-i", "NAME"]`'
        ),
    )
    runtime: validation.Argv | Literal["auto"] = pydantic.Field(
        json_schema_extra={"choice_meanings": {"auto": "Docker, then Podman, found on PATH"}},
        default="auto",
        description=(
            "Command prefix for finding the container and building its `exec` command; "
            "an explicit prefix selects only that runtime and the run refuses if agent6 "
            "cannot query it"
        ),
    )
    workspace: ContainerPath = pydantic.Field(
        default="auto",
        description=(
            "workspace path inside the container; `auto`: the discovered bind mount's path, or "
            "the host path under `container.exec`; set: that path, which creates no mount"
        ),
    )
    worktree_base_dir: ProjectPath = pydantic.Field(
        default=".agent6/worktrees",
        description=(
            "Where agent6 makes worktrees while commands run in the container, in place of "
            "`git.worktree.base_dir`: a relative path under the project root, which the container "
            "mounts"
        ),
    )
    start: validation.Argv = pydantic.Field(
        default=(),
        description=(
            "Command (argv, no shell) that starts the dev container when discovery finds none, "
            "before agent6 looks again; with `container.exec` set, it runs at every run start; "
            "empty: a run refuses when none runs"
        ),
    )
    stop: validation.Argv = pydantic.Field(
        default=(),
        description=(
            "Command (argv, no shell) that stops a container this run's `container.start` started, "
            "once every run using it has ended; empty: the container keeps running"
        ),
    )

    @pydantic.field_validator("exec", "runtime")
    @classmethod
    def _empty_is_not_auto(
        cls, v: tuple[str, ...] | Literal["auto"], info: pydantic.ValidationInfo
    ) -> tuple[str, ...] | Literal["auto"]:
        """Refuse `[]`, which names no command; `auto` asks agent6 to find one.

        Args:
            v: The argv prefix.
            info: The field being validated.

        Returns:
            The value unchanged.

        Raises:
            ValueError: The prefix is empty.
        """
        if v == ():
            raise ValueError(
                f'write container.{info.field_name} = "auto" to find one; [] names none'
            )
        return v

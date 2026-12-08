# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""The name rule skills and machines share: the agentskills.io name syntax.

An installed skill or machine lives in a folder of its name under the data directory, and an
install under `--force` replaces that folder, so a name from an untrusted file must be one safe
path component.
"""

from __future__ import annotations

import re

RULE = (
    "1 to 64 characters of lowercase ASCII letters, digits and hyphens,"
    " with no leading, trailing or doubled hyphen"
)
_NAME_RE = re.compile(r"[a-z0-9]+(?:-[a-z0-9]+)*")


def is_valid(name: str) -> bool:
    """Return whether the name meets the rule.

    Args:
        name: A skill's frontmatter name, a machine's `machine` key, or a command's argument.

    Returns:
        True when the name is valid.
    """
    return len(name) <= 64 and _NAME_RE.fullmatch(name) is not None

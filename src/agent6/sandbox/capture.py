# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""Read the markers the jail writes into a captured stream (`jail/src/capture.rs`)."""

from __future__ import annotations

import re

# Where the jail drops the middle of a stream past 8 MiB; the group is the bytes omitted.
GAP = re.compile(
    r"^\[agent6-jail] output over the retained cap; (\d+) bytes omitted here(?:\n|$)", re.MULTILINE
)

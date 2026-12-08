# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""agent6's own git: the hardened runner, its policy, reads, writes, diffs and snapshots.

Part of `vcs`: it imports `sandbox` and no layer above it.
At or under a checkout with a `.git` access record, git starts in that checkout's jail
(`jailed`), which the `GitPolicy.jail` the composition root hands over opens
(`tools/git_jail.py`).
Main modules: `command`, `policy`, `ops`, `read`, `history`, `files`, `fetch`, `snapshots`.
"""

from __future__ import annotations

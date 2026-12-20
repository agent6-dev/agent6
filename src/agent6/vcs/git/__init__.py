# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""agent6's own git: the hardened runner, its policy, reads, writes, diffs and snapshots.

Part of `vcs`: it imports `sandbox` and no layer above it.
At or under a checkout with a `.git` access record, git starts in that checkout's jail
(`jailed`), which the `GitPolicy.jail` the composition root hands over opens
(`tools/git_jail.py`).
There, agent6 opens no file by name in the checkout, its `.git` or the jail's temp folder:
fixed `/bin/sh` scripts do that work in the jail (`command.file_command`).
Both backends return the merge results defined in `commit_data`.
Main modules: `command`, `policy`, `ops`, `index_ops`, `merge_ops`, `worktree_ops`, `read`,
`ref_read`, `status_read`, `tree_read`, `history`, `files`, `fetch`, `snapshots`.
"""

from __future__ import annotations

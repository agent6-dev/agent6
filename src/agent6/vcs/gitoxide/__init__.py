# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""The gitoxide backend: the twins `git.backend = "gitoxide"` runs, over the helper program.

Part of `vcs`: it imports no layer above it.
Each module holds the twins of one git module's routed functions, with the same names and
signatures.
`helper` starts the agent6-gitoxide program and checks its reply.
Nothing here starts git, and no module under `agent6.vcs.git` imports this package.
Main modules: `helper`, `read`, `ref_read`, `status_read`, `tree_read`, `ops`, `index_ops`,
`merge_ops`, `worktree_ops`, `history`, `files`, `fetch`, `review`.
"""

from __future__ import annotations

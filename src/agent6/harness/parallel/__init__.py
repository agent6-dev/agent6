# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""The children a run dispatches: their dispatch, merge, ranking, panels and recovery.

`[harness.parallel]` configures it.
`app.parallel` clones, spawns, awaits and imports each child.
Main modules: `dispatch`, `merge`, `rank`, `panel`, `recovery`, `work`.
"""

from __future__ import annotations

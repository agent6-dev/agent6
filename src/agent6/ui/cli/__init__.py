# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""The agent6 command-line interface.

The entry point that wires a run: it imports every other `ui` package, and none imports it.
`entry` parses argv and looks up the command in `_DISPATCH`.
`entry_work` handles `run`, `plan`, `ask`, `resume` and `fork`.
`entry_sessions` handles `attach`, `steer`, `stop`, `answer`, `exec`, `forward` and `sessions`.
The console script and the tests enter through `entry.main` and `entry.cli_main`.
Main modules: `entry`, `run`, `sessions_cmds`, `machine_cmds`, `config_cmds`.
"""

from __future__ import annotations

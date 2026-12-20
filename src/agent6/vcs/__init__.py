# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""Version control for agent6's own commits, refs and merges.

A shared package: it imports `sandbox` and no layer above it.
Git lives in the `git` sub-package, and only this package's modules import its runner.
The package spells no push, `--force`, history rewrite or `reset --hard`.
A public function that starts git is marked `@backend.routed`: under another `git.backend`
it runs the function of its name in `agent6.vcs.<backend>`, and the runner starts no git.
During a clone sweep, `sessions prune` supplies `GitPolicy.check_checkout` so the router
checks the open directories before calling either backend.
Main modules: `backend`, `commit_message`, `commit_graph`, `review`, `review_rule_reader`.
"""

from __future__ import annotations

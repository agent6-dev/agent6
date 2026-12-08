# What agent6-gitoxide does that gitoxide does not, yet

Each gap is one module of this crate, written for exactly what agent6 calls, not the whole git feature.
When gitoxide gains the feature, the module and its operations go, and the differential cases named here are the check that the replacement still answers as git does.
Policy modules (agent6's own rules over gix) are not gaps: they stay as long as the crate does.

| Module | Lines | What agent6 uses it for | What gitoxide lacks (gix 0.91) | Differential cases |
|---|---|---|---|---|
| `checkout.rs` | 978 | moving the working tree and index between two trees (`read-tree -m -u`, git's two-way merge rules) | a two-way checkout: gix checks out a whole index only | `diff_b1a.py` (66) |
| `switch.rs` | 176 | detached checkout, branch switch, branch creation (on `checkout.rs`) | the same | `diff_b1a.py` |
| `stage.rs` | 745 | staging and unstaging paths, committing the index, trees from indexes | `add`, `restore --staged`, `write-tree` over the shared index | `diff_b1a.py` |
| `stash.rs` | 583 | push, list, apply and drop by id | any stash | `diff_b2.py` (stash 30) |
| `combined.rs` | 563 | `git show <merge>`'s dense combined diff (`--cc`) | a combined diff | `diff_b2.py` (merge diffs 10) |
| `stat.rs` | 227 | `git diff --stat` text at 80 columns | a `--stat` printer | `diff_e2.py` (stat) |
| `diff.rs`, the patch printer | about 280 of 500 | patch text byte for byte as git prints it | a git-identical patch printer | `diff_b1a.py`, `diff_e2.py` |
| `blame.rs` | 614 | blame with `blame.ignoreRevsFile`, around gix-blame | an ignore list in gix-blame | `diff_b2.py` (blame 11) |
| `search.rs` | 201 | `git grep -F` of a commit or the working tree, with agent6's limits | any grep | `diff_b2.py` (search 13) |
| `objects.rs`, `fetch.rs` | 455 | a local fetch with no `git-upload-pack`: object walk, git's tree-name check, one pack | a fetch from a path that starts no git program | `diff_b1b.py` (fetch 22) |
| `create.rs` | 340 | `git init`, and `git clone` of a path on this machine | a local clone that starts no git program | `diff_b1b.py` (init 5, clone 15) |
| `worktree.rs` | 238 | `worktree list`, `worktree add --detach`, agent6's removal | worktree add and remove | `diff_b1b.py` (worktrees 20) |
| `read.rs`, `git_topo_order` | about 55 | `git log --topo-order` with git's order on equal times | git's tie order in its topological walk | `diff_e2.py` (log) |

About 5,400 lines in all.

## Policy, not gaps

`open.rs` (the one opener: reduced trust, no replace refs, the object size limit, hashed reads, the request's excludes read from memory), `error.rs`, `read.rs` (reads), `write.rs` (compare-and-swap ref moves), `status.rs` (index flags cleared in memory before status), `shallow.rs` (a shallow cut only where parents are absent), `branch.rs` (git's merged check before `branch -d`), `merge.rs` (over gix's `merge_trees`), `forward.rs` (agent6's bring-forward), `graph.rs` (a commit-graph checked against the objects before use, read by both topological walks; checked graphs are remembered across processes through the request's and the reply's `checked_graphs`).

## The one patch to gitoxide

`patches/gix-odb-verify-hashes.patch` (83 lines): an opt-in hash check of every object read in full.
`vendor/gix-odb` is gix-odb 0.88.0 with the patch applied; `tests/vendored.rs` checks it against `vendor/gix-odb-0.88.0.sha256`.
A security fix to gitoxide's core: the one change worth offering upstream.

## Known gaps

- Patch, combined-diff and stat headers C-quote a path as git's default `core.quotePath = true` does; a repository that sets it to false still gets quoted paths.
- gix's isolated open looks up `XDG_CONFIG_HOME` and `HOME` while it resolves config paths, then discards them.
- A repository-local `core.excludesFile` is not honoured: only the request's excludes, `.gitignore` files and `info/exclude` apply.
- A file an end-of-line, ident or encoding filter converts is held whole in memory by gix's filter pipeline.
- gix reads loose ref files and reflogs whole, with no size cap.

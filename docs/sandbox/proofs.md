# Proofs about the sandbox launcher

We prove eight theorems in Lean about how the launcher plans the jail.
[Charon](https://github.com/AeneasVerif/charon) and [Aeneas](https://github.com/AeneasVerif/aeneas) translate the planning functions in `src/agent6/jail/src/linux/plan.rs` and `plan/paths.rs` from Rust to Lean, and [Lean](https://lean-lang.org) checks each proof against that translation.
The theorems hold under the conditions and assumptions listed here, and only for these functions.
They do not show that the sandbox as a whole is secure (see [What no proof covers](#what-no-proof-covers)).

## The theorems

For all eight:

- `ok x` means that the function returned `x`.
  A theorem says nothing when the Rust panics or does not end.
- They rest on Charon, on Aeneas and its models of library functions, and on the Lean kernel.
- They use Lean's three axioms (`propext`, `Classical.choice`, `Quot.sound`) and opaque types and functions for which the translation gives only names and types.
  [`Axioms.lean`](Launcher/Axioms.lean) lists them for each theorem, and the build fails when a list changes.

### `carve_grant`

Backs, in [Security](../security.md#grants-and-precedence): "To protect a machine bundle the launcher grants writes to unprotected children, not their shared parent".

In the `partial` workspace walk, `carve` returns `Grant` for an entry only if no protected path is at or above it and, for a folder, none is below it.

```lean
theorem carve_grant {D : Type} (isDirInst : core.ops.function.FnOnce D Unit Bool)
    (path : std.path.Path) (protect_set : ProtectSet) (is_dir : D)
    (h : system.plan.carve isDirInst path protect_set is_dir = ok system.plan.Carve.Grant) :
    (∀ prot, Protected protect_set prot → atOrAbove prot path = ok false) ∧
    (isDirInst.call_once is_dir () = ok true →
      ∀ prot, Protected protect_set prot → atOrBelow prot path = ok false)
```

The names it uses, from [`Carve.lean`](Launcher/Carve.lean):

```lean
/-- Calling `next` again and again from `it` gives `x` at some point. -/
inductive Gives {S T : Type} (I : core.iter.traits.iterator.Iterator S T) : S → T → Prop
  | here {it it1 : S} {x : T} : I.next it = ok (some x, it1) → Gives I it x
  | later {it it1 : S} {x y : T} : I.next it = ok (some y, it1) → Gives I it1 x → Gives I it x

abbrev ProtectSet := std.collections.hash.set.HashSet std.path.PathBuf
  std.hash.random.RandomState alloc.alloc.Global

/-- `prot` is a protected path: `protect_set.iter()` gives it. -/
def Protected (protect_set : ProtectSet) (prot : std.path.PathBuf) : Prop :=
  ∃ it, std.collections.hash.set.HashSet.iter protect_set = ok it ∧
    Gives (std.collections.hash.set.Iter.Insts.CoreIterTraitsIteratorIteratorSharedAK
      std.path.PathBuf) it prot

/-- `path.starts_with(prot)`: `prot` is at or above `path`. -/
noncomputable def atOrAbove (prot : std.path.PathBuf) (path : std.path.Path) : Result Bool :=
  std.path.Path.starts_with (Shared0T.Insts.CoreConvertAsRef
    std.path.PathBuf.Insts.CoreConvertAsRefPath) path prot

/-- `prot.starts_with(path)`: `prot` is at or below `path`. -/
noncomputable def atOrBelow (prot : std.path.PathBuf) (path : std.path.Path) : Result Bool := do
  let p ← std.path.PathBuf.Insts.CoreOpsDerefDerefPath.deref prot
  std.path.Path.starts_with (Shared0T.Insts.CoreConvertAsRef
    std.path.Path.Insts.CoreConvertAsRefPath) p path
```

Conditions:

- `Grant` tells the walk to allow writes to the entry.
- "At or above" means `path.starts_with(prot)`.
  "Below" means `prot.starts_with(path)`, which also covers "at".
  The first test returns false for every protected path, as does the second for a folder.
- "For a folder" means that `is_dir()` answers true.
- "A protected path" is a path that `protect_set.iter()` gives.
  That this is every path put into the set is the documented meaning of `HashSet::iter`, not a Lean fact.

Assumes [`any_unfold`](#assumed-facts-about-rusts-standard-library).

Does not say:

- anything about the walk itself (`grant_rw_carved`): which entries it visits, that it descends correctly, or that it grants only on this answer
- what `starts_with` means, or whether the paths are real paths without links
- anything about `Skip` or `Descend`, or whether `carve` returns `Grant` whenever the required `starts_with` tests return false
- whether the answer of `is_dir()` is right: the theorem takes it as given

### `mask_places_reach_every_bind`

Backs, in [Security](../security.md#masks-and-refusals): "It masks a hidden path in every mount that shows it, whatever name the mount has."

For each listed bind whose source has at least one component, `mask_places` lists the same place under the bind's name for every listed hidden path at or below the source.

```lean
theorem mask_places_reach_every_bind (hidden : Slice std.path.PathBuf) (binds : Slice Shown)
    (places : alloc.vec.Vec std.path.PathBuf) (h : mask_places hidden binds = ok places) :
    ∀ bind_ ∈ binds.val, ∀ path ∈ hidden.val, ∀ named source rest,
      BufComponents bind_.«name» named → BufComponents bind_.source source → source ≠ [] →
      BufComponents path (source ++ rest) →
      ∃ place ∈ places.val, BufComponents place (named ++ rest)
```

The names it uses, from [`StdFacts.lean`](Launcher/StdFacts.lean):

```lean
/-- Calling `next` again and again from `it` gives the items of the list in order, then `None`. -/
inductive YieldsAll {S T : Type} (next : S → Result (Option T × S)) : S → List T → Prop
  | nil {it it1 : S} : next it = ok (none, it1) → YieldsAll next it []
  | cons {it it1 : S} {x : T} {l : List T} :
      next it = ok (some x, it1) → YieldsAll next it1 l → YieldsAll next it (x :: l)

/-- `path.iter()` gives these components: `/`, `.` or `..` as such, or a name. -/
def Components (path : std.path.Path) (l : List std.ffi.os_str.OsStr) : Prop :=
  ∃ it, std.path.Path.iter path = ok it ∧
    YieldsAll std.path.Iter.Insts.CoreIterTraitsIteratorIteratorSharedAOsStr.next it l

/-- The same for the path that a `PathBuf` holds. -/
def BufComponents (buf : std.path.PathBuf) (l : List std.ffi.os_str.OsStr) : Prop :=
  ∃ path, std.path.PathBuf.Insts.CoreOpsDerefDerefPath.deref buf = ok path ∧ Components path l
```

Conditions:

- The bind's source has at least one component (`source ≠ []`).
  The launcher documents the source as the real path on the host, and a real path has at least the component `/`.
  No proof shows that `Root::bind` stores only such paths.
- "At or below the source" means that the components of the path begin with those of the source.
  The components are what `Path::iter` gives: nothing resolves `..` or links.
- "The same place under the bind's name" means the name's components followed by the hidden path's components after the source.
  Two paths that differ only in repeated slashes are the same place.
- Each place in the result of `mask_places` is a planned mask location.

Assumes [seven facts](#assumed-facts-about-rusts-standard-library): `strip_prefix_components`, `from_iter_components`, `path_buf_eq_components`, `chain_yields`, `path_into_iter`, `path_buf_as_ref` and `ref_as_ref`.

Does not say:

- that `Root::bind` lists every bind, that hidden paths and sources are real paths, or that each place gets a mask
- anything about extra places, a place listed twice, or the order
- anything for a path whose `iter()` would not end: the lists of components are premises

### `prepared_plan_never_grants_root`

Backs the launcher's half, in [Security](../security.md#grants-and-precedence): "At both levels the policy builder and launcher refuse `/` as workspace or write grant."

If path preparation succeeds at `full` or `partial`, the workspace is not `/` and no write grant's source is `/`.

```lean
theorem prepared_plan_never_grants_root {R : Type}
    (resolveInst : core.ops.function.FnMut R std.path.Path (Option std.path.PathBuf))
    (before after : Plan) (cwd : std.path.PathBuf) (resolve : R)
    (h : Plan.prepare_paths resolveInst before cwd resolve =
      ok (core.result.Result.Ok (), after))
    (confined : after.isolation = Isolation.Full ∨ after.isolation = Isolation.Partial) :
    ∃ root, std.path.Path.new Str.Insts.CoreConvertAsRefOsStr (toStr "/") = ok root ∧
      std.path.PathBuf.Insts.CoreCmpPartialEqShared0Path.eq after.policy.cwd root = ok false ∧
      ∀ grant ∈ after.policy.extra_rw_paths.val, SourceIsNot root after.policy grant
```

The name it uses, from [`Root.lean`](Launcher/Root.lean):

```lean
/-- The source that `policy` gives for the write grant `grant` is not `root`, by `==`. -/
def SourceIsNot (root : std.path.Path) (policy : Policy) (grant : std.path.PathBuf) : Prop :=
  ∃ path source, std.path.PathBuf.Insts.CoreOpsDerefDerefPath.deref grant = ok path ∧
    grant_source policy path = ok source ∧
    std.path.Path.Insts.CoreCmpPartialEqPath.eq source root = ok false
```

Conditions:

- The theorem covers the prepared plan (`after`) that the launcher runs.
- "`full` or `partial`" means the plan's `isolation` field is `Isolation::Full` or `Isolation::Partial`.
  The theorem does not cover how `decide` sets that field from the policy's text.
- "Is not `/`" means that `==` with `Path::new("/")` answered false.
  That comparison goes by components and resolves no `..`.
- "A write grant's source" is what `grant_source` answers for the prepared policy.
  `grant_source_congr` proves that updating `hide_paths` after the check leaves the result of `grant_source` unchanged.

Assumes [`vec_into_iter`](#assumed-facts-about-rusts-standard-library).

Does not say:

- that `grant_source` finds the right entry: its `position` is opaque.
  The theorem holds for whatever it answers, and the grant passes call the same function.
- that the paths are real paths.
  A path that reaches `/` only through `..` or a link fails the `==` test for `/` (the policy builder supplies resolved paths).
- anything about a grant of a folder that holds nearly everything, about read grants, or about a plan that is not confined
- what `real_paths` puts into `hide_paths`

### `write_under_system_bind_fails`

Backs, in [Security](../security.md#grants-and-precedence): "A write under a read-only system bind fails the launch".

In any pass except `ThroughMasks`, a write grant under a system folder is an error unless the pass excludes it or `exists` returns false for its source.

```lean
theorem write_under_system_bind_fails {E : Type}
    (existsInst : core.ops.function.FnMut E std.path.Path Bool) (pass : GrantPass)
    (policy : Policy) (masks : Slice std.path.PathBuf) (exist exist1 : E) (path : std.path.Path)
    (answer : Option (core.result.Result Grant String))
    (h : GrantPass.grant existsInst pass policy masks exist path GrantAccess.Write =
      ok (answer, exist1))
    (hpass : pass ≠ GrantPass.ThroughMasks) (hunder : under_system_bind path = ok true) :
    (∃ message, answer = some (core.result.Result.Err message)) ∨
    (answer = none ∧
      (GrantPass.includes pass policy masks path = ok false ∨
        ∃ source, grant_source policy path = ok source ∧
          existsInst.call_mut exist source = ok (false, exist1)))
```

Conditions:

- "Is an error" means that the decision for this grant (`GrantPass::grant`) is an error.
  We read the line in `filesystem.rs` that passes the error up to stop the launch (no proof covers it).
- "Under a system folder" means that `under_system_bind(name)` answered true.
- The pass is not `ThroughMasks`, which does not ask `under_system_bind`.
- A grant that the pass does not include, or whose source does not exist, is skipped and not refused.

Assumes none of the [standard library facts](#assumed-facts-about-rusts-standard-library).
No proof looks into `under_system_bind`, a function of the launcher: it calls `any` over a slice and `starts_with`, which are opaque.
The proofs do not show:

- that it answers true exactly for the names at or below one of the seven folders of `system_binds()`
- that `system_binds()` lists every folder the launcher binds read-only (`system_steps` walks the same list)
- anything about `..` or links in names: `under_system_bind` checks the grant's name as written, not its source

Does not say:

- anything about read grants under a system folder, or about which grants succeed
- that the iterator `grants` asks for every write grant in each pass
- anything about a write grant with another name whose source is a system folder

### `write_under_system_bind_fails_in_a_pass`

Backs the same sentence.

For a write grant under a system folder, the pass outside the workspace or the pass inside it returns an error if `exists` always reports the grant's source as present.

```lean
theorem write_under_system_bind_fails_in_a_pass {E : Type}
    (existsInst : core.ops.function.FnMut E std.path.Path Bool)
    (policy : Policy) (masks : Slice std.path.PathBuf) (out out1 ins ins1 : E)
    (path : std.path.Path) (outside inside : Option (core.result.Result Grant String))
    (ho : GrantPass.grant existsInst GrantPass.Outside policy masks out path GrantAccess.Write =
      ok (outside, out1))
    (hi : GrantPass.grant existsInst GrantPass.Inside policy masks ins path GrantAccess.Write =
      ok (inside, ins1))
    (hunder : under_system_bind path = ok true)
    (hexists : ∀ source, grant_source policy path = ok source → ∀ state answer,
      existsInst.call_mut state source = ok answer → answer.1 = true) :
    (∃ message, outside = some (core.result.Result.Err message)) ∨
    (∃ message, inside = some (core.result.Result.Err message))
```

Conditions: those of `write_under_system_bind_fails`, and:

- In every state where `exists` returns an answer for the grant's source, that answer must be true.
  In the launcher `exists` is a lookup in the map of opened sources.
- [`root_steps_order`](#root_steps_order) proves that these two passes come before `ThroughMasks` in the list of steps.

The same standard library assumptions and limits apply as for `write_under_system_bind_fails`.

### `partial_rules_no_unchecked_write`

Backs, in [Security](../security.md#grants-and-precedence): "skips write grants that would cover a protected path".

Under `partial` with at least one protected path, each Landlock rule from `partial_rules` belongs to one of the three kinds that carry the protected set for checks or has only read rights or a device's file rights.

```lean
theorem partial_rules_no_unchecked_write (sets : LandlockSets) (policy : Policy)
    (protected_ : PathSet) (rules : alloc.vec.Vec FsRule)
    (h : LandlockSets.partial_rules sets policy protected_ = ok rules)
    (hp : std.collections.hash.set.HashSet.is_empty protected_ = ok false) :
    ∀ rule ∈ rules.val, Allowed sets policy protected_ rule
```

The names it uses, from [`Rules.lean`](Launcher/Rules.lean):

```lean
abbrev Rights := enumflags2.BitFlags landlock.fs.AccessFs Std.U64
abbrev PathSet :=
  std.collections.hash.set.HashSet std.path.PathBuf std.hash.random.RandomState alloc.alloc.Global

/-- `rights` is the one right `right`, as `fixed` converts it. -/
def Only (right : landlock.fs.AccessFs) (rights : Rights) : Prop :=
  enumflags2.BitFlags.Insts.CoreConvertFrom.from landlock.fs.AccessFs.Insts.Enumflags2BitFlagU64
    right = ok rights

/-- `rights` is `self.read | AccessFs::WriteFile`. -/
def ReadAndWriteFile (sets : LandlockSets) (rights : Rights) : Prop :=
  enumflags2.BitFlags.Insts.CoreOpsBitBitOrBBitFlags.bitor
    landlock.fs.AccessFs.Insts.Enumflags2BitFlagU64
    (core.convert.IntoFrom (enumflags2.BitFlags.Insts.CoreConvertFrom
      landlock.fs.AccessFs.Insts.Enumflags2BitFlagU64))
    sets.read landlock.fs.AccessFs.WriteFile = ok rights

/-- The rules that `partial` may have. -/
def Allowed (sets : LandlockSets) (policy : Policy) (protected_ : PathSet) : FsRule → Prop
  -- The three kinds that check protected paths carry the set they were given.
  | .HostWrite _ _ set | .SourceWrite _ _ set | .Walk _ _ set => set = protected_
  | .OptionalWithPath _ rights _ => rights = sets.read
  | .Source path rights _ => rights = sets.read ∨
      (ReadAndWriteFile sets rights ∧ ∃ device ∈ policy.extra_device_paths.val,
        std.path.PathBuf.Insts.CoreOpsDerefDerefPath.deref device = ok path)
  | .Optional path rights _ => Only .ReadFile rights ∨
      (Only .WriteFile rights ∧ ∃ file ∈ [toStr "/dev/null", toStr "/dev/zero", toStr "/dev/full"],
        std.path.Path.new Str.Insts.CoreConvertAsRefOsStr file = ok path)
  | .Required _ _ _ => False
```

Conditions:

- "With at least one protected path" means that `protect_set.is_empty()` answered false.
- The three kinds that carry the protected set for checks are `HostWrite`, `SourceWrite` and `Walk`.
  Each carries the exact set that `partial_rules` received.
- "Only read rights" means `self.read` for `Source` or `OptionalWithPath`, or `ReadFile` alone for `Optional` (the launcher uses its fixed device list).
- "A device's file rights" are `self.read | WriteFile` on a path of `extra_device_paths`, or `WriteFile` alone on `/dev/null`, `/dev/zero` or `/dev/full`.
- No rule is `Required`.

Assumes [four facts](#assumed-facts-about-rusts-standard-library): `array_into_iter`, `split_first_parts`, `vec_extend_vec` and `vec_into_iter`.

Does not say:

- that the launcher runs the check for the three kinds (`grant_write` and `grant_rw_carved` in `landlock.rs`).
  `carve_grant` covers one step of the walk.
- what a right means to the kernel, or that `landlock_sets` puts only read rights into `read`: the theorem holds for any `LandlockSets`
- that a path of `extra_device_paths` is a device.
  We read the check in `sources.rs` that rejects other files (no proof covers it).
- anything about which paths get a rule, a missing rule, or the order of the rules
- anything about `full_rules`, or about `partial` without a protected path

### `root_steps_order`

Backs, in [Security](../security.md#grants-and-precedence): "Protected workspace paths [...] become read-only after all grants" and "Masks cover the result."
The first sentence says more than the theorem: protection comes after the grant passes outside and inside the workspace, and before the pass for grants inside a mask.
[What no proof covers](#what-no-proof-covers) names the refusal that the sentence rests on.

For every policy, the steps of the root under `full` end in this order: the grants outside the workspace, the workspace, the grants inside it, protection, the masks, the pass for grants inside a mask, the seal of the masks, the links in `HOME`, and the pivot.
Every earlier tree is read-only, and no earlier step is `Grants`, `Protect`, `Mask`, `SealMasks`, `HomeLinks` or `Pivot`.

```lean
theorem root_steps_order (policy : Policy) (stage root : std.path.Path)
    (steps : alloc.vec.Vec RootStep) (h : root_steps policy stage root = ok steps) :
    ∃ early workspace writable cwd hidden_file links old_root,
      steps.val = early ++ [
        .Grants .Outside,
        .Tree workspace writable .Required,
        .Grants .Inside,
        .Protect (alloc.vec.Vec.deref policy.extra_protect_paths) cwd,
        .Mask (alloc.vec.Vec.deref policy.hide_paths) hidden_file,
        .Grants .ThroughMasks,
        .SealMasks,
        .HomeLinks links,
        .Pivot old_root] ∧
      (∀ step ∈ early, Early step) ∧
      RW_FLOOR = ok writable ∧
      std.path.PathBuf.Insts.CoreOpsDerefDerefPath.deref policy.cwd = ok workspace.source ∧
      std.path.PathBuf.Insts.CoreCloneClone.clone workspace.target = ok cwd
```

The name it uses, from [`Order.lean`](Launcher/Order.lean):

```lean
/-- A step before the grants: no grant, protection, mask, link or pivot, and a tree is read-only. -/
def Early : RootStep → Prop
  | .Tree _ floor _ => RO_FLOOR = ok floor
  | .Grants _ | .Protect _ _ | .Mask _ _ | .SealMasks | .HomeLinks _ | .Pivot _ => False
  | _ => True
```

Conditions:

- "A tree" is a `Tree` step.
  "Read-only" means the tree's floor is `RO_FLOOR`, and "writable" means its floor is `RW_FLOOR`.
- The workspace tree has source `policy.cwd` and floor `RW_FLOOR`.
- Each `Grants` step stands for a whole pass, and the theorem does not look inside it.
  Write grants are writable too, and are not `Tree` steps.
- The jail's own `tmpfs` mounts (the root, `/tmp`, `/dev/shm`) are writable.
  They are `Mount` steps, not `Tree` steps for host folders.

Assumes [two facts](#assumed-facts-about-rusts-standard-library): `array_into_iter` and `split_first_parts`.

Does not say:

- that the last mount at a path wins: that is the kernel's rule
- that the launcher runs the steps in this order (one loop over the list in `filesystem.rs`), or what it does for each step
- anything about the grants inside a pass, their order or their flags, or that the last pass takes only grants inside a mask (`GrantPass::includes`)
- where the first steps mount, or which system folders they list
- that protection or masks cover the right places.
  The theorem says that these steps get the whole lists `extra_protect_paths` and `hide_paths`.

### `only_the_workspace_is_a_writable_tree`

Backs, for the plan, in [Security](../security.md#grants-and-precedence): "System paths and operator tools are read-only."

Every `Tree` step with the writable floor has the workspace as its source (the Rust code gives system and tool trees the read-only floor).

```lean
theorem only_the_workspace_is_a_writable_tree (policy : Policy) (stage root : std.path.Path)
    (steps : alloc.vec.Vec RootStep) (h : root_steps policy stage root = ok steps)
    (hflags : RO_FLOOR ≠ RW_FLOOR) (mount : MountSpec) (floor : nix.mount.linux.MsFlags)
    (failure : TreeFailure) (hstep : .Tree mount floor failure ∈ steps.val)
    (hwritable : RW_FLOOR = ok floor) :
    std.path.PathBuf.Insts.CoreOpsDerefDerefPath.deref policy.cwd = ok mount.source
```

Conditions: those of `root_steps_order`, and:

- The two floors differ (`RO_FLOOR ≠ RW_FLOOR`).
  The proof assumes this because Aeneas leaves the flag type opaque.
  The crate's test `a_floor_is_set_in_the_kernels_numbers_and_a_writable_one_clears_read_only` checks `floor_attributes` for both floors against the kernel's numbers, and expects a different result for each.
- Write grants and the jail's own `tmpfs` mounts are writable too, and are not trees here.

Assumes the same as `root_steps_order`.

The theorem has the same limits as `root_steps_order` and does not show that the kernel applies the floor.

## Assumed facts about Rust's standard library

Aeneas leaves these functions of the standard library opaque.
The proofs assume twelve facts about them, the axioms of [`StdFacts.lean`](Launcher/StdFacts.lean).
Each axiom cites the lines where we read the fact in the source for the run's Rust nightly.

[`facts.rs`](facts.rs) tests all twelve against that nightly's standard library.
It builds all 5,461 paths of up to 6 characters from `/`, `.`, `a` and `b`, plus shorter lists for `any_unfold` and the tests that stop at 4 or 3 characters.
It tests no other characters.
It prints one line per fact that passes and exits with an error on the first failure.

| Fact | What is assumed | Cases run | Run on |
|---|---|---|---|
| `any_unfold` | `Iterator::any`, unless an iterator overrides it, takes one item from `next`, answers false at the end, answers true if the test is true, and otherwise goes on with the rest | 26,713 | An iterator with only `next`, for every list of up to 12 answers, and the iterator of a `HashSet` of one or two paths with the launcher's two tests. Any other iterator: only read |
| `array_into_iter` | `into_iter` of an array gives its items in order (`core/src/array/iter.rs`, lines 59 and 245) | 27,290 | Arrays of 0, 1, 5, 6 and 7 texts. Any other type or length: only read |
| `chain_yields` | `a.chain(b)` gives the items of `a`, then those of `b.into_iter()` | 116,606 | Two path iterators (up to 4 characters) and two slice iterators. Any other: only read |
| `from_iter_components` | On Unix only, a `PathBuf` keeps exactly the components you collect from one path followed by those of another after you skip at least its first component | 3,268,485 | A path of up to 4 characters, then each such suffix of a path of up to 6, using `chain` on the two iterators. Other iterators: only read |
| `path_buf_as_ref` | For a `PathBuf`, `as_ref` to `&Path` gives the same result as `deref` | 5,461 | All paths: the same address and length |
| `path_buf_eq_components` | Two `PathBuf`s that are `==` have the same components | 25,789 | All equal pairs |
| `path_into_iter` | `into_iter` of a `&Path` is `Path::iter` | 5,461 | All paths |
| `ref_as_ref` | `as_ref` of a `&T` is `as_ref` of the `T` | 16,383 | The types `PathBuf`, `Path` and `OsStr`. Any other type: only read |
| `split_first_parts` | `split_first` answers `None` for an empty slice, and otherwise the first item and the slice of the others (`core/src/slice/mod.rs`, line 202) | 58,653 | Every part of the list of the 341 texts with up to 4 characters. Any other type: only read |
| `strip_prefix_components` | `strip_prefix` succeeds when the path's components begin with the base's, and returns the rest of them | 117,614 | All pairs of paths where one begins with the other |
| `vec_extend_vec` | `a.extend(b)`, for two `Vec`s, puts the items of `b` after those of `a`, in order (`alloc/src/vec/mod.rs`, line 4304, and `alloc/src/vec/spec_extend.rs`, line 31) | 3,741 | Every beginning of the list of the 85 texts with up to 3 characters, extended by texts that follow it. Any other type: only read |
| `vec_into_iter` | `into_iter` of a `&Vec` is the iterator over its slice, at the start | 1,025 | A `Vec<String>` of each length from 0 to 1,024. Any other type: only read |

## What no proof covers

- What a theorem leaves out, listed under it.
- The Linux kernel and the launcher code that carries out the plan: mounts, Landlock calls, the seccomp filter, sessions and jobs.
- The policy builder in agent6, which gives the launcher its paths.
- The plan's other parts: the setup steps, the mount flags, the devices under `full`, `/proc` and the seccomp tables.
- The Landlock rules under `full` (`full_rules`).
- That the read set of `landlock_sets` holds only read rights.
- That the two floors of the root, `RO_FLOOR` and `RW_FLOOR`, differ: a test of the crate covers it, Lean does not.
- The startup check that refuses extra read or write paths inside `hide_paths`.
  The proved order is both grant passes, then protection, then the masks, then the pass for grants inside a mask.
  The claim that protected paths become read-only "after all grants" relies on this startup check in [Security](../security.md#masks-and-refusals): "Jailed runs refuse extra read or write paths inside `hide_paths`".
- The launcher on macOS.

## Run the proofs

The [proofs workflow](https://github.com/agent6-dev/agent6/actions/workflows/proofs.yml) runs the four commands below on GitHub.
You can start it by hand or by publishing a release (the tests and the `ci` workflow neither run nor need it).
A run translates the Rust of the commit it runs on and checks the proofs against that; the translation is not in the repository.

You need Linux on x86_64 with glibc 2.34 or later, `rustup`, `curl`, `git`, a C compiler, about 14 GB of disk and 6 GB of memory.
From the checkout, with a folder of your choice for `DIR`:

```bash
docs/sandbox/install.sh DIR
docs/sandbox/extract.sh DIR
docs/sandbox/check-proofs.sh DIR
docs/sandbox/facts.sh DIR
```

1. `install.sh` downloads Aeneas with Charon, the Rust nightly, Lean and the Lean packages.
2. `extract.sh` translates the planning functions.
3. `check-proofs.sh` checks the proofs of the eight theorems.
   A good run ends with `Build completed successfully`.
4. `facts.sh` runs `facts.rs`.

Each command exits with an error when its step fails, and writes only to `DIR`.
After one complete run, the last three need no network.

If you change a function a theorem names, you may need to update the proof.
If you add a field to `Policy` or remove one, update the lemma `refuse_loop` in [`Root.lean`](Launcher/Root.lean).

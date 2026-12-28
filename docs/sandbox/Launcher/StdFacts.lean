import Launcher.Funs
open Aeneas Aeneas.Std Result

/-! What the proofs assume of Rust's standard library. Aeneas leaves these functions opaque
(`FunsExternal.lean`); each axiom here is one property of the real function, read off the source lines it
names. The lines are those of the Rust nightly that comes with Aeneas. -/

namespace jail.std_facts

noncomputable abbrev protectIter :=
  std.collections.hash.set.Iter.Insts.CoreIterTraitsIteratorIteratorSharedAK std.path.PathBuf

/-- The `HashSet<PathBuf>` iterator overrides `fold` but uses the default `any` and `try_fold` (std/src/collections/hash/set.rs, lines 1711 to 1734).
`any` stops `try_fold` at the first true answer (core/src/iter/traits/iterator.rs, line 2906).
`try_fold` loops over `next` (line 2500). -/
axiom any_unfold {F : Type} (C : core.ops.function.FnMut F std.path.PathBuf Bool)
    (it : std.collections.hash.set.Iter std.path.PathBuf) (f : F) :
    core.iter.traits.iterator.Iterator.any.default protectIter C it f = (do
      let (item, it1) ← protectIter.next it
      match item with
      | none => ok (false, it1)
      | some x =>
        let (found, f1) ← C.call_mut f x
        if found then ok (true, it1)
        else core.iter.traits.iterator.Iterator.any.default protectIter C it1 f1)

/-- The loop itself, written in Lean. No proof uses it: it shows that `any_unfold` can hold. -/
def anyLoop {S F T : Type} (I : core.iter.traits.iterator.Iterator S T)
    (C : core.ops.function.FnMut F T Bool) (it : S) (f : F) : Result (Bool × S) := do
  let (item, it1) ← I.next it
  match item with
  | none => ok (false, it1)
  | some x =>
    let (found, f1) ← C.call_mut f x
    if found then ok (true, it1) else anyLoop I C it1 f1
partial_fixpoint

/-- `into_iter` of a `&Vec` is the iterator over its slice, at the start: alloc/src/vec/mod.rs,
line 4281. -/
axiom vec_into_iter {T : Type} (v : alloc.vec.Vec T) (it : core.slice.iter.Iter T)
    (h : SharedAVec.Insts.CoreIterTraitsCollectIntoIteratorSharedATIter.into_iter
      alloc.alloc.Global v = ok it) : it.slice.val = v.val ∧ it.i = 0

/-- Calling `next` again and again from `it` gives the items of the list in order, then `None`. -/
inductive YieldsAll {S T : Type} (next : S → Result (Option T × S)) : S → List T → Prop
  | nil {it it1 : S} : next it = ok (none, it1) → YieldsAll next it []
  | cons {it it1 : S} {x : T} {l : List T} :
      next it = ok (some x, it1) → YieldsAll next it1 l → YieldsAll next it (x :: l)

/-- `into_iter` of an array gives its items in order: core/src/array/iter.rs, lines 59 and 245. -/
axiom array_into_iter {T : Type} {N : Usize} (a : Array T N) (it : core.array.iter.IntoIter T N)
    (h : Array.Insts.CoreIterTraitsCollectIntoIteratorTIntoIter.into_iter a = ok it) :
    YieldsAll core.array.iter.IntoIter.Insts.CoreIterTraitsIteratorIterator.next it a.val

/-- `split_first` answers `None` for an empty slice, else the first item and the slice of the
others: core/src/slice/mod.rs, line 202. -/
axiom split_first_parts {T : Type} (s : Slice T) (o : Option (T × Slice T))
    (h : core.slice.Slice.split_first s = ok o) :
    (s.val = [] ∧ o = none) ∨ ∃ x rest, o = some (x, rest) ∧ s.val = x :: rest.val

/-- `a.extend(b)`, for two `Vec`s, puts the items of `b` after those of `a`, in order:
alloc/src/vec/mod.rs, line 4304, and alloc/src/vec/spec_extend.rs, line 31. -/
axiom vec_extend_vec {T : Type} (a b out : alloc.vec.Vec T)
    (h : alloc.vec.Vec.Insts.CoreIterTraitsCollectExtend.extend alloc.alloc.Global
      (core.iter.traits.collect.IntoIteratorVec T) a b = ok out) : out.val = a.val ++ b.val

/-- `path.iter()` gives these components: `/`, `.` or `..` as such, or a name. -/
def Components (path : std.path.Path) (l : List std.ffi.os_str.OsStr) : Prop :=
  ∃ it, std.path.Path.iter path = ok it ∧
    YieldsAll std.path.Iter.Insts.CoreIterTraitsIteratorIteratorSharedAOsStr.next it l

/-- The same for the path that a `PathBuf` holds. -/
def BufComponents (buf : std.path.PathBuf) (l : List std.ffi.os_str.OsStr) : Prop :=
  ∃ path, std.path.PathBuf.Insts.CoreOpsDerefDerefPath.deref buf = ok path ∧ Components path l

/-- `as_ref` of a `&T` is `as_ref` of the `T`: core/src/convert/mod.rs, line 714. -/
axiom ref_as_ref {T U : Type} (C : core.convert.AsRef T U) (x : T) :
    Shared0T.Insts.CoreConvertAsRef.as_ref C x = C.as_ref x

/-- `PathBuf::as_ref::<Path>` is its `deref`: std/src/path.rs, line 3920. -/
axiom path_buf_as_ref (buf : std.path.PathBuf) :
    std.path.PathBuf.Insts.CoreConvertAsRefPath.as_ref buf =
      std.path.PathBuf.Insts.CoreOpsDerefDerefPath.deref buf

/-- `into_iter` of a `&Path` is `Path::iter`: std/src/path.rs, line 3938. -/
axiom path_into_iter (path : std.path.Path) :
    SharedAPath.Insts.CoreIterTraitsCollectIntoIteratorSharedAOsStrIter.into_iter path =
      std.path.Path.iter path

/-- `a.chain(b)` gives the items of `a`, then those of `b.into_iter()`:
core/src/iter/traits/iterator.rs, line 513, and core/src/iter/adapters/chain.rs, line 81. -/
axiom chain_yields {A B B' T : Type} (I : core.iter.traits.iterator.Iterator A T)
    (J : core.iter.traits.collect.IntoIterator B T B') (a : A) (b : B)
    (c : core.iter.adapters.chain.Chain A B')
    (h : core.iter.traits.iterator.Iterator.chain.default I J a b = ok c) :
    ∃ b', J.into_iter b = ok b' ∧ ∀ l1 l2, YieldsAll I.next a l1 → YieldsAll J.iteratorInst.next b' l2 →
      YieldsAll (core.iter.adapters.chain.Chain.Insts.CoreIterTraitsIteratorIterator
        I J.iteratorInst).next c (l1 ++ l2)

/-- PATH FACT. `path.strip_prefix(base)` succeeds when the components of `path` begin with those of
`base`, and what it returns has the rest of them: std/src/path.rs, lines 2736, 2777, 305 and 729. -/
axiom strip_prefix_components {P : Type} (C : core.convert.AsRef P std.path.Path)
    (path : std.path.Path) (base : P)
    (r : core.result.Result std.path.Path std.path.StripPrefixError)
    (h : std.path.Path.strip_prefix C path base = ok r) :
    ∃ b, C.as_ref base = ok b ∧ ∀ front rest, Components b front →
      Components path (front ++ rest) → ∃ p, r = core.result.Result.Ok p ∧ Components p rest

/-- PATH FACT. Collecting the components of a path `p`, followed by the end of the components of a
path `q`, gives a `PathBuf` with exactly these components. At least one component of `q` is left
out: with its first one, `/` would replace what came before and `.` would go. On Unix:
std/src/path.rs, lines 2033, 2055 and 1342. -/
axiom from_iter_components {S S' : Type}
    (C : core.iter.traits.collect.IntoIterator S std.ffi.os_str.OsStr S') (x : S) (it : S')
    (p q : std.path.Path) (named front rest : List std.ffi.os_str.OsStr) (buf : std.path.PathBuf)
    (hp : Components p named) (hq : Components q (front ++ rest)) (hfront : front ≠ [])
    (hx : C.into_iter x = ok it) (hit : YieldsAll C.iteratorInst.next it (named ++ rest))
    (h : std.path.PathBuf.Insts.CoreIterTraitsCollectFromIterator.from_iter
      (Shared0T.Insts.CoreConvertAsRef std.ffi.os_str.OsStr.Insts.CoreConvertAsRefPath)
      C x = ok buf) :
    BufComponents buf (named ++ rest)

/-- PATH FACT. Two `PathBuf`s that are `==` have the same components: std/src/path.rs, lines 2241
and 1027. -/
axiom path_buf_eq_components (a b : std.path.PathBuf)
    (h : std.path.PathBuf.Insts.CoreCmpPartialEqPathBuf.eq a b = ok true)
    (l : List std.ffi.os_str.OsStr) : BufComponents a l → BufComponents b l

end jail.std_facts

import Launcher.Lemmas
import Launcher.StdFacts
open Aeneas Aeneas.Std Result

/-! One step of the `partial` walk: `carve` answers `Grant` for an entry only if no protected path
is at or above it and, for a folder, none is below it. -/

namespace jail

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

/-- `any` answered false, and its test `f` keeps its state: `f` answered false for each item. -/
theorem any_false {S F T : Type} (I : core.iter.traits.iterator.Iterator S T)
    (C : core.ops.function.FnMut F T Bool) (f : F)
    (keeps : ∀ x b f1, C.call_mut f x = ok (b, f1) → f1 = f)
    {it : S} {x : T} (hx : Gives I it x) :
    ∀ it', core.iter.traits.iterator.Iterator.any.default I C it f = ok (false, it') →
      C.call_mut f x = ok (false, f) := by
  induction hx with
  | here hn =>
    intro it' h
    rw [std_facts.any_unfold] at h
    obtain ⟨⟨item, it2⟩, hn2, h⟩ := (bind_eq_ok_iff _ _ _).mp h
    rw [hn, Result.ok.injEq] at hn2
    cases hn2
    obtain ⟨⟨b, f1⟩, hc, h⟩ := (bind_eq_ok_iff _ _ _).mp h
    obtain rfl := keeps _ _ _ hc
    cases b with
    | true => simp at h
    | false => exact hc
  | later hn _ ih =>
    intro it' h
    rw [std_facts.any_unfold] at h
    obtain ⟨⟨item, it2⟩, hn2, h⟩ := (bind_eq_ok_iff _ _ _).mp h
    rw [hn, Result.ok.injEq] at hn2
    cases hn2
    obtain ⟨⟨b, f1⟩, hc, h⟩ := (bind_eq_ok_iff _ _ _).mp h
    obtain rfl := keeps _ _ _ hc
    cases b with
    | true => simp at h
    | false => exact ih it' h

/-- `shadows_protection` answers false only if no protected path is at or below `path`. -/
theorem shadows_protection_false (path : std.path.Path) (protect_set : ProtectSet)
    (h : system.plan.shadows_protection path protect_set = ok false) :
    ∀ prot, Protected protect_set prot → atOrBelow prot path = ok false := by
  rintro prot ⟨it, hit, hg⟩
  unfold system.plan.shadows_protection at h
  obtain ⟨it1, hit1, h⟩ := (bind_eq_ok_iff _ _ _).mp h
  obtain rfl : it = it1 := by simpa [hit] using hit1
  obtain ⟨⟨b, it'⟩, ha, h⟩ := (bind_eq_ok_iff _ _ _).mp h
  obtain rfl : b = false := by simpa using h
  have hc := any_false _ _ path (fun x b f1 hc => by
    obtain ⟨_, _, hc⟩ := (bind_eq_ok_iff _ _ _).mp hc
    obtain ⟨_, _, hc⟩ := (bind_eq_ok_iff _ _ _).mp hc
    simp at hc; exact hc.2.symm) hg it' ha
  obtain ⟨p, hp, hc⟩ := (bind_eq_ok_iff _ _ _).mp hc
  obtain ⟨b, hb, hc⟩ := (bind_eq_ok_iff _ _ _).mp hc
  obtain rfl : b = false := by simpa using hc
  exact (bind_eq_ok_iff _ _ _).mpr ⟨p, hp, hb⟩

/-- `carve` answers `Grant` only if no protected path is at or above `path` and, when `is_dir()`
answers true, no protected path is at or below it. -/
theorem carve_grant {D : Type} (isDirInst : core.ops.function.FnOnce D Unit Bool)
    (path : std.path.Path) (protect_set : ProtectSet) (is_dir : D)
    (h : system.plan.carve isDirInst path protect_set is_dir = ok system.plan.Carve.Grant) :
    (∀ prot, Protected protect_set prot → atOrAbove prot path = ok false) ∧
    (isDirInst.call_once is_dir () = ok true →
      ∀ prot, Protected protect_set prot → atOrBelow prot path = ok false) := by
  unfold system.plan.carve at h
  obtain ⟨it, hit, h⟩ := (bind_eq_ok_iff _ _ _).mp h
  obtain ⟨⟨b, it'⟩, ha, h⟩ := (bind_eq_ok_iff _ _ _).mp h
  cases b with
  | true => simp at h
  | false =>
    constructor
    · rintro prot ⟨it2, hit2, hg⟩
      obtain rfl : it = it2 := by simpa [hit] using hit2
      have hc := any_false _ _ path (fun x b f1 hc => by
        obtain ⟨_, _, hc⟩ := (bind_eq_ok_iff _ _ _).mp hc
        simp at hc; exact hc.2.symm) hg it' ha
      obtain ⟨b, hb, hc⟩ := (bind_eq_ok_iff _ _ _).mp hc
      obtain rfl : b = false := by simpa using hc
      exact hb
    · intro hd
      obtain ⟨b1, hd1, h⟩ := (bind_eq_ok_iff _ _ _).mp h
      obtain rfl : b1 = true := by simpa [hd] using hd1.symm
      obtain ⟨b2, hs, h⟩ := (bind_eq_ok_iff _ _ _).mp h
      cases b2 with
      | true => simp at h
      | false => exact shadows_protection_false path protect_set hs

end jail

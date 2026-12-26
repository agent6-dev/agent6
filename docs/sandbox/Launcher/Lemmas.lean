import Aeneas
open Aeneas Aeneas.Std Result

/-! Facts about Aeneas's own models that more than one proof uses. All are proved. -/

namespace jail

theorem bind_eq_ok_iff {α β : Type} (x : Result α) (f : α → Result β) (b : β) :
    (x >>= f) = ok b ↔ ∃ a, x = ok a ∧ f a = ok b := by
  constructor
  · intro h
    cases x with
    | ret a => exact ⟨a, rfl, by simpa using h⟩
    | vis i k => simp at h
    | div => simp at h
  · rintro ⟨a, rfl, h⟩; simpa using h

theorem push_ok {T : Type} (v : alloc.vec.Vec T) (x : T) (v1 : alloc.vec.Vec T)
    (h : alloc.vec.Vec.push v x = ok v1) : v1.val = v.val ++ [x] := by
  unfold alloc.vec.Vec.push at h
  dsimp only at h
  split at h
  · simp at h; subst h; simp
  · simp at h

/-- `out` is `v` with items at the end that all have the property `Q`. -/
def Grows {T : Type} (Q : T → Prop) (v out : alloc.vec.Vec T) : Prop :=
  ∃ l, out.val = v.val ++ l ∧ ∀ x ∈ l, Q x

theorem Grows.refl {T : Type} {Q : T → Prop} (v : alloc.vec.Vec T) : Grows Q v v :=
  ⟨[], by simp, by simp⟩

theorem Grows.trans {T : Type} {Q : T → Prop} {a b c : alloc.vec.Vec T} :
    Grows Q a b → Grows Q b c → Grows Q a c := by
  rintro ⟨l, hl, hq⟩ ⟨m, hm, hr⟩
  refine ⟨l ++ m, by simp [hm, hl], fun x hx => ?_⟩
  rcases List.mem_append.mp hx with h | h
  exacts [hq x h, hr x h]

theorem Grows.push {T : Type} {Q : T → Prop} {v v1 : alloc.vec.Vec T} {x : T}
    (h : alloc.vec.Vec.push v x = ok v1) (hx : Q x) : Grows Q v v1 :=
  ⟨[x], push_ok _ _ _ h, by simpa using hx⟩

theorem Grows.all {T : Type} {Q : T → Prop} {v out : alloc.vec.Vec T} (h : Grows Q v out)
    (hv : ∀ x ∈ v.val, Q x) : ∀ x ∈ out.val, Q x := by
  obtain ⟨l, hl, hq⟩ := h
  intro x hx
  rcases List.mem_append.mp (hl ▸ hx) with h | h
  exacts [hv x h, hq x h]

end jail

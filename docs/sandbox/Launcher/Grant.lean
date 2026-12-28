import Launcher.Lemmas
import Launcher.StdFacts
open Aeneas Aeneas.Std Result

/-! How `Outside` and `Inside` decide on a write grant under a system bind. -/

namespace jail
open _root_.jail.std_facts _root_.jail.system.plan.paths

def HasSystemPrefix (path : std.path.Path) : Prop :=
  ∃ binds, system.plan.system_binds = ok binds ∧ ∃ dir ∈ binds.val,
    std.path.Path.starts_with (Shared0T.Insts.CoreConvertAsRef Str.Insts.CoreConvertAsRefPath)
      path dir = ok true

theorem under_system_bind_iff (path : std.path.Path) (b : Bool)
    (h : under_system_bind path = ok b) :
    b = true ↔ HasSystemPrefix path := by
  unfold under_system_bind at h
  obtain ⟨binds, hbinds, h⟩ := (bind_eq_ok_iff _ _ _).mp h
  obtain ⟨it, hit, h⟩ := (bind_eq_ok_iff _ _ _).mp h
  have hl := array_into_iter _ _ hit
  clear hit
  simp [HasSystemPrefix, hbinds]
  generalize binds.val = dirs at hl ⊢
  induction hl with
  | nil hn =>
    unfold under_system_bind_loop at h
    simp [hn] at h
    subst b
    simp
  | cons hn _ ih =>
    unfold under_system_bind_loop at h
    simp [hn] at h
    obtain ⟨found, hfound, h⟩ := (bind_eq_ok_iff _ _ _).mp h
    cases found with
    | false => simpa [hfound] using ih h
    | true =>
      obtain rfl := Result.ok_injective h
      simp [hfound]

/-- `self != ThroughMasks` answers true for the two other passes. -/
theorem other_pass (pass : GrantPass) (hpass : pass ≠ GrantPass.ThroughMasks) :
    core.cmp.PartialEq.ne.trait_default GrantPass.Insts.CoreCmpPartialEqGrantPass pass
      GrantPass.ThroughMasks = ok true := by
  cases pass with
  | ThroughMasks => exact absurd rfl hpass
  | _ =>
    simp [core.cmp.PartialEq.ne.trait_default, core.cmp.PartialEq.ne.default,
      GrantPass.Insts.CoreCmpPartialEqGrantPass.eq, GrantPass.read_discriminant]

/-- Each pass except `ThroughMasks` rejects a write under a system bind unless it skips the name or the source is absent. -/
theorem write_under_system_bind_fails {E : Type}
    (existsInst : core.ops.function.FnMut E std.path.Path Bool) (pass : GrantPass)
    (policy : Policy) (masks : Slice std.path.PathBuf) (exist exist1 : E) (path : std.path.Path)
    (answer : Option (core.result.Result Grant String))
    (h : GrantPass.grant existsInst pass policy masks exist path GrantAccess.Write =
      ok (answer, exist1))
    (hpass : pass ≠ GrantPass.ThroughMasks) (hprefix : HasSystemPrefix path) :
    (∃ message, answer = some (core.result.Result.Err message)) ∨
    (answer = none ∧
      (GrantPass.includes pass policy masks path = ok false ∨
        ∃ source, grant_source policy path = ok source ∧
          existsInst.call_mut exist source = ok (false, exist1))) := by
  unfold GrantPass.grant at h
  obtain ⟨b, hb, h⟩ := (bind_eq_ok_iff _ _ _).mp h
  cases b with
  | false =>
    simp at h
    exact Or.inr ⟨h.1.symm, Or.inl hb⟩
  | true =>
    obtain ⟨source, hsource, h⟩ := (bind_eq_ok_iff _ _ _).mp h
    obtain ⟨⟨b1, e1⟩, hexists, h⟩ := (bind_eq_ok_iff _ _ _).mp h
    cases b1 with
    | false =>
      simp at h
      obtain ⟨rfl, rfl⟩ := h
      exact Or.inr ⟨rfl, Or.inr ⟨source, hsource, hexists⟩⟩
    | true =>
      obtain ⟨b2, hb2, h⟩ := (bind_eq_ok_iff _ _ _).mp h
      rw [other_pass pass hpass] at hb2
      obtain rfl := Result.ok_injective hb2
      obtain ⟨b3, hb3, h⟩ := (bind_eq_ok_iff _ _ _).mp h
      obtain rfl := (under_system_bind_iff path b3 hb3).mpr hprefix
      obtain ⟨_, _, h⟩ := (bind_eq_ok_iff _ _ _).mp h
      obtain ⟨_, _, h⟩ := (bind_eq_ok_iff _ _ _).mp h
      obtain ⟨_, _, h⟩ := (bind_eq_ok_iff _ _ _).mp h
      obtain ⟨_, _, h⟩ := (bind_eq_ok_iff _ _ _).mp h
      obtain ⟨message, _, h⟩ := (bind_eq_ok_iff _ _ _).mp h
      simp at h
      exact Or.inl ⟨message, h.1.symm⟩

/-- A path that the pass `Outside` does not include is one that the pass `Inside` includes. -/
theorem outside_or_inside (policy : Policy) (masks : Slice std.path.PathBuf) (path : std.path.Path)
    (h : GrantPass.includes GrantPass.Outside policy masks path = ok false) :
    GrantPass.includes GrantPass.Inside policy masks path = ok true := by
  simp only [GrantPass.includes] at h ⊢
  obtain ⟨b, hb, h⟩ := (bind_eq_ok_iff _ _ _).mp h
  cases b with
  | true => exact hb
  | false => simp at h

/-- If the source exists, `Outside` or `Inside` rejects a write under a system bind. -/
theorem write_under_system_bind_fails_in_a_pass {E : Type}
    (existsInst : core.ops.function.FnMut E std.path.Path Bool)
    (policy : Policy) (masks : Slice std.path.PathBuf) (out out1 ins ins1 : E)
    (path : std.path.Path) (outside inside : Option (core.result.Result Grant String))
    (ho : GrantPass.grant existsInst GrantPass.Outside policy masks out path GrantAccess.Write =
      ok (outside, out1))
    (hi : GrantPass.grant existsInst GrantPass.Inside policy masks ins path GrantAccess.Write =
      ok (inside, ins1))
    (hprefix : HasSystemPrefix path)
    (hexists : ∀ source, grant_source policy path = ok source → ∀ state answer,
      existsInst.call_mut state source = ok answer → answer.1 = true) :
    (∃ message, outside = some (core.result.Result.Err message)) ∨
    (∃ message, inside = some (core.result.Result.Err message)) := by
  rcases write_under_system_bind_fails _ _ _ _ _ _ _ _ ho (by simp) hprefix with
    he | ⟨_, hout | ⟨source, hs, hc⟩⟩
  · exact Or.inl he
  · rcases write_under_system_bind_fails _ _ _ _ _ _ _ _ hi (by simp) hprefix with
      he | ⟨_, hin | ⟨source, hs, hc⟩⟩
    · exact Or.inr he
    · rw [outside_or_inside _ _ _ hout] at hin
      simp at hin
    · simpa using hexists source hs _ _ hc
  · simpa using hexists source hs _ _ hc

end jail

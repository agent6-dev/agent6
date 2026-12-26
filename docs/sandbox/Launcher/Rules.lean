import Launcher.Lemmas
import Launcher.StdFacts
open Aeneas Aeneas.Std Result

/-! No unchecked folder write under `partial`: every rule that `partial_rules` lists, with at least
one protected path, checks the protected paths, only reads, or carries the rights for a device's
file. -/

namespace jail
open _root_.jail.std_facts _root_.jail.system.plan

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

variable {sets : LandlockSets} {policy : Policy} {protected_ : PathSet}

theorem workspace_rules_allowed (rules : alloc.vec.Vec FsRule)
    (h : LandlockSets.workspace_rules sets policy protected_ = ok rules)
    (hp : std.collections.hash.set.HashSet.is_empty protected_ = ok false) :
    ∀ rule ∈ rules.val, Allowed sets policy protected_ rule := by
  unfold LandlockSets.workspace_rules at h
  obtain ⟨b, hb, h⟩ := (bind_eq_ok_iff _ _ _).mp h
  rw [hp] at hb; obtain rfl := Result.ok_injective hb
  obtain ⟨p, _, h⟩ := (bind_eq_ok_iff _ _ _).mp h
  obtain rfl := Result.ok_injective h
  simp [Array.make, Allowed]

theorem device_rules_grow (rights : Rights) (hr : ReadAndWriteFile sets rights)
    (it : core.slice.iter.Iter std.path.PathBuf) (rules out : alloc.vec.Vec FsRule)
    (h : device_rules_loop it rules rights = ok out)
    (hit : ∀ d ∈ it.slice.val, d ∈ policy.extra_device_paths.val) :
    Grows (Allowed sets policy protected_) rules out := by
  unfold device_rules_loop at h
  simp only [core.slice.iter.IteratorSliceIter.next] at h
  split at h
  · rename_i hlt
    have hlt' : it.i < it.slice.val.length := by simpa using hlt
    have hmem : it.slice[it.i] ∈ it.slice.val := by
      rw [Slice.getElem_Nat_eq _ _ hlt']; exact List.getElem_mem hlt'
    obtain ⟨a, ha, h⟩ := (bind_eq_ok_iff _ _ _).mp h
    simp only [Result.ok.injEq] at ha; subst ha
    obtain ⟨p, hd, h⟩ := (bind_eq_ok_iff _ _ _).mp h
    obtain ⟨rules1, hpush, h⟩ := (bind_eq_ok_iff _ _ _).mp h
    exact (Grows.push hpush (Or.inr ⟨hr, _, hit _ hmem, hd⟩)).trans
      (device_rules_grow rights hr ⟨it.slice, it.i + 1⟩ rules1 out h hit)
  · obtain ⟨a, ha, h⟩ := (bind_eq_ok_iff _ _ _).mp h
    simp only [Result.ok.injEq] at ha; subst ha
    obtain rfl := Result.ok_injective h
    exact Grows.refl _
termination_by it.slice.val.length - it.i

theorem system_rules_grow (it : core.array.iter.IntoIter Str 6#usize) (l : List Str)
    (hl : YieldsAll core.array.iter.IntoIter.Insts.CoreIterTraitsIteratorIterator.next it l) :
    ∀ rules out : alloc.vec.Vec FsRule, system_rules_loop it rules sets.read = ok out →
      Grows (Allowed sets policy protected_) rules out := by
  induction hl with
  | nil hn =>
    intro rules out h
    unfold system_rules_loop at h
    obtain ⟨a, ha, h⟩ := (bind_eq_ok_iff _ _ _).mp h
    obtain rfl := Result.ok_injective (hn.symm.trans ha)
    obtain rfl := Result.ok_injective h
    exact Grows.refl _
  | cons hn _ ih =>
    intro rules out h
    unfold system_rules_loop at h
    obtain ⟨a, ha, h⟩ := (bind_eq_ok_iff _ _ _).mp h
    obtain rfl := Result.ok_injective (hn.symm.trans ha)
    obtain ⟨p, _, h⟩ := (bind_eq_ok_iff _ _ _).mp h
    obtain ⟨rules1, hpush, h⟩ := (bind_eq_ok_iff _ _ _).mp h
    exact (Grows.push hpush (by simp [Allowed])).trans (ih rules1 out h)

theorem write_rules_grow (rights : Rights) (names : Slice std.path.PathBuf)
    (rules out : alloc.vec.Vec FsRule)
    (h : write_rules rules policy names rights protected_ = ok out) :
    Grows (Allowed sets policy protected_) rules out := by
  unfold write_rules at h
  obtain ⟨o, ho, h⟩ := (bind_eq_ok_iff _ _ _).mp h
  rcases split_first_parts names o ho with ⟨_, rfl⟩ | ⟨x, rest, rfl, hrest⟩
  · obtain rfl := Result.ok_injective h
    exact Grows.refl _
  · obtain ⟨p, _, h⟩ := (bind_eq_ok_iff _ _ _).mp h
    obtain ⟨source, _, h⟩ := (bind_eq_ok_iff _ _ _).mp h
    obtain ⟨rules1, hpush, h⟩ := (bind_eq_ok_iff _ _ _).mp h
    exact (Grows.push hpush (by simp [Allowed])).trans (write_rules_grow rights rest rules1 out h)
termination_by names.val.length
decreasing_by simp [hrest]

theorem read_rules_grow (names : Slice std.path.PathBuf) (rules out : alloc.vec.Vec FsRule)
    (h : read_rules rules policy names sets.read = ok out) :
    Grows (Allowed sets policy protected_) rules out := by
  unfold read_rules at h
  obtain ⟨o, ho, h⟩ := (bind_eq_ok_iff _ _ _).mp h
  rcases split_first_parts names o ho with ⟨_, rfl⟩ | ⟨x, rest, rfl, hrest⟩
  · obtain rfl := Result.ok_injective h
    exact Grows.refl _
  · obtain ⟨p, _, h⟩ := (bind_eq_ok_iff _ _ _).mp h
    obtain ⟨source, _, h⟩ := (bind_eq_ok_iff _ _ _).mp h
    obtain ⟨rules1, hpush, h⟩ := (bind_eq_ok_iff _ _ _).mp h
    exact (Grows.push hpush (by simp [Allowed])).trans (read_rules_grow rest rules1 out h)
termination_by names.val.length
decreasing_by simp [hrest]

/-- Each rule of `fixed_rules` has the right it was called with, for one of the names. -/
theorem fixed_rules_grow {Q : FsRule → Prop} (right : landlock.fs.AccessFs) (names : Slice Str)
    (rules out : alloc.vec.Vec FsRule) (h : fixed_rules rules names right = ok out)
    (hq : ∀ file ∈ names.val, ∀ path rights,
      std.path.Path.new Str.Insts.CoreConvertAsRefOsStr file = ok path → Only right rights →
      Q (.Optional path rights file)) :
    Grows Q rules out := by
  unfold fixed_rules at h
  obtain ⟨o, ho, h⟩ := (bind_eq_ok_iff _ _ _).mp h
  rcases split_first_parts names o ho with ⟨_, rfl⟩ | ⟨x, rest, rfl, hrest⟩
  · obtain rfl := Result.ok_injective h
    exact Grows.refl _
  · obtain ⟨rule, hrule, hrules⟩ := (bind_eq_ok_iff _ _ _).mp h
    unfold fixed at hrule
    obtain ⟨p, hnew, hrule⟩ := (bind_eq_ok_iff _ _ _).mp hrule
    obtain ⟨rights, hrights, hrule⟩ := (bind_eq_ok_iff _ _ _).mp hrule
    obtain rfl := Result.ok_injective hrule
    obtain ⟨rules1, hpush, h1⟩ := (bind_eq_ok_iff _ _ _).mp hrules
    exact (Grows.push hpush (hq x (by simp [hrest]) p rights hnew hrights)).trans
      (fixed_rules_grow right rest rules1 out h1 fun file hn => hq file (by simp [hrest, hn]))
termination_by names.val.length
decreasing_by simp [hrest]

/-- With at least one protected path, every rule of `partial_rules` is `Allowed`. -/
theorem partial_rules_no_unchecked_write (sets : LandlockSets) (policy : Policy)
    (protected_ : PathSet) (rules : alloc.vec.Vec FsRule)
    (h : LandlockSets.partial_rules sets policy protected_ = ok rules)
    (hp : std.collections.hash.set.HashSet.is_empty protected_ = ok false) :
    ∀ rule ∈ rules.val, Allowed sets policy protected_ rule := by
  unfold LandlockSets.partial_rules at h
  obtain ⟨r0, h0, h⟩ := (bind_eq_ok_iff _ _ _).mp h
  obtain ⟨bf, hbf, h⟩ := (bind_eq_ok_iff _ _ _).mp h
  obtain ⟨r1, h1, h⟩ := (bind_eq_ok_iff _ _ _).mp h
  obtain ⟨p, _, h⟩ := (bind_eq_ok_iff _ _ _).mp h
  obtain ⟨r2, h2, h⟩ := (bind_eq_ok_iff _ _ _).mp h
  obtain ⟨r3, h3, h⟩ := (bind_eq_ok_iff _ _ _).mp h
  obtain ⟨r4, h4, h⟩ := (bind_eq_ok_iff _ _ _).mp h
  obtain ⟨r5, h5, h⟩ := (bind_eq_ok_iff _ _ _).mp h
  obtain ⟨r6, h6, h⟩ := (bind_eq_ok_iff _ _ _).mp h
  obtain ⟨reads, hreads, h⟩ := (bind_eq_ok_iff _ _ _).mp h
  obtain ⟨s3, hs3, h⟩ := (bind_eq_ok_iff _ _ _).mp h
  obtain ⟨v, hv, h⟩ := (bind_eq_ok_iff _ _ _).mp h
  obtain ⟨r7, h7, h⟩ := (bind_eq_ok_iff _ _ _).mp h
  obtain ⟨writes, hwrites, h⟩ := (bind_eq_ok_iff _ _ _).mp h
  obtain ⟨s4, hs4, h⟩ := (bind_eq_ok_iff _ _ _).mp h
  obtain ⟨v1, hv1, h⟩ := (bind_eq_ok_iff _ _ _).mp h
  have g0 := workspace_rules_allowed r0 h0 hp
  unfold device_rules at h1
  obtain ⟨it, hit, h1⟩ := (bind_eq_ok_iff _ _ _).mp h1
  have g1 := (device_rules_grow (protected_ := protected_) bf hbf it r0 r1 h1
    (by simp [(vec_into_iter _ _ hit).1])).all g0
  have g2 := (Grows.push (Q := Allowed sets policy protected_) h2 (by simp [Allowed])).all g1
  have g3 := (write_rules_grow (sets := sets) _ _ _ _ h3).all g2
  unfold system_rules at h4
  obtain ⟨a, _, h4⟩ := (bind_eq_ok_iff _ _ _).mp h4
  obtain ⟨it4, hit4, h4⟩ := (bind_eq_ok_iff _ _ _).mp h4
  have g4 := (system_rules_grow (policy := policy) (protected_ := protected_) it4 _
    (array_into_iter _ _ hit4) _ _ h4).all g3
  have g5 := (read_rules_grow (protected_ := protected_) _ _ _ h5).all g4
  have g6 := (read_rules_grow (protected_ := protected_) _ _ _ h6).all g5
  have gv := (fixed_rules_grow (Q := Allowed sets policy protected_) _ _ _ _ hv
    fun _ _ _ _ _ hr => Or.inl hr).all (by simp)
  rw [← Result.ok_injective hs4, ← Result.ok_injective hwrites] at hv1
  have gv1 := (fixed_rules_grow (Q := Allowed sets policy protected_) _ _ _ _ hv1
    fun file hn _ _ hnew hr => Or.inr ⟨hr, file, by simpa [Array.to_slice, Array.make] using hn,
      hnew⟩).all (by simp)
  have e7 := vec_extend_vec _ _ _ h7
  have e8 := vec_extend_vec _ _ _ h
  intro rule hr
  rw [e8, e7, List.mem_append, List.mem_append] at hr
  rcases hr with (hr | hr) | hr
  exacts [g6 rule hr, gv rule hr, gv1 rule hr]

end jail

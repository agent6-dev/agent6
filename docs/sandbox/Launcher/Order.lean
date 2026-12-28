import Launcher.Lemmas
import Launcher.StdFacts
open Aeneas Aeneas.Std Result

/-! The order of the root under `full`: `root_steps` ends with the grants outside the workspace, the
workspace, the grants inside it, protection, masks, the grants inside a mask, and their seal. -/

namespace jail
open _root_.jail.std_facts _root_.jail.system.plan

/-- A step before the grants: no grant, protection, mask, home link or pivot, and a tree is
read-only. -/
def Early : RootStep → Prop
  | .Tree _ floor _ => RO_FLOOR = ok floor
  | .Grants _ | .Protect _ _ | .Mask _ _ | .SealMasks | .HomeLinks _ | .Pivot _ => False
  | _ => True

theorem tmpfs_early {source : std.path.Path} {target : std.path.PathBuf} {options : Str}
    {step : RootStep} (h : tmpfs source target options = ok step) : Early step := by
  unfold tmpfs at h
  obtain ⟨_, _, h⟩ := (bind_eq_ok_iff _ _ _).mp h
  obtain rfl := Result.ok_injective h
  simp [Early]

theorem system_steps_grow (root : std.path.Path) (flags : nix.mount.linux.MsFlags)
    (it : core.array.iter.IntoIter Str 7#usize) (l : List Str)
    (hl : YieldsAll core.array.iter.IntoIter.Insts.CoreIterTraitsIteratorIterator.next it l) :
    ∀ steps out : alloc.vec.Vec RootStep, system_steps_loop it steps root flags = ok out →
      Grows Early steps out := by
  induction hl with
  | nil hn =>
    intro steps out h
    unfold system_steps_loop at h
    obtain ⟨a, ha, h⟩ := (bind_eq_ok_iff _ _ _).mp h
    obtain rfl := Result.ok_injective (hn.symm.trans ha)
    obtain rfl := Result.ok_injective h
    exact Grows.refl _
  | cons hn _ ih =>
    intro steps out h
    unfold system_steps_loop at h
    obtain ⟨a, ha, h⟩ := (bind_eq_ok_iff _ _ _).mp h
    obtain rfl := Result.ok_injective (hn.symm.trans ha)
    obtain ⟨p, _, h⟩ := (bind_eq_ok_iff _ _ _).mp h
    obtain ⟨mount, _, h⟩ := (bind_eq_ok_iff _ _ _).mp h
    obtain ⟨floor, hfloor, h⟩ := (bind_eq_ok_iff _ _ _).mp h
    obtain ⟨steps1, hpush, h⟩ := (bind_eq_ok_iff _ _ _).mp h
    exact (Grows.push hpush hfloor).trans (ih steps1 out h)

theorem tool_steps_grow (policy : Policy) (root : std.path.Path) (flags : nix.mount.linux.MsFlags)
    (names : Slice std.path.PathBuf) (steps out : alloc.vec.Vec RootStep)
    (h : tool_steps steps policy names root flags = ok out) : Grows Early steps out := by
  unfold tool_steps at h
  obtain ⟨o, ho, h⟩ := (bind_eq_ok_iff _ _ _).mp h
  rcases split_first_parts names o ho with ⟨_, rfl⟩ | ⟨x, rest, rfl, hrest⟩
  · obtain rfl := Result.ok_injective h
    exact Grows.refl _
  · obtain ⟨_, _, h⟩ := (bind_eq_ok_iff _ _ _).mp h
    obtain ⟨_, _, h⟩ := (bind_eq_ok_iff _ _ _).mp h
    obtain ⟨_, _, h⟩ := (bind_eq_ok_iff _ _ _).mp h
    obtain ⟨floor, hfloor, h⟩ := (bind_eq_ok_iff _ _ _).mp h
    obtain ⟨steps1, hpush, h⟩ := (bind_eq_ok_iff _ _ _).mp h
    exact (Grows.push hpush hfloor).trans (tool_steps_grow policy root flags rest steps1 out h)
termination_by names.val.length
decreasing_by simp [hrest]

theorem named_devices_grow (root : std.path.Path)
    (it : core.array.iter.IntoIter Str 5#usize) (l : List Str)
    (hl : YieldsAll core.array.iter.IntoIter.Insts.CoreIterTraitsIteratorIterator.next it l) :
    ∀ steps out : alloc.vec.Vec RootStep, device_steps_loop0 it steps root = ok out →
      Grows Early steps out := by
  induction hl with
  | nil hn =>
    intro steps out h
    unfold device_steps_loop0 at h
    obtain ⟨a, ha, h⟩ := (bind_eq_ok_iff _ _ _).mp h
    obtain rfl := Result.ok_injective (hn.symm.trans ha)
    obtain rfl := Result.ok_injective h
    exact Grows.refl _
  | cons hn _ ih =>
    intro steps out h
    unfold device_steps_loop0 at h
    obtain ⟨a, ha, h⟩ := (bind_eq_ok_iff _ _ _).mp h
    obtain rfl := Result.ok_injective (hn.symm.trans ha)
    obtain ⟨_, _, h⟩ := (bind_eq_ok_iff _ _ _).mp h
    obtain ⟨_, _, h⟩ := (bind_eq_ok_iff _ _ _).mp h
    obtain ⟨_, _, h⟩ := (bind_eq_ok_iff _ _ _).mp h
    obtain ⟨steps1, hpush, h⟩ := (bind_eq_ok_iff _ _ _).mp h
    exact (Grows.push hpush (by simp [Early])).trans (ih steps1 out h)

theorem extra_devices_grow (root : std.path.Path) (it : core.slice.iter.Iter std.path.PathBuf)
    (steps out : alloc.vec.Vec RootStep) (h : device_steps_loop1 it steps root = ok out) :
    Grows Early steps out := by
  unfold device_steps_loop1 at h
  simp only [core.slice.iter.IteratorSliceIter.next] at h
  split at h
  · rename_i hlt
    have hlt' : it.i < it.slice.val.length := by simpa using hlt
    obtain ⟨a, ha, h⟩ := (bind_eq_ok_iff _ _ _).mp h
    simp only [Result.ok.injEq] at ha; subst ha
    obtain ⟨_, _, h⟩ := (bind_eq_ok_iff _ _ _).mp h
    obtain ⟨_, _, h⟩ := (bind_eq_ok_iff _ _ _).mp h
    obtain ⟨_, _, h⟩ := (bind_eq_ok_iff _ _ _).mp h
    obtain ⟨steps1, hpush, h⟩ := (bind_eq_ok_iff _ _ _).mp h
    exact (Grows.push hpush (by simp [Early])).trans
      (extra_devices_grow root ⟨it.slice, it.i + 1⟩ steps1 out h)
  · obtain ⟨a, ha, h⟩ := (bind_eq_ok_iff _ _ _).mp h
    simp only [Result.ok.injEq] at ha; subst ha
    obtain rfl := Result.ok_injective h
    exact Grows.refl _
termination_by it.slice.val.length - it.i

/-- The steps of the root, in order. All but the last nine are `Early`. -/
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
      std.path.PathBuf.Insts.CoreCloneClone.clone workspace.target = ok cwd := by
  unfold root_steps at h
  obtain ⟨_, _, h⟩ := (bind_eq_ok_iff _ _ _).mp h
  obtain ⟨_, _, h⟩ := (bind_eq_ok_iff _ _ _).mp h
  obtain ⟨recursive, _, h⟩ := (bind_eq_ok_iff _ _ _).mp h
  obtain ⟨_, _, h⟩ := (bind_eq_ok_iff _ _ _).mp h
  obtain ⟨_, _, h⟩ := (bind_eq_ok_iff _ _ _).mp h
  obtain ⟨rs, hrs, h⟩ := (bind_eq_ok_iff _ _ _).mp h
  obtain ⟨_, _, h⟩ := (bind_eq_ok_iff _ _ _).mp h
  obtain ⟨_, _, h⟩ := (bind_eq_ok_iff _ _ _).mp h
  obtain ⟨_, _, h⟩ := (bind_eq_ok_iff _ _ _).mp h
  obtain ⟨rs1, hrs1, h⟩ := (bind_eq_ok_iff _ _ _).mp h
  obtain ⟨_, _, h⟩ := (bind_eq_ok_iff _ _ _).mp h
  obtain ⟨_, _, h⟩ := (bind_eq_ok_iff _ _ _).mp h
  obtain ⟨_, _, h⟩ := (bind_eq_ok_iff _ _ _).mp h
  obtain ⟨_, _, h⟩ := (bind_eq_ok_iff _ _ _).mp h
  obtain ⟨_, _, h⟩ := (bind_eq_ok_iff _ _ _).mp h
  obtain ⟨_, _, h⟩ := (bind_eq_ok_iff _ _ _).mp h
  obtain ⟨s0, hs0, h⟩ := (bind_eq_ok_iff _ _ _).mp h
  obtain ⟨s1, hs1, h⟩ := (bind_eq_ok_iff _ _ _).mp h
  obtain ⟨rs2, hrs2, h⟩ := (bind_eq_ok_iff _ _ _).mp h
  obtain ⟨s2, hs2, h⟩ := (bind_eq_ok_iff _ _ _).mp h
  obtain ⟨_, _, h⟩ := (bind_eq_ok_iff _ _ _).mp h
  obtain ⟨s3, hs3, h⟩ := (bind_eq_ok_iff _ _ _).mp h
  obtain ⟨s4, hs4, h⟩ := (bind_eq_ok_iff _ _ _).mp h
  obtain ⟨s5, hs5, h⟩ := (bind_eq_ok_iff _ _ _).mp h
  obtain ⟨s6, hs6, h⟩ := (bind_eq_ok_iff _ _ _).mp h
  obtain ⟨_, _, h⟩ := (bind_eq_ok_iff _ _ _).mp h
  obtain ⟨s7, hs7, h⟩ := (bind_eq_ok_iff _ _ _).mp h
  obtain ⟨rs3, hrs3, h⟩ := (bind_eq_ok_iff _ _ _).mp h
  obtain ⟨s8, hs8, h⟩ := (bind_eq_ok_iff _ _ _).mp h
  obtain ⟨_, _, h⟩ := (bind_eq_ok_iff _ _ _).mp h
  obtain ⟨s9, hs9, h⟩ := (bind_eq_ok_iff _ _ _).mp h
  obtain ⟨_, _, h⟩ := (bind_eq_ok_iff _ _ _).mp h
  obtain ⟨_, _, h⟩ := (bind_eq_ok_iff _ _ _).mp h
  obtain ⟨_, _, h⟩ := (bind_eq_ok_iff _ _ _).mp h
  obtain ⟨_, _, h⟩ := (bind_eq_ok_iff _ _ _).mp h
  obtain ⟨s10, hs10, h⟩ := (bind_eq_ok_iff _ _ _).mp h
  obtain ⟨_, _, h⟩ := (bind_eq_ok_iff _ _ _).mp h
  obtain ⟨s11, hs11, h⟩ := (bind_eq_ok_iff _ _ _).mp h
  obtain ⟨s12, hs12, h⟩ := (bind_eq_ok_iff _ _ _).mp h
  obtain ⟨p3, hp3, h⟩ := (bind_eq_ok_iff _ _ _).mp h
  obtain ⟨workspace, hworkspace, h⟩ := (bind_eq_ok_iff _ _ _).mp h
  obtain ⟨cwd, hcwd, h⟩ := (bind_eq_ok_iff _ _ _).mp h
  obtain ⟨writable, hwritable, h⟩ := (bind_eq_ok_iff _ _ _).mp h
  obtain ⟨s13, hs13, h⟩ := (bind_eq_ok_iff _ _ _).mp h
  obtain ⟨s14, hs14, h⟩ := (bind_eq_ok_iff _ _ _).mp h
  obtain ⟨s15, hs15, h⟩ := (bind_eq_ok_iff _ _ _).mp h
  obtain ⟨hidden_file, _, h⟩ := (bind_eq_ok_iff _ _ _).mp h
  obtain ⟨s16, hs16, h⟩ := (bind_eq_ok_iff _ _ _).mp h
  obtain ⟨s17, hs17, h⟩ := (bind_eq_ok_iff _ _ _).mp h
  obtain ⟨s18, hs18, h⟩ := (bind_eq_ok_iff _ _ _).mp h
  obtain ⟨_, _, h⟩ := (bind_eq_ok_iff _ _ _).mp h
  obtain ⟨links, _, h⟩ := (bind_eq_ok_iff _ _ _).mp h
  obtain ⟨s19, hs19, h⟩ := (bind_eq_ok_iff _ _ _).mp h
  obtain ⟨_, _, h⟩ := (bind_eq_ok_iff _ _ _).mp h
  obtain ⟨old_root, _, h⟩ := (bind_eq_ok_iff _ _ _).mp h
  -- The first steps, each `Early`.
  have g0 : ∀ step ∈ s0.val, Early step := by
    obtain rfl := Result.ok_injective hs0
    simpa [Array.make, Early] using ⟨tmpfs_early hrs, tmpfs_early hrs1⟩
  unfold system_steps at hs1
  obtain ⟨_, _, hs1⟩ := (bind_eq_ok_iff _ _ _).mp hs1
  obtain ⟨it, hit, hs1⟩ := (bind_eq_ok_iff _ _ _).mp hs1
  have g1 := (system_steps_grow _ _ _ _ (array_into_iter _ _ hit) _ _ hs1).all g0
  have g2 := (Grows.push hs2 (tmpfs_early hrs2)).all g1
  have g3 := (Grows.push (Q := Early) hs3 (by simp [Early])).all g2
  have g4 := (tool_steps_grow _ _ _ _ _ _ hs4).all g3
  have g5 := (Grows.push (Q := Early) hs5 (by simp [Early])).all g4
  unfold device_steps at hs6
  obtain ⟨_, _, hs6⟩ := (bind_eq_ok_iff _ _ _).mp hs6
  obtain ⟨it0, hit0, hs6⟩ := (bind_eq_ok_iff _ _ _).mp hs6
  obtain ⟨d, hd, hs6⟩ := (bind_eq_ok_iff _ _ _).mp hs6
  obtain ⟨it1, _, hs6⟩ := (bind_eq_ok_iff _ _ _).mp hs6
  have gd := (named_devices_grow _ _ _ (array_into_iter _ _ hit0) _ _ hd).all g5
  have g6 := (extra_devices_grow _ _ _ _ hs6).all gd
  have g7 := (Grows.push (Q := Early) hs7 (by simp [Early])).all g6
  have g8 := (Grows.push hs8 (tmpfs_early hrs3)).all g7
  have g9 := (Grows.push (Q := Early) hs9 (by simp [Early])).all g8
  have g10 := (Grows.push (Q := Early) hs10 (by simp [Early])).all g9
  have g11 := (Grows.push (Q := Early) hs11 (by simp [Early])).all g10
  -- The last nine, one push each.
  unfold system.plan.bind at hworkspace
  obtain ⟨_, _, hworkspace⟩ := (bind_eq_ok_iff _ _ _).mp hworkspace
  have hsource : workspace.source = p3 := by rw [← Result.ok_injective hworkspace]
  refine ⟨s11.val, workspace, writable, cwd, hidden_file, links, old_root, ?_, g11, hwritable,
    hsource ▸ hp3, hcwd⟩
  rw [push_ok _ _ _ h, push_ok _ _ _ hs19, push_ok _ _ _ hs18, push_ok _ _ _ hs17,
    push_ok _ _ _ hs16, push_ok _ _ _ hs15, push_ok _ _ _ hs14, push_ok _ _ _ hs13,
    push_ok _ _ _ hs12]
  simp

/-- If the read-only flags differ from the writable ones, a writable tree is the workspace. -/
theorem only_the_workspace_is_a_writable_tree (policy : Policy) (stage root : std.path.Path)
    (steps : alloc.vec.Vec RootStep) (h : root_steps policy stage root = ok steps)
    (hflags : RO_FLOOR ≠ RW_FLOOR) (mount : MountSpec) (floor : nix.mount.linux.MsFlags)
    (failure : TreeFailure) (hstep : .Tree mount floor failure ∈ steps.val)
    (hwritable : RW_FLOOR = ok floor) :
    std.path.PathBuf.Insts.CoreOpsDerefDerefPath.deref policy.cwd = ok mount.source := by
  obtain ⟨early, workspace, writable, cwd, hidden_file, links, old_root, hsteps, hearly, _, hsource,
    _⟩ := root_steps_order policy stage root steps h
  rw [hsteps, List.mem_append] at hstep
  rcases hstep with hstep | hstep
  · exact absurd ((hearly _ hstep).trans hwritable.symm) hflags
  · simp at hstep
    obtain ⟨rfl, _⟩ := hstep
    exact hsource

end jail

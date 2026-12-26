import Launcher.Lemmas
import Launcher.StdFacts
open Aeneas Aeneas.Std Result

/-! The whole filesystem is never granted: after `prepare_paths` succeeds at `full` or `partial`,
the workspace is not `/` and no write grant's source is `/`. -/

namespace jail
open _root_.jail.std_facts _root_.jail.system.plan _root_.jail.system.plan.paths

/-- `grant_source` reads only `grant_sources` of the policy. -/
theorem grant_source_congr {policy policy' : Policy}
    (h : policy.grant_sources = policy'.grant_sources) (path : std.path.Path) :
    grant_source policy path = grant_source policy' path := by
  unfold grant_source
  rw [h]

/-- The source that `policy` gives for the write grant `grant` is not `root`, by `==`. -/
def SourceIsNot (root : std.path.Path) (policy : Policy) (grant : std.path.PathBuf) : Prop :=
  ∃ path source, std.path.PathBuf.Insts.CoreOpsDerefDerefPath.deref grant = ok path ∧
    grant_source policy path = ok source ∧
    std.path.Path.Insts.CoreCmpPartialEqPath.eq source root = ok false

/-- The loop over the write grants answers `Ok` only if no source from here on is `root`. -/
theorem refuse_loop (policy : Policy) (root : std.path.Path)
    (it : core.slice.iter.Iter std.path.PathBuf)
    (h : refuse_root_grant_loop it policy.isolation policy.cwd policy.argv policy.env
      policy.network policy.extra_ro_paths policy.extra_rw_paths policy.grant_sources policy.home
      policy.home_links policy.extra_device_paths policy.tool_paths policy.hide_paths
      policy.extra_protect_paths policy.timeout_s policy.memory_limit_mib policy.mode root =
        ok (core.result.Result.Ok ())) :
    ∀ grant ∈ it.slice.val.drop it.i, SourceIsNot root policy grant := by
  unfold refuse_root_grant_loop at h
  simp only [core.slice.iter.IteratorSliceIter.next] at h
  split at h
  · rename_i hlt
    have hlt' : it.i < it.slice.val.length := by simpa using hlt
    have hdrop : it.slice.val.drop it.i = it.slice[it.i] :: it.slice.val.drop (it.i + 1) := by
      rw [Slice.getElem_Nat_eq _ _ hlt']; exact List.drop_eq_getElem_cons hlt'
    obtain ⟨a, ha, h⟩ := (bind_eq_ok_iff _ _ _).mp h
    simp only [Result.ok.injEq] at ha; subst ha
    generalize it.slice[it.i] = grant at h hdrop
    obtain ⟨path, hpath, h⟩ := (bind_eq_ok_iff _ _ _).mp h
    obtain ⟨source, hsource, h⟩ := (bind_eq_ok_iff _ _ _).mp h
    obtain ⟨b, hb, h⟩ := (bind_eq_ok_iff _ _ _).mp h
    rw [hdrop]
    cases b with
    | true =>
      obtain ⟨_, _, h⟩ := (bind_eq_ok_iff _ _ _).mp h
      obtain ⟨_, _, h⟩ := (bind_eq_ok_iff _ _ _).mp h
      obtain ⟨_, _, h⟩ := (bind_eq_ok_iff _ _ _).mp h
      obtain ⟨_, _, h⟩ := (bind_eq_ok_iff _ _ _).mp h
      obtain ⟨_, _, h⟩ := (bind_eq_ok_iff _ _ _).mp h
      simp at h
    | false =>
      exact List.forall_mem_cons.mpr
        ⟨⟨path, source, hpath, hsource, hb⟩, refuse_loop policy root ⟨it.slice, it.i + 1⟩ h⟩
  · rename_i hge
    have : it.slice.val.length ≤ it.i := by simpa using hge
    simp [List.drop_eq_nil_of_le this]
termination_by it.slice.val.length - it.i

/-- `refuse_root_grant` answers `Ok` only if no write grant's source is `root`. -/
theorem refuse_root_grant_ok (policy : Policy) (root : std.path.Path)
    (h : refuse_root_grant policy root = ok (core.result.Result.Ok ())) :
    ∀ grant ∈ policy.extra_rw_paths.val, SourceIsNot root policy grant := by
  unfold refuse_root_grant at h
  obtain ⟨it, hit, h⟩ := (bind_eq_ok_iff _ _ _).mp h
  obtain ⟨hs, hi⟩ := vec_into_iter _ _ hit
  simpa [hs, hi] using refuse_loop policy root it h

/-- After `prepare_paths` succeeds at `full` or `partial`, the workspace of the plan is not `/`, and
no write grant of the plan has `/` as its source. -/
theorem prepared_plan_never_grants_root {R : Type}
    (resolveInst : core.ops.function.FnMut R std.path.Path (Option std.path.PathBuf))
    (before after : Plan) (cwd : std.path.PathBuf) (resolve : R)
    (h : Plan.prepare_paths resolveInst before cwd resolve =
      ok (core.result.Result.Ok (), after))
    (confined : after.isolation = Isolation.Full ∨ after.isolation = Isolation.Partial) :
    ∃ root, std.path.Path.new Str.Insts.CoreConvertAsRefOsStr (toStr "/") = ok root ∧
      std.path.PathBuf.Insts.CoreCmpPartialEqShared0Path.eq after.policy.cwd root = ok false ∧
      ∀ grant ∈ after.policy.extra_rw_paths.val, SourceIsNot root after.policy grant := by
  unfold Plan.prepare_paths at h
  obtain ⟨c, hc, h⟩ := (bind_eq_ok_iff _ _ _).mp h
  cases c with
  | false =>
    obtain ⟨v, _, h⟩ := (bind_eq_ok_iff _ _ _).mp h
    simp only [Result.ok.injEq, Prod.mk.injEq, true_and] at h
    subst h
    unfold Plan.confined at hc
    rcases confined with hf | hf <;> simp only at hf <;> simp [hf] at hc
  | true =>
    obtain ⟨root, hroot, h⟩ := (bind_eq_ok_iff _ _ _).mp h
    obtain ⟨b, hb, h⟩ := (bind_eq_ok_iff _ _ _).mp h
    cases b with
    | true =>
      obtain ⟨_, _, h⟩ := (bind_eq_ok_iff _ _ _).mp h
      simp at h
    | false =>
      obtain ⟨r, hr, h⟩ := (bind_eq_ok_iff _ _ _).mp h
      cases r with
      | Err e =>
        simp [core.result.Result.Insts.CoreOpsTry.branch,
          core.result.Result.Insts.CoreOpsTry_traitFromResidualResult.from_residual] at h
      | Ok u =>
        obtain ⟨cf, hcf, h⟩ := (bind_eq_ok_iff _ _ _).mp h
        simp only [core.result.Result.Insts.CoreOpsTry.branch, Result.ok.injEq] at hcf
        subst hcf
        obtain ⟨v, _, h⟩ := (bind_eq_ok_iff _ _ _).mp h
        simp only [Result.ok.injEq, Prod.mk.injEq, true_and] at h
        subst h
        refine ⟨root, hroot, hb, fun grant hg => ?_⟩
        obtain ⟨path, source, hp, hs, he⟩ := refuse_root_grant_ok _ _ hr grant hg
        exact ⟨path, source, hp, (grant_source_congr rfl path).trans hs, he⟩

end jail

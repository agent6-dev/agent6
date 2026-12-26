import Launcher.Lemmas
import Launcher.StdFacts
open Aeneas Aeneas.Std Result

/-! The masks reach every bind: `mask_places` names, for each bind and each hidden path at or below
the bind's source, the same place under the bind's name. -/

namespace jail
open _root_.jail.std_facts _root_.jail.system.plan.paths

/-- `places` has the place of `path` under the name of `bind_`, if `path` is at or below its source.
Paths are compared by their components. -/
def Reached (places : List std.path.PathBuf) (bind_ : Shown) (path : std.path.PathBuf) : Prop :=
  ∀ named source rest, BufComponents bind_.«name» named → BufComponents bind_.source source →
    source ≠ [] → BufComponents path (source ++ rest) →
    ∃ place ∈ places, BufComponents place (named ++ rest)

theorem Reached.mono {l l' : List std.path.PathBuf} (hl : ∀ x ∈ l, x ∈ l') {bind_ : Shown}
    {path : std.path.PathBuf} (h : Reached l bind_ path) : Reached l' bind_ path := by
  intro named source rest hn hs hne hp
  obtain ⟨place, hm, hc⟩ := h named source rest hn hs hne hp
  exact ⟨place, hl place hm, hc⟩

/-- For a path at or below the bind's source, `place_under` answers the same place under its name. -/
theorem place_under_some (bind_ : Shown) (path : std.path.Path) (o : Option std.path.PathBuf)
    (h : place_under bind_ path = ok o) {named source rest : List std.ffi.os_str.OsStr}
    (hn : BufComponents bind_.«name» named) (hs : BufComponents bind_.source source)
    (hne : source ≠ []) (hp : Components path (source ++ rest)) :
    ∃ place, o = some place ∧ BufComponents place (named ++ rest) := by
  unfold place_under at h
  obtain ⟨r, hr, h⟩ := (bind_eq_ok_iff _ _ _).mp h
  obtain ⟨b, hb, hstrip⟩ := strip_prefix_components _ _ _ _ hr
  obtain ⟨b1, hb1, hsc⟩ := hs
  replace hb := (path_buf_as_ref _).symm.trans ((ref_as_ref _ _).symm.trans hb)
  rw [hb1] at hb
  obtain rfl := Result.ok_injective hb
  obtain ⟨p, rfl, hpc⟩ := hstrip source rest hsc hp
  obtain ⟨n, hnd, h⟩ := (bind_eq_ok_iff _ _ _).mp h
  obtain ⟨i, hi, h⟩ := (bind_eq_ok_iff _ _ _).mp h
  obtain ⟨c, hc, h⟩ := (bind_eq_ok_iff _ _ _).mp h
  obtain ⟨buf, hbuf, h⟩ := (bind_eq_ok_iff _ _ _).mp h
  obtain ⟨n1, hn1, hnc⟩ := hn
  rw [hnd] at hn1; obtain rfl := Result.ok_injective hn1
  obtain ⟨i1, hi1, hin⟩ := id hnc
  rw [hi] at hi1; obtain rfl := Result.ok_injective hi1
  obtain ⟨j, hj, hchain⟩ := chain_yields _ _ _ _ _ hc
  obtain ⟨j1, hj1, hjr⟩ := hpc
  replace hj := (path_into_iter p).symm.trans hj
  rw [hj1] at hj
  obtain rfl := Result.ok_injective hj
  refine ⟨buf, (Result.ok_injective h).symm, ?_⟩
  exact from_iter_components _ c c n path named source rest buf hnc hp hne rfl
    (hchain named rest hin hjr) hbuf

theorem anyM_ok_true {α : Type} (f : α → Result Bool) :
    ∀ (l : List α), List.anyM f l = ok true → ∃ y ∈ l, f y = ok true
  | [], h => by simp [List.anyM, pure] at h
  | a :: l, h => by
    simp only [List.anyM] at h
    obtain ⟨b, hb, h⟩ := (bind_eq_ok_iff _ _ _).mp h
    cases b with
    | true => exact ⟨a, by simp, hb⟩
    | false =>
      obtain ⟨y, hy, hfy⟩ := anyM_ok_true f l (by simpa using h)
      exact ⟨y, by simp [hy], hfy⟩

theorem contains_ok_true (s : alloc.vec.Vec std.path.PathBuf) (x : std.path.PathBuf)
    (h : core.slice.Slice.contains std.path.PathBuf.Insts.CoreCmpPartialEqPathBuf
      (alloc.vec.Vec.deref s) x = ok true) :
    ∃ y ∈ s.val, std.path.PathBuf.Insts.CoreCmpPartialEqPathBuf.eq x y = ok true := by
  simp only [core.slice.Slice.contains] at h
  obtain ⟨y, hy, hxy⟩ := anyM_ok_true _ _ h
  exact ⟨y, by simpa [alloc.vec.Vec.deref] using hy, hxy⟩

/-- The loop over the hidden paths, for one bind: it keeps every place and reaches each path. -/
theorem inner_loop (bind_ : Shown) (it : core.slice.iter.Iter std.path.PathBuf)
    (places out : alloc.vec.Vec std.path.PathBuf)
    (h : mask_places_loop0_loop0 it places bind_ = ok out) :
    (∀ x ∈ places.val, x ∈ out.val) ∧
    ∀ path ∈ it.slice.val.drop it.i, Reached out.val bind_ path := by
  unfold mask_places_loop0_loop0 at h
  simp only [core.slice.iter.IteratorSliceIter.next] at h
  split at h
  · rename_i hlt
    have hlt' : it.i < it.slice.val.length := by simpa using hlt
    have hdrop : it.slice.val.drop it.i = it.slice[it.i] :: it.slice.val.drop (it.i + 1) := by
      rw [Slice.getElem_Nat_eq _ _ hlt']; exact List.drop_eq_getElem_cons hlt'
    obtain ⟨a, ha, h⟩ := (bind_eq_ok_iff _ _ _).mp h
    simp only [Result.ok.injEq] at ha; subst ha
    generalize it.slice[it.i] = path at h hdrop
    obtain ⟨p, hp, h⟩ := (bind_eq_ok_iff _ _ _).mp h
    obtain ⟨o, ho, h⟩ := (bind_eq_ok_iff _ _ _).mp h
    have hplace : ∀ named source rest, BufComponents bind_.«name» named →
        BufComponents bind_.source source → source ≠ [] →
        BufComponents path (source ++ rest) →
        ∃ place, o = some place ∧ BufComponents place (named ++ rest) := by
      rintro named source rest hn hs hne ⟨p1, hp1, hpc⟩
      rw [hp] at hp1; obtain rfl := Result.ok_injective hp1
      exact place_under_some bind_ p o ho hn hs hne hpc
    rw [hdrop]
    cases o with
    | none =>
      obtain ⟨ih1, ih2⟩ := inner_loop bind_ ⟨it.slice, it.i + 1⟩ places out h
      refine ⟨ih1, List.forall_mem_cons.mpr ⟨?_, ih2⟩⟩
      intro named source rest hn hs hne hc
      obtain ⟨_, ho1, _⟩ := hplace named source rest hn hs hne hc
      simp at ho1
    | some place =>
      obtain ⟨found, hfound, h⟩ := (bind_eq_ok_iff _ _ _).mp h
      cases found with
      | true =>
        obtain ⟨ih1, ih2⟩ := inner_loop bind_ ⟨it.slice, it.i + 1⟩ places out h
        refine ⟨ih1, List.forall_mem_cons.mpr ⟨?_, ih2⟩⟩
        intro named source rest hn hs hne hc
        obtain ⟨_, ho1, hpl⟩ := hplace named source rest hn hs hne hc
        obtain rfl := Option.some.inj ho1
        obtain ⟨y, hy, hey⟩ := contains_ok_true places place hfound
        exact ⟨y, ih1 y hy, path_buf_eq_components _ _ hey _ hpl⟩
      | false =>
        obtain ⟨places1, hpush, h⟩ := (bind_eq_ok_iff _ _ _).mp h
        have hval := push_ok _ _ _ hpush
        obtain ⟨ih1, ih2⟩ := inner_loop bind_ ⟨it.slice, it.i + 1⟩ places1 out h
        refine ⟨fun x hx => ih1 x (by simp [hval, hx]), List.forall_mem_cons.mpr ⟨?_, ih2⟩⟩
        intro named source rest hn hs hne hc
        obtain ⟨_, ho1, hpl⟩ := hplace named source rest hn hs hne hc
        obtain rfl := Option.some.inj ho1
        exact ⟨place, ih1 place (by simp [hval]), hpl⟩
  · rename_i hge
    obtain ⟨a, ha, h⟩ := (bind_eq_ok_iff _ _ _).mp h
    simp only [Result.ok.injEq] at ha; subst ha
    obtain rfl := Result.ok_injective h
    have : it.slice.val.length ≤ it.i := by simpa using hge
    exact ⟨fun x hx => hx, by simp [List.drop_eq_nil_of_le this]⟩
termination_by it.slice.val.length - it.i

/-- The loop over the binds: it keeps every place and reaches each hidden path under each bind. -/
theorem outer_loop (hidden : Slice std.path.PathBuf) (it : core.slice.iter.Iter Shown)
    (places out : alloc.vec.Vec std.path.PathBuf)
    (h : mask_places_loop0 it hidden places = ok out) :
    (∀ x ∈ places.val, x ∈ out.val) ∧
    ∀ bind_ ∈ it.slice.val.drop it.i, ∀ path ∈ hidden.val, Reached out.val bind_ path := by
  unfold mask_places_loop0 at h
  simp only [core.slice.iter.IteratorSliceIter.next] at h
  split at h
  · rename_i hlt
    have hlt' : it.i < it.slice.val.length := by simpa using hlt
    have hdrop : it.slice.val.drop it.i = it.slice[it.i] :: it.slice.val.drop (it.i + 1) := by
      rw [Slice.getElem_Nat_eq _ _ hlt']; exact List.drop_eq_getElem_cons hlt'
    obtain ⟨a, ha, h⟩ := (bind_eq_ok_iff _ _ _).mp h
    simp only [Result.ok.injEq] at ha; subst ha
    generalize it.slice[it.i] = bind_ at h hdrop
    obtain ⟨it2, hit2, h⟩ := (bind_eq_ok_iff _ _ _).mp h
    obtain rfl := Result.ok_injective hit2
    obtain ⟨places1, hinner, h⟩ := (bind_eq_ok_iff _ _ _).mp h
    obtain ⟨hi1, hi2⟩ := inner_loop bind_ _ places places1 hinner
    obtain ⟨ho1, ho2⟩ := outer_loop hidden ⟨it.slice, it.i + 1⟩ places1 out h
    rw [hdrop]
    refine ⟨fun x hx => ho1 x (hi1 x hx), List.forall_mem_cons.mpr ⟨?_, ho2⟩⟩
    exact fun path hp => (hi2 path (by simpa using hp)).mono ho1
  · rename_i hge
    obtain ⟨a, ha, h⟩ := (bind_eq_ok_iff _ _ _).mp h
    simp only [Result.ok.injEq] at ha; subst ha
    obtain rfl := Result.ok_injective h
    have : it.slice.val.length ≤ it.i := by simpa using hge
    exact ⟨fun x hx => hx, by simp [List.drop_eq_nil_of_le this]⟩
termination_by it.slice.val.length - it.i

/-- For every bind and every hidden path at or below its source, `mask_places` returns the same
place under the bind's name. -/
theorem mask_places_reach_every_bind (hidden : Slice std.path.PathBuf) (binds : Slice Shown)
    (places : alloc.vec.Vec std.path.PathBuf) (h : mask_places hidden binds = ok places) :
    ∀ bind_ ∈ binds.val, ∀ path ∈ hidden.val, ∀ named source rest,
      BufComponents bind_.«name» named → BufComponents bind_.source source → source ≠ [] →
      BufComponents path (source ++ rest) →
      ∃ place ∈ places.val, BufComponents place (named ++ rest) := by
  unfold mask_places at h
  obtain ⟨it, hit, h⟩ := (bind_eq_ok_iff _ _ _).mp h
  obtain rfl := Result.ok_injective hit
  exact fun bind_ hb => (outer_loop hidden _ _ places h).2 bind_ (by simpa using hb)

end jail

import Launcher.Carve
import Launcher.Grant
import Launcher.Masks
import Launcher.Order
import Launcher.Root
import Launcher.Rules

/-! The build fails when a theorem rests on an axiom that is not listed here. -/

/--
info: 'jail.carve_grant' depends on axioms: [propext,
 Classical.choice,
 Quot.sound,
 jail.std_facts.any_unfold,
 std.path.Path,
 std.path.PathBuf,
 Shared0T.Insts.CoreConvertAsRef.as_ref,
 std.hash.random.RandomState,
 std.path.Path.starts_with,
 std.collections.hash.set.HashSet,
 std.collections.hash.set.Iter,
 std.collections.hash.set.HashSet.iter,
 std.path.Path.Insts.CoreConvertAsRefPath.as_ref,
 std.path.PathBuf.Insts.CoreConvertAsRefPath.as_ref,
 std.path.PathBuf.Insts.CoreOpsDerefDerefPath.deref,
 core.iter.traits.iterator.Iterator.any.default,
 std.collections.hash.set.Iter.Insts.CoreIterTraitsIteratorIteratorSharedAK.next]
-/
#guard_msgs (whitespace := lax) in
#print axioms jail.carve_grant

-- `#print axioms` names `any_unfold` but cannot tell whether it applies to an arbitrary iterator.
open Aeneas Aeneas.Std Result in
example {S F T : Type} (I : core.iter.traits.iterator.Iterator S T)
    (C : core.ops.function.FnMut F T Bool) (it it' : S) (f : F)
    (_h : core.iter.traits.iterator.Iterator.any.default I C it f = ok (false, it')) : True := by
  fail_if_success rw [jail.std_facts.any_unfold] at _h
  trivial

/--
info: 'jail.mask_places_reach_every_bind' depends on axioms: [propext,
 Classical.choice,
 Quot.sound,
 jail.std_facts.chain_yields,
 jail.std_facts.from_iter_components,
 jail.std_facts.path_buf_as_ref,
 jail.std_facts.path_buf_eq_components,
 jail.std_facts.path_into_iter,
 jail.std_facts.ref_as_ref,
 jail.std_facts.strip_prefix_components,
 std.path.Iter,
 std.path.Path,
 std.path.PathBuf,
 std.path.StripPrefixError,
 Shared0T.Insts.CoreConvertAsRef.as_ref,
 SharedAPath.Insts.CoreIterTraitsCollectIntoIteratorSharedAOsStrIter.into_iter,
 std.ffi.os_str.OsStr,
 std.path.Path.iter,
 std.path.Path.strip_prefix,
 core.iter.adapters.chain.Chain,
 std.path.Iter.Insts.CoreIterTraitsIteratorIteratorSharedAOsStr.next,
 std.path.PathBuf.Insts.CoreCmpPartialEqPathBuf.eq,
 std.path.PathBuf.Insts.CoreConvertAsRefPath.as_ref,
 std.path.PathBuf.Insts.CoreIterTraitsCollectFromIterator.from_iter,
 std.path.PathBuf.Insts.CoreOpsDerefDerefPath.deref,
 core.iter.traits.iterator.Iterator.chain.default,
 std.ffi.os_str.OsStr.Insts.CoreConvertAsRefPath.as_ref,
 core.iter.adapters.chain.Chain.Insts.CoreIterTraitsIteratorIterator.next]
-/
#guard_msgs (whitespace := lax) in
#print axioms jail.mask_places_reach_every_bind

/--
info: 'jail.prepared_plan_never_grants_root' depends on axioms: [F64,
 propext,
 Classical.choice,
 Quot.sound,
 alloc.fmt.format,
 core.hint.must_use,
 jail.std_facts.vec_into_iter,
 std.path.Display,
 std.path.Path,
 std.path.PathBuf,
 SharedAVec.Insts.CoreIterTraitsCollectIntoIteratorSharedATIter.into_iter,
 Str.Insts.CoreConvertAsRefOsStr.as_ref,
 std.ffi.os_str.OsStr,
 std.path.Path.display,
 std.path.Path.new,
 alloc.string.String.Insts.CoreConvertFromShared0Str.from,
 std.path.Display.Insts.CoreFmtDisplay.fmt,
 std.path.Path.Insts.CoreCmpPartialEqPath.eq,
 std.path.PathBuf.Insts.CoreCmpPartialEqPath.eq,
 std.path.PathBuf.Insts.CoreCmpPartialEqShared0Path.eq,
 std.path.PathBuf.Insts.CoreOpsDerefDerefPath.deref,
 core.slice.iter.Iter.Insts.CoreIterTraitsIteratorIteratorSharedAT.position]
-/
#guard_msgs (whitespace := lax) in
#print axioms jail.prepared_plan_never_grants_root

/--
info: 'jail.under_system_bind_iff' depends on axioms: [propext,
 Classical.choice,
 Quot.sound,
 jail.std_facts.array_into_iter,
 std.path.Path,
 Array.Insts.CoreIterTraitsCollectIntoIteratorTIntoIter.into_iter,
 Shared0T.Insts.CoreConvertAsRef.as_ref,
 Str.Insts.CoreConvertAsRefPath.as_ref,
 core.array.iter.IntoIter,
 std.path.Path.starts_with,
 core.array.iter.IntoIter.Insts.CoreIterTraitsIteratorIterator.next]
-/
#guard_msgs (whitespace := lax) in
#print axioms jail.under_system_bind_iff

/--
info: 'jail.write_under_system_bind_fails' depends on axioms: [propext,
 Classical.choice,
 Quot.sound,
 alloc.fmt.format,
 core.hint.must_use,
 jail.std_facts.array_into_iter,
 std.path.Display,
 std.path.Path,
 std.path.PathBuf,
 Array.Insts.CoreIterTraitsCollectIntoIteratorTIntoIter.into_iter,
 Shared0T.Insts.CoreConvertAsRef.as_ref,
 Str.Insts.CoreConvertAsRefPath.as_ref,
 core.array.iter.IntoIter,
 std.path.Path.display,
 std.path.Path.starts_with,
 std.path.Display.Insts.CoreFmtDisplay.fmt,
 std.path.Path.Insts.CoreCmpPartialEqPathBuf.eq,
 std.path.PathBuf.Insts.CoreCmpPartialEqPath.eq,
 std.path.PathBuf.Insts.CoreConvertAsRefPath.as_ref,
 std.path.PathBuf.Insts.CoreOpsDerefDerefPath.deref,
 core.array.iter.IntoIter.Insts.CoreIterTraitsIteratorIterator.next,
 core.slice.iter.Iter.Insts.CoreIterTraitsIteratorIteratorSharedAT.any,
 core.slice.iter.Iter.Insts.CoreIterTraitsIteratorIteratorSharedAT.position]
-/
#guard_msgs (whitespace := lax) in
#print axioms jail.write_under_system_bind_fails

/--
info: 'jail.write_under_system_bind_fails_in_a_pass' depends on axioms: [propext,
 Classical.choice,
 Quot.sound,
 alloc.fmt.format,
 core.hint.must_use,
 jail.std_facts.array_into_iter,
 std.path.Display,
 std.path.Path,
 std.path.PathBuf,
 Array.Insts.CoreIterTraitsCollectIntoIteratorTIntoIter.into_iter,
 Shared0T.Insts.CoreConvertAsRef.as_ref,
 Str.Insts.CoreConvertAsRefPath.as_ref,
 core.array.iter.IntoIter,
 std.path.Path.display,
 std.path.Path.starts_with,
 std.path.Display.Insts.CoreFmtDisplay.fmt,
 std.path.Path.Insts.CoreCmpPartialEqPathBuf.eq,
 std.path.PathBuf.Insts.CoreCmpPartialEqPath.eq,
 std.path.PathBuf.Insts.CoreConvertAsRefPath.as_ref,
 std.path.PathBuf.Insts.CoreOpsDerefDerefPath.deref,
 core.array.iter.IntoIter.Insts.CoreIterTraitsIteratorIterator.next,
 core.slice.iter.Iter.Insts.CoreIterTraitsIteratorIteratorSharedAT.any,
 core.slice.iter.Iter.Insts.CoreIterTraitsIteratorIteratorSharedAT.position]
-/
#guard_msgs (whitespace := lax) in
#print axioms jail.write_under_system_bind_fails_in_a_pass

/--
info: 'jail.partial_rules_no_unchecked_write' depends on axioms: [propext,
 Classical.choice,
 Quot.sound,
 enumflags2.BitFlags,
 jail.std_facts.array_into_iter,
 jail.std_facts.split_first_parts,
 jail.std_facts.vec_extend_vec,
 jail.std_facts.vec_into_iter,
 std.path.Path,
 std.path.PathBuf,
 Array.Insts.CoreIterTraitsCollectIntoIteratorTIntoIter.into_iter,
 SharedAVec.Insts.CoreIterTraitsCollectIntoIteratorSharedATIter.into_iter,
 Str.Insts.CoreConvertAsRefOsStr.as_ref,
 U64.Insts.CoreFmtBinary.fmt,
 U64.Insts.CoreHashHash.hash,
 U64.Insts.CoreOpsArithSubU64U64.sub,
 U64.Insts.CoreOpsBitBitAndU64U64.bitand,
 U64.Insts.CoreOpsBitBitOrU64U64.bitor,
 U64.Insts.CoreOpsBitBitXorU64U64.bitxor,
 U64.Insts.CoreOpsBitNotU64.not,
 U64.Insts.Enumflags2_internalBitFlagNum.ONE,
 U64.Insts.Enumflags2_internalBitFlagNum.count_ones,
 U64.Insts.Enumflags2_internalBitFlagNum.is_power_of_two,
 U64.Insts.Enumflags2_internalBitFlagNum.wrapping_neg,
 core.array.iter.IntoIter,
 core.slice.Slice.split_first,
 std.ffi.os_str.OsStr,
 std.hash.random.RandomState,
 std.path.Path.new,
 enumflags2.BitFlags.Insts.CoreConvertFrom.from,
 enumflags2.BitFlags.Insts.CoreOpsBitBitOrBBitFlags.bitor,
 std.collections.hash.set.HashSet,
 alloc.vec.Vec.Insts.CoreIterTraitsCollectExtend.extend,
 landlock.fs.AccessFs.Insts.CoreCloneClone.clone,
 landlock.fs.AccessFs.Insts.Enumflags2_internalRawBitFlagsU64.ALL_BITS,
 landlock.fs.AccessFs.Insts.Enumflags2_internalRawBitFlagsU64.BITFLAGS_TYPE_NAME,
 landlock.fs.AccessFs.Insts.Enumflags2_internalRawBitFlagsU64.DEFAULT,
 landlock.fs.AccessFs.Insts.Enumflags2_internalRawBitFlagsU64.EMPTY,
 landlock.fs.AccessFs.Insts.Enumflags2_internalRawBitFlagsU64.bits,
 std.collections.hash.set.HashSet.is_empty,
 std.path.PathBuf.Insts.CoreCmpPartialEqPath.eq,
 std.path.PathBuf.Insts.CoreOpsDerefDerefPath.deref,
 core.array.iter.IntoIter.Insts.CoreIterTraitsIteratorIterator.next,
 core.slice.iter.Iter.Insts.CoreIterTraitsIteratorIteratorSharedAT.position]
-/
#guard_msgs (whitespace := lax) in
#print axioms jail.partial_rules_no_unchecked_write

/--
info: 'jail.root_steps_order' depends on axioms: [propext,
 Classical.choice,
 Quot.sound,
 jail.std_facts.array_into_iter,
 jail.std_facts.split_first_parts,
 std.path.Path,
 std.path.PathBuf,
 std.path.StripPrefixError,
 Array.Insts.CoreIterTraitsCollectIntoIteratorTIntoIter.into_iter,
 Shared0T.Insts.CoreConvertAsRef.as_ref,
 SharedAVec.Insts.CoreIterTraitsCollectIntoIteratorSharedATIter.into_iter,
 Str.Insts.CoreConvertAsRefOsStr.as_ref,
 Str.Insts.CoreConvertAsRefPath.as_ref,
 core.array.iter.IntoIter,
 core.slice.Slice.split_first,
 nix.mount.linux.MsFlags,
 std.ffi.os_str.OsStr,
 std.path.Path.join,
 std.path.Path.new,
 std.path.Path.strip_prefix,
 nix.mount.linux.MsFlags.MS_BIND,
 nix.mount.linux.MsFlags.MS_NODEV,
 nix.mount.linux.MsFlags.MS_NOEXEC,
 nix.mount.linux.MsFlags.MS_NOSUID,
 nix.mount.linux.MsFlags.MS_RDONLY,
 nix.mount.linux.MsFlags.MS_REC,
 nix.mount.linux.MsFlags.MS_UNBINDABLE,
 nix.mount.linux._.MsFlags.union,
 std.path.Path.Insts.CoreConvertAsRefOsStr.as_ref,
 std.path.Path.Insts.CoreConvertAsRefPath.as_ref,
 std.path.PathBuf.Insts.CoreCloneClone.clone,
 std.path.PathBuf.Insts.CoreCmpPartialEqPath.eq,
 std.path.PathBuf.Insts.CoreConvertFromShared0T.from,
 std.path.PathBuf.Insts.CoreOpsDerefDerefPath.deref,
 core.array.iter.IntoIter.Insts.CoreIterTraitsIteratorIterator.next,
 core.slice.iter.Iter.Insts.CoreIterTraitsIteratorIteratorSharedAT.position,
 nix.mount.linux.MsFlags.Insts.CoreOpsBitBitOrMsFlagsMsFlags.bitor]
-/
#guard_msgs (whitespace := lax) in
#print axioms jail.root_steps_order

/--
info: 'jail.only_the_workspace_is_a_writable_tree' depends on axioms: [propext,
 Classical.choice,
 Quot.sound,
 jail.std_facts.array_into_iter,
 jail.std_facts.split_first_parts,
 std.path.Path,
 std.path.PathBuf,
 std.path.StripPrefixError,
 Array.Insts.CoreIterTraitsCollectIntoIteratorTIntoIter.into_iter,
 Shared0T.Insts.CoreConvertAsRef.as_ref,
 SharedAVec.Insts.CoreIterTraitsCollectIntoIteratorSharedATIter.into_iter,
 Str.Insts.CoreConvertAsRefOsStr.as_ref,
 Str.Insts.CoreConvertAsRefPath.as_ref,
 core.array.iter.IntoIter,
 core.slice.Slice.split_first,
 nix.mount.linux.MsFlags,
 std.ffi.os_str.OsStr,
 std.path.Path.join,
 std.path.Path.new,
 std.path.Path.strip_prefix,
 nix.mount.linux.MsFlags.MS_BIND,
 nix.mount.linux.MsFlags.MS_NODEV,
 nix.mount.linux.MsFlags.MS_NOEXEC,
 nix.mount.linux.MsFlags.MS_NOSUID,
 nix.mount.linux.MsFlags.MS_RDONLY,
 nix.mount.linux.MsFlags.MS_REC,
 nix.mount.linux.MsFlags.MS_UNBINDABLE,
 nix.mount.linux._.MsFlags.union,
 std.path.Path.Insts.CoreConvertAsRefOsStr.as_ref,
 std.path.Path.Insts.CoreConvertAsRefPath.as_ref,
 std.path.PathBuf.Insts.CoreCloneClone.clone,
 std.path.PathBuf.Insts.CoreCmpPartialEqPath.eq,
 std.path.PathBuf.Insts.CoreConvertFromShared0T.from,
 std.path.PathBuf.Insts.CoreOpsDerefDerefPath.deref,
 core.array.iter.IntoIter.Insts.CoreIterTraitsIteratorIterator.next,
 core.slice.iter.Iter.Insts.CoreIterTraitsIteratorIteratorSharedAT.position,
 nix.mount.linux.MsFlags.Insts.CoreOpsBitBitOrMsFlagsMsFlags.bitor]
-/
#guard_msgs (whitespace := lax) in
#print axioms jail.only_the_workspace_is_a_writable_tree

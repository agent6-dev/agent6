#!/bin/bash
# extract.sh DIR: Charon and Aeneas translate the launcher's planning functions to Lean, into DIR/gen.
. "$(dirname "$0")/env.sh"
crate=$work/crate
rm -rf "$crate" "$work/gen"
mkdir "$crate"
cp -r "$here"/../../src/agent6/jail/{Cargo.toml,Cargo.lock,src} "$crate"
cd "$crate"

# Charon takes a method as a start only through an attribute, so this copy of the crate gets them.
sed -i '1i #![feature(register_tool)]\n#![register_tool(verify)]' src/main.rs
files=(src/linux/plan.rs src/linux/plan/paths.rs)
for name in mask_places carve prepare_paths grant partial_rules root_steps; do
  definition="^( *)((pub )?fn $name[<(])"
  if [ "$(cat "${files[@]}" | grep -cE "$definition")" != 1 ]; then
    echo "$name is not defined exactly once in ${files[*]}" >&2
    exit 1
  fi
  sed -i -E "s/$definition/\1#[verify::start_from]\n\1\2/" "${files[@]}"
done
CARGO_TARGET_DIR=$work/target charon cargo --preset=aeneas --start-from-attribute \
  --dest-file "$work/launcher.llbc"
aeneas -backend lean -split-files -loops-to-rec -print-error-emitters -filter-trait-methods \
  -namespace jail -subdir Launcher -dest "$work/gen" "$work/launcher.llbc"

cd "$work/gen/Launcher"
mv FunsExternal_Template.lean FunsExternal.lean
mv TypesExternal_Template.lean TypesExternal.lean
# Aeneas has no model of f64, the type of `Policy.timeout_s`.
printf '\naxiom F64 : Type\n' >> TypesExternal.lean
# A variable named bind is ambiguous in Lean.
sed -i -E 's/(^|[^.A-Za-z0-9_:])bind\b/\1bind_/g' Funs.lean
if grep -nw sorry ./*.lean; then
  echo "Aeneas left out part of the translation" >&2
  exit 1
fi

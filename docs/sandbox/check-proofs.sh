#!/bin/bash
# check-proofs.sh DIR: Lean checks the proofs beside this script against the translation in DIR/gen.
. "$(dirname "$0")/env.sh"
cd "$work/lean"
rm -rf Launcher
cp -r "$work/gen/Launcher" .
cp "$here"/Launcher/*.lean Launcher
cp "$here/Launcher.lean" .
lake build

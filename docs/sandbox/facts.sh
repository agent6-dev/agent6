#!/bin/bash
# facts.sh DIR: runs the assumptions of Launcher/StdFacts.lean on the real standard library.
. "$(dirname "$0")/env.sh"
rustup run "$nightly" rustc -O -o "$work/facts" "$here/facts.rs"
"$work/facts"

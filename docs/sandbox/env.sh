# Sourced by the scripts beside it: DIR, their one argument, takes everything that a run downloads or builds.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
mkdir -p "${1:?usage: $0 DIR}"
work=$(cd "$1" && pwd)
# The scripts delete files in DIR, so they take only an empty folder or one that they marked.
if [ ! -f "$work/.agent6-proofs" ]; then
  # Inside [ ], a failed ls would count as an empty folder.
  entries=$(ls -A "$work")
  if [ -n "$entries" ]; then
    echo "$work holds files but no .agent6-proofs: name a new or empty folder" >&2
    exit 2
  fi
  touch "$work/.agent6-proofs"
fi
mkdir -p "$work"/{home,tmp}
# The Rust that the Aeneas release names in its file rust-toolchain.
nightly=nightly-2026-11-25-x86_64-unknown-linux-gnu
export HOME=$work/home XDG_CACHE_HOME=$work/cache TMPDIR=$work/tmp
export RUSTUP_HOME=$work/rustup CARGO_HOME=$work/cargo ELAN_HOME=$work/elan
export PATH=$work/aeneas:$ELAN_HOME/bin:$PATH
# The build of the Lean packages was measured with two threads: 6 GB of memory.
export LEAN_NUM_THREADS=2

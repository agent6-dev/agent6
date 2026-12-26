#!/bin/bash
# install.sh DIR: downloads Aeneas (with Charon), Rust, Lean and the Lean packages into DIR.
. "$(dirname "$0")/env.sh"
cd "$work"

# lakefile.lean names the commit of this release: change both together, and `nightly` in env.sh.
release=nightly-2026.12.17-ab0f217
sha256=1fdbe34716043b274498bd8d565b42394826fbc1f18450156039f16214e1b2e0
curl -fsSL -o aeneas.tar.gz \
  "https://github.com/AeneasVerif/aeneas/releases/download/$release/aeneas-linux-x86_64.tar.gz"
echo "$sha256  aeneas.tar.gz" | sha256sum --check
mkdir -p aeneas
tar -C aeneas -xzf aeneas.tar.gz

rustup toolchain install "$nightly" --profile minimal --no-self-update -c rustc-dev,llvm-tools,rust-src

# elan installs the Lean that lean-toolchain names.
curl -fsSL -o elan.tar.gz \
  https://github.com/leanprover/elan/releases/download/v4.5.0/elan-x86_64-unknown-linux-gnu.tar.gz
echo "797beeb1244d07a6887942f85b32b5c03339c5a69adbb24ffa6ca747eb6bd5e4  elan.tar.gz" | sha256sum --check
tar -xzf elan.tar.gz
./elan-init -y --no-modify-path --default-toolchain none
rm aeneas.tar.gz elan.tar.gz elan-init

mkdir -p lean
cp "$here"/{lean-toolchain,lakefile.lean,lake-manifest.json} lean
cd lean
lake exe cache get

#!/bin/sh
# Builds this crate with and without simd128 and compares the two under Node.
# Needs the wasm32-unknown-unknown target and Node 16.4 or newer.
#   CASES=20000 SEED=7 ./run.sh
set -e
cd "$(dirname "$0")"
TARGET=wasm32-unknown-unknown
OUT=$TARGET/release/pic_scale_wasm_fuzz.wasm
# The flags are spelled out for both: the repository's .cargo/config.toml turns
# simd128 on for this target, and RUSTFLAGS replaces what it sets.
RUSTFLAGS="-C target-feature=-simd128" cargo build --release --target $TARGET --target-dir target/scalar
RUSTFLAGS="-C target-feature=+simd128" cargo build --release --target $TARGET --target-dir target/simd
node fuzz.mjs target/scalar/$OUT target/simd/$OUT

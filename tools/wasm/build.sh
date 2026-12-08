#!/usr/bin/env bash
# This file is part of mopt-rs.
# Build the WebAssembly module of the chemistry layer (crates/mopt-wasm, which wraps
# crates/mopt-chem and crates/mopt-descriptors) for wasm32-unknown-unknown, release and
# optimized for size, and store it in the repository as base64 with the SHA-256 of the sources
# it was built from:
#
#     crates/mopt-rs/assets/mopt_chem.wasm.b64       the module (base64, lines of 76)
#     crates/mopt-rs/assets/mopt_chem.wasm.sources   the hash of the sources
#
# The test crates/mopt-rs/tests/chem_wasm_module.rs fails when the sources changed and the
# module was not built again. The hash is the SHA-256 of, for every file of
# crates/mopt-{chem,descriptors,wasm}/src and the three Cargo.toml (sorted by path), the path, a
# newline, the size in bytes, a newline and the bytes.
#
# Usage (from anywhere; the target is installed once with
# `rustup target add wasm32-unknown-unknown`):
#     bash tools/wasm/build.sh            build and store
#     bash tools/wasm/build.sh --hash     print the hash of the sources only
# CARGO_TARGET_DIR is honoured. Where builds share a machine, run it under the build lock
# (for example `flock "$HOME/.cargo-build.lock" bash tools/wasm/build.sh`).
#
# Copyright (C) 2023-2026 ss0832
# SPDX-License-Identifier: GPL-3.0-or-later
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$ROOT"

sources_hash() {
    {
        find crates/mopt-chem/src crates/mopt-descriptors/src crates/mopt-wasm/src -type f
        echo crates/mopt-chem/Cargo.toml
        echo crates/mopt-descriptors/Cargo.toml
        echo crates/mopt-wasm/Cargo.toml
    } | LC_ALL=C sort | while IFS= read -r f; do
        printf '%s\n%s\n' "$f" "$(wc -c <"$f" | tr -d ' ')"
        cat "$f"
    done | sha256sum | cut -d' ' -f1
}

if [ "${1:-}" = "--hash" ]; then
    sources_hash
    exit 0
fi

export CARGO_PROFILE_RELEASE_OPT_LEVEL=z
export CARGO_PROFILE_RELEASE_LTO=fat
export CARGO_PROFILE_RELEASE_CODEGEN_UNITS=1
export CARGO_PROFILE_RELEASE_PANIC=abort
export CARGO_PROFILE_RELEASE_STRIP=true
cargo build -j "${CARGO_JOBS:-2}" --release --target wasm32-unknown-unknown -p mopt-wasm

TARGET="${CARGO_TARGET_DIR:-$ROOT/target}"
WASM="$TARGET/wasm32-unknown-unknown/release/mopt_wasm.wasm"
mkdir -p crates/mopt-rs/assets
base64 -w 76 "$WASM" >crates/mopt-rs/assets/mopt_chem.wasm.b64
sources_hash >crates/mopt-rs/assets/mopt_chem.wasm.sources
echo "module: $(wc -c <"$WASM") bytes; sources $(cat crates/mopt-rs/assets/mopt_chem.wasm.sources)"

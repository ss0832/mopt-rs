//! `mopt-wasm` — the chemistry layer of mopt-rs (`mopt-chem`), with the wavefunctions, files of
//! other programs, grids, isosurfaces, spectra and shape descriptors of `mopt-descriptors`, as a
//! WebAssembly module for the
//! browser (the page of `moledit`): a JSON request in, a JSON answer out (see [`api`] for the requests and
//! [`exports`] for the exported functions). `tools/wasm/build.sh` builds it for
//! `wasm32-unknown-unknown` and stores it, as base64, in `crates/mopt-rs/assets/`.
//!
//! Loading it in a page (no JavaScript glue is needed; the module imports nothing):
//!
//! ```text
//! const bytes = Uint8Array.from(atob(base64Text), c => c.charCodeAt(0));
//! const { instance } = await WebAssembly.instantiate(bytes, {});
//! const ex = instance.exports;
//! function chem(request) {
//!   const input = new TextEncoder().encode(JSON.stringify(request));
//!   const p = ex.mopt_alloc(input.length);
//!   new Uint8Array(ex.memory.buffer, p, input.length).set(input);
//!   const out = ex.mopt_call(p, input.length);
//!   ex.mopt_free(p, input.length);
//!   const n = new DataView(ex.memory.buffer).getUint32(out, true);
//!   const text = new TextDecoder().decode(new Uint8Array(ex.memory.buffer, out + 4, n));
//!   ex.mopt_free(out, n + 4);
//!   return JSON.parse(text);
//! }
//! chem({ op: "embed", smiles: "CC(=O)O", seed: 0 });
//! ```
//!
//! MultiOptPy: no counterpart (new in mopt-rs).
//!
//! This file is part of mopt-rs.
//! Copyright (C) 2023-2026 ss0832
//! SPDX-License-Identifier: GPL-3.0-or-later

pub mod api;
pub mod b64;
pub mod exports;
pub mod files;
pub mod json;
pub mod view;

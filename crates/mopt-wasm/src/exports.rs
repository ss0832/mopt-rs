//! The exported functions of the module (the only place of the crate with `unsafe` code):
//!
//! - `mopt_alloc(len) -> ptr`: `len` bytes of the module's memory for a request;
//! - `mopt_call(ptr, len) -> out`: answer the UTF-8 JSON request at `ptr`; `out` points to a
//!   little-endian `u32` length `n` followed by `n` bytes of UTF-8 JSON;
//! - `mopt_free(ptr, len)`: give back a block of `mopt_alloc` (`len` as allocated) or of
//!   `mopt_call` (`len = n + 4`).
//!
//! A request block is freed by the caller after `mopt_call`.
//!
//! MultiOptPy: no counterpart (new in mopt-rs).
//!
//! This file is part of mopt-rs.
//! Copyright (C) 2023-2026 ss0832
//! SPDX-License-Identifier: GPL-3.0-or-later

#![allow(unsafe_code)]

use std::alloc::{alloc, dealloc, Layout};

fn layout(len: usize) -> Option<Layout> {
    Layout::from_size_align(len.max(1), 1).ok()
}

/// Allocate `len` bytes (null when that is not possible).
#[no_mangle]
pub extern "C" fn mopt_alloc(len: usize) -> *mut u8 {
    match layout(len) {
        // SAFETY: the layout has a non-zero size.
        Some(l) => unsafe { alloc(l) },
        None => std::ptr::null_mut(),
    }
}

/// Free a block of [`mopt_alloc`] or [`mopt_call`].
///
/// # Safety
///
/// `ptr` must come from `mopt_alloc(len)` (or be the answer of `mopt_call`, `len` its length
/// plus 4) and not be freed before.
#[no_mangle]
pub unsafe extern "C" fn mopt_free(ptr: *mut u8, len: usize) {
    if ptr.is_null() {
        return;
    }
    if let Some(l) = layout(len) {
        // SAFETY: by the contract above, `ptr` was allocated with this layout.
        unsafe { dealloc(ptr, l) }
    }
}

/// Answer the request of `len` bytes at `ptr` (see the module text).
///
/// # Safety
///
/// `ptr` must point to `len` readable bytes (a block of `mopt_alloc`).
#[no_mangle]
pub unsafe extern "C" fn mopt_call(ptr: *const u8, len: usize) -> *mut u8 {
    let request = if ptr.is_null() || len == 0 {
        String::new()
    } else {
        // SAFETY: by the contract above, `ptr` points to `len` readable bytes.
        let bytes = unsafe { std::slice::from_raw_parts(ptr, len) };
        String::from_utf8_lossy(bytes).into_owned()
    };
    let answer = crate::api::call(&request);
    let body = answer.as_bytes();
    let n = u32::try_from(body.len()).unwrap_or(u32::MAX);
    let total = body.len() + 4;
    let out = mopt_alloc(total);
    if out.is_null() {
        return out;
    }
    // SAFETY: `out` has `total` writable bytes, and `body` does not overlap it.
    unsafe {
        std::ptr::copy_nonoverlapping(n.to_le_bytes().as_ptr(), out, 4);
        std::ptr::copy_nonoverlapping(body.as_ptr(), out.add(4), body.len());
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn call_through_the_exports() {
        let req = br#"{"op":"parse","smiles":"CCO"}"#;
        let p = mopt_alloc(req.len());
        unsafe {
            std::ptr::copy_nonoverlapping(req.as_ptr(), p, req.len());
            let out = mopt_call(p, req.len());
            mopt_free(p, req.len());
            let mut len = [0u8; 4];
            std::ptr::copy_nonoverlapping(out, len.as_mut_ptr(), 4);
            let n = u32::from_le_bytes(len) as usize;
            let text = std::str::from_utf8(std::slice::from_raw_parts(out.add(4), n)).unwrap();
            assert!(text.starts_with(r#"{"ok":true"#), "{text}");
            mopt_free(out, n + 4);
        }
    }
}

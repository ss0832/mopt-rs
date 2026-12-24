# mopt-descriptors

Molecular descriptors for [mopt-rs](https://github.com/ss0832/mopt-rs), written over a scalar
trait, so that the same code gives values, gradients and Hessians in the Cartesian coordinates:
rings and aromaticity, contacts, steric descriptors, shapes, and electronic descriptors from plain
matrices. It depends on `libm` only and also builds for `wasm32-unknown-unknown`.

License: GPL-3.0-or-later. Copyright (C) 2023-2026 ss0832.

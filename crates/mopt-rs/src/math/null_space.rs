//! The null space of a set of directions: an orthonormal basis `Z` of the vectors orthogonal to
//! all of them, the space in which a step keeps constraints to first order (the null space of
//! their Jacobian) and leaves out rigid motions and the directions of a seam.
//!
//! Coordinates fixed one by one (frozen atoms and Cartesian components in Cartesian
//! coordinates) are dropped by index, without an SVD; the other directions are restricted to
//! the free coordinates, normalized, and the rank of their block is read from its singular
//! values (relative to the largest): a direction that adds nothing (a distance and an angle of
//! the same atoms held together, a rigid motion that a constraint already removes) does not
//! take a dimension away. `Z` has rows for the free coordinates only, so that `Z^T H Z` reads
//! only the block of `H` that moves. The smallest singular value kept says how close two of
//! the directions came to being parallel (a seam direction along a constraint).
//!
//! MultiOptPy: `CRSIRFO` takes its RS-I-RFO step in the null space of the constraint gradients;
//! this module is the basis of the null-space method of mopt-rs (`-constraint_method
//! nullspace`, new in 2.5.0).
//!
//! This file is part of mopt-rs.
//! Copyright (C) 2023-2026 ss0832
//! SPDX-License-Identifier: GPL-3.0-or-later

use faer::{Col, Mat};

use crate::error::{MoptError, MoptResult};

/// Singular values below this share of the largest count as zero: the direction is a
/// combination of the others.
pub const RANK_TOLERANCE: f64 = 1e-8;

/// A kept singular value below this share of the largest: two directions are nearly parallel
/// (worth a warning, the dimension is kept).
pub const NEAR_PARALLEL: f64 = 1e-3;

/// A direction shorter than this on the free coordinates lies on the pinned ones.
const ZERO_DIRECTION: f64 = 1e-14;

/// An orthonormal basis of the null space of some directions ([`NullSpaceBasis::new`]).
#[derive(Debug, Clone)]
pub struct NullSpaceBasis {
    /// Number of coordinates.
    n: usize,
    /// The free coordinates (not pinned), ascending.
    free: Vec<usize>,
    /// The basis on the free coordinates (`free.len() x dimension`, orthonormal columns).
    z: Mat<f64>,
    /// Rank of the directions on the free coordinates.
    rank: usize,
    /// The smallest kept singular value relative to the largest (`None` without directions).
    smallest_kept: Option<f64>,
    /// Directions that added no dimension (a combination of the others, or on pinned
    /// coordinates only).
    redundant: usize,
}

impl NullSpaceBasis {
    /// The null space in `n` coordinates of the coordinates `pinned` (each fixed on its own)
    /// and of `directions` (any length, need not be orthogonal). It may be empty
    /// ([`Self::dimension`] 0): nothing is left to move, and a step within it is zero (the
    /// projection takes none either).
    pub fn new(n: usize, pinned: &[usize], directions: &[Col<f64>]) -> MoptResult<Self> {
        let mut is_pinned = vec![false; n];
        for &i in pinned {
            if i >= n {
                return Err(MoptError::config(format!(
                    "null space: pinned coordinate {i} of {n}"
                )));
            }
            is_pinned[i] = true;
        }
        let free: Vec<usize> = (0..n).filter(|&i| !is_pinned[i]).collect();
        let m = free.len();
        let mut columns: Vec<Col<f64>> = Vec::with_capacity(directions.len());
        let mut redundant = 0;
        for d in directions {
            if d.nrows() != n {
                return Err(MoptError::config(format!(
                    "null space: a direction of {} coordinates, expected {n}",
                    d.nrows()
                )));
            }
            let on_free = Col::from_fn(m, |r| d[free[r]]);
            let length = on_free.norm_l2();
            if !length.is_finite() {
                return Err(MoptError::config("null space: a direction is not finite"));
            }
            if length <= ZERO_DIRECTION {
                redundant += 1;
                continue;
            }
            columns.push(on_free * faer::Scale(1.0 / length));
        }
        let (z, rank, smallest_kept) = if columns.is_empty() || m == 0 {
            (Mat::<f64>::identity(m, m), 0, None)
        } else {
            let block = Mat::from_fn(m, columns.len(), |r, c| columns[c][r]);
            let svd = block
                .svd()
                .map_err(|e| MoptError::linalg(format!("null space: SVD failed: {e:?}")))?;
            let (u, s) = (svd.U(), svd.S());
            let k = s.dim();
            let largest = (0..k).fold(0.0_f64, |a, i| a.max(s[i]));
            let kept: Vec<usize> = (0..k)
                .filter(|&i| s[i] > RANK_TOLERANCE * largest)
                .collect();
            let smallest = kept.iter().map(|&i| s[i]).fold(f64::INFINITY, f64::min);
            let complement: Vec<usize> = (0..m).filter(|j| !kept.contains(j)).collect();
            (
                Mat::from_fn(m, complement.len(), |r, c| u[(r, complement[c])]),
                kept.len(),
                (largest > 0.0).then(|| smallest / largest),
            )
        };
        redundant += columns.len() - rank;
        Ok(Self {
            n,
            free,
            z,
            rank,
            smallest_kept,
            redundant,
        })
    }

    /// The dimension of the null space.
    pub fn dimension(&self) -> usize {
        self.z.ncols()
    }

    /// Number of coordinates.
    pub fn coordinates(&self) -> usize {
        self.n
    }

    /// Number of pinned coordinates.
    pub fn pinned(&self) -> usize {
        self.n - self.free.len()
    }

    /// Rank of the directions on the free coordinates.
    pub fn rank(&self) -> usize {
        self.rank
    }

    /// Directions that took no dimension away.
    pub fn redundant(&self) -> usize {
        self.redundant
    }

    /// The smallest kept singular value relative to the largest (`None` without directions).
    pub fn smallest_kept(&self) -> Option<f64> {
        self.smallest_kept
    }

    /// Whether two of the directions are nearly parallel ([`NEAR_PARALLEL`]).
    pub fn nearly_parallel(&self) -> bool {
        self.smallest_kept.is_some_and(|s| s < NEAR_PARALLEL)
    }

    /// `Z^T v`.
    pub fn reduce(&self, v: &Col<f64>) -> Col<f64> {
        let d = self.dimension();
        Col::from_fn(d, |c| {
            self.free
                .iter()
                .enumerate()
                .map(|(r, &i)| self.z[(r, c)] * v[i])
                .sum()
        })
    }

    /// `Z^T M Z` (reads the free block of `M` only).
    pub fn reduce_matrix(&self, m: &Mat<f64>) -> Mat<f64> {
        let block = Mat::from_fn(self.free.len(), self.free.len(), |r, c| {
            m[(self.free[r], self.free[c])]
        });
        let mut out = self.z.transpose() * &block * &self.z;
        crate::math::linalg::symmetrize(&mut out);
        out
    }

    /// `Z t` in all coordinates (zero on the pinned ones).
    pub fn expand(&self, t: &Col<f64>) -> Col<f64> {
        let on_free = &self.z * t;
        let mut out = Col::zeros(self.n);
        for (r, &i) in self.free.iter().enumerate() {
            out[i] = on_free[r];
        }
        out
    }

    /// `Z` in all coordinates (`n x dimension`).
    pub fn full_basis(&self) -> Mat<f64> {
        let mut out = Mat::zeros(self.n, self.dimension());
        for (r, &i) in self.free.iter().enumerate() {
            for c in 0..self.dimension() {
                out[(i, c)] = self.z[(r, c)];
            }
        }
        out
    }

    /// `Z T` for the columns of `t` (`dimension x k`), in all coordinates.
    pub fn expand_columns(&self, t: &Mat<f64>) -> Mat<f64> {
        let on_free = &self.z * t;
        let mut out = Mat::zeros(self.n, t.ncols());
        for (r, &i) in self.free.iter().enumerate() {
            for c in 0..t.ncols() {
                out[(i, c)] = on_free[(r, c)];
            }
        }
        out
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;

    fn col(v: &[f64]) -> Col<f64> {
        Col::from_fn(v.len(), |i| v[i])
    }

    fn orthogonal_to(basis: &NullSpaceBasis, d: &Col<f64>) -> f64 {
        let z = basis.full_basis();
        (z.transpose() * d).norm_l2()
    }

    #[test]
    fn pinned_coordinates_and_directions_leave_an_orthonormal_complement() {
        let n = 9;
        let d1 = Col::from_fn(n, |i| (i as f64 * 0.7 + 0.2).sin());
        let d2 = Col::from_fn(n, |i| (i as f64 * 1.3 - 0.4).cos());
        let basis = NullSpaceBasis::new(n, &[0, 1, 2], &[d1.clone(), d2.clone()]).unwrap();
        assert_eq!(basis.dimension(), 4);
        assert_eq!((basis.pinned(), basis.rank(), basis.redundant()), (3, 2, 0));
        let z = basis.full_basis();
        let gram = z.transpose() * &z;
        for a in 0..4 {
            for b in 0..4 {
                let want = if a == b { 1.0 } else { 0.0 };
                assert!((gram[(a, b)] - want).abs() < 1e-13);
            }
            // Nothing on the pinned coordinates.
            for i in 0..3 {
                assert_eq!(z[(i, a)], 0.0);
            }
        }
        // Orthogonal to the directions on the free coordinates (their pinned parts are
        // pinned anyway).
        for d in [&d1, &d2] {
            let mut free = d.clone();
            for i in 0..3 {
                free[i] = 0.0;
            }
            assert!(orthogonal_to(&basis, &free) < 1e-13);
        }
        // Reduce and expand: Z Z^T is the projector onto the null space.
        let v = Col::from_fn(n, |i| i as f64 - 3.0);
        let back = basis.expand(&basis.reduce(&v));
        let again = basis.expand(&basis.reduce(&back));
        assert!((&back - &again).norm_l2() < 1e-12);
        let h = Mat::from_fn(n, n, |i, j| 1.0 / (1.0 + i as f64 + j as f64));
        let reduced = basis.reduce_matrix(&h);
        let direct = z.transpose() * &h * &z;
        assert!((&reduced - &direct).norm_l2() < 1e-13);
        let t = col(&[0.3, -0.1, 0.5, 0.2]);
        let as_columns = basis.expand_columns(&Mat::from_fn(4, 1, |r, _| t[r]));
        assert!((basis.expand(&t) - Col::from_fn(n, |i| as_columns[(i, 0)])).norm_l2() < 1e-15);
    }

    #[test]
    fn redundant_and_nearly_parallel_directions() {
        let n = 6;
        let d = Col::from_fn(n, |i| (i as f64 + 1.0).sqrt());
        // The same direction twice, and once on a pinned coordinate only.
        let mut on_pinned = Col::zeros(n);
        on_pinned[5] = 2.0;
        let basis =
            NullSpaceBasis::new(n, &[5], &[d.clone(), &d * faer::Scale(3.0), on_pinned]).unwrap();
        assert_eq!(
            (basis.rank(), basis.redundant(), basis.dimension()),
            (1, 2, 4)
        );
        assert!(!basis.nearly_parallel());
        // Two directions 1e-5 apart: kept, flagged.
        let mut close = d.clone();
        close[0] += 1e-5;
        let basis = NullSpaceBasis::new(n, &[], &[d.clone(), close]).unwrap();
        assert_eq!(basis.rank(), 2);
        assert!(basis.nearly_parallel(), "{:?}", basis.smallest_kept());
    }

    #[test]
    fn nothing_left_to_move_gives_an_empty_basis() {
        let n = 3;
        let e = |k: usize| Col::from_fn(n, |i| if i == k { 1.0 } else { 0.0 });
        let empty = NullSpaceBasis::new(n, &[0], &[e(1), e(2)]).unwrap();
        assert_eq!((empty.dimension(), empty.rank(), empty.pinned()), (0, 2, 1));
        let g = Col::from_fn(n, |i| 1.0 + i as f64);
        assert_eq!(empty.reduce(&g).nrows(), 0);
        assert_eq!(empty.expand(&Col::zeros(0)), Col::<f64>::zeros(n));
        // Without directions the free coordinates themselves.
        let basis = NullSpaceBasis::new(n, &[1], &[]).unwrap();
        assert_eq!(basis.dimension(), 2);
        assert_eq!(basis.smallest_kept(), None);
    }
}

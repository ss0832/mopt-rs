//! Plain dense matrices for the electronic descriptors: a row-major [`Matrix`] with the products
//! the formulas need and the eigenvalues of a symmetric matrix by cyclic Jacobi rotations (C. G.
//! J. Jacobi, J. Reine Angew. Math. 1846, 30, 51; the cyclic order and the threshold as in G. H.
//! Golub, C. F. Van Loan, Matrix Computations, 4th ed., 2013, section 8.5), for the square root of
//! an overlap matrix. The matrices of molecules are small (hundreds of atomic orbitals), so
//! nothing here is blocked or parallel; a caller with a linear-algebra library can pass its own
//! square root ([`crate::electronic`] takes `S^1/2` as an input).
//!
//! MultiOptPy: no counterpart (new in mopt-rs).
//!
//! This file is part of mopt-rs.
//! Copyright (C) 2023-2026 ss0832
//! SPDX-License-Identifier: GPL-3.0-or-later

use crate::error::{DescriptorError, Result};

/// A dense matrix, row by row.
#[derive(Debug, Clone, PartialEq)]
pub struct Matrix {
    /// Rows.
    pub rows: usize,
    /// Columns.
    pub cols: usize,
    /// The elements, row by row.
    pub data: Vec<f64>,
}

impl Matrix {
    /// A matrix of zeros.
    pub fn zeros(rows: usize, cols: usize) -> Self {
        Self {
            rows,
            cols,
            data: vec![0.0; rows * cols],
        }
    }

    /// The identity.
    pub fn identity(n: usize) -> Self {
        Self::from_fn(n, n, |i, j| if i == j { 1.0 } else { 0.0 })
    }

    /// The matrix of elements `f(i, j)`.
    pub fn from_fn(rows: usize, cols: usize, f: impl Fn(usize, usize) -> f64) -> Self {
        let mut data = Vec::with_capacity(rows * cols);
        for i in 0..rows {
            for j in 0..cols {
                data.push(f(i, j));
            }
        }
        Self { rows, cols, data }
    }

    /// The matrix of the rows `rows` (each of the same length).
    pub fn from_rows(rows: &[Vec<f64>]) -> Result<Self> {
        let cols = rows.first().map_or(0, Vec::len);
        if rows.iter().any(|r| r.len() != cols) {
            return Err(DescriptorError::new("rows of different lengths"));
        }
        Ok(Self {
            rows: rows.len(),
            cols,
            data: rows.iter().flatten().copied().collect(),
        })
    }

    /// Element `(i, j)`.
    #[inline]
    pub fn get(&self, i: usize, j: usize) -> f64 {
        self.data[i * self.cols + j]
    }

    /// Set element `(i, j)`.
    #[inline]
    pub fn set(&mut self, i: usize, j: usize, v: f64) {
        self.data[i * self.cols + j] = v;
    }

    /// Whether it is square.
    pub fn is_square(&self) -> bool {
        self.rows == self.cols
    }

    /// The transpose.
    pub fn transpose(&self) -> Self {
        Self::from_fn(self.cols, self.rows, |i, j| self.get(j, i))
    }

    /// `self b`.
    pub fn mul(&self, b: &Self) -> Result<Self> {
        if self.cols != b.rows {
            return Err(DescriptorError::new(format!(
                "a {}x{} matrix times a {}x{} one",
                self.rows, self.cols, b.rows, b.cols
            )));
        }
        let mut out = Self::zeros(self.rows, b.cols);
        for i in 0..self.rows {
            for k in 0..self.cols {
                let a = self.get(i, k);
                if a == 0.0 {
                    continue;
                }
                for j in 0..b.cols {
                    out.data[i * b.cols + j] += a * b.get(k, j);
                }
            }
        }
        Ok(out)
    }

    /// `self + b`.
    pub fn add(&self, b: &Self) -> Result<Self> {
        if (self.rows, self.cols) != (b.rows, b.cols) {
            return Err(DescriptorError::new("matrices of different shapes"));
        }
        Ok(Self {
            rows: self.rows,
            cols: self.cols,
            data: self.data.iter().zip(&b.data).map(|(x, y)| x + y).collect(),
        })
    }

    /// `s self`.
    pub fn scaled(&self, s: f64) -> Self {
        Self {
            rows: self.rows,
            cols: self.cols,
            data: self.data.iter().map(|x| x * s).collect(),
        }
    }

    /// `sum_ij self_ij b_ij`.
    pub fn dot(&self, b: &Self) -> f64 {
        self.data.iter().zip(&b.data).map(|(x, y)| x * y).sum()
    }

    /// The largest `|a_ij - a_ji|`.
    pub fn asymmetry(&self) -> f64 {
        let mut m: f64 = 0.0;
        for i in 0..self.rows {
            for j in 0..i.min(self.cols) {
                m = m.max((self.get(i, j) - self.get(j, i)).abs());
            }
        }
        m
    }
}

/// The eigenvalues (ascending) and eigenvectors (columns) of the symmetric matrix `a`, by
/// cyclic Jacobi rotations until the off-diagonal part is below `1e-15` of the norm.
pub fn symmetric_eigen(a: &Matrix) -> Result<(Vec<f64>, Matrix)> {
    if !a.is_square() {
        return Err(DescriptorError::new(
            "eigenvalues of a matrix that is not square",
        ));
    }
    let n = a.rows;
    let mut m = a.clone();
    let mut v = Matrix::identity(n);
    let norm: f64 = a.data.iter().map(|x| x * x).sum::<f64>().sqrt();
    for _sweep in 0..100 {
        let mut off = 0.0;
        for i in 0..n {
            for j in 0..i {
                off += m.get(i, j) * m.get(i, j);
            }
        }
        if off.sqrt() <= 1e-15 * norm.max(f64::MIN_POSITIVE) {
            break;
        }
        for p in 0..n {
            for q in p + 1..n {
                let apq = m.get(p, q);
                if apq == 0.0 {
                    continue;
                }
                let (app, aqq) = (m.get(p, p), m.get(q, q));
                let theta = (aqq - app) / (2.0 * apq);
                let t = theta.signum() / (theta.abs() + (theta * theta + 1.0).sqrt());
                let t = if theta == 0.0 { 1.0 } else { t };
                let c = 1.0 / (t * t + 1.0).sqrt();
                let s = t * c;
                for k in 0..n {
                    let (mkp, mkq) = (m.get(k, p), m.get(k, q));
                    m.set(k, p, c * mkp - s * mkq);
                    m.set(k, q, s * mkp + c * mkq);
                }
                for k in 0..n {
                    let (mpk, mqk) = (m.get(p, k), m.get(q, k));
                    m.set(p, k, c * mpk - s * mqk);
                    m.set(q, k, s * mpk + c * mqk);
                }
                for k in 0..n {
                    let (vkp, vkq) = (v.get(k, p), v.get(k, q));
                    v.set(k, p, c * vkp - s * vkq);
                    v.set(k, q, s * vkp + c * vkq);
                }
            }
        }
    }
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&i, &j| m.get(i, i).total_cmp(&m.get(j, j)));
    let values = order.iter().map(|&k| m.get(k, k)).collect();
    let vectors = Matrix::from_fn(n, n, |i, j| v.get(i, order[j]));
    Ok((values, vectors))
}

/// `S^1/2` of the symmetric positive definite matrix `s`.
pub fn sqrt_spd(s: &Matrix) -> Result<Matrix> {
    let (w, u) = symmetric_eigen(s)?;
    if w.iter().any(|x| x.is_nan() || *x <= 0.0) {
        return Err(DescriptorError::new(
            "the overlap of the atomic orbitals is not positive definite",
        ));
    }
    let n = s.rows;
    let scaled = Matrix::from_fn(n, n, |i, k| u.get(i, k) * w[k].sqrt());
    scaled.mul(&u.transpose())
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;

    #[test]
    fn the_square_root_of_an_overlap() {
        let s = Matrix::from_fn(4, 4, |i, j| {
            if i == j {
                1.0
            } else {
                0.3 / (1.0 + (i as f64 - j as f64).abs())
            }
        });
        let r = sqrt_spd(&s).unwrap();
        let back = r.mul(&r).unwrap();
        for (a, b) in back.data.iter().zip(&s.data) {
            assert!((a - b).abs() < 1e-14, "{a} {b}");
        }
        assert!(r.asymmetry() < 1e-14);
        let (w, v) = symmetric_eigen(&s).unwrap();
        assert!(w.windows(2).all(|p| p[0] <= p[1]));
        let vt_v = v.transpose().mul(&v).unwrap();
        assert!((vt_v.get(1, 1) - 1.0).abs() < 1e-14 && vt_v.get(0, 1).abs() < 1e-14);
        assert!(sqrt_spd(&Matrix::from_fn(2, 2, |i, j| if i == j {
            1.0
        } else {
            2.0
        }))
        .is_err());
    }
}

//! Analytic derivatives of functions of pair distances, for the artificial-force terms with
//! many atom pairs (the weighted mean distance, the coordination number, the walls of pairs).
//!
//! With one entry `k` per atom pair and periodic image at the distance `r_k`, a piece of
//! energy is `E = W(s)` with
//!
//! `s = N / D`, `N = sum_k n_k(r_k)`, `D = sum_k m_k(r_k)` (a ratio; the weighted mean has
//! `n = a w r`, `m = w`), or `s = N` (a sum; the coordination number).
//!
//! The functions of one distance and `W` are written once over `Scalar`
//! ([`super::coordinate`]); their values and two derivatives come from a hyper-dual number,
//! so nothing here is differentiated by hand except the chain rule:
//!
//! `s_k = (n'_k - s m'_k) / D`,
//! `s_kl = delta_kl (n''_k - s m''_k) / D - (s_k m'_l + m'_k s_l) / D`,
//! `E_k = W' s_k`, `E_kl = W'' s_k s_l + W' s_kl`
//!
//! (the second derivatives of the AFIR function of Maeda et al., J. Comput. Chem. 2018, 39,
//! 233, in the form of [`super::afir`]). In Cartesian coordinates the part of `s_kl` off the
//! diagonal is made of outer products of the gradients of `s` and `D`, so a Hessian costs the
//! number of pairs plus the square of the number of coordinates, where the automatic
//! derivatives of [`super::engine::AdBias`] cost the number of pairs times that square. In a
//! cell the stress is the virial of the pair distances (a strain scales every pair vector, the
//! lattice translation of an image included), and the strain Hessian is that of a function of
//! radial coordinates ([`crate::domain::StrainHessian::add_radial_function`]).
//!
//! MultiOptPy: no counterpart (new in mopt-rs).
//!
//! This file is part of mopt-rs.
//! Copyright (C) 2023-2026 ss0832
//! SPDX-License-Identifier: GPL-3.0-or-later

use faer::Mat;

use crate::domain::{AtomId, EvalOutput, MolecularSystem, Quantity};
use crate::error::{MoptError, MoptResult};
use crate::math::ad::HyperDual;

/// One atom pair at one periodic image: `d = r_i - r_j` (with the lattice translation of the
/// image) and its length.
#[derive(Debug, Clone, Copy)]
pub(crate) struct PairImage {
    /// Atom of the first fragment.
    pub i: AtomId,
    /// Atom of the second fragment.
    pub j: AtomId,
    /// `r_i - r_j` (Bohr).
    pub d: [f64; 3],
    /// Its length.
    pub r: f64,
}

/// A hyper-dual number at `x` with both directions along `x`: a function of it returns its
/// value, first, and second derivative.
pub(crate) fn seeded(x: f64) -> HyperDual {
    HyperDual {
        f0: x,
        f1: 1.0,
        f2: 1.0,
        f12: 0.0,
    }
}

/// Value, first, and second derivative of a function evaluated on [`seeded`].
pub(crate) fn jet(h: HyperDual) -> [f64; 3] {
    [h.f0, h.f1, h.f12]
}

/// A piece of energy `W(N / D)` or `W(N)` over pair images.
pub(crate) struct Piece<'a> {
    /// `n_k`, `n'_k`, `n''_k` per pair image.
    pub numerator: Vec<[f64; 3]>,
    /// `m_k`, `m'_k`, `m''_k` per pair image (`None`: a sum, `D = 1`).
    pub denominator: Option<Vec<[f64; 3]>>,
    /// `W` over a hyper-dual number.
    pub outer: &'a dyn Fn(HyperDual) -> HyperDual,
}

/// An output of `sys` with nothing in it: the Hessian when `need_hessian`, the stress in a
/// cell, the strain Hessian with both.
pub(crate) fn empty_output(sys: &MolecularSystem, need_hessian: bool) -> EvalOutput {
    let dof = sys.dof();
    let cell = sys.active_cell().is_some();
    EvalOutput {
        energy: Quantity::new(0.0),
        gradient_bohr: faer::Col::zeros(dof),
        hessian_bohr: need_hessian.then(|| Mat::zeros(dof, dof)),
        orbitals: None,
        stress: cell.then_some([[0.0; 3]; 3]),
        strain_hessian: (cell && need_hessian).then(|| crate::domain::StrainHessian::zeros(dof)),
    }
}

/// Add the energy of `piece` over `pairs` to `out` (made by [`empty_output`]): energy,
/// gradient, and what else `out` holds.
pub(crate) fn add_piece(
    sys: &MolecularSystem,
    pairs: &[PairImage],
    piece: &Piece<'_>,
    out: &mut EvalOutput,
) -> MoptResult<()> {
    if pairs.iter().any(|q| q.r < 1e-8) {
        return Err(MoptError::calc("artificial force: coincident atoms"));
    }
    let num = &piece.numerator;
    let total = |jets: &[[f64; 3]]| jets.iter().map(|j| j[0]).sum::<f64>();
    let (n_sum, d_sum) = (total(num), piece.denominator.as_deref().map_or(1.0, total));
    let s = n_sum / d_sum;
    let [energy, w1, w2] = jet((piece.outer)(seeded(s)));
    // m'_k and m''_k (zero for a sum).
    let den = |k: usize, order: usize| piece.denominator.as_ref().map_or(0.0, |d| d[k][order]);
    // s_k and the diagonal part of s_kl.
    let c1: Vec<f64> = (0..pairs.len())
        .map(|k| (num[k][1] - s * den(k, 1)) / d_sum)
        .collect();
    let c2: Vec<f64> = (0..pairs.len())
        .map(|k| (num[k][2] - s * den(k, 2)) / d_sum)
        .collect();
    let first: Vec<f64> = c1.iter().map(|c| w1 * c).collect();
    let unit: Vec<[f64; 3]> = pairs.iter().map(|q| q.d.map(|x| x / q.r)).collect();

    out.energy = Quantity::new(out.energy.value() + energy);
    for ((q, u), e) in pairs.iter().zip(&unit).zip(&first) {
        for (c, along) in u.iter().enumerate() {
            out.gradient_bohr[q.i.dof(c)] += e * along;
            out.gradient_bohr[q.j.dof(c)] -= e * along;
        }
    }

    if let Some(h) = out.hessian_bohr.as_mut() {
        // The atoms of the piece, and the gradients of s and D over their coordinates.
        let mut atoms: Vec<AtomId> = pairs.iter().flat_map(|q| [q.i, q.j]).collect();
        atoms.sort_unstable();
        atoms.dedup();
        let slot = |a: AtomId| atoms.binary_search(&a).unwrap_or(0);
        let n = 3 * atoms.len();
        let (mut gs, mut gd) = (vec![0.0; n], vec![0.0; n]);
        for (k, q) in pairs.iter().enumerate() {
            let (i, j) = (slot(q.i), slot(q.j));
            for (c, along) in unit[k].iter().enumerate() {
                gs[3 * i + c] += c1[k] * along;
                gs[3 * j + c] -= c1[k] * along;
                gd[3 * i + c] += den(k, 1) * along;
                gd[3 * j + c] -= den(k, 1) * along;
            }
        }
        // W'' grad s grad s^T - W' (grad s grad D^T + grad D grad s^T) / D.
        let dof_of = |x: usize| atoms[x / 3].dof(x % 3);
        for x in 0..n {
            for y in 0..n {
                let v = w2 * gs[x] * gs[y] - w1 * (gs[x] * gd[y] + gd[x] * gs[y]) / d_sum;
                if v != 0.0 {
                    h[(dof_of(x), dof_of(y))] += v;
                }
            }
        }
        // W' sum_k [c2 u u^T + c1 (1 - u u^T) / r] in the [[+, -], [-, +]] pattern.
        for (k, q) in pairs.iter().enumerate() {
            let u = &unit[k];
            for x in 0..3 {
                for y in 0..3 {
                    let delta = if x == y { 1.0 } else { 0.0 };
                    let v = w1 * (c2[k] * u[x] * u[y] + c1[k] * (delta - u[x] * u[y]) / q.r);
                    h[(q.i.dof(x), q.i.dof(y))] += v;
                    h[(q.j.dof(x), q.j.dof(y))] += v;
                    h[(q.i.dof(x), q.j.dof(y))] -= v;
                    h[(q.j.dof(x), q.i.dof(y))] -= v;
                }
            }
        }
    }

    if let (Some(stress), Some(cell)) = (out.stress.as_mut(), sys.active_cell()) {
        // Under a strain 1 + e the vector d of a pair image goes to (1 + e) d.
        let volume = cell.volume_bohr3();
        for (k, q) in pairs.iter().enumerate() {
            for (a, row) in stress.iter_mut().enumerate() {
                for (b, value) in row.iter_mut().enumerate() {
                    *value += first[k] * q.d[a] * q.d[b] / (q.r * volume);
                }
            }
        }
    }

    if let Some(sh) = out.strain_hessian.as_mut() {
        let radial: Vec<(Option<(usize, usize)>, f64, [f64; 3])> = pairs
            .iter()
            .zip(&unit)
            .map(|(q, u)| (Some((q.j.index(), q.i.index())), q.r, *u))
            .collect();
        let second = |k: usize, l: usize| -> f64 {
            let mut e = w2 * c1[k] * c1[l] - w1 * (c1[k] * den(l, 1) + den(k, 1) * c1[l]) / d_sum;
            if k == l {
                e += w1 * c2[k];
            }
            e
        };
        sh.add_radial_function(&radial, &first, &second);
    }
    Ok(())
}

/// Add `part` (an output of the same structure) to `out`. A stress or a strain Hessian that
/// `part` does not have is dropped from the sum: it is kept only when every part gives one.
pub(crate) fn add_output(out: &mut EvalOutput, part: &EvalOutput) {
    out.energy = Quantity::new(out.energy.value() + part.energy.value());
    out.gradient_bohr += &part.gradient_bohr;
    out.hessian_bohr = match (out.hessian_bohr.take(), &part.hessian_bohr) {
        (Some(a), Some(b)) => Some(a + b),
        _ => None,
    };
    out.stress = match (out.stress, part.stress) {
        (Some(a), Some(b)) => Some(std::array::from_fn(|x| {
            std::array::from_fn(|y| a[x][y] + b[x][y])
        })),
        _ => None,
    };
    out.strain_hessian = match (out.strain_hessian.take(), &part.strain_hessian) {
        (Some(mut a), Some(b)) => {
            a.add(b);
            Some(a)
        }
        _ => None,
    };
}

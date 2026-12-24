//! Molecular orbitals as a calculator hands them out: coefficients in its atomic orbitals,
//! energies, occupations, and the overlap of the atomic orbitals; for the generalized
//! (non-collinear) reference the complex two-component spinors; where the calculator says, the
//! Gaussian basis of the atomic orbitals and the structure they belong to.
//!
//! **Spin blocks.** Every analysis here goes through the spin blocks of the one-particle
//! density in the atomic orbitals, `D^{st}_mu,nu = sum_k n_k C^s_mu,k conj(C^t_nu,k)` (`s, t`
//! alpha or beta; collinear sets: `D^ab = 0`), with the overlap `S` of the atomic orbitals:
//!
//! - Mulliken populations of the atoms, `N_A = sum_{mu in A} Re[(D^aa S + D^bb S)_mu,mu]`, and
//!   magnetization vectors `m_A,k = sum_{mu in A} Re (rho_k S)_mu,mu` of the magnetization
//!   densities `rho_x = D^ab + D^ba`, `rho_y = i (D^ab - D^ba)`, `rho_z = D^aa - D^bb`
//!   (electrons; `<S_k> = m_k / 2`), the convention of the built-in g-xTB
//!   (`pes::native::gxtb::density`);
//! - `<S^2>` of a single determinant (or of the Fermi-smeared ensemble of non-interacting
//!   electrons, for which Wick's theorem holds as well): with `s_k = sigma_k / 2` and the
//!   density `gamma` of spin orbitals, `<S^2> = 3/4 N + sum_k [Tr(gamma s_k)^2 - Tr(s_k gamma
//!   s_k gamma)]` (the direct and exchange parts of the two-electron operator `sum_{i != j}
//!   s_i . s_j`). In the atomic orbitals, with `M_st = S D^{st}`,
//!   `<S^2> = 3/4 N + |m|^2 / 4 - [1/4 Tr(M_aa^2) + 1/4 Tr(M_bb^2) + Tr(M_aa M_bb) - 1/2
//!   Tr(M_ab M_ba)]`, `m` the total magnetization vector. For collinear spins this is the
//!   formula of Loewdin (Phys. Rev. 1955, 97, 1509) and of Amos and Hall (Proc. R. Soc. A
//!   1961, 263, 483), `S_z (S_z + 1) + N_b - Tr(P^a S P^b S)`; for spinors the generalized
//!   Hartree-Fock expression (Jimenez-Hoyos, Henderson, Scuseria, J. Chem. Theory Comput. 2011,
//!   7, 2667; Small, Sundstrom, Head-Gordon, J. Chem. Phys. 2015, 142, 094112).
//! - The natural orbitals of the charge density `P = Re(D^aa + D^bb)` (real: the imaginary
//!   part is antisymmetric and does not enter the density of real atomic orbitals), `S P S c =
//!   S c n` with occupations `0 <= n <= 2` summing to `N`: what the spinors of the generalized
//!   reference look like in a file for real orbitals (Molden).
//!
//! Reference: R. S. Mulliken, J. Chem. Phys. 1955, 23, 1833.
//!
//! MultiOptPy: no counterpart (new in mopt-rs). `WFAnalyzer/MO_analysis.py` expects
//! `orbital_coefficients`, `overlap_matrix`, and `orbital_energies` on a calculator, which
//! none of MultiOptPy's calculators provides.
//!
//! This file is part of mopt-rs.
//! Copyright (C) 2023-2026 ss0832
//! SPDX-License-Identifier: GPL-3.0-or-later

use faer::{c64, Mat};

use crate::domain::MolecularSystem;
use crate::error::{MoptError, MoptResult};
use crate::math::linalg::{mul, symmetric_eigen};

/// The orbitals of one spin, or the spatial orbitals of a closed shell.
#[derive(Debug, Clone, PartialEq)]
pub struct OrbitalSet {
    /// Coefficients in the atomic orbitals: column `k` is orbital `k`.
    pub coefficients: Mat<f64>,
    /// Orbital energies (Hartree).
    pub energies: Vec<f64>,
    /// Occupations (0 to 1 for one spin, 0 to 2 for the orbitals of a closed shell).
    pub occupations: Vec<f64>,
}

impl OrbitalSet {
    /// Checked construction: one energy and one occupation per column, all finite.
    pub fn new(
        coefficients: Mat<f64>,
        energies: Vec<f64>,
        occupations: Vec<f64>,
    ) -> MoptResult<Self> {
        let n = coefficients.ncols();
        if energies.len() != n || occupations.len() != n {
            return Err(MoptError::config(format!(
                "{n} orbitals with {} energies and {} occupations",
                energies.len(),
                occupations.len()
            )));
        }
        let finite = energies.iter().chain(&occupations).all(|v| v.is_finite())
            && (0..n).all(|k| (0..coefficients.nrows()).all(|r| coefficients[(r, k)].is_finite()));
        if !finite {
            return Err(MoptError::calc("an orbital is not finite"));
        }
        Ok(Self {
            coefficients,
            energies,
            occupations,
        })
    }

    /// Number of orbitals.
    pub fn len(&self) -> usize {
        self.energies.len()
    }

    /// Whether there are no orbitals.
    pub fn is_empty(&self) -> bool {
        self.energies.is_empty()
    }

    /// Number of atomic orbitals.
    pub fn n_basis(&self) -> usize {
        self.coefficients.nrows()
    }

    /// The density `C n C^T` of the set.
    pub fn density(&self) -> Mat<f64> {
        let c = &self.coefficients;
        let weighted = Mat::from_fn(c.nrows(), c.ncols(), |i, k| c[(i, k)] * self.occupations[k]);
        mul(weighted.as_ref(), c.transpose())
    }
}

/// The complex two-component spinors of the generalized (non-collinear) reference.
#[derive(Debug, Clone, PartialEq)]
pub struct SpinorSet {
    /// Coefficients (`2n x m`): rows `0..n` the alpha components in the `n` atomic orbitals,
    /// rows `n..2n` the beta components; column `k` is spinor `k`.
    pub coefficients: Mat<c64>,
    /// Spinor energies (Hartree).
    pub energies: Vec<f64>,
    /// Occupations (0 to 1).
    pub occupations: Vec<f64>,
}

impl SpinorSet {
    /// Checked construction: an even number of rows, one energy and one occupation per
    /// column, all finite.
    pub fn new(
        coefficients: Mat<c64>,
        energies: Vec<f64>,
        occupations: Vec<f64>,
    ) -> MoptResult<Self> {
        let m = coefficients.ncols();
        if !coefficients.nrows().is_multiple_of(2) || energies.len() != m || occupations.len() != m
        {
            return Err(MoptError::config(format!(
                "{} spinor rows (alpha and beta blocks) with {m} spinors, {} energies and {} \
                 occupations",
                coefficients.nrows(),
                energies.len(),
                occupations.len()
            )));
        }
        let finite = energies.iter().chain(&occupations).all(|v| v.is_finite())
            && (0..m).all(|k| {
                (0..coefficients.nrows()).all(|r| {
                    coefficients[(r, k)].re.is_finite() && coefficients[(r, k)].im.is_finite()
                })
            });
        if !finite {
            return Err(MoptError::calc("a spinor is not finite"));
        }
        Ok(Self {
            coefficients,
            energies,
            occupations,
        })
    }

    /// Number of atomic orbitals (half the rows).
    pub fn n_basis(&self) -> usize {
        self.coefficients.nrows() / 2
    }

    /// The real and imaginary parts of the alpha (`spin = 0`) or beta (`1`) components.
    pub fn component(&self, spin: usize) -> (Mat<f64>, Mat<f64>) {
        let (n, c) = (self.n_basis(), &self.coefficients);
        let off = spin.min(1) * n;
        (
            Mat::from_fn(n, c.ncols(), |i, k| c[(off + i, k)].re),
            Mat::from_fn(n, c.ncols(), |i, k| c[(off + i, k)].im),
        )
    }
}

/// One contracted shell of spherical (or Cartesian) Gaussian atomic orbitals.
#[derive(Debug, Clone, PartialEq)]
pub struct GaussianShell {
    /// The atom (0-based) it sits on.
    pub atom: usize,
    /// Angular momentum.
    pub l: usize,
    /// Exponents (Bohr^-2).
    pub exponents: Vec<f64>,
    /// Contraction coefficients of normalized primitives (the convention of Molden files);
    /// the contracted function is normalized.
    pub coefficients: Vec<f64>,
    /// The `(l + 1)(l + 2)/2` Cartesian functions `x^i y^j z^k` (`i` from `l` down, then `j`;
    /// each normalized) instead of the spherical ones: the Cartesian shells of a file of
    /// another program (`mopt_descriptors::gaussian`).
    pub cartesian: bool,
}

impl GaussianShell {
    /// The number of its atomic orbitals.
    pub fn n_ao(&self) -> usize {
        mopt_descriptors::gaussian::function_count(self.l, self.cartesian)
    }
}

/// The Gaussian basis of the atomic orbitals of one structure: spherical functions (real
/// solid harmonics; the Cartesian ones of a Cartesian shell), shell by shell, `2l + 1` per
/// shell in the order `m = -l, ..., l`
/// (p: y, z, x; d: xy, yz, 2z^2 - x^2 - y^2, xz, x^2 - y^2; f: y(3x^2 - y^2), xyz,
/// y(4z^2 - x^2 - y^2), z(2z^2 - 3x^2 - 3y^2), x(4z^2 - x^2 - y^2), z(x^2 - y^2), x(x^2 - 3y^2)),
/// every function normalized. A basis whose contractions depend on the structure (the
/// q-vSZP basis of g-xTB) belongs to exactly one structure ([`Orbitals::structure_hash`]).
#[derive(Debug, Clone, PartialEq)]
pub struct GaussianBasis {
    /// The shells, atom by atom.
    pub shells: Vec<GaussianShell>,
}

impl GaussianBasis {
    /// Number of atomic orbitals.
    pub fn n_ao(&self) -> usize {
        self.shells.iter().map(GaussianShell::n_ao).sum()
    }

    /// The atom of every atomic orbital.
    pub fn atom_of_ao(&self) -> Vec<usize> {
        self.shells
            .iter()
            .flat_map(|s| std::iter::repeat_n(s.atom, s.n_ao()))
            .collect()
    }
}

/// A hash of the atoms and coordinates of `sys` (the bits of the Cartesian coordinates in
/// Bohr; FNV-1a, 64 bits): orbitals carry the hash of the structure they were computed at, so
/// that they are never combined with the basis or the atoms of another structure.
pub fn structure_hash(sys: &MolecularSystem) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    let mut eat = |bytes: &[u8]| {
        for b in bytes {
            h ^= u64::from(*b);
            h = h.wrapping_mul(0x0000_0100_0000_01b3);
        }
    };
    for e in &sys.elements {
        eat(&[e.atomic_number()]);
    }
    let x = sys.coords_flat_bohr();
    for k in 0..x.nrows() {
        eat(&x[k].to_bits().to_le_bytes());
    }
    h
}

/// The spin blocks of a density in the atomic orbitals (real and imaginary parts), in the
/// order aa, ab, ba, bb.
struct SpinBlocks {
    re: [Mat<f64>; 4],
    im: [Mat<f64>; 4],
    /// Only the real aa and bb blocks are not zero.
    collinear: bool,
}

impl SpinBlocks {
    fn collinear(alpha: Mat<f64>, beta: Mat<f64>) -> Self {
        let n = alpha.nrows();
        let z = || Mat::<f64>::zeros(n, n);
        Self {
            re: [alpha, z(), z(), beta],
            im: [z(), z(), z(), z()],
            collinear: true,
        }
    }

    fn of_spinors(set: &SpinorSet) -> Self {
        let parts = [set.component(0), set.component(1)];
        let n = set.n_basis();
        let weighted = |m: &Mat<f64>| {
            Mat::from_fn(m.nrows(), m.ncols(), |i, k| m[(i, k)] * set.occupations[k])
        };
        let mut re: [Mat<f64>; 4] = std::array::from_fn(|_| Mat::zeros(n, n));
        let mut im: [Mat<f64>; 4] = std::array::from_fn(|_| Mat::zeros(n, n));
        for (s, (rs, is)) in parts.iter().enumerate() {
            let (wr, wi) = (weighted(rs), weighted(is));
            for (t, (rt, it)) in parts.iter().enumerate() {
                // (R_s + i I_s) n (R_t - i I_t)^T.
                re[2 * s + t] = mul(wr.as_ref(), rt.transpose()) + mul(wi.as_ref(), it.transpose());
                im[2 * s + t] = mul(wi.as_ref(), rt.transpose()) - mul(wr.as_ref(), it.transpose());
            }
        }
        Self {
            re,
            im,
            collinear: false,
        }
    }

    /// `sum_{mu in atom} (D^{st} S)_mu,mu` per atom and block (real, imaginary).
    fn atom_traces(
        &self,
        overlap: &Mat<f64>,
        atom_of_ao: &[usize],
        atoms: usize,
    ) -> [Vec<(f64, f64)>; 4] {
        let n = overlap.nrows();
        std::array::from_fn(|b| {
            let mut out = vec![(0.0, 0.0); atoms];
            for (mu, &a) in atom_of_ao.iter().enumerate().take(n) {
                let (mut r, mut i) = (0.0, 0.0);
                for nu in 0..n {
                    r += self.re[b][(mu, nu)] * overlap[(nu, mu)];
                    i += self.im[b][(mu, nu)] * overlap[(nu, mu)];
                }
                out[a].0 += r;
                out[a].1 += i;
            }
            out
        })
    }

    /// Populations and magnetization vectors (electrons) of the groups of `atom_of_ao`.
    fn populations(
        &self,
        overlap: &Mat<f64>,
        atom_of_ao: &[usize],
        atoms: usize,
    ) -> Vec<(f64, [f64; 3])> {
        let t = self.atom_traces(overlap, atom_of_ao, atoms);
        (0..atoms)
            .map(|a| {
                let (aa, ab, ba, bb) = (t[0][a], t[1][a], t[2][a], t[3][a]);
                // rho_y = i (D^ab - D^ba): Re[i (x + i y)] = -y.
                (aa.0 + bb.0, [ab.0 + ba.0, -(ab.1 - ba.1), aa.0 - bb.0])
            })
            .collect()
    }

    /// `<S^2>` (module documentation).
    fn spin_square(&self, overlap: &Mat<f64>) -> f64 {
        let n = overlap.nrows();
        let all = vec![0usize; n];
        let (count, m) = self.populations(overlap, &all, 1)[0];
        let sm: Vec<(Mat<f64>, Mat<f64>)> = (0..4)
            .map(|b| {
                if self.collinear && (b == 1 || b == 2) {
                    return (Mat::zeros(n, n), Mat::zeros(n, n));
                }
                let im = if self.collinear {
                    Mat::zeros(n, n)
                } else {
                    mul(overlap.as_ref(), self.im[b].as_ref())
                };
                (mul(overlap.as_ref(), self.re[b].as_ref()), im)
            })
            .collect();
        // Re Tr(X Y) of complex matrices.
        let trace = |x: &(Mat<f64>, Mat<f64>), y: &(Mat<f64>, Mat<f64>)| -> f64 {
            let mut acc = 0.0;
            for i in 0..n {
                for j in 0..n {
                    acc += x.0[(i, j)] * y.0[(j, i)] - x.1[(i, j)] * y.1[(j, i)];
                }
            }
            acc
        };
        let exchange =
            0.25 * trace(&sm[0], &sm[0]) + 0.25 * trace(&sm[3], &sm[3]) + trace(&sm[0], &sm[3])
                - 0.5 * trace(&sm[1], &sm[2]);
        0.75 * count + 0.25 * (m[0] * m[0] + m[1] * m[1] + m[2] * m[2]) - exchange
    }
}

/// The orbitals of a structure.
#[derive(Debug, Clone, PartialEq)]
pub struct Orbitals {
    /// Overlap of the atomic orbitals.
    pub overlap: Mat<f64>,
    /// The orbitals of the alpha spin, or the spatial orbitals of a closed shell (then
    /// `beta` is `None` and the occupations go up to 2). With [`Self::spinors`]: the natural
    /// orbitals of the charge density (energies zero, occupations 0 to 2).
    pub alpha: OrbitalSet,
    /// The orbitals of the beta spin of an open shell.
    pub beta: Option<OrbitalSet>,
    /// The atom (0-based) of every atomic orbital, when the calculator says (the projection of
    /// the orbitals of one structure on those of another needs it).
    pub atom_of_ao: Option<Vec<usize>>,
    /// The complex two-component spinors of the generalized (non-collinear) reference.
    pub spinors: Option<SpinorSet>,
    /// The Gaussian basis of the atomic orbitals, where the calculator says (Molden files).
    pub basis: Option<GaussianBasis>,
    /// The hash of the structure the orbitals (and the basis) belong to ([`structure_hash`]).
    pub structure_hash: Option<u64>,
    /// `max |C^T S C - 1|` with the true overlap where the calculator orthonormalized the
    /// orbitals in another metric (g-xTB where it floors the spectrum of the overlap).
    pub metric_deviation: Option<f64>,
    /// What the orbitals are (`g-xTB (U)`), for files and logs.
    pub label: Option<String>,
    /// The electrons of every neutral atom in the atomic orbitals of the calculation (the
    /// valence electrons of a valence basis, the atomic number less the electrons of an
    /// effective core potential), where the calculator says: the zero of the atomic charges.
    pub reference_electrons: Option<Vec<f64>>,
    /// Why those electrons are not known and must not be guessed (the orbitals of a Molden
    /// file that does not say them): the charges are refused with this reason.
    pub reference_unknown: Option<String>,
}

impl Orbitals {
    /// Checked construction: the sets and the overlap are in the same atomic orbitals.
    pub fn new(overlap: Mat<f64>, alpha: OrbitalSet, beta: Option<OrbitalSet>) -> MoptResult<Self> {
        let n = overlap.nrows();
        let sets = std::iter::once(&alpha).chain(beta.as_ref());
        if overlap.ncols() != n || sets.clone().any(|s| s.n_basis() != n) {
            return Err(MoptError::config(
                "orbitals and overlap matrix differ in the number of atomic orbitals",
            ));
        }
        Ok(Self {
            overlap,
            alpha,
            beta,
            atom_of_ao: None,
            spinors: None,
            basis: None,
            structure_hash: None,
            metric_deviation: None,
            label: None,
            reference_electrons: None,
            reference_unknown: None,
        })
    }

    /// The orbitals of the generalized reference: the spinors, with the natural orbitals of
    /// the charge density as [`Self::alpha`] (module documentation).
    pub fn general(overlap: Mat<f64>, spinors: SpinorSet) -> MoptResult<Self> {
        let n = overlap.nrows();
        if overlap.ncols() != n || spinors.n_basis() != n {
            return Err(MoptError::config(
                "spinors and overlap matrix differ in the number of atomic orbitals",
            ));
        }
        let blocks = SpinBlocks::of_spinors(&spinors);
        let p = Mat::from_fn(n, n, |i, j| {
            0.5 * (blocks.re[0][(i, j)]
                + blocks.re[3][(i, j)]
                + blocks.re[0][(j, i)]
                + blocks.re[3][(j, i)])
        });
        let (occupations, coefficients) = natural_orbitals(&overlap, &p)?;
        let natural = OrbitalSet::new(coefficients, vec![0.0; occupations.len()], occupations)?;
        let mut out = Self::new(overlap, natural, None)?;
        out.spinors = Some(spinors);
        Ok(out)
    }

    /// With the atom of every atomic orbital (checked: one per atomic orbital).
    pub fn with_atoms(mut self, atom_of_ao: Vec<usize>) -> MoptResult<Self> {
        if atom_of_ao.len() != self.overlap.nrows() {
            return Err(MoptError::config(format!(
                "{} atoms of atomic orbitals for {} atomic orbitals",
                atom_of_ao.len(),
                self.overlap.nrows()
            )));
        }
        self.atom_of_ao = Some(atom_of_ao);
        Ok(self)
    }

    /// With the Gaussian basis of the atomic orbitals and the hash of the structure it and the
    /// orbitals belong to (checked: as many atomic orbitals).
    pub fn with_basis(mut self, basis: GaussianBasis, structure_hash: u64) -> MoptResult<Self> {
        if basis.n_ao() != self.overlap.nrows() {
            return Err(MoptError::config(format!(
                "a basis of {} atomic orbitals for orbitals in {}",
                basis.n_ao(),
                self.overlap.nrows()
            )));
        }
        if self.atom_of_ao.is_none() {
            self.atom_of_ao = Some(basis.atom_of_ao());
        }
        self.basis = Some(basis);
        self.structure_hash = Some(structure_hash);
        Ok(self)
    }

    /// The sets with their names (`alpha` and `beta`, or `closed shell`; `natural` for the
    /// natural orbitals of spinors).
    pub fn sets(&self) -> Vec<(&'static str, &OrbitalSet)> {
        match (&self.beta, &self.spinors) {
            (_, Some(_)) => vec![("natural", &self.alpha)],
            (Some(beta), None) => vec![("alpha", &self.alpha), ("beta", beta)],
            (None, None) => vec![("closed shell", &self.alpha)],
        }
    }

    /// An error for analyses that need real orbitals of one spin (or of a closed shell),
    /// where the orbitals are complex spinors.
    pub fn require_real(&self, analysis: &str) -> MoptResult<()> {
        if self.spinors.is_some() {
            return Err(MoptError::unsupported(format!(
                "{analysis}: the orbitals of the generalized (non-collinear) reference are \
                 complex two-component spinors, and the analysis needs real orbitals of one \
                 spin; use the R, U or RO reference"
            )));
        }
        Ok(())
    }

    fn blocks(&self) -> SpinBlocks {
        if let Some(s) = &self.spinors {
            return SpinBlocks::of_spinors(s);
        }
        match &self.beta {
            Some(beta) => SpinBlocks::collinear(self.alpha.density(), beta.density()),
            None => {
                let mut half = self.alpha.density();
                half *= faer::Scale(0.5);
                SpinBlocks::collinear(half.clone(), half)
            }
        }
    }

    /// `<S^2>` with [`Self::overlap`] (module documentation); 0 for a closed shell.
    pub fn spin_square(&self) -> f64 {
        if self.beta.is_none() && self.spinors.is_none() {
            return 0.0;
        }
        self.blocks().spin_square(&self.overlap)
    }

    /// Mulliken populations (electrons) and magnetization vectors (electrons, `2 <S>`) of the
    /// atoms; `None` without the atoms of the atomic orbitals.
    pub fn mulliken(&self) -> Option<Vec<(f64, [f64; 3])>> {
        let atoms = self.atom_of_ao.as_ref()?;
        let count = atoms.iter().max().map_or(0, |m| m + 1);
        Some(self.blocks().populations(&self.overlap, atoms, count))
    }

    /// The energies of the highest occupied and the lowest empty orbital (spinor) of all
    /// sets (Hartree): an orbital counts as occupied when it holds more than half of what it
    /// can (one electron of one spin or a spinor, two in a closed shell); where both spins have
    /// the same orbitals (a restricted open shell), when it holds more than half an electron.
    pub fn frontier(&self) -> (Option<f64>, Option<f64>) {
        let mut homo: Option<f64> = None;
        let mut lumo: Option<f64> = None;
        let mut take = |energies: &[f64], occupations: &[f64], capacity: f64| {
            for (e, n) in energies.iter().zip(occupations) {
                if *n > 0.5 * capacity {
                    homo = Some(homo.map_or(*e, |h| h.max(*e)));
                } else {
                    lumo = Some(lumo.map_or(*e, |l| l.min(*e)));
                }
            }
        };
        match (&self.spinors, &self.beta) {
            (Some(s), _) => take(&s.energies, &s.occupations, 1.0),
            // A restricted open shell (one set of orbitals for both spins): the singly
            // occupied orbitals are occupied, the lowest empty one is empty in both spins.
            (None, Some(beta))
                if beta.energies == self.alpha.energies
                    && beta.coefficients == self.alpha.coefficients =>
            {
                let both: Vec<f64> = self
                    .alpha
                    .occupations
                    .iter()
                    .zip(&beta.occupations)
                    .map(|(a, b)| a + b)
                    .collect();
                take(&self.alpha.energies, &both, 1.0);
            }
            (None, Some(beta)) => {
                take(&self.alpha.energies, &self.alpha.occupations, 1.0);
                take(&beta.energies, &beta.occupations, 1.0);
            }
            (None, None) => take(&self.alpha.energies, &self.alpha.occupations, 2.0),
        }
        (homo, lumo)
    }

    /// `max |C^T M C - 1|` of every set (spinors: `C^dagger (1 (x) M) C`) in the metric `m`.
    pub fn orthonormality_error(&self, m: &Mat<f64>) -> f64 {
        let n = m.nrows();
        // (R - iI)^T M' (R + iI) = R^T M' R + I^T M' I + i (R^T M' I - I^T M' R), M' = 1 (x) M
        // for the 2n rows of spinors, M for the n rows of real orbitals.
        let error = |re: &Mat<f64>, im: &Mat<f64>| -> f64 {
            let blocks = re.nrows() / n.max(1);
            let times = |x: &Mat<f64>| {
                let mut out = Mat::<f64>::zeros(x.nrows(), x.ncols());
                for b in 0..blocks {
                    let part = Mat::from_fn(n, x.ncols(), |i, k| x[(b * n + i, k)]);
                    let prod = mul(m.as_ref(), part.as_ref());
                    for k in 0..x.ncols() {
                        for i in 0..n {
                            out[(b * n + i, k)] = prod[(i, k)];
                        }
                    }
                }
                out
            };
            let (mr, mi) = (times(re), times(im));
            let real = mul(re.transpose(), mr.as_ref()) + mul(im.transpose(), mi.as_ref());
            let imag = mul(re.transpose(), mi.as_ref()) - mul(im.transpose(), mr.as_ref());
            let mut worst = 0.0_f64;
            for i in 0..real.nrows() {
                for j in 0..real.ncols() {
                    let target = if i == j { 1.0 } else { 0.0 };
                    worst = worst
                        .max((real[(i, j)] - target).abs())
                        .max(imag[(i, j)].abs());
                }
            }
            worst
        };
        match &self.spinors {
            Some(s) => {
                let c = &s.coefficients;
                let re = Mat::from_fn(c.nrows(), c.ncols(), |i, k| c[(i, k)].re);
                let im = Mat::from_fn(c.nrows(), c.ncols(), |i, k| c[(i, k)].im);
                error(&re, &im)
            }
            None => self
                .sets()
                .iter()
                .map(|(_, set)| {
                    let c = &set.coefficients;
                    error(c, &Mat::zeros(c.nrows(), c.ncols()))
                })
                .fold(0.0, f64::max),
        }
    }
}

/// The natural orbitals of the real symmetric density `p` in the metric `s`: `s p s c = s c
/// n`, occupations descending, `c^T s c = 1`.
pub fn natural_orbitals(s: &Mat<f64>, p: &Mat<f64>) -> MoptResult<(Vec<f64>, Mat<f64>)> {
    let n = s.nrows();
    let (w, u) = symmetric_eigen(s)?;
    if (0..n).any(|k| w[k].is_nan() || w[k] <= 0.0) {
        return Err(MoptError::linalg(
            "the overlap of the atomic orbitals is not positive definite",
        ));
    }
    let root = Mat::from_fn(n, n, |i, k| u[(i, k)] * w[k].sqrt());
    let inverse_root = Mat::from_fn(n, n, |i, k| u[(i, k)] / w[k].sqrt());
    let half = mul(root.as_ref(), u.transpose());
    let minus_half = mul(inverse_root.as_ref(), u.transpose());
    let mut m = mul(mul(half.as_ref(), p.as_ref()).as_ref(), half.as_ref());
    crate::math::linalg::symmetrize(&mut m);
    let (occ, y) = symmetric_eigen(&m)?;
    let c = mul(minus_half.as_ref(), y.as_ref());
    let occupations: Vec<f64> = (0..n).rev().map(|k| occ[k]).collect();
    let coefficients = Mat::from_fn(n, n, |i, k| c[(i, n - 1 - k)]);
    Ok((occupations, coefficients))
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::needless_range_loop)]
mod tests {
    use super::*;

    #[test]
    fn sizes_are_checked() {
        let c = Mat::<f64>::identity(3, 2);
        assert!(OrbitalSet::new(c.clone(), vec![0.0, 1.0], vec![2.0, 0.0]).is_ok());
        assert!(OrbitalSet::new(c.clone(), vec![0.0], vec![2.0, 0.0]).is_err());
        assert!(OrbitalSet::new(c.clone(), vec![0.0, f64::NAN], vec![2.0, 0.0]).is_err());
        let set = OrbitalSet::new(c, vec![0.0, 1.0], vec![2.0, 0.0]).unwrap();
        assert_eq!((set.len(), set.n_basis(), set.is_empty()), (2, 3, false));
        let closed = Orbitals::new(Mat::identity(3, 3), set.clone(), None).unwrap();
        assert_eq!(closed.sets()[0].0, "closed shell");
        let open = Orbitals::new(Mat::identity(3, 3), set.clone(), Some(set.clone())).unwrap();
        assert_eq!(open.sets().len(), 2);
        assert!(Orbitals::new(Mat::identity(4, 4), set, None).is_err());
    }

    /// A rotation of the spin axis by `theta` about y: the spinor (a, b) -> (cos a - sin b,
    /// sin a + cos b) with half angles.
    fn rotated(c: &Mat<f64>, spins: &[usize], theta: f64) -> Mat<c64> {
        let n = c.nrows();
        let (co, si) = ((0.5 * theta).cos(), (0.5 * theta).sin());
        Mat::from_fn(2 * n, c.ncols(), |r, k| {
            let i = r % n;
            // Up spin: (cos, sin); down spin: (-sin, cos).
            let w = match (spins[k], r < n) {
                (0, true) => co,
                (0, false) => si,
                (_, true) => -si,
                (_, false) => co,
            };
            c64::new(c[(i, k)] * w, 0.0)
        })
    }

    /// Three orbitals in three non-orthogonal AOs: the spinors of a collinear determinant,
    /// rotated, have the `<S^2>` of the unrestricted formula and a magnetization of the same
    /// size along the rotated axis.
    #[test]
    fn spinors_of_a_rotated_collinear_state_give_the_unrestricted_spin() {
        let s = Mat::from_fn(3, 3, |i, j| if i == j { 1.0 } else { 0.2 });
        // Orthonormal orbitals in s: s^-1/2.
        let (w, u) = symmetric_eigen(&s).unwrap();
        let x = mul(
            Mat::from_fn(3, 3, |i, k| u[(i, k)] / w[k].sqrt()).as_ref(),
            u.transpose(),
        );
        // Different spatial orbitals for the two spins (a little rotated).
        let t = 0.3_f64;
        // The occupied beta orbital takes up some of the empty alpha one.
        let rot = Mat::from_fn(3, 3, |i, j| match (i, j) {
            (0, 0) | (2, 2) => t.cos(),
            (0, 2) => -t.sin(),
            (2, 0) => t.sin(),
            (1, 1) => 1.0,
            _ => 0.0,
        });
        let xb = mul(x.as_ref(), rot.as_ref());
        let alpha = OrbitalSet::new(x.clone(), vec![-1.0, -0.5, 0.2], vec![1.0, 1.0, 0.0]).unwrap();
        let beta = OrbitalSet::new(xb.clone(), vec![-0.9, 0.1, 0.3], vec![1.0, 0.0, 0.0]).unwrap();
        let u_orbitals = Orbitals::new(s.clone(), alpha, Some(beta))
            .unwrap()
            .with_atoms(vec![0, 0, 1])
            .unwrap();
        let expected = u_orbitals.spin_square();
        // Loewdin's formula directly.
        let pa = u_orbitals.alpha.density();
        let pb = u_orbitals.beta.as_ref().unwrap().density();
        let t = mul(
            mul(mul(pa.as_ref(), s.as_ref()).as_ref(), pb.as_ref()).as_ref(),
            s.as_ref(),
        );
        let tr: f64 = (0..3).map(|i| t[(i, i)]).sum();
        let sz = 0.5;
        assert!((expected - (sz * (sz + 1.0) + 1.0 - tr)).abs() < 1e-12);
        assert!(expected > 0.75 + 1e-3);
        // The same as spinors: the alpha orbitals with spin up, the beta ones with spin down,
        // all rotated by 0.7 rad.
        let both = Mat::from_fn(3, 6, |i, k| if k < 3 { x[(i, k)] } else { xb[(i, k - 3)] });
        let spins = [0, 0, 0, 1, 1, 1];
        let spinors = SpinorSet::new(
            rotated(&both, &spins, 0.7),
            vec![-1.0, -0.5, 0.2, -0.9, 0.1, 0.3],
            vec![1.0, 1.0, 0.0, 1.0, 0.0, 0.0],
        )
        .unwrap();
        let g = Orbitals::general(s.clone(), spinors)
            .unwrap()
            .with_atoms(vec![0, 0, 1])
            .unwrap();
        assert!(
            (g.spin_square() - expected).abs() < 1e-12,
            "{} {expected}",
            g.spin_square()
        );
        let mu = u_orbitals.mulliken().unwrap();
        let mg = g.mulliken().unwrap();
        for a in 0..2 {
            assert!((mu[a].0 - mg[a].0).abs() < 1e-12);
            let size_u = mu[a].1[2].abs();
            let size_g = (mg[a].1[0].powi(2) + mg[a].1[1].powi(2) + mg[a].1[2].powi(2)).sqrt();
            assert!((size_u - size_g).abs() < 1e-12);
            // Rotated about y: no y component, x : z = sin : cos.
            assert!(mg[a].1[1].abs() < 1e-12);
            assert!((mg[a].1[0] - mu[a].1[2] * 0.7_f64.sin()).abs() < 1e-12);
        }
        // Natural orbitals of the charge density: occupations sum to the electrons, in [0, 2],
        // orthonormal.
        let total: f64 = g.alpha.occupations.iter().sum();
        assert!((total - 3.0).abs() < 1e-12);
        assert!(g
            .alpha
            .occupations
            .iter()
            .all(|&n| (-1e-12..=2.0 + 1e-12).contains(&n)));
        assert!(g.orthonormality_error(&s) < 1e-12);
        let natural = Orbitals::new(s.clone(), g.alpha.clone(), None).unwrap();
        assert!(natural.orthonormality_error(&s) < 1e-12);
        assert_eq!(g.frontier(), (Some(-0.5), Some(0.1)));
        assert_eq!(u_orbitals.frontier(), (Some(-0.5), Some(0.1)));
        assert!(g.require_real("test").is_err() && u_orbitals.require_real("test").is_ok());
    }

    /// A restricted open shell (the same orbitals for both spins): `S (S + 1)` exactly.
    #[test]
    fn a_restricted_open_shell_is_a_pure_spin_state() {
        let s = Mat::<f64>::identity(4, 4);
        let c = Mat::<f64>::identity(4, 4);
        let e = vec![-1.0, -0.6, -0.3, 0.4];
        let alpha = OrbitalSet::new(c.clone(), e.clone(), vec![1.0, 1.0, 1.0, 0.0]).unwrap();
        let beta = OrbitalSet::new(c, e, vec![1.0, 0.0, 0.0, 0.0]).unwrap();
        let o = Orbitals::new(s, alpha, Some(beta)).unwrap();
        assert!((o.spin_square() - 2.0).abs() < 1e-14);
    }
}

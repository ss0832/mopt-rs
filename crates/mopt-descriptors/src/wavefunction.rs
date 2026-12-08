//! Wavefunctions from Molden files, from formatted checkpoint files of Gaussian (fchk) and (in
//! [`crate::aim`]) from the AIM files `.wfn` and `.wfx`: the atoms, the basis of every atom, the
//! orbitals with their energies and occupations, the normal modes (with the intensities of a
//! Molden file), and what the file says of charges, nuclear charges, the energy and the dipole;
//! and the properties computed from them (Mulliken charges, Mayer bond orders, the dipole of the
//! density, the density matrix by blocks of atoms).
//!
//! - Molden (G. Schaftenaar, J. H. Noordik, J. Comput.-Aided Mol. Des. 2000, 14, 123-134, DOI:
//!   10.1023/A:1008193805436, and the description of the format that comes with the program):
//!   `[Atoms]` (AU or Angs, also in parentheses; where the column of atomic numbers holds a
//!   number smaller than the atomic number of the element of the first column by the core of an
//!   effective core potential, 2, 10, 18, 28, 36, 46, 54, 60, 68, 78 or 92, as PySCF writes it,
//!   the element is that of the first column and the number its nuclear charge), `[GTO]` (per
//!   atom its own shells, `s`, `p`, `sp`, `d`, `f`, `g`;
//!   coefficients of normalized primitives), `[5D]`/`[5D7F]`/`[5D10F]`/`[7F]`/`[9G]`, `[MO]`,
//!   `[FREQ]` with `[FR-COORD]` and `[FR-NORM-COORD]`, `[INT]` (the IR intensity of every mode and,
//!   when a line has a second number, its Raman intensity), `[GEOMETRIES] XYZ`. A file of several
//!   structures (one `[Molden Format]` block after the other, as `mopt-rs` writes the frames of
//!   a path) is read block by block: **every frame has its own basis and orbitals**, and every
//!   atom its own shells (the q-vSZP basis of g-xTB changes with the charge of the atom, so two
//!   atoms of one element can have different contractions).
//! - fchk (the keys `Atomic numbers`, `Current cartesian coordinates`, `Shell types`, `Number
//!   of primitives per shell`, `Shell to atom map`, `Primitive exponents`, `Contraction
//!   coefficients`, `P(S=P) Contraction coefficients`, `Alpha`/`Beta Orbital Energies`,
//!   `Alpha`/`Beta MO coefficients`, `Number of alpha`/`beta electrons`, `Mulliken Charges`,
//!   `Dipole Moment`, `Nuclear charges`, `Total Energy`, `Charge`, `Multiplicity`, `Vib-NDim`,
//!   `Vib-E2` (its first `Vib-NDim` numbers, the wavenumbers), `Vib-Modes`; the description of
//!   the format in the documentation of Gaussian, gaussian.com/interfacing): shell types 0 (s), 1
//!   (p), -1 (sp), -2, -3, -4 (pure d, f, g) and 2, 3 (Cartesian d, f). Cartesian g (type 4) is
//!   refused: the description gives no order of its functions. Occupations are those of the
//!   electrons: 2 and 1 for a restricted (open) shell, 1 for each set of an unrestricted one. The
//!   `Nuclear charges` differ from the atomic numbers where effective core potentials are used:
//!   they are the electrons of the neutral atoms in the orbitals.
//!
//! Spherical functions are put in the order `m = -l..l` of [`crate::gaussian`] (p: y, z, x); both
//! formats store d as `d0, d+1, d-1, d+2, d-2` and p as `x, y, z` ([`FILE_ORDER`]). Cartesian
//! functions (Molden without `[5D]`, `[5D7F]`, `[5D10F]`, `[7F]` or `[9G]` for that angular
//! momentum; fchk types 2 and 3) come in the orders of the two descriptions, d as `xx, yy, zz, xy,
//! xz, yz`, f as `xxx, yyy, zzz, xyy, xxy, xxz, xzz, yzz, yyz, xyz`, g (Molden) as `xxxx, yyyy,
//! zzzz, xxxy, xxxz, yyyx, yyyz, zzzx, zzzy, xxyy, xxzz, yyzz, xxyz, yyxz, zzxy`
//! ([`cartesian_file_order`]), and go into the order of [`crate::gaussian::cartesians`]. Neither
//! description states the normalization of a Cartesian function: every function is taken as
//! normalized on its own (the convention of PySCF's Molden files, which the tests check against
//! PySCF; that of fchk files was not checked against a file of Gaussian).
//!
//! MultiOptPy: no counterpart (new in mopt-rs).
//!
//! This file is part of mopt-rs.
//! Copyright (C) 2023-2026 ss0832
//! SPDX-License-Identifier: GPL-3.0-or-later

use crate::electronic;
use crate::elements::BOHR_TO_ANGSTROM;
use crate::error::{DescriptorError, Result};
use crate::field::DensityTerms;
use crate::gaussian::{cartesians, function_count, integrals, Operator, Shell};
use crate::matrix::Matrix;

/// For every angular momentum (s to g), the component of the order `m = -l..l` that stands at
/// each place of the order of Molden and fchk files.
pub const FILE_ORDER: [&[usize]; 5] = [
    &[0],
    &[2, 0, 1],
    &[2, 3, 1, 4, 0],
    &[3, 4, 2, 5, 1, 6, 0],
    &[4, 5, 3, 6, 2, 7, 1, 8, 0],
];

const LETTERS: [&str; 5] = ["s", "p", "d", "f", "g"];

/// The kind of file a wavefunction was read from: it sets the order of the Cartesian functions.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Format {
    /// A Molden file (also the default, the order of the files of mopt-rs).
    #[default]
    Molden,
    /// A formatted checkpoint file of Gaussian.
    Fchk,
    /// An AIM file (`.wfn` or `.wfx`): every primitive a function, in the order of
    /// [`crate::gaussian::cartesians`].
    Aim,
}

/// For the Cartesian functions of angular momentum `l`, the powers `(x, y, z)` at every place
/// of the order of a file of `format` (module documentation), or why there is none.
pub fn cartesian_file_order(format: Format, l: usize) -> Result<Vec<[usize; 3]>> {
    let of = |names: &[&str]| -> Vec<[usize; 3]> {
        names
            .iter()
            .map(|n| {
                let mut p = [0usize; 3];
                for c in n.chars() {
                    match c {
                        'x' => p[0] += 1,
                        'y' => p[1] += 1,
                        _ => p[2] += 1,
                    }
                }
                p
            })
            .collect()
    };
    match (format, l) {
        (Format::Aim, l) => Ok(cartesians(l)),
        (_, 0) => Ok(vec![[0, 0, 0]]),
        (_, 1) => Ok(of(&["x", "y", "z"])),
        (_, 2) => Ok(of(&["xx", "yy", "zz", "xy", "xz", "yz"])),
        (_, 3) => Ok(of(&[
            "xxx", "yyy", "zzz", "xyy", "xxy", "xxz", "xzz", "yzz", "yyz", "xyz",
        ])),
        (Format::Molden, 4) => Ok(of(&[
            "xxxx", "yyyy", "zzzz", "xxxy", "xxxz", "yyyx", "yyyz", "zzzx", "zzzy", "xxyy", "xxzz",
            "yyzz", "xxyz", "yyxz", "zzxy",
        ])),
        (Format::Fchk, 4) => Err(DescriptorError::new(
            "fchk: Cartesian g functions (shell type 4): the description of the format gives no \
             order of them",
        )),
        (_, l) => Err(DescriptorError::new(format!(
            "Cartesian functions of angular momentum {l} are not read from this kind of file"
        ))),
    }
}

/// A shell of an atom.
#[derive(Debug, Clone, PartialEq)]
pub struct BasisShell {
    /// The atom (from 0).
    pub atom: usize,
    /// The angular momentum.
    pub l: usize,
    /// Exponents (Bohr^-2).
    pub exponents: Vec<f64>,
    /// Coefficients of the normalized primitives.
    pub coefficients: Vec<f64>,
    /// Cartesian functions (in the order of [`crate::gaussian::cartesians`]) instead of
    /// spherical ones.
    pub cartesian: bool,
}

impl BasisShell {
    /// The number of its functions.
    pub fn len(&self) -> usize {
        function_count(self.l, self.cartesian)
    }

    /// Whether it has no functions (never).
    pub fn is_empty(&self) -> bool {
        false
    }
}

/// A set of orbitals.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct OrbitalSet {
    /// Energies (Hartree).
    pub energies: Vec<f64>,
    /// Occupations.
    pub occupations: Vec<f64>,
    /// Symmetry labels (may be empty strings).
    pub symmetries: Vec<String>,
    /// The coefficients of every orbital on the functions (order `m = -l..l`).
    pub coefficients: Vec<Vec<f64>>,
}

impl OrbitalSet {
    fn push(&mut self, energy: f64, occupation: f64, symmetry: String, c: Vec<f64>) {
        self.energies.push(energy);
        self.occupations.push(occupation);
        self.symmetries.push(symmetry);
        self.coefficients.push(c);
    }

    /// The number of orbitals.
    pub fn len(&self) -> usize {
        self.energies.len()
    }

    /// Whether there are no orbitals.
    pub fn is_empty(&self) -> bool {
        self.energies.is_empty()
    }
}

/// Normal modes.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct Modes {
    /// Wavenumbers (cm^-1, imaginary ones negative).
    pub wavenumbers: Vec<f64>,
    /// Cartesian displacements of every mode (`3N`).
    pub displacements: Vec<Vec<f64>>,
    /// IR intensities of the modes, where the file gives them (the unit of the file).
    pub ir_intensities: Option<Vec<f64>>,
    /// Raman activities or intensities of the modes, where the file gives them.
    pub raman_activities: Option<Vec<f64>>,
}

/// The two-component spinors of a generalized reference (coefficients in the order of
/// [`crate::gaussian`]).
#[derive(Debug, Clone, PartialEq, Default)]
pub struct Spinors {
    /// Energies (Hartree).
    pub energies: Vec<f64>,
    /// Occupations.
    pub occupations: Vec<f64>,
    /// Real parts of the alpha components.
    pub alpha_re: Vec<Vec<f64>>,
    /// Imaginary parts of the alpha components.
    pub alpha_im: Vec<Vec<f64>>,
    /// Real parts of the beta components.
    pub beta_re: Vec<Vec<f64>>,
    /// Imaginary parts of the beta components.
    pub beta_im: Vec<Vec<f64>>,
}

/// One structure with its basis and orbitals.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct Wavefunction {
    /// The title (Molden) or first line (fchk).
    pub title: String,
    /// Atomic numbers.
    pub atomic_numbers: Vec<u8>,
    /// Positions (Bohr).
    pub coords_bohr: Vec<[f64; 3]>,
    /// The shells, atom by atom.
    pub shells: Vec<BasisShell>,
    /// The orbitals (alpha, or all of a closed shell).
    pub alpha: OrbitalSet,
    /// The beta orbitals of an open shell.
    pub beta: Option<OrbitalSet>,
    /// Normal modes.
    pub modes: Option<Modes>,
    /// Charges the file gives, with their name.
    pub charges: Option<(String, Vec<f64>)>,
    /// The dipole the file gives (e Bohr).
    pub dipole: Option<[f64; 3]>,
    /// The structure hash of a Molden file of mopt-rs (`structure hash:` in the title).
    pub structure_hash: Option<String>,
    /// Further geometries of the same atoms (`[GEOMETRIES]`, Bohr).
    pub geometries: Vec<Vec<[f64; 3]>>,
    /// The kind of file.
    pub format: Format,
    /// The nuclear charges where the file gives them (fchk `Nuclear charges`, the charges of a
    /// wfn file, `Nuclear Charges` of a wfx file): the atomic numbers less the electrons of
    /// effective core potentials, the electrons of the neutral atoms in the orbitals.
    pub nuclear_charges: Option<Vec<f64>>,
    /// The total energy the file gives (Hartree).
    pub energy: Option<f64>,
    /// The charge the file gives.
    pub charge: Option<f64>,
    /// The multiplicity the file gives.
    pub multiplicity: Option<f64>,
    /// The file does not say the spin of its orbitals (a wfn file with single or fractional
    /// occupations): all are in [`Self::alpha`], the density is right, but no Mayer bond orders
    /// are given.
    pub spins_unknown: bool,
}

/// What the orbitals give.
#[derive(Debug, Clone, PartialEq)]
pub struct Properties {
    /// The core charges (all electrons, or those outside the noble-gas cores).
    pub core_charges: Vec<f64>,
    /// Mulliken charges (e).
    pub mulliken: Vec<f64>,
    /// The dipole of the nuclei and the density about the centre of the core charges (e Bohr).
    pub dipole: [f64; 3],
    /// Mayer bond orders (`n x n`; none for spinors).
    pub mayer: Option<Matrix>,
    /// The norms of the blocks of the density matrix between atoms (`n x n`).
    pub density_blocks: Matrix,
}

impl Wavefunction {
    /// The number of basis functions.
    pub fn n_ao(&self) -> usize {
        self.shells.iter().map(BasisShell::len).sum()
    }

    /// Whether some shell of d or higher functions holds Cartesian functions.
    pub fn has_cartesian(&self) -> bool {
        self.shells.iter().any(|s| s.cartesian && s.l > 1)
    }

    /// The shells with their centres for [`crate::gaussian`] and [`crate::field`].
    pub fn gaussian_shells(&self) -> Vec<Shell> {
        self.shells
            .iter()
            .map(|s| Shell {
                center: self.coords_bohr.get(s.atom).copied().unwrap_or([0.0; 3]),
                l: s.l,
                exponents: s.exponents.clone(),
                coefficients: s.coefficients.clone(),
                cartesian: s.cartesian,
            })
            .collect()
    }

    /// The atom of every basis function.
    pub fn atom_of_ao(&self) -> Vec<usize> {
        self.shells
            .iter()
            .flat_map(|s| core::iter::repeat_n(s.atom, s.len()))
            .collect()
    }

    /// Coefficients in the order of the file (Molden, fchk) put in the order of this module.
    pub fn from_file_order(&self, file: &[f64]) -> Result<Vec<f64>> {
        if self.shells.iter().any(|s| s.cartesian) {
            return self.cartesian_from_file_order(file);
        }
        let n = self.n_ao();
        if file.len() != n {
            return Err(DescriptorError::new(format!(
                "{} coefficients for {n} functions",
                file.len()
            )));
        }
        let mut out = vec![0.0; n];
        let mut at = 0;
        for s in &self.shells {
            let order = FILE_ORDER
                .get(s.l)
                .ok_or_else(|| DescriptorError::new("spherical functions beyond g"))?;
            for (place, &m) in order.iter().enumerate() {
                out[at + m] = file[at + place];
            }
            at += 2 * s.l + 1;
        }
        Ok(out)
    }

    /// [`Self::from_file_order`] for a basis with Cartesian shells.
    fn cartesian_from_file_order(&self, file: &[f64]) -> Result<Vec<f64>> {
        let n = self.n_ao();
        if file.len() != n {
            return Err(DescriptorError::new(format!(
                "{} coefficients for {n} functions",
                file.len()
            )));
        }
        let mut out = vec![0.0; n];
        let mut at = 0;
        for s in &self.shells {
            if s.cartesian {
                let mine = cartesians(s.l);
                for (place, p) in cartesian_file_order(self.format, s.l)?.iter().enumerate() {
                    let m = mine
                        .iter()
                        .position(|q| q == p)
                        .ok_or_else(|| DescriptorError::new("a Cartesian function not found"))?;
                    out[at + m] = file[at + place];
                }
            } else {
                let order = FILE_ORDER
                    .get(s.l)
                    .ok_or_else(|| DescriptorError::new("spherical functions beyond g"))?;
                for (place, &m) in order.iter().enumerate() {
                    out[at + m] = file[at + place];
                }
            }
            at += s.len();
        }
        Ok(out)
    }

    /// The density as squares of orbitals (spinors when given).
    pub fn density_terms(&self, spinors: Option<&Spinors>) -> DensityTerms {
        let mut t = DensityTerms::default();
        if let Some(s) = spinors {
            for (k, &w) in s.occupations.iter().enumerate() {
                for part in [&s.alpha_re, &s.alpha_im, &s.beta_re, &s.beta_im] {
                    if let Some(v) = part.get(k) {
                        t.push(w, v.clone());
                    }
                }
            }
            return t;
        }
        for set in core::iter::once(&self.alpha).chain(self.beta.as_ref()) {
            for (w, c) in set.occupations.iter().zip(&set.coefficients) {
                t.push(*w, c.clone());
            }
        }
        t
    }

    /// The number of electrons of the orbitals.
    pub fn electrons(&self, spinors: Option<&Spinors>) -> f64 {
        match spinors {
            Some(s) => s.occupations.iter().sum(),
            None => {
                self.alpha.occupations.iter().sum::<f64>()
                    + self
                        .beta
                        .as_ref()
                        .map_or(0.0, |b| b.occupations.iter().sum())
            }
        }
    }

    /// The core charges of the atoms: the nuclear charges of the file where it gives them;
    /// otherwise all electrons, or those outside the noble-gas cores (a valence basis),
    /// whichever leaves a whole charge of at most 8 (all electrons first).
    pub fn core_charges(&self, electrons: f64) -> Vec<f64> {
        if let Some(q) = &self.nuclear_charges {
            if q.len() == self.atomic_numbers.len() {
                return q.clone();
            }
        }
        let all: Vec<f64> = self.atomic_numbers.iter().map(|&z| f64::from(z)).collect();
        let valence: Vec<f64> = self
            .atomic_numbers
            .iter()
            .map(|&z| {
                let core = [86u8, 54, 36, 18, 10, 2]
                    .into_iter()
                    .find(|&c| c < z)
                    .unwrap_or(0);
                f64::from(z - core)
            })
            .collect();
        let fits = |v: &[f64]| {
            let q = v.iter().sum::<f64>() - electrons;
            (q - q.round()).abs() < 1e-6 && q.abs() <= 8.0
        };
        if fits(&all) || !fits(&valence) {
            all
        } else {
            valence
        }
    }

    /// Mulliken charges, Mayer bond orders, the dipole and the blocks of the density matrix.
    pub fn properties(&self, spinors: Option<&Spinors>) -> Result<Properties> {
        let n = self.n_ao();
        if n == 0 {
            return Err(DescriptorError::new("the file has no basis"));
        }
        let shells = self.gaussian_shells();
        let s = integrals(&shells, &Operator::Overlap)?
            .into_iter()
            .next()
            .ok_or_else(|| DescriptorError::new("no overlap"))?;
        let terms = self.density_terms(spinors);
        let p = density_matrix(&terms, n);
        let atoms = self.atomic_numbers.len();
        let atom_of = self.atom_of_ao();
        let electrons = self.electrons(spinors);
        let core = self.core_charges(electrons);
        let populations = electronic::mulliken_populations(&s, &p, &atom_of, atoms)?;
        let mulliken = core.iter().zip(&populations).map(|(z, n)| z - n).collect();
        let origin = electronic::charge_centre(&core, &self.coords_bohr);
        let d = integrals(&shells, &Operator::Dipole(origin))?;
        let ints: [Matrix; 3] = [d[0].clone(), d[1].clone(), d[2].clone()];
        let dipole = electronic::dipole(&p, &ints, &core, &self.coords_bohr, origin)?;
        let mayer = if spinors.is_some() || self.spins_unknown {
            None
        } else {
            let spins = match &self.beta {
                Some(b) => vec![
                    density_matrix(&set_terms(&self.alpha), n),
                    density_matrix(&set_terms(b), n),
                ],
                None => vec![p.scaled(0.5), p.scaled(0.5)],
            };
            Some(electronic::mayer_bond_orders(&s, &spins, &atom_of, atoms)?)
        };
        let mut blocks = Matrix::zeros(atoms, atoms);
        for (mu, &a) in atom_of.iter().enumerate() {
            for (nu, &b) in atom_of.iter().enumerate() {
                let v = blocks.get(a, b) + p.get(mu, nu) * p.get(mu, nu);
                blocks.set(a, b, v);
            }
        }
        for v in blocks.data.iter_mut() {
            *v = v.sqrt();
        }
        Ok(Properties {
            core_charges: core,
            mulliken,
            dipole,
            mayer,
            density_blocks: blocks,
        })
    }
}

/// The orbitals of a set of frames followed from frame to frame (a Walsh diagram of a scan):
/// for every orbital of the first frame, its counterpart in every frame. Neighbouring frames
/// are matched by the overlaps of their orbitals over the two bases (each structure its own
/// basis and positions), `|c0^T S01 c1| / sqrt(c0^T S00 c0 c1^T S11 c1)`, the pairs taken in the
/// order of that cosine, largest first (a greedy pairing). `beta` follows the beta orbitals.
/// Returns the tracks and the smallest cosine of every step.
pub fn track_orbitals(frames: &[Wavefunction], beta: bool) -> Result<(Vec<Vec<usize>>, Vec<f64>)> {
    let set = |w: &Wavefunction| -> Result<OrbitalSet> {
        if beta {
            w.beta
                .clone()
                .ok_or_else(|| DescriptorError::new("a frame has no beta orbitals"))
        } else {
            Ok(w.alpha.clone())
        }
    };
    let first = frames
        .first()
        .ok_or_else(|| DescriptorError::new("no frames"))?;
    let mut tracks: Vec<Vec<usize>> = (0..set(first)?.len()).map(|k| vec![k]).collect();
    let mut worst = Vec::new();
    for pair in frames.windows(2) {
        let (a, b) = (&pair[0], &pair[1]);
        let (sa, sb) = (set(a)?, set(b)?);
        let (na, nb) = (a.n_ao(), b.n_ao());
        let mut shells = a.gaussian_shells();
        shells.extend(b.gaussian_shells());
        let s = integrals(&shells, &Operator::Overlap)?
            .into_iter()
            .next()
            .ok_or_else(|| DescriptorError::new("no overlap"))?;
        let quad = |c: &[f64], d: &[f64], ra: usize, rb: usize| -> f64 {
            let mut v = 0.0;
            for (i, ci) in c.iter().enumerate() {
                for (j, dj) in d.iter().enumerate() {
                    v += ci * s.get(ra + i, rb + j) * dj;
                }
            }
            v
        };
        let norm_a: Vec<f64> = sa.coefficients.iter().map(|c| quad(c, c, 0, 0)).collect();
        let norm_b: Vec<f64> = sb.coefficients.iter().map(|c| quad(c, c, na, na)).collect();
        let mut pairs = Vec::with_capacity(sa.len() * sb.len());
        for (i, ci) in sa.coefficients.iter().enumerate() {
            for (j, cj) in sb.coefficients.iter().enumerate() {
                let o = quad(ci, cj, 0, na).abs() / (norm_a[i] * norm_b[j]).sqrt().max(1e-300);
                pairs.push((o, i, j));
            }
        }
        let _ = nb;
        pairs.sort_by(|x, y| y.0.total_cmp(&x.0));
        let mut to = vec![usize::MAX; sa.len()];
        let mut taken = vec![false; sb.len()];
        let mut smallest = f64::INFINITY;
        for (o, i, j) in pairs {
            if to[i] == usize::MAX && !taken[j] {
                to[i] = j;
                taken[j] = true;
                smallest = smallest.min(o);
            }
        }
        worst.push(smallest);
        for t in &mut tracks {
            let last = t.last().copied().unwrap_or(usize::MAX);
            t.push(to.get(last).copied().unwrap_or(usize::MAX));
        }
    }
    Ok((tracks, worst))
}

fn set_terms(set: &OrbitalSet) -> DensityTerms {
    let mut t = DensityTerms::default();
    for (w, c) in set.occupations.iter().zip(&set.coefficients) {
        t.push(*w, c.clone());
    }
    t
}

/// `sum_t w_t v_t v_t^T`.
pub fn density_matrix(terms: &DensityTerms, n: usize) -> Matrix {
    let mut p = Matrix::zeros(n, n);
    for (w, v) in terms.weights.iter().zip(&terms.vectors) {
        let m = n.min(v.len());
        for (i, vi) in v.iter().take(m).enumerate() {
            let a = w * vi;
            if a == 0.0 {
                continue;
            }
            for (j, vj) in v.iter().take(m).enumerate() {
                p.data[i * n + j] += a * vj;
            }
        }
    }
    p
}

/// The first `n` bytes of `text` at most, cut at a character boundary.
pub(crate) fn head(text: &str, n: usize) -> &str {
    let mut k = n.min(text.len());
    while !text.is_char_boundary(k) {
        k -= 1;
    }
    &text[..k]
}

pub(crate) fn number(token: &str) -> Result<f64> {
    token
        .trim()
        .replace(['D', 'd'], "E")
        .parse::<f64>()
        .map_err(|_| DescriptorError::new(format!("'{token}' is not a number")))
}

pub(crate) fn atomic_number(symbol: &str) -> Option<u8> {
    let s: String = symbol.chars().filter(|c| c.is_ascii_alphabetic()).collect();
    (1..=118u8).find(|&z| crate::elements::symbol(z).eq_ignore_ascii_case(&s))
}

/// Whether `text` looks like an fchk file (its second line has the method and basis, the
/// third the key `Number of atoms`).
pub fn is_fchk(text: &str) -> bool {
    text.lines()
        .take(6)
        .any(|l| l.starts_with("Number of atoms") && l.contains(" I "))
}

/// Read a Molden, fchk, wfn or wfx text: the frames of the file.
pub fn read(text: &str) -> Result<Vec<Wavefunction>> {
    if is_fchk(text) {
        Ok(vec![read_fchk(text)?])
    } else if crate::aim::is_wfx(text) {
        Ok(vec![crate::aim::read_wfx(text)?])
    } else if crate::aim::is_wfn(text) {
        Ok(vec![crate::aim::read_wfn(text)?])
    } else {
        read_molden(text)
    }
}

/// Read a Molden text: one wavefunction per `[Molden Format]` block.
pub fn read_molden(text: &str) -> Result<Vec<Wavefunction>> {
    let mut blocks: Vec<Vec<&str>> = vec![Vec::new()];
    for line in text.lines() {
        if line.trim().eq_ignore_ascii_case("[molden format]") {
            if blocks
                .last()
                .is_some_and(|b| b.iter().any(|l| !l.trim().is_empty()))
            {
                blocks.push(Vec::new());
            }
            continue;
        }
        if let Some(b) = blocks.last_mut() {
            b.push(line);
        }
    }
    let mut out = Vec::new();
    for (k, b) in blocks.iter().enumerate() {
        if b.iter().all(|l| l.trim().is_empty()) {
            continue;
        }
        out.push(
            molden_block(b)
                .map_err(|e| DescriptorError::new(format!("Molden frame {}: {}", k + 1, e.0)))?,
        );
    }
    if out.is_empty() {
        return Err(DescriptorError::new("the Molden file has no structure"));
    }
    Ok(out)
}

fn molden_block(lines: &[&str]) -> Result<Wavefunction> {
    // Sections: (name in lower case, the rest of the header line, lines).
    let mut sections: Vec<(String, String, Vec<&str>)> = Vec::new();
    for line in lines {
        let t = line.trim();
        if let Some(rest) = t.strip_prefix('[') {
            if let Some(end) = rest.find(']') {
                sections.push((
                    rest[..end].trim().to_ascii_lowercase(),
                    rest[end + 1..].trim().to_string(),
                    Vec::new(),
                ));
                continue;
            }
        }
        if let Some(last) = sections.last_mut() {
            last.2.push(line);
        }
    }
    let find = |name: &str| sections.iter().find(|s| s.0 == name);
    let mut wf = Wavefunction {
        title: find("title")
            .map(|s| s.2.join("\n").trim().to_string())
            .unwrap_or_default(),
        ..Wavefunction::default()
    };
    wf.structure_hash = wf.title.lines().find_map(|l| {
        let at = l.find("structure hash:")?;
        l[at + "structure hash:".len()..]
            .split_whitespace()
            .next()
            .map(|h| h.trim_end_matches([';', ',', '.']).to_string())
    });
    let (z, x, charges) = match (find("atoms"), find("fr-coord")) {
        (Some((_, unit, l)), _) => molden_atoms(unit, l)?,
        (None, Some((_, _, l))) => molden_atoms("au", l)?,
        _ => match find("geometries") {
            Some((_, _, l)) => {
                let frames = xyz_frames(l)?;
                let first = frames
                    .first()
                    .ok_or_else(|| DescriptorError::new("[GEOMETRIES] without a structure"))?;
                (first.0.clone(), first.1.clone(), None)
            }
            None => return Err(DescriptorError::new("no [Atoms] section")),
        },
    };
    wf.atomic_numbers = z;
    wf.coords_bohr = x;
    wf.nuclear_charges = charges;
    if let Some((_, _, l)) = find("geometries") {
        for (zz, xx) in xyz_frames(l)? {
            if zz == wf.atomic_numbers {
                wf.geometries.push(xx);
            }
        }
    }
    let has = |names: &[&str]| sections.iter().any(|s| names.contains(&s.0.as_str()));
    let spherical_d = has(&["5d", "5d7f", "5d10f"]);
    let spherical_f = has(&["5d", "5d7f", "7f"]);
    let spherical_g = has(&["9g"]);
    if let Some((_, _, l)) = find("gto") {
        wf.shells = molden_basis(l, wf.atomic_numbers.len())?;
        for s in &mut wf.shells {
            s.cartesian = match s.l {
                2 => !spherical_d,
                3 => !spherical_f,
                4 => !spherical_g,
                _ => false,
            };
        }
    }
    if let Some((_, _, l)) = find("mo") {
        if wf.shells.is_empty() {
            return Err(DescriptorError::new(
                "orbitals ([MO]) without a basis ([GTO])",
            ));
        }
        molden_orbitals(l, &mut wf)?;
    }
    if let (Some((_, _, f)), Some((_, _, d))) = (find("freq"), find("fr-norm-coord")) {
        let mut modes = molden_modes(f, d, wf.atomic_numbers.len())?;
        if let Some((_, _, l)) = find("int") {
            let rows: Vec<Vec<f64>> = l
                .iter()
                .filter(|t| !t.trim().is_empty())
                .map(|t| {
                    t.split_whitespace()
                        .map(number)
                        .collect::<Result<Vec<f64>>>()
                })
                .collect::<Result<_>>()?;
            if rows.len() != modes.wavenumbers.len() || rows.iter().any(Vec::is_empty) {
                return Err(DescriptorError::new(format!(
                    "[INT] has {} lines for {} modes",
                    rows.len(),
                    modes.wavenumbers.len()
                )));
            }
            modes.ir_intensities = Some(rows.iter().map(|r| r[0]).collect());
            if rows.iter().all(|r| r.len() >= 2) {
                modes.raman_activities = Some(rows.iter().map(|r| r[1]).collect());
            }
        }
        wf.modes = Some(modes);
    }
    Ok(wf)
}

/// The electrons of the cores of the usual effective core potentials.
const ECP_CORES: [u8; 11] = [2, 10, 18, 28, 36, 46, 54, 60, 68, 78, 92];

/// The atoms of `[Atoms]`, and the nuclear charges where the file gives them: a file whose
/// column of atomic numbers holds a number smaller than that of the element of the first column
/// by the core of an effective core potential (PySCF writes the charge of the nucleus less the
/// core there) gives that number as the nuclear charge of the atom, and the element of the first
/// column.
fn molden_atoms(unit: &str, lines: &[&str]) -> Result<(Vec<u8>, Vec<[f64; 3]>, Option<Vec<f64>>)> {
    let unit = unit
        .trim()
        .trim_start_matches('(')
        .trim_end_matches(')')
        .to_ascii_lowercase();
    let scale = if unit.starts_with("ang") {
        1.0 / BOHR_TO_ANGSTROM
    } else {
        1.0
    };
    let mut z = Vec::new();
    let mut x = Vec::new();
    let mut charges = Vec::new();
    let mut effective = false;
    for line in lines {
        let f: Vec<&str> = line.split_whitespace().collect();
        if f.is_empty() {
            continue;
        }
        let (e, xyz) = match f.len() {
            6.. => {
                let column = f[2].parse::<u8>().ok().filter(|&v| (1..=118).contains(&v));
                let named = atomic_number(f[0]);
                match (column, named) {
                    (Some(c), Some(n)) if c < n && ECP_CORES.contains(&(n - c)) => {
                        effective = true;
                        charges.push(f64::from(c));
                        (Some(n), &f[3..6])
                    }
                    (c, n) => {
                        let e = c.or(n);
                        charges.push(e.map_or(0.0, f64::from));
                        (e, &f[3..6])
                    }
                }
            }
            4 => {
                let e = atomic_number(f[0]);
                charges.push(e.map_or(0.0, f64::from));
                (e, &f[1..4])
            }
            _ => return Err(DescriptorError::new(format!("'{line}' is not an atom"))),
        };
        z.push(e.ok_or_else(|| DescriptorError::new(format!("no element in '{line}'")))?);
        x.push([
            number(xyz[0])? * scale,
            number(xyz[1])? * scale,
            number(xyz[2])? * scale,
        ]);
    }
    if z.is_empty() {
        return Err(DescriptorError::new("no atoms"));
    }
    Ok((z, x, effective.then_some(charges)))
}

/// The frames of XYZ text (Angstrom) as atomic numbers and Bohr.
fn xyz_frames(lines: &[&str]) -> Result<Vec<(Vec<u8>, Vec<[f64; 3]>)>> {
    let mut out = Vec::new();
    let mut k = 0;
    while k < lines.len() {
        let t = lines[k].trim();
        if t.is_empty() {
            k += 1;
            continue;
        }
        let n: usize = t
            .parse()
            .map_err(|_| DescriptorError::new(format!("'{t}' is not a number of atoms")))?;
        let mut z = Vec::with_capacity(n);
        let mut x = Vec::with_capacity(n);
        for a in 0..n {
            let line = lines
                .get(k + 2 + a)
                .ok_or_else(|| DescriptorError::new("a geometry is cut short"))?;
            let f: Vec<&str> = line.split_whitespace().collect();
            if f.len() < 4 {
                return Err(DescriptorError::new(format!("'{line}' is not an atom")));
            }
            z.push(
                atomic_number(f[0])
                    .ok_or_else(|| DescriptorError::new(format!("no element in '{line}'")))?,
            );
            x.push([
                number(f[1])? / BOHR_TO_ANGSTROM,
                number(f[2])? / BOHR_TO_ANGSTROM,
                number(f[3])? / BOHR_TO_ANGSTROM,
            ]);
        }
        out.push((z, x));
        k += n + 2;
    }
    Ok(out)
}

fn molden_basis(lines: &[&str], atoms: usize) -> Result<Vec<BasisShell>> {
    let mut shells = Vec::new();
    let mut atom: Option<usize> = None;
    let mut k = 0;
    while k < lines.len() {
        let f: Vec<&str> = lines[k].split_whitespace().collect();
        k += 1;
        if f.is_empty() {
            continue;
        }
        let letter = f[0].to_ascii_lowercase();
        let ls: Vec<usize> = if letter == "sp" {
            vec![0, 1]
        } else if let Some(l) = LETTERS.iter().position(|s| *s == letter) {
            vec![l]
        } else if let Ok(index) = f[0].parse::<usize>() {
            if index == 0 || index > atoms {
                return Err(DescriptorError::new(format!(
                    "the basis of atom {index} of {atoms}"
                )));
            }
            atom = Some(index - 1);
            continue;
        } else {
            return Err(DescriptorError::new(format!(
                "the shell '{}' (s, p, sp, d, f and g are read)",
                f[0]
            )));
        };
        let a = atom.ok_or_else(|| DescriptorError::new("a shell before its atom"))?;
        let count: usize = f
            .get(1)
            .and_then(|v| v.parse().ok())
            .ok_or_else(|| DescriptorError::new("a shell without its size"))?;
        let mut exps = Vec::with_capacity(count);
        let mut coefs = vec![Vec::with_capacity(count); ls.len()];
        for _ in 0..count {
            let p: Vec<&str> = lines
                .get(k)
                .ok_or_else(|| DescriptorError::new("a shell is cut short"))?
                .split_whitespace()
                .collect();
            k += 1;
            if p.len() < 1 + ls.len() {
                return Err(DescriptorError::new("a primitive without its coefficients"));
            }
            exps.push(number(p[0])?);
            for (c, list) in coefs.iter_mut().enumerate() {
                list.push(number(p[1 + c])?);
            }
        }
        for (l, c) in ls.into_iter().zip(coefs) {
            shells.push(BasisShell {
                atom: a,
                l,
                exponents: exps.clone(),
                coefficients: c,
                cartesian: false,
            });
        }
    }
    // Atom by atom, the order of the file within an atom.
    shells.sort_by_key(|s| s.atom);
    Ok(shells)
}

fn molden_orbitals(lines: &[&str], wf: &mut Wavefunction) -> Result<()> {
    let n = wf.n_ao();
    struct Pending {
        sym: String,
        energy: f64,
        beta: bool,
        occ: f64,
        file: Vec<f64>,
    }
    let mut done: Vec<Pending> = Vec::new();
    let mut current: Option<Pending> = None;
    let mut in_coefficients = false;
    for line in lines {
        let t = line.trim();
        if t.is_empty() {
            continue;
        }
        if let Some((key, value)) = t.split_once('=') {
            if in_coefficients {
                if let Some(c) = current.take() {
                    done.push(c);
                }
                in_coefficients = false;
            }
            let o = current.get_or_insert_with(|| Pending {
                sym: String::new(),
                energy: 0.0,
                beta: false,
                occ: 0.0,
                file: vec![0.0; n],
            });
            let value = value.trim();
            match key.trim().to_ascii_lowercase().as_str() {
                "sym" => o.sym = value.to_string(),
                "ene" => o.energy = number(value)?,
                "spin" => o.beta = value.to_ascii_lowercase().starts_with('b'),
                "occup" => o.occ = number(value)?,
                _ => {}
            }
            continue;
        }
        let f: Vec<&str> = t.split_whitespace().collect();
        let o = current
            .as_mut()
            .ok_or_else(|| DescriptorError::new("coefficients before Ene= or Occup="))?;
        in_coefficients = true;
        let index: usize = f
            .first()
            .and_then(|v| v.parse().ok())
            .filter(|i: &usize| (1..=n).contains(i))
            .ok_or_else(|| DescriptorError::new(format!("'{t}' is not a coefficient of {n}")))?;
        o.file[index - 1] = number(
            f.get(1)
                .ok_or_else(|| DescriptorError::new("a coefficient without value"))?,
        )?;
    }
    if let Some(c) = current {
        done.push(c);
    }
    let mut beta = OrbitalSet::default();
    for o in done {
        let c = wf.from_file_order(&o.file)?;
        if o.beta {
            beta.push(o.energy, o.occ, o.sym, c);
        } else {
            wf.alpha.push(o.energy, o.occ, o.sym, c);
        }
    }
    if !beta.is_empty() {
        wf.beta = Some(beta);
    }
    Ok(())
}

fn molden_modes(freq: &[&str], disp: &[&str], atoms: usize) -> Result<Modes> {
    let wavenumbers: Vec<f64> = freq
        .iter()
        .filter(|l| !l.trim().is_empty())
        .map(|l| number(l.split_whitespace().next().unwrap_or("")))
        .collect::<Result<_>>()?;
    let mut displacements: Vec<Vec<f64>> = Vec::new();
    for line in disp {
        let f: Vec<&str> = line.split_whitespace().collect();
        if f.is_empty() {
            continue;
        }
        if f[0].eq_ignore_ascii_case("vibration") {
            displacements.push(Vec::with_capacity(3 * atoms));
            continue;
        }
        let d = displacements
            .last_mut()
            .ok_or_else(|| DescriptorError::new("a displacement before its vibration"))?;
        for v in f.iter().take(3) {
            d.push(number(v)?);
        }
    }
    if displacements.len() != wavenumbers.len()
        || displacements.iter().any(|d| d.len() != 3 * atoms)
    {
        return Err(DescriptorError::new(format!(
            "{} wavenumbers and {} vibrations of {atoms} atoms",
            wavenumbers.len(),
            displacements.len()
        )));
    }
    Ok(Modes {
        wavenumbers,
        displacements,
        ..Modes::default()
    })
}

/// The entries of an fchk file: name, integer or real values. A header line is the name, the
/// type (`I`, `R`, `C`, `L`, `H`) and either the value or `N=` and the number of values on the
/// lines below.
fn fchk_entries(text: &str) -> Result<Vec<(String, Vec<f64>)>> {
    let lines: Vec<&str> = text.lines().collect();
    let mut out = Vec::new();
    let mut k = 2.min(lines.len());
    let kinds = ["I", "R", "C", "L", "H"];
    while k < lines.len() {
        let t: Vec<&str> = lines[k].split_whitespace().collect();
        k += 1;
        if let Some(p) = t.iter().position(|w| *w == "N=") {
            if p < 2 || !kinds.contains(&t[p - 1]) {
                continue;
            }
            let name = t[..p - 1].join(" ");
            let kind = t[p - 1];
            let count: usize = t
                .get(p + 1)
                .and_then(|v| v.parse().ok())
                .ok_or_else(|| DescriptorError::new(format!("fchk: '{name}' has no count")))?;
            if kind != "I" && kind != "R" {
                // Text and logical arrays are skipped (5 and 72 to a line).
                k += count.div_ceil(if kind == "L" { 72 } else { 5 });
                continue;
            }
            let mut values = Vec::with_capacity(count);
            while values.len() < count && k < lines.len() {
                for w in lines[k].split_whitespace() {
                    values.push(number(w)?);
                }
                k += 1;
            }
            if values.len() != count {
                return Err(DescriptorError::new(format!(
                    "fchk: '{name}' has {} of its {count} values",
                    values.len()
                )));
            }
            out.push((name, values));
        } else if t.len() >= 3 && (t[t.len() - 2] == "I" || t[t.len() - 2] == "R") {
            if let Ok(v) = number(t[t.len() - 1]) {
                out.push((t[..t.len() - 2].join(" "), vec![v]));
            }
        }
    }
    Ok(out)
}

/// The orbitals of an fchk set: `energies`, the coefficients of every orbital one after the
/// other, the occupation of orbital `k`.
fn fchk_set(
    wf: &Wavefunction,
    energies: &[f64],
    coefficients: &[f64],
    occ: &dyn Fn(usize) -> f64,
) -> Result<OrbitalSet> {
    let n = wf.n_ao();
    if n == 0 || coefficients.len() != energies.len() * n {
        return Err(DescriptorError::new(format!(
            "fchk: {} coefficients for {} orbitals of {n} functions",
            coefficients.len(),
            energies.len()
        )));
    }
    let mut set = OrbitalSet::default();
    for (k, &e) in energies.iter().enumerate() {
        let c = wf.from_file_order(&coefficients[k * n..(k + 1) * n])?;
        set.push(e, occ(k), String::new(), c);
    }
    Ok(set)
}

/// Read an fchk text (module documentation).
pub fn read_fchk(text: &str) -> Result<Wavefunction> {
    let entries = fchk_entries(text)?;
    let get = |name: &str| entries.iter().find(|e| e.0 == name).map(|e| &e.1);
    let need =
        |name: &str| get(name).ok_or_else(|| DescriptorError::new(format!("fchk: no '{name}'")));
    let mut wf = Wavefunction {
        title: text.lines().next().unwrap_or("").trim().to_string(),
        format: Format::Fchk,
        ..Wavefunction::default()
    };
    wf.atomic_numbers = need("Atomic numbers")?
        .iter()
        .map(|&v| v.round() as u8)
        .collect();
    let x = need("Current cartesian coordinates")?;
    if x.len() != 3 * wf.atomic_numbers.len() {
        return Err(DescriptorError::new(
            "fchk: coordinates of another number of atoms",
        ));
    }
    wf.coords_bohr = x.chunks(3).map(|c| [c[0], c[1], c[2]]).collect();
    if let Some(types) = get("Shell types") {
        let prims = need("Number of primitives per shell")?;
        let map = need("Shell to atom map")?;
        let exps = need("Primitive exponents")?;
        let coefs = need("Contraction coefficients")?;
        let sp = get("P(S=P) Contraction coefficients");
        let mut at = 0;
        for (s, &t) in types.iter().enumerate() {
            let t = t.round() as i64;
            let np = prims.get(s).map_or(0, |v| v.round() as usize);
            let atom = map
                .get(s)
                .map_or(0, |v| v.round() as usize)
                .saturating_sub(1);
            let range = at..at + np;
            let e = exps
                .get(range.clone())
                .ok_or_else(|| DescriptorError::new("fchk: too few primitives"))?
                .to_vec();
            let c = coefs
                .get(range.clone())
                .ok_or_else(|| DescriptorError::new("fchk: too few coefficients"))?
                .to_vec();
            at += np;
            let ls: Vec<(usize, Vec<f64>, bool)> = match t {
                0 => vec![(0, c, false)],
                1 => vec![(1, c, false)],
                -1 => {
                    let p = sp
                        .and_then(|v| v.get(range.clone()))
                        .ok_or_else(|| DescriptorError::new("fchk: an sp shell without p"))?
                        .to_vec();
                    vec![(0, c, false), (1, p, false)]
                }
                -2 => vec![(2, c, false)],
                -3 => vec![(3, c, false)],
                -4 => vec![(4, c, false)],
                2 => vec![(2, c, true)],
                3 => vec![(3, c, true)],
                4 => {
                    cartesian_file_order(Format::Fchk, 4)?;
                    Vec::new()
                }
                other => {
                    return Err(DescriptorError::new(format!(
                        "fchk: shell type {other} (shells beyond g are not read)"
                    )))
                }
            };
            for (l, coefficients, cartesian) in ls {
                wf.shells.push(BasisShell {
                    atom,
                    l,
                    exponents: e.clone(),
                    coefficients,
                    cartesian,
                });
            }
        }
        wf.shells.sort_by_key(|s| s.atom);
        // The file order is per shell as written; sorting by atom keeps it (the map is
        // ascending in Gaussian's files).
    }
    let first = |name: &str| get(name).and_then(|v| v.first()).copied().unwrap_or(0.0);
    let n_alpha = first("Number of alpha electrons");
    let n_beta = first("Number of beta electrons");
    let beta_given = get("Beta MO coefficients").is_some();
    let alpha_occ = |k: usize| -> f64 {
        let k = k as f64;
        if beta_given {
            f64::from(u8::from(k < n_alpha))
        } else if k < n_beta {
            2.0
        } else {
            f64::from(u8::from(k < n_alpha))
        }
    };
    let beta_occ = |k: usize| -> f64 { f64::from(u8::from((k as f64) < n_beta)) };
    let alpha = match (get("Alpha Orbital Energies"), get("Alpha MO coefficients")) {
        (Some(e), Some(c)) => Some(fchk_set(&wf, e, c, &alpha_occ)?),
        _ => None,
    };
    let beta = match (get("Beta Orbital Energies"), get("Beta MO coefficients")) {
        (Some(e), Some(c)) => Some(fchk_set(&wf, e, c, &beta_occ)?),
        _ => None,
    };
    if let Some(a) = alpha {
        wf.alpha = a;
    }
    wf.beta = beta;
    if let Some(q) = get("Mulliken Charges") {
        if q.len() == wf.atomic_numbers.len() {
            wf.charges = Some(("Mulliken (from the file)".to_string(), q.clone()));
        }
    }
    if let Some(d) = get("Dipole Moment") {
        if d.len() == 3 {
            wf.dipole = Some([d[0], d[1], d[2]]);
        }
    }
    if let Some(q) = get("Nuclear charges") {
        if q.len() == wf.atomic_numbers.len() {
            wf.nuclear_charges = Some(q.clone());
        }
    }
    wf.energy = get("Total Energy").and_then(|v| v.first()).copied();
    wf.charge = get("Charge").and_then(|v| v.first()).copied();
    wf.multiplicity = get("Multiplicity").and_then(|v| v.first()).copied();
    if let (Some(dim), Some(e2), Some(m)) = (get("Vib-NDim"), get("Vib-E2"), get("Vib-Modes")) {
        let nd = dim.first().map_or(0, |v| v.round() as usize);
        let width = 3 * wf.atomic_numbers.len();
        if nd > 0 && e2.len() >= nd && m.len() == nd * width {
            wf.modes = Some(Modes {
                wavenumbers: e2[..nd].to_vec(),
                displacements: m.chunks(width).map(<[f64]>::to_vec).collect(),
                ..Modes::default()
            });
        }
    }
    Ok(wf)
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;

    /// Two hydrogens of different contractions, a d shell on the first, a closed shell.
    const MOLDEN: &str = "[Molden Format]
[Title]
test structure hash: 00ff00ff00ff00ff
[Atoms] Angs
H 1 1 0.0 0.0 0.0
H 2 1 0.0 0.0 0.74
[GTO]
1 0
s 2 1.00
 3.0 0.4
 0.5 0.7
d 1 1.00
 1.2 1.0

2 0
s 1 1.00
 0.8 1.0

[5D7F]
[MO]
Sym= A
Ene= -0.5
Spin= Alpha
Occup= 2.0
 1 0.6
 2 0.01
 3 0.02
 4 0.03
 5 0.04
 6 0.05
 7 0.5
[FREQ]
4400.0
[FR-COORD]
H 0.0 0.0 0.0
H 0.0 0.0 1.4
[FR-NORM-COORD]
vibration 1
 0.0 0.0 -0.7
 0.0 0.0 0.7
";

    #[test]
    fn molden_keeps_every_atom_its_basis_and_reorders_d() {
        let two = format!("{MOLDEN}{}", MOLDEN.replace("0.0 0.0 0.74", "0.0 0.0 0.80"));
        let frames = read(&two).unwrap();
        assert_eq!(frames.len(), 2);
        let wf = &frames[0];
        assert_eq!(wf.atomic_numbers, vec![1, 1]);
        assert!((wf.coords_bohr[1][2] - 0.74 / BOHR_TO_ANGSTROM).abs() < 1e-12);
        assert!((frames[1].coords_bohr[1][2] - 0.80 / BOHR_TO_ANGSTROM).abs() < 1e-12);
        assert_eq!(wf.shells.len(), 3);
        // The two hydrogens keep their own s shells.
        assert_ne!(wf.shells[0].exponents, wf.shells[2].exponents);
        assert_eq!(wf.shells[2].atom, 1);
        assert_eq!(wf.n_ao(), 7);
        assert_eq!(wf.atom_of_ao(), vec![0, 0, 0, 0, 0, 0, 1]);
        // d0 d+1 d-1 d+2 d-2 (file) -> d-2 d-1 d0 d+1 d+2.
        let c = &wf.alpha.coefficients[0];
        assert_eq!(c[1..6], [0.05, 0.03, 0.01, 0.02, 0.04]);
        assert_eq!(wf.alpha.occupations, vec![2.0]);
        assert!(wf.beta.is_none());
        assert_eq!(wf.structure_hash.as_deref(), Some("00ff00ff00ff00ff"));
        let m = wf.modes.as_ref().unwrap();
        assert_eq!(m.wavenumbers, vec![4400.0]);
        assert_eq!(m.displacements[0].len(), 6);
        // Properties (the orbital of the test is not normalized: the charges do not sum to 0).
        let p = wf.properties(None).unwrap();
        assert!(p.mulliken.iter().all(|q| q.is_finite()) && p.dipole.iter().all(|d| d.is_finite()));
        assert_eq!(p.core_charges, vec![1.0, 1.0]);
        assert!(p.mayer.as_ref().unwrap().get(0, 1) > 0.0);
        // Without [5D7F] the d shell is Cartesian (six functions, xx yy zz xy xz yz in the
        // file, xx xy xz yy yz zz here).
        let cart = &read(&MOLDEN.replace("[5D7F]", "")).unwrap()[0];
        assert_eq!(cart.n_ao(), 8);
        assert!(cart.shells[1].cartesian && cart.has_cartesian());
        let c = &cart.alpha.coefficients[0];
        // The file's functions 2-7 (0.01 .. 0.05, 0.5) are now the six d functions.
        assert_eq!(c[1..7], [0.01, 0.04, 0.05, 0.02, 0.5, 0.03]);
        assert_eq!(c[7], 0.0);
        assert!(cart.properties(None).is_ok());
        // [INT]: IR and Raman intensities of the modes.
        let with_int = read(&format!("{MOLDEN}[INT]\n 12.5 3.0\n")).unwrap();
        let m = with_int[0].modes.as_ref().unwrap();
        assert_eq!(m.ir_intensities, Some(vec![12.5]));
        assert_eq!(m.raman_activities, Some(vec![3.0]));
        assert!(read(&format!("{MOLDEN}[INT]\n 1.0\n 2.0\n")).is_err());
    }

    /// The Cartesian orders of the descriptions: Molden and fchk alike for d and f, g only for
    /// Molden.
    #[test]
    fn cartesian_orders_of_the_files() {
        let d = cartesian_file_order(Format::Molden, 2).unwrap();
        assert_eq!(
            d,
            vec![
                [2, 0, 0],
                [0, 2, 0],
                [0, 0, 2],
                [1, 1, 0],
                [1, 0, 1],
                [0, 1, 1]
            ]
        );
        assert_eq!(d, cartesian_file_order(Format::Fchk, 2).unwrap());
        let f = cartesian_file_order(Format::Fchk, 3).unwrap();
        assert_eq!((f[3], f[4], f[9]), ([1, 2, 0], [2, 1, 0], [1, 1, 1]));
        let g = cartesian_file_order(Format::Molden, 4).unwrap();
        assert_eq!((g[5], g[13], g[14]), ([1, 3, 0], [1, 2, 1], [1, 1, 2]));
        assert!(cartesian_file_order(Format::Fchk, 4).is_err());
        // Every order is a permutation of the powers.
        for l in 0..5 {
            let mut a = cartesian_file_order(Format::Molden, l).unwrap();
            let mut b = cartesians(l);
            a.sort_unstable();
            b.sort_unstable();
            assert_eq!(a, b, "{l}");
        }
    }

    /// Two frames of H2 whose orbitals come in another order in the second: the tracks follow
    /// the overlaps, not the order.
    #[test]
    fn orbitals_are_followed_by_their_overlaps() {
        let h2 = |r: f64, swap: bool| {
            let (g, u) = (
                "Ene= -0.5\nOccup= 2.0\n 1 0.55\n 2 0.55\n",
                "Ene= 0.6\nOccup= 0.0\n 1 1.2\n 2 -1.2\n",
            );
            let (x, y) = if swap { (u, g) } else { (g, u) };
            format!(
                "[Molden Format]\n[Atoms] AU\nH 1 1 0 0 0\nH 2 1 0 0 {r}\n[GTO]\n1 0\ns 1 1.0\n 0.8 1.0\n\n2 0\ns 1 1.0\n 0.8 1.0\n\n[MO]\n{x}{y}"
            )
        };
        let text = format!("{}{}{}", h2(1.4, false), h2(1.6, true), h2(1.8, false));
        let frames = read(&text).unwrap();
        assert_eq!(frames.len(), 3);
        let (tracks, worst) = track_orbitals(&frames, false).unwrap();
        assert_eq!(tracks, vec![vec![0, 1, 0], vec![1, 0, 1]]);
        assert!(worst.iter().all(|w| *w > 0.9), "{worst:?}");
        assert!(track_orbitals(&frames, true).is_err());
    }

    #[test]
    fn fchk_of_an_sp_basis() {
        let text = "water test
SP        RHF                                                         STO-3G
Number of atoms                            I                2
Charge                                     I                0
Number of electrons                        I                2
Number of alpha electrons                  I                1
Number of beta electrons                   I                1
Number of basis functions                  I                5
Atomic numbers                             I   N=           2
           1           3
Current cartesian coordinates              R   N=           6
  0.00000000E+00  0.00000000E+00  0.00000000E+00  0.00000000E+00  0.00000000E+00
  3.00000000E+00
Shell types                                I   N=           2
           0          -1
Number of primitives per shell             I   N=           2
           1           1
Shell to atom map                          I   N=           2
           1           2
Primitive exponents                        R   N=           2
  1.00000000E+00  5.00000000E-01
Contraction coefficients                   R   N=           2
  1.00000000E+00  1.00000000E+00
P(S=P) Contraction coefficients            R   N=           2
  0.00000000E+00  1.00000000E+00
Alpha Orbital Energies                     R   N=           1
 -5.00000000E-01
Alpha MO coefficients                      R   N=           5
  7.00000000E-01  1.00000000E-01  2.00000000E-01  3.00000000E-01  4.00000000E-01
Mulliken Charges                           R   N=           2
  1.00000000E-01 -1.00000000E-01
Dipole Moment                              R   N=           3
  0.00000000E+00  0.00000000E+00  5.00000000E-01
";
        assert!(is_fchk(text));
        let wf = &read(text).unwrap()[0];
        assert_eq!(wf.atomic_numbers, vec![1, 3]);
        assert_eq!(wf.shells.len(), 3);
        assert_eq!((wf.shells[1].l, wf.shells[2].l), (0, 1));
        // p: x y z (file) -> y z x.
        assert_eq!(wf.alpha.coefficients[0], vec![0.7, 0.1, 0.3, 0.4, 0.2]);
        assert_eq!(wf.alpha.occupations, vec![2.0]);
        assert_eq!(wf.charges.as_ref().unwrap().1, vec![0.1, -0.1]);
        assert_eq!(wf.dipole, Some([0.0, 0.0, 0.5]));
    }
}

//! GFN2-xTB (C. Bannwarth, S. Ehlert, S. Grimme, J. Chem. Theory Comput. 2019, 15, 1652,
//! DOI 10.1021/acs.jctc.8b01176) for H to Rn (every element of GFN2-xTB), built into mopt-rs.
//!
//! Provenance: the method and its parameters follow xtb 6.7.1 (grimme-lab/xtb,
//! LGPL-3.0-or-later; `src/xtb/gfn2.f90`, `src/xtb/data.f90`, `hamiltonian.F90`,
//! `src/aespot.F90`, `src/disp/dftd4.F90`, `include/param_ref.fh`), with tblite 0.8.0
//! (LGPL-3.0-or-later) as the numerical reference where the two differ ([`params`];
//! `third_party/DISPERSION_AND_PARAMETERS.md` ("GFN2-xTB")). Other elements are refused.
//!
//! Energy: `E = sum P H0 + E2 + E3 + E_AES + E_AXC - TS + E_rep + E_disp`.
//!
//! - `E2 = 1/2 sum_ab q_a gamma_ab q_b` over Mulliken shell charges `q_a` (reference
//!   occupation minus population), the kernel with the arithmetic mean of the shell
//!   hardnesses (module `hamiltonian`);
//! - `E3 = 1/3 sum_a Gamma_A k_l q_a^3` over the shell charges (`k_s = 1`, `k_p = 1/2`,
//!   `k_d = 1/4`);
//! - `E_AES`, `E_AXC`: the damped interactions of the atomic charges, dipoles and
//!   quadrupoles and their on-site exchange-correlation kernels (module `multipole`);
//! - `-TS`: the electronic entropy of the Fermi smearing at 300 K, per spin channel;
//! - `E_rep`: repulsion (module `classical`); `E_disp`: self-consistent D4 at the Mulliken
//!   atomic charges with the three-body term at zero charges (module `dispersion`).
//!
//! The charges and multipoles are made self-consistent: the Fock matrix is
//! `F = H0 - 1/2 S (v_mu + v_nu) - 1/2 (D_mu . V_A(mu) + D_nu . V_A(nu) + Q_mu : W_A(mu) +
//! Q_nu : W_A(nu))` with the shell potentials `v` (the derivatives of `E2`, `E3`, and of
//! `E_AES` and `E2(disp)` in the charges) and the derivatives `V`, `W` of `E_AES + E_AXC` in
//! the dipoles and quadrupoles. The SCC is that of GFN1-xTB in mopt-rs (module
//! [`crate::pes::native::gfn1`]): it starts from the multipoles of the last structure with
//! the same atoms and state, or from the superposition of atomic densities
//! ([`SccGuess`]); the Fock matrices are extrapolated by ADIIS and then CDIIS
//! ([`crate::pes::native::scf_diis`]) with the input density damped while ADIIS runs; a run
//! that does not converge or runs away to an atomic charge beyond `charge_limit` is
//! repeated with stronger damping, and refused if it still does; with a d-block metal, a
//! lanthanide, or Ca, Sr, Ba (or after a failed run) the multipoles are also mixed by the
//! modified Broyden method (D. D. Johnson, Phys. Rev. B 1988, 38, 12807; mixing 0.4 as
//! tblite) and the converged solution of lower energy is kept ([`SccBroyden`]). Converged
//! when no shell charge, dipole or quadrupole component changes by more than
//! `charge_tolerance` and no element of the commutator exceeds [`COMMUTATOR_TOLERANCE`].
//!
//! The gradient is analytic: the energy-weighted density, the derivatives of the overlap,
//! of the Hamiltonian (with the coordination numbers of the self energies), and of the
//! multipole integrals contracted with the potentials, the kernels at fixed charges and
//! multipoles (with the coordination numbers of the multipole radii), and the classical
//! and dispersion terms (with the coordination numbers of D4). So is the Hessian (module
//! `hessian`: the coupled-perturbed response of the shell charges and of the atomic dipoles
//! and quadrupoles); central differences of the analytic gradient are the alternative
//! (`analytic_hessian` off).
//!
//! MultiOptPy: no counterpart (new in mopt-rs; MultiOptPy calls tblite for GFN2-xTB).
//!
//! This file is part of mopt-rs.
//! Copyright (C) 2023-2026 ss0832
//! SPDX-License-Identifier: GPL-3.0-or-later

mod classical;
mod dispersion;
mod elements;
mod hamiltonian;
mod hessian;
mod multipole;
pub mod params;
#[cfg(test)]
mod tests;

use std::sync::Mutex;

use faer::{Col, Mat};

use self::dispersion::SelfConsistentD4;
use self::hamiltonian::{diff, dot, gamma_derivative, pair_scale, Coordination};
use self::multipole::{
    moment_integrals, pair_moment_gradient, traceless, Aes, MomentIntegrals, MomentWeights,
    Multipoles,
};
use self::params::{
    Gfn2Element, BOLTZMANN_HARTREE_PER_K, ELECTRONIC_TEMPERATURE_K, THIRD_ORDER_SHELL,
};
use crate::domain::{EvalOutput, EvalRequest, MolecularSystem, OrbitalSet, Orbitals, Quantity};
use crate::error::{MoptError, MoptResult};
use crate::pes::calculator::Calculator;
use crate::pes::native::gfn0::basis::{overlap, pair_overlap_gradient, Basis};
use crate::pes::native::gfn0::electronic::{
    lowdin_orthogonalizer, solve_at, solve_density_at, Electronic,
};
pub use crate::pes::native::gfn1::{SccBroyden, SccGuess};
use crate::pes::native::scf_diis::{commutator, largest, FockDiis};

/// Fock matrices kept by the SCC extrapolation (as GFN1-xTB in mopt-rs).
pub const DIIS_DEPTH: usize = 6;
/// Iterations without a new lowest commutator after which CDIIS takes over.
pub const DIIS_PATIENCE: usize = 2;
/// Damping of the input density while ADIIS runs.
pub const DIIS_DAMPING: f64 = 0.5;
/// The slowest mean fall of the commutator per iteration that ADIIS may keep before CDIIS
/// takes over (`None`: only stalling switches).
pub const DIIS_RATE: Option<f64> = Some(0.3);
/// The iterations over which [`DIIS_RATE`] is judged.
pub const DIIS_WINDOW: usize = 3;
/// The stronger dampings of the repeated runs.
pub const RETRY_DAMPING: [f64; 2] = [0.7, 0.9];
/// The largest atomic charge (e) a converged SCC may have before it is taken as a runaway: a
/// safeguard far beyond the charges of molecules.
pub const CHARGE_LIMIT: f64 = 4.0;
/// The largest commutator element at convergence of the SCC.
pub const COMMUTATOR_TOLERANCE: f64 = 1e-7;
/// The mixing of the modified Broyden method (tblite's damping).
pub const BROYDEN_MIXING: f64 = 0.4;
/// The weight of the first iteration in the modified Broyden method (Johnson's `w0`).
const BROYDEN_W0: f64 = 0.01;

/// Whether `z` is a metal whose structures `scc_broyden=auto` also mixes by Broyden's method:
/// the d-block metals (Sc to Zn, Y to Cd, La to Hg with the lanthanides) and Ca, Sr, Ba
/// (the rule of GFN1-xTB in mopt-rs).
fn is_d_block(z: u8) -> bool {
    matches!(z, 20..=30 | 38..=48 | 56..=80)
}

/// The symbols of the elements GFN2-xTB in mopt-rs has parameters for (H to Rn), in
/// the order of its table of elements.
pub fn element_symbols() -> Vec<&'static str> {
    params::ELEMENTS
        .iter()
        .filter_map(|e| crate::domain::Element::from_atomic_number(e.z).ok())
        .map(crate::domain::Element::symbol)
        .collect()
}

/// Energy terms (Hartree).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Gfn2Energy {
    /// Total energy.
    pub total: f64,
    /// Electronic free energy (`sum P H0 + E2 + E3 + E_AES + E_AXC - TS`; the self-consistent
    /// dispersion is in `dispersion`).
    pub electronic: f64,
    /// Second-order (isotropic) Coulomb energy.
    pub coulomb: f64,
    /// Third-order energy.
    pub third_order: f64,
    /// Anisotropic electrostatics of the atomic dipoles and quadrupoles.
    pub multipole: f64,
    /// Anisotropic exchange-correlation of the atomic dipoles and quadrupoles.
    pub multipole_xc: f64,
    /// `-TS` of the Fermi smearing.
    pub entropy: f64,
    /// Repulsion.
    pub repulsion: f64,
    /// D4 dispersion (the self-consistent two-body term and the three-body term).
    pub dispersion: f64,
}

/// A GFN2-xTB result.
#[derive(Debug, Clone)]
pub struct Gfn2Result {
    /// Energy terms.
    pub energy: Gfn2Energy,
    /// Gradient (Hartree/Bohr, 3N).
    pub gradient: Col<f64>,
    /// Mulliken atomic charges.
    pub charges: Vec<f64>,
    /// Atomic dipoles (e Bohr).
    pub dipoles: Vec<[f64; 3]>,
    /// Traceless atomic quadrupoles (e Bohr^2; xx, xy, yy, xz, yz, zz).
    pub quadrupoles: Vec<[f64; 6]>,
    /// SCC iterations.
    pub iterations: usize,
}

/// The GFN2-xTB calculator.
#[derive(Debug)]
pub struct Gfn2Xtb {
    /// The analytic Hessian (true), or central differences of the analytic gradient.
    pub analytic_hessian: bool,
    /// Displacement of the central-difference Hessian (Bohr).
    pub hessian_step_bohr: f64,
    /// Largest change of a shell charge or multipole component at convergence of the SCC.
    pub charge_tolerance: f64,
    /// Largest number of SCC iterations.
    pub max_iterations: usize,
    /// Where the SCC starts.
    pub guess: SccGuess,
    /// Fock matrices kept by the extrapolation.
    pub diis_depth: usize,
    /// Iterations without a new lowest commutator after which CDIIS takes over from ADIIS.
    pub diis_patience: usize,
    /// While ADIIS runs, the share of the last input density kept in the next one (0: none).
    pub diis_damping: f64,
    /// The slowest mean fall of the commutator per iteration that ADIIS may keep before
    /// CDIIS takes over (`None`: only stalling switches).
    pub diis_rate: Option<f64>,
    /// The iterations over which `diis_rate` is judged.
    pub diis_window: usize,
    /// The largest atomic charge (e) of a converged SCC before it counts as a runaway.
    pub charge_limit: f64,
    /// When the multipoles are also mixed by the modified Broyden method.
    pub broyden: SccBroyden,
    /// The converged multipoles of the last structure, with its atomic numbers, charge and
    /// multiplicity (the start of the next SCC with [`SccGuess::Previous`]).
    last: Mutex<Option<(Vec<u8>, i32, u32, Vec<f64>)>>,
}

impl Clone for Gfn2Xtb {
    fn clone(&self) -> Self {
        Self {
            analytic_hessian: self.analytic_hessian,
            hessian_step_bohr: self.hessian_step_bohr,
            charge_tolerance: self.charge_tolerance,
            max_iterations: self.max_iterations,
            guess: self.guess,
            diis_depth: self.diis_depth,
            diis_patience: self.diis_patience,
            diis_damping: self.diis_damping,
            diis_rate: self.diis_rate,
            diis_window: self.diis_window,
            charge_limit: self.charge_limit,
            broyden: self.broyden,
            last: Mutex::new(None),
        }
    }
}

impl Default for Gfn2Xtb {
    fn default() -> Self {
        Self {
            analytic_hessian: true,
            hessian_step_bohr: 5.0e-3,
            charge_tolerance: 1.0e-10,
            max_iterations: 250,
            guess: SccGuess::Previous,
            diis_depth: DIIS_DEPTH,
            diis_patience: DIIS_PATIENCE,
            diis_damping: DIIS_DAMPING,
            diis_rate: DIIS_RATE,
            diis_window: DIIS_WINDOW,
            charge_limit: CHARGE_LIMIT,
            broyden: SccBroyden::Auto,
            last: Mutex::new(None),
        }
    }
}

/// Everything of a structure that the SCC does not change, and the maps of its state: the
/// vector of the shell charges, the atomic dipoles (3 per atom) and the atomic quadrupoles (6
/// per atom), in this order.
struct Model {
    el: Vec<&'static Gfn2Element>,
    x: Vec<[f64; 3]>,
    basis: Basis,
    s: Mat<f64>,
    xh: Mat<f64>,
    h0: Mat<f64>,
    coord: Coordination,
    levels: Vec<f64>,
    eta: Vec<f64>,
    gamma: Mat<f64>,
    /// Third-order hardness of every shell.
    gamma3: Vec<f64>,
    ref_occ: Vec<f64>,
    moments: MomentIntegrals,
    aes: Aes,
    d4: SelfConsistentD4,
    ao_atom: Vec<usize>,
    ao_shell: Vec<usize>,
    electrons: usize,
    unpaired: usize,
    kt: f64,
}

/// The potentials of a state: of every shell (charges), and of the atomic dipoles and
/// quadrupoles.
#[derive(Debug, Clone)]
struct Potential {
    shell: Vec<f64>,
    dipole: Vec<[f64; 3]>,
    quadrupole: Vec<[f64; 6]>,
}

/// The parts of the electronic energy of a density.
#[derive(Debug, Clone, Copy)]
struct Terms {
    h0: f64,
    coulomb: f64,
    third: f64,
    aes: f64,
    axc: f64,
    dispersion: f64,
}

impl Model {
    fn atoms(&self) -> usize {
        self.x.len()
    }

    fn shells(&self) -> usize {
        self.basis.shells.len()
    }

    /// The length of the state vector.
    fn len(&self) -> usize {
        self.shells() + 9 * self.atoms()
    }

    /// The atomic multipoles of the state `v`.
    fn multipoles(&self, v: &[f64]) -> Multipoles {
        let (n, ns) = (self.atoms(), self.shells());
        let mut charge = vec![0.0; n];
        for (k, sh) in self.basis.shells.iter().enumerate() {
            charge[sh.atom] += v[k];
        }
        Multipoles {
            charge,
            dipole: (0..n)
                .map(|a| std::array::from_fn(|k| v[ns + 3 * a + k]))
                .collect(),
            quadrupole: (0..n)
                .map(|a| std::array::from_fn(|c| v[ns + 3 * n + 6 * a + c]))
                .collect(),
        }
    }

    /// The state (shell charges, dipoles, quadrupoles) of the density `p`.
    fn state(&self, p: &Mat<f64>) -> Vec<f64> {
        let (n, ns) = (self.atoms(), self.shells());
        let nao = self.basis.len();
        let mut v = vec![0.0; self.len()];
        v[..ns].copy_from_slice(&self.ref_occ);
        for mu in 0..nao {
            let atom = self.ao_atom[mu];
            let (mut pop, mut dip, mut quad) = (0.0, [0.0; 3], [0.0; 6]);
            for nu in 0..nao {
                let pmn = p[(nu, mu)];
                pop += pmn * self.s[(nu, mu)];
                for (k, d) in dip.iter_mut().enumerate() {
                    *d += pmn * self.moments.dipole[k][(nu, mu)];
                }
                for (c, q) in quad.iter_mut().enumerate() {
                    *q += pmn * self.moments.quadrupole[c][(nu, mu)];
                }
            }
            v[self.ao_shell[mu]] -= pop;
            for k in 0..3 {
                v[ns + 3 * atom + k] -= dip[k];
            }
            for c in 0..6 {
                v[ns + 3 * n + 6 * atom + c] -= quad[c];
            }
        }
        v
    }

    /// The potentials of the state `v`.
    fn potential(&self, v: &[f64]) -> Potential {
        let ns = self.shells();
        let m = self.multipoles(v);
        let mp = self.aes.potential(&m);
        let (_, vd4) = self.d4.energy_potential(&m.charge);
        let shell = (0..ns)
            .map(|a| {
                let atom = self.basis.shells[a].atom;
                (0..ns).map(|b| self.gamma[(a, b)] * v[b]).sum::<f64>()
                    + self.gamma3[a] * v[a] * v[a]
                    + mp.charge[atom]
                    + vd4[atom]
            })
            .collect();
        Potential {
            shell,
            dipole: mp.dipole,
            quadrupole: mp.quadrupole,
        }
    }

    /// The Fock matrix of the potentials `pot`.
    fn fock(&self, pot: &Potential) -> Mat<f64> {
        let nao = self.basis.len();
        let v_ao: Vec<f64> = (0..nao).map(|mu| pot.shell[self.ao_shell[mu]]).collect();
        // t[(nu, mu)] = V_A(mu) . D_(nu mu) + W_A(mu) : Q_(nu mu), A the atom of mu.
        let t = Mat::from_fn(nao, nao, |nu, mu| {
            let atom = self.ao_atom[mu];
            let (vd, vq) = (pot.dipole[atom], pot.quadrupole[atom]);
            let mut sum = 0.0;
            for (k, d) in vd.iter().enumerate() {
                sum += d * self.moments.dipole[k][(nu, mu)];
            }
            for (c, q) in vq.iter().enumerate() {
                sum += q * self.moments.quadrupole[c][(nu, mu)];
            }
            sum
        });
        Mat::from_fn(nao, nao, |i, j| {
            self.h0[(i, j)]
                - 0.5 * self.s[(i, j)] * (v_ao[i] + v_ao[j])
                - 0.5 * (t[(i, j)] + t[(j, i)])
        })
    }

    /// The parts of the electronic energy of the density `p` with the state `v` (its own).
    fn terms(&self, p: &Mat<f64>, v: &[f64]) -> Terms {
        let ns = self.shells();
        let nao = self.basis.len();
        let mut h0 = 0.0;
        for j in 0..nao {
            for i in 0..nao {
                h0 += p[(i, j)] * self.h0[(i, j)];
            }
        }
        let mut coulomb = 0.0;
        for a in 0..ns {
            for b in 0..ns {
                coulomb += 0.5 * v[a] * self.gamma[(a, b)] * v[b];
            }
        }
        let third: f64 = (0..ns)
            .map(|a| self.gamma3[a] * v[a] * v[a] * v[a] / 3.0)
            .sum();
        let m = self.multipoles(v);
        let (aes, axc) = self.aes.energy(&m);
        let (dispersion, _) = self.d4.energy_potential(&m.charge);
        Terms {
            h0,
            coulomb,
            third,
            aes,
            axc,
            dispersion,
        }
    }

    /// The electronic structure of the Fock matrix of the state `v`: with the energy-weighted
    /// density (`weighted`) or without.
    fn solve(&self, v: &[f64], weighted: bool) -> MoptResult<(Electronic, Vec<f64>)> {
        let f = self.fock(&self.potential(v));
        let elec = if weighted {
            solve_at(&f, &self.xh, self.electrons, self.unpaired, self.kt)?
        } else {
            solve_density_at(&f, &self.xh, self.electrons, self.unpaired, self.kt)?
        };
        let out = self.state(&elec.density);
        Ok((elec, out))
    }

    /// The electronic free energy (with the self-consistent dispersion) of the density of the
    /// state `v`, to choose between two converged solutions.
    fn energy_of(&self, v: &[f64]) -> MoptResult<f64> {
        let (elec, out) = self.solve(v, false)?;
        let t = self.terms(&elec.density, &out);
        let band: f64 = elec
            .eigenvalues
            .iter()
            .zip(&elec.occupations)
            .map(|(e, o)| e * o)
            .sum();
        Ok(t.h0 + t.coulomb + t.third + t.aes + t.axc + t.dispersion + (elec.energy - band))
    }

    /// The largest atomic charge of the state `v` in magnitude.
    fn largest_charge(&self, v: &[f64]) -> f64 {
        self.multipoles(v)
            .charge
            .iter()
            .fold(0.0_f64, |m, q| m.max(q.abs()))
    }
}

/// Everything of a converged SCC.
struct Scc {
    model: Model,
    state: Vec<f64>,
    multipoles: Multipoles,
    potential: Potential,
    terms: Terms,
    elec: Electronic,
    entropy: f64,
    unpaired: usize,
    iterations: usize,
}

fn positions(sys: &MolecularSystem) -> Vec<[f64; 3]> {
    let x = sys.coords_flat_bohr();
    (0..sys.n_atoms())
        .map(|i| [x[3 * i], x[3 * i + 1], x[3 * i + 2]])
        .collect()
}

impl Gfn2Xtb {
    /// The structure-dependent model of `sys`.
    fn model(&self, sys: &MolecularSystem) -> MoptResult<Model> {
        if sys.has_pbc() {
            return Err(MoptError::unsupported(
                "GFN2-xTB in mopt-rs is available for isolated systems only",
            ));
        }
        let el: Vec<&'static Gfn2Element> = sys
            .elements
            .iter()
            .map(|&e| params::element(e))
            .collect::<MoptResult<_>>()?;
        let x = positions(sys);
        let charge = sys.spin_charge.charge;
        let valence: f64 =
            el.iter().map(|e| e.valence_electrons()).sum::<f64>() - f64::from(charge);
        let electrons = valence.round();
        if electrons < 0.0 {
            return Err(MoptError::config("negative electron count for GFN2-xTB"));
        }
        let electrons = electrons as usize;
        let mut unpaired = sys.spin_charge.multiplicity.saturating_sub(1) as usize;
        if unpaired == 0 && electrons % 2 == 1 {
            // As xtb and tblite: an odd-electron singlet request becomes a doublet.
            unpaired = 1;
        }
        let basis = hamiltonian::basis(&el)?;
        let s = overlap(&basis, &x);
        let xh = lowdin_orthogonalizer(&s)?;
        let coord = Coordination::new(&el, &x);
        let levels = hamiltonian::levels(&basis, &coord.cn);
        let h0 = hamiltonian::hamiltonian(&basis, &x, &s, &levels);
        let eta = hamiltonian::shell_hardness(&el, &basis)?;
        let gamma = hamiltonian::gamma(&basis, &x, &eta);
        let gamma3 = basis
            .shells
            .iter()
            .map(|sh| el[sh.atom].gamma3 * THIRD_ORDER_SHELL[sh.l.min(2)])
            .collect();
        let ref_occ = basis
            .shells
            .iter()
            .map(|sh| {
                el[sh.atom]
                    .shells
                    .iter()
                    .find(|p| p.l == sh.l)
                    .map_or(0.0, |p| p.ref_occ)
            })
            .collect();
        let moments = moment_integrals(&basis, &x);
        let aes = Aes::new(&el, &x, &coord.cn);
        let numbers: Vec<u8> = el.iter().map(|e| e.z).collect();
        let d4 = SelfConsistentD4::new(&numbers, &x)?;
        let nao = basis.len();
        let mut ao_atom = vec![0; nao];
        let mut ao_shell = vec![0; nao];
        for (k, sh) in basis.shells.iter().enumerate() {
            for mu in sh.first_ao..sh.first_ao + sh.nao {
                ao_atom[mu] = sh.atom;
                ao_shell[mu] = k;
            }
        }
        Ok(Model {
            el,
            x,
            basis,
            s,
            xh,
            h0,
            coord,
            levels,
            eta,
            gamma,
            gamma3,
            ref_occ,
            moments,
            aes,
            d4,
            ao_atom,
            ao_shell,
            electrons,
            unpaired,
            kt: BOLTZMANN_HARTREE_PER_K * ELECTRONIC_TEMPERATURE_K,
        })
    }

    fn scc(&self, sys: &MolecularSystem) -> MoptResult<Scc> {
        self.scc_with(sys, None, true)
    }

    /// The SCC of `sys`, started from the state `seed` when given (of the same atoms), from
    /// [`Self::guess`] otherwise; `remember` keeps its converged state as the start of the next
    /// SCC of [`SccGuess::Previous`].
    fn scc_with(
        &self,
        sys: &MolecularSystem,
        seed: Option<&[f64]>,
        remember: bool,
    ) -> MoptResult<Scc> {
        let model = self.model(sys)?;
        let (n, len) = (model.atoms(), model.len());
        let charge = sys.spin_charge.charge;
        let numbers: Vec<u8> = model.el.iter().map(|e| e.z).collect();

        // Start (SAD): every shell at its reference occupation, the total charge spread over
        // the atoms by their reference occupations, no dipoles or quadrupoles; or the last
        // converged state of the same atoms and state.
        let sad: Vec<f64> = {
            let per_atom = f64::from(charge) / n as f64;
            let mut v = vec![0.0; len];
            for (k, sh) in model.basis.shells.iter().enumerate() {
                let total = model.el[sh.atom].valence_electrons();
                v[k] = per_atom * model.ref_occ[k] / total;
            }
            v
        };
        let seeded = seed.filter(|v| v.len() == len).map(<[f64]>::to_vec);
        let previous = match (seeded, self.guess) {
            (Some(v), _) => Some(v),
            (None, SccGuess::Sad) => None,
            (None, SccGuess::Previous) => self
                .last
                .lock()
                .ok()
                .and_then(|g| g.clone())
                .filter(|(z, c, m, v)| {
                    *z == numbers
                        && *c == charge
                        && *m == sys.spin_charge.multiplicity
                        && v.len() == len
                })
                .map(|(_, _, _, v)| v),
        };
        let start = previous.unwrap_or(sad);
        let (electrons, unpaired, kt) = (model.electrons, model.unpaired, model.kt);

        // The first density from the start, then Fock matrices extrapolated by ADIIS and, once
        // ADIIS stalls, CDIIS, the input density damped while ADIIS runs.
        let run = |damping: f64| -> MoptResult<(Vec<f64>, usize, bool)> {
            let mut v = start.clone();
            let mut diis = FockDiis::new(self.diis_depth, self.diis_patience)
                .with_rate(self.diis_rate, self.diis_window);
            let mut density = solve_density_at(
                &model.fock(&model.potential(&v)),
                &model.xh,
                electrons,
                unpaired,
                kt,
            )?
            .density;
            let mut v_now = model.state(&density);
            let mut iterations = 1;
            while iterations < self.max_iterations {
                let f = model.fock(&model.potential(&v_now));
                let e = commutator(&f, &density, &model.s, &model.xh);
                let change = v_now
                    .iter()
                    .zip(&v)
                    .fold(0.0_f64, |m, (a, b)| m.max((a - b).abs()));
                v = v_now;
                if change < self.charge_tolerance && largest(&e) < COMMUTATOR_TOLERANCE {
                    return Ok((v, iterations, true));
                }
                let kept = density.clone();
                let (next, _) = diis.extrapolate(f, density, e)?;
                iterations += 1;
                density = solve_density_at(&next, &model.xh, electrons, unpaired, kt)?.density;
                if !diis.in_cdiis() && damping > 0.0 {
                    density = Mat::from_fn(density.nrows(), density.ncols(), |i, j| {
                        (1.0 - damping) * density[(i, j)] + damping * kept[(i, j)]
                    });
                }
                v_now = model.state(&density);
            }
            Ok((v, iterations, false))
        };
        // The modified Broyden mixing of the state (Johnson 1988): the input moves by
        // `alpha F` plus the corrections of the earlier steps, `F` the change of the state that
        // one diagonalization gives.
        let broyden = || -> MoptResult<(Vec<f64>, usize, bool)> {
            let alpha = BROYDEN_MIXING;
            let mut v_in = start.clone();
            let mut d_f: Vec<Vec<f64>> = Vec::new();
            let mut u: Vec<Vec<f64>> = Vec::new();
            let mut last: Option<(Vec<f64>, Vec<f64>)> = None;
            let mut iterations = 0;
            while iterations < self.max_iterations {
                let f = model.fock(&model.potential(&v_in));
                let density = solve_density_at(&f, &model.xh, electrons, unpaired, kt)?.density;
                iterations += 1;
                let v_out = model.state(&density);
                let residual: Vec<f64> = v_out.iter().zip(&v_in).map(|(o, i)| o - i).collect();
                let change = residual.iter().fold(0.0_f64, |m, r| m.max(r.abs()));
                if change < self.charge_tolerance {
                    let e = commutator(
                        &model.fock(&model.potential(&v_out)),
                        &density,
                        &model.s,
                        &model.xh,
                    );
                    if largest(&e) < COMMUTATOR_TOLERANCE {
                        return Ok((v_out, iterations, true));
                    }
                }
                if let Some((v_prev, f_prev)) = &last {
                    let df: Vec<f64> = residual.iter().zip(f_prev).map(|(a, b)| a - b).collect();
                    let norm = df.iter().map(|x| x * x).sum::<f64>().sqrt();
                    if norm > 1e-300 {
                        let df: Vec<f64> = df.iter().map(|x| x / norm).collect();
                        let dv: Vec<f64> = v_in
                            .iter()
                            .zip(v_prev)
                            .map(|(a, b)| (a - b) / norm)
                            .collect();
                        u.push(df.iter().zip(&dv).map(|(f, q)| alpha * f + q).collect());
                        d_f.push(df);
                    }
                }
                let m = d_f.len();
                let mut next: Vec<f64> = v_in
                    .iter()
                    .zip(&residual)
                    .map(|(q, r)| q + alpha * r)
                    .collect();
                if m > 0 {
                    let dotv =
                        |a: &[f64], b: &[f64]| a.iter().zip(b).map(|(x, y)| x * y).sum::<f64>();
                    let a = Mat::from_fn(m, m, |k, n| {
                        dotv(&d_f[k], &d_f[n]) + if k == n { BROYDEN_W0 * BROYDEN_W0 } else { 0.0 }
                    });
                    let c = Mat::from_fn(m, 1, |k, _| dotv(&d_f[k], &residual));
                    let lu = a.full_piv_lu();
                    let gamma = faer::linalg::solvers::Solve::solve(&lu, c.as_ref());
                    for (n, un) in u.iter().enumerate() {
                        for (x, ui) in next.iter_mut().zip(un) {
                            *x -= gamma[(n, 0)] * ui;
                        }
                    }
                }
                last = Some((v_in, residual));
                v_in = next;
            }
            Ok((v_in, iterations, false))
        };
        // A run that does not converge, or that runs away to an atomic charge beyond
        // `charge_limit` (the third-order term has no lower bound), is repeated with stronger
        // damping; the energy surface itself is not changed.
        let mut iterations = 0;
        let mut outcome = None;
        let mut runaway = None;
        for damping in [self.diis_damping, RETRY_DAMPING[0], RETRY_DAMPING[1]] {
            if damping < self.diis_damping {
                continue;
            }
            let (v_run, used, converged) = run(damping)?;
            iterations += used;
            if !converged {
                continue;
            }
            let worst = model.largest_charge(&v_run);
            if worst > self.charge_limit {
                runaway = Some(worst);
                continue;
            }
            outcome = Some(v_run);
            break;
        }
        let metal = model.el.iter().any(|e| is_d_block(e.z));
        let mix = match self.broyden {
            SccBroyden::On => true,
            SccBroyden::Auto => metal || outcome.is_none(),
            SccBroyden::Off => outcome.is_none(),
        };
        if mix {
            let (v_mixed, used, converged) = broyden()?;
            iterations += used;
            if converged && model.largest_charge(&v_mixed) <= self.charge_limit {
                outcome = match outcome {
                    Some(v_diis) if model.energy_of(&v_diis)? <= model.energy_of(&v_mixed)? => {
                        Some(v_diis)
                    }
                    _ => Some(v_mixed),
                };
            } else if converged && outcome.is_none() {
                runaway = Some(model.largest_charge(&v_mixed));
            }
        }
        let Some(converged_v) = outcome else {
            return Err(MoptError::calc(match runaway {
                Some(worst) => format!(
                    "GFN2-xTB: the self-consistent charges run away to an atomic charge of \
                     {worst:.2} e (beyond charge_limit {:.2} e), also with the damping raised to \
                     {} and with Broyden mixing; the structure is probably far from any molecule",
                    self.charge_limit, RETRY_DAMPING[1]
                ),
                None => format!(
                    "GFN2-xTB: the self-consistent charges did not converge in {} iterations, \
                     also with the damping raised to {} and with Broyden mixing",
                    self.max_iterations, RETRY_DAMPING[1]
                ),
            }));
        };
        // The final evaluation at the converged state.
        let (elec, state) = model.solve(&converged_v, true)?;
        let multipoles = model.multipoles(&state);
        let potential = model.potential(&state);
        let terms = model.terms(&elec.density, &state);
        let band: f64 = elec
            .eigenvalues
            .iter()
            .zip(&elec.occupations)
            .map(|(e, o)| e * o)
            .sum();
        let entropy = elec.energy - band;
        if remember {
            if let Ok(mut g) = self.last.lock() {
                *g = Some((numbers, charge, sys.spin_charge.multiplicity, state.clone()));
            }
        }
        Ok(Scc {
            unpaired: model.unpaired,
            model,
            state,
            multipoles,
            potential,
            terms,
            elec,
            entropy,
            iterations,
        })
    }

    /// Energy terms and gradient.
    pub fn compute(&self, sys: &MolecularSystem) -> MoptResult<Gfn2Result> {
        let scc = self.scc(sys)?;
        Ok(result_of(&scc))
    }

    /// The orbitals of the converged SCC in the atomic orbitals.
    pub fn orbitals(&self, sys: &MolecularSystem) -> MoptResult<Orbitals> {
        let scc = self.scc(sys)?;
        let atoms = scc.model.basis.atom_of_ao();
        let elec = scc.elec;
        let s = scc.model.s;
        let [alpha, beta] = elec.spin_occupations;
        if scc.unpaired == 0 {
            let both: Vec<f64> = alpha.iter().zip(&beta).map(|(a, b)| a + b).collect();
            let set = OrbitalSet::new(elec.coefficients, elec.eigenvalues, both)?;
            return Orbitals::new(s, set, None)?.with_atoms(atoms);
        }
        let up = OrbitalSet::new(elec.coefficients.clone(), elec.eigenvalues.clone(), alpha)?;
        let down = OrbitalSet::new(elec.coefficients, elec.eigenvalues, beta)?;
        Orbitals::new(s, up, Some(down))?.with_atoms(atoms)
    }

    /// The Hessian (Hartree/Bohr^2): analytic ([`Self::analytic_hessian_at`]), or central
    /// differences of the analytic gradient ([`Self::numerical_hessian_at`]) when
    /// `analytic_hessian` is off.
    pub fn hessian(&self, sys: &MolecularSystem) -> MoptResult<Mat<f64>> {
        if self.analytic_hessian {
            return self.analytic_hessian_at(sys);
        }
        self.numerical_hessian_at(sys)
    }

    /// The Hessian of the converged `scc` of `sys` ([`Self::hessian`] without a second SCC at
    /// the structure itself).
    fn hessian_of(&self, sys: &MolecularSystem, scc: &Scc) -> MoptResult<Mat<f64>> {
        if self.analytic_hessian {
            return hessian::analytic_hessian_of(scc);
        }
        self.numerical_hessian_from(sys, scc)
    }

    /// The Hessian from central differences of the analytic gradient (the displaced
    /// structures in parallel, each SCC started from the state of `sys` itself).
    pub fn numerical_hessian_at(&self, sys: &MolecularSystem) -> MoptResult<Mat<f64>> {
        // The SCC at the structure itself first: it is the start of the next SCC, and every
        // displaced SCC starts from its state (with `SccGuess::Previous`), so that the
        // displaced structures, evaluated in parallel, neither depend on the order in which
        // they run nor change the start kept for the next structure.
        let reference = self.scc_with(sys, None, true)?;
        self.numerical_hessian_from(sys, &reference)
    }

    /// [`Self::numerical_hessian_at`] with the converged SCC `reference` of `sys` itself.
    fn numerical_hessian_from(
        &self,
        sys: &MolecularSystem,
        reference: &Scc,
    ) -> MoptResult<Mat<f64>> {
        let seed = match self.guess {
            SccGuess::Sad => None,
            SccGuess::Previous => Some(reference.state.clone()),
        };
        crate::pes::native::fd_hessian::structure_hessian(sys, self.hessian_step_bohr, true, |at| {
            let scc = self.scc_with(at, seed.as_deref(), false)?;
            Ok(result_of(&scc).gradient)
        })
    }
}

/// Energy terms and gradient of the converged `scc`.
fn result_of(scc: &Scc) -> Gfn2Result {
    let model = &scc.model;
    let n = model.atoms();
    let t = scc.terms;
    let electronic = t.h0 + t.coulomb + t.third + t.aes + t.axc + scc.entropy;
    let mut grad = vec![0.0; 3 * n];
    let mut de_dcn = vec![0.0; n];
    electronic_gradient(scc, &mut grad, &mut de_dcn);
    // The Coulomb kernel at fixed shell charges.
    let shells = &model.basis.shells;
    for a in 0..shells.len() {
        for b in a + 1..shells.len() {
            let (sa, sb) = (&shells[a], &shells[b]);
            if sa.atom == sb.atom {
                continue;
            }
            let d = diff(&model.x, sa.atom, sb.atom);
            let dg = gamma_derivative(model.eta[a], model.eta[b], d);
            let weight = scc.state[a] * scc.state[b];
            for k in 0..3 {
                grad[3 * sa.atom + k] += weight * dg[k];
                grad[3 * sb.atom + k] -= weight * dg[k];
            }
        }
    }
    // The multipole kernels at fixed multipoles, with the radii.
    model.aes.gradient(&scc.multipoles, &mut grad, &mut de_dcn);
    model.coord.contract(&de_dcn, &mut grad);
    // Dispersion: the two-body term at fixed charges, the three-body term.
    model.d4.gradient(&scc.multipoles.charge, &mut grad);
    let three_body = model.d4.three_body(&model.x, &mut grad);
    let repulsion = classical::repulsion(&model.el, &model.x, &mut grad);
    let dispersion = t.dispersion + three_body;
    let energy = Gfn2Energy {
        total: electronic + dispersion + repulsion,
        electronic,
        coulomb: t.coulomb,
        third_order: t.third,
        multipole: t.aes,
        multipole_xc: t.axc,
        entropy: scc.entropy,
        repulsion,
        dispersion,
    };
    Gfn2Result {
        energy,
        gradient: Col::from_fn(3 * n, |k| grad[k]),
        charges: scc.multipoles.charge.clone(),
        dipoles: scc.multipoles.dipole.clone(),
        quadrupoles: scc.multipoles.quadrupole.clone(),
        iterations: scc.iterations,
    }
}

/// The gradient of `tr(P H0) - tr(W S)` and of the charges and multipoles at fixed potentials:
/// the derivatives of the Hamiltonian (through the overlap, the distance polynomial, and the
/// coordination numbers of the levels, these added to `de_dcn`), of the overlap with `-W` and
/// the shell potentials, and of the multipole integrals with the potentials of the dipoles
/// and quadrupoles.
fn electronic_gradient(scc: &Scc, grad: &mut [f64], de_dcn: &mut [f64]) {
    let model = &scc.model;
    let basis = &model.basis;
    let (p, w) = (&scc.elec.density, &scc.elec.weighted);
    let pot = &scc.potential;
    let ns = basis.shells.len();
    // The potentials of the Cartesian second moments.
    let vm: Vec<[f64; 6]> = pot.quadrupole.iter().map(|v| traceless(*v)).collect();
    for sh in &basis.shells {
        let diag: f64 = (sh.first_ao..sh.first_ao + sh.nao)
            .map(|mu| p[(mu, mu)])
            .sum();
        de_dcn[sh.atom] -= diag * sh.kcn;
    }
    let n = model.atoms();
    // The pairs of shells `a < b`, in fixed chunks of `a` run in parallel and added up in
    // their order.
    let parts = chunked(ns, |rows| {
        let mut g = vec![0.0; 3 * n];
        let mut dc = vec![0.0; n];
        let mut weights = Vec::new();
        for a in rows {
            for b in a + 1..ns {
                let (sa, sb) = (&basis.shells[a], &basis.shells[b]);
                if sa.atom == sb.atom {
                    continue;
                }
                let (ca, cb) = (model.x[sa.atom], model.x[sb.atom]);
                let d = diff(&model.x, sa.atom, sb.atom);
                if basis.negligible(a, b, dot(d, d)) {
                    continue;
                }
                let ds = pair_overlap_gradient(basis, a, b, ca, cb);
                let ps = pair_scale(sa, sb, d);
                let hav = 0.5 * ps.km * (model.levels[a] + model.levels[b]);
                let ht = hav * ps.poly;
                let vv = pot.shell[a] + pot.shell[b];
                let (vda, vdb) = (pot.dipole[sa.atom], pot.dipole[sb.atom]);
                let (vma, vmb) = (vm[sa.atom], vm[sb.atom]);
                let mut gr = [0.0; 3];
                let mut ps_sum = 0.0;
                weights.clear();
                for (row, mu) in (sa.first_ao..sa.first_ao + sa.nao).enumerate() {
                    for (col, nu) in (sb.first_ao..sb.first_ao + sb.nao).enumerate() {
                        let pmn = p[(mu, nu)];
                        let fac = 2.0 * (pmn * ht - 0.5 * vv * pmn - w[(mu, nu)]);
                        let dsv = ds[row * sb.nao + col];
                        for (gk, dk) in gr.iter_mut().zip(dsv) {
                            *gk += fac * dk;
                        }
                        ps_sum += pmn * model.s[(mu, nu)];
                        let mut mw = MomentWeights::default();
                        for k in 0..3 {
                            mw.about_a[k] = -pmn * vda[k];
                            mw.about_b[k] = -pmn * vdb[k];
                        }
                        for c in 0..6 {
                            mw.about_a[3 + c] = -pmn * vma[c];
                            mw.about_b[3 + c] = -pmn * vmb[c];
                        }
                        weights.push(mw);
                    }
                }
                let gm = pair_moment_gradient(basis, a, b, ca, cb, &weights);
                for k in 0..3 {
                    gr[k] += gm[k] + 2.0 * ps_sum * hav * ps.dpoly[k];
                }
                for k in 0..3 {
                    g[3 * sa.atom + k] += gr[k];
                    g[3 * sb.atom + k] -= gr[k];
                }
                let t = ps_sum * ps.km * ps.poly;
                dc[sa.atom] -= t * sa.kcn;
                dc[sb.atom] -= t * sb.kcn;
            }
        }
        (g, dc)
    });
    for (g, dc) in parts {
        for (x, y) in grad.iter_mut().zip(&g) {
            *x += y;
        }
        for (x, y) in de_dcn.iter_mut().zip(&dc) {
            *x += y;
        }
    }
}

/// Shells (or atoms) per chunk of the parallel loops over pairs and triples.
const ROWS_PER_CHUNK: usize = 8;

/// `work` on the chunks of [`ROWS_PER_CHUNK`] rows of `0..count` (the first index of the pair
/// loops of shells or atoms), in parallel in the ambient rayon pool, the results in the order
/// of the chunks: the partition depends on `count` alone, so sums over the results in this
/// order are the same bits for any number of threads.
fn chunked<T, W>(count: usize, work: W) -> Vec<T>
where
    T: Send,
    W: Fn(std::ops::Range<usize>) -> T + Sync,
{
    use rayon::prelude::*;
    (0..count.div_ceil(ROWS_PER_CHUNK))
        .into_par_iter()
        .map(|c| work(c * ROWS_PER_CHUNK..((c + 1) * ROWS_PER_CHUNK).min(count)))
        .collect()
}

impl Calculator for Gfn2Xtb {
    fn citations(&self) -> Vec<String> {
        vec![
            "C. Bannwarth, S. Ehlert, S. Grimme, J. Chem. Theory Comput. 2019, 15, 1652 \
             (GFN2-xTB)"
                .to_string(),
            "E. Caldeweyher, S. Ehlert, A. Hansen, H. Neugebauer, S. Spicher, C. Bannwarth, \
             S. Grimme, J. Chem. Phys. 2019, 150, 154122 (D4)"
                .to_string(),
        ]
    }

    fn name(&self) -> &str {
        "gfn2xtb"
    }

    fn analytic_hessian(&self) -> bool {
        self.analytic_hessian
    }

    fn description(&self) -> String {
        format!(
            "gfn2xtb: GFN2-xTB built into mopt-rs {} (xtb 6.7.1's parameters, tblite 0.8.0 as \
             the reference; {}); Hessian: {}",
            crate::VERSION,
            params::ELEMENT_RANGE,
            if self.analytic_hessian {
                "analytic"
            } else {
                "central differences of the analytic gradient"
            },
        )
    }

    fn evaluate(&self, sys: &MolecularSystem, req: &EvalRequest) -> MoptResult<EvalOutput> {
        if req.excited_state > 0 {
            return Err(MoptError::unsupported(
                "GFN2-xTB in mopt-rs has no excited states (-es); the built-in GFN0-xTB and \
                 GFN1-xTB have them",
            ));
        }
        let scc = self.scc(sys)?;
        let r = result_of(&scc);
        let mut out = EvalOutput::energy_gradient(Quantity::new(r.energy.total), r.gradient);
        if req.need_hessian {
            out.hessian_bohr = Some(self.hessian_of(sys, &scc)?);
        }
        Ok(out)
    }

    fn orbitals(&self, sys: &MolecularSystem) -> MoptResult<Option<Orbitals>> {
        Gfn2Xtb::orbitals(self, sys).map(Some)
    }

    fn uses_electrons(&self) -> bool {
        true
    }
}

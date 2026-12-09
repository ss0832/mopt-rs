//! The electronic descriptors of a structure with any calculator that hands out its orbitals
//! ([`crate::pes::calculator::Calculator::orbitals`]: the overlap, the coefficients, energies and
//! occupations, the atom of every atomic orbital): the frontier orbitals, Mulliken and Loewdin
//! charges, the bond orders of Mayer and Wiberg, and from single points of the systems with one
//! electron more and one less the vertical ionization potential and electron affinity, the
//! chemical potential, hardness and electrophilicity, and the condensed Fukui functions with the
//! dual descriptor (the formulas: [`crate::analysis::descriptors`]); with the built-in g-xTB also
//! the EEQ-BC charges of its basis.
//!
//! **What each quantity needs.** The global descriptors need the energies of the three systems
//! (any calculator); the frontier orbitals the orbitals; the charges, bond orders and Fukui
//! functions the atom of every atomic orbital; the charges besides the electrons of the neutral
//! atoms in the atomic orbitals ([`crate::domain::Orbitals::reference_electrons`] where the
//! calculator says; otherwise the atomic numbers where the orbitals hold all electrons, or the
//! electrons outside the noble-gas cores where they hold those, and nothing else is guessed); the
//! bond orders collinear spins. A quantity whose calculator cannot give what it needs is not
//! computed, with the reason ([`Descriptors::missing`]); the others are.
//!
//! **The three systems.** `N` is the structure as given (its charge and multiplicity); `N - 1`
//! and `N + 1` have the charge one higher and one lower at the same structure, and one unpaired
//! electron less than `N` where `N` has any, one otherwise (a closed shell gives two doublets, a
//! doublet two singlets, a triplet two doublets). Each has a calculator of its own, made by the
//! registry for it, with the name and options of the run; `rgxtb` (restricted, refuses open
//! shells) gives the ions to `ugxtb`. The engines of PySCF and Psi4 take an open shell
//! unrestricted themselves.
//!
//! **Charges.** Mulliken and Loewdin charges from the orbitals with the overlap the calculator
//! hands out; the Fukui functions are condensed with the Mulliken populations of the three
//! systems (the zero of the charges cancels).
//!
//! **From files** ([`descriptors_from_files`]): the orbitals of the three systems are read from
//! Molden or fchk files written by any program ([`crate::io::wavefunction_files`]: the overlap
//! from the basis of the file, the electrons of the neutral atoms from the file), the energies
//! from the files where they give one (fchk `Total Energy`; a Molden file has none, so the
//! global descriptors of the energies are then left out with the reason). The files of `N - 1`
//! and `N + 1` must be of the same structure with one electron less and one more.
//!
//! Files ([`write_descriptors`]): `descriptors_global.csv` (`quantity,hartree,ev`),
//! `descriptors_atoms.csv` (per atom: charges, Fukui functions, dual descriptor; empty cells for
//! what was not computed), `descriptors_bonds.csv` (pairs with a Mayer or Wiberg bond order of
//! at least [`BOND_ORDER_THRESHOLD`]) and, where something was not computed,
//! `descriptors_missing.txt` with the reasons.
//!
//! MultiOptPy: no counterpart (new in mopt-rs 2.4.0).
//!
//! This file is part of mopt-rs.
//! Copyright (C) 2023-2026 ss0832
//! SPDX-License-Identifier: GPL-3.0-or-later

use std::fmt::Write as _;
use std::path::Path;

use crate::analysis::descriptors::{
    bond_orders, condensed_fukui, lowdin_populations, BondOrder, CondensedFukui, GlobalDescriptors,
};
use crate::core_infra::log::Logger;
use crate::domain::{EvalRequest, MolecularSystem, Orbitals, SpinCharge, Units};
use crate::error::{MoptError, MoptResult};
use crate::pes::registry::{CalculatorOptions, CalculatorRegistry};

/// Pairs of atoms with a Mayer or Wiberg bond order below this are not written.
pub const BOND_ORDER_THRESHOLD: f64 = 0.05;

/// A quantity, or why it was not computed.
pub type Found<T> = Result<T, String>;

/// One of the three systems.
#[derive(Debug, Clone)]
pub struct DescriptorSystem {
    /// Charge and multiplicity.
    pub state: SpinCharge,
    /// The calculator (its description).
    pub calculator: String,
    /// The energy (Hartree).
    pub energy: Found<f64>,
    /// The orbitals.
    pub orbitals: Found<Orbitals>,
}

/// The descriptors of one structure.
#[derive(Debug, Clone)]
pub struct Descriptors {
    /// Element symbols of the atoms.
    pub symbols: Vec<String>,
    /// The systems `N - 1`, `N`, `N + 1`.
    pub systems: [DescriptorSystem; 3],
    /// HOMO and LUMO of `N` (Hartree).
    pub frontier: Found<(Option<f64>, Option<f64>)>,
    /// Mulliken charges of `N` (e).
    pub mulliken: Found<Vec<f64>>,
    /// Loewdin charges of `N` (e).
    pub lowdin: Found<Vec<f64>>,
    /// EEQ-BC charges of `N` (e; the built-in g-xTB).
    pub eeqbc: Found<Vec<f64>>,
    /// Condensed Fukui functions.
    pub fukui: Found<Vec<CondensedFukui>>,
    /// Global descriptors.
    pub global: Found<GlobalDescriptors>,
    /// Bond orders.
    pub bonds: Found<Vec<BondOrder>>,
}

impl Descriptors {
    /// What was not computed, with the reasons.
    pub fn missing(&self) -> Vec<String> {
        let mut out = Vec::new();
        let mut take = |what: &str, why: Option<&String>| {
            if let Some(why) = why {
                out.push(format!("{what}: {why}"));
            }
        };
        take("HOMO, LUMO and gap", self.frontier.as_ref().err());
        take("Mulliken charges", self.mulliken.as_ref().err());
        take("Loewdin charges", self.lowdin.as_ref().err());
        take("EEQ-BC charges", self.eeqbc.as_ref().err());
        take("condensed Fukui functions", self.fukui.as_ref().err());
        take(
            "ionization potential, electron affinity, mu, eta, omega",
            self.global.as_ref().err(),
        );
        take("bond orders", self.bonds.as_ref().err());
        out
    }
}

/// The state of the system with one electron more (`extra = 1`) or less (`-1`) than `sc`
/// (module documentation).
pub fn ion_state(sc: SpinCharge, extra: i32) -> SpinCharge {
    let unpaired = sc.unpaired_electrons();
    let unpaired = if unpaired == 0 { 1 } else { unpaired - 1 };
    SpinCharge::new(sc.charge - extra, unpaired + 1)
}

/// The electrons of the neutral atoms in the atomic orbitals of `o` at `sys` (module
/// documentation), or why they are not known.
pub fn reference_electrons(o: &Orbitals, sys: &MolecularSystem) -> Found<Vec<f64>> {
    if let Some(z) = &o.reference_electrons {
        return Ok(z.clone());
    }
    if let Some(why) = &o.reference_unknown {
        return Err(why.clone());
    }
    let electrons: f64 = match (&o.spinors, &o.beta) {
        (Some(s), _) => s.occupations.iter().sum(),
        (None, Some(b)) => o.alpha.occupations.iter().chain(&b.occupations).sum(),
        (None, None) => o.alpha.occupations.iter().sum(),
    };
    let charge = f64::from(sys.spin_charge.charge);
    let all: Vec<f64> = sys
        .elements
        .iter()
        .map(|e| f64::from(e.atomic_number()))
        .collect();
    let valence: Vec<f64> = sys
        .elements
        .iter()
        .map(|e| {
            let z = e.atomic_number();
            let core = [86u8, 54, 36, 18, 10, 2]
                .into_iter()
                .find(|&c| c < z)
                .unwrap_or(0);
            f64::from(z - core)
        })
        .collect();
    for candidate in [all, valence] {
        if (candidate.iter().sum::<f64>() - charge - electrons).abs() < 1e-6 {
            return Ok(candidate);
        }
    }
    Err(format!(
        "the calculator does not say how many electrons the neutral atoms have in its atomic \
         orbitals, and its {electrons} electrons are neither all electrons nor those outside \
         the noble-gas cores (an effective core potential?)"
    ))
}

/// Energy and orbitals of `sys` with the calculator `name` and `options` of `registry`.
fn system_of(
    registry: &CalculatorRegistry,
    name: &str,
    options: &CalculatorOptions,
    sys: &MolecularSystem,
) -> DescriptorSystem {
    let made = sys
        .spin_charge
        .check_electrons(&sys.elements)
        .and_then(|()| registry.create(name, options, sys));
    let calc = match made {
        Ok(c) => c,
        Err(e) => {
            return DescriptorSystem {
                state: sys.spin_charge,
                calculator: name.to_string(),
                energy: Err(e.to_string()),
                orbitals: Err(e.to_string()),
            }
        }
    };
    let energy = calc
        .evaluate(sys, &EvalRequest::ENERGY_ONLY)
        .map(|out| out.energy.value())
        .map_err(|e| e.to_string());
    let orbitals = match calc.orbitals(sys) {
        Ok(Some(o)) => Ok(o),
        Ok(None) => Err(format!(
            "the calculator '{}' does not hand out its orbitals",
            calc.name()
        )),
        Err(e) => Err(e.to_string()),
    };
    DescriptorSystem {
        state: sys.spin_charge,
        calculator: calc.description(),
        energy,
        orbitals,
    }
}

/// The Mulliken populations (electrons) of the atoms of `o`.
fn mulliken_populations(o: &Orbitals) -> Found<Vec<f64>> {
    o.mulliken()
        .map(|p| p.iter().map(|(n, _)| *n).collect())
        .ok_or_else(|| {
            "the calculator does not say which atom each atomic orbital is on".to_string()
        })
}

/// The condensed Fukui functions from the Mulliken populations of `N` and those of the
/// systems `minus` and `plus` (`f+ = q(N) - q(N+1) = p(N+1) - p(N)`: the charges with the
/// populations negated, the zero of the charges cancels).
fn fukui_of(
    populations: &Found<Vec<f64>>,
    minus: &DescriptorSystem,
    plus: &DescriptorSystem,
) -> Found<Vec<CondensedFukui>> {
    let of = |s: &DescriptorSystem, what: &str| -> Found<Vec<f64>> {
        s.orbitals
            .as_ref()
            .map_err(|e| format!("{what}: {e}"))
            .and_then(|o| mulliken_populations(o).map_err(|e| format!("{what}: {e}")))
    };
    let p = populations.clone()?;
    let pm = of(minus, "N - 1")?;
    let pp = of(plus, "N + 1")?;
    let negate = |v: &[f64]| v.iter().map(|x| -x).collect::<Vec<f64>>();
    condensed_fukui(&negate(&pm), &negate(&p), &negate(&pp)).map_err(|e| e.to_string())
}

/// `reference - populations`, checked for the number of atoms.
fn charges(reference: &[f64], populations: &[f64]) -> Found<Vec<f64>> {
    if reference.len() != populations.len() {
        return Err(format!(
            "electrons of {} atoms for populations of {}",
            reference.len(),
            populations.len()
        ));
    }
    Ok(reference
        .iter()
        .zip(populations)
        .map(|(z, n)| z - n)
        .collect())
}

/// The descriptors of `sys` with the calculator `name` and `options` of `registry` (module
/// documentation). Fails only where the calculator cannot be made or evaluated for `sys`.
pub fn descriptors(
    registry: &CalculatorRegistry,
    name: &str,
    options: &CalculatorOptions,
    sys: &MolecularSystem,
) -> MoptResult<Descriptors> {
    if sys.has_pbc() {
        return Err(MoptError::unsupported(
            "the electronic descriptors are those of a molecule (no periodic cell)",
        ));
    }
    let neutral = system_of(registry, name, options, sys);
    if let Err(e) = &neutral.energy {
        return Err(MoptError::calc(format!("the system as given: {e}")));
    }
    let gxtb = crate::pes::native::gxtb::NAMES.contains(&name.trim().to_ascii_lowercase().as_str());
    let ion_name = if name.trim().eq_ignore_ascii_case("rgxtb") {
        "ugxtb"
    } else {
        name
    };
    let ion = |extra: i32| {
        let mut s = sys.clone();
        s.spin_charge = ion_state(sys.spin_charge, extra);
        system_of(registry, ion_name, options, &s)
    };
    let (minus, plus) = (ion(-1), ion(1));
    let eeqbc = if gxtb {
        crate::pes::native::gxtb::eeqbc_charges(name, options, sys).map_err(|e| e.to_string())
    } else {
        Err("EEQ-BC charges are those of the basis of the built-in g-xTB".to_string())
    };
    let mut d = assemble(sys, neutral, minus, plus, eeqbc);
    if let Some(why) = no_ionization_energies(name, &d.systems[1]) {
        d.global = Err(why);
    }
    Ok(d)
}

/// Why the energies of `N - 1` and `N + 1` of the calculator `name` give no ionization
/// potential and electron affinity (`None`: they do): a calculator without an electronic
/// structure (a force field, a model potential: it hands out no orbitals, and its energy of a
/// charged molecule is not that of one electron less or more), and GFN0-xTB, which is not
/// self-consistent: its energy of a charged molecule takes the charge through the EEQ
/// electrostatics fitted to neutral molecules, and the differences are not convex in the
/// number of electrons (water: 1.93 Hartree to remove an electron and 1.19 gained by adding
/// one).
fn no_ionization_energies(name: &str, neutral: &DescriptorSystem) -> Option<String> {
    let lower = name.trim().to_ascii_lowercase();
    if lower == "gfn0xtb" || lower == "gfn0-xtb" {
        return Some(
            "GFN0-xTB is not self-consistent: its energies of the molecule with one electron \
             less and more (the charge through the EEQ electrostatics fitted to neutral \
             molecules) do not give ionization potentials and electron affinities; g-xTB, \
             GFN1-xTB and GFN2-xTB give them (the condensed Fukui functions, from the \
             populations, are given)"
                .to_string(),
        );
    }
    // The force field and the model potentials built in (a calculator of another program that
    // hands out no orbitals, such as dxtb, is self-consistent and gives them).
    if NO_ELECTRONS.contains(&lower.as_str()) && neutral.orbitals.is_err() {
        return Some(format!(
            "no electronic structure ('{name}' is a force field or a model potential): its \
             energies of the molecule with another charge are not those of one electron less \
             and more"
        ));
    }
    None
}

/// The calculators built into mopt-rs that have no electrons.
const NO_ELECTRONS: &[&str] = &[
    "gfnff",
    "lj",
    "emt",
    "eam",
    "meam",
    "tersoff",
    "muller_brown",
];

/// The descriptors of `sys` from its three systems and the EEQ-BC charges.
fn assemble(
    sys: &MolecularSystem,
    neutral: DescriptorSystem,
    minus: DescriptorSystem,
    plus: DescriptorSystem,
    eeqbc: Found<Vec<f64>>,
) -> Descriptors {
    let o = neutral.orbitals.clone();
    let populations = o
        .as_ref()
        .map_err(Clone::clone)
        .and_then(mulliken_populations);
    let reference = o
        .as_ref()
        .map_err(Clone::clone)
        .and_then(|o| reference_electrons(o, sys));
    let mulliken = match (&reference, &populations) {
        (Ok(z), Ok(p)) => charges(z, p),
        (Err(e), _) | (_, Err(e)) => Err(e.clone()),
    };
    let lowdin = match (&reference, &o) {
        (Ok(z), Ok(o)) => lowdin_populations(o)
            .map_err(|e| e.to_string())
            .and_then(|p| charges(z, &p)),
        (Err(e), _) | (_, Err(e)) => Err(e.clone()),
    };
    let fukui = fukui_of(&populations, &minus, &plus);
    let global = match (&minus.energy, &neutral.energy, &plus.energy) {
        (Ok(m), Ok(n), Ok(p)) => Ok(GlobalDescriptors::from_energies(*m, *n, *p)),
        (Err(e), _, _) => Err(format!("N - 1: {e}")),
        (_, _, Err(e)) => Err(format!("N + 1: {e}")),
        (_, Err(e), _) => Err(e.clone()),
    };
    Descriptors {
        symbols: sys
            .elements
            .iter()
            .map(|e| e.symbol().to_string())
            .collect(),
        frontier: o.as_ref().map(Orbitals::frontier).map_err(Clone::clone),
        bonds: o.as_ref().map_err(Clone::clone).and_then(|o| {
            if o.atom_of_ao.is_none() {
                return Err(
                    "the calculator does not say which atom each atomic orbital is on".to_string(),
                );
            }
            bond_orders(o, BOND_ORDER_THRESHOLD).map_err(|e| e.to_string())
        }),
        mulliken,
        lowdin,
        eeqbc,
        fukui,
        global,
        systems: [minus, neutral, plus],
    }
}

/// One system read from the Molden or fchk file `path` at the structure `sys` (its state that
/// of the system); `electrons` the number its orbitals must hold.
fn file_system(path: &Path, sys: &MolecularSystem, electrons: Option<f64>) -> DescriptorSystem {
    use crate::io::wavefunction_files::{first_wavefunction, orbitals_of};
    let what = path.display().to_string();
    let read = std::fs::read_to_string(path)
        .map_err(|e| format!("{what}: {e}"))
        .and_then(|text| first_wavefunction(&text, &what).map_err(|e| e.to_string()))
        .and_then(|wf| {
            let n = wf.electrons(None);
            match electrons {
                Some(want) if (n - want).abs() > 1e-6 => Err(format!(
                    "{what}: its orbitals hold {n} electrons, this system has {want}"
                )),
                _ => Ok(wf),
            }
        })
        .and_then(|wf| orbitals_of(&wf, sys, &what).map_err(|e| e.to_string()));
    match read {
        Ok(f) => DescriptorSystem {
            state: sys.spin_charge,
            calculator: format!("the {} file {what}", f.kind),
            energy: f
                .energy
                .ok_or_else(|| format!("{what} gives no total energy (a Molden file has none)")),
            orbitals: Ok(f.orbitals),
        },
        Err(why) => DescriptorSystem {
            state: sys.spin_charge,
            calculator: what,
            energy: Err(why.clone()),
            orbitals: Err(why),
        },
    }
}

/// The descriptors of `sys` (the structure of the file `n`, [`crate::io::wavefunction_files::
/// structure_of`]) from the Molden or fchk files of `N` and, where given, of `N - 1` (`minus`)
/// and `N + 1` (`plus`) at the same structure (module documentation).
pub fn descriptors_from_files(
    sys: &MolecularSystem,
    n: &Path,
    minus: Option<&Path>,
    plus: Option<&Path>,
) -> MoptResult<Descriptors> {
    if sys.has_pbc() {
        return Err(MoptError::unsupported(
            "the electronic descriptors are those of a molecule (no periodic cell)",
        ));
    }
    let neutral = file_system(n, sys, None);
    let electrons = match &neutral.orbitals {
        Ok(o) => Some(match (&o.spinors, &o.beta) {
            (Some(s), _) => s.occupations.iter().sum::<f64>(),
            (None, Some(b)) => o.alpha.occupations.iter().chain(&b.occupations).sum(),
            (None, None) => o.alpha.occupations.iter().sum(),
        }),
        Err(e) => return Err(MoptError::parse(format!("the electronic descriptors: {e}"))),
    };
    let ion = |path: Option<&Path>, extra: i32, flag: &str| {
        let mut s = sys.clone();
        s.spin_charge = ion_state(sys.spin_charge, extra);
        match path {
            Some(p) => file_system(p, &s, electrons.map(|e| e + f64::from(extra))),
            None => {
                let why = format!(
                    "no file of N {} 1 ({flag})",
                    if extra < 0 { '-' } else { '+' }
                );
                DescriptorSystem {
                    state: s.spin_charge,
                    calculator: "none".into(),
                    energy: Err(why.clone()),
                    orbitals: Err(why),
                }
            }
        }
    };
    let (m, p) = (ion(minus, -1, "-wfn_minus"), ion(plus, 1, "-wfn_plus"));
    Ok(assemble(
        sys,
        neutral,
        m,
        p,
        Err("EEQ-BC charges are those of the basis of the built-in g-xTB".to_string()),
    ))
}

fn cell(v: &Found<Vec<f64>>, k: usize) -> String {
    v.as_ref()
        .ok()
        .and_then(|v| v.get(k))
        .map_or_else(String::new, |x| format!("{x:.8}"))
}

/// The lines of the log.
pub fn descriptor_lines(d: &Descriptors) -> Vec<String> {
    let ev = Units::HARTREE_TO_EV;
    let state = |k: usize| {
        let s = &d.systems[k];
        format!(
            "charge {} multiplicity {}, {}: {}",
            s.state.charge,
            s.state.multiplicity,
            s.calculator,
            match &s.energy {
                Ok(e) => format!("{e:.10} Hartree"),
                Err(why) => format!("no energy ({why})"),
            }
        )
    };
    let mut lines = vec![
        "Electronic descriptors".to_string(),
        format!("  N    : {}", state(1)),
        format!("  N - 1: {}", state(0)),
        format!("  N + 1: {}", state(2)),
    ];
    if let Ok((Some(h), Some(l))) = d.frontier {
        lines.push(format!(
            "  HOMO {:.6} eV, LUMO {:.6} eV, gap {:.6} eV",
            h * ev,
            l * ev,
            (l - h) * ev
        ));
    }
    if let Ok(g) = &d.global {
        lines.push(format!(
            "  IP {:.6} eV, EA {:.6} eV, mu {:.6} eV, eta {:.6} eV, omega {:.6} eV",
            g.ionization_potential * ev,
            g.electron_affinity * ev,
            g.chemical_potential * ev,
            g.hardness * ev,
            g.electrophilicity * ev
        ));
    }
    lines.push(
        "  atom        Mulliken    Loewdin     EEQ-BC      f+          f-          f0          dual"
            .to_string(),
    );
    let fukui = |k: usize, f: fn(&CondensedFukui) -> f64| {
        d.fukui
            .as_ref()
            .ok()
            .and_then(|v| v.get(k))
            .map_or_else(|| format!("{:>11}", "-"), |x| format!("{:>11.6}", f(x)))
    };
    let value = |v: &Found<Vec<f64>>, k: usize| {
        v.as_ref()
            .ok()
            .and_then(|v| v.get(k))
            .map_or_else(|| format!("{:>11}", "-"), |x| format!("{x:>11.6}"))
    };
    for (k, s) in d.symbols.iter().enumerate() {
        lines.push(format!(
            "  {:>4} {:<3} {} {} {} {} {} {} {}",
            k + 1,
            s,
            value(&d.mulliken, k),
            value(&d.lowdin, k),
            value(&d.eeqbc, k),
            fukui(k, |f| f.plus),
            fukui(k, |f| f.minus),
            fukui(k, |f| f.zero),
            fukui(k, |f| f.dual)
        ));
    }
    if let Ok(bonds) = &d.bonds {
        lines.push(format!(
            "  bond orders (pairs with one of at least {BOND_ORDER_THRESHOLD}): Mayer, Wiberg \
             (Loewdin basis)"
        ));
        for b in bonds {
            lines.push(format!(
                "  {:>4} {:<3} {:>4} {:<3} {:>9.4} {:>9.4}",
                b.a + 1,
                d.symbols[b.a],
                b.b + 1,
                d.symbols[b.b],
                b.mayer,
                b.wiberg
            ));
        }
    }
    for why in d.missing() {
        lines.push(format!("  not computed: {why}"));
    }
    lines
}

/// Write the files of `d` into `dir` and its lines to `log` (module documentation).
pub fn write_descriptors(d: &Descriptors, dir: &Path, log: &Logger) -> MoptResult<()> {
    let ev = Units::HARTREE_TO_EV;
    let mut global = String::from("quantity,hartree,ev\n");
    let mut row = |name: &str, v: Option<f64>| {
        if let Some(v) = v {
            let _ = writeln!(global, "{name},{v:.12},{:.10}", v * ev);
        }
    };
    row("energy_N", d.systems[1].energy.as_ref().ok().copied());
    row(
        "energy_N_minus_1",
        d.systems[0].energy.as_ref().ok().copied(),
    );
    row(
        "energy_N_plus_1",
        d.systems[2].energy.as_ref().ok().copied(),
    );
    let (homo, lumo) = d.frontier.clone().unwrap_or((None, None));
    row("homo", homo);
    row("lumo", lumo);
    row("gap", homo.zip(lumo).map(|(h, l)| l - h));
    if let Ok(g) = &d.global {
        row("ionization_potential", Some(g.ionization_potential));
        row("electron_affinity", Some(g.electron_affinity));
        row("chemical_potential", Some(g.chemical_potential));
        row("hardness", Some(g.hardness));
        row("electrophilicity", Some(g.electrophilicity));
    }
    std::fs::write(dir.join("descriptors_global.csv"), global)?;
    let mut atoms = String::from("atom,element,mulliken,lowdin,eeqbc,f_plus,f_minus,f_zero,dual\n");
    for (k, s) in d.symbols.iter().enumerate() {
        let f = d.fukui.as_ref().ok().and_then(|v| v.get(k));
        let fk =
            |g: fn(&CondensedFukui) -> f64| f.map_or_else(String::new, |x| format!("{:.8}", g(x)));
        let _ = writeln!(
            atoms,
            "{},{s},{},{},{},{},{},{},{}",
            k + 1,
            cell(&d.mulliken, k),
            cell(&d.lowdin, k),
            cell(&d.eeqbc, k),
            fk(|x| x.plus),
            fk(|x| x.minus),
            fk(|x| x.zero),
            fk(|x| x.dual)
        );
    }
    std::fs::write(dir.join("descriptors_atoms.csv"), atoms)?;
    if let Ok(bonds) = &d.bonds {
        let mut text = String::from("atom_a,element_a,atom_b,element_b,mayer,wiberg\n");
        for b in bonds {
            let _ = writeln!(
                text,
                "{},{},{},{},{:.8},{:.8}",
                b.a + 1,
                d.symbols[b.a],
                b.b + 1,
                d.symbols[b.b],
                b.mayer,
                b.wiberg
            );
        }
        std::fs::write(dir.join("descriptors_bonds.csv"), text)?;
    }
    let missing = d.missing();
    if !missing.is_empty() {
        std::fs::write(
            dir.join("descriptors_missing.txt"),
            missing.join("\n") + "\n",
        )?;
    }
    for line in descriptor_lines(d) {
        log.info(&line);
    }
    Ok(())
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;
    use crate::domain::{positions, Angstrom, Element};

    fn formaldehyde() -> MolecularSystem {
        MolecularSystem::new(
            vec![Element::C, Element::O, Element::H, Element::H],
            &positions::<Angstrom>(&[
                [0.0, 0.0, 0.0],
                [0.0, 0.0, 1.21],
                [0.0, 0.94, -0.58],
                [0.0, -0.94, -0.58],
            ]),
            SpinCharge::new(0, 1),
            None,
        )
        .unwrap()
    }

    /// Formaldehyde with g-xTB: a C=O double bond and two C-H single bonds by both bond orders,
    /// charges that sum to the charge, Fukui functions that sum to one electron, the
    /// electrophilic carbon (f+ larger on C than on the hydrogen atoms), a positive hardness;
    /// the doublet ions; the same with the generalized reference, without bond orders.
    #[test]
    fn the_descriptors_of_formaldehyde() {
        let registry = CalculatorRegistry::native();
        let sys = formaldehyde();
        let d = descriptors(&registry, "gxtb", &CalculatorOptions::default(), &sys).unwrap();
        // The numbers, for the documentation (`--nocapture`).
        for line in descriptor_lines(&d) {
            println!("{line}");
        }
        assert!(d.missing().is_empty(), "{:?}", d.missing());
        assert_eq!(d.systems[0].state, SpinCharge::new(1, 2));
        assert_eq!(d.systems[2].state, SpinCharge::new(-1, 2));
        let bonds = d.bonds.as_ref().unwrap();
        let co = bonds.iter().find(|b| (b.a, b.b) == (0, 1)).unwrap();
        assert!(co.mayer > 1.6 && co.mayer < 2.4, "{co:?}");
        assert!(co.wiberg > 1.6 && co.wiberg < 2.4, "{co:?}");
        let ch = bonds.iter().find(|b| (b.a, b.b) == (0, 2)).unwrap();
        assert!(ch.mayer > 0.7 && ch.mayer < 1.2, "{ch:?}");
        for q in [&d.mulliken, &d.lowdin, &d.eeqbc] {
            assert!(
                q.as_ref().unwrap().iter().sum::<f64>().abs() < 1e-6,
                "{q:?}"
            );
        }
        let fukui = d.fukui.as_ref().unwrap();
        let plus: f64 = fukui.iter().map(|f| f.plus).sum();
        let minus: f64 = fukui.iter().map(|f| f.minus).sum();
        assert!((plus - 1.0).abs() < 1e-6 && (minus - 1.0).abs() < 1e-6);
        assert!(fukui[0].plus > fukui[2].plus, "{fukui:?}");
        let g = d.global.as_ref().unwrap();
        assert!(g.ionization_potential > 0.2 && g.hardness > 0.1, "{g:?}");
        let (h, l) = d.frontier.clone().unwrap();
        assert!(h.unwrap() < l.unwrap());
        // The files.
        let dir = std::env::temp_dir().join(format!("mopt_descriptors_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        write_descriptors(&d, &dir, &Logger::silent()).unwrap();
        let atoms = std::fs::read_to_string(dir.join("descriptors_atoms.csv")).unwrap();
        assert_eq!(atoms.lines().count(), 5);
        assert!(atoms.starts_with("atom,element,mulliken,lowdin,eeqbc,f_plus,"));
        let global = std::fs::read_to_string(dir.join("descriptors_global.csv")).unwrap();
        assert!(global.contains("\nhardness,") && global.contains("\nelectrophilicity,"));
        assert!(std::fs::read_to_string(dir.join("descriptors_bonds.csv"))
            .unwrap()
            .contains("\n1,C,2,O,"));
        assert!(!dir.join("descriptors_missing.txt").exists());
        let _ = std::fs::remove_dir_all(&dir);
        // The generalized reference: no bond orders, the rest; rgxtb takes the ions to U.
        let gd = descriptors(&registry, "ggxtb", &CalculatorOptions::default(), &sys).unwrap();
        assert!(gd.bonds.unwrap_err().contains("spinors"));
        assert!(gd.lowdin.unwrap().iter().sum::<f64>().abs() < 1e-6);
        let rd = descriptors(&registry, "rgxtb", &CalculatorOptions::default(), &sys).unwrap();
        assert!(rd.missing().is_empty(), "{:?}", rd.missing());
    }

    /// Another calculator with orbitals (the built-in GFN1-xTB: a valence basis, so the
    /// charges take the electrons outside the noble-gas cores): everything but the EEQ-BC
    /// charges, which are g-xTB's own. A force field has no electronic structure and GFN0-xTB is
    /// not self-consistent: neither gives ionization potentials and electron affinities from
    /// its energies of the ions (2.4.1; they gave 42 and 52 eV for water), GFN0-xTB gives the
    /// rest.
    #[test]
    fn other_calculators_give_what_they_can() {
        let registry = CalculatorRegistry::native();
        let sys = formaldehyde();
        let d = descriptors(&registry, "gfn1xtb", &CalculatorOptions::default(), &sys).unwrap();
        let missing = d.missing();
        assert_eq!(missing.len(), 1, "{missing:?}");
        assert!(missing[0].starts_with("EEQ-BC charges"));
        assert!(d.mulliken.as_ref().unwrap().iter().sum::<f64>().abs() < 1e-6);
        let co = d
            .bonds
            .as_ref()
            .unwrap()
            .iter()
            .find(|b| (b.a, b.b) == (0, 1))
            .copied();
        assert!(co.is_some_and(|b| b.mayer > 1.5), "{co:?}");
        assert!(d.global.is_ok(), "{:?}", d.global);
        let ff = descriptors(&registry, "gfnff", &CalculatorOptions::default(), &sys).unwrap();
        assert!(ff.frontier.is_err() && ff.mulliken.is_err() && ff.fukui.is_err());
        assert!(
            ff.global
                .as_ref()
                .is_err_and(|e| e.contains("no electronic structure")),
            "{:?}",
            ff.global
        );
        let g0 = descriptors(&registry, "gfn0xtb", &CalculatorOptions::default(), &sys).unwrap();
        assert!(
            g0.global
                .as_ref()
                .is_err_and(|e| e.contains("not self-consistent")),
            "{:?}",
            g0.global
        );
        assert!(
            g0.fukui.is_ok() && g0.mulliken.is_ok(),
            "{:?}",
            g0.missing()
        );
    }

    #[test]
    fn the_states_of_the_ions_and_the_electrons_of_the_atoms() {
        assert_eq!(ion_state(SpinCharge::new(0, 1), 1), SpinCharge::new(-1, 2));
        assert_eq!(ion_state(SpinCharge::new(0, 2), -1), SpinCharge::new(1, 1));
        assert_eq!(ion_state(SpinCharge::new(0, 3), 1), SpinCharge::new(-1, 2));
        // Water: all 10 electrons, or the 8 outside the 1s core of oxygen.
        let water = MolecularSystem::new(
            vec![Element::O, Element::H, Element::H],
            &positions::<Angstrom>(&[[0.0, 0.0, 0.0], [0.96, 0.0, 0.0], [-0.24, 0.93, 0.0]]),
            SpinCharge::default(),
            None,
        )
        .unwrap();
        let of = |electrons: usize| {
            let n = electrons.div_ceil(2);
            let set = crate::domain::OrbitalSet::new(
                faer::Mat::identity(7, 7),
                vec![0.0; 7],
                (0..7).map(|k| if k < n { 2.0 } else { 0.0 }).collect(),
            )
            .unwrap();
            Orbitals::new(faer::Mat::identity(7, 7), set, None).unwrap()
        };
        assert_eq!(
            reference_electrons(&of(10), &water).unwrap(),
            vec![8.0, 1.0, 1.0]
        );
        assert_eq!(
            reference_electrons(&of(8), &water).unwrap(),
            vec![6.0, 1.0, 1.0]
        );
        assert!(reference_electrons(&of(6), &water).is_err());
    }
}

//! Model substituents: atoms of an element with a few parameters of their own.
//!
//! In a model ligand every substituent `R` of the donor atom (the phenyl groups of PPh3) is
//! replaced by one atom with one valence electron, whose parameters are fitted so that the
//! frontier orbitals of the model are those of the real ligand: the frontier-orbital-consistent
//! quantum capping potential (S. Sakaki, Y. Ohnishi, H. Sato, Chem. Rec. 2010, 10, 29,
//! doi:10.1002/tcr.200900019), carried over to the Hamiltonian of g-xTB. The atom keeps the basis
//! of its element (hydrogen); what is free is linear or nearly linear in the one-electron matrix:
//!
//! - `level`: a shift of the self-energies of its shells (`se_l`, Hartree);
//! - `potential`: a shift of its first-order potential (`mu0_l`, Hartree; its charge);
//! - `sigma`, `pi`: factors of its diatomic-frame scales (the resonance with its neighbours; `pi`
//!   acts only where the element has a p shell);
//! - `acp`: shifts of the weights of its atomic correction potentials (Hartree), projectors at
//!   the atom of the angular momenta of [`GxtbParams::acp_l`] on the orbitals of its neighbours;
//! - `repulsion`: a factor of its effective nuclear charge in the repulsion.
//!
//! With every parameter at its neutral value the atom is the element. The parameters enter
//! through the accessors of [`GxtbParams`] alone, as a further kind of atom ([`FIRST_KIND`]), so
//! that energies, gradients, Hessians, responses and stabilities of every reference (R, U, RO, G)
//! are those of the same code. They do not touch the basis functions: the overlap does not
//! depend on them, and `dH/dp` ([`super::cap_response`]) is a one-electron matrix.
//!
//! MultiOptPy: no counterpart (new in mopt-rs 2.6.0).
//!
//! This file is part of mopt-rs.
//! Copyright (C) 2023-2026 ss0832
//! SPDX-License-Identifier: GPL-3.0-or-later

use std::path::Path;

use super::params::{GxtbParams, MAX_Z};
use crate::core_infra::arg_parser::parse_atom_list;
use crate::core_infra::json::JsonValue;
use crate::domain::Element;
use crate::error::{MoptError, MoptResult};

/// The number that stands for the first kind of model substituent among the atomic numbers.
pub const FIRST_KIND: u8 = 200;

/// Kinds of model substituents in one calculation at most.
pub const MAX_KINDS: usize = (u8::MAX - FIRST_KIND) as usize + 1;

/// Projectors of the atomic correction potentials of an atom.
pub const PROJECTORS: usize = 4;

/// One parameter of a model substituent.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum CapParameter {
    /// The shift of the self-energies (Hartree).
    Level,
    /// The shift of the first-order potential (Hartree).
    Potential,
    /// The factor of the sigma scale of the diatomic frame.
    Sigma,
    /// The factor of the pi scale of the diatomic frame.
    Pi,
    /// The shift of the weight of a projector of the atomic correction potential (Hartree).
    Acp(usize),
    /// The factor of the effective nuclear charge of the repulsion.
    Repulsion,
}

impl CapParameter {
    /// Every parameter, in the order of the files.
    pub const ALL: [Self; 5 + PROJECTORS] = [
        Self::Level,
        Self::Potential,
        Self::Sigma,
        Self::Pi,
        Self::Acp(0),
        Self::Acp(1),
        Self::Acp(2),
        Self::Acp(3),
        Self::Repulsion,
    ];

    /// The name in files and options.
    pub fn name(self) -> &'static str {
        match self {
            Self::Level => "level",
            Self::Potential => "potential",
            Self::Sigma => "sigma",
            Self::Pi => "pi",
            Self::Acp(0) => "acp1",
            Self::Acp(1) => "acp2",
            Self::Acp(2) => "acp3",
            Self::Acp(_) => "acp4",
            Self::Repulsion => "repulsion",
        }
    }

    /// The parameter called `name`.
    pub fn named(name: &str) -> MoptResult<Self> {
        Self::ALL
            .into_iter()
            .find(|p| p.name().eq_ignore_ascii_case(name.trim()))
            .ok_or_else(|| {
                MoptError::parse(format!(
                    "'{name}' is no parameter of a model substituent; there are {}",
                    Self::ALL.map(Self::name).join(", ")
                ))
            })
    }

    /// The value at which the atom is the element.
    pub fn neutral(self) -> f64 {
        match self {
            Self::Sigma | Self::Pi | Self::Repulsion => 1.0,
            _ => 0.0,
        }
    }
}

/// The parameters of one kind of model substituent.
#[derive(Debug, Clone, PartialEq)]
pub struct Cap {
    /// What it stands for, in outputs (`Ph`).
    pub name: String,
    /// The atomic number of the element whose basis and other parameters it has.
    pub base: u8,
    values: [f64; 5 + PROJECTORS],
}

fn slot(p: CapParameter) -> usize {
    match p {
        CapParameter::Level => 0,
        CapParameter::Potential => 1,
        CapParameter::Sigma => 2,
        CapParameter::Pi => 3,
        CapParameter::Acp(k) => 4 + k.min(PROJECTORS - 1),
        CapParameter::Repulsion => 4 + PROJECTORS,
    }
}

impl Cap {
    /// The element `base` itself, called `name`.
    pub fn neutral(name: &str, base: u8) -> MoptResult<Self> {
        if !(1..=MAX_Z).contains(&base) {
            return Err(MoptError::config(format!(
                "a model substituent has the basis of an element of Z = 1 to {MAX_Z}, not {base}"
            )));
        }
        Ok(Self {
            name: name.to_string(),
            base,
            values: CapParameter::ALL.map(CapParameter::neutral),
        })
    }

    /// The value of a parameter.
    pub fn get(&self, p: CapParameter) -> f64 {
        self.values[slot(p)]
    }

    /// Set a parameter; the factors are positive.
    pub fn set(&mut self, p: CapParameter, value: f64) -> MoptResult<()> {
        if !value.is_finite() || (p.neutral() > 0.0 && value <= 0.0) {
            return Err(MoptError::config(format!(
                "model substituent {}: {} = {value} ({})",
                self.name,
                p.name(),
                if p.neutral() > 0.0 {
                    "a factor above 0"
                } else {
                    "a finite number in Hartree"
                }
            )));
        }
        self.values[slot(p)] = value;
        Ok(())
    }

    /// The parameters in a file: `{"name": "Ph", "element": "H", "parameters": {"level": -0.02}}`
    /// (parameters that are not there are neutral; other keys of the object are left alone).
    pub fn from_json(text: &str) -> MoptResult<Self> {
        let v = JsonValue::parse(text)?;
        let name = v.get("name").and_then(JsonValue::as_str).unwrap_or("R");
        let element = v.get("element").and_then(JsonValue::as_str).unwrap_or("H");
        let mut out = Self::neutral(name, Element::parse_token(element)?.atomic_number())?;
        let Some(parameters) = v.get("parameters").and_then(JsonValue::as_object) else {
            return Err(MoptError::parse(
                "a file of a model substituent has the object \"parameters\"",
            ));
        };
        for (key, value) in parameters {
            let x = value.as_f64().ok_or_else(|| {
                MoptError::parse(format!("model substituent {name}: {key} is no number"))
            })?;
            out.set(CapParameter::named(key)?, x)?;
        }
        Ok(out)
    }

    /// The parameters `key=value,key=value`.
    fn from_text(text: &str) -> MoptResult<Self> {
        let mut out = Self::neutral("R", 1)?;
        for item in text.split(',').map(str::trim).filter(|s| !s.is_empty()) {
            let (key, value) = item.split_once('=').ok_or_else(|| {
                MoptError::parse(format!(
                    "'{item}': a parameter of a model substituent is written key=value"
                ))
            })?;
            let x = value.trim().parse().map_err(|_| {
                MoptError::parse(format!("model substituent: {key}={value} is no number"))
            })?;
            out.set(CapParameter::named(key)?, x)?;
        }
        Ok(out)
    }

    /// Whether every parameter is that of the element.
    pub fn is_neutral(&self) -> bool {
        CapParameter::ALL
            .into_iter()
            .all(|p| self.get(p) == p.neutral())
    }
}

/// The model substituents of a structure: their kinds and which atoms they are.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct Caps {
    kinds: Vec<Cap>,
    /// `(atom, kind)`, sorted by the atom (0-based).
    atoms: Vec<(usize, usize)>,
}

impl Caps {
    /// None.
    pub fn none() -> Self {
        Self::default()
    }

    /// `ATOMS@FILE.json` or `ATOMS@key=value,...` (1-based atoms), separated by `;`.
    pub fn parse(text: &str) -> MoptResult<Self> {
        let mut out = Self::none();
        for item in text.split(';').map(str::trim).filter(|s| !s.is_empty()) {
            let (atoms, what) = item.split_once('@').ok_or_else(|| {
                MoptError::parse(format!(
                    "caps: '{item}' is not ATOMS@FILE.json or ATOMS@key=value,..."
                ))
            })?;
            let atoms = parse_atom_list("caps", atoms, None)?;
            let cap = if what.contains('=') {
                Cap::from_text(what)?
            } else {
                let path = Path::new(what.trim());
                let text = std::fs::read_to_string(path)
                    .map_err(|e| MoptError::from(e).context(format!("caps: {}", path.display())))?;
                Cap::from_json(&text)?
            };
            out.add(cap, &atoms)?;
        }
        Ok(out)
    }

    /// Add a kind with its atoms (0-based).
    pub fn add(&mut self, cap: Cap, atoms: &[usize]) -> MoptResult<usize> {
        if self.kinds.len() == MAX_KINDS {
            return Err(MoptError::config(format!(
                "more than {MAX_KINDS} kinds of model substituents"
            )));
        }
        let kind = self.kinds.len();
        for &a in atoms {
            if self.atoms.iter().any(|&(b, _)| a == b) {
                return Err(MoptError::config(format!(
                    "atom {} is two model substituents ({} and another)",
                    a + 1,
                    cap.name
                )));
            }
            self.atoms.push((a, kind));
        }
        self.atoms.sort_unstable();
        self.kinds.push(cap);
        Ok(kind)
    }

    /// The kinds.
    pub fn kinds(&self) -> &[Cap] {
        &self.kinds
    }

    /// A kind to change.
    pub fn kind_mut(&mut self, kind: usize) -> Option<&mut Cap> {
        self.kinds.get_mut(kind)
    }

    /// The atoms with their kinds.
    pub fn atoms(&self) -> &[(usize, usize)] {
        &self.atoms
    }

    /// The model substituents of a part of the structure, its atoms `atoms` in this order.
    pub fn of_atoms(&self, atoms: &[usize]) -> MoptResult<Self> {
        let mut out = Self::none();
        for (kind, cap) in self.kinds.iter().enumerate() {
            let own: Vec<usize> = (0..atoms.len())
                .filter(|&i| self.atoms.contains(&(atoms[i], kind)))
                .collect();
            if !own.is_empty() {
                out.add(cap.clone(), &own)?;
            }
        }
        Ok(out)
    }

    /// Whether there is none.
    pub fn is_empty(&self) -> bool {
        self.atoms.is_empty()
    }

    /// The numbers of the atoms of a structure of the atomic numbers `elements`: that of the
    /// element, or [`FIRST_KIND`] and above for a model substituent. The atom of a model
    /// substituent has to be written as its element.
    pub fn numbers(&self, elements: &[u8]) -> MoptResult<Vec<u8>> {
        let mut out = elements.to_vec();
        for &(a, kind) in &self.atoms {
            let cap = &self.kinds[kind];
            match elements.get(a) {
                Some(&z) if z == cap.base => {
                    out[a] = FIRST_KIND + u8::try_from(kind).unwrap_or(u8::MAX - FIRST_KIND);
                }
                Some(&z) => {
                    return Err(MoptError::config(format!(
                        "atom {} is the model substituent {} and has to be the element of Z = {}, \
                         not Z = {z}",
                        a + 1,
                        cap.name,
                        cap.base
                    )))
                }
                None => {
                    return Err(MoptError::config(format!(
                        "the model substituent {} is atom {}, and there are {} atoms",
                        cap.name,
                        a + 1,
                        elements.len()
                    )))
                }
            }
        }
        Ok(out)
    }
}

/// The kind that the number `z` stands for.
pub(super) fn kind_of(z: u8) -> Option<usize> {
    z.checked_sub(FIRST_KIND).map(usize::from)
}

impl GxtbParams {
    /// The parameters with the model substituents `caps`.
    pub fn with_caps(caps: Caps) -> MoptResult<Self> {
        let mut own = Self::get()?.clone();
        own.caps = caps;
        Ok(own)
    }

    /// The model substituents.
    pub fn caps(&self) -> &Caps {
        &self.caps
    }

    /// The atomic number of the element of an atom of the number `z`.
    #[inline]
    pub fn element(&self, z: u8) -> u8 {
        self.cap(z).map_or(z, |c| c.base)
    }

    /// The model substituent of the number `z`.
    #[inline]
    pub fn cap(&self, z: u8) -> Option<&Cap> {
        kind_of(z).and_then(|k| self.caps.kinds.get(k))
    }

    /// The value of a parameter of an atom of the number `z`, the neutral one of an element.
    #[inline]
    pub(super) fn cap_value(&self, z: u8, p: CapParameter) -> f64 {
        self.cap(z).map_or(p.neutral(), |c| c.get(p))
    }
}

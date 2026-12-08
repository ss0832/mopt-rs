//! Fragments for the structure edits: a group with attachment ports (`[*:1]`, `[*:2]`, ... in
//! its SMILES), and the catalog of 182 fragments of the structure editor of mmff-rs 0.2.9
//! (`src/editing.rs`, `FragmentTemplate::BUILTIN_NAMES` and `builtin_smiles`; ss0832,
//! GPL-3.0-or-later): substituents with one port, linkers with two, the Ph-SMAP cage (three)
//! and tetrahedral hubs (four), with the same names and short names.
//!
//! A fragment is built in 3D from its SMILES by [`crate::build`] with every port atom `*` as a
//! carbon; the direction of a port is the direction from its atom to that carbon, so that it
//! follows the hybridization of the atom (mmff-rs derives it from the neighbours of the port
//! atom; the hand-made templates of mmff-rs for hydrogen, the halogens, methyl, ethyl,
//! tert-butyl, phenyl, methylene, ethylene and carbonyl are SMILES here like the others).
//!
//! MultiOptPy: no counterpart (new in mopt-rs).
//!
//! This file is part of mopt-rs.
//! Copyright (C) 2023-2026 ss0832
//! SPDX-License-Identifier: GPL-3.0-or-later

use crate::build::{embed_with, EmbedOptions};
use crate::error::ChemError;
use crate::geom::{sub, unit, V3};
use crate::mol::{BondOrder, CisTrans, Molecule, Tetrahedral};
use crate::smiles;

/// An attachment port of a fragment.
#[derive(Clone, Debug, PartialEq)]
pub struct Port {
    /// The label (`port1`, from `[*:1]`).
    pub label: String,
    /// The fragment atom that bonds to the host.
    pub atom: usize,
    /// The unit vector from that atom towards the host atom.
    pub direction: V3,
    /// The order of the bond to the host.
    pub order: BondOrder,
}

/// A fragment: its atoms (hydrogens included), coordinates (Angstrom) and ports.
#[derive(Clone, Debug, PartialEq)]
pub struct Fragment {
    /// The name.
    pub name: String,
    /// The atoms and bonds (no port atoms).
    pub molecule: Molecule,
    /// The coordinates (Angstrom).
    pub coords: Vec<V3>,
    /// The ports, by label.
    pub ports: Vec<Port>,
}

/// The names of the built-in fragments (182, those of mmff-rs 0.2.9).
pub const NAMES: [&str; 182] = [
    "hydrogen",
    "fluoro",
    "chloro",
    "bromo",
    "iodo",
    "hydroxy",
    "methoxy",
    "ethoxy",
    "n-propoxy",
    "isopropoxy",
    "amino",
    "methylamino",
    "dimethylamino",
    "cyano",
    "nitro",
    "formyl",
    "acetyl",
    "carboxyl",
    "methoxycarbonyl",
    "trifluoromethyl",
    "methyl",
    "ethyl",
    "n-propyl",
    "isopropyl",
    "n-butyl",
    "sec-butyl",
    "isobutyl",
    "tert-butyl",
    "n-pentyl",
    "neopentyl",
    "cyclopropyl",
    "cyclobutyl",
    "cyclopentyl",
    "cyclohexyl",
    "vinyl",
    "allyl",
    "ethynyl",
    "propargyl",
    "phenyl",
    "benzyl",
    "2-pyridyl",
    "3-pyridyl",
    "4-pyridyl",
    "2-thienyl",
    "3-thienyl",
    "2-furyl",
    "3-furyl",
    "mesyl",
    "tosyl",
    "sulfonamide",
    "phosphino",
    "dimethylphosphino",
    "diphenylphosphino",
    "methylene",
    "ethylene",
    "carbonyl",
    "propylene",
    "butylene",
    "pentamethylene",
    "hexamethylene",
    "difluoromethylene",
    "vinylene",
    "ethynylene",
    "butadiynylene",
    "phenylene",
    "1,3-phenylene",
    "1,2-phenylene",
    "biphenylene",
    "naphthalene-2,6-diyl",
    "pyridine-2,5-diyl",
    "pyrimidine-2,5-diyl",
    "thiophene-2,5-diyl",
    "furan-2,5-diyl",
    "tetrafluorophenylene",
    "cyclohexylene",
    "piperazine-1,4-diyl",
    "piperidine-1,4-diyl",
    "oxy",
    "thio",
    "imino",
    "disulfide",
    "peroxy",
    "azo",
    "sulfonyl-linker",
    "sulfinyl-linker",
    "dimethylsilylene",
    "methylenedioxy",
    "ethylenedioxy",
    "amide",
    "reverse-amide",
    "ester-linker",
    "carbamate",
    "urea-linker",
    "sulfonamide-linker",
    "difluoromethyl",
    "trichloromethyl",
    "trifluoromethoxy",
    "pentafluoroethyl",
    "chloromethyl",
    "bromomethyl",
    "hydroxymethyl",
    "aminomethyl",
    "cyanomethyl",
    "cyclopropylmethyl",
    "cyclohexylmethyl",
    "cycloheptyl",
    "cyclooctyl",
    "1-adamantyl",
    "but-3-enyl",
    "styryl",
    "phenylethynyl",
    "pentafluorophenyl",
    "1-naphthyl",
    "2-naphthyl",
    "phenoxy",
    "benzyloxy",
    "acetoxy",
    "acetamido",
    "formamido",
    "carbamoyl",
    "methylcarbamoyl",
    "dimethylcarbamoyl",
    "ureido",
    "amidino",
    "guanidino",
    "hydrazino",
    "azido",
    "isocyanato",
    "isothiocyanato",
    "thiocyanato",
    "thiol",
    "methylthio",
    "ethylthio",
    "phenylthio",
    "methylsulfinyl",
    "chlorosulfonyl",
    "trimethylsilyl",
    "dimethylphosphonate",
    "n-hexyl",
    "n-heptyl",
    "n-octyl",
    "2-methylbutyl",
    "3-methylbutyl",
    "tert-amyl",
    "cyclopropylcarbonyl",
    "cyclobutylmethyl",
    "cyclopentylmethyl",
    "cyclohex-1-enyl",
    "difluoromethoxy",
    "trichloromethoxy",
    "2,2,2-trifluoroethyl",
    "2-hydroxyethyl",
    "2-aminoethyl",
    "2-methoxyethyl",
    "ethoxycarbonyl",
    "tert-butoxycarbonyl",
    "ethylsulfonyl",
    "triflyl",
    "2-methylphenyl",
    "3-methylphenyl",
    "4-methylphenyl",
    "2-methoxyphenyl",
    "3-methoxyphenyl",
    "4-methoxyphenyl",
    "2-chlorophenyl",
    "3-chlorophenyl",
    "4-chlorophenyl",
    "2-pyrimidinyl",
    "heptamethylene",
    "octamethylene",
    "propynylene",
    "butadienylene",
    "oxalyl",
    "carbonate-linker",
    "pyrazine-2,5-diyl",
    "pyridazine-3,6-diyl",
    "thiophene-2,4-diyl",
    "furan-2,4-diyl",
    "smap-h",
    "ph-smap",
    "tetrahedral-carbon-hub",
    "tetrahedral-silicon-hub",
];

/// The SMILES with ports of a built-in fragment by name or short name (case does not
/// matter), as in mmff-rs.
pub fn builtin_smiles(name: &str) -> Option<&'static str> {
    Some(match name.trim().to_ascii_lowercase().as_str() {
        "h" | "hydrogen" => "[*:1][H]",
        "f" | "fluoro" | "fluorine" => "[*:1]F",
        "cl" | "chloro" | "chlorine" => "[*:1]Cl",
        "br" | "bromo" | "bromine" => "[*:1]Br",
        "i" | "iodo" | "iodine" => "[*:1]I",
        "methyl" | "me" => "[*:1]C",
        "ethyl" | "et" => "[*:1]CC",
        "tert-butyl" | "tert_butyl" | "tbu" => "[*:1]C(C)(C)C",
        "phenyl" | "ph" => "[*:1]c1ccccc1",
        "methylene" | "ch2" => "[*:1]C[*:2]",
        "ethylene" | "ch2ch2" => "[*:1]CC[*:2]",
        "carbonyl" | "co" => "[*:1]C(=O)[*:2]",
        "hydroxy" | "oh" => "[*:1]O",
        "methoxy" | "ome" => "[*:1]OC",
        "ethoxy" | "oet" => "[*:1]OCC",
        "n-propoxy" => "[*:1]OCCC",
        "isopropoxy" => "[*:1]OC(C)C",
        "amino" | "nh2" => "[*:1]N",
        "methylamino" => "[*:1]NC",
        "dimethylamino" | "nme2" => "[*:1]N(C)C",
        "cyano" | "cn" => "[*:1]C#N",
        "nitro" | "no2" => "[*:1][N+](=O)[O-]",
        "formyl" | "cho" => "[*:1]C=O",
        "acetyl" | "ac" => "[*:1]C(=O)C",
        "carboxyl" | "co2h" => "[*:1]C(=O)O",
        "methoxycarbonyl" | "co2me" => "[*:1]C(=O)OC",
        "trifluoromethyl" | "cf3" => "[*:1]C(F)(F)F",
        "n-propyl" | "propyl" => "[*:1]CCC",
        "isopropyl" | "ipr" => "[*:1]C(C)C",
        "n-butyl" => "[*:1]CCCC",
        "sec-butyl" => "[*:1]C(C)CC",
        "isobutyl" => "[*:1]CC(C)C",
        "n-pentyl" => "[*:1]CCCCC",
        "neopentyl" => "[*:1]CC(C)(C)C",
        "cyclopropyl" => "[*:1]C1CC1",
        "cyclobutyl" => "[*:1]C1CCC1",
        "cyclopentyl" => "[*:1]C1CCCC1",
        "cyclohexyl" => "[*:1]C1CCCCC1",
        "propylene" | "trimethylene" => "[*:1]CCC[*:2]",
        "butylene" | "tetramethylene" => "[*:1]CCCC[*:2]",
        "difluoromethylene" => "[*:1]C(F)(F)[*:2]",
        "pentamethylene" => "[*:1]CCCCC[*:2]",
        "hexamethylene" => "[*:1]CCCCCC[*:2]",
        "vinylene" => "[*:1]/C=C/[*:2]",
        "ethynylene" => "[*:1]C#C[*:2]",
        "butadiynylene" => "[*:1]C#CC#C[*:2]",
        "phenylene" | "1,4-phenylene" | "para-phenylene" => "[*:1]c1ccc([*:2])cc1",
        "1,3-phenylene" | "meta-phenylene" => "[*:1]c1cccc([*:2])c1",
        "1,2-phenylene" | "ortho-phenylene" => "[*:1]c1ccccc1[*:2]",
        "biphenylene" | "biphenyl-4,4-diyl" => "[*:1]c1ccc(cc1)-c1ccc([*:2])cc1",
        "naphthalene-2,6-diyl" => "[*:1]c1ccc2cc([*:2])ccc2c1",
        "pyridine-2,5-diyl" => "[*:1]c1ccc([*:2])nc1",
        "pyrimidine-2,5-diyl" => "[*:1]c1cnc([*:2])nc1",
        "thiophene-2,5-diyl" => "[*:1]c1ccc([*:2])s1",
        "furan-2,5-diyl" => "[*:1]c1ccc([*:2])o1",
        "tetrafluorophenylene" => "[*:1]c1c(F)c(F)c([*:2])c(F)c1F",
        "cyclohexylene" | "1,4-cyclohexylene" => "[*:1]C1CCC([*:2])CC1",
        "piperazine-1,4-diyl" => "[*:1]N1CCN([*:2])CC1",
        "piperidine-1,4-diyl" => "[*:1]N1CCC([*:2])CC1",
        "oxy" | "ether" => "[*:1]O[*:2]",
        "thio" | "thioether" => "[*:1]S[*:2]",
        "imino" | "azanediyl" => "[*:1]N[*:2]",
        "disulfide" => "[*:1]SS[*:2]",
        "peroxy" => "[*:1]OO[*:2]",
        "azo" | "diazenediyl" => "[*:1]/N=N/[*:2]",
        "sulfonyl-linker" => "[*:1]S(=O)(=O)[*:2]",
        "sulfinyl-linker" => "[*:1]S(=O)[*:2]",
        "dimethylsilylene" => "[*:1][Si](C)(C)[*:2]",
        "methylenedioxy" => "[*:1]OCO[*:2]",
        "ethylenedioxy" => "[*:1]OCCO[*:2]",
        "amide" | "carboxamido" => "[*:1]C(=O)N[*:2]",
        "reverse-amide" => "[*:1]NC(=O)[*:2]",
        "ester-linker" => "[*:1]C(=O)O[*:2]",
        "carbamate" => "[*:1]OC(=O)N[*:2]",
        "urea-linker" => "[*:1]NC(=O)N[*:2]",
        "sulfonamide-linker" => "[*:1]S(=O)(=O)N[*:2]",
        "vinyl" => "[*:1]C=C",
        "allyl" => "[*:1]CC=C",
        "ethynyl" => "[*:1]C#C",
        "propargyl" => "[*:1]CC#C",
        "benzyl" => "[*:1]Cc1ccccc1",
        "2-pyridyl" => "[*:1]c1ccccn1",
        "3-pyridyl" => "[*:1]c1cccnc1",
        "4-pyridyl" => "[*:1]c1ccncc1",
        "2-thienyl" => "[*:1]c1cccs1",
        "3-thienyl" => "[*:1]c1cscc1",
        "2-furyl" => "[*:1]c1ccco1",
        "3-furyl" => "[*:1]c1cocc1",
        "mesyl" => "[*:1]S(=O)(=O)C",
        "tosyl" => "[*:1]S(=O)(=O)c1ccc(C)cc1",
        "sulfonamide" | "so2nh2" => "[*:1]S(=O)(=O)N",
        "phosphino" | "ph2" => "[*:1]P",
        "dimethylphosphino" | "pme2" => "[*:1]P(C)C",
        "diphenylphosphino" | "pph2" => "[*:1]P(c1ccccc1)c1ccccc1",
        "difluoromethyl" | "chf2" => "[*:1]C(F)F",
        "trichloromethyl" | "ccl3" => "[*:1]C(Cl)(Cl)Cl",
        "trifluoromethoxy" | "ocf3" => "[*:1]OC(F)(F)F",
        "pentafluoroethyl" | "c2f5" => "[*:1]C(F)(F)C(F)(F)F",
        "chloromethyl" | "ch2cl" => "[*:1]CCl",
        "bromomethyl" | "ch2br" => "[*:1]CBr",
        "hydroxymethyl" | "ch2oh" => "[*:1]CO",
        "aminomethyl" | "ch2nh2" => "[*:1]CN",
        "cyanomethyl" | "ch2cn" => "[*:1]CC#N",
        "cyclopropylmethyl" => "[*:1]CC1CC1",
        "cyclohexylmethyl" => "[*:1]CC1CCCCC1",
        "cycloheptyl" => "[*:1]C1CCCCCC1",
        "cyclooctyl" => "[*:1]C1CCCCCCC1",
        "1-adamantyl" | "adamantyl" => "[*:1]C12CC3CC(CC(C3)C1)C2",
        "but-3-enyl" => "[*:1]CCC=C",
        "styryl" => "[*:1]C=Cc1ccccc1",
        "phenylethynyl" => "[*:1]C#Cc1ccccc1",
        "pentafluorophenyl" => "[*:1]c1c(F)c(F)c(F)c(F)c1F",
        "1-naphthyl" => "[*:1]c1cccc2ccccc12",
        "2-naphthyl" => "[*:1]c1ccc2ccccc2c1",
        "phenoxy" => "[*:1]Oc1ccccc1",
        "benzyloxy" => "[*:1]OCc1ccccc1",
        "acetoxy" => "[*:1]OC(=O)C",
        "acetamido" => "[*:1]NC(=O)C",
        "formamido" => "[*:1]NC=O",
        "carbamoyl" => "[*:1]C(=O)N",
        "methylcarbamoyl" => "[*:1]C(=O)NC",
        "dimethylcarbamoyl" => "[*:1]C(=O)N(C)C",
        "ureido" => "[*:1]NC(=O)N",
        "amidino" => "[*:1]C(=N)N",
        "guanidino" => "[*:1]NC(=N)N",
        "hydrazino" => "[*:1]NN",
        "azido" => "[*:1]N=[N+]=[N-]",
        "isocyanato" | "nco" => "[*:1]N=C=O",
        "isothiocyanato" | "ncs" => "[*:1]N=C=S",
        "thiocyanato" | "scn" => "[*:1]SC#N",
        "thiol" | "sh" => "[*:1]S",
        "methylthio" | "sme" => "[*:1]SC",
        "ethylthio" | "set" => "[*:1]SCC",
        "phenylthio" | "sph" => "[*:1]Sc1ccccc1",
        "methylsulfinyl" => "[*:1]S(=O)C",
        "chlorosulfonyl" | "so2cl" => "[*:1]S(=O)(=O)Cl",
        "trimethylsilyl" | "tms" => "[*:1][Si](C)(C)C",
        "dimethylphosphonate" => "[*:1]P(=O)(OC)OC",
        "n-hexyl" => "[*:1]CCCCCC",
        "n-heptyl" => "[*:1]CCCCCCC",
        "n-octyl" => "[*:1]CCCCCCCC",
        "2-methylbutyl" => "[*:1]CC(C)CC",
        "3-methylbutyl" => "[*:1]CCC(C)C",
        "tert-amyl" => "[*:1]C(C)(C)CC",
        "cyclopropylcarbonyl" => "[*:1]C(=O)C1CC1",
        "cyclobutylmethyl" => "[*:1]CC1CCC1",
        "cyclopentylmethyl" => "[*:1]CC1CCCC1",
        "cyclohex-1-enyl" => "[*:1]C1=CCCCC1",
        "difluoromethoxy" => "[*:1]OC(F)F",
        "trichloromethoxy" => "[*:1]OC(Cl)(Cl)Cl",
        "2,2,2-trifluoroethyl" => "[*:1]CC(F)(F)F",
        "2-hydroxyethyl" => "[*:1]CCO",
        "2-aminoethyl" => "[*:1]CCN",
        "2-methoxyethyl" => "[*:1]CCOC",
        "ethoxycarbonyl" => "[*:1]C(=O)OCC",
        "tert-butoxycarbonyl" | "boc" => "[*:1]C(=O)OC(C)(C)C",
        "ethylsulfonyl" => "[*:1]S(=O)(=O)CC",
        "triflyl" => "[*:1]S(=O)(=O)C(F)(F)F",
        "2-methylphenyl" | "o-tolyl" => "[*:1]c1ccccc1C",
        "3-methylphenyl" | "m-tolyl" => "[*:1]c1cccc(C)c1",
        "4-methylphenyl" | "p-tolyl" => "[*:1]c1ccc(C)cc1",
        "2-methoxyphenyl" => "[*:1]c1ccccc1OC",
        "3-methoxyphenyl" => "[*:1]c1cccc(OC)c1",
        "4-methoxyphenyl" => "[*:1]c1ccc(OC)cc1",
        "2-chlorophenyl" => "[*:1]c1ccccc1Cl",
        "3-chlorophenyl" => "[*:1]c1cccc(Cl)c1",
        "4-chlorophenyl" => "[*:1]c1ccc(Cl)cc1",
        "2-pyrimidinyl" => "[*:1]c1nccnc1",
        "heptamethylene" => "[*:1]CCCCCCC[*:2]",
        "octamethylene" => "[*:1]CCCCCCCC[*:2]",
        "propynylene" => "[*:1]CC#C[*:2]",
        "butadienylene" => "[*:1]C=CC=C[*:2]",
        "oxalyl" => "[*:1]C(=O)C(=O)[*:2]",
        "carbonate-linker" => "[*:1]OC(=O)O[*:2]",
        "pyrazine-2,5-diyl" => "[*:1]c1ncc([*:2])nc1",
        "pyridazine-3,6-diyl" => "[*:1]c1nncc([*:2])c1",
        "thiophene-2,4-diyl" => "[*:1]c1cc([*:2])cs1",
        "furan-2,4-diyl" => "[*:1]c1cc([*:2])co1",
        // Three ethylene bridges from the retained phosphorus to the silicon bridgehead
        // (Ph-SMAP: Ochida et al., Organometallics 2008, 27, 5494-5503).
        "smap-h" => "[*:1]CC[SiH](CC[*:2])CC[*:3]",
        "ph-smap" | "smap" => "[*:1]CC[Si](c1ccccc1)(CC[*:2])CC[*:3]",
        "tetrahedral-carbon-hub" => "[*:1]C([*:2])([*:3])[*:4]",
        "tetrahedral-silicon-hub" => "[*:1][Si]([*:2])([*:3])[*:4]",
        _ => return None,
    })
}

impl Fragment {
    /// A built-in fragment by name or short name.
    pub fn builtin(name: &str) -> Result<Self, ChemError> {
        let smiles = builtin_smiles(name)
            .ok_or_else(|| ChemError::Edit(format!("unknown fragment {name:?}")))?;
        let canonical = NAMES
            .iter()
            .find(|n| builtin_smiles(n) == Some(smiles))
            .copied()
            .unwrap_or(name);
        Self::from_smiles(canonical, smiles)
    }

    /// A built-in fragment by name, or a fragment from a SMILES with ports `[*:n]`.
    pub fn named_or_smiles(text: &str) -> Result<Self, ChemError> {
        if builtin_smiles(text).is_some() {
            return Self::builtin(text);
        }
        if text.contains('*') {
            return Self::from_smiles("custom", text);
        }
        Err(ChemError::Edit(format!(
            "{text:?} is neither a built-in fragment nor a SMILES with ports [*:n]"
        )))
    }

    /// A fragment from a SMILES whose port atoms are wildcards (`[*:1]`, `[*:2]`, ...; a
    /// wildcard without a class is numbered in its order), each with one bond.
    pub fn from_smiles(name: &str, text: &str) -> Result<Self, ChemError> {
        let mut mol = smiles::parse(text)?;
        let wild: Vec<usize> = (0..mol.atoms.len())
            .filter(|&i| mol.atoms[i].z == 0)
            .collect();
        if wild.is_empty() {
            return Err(ChemError::Edit(format!(
                "fragment {text:?} has no port (a wildcard such as [*:1])"
            )));
        }
        let adj = mol.adjacency();
        for &w in &wild {
            if adj[w].len() != 1 || mol.atoms[adj[w][0].0].z == 0 {
                return Err(ChemError::Edit(format!(
                    "every port of fragment {text:?} must have one bond to a fragment atom"
                )));
            }
        }
        // Build with the ports as carbons.
        for &w in &wild {
            mol.atoms[w].z = 6;
            mol.atoms[w].hydrogens = 0;
        }
        let built = embed_with(&mol, &EmbedOptions::default())?;
        let full = built.molecule;
        let x = built.coords;
        let n = full.atoms.len();
        let mut map = vec![None; n];
        let mut out = Molecule::new();
        let mut coords = Vec::new();
        for i in 0..n {
            if !wild.contains(&i) {
                map[i] = Some(out.add_atom(full.atoms[i].clone()));
                coords.push(x[i]);
            }
        }
        for b in &full.bonds {
            if let (Some(a), Some(c)) = (map[b.a], map[b.b]) {
                out.bonds.push(crate::mol::Bond { a, b: c, ..*b });
            }
        }
        let mut ports = Vec::new();
        for (k, &w) in wild.iter().enumerate() {
            let (atom, bond) = adj[w][0];
            let Some(inner) = map[atom] else {
                continue;
            };
            let label = match mol.atoms[w].map {
                0 => format!("port{}", k + 1),
                m => format!("port{m}"),
            };
            let order = match full.bonds[bond].order {
                BondOrder::Aromatic => BondOrder::Single,
                o => o,
            };
            ports.push(Port {
                label,
                atom: inner,
                direction: unit(sub(x[w], x[atom])).unwrap_or([1.0, 0.0, 0.0]),
                order,
            });
        }
        ports.sort_by(|a, b| a.label.cmp(&b.label));
        // Configurations that do not name a port atom.
        for t in &full.tetrahedral {
            if let Some(center) = map[t.center] {
                let nb = t.neighbors.map(|n| {
                    if n == crate::IMPLICIT {
                        Some(n)
                    } else {
                        map[n]
                    }
                });
                if let [Some(a), Some(b), Some(c), Some(d)] = nb {
                    out.tetrahedral.push(Tetrahedral {
                        center,
                        neighbors: [a, b, c, d],
                        clockwise: t.clockwise,
                    });
                }
            }
        }
        for c in &full.cis_trans {
            if let (Some(a), Some(b), Some(ra), Some(rb)) =
                (map[c.a], map[c.b], map[c.ref_a], map[c.ref_b])
            {
                out.cis_trans.push(CisTrans {
                    a,
                    b,
                    ref_a: ra,
                    ref_b: rb,
                    trans: c.trans,
                });
            }
        }
        Ok(Self {
            name: name.to_string(),
            molecule: out,
            coords,
            ports,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn catalog_has_every_name() {
        assert_eq!(NAMES.len(), 182);
        for n in NAMES {
            assert!(builtin_smiles(n).is_some(), "{n}");
        }
        let mut sorted = NAMES.to_vec();
        sorted.sort_unstable();
        sorted.dedup();
        assert_eq!(sorted.len(), 182);
    }

    #[test]
    fn every_fragment_builds() {
        for n in NAMES {
            let f = Fragment::builtin(n).unwrap_or_else(|e| panic!("{n}: {e}"));
            assert!(!f.ports.is_empty(), "{n}");
            assert!(f.ports.len() <= 4, "{n}");
            for p in &f.ports {
                assert!(p.atom < f.molecule.atoms.len());
                assert!((crate::geom::norm(p.direction) - 1.0).abs() < 1e-9);
            }
        }
    }
}

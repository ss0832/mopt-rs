//! One artificial force as a search makes it: a coordinate, its atoms, and a strength, with
//! the text and the JSON form that a task of a search keeps.
//!
//! **Experimental**, as [`super::artificial_force`]: the forces on angles, dihedral angles,
//! and out-of-plane coordinates are an extension by the author of mopt-rs, not a published
//! method.
//!
//! A [`Push`] is the small interface between a search that pushes the coordinates of a
//! structure one by one (as the AFIR pushes of Maeda et al., Chem. Rec. 2016, 16, 2232, on
//! distances) and the term [`ArtificialForce`]: [`Push::term`] builds the bias of a job,
//! [`Push::describe`] is the line of its task, and [`Push::to_json`] / [`Push::from_json`]
//! keep it in the parameters of the task, so that a restart builds the same term. What a
//! push takes from the structure it starts from (the distance of the minimum from the top of
//! the barrier, the reference of a dihedral) is written into it by [`Push::resolved`].
//!
//! MultiOptPy: no counterpart (new in mopt-rs).
//!
//! This file is part of mopt-rs.
//! Copyright (C) 2023-2026 ss0832
//! SPDX-License-Identifier: GPL-3.0-or-later

use std::collections::BTreeMap;

use super::artificial_force::{
    ArtificialForce, Calibration, ComponentSpec, ForceSpec, Kind, SpecStrength, Strength,
};
use crate::core_infra::json::JsonValue;
use crate::domain::{AtomId, MolecularSystem};
use crate::error::{MoptError, MoptResult};

/// The strength of a [`Push`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum PushStrength {
    /// `gamma` (kJ/mol): the barrier that the force just removes, for the model of the
    /// coordinate. Positive lowers the coordinate (pushes two fragments together, closes
    /// an angle, turns a dihedral in the negative sense, lowers a centre through its plane).
    Gamma(f64),
    /// `alpha` (Hartree per Bohr, per radian, or per unit of a coordination number), with
    /// the same sign rule.
    Alpha(f64),
}

/// One artificial force on one coordinate.
#[derive(Debug, Clone, PartialEq)]
pub struct Push {
    /// The coordinate.
    pub kind: Kind,
    /// Its groups of atoms (two fragments; three groups of an angle with the vertex second;
    /// four of a dihedral; the centre and its three neighbours of the out-of-plane kinds).
    pub groups: Vec<Vec<AtomId>>,
    /// The strength.
    pub strength: PushStrength,
    /// The distance of the minimum from the top of the barrier that `gamma` refers to (Bohr
    /// or radians): `alpha = (pi / 2) gamma / span`. `None`: the default of the kind (the
    /// argon pair for distances, the multiplicity for a dihedral, and for an angle and the
    /// out-of-plane kinds the distance of the start structure from the linear or the planar
    /// arrangement).
    pub span: Option<f64>,
    /// The multiplicity `n` of the torsion of a dihedral (`alpha = n gamma / 2`; 3 by
    /// default).
    pub multiplicity: Option<f64>,
    /// The reference of the turn of a dihedral (radians; `None`: the dihedral of the start
    /// structure).
    pub reference: Option<f64>,
}

impl Push {
    /// A push of the coordinate `kind` of `groups` with `strength` and every default.
    pub fn new(kind: Kind, groups: Vec<Vec<AtomId>>, strength: PushStrength) -> Self {
        Self {
            kind,
            groups,
            strength,
            span: None,
            multiplicity: None,
            reference: None,
        }
    }

    fn spec(&self) -> ForceSpec {
        let mut component = ComponentSpec::new(self.kind, self.groups.clone());
        component.strength = Some(match self.strength {
            PushStrength::Alpha(a) => SpecStrength::Alpha(a),
            PushStrength::Gamma(g) => SpecStrength::Gamma(
                g,
                self.span
                    .map(Calibration::Span)
                    .or(self.multiplicity.map(Calibration::Multiplicity)),
            ),
        });
        component.reference = self.reference;
        ForceSpec {
            name: "artificial_force",
            components: vec![component],
            norm: None,
            schedule: None,
        }
    }

    /// The bias term of the push for a job that starts from `start`.
    pub fn term(&self, start: &MolecularSystem) -> MoptResult<ArtificialForce> {
        self.spec().build(start)
    }

    /// The push with what [`Self::term`] would read from `start` written into it (the span
    /// of an angle or an out-of-plane coordinate, the reference of a dihedral): the form to
    /// keep in a task, which gives the same term from any structure.
    pub fn resolved(&self, start: &MolecularSystem) -> MoptResult<Self> {
        let term = self.term(start)?;
        let mut out = self.clone();
        if let Some(component) = term.bias().components().first() {
            if let Some(Strength::Gamma {
                calibration: Calibration::Span(span),
                ..
            }) = component.strength
            {
                out.span = Some(span);
            }
            if self.kind == Kind::Dihedral {
                out.reference = Some(component.reference);
            }
        }
        Ok(out)
    }

    /// A key of the push for the name of its task, e.g. `af:dihedral:3-1-2-6:+15`.
    pub fn key(&self) -> String {
        format!(
            "af:{}:{}:{}",
            self.kind.word(),
            self.atoms_text("-", "_"),
            match self.strength {
                PushStrength::Gamma(g) => format!("{g:+}"),
                PushStrength::Alpha(a) => format!("a{a:+}"),
            }
        )
    }

    /// The groups with their atoms counted from 1.
    fn atoms_text(&self, between_groups: &str, between_atoms: &str) -> String {
        self.groups
            .iter()
            .map(|g| {
                g.iter()
                    .map(|a| (a.index() + 1).to_string())
                    .collect::<Vec<_>>()
                    .join(between_atoms)
            })
            .collect::<Vec<_>>()
            .join(between_groups)
    }

    /// One line for the description of a task and the log, e.g. `artificial force on the
    /// dihedral 3 1 2 6 (15 kJ/mol, lowers it)`.
    pub fn describe(&self) -> String {
        let what = match self.kind {
            Kind::WeightedMean => "weighted mean distance of the fragments",
            Kind::Centroid => "distance of the centroids of",
            Kind::Pair => "distance of the atoms",
            Kind::Coordination => "coordination number of the fragments",
            Kind::Pairs => "atom pairs of the fragments",
            Kind::OutOfPlane => "height over the plane of its neighbours of the centre",
            Kind::OutOfPlaneAngle => "out-of-plane angle of the centre",
            Kind::Angle => "angle",
            Kind::Dihedral => "dihedral",
        };
        let (value, unit) = match self.strength {
            PushStrength::Gamma(g) => (g, "kJ/mol"),
            PushStrength::Alpha(a) => (a, "atomic units"),
        };
        format!(
            "artificial force on the {what} {} ({value} {unit}, {} it)",
            self.atoms_text(" ", ","),
            if value > 0.0 { "lowers" } else { "raises" }
        )
    }

    /// The push as the parameters of a task: `coordinate` (the word of the kind), `groups`
    /// (lists of atoms counted from 0, as the other parameters of tasks), `gamma_kj_mol` or
    /// `alpha`, and, where they are set, `span` and `reference` (Bohr or radians) and
    /// `multiplicity`.
    pub fn to_json(&self) -> JsonValue {
        let number = JsonValue::Number;
        let mut p = BTreeMap::new();
        p.insert(
            "coordinate".to_string(),
            JsonValue::String(self.kind.word().to_string()),
        );
        p.insert(
            "groups".to_string(),
            JsonValue::Array(
                self.groups
                    .iter()
                    .map(|g| JsonValue::Array(g.iter().map(|a| number(a.index() as f64)).collect()))
                    .collect(),
            ),
        );
        match self.strength {
            PushStrength::Gamma(g) => p.insert("gamma_kj_mol".to_string(), number(g)),
            PushStrength::Alpha(a) => p.insert("alpha".to_string(), number(a)),
        };
        for (key, value) in [
            ("span", self.span),
            ("multiplicity", self.multiplicity),
            ("reference", self.reference),
        ] {
            if let Some(v) = value {
                p.insert(key.to_string(), number(v));
            }
        }
        JsonValue::Object(p)
    }

    /// The push of the parameters `value` ([`Self::to_json`]); other keys are left alone.
    pub fn from_json(value: &JsonValue) -> MoptResult<Self> {
        let bad = |why: &str| MoptError::parse(format!("the parameters of a push: {why}"));
        let kind = value
            .get("coordinate")
            .and_then(JsonValue::as_str)
            .and_then(Kind::parse)
            .ok_or_else(|| bad("no coordinate (wmean, centroid, angle, dihedral, ...)"))?;
        let groups = value
            .get("groups")
            .and_then(JsonValue::as_array)
            .and_then(|groups| {
                groups
                    .iter()
                    .map(|g| {
                        g.as_array()?
                            .iter()
                            .map(|a| a.as_usize().map(AtomId::new))
                            .collect::<Option<Vec<AtomId>>>()
                    })
                    .collect::<Option<Vec<_>>>()
            })
            .ok_or_else(|| bad("no groups of atoms (lists of numbers from 0)"))?;
        let get = |key: &str| value.get(key).and_then(JsonValue::as_f64);
        let strength = match (get("gamma_kj_mol"), get("alpha")) {
            (Some(g), None) => PushStrength::Gamma(g),
            (None, Some(a)) => PushStrength::Alpha(a),
            _ => return Err(bad("one of gamma_kj_mol and alpha")),
        };
        let push = Self {
            kind,
            groups,
            strength,
            span: get("span"),
            multiplicity: get("multiplicity"),
            reference: get("reference"),
        };
        push.spec().validate()?;
        Ok(push)
    }
}

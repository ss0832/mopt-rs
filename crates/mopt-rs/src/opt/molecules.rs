//! Steps and Hessian updates of a structure of several molecules, each in its own frame.
//!
//! A molecule that is far from the others turns almost freely. In Cartesian coordinates that is
//! a problem for a quasi-Newton method: a step `s` along the tangent of a rotation makes every
//! bond of the molecule longer by about `s^2 / 2r`, and the change of the gradient over the step
//! couples the rotation to the stretch. The update takes the coupling for curvature, and later
//! steps press the bond together (measured with separated H2 and CO: bonds of 0.40 and 0.80
//! Angstrom, and steps that raised the energy by up to 320 kcal/mol).
//!
//! Here a step is taken apart, molecule by molecule, into a translation `t`, a rotation vector
//! `theta`, and a deformation `d` (orthogonal to both), and is carried out with the exact
//! rotation: `x' = c + t + R(theta) (r + d)` for an atom at `x = c + r`, `c` being the centroid
//! of the molecule ([`Molecules::moved`]; [`Molecules::step_to`] is its inverse). What belongs
//! to the structure before (its gradient, its Hessian, the earlier pairs of the update) is then
//! turned with the molecules ([`Motion`]), so that the update compares the two gradients in the
//! frames of the molecules: a molecule that turned without a change of its shape leaves no
//! change of the gradient. The rotation stays in the step, with the curvature that the other
//! molecules give it.
//!
//! The second derivatives of the energy along such steps are those of the Cartesian Hessian and
//! a term of the gradient ([`Molecules::curvature`]), which an exact Hessian is given as well;
//! at a stationary point it is zero.
//!
//! A structure of one molecule is left alone (its rotation is a rigid motion of the whole, which
//! the optimizer takes out anyway). So that nothing jumps where two molecules become one or one
//! becomes two, the rotation of a molecule is followed with a weight between zero and one: `R`
//! is the rotation by `w theta`, and the rest of the rotation stays a displacement along
//! straight lines. With `r` the distance of two atoms over the sum of their covalent radii, `w`
//! falls to zero as the nearest atom of another molecule comes to `r = 1.6` (from 2.0) and as
//! the longest of the bonds that hold the molecule together goes to `r = 1.6` (from 1.3), and
//! 1.6 is where atoms count as bonded: whatever joins or falls apart has `w = 0` there and is
//! treated as it is in Cartesian coordinates. The rotation about the axis of a nearly linear
//! molecule is weighted in the same way. (The bonded limit of 1.2 that counts the fragments of a
//! dissociated structure does not serve here: the H atoms of H2 pass it at 0.77 Angstrom.)
//!
//! MultiOptPy: no counterpart (new in mopt-rs 2.2.1).
//!
//! This file is part of mopt-rs.
//! Copyright (C) 2023-2026 ss0832
//! SPDX-License-Identifier: GPL-3.0-or-later

use faer::{Col, Mat};

use crate::coord::alignment::proper_rotation_from_covariance;
use crate::domain::{AtomId, MolecularSystem};
use crate::error::{MoptError, MoptResult};
use crate::math::linalg::symmetric_eigen;
use crate::parameters::covalent::sum_covalent_radii_bohr;

type Vec3 = [f64; 3];
type Mat3 = [[f64; 3]; 3];

/// Atoms closer than this multiple of the sum of their covalent radii belong to one molecule.
const BONDED: f64 = 1.6;
/// Up to this multiple of it the bonds that hold a molecule together are whole.
const BOND_WHOLE: f64 = 1.3;
/// From this multiple of it on the molecules are separate.
const SEPARATE: f64 = 2.0;

/// A molecule is taken as linear (two rotations) when its smallest principal moment, with unit
/// weights, is at most this fraction of the largest: the rotation about the axis of a nearly
/// linear molecule is not defined by its few atoms off the axis. From there the rotation about
/// the axis is followed in part, and whole from the second ratio on.
const LINEAR_MOMENT_RATIO: (f64, f64) = (1e-2, 6e-2);

/// A rotation by more than this (rad) in one step is not followed: the molecule has changed its
/// shape so much that its orientation means little.
const LARGEST_TURN: f64 = 1.5;

const IDENTITY: Mat3 = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];

fn cross(a: Vec3, b: Vec3) -> Vec3 {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

fn dot(a: Vec3, b: Vec3) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn plus(a: Vec3, b: Vec3) -> Vec3 {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}

fn minus(a: Vec3, b: Vec3) -> Vec3 {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

fn times(a: Vec3, f: f64) -> Vec3 {
    [a[0] * f, a[1] * f, a[2] * f]
}

fn apply(m: &Mat3, v: Vec3) -> Vec3 {
    [dot(m[0], v), dot(m[1], v), dot(m[2], v)]
}

fn transposed(m: &Mat3) -> Mat3 {
    std::array::from_fn(|r| std::array::from_fn(|c| m[c][r]))
}

/// Zero up to `from`, one from `to` on, and a smooth step between them.
fn smooth_step(from: f64, to: f64, x: f64) -> f64 {
    let t = ((x - from) / (to - from)).clamp(0.0, 1.0);
    t * t * t * (10.0 - 15.0 * t + 6.0 * t * t)
}

/// The rotation by the vector `theta` (its direction the axis, its length the angle).
fn rotation(theta: Vec3) -> Mat3 {
    let angle = libm::sqrt(dot(theta, theta));
    if angle < 1e-12 {
        // First order: the matrix is exact to 1e-24.
        return [
            [1.0, -theta[2], theta[1]],
            [theta[2], 1.0, -theta[0]],
            [-theta[1], theta[0], 1.0],
        ];
    }
    let k = times(theta, 1.0 / angle);
    let (s, c) = (libm::sin(angle), libm::cos(angle));
    std::array::from_fn(|r| {
        std::array::from_fn(|q| {
            let skew = match (r, q) {
                (0, 1) => -k[2],
                (0, 2) => k[1],
                (1, 0) => k[2],
                (1, 2) => -k[0],
                (2, 0) => -k[1],
                (2, 1) => k[0],
                _ => 0.0,
            };
            (if r == q { c } else { 0.0 }) + s * skew + (1.0 - c) * k[r] * k[q]
        })
    })
}

/// The vector of a rotation by less than pi.
fn rotation_vector(m: &Mat3) -> Vec3 {
    let v = [m[2][1] - m[1][2], m[0][2] - m[2][0], m[1][0] - m[0][1]];
    let twice_sine = libm::sqrt(dot(v, v));
    let twice_cosine = m[0][0] + m[1][1] + m[2][2] - 1.0;
    if twice_sine < 1e-12 {
        return times(v, 0.5);
    }
    times(v, libm::atan2(twice_sine, twice_cosine) / twice_sine)
}

/// The smallest rotation that takes the unit vector `a` to the unit vector `b`.
fn smallest_rotation(a: Vec3, b: Vec3) -> Mat3 {
    let axis = cross(a, b);
    let sine = libm::sqrt(dot(axis, axis));
    if sine < 1e-14 {
        return IDENTITY;
    }
    rotation(times(axis, libm::atan2(sine, dot(a, b)) / sine))
}

/// How the rotation vector of a molecule follows from a displacement of its atoms.
#[derive(Debug, Clone)]
enum Turning {
    /// One atom: none.
    None,
    /// About the two axes across `axis`.
    Linear {
        axis: Vec3,
        /// The positions along the axis and their sum of squares.
        along: Vec<f64>,
        sum: f64,
    },
    /// About any axis; the inverse of the moments of inertia with unit weights.
    Any {
        inverse: Mat3,
        /// The axis of the smallest moment, and the weight of the rotation about it.
        axis: Vec3,
        about_axis: f64,
    },
}

#[derive(Debug, Clone)]
struct Molecule {
    atoms: Vec<usize>,
    centroid: Vec3,
    /// Positions about the centroid.
    relative: Vec<Vec3>,
    turning: Turning,
    /// The part of its rotations that is followed.
    weight: f64,
}

impl Molecule {
    fn new(sys: &MolecularSystem, atoms: Vec<usize>, weight: f64) -> MoptResult<Self> {
        let n = atoms.len() as f64;
        let mut centroid = [0.0; 3];
        for &a in &atoms {
            centroid = plus(centroid, sys.position(AtomId::new(a)).value());
        }
        centroid = times(centroid, 1.0 / n);
        let relative: Vec<Vec3> = atoms
            .iter()
            .map(|&a| minus(sys.position(AtomId::new(a)).value(), centroid))
            .collect();
        let turning = if atoms.len() < 2 || weight <= 0.0 {
            Turning::None
        } else {
            let mut spread = Mat::<f64>::zeros(3, 3);
            for r in &relative {
                for i in 0..3 {
                    for j in 0..3 {
                        spread[(i, j)] += r[i] * r[j];
                    }
                }
            }
            let (values, vectors) = symmetric_eigen(&spread)?;
            let axis_of =
                |k: usize| -> Vec3 { [vectors[(0, k)], vectors[(1, k)], vectors[(2, k)]] };
            let smallest = values[0] + values[1];
            let largest = values[1] + values[2];
            if largest <= 1e-8 {
                Turning::None
            } else if smallest <= LINEAR_MOMENT_RATIO.0 * largest {
                let axis = axis_of(2);
                let along: Vec<f64> = relative.iter().map(|r| dot(*r, axis)).collect();
                let sum = along.iter().map(|z| z * z).sum();
                Turning::Linear { axis, along, sum }
            } else {
                let trace = values[0] + values[1] + values[2];
                let inverse = std::array::from_fn(|r| {
                    std::array::from_fn(|c| {
                        (0..3)
                            .map(|k| vectors[(r, k)] * vectors[(c, k)] / (trace - values[k]))
                            .sum::<f64>()
                    })
                });
                let (from, to) = LINEAR_MOMENT_RATIO;
                Turning::Any {
                    inverse,
                    axis: axis_of(2),
                    about_axis: smooth_step(from, to, smallest / largest),
                }
            }
        };
        Ok(Self {
            atoms,
            centroid,
            relative,
            turning,
            weight,
        })
    }

    /// The part of the rotation vector `theta` that is followed.
    fn followed(&self, theta: Vec3) -> Vec3 {
        match &self.turning {
            Turning::None => [0.0; 3],
            Turning::Linear { .. } => times(theta, self.weight),
            Turning::Any {
                axis, about_axis, ..
            } => {
                let along = (1.0 - about_axis) * dot(theta, *axis);
                times(minus(theta, times(*axis, along)), self.weight)
            }
        }
    }

    /// Translation, followed part of the rotation vector, and the rest of the displacements `u`.
    fn split(&self, u: &[Vec3]) -> (Vec3, Vec3, Vec<Vec3>) {
        let (t, theta, mut d) = self.split_whole(u);
        let followed = self.followed(theta);
        let left = minus(theta, followed);
        for (v, r) in d.iter_mut().zip(&self.relative) {
            *v = plus(*v, cross(left, *r));
        }
        (t, followed, d)
    }

    /// Coordinate `c` of the atom `a` of the molecule.
    fn position(&self, a: usize, c: usize) -> f64 {
        self.atoms
            .iter()
            .position(|&b| b == a)
            .map_or(0.0, |k| self.centroid[c] + self.relative[k][c])
    }

    /// The displacements of the atoms of the molecule in `v`.
    fn part(&self, v: &Col<f64>) -> Vec<Vec3> {
        self.atoms
            .iter()
            .map(|&a| [v[3 * a], v[3 * a + 1], v[3 * a + 2]])
            .collect()
    }

    /// Translation, rotation vector, and deformation of the displacements `u`.
    fn split_whole(&self, u: &[Vec3]) -> (Vec3, Vec3, Vec<Vec3>) {
        let mut t = [0.0; 3];
        for v in u {
            t = plus(t, *v);
        }
        t = times(t, 1.0 / u.len() as f64);
        let theta = match &self.turning {
            Turning::None => [0.0; 3],
            Turning::Linear { axis, along, sum } => {
                let mut w = [0.0; 3];
                for (z, v) in along.iter().zip(u) {
                    w = plus(w, times(*v, *z));
                }
                times(cross(*axis, w), 1.0 / sum)
            }
            Turning::Any { inverse, .. } => {
                let mut l = [0.0; 3];
                for (r, v) in self.relative.iter().zip(u) {
                    l = plus(l, cross(*r, *v));
                }
                apply(inverse, l)
            }
        };
        let d = self
            .relative
            .iter()
            .zip(u)
            .map(|(r, v)| minus(minus(*v, t), cross(theta, *r)))
            .collect();
        (t, theta, d)
    }

    /// The followed part of the rotation vector from this structure to the one whose atoms are
    /// at `to` about their centroid.
    fn rotation_to(&self, to: &[Vec3]) -> Vec3 {
        let found = match &self.turning {
            Turning::None => return [0.0; 3],
            Turning::Linear { axis, along, .. } => {
                let mut w = [0.0; 3];
                for (z, v) in along.iter().zip(to) {
                    w = plus(w, times(*v, *z));
                }
                let len = libm::sqrt(dot(w, w));
                if len < 1e-8 {
                    return [0.0; 3];
                }
                smallest_rotation(*axis, times(w, 1.0 / len))
            }
            Turning::Any { .. } => {
                let mut cov = Mat::<f64>::zeros(3, 3);
                for (p, q) in self.relative.iter().zip(to) {
                    for i in 0..3 {
                        for j in 0..3 {
                            cov[(i, j)] += p[i] * q[j];
                        }
                    }
                }
                let m = proper_rotation_from_covariance(&cov);
                std::array::from_fn(|i| std::array::from_fn(|j| m[(i, j)]))
            }
        };
        let theta = rotation_vector(&found);
        if dot(theta, theta) > LARGEST_TURN * LARGEST_TURN {
            [0.0; 3]
        } else {
            self.followed(theta)
        }
    }
}

/// The molecules of a structure, for steps and Hessian updates in their own frames.
#[derive(Debug, Clone)]
pub struct Molecules {
    parts: Vec<Molecule>,
    dof: usize,
}

impl Molecules {
    /// The molecules of `sys` by the distances of its atoms; `None` where no rotation of one is
    /// followed (one molecule, separate atoms only) and in a periodic cell.
    pub fn of(sys: &MolecularSystem) -> MoptResult<Option<Self>> {
        if sys.has_pbc() {
            return Ok(None);
        }
        let n = sys.n_atoms();
        // The distances over the sums of the covalent radii (dummy atoms are apart).
        let mut bonds: Vec<(f64, usize, usize)> = Vec::new();
        let mut gaps: Vec<(f64, usize, usize)> = Vec::new();
        for i in sys.atoms() {
            if sys.element(i).is_dummy() {
                continue;
            }
            for j in sys.atoms().skip(i.index() + 1) {
                if sys.element(j).is_dummy() {
                    continue;
                }
                let sum = sum_covalent_radii_bohr(sys.element(i), sys.element(j));
                let ratio = sys.distance(i, j).value() / sum;
                let pair = (ratio, i.index(), j.index());
                if ratio < BONDED {
                    bonds.push(pair);
                } else if ratio < SEPARATE {
                    gaps.push(pair);
                }
            }
        }
        // Joined from the shortest bond on: the last bond that joins two parts of a molecule is
        // the longest of those that hold it together.
        bonds.sort_by(|a, b| a.0.total_cmp(&b.0));
        let mut label: Vec<usize> = (0..n).collect();
        let mut members: Vec<Vec<usize>> = (0..n).map(|a| vec![a]).collect();
        let mut longest = vec![0.0_f64; n];
        for (ratio, i, j) in bonds {
            let (p, q) = (label[i], label[j]);
            if p == q {
                continue;
            }
            let moved = std::mem::take(&mut members[q]);
            for &a in &moved {
                label[a] = p;
            }
            members[p].extend(moved);
            longest[p] = ratio;
        }
        let mut nearest = vec![f64::INFINITY; n];
        for (ratio, i, j) in gaps {
            let (p, q) = (label[i], label[j]);
            if p != q {
                nearest[p] = nearest[p].min(ratio);
                nearest[q] = nearest[q].min(ratio);
            }
        }
        if members.iter().filter(|m| !m.is_empty()).count() < 2 {
            return Ok(None);
        }
        let mut parts = Vec::new();
        for (k, mut atoms) in members.into_iter().enumerate() {
            if atoms.is_empty() {
                continue;
            }
            atoms.sort_unstable();
            let weight = smooth_step(BONDED, SEPARATE, nearest[k])
                * (1.0 - smooth_step(BOND_WHOLE, BONDED, longest[k]));
            parts.push(Molecule::new(sys, atoms, weight)?);
        }
        if parts.iter().all(|m| matches!(m.turning, Turning::None)) {
            return Ok(None);
        }
        Ok(Some(Self {
            parts,
            dof: sys.dof(),
        }))
    }

    /// Number of molecules (single atoms included).
    pub fn count(&self) -> usize {
        self.parts.len()
    }

    /// The structure after the step `dx`, every molecule turned by the rotation in it.
    pub fn moved(&self, dx: &Col<f64>) -> Col<f64> {
        let mut x = Col::zeros(self.dof);
        for m in &self.parts {
            let (t, theta, d) = m.split(&m.part(dx));
            let r = rotation(theta);
            let origin = plus(m.centroid, t);
            for ((&a, rel), d) in m.atoms.iter().zip(&m.relative).zip(&d) {
                let p = plus(origin, apply(&r, plus(*rel, *d)));
                for c in 0..3 {
                    x[3 * a + c] = p[c];
                }
            }
        }
        x
    }

    /// The step of [`Self::moved`] that leads to the structure `to`, and the motion of the
    /// molecules on the way. (Where a rotation is followed in part it is that step to second
    /// order.)
    pub fn step_to(&self, to: &Col<f64>) -> MoptResult<(Col<f64>, Motion)> {
        if to.nrows() != self.dof {
            return Err(MoptError::coord(format!(
                "a structure of {} coordinates has no step to one of {}",
                self.dof,
                to.nrows()
            )));
        }
        let mut step = Col::zeros(self.dof);
        let mut turns = Vec::with_capacity(self.parts.len());
        for m in &self.parts {
            if matches!(m.turning, Turning::None) {
                for &a in &m.atoms {
                    for c in 0..3 {
                        step[3 * a + c] = to[3 * a + c] - m.position(a, c);
                    }
                }
                continue;
            }
            let mut there = m.part(to);
            let mut centroid = [0.0; 3];
            for p in &there {
                centroid = plus(centroid, *p);
            }
            centroid = times(centroid, 1.0 / there.len() as f64);
            for p in &mut there {
                *p = minus(*p, centroid);
            }
            let theta = m.rotation_to(&there);
            let r = rotation(theta);
            let back = transposed(&r);
            let t = minus(centroid, m.centroid);
            for ((&a, rel), p) in m.atoms.iter().zip(&m.relative).zip(&there) {
                let d = minus(apply(&back, *p), *rel);
                let s = plus(plus(t, cross(theta, *rel)), d);
                for c in 0..3 {
                    step[3 * a + c] = s[c];
                }
            }
            turns.push((m.atoms.clone(), r));
        }
        Ok((
            step,
            Motion {
                turns,
                dof: self.dof,
            },
        ))
    }

    /// What the gradient `g` adds to the Cartesian Hessian for the second derivatives along
    /// [`Self::moved`]: for a step with the rotation vector `theta` and the deformation `d` of a
    /// molecule, `sum_a g_a . (theta x (theta x r_a) / 2 + theta x d_a)` is half of its quadratic
    /// form.
    pub fn curvature(&self, g: &Col<f64>) -> Mat<f64> {
        let mut out = Mat::<f64>::zeros(self.dof, self.dof);
        if g.nrows() != self.dof {
            return out;
        }
        for m in &self.parts {
            if matches!(m.turning, Turning::None) {
                continue;
            }
            let n = 3 * m.atoms.len();
            let force = m.part(g);
            // theta = A u and d = D u for the displacements u of the molecule.
            let mut a = Mat::<f64>::zeros(3, n);
            let mut d = Mat::<f64>::zeros(n, n);
            for k in 0..n {
                let mut u = vec![[0.0; 3]; m.atoms.len()];
                u[k / 3][k % 3] = 1.0;
                let (_, theta, rest) = m.split(&u);
                for c in 0..3 {
                    a[(c, k)] = theta[c];
                }
                for (i, v) in rest.iter().enumerate() {
                    for c in 0..3 {
                        d[(3 * i + c, k)] = v[c];
                    }
                }
            }
            // g . (theta x (theta x r)) = (g . theta) (theta . r) - (g . r) theta^2.
            let mut s = Mat::<f64>::zeros(3, 3);
            for (r, f) in m.relative.iter().zip(&force) {
                let gr = dot(*r, *f);
                for i in 0..3 {
                    for j in 0..3 {
                        s[(i, j)] += 0.5 * (f[i] * r[j] + r[i] * f[j]);
                    }
                    s[(i, i)] -= gr;
                }
            }
            // g . (theta x d) = theta . (d x g).
            let c = Mat::from_fn(3, n, |row, k| {
                let mut e = [0.0; 3];
                e[k % 3] = 1.0;
                cross(e, force[k / 3])[row]
            });
            let mixed = a.transpose() * (&c * &d);
            let block = a.transpose() * (&s * &a) + &mixed + mixed.transpose();
            for (i, &p) in m.atoms.iter().enumerate() {
                for (j, &q) in m.atoms.iter().enumerate() {
                    for r in 0..3 {
                        for k in 0..3 {
                            out[(3 * p + r, 3 * q + k)] += block[(3 * i + r, 3 * j + k)];
                        }
                    }
                }
            }
        }
        out
    }
}

/// The rotations of the molecules on a step: turns what belongs to the structure before it.
/// The mean of a vector over the atoms of a molecule (its net force) keeps its direction; the
/// rest (the torque and the forces within the molecule) turns with the molecule. The map is
/// orthogonal.
#[derive(Debug, Clone)]
pub struct Motion {
    turns: Vec<(Vec<usize>, Mat3)>,
    dof: usize,
}

impl Motion {
    fn mapped(&self, v: &mut [f64], back: bool) {
        for (atoms, r) in &self.turns {
            if atoms.len() < 2 {
                continue;
            }
            let m = if back { transposed(r) } else { *r };
            let mut mean = [0.0; 3];
            for &a in atoms {
                mean = plus(mean, [v[3 * a], v[3 * a + 1], v[3 * a + 2]]);
            }
            mean = times(mean, 1.0 / atoms.len() as f64);
            for &a in atoms {
                let rest = minus([v[3 * a], v[3 * a + 1], v[3 * a + 2]], mean);
                let turned = plus(mean, apply(&m, rest));
                v[3 * a..3 * a + 3].copy_from_slice(&turned);
            }
        }
    }

    fn column(&self, v: &Col<f64>, back: bool) -> Col<f64> {
        if v.nrows() != self.dof {
            return v.clone();
        }
        let mut out: Vec<f64> = v.iter().copied().collect();
        self.mapped(&mut out, back);
        Col::from_fn(self.dof, |i| out[i])
    }

    /// `v` (a gradient, a step) turned with the molecules.
    pub fn turned(&self, v: &Col<f64>) -> Col<f64> {
        self.column(v, false)
    }

    /// `v` of the structure after the step in the frames of the one before.
    pub fn turned_back(&self, v: &Col<f64>) -> Col<f64> {
        self.column(v, true)
    }

    /// The matrix `h` (a Hessian) turned with the molecules.
    pub fn turned_matrix(&self, h: &Mat<f64>) -> Mat<f64> {
        let n = self.dof;
        if h.nrows() != n || h.ncols() != n {
            return h.clone();
        }
        let sided = |m: &Mat<f64>| -> Mat<f64> {
            let mut out = Mat::<f64>::zeros(n, n);
            let mut column = vec![0.0; n];
            for k in 0..n {
                for (i, v) in column.iter_mut().enumerate() {
                    *v = m[(i, k)];
                }
                self.mapped(&mut column, false);
                // Into the row: the second pass acts on the other side.
                for (i, v) in column.iter().enumerate() {
                    out[(k, i)] = *v;
                }
            }
            out
        };
        sided(&sided(h))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::domain::{positions, Angstrom, Element, SpinCharge};
    use crate::math::linalg::{col_dot, col_norm};

    /// H2, water, and CO2 bent by 2 degrees, far from each other.
    fn three() -> MolecularSystem {
        MolecularSystem::new(
            vec![
                Element::H,
                Element::H,
                Element::O,
                Element::H,
                Element::H,
                Element::C,
                Element::O,
                Element::O,
            ],
            &positions::<Angstrom>(&[
                [0.0, 0.0, 0.0],
                [0.3, 0.6, 0.2],
                [5.0, 0.0, 0.1],
                [5.6, 0.75, 0.1],
                [5.6, -0.75, 0.2],
                [0.0, 5.0, 0.04],
                [1.1, 5.4, 0.0],
                [-1.1, 4.6, 0.0],
            ]),
            SpinCharge::default(),
            None,
        )
        .unwrap()
    }

    fn pseudo(n: usize, seed: u64, size: f64) -> Col<f64> {
        let mut s = seed;
        Col::from_fn(n, |_| {
            s = s
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            size * (((s >> 33) as f64) / f64::from(1u32 << 31) - 0.5)
        })
    }

    /// Springs along all pairs within 3 Bohr with different lengths, and a weak one between all.
    fn energy(x: &Col<f64>) -> f64 {
        let n = x.nrows() / 3;
        let mut e = 0.0;
        for i in 0..n {
            for j in i + 1..n {
                let r = (0..3)
                    .map(|c| (x[3 * i + c] - x[3 * j + c]).powi(2))
                    .sum::<f64>()
                    .sqrt();
                if r < 4.5 {
                    e += 0.2 * (r - 1.1).powi(2);
                }
                e += 0.1 / r;
            }
        }
        e
    }

    fn gradient(x: &Col<f64>) -> Col<f64> {
        let h = 1e-5;
        Col::from_fn(x.nrows(), |k| {
            let mut p = x.clone();
            p[k] += h;
            let mut m = x.clone();
            m[k] -= h;
            (energy(&p) - energy(&m)) / (2.0 * h)
        })
    }

    #[test]
    fn one_molecule_is_left_alone() {
        let sys = MolecularSystem::new(
            vec![Element::O, Element::H, Element::H],
            &positions::<Angstrom>(&[[0.0, 0.0, 0.0], [0.6, 0.75, 0.0], [0.6, -0.75, 0.0]]),
            SpinCharge::default(),
            None,
        )
        .unwrap();
        assert!(Molecules::of(&sys).unwrap().is_none());
        assert_eq!(Molecules::of(&three()).unwrap().unwrap().count(), 3);
    }

    /// H2 at the distance `gap` (Angstrom) from water, its bond `bond` long.
    fn pair(gap: f64, bond: f64) -> MolecularSystem {
        MolecularSystem::new(
            vec![Element::O, Element::H, Element::H, Element::H, Element::H],
            &positions::<Angstrom>(&[
                [0.0, 0.0, 0.0],
                [-0.6, 0.75, 0.0],
                [-0.6, -0.75, 0.0],
                [gap, 0.0, 0.0],
                [gap + 0.8 * bond, 0.6 * bond, 0.0],
            ]),
            SpinCharge::default(),
            None,
        )
        .unwrap()
    }

    /// The structure after a step, the step back to it, and a turned vector.
    fn treatment(sys: &MolecularSystem) -> Vec<f64> {
        let dx = pseudo(sys.dof(), 4, 0.6);
        let v = pseudo(sys.dof(), 8, 1.0);
        let (x, s, t, c) = match Molecules::of(sys).unwrap() {
            Some(m) => {
                let x = m.moved(&dx);
                let (s, motion) = m.step_to(&x).unwrap();
                (x, s, motion.turned(&v), m.curvature(&v))
            }
            None => (
                sys.coords_flat_bohr() + &dx,
                dx,
                v,
                Mat::zeros(sys.dof(), sys.dof()),
            ),
        };
        let x = x - sys.coords_flat_bohr();
        x.iter()
            .chain(s.iter())
            .chain(t.iter())
            .copied()
            .chain((0..sys.dof()).map(|k| c[(k, (k * 7 + 1) % sys.dof())]))
            .collect()
    }

    #[test]
    fn nothing_jumps_where_molecules_join_or_fall_apart() {
        // Along the approach of H2 (one molecule at the end), and along the breaking of its
        // bond (two atoms at the end).
        let paths: [(Vec<MolecularSystem>, [usize; 2]); 2] = [
            (
                (0..=1500)
                    .map(|k| pair(2.6 - 1.2 * f64::from(k) / 1500.0, 0.74))
                    .collect(),
                [2, 0],
            ),
            (
                (0..=1500)
                    .map(|k| pair(5.0, 0.70 + 0.5 * f64::from(k) / 1500.0))
                    .collect(),
                [2, 3],
            ),
        ];
        for (path, counts) in paths {
            let count =
                |sys: &MolecularSystem| Molecules::of(sys).unwrap().map_or(0, |m| m.count());
            assert_eq!([count(&path[0]), count(&path[path.len() - 1])], counts);
            let values: Vec<Vec<f64>> = path.iter().map(treatment).collect();
            for w in values.windows(2) {
                let largest = w[0]
                    .iter()
                    .zip(&w[1])
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0, f64::max);
                assert!(largest < 0.02, "{largest}");
            }
        }
    }

    #[test]
    fn a_rotation_followed_in_part_gives_the_step_to_second_order() {
        let sys = pair(1.65, 0.8);
        let m = Molecules::of(&sys).unwrap().unwrap();
        assert!(m.parts.iter().any(|p| p.weight > 0.1 && p.weight < 0.9));
        let error = |size: f64| {
            let dx = pseudo(sys.dof(), 4, size);
            let (s, _) = m.step_to(&m.moved(&dx)).unwrap();
            col_norm(&(&s - &dx))
        };
        // Halving the step divides the error by eight.
        let ratio = error(0.1) / error(0.05);
        assert!(error(0.1) < 1e-3 && ratio > 6.0, "{} {ratio}", error(0.1));
    }

    #[test]
    fn the_step_to_a_moved_structure_is_the_step() {
        let sys = three();
        let m = Molecules::of(&sys).unwrap().unwrap();
        let dx = pseudo(sys.dof(), 3, 0.7);
        let x = m.moved(&dx);
        let (s, _) = m.step_to(&x).unwrap();
        assert!(col_norm(&(&s - &dx)) < 1e-9, "{:e}", col_norm(&(&s - &dx)));
        // To first order the step is a displacement.
        let small = &dx * 1e-5;
        let moved = m.moved(&small) - sys.coords_flat_bohr();
        assert!(col_norm(&(&moved - &small)) < 1e-9);
    }

    #[test]
    fn a_free_rotation_changes_no_gradient_and_no_shape() {
        let sys = three();
        let m = Molecules::of(&sys).unwrap().unwrap();
        // Only the rotation of H2 (0.6 rad about an axis across the bond).
        let x0 = sys.coords_flat_bohr();
        let at = |a: usize| -> Vec3 { [x0[3 * a], x0[3 * a + 1], x0[3 * a + 2]] };
        let c = times(plus(at(0), at(1)), 0.5);
        let axis = cross(minus(at(1), at(0)), [0.0, 0.0, 1.0]);
        let theta = times(axis, 0.6 / libm::sqrt(dot(axis, axis)));
        let mut dx = Col::zeros(sys.dof());
        for a in 0..2 {
            let v = cross(theta, minus(at(a), c));
            for k in 0..3 {
                dx[3 * a + k] = v[k];
            }
        }
        let x = m.moved(&dx);
        let length = |x: &Col<f64>| {
            (0..3)
                .map(|k| (x[k] - x[3 + k]).powi(2))
                .sum::<f64>()
                .sqrt()
        };
        assert!((length(&x) - length(&x0)).abs() < 1e-12);
        assert!(length(&(&x0 + &dx)) > length(&x0) + 0.1);
        // The bond force of the molecule turns with it.
        let (s, motion) = m.step_to(&x).unwrap();
        let only = |x: &Col<f64>| {
            let d = minus([x[3], x[4], x[5]], [x[0], x[1], x[2]]);
            let r = libm::sqrt(dot(d, d));
            let f = times(d, 0.4 * (r - 1.1) / r);
            let mut g = Col::zeros(x.nrows());
            for k in 0..3 {
                g[k] = -f[k];
                g[3 + k] = f[k];
            }
            g
        };
        let y = only(&x) - motion.turned(&only(&x0));
        assert!(col_norm(&y) < 1e-12);
        assert!(col_norm(&(&only(&x) - &only(&x0))) > 0.05);
        assert!((col_norm(&motion.turned(&s)) - col_norm(&s)).abs() < 1e-12);
        let back = motion.turned_back(&motion.turned(&s));
        assert!(col_norm(&(&back - &s)) < 1e-12);
    }

    #[test]
    fn a_matrix_turns_as_its_columns_and_rows() {
        let sys = three();
        let m = Molecules::of(&sys).unwrap().unwrap();
        let n = sys.dof();
        let (_, motion) = m.step_to(&m.moved(&pseudo(n, 9, 0.8))).unwrap();
        let (u, v) = (pseudo(n, 1, 1.0), pseudo(n, 2, 1.0));
        let h = Mat::from_fn(n, n, |i, j| u[i] * u[j] + 0.5 * v[i] * v[j]);
        let (tu, tv) = (motion.turned(&u), motion.turned(&v));
        let expected = Mat::from_fn(n, n, |i, j| tu[i] * tu[j] + 0.5 * tv[i] * tv[j]);
        let difference = motion.turned_matrix(&h) - expected;
        assert!(difference.norm_l2() < 1e-12);
    }

    #[test]
    fn the_curvature_is_that_of_the_energy_along_the_steps() {
        let sys = three();
        let m = Molecules::of(&sys).unwrap().unwrap();
        let n = sys.dof();
        let x = sys.coords_flat_bohr();
        let g = gradient(&x);
        let mut h = Mat::<f64>::zeros(n, n);
        for k in 0..n {
            let mut p = x.clone();
            p[k] += 1e-4;
            let mut q = x.clone();
            q[k] -= 1e-4;
            let column = (gradient(&p) - gradient(&q)) * 0.5e4;
            for i in 0..n {
                h[(i, k)] = column[i];
            }
        }
        let full = &h + m.curvature(&g);
        for seed in [5, 6, 7] {
            let s = pseudo(n, seed, 1.0);
            let t = 1e-3;
            let along = (energy(&m.moved(&(&s * t))) - 2.0 * energy(&x)
                + energy(&m.moved(&(&s * (-t)))))
                / (t * t);
            let model = col_dot(&s, &(&full * &s));
            let cartesian = col_dot(&s, &(&h * &s));
            assert!(
                (along - model).abs() < 1e-3 * along.abs().max(1.0),
                "{along} {model} {cartesian}"
            );
            assert!((along - cartesian).abs() > 10.0 * (along - model).abs());
        }
    }
}

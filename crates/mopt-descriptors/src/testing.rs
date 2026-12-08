//! Helpers of the tests: a molecule on which every geometric descriptor has inputs, rigid
//! motions, and a dual number for gradients by forward-mode automatic differentiation.
//!
//! MultiOptPy: no counterpart (new in mopt-rs).
//!
//! This file is part of mopt-rs.
//! Copyright (C) 2023-2026 ss0832
//! SPDX-License-Identifier: GPL-3.0-or-later

use core::ops::{Add, AddAssign, Div, Mul, Neg, Sub, SubAssign};

use crate::elements::ANGSTROM_TO_BOHR;
use crate::real::Real;

/// A ring of six carbon atoms, slightly puckered and with unequal bonds (0-5), hydrogen atoms
/// on 1-5 (6-10), a methyl group on atom 0 (11, its hydrogens 12-14), a second ring above the
/// first, offset and tilted (15-20), and a nickel atom under the first ring (21). Bohr.
pub fn test_molecule() -> (Vec<[f64; 3]>, Vec<u8>) {
    let a = ANGSTROM_TO_BOHR;
    let mut pos = Vec::new();
    let mut z = Vec::new();
    let puck = [0.06, -0.04, 0.05, -0.07, 0.03, -0.02];
    let radius = [1.40, 1.38, 1.41, 1.39, 1.37, 1.42];
    for j in 0..6 {
        let t = core::f64::consts::PI / 3.0 * j as f64 + 0.01 * j as f64;
        pos.push([
            radius[j] * t.cos() * a,
            radius[j] * t.sin() * a,
            puck[j] * a,
        ]);
        z.push(6);
    }
    for j in 1..6 {
        let t = core::f64::consts::PI / 3.0 * j as f64;
        pos.push([2.47 * t.cos() * a, 2.47 * t.sin() * a, 0.05 * a]);
        z.push(1);
    }
    // The methyl group on atom 0 (along +x).
    pos.push([2.91 * a, 0.02 * a, 0.08 * a]);
    z.push(6);
    for k in 0..3 {
        let t = 2.0 * core::f64::consts::PI / 3.0 * k as f64 + 0.3;
        pos.push([3.27 * a, 1.02 * t.cos() * a, 1.02 * t.sin() * a]);
        z.push(1);
    }
    // The second ring, 3.5 Angstrom above with an offset of 1.2 and a tilt.
    for j in 0..6 {
        let t = core::f64::consts::PI / 3.0 * j as f64;
        let (x, y) = (1.39 * t.cos(), 1.39 * t.sin());
        pos.push([(x + 1.2) * a, y * a, (3.5 + 0.12 * x) * a]);
        z.push(6);
    }
    pos.push([0.1 * a, -0.05 * a, -1.65 * a]);
    z.push(28);
    (pos, z)
}

/// The inputs of the descriptor `name` on [`test_molecule`].
pub fn inputs_of(name: &str) -> Vec<Vec<usize>> {
    let ring: Vec<usize> = (0..6).collect();
    let second: Vec<usize> = (15..21).collect();
    let all: Vec<usize> = (0..22).collect();
    match name {
        "bla" => vec![vec![11, 0, 1, 2, 3]],
        "substituent_torsion" => vec![ring, vec![11], vec![12]],
        "ipso_angle" => vec![ring, vec![11]],
        "biaryl_torsion" | "ring_plane_angle" | "stack_distance" | "stack_height"
        | "stack_offset" | "stack_slip_angle" => vec![ring, second],
        "ch_pi_distance" | "ch_pi_height" | "ch_pi_angle" => vec![second, vec![11], vec![12]],
        "cation_pi_distance" | "cation_pi_angle" => vec![ring, vec![21]],
        n if n.starts_with("metal_ring") => vec![ring, vec![21]],
        "poav" => vec![vec![0], vec![1, 5, 11]],
        "face_area_up" | "face_area_down" => vec![ring, all],
        "cone_angle" => vec![vec![21], vec![0], (0..15).collect()],
        "solid_cone_angle" | "shielding_g" | "buried_volume" => vec![vec![21], (0..21).collect()],
        "sterimol_l" | "sterimol_b1" | "sterimol_b5" => {
            vec![vec![0], vec![11], vec![11, 12, 13, 14]]
        }
        "gravitational_bonds" => vec![vec![0, 1, 1, 2, 0, 11, 11, 12, 15, 16]],
        "radius_of_gyration"
        | "principal_moments"
        | "npr1"
        | "npr2"
        | "asphericity"
        | "eccentricity"
        | "spherocity"
        | "inertial_shape_factor"
        | "gravitational_index"
        | "geometric_radius"
        | "geometric_diameter"
        | "geometric_shape_index"
        | "morse"
        | "morse_mass"
        | "rdf" => vec![all],
        _ => vec![ring],
    }
}

/// A fixed rotation of `pos`.
pub fn rotated(pos: &[[f64; 3]]) -> Vec<[f64; 3]> {
    let (a, b, c) = (0.7f64, -1.1f64, 0.4f64);
    let rz = [
        [a.cos(), -a.sin(), 0.0],
        [a.sin(), a.cos(), 0.0],
        [0.0, 0.0, 1.0],
    ];
    let ry = [
        [b.cos(), 0.0, b.sin()],
        [0.0, 1.0, 0.0],
        [-b.sin(), 0.0, b.cos()],
    ];
    let rx = [
        [1.0, 0.0, 0.0],
        [0.0, c.cos(), -c.sin()],
        [0.0, c.sin(), c.cos()],
    ];
    let apply = |m: [[f64; 3]; 3], v: [f64; 3]| -> [f64; 3] {
        core::array::from_fn(|i| m[i][0] * v[0] + m[i][1] * v[1] + m[i][2] * v[2])
    };
    pos.iter()
        .map(|p| apply(rx, apply(ry, apply(rz, *p))))
        .collect()
}

/// `pos` moved by `t`.
pub fn translated(pos: &[[f64; 3]], t: [f64; 3]) -> Vec<[f64; 3]> {
    pos.iter()
        .map(|p| [p[0] + t[0], p[1] + t[1], p[2] + t[2]])
        .collect()
}

/// A dual number `re + eps e` (`e^2 = 0`) for one directional derivative.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Dual {
    /// Value.
    pub re: f64,
    /// Derivative.
    pub eps: f64,
}

impl Dual {
    fn chain(self, v: f64, d: f64) -> Self {
        Self {
            re: v,
            eps: self.eps * d,
        }
    }
}

impl Add for Dual {
    type Output = Self;
    fn add(self, o: Self) -> Self {
        Self {
            re: self.re + o.re,
            eps: self.eps + o.eps,
        }
    }
}
impl Sub for Dual {
    type Output = Self;
    fn sub(self, o: Self) -> Self {
        Self {
            re: self.re - o.re,
            eps: self.eps - o.eps,
        }
    }
}
impl Mul for Dual {
    type Output = Self;
    fn mul(self, o: Self) -> Self {
        Self {
            re: self.re * o.re,
            eps: self.eps * o.re + self.re * o.eps,
        }
    }
}
impl Div for Dual {
    type Output = Self;
    fn div(self, o: Self) -> Self {
        Self {
            re: self.re / o.re,
            eps: (self.eps * o.re - self.re * o.eps) / (o.re * o.re),
        }
    }
}
impl Neg for Dual {
    type Output = Self;
    fn neg(self) -> Self {
        Self {
            re: -self.re,
            eps: -self.eps,
        }
    }
}
impl AddAssign for Dual {
    fn add_assign(&mut self, o: Self) {
        *self = *self + o;
    }
}
impl SubAssign for Dual {
    fn sub_assign(&mut self, o: Self) {
        *self = *self - o;
    }
}

impl Real for Dual {
    fn zero() -> Self {
        Self { re: 0.0, eps: 0.0 }
    }
    fn one() -> Self {
        Self { re: 1.0, eps: 0.0 }
    }
    fn from_f64(v: f64) -> Self {
        Self { re: v, eps: 0.0 }
    }
    fn val(self) -> f64 {
        self.re
    }
    fn abs(self) -> Self {
        self.chain(self.re.abs(), if self.re >= 0.0 { 1.0 } else { -1.0 })
    }
    fn sqrt(self) -> Self {
        let r = self.re.max(0.0).sqrt();
        self.chain(r, if r > 1e-30 { 0.5 / r } else { 0.0 })
    }
    fn exp(self) -> Self {
        let e = self.re.exp();
        self.chain(e, e)
    }
    fn ln(self) -> Self {
        self.chain(self.re.ln(), 1.0 / self.re)
    }
    fn powf(self, p: f64) -> Self {
        self.chain(self.re.powf(p), p * self.re.powf(p - 1.0))
    }
    fn powi(self, n: i32) -> Self {
        self.powf(f64::from(n))
    }
    fn sin(self) -> Self {
        self.chain(self.re.sin(), self.re.cos())
    }
    fn cos(self) -> Self {
        self.chain(self.re.cos(), -self.re.sin())
    }
    fn asin(self) -> Self {
        let x = self.re.clamp(-1.0 + 1e-15, 1.0 - 1e-15);
        self.chain(self.re.clamp(-1.0, 1.0).asin(), 1.0 / (1.0 - x * x).sqrt())
    }
    fn acos(self) -> Self {
        let x = self.re.clamp(-1.0 + 1e-15, 1.0 - 1e-15);
        self.chain(self.re.clamp(-1.0, 1.0).acos(), -1.0 / (1.0 - x * x).sqrt())
    }
    fn atan2(self, x: Self) -> Self {
        let d = self.re * self.re + x.re * x.re;
        Self {
            re: self.re.atan2(x.re),
            eps: if d > 1e-30 {
                (x.re * self.eps - self.re * x.eps) / d
            } else {
                0.0
            },
        }
    }
    fn tanh(self) -> Self {
        let t = self.re.tanh();
        self.chain(t, 1.0 - t * t)
    }
}

/// The gradient of `f` at `x` (flat coordinates) by dual numbers, one coordinate at a time.
pub fn gradient(x: &[f64], f: &dyn Fn(&[[Dual; 3]]) -> Dual) -> Vec<f64> {
    (0..x.len())
        .map(|i| {
            let v: Vec<[Dual; 3]> = (0..x.len() / 3)
                .map(|a| {
                    core::array::from_fn(|c| Dual {
                        re: x[3 * a + c],
                        eps: if 3 * a + c == i { 1.0 } else { 0.0 },
                    })
                })
                .collect();
            f(&v).eps
        })
        .collect()
}

/// The gradient of `f` at `x` by central differences of step `h`.
pub fn central_difference(x: &[f64], h: f64, f: &dyn Fn(&[[f64; 3]]) -> f64) -> Vec<f64> {
    let at = |y: &[f64]| -> f64 {
        let p: Vec<[f64; 3]> = y.chunks(3).map(|c| [c[0], c[1], c[2]]).collect();
        f(&p)
    };
    (0..x.len())
        .map(|i| {
            let mut up = x.to_vec();
            let mut down = x.to_vec();
            up[i] += h;
            down[i] -= h;
            (at(&up) - at(&down)) / (2.0 * h)
        })
        .collect()
}

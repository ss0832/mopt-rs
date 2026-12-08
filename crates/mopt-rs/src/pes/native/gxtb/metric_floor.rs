//! A smooth floor under the spectrum of the overlap, exactly the identity for every ordinary
//! structure.
//!
//! The metric of the SCF is the overlap `S = U diag(l) U^T` of the minimal basis
//! ([`super::density::OVERLAP_SHIFT`]). Where two atoms (nearly) coincide, an eigenvalue of `S`
//! goes to zero and the orthogonalizer `S^-1/2` with it to infinity. The layer's metric is
//! therefore
//!
//! `S' = U diag(f(l)) U^T`, `f(l) = l` for `l >= 2 tau`,
//! `f(l) = tau + 2 tau int_0^t s(u) du`, `t = clamp(l / (2 tau), 0, 1)`,
//! `s(u) = 6 u^5 - 15 u^4 + 10 u^3`,
//!
//! three times continuously differentiable (`f(2 tau) = 2 tau`, `f' = 1`, `f'' = f''' = 0` there;
//! `f = tau`, `f' = f'' = f''' = 0` for `l <= 0`), so that the energy is finite, continuous and
//! differentiable however close two atoms come. `tau` = [`TAU`] in production; every function
//! takes it as a parameter (the tests use larger ones to put the bend where the SCF is well
//! conditioned).
//!
//! **Where it acts.** Only where the smallest eigenvalue is below `2 tau` = 2e-5: then
//! [`MetricFloor::of`] keeps the eigenpairs, otherwise it gives `None` (a Cholesky
//! factorization of `S - 2 tau I`) and the overlap is used bit for bit. The smallest eigenvalues
//! that occur: 8.1e-2 over the reference molecules (metals with d and f shells among them),
//! 2.1e-2 with every distance at 60 %, 0.23 in C33H68
//! (`the_floor_is_far_from_every_ordinary_structure`); H2 at 0.1 Angstrom 1.0e-2, two carbon
//! atoms at 0.1 Angstrom 2.7e-3. 2e-5 is reached by two hydrogen atoms at 4e-3 Angstrom and by
//! two carbon or oxygen atoms at 8e-3.
//!
//! **What it does not do.** Two colliding atoms are first a matter of the energy, not of the
//! metric: the repulsion with its charge dependence diverges as `R^-4` (H2: 2.2e2 Eh at 0.1
//! Angstrom, 2.4e6 at 0.01), and below about 0.02 Angstrom the rounding of these energies and
//! the collapse of occupied orbitals into the nearly dependent combination end the SCF, with a
//! floor or without. `tau` = 1e-4 or 1e-3 does not change that (and would touch the last
//! structures whose SCF still converges, two waters with the oxygen atoms at 0.02 Angstrom).
//! The calculator then fails with an error that names the closest atoms ([`collision`]).
//!
//! **Derivatives.** With the divided differences `f[a, b]` (Daleckii-Krein)
//! `dS' = U [F o (U^T dS U)] U^T`, `F_ij = f[l_i, l_j]` ([`MetricFloor::transform`]). The map is
//! self-adjoint, so a weight `Omega` of `S'` (`dE = sum Omega . dS'`) is the weight
//! `transform(Omega)` of `S`: one place in [`super::geometry::GeometryLayer::gradient`].
//!
//! **Numerically** everything is written as a correction to the identity: with
//! `w = 1 - l / (2 tau)`, `f(l) = l + 2 tau q(w)` and `f[a, b] = 1 - q[w_a, w_b]`, where `q` is 0
//! for `w <= 0`, `Q(w) = w^6 - 3 w^5 + 5/2 w^4` up to 1 and `w - 1/2` beyond (`int_0^w s`, since
//! `1 - s(u) = s(1 - u)`). Only eigenvectors below `2 tau` enter, with weights that vanish
//! there like `w^4` (values) and `w^3` (derivatives).
//!
//! MultiOptPy: no counterpart (new in mopt-rs 2.2.0).
//!
//! This file is part of mopt-rs.
//! Copyright (C) 2023-2026 ss0832
//! SPDX-License-Identifier: GPL-3.0-or-later

use faer::Mat;

use crate::error::MoptResult;
use crate::math::linalg::{mul, symmetric_eigen, DenseLlt};

/// The floor of the overlap spectrum (dimensionless): the smallest eigenvalue of the metric is at
/// least this, and the metric is the overlap where its smallest eigenvalue is at least `2 TAU`.
pub const TAU: f64 = 1e-5;

/// `Q(w) = int_0^w s(u) du` on `[0, 1]`.
fn primitive(w: f64) -> f64 {
    let w2 = w * w;
    w2 * w2 * (2.5 + w * (w - 3.0))
}

/// `q(w)`, `q'`, `q''`, `q'''` (module documentation).
fn excess(w: f64) -> [f64; 4] {
    if w <= 0.0 {
        [0.0; 4]
    } else if w >= 1.0 {
        [w - 0.5, 1.0, 0.0, 0.0]
    } else {
        let v = 1.0 - w;
        [
            primitive(w),
            w * w * w * (10.0 + w * (6.0 * w - 15.0)),
            30.0 * w * w * v * v,
            60.0 * w * v * (1.0 - 2.0 * w),
        ]
    }
}

/// The divided difference `q[a, b]`, stable for arguments that are close or equal.
fn excess_divided(a: f64, b: f64) -> f64 {
    let (x, y) = if a <= b { (a, b) } else { (b, a) };
    if y <= 0.0 {
        0.0
    } else if x >= 1.0 {
        1.0
    } else if x <= 0.0 {
        // q(x) = 0.
        excess(y)[0] / (y - x)
    } else if y >= 1.0 {
        // Q(w) = w - 1/2 + Q(1 - w).
        1.0 - primitive(1.0 - x) / (y - x)
    } else {
        // w^n[x, y] = sum_k x^k y^(n-1-k).
        let h3 = (x * x + y * y) * (x + y);
        let h4 = y * h3 + x * x * x * x;
        let h5 = y * h4 + x * x * x * x * x;
        h5 - 3.0 * h4 + 2.5 * h3
    }
}

fn reduced(l: f64, tau: f64) -> f64 {
    1.0 - l / (2.0 * tau)
}

/// `f(l)`, `f'`, `f''`, `f'''` of the floor `tau` (module documentation).
pub fn derivatives(l: f64, tau: f64) -> [f64; 4] {
    let [q0, q1, q2, q3] = excess(reduced(l, tau));
    let d = 2.0 * tau;
    [l + d * q0, 1.0 - q1, q2 / d, -q3 / (d * d)]
}

/// The divided difference `f[a, b]` (`f'(a)` at equal arguments), stable where they are close.
pub fn divided_difference(a: f64, b: f64, tau: f64) -> f64 {
    1.0 - excess_divided(reduced(a, tau), reduced(b, tau))
}

/// The floored metric of an overlap with an eigenvalue below `2 tau`.
#[derive(Debug, Clone, PartialEq)]
pub struct MetricFloor {
    /// The floor.
    pub tau: f64,
    /// The eigenvalues `l` of the overlap (not floored).
    pub values: Vec<f64>,
    /// Its eigenvectors (columns).
    pub vectors: Mat<f64>,
    /// `S' = U diag(f(l)) U^T`.
    pub metric: Mat<f64>,
}

impl MetricFloor {
    /// The floor `tau` on `overlap`; `None` where every eigenvalue is at least `2 tau` (the
    /// metric is then the overlap itself) and for `tau <= 0`.
    pub fn of(overlap: &Mat<f64>, tau: f64) -> MoptResult<Option<Self>> {
        let n = overlap.nrows();
        if tau <= 0.0 || n == 0 {
            return Ok(None);
        }
        let shifted = Mat::from_fn(n, n, |i, j| {
            overlap[(i, j)] - if i == j { 2.0 * tau } else { 0.0 }
        });
        if DenseLlt::new(shifted.as_ref()).is_some() {
            return Ok(None);
        }
        let (w, vectors) = symmetric_eigen(overlap)?;
        let values: Vec<f64> = w.iter().copied().collect();
        let low: Vec<usize> = (0..n).filter(|&k| values[k] < 2.0 * tau).collect();
        if low.is_empty() {
            return Ok(None);
        }
        let mut metric = overlap.clone();
        for &k in &low {
            let g = 2.0 * tau * excess(reduced(values[k], tau))[0];
            for j in 0..n {
                for i in 0..n {
                    metric[(i, j)] += g * vectors[(i, k)] * vectors[(j, k)];
                }
            }
        }
        Ok(Some(Self {
            tau,
            values,
            vectors,
            metric,
        }))
    }

    /// The smallest eigenvalue of the overlap.
    pub fn smallest(&self) -> f64 {
        self.values.iter().fold(f64::INFINITY, |m, &l| m.min(l))
    }

    /// The Daleckii-Krein map `M -> U [F o (U^T M U)] U^T`, `F_ij = f[l_i, l_j]`: the derivative
    /// `dS'` of `dS`, and (self-adjoint) the weight of `S` of a weight of `S'`. `M` need not be
    /// symmetric.
    pub fn transform(&self, m: &Mat<f64>) -> Mat<f64> {
        let n = self.values.len();
        let u = self.vectors.as_ref();
        let inner = mul(mul(u.transpose(), m.as_ref()).as_ref(), u);
        let w: Vec<f64> = self.values.iter().map(|&l| reduced(l, self.tau)).collect();
        let change = Mat::from_fn(n, n, |i, j| excess_divided(w[i], w[j]) * inner[(i, j)]);
        let back = mul(mul(u, change.as_ref()).as_ref(), u.transpose());
        Mat::from_fn(n, n, |i, j| m[(i, j)] - back[(i, j)])
    }

    /// The note of the calculator: that the floor acts, the smallest eigenvalue and the closest
    /// two atoms (`symbols` and `coords` in Bohr).
    pub fn note(&self, symbols: &[&str], coords: &[[f64; 3]]) -> String {
        let pair = closest_atoms(coords)
            .map_or_else(String::new, |p| format!("; {}", pair_text(symbols, p)));
        format!(
            "g-xTB: the basis is nearly linearly dependent at this structure (smallest eigenvalue \
             of the overlap {:.2e}); the metric of the SCF is floored smoothly at {:.0e} \
             (energy and derivatives are those of the floored metric){pair}",
            self.smallest(),
            self.tau
        )
    }
}

/// The closest two atoms of `coords` (Bohr) and their distance.
pub fn closest_atoms(coords: &[[f64; 3]]) -> Option<(usize, usize, f64)> {
    let mut best: Option<(usize, usize, f64)> = None;
    for a in 0..coords.len() {
        for b in a + 1..coords.len() {
            let r = (0..3)
                .map(|k| (coords[a][k] - coords[b][k]).powi(2))
                .sum::<f64>()
                .sqrt();
            if best.is_none_or(|(_, _, d)| r < d) {
                best = Some((a, b, r));
            }
        }
    }
    best
}

fn pair_text(symbols: &[&str], (a, b, r): (usize, usize, f64)) -> String {
    format!(
        "the closest atoms are {}{} and {}{}, {:.2e} Angstrom apart",
        symbols.get(a).unwrap_or(&""),
        a + 1,
        symbols.get(b).unwrap_or(&""),
        b + 1,
        r * crate::domain::Units::BOHR_TO_ANGSTROM
    )
}

/// What an error of an evaluation says where two atoms are closer than 0.1 Angstrom (no molecule
/// has such a distance; the energy is dominated by the diverging repulsion, 1e2 to 1e10 Eh).
pub fn collision(symbols: &[&str], coords: &[[f64; 3]]) -> Option<String> {
    let pair = closest_atoms(coords)?;
    (pair.2 * crate::domain::Units::BOHR_TO_ANGSTROM < 0.1)
        .then(|| format!("atoms on top of each other ({})", pair_text(symbols, pair)))
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::super::density::tests::Rng;
    use super::super::functional::tests::layer_of;
    use super::super::scf::gates::{geometry_of, golden};
    use super::*;
    use crate::core_infra::json::JsonValue;

    /// `f` against its definition (the integral of the smoothstep), its derivatives against
    /// differences and continuous to third order at the ends, the divided differences against
    /// their definition and, for close arguments on both sides of every seam, `f'`.
    #[test]
    fn the_floor_and_its_divided_differences_are_consistent() {
        let tau = 1e-2;
        let s = |u: f64| u * u * u * (10.0 + u * (6.0 * u - 15.0));
        let f = |l: f64| derivatives(l, tau)[0];
        for l in [
            -0.03, -1e-9, 0.0, 1e-5, 3e-3, 1e-2, 1.6e-2, 1.9999e-2, 2e-2, 0.3,
        ] {
            let t = (l / (2.0 * tau)).clamp(0.0, 1.0);
            let n = 2000;
            let mut integral = 0.0;
            for k in 0..n {
                // Gauss-Legendre with two points per interval.
                for x in [0.5 - 0.5 / 3.0_f64.sqrt(), 0.5 + 0.5 / 3.0_f64.sqrt()] {
                    integral += 0.5 * t / f64::from(n) * s(t * (f64::from(k) + x) / f64::from(n));
                }
            }
            let expected = if l >= 2.0 * tau {
                l
            } else {
                tau + 2.0 * tau * integral
            };
            assert!((f(l) - expected).abs() < 1e-13, "{l}: {} {expected}", f(l));
            assert!(f(l) >= tau * (1.0 - 1e-12), "{l}");
        }
        assert!(derivatives(0.3, tau) == [0.3, 1.0, 0.0, 0.0]);
        for (l, expected) in [
            (2.0 * tau, [2.0 * tau, 1.0, 0.0, 0.0]),
            (0.0, [tau, 0.0, 0.0, 0.0]),
        ] {
            let d = derivatives(l, tau);
            for k in 0..4 {
                assert!((d[k] - expected[k]).abs() < 1e-12, "{l} {k}: {d:?}");
            }
        }
        let h = 1e-6;
        for l in [-2e-3, 1e-3, 4e-3, 9e-3, 1.4e-2, 1.8e-2, 2.5e-2] {
            let (d, p, m) = (
                derivatives(l, tau),
                derivatives(l + h, tau),
                derivatives(l - h, tau),
            );
            for k in 0..3 {
                let fd = (p[k] - m[k]) / (2.0 * h);
                let scale = tau.powi(-(k as i32));
                assert!(
                    (fd - d[k + 1]).abs() < 1e-5 * scale,
                    "{l} {k}: {fd} {}",
                    d[k + 1]
                );
            }
        }
        let points = [
            -0.02, -1e-3, 0.0, 2e-3, 7e-3, 1.1e-2, 1.7e-2, 2e-2, 2.3e-2, 0.4,
        ];
        for a in points {
            for b in points {
                let dd = divided_difference(a, b, tau);
                assert!(dd == divided_difference(b, a, tau));
                if a == b {
                    assert!((dd - derivatives(a, tau)[1]).abs() < 1e-14, "{a}");
                } else {
                    assert!((dd - (f(a) - f(b)) / (a - b)).abs() < 1e-12, "{a} {b}");
                }
                assert!((0.0..=1.0 + 1e-15).contains(&dd));
            }
            for gap in [1e-5, 1e-9, 1e-13, 1e-17] {
                let dd = divided_difference(a - gap, a + gap, tau);
                let d = derivatives(a, tau);
                // f[a-g, a+g] = f' + g^2 f'''/6 + ...; f''' is bounded by 60/(4 tau^2).
                let bound = 1e-13 + gap * gap * 60.0 / (4.0 * tau * tau);
                assert!((dd - d[1]).abs() <= bound, "{a} {gap}: {dd} {}", d[1]);
            }
        }
    }

    /// `transform` is the derivative of the metric (differences on a random overlap with
    /// eigenvalues in the bend, below it, above it and negative) and self-adjoint; an overlap
    /// whose eigenvalues are at least `2 tau` has no floor, nor has any for `tau = 0`.
    #[test]
    fn the_transformation_is_the_derivative_of_the_metric() {
        let tau = 1e-2;
        let mut rng = Rng(77);
        let n = 7;
        let (_, u) = symmetric_eigen(&rng.symmetric(n)).unwrap();
        let spectrum = [-0.004, 0.003, 0.008, 0.0081, 0.017, 0.3, 1.2];
        let of = |l: &[f64]| -> Mat<f64> {
            Mat::from_fn(n, n, |i, j| {
                (0..n).map(|k| u[(i, k)] * l[k] * u[(j, k)]).sum()
            })
        };
        let s = of(&spectrum);
        let floor = MetricFloor::of(&s, tau).unwrap().unwrap();
        assert!((floor.smallest() + 0.004).abs() < 1e-14);
        let (w, _) = symmetric_eigen(&floor.metric).unwrap();
        let mut expected: Vec<f64> = spectrum.iter().map(|&l| derivatives(l, tau)[0]).collect();
        expected.sort_by(f64::total_cmp);
        for (a, b) in w.iter().zip(&expected) {
            assert!((a - b).abs() < 1e-14, "{a} {b}");
        }
        let ds = rng.symmetric(n);
        let at = |t: f64| {
            let x = Mat::from_fn(n, n, |i, j| s[(i, j)] + t * ds[(i, j)]);
            MetricFloor::of(&x, tau).unwrap().unwrap().metric
        };
        let h = 1e-5;
        let (p1, m1, p2, m2) = (at(h), at(-h), at(2.0 * h), at(-2.0 * h));
        let d = floor.transform(&ds);
        let mut worst = 0.0_f64;
        for i in 0..n {
            for j in 0..n {
                let fd = (8.0 * (p1[(i, j)] - m1[(i, j)]) - (p2[(i, j)] - m2[(i, j)])) / (12.0 * h);
                worst = worst.max((fd - d[(i, j)]).abs());
            }
        }
        // Self-adjoint on matrices that are not symmetric.
        let omega = Mat::from_fn(n, n, |_, _| rng.next());
        let other = Mat::from_fn(n, n, |_, _| rng.next());
        let dot = |a: &Mat<f64>, b: &Mat<f64>| -> f64 {
            (0..n)
                .flat_map(|i| (0..n).map(move |j| (i, j)))
                .map(|e| a[e] * b[e])
                .sum()
        };
        let adjoint =
            (dot(&omega, &floor.transform(&other)) - dot(&floor.transform(&omega), &other)).abs();
        println!("dS' against differences {worst:.1e}, self-adjoint {adjoint:.1e}");
        assert!(worst <= 1e-9 && adjoint <= 1e-13, "{worst:e} {adjoint:e}");
        let ordinary = of(&[0.02, 0.021, 0.1, 0.2, 0.5, 1.0, 2.0]);
        assert!(MetricFloor::of(&ordinary, 0.0099).unwrap().is_none());
        assert!(MetricFloor::of(&s, 0.0).unwrap().is_none());
    }

    /// The smallest eigenvalues of the overlap: the official set (metals with d shells among
    /// it), CeF4 (f shells), all of them with every distance at 60 %, and a chain of 101 atoms;
    /// all at least 1000 times above `2 TAU`, and none has a floor.
    #[test]
    fn the_floor_is_far_from_every_ordinary_structure() {
        let smallest = |numbers: &[u8], coords: &[[f64; 3]], charge: i32, m: u32| -> f64 {
            let layer = layer_of(numbers, coords, charge, m);
            assert!(layer.metric_floor.is_none());
            let (w, _) = symmetric_eigen(&layer.integrals.overlap).unwrap();
            w.iter().fold(f64::INFINITY, |m, &v| m.min(v))
        };
        let number = |v: &JsonValue, key: &str| v.get(key).and_then(JsonValue::as_f64);
        let items = |doc: &JsonValue, key: &str| -> Vec<JsonValue> {
            doc.get(key).and_then(JsonValue::as_array).unwrap().to_vec()
        };
        let mut cases = items(&golden("official"), "entries");
        cases.extend(items(&golden("intermediates"), "cases"));
        let mut least = [f64::INFINITY; 2];
        for e in &cases {
            let (numbers, coords) = geometry_of(e);
            let charge = number(e, "charge").unwrap_or(0.0) as i32;
            let unpaired = number(e, "unpaired_electrons").unwrap_or(0.0) as u32;
            let mut line = format!(
                "{:<22}",
                e.get("name").and_then(JsonValue::as_str).unwrap_or("")
            );
            for (k, scale) in [1.0, 0.6].into_iter().enumerate() {
                let x: Vec<[f64; 3]> = coords.iter().map(|r| r.map(|v| scale * v)).collect();
                let w = smallest(&numbers, &x, charge, unpaired + 1);
                line += &format!("  x {scale}: {w:.3e}");
                least[k] = least[k].min(w);
            }
            println!("{line}");
        }
        // C33H68.
        let (mut numbers, mut chain) = (Vec::new(), Vec::new());
        for i in 0..33 {
            let (x, s) = (2.40 * f64::from(i), if i % 2 == 0 { 1.0 } else { -1.0 });
            numbers.extend([6u8, 1, 1]);
            chain.extend([
                [x, 0.79 * s, 0.0],
                [x, 1.98 * s, 1.68],
                [x, 1.98 * s, -1.68],
            ]);
        }
        numbers.extend([1, 1]);
        chain.extend([[-1.68, -0.40, 0.0], [2.40 * 32.0 + 1.68, -0.40, 0.0]]);
        let long = smallest(&numbers, &chain, 0, 1);
        println!(
            "smallest eigenvalues: reference molecules {:.3e}, at 60 % {:.3e}, C33H68 {long:.3e}",
            least[0], least[1]
        );
        assert!(
            least[0].min(least[1]).min(long) > 1000.0 * 2.0 * TAU,
            "{least:?} {long:e}"
        );
    }
}

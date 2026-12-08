//! Several starting arrangements of the atomic spins of a G solution, and the lowest of the
//! solutions they reach (`-calc_opt spin_search=N`).
//!
//! The SCF of the G reference has many solutions: every arrangement of the atomic spins that is a
//! minimum of the energy. The second-order method goes on from a saddle point, so that what it
//! ends at is a minimum, but not the lowest one; which one it is depends on the start
//! (`spin_texture`, all spins along z without it). With `spin_search=N` the first structure of a
//! run is solved from the given start and from up to `N` others, and the lowest solution is kept;
//! the later structures start from the density of the one before, and stay on it.
//!
//! The magnetic atoms are those with a moment of at least [`SITE_MOMENT`] in the solution from the
//! given start, so that the multiplicity of the run (the seed of the G guess) must give the atoms
//! their moments: a closed shell has none, and nothing is searched. The other starts
//! ([`textures`]) are, in this order:
//!
//! - the two-colouring of the magnetic atoms (a neighbour of an up atom points down), where one
//!   exists;
//! - coplanar spins that turn by `2 pi / M` from atom to atom around the axis of the ring of the
//!   `M >= 3` magnetic atoms (120 degrees for a triangle), and spins that point away from the
//!   centre of the atoms;
//! - the collinear arrangements with one spin turned over (and then with two), up to a global
//!   turn;
//! - random directions from a fixed sequence, the same in every run.
//!
//! MultiOptPy: no counterpart (new in mopt-rs 2.2.0).
//!
//! This file is part of mopt-rs.
//! Copyright (C) 2023-2026 ss0832
//! SPDX-License-Identifier: GPL-3.0-or-later

use std::fmt::Write as _;

use super::density::atomic_magnetization;
use super::functional::Functional;
use super::options::Reference;
use super::scf::{self, ElectronCount, Guess, ScfSettings, ScfSolution};
use super::spin::SpinTexture;
use crate::error::MoptResult;

/// The moment of an atom (e) from which it is a magnetic atom.
pub const SITE_MOMENT: f64 = 0.1;

/// Two energies closer than this (Hartree) are the same solution for the report.
const SAME: f64 = 1e-6;

/// A start of the search.
#[derive(Debug, Clone, PartialEq)]
pub struct Start {
    /// What it is, for the report.
    pub name: String,
    /// The spin directions.
    pub texture: SpinTexture,
}

/// A solution of the search, for the report.
#[derive(Debug, Clone, PartialEq)]
pub struct Found {
    /// The start it came from.
    pub start: String,
    /// Its energy (Hartree), or the error of an SCF that failed.
    pub energy: Result<f64, String>,
}

/// The magnetic atoms: those with a moment of at least [`SITE_MOMENT`].
pub fn sites(moments: &[[f64; 3]]) -> Vec<usize> {
    (0..moments.len())
        .filter(|&a| {
            let m = moments[a];
            (m[0] * m[0] + m[1] * m[1] + m[2] * m[2]).sqrt() >= SITE_MOMENT
        })
        .collect()
}

/// The moments of the atoms of `solution` (per atom).
fn moments(functional: &Functional<'_>, solution: &ScfSolution) -> Vec<[f64; 3]> {
    atomic_magnetization(
        &functional.geom.layout,
        &solution.evaluation.populations.shell_magnetization,
    )
}

/// Deterministic numbers in `[-1, 1]` (a fixed sequence, the same on every machine).
struct Sequence(u64);

impl Sequence {
    fn next(&mut self) -> f64 {
        // xorshift64.
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        let unit = (self.0 >> 11) as f64 / (1_u64 << 53) as f64;
        2.0 * unit - 1.0
    }

    /// A direction, uniform on the sphere.
    fn direction(&mut self) -> [f64; 3] {
        loop {
            let v = [self.next(), self.next(), self.next()];
            let n = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
            if n > 0.1 && n <= 1.0 {
                return [v[0] / n, v[1] / n, v[2] / n];
            }
        }
    }
}

fn sub(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

fn dot(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn cross(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

fn unit(v: [f64; 3]) -> Option<[f64; 3]> {
    let n = dot(v, v).sqrt();
    (n > 1e-6).then(|| [v[0] / n, v[1] / n, v[2] / n])
}

/// The sites with a direction along `+z`, or the reverse where `flipped` says so; the atoms that
/// are no sites keep `+z`.
fn collinear(n_atoms: usize, sites: &[usize], flipped: &dyn Fn(usize) -> bool) -> SpinTexture {
    let mut t = SpinTexture::collinear(n_atoms);
    for (k, &a) in sites.iter().enumerate() {
        if flipped(k) {
            t.directions[a] = [0.0, 0.0, -1.0];
        }
    }
    t
}

/// The order of the sites around the axis of their ring, and the axis: the normal of the plane
/// that fits them, the sites by their angle about it. `None` where the sites have no plane (two
/// sites, or sites on a line).
fn ring(coords: &[[f64; 3]], sites: &[usize]) -> Option<(Vec<usize>, [f64; 3])> {
    let m = sites.len();
    if m < 3 {
        return None;
    }
    let mut centre = [0.0; 3];
    for &a in sites {
        for k in 0..3 {
            centre[k] += coords[a][k] / m as f64;
        }
    }
    // The normal: the sum of the cross products of successive differences, or of pairs where
    // these cancel.
    let mut normal = [0.0_f64; 3];
    for i in 0..m {
        for j in 0..i {
            let c = cross(sub(coords[sites[j]], centre), sub(coords[sites[i]], centre));
            // Every triple product with a sign, so that a flat ring adds up and a round body
            // does not.
            let sign = if dot(c, normal) < 0.0 { -1.0 } else { 1.0 };
            for k in 0..3 {
                normal[k] += sign * c[k];
            }
        }
    }
    let normal = unit(normal)?;
    let x = sites.iter().find_map(|&a| {
        let d = sub(coords[a], centre);
        let h = dot(d, normal);
        unit([
            d[0] - h * normal[0],
            d[1] - h * normal[1],
            d[2] - h * normal[2],
        ])
    })?;
    let y = cross(normal, x);
    let mut order: Vec<usize> = (0..m).collect();
    let angle = |k: usize| {
        let d = sub(coords[sites[k]], centre);
        libm::atan2(dot(d, y), dot(d, x))
    };
    order.sort_by(|&a, &b| angle(a).total_cmp(&angle(b)));
    Some((order, normal))
}

/// Two colours of the sites such that every site has a neighbour of the other colour; the
/// neighbours of a site are those within 1.15 times the distance to the nearest one. `None` where
/// the graph has an odd ring, or no second colour.
fn two_colours(coords: &[[f64; 3]], sites: &[usize]) -> Option<Vec<bool>> {
    let m = sites.len();
    if m < 2 {
        return None;
    }
    let d = |i: usize, j: usize| {
        let v = sub(coords[sites[i]], coords[sites[j]]);
        dot(v, v).sqrt()
    };
    let near: Vec<f64> = (0..m)
        .map(|i| {
            (0..m)
                .filter(|&j| j != i)
                .map(|j| d(i, j))
                .fold(f64::INFINITY, f64::min)
        })
        .collect();
    let neighbours = |i: usize| -> Vec<usize> {
        (0..m)
            .filter(|&j| j != i && d(i, j) <= 1.15 * near[i].max(near[j]))
            .collect()
    };
    let mut colour: Vec<Option<bool>> = vec![None; m];
    for start in 0..m {
        if colour[start].is_some() {
            continue;
        }
        colour[start] = Some(false);
        let mut stack = vec![start];
        while let Some(i) = stack.pop() {
            for j in neighbours(i) {
                match (colour[i], colour[j]) {
                    (Some(c), None) => {
                        colour[j] = Some(!c);
                        stack.push(j);
                    }
                    (Some(a), Some(b)) if a == b => return None,
                    _ => {}
                }
            }
        }
    }
    let colours: Vec<bool> = colour.into_iter().map(|c| c.unwrap_or(false)).collect();
    colours.iter().any(|&c| c).then_some(colours)
}

/// Up to `count` other starts for the magnetic atoms `sites` of the structure `coords` (Bohr).
pub fn textures(coords: &[[f64; 3]], sites: &[usize], count: usize) -> Vec<Start> {
    let n = coords.len();
    let m = sites.len();
    let mut out: Vec<Start> = Vec::new();
    let mut push = |name: String, texture: SpinTexture| {
        // A start that is the first one, or another one, up to a turn of all spins, is left out.
        let up = |t: &SpinTexture| -> Vec<f64> {
            let first = t.directions[sites[0]];
            sites.iter().map(|&a| dot(t.directions[a], first)).collect()
        };
        let differs = |a: &[f64], b: &[f64]| a.iter().zip(b).any(|(x, y)| (x - y).abs() > 1e-6);
        let mine = up(&texture);
        let collinear_start = vec![1.0; m];
        if differs(&mine, &collinear_start)
            && !out.iter().any(|s: &Start| !differs(&mine, &up(&s.texture)))
        {
            out.push(Start { name, texture });
        }
    };
    if m == 0 || count == 0 {
        return out;
    }
    if let Some(colours) = two_colours(coords, sites) {
        push(
            "two colours".to_string(),
            collinear(n, sites, &|k| colours[k]),
        );
    }
    if let Some((order, normal)) = ring(coords, sites) {
        let x = order.iter().find_map(|&k| {
            let mut centre = [0.0; 3];
            for &a in sites {
                for c in 0..3 {
                    centre[c] += coords[a][c] / m as f64;
                }
            }
            let d = sub(coords[sites[k]], centre);
            let h = dot(d, normal);
            unit([
                d[0] - h * normal[0],
                d[1] - h * normal[1],
                d[2] - h * normal[2],
            ])
        });
        if let Some(x) = x {
            let y = cross(normal, x);
            let mut t = SpinTexture::collinear(n);
            for (position, &k) in order.iter().enumerate() {
                let a = std::f64::consts::TAU * position as f64 / m as f64;
                let (s, c) = (libm::sin(a), libm::cos(a));
                t.directions[sites[k]] = [
                    c * x[0] + s * y[0],
                    c * x[1] + s * y[1],
                    c * x[2] + s * y[2],
                ];
            }
            push("ring".to_string(), t);
        }
        let mut centre = [0.0; 3];
        for &a in sites {
            for c in 0..3 {
                centre[c] += coords[a][c] / m as f64;
            }
        }
        let mut t = SpinTexture::collinear(n);
        let mut whole = true;
        for &a in sites {
            match unit(sub(coords[a], centre)) {
                Some(d) => t.directions[a] = d,
                None => whole = false,
            }
        }
        if whole {
            push("radial".to_string(), t);
        }
    }
    for k in 1..m {
        push(
            format!("atom {} down", sites[k] + 1),
            collinear(n, sites, &|i| i == k),
        );
    }
    for i in 1..m {
        for j in 1..i {
            push(
                format!("atoms {} and {} down", sites[j] + 1, sites[i] + 1),
                collinear(n, sites, &|k| k == i || k == j),
            );
        }
    }
    let mut sequence = Sequence(0x9E37_79B9_7F4A_7C15);
    let mut tries = 0;
    while out.len() < count && tries < 10 * count {
        tries += 1;
        let mut t = SpinTexture::collinear(n);
        for &a in sites {
            t.directions[a] = sequence.direction();
        }
        out.push(Start {
            name: format!("random {tries}"),
            texture: t,
        });
    }
    out.truncate(count);
    out
}

/// The lowest solution from the start `base` and from up to `count` others ([`textures`]), and the
/// lines for the notes. The first SCF is the one a run without the search does.
pub fn search(
    functional: &Functional<'_>,
    electrons: ElectronCount,
    settings: &ScfSettings,
    base: SpinTexture,
    count: usize,
) -> MoptResult<(ScfSolution, Vec<String>)> {
    let solve = |texture: SpinTexture| {
        scf::solve(
            functional,
            Reference::Generalized,
            electrons,
            settings,
            Guess::Texture(texture),
            false,
        )
    };
    let mut best = solve(base)?;
    let first = moments(functional, &best);
    let magnetic = sites(&first);
    let mut lines = Vec::new();
    if magnetic.is_empty() {
        lines.push(
            "spin_search: the solution has no magnetic atom (no moment of 0.1 e or more); \
             nothing to search (the multiplicity of the run gives the atoms their moments)"
                .to_string(),
        );
        return Ok((best, lines));
    }
    let mut found = vec![Found {
        start: "given start".to_string(),
        energy: Ok(best.energies.total()),
    }];
    let mut chosen = 0;
    for start in textures(&functional.geom.coords, &magnetic, count) {
        match solve(start.texture) {
            Ok(solution) => {
                let energy = solution.energies.total();
                if energy < best.energies.total() - SAME {
                    chosen = found.len();
                    best = solution;
                }
                found.push(Found {
                    start: start.name,
                    energy: Ok(energy),
                });
            }
            Err(error) => found.push(Found {
                start: start.name,
                energy: Err(error.to_string()),
            }),
        }
    }
    lines.push(report(&magnetic, &found, chosen));
    Ok((best, lines))
}

/// The table of a search.
fn report(magnetic: &[usize], found: &[Found], chosen: usize) -> String {
    let lowest = found
        .iter()
        .filter_map(|f| f.energy.as_ref().ok().copied())
        .fold(f64::INFINITY, f64::min);
    let mut s = format!(
        "spin_search: {} starting arrangement(s) of the spins of {} magnetic atom(s) ({}); the \
         energies are above the lowest one",
        found.len(),
        magnetic.len(),
        magnetic
            .iter()
            .map(|a| (a + 1).to_string())
            .collect::<Vec<_>>()
            .join(", ")
    );
    for (k, f) in found.iter().enumerate() {
        let mark = if k == chosen { "  <- kept" } else { "" };
        let _ = match &f.energy {
            Ok(e) => write!(
                s,
                "\n  {:<24} {e:>18.10} Hartree  {:+.3e}{mark}",
                f.start,
                e - lowest
            ),
            Err(reason) => write!(
                s,
                "\n  {:<24} {:>18}  {}",
                f.start,
                "failed",
                reason.lines().next().unwrap_or("")
            ),
        };
    }
    s
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;

    const TRIANGLE: [[f64; 3]; 3] = [
        [0.0, 0.0, 0.0],
        [4.0, 0.0, 0.0],
        [2.0, 3.464_101_615_137_754, 0.0],
    ];

    fn product(t: &SpinTexture, a: usize, b: usize) -> f64 {
        dot(t.directions[a], t.directions[b])
    }

    #[test]
    fn a_triangle_gets_the_120_degree_start_and_no_two_colours() {
        let starts = textures(&TRIANGLE, &[0, 1, 2], 8);
        assert!(starts.iter().all(|s| s.name != "two colours"), "{starts:?}");
        let ring = starts.iter().find(|s| s.name == "ring").unwrap();
        for (a, b) in [(0, 1), (1, 2), (0, 2)] {
            assert!((product(&ring.texture, a, b) + 0.5).abs() < 1e-12);
        }
        assert_eq!(starts.len(), 8);
        // The same in every run, and no two of them the same up to a turn (the random ones are
        // not compared).
        assert_eq!(starts, textures(&TRIANGLE, &[0, 1, 2], 8));
        let names: Vec<&str> = starts.iter().map(|s| s.name.as_str()).collect();
        assert!(names.contains(&"atom 2 down") && names.contains(&"atom 3 down"));
        for s in &starts {
            for &a in &[0_usize, 1, 2] {
                let n = dot(s.texture.directions[a], s.texture.directions[a]);
                assert!((n - 1.0).abs() < 1e-12);
            }
        }
    }

    #[test]
    fn a_chain_is_coloured_and_a_single_atom_has_random_starts_only() {
        let chain: Vec<[f64; 3]> = (0..4).map(|k| [3.0 * f64::from(k), 0.0, 0.0]).collect();
        let starts = textures(&chain, &[0, 1, 2, 3], 3);
        assert_eq!(starts[0].name, "two colours");
        let t = &starts[0].texture;
        assert!(product(t, 0, 1) < -0.9 && product(t, 0, 2) > 0.9);
        // A line has no ring.
        assert!(starts.iter().all(|s| s.name != "ring"));
        let alone = textures(&[[0.0; 3]], &[0], 2);
        assert!(
            alone.iter().all(|s| s.name.starts_with("random")),
            "{alone:?}"
        );
        assert!(textures(&chain, &[], 3).is_empty());
    }

    #[test]
    fn a_report_marks_the_kept_start() {
        let found = vec![
            Found {
                start: "given start".to_string(),
                energy: Ok(-1.0),
            },
            Found {
                start: "ring".to_string(),
                energy: Ok(-1.5),
            },
            Found {
                start: "radial".to_string(),
                energy: Err("the SCF did not converge".to_string()),
            },
        ];
        let text = report(&[0, 1, 2], &found, 1);
        assert!(text.contains("ring") && text.contains("<- kept") && text.contains("failed"));
        assert!(text.contains("+5.000e-1"), "{text}");
    }
}

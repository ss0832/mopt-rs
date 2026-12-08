//! Topological indices of the hydrogen-depleted molecular graph ([`crate::graph::HeavyGraph`];
//! for a structure of several parts, of its largest part), and the information indices of the
//! hydrogen-filled graph. `n` atoms, `m` bonds, `d_ij` the topological distance, `delta_i` the
//! vertex degree (heavy neighbours), `s_i = sum_j d_ij` the distance sum, `e_i = max_j d_ij` the
//! eccentricity.
//!
//! - Wiener index `W = sum_{i<j} d_ij` (H. Wiener, J. Am. Chem. Soc. 1947, 69, 17, DOI:
//!   10.1021/ja01193a005; the distance form of H. Hosoya, Bull. Chem. Soc. Jpn. 1971, 44, 2332)
//!   and the mean distance `W / (n (n - 1) / 2)`.
//! - Balaban's `J = m / (mu + 1) sum_bonds (s_i s_j)^(-1/2)`, `mu = m - n + 1` (A. T. Balaban,
//!   Chem. Phys. Lett. 1982, 89, 399, DOI: 10.1016/0009-2614(82)80009-2).
//! - Harary index `H = sum_{i<j} 1 / d_ij` (D. Plavsic, S. Nikolic, N. Trinajstic, Z. Mihalic,
//!   J. Math. Chem. 1993, 12, 235, DOI: 10.1007/BF01164638).
//! - Zagreb indices `M1 = sum_i delta_i^2`, `M2 = sum_bonds delta_i delta_j` (I. Gutman,
//!   N. Trinajstic, Chem. Phys. Lett. 1972, 17, 535, DOI: 10.1016/0009-2614(72)85099-1;
//!   I. Gutman, B. Ruscic, N. Trinajstic, C. F. Wilcox, J. Chem. Phys. 1975, 62, 3399, DOI:
//!   10.1063/1.430994).
//! - Connectivity indices: `chi = sum over the subgraphs of a type of prod_atoms delta^(-1/2)`
//!   (M. Randic, J. Am. Chem. Soc. 1975, 97, 6609, DOI: 10.1021/ja00856a001, order 1; L. B. Kier,
//!   L. H. Hall, W. J. Murray, M. Randic, J. Pharm. Sci. 1975, 64, 1971, DOI:
//!   10.1002/jps.2600641214, the orders and types): the paths of 0 to 4 bonds, the clusters of
//!   3 and 4 bonds (a centre with three or four of its neighbours) and the path-clusters of 4
//!   bonds (a centre with three neighbours, one of them with a further neighbour). The valence
//!   indices take `delta_v = (Z_v - q - h) / (Z - Z_v - 1)` (L. B. Kier, L. H. Hall, J. Pharm.
//!   Sci. 1981, 70, 583, DOI: 10.1002/jps.2600700602; J. Pharm. Sci. 1983, 72, 1170, DOI:
//!   10.1002/jps.2600721016) with `Z_v` the valence electrons, `q` the formal charge (taken off
//!   the valence electrons here; to verify against the papers for charged atoms), `h` the
//!   hydrogens; main-group elements only. Sulfur and phosphorus double-bonded to oxygen take
//!   Kier and Hall's values of their higher oxidation states instead (S in a sulfoxide 12/9, in
//!   a sulfone 24/9, P in a phosphoryl group 20/9; Kier and Hall, Molecular Connectivity in
//!   Structure-Activity Analysis, 1986, p. 250, read only as a snippet of the book).
//! - Kier's shape indices `kappa_1 = n (n - 1)^2 / P_1^2`, `kappa_2 = (n - 1)(n - 2)^2 / P_2^2`,
//!   `kappa_3 = (n - 1)(n - 3)^2 / P_3^2` for odd `n`, `(n - 3)(n - 2)^2 / P_3^2` for even `n`,
//!   `P_k` the paths of `k` bonds (L. B. Kier, Quant. Struct.-Act. Relat. 1985, 4, 109, DOI:
//!   10.1002/qsar.19850040303; 1986, 5, 1, DOI: 10.1002/qsar.19860050102); with
//!   `alpha = sum_i (r_i / r_Csp3 - 1)` added to `n` and to `P_k` the kappa-alpha indices, from
//!   the covalent radii of the atoms by hybridization (L. B. Kier, Quant. Struct.-Act. Relat.
//!   1986, 5, 7, DOI: 10.1002/qsar.19860050103; L. H. Hall, L. B. Kier, Rev. Comput. Chem. 1991,
//!   2, 367, DOI: 10.1002/9780470125793.ch9: C 0.77, 0.67, 0.60 for sp3, sp2, sp; N 0.74, 0.62,
//!   0.55; O 0.74, 0.62; F 0.72; Cl 0.99; Br 1.14; I 1.33; P 1.10, 1.00; S 1.04, 0.94 Angstrom,
//!   checked against the table as the U.S. EPA descriptor guide of its TEST software (2008)
//!   reprints it; the papers themselves not read), and the flexibility
//!   `phi = kappa_alpha_1 kappa_alpha_2 / n` (L. B. Kier, Quant. Struct.-Act. Relat. 1989, 8,
//!   221, DOI: 10.1002/qsar.19890080307). Hybridization here (a rule of this crate, not taken
//!   from the papers): sp with a triple bond or two double bonds (C, N), sp2 with a double or
//!   aromatic bond, sp3 otherwise.
//! - Topological radius `R = min e_i`, diameter `D = max e_i`, Petitjean's index `(D - R) / R`
//!   (M. Petitjean, J. Chem. Inf. Comput. Sci. 1992, 32, 331, DOI: 10.1021/ci00008a012), the
//!   eccentric connectivity `sum_i delta_i e_i` (V. Sharma, R. Goswami, A. K. Madan, J. Chem.
//!   Inf. Comput. Sci. 1997, 37, 273, DOI: 10.1021/ci960049h).
//! - Schultz's molecular topological index `MTI = sum_j [v (A + D)]_j` with `v` the degrees
//!   (H. P. Schultz, J. Chem. Inf. Comput. Sci. 1989, 29, 227, DOI: 10.1021/ci00063a012), that
//!   is `M1 + sum_i delta_i s_i`.
//! - Hosoya's `Z`: the number of sets of bonds no two of which share an atom, the empty set
//!   included (H. Hosoya, Bull. Chem. Soc. Jpn. 1971, 44, 2332, DOI: 10.1246/bcsj.44.2332), by
//!   the recursion `Z(G) = Z(G - v) + sum_{u ~ v} Z(G - v - u)` over the connected parts, with
//!   the sets of atoms memoized.
//! - Kirchhoff index `Kf = sum_{i<j} r_ij` of the resistance distances (D. J. Klein, M. Randic,
//!   J. Math. Chem. 1993, 12, 81, DOI: 10.1007/BF01164627), as `n sum_k 1 / mu_k` over the
//!   non-zero eigenvalues of the Laplacian (I. Gutman, B. Mohar, J. Chem. Inf. Comput. Sci.
//!   1996, 36, 982, DOI: 10.1021/ci960007t).
//! - Estrada index `EE = sum_k exp(lambda_k)` of the adjacency matrix (E. Estrada, Chem. Phys.
//!   Lett. 2000, 319, 713, DOI: 10.1016/S0009-2614(00)00158-5).
//! - Path and walk counts (G. Ruecker, C. Ruecker, J. Chem. Inf. Comput. Sci. 1993, 33, 683,
//!   DOI: 10.1021/ci00015a005): the simple paths of 1 to 10 bonds, the total number of simple
//!   paths of one bond or more, and the total walk count `sum_{l=1}^{n-1} mwc_l` with the
//!   molecular walk count `mwc_l = (1/2) sum_ij (A^l)_ij`.
//! - Information indices of the neighbourhoods of order `r = 0..5` (S. C. Basak, A. B. Roy,
//!   J. J. Ghosh, Proc. 2nd Int. Conf. Math. Model. 1979, 2, 851; V. R. Magnuson, D. K. Harriss,
//!   S. C. Basak, in Chemical Applications of Topology and Graph Theory, Elsevier 1983, 178; on
//!   the hydrogen-filled graph): two atoms are equivalent at order `r` when they are of one
//!   element and have the same paths of up to `r` bonds from them (each path the sequence of its
//!   bond orders and elements); with the classes of `n_k` of the `n` atoms the information
//!   content `IC_r = -sum_k (n_k / n) log2(n_k / n)` (C. E. Shannon, Bell Syst. Tech. J. 1948,
//!   27, 379, DOI: 10.1002/j.1538-7305.1948.tb01338.x), `SIC_r = IC_r / log2 n`,
//!   `CIC_r = log2 n - IC_r` and `BIC_r = IC_r / log2 q` with `q` the edges of the multigraph
//!   (a bond of order `k` as `k` edges, aromatic rings in their Kekule form; [`multigraph_edges`];
//!   1.5 per aromatic bond only where the Kekule form is not known).
//!
//! Counting paths can grow without bound on cage-like graphs: the enumeration stops after
//! [`PATH_LIMIT`] paths and the descriptors that need it are not computed (with the reason).
//!
//! MultiOptPy: no counterpart (new in mopt-rs).
//!
//! This file is part of mopt-rs.
//! Copyright (C) 2023-2026 ss0832
//! SPDX-License-Identifier: GPL-3.0-or-later

use std::collections::{BTreeMap, HashMap};

use crate::elements::symbol;
use crate::error::{DescriptorError, Result};
use crate::graph::{distances, for_each_path, BondKind, HeavyGraph, MolGraph, UNREACHABLE};
use crate::matrix::{symmetric_eigen, Matrix};
use crate::properties::valence_electrons;

/// The most simple paths enumerated for the path counts and the connectivity indices.
pub const PATH_LIMIT: usize = 5_000_000;
/// The most sets of atoms memoized for Hosoya's index.
pub const HOSOYA_LIMIT: usize = 2_000_000;

/// The connected hydrogen-depleted graph with its distances.
#[derive(Debug, Clone)]
pub struct Topology {
    /// The graph.
    pub graph: HeavyGraph,
    /// The neighbours of every atom.
    pub nb: Vec<Vec<usize>>,
    /// The degrees.
    pub degree: Vec<usize>,
    /// The topological distances.
    pub dist: Vec<Vec<u32>>,
}

impl Topology {
    /// The topology of the largest part of `g`.
    pub fn new(g: &HeavyGraph) -> Self {
        let graph = g.largest_part();
        let nb = graph.neighbors();
        let degree = graph.degrees();
        let dist = distances(&nb);
        Self {
            graph,
            nb,
            degree,
            dist,
        }
    }

    /// The number of atoms.
    pub fn n(&self) -> usize {
        self.nb.len()
    }

    /// The number of bonds.
    pub fn m(&self) -> usize {
        self.degree.iter().sum::<usize>() / 2
    }

    fn distance_sums(&self) -> Vec<f64> {
        self.dist
            .iter()
            .map(|r| {
                r.iter()
                    .filter(|&&d| d != UNREACHABLE)
                    .map(|&d| f64::from(d))
                    .sum()
            })
            .collect()
    }

    fn eccentricities(&self) -> Vec<u32> {
        self.dist
            .iter()
            .map(|r| {
                r.iter()
                    .copied()
                    .filter(|&d| d != UNREACHABLE)
                    .max()
                    .unwrap_or(0)
            })
            .collect()
    }
}

/// Wiener's index.
pub fn wiener(t: &Topology) -> f64 {
    t.distance_sums().iter().sum::<f64>() / 2.0
}

/// The mean topological distance (NaN for one atom).
pub fn wiener_mean(t: &Topology) -> f64 {
    let n = t.n() as f64;
    if t.n() < 2 {
        return f64::NAN;
    }
    wiener(t) / (n * (n - 1.0) / 2.0)
}

/// Balaban's J (NaN without bonds).
pub fn balaban_j(t: &Topology) -> f64 {
    let m = t.m();
    if m == 0 {
        return f64::NAN;
    }
    let s = t.distance_sums();
    let mu = (m + 1) as f64 - t.n() as f64;
    let mut sum = 0.0;
    for i in 0..t.n() {
        for &j in &t.nb[i] {
            if i < j {
                sum += 1.0 / (s[i] * s[j]).sqrt();
            }
        }
    }
    m as f64 / (mu + 1.0) * sum
}

/// The Harary index.
pub fn harary(t: &Topology) -> f64 {
    let mut h = 0.0;
    for i in 0..t.n() {
        for j in i + 1..t.n() {
            let d = t.dist[i][j];
            if d != UNREACHABLE && d > 0 {
                h += 1.0 / f64::from(d);
            }
        }
    }
    h
}

/// The Zagreb indices `(M1, M2)`.
pub fn zagreb(t: &Topology) -> (f64, f64) {
    let m1 = t.degree.iter().map(|&d| (d * d) as f64).sum();
    let mut m2 = 0.0;
    for i in 0..t.n() {
        for &j in &t.nb[i] {
            if i < j {
                m2 += (t.degree[i] * t.degree[j]) as f64;
            }
        }
    }
    (m1, m2)
}

/// Kier and Hall's valence deltas of sulfur and phosphorus in their higher oxidation states,
/// which the formula does not give: S with one double bond to oxygen (sulfoxide) 12/9, with two
/// or more (sulfone, sulfonate, sulfate) 24/9, P with a double bond to oxygen (phosphoryl) 20/9
/// (L. B. Kier, L. H. Hall, Molecular Connectivity in Structure-Activity Analysis, Research
/// Studies Press 1986, p. 250; derived in J. Pharm. Sci. 1983, 72, 1170).
fn oxidized_delta(t: &Topology, i: usize) -> Option<f64> {
    let oxo = t.graph.adj[i]
        .iter()
        .filter(|&&(j, k)| k == BondKind::Double && t.graph.atoms[j].z == 8)
        .count();
    match (t.graph.atoms[i].z, oxo) {
        (16, 1) => Some(12.0 / 9.0),
        (16, 2..) => Some(24.0 / 9.0),
        (15, 1..) => Some(20.0 / 9.0),
        _ => None,
    }
}

/// The valence delta values of Kier and Hall, or why there are none.
pub fn valence_deltas(t: &Topology) -> Result<Vec<f64>> {
    (0..t.n())
        .map(|i| {
            if let Some(v) = oxidized_delta(t, i) {
                return Ok(v);
            }
            let a = t.graph.atoms[i];
            let zv = valence_electrons(a.z).ok_or_else(|| {
                DescriptorError::new(format!(
                    "no valence delta for {} (main-group elements only)",
                    symbol(a.z)
                ))
            })?;
            let core = f64::from(a.z) - f64::from(zv) - 1.0;
            let v = (f64::from(zv) - f64::from(a.charge) - f64::from(t.graph.hydrogens[i])) / core;
            if v > 0.0 && core > 0.0 {
                Ok(v)
            } else {
                Err(DescriptorError::new(format!(
                    "the valence delta of {} (atom {}) is not positive",
                    symbol(a.z),
                    t.graph.origin[i] + 1
                )))
            }
        })
        .collect()
}

/// What the enumeration of the simple paths gives.
#[derive(Debug, Clone)]
pub struct PathStats {
    /// The paths of 1 to 10 bonds (index 0: one bond).
    pub counts: [f64; 10],
    /// All simple paths of one bond or more (`None` past [`PATH_LIMIT`]).
    pub total: Option<f64>,
    /// The path connectivity indices of 1 to 4 bonds with the degrees.
    pub chi: [f64; 4],
    /// The same with the valence deltas (NaN without them).
    pub chi_v: [f64; 4],
}

/// The paths of the topology `t` (module text), with the valence deltas `dv` where known.
pub fn path_stats(t: &Topology, dv: Option<&[f64]>) -> Result<PathStats> {
    let delta: Vec<f64> = t.degree.iter().map(|&d| d as f64).collect();
    let run = |max_bonds: usize| -> Option<(PathStats, f64)> {
        let mut stats = PathStats {
            counts: [0.0; 10],
            total: None,
            chi: [0.0; 4],
            chi_v: [0.0; 4],
        };
        let mut total = 0.0;
        let complete = for_each_path(&t.nb, max_bonds, PATH_LIMIT, &mut |p| {
            let bonds = p.len() - 1;
            if bonds <= 10 {
                stats.counts[bonds - 1] += 1.0;
            }
            total += 1.0;
            if bonds <= 4 {
                let prod: f64 = p.iter().map(|&a| delta[a]).product();
                stats.chi[bonds - 1] += 1.0 / prod.sqrt();
                if let Some(dv) = dv {
                    let prod: f64 = p.iter().map(|&a| dv[a]).product();
                    stats.chi_v[bonds - 1] += 1.0 / prod.sqrt();
                }
            }
        });
        complete.then_some((stats, total))
    };
    let mut stats = match run(usize::MAX) {
        Some((mut stats, total)) => {
            stats.total = Some(total);
            stats
        }
        // Too many paths: those of up to 10 bonds only.
        None => run(10).map(|(s, _)| s).ok_or_else(|| {
            DescriptorError::new(format!("more than {PATH_LIMIT} paths of up to 10 bonds"))
        })?,
    };
    if dv.is_none() {
        stats.chi_v = [f64::NAN; 4];
    }
    Ok(stats)
}

/// The cluster (3, 4 bonds) and path-cluster (4 bonds) connectivity sums with the deltas `d`.
pub fn cluster_sums(t: &Topology, d: &[f64]) -> [f64; 3] {
    let mut out = [0.0; 3];
    for c in 0..t.n() {
        let nb = &t.nb[c];
        let k = nb.len();
        if k < 3 {
            continue;
        }
        for a in 0..k {
            for b in a + 1..k {
                for e in b + 1..k {
                    let trio = [nb[a], nb[b], nb[e]];
                    let base = d[c] * d[trio[0]] * d[trio[1]] * d[trio[2]];
                    out[0] += 1.0 / base.sqrt();
                    for f in e + 1..k {
                        out[1] += 1.0 / (base * d[nb[f]]).sqrt();
                    }
                    for &y in &trio {
                        for &x in &t.nb[y] {
                            if x != c && !trio.contains(&x) {
                                out[2] += 1.0 / (base * d[x]).sqrt();
                            }
                        }
                    }
                }
            }
        }
    }
    out
}

/// The eight connectivity indices `[0, 1, 2, 3p, 4p, 3c, 4c, 4pc]` with the deltas `d` and the
/// path sums `paths` of 1 to 4 bonds.
pub fn connectivity(t: &Topology, d: &[f64], paths: [f64; 4]) -> Vec<f64> {
    let zero = if d.iter().any(|&x| x <= 0.0) {
        f64::NAN
    } else {
        d.iter().map(|x| 1.0 / x.sqrt()).sum()
    };
    let c = cluster_sums(t, d);
    vec![
        zero, paths[0], paths[1], paths[2], paths[3], c[0], c[1], c[2],
    ]
}

/// Kier's alpha (module text), or why there is none.
pub fn kier_alpha(t: &Topology) -> Result<f64> {
    let mut alpha = 0.0;
    for i in 0..t.n() {
        let z = t.graph.atoms[i].z;
        let kinds: Vec<BondKind> = t.graph.adj[i].iter().map(|&(_, k)| k).collect();
        let doubles = kinds.iter().filter(|&&k| k == BondKind::Double).count();
        let triple = kinds.contains(&BondKind::Triple);
        let pi = doubles > 0 || kinds.contains(&BondKind::Aromatic);
        let r = match z {
            6 | 7 if triple || doubles >= 2 => {
                if z == 6 {
                    Some(0.60)
                } else {
                    Some(0.55)
                }
            }
            6 if pi => Some(0.67),
            6 => Some(0.77),
            7 if pi => Some(0.62),
            7 => Some(0.74),
            8 if pi => Some(0.62),
            8 => Some(0.74),
            9 => Some(0.72),
            17 => Some(0.99),
            35 => Some(1.14),
            53 => Some(1.33),
            15 if pi => Some(1.00),
            15 => Some(1.10),
            16 if pi => Some(0.94),
            16 => Some(1.04),
            _ => None,
        };
        let r = r.ok_or_else(|| {
            DescriptorError::new(format!(
                "no covalent radius of Kier's alpha for {} (atom {})",
                symbol(z),
                t.graph.origin[i] + 1
            ))
        })?;
        alpha += r / 0.77 - 1.0;
    }
    Ok(alpha)
}

/// Kier's shape indices of orders 1, 2, 3 for `n` atoms, the path counts `p` of 1, 2, 3 bonds
/// and the correction `alpha` (0 for the plain indices); NaN where a path count is zero.
pub fn kappa(n: usize, p: [f64; 3], alpha: f64) -> [f64; 3] {
    let a = n as f64 + alpha;
    let q = |k: usize| {
        let v = p[k] + alpha;
        if p[k] > 0.0 && v > 0.0 {
            v * v
        } else {
            f64::NAN
        }
    };
    let k3 = if n % 2 == 1 {
        (a - 1.0) * (a - 3.0) * (a - 3.0) / q(2)
    } else {
        (a - 3.0) * (a - 2.0) * (a - 2.0) / q(2)
    };
    [
        a * (a - 1.0) * (a - 1.0) / q(0),
        (a - 1.0) * (a - 2.0) * (a - 2.0) / q(1),
        k3,
    ]
}

/// The topological radius and diameter, Petitjean's index and the eccentric connectivity.
pub fn eccentricity_indices(t: &Topology) -> [f64; 4] {
    let e = t.eccentricities();
    let r = e.iter().copied().min().unwrap_or(0);
    let d = e.iter().copied().max().unwrap_or(0);
    let petitjean = if r > 0 {
        f64::from(d - r) / f64::from(r)
    } else {
        f64::NAN
    };
    let ecc: f64 = e
        .iter()
        .zip(&t.degree)
        .map(|(&x, &g)| f64::from(x) * g as f64)
        .sum();
    [f64::from(r), f64::from(d), petitjean, ecc]
}

/// Schultz's molecular topological index.
pub fn schultz_mti(t: &Topology) -> f64 {
    let s = t.distance_sums();
    t.degree
        .iter()
        .zip(&s)
        .map(|(&d, &si)| (d * d) as f64 + d as f64 * si)
        .sum()
}

/// The atoms of the set `s` (bits) in parts connected within it.
fn parts_of(s: &[u64], nb: &[Vec<usize>]) -> Vec<Vec<u64>> {
    let has = |set: &[u64], i: usize| (set[i / 64] >> (i % 64)) & 1 == 1;
    let mut seen = vec![0u64; s.len()];
    let mut out = Vec::new();
    for i in 0..nb.len() {
        if !has(s, i) || has(&seen, i) {
            continue;
        }
        let mut part = vec![0u64; s.len()];
        let mut stack = vec![i];
        seen[i / 64] |= 1 << (i % 64);
        while let Some(a) = stack.pop() {
            part[a / 64] |= 1 << (a % 64);
            for &b in &nb[a] {
                if has(s, b) && !has(&seen, b) {
                    seen[b / 64] |= 1 << (b % 64);
                    stack.push(b);
                }
            }
        }
        out.push(part);
    }
    out
}

fn hosoya_of(
    s: Vec<u64>,
    nb: &[Vec<usize>],
    memo: &mut HashMap<Vec<u64>, f64>,
    budget: &mut usize,
) -> Option<f64> {
    if s.iter().all(|&w| w == 0) {
        return Some(1.0);
    }
    if let Some(&v) = memo.get(&s) {
        return Some(v);
    }
    *budget = budget.checked_sub(1)?;
    let has = |set: &[u64], i: usize| (set[i / 64] >> (i % 64)) & 1 == 1;
    let parts = parts_of(&s, nb);
    let value = if parts.len() > 1 {
        let mut prod = 1.0;
        for p in parts {
            prod *= hosoya_of(p, nb, memo, budget)?;
        }
        prod
    } else {
        // The atom of the fewest neighbours in the set.
        let members: Vec<usize> = (0..nb.len()).filter(|&i| has(&s, i)).collect();
        let degree = |i: usize| nb[i].iter().filter(|&&j| has(&s, j)).count();
        let v = members
            .iter()
            .copied()
            .min_by_key(|&i| (degree(i), i))
            .unwrap_or(0);
        let mut without = s.clone();
        without[v / 64] &= !(1 << (v % 64));
        let mut z = hosoya_of(without.clone(), nb, memo, budget)?;
        for &u in &nb[v] {
            if has(&s, u) {
                let mut both = without.clone();
                both[u / 64] &= !(1 << (u % 64));
                z += hosoya_of(both, nb, memo, budget)?;
            }
        }
        z
    };
    memo.insert(s, value);
    Some(value)
}

/// Hosoya's Z, or `None` past [`HOSOYA_LIMIT`] sets.
pub fn hosoya_z(t: &Topology) -> Option<f64> {
    let n = t.n();
    let mut s = vec![0u64; n.div_ceil(64).max(1)];
    for i in 0..n {
        s[i / 64] |= 1 << (i % 64);
    }
    let mut memo = HashMap::new();
    let mut budget = HOSOYA_LIMIT;
    hosoya_of(s, &t.nb, &mut memo, &mut budget)
}

/// The eigenvalues of the symmetric matrix `f(i, j)` of order `n`.
fn eigenvalues(n: usize, f: impl Fn(usize, usize) -> f64) -> Result<Vec<f64>> {
    if n == 0 {
        return Ok(Vec::new());
    }
    let (mut values, _) = symmetric_eigen(&Matrix::from_fn(n, n, f))?;
    values.sort_by(f64::total_cmp);
    Ok(values)
}

/// The Kirchhoff index.
pub fn kirchhoff(t: &Topology) -> Result<f64> {
    let n = t.n();
    let mu = eigenvalues(n, |i, j| {
        if i == j {
            t.degree[i] as f64
        } else if t.dist[i][j] == 1 {
            -1.0
        } else {
            0.0
        }
    })?;
    let scale = 1e-9 * (1.0 + mu.iter().fold(0.0f64, |m, v| m.max(v.abs())));
    Ok(n as f64
        * mu.iter()
            .filter(|&&v| v > scale)
            .map(|v| 1.0 / v)
            .sum::<f64>())
}

/// The Estrada index.
pub fn estrada(t: &Topology) -> Result<f64> {
    let l = eigenvalues(t.n(), |i, j| if t.dist[i][j] == 1 { 1.0 } else { 0.0 })?;
    Ok(l.iter().map(|v| v.exp()).sum())
}

/// The total walk count.
pub fn total_walk_count(t: &Topology) -> f64 {
    let n = t.n();
    let mut w = vec![1.0; n];
    let mut total = 0.0;
    for _ in 1..n {
        let next: Vec<f64> = (0..n)
            .map(|i| t.nb[i].iter().map(|&j| w[j]).sum())
            .collect();
        w = next;
        total += 0.5 * w.iter().sum::<f64>();
    }
    total
}

/// The edges of the multigraph of `g` (a bond of order `k` as `k` edges), the `q` of Basak's
/// BIC: the aromatic bonds in a Kekule form, every aromatic bond one edge and the double bonds
/// of the Kekule form one more (`MolGraph::aromatic_double_bonds`), so that fused rings count
/// as their Kekule structure does (naphthalene 16 carbon-carbon edges, not 16.5); 1.5 per
/// aromatic bond where the Kekule form is not known.
pub fn multigraph_edges(g: &MolGraph) -> f64 {
    let aromatic = g
        .bonds
        .iter()
        .filter(|&&(_, _, k)| k == BondKind::Aromatic)
        .count() as f64;
    let others: f64 = g
        .bonds
        .iter()
        .filter(|&&(_, _, k)| k != BondKind::Aromatic)
        .map(|&(_, _, k)| k.conventional_order())
        .sum();
    others
        + match g.aromatic_double_bonds {
            Some(d) => aromatic + d as f64,
            None => 1.5 * aromatic,
        }
}

/// The information indices of the hydrogen-filled graph `full`: `[IC, SIC, CIC, BIC]`, each of
/// orders 0 to 5.
pub fn information_indices(full: &MolGraph) -> [[f64; 6]; 4] {
    let adj = full.adjacency();
    let n = adj.len();
    let code = |k: BondKind, z: u8| -> u16 {
        let kind: u16 = match k {
            BondKind::Single => 0,
            BondKind::Double => 1,
            BondKind::Triple => 2,
            BondKind::Aromatic => 3,
            BondKind::Other => 4,
        };
        kind * 256 + u16::from(z)
    };
    // The paths of exactly r bonds from every atom (`paths_of[atom][r]`), as code sequences,
    // for r = 1..5.
    let paths_of: Vec<Vec<Vec<Vec<u16>>>> = (0..n)
        .map(|start| {
            let mut mine: Vec<Vec<Vec<u16>>> = vec![Vec::new(); 6];
            let mut path = vec![start];
            let mut codes: Vec<u16> = Vec::new();
            let mut next = vec![0usize];
            while let Some(&k) = next.last() {
                let Some(&tail) = path.last() else { break };
                if path.len() <= 5 && k < adj[tail].len() {
                    if let Some(slot) = next.last_mut() {
                        *slot += 1;
                    }
                    let (j, kind) = adj[tail][k];
                    if path.contains(&j) {
                        continue;
                    }
                    path.push(j);
                    codes.push(code(kind, full.atoms[j].z));
                    mine[codes.len()].push(codes.clone());
                    next.push(0);
                } else {
                    next.pop();
                    path.pop();
                    codes.pop();
                }
            }
            mine
        })
        .collect();
    let mut class: Vec<usize> = Vec::new();
    let mut keys: Vec<(usize, Vec<Vec<u16>>)> = full
        .atoms
        .iter()
        .map(|a| (usize::from(a.z), Vec::new()))
        .collect();
    let q = multigraph_edges(full);
    let log_n = (n as f64).log2();
    let mut out = [[f64::NAN; 6]; 4];
    for r in 0..6 {
        if r > 0 {
            for (i, key) in keys.iter_mut().enumerate() {
                let mut paths = paths_of[i][r].clone();
                paths.sort_unstable();
                *key = (class[i], paths);
            }
        }
        let mut numbering: BTreeMap<&(usize, Vec<Vec<u16>>), usize> = BTreeMap::new();
        for k in &keys {
            let next = numbering.len();
            numbering.entry(k).or_insert(next);
        }
        let mut sizes = vec![0usize; numbering.len()];
        class = keys
            .iter()
            .map(|k| numbering.get(k).copied().unwrap_or(0))
            .collect();
        for &c in &class {
            sizes[c] += 1;
        }
        let ic: f64 = sizes
            .iter()
            .map(|&s| {
                let p = s as f64 / n as f64;
                -p * p.log2()
            })
            .sum();
        out[0][r] = ic;
        out[1][r] = if log_n > 0.0 { ic / log_n } else { f64::NAN };
        out[2][r] = log_n - ic;
        out[3][r] = if q > 1.0 { ic / q.log2() } else { f64::NAN };
    }
    out
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;
    use crate::graph::GraphAtom;

    /// A carbon skeleton from its bonds (atoms from 0), hydrogens to make every carbon
    /// tetravalent.
    pub(crate) fn skeleton(n: usize, bonds: &[(usize, usize)]) -> MolGraph {
        let mut g = MolGraph::default();
        let mut degree = vec![0u8; n];
        for &(a, b) in bonds {
            degree[a] += 1;
            degree[b] += 1;
            g.bonds.push((a, b, BondKind::Single));
        }
        for d in degree {
            g.atoms.push(GraphAtom {
                hydrogens: 4 - d,
                ..GraphAtom::new(6)
            });
        }
        g
    }

    fn chain(n: usize) -> MolGraph {
        let bonds: Vec<(usize, usize)> = (1..n).map(|k| (k - 1, k)).collect();
        skeleton(n, &bonds)
    }

    fn topo(g: &MolGraph) -> Topology {
        Topology::new(&g.heavy())
    }

    /// The octanes: n-octane, 2,2,4-trimethylpentane and 2,2,3,3-tetramethylbutane.
    fn octanes() -> [MolGraph; 3] {
        [
            chain(8),
            skeleton(8, &[(0, 1), (1, 2), (1, 5), (1, 6), (2, 3), (3, 4), (3, 7)]),
            skeleton(8, &[(0, 1), (1, 2), (1, 4), (1, 5), (2, 3), (2, 6), (2, 7)]),
        ]
    }

    /// Wiener's path numbers of the alkanes (H. Wiener, J. Am. Chem. Soc. 1947, 69, 17; the
    /// octanes as tabulated since, e.g. n-octane 84, 2,2,4-trimethylpentane 66,
    /// 2,2,3,3-tetramethylbutane 58) and the identity `W(P_n) = n (n^2 - 1) / 6`.
    #[test]
    fn wiener_indices_of_alkanes() {
        let w: Vec<f64> = octanes().iter().map(|g| wiener(&topo(g))).collect();
        assert_eq!(w, vec![84.0, 66.0, 58.0]);
        // n-butane 10, isobutane 9.
        assert_eq!(wiener(&topo(&chain(4))), 10.0);
        assert_eq!(wiener(&topo(&skeleton(4, &[(0, 1), (0, 2), (0, 3)]))), 9.0);
        for n in 2..12 {
            let expected = (n * (n * n - 1) / 6) as f64;
            assert_eq!(wiener(&topo(&chain(n))), expected);
        }
        assert!((wiener_mean(&topo(&chain(4))) - 10.0 / 6.0).abs() < 1e-15);
    }

    /// Randic's connectivity of the octanes (M. Randic, J. Am. Chem. Soc. 1975, 97, 6609,
    /// Table I: n-octane 3.914, 2,2,4-trimethylpentane 3.417, 2,2,3,3-tetramethylbutane 3.250)
    /// and Balaban's J of n-butane 1.975 and isobutane 2.324 (A. T. Balaban, Chem. Phys. Lett.
    /// 1982, 89, 399) and of benzene's ring, 2.
    #[test]
    fn connectivity_and_balaban_values() {
        let chi1: Vec<f64> = octanes()
            .iter()
            .map(|g| {
                let t = topo(g);
                path_stats(&t, None).unwrap().chi[0]
            })
            .collect();
        for (v, e) in chi1.iter().zip([3.914, 3.417, 3.250]) {
            assert!((v - e).abs() < 5e-4, "{v} {e}");
        }
        let j = balaban_j(&topo(&chain(4)));
        assert!((j - 1.975).abs() < 5e-4, "{j}");
        let j = balaban_j(&topo(&skeleton(4, &[(0, 1), (0, 2), (0, 3)])));
        assert!((j - 2.324).abs() < 5e-4, "{j}");
        let ring: Vec<(usize, usize)> = (0..6).map(|k| (k, (k + 1) % 6)).collect();
        let hexane_ring = skeleton(6, &ring);
        assert!((balaban_j(&topo(&hexane_ring)) - 2.0).abs() < 1e-12);
    }

    /// Identities: Zagreb M1 is the sum of the squared degrees and also the sum over bonds of
    /// `delta_i + delta_j`; Kirchhoff equals Wiener on trees and is `(n^3 - n)/12` on a cycle;
    /// Hosoya's Z of a chain is a Fibonacci number and of a six-ring 18; walks and paths of
    /// one bond are the bonds.
    #[test]
    fn identities_of_the_indices() {
        for g in octanes() {
            let t = topo(&g);
            let (m1, _) = zagreb(&t);
            let by_bonds: f64 = t
                .graph
                .edges()
                .iter()
                .map(|&(a, b, _)| (t.degree[a] + t.degree[b]) as f64)
                .sum();
            assert_eq!(m1, by_bonds);
            assert!((kirchhoff(&t).unwrap() - wiener(&t)).abs() < 1e-9);
            let p = path_stats(&t, None).unwrap();
            assert_eq!(p.counts[0], 7.0);
        }
        let ring: Vec<(usize, usize)> = (0..6).map(|k| (k, (k + 1) % 6)).collect();
        let t = topo(&skeleton(6, &ring));
        assert!((kirchhoff(&t).unwrap() - 17.5).abs() < 1e-9);
        assert_eq!(hosoya_z(&t), Some(18.0));
        let fib = [1.0, 2.0, 3.0, 5.0, 8.0, 13.0, 21.0, 34.0];
        for n in 1..=8 {
            assert_eq!(hosoya_z(&topo(&chain(n))), Some(fib[n - 1]), "{n}");
        }
        // Benzene's ring: adjacency eigenvalues 2, 1, 1, -1, -1, -2.
        let ee = 2f64.exp() + 2.0 * 1f64.exp() + 2.0 * (-1f64).exp() + (-2f64).exp();
        assert!((estrada(&t).unwrap() - ee).abs() < 1e-9);
        // Butane: molecular walk counts 3, 5, 8 of one, two, three bonds.
        assert_eq!(total_walk_count(&topo(&chain(4))), 16.0);
        // MTI = M1 + sum delta_i s_i: butane 10 + 28.
        assert_eq!(schultz_mti(&topo(&chain(4))), 38.0);
        let e = eccentricity_indices(&topo(&chain(4)));
        assert_eq!(e, [2.0, 3.0, 0.5, 14.0]);
        assert!((harary(&topo(&chain(3))) - 2.5).abs() < 1e-15);
    }

    /// Kier's kappa: n-pentane 5, 4, 4; neopentane 5, 1 and no kappa 3 (no paths of three
    /// bonds).
    #[test]
    fn kappa_of_pentanes() {
        let t = topo(&chain(5));
        let p = path_stats(&t, None).unwrap();
        let k = kappa(5, [p.counts[0], p.counts[1], p.counts[2]], 0.0);
        assert_eq!(k, [5.0, 4.0, 4.0]);
        let t = topo(&skeleton(5, &[(0, 1), (0, 2), (0, 3), (0, 4)]));
        let p = path_stats(&t, None).unwrap();
        let k = kappa(5, [p.counts[0], p.counts[1], p.counts[2]], 0.0);
        assert_eq!(k[..2], [5.0, 1.0]);
        assert!(k[2].is_nan());
        assert_eq!(kier_alpha(&t).unwrap(), 0.0);
        // The clusters of neopentane: four of three bonds, one of four.
        let d: Vec<f64> = t.degree.iter().map(|&x| x as f64).collect();
        let c = cluster_sums(&t, &d);
        assert!((c[0] - 4.0 / 4f64.sqrt()).abs() < 1e-12 && (c[1] - 0.5).abs() < 1e-12);
        assert_eq!(c[2], 0.0);
        // Valence deltas of carbon: 4 - h.
        let dv = valence_deltas(&t).unwrap();
        assert_eq!(dv, vec![4.0, 1.0, 1.0, 1.0, 1.0]);
    }

    /// Sulfur and phosphorus double-bonded to oxygen take Kier and Hall's values of their
    /// higher oxidation states; a thioether keeps the formula, 6/9.
    #[test]
    fn valence_deltas_of_oxidized_sulfur_and_phosphorus() {
        // Dimethyl sulfide, dimethyl sulfoxide, dimethyl sulfone: C-S(-C)(=O)k.
        let sulfur = |oxo: usize| {
            let mut g = MolGraph::default();
            g.atoms.push(GraphAtom {
                hydrogens: 3,
                ..GraphAtom::new(6)
            });
            g.atoms.push(GraphAtom::new(16));
            g.atoms.push(GraphAtom {
                hydrogens: 3,
                ..GraphAtom::new(6)
            });
            g.bonds.push((0, 1, BondKind::Single));
            g.bonds.push((1, 2, BondKind::Single));
            for _ in 0..oxo {
                g.atoms.push(GraphAtom::new(8));
                let o = g.atoms.len() - 1;
                g.bonds.push((1, o, BondKind::Double));
            }
            valence_deltas(&topo(&g)).unwrap()[1]
        };
        assert!((sulfur(0) - 6.0 / 9.0).abs() < 1e-15);
        assert!((sulfur(1) - 12.0 / 9.0).abs() < 1e-15);
        assert!((sulfur(2) - 24.0 / 9.0).abs() < 1e-15);
        // Trimethylphosphine oxide.
        let mut g = MolGraph::default();
        g.atoms.push(GraphAtom::new(15));
        for _ in 0..3 {
            g.atoms.push(GraphAtom {
                hydrogens: 3,
                ..GraphAtom::new(6)
            });
            let c = g.atoms.len() - 1;
            g.bonds.push((0, c, BondKind::Single));
        }
        g.atoms.push(GraphAtom::new(8));
        g.bonds.push((0, 4, BondKind::Double));
        assert!((valence_deltas(&topo(&g)).unwrap()[0] - 20.0 / 9.0).abs() < 1e-15);
    }

    /// The multigraph of Basak's BIC counts a Kekule form: naphthalene's eleven aromatic
    /// bonds with five double bonds are 16 edges (11 x 1.5 = 16.5 without the Kekule form).
    #[test]
    fn the_multigraph_of_naphthalene_has_sixteen_carbon_edges() {
        let mut g = skeleton(
            10,
            &[
                (0, 1),
                (1, 2),
                (2, 3),
                (3, 4),
                (4, 5),
                (5, 0),
                (4, 6),
                (6, 7),
                (7, 8),
                (8, 9),
                (9, 5),
            ],
        );
        for b in &mut g.bonds {
            b.2 = BondKind::Aromatic;
        }
        assert_eq!(multigraph_edges(&g), 16.5);
        g.aromatic_double_bonds = Some(5);
        assert_eq!(multigraph_edges(&g), 16.0);
    }

    /// Information indices: methane's five atoms fall into two classes at every order
    /// (C and the four equivalent H): IC = -(1/5) log2(1/5) - (4/5) log2(4/5).
    #[test]
    fn information_of_methane_and_ethanol() {
        let methane = skeleton(1, &[]).with_explicit_hydrogens();
        let ic = information_indices(&methane);
        let expected = -(0.2f64 * 0.2f64.log2()) - 0.8 * 0.8f64.log2();
        for ((content, complement), bonding) in ic[0].iter().zip(&ic[2]).zip(&ic[3]) {
            assert!((content - expected).abs() < 1e-12);
            assert!((complement - (5f64.log2() - expected)).abs() < 1e-12);
            assert!((bonding - expected / 4f64.log2()).abs() < 1e-12);
        }
        // Ethanol: order 0 by element (C2 O1 H6); from order 1 the hydroxyl H differs from the
        // C-H, and the two carbons differ.
        let mut g = chain(2);
        g.atoms[1].hydrogens = 2;
        g.atoms.push(GraphAtom {
            hydrogens: 1,
            ..GraphAtom::new(8)
        });
        g.bonds.push((1, 2, BondKind::Single));
        let ic = information_indices(&g.with_explicit_hydrogens());
        let p = |k: f64| -(k / 9.0) * (k / 9.0).log2();
        assert!((ic[0][0] - (p(2.0) + p(1.0) + p(6.0))).abs() < 1e-12);
        assert!(ic[0][1] > ic[0][0]);
        assert!(ic[0][5] >= ic[0][1]);
    }
}

//! Clusters of minima joined by low barriers: the minima that links at or below a threshold
//! join, for every threshold at once. The links are taken in the order of their heights and
//! every link that joins two clusters merges them (the minimum spanning forest of J. B. Kruskal,
//! Proc. Amer. Math. Soc. 1956, 7, 48, DOI 10.1090/S0002-9939-1956-0078686-7, that is
//! single-linkage clustering); the merges with their heights are the whole tree, so that the
//! clusters at any threshold follow from the merges at or below it.
//!
//! With the energies of the transition states as heights the clusters are the superbasins of
//! the disconnectivity graph at that energy (O. M. Becker, M. Karplus, J. Chem. Phys. 1997,
//! 106, 1495, DOI 10.1063/1.473299); with the barriers, `E_ts - max(E_a, E_b)` (the barrier
//! from the higher minimum, which sets how fast the two come to equilibrium), they are the
//! minima that interconvert over barriers no higher than the threshold.
//!
//! MultiOptPy: no counterpart (new in mopt-rs).
//!
//! This file is part of mopt-rs.
//! Copyright (C) 2023-2026 ss0832
//! SPDX-License-Identifier: GPL-3.0-or-later

/// A merge of two clusters.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Merge {
    /// The height of the link.
    pub height: f64,
    /// A minimum of one cluster.
    pub a: usize,
    /// A minimum of the other.
    pub b: usize,
    /// The link (the caller's number).
    pub link: usize,
}

fn root(parent: &mut [usize], mut a: usize) -> usize {
    while parent[a] != a {
        parent[a] = parent[parent[a]];
        a = parent[a];
    }
    a
}

/// The merges of `n` minima by the links `(a, b, height, link)` (heights that are not finite
/// and links of a minimum to itself are left out), lowest first; ties by the number of the link.
pub fn merge_tree(n: usize, links: &[(usize, usize, f64, usize)]) -> Vec<Merge> {
    let mut order: Vec<&(usize, usize, f64, usize)> = links
        .iter()
        .filter(|l| l.0 < n && l.1 < n && l.0 != l.1 && l.2.is_finite())
        .collect();
    order.sort_by(|p, q| p.2.total_cmp(&q.2).then(p.3.cmp(&q.3)));
    let mut parent: Vec<usize> = (0..n).collect();
    let mut out = Vec::new();
    for &&(a, b, height, link) in &order {
        let (ra, rb) = (root(&mut parent, a), root(&mut parent, b));
        if ra != rb {
            parent[ra.max(rb)] = ra.min(rb);
            out.push(Merge { height, a, b, link });
        }
    }
    out
}

/// The cluster of every minimum at the threshold `threshold` (the merges at or below it),
/// numbered in the order of their first minimum.
pub fn clusters_at(n: usize, merges: &[Merge], threshold: f64) -> Vec<usize> {
    let mut parent: Vec<usize> = (0..n).collect();
    for m in merges.iter().filter(|m| m.height <= threshold) {
        let (ra, rb) = (root(&mut parent, m.a), root(&mut parent, m.b));
        if ra != rb {
            parent[ra.max(rb)] = ra.min(rb);
        }
    }
    let mut number = vec![usize::MAX; n];
    let mut next = 0;
    (0..n)
        .map(|i| {
            let r = root(&mut parent, i);
            if number[r] == usize::MAX {
                number[r] = next;
                next += 1;
            }
            number[r]
        })
        .collect()
}

/// The barrier of a link for [`merge_tree`]: its top above the higher of its two minima (not
/// below 0).
pub fn barrier(top: f64, a: f64, b: f64) -> f64 {
    (top - a.max(b)).max(0.0)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_clusters_grow_as_the_threshold_rises() {
        // 0 - 1 at 2, 2 - 3 at 3, 1 - 2 at 9 (and a parallel 1 - 2 at 12), 4 alone.
        let links = [
            (1, 2, 12.0, 3),
            (0, 1, 2.0, 0),
            (2, 3, 3.0, 1),
            (1, 2, 9.0, 2),
            (4, 4, 0.0, 4),
        ];
        let m = merge_tree(5, &links);
        assert_eq!(m.len(), 3);
        assert_eq!(
            m.iter().map(|x| x.height).collect::<Vec<_>>(),
            vec![2.0, 3.0, 9.0]
        );
        assert_eq!(clusters_at(5, &m, 1.0), vec![0, 1, 2, 3, 4]);
        assert_eq!(clusters_at(5, &m, 3.0), vec![0, 0, 1, 1, 2]);
        assert_eq!(clusters_at(5, &m, 9.0), vec![0, 0, 0, 0, 1]);
        assert_eq!(barrier(5.0, 1.0, 3.0), 2.0);
        assert_eq!(barrier(0.5, 1.0, 3.0), 0.0);
    }
}

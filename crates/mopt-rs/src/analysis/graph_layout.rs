//! Places of the nodes of a graph in the plane for a drawing: the force-directed layout of
//! Fruchterman and Reingold (Softw. Pract. Exper. 1991, 21, 1129), with their grid variant of
//! the repulsion (only between nodes closer than twice the ideal length, found through a grid
//! of cells of that size), so that a step costs O(n + edges) and a graph of tens of thousands
//! of nodes is laid out in seconds.
//!
//! Nodes joined by an edge attract (`d^2 / k`), all nodes repel within `2k` (`k^2 / d`), and a
//! weak pull to the centre keeps parts that nothing joins near the rest. The nodes start on a
//! sunflower spiral in the order given (the first in the middle; a caller that orders them by
//! energy gets the low ones in the middle), and the step is limited by a temperature that falls
//! linearly to zero. Nothing is random: the same graph gives the same picture.
//!
//! [`force_layout_labelled`] also keeps the labels of the nodes apart: every node may have a
//! box of its label to its upper right, and where two boxes overlap, or a box covers another
//! node, the two nodes are pushed apart along the axis of the smaller overlap, in proportion to
//! it (found through the same grid, so that boxes up to the cutoff wide are seen).
//!
//! MultiOptPy: no counterpart (new in mopt-rs).
//!
//! This file is part of mopt-rs.
//! Copyright (C) 2023-2026 ss0832
//! SPDX-License-Identifier: GPL-3.0-or-later

use std::collections::HashMap;

use rayon::prelude::*;

/// Settings of the layout.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LayoutSettings {
    /// Steps of the layout.
    pub iterations: usize,
    /// Pull to the centre, relative to the attraction of an edge of the ideal length.
    pub gravity: f64,
}

impl Default for LayoutSettings {
    fn default() -> Self {
        Self {
            iterations: 300,
            gravity: 0.02,
        }
    }
}

/// The places of `n` nodes joined by `edges` (pairs of node indices; loops and edges to nodes
/// that are not there are left out), in units of the ideal edge length.
pub fn force_layout(
    n: usize,
    edges: &[(usize, usize)],
    settings: &LayoutSettings,
) -> Vec<[f64; 2]> {
    force_layout_labelled(n, edges, settings, &[])
}

/// The gap between a node and the box of its label (units of the ideal edge length).
const LABEL_GAP: f64 = 0.08;

/// Half the size of a node for the boxes of the labels.
const NODE_HALF: f64 = 0.1;

/// The push along the axis of the smaller overlap of the boxes `p` and `q` (`[x0, x1, y0, y1]`),
/// on the side of `p` (`side` breaks a tie of the centres).
fn push(p: [f64; 4], q: [f64; 4], side: f64) -> [f64; 2] {
    let ox = p[1].min(q[1]) - p[0].max(q[0]);
    let oy = p[3].min(q[3]) - p[2].max(q[2]);
    if !(ox > 0.0 && oy > 0.0) {
        return [0.0, 0.0];
    }
    let sign = |d: f64| {
        if d > 0.0 {
            1.0
        } else if d < 0.0 {
            -1.0
        } else {
            side
        }
    };
    if ox < oy {
        [sign(p[0] + p[1] - q[0] - q[1]) * ox, 0.0]
    } else {
        [0.0, sign(p[2] + p[3] - q[2] - q[3]) * oy]
    }
}

/// [`force_layout`] with the boxes of the labels: `boxes[i]` is the width and height of the
/// label of node `i` (none: `[0, 0]`; nodes beyond `boxes` have none); widths are taken at most
/// 1.8.
pub fn force_layout_labelled(
    n: usize,
    edges: &[(usize, usize)],
    settings: &LayoutSettings,
    boxes: &[[f64; 2]],
) -> Vec<[f64; 2]> {
    let golden = std::f64::consts::PI * (3.0 - 5f64.sqrt());
    let mut p: Vec<[f64; 2]> = (0..n)
        .map(|i| {
            let r = (i as f64 + 0.5).sqrt();
            let t = i as f64 * golden;
            [r * t.cos(), r * t.sin()]
        })
        .collect();
    if n < 2 {
        return p;
    }
    let mut adjacent: Vec<Vec<usize>> = vec![Vec::new(); n];
    for &(a, b) in edges {
        if a < n && b < n && a != b && !adjacent[a].contains(&b) {
            adjacent[a].push(b);
            adjacent[b].push(a);
        }
    }
    let k = 1.0;
    let cutoff = 2.0 * k;
    let labelled = boxes.iter().any(|b| b[0] > 0.0 && b[1] > 0.0);
    let label_box = |i: usize, x: f64, y: f64| -> Option<[f64; 4]> {
        let b = boxes.get(i)?;
        (b[0] > 0.0 && b[1] > 0.0).then(|| {
            let w = b[0].min(1.8);
            [
                x + LABEL_GAP,
                x + LABEL_GAP + w,
                y + LABEL_GAP,
                y + LABEL_GAP + b[1],
            ]
        })
    };
    let node_box = |x: f64, y: f64| -> Option<[f64; 4]> {
        Some([x - NODE_HALF, x + NODE_HALF, y - NODE_HALF, y + NODE_HALF])
    };
    let start = (n as f64).sqrt() * 0.1 + 1.0;
    let steps = settings.iterations.max(1);
    for step in 0..steps {
        let temperature = start * (1.0 - step as f64 / steps as f64);
        // The grid of the repulsion, cells of the cutoff.
        let mut grid: HashMap<(i64, i64), Vec<usize>> = HashMap::new();
        for (i, q) in p.iter().enumerate() {
            let cell = (
                (q[0] / cutoff).floor() as i64,
                (q[1] / cutoff).floor() as i64,
            );
            grid.entry(cell).or_default().push(i);
        }
        let moves: Vec<[f64; 2]> = (0..n)
            .into_par_iter()
            .map(|i| {
                let [x, y] = p[i];
                let (cx, cy) = ((x / cutoff).floor() as i64, (y / cutoff).floor() as i64);
                let mut f = [0.0, 0.0];
                for gx in cx - 1..=cx + 1 {
                    for gy in cy - 1..=cy + 1 {
                        let Some(cell) = grid.get(&(gx, gy)) else {
                            continue;
                        };
                        for &j in cell {
                            if j == i {
                                continue;
                            }
                            let (dx, dy) = (x - p[j][0], y - p[j][1]);
                            let d2 = dx * dx + dy * dy;
                            if d2 >= cutoff * cutoff {
                                continue;
                            }
                            // Nodes on top of each other part along a direction of their own.
                            let (dx, dy, d2) = if d2 < 1e-12 {
                                let t = (i as f64 - j as f64) * golden;
                                (1e-3 * t.cos(), 1e-3 * t.sin(), 1e-6)
                            } else {
                                (dx, dy, d2)
                            };
                            let s = k * k / d2;
                            f[0] += dx * s;
                            f[1] += dy * s;
                            if labelled {
                                let side = if i < j { -1.0 } else { 1.0 };
                                let (bi, bj) = (label_box(i, x, y), label_box(j, p[j][0], p[j][1]));
                                let (ni, nj) = (node_box(x, y), node_box(p[j][0], p[j][1]));
                                for (a, b) in [(bi, bj), (bi, nj), (ni, bj)] {
                                    if let (Some(a), Some(b)) = (a, b) {
                                        let m = push(a, b, side);
                                        f[0] += m[0];
                                        f[1] += m[1];
                                    }
                                }
                            }
                        }
                    }
                }
                for &j in &adjacent[i] {
                    let (dx, dy) = (p[j][0] - x, p[j][1] - y);
                    let d = (dx * dx + dy * dy).sqrt();
                    f[0] += dx * d / k;
                    f[1] += dy * d / k;
                }
                f[0] -= settings.gravity * x;
                f[1] -= settings.gravity * y;
                let size = (f[0] * f[0] + f[1] * f[1]).sqrt();
                if size > temperature && size > 0.0 {
                    let s = temperature / size;
                    [f[0] * s, f[1] * s]
                } else {
                    f
                }
            })
            .collect();
        for (q, m) in p.iter_mut().zip(&moves) {
            q[0] += m[0];
            q[1] += m[1];
        }
    }
    p
}

#[cfg(test)]
mod tests {
    use super::*;

    fn length(p: &[[f64; 2]], a: usize, b: usize) -> f64 {
        ((p[a][0] - p[b][0]).powi(2) + (p[a][1] - p[b][1]).powi(2)).sqrt()
    }

    #[test]
    fn joined_nodes_come_close_and_the_others_keep_apart() {
        // A ring of 12 nodes: neighbours near the ideal length, opposite nodes far apart, no
        // two nodes on top of each other.
        let n = 12;
        let edges: Vec<(usize, usize)> = (0..n).map(|i| (i, (i + 1) % n)).collect();
        let p = force_layout(n, &edges, &LayoutSettings::default());
        for &(a, b) in &edges {
            let d = length(&p, a, b);
            assert!(d > 0.4 && d < 2.0, "edge {a}-{b}: {d}");
        }
        assert!(length(&p, 0, 6) > 2.0 * length(&p, 0, 1));
        for a in 0..n {
            for b in 0..a {
                assert!(length(&p, a, b) > 0.2);
            }
        }
        // The same graph gives the same picture; loops and missing nodes are left out.
        let mut more = edges.clone();
        more.extend([(3, 3), (2, 99)]);
        assert_eq!(p, force_layout(n, &more, &LayoutSettings::default()));
        assert_eq!(force_layout(1, &[], &LayoutSettings::default()).len(), 1);
    }

    #[test]
    fn labels_push_their_nodes_apart() {
        // A star of 16 leaves with wide labels: no two boxes overlap much after the layout,
        // and the same input gives the same places.
        let n = 17;
        let edges: Vec<(usize, usize)> = (1..n).map(|i| (0, i)).collect();
        let boxes = vec![[0.9, 0.3]; n];
        let s = LayoutSettings::default();
        let p = force_layout_labelled(n, &edges, &s, &boxes);
        let plain = force_layout(n, &edges, &s);
        let overlap = |q: &[[f64; 2]]| {
            let mut worst = 0.0_f64;
            for a in 0..n {
                for b in 0..a {
                    let bx = |i: usize| {
                        [
                            q[i][0] + 0.08,
                            q[i][0] + 0.98,
                            q[i][1] + 0.08,
                            q[i][1] + 0.38,
                        ]
                    };
                    let (u, v) = (bx(a), bx(b));
                    let ox = u[1].min(v[1]) - u[0].max(v[0]);
                    let oy = u[3].min(v[3]) - u[2].max(v[2]);
                    if ox > 0.0 && oy > 0.0 {
                        worst = worst.max(ox.min(oy));
                    }
                }
            }
            worst
        };
        assert!(
            overlap(&p) < overlap(&plain),
            "{} {}",
            overlap(&p),
            overlap(&plain)
        );
        assert_eq!(p, force_layout_labelled(n, &edges, &s, &boxes));
        // Without boxes, the plain layout.
        assert_eq!(
            force_layout_labelled(n, &edges, &s, &[[0.0, 0.0]; 3]),
            plain
        );
    }
}

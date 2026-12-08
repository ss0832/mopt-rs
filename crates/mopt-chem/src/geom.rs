//! Small vector algebra on `[f64; 3]` for the builder, the force field and the editor, and the
//! transcendental functions of `libm`, so that a result is the same in a native build and in
//! WebAssembly.
//!
//! MultiOptPy: no counterpart (new in mopt-rs).
//!
//! This file is part of mopt-rs.
//! Copyright (C) 2023-2026 ss0832
//! SPDX-License-Identifier: GPL-3.0-or-later

/// A point or a vector in Cartesian space.
pub type V3 = [f64; 3];

/// Sine (libm).
pub fn sin(x: f64) -> f64 {
    libm::sin(x)
}
/// Cosine (libm).
pub fn cos(x: f64) -> f64 {
    libm::cos(x)
}
/// Arc cosine of `x` clamped to [-1, 1] (libm).
pub fn acos(x: f64) -> f64 {
    libm::acos(x.clamp(-1.0, 1.0))
}
/// Two-argument arc tangent (libm).
pub fn atan2(y: f64, x: f64) -> f64 {
    libm::atan2(y, x)
}
/// Exponential (libm).
pub fn exp(x: f64) -> f64 {
    libm::exp(x)
}
/// Natural logarithm (libm).
pub fn ln(x: f64) -> f64 {
    libm::log(x)
}

/// `a + b`.
pub fn add(a: V3, b: V3) -> V3 {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}
/// `a - b`.
pub fn sub(a: V3, b: V3) -> V3 {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}
/// `s a`.
pub fn scale(a: V3, s: f64) -> V3 {
    [a[0] * s, a[1] * s, a[2] * s]
}
/// `a + s b`.
pub fn axpy(a: V3, s: f64, b: V3) -> V3 {
    [a[0] + s * b[0], a[1] + s * b[1], a[2] + s * b[2]]
}
/// The dot product.
pub fn dot(a: V3, b: V3) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}
/// The cross product.
pub fn cross(a: V3, b: V3) -> V3 {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}
/// The length.
pub fn norm(a: V3) -> f64 {
    dot(a, a).sqrt()
}
/// The distance of two points.
pub fn dist(a: V3, b: V3) -> f64 {
    norm(sub(a, b))
}
/// The unit vector along `a`, `None` for a vector shorter than 1e-12.
pub fn unit(a: V3) -> Option<V3> {
    let n = norm(a);
    (n > 1e-12 && n.is_finite()).then(|| scale(a, 1.0 / n))
}
/// A unit vector perpendicular to `a` (any one).
pub fn perpendicular(a: V3) -> V3 {
    let seed = if a[0].abs() < 0.9 * norm(a).max(1e-300) {
        [1.0, 0.0, 0.0]
    } else {
        [0.0, 1.0, 0.0]
    };
    unit(cross(a, seed)).unwrap_or([0.0, 0.0, 1.0])
}
/// `v` turned by `angle` (radians) about the unit vector `axis` (Rodrigues).
pub fn rotate(v: V3, axis: V3, angle: f64) -> V3 {
    let (s, c) = (sin(angle), cos(angle));
    let k = dot(axis, v) * (1.0 - c);
    let x = cross(axis, v);
    [
        v[0] * c + x[0] * s + axis[0] * k,
        v[1] * c + x[1] * s + axis[1] * k,
        v[2] * c + x[2] * s + axis[2] * k,
    ]
}
/// The angle a-b-c in radians.
pub fn angle(a: V3, b: V3, c: V3) -> f64 {
    let u = sub(a, b);
    let v = sub(c, b);
    let d = (norm(u) * norm(v)).max(1e-300);
    acos(dot(u, v) / d)
}
/// The dihedral angle a-b-c-d in radians (-pi..pi; positive when, looking from b to c, the
/// bond b-a turns clockwise onto c-d).
pub fn dihedral(a: V3, b: V3, c: V3, d: V3) -> f64 {
    let b1 = sub(b, a);
    let b2 = sub(c, b);
    let b3 = sub(d, c);
    let n2 = cross(b2, b3);
    atan2(norm(b2) * dot(b1, n2), dot(cross(b1, b2), n2))
}
/// The signed volume `(b - a) . ((c - a) x (d - a))`.
pub fn signed_volume(a: V3, b: V3, c: V3, d: V3) -> f64 {
    dot(sub(b, a), cross(sub(c, a), sub(d, a)))
}
/// The mean of points.
pub fn centroid(points: &[V3]) -> V3 {
    let mut s = [0.0; 3];
    for p in points {
        s = add(s, *p);
    }
    scale(s, 1.0 / points.len().max(1) as f64)
}

/// A 3x3 rotation matrix (rows).
pub type M3 = [[f64; 3]; 3];

/// `m v`.
pub fn mat_vec(m: &M3, v: V3) -> V3 {
    [dot(m[0], v), dot(m[1], v), dot(m[2], v)]
}

/// The identity rotation.
pub const IDENTITY: M3 = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];

/// The rotation that takes the unit vector `from` onto the unit vector `to`.
pub fn rotation_between(from: V3, to: V3) -> M3 {
    let c = dot(from, to).clamp(-1.0, 1.0);
    let axis = cross(from, to);
    let s = norm(axis);
    if s <= 1e-12 {
        if c >= 0.0 {
            return IDENTITY;
        }
        // Half a turn about any axis perpendicular to `from`.
        let k = perpendicular(from);
        let mut m = [[0.0; 3]; 3];
        for (r, row) in m.iter_mut().enumerate() {
            for (q, value) in row.iter_mut().enumerate() {
                *value = 2.0 * k[r] * k[q] - if r == q { 1.0 } else { 0.0 };
            }
        }
        return m;
    }
    axis_angle(scale(axis, 1.0 / s), atan2(s, c))
}

/// The rotation by `angle` about the unit vector `k`.
pub fn axis_angle(k: V3, angle: f64) -> M3 {
    let (s, c) = (sin(angle), cos(angle));
    let t = 1.0 - c;
    [
        [
            c + k[0] * k[0] * t,
            k[0] * k[1] * t - k[2] * s,
            k[0] * k[2] * t + k[1] * s,
        ],
        [
            k[1] * k[0] * t + k[2] * s,
            c + k[1] * k[1] * t,
            k[1] * k[2] * t - k[0] * s,
        ],
        [
            k[2] * k[0] * t - k[1] * s,
            k[2] * k[1] * t + k[0] * s,
            c + k[2] * k[2] * t,
        ],
    ]
}

/// The rotation and translation that fit `source` onto `target` in the least-squares sense
/// (B. K. P. Horn, J. Opt. Soc. Am. A 1987, 4, 629-642: the quaternion of the largest
/// eigenvalue of the 4x4 matrix of the correlations, found here by shifted power iteration as
/// in the editor of mmff-rs). `target ~ R source + t`.
pub fn fit_rotation(source: &[V3], target: &[V3]) -> (M3, V3) {
    let cs = centroid(source);
    let ct = centroid(target);
    if source.len() < 2 {
        return (IDENTITY, sub(ct, cs));
    }
    let mut s = [[0.0; 3]; 3];
    for (p, q) in source.iter().zip(target) {
        let p = sub(*p, cs);
        let q = sub(*q, ct);
        for (i, row) in s.iter_mut().enumerate() {
            for (j, value) in row.iter_mut().enumerate() {
                *value += p[i] * q[j];
            }
        }
    }
    let tr = s[0][0] + s[1][1] + s[2][2];
    let n = [
        [tr, s[1][2] - s[2][1], s[2][0] - s[0][2], s[0][1] - s[1][0]],
        [
            s[1][2] - s[2][1],
            s[0][0] - s[1][1] - s[2][2],
            s[0][1] + s[1][0],
            s[2][0] + s[0][2],
        ],
        [
            s[2][0] - s[0][2],
            s[0][1] + s[1][0],
            -s[0][0] + s[1][1] - s[2][2],
            s[1][2] + s[2][1],
        ],
        [
            s[0][1] - s[1][0],
            s[2][0] + s[0][2],
            s[1][2] + s[2][1],
            -s[0][0] - s[1][1] + s[2][2],
        ],
    ];
    // Shift so that the wanted eigenvalue (the largest) is also the largest in magnitude.
    let shift = n
        .iter()
        .map(|row| row.iter().map(|v| v.abs()).sum::<f64>())
        .fold(0.0, f64::max)
        + 1e-9;
    let mut q = [1.0, 0.1, 0.01, 0.001];
    for _ in 0..500 {
        let mut next = [0.0; 4];
        for (i, value) in next.iter_mut().enumerate() {
            for (j, qj) in q.iter().enumerate() {
                *value += (n[i][j] + if i == j { shift } else { 0.0 }) * qj;
            }
        }
        let len = next.iter().map(|v| v * v).sum::<f64>().sqrt();
        if len <= 1e-300 {
            break;
        }
        let next = next.map(|v| v / len);
        let change: f64 = next.iter().zip(&q).map(|(a, b)| (a - b).abs()).sum();
        q = next;
        if change < 1e-15 {
            break;
        }
    }
    let [w, x, y, z] = q;
    let r = [
        [
            1.0 - 2.0 * (y * y + z * z),
            2.0 * (x * y - z * w),
            2.0 * (x * z + y * w),
        ],
        [
            2.0 * (x * y + z * w),
            1.0 - 2.0 * (x * x + z * z),
            2.0 * (y * z - x * w),
        ],
        [
            2.0 * (x * z - y * w),
            2.0 * (y * z + x * w),
            1.0 - 2.0 * (x * x + y * y),
        ],
    ];
    (r, sub(ct, mat_vec(&r, cs)))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fit_recovers_a_rotation() {
        let m = axis_angle(unit([1.0, 2.0, 3.0]).unwrap(), 1.1);
        let src = [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 2.0, 0.0],
            [0.0, 0.0, 3.0],
        ];
        let tgt: Vec<V3> = src
            .iter()
            .map(|p| add(mat_vec(&m, *p), [1.0, -2.0, 0.5]))
            .collect();
        let (r, t) = fit_rotation(&src, &tgt);
        for (p, q) in src.iter().zip(&tgt) {
            assert!(dist(add(mat_vec(&r, *p), t), *q) < 1e-9);
        }
    }

    #[test]
    fn dihedral_signs() {
        let d = dihedral(
            [1.0, 0.0, 0.0],
            [0.0, 0.0, 0.0],
            [0.0, 0.0, 1.0],
            [0.0, 1.0, 1.0],
        );
        assert!((d - std::f64::consts::FRAC_PI_2).abs() < 1e-12);
    }
}

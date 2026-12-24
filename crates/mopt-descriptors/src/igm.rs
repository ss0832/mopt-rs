//! Interaction regions of the independent gradient model: IGM on the promolecular density
//! (C. Lefebvre, G. Rubez, H. Khartabil, J.-C. Boisson, J. Contreras-Garcia, E. Henon, Phys.
//! Chem. Chem. Phys. 2017, 19, 17928-17936, DOI: 10.1039/C7CP02110K) and IGMH, the same model on
//! the Hirshfeld partition of the density of a wavefunction (T. Lu, Q. Chen, J. Comput. Chem.
//! 2022, 43, 539-555, DOI: 10.1002/jcc.26812).
//!
//! With `g_i` the gradient of the density of atom `i` at a point:
//!
//! - `g = |sum_i g_i|`, the norm of the gradient of the density;
//! - `g_IGM = |sum_i abs(g_i)|`, the gradients without their cancellation (`abs` of every
//!   Cartesian component), and `dg = g_IGM - g >= 0`;
//! - with the atoms in fragments `A` and `G_A = sum_(i in A) g_i`:
//!   `g_IGM,inter = |sum_A abs(G_A)|` and `dg_inter = g_IGM,inter - g` (cancellation between
//!   fragments only), `dg_intra = dg - dg_inter`;
//! - fragments that cut covalent bonds ([`Model::without_pairs`]): the term of the two atoms of
//!   each cut bond alone, `|abs(g_i) + abs(g_j)| - |g_i + g_j|`, left out of `dg_inter` (and so
//!   counted in `dg_intra`), so that the bond does not show between its fragments.
//!
//! The atomic densities of IGM are those of the free atoms (their sum the promolecular density).
//!
//! **H to Xe (Z = 1 to 54): fitted Hartree-Fock atoms.** The free atom is mopt-rs's own fit to
//! the spherically averaged density of the atom in its ground state; the table below and the
//! test data are written by `tools/params/fit_free_atom_densities.py`, which documents every
//! step:
//!
//! - the density: spin-unrestricted Hartree-Fock, non-relativistic, all electrons, with PySCF
//!   (Q. Sun et al., J. Chem. Phys. 2020, 153, 024109) in the primitives of the ANO-RCC basis
//!   (uncontracted; B. O. Roos et al., J. Phys. Chem. A 2004, 108, 2851 and 2005, 109, 6575);
//!   the ground configuration (NIST), the spin of Hund's first rule, the electrons of each open
//!   subshell in real m components (one determinant, held by the maximum overlap method), its
//!   density averaged over the directions. (The electrons of an open subshell spread equally
//!   over its m components would give a spherical atom directly, but in Hartree-Fock such a
//!   subshell repels itself and comes out too diffuse: 9 % (C) and 25 % (O) more density at
//!   3 Bohr, where the regions of IGM lie, and 18 % and 28 % with PySCF's spin-restricted
//!   spherical atoms.)
//! - the fit: `rho(r) = sum_k c_k g_(m_k)(b_k r)` with `g_m(t) = exp(-t) sum_(j <= m) t^j / j!`,
//!   1 to 9 terms, `m_k` from 0 to 8, `c_k, b_k > 0`, normalized to `Z` electrons exactly. Each
//!   term is positive and decreases (`g_m'(t) = -t^m / m! exp(-t)`), so the density does; plain
//!   exponentials (`m = 0`) are not enough, their sum has a convex logarithm and an atom's has
//!   not where a shell ends (carbon: 6 % in the density and 26 % in its derivative at best).
//!   Least squares of the relative errors of the density and of its derivative, the valence
//!   region (beyond the outermost maximum of `r^2 rho`, where `1e-4 <= rho <= 0.3`) weighted
//!   ten times the rest; terms added one at a time until the errors in the valence region down
//!   to `rho = 1e-3` are 1 % (density) and 3 % (derivative).
//! - the errors in the valence region down to `rho = 1e-3`, where the intermolecular regions
//!   of IGM lie: at most 1.1 % in the density (Pd) and 3.0 % in its derivative (Sr); down to
//!   `1e-4` at most 4.0 % (Sb) and 3.0 %. The errors of every element are written with its
//!   terms. The densities in the uncontracted def2-QZVPPD basis differ from those of ANO-RCC by
//!   less than 0.5 % in the valence region (H, C, O).
//!
//! **Beyond Xe: Slater's rules.** From Cs on (and on request, [`FreeAtom::slater`]) the free
//! atom is the spherical density of single-zeta Slater functions with the exponents of
//! Slater's rules (J. C. Slater, Phys. Rev. 1930, 36, 57-64): the electrons of the ground
//! configuration in the order of Madelung (no exceptions such as Cr or Cu), grouped as
//! (1s)(2s,2p)(3s,3p)(3d)(4s,4p)(4d)(4f)(5s,5p)..., screened by 0.35 for every other electron of
//! the group (0.30 in 1s), 0.85 (s and p groups) for every electron of the shell below and 1.00
//! for every deeper one (d and f groups: 1.00 for every electron of the groups before them), with
//! the effective principal quantum numbers 1, 2, 3, 3.7, 4.0, 4.2 (4.2 also for n = 7). A group
//! of `N` electrons adds `N (2 zeta)^(2n+1) / Gamma(2n + 1) r^(2n - 2) exp(-2 zeta r) / (4 pi)`
//! with `zeta = (Z - S)/n`. These densities are much coarser than the fitted ones (against the
//! Hartree-Fock density at 3 and 4 Bohr: carbon 28 % and 61 % below, oxygen 75 % and 94 %
//! below); the regions of atoms beyond Xe are qualitative.
//!
//! IGMH: the atomic densities are `rho_i = w_i rho` with the Hirshfeld weights
//! `w_i = rho_i^0 / sum_j rho_j^0` of the free atoms above, and `g_i = grad(w_i rho) =
//! w_i grad(rho) + rho grad(w_i)`, `grad(w_i) = (grad(rho_i^0) - w_i grad(rho^0)) / rho^0`, so
//! that `sum_i g_i = grad(rho)`.
//!
//! The sign of the second eigenvalue of the Hessian of the density times the density
//! (`sign(lambda_2) rho`, the colour of the regions) is taken from central differences of the
//! gradient on the grid (one-sided at its faces).
//!
//! MultiOptPy: no counterpart (new in mopt-rs).
//!
//! This file is part of mopt-rs.
//! Copyright (C) 2023-2026 ss0832
//! SPDX-License-Identifier: GPL-3.0-or-later

use core::f64::consts::PI;
use core::ops::Range;

use crate::error::{DescriptorError, Result};
use crate::field::{BasisSet, DensityTerms, Grid};
use crate::geometry::symmetric3_eigenvalues;

/// The subshells in the order of Madelung: (n, l).
const MADELUNG: [(u8, u8); 19] = [
    (1, 0),
    (2, 0),
    (2, 1),
    (3, 0),
    (3, 1),
    (4, 0),
    (3, 2),
    (4, 1),
    (5, 0),
    (4, 2),
    (5, 1),
    (6, 0),
    (4, 3),
    (5, 2),
    (6, 1),
    (7, 0),
    (5, 3),
    (6, 2),
    (7, 1),
];

/// The groups of Slater in his order: (n, 0 for s and p, else l).
const GROUPS: [(u8, u8); 13] = [
    (1, 0),
    (2, 0),
    (3, 0),
    (3, 2),
    (4, 0),
    (4, 2),
    (4, 3),
    (5, 0),
    (5, 2),
    (5, 3),
    (6, 0),
    (6, 2),
    (7, 0),
];

/// The effective principal quantum number of Slater.
fn effective_n(n: u8) -> f64 {
    match n {
        1 => 1.0,
        2 => 2.0,
        3 => 3.0,
        4 => 3.7,
        5 => 4.0,
        _ => 4.2,
    }
}

/// The last element with a fitted free atom (Xe).
pub const LAST_FITTED: u8 = 54;

// BEGIN fit_free_atom_densities.py: FITTED
/// `(c, m, b)` of the terms `c g_m(b r)`, `g_m(t) = exp(-t) sum_(j <= m) t^j / j!`
/// (e/Bohr^3, 1/Bohr), of the fitted free atoms H to Xe (module documentation).
/// The comment of every element: its largest errors of the density and of its
/// derivative in the valence region down to `rho = 0.001` and down to `0.0001`.
const FITTED: [&[(f64, u8, f64)]; 54] = [
    // H, 1 term: 0.24 %, 0.49 % to 0.001; 0.88 %, 0.53 % to 0.0001
    &[(3.1800185675e-01, 0, 1.9993546564e+00)],
    // He, 3 terms: 0.46 %, 0.85 % to 0.001; 0.80 %, 1.66 % to 0.0001
    &[
        (3.1049585239e-01, 1, 1.0583044331e+01),
        (1.9496090591e+00, 0, 4.2262733528e+00),
        (1.2506810849e+00, 0, 2.8736783406e+00),
    ],
    // Li, 3 terms: 0.41 %, 2.86 % to 0.001; 1.24 %, 2.86 % to 0.0001
    &[
        (1.3549653020e+01, 0, 5.6293134014e+00),
        (1.2190999261e-03, 8, 2.5146956451e+00),
        (5.4165636401e-03, 2, 1.2075583894e+00),
    ],
    // Be, 5 terms: 0.14 %, 0.42 % to 0.001; 0.33 %, 0.53 % to 0.0001
    &[
        (2.2501830472e+01, 0, 1.3283603179e+01),
        (1.2964457517e+01, 1, 9.2612068257e+00),
        (1.1805740721e-02, 8, 4.4689586782e+00),
        (1.7086619337e-02, 4, 2.1946482640e+00),
        (6.3016643033e-03, 0, 1.0239692186e+00),
    ],
    // B, 5 terms: 0.24 %, 0.91 % to 0.001; 0.91 %, 0.91 % to 0.0001
    &[
        (4.2915096727e+01, 0, 1.7809208718e+01),
        (2.9147433504e+01, 1, 1.2102978380e+01),
        (8.2524949620e-02, 5, 4.0576014725e+00),
        (6.0574409222e-03, 8, 3.5529079396e+00),
        (3.7775221022e-02, 1, 1.6421776932e+00),
    ],
    // C, 5 terms: 0.39 %, 0.57 % to 0.001; 1.13 %, 0.86 % to 0.0001
    &[
        (7.0667409251e+01, 0, 2.3223945266e+01),
        (5.6882896767e+01, 1, 1.5166253502e+01),
        (5.3181968598e-02, 8, 6.9920080224e+00),
        (2.1569720801e-01, 2, 2.7822744758e+00),
        (2.1909515375e-01, 0, 1.7336641847e+00),
    ],
    // N, 5 terms: 0.62 %, 1.23 % to 0.001; 0.62 %, 1.23 % to 0.0001
    &[
        (1.0598242386e+02, 0, 2.9650488050e+01),
        (1.0001922659e+02, 1, 1.8428316482e+01),
        (8.9677045964e-02, 8, 8.0166828040e+00),
        (8.8150207232e-01, 1, 2.8248925163e+00),
        (1.7755070509e-01, 0, 1.9121966219e+00),
    ],
    // O, 5 terms: 0.69 %, 1.99 % to 0.001; 1.32 %, 1.99 % to 0.0001
    &[
        (1.3575176968e+02, 0, 4.1640089491e+01),
        (1.7448750557e+02, 1, 2.2850189718e+01),
        (1.4469164385e-01, 8, 8.7445073724e+00),
        (1.5287090215e-04, 8, 3.0532058366e+00),
        (3.9036790757e+00, 0, 2.6029865356e+00),
    ],
    // F, 5 terms: 0.55 %, 2.30 % to 0.001; 1.19 %, 2.30 % to 0.0001
    &[
        (2.0128459606e+02, 0, 4.4752195652e+01),
        (2.4388781003e+02, 1, 2.5120798152e+01),
        (2.3102042355e-01, 8, 9.9336408957e+00),
        (5.3040590555e-04, 8, 3.6261504090e+00),
        (6.3621652192e+00, 0, 2.9274558473e+00),
    ],
    // Ne, 5 terms: 0.76 %, 1.38 % to 0.001; 1.01 %, 1.40 % to 0.0001
    &[
        (2.9051353738e+02, 0, 4.6565629653e+01),
        (3.2329213344e+02, 1, 2.7353450524e+01),
        (3.9144356571e-01, 8, 1.1311575204e+01),
        (1.0068755215e-03, 8, 4.0921178891e+00),
        (9.7575709402e+00, 0, 3.2479817346e+00),
    ],
    // Na, 5 terms: 0.39 %, 2.42 % to 0.001; 2.03 %, 2.42 % to 0.0001
    &[
        (8.2906905827e+02, 0, 2.3090145881e+01),
        (1.1671453439e+00, 6, 9.0284245932e+00),
        (1.4404024649e+01, 0, 4.2215374007e+00),
        (1.3038906529e-03, 8, 2.2747418909e+00),
        (6.3692007473e-03, 1, 9.7632698185e-01),
    ],
    // Mg, 6 terms: 0.14 %, 0.32 % to 0.001; 0.15 %, 0.53 % to 0.0001
    &[
        (1.0856090933e+03, 0, 2.4066511509e+01),
        (5.3278342439e+00, 8, 1.8315298498e+01),
        (1.5079265513e+00, 7, 1.0288254451e+01),
        (4.7591932287e-03, 8, 3.4811712649e+00),
        (1.0077682631e-02, 4, 1.8894519242e+00),
        (8.8098329929e-03, 1, 1.2194937956e+00),
    ],
    // Al, 6 terms: 0.16 %, 1.47 % to 0.001; 0.16 %, 1.47 % to 0.0001
    &[
        (1.3911487313e+03, 0, 2.6941166508e+01),
        (5.8800789268e+00, 5, 1.1534479872e+01),
        (1.6984833112e+01, 0, 5.5384022234e+00),
        (1.7326049344e-02, 8, 4.1715316745e+00),
        (2.3230026730e-02, 4, 2.1083386049e+00),
        (2.3363954843e-04, 8, 1.9229362709e+00),
    ],
    // Si, 6 terms: 0.11 %, 1.27 % to 0.001; 0.11 %, 1.27 % to 0.0001
    &[
        (1.7504093684e+03, 0, 2.8924853589e+01),
        (9.4190548740e+00, 5, 1.3113082340e+01),
        (1.7782721594e+01, 0, 6.1466192169e+00),
        (5.4702828853e-02, 8, 4.7947509127e+00),
        (2.0594299748e-02, 7, 3.1283295736e+00),
        (9.3518348726e-04, 8, 2.3691998927e+00),
    ],
    // P, 6 terms: 0.32 %, 2.92 % to 0.001; 0.78 %, 2.92 % to 0.0001
    &[
        (6.2202861380e+02, 1, 7.3841992722e+01),
        (1.4618873364e+03, 0, 2.6127824000e+01),
        (1.3000075406e+01, 8, 1.9592112402e+01),
        (6.0230823638e-02, 8, 5.1648455172e+00),
        (1.0056176273e-01, 3, 2.4267380337e+00),
        (2.3070803094e-02, 0, 1.2958541790e+00),
    ],
    // S, 6 terms: 0.30 %, 2.89 % to 0.001; 0.97 %, 2.89 % to 0.0001
    &[
        (2.6569109118e+03, 0, 3.2797977472e+01),
        (5.4767913247e+00, 8, 1.9530021036e+01),
        (2.0824627611e+01, 4, 1.6149733761e+01),
        (1.8308891788e-01, 7, 5.2168398285e+00),
        (1.8049335212e-02, 8, 3.8640439305e+00),
        (9.1432998065e-02, 1, 1.8207302458e+00),
    ],
    // Cl, 7 terms: 0.25 %, 2.51 % to 0.001; 0.32 %, 2.51 % to 0.0001
    &[
        (5.4449687038e+01, 8, 1.3394570991e+02),
        (3.1287502088e+03, 0, 3.6157761836e+01),
        (2.2074387557e+01, 6, 1.9421835747e+01),
        (2.9864111402e+01, 1, 1.3873338661e+01),
        (3.2416588882e-01, 7, 5.9256723812e+00),
        (6.0813655592e-02, 7, 4.1485166070e+00),
        (5.3095432688e-03, 6, 2.8396786323e+00),
    ],
    // Ar, 8 terms: 0.24 %, 2.10 % to 0.001; 0.25 %, 2.10 % to 0.0001
    &[
        (1.4948995999e+02, 2, 5.2985074762e+01),
        (3.6563995289e+03, 0, 3.8463897340e+01),
        (1.9662194733e+01, 8, 3.8249304222e+01),
        (2.0519326872e+01, 8, 2.4403809143e+01),
        (4.1066352185e-01, 8, 7.3028460458e+00),
        (1.0395485918e-01, 7, 4.9912658697e+00),
        (4.3066866734e-02, 6, 3.9740461088e+00),
        (6.7108003154e-03, 6, 3.0944761408e+00),
    ],
    // K, 7 terms: 0.14 %, 0.46 % to 0.001; 0.14 %, 0.46 % to 0.0001
    &[
        (4.4754172207e+03, 0, 3.8100421067e+01),
        (3.8938840234e+01, 8, 2.8651585247e+01),
        (4.3358884288e-01, 8, 8.0189060519e+00),
        (4.8551979388e-01, 4, 4.2749850354e+00),
        (1.7597083015e-03, 7, 1.8348898947e+00),
        (1.9894016228e-04, 8, 1.4481665214e+00),
        (6.0536078183e-04, 0, 9.6904178681e-01),
    ],
    // Ca, 6 terms: 0.78 %, 2.42 % to 0.001; 3.19 %, 2.42 % to 0.0001
    &[
        (5.2157192893e+03, 0, 4.6599330471e+01),
        (3.1112914998e+02, 0, 1.0125650762e+01),
        (4.3936038677e-01, 8, 8.1306733870e+00),
        (8.9144921767e-01, 4, 5.3295705613e+00),
        (3.7758149605e-03, 8, 2.3088109690e+00),
        (3.4512274770e-02, 0, 8.6707371587e-01),
    ],
    // Sc, 6 terms: 0.50 %, 2.45 % to 0.001; 0.84 %, 2.45 % to 0.0001
    &[
        (6.0579203783e+03, 0, 4.8958310518e+01),
        (3.6645647460e+02, 0, 1.0615044221e+01),
        (1.0355057463e+00, 7, 8.2078816420e+00),
        (5.4401310740e-01, 4, 5.1714124517e+00),
        (2.6115452773e-03, 8, 2.4745054051e+00),
        (3.3408117565e-02, 1, 1.1549930565e+00),
    ],
    // Ti, 6 terms: 0.30 %, 1.73 % to 0.001; 0.36 %, 1.73 % to 0.0001
    &[
        (6.9916682736e+03, 0, 5.1131217936e+01),
        (4.1718169565e+02, 0, 1.0925973585e+01),
        (1.3504254007e+00, 8, 9.7665418906e+00),
        (4.2198515419e-01, 6, 6.2497483184e+00),
        (3.4056156941e-02, 2, 1.4209197032e+00),
        (5.6368248996e-07, 6, 7.8076026406e-01),
    ],
    // V, 5 terms: 0.78 %, 1.80 % to 0.001; 0.78 %, 1.80 % to 0.0001
    &[
        (7.3239858840e+03, 0, 3.9009654833e+01),
        (3.6534484989e-01, 8, 8.4364705068e+00),
        (3.9805187175e+01, 0, 4.1361335454e+00),
        (1.5461689506e-03, 5, 1.8300852298e+00),
        (6.6901707832e-02, 1, 1.3263018126e+00),
    ],
    // Cr, 4 terms: 0.80 %, 1.91 % to 0.001; 1.02 %, 1.91 % to 0.0001
    &[
        (8.3419729873e+03, 0, 4.0787775427e+01),
        (4.0010338540e+01, 0, 3.7956539159e+00),
        (9.8065774272e-04, 7, 1.9449704337e+00),
        (5.7970763939e-02, 2, 1.9013759451e+00),
    ],
    // Mn, 6 terms: 0.29 %, 1.18 % to 0.001; 0.29 %, 1.18 % to 0.0001
    &[
        (1.0450269298e+04, 0, 5.0954931386e+01),
        (1.1085290251e+02, 8, 4.1932437940e+01),
        (1.8126908687e+00, 7, 9.7914533630e+00),
        (1.2741240653e+01, 0, 3.3874953121e+00),
        (3.1579491686e-02, 3, 1.9099170326e+00),
        (1.4811127995e-03, 5, 1.6795788961e+00),
    ],
    // Fe, 6 terms: 0.32 %, 0.92 % to 0.001; 0.73 %, 0.92 % to 0.0001
    &[
        (1.1785240167e+04, 0, 5.3050401554e+01),
        (1.2666651130e+02, 8, 4.3970272491e+01),
        (1.8468335685e+00, 8, 1.1265200532e+01),
        (1.6805095261e+01, 0, 3.5050165995e+00),
        (1.5951427766e-02, 5, 2.7783641719e+00),
        (1.4644734315e-02, 3, 1.6547450199e+00),
    ],
    // Co, 6 terms: 0.27 %, 0.97 % to 0.001; 0.35 %, 0.97 % to 0.0001
    &[
        (1.3235054258e+04, 0, 5.5218469357e+01),
        (1.4394340832e+02, 8, 4.6272815284e+01),
        (2.0212525206e+00, 8, 1.1730507445e+01),
        (2.2932898074e+01, 0, 3.7608429853e+00),
        (6.0369376487e-02, 2, 1.7789274064e+00),
        (1.0643806519e-03, 5, 1.7565634558e+00),
    ],
    // Ni, 7 terms: 0.39 %, 1.29 % to 0.001; 0.39 %, 1.29 % to 0.0001
    &[
        (2.6902857036e+03, 5, 1.1200000000e+03),
        (9.8907377255e+03, 1, 9.5644167956e+01),
        (1.0340146368e+03, 0, 1.5121651770e+01),
        (2.5662087254e+00, 8, 1.2144577872e+01),
        (2.2483399696e+01, 0, 3.7980783196e+00),
        (3.8197483124e-02, 2, 1.7429418863e+00),
        (9.7679409520e-02, 0, 1.2433137806e+00),
    ],
    // Cu, 4 terms: 0.52 %, 2.68 % to 0.001; 0.52 %, 2.68 % to 0.0001
    &[
        (1.5059334471e+04, 0, 5.0673346586e+01),
        (9.7889593671e+01, 0, 4.8396439278e+00),
        (4.2905325802e-01, 2, 3.5822957278e+00),
        (1.4318832392e-01, 0, 1.2079464372e+00),
    ],
    // Zn, 4 terms: 0.80 %, 1.48 % to 0.001; 0.80 %, 1.82 % to 0.0001
    &[
        (1.6663469886e+04, 0, 5.2248376945e+01),
        (1.1106642928e+02, 0, 4.9189658850e+00),
        (1.4979810570e-01, 2, 2.5897495068e+00),
        (1.3445843400e-02, 4, 2.0162121388e+00),
    ],
    // Ga, 4 terms: 0.68 %, 2.61 % to 0.001; 1.04 %, 2.61 % to 0.0001
    &[
        (1.8523701866e+04, 0, 5.4570376910e+01),
        (1.3610329605e+02, 0, 5.2224335346e+00),
        (6.4256344838e-02, 3, 2.6142504653e+00),
        (6.2820830033e-02, 1, 1.3978836705e+00),
    ],
    // Ge, 6 terms: 0.61 %, 1.50 % to 0.001; 0.61 %, 1.67 % to 0.0001
    &[
        (2.2262991719e+04, 0, 6.5798641905e+01),
        (2.4963215096e+02, 8, 5.6697963972e+01),
        (5.7114399883e+00, 8, 1.4437776053e+01),
        (5.6838279612e+01, 0, 5.0051860712e+00),
        (5.8416498488e-02, 4, 2.9129773627e+00),
        (1.1830162938e-01, 1, 1.5800568898e+00),
    ],
    // As, 6 terms: 0.68 %, 2.25 % to 0.001; 2.47 %, 2.25 % to 0.0001
    &[
        (2.4630194536e+04, 0, 6.9209678934e+01),
        (3.4886699259e+02, 5, 4.3065144177e+01),
        (7.6482412815e+00, 7, 1.3460385907e+01),
        (3.5649716573e+01, 1, 7.4156177755e+00),
        (2.8082712196e-01, 2, 2.2981043190e+00),
        (9.0172866286e-02, 0, 1.3490419764e+00),
    ],
    // Se, 6 terms: 0.78 %, 2.05 % to 0.001; 1.49 %, 2.05 % to 0.0001
    &[
        (2.6807621948e+04, 0, 7.0422129299e+01),
        (2.8376141553e+02, 8, 6.1251823636e+01),
        (1.1658550304e+01, 8, 1.5459016056e+01),
        (1.3885477928e+02, 0, 8.4759835042e+00),
        (1.4606172981e-01, 4, 3.2438667037e+00),
        (7.5637487328e-01, 0, 1.6325803964e+00),
    ],
    // Br, 7 terms: 0.74 %, 1.32 % to 0.001; 2.55 %, 1.71 % to 0.0001
    &[
        (4.6469739295e+03, 4, 1.8581804255e+02),
        (2.3854174491e+04, 0, 1.0418113158e+02),
        (1.9249952887e+03, 0, 1.7376309687e+01),
        (1.7177377543e+01, 8, 1.6571585281e+01),
        (6.4995733580e-02, 8, 5.4880842075e+00),
        (9.5965066564e-04, 8, 2.8028060812e+00),
        (4.7063139373e-01, 2, 2.5483550094e+00),
    ],
    // Kr, 6 terms: 0.77 %, 1.37 % to 0.001; 2.83 %, 1.83 % to 0.0001
    &[
        (3.1559924969e+04, 0, 8.2992295344e+01),
        (2.0914569614e+01, 8, 1.7657031514e+01),
        (1.8808475400e+03, 0, 1.7419810359e+01),
        (1.2697112473e-01, 8, 6.0704857270e+00),
        (4.2404867740e-01, 3, 3.1366874680e+00),
        (8.8311985033e-03, 5, 2.6682129461e+00),
    ],
    // Rb, 9 terms: 0.36 %, 0.81 % to 0.001; 0.36 %, 0.81 % to 0.0001
    &[
        (3.4751344170e+04, 0, 7.6384422835e+01),
        (3.1383212682e+02, 8, 6.7983060175e+01),
        (1.6062029824e+02, 4, 3.5890000452e+01),
        (2.9160181974e+01, 8, 1.9251341819e+01),
        (4.6807485648e-01, 8, 7.0109304304e+00),
        (1.2349033274e-01, 8, 5.0118455181e+00),
        (1.2819694273e-03, 8, 2.0551846457e+00),
        (4.6156978811e-04, 8, 1.5013047636e+00),
        (1.6597138320e-05, 3, 8.2443369662e-01),
    ],
    // Sr, 7 terms: 0.75 %, 3.00 % to 0.001; 1.37 %, 3.00 % to 0.0001
    &[
        (2.8823848643e+04, 1, 1.4073697721e+02),
        (2.8813179262e+03, 0, 2.0285121484e+01),
        (2.9733245347e+01, 8, 2.0127703262e+01),
        (5.4319770362e-01, 7, 6.1203522175e+00),
        (2.9620772366e+00, 0, 2.7754468664e+00),
        (3.2557790181e-03, 7, 1.9933563319e+00),
        (6.7554614246e-03, 2, 1.0941288372e+00),
    ],
    // Y, 7 terms: 0.71 %, 2.67 % to 0.001; 1.08 %, 2.67 % to 0.0001
    &[
        (4.0766316987e+04, 0, 8.1199367179e+01),
        (4.5578865374e+02, 8, 6.8373518421e+01),
        (2.2610789131e+02, 1, 3.1343475569e+01),
        (3.9972784175e+01, 8, 2.2027702964e+01),
        (5.8296735109e-01, 7, 6.4937454484e+00),
        (4.8146555524e+00, 0, 2.8203195039e+00),
        (1.9487021771e-02, 3, 1.4656286308e+00),
    ],
    // Zr, 7 terms: 0.44 %, 1.12 % to 0.001; 0.44 %, 1.12 % to 0.0001
    &[
        (3.3573875346e+04, 1, 1.4850616832e+02),
        (3.9378162198e+01, 8, 2.2266647887e+01),
        (3.4633832344e+03, 0, 2.1672308000e+01),
        (9.5302349522e-01, 6, 6.3812315564e+00),
        (2.8395387187e+00, 0, 2.4717320525e+00),
        (2.0313131741e-02, 4, 1.8585298286e+00),
        (5.4024478769e-04, 8, 1.8154568123e+00),
    ],
    // Nb, 6 terms: 0.25 %, 0.72 % to 0.001; 0.25 %, 0.72 % to 0.0001
    &[
        (3.6145600597e+04, 1, 1.5213348251e+02),
        (4.4952675369e+01, 8, 2.2955629371e+01),
        (3.7397387692e+03, 0, 2.2172149294e+01),
        (1.4301013857e+00, 6, 6.7795324508e+00),
        (8.7118945384e-02, 7, 5.0704657832e+00),
        (2.8116460815e-01, 0, 1.1865537598e+00),
    ],
    // Mo, 8 terms: 0.33 %, 1.42 % to 0.001; 0.36 %, 1.42 % to 0.0001
    &[
        (1.3033325050e+04, 7, 1.5030193855e+03),
        (3.0701170007e+04, 1, 1.1992509365e+02),
        (7.4130021300e+02, 8, 7.8015584920e+01),
        (6.1264116108e+01, 8, 2.5175834361e+01),
        (1.1909320208e+00, 6, 6.8108516420e+00),
        (3.5309615474e+00, 0, 2.3144770486e+00),
        (6.5423682249e-02, 1, 1.3480360346e+00),
        (1.0092541021e-06, 8, 1.1106882320e+00),
    ],
    // Tc, 7 terms: 0.36 %, 2.34 % to 0.001; 0.39 %, 2.34 % to 0.0001
    &[
        (4.0553950433e+04, 1, 1.6408761270e+02),
        (5.4488509513e+03, 0, 3.1967001083e+01),
        (5.9647022442e+02, 0, 9.0992029920e+00),
        (1.0847412114e+00, 8, 8.3535163377e+00),
        (6.1166639238e-03, 6, 2.3283281078e+00),
        (3.7905100274e+00, 0, 2.2947041625e+00),
        (1.1806166933e-02, 2, 1.2962046821e+00),
    ],
    // Ru, 7 terms: 0.57 %, 1.49 % to 0.001; 1.64 %, 1.49 % to 0.0001
    &[
        (2.4556862613e+04, 1, 1.4241273051e+02),
        (2.7420036418e+04, 0, 1.4112722550e+02),
        (4.8505460292e+03, 0, 3.1034090411e+01),
        (6.5535747663e+02, 0, 9.2917229306e+00),
        (1.5768625869e+00, 8, 8.9305948997e+00),
        (5.1565853799e-01, 4, 4.2583518997e+00),
        (2.2341824802e-01, 0, 1.2018260031e+00),
    ],
    // Rh, 7 terms: 0.94 %, 2.30 % to 0.001; 1.86 %, 2.30 % to 0.0001
    &[
        (4.6273618388e+04, 1, 1.7189849096e+02),
        (6.3690245902e+03, 0, 3.4754310869e+01),
        (8.0889810438e+02, 0, 1.0196646190e+01),
        (1.1801094216e+00, 8, 8.8694671708e+00),
        (8.2111855965e+00, 0, 2.5591566474e+00),
        (6.1661706041e-03, 4, 1.8377792067e+00),
        (4.8266660869e-02, 0, 1.1069196815e+00),
    ],
    // Pd, 9 terms: 1.08 %, 2.34 % to 0.001; 3.71 %, 2.81 % to 0.0001
    &[
        (3.2084412413e+04, 0, 1.9312593601e+02),
        (3.0425027038e+04, 1, 1.3338910654e+02),
        (8.0420101793e+02, 8, 8.2138433787e+01),
        (4.9694615665e+03, 0, 4.9713350769e+01),
        (9.2236910573e+01, 8, 2.8261306858e+01),
        (2.6344477205e+00, 8, 9.4039373534e+00),
        (3.3038708603e-01, 7, 5.4112279504e+00),
        (1.1425137702e-02, 8, 3.4156959939e+00),
        (2.9390556990e-06, 8, 1.3278614233e+00),
    ],
    // Ag, 7 terms: 0.66 %, 1.97 % to 0.001; 2.70 %, 2.67 % to 0.0001
    &[
        (5.2749885365e+04, 1, 1.7923723438e+02),
        (7.2444186579e+03, 0, 3.5828512553e+01),
        (8.9676584504e+02, 0, 1.0184136198e+01),
        (2.4923767502e+00, 8, 9.4748010457e+00),
        (3.9661736341e-01, 5, 4.7569943632e+00),
        (8.0690374723e-01, 0, 2.1933297000e+00),
        (1.8429360688e-02, 2, 1.4486280076e+00),
    ],
    // Cd, 7 terms: 0.60 %, 2.17 % to 0.001; 0.79 %, 2.17 % to 0.0001
    &[
        (5.6012869170e+04, 1, 1.8315939362e+02),
        (7.7866276283e+03, 0, 3.7773616923e+01),
        (1.0942760815e+03, 0, 1.1193001834e+01),
        (1.9006194547e+00, 8, 9.6582420610e+00),
        (1.2136562352e+01, 0, 2.8830693407e+00),
        (1.3646535829e-02, 5, 2.3780213373e+00),
        (1.0815930987e-02, 2, 1.4269899186e+00),
    ],
    // In, 8 terms: 0.97 %, 2.96 % to 0.001; 3.30 %, 2.96 % to 0.0001
    &[
        (4.7293259485e+04, 1, 3.3561433698e+02),
        (2.1451315462e+04, 4, 2.7281474331e+02),
        (1.1223524744e+02, 7, 2.9037982989e+01),
        (6.7283661187e+03, 0, 2.7409228301e+01),
        (1.9143673727e+00, 8, 9.8245546123e+00),
        (2.2608430843e+01, 0, 3.5194297362e+00),
        (8.6476285221e-05, 8, 1.7787742068e+00),
        (1.4130370740e-01, 1, 1.4737045162e+00),
    ],
    // Sn, 7 terms: 0.76 %, 1.11 % to 0.001; 3.41 %, 2.28 % to 0.0001
    &[
        (8.7119830069e+04, 0, 1.0344803116e+02),
        (1.2185738548e+03, 8, 9.4069953137e+01),
        (1.5169233946e+02, 7, 2.9870137113e+01),
        (4.9305069650e+00, 8, 1.1086237348e+01),
        (5.3615113020e-01, 7, 7.0658664872e+00),
        (2.1620655946e-02, 8, 3.9257656879e+00),
        (6.8733235928e-02, 2, 1.6692445045e+00),
    ],
    // Sb, 6 terms: 0.72 %, 1.60 % to 0.001; 4.02 %, 2.27 % to 0.0001
    &[
        (8.8833811946e+04, 0, 9.8990118752e+01),
        (1.2981621318e+03, 1, 1.9336865537e+01),
        (3.2317199586e+00, 8, 1.1092120891e+01),
        (4.3228143426e+01, 0, 4.2671426925e+00),
        (4.2085967869e-02, 6, 3.2117314562e+00),
        (1.7833378853e-01, 1, 1.6268441462e+00),
    ],
    // Te, 7 terms: 0.68 %, 1.11 % to 0.001; 3.19 %, 1.92 % to 0.0001
    &[
        (9.8235572369e+04, 0, 1.0775222885e+02),
        (1.3928164784e+03, 8, 9.8784622855e+01),
        (1.8212914694e+02, 7, 3.1935017945e+01),
        (6.0443511085e+00, 8, 1.1715214331e+01),
        (5.0077814796e-02, 7, 3.7308731323e+00),
        (5.2242657982e+00, 0, 3.3210379306e+00),
        (2.5693894521e-01, 1, 1.7187572129e+00),
    ],
    // I, 6 terms: 0.93 %, 1.23 % to 0.001; 3.34 %, 2.11 % to 0.0001
    &[
        (9.9068014102e+02, 8, 1.1376847679e+02),
        (1.0446659518e+05, 0, 1.1312264944e+02),
        (1.5688807061e+03, 0, 1.2231658641e+01),
        (7.1618148285e+00, 8, 1.2102436643e+01),
        (9.3274389256e-02, 6, 3.7484460453e+00),
        (4.0591366185e-01, 1, 1.8585031979e+00),
    ],
    // Xe, 8 terms: 0.78 %, 2.02 % to 0.001; 2.12 %, 2.02 % to 0.0001
    &[
        (8.8183070501e+03, 8, 4.5525512011e+02),
        (1.0192612761e+05, 0, 1.4275075490e+02),
        (4.7685404574e+03, 1, 3.9852454819e+01),
        (1.9470661558e+02, 7, 3.3513000615e+01),
        (1.0553828942e+01, 7, 1.2005017953e+01),
        (2.1021997834e-01, 6, 3.9050897727e+00),
        (6.7593943462e-03, 8, 3.0320574227e+00),
        (3.6958877724e-01, 1, 2.3958570903e+00),
    ],
];
// END fit_free_atom_densities.py: FITTED

/// The spherical density of a free atom (module documentation).
#[derive(Debug, Clone, PartialEq)]
pub struct FreeAtom {
    /// Slater's rules: `(c, a, b)` of every group, `c r^a exp(-b r)`.
    terms: Vec<(f64, f64, f64)>,
    /// The fitted atom: `(c, m, b)` of every term, `c g_m(b r)`.
    fitted: &'static [(f64, u8, f64)],
    electrons: f64,
    /// Beyond this distance (Bohr) the density is below `1e-14`.
    reach: f64,
}

impl FreeAtom {
    /// The free atom of the element `z` (1 to 118): the fitted Hartree-Fock atom up to Xe,
    /// Slater's rules beyond (module documentation).
    pub fn new(z: u8) -> Result<Self> {
        match usize::from(z).checked_sub(1).and_then(|i| FITTED.get(i)) {
            Some(fitted) => Ok(Self::with_terms(Vec::new(), fitted, f64::from(z))),
            None => Self::slater(z),
        }
    }

    /// Whether the density is the fitted Hartree-Fock atom (else Slater's rules).
    pub fn is_fitted(&self) -> bool {
        !self.fitted.is_empty()
    }

    fn with_terms(
        terms: Vec<(f64, f64, f64)>,
        fitted: &'static [(f64, u8, f64)],
        electrons: f64,
    ) -> Self {
        let mut atom = Self {
            terms,
            fitted,
            electrons,
            reach: f64::INFINITY,
        };
        // The density falls monotonically far out; find where it is negligible.
        let mut r = 4.0;
        while r < 60.0 && atom.density(r).0 > 1e-14 {
            r += 0.5;
        }
        atom.reach = r;
        atom
    }

    /// The free atom of the element `z` (1 to 118) from Slater's rules (module documentation).
    pub fn slater(z: u8) -> Result<Self> {
        if z == 0 || z > 118 {
            return Err(DescriptorError::new(format!(
                "no free-atom density of element {z}"
            )));
        }
        // Electrons of every group of Slater.
        let mut occ = [0u32; GROUPS.len()];
        let mut left = u32::from(z);
        for &(n, l) in &MADELUNG {
            if left == 0 {
                break;
            }
            let cap = 2 * (2 * u32::from(l) + 1);
            let take = cap.min(left);
            left -= take;
            let key = (n, if l <= 1 { 0 } else { l });
            if let Some(g) = GROUPS.iter().position(|&x| x == key) {
                occ[g] += take;
            }
        }
        let mut terms = Vec::new();
        for (g, &(n, kind)) in GROUPS.iter().enumerate() {
            if occ[g] == 0 {
                continue;
            }
            let same = f64::from(occ[g] - 1) * if n == 1 { 0.30 } else { 0.35 };
            let mut s = same;
            for (h, &(m, _)) in GROUPS.iter().enumerate().take(g) {
                let e = f64::from(occ[h]);
                s += if kind != 0 {
                    e
                } else if m + 1 == n {
                    0.85 * e
                } else if m + 1 < n {
                    e
                } else {
                    0.0
                };
            }
            let ns = effective_n(n);
            let zeta = (f64::from(z) - s) / ns;
            if zeta <= 0.0 {
                return Err(DescriptorError::new(format!(
                    "element {z}: no positive exponent by Slater's rules"
                )));
            }
            let norm2 = libm::pow(2.0 * zeta, 2.0 * ns + 1.0) / libm::tgamma(2.0 * ns + 1.0);
            terms.push((
                f64::from(occ[g]) * norm2 / (4.0 * PI),
                2.0 * ns - 2.0,
                2.0 * zeta,
            ));
        }
        Ok(Self::with_terms(terms, &[], f64::from(z)))
    }

    /// The number of electrons.
    pub fn electrons(&self) -> f64 {
        self.electrons
    }

    /// The density at the distance `r` (Bohr) and its first and second radial derivatives.
    pub fn density(&self, r: f64) -> (f64, f64, f64) {
        let (mut f, mut d1, mut d2) = (0.0, 0.0, 0.0);
        // g_m(t) = exp(-t) sum_(j <= m) t^j / j!: g_m' = -b t^m / m! exp(-t),
        // g_m'' = b^2 (t^m / m! - t^(m-1) / (m-1)!) exp(-t).
        for &(c, m, b) in self.fitted {
            let t = b * r;
            let e = c * libm::exp(-t);
            let (mut sum, mut last, mut before) = (1.0, 1.0, 0.0);
            for j in 1..=m {
                before = last;
                last *= t / f64::from(j);
                sum += last;
            }
            f += e * sum;
            d1 -= e * b * last;
            d2 += e * b * b * (last - before);
        }
        for &(c, a, b) in &self.terms {
            let v = c * libm::pow(r, a) * libm::exp(-b * r);
            if r > 1e-12 {
                let q = a / r - b;
                f += v;
                d1 += v * q;
                d2 += v * (q * q - a / (r * r));
            } else if a == 0.0 {
                f += v;
                d1 -= b * v;
                d2 += b * b * v;
            }
        }
        (f, d1, d2)
    }
}

/// The free atoms of IGM and of the Hirshfeld weights of IGMH (module documentation).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum FreeAtoms {
    /// The fitted Hartree-Fock atoms up to Xe, Slater's rules beyond (the default).
    #[default]
    Fitted,
    /// Slater's rules for every element: the coarser atoms that IGM used before the fitted ones,
    /// to compare with results made with them.
    Slater,
}

impl FreeAtoms {
    /// From `hf` (also `fitted`) or `slater`.
    pub fn parse(text: &str) -> Result<Self> {
        match text.trim().to_ascii_lowercase().as_str() {
            "hf" | "fitted" => Ok(Self::Fitted),
            "slater" => Ok(Self::Slater),
            other => Err(DescriptorError::new(format!(
                "the free atoms are hf (the fitted Hartree-Fock atoms up to Xe, Slater's rules \
                 beyond; the default) or slater (Slater's rules for every element), not \
                 '{other}'"
            ))),
        }
    }

    /// The word of the setting.
    pub fn word(self) -> &'static str {
        match self {
            Self::Fitted => "hf",
            Self::Slater => "slater",
        }
    }

    /// The free atom of the element `z`.
    pub fn atom(self, z: u8) -> Result<FreeAtom> {
        match self {
            Self::Fitted => FreeAtom::new(z),
            Self::Slater => FreeAtom::slater(z),
        }
    }
}

/// The model at one point.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct IgmPoint {
    /// The density (e/Bohr^3).
    pub rho: f64,
    /// Its gradient.
    pub grad: [f64; 3],
    /// `dg`.
    pub dg: f64,
    /// `dg_inter`.
    pub dg_inter: f64,
}

/// The fields of the model on a grid.
#[derive(Debug, Clone, PartialEq)]
pub struct IgmGrid {
    /// The grid (Bohr).
    pub grid: Grid,
    /// `dg_inter` (a.u.).
    pub dg_inter: Vec<f64>,
    /// `dg_intra` (a.u.).
    pub dg_intra: Vec<f64>,
    /// `sign(lambda_2) rho` (a.u.).
    pub sign_l2_rho: Vec<f64>,
    /// The density (a.u.).
    pub rho: Vec<f64>,
}

/// IGM (promolecular) or IGMH (a wavefunction) for atoms in fragments.
#[derive(Debug, Clone)]
pub struct Model<'a> {
    atoms: Vec<FreeAtom>,
    coords: Vec<[f64; 3]>,
    fragment_of: Vec<usize>,
    fragments: usize,
    wavefunction: Option<(&'a BasisSet, &'a DensityTerms)>,
    free_atoms: FreeAtoms,
    excluded_pairs: Vec<(usize, usize)>,
}

impl<'a> Model<'a> {
    /// The model of the atoms `z` at `coords` (Bohr), atom `i` in fragment `fragment_of[i]`;
    /// IGMH with the density of `wavefunction`, else IGM; the free atoms are the fitted ones
    /// ([`FreeAtoms::Fitted`]).
    pub fn new(
        z: &[u8],
        coords: &[[f64; 3]],
        fragment_of: &[usize],
        wavefunction: Option<(&'a BasisSet, &'a DensityTerms)>,
    ) -> Result<Self> {
        Self::with_free_atoms(z, coords, fragment_of, wavefunction, FreeAtoms::Fitted)
    }

    /// [`Model::new`] with the free atoms of `free_atoms`.
    pub fn with_free_atoms(
        z: &[u8],
        coords: &[[f64; 3]],
        fragment_of: &[usize],
        wavefunction: Option<(&'a BasisSet, &'a DensityTerms)>,
        free_atoms: FreeAtoms,
    ) -> Result<Self> {
        if z.len() != coords.len() || z.len() != fragment_of.len() || z.is_empty() {
            return Err(DescriptorError::new(format!(
                "{} elements, {} positions and {} fragment numbers",
                z.len(),
                coords.len(),
                fragment_of.len()
            )));
        }
        let atoms = z
            .iter()
            .map(|&e| free_atoms.atom(e))
            .collect::<Result<_>>()?;
        Ok(Self {
            atoms,
            coords: coords.to_vec(),
            fragment_of: fragment_of.to_vec(),
            fragments: fragment_of.iter().max().map_or(0, |m| m + 1),
            wavefunction,
            free_atoms,
            excluded_pairs: Vec::new(),
        })
    }

    /// The model with the cancellation between the two atoms of every pair of `pairs` (atoms
    /// from 0; the covalent bonds that the fragments cut) left out of `dg_inter`: the term of a
    /// pair `(i, j)`, `|abs(g_i) + abs(g_j)| - |g_i + g_j|` (the `dg` of the two atoms alone), is
    /// subtracted from `dg_inter` (not below zero), and is then counted in `dg_intra` as if the
    /// bond lay within a fragment. Fragments cut at a covalent bond would otherwise show the
    /// whole bond in `dg_inter`, its core as attraction and the shell around it, where the
    /// curvature across the bond turns positive, as repulsion. The cancellation of these atoms
    /// with all the others stays (hydrogen bonds, steric contacts). Without pairs (the default)
    /// the model is unchanged.
    pub fn without_pairs(mut self, pairs: &[(usize, usize)]) -> Result<Self> {
        let n = self.atoms.len();
        if let Some(&(i, j)) = pairs.iter().find(|&&(i, j)| i >= n || j >= n || i == j) {
            return Err(DescriptorError::new(format!(
                "the pair of atoms ({i}, {j}) of {n} atoms"
            )));
        }
        self.excluded_pairs = pairs.to_vec();
        Ok(self)
    }

    /// The free atoms of the model.
    pub fn free_atom_kind(&self) -> FreeAtoms {
        self.free_atoms
    }

    /// Whether the density is that of a wavefunction (IGMH).
    pub fn is_hirshfeld(&self) -> bool {
        self.wavefunction.is_some()
    }

    /// The free-atom densities and their gradients at `r`.
    fn free_atoms(&self, r: [f64; 3], out: &mut [(f64, [f64; 3])]) {
        for (k, (atom, c)) in self.atoms.iter().zip(&self.coords).enumerate() {
            let d = [r[0] - c[0], r[1] - c[1], r[2] - c[2]];
            let dist = (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt();
            if dist > atom.reach {
                out[k] = (0.0, [0.0; 3]);
                continue;
            }
            let (f, d1, _) = atom.density(dist);
            let g = if dist > 1e-12 {
                [d1 * d[0] / dist, d1 * d[1] / dist, d1 * d[2] / dist]
            } else {
                [0.0; 3]
            };
            out[k] = (f, g);
        }
    }

    /// The atomic gradients `g_i` and the density with its gradient at `r` (`val`, `grad`
    /// scratch of the size of the basis, `free` of the number of atoms).
    fn gradients(
        &self,
        r: [f64; 3],
        free: &mut [(f64, [f64; 3])],
        val: &mut [f64],
        grad: &mut [[f64; 3]],
        out: &mut [[f64; 3]],
    ) -> (f64, [f64; 3]) {
        self.free_atoms(r, free);
        match self.wavefunction {
            None => {
                let mut rho = 0.0;
                let mut g = [0.0; 3];
                for (k, (f, gi)) in free.iter().enumerate() {
                    rho += f;
                    for a in 0..3 {
                        g[a] += gi[a];
                    }
                    out[k] = *gi;
                }
                (rho, g)
            }
            Some((basis, density)) => {
                let (rho, g) = density.at(basis, r, val, grad);
                hirshfeld_gradients(free, rho, g, out);
                (rho, g)
            }
        }
    }

    /// The model at `r` (Bohr).
    pub fn at(&self, r: [f64; 3]) -> IgmPoint {
        let n_ao = self.wavefunction.map_or(0, |(b, _)| b.len());
        let mut free = vec![(0.0, [0.0; 3]); self.atoms.len()];
        let mut val = vec![0.0; n_ao];
        let mut grad = vec![[0.0; 3]; n_ao];
        let mut gi = vec![[0.0; 3]; self.atoms.len()];
        let mut frag = vec![[0.0; 3]; self.fragments];
        self.point(r, &mut free, &mut val, &mut grad, &mut gi, &mut frag)
    }

    fn point(
        &self,
        r: [f64; 3],
        free: &mut [(f64, [f64; 3])],
        val: &mut [f64],
        grad: &mut [[f64; 3]],
        gi: &mut [[f64; 3]],
        frag: &mut [[f64; 3]],
    ) -> IgmPoint {
        let (rho, g) = self.gradients(r, free, val, grad, gi);
        let mut atoms_abs = [0.0; 3];
        frag.iter_mut().for_each(|f| *f = [0.0; 3]);
        for (k, v) in gi.iter().enumerate() {
            let f = &mut frag[self.fragment_of[k]];
            for a in 0..3 {
                atoms_abs[a] += v[a].abs();
                f[a] += v[a];
            }
        }
        let mut frag_abs = [0.0; 3];
        for f in frag.iter() {
            for a in 0..3 {
                frag_abs[a] += f[a].abs();
            }
        }
        let len = |v: [f64; 3]| (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
        let g_norm = len(g);
        // The terms of the pairs left out (none by default: `dg_inter` as it was).
        let mut pairs = 0.0;
        for &(i, j) in &self.excluded_pairs {
            let (a, b) = (gi[i], gi[j]);
            let abs_sum = [
                a[0].abs() + b[0].abs(),
                a[1].abs() + b[1].abs(),
                a[2].abs() + b[2].abs(),
            ];
            pairs += len(abs_sum) - len([a[0] + b[0], a[1] + b[1], a[2] + b[2]]);
        }
        IgmPoint {
            rho,
            grad: g,
            dg: (len(atoms_abs) - g_norm).max(0.0),
            dg_inter: (len(frag_abs) - g_norm - pairs).max(0.0),
        }
    }

    /// The model on the layers `layers` of `grid`.
    pub fn layers(&self, grid: &Grid, layers: Range<usize>) -> Vec<IgmPoint> {
        let n_ao = self.wavefunction.map_or(0, |(b, _)| b.len());
        let mut free = vec![(0.0, [0.0; 3]); self.atoms.len()];
        let mut val = vec![0.0; n_ao];
        let mut grad = vec![[0.0; 3]; n_ao];
        let mut gi = vec![[0.0; 3]; self.atoms.len()];
        let mut frag = vec![[0.0; 3]; self.fragments];
        let mut out = Vec::with_capacity(layers.len() * grid.layer_len());
        for k in layers {
            for j in 0..grid.dims[1] {
                for i in 0..grid.dims[0] {
                    out.push(self.point(
                        grid.point(i, j, k),
                        &mut free,
                        &mut val,
                        &mut grad,
                        &mut gi,
                        &mut frag,
                    ));
                }
            }
        }
        out
    }

    /// The fields on the whole grid (one thread; mopt-rs splits the layers over threads and
    /// calls [`assemble`]).
    pub fn grid(&self, grid: &Grid) -> Result<IgmGrid> {
        assemble(grid.clone(), &self.layers(grid, 0..grid.dims[2]))
    }
}

/// Where the regions of the bonds a set of fragments cuts are hidden: points where the density
/// is above a cutoff in a bonding region (`sign(lambda_2) rho < -cutoff`, a covalent bond
/// between two fragments, whose `dg_inter` would otherwise show it) get `dg_inter = dg_intra =
/// 0`. Regions with `lambda_2 > 0` (steric clashes, ring centres, crowded contacts) are never
/// hidden, whatever their density. With the cutoff the callers also leave the pairs of the cut
/// bonds out of the model ([`Model::without_pairs`]), which removes the shell around the bond
/// that the cutoff does not reach. A density cutoff on the attractive side is the usual way of
/// leaving covalent bonds out of the plots of NCI (E. R. Johnson, S. Keinan, P. Mori-Sánchez,
/// J. Contreras-García, A. J. Cohen, W. Yang, J. Am. Chem. Soc. 2010, 132, 6498) and IGM
/// analyses; only the idea is taken.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum DensityCutoff {
    /// [`DEFAULT_DENSITY_CUTOFF`] when the fragments cut a covalent bond, none otherwise.
    Auto,
    /// No cutoff.
    Off,
    /// This cutoff (a.u.).
    At(f64),
}

/// The cutoff of [`DensityCutoff::Auto`] (a.u.).
pub const DEFAULT_DENSITY_CUTOFF: f64 = 0.1;

impl DensityCutoff {
    /// `auto`, `off` (or `none`) or a positive number (a.u.).
    pub fn parse(text: &str) -> Result<Self> {
        let t = text.trim().to_ascii_lowercase();
        match t.as_str() {
            "" | "auto" => Ok(Self::Auto),
            "off" | "none" => Ok(Self::Off),
            _ => t
                .parse::<f64>()
                .ok()
                .filter(|v| *v > 0.0 && v.is_finite())
                .map(Self::At)
                .ok_or_else(|| {
                    DescriptorError::new(format!(
                        "the density cutoff '{text}' (auto, off or a positive number in a.u.)"
                    ))
                }),
        }
    }

    /// The cutoff for fragments that cut `cut_bonds` covalent bonds (`None`: none).
    pub fn value(self, cut_bonds: usize) -> Option<f64> {
        match self {
            Self::Auto => (cut_bonds > 0).then_some(DEFAULT_DENSITY_CUTOFF),
            Self::Off => None,
            Self::At(v) => Some(v),
        }
    }
}

/// Hide the bonding regions denser than `cutoff` (see [`DensityCutoff`]): `dg_inter` and
/// `dg_intra` set to zero where `sign(lambda_2) rho < -cutoff`; the number of points hidden.
pub fn hide_bonding_regions(g: &mut IgmGrid, cutoff: f64) -> usize {
    let mut hidden = 0;
    for (k, s) in g.sign_l2_rho.iter().enumerate() {
        if *s < -cutoff {
            g.dg_inter[k] = 0.0;
            g.dg_intra[k] = 0.0;
            hidden += 1;
        }
    }
    hidden
}

/// The fragment of every atom: the connected parts of the graph of `n` atoms where `bonded(i, j)`
/// (numbered in the order of their first atoms).
pub fn components(n: usize, bonded: impl Fn(usize, usize) -> bool) -> Vec<usize> {
    let mut part = vec![usize::MAX; n];
    let mut count = 0;
    for start in 0..n {
        if part[start] != usize::MAX {
            continue;
        }
        part[start] = count;
        let mut stack = vec![start];
        while let Some(i) = stack.pop() {
            for (j, p) in part.iter_mut().enumerate() {
                if *p == usize::MAX && bonded(i, j) {
                    *p = count;
                    stack.push(j);
                }
            }
        }
        count += 1;
    }
    part
}

/// The fragment of every atom from lists of atoms (`lists[f]` the atoms of fragment `f`); the
/// atoms of no list form one more fragment. An atom in two lists, or beyond `n`, is an error.
pub fn fragments_of_lists(n: usize, lists: &[Vec<usize>]) -> Result<Vec<usize>> {
    let mut out = vec![usize::MAX; n];
    for (f, list) in lists.iter().enumerate() {
        for &a in list {
            let slot = out
                .get_mut(a)
                .ok_or_else(|| DescriptorError::new(format!("no atom {} of {n}", a + 1)))?;
            if *slot != usize::MAX {
                return Err(DescriptorError::new(format!(
                    "atom {} is in two fragments",
                    a + 1
                )));
            }
            *slot = f;
        }
    }
    let rest = lists.len();
    for v in &mut out {
        if *v == usize::MAX {
            *v = rest;
        }
    }
    Ok(out)
}

/// The gradients of the Hirshfeld atomic densities (module documentation) from the free atoms
/// `free` (density, gradient) and the density `rho` with its gradient `g`.
pub fn hirshfeld_gradients(free: &[(f64, [f64; 3])], rho: f64, g: [f64; 3], out: &mut [[f64; 3]]) {
    let total: f64 = free.iter().map(|f| f.0).sum();
    if total < 1e-300 {
        out.iter_mut().for_each(|v| *v = [0.0; 3]);
        return;
    }
    let mut total_grad = [0.0; 3];
    for f in free {
        for (t, g) in total_grad.iter_mut().zip(f.1) {
            *t += g;
        }
    }
    for (k, (f, fg)) in free.iter().enumerate() {
        let w = f / total;
        for a in 0..3 {
            let dw = (fg[a] - w * total_grad[a]) / total;
            out[k][a] = w * g[a] + rho * dw;
        }
    }
}

/// The fields of `points` (every point of `grid` in index order): `dg_intra`, and
/// `sign(lambda_2) rho` from central differences of the gradients.
pub fn assemble(grid: Grid, points: &[IgmPoint]) -> Result<IgmGrid> {
    if points.len() != grid.len() {
        return Err(DescriptorError::new(format!(
            "{} points for a grid of {}",
            points.len(),
            grid.len()
        )));
    }
    let [nx, ny, nz] = grid.dims;
    let h = grid.spacing;
    let mut sign_l2_rho = Vec::with_capacity(points.len());
    let step = |i: usize, n: usize| -> (usize, usize, f64) {
        if n < 2 {
            (i, i, 0.0)
        } else if i == 0 {
            (1, 0, h)
        } else if i + 1 == n {
            (i, i - 1, h)
        } else {
            (i + 1, i - 1, 2.0 * h)
        }
    };
    for k in 0..nz {
        for j in 0..ny {
            for i in 0..nx {
                let p = &points[grid.index(i, j, k)];
                // Rows: derivative along x, y, z of the gradient.
                let (xp, xm, dx) = step(i, nx);
                let (yp, ym, dy) = step(j, ny);
                let (zp, zm, dz) = step(k, nz);
                let diff = |a: &IgmPoint, b: &IgmPoint, d: f64| -> [f64; 3] {
                    if d == 0.0 {
                        [0.0; 3]
                    } else {
                        core::array::from_fn(|c| (a.grad[c] - b.grad[c]) / d)
                    }
                };
                let rows = [
                    diff(
                        &points[grid.index(xp, j, k)],
                        &points[grid.index(xm, j, k)],
                        dx,
                    ),
                    diff(
                        &points[grid.index(i, yp, k)],
                        &points[grid.index(i, ym, k)],
                        dy,
                    ),
                    diff(
                        &points[grid.index(i, j, zp)],
                        &points[grid.index(i, j, zm)],
                        dz,
                    ),
                ];
                let hess: [[f64; 3]; 3] = core::array::from_fn(|a| {
                    core::array::from_fn(|b| 0.5 * (rows[a][b] + rows[b][a]))
                });
                let l2 = symmetric3_eigenvalues(hess)[1];
                sign_l2_rho.push(if l2 < 0.0 { -p.rho } else { p.rho });
            }
        }
    }
    Ok(IgmGrid {
        grid,
        dg_inter: points.iter().map(|p| p.dg_inter).collect(),
        dg_intra: points
            .iter()
            .map(|p| (p.dg - p.dg_inter).max(0.0))
            .collect(),
        sign_l2_rho,
        rho: points.iter().map(|p| p.rho).collect(),
    })
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;
    use crate::gaussian::Shell;

    /// Water dimer (Bohr): a donor in the plane of symmetry y = 0.
    fn water_dimer() -> (Vec<u8>, Vec<[f64; 3]>) {
        let a = 1.889_726_124_565;
        let c = [
            [-1.551, 0.0, -0.114],
            [-1.934, 0.0, 0.762],
            [-0.599, 0.0, 0.040],
            [1.351, 0.0, 0.085],
            [1.680, -0.762, -0.373],
            [1.680, 0.762, -0.373],
        ];
        (
            vec![8, 1, 1, 8, 1, 1],
            c.iter().map(|p| p.map(|x| x * a)).collect(),
        )
    }

    // BEGIN fit_free_atom_densities.py: PROFILE
    /// `(r, rho, d rho / dr)` of the profiles of PySCF (Bohr, e/Bohr^3, e/Bohr^4) at
    /// 6 radii spread evenly in `ln rho` over the valence region down to `rho = 0.001`.
    const PROFILE: [[(f64, f64, f64); 6]; 54] = [
        [
            (9.9326500796e-01, 4.3687065066e-02, -8.7582344614e-02),
            (1.3617813092e+00, 2.0877877103e-02, -4.1668832256e-02),
            (1.7528354810e+00, 9.5710220234e-03, -1.9135495994e-02),
            (2.1181977169e+00, 4.6002901065e-03, -9.2358809571e-03),
            (2.5064306151e+00, 2.1138883287e-03, -4.2205009523e-03),
            (2.8736948812e+00, 1.0167410180e-03, -2.0254290361e-03),
        ],
        [
            (6.7304853229e-01, 2.9669791483e-01, -1.0204099618e+00),
            (1.0143814174e+00, 9.4546179854e-02, -3.0787067011e-01),
            (1.3617813092e+00, 3.1199162956e-02, -9.8098287092e-02),
            (1.7344951157e+00, 9.8381010883e-03, -2.9955021207e-02),
            (2.0960344732e+00, 3.3191422298e-03, -9.8851046082e-03),
            (2.4802051915e+00, 1.0605821717e-03, -3.1430443654e-03),
        ],
        [
            (3.0932653409e+00, 2.2784066585e-03, -1.4755179367e-03),
            (3.3296125250e+00, 1.9405218077e-03, -1.3756273948e-03),
            (3.5465177942e+00, 1.6552028611e-03, -1.2516304514e-03),
            (3.7775532047e+00, 1.3828824971e-03, -1.1044502463e-03),
            (3.9398790314e+00, 1.2121482875e-03, -9.9933175806e-04),
            (4.1526302170e+00, 1.0138688824e-03, -8.6583371807e-04),
        ],
        [
            (2.0524012584e+00, 1.4974378287e-02, -1.4712080163e-02),
            (2.5329333436e+00, 8.8362814347e-03, -1.0516456665e-02),
            (2.9658206022e+00, 5.1531290802e-03, -6.6568006010e-03),
            (3.3648194907e+00, 3.0416643766e-03, -4.0948443517e-03),
            (3.7775532047e+00, 1.7313770520e-03, -2.3927674685e-03),
            (4.1526302170e+00, 1.0261398220e-03, -1.4433807767e-03),
        ],
        [
            (1.5288194100e+00, 5.0409315148e-02, -6.5729193989e-02),
            (2.0524012584e+00, 2.3294779791e-02, -3.7198560184e-02),
            (2.5064306151e+00, 1.1003255060e-02, -1.8603089899e-02),
            (2.9658206022e+00, 5.0202091695e-03, -8.6351635319e-03),
            (3.4003987311e+00, 2.3702434474e-03, -4.1075439079e-03),
            (3.8578624472e+00, 1.0706916306e-03, -1.8625061368e-03),
        ],
        [
            (1.2129937139e+00, 1.2919188669e-01, -2.1350336574e-01),
            (1.7344951157e+00, 4.8824076832e-02, -9.8003997660e-02),
            (2.1861034968e+00, 1.9279240665e-02, -4.0184787662e-02),
            (2.6697102770e+00, 7.0295464672e-03, -1.4657980834e-02),
            (3.1259731969e+00, 2.7156064538e-03, -5.6564871143e-03),
            (3.5840182929e+00, 1.0497822328e-03, -2.1656280864e-03),
        ],
        [
            (1.0037676856e+00, 2.7747090263e-01, -5.5796944461e-01),
            (1.4969939289e+00, 9.0998355109e-02, -2.1980511745e-01),
            (1.9472508409e+00, 3.0196801215e-02, -7.4222321806e-02),
            (2.4031638858e+00, 9.8686474001e-03, -2.4163578194e-02),
            (2.8736948812e+00, 3.1378158326e-03, -7.5762194342e-03),
            (3.3296125250e+00, 1.0567171209e-03, -2.4955073266e-03),
        ],
        [
            (1.0804625824e+00, 2.9382193867e-01, -7.8294889606e-01),
            (1.4969939289e+00, 9.2998496453e-02, -2.5977901821e-01),
            (1.9067148597e+00, 2.9814403481e-02, -8.2161979242e-02),
            (2.3041518193e+00, 1.0108580718e-02, -2.7073750229e-02),
            (2.7552966021e+00, 3.0940761558e-03, -7.9733982732e-03),
            (3.1924301137e+00, 1.0160339485e-03, -2.5619936041e-03),
        ],
        [
            (1.1151003566e+00, 2.9648952190e-01, -9.3281507890e-01),
            (1.4813304991e+00, 9.3641405811e-02, -2.9156196505e-01),
            (1.8474875817e+00, 3.0382495490e-02, -9.2249618542e-02),
            (2.2325791667e+00, 9.6363853825e-03, -2.8135040394e-02),
            (2.6141348352e+00, 3.2340502003e-03, -9.0964806024e-03),
            (3.0288727402e+00, 1.0218518962e-03, -2.8055985254e-03),
        ],
        [
            (1.1268913082e+00, 2.9535066197e-01, -1.0432380758e+00),
            (1.4504935960e+00, 9.5677539995e-02, -3.2686209740e-01),
            (1.7901000494e+00, 3.0576403646e-02, -1.0118281084e-01),
            (2.1405953123e+00, 9.8005198863e-03, -3.1102629721e-02),
            (2.5064306151e+00, 3.1527948445e-03, -9.5856020876e-03),
            (2.8736948812e+00, 1.0431689632e-03, -3.1217385254e-03),
        ],
        [
            (3.1924301137e+00, 2.0880016494e-03, -1.3138229743e-03),
            (3.4363541825e+00, 1.7871725015e-03, -1.1627084001e-03),
            (3.6219153179e+00, 1.5801373785e-03, -1.0699149024e-03),
            (3.8578624472e+00, 1.3411019570e-03, -9.5651801503e-04),
            (4.0661847847e+00, 1.1521809459e-03, -8.5743593573e-04),
            (4.2409134439e+00, 1.0095102647e-03, -7.7597975882e-04),
        ],
        [
            (2.4542541711e+00, 9.3551919939e-03, -7.6453981871e-03),
            (2.9658206022e+00, 5.9529193974e-03, -5.6881730755e-03),
            (3.4003987311e+00, 3.8432950135e-03, -4.0431256198e-03),
            (3.8174966471e+00, 2.4436206448e-03, -2.7266777640e-03),
            (4.1965396835e+00, 1.5872081596e-03, -1.8398899218e-03),
            (4.5649489986e+00, 1.0289443079e-03, -1.2271107414e-03),
        ],
        [
            (2.1405953123e+00, 2.0720135624e-02, -1.9373055836e-02),
            (2.6979395071e+00, 1.1497138564e-02, -1.3334965445e-02),
            (3.1924301137e+00, 6.3012121724e-03, -7.9403607292e-03),
            (3.6602130620e+00, 3.4531278700e-03, -4.5092023577e-03),
            (4.1091801865e+00, 1.9117836836e-03, -2.5327947488e-03),
            (4.5649489986e+00, 1.0437437939e-03, -1.3872937449e-03),
        ],
        [
            (1.8867644151e+00, 4.1272045796e-02, -4.3814064019e-02),
            (2.4802051915e+00, 1.9694959924e-02, -2.7307621780e-02),
            (2.9971808712e+00, 9.2960948780e-03, -1.3954814948e-02),
            (3.4726898230e+00, 4.5012535768e-03, -6.9422059703e-03),
            (3.9398790314e+00, 2.1819424943e-03, -3.3931008384e-03),
            (4.4231503956e+00, 1.0279071032e-03, -1.6027772486e-03),
        ],
        [
            (1.6806174088e+00, 7.4716633721e-02, -8.9782655115e-02),
            (2.2800428904e+00, 3.1316390858e-02, -5.0960579271e-02),
            (2.7844308128e+00, 1.3276997123e-02, -2.3289906136e-02),
            (3.2602998776e+00, 5.6988562717e-03, -1.0215006786e-02),
            (3.7380277008e+00, 2.4126260103e-03, -4.3538324614e-03),
            (4.1965396835e+00, 1.0526644414e-03, -1.9081223545e-03),
        ],
        [
            (1.4969939289e+00, 1.2596778244e-01, -1.6822153157e-01),
            (2.0741031292e+00, 4.8950970429e-02, -8.9934742677e-02),
            (2.5867824748e+00, 1.8334513539e-02, -3.6070841335e-02),
            (3.0608997157e+00, 7.1688761279e-03, -1.4213807983e-02),
            (3.5465177942e+00, 2.7488000209e-03, -5.4007197569e-03),
            (4.0236392548e+00, 1.0796334938e-03, -2.1095737092e-03),
        ],
        [
            (1.3617813092e+00, 1.9677236588e-01, -2.9291620254e-01),
            (1.9268762581e+00, 6.9424643550e-02, -1.4317961262e-01),
            (2.4031638858e+00, 2.5090321312e-02, -5.4806287092e-02),
            (2.9040810226e+00, 8.3729333370e-03, -1.8283120839e-02),
            (3.3648194907e+00, 3.0829587806e-03, -6.6446779544e-03),
            (3.8578624472e+00, 1.0693641924e-03, -2.2898242149e-03),
        ],
        [
            (1.2387814662e+00, 2.9891389281e-01, -4.8357763455e-01),
            (1.7901000494e+00, 9.7125109228e-02, -2.2193973957e-01),
            (2.2800428904e+00, 3.0501228261e-02, -7.3494629145e-02),
            (2.7552966021e+00, 9.7165778698e-03, -2.3239987377e-02),
            (3.2261865273e+00, 3.1788727917e-03, -7.4964474263e-03),
            (3.6989157623e+00, 1.0461835026e-03, -2.4520793842e-03),
        ],
        [
            (1.3056749478e+00, 2.9234816510e-01, -6.6755028112e-01),
            (1.7528354810e+00, 9.2476836747e-02, -2.5472213327e-01),
            (2.1632297376e+00, 2.9359403433e-02, -8.1962317206e-02),
            (2.5867824748e+00, 9.4261157658e-03, -2.3662047418e-02),
            (3.0932653409e+00, 3.1894460631e-03, -5.4378643526e-03),
            (4.3310735363e+00, 1.0091489952e-03, -5.8711975726e-04),
        ],
        [
            (1.3056749478e+00, 2.9220644949e-01, -8.2705018028e-01),
            (1.6806174088e+00, 9.3491372060e-02, -2.9361100103e-01),
            (2.0524012584e+00, 3.0170374010e-02, -8.5598506871e-02),
            (2.5597163091e+00, 9.6255263795e-03, -1.5364455917e-02),
            (3.7775532047e+00, 3.2015790487e-03, -2.3969619330e-03),
            (5.1248923654e+00, 1.0256423121e-03, -9.5230584239e-04),
        ],
        [
            (1.3056749478e+00, 2.9793847376e-01, -9.3109075404e-01),
            (1.6630326796e+00, 9.4159681989e-02, -3.0227410921e-01),
            (2.0309264599e+00, 3.1588092378e-02, -8.2901319879e-02),
            (2.6417764165e+00, 9.9464571798e-03, -1.2582759355e-02),
            (3.8578624472e+00, 3.1428031667e-03, -2.8565554557e-03),
            (5.0182073218e+00, 1.0239909673e-03, -1.0418685806e-03),
        ],
        [
            (1.3194810146e+00, 2.8670005017e-01, -9.6406414226e-01),
            (1.6630326796e+00, 9.0797697677e-02, -2.9248722565e-01),
            (2.0524012584e+00, 2.9927223206e-02, -7.1858154445e-02),
            (2.7264672300e+00, 9.6181434274e-03, -1.1317636787e-02),
            (3.8174966471e+00, 3.1856629121e-03, -3.1723557345e-03),
            (4.9137431440e+00, 1.0245431864e-03, -1.0977743388e-03),
        ],
        [
            (1.3056749478e+00, 2.9913713878e-01, -1.0578819433e+00),
            (1.6284132766e+00, 9.8102068712e-02, -3.2117255594e-01),
            (2.0309264599e+00, 3.1305128598e-02, -7.3475303446e-02),
            (2.7264672300e+00, 9.8307209829e-03, -1.1885753565e-02),
            (3.7775532047e+00, 3.1731953460e-03, -3.3497484525e-03),
            (4.8114536003e+00, 1.0367356834e-03, -1.1510595088e-03),
        ],
        [
            (1.3334330654e+00, 2.8770349720e-01, -1.0090460325e+00),
            (1.6806174088e+00, 9.0284828905e-02, -2.8053304617e-01),
            (2.0741031292e+00, 3.0433027777e-02, -7.3476938523e-02),
            (2.6417764165e+00, 9.7459528206e-03, -1.6326227031e-02),
            (3.4363541825e+00, 3.1413808095e-03, -3.9888393364e-03),
            (4.3768698433e+00, 1.0005897776e-03, -1.1845824578e-03),
        ],
        [
            (1.3056749478e+00, 2.8781516067e-01, -1.0949806429e+00),
            (1.6284132766e+00, 9.1017381543e-02, -2.9502969287e-01),
            (2.0309264599e+00, 3.0395695892e-02, -6.7437074387e-02),
            (2.7264672300e+00, 9.7737798149e-03, -1.2400697411e-02),
            (3.6989157623e+00, 3.1287534464e-03, -3.5751554947e-03),
            (4.6619979549e+00, 1.0260556258e-03, -1.2095169442e-03),
        ],
        [
            (1.2920133374e+00, 2.9366982645e-01, -1.1455722900e+00),
            (1.6113747726e+00, 9.3107023243e-02, -2.9948634308e-01),
            (2.0309264599e+00, 3.0523892298e-02, -6.5290468883e-02),
            (2.7264672300e+00, 9.9218384940e-03, -1.2996487505e-02),
            (3.6219153179e+00, 3.2969400365e-03, -3.9593818792e-03),
            (4.5649489986e+00, 1.0505277599e-03, -1.2946781186e-03),
        ],
        [
            (1.2784946718e+00, 2.9997231848e-01, -1.1949749547e+00),
            (1.5945145468e+00, 9.5380127281e-02, -3.0596112531e-01),
            (2.0309264599e+00, 3.0372353410e-02, -6.3627721178e-02),
            (2.7264672300e+00, 9.8524349662e-03, -1.3309125410e-02),
            (3.6219153179e+00, 3.1433937611e-03, -3.9147265865e-03),
            (4.5171847713e+00, 1.0198752256e-03, -1.3013959287e-03),
        ],
        [
            (1.2784946718e+00, 2.9023575963e-01, -1.1697787069e+00),
            (1.5945145468e+00, 9.2532814883e-02, -2.9300138808e-01),
            (2.0096763577e+00, 3.1331334739e-02, -6.6110533131e-02),
            (2.6979395071e+00, 1.0052012950e-02, -1.4031617341e-02),
            (3.5465177942e+00, 3.2881371381e-03, -4.2132680337e-03),
            (4.4231503956e+00, 1.0594728443e-03, -1.3877712006e-03),
        ],
        [
            (1.2920133374e+00, 2.8847946920e-01, -1.1396004007e+00),
            (1.6113747726e+00, 9.1518185326e-02, -2.9583684966e-01),
            (2.0096763577e+00, 2.9451898302e-02, -7.3568814996e-02),
            (2.5329333436e+00, 9.7105181103e-03, -1.7542235479e-02),
            (3.2261865273e+00, 3.2399405594e-03, -4.6002402358e-03),
            (4.1091801865e+00, 1.0235083405e-03, -1.2660793944e-03),
        ],
        [
            (1.2651174556e+00, 2.8598856552e-01, -1.1766561997e+00),
            (1.5778307339e+00, 9.1781434200e-02, -2.8946785790e-01),
            (2.0096763577e+00, 3.0246650011e-02, -6.2453609240e-02),
            (2.6979395071e+00, 9.5657292633e-03, -1.3914469424e-02),
            (3.5094096727e+00, 3.1275206991e-03, -4.2103893488e-03),
            (4.3310735363e+00, 1.0242742420e-03, -1.4079320226e-03),
        ],
        [
            (1.2258197793e+00, 2.9637306246e-01, -1.2767429112e+00),
            (1.5288194100e+00, 9.7066527564e-02, -2.9257302092e-01),
            (2.0524012584e+00, 3.0862073778e-02, -5.1272980728e-02),
            (2.8436266777e+00, 9.8440675928e-03, -1.3464176553e-02),
            (3.6602130620e+00, 3.2241247247e-03, -4.3963403481e-03),
            (4.5171847713e+00, 1.0083405586e-03, -1.3611607776e-03),
        ],
        [
            (1.2003018509e+00, 2.9288132607e-01, -1.2614344205e+00),
            (1.5449849825e+00, 9.4045720106e-02, -2.2296074678e-01),
            (2.2092191207e+00, 3.0651120505e-02, -4.3933673531e-02),
            (2.9971808712e+00, 9.7137305937e-03, -1.4502786355e-02),
            (3.7380277008e+00, 3.1789623137e-03, -4.8281267076e-03),
            (4.4699203134e+00, 1.0381291690e-03, -1.5963730202e-03),
        ],
        [
            (1.1753151299e+00, 2.9816990203e-01, -1.2158757762e+00),
            (1.5945145468e+00, 9.7563141929e-02, -1.6916583165e-01),
            (2.3285156735e+00, 3.1661931646e-02, -4.9648920668e-02),
            (3.0288727402e+00, 1.0069930332e-02, -1.6919037232e-02),
            (3.6989157623e+00, 3.2153746342e-03, -5.5510299704e-03),
            (4.3310735363e+00, 1.0679013397e-03, -1.8741868091e-03),
        ],
        [
            (1.1753151299e+00, 2.8903528305e-01, -9.9120640129e-01),
            (1.7344951157e+00, 9.4446829522e-02, -1.4443544495e-01),
            (2.4031638858e+00, 3.1343258400e-02, -5.5349546098e-02),
            (3.0288727402e+00, 1.0098027823e-02, -1.8541680326e-02),
            (3.6219153179e+00, 3.3701898172e-03, -6.2795108030e-03),
            (4.2409134439e+00, 1.0618067207e-03, -1.9734763874e-03),
        ],
        [
            (1.1877427861e+00, 2.9242472293e-01, -7.5313336835e-01),
            (1.8281568473e+00, 9.6278562280e-02, -1.6438807430e-01),
            (2.4285746829e+00, 3.1566454126e-02, -6.1696828000e-02),
            (2.9971808712e+00, 1.0223738356e-02, -2.0451623117e-02),
            (3.5465177942e+00, 3.3844374024e-03, -6.8429708890e-03),
            (4.1091801865e+00, 1.0882298261e-03, -2.1767798813e-03),
        ],
        [
            (1.2387814662e+00, 2.9800148604e-01, -5.3204253038e-01),
            (1.8867644151e+00, 9.7411687713e-02, -1.8973840884e-01),
            (2.4285746829e+00, 3.1765920568e-02, -6.7907230825e-02),
            (2.9658206022e+00, 9.9665798912e-03, -2.1647883503e-02),
            (3.4726898230e+00, 3.2970664688e-03, -7.2152004381e-03),
            (3.9815388897e+00, 1.0892243392e-03, -2.3463928476e-03),
        ],
        [
            (1.3194810146e+00, 2.9748912639e-01, -5.1364160436e-01),
            (1.8670227172e+00, 9.7037194010e-02, -2.2425120676e-01),
            (2.3531371485e+00, 3.0309066976e-02, -7.3571582365e-02),
            (2.8138730855e+00, 1.0053532639e-02, -2.3403182695e-02),
            (3.3648194907e+00, 3.1591699737e-03, -5.6195022165e-03),
            (4.3768698433e+00, 1.0306533412e-03, -6.8298919406e-04),
        ],
        [
            (1.3617813092e+00, 2.9846196544e-01, -6.1940069146e-01),
            (1.8281568473e+00, 9.7157712250e-02, -2.5555296328e-01),
            (2.2561862193e+00, 3.1350403213e-02, -8.0493215632e-02),
            (2.7844308128e+00, 9.6298938818e-03, -1.7233595795e-02),
            (3.8578624472e+00, 3.1263428622e-03, -2.2148212427e-03),
            (5.3451149129e+00, 1.0092987226e-03, -8.4464132166e-04),
        ],
        [
            (1.3907322251e+00, 2.9927422198e-01, -6.9655177346e-01),
            (1.8281568473e+00, 9.6719215874e-02, -2.5959010985e-01),
            (2.2800428904e+00, 3.0696330173e-02, -7.0865852775e-02),
            (2.9040810226e+00, 9.7937829007e-03, -1.3265722986e-02),
            (4.0236392548e+00, 3.2133117891e-03, -2.8748629190e-03),
            (5.2338454896e+00, 1.0289243307e-03, -1.0144499377e-03),
        ],
        [
            (1.4202986258e+00, 2.9546441016e-01, -7.5397492412e-01),
            (1.8474875817e+00, 9.3696952195e-02, -2.5073659464e-01),
            (2.3041518193e+00, 3.0609232875e-02, -6.6074755019e-02),
            (2.9658206022e+00, 1.0070045312e-02, -1.2875349877e-02),
            (4.0236392548e+00, 3.2345091225e-03, -3.2752684015e-03),
            (5.1248923654e+00, 1.0373462544e-03, -1.0935911976e-03),
        ],
        [
            (1.4658309597e+00, 2.8824281685e-01, -7.5513143345e-01),
            (1.8867644151e+00, 9.4491284502e-02, -2.4377318959e-01),
            (2.3531371485e+00, 3.1218712690e-02, -6.6649739311e-02),
            (2.9658206022e+00, 1.0205508270e-02, -1.6010578537e-02),
            (3.7775532047e+00, 3.2997413449e-03, -4.1898839966e-03),
            (4.7112934212e+00, 1.0571524892e-03, -1.2654804085e-03),
        ],
        [
            (1.4813304991e+00, 2.9024299701e-01, -7.9372183586e-01),
            (1.9067148597e+00, 9.1687813650e-02, -2.3906466759e-01),
            (2.3780189683e+00, 2.9726730264e-02, -6.3633595080e-02),
            (2.9658206022e+00, 9.9684678548e-03, -1.6330531073e-02),
            (3.7380277008e+00, 3.1732697594e-03, -4.3205768876e-03),
            (4.6132182796e+00, 1.0263364244e-03, -1.2807693073e-03),
        ],
        [
            (1.4658309597e+00, 2.9855009631e-01, -8.8192263311e-01),
            (1.8474875817e+00, 9.8824653823e-02, -2.7259289499e-01),
            (2.3285156735e+00, 3.0580937890e-02, -6.3874537525e-02),
            (2.9658206022e+00, 1.0204584988e-02, -1.4769306277e-02),
            (3.8578624472e+00, 3.2940421983e-03, -3.8320138503e-03),
            (4.8623293946e+00, 1.0467464627e-03, -1.1891881304e-03),
        ],
        [
            (1.4969939289e+00, 2.9357820234e-01, -8.7557200562e-01),
            (1.8867644151e+00, 9.4877252164e-02, -2.6032345941e-01),
            (2.3285156735e+00, 3.1574678710e-02, -7.0918324575e-02),
            (2.9040810226e+00, 9.9119679252e-03, -1.7921221028e-02),
            (3.6219153179e+00, 3.1862297008e-03, -4.4313302658e-03),
            (4.4699203134e+00, 1.0606398316e-03, -1.3253071475e-03),
        ],
        [
            (1.4969939289e+00, 2.9737515700e-01, -9.1954126365e-01),
            (1.8670227172e+00, 9.8372654276e-02, -2.7800982329e-01),
            (2.3285156735e+00, 3.0233736548e-02, -6.9737163304e-02),
            (2.8736948812e+00, 9.7082048306e-03, -1.8160029585e-02),
            (3.5465177942e+00, 3.2577332779e-03, -4.6185233224e-03),
            (4.4231503956e+00, 1.0359694335e-03, -1.2907029188e-03),
        ],
        [
            (1.5128229821e+00, 2.9810487020e-01, -9.2596500304e-01),
            (1.8867644151e+00, 9.7243961965e-02, -2.7621841773e-01),
            (2.3285156735e+00, 3.0407277142e-02, -7.4773092369e-02),
            (2.8138730855e+00, 9.6760993654e-03, -2.1972822360e-02),
            (3.3296125250e+00, 3.2098769642e-03, -6.3916453764e-03),
            (3.9398790314e+00, 1.0303626144e-03, -1.8484128020e-03),
        ],
        [
            (1.4969939289e+00, 2.9688203178e-01, -9.8104603932e-01),
            (1.8474875817e+00, 9.7743234459e-02, -2.9149164645e-01),
            (2.2800428904e+00, 3.0308179098e-02, -7.4610554055e-02),
            (2.7844308128e+00, 9.7727065272e-03, -1.9759736823e-02),
            (3.4363541825e+00, 3.1970772071e-03, -4.6249275392e-03),
            (4.3310735363e+00, 1.0128074787e-03, -1.2095545004e-03),
        ],
        [
            (1.4813304991e+00, 2.9024903940e-01, -1.0089256671e+00),
            (1.8281568473e+00, 9.4028649551e-02, -2.7831062096e-01),
            (2.2561862193e+00, 3.1188953967e-02, -6.9808804715e-02),
            (2.8736948812e+00, 9.8446988944e-03, -1.5305220007e-02),
            (3.6989157623e+00, 3.1727334005e-03, -4.1003271598e-03),
            (4.5649489986e+00, 1.0386783152e-03, -1.3417331360e-03),
        ],
        [
            (1.4504935960e+00, 2.9514449698e-01, -1.0807898106e+00),
            (1.7901000494e+00, 9.5418745045e-02, -2.7861838195e-01),
            (2.2561862193e+00, 3.1189417664e-02, -6.1070328401e-02),
            (2.9971808712e+00, 9.8946039194e-03, -1.2939851914e-02),
            (3.8578624472e+00, 3.3323959429e-03, -4.1934530115e-03),
            (4.7611101325e+00, 1.0611867051e-03, -1.3498968441e-03),
        ],
        [
            (1.4353167111e+00, 2.8364232376e-01, -1.0608187642e+00),
            (1.7901000494e+00, 9.1003902708e-02, -2.3878813391e-01),
            (2.3531371485e+00, 3.0073248542e-02, -4.5719299126e-02),
            (3.1924301137e+00, 9.6083984825e-03, -1.2851061156e-02),
            (4.0236392548e+00, 3.0546523392e-03, -4.3061848127e-03),
            (4.8114536003e+00, 1.0043501438e-03, -1.4080383628e-03),
        ],
        [
            (1.4054376785e+00, 2.9076708122e-01, -1.0869759883e+00),
            (1.7901000494e+00, 9.3428750779e-02, -2.0646378819e-01),
            (2.4802051915e+00, 3.0287592557e-02, -4.2240596353e-02),
            (3.2947739388e+00, 9.5124073824e-03, -1.4101822130e-02),
            (4.0236392548e+00, 3.0862799914e-03, -4.9313764896e-03),
            (4.7112934212e+00, 1.0132409449e-03, -1.6457993576e-03),
        ],
        [
            (1.3907322251e+00, 2.8673979888e-01, -1.0268459317e+00),
            (1.8281568473e+00, 9.4505018412e-02, -1.6704409431e-01),
            (2.5867824748e+00, 3.0017376437e-02, -4.4806767782e-02),
            (3.2947739388e+00, 9.9572411411e-03, -1.6169870440e-02),
            (3.9815388897e+00, 3.1481159049e-03, -5.4078377478e-03),
            (4.6132182796e+00, 1.0587837648e-03, -1.8169988271e-03),
        ],
        [
            (1.3761806387e+00, 2.9032591961e-01, -9.5577637658e-01),
            (1.9067148597e+00, 9.5271983654e-02, -1.4516031048e-01),
            (2.6417764165e+00, 3.0376447858e-02, -4.9941709510e-02),
            (3.2947739388e+00, 9.9060788940e-03, -1.7637980109e-02),
            (3.8986550709e+00, 3.2963041385e-03, -6.0984197697e-03),
            (4.5171847713e+00, 1.0531696090e-03, -1.9204838808e-03),
        ],
        [
            (1.3761806387e+00, 2.9076683547e-01, -8.1691214593e-01),
            (2.0096763577e+00, 9.3523131996e-02, -1.4663672819e-01),
            (2.6697102770e+00, 3.0503605982e-02, -5.5085627492e-02),
            (3.2602998776e+00, 1.0082118945e-02, -1.9506973890e-02),
            (3.8578624472e+00, 3.1047026833e-03, -6.1772804062e-03),
            (4.4231503956e+00, 1.0175692702e-03, -1.9786521285e-03),
        ],
    ];
    // END fit_free_atom_densities.py: PROFILE

    /// `4 pi int r^2 rho dr` by the trapezoidal rule in `ln r` (from 1e-7 to 80 Bohr).
    fn electrons_of(atom: &FreeAtom) -> f64 {
        let (lo, hi, n) = (1e-7f64.ln(), 80f64.ln(), 40_000);
        let h = (hi - lo) / f64::from(n);
        (0..=n)
            .map(|k| {
                let r = (lo + f64::from(k) * h).exp();
                let w = if k == 0 || k == n { 0.5 } else { 1.0 };
                w * 4.0 * PI * r * r * r * atom.density(r).0 * h
            })
            .sum()
    }

    /// The fitted atoms H to Xe: `Z` electrons to 1e-8 by quadrature (the coefficients are
    /// normalized to it exactly; the quadrature is good to about 1e-10), a density that is
    /// positive and decreases with `r` (out to 30 Bohr), radial derivatives that are those of
    /// the density, and beyond Xe the atoms of Slater's rules.
    #[test]
    fn fitted_atoms_hold_their_electrons_and_decrease() {
        for z in 1..=LAST_FITTED {
            let atom = FreeAtom::new(z).unwrap();
            assert!(atom.is_fitted());
            let total = electrons_of(&atom);
            assert!((total / f64::from(z) - 1.0).abs() < 1e-8, "{z}: {total}");
            let mut before = f64::INFINITY;
            for k in 0..=3000 {
                let r = f64::from(k) * 0.01;
                let (f, d1, _) = atom.density(r);
                assert!(f > 0.0 && f < before && d1 < 0.0, "{z} at {r}: {f} {d1}");
                before = f;
            }
            for r in [0.3, 1.1, 2.7] {
                let (_, d1, d2) = atom.density(r);
                let e = 1e-6 * r;
                let fd1 = (atom.density(r + e).0 - atom.density(r - e).0) / (2.0 * e);
                let fd2 = (atom.density(r + e).1 - atom.density(r - e).1) / (2.0 * e);
                assert!((d1 - fd1).abs() < 1e-6 * d1.abs(), "{z} {r}");
                assert!((d2 - fd2).abs() < 1e-6 * d2.abs(), "{z} {r}");
            }
            assert!(atom.density(atom.reach).0 < 1e-13);
        }
        for z in [55u8, 79, 118] {
            let atom = FreeAtom::new(z).unwrap();
            assert!(!atom.is_fitted() && atom == FreeAtom::slater(z).unwrap());
        }
    }

    /// The fit against the density of PySCF (spherically averaged UHF) at six radii of every
    /// element H to Xe, spread over its valence region (beyond the outermost maximum of
    /// `r^2 rho`, from `rho = 0.3` or less down to `rho = 1e-3`): within 1.5 % in the density
    /// and 3.5 % in its radial derivative (the largest errors of the fits over these regions
    /// are 1.1 % and 3.0 %).
    #[test]
    fn fitted_atoms_follow_their_hartree_fock_densities() {
        let mut worst = (0.0f64, 0.0f64);
        assert_eq!(PROFILE.len(), usize::from(LAST_FITTED));
        for (z, points) in (1u8..).zip(PROFILE.iter()) {
            let atom = FreeAtom::new(z).unwrap();
            for &(r, rho, drho) in points {
                assert!((1e-3..=0.3).contains(&rho) && r > 0.5, "{z}: {r} {rho}");
                let (f, d1, _) = atom.density(r);
                let (e, g) = ((f / rho - 1.0).abs(), (d1 / drho - 1.0).abs());
                worst = (worst.0.max(e), worst.1.max(g));
                assert!(
                    e < 0.015 && g < 0.035,
                    "{z} at {r} Bohr: {f} {rho}, {d1} {drho}"
                );
            }
        }
        assert!(worst.0 > 1e-4 && worst.1 > 1e-4, "{worst:?}");
    }

    /// Every free atom of Slater's rules holds its electrons (radial quadrature), and the
    /// radial derivatives are those of the density.
    #[test]
    fn slater_atoms_hold_their_electrons() {
        for z in [1u8, 2, 6, 8, 17, 26, 29, 53, 79, 86, 118] {
            let atom = FreeAtom::slater(z).unwrap();
            assert!(!atom.is_fitted());
            let (n, h) = (200_000, 1e-4);
            let mut total = 0.0;
            for k in 1..n {
                let r = k as f64 * h;
                total += 4.0 * PI * r * r * atom.density(r).0 * h;
            }
            assert!((total / f64::from(z) - 1.0).abs() < 1e-3, "{z}: {total}");
            for r in [0.3, 1.1, 2.7] {
                let (_, d1, d2) = atom.density(r);
                let e = 1e-5;
                let fd1 = (atom.density(r + e).0 - atom.density(r - e).0) / (2.0 * e);
                let fd2 = (atom.density(r + e).1 - atom.density(r - e).1) / (2.0 * e);
                assert!((d1 - fd1).abs() < 1e-6 * (1.0 + d1.abs()), "{z} {r}");
                assert!((d2 - fd2).abs() < 1e-6 * (1.0 + d2.abs()), "{z} {r}");
            }
            assert!(atom.density(atom.reach).0 < 1e-13);
        }
        assert!(FreeAtom::new(0).is_err() && FreeAtom::new(119).is_err());
        assert!(FreeAtom::slater(0).is_err() && FreeAtom::slater(119).is_err());
        // Carbon by Slater's rules: 2s2p zeta = (6 - 2*0.85 - 3*0.35)/2 = 1.625.
        let c = FreeAtom::slater(6).unwrap();
        assert!((c.terms[1].2 - 2.0 * 1.625).abs() < 1e-12);
        // Iron: 3d zeta = (26 - 18 - 5*0.35)/3, 4s zeta = (26 - 10 - 14*0.85 - 0.35)/3.7.
        let fe = FreeAtom::slater(26).unwrap();
        assert!((fe.terms[3].2 - 2.0 * (26.0 - 18.0 - 1.75) / 3.0).abs() < 1e-12);
        assert!((fe.terms[4].2 - 2.0 * (26.0 - 10.0 - 11.9 - 0.35) / 3.7).abs() < 1e-12);
    }

    /// Two atoms in two fragments: `dg_inter` is the term of their pair, so without the pair it
    /// is zero everywhere while `dg` stays; the default model is unchanged.
    #[test]
    fn the_pair_of_a_cut_bond_is_left_out() {
        let z = [6u8, 8];
        let x = [[0.0, 0.0, -1.2], [0.0, 0.0, 1.2]];
        let m = Model::new(&z, &x, &[0, 1], None).unwrap();
        let w = m.clone().without_pairs(&[(0, 1)]).unwrap();
        let same = m.clone().without_pairs(&[]).unwrap();
        for p in [
            [0.0, 0.0, 0.0],
            [0.5, 0.3, 0.2],
            [1.0, -0.4, 1.0],
            [2.0, 1.0, 0.5],
        ] {
            let (a, b) = (m.at(p), w.at(p));
            assert!(a.dg_inter > 1e-4, "{p:?}: {}", a.dg_inter);
            assert!(b.dg_inter.abs() < 1e-12, "{p:?}: {}", b.dg_inter);
            assert_eq!(a.dg.to_bits(), b.dg.to_bits());
            assert_eq!(a.dg_inter.to_bits(), same.at(p).dg_inter.to_bits());
        }
        assert!(m.clone().without_pairs(&[(0, 2)]).is_err());
        assert!(m.clone().without_pairs(&[(1, 1)]).is_err());
        // The cutoff zeroes only the points of `sign(lambda_2) rho < -cutoff`.
        let grid = Grid::around(&x, 2.0, 0.3, 100_000).unwrap();
        let full = m.grid(&grid).unwrap();
        let mut cut = full.clone();
        let hidden = hide_bonding_regions(&mut cut, 0.1);
        assert!(hidden > 0);
        for k in 0..full.dg_inter.len() {
            if full.sign_l2_rho[k] < -0.1 {
                assert!(cut.dg_inter[k] == 0.0 && cut.dg_intra[k] == 0.0);
            } else {
                assert_eq!(cut.dg_inter[k].to_bits(), full.dg_inter[k].to_bits());
                assert_eq!(cut.dg_intra[k].to_bits(), full.dg_intra[k].to_bits());
            }
        }
    }

    /// The bounds of the model on a water dimer: `0 <= dg_inter <= dg`; one fragment has no
    /// interaction, one fragment per atom makes `dg_inter = dg`; the fields are symmetric under
    /// the mirror plane of the dimer.
    #[test]
    fn igm_of_a_water_dimer() {
        let (z, c) = water_dimer();
        let grid = Grid::around(&c, 3.0, 0.3, 200_000).unwrap();
        let two = Model::new(&z, &c, &[0, 0, 0, 1, 1, 1], None).unwrap();
        let fields = two.grid(&grid).unwrap();
        let points = two.layers(&grid, 0..grid.dims[2]);
        for p in &points {
            assert!(p.dg_inter >= 0.0 && p.dg_inter <= p.dg + 1e-12);
        }
        let largest = fields.dg_inter.iter().copied().fold(0.0, f64::max);
        assert!(largest > 0.01, "{largest}");
        // The largest dg_inter lies between the donor H and the acceptor O.
        let best = (0..grid.len())
            .max_by(|&a, &b| fields.dg_inter[a].total_cmp(&fields.dg_inter[b]))
            .unwrap();
        let (i, rest) = (best % grid.dims[0], best / grid.dims[0]);
        let (j, k) = (rest % grid.dims[1], rest / grid.dims[1]);
        let p = grid.point(i, j, k);
        assert!(p[0] > c[2][0] - 0.5 && p[0] < c[3][0] + 0.5, "{p:?}");
        // Between H and O the density has a saddle: sign(lambda_2) rho < 0 at the bond.
        assert!(fields.sign_l2_rho[best] < 0.0);
        let one = Model::new(&z, &c, &[0; 6], None).unwrap();
        assert!(one
            .layers(&grid, 0..grid.dims[2])
            .iter()
            .all(|p| p.dg_inter.abs() < 1e-12));
        let atoms = Model::new(&z, &c, &[0, 1, 2, 3, 4, 5], None).unwrap();
        for p in atoms.layers(&grid, 2..4) {
            assert!((p.dg - p.dg_inter).abs() < 1e-12);
        }
        // Mirror y -> -y: the grid is centred on the box of the atoms.
        let ny = grid.dims[1];
        for k in 0..grid.dims[2] {
            for j in 0..ny {
                for i in 0..grid.dims[0] {
                    let a = grid.index(i, j, k);
                    let b = grid.index(i, ny - 1 - j, k);
                    assert!((fields.dg_inter[a] - fields.dg_inter[b]).abs() < 1e-10);
                    assert!((fields.sign_l2_rho[a] - fields.sign_l2_rho[b]).abs() < 1e-10);
                }
            }
        }
        // dg_intra is the rest of dg.
        for (p, (inter, intra)) in points
            .iter()
            .zip(fields.dg_inter.iter().zip(&fields.dg_intra))
        {
            assert!((inter + intra - p.dg).abs() < 1e-12);
        }
    }

    /// The model with the free atoms of Slater's rules (to compare).
    fn slater_model<'a>(z: &[u8], c: &[[f64; 3]], fragment_of: &[usize]) -> Model<'a> {
        Model::with_free_atoms(z, c, fragment_of, None, FreeAtoms::Slater).unwrap()
    }

    /// The choice of the free atoms: `hf` (the default) and `slater`, every atom of the latter
    /// that of Slater's rules, and other words refused.
    #[test]
    fn the_free_atoms_can_be_the_fitted_ones_or_those_of_slaters_rules() {
        assert_eq!(FreeAtoms::default(), FreeAtoms::Fitted);
        assert_eq!(FreeAtoms::parse(" HF ").unwrap(), FreeAtoms::Fitted);
        assert_eq!(FreeAtoms::parse("fitted").unwrap(), FreeAtoms::Fitted);
        assert_eq!(FreeAtoms::parse("Slater").unwrap(), FreeAtoms::Slater);
        assert!(FreeAtoms::parse("promolecular").is_err());
        for kind in [FreeAtoms::Fitted, FreeAtoms::Slater] {
            assert_eq!(FreeAtoms::parse(kind.word()).unwrap(), kind);
        }
        let (z, c) = water_dimer();
        let fragments = [0, 0, 0, 1, 1, 1];
        let fitted = Model::new(&z, &c, &fragments, None).unwrap();
        let slater = slater_model(&z, &c, &fragments);
        assert_eq!(fitted.free_atom_kind(), FreeAtoms::Fitted);
        assert_eq!(slater.free_atom_kind(), FreeAtoms::Slater);
        assert!(fitted.atoms.iter().all(FreeAtom::is_fitted));
        assert!(slater.atoms.iter().all(|a| !a.is_fitted()));
        for (atom, &e) in slater.atoms.iter().zip(&z) {
            assert_eq!(*atom, FreeAtom::slater(e).unwrap());
        }
    }

    /// The points of `grid` where `dg_inter` of IGM is at least `iso`, with the largest value
    /// and the triangles of the surface there.
    fn regions(model: &Model<'_>, grid: &Grid, iso: f64) -> (Vec<usize>, f64, usize) {
        let fields = model.grid(grid).unwrap();
        let above: Vec<usize> = (0..grid.len())
            .filter(|&i| fields.dg_inter[i] >= iso)
            .collect();
        let largest = fields.dg_inter.iter().copied().fold(0.0, f64::max);
        let mesh = crate::isosurface::surface(
            grid,
            &fields.dg_inter,
            iso,
            true,
            Some(&fields.sign_l2_rho),
            1_000_000,
        )
        .unwrap();
        // Attraction (sign(lambda_2) rho < 0) at the largest dg_inter and over most of the
        // region (its rim, where the density curves the other way, is not).
        let attractive = above
            .iter()
            .filter(|&&i| fields.sign_l2_rho[i] < 0.0)
            .count();
        let best = (0..grid.len())
            .max_by(|&a, &b| fields.dg_inter[a].total_cmp(&fields.dg_inter[b]))
            .unwrap();
        assert!(
            fields.sign_l2_rho[best] < 0.0 && attractive * 2 > above.len(),
            "{attractive} of {}",
            above.len()
        );
        (above, largest, mesh.triangles.len())
    }

    fn point_of(grid: &Grid, index: usize) -> [f64; 3] {
        let (i, rest) = (index % grid.dims[0], index / grid.dims[0]);
        grid.point(i, rest % grid.dims[1], rest / grid.dims[1])
    }

    fn distance(a: [f64; 3], b: [f64; 3]) -> f64 {
        ((a[0] - b[0]).powi(2) + (a[1] - b[1]).powi(2) + (a[2] - b[2]).powi(2)).sqrt()
    }

    /// The surface `dg_inter = 0.01` a.u. (IGM, 0.2 Bohr grid) of the water dimer is the
    /// hydrogen bond: every point inside it lies within 2 Bohr of the middle of the H...O
    /// contact, and sign(lambda_2) rho < 0 there.
    #[test]
    fn igm_shows_the_hydrogen_bond_of_the_water_dimer() {
        let (z, c) = water_dimer();
        let grid = Grid::around(&c, 3.0, 0.2, 1_000_000).unwrap();
        let fragments = [0, 0, 0, 1, 1, 1];
        let model = Model::new(&z, &c, &fragments, None).unwrap();
        let (above, largest, triangles) = regions(&model, &grid, 0.01);
        let middle: [f64; 3] = core::array::from_fn(|k| 0.5 * (c[2][k] + c[3][k]));
        let far = above
            .iter()
            .map(|&i| distance(point_of(&grid, i), middle))
            .fold(0.0, f64::max);
        assert!(!above.is_empty() && triangles > 0 && far < 2.0, "{far}");
        // Measured: largest dg_inter 0.0569 a.u., 808 points at 0.01 or more (1654 at 0.005);
        // with the atoms of Slater's rules 0.0529 and 602 (1268), the tails of the fitted
        // atoms reaching further.
        assert!(largest > 0.052 && largest < 0.062, "{largest}");
        let (slater_above, slater, _) = regions(&slater_model(&z, &c, &fragments), &grid, 0.01);
        assert!(slater > 0.048 && slater < largest, "{slater}");
        assert!(above.len() > slater_above.len(), "{}", slater_above.len());
    }

    /// The formic acid dimer (C2h, two O-H...O=C hydrogen bonds; a planar structure built
    /// with O...O 2.69 Angstrom): at `dg_inter = 0.01` a.u. both hydrogen bonds, the region
    /// between the molecules and nothing elsewhere.
    #[test]
    fn igm_shows_both_hydrogen_bonds_of_the_formic_acid_dimer() {
        let a = 1.889_726_124_565;
        // Monomer A (Angstrom): C, O (carbonyl), O (hydroxyl), H (on O), H (on C); B is A
        // inverted through (1.910, 0.124, 0).
        let monomer = [
            [0.0, 0.0],
            [0.554, 1.087],
            [0.595, -1.167],
            [1.578, -1.046],
            [-1.09, 0.0],
        ];
        let centre = [1.910, 0.124];
        let mut c = Vec::new();
        for p in monomer {
            c.push([p[0] * a, p[1] * a, 0.0]);
        }
        for p in monomer {
            c.push([
                (2.0 * centre[0] - p[0]) * a,
                (2.0 * centre[1] - p[1]) * a,
                0.0,
            ]);
        }
        let z = [6, 8, 8, 1, 1, 6, 8, 8, 1, 1];
        let fragments = [0, 0, 0, 0, 0, 1, 1, 1, 1, 1];
        let grid = Grid::around(&c, 3.0, 0.2, 1_000_000).unwrap();
        let model = Model::new(&z, &c, &fragments, None).unwrap();
        let (above, largest, triangles) = regions(&model, &grid, 0.01);
        // The two contacts H(A)...O=C(B) and H(B)...O=C(A): every point of the region lies
        // between the molecules, within 2 Bohr of the line through the middles of the two
        // contacts, and both contacts are inside it.
        let middles = [(3, 6), (8, 1)]
            .map(|(h, o)| -> [f64; 3] { core::array::from_fn(|k| 0.5 * (c[h][k] + c[o][k])) });
        let axis: [f64; 3] = core::array::from_fn(|k| middles[1][k] - middles[0][k]);
        let length = distance(middles[0], middles[1]);
        let mut near = [0usize; 2];
        for &i in &above {
            let p = point_of(&grid, i);
            let t = (0..3)
                .map(|k| (p[k] - middles[0][k]) * axis[k])
                .sum::<f64>()
                / (length * length);
            let foot: [f64; 3] =
                core::array::from_fn(|k| middles[0][k] + t.clamp(0.0, 1.0) * axis[k]);
            assert!(distance(p, foot) < 2.0, "{p:?}");
            for (n, m) in near.iter_mut().zip(middles) {
                *n += usize::from(distance(p, m) < 0.5);
            }
        }
        assert!(near[0] > 0 && near[1] > 0 && triangles > 0, "{near:?}");
        // Measured: largest dg_inter 0.1017 a.u., 2352 points at 0.01 or more (4356 at
        // 0.005); with the atoms of Slater's rules 0.0949 and 1796.
        assert!(largest > 0.095 && largest < 0.11, "{largest}");
        let (_, slater, _) = regions(&slater_model(&z, &c, &fragments), &grid, 0.01);
        assert!(slater > 0.085 && slater < largest, "{slater}");
    }

    /// The Hirshfeld gradients sum to the gradient of the density; IGMH of two H2 molecules
    /// (a minimal s basis, the bonding orbitals doubly occupied) keeps the bounds and the
    /// symmetry.
    #[test]
    fn igmh_sums_to_the_gradient() {
        let free = [
            (0.3, [0.1, -0.2, 0.05]),
            (0.1, [-0.02, 0.04, 0.3]),
            (0.02, [0.0, 0.01, -0.01]),
        ];
        let mut out = [[0.0; 3]; 3];
        let g = [0.4, -0.1, 0.25];
        hirshfeld_gradients(&free, 0.37, g, &mut out);
        for a in 0..3 {
            let s: f64 = out.iter().map(|v| v[a]).sum();
            assert!((s - g[a]).abs() < 1e-14);
        }
        let c = vec![
            [0.0, 0.0, -2.9],
            [0.0, 0.0, -1.5],
            [0.0, 0.0, 1.5],
            [0.0, 0.0, 2.9],
        ];
        let shells: Vec<Shell> = c
            .iter()
            .map(|p| Shell {
                center: *p,
                l: 0,
                exponents: vec![3.425_250_91, 0.623_913_73, 0.168_855_40],
                coefficients: vec![0.154_328_97, 0.535_328_14, 0.444_634_54],
                cartesian: false,
            })
            .collect();
        let basis = BasisSet::new(&shells).unwrap();
        let mut density = DensityTerms::default();
        density.push(2.0, vec![0.55, 0.55, 0.0, 0.0]);
        density.push(2.0, vec![0.0, 0.0, 0.55, 0.55]);
        let model = Model::new(&[1; 4], &c, &[0, 0, 1, 1], Some((&basis, &density))).unwrap();
        assert!(model.is_hirshfeld());
        let grid = Grid::around(&c, 2.5, 0.35, 100_000).unwrap();
        let f = model.grid(&grid).unwrap();
        let nz = grid.dims[2];
        let mut largest: f64 = 0.0;
        for k in 0..nz {
            for j in 0..grid.dims[1] {
                for i in 0..grid.dims[0] {
                    let a = grid.index(i, j, k);
                    let b = grid.index(i, j, nz - 1 - k);
                    assert!(f.dg_inter[a] >= 0.0);
                    assert!((f.dg_inter[a] - f.dg_inter[b]).abs() < 1e-10);
                    largest = largest.max(f.dg_inter[a]);
                }
            }
        }
        assert!(largest > 1e-4, "{largest}");
        let p = model.at([0.0, 0.0, 0.0]);
        assert!(p.grad[2].abs() < 1e-12 && p.rho > 0.0);
    }
}

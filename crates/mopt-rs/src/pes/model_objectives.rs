//! Model surfaces of plain variables, for tests of the optimizers, saddle searches, path
//! methods, IRC, and the reaction-network mapper on surfaces whose stationary points are known:
//!
//! - `wolfe_quapp` (two variables): `x^4 + y^4 - 2x^2 - 4y^2 + xy + 0.3x + 0.1y`, the surface on
//!   which Quapp and co-workers study valley-ridge inflections, Newton trajectories, and the
//!   gentlest ascent dynamics (Bofill, Quapp, Caballero, Chem. Phys. Lett. 2013, 583, 203,
//!   doi:10.1016/j.cplett.2013.07.074; a minimum at
//!   (1.124, -1.486)): three minima, three first-order saddle points, one maximum.
//! - `three_hole` (two variables): the three-hole potential of Park, Sener, Lu, Schulten (J. Chem.
//!   Phys. 2003, 119, 1313) and of Metzner, Schuette, Vanden-Eijnden (J. Chem. Phys. 2006, 125,
//!   084110): two deep minima near `(+-1, 0)`, a shallow one near `(0, 1.5)`, three saddle points
//!   and a maximum between them.
//! - `himmelblau` (two variables): `(x^2 + y - 11)^2 + (x + y^2 - 7)^2` (Himmelblau, Applied
//!   Nonlinear Programming, McGraw-Hill 1972): four minima of value 0, four saddle points, one
//!   maximum.
//! - `rosenbrock` (any number `n >= 2`): `sum_i 100 (x_{i+1} - x_i^2)^2 + (1 - x_i)^2`
//!   (Rosenbrock, Comput. J. 1960, 3, 175); with four to seven variables it has a second minimum
//!   besides `(1, ..., 1)` and a saddle point between the two.
//! - `styblinski_tang` (any number `n >= 1`): `sum_i (x_i^4 - 16 x_i^2 + 5 x_i) / 2` (Styblinski,
//!   Tang, Neural Networks 1990, 3, 467): a sum of one quartic per variable, so its `3^n`
//!   stationary points are known exactly, `C(n, k) 2^(n-k)` of them of index `k`.
//! - `leps` (variables `r_AB`, `r_BC`): the London-Eyring-Polanyi-Sato surface of three atoms
//!   on a line, of which only one bond can form, model I of the test problems of Jonsson,
//!   Mills, Jacobsen (in Classical and Quantum Dynamics in Condensed Phase Simulations, World
//!   Scientific 1998, p. 385, appendix A; the form of Polanyi and Wong, J. Chem. Phys. 1969, 51,
//!   1439): one saddle point; its two valleys fall towards the atom that leaves and have no
//!   minimum at finite distances.
//! - `leps_ho` (variables `r_AB`, `x`): model II of the same appendix, atom B between the fixed
//!   atoms A and C (`r_AC = 3.742`) and coupled to a harmonic oscillator `x` (a medium): two
//!   minima and a saddle point, with a straight line between the minima far from the
//!   minimum-energy path.
//! - `beale` (two variables): `(1.5 - x + xy)^2 + (2.25 - x + xy^2)^2 + (2.625 - x + xy^3)^2`
//!   (Beale 1958), a flat curved valley to its minimum at `(3, 0.5)` on which optimizers of
//!   machine learning are compared.
//! - `branin` (two variables): `(y - 5.1 x^2 / (4 pi^2) + 5 x / pi - 6)^2 + 10 (1 - 1 / (8 pi))
//!   cos x + 10` (Branin, IBM J. Res. Dev. 1972, 16, 504), a test function of Bayesian
//!   optimization: three minima of the same value 0.397887.
//! - `six_hump_camel` (two variables): `(4 - 2.1 x^2 + x^4 / 3) x^2 + xy + (4 y^2 - 4) y^2`
//!   (Dixon and Szego 1978): six minima, seven saddle points and two maxima in `[-3, 3] x [-2,
//!   2]`.
//! - `goldstein_price` (two variables): the Goldstein-Price function (Math. Comp. 1971, 25,
//!   569): a minimum of value 3 at `(0, -1)` and three more, on values that span four orders of
//!   magnitude.
//! - `rastrigin` (any number `n >= 1`): `sum_i x_i^2 - 10 cos(2 pi x_i) + 10` (Rastrigin 1974,
//!   in `n` variables Muhlenbein, Schomisch, Born 1991): a minimum near every point of the
//!   integer lattice, the global one at the origin.
//! - `gauss_wells` (two variables): Gaussian wells the user places
//!   (`wells=CX,CY,DEPTH,WIDTH[,WIDTH_Y];...`, three wells by default) in an optional
//!   paraboloid `confine (x^2 + y^2)`.
//!
//! Every one takes `energy_scale` (`-calc_opt energy_scale=S`, 1 by default: the values are
//! those of the definitions). The stationary points listed here were located by Newton's
//! method from grids of starting points and classified by the eigenvalues of the Hessian.
//!
//! MultiOptPy: no counterpart (new in mopt-rs) (test surfaces).
//!
//! This file is part of mopt-rs.
//! Copyright (C) 2023-2026 ss0832
//! SPDX-License-Identifier: GPL-3.0-or-later

use faer::{Col, Mat};

use crate::error::{MoptError, MoptResult};
use crate::math::ad::{eval_value_and_gradient, eval_value_grad_hessian, Scalar};
use crate::pes::objective::{check_dimension, Objective, ObjectiveValue};

/// A stationary point of a model surface: its index (number of negative curvatures), its
/// value (with `energy_scale` 1), and where it lies.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct KnownPoint<const N: usize> {
    /// Negative eigenvalues of the Hessian (0: minimum, 1: transition state, ...).
    pub index: usize,
    /// The value of the surface there.
    pub value: f64,
    /// The variables.
    pub at: [f64; N],
}

const fn point<const N: usize>(index: usize, value: f64, at: [f64; N]) -> KnownPoint<N> {
    KnownPoint { index, value, at }
}

/// The seven stationary points of `wolfe_quapp`.
pub const WOLFE_QUAPP_POINTS: [KnownPoint<2>; 7] = [
    point(0, -6.762_452_573_7, [-1.174_056_05, 1.477_087_06]),
    point(0, -6.368_956_506_6, [1.124_101_75, -1.485_274_27]),
    point(0, -4.137_203_122_9, [-0.821_907_82, -1.366_729_59]),
    point(1, -3.980_303_235_5, [-0.303_210_56, -1.401_337_58]),
    point(1, -1.251_312_365_0, [-1.022_244_48, -0.116_062_27]),
    point(1, -0.636_563_647_2, [0.940_969_47, 0.131_251_72]),
    point(2, 0.013_268_946_8, [0.081_199_31, 0.022_655_73]),
];

/// The seven stationary points of `three_hole`.
pub const THREE_HOLE_POINTS: [KnownPoint<2>; 7] = [
    point(0, -3.994_860_601_9, [1.048_054_99, -0.042_093_67]),
    point(0, -3.994_860_601_9, [-1.048_054_99, -0.042_093_67]),
    point(0, -2.172_153_623_0, [0.0, 1.537_082_00]),
    point(1, -1.646_687_453_5, [-0.617_272_30, 1.102_734_52]),
    point(1, -1.646_687_453_5, [0.617_272_30, 1.102_734_52]),
    point(1, -1.384_586_640_4, [0.0, -0.315_826_55]),
    point(2, -0.715_229_887_0, [0.0, 0.519_186_74]),
];

/// The nine stationary points of `himmelblau`.
pub const HIMMELBLAU_POINTS: [KnownPoint<2>; 9] = [
    point(0, 0.0, [3.0, 2.0]),
    point(0, 0.0, [-2.805_118_09, 3.131_312_52]),
    point(0, 0.0, [3.584_428_34, -1.848_126_52]),
    point(0, 0.0, [-3.779_310_25, -3.283_185_99]),
    point(1, 13.311_926_270_4, [3.385_154_18, 0.073_851_88]),
    point(1, 67.719_150_087_5, [0.086_677_50, 2.884_254_70]),
    point(1, 104.015_162_917_6, [-3.073_025_75, -0.081_353_04]),
    point(1, 178.337_239_201_9, [-0.127_961_35, -1.953_714_98]),
    point(2, 181.616_521_522_6, [-0.270_844_59, -0.923_038_56]),
];

/// The stationary points of `rosenbrock` with four variables (in `[-1.5, 1.5]^4`).
pub const ROSENBROCK_4_POINTS: [KnownPoint<4>; 3] = [
    point(0, 0.0, [1.0, 1.0, 1.0, 1.0]),
    point(
        0,
        3.701_428_610_430_0,
        [
            -0.775_659_226_565_4,
            0.613_093_365_485_0,
            0.382_062_846_338_4,
            0.145_972_018_552_2,
        ],
    ),
    point(
        1,
        3.708_241_996_647_3,
        [
            -0.656_124_635_719_4,
            0.443_120_040_971_6,
            0.204_312_248_228_4,
            0.041_743_494_776_1,
        ],
    ),
];

/// The stationary points of `rosenbrock` with five variables (in `[-1.5, 1.5]^5`).
pub const ROSENBROCK_5_POINTS: [KnownPoint<5>; 3] = [
    point(0, 0.0, [1.0, 1.0, 1.0, 1.0, 1.0]),
    point(
        0,
        3.930_839_434_133_0,
        [
            -0.962_051_020_694_8,
            0.935_739_395_976_7,
            0.880_713_604_194_3,
            0.777_877_675_854_4,
            0.605_093_678_592_7,
        ],
    ),
    point(
        1,
        4.657_371_428_200_6,
        [
            -0.557_468_315_898_8,
            0.324_740_042_833_8,
            0.116_567_321_445_3,
            0.023_354_396_464_3,
            0.000_545_427_834_2,
        ],
    ),
];

/// The three roots of the derivative of one term of `styblinski_tang`, `2x^3 - 16x + 5/2`:
/// the global minimum, the maximum, and the other minimum.
pub const STYBLINSKI_TANG_ROOTS: [f64; 3] = [-2.903_534_027_771, 0.156_731_259_3, 2.746_802_768_5];

/// `wolfe_quapp` at `(x, y)` (energy scale 1).
pub fn wolfe_quapp<T: Scalar>(x: T, y: T) -> T {
    x.powi(4) + y.powi(4) - T::from_f64(2.0) * x * x - T::from_f64(4.0) * y * y
        + x * y
        + T::from_f64(0.3) * x
        + T::from_f64(0.1) * y
}

/// `three_hole` at `(x, y)` (energy scale 1).
pub fn three_hole<T: Scalar>(x: T, y: T) -> T {
    let well = |dx: T, dy: T| (-(dx * dx) - dy * dy).exp();
    let third = T::from_f64(1.0 / 3.0);
    let one = T::one();
    T::from_f64(3.0) * well(x, y - third)
        - T::from_f64(3.0) * well(x, y - T::from_f64(5.0 / 3.0))
        - T::from_f64(5.0) * well(x - one, y)
        - T::from_f64(5.0) * well(x + one, y)
        + T::from_f64(0.2) * x.powi(4)
        + T::from_f64(0.2) * (y - third).powi(4)
}

/// `himmelblau` at `(x, y)` (energy scale 1).
pub fn himmelblau<T: Scalar>(x: T, y: T) -> T {
    let a = x * x + y - T::from_f64(11.0);
    let b = x + y * y - T::from_f64(7.0);
    a * a + b * b
}

/// `rosenbrock` at `x` (energy scale 1).
pub fn rosenbrock<T: Scalar>(x: &[T]) -> T {
    let mut v = T::zero();
    for w in x.windows(2) {
        let a = w[1] - w[0] * w[0];
        let b = T::one() - w[0];
        v += T::from_f64(100.0) * a * a + b * b;
    }
    v
}

/// `styblinski_tang` at `x` (energy scale 1).
pub fn styblinski_tang<T: Scalar>(x: &[T]) -> T {
    let mut v = T::zero();
    for &q in x {
        v += q.powi(4) - T::from_f64(16.0) * q * q + T::from_f64(5.0) * q;
    }
    T::from_f64(0.5) * v
}

/// The constants of a LEPS surface of three atoms A, B, C on a line: the Sato parameters
/// `a`, `b`, `c` of the pairs AB, BC, AC, the depths `d` of the three pairs, and the Morse
/// constants `r0`, `alpha` shared by them (Jonsson, Mills, Jacobsen 1998, appendix A).
#[derive(Debug, Clone, Copy)]
struct Leps {
    sato: [f64; 3],
    depth: [f64; 3],
    r0: f64,
    alpha: f64,
}

/// Model I of Jonsson, Mills, Jacobsen.
const LEPS_I: Leps = Leps {
    sato: [0.05, 0.30, 0.05],
    depth: [4.746, 4.746, 3.445],
    r0: 0.742,
    alpha: 1.942,
};

/// Model II of Jonsson, Mills, Jacobsen: model I with `b = 0.80`.
const LEPS_II: Leps = Leps {
    sato: [0.05, 0.80, 0.05],
    ..LEPS_I
};

/// The distance of the outer atoms A and C of `leps_ho`.
pub const LEPS_HO_R_AC: f64 = 3.742;
/// The force constant of the oscillator of `leps_ho`.
pub const LEPS_HO_KC: f64 = 0.2025;
/// The coupling of the oscillator of `leps_ho` to the coordinate of B.
pub const LEPS_HO_C: f64 = 1.154;

impl Leps {
    /// The energy at the distances `r_ab` and `r_bc` (`r_ac` their sum).
    fn energy<T: Scalar>(&self, r_ab: T, r_bc: T) -> T {
        let r = [r_ab, r_bc, r_ab + r_bc];
        let mut coulomb = T::zero();
        let mut exchange = [T::zero(); 3];
        for k in 0..3 {
            let near = (-T::from_f64(self.alpha) * (r[k] - T::from_f64(self.r0))).exp();
            let d = self.depth[k];
            let scale = 1.0 / (1.0 + self.sato[k]);
            coulomb += T::from_f64(0.5 * d * scale) * (T::from_f64(1.5) * near * near - near);
            exchange[k] = T::from_f64(0.25 * d * scale) * (near * near - T::from_f64(6.0) * near);
        }
        let [ja, jb, jc] = exchange;
        coulomb - (ja * ja + jb * jb + jc * jc - ja * jb - jb * jc - ja * jc).sqrt()
    }
}

/// `leps` at `(r_AB, r_BC)` (energy scale 1).
pub fn leps<T: Scalar>(r_ab: T, r_bc: T) -> T {
    LEPS_I.energy(r_ab, r_bc)
}

/// `leps_ho` at `(r_AB, x)` (energy scale 1).
pub fn leps_ho<T: Scalar>(r_ab: T, x: T) -> T {
    let r_ac = T::from_f64(LEPS_HO_R_AC);
    let shift = r_ab - (T::from_f64(0.5 * LEPS_HO_R_AC) - x / T::from_f64(LEPS_HO_C));
    LEPS_II.energy(r_ab, r_ac - r_ab) + T::from_f64(2.0 * LEPS_HO_KC) * shift * shift
}

/// `beale` at `(x, y)` (energy scale 1).
pub fn beale<T: Scalar>(x: T, y: T) -> T {
    let one = T::one();
    let a = T::from_f64(1.5) - x * (one - y);
    let b = T::from_f64(2.25) - x * (one - y * y);
    let c = T::from_f64(2.625) - x * (one - y * y * y);
    a * a + b * b + c * c
}

/// `branin` at `(x, y)` (energy scale 1).
pub fn branin<T: Scalar>(x: T, y: T) -> T {
    use std::f64::consts::PI;
    let b = 5.1 / (4.0 * PI * PI);
    let c = 5.0 / PI;
    let t = 1.0 / (8.0 * PI);
    let q = y - T::from_f64(b) * x * x + T::from_f64(c) * x - T::from_f64(6.0);
    q * q + T::from_f64(10.0 * (1.0 - t)) * x.cos() + T::from_f64(10.0)
}

/// `six_hump_camel` at `(x, y)` (energy scale 1).
pub fn six_hump_camel<T: Scalar>(x: T, y: T) -> T {
    let x2 = x * x;
    let y2 = y * y;
    (T::from_f64(4.0) - T::from_f64(2.1) * x2 + x2 * x2 / T::from_f64(3.0)) * x2
        + x * y
        + (T::from_f64(4.0) * y2 - T::from_f64(4.0)) * y2
}

/// `goldstein_price` at `(x, y)` (energy scale 1).
pub fn goldstein_price<T: Scalar>(x: T, y: T) -> T {
    let f = |v: f64| T::from_f64(v);
    let s = x + y + T::one();
    let first = T::one()
        + s * s
            * (f(19.0) - f(14.0) * x + f(3.0) * x * x - f(14.0) * y
                + f(6.0) * x * y
                + f(3.0) * y * y);
    let d = f(2.0) * x - f(3.0) * y;
    let second = f(30.0)
        + d * d
            * (f(18.0) - f(32.0) * x + f(12.0) * x * x + f(48.0) * y - f(36.0) * x * y
                + f(27.0) * y * y);
    first * second
}

/// `rastrigin` at `x` (energy scale 1).
pub fn rastrigin<T: Scalar>(x: &[T]) -> T {
    let mut v = T::zero();
    for &q in x {
        v += q * q - T::from_f64(10.0) * (T::from_f64(2.0 * std::f64::consts::PI) * q).cos()
            + T::from_f64(10.0);
    }
    v
}

/// The stationary point of `leps` (its two valleys fall towards the separated atoms and have
/// no minimum at finite distances).
pub const LEPS_POINTS: [KnownPoint<2>; 1] = [point(
    1,
    -3.176_913_086_718,
    [1.149_377_993_366, 0.862_468_769_947],
)];

/// The three stationary points of `leps_ho` (`r_AB`, `x`).
pub const LEPS_HO_POINTS: [KnownPoint<2>; 3] = [
    point(
        0,
        -4.509_175_995_660,
        [0.741_520_660_120, 1.303_419_158_222],
    ),
    point(
        0,
        -2.620_287_106_830,
        [3.001_275_805_357, -1.304_338_279_382],
    ),
    point(
        1,
        -0.875_224_679_101,
        [2.020_827_734_366, -0.172_901_205_459],
    ),
];

/// The stationary points of `beale` in `[-4.5, 4.5]^2`.
pub const BEALE_POINTS: [KnownPoint<2>; 3] = [
    point(0, 0.0, [3.0, 0.5]),
    point(
        1,
        9.864_512_284_756,
        [0.100_537_937_324, -2.644_513_585_023],
    ),
    point(1, 14.203_125, [0.0, 1.0]),
];

/// The stationary points of `branin` in `[-5, 10] x [0, 15]`.
pub const BRANIN_POINTS: [KnownPoint<2>; 5] = [
    point(0, 0.397_887_357_730, [-std::f64::consts::PI, 12.275]),
    point(0, 0.397_887_357_730, [std::f64::consts::PI, 2.275]),
    point(0, 0.397_887_357_730, [9.424_777_960_769, 2.475]),
    point(1, 19.602_112_642_270, [0.0, 6.0]),
    point(1, 19.602_112_642_270, [std::f64::consts::TAU, 1.1]),
];

/// The fifteen stationary points of `six_hump_camel` in `[-3, 3] x [-2, 2]`.
pub const SIX_HUMP_CAMEL_POINTS: [KnownPoint<2>; 15] = [
    point(
        0,
        -1.031_628_453_490,
        [-0.089_842_013_100, 0.712_656_403_021],
    ),
    point(
        0,
        -1.031_628_453_490,
        [0.089_842_013_100, -0.712_656_403_021],
    ),
    point(
        0,
        -0.215_463_824_384,
        [-1.703_606_714_970, 0.796_083_568_673],
    ),
    point(
        0,
        -0.215_463_824_384,
        [1.703_606_714_970, -0.796_083_568_673],
    ),
    point(
        0,
        2.104_250_310_311,
        [-1.607_104_752_920, -0.568_651_454_884],
    ),
    point(0, 2.104_250_310_311, [1.607_104_752_920, 0.568_651_454_884]),
    point(1, 0.0, [0.0, 0.0]),
    point(
        1,
        0.543_718_600_978,
        [1.109_205_336_805, -0.768_268_092_510],
    ),
    point(
        1,
        0.543_718_600_978,
        [-1.109_205_336_805, 0.768_268_092_510],
    ),
    point(
        1,
        2.229_357_197_531,
        [-1.638_067_984_190, -0.228_674_069_044],
    ),
    point(1, 2.229_357_197_531, [1.638_067_984_190, 0.228_674_069_044]),
    point(1, 2.229_470_818_030, [1.296_070_267_167, 0.605_084_388_039]),
    point(
        1,
        2.229_470_818_030,
        [-1.296_070_267_167, -0.605_084_388_039],
    ),
    point(
        2,
        2.496_295_351_024,
        [-1.230_229_876_517, -0.162_334_584_459],
    ),
    point(2, 2.496_295_351_024, [1.230_229_876_517, 0.162_334_584_459]),
];

/// The nine stationary points of `goldstein_price` in `[-2, 2]^2`.
pub const GOLDSTEIN_PRICE_POINTS: [KnownPoint<2>; 9] = [
    point(0, 3.0, [0.0, -1.0]),
    point(0, 30.0, [-0.6, -0.4]),
    point(0, 84.0, [1.8, 0.2]),
    point(0, 840.0, [1.2, 0.8]),
    point(1, 35.0, [-0.4, -0.6]),
    point(1, 99.0, [1.2, -0.2]),
    point(1, 980.0, [1.4, 0.6]),
    point(1, 990.0, [0.6, 0.4]),
    point(2, 1155.0, [0.8, 0.2]),
];

/// Roots of the derivative of one term of `rastrigin`, `2x + 20 pi sin(2 pi x)`, beside 0
/// (the global minimum): the maxima near 1/2 and 3/2 and the minima near 1 and 2 (and their
/// negatives, by symmetry).
pub const RASTRIGIN_ROOTS: [f64; 4] = [
    0.502_546_036_554_674_7,
    0.994_958_637_652_334_8,
    1.507_640_731_870_358_4,
    1.989_912_233_708_549_7,
];

/// Which model surface.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Model {
    /// [`wolfe_quapp`].
    WolfeQuapp,
    /// [`three_hole`].
    ThreeHole,
    /// [`himmelblau`].
    Himmelblau,
    /// [`rosenbrock`].
    Rosenbrock,
    /// [`styblinski_tang`].
    StyblinskiTang,
    /// [`leps`].
    Leps,
    /// [`leps_ho`].
    LepsHo,
    /// [`beale`].
    Beale,
    /// [`branin`].
    Branin,
    /// [`six_hump_camel`].
    SixHumpCamel,
    /// [`goldstein_price`].
    GoldsteinPrice,
    /// [`rastrigin`].
    Rastrigin,
}

impl Model {
    /// Every model, in the order of the documentation.
    pub const ALL: [Model; 12] = [
        Model::WolfeQuapp,
        Model::ThreeHole,
        Model::Himmelblau,
        Model::Rosenbrock,
        Model::StyblinskiTang,
        Model::Leps,
        Model::LepsHo,
        Model::Beale,
        Model::Branin,
        Model::SixHumpCamel,
        Model::GoldsteinPrice,
        Model::Rastrigin,
    ];

    /// The registered name.
    pub fn name(self) -> &'static str {
        match self {
            Model::WolfeQuapp => "wolfe_quapp",
            Model::ThreeHole => "three_hole",
            Model::Himmelblau => "himmelblau",
            Model::Rosenbrock => "rosenbrock",
            Model::StyblinskiTang => "styblinski_tang",
            Model::Leps => "leps",
            Model::LepsHo => "leps_ho",
            Model::Beale => "beale",
            Model::Branin => "branin",
            Model::SixHumpCamel => "six_hump_camel",
            Model::GoldsteinPrice => "goldstein_price",
            Model::Rastrigin => "rastrigin",
        }
    }

    /// The number of variables it takes (`None`: any number from [`Self::fewest`]).
    pub fn dimension(self) -> Option<usize> {
        match self {
            Model::Rosenbrock | Model::StyblinskiTang | Model::Rastrigin => None,
            _ => Some(2),
        }
    }

    /// The fewest variables it takes.
    pub fn fewest(self) -> usize {
        match self {
            Model::StyblinskiTang | Model::Rastrigin => 1,
            _ => 2,
        }
    }

    /// Where it is defined.
    pub fn citation(self) -> &'static str {
        match self {
            Model::WolfeQuapp => {
                "the Wolfe-Quapp surface (J. M. Bofill, W. Quapp, M. Caballero, Chem. Phys. Lett. \
                 2013)"
            }
            Model::ThreeHole => {
                "the three-hole potential (S. Park, M. K. Sener, D. Lu, K. Schulten, J. Chem. \
                 Phys. 2003, 119, 1313; P. Metzner, C. Schuette, E. Vanden-Eijnden, J. Chem. Phys. \
                 2006, 125, 084110)"
            }
            Model::Himmelblau => {
                "Himmelblau's function (D. M. Himmelblau, Applied Nonlinear Programming, \
                 McGraw-Hill 1972)"
            }
            Model::Rosenbrock => {
                "the Rosenbrock function (H. H. Rosenbrock, Comput. J. 1960, 3, 175)"
            }
            Model::StyblinskiTang => {
                "the Styblinski-Tang function (M. A. Styblinski, T.-S. Tang, Neural Networks \
                 1990, 3, 467)"
            }
            Model::Leps => {
                "the LEPS surface of three atoms on a line, model I of H. Jonsson, G. Mills, \
                 K. W. Jacobsen (in Classical and Quantum Dynamics in Condensed Phase \
                 Simulations, World Scientific 1998, p. 385; the form of J. C. Polanyi, W. H. \
                 Wong, J. Chem. Phys. 1969, 51, 1439)"
            }
            Model::LepsHo => {
                "the LEPS surface with a harmonic oscillator, model II of H. Jonsson, G. Mills, \
                 K. W. Jacobsen (in Classical and Quantum Dynamics in Condensed Phase \
                 Simulations, World Scientific 1998, p. 385)"
            }
            Model::Beale => {
                "Beale's function (E. M. L. Beale, Technical Report 25, Statistical Techniques \
                 Research Group, Princeton University 1958)"
            }
            Model::Branin => "the Branin function (F. H. Branin, IBM J. Res. Dev. 1972, 16, 504)",
            Model::SixHumpCamel => {
                "the six-hump camel function (L. C. W. Dixon, G. P. Szego, in Towards Global \
                 Optimisation 2, North-Holland 1978)"
            }
            Model::GoldsteinPrice => {
                "the Goldstein-Price function (A. A. Goldstein, J. F. Price, Math. Comp. 1971, \
                 25, 569)"
            }
            Model::Rastrigin => {
                "the Rastrigin function (L. A. Rastrigin, Systems of Extremal Control, Nauka \
                 1974; in n variables after H. Muhlenbein, M. Schomisch, J. Born, Parallel \
                 Comput. 1991, 17, 619)"
            }
        }
    }

    fn value<T: Scalar>(self, x: &[T]) -> T {
        match self {
            Model::WolfeQuapp => wolfe_quapp(x[0], x[1]),
            Model::ThreeHole => three_hole(x[0], x[1]),
            Model::Himmelblau => himmelblau(x[0], x[1]),
            Model::Rosenbrock => rosenbrock(x),
            Model::StyblinskiTang => styblinski_tang(x),
            Model::Leps => leps(x[0], x[1]),
            Model::LepsHo => leps_ho(x[0], x[1]),
            Model::Beale => beale(x[0], x[1]),
            Model::Branin => branin(x[0], x[1]),
            Model::SixHumpCamel => six_hump_camel(x[0], x[1]),
            Model::GoldsteinPrice => goldstein_price(x[0], x[1]),
            Model::Rastrigin => rastrigin(x),
        }
    }

    /// The names of its variables.
    pub fn variable_names(self, n: usize) -> Vec<String> {
        match (self, self.dimension()) {
            (Model::Leps, _) => vec!["r_AB".into(), "r_BC".into()],
            (Model::LepsHo, _) => vec!["r_AB".into(), "x".into()],
            (_, Some(2)) => vec!["x".into(), "y".into()],
            _ => (1..=n).map(|k| format!("x{k}")).collect(),
        }
    }
}

/// A model surface as an objective of plain variables.
#[derive(Debug, Clone, Copy)]
pub struct ModelObjective {
    /// Which surface.
    pub model: Model,
    /// Factor applied to the values of the definition.
    pub energy_scale: f64,
}

impl ModelObjective {
    /// `model` with the energy scale 1.
    pub fn new(model: Model) -> Self {
        Self {
            model,
            energy_scale: 1.0,
        }
    }
}

impl Objective for ModelObjective {
    fn name(&self) -> &str {
        self.model.name()
    }

    fn description(&self) -> String {
        format!(
            "{}: {}, built into mopt-rs {}",
            self.model.name(),
            self.model.citation(),
            crate::VERSION
        )
    }

    fn dimension(&self) -> Option<usize> {
        self.model.dimension()
    }

    fn variable_names(&self, n: usize) -> Vec<String> {
        self.model.variable_names(n)
    }

    fn evaluate(&self, x: &Col<f64>, need_hessian: bool) -> MoptResult<ObjectiveValue> {
        check_dimension(self, x.nrows())?;
        let n = x.nrows();
        if n < self.model.fewest() {
            return Err(MoptError::config(format!(
                "objective '{}' takes at least {} variables, got {n}",
                self.model.name(),
                self.model.fewest()
            )));
        }
        let p: Vec<f64> = x.iter().copied().collect();
        let s = self.energy_scale;
        let model = self.model;
        if need_hessian {
            let (e, g, h) = eval_value_grad_hessian(&p, None, |v| model.value(v));
            Ok(ObjectiveValue {
                value: s * e,
                gradient: Col::from_fn(n, |i| s * g[i]),
                hessian: Some(Mat::from_fn(n, n, |i, j| s * h[(i, j)])),
            })
        } else {
            let (e, g) = eval_value_and_gradient(&p, |v| model.value(v));
            Ok(ObjectiveValue {
                value: s * e,
                gradient: Col::from_fn(n, |i| s * g[i]),
                hessian: None,
            })
        }
    }
}

/// One well of [`GaussWells`]: `-depth exp(-(x - cx)^2 / (2 wx^2) - (y - cy)^2 / (2 wy^2))`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Well {
    /// The centre.
    pub center: [f64; 2],
    /// The depth (positive: a well; negative: a hill).
    pub depth: f64,
    /// The widths along `x` and `y`.
    pub width: [f64; 2],
}

/// The wells of `gauss_wells` without `wells=`.
pub const DEFAULT_WELLS: [Well; 3] = [
    Well {
        center: [0.0, 0.0],
        depth: 1.0,
        width: [0.5, 0.5],
    },
    Well {
        center: [1.5, 0.0],
        depth: 0.8,
        width: [0.5, 0.5],
    },
    Well {
        center: [0.75, 1.3],
        depth: 0.6,
        width: [0.5, 0.5],
    },
];

/// The stationary points of `gauss_wells` with [`DEFAULT_WELLS`]: a minimum in every well and
/// the saddle points from the deepest well to the two others.
pub const GAUSS_WELLS_POINTS: [KnownPoint<2>; 5] = [
    point(
        0,
        -1.016_422_204_199,
        [0.020_252_203_584, 0.009_458_826_908],
    ),
    point(
        0,
        -0.819_315_091_794,
        [1.468_367_280_582, 0.012_307_034_572],
    ),
    point(
        0,
        -0.622_722_326_923,
        [0.746_105_999_168, 1.244_961_153_963],
    ),
    point(
        1,
        -0.601_173_327_444,
        [0.819_786_475_599, 0.059_060_631_633],
    ),
    point(
        1,
        -0.522_475_740_175,
        [0.556_469_326_093, 0.740_323_972_363],
    ),
];

/// Gaussian wells placed by the user on a plane (`gauss_wells`): the sum of the wells, and
/// `confine (x^2 + y^2)` to keep a search from leaving them.
#[derive(Debug, Clone, PartialEq)]
pub struct GaussWells {
    /// The wells.
    pub wells: Vec<Well>,
    /// The coefficient of the confining paraboloid (0: none).
    pub confine: f64,
    /// Factor applied to the values.
    pub energy_scale: f64,
}

impl Default for GaussWells {
    fn default() -> Self {
        Self {
            wells: DEFAULT_WELLS.to_vec(),
            confine: 0.0,
            energy_scale: 1.0,
        }
    }
}

impl GaussWells {
    /// The wells of `text`, `CX,CY,DEPTH,WIDTH[,WIDTH_Y]` with `;` between them (one width:
    /// round wells).
    pub fn parse_wells(text: &str) -> MoptResult<Vec<Well>> {
        let mut wells = Vec::new();
        for part in text.split(';').map(str::trim).filter(|p| !p.is_empty()) {
            let numbers: Vec<f64> = part
                .split([',', ' '])
                .filter(|w| !w.is_empty())
                .map(|w| w.parse::<f64>())
                .collect::<Result<_, _>>()
                .map_err(|_| {
                    MoptError::config(format!("gauss_wells: '{part}' is not a list of numbers"))
                })?;
            let (center, depth, width) = match numbers[..] {
                [cx, cy, d, w] => ([cx, cy], d, [w, w]),
                [cx, cy, d, wx, wy] => ([cx, cy], d, [wx, wy]),
                _ => {
                    return Err(MoptError::config(format!(
                        "gauss_wells: a well is CX,CY,DEPTH,WIDTH or CX,CY,DEPTH,WIDTH_X,WIDTH_Y, \
                         got '{part}'"
                    )))
                }
            };
            if !(numbers.iter().all(|v| v.is_finite()) && width[0] > 0.0 && width[1] > 0.0) {
                return Err(MoptError::config(format!(
                    "gauss_wells: the widths of a well must be positive, got '{part}'"
                )));
            }
            wells.push(Well {
                center,
                depth,
                width,
            });
        }
        if wells.is_empty() {
            return Err(MoptError::config("gauss_wells: wells= names no well"));
        }
        Ok(wells)
    }

    fn value<T: Scalar>(&self, x: T, y: T) -> T {
        let mut v = T::from_f64(self.confine) * (x * x + y * y);
        for w in &self.wells {
            let dx = (x - T::from_f64(w.center[0])) / T::from_f64(w.width[0]);
            let dy = (y - T::from_f64(w.center[1])) / T::from_f64(w.width[1]);
            v -= T::from_f64(w.depth) * (T::from_f64(-0.5) * (dx * dx + dy * dy)).exp();
        }
        v
    }
}

impl Objective for GaussWells {
    fn name(&self) -> &str {
        "gauss_wells"
    }

    fn description(&self) -> String {
        format!(
            "gauss_wells: {} Gaussian wells{}, built into mopt-rs {}",
            self.wells.len(),
            if self.confine > 0.0 {
                format!(" in the paraboloid {} (x^2 + y^2)", self.confine)
            } else {
                String::new()
            },
            crate::VERSION
        )
    }

    fn dimension(&self) -> Option<usize> {
        Some(2)
    }

    fn variable_names(&self, _n: usize) -> Vec<String> {
        vec!["x".into(), "y".into()]
    }

    fn evaluate(&self, x: &Col<f64>, need_hessian: bool) -> MoptResult<ObjectiveValue> {
        check_dimension(self, x.nrows())?;
        let p = [x[0], x[1]];
        let s = self.energy_scale;
        let (e, g, h) = eval_value_grad_hessian(&p, None, |v| self.value(v[0], v[1]));
        Ok(ObjectiveValue {
            value: s * e,
            gradient: Col::from_fn(2, |i| s * g[i]),
            hessian: need_hessian.then(|| Mat::from_fn(2, 2, |i, j| s * h[(i, j)])),
        })
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;
    use crate::math::linalg::symmetric_eigen;

    /// The gradient at `p` vanishes and the Hessian there has `index` negative eigenvalues.
    fn check(model: Model, p: &[f64], index: usize, value: f64) {
        let o = ModelObjective::new(model);
        let v = o.evaluate(&Col::from_fn(p.len(), |i| p[i]), true).unwrap();
        let largest = v.gradient.iter().fold(0.0_f64, |m, g| m.max(g.abs()));
        assert!(
            largest < 1e-6,
            "{}: gradient {largest:e} at {p:?}",
            model.name()
        );
        assert!(
            (v.value - value).abs() < 1e-8,
            "{}: {} at {p:?}",
            model.name(),
            v.value
        );
        let (eigenvalues, _) = symmetric_eigen(&v.hessian.unwrap()).unwrap();
        let negative = eigenvalues.iter().filter(|e| **e < 0.0).count();
        assert_eq!(
            negative,
            index,
            "{}: {eigenvalues:?} at {p:?}",
            model.name()
        );
    }

    #[test]
    fn the_known_points_are_stationary_with_their_index() {
        for (model, points) in [
            (Model::WolfeQuapp, &WOLFE_QUAPP_POINTS[..]),
            (Model::ThreeHole, &THREE_HOLE_POINTS[..]),
            (Model::Himmelblau, &HIMMELBLAU_POINTS[..]),
            (Model::Leps, &LEPS_POINTS[..]),
            (Model::LepsHo, &LEPS_HO_POINTS[..]),
            (Model::Beale, &BEALE_POINTS[..]),
            (Model::Branin, &BRANIN_POINTS[..]),
            (Model::SixHumpCamel, &SIX_HUMP_CAMEL_POINTS[..]),
            (Model::GoldsteinPrice, &GOLDSTEIN_PRICE_POINTS[..]),
        ] {
            for p in points {
                check(model, &p.at, p.index, p.value);
            }
        }
        for p in &ROSENBROCK_4_POINTS {
            check(Model::Rosenbrock, &p.at, p.index, p.value);
        }
        for p in &ROSENBROCK_5_POINTS {
            check(Model::Rosenbrock, &p.at, p.index, p.value);
        }
    }

    #[test]
    fn styblinski_tang_has_every_index_in_its_known_numbers() {
        // Four variables: every choice of a root per variable is a stationary point whose index
        // is the number of variables at the maximum of their term.
        let n = 4;
        let mut counts = [0_usize; 5];
        for code in 0..3_usize.pow(n as u32) {
            let mut c = code;
            let p: Vec<f64> = (0..n)
                .map(|_| {
                    let r = STYBLINSKI_TANG_ROOTS[c % 3];
                    c /= 3;
                    r
                })
                .collect();
            let at_max = p
                .iter()
                .filter(|x| (**x - STYBLINSKI_TANG_ROOTS[1]).abs() < 1e-9)
                .count();
            let value = styblinski_tang(&p);
            check(Model::StyblinskiTang, &p, at_max, value);
            counts[at_max] += 1;
        }
        assert_eq!(counts, [16, 32, 24, 8, 1]);
        // The global minimum: -39.16617 per variable.
        let lowest = styblinski_tang(&[STYBLINSKI_TANG_ROOTS[0]; 3]);
        assert!((lowest / 3.0 + 39.166_165_7).abs() < 1e-6, "{lowest}");
    }

    #[test]
    fn rastrigin_has_its_roots_in_every_variable() {
        // Three variables: the global minimum at 0, the minima near +-1 and +-2 and the maxima
        // near +-1/2 and +-3/2 of every term; the index counts the variables at a maximum.
        let roots = [
            (0.0, false),
            (RASTRIGIN_ROOTS[0], true),
            (-RASTRIGIN_ROOTS[1], false),
            (RASTRIGIN_ROOTS[2], true),
            (-RASTRIGIN_ROOTS[3], false),
        ];
        for a in roots {
            for b in roots {
                for c in roots {
                    let p = [a.0, b.0, c.0];
                    let index = [a.1, b.1, c.1].iter().filter(|m| **m).count();
                    check(Model::Rastrigin, &p, index, rastrigin(&p));
                }
            }
        }
        assert_eq!(rastrigin(&[0.0; 4]), 0.0);
        // The minimum near 1: 0.99496 above the global one.
        let near_one = rastrigin(&[RASTRIGIN_ROOTS[1]]);
        assert!((near_one - 0.994_959_057_093).abs() < 1e-9, "{near_one}");
    }

    #[test]
    fn gauss_wells_has_its_known_points_and_reads_its_wells() {
        let o = GaussWells::default();
        for p in &GAUSS_WELLS_POINTS {
            let v = o.evaluate(&Col::from_fn(2, |i| p.at[i]), true).unwrap();
            let largest = v.gradient.iter().fold(0.0_f64, |m, g| m.max(g.abs()));
            assert!(largest < 1e-6, "gradient {largest:e} at {:?}", p.at);
            assert!(
                (v.value - p.value).abs() < 1e-8,
                "{} at {:?}",
                v.value,
                p.at
            );
            let (eigenvalues, _) = symmetric_eigen(&v.hessian.unwrap()).unwrap();
            let negative = eigenvalues.iter().filter(|e| **e < 0.0).count();
            assert_eq!(negative, p.index, "{eigenvalues:?} at {:?}", p.at);
        }
        let wells = GaussWells::parse_wells("0,0,1,0.5; 2 1 -0.5 0.3 0.6").unwrap();
        assert_eq!(wells.len(), 2);
        assert_eq!(wells[0].width, [0.5, 0.5]);
        assert_eq!(wells[1].center, [2.0, 1.0]);
        assert_eq!((wells[1].depth, wells[1].width), (-0.5, [0.3, 0.6]));
        for bad in ["", "1,2,3", "0,0,1,0", "0,0,1,a"] {
            assert!(GaussWells::parse_wells(bad).is_err(), "{bad}");
        }
        // One round well in a paraboloid: the minimum at its centre, -depth deep.
        let one = GaussWells {
            wells: GaussWells::parse_wells("0,0,2,1").unwrap(),
            confine: 0.1,
            energy_scale: 3.0,
        };
        let v = one.evaluate(&Col::zeros(2), false).unwrap();
        assert_eq!(v.value, -6.0);
        assert!(v.gradient.iter().all(|g| g.abs() < 1e-15));
        // Derivatives against differences, with an elongated well.
        let o = GaussWells {
            wells: GaussWells::parse_wells("0,0,1,0.4,0.9;1,0.5,0.7,0.6").unwrap(),
            confine: 0.05,
            energy_scale: 0.5,
        };
        let x = Col::from_fn(2, |i| 0.3 - 0.4 * i as f64);
        let v = o.evaluate(&x, true).unwrap();
        let h = 1e-6;
        for k in 0..2 {
            let mut xp = x.clone();
            xp[k] += h;
            let mut xm = x.clone();
            xm[k] -= h;
            let (p, m) = (
                o.evaluate(&xp, false).unwrap(),
                o.evaluate(&xm, false).unwrap(),
            );
            assert!(((p.value - m.value) / (2.0 * h) - v.gradient[k]).abs() < 1e-8);
            for j in 0..2 {
                let fd = (p.gradient[j] - m.gradient[j]) / (2.0 * h);
                assert!((fd - v.hessian.as_ref().unwrap()[(j, k)]).abs() < 1e-6);
            }
        }
        assert!(o.evaluate(&Col::zeros(3), false).is_err());
    }

    #[test]
    fn derivatives_match_differences_and_dimensions_are_checked() {
        let h = 1e-6;
        for model in Model::ALL {
            let n = model.dimension().unwrap_or(5);
            let o = ModelObjective {
                model,
                energy_scale: 0.5,
            };
            let x = Col::from_fn(n, |i| 0.3 + 0.17 * i as f64);
            let v = o.evaluate(&x, true).unwrap();
            let hess = v.hessian.clone().unwrap();
            for k in 0..n {
                let mut xp = x.clone();
                xp[k] += h;
                let mut xm = x.clone();
                xm[k] -= h;
                let (p, m) = (
                    o.evaluate(&xp, false).unwrap(),
                    o.evaluate(&xm, false).unwrap(),
                );
                let fd = (p.value - m.value) / (2.0 * h);
                assert!(
                    (fd - v.gradient[k]).abs() < 1e-6 * (1.0 + fd.abs()),
                    "{}",
                    model.name()
                );
                for j in 0..n {
                    let fd = (p.gradient[j] - m.gradient[j]) / (2.0 * h);
                    assert!(
                        (fd - hess[(j, k)]).abs() < 1e-5 * (1.0 + fd.abs()),
                        "{} {j} {k}",
                        model.name()
                    );
                }
            }
        }
        assert!(ModelObjective::new(Model::Himmelblau)
            .evaluate(&Col::zeros(3), false)
            .is_err());
        assert!(ModelObjective::new(Model::Rosenbrock)
            .evaluate(&Col::zeros(1), false)
            .is_err());
        assert!(ModelObjective::new(Model::StyblinskiTang)
            .evaluate(&Col::zeros(0), false)
            .is_err());
    }
}

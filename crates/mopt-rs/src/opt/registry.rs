//! Resolution of `-opt` method strings into step generators, Hessian updaters, and enhancers.
//!
//! Reproduces MultiOptPy's `CalculateMoveVector.initialization`:
//! 1. exact special names (`ranger`, `adam`, ...),
//! 2. quasi-Newton families `<prefix>rsirfo_<updater>` / `rsprfo_<updater>` (the updater part is
//!    required; e.g. plain `rsirfo` is not a quasi-Newton key),
//! 3. first-order optimizers by substring (`fire`, `lbfgs`, ...),
//! 4. conjugate gradients,
//! 5. FIRE as the fallback for unknown names (reported as a warning).
//!
//! Enhancers are enabled by substrings of the same method string (`lars`, `gdiis`, ...).
//! Everything is table-driven; new methods are added with the `register_*` functions.
//!
//! MultiOptPy: `optimizer.py:CalculateMoveVector.initialization`.
//!
//! This file is part of mopt-rs.
//! Copyright (C) 2023-2026 ss0832
//! SPDX-License-Identifier: GPL-3.0-or-later

use std::sync::Arc;

use super::enhance::adiis::Adiis;
use super::enhance::c2diis::C2Diis;
use super::enhance::component_wise_scaling::ComponentWiseScaling;
use super::enhance::coordinate_locking::CoordinateLocking;
use super::enhance::ediis::Ediis;
use super::enhance::gan_step::GanStep;
use super::enhance::gdiis::Gdiis;
use super::enhance::gediis::Gediis;
use super::enhance::geodesic_step::GeodesicStep;
use super::enhance::gpr_step::GprStep;
use super::enhance::kdiis::Kdiis;
use super::enhance::lars::Lars;
use super::enhance::linesearch::LineSearch;
use super::enhance::lookahead::Lookahead;
use super::enhance::perturbation::Perturbation;
use super::enhance::rl_step::RlStep;
use super::enhance::trim::Trim;
use super::enhance::StepEnhancer;
use super::step::abc_fire::AbcFire;
use super::step::adabelief::AdaBelief;
use super::step::adam::Adam;
use super::step::ccqn::{Ccqn, CcqnAxis, CcqnSettings, SaddleStep};
use super::step::conjugate_gradient::{CgParams, CgVariant, ConjugateGradient};
use super::step::dimer::{DimerStep, DimerStepSettings};
use super::step::eve::Eve;
use super::step::fire::Fire;
use super::step::fire2::Fire2;
use super::step::gpmin::GpMin;
use super::step::gradient_descent::{GradientDescent, MassWeightedGradientDescent};
use super::step::hisd::{ReflectedDirections, ReflectedGradient};
use super::step::lbfgs::Lbfgs;
use super::step::mf_rsirfo::MfRsirfo;
use super::step::mode_following::ModeFollowingSettings;
use super::step::newton::Newton;
use super::step::prodigy::Prodigy;
use super::step::radam::Radam;
use super::step::rsirfo::{Rsirfo, RsirfoOptions, RsirfoTrust};
use super::step::rsprfo::{Rsprfo, RsprfoParams};
use super::step::tr_lbfgs::TrLbfgs;
use super::step::StepGenerator;
use super::trust::{OuterTrustRadius, TrustSettings};
use super::update::{BlockSettings, HessianUpdater, UpdaterRegistry};

/// The pairs that a block update of an optimizer imposes at once where the name of the method
/// does not say (`:pairsN`): one, as MultiOptPy's block updates do in effect (they empty their
/// history after every update). Up to 2.2.1 four; one pair took fewer iterations and found as
/// many or more transition states on molecules and in periodic cells (benchmarks.md, "Pairs of
/// the block updates of RS-I-RFO"). The chains of `nebmain` and the IRC keep their own sizes.
pub const OPTIMIZER_BLOCK_PAIRS: usize = 1;

/// `updater` (made for `method`) with [`OPTIMIZER_BLOCK_PAIRS`] where it is a block update and the
/// method names no number of pairs.
pub fn with_optimizer_pairs(
    method: &str,
    mut updater: Box<dyn HessianUpdater>,
) -> MoptResult<Box<dyn HessianUpdater>> {
    let given = BlockSettings::from_method(method)?;
    if updater.name().starts_with("block_") && given.pairs.is_none() {
        updater.set_block(&BlockSettings {
            pairs: Some(OPTIMIZER_BLOCK_PAIRS),
            ..given
        })?;
    }
    Ok(updater)
}
use crate::error::{MoptError, MoptResult};

/// The method of a minimization when none is named (no `-opt`): the restricted-step
/// rational function method with the block FSB update.
pub const DEFAULT_MINIMIZER: &str = "rsirfo_block_fsb";
/// The method of a saddle-point search (`-order 1` and above) when none is named: the
/// same step with the block Bofill update, which does not keep the Hessian positive
/// definite.
pub const DEFAULT_SADDLE_METHOD: &str = "rsirfo_block_bofill";

/// The methods used when none is named, by the order of the stationary point that is
/// looked for. MultiOptPy's default is `FIRELARS` for either, which can be named.
pub fn default_methods(saddle_order: usize) -> Vec<String> {
    let method = if saddle_order == 0 {
        DEFAULT_MINIMIZER
    } else {
        DEFAULT_SADDLE_METHOD
    };
    vec![method.to_string()]
}

/// Whether one of `methods` is CCQN, which searches for a saddle point by itself.
pub fn uses_ccqn<S: AsRef<str>>(methods: &[S]) -> bool {
    methods
        .iter()
        .any(|m| m.as_ref().to_ascii_lowercase().contains("ccqn"))
}

/// Options available to factories.
#[derive(Debug, Clone)]
pub struct MethodContext {
    /// Saddle order of the search.
    pub saddle_order: usize,
    /// Trust-radius settings.
    pub trust: TrustSettings,
    /// CCQN settings (reaction-coordinate axis and parameters); without them the `ccqn*` methods
    /// take the lowest mode of the Hessian as the axis.
    pub ccqn: Option<Arc<CcqnSettings>>,
}

/// Factory of a step generator from the full method string.
pub type GeneratorFactory =
    Arc<dyn Fn(&str, &MethodContext) -> MoptResult<Box<dyn StepGenerator>> + Send + Sync>;

/// Factory of an enhancer.
pub type EnhancerFactory =
    Arc<dyn Fn(&MethodContext) -> MoptResult<Box<dyn StepEnhancer>> + Send + Sync>;

/// How a generator entry matches a method string.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum MethodMatch {
    /// Lower-cased method string equals the key.
    Exact(String),
    /// Method string contains `family + updater_key` for a registered updater key.
    QuasiNewton(String),
    /// Method string contains the key.
    Contains(String),
}

struct GeneratorEntry {
    matcher: MethodMatch,
    uses_hessian: bool,
    factory: GeneratorFactory,
    /// Hessian updater used when the method string names none.
    default_updater: Option<&'static str>,
    /// Enhancers switched on by the name itself (MultiOptPy's `specific_cases`).
    forced_enhancers: &'static [&'static str],
}

/// Factory of a generator that needs neither the method string nor the context.
fn simple<G: StepGenerator + Default + 'static>() -> GeneratorFactory {
    Arc::new(|_: &str, _: &MethodContext| Ok(Box::new(G::default()) as Box<dyn StepGenerator>))
}

/// Factory of an enhancer that needs no context.
fn simple_enhancer<E: StepEnhancer + Default + 'static>() -> EnhancerFactory {
    Arc::new(|_: &MethodContext| Ok(Box::new(E::default()) as Box<dyn StepEnhancer>))
}

struct EnhancerEntry {
    key: String,
    excludes: Vec<String>,
    hessian_only: bool,
    factory: EnhancerFactory,
}

/// Resolved method.
pub struct ResolvedMethod {
    /// The method string as given.
    pub method: String,
    /// Base step generator.
    pub generator: Box<dyn StepGenerator>,
    /// Enhancers in application order.
    pub enhancers: Vec<Box<dyn StepEnhancer>>,
    /// Hessian updater (for Hessian-based generators).
    pub updater: Option<Box<dyn HessianUpdater>>,
    /// Non-fatal notes (e.g. fallback to FIRE).
    pub warnings: Vec<String>,
}

impl ResolvedMethod {
    /// Continue at the requested index after a mode-kill displacement.
    pub(super) fn mode_kill_hisd(retained: &[faer::Col<f64>]) -> MoptResult<Self> {
        let mut generator = ReflectedGradient::for_mode_kill(retained.len());
        let updater = if retained.is_empty() {
            None
        } else {
            if !generator.seed_followed_modes(retained) {
                return Err(MoptError::config(
                    "HiSD mode kill has no independent direction to retain",
                ));
            }
            Some(with_optimizer_pairs(
                "block_bofill",
                UpdaterRegistry::default().resolve("block_bofill")?,
            )?)
        };
        Ok(Self {
            method: "hisd".into(),
            generator: Box::new(generator),
            enhancers: Vec::new(),
            updater,
            warnings: Vec::new(),
        })
    }
}

/// Quasi-Newton updater keys in MultiOptPy's mapping order, and `ts_bfgs` (Bofill's TS-BFGS,
/// the update of Sella; new in mopt-rs 2.2.0).
const QN_UPDATER_KEYS: [&str; 26] = [
    "ts_bfgs",
    "bfgs_dd",
    "bfgs",
    "block_bfgs_dd",
    "block_bfgs",
    "fsb_dd",
    "fsb",
    "block_fsb_dd",
    "block_fsb_weighted",
    "block_fsb",
    "block_cfd_fsb_dd",
    "block_cfd_fsb_weighted",
    "block_cfd_fsb",
    "cfd_fsb_dd",
    "cfd_fsb",
    "bofill",
    "block_bofill_weighted",
    "block_bofill",
    "block_cfd_bofill_weighted",
    "block_cfd_bofill",
    "cfd_bofill",
    "pcfd_bofill",
    "msp",
    "sr1",
    "psb",
    "flowchart",
];

/// Table of step generators, enhancers, and updaters.
pub struct MethodRegistry {
    generators: Vec<GeneratorEntry>,
    enhancers: Vec<EnhancerEntry>,
    /// Hessian updaters.
    pub updaters: UpdaterRegistry,
}

impl Default for MethodRegistry {
    fn default() -> Self {
        let mut reg = Self {
            generators: Vec::new(),
            enhancers: Vec::new(),
            updaters: UpdaterRegistry::default(),
        };
        reg.install_defaults();
        reg
    }
}

impl MethodRegistry {
    fn push_generator(
        &mut self,
        matcher: MethodMatch,
        uses_hessian: bool,
        factory: GeneratorFactory,
    ) {
        self.generators.push(GeneratorEntry {
            matcher,
            uses_hessian,
            factory,
            default_updater: None,
            forced_enhancers: &[],
        });
    }

    fn push_enhancer(
        &mut self,
        key: &str,
        excludes: &[&str],
        hessian_only: bool,
        factory: EnhancerFactory,
    ) {
        self.enhancers.push(EnhancerEntry {
            key: key.to_string(),
            excludes: excludes.iter().map(|s| s.to_string()).collect(),
            hessian_only,
            factory,
        });
    }

    fn install_defaults(&mut self) {
        use MethodMatch::{Contains, Exact, QuasiNewton};
        // CCQN (Wu and Wang 2025): `ccqn` uses RS-P-RFO in the saddle region, `ccqn_rsirfo`
        // RS-I-RFO; TS-BFGS unless another updater is named (e.g. `ccqn_block_bofill`). Listed
        // first so that `ccqn_rsirfo_<updater>` is not taken for an RS-I-RFO method.
        self.generators.push(GeneratorEntry {
            matcher: Contains("ccqn".into()),
            uses_hessian: true,
            factory: Arc::new(|m: &str, ctx: &MethodContext| {
                let mut settings = ctx
                    .ccqn
                    .as_deref()
                    .cloned()
                    .unwrap_or_else(|| CcqnSettings::new(CcqnAxis::LowestMode));
                settings.saddle_step = if m.to_ascii_lowercase().contains("rsirfo") {
                    SaddleStep::RsIrfo
                } else {
                    SaddleStep::RsPrfo
                };
                // -tr / -mintr bound the saddle-phase radius.
                if let Some(max) = ctx.trust.max {
                    settings.trust.max = max.value();
                    settings.trust.initial = settings.trust.initial.min(max.value());
                    settings.trust.min = settings.trust.min.min(settings.trust.initial);
                }
                let rsirfo = RsirfoTrust::for_saddle_order(
                    ctx.saddle_order.max(1),
                    ctx.trust.max.map(|q| q.value()),
                    Some(ctx.trust.min.value()),
                );
                Ok(Box::new(Ccqn::new(settings, rsirfo)?) as Box<dyn StepGenerator>)
            }),
            default_updater: Some("ts_bfgs"),
            forced_enhancers: &[],
        });
        // High-index saddle dynamics with the optimizer's Hessian (`-order k`; mopt-rs, not
        // in MultiOptPy): `hisd` follows eigenvectors, `ggad` the deflated flows of Quapp and
        // Bofill. The block Bofill update unless another is named (`hisd_bofill`).
        for (key, directions) in [
            ("hisd", ReflectedDirections::Hisd),
            ("ggad", ReflectedDirections::Ggad),
        ] {
            self.generators.push(GeneratorEntry {
                matcher: Contains(key.into()),
                uses_hessian: true,
                factory: Arc::new(move |_: &str, _: &MethodContext| {
                    Ok(Box::new(ReflectedGradient::new(directions)) as Box<dyn StepGenerator>)
                }),
                default_updater: Some("block_bofill"),
                forced_enhancers: &[],
            });
        }
        // The dimer method (`-order 1`; mopt-rs, not in MultiOptPy as an optimization method).
        self.generators.push(GeneratorEntry {
            matcher: Contains("dimer".into()),
            uses_hessian: false,
            factory: Arc::new(|m: &str, ctx: &MethodContext| {
                let mut settings = DimerStepSettings::from_method(m)?;
                if let Some(max) = ctx.trust.max {
                    settings.max_step = max.value();
                }
                Ok(Box::new(DimerStep::new(settings)) as Box<dyn StepGenerator>)
            }),
            default_updater: None,
            forced_enhancers: &[],
        });
        // MultiOptPy's `specific_cases`: exact names; `ranger` and `adam` imply Lookahead.
        // (LARS and Lookahead named in the string are found by the enhancer keys.)
        for (name, factory, forced) in [
            ("ranger", simple::<Radam>(), &["lookahead"][..]),
            ("rangerlars", simple::<Radam>(), &["lookahead"]),
            ("adam", simple::<Adam>(), &["lookahead"]),
            ("adamlars", simple::<Adam>(), &[]),
            ("adamlookahead", simple::<Adam>(), &[]),
            ("adamlookaheadlars", simple::<Adam>(), &[]),
        ] {
            self.generators.push(GeneratorEntry {
                matcher: Exact(name.into()),
                uses_hessian: false,
                factory,
                default_updater: None,
                forced_enhancers: forced,
            });
        }
        // Quasi-Newton families in MultiOptPy's mapping order.
        // Mode-following RS-I-RFO: `mw` = mass-weighted overlaps, `s` = static references;
        // the options after `:` are read from the method string.
        for fam in ["mwsmf_rsirfo_", "mwmf_rsirfo_", "smf_rsirfo_", "mf_rsirfo_"] {
            self.push_generator(
                QuasiNewton(fam.into()),
                true,
                Arc::new(|m: &str, ctx: &MethodContext| {
                    let trust = RsirfoTrust::for_saddle_order(
                        ctx.saddle_order,
                        ctx.trust.max.map(|q| q.value()),
                        Some(ctx.trust.min.value()),
                    );
                    let settings = ModeFollowingSettings::from_method(m)?;
                    Ok(Box::new(MfRsirfo::new(trust, ctx.saddle_order, settings))
                        as Box<dyn StepGenerator>)
                }),
            );
        }
        // RS-I-RFO with its options after `:` (trust rule, refinement of the lowest modes).
        let rsirfo: GeneratorFactory = Arc::new(|m: &str, ctx: &MethodContext| {
            let options = RsirfoOptions::from_method(m)?;
            let user_max = ctx.trust.max.map(|q| q.value());
            Ok(Box::new(
                Rsirfo::new(
                    RsirfoTrust::for_saddle_order(
                        ctx.saddle_order,
                        user_max,
                        Some(ctx.trust.min.value()),
                    )
                    .with_rule(options.trust, user_max, ctx.saddle_order),
                )
                .with_lowest_mode_refinement(options.refinement)
                .with_steps(options.reject, options.molecular_frames),
            ) as Box<dyn StepGenerator>)
        });
        // Constraints are applied by the state machine for every method, so constrained
        // RS-I-RFO is RS-I-RFO.
        self.push_generator(QuasiNewton("crsirfo_".into()), true, rsirfo.clone());
        self.push_generator(QuasiNewton("rsirfo_".into()), true, rsirfo);
        self.push_generator(
            QuasiNewton("rsprfo_".into()),
            true,
            Arc::new(|_: &str, ctx: &MethodContext| {
                Ok(Box::new(Rsprfo::new(RsprfoParams::for_saddle_order(
                    ctx.saddle_order,
                    ctx.trust.max.map(|q| q.value()),
                    Some(ctx.trust.min.value()),
                ))) as Box<dyn StepGenerator>)
            }),
        );
        // Newton steps (not reachable in MultiOptPy): `mnewton_<updater>` updates its Hessian
        // from exponentially averaged points and gradients.
        let updaters = self.updaters.clone();
        self.push_generator(
            QuasiNewton("mnewton_".into()),
            true,
            Arc::new(move |m: &str, _: &MethodContext| {
                let updater = with_optimizer_pairs(m, updaters.resolve(m)?)?;
                Ok(Box::new(Newton::with_momentum(0.5, 0.5, updater)) as Box<dyn StepGenerator>)
            }),
        );
        self.push_generator(QuasiNewton("newton_".into()), true, simple::<Newton>());
        // First-order methods in the order of MultiOptPy's `optimizer_mapping`.
        for (key, factory) in [
            ("adabelief", simple::<AdaBelief>()),
            ("radam", simple::<Radam>()),
            ("eve", simple::<Eve>()),
            ("prodigy", simple::<Prodigy>()),
            ("abcfire", simple::<AbcFire>()),
            ("fire2", simple::<Fire2>()),
            ("fire", simple::<Fire>()),
            ("mwgradientdescent", simple::<MassWeightedGradientDescent>()),
            ("gradientdescent", simple::<GradientDescent>()),
            ("steepest_descent", simple::<GradientDescent>()),
        ] {
            self.push_generator(Contains(key.into()), false, factory);
        }
        self.push_generator(Contains("gpmin".into()), false, simple::<GpMin>());
        self.push_generator(Contains("tr_lbfgs".into()), false, simple::<TrLbfgs>());
        self.push_generator(Contains("lbfgs".into()), false, simple::<Lbfgs>());
        // Conjugate gradients: the variant is read from the method string (`cg` alone is
        // Polak-Ribiere).
        self.push_generator(
            Contains("cg".into()),
            false,
            Arc::new(|m: &str, _: &MethodContext| {
                let params = CgParams::new(CgVariant::from_method(m));
                Ok(Box::new(ConjugateGradient::new(params)) as Box<dyn StepGenerator>)
            }),
        );

        // Enhancers in MultiOptPy's application order.
        self.push_enhancer("lars", &[], false, simple_enhancer::<Lars>());
        self.push_enhancer("lookahead", &[], false, simple_enhancer::<Lookahead>());
        self.push_enhancer("linesearch", &[], false, simple_enhancer::<LineSearch>());
        // `gediis` contains `ediis`: MultiOptPy then uses GEDIIS only.
        self.push_enhancer("ediis", &["gediis"], false, simple_enhancer::<Ediis>());
        self.push_enhancer("gdiis", &[], false, simple_enhancer::<Gdiis>());
        self.push_enhancer("c2diis", &[], false, simple_enhancer::<C2Diis>());
        self.push_enhancer("adiis", &[], false, simple_enhancer::<Adiis>());
        self.push_enhancer("kdiis", &[], false, simple_enhancer::<Kdiis>());
        self.push_enhancer("gediis", &[], false, simple_enhancer::<Gediis>());
        self.push_enhancer(
            "coordinate_locking",
            &[],
            false,
            simple_enhancer::<CoordinateLocking>(),
        );
        self.push_enhancer(
            "component_wise_scaling",
            &[],
            false,
            simple_enhancer::<ComponentWiseScaling>(),
        );
        self.push_enhancer("gpr_step", &[], false, simple_enhancer::<GprStep>());
        self.push_enhancer("gan_step", &[], false, simple_enhancer::<GanStep>());
        self.push_enhancer("rl_step", &[], false, simple_enhancer::<RlStep>());
        self.push_enhancer(
            "geodesic_step",
            &[],
            false,
            simple_enhancer::<GeodesicStep>(),
        );
        // Not selectable in MultiOptPy (its class is never called): thermal noise at 298.15 K,
        // annealed.
        self.push_enhancer(
            "perturbation",
            &[],
            false,
            simple_enhancer::<Perturbation>(),
        );
        // TRIM applies to Hessian-based methods only; its radius is the optimizer's.
        self.push_enhancer(
            "trim",
            &[],
            true,
            Arc::new(|ctx: &MethodContext| {
                let radius = OuterTrustRadius::new(ctx.trust, ctx.saddle_order, false).radius();
                Ok(Box::new(Trim::new(radius.value())) as Box<dyn StepEnhancer>)
            }),
        );
    }

    /// Register a step generator under an exact (case-insensitive) name, with top priority.
    pub fn register_generator(
        &mut self,
        name: &str,
        uses_hessian: bool,
        factory: GeneratorFactory,
    ) {
        self.generators.insert(
            0,
            GeneratorEntry {
                matcher: MethodMatch::Exact(name.to_ascii_lowercase()),
                uses_hessian,
                factory,
                default_updater: None,
                forced_enhancers: &[],
            },
        );
    }

    /// Register (or replace) an enhancer triggered by `key` appearing in the method string.
    pub fn register_enhancer(&mut self, key: &str, factory: EnhancerFactory) {
        let key = key.to_ascii_lowercase();
        if let Some(e) = self.enhancers.iter_mut().find(|e| e.key == key) {
            e.factory = factory;
        } else {
            self.push_enhancer(&key, &[], false, factory);
        }
    }

    /// The methods there are, as text for `-opt list`: the quasi-Newton families with the
    /// Hessian updates they are combined with, the methods named exactly, those found by a
    /// part of the name, and the enhancers, each in the order in which a name is matched. The
    /// list is read from the tables of this registry, so a method registered later is in it.
    ///
    /// MultiOptPy: no counterpart (its help names a few methods; new in mopt-rs 2.2.0).
    pub fn describe(&self) -> String {
        fn wrapped(out: &mut String, names: &[&str]) {
            let mut line = String::from("   ");
            for name in names {
                if line.len() + 1 + name.len() > 96 {
                    out.push_str(&line);
                    out.push('\n');
                    line = String::from("   ");
                }
                line.push(' ');
                line.push_str(name);
            }
            if line.trim().is_empty() {
                line.push_str(" (none)");
            }
            out.push_str(&line);
            out.push('\n');
        }
        let mut families = Vec::new();
        let mut exact = Vec::new();
        let mut contains = Vec::new();
        for e in &self.generators {
            match &e.matcher {
                MethodMatch::QuasiNewton(k) => families.push(k.as_str()),
                MethodMatch::Exact(k) => exact.push(k.as_str()),
                MethodMatch::Contains(k) => contains.push(k.as_str()),
            }
        }
        let enhancers: Vec<&str> = self.enhancers.iter().map(|e| e.key.as_str()).collect();
        let mut out = String::new();
        out.push_str("optimization methods (-opt NAME [NAME])\n\n");
        out.push_str(&format!(
            "without -opt: {DEFAULT_MINIMIZER} for a minimum,\n             \
             {DEFAULT_SADDLE_METHOD} for a saddle point (-order 1 and above)\n\n"
        ));
        out.push_str(
            "quasi-Newton methods: a family followed by a Hessian update, such as \
             rsirfo_block_fsb\n  families:\n",
        );
        wrapped(&mut out, &families);
        out.push_str("  Hessian updates:\n");
        wrapped(&mut out, &QN_UPDATER_KEYS);
        out.push_str(
            "  options of rsirfo_ and crsirfo_ after ':' (rsirfo_block_bofill:sella:davidson):\n    \
             multioptpy (the default trust radius), sella (the trust radius of Sella),\n    \
             davidson (lowest modes refined from gradients at displaced structures),\n    \
             noreject (no step is taken back), fixedframe (the steps and updates of several\n    \
             molecules in the frame of space)\n  \
             options of the block updates after ':' (rsirfo_block_fsb:pairs2:window12):\n    \
             pairsN (pairs imposed at once), windowN (latest pairs kept), independenceX (sine\n    \
             of the smallest angle between their steps), unscaled (the pairs as they are)\n  \
             options of dimer after ':' (dimer:step0.2:rotations4):\n    \
             stepX (largest step, Bohr), separationX (of the two points, Bohr), rotationsN and\n    \
             firstN (rotations at most, and at the first structure), angleX (degrees; a smaller\n    \
             rotation is the last one), memoryN (pairs of the L-BFGS steps)\n",
        );
        out.push_str("\nmethods named exactly:\n");
        wrapped(&mut out, &exact);
        out.push_str("\nmethods found by a part of the name (the first of these in the name):\n");
        wrapped(&mut out, &contains);
        out.push_str(
            "\nenhancers, added by a part of the name to the method (firelars is fire with \
             lars):\n",
        );
        wrapped(&mut out, &enhancers);
        out.push_str(
            "\nnames are not case-sensitive; a name that matches nothing runs FIRE and says so.\n\
             Two names (a first-order method and a quasi-Newton method) switch to the second\n\
             once the gradient is small.\n",
        );
        out
    }

    fn matches(&self, matcher: &MethodMatch, lower: &str) -> bool {
        match matcher {
            MethodMatch::Exact(k) => lower == k,
            MethodMatch::Contains(k) => lower.contains(k.as_str()),
            MethodMatch::QuasiNewton(fam) => QN_UPDATER_KEYS
                .iter()
                .any(|u| lower.contains(&format!("{fam}{u}"))),
        }
    }

    /// Resolve one method string.
    pub fn resolve(&self, method: &str, ctx: &MethodContext) -> MoptResult<ResolvedMethod> {
        let lower = method.to_ascii_lowercase();
        let mut warnings = Vec::new();
        let entry = self
            .generators
            .iter()
            .find(|e| self.matches(&e.matcher, &lower));
        let forced = entry.map_or(&[][..], |e| e.forced_enhancers);
        let (generator, uses_hessian, default_updater) = match entry {
            Some(e) => ((e.factory)(method, ctx)?, e.uses_hessian, e.default_updater),
            None => {
                warnings.push(format!(
                    "This method is not implemented: {method}. Thus, Default method (FIRE) is used."
                ));
                (
                    Box::new(Fire::default()) as Box<dyn StepGenerator>,
                    false,
                    None,
                )
            }
        };
        let mut enhancers = Vec::new();
        for e in &self.enhancers {
            let hit = forced.contains(&e.key.as_str())
                || (lower.contains(e.key.as_str())
                    && !e.excludes.iter().any(|x| lower.contains(x.as_str())));
            if hit && (!e.hessian_only || uses_hessian) {
                enhancers.push((e.factory)(ctx)?);
            }
        }
        let updater = match (uses_hessian, default_updater) {
            (false, _) => None,
            (true, Some(d)) => Some(with_optimizer_pairs(
                method,
                self.updaters.resolve_or(method, d)?,
            )?),
            (true, None) => Some(with_optimizer_pairs(
                method,
                self.updaters.resolve(method)?,
            )?),
        };
        if let Some(u) = updater.as_ref().filter(|u| {
            ctx.saddle_order > 0
                && !u.learns_saddle_curvature()
                && !generator.learns_negative_curvature()
        }) {
            // BFGS, FSB, flowchart and their block forms: the BFGS term keeps the curvature
            // positive.
            warnings.push(format!(
                "The Hessian update '{}' keeps the curvature positive and is meant for \
                 minimizations. For a saddle search use bofill, msp, sr1, psb, or block_bofill.",
                u.name()
            ));
        }
        Ok(ResolvedMethod {
            method: method.to_string(),
            generator,
            enhancers,
            updater,
            warnings,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ctx() -> MethodContext {
        MethodContext {
            saddle_order: 0,
            trust: TrustSettings::default(),
            ccqn: None,
        }
    }

    #[test]
    fn ccqn_variants_and_updaters() {
        use faer::Col;
        let reg = MethodRegistry::default();
        let mut c = ctx();
        c.saddle_order = 1;
        assert!(reg
            .resolve("ccqn", &c)
            .unwrap()
            .generator
            .needs_starting_curvature());
        c.ccqn = Some(Arc::new(CcqnSettings::new(CcqnAxis::Direction(
            Col::from_fn(3, |i| [1.0, 0.0, 0.0][i]),
        ))));
        let name = |m: &str| {
            let r = reg.resolve(m, &c).unwrap();
            assert!(!r.generator.needs_starting_curvature(), "an axis is given");
            (
                r.generator.name().to_string(),
                r.updater.unwrap().name().to_string(),
            )
        };
        assert_eq!(name("ccqn"), ("ccqn".into(), "ts_bfgs".into()));
        assert_eq!(
            name("ccqn_rsirfo"),
            ("ccqn_rsirfo".into(), "ts_bfgs".into())
        );
        assert_eq!(
            name("ccqn_block_bofill"),
            ("ccqn".into(), "block_bofill".into())
        );
        assert_eq!(
            name("ccqn_rsirfo_block_bofill"),
            ("ccqn_rsirfo".into(), "block_bofill".into())
        );
    }

    #[test]
    fn default_firelars_and_quasi_newton() {
        let reg = MethodRegistry::default();
        let m = reg.resolve("FIRELARS", &ctx()).unwrap();
        assert_eq!(m.generator.name(), "fire");
        assert_eq!(m.enhancers.len(), 1);
        assert!(m.updater.is_none());

        let m = reg.resolve("rsirfo_block_fsb", &ctx()).unwrap();
        assert_eq!(m.generator.name(), "rsirfo");
        assert_eq!(m.updater.as_ref().unwrap().name(), "block_fsb");

        let m = reg.resolve("lbfgs", &ctx()).unwrap();
        assert_eq!(m.generator.name(), "lbfgs");
    }

    #[test]
    fn the_block_updates_of_the_optimizers_impose_one_pair() {
        use faer::{Col, Mat};
        let reg = MethodRegistry::default();
        let saddle = MethodContext {
            saddle_order: 1,
            ..ctx()
        };
        // Four steps on a quadratic surface of six variables with one negative curvature.
        let a = Mat::from_fn(6, 6, |i, j| {
            if i == j {
                [-0.3, 0.5, 0.8, 1.1, 1.6, 2.0][i]
            } else {
                0.05 / (1.0 + (i + j) as f64)
            }
        });
        let steps: Vec<Col<f64>> = (0..4)
            .map(|k| {
                Col::from_fn(6, |i| {
                    if i == k {
                        0.1
                    } else {
                        0.01 * (i + 2 * k) as f64
                    }
                })
            })
            .collect();
        let updated = |method: &str| {
            let mut up = reg.resolve(method, &saddle).unwrap().updater.unwrap();
            let mut b = Mat::<f64>::identity(6, 6);
            for s in &steps {
                let y = &a * s;
                b += up.correction(&b, s, &y).unwrap();
            }
            b
        };
        let gap = |x: &Mat<f64>, y: &Mat<f64>| {
            (0..6)
                .flat_map(|i| (0..6).map(move |j| (i, j)))
                .map(|(i, j)| (x[(i, j)] - y[(i, j)]).abs())
                .fold(0.0, f64::max)
        };
        for (block, single) in [
            ("rsirfo_block_bofill", "rsirfo_bofill"),
            ("rsirfo_block_fsb", "rsirfo_fsb"),
        ] {
            // The block update with one pair is the update of one pair (rounding apart) ...
            let one = updated(block);
            assert!(gap(&one, &updated(single)) < 1e-12, "{block}");
            assert!(gap(&one, &updated(&format!("{block}:pairs1"))) == 0.0);
            // ... and `:pairs4` is that of 2.2.1, which imposes the last four.
            let four = updated(&format!("{block}:pairs4"));
            assert!(gap(&four, &one) > 1e-3, "{block}");
            for s in &steps {
                let r = &four * s - &a * s;
                assert!(r.norm_l2() < 1e-9, "{block}");
            }
        }
    }

    #[test]
    fn the_sizes_of_a_block_update_belong_to_block_updates() {
        let reg = MethodRegistry::default();
        for method in [
            "rsirfo_block_fsb:pairs2:window12:independence0.5",
            "crsirfo_block_bofill:pairs=1:sella",
            "mwmf_rsirfo_block_fsb:1:ema0.5:window20",
            "rsprfo_block_bofill:pairs3",
            "newton_block_bfgs:window5:unscaled",
        ] {
            let m = reg.resolve(method, &ctx()).unwrap();
            assert!(
                m.updater.as_ref().unwrap().name().starts_with("block_"),
                "{method}"
            );
            // No part of the options is read as the name of an enhancer.
            assert!(m.enhancers.is_empty() && m.warnings.is_empty(), "{method}");
        }
        for method in [
            "rsirfo_fsb:pairs2",
            "rsirfo_bofill:window4",
            "rsirfo_block_fsb:pairs0",
            "rsirfo_block_fsb:pairs9:window8",
        ] {
            assert!(reg.resolve(method, &ctx()).is_err(), "{method}");
        }
    }

    #[test]
    fn saddle_searches_are_told_when_the_update_is_one_for_minimizations() {
        let reg = MethodRegistry::default();
        let saddle = MethodContext {
            saddle_order: 1,
            ..ctx()
        };
        for method in [
            "rsirfo_fsb",
            "rsirfo_bfgs",
            "rsirfo_block_fsb",
            "rsprfo_block_bfgs",
        ] {
            let m = reg.resolve(method, &saddle).unwrap();
            assert_eq!(m.warnings.len(), 1, "{method}");
            assert!(
                m.warnings[0].contains("meant for minimizations"),
                "{method}"
            );
            assert!(reg.resolve(method, &ctx()).unwrap().warnings.is_empty());
        }
        for method in [
            "rsirfo_bofill",
            "rsirfo_block_bofill",
            "rsirfo_msp",
            "rsprfo_sr1",
        ] {
            assert!(
                reg.resolve(method, &saddle).unwrap().warnings.is_empty(),
                "{method}"
            );
        }
    }

    #[test]
    fn plain_rsirfo_falls_back_to_fire_like_the_reference() {
        let reg = MethodRegistry::default();
        let m = reg.resolve("rsirfo", &ctx()).unwrap();
        assert_eq!(m.generator.name(), "fire");
        assert_eq!(m.warnings.len(), 1);
    }

    #[test]
    fn multioptpy_names_select_the_ported_methods() {
        let reg = MethodRegistry::default();
        let parts = |m: &str| {
            let r = reg.resolve(m, &ctx()).unwrap();
            let enh: Vec<String> = r.enhancers.iter().map(|e| e.name().to_string()).collect();
            (
                r.generator.name().to_string(),
                enh.join("+"),
                r.updater.is_some(),
            )
        };
        let gen = |m: &str| parts(m).0;
        // Exact names of MultiOptPy's `specific_cases`.
        assert_eq!(parts("ranger"), ("radam".into(), "lookahead".into(), false));
        assert_eq!(
            parts("RangerLARS"),
            ("radam".into(), "lars+lookahead".into(), false)
        );
        assert_eq!(parts("adam"), ("adam".into(), "lookahead".into(), false));
        assert_eq!(parts("adamlars"), ("adam".into(), "lars".into(), false));
        assert_eq!(
            parts("adamlookaheadlars"),
            ("adam".into(), "lars+lookahead".into(), false)
        );
        // First-order methods by substring, in MultiOptPy's order of precedence.
        for (m, want) in [
            ("adabelief", "adabelief"),
            ("radam", "radam"),
            ("eve", "eve"),
            ("prodigy", "prodigy"),
            ("abcfire", "abcfire"),
            ("fire2", "fire2"),
            ("FIRE", "fire"),
            ("mwgradientdescent", "mwgradientdescent"),
            ("gradientdescent", "gradientdescent"),
            ("steepest_descent", "gradientdescent"),
            ("gpmin", "gpmin"),
            ("tr_lbfgs", "tr_lbfgs"),
            ("lbfgs", "lbfgs"),
            ("cg", "cg_pr"),
            ("cg_pr", "cg_pr"),
            ("cg_fr", "cg_fr"),
            ("cg_hs", "cg_hs"),
            ("cg_dy", "cg_dy"),
        ] {
            assert_eq!(gen(m), want, "{m}");
        }
        // Quasi-Newton families.
        for (m, want) in [
            ("rsprfo_bofill", "rsprfo"),
            ("crsirfo_bfgs", "rsirfo"),
            ("mf_rsirfo_bofill", "mf_rsirfo"),
            ("smf_rsirfo_fsb", "mf_rsirfo"),
            ("mwmf_rsirfo_block_fsb", "mf_rsirfo"),
            ("mwsmf_rsirfo_msp:1:ema0.5", "mf_rsirfo"),
            ("newton_bfgs", "newton"),
            ("mnewton_fsb", "mnewton"),
        ] {
            let (g, _, updater) = parts(m);
            assert_eq!(g, want, "{m}");
            assert!(updater, "{m}");
        }
        assert!(reg.resolve("mf_rsirfo_bofill:fast", &ctx()).is_err());
        // Enhancers by substring, in MultiOptPy's order of application.
        let all = "rsirfo_bfgs_lars_lookahead_linesearch_ediis_gdiis_c2diis_adiis_kdiis_\
                   coordinate_locking_component_wise_scaling_gpr_step_gan_step_rl_step_\
                   geodesic_step_trim_perturbation";
        assert_eq!(
            parts(all).1,
            "lars+lookahead+linesearch+ediis+gdiis+c2diis+adiis+kdiis+coordinate_locking+\
             component_wise_scaling+gpr_step+gan_step+rl_step+geodesic_step+perturbation+trim"
        );
        // `gediis` replaces `ediis` (but not `gdiis`, which is not a substring of it).
        assert_eq!(parts("lbfgs_gediis").1, "gediis");
        // TRIM only with Hessian-based methods.
        assert_eq!(parts("fire_trim").1, "");
        assert_eq!(parts("rsprfo_bofill_trim").1, "trim");
    }

    #[test]
    fn user_registered_generator_takes_priority() {
        let mut reg = MethodRegistry::default();
        reg.register_generator(
            "my_fire",
            false,
            Arc::new(|_: &str, _: &MethodContext| {
                Ok(Box::new(Fire::default()) as Box<dyn StepGenerator>)
            }),
        );
        assert_eq!(
            reg.resolve("MY_FIRE", &ctx()).unwrap().generator.name(),
            "fire"
        );
    }
}

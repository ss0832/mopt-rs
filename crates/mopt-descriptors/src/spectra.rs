//! Spectra drawn from the numbers a program wrote (mopt-rs itself computes IR intensities, no
//! Raman activities and no shieldings): IR and Raman spectra from the wavenumbers and intensities (or activities) of
//! normal modes, NMR spectra from isotropic shieldings; sticks broadened into a curve, and the
//! curve and sticks as CSV and SVG.
//!
//! - Broadening: every stick of intensity `I` at `x0` becomes `I L(x - x0)` with a line of unit
//!   area and full width at half maximum `w`: Lorentzian `L(d) = (w/2) / (pi (d^2 + (w/2)^2))`
//!   or Gaussian `L(d) = exp(-d^2 / (2 s^2)) / (s sqrt(2 pi))`, `s = w / (2 sqrt(2 ln 2))`. The
//!   curve is in the unit of the intensities per unit of `x`.
//! - IR and Raman: the wavenumbers times a scale factor (the empirical scaling of harmonic
//!   frequencies, e.g. J. P. Merrick, D. Moran, L. Radom, J. Phys. Chem. A 2007, 111, 11683,
//!   DOI: 10.1021/jp073974n); imaginary modes are left out.
//! - NMR: the chemical shift of an atom is `delta = sigma_ref - sigma` with the isotropic
//!   shielding `sigma` and the shielding `sigma_ref` of the reference (for example the mean
//!   shielding of the nuclei of tetramethylsilane at the same level), the first-order
//!   approximation for small shieldings (the exact relation divides by `1 - sigma_ref`); atoms of
//!   one class (equivalent by the bond graph; the classes are given) make one peak at their mean
//!   shift with the number of atoms as its intensity. Couplings are not drawn.
//!
//! MultiOptPy: no counterpart (new in mopt-rs).
//!
//! This file is part of mopt-rs.
//! Copyright (C) 2023-2026 ss0832
//! SPDX-License-Identifier: GPL-3.0-or-later

use core::fmt::Write as _;

use crate::error::{DescriptorError, Result};
use crate::wavefunction::Modes;

/// The shape of a line.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Shape {
    /// Lorentzian.
    Lorentzian,
    /// Gaussian.
    Gaussian,
}

impl Shape {
    /// `lorentzian` or `gaussian`.
    pub fn parse(word: &str) -> Result<Self> {
        match word.trim().to_ascii_lowercase().as_str() {
            "lorentzian" | "lorentz" | "l" => Ok(Self::Lorentzian),
            "gaussian" | "gauss" | "g" => Ok(Self::Gaussian),
            other => Err(DescriptorError::new(format!(
                "the shape '{other}' (lorentzian or gaussian)"
            ))),
        }
    }

    /// The line of unit area and full width `w` at `d` from its centre.
    pub fn value(self, d: f64, w: f64) -> f64 {
        match self {
            Self::Lorentzian => {
                let g = 0.5 * w;
                g / (core::f64::consts::PI * (d * d + g * g))
            }
            Self::Gaussian => {
                let s = w / (2.0 * (2.0 * core::f64::consts::LN_2).sqrt());
                (-d * d / (2.0 * s * s)).exp() / (s * (2.0 * core::f64::consts::PI).sqrt())
            }
        }
    }
}

/// One line of a spectrum.
#[derive(Debug, Clone, PartialEq)]
pub struct Stick {
    /// Its position (cm^-1 or ppm).
    pub position: f64,
    /// Its intensity.
    pub intensity: f64,
    /// The mode it belongs to (from 0), for IR and Raman.
    pub mode: Option<usize>,
    /// The atoms of an NMR peak (from 0).
    pub atoms: Vec<usize>,
}

/// A spectrum: its sticks and the broadened curve.
#[derive(Debug, Clone, PartialEq)]
pub struct Spectrum {
    /// What it is (`IR`, `Raman`, `NMR 1H`, ...).
    pub title: String,
    /// The label of `x`.
    pub x_label: String,
    /// The label of the intensities.
    pub y_label: String,
    /// Drawn with `x` falling from left to right (IR, NMR).
    pub reversed: bool,
    /// The sticks.
    pub sticks: Vec<Stick>,
    /// The points of the curve.
    pub x: Vec<f64>,
    /// The curve.
    pub y: Vec<f64>,
}

/// Settings of the broadening.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Broadening {
    /// The shape of the lines.
    pub shape: Shape,
    /// Their full width at half maximum (the unit of `x`).
    pub width: f64,
    /// The number of points of the curve.
    pub points: usize,
    /// The range of `x`, or automatic.
    pub range: Option<(f64, f64)>,
}

fn curve(sticks: &[Stick], b: &Broadening, lo: f64, hi: f64) -> Result<(Vec<f64>, Vec<f64>)> {
    if !(b.width > 0.0 && b.width.is_finite()) {
        return Err(DescriptorError::new("the width of the lines is positive"));
    }
    let n = b.points.clamp(2, 200_000);
    let (lo, hi) = b.range.unwrap_or((lo, hi));
    if !(hi > lo && lo.is_finite() && hi.is_finite()) {
        return Err(DescriptorError::new("the range of the spectrum is empty"));
    }
    let x: Vec<f64> = (0..n)
        .map(|k| lo + (hi - lo) * k as f64 / (n - 1) as f64)
        .collect();
    let y = x
        .iter()
        .map(|&xi| {
            sticks
                .iter()
                .map(|s| s.intensity * b.shape.value(xi - s.position, b.width))
                .sum()
        })
        .collect();
    Ok((x, y))
}

/// Which intensities of the modes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Vibrational {
    /// IR intensities.
    Ir,
    /// Raman activities.
    Raman,
}

/// The IR or Raman spectrum of `modes`, the wavenumbers times `scale` (module documentation).
pub fn vibrational(
    modes: &Modes,
    kind: Vibrational,
    scale: f64,
    b: &Broadening,
) -> Result<Spectrum> {
    let (values, title, unit) = match kind {
        Vibrational::Ir => (modes.ir_intensities.as_ref(), "IR", "IR intensity"),
        Vibrational::Raman => (modes.raman_activities.as_ref(), "Raman", "Raman activity"),
    };
    let values = values.ok_or_else(|| {
        DescriptorError::new(format!(
            "the file gives no {} of the modes",
            unit.to_lowercase()
        ))
    })?;
    if values.len() != modes.wavenumbers.len() {
        return Err(DescriptorError::new(
            "intensities of another number of modes",
        ));
    }
    if !(scale > 0.0 && scale.is_finite()) {
        return Err(DescriptorError::new("the scale factor is positive"));
    }
    let sticks: Vec<Stick> = modes
        .wavenumbers
        .iter()
        .zip(values)
        .enumerate()
        .filter(|(_, (w, _))| **w > 0.0)
        .map(|(k, (w, i))| Stick {
            position: w * scale,
            intensity: *i,
            mode: Some(k),
            atoms: Vec::new(),
        })
        .collect();
    if sticks.is_empty() {
        return Err(DescriptorError::new("no real modes"));
    }
    let top = sticks.iter().map(|s| s.position).fold(0.0, f64::max);
    let hi = ((top * 1.1 + 5.0 * b.width) / 100.0).ceil() * 100.0;
    let (x, y) = curve(&sticks, b, 0.0, hi.max(100.0))?;
    Ok(Spectrum {
        title: if (scale - 1.0).abs() > 1e-12 {
            format!("{title} (frequencies scaled by {scale})")
        } else {
            title.to_string()
        },
        x_label: "wavenumber (cm^-1)".into(),
        y_label: format!("{unit} per cm^-1"),
        reversed: kind == Vibrational::Ir,
        sticks,
        x,
        y,
    })
}

/// The NMR spectrum of the atoms of element `element` (module documentation): `shieldings` of
/// all atoms (ppm), their elements, the shielding of the reference, and the class of every atom.
pub fn nmr(
    shieldings: &[Option<f64>],
    elements: &[u8],
    element: u8,
    reference: f64,
    classes: &[usize],
    b: &Broadening,
) -> Result<Spectrum> {
    if shieldings.len() != elements.len() || classes.len() != elements.len() {
        return Err(DescriptorError::new(format!(
            "{} shieldings, {} elements and {} classes",
            shieldings.len(),
            elements.len(),
            classes.len()
        )));
    }
    if !reference.is_finite() {
        return Err(DescriptorError::new(
            "the reference shielding is not a number",
        ));
    }
    let mut groups: Vec<(usize, Vec<usize>, f64)> = Vec::new();
    for (a, (s, &z)) in shieldings.iter().zip(elements).enumerate() {
        let Some(s) = s else { continue };
        if z != element {
            continue;
        }
        match groups.iter_mut().find(|g| g.0 == classes[a]) {
            Some(g) => {
                g.1.push(a);
                g.2 += s;
            }
            None => groups.push((classes[a], vec![a], *s)),
        }
    }
    if groups.is_empty() {
        return Err(DescriptorError::new(format!(
            "no shielding of an atom of {}",
            crate::elements::symbol(element)
        )));
    }
    let sticks: Vec<Stick> = groups
        .into_iter()
        .map(|(_, atoms, sum)| Stick {
            position: reference - sum / atoms.len() as f64,
            intensity: atoms.len() as f64,
            mode: None,
            atoms,
        })
        .collect();
    let lo = sticks
        .iter()
        .map(|s| s.position)
        .fold(f64::INFINITY, f64::min);
    let hi = sticks
        .iter()
        .map(|s| s.position)
        .fold(f64::NEG_INFINITY, f64::max);
    let pad = (5.0 * b.width).max(0.05 * (hi - lo)).max(0.5);
    let (x, y) = curve(&sticks, b, lo - pad, hi + pad)?;
    let symbol = crate::elements::symbol(element);
    Ok(Spectrum {
        title: format!("NMR {symbol} (reference shielding {reference} ppm)"),
        x_label: "chemical shift (ppm)".into(),
        y_label: "atoms per ppm".into(),
        reversed: true,
        sticks,
        x,
        y,
    })
}

impl Spectrum {
    /// CSV: the sticks as comment lines (`# stick,mode or atoms,position,intensity`), then the
    /// curve (`x,y`).
    pub fn csv(&self) -> String {
        let mut s = format!(
            "# {}\n# stick,mode_or_atoms,position,intensity\n",
            self.title
        );
        for (k, st) in self.sticks.iter().enumerate() {
            let what = match st.mode {
                Some(m) => (m + 1).to_string(),
                None => st
                    .atoms
                    .iter()
                    .map(|a| (a + 1).to_string())
                    .collect::<Vec<_>>()
                    .join(" "),
            };
            let _ = writeln!(
                s,
                "# {},{what},{:.6},{:.6}",
                k + 1,
                st.position,
                st.intensity
            );
        }
        let x = self.x_label.replace(',', ";");
        let y = self.y_label.replace(',', ";");
        let _ = writeln!(s, "{x},{y}");
        for (a, b) in self.x.iter().zip(&self.y) {
            let _ = writeln!(s, "{a:.6},{b:.8e}");
        }
        s
    }

    /// An SVG drawing of the curve and the sticks with axes (`width` x `height` pixels).
    pub fn svg(&self, width: f64, height: f64) -> String {
        let (w, h) = (width.max(200.0), height.max(120.0));
        let (left, right, top, bottom) = (60.0, 20.0, 30.0, 45.0);
        let (lo, hi) = (
            self.x.first().copied().unwrap_or(0.0),
            self.x.last().copied().unwrap_or(1.0),
        );
        let span = (hi - lo).max(1e-12);
        let px = |x: f64| {
            let f = (x - lo) / span;
            let f = if self.reversed { 1.0 - f } else { f };
            left + f * (w - left - right)
        };
        let ymax = self.y.iter().copied().fold(0.0, f64::max).max(1e-300);
        let smax = self
            .sticks
            .iter()
            .map(|s| s.intensity.abs())
            .fold(0.0, f64::max)
            .max(1e-300);
        let base = h - bottom;
        let py = |v: f64| base - (v / ymax) * (h - top - bottom) * 0.95;
        let mut s = format!(
            "<svg xmlns=\"http://www.w3.org/2000/svg\" width=\"{w}\" height=\"{h}\" viewBox=\"0 0 {w} {h}\" font-family=\"sans-serif\" font-size=\"12\">\n<rect width=\"{w}\" height=\"{h}\" fill=\"white\"/>\n"
        );
        let _ = writeln!(
            s,
            "<text x=\"{}\" y=\"18\" text-anchor=\"middle\">{}</text>",
            w / 2.0,
            escape(&self.title)
        );
        // Axes and ticks.
        let _ = writeln!(
            s,
            "<line x1=\"{left}\" y1=\"{base}\" x2=\"{}\" y2=\"{base}\" stroke=\"black\"/>",
            w - right
        );
        let step = nice_step(span / 8.0);
        let mut t = (lo / step).ceil() * step;
        while t <= hi + 1e-9 * span {
            let x = px(t);
            let _ = writeln!(
                s,
                "<line x1=\"{x:.2}\" y1=\"{base}\" x2=\"{x:.2}\" y2=\"{}\" stroke=\"black\"/><text x=\"{x:.2}\" y=\"{}\" text-anchor=\"middle\">{}</text>",
                base + 5.0,
                base + 18.0,
                trim_number(t, step)
            );
            t += step;
        }
        let _ = writeln!(
            s,
            "<text x=\"{}\" y=\"{}\" text-anchor=\"middle\">{}</text>",
            (left + w - right) / 2.0,
            h - 8.0,
            escape(&self.x_label)
        );
        let _ = writeln!(
            s,
            "<text x=\"14\" y=\"{}\" text-anchor=\"middle\" transform=\"rotate(-90 14 {})\">{}</text>",
            (top + base) / 2.0,
            (top + base) / 2.0,
            escape(&self.y_label)
        );
        // Sticks, scaled to the highest point of the curve.
        for st in &self.sticks {
            let x = px(st.position);
            let y = base - (st.intensity.abs() / smax) * (h - top - bottom) * 0.95;
            let _ = writeln!(
                s,
                "<line x1=\"{x:.2}\" y1=\"{base}\" x2=\"{x:.2}\" y2=\"{y:.2}\" stroke=\"#d0662b\" stroke-width=\"1.5\"/>"
            );
        }
        let points: Vec<String> = self
            .x
            .iter()
            .zip(&self.y)
            .map(|(x, y)| format!("{:.2},{:.2}", px(*x), py(*y)))
            .collect();
        let _ = writeln!(
            s,
            "<polyline fill=\"none\" stroke=\"#2f6fd6\" stroke-width=\"1.5\" points=\"{}\"/>",
            points.join(" ")
        );
        s.push_str("</svg>\n");
        s
    }
}

/// 1, 2 or 5 times a power of ten near `raw`.
fn nice_step(raw: f64) -> f64 {
    if !(raw > 0.0 && raw.is_finite()) {
        return 1.0;
    }
    let p = 10f64.powf(raw.log10().floor());
    let f = raw / p;
    let m = if f < 1.5 {
        1.0
    } else if f < 3.5 {
        2.0
    } else if f < 7.5 {
        5.0
    } else {
        10.0
    };
    m * p
}

fn trim_number(v: f64, step: f64) -> String {
    let decimals = if step >= 1.0 {
        0
    } else {
        (-step.log10().floor()) as usize
    };
    format!("{v:.decimals$}")
}

fn escape(s: &str) -> String {
    s.replace('&', "&amp;")
        .replace('<', "&lt;")
        .replace('>', "&gt;")
        .replace('"', "&quot;")
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;

    #[test]
    fn lines_have_unit_area_and_their_width() {
        for shape in [Shape::Lorentzian, Shape::Gaussian] {
            let w = 12.0;
            // Half maximum at half the width.
            let ratio = shape.value(0.5 * w, w) / shape.value(0.0, w);
            assert!((ratio - 0.5).abs() < 1e-12, "{shape:?}");
            let h = 0.01;
            let area: f64 = (-400_000..=400_000)
                .map(|k| shape.value(f64::from(k) * h, w) * h)
                .sum();
            // The Lorentzian's tails beyond +-4000 hold w / (pi 4000) of its area.
            assert!((area - 1.0).abs() < 2e-3, "{shape:?} {area}");
        }
        assert!(Shape::parse("Gauss").is_ok() && Shape::parse("box").is_err());
    }

    #[test]
    fn ir_raman_and_nmr_spectra() {
        let modes = Modes {
            wavenumbers: vec![-50.0, 1600.0, 3700.0],
            displacements: vec![vec![0.0; 3]; 3],
            ir_intensities: Some(vec![9.0, 100.0, 20.0]),
            raman_activities: None,
        };
        let b = Broadening {
            shape: Shape::Lorentzian,
            width: 10.0,
            points: 4001,
            range: None,
        };
        let ir = vibrational(&modes, Vibrational::Ir, 0.96, &b).unwrap();
        assert_eq!(ir.sticks.len(), 2);
        assert_eq!(ir.sticks[0].mode, Some(1));
        assert!((ir.sticks[0].position - 1536.0).abs() < 1e-9);
        assert!(ir.reversed && ir.title.contains("0.96"));
        // The tallest point of the curve is at the strong mode.
        let k = (0..ir.y.len())
            .max_by(|&a, &c| ir.y[a].total_cmp(&ir.y[c]))
            .unwrap();
        assert!((ir.x[k] - 1536.0).abs() < 2.0, "{}", ir.x[k]);
        assert!(vibrational(&modes, Vibrational::Raman, 1.0, &b).is_err());
        let csv = ir.csv();
        assert!(csv.contains("# 1,2,1536.000000,100.000000"));
        assert_eq!(csv.lines().filter(|l| !l.starts_with('#')).count(), 4002);
        let svg = ir.svg(640.0, 320.0);
        assert!(
            svg.starts_with("<svg")
                && svg.contains("<polyline")
                && svg.trim_end().ends_with("</svg>")
        );
        // NMR of ethanol's hydrogens: CH3 (3 atoms), CH2 (2), OH (1) by their classes.
        let el = [6u8, 6, 8, 1, 1, 1, 1, 1, 1];
        let sigma = [
            Some(170.0),
            Some(130.0),
            Some(300.0),
            Some(30.6),
            Some(30.8),
            Some(30.7),
            Some(28.0),
            Some(28.2),
            Some(31.0),
        ];
        let classes = [0, 1, 2, 3, 3, 3, 4, 4, 5];
        let nb = Broadening {
            shape: Shape::Gaussian,
            width: 0.02,
            points: 2000,
            range: None,
        };
        let h = nmr(&sigma, &el, 1, 31.8, &classes, &nb).unwrap();
        assert_eq!(h.sticks.len(), 3);
        assert_eq!(h.sticks[0].atoms, vec![3, 4, 5]);
        assert!((h.sticks[0].position - 1.1).abs() < 1e-9);
        assert_eq!(h.sticks[1].intensity, 2.0);
        assert!((h.sticks[1].position - 3.7).abs() < 1e-9);
        let c = nmr(&sigma, &el, 6, 182.0, &classes, &nb).unwrap();
        assert_eq!(c.sticks.len(), 2);
        assert!(nmr(&sigma, &el, 7, 0.0, &classes, &nb).is_err());
        assert!(h.csv().contains("# 1,4 5 6,"));
    }
}

"""Generate the GFN2-xTB element table of mopt-rs (H to Rn, every element of GFN2-xTB).

Usage:

    python -I tools/params/gen_gfn2_xtb.py <xtb source tree> <output .rs> [<tblite gfn2.toml>]

The values are read as text (never executed) from grimme-lab/xtb (LGPL-3.0-or-later):

- ``src/xtb/gfn2.f90``: shells (``nShell``, ``angShell``, ``principalQuantumNumber``),
  ``referenceOcc``, ``shellPoly``, ``kCN``, ``selfEnergy``, ``slaterExponent``,
  ``chemicalHardness``, ``shellHardness``, ``thirdOrderAtom``, ``repAlpha``, ``repZeff``,
  ``dipKernel``, ``quadKernel``;
- ``src/xtb/data.f90``: the radii of the multipole electrostatics (``multiRad``, Bohr) and
  their valence coordination numbers (``valenceCN``);
- ``src/param/paulingen.f90``, ``src/param/atomicrad.f90``, ``src/param/covalentradd3.f90``:
  Pauling electronegativities, atomic radii and D3 covalent radii (Angstrom);
- ``include/param_ref.fh``: the charges of the D4 reference systems and of their hydrogen-like
  secondary systems that GFN2-xTB's self-consistent D4 dispersion uses (``refq``, ``refh``;
  xtb's ``p_refq_gfn2xtb``). The other reference data of that file (``refn``, ``refsys``,
  ``refcovcn``, ``refcn``, ``hcount``, ``ascale``, ``alphaiw``, and the EEQ charges ``clsq``,
  ``clsh``) are compared with mopt-rs's DFT-D4 tables
  (``crates/mopt-rs/src/parameters/d4_reference.rs``, from dftd4) for these elements, and the
  script fails on a difference, so that the two charge sets belong to the same references.

All shells of GFN2-xTB are valence shells (no element has two shells of one angular momentum).
The values given per angular momentum (``referenceOcc``, ``shellPoly``, ``kCN``,
``shellHardness``) are taken for the angular momentum of each shell, those given per shell
(``selfEnergy``, ``slaterExponent``, ``principalQuantumNumber``) by its place. The numbers of
primitives follow ``setGFN2NumberOfPrimitives``: H and He s 3 and p 4; otherwise s and p 4 (6
from the sixth period), d 3. ``thirdOrderAtom`` is written times 0.1 and ``dipKernel``,
``quadKernel`` times 0.01, as gfn2.f90 scales them.

With a third argument, the parameter file that tblite exports for GFN2-xTB
(``tblite param --method gfn2 --output gfn2.toml``), every value written is compared with
tblite's and the script fails on a difference: shells, levels, Slater exponents, primitives,
reference occupations, shell polynomials, CN shifts, hardnesses and their shell scaling,
third-order hardness, repulsion, electronegativity, the multipole kernels and radii.

The SHA-256 of each file is written into the output.

This file is part of mopt-rs.
Copyright (C) 2023-2026 ss0832
SPDX-License-Identifier: GPL-3.0-or-later
"""

import hashlib
import re
import sys
import tomllib
from pathlib import Path

MAX_ELEM = 86
# Every element GFN2-xTB has parameters for (``maxElem = 86`` of gfn2.f90: H to Rn).
ELEMENTS = list(range(1, MAX_ELEM + 1))
SYMBOLS = [
    "H",
    "He",
    "Li",
    "Be",
    "B",
    "C",
    "N",
    "O",
    "F",
    "Ne",
    "Na",
    "Mg",
    "Al",
    "Si",
    "P",
    "S",
    "Cl",
    "Ar",
    "K",
    "Ca",
    "Sc",
    "Ti",
    "V",
    "Cr",
    "Mn",
    "Fe",
    "Co",
    "Ni",
    "Cu",
    "Zn",
    "Ga",
    "Ge",
    "As",
    "Se",
    "Br",
    "Kr",
    "Rb",
    "Sr",
    "Y",
    "Zr",
    "Nb",
    "Mo",
    "Tc",
    "Ru",
    "Rh",
    "Pd",
    "Ag",
    "Cd",
    "In",
    "Sn",
    "Sb",
    "Te",
    "I",
    "Xe",
    "Cs",
    "Ba",
    "La",
    "Ce",
    "Pr",
    "Nd",
    "Pm",
    "Sm",
    "Eu",
    "Gd",
    "Tb",
    "Dy",
    "Ho",
    "Er",
    "Tm",
    "Yb",
    "Lu",
    "Hf",
    "Ta",
    "W",
    "Re",
    "Os",
    "Ir",
    "Pt",
    "Au",
    "Hg",
    "Tl",
    "Pb",
    "Bi",
    "Po",
    "At",
    "Rn",
]
MAX_REF = 7


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def strip_comments(text: str) -> str:
    return "\n".join(line.split("!")[0] for line in text.splitlines())


def array(src: str, name: str) -> list[float]:
    """The numbers of the array constant ``name`` (between its brackets)."""
    m = re.search(r"parameter\s*::\s*" + re.escape(name) + r"\s*\(", src)
    if m is None:
        raise SystemExit(f"{name} not found")
    start = src.index("[", m.end())
    end = src.index("]", start)
    body = strip_comments(src[start + 1 : end]).replace("&", " ")
    out = []
    for tok in re.findall(r"[-+]?\d+(?:\.\d*)?(?:[eEdD][-+]?\d+)?(?:_wp)?", body):
        out.append(float(tok.replace("_wp", "").replace("d", "e").replace("D", "e")))
    return out


NUM = r"[-+]?\d+(?:\.\d*)?(?:[eEdD][-+]?\d+)?"


def reference_data(src: str) -> dict[str, dict[tuple[int, ...], list[float]]]:
    """The ``data name(i, j) / values /`` statements of ``param_ref.fh``, by name and index
    (``:`` dropped)."""
    out: dict[str, dict[tuple[int, ...], list[float]]] = {}
    text = strip_comments(src).replace("&", " ")
    for m in re.finditer(r"data\s+(\w+)\s*\(([^)]*)\)\s*/(.*?)/", text, re.S):
        name = m.group(1).lower()
        idx = tuple(int(t) for t in m.group(2).replace(" ", "").split(",") if t not in (":", ""))
        vals = [
            float(v.replace("d", "e").replace("D", "e"))
            for v in re.findall(NUM, m.group(3).replace("_wp", ""))
        ]
        out.setdefault(name, {})[idx] = vals
    return out


def rust_static(src: str, name: str) -> list[float]:
    m = re.search(r"static\s+" + name + r"\s*:[^=]*=\s*(\[.*?\]);", src, re.S)
    if m is None:
        raise SystemExit(f"{name} not found in d4_reference.rs")
    return [float(v) for v in re.findall(NUM, m.group(1))]


def rust_f64(v: float) -> str:
    r = repr(float(v))
    return r if ("." in r or "e" in r) else r + ".0"


def main() -> None:
    if len(sys.argv) not in (3, 4):
        raise SystemExit(__doc__)
    root = Path(sys.argv[1])
    out_path = Path(sys.argv[2])
    files = {
        "gfn2": root / "src/xtb/gfn2.f90",
        "data": root / "src/xtb/data.f90",
        "en": root / "src/param/paulingen.f90",
        "rad": root / "src/param/atomicrad.f90",
        "cov": root / "src/param/covalentradd3.f90",
        "ref": root / "include/param_ref.fh",
    }
    text = {k: p.read_text() for k, p in files.items()}
    g = text["gfn2"]
    n_shell = [int(v) for v in array(g, "nShell")]
    ang = [int(v) for v in array(g, "angShell")]
    pqn = [int(v) for v in array(g, "principalQuantumNumber")]
    ref_occ = array(g, "referenceOcc")
    poly = array(g, "shellPoly")
    kcn = array(g, "kCN")
    level = array(g, "selfEnergy")
    zeta = array(g, "slaterExponent")
    kappa = array(g, "shellHardness")
    eta = array(g, "chemicalHardness")
    gam3 = array(g, "thirdOrderAtom")
    rep_a = array(g, "repAlpha")
    rep_z = array(g, "repZeff")
    dip_k = array(g, "dipKernel")
    quad_k = array(g, "quadKernel")
    vcn = array(text["data"], "valenceCN")
    mp_rad = array(text["data"], "multiRad")
    en = array(text["en"], "paulingEN")
    rad = array(text["rad"], "atomicRad")
    cov = array(text["cov"], "covalentRadD3")
    for name, values, size in [
        ("nShell", n_shell, MAX_ELEM),
        ("angShell", ang, 3 * MAX_ELEM),
        ("principalQuantumNumber", pqn, 3 * MAX_ELEM),
        ("referenceOcc", ref_occ, 3 * MAX_ELEM),
        ("shellPoly", poly, 4 * MAX_ELEM),
        ("kCN", kcn, 4 * MAX_ELEM),
        ("selfEnergy", level, 3 * MAX_ELEM),
        ("slaterExponent", zeta, 3 * MAX_ELEM),
        ("shellHardness", kappa, 3 * MAX_ELEM),
        ("chemicalHardness", eta, MAX_ELEM),
        ("thirdOrderAtom", gam3, MAX_ELEM),
        ("repAlpha", rep_a, MAX_ELEM),
        ("repZeff", rep_z, MAX_ELEM),
        ("dipKernel", dip_k, MAX_ELEM),
        ("quadKernel", quad_k, MAX_ELEM),
        ("valenceCN", vcn, 118),
        ("multiRad", mp_rad, 118),
        ("paulingEN", en, 118),
        ("atomicRad", rad, 118),
        ("covalentRadD3", cov, 118),
    ]:
        if len(values) != size:
            raise SystemExit(f"{name}: {len(values)} values, expected {size}")

    elements = []
    for z in ELEMENTS:
        i = z - 1
        shells = []
        seen = set()
        for k in range(n_shell[i]):
            l = ang[3 * i + k]  # noqa: E741
            n = pqn[3 * i + k]
            if l in seen:
                raise SystemExit(f"{SYMBOLS[i]}: two shells with l = {l} (not GFN2-xTB)")
            seen.add(l)
            if z <= 2:
                nprim = 3 if l == 0 else 4
            elif l <= 1:
                nprim = 6 if n > 5 else 4
            else:
                nprim = 3
            shells.append(
                {
                    "l": l,
                    "n": n,
                    "zeta": zeta[3 * i + k],
                    "nprim": nprim,
                    "level": level[3 * i + k],
                    "kcn": kcn[4 * i + l],
                    "poly": poly[4 * i + l],
                    "kappa": kappa[3 * i + l],
                    "occ": ref_occ[3 * i + l],
                }
            )
        elements.append(
            {
                "z": z,
                "symbol": SYMBOLS[i],
                "shells": shells,
                "eta": eta[i],
                "gamma3": 0.1 * gam3[i],
                "rep_alpha": rep_a[i],
                "rep_zeff": rep_z[i],
                "en": en[i],
                "rad": rad[i],
                "cov": cov[i],
                "dip": 0.01 * dip_k[i],
                "quad": 0.01 * quad_k[i],
                "mprad": mp_rad[i],
                "mpvcn": vcn[i],
            }
        )

    refq, refh = d4_reference_charges(text["ref"], root)
    if len(sys.argv) == 4:
        check(elements, Path(sys.argv[3]))

    lines = []
    lines.append(
        "//! The GFN2-xTB element table (H to Rn) and the charges of the D4 reference systems of\n"
        "//! its self-consistent dispersion, generated by `tools/params/gen_gfn2_xtb.py` from\n"
        "//! grimme-lab/xtb (LGPL-3.0-or-later), read as text, and checked there value by value\n"
        "//! against the parameters tblite exports. Do not edit by hand.\n//!\n"
    )
    for p in files.values():
        rel = p.relative_to(root).as_posix()
        lines.append(f"//! - `{rel}`: SHA-256 `{sha256(p)}`\n")
    lines.append(
        "//!\n//! MultiOptPy: no counterpart (new in mopt-rs).\n//!\n"
        "//! This file is part of mopt-rs.\n"
        "//! Copyright (C) 2023-2026 ss0832\n"
        "//! SPDX-License-Identifier: GPL-3.0-or-later\n\n"
        "use super::params::{sh, Gfn2Element, Gfn2Shell};\n\n"
    )
    for e in elements:
        shells = ",\n".join(
            "    sh({l}, {n}, {zeta}, {nprim}, {level}, {kcn}, {poly}, {kappa}, {occ})".format(
                l=s["l"],
                n=s["n"],
                zeta=rust_f64(s["zeta"]),
                nprim=s["nprim"],
                level=rust_f64(s["level"]),
                kcn=rust_f64(s["kcn"]),
                poly=rust_f64(s["poly"]),
                kappa=rust_f64(s["kappa"]),
                occ=rust_f64(s["occ"]),
            )
            for s in e["shells"]
        )
        name = e["symbol"].upper()
        # `static`, not `const`: a large constant table is copied into every use and costs
        # the compiler far more memory.
        lines.append(f"static {name}: [Gfn2Shell; {len(e['shells'])}] = [\n{shells},\n];\n")
    lines.append("\n/// The elements, by atomic number (H to Rn).\n")
    lines.append(f"pub static ELEMENTS: [Gfn2Element; {len(elements)}] = [\n")
    for e in elements:
        lines.append(
            "    Gfn2Element {{\n"
            "        z: {z},\n"
            "        shells: &{name},\n"
            "        eta: {eta},\n"
            "        gamma3: {gamma3},\n"
            "        rep_alpha: {rep_alpha},\n"
            "        rep_zeff: {rep_zeff},\n"
            "        en: {en},\n"
            "        atomic_rad: {rad},\n"
            "        cov_rad_d3: {cov},\n"
            "        dip_kernel: {dip},\n"
            "        quad_kernel: {quad},\n"
            "        mp_rad: {mprad},\n"
            "        mp_vcn: {mpvcn},\n"
            "    }},\n".format(
                z=e["z"],
                name=e["symbol"].upper(),
                eta=rust_f64(e["eta"]),
                gamma3=rust_f64(round(e["gamma3"], 12)),
                rep_alpha=rust_f64(e["rep_alpha"]),
                rep_zeff=rust_f64(e["rep_zeff"]),
                en=rust_f64(e["en"]),
                rad=rust_f64(e["rad"]),
                cov=rust_f64(e["cov"]),
                dip=rust_f64(round(e["dip"], 12)),
                quad=rust_f64(round(e["quad"], 12)),
                mprad=rust_f64(e["mprad"]),
                mpvcn=rust_f64(e["mpvcn"]),
            )
        )
    lines.append("];\n")
    for name, table, what in [
        ("D4_REF_Q_GFN2", refq, "charges of the D4 reference systems (xtb `refq`)"),
        (
            "D4_REF_H_GFN2",
            refh,
            "charges of the hydrogen-like secondary systems of the D4 references (xtb `refh`)",
        ),
    ]:
        lines.append(f"\n/// GFN2-xTB {what}, by atomic number (H to Rn) and reference.\n")
        lines.append(f"pub static {name}: [[f64; {MAX_REF}]; {MAX_ELEM}] = [\n")
        for row in table:
            lines.append("    [" + ", ".join(rust_f64(v) for v in row) + "],\n")
        lines.append("];\n")
    out_path.write_text("".join(lines), encoding="utf-8", newline="\n")
    print(f"wrote {out_path} ({len(elements)} elements)")


def d4_reference_charges(src: str, root: Path) -> tuple[list[list[float]], list[list[float]]]:
    """``refq`` and ``refh`` of ``param_ref.fh`` for H to Rn (zeros beyond the references of an
    element), after comparing the rest of the reference data with mopt-rs's D4 tables."""
    data = reference_data(src)
    d4 = Path(__file__).resolve().parents[2] / "crates/mopt-rs/src/parameters/d4_reference.rs"
    rs = d4.read_text()
    tables = {
        "refcovcn": rust_static(rs, "D4_REF_COVCN"),
        "refcn": rust_static(rs, "D4_REF_CN"),
        "hcount": rust_static(rs, "D4_HCOUNT"),
        "ascale": rust_static(rs, "D4_ASCALE"),
        "refsys": rust_static(rs, "D4_REFSYS"),
        "clsq": rust_static(rs, "D4_REF_Q"),
        "clsh": rust_static(rs, "D4_REF_H"),
    }
    nref = [int(v) for v in rust_static(rs, "D4_NREF")]
    alphaiw = rust_static(rs, "D4_ALPHAIW")
    bad = []
    refq = [[0.0] * MAX_REF for _ in ELEMENTS]
    refh = [[0.0] * MAX_REF for _ in ELEMENTS]
    for z in ELEMENTS:
        i = z - 1
        n = int(data["refn"][(z,)][0])
        if n != nref[i]:
            bad.append(f"{SYMBOLS[i]}: refn {n}, mopt-rs {nref[i]}")
            continue
        for r in range(n):
            key = (r + 1, z)
            for name, flat in tables.items():
                ours = flat[MAX_REF * i + r]
                theirs = data[name][key][0]
                if abs(ours - theirs) > 1e-12 * max(1.0, abs(ours)):
                    bad.append(f"{SYMBOLS[i]} ref {r + 1} {name}: xtb {theirs!r}, mopt-rs {ours!r}")
            theirs = data["alphaiw"][key]
            ours = alphaiw[23 * (MAX_REF * i + r) : 23 * (MAX_REF * i + r) + 23]
            if any(
                abs(a - b) > 1e-12 * max(1.0, abs(a)) for a, b in zip(ours, theirs, strict=True)
            ):
                bad.append(f"{SYMBOLS[i]} ref {r + 1} alphaiw")
            refq[i][r] = data["refq"][key][0]
            refh[i][r] = data["refh"][key][0]
    if bad:
        raise SystemExit("D4 references of xtb and mopt-rs differ:\n" + "\n".join(bad))
    print(f"compared the D4 references of H to Rn with {d4.name}: identical")
    return refq, refh


def check(elements: list[dict], toml_path: Path) -> None:
    data = tomllib.loads(toml_path.read_text())
    bad = []

    def same(what: str, a: float, b: float) -> None:
        if abs(a - b) > 1e-9 * max(1.0, abs(a), abs(b)):
            bad.append(f"{what}: xtb {a!r}, tblite {b!r}")

    for e in elements:
        t = data["element"][e["symbol"]]
        s = e["shells"]
        if len(t["shells"]) != len(s):
            bad.append(f"{e['symbol']}: shells {t['shells']}")
            continue
        letters = "spdf"
        for k, sh in enumerate(s):
            tag = f"{e['symbol']} {t['shells'][k]}"
            if t["shells"][k] != f"{sh['n']}{letters[sh['l']]}":
                bad.append(f"{tag}: shell {sh['n']}{letters[sh['l']]}")
            same(f"{tag} level", sh["level"], t["levels"][k])
            same(f"{tag} slater", sh["zeta"], t["slater"][k])
            same(f"{tag} ngauss", sh["nprim"], t["ngauss"][k])
            same(f"{tag} refocc", sh["occ"], t["refocc"][k])
            same(f"{tag} shpoly", 0.01 * sh["poly"], t["shpoly"][k])
            same(f"{tag} kcn", sh["kcn"], t["kcn"][k])
            same(f"{tag} lgam", 1.0 + sh["kappa"], t["lgam"][k])
        same(f"{e['symbol']} gam", e["eta"], t["gam"])
        same(f"{e['symbol']} gam3", e["gamma3"], t["gam3"])
        same(f"{e['symbol']} zeff", e["rep_zeff"], t["zeff"])
        same(f"{e['symbol']} arep", e["rep_alpha"], t["arep"])
        same(f"{e['symbol']} en", e["en"], t["en"])
        same(f"{e['symbol']} dkernel", e["dip"], t["dkernel"])
        same(f"{e['symbol']} qkernel", e["quad"], t["qkernel"])
        same(f"{e['symbol']} mprad", e["mprad"], t["mprad"])
        same(f"{e['symbol']} mpvcn", e["mpvcn"], t["mpvcn"])
        same(f"{e['symbol']} xbond", 0.0, t.get("xbond", 0.0))
    # The global parameters of the method (`params.rs` holds them as constants).
    h = data["hamiltonian"]["xtb"]
    expected = {
        "wexp": (h["wexp"], 0.5),
        "enscale": (h["enscale"], 0.02),
        "ss": (h["shell"]["ss"], 1.85),
        "pp": (h["shell"]["pp"], 2.23),
        "dd": (h["shell"]["dd"], 2.23),
        "sd": (h["shell"]["sd"], 2.0),
        "pd": (h["shell"]["pd"], 2.0),
        "s6": (data["dispersion"]["d4"]["s6"], 1.0),
        "s8": (data["dispersion"]["d4"]["s8"], 2.7),
        "a1": (data["dispersion"]["d4"]["a1"], 0.52),
        "a2": (data["dispersion"]["d4"]["a2"], 5.0),
        "s9": (data["dispersion"]["d4"]["s9"], 5.0),
        "kexp": (data["repulsion"]["effective"]["kexp"], 1.5),
        "klight": (data["repulsion"]["effective"]["klight"], 1.0),
        "gexp": (data["charge"]["effective"]["gexp"], 2.0),
        "third s": (data["thirdorder"]["shell"]["s"], 1.0),
        "third p": (data["thirdorder"]["shell"]["p"], 0.5),
        "third d": (data["thirdorder"]["shell"]["d"], 0.25),
        "dmp3": (data["multipole"]["damped"]["dmp3"], 3.0),
        "dmp5": (data["multipole"]["damped"]["dmp5"], 4.0),
        "mp kexp": (data["multipole"]["damped"]["kexp"], 4.0),
        "mp shift": (data["multipole"]["damped"]["shift"], 1.2),
        "mp rmax": (data["multipole"]["damped"]["rmax"], 5.0),
    }
    for key, (theirs, ours) in expected.items():
        same(key, ours, theirs)
    if h["cn"] != "dexp" or data["charge"]["effective"]["average"] != "arithmetic":
        bad.append(f"cn {h['cn']}, average {data['charge']['effective']['average']}")
    if not data["dispersion"]["d4"]["sc"]:
        bad.append("the D4 dispersion of tblite is not self-consistent")
    if "kpair" in h:
        bad.append("tblite lists pair parameters for GFN2-xTB")
    if bad:
        raise SystemExit("differences from tblite:\n" + "\n".join(bad))
    print(f"checked {len(elements)} elements and the global parameters against {toml_path.name}")


if __name__ == "__main__":
    main()

"""Generate the g-xTB 2.0.1 (preliminary) parameter tables of mopt-rs.

Usage:

    python -I tools/params/gen_gxtb.py [--check] <axtb-0.2.0 source tree> <repository root>

Writes ``crates/mopt-rs/src/parameters/gxtb.rs`` below ``<repository root>``. With ``--check``
nothing is written; the script exits with status 1 if the file on disk differs from what it
would write (status 0 if it is identical).

The parameters of g-xTB 2.0.1 (T. Froitzheim, M. Mueller, A. Hansen, S. Grimme; g-xTB is
GPL-3.0, grimme-lab/g-xtb) are taken from axtb 0.2.0 (github.com/atomsforhumanity/axtb,
LGPL-3.0-or-later), which read them bit-exactly from the data segment of the g-xTB 2.0.1
release binary. The inputs, read as text or JSON and never executed, are:

- ``crates/gxtb/tests/reference_v2/params/{hamiltonian,exchange,electrostatics_spin,
  classical_disp}.json``: every table and constant of g-xTB 2.0.1 that the JSON files hold;
- ``crates/gxtb/src/data/v1_1.rs``: only ``PAULING_EN`` and ``VDW_RAD_PACKED``, which the
  energy of 2.0.1 needs (EEQ-BC local charges; the shared van der Waals pair radius) but which
  are not in the JSON files (axtb read them from the g-xTB 1.1.0 binary and uses them for
  2.0.1 unchanged, ``docs/gxtb-v2.0.1-spec.md`` sections 3.2 and 4.1);
- ``crates/gxtb/src/{h0,model,eeqbc,cn}.rs``: four literals of axtb's implementation that the
  specification states but the JSON files do not hold (``ANISO_STEEP``, the H/F/Ne radius
  overrides of ``Model::h0_rad``, ``EN_NORM``, ``CN_CUTOFF``);
- ``docs/gxtb-v2.0.1-spec.md``: the roles of the arrays (only its SHA-256 is recorded).

Every input file is pinned by its SHA-256 (the values of gxtb-rs 0.5.2's
``tools/scripts/axtb_import/upstream.lock.json`` where it lists the file); the script stops if
one differs. Shapes, integer kinds, finiteness and the consistency of arrays that occur in more
than one JSON file are checked. Floats are written with Python's shortest round-trip ``repr``,
so every Rust literal is the source double bit for bit. Multi-dimensional arrays given in
Fortran order (``{shape, values}`` objects of ``classical_disp.json``) are written with the
first Fortran index innermost: ``shape [7, 118]`` becomes ``[[f64; 7]; 118]``.

This file is part of mopt-rs.
Copyright (C) 2023-2026 ss0832
SPDX-License-Identifier: GPL-3.0-or-later
"""

import hashlib
import json
import math
import re
import sys
from pathlib import Path

OUTPUT = "crates/mopt-rs/src/parameters/gxtb.rs"

# The axtb 0.2.0 release (gxtb-rs 0.5.2 `tools/scripts/axtb_import/upstream.lock.json`).
AXTB_ARCHIVE_SHA256 = "4901400a804eda3b579011942f3f680b452bc6becf62e91432ac323402f770ad"
AXTB_COMMIT = "65d0f64a9a8211f73b0738ff908b7a414975f50b"

PARAMS = "crates/gxtb/tests/reference_v2/params/"
HAM = PARAMS + "hamiltonian.json"
EX = PARAMS + "exchange.json"
ES = PARAMS + "electrostatics_spin.json"
CD = PARAMS + "classical_disp.json"
V1 = "crates/gxtb/src/data/v1_1.rs"
H0RS = "crates/gxtb/src/h0.rs"
MODELRS = "crates/gxtb/src/model.rs"
EEQBCRS = "crates/gxtb/src/eeqbc.rs"
CNRS = "crates/gxtb/src/cn.rs"
SPEC = "docs/gxtb-v2.0.1-spec.md"

EXPECTED_SHA256 = {
    HAM: "4ca5f4689b2ffe90f3b1694ba626d8979723adc3ab4488c52d398b301580ebca",
    EX: "1c930069cb08055dcaf171c43f7728547beb20168cf8eed4ff7e5b56ec7bb7f7",
    ES: "e4ef204e6311a782fe7e1c47aac1e41f23f82a42ca54a31ce306ff7911646569",
    CD: "d5ba5d0a692470bb9767d9f99285f2dfc9f209c75f0799325673b22c94e03d21",
    V1: "e835ef0969c8d6c96bd5f6b75bd31b8952edab4c670bdf14f74cb8d9d878fc19",
    H0RS: "8c0c21504c456525b0243c2913a1ae0f6c30901b89956855a9474013d3051243",
    MODELRS: "7af8b7ba48024d924a87b50dea265bba461b4570799ddb84ce1b843fd762420b",
    EEQBCRS: "c2a2143955169ac470e621ef2a2c32ff8ec2e3012abd323826da1a760b95e766",
    CNRS: "187879a5b7f5b5e35dea0915147a831b9682962ec92666359d4cfa754a0c48b0",
    SPEC: "93644feb4d990de595581eb9ec0afe3f2dc0a6ceb3b545827206847830049c76",
}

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
    "Fr",
    "Ra",
    "Ac",
    "Th",
    "Pa",
    "U",
    "Np",
    "Pu",
    "Am",
    "Cm",
    "Bk",
    "Cf",
    "Es",
    "Fm",
    "Md",
    "No",
    "Lr",
    "Rf",
    "Db",
    "Sg",
    "Bh",
    "Hs",
    "Mt",
    "Ds",
    "Rg",
    "Cn",
    "Nh",
    "Fl",
    "Mc",
    "Lv",
    "Ts",
    "Og",
]
assert len(SYMBOLS) == 118


def fail(msg: str) -> None:
    raise SystemExit(f"gen_gxtb.py: {msg}")


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def rust_f64(v) -> str:
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        fail(f"not a number: {v!r}")
    x = float(v)
    if not math.isfinite(x):
        fail(f"non-finite value {x!r}")
    r = repr(x)
    return r if ("." in r or "e" in r) else r + ".0"


def rust_u8(v) -> str:
    if type(v) is not int or not 0 <= v <= 255:
        fail(f"not an integer in 0..=255: {v!r}")
    return str(v)


def check_shape(value, dims, where: str) -> None:
    """Reject truncated, ragged, or overlong arrays."""
    if not dims:
        if isinstance(value, (list, dict, bool)) or not isinstance(value, (int, float)):
            fail(f"{where}: expected a number, got {value!r}")
        return
    if not isinstance(value, list) or len(value) != dims[0]:
        fail(f"{where}: expected shape {dims}")
    for i, child in enumerate(value):
        check_shape(child, dims[1:], f"{where}[{i}]")


def fortran(obj: dict, shape: list[int], where: str):
    """A `{shape, values}` object in Fortran order as nested lists (last index outermost)."""
    if obj.get("shape") != shape:
        fail(f"{where}: shape {obj.get('shape')} is not {shape}")
    vals = obj["values"]
    if not isinstance(vals, list) or len(vals) != math.prod(shape):
        fail(f"{where}: {len(vals)} values for shape {shape}")

    def build(v, sh):
        if len(sh) == 1:
            return list(v)
        inner = math.prod(sh[:-1])
        return [build(v[k * inner : (k + 1) * inner], sh[:-1]) for k in range(sh[-1])]

    return build(vals, shape)


def rust_value(text: str, name: str, where: str) -> float:
    m = re.findall(rf"pub const {name}: f64 = ([0-9eE+\-.]+);", text)
    if len(m) != 1:
        fail(f"{where}: cannot find `pub const {name}: f64`")
    return float(m[0])


def rust_table(text: str, name: str, n: int, where: str) -> list[float]:
    m = re.findall(rf"pub static {name}: \[f64; {n}\] = \[(.*?)\];", text, re.S)
    if len(m) != 1:
        fail(f"{where}: cannot find `pub static {name}: [f64; {n}]`")
    vals = [float(x) for x in m[0].replace("\n", " ").split(",") if x.strip()]
    if len(vals) != n:
        fail(f"{where}: {name} has {len(vals)} values, expected {n}")
    return vals


class Out:
    def __init__(self) -> None:
        self.lines: list[str] = []

    def w(self, line: str = "") -> None:
        self.lines.append(line)

    def doc(self, text: str) -> None:
        for line in text.split("\n"):
            self.w(("/// " + line).rstrip())

    def scalar(self, name: str, value, doc: str, kind: str = "f64") -> None:
        self.doc(doc)
        lit = rust_u8(value) if kind == "u8" else rust_f64(value)
        self.w(f"pub const {name}: {kind} = {lit};")
        self.w()

    def array(
        self,
        name: str,
        value,
        dims: list[int],
        doc: str,
        kind: str = "f64",
        element_axis: bool = False,
    ) -> None:
        """`value` nested with the outermost Rust dimension first; dims in the same order."""
        check_shape(value, dims, name)
        ty = kind
        for d in reversed(dims):
            ty = f"[{ty}; {d}]"
        item = "const" if math.prod(dims) <= 16 else "static"
        self.doc(doc)
        body = render(value, dims, kind, 0, element_axis)
        self.w(f"pub {item} {name}: {ty} = {body[0]}")
        self.lines.extend(body[1:])
        self.lines[-1] += ";"
        self.w()


def render(value, dims, kind, indent, element_axis) -> list[str]:
    fmt = rust_u8 if kind == "u8" else rust_f64
    pad = " " * (indent + 4)
    if len(dims) == 1:
        items = [fmt(x) for x in value]
        if len(items) <= 12:
            return ["[" + ", ".join(items) + "]"]
        per = 20 if kind == "u8" else 6
        out = ["["]
        out += [pad + ", ".join(items[k : k + per]) + "," for k in range(0, len(items), per)]
        out.append(" " * indent + "]")
        return out
    out = ["["]
    for i, child in enumerate(value):
        if element_axis:
            out.append(f"{pad}// {i + 1} {SYMBOLS[i]}")
        sub = render(child, dims[1:], kind, indent + 4, False)
        out.append(pad + sub[0])
        out.extend(sub[1:])
        out[-1] += ","
    out.append(" " * indent + "]")
    return out


def load(axtb: Path):
    hashes = {}
    for rel, expected in EXPECTED_SHA256.items():
        path = axtb / rel
        if not path.is_file():
            fail(f"missing input {path}")
        got = sha256(path)
        if got != expected:
            fail(f"{rel}: SHA-256 {got} is not the pinned {expected}")
        hashes[rel] = got
    js = {rel: json.loads((axtb / rel).read_text(encoding="utf-8")) for rel in (HAM, EX, ES, CD)}
    texts = {
        rel: (axtb / rel).read_text(encoding="utf-8") for rel in (V1, H0RS, MODELRS, EEQBCRS, CNRS)
    }
    return hashes, js, texts


def generate(axtb: Path) -> str:
    hashes, js, texts = load(axtb)
    ham, ex, es, cd = js[HAM], js[EX], js[ES], js[CD]
    g, hc, q, eq = ham["gxtb"], ham["constants"], ham["qvszp"], ham["eeqbc"]
    ea, ec = es["arrays"], es["constants"]
    ca, cs = cd["arrays"], cd["scalars"]
    gc = ex["global_constants"]

    # Arrays that occur in more than one JSON file must agree bit for bit.
    def same(what, *vals):
        if any(v != vals[0] for v in vals[1:]):
            fail(f"{what} differs between the JSON files")

    same(
        "pa_rvdw_scale",
        g["pa_rvdw_scale"],
        ca["pa_rvdw_scale"]["values"],
        ea["pa_rvdw_scale"],
        ex["pa_rvdw_scale"],
    )
    same("pa_nshell", g["pa_nshell"], ea["pa_nshell"], ex["pa_nshell"])
    same("ps_reference_occ", g["ps_reference_occ"], ea["ps_reference_occ"])
    same("ps_tb1_zeffsh", g["ps_tb1_zeffsh"], ea["ps_tb1_zeffsh"])
    same("pa_cn_rcov", g["pa_cn_rcov"], ca["pa_cn_rcov"]["values"])
    same("pa_hubbard_parameter", ea["pa_hubbard_parameter"], ex["pa_hubbard_parameter"])
    same("aatoau", hc["aatoau"], gc["aatoau"])
    same("g-xTB CN steepness", hc["h0_cn_kcn"], cs["repulsion"]["cn_kcn"])
    same(
        "smoothed sqrt(CN) regularisation",
        hc["qeff_sqrt_reg"],
        cs["repulsion"]["sqrt_cn_regularisation"],
    )
    for key, rows in (("onecxints_lidx", ex["onecxints_lidx"]), ("spin_lidx", ea["spin_lidx"])):
        check_shape(rows, [4, 4], key)
        if any(rows[a][b] != rows[b][a] for a in range(4) for b in range(4)):
            fail(f"{key} is not symmetric")
    if any(row[0] != 0.0 for row in ex["onecxints"]):
        fail("onecxints: the ss integral is not zero")
    for z in range(103):
        n = q["nshell_table"][z]
        if not 1 <= g["pa_nshell"][z] <= n <= 4:
            fail(f"Z={z + 1}: pa_nshell {g['pa_nshell'][z]} vs qvszp nshell {n}")
        for s in range(4):
            npr = q["n_prim"][z][s]
            if (npr > 0) != (s < n):
                fail(f"Z={z + 1} shell {s}: n_prim {npr} vs nshell {n}")
            for key in ("exponents", "c0", "c1"):
                if any(x != 0.0 for x in q[key][z][s][npr:]):
                    fail(f"Z={z + 1} shell {s}: {key} has values beyond n_prim")
    wf = fortran(ca["d4_weight_factors"], [118, 118], "d4_weight_factors")
    if any(wf[i][j] != wf[j][i] for i in range(118) for j in range(118)):
        fail("d4_weight_factors is not symmetric")

    # Literals of axtb's implementation (not in the JSON files).
    aniso = rust_value(texts[H0RS], "ANISO_STEEP", H0RS)
    en_norm = rust_value(texts[EEQBCRS], "EN_NORM", EEQBCRS)
    cn_cutoff = rust_value(texts[CNRS], "CN_CUTOFF", CNRS)
    if rust_value(texts[CNRS], "KCN_GXTB", CNRS) != hc["h0_cn_kcn"]:
        fail("cn.rs KCN_GXTB differs from hamiltonian.json")
    if rust_value(texts[H0RS], "SHPOLY4", H0RS) != hc["h0_shpoly4_prefactor"]:
        fail("h0.rs SHPOLY4 differs from hamiltonian.json")
    method = re.search(r"pub fn h0_rad\([^)]*\)[^{]*\{(.*?)\n    \}", texts[MODELRS], re.S)
    if method is None:
        fail(f"{MODELRS}: cannot find Model::h0_rad")
    overrides = [
        (int(z), float(v)) for z, v in re.findall(r"\b(\d+) => ([0-9]+\.[0-9]+),", method.group(1))
    ]
    if [z for z, _ in overrides] != [1, 9, 10]:
        fail(f"{MODELRS}: unexpected h0_rad overrides {overrides}")
    pauling = rust_table(texts[V1], "PAULING_EN", 103, V1)
    vdwrad = rust_table(texts[V1], "VDW_RAD_PACKED", 103 * 104 // 2, V1)

    m = re.fullmatch(r"screened \(id ([0-9]+)\)", cs["revD4"]["damping_2b"])
    m3 = re.fullmatch(r"screened \(id ([0-9]+)\)", cs["revD4"]["damping_3b"])
    if m is None or m3 is None:
        fail("revD4 damping selectors not understood")

    o = Out()
    w = o.w
    for line in [
        "//! g-xTB 2.0.1 (preliminary) parameters: the element parameters of H to Lr (Z = 1 to 103),",
        "//! the q-vSZP basis, the EEQ-BC charge model, the onsite exchange integrals and spin",
        "//! constants, and the revD4 reference data (Z = 1 to 118), with the global constants.",
        "//!",
        "//! Generated by tools/params/gen_gxtb.py — do not edit. Every float is written with Python's",
        "//! shortest round-trip `repr`, so each literal is the source double bit for bit.",
        "//!",
        "//! Method: T. Froitzheim, M. Mueller, A. Hansen, S. Grimme, ChemRxiv 2025,",
        "//! DOI 10.26434/chemrxiv-2025-bjxvt (g-xTB; program and parameters GPL-3.0,",
        "//! github.com/grimme-lab/g-xtb). The 2.0.1 values were read bit-exactly from the data",
        "//! segment of the g-xTB 2.0.1 release binary by axtb 0.2.0 (Colton Hicks,",
        "//! github.com/atomsforhumanity/axtb, LGPL-3.0-or-later; archive `axtb-0.2.0.zip`,",
        f"//! SHA-256 {AXTB_ARCHIVE_SHA256},",
        f"//! commit {AXTB_COMMIT}), with the permission of the g-xTB",
        "//! authors quoted in `third_party/GXTB.md`. Sources (paths in axtb 0.2.0) and SHA-256:",
        f"//! - `{HAM}`: {hashes[HAM]}",
        f"//! - `{EX}`: {hashes[EX]}",
        f"//! - `{ES}`: {hashes[ES]}",
        f"//! - `{CD}`: {hashes[CD]}",
        f"//! - `{V1}`: {hashes[V1]}",
        "//!   (only `PAULING_EN` and `VDW_RAD_PACKED`, which the JSON files do not have; axtb read",
        "//!   them from the g-xTB 1.1.0 binary and uses them for 2.0.1 unchanged)",
        f"//! - `{H0RS}`: {hashes[H0RS]} (`ANISO_STEEP`)",
        f"//! - `{MODELRS}`: {hashes[MODELRS]} (`h0_rad`)",
        f"//! - `{EEQBCRS}`: {hashes[EEQBCRS]} (`EN_NORM`)",
        f"//! - `{CNRS}`: {hashes[CNRS]} (`CN_CUTOFF`)",
        f"//! - `{SPEC}`: {hashes[SPEC]}",
        '//!   (the roles of the arrays; "spec §" below refers to it, "v1.1 spec §" to',
        "//!   `docs/gxtb-v1.1-spec.md`)",
        "//!",
        "//! Conventions: per-element arrays are indexed by Z - 1 (H = 0); `PS_*` arrays by",
        "//! `[Z - 1][shell]`, shells in q-vSZP basis order (the first `PA_NSHELL[Z - 1]` shells are",
        "//! used, the others are 0.0 except where noted); `PG_*` by angular momentum s, p, d, f.",
        "//! Arrays that the source gives in Fortran order are written with the first Fortran index",
        "//! innermost (`[7, 118]` becomes `[[f64; 7]; 118]`). Energies in Hartree, lengths in bohr",
        "//! unless stated.",
        "//!",
        "//! MultiOptPy: no counterpart (new in mopt-rs).",
        "//!",
        "//! This file is part of mopt-rs.",
        "//! Copyright (C) 2023-2026 ss0832",
        "//! SPDX-License-Identifier: GPL-3.0-or-later",
        "",
        "// Measured values such as the D3 radius 3.1416 are not approximations of constants.",
        "#![allow(clippy::approx_constant)]",
        "",
    ]:
        w(line)

    def sec(title: str) -> None:
        w("// " + "-" * 94)
        w("// " + title)
        w("// " + "-" * 94)
        w()

    def pa(name, values, doc, kind="f64"):
        o.array(name, values, [103], doc, kind)

    def ps(name, values, doc, n=4, kind="f64"):
        o.array(name, values, [103, n], doc, kind, element_axis=True)

    # ---- global constants -----------------------------------------------------------------
    sec(
        "Global constants (`hamiltonian.json` `constants`, `electrostatics_spin.json` `constants`,\n"
        "// `exchange.json` `global_constants`, `classical_disp.json` `scalars`; spec §3.2)"
    )
    o.scalar(
        "AATOAU",
        hc["aatoau"],
        "Angstrom to bohr (mctc-lib `aatoau`, CODATA 2018; spec §1.2). Also\n"
        "`exchange.json` `global_constants.aatoau`.",
    )
    o.scalar(
        "GXTB_CN_KCN",
        hc["h0_cn_kcn"],
        "Steepness of the g-xTB erf CN, Rc = `PA_CN_RCOV`_A + `PA_CN_RCOV`_B (spec §2; H0\n"
        "self-energies, repulsion, first and second order, AES). Also\n"
        "`classical_disp.json` `scalars.repulsion.cn_kcn`.",
    )
    o.scalar(
        "GXTB_CN_CUTOFF",
        cn_cutoff,
        "Cutoff (bohr) of the g-xTB, basis, and EEQ-BC CNs (spec §2; axtb `cn.rs` `CN_CUTOFF`).",
    )
    o.scalar(
        "BASIS_CN_KCN",
        hc["basis_cn_kcn"],
        "Steepness of the q-vSZP basis CN, Rc = `QVSZP_COV_RADII`_A + `QVSZP_COV_RADII`_B (spec §2).",
    )
    o.array(
        "SQRT_CN_REG",
        hc["qeff_sqrt_reg"],
        [2],
        "Smoothed square root f(CN) = sqrt(CN + [0]) - [1] that replaces every sqrt(CN) of v1.1\n"
        "(spec §2; `qeff_sqrt_reg`, equal to `scalars.repulsion.sqrt_cn_regularisation`). The\n"
        "H0 self-energy keeps the raw CN.",
    )
    o.scalar(
        "H0_SHPOLY2_PREFACTOR",
        hc["h0_shpoly2_prefactor"],
        "Factor 2 of the linear term of the H0 distance polynomial,\n"
        "pi = 1 + 2 kp F x + `H0_SHPOLY4_PREFACTOR` kp F R x (spec §4.5).",
    )
    o.scalar(
        "H0_SHPOLY4_PREFACTOR",
        hc["h0_shpoly4_prefactor"],
        "Coefficient of the R^2/(rad_A + rad_B) term of the H0 distance polynomial (spec §4.5).",
    )
    o.scalar(
        "H0_KSHELL_DF_FACTOR",
        hc["h0_kshell_df_factor"],
        "Factor of the H0 shell factor K(l, l') of d-f pairs (spec §4.5, [D]).",
    )
    o.array(
        "H0_RAD_FACTOR",
        hc["h0_rad_factor"],
        [3],
        "H0 radii: rad(Z) = `D4_COVALENT_RAD_D3`[Z - 1] * [0] / [1] * [2], evaluated in this\n"
        "order, except `H0_RAD_OVERRIDES` (spec §4.5 `get_rad`).",
    )
    o.doc(
        "H0 radii (bohr) that replace the formula of `H0_RAD_FACTOR` for H, F, Ne: `(Z, rad)`\n"
        "(spec §4.5; axtb `model.rs` `Model::h0_rad`)."
    )
    w(
        f"pub const H0_RAD_OVERRIDES: [(u8, f64); 3] = "
        f"[{', '.join(f'({z}, {rust_f64(v)})' for z, v in overrides)}];"
    )
    w()
    o.scalar(
        "H0_ANISO_STEEP",
        aniso,
        "Steepness 1.5 of the damping of the H0 anisotropy term,\n"
        "1/2 [1 + erf(-1.5 (R_AB - Rbar_AB))] (spec §3.2, §4.5.1; axtb `h0.rs` `ANISO_STEEP`).",
    )
    e = hc["eeqbc"]
    o.scalar(
        "EEQBC_KCNRAD",
        e["kcnrad"],
        "EEQ-BC charge width w_A = rad_A (1 - kcnrad CN_A / CNavg_A^`EEQBC_NORM_EXP`) (spec §4.1).",
    )
    o.scalar(
        "EEQBC_KBC",
        e["kbc"],
        "EEQ-BC capacitance steepness: c_AB = sqrt(cap_A cap_B) 1/2 [1 + erf(-kbc (R - R^vdW)/R^vdW)]\n"
        "(spec §4.1).",
    )
    o.scalar(
        "EEQBC_NORM_EXP",
        e["norm_exp"],
        "EEQ-BC exponent of the distance and average-CN normalization (spec §4.1).",
    )
    o.scalar(
        "EEQBC_CN_EXP",
        e["cn_exp"],
        "EEQ-BC CN steepness: CN_A = sum_B 1/2 [1 + erf(-2 (R - Rc)/Rc^0.75)] (spec §2, §4.1).",
    )
    o.scalar("EEQBC_CUTOFF", e["cutoff"], "EEQ-BC cutoff (bohr; spec §4.1).")
    o.scalar(
        "EEQBC_RVDW_FACTOR",
        e["rvdw_factor"],
        "EEQ-BC vdW radius R^vdW_AB = R^D3_AB(bohr) * rvdw_factor * (s_A + s_B),\n"
        "s = `EEQBC_RVDW_SCALE` (spec §4.1).",
    )
    o.scalar(
        "EEQBC_EN_NORM",
        en_norm,
        "Electronegativity normalization of the EEQ-BC local charge, (EN_B - EN_A)/3.98 with\n"
        "EN = `PAULING_EN` (v1.1 spec §4.1, spec §4.1; axtb `eeqbc.rs` `EN_NORM`).",
    )

    fo, so, to, qo, ae = (
        ec["first_order"],
        ec["second_order"],
        ec["third_order"],
        ec["fourth_order"],
        ec["aes"],
    )
    if (
        fo["cn_smoothing"] != "sqrt(CN+1e-12)-1e-6"
        or so["average"] != "harmonic"
        or qo["prefactor"] != "1/24"
        or ae["rvdw_scale_average"] != "arithmetic"
    ):
        fail("unexpected descriptive entries in electrostatics_spin.json constants")
    o.scalar(
        "TB1_K_DIS",
        fo["k_dis"],
        "First-order charge switch k_dis as stored (`first_order.k_dis`); the energy uses\n"
        "k_dis / 2 = 0.0125: mu_l [1 + k^CN f(CN)] {1 + 0.0125 [erf(q - k_s) + erf(q + k_s)]} q_l\n"
        "(spec §3.2, §4.7).",
    )
    o.scalar("TB1_K_X", fo["k_x"], "First-order switch k_x (`first_order.k_x`; spec §3.2, §4.7).")
    o.scalar("TB1_K_S", fo["k_s"], "First-order switch offset k_s (`first_order.k_s`; spec §4.7).")
    o.scalar(
        "TB2_GEXP", so["gexp"], "Second-order kernel exponent (`second_order.gexp`; spec §4.8)."
    )
    o.scalar(
        "TB2_K_EXP",
        so["k_exp"],
        "Second-order kernel gamma = 1/(R + exp(-k_exp R)/eta), eta the harmonic mean of the\n"
        "shell Hubbard parameters (`second_order.k_exp`; spec §4.8).",
    )
    o.scalar(
        "TB3_K_ONSITE",
        to["k_onsite"],
        "Third-order onsite kernel tau = -k_onsite eta^2 (`third_order.k_onsite`; spec §4.11).",
    )
    o.scalar(
        "TB3_A",
        to["a"],
        "Third-order offsite kernel exponent: tau = b x (1 - a x/2) exp(-a x), x = R/eta\n"
        "(`third_order.a`; spec §4.11).",
    )
    o.scalar(
        "TB3_B", to["b"], "Third-order offsite kernel prefactor b (`third_order.b`; spec §4.11)."
    )
    o.scalar(
        "TB4_K4",
        qo["k4"],
        "Fourth order E = (1/24) sum_l k4 `PG_TB4_KSHELL`_l q_l^4 (`fourth_order.k4`; spec §4.12).",
    )
    o.array(
        "AES_K",
        [ae[k] for k in ("k3", "k5", "k7", "k9")],
        [4],
        "AES damping amplitudes k_n, n = 3, 5, 7, 9: g_n = 1/2 k_n [1 - erf(-s_n (R - Rbar))]/R^n\n"
        "(`aes.k3`..`k9`; spec §4.9).",
    )
    o.array(
        "AES_S",
        [ae[k] for k in ("s3", "s5", "s7", "s9")],
        [4],
        "AES damping steepness s_n, n = 3, 5, 7, 9 (`aes.s3`..`s9`; spec §4.9); Rbar is the\n"
        "shared vdW pair radius with the arithmetic mean of `PA_RVDW_SCALE`.",
    )
    o.scalar(
        "FOCK_ALPHA_FRSCALE",
        gc["alpha_frscale"],
        "Exchange short-range fraction alpha (MFX kernel and onsite exchange Lambda = alpha Lambda0;\n"
        "spec §4.13, §4.14).",
    )
    o.scalar(
        "FOCK_OMEGA",
        gc["omega"],
        "Range-separation parameter omega of the MFX kernel (spec §4.13).",
    )
    o.scalar(
        "FOCK_LRSCALE",
        gc["lrscale"],
        "Long-range fraction 1 - alpha of the MFX kernel (spec §4.13).",
    )
    o.scalar(
        "FOCK_SAME_SHELL_FACTOR",
        gc["same_shell_factor"],
        "g_ll' of a shell with itself on the same atom (spec §4.13).",
    )
    o.scalar("FOCK_KX1", gc["kx1"], "MFX kernel exponent constant k^x1 (spec §4.13).")
    o.scalar(
        "FOCK_KX2_PER_BOHR",
        gc["kx2_per_bohr"],
        "MFX kernel k^x2 as the program stores it, 0.0349817377 * autoaa; the program multiplies\n"
        "it by 1/2 (s_A + s_B) aatoau R^D3 (bohr), in this order (spec §3.2, §4.13).",
    )
    o.scalar("FOCK_GEXP", gc["gexp"], "Exchange `gexp` (`global_constants.gexp`).")
    r = cs["repulsion"]
    o.scalar(
        "REP_EXPONENT_1",
        r["exponent_1"],
        "Repulsion exponent of exp(-alpha_AB (R + R0_AB)^1.5) (spec §4.4).",
    )
    o.scalar(
        "REP_EXPONENT_2",
        r["exponent_2"],
        "Repulsion exponent of the Gaussian k_s exp(-k_a alpha_AB (R + R0_AB)^2) (spec §4.4).",
    )
    o.scalar(
        "REP_K_S", r["k_s (Gaussian prefactor)"], "Repulsion Gaussian prefactor k_s (spec §4.4)."
    )
    o.scalar(
        "REP_K_A",
        r["k_a (Gaussian exponent factor)"],
        "Repulsion Gaussian exponent factor k_a (spec §4.4).",
    )
    o.scalar(
        "REP_K_PEN_LIGHT",
        r["k_pen_Z_le_2"],
        "Repulsion kpen of H and He (Z <= 2); kpen_AB = 1/2 (kpen_A + kpen_B) (spec §4.4).",
    )
    o.scalar("REP_K_PEN_HEAVY", r["k_pen_Z_gt_2"], "Repulsion kpen of Z > 2 (spec §4.4).")
    o.scalar("REP_K3", r["k3"], "Repulsion coefficient k3 of (Rbar_AB/R)^3 (spec §4.4).")
    o.scalar("REP_K4", r["k4"], "Repulsion coefficient k4 of (Rbar_AB/R)^4 (spec §4.4).")
    o.scalar("REP_CUTOFF", r["cutoff_bohr"], "Repulsion pair cutoff (bohr; spec §4.4).")
    d = cs["revD4"]
    o.scalar(
        "D4SREV_DAMPING_2B",
        int(m.group(1)),
        "revD4 two-body damping selector (`new_damping(2, 2)`: screened rational; spec §4.15).",
        "u8",
    )
    o.scalar(
        "D4SREV_DAMPING_3B",
        int(m3.group(1)),
        "revD4 three-body damping selector (screened; spec §4.15).",
        "u8",
    )
    for key, doc in (
        ("s6", "revD4 s6 (spec §4.15)."),
        ("s8", "revD4 s8 (0: no C8 term; spec §4.15)."),
        ("s9", "revD4 three-body scaling s9 (spec §4.15)."),
        ("a1", "revD4 a1 (0; spec §4.15)."),
        ("a2", "revD4 a2: reff_AB = a2 1/2 [1 + erf(-a3 (R - a4 rho_AB))] (spec §4.15)."),
        ("a3", "revD4 a3 (spec §4.15)."),
        (
            "a4",
            "revD4 a4; rho_AB = sqrt(3 r4r2_A r4r2_B), r4r2 = `D4_SQRT_Z_R4_OVER_R2` (spec §4.15).",
        ),
        ("alp", "revD4 `alp` 16 (unused by the screened damping; spec §3.2)."),
        (
            "cn_kcn",
            "revD4 CN steepness, Rc = `D4_COVALENT_RAD_D3`_A + `D4_COVALENT_RAD_D3`_B (spec §2).",
        ),
    ):
        o.scalar("D4SREV_" + key.upper(), d[key], doc)
    cut = d["cutoffs_bohr"]
    o.scalar("D4SREV_CUTOFF_CN", cut["cn"], "revD4 CN cutoff (bohr; spec §2, §3.2).")
    o.scalar("D4SREV_CUTOFF_TWO_BODY", cut["two_body"], "revD4 two-body cutoff (bohr; spec §4.15).")
    o.scalar(
        "D4SREV_CUTOFF_THREE_BODY", cut["three_body"], "revD4 three-body cutoff (bohr; spec §4.15)."
    )

    # ---- shell factors ------------------------------------------------------------------------
    sec("Angular-momentum factors (`pg_*`; spec §3.2)")
    o.array(
        "PG_H0_KSHELL",
        g["pg_h0_kshell"],
        [4],
        "H0 shell factors k_l, K(l, l') = 1/2 (k_l + k_l') (`pg_h0_kshell`; spec §4.5).",
    )
    o.array(
        "PG_H0_SHPOLY2",
        g["pg_h0_shpoly2"],
        [4],
        "Shell factors F_l of the H0 distance polynomial (`pg_h0_shpoly2`; spec §4.5).",
    )
    o.array(
        "PG_TB3_KSHELL",
        ea["pg_tb3_kshell"],
        [4],
        "Third-order shell factors, Gamma_l = `PA_TB3_HUBBARD_DERIVS` kshell_l (spec §4.11).",
    )
    o.array("PG_TB4_KSHELL", ea["pg_tb4_kshell"], [4], "Fourth-order shell factors (spec §4.12).")
    o.array(
        "PG_FOCK_OFFDIAG_L",
        ex["pg_fock_offdiag_l"],
        [4],
        "Off-diagonal factors G_l of the MFX kernel, g_ll' = sqrt(G_l G_l') (spec §4.13).",
    )
    o.array(
        "PG_FOCK_KQ",
        ex["pg_fock_kq"],
        [4],
        "Charge coefficients kq_l of the onsite exchange integrals,\n"
        "Lambda = 0.15 Lambda0 [1 - 1/2 (kq_l q_l + kq_l' q_l')] (spec §4.14).",
    )

    # ---- element parameters ---------------------------------------------------------------------
    sec("Element parameters (`hamiltonian.json` `gxtb`; spec §3.1)")
    pa(
        "PA_NSHELL",
        g["pa_nshell"],
        "Shells used per element (`pa_nshell`): the first `PA_NSHELL` q-vSZP shells (spec §3.1).\n"
        "Also in `electrostatics_spin.json` and `exchange.json`.",
        "u8",
    )
    pa(
        "PA_CN_RCOV",
        g["pa_cn_rcov"],
        "g-xTB CN radii (bohr, `pa_cn_rcov`), Rc = rcov_A + rcov_B (spec §2). Also in\n"
        "`classical_disp.json`.",
    )
    pa(
        "PA_CN_AVERAGE",
        g["pa_cn_average"],
        "`pa_cn_average`: only read by the program's parameter export; equal to `EEQBC_AVG_CN`,\n"
        "unused by the energy (spec §3.1, [D]).",
    )
    ps(
        "PS_H0_SELFENERGY",
        g["ps_h0_selfenergy"],
        "H0 self-energies se (Eh, `ps_h0_selfenergy`): se_l,A = se - se_cn CN_A, raw g-xTB CN (spec §4.5).",
    )
    ps(
        "PS_H0_SELFENERGY_CN",
        g["ps_h0_selfenergy_cn"],
        "CN coefficients se_cn of the H0 self-energies (`ps_h0_selfenergy_cn`; spec §4.5).",
    )
    pa(
        "PA_H0_SHPOLY2",
        g["pa_h0_shpoly2"],
        "Element factor kp of the H0 distance polynomial (`pa_h0_shpoly2`; spec §4.5).",
    )
    ps(
        "PS_H0_DIAT_SCALE",
        g["ps_h0_diat_scale"],
        "Diatomic-frame scales k_sigma, k_pi, k_delta of the H0 overlap, combined by harmonic means\n"
        "(0 if either is 0) (`ps_h0_diat_scale`, columns sigma, pi, delta; spec §4.5).",
        n=3,
    )
    ps(
        "PS_H0_QVSZP_EXP_SCAL",
        g["ps_h0_qvszp_exp_scal"],
        "Exponent scale of the H0 basis (`ps_h0_qvszp_exp_scal`; spec §4.2, §4.5).",
    )
    pa(
        "PA_H0_QVSZP_K0_SCAL",
        g["pa_h0_qvszp_k0_scal"],
        "Scale of the q-vSZP k0 of the H0 basis (`pa_h0_qvszp_k0_scal`; spec §4.2).",
    )
    pa(
        "PA_H0_QVSZP_K2_SCAL",
        g["pa_h0_qvszp_k2_scal"],
        "Scale of the q-vSZP k2 of the H0 basis (`pa_h0_qvszp_k2_scal`; spec §4.2).",
    )
    pa(
        "PA_H0_QVSZP_K3_SCAL",
        g["pa_h0_qvszp_k3_scal"],
        "Scale of the q-vSZP k3 of the H0 basis (`pa_h0_qvszp_k3_scal`; spec §4.2; k1 unscaled).",
    )
    pa(
        "PA_H0_DIP_SCALE",
        g["pa_h0_dip_scale"],
        "Strength of the H0 anisotropy term, s_AB = 1/2 (s_A + s_B) (`pa_h0_dip_scale`; spec §4.5.1).",
    )
    pa(
        "PA_RVDW_SCALE",
        g["pa_rvdw_scale"],
        "Scale s of the shared van der Waals pair radius Rbar_AB = 1/2 (s_A + s_B) R^D3_AB (bohr),\n"
        "R^D3 = `VDW_RAD_PACKED` * `AATOAU` (`pa_rvdw_scale`; spec §3.2): H0 anisotropy, AES,\n"
        "repulsion, MFX, bond-order correction. Identical in all four JSON files.",
    )
    ps(
        "PS_ACP_LEVEL",
        g["ps_acp_level"],
        "ACP projector weights w (Eh, `ps_acp_level`), per projector slot k < `PA_NACP` (spec §4.6).",
    )
    ps(
        "PS_ACP_EXP",
        g["ps_acp_exp"],
        "ACP projector exponents (`ps_acp_exp`), per projector slot (spec §4.6).",
    )
    pa("PA_NACP", g["pa_nacp"], "Number of ACP projectors (`pa_nacp`; spec §4.6).", "u8")
    ps(
        "PA_L_ACP",
        g["pa_l_acp"],
        "Angular momenta of the ACP projectors (`pa_l_acp`), per projector slot; slots from\n"
        "`PA_NACP` on are unused (spec §4.6).",
        kind="u8",
    )
    ps(
        "PS_REFERENCE_OCC",
        g["ps_reference_occ"],
        "Reference shell occupations n^ref_l (`ps_reference_occ`): shell charges q_l = n^ref_l -\n"
        "population; electron count N = sum n^ref - Q, not integral (spec §1.2, §3.1, §4.7).\n"
        "Also in `electrostatics_spin.json`.",
    )
    ps(
        "PS_TB1_ZEFFSH",
        g["ps_tb1_zeffsh"],
        "Aufbau valence electrons per shell Z_l (`ps_tb1_zeffsh`); second-order cross term\n"
        "r_l = n^ref_l - Z_l (spec §4.8). Unlike the other `PS_*` arrays it has the 10 d electrons of\n"
        "Zn, Cd, Hg in the third shell, beyond `PA_NSHELL`. Also in `electrostatics_spin.json`.",
    )

    sec("Increments and repulsion (`classical_disp.json` `arrays`; spec §4.3, §4.4)")
    for key, doc in (
        ("pa_increment", "Atomic energy increments (Eh, `pa_increment`; spec §4.3)."),
        (
            "pa_rep_alpha",
            "Repulsion alpha0: alpha_A = alpha0 (1 + `PA_REP_CN` f(CN_A)),\n"
            "alpha_AB = alpha_A alpha_B/(alpha_A + alpha_B) (`pa_rep_alpha`; spec §4.4).",
        ),
        (
            "pa_rep_zeff",
            "Repulsion charge Z0: z_A = Z0 (1 - `PA_REP_Q` q_A), q the SCF Mulliken charges\n"
            "(`pa_rep_zeff`; spec §4.4).",
        ),
        ("pa_rep_cn", "CN coefficient of the repulsion exponent (`pa_rep_cn`; spec §4.4)."),
        ("pa_rep_q", "Charge coefficient of the repulsion charge (`pa_rep_q`; spec §4.4)."),
        (
            "pa_rep_roffset",
            "Repulsion distance offset (bohr), R0_AB = sqrt(R0_A R0_B)\n"
            "(`pa_rep_roffset`; spec §4.4).",
        ),
        (
            "pa_rep_k1",
            "Repulsion k1 (bohr), k1_AB = 1/2 (k1_A + k1_B), enters k1_AB/R (`pa_rep_k1`; spec §4.4).",
        ),
    ):
        pa(key.upper(), fortran(ca[key], [103], key), doc)

    sec("Charge-dependent terms and spin (`electrostatics_spin.json` `arrays`; spec §4.7-§4.12)")
    ps(
        "PS_TB1_IPEA",
        ea["ps_tb1_ipea"],
        "First-order shell chemical potentials mu_l (`ps_tb1_ipea`; spec §4.7).",
    )
    pa(
        "PA_TB1_IPEA_CN",
        ea["pa_tb1_ipea_cn"],
        "CN coefficient of the first order (`pa_tb1_ipea_cn`; spec §4.7).",
    )
    ps(
        "PS_TB2_SHELL_HUBBARD",
        ea["ps_tb2_shell_hubbard"],
        "Second-order shell scaling: U'_l = shell_hubbard_l `PA_HUBBARD_PARAMETER` [1 + `PA_TB2_HUBBARD_CN`\n"
        "f(CN)] (`ps_tb2_shell_hubbard`; spec §4.8).",
    )
    pa(
        "PA_TB2_HUBBARD_CN",
        ea["pa_tb2_hubbard_cn"],
        "CN coefficient of U'_l (`pa_tb2_hubbard_cn`; spec §4.8).",
    )
    pa(
        "PA_HUBBARD_PARAMETER",
        ea["pa_hubbard_parameter"],
        "Element hardness, factor of U'_l (spec §4.8) and U^x_l (spec §4.13) (`pa_hubbard_parameter`).\n"
        "Also in `exchange.json`.",
    )
    pa(
        "PA_TB3_HUBBARD_DERIVS",
        ea["pa_tb3_hubbard_derivs"],
        "Third-order Hubbard derivatives Gamma_A (`pa_tb3_hubbard_derivs`; spec §4.11).",
    )
    pa(
        "PA_AES_DIP_SCALE",
        ea["pa_aes_dip_scale"],
        "CN scaling of the AES atomic dipoles, d' = [1 + s f(CN)] d (`pa_aes_dip_scale`; spec §4.9).",
    )
    pa(
        "PA_WLL_SCALE",
        ea["pa_wll_scale"],
        "Spin-constant scale k^W, W = k^W W0 (`pa_wll_scale`; spec §4.10).",
    )
    ps(
        "SPIN_CONSTANTS_WB97MV",
        ea["spin_constants_wb97mv"],
        "Spin constants W0 (`tblite_data_spin::spin_constants_wb97mv`), packed (l, l'): ss sp sd sf\n"
        "pp pd pf dd df ff, index `SPIN_LIDX[l][l'] - 1` (spec §3.3, §4.10).",
        n=10,
    )
    o.array(
        "SPIN_LIDX",
        ea["spin_lidx"],
        [4, 4],
        "1-based packed index of (l, l') in `SPIN_CONSTANTS_WB97MV` (`spin_lidx`).",
        "u8",
    )

    sec("Exchange (`exchange.json`; spec §4.13, §4.14)")
    ps(
        "PS_FOCK_SHELL_HUBBARD",
        ex["ps_fock_shell_hubbard"],
        "Exchange shell scaling, U^x_l = shell_hubbard_l `PA_HUBBARD_PARAMETER` (`ps_fock_shell_hubbard`;\n"
        "spec §4.13).",
    )
    ps(
        "PS_FOCK_AVG_EXP",
        ex["ps_fock_avg_exp"],
        "Exponents xi_l of the general average of the MFX kernel, xi = max(xi_l, xi_l')\n"
        "(`ps_fock_avg_exp`; spec §4.13). Nonzero (1.0) also beyond `PA_NSHELL` for some elements.",
    )
    pa(
        "PA_FOCK_CSCALE",
        ex["pa_fock_cscale"],
        "Bond-order correction strength, cbar = 1/2 (c_A + c_B) (`pa_fock_cscale`; spec §4.13.1).",
    )
    pa(
        "PA_FOCK_CRAD",
        ex["pa_fock_crad"],
        "Bond-order correction radius (bohr), rbar = sqrt(r_A r_B) (`pa_fock_crad`; spec §4.13.1).",
    )
    ps(
        "ONECXINTS",
        ex["onecxints"],
        "Onsite exchange integrals Lambda0 (`tblite_data_onecxints`), packed (l, l'): ss sp sd sf pp\n"
        "pd pf dd df ff (ss = 0), index `ONECXINTS_LIDX[l][l'] - 1`; unscaled (spec §3.3, §4.14).",
        n=10,
    )
    o.array(
        "ONECXINTS_LIDX",
        ex["onecxints_lidx"],
        [4, 4],
        "1-based packed index of (l, l') in `ONECXINTS` (`onecxints_lidx`).",
        "u8",
    )

    sec("q-vSZP basis (`hamiltonian.json` `qvszp`; spec §3.3, §4.2, v1.1 spec §4.2)")
    pa(
        "QVSZP_NSHELL",
        q["nshell_table"],
        "Shells of the q-vSZP table (`tblite_basis_qvszp` `nshell`); includes polarization shells\n"
        "g-xTB does not use (it uses the first `PA_NSHELL`; spec §3.3).",
        "u8",
    )
    ps("QVSZP_N_PRIM", q["n_prim"], "Primitives per shell (`n_prim`).", kind="u8")
    ps("QVSZP_ANG_SHELL", q["ang_shell"], "Angular momentum per shell (`ang_shell`).", kind="u8")
    ps(
        "QVSZP_PRINCIPAL_QUANTUM_NUMBER",
        q["principal_quantum_number"],
        "Principal quantum number per shell (`principal_quantum_number`).",
        kind="u8",
    )
    for key, name, doc in (
        ("exponents", "QVSZP_EXPONENTS", "Primitive exponents (`exponents`)"),
        ("c0", "QVSZP_C0", "Contraction coefficients c0 (`coefficients`)"),
        (
            "c1",
            "QVSZP_C1",
            "Environment coefficients c1 (`coefficients_env`) of the charge-adapted\ncontraction",
        ),
    ):
        o.array(
            name,
            q[key],
            [103, 4, 12],
            doc + ", `[Z - 1][shell][primitive]`; slots from `QVSZP_N_PRIM` on are 0.0.",
            element_axis=True,
        )
    for key, doc in (
        ("k0", "q_eff = k0 (q - k1 q^2) + k2 f(CN_basis) + k3 q CN_basis: k0 (`p_k0`; spec §4.2)."),
        ("k1", "q_eff coefficient k1 (`p_k1`; spec §4.2)."),
        ("k2", "q_eff coefficient k2 (`p_k2`; spec §4.2)."),
        ("k3", "q_eff coefficient k3 (`p_k3`; spec §4.2)."),
        ("cov_radii", "Radii (bohr) of the basis CN, Rc = R_A + R_B (`qvszp_cov_radii`; spec §2)."),
    ):
        pa("QVSZP_" + key.upper(), q[key], doc)

    sec(
        "EEQ-BC charges (`hamiltonian.json` `eeqbc`: multicharge `eeqbc2025`, 2.0.1 build; spec §4.1)"
    )
    for key, doc in (
        ("chi", "electronegativity chi, x = -chi + kcnchi CN + kqchi q^loc"),
        ("eta", "hardness eta, A_AA = (eta + sqrt(2/pi)/w) C_AA + 1"),
        ("rad", "charge width rad"),
        ("kcnchi", "CN coefficient of chi"),
        ("kqchi", "local-charge coefficient of chi"),
        ("cap", "bond capacitance"),
        ("cov_radii", "CN radius (bohr), Rc = r_A + r_B"),
        ("avg_cn", "average CN CNavg"),
        ("rvdw_scale", "van der Waals radius scale s (with `EEQBC_RVDW_FACTOR`)"),
    ):
        pa("EEQBC_" + key.upper(), eq[key], f"EEQ-BC {doc} (`eeqbc_{key}`; spec §4.1).")
    pa(
        "PAULING_EN",
        pauling,
        "Pauling electronegativities of the EEQ-BC local charge, with multicharge's actinide values\n"
        "(program symbol `com_mp_pen_`; v1.1 spec §3, spec §4.1). From axtb's `data/v1_1.rs`\n"
        "(not in the JSON files; read from the g-xTB 1.1.0 binary, used unchanged by axtb for 2.0.1).",
    )

    sec("Van der Waals pair radii (spec §3.2)")
    o.array(
        "VDW_RAD_PACKED",
        vdwrad,
        [103 * 104 // 2],
        "D3 van der Waals pair radii R^D3 in Angstrom (mctc-lib `vdwrad`), packed lower triangle\n"
        "for Z <= 103: index `hi * (hi - 1) / 2 + lo - 1`, hi = max(Z_A, Z_B), lo = min(Z_A, Z_B).\n"
        "The program uses them in bohr (times `AATOAU`) for the shared radius (`PA_RVDW_SCALE`) and\n"
        "the EEQ-BC capacitance (spec §3.2, §4.1). From axtb's `data/v1_1.rs` (program symbol\n"
        "`data_vdwrad_mp_vdwrad_`; not in the JSON files).",
    )

    sec(
        "revD4 reference data (`classical_disp.json` `arrays`: dftd4 `d4srev`, `dftd4_data_*`;\n"
        "// spec §3.3, §4.15, v1.1 spec §4.15)"
    )
    for key, shape, doc, kind in (
        (
            "d4srev_gxtbq",
            [7, 118],
            "Reference charges of g-xTB 2.0.1 (`gxtbq`), `[Z - 1][reference]`.",
            "f64",
        ),
        (
            "d4srev_gxtbh",
            [7, 118],
            "Charges of the hydrogen-subtracted secondary systems (`gxtbh`).",
            "f64",
        ),
        (
            "d4srev_refcovcn",
            [7, 118],
            "Reference covalent CNs (`refcovcn`), the weights' reference CNs.",
            "f64",
        ),
        (
            "d4srev_refcn",
            [7, 118],
            "Reference CNs (`refcn`), counted for the number of Gaussians.",
            "f64",
        ),
        ("d4srev_refn", [118], "Number of reference systems (`refn`).", "u8"),
        (
            "d4srev_refsys",
            [7, 118],
            "Secondary system (1-based, 0: none) of each reference (`refsys`).",
            "u8",
        ),
        ("d4srev_ascale", [7, 118], "Polarizability scale of each reference (`ascale`).", "f64"),
        ("d4srev_hcount", [7, 118], "Hydrogen count of each reference (`hcount`).", "f64"),
        ("d4srev_sscale", [17], "Scale of the secondary systems (`sscale`).", "f64"),
        (
            "d4srev_secaiw",
            [23, 17],
            "Polarizabilities of the secondary systems at the 23 imaginary\n"
            "frequencies (`secaiw`), `[system - 1][frequency]`.",
            "f64",
        ),
        (
            "d4srev_alphaiw",
            [23, 7, 118],
            "Reference polarizabilities (`alphaiw`),\n`[Z - 1][reference][frequency]`.",
            "f64",
        ),
        (
            "d4_tanh_params",
            [4, 118],
            "Charge function n(q) = a + b tanh(c q + d): `[Z - 1][a, b, c, d]`\n(`tanh_params`).",
            "f64",
        ),
        (
            "d4_covalent_rad_d3",
            [118],
            "revD4 CN radii (bohr): 4/3 Pyykko radii / 0.529177210903\n"
            "(`covalent_rad_d3`); also the H0 radii (`H0_RAD_FACTOR`).",
            "f64",
        ),
        (
            "d4_weight_factors",
            [118, 118],
            "Pair weighting factors wf(Z_A, Z_B) of the Gaussian weights\n"
            "(`weight_factors`), `[Z_B - 1][Z_A - 1]` (symmetric).",
            "f64",
        ),
        ("d4_r4_over_r2", [118], "dftd4 `r4_over_r2`.", "f64"),
        (
            "d4_sqrt_z_r4_over_r2",
            [118],
            "dftd4 `sqrt_z_r4_over_r2`, the r4r2 of the damping radius\n"
            "rho_AB = sqrt(3 r4r2_A r4r2_B).",
            "f64",
        ),
        (
            "d4_freq",
            [23],
            "Imaginary frequency grid of the Casimir-Polder integration (`freq`).",
            "f64",
        ),
    ):
        nested = fortran(ca[key], shape, key)
        dims = list(reversed(shape))
        o.array(
            key.upper(),
            nested,
            dims,
            "revD4: " + doc + " (spec §3.3, §4.15)",
            kind,
            element_axis=(dims[0] == 118 and len(dims) > 1),
        )

    return "\n".join(o.lines).rstrip("\n") + "\n"


def main() -> None:
    args = sys.argv[1:]
    check = "--check" in args
    args = [a for a in args if a != "--check"]
    if len(args) != 2:
        raise SystemExit(__doc__)
    axtb, repo = Path(args[0]), Path(args[1])
    text = generate(axtb).encode("utf-8")
    out = repo / OUTPUT
    if check:
        current = out.read_bytes() if out.is_file() else None
        if current != text:
            print(f"{out} is not up to date (run tools/params/gen_gxtb.py)")
            sys.exit(1)
        print(f"{out} is up to date")
        return
    out.write_bytes(text)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()

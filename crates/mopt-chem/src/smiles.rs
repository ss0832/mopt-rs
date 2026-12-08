//! SMILES: a parser of OpenSMILES (opensmiles.org, the specification of C. A. James et al.;
//! D. Weininger, J. Chem. Inf. Comput. Sci. 1988, 28, 31-36) and a writer (not canonical).
//!
//! The parser reads atoms of the organic subset (`B C N O P S F Cl Br I`, aromatic
//! `b c n o p s`, the wildcard `*`) and in brackets (isotope, element or aromatic `se as te`,
//! chirality `@ @@ @TH1 @TH2`, hydrogen count, charge `+ ++ +2 - -- -2`, atom class `:n`),
//! bonds `- = # $ : / \` and the dative bond `->`/`<-`, ring closures `1`..`9`, `%nn` and
//! `%(nnn)`, branches, and `.` between molecules. It is a recursive descent parser that keeps,
//! for every atom, its neighbours in the order of the string (the preceding atom, the implicit
//! hydrogen, the ring closures at their digits, the branches and the next atom), as the parser
//! of chematic-smiles 0.4.29 (kent-tokyo, MIT; vendored by mmff-rs 0.2.9) does for its stereo
//! centres.
//!
//! After the string: a Kekule form of the aromatic bonds and the hydrogens of the organic
//! subset ([`crate::perceive`]), aromaticity by the Hueckel rule (so that `c1ccccc1` and
//! `C1=CC=CC=C1` give the same graph), the tetrahedral centres (an `@` on an atom of three
//! neighbours and no hydrogen takes the lone pair as the implicit neighbour), and the
//! configuration of double bonds from `/` and `\` (for a bond written `x/y`, `y` lies above `x`;
//! the substituents of a double bond are trans when the marks, both read outwards from the double
//! bond, differ). Unsupported stereo (`@SP`, `@TB`, `@OH`, `@AL`) is read and dropped.
//!
//! MultiOptPy: no counterpart (new in mopt-rs).
//!
//! This file is part of mopt-rs.
//! Copyright (C) 2023-2026 ss0832
//! SPDX-License-Identifier: GPL-3.0-or-later

use std::collections::BTreeMap;

use crate::element;
use crate::error::ChemError;
use crate::mol::{Atom, BondOrder, CisTrans, Molecule, Tetrahedral, IMPLICIT};
use crate::perceive::{self, HydrogenRule};

/// The most atoms of a string.
const MAX_ATOMS: usize = 100_000;
/// The deepest nesting of branches.
const MAX_DEPTH: usize = 500;

/// A bond symbol of the string.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Symbol {
    Order(BondOrder),
    /// `/`
    Up,
    /// `\`
    Down,
}

/// A neighbour in the order of the string.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Entry {
    Atom(usize),
    Implicit,
    /// A ring opened at the atom, closed later (index of the open ring record).
    Ring(usize),
}

struct OpenRing {
    atom: usize,
    symbol: Option<Symbol>,
    record: usize,
}

struct Parser<'a> {
    s: &'a [u8],
    pos: usize,
    depth: usize,
    mol: Molecule,
    bracket: Vec<bool>,
    chiral: Vec<Option<bool>>,
    order: Vec<Vec<Entry>>,
    has_from: Vec<bool>,
    /// `(from, up)` of the bonds with `/` or `\`, by bond.
    direction: Vec<Option<(usize, bool)>>,
    rings: BTreeMap<u32, OpenRing>,
    /// The partner of every ring record once closed.
    ring_partner: Vec<usize>,
}

/// Parse a SMILES string into a molecular graph (implicit hydrogens in [`Atom::hydrogens`]).
pub fn parse(s: &str) -> Result<Molecule, ChemError> {
    let text = s.trim();
    // A name after white space (`CCO ethanol`) is not part of the string.
    let text = text.split_whitespace().next().unwrap_or("");
    if text.is_empty() {
        return Err(ChemError::Smiles {
            position: 0,
            message: "empty string".into(),
        });
    }
    let mut p = Parser {
        s: text.as_bytes(),
        pos: 0,
        depth: 0,
        mol: Molecule::new(),
        bracket: Vec::new(),
        chiral: Vec::new(),
        order: Vec::new(),
        has_from: Vec::new(),
        direction: Vec::new(),
        rings: BTreeMap::new(),
        ring_partner: Vec::new(),
    };
    p.parse_all()?;
    p.finish()
}

impl Parser<'_> {
    fn error<T>(&self, message: impl Into<String>) -> Result<T, ChemError> {
        Err(ChemError::Smiles {
            position: self.pos,
            message: message.into(),
        })
    }

    fn peek(&self) -> Option<u8> {
        self.s.get(self.pos).copied()
    }

    fn peek_at(&self, k: usize) -> Option<u8> {
        self.s.get(self.pos + k).copied()
    }

    fn parse_all(&mut self) -> Result<(), ChemError> {
        loop {
            self.chain(None)?;
            match self.peek() {
                None => break,
                Some(b'.') => {
                    self.pos += 1;
                    if self.peek().is_none() {
                        return self.error("nothing after '.'");
                    }
                }
                Some(c) => return self.error(format!("unexpected '{}'", c as char)),
            }
        }
        if let Some((n, _)) = self.rings.iter().next() {
            return self.error(format!("ring {n} is not closed"));
        }
        Ok(())
    }

    /// One chain; `prev` is the atom it hangs from and the bond symbol to it.
    fn chain(&mut self, prev: Option<(usize, Option<Symbol>)>) -> Result<(), ChemError> {
        let Some(mut cur) = self.atom(prev)? else {
            return self.error("an atom is expected");
        };
        loop {
            match self.peek() {
                Some(b'(') => {
                    if self.depth >= MAX_DEPTH {
                        return self.error("branches nested too deeply");
                    }
                    self.pos += 1;
                    self.depth += 1;
                    let symbol = self.bond_symbol();
                    self.chain(Some((cur, symbol)))?;
                    self.depth -= 1;
                    if self.peek() != Some(b')') {
                        return self.error("')' is expected");
                    }
                    self.pos += 1;
                }
                Some(b'0'..=b'9' | b'%') => self.ring(cur, None)?,
                Some(b'-' | b'=' | b'#' | b'$' | b':' | b'/' | b'\\' | b'<') => {
                    let Some(symbol) = self.bond_symbol() else {
                        return self.error("a bond is expected");
                    };
                    match self.peek() {
                        Some(b'0'..=b'9' | b'%') => self.ring(cur, Some(symbol))?,
                        _ => match self.atom(Some((cur, Some(symbol))))? {
                            Some(next) => cur = next,
                            None => return self.error("an atom is expected after the bond"),
                        },
                    }
                }
                Some(b')' | b'.') | None => return Ok(()),
                _ => match self.atom(Some((cur, None)))? {
                    Some(next) => cur = next,
                    None => return Ok(()),
                },
            }
        }
    }

    fn bond_symbol(&mut self) -> Option<Symbol> {
        let c = self.peek()?;
        if c == b'-' && self.peek_at(1) == Some(b'>') || c == b'<' && self.peek_at(1) == Some(b'-')
        {
            self.pos += 2;
            return Some(Symbol::Order(BondOrder::Dative));
        }
        let symbol = match c {
            b'-' => Symbol::Order(BondOrder::Single),
            b'=' => Symbol::Order(BondOrder::Double),
            b'#' => Symbol::Order(BondOrder::Triple),
            b'$' => Symbol::Order(BondOrder::Quadruple),
            b':' => Symbol::Order(BondOrder::Aromatic),
            b'/' => Symbol::Up,
            b'\\' => Symbol::Down,
            _ => return None,
        };
        self.pos += 1;
        Some(symbol)
    }

    fn ring_number(&mut self) -> Result<u32, ChemError> {
        match self.peek() {
            Some(b'%') => {
                self.pos += 1;
                if self.peek() == Some(b'(') {
                    self.pos += 1;
                    let start = self.pos;
                    while self.peek().is_some_and(|c| c.is_ascii_digit()) {
                        self.pos += 1;
                    }
                    let digits = std::str::from_utf8(&self.s[start..self.pos]).unwrap_or("");
                    if self.peek() != Some(b')') || digits.is_empty() {
                        return self.error("a ring number %(n) is expected");
                    }
                    self.pos += 1;
                    digits
                        .parse()
                        .or_else(|_| self.error("ring number too large"))
                } else {
                    let (Some(a), Some(b)) = (self.peek(), self.peek_at(1)) else {
                        return self.error("two digits are expected after '%'");
                    };
                    if !a.is_ascii_digit() || !b.is_ascii_digit() {
                        return self.error("two digits are expected after '%'");
                    }
                    self.pos += 2;
                    Ok(u32::from(a - b'0') * 10 + u32::from(b - b'0'))
                }
            }
            Some(c) if c.is_ascii_digit() => {
                self.pos += 1;
                Ok(u32::from(c - b'0'))
            }
            _ => self.error("a ring number is expected"),
        }
    }

    fn ring(&mut self, cur: usize, symbol: Option<Symbol>) -> Result<(), ChemError> {
        let n = self.ring_number()?;
        if let Some(open) = self.rings.remove(&n) {
            if open.atom == cur {
                return self.error(format!("ring {n} closes on its own atom"));
            }
            if self.mol.bond_between(open.atom, cur).is_some() {
                return self.error(format!("ring {n} repeats a bond"));
            }
            let chosen = match (open.symbol, symbol) {
                (Some(Symbol::Order(a)), Some(Symbol::Order(b))) if a != b => {
                    return self.error(format!("the two ends of ring {n} have different bonds"));
                }
                (Some(a), _) => Some((a, open.atom)),
                (None, Some(b)) => Some((b, cur)),
                (None, None) => None,
            };
            self.ring_partner[open.record] = cur;
            for e in &mut self.order[open.atom] {
                if *e == Entry::Ring(open.record) {
                    *e = Entry::Atom(cur);
                }
            }
            self.connect(open.atom, cur, chosen);
            self.order[cur].push(Entry::Atom(open.atom));
        } else {
            let record = self.ring_partner.len();
            self.ring_partner.push(usize::MAX);
            self.order[cur].push(Entry::Ring(record));
            self.rings.insert(
                n,
                OpenRing {
                    atom: cur,
                    symbol,
                    record,
                },
            );
        }
        Ok(())
    }

    /// Add the bond `u`-`v` (the symbol and the atom it was written after).
    fn connect(&mut self, u: usize, v: usize, symbol: Option<(Symbol, usize)>) {
        let both_aromatic = self.mol.atoms[u].aromatic && self.mol.atoms[v].aromatic;
        let order = match symbol.map(|(s, _)| s) {
            Some(Symbol::Order(o)) => o,
            Some(Symbol::Up | Symbol::Down) | None => {
                if both_aromatic {
                    BondOrder::Aromatic
                } else {
                    BondOrder::Single
                }
            }
        };
        self.mol.add_bond(u, v, order);
        self.direction.push(match symbol {
            Some((Symbol::Up, from)) => Some((from, true)),
            Some((Symbol::Down, from)) => Some((from, false)),
            _ => None,
        });
    }

    /// One atom (with its bond to `prev`); `None` when there is none here.
    fn atom(&mut self, prev: Option<(usize, Option<Symbol>)>) -> Result<Option<usize>, ChemError> {
        let Some(c) = self.peek() else {
            return Ok(None);
        };
        let (atom, h, chiral) = match c {
            b'[' => {
                let (a, h, ch) = self.bracket_atom()?;
                (a, Some(h), ch)
            }
            b'*' => {
                self.pos += 1;
                (Atom::new(0), None, None)
            }
            b'B' | b'C' | b'N' | b'O' | b'P' | b'S' | b'F' | b'I' => {
                self.pos += 1;
                let z = match (c, self.peek()) {
                    (b'C', Some(b'l')) => {
                        self.pos += 1;
                        17
                    }
                    (b'B', Some(b'r')) => {
                        self.pos += 1;
                        35
                    }
                    _ => element::atomic_number(&(c as char).to_string()).unwrap_or(0),
                };
                (Atom::new(z), None, None)
            }
            b'b' | b'c' | b'n' | b'o' | b'p' | b's' => {
                self.pos += 1;
                let z = match c {
                    b'b' => 5,
                    b'c' => 6,
                    b'n' => 7,
                    b'o' => 8,
                    b'p' => 15,
                    _ => 16,
                };
                let mut a = Atom::new(z);
                a.aromatic = true;
                (a, None, None)
            }
            _ => return Ok(None),
        };
        if self.mol.atoms.len() >= MAX_ATOMS {
            return self.error("too many atoms");
        }
        let i = self.mol.add_atom(atom);
        self.bracket.push(h.is_some());
        if let Some(h) = h {
            self.mol.atoms[i].hydrogens = h;
        }
        self.chiral.push(chiral);
        self.order.push(Vec::new());
        self.has_from.push(prev.is_some());
        if let Some((p, symbol)) = prev {
            self.connect(p, i, symbol.map(|s| (s, p)));
            self.order[p].push(Entry::Atom(i));
            self.order[i].push(Entry::Atom(p));
        }
        if h.is_some_and(|h| h > 0) {
            self.order[i].push(Entry::Implicit);
        }
        Ok(Some(i))
    }

    fn digits(&mut self) -> Option<u32> {
        let start = self.pos;
        while self.peek().is_some_and(|c| c.is_ascii_digit()) {
            self.pos += 1;
        }
        std::str::from_utf8(&self.s[start..self.pos])
            .ok()
            .and_then(|d| d.parse().ok())
    }

    /// `[...]`: the atom, its hydrogen count and its chirality.
    fn bracket_atom(&mut self) -> Result<(Atom, u8, Option<bool>), ChemError> {
        self.pos += 1;
        let isotope = self.digits().unwrap_or(0);
        let mut atom;
        match self.peek() {
            Some(b'*') => {
                self.pos += 1;
                atom = Atom::new(0);
            }
            Some(c) if c.is_ascii_alphabetic() => {
                let lower = c.is_ascii_lowercase();
                let first = (c.to_ascii_uppercase() as char).to_string();
                let two = self
                    .peek_at(1)
                    .filter(u8::is_ascii_lowercase)
                    .map(|d| format!("{first}{}", d as char));
                let aromatic_two = |s: &str| matches!(s, "Se" | "As" | "Te" | "Si");
                let (z, len) = match two.as_deref().and_then(|t| {
                    element::atomic_number(t)
                        .filter(|_| !lower || aromatic_two(t))
                        .map(|z| (z, 2))
                }) {
                    Some(found) => found,
                    None => match element::atomic_number(&first) {
                        Some(z) => (z, 1),
                        None => return self.error("unknown element"),
                    },
                };
                if lower && !matches!(z, 5 | 6 | 7 | 8 | 15 | 16 | 33 | 34 | 52 | 14) {
                    return self.error("this element cannot be aromatic");
                }
                self.pos += len;
                atom = Atom::new(z);
                atom.aromatic = lower;
            }
            _ => return self.error("an element is expected in brackets"),
        }
        atom.isotope = u16::try_from(isotope).unwrap_or(0);
        // Chirality.
        let mut chiral = None;
        if self.peek() == Some(b'@') {
            self.pos += 1;
            let mut clockwise = false;
            if self.peek() == Some(b'@') {
                self.pos += 1;
                clockwise = true;
                chiral = Some(true);
            } else {
                chiral = Some(false);
            }
            let class: String = [self.peek(), self.peek_at(1)]
                .iter()
                .flatten()
                .map(|&b| b as char)
                .collect();
            if matches!(class.as_str(), "TH" | "AL" | "SP" | "TB" | "OH") {
                self.pos += 2;
                let k = self.digits().unwrap_or(0);
                chiral = match (class.as_str(), k, clockwise) {
                    ("TH", 1, false) => Some(false),
                    ("TH", 2, false) => Some(true),
                    _ => None,
                };
            }
        }
        // Hydrogens.
        let mut h = 0u8;
        if self.peek() == Some(b'H') {
            self.pos += 1;
            h = match self.digits() {
                Some(k) => u8::try_from(k).unwrap_or(u8::MAX),
                None => 1,
            };
        }
        // Charge.
        let mut charge: i32 = 0;
        if let Some(sign @ (b'+' | b'-')) = self.peek() {
            self.pos += 1;
            let unit = if sign == b'+' { 1 } else { -1 };
            charge = unit;
            if let Some(k) = self.digits() {
                charge = unit * i32::try_from(k).unwrap_or(0);
            } else {
                while self.peek() == Some(sign) {
                    self.pos += 1;
                    charge += unit;
                }
            }
        }
        atom.charge = match i8::try_from(charge) {
            Ok(q) if q.abs() <= 15 => q,
            _ => return self.error("charge out of range"),
        };
        // Atom class.
        if self.peek() == Some(b':') {
            self.pos += 1;
            atom.map = self
                .digits()
                .and_then(|k| u16::try_from(k).ok())
                .unwrap_or(0);
        }
        if self.peek() != Some(b']') {
            return self.error("']' is expected");
        }
        self.pos += 1;
        Ok((atom, h, chiral))
    }

    /// The perception after the string, and the stereo descriptors.
    fn finish(mut self) -> Result<Molecule, ChemError> {
        let mut rule = HydrogenRule {
            fixed: self.bracket.clone(),
        };
        // The wildcard has no hydrogens.
        for (i, a) in self.mol.atoms.iter().enumerate() {
            if a.z == 0 {
                rule.fixed[i] = true;
            }
        }
        let mut mol = std::mem::take(&mut self.mol);
        perceive::kekulize(&mut mol, &mut rule)?;
        perceive::assign_implicit_hydrogens(&mut mol, &rule);
        perceive::perceive_aromaticity(&mut mol);
        // Tetrahedral centres.
        for i in 0..mol.atoms.len() {
            let Some(clockwise) = self.chiral[i] else {
                continue;
            };
            let mut neighbors: Vec<usize> = Vec::new();
            for e in &self.order[i] {
                match *e {
                    Entry::Atom(j) => neighbors.push(j),
                    Entry::Implicit => neighbors.push(IMPLICIT),
                    Entry::Ring(r) => neighbors.push(self.ring_partner[r]),
                }
            }
            if neighbors.len() == 3 && !neighbors.contains(&IMPLICIT) && mol.atoms[i].hydrogens == 0
            {
                neighbors.insert(usize::from(self.has_from[i]), IMPLICIT);
            }
            let distinct = neighbors
                .iter()
                .enumerate()
                .all(|(k, a)| !neighbors[..k].contains(a));
            if neighbors.len() == 4 && distinct && mol.atoms[i].hydrogens <= 1 {
                mol.tetrahedral.push(Tetrahedral {
                    center: i,
                    neighbors: [neighbors[0], neighbors[1], neighbors[2], neighbors[3]],
                    clockwise,
                });
            }
        }
        // Double bonds with `/` and `\` on both sides.
        let adj = mol.adjacency();
        for (k, b) in mol.bonds.iter().enumerate() {
            if b.kekule != BondOrder::Double || b.order == BondOrder::Aromatic {
                continue;
            }
            let side = |x: usize, y: usize| -> Option<(usize, bool)> {
                adj[x]
                    .iter()
                    .filter(|&&(n, kk)| n != y && kk != k)
                    .find_map(|&(n, kk)| {
                        self.direction[kk].map(|(from, up)| (n, if from == x { up } else { !up }))
                    })
            };
            if let (Some((ra, ua)), Some((rb, ub))) = (side(b.a, b.b), side(b.b, b.a)) {
                mol.cis_trans.push(CisTrans {
                    a: b.a,
                    b: b.b,
                    ref_a: ra,
                    ref_b: rb,
                    trans: ua != ub,
                });
            }
        }
        Ok(mol)
    }
}

/// A SMILES string of `mol` (not canonical): depth-first from the first atom of every
/// molecule, rings closed with the lowest free digits, aromatic atoms in lower case, the
/// hydrogens of [`Atom::hydrogens`] in brackets where the organic subset would not imply them,
/// and the tetrahedral centres and double bond configurations of the graph.
pub fn write(mol: &Molecule) -> String {
    Writer::new(mol).write()
}

struct Writer<'a> {
    mol: &'a Molecule,
    adj: Vec<Vec<(usize, usize)>>,
    /// The `/` or `\` of the bonds with a mark: `(atom the mark is read from, up)`.
    marks: Vec<Option<(usize, bool)>>,
}

impl<'a> Writer<'a> {
    fn new(mol: &'a Molecule) -> Self {
        let adj = mol.adjacency();
        let mut marks: Vec<Option<(usize, bool)>> = vec![None; mol.bonds.len()];
        for c in &mol.cis_trans {
            let (Some(ka), Some(kb)) = (
                mol.bond_between(c.a, c.ref_a),
                mol.bond_between(c.b, c.ref_b),
            ) else {
                continue;
            };
            // dir(a -> ref_a), chosen up unless already fixed by another double bond.
            let fixed =
                |k: usize, from: usize| marks[k].map(|(f, up)| if f == from { up } else { !up });
            let up_a = fixed(ka, c.a);
            let up_b = fixed(kb, c.b);
            let (ua, ub) = match (up_a, up_b) {
                (Some(ua), Some(ub)) => {
                    if (ua != ub) != c.trans {
                        continue;
                    }
                    (ua, ub)
                }
                (Some(ua), None) => (ua, ua ^ c.trans),
                (None, Some(ub)) => (ub ^ c.trans, ub),
                (None, None) => (true, c.trans ^ true),
            };
            marks[ka] = Some((c.a, ua));
            marks[kb] = Some((c.b, ub));
        }
        Self { mol, adj, marks }
    }

    fn write(&self) -> String {
        let n = self.mol.atoms.len();
        let mut visited = vec![false; n];
        let mut parts = Vec::new();
        for start in 0..n {
            if visited[start] {
                continue;
            }
            // The spanning tree and ring closures of the depth-first search.
            let mut order = Vec::new();
            let mut parent = vec![usize::MAX; n];
            let mut tree_children: Vec<Vec<usize>> = vec![Vec::new(); n];
            let mut stack = vec![(start, usize::MAX)];
            let mut closures: Vec<(usize, usize, usize)> = Vec::new(); // (open atom, close atom, bond)
            let mut tree_bond = vec![false; self.mol.bonds.len()];
            while let Some((v, p)) = stack.pop() {
                if visited[v] {
                    continue;
                }
                visited[v] = true;
                order.push(v);
                parent[v] = p;
                if p != usize::MAX {
                    tree_children[p].push(v);
                    if let Some(k) = self.mol.bond_between(p, v) {
                        tree_bond[k] = true;
                    }
                }
                let mut next: Vec<usize> = self.adj[v]
                    .iter()
                    .map(|&(w, _)| w)
                    .filter(|&w| !visited[w])
                    .collect();
                next.sort_unstable();
                for w in next.into_iter().rev() {
                    stack.push((w, v));
                }
            }
            let rank: BTreeMap<usize, usize> =
                order.iter().enumerate().map(|(r, &v)| (v, r)).collect();
            for (k, b) in self.mol.bonds.iter().enumerate() {
                if tree_bond[k] || !rank.contains_key(&b.a) {
                    continue;
                }
                let (u, v) = if rank[&b.a] < rank[&b.b] {
                    (b.a, b.b)
                } else {
                    (b.b, b.a)
                };
                closures.push((u, v, k));
            }
            closures.sort_by_key(|&(u, v, _)| (rank[&u], rank[&v]));
            let mut out = String::new();
            let mut digits_in_use: BTreeMap<usize, usize> = BTreeMap::new(); // bond -> digit
            self.emit(
                start,
                &tree_children,
                &closures,
                &mut digits_in_use,
                &mut out,
            );
            parts.push(out);
        }
        parts.join(".")
    }

    /// The neighbours of `v` in the order they are written: parent, ring closures (in the
    /// order of their digits), branches and the last child.
    fn written_neighbors(
        &self,
        v: usize,
        parent: Option<usize>,
        ring_partners: &[usize],
        children: &[usize],
    ) -> Vec<usize> {
        let mut l = Vec::new();
        if let Some(p) = parent {
            l.push(p);
        }
        if self.mol.atoms[v].hydrogens > 0 {
            l.push(IMPLICIT);
        }
        l.extend_from_slice(ring_partners);
        l.extend_from_slice(children);
        l
    }

    fn atom_text(&self, v: usize, chirality: Option<bool>) -> String {
        let a = &self.mol.atoms[v];
        let sym = a.symbol();
        let aromatic_sym = sym.to_ascii_lowercase();
        let shown = if a.aromatic && matches!(a.z, 5 | 6 | 7 | 8 | 15 | 16 | 33 | 34 | 52) {
            aromatic_sym
        } else {
            sym.to_string()
        };
        // Would the organic subset imply the same hydrogens (as the parser reads them)?
        let organic = element::organic_subset(a.z)
            && a.charge == 0
            && a.isotope == 0
            && a.map == 0
            && chirality.is_none()
            && (a.z == 0 || self.implied_hydrogens(v) == u32::from(a.hydrogens));
        if organic && (!a.aromatic || matches!(a.z, 5 | 6 | 7 | 8 | 15 | 16)) {
            return shown;
        }
        let mut s = String::from("[");
        if a.isotope > 0 {
            s.push_str(&a.isotope.to_string());
        }
        s.push_str(&shown);
        match chirality {
            Some(true) => s.push_str("@@"),
            Some(false) => s.push('@'),
            None => {}
        }
        match a.hydrogens {
            0 => {}
            1 => s.push('H'),
            h => s.push_str(&format!("H{h}")),
        }
        match a.charge {
            0 => {}
            1 => s.push('+'),
            -1 => s.push('-'),
            q if q > 0 => s.push_str(&format!("+{q}")),
            q => s.push_str(&format!("-{}", -q)),
        }
        if a.map > 0 {
            s.push_str(&format!(":{}", a.map));
        }
        s.push(']');
        s
    }

    /// The hydrogens the parser gives atom `v` written without brackets.
    fn implied_hydrogens(&self, v: usize) -> u32 {
        let a = &self.mol.atoms[v];
        let sum: u32 = self.adj[v]
            .iter()
            .map(|&(_, k)| {
                let b = &self.mol.bonds[k];
                if b.order == BondOrder::Aromatic {
                    1
                } else {
                    b.kekule.valence()
                }
            })
            .sum();
        let Some(valence) = element::default_valences(a.z)
            .iter()
            .copied()
            .find(|&x| x >= sum)
        else {
            return 0;
        };
        let aromatic = self.adj[v]
            .iter()
            .any(|&(_, k)| self.mol.bonds[k].order == BondOrder::Aromatic);
        if aromatic && valence > sum {
            valence - sum - 1
        } else {
            valence - sum
        }
    }

    fn bond_text(&self, k: usize, from: usize) -> String {
        let b = &self.mol.bonds[k];
        if let Some((f, up)) = self.marks[k] {
            let up = if f == from { up } else { !up };
            return if up { "/".into() } else { "\\".into() };
        }
        let (x, y) = (&self.mol.atoms[b.a], &self.mol.atoms[b.b]);
        match b.order {
            BondOrder::Aromatic => String::new(),
            BondOrder::Single if x.aromatic && y.aromatic => "-".into(),
            BondOrder::Single => String::new(),
            BondOrder::Double => "=".into(),
            BondOrder::Triple => "#".into(),
            BondOrder::Quadruple => "$".into(),
            BondOrder::Dative => "->".into(),
        }
    }

    fn emit(
        &self,
        start: usize,
        children: &[Vec<usize>],
        closures: &[(usize, usize, usize)],
        digits: &mut BTreeMap<usize, usize>,
        out: &mut String,
    ) {
        // Iterative depth-first output: (atom, parent, stage).
        enum Step {
            Atom(usize, Option<usize>),
            Open,
            Close,
        }
        let mut stack = vec![Step::Atom(start, None)];
        while let Some(step) = stack.pop() {
            match step {
                Step::Open => out.push('('),
                Step::Close => out.push(')'),
                Step::Atom(v, parent) => {
                    if let Some(p) = parent {
                        if let Some(k) = self.mol.bond_between(p, v) {
                            out.push_str(&self.bond_text(k, p));
                        }
                    }
                    let ring_here: Vec<(usize, usize, usize)> = closures
                        .iter()
                        .copied()
                        .filter(|&(u, w, _)| u == v || w == v)
                        .collect();
                    // Partners in the order of their digits at this atom.
                    let mut ring_partners = Vec::new();
                    let mut ring_texts = Vec::new();
                    for &(u, w, k) in &ring_here {
                        let partner = if u == v { w } else { u };
                        if let Some(d) = digits.remove(&k) {
                            // Closing.
                            ring_texts.push(digit_text(d));
                        } else {
                            let used: Vec<usize> = digits.values().copied().collect();
                            let d = (1..).find(|d| !used.contains(d)).unwrap_or(1);
                            digits.insert(k, d);
                            ring_texts.push(format!("{}{}", self.bond_text(k, v), digit_text(d)));
                        }
                        ring_partners.push(partner);
                    }
                    let kids = &children[v];
                    let chirality = self
                        .mol
                        .tetrahedral
                        .iter()
                        .find(|t| t.center == v)
                        .and_then(|t| {
                            let l = self.written_neighbors(v, parent, &ring_partners, kids);
                            if l.len() == 4 {
                                t.clockwise_in([l[0], l[1], l[2], l[3]])
                            } else if l.len() == 3 && t.neighbors.contains(&IMPLICIT) {
                                // A lone pair: it stands where an implicit H would.
                                let mut m = l.clone();
                                m.insert(usize::from(parent.is_some()), IMPLICIT);
                                t.clockwise_in([m[0], m[1], m[2], m[3]])
                            } else {
                                None
                            }
                        });
                    out.push_str(&self.atom_text(v, chirality));
                    for t in ring_texts {
                        out.push_str(&t);
                    }
                    // Children: all but the last in branches; pushed in reverse.
                    if let Some((&last, rest)) = kids.split_last() {
                        stack.push(Step::Atom(last, Some(v)));
                        for &c in rest.iter().rev() {
                            stack.push(Step::Close);
                            stack.push(Step::Atom(c, Some(v)));
                            stack.push(Step::Open);
                        }
                    }
                }
            }
        }
    }
}

fn digit_text(d: usize) -> String {
    if d < 10 {
        d.to_string()
    } else {
        format!("%{d}")
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn h(s: &str) -> Vec<u8> {
        parse(s)
            .unwrap()
            .atoms
            .iter()
            .map(|a| a.hydrogens)
            .collect()
    }

    #[test]
    fn organic_subset_hydrogens() {
        assert_eq!(h("C"), vec![4]);
        assert_eq!(h("CC=O"), vec![3, 1, 0]);
        assert_eq!(h("c1ccccc1"), vec![1; 6]);
        assert_eq!(h("c1ccncc1"), vec![1, 1, 1, 0, 1, 1]);
        assert_eq!(h("c1cc[nH]c1"), vec![1, 1, 1, 1, 1]);
        assert_eq!(h("[NH4+]"), vec![4]);
        assert_eq!(h("OS(=O)(=O)O"), vec![1, 0, 0, 0, 1]);
        assert_eq!(h("CN(=O)=O"), vec![3, 0, 0, 0]);
        assert_eq!(h("C[N+](=O)[O-]"), vec![3, 0, 0, 0]);
        assert_eq!(
            h("c1ccc2[nH]ccc2c1")
                .iter()
                .map(|&x| u32::from(x))
                .sum::<u32>(),
            7
        );
    }

    #[test]
    fn aromatic_and_kekule_inputs_agree() {
        let a = parse("c1ccc2ccccc2c1").unwrap();
        let b = parse("C1=CC=C2C=CC=CC2=C1").unwrap();
        assert!(a.atoms.iter().all(|x| x.aromatic));
        assert!(b.atoms.iter().all(|x| x.aromatic));
        assert_eq!(
            a.bonds
                .iter()
                .filter(|x| x.order == BondOrder::Aromatic)
                .count(),
            11
        );
        assert_eq!(
            b.bonds
                .iter()
                .filter(|x| x.order == BondOrder::Aromatic)
                .count(),
            11
        );
        // Not aromatic: cyclooctatetraene, quinone; aromatic: azulene, pyridone, furan.
        assert!(!parse("C1=CC=CC=CC=C1").unwrap().atoms[0].aromatic);
        assert!(!parse("O=C1C=CC(=O)C=C1").unwrap().atoms[1].aromatic);
        assert!(parse("c1ccc2cccc2cc1")
            .unwrap()
            .atoms
            .iter()
            .all(|x| x.aromatic));
        assert!(parse("O=c1cccc[nH]1").unwrap().atoms[1].aromatic);
        assert!(parse("c1ccoc1").unwrap().atoms[3].aromatic);
        // Pyrrole written without its hydrogen is read as [nH].
        assert_eq!(parse("c1ccnc1").unwrap().atoms[3].hydrogens, 1);
    }

    #[test]
    fn brackets_and_rings() {
        let m = parse("[13CH3:7][C@@H](O)C(=O)[O-].[Na+]").unwrap();
        assert_eq!(m.atoms[0].isotope, 13);
        assert_eq!(m.atoms[0].map, 7);
        assert_eq!(m.atoms[5].charge, -1);
        assert_eq!(m.total_charge(), 0);
        assert_eq!(m.tetrahedral.len(), 1);
        let t = m.tetrahedral[0];
        assert_eq!(t.neighbors, [0, IMPLICIT, 2, 3]);
        assert!(t.clockwise);
        let r = parse("C%10CC%10").unwrap();
        assert_eq!(r.bonds.len(), 3);
        let r = parse("C%(123)CC%(123)").unwrap();
        assert_eq!(r.bonds.len(), 3);
        assert!(parse("C1CC").is_err());
        assert!(parse("C(").is_err());
        assert!(parse("[Xx]").is_err());
        assert!(parse("C==C").is_err());
        assert!(parse("").is_err());
    }

    #[test]
    fn ring_closure_order_at_stereo_centres() {
        // The ring bond at its digit: N[C@@]1(...)... with the ring partner second.
        let m = parse("N[C@@]1(C)CCCO1").unwrap();
        let t = m.tetrahedral[0];
        assert_eq!(t.neighbors, [0, 6, 2, 3]);
        // A lone pair of a sulfoxide.
        let m = parse("C[S@](=O)CC").unwrap();
        assert_eq!(m.tetrahedral[0].neighbors, [0, IMPLICIT, 2, 3]);
    }

    #[test]
    fn cis_trans_marks() {
        let e = parse("F/C=C/F").unwrap();
        assert_eq!(e.cis_trans.len(), 1);
        assert!(e.cis_trans[0].trans);
        let z = parse("F/C=C\\F").unwrap();
        assert!(!z.cis_trans[0].trans);
        let z2 = parse("C(/F)=C/F").unwrap();
        assert!(!z2.cis_trans[0].trans);
        let e2 = parse("C(\\F)=C/F").unwrap();
        assert!(e2.cis_trans[0].trans);
        // Conjugated: the middle bond serves both double bonds.
        let d = parse("C/C=C/C=C/C").unwrap();
        assert_eq!(d.cis_trans.len(), 2);
        assert!(d.cis_trans.iter().all(|c| c.trans));
    }

    #[test]
    fn writer_round_trips() {
        for s in [
            "CCO",
            "c1ccccc1O",
            "C[C@H](N)C(=O)O",
            "C[C@@H](N)C(=O)O",
            "F/C=C/F",
            "F/C=C\\F",
            "C1CC2CCC1C2",
            "[NH4+].[Cl-]",
            "O=C([O-])c1ccc[nH]1",
            "C[S@@](=O)CC",
            "[2H]C([2H])([2H])O",
        ] {
            let m = parse(s).unwrap();
            let w = write(&m);
            let m2 = parse(&w).unwrap();
            assert_eq!(m.atoms.len(), m2.atoms.len(), "{s} -> {w}");
            assert_eq!(m.formula(), m2.formula(), "{s} -> {w}");
            assert_eq!(m.tetrahedral.len(), m2.tetrahedral.len(), "{s} -> {w}");
            assert_eq!(m.cis_trans.len(), m2.cis_trans.len(), "{s} -> {w}");
            // Same parity: compare in the order of the first molecule's neighbours (the
            // writer keeps atom numbers when the depth-first order is the input order).
            for (t, t2) in m.tetrahedral.iter().zip(&m2.tetrahedral) {
                assert_eq!(
                    t.clockwise_in(t2.neighbors),
                    Some(t2.clockwise),
                    "{s} -> {w}"
                );
            }
            for (c, c2) in m.cis_trans.iter().zip(&m2.cis_trans) {
                assert_eq!(c.trans, c2.trans, "{s} -> {w}");
            }
        }
    }
}

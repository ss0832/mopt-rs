// The molecule editor of mopt-rs (moledit): a structure drawn on a canvas, atoms chosen by clicks
// and placed by clicks on empty space, distances, angles, dihedrals, elements, hydrogens and
// substituents changed by hand; the edits, the 3D build from SMILES, the UFF clean-up and the
// descriptors of the chemistry layer (mopt-chem and mopt-descriptors as WebAssembly); playback of
// trajectories; orbitals, densities, normal modes, charges and the dipole of Molden, fchk, wfn
// and wfx files; the structures, modes, charges and shieldings of the outputs of other programs,
// grids of cube, CHGCAR and LOCPOT files; IR, Raman and NMR spectra drawn from the numbers of a
// file; the interaction regions of IGM and IGMH.
//
// This file is part of mopt-rs. Copyright (C) 2023-2026 ss0832. SPDX-License-Identifier:
// GPL-3.0-or-later.
(function () {
  'use strict';
  var V = window.moptViewer || {}, RADIUS = V.radius || {}, COLOR = V.color || {};
  var FRAGMENTS = JSON.parse(document.getElementById('fragments').textContent).fragments;
  var START = JSON.parse(document.getElementById('start').textContent);
  var canvas = document.getElementById('canvas'), ctx = canvas.getContext('2d');
  var panel = document.getElementById('panel'), status = document.getElementById('status');
  var ELEMENTS = ['H', 'He', 'Li', 'Be', 'B', 'C', 'N', 'O', 'F', 'Ne', 'Na', 'Mg', 'Al', 'Si', 'P', 'S', 'Cl', 'Ar', 'K', 'Ca', 'Sc', 'Ti', 'V', 'Cr', 'Mn', 'Fe', 'Co', 'Ni', 'Cu', 'Zn', 'Ga', 'Ge', 'As', 'Se', 'Br', 'Kr', 'Rb', 'Sr', 'Y', 'Zr', 'Nb', 'Mo', 'Tc', 'Ru', 'Rh', 'Pd', 'Ag', 'Cd', 'In', 'Sn', 'Sb', 'Te', 'I', 'Xe', 'Cs', 'Ba', 'La', 'Ce', 'Pr', 'Nd', 'Pm', 'Sm', 'Eu', 'Gd', 'Tb', 'Dy', 'Ho', 'Er', 'Tm', 'Yb', 'Lu', 'Hf', 'Ta', 'W', 'Re', 'Os', 'Ir', 'Pt', 'Au', 'Hg', 'Tl', 'Pb', 'Bi', 'Po', 'At', 'Rn'];
  // Usual numbers of bonds, for "Fill with H".
  var VALENCE = { H: 1, B: 3, C: 4, N: 3, O: 2, F: 1, Si: 4, P: 3, S: 2, Cl: 1, Ge: 4, As: 3, Se: 2, Br: 1, Sn: 4, Te: 2, I: 1 };
  var mol = { atoms: [], cell: null, comment: '', graph: null }, frames = [], frameIndex = 0, name = 'molecule';
  var selection = [], undo = [], redo = [], labels = 'element-index', style = 'ball';
  var R = [[1, 0, 0], [0, 1, 0], [0, 0, 1]], zoom = 1, pan = [0, 0], center = [0, 0, 0], scale = 40;
  var bondCache = null;
  // What is drawn with the atoms and what belongs to the structure as loaded.
  var surfaces = [], charges = START.charges ? { method: START.charges.method, values: START.charges.values, command: true } : null, dipole = null, held = [];
  var wave = null, igmData = START.igm || null, colourBy = 'element', showDipole = true;
  // The output of another program (modes, shieldings), a grid of values, the spectrum drawn and
  // the atoms of a chosen NMR peak.
  var fileData = null, volume = null, spectrumData = null, highlight = [], spectrumHits = [];
  var tool = 'choose', placeItem = { kind: 'element', value: 'C' };
  var play = { timer: null, dir: 1, fps: 8, bounce: false, kind: 'frames', mode: null, phase: 0 };
  var dragging = false;
  function radius(el) { return RADIUS[el] || 1.5; }
  function colour(el, i) {
    if (colourBy === 'charge' && charges && charges.values.length === mol.atoms.length && i !== undefined) return chargeColour(charges.values[i]);
    return el === 'C' ? css('--viewer-carbon', '#505050') : (COLOR[el] || '#ff1493');
  }
  function css(n, d) { var v = getComputedStyle(document.documentElement).getPropertyValue(n).trim(); return v || d; }
  function esc(s) { return String(s).replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;').replace(/"/g, '&quot;'); }
  function sub(a, b) { return [a[0] - b[0], a[1] - b[1], a[2] - b[2]]; }
  function add(a, b) { return [a[0] + b[0], a[1] + b[1], a[2] + b[2]]; }
  function mul(a, s) { return [a[0] * s, a[1] * s, a[2] * s]; }
  function dot(a, b) { return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]; }
  function cross(a, b) { return [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]; }
  function norm(a) { return Math.sqrt(dot(a, a)); }
  function unit(a) { var n = norm(a); return n > 0 ? mul(a, 1 / n) : [0, 0, 0]; }
  function pos(i) { var a = mol.atoms[i]; return [a.x, a.y, a.z]; }
  function put(i, p) { var a = mol.atoms[i]; a.x = p[0]; a.y = p[1]; a.z = p[2]; }
  // The rotation of `p` by `angle` (radians) about the axis through `o` along the unit vector `k`
  // (Rodrigues).
  function rotate(p, o, k, angle) {
    var v = sub(p, o), c = Math.cos(angle), s = Math.sin(angle);
    return add(o, add(add(mul(v, c), mul(cross(k, v), s)), mul(k, dot(k, v) * (1 - c))));
  }
  function label(i) { return mol.atoms[i].el + (i + 1); }
  // Red for negative, white at zero, blue for positive charges (full at 1 e).
  function chargeColour(q) {
    var t = Math.max(-1, Math.min(1, q || 0)), r, g, b;
    if (t < 0) { r = 255; g = Math.round(255 * (1 + t)); b = g; } else { b = 255; r = Math.round(255 * (1 - t)); g = r; }
    return '#' + [r, g, b].map(function (v) { return (v < 16 ? '0' : '') + v.toString(16); }).join('');
  }
  // ---- The chemistry layer as WebAssembly -----------------------------------------------------
  var chemReady = null, chemEx = null;
  function loadChem() {
    if (chemReady) return chemReady;
    var el = document.getElementById('chem-wasm');
    if (!el || !window.WebAssembly) { chemReady = Promise.reject(new Error('WebAssembly is not available in this browser')); return chemReady; }
    var bin = atob(el.textContent.replace(/\s+/g, '')), bytes = new Uint8Array(bin.length);
    for (var i = 0; i < bin.length; i++) bytes[i] = bin.charCodeAt(i);
    chemReady = WebAssembly.instantiate(bytes, {}).then(function (r) { chemEx = r.instance.exports; return chemEx; });
    return chemReady;
  }
  // One request (the module must be loaded); the answer, or an exception with its error.
  function chemCall(request) {
    var ex = chemEx;
    if (!ex) throw new Error('the chemistry module is not loaded yet');
    var input = new TextEncoder().encode(JSON.stringify(request)), text;
    try {
      var p = ex.mopt_alloc(input.length);
      new Uint8Array(ex.memory.buffer, p, input.length).set(input);
      var out = ex.mopt_call(p, input.length);
      ex.mopt_free(p, input.length);
      var n = new DataView(ex.memory.buffer).getUint32(out, true);
      text = new TextDecoder().decode(new Uint8Array(ex.memory.buffer, out + 4, n));
      ex.mopt_free(out, n + 4);
    } catch (e) {
      // A trap leaves the module in an unknown state: load it again next time.
      chemEx = null; chemReady = null;
      throw new Error('the chemistry module stopped (' + e.message + ')');
    }
    var r = JSON.parse(text);
    if (!r.ok) throw new Error(r.error);
    return r;
  }
  function chem(request) { return loadChem().then(function () { return chemCall(request); }); }
  function decodeF32(b64) {
    if (!b64) return new Float32Array(0);
    var bin = atob(b64), u8 = new Uint8Array(bin.length);
    for (var i = 0; i < bin.length; i++) u8[i] = bin.charCodeAt(i);
    return new Float32Array(u8.buffer);
  }
  function elementsOf() { return mol.atoms.map(function (a) { return a.el; }); }
  function coordsOf() { return mol.atoms.map(function (a) { return [a.x, a.y, a.z]; }); }
  function chemCharge() { var v = parseInt((document.getElementById('chem-charge') || {}).value, 10); return isFinite(v) ? v : 0; }
  // The graph of the structure: the one of the last build or edit while the atoms are those,
  // else perceived from the geometry (bond orders and charges from the positions).
  function graphFor() {
    var g = mol.graph;
    if (g && g.atoms.length === mol.atoms.length && g.atoms.every(function (a, i) { return a.symbol === mol.atoms[i].el; })) return g;
    return chemCall({ op: 'perceive', elements: elementsOf(), coords: coordsOf(), charge: chemCharge() }).molecule;
  }
  function setStructure(molecule, coords) {
    mol.atoms = molecule.atoms.map(function (a, i) { return { el: a.symbol, x: coords[i][0], y: coords[i][1], z: coords[i][2] }; });
    mol.graph = molecule; bondCache = null;
  }
  // ---- Reading and writing --------------------------------------------------------------------
  function parseXyz(text) {
    var lines = text.replace(/\r/g, '').split('\n'), out = [], i = 0;
    while (i < lines.length) {
      if (!lines[i].trim()) { i++; continue; }
      var n = parseInt(lines[i].trim(), 10);
      if (!(n > 0)) {
        // Lines of atoms without the count and the comment.
        var atoms = [];
        for (; i < lines.length && lines[i].trim(); i++) { var a = atomOf(lines[i]); if (!a) throw new Error('line ' + (i + 1) + ' is no atom: ' + lines[i]); atoms.push(a); }
        out.push({ atoms: atoms, cell: null, comment: '' });
        continue;
      }
      var comment = lines[i + 1] || '', frame = { atoms: [], cell: cellOf(comment), comment: comment };
      for (var k = 0; k < n; k++) {
        var at = atomOf(lines[i + 2 + k] || '');
        if (!at) throw new Error('frame ' + (out.length + 1) + ': atom ' + (k + 1) + ' of ' + n + ' is missing or unreadable');
        frame.atoms.push(at);
      }
      out.push(frame);
      i += n + 2;
    }
    if (!out.length) throw new Error('no atoms');
    return out;
  }
  function atomOf(line) {
    var w = line.trim().split(/\s+/);
    if (w.length < 4) return null;
    var el = w[0].replace(/[^A-Za-z]/g, ''), x = +w[1], y = +w[2], z = +w[3];
    if (/^\d+$/.test(w[0])) el = ELEMENTS[+w[0] - 1] || '';
    el = el.charAt(0).toUpperCase() + el.slice(1, 2).toLowerCase();
    if (ELEMENTS.indexOf(el) < 0) el = el.charAt(0);
    if (ELEMENTS.indexOf(el) < 0 || !isFinite(x) || !isFinite(y) || !isFinite(z)) return null;
    return { el: el, x: x, y: y, z: z };
  }
  function cellOf(comment) {
    var m = /Lattice="([^"]*)"/i.exec(comment);
    if (!m) return null;
    var v = m[1].trim().split(/\s+/).map(Number);
    return v.length === 9 && v.every(isFinite) ? [v.slice(0, 3), v.slice(3, 6), v.slice(6, 9)] : null;
  }
  function xyzText() {
    var comment = mol.comment || '';
    if (mol.cell) {
      var lattice = 'Lattice="' + mol.cell.map(function (v) { return v.map(function (x) { return x.toFixed(8); }).join(' '); }).join(' ') + '"';
      comment = /Lattice="[^"]*"/i.test(comment) ? comment.replace(/Lattice="[^"]*"/i, lattice) : (lattice + ' pbc="T T T" ' + comment).trim();
    }
    return mol.atoms.length + '\n' + comment + '\n' + mol.atoms.map(function (a) {
      return (a.el + '    ').slice(0, 4) + [a.x, a.y, a.z].map(function (v) { return (v >= 0 ? ' ' : '') + v.toFixed(8); }).join('   ');
    }).join('\n') + '\n';
  }
  // A file of any kind the page reads: XYZ, Molden, fchk, wfn, wfx, the spinors of mopt-rs (JSON),
  // and the files of other programs (outputs, Hessians, VASP files, grids: the module tells).
  function isWavefunction(text, lower) {
    var head = text.slice(0, 20000);
    return /\[molden format\]|\[gto\]|\[atoms\]/i.test(head) || /\.(molden|molf|fchk|fch|wfn|wfx)$/.test(lower) || /^Number of atoms\s+I\s/m.test(text.slice(0, 2000)) || /<Number of Nuclei>/.test(head) || /MOL ORBITALS.*PRIMITIVES.*NUCLEI/i.test(text.slice(0, 1000));
  }
  function loadAny(text, given) {
    var lower = (given || '').toLowerCase();
    if (/\.json$/.test(lower) || (/^\s*\{/.test(text) && /"alpha_(real|imaginary)"/.test(text.slice(0, 400)))) {
      if (!wave) { say('Load the Molden file first, then its spinors.', true); return Promise.resolve(null); }
      return loadWavefunction(wave.text, wave.name, text, true);
    }
    if (isWavefunction(text, lower)) return loadWavefunction(text, given || 'wavefunction', null, false);
    // XYZ (also lines of atoms alone) as before, unless the name says another kind; anything that
    // is not XYZ goes to the readers of the module.
    var known = /\.(cube|cub|hess|log|out|vasp)$/.test(lower) || /(^|[\\/])(poscar|contcar|outcar|chgcar|chg$|aeccar|parchg|locpot|hessian)[^\\/]*$/.test(lower);
    if (!known) {
      var xyz = true;
      try { parseXyz(text); } catch (e) { xyz = false; }
      if (xyz) { load(text, given); return Promise.resolve(null); }
    }
    return loadFile(text, given || 'file');
  }
  // The file of another program, read by the module.
  function loadFile(text, given) {
    return chem({ op: 'read_file', name: given || '', text: text }).then(function (r) {
      if (r.kind === 'wavefunction') return loadWavefunction(text, given, null, false);
      if (r.kind === 'volume') return showVolumeFile(r, given);
      return showOutput(r, text, given);
    }).catch(function (e) { say('Not read: ' + e.message, true); throw e; });
  }
  function framesOf(list, cell, comment) {
    return list.map(function (f, k) {
      return { atoms: f.elements.map(function (el, i) { return { el: el, x: f.coords[i][0], y: f.coords[i][1], z: f.coords[i][2] }; }), cell: cell || null, comment: comment + (list.length > 1 ? ' (structure ' + (k + 1) + ')' : '') + (f.energy !== null && f.energy !== undefined ? ' E = ' + f.energy.toFixed(8) + ' Eh' : '') };
    });
  }
  // An output: its structures become the frames (the one of its modes shown), its first charges
  // the charges, its modes and shieldings those of the panels. A Hessian file without atoms
  // gives the modes of the structure shown.
  function showOutput(r, text, given) {
    var modesOf = function (atomsFrom) {
      return chem({ op: 'modes_from_hessian', name: given, text: text, elements: atomsFrom.map(function (a) { return a.el; }), coords: atomsFrom.map(function (a) { return [a.x, a.y, a.z]; }) });
    };
    if (!r.frames.length) {
      if (!r.hessian_order) { say(given + ': no structure in the file.', true); return Promise.resolve(null); }
      if (3 * mol.atoms.length !== r.hessian_order) { say(given + ': a Hessian of ' + r.hessian_order + ' coordinates; load its structure first (' + r.hessian_order / 3 + ' atoms).', true); return Promise.resolve(null); }
      return modesOf(mol.atoms).then(function (m) {
        m.frame = frameIndex;
        fileData = { name: given, program: r.program, vibrations: m, shieldings: null, orbitals: null, notes: ['modes of the Hessian of ' + given + ' for the structure shown'] };
        updateWave(); updateSpectra();
        say(given + ': ' + m.wavenumbers.length + ' normal modes of the Hessian at the structure shown.');
        return { modes: m.wavenumbers.length };
      });
    }
    stopPlay();
    wave = null; volume = null; dipole = null; surfaces = []; highlight = [];
    frames = framesOf(r.frames, r.cell, given + ' · ' + r.program);
    fileData = { name: given, program: r.program, vibrations: r.vibrations, shieldings: r.shieldings, orbitals: r.orbitals, notes: r.notes || [] };
    charges = r.charges && r.charges.length ? { method: r.charges[0].name + ' (' + r.program + ')', values: r.charges[0].values } : null;
    var shown = r.vibrations ? r.vibrations.frame : r.shieldings ? r.shieldings.frame : frames.length - 1;
    name = given; showFrame(shown, true); fillFrames();
    var done = Promise.resolve(null);
    if (!r.vibrations && r.hessian_order === 3 * mol.atoms.length) {
      done = modesOf(mol.atoms).then(function (m) { m.frame = shown; fileData.vibrations = m; });
    }
    return done.then(function () {
      updateWave(); updateSpectra();
      var v = fileData.vibrations, out = { program: r.program, frames: frames.length, modes: v ? v.wavenumbers.length : 0, ir: !!(v && v.ir), raman: !!(v && v.raman), shieldings: !!r.shieldings, charges: (r.charges || []).map(function (c) { return c.name; }) };
      say(given + ' (' + r.program + '): ' + frames.length + ' structure(s)' + (out.modes ? ', ' + out.modes + ' normal modes' + (out.ir ? ' with IR intensities' : '') + (out.raman ? ' and Raman activities' : '') : '') + (r.shieldings ? ', NMR shieldings' : '') + (out.charges.length ? ', charges ' + out.charges.join(', ') : '') + '.' + (fileData.notes.length ? ' ' + fileData.notes.join('; ') + '.' : ''));
      return out;
    });
  }
  // A grid of values: its atoms are the structure; its sets in the panel "Grids".
  function showVolumeFile(r, given) {
    stopPlay();
    wave = null; fileData = null; dipole = null; charges = null; surfaces = []; highlight = [];
    frames = framesOf([{ elements: r.elements, coords: r.coords, energy: null }], r.cell, given + ' · ' + r.format);
    volume = { name: given, data: r };
    name = given; showFrame(0, true); fillFrames(); updateWave(); updateSpectra();
    var pick = document.getElementById('grid-set');
    pick.innerHTML = r.sets.map(function (s, k) { return '<option value="' + k + '">' + esc(s.name) + ' (' + s.min.toExponential(2) + ' to ' + s.max.toExponential(2) + ' ' + esc(r.unit) + ')</option>'; }).join('');
    var s0 = r.sets[0], big = Math.max(Math.abs(s0.min), Math.abs(s0.max));
    document.getElementById('grid-iso').value = r.format === 'cube' && big > 0.05 ? 0.05 : Number((0.25 * big).toPrecision(2));
    document.getElementById('grid-signed').checked = s0.min < 0;
    document.getElementById('grid-info').textContent = given + ' (' + r.format + '): ' + r.grid.dims.join('×') + ' points, ' + r.sets.length + ' set(s) of values in ' + r.unit + (r.cell ? ', a periodic cell (the grid closed over it)' : '') + '.';
    document.getElementById('grids').open = true;
    say(given + ': ' + r.elements.length + ' atom(s), a grid of ' + r.grid.dims.join('×') + ' points.');
    return Promise.resolve({ format: r.format, dims: r.grid.dims, sets: r.sets.length });
  }
  function showVolume(set, iso, signed) {
    if (!volume) { say('Load a cube, CHGCAR or LOCPOT file first.', true); return Promise.reject(new Error('no grid')); }
    var s = volume.data.sets[set || 0];
    return chem({ op: 'isosurface', grid: volume.data.grid, values: s.values, iso: iso, signed: !!signed }).then(function (r) {
      surfaces = [];
      var pos = decodeF32(r.positive), neg = decodeF32(r.negative || '');
      if (pos.length) surfaces.push({ tris: pos, colour: '#2f6fd6', alpha: 0.7 });
      if (neg.length) surfaces.push({ tris: neg, colour: '#e0662b', alpha: 0.7 });
      draw();
      var n = pos.length / 9 + neg.length / 9;
      say(s.name + ': isosurface ' + (signed ? '±' : '') + iso + ' ' + volume.data.unit + ', ' + n + ' triangles.');
      return { triangles: n, positive: pos.length / 9, negative: neg.length / 9 };
    }).catch(function (e) { say('Grid: ' + e.message, true); throw e; });
  }
  function load(text, given, keepCharges) {
    var read;
    try { read = parseXyz(text); } catch (e) { say('Not read: ' + e.message, true); return; }
    stopPlay();
    frames = read; frameIndex = 0; if (given) name = given;
    wave = null; dipole = null; surfaces = []; fileData = null; volume = null; highlight = [];
    if (!keepCharges) charges = null;
    showFrame(0, true);
    fillFrames();
    updateWave();
  }
  function fillFrames() {
    var pick = document.getElementById('frame'), slider = document.getElementById('frame-slider');
    pick.hidden = frames.length < 2;
    pick.innerHTML = frames.map(function (f, k) { return '<option value="' + k + '">frame ' + (k + 1) + ' of ' + frames.length + (f.comment ? ' · ' + esc(f.comment.slice(0, 40)) : '') + '</option>'; }).join('');
    if (slider) { slider.max = Math.max(0, frames.length - 1); slider.value = 0; }
    var info = document.getElementById('play-info');
    if (info) info.textContent = frames.length + ' frame(s)';
  }
  function showFrame(k, fresh) {
    var f = frames[k];
    mol = { atoms: f.atoms.map(function (a) { return { el: a.el, x: a.x, y: a.y, z: a.z }; }), cell: f.cell, comment: f.comment, graph: null };
    frameIndex = k;
    selection = []; undo = []; redo = []; bondCache = null; held = [];
    if (wave) { wave.frame = f.wf !== undefined ? f.wf : 0; surfaces = []; dipoleOfWave(); updateWave(); } else if (fileData) updateWave();
    if (fresh) fit();
    changed();
    say(mol.atoms.length + ' atom(s)' + (mol.cell ? ' in a periodic cell' : '') + (frames.length > 1 ? ', frame ' + (k + 1) + ' of ' + frames.length : '') + '.');
  }
  // A frame of the playback: the positions only, when the atoms are the same.
  function playFrame(k) {
    var f = frames[k];
    if (!f) return;
    if (f.atoms.length !== mol.atoms.length) { showFrame(k, false); return; }
    f.atoms.forEach(function (a, i) { var b = mol.atoms[i]; b.el = a.el; b.x = a.x; b.y = a.y; b.z = a.z; });
    mol.comment = f.comment; frameIndex = k; bondCache = null;
    if (wave && f.wf !== undefined && f.wf !== wave.frame) { wave.frame = f.wf; surfaces = []; dipoleOfWave(); updateWave(); }
    var pick = document.getElementById('frame'), slider = document.getElementById('frame-slider');
    if (pick) pick.value = String(k);
    if (slider) slider.value = String(k);
    draw();
  }
  // ---- History ----------------------------------------------------------------------------------
  function snapshot() { return JSON.stringify(mol); }
  function remember() { undo.push(snapshot()); if (undo.length > 200) undo.shift(); redo = []; }
  // The comment of a structure that was changed: what was said of the structure before as a
  // number (its energy, a gradient, a frequency: `energy=-1955.79`, `E -76.4`, a bare number) is
  // not said of this one; its words stay, with the note that it was edited. `Lattice=` and `pbc=`
  // are kept (the cell is unchanged). Undo brings the comment back with the structure.
  var EDITED = '(edited with moledit)';
  function editedComment(comment) {
    if (comment.indexOf(EDITED) >= 0) return comment;
    var kept = [];
    var words = comment.match(/[A-Za-z_][\w.:-]*="[^"]*"|\S+/g) || [];
    for (var k = 0; k < words.length; k++) {
      var w = words[k];
      if (/^(lattice|pbc|properties)=/i.test(w)) { kept.push(w); continue; }
      if (/=/.test(w) && /^[^=]*=\s*"?[-+]?(\d|\.\d)/.test(w)) continue;
      if (/^[-+]?(\d+\.?\d*|\.\d+)([eE][-+]?\d+)?$/.test(w)) continue;
      if (/^(energy|e|etot|g|grad|freq)[:=]?$/i.test(w) && k + 1 < words.length && /^[-+]?(\d|\.\d)/.test(words[k + 1])) { k++; continue; }
      kept.push(w);
    }
    return (kept.join(' ') + ' ' + EDITED).trim();
  }
  function back(from, to) {
    if (!from.length) return;
    to.push(snapshot());
    mol = JSON.parse(from.pop());
    selection = selection.filter(function (i) { return i < mol.atoms.length; });
    held = held.filter(function (i) { return i < mol.atoms.length; });
    surfaces = []; bondCache = null; changed();
  }
  // ---- Bonds and fragments ----------------------------------------------------------------------
  function bonds() {
    if (bondCache) return bondCache;
    var out = [], n = mol.atoms.length, a = mol.atoms;
    for (var i = 0; i < n; i++) {
      for (var j = i + 1; j < n; j++) {
        var dx = a[i].x - a[j].x, dy = a[i].y - a[j].y, dz = a[i].z - a[j].z, d2 = dx * dx + dy * dy + dz * dz, r = 1.2 * (radius(a[i].el) + radius(a[j].el));
        if (d2 < r * r && d2 > 0.16) out.push([i, j]);
      }
    }
    return (bondCache = out);
  }
  function neighbours(i) {
    var out = [];
    bonds().forEach(function (b) { if (b[0] === i) out.push(b[1]); else if (b[1] === i) out.push(b[0]); });
    return out;
  }
  // The atoms reached from `start` without passing `blocked` (and without the bond start-blocked):
  // the fragment on the side of `start`. `null` when `blocked` is reached all the same (a ring).
  function side(start, blocked) {
    var seen = {}, queue = [start];
    seen[start] = true;
    while (queue.length) {
      var i = queue.shift();
      var next = neighbours(i);
      for (var k = 0; k < next.length; k++) {
        var j = next[k];
        if (i === start && j === blocked) continue;
        if (j === blocked) return null;
        if (!seen[j]) { seen[j] = true; queue.push(j); }
      }
    }
    return Object.keys(seen).map(Number);
  }
  // ---- Drawing ----------------------------------------------------------------------------------
  function fit() {
    var n = mol.atoms.length;
    if (!n) return;
    var c = [0, 0, 0];
    mol.atoms.forEach(function (a) { c[0] += a.x / n; c[1] += a.y / n; c[2] += a.z / n; });
    center = c;
    var far = 1;
    mol.atoms.forEach(function (a) { far = Math.max(far, norm(sub([a.x, a.y, a.z], c)) + 1.2); });
    scale = 0.45 * Math.min(canvas.clientWidth || 600, canvas.clientHeight || 480) / far;
    zoom = 1; pan = [0, 0];
  }
  function project(p) {
    var v = sub(p, center), s = scale * zoom, w = canvas.clientWidth / 2, h = canvas.clientHeight / 2;
    var x = R[0][0] * v[0] + R[0][1] * v[1] + R[0][2] * v[2], y = R[1][0] * v[0] + R[1][1] * v[1] + R[1][2] * v[2], z = R[2][0] * v[0] + R[2][1] * v[1] + R[2][2] * v[2];
    return { x: w + pan[0] + s * x, y: h + pan[1] - s * y, z: z };
  }
  // The point of the screen (`sx`, `sy`) at the depth `zv` of the view (0: the centre).
  function unproject(sx, sy, zv) {
    var s = scale * zoom, w = canvas.clientWidth / 2, h = canvas.clientHeight / 2;
    var vx = (sx - w - pan[0]) / s, vy = -(sy - h - pan[1]) / s;
    return [0, 1, 2].map(function (k) { return center[k] + R[0][k] * vx + R[1][k] * vy + R[2][k] * zv; });
  }
  function depthOf(p) { var v = sub(p, center); return R[2][0] * v[0] + R[2][1] * v[1] + R[2][2] * v[2]; }
  function atomRadius(el) {
    var s = scale * zoom;
    if (style === 'spacefill') return s * 1.6 * Math.max(0.6, radius(el));
    if (style === 'stick') return s * 0.16;
    return s * Math.max(0.16, 0.32 * radius(el));
  }
  // ---- The asymmetric ellipsoids of -aerp and -aerpv2 ------------------------------------------------
  // The potential of mopt-rs (pes/bias/ellipsoid.rs): each ellipsoid sits at `distance` from its root
  // towards the axis atom, z along that bond; every atom but its own two and the off-targets feels
  // eps (r^-12 - 2 r^-6) of the ellipsoidal distance r, and so do the ellipsoids of one option among
  // themselves. The turn of each about its bond is free: the page takes the best of 72 angles, then
  // refines it, as the calculation starts it.
  // The soft bodies of -softbody (pes/bias/soft_body.rs) are drawn beside them: ellipsoids on the bond with
  // the volume of a sphere of START.lj.soft.radius Å. A flat one is drawn at the best angle about its bond.
  var BOHR = 0.529177210903, KJ_PER_HARTREE = 2625.4996394799;
  var ovoid = null, OVOID_COLOURS = ['#0d9488', '#d97706', '#9333ea', '#2563eb', '#db2777', '#65a30d'];
  function atomNumbers(text) {
    var out = [];
    String(text).split(',').forEach(function (part) {
      var m = /^\s*(\d+)(?:-(\d+))?\s*$/.exec(part);
      if (!m) throw new Error('"' + text + '" is not a list of atoms (such as 1,3-5)');
      for (var k = +m[1]; k <= +(m[2] || m[1]); k++) if (k > 0) out.push(k - 1);
    });
    return out;
  }
  function parseOvoids(text) {
    var sets = [], now = null, words = text.split(/\s+/).filter(Boolean), n = mol.atoms.length;
    function begin(uff, soft) { now = { uff: uff, soft: !!soft, list: [] }; sets.push(now); }
    function known(list) { list.forEach(function (i) { if (i >= n) throw new Error('atom ' + (i + 1) + ' of a structure of ' + n); }); }
    for (var k = 0; k < words.length;) {
      if (/^(-aerp|--asymmetric_ellipsoidal_repulsive_potential)(v2|_v2)?$/.test(words[k])) { begin(/v2$/.test(words[k])); k++; continue; }
      if (/^(-softbody|--soft_body)$/.test(words[k])) { begin(false, true); k++; continue; }
      if (!now) begin(false);
      if (now.soft) {
        var b = words.slice(k, k + 10); k += 10;
        if (b.length < 10) throw new Error('a soft body takes ten values: attraction, repulsion, attraction to a vacant site, crowding, distance, ratio of the axes, flatness, root,axis, atoms left out (0: none), metals (0: none)');
        var ends = atomNumbers(b[7]), far = Number(b[4]), ratio = Number(b[5]), flat = Number(b[6]), strengths = b.slice(0, 4).map(Number);
        if (ends.length !== 2 || ends[0] === ends[1]) throw new Error('two different atoms, the root and the axis: ' + b[7]);
        if (!isFinite(far) || !(ratio > 0 && isFinite(ratio) && flat > 0 && isFinite(flat))) throw new Error('the distance is a number, the ratios of the axes are positive ones: ' + b.slice(4, 7).join(' '));
        if (!strengths.every(function (v) { return v >= 0 && isFinite(v); })) throw new Error('the four strengths of a soft body are not negative: ' + b.slice(0, 4).join(' '));
        var off = b[8] === '0' ? [] : atomNumbers(b[8]);
        known(off); if (b[9] !== '0') known(atomNumbers(b[9]));
        known(ends);
        var S = START.lj.soft.radius, long = S * Math.pow(ratio, 2 / 3), across = S * Math.pow(ratio, -1 / 3), wide = across * Math.sqrt(flat), thin = across / Math.sqrt(flat);
        now.list.push({ sigma: [wide, wide, thin, thin, long, long], distance: far, root: ends[0], axis: ends[1], off: off, ratio: ratio, flat: flat, strengths: strengths });
        continue;
      }
      var w = words.slice(k, k + 5); k += 5;
      if (w.length < 5) throw new Error('an ellipsoid takes five values: well, six semi-axes, distance, root,axis, off-targets (0: none)');
      var sigma = w[1].split(',').map(Number), pair = atomNumbers(w[3]), eps = Number(w[0]), distance = Number(w[2]);
      if (sigma.length !== 6 || !sigma.every(function (v) { return v > 0; })) throw new Error('the semi-axes are six positive lengths (Å): ' + w[1]);
      if (pair.length !== 2 || pair[0] === pair[1]) throw new Error('two different atoms, the root and the axis: ' + w[3]);
      if (!isFinite(eps) || eps < 0 || !isFinite(distance)) throw new Error('not a number: ' + w[0] + ' or ' + w[2]);
      var off = w[4] === '0' ? [] : atomNumbers(w[4]);
      known(pair.concat(off));
      now.list.push({ eps: eps / KJ_PER_HARTREE, sigma: sigma, distance: distance, root: pair[0], axis: pair[1], off: off });
    }
    return sets;
  }
  // The axes of one (z along its bond) and its centre.
  function ovoidFrame(e) {
    var u = unit(sub(pos(e.axis), pos(e.root))), k = 0;
    for (var q = 1; q < 3; q++) if (Math.abs(u[q]) < Math.abs(u[k])) k = q;
    var r = [0, 0, 0]; r[k] = 1;
    var e1 = unit(sub(r, mul(u, dot(r, u))));
    return { f: [e1, cross(u, e1), u], c: add(pos(e.root), mul(u, e.distance)) };
  }
  // The energy (kJ/mol) of the atoms around a soft body turned by `phi`, and the angle of the lowest one.
  function softEnergy(e, geo, phi) {
    var S = START.lj.soft, s = Math.sin(phi), c = Math.cos(phi), sum = 0, a2 = [e.sigma[0], e.sigma[2], e.sigma[4]].map(function (v) { return v * v; });
    function element(el) { return Math.max(1, Math.min(86, ELEMENTS.indexOf(el) + 1)) - 1; }
    function size(z) { return START.lj.uff[z][1] * BOHR / 2; }
    mol.atoms.forEach(function (a, i) {
      if (i === e.root || i === e.axis || e.off.indexOf(i) >= 0) return;
      var z = element(a.el), d = sub(pos(i), geo.c), x = dot(d, geo.f[0]), y = dot(d, geo.f[1]), r = Math.sqrt(dot(d, d)), n = [(c * x - s * y) / r, (s * x + c * y) / r, dot(d, geo.f[2]) / r], out = 0, t = 0;
      for (var k = 0; k < 3; k++) { out += n[k] * n[k] / a2[k]; t += a2[k] * (n[k] * n[k] - 1 / 3); }
      t *= 24 / 5 / (r * r);
      var b = r / BOHR, far = S.damping * (size(5) + size(z)) / BOHR;
      sum -= e.strengths[0] * KJ_PER_HARTREE * Math.sqrt(S.c6[5] * S.c6[z]) * Math.pow(b, 8) / (Math.pow(b, 14) + 6 * Math.pow(far, 14)) * (t + Math.sqrt(1 + t * t));
      sum += e.strengths[1] * Math.exp(-(r - (1 / Math.sqrt(out) - S.radius) - size(z)) / S.decay);
    });
    return sum;
  }
  function turnSoft(e, geo) {
    var best = 0, low = Infinity;
    if (e.flat === 1) return 0;
    for (var k = 0; k < 180; k++) { var v = softEnergy(e, geo, k * Math.PI / 180); if (v < low) { low = v; best = k * Math.PI / 180; } }
    return best;
  }
  // The potential of one option against the angles `phi`: the energy (Hartree) and, for each
  // ellipsoid, its frame, its centre and the atom that is deepest in it.
  function ovoidPotential(set) {
    var table = START.lj[set.uff ? 'uff' : 'gnb'], S76 = Math.pow(2, 7 / 6);
    var atom = mol.atoms.map(function (a) { var p = table[Math.max(1, Math.min(86, ELEMENTS.indexOf(a.el) + 1)) - 1]; return { eps: p[0], sigma: p[1] * BOHR / 2 }; });
    // The rule of the semi-axes with the radius of the atom, in Å (the power 7/6 of UFF is of Bohr).
    function combined(s, t) { return set.uff ? Math.pow((s + t) / BOHR, 7 / 6) * BOHR : Math.sqrt(Math.pow(2, 14 / 6) * s * t); }
    var geo = set.list.map(ovoidFrame);
    function local(i, phi, p) { var f = geo[i].f, d = sub(p, geo[i].c), x = dot(d, f[0]), y = dot(d, f[1]), s = Math.sin(phi), c = Math.cos(phi); return [c * x - s * y, s * x + c * y, dot(d, f[2])]; }
    function reduced(x, axis) { var s = 0; for (var k = 0; k < 3; k++) { var q = x[k] / axis(2 * k + (x[k] > 0 ? 0 : 1)); s += q * q; } return Math.sqrt(s); }
    function lj(r, eps) { var i6 = Math.pow(1 / r, 6); return eps * (i6 * i6 - 2 * i6); }
    var targets = set.list.map(function (e) { return atom.map(function (a, i) { return i; }).filter(function (i) { return i !== e.root && i !== e.axis && e.off.indexOf(i) < 0; }); });
    function ofOne(i, phi, nearest) {
      var e = set.list[i], sum = 0;
      targets[i].forEach(function (a) {
        var t = atom[a], r = reduced(local(i, phi, pos(a)), function (q) { return combined(e.sigma[q], t.sigma); });
        if (nearest && r < nearest.r) { nearest.r = r; nearest.atom = a; }
        sum += lj(r, Math.sqrt(Math.sqrt(e.eps * t.eps) * t.eps));
      });
      return sum;
    }
    function ofPair(i, j, phi) {
      var a = set.list[i], b = set.list[j];
      var ri = reduced(local(i, phi[i], geo[j].c), function (q) { return S76 * a.sigma[q]; }), rj = reduced(local(j, phi[j], geo[i].c), function (q) { return S76 * b.sigma[q]; });
      return lj(Math.sqrt(ri * rj), Math.sqrt(a.eps * b.eps));
    }
    function energy(phi) { var sum = 0; for (var i = 0; i < phi.length; i++) { sum += ofOne(i, phi[i]); for (var j = i + 1; j < phi.length; j++) sum += ofPair(i, j, phi); } return sum; }
    // What changes with the angle of ellipsoid `i` alone.
    function along(i, phi, v) { var q = phi.slice(); q[i] = v; var sum = ofOne(i, v); for (var j = 0; j < q.length; j++) if (j !== i) sum += ofPair(Math.min(i, j), Math.max(i, j), q); return sum; }
    return { geo: geo, combined: combined, energy: energy, along: along, ofOne: ofOne };
  }
  function relaxOvoids(set) {
    var P = ovoidPotential(set), n = set.list.length, phi = set.list.map(function () { return 0; }), step = Math.PI / 36, i, k;
    for (var pass = 0; pass < 2; pass++) for (i = 0; i < n; i++) {
      var best = P.along(i, phi, phi[i]), at = phi[i];
      for (k = 0; k < 72; k++) { var v = P.along(i, phi, k * step); if (v < best) { best = v; at = k * step; } }
      phi[i] = at;
    }
    // Golden sections about each angle in turn, until none moves.
    var G = (Math.sqrt(5) - 1) / 2;
    for (var sweep = 0; sweep < 60; sweep++) {
      var largest = 0;
      for (i = 0; i < n; i++) {
        var a = phi[i] - step, b = phi[i] + step, x = b - G * (b - a), y = a + G * (b - a), fx = P.along(i, phi, x), fy = P.along(i, phi, y);
        while (b - a > 1e-7) { if (fx < fy) { b = y; y = x; fy = fx; x = b - G * (b - a); fx = P.along(i, phi, x); } else { a = x; x = y; fx = fy; y = a + G * (b - a); fy = P.along(i, phi, y); } }
        var to = (a + b) / 2;
        if (P.along(i, phi, to) < P.along(i, phi, phi[i])) { largest = Math.max(largest, Math.abs(to - phi[i])); phi[i] = to; }
      }
      if (largest < 1e-6) break;
    }
    return { P: P, phi: phi, energy: P.energy(phi) };
  }
  // The surface of one: at the direction d of its own frame the point d_k s_k, s_k the semi-axis of
  // that side: eight octants of ellipsoids that meet on the planes of the frame.
  function ovoidMesh(geo, phi, axes) {
    var NT = 18, NP = 36, rows = [], out = [], s = Math.sin(phi), c = Math.cos(phi);
    var ex = add(mul(geo.f[0], c), mul(geo.f[1], -s)), ey = add(mul(geo.f[0], s), mul(geo.f[1], c));
    for (var i = 0; i <= NT; i++) {
      var th = Math.PI * i / NT, row = [];
      for (var j = 0; j < NP; j++) {
        var ph = 2 * Math.PI * j / NP, d = [Math.sin(th) * Math.cos(ph), Math.sin(th) * Math.sin(ph), Math.cos(th)];
        var v = d.map(function (x, k) { return x * axes[2 * k + (x > 0 ? 0 : 1)]; });
        row.push(add(geo.c, add(add(mul(ex, v[0]), mul(ey, v[1])), mul(geo.f[2], v[2]))));
      }
      rows.push(row);
    }
    function push(a, b, e) { out.push(a[0], a[1], a[2], b[0], b[1], b[2], e[0], e[1], e[2]); }
    for (i = 0; i < NT; i++) for (j = 0; j < NP; j++) { var q = (j + 1) % NP; if (i > 0) push(rows[i][j], rows[i + 1][j], rows[i][q]); if (i < NT - 1) push(rows[i][q], rows[i + 1][j], rows[i + 1][q]); }
    return new Float32Array(out);
  }
  // The meshes for the structure as it is now (kept while no atom moves).
  function ovoidSurfaces() {
    if (!ovoid) return [];
    var key = ovoid.surface + '|' + mol.atoms.map(function (a) { return a.el + a.x + ',' + a.y + ',' + a.z; }).join(';');
    if (ovoid.key !== key) {
      ovoid.key = key; ovoid.meshes = []; ovoid.rows = [];
      try {
        var count = 0;
        parseOvoids(ovoid.text).forEach(function (set, nr) {
          if (set.soft) {
            set.list.forEach(function (e) {
              var c = OVOID_COLOURS[count++ % OVOID_COLOURS.length], g = ovoidFrame(e), phi = turnSoft(e, g);
              ovoid.meshes.push({ tris: ovoidMesh(g, phi, e.sigma), colour: c });
              ovoid.rows.push({ set: nr, soft: true, root: e.root, axis: e.axis, ratio: e.ratio, flat: e.flat, phi: phi, axes: e.sigma, strengths: e.strengths, colour: c });
            });
            return;
          }
          var r = relaxOvoids(set);
          set.list.forEach(function (e, i) {
            var axes = e.sigma, near1 = { r: Infinity, atom: -1 };
            if (ovoid.surface !== 'axes') { var t = START.lj[set.uff ? 'uff' : 'gnb'][ELEMENTS.indexOf(ovoid.surface)][1] * BOHR / 2; axes = e.sigma.map(function (v) { return r.P.combined(v, t); }); }
            r.P.ofOne(i, r.phi[i], near1);
            ovoid.meshes.push({ tris: ovoidMesh(r.P.geo[i], r.phi[i], axes), colour: OVOID_COLOURS[count++ % OVOID_COLOURS.length] });
            ovoid.rows.push({ set: nr, uff: set.uff, root: e.root, axis: e.axis, phi: r.phi[i], energy: r.energy, atom: near1.atom, r: near1.r, axes: axes, colour: ovoid.meshes[ovoid.meshes.length - 1].colour });
          });
        });
        ovoid.error = null;
      } catch (e) { ovoid.error = e.message; }
      ovoidTable();
    }
    return ovoid.meshes.map(function (m) { return { tris: m.tris, colour: m.colour, alpha: ovoid.alpha }; });
  }
  function ovoidTable() {
    var out = document.getElementById('ovoid-out');
    if (!out) return;
    if (!ovoid) { out.innerHTML = ''; return; }
    if (ovoid.error) { out.innerHTML = '<p class="note warn">Not drawn: ' + esc(ovoid.error) + '.</p>'; return; }
    var html = '', sums = {}, soft = ovoid.rows.filter(function (r) { return r.soft; }), rows = ovoid.rows.filter(function (r) { return !r.soft; });
    if (soft.length) {
      html += '<table class="desc"><tr><th></th><th>bond</th><th title="ratio of the axes, flatness">shape</th><th title="along the bond, wide side, thin side">half axes (Å)</th><th title="carbon atoms">attr.</th><th title="kJ/mol">rep.</th></tr>';
      soft.forEach(function (r) { html += '<tr><td style="color:' + r.colour + '">●</td><td>' + esc(label(r.root)) + ' → ' + esc(label(r.axis)) + '</td><td>' + r.ratio.toFixed(2) + ', ' + r.flat.toFixed(2) + '</td><td>' + [4, 0, 2].map(function (k) { return r.axes[k].toFixed(1); }).join(' × ') + '</td><td>' + r.strengths[0].toFixed(2) + '</td><td>' + r.strengths[1].toFixed(1) + '</td></tr>'; });
      html += '</table><p class="note">-softbody: attraction in carbon atoms, repulsion in kJ/mol. The drawn surface is the one from which the repulsion counts; a flat body is drawn at the angle of the lowest energy.</p>';
    }
    if (!rows.length) { out.innerHTML = html; return; }
    html += '<table class="desc"><tr><th></th><th>root → axis</th><th>turn (°)</th><th>deepest atom (r)</th></tr>';
    rows.forEach(function (r) { sums[r.set] = r; html += '<tr><td style="color:' + r.colour + '">●</td><td>' + esc(label(r.root)) + ' → ' + esc(label(r.axis)) + '</td><td>' + (((r.phi * 180 / Math.PI) % 360 + 360) % 360).toFixed(1) + '</td><td>' + (r.atom < 0 ? '—' : esc(label(r.atom)) + ' (' + r.r.toFixed(3) + ')') + '</td></tr>'; });
    html += '</table>' + Object.keys(sums).map(function (k) { return '<p class="note">' + (sums[k].uff ? '-aerpv2' : '-aerp') + ': <b>' + (sums[k].energy * KJ_PER_HARTREE).toFixed(4) + '</b> kJ/mol for this structure.</p>'; }).join('') + '<p class="note">r: the ellipsoidal distance to the atom; the potential is lowest at 1 and repels below 2<sup>-1/6</sup> = 0.891.</p>';
    out.innerHTML = html;
  }
  function showOvoids(text) {
    var sets = parseOvoids(text), n = sets.reduce(function (s, x) { return s + x.list.length; }, 0);
    if (!n) throw new Error('no ellipsoid is given');
    ovoid = { text: text, surface: document.getElementById('ovoid-surface').value, alpha: +document.getElementById('ovoid-alpha').value, key: null, meshes: [], rows: [] };
    draw();
    return n;
  }
  // The fill of a surface triangle: its colour shaded by the angle to the view (both sides lit).
  function hexRgb(hex) { var m = /^#?([0-9a-f]{2})([0-9a-f]{2})([0-9a-f]{2})$/i.exec(hex); return m ? [1, 2, 3].map(function (k) { return parseInt(m[k], 16); }) : [128, 128, 128]; }
  function shaded(rgb, light, alpha) { return 'rgba(' + rgb.map(function (v) { return Math.round(v * light); }).join(',') + ',' + alpha + ')'; }
  // sign(lambda2) rho: blue (attraction) - green (dispersion) - red (repulsion), over +-0.04 a.u.
  function nciColour(v) {
    var t = Math.max(-1, Math.min(1, v / 0.04)), green = [40, 170, 60], end = t < 0 ? [30, 60, 230] : [230, 40, 30], s = Math.abs(t);
    return green.map(function (g, k) { return Math.round(g + s * (end[k] - g)); });
  }
  function surfaceItems(items) {
    var s = scale * zoom, w = canvas.clientWidth / 2, h = canvas.clientHeight / 2;
    surfaces.concat(ovoidSurfaces()).forEach(function (sf) {
      if (sf.hidden) return;
      var t = sf.tris, n = t.length / 9, rgb = hexRgb(sf.colour || '#3070d0');
      // While the figure turns, a large surface is drawn every fourth triangle.
      var step = dragging && n > 20000 ? 4 : 1;
      for (var k = 0; k < n; k += step) {
        var o = 9 * k, q = [], zsum = 0;
        for (var c = 0; c < 3; c++) {
          var vx = t[o + 3 * c] - center[0], vy = t[o + 3 * c + 1] - center[1], vz = t[o + 3 * c + 2] - center[2];
          var x = R[0][0] * vx + R[0][1] * vy + R[0][2] * vz, y = R[1][0] * vx + R[1][1] * vy + R[1][2] * vz, z = R[2][0] * vx + R[2][1] * vy + R[2][2] * vz;
          q.push(w + pan[0] + s * x, h + pan[1] - s * y); zsum += z;
        }
        var e1 = [t[o + 3] - t[o], t[o + 4] - t[o + 1], t[o + 5] - t[o + 2]], e2 = [t[o + 6] - t[o], t[o + 7] - t[o + 1], t[o + 8] - t[o + 2]];
        var nn = cross(e1, e2), len = norm(nn) || 1, nz = (R[2][0] * nn[0] + R[2][1] * nn[1] + R[2][2] * nn[2]) / len;
        var light = 0.35 + 0.65 * Math.abs(nz), col = rgb;
        if (sf.cols) col = nciColour((sf.cols[3 * k] + sf.cols[3 * k + 1] + sf.cols[3 * k + 2]) / 3);
        items.push({ z: zsum / 3, tri: q, fill: shaded(col, light, sf.alpha || 0.7) });
      }
    });
  }
  function draw() {
    var dpr = window.devicePixelRatio || 1, w = canvas.clientWidth, h = canvas.clientHeight;
    if (canvas.width !== Math.round(w * dpr) || canvas.height !== Math.round(h * dpr)) { canvas.width = Math.round(w * dpr); canvas.height = Math.round(h * dpr); }
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.fillStyle = css('--viewer-bg', '#ffffff'); ctx.fillRect(0, 0, w, h);
    var p = mol.atoms.map(function (a) { return project([a.x, a.y, a.z]); }), s = scale * zoom;
    if (mol.cell) {
      var c = mol.cell, corner = function (i, j, k) { return project(add(add(mul(c[0], i), mul(c[1], j)), mul(c[2], k))); };
      ctx.strokeStyle = css('--viewer-cell', 'rgba(0,0,0,.45)'); ctx.lineWidth = 1; ctx.setLineDash([4, 3]);
      [[0, 0, 0, 1, 0, 0], [0, 0, 0, 0, 1, 0], [0, 0, 0, 0, 0, 1], [1, 0, 0, 1, 1, 0], [1, 0, 0, 1, 0, 1], [0, 1, 0, 1, 1, 0], [0, 1, 0, 0, 1, 1], [0, 0, 1, 1, 0, 1], [0, 0, 1, 0, 1, 1], [1, 1, 0, 1, 1, 1], [1, 0, 1, 1, 1, 1], [0, 1, 1, 1, 1, 1]].forEach(function (e) {
        var a = corner(e[0], e[1], e[2]), b = corner(e[3], e[4], e[5]); ctx.beginPath(); ctx.moveTo(a.x, a.y); ctx.lineTo(b.x, b.y); ctx.stroke();
      });
      ctx.setLineDash([]);
    }
    var items = [];
    if (style !== 'spacefill') bonds().forEach(function (b) { items.push({ z: (p[b[0]].z + p[b[1]].z) / 2 - 0.01, bond: b }); });
    mol.atoms.forEach(function (a, i) { items.push({ z: p[i].z, atom: i }); });
    surfaceItems(items);
    items.sort(function (u, v) { return u.z - v.z; });
    var chosen = {}, isHeld = {}, isLit = {};
    highlight.forEach(function (i) { isLit[i] = true; });
    selection.forEach(function (i, k) { chosen[i] = k + 1; });
    held.forEach(function (i) { isHeld[i] = true; });
    var lineWidth = style === 'stick' ? 0.3 * s : 0.13 * s;
    items.forEach(function (it) {
      if (it.tri) {
        var q = it.tri;
        ctx.fillStyle = it.fill; ctx.beginPath(); ctx.moveTo(q[0], q[1]); ctx.lineTo(q[2], q[3]); ctx.lineTo(q[4], q[5]); ctx.closePath(); ctx.fill();
        return;
      }
      if (it.bond) {
        var i = it.bond[0], j = it.bond[1], mx = (p[i].x + p[j].x) / 2, my = (p[i].y + p[j].y) / 2;
        ctx.lineCap = 'round'; ctx.lineWidth = Math.max(1.5, lineWidth);
        ctx.strokeStyle = colour(mol.atoms[i].el, i); ctx.beginPath(); ctx.moveTo(p[i].x, p[i].y); ctx.lineTo(mx, my); ctx.stroke();
        ctx.strokeStyle = colour(mol.atoms[j].el, j); ctx.beginPath(); ctx.moveTo(mx, my); ctx.lineTo(p[j].x, p[j].y); ctx.stroke();
        return;
      }
      var a = mol.atoms[it.atom], qa = p[it.atom], r = Math.max(2, atomRadius(a.el)), col = colour(a.el, it.atom);
      var g = ctx.createRadialGradient(qa.x - 0.35 * r, qa.y - 0.35 * r, 0.1 * r, qa.x, qa.y, r);
      g.addColorStop(0, '#ffffff'); g.addColorStop(0.25, col); g.addColorStop(1, shade(col));
      ctx.fillStyle = g; ctx.beginPath(); ctx.arc(qa.x, qa.y, r, 0, 2 * Math.PI); ctx.fill();
      ctx.lineWidth = 0.8; ctx.strokeStyle = 'rgba(0,0,0,.45)'; ctx.stroke();
      if (isHeld[it.atom]) {
        ctx.lineWidth = 2; ctx.setLineDash([3, 3]); ctx.strokeStyle = css('--ok', '#138a4b');
        ctx.beginPath(); ctx.arc(qa.x, qa.y, r + 7, 0, 2 * Math.PI); ctx.stroke(); ctx.setLineDash([]);
      }
      if (chosen[it.atom]) {
        ctx.lineWidth = 3; ctx.strokeStyle = css('--accent', '#0a7cff');
        ctx.beginPath(); ctx.arc(qa.x, qa.y, r + 4, 0, 2 * Math.PI); ctx.stroke();
      }
      if (isLit[it.atom]) {
        ctx.lineWidth = 3; ctx.strokeStyle = '#e0a800';
        ctx.beginPath(); ctx.arc(qa.x, qa.y, r + 9, 0, 2 * Math.PI); ctx.stroke();
      }
    });
    if (showDipole && dipole && mol.atoms.length) drawDipole();
    ctx.font = '600 12px system-ui, sans-serif'; ctx.textAlign = 'center'; ctx.textBaseline = 'middle';
    var q = charges && charges.values.length === mol.atoms.length ? charges.values : null;
    mol.atoms.forEach(function (a, i) {
      var text = labels === 'element-index' ? a.el + (i + 1) : labels === 'element' ? a.el : labels === 'index' ? String(i + 1) : labels === 'charge' ? (q ? (q[i] >= 0 ? '+' : '') + q[i].toFixed(2) : '') : '';
      if (chosen[i]) text = (text ? text + ' ' : '') + '[' + mark(chosen[i] - 1) + ']';
      if (!text) return;
      var qq = p[i], y = qq.y - Math.max(2, atomRadius(a.el)) - 8;
      ctx.lineWidth = 3; ctx.strokeStyle = css('--viewer-halo', 'rgba(255,255,255,.85)'); ctx.strokeText(text, qq.x, y);
      ctx.fillStyle = chosen[i] ? css('--accent', '#0a7cff') : css('--viewer-ink', '#111'); ctx.fillText(text, qq.x, y);
    });
  }
  // The dipole as an arrow from the centre of the atoms (0.5 Angstrom per debye).
  function drawDipole() {
    var n = mol.atoms.length, c = [0, 0, 0];
    mol.atoms.forEach(function (a) { c[0] += a.x / n; c[1] += a.y / n; c[2] += a.z / n; });
    var d = dipole.debye, size = norm(d);
    if (!(size > 1e-6)) return;
    var a = project(c), b = project(add(c, mul(d, 0.5))), ang = Math.atan2(b.y - a.y, b.x - a.x);
    ctx.strokeStyle = css('--accent', '#0a7cff'); ctx.fillStyle = ctx.strokeStyle; ctx.lineWidth = 3;
    ctx.beginPath(); ctx.moveTo(a.x, a.y); ctx.lineTo(b.x, b.y); ctx.stroke();
    ctx.beginPath(); ctx.moveTo(b.x, b.y); ctx.lineTo(b.x - 12 * Math.cos(ang - 0.4), b.y - 12 * Math.sin(ang - 0.4)); ctx.lineTo(b.x - 12 * Math.cos(ang + 0.4), b.y - 12 * Math.sin(ang + 0.4)); ctx.closePath(); ctx.fill();
    ctx.font = '600 12px system-ui, sans-serif'; ctx.textAlign = 'left';
    ctx.fillText(size.toFixed(2) + ' D', b.x + 6, b.y);
  }
  function shade(hex) {
    var m = /^#?([0-9a-f]{2})([0-9a-f]{2})([0-9a-f]{2})$/i.exec(hex);
    if (!m) return hex;
    return 'rgb(' + [1, 2, 3].map(function (k) { return Math.round(parseInt(m[k], 16) * 0.45); }).join(',') + ')';
  }
  // ---- Pointer ----------------------------------------------------------------------------------
  var drag = null;
  canvas.addEventListener('pointerdown', function (e) { drag = { x: e.clientX, y: e.clientY, moved: false, pan: e.shiftKey || e.button === 2, atoms: (e.altKey || dragMoves) && tool !== 'draw' && selection.length > 0, before: null }; canvas.setPointerCapture(e.pointerId); });
  canvas.addEventListener('pointermove', function (e) {
    if (!drag) return;
    var dx = e.clientX - drag.x, dy = e.clientY - drag.y;
    if (Math.abs(dx) + Math.abs(dy) > 3) drag.moved = true;
    if (!drag.moved) return;
    dragging = true;
    drag.x = e.clientX; drag.y = e.clientY;
    if (drag.atoms) {
      if (!drag.before) { stopPlay(); drag.before = snapshot(); }
      if (drag.pan && selection.length > 1) { var o = pivotOf(selection); turnAtoms(selection, R[1], dx * 0.01, o); turnAtoms(selection, R[0], dy * 0.01, o); }
      else shiftAtoms(selection, add(mul(R[0], dx / (scale * zoom)), mul(R[1], -dy / (scale * zoom))));
      bondCache = null;
    } else if (drag.pan) { pan[0] += dx; pan[1] += dy; } else { R = multiply(rotation(dy * 0.01, dx * 0.01), R); }
    draw();
  });
  canvas.addEventListener('pointerup', function (e) {
    var wasDrag = dragging;
    dragging = false;
    if (drag && !drag.moved) pick(e);
    else if (drag && drag.before) finishMove(drag.before, drag.pan && selection.length > 1 ? 'turned' : 'moved');
    else if (wasDrag) draw();
    drag = null;
  });
  canvas.addEventListener('contextmenu', function (e) { e.preventDefault(); });
  canvas.addEventListener('wheel', function (e) { e.preventDefault(); zoom *= e.deltaY < 0 ? 1.1 : 1 / 1.1; draw(); }, { passive: false });
  function rotation(ax, ay) {
    var cx = Math.cos(ax), sx = Math.sin(ax), cy = Math.cos(ay), sy = Math.sin(ay);
    return multiply([[1, 0, 0], [0, cx, -sx], [0, sx, cx]], [[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]]);
  }
  function multiply(a, b) { return a.map(function (row) { return [0, 1, 2].map(function (j) { return row[0] * b[0][j] + row[1] * b[1][j] + row[2] * b[2][j]; }); }); }
  // The atom under the screen point (the front one), or -1.
  function atomAt(x, y) {
    var best = -1, bestZ = -Infinity;
    mol.atoms.forEach(function (a, i) {
      var q = project([a.x, a.y, a.z]), r = Math.max(6, atomRadius(a.el));
      if ((q.x - x) * (q.x - x) + (q.y - y) * (q.y - y) <= r * r && q.z > bestZ) { best = i; bestZ = q.z; }
    });
    return best;
  }
  function pick(e) {
    var rect = canvas.getBoundingClientRect(), x = e.clientX - rect.left, y = e.clientY - rect.top, best = atomAt(x, y);
    if (tool === 'draw') {
      // Drawing: a click on an atom makes it the one to bond to; on empty space it places.
      if (best >= 0) { selection = selection.length === 1 && selection[0] === best ? [] : [best]; changed(); }
      else placeAt(x, y);
      return;
    }
    if (best < 0) return;
    var k = selection.indexOf(best);
    if (k >= 0) selection.splice(k, 1);
    else selection.push(best);
    changed();
  }
  // The name of the `k`-th atom chosen: A, B, C, D for the first four (those of a distance, an angle
  // or a dihedral), a number from the fifth on.
  function mark(k) { return k < 4 ? 'ABCD'.charAt(k) : String(k + 1); }
  // ---- Moving the chosen atoms as they are ----------------------------------------------------------
  // `dragMoves`: a drag on the figure moves the chosen atoms (with Shift or the right button: turns
  // them) instead of the view; Alt does the same for one drag.
  var dragMoves = false, moveStep = 0.25, turnStep = 15, turnAbout = 'centre';
  function pivotOf(list) {
    if (turnAbout === 'first') return pos(list[0]);
    return mul(list.reduce(function (s, i) { return add(s, pos(i)); }, [0, 0, 0]), 1 / list.length);
  }
  function shiftAtoms(list, v) { list.forEach(function (i) { put(i, add(pos(i), v)); }); }
  function turnAtoms(list, axis, angle, o) { list.forEach(function (i) { put(i, rotate(pos(i), o, axis, angle)); }); }
  // The atoms joined to those of `list` by bonds: their whole molecules.
  function wholeMolecules(list) {
    var seen = {}, queue = list.slice(), near = mol.atoms.map(function () { return []; });
    bonds().forEach(function (b) { near[b[0]].push(b[1]); near[b[1]].push(b[0]); });
    list.forEach(function (i) { seen[i] = true; });
    for (var h = 0; h < queue.length; h++) near[queue[h]].forEach(function (j) { if (!seen[j]) { seen[j] = true; queue.push(j); } });
    return queue;
  }
  // A drag that moved atoms, as one change that undo takes back.
  function finishMove(before, what) {
    var moved = mol.atoms.map(function (a) { return [a.x, a.y, a.z]; });
    mol = JSON.parse(before);
    act(function () { mol.graphKept = true; moved.forEach(function (p, i) { put(i, p); }); });
    say(selection.length + ' atom(s) ' + what + '.');
  }
  function moveSection() {
    var n = selection.length;
    var html = '<section id="fragment-move"><h3>Move the chosen atoms</h3><div class="row"><button type="button" data-do="choose-molecule" title="Add every atom joined to those chosen by bonds">Whole molecule</button>' + (n === 2 ? '<button type="button" data-do="choose-side" title="B and every atom on its side of the bond A-B">Side of B</button>' : '') + '<button type="button" data-do="choose-rest" title="The atoms that are not chosen">The others</button></div>';
    html += '<label class="row"><input type="checkbox" id="drag-moves"' + (dragMoves ? ' checked' : '') + '> Dragging moves them (Shift+drag turns them)</label><p class="note">Without the tick, Alt+drag moves and Alt+Shift+drag turns.</p>';
    html += '<div class="row"><label>Step (Å) <input id="move-step" type="number" min="0" step="0.05" value="' + moveStep + '"></label>' + [['left', '←'], ['right', '→'], ['up', '↑'], ['down', '↓'], ['near', 'nearer'], ['far', 'farther']].map(function (b) { return '<button type="button" data-do="move-selection" data-way="' + b[0] + '" aria-label="Move ' + b[0] + '">' + b[1] + '</button>'; }).join('') + '</div>';
    if (n > 1) html += '<div class="row"><label>Turn (°) <input id="turn-step" type="number" min="0" step="5" value="' + turnStep + '"></label><label>about <select id="turn-about"><option value="centre"' + (turnAbout === 'centre' ? ' selected' : '') + '>their centre</option><option value="first"' + (turnAbout === 'first' ? ' selected' : '') + '>atom A</option></select></label>' + [['x+', '⤓'], ['x-', '⤒'], ['y+', '⇥'], ['y-', '⇤'], ['z+', '↺'], ['z-', '↻']].map(function (b) { return '<button type="button" data-do="turn-selection" data-way="' + b[0] + '" aria-label="Turn about the ' + b[0].charAt(0) + ' axis of the view, ' + (b[0].charAt(1) === '+' ? 'forward' : 'back') + '">' + b[1] + '</button>'; }).join('') + '</div>';
    return html + '</section>';
  }
  // ---- Placing atoms and groups ----------------------------------------------------------------
  function findFragment(wanted) {
    wanted = String(wanted || '').trim().toLowerCase();
    return FRAGMENTS.filter(function (x) { return x.name.toLowerCase() === wanted || (x.alias || []).indexOf(wanted) >= 0; })[0] || null;
  }
  // Place the element or group of the palette at the screen point (`sx`, `sy`): bonded to the
  // chosen atom (the last one chosen) in the direction of the point at the depth of that atom,
  // or, with no atom chosen, at the point at the depth of the centre of the view.
  function placeAt(sx, sy) {
    var anchor = selection.length ? selection[selection.length - 1] : -1;
    var f = placeItem.kind === 'group' ? findFragment(placeItem.value) : null;
    if (placeItem.kind === 'group' && !f) { say('No group "' + placeItem.value + '".', true); return -1; }
    var el = f ? f.atoms[0][0] : placeItem.value, first = mol.atoms.length, why = '';
    act(function () {
      if (anchor < 0) {
        var p = unproject(sx, sy, 0);
        if (f) f.atoms.forEach(function (a) { mol.atoms.push({ el: a[0], x: p[0] + a[1], y: p[1] + a[2], z: p[2] + a[3] }); });
        else mol.atoms.push({ el: el, x: p[0], y: p[1], z: p[2] });
        return '';
      }
      var a0 = pos(anchor), q = unproject(sx, sy, depthOf(a0)), u = unit(sub(q, a0));
      if (norm(u) === 0) u = freeDirections(neighbours(anchor).map(function (j) { return unit(sub(pos(j), a0)); }), 1)[0];
      if (f) { why = placeGroup(anchor, u, f); return why; }
      var p2 = add(a0, mul(u, radius(mol.atoms[anchor].el) + radius(el)));
      mol.atoms.push({ el: el, x: p2[0], y: p2[1], z: p2[2] });
      if (document.getElementById('place-h') && document.getElementById('place-h').checked) fillHydrogens(first);
      return '';
    });
    selection = [first]; changed();
    if (!why) say((f ? f.name : el) + ' placed' + (anchor >= 0 ? ', bonded to ' + label(anchor) : '') + '; it is chosen now (click empty space to go on).');
    return first;
  }
  // Put the template `f` bonded to `root` along the unit vector `u`: its first atom at the sum of
  // the covalent radii, its port towards the root, turned about the bond to where it is farthest
  // from the other atoms; a note when it comes close to them all the same.
  function placeGroup(root, u, f) {
    var r = pos(root), first = f.atoms[0][0], length = radius(mol.atoms[root].el) + radius(first);
    var attach = add(r, mul(u, length));
    // The rotation that turns the port (from the first atom towards the root) onto -u.
    var port = unit(f.port), goal = mul(u, -1), axis = cross(port, goal), s = norm(axis), c = dot(port, goal);
    var turn = function (v) {
      if (s < 1e-9) return c > 0 ? v : rotate(v, [0, 0, 0], unit(cross(port, Math.abs(port[0]) < 0.9 ? [1, 0, 0] : [0, 1, 0])), Math.PI);
      return rotate(v, [0, 0, 0], mul(axis, 1 / s), Math.atan2(s, c));
    };
    var local = f.atoms.map(function (a) { return turn([a[1], a[2], a[3]]); });
    var keep = mol.atoms.filter(function (a, i) { return i !== root; });
    var best = null, bestScore = Infinity;
    for (var k = 0; k < 72; k++) {
      var t = k * Math.PI / 36, placed = local.map(function (v) { return add(attach, rotate(v, [0, 0, 0], u, t)); }), score = 0;
      placed.forEach(function (p, m) {
        keep.forEach(function (a) {
          var d = norm(sub(p, [a.x, a.y, a.z])), limit = 1.6 * (radius(f.atoms[m][0]) + radius(a.el)) + 0.5;
          if (d < limit) score += (limit - d) * (limit - d);
        });
      });
      if (score < bestScore - 1e-9) { bestScore = score; best = placed; }
    }
    best.forEach(function (p, m) { mol.atoms.push({ el: f.atoms[m][0], x: p[0], y: p[1], z: p[2] }); });
    bondCache = null;
    var closest = Infinity;
    best.forEach(function (p) { keep.forEach(function (a) { closest = Math.min(closest, norm(sub(p, [a.x, a.y, a.z]))); }); });
    return closest < 1.2 ? 'the new group comes within ' + closest.toFixed(2) + ' Å of other atoms (no turn about the bond keeps it clear)' : '';
  }
  // ---- Measures and changes of the geometry -------------------------------------------------------
  function distance(i, j) { return norm(sub(pos(i), pos(j))); }
  function angle(i, j, k) { var u = unit(sub(pos(i), pos(j))), v = unit(sub(pos(k), pos(j))); return Math.acos(Math.max(-1, Math.min(1, dot(u, v)))) * 180 / Math.PI; }
  function dihedral(i, j, k, l) {
    var b0 = sub(pos(i), pos(j)), b1 = unit(sub(pos(k), pos(j))), b2 = sub(pos(l), pos(k));
    var v = sub(b0, mul(b1, dot(b0, b1))), w = sub(b2, mul(b1, dot(b2, b1)));
    return Math.atan2(dot(cross(b1, v), w), dot(v, w)) * 180 / Math.PI;
  }
  // The atoms that move: `fragment` (the side of `moving` away from `fixed`) or the atom alone.
  function movers(moving, fixed, whole) {
    if (!whole) return { list: [moving], ring: false };
    var s = side(moving, fixed);
    return s ? { list: s, ring: false } : { list: [moving], ring: true };
  }
  function setDistance(a, b, value, mode) {
    var d = distance(a, b), u = unit(sub(pos(b), pos(a))), change = value - d, notes = [];
    var moveB = true, moveA = mode === 'both-fragments' || mode === 'both-atoms';
    var whole = mode === 'fragment-b' || mode === 'both-fragments';
    var share = moveA ? 0.5 : 1;
    if (moveB) { var mb = movers(b, a, whole); if (mb.ring) notes.push(label(b) + ' and ' + label(a) + ' are in one ring: ' + label(b) + ' alone moved'); mb.list.forEach(function (i) { put(i, add(pos(i), mul(u, share * change))); }); }
    if (moveA) { var ma = movers(a, b, whole); if (ma.ring) notes.push(label(a) + ' alone moved (a ring)'); ma.list.forEach(function (i) { put(i, add(pos(i), mul(u, -share * change))); }); }
    return notes;
  }
  function setAngle(a, b, c, value, mode) {
    var now = angle(a, b, c), axis = unit(cross(sub(pos(a), pos(b)), sub(pos(c), pos(b)))), notes = [];
    if (norm(axis) === 0) { axis = unit(cross(sub(pos(a), pos(b)), [0.31, 0.83, 0.47])); }
    var change = (value - now) * Math.PI / 180, o = pos(b);
    var moveC = mode === 'fragment-c' || mode === 'atom-c' || mode === 'both', moveA = mode === 'fragment-a' || mode === 'atom-a' || mode === 'both';
    var whole = mode === 'fragment-c' || mode === 'fragment-a' || mode === 'both';
    var share = moveA && moveC ? 0.5 : 1;
    if (moveC) { var mc = movers(c, b, whole); if (mc.ring) notes.push(label(c) + ' alone moved (a ring)'); mc.list.forEach(function (i) { if (i !== b) put(i, rotate(pos(i), o, axis, share * change)); }); }
    if (moveA) { var ma = movers(a, b, whole); if (ma.ring) notes.push(label(a) + ' alone moved (a ring)'); ma.list.forEach(function (i) { if (i !== b) put(i, rotate(pos(i), o, axis, -share * change)); }); }
    return notes;
  }
  function setDihedral(a, b, c, d, value, mode) {
    var now = dihedral(a, b, c, d), change = value - now, notes = [];
    while (change > 180) change -= 360;
    while (change < -180) change += 360;
    var axis = unit(sub(pos(c), pos(b))), o = pos(b), rad = change * Math.PI / 180;
    if (mode === 'atom-d') { put(d, rotate(pos(d), o, axis, rad)); return notes; }
    if (mode === 'fragment-a') {
      var sa = side(b, c);
      if (!sa) { notes.push('the bond ' + label(b) + '-' + label(c) + ' is in a ring: ' + label(a) + ' alone turned'); sa = [a]; }
      sa.forEach(function (i) { if (i !== b) put(i, rotate(pos(i), o, axis, -rad)); });
      return notes;
    }
    var sc = side(c, b);
    if (!sc) { notes.push('the bond ' + label(b) + '-' + label(c) + ' is in a ring: ' + label(d) + ' alone turned'); sc = [d]; }
    var share = mode === 'both' ? 0.5 : 1;
    sc.forEach(function (i) { if (i !== c) put(i, rotate(pos(i), o, axis, share * rad)); });
    if (mode === 'both') { var sb = side(b, c) || [a]; sb.forEach(function (i) { if (i !== b) put(i, rotate(pos(i), o, axis, -share * rad)); }); }
    return notes;
  }
  // ---- Atoms: element, hydrogens, substituents ----------------------------------------------------
  // Directions for `count` new bonds of an atom that has the bonds `taken` (unit vectors): one by
  // one the point of a sphere farthest (in angle) from those taken so far.
  function freeDirections(taken, count) {
    var points = [], n = 400, out = [], have = taken.slice();
    for (var k = 0; k < n; k++) {
      var z = 1 - 2 * (k + 0.5) / n, r = Math.sqrt(1 - z * z), t = k * Math.PI * (3 - Math.sqrt(5));
      points.push([r * Math.cos(t), r * Math.sin(t), z]);
    }
    for (var m = 0; m < count; m++) {
      var best = points[0], score = -Infinity;
      points.forEach(function (q) {
        var s = have.length ? Math.min.apply(null, have.map(function (h) { return Math.acos(Math.max(-1, Math.min(1, dot(h, q)))); })) : 0;
        if (s > score + 1e-9) { score = s; best = q; }
      });
      out.push(best); have.push(best);
    }
    return out;
  }
  function addHydrogens(i, count) {
    var here = pos(i), taken = neighbours(i).map(function (j) { return unit(sub(pos(j), here)); });
    var length = radius(mol.atoms[i].el) + radius('H');
    freeDirections(taken, count).forEach(function (u) { var p = add(here, mul(u, length)); mol.atoms.push({ el: 'H', x: p[0], y: p[1], z: p[2] }); });
    bondCache = null;
  }
  // The bonds of atom `i` counted by their orders, guessed from their lengths against the sum of
  // the covalent radii (a single bond): below 0.83 of it triple, below 0.91 double, below 0.95 one
  // and a half (aromatic); a bond to an atom without a usual valence (a metal) counts one.
  function bondsUsed(i) {
    var used = 0, el = mol.atoms[i].el;
    neighbours(i).forEach(function (j) {
      var ratio = distance(i, j) / (radius(el) + radius(mol.atoms[j].el));
      if (VALENCE[mol.atoms[j].el] === undefined) used += 1;
      else used += ratio < 0.83 ? 3 : ratio < 0.91 ? 2 : ratio < 0.95 ? 1.5 : 1;
    });
    return used;
  }
  // Hydrogens up to the usual valence of atom `i`; the number added.
  function fillHydrogens(i) {
    var el = mol.atoms[i].el, want = VALENCE[el];
    if (want === undefined || el === 'H') return 0;
    var missing = Math.round(want - bondsUsed(i));
    if (missing <= 0) return 0;
    addHydrogens(i, missing);
    return missing;
  }
  function deleteAtoms(list) {
    var gone = {};
    list.forEach(function (i) { gone[i] = true; });
    mol.atoms = mol.atoms.filter(function (a, i) { return !gone[i]; });
    bondCache = null;
  }
  // Put the template `f` in place of the side of `target` away from `root`: its first atom on the
  // line from the root to the target at the sum of the covalent radii, its port towards the root,
  // turned about that line to where it is farthest from the other atoms.
  function replace(root, target, f) {
    var removed = side(target, root);
    if (!removed) return label(target) + ' and ' + label(root) + ' are in one ring: choose a bond that is not';
    var u = unit(sub(pos(target), pos(root)));
    var rootIndex = root - removed.filter(function (i) { return i < root; }).length;
    deleteAtoms(removed);
    var first = mol.atoms.length, why = placeGroup(rootIndex, u, f);
    selection = [rootIndex, first];
    return why;
  }
  // ---- Panel ------------------------------------------------------------------------------------
  function say(text, warn) { status.textContent = text; status.className = warn ? 'warn' : 'note'; }
  // A change of the structure: remembered for undo; the comment says it was edited; surfaces,
  // charges and the dipole of the structure before are dropped when the atoms change.
  function act(fn) {
    stopPlay();
    remember();
    mol.comment = editedComment(mol.comment || '');
    var n = mol.atoms.length, els = elementsOf().join(' ');
    var notes = fn() || [];
    if (typeof notes === 'string') notes = notes ? [notes] : [];
    if (mol.atoms.length !== n || elementsOf().join(' ') !== els) {
      if (!mol.graphKept) mol.graph = null;
      if (charges && charges.values.length !== mol.atoms.length) charges = null;
      dipole = null;
    }
    delete mol.graphKept;
    surfaces = [];
    held = held.filter(function (i) { return i < mol.atoms.length; });
    bondCache = null; changed();
    if (notes.length) say(notes.join('; '), true);
  }
  function number(id) { var el = document.getElementById(id), v = el ? parseFloat(el.value) : NaN; return isFinite(v) ? v : null; }
  function changed() {
    bondCache = null;
    var n = selection.length, html = '<p class="chosen">' + (n ? (n > 4 ? n + ' atoms chosen: ' : 'Chosen: ') + selection.slice(0, 24).map(function (i, k) { return '<b>' + mark(k) + '</b> ' + esc(label(i)); }).join(', ') + (n > 24 ? ' … ' + (n - 24) + ' more' : '') : 'Click atoms to choose them, as many as you like: two give a distance, three an angle, four a dihedral (in the order of the clicks).') + '</p>';
    if (n === 1) {
      var i = selection[0], el = mol.atoms[i].el;
      html += '<h3>Atom ' + esc(label(i)) + '</h3><p class="note">' + neighbours(i).length + ' bond(s): ' + neighbours(i).map(label).join(', ') + (charges && charges.values[i] !== undefined ? '; charge ' + charges.values[i].toFixed(3) + ' e (' + esc(charges.method) + ')' : '') + '</p>';
      html += '<div class="row"><label>Element <input id="element" list="elements" value="' + el + '" size="4"></label><button type="button" data-do="element">Change</button></div>';
      html += '<div class="row"><button type="button" data-do="add-h">Add one H</button><button type="button" data-do="fill-h">Fill with H</button></div>';
    }
    if (n === 2) {
      var d = distance(selection[0], selection[1]);
      html += '<h3>Distance A-B: ' + d.toFixed(4) + ' Å</h3><div class="row"><input id="value" type="number" step="0.01" value="' + d.toFixed(4) + '"><input id="slider" type="range" min="0.5" max="' + Math.max(6, Math.ceil(d + 2)) + '" step="0.01" value="' + d.toFixed(3) + '"></div>';
      html += '<div class="row"><select id="mode"><option value="fragment-b">Move the fragment of B</option><option value="atom-b">Move B alone</option><option value="both-fragments">Move both fragments</option><option value="both-atoms">Move both atoms</option></select><button type="button" data-do="distance">Apply</button></div>';
      html += '<h3>Replace the side of B</h3><p class="note">B and every atom on its side of the bond A-B are replaced by a group of mmff-rs bonded to A.</p><div class="row"><input id="fragment" list="fragments-list" placeholder="methyl, phenyl, H, ..." size="18"><button type="button" data-do="replace">Replace</button></div>';
    }
    if (n === 3) {
      var t = angle(selection[0], selection[1], selection[2]);
      html += '<h3>Angle A-B-C: ' + t.toFixed(2) + '°</h3><div class="row"><input id="value" type="number" step="0.5" value="' + t.toFixed(2) + '"><input id="slider" type="range" min="0" max="180" step="0.5" value="' + t.toFixed(1) + '"></div>';
      html += '<div class="row"><select id="mode"><option value="fragment-c">Move the fragment of C</option><option value="atom-c">Move C alone</option><option value="fragment-a">Move the fragment of A</option><option value="atom-a">Move A alone</option><option value="both">Move both fragments</option></select><button type="button" data-do="angle">Apply</button></div>';
    }
    if (n === 4) {
      var q = dihedral(selection[0], selection[1], selection[2], selection[3]);
      html += '<h3>Dihedral A-B-C-D: ' + q.toFixed(2) + '°</h3><div class="row"><input id="value" type="number" step="1" value="' + q.toFixed(2) + '"><input id="slider" type="range" min="-180" max="180" step="1" value="' + q.toFixed(1) + '"></div>';
      html += '<div class="row"><select id="mode"><option value="fragment-d">Turn the side of C (with D)</option><option value="atom-d">Turn D alone</option><option value="fragment-a">Turn the side of B (with A)</option><option value="both">Turn both sides</option></select><button type="button" data-do="dihedral">Apply</button></div>';
    }
    if (n) html += moveSection();
    panel.innerHTML = html;
    var value = document.getElementById('value'), slider = document.getElementById('slider');
    if (value && slider) {
      slider.addEventListener('input', function () { value.value = slider.value; preview(); });
      value.addEventListener('keydown', function (e) { if (e.key === 'Enter') { var b = panel.querySelector('[data-do="' + (n === 2 ? 'distance' : n === 3 ? 'angle' : 'dihedral') + '"]'); if (b) b.click(); } });
    }
    document.getElementById('summary').textContent = mol.atoms.length + ' atom(s) · ' + formula() + (mol.cell ? ' · periodic cell' : '') + (held.length ? ' · ' + held.length + ' held' : '');
    draw();
  }
  // The geometry with the value of the slider, not yet applied.
  function preview() {
    var keep = snapshot(), v = number('value'), mode = document.getElementById('mode').value, s = selection;
    if (v === null) return;
    if (s.length === 2) setDistance(s[0], s[1], v, mode);
    if (s.length === 3) setAngle(s[0], s[1], s[2], v, mode);
    if (s.length === 4) setDihedral(s[0], s[1], s[2], s[3], v, mode);
    bondCache = null; draw();
    mol = JSON.parse(keep); bondCache = null;
  }
  function formula() {
    var count = {};
    mol.atoms.forEach(function (a) { count[a.el] = (count[a.el] || 0) + 1; });
    var keys = Object.keys(count).sort(function (x, y) { var o = function (e) { return e === 'C' ? 0 : e === 'H' ? 1 : 2; }; return o(x) - o(y) || (x < y ? -1 : 1); });
    return keys.map(function (k) { return k + (count[k] > 1 ? count[k] : ''); }).join('');
  }
  panel.addEventListener('click', function (e) {
    var b = e.target.closest && e.target.closest('[data-do]');
    if (!b) return;
    var s = selection.slice(), what = b.dataset.do, v = number('value'), mode = document.getElementById('mode');
    if (what === 'distance' && v !== null) { if (v <= 0) { say('A distance is positive.', true); return; } act(function () { mol.graphKept = true; return setDistance(s[0], s[1], v, mode.value); }); say('Distance set to ' + v + ' Å.'); }
    if (what === 'angle' && v !== null) { if (v < 0 || v > 180) { say('An angle lies between 0 and 180°.', true); return; } act(function () { mol.graphKept = true; return setAngle(s[0], s[1], s[2], v, mode.value); }); say('Angle set to ' + v + '°.'); }
    if (what === 'dihedral' && v !== null) { act(function () { mol.graphKept = true; return setDihedral(s[0], s[1], s[2], s[3], v, mode.value); }); say('Dihedral set to ' + v + '°.'); }
    if (what === 'element') {
      var el = document.getElementById('element').value.trim();
      el = el.charAt(0).toUpperCase() + el.slice(1).toLowerCase();
      if (ELEMENTS.indexOf(el) < 0) { say('No element ' + el + '.', true); return; }
      act(function () { mol.atoms[s[0]].el = el; }); say(label(s[0]) + ' is ' + el + ' now.');
    }
    if (what === 'choose-molecule') { selection = wholeMolecules(s); changed(); say(selection.length + ' atom(s) chosen: the whole molecule of each.'); }
    if (what === 'choose-side') {
      var part = side(s[1], s[0]);
      if (!part) { say(label(s[1]) + ' and ' + label(s[0]) + ' are in one ring: no side of its own.', true); return; }
      selection = part; changed(); say(selection.length + ' atom(s) chosen: the side of ' + label(s[1]) + '.');
    }
    if (what === 'choose-rest') { selection = mol.atoms.map(function (a, i) { return i; }).filter(function (i) { return s.indexOf(i) < 0; }); changed(); }
    if (what === 'move-selection' || what === 'turn-selection') {
      var way = b.dataset.way, turn = what === 'turn-selection', size = number(turn ? 'turn-step' : 'move-step');
      if (size === null || !(size > 0)) { say('The step must be positive.', true); return; }
      if (turn) turnStep = size; else moveStep = size;
      act(function () {
        mol.graphKept = true;
        if (turn) turnAtoms(s, R['xyz'.indexOf(way.charAt(0))], (way.charAt(1) === '+' ? 1 : -1) * size * Math.PI / 180, pivotOf(s));
        else { var axis = { left: [0, -1], right: [0, 1], up: [1, 1], down: [1, -1], near: [2, 1], far: [2, -1] }[way]; shiftAtoms(s, mul(R[axis[0]], axis[1] * size)); }
      });
      say(s.length + ' atom(s) ' + (turn ? 'turned by ' + size + '°.' : 'moved by ' + size + ' Å.'));
    }
    if (what === 'add-h') { act(function () { addHydrogens(s[0], 1); }); say('One hydrogen added to ' + label(s[0]) + '.'); }
    if (what === 'fill-h') {
      var added = 0;
      act(function () { added = fillHydrogens(s[0]); });
      say(added ? added + ' hydrogen(s) added to ' + label(s[0]) + '.' : VALENCE[mol.atoms[s[0]].el] === undefined ? 'No usual valence of ' + mol.atoms[s[0]].el + ' is known.' : label(s[0]) + ' has its usual valence (bond orders guessed from the lengths).');
    }
    if (what === 'replace') {
      var wanted = document.getElementById('fragment').value.trim().toLowerCase(), f = findFragment(wanted);
      if (!f) { say('No group "' + wanted + '"; the list has the ' + FRAGMENTS.length + ' groups of mmff-rs.', true); return; }
      var why = '';
      act(function () { why = replace(s[0], s[1], f); return why; });
      if (!why) say('The side of B is ' + f.name + ' now (' + f.atoms.length + ' atom(s)).');
    }
  });
  // ---- The chemistry layer: edits, SMILES, UFF ------------------------------------------------------
  panel.addEventListener('change', function (e) {
    if (e.target.id === 'drag-moves') dragMoves = e.target.checked;
    if (e.target.id === 'turn-about') turnAbout = e.target.value;
    if (e.target.id === 'move-step' && +e.target.value > 0) moveStep = +e.target.value;
    if (e.target.id === 'turn-step' && +e.target.value > 0) turnStep = +e.target.value;
  });
  function held1() { return held.slice(); }
  // An edit of mopt-chem on the chosen atoms (`operation` and its arguments); a promise of the
  // number of atoms after it.
  function chemEdit(operation, extra) {
    return loadChem().then(function () {
      var g = graphFor(), relax = !document.getElementById('chem-relax') || document.getElementById('chem-relax').checked;
      var req = { op: 'edit', molecule: g, coords: coordsOf(), operation: operation, options: { relax: relax, frozen: held1() } };
      Object.keys(extra || {}).forEach(function (k) { req[k] = extra[k]; });
      var r = chemCall(req), before = mol.atoms.length;
      act(function () {
        setStructure(r.molecule, r.coords);
        mol.graphKept = true;
        held = held.map(function (i) { return r.old_to_new[i]; }).filter(function (i) { return i !== null && i !== undefined; });
      });
      selection = (r.added || []).slice(); changed();
      say(operation + ': ' + before + ' → ' + mol.atoms.length + ' atoms' + (r.energy !== null && r.energy !== undefined ? '; UFF ' + r.energy.toFixed(3) + ' kcal/mol' + (r.converged ? '' : ' (not converged)') : '') + '.');
      return mol.atoms.length;
    }).catch(function (e) { say(operation + ': ' + e.message, true); throw e; });
  }
  function chemEditFromPanel(operation) {
    var s = selection.slice(), frag = (document.getElementById('chem-fragment').value || '').trim();
    var extra = {};
    if (operation === 'insert') {
      if (s.length !== 2) { say('Insert: choose the two atoms of a bond.', true); return null; }
      extra = { left: s[0], right: s[1], fragment: frag || 'methylene' };
    } else if (operation === 'ligand') {
      if (s.length < 1) { say('Ligand: choose the metal first, then a donor atom of each ligand to remove.', true); return null; }
      var addList = (document.getElementById('chem-add').value || '').split(',').map(function (x) { return x.trim(); }).filter(Boolean);
      extra = { center: s[0], remove: s.slice(1), add: addList, geometry: document.getElementById('chem-geometry').value, vacant_sites: parseInt(document.getElementById('chem-vacant').value, 10) || 0 };
    } else {
      if (!s.length) { say(operation + ': choose atoms first.', true); return null; }
      extra = { target: s };
      if (operation === 'delete') extra.caps = document.getElementById('chem-caps').checked;
      if (operation === 'excise') extra.order = document.getElementById('chem-order').value;
      if (operation === 'replace' || operation === 'resize') { if (!frag) { say(operation + ': give a fragment.', true); return null; } extra.fragment = frag; }
      if (operation === 'contract' && frag) extra.fragment = frag;
    }
    return chemEdit(operation, extra);
  }
  function relaxUff() {
    return loadChem().then(function () {
      var g = graphFor(), before = chemCall({ op: 'uff_energy', molecule: g, coords: coordsOf() }).energy;
      var r = chemCall({ op: 'relax', molecule: g, coords: coordsOf(), frozen: held1(), max_iterations: 2000 });
      act(function () { setStructure(g, r.coords); mol.graphKept = true; });
      var text = 'UFF: ' + before.toFixed(3) + ' → ' + r.energy.toFixed(3) + ' kcal/mol in ' + r.iterations + ' steps' + (r.converged ? '' : ' (not converged)') + (held.length ? ', ' + held.length + ' atom(s) held' : '') + '.';
      say(text); setText('chem-out', text);
      return { before: before, after: r.energy, iterations: r.iterations, converged: r.converged };
    }).catch(function (e) { say('UFF: ' + e.message, true); throw e; });
  }
  function uffEnergy() {
    return loadChem().then(function () {
      var g = graphFor(), r = chemCall({ op: 'uff_energy', molecule: g, coords: coordsOf() });
      var text = 'UFF energy ' + r.energy.toFixed(4) + ' kcal/mol (bonds ' + r.components.bond.toFixed(2) + ', angles ' + r.components.angle.toFixed(2) + ', torsions ' + r.components.torsion.toFixed(2) + ', inversions ' + r.components.inversion.toFixed(2) + ', van der Waals ' + r.components.vdw.toFixed(2) + ').';
      setText('chem-out', text); say(text);
      return r.energy;
    }).catch(function (e) { say('UFF: ' + e.message, true); throw e; });
  }
  function buildSmiles(text, seed) {
    return chem({ op: 'embed', smiles: text, seed: seed || 0 }).then(function (r) {
      stopPlay();
      if (mol.atoms.length) remember();
      frames = []; fillFrames(); wave = null; dipole = null; charges = null; surfaces = []; held = [];
      mol = { atoms: [], cell: null, comment: text + ' (built with moledit, UFF ' + r.energy.toFixed(3) + ' kcal/mol)', graph: null };
      setStructure(r.molecule, r.coords);
      name = text.replace(/[^A-Za-z0-9]+/g, '_').slice(0, 30) || 'smiles';
      selection = []; fit(); changed(); updateWave();
      say(text + ': ' + mol.atoms.length + ' atoms, UFF ' + r.energy.toFixed(3) + ' kcal/mol.');
      return { atoms: mol.atoms.length, energy: r.energy };
    }).catch(function (e) { say('SMILES: ' + e.message, true); throw e; });
  }
  function setText(id, text) { var el = document.getElementById(id); if (el) el.textContent = text; }
  // ---- Playback ---------------------------------------------------------------------------------------
  function stopPlay() {
    if (play.timer) { clearInterval(play.timer); play.timer = null; }
    if (play.mode) { var base = play.mode.base; base.forEach(function (p, i) { if (mol.atoms[i]) put(i, p); }); play.mode = null; bondCache = null; }
    var b = document.getElementById('play'); if (b) b.textContent = 'Play';
  }
  // One step of the playback of frames: forward, back at the ends when going back and forth.
  function stepFrame() {
    if (frames.length < 2) return frameIndex;
    var k = frameIndex + play.dir;
    if (k >= frames.length || k < 0) {
      if (play.bounce) { play.dir = -play.dir; k = frameIndex + play.dir; } else k = play.dir > 0 ? 0 : frames.length - 1;
    }
    playFrame(k);
    return k;
  }
  function startPlay() {
    stopPlay();
    if (frames.length < 2) { say('Playback needs two frames or more (a trajectory, a multi-frame Molden file) or a normal mode.', true); return false; }
    play.timer = setInterval(stepFrame, 1000 / play.fps);
    var b = document.getElementById('play'); if (b) b.textContent = 'Stop';
    return true;
  }
  // A normal mode `k` of the wavefunction frame: the atoms swing about the structure as loaded,
  // the atom that moves most by `amplitude` Angstrom.
  function startMode(k, amplitude) {
    var m = currentModes();
    if (!m || !m.displacements[k]) { say('No normal mode ' + (k + 1) + '.', true); return 0; }
    stopPlay();
    var d = m.displacements[k], n = mol.atoms.length;
    if (d.length !== 3 * n) { say('The mode has another number of atoms than the structure.', true); return 0; }
    var big = 0;
    for (var i = 0; i < n; i++) big = Math.max(big, Math.sqrt(d[3 * i] * d[3 * i] + d[3 * i + 1] * d[3 * i + 1] + d[3 * i + 2] * d[3 * i + 2]));
    var s = big > 0 ? amplitude / big : 0, base = coordsOf(), steps = 24, phase = 0;
    play.mode = { base: base, k: k };
    var frame = function () {
      phase = (phase + 1) % steps;
      var w = Math.sin(2 * Math.PI * phase / steps) * s;
      for (var i2 = 0; i2 < n; i2++) put(i2, [base[i2][0] + w * d[3 * i2], base[i2][1] + w * d[3 * i2 + 1], base[i2][2] + w * d[3 * i2 + 2]]);
      bondCache = null; draw();
    };
    play.timer = setInterval(frame, 1000 / Math.max(play.fps, 12));
    var b = document.getElementById('play'); if (b) b.textContent = 'Stop';
    say('Mode ' + (k + 1) + ': ' + fmtWavenumber(m.wavenumbers[k]) + ' cm⁻¹.');
    return steps;
  }
  function fmtWavenumber(w) { return w < 0 ? Math.abs(w).toFixed(1) + 'i' : w.toFixed(1); }
  // ---- Wavefunctions: orbitals, densities, modes, charges, the dipole -----------------------------------
  // Read a Molden or fchk text (and the spinors of mopt-rs); its frames become the frames of the
  // page unless `keep` and the atoms are those shown.
  function loadWavefunction(text, given, spinorsText, keep) {
    return chem({ op: 'wavefunction', text: text, spinors: spinorsText || null }).then(function (r) {
      var same = keep && r.frames.length && r.frames[0].elements.length === mol.atoms.length;
      wave = { name: given, text: text, spinorsText: spinorsText || null, frames: r.frames, spinors: r.spinors, frame: 0 };
      if (!same) {
        fileData = null; volume = null; highlight = [];
        stopPlay();
        frames = [];
        r.frames.forEach(function (f, k) {
          frames.push({ atoms: f.elements.map(function (el, i) { return { el: el, x: f.coords[i][0], y: f.coords[i][1], z: f.coords[i][2] }; }), cell: null, comment: (f.title || given).split('\n')[0] + (r.frames.length > 1 ? ' (frame ' + (k + 1) + ')' : ''), wf: k });
        });
        // Further geometries of one frame ([GEOMETRIES]) are frames for the playback.
        if (r.frames.length === 1) (r.frames[0].geometries || []).forEach(function (g, k) {
          frames.push({ atoms: r.frames[0].elements.map(function (el, i) { return { el: el, x: g[i][0], y: g[i][1], z: g[i][2] }; }), cell: null, comment: 'geometry ' + (k + 1), wf: 0 });
        });
        name = given; showFrame(0, true); fillFrames();
      }
      dipoleOfWave(); updateWave(); updateSpectra(); changed();
      var f0 = r.frames[wave.frame];
      say(given + ': ' + r.frames.length + ' frame(s), ' + f0.n_ao + ' basis functions, ' + (f0.alpha.length + (f0.beta ? f0.beta.length : 0)) + ' orbitals' + (f0.modes ? ', ' + f0.modes.wavenumbers.length + ' normal modes' : '') + (r.spinors ? ', ' + r.spinors.occupations.length + ' spinors' : '') + '.');
      return { frames: r.frames.length, n_ao: f0.n_ao, orbitals: f0.alpha.length + (f0.beta ? f0.beta.length : 0), modes: f0.modes ? f0.modes.wavenumbers.length : 0, spinors: r.spinors ? r.spinors.occupations.length : 0 };
    }).catch(function (e) { say('Not read: ' + e.message, true); throw e; });
  }
  // The charges and dipole of the current wavefunction frame (the file's, else computed).
  function dipoleOfWave() {
    var f = wave && wave.frames[wave.frame];
    if (!f) return;
    var p = f.properties && !f.properties.error ? f.properties : null;
    // Charges the command computed stay while their atoms are shown.
    var fromCommand = charges && charges.command && charges.values.length === f.elements.length;
    if (fromCommand) { /* kept */ } else if (f.file_charges) charges = { method: f.file_charges.name, values: f.file_charges.values };
    else if (p) charges = { method: 'Mulliken (from the orbitals)', values: p.mulliken };
    if (f.file_dipole_debye) dipole = { debye: f.file_dipole_debye, method: 'the file' };
    else if (p) dipole = { debye: p.dipole_debye, method: 'the orbitals' };
  }
  function orbitalList() {
    var f = wave && wave.frames[wave.frame], out = [];
    if (!f) return out;
    var sets = [['alpha', f.alpha]];
    if (f.beta) sets.push(['beta', f.beta]);
    sets.forEach(function (s) {
      var homo = -1;
      s[1].forEach(function (o, k) { if (o.occupation > 1e-6) homo = k; });
      s[1].forEach(function (o, k) {
        var tag = k === homo ? ' HOMO' : k === homo + 1 ? ' LUMO' : '';
        out.push({ spin: s[0], index: k, text: (f.beta ? s[0] + ' ' : '') + (k + 1) + ' · ' + (o.energy * 27.211386).toFixed(3) + ' eV · occ ' + o.occupation.toFixed(2) + (o.symmetry ? ' · ' + o.symmetry : '') + tag, homo: k === homo });
      });
    });
    return out;
  }
  function updateWave() {
    var info = document.getElementById('wf-info'), list = document.getElementById('orbitals'), modes = document.getElementById('modes'), parts = document.getElementById('spinor-part');
    if (!info) return;
    var f = wave && wave.frames[wave.frame], fm = currentModes();
    if (!f) {
      info.textContent = fileData ? fileData.name + ' (' + fileData.program + ')' + orbitalEnergiesText() : 'Drop or choose a Molden, fchk, wfn or wfx file (and the spinors <stem>_spinors.json of a generalized reference) in “Structure”.';
      list.innerHTML = ''; parts.hidden = true;
      modes.innerHTML = fm ? fm.wavenumbers.map(function (w, k) { return '<option value="' + k + '">' + (k + 1) + ' · ' + fmtWavenumber(w) + ' cm⁻¹</option>'; }).join('') : '';
    } else {
      info.textContent = wave.name + (wave.frames.length > 1 ? ', frame ' + (wave.frame + 1) + ' of ' + wave.frames.length : '') + ': ' + f.n_ao + ' basis functions (every atom its own shells).' + (f.properties && f.properties.error ? ' Properties: ' + f.properties.error : '');
      var orbs = orbitalList();
      list.innerHTML = orbs.map(function (o, k) { return '<option value="' + k + '"' + (o.homo ? ' selected' : '') + '>' + esc(o.text) + '</option>'; }).join('');
      if (wave.spinors) list.innerHTML += wave.spinors.occupations.map(function (occ, k) { return '<option value="s' + k + '">spinor ' + (k + 1) + ' · ' + (wave.spinors.energies[k] * 27.211386).toFixed(3) + ' eV · occ ' + occ.toFixed(2) + '</option>'; }).join('');
      parts.hidden = !wave.spinors;
      modes.innerHTML = f.modes ? f.modes.wavenumbers.map(function (w, k) { return '<option value="' + k + '">' + (k + 1) + ' · ' + fmtWavenumber(w) + ' cm⁻¹</option>'; }).join('') : '';
    }
    var c = document.getElementById('charges-info');
    if (c) c.textContent = charges ? 'Charges: ' + charges.method + ' (sum ' + charges.values.reduce(function (a, b) { return a + b; }, 0).toFixed(3) + ' e).' + (dipole ? ' Dipole ' + norm(dipole.debye).toFixed(3) + ' D (' + dipole.method + ').' : '') : (dipole ? 'Dipole ' + norm(dipole.debye).toFixed(3) + ' D.' : 'No charges.');
    drawHeatmap();
  }
  // The modes of the structure shown: of the wavefunction frame, or of the output when its
  // structure is the one shown.
  function currentModes() {
    if (wave) { var f = wave.frames[wave.frame]; return f && f.modes ? f.modes : null; }
    var v = fileData && fileData.vibrations;
    return v && (v.frame === frameIndex || frames.length <= 1) && v.displacements.length && v.displacements[0].length === 3 * mol.atoms.length ? v : null;
  }
  function currentShieldings() {
    var s = fileData && fileData.shieldings;
    return s && (s.frame === frameIndex || frames.length <= 1) && s.isotropic.length === mol.atoms.length ? s : null;
  }
  function orbitalEnergiesText() {
    var o = fileData && fileData.orbitals;
    if (!o) return '';
    var gap = function (list) {
      var homo = null, lumo = null;
      list.forEach(function (p) { if (p[1]) homo = homo === null ? p[0] : Math.max(homo, p[0]); else lumo = lumo === null ? p[0] : Math.min(lumo, p[0]); });
      return homo === null || lumo === null ? '' : 'HOMO ' + (homo * 27.211386).toFixed(3) + ' eV, LUMO ' + (lumo * 27.211386).toFixed(3) + ' eV';
    };
    return ': orbital energies of the file, ' + (o.beta ? 'alpha ' + gap(o.alpha) + '; beta ' + gap(o.beta) : gap(o.alpha)) + ' (no coefficients: no isosurfaces).';
  }
  // ---- Spectra: IR and Raman from the modes of a file, NMR from its shieldings ------------------
  function spectrumKind() { return document.getElementById('spectrum-kind').value; }
  function updateSpectra() {
    var kind = spectrumKind(), m = currentModes(), s = currentShieldings(), info = document.getElementById('spectrum-info');
    document.getElementById('nmr-row').hidden = kind !== 'nmr';
    var pick = document.getElementById('nmr-element'), have = {};
    if (s) mol.atoms.forEach(function (a, i) { if (s.isotropic[i] !== null && s.isotropic[i] !== undefined) have[a.el] = true; });
    var els = Object.keys(have).sort(function (x, y) { return x === 'H' ? -1 : y === 'H' ? 1 : x < y ? -1 : 1; });
    var was = pick.value;
    pick.innerHTML = els.map(function (el) { return '<option value="' + el + '">' + el + '</option>'; }).join('');
    if (els.indexOf(was) >= 0) pick.value = was;
    if (info) info.textContent = (m ? m.wavenumbers.length + ' modes' + (m.ir ? ', IR intensities' : '') + (m.raman ? ', Raman activities' : '') : 'no modes') + (s ? '; NMR shieldings of ' + els.join(', ') : '; no shieldings') + '. From the numbers of the file; mopt-rs computes no Raman activities or shieldings.';
  }
  function drawSpectrum() {
    var kind = spectrumKind(), shape = document.getElementById('spectrum-shape').value, width = number('spectrum-width');
    var req;
    if (kind === 'nmr') {
      var s = currentShieldings(), ref = number('nmr-reference');
      if (!s) { say('No NMR shieldings for the structure shown.', true); return Promise.reject(new Error('no shieldings')); }
      if (ref === null) { say('Type the shielding of the reference (ppm) or choose the output of the reference compound.', true); return Promise.reject(new Error('no reference')); }
      req = { op: 'nmr_spectrum', elements: elementsOf(), coords: coordsOf(), charge: chemCharge(), shieldings: s.isotropic, element: document.getElementById('nmr-element').value, reference: ref, shape: shape, width: width || 0.02 };
    } else {
      var m = currentModes();
      if (!m) { say('No normal modes for the structure shown.', true); return Promise.reject(new Error('no modes')); }
      req = { op: 'spectrum', kind: kind, wavenumbers: m.wavenumbers, ir: m.ir || null, raman: m.raman || null, scale: number('spectrum-scale') || 1, shape: shape, width: width || 10 };
    }
    return chem(req).then(function (r) {
      spectrumData = { kind: kind, result: r }; highlight = [];
      renderSpectrum(); draw();
      say(r.title + ': ' + r.sticks.length + ' peak(s)' + (r.note ? '; ' + r.note : '') + '. Click a peak.');
      return { kind: kind, sticks: r.sticks.length, points: r.x.length };
    }).catch(function (e) { say('Spectrum: ' + e.message, true); throw e; });
  }
  function renderSpectrum() {
    var c = document.getElementById('spectrum'), r = spectrumData && spectrumData.result;
    if (!c || !r) return;
    c.hidden = false;
    var dpr = window.devicePixelRatio || 1, w = c.clientWidth || 360, h = 220;
    c.width = Math.round(w * dpr); c.height = Math.round(h * dpr);
    var g = c.getContext('2d'); g.setTransform(dpr, 0, 0, dpr, 0, 0);
    g.fillStyle = '#fff'; g.fillRect(0, 0, w, h);
    var left = 34, right = 10, top = 14, bottom = 30, lo = r.x[0], hi = r.x[r.x.length - 1];
    var px = function (x) { var f = (x - lo) / ((hi - lo) || 1); if (r.reversed) f = 1 - f; return left + f * (w - left - right); };
    var ymax = Math.max.apply(null, r.y.concat([1e-300])), smax = Math.max.apply(null, r.sticks.map(function (s) { return Math.abs(s.intensity); }).concat([1e-300]));
    var py = function (v) { return h - bottom - v / ymax * (h - top - bottom) * 0.95; };
    g.strokeStyle = '#000'; g.lineWidth = 1; g.beginPath(); g.moveTo(left, h - bottom); g.lineTo(w - right, h - bottom); g.stroke();
    g.fillStyle = '#000'; g.font = '11px system-ui, sans-serif'; g.textAlign = 'center';
    for (var k = 0; k <= 4; k++) { var x = lo + (hi - lo) * k / 4; g.fillText(Math.abs(hi - lo) > 20 ? x.toFixed(0) : x.toFixed(2), px(x), h - bottom + 14); }
    g.fillText(r.x_label, (left + w - right) / 2, h - 3);
    spectrumHits = [];
    r.sticks.forEach(function (s, k) {
      var x = px(s.position), y = h - bottom - Math.abs(s.intensity) / smax * (h - top - bottom) * 0.95;
      g.strokeStyle = '#d0662b'; g.lineWidth = 1.5; g.beginPath(); g.moveTo(x, h - bottom); g.lineTo(x, y); g.stroke();
      spectrumHits.push({ x: x, k: k });
    });
    g.strokeStyle = '#2f6fd6'; g.lineWidth = 1.5; g.beginPath();
    r.x.forEach(function (x, k) { if (k === 0) g.moveTo(px(x), py(r.y[k])); else g.lineTo(px(x), py(r.y[k])); });
    g.stroke();
    g.textAlign = 'left'; g.fillText(r.title, left, 11);
  }
  // A click on a peak: its mode animates (IR, Raman) or its atoms are lit (NMR).
  function pickPeak(xPixel) {
    var r = spectrumData && spectrumData.result, best = null;
    if (!r) return null;
    spectrumHits.forEach(function (p) { var d = Math.abs(p.x - xPixel); if (d <= 8 && (!best || d < best.d)) best = { d: d, k: p.k }; });
    if (!best) return null;
    var s = r.sticks[best.k];
    if (s.mode !== null && s.mode !== undefined) {
      highlight = [];
      startMode(s.mode, number('mode-amplitude') || 0.3);
      var sel = document.getElementById('modes'); if (sel) sel.value = String(s.mode);
      return { mode: s.mode, position: s.position };
    }
    highlight = s.atoms.slice(); draw();
    say('Peak at ' + s.position.toFixed(3) + ' ppm: ' + s.atoms.map(function (a) { return label(a); }).join(', ') + '.');
    return { atoms: s.atoms.slice(), position: s.position };
  }
  function download(text, filename, type) {
    var blob = new Blob([text], { type: type }), url = URL.createObjectURL(blob), a = document.createElement('a');
    a.href = url; a.download = filename; document.body.appendChild(a); a.click(); a.remove();
    setTimeout(function () { URL.revokeObjectURL(url); }, 2000);
  }
  // The shielding of the reference: the mean over the atoms of the element of the NMR spectrum in
  // the output of the reference compound (e.g. tetramethylsilane at the same level).
  function referenceFrom(text, given) {
    var el = document.getElementById('nmr-element').value;
    return chem({ op: 'read_file', name: given, text: text }).then(function (r) {
      var s = r.shieldings, f = s && r.frames[s.frame];
      if (!f) throw new Error(given + ' has no NMR shieldings');
      var sum = 0, n = 0;
      f.elements.forEach(function (e2, i) { if (e2 === el && s.isotropic[i] !== null) { sum += s.isotropic[i]; n++; } });
      if (!n) throw new Error(given + ' has no shielding of ' + el);
      var v = sum / n;
      document.getElementById('nmr-reference').value = v.toFixed(4);
      say('Reference shielding of ' + el + ': ' + v.toFixed(4) + ' ppm (mean of ' + n + ' atom(s) of ' + given + ').');
      return v;
    }).catch(function (e) { say('Reference: ' + e.message, true); throw e; });
  }
  // An orbital, a part of a spinor or the density of the current frame as isosurfaces.
  function showOrbital(field, iso, spacing) {
    if (!wave) return Promise.reject(new Error('no wavefunction'));
    var req = { op: 'orbital_surface', text: wave.text, frame: wave.frame, spinors: wave.spinorsText, field: field, spacing: spacing || 0.25, iso: iso };
    say('Computing the grid…');
    return chem(req).then(function (r) {
      surfaces = [];
      var pos = decodeF32(r.positive), neg = decodeF32(r.negative || '');
      if (pos.length) surfaces.push({ tris: pos, colour: '#2f6fd6', alpha: 0.7 });
      if (neg.length) surfaces.push({ tris: neg, colour: '#e0662b', alpha: 0.7 });
      draw();
      var n = pos.length / 9 + neg.length / 9;
      say('Isosurface ±' + r.iso + ' a.u. (largest |value| ' + r.largest.toExponential(2) + '): ' + n + ' triangles on a grid of ' + r.grid.dims.join('×') + '.');
      return { triangles: n, positive: pos.length / 9, negative: neg.length / 9, grid: r.grid.dims };
    }).catch(function (e) { say('Isosurface: ' + e.message, true); throw e; });
  }
  function showSelectedOrbital() {
    var v = document.getElementById('orbitals').value, iso = number('orbital-iso') || 0.05, spacing = number('orbital-spacing') || 0.25;
    if (v === '' || v === null) return null;
    if (v.charAt(0) === 's') return showOrbital({ kind: 'spinor', index: +v.slice(1), part: document.getElementById('spinor-part').value }, iso, spacing);
    var o = orbitalList()[+v];
    return showOrbital({ kind: 'orbital', spin: o.spin, index: o.index }, iso, spacing);
  }
  // The norms of the blocks of the density matrix between atoms, as a heat map.
  function drawHeatmap() {
    var c = document.getElementById('heatmap'), f = wave && wave.frames[wave.frame], p = f && f.properties;
    if (!c) return;
    var m = p && p.density_blocks, n = m ? m.length : 0;
    c.hidden = !n;
    if (!n) return;
    var size = Math.min(300, Math.max(120, 12 * n)), cell = size / n, g = c.getContext('2d'), big = 0;
    c.width = size; c.height = size;
    m.forEach(function (row) { row.forEach(function (v) { big = Math.max(big, v); }); });
    for (var i = 0; i < n; i++) for (var j = 0; j < n; j++) {
      var t = big > 0 ? Math.sqrt(m[i][j] / big) : 0;
      g.fillStyle = 'rgb(' + Math.round(255 * (1 - 0.2 * t)) + ',' + Math.round(255 * (1 - 0.8 * t)) + ',' + Math.round(255 * (1 - t)) + ')';
      g.fillRect(j * cell, i * cell, Math.ceil(cell), Math.ceil(cell));
    }
  }
  // A Walsh diagram: the orbital energies of every frame (a scan written as frames of a Molden
  // file), the orbitals followed from frame to frame by their overlaps; occupied ones solid.
  function walshDiagram(spin) {
    if (!wave || wave.frames.length < 2) return Promise.reject(new Error('a Walsh diagram needs a file of two frames or more'));
    return chem({ op: 'walsh', text: wave.text, spin: spin || 'alpha' }).then(function (r) {
      var c = document.getElementById('walsh'), g = c.getContext('2d'), n = r.energies.length;
      c.hidden = false; c.width = 360; c.height = 260;
      var lo = Infinity, hi = -Infinity;
      r.energies.forEach(function (row) { row.forEach(function (e) { lo = Math.min(lo, e); hi = Math.max(hi, e); }); });
      // The window around the frontier orbitals of the first frame (+-0.6 Hartree).
      var occ0 = r.occupations[0], homo = -1;
      occ0.forEach(function (o, k) { if (o > 1e-6) homo = k; });
      if (homo >= 0) { var e0 = r.energies[0][homo]; lo = Math.max(lo, e0 - 0.6); hi = Math.min(hi, e0 + 0.6); }
      var x = function (k) { return 40 + 300 * k / (n - 1); }, y = function (e) { return 240 - 220 * (e - lo) / ((hi - lo) || 1); };
      g.fillStyle = css('--viewer-bg', '#fff'); g.fillRect(0, 0, c.width, c.height);
      g.strokeStyle = css('--line', '#ccc'); g.strokeRect(40, 20, 300, 220);
      r.tracks.forEach(function (t, k) {
        var occupied = (r.occupations[0][k] || 0) > 1e-6;
        g.strokeStyle = occupied ? css('--accent', '#0a7cff') : css('--muted', '#888'); g.lineWidth = 1.5; g.setLineDash(occupied ? [] : [4, 3]);
        g.beginPath();
        var started = false;
        t.forEach(function (m, f) {
          if (m === null) { started = false; return; }
          var e = r.energies[f][m];
          if (e < lo || e > hi) { started = false; return; }
          if (started) g.lineTo(x(f), y(e)); else { g.moveTo(x(f), y(e)); started = true; }
        });
        g.stroke();
      });
      g.setLineDash([]); g.fillStyle = css('--viewer-ink', '#111'); g.font = '11px system-ui, sans-serif'; g.textAlign = 'right';
      [lo, (lo + hi) / 2, hi].forEach(function (e) { g.fillText((e * 27.211386).toFixed(1), 36, y(e) + 4); });
      g.textAlign = 'center'; g.fillText('frame (eV on the left)', 190, 256);
      say('Walsh diagram of ' + n + ' frames; smallest overlap of a matched pair ' + Math.min.apply(null, r.smallest_overlap).toFixed(3) + '.');
      return { frames: n, tracks: r.tracks.length, smallest_overlap: Math.min.apply(null, r.smallest_overlap) };
    }).catch(function (e) { say('Walsh diagram: ' + e.message, true); throw e; });
  }
  // ---- Descriptors ----------------------------------------------------------------------------------------
  function descriptors() {
    return chem({ op: 'geometry_descriptors', elements: elementsOf(), coords: coordsOf(), charge: chemCharge() }).then(function (r) {
      var rows = [['Formula', r.formula || formula()], ['Crippen logP', r.logp !== undefined ? r.logp.toFixed(3) : '–'], ['Molecular weight', r.molecular_weight !== undefined ? r.molecular_weight.toFixed(3) + ' g/mol' : '–'],
        ['H-bond donors / acceptors', r.hbond_donors !== undefined ? r.hbond_donors + ' / ' + r.hbond_acceptors : '–'], ['Rotatable bonds', r.rotatable_bonds !== undefined ? r.rotatable_bonds : '–'],
        ['Radius of gyration', r.radius_of_gyration.toFixed(3) + ' Å'], ['Principal moments', r.principal_moments.map(function (v) { return v.toFixed(2); }).join(', ') + ' amu Å²'],
        ['Asphericity b', r.asphericity.toFixed(3) + ' Å²'], ['Shape anisotropy κ²', r.anisotropy.toFixed(4)], ['Van der Waals volume', r.volume.toFixed(2) + ' Å³'], ['Solvent-accessible area (1.4 Å)', r.sasa.toFixed(2) + ' Å²']];
      (r.rings || []).forEach(function (ring, k) {
        rows.push(['Ring ' + (k + 1) + ' (' + ring.atoms.map(function (a) { return label(a); }).join('-') + ')', 'planarity ' + (ring.planarity === null ? '–' : ring.planarity.toFixed(4) + ' Å') + (ring.homa === null ? '' : ', HOMA ' + ring.homa.toFixed(3)) + ', Q ' + (ring.cp_amplitude === null ? '–' : ring.cp_amplitude.toFixed(3) + ' Å') + (ring.cp_theta !== null && ring.cp_theta !== undefined ? ', θ ' + ring.cp_theta.toFixed(1) + '°' : '')]);
      });
      var f = wave && wave.frames[wave.frame];
      var mayer = f && f.properties && f.properties.mayer;
      if (mayer && mayer.length && f.elements.length === mol.atoms.length) rows.push(['Mayer bond orders', mayer.slice(0, 40).map(function (b) { return label(b[0]) + '-' + label(b[1]) + ' ' + b[2].toFixed(2); }).join(', ')]);
      else if (r.bonds) rows.push(['Bond orders (perceived)', r.bonds.filter(function (b) { return b.order !== 1; }).slice(0, 40).map(function (b) { return label(b.a) + '-' + label(b.b) + ' ' + b.order; }).join(', ') || 'all single']);
      if (r.graph_error) rows.push(['Graph', r.graph_error]);
      if (charges) rows.push(['Charges', charges.method]);
      document.getElementById('desc-out').innerHTML = '<table class="desc">' + rows.map(function (x) { return '<tr><th>' + esc(x[0]) + '</th><td>' + esc(x[1]) + '</td></tr>'; }).join('') + '</table>';
      return r;
    }).catch(function (e) { say('Descriptors: ' + e.message, true); throw e; });
  }
  // ---- Interaction regions (IGM, IGMH) -----------------------------------------------------------------
  function igmSurface(which, iso) {
    if (!igmData) return Promise.reject(new Error('no IGM grid'));
    var values = which === 'intra' ? igmData.dg_intra : igmData.dg_inter;
    return chem({ op: 'isosurface', grid: igmData.grid, values: values, colours: igmData.sign_l2_rho, iso: iso }).then(function (r) {
      surfaces = [{ tris: decodeF32(r.positive), cols: decodeF32(r.positive_colours), alpha: 0.75 }];
      draw();
      say(igmData.kind + ' δg' + (which === 'intra' ? 'intra' : 'inter') + ' = ' + iso + ' a.u.: ' + r.triangles + ' triangles, coloured by sign(λ2)ρ (blue attraction, green weak, red repulsion).');
      return r.triangles;
    }).catch(function (e) { say('IGM: ' + e.message, true); throw e; });
  }
  // "1-3; 4-6" (atoms from 1) as lists of atoms from 0.
  function parseFragments(text) {
    return String(text || '').split(/[;|]/).map(function (part) {
      var out = [];
      part.split(/[,\s]+/).filter(Boolean).forEach(function (tok) {
        var m = /^(\d+)(?:-(\d+))?$/.exec(tok);
        if (!m) throw new Error('"' + tok + '" is not an atom or a range of atoms');
        for (var k = +m[1]; k <= +(m[2] || m[1]); k++) out.push(k - 1);
      });
      return out;
    }).filter(function (l) { return l.length; });
  }
  // A new grid here: IGMH with the wavefunction of the page when its atoms are those shown, else
  // IGM of the atoms (no wavefunction needed).
  // A new grid: the fragments of the lists (mode "lists:", or lists typed with no mode chosen),
  // else those of the mode (auto: the molecules, or the rigid groups of one molecule).
  function igmRecompute(fragmentsText, kind, mode) {
    var lists = [], modeSel = document.getElementById('igm-mode');
    mode = mode || (modeSel && modeSel.value) || 'auto';
    if (mode === 'custom') {
      try { lists = parseFragments(fragmentsText); } catch (e) { say('Fragments: ' + e.message, true); return Promise.reject(e); }
      if (!lists.length) { say('Give the fragments as lists, e.g. 1-3; 4-6.', true); return Promise.reject(new Error('no lists')); }
    }
    var atomsSel = document.getElementById('igm-atoms'), cutoffEl = document.getElementById('igm-cutoff');
    var cutoffText = ((cutoffEl && cutoffEl.value) || 'auto').trim(), cutoff = isFinite(parseFloat(cutoffText)) ? parseFloat(cutoffText) : cutoffText;
    var f = wave && wave.frames[wave.frame], req = { op: 'igm', fragments: lists, fragment_mode: mode === 'custom' ? 'auto' : mode, density_cutoff: cutoff, charge: chemCharge(), spacing: number('igm-spacing') || 0.2, margin: 2.5, free_atoms: (atomsSel && atomsSel.value) || 'hf' };
    var useWave = kind !== 'IGM' && f && f.elements.length === mol.atoms.length;
    if (kind === 'IGMH' && !useWave) { say('IGMH needs the wavefunction of these atoms (a Molden or fchk file).', true); return Promise.reject(new Error('no wavefunction')); }
    if (useWave) { req.text = wave.text; req.frame = wave.frame; req.spinors = wave.spinorsText; } else { req.elements = elementsOf(); req.coords = coordsOf(); }
    say('Computing the ' + (useWave ? 'IGMH' : 'IGM') + ' grid in the page…');
    return chem(req).then(function (r) { igmData = r; updateIgm(); return r; }).catch(function (e) { say('IGM: ' + e.message, true); throw e; });
  }
  function updateIgm() {
    var info = document.getElementById('igm-info');
    if (!info) return;
    if (!igmData) { info.textContent = 'No grid: give --igm to the command, or compute one here.'; return; }
    var frags = {}, d = igmData.grid.dims;
    igmData.fragments.forEach(function (f, i) { (frags[f] = frags[f] || []).push(i + 1); });
    var slater = igmData.free_atoms === 'slater';
    var atomsSel = document.getElementById('igm-atoms');
    if (atomsSel) atomsSel.value = slater ? 'slater' : 'hf';
    var how = igmData.fragment_mode ? ' (' + igmData.fragment_mode + ')' : '';
    var atomName = function (i) { return mol.atoms[i] ? label(i) : String(i + 1); };
    var cut = igmData.cut_bonds && igmData.cut_bonds.length ? ', covalent bonds cut ' + igmData.cut_bonds.map(function (b) { return atomName(b[0]) + '-' + atomName(b[1]); }).join(' ') : '';
    var hide = igmData.density_cutoff ? ', bonding regions with ρ above ' + igmData.density_cutoff + ' a.u. hidden (' + igmData.hidden_points + ' points; λ2 > 0 never hidden) and the atom pairs of the cut bonds left out of δginter' : '';
    info.textContent = igmData.kind + ' grid ' + d.join('×') + ' (spacing ' + igmData.grid.spacing.toFixed(3) + ' Å; free atoms ' + (slater ? "of Slater's rules" : "fitted Hartree-Fock, Slater's rules beyond Xe") + '), fragments' + how + ' ' + Object.keys(frags).map(function (k) { return '[' + compact(frags[k]) + ']'; }).join(' ') + cut + hide + ', largest δginter ' + igmData.largest_dg_inter.toExponential(2) + ' a.u. Other fragments need a new grid (computed here); δgintra shows the contacts within each fragment.';
    var input = document.getElementById('igm-fragments');
    if (input && !input.value) input.value = Object.keys(frags).map(function (k) { return compact(frags[k]); }).join('; ');
  }
  function compact(list) {
    var out = [], k = 0;
    while (k < list.length) { var j = k; while (j + 1 < list.length && list[j + 1] === list[j] + 1) j++; out.push(j > k ? list[k] + '-' + list[j] : String(list[k])); k = j + 1; }
    return out.join(',');
  }
  // ---- The bar ----------------------------------------------------------------------------------
  function on(id, fn) { var el = document.getElementById(id); if (el) el.addEventListener('click', fn); }
  function quiet(p) { if (p && p.catch) p.catch(function () { }); }
  on('undo', function () { back(undo, redo); });
  on('redo', function () { back(redo, undo); });
  on('delete', function () { if (!selection.length) return; var gone = selection.slice(); act(function () { deleteAtoms(gone); selection = []; held = held.filter(function (i) { return gone.indexOf(i) < 0; }).map(function (i) { return i - gone.filter(function (g) { return g < i; }).length; }); }); say(gone.length + ' atom(s) deleted.'); });
  on('deselect', function () { selection = []; changed(); });
  on('fit', function () { fit(); draw(); });
  on('fill-all', function () {
    act(function () {
      var n = mol.atoms.length, atoms = 0, total = 0;
      for (var i = 0; i < n; i++) { var k = fillHydrogens(i); if (k) { atoms++; total += k; } }
      say(atoms ? total + ' hydrogen(s) added to ' + atoms + ' atom(s) (usual valences of C, N, O, ..., bond orders guessed from the lengths; metals are left).' : 'No atom lacks hydrogens by the usual valences.');
    });
  });
  on('save', function () {
    var blob = new Blob([xyzText()], { type: 'text/plain' }), url = URL.createObjectURL(blob), a = document.createElement('a');
    a.href = url; a.download = name.replace(/\.[^.]*$/, '') + '_edited.xyz'; document.body.appendChild(a); a.click(); a.remove();
    setTimeout(function () { URL.revokeObjectURL(url); }, 2000);
  });
  on('copy', function () { var t = xyzText(); if (navigator.clipboard) navigator.clipboard.writeText(t).then(function () { say('The structure is on the clipboard (XYZ).'); }, function () { say('The clipboard is not available here.', true); }); });
  on('load', function () { quiet(loadAny(document.getElementById('text').value, null)); });
  on('smiles-build', function () { quiet(buildSmiles(document.getElementById('smiles').value.trim(), parseInt(document.getElementById('smiles-seed').value, 10) || 0)); });
  on('uff-relax', function () { quiet(relaxUff()); });
  on('uff-energy', function () { quiet(uffEnergy()); });
  on('hold', function () { selection.forEach(function (i) { if (held.indexOf(i) < 0) held.push(i); }); changed(); say(held.length + ' atom(s) held in UFF clean-ups.'); });
  on('release', function () { held = []; changed(); say('No atom is held.'); });
  on('play', function () { if (play.timer) stopPlay(); else startPlay(); });
  on('prev', function () { stopPlay(); if (frames.length) playFrame((frameIndex - 1 + frames.length) % frames.length); });
  on('next', function () { stopPlay(); if (frames.length) playFrame((frameIndex + 1) % frames.length); });
  on('orbital-show', function () { quiet(showSelectedOrbital()); });
  on('density-show', function () { quiet(showOrbital({ kind: 'density' }, number('orbital-iso') || 0.02, number('orbital-spacing') || 0.25)); });
  on('ovoid-show', function () {
    try { var n = showOvoids(document.getElementById('ovoid-text').value); say(n + ' ellipsoid(s) drawn.'); } catch (e) { say('Ellipsoids: ' + e.message + '.', true); }
  });
  on('ovoid-clear', function () { ovoid = null; ovoidTable(); draw(); });
  on('ovoid-add', function () {
    if (selection.length !== 2) { say('Choose two atoms: A the root, B the axis atom.', true); return; }
    var box = document.getElementById('ovoid-text');
    box.value = (box.value.trim() ? box.value.trim() + '\n' : '-aerp ') + '1.0 1.8,1.8,1.8,1.8,2.0,2.0 2.5 ' + (selection[0] + 1) + ',' + (selection[1] + 1) + ' 0';
    document.getElementById('ovoid-show').click();
  });
  (function () {
    var pick = document.getElementById('ovoid-surface'), alpha = document.getElementById('ovoid-alpha');
    if (!pick || !alpha) return;
    ['H', 'C', 'N', 'O', 'F', 'P', 'S', 'Cl', 'Br', 'I'].forEach(function (el) { pick.insertAdjacentHTML('beforeend', '<option value="' + el + '">where ' + el + ' is at the minimum (r = 1)</option>'); });
    pick.addEventListener('change', function () { if (ovoid) { ovoid.surface = pick.value; draw(); } });
    alpha.addEventListener('input', function () { if (ovoid) { ovoid.alpha = +alpha.value; draw(); } });
  })();
  on('surface-clear', function () { surfaces = []; draw(); });
  on('walsh-show', function () { quiet(walshDiagram('alpha')); });
  on('mode-play', function () { var k = +document.getElementById('modes').value; startMode(isFinite(k) ? k : 0, number('mode-amplitude') || 0.3); });
  on('desc-run', function () { quiet(descriptors()); });
  on('grid-show', function () { quiet(showVolume(+document.getElementById('grid-set').value || 0, number('grid-iso') || 0.05, document.getElementById('grid-signed').checked)); });
  on('grid-clear', function () { surfaces = []; draw(); });
  on('spectrum-draw', function () { quiet(drawSpectrum()); });
  on('spectrum-csv', function () { if (spectrumData) download(spectrumData.result.csv, (name || 'spectrum').replace(/\.[^.]*$/, '') + '_' + spectrumData.kind + '.csv', 'text/csv'); else say('Draw a spectrum first.', true); });
  on('spectrum-svg', function () { if (spectrumData) download(spectrumData.result.svg, (name || 'spectrum').replace(/\.[^.]*$/, '') + '_' + spectrumData.kind + '.svg', 'image/svg+xml'); else say('Draw a spectrum first.', true); });
  document.getElementById('spectrum-kind').addEventListener('change', function () { var k = spectrumKind(); document.getElementById('spectrum-width').value = k === 'nmr' ? (document.getElementById('nmr-element').value === 'H' ? 0.02 : 0.5) : 10; updateSpectra(); });
  document.getElementById('nmr-reference-file').addEventListener('change', function (e) { var f = e.target.files[0]; if (f) f.text().then(function (t) { quiet(referenceFrom(t, f.name)); }); });
  document.getElementById('spectrum').addEventListener('click', function (e) { var b = e.target.getBoundingClientRect(); pickPeak(e.clientX - b.left); });
  on('igm-show', function () { quiet(igmSurface(document.getElementById('igm-which').value, number('igm-iso') || 0.01)); });
  on('igm-recompute', function () { quiet(igmRecompute(document.getElementById('igm-fragments').value, document.getElementById('igm-kind').value).then(function () { return igmSurface(document.getElementById('igm-which').value, number('igm-iso') || 0.01); })); });
  document.getElementById('igm-fragments').addEventListener('input', function (e) { if (e.target.value.trim()) document.getElementById('igm-mode').value = 'custom'; });
  Array.prototype.forEach.call(document.querySelectorAll('[data-chem]'), function (b) { b.addEventListener('click', function () { quiet(chemEditFromPanel(b.dataset.chem)); }); });
  // The presets of the fragments: a click takes one, the field narrows them (a SMILES does not).
  var presetButtons = document.querySelectorAll('#chem-presets [data-frag]');
  function showPresets() {
    var t = (document.getElementById('chem-fragment').value || '').trim().toLowerCase(), smiles = /[\[\*\(=#]/.test(t);
    Array.prototype.forEach.call(presetButtons, function (b) {
      var n = b.dataset.frag.toLowerCase();
      b.hidden = !!t && !smiles && n.indexOf(t) < 0;
      b.classList.toggle('on', n === t);
    });
    Array.prototype.forEach.call(document.querySelectorAll('#chem-presets h4'), function (h) {
      var chips = h.nextElementSibling;
      h.hidden = chips.querySelectorAll('button:not([hidden])').length === 0;
    });
  }
  Array.prototype.forEach.call(presetButtons, function (b) {
    b.addEventListener('click', function () { document.getElementById('chem-fragment').value = b.dataset.frag; showPresets(); });
  });
  document.getElementById('chem-fragment').addEventListener('input', showPresets);
  document.getElementById('speed').addEventListener('input', function (e) { play.fps = +e.target.value; if (play.timer && !play.mode) startPlay(); });
  document.getElementById('bounce').addEventListener('change', function (e) { play.bounce = e.target.checked; });
  document.getElementById('frame-slider').addEventListener('input', function (e) { stopPlay(); playFrame(+e.target.value); });
  document.getElementById('tool').addEventListener('change', function (e) { tool = e.target.value; canvas.style.cursor = tool === 'draw' ? 'crosshair' : 'grab'; say(tool === 'draw' ? 'Drawing: click empty space to place the element or group of the palette (bonded to the chosen atom); click an atom to bond the next one to it.' : 'Choosing: click atoms.'); });
  document.getElementById('palette').addEventListener('click', function (e) {
    var b = e.target.closest && e.target.closest('[data-place]');
    if (!b) return;
    var v = b.dataset.place;
    placeItem = v.indexOf('group:') === 0 ? { kind: 'group', value: v.slice(6) } : { kind: 'element', value: v };
    Array.prototype.forEach.call(document.querySelectorAll('[data-place]'), function (x) { x.classList.toggle('on', x === b); });
    if (tool !== 'draw') { tool = 'draw'; document.getElementById('tool').value = 'draw'; canvas.style.cursor = 'crosshair'; }
    say('Placing ' + (placeItem.kind === 'group' ? 'the group ' : '') + placeItem.value + ': click empty space.');
  });
  document.getElementById('palette-other').addEventListener('change', function (e) {
    var v = e.target.value.trim(), el = v.charAt(0).toUpperCase() + v.slice(1).toLowerCase();
    if (ELEMENTS.indexOf(el) >= 0) placeItem = { kind: 'element', value: el };
    else if (findFragment(v)) placeItem = { kind: 'group', value: v };
    else { say('No element or group "' + v + '".', true); return; }
    tool = 'draw'; document.getElementById('tool').value = 'draw'; canvas.style.cursor = 'crosshair';
    say('Placing ' + placeItem.value + ': click empty space.');
  });
  document.getElementById('labels').addEventListener('change', function (e) { labels = e.target.value; draw(); });
  document.getElementById('style').addEventListener('change', function (e) { style = e.target.value; draw(); });
  document.getElementById('colour-by').addEventListener('change', function (e) { colourBy = e.target.value; if (colourBy === 'charge' && !charges) say('No charges: load a Molden or fchk file, or give --charges to the command.', true); draw(); });
  document.getElementById('show-dipole').addEventListener('change', function (e) { showDipole = e.target.checked; draw(); });
  // The background of the figure: any colour, kept for the next pages of this browser; the ink,
  // the halo of the labels, carbon and the cell follow its lightness. "Theme background" goes
  // back to the colours of the light or dark theme.
  var BACKGROUND_KEY = 'moptEditorBackground';
  function setBackground(hex) {
    var root = document.documentElement.style, input = document.getElementById('bg-colour');
    var valid = /^#[0-9a-f]{6}$/i.test(hex || '');
    if (!valid) {
      ['--viewer-bg', '--viewer-ink', '--viewer-halo', '--viewer-carbon', '--viewer-cell'].forEach(function (v) { root.removeProperty(v); });
    } else {
      var c = hexRgb(hex), lin = function (v) { v /= 255; return v <= 0.04045 ? v / 12.92 : Math.pow((v + 0.055) / 1.055, 2.4); };
      var dark = 0.2126 * lin(c[0]) + 0.7152 * lin(c[1]) + 0.0722 * lin(c[2]) < 0.18;
      root.setProperty('--viewer-bg', hex);
      root.setProperty('--viewer-ink', dark ? '#f2f4f8' : '#111111');
      root.setProperty('--viewer-halo', 'rgba(' + c.join(',') + ',.85)');
      root.setProperty('--viewer-carbon', dark ? '#a3a3a3' : '#505050');
      root.setProperty('--viewer-cell', dark ? 'rgba(255,255,255,.5)' : 'rgba(0,0,0,.45)');
    }
    try { if (valid) localStorage.setItem(BACKGROUND_KEY, hex); else localStorage.removeItem(BACKGROUND_KEY); } catch (e) { /* storage off: this page only */ }
    var now = css('--viewer-bg', '#ffffff');
    if (input) input.value = /^#[0-9a-f]{6}$/i.test(now) ? now : '#ffffff';
    draw();
  }
  document.getElementById('bg-colour').addEventListener('input', function (e) { setBackground(e.target.value); });
  on('bg-theme', function () { setBackground(null); });
  (function () { var kept = null; try { kept = localStorage.getItem(BACKGROUND_KEY); } catch (e) { kept = null; } setBackground(kept); })();
  document.getElementById('frame').addEventListener('change', function (e) { stopPlay(); frameIndex = +e.target.value; showFrame(frameIndex, false); });
  function readFile(f) { return f.text().then(function (t) { if (!/\.json$/i.test(f.name)) document.getElementById('text').value = t.length < 2e6 ? t : ''; return loadAny(t, f.name); }); }
  document.getElementById('file').addEventListener('change', function (e) { Array.prototype.reduce.call(e.target.files, function (p, f) { return p.then(function () { return readFile(f); }); }, Promise.resolve()).catch(function () { }); });
  var dropZone = document.getElementById('drop');
  ['dragover', 'dragenter'].forEach(function (k) { dropZone.addEventListener(k, function (e) { e.preventDefault(); dropZone.classList.add('over'); }); });
  ['dragleave', 'drop'].forEach(function (k) { dropZone.addEventListener(k, function () { dropZone.classList.remove('over'); }); });
  dropZone.addEventListener('drop', function (e) {
    e.preventDefault();
    // The Molden or fchk file before the spinors.
    var list = Array.prototype.slice.call(e.dataTransfer.files).sort(function (a, b) { return /\.json$/i.test(a.name) - /\.json$/i.test(b.name); });
    list.reduce(function (p, f) { return p.then(function () { return readFile(f); }); }, Promise.resolve()).catch(function () { });
  });
  document.addEventListener('keydown', function (e) {
    if (e.target && /input|textarea|select/i.test(e.target.tagName)) return;
    if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === 'z') { e.preventDefault(); back(undo, redo); }
    else if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === 'y') { e.preventDefault(); back(redo, undo); }
    else if (e.key === 'Delete' || e.key === 'Backspace') { var del = document.getElementById('delete'); if (del && selection.length) del.click(); }
    else if (e.key === 'Escape') { selection = []; changed(); }
  });
  window.addEventListener('resize', draw);
  document.getElementById('elements').innerHTML = ELEMENTS.map(function (e) { return '<option value="' + e + '">'; }).join('');
  document.getElementById('fragments-list').innerHTML = FRAGMENTS.map(function (f) { return '<option value="' + esc(f.name) + '">' + f.atoms.length + ' atom(s)</option>'; }).join('');
  // ---- Built-in examples and the functions for tests in a browser -----------------------------------
  var EXAMPLES = {
    // H2 in a minimal basis (STO-3G contractions) with its bonding and antibonding orbitals and the
    // stretching mode.
    h2: '[Molden Format]\n[Title]\nH2, minimal basis (moledit example)\n[Atoms] AU\nH 1 1 0.0 0.0 0.0\nH 2 1 0.0 0.0 1.4\n[GTO]\n1 0\ns 3 1.00\n 3.42525091 0.15432897\n 0.62391373 0.53532814\n 0.16885540 0.44463454\n\n2 0\ns 3 1.00\n 3.42525091 0.15432897\n 0.62391373 0.53532814\n 0.16885540 0.44463454\n\n[MO]\nSym= Ag\nEne= -0.5782\nSpin= Alpha\nOccup= 2.0\n 1 0.5489\n 2 0.5489\nSym= B1u\nEne= 0.6703\nSpin= Alpha\nOccup= 0.0\n 1 1.2115\n 2 -1.2115\n[FREQ]\n5470.0\n[FR-COORD]\nH 0.0 0.0 0.0\nH 0.0 0.0 1.4\n[FR-NORM-COORD]\nvibration 1\n 0.0 0.0 -0.7071\n 0.0 0.0 0.7071\n',
    // The spinors of the same H2 (the bonding orbital as alpha and as beta spinor).
    h2Spinors: '{"format":"mopt-rs spinors 1","n_ao":2,"energies_hartree":[-0.5782,-0.5782],"occupations":[1,1],"alpha_real":[[0.5489,0.5489],[0,0]],"alpha_imaginary":[[0,0],[0,0]],"beta_real":[[0,0],[0.3881,0.3881]],"beta_imaginary":[[0,0],[0.3881,0.3881]]}',
    water: '3\nwater\nO 0.000 0.000 0.117\nH 0.000 0.757 -0.469\nH 0.000 -0.757 -0.469\n',
    waterDimer: '6\nwater dimer\nO -1.551 0.000 -0.114\nH -1.934 0.000 0.762\nH -0.599 0.000 0.040\nO 1.351 0.000 0.085\nH 1.680 -0.762 -0.373\nH 1.680 0.762 -0.373\n',
    // A synthetic output in the layout of Gaussian (water: three modes with IR and Raman, NMR).
    gaussian: [' Entering Gaussian System, Link 0=g16', ' Charge =  0 Multiplicity = 1', '                         Standard orientation:', ' ---------------------------------------------------------------------', ' Center     Atomic      Atomic             Coordinates (Angstroms)', ' Number     Number       Type             X           Y           Z', ' ---------------------------------------------------------------------', '      1          8           0        0.000000    0.000000    0.117300', '      2          1           0        0.000000    0.757200   -0.469200', '      3          1           0        0.000000   -0.757200   -0.469200', ' ---------------------------------------------------------------------', ' SCF Done:  E(RHF) =  -76.0107465151     A.U. after   10 cycles', ' Alpha  occ. eigenvalues --  -20.55296  -1.33621  -0.69885  -0.56631  -0.49298', ' Alpha virt. eigenvalues --    0.18545   0.25633', ' Mulliken charges:', '               1', '     1  O   -0.330000', '     2  H    0.165000', '     3  H    0.165000', ' Harmonic frequencies (cm**-1), IR intensities (KM/Mole), Raman scattering', '                      1                      2                      3', '                     A1                     A1                     B2', ' Frequencies --   1776.7656              4113.6118              4212.0430', ' Red. masses --      1.0823                 1.0451                 1.0810', ' IR Inten    --    107.4050                17.6913                61.6578', ' Raman Activ --      5.3500                65.2000                30.1000', '  Atom  AN      X      Y      Z        X      Y      Z        X      Y      Z', '     1   8     0.00   0.00   0.07     0.00   0.00  -0.05     0.00   0.07   0.00', '     2   1     0.00  -0.43  -0.56     0.00   0.59   0.39     0.00  -0.56  -0.43', '     3   1     0.00   0.43  -0.56     0.00  -0.59   0.39     0.00  -0.56   0.43', ' SCF GIAO Magnetic shielding tensor (ppm):', '      1  O    Isotropic =   328.1000   Anisotropy =    50.2000', '      2  H    Isotropic =    30.9000   Anisotropy =    18.0000', '      3  H    Isotropic =    30.9000   Anisotropy =    18.0000', ' Normal termination of Gaussian', ''].join('\n'),
    // A synthetic cube file: a Gaussian blob and its negative shifted, on 16^3 points (Bohr).
    cube: (function () {
      var n = 16, h = 0.4, o = -3.0, out = ['moledit example', 'two blobs of opposite sign', '    1 ' + [o, o, o].map(function (v) { return v.toFixed(6); }).join(' '), n + ' ' + h + ' 0.0 0.0', n + ' 0.0 ' + h + ' 0.0', n + ' 0.0 0.0 ' + h, '    8 8.0 0.0 0.0 0.0'], row = [];
      for (var i = 0; i < n; i++) for (var j = 0; j < n; j++) for (var k = 0; k < n; k++) {
        var x = o + h * i, y = o + h * j, z = o + h * k;
        row.push((Math.exp(-((x - 1) * (x - 1) + y * y + z * z)) - Math.exp(-((x + 1) * (x + 1) + y * y + z * z))).toExponential(5));
        if (row.length === 6) { out.push(row.join(' ')); row = []; }
      }
      if (row.length) out.push(row.join(' '));
      return out.join('\n') + '\n';
    })(),
    poscar: 'water in a box\n1.0\n8.0 0.0 0.0\n0.0 8.0 0.0\n0.0 0.0 8.0\nO H\n1 2\nCartesian\n4.0 4.0 4.1173\n4.0 4.7572 3.5308\n4.0 3.2428 3.5308\n',
    trajectory: (function () {
      var out = '';
      for (var k = 0; k < 5; k++) { var t = (100 + 5 * k) * Math.PI / 360; out += '3\nangle ' + (100 + 5 * k) + '\nO 0 0 0\nH 0 ' + (0.96 * Math.sin(t)).toFixed(5) + ' ' + (0.96 * Math.cos(t)).toFixed(5) + '\nH 0 ' + (-0.96 * Math.sin(t)).toFixed(5) + ' ' + (0.96 * Math.cos(t)).toFixed(5) + '\n'; }
      return out;
    })(),
    // Salicylaldehyde in its hydrogen-bonded conformer (the structure of the test of the
    // automatic fragments of IGM).
    salicylaldehyde: '15\nsalicylaldehyde, hydrogen-bonded (UFF of mopt-chem, O-H and CHO turned; H...O 1.76 A)\nO 0.0525 -0.7140 0.0055\nC 0.7502 0.2877 0.0046\nC 2.2298 0.2048 -0.0350\nC 2.9689 1.4002 -0.0466\nC 4.3654 1.3720 -0.0894\nC 5.0406 0.1512 -0.1223\nC 4.3213 -1.0453 -0.1105\nC 2.9207 -1.0298 -0.0626\nO 2.2443 -2.2225 -0.0581\nH 0.2663 1.2592 0.0321\nH 2.4640 2.3584 -0.0242\nH 4.9246 2.2988 -0.0986\nH 6.1222 0.1320 -0.1573\nH 4.8519 -1.9888 -0.1369\nH 1.2844 -1.9762 -0.0196\n'
  };
  function screenOf(p) { var q = project(p); return [q.x, q.y]; }
  // Every feature on a built-in example, with plain results (for a check in a browser).
  var demo = {
    // Placing: C bonded to the O of water, then a methyl group bonded to that C, then a free N.
    place: function () {
      load(EXAMPLES.water, 'water.xyz');
      selection = [0];
      var o = pos(0), c1 = screenOf(add(o, [1.4, 0, 0]));
      placeItem = { kind: 'element', value: 'C' }; placeAt(c1[0], c1[1]);
      var after1 = mol.atoms.length, c = pos(after1 - 1), c2 = screenOf(add(c, [1.0, 0.6, 0]));
      placeItem = { kind: 'group', value: 'methyl' }; placeAt(c2[0], c2[1]);
      var after2 = mol.atoms.length;
      selection = []; var c3 = screenOf(add(o, [0, 0, 3]));
      placeItem = { kind: 'element', value: 'N' }; placeAt(c3[0], c3[1]);
      return { after_carbon: after1, after_methyl: after2, after_free_atom: mol.atoms.length, co_distance: distance(0, 3) };
    },
    // Playback back and forth over five frames.
    playback: function () {
      load(EXAMPLES.trajectory, 'angles.xyz');
      play.bounce = true; play.dir = 1; frameIndex = 0;
      var visited = [0];
      for (var k = 0; k < 10; k++) visited.push(stepFrame());
      play.bounce = false;
      return { frames: frames.length, visited: visited };
    },
    smiles: function () { return buildSmiles('c1ccccc1O', 0); },
    // The edits of mopt-chem, each on a structure built from SMILES; the atoms after each.
    edits: function () {
      var out = {}, h = function () { for (var i = mol.atoms.length - 1; i >= 0; i--) if (mol.atoms[i].el === 'H') return i; return -1; };
      var step = function (smiles, fn) { return function () { return buildSmiles(smiles, 0).then(fn); }; };
      return Promise.resolve()
        .then(step('CCO', function () { selection = [h()]; return chemEdit('replace', { target: selection, fragment: 'methyl' }).then(function (n) { out.replace = n; }); }))
        .then(step('CCO', function () { return chemEdit('delete', { target: [2], caps: true }).then(function (n) { out.delete = n; }); }))
        .then(step('CCCC', function () { return chemEdit('insert', { left: 1, right: 2, fragment: 'methylene' }).then(function (n) { out.insert = n; }); }))
        .then(step('CCCC', function () { return chemEdit('contract', { target: [1, 2], fragment: 'methylene' }).then(function (n) { out.contract = n; }); }))
        .then(step('CCCC', function () { return chemEdit('resize', { target: [1], fragment: '[*:1]CC[*:2]' }).then(function (n) { out.resize = n; }); }))
        .then(step('CCCC', function () { return chemEdit('excise', { target: [1], order: 'single' }).then(function (n) { out.excise = n; }); }))
        .then(step('Cl[Pt]1(Cl)<-NCCN->1', function () {
          var pt = -1, n = -1;
          mol.atoms.forEach(function (a, i) { if (a.el === 'Pt') pt = i; if (a.el === 'N' && n < 0) n = i; });
          return chemEdit('ligand', { center: pt, remove: [n], add: ['[*:1]->N', '[*:1]->N'], geometry: 'square-planar' }).then(function (k) { out.ligand = k; });
        }))
        .then(function () { return out; });
    },
    uff: function () {
      return buildSmiles('CCO', 0).then(function () {
        mol.atoms[0].x += 0.3; mol.atoms[1].y -= 0.2;
        return relaxUff();
      });
    },
    orbital: function () {
      return loadWavefunction(EXAMPLES.h2, 'h2.molden', null, false).then(function (w) {
        return showOrbital({ kind: 'orbital', spin: 'alpha', index: 0 }, 0.05, 0.25).then(function (bonding) {
          return showOrbital({ kind: 'orbital', spin: 'alpha', index: 1 }, 0.05, 0.25).then(function (anti) {
            return showOrbital({ kind: 'density' }, 0.05, 0.25).then(function (dens) {
              return { file: w, bonding: bonding.triangles, antibonding_positive: anti.positive, antibonding_negative: anti.negative, density: dens.triangles };
            });
          });
        });
      });
    },
    spinors: function () {
      return loadWavefunction(EXAMPLES.h2, 'h2.molden', null, false).then(function () {
        return loadWavefunction(EXAMPLES.h2, 'h2.molden', EXAMPLES.h2Spinors, true);
      }).then(function (w) {
        return showOrbital({ kind: 'spinor', index: 1, part: 'abs2' }, 0.02, 0.25).then(function (s) {
          return showOrbital({ kind: 'spinor', index: 1, part: 'im_beta' }, 0.02, 0.25).then(function (im) { return { spinors: w.spinors, abs2_triangles: s.triangles, im_beta_triangles: im.triangles }; });
        });
      });
    },
    modes: function () {
      return loadWavefunction(EXAMPLES.h2, 'h2.molden', null, false).then(function (w) {
        var steps = startMode(0, 0.3), moved = 0;
        var before = pos(1);
        // Two steps of the animation by hand.
        stopPlay();
        var d = wave.frames[0].modes.displacements[0];
        put(1, add(before, mul([d[3], d[4], d[5]], 0.3 / 0.7071))); moved = distance(0, 1);
        put(1, before); draw();
        return { modes: w.modes, steps: steps, stretched_distance: moved };
      });
    },
    charges: function () {
      return loadWavefunction(EXAMPLES.h2, 'h2.molden', null, false).then(function () {
        colourBy = 'charge'; draw(); colourBy = 'element';
        return { method: charges && charges.method, charges: charges && charges.values, dipole_debye: dipole && norm(dipole.debye) };
      });
    },
    descriptors: function () {
      return buildSmiles('c1ccccc1', 0).then(descriptors).then(function (r) {
        return { formula: r.formula, logp: r.logp, radius_of_gyration: r.radius_of_gyration, volume: r.volume, sasa: r.sasa, anisotropy: r.anisotropy, rings: (r.rings || []).length, homa: r.rings && r.rings[0] && r.rings[0].homa };
      });
    },
    igm: function () {
      load(EXAMPLES.waterDimer, 'water_dimer.xyz');
      document.getElementById('igm-fragments').value = '1-3; 4-6';
      return igmRecompute('1-3; 4-6', 'IGM', 'custom').then(function (g) {
        return igmSurface('inter', 0.01).then(function (n) { return { kind: g.kind, grid: g.grid.dims, largest_dg_inter: g.largest_dg_inter, triangles: n }; });
      });
    },
    // Automatic fragments of one molecule: the rigid groups of salicylaldehyde (its O-H...O bond
    // in dg_inter, the cut bonds hidden) and of 1,8-dimethylnaphthalene (the clash of the peri
    // methyl groups, repulsive, kept).
    igmAuto: function () {
      var out = {};
      var one = function (prepare) {
        return Promise.resolve(prepare()).then(function () { return igmRecompute('', 'IGM', 'auto'); }).then(function (g) {
          return { mode: g.fragment_mode, fragments: Math.max.apply(null, g.fragments) + 1, cut_bonds: g.cut_bonds.length, cutoff: g.density_cutoff, hidden: g.hidden_points, largest_dg_inter: g.largest_dg_inter, attractive: g.attractive_points, repulsive: g.repulsive_points };
        });
      };
      return one(function () { load(EXAMPLES.salicylaldehyde, 'salicylaldehyde.xyz'); }).then(function (r) { out.salicylaldehyde = r; return one(function () { return buildSmiles('Cc1cccc2cccc(C)c12', 0); }); }).then(function (r) { out.dimethylnaphthalene = r; return out; });
    },
    // A Walsh diagram of three frames of H2 (the orbitals of the second in the other order).
    walsh: function () {
      var h2 = function (r, swap) {
        var g = ['Ene= -0.5', 'Occup= 2.0', ' 1 0.55', ' 2 0.55', ''].join('\n'), u = ['Ene= 0.6', 'Occup= 0.0', ' 1 1.2', ' 2 -1.2', ''].join('\n');
        return ['[Molden Format]', '[Atoms] AU', 'H 1 1 0 0 0', 'H 2 1 0 0 ' + r, '[GTO]', '1 0', 's 1 1.0', ' 0.8 1.0', '', '2 0', 's 1 1.0', ' 0.8 1.0', '', '[MO]', ''].join('\n') + (swap ? u + g : g + u);
      };
      return loadWavefunction(h2(1.4, false) + h2(1.6, true) + h2(1.8, false), 'h2_scan.molden', null, false).then(function () { return walshDiagram('alpha'); });
    },
    // The IGM grid of the command (when the page has one).
    embeddedIgm: function () {
      if (!START.igm) return Promise.resolve(null);
      igmData = START.igm; updateIgm();
      return igmSurface('inter', START.igm.kind === 'IGMH' ? 0.005 : 0.01).then(function (n) { return { kind: igmData.kind, triangles: n }; });
    },
    // The files of other programs: an output (structures, modes, charges, shieldings), a cell, a
    // grid with its isosurfaces.
    formats: function () {
      var out = {};
      return loadFile(EXAMPLES.gaussian, 'water.log').then(function (r) { out.gaussian = r; out.charges = charges && charges.method; })
        .then(function () { return loadFile(EXAMPLES.poscar, 'POSCAR'); }).then(function (r) { out.poscar = { program: r.program, atoms: mol.atoms.length, cell: !!mol.cell }; })
        .then(function () { return loadFile(EXAMPLES.cube, 'blobs.cube'); }).then(function (r) { out.cube = r; return showVolume(0, 0.3, true); }).then(function (s) { out.cube_surface = s; return out; });
    },
    // IR and Raman spectra of the output, a click on the strongest IR peak animates its mode.
    spectra: function () {
      return loadFile(EXAMPLES.gaussian, 'water.log').then(function () {
        document.getElementById('spectrum-kind').value = 'ir'; updateSpectra();
        document.getElementById('spectrum-scale').value = '0.95';
        return drawSpectrum();
      }).then(function (ir) {
        var r = spectrumData.result, k = 0;
        r.sticks.forEach(function (s, j) { if (s.intensity > r.sticks[k].intensity) k = j; });
        var hit = pickPeak(spectrumHits[k].x), animated = !!play.mode;
        stopPlay();
        document.getElementById('spectrum-kind').value = 'raman';
        return drawSpectrum().then(function (raman) { document.getElementById('spectrum-scale').value = '1.0'; return { ir: ir, strongest_ir: r.sticks[k].position, clicked: hit, animated: animated, raman: raman, csv_lines: spectrumData.result.csv.split('\n').length, svg: spectrumData.result.svg.slice(0, 4) }; });
      });
    },
    // The NMR spectrum of the hydrogens (reference typed), a click lights the two equivalent atoms.
    nmr: function () {
      return loadFile(EXAMPLES.gaussian, 'water.log').then(function () {
        document.getElementById('spectrum-kind').value = 'nmr'; updateSpectra();
        document.getElementById('nmr-element').value = 'H';
        document.getElementById('nmr-reference').value = '31.8';
        document.getElementById('spectrum-width').value = '0.02';
        return drawSpectrum();
      }).then(function (n) {
        var hit = pickPeak(spectrumHits[0].x);
        document.getElementById('spectrum-kind').value = 'ir';
        return { nmr: n, shift: spectrumData.result.sticks[0].position, atoms: hit && hit.atoms };
      });
    },
    all: function () {
      var out = {}, names = ['place', 'playback', 'smiles', 'edits', 'uff', 'orbital', 'spinors', 'modes', 'charges', 'descriptors', 'igm', 'igmAuto', 'walsh', 'formats', 'spectra', 'nmr'];
      return names.reduce(function (p, n) {
        return p.then(function () { return Promise.resolve(demo[n]()).then(function (r) { out[n] = r; }, function (e) { out[n] = 'error: ' + e.message; }); });
      }, Promise.resolve()).then(function () { return out; });
    }
  };
  window.moptEditor = {
    editedComment: editedComment, load: load, loadAny: loadAny, loadFile: loadFile, mol: function () { return mol; }, select: function (list) { selection = list.slice(); changed(); }, xyz: xyzText,
    modes: currentModes, spectrum: function () { return spectrumData && spectrumData.result; }, drawSpectrum: drawSpectrum, pickPeak: pickPeak, highlight: function () { return highlight.slice(); }, showVolume: showVolume,
    measure: { distance: distance, angle: angle, dihedral: dihedral },
    ready: function () { return chem({ op: 'version' }).then(function (r) { return { ops: r.ops }; }); },
    ovoids: function () { return ovoid ? { error: ovoid.error, rows: ovoid.rows, triangles: ovoid.meshes.map(function (m) { return m.tris.length / 9; }), meshes: ovoid.meshes } : null; }, showOvoids: showOvoids,
    chem: chem, frames: function () { return frames.length; }, surfaces: function () { return surfaces.map(function (s) { return s.tris.length / 9; }); },
    demo: demo, examples: EXAMPLES, background: setBackground
  };
  updateWave(); updateIgm(); updateSpectra();
  loadChem().then(function () {
    var names = chemCall({ op: 'fragments' }).names;
    document.getElementById('chem-fragments').innerHTML = names.map(function (n) { return '<option value="' + esc(n) + '">'; }).join('');
    // The regions of the command are shown at once.
    if (START.igm) {
      var iso = START.igm.kind === 'IGMH' ? 0.005 : 0.01;
      document.getElementById('igm-iso').value = iso;
      document.getElementById('igm').open = true;
      quiet(igmSurface('inter', iso));
    }
  }).catch(function (e) { setText('chem-out', 'The chemistry module is not available: ' + e.message); });
  if (START.text) { document.getElementById('text').value = START.text.length < 2e6 ? START.text : ''; load(START.text, START.name, true); } else if (!START.file) { changed(); say('Paste or drop a structure (XYZ, Molden, fchk, wfn, wfx, outputs of Gaussian, ORCA, xtb, VASP, cube), build one from SMILES, or place atoms with the palette.'); }
  if (START.file) quiet(loadFile(START.file.text, START.file.name));
  if (START.igm) updateIgm();
  if (START.ellipsoids) {
    document.getElementById('ovoid-text').value = START.ellipsoids; document.getElementById('ovoids').open = true;
    try { showOvoids(START.ellipsoids); } catch (e) { say('Ellipsoids: ' + e.message + '.', true); }
  }
  if (START.wavefunction) quiet(loadWavefunction(START.wavefunction.text, START.wavefunction.name, START.wavefunction.spinors || null, !!START.text));
  if (START.notes && START.notes.length) say(START.notes.join(' '), false);
})();

//! The script and the style of the report of `run_mapper` (plain JavaScript, nothing loaded
//! from elsewhere). The map and the graph are drawn on a canvas with every node shown (one
//! path per colour of the energy scale, so tens of thousands of nodes draw in a frame), with
//! zoom (Ctrl + wheel, pinch, buttons, keys), panning by dragging, fitting to the window, and
//! the label of the node under the pointer; the disconnectivity graph and the energy diagram
//! are the SVG figures of the page. A node chosen in any figure or table is marked in all of
//! them and shown with its numbers, its links, its structure (the viewer of the AutoTS report)
//! and, for a transition state, the energy along its IRC; the lowest-barrier path between two
//! minima (the path of the minimum spanning tree) is marked and drawn along the IRCs of its
//! steps; the tables page through all nodes and can be filtered.
//!
//! Where scripts do not run, the page keeps the figures drawn by mopt-rs, the tables of the
//! lowest nodes, and the structure of the lowest minimum.
//!
//! MultiOptPy: no counterpart (new in mopt-rs).
//!
//! This file is part of mopt-rs.
//! Copyright (C) 2023-2026 ss0832
//! SPDX-License-Identifier: GPL-3.0-or-later

/// The style of the parts of the page that the AutoTS report does not have.
pub const NETWORK_STYLE: &str = r##"
.js .view-panel:not(.active) { display: none; }
.view-panel > h3 { margin: 10px 0 4px; font-size: 1rem; }
.js .view-panel > h3, .js .no-js-only { display: none; }
.needs-js, .needs-js-inline { display: none; }
.js .needs-js { display: block; }
.js .needs-js-inline { display: inline; }
.js .toolrow.needs-js, .js .pathbar.needs-js, .js .pager.needs-js, .js .axisbar.needs-js { display: flex; }
.axisbar { flex-wrap: wrap; gap: 8px 14px; align-items: center; margin: 6px 0 0; font-size: .86rem; color: var(--muted); }
.axisbar select { font: inherit; padding: 3px 8px; border-radius: 9px; border: 1px solid var(--line); background: var(--glass-strong); color: var(--fg); }
.netfig { width: 100%; height: auto; max-height: calc(100vh - 150px); display: block; }
.netfig .frame { fill: none; stroke: var(--line-strong); stroke-width: 1; }
.netfig .frame-line { stroke: var(--line-strong); stroke-width: 1; }
.netfig .grid { stroke: var(--line); stroke-width: 1; }
.netfig text { fill: var(--fg); font: 11px system-ui, -apple-system, "Segoe UI", sans-serif; }
.netfig .tick { fill: var(--muted); font-size: 10px; }
.netfig .axis-title { fill: var(--muted); font-size: 11px; }
.netfig .lbl { font-size: 10px; pointer-events: none; }
.netfig .edge { fill: none; stroke: var(--muted); stroke-width: 1.1; opacity: .6; }
.netfig .edge.crossing { stroke-dasharray: 4 3; }
.netfig .edge.bound { stroke-dasharray: 1 3; }
button.get { background: none; border: 0; padding: 0; margin: 0; font: inherit; color: var(--accent); cursor: pointer; text-decoration: underline; }
button.get:focus-visible { outline: 2px solid var(--accent); outline-offset: 2px; }
.is-full { position: fixed; inset: 0; width: 100vw; height: 100vh; z-index: 1000; background: var(--bg); }
.explore.is-full { grid-template-columns: minmax(0, 1fr) min(430px, 36vw); grid-template-rows: 100vh; gap: 0; align-items: stretch; overflow: hidden; }
.explore.is-full > div { height: 100vh; overflow: hidden; }
.explore.is-full .view-panel > :not(.canvas-wrap) { display: none; }
.explore.is-full .canvas-wrap { border-radius: 0; border: 0; margin: 0; }
.explore.is-full #details { position: static; height: 100vh; max-height: none; border-radius: 0; margin: 0; overflow-y: auto; }
.explore.is-full #details .viewer { height: 42vh; }
@media (max-width: 920px) { .explore.is-full { grid-template-columns: minmax(0, 1fr); grid-template-rows: 55vh 45vh; } .explore.is-full > div { height: 55vh; } .explore.is-full #details { height: 45vh; } .explore.is-full #details .viewer { height: 220px; } }
.species-wrap { position: relative; }
.species-wrap button.full { position: absolute; right: 8px; top: 8px; z-index: 1; }
.species-wrap.is-full { display: flex; align-items: center; justify-content: center; overflow: auto; }
.species-wrap.is-full svg.species-graph { width: 100vw; max-height: 100vh; }
select[data-species-select] { font: inherit; font-size: .86rem; padding: 3px 8px; border-radius: 9px; border: 1px solid var(--line); background: var(--glass-strong); color: var(--fg); max-width: 22rem; }
svg.species-graph { display: block; width: 100%; height: auto; min-width: 520px; }
svg.species-graph line { stroke: var(--line-strong); stroke-width: 1.5; }
svg.species-graph text { fill: var(--fg); font-size: 11px; }
svg.species-graph .edge-label { fill: var(--muted); font-size: 10px; }
svg.species-graph { cursor: move; touch-action: none; }
svg.species-graph g.species-node { cursor: grab; touch-action: none; }
svg.species-graph g.species-node.dragged { cursor: grabbing; }
svg.species-graph .species-name { font-weight: 700; fill: #111; paint-order: stroke; stroke: rgba(255, 255, 255, .7); stroke-width: 2.5px; }
svg.species-graph circle { stroke: var(--line-strong); stroke-width: 1; }
svg.species-graph g[data-node] { cursor: pointer; }
svg.species-graph g[data-node]:focus-visible circle, svg.species-graph g[data-node]:hover circle { stroke: var(--accent); stroke-width: 2.5; }
svg.species-graph g.species-edge:hover line, svg.species-graph g.species-edge:focus-visible line { stroke: var(--accent); stroke-width: 2.5; }
.netfig .dg-line { stroke: var(--fg); stroke-width: 1.3; opacity: .8; }
.netfig .level { stroke: var(--s-green); stroke-width: 3; cursor: pointer; }
.netfig .node { stroke: var(--fg); stroke-width: .8; cursor: pointer; }
.netfig .node:hover, .netfig .node:focus-visible, .netfig .level:hover { stroke-width: 2.4; outline: none; }
.netfig .lowest { fill: none; stroke: var(--accent); stroke-width: 2; }
.netfig .curve { fill: none; stroke: var(--accent); stroke-width: 2; }
.netfig .curve.guess { stroke-dasharray: 5 4; }
.netfig .end { fill: var(--accent); }
.netfig .edge.on-path, .netfig .dg-line.on-path { stroke: var(--s-amber); stroke-width: 3.2; opacity: 1; }
.netfig .node.on-path { stroke: var(--s-amber); stroke-width: 2.8; }
.netfig .level.on-path { stroke: var(--s-amber); }
.netfig .node.sel { stroke: var(--s-red); stroke-width: 3.2; }
.netfig .level.sel, .netfig .dg-line.sel { stroke: var(--s-red); stroke-width: 4; opacity: 1; }
.canvas-wrap { position: relative; width: 100%; height: 420px; margin: 8px 0; border-radius: 14px; overflow: hidden; border: 1px solid var(--line); background: var(--viewer-bg); }
.canvas-wrap canvas { display: block; touch-action: none; cursor: grab; }
.canvas-wrap canvas:focus-visible { outline: 2px solid var(--accent); outline-offset: -2px; }
.canvas-wrap .tip { position: absolute; pointer-events: none; padding: 2px 8px; border-radius: 8px; font-size: .78rem; background: var(--glass-strong); color: var(--fg); border: 1px solid var(--line); white-space: nowrap; }
.canvas-wrap .zoombar { position: absolute; left: 8px; top: 8px; display: flex; gap: 4px; }
.canvas-wrap .zoombar button { font: inherit; font-size: .8rem; min-width: 28px; padding: 2px 8px; border-radius: 8px; border: 1px solid var(--line); background: var(--glass-strong); color: var(--fg); cursor: pointer; }
.explore { display: grid; grid-template-columns: minmax(0, 1.7fr) minmax(280px, 1fr); gap: 18px; align-items: start; }
.explore > div { min-width: 0; }
#details { position: sticky; top: 76px; min-width: 0; max-height: calc(100vh - 90px); overflow-y: auto; }
@media (max-width: 920px) { .explore { grid-template-columns: minmax(0, 1fr); } #details { position: static; max-height: none; } }
#details h3 { margin: 0 0 8px; }
#details h4 { margin: 12px 0 4px; font-size: .92rem; }
#details .viewer { height: 260px; min-height: 200px; }
dl.facts { display: grid; grid-template-columns: max-content minmax(0, 1fr); gap: 4px 12px; margin: 0 0 10px; font-size: .88rem; }
dl.facts dt { color: var(--muted); }
dl.facts dd { margin: 0; font-variant-numeric: tabular-nums; overflow-wrap: anywhere; }
ul.links, ol.steps { margin: 4px 0 10px; padding-left: 20px; font-size: .88rem; }
ul.links li, ol.steps li { margin: 4px 0; }
.more { font-size: .82rem; color: var(--muted); }
.alts { display: flex; flex-direction: column; gap: 6px; margin: 4px 0 10px; }
button.alt { font: inherit; font-size: .86rem; text-align: left; padding: 6px 10px; border: 1px solid var(--line); border-radius: 9px; background: var(--glass-strong); color: var(--fg); cursor: pointer; }
button.alt.on { border-color: var(--accent); box-shadow: inset 3px 0 0 var(--accent); }
button.alt:focus-visible, button.pstruct:focus-visible { outline: 2px solid var(--accent); outline-offset: 1px; }
.pstrip { display: flex; align-items: center; gap: 4px; overflow-x: auto; padding: 4px 2px 10px; }
button.pstruct { flex: 0 0 auto; display: flex; flex-direction: column; align-items: center; gap: 1px; width: 148px; padding: 6px; font: inherit; font-size: .8rem; border: 1px solid var(--line); border-radius: 10px; background: var(--glass-strong); color: var(--fg); cursor: pointer; }
button.pstruct.ts { border-color: var(--s-amber); }
button.pstruct.sel { border-color: var(--accent); box-shadow: 0 0 0 1px var(--accent); }
.pstruct .psfig { width: 132px; height: 100px; display: flex; align-items: center; justify-content: center; }
.pstruct .num { font-variant-numeric: tabular-nums; color: var(--muted); }
.parrow { flex: 0 0 auto; color: var(--muted); }
.alt .dot { display: inline-block; width: 10px; height: 10px; border-radius: 50%; margin-right: 6px; }
.profilebar select { font: inherit; font-size: .86rem; padding: 3px 8px; border-radius: 9px; border: 1px solid var(--line); background: var(--glass-strong); color: var(--fg); max-width: 22rem; }
.profilebar input[type="text"] { font: inherit; font-size: .86rem; padding: 3px 8px; border-radius: 9px; border: 1px solid var(--line); background: var(--glass-strong); color: var(--fg); width: 12em; }
.profile-figure { margin: 8px 0; }
svg.levels-figure { display: block; height: auto; }
svg.levels-figure g[data-node]:focus-visible line, svg.levels-figure g[data-node]:hover line { filter: brightness(1.25); }
button.chip { font: inherit; font-size: .8rem; font-weight: 600; border: 1px solid var(--line); background: var(--glass-strong); color: var(--accent); border-radius: 999px; padding: 0 8px; cursor: pointer; }
button.chip:focus-visible { outline: 2px solid var(--accent); outline-offset: 1px; }
.circle-legend { flex-wrap: wrap; gap: 4px 6px; align-items: center; }
.circle-legend[hidden] { display: none !important; }
.circle-legend button.chip[aria-pressed="false"] { opacity: .45; text-decoration: line-through; color: var(--muted); }
tr[data-node] { cursor: pointer; }
tr[data-node]:hover td, tr[data-node]:focus-visible td { background: var(--accent-soft); outline: none; }
tr.sel td { background: var(--accent-soft); font-weight: 600; }
tr.on-path td:first-child { box-shadow: inset 3px 0 0 var(--s-amber); }
.pathbar, .pager { flex-wrap: wrap; gap: 8px 12px; align-items: center; margin: 6px 0 10px; }
.pathbar input, .pager input { font: inherit; font-size: .86rem; padding: 4px 8px; border-radius: 9px; border: 1px solid var(--line); background: var(--glass-strong); color: var(--fg); max-width: 100%; }
.pager .pageinfo { font-size: .84rem; color: var(--muted); font-variant-numeric: tabular-nums; }
.netfig.kinetics { max-width: 640px; }
.js .toolrow.filterbar, .js .toolrow.focusbar { flex-wrap: wrap; gap: 8px 12px; align-items: center; }
details.picker { position: relative; }
details.picker > summary { cursor: pointer; font-size: .86rem; padding: 3px 10px; border-radius: 9px; border: 1px solid var(--line); background: var(--glass-strong); }
details.picker .picker-body { position: absolute; z-index: 30; top: calc(100% + 4px); left: 0; width: min(560px, 90vw); padding: 10px; border-radius: 14px; border: 1px solid var(--line); background: var(--bg); box-shadow: 0 10px 30px rgba(0, 0, 0, .2); }
.picker-body input[type="search"] { width: 100%; box-sizing: border-box; font: inherit; font-size: .86rem; padding: 4px 8px; border-radius: 9px; border: 1px solid var(--line); background: var(--glass-strong); color: var(--fg); }
.picker-buttons { display: flex; flex-wrap: wrap; gap: 6px; margin: 6px 0; }
.picker-list { max-height: 320px; overflow-y: auto; font-size: .84rem; }
.picker-list label.pick { display: block; padding: 2px 4px; overflow-wrap: anywhere; cursor: pointer; }
.picker-list label.pick:hover { background: var(--accent-soft); }
.picker-list .muted { color: var(--muted); }
select[data-group-select] { font: inherit; font-size: .86rem; padding: 3px 8px; border-radius: 9px; border: 1px solid var(--line); background: var(--glass-strong); color: var(--fg); max-width: 26rem; }
.focusbar input[type="range"] { vertical-align: middle; }
.focusbar input.steps { width: 5.5em; font: inherit; font-size: .86rem; padding: 3px 6px; border: 1px solid var(--line); border-radius: 8px; background: var(--glass-strong); color: var(--fg); }
.focus-wrap { overflow: auto; max-width: 100%; }
.focus-wrap svg { display: block; width: 100%; height: auto; max-height: calc(100vh - 170px); }
.focusfig .ring { fill: none; stroke: var(--line); stroke-dasharray: 3 4; }
.focusfig .focus-edge { cursor: pointer; }
.focusfig .focus-edge line { stroke: var(--muted); stroke-width: 1.4; opacity: .7; }
.focusfig .focus-edge:hover line, .focusfig .focus-edge.sel line { stroke: var(--s-red); stroke-width: 2.6; opacity: 1; }
.focusfig .edge-label { fill: var(--muted); font-size: 9px; }
.focusfig .focus-node { cursor: pointer; }
.focusfig .focus-node circle { stroke: var(--fg); stroke-width: .8; }
.focusfig .focus-node.focus circle { stroke: var(--accent); stroke-width: 3; }
.focusfig .focus-node.sel circle, .focusfig .focus-node:focus-visible circle { stroke: var(--s-red); stroke-width: 3.2; }
.profiles { display: grid; grid-template-columns: repeat(auto-fill, minmax(min(100%, 360px), 1fr)); gap: 12px; }
"##;

/// The script of the page; it runs after the structure viewer of the AutoTS report, whose
/// `window.moptViewer.setup` it uses.
pub const NETWORK_SCRIPT: &str = r##"<script>
(function () {
  var root = document.documentElement;
  root.classList.add('js');
  var D = JSON.parse(document.getElementById('network-data').textContent);
  var N = D.id.length, M = D.minima, KIND = D.kinds, E = D.edges, L = E.node.length;
  // An energy that the data do not have is written as null, which arithmetic and isFinite take
  // for 0: the energies, the tops and the barriers hold "not a number" (0 / 0) for it instead.
  [D.e, E.top, E.b0, E.b1].forEach(function (a) { if (a) for (var q = 0; q < a.length; q++) if (a[q] === null) a[q] = 0 / 0; });
  var unit = D.unit, digits = D.digits;
  function f(v) { return (typeof v === 'number' && isFinite(v)) ? v.toFixed(digits) : '—'; }
  function esc(s) { return String(s).replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;').replace(/"/g, '&quot;'); }
  function pad6(n) { var s = String(n); while (s.length < 6) s = '0' + s; return s; }
  // Labels and files by the number of a node within its kind (EQ0, EQ1, ... and TS0, TS1, ...).
  // A path peak that stands for a transition state keeps its own name.
  function isPeak(i) { return !!D.pp && D.pp[i] >= 0; }
  function label(i) { return isPeak(i) ? 'PP' + D.pp[i] : (seamTag(i) || KIND[D.kind[i]]) + D.num[i]; }
  // The tag of a saddle point on the seam of two states (SSP, 2SSP, ...).
  function seamTag(i) { return D.seam && D.seam[i] || ''; }
  var EXT = D.ext || 'xyz';
  // What the page holds (a structure, the frames of a path) is saved from it by a button; the
  // page has no links to the files of the run directory, so that it can be moved on its own.
  function get(key, text) {
    return held(key) ? '<button type="button" class="get" data-get="' + key + '">' + text + '</button>'
      : '<span class="note" title="not in this page">—</span>';
  }
  // The points of frames of plain variables (the number of variables, a comment, name value).
  function frames(text) {
    var out = [], lines = String(text || '').split('\n'), j = 0;
    while (j < lines.length) {
      var n = parseInt(lines[j], 10);
      if (!(n > 0)) { j++; continue; }
      var names = [], values = [];
      for (var q = 0; q < n; q++) { var parts = (lines[j + 2 + q] || '').trim().split(/\s+/); names.push(parts[0]); values.push(+parts[1]); }
      out.push({ comment: lines[j + 1] || '', names: names, values: values });
      j += 2 + n;
    }
    return out;
  }
  var ircPoints = {};
  function ircPath(k) {
    if (ircPoints[k] !== undefined) return ircPoints[k];
    var p = D.variables && D.irc_xyz[k] ? frames(D.irc_xyz[k]).map(function (fr) { return fr.values; }) : null;
    ircPoints[k] = p && p.length > 1 ? p : null;
    return ircPoints[k];
  }
  function chip(i) { return '<button type="button" class="chip" data-node="' + D.id[i] + '">' + esc(label(i)) + '</button>'; }
  function wave(v) { return v < 0 ? (-v).toFixed(1) + 'i' : v.toFixed(1); }
  // The imaginary modes of a saddle point: their number and wavenumbers (those of its node, or
  // the one of the IRC of its link `k`).
  function imaginary(id, k) {
    if (D.imag && D.imag[id]) return D.imag[id].length + ': ' + D.imag[id].map(wave).join(', ');
    return (k >= 0 && E.wave[k] !== null) ? '1: ' + wave(E.wave[k]) : '—';
  }
  function pct(p) { return p >= 1e-5 ? (100 * p).toFixed(1) + ' %' : (p > 0 ? (100 * p).toExponential(1) + ' %' : '0 %'); }
  function still() { return !!(window.matchMedia && window.matchMedia('(prefers-reduced-motion: reduce)').matches); }
  function store(key, value) { try { localStorage.setItem(key, value); } catch (e) { /* no storage */ } }
  function stored(key) { try { return localStorage.getItem(key); } catch (e) { return null; } }
  function css(name, d) { var v = getComputedStyle(root).getPropertyValue(name).trim(); return v || d; }
  var at = {};
  for (var i = 0; i < N; i++) at[D.id[i]] = i;
  var eN = new Int32Array(L), eA = new Int32Array(L), eB = new Int32Array(L), firstLink = new Int32Array(N).fill(-1), linksOf = [];
  for (var k = 0; k < L; k++) {
    eN[k] = at[E.node[k]]; eA[k] = at[E.a[k]]; eB[k] = at[E.b[k]];
    if (firstLink[eN[k]] < 0) firstLink[eN[k]] = k;
    [eA[k], eB[k], eN[k]].forEach(function (j, n, all) { if (all.indexOf(j) !== n) return; (linksOf[j] = linksOf[j] || []).push(k); });
  }
  function profile(k) { var p = D.profiles[k], out = []; if (!p) return out; for (var j = 0; j + 1 < p.length; j += 2) out.push([p[j], p[j + 1]]); return out; }
  // Files the page holds (structures, IRC paths) are saved from it; the others are links to the
  // files of the run directory.
  function held(get) {
    var p = String(get).split(':'), i = at[p[1]];
    // (A saddle point of higher order is not among the nodes of the figures.)
    var hk = p[0] === 'node' && i === undefined && D.hs ? D.hs.id.indexOf(+p[1]) : -1;
    if (p[0] === 'node' && (i !== undefined || hk >= 0)) {
      var nodeFile = (i !== undefined ? label(i) : D.hs.tag[hk]) + '.' + EXT;
      if (D.model[p[1]]) return { name: nodeFile, text: D.model[p[1]] };
      if (D.model_z && D.model_z[p[1]]) return { name: nodeFile, packedModel: p[1] };
    }
    if (p[0] === 'irc' && D.irc_xyz[p[1]]) return { name: label(eN[+p[1]]) + (D.kind[eN[+p[1]]] >= 2 ? '_path.' : '_irc.') + EXT, text: D.irc_xyz[p[1]] };
    if (p[0] === 'irc' && D.irc_z && D.irc_z[p[1]]) return { name: label(eN[+p[1]]) + (D.kind[eN[+p[1]]] >= 2 ? '_path.' : '_irc.') + EXT, packed: +p[1] };
    return null;
  }
  // The paths beyond those the page holds as text are packed (a raw DEFLATE stream in
  // base64) and unpacked by the browser when one is opened or saved.
  // What is packed is a raw DEFLATE stream of either a text or of xyz frames written compactly
  // (MAGIC, the number of atoms, the elements, the number of frames and their titles as lines,
  // a byte 0, then the coordinates as whole numbers of 1e-5 Angstrom: those of the first frame,
  // and for every later frame the differences from the frame before; each number zigzag, seven
  // bits a byte, the lowest first).
  var MAGIC = 'MOPTXYZ1\n';
  function expanded(bytes) {
    for (var q = 0; q < MAGIC.length; q++) if (bytes[q] !== MAGIC.charCodeAt(q)) return new TextDecoder().decode(bytes);
    var zero = bytes.indexOf(0, MAGIC.length);
    var head = new TextDecoder().decode(bytes.subarray(MAGIC.length, zero)).split('\n');
    var n = +head[0], elements = head[1].split(' '), count = +head[2], pos = zero + 1;
    var frame = new Float64Array(3 * n), out = [];
    for (var f = 0; f < count; f++) {
      out.push(String(n), head[3 + f]);
      for (var a = 0; a < n; a++) {
        for (var c = 0; c < 3; c++) {
          var v = 0, mul = 1, byte;
          do { byte = bytes[pos++]; v += (byte & 127) * mul; mul *= 128; } while (byte & 128);
          frame[3 * a + c] += v % 2 ? -(v + 1) / 2 : v / 2;
        }
        out.push(elements[a] + ' ' + (frame[3 * a] / 1e5).toFixed(5) + ' ' + (frame[3 * a + 1] / 1e5).toFixed(5) + ' ' + (frame[3 * a + 2] / 1e5).toFixed(5));
      }
    }
    return out.join('\n') + '\n';
  }
  function inflate(b64) {
    if (!window.DecompressionStream) return Promise.reject(new Error('This browser cannot unpack what the page holds packed (it has no DecompressionStream).'));
    var bin = atob(b64), bytes = new Uint8Array(bin.length);
    for (var j = 0; j < bin.length; j++) bytes[j] = bin.charCodeAt(j);
    return new Response(new Blob([bytes]).stream().pipeThrough(new DecompressionStream('deflate-raw'))).arrayBuffer()
      .then(function (buffer) { return expanded(new Uint8Array(buffer)); });
  }
  var unpacked = {}, unpackedModels = {};
  // The structure of node `id` as a promise of its text; null when the page does not hold it.
  function modelText(id) {
    if (D.model[id]) return Promise.resolve(D.model[id]);
    if (D.model_z && D.model_z[id]) { if (!unpackedModels[id]) unpackedModels[id] = inflate(D.model_z[id]); return unpackedModels[id]; }
    return null;
  }
  // The structure of node `id` in `slot`: at once where the page has its text, after it is
  // unpacked otherwise.
  function showNode(slot, id, name) {
    if (D.model[id] || !(D.model_z && D.model_z[id])) { showModel(slot, D.model[id], name); return; }
    slot.innerHTML = '<p class="note">Unpacking the structure…</p>';
    modelText(id).then(function (text) { if (slot.isConnected) { slot.innerHTML = ''; showModel(slot, text, name); } },
      function (e) { if (slot.isConnected) slot.innerHTML = '<p class="warn">' + esc(e.message) + '</p>'; });
  }
  function inPage(id) { return !!(D.model[id] || (D.model_z && D.model_z[id])); }
  // The frames of the path of link k as a promise of their text; null when the page does not
  // hold them.
  function ircText(k) {
    if (D.irc_xyz[k]) return Promise.resolve(D.irc_xyz[k]);
    if (D.irc_z && D.irc_z[k]) { if (!unpacked[k]) unpacked[k] = inflate(D.irc_z[k]); return unpacked[k]; }
    return null;
  }
  // An element over the whole screen (`is-full`): by the browser where it can, and over the
  // whole window where it cannot (a page inside another, a phone). The figures of the
  // network go there with the panel of the chosen node at their right.
  function setFull(el, on) {
    document.querySelectorAll('.is-full').forEach(function (other) { if (other !== el || !on) other.classList.remove('is-full'); });
    if (on) el.classList.add('is-full');
    document.querySelectorAll('[data-z="full"], button.full').forEach(function (b) { b.textContent = on ? 'Exit full screen' : 'Full screen'; });
    window.dispatchEvent(new Event('resize'));
  }
  function toggleFull(el) {
    if (document.fullscreenElement) { if (document.exitFullscreen) document.exitFullscreen(); return; }
    if (el.classList.contains('is-full')) { setFull(el, false); return; }
    if (!el.requestFullscreen) { setFull(el, true); return; }
    var asked = el.requestFullscreen();
    if (asked && asked.catch) asked.catch(function () { setFull(el, true); });
  }
  document.addEventListener('fullscreenchange', function () {
    var el = document.fullscreenElement;
    if (el) setFull(el, true); else { var was = document.querySelector('.is-full'); if (was) setFull(was, false); }
  });
  document.addEventListener('keydown', function (e) {
    var was = document.querySelector('.is-full');
    if (e.key === 'Escape' && was && !document.fullscreenElement) setFull(was, false);
  });
  function save(name, text, type) {
    var url = URL.createObjectURL(text instanceof Blob ? text : new Blob([text], { type: type || 'text/plain' })), a = document.createElement('a');
    a.href = url; a.download = name; document.body.appendChild(a); a.click(); a.remove();
    setTimeout(function () { URL.revokeObjectURL(url); }, 2000);
  }
  // ---- One ZIP archive of the structures and paths (the .ZIP application note of PKWARE) ----------
  var CRC = new Uint32Array(256);
  for (var cn = 0; cn < 256; cn++) { var cv = cn; for (var ck = 0; ck < 8; ck++) cv = cv & 1 ? 0xEDB88320 ^ (cv >>> 1) : cv >>> 1; CRC[cn] = cv >>> 0; }
  function crc32(bytes) { var c = 0xFFFFFFFF; for (var j = 0; j < bytes.length; j++) c = CRC[(c ^ bytes[j]) & 255] ^ (c >>> 8); return (c ^ 0xFFFFFFFF) >>> 0; }
  function deflated(bytes) {
    if (!window.CompressionStream) return Promise.resolve(null);
    return new Response(new Blob([bytes]).stream().pipeThrough(new CompressionStream('deflate-raw'))).arrayBuffer().then(function (b) { return new Uint8Array(b); }, function () { return null; });
  }
  // `files`: [name, text]; a promise of the archive.
  function zipOf(files) {
    var parts = [], central = [], offset = 0, size = 0, chain = Promise.resolve();
    function words(list) { var n = 0; list.forEach(function (x) { n += x[0]; }); var b = new Uint8Array(n), v = new DataView(b.buffer), p = 0; list.forEach(function (x) { if (x[0] === 2) v.setUint16(p, x[1], true); else v.setUint32(p, x[1], true); p += x[0]; }); return b; }
    files.forEach(function (file) {
      chain = chain.then(function () {
        var name = new TextEncoder().encode(file[0]), data = new TextEncoder().encode(file[1]);
        return deflated(data).then(function (packed) {
          var body = packed && packed.length < data.length ? packed : data;
          var common = [[2, 20], [2, 2048], [2, body === data ? 0 : 8], [2, 0], [2, 33], [4, crc32(data)], [4, body.length], [4, data.length], [2, name.length], [2, 0]];
          parts.push(words([[4, 0x04034B50]].concat(common)), name, body);
          var head = words([[4, 0x02014B50], [2, 20]].concat(common, [[2, 0], [2, 0], [2, 0], [4, 0], [4, offset]]));
          central.push(head, name); size += head.length + name.length;
          offset += 30 + name.length + body.length;
        });
      });
    });
    return chain.then(function () { return new Blob(parts.concat(central, [words([[4, 0x06054B50], [2, 0], [2, 0], [2, files.length], [2, files.length], [4, size], [4, offset], [2, 0]])]), { type: 'application/zip' }); });
  }
  // What the page holds: EQ/, TS/, other/, IRC/, the energies, and a list of what it does not hold.
  function exportFiles() {
    var files = [], missing = [], all = { EQ: '', TS: '' }, nodes = ['label,energy_' + D.unit.replace(/[^A-Za-z]+/g, '_') + (D.g ? ',free_energy' : '') + ',file'], edges = ['saddle,end_1,end_2,path'], wait1 = [], held1 = [], paths = {};
    function add(i, id, tag) {
      var place = i === undefined ? 'other' : i < M ? 'EQ' : isPeak(i) ? 'PP' : D.kind[i] === 1 ? 'TS' : 'other', slot = held1.length;
      var text = modelText(id), file = text ? place + '/' + tag + '.' + EXT : '';
      if (text) { held1.push(null); wait1.push(text.then(function (t) { held1[slot] = [file, t, place]; })); } else missing.push(tag + ' (structure)');
      if (i !== undefined) nodes.push([tag, D.e[i]].concat(D.g ? [G0 && isFinite(G0[i]) ? G0[i] : ''] : [], [file]).join(','));
    }
    for (var i = 0; i < N; i++) add(i, D.id[i], label(i));
    if (D.hs) D.hs.id.forEach(function (id, k) { add(undefined, id, D.hs.tag[k]); });
    for (var k = 0; k < L; k++) {
      var h = held('irc:' + k), file = '';
      if (h) {
        file = 'IRC/' + h.name;
        // A saddle of two links has one path; two paths of one saddle get two names.
        if (paths[file] !== undefined) file = 'IRC/' + h.name.replace(/(\.[a-z]+)$/, '_link' + k + '$1');
        paths[file] = k;
        (function (name, slot) { held1.push(null); wait1.push(ircText(k).then(function (t) { held1[slot] = [name, t, 'IRC']; })); })(file, held1.length);
      } else if (E.irc[k]) missing.push(label(eN[k]) + ' (path)');
      edges.push([label(eN[k]), label(eA[k]), label(eB[k]), file].join(','));
    }
    return Promise.all(wait1).then(function () {
      held1.forEach(function (h) { if (!h) return; files.push([h[0], h[1]]); if (all[h[2]] !== undefined && EXT === 'xyz') all[h[2]] += h[1].replace(/\n*$/, '\n'); });
      if (all.EQ) files.push(['all_EQ.xyz', all.EQ]);
      if (all.TS) files.push(['all_TS.xyz', all.TS]);
      files.push(['nodes.csv', nodes.join('\n') + '\n'], ['edges.csv', edges.join('\n') + '\n']);
      files.push(['README.txt', 'Structures and paths of a network of run_mapper, saved from its report.\n\nEQ/ minima, TS/ transition states, ' + (D.pp ? 'PP/ path peaks that stand for transition states (upper bounds), ' : '') + 'other/ crossing points and other nodes, IRC/ paths.\nnodes.csv: energies in ' + D.unit + ' above the lowest minimum; edges.csv: what each transition state joins.\nThe paths are those of the page (at most 30 frames each): run_mapper --export RUN_DIR writes every\npath in full from the files of the run.\n' + (missing.length ? '\nNot in the page, so not in this archive (' + missing.length + '):\n' + missing.join('\n') + '\n' : '')]);
      return { files: files, missing: missing };
    });
  }
  function exportZip() { return exportFiles().then(function (r) { return zipOf(r.files).then(function (blob) { return { blob: blob, files: r.files, missing: r.missing }; }); }); }
  document.querySelectorAll('[data-export-zip]').forEach(function (b) {
    b.addEventListener('click', function () {
      var said = b.textContent;
      b.disabled = true; b.textContent = 'Packing…';
      exportZip().then(function (r) { save('mapper_structures.zip', r.blob, 'application/zip'); b.textContent = 'Saved: ' + r.files.length + ' files' + (r.missing.length ? ' (' + r.missing.length + ' not in the page: README.txt)' : ''); },
        function (e) { b.textContent = 'Not saved: ' + e.message; }).then(function () { b.disabled = false; setTimeout(function () { b.textContent = said; }, 6000); });
    });
  });
  var eTop = 1e-12;
  for (var i2 = 0; i2 < N; i2++) if (isFinite(D.e[i2]) && D.e[i2] > eTop) eTop = D.e[i2];

  // The state: the chosen node and the path (node and link indices).
  var chosen = M > 0 ? 0 : -1, pathNodes = new Uint8Array(N), pathEdges = new Uint8Array(L), pathList = { nodes: [], edges: [] };
  var figures = [], pagers = [];
  // The surface shown in the figures of a run of several states: -1 all, -2 all in layers,
  // k the state k (PES k + 1), kept between visits.
  var SURF = -1;
  if (D.pes) { var savedSurface = +(stored('mopt-mapper-surface') || '-1'); if (savedSurface >= -2 && savedSurface < D.states.length) SURF = savedSurface; }
  function onSurface(i) { return !D.pes || SURF < 0 || D.pes[i] === SURF || D.pes2[i] === SURF; }
  // What the figures and tables show: the species chosen (SEL, by number; null: all) and one
  // group (GROUP: {kind: 'p', k} the connected stationary points k, {kind: 's', k} the
  // connected species k; null: all). A saddle is shown when both minima of its link are.
  var SEL = null, GROUP = null, NS = D.species ? D.species.length : 0;
  function speciesOf(i) { return D.species_of ? D.species_of[D.id[i]] : undefined; }
  function minimumShown(i) {
    var s = speciesOf(i);
    if (SEL && !(s !== undefined && SEL[s])) return false;
    if (GROUP && GROUP.kind === 'p') return D.component[i] === GROUP.k;
    if (GROUP && GROUP.kind === 's') return s !== undefined && D.species_group[s] === GROUP.k;
    return true;
  }
  function filtered() { return !!(SEL || GROUP); }
  function inSpecies(i) {
    if (!filtered()) return true;
    if (i < M) return minimumShown(i);
    var k = firstLink[i];
    if (k < 0) return !SEL && !!GROUP && GROUP.kind === 'p' && D.component[i] === GROUP.k;
    return minimumShown(eA[k]) && minimumShown(eB[k]);
  }
  // The surfaces of node i (`PES2`, `PES1/PES2` for a crossing point), empty for one state.
  function surfaceOf(i) { return D.pes && D.pes[i] >= 0 ? 'PES' + (D.pes[i] + 1) + (D.pes2[i] >= 0 ? '/PES' + (D.pes2[i] + 1) : '') : ''; }
  function named(i) { var p = surfaceOf(i); return label(i) + (p ? ' <span class="muted">· ' + p + '</span>' : ''); }
  function refresh() {
    document.querySelectorAll('.sel, .on-path').forEach(function (el) { el.classList.remove('sel'); el.classList.remove('on-path'); });
    function on(cls, sel) { document.querySelectorAll(sel).forEach(function (el) { if (!el.classList.contains('chip') && el.tagName !== 'TR') el.classList.add(cls); }); }
    if (chosen >= 0) on('sel', '[data-node="' + D.id[chosen] + '"]');
    pathList.nodes.forEach(function (j) { on('on-path', '[data-node="' + D.id[j] + '"]'); });
    pathList.edges.forEach(function (k) { on('on-path', '[data-edge="' + k + '"]'); });
    if (circleNew) circleNew();
    figures.forEach(function (fig) { fig.schedule(); });
    pagers.forEach(function (p) { p.show(); });
  }
  // Set by the circle of the minima: places them again when the path chosen has changed.
  var circleNew = null;

  // The energy scale (viridis), 32 colours.
  var STOPS = [[0, [68, 1, 84]], [0.25, [59, 82, 139]], [0.5, [33, 145, 140]], [0.75, [94, 201, 98]], [1, [253, 231, 37]]];
  function scale(t) {
    var s = 0;
    while (s < 3 && t > STOPS[s + 1][0]) s++;
    var a = STOPS[s], c = STOPS[s + 1], u = Math.max(0, Math.min(1, (t - a[0]) / (c[0] - a[0])));
    return 'rgb(' + [0, 1, 2].map(function (j) { return Math.round(a[1][j] + u * (c[1][j] - a[1][j])); }).join(',') + ')';
  }
  var COLORS = [];
  for (var b = 0; b < 32; b++) COLORS.push(scale((b + 0.5) / 32));
  var bucket = new Uint8Array(N);
  function buckets() { for (var i3 = 0; i3 < N; i3++) bucket[i3] = isFinite(D.e[i3]) ? Math.max(0, Math.min(31, Math.floor(D.e[i3] / eTop * 32))) : 31; }
  buckets();
  // The colour of every node where the analyses give one (null: by energy): a function of the
  // node, with `legend(ctx, W, H, fg, muted)` drawn in place of the energy scale.
  // LOW: the lowest minimum on the energies shown (EQ0 on the electronic ones), from which the
  // relative energies and the highest points on the way are counted.
  var COLOUR = null, AXIS = 'e', LOW = 0;

  function ticks(lo, hi, n) {
    var span = hi - lo;
    if (!(span > 0)) return { values: [lo], digits: 2 };
    var raw = span / n, p = Math.pow(10, Math.floor(Math.log(raw) / Math.LN10 + 1e-9)), r = raw / p - 1e-9;
    var step = p * (r <= 1 ? 1 : r <= 2 ? 2 : r <= 5 ? 5 : 10), out = [];
    for (var j = Math.ceil(lo / step - 1e-9); j * step <= hi + 1e-9 * step; j++) out.push(j * step);
    return { values: out, digits: Math.max(0, Math.min(8, -Math.floor(Math.log(step) / Math.LN10 + 1e-9))) };
  }

  // A canvas figure of every node at (xs, ys); a graph draws its links straight between minima.
  // `under` draws what lies behind the nodes (with the place on the canvas of a point of the
  // map); `under.skip(k)` leaves out the straight line of a link it draws itself.
  function Figure(wrap, xs, ys, graph, names, under) {
    var canvas = document.createElement('canvas'), tip = document.createElement('div'), bar = document.createElement('div');
    canvas.tabIndex = 0; canvas.setAttribute('role', 'img');
    canvas.setAttribute('aria-label', graph === 'circle' ? 'The minima on a circle with their links as chords' : graph ? 'The network as a graph of its minima and links' : 'Map of the network');
    tip.className = 'tip'; tip.hidden = true; bar.className = 'zoombar';
    bar.innerHTML = '<button type="button" data-z="in" aria-label="Zoom in">+</button><button type="button" data-z="out" aria-label="Zoom out">−</button><button type="button" data-z="fit">Fit</button><button type="button" data-z="full">Full screen</button>';
    wrap.appendChild(canvas); wrap.appendChild(tip); wrap.appendChild(bar);
    var ctx = canvas.getContext('2d'), has, idx, groups, x0, x1, y0, y1, many, labelsUpTo = 80;
    var W = 0, H = 0, s = 1, ox = 0, oy = 0, sFit = 1, pending = false, hsAt = [], bx = xs, by = ys;
    // The places of the surfaces in layers: each figure scaled into a band of its own, PES1 at
    // the bottom, a crossing point between the bands of its two states.
    var BAND = 0.6, WIDE = 1.6;
    function layered(nx, ny) {
      var lx = [], ly = [], a0 = Infinity, a1 = -Infinity, b0 = Infinity, b1 = -Infinity;
      for (var j = 0; j < N; j++) {
        if (nx[j] === null || ny[j] === null || !isFinite(nx[j]) || !isFinite(ny[j])) continue;
        a0 = Math.min(a0, nx[j]); a1 = Math.max(a1, nx[j]); b0 = Math.min(b0, ny[j]); b1 = Math.max(b1, ny[j]);
      }
      var w = Math.max(a1 - a0, 1e-9), h = Math.max(b1 - b0, 1e-9);
      for (var k = 0; k < N; k++) {
        if (nx[k] === null || ny[k] === null || !isFinite(nx[k]) || !isFinite(ny[k]) || D.pes[k] < 0) { lx.push(null); ly.push(null); continue; }
        lx.push((nx[k] - a0) / w * WIDE);
        var y = (ny[k] - b0) / h * BAND;
        ly.push(D.pes2[k] >= 0 ? (D.pes[k] + D.pes2[k] + BAND) / 2 : D.pes[k] + y);
      }
      return [lx, ly];
    }
    // The places of the nodes (other axes of the map are loaded the same way), on the surface
    // chosen.
    function load(nx, ny, nn) {
      bx = nx; by = ny; names = nn || names;
      if (D.pes && SURF === -2) { var l = layered(nx, ny); xs = l[0]; ys = l[1]; } else { xs = nx; ys = ny; }
      has = new Uint8Array(N); idx = []; groups = [];
      x0 = Infinity; x1 = -Infinity; y0 = Infinity; y1 = -Infinity;
      for (var b = 0; b < 64; b++) groups.push([]);
      for (var i = 0; i < N; i++) {
        if (xs[i] === null || ys[i] === null || !isFinite(xs[i]) || !isFinite(ys[i]) || !onSurface(i) || !inSpecies(i)) continue;
        has[i] = 1; idx.push(i); groups[bucket[i] + (i < M ? 0 : 32)].push(i);
        x0 = Math.min(x0, xs[i]); x1 = Math.max(x1, xs[i]); y0 = Math.min(y0, ys[i]); y1 = Math.max(y1, ys[i]);
      }
      many = idx.length > 3000;
      if (W) fit();
    }
    // In the graph a minimum can be dragged; its saddles keep their place relative to the middle
    // of their two minima.
    var offsets = {};
    function middle(t) {
      var k = firstLink[t];
      return k < 0 ? null : [(xs[eA[k]] + xs[eB[k]]) / 2, (ys[eA[k]] + ys[eB[k]]) / 2];
    }
    if (graph === true) for (var t0 = M; t0 < N; t0++) { var m0 = middle(t0); if (m0) offsets[t0] = [xs[t0] - m0[0], ys[t0] - m0[1]]; }
    function moveMinimum(i, x, y) {
      xs[i] = x; ys[i] = y;
      (linksOf[i] || []).forEach(function (k) {
        var t = eN[k], m = middle(t);
        if (m && offsets[t]) { xs[t] = m[0] + offsets[t][0]; ys[t] = m[1] + offsets[t][1]; }
      });
    }
    function fit() {
      x0 = Infinity; x1 = -Infinity; y0 = Infinity; y1 = -Infinity;
      idx.forEach(function (i) { x0 = Math.min(x0, xs[i]); x1 = Math.max(x1, xs[i]); y0 = Math.min(y0, ys[i]); y1 = Math.max(y1, ys[i]); });
      // In layers every band and its name are in view.
      if (D.pes && SURF === -2) { x0 = Math.min(x0, -0.3); x1 = Math.max(x1, WIDE); y0 = Math.min(y0, -0.05); y1 = Math.max(y1, D.states.length - 1 + BAND + 0.05); }
      var pad = 30, right = 64, sx = (W - pad - right) / Math.max(x1 - x0, 1e-9), sy = (H - 2 * pad) / Math.max(y1 - y0, 1e-9);
      s = sFit = Math.min(sx, sy);
      ox = pad + (W - pad - right - s * (x1 - x0)) / 2 - s * x0;
      oy = pad + (H - 2 * pad - s * (y1 - y0)) / 2 + s * y1;
    }
    load(xs, ys, names);
    function size() {
      // Over the whole screen the figure has the height of its column, beside the panel of
      // the chosen node.
      var host = wrap.closest('.is-full'), w = wrap.clientWidth;
      if (!w || wrap.offsetParent === null) return false;
      var h = host ? host.firstElementChild.clientHeight : Math.round(Math.max(300, Math.min(w * 0.72, window.innerHeight - 190)));
      if (wrap.style.height !== h + 'px') wrap.style.height = h + 'px';
      var dpr = window.devicePixelRatio || 1;
      if (w !== W || h !== H) {
        W = w; H = h; canvas.width = Math.round(w * dpr); canvas.height = Math.round(h * dpr);
        canvas.style.width = w + 'px'; canvas.style.height = h + 'px'; fit();
      }
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
      return true;
    }
    function X(i) { return ox + s * xs[i]; }
    function Y(i) { return oy - s * ys[i]; }
    function linkPath(k) {
      var a = eA[k], c = eB[k], t = eN[k];
      if (!has[a] || !has[c]) {
        // One surface of several: a crossing point leads to the minimum of this surface.
        if (D.pes && has[t] && (has[a] || has[c])) { var shownEnd = has[a] ? a : c; ctx.moveTo(X(t), Y(t)); ctx.lineTo(X(shownEnd), Y(shownEnd)); }
        return;
      }
      // Through the saddle: in the graph, parallel links of one pair bend apart.
      if (has[t]) { ctx.moveTo(X(a), Y(a)); ctx.lineTo(X(t), Y(t)); ctx.lineTo(X(c), Y(c)); }
      else if (graph) { ctx.moveTo(X(a), Y(a)); ctx.lineTo(X(c), Y(c)); }
    }
    function shape(i, r) {
      var x = X(i), y = Y(i);
      if (x < -r || x > W + r || y < -r || y > H + r) return;
      if (i < M) { ctx.moveTo(x + r, y); ctx.arc(x, y, r, 0, 2 * Math.PI); }
      else if (D.kind[i] >= 2) { ctx.moveTo(x, y - r); ctx.lineTo(x + r, y + 0.8 * r); ctx.lineTo(x - r, y + 0.8 * r); ctx.closePath(); }
      else { ctx.moveTo(x, y - r); ctx.lineTo(x + r, y); ctx.lineTo(x, y + r); ctx.lineTo(x - r, y); ctx.closePath(); }
    }
    function axes(muted, line) {
      ctx.font = '10px system-ui, sans-serif'; ctx.fillStyle = muted; ctx.strokeStyle = line; ctx.lineWidth = 1;
      var tx = ticks(-ox / s, (W - ox) / s, 7), ty = ticks((oy - H) / s, oy / s, 6);
      ctx.beginPath();
      tx.values.forEach(function (v) { var x = ox + s * v; ctx.moveTo(x, 0); ctx.lineTo(x, H); });
      ty.values.forEach(function (v) { var y = oy - s * v; ctx.moveTo(0, y); ctx.lineTo(W, y); });
      ctx.stroke();
      ctx.textAlign = 'center'; ctx.textBaseline = 'bottom';
      tx.values.forEach(function (v) { ctx.fillText(v.toFixed(tx.digits), ox + s * v, H - 3); });
      ctx.textAlign = 'left'; ctx.textBaseline = 'middle';
      ty.values.forEach(function (v) { var y = oy - s * v; if (y > 40) ctx.fillText(v.toFixed(ty.digits), 4, y); });
      ctx.textAlign = 'center'; ctx.textBaseline = 'top'; ctx.fillText(names[0] + ' →, ' + names[1] + ' ↑' + (names.length > 2 ? names[2] : (D.variables ? '' : ' (Å amu½)')), (W - 64) / 2, 6);
    }
    function colorBar(fg, muted) {
      var x = W - 46, top = 30, bottom = Math.min(H - 30, top + 240);
      var g = ctx.createLinearGradient(0, bottom, 0, top);
      STOPS.forEach(function (st) { g.addColorStop(st[0], scale(st[0])); });
      ctx.fillStyle = g; ctx.fillRect(x, top, 10, bottom - top);
      ctx.strokeStyle = muted; ctx.lineWidth = 1; ctx.strokeRect(x, top, 10, bottom - top);
      ctx.fillStyle = fg; ctx.font = '10px system-ui, sans-serif'; ctx.textAlign = 'left'; ctx.textBaseline = 'middle';
      var t = ticks(0, eTop, 4);
      t.values.forEach(function (v) { ctx.fillText(v.toFixed(t.digits), x + 14, bottom - (bottom - top) * v / eTop); });
      ctx.textAlign = 'center'; ctx.textBaseline = 'bottom'; ctx.fillText(unit, x + 5, top - 4);
    }
    function draw() {
      pending = false;
      if (!size()) return;
      var bg = css('--viewer-bg', '#ffffff'), fg = css('--fg', '#111111'), muted = css('--muted', '#666666');
      var line = css('--line', 'rgba(0,0,0,.1)'), amber = css('--s-amber', '#d97706'), red = css('--s-red', '#dc2626'), accent = css('--accent', '#0a7cff');
      ctx.globalAlpha = 1; ctx.fillStyle = bg; ctx.fillRect(0, 0, W, H);
      if (under) under(ctx, function (x, y) { return [ox + s * x, oy - s * y]; }, s);
      if (D.pes && SURF === -2) {
        ctx.save(); ctx.font = '11px system-ui, sans-serif'; ctx.textAlign = 'right'; ctx.textBaseline = 'middle';
        for (var band = 0; band < D.states.length; band++) {
          var top = oy - s * (band + BAND + 0.04), bottom = oy - s * (band - 0.04);
          ctx.fillStyle = muted; ctx.globalAlpha = 0.08; ctx.fillRect(ox - s * 0.03, top, s * (WIDE + 0.06), bottom - top);
          ctx.globalAlpha = 0.5; ctx.strokeStyle = muted; ctx.lineWidth = 1; ctx.strokeRect(ox - s * 0.03, top, s * (WIDE + 0.06), bottom - top);
          ctx.globalAlpha = 1; ctx.fillStyle = muted; ctx.fillText('PES' + (band + 1), ox - s * 0.05, oy - s * (band + BAND / 2));
        }
        ctx.restore();
      } else if (!graph) axes(muted, line);
      var grow = Math.min(2.5, Math.sqrt(s / sFit)), r = (many ? 2.2 : idx.length > 600 ? 3.4 : 5.2) * grow;
      ctx.lineWidth = 1; ctx.strokeStyle = muted; ctx.globalAlpha = many ? 0.22 : 0.5;
      ctx.beginPath();
      for (var k = 0; k < L; k++) if (!(under && under.skip && under.skip(k))) linkPath(k);
      ctx.stroke();
      ctx.globalAlpha = 1;
      // The saddle points of higher order: a square above what their descents reach, joined
      // to it by dashed lines (one kept without descents: beside the node whose job found it,
      // joined by a dotted line).
      hsAt = [];
      if (D.hs && D.hs.id.length) {
        ctx.save(); ctx.strokeStyle = muted; ctx.lineWidth = 1;
        var beside = {};
        for (var hk = 0; hk < D.hs.id.length; hk++) {
          var to = D.hs.to[hk], sx = 0, sy = 0, cnt = 0;
          to.forEach(function (j) { if (has[j]) { sx += X(j); sy += Y(j); cnt++; } });
          if (!cnt) { hsAt.push(null); continue; }
          var down = !D.hs.down || D.hs.down[hk], hx = sx / cnt, hy = sy / cnt - 4 * r - 8;
          if (!down) {
            var key = to.join(','), nth = beside[key] = (beside[key] || 0) + 1;
            hx += (3 * r + 6) * nth; hy = sy / cnt - (3 * r + 6) * nth;
          }
          hsAt.push([hx, hy]);
          ctx.setLineDash(down ? [4, 3] : [1, 3]);
          ctx.beginPath();
          to.forEach(function (j) { if (has[j]) { ctx.moveTo(hx, hy); ctx.lineTo(X(j), Y(j)); } });
          ctx.stroke();
        }
        ctx.setLineDash([]);
        ctx.font = '10px system-ui, sans-serif'; ctx.textAlign = 'left'; ctx.textBaseline = 'bottom';
        hsAt.forEach(function (p, hk2) {
          if (!p) return;
          var q = 1.1 * r;
          ctx.fillStyle = scale(Math.max(0, Math.min(1, D.hs.e[hk2] / eTop)));
          ctx.fillRect(p[0] - q, p[1] - q, 2 * q, 2 * q);
          ctx.strokeStyle = fg; ctx.lineWidth = 0.8; ctx.strokeRect(p[0] - q, p[1] - q, 2 * q, 2 * q);
          ctx.fillStyle = fg; ctx.fillText(D.hs.tag[hk2], p[0] + q + 2, p[1] - q);
        });
        ctx.restore();
      }
      // The colours: by energy, or those the analyses give (clusters, metastable sets, ...).
      if (COLOUR) {
        var byColour = {}, colourOrder = [];
        idx.forEach(function (i) { var c = COLOUR(i) || '#9ca3af'; if (!byColour[c]) { byColour[c] = []; colourOrder.push(c); } byColour[c].push(i); });
        colourOrder.forEach(function (c) {
          ctx.beginPath();
          byColour[c].forEach(function (i) { shape(i, i < M ? r : 0.85 * r); });
          ctx.fillStyle = c; ctx.fill();
          if (!many) { ctx.globalAlpha = 0.6; ctx.strokeStyle = fg; ctx.lineWidth = 0.8; ctx.stroke(); ctx.globalAlpha = 1; }
        });
      } else {
        for (var b = 0; b < 64; b++) {
          if (!groups[b].length) continue;
          var size_ = b < 32 ? r : 0.85 * r;
          ctx.beginPath();
          groups[b].forEach(function (i) { shape(i, size_); });
          ctx.fillStyle = COLORS[b % 32]; ctx.fill();
          if (!many) { ctx.globalAlpha = 0.6; ctx.strokeStyle = fg; ctx.lineWidth = 0.8; ctx.stroke(); ctx.globalAlpha = 1; }
        }
      }
      if (M > 0 && has[0]) { ctx.strokeStyle = accent; ctx.lineWidth = 2; ctx.beginPath(); ctx.arc(X(0), Y(0), r + 4, 0, 2 * Math.PI); ctx.stroke(); }
      if (pathList.edges.length) {
        ctx.strokeStyle = amber; ctx.lineWidth = 3; ctx.beginPath();
        pathList.edges.forEach(linkPath); ctx.stroke();
        ctx.lineWidth = 2.5; ctx.beginPath();
        pathList.nodes.forEach(function (i) { if (has[i]) { ctx.moveTo(X(i) + r + 2, Y(i)); ctx.arc(X(i), Y(i), r + 2, 0, 2 * Math.PI); } });
        ctx.stroke();
      }
      if (chosen >= 0 && has[chosen]) { ctx.strokeStyle = red; ctx.lineWidth = 2.5; ctx.beginPath(); ctx.arc(X(chosen), Y(chosen), r + 5, 0, 2 * Math.PI); ctx.stroke(); }
      // Labels of the minima in view, when there are few enough.
      var seen = [];
      for (var i = 0; i < M && seen.length <= labelsUpTo; i++) {
        if (has[i]) { var x = X(i), y = Y(i); if (x > 0 && x < W - 60 && y > 0 && y < H) seen.push(i); }
      }
      // Crossing points (triangles) get an outline of their own, apart from the transition
      // states (diamonds).
      ctx.save(); ctx.strokeStyle = css('--s-magenta', '#c026d3'); ctx.lineWidth = 1.6; ctx.beginPath();
      idx.forEach(function (i) { if (i >= M && D.kind[i] >= 2) shape(i, 1.35 * r); });
      ctx.stroke(); ctx.restore();
      if (seen.length <= labelsUpTo) {
        ctx.font = '10px system-ui, sans-serif'; ctx.textAlign = 'left'; ctx.textBaseline = 'bottom'; ctx.fillStyle = fg;
        // The box of every label (the text ends at its bottom); boxes that overlap are pushed
        // apart up and down a few times, and a label moved far is joined to its node.
        var boxes = seen.map(function (i) { return { i: i, x: X(i) + r + 2, y: Y(i) - r, w: ctx.measureText(label(i)).width, h: 11, dy: 0 }; });
        for (var pass = 0; pass < 6; pass++) {
          var pushed = false;
          for (var p1 = 0; p1 < boxes.length; p1++) {
            for (var p2 = p1 + 1; p2 < boxes.length; p2++) {
              var u = boxes[p1], v = boxes[p2], uy = u.y + u.dy, vy = v.y + v.dy;
              // (Not `ox`, `oy`: a `var` of draw() would hide the offsets of the figure from
              // the whole function, also from what is drawn behind the nodes before this.)
              var overX = Math.min(u.x + u.w, v.x + v.w) - Math.max(u.x, v.x), overY = Math.min(uy, vy) - Math.max(uy - u.h, vy - v.h);
              if (overX > 0 && overY > 0) { var half = overY / 2 + 0.5, up = uy < vy || (uy === vy && p1 < p2) ? -1 : 1; u.dy += up * half; v.dy -= up * half; pushed = true; }
            }
          }
          if (!pushed) break;
        }
        ctx.save(); ctx.strokeStyle = muted; ctx.lineWidth = 0.6; ctx.globalAlpha = 0.7; ctx.beginPath();
        boxes.forEach(function (bx) { if (Math.abs(bx.dy) > 4) { ctx.moveTo(X(bx.i), Y(bx.i)); ctx.lineTo(bx.x, bx.y + bx.dy - bx.h / 2); } });
        ctx.stroke(); ctx.restore();
        boxes.forEach(function (bx) { ctx.fillText(label(bx.i), bx.x, bx.y + bx.dy); });
      }
      if (!COLOUR) colorBar(fg, muted);
      else if (COLOUR.legend) COLOUR.legend(ctx, W, H, fg, muted);
    }
    function schedule() { if (!pending) { pending = true; requestAnimationFrame(draw); } }
    // The square of a saddle point of higher order under the pointer (its index in D.hs).
    function nearestSquare(mx, my) {
      var best = -1, bd = 100;
      hsAt.forEach(function (p, k) {
        if (!p) return;
        var dx = p[0] - mx, dy = p[1] - my, d = dx * dx + dy * dy;
        if (d < bd) { bd = d; best = k; }
      });
      return best;
    }
    // The square of the distance of (px, py) from the line between two points.
    function fromLine(px, py, x1, y1, x2, y2) {
      var dx = x2 - x1, dy = y2 - y1, len = dx * dx + dy * dy;
      var u = len > 0 ? Math.max(0, Math.min(1, ((px - x1) * dx + (py - y1) * dy) / len)) : 0;
      var ex = x1 + u * dx - px, ey = y1 + u * dy - py;
      return ex * ex + ey * ey;
    }
    function nearest(mx, my) {
      var best = -1, bd = 196;
      for (var j = 0; j < idx.length; j++) {
        var i = idx[j], dx = X(i) - mx, dy = Y(i) - my, d = dx * dx + dy * dy;
        if (d < bd || (d === bd && i < M)) { bd = d; best = i; }
      }
      if (best >= 0) return best;
      // No node there: a link under the pointer stands for its transition state or crossing
      // point.
      var bl = 30;
      for (var k = 0; k < L; k++) {
        var a = eA[k], c = eB[k], t = eN[k];
        if (!has[t] || (under && under.skip && under.skip(k))) continue;
        var ends = has[a] && has[c] ? [a, c] : (D.pes && (has[a] || has[c]) ? [has[a] ? a : c] : []);
        for (var q = 0; q < ends.length; q++) {
          var dl = fromLine(mx, my, X(t), Y(t), X(ends[q]), Y(ends[q]));
          if (dl < bl) { bl = dl; best = t; }
        }
      }
      return best;
    }
    // The tooltip beside the pointer, kept inside the figure by its own width.
    function showTip(p) {
      tip.hidden = false;
      tip.style.left = Math.max(0, Math.min(W - tip.offsetWidth - 4, p[0] + 14)) + 'px';
      tip.style.top = Math.max(0, p[1] - 30) + 'px';
    }
    function zoomAt(mx, my, z) { ox = mx - (mx - ox) * z; oy = my - (my - oy) * z; s *= z; schedule(); }
    function point(e) { var rect = canvas.getBoundingClientRect(); return [e.clientX - rect.left, e.clientY - rect.top]; }
    var drag = null, moved = false, held = -1;
    canvas.addEventListener('pointerdown', function (e) {
      drag = [e.clientX, e.clientY]; moved = false; canvas.setPointerCapture(e.pointerId);
      var p = point(e), i = nearest(p[0], p[1]);
      held = graph === true && i >= 0 && i < M ? i : -1;
    });
    canvas.addEventListener('pointermove', function (e) {
      var p = point(e);
      if (drag) {
        var dx = e.clientX - drag[0], dy = e.clientY - drag[1];
        if (Math.abs(dx) + Math.abs(dy) > 3) moved = true;
        if (moved) {
          if (held >= 0) moveMinimum(held, (p[0] - ox) / s, (oy - p[1]) / s);
          else { ox += dx; oy += dy; }
          drag = [e.clientX, e.clientY]; tip.hidden = true; schedule();
        }
        return;
      }
      var sq = nearestSquare(p[0], p[1]);
      if (sq >= 0) {
        var im = D.hs.imag ? D.hs.imag[sq] : [];
        canvas.style.cursor = 'pointer';
        tip.textContent = D.hs.tag[sq] + ' · ' + f(D.hs.e[sq]) + ' ' + unit + ' · ' + (im.length ? im.length + ' imaginary: ' + im.map(wave).join(', ') : 'imaginary modes unknown');
        showTip(p);
        return;
      }
      var i = nearest(p[0], p[1]);
      if (i < 0) { tip.hidden = true; canvas.style.cursor = 'grab'; return; }
      canvas.style.cursor = 'pointer';
      tip.textContent = label(i) + (surfaceOf(i) ? ' · ' + surfaceOf(i) : '') + ' · ' + f(D.e[i]) + ' ' + unit + (i < M ? ' · ' + pct(D.pop[i]) + (D.boltz ? ' (' + (D.pop_label || '') + ')' : '') : '');
      showTip(p);
    });
    canvas.addEventListener('pointerup', function (e) {
      var was = drag; drag = null; held = -1;
      if (was && !moved) {
        var p = point(e), sq = nearestSquare(p[0], p[1]);
        if (sq >= 0) {
          // A saddle point of higher order: in the panel, as a node.
          higher(sq, false);
          return;
        }
        var i = nearest(p[0], p[1]); if (i >= 0) select(i, false);
      }
    });
    canvas.addEventListener('pointerleave', function () { tip.hidden = true; });
    canvas.addEventListener('wheel', function (e) {
      // Over the whole screen the wheel zooms without a key: nothing else is to scroll.
      if (!e.ctrlKey && !e.metaKey && !wrap.closest('.is-full')) return;
      e.preventDefault(); var p = point(e); zoomAt(p[0], p[1], e.deltaY < 0 ? 1.2 : 1 / 1.2);
    }, { passive: false });
    canvas.addEventListener('dblclick', function () { fit(); schedule(); });
    canvas.addEventListener('keydown', function (e) {
      var step = 40, done = true;
      if (e.key === '+' || e.key === '=') zoomAt(W / 2, H / 2, 1.3);
      else if (e.key === '-') zoomAt(W / 2, H / 2, 1 / 1.3);
      else if (e.key === '0') { fit(); schedule(); }
      else if (e.key === 'ArrowLeft') { ox += step; schedule(); }
      else if (e.key === 'ArrowRight') { ox -= step; schedule(); }
      else if (e.key === 'ArrowUp') { oy += step; schedule(); }
      else if (e.key === 'ArrowDown') { oy -= step; schedule(); }
      else done = false;
      if (done) e.preventDefault();
    });
    bar.addEventListener('click', function (e) {
      var z = e.target.closest && e.target.closest('[data-z]');
      if (!z) return;
      if (z.dataset.z === 'full') { toggleFull(wrap.closest('.explore') || wrap); return; }
      if (z.dataset.z === 'fit') { fit(); schedule(); } else zoomAt(W / 2, H / 2, z.dataset.z === 'in' ? 1.5 : 1 / 1.5);
    });
    if (window.ResizeObserver) new ResizeObserver(schedule).observe(wrap);
    window.addEventListener('resize', schedule);
    document.addEventListener('fullscreenchange', schedule);
    return { schedule: schedule, load: function (nx, ny, nn) { load(nx, ny, nn); schedule(); }, surface: function () { load(bx, by); if (W) fit(); schedule(); }, focus: function (i) {
      if (!has[i] || !size()) return;
      var x = X(i), y = Y(i);
      if (x < 40 || x > W - 80 || y < 40 || y > H - 40) { ox += W / 2 - x; oy += H / 2 - y; }
      schedule();
    } };
  }
  var mapWrap = document.querySelector('[data-canvas="map"]'), graphWrap = document.querySelector('[data-canvas="graph"]');
  if (mapWrap && D.pc && D.pc.length) {
    // Any two principal coordinates: two cannot follow a wide network, the others show more.
    var axes = [0, Math.min(1, D.pc.length - 1)];
    var saved = (stored('mopt-mapper-axes') || '').split(',').map(Number);
    if (saved.length === 2 && saved.every(function (a) { return a >= 0 && a < D.pc.length; }) && saved[0] !== saved[1]) axes = saved;
    var axisName = function (a) { return D.map_axes ? String(D.variables[a]) : 'PCo' + (a + 1); };
    var axisNames = function () { return [axisName(axes[0]), axisName(axes[1])]; };
    // Plain variables: the surface itself behind the nodes (two variables), and the IRC paths.
    var behind = null;
    if (D.map_axes) {
      behind = function (ctx, P, sc) {
        var g = D.surface;
        if (g && axes[0] === 0 && axes[1] === 1) {
          var dx = (g.x[1] - g.x[0]) / (g.nx - 1), dy = (g.y[1] - g.y[0]) / (g.ny - 1);
          ctx.globalAlpha = 0.5;
          for (var j = 0; j < g.ny; j++) {
            for (var i = 0; i < g.nx; i++) {
              var v = g.e[j * g.nx + i];
              if (v === null || !isFinite(v) || v > eTop) continue;
              var c = P(g.x[0] + (i - 0.5) * dx, g.y[0] + (j + 0.5) * dy);
              ctx.fillStyle = scale(Math.max(0, v) / eTop);
              ctx.fillRect(c[0], c[1], sc * dx + 1, sc * dy + 1);
            }
          }
          ctx.globalAlpha = 1;
        }
        ctx.strokeStyle = css('--fg', '#111111'); ctx.lineWidth = 1.5; ctx.globalAlpha = 0.75;
        for (var k = 0; k < L; k++) {
          var pts = ircPath(k);
          if (!pts) continue;
          ctx.beginPath();
          pts.forEach(function (v, n) { var c = P(v[axes[0]], v[axes[1]]); if (n) ctx.lineTo(c[0], c[1]); else ctx.moveTo(c[0], c[1]); });
          ctx.stroke();
        }
        ctx.globalAlpha = 1;
      };
      behind.skip = function (k) { return !!ircPath(k); };
    }
    var mapFigure = Figure(mapWrap, D.pc[axes[0]], D.pc[axes[1]], false, axisNames(), behind);
    figures.push(mapFigure);
    var landmarks = String(D.map_method).indexOf('landmark') === 0 ? ' (of the landmarks)' : '';
    var quality = function () {
      var two = D.pc_share[axes[0]] + (axes[1] !== axes[0] ? D.pc_share[axes[1]] : 0);
      var warn = document.querySelector('[data-map-warning]');
      if (!warn) return;
      warn.hidden = two >= 0.5;
      warn.textContent = 'The two axes shown hold only ' + (100 * two).toFixed(0) + ' % of the spread of the distances' + landmarks + ': structures far apart can lie close on this map. Other axes, or the graph (which shows the links whatever the distances), show what this map cannot.';
    };
    document.querySelectorAll('[data-axis]').forEach(function (sel) {
      var n = +sel.dataset.axis;
      D.pc.forEach(function (_, a) { sel.appendChild(new Option(axisName(a) + ' (' + (100 * D.pc_share[a]).toFixed(0) + ' %)', String(a))); });
      sel.value = String(axes[n]);
      sel.addEventListener('change', function () {
        axes[n] = +sel.value;
        mapFigure.load(D.pc[axes[0]], D.pc[axes[1]], axisNames());
        store('mopt-mapper-axes', axes.join(','));
        quality();
      });
    });
    quality();
  }
  var graphFigure = graphWrap ? Figure(graphWrap, D.gx, D.gy, true, ['', '']) : null;
  if (graphFigure) figures.push(graphFigure);
  // The minima on a circle, every link a chord through its saddle. With a path chosen its
  // minima are on the upper half in their order, the start at the left and the end at the
  // right, and the others on the lower half, each under the minimum of the path it is
  // joined to in the fewest steps; without one they follow round the circle in the order of
  // their steps from the lowest minimum shown.
  var circleWrap = document.querySelector('[data-canvas="circle"]');
  // One circle of all the minima shown, or a circle per species (its conformers round it),
  // the circles of the species round a ring: `circleRings` has what is drawn behind the
  // nodes, [x, y, radius, name] of every circle.
  var CIRCLES = stored('mopt-mapper-circles') === 'species' ? 'species' : 'one', circleRings = [];
  // The minima `members` from `start` on in the order of their steps over the links between
  // them; those that nothing joins to it follow.
  function inSteps(members, start) {
    var inside = {}, order = [start], seen = {};
    members.forEach(function (j) { inside[j] = 1; });
    seen[start] = 1;
    for (var head = 0; head < order.length; head++) {
      var here = order[head];
      (linksOf[here] || []).forEach(function (k) {
        var j = eA[k] === here ? eB[k] : (eB[k] === here ? eA[k] : -1);
        if (j < 0 || j >= M || !inside[j] || seen[j]) return;
        seen[j] = 1; order.push(j);
      });
    }
    members.forEach(function (j) { if (!seen[j]) order.push(j); });
    return order;
  }
  function saddlesBetween(xs, ys) {
    // A saddle at the middle of the line of its two minima; those of one pair apart.
    var pairs = {};
    for (var t = M; t < N; t++) {
      var k = firstLink[t];
      if (k < 0 || xs[eA[k]] === null || xs[eB[k]] === null) continue;
      var a = eA[k], b = eB[k], key = Math.min(a, b) + ':' + Math.max(a, b), m = pairs[key] = (pairs[key] || 0) + 1;
      if (a === b) { xs[t] = xs[a] * 0.9; ys[t] = ys[a] * 0.9; continue; }
      var mx = (xs[a] + xs[b]) / 2, my = (ys[a] + ys[b]) / 2, off = 0.03 * (m - 1) * (m % 2 ? 1 : -1);
      xs[t] = mx + off * (ys[b] - ys[a]); ys[t] = my - off * (xs[b] - xs[a]);
    }
  }
  function speciesCircles(xs, ys, shown) {
    var groups = [];
    D.species.forEach(function (_, k) {
      var members = shown.filter(function (j) { return D.species_of[D.id[j]] === k; });
      if (members.length) groups.push({ k: k, members: members });
    });
    var S = groups.length, most = 1;
    groups.forEach(function (g) { most = Math.max(most, g.members.length); });
    var base = S > 1 ? 0.85 * Math.sin(Math.PI / S) : 1;
    groups.forEach(function (g, n) {
      var angle = Math.PI - 2 * Math.PI * n / S, cx = S > 1 ? Math.cos(angle) : 0, cy = S > 1 ? Math.sin(angle) : 0;
      var r = g.members.length > 1 ? base * Math.max(0.25, Math.sqrt(g.members.length / most)) : 0;
      var order = inSteps(g.members, g.members[0]);
      // The first conformer of a circle looks towards the middle of the ring.
      order.forEach(function (j, m) {
        var phi = angle + Math.PI + 2 * Math.PI * m / order.length;
        xs[j] = cx + r * Math.cos(phi); ys[j] = cy + r * Math.sin(phi);
      });
      circleRings.push([cx, cy, Math.max(r, 0.04), 'S' + (g.k + 1)]);
    });
  }
  function circlePlaces() {
    var xs = [], ys = [], shown = [], isShown = new Uint8Array(N);
    circleRings = [];
    for (var q = 0; q < N; q++) { xs.push(null); ys.push(null); }
    for (var i = 0; i < M; i++) if (onSurface(i) && inSpecies(i)) { shown.push(i); isShown[i] = 1; }
    if (!shown.length) return [xs, ys];
    if (CIRCLES === 'species' && onlySpecies() < 0 && D.species && D.species.length > 1) {
      speciesCircles(xs, ys, shown);
      saddlesBetween(xs, ys);
      return [xs, ys];
    }
    circleRings.push([0, 0, 1, '']);
    var taken = {}, upper = pathList.nodes.filter(function (j) {
      if (j >= M || !isShown[j] || taken[j]) return false;
      taken[j] = 1; return true;
    });
    var sources = upper.length >= 2 ? upper : [shown[0]];
    var depth = new Int32Array(N).fill(-1), source = new Int32Array(N).fill(-1), queue = [];
    sources.forEach(function (j, n) { depth[j] = 0; source[j] = n; queue.push(j); });
    for (var head = 0; head < queue.length; head++) {
      var at0 = queue[head];
      (linksOf[at0] || []).forEach(function (k) {
        var j = eA[k] === at0 ? eB[k] : (eB[k] === at0 ? eA[k] : -1);
        if (j < 0 || j >= M || !isShown[j] || depth[j] >= 0) return;
        depth[j] = depth[at0] + 1; source[j] = source[at0]; queue.push(j);
      });
    }
    var rest = shown.filter(function (j) { return depth[j] !== 0; });
    rest.sort(function (a, b) {
      var sa = source[a] < 0 ? 1e9 : source[a], sb = source[b] < 0 ? 1e9 : source[b];
      return sa - sb || depth[a] - depth[b] || a - b;
    });
    function put(j, angle) { xs[j] = Math.cos(angle); ys[j] = Math.sin(angle); }
    if (upper.length >= 2) {
      upper.forEach(function (j, n) { put(j, Math.PI * (1 - n / (upper.length - 1))); });
      rest.forEach(function (j, n) { put(j, Math.PI * (1 + (n + 1) / (rest.length + 1))); });
    } else {
      var all = [sources[0]].concat(rest);
      all.forEach(function (j, n) { put(j, Math.PI - 2 * Math.PI * n / all.length); });
    }
    saddlesBetween(xs, ys);
    return [xs, ys];
  }
  if (circleWrap) {
    var ring = function (ctx, P, sc) {
      ctx.save(); ctx.strokeStyle = css('--line-strong', '#888888'); ctx.lineWidth = 1;
      ctx.fillStyle = css('--fg', '#111111'); ctx.font = '600 12px system-ui, sans-serif'; ctx.textAlign = 'center'; ctx.textBaseline = 'bottom';
      circleRings.forEach(function (g) {
        var c = P(g[0], g[1]);
        ctx.globalAlpha = 0.35; ctx.beginPath(); ctx.arc(c[0], c[1], sc * g[2], 0, 2 * Math.PI); ctx.stroke();
        if (g[3]) { ctx.globalAlpha = 0.9; ctx.fillText(g[3], c[0], c[1] - sc * g[2] - 4); }
      });
      ctx.restore();
    };
    var circleStart = circlePlaces(), circleFigure = Figure(circleWrap, circleStart[0], circleStart[1], 'circle', ['', ''], ring);
    var circleKey = '';
    var placeCircle = function () { var c = circlePlaces(); circleFigure.load(c[0], c[1]); drawCircleLegend(); };
    circleNew = function () {
      var key = pathList.nodes.join(',');
      if (key !== circleKey) { circleKey = key; placeCircle(); }
    };
    figures.push({ schedule: circleFigure.schedule, focus: circleFigure.focus, surface: placeCircle });
    var modeButtons = document.querySelectorAll('[data-circle-mode]');
    var pressMode = function () { modeButtons.forEach(function (b) { b.setAttribute('aria-pressed', String(b.dataset.circleMode === CIRCLES)); }); };
    modeButtons.forEach(function (b) {
      b.addEventListener('click', function () { CIRCLES = b.dataset.circleMode; store('mopt-mapper-circles', CIRCLES); pressMode(); placeCircle(); });
    });
    pressMode();
  }
  // The species shown: all, or the conformers of one (the buttons of the table of the
  // species); the list of the species chooses any of them.
  var applyFilter = function () {};
  function showSpecies(k) {
    if (k < 0) SEL = null; else { SEL = {}; SEL[k] = 1; }
    GROUP = null; touched = true;
    applyFilter();
  }
  // The select of the species above the figures: all, or one alone ("several" while the list
  // has another choice).
  var speciesSelect = document.querySelector('[data-species-select]');
  function syncSpeciesSelect() {
    if (!speciesSelect) return;
    var alone = SEL ? Object.keys(SEL) : [];
    speciesSelect.value = !SEL ? '-1' : (alone.length === 1 ? alone[0] : '-2');
  }
  if (speciesSelect) speciesSelect.addEventListener('change', function () { if (+speciesSelect.value >= -1) showSpecies(+speciesSelect.value); });
  // The legend of the circle: a button per species with conformers shown in the figure (in the
  // group chosen, on the surface shown), pressed while the species is shown; a click shows or
  // hides it, the others as they are.
  var circleLegend = document.querySelector('[data-circle-legend]');
  function drawCircleLegend() {
    if (!circleLegend || !spMembers) return;
    var html = '<span class="seg-label">Species in the figure</span>', listed = 0, onSurf = [];
    for (var i = 0; i < M; i++) { var s = speciesOf(i); if (s !== undefined && onSurface(i)) onSurf[s] = 1; }
    for (var k = 0; k < NS; k++) {
      if (!onSurf[k]) continue;
      if (GROUP && !(GROUP.kind === 's' ? D.species_group[k] === GROUP.k : spMembers[k].some(function (j) { return D.component[j] === GROUP.k; }))) continue;
      if (++listed > 60) { html += '<span class="note">and more: the list of “Show” has them all</span>'; break; }
      html += '<button type="button" class="chip" data-circle-species="' + k + '" aria-pressed="' + String(picked(k)) + '" title="' + esc(D.species[k]) + ' · ' + spMembers[k].length + ' conformer(s) · lowest ' + f(spLow[k]) + ' ' + unitText + ' · ' + pct(spPop[k]) + '">S' + (k + 1) + ' <span class="muted">×' + spMembers[k].length + '</span></button>';
    }
    if (SEL) html += '<button type="button" class="dl" data-circle-species="-1">Show all</button>';
    circleLegend.innerHTML = html;
    circleLegend.hidden = listed < 2 && !SEL;
  }
  if (circleLegend) circleLegend.addEventListener('click', function (e) {
    var b = e.target.closest && e.target.closest('[data-circle-species]');
    if (!b) return;
    var k = +b.dataset.circleSpecies;
    if (k < 0) { SEL = null; touched = true; applyFilter(); return; }
    var next = {};
    for (var q = 0; q < NS; q++) if (picked(q)) next[q] = 1;
    if (next[k]) delete next[k]; else next[k] = 1;
    setSel(next);
  });
  document.querySelectorAll('[data-full]').forEach(function (b) {
    b.addEventListener('click', function (ev) { ev.stopPropagation(); toggleFull(b.parentNode); });
  });
  // The graph of the species: a node is dragged to another place, and the edges of its species
  // (their lines and the numbers at their middles) follow. A drag does not choose the node.
  document.querySelectorAll('svg.species-graph').forEach(function (svg) {
    var held = null, wasDragged = false;
    function at(ev) {
      var m = svg.getScreenCTM();
      if (!m) return null;
      var p = svg.createSVGPoint();
      p.x = ev.clientX; p.y = ev.clientY;
      return p.matrixTransform(m.inverse());
    }
    function place(g, x, y) {
      var circle = g.querySelector('circle'), cy = +circle.getAttribute('cy');
      g.querySelectorAll('text').forEach(function (t) {
        t.setAttribute('x', x.toFixed(1)); t.setAttribute('y', (+t.getAttribute('y') + y - cy).toFixed(1));
      });
      circle.setAttribute('cx', x.toFixed(1)); circle.setAttribute('cy', y.toFixed(1));
      var k = g.dataset.s;
      svg.querySelectorAll('g.species-edge').forEach(function (e) {
        var line = e.querySelector('line'), label = e.querySelector('text');
        if (!line || (e.dataset.a !== k && e.dataset.b !== k)) return;
        if (e.dataset.a === k) { line.setAttribute('x1', x.toFixed(1)); line.setAttribute('y1', y.toFixed(1)); }
        if (e.dataset.b === k) { line.setAttribute('x2', x.toFixed(1)); line.setAttribute('y2', y.toFixed(1)); }
        if (label) {
          label.setAttribute('x', ((+line.getAttribute('x1') + +line.getAttribute('x2')) / 2).toFixed(1));
          label.setAttribute('y', ((+line.getAttribute('y1') + +line.getAttribute('y2')) / 2 - 4).toFixed(1));
        }
      });
    }
    // A drag that starts on a node moves the node; one that starts anywhere else moves the
    // view (the part of the figure that is shown). The wheel zooms about the pointer with Ctrl,
    // and without it where the figure is over the whole screen; a double click shows all again.
    var whole = svg.getAttribute('viewBox');
    function shown() { var b = svg.viewBox.baseVal; return [b.x, b.y, b.width, b.height]; }
    function show(b) { svg.setAttribute('viewBox', b.map(function (v) { return v.toFixed(2); }).join(' ')); }
    svg.addEventListener('pointerdown', function (ev) {
      if (ev.target.closest && ev.target.closest('button')) return;
      var g = ev.target.closest && ev.target.closest('g.species-node');
      var p = at(ev);
      if (!p) return;
      if (g) {
        var circle = g.querySelector('circle');
        held = { g: g, dx: +circle.getAttribute('cx') - p.x, dy: +circle.getAttribute('cy') - p.y, x: ev.clientX, y: ev.clientY, moved: false };
      } else {
        held = { box: shown(), x: ev.clientX, y: ev.clientY, moved: false };
      }
    });
    window.addEventListener('pointermove', function (ev) {
      if (!held) return;
      if (!held.moved && Math.abs(ev.clientX - held.x) + Math.abs(ev.clientY - held.y) <= 3) return;
      held.moved = true;
      if (held.g) {
        var p = at(ev);
        if (!p) return;
        held.g.classList.add('dragged');
        place(held.g, p.x + held.dx, p.y + held.dy);
      } else {
        // The view follows the pointer: the same length on the screen is the same length of
        // the figure (the figure keeps its shape inside the element).
        var r = svg.getBoundingClientRect(), b = held.box;
        var unit = Math.max(b[2] / Math.max(1, r.width), b[3] / Math.max(1, r.height));
        show([b[0] - (ev.clientX - held.x) * unit, b[1] - (ev.clientY - held.y) * unit, b[2], b[3]]);
      }
      ev.preventDefault();
    });
    function release() {
      if (!held) return;
      if (held.g) held.g.classList.remove('dragged');
      wasDragged = held.moved; held = null;
      // The click that ends a drag comes right after: it is not a choice of a node.
      if (wasDragged) setTimeout(function () { wasDragged = false; }, 0);
    }
    // (On the window: the pointer may leave the figure while it is held.)
    window.addEventListener('pointerup', release);
    window.addEventListener('pointercancel', release);
    svg.addEventListener('click', function (ev) { if (wasDragged) { ev.stopPropagation(); ev.preventDefault(); wasDragged = false; } }, true);
    svg.addEventListener('wheel', function (ev) {
      if (!ev.ctrlKey && !ev.metaKey && !svg.closest('.is-full')) return;
      var p = at(ev);
      if (!p) return;
      ev.preventDefault();
      var b = shown(), z = ev.deltaY < 0 ? 1 / 1.2 : 1.2;
      show([p.x - (p.x - b[0]) * z, p.y - (p.y - b[1]) * z, b[2] * z, b[3] * z]);
    }, { passive: false });
    svg.addEventListener('dblclick', function (ev) {
      if (ev.target.closest && ev.target.closest('g.species-node, g.species-edge')) return;
      svg.setAttribute('viewBox', whole);
    });
  });
  // The surface bar of a run of several states: one surface, all, or all in layers.
  var surfBar = document.querySelector('[data-surface-bar]');
  if (surfBar && D.pes) {
    var pressSurface = function () {
      surfBar.querySelectorAll('[data-surface]').forEach(function (b) { b.setAttribute('aria-pressed', +b.dataset.surface === SURF ? 'true' : 'false'); });
    };
    surfBar.addEventListener('click', function (e) {
      var b = e.target.closest && e.target.closest('[data-surface]');
      if (!b) return;
      SURF = +b.dataset.surface; store('mopt-mapper-surface', String(SURF)); pressSurface();
      figures.forEach(function (fig) { if (fig.surface) fig.surface(); });
    });
    pressSurface();
  }
  // Redraw on a change of the theme (the viewer script sets it).
  document.querySelectorAll('[data-theme-choice]').forEach(function (btn) { btn.addEventListener('click', function () { figures.forEach(function (fig) { fig.schedule(); }); }); });
  if (window.matchMedia) {
    var mq = window.matchMedia('(prefers-color-scheme: dark)');
    var redraw = function () { figures.forEach(function (fig) { fig.schedule(); }); };
    if (mq.addEventListener) mq.addEventListener('change', redraw); else if (mq.addListener) mq.addListener(redraw);
  }

  // One figure at a time.
  var choices = document.querySelectorAll('[data-view-choice]');
  function showView(name) {
    var found = false;
    document.querySelectorAll('[data-view]').forEach(function (p) {
      var on = p.dataset.view === name; p.classList.toggle('active', on); if (on) found = true;
    });
    if (!found) return false;
    choices.forEach(function (b) { b.setAttribute('aria-pressed', String(b.dataset.viewChoice === name)); });
    store('mopt-mapper-view', name);
    figures.forEach(function (fig) { fig.schedule(); });
    onView(name);
    return true;
  }
  // Set by the focus view and the state in the address.
  var onView = function () {}, touched = false;
  choices.forEach(function (b) { b.addEventListener('click', function () { touched = true; showView(b.dataset.viewChoice); }); });
  if (!showView(stored('mopt-mapper-view') || 'map') && choices.length) showView(choices[0].dataset.viewChoice);

  // A chart of energies: series of [x, energy] points, marks with names.
  function chart(series, marks, xTitle) {
    var w = 620, h = 250, Lm = 64, R = 16, T = 22, B = 42, pw = w - Lm - R, ph = h - T - B;
    var x0 = Infinity, x1 = -Infinity, y0 = Infinity, y1 = -Infinity;
    series.forEach(function (sr) { sr.points.forEach(function (p) {
      x0 = Math.min(x0, p[0]); x1 = Math.max(x1, p[0]); y0 = Math.min(y0, p[1]); y1 = Math.max(y1, p[1]);
    }); });
    marks.forEach(function (m) { if (isFinite(m.e)) { y0 = Math.min(y0, m.e); y1 = Math.max(y1, m.e); } });
    if (!(x1 > x0)) return '';
    var pad = 0.08 * Math.max(y1 - y0, 1e-9); y0 -= pad; y1 += 2 * pad;
    function X(v) { return (Lm + pw * (v - x0) / (x1 - x0)).toFixed(1); }
    function Y(v) { return (T + ph * (1 - (v - y0) / (y1 - y0))).toFixed(1); }
    var svg = '<svg class="netfig profile" viewBox="0 0 ' + w + ' ' + h + '" role="img" aria-label="Energy profile" xmlns="http://www.w3.org/2000/svg">';
    var ty = ticks(y0, y1, 5);
    ty.values.forEach(function (v) {
      svg += '<line class="grid" x1="' + Lm + '" x2="' + (Lm + pw) + '" y1="' + Y(v) + '" y2="' + Y(v) + '"/><text class="tick" x="' + (Lm - 5) + '" y="' + (+Y(v) + 3.5) + '" text-anchor="end">' + v.toFixed(ty.digits) + '</text>';
    });
    var tx = ticks(x0, x1, 6);
    tx.values.forEach(function (v) {
      svg += '<text class="tick" x="' + X(v) + '" y="' + (T + ph + 14) + '" text-anchor="middle">' + v.toFixed(tx.digits) + '</text>';
    });
    svg += '<text class="axis-title" transform="translate(14 ' + (T + ph / 2) + ') rotate(-90)" text-anchor="middle">Relative energy (' + esc(unit) + ')</text>';
    svg += '<text class="axis-title" x="' + (Lm + pw / 2) + '" y="' + (h - 6) + '" text-anchor="middle">' + xTitle + '</text>';
    series.forEach(function (sr) {
      svg += '<polyline class="curve' + (sr.dashed ? ' guess' : '') + '" points="' + sr.points.map(function (p) { return X(p[0]) + ',' + Y(p[1]); }).join(' ') + '"/>';
    });
    marks.forEach(function (m) {
      if (!isFinite(m.e)) return;
      // A free energy beside the curve of the electronic energies: a level at its place.
      if (m.level) svg += '<line class="level" x1="' + (+X(m.s) - 11) + '" x2="' + (+X(m.s) + 11) + '" y1="' + Y(m.e) + '" y2="' + Y(m.e) + '" style="stroke:currentColor;stroke-width:2"/>';
      else svg += '<circle class="end" cx="' + X(m.s) + '" cy="' + Y(m.e) + '" r="3.5"/>';
      if (m.text) svg += '<text class="lbl" x="' + X(m.s) + '" y="' + (+Y(m.e) - 7) + '" text-anchor="middle">' + esc(m.text) + '</text>';
    });
    return svg + '</svg>';
  }
  var ARC = 'IRC arc length (amu<tspan baseline-shift="super" font-size="8">1/2</tspan> Bohr)';

  // The chosen node.
  var box = document.getElementById('details');
  var NAMES = ['minimum', 'transition state', 'crossing point (MECP)', 'conical intersection (MECI)'];
  function kindName(i) { return seamTag(i) ? 'saddle point on the seam (' + KIND[D.kind[i]] + ' type)' : NAMES[D.kind[i]]; }
  function fact(name, value) { return '<dt>' + name + '</dt><dd>' + value + '</dd>'; }
  // The structure `model` of a node in `slot`: a viewer, or the values of plain variables.
  function showModel(slot, model, name) {
    if (D.variables) {
      // A point of plain variables: its values.
      var fr = model ? frames(model)[0] : null;
      slot.innerHTML = fr ? '<div class="table-wrap"><table class="variables"><thead><tr><th>variable</th><th>value</th></tr></thead><tbody>' +
        fr.names.map(function (n, q) { return '<tr><td>' + esc(n) + '</td><td>' + fr.values[q].toFixed(8) + '</td></tr>'; }).join('') + '</tbody></table></div>'
        : '<p class="note">Its values are not in this page (-report_opt structures=N puts more in).</p>';
    } else if (model && window.moptViewer) {
      var fig = document.createElement('figure'), el = document.createElement('div');
      fig.className = 'viewer-box'; el.className = 'viewer';
      fig.appendChild(el); slot.appendChild(fig);
      window.moptViewer.setup(el, { xyz: model, name: name, animate: false });
    } else {
      slot.innerHTML = '<p class="note">Its structure is not in this page (-report_opt structures=N puts more in).</p>';
    }
  }
  // An end of a descent from a saddle point of higher order (a node id, -1: none): a node of
  // the figures, another saddle point of higher order, or a node that is not shown.
  function descentEnd(id) {
    if (id < 0) return '—';
    if (at[id] !== undefined) return chip(at[id]);
    var name = D.hs.names && D.hs.names[id] ? D.hs.names[id] : 'node ' + id;
    return D.hs.id.indexOf(id) >= 0 ? '<button type="button" class="chip" data-node="' + id + '">' + esc(name) + '</button>' : esc(name) + ' (not shown)';
  }
  // The panel of the saddle point of higher order `hk` (its index in D.hs): what the panel of
  // a node has, and the ends of the descents along its unstable modes.
  function higher(hk, jump) {
    var id = D.hs.id[hk], tag = D.hs.tag[hk], im = D.hs.imag ? D.hs.imag[hk] : [];
    box.querySelectorAll('.viewer').forEach(function (old) { if (old.moptViewer) old.moptViewer.remove(); });
    var html = '<h3>' + esc(tag) + ' <span class="pill">saddle point of order ' + (D.hs.order ? D.hs.order[hk] : im.length) + '</span></h3><dl class="facts">';
    html += fact('Energy', f(D.hs.e[hk]) + ' ' + esc(unit) + (M > 0 ? ' above ' + esc(label(0)) + (AXIS === 'g' ? ' (electronic energies)' : '') : ''));
    if (D.hs.abs) html += fact(D.variables ? 'Value of the objective' : 'Energy (Hartree)', D.hs.abs[hk].toFixed(8));
    html += fact('Imaginary modes (cm⁻¹)', im.length ? im.length + ': ' + im.map(wave).join(', ') : 'not known');
    if (D.hs.job) html += fact('Found by', D.hs.job[hk] < 0 ? 'an input structure' : 'job ' + D.hs.job[hk]);
    html += fact('Structure', inPage(id) ? get('node:' + id, esc(tag) + '.' + EXT) + ' (in this page)' : 'not in this page (-report_opt structure_packed_atoms=N puts more in)');
    html += '</dl>';
    var ds = D.hs.desc ? D.hs.desc[hk] : [];
    if (ds.length) {
      html += '<h4>Descents along its unstable modes (+ / −)</h4><ul class="links">';
      ds.forEach(function (d1) { html += '<li>mode ' + (d1[0] + 1) + ': ' + descentEnd(d1[1]) + ' / ' + descentEnd(d1[2]) + '</li>'; });
      html += '</ul>';
    } else {
      html += '<p class="note">No descents from it: it is kept as it was found (-map_opt higher_saddles=on follows its unstable modes).</p>';
    }
    html += '<p class="note">Not a state of the kinetics: the flux of the transition state whose IRC reached it is divided among what lies below it.</p><div class="viewer-slot"></div>';
    box.innerHTML = html;
    showNode(box.querySelector('.viewer-slot'), id, tag);
    if (jump) box.scrollIntoView({ behavior: still() ? 'auto' : 'smooth', block: 'start' });
  }
  function details(i) {
    var id = D.id[i];
    box.querySelectorAll('.viewer').forEach(function (old) { if (old.moptViewer) old.moptViewer.remove(); });
    var html = '<h3>' + esc(label(i)) + ' <span class="pill">' + kindName(i) + '</span></h3><dl class="facts">';
    html += fact(AXIS === 'g' ? 'Free energy' : 'Energy', f(D.e[i]) + ' ' + esc(unit) + (i === LOW && M > 0 ? ' (the lowest minimum)' : (M > 0 ? ' above ' + esc(label(LOW)) : '')));
    html += fact(D.variables ? 'Value of the objective' : 'Energy (Hartree)', D.abs[i].toFixed(8));
    if (D.g && D.g[i] !== null && isFinite(D.g[i])) {
      html += fact('Free energy' + (FREE_T ? ' (' + FREE_T + ' K)' : ''), f(D.g[i]) + ' ' + esc(unit) + ' above the lowest of the minima shown');
      if (D.s && D.free_conditions && D.s[i] !== null) html += fact('Entropy (' + D.free_conditions.temperature + ' K)', (D.s[i] * (unit === 'eV' || unit === 'Hartree' ? 1e6 : 1e3)).toFixed(2) + ' ' + esc({ 'kcal/mol': 'cal/(mol K)', 'kJ/mol': 'J/(mol K)', eV: 'µeV/K', Hartree: 'µHartree/K' }[unit] || '10⁻³ ' + unit + '/K'));
    }
    if (i < M) {
      // The population shown with its source; beside that of a kinetics the Boltzmann one.
      html += fact('Population (' + esc(D.pop_label || ('Boltzmann, T = ' + D.temperature + ' K')) + ')', pct(D.pop[i]) + (D.boltz ? '' : ' (' + (D.free ? 'free energies' : 'energies') + ' of the minima shown)'));
      if (D.boltz) html += fact('Population (' + esc(D.boltz_label) + ')', pct(D.boltz[i]) + ' (' + (D.free ? 'free energies' : 'energies') + ' of the minima shown)');
      if (i !== LOW) html += fact('Highest point on the way from ' + esc(label(LOW)), D.reach[i] !== null ? f(D.reach[i]) + ' ' + esc(unit) : 'nothing shown joins them');
      html += fact('Jobs from it', String(D.visits[i]));
    }
    if (D.pes && D.pes[i] >= 0) html += fact(D.pes2[i] >= 0 ? 'Surfaces' : 'Surface', esc(D.states[D.pes[i]]) + (D.pes2[i] >= 0 ? '<br>' + esc(D.states[D.pes2[i]]) : ''));
    if (D.imag && D.imag[id]) html += fact('Imaginary modes (cm⁻¹)', D.imag[id].length + ': ' + D.imag[id].map(wave).join(', '));
    else if (i >= M && D.kind[i] === 1) html += fact('Imaginary modes (cm⁻¹)', '1');
    if (D.freq[id]) html += fact('Lowest wavenumbers (cm⁻¹)', D.freq[id].map(wave).join(', '));
    if (D.followed && D.followed[id]) html += fact('Followed states here', D.followed[id].map(function (p) { return 'state ' + p[0] + ': excited state ' + (p[1] + 1) + ' in the order of the energies'; }).join('<br>'));
    if (D.species_of && D.species_of[id] !== undefined) html += fact('Species', 'S' + (D.species_of[id] + 1) + ' · <code>' + esc(D.species[D.species_of[id]]) + '</code>');
    html += fact('Found by', D.job[i] < 0 ? 'an input structure' : 'job ' + D.job[i]);
    if (D.excluded[id]) html += fact('Not explored', esc(D.excluded[id]));
    html += fact('Structure', inPage(id) ? get('node:' + id, esc(label(i)) + '.' + EXT) + ' (in this page)' : 'not in this page (-report_opt structure_packed_atoms=N puts more in)');
    html += '</dl>';
    var ks = (linksOf[i] || []).slice().sort(function (p, q) { return E.top[p] - E.top[q]; });
    var own = ks.filter(function (k) { return eN[k] === i; }), through = ks.filter(function (k) { return eN[k] !== i; });
    var most = 30;
    if (own.length) {
      html += '<h4>Between</h4><ul class="links">';
      own.slice(0, most).forEach(function (k) {
        html += '<li>' + chip(eA[k]) + ' ⇄ ' + chip(eB[k]) + ' · barriers ' + f(E.b0[k]) + ' and ' + f(E.b1[k]) + ' ' + esc(unit) + (E.wave[k] !== null ? ' · ' + wave(E.wave[k]) + ' cm⁻¹' : '') + '</li>';
      });
      html += '</ul>';
    }
    if (through.length) {
      html += '<h4>Links (' + through.length + ')</h4><ul class="links">';
      through.slice(0, most).forEach(function (k) {
        var here = eA[k] === i ? 0 : 1, other = here === 0 ? eB[k] : eA[k];
        html += '<li>' + chip(eN[k]) + ' to ' + (other === i ? 'itself' : chip(other)) + ' · barrier ' + f(here === 0 ? E.b0[k] : E.b1[k]) + ' ' + esc(unit) + '</li>';
      });
      html += '</ul>';
      if (through.length > most) html += '<p class="more">The ' + most + ' lowest of ' + through.length + '.</p>';
    }
    html += '<div class="viewer-slot"></div>';
    var k0 = own.length ? own[0] : -1, p = k0 >= 0 ? profile(k0) : [];
    // On the free energies a point without one (a crossing point: not a stationary point, no
    // vibrations) has no height on the chart.
    if (p.length > 1 && !isFinite(AXIS === 'g' ? E0.top[k0] : E.top[k0])) html += '<p class="note">' + esc(label(i)) + ' has no energy for the chart of its path.</p>';
    else if (p.length > 1) {
      // The energies along an IRC are electronic, and so are its marks (also on the free energies).
      html += '<h4>' + (D.kind[i] >= 2 ? 'Energy along the meta-IRC of each state' : 'Energy along the IRC') + (AXIS === 'g' ? ' (electronic energy)' : '') + '</h4>' + chart([{ points: p }], [
        { s: p[0][0], e: p[0][1], text: label(eA[k0]) }, { s: 0, e: AXIS === 'g' ? E0.top[k0] : E.top[k0], text: label(i) },
        { s: p[p.length - 1][0], e: p[p.length - 1][1], text: label(eB[k0]) }], ARC);
    }
    if (k0 >= 0 && D.irc_xyz[k0] && D.variables) html += '<p class="note">The IRC path is drawn on the map' + (D.map_axes ? '' : ' (with up to four variables)') + '.</p>';
    else if (k0 >= 0 && (D.irc_xyz[k0] || (D.irc_z && D.irc_z[k0]))) html += '<h4>' + (D.kind[i] >= 2 ? 'The path between the two minima through the crossing point (animated)' : 'The IRC path') + '</h4><div class="irc-slot"></div>';
    else if (k0 >= 0 && E.irc[k0]) html += '<p class="note">The structures along the ' + (D.kind[i] >= 2 ? 'path between the two minima' : 'IRC') + ' are not in this page (-report_opt irc_lines=N puts more in).</p>';
    if (i < M && i !== LOW) html += '<p><button type="button" class="dl" data-path-to="' + i + '">Lowest-barrier path from ' + esc(label(LOW)) + '</button></p>';
    box.innerHTML = html;
    showNode(box.querySelector('.viewer-slot'), id, label(i));
    var ircSlot = box.querySelector('.irc-slot');
    if (ircSlot && window.moptViewer) {
      var f2 = document.createElement('figure'), v2 = document.createElement('div');
      f2.className = 'viewer-box'; v2.className = 'viewer';
      f2.appendChild(v2); ircSlot.appendChild(f2);
      // The path of a crossing point plays from the minimum of its first state through the
      // crossing point to the minimum of its second state.
      ircText(k0).then(function (text) {
        if (chosen !== i || !v2.isConnected) return;
        // Shown in one orientation (every frame laid on the one before it).
        var shown = D.variables ? text : xyzText(inOneFrame(xyzFrames(text)));
        window.moptViewer.setup(v2, { xyz: shown, name: label(i) + (D.kind[i] >= 2 ? '_path' : '_irc'), animate: D.kind[i] >= 2, captions: D.kind[i] >= 2 });
      }, function (e) { ircSlot.innerHTML = '<p class="warn">' + esc(e.message) + '</p>'; });
    }
  }
  function select(i, jump) {
    if (i < 0 || i >= N) return;
    chosen = i;
    details(i);
    figures.forEach(function (fig) { fig.focus(i); });
    refresh();
    if (jump) box.scrollIntoView({ behavior: still() ? 'auto' : 'smooth', block: 'start' });
  }

  // The structures along the path chosen as one file: the start, then for every step the
  // frames of its IRC (turned round where the step goes against it) and the minimum it ends
  // at. Every piece is laid on the frame before it (the best rotation and translation), since
  // the paths of different jobs are in different frames.
  var lastPath = null;
  function xyzFrames(text) {
    var out = [], lines = String(text || '').split('\n'), j = 0;
    while (j < lines.length) {
      var n = parseInt(lines[j], 10);
      if (!(n > 0)) { j++; continue; }
      var atoms = [];
      for (var q = 0; q < n; q++) {
        var w = (lines[j + 2 + q] || '').trim().split(/\s+/);
        atoms.push([w[0], +w[1], +w[2], +w[3]]);
      }
      out.push({ comment: lines[j + 1] || '', atoms: atoms });
      j += 2 + n;
    }
    return out;
  }
  // The rotation (a 3 x 3 matrix by rows) and the two centres that lay the atoms `p` on the
  // atoms `q` with the least squared distances (Horn 1987: the largest eigenvector of a
  // symmetric 4 x 4 matrix, here by power iteration).
  function superpose(p, q) {
    var n = Math.min(p.length, q.length), cp = [0, 0, 0], cq = [0, 0, 0], S = [[0, 0, 0], [0, 0, 0], [0, 0, 0]];
    if (!n) return null;
    for (var i = 0; i < n; i++) for (var c = 0; c < 3; c++) { cp[c] += p[i][c + 1] / n; cq[c] += q[i][c + 1] / n; }
    for (var i2 = 0; i2 < n; i2++) for (var a = 0; a < 3; a++) for (var b = 0; b < 3; b++) S[a][b] += (p[i2][a + 1] - cp[a]) * (q[i2][b + 1] - cq[b]);
    var K = [
      [S[0][0] + S[1][1] + S[2][2], S[1][2] - S[2][1], S[2][0] - S[0][2], S[0][1] - S[1][0]],
      [S[1][2] - S[2][1], S[0][0] - S[1][1] - S[2][2], S[0][1] + S[1][0], S[2][0] + S[0][2]],
      [S[2][0] - S[0][2], S[0][1] + S[1][0], -S[0][0] + S[1][1] - S[2][2], S[1][2] + S[2][1]],
      [S[0][1] - S[1][0], S[2][0] + S[0][2], S[1][2] + S[2][1], -S[0][0] - S[1][1] + S[2][2]]
    ];
    var shift = 0;
    K.forEach(function (row) { row.forEach(function (v) { shift += Math.abs(v); }); });
    var v = [1, 0, 0, 0];
    for (var it = 0; it < 500; it++) {
      var u = [0, 0, 0, 0], norm = 0;
      for (var r = 0; r < 4; r++) { for (var s2 = 0; s2 < 4; s2++) u[r] += K[r][s2] * v[s2]; u[r] += shift * v[r]; }
      u.forEach(function (x) { norm += x * x; });
      norm = Math.sqrt(norm);
      if (!(norm > 0)) break;
      v = u.map(function (x) { return x / norm; });
    }
    var w0 = v[0], x = v[1], y = v[2], z = v[3];
    var R = [
      [w0 * w0 + x * x - y * y - z * z, 2 * (x * y - w0 * z), 2 * (x * z + w0 * y)],
      [2 * (x * y + w0 * z), w0 * w0 - x * x + y * y - z * z, 2 * (y * z - w0 * x)],
      [2 * (x * z - w0 * y), 2 * (y * z + w0 * x), w0 * w0 - x * x - y * y + z * z]
    ];
    return { R: R, from: cp, to: cq };
  }
  function moved(fit, atoms) {
    return atoms.map(function (at1) {
      var d = [at1[1] - fit.from[0], at1[2] - fit.from[1], at1[3] - fit.from[2]];
      return [at1[0]].concat([0, 1, 2].map(function (c) { return fit.R[c][0] * d[0] + fit.R[c][1] * d[1] + fit.R[c][2] * d[2] + fit.to[c]; }));
    });
  }
  function apart(p, q) {
    var s = 0;
    for (var i = 0; i < p.length; i++) for (var c = 1; c < 4; c++) s += (p[i][c] - q[i][c]) * (p[i][c] - q[i][c]);
    return Math.sqrt(s / Math.max(1, p.length));
  }
  // The frames of one path, each laid on the one before it (a rotation and a translation):
  // the frames of a path file are not all in one orientation (the transition state of an IRC
  // file is the structure of its node, the sides are as the IRC ran).
  function inOneFrame(frames) {
    for (var k = 1; k < frames.length; k++) {
      // Not in a periodic cell, whose frames share the cell.
      if (frames[k].atoms.length !== frames[k - 1].atoms.length || /Lattice=/i.test(frames[k].comment)) continue;
      var fit = superpose(frames[k].atoms, frames[k - 1].atoms);
      if (fit) frames[k].atoms = moved(fit, frames[k].atoms);
    }
    return frames;
  }
  function xyzText(frames) {
    return frames.map(function (fr) {
      return fr.atoms.length + '\n' + fr.comment + '\n' + fr.atoms.map(function (at1) { return at1[0] + ' ' + at1[1].toFixed(5) + ' ' + at1[2].toFixed(5) + ' ' + at1[3].toFixed(5); }).join('\n') + '\n';
    }).join('');
  }
  // How the atoms `p` are laid on the atoms `q` when atoms that are equivalent may have changed
  // places (two jobs can number them differently). Two structures of one minimum differ by a
  // rotation, a translation, and a permutation of equivalent atoms; the numbers alone say
  // nothing about which atom is which. The atoms are coloured by their element and their bonds
  // (Weisfeiler and Leman: the colours of an atom's neighbours are taken in as many times as both
  // structures agree), identical molecules are assigned to each other first and the atoms of
  // a colour then within each pair, by the Hungarian method on the squared distances, and the
  // superposition (Kabsch, Horn) and the assignment are repeated while the distance falls. The
  // search starts from the order of the numbers and from the 24 rotations that map the
  // principal axes of the one structure onto those of the other, so that an assignment that
  // is wrong from the start is left. `order[b]` is the atom of `p` at the place of atom `b` of
  // `q`.
  function bondedPairs(atoms) {
    var rad = (window.moptViewer && window.moptViewer.radius) || {}, n = atoms.length, adj = [];
    for (var i = 0; i < n; i++) adj.push([]);
    for (var a = 0; a < n; a++) for (var b = 0; b < a; b++) {
      var r = 1.3 * ((rad[atoms[a][0]] || 1.1) + (rad[atoms[b][0]] || 1.1));
      var dx = atoms[a][1] - atoms[b][1], dy = atoms[a][2] - atoms[b][2], dz = atoms[a][3] - atoms[b][3];
      if (dx * dx + dy * dy + dz * dz < r * r) { adj[a].push(b); adj[b].push(a); }
    }
    return adj;
  }
  // The molecules (connected atoms) of a bond list, as lists of atoms.
  function moleculesOf(adj) {
    var seen = [], out = [];
    for (var i = 0; i < adj.length; i++) {
      if (seen[i]) continue;
      var list = [i], k = 0;
      seen[i] = true;
      while (k < list.length) {
        adj[list[k++]].forEach(function (j) { if (!seen[j]) { seen[j] = true; list.push(j); } });
      }
      out.push(list.sort(function (x, y) { return x - y; }));
    }
    return out;
  }
  // The colours of the atoms of two structures in one set of names: elements first, then the
  // colours of the neighbours, as long as both structures have the same number of every colour.
  function jointColours(p, q, adjP, adjQ) {
    var names = {}, next = 1;
    function name(key) { return names[key] || (names[key] = next++); }
    function tally(c) { var t = {}; c.forEach(function (v) { t[v] = (t[v] || 0) + 1; }); return Object.keys(t).sort().map(function (k) { return k + ':' + t[k]; }).join(','); }
    var cp = p.map(function (at) { return name('e' + at[0]); }), cq = q.map(function (at) { return name('e' + at[0]); });
    if (tally(cp) !== tally(cq)) return null;
    for (var round = 0; round < p.length; round++) {
      names = {};
      var np = p.map(function (at, i) { return name(cp[i] + '(' + adjP[i].map(function (j) { return cp[j]; }).sort(function (x, y) { return x - y; }).join(',') + ')'); });
      var nq = q.map(function (at, i) { return name(cq[i] + '(' + adjQ[i].map(function (j) { return cq[j]; }).sort(function (x, y) { return x - y; }).join(',') + ')'); });
      if (tally(np) !== tally(nq)) break;
      var before = {}, after = {};
      cp.concat(cq).forEach(function (v) { before[v] = 1; });
      np.concat(nq).forEach(function (v) { after[v] = 1; });
      cp = np; cq = nq;
      if (Object.keys(after).length === Object.keys(before).length) break;
    }
    return { p: cp, q: cq };
  }
  // The assignment of least cost (Hungarian, O(n^3)): the column of every row.
  function hungarian(cost) {
    var n = cost.length, u = new Float64Array(n + 1), v = new Float64Array(n + 1), p = new Int32Array(n + 1), way = new Int32Array(n + 1);
    for (var i = 1; i <= n; i++) {
      p[0] = i;
      var j0 = 0, minv = new Float64Array(n + 1).fill(Infinity), used = new Uint8Array(n + 1);
      do {
        used[j0] = 1;
        var i0 = p[j0], delta = Infinity, j1 = 0;
        for (var j = 1; j <= n; j++) {
          if (used[j]) continue;
          var cur = cost[i0 - 1][j - 1] - u[i0] - v[j];
          if (cur < minv[j]) { minv[j] = cur; way[j] = j0; }
          if (minv[j] < delta) { delta = minv[j]; j1 = j; }
        }
        for (var j2 = 0; j2 <= n; j2++) { if (used[j2]) { u[p[j2]] += delta; v[j2] -= delta; } else minv[j2] -= delta; }
        j0 = j1;
      } while (p[j0] !== 0);
      do { var j3 = way[j0]; p[j0] = p[j3]; j0 = j3; } while (j0);
    }
    var col = new Int32Array(n);
    for (var k = 1; k <= n; k++) if (p[k] > 0) col[p[k] - 1] = k - 1;
    return col;
  }
  // The axes of a structure (its three principal directions as rows of a rotation matrix).
  function principalAxes(atoms) {
    var n = atoms.length, c = [0, 0, 0], m = [[0, 0, 0], [0, 0, 0], [0, 0, 0]];
    atoms.forEach(function (at) { for (var k = 0; k < 3; k++) c[k] += at[k + 1] / n; });
    atoms.forEach(function (at) { for (var i = 0; i < 3; i++) for (var j = 0; j < 3; j++) m[i][j] += (at[i + 1] - c[i]) * (at[j + 1] - c[j]); });
    var v = [[1, 0, 0], [0, 1, 0], [0, 0, 1]];
    for (var sweep = 0; sweep < 30; sweep++) {
      var off = Math.abs(m[0][1]) + Math.abs(m[0][2]) + Math.abs(m[1][2]);
      if (off < 1e-12) break;
      for (var p2 = 0; p2 < 2; p2++) for (var q2 = p2 + 1; q2 < 3; q2++) {
        if (Math.abs(m[p2][q2]) < 1e-14) continue;
        var th = (m[q2][q2] - m[p2][p2]) / (2 * m[p2][q2]), t = (th >= 0 ? 1 : -1) / (Math.abs(th) + Math.sqrt(th * th + 1)), co = 1 / Math.sqrt(t * t + 1), si = t * co;
        for (var k2 = 0; k2 < 3; k2++) { var x = m[k2][p2], y = m[k2][q2]; m[k2][p2] = co * x - si * y; m[k2][q2] = si * x + co * y; }
        for (var k3 = 0; k3 < 3; k3++) { var x2 = m[p2][k3], y2 = m[q2][k3]; m[p2][k3] = co * x2 - si * y2; m[q2][k3] = si * x2 + co * y2; }
        for (var k4 = 0; k4 < 3; k4++) { var x3 = v[k4][p2], y3 = v[k4][q2]; v[k4][p2] = co * x3 - si * y3; v[k4][q2] = si * x3 + co * y3; }
      }
    }
    var order = [0, 1, 2].sort(function (i, j) { return m[i][i] - m[j][j]; });
    var axes = order.map(function (o) { return [v[0][o], v[1][o], v[2][o]]; });
    var det = axes[0][0] * (axes[1][1] * axes[2][2] - axes[1][2] * axes[2][1]) - axes[0][1] * (axes[1][0] * axes[2][2] - axes[1][2] * axes[2][0]) + axes[0][2] * (axes[1][0] * axes[2][1] - axes[1][1] * axes[2][0]);
    if (det < 0) axes[2] = axes[2].map(function (x4) { return -x4; });
    return { centre: c, axes: axes };
  }
  // The 24 rotations that permute the axes of a frame and keep its handedness.
  var AXIS_TURNS = (function () {
    var out = [];
    [[0, 1, 2], [0, 2, 1], [1, 0, 2], [1, 2, 0], [2, 0, 1], [2, 1, 0]].forEach(function (pm) {
      for (var s = 0; s < 8; s++) {
        var m = [[0, 0, 0], [0, 0, 0], [0, 0, 0]];
        for (var r = 0; r < 3; r++) m[r][pm[r]] = (s >> r) & 1 ? -1 : 1;
        var det = m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1]) - m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0]) + m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0]);
        if (det > 0) out.push(m);
      }
    });
    return out;
  })();
  function mul3(a, b) {
    var c = [[0, 0, 0], [0, 0, 0], [0, 0, 0]];
    for (var i = 0; i < 3; i++) for (var j = 0; j < 3; j++) for (var k = 0; k < 3; k++) c[i][j] += a[i][k] * b[k][j];
    return c;
  }
  function transposed(a) { return [0, 1, 2].map(function (i) { return [a[0][i], a[1][i], a[2][i]]; }); }
  function squared(a, b) { var x = a[1] - b[1], y = a[2] - b[2], z = a[3] - b[3]; return x * x + y * y + z * z; }
  function matched(p, q) {
    var n = q.length, adjP = bondedPairs(p), adjQ = bondedPairs(q), col = jointColours(p, q, adjP, adjQ);
    var identity = [];
    for (var i = 0; i < n; i++) identity.push(i);
    if (!col) return null;
    // Molecules are matched as units where both structures have the same ones; otherwise the
    // atoms of a colour among all.
    var mP = moleculesOf(adjP), mQ = moleculesOf(adjQ);
    function kindOf(list, c) { return list.map(function (a) { return c[a]; }).sort(function (x, y) { return x - y; }).join(','); }
    var kP = mP.map(function (l) { return kindOf(l, col.p); }), kQ = mQ.map(function (l) { return kindOf(l, col.q); });
    var units = kP.slice().sort().join(';') === kQ.slice().sort().join(';');
    function assignAtoms(laid, atomsP, atomsQ) {
      // The atoms of each colour of `atomsP` to those of `atomsQ`; the pairs and their cost.
      var byColour = {}, pairs = [], cost = 0;
      atomsP.forEach(function (a) { (byColour[col.p[a]] = byColour[col.p[a]] || [[], []])[0].push(a); });
      atomsQ.forEach(function (b) { (byColour[col.q[b]] = byColour[col.q[b]] || [[], []])[1].push(b); });
      var bad = false;
      Object.keys(byColour).forEach(function (k) {
        var A = byColour[k][0], B = byColour[k][1];
        if (A.length !== B.length) { bad = true; return; }
        if (A.length === 1) { pairs.push([A[0], B[0]]); cost += squared(laid[A[0]], q[B[0]]); return; }
        var c = A.map(function (a) { return B.map(function (b) { return squared(laid[a], q[b]); }); }), where = hungarian(c);
        A.forEach(function (a, r) { pairs.push([a, B[where[r]]]); cost += c[r][where[r]]; });
      });
      return bad ? null : { pairs: pairs, cost: cost };
    }
    function assign(laid) {
      var order = new Array(n);
      if (!units) {
        var all = assignAtoms(laid, identity, identity);
        if (!all) return null;
        all.pairs.forEach(function (pr) { order[pr[1]] = pr[0]; });
        return order;
      }
      var done = {}, failed = false;
      kP.forEach(function (kind) {
        if (done[kind]) return;
        done[kind] = true;
        var I = [], J = [];
        kP.forEach(function (k, i2) { if (k === kind) I.push(i2); });
        kQ.forEach(function (k, j2) { if (k === kind) J.push(j2); });
        var each = I.map(function (i3) { return J.map(function (j3) { return assignAtoms(laid, mP[i3], mQ[j3]); }); });
        var where = hungarian(each.map(function (row) { return row.map(function (e) { return e ? e.cost : 1e12; }); }));
        I.forEach(function (i4, r) {
          var e = each[r][where[r]];
          if (!e) { failed = true; return; }
          e.pairs.forEach(function (pr) { order[pr[1]] = pr[0]; });
        });
      });
      return failed ? null : order;
    }
    var best = null;
    function tryFrom(fit) {
      var order = null, kept = null;
      for (var round = 0; round < 30; round++) {
        var next = assign(moved(fit, p));
        if (!next) return;
        if (order && next.every(function (v, b) { return v === order[b]; })) break;
        order = next;
        fit = superpose(order.map(function (j) { return p[j]; }), q);
        if (!fit) return;
        kept = { r: apart(moved(fit, order.map(function (j) { return p[j]; })), q), order: order.slice(), fit: fit };
        if (best === null || kept.r < best.r - 1e-9) best = kept;
      }
    }
    var first = superpose(p, q);
    if (!first) return null;
    tryFrom(first);
    // The order of the numbers is kept as it is when it is right already.
    if (best && best.r < 0.02) return best;
    var pa = principalAxes(p), qa = principalAxes(q), many = n > 150;
    AXIS_TURNS.forEach(function (turn, t) {
      if (many && t % 4) return;
      // R maps the axes of p onto the (turned) axes of q: rows of `axes` are directions.
      var R = mul3(transposed(mul3(turn, qa.axes)), pa.axes);
      tryFrom({ R: R, from: pa.centre, to: qa.centre });
    });
    return best;
  }
  // The frames between the structures `a` and `b` (the same atoms in the same order): every
  // molecule that both have turns and moves as a unit, what is left of its deformation and
  // single atoms move on straight lines. Where the molecules of the two differ (a bond is
  // made or broken), every atom moves on a straight line.
  function between(a, b, t) {
    var n = a.length, adjA = moleculesOf(bondedPairs(a)), adjB = moleculesOf(bondedPairs(b));
    var same = adjA.length === adjB.length && adjA.every(function (m, k) { return m.join(',') === adjB[k].join(','); });
    var out = new Array(n);
    function straight(list) { list.forEach(function (i) { out[i] = [a[i][0], a[i][1] + (b[i][1] - a[i][1]) * t, a[i][2] + (b[i][2] - a[i][2]) * t, a[i][3] + (b[i][3] - a[i][3]) * t]; }); }
    if (!same) { straight(a.map(function (x, i) { return i; })); return out; }
    adjA.forEach(function (list) {
      if (list.length < 2) { straight(list); return; }
      var A = list.map(function (i) { return a[i]; }), B = list.map(function (i) { return b[i]; });
      // B = R (A - cA) + cB + e, so the rotation from A to B is `R`; its angle and axis are walked.
      var fit = superpose(A, B);
      if (!fit) { straight(list); return; }
      var R = fit.R, tr = R[0][0] + R[1][1] + R[2][2], angle = Math.acos(Math.max(-1, Math.min(1, (tr - 1) / 2)));
      var ax = [R[2][1] - R[1][2], R[0][2] - R[2][0], R[1][0] - R[0][1]], len = Math.sqrt(ax[0] * ax[0] + ax[1] * ax[1] + ax[2] * ax[2]);
      if (!(len > 1e-6)) ax = [0, 0, 1]; else ax = ax.map(function (x) { return x / len; });
      var th = angle * t, c = Math.cos(th), s = Math.sin(th), k = 1 - c;
      var T = [
        [c + ax[0] * ax[0] * k, ax[0] * ax[1] * k - ax[2] * s, ax[0] * ax[2] * k + ax[1] * s],
        [ax[1] * ax[0] * k + ax[2] * s, c + ax[1] * ax[1] * k, ax[1] * ax[2] * k - ax[0] * s],
        [ax[2] * ax[0] * k - ax[1] * s, ax[2] * ax[1] * k + ax[0] * s, c + ax[2] * ax[2] * k]
      ];
      list.forEach(function (i, m) {
        var d = [a[i][1] - fit.from[0], a[i][2] - fit.from[1], a[i][3] - fit.from[2]];
        var end = [0, 1, 2].map(function (r) { return R[r][0] * d[0] + R[r][1] * d[1] + R[r][2] * d[2] + fit.to[r]; });
        var here = [0, 1, 2].map(function (r) {
          return T[r][0] * d[0] + T[r][1] * d[1] + T[r][2] * d[2] + fit.from[r] + (fit.to[r] - fit.from[r]) * t;
        });
        out[i] = [a[i][0], here[0] + (b[i][1] - end[0]) * t, here[1] + (b[i][2] - end[1]) * t, here[2] + (b[i][3] - end[2]) * t];
      });
    });
    return out;
  }
  // The structures of the path chosen as one run of frames (a promise of them): every piece
  // (the start, the path of every step, the minimum it ends at) laid on the frame before it,
  // with atoms of one element matched where two jobs numbered them differently. Where two
  // pieces do not meet (an IRC that stopped before its minimum in a path file without the
  // minimizations, one minimum as two jobs found it), interpolated frames are put between them
  // (molecules turned and moved as units), so that the path is one motion; their titles say they
  // are not computed.
  var JOIN = 0.12, JOIN_STEP = 0.08, JOIN_MOST = 16;
  function joinedPath() {
    if (!lastPath) { out.innerHTML = '<p class="warn">Find a path first.</p>'; return Promise.resolve(null); }
    if (D.variables) { out.insertAdjacentHTML('beforeend', '<p class="note">The path of a network of plain variables is drawn on the map.</p>'); return Promise.resolve(null); }
    var path = lastPath;
    var nodeText = function (i) { return modelText(D.id[i]) || Promise.resolve(null); };
    var wanted = [nodeText(path.start)];
    path.steps.forEach(function (st) { wanted.push(ircText(st.k) || Promise.resolve(null), nodeText(eN[st.k]), nodeText(st.to)); });
    return Promise.all(wanted).then(function (found) {
      var r = { frames: [], without: 0, renumbered: false, joins: 0, interpolated: 0, name: 'path_' + label(path.start) + '_' + label(path.end) };
      var last = null;
      function one(text) { return text ? xyzFrames(text).slice(0, 1) : []; }
      function add(piece) {
        if (!piece.length) return;
        inOneFrame(piece);
        var same = last && piece[0].atoms.length === last.atoms.length && !/Lattice=/i.test(piece[0].comment);
        var m = same ? matched(piece[0].atoms, last.atoms) : null;
        piece.forEach(function (fr) {
          if (m) {
            if (m.order.some(function (j, b) { return j !== b; })) r.renumbered = true;
            fr.atoms = moved(m.fit, m.order.map(function (j) { return fr.atoms[j]; }));
          }
        });
        if (same) {
          var first = piece[0].atoms, most = 0;
          for (var a = 0; a < first.length; a++) {
            var d = 0;
            for (var c = 1; c < 4; c++) d += (first[a][c] - last.atoms[a][c]) * (first[a][c] - last.atoms[a][c]);
            most = Math.max(most, Math.sqrt(d));
          }
          if (most > JOIN) {
            var steps = Math.min(JOIN_MOST, Math.ceil(most / JOIN_STEP));
            for (var t = 1; t < steps; t++) {
              r.frames.push({
                comment: 'interpolated (not computed) between two structures of the path, ' + t + ' of ' + (steps - 1),
                atoms: between(last.atoms, first, t / steps)
              });
            }
            r.joins++; r.interpolated += steps - 1;
          }
        }
        piece.forEach(function (fr) { r.frames.push(fr); });
        last = r.frames[r.frames.length - 1];
      }
      add(one(found[0]));
      path.steps.forEach(function (st, n) {
        var piece = found[1 + 3 * n] ? xyzFrames(found[1 + 3 * n]) : [];
        if (piece.length) { if (st.from !== eA[st.k]) piece.reverse(); }
        else { r.without++; piece = one(found[2 + 3 * n]); }
        add(piece); add(one(found[3 + 3 * n]));
      });
      if (!r.frames.length) { out.insertAdjacentHTML('beforeend', '<p class="warn">The page holds no structure of this path.</p>'); return null; }
      return r;
    }, function (e) { out.insertAdjacentHTML('beforeend', '<p class="warn">' + esc(e.message) + '</p>'); return null; });
  }
  // What is to be said about the joined path, once.
  function pathNotes(r) {
    out.querySelectorAll('.path-note').forEach(function (old) { old.remove(); });
    var notes = [];
    // Frames that no calculation gave are a warning, not a note.
    if (r.joins) notes.push(['warn', 'Warning: ' + r.interpolated + ' of the ' + r.frames.length + ' frames of this path were not computed. At ' + r.joins + ' place(s) two pieces of the path do not meet within ' + JOIN + ' Å (an IRC that stopped before its minimum, or one minimum as two jobs found it), and frames between them, in which the molecules turn and move as units, make the path one motion; their titles say “interpolated (not computed)”. They are no part of a reaction path, and their energies are not known.']);
    if (r.renumbered) notes.push(['note', 'Atoms of one element are renumbered where two steps had equivalent atoms in other places, so that the structures follow each other without jumps; the numbers are those of the start.']);
    if (r.without) notes.push(['note', r.without + ' step(s) have their transition state alone: the page does not hold their path (-report_opt irc_packed_lines=N puts more in).']);
    var place = out.querySelector('.path-player') || out;
    notes.forEach(function (n) { place.insertAdjacentHTML('beforeend', '<p class="' + n[0] + ' path-note">' + esc(n[1]) + '</p>'); });
  }
  function savePath() {
    joinedPath().then(function (r) { if (!r) return; save(r.name + '.' + EXT, xyzText(r.frames)); pathNotes(r); });
  }
  // The joined path played in the page.
  function playPath() {
    joinedPath().then(function (r) {
      if (!r || !window.moptViewer) return;
      var slot = out.querySelector('.path-player');
      if (!slot) { out.insertAdjacentHTML('beforeend', '<div class="path-player"></div>'); slot = out.querySelector('.path-player'); }
      slot.querySelectorAll('.viewer').forEach(function (old) { if (old.moptViewer) old.moptViewer.remove(); });
      slot.innerHTML = '<h4>The path from ' + esc(label(lastPath.start)) + ' to ' + esc(label(lastPath.end)) + ' (' + r.frames.length + ' frames)</h4><figure class="viewer-box"><div class="viewer"></div></figure>';
      window.moptViewer.setup(slot.querySelector('.viewer'), { xyz: xyzText(r.frames), name: r.name, animate: true, captions: true });
      pathNotes(r);
      // Right under the summary of the path, in view.
      slot.scrollIntoView({ behavior: still() ? 'auto' : 'smooth', block: 'nearest' });
    });
  }

  // The lowest-barrier path: the path of the minimum spanning tree.
  var from = document.getElementById('path-from'), to = document.getElementById('path-to'), out = document.getElementById('path-result');
  var countInput = document.getElementById('path-count'), modeInput = document.getElementById('path-mode');
  var adj = [];
  for (var k2 = 0; k2 < L; k2++) {
    if (!E.tree[k2]) continue;
    (adj[eA[k2]] = adj[eA[k2]] || []).push([eB[k2], k2]);
    (adj[eB[k2]] = adj[eB[k2]] || []).push([eA[k2], k2]);
  }
  function treePath(a, b) {
    if (a === b) return [];
    var came = new Int32Array(N).fill(-2), via = new Int32Array(N), queue = [a], head = 0;
    came[a] = -1;
    while (head < queue.length) {
      var i = queue[head++];
      if (i === b) break;
      (adj[i] || []).forEach(function (st) { if (came[st[0]] === -2) { came[st[0]] = i; via[st[0]] = st[1]; queue.push(st[0]); } });
    }
    if (came[b] === -2) return null;
    var steps = [], here = b;
    while (came[here] >= 0) { steps.push({ from: came[here], to: here, k: via[here] }); here = came[here]; }
    return steps.reverse();
  }
  var byLabel = {};
  for (var i4 = 0; i4 < M; i4++) byLabel[label(i4).toUpperCase()] = i4;
  function minimumOf(input) {
    var t = input.value.trim().toUpperCase();
    if (/^[0-9]+$/.test(t)) t = 'EQ' + t;
    return t in byLabel ? byLabel[t] : -1;
  }
  // Every link between two minima (a transition state or a crossing point): the paths beyond
  // the tree are searched over all of them.
  var links = [];
  for (var k3 = 0; k3 < L; k3++) {
    if (eA[k3] === eB[k3] || !isFinite(E.top[k3])) continue;
    (links[eA[k3]] = links[eA[k3]] || []).push([eB[k3], k3]);
    (links[eB[k3]] = links[eB[k3]] || []).push([eA[k3], k3]);
  }
  // The heights of the highest points of a path, the highest first: two paths are compared by the
  // first of these in which they differ (the lower highest point is the lower path, then the
  // lower second highest, ...).
  function withTop(list, v) {
    var out2 = list.slice(), i = out2.length;
    while (i > 0 && out2[i - 1] < v) i--;
    out2.splice(i, 0, v);
    return out2;
  }
  function lower(p, q) {
    for (var i = 0; i < Math.max(p.length, q.length); i++) {
      var x = i < p.length ? p[i] : -Infinity, y = i < q.length ? q[i] : -Infinity;
      if (x !== y) return x - y;
    }
    return 0;
  }
  // The lowest path from `a` to `b` over the links that are not blocked: Dijkstra's method with the
  // sorted heights as the length. `net` is what is joined to what (the links of the minima by default).
  function lowestPath(a, b, blockedLink, blockedNode, net) {
    net = net || links;
    var tops = [], came = [], done = [], heap = [];
    function push(entry) {
      heap.push(entry);
      for (var i = heap.length - 1; i > 0;) {
        var up = (i - 1) >> 1;
        if (lower(heap[up].t, heap[i].t) <= 0) break;
        var sw = heap[up]; heap[up] = heap[i]; heap[i] = sw; i = up;
      }
    }
    function pop() {
      var top = heap[0], last = heap.pop();
      if (heap.length) {
        heap[0] = last;
        for (var i = 0; ;) {
          var l = 2 * i + 1, r = l + 1, m = i;
          if (l < heap.length && lower(heap[l].t, heap[m].t) < 0) m = l;
          if (r < heap.length && lower(heap[r].t, heap[m].t) < 0) m = r;
          if (m === i) break;
          var sw = heap[m]; heap[m] = heap[i]; heap[i] = sw; i = m;
        }
      }
      return top;
    }
    if (blockedNode && blockedNode[a]) return null;
    tops[a] = []; push({ n: a, t: [] });
    while (heap.length) {
      var e = pop(), u = e.n;
      if (done[u]) continue;
      done[u] = true;
      if (u === b) break;
      (net[u] || []).forEach(function (st) {
        var v = st[0], k = st[1];
        if (done[v] || blockedLink[k] || (blockedNode && blockedNode[v])) return;
        var t = withTop(tops[u], E.top[k]);
        if (tops[v] === undefined || lower(t, tops[v]) < 0) { tops[v] = t; came[v] = { from: u, k: k }; push({ n: v, t: t }); }
      });
    }
    if (tops[b] === undefined) return null;
    var steps = [], here = b;
    while (here !== a) { var c = came[here]; steps.push({ from: c.from, to: here, k: c.k }); here = c.from; }
    return steps.reverse();
  }
  function topsOf(steps) { var t = []; steps.forEach(function (st) { t = withTop(t, E.top[st.k]); }); return t; }
  function keyOf(steps) { return steps.map(function (st) { return st.k; }).join(','); }
  // The species that a path goes through (conformers of one species in a row are one).
  function speciesWay(steps) {
    var way = [];
    function go(i) { var s = speciesOf(i); if (s === undefined) s = 'm' + i; if (way[way.length - 1] !== s) way.push(s); }
    if (steps.length) go(steps[0].from);
    steps.forEach(function (st) { go(st.to); });
    return way.join('>');
  }
  // The `count` lowest paths from `a` to `b` without loops. Mode `top`: the next path avoids every
  // transition state that was the highest point of an earlier one, so that each has another
  // highest point. Mode `species`: the lowest of the paths that go through another sequence of
  // species. Mode `any`: the lowest of all others (Yen's method).
  function lowestPaths(a, b, count, mode, first, net) {
    var found = [first];
    if (mode === 'top') {
      var blocked = {};
      while (found.length < count) {
        var last = found[found.length - 1], high = last[0];
        last.forEach(function (st) { if (E.top[st.k] > E.top[high.k]) high = st; });
        for (var k = 0; k < L; k++) if (eN[k] === eN[high.k]) blocked[k] = true;
        var next = lowestPath(a, b, blocked, null, net);
        if (!next) break;
        found.push(next);
      }
      return found;
    }
    var spare = [], seen = {}, ways = {}, given = [first], tries = 0;
    seen[keyOf(first)] = true;
    ways[speciesWay(first)] = true;
    while (found.length < count && tries++ < 400) {
      var base = given[given.length - 1];
      for (var i = 0; i < base.length; i++) {
        var root = base.slice(0, i), noLink = {}, noNode = {};
        given.forEach(function (p) {
          if (p.length > i && keyOf(p.slice(0, i)) === keyOf(root)) noLink[p[i].k] = true;
        });
        root.forEach(function (st) { noNode[st.from] = true; });
        var spur = lowestPath(base[i].from, b, noLink, noNode, net);
        if (!spur) continue;
        var whole = root.concat(spur), key = keyOf(whole);
        if (seen[key]) continue;
        seen[key] = true;
        spare.push({ steps: whole, t: topsOf(whole) });
      }
      if (!spare.length) break;
      spare.sort(function (x, y) { return lower(x.t, y.t) || x.steps.length - y.steps.length; });
      var taken = spare.shift().steps;
      given.push(taken);
      if (mode === 'any' || !ways[speciesWay(taken)]) { ways[speciesWay(taken)] = true; found.push(taken); }
    }
    return found;
  }
  // What is found: the paths, the one shown, and their count and mode.
  var found = [], foundShown = 0, wantedPaths = 1;
  function findPath() {
    var a = minimumOf(from), b = minimumOf(to);
    lastPath = null; found = []; foundShown = 0;
    if (a < 0 || b < 0) { out.innerHTML = '<p class="warn">Give two minima shown, as EQ12 or 12.</p>'; return; }
    var steps = treePath(a, b);
    pathList = { nodes: [], edges: [] };
    if (steps === null) {
      refresh();
      out.innerHTML = '<p class="warn">Nothing in the network shown joins ' + esc(label(a)) + ' and ' + esc(label(b)) + '.</p>';
      return;
    }
    if (!steps.length) { pathList.nodes = [a]; refresh(); out.innerHTML = '<p class="note">That is one minimum.</p>'; return; }
    var count = Math.max(1, +(countInput && countInput.value) || 1), mode = modeInput ? modeInput.value : 'top';
    if (mode === 'species' && !NS) mode = 'any';
    if (L > 5000 && mode !== 'top') mode = 'top';
    wantedPaths = count;
    found = count > 1 ? lowestPaths(a, b, count, mode, steps) : [steps];
    showPath(a, b, 0);
  }
  // One of the paths found.
  function showPath(a, b, which) {
    foundShown = which;
    var steps = found[which];
    lastPath = { start: a, end: b, steps: steps };
    pathList = { nodes: [], edges: [] };
    var high = D.e[a], highAt = a, series = [], marks = [], s = 0, guessed = false, rows = '', few = steps.length <= 8;
    var free = AXIS === 'g', up = free ? D.e[a] - E0.e[a] : 0;
    pathList.nodes.push(a);
    marks.push({ s: 0, e: D.e[a], text: label(a), level: free });
    steps.forEach(function (st, n) {
      // The energies along an IRC are electronic: on the free energies the curve is that of the
      // electronic energies, from the free energy of the start, and the free energies stand as
      // levels at the minima and transition states.
      var k = st.k, forward = st.from === eA[k], prof = profile(k), irc = prof.length > 1;
      pathList.nodes.push(eN[k], st.to); pathList.edges.push(k);
      if (E.top[k] > high) { high = E.top[k]; highAt = eN[k]; }
      var pts = irc ? (forward ? prof : prof.map(function (q) { return [-q[0], q[1]]; }).reverse())
        : [[0, E0.e[st.from]], [1, E0.top[k]], [2, E0.e[st.to]]];
      if (!irc) guessed = true;
      var shift = s - pts[0][0];
      pts = pts.map(function (q) { return [q[0] + shift, q[1] + up]; }).filter(function (q) { return isFinite(q[1]); });
      series.push({ points: pts, dashed: !irc });
      marks.push({ s: (irc ? 0 : 1) + shift, e: E.top[k], text: few ? label(eN[k]) : '', ts: eN[k], level: free });
      s = pts[pts.length - 1][0];
      marks.push({ s: s, e: D.e[st.to], text: few || n === steps.length - 1 ? label(st.to) : '', level: free });
      if (n < 200) rows += '<li>' + chip(st.from) + ' → ' + chip(eN[k]) + ' → ' + chip(st.to) + ' · barrier ' + f(forward ? E.b0[k] : E.b1[k]) + ', then ' + f(D.e[st.to] - D.e[st.from]) + ' ' + esc(unit) + '</li>';
    });
    if (!few) marks.forEach(function (m) { if (m.ts === highAt) m.text = label(highAt); });
    refresh();
    var html = '';
    if (found.length > 1) {
      html += '<div class="alts" role="group" aria-label="Paths found">' + found.map(function (p, n) {
        var top = -Infinity, at1 = a;
        p.forEach(function (st) { if (E.top[st.k] > top) { top = E.top[st.k]; at1 = eN[st.k]; } });
        return '<button type="button" class="alt' + (n === which ? ' on' : '') + '" data-alt="' + n + '" aria-pressed="' + (n === which) + '"><b>Path ' + (n + 1) + '</b> highest point ' + f(top - D.e[a]) + ' ' + esc(unit) + ' above ' + esc(label(a)) + ' at ' + esc(label(at1)) + ' · ' + p.length + ' step(s)</button>';
      }).join('') + '</div>';
    }
    if (wantedPaths > found.length) html += '<p class="note">' + (found.length === 1 ? 'No other path' : 'Only ' + found.length + ' paths') + ' of this kind' + (found.length === 1 && modeInput && modeInput.value === 'top' ? ': every path between them goes through ' + esc(label(highAt)) + ', its highest point' : '') + '.</p>';
    html += '<p>Highest point: <b>' + f(high) + ' ' + esc(unit) + '</b> at ' + chip(highAt) + ', ' + f(high - D.e[a]) + ' ' + esc(unit) + ' above ' + esc(label(a)) + '; ' + steps.length + ' step(s).</p>';
    // "Play the path" plays it here, under the summary.
    html += '<div class="path-player"></div>';
    html += '<h4>The minima and transition states along the path</h4><div class="pstrip" aria-label="Structures along the path"></div>';
    html += '<h4>Energy profile</h4><div class="path-levels"><div class="toolrow profilebar"><label>Zero <select data-level-zero aria-label="The zero of the energies"><option value="start">the start</option><option value="lowest">the lowest of the path</option><option value="network">the lowest of the network</option></select></label>' + (D.variables ? '' : '<label><input type="checkbox" data-level-pics> structures</label>') + (found.length > 1 ? '<label><input type="checkbox" data-level-all> all paths in the figure</label>' : '') + '<button type="button" class="dl" data-level-kinetics>Into the kinetics</button><button type="button" class="dl" data-level-save="svg">SVG</button><button type="button" class="dl" data-level-save="png">PNG</button><button type="button" class="dl" data-level-save="csv">CSV</button>' + (D.variables ? '' : '<button type="button" class="dl" data-level-save="xyz">Structures (xyz)</button>') + '</div><p class="path-levels-note"></p><figure class="profile-figure"><div class="table-wrap path-levels-figure"></div></figure></div>';
    html += '<ol class="steps">' + rows + '</ol>' + (steps.length > 200 ? '<p class="more">The first 200 steps.</p>' : '') + chart(series, marks, ARC);
    if (free) html += '<p class="note" data-path-free>Levels: the free energies of the minima and transition states' + (FREE_T ? ' at ' + FREE_T + ' K' : '') + '. Curve: the electronic energies along the IRCs, drawn from the free energy of ' + esc(label(a)) + ' (between the levels no free energy is known).</p>';
    if (guessed) html += '<p class="note">Dashed: a link without the energies of its IRC in this page (no IRC file, or one without energies), drawn one unit long.</p>';
    out.innerHTML = html;
    out.querySelectorAll('[data-alt]').forEach(function (btn) {
      btn.addEventListener('click', function () { showPath(a, b, +btn.dataset.alt); });
    });
    levelPics = [];
    wireLevels();
    drawLevels();
    fillStrip(out.querySelector('.pstrip'), a, steps);
  }
  // The energy profile of the path shown: a level for every minimum and transition state, as for
  // the species. The structures in it are those of the strip.
  var levelState = { pics: true, all: false, zero: 'start' }, levelPics = [];
  function pathPoints(start, steps) {
    function minimum(i) {
      var s = speciesOf(i);
      return { ts: false, s: s, node: i, e: D.e[i], name: label(i) + (s === undefined ? '' : ' · ' + speciesName(s)), short: label(i), sub: s === undefined ? '' : D.species[s] };
    }
    var pts = [minimum(start)];
    steps.forEach(function (st) {
      var i = eN[st.k];
      pts.push({ ts: true, k: st.k, node: i, e: E.top[st.k], name: label(i), short: label(i) }, minimum(st.to));
    });
    return pts;
  }
  function drawLevels() {
    var box1 = out.querySelector('.path-levels');
    if (!box1 || !lastPath) return;
    var all = found.map(function (p) { return pathPoints(lastPath.start, p); }), pts = all[foundShown], ref = profileReference(pts, levelState.zero), climb = largestClimb(pts), end = pts[pts.length - 1];
    box1.querySelector('.path-levels-figure').innerHTML = levelFigure(all, foundShown, ref.e, levelState.pics && !D.variables, levelState.all && found.length > 1);
    box1.querySelector('.path-levels-note').innerHTML = 'Reaction energy <b>' + f(end.e - pts[0].e) + ' ' + esc(unit) + '</b>; largest climb <b>' + f(climb.d) + ' ' + esc(unit) + '</b>, from ' + chip(climb.from.node) + ' to ' + chip(climb.at.node) + '. Energies relative to ' + esc(ref.text) + '.';
    box1.querySelectorAll('[data-level-pic]').forEach(function (g) { var pic = levelPics[+g.dataset.levelPic]; if (pic) g.innerHTML = pic; });
  }
  function wireLevels() {
    var box1 = out.querySelector('.path-levels');
    if (!box1) return;
    var zero = box1.querySelector('[data-level-zero]'), pics = box1.querySelector('[data-level-pics]'), every = box1.querySelector('[data-level-all]');
    if (zero) { zero.value = levelState.zero; zero.addEventListener('change', function () { levelState.zero = zero.value; drawLevels(); }); }
    if (pics) { pics.checked = levelState.pics; pics.addEventListener('change', function () { levelState.pics = pics.checked; drawLevels(); }); }
    if (every) { every.checked = levelState.all; every.addEventListener('change', function () { levelState.all = every.checked; drawLevels(); }); }
    var into = box1.querySelector('[data-level-kinetics]');
    if (into) into.addEventListener('click', function () { toKinetics('minima', label(lastPath.start), label(lastPath.end)); });
    box1.querySelectorAll('[data-level-save]').forEach(function (b) {
      b.addEventListener('click', function () {
        var pts = pathPoints(lastPath.start, found[foundShown]);
        saveLevels(b.dataset.levelSave, box1.querySelector('svg.levels-figure'), pts, profileReference(pts, levelState.zero), 'profile_' + label(lastPath.start) + '_' + label(lastPath.end) + (foundShown ? '_path' + (foundShown + 1) : ''));
      });
    });
  }
  // The structures along a path: a card for every minimum and transition state, with its energy
  // above the start, each laid on the one before it and seen from one side.
  var STRIP_MOST = 80, stripRun = 0;
  function fillStrip(strip, start, steps) {
    if (!strip || D.variables) return;
    var nodes = [start], run = ++stripRun;
    steps.forEach(function (st) { nodes.push(eN[st.k], st.to); });
    var shown = nodes.slice(0, STRIP_MOST);
    strip.innerHTML = shown.map(function (i, n) {
      var ts = n % 2 === 1;
      return (n ? '<span class="parrow" aria-hidden="true">→</span>' : '') + '<button type="button" class="pstruct' + (ts ? ' ts' : '') + '" data-node="' + D.id[i] + '" title="' + esc(label(i)) + ', ' + f(D.e[i] - D.e[start]) + ' ' + esc(unit) + ' relative to ' + esc(label(start)) + '"><span class="psfig">' + (inPage(D.id[i]) ? '' : '<span class="note">no structure</span>') + '</span><b>' + (ts ? '◆ ' : '● ') + esc(label(i)) + '</b><span class="num">' + (D.e[i] - D.e[start] >= 0 ? '+' : '') + f(D.e[i] - D.e[start]) + '</span></button>';
    }).join('') + (nodes.length > STRIP_MOST ? '<span class="note">The first ' + STRIP_MOST + ' of ' + nodes.length + '.</span>' : '');
    var figs = strip.querySelectorAll('.psfig'), view = null;
    inTurn(shown, function () { return run === stripRun && strip.isConnected; }, function (n, atoms) {
      if (!view) view = viewOf(atoms);
      var pic = levelPics[n] = structureSvg(atoms, view), slot = out.querySelector('.path-levels [data-level-pic="' + n + '"]');
      figs[n].innerHTML = pic;
      if (slot) slot.innerHTML = pic;
    });
  }
  // The structures of the nodes one after another, each laid on the one before it: `each` gets the
  // place in the list, the atoms, and the comment of the structure. Stops when `alive` says so.
  function inTurn(nodes, alive, each, end) {
    var last = null, n = 0;
    function next() {
      if (!alive()) return;
      if (n >= nodes.length) { if (end) end(); return; }
      var here = n++, text = modelText(D.id[nodes[here]]);
      if (!text) { next(); return; }
      text.then(function (xyz) {
        if (!alive()) return;
        var fr = xyzFrames(xyz)[0];
        if (fr) {
          var atoms = fr.atoms;
          if (last && atoms.length === last.length && !/Lattice=/i.test(fr.comment)) {
            var m = matched(atoms, last);
            if (m) atoms = moved(m.fit, m.order.map(function (j) { return atoms[j]; }));
          }
          last = atoms;
          each(here, atoms, fr.comment);
        }
        setTimeout(next, 0);
      }, function () { setTimeout(next, 0); });
    }
    next();
  }
  // The directions of the page in which a structure is seen: along its thinnest extent.
  function viewOf(atoms) {
    var ax = principalAxes(atoms).axes;
    return { right: ax[2], up: ax[1], front: ax[0] };
  }
  function structureSvg(atoms, view) {
    var W = 132, H = 100, rad = (window.moptViewer && window.moptViewer.radius) || {}, colour = (window.moptViewer && window.moptViewer.color) || {}, n = atoms.length;
    var c = [0, 0, 0];
    atoms.forEach(function (at1) { for (var k = 0; k < 3; k++) c[k] += at1[k + 1] / n; });
    var P = atoms.map(function (at1) {
      var d = [at1[1] - c[0], at1[2] - c[1], at1[3] - c[2]];
      function along(v) { return d[0] * v[0] + d[1] * v[1] + d[2] * v[2]; }
      return { el: at1[0], x: along(view.right), y: -along(view.up), z: along(view.front) };
    });
    var lo = [Infinity, Infinity], hi = [-Infinity, -Infinity];
    P.forEach(function (q) { lo[0] = Math.min(lo[0], q.x); hi[0] = Math.max(hi[0], q.x); lo[1] = Math.min(lo[1], q.y); hi[1] = Math.max(hi[1], q.y); });
    var s = Math.min((W - 16) / Math.max(hi[0] - lo[0] + 1.6, 1), (H - 16) / Math.max(hi[1] - lo[1] + 1.6, 1), 24);
    function X(v) { return (W / 2 + (v - (lo[0] + hi[0]) / 2) * s).toFixed(1); }
    function Y(v) { return (H / 2 + (v - (lo[1] + hi[1]) / 2) * s).toFixed(1); }
    var svg = '<svg viewBox="0 0 ' + W + ' ' + H + '" width="' + W + '" height="' + H + '" role="img" aria-hidden="true" xmlns="http://www.w3.org/2000/svg">';
    for (var a = 0; a < n; a++) for (var b = 0; b < a; b++) {
      var r0 = (rad[atoms[a][0]] || 1.1) + (rad[atoms[b][0]] || 1.1), dist = Math.sqrt(squared(atoms[a], atoms[b]));
      if (dist > 1.3 * r0) continue;
      svg += '<line x1="' + X(P[a].x) + '" y1="' + Y(P[a].y) + '" x2="' + X(P[b].x) + '" y2="' + Y(P[b].y) + '" style="stroke:var(--muted,#777777);stroke-width:2.2' + (dist > 1.15 * r0 ? ';stroke-dasharray:3 3' : '') + '"/>';
    }
    P.map(function (q, i) { return i; }).sort(function (i, j) { return P[i].z - P[j].z; }).forEach(function (i) {
      var q = P[i], el = q.el, size = Math.max(2.4, 0.42 * (rad[el] || 1.1) * s);
      svg += '<circle cx="' + X(q.x) + '" cy="' + Y(q.y) + '" r="' + size.toFixed(1) + '" style="stroke:rgba(0,0,0,.55);stroke-width:.8;fill:' + (el === 'C' ? 'var(--viewer-carbon,#505050)' : colour[el] || '#cc66cc') + '"/>';
    });
    return svg + '</svg>';
  }
  if (from && to && out) {
    var list = document.getElementById('minima-list'), options = '';
    for (var i5 = 0; i5 < Math.min(M, 1000); i5++) options += '<option value="' + label(i5) + '">' + f(D.e[i5]) + ' ' + esc(unit) + '</option>';
    list.innerHTML = options;
    if (M > 1) { from.value = label(0); to.value = label(1); }
    document.getElementById('path-find').addEventListener('click', findPath);
    [from, to].forEach(function (inp) { inp.addEventListener('keydown', function (e) { if (e.key === 'Enter') findPath(); }); });
    document.getElementById('path-swap').addEventListener('click', function () { var v = from.value; from.value = to.value; to.value = v; findPath(); });
    document.getElementById('path-use-from').addEventListener('click', function () { if (chosen >= 0 && chosen < M) { from.value = label(chosen); findPath(); } });
    document.getElementById('path-use-to').addEventListener('click', function () { if (chosen >= 0 && chosen < M) { to.value = label(chosen); findPath(); } });
    document.getElementById('path-clear').addEventListener('click', function () { pathList = { nodes: [], edges: [] }; lastPath = null; found = []; stripRun++; refresh(); out.innerHTML = ''; });
    var saveButton = document.getElementById('path-save');
    if (saveButton) saveButton.addEventListener('click', savePath);
    var playButton = document.getElementById('path-play');
    if (playButton) playButton.addEventListener('click', playPath);
    [countInput, modeInput].forEach(function (sel) { if (sel) sel.addEventListener('change', function () { if (found.length) findPath(); }); });
  }

  // The energy profile of the species: every species as its lowest conformer, and between two
  // species the lowest of the transition states (and crossing points) that join conformers of them.
  // The conformers of a species are taken to change into each other freely; how high that is in
  // the network is said beside the profile.
  var pFrom = document.getElementById('sprofile-from'), pTo = document.getElementById('sprofile-to'), pRoute = document.getElementById('sprofile-route');
  var pCount = document.getElementById('sprofile-count'), pMode = document.getElementById('sprofile-mode'), pRef = document.getElementById('sprofile-ref');
  var pPics = document.getElementById('sprofile-pics'), pAll = document.getElementById('sprofile-all'), pOut = document.getElementById('sprofile-result');
  var pFound = [], pShown = 0, pNet = null, pRun = 0, pNote = '';
  var PROFILE_COLOURS = ['#2563eb', '#c026d3', '#0d9488', '#b45309', '#dc2626', '#4d7c0f', '#7c3aed', '#0369a1', '#be123c', '#57534e'];
  function speciesNet() {
    var net = { low: [], best: {}, count: {}, links: [] };
    for (var i = 0; i < M; i++) {
      var s = speciesOf(i);
      if (s === undefined || !onSurface(i)) continue;
      if (net.low[s] === undefined || D.e[i] < D.e[net.low[s]]) net.low[s] = i;
    }
    for (var k = 0; k < L; k++) {
      if (!isFinite(E.top[k]) || !onSurface(eA[k]) || !onSurface(eB[k])) continue;
      var a = speciesOf(eA[k]), b = speciesOf(eB[k]);
      if (a === undefined || b === undefined || a === b) continue;
      var key = Math.min(a, b) + ',' + Math.max(a, b);
      net.count[key] = (net.count[key] || 0) + 1;
      if (net.best[key] === undefined || E.top[k] < E.top[net.best[key]]) net.best[key] = k;
    }
    Object.keys(net.best).forEach(function (key) {
      var p = key.split(',').map(Number), k = net.best[key];
      (net.links[p[0]] = net.links[p[0]] || []).push([p[1], k]);
      (net.links[p[1]] = net.links[p[1]] || []).push([p[0], k]);
    });
    return net;
  }
  function bestKey(a, b) { return Math.min(a, b) + ',' + Math.max(a, b); }
  function speciesName(s) { return 'S' + (s + 1); }
  // The points of a profile: a species, a transition state, a species, ...
  function profilePoints(steps) {
    if (!steps.length) return [];
    function species(k) {
      var i = pNet.low[k];
      return { ts: false, s: k, node: i, e: D.e[i], name: speciesName(k) + ' · ' + label(i), short: speciesName(k) + ' (' + label(i) + ')', sub: D.species[k] };
    }
    var pts = [species(steps[0].from)];
    steps.forEach(function (st) {
      var i = eN[st.k];
      pts.push({ ts: true, k: st.k, node: i, e: E.top[st.k], name: label(i), short: label(i), count: pNet.count[bestKey(st.from, st.to)] }, species(st.to));
    });
    return pts;
  }
  // The ends of the link of a step in the order of the profile.
  function stepEnds(st) { return speciesOf(eA[st.k]) === st.from ? [eA[st.k], eB[st.k]] : [eB[st.k], eA[st.k]]; }
  // The zero of the energies of a profile: its first point, its lowest one, or the lowest minimum
  // of the network.
  function profileReference(pts, how) {
    var least = pts[0];
    if (how === 'network') return { e: 0, text: 'the lowest minimum of the network' };
    if (how === 'lowest') pts.forEach(function (p) { if (p.e < least.e) least = p; });
    return { e: least.e, text: least.short };
  }
  function findProfile() {
    pNet = speciesNet(); pFound = []; pShown = 0; pNote = '';
    var text = pRoute ? pRoute.value.trim() : '', warn = function (t) { pRun++; pOut.innerHTML = '<p class="warn">' + esc(t) + '</p>'; };
    if (text) {
      var way = text.split(/[^A-Za-z0-9]+/).filter(Boolean).map(function (t) { var m = /^S?(\d+)$/i.exec(t); return m && pNet.low[+m[1] - 1] !== undefined ? +m[1] - 1 : t; });
      for (var i = 0; i < way.length; i++) if (typeof way[i] !== 'number') { warn('“' + way[i] + '” is no species shown: give S1, S4, S2, or leave the route empty.'); return; }
      if (way.length < 2) { warn('A route has two species or more, as S1, S4, S2.'); return; }
      var steps = [], missing = [];
      for (var j = 1; j < way.length; j++) {
        var k = pNet.best[bestKey(way[j - 1], way[j])];
        if (k === undefined) missing.push(speciesName(way[j - 1]) + ' and ' + speciesName(way[j]));
        else steps.push({ from: way[j - 1], to: way[j], k: k });
      }
      if (missing.length) { warn('No transition state shown joins ' + missing.join('; ') + '.'); return; }
      pFound = [steps];
      showProfile(0);
      return;
    }
    var a = +pFrom.value, b = +pTo.value;
    if (a === b) { warn('That is one species: choose two.'); return; }
    if (pNet.low[a] === undefined || pNet.low[b] === undefined) { warn('One of the species has no minimum on the surface shown.'); return; }
    var first = lowestPath(a, b, {}, null, pNet.links);
    if (!first) { warn('No transition states shown lead from ' + speciesName(a) + ' to ' + speciesName(b) + '.'); return; }
    var count = Math.max(1, +(pCount && pCount.value) || 1), mode = pMode ? pMode.value : 'any';
    pFound = count > 1 ? lowestPaths(a, b, count, mode, first, pNet.links) : [first];
    if (pFound.length < count && count > 1) pNote = pFound.length === 1 ? 'No other profile of this kind.' : 'Only ' + pFound.length + ' profiles of this kind.';
    showProfile(0);
  }
  // The largest climb along a profile: the transition state that is highest above a species
  // before it.
  function largestClimb(pts) {
    var low = pts[0], best = null;
    pts.forEach(function (p) {
      if (!p.ts) { if (p.e < low.e) low = p; return; }
      if (!best || p.e - low.e > best.d) best = { d: p.e - low.e, from: low, at: p };
    });
    return best;
  }
  // What the network says of the change from one conformer to another of a species.
  function conformerChange(s, c, d, around) {
    if (c === d) return null;
    var way = L <= 20000 ? lowestPath(c, d, {}, null) : null, top = -Infinity, base = D.e[pNet.low[s]];
    if (way) way.forEach(function (st) { top = Math.max(top, E.top[st.k]); });
    return { s: s, from: c, to: d, height: way ? top - base : null, above: way ? top > around : false, unknown: L > 20000 };
  }
  function changesOf(steps) {
    var out2 = [];
    function add(c) { if (c) out2.push(c); }
    steps.forEach(function (st, n) {
      var ends = stepEnds(st);
      if (n === 0) add(conformerChange(st.from, pNet.low[st.from], ends[0], E.top[st.k]));
      else add(conformerChange(st.from, stepEnds(steps[n - 1])[1], ends[0], Math.max(E.top[st.k], E.top[steps[n - 1].k])));
      if (n === steps.length - 1) add(conformerChange(st.to, ends[1], pNet.low[st.to], E.top[st.k]));
    });
    return out2;
  }
  function showProfile(which) {
    pShown = which;
    var run = ++pRun, steps = pFound[which], all = pFound.map(profilePoints), pts = all[which], ref = profileReference(pts, pRef ? pRef.value : 'start'), html = '';
    pathList = { nodes: pts.map(function (p) { return p.node; }), edges: steps.map(function (st) { return st.k; }) };
    refresh();
    if (pFound.length > 1) {
      html += '<div class="alts" role="group" aria-label="Profiles found">' + pFound.map(function (p, n) {
        var c = largestClimb(all[n]);
        return '<button type="button" class="alt' + (n === which ? ' on' : '') + '" data-profile="' + n + '" aria-pressed="' + (n === which) + '"><span class="dot" style="background:' + PROFILE_COLOURS[n % PROFILE_COLOURS.length] + '"></span><b>Profile ' + (n + 1) + '</b> ' + esc([speciesName(p[0].from)].concat(p.map(function (st) { return speciesName(st.to); })).join(' → ')) + ' · largest climb ' + f(c.d) + ' ' + esc(unit) + '</button>';
      }).join('') + '</div>';
    }
    if (pNote) html += '<p class="note">' + esc(pNote) + '</p>';
    var climb = largestClimb(pts), end = pts[pts.length - 1];
    html += '<p>' + esc(speciesName(pts[0].s)) + ' → ' + esc(speciesName(end.s)) + ': ' + steps.length + ' step(s), reaction energy <b>' + f(end.e - pts[0].e) + ' ' + esc(unit) + '</b>; largest climb <b>' + f(climb.d) + ' ' + esc(unit) + '</b>, from ' + esc(speciesName(climb.from.s)) + ' (' + chip(climb.from.node) + ') to ' + chip(climb.at.node) + '. Energies relative to ' + esc(ref.text) + '.</p>';
    html += '<div class="toolrow"><button type="button" class="dl" data-profile-kinetics>Into the kinetics</button><button type="button" class="dl" data-profile-save="svg">SVG</button><button type="button" class="dl" data-profile-save="png">PNG</button><button type="button" class="dl" data-profile-save="csv">CSV</button>' + (D.variables ? '' : '<button type="button" class="dl" data-profile-save="xyz">Structures (xyz)</button>') + '</div>';
    html += '<figure class="profile-figure"><div class="table-wrap">' + levelFigure(all, which, ref.e, !!(pPics && pPics.checked), !!(pAll && pAll.checked)) + '</div></figure>';
    html += '<div class="table-wrap"><table><thead><tr><th>step</th><th>lowest transition state</th><th>of</th><th>barrier (' + esc(unit) + ')</th><th>back (' + esc(unit) + ')</th><th>reaction energy (' + esc(unit) + ')</th><th>conformers it joins</th></tr></thead><tbody>';
    steps.forEach(function (st) {
      var a = pNet.low[st.from], b = pNet.low[st.to], ends = stepEnds(st);
      function conformer(i, low) { return chip(i) + (i === low ? ' (lowest)' : ' (+' + f(D.e[i] - D.e[low]) + ')'); }
      html += '<tr><td>' + speciesName(st.from) + ' ' + chip(a) + ' → ' + speciesName(st.to) + ' ' + chip(b) + '</td><td>' + chip(eN[st.k]) + '</td><td class="num">' + pNet.count[bestKey(st.from, st.to)] + '</td><td class="num">' + f(E.top[st.k] - D.e[a]) + '</td><td class="num">' + f(E.top[st.k] - D.e[b]) + '</td><td class="num">' + f(D.e[b] - D.e[a]) + '</td><td>' + conformer(ends[0], a) + ' and ' + conformer(ends[1], b) + '</td></tr>';
    });
    html += '</tbody></table></div>';
    var changes = changesOf(steps);
    if (changes.length) {
      var high = changes.filter(function (c) { return c.above; });
      html += '<details' + (high.length ? ' open' : '') + '><summary>Changes of conformers that the profile leaves out (' + changes.length + (high.length ? ', ' + high.length + ' higher than the transition states beside them' : '') + ')</summary><ul>' + changes.map(function (c) {
        return '<li' + (c.above ? ' class="warn"' : '') + '>' + speciesName(c.s) + ': ' + chip(c.from) + ' → ' + chip(c.to) + ', ' + (c.unknown ? 'not searched in a network of this size' : c.height === null ? 'nothing in the network joins them' : 'highest point ' + f(c.height) + ' ' + esc(unit) + ' above the lowest conformer' + (c.above ? ', higher than the transition states of the profile beside it' : '')) + '</li>';
      }).join('') + '</ul></details>';
    }
    pOut.innerHTML = html;
    pOut.querySelectorAll('[data-profile]').forEach(function (b) { b.addEventListener('click', function () { showProfile(+b.dataset.profile); }); });
    var into = pOut.querySelector('[data-profile-kinetics]');
    if (into) into.addEventListener('click', function () { toKinetics('species', speciesName(steps[0].from), speciesName(steps[steps.length - 1].to)); });
    pOut.querySelectorAll('[data-profile-save]').forEach(function (b) { b.addEventListener('click', function () { saveProfile(b.dataset.profileSave); }); });
    if (!D.variables && pPics && pPics.checked) {
      var slots = pOut.querySelectorAll('[data-level-pic]'), view = null;
      inTurn(pts.map(function (p) { return p.node; }), function () { return run === pRun && pOut.isConnected; }, function (n, atoms) {
        if (!view) view = viewOf(atoms);
        if (slots[n]) slots[n].innerHTML = structureSvg(atoms, view);
      });
    }
  }
  // A level diagram of the profile `all[shown]` (with the others behind it when `others`), with
  // room for the structures when `pics`. Colours are those of the page where it is shown in it, and
  // the second of each `var(--name,colour)` in a saved file.
  function levelFigure(all, shown, zero, pics, others) {
    var pts = all[shown], n = pts.length, lo = Infinity, hi = -Infinity, list = others ? all : [pts];
    list.forEach(function (p) { n = Math.max(n, p.length); p.forEach(function (q) { lo = Math.min(lo, q.e - zero); hi = Math.max(hi, q.e - zero); }); });
    if (!(hi > lo)) hi = lo + 1;
    var slot = pics ? 148 : 112, bar = 68, left = 64, room = pics ? 106 : 0, top = 44 + room, ph = 260, W = left + slot * n + 12, H = top + ph + 62 + room;
    function X(i) { return left + slot * (i + 0.5); }
    function Y(e) { return top + ph * (hi - (e - zero)) / (hi - lo); }
    function t(x, y, size, text, style, more) { return '<text x="' + x.toFixed(1) + '" y="' + y.toFixed(1) + '" text-anchor="middle" style="font-size:' + size + 'px;fill:var(--fg,#111111);' + (style || '') + '"' + (more || '') + '>' + text + '</text>'; }
    function line(x1, y1, x2, y2, style) { return '<line x1="' + x1.toFixed(1) + '" y1="' + y1.toFixed(1) + '" x2="' + x2.toFixed(1) + '" y2="' + y2.toFixed(1) + '" style="' + style + '"/>'; }
    var svg = '<svg class="levels-figure" viewBox="0 0 ' + W + ' ' + H + '" width="' + W + '" height="' + H + '" role="img" aria-label="Energy profile" xmlns="http://www.w3.org/2000/svg" style="width:100%;max-width:' + W + 'px;min-width:' + Math.round(0.6 * W) + 'px;font-family:system-ui,Segoe UI,Helvetica,Arial,sans-serif">';
    var tk = ticks(lo, hi, 6);
    tk.values.forEach(function (v) {
      var y = Y(v + zero);
      svg += line(left, y, W - 8, y, 'stroke:var(--line,#dddddd);stroke-width:1') + '<text x="' + (left - 6) + '" y="' + (y + 3.5).toFixed(1) + '" text-anchor="end" style="font-size:11px;fill:var(--muted,#555555)">' + v.toFixed(tk.digits) + '</text>';
    });
    svg += '<text transform="translate(15 ' + (top + ph / 2) + ') rotate(-90)" text-anchor="middle" style="font-size:12px;fill:var(--fg,#111111)">Relative energy (' + esc(unit) + ')</text>';
    function draw(p, colour, behind) {
      for (var i = 1; i < p.length; i++) svg += line(X(i - 1) + bar / 2, Y(p[i - 1].e), X(i) - bar / 2, Y(p[i].e), 'stroke:' + colour + ';stroke-width:1.3;stroke-dasharray:4 3' + (behind ? ';opacity:.7' : ''));
      p.forEach(function (q, i) {
        var y = Y(q.e), ts = q.ts, value = f(q.e - zero), name = q.name;
        if (behind && pts[i] && pts[i].node === q.node) return;
        svg += '<g data-node="' + D.id[q.node] + '" tabindex="0" style="cursor:pointer"><title>' + esc(name + (q.sub ? ' ' + q.sub : '') + ', ' + value + ' ' + unit) + '</title>';
        svg += line(X(i) - bar / 2, y, X(i) + bar / 2, y, 'stroke:' + (behind ? colour : ts ? 'var(--s-amber,#d97706)' : 'var(--s-green,#059669)') + ';stroke-width:' + (behind ? 2.5 : 4) + (behind ? ';opacity:.8' : ''));
        if (behind) {
          svg += t(X(i), ts ? y - 6 : y + 13, 10, esc(name) + ' ' + value, 'fill:' + colour + ';opacity:.9');
        } else if (ts) {
          svg += t(X(i), y - 8, 12, value, 'font-weight:700;paint-order:stroke;stroke:var(--bg,#ffffff);stroke-width:2px') + t(X(i), y - 23, 11, esc(name), 'paint-order:stroke;stroke:var(--bg,#ffffff);stroke-width:2px');
          if (pics) svg += '<g data-level-pic="' + i + '" transform="translate(' + (X(i) - 66).toFixed(1) + ' ' + (y - 36 - 100).toFixed(1) + ')"></g>';
        } else {
          var smiles = q.sub || '', most = pics ? 22 : 16;
          if (smiles.length > most) smiles = smiles.slice(0, most - 1) + '…';
          svg += t(X(i), y + 16, 12, value, 'font-weight:700;paint-order:stroke;stroke:var(--bg,#ffffff);stroke-width:2px') + t(X(i), y + 31, 11, esc(name), 'paint-order:stroke;stroke:var(--bg,#ffffff);stroke-width:2px') + t(X(i), y + 44, 9, esc(smiles), 'fill:var(--muted,#555555)');
          if (pics) svg += '<g data-level-pic="' + i + '" transform="translate(' + (X(i) - 66).toFixed(1) + ' ' + (y + 50).toFixed(1) + ')"></g>';
        }
        svg += '</g>';
      });
    }
    if (others) all.forEach(function (p, j) { if (j !== shown) draw(p, PROFILE_COLOURS[j % PROFILE_COLOURS.length], true); });
    draw(pts, 'var(--muted,#555555)', false);
    return svg + '</svg>';
  }
  function saveProfile(kind) {
    var steps = pFound[pShown];
    if (!steps) return;
    var pts = profilePoints(steps), name = 'profile_' + [steps[0].from].concat(steps.map(function (st) { return st.to; })).map(speciesName).join('_');
    if (name.length > 100) name = 'profile_' + speciesName(steps[0].from) + '_' + speciesName(steps[steps.length - 1].to);
    saveLevels(kind, pOut.querySelector('svg.levels-figure'), pts, profileReference(pts, pRef ? pRef.value : 'start'), name);
  }
  // A level diagram `svg` of the points `pts` as a file: the figure, a table, or the structures.
  function saveLevels(kind, svg, pts, ref, name) {
    if (kind === 'csv') {
      var rows = ['position,kind,species,smiles,node,energy_hartree,relative_' + unit.replace(/[^A-Za-z]+/g, '_') + ',relative_to,transition_states'];
      pts.forEach(function (p, n) {
        rows.push([n, kindName(p.node), p.s === undefined ? '' : speciesName(p.s), p.sub ? '"' + p.sub.replace(/"/g, '""') + '"' : '', label(p.node), isFinite(D.abs[p.node]) ? D.abs[p.node].toFixed(10) : '', (p.e - ref.e).toFixed(digits + 2), '"' + ref.text + '"', p.count === undefined ? '' : p.count].join(','));
      });
      save(name + '.csv', rows.join('\n') + '\n');
      return;
    }
    if (kind === 'xyz') {
      var made = [];
      inTurn(pts.map(function (p) { return p.node; }), function () { return true; }, function (n, atoms, comment) {
        var p = pts[n], cell = /Lattice="[^"]*"( *pbc="[^"]*")?/i.exec(comment || '');
        made.push({ atoms: atoms, comment: p.short + (p.ts ? ' ' + kindName(p.node) : p.sub ? ' ' + p.sub : '') + ' energy=' + D.abs[p.node] + ' relative=' + (p.e - ref.e).toFixed(digits) + ' ' + unit + (cell ? ' ' + cell[0] : '') });
      }, function () { if (made.length) save(name + '.xyz', xyzText(made)); });
      return;
    }
    if (!svg) return;
    var text = standalone(svg);
    if (kind === 'svg') { save(name + '.svg', text, 'image/svg+xml'); return; }
    var w = +svg.getAttribute('width'), h = +svg.getAttribute('height'), zoom = Math.min(3, 8000 / Math.max(w, h));
    var image = new Image(), url = URL.createObjectURL(new Blob([text], { type: 'image/svg+xml' }));
    image.onload = function () {
      var canvas = document.createElement('canvas');
      canvas.width = Math.round(w * zoom); canvas.height = Math.round(h * zoom);
      canvas.getContext('2d').drawImage(image, 0, 0, canvas.width, canvas.height);
      URL.revokeObjectURL(url);
      canvas.toBlob(function (blob) { if (blob) save(name + '.png', blob, 'image/png'); }, 'image/png');
    };
    image.src = url;
  }
  // Kinetics of chosen paths: the minima (or species) and transition states of the lowest paths
  // from the starts to the ends, Eyring rate constants of both directions of every link, and the
  // rate constant matrix contraction (RCMC) of that network alone.
  var kLevel = document.getElementById('kpaths-level'), kStart = document.getElementById('kpaths-start'), kEnd = document.getElementById('kpaths-end');
  var kCount = document.getElementById('kpaths-count'), kMode = document.getElementById('kpaths-mode'), kTemp = document.getElementById('kpaths-temperature'), kTime = document.getElementById('kpaths-time');
  var kOut = document.getElementById('kpaths-result'), kLast = null, kNet = document.getElementById('kpaths-network'), superstatesNow = null;
  // The most states that the page contracts (the work grows with the third power).
  var RCMC_MOST = 800;
  // R in the unit of the energies of the page (per K), and k_B / h (1/(s K)).
  var GAS = { 'kcal/mol': 1.987204259e-3, 'kJ/mol': 8.314462618e-3, 'eV': 8.617333262e-5, 'Hartree': 3.166811563e-6 }, KB_H = 2.083661912e10;
  // The rate constant matrix contraction of `n` states with the rates `w` (`w[i * n + j]`: from
  // `j` to `i`, 1/s): the elimination of Grassmann, Taksar and Heyman in the greedy order (the
  // state of the shortest lifetime first), the reference time of every step that of the bounds of
  // Gershgorin, `ln 2 / sqrt(sigma_hat rho_hat)`, and at a time `t` the contraction before the first
  // step whose reference time exceeds `t` (as `run_kinetics -solver rcmc` and the kinetic priority
  // of `run_mapper` do, but for the last step: see rcmcAt). `at(t)` gives the populations from `p0`; `final(p0)` those after every
  // state that has a way out was eliminated (with absorbing states: where the population ends).
  function Contraction(n, w) {
    var d = Float64Array.from(w), alive = new Uint8Array(n).fill(1), order = [], c = new Float64Array(n * n), b = new Float64Array(n * n), rows = [], cols = [], outs = [];
    function out(j) { var s = 0; for (var i = 0; i < n; i++) if (i !== j && alive[i]) s += d[i * n + j]; return s; }
    function pivot() {
      var left = 0, best = -1, bo = 0;
      for (var j = 0; j < n; j++) { if (!alive[j]) continue; left++; var o = out(j); if (best < 0 || o > bo) { best = j; bo = o; } }
      return left > 1 && bo > 0 ? best : -1;
    }
    function eliminate(j) {
      var o = out(j), others = [], row = new Float64Array(n), col = new Float64Array(n);
      for (var i = 0; i < n; i++) if (i !== j && alive[i]) { others.push(i); row[i] = d[j * n + i]; col[i] = d[i * n + j]; }
      others.forEach(function (i) {
        var ci = col[i] / o;
        if (ci === 0) return;
        others.forEach(function (k) { if (k !== i && row[k] !== 0) d[i * n + k] += ci * row[k]; });
      });
      order.forEach(function (s) {
        var csj = c[s * n + j];
        if (csj !== 0) others.forEach(function (k) { c[s * n + k] += csj * row[k] / o; });
        c[s * n + j] = 0;
      });
      others.forEach(function (k) { c[j * n + k] = row[k] / o; });
      order.forEach(function (s) {
        var bjs = b[j * n + s];
        if (bjs !== 0) others.forEach(function (k) { b[k * n + s] += col[k] / o * bjs; });
        b[j * n + s] = 0;
      });
      others.forEach(function (k) { b[k * n + j] = col[k] / o; });
      alive[j] = 0; order.push(j); rows.push(row); cols.push(col); outs.push(o);
    }
    // sigma_hat(K_SS): 1 / min(max (-K_SS)^-1 1, max (-K_SS)^-T 1) from the triangular factors.
    function sigmaHat() {
      var m = order.length, s = order, y = [], x = [], wv = [], z = [];
      if (!m) return Infinity;
      for (var l = 0; l < m; l++) { var v = 1; for (var k = 0; k < l; k++) v += cols[k][s[l]] / outs[k] * y[k]; y[l] = v; }
      for (var k1 = m - 1; k1 >= 0; k1--) { var v1 = y[k1]; for (var l1 = k1 + 1; l1 < m; l1++) v1 += rows[k1][s[l1]] * x[l1]; x[k1] = v1 / outs[k1]; }
      for (var k2 = 0; k2 < m; k2++) { var v2 = 1; for (var l2 = 0; l2 < k2; l2++) v2 += rows[l2][s[k2]] * wv[l2]; wv[k2] = v2 / outs[k2]; }
      for (var k3 = m - 1; k3 >= 0; k3--) { var v3 = wv[k3]; for (var l3 = k3 + 1; l3 < m; l3++) v3 += cols[k3][s[l3]] / outs[k3] * z[l3]; z[k3] = v3; }
      var rho = Math.min(Math.max.apply(null, x), Math.max.apply(null, z));
      return rho > 0 ? 1 / rho : 0;
    }
    function rhoHat() {
      var kept = [], mr = 0, mc = 0;
      for (var i = 0; i < n; i++) if (alive[i]) kept.push(i);
      kept.forEach(function (i) {
        var o = out(i), row = o, col = o;
        kept.forEach(function (k) { if (k !== i) { row += d[i * n + k]; col += d[k * n + i]; } });
        mr = Math.max(mr, row); mc = Math.max(mc, col);
      });
      return Math.min(mr, mc);
    }
    // The populations from p0 as the contraction stands: q = p_T + B p_S, p_T = q / (1^T M), p_S = C p_T.
    function populations(p0) {
      var kept = [], p = new Float64Array(n);
      for (var i = 0; i < n; i++) if (alive[i]) kept.push(i);
      var bsum = order.map(function (s) { var t = 0; kept.forEach(function (a) { t += b[a * n + s]; }); return t; });
      kept.forEach(function (a) {
        var q = p0[a], weight = 1;
        order.forEach(function (s, k) { q += b[a * n + s] * p0[s]; weight += bsum[k] * c[s * n + a]; });
        p[a] = q / weight;
      });
      order.forEach(function (s) { var v = 0; kept.forEach(function (a) { v += c[s * n + a] * p[a]; }); p[s] = v; });
      return p;
    }
    // The superstates as the contraction stands: a state that is left stands for its superstate, and an
    // eliminated state belongs to those it reaches first, with the probabilities `b` (columns that
    // sum to one); `of[i]` is the largest of them and `share[i]` its probability. The rates between the
    // superstates: `d` over the weight `1^T M` of the superstate they leave (its eliminated states are
    // in the steady state with it).
    function superstates() {
      var kept = [], of = new Int32Array(n).fill(-1), share = new Float64Array(n), weight = new Float64Array(n);
      for (var i = 0; i < n; i++) if (alive[i]) { kept.push(i); of[i] = i; share[i] = 1; weight[i] = 1; }
      order.forEach(function (s) {
        var sum = 0;
        kept.forEach(function (a) { var v = b[a * n + s]; sum += v; if (of[s] < 0 || v > share[s]) { of[s] = a; share[s] = v; } });
        kept.forEach(function (a) { weight[a] += sum * c[s * n + a]; });
      });
      var rates = [];
      kept.forEach(function (a) { kept.forEach(function (i) { if (i !== a && d[i * n + a] > 0) rates.push([a, i, d[i * n + a] / weight[a]]); }); });
      return { kept: kept, of: of, share: share, rates: rates };
    }
    return { pivot: pivot, eliminate: eliminate, sigmaHat: sigmaHat, rhoHat: rhoHat, populations: populations, superstates: superstates, order: order };
  }
  function rcmcAt(n, w, p0, times) {
    var first = Contraction(n, w), refs = [];
    for (var j = first.pivot(); j >= 0; j = first.pivot()) {
      first.eliminate(j);
      var sg = first.sigmaHat(), rh = first.rhoHat();
      // A step after which nothing is left to react has no rho_hat. The published rule never takes it
      // (as run_kinetics -solver rcmc), so that the last two states of a connected network would never
      // reach their equilibrium; the page takes it at the relaxation of what it eliminates, ln 2 / sigma_hat.
      refs.push({ state: j, t: sg > 0 ? Math.LN2 / (rh > 0 ? Math.sqrt(sg * rh) : sg) : 0 });
    }
    var sorted = times.map(function (t, i) { return [t, i]; }).sort(function (x, y) { return x[0] - y[0]; }), out = [], second = Contraction(n, w), done = 0;
    sorted.forEach(function (ti) {
      var steps = 0;
      while (steps < refs.length && refs[steps].t <= ti[0]) steps++;
      while (done < steps) { second.eliminate(refs[done].state); done++; }
      out[ti[1]] = second.populations(p0);
    });
    // `last`: the contraction at the largest of the times.
    return { populations: out, steps: refs, last: second };
  }
  function rcmcFinal(n, w, p0) {
    var e = Contraction(n, w);
    for (var j = e.pivot(); j >= 0; j = e.pivot()) e.eliminate(j);
    return e.populations(p0);
  }
  window.moptRcmc = { at: rcmcAt, final: rcmcFinal, contraction: Contraction };
  // The states of the chosen level that `text` names, with their weights: `EQ3, EQ7` (equal
  // shares) or `EQ3=0.7, EQ7=0.3`; species as `S2`.
  function namedStates(text, species, net) {
    var out = [], bad = [];
    text.split(/[,;\s]+/).filter(Boolean).forEach(function (part) {
      var m = /^([^=:]+)(?:[=:]([0-9.eE+-]+))?$/.exec(part.trim());
      if (!m) { bad.push(part); return; }
      var id = m[1].toUpperCase(), weight = m[2] === undefined ? 1 : +m[2], k = -1;
      if (species) { var s = /^S?(\d+)$/.exec(id); if (s && net.low[+s[1] - 1] !== undefined) k = +s[1] - 1; }
      else { if (/^[0-9]+$/.test(id)) id = 'EQ' + id; if (id in byLabel) k = byLabel[id]; }
      if (k < 0 || !(weight >= 0)) bad.push(part); else out.push({ k: k, weight: weight });
    });
    return { states: out, bad: bad };
  }
  function computeKinetics() {
    var species = kLevel && kLevel.value === 'species';
    var net = species ? speciesNet() : { links: links };
    var starts = namedStates(kStart.value, species, net), ends = namedStates(kEnd.value, species, net);
    var warn = function (t) { kOut.innerHTML = '<p class="warn">' + esc(t) + '</p>'; };
    if (starts.bad.length || ends.bad.length) { warn('Not ' + (species ? 'a species shown' : 'a minimum shown') + ': ' + starts.bad.concat(ends.bad).join(', ') + (species ? ' (give S1, S4, ...)' : ' (give EQ12 or 12)')); return; }
    var whole = !!kNet && kNet.value === 'whole';
    if (!starts.states.length || (!ends.states.length && !whole)) { warn(whole ? 'Give at least one start.' : 'Give at least one start and one end.'); return; }
    var T = +kTemp.value, t = +kTime.value;
    if (!(T > 0) || !(t > 0)) { warn('The temperature and the time must be positive.'); return; }
    if (AXIS === 'g' && T !== FREE_T && !setFreeTemperature(T)) { warn('The free energies of this page are those of ' + FREE_T + ' K.'); return; }
    var count = Math.max(1, +kCount.value || 1), mode = kMode ? kMode.value : 'any';
    // The lowest paths from every start to every end, and the states and links on them.
    var inNet = {}, linkSet = {}, missing = [], paths = 0;
    starts.states.forEach(function (a) {
      inNet[a.k] = 1;
      ends.states.forEach(function (bb) {
        if (a.k === bb.k) return;
        var first = lowestPath(a.k, bb.k, {}, null, net.links);
        if (!first) { missing.push((species ? speciesName(a.k) : label(a.k)) + ' → ' + (species ? speciesName(bb.k) : label(bb.k))); return; }
        var found1 = count > 1 ? lowestPaths(a.k, bb.k, count, mode, first, net.links) : [first];
        found1.forEach(function (steps) {
          paths++;
          inNet[a.k] = 1;
          steps.forEach(function (st) { inNet[st.from] = 1; inNet[st.to] = 1; linkSet[st.k] = 1; });
        });
      });
    });
    if (whole) {
      // Everything that a start reaches: all the states of the parts of the network that hold one.
      var queue = starts.states.map(function (a) { return a.k; });
      for (var qh = 0; qh < queue.length; qh++) (net.links[queue[qh]] || []).forEach(function (st) {
        linkSet[st[1]] = 1;
        if (!inNet[st[0]]) { inNet[st[0]] = 1; queue.push(st[0]); }
      });
      if (Object.keys(inNet).length > RCMC_MOST) { warn('The network of these starts has ' + Object.keys(inNet).length + ' states, more than the page contracts (' + RCMC_MOST + '): choose the level of the species or the chosen paths, or use run_kinetics -solver rcmc.'); return; }
    }
    var states = Object.keys(inNet).map(Number).sort(function (x, y) { return x - y; }), n = states.length, index = {};
    states.forEach(function (k, i) { index[k] = i; });
    var energy = function (k) { return species ? D.e[net.low[k]] : D.e[k]; };
    var RT = (GAS[unit] || GAS['kcal/mol']) * T, lnPre = Math.log(KB_H * T), w = new Float64Array(n * n), lnTop = -Infinity, entries = [];
    // Every link of the chosen paths (for species: the lowest transition state between them), both
    // directions; parallel links between two states add up. The transition state is taken no lower
    // than either end (the clamp of run_kinetics).
    var between = species ? function (k) { return [speciesOf(eA[k]), speciesOf(eB[k])]; } : function (k) { return [eA[k], eB[k]]; };
    if (!species && !whole) {
      // Every link between two minima of the network of the paths, not only those on the paths.
      for (var k = 0; k < L; k++) if (index[eA[k]] !== undefined && index[eB[k]] !== undefined && eA[k] !== eB[k] && isFinite(E.top[k])) linkSet[k] = 1;
    }
    Object.keys(linkSet).forEach(function (key) {
      var k = +key, ab = between(k), i = index[ab[0]], j = index[ab[1]];
      if (i === undefined || j === undefined || i === j) return;
      var top = Math.max(E.top[k], energy(ab[0]), energy(ab[1]));
      entries.push([j, i, lnPre - (top - energy(ab[0])) / RT], [i, j, lnPre - (top - energy(ab[1])) / RT]);
    });
    entries.forEach(function (x) { lnTop = Math.max(lnTop, x[2]); });
    entries.forEach(function (x) { if (x[2] - lnTop > -700 && x[2] > -745) w[x[0] * n + x[1]] += Math.exp(x[2]); });
    var p0 = new Float64Array(n), total = 0;
    starts.states.forEach(function (a) { total += a.weight; });
    if (!(total > 0)) { warn('The weights of the starts add up to nothing.'); return; }
    starts.states.forEach(function (a) { p0[index[a.k]] += a.weight / total; });
    var endSet = {};
    // (An end that no path reaches is not in the network.)
    ends.states.forEach(function (bb) { if (index[bb.k] !== undefined) endSet[index[bb.k]] = 1; });
    // With the ends absorbing: no way out of them.
    var absorbing = Float64Array.from(w);
    Object.keys(endSet).forEach(function (e) { for (var i = 0; i < n; i++) absorbing[i * n + +e] = 0; });
    var contracted = rcmcAt(n, w, p0, [t]), reversible = contracted.populations[0], groups = contracted.last.superstates(), kinetic = rcmcAt(n, absorbing, p0, [t]).populations[0], branching = rcmcFinal(n, absorbing, p0);
    // Populations against log10(t), from a picosecond to a hundred times t.
    var times = [], lo = -12, hi = Math.log10(t) + 2;
    for (var x = lo; x <= hi + 1e-9; x += (hi - lo) / 60) times.push(Math.pow(10, x));
    var evolution = rcmcAt(n, w, p0, times).populations;
    kLast = { species: species, states: states, n: n, p0: p0, reversible: reversible, kinetic: kinetic, branching: branching, endSet: endSet, times: times, evolution: evolution, T: T, t: t, energy: energy };
    var name = function (k) { return species ? speciesName(k) + ' (' + chip(net.low[k]) + ')' : chip(k); };
    var plain = function (k) { return species ? speciesName(k) + ' (' + label(net.low[k]) + ')' : label(k); };
    var html = '<p>' + n + ' ' + (species ? 'species' : 'minima') + ' and ' + Object.keys(linkSet).length + ' link(s) ' + (whole ? '(the whole network of the starts)' : 'from ' + paths + ' path(s)') + ' at ' + T + ' K' + (missing.length ? '; nothing joins ' + esc(missing.join(', ')) : '') + '. Rate constants of Eyring from the energies of the page (' + esc(unit) + (AXIS === 'g' ? ', free energies' : '') + '); the starts hold ' + starts.states.map(function (a) { return esc(plain(a.k)) + ' ' + pct(p0[index[a.k]]); }).join(', ') + ' at the beginning.</p>';
    var sumEnds = 0;
    Object.keys(endSet).forEach(function (e) { sumEnds += branching[+e]; });
    if (ends.states.length) {
    html += '<div class="table-wrap"><table><thead><tr><th>end</th><th>relative (' + esc(unit) + ')</th><th>kinetic branching ratio</th><th>reached when the ends absorb</th><th>at ' + esc(t.toExponential(2)) + ' s, the ends absorbing</th><th>at ' + esc(t.toExponential(2)) + ' s, reversible</th></tr></thead><tbody>';
    ends.states.forEach(function (bb) {
      var i = index[bb.k];
      if (i === undefined) return;
      html += '<tr><td>' + name(bb.k) + '</td><td class="num">' + f(energy(bb.k)) + '</td><td class="num">' + (sumEnds > 0 ? pct(branching[i] / sumEnds) : '—') + '</td><td class="num">' + pct(branching[i]) + '</td><td class="num">' + pct(kinetic[i]) + '</td><td class="num">' + pct(reversible[i]) + '</td></tr>';
    });
    html += '</tbody></table></div><p class="note">The kinetic branching ratio is the share of the population that reaches each end first when the ends absorb (the splitting probabilities of the network used: the ratio of the products under kinetic control), and the column beside it the same of the whole population (the rest never reaches an end: a state without a way to one). The populations at the time are those of RCMC, with the ends absorbing and as they are (the reverse reactions out of the ends allowed).' + (ends.states.length < 2 ? ' With one end the ratio is 100 %: name several ends to compare them.' : '') + '</p>';
    }
    html += superstateTable(groups, { n: n, states: states, p0: p0, now: reversible, name: name, energy: energy, t: t, species: species });
    var order = states.map(function (k, i) { return i; }).sort(function (x, y) { return reversible[y] - reversible[x]; });
    html += '<details><summary>Every ' + (species ? 'species' : 'minimum') + ' of the network used (' + n + ')</summary><div class="table-wrap"><table><thead><tr><th>' + (species ? 'species' : 'minimum') + '</th><th>relative (' + esc(unit) + ')</th><th>at the start</th><th>at ' + esc(t.toExponential(2)) + ' s, reversible</th><th>at ' + esc(t.toExponential(2)) + ' s, the ends absorbing</th></tr></thead><tbody>' + order.map(function (i) {
      return '<tr><td>' + name(states[i]) + (endSet[i] ? ' <span class="muted">end</span>' : '') + '</td><td class="num">' + f(energy(states[i])) + '</td><td class="num">' + pct(p0[i]) + '</td><td class="num">' + pct(reversible[i]) + '</td><td class="num">' + pct(kinetic[i]) + '</td></tr>';
    }).join('') + '</tbody></table></div></details>';
    // The populations of the starts, the ends, and the largest others against log10(t).
    var shown = states.map(function (k, i) { return i; }).filter(function (i) { return p0[i] > 0 || endSet[i]; });
    order.forEach(function (i) { if (shown.length < 8 && shown.indexOf(i) < 0) shown.push(i); });
    var series = shown.map(function (i) { return { points: times.map(function (tt, m) { return [Math.log10(tt), evolution[m][i]]; }), label: plain(states[i]) }; });
    html += '<h4>Populations against time (reversible)</h4>' + populationChart(series);
    html += '<div class="toolrow"><button type="button" class="dl" data-kpaths-save>Populations (CSV)</button></div>';
    kOut.innerHTML = html;
    var saveButton1 = kOut.querySelector('[data-kpaths-save]');
    if (saveButton1) saveButton1.addEventListener('click', function () {
      var head = ['log10_t_s'].concat(states.map(function (k) { return species ? speciesName(k) : label(k); }));
      var rows = [head.join(',')].concat(times.map(function (tt, m) { return [Math.log10(tt).toFixed(4)].concat(Array.from(evolution[m]).map(function (v) { return v.toExponential(6); })).join(','); }));
      rows.push('# at ' + t + ' s, the ends absorbing: ' + Array.from(kinetic).map(function (v) { return v.toExponential(6); }).join(','));
      rows.push('# reached when the ends absorb: ' + Array.from(branching).map(function (v) { return v.toExponential(6); }).join(','));
      save('kinetics_of_paths.csv', rows.join('\n') + '\n');
    });
  }
  // The superstates of the contraction at the time: the states that change into each other faster
  // than that are one, named by the state that is left of it.
  function superstateTable(g, r) {
    var members = {}, total = {}, start = {}, slowest = {}, to = {};
    g.kept.forEach(function (a) { members[a] = []; total[a] = 0; start[a] = 0; slowest[a] = 0; });
    for (var i = 0; i < r.n; i++) { var a1 = g.of[i]; if (a1 < 0) continue; members[a1].push(i); total[a1] += r.now[i]; start[a1] += r.p0[i]; }
    g.rates.forEach(function (x) { slowest[x[0]] += x[2]; if (!to[x[0]] || x[2] > to[x[0]][1]) to[x[0]] = [x[1], x[2]]; });
    var order = g.kept.slice().sort(function (x, y) { return total[y] - total[x] || x - y; }), shared = 0;
    for (var j = 0; j < r.n; j++) if (g.share[j] < 0.9) shared++;
    var html = '<h4>Superstates at ' + esc(r.t.toExponential(2)) + ' s</h4><p class="note">' + g.kept.length + ' superstate(s) of ' + r.n + ' ' + (r.species ? 'species' : 'minima') + ': the contraction joins the states that change into each other within about this time. Each superstate is named by the state that is left of it; an eliminated state is listed where it goes first with the largest probability' + (shared ? ' (for ' + shared + ' of them this is below 90 %: they stand between superstates)' : '') + '. A longer time joins more.' + (r.species ? '' : ' “Colour: superstates (RCMC)” above the figures shows them.') + '</p>';
    html += '<div class="table-wrap"><table data-superstates><thead><tr><th>superstate</th><th>states</th><th>lowest (' + esc(unit) + ')</th><th>at the start</th><th>at the time</th><th>leaves with (1/s)</th><th>mostly to</th><th>its states</th></tr></thead><tbody>';
    order.slice(0, 60).forEach(function (a) {
      var list = members[a].slice().sort(function (x, y) { return r.energy(r.states[x]) - r.energy(r.states[y]); });
      html += '<tr><td>' + r.name(r.states[a]) + '</td><td class="num">' + list.length + '</td><td class="num">' + f(r.energy(r.states[list[0]])) + '</td><td class="num">' + pct(start[a]) + '</td><td class="num">' + pct(total[a]) + '</td><td class="num">' + (slowest[a] > 0 ? slowest[a].toExponential(2) : '—') + '</td><td>' + (to[a] ? r.name(r.states[to[a][0]]) : '—') + '</td><td>' + list.slice(0, 8).map(function (x) { return r.name(r.states[x]); }).join(' ') + (list.length > 8 ? ' … ' + (list.length - 8) + ' more' : '') + '</td></tr>';
    });
    html += '</tbody></table></div>' + (order.length > 60 ? '<p class="more">The 60 most populated superstates.</p>' : '');
    if (!r.species) {
      var of = {};
      order.forEach(function (a, q) { members[a].forEach(function (x) { of[r.states[x]] = q; }); });
      superstatesNow = { of: of, names: order.map(function (a) { return label(r.states[a]); }), sizes: order.map(function (a) { return members[a].length; }), time: r.t };
      document.dispatchEvent(new CustomEvent('mopt-superstates'));
    }
    return html;
  }
  // Lines of populations against log10(t) with a legend.
  function populationChart(series) {
    var w1 = 640, h1 = 260, Lm = 56, Rm = 150, Tm = 14, Bm = 40, pw = w1 - Lm - Rm, ph = h1 - Tm - Bm, x0 = series[0].points[0][0], x1 = series[0].points[series[0].points.length - 1][0];
    function X(v) { return (Lm + pw * (v - x0) / (x1 - x0)).toFixed(1); }
    function Y(v) { return (Tm + ph * (1 - v)).toFixed(1); }
    var svg = '<svg class="netfig profile" viewBox="0 0 ' + w1 + ' ' + h1 + '" role="img" aria-label="Populations against time" xmlns="http://www.w3.org/2000/svg">';
    [0, 0.25, 0.5, 0.75, 1].forEach(function (v) { svg += '<line class="grid" x1="' + Lm + '" x2="' + (Lm + pw) + '" y1="' + Y(v) + '" y2="' + Y(v) + '"/><text class="tick" x="' + (Lm - 5) + '" y="' + (+Y(v) + 3.5) + '" text-anchor="end">' + v.toFixed(2) + '</text>'; });
    for (var v = Math.ceil(x0); v <= x1; v += 2) svg += '<text class="tick" x="' + X(v) + '" y="' + (Tm + ph + 14) + '" text-anchor="middle">' + v + '</text>';
    svg += '<text class="axis-title" x="' + (Lm + pw / 2) + '" y="' + (h1 - 6) + '" text-anchor="middle">log10(t / s)</text><text class="axis-title" transform="translate(14 ' + (Tm + ph / 2) + ') rotate(-90)" text-anchor="middle">Population</text>';
    series.forEach(function (sr, i) {
      var colour = PROFILE_COLOURS[i % PROFILE_COLOURS.length];
      svg += '<polyline points="' + sr.points.map(function (p) { return X(p[0]) + ',' + Y(p[1]); }).join(' ') + '" style="fill:none;stroke:' + colour + ';stroke-width:2"/>';
      svg += '<line x1="' + (Lm + pw + 10) + '" x2="' + (Lm + pw + 28) + '" y1="' + (Tm + 8 + 16 * i) + '" y2="' + (Tm + 8 + 16 * i) + '" style="stroke:' + colour + ';stroke-width:3"/><text class="tick" x="' + (Lm + pw + 32) + '" y="' + (Tm + 12 + 16 * i) + '">' + esc(sr.label) + '</text>';
    });
    return svg + '</svg>';
  }
  if (kOut && kStart && kEnd) {
    document.getElementById('kpaths-compute').addEventListener('click', computeKinetics);
    [kStart, kEnd, kTemp, kTime].forEach(function (el) { el.addEventListener('keydown', function (e) { if (e.key === 'Enter') computeKinetics(); }); });
    if (kNet) kNet.addEventListener('change', function () {
      // The whole network needs a start alone: by default the lowest minimum or species.
      if (kNet.value === 'whole' && !kStart.value.trim()) kStart.value = kLevel && kLevel.value === 'species' ? 'S1' : label(LOW);
      [kCount, kMode].forEach(function (el) { if (el) el.disabled = kNet.value === 'whole'; });
    });
    if (kLevel) kLevel.addEventListener('change', function () { kStart.value = ''; kEnd.value = ''; kOut.innerHTML = ''; });
  }
  // From the path and the profile: their start and end into the kinetics.
  function toKinetics(level, start, end) {
    if (!kOut) return;
    if (kLevel && kLevel.value !== level) { kLevel.value = level; kStart.value = ''; kEnd.value = ''; }
    var add = function (input, name) { var have = input.value.split(/[,;\s]+/).filter(Boolean).map(function (x) { return x.split(/[=:]/)[0].toUpperCase(); }); if (have.indexOf(name.toUpperCase()) < 0) input.value = (input.value.trim() ? input.value.trim() + ', ' : '') + name; };
    add(kStart, start); add(kEnd, end);
    var section = document.getElementById('kinetics-paths');
    if (section) section.scrollIntoView({ behavior: still() ? 'auto' : 'smooth', block: 'start' });
  }
  // A figure as a file of its own: on white, with the colours of the light page.
  function standalone(svg) {
    var text = new XMLSerializer().serializeToString(svg).replace(/var\(--[a-z-]+, *(#[0-9a-fA-F]{6}|rgba?\([^)]*\))\)/g, '$1').replace(/ (data-node|data-level-pic|tabindex)="[^"]*"/g, '').replace(/cursor: ?pointer;?/g, '').replace(/width:100%;max-width:\d+px;min-width:\d+px;/, '');
    return '<?xml version="1.0" encoding="UTF-8"?>\n' + text.replace(/^(<svg[^>]*>)/, '$1<rect width="100%" height="100%" style="fill:#ffffff"/>') + '\n';
  }
  if (pFrom && pTo && pOut) {
    document.getElementById('sprofile-find').addEventListener('click', findProfile);
    document.getElementById('sprofile-swap').addEventListener('click', function () { var v = pFrom.value; pFrom.value = pTo.value; pTo.value = v; findProfile(); });
    if (pRoute) pRoute.addEventListener('keydown', function (e) { if (e.key === 'Enter') findProfile(); });
    [pFrom, pTo, pCount, pMode].forEach(function (el) { if (el) el.addEventListener('change', function () { if (pFound.length) findProfile(); }); });
    [pRef, pPics, pAll].forEach(function (el) { if (el) el.addEventListener('change', function () { if (pFound.length) showProfile(pShown); }); });
  }

  // The tables, a page at a time.
  function Pager(name, rows, render) {
    var bar = document.querySelector('[data-pager="' + name + '"]'), tbody = document.querySelector('#' + name + '-table tbody');
    if (!bar || !tbody) return null;
    bar.innerHTML = '<input type="search" placeholder="Filter by label" aria-label="Filter the table by label"><button type="button" class="dl" data-p="-1">Previous</button><span class="pageinfo"></span><button type="button" class="dl" data-p="1">Next</button>';
    var input = bar.querySelector('input'), info = bar.querySelector('.pageinfo'), page = 0, size = 100, shown = rows;
    function show() {
      var pages = Math.max(1, Math.ceil(shown.length / size));
      page = Math.max(0, Math.min(page, pages - 1));
      var html = '', end = Math.min(shown.length, (page + 1) * size);
      for (var j = page * size; j < end; j++) html += render(shown[j]);
      tbody.innerHTML = html;
      info.textContent = (shown.length ? (page * size + 1) + '–' + end : '0') + ' of ' + shown.length;
    }
    // The rows of the nodes of the species and the group chosen whose label has the text of
    // the filter.
    function choose() {
      var q = input.value.trim().toUpperCase();
      shown = rows.filter(function (i) { return inSpecies(i) && (!q || label(i).toUpperCase().indexOf(q) >= 0); });
    }
    input.addEventListener('input', function () { choose(); page = 0; show(); });
    bar.addEventListener('click', function (e) { var b = e.target.closest && e.target.closest('[data-p]'); if (b) { page += +b.dataset.p; show(); } });
    return { show: show, filter: function () { choose(); page = 0; show(); } };
  }
  function cls(i) { return (i === chosen ? ' sel' : '') + (pathList.nodes.indexOf(i) >= 0 ? ' on-path' : ''); }
  var minimaRows = [], tsRows = [];
  for (var i6 = 0; i6 < N; i6++) { if (i6 < M) minimaRows.push(i6); else if (D.kind[i6] === 1) tsRows.push(i6); }
  // The minima by their population (that of the kinetics where the run has one, else the
  // Boltzmann one), the largest first; equal ones from the lowest energy (the order of the data).
  minimaRows.sort(function (a, b) { return ((D.pop[b] || 0) - (D.pop[a] || 0)) || a - b; });
  var pm = Pager('minima', minimaRows, function (i) {
    var id = D.id[i], fr = D.freq[id] ? D.freq[id].slice(0, 3).map(wave).join(', ') : '—';
    return '<tr data-node="' + id + '" tabindex="0" class="' + cls(i) + '"><td>' + named(i) + '</td><td class="num">' + f(D.e[i]) + '</td><td class="num">' + D.abs[i].toFixed(8) + '</td><td class="num">' + pct(D.pop[i]) + '</td>' + (D.boltz ? '<td class="num">' + pct(D.boltz[i]) + '</td>' : '') + '<td class="num">' + (i === LOW ? '—' : (D.reach[i] === null ? 'not joined' : f(D.reach[i]))) + '</td><td>' + fr + '</td><td class="num">' + D.visits[i] + '</td><td>' + (D.job[i] < 0 ? 'input' : 'job ' + D.job[i]) + '</td><td>' + (D.excluded[id] ? esc(D.excluded[id]) : '') + '</td><td>' + get('node:' + id, 'xyz') + '</td></tr>';
  });
  var pt = Pager('ts', tsRows, function (i) {
    var id = D.id[i], k = firstLink[i];
    if (k < 0) {
      var fr = D.freq[id] ? wave(D.freq[id][0]) : '—';
      return '<tr data-node="' + id + '" tabindex="0" class="' + cls(i) + '"><td>' + named(i) + '</td><td class="num">' + f(D.e[i]) + '</td><td class="num">' + D.abs[i].toFixed(8) + '</td><td>— (joins no two minima shown)</td><td class="num">—</td><td class="num">—</td><td class="num">' + fr + '</td><td></td><td>' + get('node:' + id, 'xyz') + '</td></tr>';
    }
    return '<tr data-node="' + id + '" tabindex="0" class="' + cls(i) + '"><td>' + named(i) + '</td><td class="num">' + f(D.e[i]) + '</td><td class="num">' + D.abs[i].toFixed(8) + '</td><td>' + label(eA[k]) + ' → ' + label(eB[k]) + '</td><td class="num">' + f(E.b0[k]) + '</td><td class="num">' + f(E.b1[k]) + '</td><td class="num">' + imaginary(id, k) + '</td><td>' + (E.tree[k] ? '✓' : '') + '</td><td>' + get('node:' + id, 'xyz') + (held('irc:' + k) ? ' · ' + get('irc:' + k, 'IRC') : '') + '</td></tr>';
  });
  [pm, pt].forEach(function (p) { if (p) pagers.push(p); });

  // What the figures and tables show: the list of the species, the groups of connected
  // stationary points and of species, the disconnectivity graph and the energy diagram of what
  // is chosen, the section of the species, the focus view, and all of it in the address of the
  // page (#view=graph&species=S1,S4&group=P2&focus=EQ3&steps=2), so that a view can be sent.
  var unitText = esc(unit), spMembers = [], spPop = [], spLow = [], groupsP = [], groupsS = [];
  for (var s0 = 0; s0 < NS; s0++) { spMembers.push([]); spPop.push(0); spLow.push(Infinity); }
  for (var i7 = 0; i7 < M; i7++) {
    var s7 = speciesOf(i7), c7 = D.component[i7];
    if (s7 !== undefined) { spMembers[s7].push(i7); spPop[s7] += D.pop[i7]; spLow[s7] = Math.min(spLow[s7], D.e[i7]); }
    if (c7 >= 0) { var g7 = groupsP[c7] = groupsP[c7] || { n: 0, low: Infinity, pop: 0, first: i7 }; g7.n++; g7.low = Math.min(g7.low, D.e[i7]); g7.pop += D.pop[i7]; }
  }
  for (var s8 = 0; s8 < NS; s8++) {
    var gk = D.species_group[s8], g8 = groupsS[gk] = groupsS[gk] || { n: 0, minima: 0, low: Infinity, pop: 0, first: s8 };
    g8.n++; g8.minima += spMembers[s8].length; g8.low = Math.min(g8.low, spLow[s8]); g8.pop += spPop[s8];
  }
  // The lowest energies of the species and of the groups on the axis shown, again on a change of
  // the axis (a node without a value of the axis is passed over).
  function speciesLows() {
    var k, j, g;
    for (k = 0; k < NS; k++) {
      spLow[k] = Infinity;
      for (j = 0; j < spMembers[k].length; j++) if (D.e[spMembers[k][j]] < spLow[k]) spLow[k] = D.e[spMembers[k][j]];
    }
    groupsP.forEach(function (gp) { gp.low = Infinity; });
    for (j = 0; j < M; j++) { g = groupsP[D.component[j]]; if (g && D.e[j] < g.low) g.low = D.e[j]; }
    groupsS.forEach(function (gs) { gs.low = Infinity; });
    for (k = 0; k < NS; k++) { g = groupsS[D.species_group[k]]; if (g && spLow[k] < g.low) g.low = spLow[k]; }
  }
  // Whether the species k is shown: chosen, and in the group chosen (of the species, or with a
  // conformer in the group of stationary points chosen).
  function speciesShown(k) {
    if (SEL && !SEL[k]) return false;
    if (!GROUP) return true;
    if (GROUP.kind === 's') return D.species_group[k] === GROUP.k;
    return spMembers[k].some(function (i) { return D.component[i] === GROUP.k; });
  }
  function filterWords() {
    var w = [];
    if (SEL) { var ks = Object.keys(SEL).map(Number).sort(function (p, q) { return p - q; }); w.push(ks.length + ' of ' + NS + ' species' + (ks.length && ks.length <= 6 ? ' (' + ks.map(function (k) { return 'S' + (k + 1); }).join(', ') + ')' : '')); }
    if (GROUP) w.push((GROUP.kind === 'p' ? 'the group of stationary points P' : 'the group of species G') + (GROUP.k + 1));
    return w.length ? w.join(' in ') : 'everything';
  }
  function writeHash() {
    if (!touched) return;
    var parts = [], v = document.querySelector('.view-panel.active');
    if (v) parts.push('view=' + v.dataset.view);
    if (SEL) parts.push('species=' + Object.keys(SEL).map(function (k) { return 'S' + (+k + 1); }).join(','));
    if (GROUP) parts.push('group=' + (GROUP.kind === 'p' ? 'P' : 'G') + (GROUP.k + 1));
    if (FOCUS > 0) parts.push('focus=' + label(FOCUS));
    if (HOPS !== 2) parts.push('steps=' + (HOPS >= ALL_STEPS ? 'all' : HOPS));
    if (barrierInput && +barrierInput.value < 100) parts.push('barrier=' + barrierInput.value);
    var open = Object.keys(OPEN);
    if (open.length) parts.push('open=' + open.map(function (k) { return 'S' + (+k + 1); }).join(','));
    try { history.replaceState(null, '', '#' + parts.join('&')); } catch (e) { /* no history here */ }
  }

  // The list of the species: searched by SMILES or name, ticked one by one or all at once.
  var picker = document.querySelector('[data-species-picker]'), pickList = picker && picker.querySelector('[data-species-list]'), pickSearch = picker && picker.querySelector('[data-species-search]');
  function picked(k) { return !SEL || !!SEL[k]; }
  function countPicked() {
    var c = picker && picker.querySelector('[data-species-count]');
    if (!c) return;
    var n = 0;
    for (var k = 0; k < NS; k++) if (picked(k)) n++;
    c.textContent = SEL ? n + ' of ' + NS : 'all ' + NS;
  }
  function renderPicker() {
    if (!pickList) return;
    var q = pickSearch.value.trim().toUpperCase(), html = '', listed = 0;
    for (var k = 0; k < NS; k++) {
      var name = 'S' + (k + 1);
      if (q && name !== q && D.species[k].toUpperCase().indexOf(q) < 0) continue;
      if (++listed > 500) { html += '<p class="more">The first 500; the filter finds the others.</p>'; break; }
      html += '<label class="pick"><input type="checkbox" data-pick-species="' + k + '"' + (picked(k) ? ' checked' : '') + '> <b>' + name + '</b> <code>' + esc(D.species[k]) + '</code> <span class="muted">' + spMembers[k].length + ' conformer(s) · lowest ' + f(spLow[k]) + ' ' + unitText + ' · ' + pct(spPop[k]) + '</span></label>';
    }
    pickList.innerHTML = html || '<p class="note">No species has that text.</p>';
    countPicked();
  }
  function syncPicker() {
    if (!pickList) return;
    pickList.querySelectorAll('[data-pick-species]').forEach(function (b) { b.checked = picked(+b.dataset.pickSpecies); });
    countPicked();
  }
  function setSel(next) {
    var n = 0;
    for (var k in next) if (next[k]) n++;
    SEL = n === NS ? null : next; touched = true; applyFilter();
  }
  if (picker) {
    pickSearch.addEventListener('input', renderPicker);
    pickList.addEventListener('change', function (e) {
      var b = e.target.closest && e.target.closest('[data-pick-species]');
      if (!b) return;
      var next = {};
      for (var k = 0; k < NS; k++) if (picked(k)) next[k] = 1;
      if (b.checked) next[+b.dataset.pickSpecies] = 1; else delete next[+b.dataset.pickSpecies];
      setSel(next);
    });
    picker.addEventListener('click', function (e) {
      var b = e.target.closest && e.target.closest('[data-pick]');
      if (!b) return;
      var next = {}, how = b.dataset.pick;
      if (how === 'all') { SEL = null; touched = true; applyFilter(); return; }
      if (how === 'invert') for (var k = 0; k < NS; k++) { if (!picked(k)) next[k] = 1; }
      if (how === 'listed') pickList.querySelectorAll('[data-pick-species]').forEach(function (x) { next[+x.dataset.pickSpecies] = 1; });
      setSel(next);
    });
  }

  // The groups: the stationary points that the links join (P1 holds the lowest minimum), and
  // the species that transition states join (G1); one at a time, or all.
  var groupSelect = document.querySelector('[data-group-select]'), groupKeys = [''];
  function groupKey(g) { return g ? g.kind + g.k : ''; }
  function parseGroup(v) { var m = /^([ps])(\d+)$/.exec(v || ''); return m ? { kind: m[1], k: +m[2] } : null; }
  // The options of the groups, with the lowest energy of each on the axis shown (written again on
  // a change of the axis, the choice kept).
  function groupOptions() {
    if (!groupSelect) return;
    var gh = '<option value="">All groups</option>', was = groupSelect.value;
    groupKeys = [''];
    if (groupsP.length > 1) {
      gh += '<optgroup label="Connected stationary points">';
      groupsP.forEach(function (g, k) { groupKeys.push('p' + k); gh += '<option value="p' + k + '">P' + (k + 1) + ' · ' + g.n + ' minima · lowest ' + f(g.low) + ' ' + unitText + ' (' + esc(label(g.first)) + ') · ' + pct(g.pop) + '</option>'; });
      gh += '</optgroup>';
    }
    if (groupsS.length > 1) {
      gh += '<optgroup label="Connected species">';
      groupsS.forEach(function (g, k) { groupKeys.push('s' + k); gh += '<option value="s' + k + '">G' + (k + 1) + ' · ' + g.n + ' species, ' + g.minima + ' minima · lowest ' + f(g.low) + ' ' + unitText + ' (S' + (g.first + 1) + ') · ' + pct(g.pop) + '</option>'; });
      gh += '</optgroup>';
    }
    groupSelect.innerHTML = gh;
    if (was && groupKeys.indexOf(was) >= 0) groupSelect.value = was;
  }
  if (groupSelect) {
    groupOptions();
    groupSelect.addEventListener('change', function () { GROUP = parseGroup(groupSelect.value); touched = true; applyFilter(); });
    document.querySelectorAll('[data-group-step]').forEach(function (b) {
      b.addEventListener('click', function () {
        var n = groupKeys.length, at0 = Math.max(0, groupKeys.indexOf(groupKey(GROUP)));
        if (n < 2) return;
        GROUP = parseGroup(groupKeys[(at0 + +b.dataset.groupStep + n) % n]); touched = true; applyFilter();
      });
    });
  }

  // The disconnectivity graph and the energy diagram of what is chosen, drawn here (those of
  // the whole network are the figures of the page).
  function shownMinima() {
    var out = [], most = D.figure_minima || 300;
    for (var i = 0; i < M && out.length < most; i++) if (onSurface(i) && inSpecies(i)) out.push(i);
    return out;
  }
  function linksAmong(isIn) {
    var out = [];
    for (var k = 0; k < L; k++) if (eA[k] < M && eB[k] < M && eA[k] !== eB[k] && isIn[eA[k]] && isIn[eB[k]] && isFinite(E.top[k])) out.push(k);
    return out.sort(function (p, q) { return E.top[p] - E.top[q]; });
  }
  function frame(lo, hi) {
    var w = 760, h = 440, Lm = 62, R = 14, T = 14, B = 30, ph = h - T - B;
    var y = function (v) { return +(T + ph * (1 - (v - lo) / Math.max(hi - lo, 1e-12))).toFixed(1); };
    var svg = '<svg class="netfig" viewBox="0 0 ' + w + ' ' + h + '" role="img" aria-label="Figure of the minima chosen" xmlns="http://www.w3.org/2000/svg">', t = ticks(lo, hi, 6);
    t.values.forEach(function (v) { svg += '<line class="grid" x1="' + Lm + '" x2="' + (w - R) + '" y1="' + y(v) + '" y2="' + y(v) + '"/><text class="tick" x="' + (Lm - 5) + '" y="' + (y(v) + 3.5) + '" text-anchor="end">' + v.toFixed(t.digits) + '</text>'; });
    svg += '<text class="axis-title" transform="translate(14 ' + (T + ph / 2) + ') rotate(-90)" text-anchor="middle">Relative energy (' + unitText + ')</text>';
    return { head: svg, y: y, x0: Lm + 14, x1: w - R - 14, bottom: h - 6 };
  }
  function diamond(x, y, r, i) {
    var c = scale(Math.max(0, Math.min(1, D.e[i] / eTop)));
    return '<path class="node" data-node="' + D.id[i] + '" fill="' + c + '" d="M' + x.toFixed(1) + ',' + (y - r).toFixed(1) + 'L' + (x + r).toFixed(1) + ',' + y.toFixed(1) + 'L' + x.toFixed(1) + ',' + (y + r).toFixed(1) + 'L' + (x - r).toFixed(1) + ',' + y.toFixed(1) + 'Z"><title>' + esc(label(i)) + ' · ' + f(D.e[i]) + ' ' + unitText + '</title></path>';
  }
  // Every minimum a line from its energy up to where its basin merges with another, at the
  // lowest transition state between them (union-find over the links, lowest first).
  function dgFigure(ms) {
    if (!ms.length) return '<p class="note">No minimum is shown.</p>';
    var isIn = new Uint8Array(N), at1 = {}, nodes = [], ks;
    ms.forEach(function (i, q) { isIn[i] = 1; at1[i] = q; nodes.push({ e: D.e[i], kids: [], i: i, low: D.e[i] }); });
    ks = linksAmong(isIn);
    var uf = ms.map(function (_, q) { return q; }), top = uf.slice();
    function find(q) { while (uf[q] !== q) { uf[q] = uf[uf[q]]; q = uf[q]; } return q; }
    ks.forEach(function (k) {
      var a = find(at1[eA[k]]), b = find(at1[eB[k]]);
      if (a === b) return;
      nodes.push({ e: E.top[k], kids: [top[a], top[b]], i: -1, t: eN[k], low: Math.min(nodes[top[a]].low, nodes[top[b]].low) });
      uf[b] = a; top[a] = nodes.length - 1;
    });
    var roots = [], lo = Infinity, hi = -Infinity, order = 0, xs = [], up = [];
    ms.forEach(function (_, q) { if (find(q) === q) roots.push(top[q]); });
    roots.sort(function (p, q) { return nodes[p].low - nodes[q].low; });
    nodes.forEach(function (n, t) { lo = Math.min(lo, n.e); hi = Math.max(hi, n.e); n.kids.forEach(function (c) { up[c] = t; }); });
    var ceil = hi + 0.08 * Math.max(hi - lo, 1e-6), stack = roots.slice().reverse();
    // The leaves in the order of a walk that takes the lower branch first.
    var seen = new Uint8Array(nodes.length);
    while (stack.length) {
      var t = stack.pop(), n = nodes[t];
      if (n.i >= 0) { xs[t] = order++; continue; }
      if (!seen[t]) { seen[t] = 1; n.kids.sort(function (p, q) { return nodes[p].low - nodes[q].low; }); stack.push(t, n.kids[1], n.kids[0]); continue; }
      xs[t] = (xs[n.kids[0]] + xs[n.kids[1]]) / 2;
    }
    var fr = frame(lo, ceil), X = function (v) { return fr.x0 + (fr.x1 - fr.x0) * (order > 1 ? v / (order - 1) : 0.5); }, svg = fr.head, marks = '';
    nodes.forEach(function (n, t) {
      var x = X(xs[t]).toFixed(1), y = fr.y(n.e), yTop = fr.y(up[t] !== undefined ? nodes[up[t]].e : ceil);
      if (n.i >= 0) {
        svg += '<line class="dg-line" data-node="' + D.id[n.i] + '" x1="' + x + '" x2="' + x + '" y1="' + y + '" y2="' + yTop + '"><title>' + esc(label(n.i)) + ' · ' + f(n.e) + ' ' + unitText + '</title></line>';
        if (order <= 60) svg += '<text class="lbl" x="' + x + '" y="' + (y + 11) + '" text-anchor="middle">' + esc(label(n.i)) + '</text>';
      } else {
        svg += '<line class="dg-line" x1="' + x + '" x2="' + x + '" y1="' + y + '" y2="' + yTop + '"/><line class="dg-line" x1="' + X(xs[n.kids[0]]).toFixed(1) + '" x2="' + X(xs[n.kids[1]]).toFixed(1) + '" y1="' + y + '" y2="' + y + '"/>';
        marks += diamond(+x, y, 3.5, n.t);
      }
    });
    return svg + marks + '</svg>';
  }
  // The minima side by side, lowest first; every link between two of them through its
  // transition state above their middle.
  function diagramFigure(ms) {
    if (!ms.length) return '<p class="note">No minimum is shown.</p>';
    var isIn = new Uint8Array(N), slot = {}, lo = Infinity, hi = -Infinity;
    ms.forEach(function (i, q) { isIn[i] = 1; slot[i] = q; lo = Math.min(lo, D.e[i]); hi = Math.max(hi, D.e[i]); });
    var ks = linksAmong(isIn);
    ks.forEach(function (k) { hi = Math.max(hi, E.top[k]); });
    var fr = frame(lo, hi + 0.06 * Math.max(hi - lo, 1e-6)), n = ms.length, svg = fr.head, marks = '';
    var X = function (q) { return fr.x0 + (fr.x1 - fr.x0) * (q + 0.5) / n; }, half = Math.max(2, Math.min(14, (fr.x1 - fr.x0) / n * 0.35));
    ks.forEach(function (k) {
      var xa = X(slot[eA[k]]), xb = X(slot[eB[k]]), xm = (xa + xb) / 2, yt = fr.y(E.top[k]);
      svg += '<path class="edge" data-edge="' + k + '" d="M' + xa.toFixed(1) + ',' + fr.y(D.e[eA[k]]) + 'L' + xm.toFixed(1) + ',' + yt + 'L' + xb.toFixed(1) + ',' + fr.y(D.e[eB[k]]) + '"/>';
      marks += diamond(xm, yt, 3.5, eN[k]);
    });
    ms.forEach(function (i, q) {
      var x = X(q), y = fr.y(D.e[i]);
      svg += '<line class="level" data-node="' + D.id[i] + '" x1="' + (x - half).toFixed(1) + '" x2="' + (x + half).toFixed(1) + '" y1="' + y + '" y2="' + y + '"><title>' + esc(label(i)) + ' · ' + f(D.e[i]) + ' ' + unitText + '</title></line>';
      if (n <= 40) svg += '<text class="lbl" x="' + x.toFixed(1) + '" y="' + (y + 12) + '" text-anchor="middle">' + esc(label(i)) + '</text>';
    });
    return svg + marks + '</svg>';
  }
  // The one species chosen alone (-1: none or several, or a group too).
  function onlySpecies() {
    if (!SEL || GROUP) return -1;
    var ks = Object.keys(SEL);
    return ks.length === 1 ? +ks[0] : -1;
  }
  function drawFiltered() {
    var alone = onlySpecies();
    ['dg', 'diagram'].forEach(function (name) {
      var slot = document.querySelector('[data-filtered="' + name + '"]');
      if (!slot) return;
      var whole = slot.parentNode.querySelector('[data-species-figure="-1"]');
      // A species chosen alone whose figures the page holds: those, as without the list.
      var own = alone >= 0 && AXIS === 'e' ? slot.parentNode.querySelector('[data-species-figure="' + alone + '"]') : null;
      slot.parentNode.querySelectorAll('[data-species-figure]').forEach(function (fig) { fig.hidden = fig !== (own || whole); });
      if ((!filtered() && AXIS === 'e') || own) { slot.innerHTML = ''; return; }
      if (whole) whole.hidden = true;
      var ms = shownMinima();
      slot.innerHTML = '<figure>' + (name === 'dg' ? dgFigure(ms) : diagramFigure(ms)) + '<figcaption>' + esc((filtered() ? filterWords() : 'All minima shown') + (AXIS === 'g' ? ', free energies' : '')) + ': ' + ms.length + ' minima (at most the ' + (D.figure_minima || 300) + ' lowest) with the links between them; energies above the lowest minimum of the whole network.' + (name === 'dg' ? ' Each minimum is a line up to where its basin merges with another, at the lowest transition state between them (diamonds); basins that nothing chosen joins reach the top.' : '') + '</figcaption></figure>';
    });
  }
  // The section of the species: its rows, the graph of the species and the reactions of the
  // species shown.
  function filterSpeciesSection() {
    document.querySelectorAll('[data-species-row]').forEach(function (tr) { tr.hidden = !speciesShown(+tr.dataset.speciesRow); });
    document.querySelectorAll('[data-pair]').forEach(function (tr) { var p = tr.dataset.pair.split(' '); tr.hidden = !(speciesShown(+p[0]) && speciesShown(+p[1])); });
    document.querySelectorAll('svg.species-graph g.species-node').forEach(function (g) { g.style.display = speciesShown(+g.dataset.s) ? '' : 'none'; });
    document.querySelectorAll('svg.species-graph g.species-edge').forEach(function (g) { g.style.display = speciesShown(+g.dataset.a) && speciesShown(+g.dataset.b) ? '' : 'none'; });
    var note = document.querySelector('[data-species-filter-note]');
    if (note) note.textContent = filtered() ? 'Shown: ' + filterWords() + '. “All” in the list of the species and “All groups” above the figures show all again.' : '';
  }

  // The focus view: the neighbourhood of one minimum, `HOPS` steps over the links whose
  // transition state is at most `BARRIER` above it, the conformers of a species one node
  // until it is opened.
  var focusBox = document.querySelector('[data-focus-figure]'), FOCUS = M > 0 ? 0 : -1, HOPS = 2, BARRIER = Infinity, OPEN = {};
  var focusMost = focusBox ? +(focusBox.dataset.most || 160) : 160, focusDirty = true;
  var hopsInput = document.querySelector('[data-focus-hops]'), barrierInput = document.querySelector('[data-focus-barrier]'), limitInput = document.querySelector('[data-focus-limit]');
  // A number of steps that is not limited (`All steps`) is written as the largest one that can be.
  var ALL_STEPS = 999999;
  function focusKey(i) { var s = speciesOf(i); return s !== undefined && !OPEN[s] ? 's' + s : 'm' + i; }
  function focusShown() { var p = focusBox && focusBox.closest('.view-panel'); return !!p && p.classList.contains('active'); }
  function drawFocus() {
    if (!focusBox) return;
    if (!focusShown()) { focusDirty = true; return; }
    focusDirty = false;
    var nameEl = document.querySelector('[data-focus-name]');
    if (FOCUS < 0 || FOCUS >= M) { focusBox.innerHTML = '<p class="note">The network has no minimum.</p>'; return; }
    var nodes = {}, vis = new Uint8Array(M);
    for (var i = 0; i < M; i++) {
      if (i !== FOCUS && !(onSurface(i) && inSpecies(i))) continue;
      vis[i] = 1;
      var key0 = focusKey(i), n0 = nodes[key0];
      if (!n0) n0 = nodes[key0] = { key: key0, members: [], low: i, s: key0.charAt(0) === 's' ? +key0.slice(1) : speciesOf(i) };
      n0.members.push(i);
      if (D.e[i] < D.e[n0.low]) n0.low = i;
    }
    var root = nodes[focusKey(FOCUS)], e0 = D.e[root.low], adj = {}, pairs = {};
    for (var k = 0; k < L; k++) {
      var a = eA[k], b = eB[k];
      if (a >= M || b >= M || !vis[a] || !vis[b] || !(E.top[k] - e0 <= BARRIER + 1e-12)) continue;
      var ka = focusKey(a), kb = focusKey(b);
      if (ka === kb) continue;
      var pk = ka < kb ? ka + '|' + kb : kb + '|' + ka, p = pairs[pk];
      if (!p) { p = pairs[pk] = { a: ka, b: kb, k: k, n: 0 }; (adj[ka] = adj[ka] || []).push(p); (adj[kb] = adj[kb] || []).push(p); }
      p.n++;
      if (E.top[k] < E.top[p.k]) p.k = k;
    }
    var hop = {}, parent = {}, queue = [root.key];
    hop[root.key] = 0;
    for (var h = 0; h < queue.length; h++) {
      var here = queue[h];
      if (hop[here] >= HOPS) continue;
      (adj[here] || []).forEach(function (q) { var o = q.a === here ? q.b : q.a; if (hop[o] === undefined) { hop[o] = hop[here] + 1; parent[o] = here; queue.push(o); } });
    }
    var reached = queue.slice(), left = 0;
    if (reached.length > focusMost) {
      reached.sort(function (p1, q1) { return hop[p1] - hop[q1] || D.e[nodes[p1].low] - D.e[nodes[q1].low]; });
      left = reached.length - focusMost; reached = reached.slice(0, focusMost);
    }
    var keep = {}, rings = [], angle = {}, place = {};
    reached.forEach(function (key) { keep[key] = 1; (rings[hop[key]] = rings[hop[key]] || []).push(key); });
    var last = rings.length - 1;
    // The figure grows with its rings and nodes (the text keeps its size and the box scrolls).
    var grow = Math.max(1, last / 6, Math.sqrt(reached.length / 60));
    var W = Math.round(820 * grow), H = Math.round(640 * grow), cx = W / 2, cy = H / 2 - 6, R = Math.min(W, H) / 2 - 58;
    angle[root.key] = 0;
    rings.forEach(function (keys, r) {
      if (r === 0) { place[keys[0]] = [cx, cy]; return; }
      keys.sort(function (p1, q1) { return (angle[parent[p1]] || 0) - (angle[parent[q1]] || 0) || D.e[nodes[p1].low] - D.e[nodes[q1].low]; });
      var rad = R * r / Math.max(1, last);
      keys.forEach(function (key, j) { var t = 2 * Math.PI * (j + 0.5) / keys.length - Math.PI / 2; angle[key] = t; place[key] = [cx + rad * Math.cos(t), cy + rad * Math.sin(t)]; });
    });
    var svg = '<svg class="netfig focusfig"' + (grow > 1 ? ' style="width:' + W + 'px;max-width:none;max-height:none"' : '') + ' viewBox="0 0 ' + W + ' ' + H + '" role="img" aria-label="The neighbourhood of the focus" xmlns="http://www.w3.org/2000/svg">', few = reached.length <= 60, edges = 0;
    for (var r2 = 1; r2 <= last; r2++) svg += '<circle class="ring" cx="' + cx + '" cy="' + cy + '" r="' + (R * r2 / Math.max(1, last)).toFixed(1) + '"/>';
    Object.keys(pairs).forEach(function (key) {
      var q = pairs[key];
      if (!keep[q.a] || !keep[q.b]) return;
      var A = place[q.a], B = place[q.b], t = eN[q.k], above = E.top[q.k] - e0;
      edges++;
      svg += '<g class="focus-edge" data-node="' + D.id[t] + '"><title>' + esc(label(t)) + ': ' + f(above) + ' ' + unitText + ' above the focus' + (q.n > 1 ? ' (the lowest of ' + q.n + ' links)' : '') + '</title><line x1="' + A[0].toFixed(1) + '" y1="' + A[1].toFixed(1) + '" x2="' + B[0].toFixed(1) + '" y2="' + B[1].toFixed(1) + '"/>' + (few ? '<text class="edge-label" x="' + ((A[0] + B[0]) / 2).toFixed(1) + '" y="' + ((A[1] + B[1]) / 2 - 3).toFixed(1) + '" text-anchor="middle">' + f(above) + '</text>' : '') + '</g>';
    });
    reached.forEach(function (key) {
      var n = nodes[key], P = place[key], many = n.members.length, r = 7 + 3 * Math.sqrt(many - 1);
      var name = key.charAt(0) === 's' && many > 1 ? 'S' + (n.s + 1) + ' ×' + many : label(n.low) + (n.s !== undefined && n.s >= 0 && NS ? ' · S' + (n.s + 1) : '');
      var title = name + (key.charAt(0) === 's' && many > 1 ? ': ' + many + ' conformers of ' + D.species[n.s] + ', the lowest ' + label(n.low) : '') + ' · ' + f(D.e[n.low]) + ' ' + unit + ', ' + hop[key] + ' step(s) from the focus';
      svg += '<g class="focus-node' + (key === root.key ? ' focus' : '') + '" data-node="' + D.id[n.low] + '" data-focus-key="' + key + '" tabindex="0"><title>' + esc(title) + '</title><circle cx="' + P[0].toFixed(1) + '" cy="' + P[1].toFixed(1) + '" r="' + r.toFixed(1) + '" fill="' + scale(Math.max(0, Math.min(1, D.e[n.low] / eTop))) + '"/><text class="lbl" x="' + P[0].toFixed(1) + '" y="' + (P[1] + r + 11).toFixed(1) + '" text-anchor="middle">' + esc(name) + '</text></g>';
    });
    focusBox.innerHTML = svg + '</svg><p class="note">' + reached.length + ' node(s) and ' + edges + ' link(s) ' + (HOPS >= ALL_STEPS ? 'joined to the focus' : 'within ' + HOPS + ' step(s)') + (BARRIER < Infinity ? ', the transition states at most ' + f(BARRIER) + ' ' + unitText + ' above the focus' : '') + (left ? '; ' + left + ' more are left out (the farthest and highest)' : '') + (filtered() ? '; ' + esc(filterWords()) : '') + '.</p>';
    if (nameEl) nameEl.textContent = root.members.length > 1 ? 'S' + (root.s + 1) + ' (' + label(root.low) + ', ' + root.members.length + ' conformers)' : label(root.low);
    refresh();
  }
  function focusRedraw() { touched = true; drawFocus(); writeHash(); }
  if (focusBox) {
    focusBox.addEventListener('click', function (e) {
      var g = e.target.closest && e.target.closest('[data-focus-key]');
      if (!g) return;
      var key = g.dataset.focusKey;
      if (key.charAt(0) === 's' && spMembers[+key.slice(1)].length > 1) { OPEN[+key.slice(1)] = 1; setTimeout(focusRedraw, 0); }
    });
    focusBox.addEventListener('dblclick', function (e) {
      var g = e.target.closest && e.target.closest('[data-focus-key]');
      if (!g || !(g.dataset.node in at)) return;
      FOCUS = at[g.dataset.node]; focusRedraw();
    });
    var useChosen = document.querySelector('[data-focus-chosen]');
    if (useChosen) useChosen.addEventListener('click', function () {
      if (chosen < 0) return;
      FOCUS = chosen < M ? chosen : (firstLink[chosen] >= 0 ? eA[firstLink[chosen]] : FOCUS); focusRedraw();
    });
    var collapse = document.querySelector('[data-focus-collapse]');
    if (collapse) collapse.addEventListener('click', function () { OPEN = {}; focusRedraw(); });
    // The steps of the input, or all.
    var readHops = function () { HOPS = Math.max(1, Math.floor(+hopsInput.value) || 1); };
    var allSteps = document.querySelector('[data-focus-all]');
    if (allSteps) allSteps.addEventListener('click', function () { HOPS = ALL_STEPS; if (hopsInput) hopsInput.value = ''; focusRedraw(); });
    if (limitInput) { focusMost = Math.max(2, +limitInput.value || focusMost); limitInput.addEventListener('change', function () { focusMost = Math.max(2, Math.floor(+limitInput.value) || 160); limitInput.value = String(focusMost); focusRedraw(); }); }
    var showBarrier = function () {
      var v = +barrierInput.value, t = document.querySelector('[data-focus-barrier-value]');
      BARRIER = v >= 100 ? Infinity : v / 100 * eTop;
      if (t) t.textContent = v >= 100 ? 'all' : f(BARRIER) + ' ' + unit;
    };
    if (hopsInput) hopsInput.addEventListener('input', function () { if (hopsInput.value.trim() === '') return; readHops(); focusRedraw(); });
    if (barrierInput) barrierInput.addEventListener('input', function () { showBarrier(); focusRedraw(); });
    onView = function (name) { if (name === 'focus' && focusDirty) drawFocus(); writeHash(); };
  } else {
    onView = function () { writeHash(); };
  }

  applyFilter = function () {
    figures.forEach(function (fig) { if (fig.surface) fig.surface(); });
    drawFiltered();
    filterSpeciesSection();
    syncPicker();
    syncSpeciesSelect();
    if (groupSelect) groupSelect.value = groupKeys.indexOf(groupKey(GROUP)) >= 0 ? groupKey(GROUP) : '';
    pagers.forEach(function (p) { if (p.filter) p.filter(); });
    focusDirty = true; drawFocus();
    var count = 0;
    for (var i = 0; i < M; i++) if (inSpecies(i)) count++;
    var note = document.querySelector('[data-filter-note]');
    if (note) note.textContent = filtered() ? count + ' of ' + M + ' minima: ' + filterWords() : '';
    writeHash();
    refresh();
  };
  var shareButton = document.querySelector('[data-share]');
  if (shareButton) shareButton.addEventListener('click', function () {
    touched = true; writeHash();
    var note = document.querySelector('[data-filter-note]');
    var done = function () { if (note) note.textContent = 'The address of the page holds this view' + (navigator.clipboard ? ' (copied)' : '') + '.'; };
    if (navigator.clipboard && navigator.clipboard.writeText) navigator.clipboard.writeText(location.href).then(done, done); else done();
  });
  // The state in the address, when the page is opened with one.
  (function () {
    var text = String(location.hash || '').replace(/^#/, '');
    if (text.indexOf('=') < 0) return;
    var o = {};
    text.split('&').forEach(function (part) { var q = part.split('='); try { o[decodeURIComponent(q[0])] = decodeURIComponent(q[1] || ''); } catch (e) { /* not ours */ } });
    if (o.species !== undefined) { SEL = {}; o.species.split(',').forEach(function (t) { var k = +String(t).replace(/^S/i, '') - 1; if (k >= 0 && k < NS) SEL[k] = 1; }); }
    var g = /^([PG])(\d+)$/i.exec(o.group || '');
    if (g) { GROUP = { kind: g[1].toUpperCase() === 'P' ? 'p' : 's', k: +g[2] - 1 }; if (!(GROUP.k >= 0 && GROUP.k < (GROUP.kind === 'p' ? groupsP : groupsS).length)) GROUP = null; }
    if (o.focus && byLabel[o.focus.toUpperCase()] !== undefined) FOCUS = byLabel[o.focus.toUpperCase()];
    if (o.steps && hopsInput) { HOPS = o.steps === 'all' ? ALL_STEPS : Math.max(1, Math.floor(+o.steps) || 2); hopsInput.value = HOPS >= ALL_STEPS ? '' : String(HOPS); }
    if (o.barrier && barrierInput) { barrierInput.value = String(Math.max(0, Math.min(100, +o.barrier || 0))); barrierInput.dispatchEvent(new Event('input')); }
    if (o.open) o.open.split(',').forEach(function (t) { var k = +String(t).replace(/^S/i, '') - 1; if (k >= 0 && k < NS) OPEN[k] = 1; });
    touched = true;
    if (o.view) showView(o.view);
    applyFilter();
  })();
  renderPicker();
  syncSpeciesSelect();
  drawCircleLegend();

  // Choosing: a click (or Enter) on anything with a node.
  document.addEventListener('click', function (ev) {
    var t = ev.target;
    var g = t.closest && t.closest('[data-get]');
    var sp = t.closest && t.closest('[data-species]');
    if (sp) {
      showSpecies(+sp.dataset.species);
      var net = document.getElementById('network');
      if (net) net.scrollIntoView({ behavior: still() ? 'auto' : 'smooth', block: 'start' });
      return;
    }
    if (g) {
      var h = held(g.dataset.get);
      if (h) {
        ev.preventDefault();
        if (h.packed !== undefined) ircText(h.packed).then(function (text) { save(h.name, text); }, function (e) { window.alert(e.message); });
        else if (h.packedModel !== undefined) modelText(h.packedModel).then(function (text) { save(h.name, text); }, function (e) { window.alert(e.message); });
        else save(h.name, h.text);
      }
      return;
    }
    if (!t.closest || t.closest('a')) return;
    var p = t.closest('[data-path-to]');
    if (p && from) {
      from.value = label(LOW); to.value = label(+p.dataset.pathTo); findPath();
      document.getElementById('paths').scrollIntoView({ behavior: still() ? 'auto' : 'smooth', block: 'start' });
      return;
    }
    var hit = t.closest('[data-node]');
    if (!hit) return;
    if (!(hit.getAttribute('data-node') in at)) {
      // A saddle point of higher order (a row of its table, an end of a descent).
      var hk = D.hs ? D.hs.id.indexOf(+hit.getAttribute('data-node')) : -1;
      if (hk >= 0) higher(hk, !box.contains(hit));
      return;
    }
    select(at[hit.getAttribute('data-node')], !box.contains(hit) && !hit.closest('svg'));
  });
  document.addEventListener('keydown', function (ev) {
    if (ev.key !== 'Enter' && ev.key !== ' ') return;
    var hit = ev.target.closest && ev.target.closest('[data-node]');
    if (!hit || hit.tagName === 'BUTTON') return;
    if (!(hit.getAttribute('data-node') in at)) {
      var hk = D.hs ? D.hs.id.indexOf(+hit.getAttribute('data-node')) : -1;
      if (hk >= 0) { ev.preventDefault(); higher(hk, true); }
      return;
    }
    ev.preventDefault();
    select(at[hit.getAttribute('data-node')], !hit.closest('svg'));
  });

  // The energies shown: those of the nodes ('e') or their free energies ('g', where every minimum
  // shown has one): the relative energies, the tops and barriers of the links, the lowest-barrier
  // tree and the highest points on the way from the lowest minimum are those of the choice.
  var E0 = { e: Array.from(D.e), top: Array.from(E.top), b0: Array.from(E.b0), b1: Array.from(E.b1), tree: Array.from(E.tree), reach: Array.from(D.reach) };
  function freeOf(i) { var g = D.g ? D.g[i] : null; return g === null || g === undefined ? Number.parseFloat("") : g; }
  function rebuildLinks() {
    adj.length = 0; links.length = 0;
    for (var k = 0; k < L; k++) {
      if (E.tree[k]) { (adj[eA[k]] = adj[eA[k]] || []).push([eB[k], k]); (adj[eB[k]] = adj[eB[k]] || []).push([eA[k], k]); }
      if (eA[k] === eB[k] || !isFinite(E.top[k])) continue;
      (links[eA[k]] = links[eA[k]] || []).push([eB[k], k]);
      (links[eB[k]] = links[eB[k]] || []).push([eA[k], k]);
    }
  }
  // The free energies are those of the run at its temperature T0. With the entropies of the nodes
  // the page has them at any temperature, G(T) = G(T0) - (T - T0) S, H and S taken as they are at T0:
  // one temperature for the whole page, which the fields of the kinetics share with the bar. Without
  // the entropies (free energies of other conditions) the temperature stays that of the run.
  var FREE_T = D.free_conditions && D.g ? D.free_conditions.temperature : 0, G0 = D.g ? Array.from(D.g) : null;
  function setFreeTemperature(T) {
    var c = D.free_conditions;
    if (!c || !D.g || !D.s || !(T > 0) || !isFinite(T)) return false;
    if (T === FREE_T) return true;
    FREE_T = T;
    var low = Infinity, i;
    for (i = 0; i < N; i++) {
      var known = G0[i] !== null && isFinite(G0[i]) && D.s[i] !== null;
      D.g[i] = known ? G0[i] - (T - c.temperature) * D.s[i] : null;
      if (i < M && known && D.g[i] < low) low = D.g[i];
    }
    for (i = 0; i < N; i++) if (D.g[i] !== null) D.g[i] = T === c.temperature ? G0[i] : D.g[i] - low;
    if (AXIS === 'g') {
      // The path shown is searched again: another may be the lowest at this temperature.
      var shown = lastPath;
      applyAxis('g');
      if (shown) document.getElementById('path-find').click();
    } else { if (chosen >= 0) details(chosen); temperatureFields(); }
    return true;
  }
  function temperatureFields() {
    var c = D.free_conditions, on = AXIS === 'g' && !!c, box = document.querySelector('[data-energy-choice]');
    var state = c ? (c.concentration ? c.concentration + ' mol/L' : c.pressure + ' Pa') : '';
    var words = !on ? '' : D.s ? 'The temperature of the free energies, for the whole page.' : 'Fixed at ' + c.temperature + ' K: the entropies of the free energies of this run are not known; on the electronic energies the temperature can be changed.';
    ['kpaths-temperature', 'tpt-temperature'].forEach(function (id) {
      var el = document.getElementById(id);
      if (!el) return;
      if (on) el.value = String(FREE_T);
      el.readOnly = on && !D.s; el.title = words;
      if (el.readOnly) el.setAttribute('aria-readonly', 'true'); else el.removeAttribute('aria-readonly');
    });
    if (!box) return;
    var field = box.querySelector('[data-free-temperature]'), back = box.querySelector('[data-free-reset]'), note = box.querySelector('[data-free-conditions]');
    if (field) { field.hidden = !on || !D.s; field.querySelector('input').value = String(FREE_T); }
    if (back) back.hidden = !on || FREE_T === c.temperature;
    if (note) note.textContent = !on ? '' : (D.s ? ' ' + state : ' at ' + c.temperature + ' K, ' + state + ' (the run)') + (FREE_T === c.temperature ? '' : '; from the enthalpies and entropies at ' + c.temperature + ' K, taken as constant (the tables written with the page keep ' + c.temperature + ' K)');
  }
  (function () {
    var box = document.querySelector('[data-energy-choice]'), input = box && box.querySelector('[data-free-temperature] input'), back = box && box.querySelector('[data-free-reset]');
    if (input) input.addEventListener('change', function () { if (!setFreeTemperature(+input.value)) input.value = String(FREE_T); });
    if (back) back.addEventListener('click', function () { setFreeTemperature(D.free_conditions.temperature); });
    ['kpaths-temperature', 'tpt-temperature'].forEach(function (id) {
      var el = document.getElementById(id);
      if (el) el.addEventListener('change', function () { if (AXIS === 'g' && !setFreeTemperature(+el.value)) el.value = String(FREE_T); });
    });
  })();
  function setAxis(ax) {
    if (ax === AXIS || (ax === 'g' && !D.g)) return;
    applyAxis(ax);
  }
  function applyAxis(ax) {
    AXIS = ax;
    var i, k;
    for (i = 0; i < N; i++) D.e[i] = ax === 'g' ? freeOf(i) : E0.e[i];
    for (k = 0; k < L; k++) {
      E.top[k] = ax === 'g' ? freeOf(eN[k]) : E0.top[k];
      E.b0[k] = ax === 'g' ? E.top[k] - D.e[eA[k]] : E0.b0[k];
      E.b1[k] = ax === 'g' ? E.top[k] - D.e[eB[k]] : E0.b1[k];
      E.tree[k] = E0.tree[k];
    }
    for (i = 0; i < M; i++) D.reach[i] = E0.reach[i];
    LOW = 0;
    if (ax === 'g') {
      // The minimum spanning forest of the free energies (Kruskal), and from the lowest minimum
      // the highest point on the way along it.
      var order = [], parent = [];
      for (k = 0; k < L; k++) { E.tree[k] = 0; if (eA[k] !== eB[k] && isFinite(E.top[k])) order.push(k); }
      order.sort(function (p, q) { return E.top[p] - E.top[q] || p - q; });
      for (i = 0; i < M; i++) parent[i] = i;
      var root = function (a) { while (parent[a] !== a) { parent[a] = parent[parent[a]]; a = parent[a]; } return a; };
      order.forEach(function (k2) { var ra = root(eA[k2]), rb = root(eB[k2]); if (ra !== rb) { parent[Math.max(ra, rb)] = Math.min(ra, rb); E.tree[k2] = 1; } });
      var low = 0;
      for (i = 0; i < M; i++) if (D.e[i] < D.e[low]) low = i;
      LOW = low;
      for (i = 0; i < M; i++) D.reach[i] = null;
      var tree = [];
      for (k = 0; k < L; k++) if (E.tree[k]) { (tree[eA[k]] = tree[eA[k]] || []).push([eB[k], k]); (tree[eB[k]] = tree[eB[k]] || []).push([eA[k], k]); }
      var queue = [low], high = {}; high[low] = -Infinity;
      for (var h = 0; h < queue.length; h++) (tree[queue[h]] || []).forEach(function (st) { if (high[st[0]] === undefined) { high[st[0]] = Math.max(high[queue[h]], E.top[st[1]]); queue.push(st[0]); } });
      Object.keys(high).forEach(function (key) { if (+key < M) D.reach[+key] = +key === low ? -Infinity : high[key]; });
    }
    rebuildLinks();
    eTop = 1e-12;
    for (i = 0; i < N; i++) if (isFinite(D.e[i]) && D.e[i] > eTop) eTop = D.e[i];
    buckets();
    // The lowest energies of the species and groups in the lists, and the barrier of the focus
    // view (a share of the highest energy) on this axis.
    speciesLows(); groupOptions(); renderPicker(); drawCircleLegend();
    if (barrierInput && typeof showBarrier === 'function') showBarrier();
    figures.forEach(function (fig) { if (fig.surface) fig.surface(); fig.schedule(); });
    drawFiltered();
    focusDirty = true; drawFocus();
    pathList = { nodes: [], edges: [] }; found = []; lastPath = null;
    if (out) out.innerHTML = '';
    refresh();
    if (chosen >= 0) details(chosen);
    temperatureFields();
  }
  // What the analyses of the page use: the data, the links, the figures, and ways to choose and
  // colour (`window.moptReportCore`, read by the script of the analyses).
  window.moptReportCore = {
    D: D, E: E, N: N, M: M, L: L, eN: eN, eA: eA, eB: eB, unit: unit,
    label: label, chip: chip, esc: esc, f: f, pct: pct, scale: scale, store: store, stored: stored, css: css,
    byLabel: byLabel, speciesOf: speciesOf, colours: PROFILE_COLOURS,
    mapFigure: typeof mapFigure !== 'undefined' ? mapFigure : null, graphFigure: graphFigure,
    axes: function () { return typeof axes !== 'undefined' ? axes : [0, 1]; },
    select: function (i) { select(i, true); },
    colour: function (fn) { COLOUR = fn; figures.forEach(function (fig) { fig.schedule(); }); },
    axis: function () { return AXIS; }, setAxis: setAxis,
    // The temperature of the free energies of the page (0 without them), and another one.
    exportZip: exportZip,
    superstates: function () { return superstatesNow; },
    freeTemperature: function () { return FREE_T; }, setFreeTemperature: setFreeTemperature,
    // The energies of the nodes and the tops of the links of an axis as the data have them.
    values: function (ax) {
      if (ax !== 'g') return { e: E0.e, top: E0.top };
      var e = [], top = [];
      for (var i = 0; i < N; i++) e.push(freeOf(i));
      for (var k = 0; k < L; k++) top.push(freeOf(eN[k]));
      return { e: e, top: top };
    },
    mark: function (nodes, edges) { pathList = { nodes: nodes, edges: edges }; refresh(); },
    structureSvg: structureSvg, viewOf: viewOf, inTurn: inTurn
  };

  if (chosen >= 0) select(chosen, false); else refresh();
})();
</script>
"##;

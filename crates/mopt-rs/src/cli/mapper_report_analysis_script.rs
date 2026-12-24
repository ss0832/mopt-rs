//! The script of the network analyses of the report of `run_mapper` (plain JavaScript, nothing
//! loaded from elsewhere), run after the script of the network
//! ([`super::mapper_report_script`]), whose data and figures it takes from
//! `window.moptReportCore`:
//!
//! - transition path theory for the start and end chosen in the page (committors by the same
//!   subtraction-free elimination of the grounded Laplacian as mopt-rs, reactive fluxes, the
//!   rate, the selectivity, the pathways of the net flux, the most probable paths by Yen's
//!   method, the energetic span of every path), and the same between chemical species (every
//!   species at equilibrium among its conformers, [`crate::analysis::network_kinetics::FluxNetwork::lumped`]),
//!   every path with its energy profile on demand, with the results of mopt-rs for the default
//!   choice shown first, and `window.moptReport.checkKinetics()`, which computes the default
//!   again and returns the largest differences from the numbers of mopt-rs;
//! - the colours of the map and the graph: clusters by barriers (a slider over the merges that
//!   mopt-rs found), the metastable sets of PCCA+, the committor to the end;
//! - the energies shown (electronic or free) and the methods of the map (classical scaling,
//!   principal components, t-SNE, UMAP, GTM);
//! - the structures of every species beside its SMILES string.
//!
//! The numerics follow those of [`crate::analysis::network_kinetics`] step by step (the same
//! order of the states and edges, the same ties), so that the two agree to the rounding of the
//! data in the page.
//!
//! MultiOptPy: no counterpart (new in mopt-rs).
//!
//! This file is part of mopt-rs.
//! Copyright (C) 2023-2026 ss0832
//! SPDX-License-Identifier: GPL-3.0-or-later

/// The script of the analyses.
pub const ANALYSIS_SCRIPT: &str = r##"<script>
(function () {
  var C = window.moptReportCore;
  if (!C) return;
  var D = C.D, E = C.E, M = C.M, N = C.N, L = C.L, eN = C.eN, eA = C.eA, eB = C.eB, A = D.analysis || null;
  var esc = C.esc, label = C.label, chip = C.chip, unit = C.unit;
  var GAS = { 'kcal/mol': 1.987204259e-3, 'kJ/mol': 8.314462618e-3, 'eV': 8.617333262e-5, 'Hartree': 3.166811563e-6 }, KB_H = 2.083661912e10, LN_FLOOR = -700;
  var style = document.createElement('style');
  style.textContent = '.sp-row { margin: 8px 0 14px; } .sp-pics { display: flex; flex-wrap: wrap; gap: 6px; } .sp-pics .thumb { display: inline-flex; flex-direction: column; align-items: center; padding: 2px 4px; border-radius: 10px; } .sp-pics .thumb span { font-size: .78rem; color: var(--muted); } .tpt-q { font-variant-numeric: tabular-nums; } .tpt-summary { border-left: 3px solid var(--accent); padding: 2px 0 2px 12px; margin: 6px 0 10px; } #analysis h4 { margin: 14px 0 4px; font-size: .95rem; }';
  document.head.appendChild(style);
  function num(v, d) { return (typeof v === 'number' && isFinite(v)) ? v.toPrecision(d || 4) : '—'; }
  function pct(p) { return p >= 1e-3 ? (100 * p).toFixed(1) + ' %' : (p > 0 ? (100 * p).toExponential(1) + ' %' : '0 %'); }

  // ---- The numerics (those of analysis::network_kinetics) ----
  function logSumExp(xs) {
    var m = -Infinity, i;
    for (i = 0; i < xs.length; i++) if (xs[i] > m) m = xs[i];
    if (!isFinite(m)) return m;
    var s = 0;
    for (i = 0; i < xs.length; i++) s += Math.exp(xs[i] - m);
    return m + Math.log(s);
  }
  // A heap of [value, state] with `before(x, y)` true when x comes out first.
  function Heap(before) {
    var h = [];
    return {
      size: function () { return h.length; },
      push: function (x) {
        h.push(x);
        for (var i = h.length - 1; i > 0;) { var u = (i - 1) >> 1; if (!before(h[i], h[u])) break; var t = h[u]; h[u] = h[i]; h[i] = t; i = u; }
      },
      pop: function () {
        var top = h[0], last = h.pop();
        if (h.length) {
          h[0] = last;
          for (var i = 0; ;) {
            var l = 2 * i + 1, r = l + 1, m = i;
            if (l < h.length && before(h[l], h[m])) m = l;
            if (r < h.length && before(h[r], h[m])) m = r;
            if (m === i) break;
            var t = h[m]; h[m] = h[i]; h[i] = t; i = m;
          }
        }
        return top;
      }
    };
  }
  function wide(x, y) { return x[0] > y[0] || (x[0] === y[0] && x[1] < y[1]); }
  function near(x, y) { return x[0] < y[0] || (x[0] === y[0] && x[1] < y[1]); }
  // The network in flux form: Eyring rates of the energies `en` (per state) and the barriers
  // [a, b, top, link], a top no lower than either state.
  function fluxNetwork(en, barriers, kt, lnPre) {
    var low = Infinity, n = en.length;
    en.forEach(function (e) { low = Math.min(low, e); });
    var lnPi = en.map(function (e) { return -(e - low) / kt; }), edges = [];
    barriers.forEach(function (b) {
      if (b[0] >= n || b[1] >= n || b[0] === b[1] || !isFinite(b[2])) return;
      var top = Math.max(b[2], en[b[0]], en[b[1]]);
      edges.push({ a: b[0], b: b[1], lnFlux: lnPre - (top - low) / kt, link: b[3] });
    });
    return { lnPi: lnPi, edges: edges };
  }
  function lnTop(net) { var t = -Infinity; net.edges.forEach(function (e) { if (e.lnFlux > t) t = e.lnFlux; }); return t; }
  function components(net) {
    var n = net.lnPi.length, parent = [], top = lnTop(net), i;
    for (i = 0; i < n; i++) parent[i] = i;
    function root(a) { while (parent[a] !== a) { parent[a] = parent[parent[a]]; a = parent[a]; } return a; }
    net.edges.forEach(function (e) {
      if (!(e.lnFlux - top >= LN_FLOOR)) return;
      var ra = root(e.a), rb = root(e.b);
      if (ra !== rb) parent[Math.max(ra, rb)] = Math.min(ra, rb);
    });
    var number = {}, next = 0, out = [];
    for (i = 0; i < n; i++) { var r = root(i); if (number[r] === undefined) number[r] = next++; out.push(number[r]); }
    return out;
  }
  function restricted(net, keep) {
    var index = {}, edges = [], from = [];
    keep.forEach(function (s, k) { index[s] = k; });
    net.edges.forEach(function (e, k) {
      if (index[e.a] !== undefined && index[e.b] !== undefined) { edges.push({ a: index[e.a], b: index[e.b], lnFlux: e.lnFlux, link: e.link }); from.push(k); }
    });
    return { net: { lnPi: keep.map(function (s) { return net.lnPi[s]; }), edges: edges }, from: from };
  }
  // The Laplacian of the weights [a, b, w] with the states `grounded` held, factored by
  // subtraction-free elimination in the order of the fewest neighbours (ties by number).
  function Laplacian(n, weights, grounded) {
    var adj = [], ground = new Float64Array(n), alive = new Uint8Array(n), i;
    for (i = 0; i < n; i++) { adj.push(new Map()); alive[i] = grounded[i] ? 0 : 1; }
    weights.forEach(function (w) {
      var a = w[0], b = w[1], v = w[2];
      if (a >= n || b >= n || a === b || !(v > 0)) return;
      if (alive[a] && alive[b]) { adj[a].set(b, (adj[a].get(b) || 0) + v); adj[b].set(a, (adj[b].get(a) || 0) + v); }
      else if (alive[a]) ground[a] += v;
      else if (alive[b]) ground[b] += v;
    });
    var order = [], pivots = [], rows = [], left = 0;
    for (i = 0; i < n; i++) if (alive[i]) left++;
    while (left > 0) {
      var k = -1, best = Infinity;
      for (i = 0; i < n; i++) if (alive[i] && adj[i].size < best) { best = adj[i].size; k = i; }
      var row = Array.from(adj[k].entries()).sort(function (x, y) { return x[0] - y[0]; });
      adj[k] = new Map(); alive[k] = 0; left--;
      var pivot = ground[k];
      row.forEach(function (r) { pivot += r[1]; });
      row.forEach(function (r) { adj[r[0]].delete(k); });
      if (pivot > 0) {
        for (var p = 0; p < row.length; p++) {
          var ii = row[p][0], wi = row[p][1];
          ground[ii] += wi * ground[k] / pivot;
          for (var q = p + 1; q < row.length; q++) {
            var jj = row[q][0], w = wi * row[q][1] / pivot;
            adj[ii].set(jj, (adj[ii].get(jj) || 0) + w);
            adj[jj].set(ii, (adj[jj].get(ii) || 0) + w);
          }
        }
      }
      order.push(k); pivots.push(pivot); rows.push(row);
    }
    return {
      solve: function (b) {
        var y = Float64Array.from(b), x = new Float64Array(n), s;
        order.forEach(function (k, st) { var d = pivots[st]; if (d > 0) { var yk = y[k] / d; rows[st].forEach(function (r) { y[r[0]] += r[1] * yk; }); } });
        for (s = order.length - 1; s >= 0; s--) {
          var k = order[s], d = pivots[s];
          if (!(d > 0)) { x[k] = undefined; continue; }
          var v = y[k];
          rows[s].forEach(function (r) { v += r[1] * x[r[0]]; });
          x[k] = v / d;
        }
        return x;
      }
    };
  }
  function lnOf(q) { return q > 0 && isFinite(q) ? Math.log(q) : -Infinity; }
  // Transition path theory of `net` from `a` to `b` (state indices).
  function tpt(net, a0, b0) {
    var n = net.lnPi.length, role = new Int8Array(n), i;
    var a = a0.slice().sort(function (x, y) { return x - y; }).filter(function (v, k, all) { return k === 0 || all[k - 1] !== v; });
    var b = b0.slice().sort(function (x, y) { return x - y; }).filter(function (v, k, all) { return k === 0 || all[k - 1] !== v; });
    if (!a.length || !b.length) throw new Error('give a start and an end');
    a.forEach(function (s) { role[s] = 1; });
    b.forEach(function (s) { if (role[s] === 1) throw new Error('a minimum cannot be a start and an end'); role[s] = 2; });
    var top = lnTop(net), kept = net.edges.map(function (e) { return e.lnFlux - top >= LN_FLOOR; }), weights = [];
    net.edges.forEach(function (e, k) { if (kept[k]) weights.push([e.a, e.b, Math.exp(e.lnFlux - top)]); });
    var grounded = []; for (i = 0; i < n; i++) grounded.push(role[i] !== 0);
    var lap = Laplacian(n, weights, grounded), toB = new Float64Array(n), toA = new Float64Array(n);
    weights.forEach(function (w) {
      [[w[0], w[1]], [w[1], w[0]]].forEach(function (p) {
        if (role[p[0]] === 0) { if (role[p[1]] === 2) toB[p[0]] += w[2]; else if (role[p[1]] === 1) toA[p[0]] += w[2]; }
      });
    });
    var fwd = lap.solve(toB), bwd = lap.solve(toA);
    for (i = 0; i < n; i++) { if (role[i] === 1) { fwd[i] = 0; bwd[i] = 1; } else if (role[i] === 2) { fwd[i] = 1; bwd[i] = 0; } }
    var lnZ = logSumExp(net.lnPi), pi = net.lnPi.map(function (l) { return Math.exp(l - lnZ); });
    var lnFlux = net.edges.map(function (e, k) {
      if (!kept[k]) return [-Infinity, -Infinity];
      var base = e.lnFlux - lnZ;
      return [base + lnOf(bwd[e.a]) + lnOf(fwd[e.b]), base + lnOf(bwd[e.b]) + lnOf(fwd[e.a])];
    });
    var outA = [], into = [];
    for (i = 0; i < n; i++) into.push([]);
    net.edges.forEach(function (e, k) {
      var f = lnFlux[k];
      if (role[e.a] === 1 && role[e.b] !== 1) outA.push(f[0]);
      if (role[e.b] === 1 && role[e.a] !== 1) outA.push(f[1]);
      if (role[e.b] === 2 && role[e.a] !== 2) into[e.b].push(f[0]);
      if (role[e.a] === 2 && role[e.b] !== 2) into[e.a].push(f[1]);
    });
    var lnTotal = logSumExp(outA), lastA = 0;
    for (i = 0; i < n; i++) if (isFinite(bwd[i])) lastA += pi[i] * bwd[i];
    var total = Math.exp(lnTotal);
    var lnBase = net.edges.map(function (e, k) { return [kept[k] ? e.lnFlux - lnZ : -Infinity, e.a, e.b]; });
    return { a: a, b: b, role: role, forward: fwd, backward: bwd, pi: pi, lnFlux: lnFlux, lnBase: lnBase, lnTotal: lnTotal, lastA: lastA, rate: lastA > 0 ? total / lastA : 0, intoB: b.map(function (s) { return Math.exp(logSumExp(into[s])); }) };
  }
  // The net flux of edge k as a share of the total, from the committors themselves (the
  // equilibrium flux as its logarithm; the two fluxes where the products underflow).
  function netShare(t, k) {
    var e = t.lnBase[k], q = function (v) { return isFinite(v) ? v : 0; };
    var d = q(t.backward[e[1]]) * q(t.forward[e[2]]) - q(t.backward[e[2]]) * q(t.forward[e[1]]);
    if (d !== 0 && isFinite(d)) return (d > 0 ? 1 : -1) * Math.exp(e[0] - t.lnTotal + Math.log(Math.abs(d)));
    var f = t.lnFlux[k];
    return Math.exp(f[0] - t.lnTotal) - Math.exp(f[1] - t.lnTotal);
  }
  // The decomposition of the net flux into pathways, the widest first.
  function pathways(net, t, most) {
    var n = net.lnPi.length, arcs = [], out = [], found = [], total = Math.exp(t.lnTotal), i;
    net.edges.forEach(function (e, k) { var c = netShare(t, k); if (c > 0) arcs.push([e.a, e.b, k, c]); else if (c < 0) arcs.push([e.b, e.a, k, -c]); });
    for (i = 0; i < n; i++) out.push([]);
    arcs.forEach(function (arc, m) { out[arc[0]].push(m); });
    while (found.length < most) {
      var width = new Float64Array(n), came = new Int32Array(n).fill(-1), done = new Uint8Array(n), heap = Heap(wide), end = -1;
      t.a.forEach(function (s) { width[s] = Infinity; heap.push([Infinity, s]); });
      while (heap.size()) {
        var x = heap.pop(), w = x[0], at = x[1];
        if (done[at] || w < width[at]) continue;
        done[at] = 1;
        if (t.role[at] === 2) { end = at; break; }
        out[at].forEach(function (m) {
          var j = arcs[m][1], c = arcs[m][3];
          if (t.role[j] === 1 || done[j] || !(c > 0)) return;
          var v = Math.min(w, c);
          if (v > width[j]) { width[j] = v; came[j] = m; heap.push([v, j]); }
        });
      }
      if (end < 0) break;
      var narrow = width[end];
      if (!(narrow > 1e-9) || !isFinite(narrow)) break;
      var chain = [], here = end;
      while (came[here] >= 0) { chain.push(came[here]); here = arcs[came[here]][0]; }
      chain.reverse();
      chain.forEach(function (m) { var left = arcs[m][3] - narrow; arcs[m][3] = left <= 1e-12 * narrow ? 0 : left; });
      var states = [here];
      chain.forEach(function (m) { states.push(arcs[m][1]); });
      found.push({ states: states, edges: chain.map(function (m) { return arcs[m][2]; }), value: narrow * total });
    }
    return found;
  }
  // The most probable reactive paths without loops (Yen's method on -ln p).
  function rankedPaths(net, t, most) {
    var n = net.lnPi.length, source = n, sink = n + 1, arcs = [], out = [], leaving = [], i;
    for (i = 0; i < n; i++) leaving.push([]);
    net.edges.forEach(function (e, k) { leaving[e.a].push(t.lnFlux[k][0]); leaving[e.b].push(t.lnFlux[k][1]); });
    var lnOut = leaving.map(logSumExp);
    t.a.forEach(function (s) { arcs.push([source, s, 0, -1]); });
    net.edges.forEach(function (e, k) {
      [[e.a, e.b, t.lnFlux[k][0]], [e.b, e.a, t.lnFlux[k][1]]].forEach(function (d) {
        var from = d[0], to = d[1], lnF = d[2];
        if (t.role[to] === 1 || t.role[from] === 2 || lnF === -Infinity) return;
        var w = t.role[from] === 1 ? t.lnTotal - lnF : lnOut[from] - lnF;
        if (isFinite(w)) arcs.push([from, to, Math.max(w, 0), k]);
      });
    });
    t.b.forEach(function (s) { arcs.push([s, sink, 0, -1]); });
    for (i = 0; i < n + 2; i++) out.push([]);
    arcs.forEach(function (arc, m) { out[arc[0]].push(m); });
    function shortest(from, blockedNodes, blockedArcs) {
      var count = n + 2, dist = new Float64Array(count).fill(Infinity), came = new Int32Array(count).fill(-1), done = new Uint8Array(count), heap = Heap(near);
      dist[from] = 0; heap.push([0, from]);
      while (heap.size()) {
        var x = heap.pop(), d = x[0], at = x[1];
        if (done[at] || d > dist[at]) continue;
        done[at] = 1;
        if (at === sink) break;
        out[at].forEach(function (m) {
          var j = arcs[m][1];
          if (done[j] || blockedNodes[j] || blockedArcs[m]) return;
          var v = d + arcs[m][2];
          if (v < dist[j]) { dist[j] = v; came[j] = m; heap.push([v, j]); }
        });
      }
      if (!done[sink]) return null;
      var chain = [], here = sink;
      while (here !== from) { chain.push(came[here]); here = arcs[came[here]][0]; }
      return chain.reverse();
    }
    function cost(chain) { var c = 0; chain.forEach(function (m) { c += arcs[m][2]; }); return c; }
    function lexical(x, y) { for (var q = 0; q < Math.min(x.length, y.length); q++) if (x[q] !== y[q]) return x[q] - y[q]; return x.length - y.length; }
    var first = shortest(source, {}, {});
    if (!first) return [];
    var kept = [first], seen = {}, spare = [];
    seen[first.join(',')] = 1;
    while (kept.length < most) {
      var last = kept[kept.length - 1], nodes = [source];
      last.forEach(function (m) { nodes.push(arcs[m][1]); });
      for (var p = 0; p < last.length; p++) {
        var root = last.slice(0, p), rootKey = root.join(','), blockedArcs = {}, blockedNodes = {};
        kept.forEach(function (path) { if (path.length > p && path.slice(0, p).join(',') === rootKey) blockedArcs[path[p]] = 1; });
        nodes.slice(0, p).forEach(function (v) { blockedNodes[v] = 1; });
        var spur = shortest(nodes[p], blockedNodes, blockedArcs);
        if (!spur) continue;
        var whole = root.concat(spur), key = whole.join(',');
        if (seen[key]) continue;
        seen[key] = 1;
        spare.push([cost(whole), whole]);
      }
      if (!spare.length) break;
      var best = 0;
      for (var s = 1; s < spare.length; s++) {
        var x = spare[s], y = spare[best];
        if (x[0] < y[0] || (x[0] === y[0] && (x[1].length < y[1].length || (x[1].length === y[1].length && lexical(x[1], y[1]) < 0)))) best = s;
      }
      kept.push(spare.splice(best, 1)[0][1]);
    }
    return kept.map(function (path) {
      var real = path.filter(function (m) { return arcs[m][3] >= 0; }), states = [];
      if (real.length) states.push(arcs[real[0]][0]);
      real.forEach(function (m) { states.push(arcs[m][1]); });
      return { states: states, edges: real.map(function (m) { return arcs[m][3]; }), value: Math.exp(-cost(path)) };
    });
  }
  // The energetic span of a profile (Kozuch and Shaik): minima I_0..I_n, tops T_1..T_n.
  function energeticSpan(minima, tops, kt) {
    var n = tops.length;
    if (!n || minima.length !== n + 1) return null;
    var dg = minima[n] - minima[0], all = [], best = [0, 0];
    function term(i, j) { return (tops[i] - minima[j] - (j <= i ? dg : 0)) / kt; }
    for (var i = 0; i < n; i++) for (var j = 0; j < n; j++) { all.push(term(i, j)); if (term(i, j) > term(best[0], best[1])) best = [i, j]; }
    var lnSum = logSumExp(all);
    return { span: tops[best[0]] - minima[best[1]] + (best[1] > best[0] ? dg : 0), effective: kt * lnSum + dg, tdts: best[0], tdi: best[1], dg: dg };
  }

  // ---- The analyses of a choice ----
  // The energies of the minima and the tops of the links of an axis, the barriers, the network.
  function model(ax, T) {
    var v = C.values(ax), kt = (GAS[unit] || GAS['kcal/mol']) * T, lnPre = Math.log(KB_H * T), en = [], barriers = [];
    for (var i = 0; i < M; i++) en.push(v.e[i]);
    for (var k = 0; k < L; k++) if (eA[k] < M && eB[k] < M && eA[k] !== eB[k] && isFinite(v.top[k])) barriers.push([eA[k], eB[k], v.top[k], k]);
    return { en: en, top: v.top, kt: kt, lnPre: lnPre, whole: fluxNetwork(en, barriers, kt, lnPre) };
  }
  // The network of groups of states, each at equilibrium inside (FluxNetwork::lumped of
  // mopt-rs): the weights summed, one edge for two groups with the sum of their fluxes, named by
  // the link of the largest (ties by the order of the edges); `group[i]` < 0: left out.
  function lumped(net, group, groups) {
    var members = [], g;
    for (g = 0; g < groups; g++) members.push([]);
    net.lnPi.forEach(function (v, i) { var x = group[i]; if (x >= 0 && x < groups) members[x].push(v); });
    var lnPi = members.map(function (m) { return m.length ? logSumExp(m) : -Infinity; });
    var pairs = {}, keys = [];
    net.edges.forEach(function (e, k) {
      var ga = group[e.a], gb = group[e.b];
      if (!(ga >= 0 && ga < groups && gb >= 0 && gb < groups) || ga === gb) return;
      var lo = Math.min(ga, gb), hi = Math.max(ga, gb), key = lo * groups + hi;
      if (!pairs[key]) { pairs[key] = { a: lo, b: hi, list: [] }; keys.push(key); }
      pairs[key].list.push(k);
    });
    keys.sort(function (x, y) { return x - y; });
    var edges = [], from = [];
    keys.forEach(function (key) {
      var p = pairs[key];
      p.list.sort(function (x, y) { var d = net.edges[y].lnFlux - net.edges[x].lnFlux; return d !== 0 ? d : x - y; });
      edges.push({ a: p.a, b: p.b, lnFlux: logSumExp(p.list.map(function (k) { return net.edges[k].lnFlux; })), link: net.edges[p.list[0]].link });
      from.push(p.list);
    });
    return { net: { lnPi: lnPi, edges: edges }, from: from };
  }
  // Transition path theory between the chemical species of the part `states` of the network
  // `net` (as species_reaction of mopt-rs): every species at equilibrium among its conformers,
  // from the species of the start minima `a` to those of the end minima `b` not of the start.
  function speciesLevel(net, states, a, b, mod, most) {
    if (!D.species_of) return null;
    var seen = {}, list = [];
    states.forEach(function (i) { var s = spOf(i); if (s !== undefined && !seen[s]) { seen[s] = 1; list.push(s); } });
    list.sort(function (x, y) { return x - y; });
    if (!list.length) return null;
    var gOf = {};
    list.forEach(function (s, g) { gOf[s] = g; });
    var group = states.map(function (i) { var s = spOf(i); return s === undefined ? -1 : gOf[s]; });
    var lump = lumped(net, group, list.length), lowest = list.map(function () { return -1; });
    states.forEach(function (i, s) { var g = group[s]; if (g >= 0 && (lowest[g] < 0 || mod.en[i] < mod.en[lowest[g]])) lowest[g] = i; });
    var lowOf = {};
    list.forEach(function (s, g) { lowOf[s] = lowest[g]; });
    function groupsOf(minima) {
      var set = {};
      minima.forEach(function (i) { var s = spOf(i); if (s !== undefined) set[gOf[s]] = 1; });
      return Object.keys(set).map(Number).sort(function (x, y) { return x - y; });
    }
    var ga = groupsOf(a), gb = groupsOf(b).filter(function (g) { return ga.indexOf(g) < 0; });
    if (!ga.length || !gb.length) return { note: 'The end minima are conformers of the species of the start: no transition path theory between species.' };
    var t = tpt(lump.net, ga, gb), links = lump.net.edges.map(function (e) { return e.link; });
    function toSpecies(p) { return { states: p.states.map(function (g) { return list[g]; }), edges: p.edges.map(function (e) { return links[e]; }), value: p.value }; }
    var ranked = rankedPaths(lump.net, t, most).map(toSpecies);
    ranked.forEach(function (p) {
      var mins = p.states.map(function (s) { return mod.en[lowOf[s]]; });
      var tops = p.edges.map(function (k, q) { return Math.max(mod.top[k], mod.en[lowOf[p.states[q]]], mod.en[lowOf[p.states[q + 1]]]); });
      p.span = energeticSpan(mins, tops, mod.kt);
    });
    return { species: list, lowest: lowest, lowOf: lowOf, links: links, counts: lump.from.map(function (f) { return f.length; }), a: ga.map(function (g) { return list[g]; }), b: gb.map(function (g) { return list[g]; }), t: t, pathways: pathways(lump.net, t, most).map(toSpecies), ranked: ranked };
  }
  // Transition path theory of the start `a` and end `b` (minima) in the part of `a[0]`.
  function analyse(ax, T, a, b, most) {
    var mod = model(ax, T);
    if (mod.en.some(function (e) { return !isFinite(e); })) throw new Error('a minimum has no energy of this kind');
    var parts = components(mod.whole), part = parts[a[0]];
    var starts = a.filter(function (i) { return parts[i] === part; }), states = [];
    for (var i = 0; i < M; i++) if (parts[i] === part) states.push(i);
    var r = restricted(mod.whole, states), local = {};
    states.forEach(function (s, k) { local[s] = k; });
    var ends = b.filter(function (i) { return local[i] !== undefined && starts.indexOf(i) < 0; });
    if (!ends.length) throw new Error('no end minimum is joined to the start');
    var t = tpt(r.net, starts.map(function (i) { return local[i]; }), ends.map(function (i) { return local[i]; }));
    var links = r.from.map(function (e) { return mod.whole.edges[e].link; });
    function toPage(p) { return { states: p.states.map(function (s) { return states[s]; }), edges: p.edges.map(function (e) { return links[e]; }), value: p.value }; }
    var ranked = rankedPaths(r.net, t, most).map(toPage);
    ranked.forEach(function (p) {
      var mins = p.states.map(function (i) { return mod.en[i]; });
      var tops = p.edges.map(function (k, q) { return Math.max(mod.top[k], mod.en[p.states[q]], mod.en[p.states[q + 1]]); });
      p.span = energeticSpan(mins, tops, mod.kt);
    });
    var sp = null;
    try { sp = speciesLevel(r.net, states, starts, ends, mod, most); } catch (e) { sp = { note: 'Transition path theory between species: ' + e.message }; }
    return { states: states, a: starts, b: ends, links: links, t: t, pathways: pathways(r.net, t, most).map(toPage), ranked: ranked, kt: mod.kt, T: T, axis: ax, species: sp };
  }

  // ---- The check against mopt-rs ----
  function rel(x, y) {
    if ((x === null || x === undefined || !isFinite(x)) && (y === null || y === undefined || !isFinite(y))) return 0;
    if (x === null || y === null || !isFinite(x) || !isFinite(y)) return Infinity;
    var s = Math.max(Math.abs(x), Math.abs(y));
    return s > 0 ? Math.abs(x - y) / s : 0;
  }
  function diff(x, y) {
    var nx = x === null || x === undefined || !isFinite(x), ny = y === null || y === undefined || !isFinite(y);
    if (nx && ny) return 0;
    if (nx || ny) return Infinity;
    return Math.abs(x - y);
  }
  function samePaths(p, q) {
    if (p.length !== q.length) return false;
    for (var k = 0; k < p.length; k++) if (p[k].states.join(',') !== q[k].s.join(',') || p[k].edges.join(',') !== q[k].l.join(',')) return false;
    return true;
  }
  function checkKinetics() {
    if (!A || !A.tpt) return { ok: false, note: 'the page has no transition path theory of mopt-rs' };
    var R = A.tpt, S = A.species_tpt || null, start = performance.now(), mine;
    var most = Math.max(R.pathways.length, R.ranked.length, S ? S.pathways.length : 0, S ? S.ranked.length : 0, 1);
    try { mine = analyse(A.axis, +A.temperature, R.a, R.b, most); }
    catch (e) { return { ok: false, note: e.message }; }
    var t = mine.t, out = { states: mine.states.join(',') === R.states.join(','), forward: 0, backward: 0, lnFlux: 0, lnTotal: diff(t.lnTotal, R.ln_total), rate: rel(t.rate, R.rate), lastInA: rel(t.lastA, R.last_in_a), intoB: 0 };
    for (var i = 0; i < t.forward.length; i++) { out.forward = Math.max(out.forward, rel(t.forward[i], R.forward[i])); out.backward = Math.max(out.backward, rel(t.backward[i], R.backward[i])); }
    for (var k = 0; k < t.lnFlux.length; k++) out.lnFlux = Math.max(out.lnFlux, diff(t.lnFlux[k][0], R.lf[k]), diff(t.lnFlux[k][1], R.lb[k]));
    t.intoB.forEach(function (v, q) { out.intoB = Math.max(out.intoB, rel(v, R.into_b[q])); });
    out.edges = mine.links.join(',') === R.edges.join(',');
    out.pathways = samePaths(mine.pathways.slice(0, R.pathways.length), R.pathways);
    // The flux of a pathway against the larger of the total and the one-way reactive fluxes of
    // its links: a small pathway is what is left after the others were taken off, and the net
    // flux of a link is the difference of its two one-way fluxes, so its digits are theirs (a
    // fast link inside a pathway carries much more both ways than net).
    out.pathwayShare = 0;
    var edgeOf = {};
    R.edges.forEach(function (k, e) { edgeOf[k] = e; });
    R.pathways.forEach(function (p, q) {
      if (!mine.pathways[q]) return;
      var scale = R.ln_total;
      p.l.forEach(function (k) { var e = edgeOf[k]; if (e === undefined) return; [R.lf[e], R.lb[e]].forEach(function (v) { if (typeof v === 'number' && isFinite(v)) scale = Math.max(scale, v); }); });
      out.pathwayShare = Math.max(out.pathwayShare, Math.abs(mine.pathways[q].value - p.v) / Math.exp(scale));
    });
    out.ranked = samePaths(mine.ranked.slice(0, R.ranked.length), R.ranked);
    out.probability = 0; out.span = 0;
    R.ranked.forEach(function (p, q) {
      var m = mine.ranked[q];
      if (!m) return;
      out.probability = Math.max(out.probability, rel(m.value, p.v));
      if (p.span && m.span) out.span = Math.max(out.span, diff(m.span.span, p.span.e), diff(m.span.effective, p.span.eff));
    });
    // Between species: the same network of species, theory, pathways and paths.
    var speciesOk = true;
    if (S) {
      var ms = mine.species;
      if (!ms || !ms.t) { out.species = false; speciesOk = false; }
      else {
        out.species = ms.species.join(',') === S.species.join(',') && ms.lowest.join(',') === S.lowest.join(',') && ms.links.join(',') === S.edges.join(',') && ms.counts.join(',') === S.counts.join(',');
        out.speciesRate = rel(ms.t.rate, S.rate);
        out.speciesLnTotal = diff(ms.t.lnTotal, S.ln_total);
        out.speciesForward = 0;
        ms.t.forward.forEach(function (v, k) { out.speciesForward = Math.max(out.speciesForward, rel(v, S.forward[k])); });
        out.speciesLnFlux = 0;
        ms.t.lnFlux.forEach(function (f, k) { out.speciesLnFlux = Math.max(out.speciesLnFlux, diff(f[0], S.lf[k]), diff(f[1], S.lb[k])); });
        out.speciesPathways = samePaths(ms.pathways.slice(0, S.pathways.length), S.pathways);
        out.speciesRanked = samePaths(ms.ranked.slice(0, S.ranked.length), S.ranked);
        out.speciesProbability = 0; out.speciesSpan = 0;
        S.ranked.forEach(function (p, q) {
          var m = ms.ranked[q];
          if (!m) return;
          out.speciesProbability = Math.max(out.speciesProbability, rel(m.value, p.v));
          if (p.span && m.span) out.speciesSpan = Math.max(out.speciesSpan, diff(m.span.span, p.span.e), diff(m.span.effective, p.span.eff));
        });
        speciesOk = out.species && out.speciesPathways && out.speciesRanked && out.speciesRate < 1e-8 && out.speciesForward < 1e-8 && out.speciesLnFlux < 1e-7 && out.speciesLnTotal < 1e-7 && out.speciesProbability < 1e-7 && out.speciesSpan < 1e-6;
      }
    }
    out.ms = +(performance.now() - start).toFixed(1);
    var tol = 1e-8;
    out.ok = out.states && out.edges && out.pathways && out.ranked && out.forward < tol && out.backward < tol && out.lnFlux < 1e-7 && out.lnTotal < 1e-7 && out.rate < tol && out.intoB < tol && out.pathwayShare < 1e-7 && out.probability < 1e-7 && out.span < 1e-6 && speciesOk;
    return out;
  }
  window.moptReport = { checkKinetics: checkKinetics, analyse: analyse, tpt: tpt, pathways: pathways, rankedPaths: rankedPaths, energeticSpan: energeticSpan };

  // ---- What the page shows ----
  var spOf = function (i) { return D.species_of ? D.species_of[D.id[i]] : undefined; };
  function pathHtml(p) {
    var html = chip(p.states[0]);
    p.edges.forEach(function (k, q) { html += ' <span class="muted">–' + esc(label(eN[k])) + '→</span> ' + chip(p.states[q + 1]); });
    return html;
  }
  var shownResult = null;
  // ---- Figures (SVG) ----
  var FIG = 'style="width:100%;max-width:780px;height:auto;display:block"';
  function svgText(x, y, text, anchor, size, colour, more) {
    return '<text x="' + x.toFixed(1) + '" y="' + y.toFixed(1) + '" text-anchor="' + (anchor || 'start') + '" style="font-size:' + (size || 11) + 'px;fill:' + (colour || 'var(--fg,#111)') + '"' + (more || '') + '>' + text + '</text>';
  }
  // Horizontal bars: rows [name (html), value, text], from 0 (or from the middle for signed ones).
  function bars(rows, signed, title) {
    if (!rows.length) return '';
    var W = 780, left = 230, right = 210, h = 22, top = title ? 26 : 8, H = top + h * rows.length + 8, span = W - left - right;
    var most = 0;
    rows.forEach(function (r) { most = Math.max(most, Math.abs(r[1])); });
    if (!(most > 0)) most = 1;
    var zero = signed ? left + span / 2 : left, scaleX = (signed ? span / 2 : span) / most;
    var svg = '<svg viewBox="0 0 ' + W + ' ' + H + '" ' + FIG + ' role="img" xmlns="http://www.w3.org/2000/svg">';
    if (title) svg += svgText(8, 16, esc(title), 'start', 12, 'var(--muted,#666)');
    rows.forEach(function (r, q) {
      var y = top + q * h, v = r[1], x0 = v >= 0 ? zero : zero + v * scaleX, w = Math.abs(v) * scaleX;
      svg += svgText(left - 8, y + 15, r[0], 'end', 11);
      svg += '<rect x="' + x0.toFixed(1) + '" y="' + (y + 4) + '" width="' + Math.max(w, 1).toFixed(1) + '" height="' + (h - 8) + '" rx="3" style="fill:' + (r[3] || (v >= 0 ? 'var(--accent,#0a7cff)' : 'var(--s-red,#dc2626)')) + ';opacity:.85"/>';
      svg += svgText((v >= 0 ? x0 + w : x0) + (v >= 0 ? 6 : -6), y + 15, esc(r[2]), v >= 0 ? 'start' : 'end', 11, 'var(--muted,#666)');
    });
    if (signed) svg += '<line x1="' + zero + '" x2="' + zero + '" y1="' + top + '" y2="' + (H - 6) + '" style="stroke:var(--muted,#777);stroke-width:1"/>';
    return svg + '</svg>';
  }
  // The reaction as it flows: every minimum at its committor (x, 0 at the start, 1 at the end)
  // and its energy (y), every link with net reactive flux from its minimum over its transition
  // state (a diamond at its height) to the next, as thick as its share; the widest pathways
  // coloured.
  function flowFigure(r, en, top) {
    var t = r.t, W = 780, H = 430, L0 = 62, R0 = 24, T0 = 18, B0 = 42, pw = W - L0 - R0, ph = H - T0 - B0;
    var nodes = [], lo = Infinity, hi = -Infinity, at = {}, index = {};
    r.states.forEach(function (i, s) {
      index[i] = s;
      var q = t.forward[s];
      if (q === null || q === undefined || !isFinite(q)) return;
      at[s] = nodes.length; nodes.push([i, s, q, en[i]]);
      if (isFinite(en[i])) { lo = Math.min(lo, en[i]); hi = Math.max(hi, en[i]); }
    });
    if (nodes.length < 2 || !(hi >= lo)) return '';
    // The net flux of every link of the part (more than 0.1 % of the total).
    var shares = [];
    r.links.forEach(function (k, e) {
      var s = t.lnBase ? netShare(t, e) : Math.exp(t.lnFlux[e][0] - t.lnTotal) - Math.exp(t.lnFlux[e][1] - t.lnTotal);
      var a = index[eA[k]], b = index[eB[k]];
      if (!(Math.abs(s) > 1e-3) || at[a] === undefined || at[b] === undefined) return;
      var height = Math.max(isFinite(top[k]) ? top[k] : -Infinity, en[eA[k]], en[eB[k]]);
      shares.push([Math.abs(s), s > 0 ? a : b, s > 0 ? b : a, k, height]);
      hi = Math.max(hi, height);
    });
    shares.sort(function (x, y) { return x[0] - y[0]; });
    if (hi - lo < 1e-9) { hi = lo + 1; }
    var pad = 0.06 * (hi - lo); lo -= pad; hi += pad;
    function X(q) { return L0 + pw * q; }
    function Y(e) { return T0 + ph * (hi - e) / (hi - lo); }
    var svg = '<svg viewBox="0 0 ' + W + ' ' + H + '" ' + FIG + ' role="img" aria-label="The reactive flux by committor and energy" xmlns="http://www.w3.org/2000/svg">';
    var tk = (function () { var span = hi - lo, raw = span / 5, p = Math.pow(10, Math.floor(Math.log(raw) / Math.LN10)), st = raw / p < 2 ? 2 * p : raw / p < 5 ? 5 * p : 10 * p, out = []; for (var v = Math.ceil(lo / st) * st; v <= hi; v += st) out.push(v); return { v: out, d: Math.max(0, -Math.floor(Math.log(st) / Math.LN10)) }; })();
    tk.v.forEach(function (v) { svg += '<line x1="' + L0 + '" x2="' + (W - R0) + '" y1="' + Y(v).toFixed(1) + '" y2="' + Y(v).toFixed(1) + '" style="stroke:var(--line,#ddd);stroke-width:1"/>' + svgText(L0 - 6, Y(v) + 4, v.toFixed(tk.d), 'end', 10, 'var(--muted,#666)'); });
    [0, 0.25, 0.5, 0.75, 1].forEach(function (q) { svg += '<line x1="' + X(q) + '" x2="' + X(q) + '" y1="' + T0 + '" y2="' + (H - B0) + '" style="stroke:var(--line,#ddd);stroke-width:1;stroke-dasharray:' + (q === 0.5 ? '4 3' : '0') + '"/>' + svgText(X(q), H - B0 + 15, q.toFixed(2), 'middle', 10, 'var(--muted,#666)'); });
    svg += svgText(L0 + pw / 2, H - 6, 'committor q⁺: the probability to reach the end before the start (start 0 → end 1)', 'middle', 11, 'var(--muted,#666)');
    svg += '<text transform="translate(14 ' + (T0 + ph / 2) + ') rotate(-90)" text-anchor="middle" style="font-size:11px;fill:var(--muted,#666)">' + (r.axis === 'g' ? 'G' : 'energy') + ' (' + esc(unit) + ')</text>';
    var onWay = {};
    r.pathways.slice(0, 3).forEach(function (p, q) { p.edges.forEach(function (k) { if (onWay[k] === undefined) onWay[k] = q; }); });
    var tops = '';
    shares.forEach(function (s) {
      var na = nodes[at[s[1]]], nb = nodes[at[s[2]]], c = onWay[s[3]] !== undefined ? C.colours[onWay[s[3]]] : 'var(--muted,#888)';
      var xm = (X(na[2]) + X(nb[2])) / 2, ym = Y(s[4]), title = '<title>' + esc(label(eN[s[3]])) + ' (' + C.f(s[4]) + ' ' + esc(unit) + '): ' + pct(s[0]) + ' of the reactive flux</title>';
      svg += '<polyline points="' + X(na[2]).toFixed(1) + ',' + Y(na[3]).toFixed(1) + ' ' + xm.toFixed(1) + ',' + ym.toFixed(1) + ' ' + X(nb[2]).toFixed(1) + ',' + Y(nb[3]).toFixed(1) + '" style="fill:none;stroke:' + c + ';stroke-width:' + (1 + 12 * Math.sqrt(s[0])).toFixed(1) + ';stroke-linejoin:round;stroke-linecap:round;opacity:' + (onWay[s[3]] !== undefined ? 0.85 : 0.45) + '">' + title + '</polyline>';
      tops += '<g data-node="' + D.id[eN[s[3]]] + '" style="cursor:pointer"><path d="M' + xm.toFixed(1) + ' ' + (ym - 5).toFixed(1) + 'l5 5l-5 5l-5 -5z" style="fill:var(--viewer-bg,#fff);stroke:var(--fg,#111);stroke-width:1"/>' + title + '</g>';
    });
    svg += tops;
    // Names: the start, the first ends, and the minima of the widest pathway, where they do not
    // fall on a name already written.
    var named = [];
    r.a.slice(0, 3).concat(r.b.slice(0, 3)).forEach(function (i) { named.push(i); });
    if (r.pathways[0]) r.pathways[0].states.forEach(function (i) { if (named.indexOf(i) < 0) named.push(i); });
    var placeOf = {}, written = [], labels = '';
    nodes.forEach(function (n) {
      var role = t.role[n[1]], fill = role === 1 ? '#2563eb' : role === 2 ? '#dc2626' : 'var(--viewer-bg,#fff)';
      placeOf[n[0]] = [X(n[2]), Y(n[3]), n[2]];
      svg += '<g data-node="' + D.id[n[0]] + '" style="cursor:pointer"><circle cx="' + X(n[2]).toFixed(1) + '" cy="' + Y(n[3]).toFixed(1) + '" r="' + (role ? 6 : 4) + '" style="fill:' + fill + ';stroke:var(--fg,#111);stroke-width:1"/><title>' + esc(label(n[0])) + ': q⁺ = ' + num(n[2], 3) + ', ' + C.f(n[3]) + ' ' + esc(unit) + '</title></g>';
    });
    named.forEach(function (i) {
      var p = placeOf[i];
      if (!p) return;
      var x = p[0] + (p[2] > 0.9 ? -7 : 7), y = p[1] - 6;
      if (written.some(function (w) { return Math.abs(w[0] - x) < 34 && Math.abs(w[1] - y) < 11; })) return;
      written.push([x, y]);
      labels += svgText(x, y, esc(label(i)), p[2] > 0.9 ? 'end' : 'start', 10);
    });
    svg += labels;
    var legend = r.pathways.slice(0, 3).map(function (p, q) { return '<span style="display:inline-block;width:18px;height:4px;background:' + C.colours[q] + ';vertical-align:middle;margin:0 4px 0 10px"></span>pathway ' + (q + 1) + ' (' + pct(p.value / Math.exp(t.lnTotal)) + ')'; }).join('');
    return svg + '</svg><p class="note"><span style="color:#2563eb">●</span> start, <span style="color:#dc2626">●</span> end; the reaction flows from left to right. A line is the net reactive flux from a minimum over a transition state (diamond, at its height) to the next (thicker: more of it; links with less than 0.1 % left out).' + legend + '</p>';
  }
  // The energy profile of a path with its TDTS and TDI.
  // The energy profile of a path of minima (`p.states` minima, `p.edges` links).
  function spanFigure(p, en, top) {
    if (!p || !p.span) return '';
    var pts = [], n = p.edges.length;
    p.states.forEach(function (i, q) {
      pts.push({ e: en[i], name: label(i), node: i, ts: false, q: q });
      if (q < n) { var k = p.edges[q]; pts.push({ e: Math.max(top[k], en[i], en[p.states[q + 1]]), name: label(eN[k]), node: eN[k], ts: true, q: q }); }
    });
    return profileFigure(pts, p.span, 'Energy profile of the path');
  }
  // The energy profile of a path of species (`p.states` species, `p.edges` the lowest links
  // between them): every species at its most stable conformer `sp.lowOf[s]`.
  function speciesFigure(p, sp, en, top) {
    if (!p || !p.span) return '';
    var pts = [], n = p.edges.length;
    p.states.forEach(function (s, q) {
      var i = sp.lowOf[s];
      pts.push({ e: en[i], name: 'S' + (s + 1) + ' · ' + label(i), node: i, ts: false, q: q });
      if (q < n) {
        var k = p.edges[q], more = (sp.counts[sp.links.indexOf(k)] || 1) - 1;
        pts.push({ e: Math.max(top[k], en[i], en[sp.lowOf[p.states[q + 1]]]), name: label(eN[k]) + (more > 0 ? ' +' + more : ''), node: eN[k], ts: true, q: q });
      }
    });
    return profileFigure(pts, p.span, 'Energy profile of the path of species');
  }
  // A profile of the points `pts` (minima and transition states in turn) with the TDTS and the
  // TDI of `span` marked; a click on a level chooses its node.
  function profileFigure(pts, span, title) {
    var p = { span: span };
    var W = 780, H = 250, L0 = 56, R0 = 16, T0 = 26, B0 = 34, pw = W - L0 - R0, ph = H - T0 - B0, lo = Infinity, hi = -Infinity;
    pts.forEach(function (x) { lo = Math.min(lo, x.e); hi = Math.max(hi, x.e); });
    if (!(hi > lo)) hi = lo + 1;
    var slot = pw / pts.length;
    function X(q) { return L0 + slot * (q + 0.5); }
    function Y(e) { return T0 + ph * (hi - e) / (hi - lo); }
    var tdts = 2 * p.span.tdts + 1, tdi = 2 * p.span.tdi;
    var svg = '<svg viewBox="0 0 ' + W + ' ' + H + '" ' + FIG + ' role="img" aria-label="' + esc(title) + '" xmlns="http://www.w3.org/2000/svg">';
    svg += '<polyline points="' + pts.map(function (x, q) { return X(q).toFixed(1) + ',' + Y(x.e).toFixed(1); }).join(' ') + '" style="fill:none;stroke:var(--muted,#888);stroke-width:1;stroke-dasharray:3 3"/>';
    pts.forEach(function (x, q) {
      var c = q === tdts ? '#dc2626' : q === tdi ? '#2563eb' : 'var(--fg,#111)', w = Math.min(slot * 0.6, 34);
      svg += '<g data-node="' + D.id[x.node] + '" style="cursor:pointer"><line x1="' + (X(q) - w / 2).toFixed(1) + '" x2="' + (X(q) + w / 2).toFixed(1) + '" y1="' + Y(x.e).toFixed(1) + '" y2="' + Y(x.e).toFixed(1) + '" style="stroke:' + c + ';stroke-width:' + (q === tdts || q === tdi ? 4 : 2.5) + '"/><title>' + esc(x.name) + ': ' + C.f(x.e) + ' ' + esc(unit) + '</title></g>';
      // Every name where there is room; on a long path the ends, the TDTS and the TDI.
      var room = pts.length <= 21 || q === 0 || q === pts.length - 1 || q === tdts || q === tdi;
      if (room) svg += svgText(X(q), H - B0 + 14, esc(x.name), 'middle', 9, x.ts ? 'var(--muted,#666)' : 'var(--fg,#111)') + svgText(X(q), Y(x.e) - 5, C.f(x.e), 'middle', 9, 'var(--muted,#666)');
    });
    svg += svgText(L0, 14, 'TDTS ' + esc(pts[tdts] ? pts[tdts].name : '') + ' (red) over TDI ' + esc(pts[tdi] ? pts[tdi].name : '') + ' (blue): energetic span ' + C.f(p.span.span) + ' ' + esc(unit) + (p.span.tdi > p.span.tdts ? ' (the TDTS comes first: the reaction energy is added)' : ''), 'start', 11);
    return svg + '</svg>';
  }
  // A species as the tables show it: its number and its most stable conformer (its SMILES on
  // hover).
  function speciesCell(s, sp) {
    var i = sp.lowOf[s];
    return '<span title="' + esc(D.species[s] || '') + '"><b>S' + (s + 1) + '</b></span>' + (i >= 0 ? ' ' + chip(i) : '');
  }
  function speciesPathHtml(p, sp) {
    var html = speciesCell(p.states[0], sp);
    p.edges.forEach(function (k, q) {
      var more = (sp.counts[sp.links.indexOf(k)] || 1) - 1;
      html += ' <span class="muted">–' + esc(label(eN[k])) + (more > 0 ? ' +' + more : '') + '→</span> ' + speciesCell(p.states[q + 1], sp);
    });
    return html;
  }
  // Every species of a path beside its most stable conformer: the picture of the conformer, its
  // label and the SMILES string (a click chooses the conformer).
  function speciesPics(states, sp) {
    return '<div class="sp-pics">' + states.map(function (s) {
      var i = sp.lowOf[s], smiles = D.species[s] || '';
      return '<button type="button" class="chip thumb" data-node="' + D.id[i] + '" title="' + esc(smiles) + '"><span data-tpt-pic="' + i + '">…</span><span><b>S' + (s + 1) + '</b> · ' + esc(label(i)) + '</span><span><code>' + esc(smiles.length > 28 ? smiles.slice(0, 27) + '…' : smiles) + '</code></span></button>';
    }).join('') + '</div>';
  }
  // The pictures of the structures asked for in `box` (`data-tpt-pic`: a minimum).
  function fillPics(box) {
    var els = Array.prototype.slice.call(box.querySelectorAll('[data-tpt-pic]'));
    if (!els.length) return;
    C.inTurn(els.map(function (el) { return +el.dataset.tptPic; }), function () { return box.isConnected; }, function (n, atoms) {
      if (els[n]) els[n].innerHTML = C.structureSvg(atoms, C.viewOf(atoms));
    });
  }
  // The energetic span of a path of minima or of species where its result has none (a pathway).
  function spanOfPath(p, sp, values, kt) {
    var at = function (s) { return sp ? sp.lowOf[s] : s; };
    var mins = p.states.map(function (s) { return values.e[at(s)]; });
    var tops = p.edges.map(function (k, q) { return Math.max(values.top[k], values.e[at(p.states[q])], values.e[at(p.states[q + 1])]); });
    return energeticSpan(mins, tops, kt);
  }
  // The tables and figures of a result (`r` of analyse(), or the data of mopt-rs for the default).
  function render(r, fromRust) {
    var slot = document.getElementById('tpt-result');
    if (!slot) return;
    shownResult = r;
    var t = r.t, total = Math.exp(t.lnTotal), ax = r.axis === 'g' ? 'free energies' : 'energies of the nodes', values = C.values(r.axis);
    // Selectivity by species.
    var by = {}, keys = [], lowSp = {};
    // The most stable conformer of every species on the energies shown.
    for (var i0 = 0; i0 < M; i0++) { var s0 = spOf(i0); if (s0 !== undefined && (lowSp[s0] === undefined || values.e[i0] < values.e[lowSp[s0]])) lowSp[s0] = i0; }
    function keyOf(i) { var sp = spOf(i); return sp === undefined ? label(i) : 'S' + (sp + 1) + ' ' + D.species[sp]; }
    t.b.forEach(function (s, q) {
      var i = r.states[s], key = keyOf(i), sp = spOf(i);
      if (!by[key]) { by[key] = { f: 0, p: 0, first: sp === undefined ? i : lowSp[sp], ways: [] }; keys.push(key); }
      by[key].f += t.intoB[q];
    });
    // The pathways that end in every end (those that carry its products).
    r.pathways.forEach(function (p, q) { var e = by[keyOf(p.states[p.states.length - 1])]; if (e) e.ways.push(q + 1); });
    var prod = fromRust && A.tpt.products ? A.tpt.products : null, popOf = {};
    if (prod) prod.states.forEach(function (i, q) { popOf[i] = prod.p[q]; });
    if (prod) t.b.forEach(function (s) { var i = r.states[s]; by[keyOf(i)].p += popOf[i] || 0; });
    keys.sort(function (x, y) { return by[y].f - by[x].f; });
    var controls = [];
    if (prod) {
      controls = prod.links.map(function (k, q) { return [eN[k], prod.xl[q]]; }).concat(prod.minima.map(function (i, q) { return [i, prod.xm[q]]; }));
      controls.sort(function (x, y) { return Math.abs(y[1]) - Math.abs(x[1]); });
    }
    // In words first.
    var best = keys[0], first = r.ranked[0], ctl = controls.filter(function (c) { return c[0] >= M; })[0];
    // The rate back from the end: k_BA = F / sum pi q+ (from the data of mopt-rs, or computed).
    var back = fromRust ? A.tpt.rate_back : (function () { var s = 0; r.t.forward.forEach(function (q, k) { if (isFinite(q)) s += t.pi[k] * q; }); return s > 0 ? total / s : 0; })();
    var html = '<div class="tpt-summary"><p><b>In short.</b> From ' + r.a.slice(0, 4).map(chip).join(' ') + (r.a.length > 4 ? ' …' : '') + ' (the start) the reaction reaches the end (' + r.b.length + (r.b.length === 1 ? ' minimum' : ' minima') + ') at <i>k</i><sub>AB</sub> = ' + num(t.rate, 3) + ' s⁻¹, on average once every ' + num(1 / t.rate, 3) + ' s; back from the end at ' + num(back, 3) + ' s⁻¹' + (back > t.rate ? ', faster: at equilibrium the start holds more of the two' : ', slower: the end holds more of the two at equilibrium') + ' (' + ax + ', ' + r.T + ' K).';
    if (best) html += ' ' + pct(total > 0 ? by[best].f / total : 0) + ' of what reacts ends first in ' + chip(by[best].first) + ' <code>' + esc(best) + '</code>' + (keys.length > 1 ? ', the rest in ' + (keys.length - 1) + ' other end(s)' : '') + '.';
    if (r.pathways[0]) html += ' The widest pathway carries ' + pct(r.pathways[0].value / total) + ' of the flux (' + r.pathways[0].edges.length + (r.pathways[0].edges.length === 1 ? ' step).' : ' steps).');
    if (ctl && Math.abs(ctl[1]) >= 0.05) html += ' The rate is controlled most by ' + chip(ctl[0]) + ' (degree of rate control ' + num(ctl[1], 3) + ': lowering its ' + (r.axis === 'g' ? 'free energy' : 'energy') + ' by <i>RT</i> makes the end grow about e<sup>' + num(ctl[1], 2) + '</sup> times as fast).';
    else if (ctl) html += ' No transition state controls the rate at the time of the products (the populations are near equilibrium there).';
    if (first && first.span) html += ' On the most probable path the TOF-determining transition state is ' + chip(eN[first.edges[first.span.tdts]]) + ' over ' + chip(first.states[first.span.tdi]) + ' (energetic span ' + C.f(first.span.span) + ' ' + esc(unit) + ').';
    html += '</p><p class="note">' + (fromRust ? 'Computed by mopt-rs (the default start and end' + (A.tpt.rule ? ': ' + esc(A.tpt.rule) : '') + ')' : 'Computed in this page') + '; ' + r.states.length + ' minima and ' + r.links.length + ' links; reactive flux ' + num(total) + ' s⁻¹, ' + pct(t.lastA) + ' of the population came from the start last.</p></div>';
    html += '<h4>How the reaction flows</h4>' + flowFigure(r, values.e, values.top);
    html += '<h4>Where it ends (selectivity)</h4>' + bars(keys.slice(0, 12).map(function (key) {
      var name = key.length > 38 ? key.slice(0, 37) + '…' : key;
      return [esc(name), total > 0 ? by[key].f / total : 0, pct(total > 0 ? by[key].f / total : 0) + (prod ? ' · ' + pct(by[key].p) + ' at ' + num(A.tpt.time, 2) + ' s' : '')];
    }), false, 'share of the reactive flux into each end' + (prod ? ' · its population at the time' : ''));
    if (first) html += '<h4>The most probable path (' + pct(first.value) + ') and its energetic span</h4>' + spanFigure(first, values.e, values.top);
    var S = r.species, sTotal = S && S.t ? Math.exp(S.t.lnTotal) : 0, sFirst = S && S.ranked ? S.ranked[0] : null;
    if (S && S.t) {
      html += '<h4>Between chemical species</h4><p class="note">The same network with the conformers of every species at equilibrium among themselves (taken to change into each other quickly): a species weighs as its conformers together, and the flux between two species is that of every transition state between conformers of them (named by the lowest, +n more). A species is shown by its most stable conformer; its SMILES string is under its picture.</p>';
      html += '<p>From ' + S.a.map(function (s) { return speciesCell(s, S); }).join(', ') + ' to ' + S.b.slice(0, 6).map(function (s) { return speciesCell(s, S); }).join(', ') + (S.b.length > 6 ? ' …' : '') + ': <i>k</i><sub>AB</sub> = ' + num(S.t.rate, 3) + ' s⁻¹ between species (' + S.species.length + ' species, ' + S.links.length + ' links between them).' + (S.pathways[0] ? ' The widest pathway of species carries ' + pct(sTotal > 0 ? S.pathways[0].value / sTotal : 0) + ' of the flux.' : '') + '</p>';
      if (sFirst) html += '<h4>The most probable path of species (' + pct(sFirst.value) + ') and its energetic span</h4>' + speciesFigure(sFirst, S, values.e, values.top) + speciesPics(sFirst.states, S);
    } else if (S && S.note) html += '<p class="note">' + esc(S.note) + '</p>';
    if (controls.length) html += '<h4>What controls the rate</h4><p class="note">' + esc(A.tpt.time_rule || '') + ' (t = ' + num(A.tpt.time, 3) + ' s; the end holds ' + pct(prod.value) + '). A degree of rate control is how much the population of the end changes when the ' + (r.axis === 'g' ? 'free energy' : 'energy') + ' of one node is lowered (Campbell): positive for a transition state that slows the reaction, negative for a minimum that holds it back; those of the transition states sum to ' + num(prod.time_scaling, 3) + (prod.whole ? '' : ' (the kinetics of the minima of the paths alone)') + '.</p>' + bars(controls.slice(0, 10).map(function (c) { return [esc(label(c[0])), c[1], num(c[1], 3), c[0] >= M ? '#d97706' : '#0d9488']; }), true, 'degree of rate control (orange: transition states, teal: minima)');
    // The numbers.
    html += '<details><summary>The numbers: ends, pathways, paths, committors</summary>';
    html += '<div class="table-wrap"><table><thead><tr><th>end</th><th>share of the reactive flux</th>' + (prod ? '<th>population at ' + num(A.tpt.time, 3) + ' s</th>' : '') + '<th>pathways into it (#, the widest first)</th></tr></thead><tbody>' + keys.slice(0, 30).map(function (key) {
      return '<tr><td>' + chip(by[key].first) + ' <code>' + esc(key) + '</code></td><td class="num">' + pct(total > 0 ? by[key].f / total : 0) + '</td>' + (prod ? '<td class="num">' + pct(by[key].p) + '</td>' : '') + '<td>' + (by[key].ways.length ? by[key].ways.slice(0, 6).join(', ') : '—') + '</td></tr>';
    }).join('') + '</tbody></table></div>';
    html += '<h4>Pathways of the net flux</h4><div class="table-wrap"><table><thead><tr><th>#</th><th>pathway</th><th>flux (s⁻¹)</th><th>share</th><th></th></tr></thead><tbody>' + r.pathways.map(function (p, q) {
      return '<tr><td>' + (q + 1) + '</td><td>' + pathHtml(p) + '</td><td class="num">' + num(p.value) + '</td><td class="num">' + pct(total > 0 ? p.value / total : 0) + '</td><td><button type="button" class="dl" data-tpt-mark="w' + q + '">on the figures</button> <button type="button" class="dl" data-tpt-profile="w' + q + '">profile</button></td></tr>';
    }).join('') + '</tbody></table></div><div data-profile-slot="w"></div>';
    html += '<h4>Most probable paths</h4><div class="table-wrap"><table><thead><tr><th>#</th><th>path</th><th>probability</th><th>energetic span (' + esc(unit) + ')</th><th>TDTS</th><th>TDI</th><th></th></tr></thead><tbody>' + r.ranked.map(function (p, q) {
      var s = p.span;
      return '<tr><td>' + (q + 1) + '</td><td>' + pathHtml(p) + '</td><td class="num">' + pct(p.value) + '</td><td class="num">' + (s ? C.f(s.span) : '—') + '</td><td>' + (s ? chip(eN[p.edges[s.tdts]]) : '') + '</td><td>' + (s ? chip(p.states[s.tdi]) : '') + '</td><td><button type="button" class="dl" data-tpt-mark="r' + q + '">on the figures</button> <button type="button" class="dl" data-tpt-profile="r' + q + '">profile</button></td></tr>';
    }).join('') + '</tbody></table></div><div data-profile-slot="r"></div>';
    if (S && S.t) {
      html += '<h4>The species</h4><div class="table-wrap"><table><thead><tr><th>species</th><th>most stable conformer</th><th>' + esc(unit) + '</th><th>SMILES</th><th>structure</th></tr></thead><tbody>' + S.species.slice(0, 60).map(function (s) {
        var i = S.lowOf[s];
        return '<tr data-node="' + D.id[i] + '"><td><b>S' + (s + 1) + '</b></td><td>' + chip(i) + '</td><td class="num">' + C.f(values.e[i]) + '</td><td><code>' + esc(D.species[s] || '') + '</code></td><td><span data-tpt-pic="' + i + '">…</span></td></tr>';
      }).join('') + '</tbody></table></div>';
      html += '<h4>Pathways of the net flux between species</h4><div class="table-wrap"><table><thead><tr><th>#</th><th>pathway</th><th>flux (s⁻¹)</th><th>share</th><th></th></tr></thead><tbody>' + S.pathways.map(function (p, q) {
        return '<tr><td>' + (q + 1) + '</td><td>' + speciesPathHtml(p, S) + '</td><td class="num">' + num(p.value) + '</td><td class="num">' + pct(sTotal > 0 ? p.value / sTotal : 0) + '</td><td><button type="button" class="dl" data-tpt-profile="sw' + q + '">profile</button></td></tr>';
      }).join('') + '</tbody></table></div><div data-profile-slot="sw"></div>';
      html += '<h4>Most probable paths between species</h4><div class="table-wrap"><table><thead><tr><th>#</th><th>path</th><th>probability</th><th>energetic span (' + esc(unit) + ')</th><th></th></tr></thead><tbody>' + S.ranked.map(function (p, q) {
        return '<tr><td>' + (q + 1) + '</td><td>' + speciesPathHtml(p, S) + '</td><td class="num">' + pct(p.value) + '</td><td class="num">' + (p.span ? C.f(p.span.span) : '—') + '</td><td><button type="button" class="dl" data-tpt-profile="sr' + q + '">profile</button></td></tr>';
      }).join('') + '</tbody></table></div><div data-profile-slot="sr"></div>';
    }
    if (controls.length) html += '<h4>Degrees of rate control</h4><div class="table-wrap"><table><thead><tr><th>node</th><th>degree of rate control</th></tr></thead><tbody>' + controls.slice(0, 12).map(function (c) {
      return '<tr><td>' + chip(c[0]) + '</td><td class="num">' + num(c[1], 4) + '</td></tr>';
    }).join('') + '</tbody></table></div>';
    // The minima nearest to a committor of one half (the transition region).
    var middle = r.states.map(function (i, q) { return [i, t.forward[q]]; }).filter(function (x) { return typeof x[1] === 'number' && isFinite(x[1]) && x[1] > 0 && x[1] < 1; });
    middle.sort(function (x, y) { return Math.abs(x[1] - 0.5) - Math.abs(y[1] - 0.5); });
    if (middle.length) html += '<h4>Committors</h4><p class="note">The minima whose committor to the end <i>q</i>⁺ is nearest to one half (the probability to reach the end before the start).</p><div class="table-wrap"><table><thead><tr><th>minimum</th><th><i>q</i>⁺</th></tr></thead><tbody>' + middle.slice(0, 10).map(function (x) {
      return '<tr><td>' + chip(x[0]) + '</td><td class="num tpt-q">' + num(x[1], 4) + '</td></tr>';
    }).join('') + '</tbody></table></div>';
    html += '</details>';
    slot.innerHTML = html;
    slot.querySelectorAll('[data-tpt-profile]').forEach(function (btn) {
      btn.addEventListener('click', function () {
        var key = btn.dataset.tptProfile, kind = key.replace(/[0-9]+$/, ''), q = +key.slice(kind.length), species = kind[0] === 's';
        var list = species ? (kind === 'sw' ? S.pathways : S.ranked) : (kind === 'w' ? r.pathways : r.ranked), p = list && list[q];
        var box = slot.querySelector('[data-profile-slot="' + kind + '"]');
        if (!p || !box) return;
        var kt = r.kt || (GAS[unit] || GAS['kcal/mol']) * r.T;
        if (!p.span) p.span = spanOfPath(p, species ? S : null, values, kt);
        box.innerHTML = '<p class="note">The profile of ' + (kind === 'w' ? 'pathway ' : kind === 'r' ? 'path ' : kind === 'sw' ? 'the pathway of species ' : 'the path of species ') + (q + 1) + '.</p>' + (species ? speciesFigure(p, S, values.e, values.top) + speciesPics(p.states, S) : spanFigure(p, values.e, values.top));
        fillPics(box);
        box.scrollIntoView({ block: 'nearest' });
      });
    });
    fillPics(slot);
    slot.querySelectorAll('[data-tpt-mark]').forEach(function (btn) {
      btn.addEventListener('click', function () {
        var key = btn.dataset.tptMark, p = (key[0] === 'w' ? r.pathways : r.ranked)[+key.slice(1)];
        if (!p) return;
        C.mark(p.states.concat(p.edges.map(function (k) { return eN[k]; })), p.edges);
        var net = document.getElementById('network');
        if (net) net.scrollIntoView({ block: 'start' });
      });
    });
    colourAgain();
  }
  // The slow relaxations as a figure: the time of every relaxation (log scale) and where the
  // gap is; the sets of PCCA+ as bars of their occupation.
  function pccaFigures() {
    var P = A && A.pcca, slot = document.getElementById('pcca-result');
    if (!P || !slot || !P.rates.length) return;
    var W = 780, H = 220, L0 = 56, R0 = 16, T0 = 26, B0 = 36, pw = W - L0 - R0, ph = H - T0 - B0, n = P.rates.length;
    // A rate that is zero, missing or below the smallest number has no finite time: it is left
    // out of the scale (and drawn at its top), and the grid has at most 40 lines.
    var times = P.rates.map(function (mu) { return typeof mu === 'number' && mu > 0 && isFinite(mu) ? Math.log(1 / mu) / Math.LN10 : Infinity; });
    var finite = times.filter(function (tv) { return isFinite(tv); });
    if (!finite.length) return;
    var lo = Math.floor(Math.min.apply(null, finite)) - 1, hi = Math.ceil(Math.max.apply(null, finite));
    if (hi - lo > 40) lo = hi - 40;
    times = times.map(function (tv) { return isFinite(tv) ? Math.max(tv, lo) : hi; });
    var slotW = pw / n;
    function Y(v) { return T0 + ph * (hi - v) / (hi - lo); }
    var svg = '<svg viewBox="0 0 ' + W + ' ' + H + '" ' + FIG + ' role="img" aria-label="The slowest relaxation times" xmlns="http://www.w3.org/2000/svg">';
    svg += svgText(L0, 14, 'The slowest relaxations: log10 of their times (s); left of the dashed line, the ' + (P.proposed - 1) + ' process(es) between the ' + P.proposed + ' metastable sets', 'start', 11, 'var(--muted,#666)');
    for (var v = lo; v <= hi; v++) svg += '<line x1="' + L0 + '" x2="' + (W - R0) + '" y1="' + Y(v).toFixed(1) + '" y2="' + Y(v).toFixed(1) + '" style="stroke:var(--line,#ddd)"/>' + svgText(L0 - 6, Y(v) + 4, String(v), 'end', 10, 'var(--muted,#666)');
    times.forEach(function (tv, k) {
      var x = L0 + slotW * k + slotW * 0.2, w = slotW * 0.6, slow = k < P.proposed - 1;
      svg += '<rect x="' + x.toFixed(1) + '" y="' + Y(tv).toFixed(1) + '" width="' + w.toFixed(1) + '" height="' + (Y(lo) - Y(tv)).toFixed(1) + '" rx="3" style="fill:' + (slow ? 'var(--accent,#0a7cff)' : 'var(--muted,#999)') + ';opacity:.8"><title>relaxation ' + (k + 1) + ': ' + num(1 / P.rates[k], 3) + ' s</title></rect>';
      svg += svgText(x + w / 2, H - B0 + 14, String(k + 1), 'middle', 10, 'var(--muted,#666)');
    });
    var gx = L0 + slotW * (P.proposed - 1);
    svg += '<line x1="' + gx.toFixed(1) + '" x2="' + gx.toFixed(1) + '" y1="' + T0 + '" y2="' + (H - B0) + '" style="stroke:#dc2626;stroke-width:1.5;stroke-dasharray:5 4"/>';
    svg += svgText(L0 + pw / 2, H - 6, 'relaxation (slowest first); the gap: ×' + num(P.gap, 3) + ' in rate', 'middle', 11, 'var(--muted,#666)');
    svg += '</svg>';
    var occupied = '';
    if (P.occupation) occupied = bars(P.occupation.map(function (o, j) { return ['set ' + (j + 1), o, pct(o), PALETTE[j % PALETTE.length]]; }), false, 'the metastable sets of PCCA+ and their share of the population at equilibrium (the colours of “Colour: metastable sets”)');
    var box = document.createElement('div');
    var doubts = P.doubts || [];
    box.innerHTML = doubts.length ? '<p><b>In short.</b> The network does not fall into metastable sets: ' + esc(doubts.join('; ')) + '. The ' + P.proposed + ' sets below are the grouping with the largest gap there is (×' + num(P.gap, 3) + ').</p>' + svg + occupied : '<p><b>In short.</b> The network relaxes in steps: the ' + (P.proposed - 1) + ' slowest process(es) are far slower than the rest (×' + num(P.gap, 3) + '), so the minima fall into ' + P.proposed + ' metastable set(s) that interconvert slowly, each at equilibrium inside within its own time.</p>' + svg + occupied;
    slot.insertBefore(box, slot.firstChild);
  }
  // The data of mopt-rs as a result.
  function fromRust() {
    var R = A.tpt, local = {};
    R.states.forEach(function (s, k) { local[s] = k; });
    var role = new Int8Array(R.states.length);
    R.a.forEach(function (i) { role[local[i]] = 1; });
    R.b.forEach(function (i) { role[local[i]] = 2; });
    var t = { a: R.a.map(function (i) { return local[i]; }), b: R.b.map(function (i) { return local[i]; }), role: role, forward: R.forward, backward: R.backward, lnFlux: R.lf.map(function (v, k) { return [v === null ? -Infinity : v, R.lb[k] === null ? -Infinity : R.lb[k]]; }), lnTotal: R.ln_total, lastA: R.last_in_a, rate: R.rate, intoB: R.into_b };
    function path(p) { return { states: p.s, edges: p.l, value: p.v, span: p.span ? { span: p.span.e, effective: p.span.eff, tdts: p.span.tdts, tdi: p.span.tdi } : null }; }
    var S = A.species_tpt, sp = null;
    if (S) {
      var lowOf = {};
      S.species.forEach(function (s, g) { lowOf[s] = S.lowest[g]; });
      sp = { species: S.species, lowest: S.lowest, lowOf: lowOf, links: S.edges, counts: S.counts, a: S.a, b: S.b, t: { forward: S.forward, lnTotal: S.ln_total, rate: S.rate, lastA: S.last_in_a, intoB: S.into_b }, pathways: S.pathways.map(path), ranked: S.ranked.map(path) };
    }
    return { states: R.states, a: R.a, b: R.b, links: R.edges, t: t, pathways: R.pathways.map(path), ranked: R.ranked.map(path), T: +A.temperature, axis: A.axis, kt: +A.kt, species: sp };
  }
  var tStart = document.getElementById('tpt-start'), tEnd = document.getElementById('tpt-end'), tCount = document.getElementById('tpt-count'), tTemp = document.getElementById('tpt-temperature');
  function minimaOf(text) {
    var found = [], bad = [];
    String(text || '').split(/[,;\s]+/).filter(Boolean).forEach(function (w) {
      var key = w.toUpperCase();
      if (/^[0-9]+$/.test(key)) key = 'EQ' + key;
      var sp = /^S(\d+)$/.exec(key);
      if (sp && D.species_of) { var s = +sp[1] - 1, any = false; for (var i = 0; i < M; i++) if (spOf(i) === s) { found.push(i); any = true; } if (!any) bad.push(w); return; }
      if (C.byLabel[key] !== undefined) found.push(C.byLabel[key]); else bad.push(w);
    });
    return { minima: found, bad: bad };
  }
  function setDefault() {
    if (!A || !A.tpt) return;
    var words = function (list) {
      // Whole species as S3 where every conformer is in the list.
      var bySp = {}, out = [], i;
      list.forEach(function (j) { var s = spOf(j); if (s !== undefined) bySp[s] = (bySp[s] || 0) + 1; });
      var whole = {};
      Object.keys(bySp).forEach(function (s) { var n = 0; for (i = 0; i < M; i++) if (spOf(i) === +s) n++; if (n === bySp[s]) whole[s] = 1; });
      var done = {};
      list.forEach(function (j) { var s = spOf(j); if (s !== undefined && whole[s]) { if (!done[s]) { out.push('S' + (+s + 1)); done[s] = 1; } } else out.push(label(j)); });
      return out.join(', ');
    };
    if (tStart) tStart.value = words(A.tpt.a);
    if (tEnd) tEnd.value = words(A.tpt.b);
    if (tTemp) tTemp.value = String(+A.temperature);
    render(fromRust(), true);
  }
  function compute() {
    var slot = document.getElementById('tpt-result');
    var a = minimaOf(tStart.value), b = minimaOf(tEnd.value), T = +(tTemp.value || A && A.temperature || D.temperature);
    if (a.bad.length || b.bad.length) { slot.innerHTML = '<p class="warn">Not a minimum or species shown: ' + esc(a.bad.concat(b.bad).join(', ')) + '</p>'; return; }
    if (!a.minima.length || !b.minima.length || !(T > 0)) { slot.innerHTML = '<p class="warn">Give a start, an end and a temperature.</p>'; return; }
    if (C.axis() === 'g' && T !== C.freeTemperature() && !C.setFreeTemperature(T)) { slot.innerHTML = '<p class="warn">The free energies of this page are those of ' + C.freeTemperature() + ' K.</p>'; return; }
    try { render(analyse(C.axis(), T, a.minima, b.minima, +(tCount ? tCount.value : 10) || 10), false); }
    catch (e) { slot.innerHTML = '<p class="warn">' + esc(e.message) + '</p>'; }
  }
  var computeButton = document.getElementById('tpt-compute'), defaultButton = document.getElementById('tpt-default');
  if (computeButton) computeButton.addEventListener('click', compute);
  if (defaultButton) defaultButton.addEventListener('click', setDefault);
  [tStart, tEnd, tTemp].forEach(function (el) { if (el) el.addEventListener('keydown', function (e) { if (e.key === 'Enter') compute(); }); });

  // ---- Colours of the map and the graph ----
  var bar = document.querySelector('[data-colour-bar]'), select = document.querySelector('[data-colour-by]');
  var slider = document.querySelector('[data-cluster-threshold]'), sliderBox = document.querySelector('[data-cluster-slider]'), sliderText = document.querySelector('[data-cluster-value]');
  var note = document.querySelector('[data-colour-note]');
  var PALETTE = ['#2563eb', '#dc2626', '#16a34a', '#d97706', '#9333ea', '#0891b2', '#db2777', '#65a30d', '#7c2d12', '#4f46e5', '#0d9488', '#b45309'];
  var firstLink = new Int32Array(N).fill(-1);
  for (var k0 = 0; k0 < L; k0++) if (firstLink[eN[k0]] < 0) firstLink[eN[k0]] = k0;
  // The colour of a saddle: that of its two minima where they agree.
  function withSaddles(ofMinimum) {
    return function (i) {
      if (i < M) return ofMinimum(i);
      var k = firstLink[i];
      if (k < 0) return null;
      var x = ofMinimum(eA[k]), y = ofMinimum(eB[k]);
      return x === y ? x : '#c4c4c4';
    };
  }
  function legend(items) {
    return function (ctx, W, H, fg) {
      ctx.save(); ctx.font = '10px system-ui, sans-serif'; ctx.textAlign = 'left'; ctx.textBaseline = 'middle';
      items.slice(0, 12).forEach(function (it, q) {
        var y = 30 + 15 * q;
        ctx.fillStyle = it[0]; ctx.fillRect(W - 108, y - 5, 10, 10);
        ctx.fillStyle = fg; ctx.fillText(it[1], W - 94, y);
      });
      ctx.restore();
    };
  }
  function clustersAt(merges, threshold) {
    var parent = [], i;
    for (i = 0; i < M; i++) parent[i] = i;
    function root(a) { while (parent[a] !== a) { parent[a] = parent[parent[a]]; a = parent[a]; } return a; }
    for (var q = 0; q < merges.h.length; q++) {
      if (!(merges.h[q] <= threshold)) continue;
      var ra = root(merges.a[q]), rb = root(merges.b[q]);
      if (ra !== rb) parent[Math.max(ra, rb)] = Math.min(ra, rb);
    }
    var number = {}, next = 0, out = [];
    for (i = 0; i < M; i++) { var r = root(i); if (number[r] === undefined) number[r] = next++; out.push(number[r]); }
    return out;
  }
  function colourAgain() {
    if (!select) return;
    var how = select.value, ax = C.axis();
    if (sliderBox) sliderBox.hidden = !(how === 'top' || how === 'barrier');
    if (note) note.textContent = '';
    if (how === 'top' || how === 'barrier') {
      var merges = A && A.clusters && A.clusters[ax] ? A.clusters[ax][how] : null;
      if (!merges) { C.colour(null); return; }
      var steps = merges.h.length, at = Math.round(+slider.value / 1000 * steps), threshold = at > 0 ? merges.h[at - 1] : -Infinity;
      var labels = clustersAt(merges, threshold), size = {};
      labels.forEach(function (c) { size[c] = (size[c] || 0) + 1; });
      var order = Object.keys(size).map(Number).filter(function (c) { return size[c] > 1; }).sort(function (x, y) { return size[y] - size[x] || x - y; });
      var colourOf = {};
      order.forEach(function (c, q) { colourOf[c] = PALETTE[q % PALETTE.length]; });
      var count = Object.keys(size).length;
      if (sliderText) sliderText.textContent = (at > 0 ? '≤ ' + C.f(threshold) + ' ' + unit : 'none') + ': ' + count + ' cluster(s), ' + order.length + ' of more than one minimum';
      var f = withSaddles(function (i) { return colourOf[labels[i]] || '#c4c4c4'; });
      f.legend = legend(order.slice(0, 12).map(function (c, q) { var first = labels.indexOf(c); return [PALETTE[q % PALETTE.length], label(first) + ' ×' + size[c]]; }));
      C.colour(f);
    } else if (how === 'pcca' && A && A.pcca && A.pcca.chi) {
      var m = A.pcca.sets, setOf = {};
      A.pcca.states.forEach(function (i, q) {
        var best = 0;
        for (var j = 1; j < m; j++) if (A.pcca.chi[q * m + j] > A.pcca.chi[q * m + best]) best = j;
        setOf[i] = best;
      });
      var g = withSaddles(function (i) { return setOf[i] === undefined ? '#c4c4c4' : PALETTE[setOf[i] % PALETTE.length]; });
      var items = [];
      for (var j = 0; j < m; j++) items.push([PALETTE[j % PALETTE.length], 'set ' + (j + 1) + ' · ' + pct(A.pcca.occupation[j])]);
      g.legend = legend(items);
      C.colour(g);
      if (note) note.textContent = 'Each minimum in the set of its largest membership (PCCA+, ' + m + ' sets); grey: not in the part of the network analysed.';
    } else if (how === 'superstates' && C.superstates()) {
      var sp1 = C.superstates(), order1 = sp1.names.map(function (n, q) { return q; }).filter(function (q) { return sp1.sizes[q] > 1; }), colour1 = {};
      order1.forEach(function (q, k) { colour1[q] = PALETTE[k % PALETTE.length]; });
      var g1 = withSaddles(function (i) { return colour1[sp1.of[i]] || '#c4c4c4'; });
      g1.legend = legend(order1.slice(0, 12).map(function (q) { return [colour1[q], sp1.names[q] + ' ×' + sp1.sizes[q]]; }));
      C.colour(g1);
      if (note) note.textContent = sp1.names.length + ' superstates of RCMC at ' + sp1.time.toExponential(2) + ' s (“Kinetics of chosen paths and the whole network”); grey: alone, or not in the network used.';
    } else if (how === 'committor' && shownResult) {
      var r = shownResult, q = {};
      r.states.forEach(function (i, s) { q[i] = r.t.forward[s]; });
      var h = withSaddles(function (i) { return typeof q[i] !== 'number' || !isFinite(q[i]) ? '#c4c4c4' : C.scale(q[i]); });
      h.legend = legend([[C.scale(0), 'q⁺ = 0 (start)'], [C.scale(0.5), 'q⁺ = 0.5'], [C.scale(1), 'q⁺ = 1 (end)']]);
      C.colour(h);
    } else C.colour(null);
  }
  if (bar && select) {
    var options = '<option value="energy">energy</option>';
    if (A && A.clusters && Object.keys(A.clusters).length) options += '<option value="top">clusters by the transition states</option><option value="barrier">clusters by barriers</option>';
    if (A && A.pcca && A.pcca.chi) options += '<option value="pcca">metastable sets (PCCA+)</option>';
    if (A && A.tpt) options += '<option value="committor">committor to the end</option>';
    select.innerHTML = options;
    var savedColour = C.stored('mopt-mapper-colour');
    if (savedColour && select.querySelector('option[value="' + savedColour + '"]')) select.value = savedColour;
    select.addEventListener('change', function () { C.store('mopt-mapper-colour', select.value); colourAgain(); });
    if (slider) slider.addEventListener('input', colourAgain);
    // The energies shown, where every minimum has a free energy.
    var axisBox = document.querySelector('[data-energy-choice]'), axisSelect = document.querySelector('[data-energy-axis]');
    var free = !!D.g && (function () { for (var i = 0; i < M; i++) if (D.g[i] === null || D.g[i] === undefined) return false; return M > 0; })();
    if (axisBox && axisSelect && free) {
      axisBox.hidden = false;
      var wanted = C.stored('mopt-mapper-energy') || (A ? A.axis : 'e');
      if (wanted === 'g') C.setAxis('g');
      axisSelect.value = C.axis();
      axisSelect.addEventListener('change', function () { C.setAxis(axisSelect.value); C.store('mopt-mapper-energy', axisSelect.value); colourAgain(); });
    }
    // The superstates of the last contraction of the page.
    document.addEventListener('mopt-superstates', function () {
      if (!select.querySelector('option[value="superstates"]')) select.insertAdjacentHTML('beforeend', '<option value="superstates">superstates (RCMC)</option>');
      if (select.value === 'superstates') colourAgain();
    });
    bar.hidden = false;
  }

  // ---- The methods of the map ----
  var methodBox = document.querySelector('[data-map-method-label]'), method = document.querySelector('[data-map-method]');
  if (methodBox && method && C.mapFigure && A && A.maps && !D.map_axes && Object.keys(A.maps).length) {
    var NAMES = { pca: 'principal components', tsne: 't-SNE', umap: 'UMAP', gtm: 'GTM' }, SHORT = { pca: 'PC', tsne: 't-SNE ', umap: 'UMAP ', gtm: 'GTM ' };
    method.innerHTML = '<option value="mds">classical scaling</option>' + Object.keys(A.maps).map(function (m) {
      var share = A.maps[m].share ? ' (' + A.maps[m].share.map(function (s) { return (100 * s).toFixed(0) + ' %'; }).join(', ') + ')' : '';
      return '<option value="' + m + '">' + esc(NAMES[m] || m) + share + '</option>';
    }).join('');
    var axisLabels = Array.prototype.filter.call(document.querySelectorAll('.axisbar label'), function (l) { return l !== methodBox; });
    // What the map of another method is (the caption of the page is that of classical scaling).
    var ABOUT = {
      pca: 'The map: the principal components of the mass-weighted Cartesian coordinates, every structure superposed on the lowest minimum (the shares of the spread are beside the method).',
      tsne: 'The map: t-SNE (van der Maaten and Hinton 2008; perplexity 30) of the same distances as classical scaling. Neighbours stay together; the distances between groups and their sizes mean little.',
      umap: 'The map: UMAP (McInnes, Healy and Melville 2018; 15 neighbours, min_dist 0.1, started from classical scaling) of the same distances. Neighbours stay together; the distances between groups are kept only roughly.',
      gtm: 'The map: the generative topographic mapping (Bishop, Svensén and Williams 1998) of the first ten principal coordinates, every structure at the mean of its posterior over a 12 × 12 grid.'
    };
    var about = document.createElement('p'), panel = methodBox.closest('[data-view]');
    about.className = 'note'; about.hidden = true; about.setAttribute('data-map-method-note', '');
    var wrap = panel && panel.querySelector('[data-canvas]');
    if (wrap && wrap.parentNode) wrap.parentNode.insertBefore(about, wrap.nextSibling);
    var useMethod = function () {
      var m = method.value, warn = document.querySelector('[data-map-warning]'), shares = document.querySelector('[data-map-shares]');
      axisLabels.forEach(function (l) { l.hidden = m !== 'mds'; });
      about.textContent = ABOUT[m] || ''; about.hidden = m === 'mds';
      if (shares) shares.hidden = m !== 'mds';
      if (m === 'mds') {
        var ax = C.axes();
        C.mapFigure.load(D.pc[ax[0]], D.pc[ax[1]], ['PCo' + (ax[0] + 1), 'PCo' + (ax[1] + 1)]);
        if (warn) warn.hidden = (D.pc_share[ax[0]] + D.pc_share[ax[1]]) >= 0.5;
      } else {
        var place = A.maps[m];
        if (warn) warn.hidden = true;
        C.mapFigure.load(place.x, place.y, [SHORT[m] + '1', SHORT[m] + '2', m === 'pca' && !D.variables ? ' (Å amu½)' : '']);
      }
      C.store('mopt-mapper-method', m);
    };
    methodBox.hidden = false;
    var savedMethod = C.stored('mopt-mapper-method');
    if (savedMethod && method.querySelector('option[value="' + savedMethod + '"]')) { method.value = savedMethod; useMethod(); }
    method.addEventListener('change', useMethod);
  }

  // ---- The structures of every species ----
  var species = document.getElementById('species');
  if (species && D.species && D.species.length) {
    var members = D.species.map(function () { return []; });
    for (var i8 = 0; i8 < M; i8++) { var s8 = spOf(i8); if (s8 !== undefined) members[s8].push(i8); }
    var box = document.createElement('details');
    box.setAttribute('data-species-gallery', '');
    box.innerHTML = '<summary>The structures of every species (its SMILES string and its conformers, the lowest first)</summary><div class="sp-gallery"></div><p class="note">The 12 lowest conformers of each of the 60 lowest species, each laid on the one before it; a click chooses the minimum.</p>';
    var table = species.querySelector('.table-wrap');
    if (table && table.nextSibling) species.insertBefore(box, table.nextSibling); else species.appendChild(box);
    var filled = false;
    box.addEventListener('toggle', function () {
      if (!box.open || filled) return;
      filled = true;
      var gallery = box.querySelector('.sp-gallery'), html = '', shown = C.values(C.axis());
      D.species.slice(0, 60).forEach(function (smiles, k) {
        // The most stable conformer of the species on the energies shown.
        var low = members[k].reduce(function (b, i) { return b < 0 || shown.e[i] < shown.e[b] ? i : b; }, -1);
        html += '<div class="sp-row"><div><b>S' + (k + 1) + '</b> <code>' + esc(smiles) + '</code> <span class="muted">' + members[k].length + ' conformer(s)</span>' + (low >= 0 ? ' · most stable: ' + chip(low) + ' (' + C.f(shown.e[low]) + ' ' + esc(unit) + ')' : '') + '</div><div class="sp-pics" data-sp="' + k + '">' + members[k].slice(0, 12).map(function (i) {
          return '<button type="button" class="chip thumb" data-node="' + D.id[i] + '"><span data-pic>…</span><span>' + esc(label(i)) + ' · ' + C.f(D.e[i]) + '</span></button>';
        }).join('') + '</div></div>';
      });
      gallery.innerHTML = html;
      var k = 0;
      function nextSpecies() {
        if (k >= Math.min(60, D.species.length) || !box.isConnected) return;
        var list = members[k].slice(0, 12), row = gallery.querySelector('[data-sp="' + k + '"]'), view = null;
        k++;
        C.inTurn(list, function () { return box.isConnected; }, function (n, atoms) {
          if (!view) view = C.viewOf(atoms);
          var pic = row && row.children[n] && row.children[n].querySelector('[data-pic]');
          if (pic) pic.innerHTML = C.structureSvg(atoms, view);
        }, nextSpecies);
      }
      nextSpecies();
    });
  }

  if (A && A.tpt) setDefault();
  pccaFigures();
  colourAgain();
})();
</script>
"##;

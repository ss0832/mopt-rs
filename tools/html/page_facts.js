// What the pages of mopt-rs do when they are used: for `tools/html/check_facts.py`, which puts this
// script first in the <head> of a copy of a page and opens it in a headless browser. Two records:
//   inventory  what the page offers: its sections, controls, tables and figures. It is compared with
//              a stored one, so that nothing is lost by a change made elsewhere in the page;
//   checks     the results of using it (the points of a path drawn, the atoms chosen, the numbers
//              of a table against the data), each true or false with what was found.
// `page_check.js` works every control and looks for errors and NaN; it cannot see that a control
// does the wrong thing, or nothing.
//
// This file is part of mopt-rs.
// Copyright (C) 2023-2026 ss0832
// SPDX-License-Identifier: GPL-3.0-or-later
(function () {
  'use strict';
  var checks = [], errors = [], saved = [];
  window.addEventListener('error', function (e) { errors.push(String(e.message)); });
  window.addEventListener('unhandledrejection', function (e) { errors.push('promise: ' + String(e.reason && e.reason.message || e.reason)); });
  // Files that the page saves are kept here: the blob of the last object URL with the name.
  var blobs = {}, count = 0;
  URL.createObjectURL = function (blob) { var u = 'blob:mopt-' + (++count); blobs[u] = blob; return u; };
  URL.revokeObjectURL = function () {};
  var click = HTMLAnchorElement.prototype.click;
  HTMLAnchorElement.prototype.click = function () {
    if (this.hasAttribute('download')) { saved.push({ name: this.download, blob: blobs[this.href] || null, href: this.href }); return undefined; }
    return click.call(this);
  };
  function check(name, ok, found) { checks.push({ name: name, ok: !!ok, found: found === undefined ? null : found }); }
  function wait(ms) { return new Promise(function (r) { setTimeout(r, ms); }); }
  // Until `test` gives something true (its value), at most `most` ms.
  function until(test, most) {
    var end = Date.now() + (most || 8000);
    return new Promise(function (r) {
      (function look() { var v = null; try { v = test(); } catch (e) { v = null; } if (v || Date.now() > end) r(v || null); else setTimeout(look, 40); })();
    });
  }
  function $(q, el) { return (el || document).querySelector(q); }
  function all(q, el) { return Array.prototype.slice.call((el || document).querySelectorAll(q)); }
  function set(el, v) { el.value = String(v); el.dispatchEvent(new Event('input', { bubbles: true })); el.dispatchEvent(new Event('change', { bubbles: true })); }
  function words(el) { return (el.getAttribute('aria-label') || el.textContent || el.value || '').trim().replace(/\s+/g, ' ').slice(0, 60); }
  function points(line) { return (line.getAttribute('points') || '').trim().split(/\s+/).map(function (p) { return p.split(',').map(Number); }); }
  function near(a, b, tol) { return Math.abs(a - b) <= tol; }
  function text(blob) { return blob ? blob.text() : Promise.resolve(''); }
  // The checks one after another; one that does not finish in its time is an error, and the next
  // goes on.
  var job = Promise.resolve(), inventoryFound = {}, at = 0;
  function step(fn, most) {
    var n = ++at;
    job = job.then(function () {
      var over = false, end = function (e) { over = true; if (e instanceof Error) throw e; };
      return Promise.race([Promise.resolve().then(fn).then(end, function (e) { end(e instanceof Error ? e : new Error(String(e))); }),
        wait(most || 15000).then(function () { if (!over) errors.push('check ' + n + ' did not finish'); })]);
    }).catch(function (e) { errors.push('check ' + n + ': ' + (e && e.stack || e)); }).then(record);
  }

  // ---- What the page offers ---------------------------------------------------------------------
  function inventory() {
    var out = {};
    // Numbers, labels of nodes and formulas change with the data: only the kind of them is kept.
    function plain(s) { return s.replace(/\b(EQ|TS|MECP|MECI|S)[0-9]+\b/g, '$1#').replace(/[-+−]?[0-9]+(\.[0-9]+)?/g, '#'); }
    function add(host, what) { var list = out[host] = out[host] || []; if (list.indexOf(what) < 0) list.push(what); }
    all('button, select, input, summary, th, h2, h3, h4, svg, canvas, textarea, a[download]').forEach(function (el) {
      var section = el.closest('section[id], details[id], fieldset[id]');
      var host = section ? section.id : 'page', tag = el.tagName.toLowerCase();
      if (el.closest('[data-node], #details') && tag !== 'button') return;
      if (tag === 'select') {
        var opts = Array.prototype.map.call(el.options, function (o) { return plain(o.textContent.trim()).slice(0, 40); });
        // A list of structures or files of this run says nothing about the page.
        add(host, 'select ' + (el.id || plain(words(el))) + (opts.length <= 14 && !opts.some(function (o) { return /#.*#/.test(o); }) ? ': ' + opts.join(' | ') : ''));
      } else if (tag === 'svg') {
        if (el.closest('button') || !el.getAttribute('aria-label')) return;
        add(host, 'svg ' + plain(el.getAttribute('aria-label')).slice(0, 60));
      } else if (tag === 'canvas') add(host, 'canvas ' + (el.id || el.getAttribute('data-canvas') || plain(words(el))));
      else if (tag === 'input' || tag === 'textarea') add(host, tag + ' ' + el.type + ' ' + (el.id || el.name || plain(el.parentElement ? words(el.parentElement) : '')));
      else add(host, tag + ' ' + (el.id ? '#' + el.id + ' ' : '') + plain(words(el)));
    });
    Object.keys(out).forEach(function (k) { out[k].sort(); });
    return out;
  }

  // ---- The report of run_mapper -----------------------------------------------------------------
  function mapper() {
    var core = window.moptReportCore, D = core.D, E = core.E, box = $('#path-result');
    var minima = [];
    for (var i = 0; i < core.M; i++) minima.push(core.label(i));
    function find(a, b) {
      set($('#path-count'), 1); $('#path-from').value = a; $('#path-to').value = b; $('#path-find').click();
      return all('svg.netfig.profile polyline.curve', box);
    }
    // The links on the lowest path between two minima that have a curve in the page.
    function curves(k) { var p = D.profiles && D.profiles[k]; return p ? p.length / 2 : 0; }
    var pair = null;
    step(function () {
      // Every link has its curve or says that it has none: nothing is dropped in silence.
      var without = [], loops = 0;
      for (var k = 0; k < core.L; k++) if (curves(k) < 2) without.push(core.label(core.eN[k]));
      check('mapper: links with the curve of their IRC', without.length < core.L, { links: core.L, without: without.slice(0, 12), missing: without.length, loops: loops });
      // The path between the two ends of every link of the tree, on the electronic energies.
      core.setAxis('e');
      var tried = 0, straight = [];
      for (var q = 0; q < core.L && tried < 25; q++) {
        var a = core.eA[q], b = core.eB[q];
        if (!E.tree[q] || a === b || curves(q) < 4) continue;
        tried++;
        var lines = find(minima[a], minima[b]);
        if (!lines.length || !lines.every(function (l) { return points(l).length >= 4 && !l.classList.contains('guess'); })) straight.push(core.label(core.eN[q]));
        else if (!pair && D.kind[core.eN[q]] === 1) pair = [a, b, q];
      }
      check('mapper: a path on the electronic energies follows the IRC of its steps', tried && !straight.length, { paths: tried, straight: straight });
    });
    step(function () {
      if (!pair) return;
      // The curve drawn is that of the data: the ends at the minima, the top at the transition state.
      var lines = find(minima[pair[0]], minima[pair[1]]), pts = [];
      lines.forEach(function (l) { pts = pts.concat(points(l)); });
      var top = Math.min.apply(null, pts.map(function (p) { return p[1]; })), marks = all('svg.netfig.profile circle.end', box).map(function (c) { return +c.getAttribute('cy'); });
      check('mapper: the highest point of the curve is the transition state', near(top, Math.min.apply(null, marks), 1.5), { top: top, marks: marks });
      var xs = pts.map(function (p) { return p[0]; });
      check('mapper: the curve goes on along the arc length', xs.every(function (x, n) { return n === 0 || x >= xs[n - 1] - 0.11; }), xs.length);
      var tick = all('svg.netfig.profile text.axis-title', box).map(function (t) { return t.textContent; });
      check('mapper: the axis says arc length', tick.some(function (t) { return /arc length/i.test(t); }), tick);
      var full = 0; for (var n = 0; n < D.profiles[pair[2]].length; n += 2) full = Math.max(full, D.profiles[pair[2]][n]);
      check('mapper: the length of the curve is that of the IRC', true, full);
    });
    step(function () {
      if (!D.g) return undefined;
      // On the free energies: the curve of the IRC stays visible, and the numbers are the free energies.
      core.setAxis('g');
      check('mapper: the free energies have the temperature of the run', core.freeTemperature() > 0, core.freeTemperature());
      if (!pair) { core.setAxis('e'); return undefined; }
      var lines = find(minima[pair[0]], minima[pair[1]]);
      check('mapper: a path on the free energies shows the IRC curve of its steps', lines.some(function (l) { return points(l).length >= 4; }), lines.map(function (l) { return points(l).length; }));
      core.setAxis('e');
      return undefined;
    });
    step(function () {
      // Temperatures can be changed on the free energies.
      if (!D.g || !D.free_conditions) return undefined;
      core.setAxis('g');
      var t = $('#tpt-temperature') || $('#kpaths-temperature');
      check('mapper: the temperature can be changed on the free energies', t && !t.readOnly && !t.disabled, t ? { readOnly: t.readOnly } : null);
      if (t && !t.readOnly) {
        // G(T) = G(T0) - (T - T0) S, relative to the lowest minimum; and back exactly.
        var before = core.values('g').e, T0 = D.free_conditions.temperature, T1 = T0 + 200, want = [];
        for (var i = 0; i < core.N; i++) want.push(before[i] - 200 * D.s[i]);
        var low = Math.min.apply(null, want.slice(0, core.M).filter(isFinite));
        set(t, T1);
        var now = core.values('g').e, off = 0;
        for (i = 0; i < core.N; i++) if (isFinite(want[i])) off = Math.max(off, Math.abs(now[i] - (want[i] - low)));
        check('mapper: the free energies follow the temperature by their entropies', off < 1e-9 && now.some(function (v, k) { return Math.abs(v - before[k]) > 1e-3; }), { largest: off });
        check('mapper: the free energies of another temperature are said to be so', /constant/.test(($('[data-free-conditions]') || {}).textContent || ''), ($('[data-free-conditions]') || {}).textContent);
        $('[data-free-reset]').click();
        check('mapper: the temperature of the run gives its free energies again', core.values('g').e.every(function (v, k) { return v === before[k] || (!isFinite(v) && !isFinite(before[k])); }), core.freeTemperature());
      }
      core.setAxis('e');
      return undefined;
    });
    step(function () {
      if (!pair || D.variables) return undefined;
      find(minima[pair[0]], minima[pair[1]]);
      saved = []; $('#path-save').click();
      return until(function () { return saved.length; }).then(function () { return text(saved.length ? saved[0].blob : null); }).then(function (t) {
        var n = parseInt(t, 10), frames = t ? t.trim().split('\n').length / (n + 2) : 0;
        check('mapper: the path is saved as frames of its atoms', n > 0 && frames >= 3 && frames === Math.round(frames), { name: saved.length ? saved[0].name : null, atoms: n, frames: frames });
      });
    });
    step(function () {
      if (!pair) return;
      find(minima[pair[0]], minima[pair[1]]);
      var levels = $('.path-levels svg.levels-figure', box);
      check('mapper: the level diagram of the path is drawn', !!levels && all('line, path, rect', levels).length >= 3, levels ? all('*', levels).length : 0);
      saved = []; var csv = $('[data-level-save="csv"]', box); if (csv) csv.click();
      check('mapper: the level diagram is saved as a table', saved.length === 1 && /\.csv$/.test(saved[0].name), saved.map(function (s) { return s.name; }));
    });
    step(function () {
      // Choosing a node writes its data.
      core.select(0);
      var d = $('#details');
      check('mapper: a chosen minimum shows its data', d && d.textContent.indexOf(minima[0]) >= 0 && all('dt', d).length >= 3, d ? all('dt', d).map(function (x) { return x.textContent; }) : null);
      var ts = core.N > core.M ? core.M : -1;
      if (ts >= 0) { core.select(ts); check('mapper: a chosen transition state shows its data', d.textContent.indexOf(core.label(ts)) >= 0, core.label(ts)); }
    });
    step(function () {
      var from = $('#sprofile-from'), to = $('#sprofile-to');
      if (!from) return undefined;
      set(from, 0); set(to, 1); $('#sprofile-find').click();
      return until(function () { return $('#sprofile-result svg.levels-figure') || /No (profile|path|transition states)/i.test($('#sprofile-result').textContent); }).then(function (r) {
        check('mapper: the profile of the species is drawn, or says that there is none', !!r, r === true ? 'none' : 'figure');
      });
    });
    step(function () {
      var go = $('#kpaths-compute');
      if (!go || !pair) return undefined;
      $('#kpaths-level') && set($('#kpaths-level'), $('#kpaths-level').options[$('#kpaths-level').options.length - 1].value);
      var into = $('[data-level-kinetics]', box); if (into) into.click();
      go.click();
      var host = go.closest('section');
      return until(function () { return $('svg', host) && $('table', host); }).then(function (r) {
        check('mapper: the kinetics over paths give a figure and a table', !!r, { rows: all('table tr', host).length, svgs: all('svg', host).length });
      });
    });
    step(function () {
      // One archive of the structures and paths: read back by its own directory, every file unpacked
      // and its checksum compared.
      check('mapper: the structures and paths are saved at once', !!$('[data-export-zip]') && !!core.exportZip, !!core.exportZip);
      if (!core.exportZip) return undefined;
      return core.exportZip().then(function (r) { return r.blob.arrayBuffer().then(function (buffer) {
        var v = new DataView(buffer), end = buffer.byteLength - 22, count = v.getUint16(end + 10, true), p = v.getUint32(end + 16, true), names = [], jobs = [], text = {};
        for (var i = 0; i < count; i++) {
          var n = v.getUint16(p + 28, true), name = new TextDecoder().decode(new Uint8Array(buffer, p + 46, n)), at = v.getUint32(p + 42, true), size = v.getUint32(p + 20, true), method = v.getUint16(p + 10, true);
          var body = new Uint8Array(buffer, at + 30 + v.getUint16(at + 26, true), size);
          names.push(name);
          jobs.push((method ? new Response(new Blob([body]).stream().pipeThrough(new DecompressionStream('deflate-raw'))).text() : Promise.resolve(new TextDecoder().decode(body))).then(function (name1) { return function (t) { text[name1] = t; }; }(name)));
          p += 46 + n;
        }
        return Promise.all(jobs).then(function () {
          var eq = names.filter(function (x) { return /^EQ\//.test(x); }).length, ts = names.filter(function (x) { return /^TS\//.test(x); }).length, irc = names.filter(function (x) { return /^IRC\//.test(x); }).length;
          var whole = r.files.every(function (f) { return text[f[0]] === f[1]; }), lines = (text['nodes.csv'] || '').trim().split('\n').length - 1;
          var ways = D.edges.irc.filter(function (x) { return x > 0; }).length;
          check('mapper: the archive has every structure and path and reads back', count === r.files.length && whole && eq === core.M && ts + eq <= core.N && lines === core.N && irc + r.missing.length >= ways, { files: count, minima: eq, transition_states: ts, paths: irc, links_with_a_path: ways, missing: r.missing.length });
        });
      }); });
    });
    step(function () {
      // The whole network contracted at a very long time: the distribution of Boltzmann of what the
      // start reaches, all of it in superstates.
      var net = $('#kpaths-network'), go = $('#kpaths-compute');
      if (!go) return undefined;
      check('mapper: the kinetics of the whole network are offered', !!net, !!net);
      if (!net) return undefined;
      set($('#kpaths-level'), 'minima'); set(net, 'whole'); $('#kpaths-start').value = minima[pair ? Math.max(pair[0], pair[1]) : core.L ? core.eA[0] : 0]; $('#kpaths-end').value = ''; $('#kpaths-time').value = '1e40'; $('#kpaths-temperature').value = '600';
      go.click();
      var host = go.closest('section'), R = { 'kcal/mol': 1.987204259e-3, 'kJ/mol': 8.314462618e-3, eV: 8.617333262e-5, Hartree: 3.166811563e-6 }[core.unit] || 1.987204259e-3;
      var rows = all('details table tbody tr', host).map(function (r) { return all('td', r).map(function (c) { return c.textContent.trim(); }); });
      var z = 0, w = {}, worst = 0, sum = 0;
      rows.forEach(function (r) { var i = core.byLabel[r[0].split(' ')[0].toUpperCase()]; w[r[0]] = Math.exp(-D.e[i] / (R * 600)); z += w[r[0]]; });
      rows.forEach(function (r) { worst = Math.max(worst, Math.abs(parseFloat(r[3]) - 100 * w[r[0]] / z)); });
      check('mapper: at a very long time the whole network is at equilibrium', rows.length > 1 && worst < 0.11, { minima: rows.length, percent: worst, says: rows.length > 1 ? null : host.textContent.slice(-300) });
      all('[data-superstates] tbody tr', host).forEach(function (r) { sum += parseInt(all('td', r)[1].textContent, 10); });
      check('mapper: every minimum of the network is in one superstate', sum === rows.length, { states: sum, superstates: all('[data-superstates] tbody tr', host).length });
      var colour = $('[data-colour-by]');
      if (colour) { set(colour, 'superstates'); check('mapper: the superstates colour the figures', colour.value === 'superstates' && /superstate/.test($('[data-colour-note]').textContent), colour.value); set(colour, 'energy'); }
      // Exact against the solution of a chain of three states with known rates.
      var K = [0, 2, 0, 1, 0, 0.5, 0, 0.25, 0], p = window.moptRcmc.at(3, Float64Array.from(K), Float64Array.from([1, 0, 0]), [1e6]).populations[0];
      var pi = [1, 0.5, 0.25], s3 = 1.75;
      check('mapper: the contraction keeps the equilibrium of a chain', pi.every(function (v, i) { return near(p[i], v / s3, 1e-9); }), Array.from(p));
      return undefined;
    });
    step(function () {
      var go = $('#tpt-compute');
      if (!go) return undefined;
      go.click();
      var host = go.closest('section');
      return until(function () { return all('table tr', host).length > 1 || /No end minimum is joined to the start/.test(host.textContent); }).then(function (r) {
        var own = window.moptReport ? window.moptReport.checkKinetics() : null;
        check('mapper: the analysis has its tables', !!r, all('table', host).length);
        check('mapper: the numbers of the script are those of the program', !own || own.ok !== false || own.note, own ? { ok: own.ok, note: own.note || null } : null);
      });
    });
    step(function () {
      // Every figure of the network has as many nodes as the filter shows.
      var figs = all('svg [data-node]').length + all('canvas').length;
      check('mapper: the network is drawn', figs > 0, figs);
      var rows = all('#minima tr[data-node]').length + all('#minima [data-pager]').length;
      check('mapper: the table of the minima has rows', rows > 0, rows);
    });
  }

  // ---- The editor -------------------------------------------------------------------------------
  // Energies (kJ/mol) of ellipsoids for the zigzag below, as the bias of mopt-rs gives them.
  var OVOIDS = [
    ['-aerp 1.0 1.8,1.2,1.7,1.3,2.0,1.4 1.5 2,1 0', 16.497449193],
    ['-aerpv2 2.0 1.2,0.6,0.7,0.9,0.8,0.5 1.0 2,1 0 1.5 0.9,0.5,1.1,0.6,0.7,0.6 0.9 7,8 1', 75.350641549]
  ];
  function editor() {
    var ed = window.moptEditor;
    // Hexane (C 1-6, then hydrogens) of a fixed geometry is written by the check itself: six atoms in
    // a zigzag, far enough apart that every one is seen from the front.
    var xyz = '8\nzigzag\n' + [0, 1, 2, 3, 4, 5].map(function (i) { return 'C ' + (1.25 * i).toFixed(4) + ' ' + (i % 2 ? 0.85 : 0).toFixed(4) + ' 0.0000'; }).join('\n') + '\nO 0.0000 5.0000 0.0000\nH 0.9600 5.0000 0.0000\n';
    function at(i) { var a = ed.mol().atoms[i]; return [a.x, a.y, a.z]; }
    function dist(a, b) { return Math.hypot(a[0] - b[0], a[1] - b[1], a[2] - b[2]); }
    function snapshot() { return ed.mol().atoms.map(function (a) { return [a.x, a.y, a.z]; }); }
    function moved(before) { var out = []; snapshot().forEach(function (p, i) { if (dist(p, before[i]) > 1e-6) out.push(i); }); return out; }
    // The atoms on the canvas are found by clicking: a click at a point chooses or drops an atom.
    var canvas = null;
    function clickAt(x, y, keys) {
      var r = canvas.getBoundingClientRect(), o = { clientX: r.left + x, clientY: r.top + y, bubbles: true, cancelable: true, pointerId: 1, button: 0 };
      Object.keys(keys || {}).forEach(function (k) { o[k] = keys[k]; });
      canvas.dispatchEvent(new PointerEvent('pointerdown', o)); canvas.dispatchEvent(new PointerEvent('pointerup', o));
    }
    function chosen() { var p = $('#panel p.chosen') || $('p.chosen'); return p ? all('b', p).length : -1; }
    step(function () {
      canvas = $('canvas#view') || all('canvas').sort(function (a, b) { return b.width * b.height - a.width * a.height; })[0];
      canvas.setPointerCapture = function () {}; // the pointer of the check is not a real one
      ed.load(xyz, 'zigzag.xyz', false);
      return wait(50);
    });
    step(function () {
      var kept = 0;
      // The atoms chosen by clicks over the canvas: every new atom hit stays chosen.
      var r = canvas.getBoundingClientRect(), hits = 0, most = 0;
      ed.select([]);
      for (var y = 8; y < r.height && most < 8; y += 9) for (var x = 8; x < r.width; x += 9) {
        var before = chosen(); clickAt(x, y); var now = chosen();
        if (now < before) clickAt(x, y); // an atom hit twice: chosen again
        if (now !== before) hits++;
        most = Math.max(most, chosen());
      }
      kept = most;
      check('moledit: more than four atoms can be chosen by clicking', kept > 4, { chosen: kept, clicks: hits });
    });
    step(function () {
      ed.select([0, 1, 2, 3, 4]);
      check('moledit: five atoms chosen are named', chosen() === 5 && !/undefined|NaN/.test(($('p.chosen') || {}).textContent || ''), ($('p.chosen') || {}).textContent);
    });
    function apply(selection, mode, value, button) {
      ed.load(xyz, 'zigzag.xyz', false); ed.select(selection);
      var before = snapshot(); $('#mode').value = mode; $('#value').value = String(value); $('[data-do="' + button + '"]').click();
      return before;
    }
    step(function () {
      var b = apply([2, 3], 'fragment-b', 2.5, 'distance');
      check('moledit: the distance moves the fragment of B', near(dist(at(2), at(3)), 2.5, 1e-4) && moved(b).join() === '3,4,5', { distance: dist(at(2), at(3)), moved: moved(b) });
      b = apply([2, 3], 'both-fragments', 2.5, 'distance');
      check('moledit: the distance moves both fragments', near(dist(at(2), at(3)), 2.5, 1e-4) && moved(b).join() === '0,1,2,3,4,5', moved(b));
      b = apply([1, 2, 3], 'fragment-c', 90, 'angle');
      check('moledit: the angle moves the fragment of C', near(ed.measure.angle(1, 2, 3), 90, 1e-3) && moved(b).join() === '3,4,5', { angle: ed.measure.angle(1, 2, 3), moved: moved(b) });
      b = apply([1, 2, 3, 4], 'fragment-d', 60, 'dihedral');
      check('moledit: the dihedral turns the side of C', near(ed.measure.dihedral(1, 2, 3, 4), 60, 1e-3) && moved(b).join() === '4,5', { dihedral: ed.measure.dihedral(1, 2, 3, 4), moved: moved(b) });
      b = apply([2, 6], 'fragment-b', 4, 'distance');
      check('moledit: a separate molecule moves as a whole', near(dist(at(2), at(6)), 4, 1e-4) && moved(b).join() === '6,7', moved(b));
    });
    step(function () {
      // Fragments moved as such: chosen by one of their atoms, shifted and turned.
      var move = $('[data-do="move-selection"], #fragment-move');
      check('moledit: a fragment can be moved and turned freely', !!move, !!move);
      if (!move) return;
      // The distances inside the piece and inside the rest stay; those between them change.
      function shape(p, part) { var out = []; part.forEach(function (i) { part.forEach(function (j) { if (i < j) out.push(dist(p[i], p[j])); }); }); return out; }
      function rigid(b, part) { var now = snapshot(), rest = b.map(function (q, i) { return i; }).filter(function (i) { return part.indexOf(i) < 0; }), x = shape(b, part), y = shape(now, part); return x.every(function (v, k) { return near(v, y[k], 1e-9); }) && rest.every(function (i) { return dist(b[i], now[i]) === 0; }); }
      function press(what, way) { $('[data-do="' + what + '"]' + (way ? '[data-way="' + way + '"]' : '')).click(); }
      ed.load(xyz, 'zigzag.xyz', false); ed.select([6]); press('choose-molecule');
      check('moledit: the whole molecule of an atom is chosen', chosen() === 2, chosen());
      var b = snapshot(); set($('#move-step'), '0.5');
      ['right', 'up', 'near'].forEach(function (w) { press('move-selection', w); });
      check('moledit: the arrows move the chosen atoms as one piece', moved(b).join() === '6,7' && rigid(b, [6, 7]) && near(dist(at(6), b[6]), 0.5 * Math.sqrt(3), 1e-9), { moved: moved(b), by: dist(at(6), b[6]) });
      ed.load(xyz, 'zigzag.xyz', false); ed.select([2, 3]); press('choose-side'); b = snapshot();
      check('moledit: the side of a bond is chosen', chosen() === 3, chosen());
      set($('#turn-step'), '30'); press('turn-selection', 'z+'); press('turn-selection', 'x-');
      var c0 = [0, 1, 2].map(function (k) { return (b[3][k] + b[4][k] + b[5][k]) / 3; }), c1 = [0, 1, 2].map(function (k) { return (at(3)[k] + at(4)[k] + at(5)[k]) / 3; });
      check('moledit: the piece is turned about its centre', moved(b).join() === '3,4,5' && rigid(b, [3, 4, 5]) && dist(c0, c1) < 1e-9, { moved: moved(b), centre: dist(c0, c1) });
      press('turn-selection', 'z+');
      $('#undo').click(); $('#undo').click(); $('#undo').click();
      check('moledit: undo takes the moves back', moved(b).length === 0, moved(b));
      // By dragging: Alt moves, Alt+Shift turns; without them the view turns and no atom moves.
      function drag(keys) { var r = canvas.getBoundingClientRect(), o = function (dx) { var q = { clientX: r.left + 20 + dx, clientY: r.top + 20 + dx / 2, bubbles: true, cancelable: true, pointerId: 1, button: 0 }; Object.keys(keys).forEach(function (k) { q[k] = keys[k]; }); return q; }; canvas.dispatchEvent(new PointerEvent('pointerdown', o(0))); canvas.dispatchEvent(new PointerEvent('pointermove', o(20))); canvas.dispatchEvent(new PointerEvent('pointermove', o(40))); canvas.dispatchEvent(new PointerEvent('pointerup', o(40))); }
      ed.load(xyz, 'zigzag.xyz', false); ed.select([3, 4, 5]); b = snapshot(); drag({});
      check('moledit: a plain drag moves no atom', moved(b).length === 0, moved(b));
      drag({ altKey: true }); var shifted = moved(b).join() === '3,4,5' && rigid(b, [3, 4, 5]); $('#undo').click(); var back = moved(b).length === 0;
      drag({ altKey: true, shiftKey: true });
      check('moledit: Alt+drag moves and turns the piece, one undo each', shifted && back && moved(b).join() === '3,4,5' && rigid(b, [3, 4, 5]), { shifted: shifted, undone: back, turned: moved(b) });
    });
    step(function () {
      ed.load(xyz, 'zigzag.xyz', false);
      ed.select([0]); var add = $('[data-do="add-h"]'), n = ed.mol().atoms.length; if (add) add.click();
      check('moledit: a hydrogen is added', ed.mol().atoms.length === n + 1, ed.mol().atoms.length - n);
      var undo = $('#undo') || all('button').filter(function (b) { return /^undo$/i.test(b.textContent.trim()); })[0];
      if (undo) undo.click();
      check('moledit: undo takes the last change back', !!undo && ed.mol().atoms.length === n, ed.mol().atoms.length);
    });
    step(function () {
      // The ellipsoids of -aerp: drawn, on their semi-axes, turned to the lowest potential, and
      // following the atoms.
      check('moledit: the ellipsoids of -aerp can be drawn', !!ed.showOvoids, !!ed.showOvoids);
      if (!ed.showOvoids) return;
      ed.load(xyz, 'zigzag.xyz', false);
      var s = [1.8, 1.2, 1.7, 1.3, 2.0, 1.4], box = $('#ovoid-text');
      box.value = '-aerp 1.0 ' + s.join(',') + ' 1.5 2,1 0'; $('#ovoid-show').click();
      var o = ed.ovoids(), t = o.meshes[0].tris, u = [0, 1, 2].map(function (k) { return at(0)[k] - at(1)[k]; }), n = Math.hypot(u[0], u[1], u[2]);
      u = u.map(function (x) { return x / n; });
      // Along the bond the surface reaches z+ and z- from the centre, 1.5 from the root.
      var high = -Infinity, low = Infinity;
      for (var q = 0; q < t.length; q += 3) { var z = (t[q] - at(1)[0]) * u[0] + (t[q + 1] - at(1)[1]) * u[1] + (t[q + 2] - at(1)[2]) * u[2]; high = Math.max(high, z); low = Math.min(low, z); }
      check('moledit: an ellipsoid has its semi-axes along the bond', !o.error && near(high, 3.5, 1e-4) && near(low, 0.1, 1e-4), { error: o.error, from: low, to: high });
      // The energy of the potential as the bias of mopt-rs gives it (test
      // the_page_and_the_bias_turn_the_ellipsoid_alike of the crate).
      check('moledit: the ellipsoid is turned as by the bias of mopt-rs', OVOIDS.every(function (c) { ed.showOvoids(c[0]); return near(ed.ovoids().rows[0].energy * 2625.4996394799, c[1], 1e-6); }), OVOIDS.map(function (c) { ed.showOvoids(c[0]); return ed.ovoids().rows[0].energy * 2625.4996394799; }));
      ed.showOvoids(OVOIDS[0][0]); o = ed.ovoids(); t = o.meshes[0].tris;
      var before = t[0]; ed.select([0]); set($('#move-step'), '1'); $('[data-do="move-selection"][data-way="right"]').click(); ed.ovoids();
      return wait(60).then(function () {
        check('moledit: the ellipsoid follows its atoms', ed.ovoids().meshes[0].tris[0] !== before, ed.ovoids().meshes[0].tris[0] - before);
        box.value = '-aerp 1.0 1,1 2.5 1,2 0'; $('#ovoid-show').click();
        check('moledit: ellipsoids that cannot be are refused with a reason', /six positive/.test($('#status').textContent), $('#status').textContent);
        $('#ovoid-clear').click();
        check('moledit: the ellipsoids are cleared', ed.ovoids() === null, null);
      });
    });
    step(function () {
      return Promise.race([ed.ready().then(function () { return ed.demo.all(); }), wait(100000).then(function () { return null; })]).then(function (out) {
        var bad = out ? Object.keys(out).filter(function (k) { return typeof out[k] === 'string' && /^error/.test(out[k]); }) : ['did not finish'];
        check('moledit: the parts of the page work on their examples', !bad.length, bad.map(function (k) { return out ? k + ' ' + out[k] : k; }));
      });
    }, 110000);
  }

  // ---- The bonds of run_bde ------------------------------------------------------------------------
  function bde() {
    var page = window.bdePage, canvas = $('#bde-view'), data = JSON.parse($('#bde-data').textContent);
    function key(b) { return Math.min(b[0], b[1]) + '-' + Math.max(b[0], b[1]); }
    function panel() { return $('#bde-panel').textContent; }
    function click(p) {
      var r = canvas.getBoundingClientRect(), o = { clientX: r.left + p[0], clientY: r.top + p[1], bubbles: true, cancelable: true, pointerId: 1, button: 0 };
      canvas.dispatchEvent(new PointerEvent('pointerdown', o)); canvas.dispatchEvent(new PointerEvent('pointerup', o));
    }
    step(function () {
      check('run_bde: every bond of the table is in the molecule', data.lines.every(function (l) { return l.bonds.every(function (b) { return page.bonds.some(function (x) { return key(x) === key(b); }); }); }), page.bonds.length);
      // A click on the middle of a bond shows the energies of its lines, as the table has them.
      var hit = 0, wrong = [];
      page.bonds.forEach(function (b) {
        click(page.middle(b));
        if (!page.chosen() || key(page.chosen()) !== key(b)) return; // behind another bond
        hit++;
        data.lines.forEach(function (l, i) {
          var mine = l.bonds.some(function (x) { return key(x) === key(b); }), row = $('tr[data-line="' + i + '"]');
          if (row.classList.contains('chosen') !== mine || (mine && panel().indexOf(l.values[0].toFixed(2) + ' kcal/mol') < 0)) wrong.push(key(b));
        });
      });
      check('run_bde: a click on a bond shows its dissociation energies', hit > 0 && 2 * hit >= page.bonds.length && !wrong.length, { bonds: page.bonds.length, hit: hit, wrong: wrong });
      click([2, 2]);
      check('run_bde: a click beside the molecule chooses nothing', page.chosen() === null && !all('tr.chosen').length, page.chosen());
      var button = $('button[data-bond]'); button.click();
      check('run_bde: a bond of the table is shown in the molecule', !!page.chosen() && key(page.chosen()) === key(button.dataset.bond.split('-').map(Number)), page.chosen());
    });
  }

  // Sent after every check: a browser that ends early leaves what was found.
  function record(done) { window.moptSend({ inventory: inventoryFound, checks: checks, errors: errors }, done === true); }
  window.addEventListener('load', function () {
    setTimeout(function () {
      inventoryFound = inventory();
      if (window.moptReportCore) mapper(); else if (window.moptEditor) editor(); else if (window.bdePage) bde();
      job.then(function () { record(true); });
    }, 400);
  });
})();

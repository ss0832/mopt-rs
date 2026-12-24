// The molecule of a run of run_bde: turned by dragging; a click on a bond shows its dissociation
// energies. The data stand in #bde-data: atoms [symbol, x, y, z, colour, radius] (Angstrom),
// bonds [i, j], and lines {bonds, cleavage, fragments, values} (kcal/mol).
(function () {
  'use strict';
  var data = JSON.parse(document.getElementById('bde-data').textContent);
  var canvas = document.getElementById('bde-view'), panel = document.getElementById('bde-panel');
  if (!canvas || !canvas.getContext) return;
  var ctx = canvas.getContext('2d'), atoms = data.atoms, chosen = null, hover = null, zoom = 1;
  var NAMES = ['De', 'D0', 'dH', 'dG'];
  // The theme as in the other reports: by the system, or chosen (the same stored choice).
  var root = document.documentElement, palette = {};
  function store(k, v) { try { localStorage.setItem(k, v); } catch (e) { /* no storage */ } }
  function stored(k) { try { return localStorage.getItem(k); } catch (e) { return null; } }
  function readPalette() {
    var s = getComputedStyle(root);
    function v(n, d) { return s.getPropertyValue(n).trim() || d; }
    palette = { ink: v('--viewer-ink', '#111111'), halo: v('--viewer-halo', 'rgba(255,255,255,.85)'), carbon: v('--viewer-carbon', '#505050'),
      dim: v('--viewer-dim', 'rgba(120,120,120,.55)'), accent: v('--accent', '#0a7cff') };
  }
  function setTheme(t) {
    if (t === 'light' || t === 'dark') root.dataset.theme = t; else { delete root.dataset.theme; t = 'auto'; }
    document.querySelectorAll('[data-theme-choice]').forEach(function (b) { b.setAttribute('aria-pressed', String(b.dataset.themeChoice === t)); });
    store('mopt-report-theme', t); readPalette(); draw();
  }
  function colorOf(a) { return a[0] === 'C' ? palette.carbon : a[4]; }
  // Columns: the axes of the picture (x to the right, y up, z to the reader).
  var rot = data.axes.slice();
  var c = [0, 1, 2].map(function (k) { return atoms.reduce(function (s, a) { return s + a[k + 1]; }, 0) / atoms.length; });
  var extent = atoms.reduce(function (m, a) { return Math.max(m, Math.hypot(a[1] - c[0], a[2] - c[1], a[3] - c[2])); }, 0) + 0.9;
  function key(b) { return Math.min(b[0], b[1]) + '-' + Math.max(b[0], b[1]); }
  function name(b) { return b.map(function (i) { return atoms[i][0] + (i + 1); }).join('-'); }
  function linesOf(b) { return data.lines.filter(function (l) { return l.bonds.some(function (x) { return key(x) === key(b); }); }); }
  function size() { return { w: canvas.clientWidth || 640, h: canvas.clientHeight || 420 }; }
  function scaleOf() { var s = size(); return zoom * 0.45 * Math.min(s.w, s.h) / extent; }
  function project() {
    var s = size(), scale = scaleOf();
    return atoms.map(function (a) {
      var d = [a[1] - c[0], a[2] - c[1], a[3] - c[2]];
      function along(k) { return rot[3 * k] * d[0] + rot[3 * k + 1] * d[1] + rot[3 * k + 2] * d[2]; }
      return { x: s.w / 2 + scale * along(0), y: s.h / 2 - scale * along(1), z: along(2), r: Math.max(4, scale * 0.32 * a[5]) };
    });
  }
  // The ends of a bond where the balls of its atoms end.
  function ends(p, b) {
    var i = p[b[0]], j = p[b[1]], d = Math.hypot(j.x - i.x, j.y - i.y) || 1, u = Math.min(0.8 * i.r / d, 0.45), v = Math.min(0.8 * j.r / d, 0.45);
    return [i.x + u * (j.x - i.x), i.y + u * (j.y - i.y), j.x - v * (j.x - i.x), j.y - v * (j.y - i.y)];
  }
  function draw() {
    var s = size(), dpr = window.devicePixelRatio || 1;
    canvas.width = Math.round(s.w * dpr); canvas.height = Math.round(s.h * dpr);
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0); ctx.clearRect(0, 0, s.w, s.h);
    var p = project(), items = [], same = {};
    if (chosen) linesOf(chosen).forEach(function (l) { l.bonds.forEach(function (b) { same[key(b)] = true; }); });
    data.bonds.forEach(function (b) { items.push({ z: (p[b[0]].z + p[b[1]].z) / 2 - 0.01, bond: b }); });
    atoms.forEach(function (a, i) { items.push({ z: p[i].z, atom: i }); });
    items.sort(function (a, b) { return a.z - b.z; });
    items.forEach(function (t) {
      if (t.bond) {
        var e = ends(p, t.bond), k = key(t.bond), on = chosen && key(chosen) === k, near = hover && key(hover) === k, has = linesOf(t.bond).length;
        var wide = Math.max(4, 0.16 * scaleOf()), mx = (e[0] + e[2]) / 2, my = (e[1] + e[3]) / 2;
        ctx.lineCap = 'round';
        // The chosen bond, those with the same energies and the one under the pointer are underlaid.
        if (on || same[k] || near) {
          ctx.globalAlpha = on ? 1 : 0.4; ctx.strokeStyle = palette.accent; ctx.lineWidth = wide + (on ? 9 : 7);
          ctx.beginPath(); ctx.moveTo(e[0], e[1]); ctx.lineTo(e[2], e[3]); ctx.stroke(); ctx.globalAlpha = 1;
        }
        // Each half in the colour of its atom; a bond without energies is faint.
        ctx.lineWidth = has ? wide : Math.max(2, 0.5 * wide);
        [[e[0], e[1], atoms[t.bond[0]]], [e[2], e[3], atoms[t.bond[1]]]].forEach(function (h) {
          ctx.strokeStyle = has ? colorOf(h[2]) : palette.dim;
          ctx.beginPath(); ctx.moveTo(h[0], h[1]); ctx.lineTo(mx, my); ctx.stroke();
        });
        return;
      }
      var a = atoms[t.atom], q = p[t.atom], g = ctx.createRadialGradient(q.x - q.r / 3, q.y - q.r / 3, q.r / 8, q.x, q.y, q.r);
      g.addColorStop(0, '#ffffff'); g.addColorStop(1, colorOf(a));
      ctx.beginPath(); ctx.arc(q.x, q.y, q.r, 0, 2 * Math.PI); ctx.fillStyle = g; ctx.fill(); ctx.lineWidth = 1; ctx.strokeStyle = 'rgba(0,0,0,0.35)'; ctx.stroke();
      ctx.font = '600 11px system-ui, sans-serif'; ctx.textAlign = 'center'; ctx.textBaseline = 'middle'; ctx.lineWidth = 3; ctx.strokeStyle = palette.halo;
      ctx.strokeText(a[0] + (t.atom + 1), q.x, q.y); ctx.fillStyle = palette.ink; ctx.fillText(a[0] + (t.atom + 1), q.x, q.y);
    });
  }
  // The bond at a point of the picture: the nearest within 10 pixels, the front one of several.
  function at(x, y) {
    var p = project(), best = null;
    data.bonds.forEach(function (b) {
      var e = ends(p, b), dx = e[2] - e[0], dy = e[3] - e[1], f = Math.max(0, Math.min(1, ((x - e[0]) * dx + (y - e[1]) * dy) / (dx * dx + dy * dy || 1)));
      var d = Math.hypot(x - e[0] - f * dx, y - e[1] - f * dy), z = p[b[0]].z + p[b[1]].z;
      if (d <= 10 && (!best || d < best.d - 3 || (d < best.d + 3 && z > best.z))) best = { d: d, z: z, bond: b };
    });
    return best && best.bond;
  }
  function el(tag, text, parent, cls) { var n = document.createElement(tag); n.textContent = text; if (cls) n.className = cls; parent.appendChild(n); return n; }
  function show(b) {
    chosen = b; panel.textContent = '';
    document.querySelectorAll('tr[data-line]').forEach(function (r) { r.classList.remove('chosen'); });
    if (!b) { el('p', 'Click a bond of the molecule, or a bond in the table.', panel); draw(); return; }
    var A = atoms[b[0]], B = atoms[b[1]], found = linesOf(b);
    el('h3', 'Bond ' + name(b), panel);
    el('p', 'Length ' + Math.hypot(A[1] - B[1], A[2] - B[2], A[3] - B[3]).toFixed(3) + ' Angstrom', panel);
    if (!found.length) el('p', 'No dissociation energy: the bond lies in a ring, was not asked for (-bonds), or could not be cut (see the notes).', panel, 'none');
    found.forEach(function (l) {
      var i = data.lines.indexOf(l), row = document.querySelector('tr[data-line="' + i + '"]'), t = document.createElement('table');
      if (row) row.classList.add('chosen');
      el('p', l.cleavage + ': ' + l.fragments.join(' + '), panel);
      NAMES.forEach(function (n, k) { var r = document.createElement('tr'); el('th', n, r); el('td', isFinite(l.values[k]) && l.values[k] !== null ? l.values[k].toFixed(2) + ' kcal/mol' : '-', r, 'num'); t.appendChild(r); });
      panel.appendChild(t);
      var others = l.bonds.filter(function (x) { return key(x) !== key(b); });
      if (others.length) el('p', 'The same for ' + others.map(name).join(', '), panel);
    });
    draw();
  }
  function turn(ax, ay) {
    var cx = Math.cos(ax), sx = Math.sin(ax), cy = Math.cos(ay), sy = Math.sin(ay), m = [cy, 0, sy, sx * sy, cx, -sx * cy, -cx * sy, sx, cx * cy], o = [];
    for (var i = 0; i < 3; i++) for (var j = 0; j < 3; j++) o[3 * i + j] = m[3 * i] * rot[j] + m[3 * i + 1] * rot[3 + j] + m[3 * i + 2] * rot[6 + j];
    rot = o;
  }
  var down = null;
  function place(e) { var r = canvas.getBoundingClientRect(); return [e.clientX - r.left, e.clientY - r.top]; }
  canvas.addEventListener('pointerdown', function (e) { down = { p: place(e), moved: false }; if (canvas.setPointerCapture) try { canvas.setPointerCapture(e.pointerId); } catch (x) { /* a made event */ } });
  canvas.addEventListener('pointermove', function (e) {
    var q = place(e);
    if (down) {
      var dx = q[0] - down.p[0], dy = q[1] - down.p[1];
      if (!down.moved && Math.hypot(dx, dy) < 4) return;
      down.moved = true; down.p = q; turn(dy * 0.01, dx * 0.01); draw(); return;
    }
    var b = at(q[0], q[1]); canvas.style.cursor = b ? 'pointer' : 'grab';
    if ((b && key(b)) !== (hover && key(hover))) { hover = b; draw(); }
  });
  canvas.addEventListener('pointerup', function (e) { if (down && !down.moved) { var q = place(e); show(at(q[0], q[1])); } down = null; });
  canvas.addEventListener('pointercancel', function () { down = null; });
  canvas.addEventListener('wheel', function (e) { e.preventDefault(); zoom = Math.max(0.3, Math.min(6, zoom * Math.exp(-e.deltaY * 0.001))); draw(); }, { passive: false });
  document.querySelectorAll('button[data-bond]').forEach(function (b) { b.addEventListener('click', function () { show(b.dataset.bond.split('-').map(Number)); canvas.scrollIntoView({ block: 'nearest' }); }); });
  window.addEventListener('resize', draw);
  document.querySelectorAll('[data-theme-choice]').forEach(function (b) { b.addEventListener('click', function () { setTheme(b.dataset.themeChoice); }); });
  if (window.matchMedia) {
    var mq = window.matchMedia('(prefers-color-scheme: dark)');
    if (mq.addEventListener) mq.addEventListener('change', function () { readPalette(); draw(); });
  }
  // Where a bond is drawn (for the tests of the page).
  window.bdePage = { middle: function (b) { var e = ends(project(), b); return [(e[0] + e[2]) / 2, (e[1] + e[3]) / 2]; }, chosen: function () { return chosen; }, bonds: data.bonds };
  readPalette(); show(null); setTheme(stored('mopt-report-theme') || 'auto');
})();

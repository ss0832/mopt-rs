// The check of a page of mopt-rs in a browser (tools/html/check_pages.py puts this script first
// in the <head> of a copy of the page). It records what a page must never do, then works every
// control of the page in turn:
//   - errors: uncaught exceptions, rejected promises, console.error;
//   - canvas: a drawing call with a coordinate or size that is not finite (NaN, Infinity);
//   - svg: an attribute of an SVG element that says NaN, Infinity or undefined;
//   - text: NaN, undefined or [object Object] in the visible text of the page.
// The result is written as JSON into a hidden element pre#mopt-page-check when the work is done.
//
// This file is part of mopt-rs.
// Copyright (C) 2023-2026 ss0832
// SPDX-License-Identifier: GPL-3.0-or-later
(function () {
  'use strict';
  var STEP = 'load', steps = 0, MAX_STEPS = +(window.MOPT_CHECK_MAX_STEPS || 900);
  // A part of the page (a CSS selector): only its controls are worked, for a page checked in parts.
  var SCOPE = window.MOPT_CHECK_SCOPE || null;
  // A headless browser on virtual time does not run animation frames: they become timers, so
  // that the page draws (and this check goes on) as it would on a screen.
  var frameId = 0, frameTimers = {};
  window.requestAnimationFrame = function (cb) {
    var id = ++frameId;
    frameTimers[id] = setTimeout(function () { delete frameTimers[id]; cb(performance.now()); }, 16);
    return id;
  };
  window.cancelAnimationFrame = function (id) { clearTimeout(frameTimers[id]); delete frameTimers[id]; };
  var errors = [], canvas = [], canvasSeen = {}, svgSeen = {}, svg = [], text = [], seenText = {}, calls = 0, drawn = {};
  function canvasName(ctx) {
    var c = ctx && ctx.canvas, w = c && c.closest ? c.closest('[data-canvas],[id],[class]') : null;
    if (!w) return 'canvas';
    return w.getAttribute('data-canvas') || w.id || String(w.className).split(' ')[0] || 'canvas';
  }
  var proto = window.CanvasRenderingContext2D && CanvasRenderingContext2D.prototype;
  if (proto) {
    ['moveTo', 'lineTo', 'arc', 'arcTo', 'rect', 'fillRect', 'strokeRect', 'clearRect', 'fillText',
      'strokeText', 'quadraticCurveTo', 'bezierCurveTo', 'ellipse', 'translate', 'scale',
      'drawImage', 'createLinearGradient', 'createRadialGradient', 'setTransform', 'roundRect']
      .forEach(function (name) {
        var f = proto[name];
        if (typeof f !== 'function') return;
        proto[name] = function () {
          calls++;
          var where = canvasName(this);
          drawn[where] = (drawn[where] || 0) + 1;
          for (var i = 0; i < arguments.length; i++) {
            var a = arguments[i];
            if (typeof a === 'number' && !isFinite(a)) {
              var args = Array.prototype.map.call(arguments, function (x) {
                return typeof x === 'number' ? (isFinite(x) ? 'n' : String(x)) : typeof x;
              }).join(', ');
              var key = name + '|' + where + '|' + args;
              if (canvasSeen[key]) canvasSeen[key].times++;
              else if (canvas.length < 300) { canvasSeen[key] = { step: STEP, call: name, canvas: where, args: args, times: 1 }; canvas.push(canvasSeen[key]); }
              break;
            }
          }
          return f.apply(this, arguments);
        };
      });
  }
  window.addEventListener('error', function (e) {
    errors.push({ step: STEP, message: String(e.message || e), at: (e.filename || '').split('/').pop() + ':' + e.lineno + ':' + e.colno });
  });
  window.addEventListener('unhandledrejection', function (e) {
    var r = e.reason;
    errors.push({ step: STEP, message: 'unhandled rejection: ' + (r && r.message ? r.message : String(r)) });
  });
  var consoleError = console.error;
  console.error = function () {
    errors.push({ step: STEP, message: 'console.error: ' + Array.prototype.map.call(arguments, String).join(' ').slice(0, 300) });
    return consoleError.apply(console, arguments);
  };
  // Nothing leaves the page: no downloads, no new windows, no clipboard, no full screen.
  window.open = function () { return null; };
  if (navigator.clipboard) navigator.clipboard.writeText = function () { return Promise.resolve(); };
  Element.prototype.requestFullscreen = function () { return Promise.resolve(); };
  HTMLAnchorElement.prototype.click = function () {};
  // Smooth scrolling does not end in a headless browser on virtual time: every scroll is
  // instant, and the page is told that motion is reduced.
  var scrollInto = Element.prototype.scrollIntoView;
  Element.prototype.scrollIntoView = function () { try { scrollInto.call(this, { block: 'start', behavior: 'instant' }); } catch (e) { /* not drawn */ } };
  ['scrollTo', 'scrollBy', 'scroll'].forEach(function (name) {
    var f = window[name];
    if (typeof f === 'function') window[name] = function () { try { f.call(window, 0, 0); } catch (e) { /* ignored */ } };
  });
  var media = window.matchMedia;
  if (media) window.matchMedia = function (q) {
    var m = media.call(window, q);
    if (!/prefers-reduced-motion/.test(q)) return m;
    return { matches: /reduce/.test(q), media: q, onchange: null, addListener: function () {}, removeListener: function () {}, addEventListener: function () {}, removeEventListener: function () {}, dispatchEvent: function () { return false; } };
  };
  document.addEventListener('click', function (e) {
    var a = e.target && e.target.closest ? e.target.closest('a') : null;
    if (a && (a.hasAttribute('download') || /^(blob:|data:)/.test(a.getAttribute('href') || ''))) e.preventDefault();
  }, true);
  if (window.URL && URL.createObjectURL) { var made = URL.createObjectURL; URL.createObjectURL = function (b) { made.call(URL, b); return '#mopt-check-blob'; }; }
  window.alert = function () {}; window.confirm = function () { return true; }; window.prompt = function () { return null; };

  var BAD_ATTR = /NaN|Infinity|undefined/;
  function checkSvg() {
    var els = document.querySelectorAll('svg, svg *');
    for (var i = 0; i < els.length && svg.length < 200; i++) {
      var at = els[i].attributes;
      for (var j = 0; j < at.length; j++) {
        if (/^(d|x|y|x1|x2|y1|y2|cx|cy|r|rx|ry|width|height|points|transform|viewBox|font-size|stroke-width|opacity|fill-opacity|offset)$/.test(at[j].name) && BAD_ATTR.test(at[j].value)) {
          var owner = els[i].closest('svg'), part = els[i].closest('section, [data-view], figure, details');
          var key = els[i].tagName + '|' + at[j].name + '|' + (owner ? owner.getAttribute('class') : '');
          if (svgSeen[key]) { svgSeen[key].times++; break; }
          svgSeen[key] = { step: STEP, element: els[i].tagName, attribute: at[j].name, value: at[j].value.slice(0, 120),
            svg: owner ? (owner.getAttribute('class') || owner.id || 'svg') : '', in: part ? (part.id || part.getAttribute('data-view') || part.tagName) : '',
            text: (els[i].textContent || (els[i].parentNode && els[i].parentNode.textContent) || '').trim().slice(0, 60), times: 1 };
          svg.push(svgSeen[key]);
          break;
        }
      }
    }
  }
  var BAD_TEXT = /(^|[^A-Za-z])(NaN|undefined|\[object Object\])([^A-Za-z]|$)/;
  function checkText() {
    var walker = document.createTreeWalker(document.body, NodeFilter.SHOW_TEXT, null);
    for (var n = walker.nextNode(); n && text.length < 100; n = walker.nextNode()) {
      var v = n.nodeValue;
      if (!v || !BAD_TEXT.test(v)) continue;
      var p = n.parentElement;
      if (!p || p.closest('script, style, pre#mopt-page-check, textarea, code, .no-check')) continue;
      if (!p.offsetParent && getComputedStyle(p).position !== 'fixed') continue;
      var key = v.trim().slice(0, 160);
      if (seenText[key]) continue;
      seenText[key] = 1;
      text.push({ step: STEP, text: key, in: p.tagName + (p.id ? '#' + p.id : '') + (p.className ? '.' + String(p.className).split(' ')[0] : '') });
    }
  }
  function label(el) {
    var t = (el.getAttribute('aria-label') || el.textContent || el.value || el.name || el.id || '').trim().replace(/\s+/g, ' ');
    return el.tagName.toLowerCase() + (el.id ? '#' + el.id : '') + ' "' + t.slice(0, 50) + '"';
  }
  // Buttons that save files (their structures are decoded in turn, which a headless browser on
  // virtual time does not finish) or leave the page are not worked.
  var SKIP = /download|save|export|copy|link to|full ?screen|print|clear (the )?(page|all)|reset all|\((xyz|csv|svg|png|json|molden|zip)\)|^\s*(png|svg|csv|xyz)\s*$/i;
  function visible(el) { return !!(el.offsetParent || el.getClientRects().length); }
  function controls() {
    var out = [];
    // The nodes of figures and the rows of tables choose a node: the first few of each figure
    // and table are clicked.
    var perHost = new Map();
    document.querySelectorAll('button, [role="button"], select, input[type="checkbox"], input[type="radio"], input[type="range"], input[type="number"], summary, [data-view-choice], svg [data-node], tr[data-node]').forEach(function (el) {
      if (el.disabled || el.closest('pre#mopt-page-check')) return;
      if (SCOPE && !el.closest(SCOPE)) return;
      if (el.hasAttribute('data-node')) {
        var host = el.closest('svg, table');
        var n = perHost.get(host) || 0;
        if (n >= 3) return;
        perHost.set(host, n + 1);
      }
      if (el.tagName === 'BUTTON' && SKIP.test(el.textContent || '')) return;
      if (el.hasAttribute('download')) return;
      out.push(el);
    });
    return out;
  }
  function frames(then) { requestAnimationFrame(function () { requestAnimationFrame(function () { setTimeout(then, 20); }); }); }
  var done = null, queue = [], round = 0;
  function work(el) {
    STEP = label(el);
    try {
      if (el.tagName === 'SELECT') {
        var opts = Array.prototype.slice.call(el.options), start = el.value;
        opts.forEach(function (o) {
          if (o.disabled) return;
          el.value = o.value; el.dispatchEvent(new Event('input', { bubbles: true })); el.dispatchEvent(new Event('change', { bubbles: true }));
        });
        el.value = start; el.dispatchEvent(new Event('change', { bubbles: true }));
      } else if (el.type === 'range' || el.type === 'number') {
        var lo = el.min !== '' ? +el.min : 0, hi = el.max !== '' ? +el.max : lo + 10, v0 = el.value;
        [lo, (lo + hi) / 2, hi].forEach(function (v) { el.value = String(v); el.dispatchEvent(new Event('input', { bubbles: true })); el.dispatchEvent(new Event('change', { bubbles: true })); });
        el.value = v0; el.dispatchEvent(new Event('input', { bubbles: true })); el.dispatchEvent(new Event('change', { bubbles: true }));
      } else if (typeof el.click === 'function') {
        el.click();
      } else {
        el.dispatchEvent(new MouseEvent('click', { bubbles: true, cancelable: true, view: window }));
      }
    } catch (e) {
      errors.push({ step: STEP, message: 'thrown by the action: ' + (e && e.message ? e.message : String(e)) });
    }
  }
  // The controls that an action shows (the buttons of a view just opened, a panel unfolded) are
  // worked right after it, while what showed them is still in front; then the rest go on.
  // A control that a page builds again after every action (chips, rows) counts as the same one
  // by its kind, text and place: each is worked at most twice.
  var queued = null, worked = {};
  function signature(el) {
    var host = el.closest('section, [data-view], [data-canvas], details, table, form');
    var data = Array.prototype.map.call(el.attributes, function (a) { return /^data-/.test(a.name) ? a.name + '=' + a.value : ''; }).join(' ');
    return label(el) + ' ' + data + ' @' + (host ? host.tagName + (host.id || host.getAttribute('data-view') || '') : '');
  }
  function enqueueVisible(front) {
    var fresh = controls().filter(function (el) { return !done.has(el) && !queued.has(el) && visible(el) && (worked[signature(el)] || 0) < 2; });
    fresh.forEach(function (el) { queued.add(el); });
    queue = front ? fresh.concat(queue) : queue.concat(fresh);
    return fresh.length;
  }
  function next() {
    if (steps >= MAX_STEPS) return finish();
    if (!queue.length) {
      // Controls that became visible some other way (a later round), until nothing is new.
      round++;
      if (round > 6 || !enqueueVisible(false)) return finish();
    }
    var el = queue.shift();
    if (done.has(el) || !el.isConnected || !visible(el)) return next();
    var sig = signature(el);
    if ((worked[sig] || 0) >= 2) { done.add(el); return next(); }
    worked[sig] = (worked[sig] || 0) + 1;
    done.add(el); steps++;
    document.documentElement.setAttribute('data-mopt-check', 'step ' + steps + ': ' + label(el));
    work(el);
    frames(function () {
      enqueueVisible(true);
      checkSvg();
      if (steps % 15 === 0) { checkText(); partial(); }
      next();
    });
  }
  // What has been found so far, for a browser that ends before the work is done (a large page:
  // the check of tools/html/check_pages.py reads it and says how far it got).
  function record() {
    return JSON.stringify({ steps: steps, calls: calls, canvases: drawn, errors: errors, canvas: canvas, svg: svg, text: text });
  }
  function partial() {
    var out = document.getElementById('mopt-page-check-partial');
    if (!out) { out = document.createElement('pre'); out.id = 'mopt-page-check-partial'; out.hidden = true; document.body.appendChild(out); }
    out.textContent = record();
  }
  function finish() {
    STEP = 'end';
    checkSvg(); checkText();
    // A page that can check its own numbers (the kinetics of the report of the mapper: the
    // script computes them again and compares them with those of mopt-rs) does so.
    var selfCheck = null;
    try {
      if (window.moptReport && typeof window.moptReport.checkKinetics === 'function') {
        selfCheck = window.moptReport.checkKinetics();
        if (selfCheck && selfCheck.ok === false && !selfCheck.note) errors.push({ step: 'checkKinetics', message: 'the numbers of the script differ from those of mopt-rs: ' + JSON.stringify(selfCheck).slice(0, 400) });
      }
    } catch (e) {
      errors.push({ step: 'checkKinetics', message: 'thrown: ' + (e && e.message ? e.message : String(e)) });
    }
    var out = document.createElement('pre');
    out.id = 'mopt-page-check'; out.hidden = true;
    out.textContent = JSON.stringify({ steps: steps, calls: calls, canvases: drawn, selfCheck: selfCheck && { ok: selfCheck.ok, ms: selfCheck.ms, note: selfCheck.note }, errors: errors, canvas: canvas, svg: svg, text: text });
    document.body.appendChild(out);
  }
  window.addEventListener('load', function () {
    document.documentElement.setAttribute('data-mopt-check', 'loaded');
    done = new WeakSet(); queued = new WeakSet();
    STEP = 'load';
    frames(function () { checkSvg(); checkText(); setTimeout(next, 200); });
  });
})();

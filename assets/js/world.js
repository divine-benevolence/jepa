/* A small trained JEPA world model, run in the page: encoder, predictor, and a planner that searches with it.
   Weights: assets/world.json, from lab/05_export_web.py. The world is a 32 x 32 picture of one dot. */
(function (root) {
  'use strict';
  var M = Math, W = root.World = {}, E, P, S = 32, MAX = .12, wait = null;
  function half(h) { var s = h & 32768 ? -1 : 1, e = h >> 10 & 31, f = h & 1023; return e ? s * M.pow(2, e - 15) * (1 + f / 1024) : s * M.pow(2, -14) * f / 1024; }
  function un(t) { var s = atob(t.b), o = new Float32Array(s.length / 2); for (var i = 0; i < o.length; i++) o[i] = half(s.charCodeAt(2 * i) | s.charCodeAt(2 * i + 1) << 8); return o; }
  W.load = function () { return wait || (wait = fetch((root.KIT || {}).base + '/assets/world.json').then(function (r) { if (!r.ok) throw r.status; return r.json(); }).then(function (d) { W.use(d); return W; })); };
  W.use = function (d) { E = d.enc.map(un); P = d.pred.map(un); W.ref = d.ref; };
  function conv(x, ci, n, w, b, co) { var m = n / 2, o = new Float32Array(co * m * m); for (var c = 0; c < co; c++) for (var i = 0; i < m; i++) for (var j = 0; j < m; j++) { var s = b[c]; for (var d = 0; d < ci; d++) for (var k = 0; k < 4; k++) { var y = 2 * i + k - 1; if (y < 0 || y >= n) continue; for (var l = 0; l < 4; l++) { var z = 2 * j + l - 1; if (z >= 0 && z < n) s += w[((c * ci + d) * 4 + k) * 4 + l] * x[(d * n + y) * n + z]; } } o[(c * m + i) * m + j] = s > 0 ? s : 0; } return o; }
  function lin(x, w, b) { var no = b.length, ni = x.length, o = new Float32Array(no); for (var i = 0; i < no; i++) { var s = b[i], r = i * ni; for (var j = 0; j < ni; j++) s += w[r + j] * x[j]; o[i] = s; } return o; }
  function erf(x) { var a = M.abs(x), t = 1 / (1 + .3275911 * a), y = 1 - ((((1.061405429 * t - 1.453152027) * t + 1.421413741) * t - .284496736) * t + .254829592) * t * M.exp(-a * a); return x < 0 ? -y : y; }
  function act(x, w, b) { var n = x.length, m = 0, v = 0, i; for (i = 0; i < n; i++) m += x[i]; m /= n; for (i = 0; i < n; i++) v += (x[i] - m) * (x[i] - m); var s = 1 / M.sqrt(v / n + 1e-5); for (i = 0; i < n; i++) { var y = (x[i] - m) * s * w[i] + b[i]; x[i] = y * .5 * (1 + erf(y * M.SQRT1_2)); } return x; }
  W.see = function (p) { var x = new Float32Array(S * S); for (var i = 0; i < S; i++) for (var j = 0; j < S; j++) { var a = (j + .5) / S - p[0], b = (i + .5) / S - p[1]; x[i * S + j] = M.exp(-(a * a + b * b) / .00605); } x = conv(x, 1, 32, E[0], E[1], 16); x = conv(x, 16, 16, E[2], E[3], 32); x = conv(x, 32, 8, E[4], E[5], 32); x = lin(x, E[6], E[7]); for (i = 0; i < x.length; i++) if (x[i] < 0) x[i] = 0; return lin(x, E[8], E[9]); };
  W.next = function (z, a) { var x = act(lin([z[0], z[1], z[2], a[0] / MAX, a[1] / MAX], P[0], P[1]), P[2], P[3]); x = act(lin(x, P[4], P[5]), P[6], P[7]); x = lin(x, P[8], P[9]); return [z[0] + x[0], z[1] + x[1], z[2] + x[2]]; };
  function d2(a, b) { return (a[0] - b[0]) * (a[0] - b[0]) + (a[1] - b[1]) * (a[1] - b[1]) + (a[2] - b[2]) * (a[2] - b[2]); }
  function gauss() { return M.sqrt(-2 * M.log(1 - M.random())) * M.cos(2 * M.PI * M.random()); }
  function clip(v) { return M.max(-MAX, M.min(MAX, v)); }
  /* Cross-Entropy Method: guess plans, keep the best tenth, guess again near them */
  W.plan = function (pos, zg, H, N) {
    var z0 = W.see(pos), K = M.max(4, N / 10 | 0), mu = [], sd = [], all, fan = [], h; for (h = 0; h < H; h++) { mu.push([0, 0]); sd.push([MAX, MAX]); }
    for (var it = 0; it < 4; it++) {
      all = []; for (var n = 0; n < N; n++) { var z = z0, c = 0, d = 0, a = [], zs = []; for (h = 0; h < H; h++) { var u = [clip(mu[h][0] + sd[h][0] * gauss()), clip(mu[h][1] + sd[h][1] * gauss())]; a.push(u); z = W.next(z, u); zs.push(z); d = d2(z, zg); c += .1 * d; } all.push({ a: a, zs: zs, c: c + d }); }
      all.sort(function (x, y) { return x.c - y.c; }); var el = all.slice(0, K); if (!it) fan = all.filter(function (_, i) { return i % M.ceil(N / 16) === 0; }).map(function (e) { return e.zs; });
      for (h = 0; h < H; h++) [0, 1].forEach(function (k) { var m = 0, v = 0; el.forEach(function (e) { m += e.a[h][k] / K; }); el.forEach(function (e) { v += (e.a[h][k] - m) * (e.a[h][k] - m) / K; }); mu[h][k] = m; sd[h][k] = M.sqrt(v) + .001; });
    }
    var best = [], q = z0; mu.forEach(function (u) { q = W.next(q, u); best.push(q); }); return { act: mu[0], fan: fan, best: best, n: 4 * N };
  };
  var C = { bg: '#0E0D0A', ink: '#F7F1E6', fox: '#FF8A4A', sky: '#5FB0FF', star: '#F2C14E' }, G = 26, grid;
  function place(z) { var b = 1e9, q; for (var i = 0; i < grid.length; i++) { var d = d2(grid[i].z, z); if (d < b) { b = d; q = grid[i].p; } } return q; }

  /* The planner as a widget: two pictures side by side. o = { hor, sam, say(text) } */
  W.trip = function (host, o) {
    var h = root.V.h, me = { stop: function () { dead = true; clearTimeout(tm); } }, dead = false, tm, run = !root.V.still, pos = [.16, .8], goal = [.82, .2], trail = [], cur = null, steps = 0, count = 0, zg, grab = null;
    var a = h('canvas', { class: 'tc', role: 'img', 'aria-label': 'The world: a dot, a star to reach, and the futures the model imagines' }), b = h('canvas', { class: 'tc', role: 'img', 'aria-label': 'The same world as the model feels it: brighter places seem closer to the goal' });
    var play = h('button', { type: 'button', class: 'go', on: { click: function () { run = !run; label(); tick(); } } }), fresh = h('button', { type: 'button', class: 'go', on: { click: function () { trip(); run = true; label(); tick(); } } }, 'New trip'), out = h('p', { class: 'to', 'aria-live': 'polite' }, 'Loading the model…');
    host.appendChild(h('div', { class: 'trip' }, [h('figure', {}, [a, h('figcaption', {}, 'The world, with the futures it imagines. Drag the dot or the star.')]), h('figure', {}, [b, h('figcaption', {}, 'Its inner map. Brighter feels closer to the star.')])])); host.appendChild(h('div', { class: 'tb2' }, [play, fresh, out]));
    function label() { play.textContent = run ? 'Pause' : 'Play'; } label();
    function dist() { return M.hypot(pos[0] - goal[0], pos[1] - goal[1]); }
    function reset() { trail = []; cur = null; steps = 0; zg = W.see(goal); }
    function trip() { var r = function () { return .1 + .8 * M.random(); }; do { pos = [r(), r()]; goal = [r(), r()]; } while (dist() < .45); reset(); }
    function fit(c) { var w = c.clientWidth, r = root.devicePixelRatio || 1; if (!w) return null; if (c.width !== M.round(w * r)) c.width = c.height = M.round(w * r); var x = c.getContext('2d'); x.setTransform(r, 0, 0, r, 0, 0); x.fillStyle = C.bg; x.fillRect(0, 0, w, w); x.lineJoin = x.lineCap = 'round'; return [x, w]; }
    function line(x, w, ps, col, lw, al) { x.globalAlpha = al || 1; x.strokeStyle = col; x.lineWidth = lw; x.beginPath(); ps.forEach(function (p, i) { x[i ? 'lineTo' : 'moveTo'](p[0] * w, p[1] * w); }); x.stroke(); x.globalAlpha = 1; }
    function marks(x, w) { line(x, w, trail.concat([pos]), C.ink, 2, .85); x.fillStyle = C.star; x.beginPath(); for (var i = 0; i < 10; i++) { var r = (i % 2 ? .019 : .044) * w, t = -M.PI / 2 + i * M.PI / 5; x.lineTo(goal[0] * w + r * M.cos(t), goal[1] * w + r * M.sin(t)); } x.fill(); x.fillStyle = C.ink; x.beginPath(); x.arc(pos[0] * w, pos[1] * w, .026 * w, 0, 7); x.fill(); }
    function paint() {
      var q = fit(a), from = trail[trail.length - 1] || pos; if (!q || !grid) return; if (cur) { cur.fan.forEach(function (f) { line(q[0], q[1], [from].concat(f.map(place)), C.sky, 1, .45); }); line(q[0], q[1], [from].concat(cur.best.map(place)), C.fox, 4); } marks(q[0], q[1]);
      q = fit(b); var ds = grid.map(function (g) { return M.sqrt(d2(g.z, zg)); }), mx = M.max.apply(null, ds), c = q[1] / G; ds.forEach(function (d, i) { var v = M.pow(1 - d / mx, 1.5), X = M.round(i % G * c), Y = M.round((i / G | 0) * c); q[0].fillStyle = 'rgb(' + (14 + 241 * M.min(1, v * 1.5) | 0) + ',' + (13 + 190 * v * v | 0) + ',' + (30 + 70 * M.sin(v * 3) | 0) + ')'; q[0].fillRect(X, Y, M.ceil(c) + 1, M.ceil(c) + 1); }); marks(q[0], q[1]);
      out.innerHTML = (dist() < .06 ? '<b>Arrived after ' + steps + ' steps.</b>' : steps >= 30 ? '<b>Lost.</b> Its map is bent there.' : 'Step ' + steps + '.') + ' ' + count.toLocaleString('en-US') + ' futures imagined.';
    }
    function tick() { clearTimeout(tm); if (dead || !grid) return; if (!host.isConnected) return; if (run && dist() >= .06 && steps < 30) { cur = W.plan(pos, zg, o.hor, o.sam); count += cur.n; trail.push(pos); pos = pos.map(function (v, i) { return M.max(.05, M.min(.95, v + cur.act[i])); }); steps++; paint(); tm = setTimeout(tick, 340); } else { paint(); if (run) tm = setTimeout(function () { trip(); tick(); }, 2600); } }
    function at(e) { var r = a.getBoundingClientRect(); return [(e.clientX - r.left) / r.width, (e.clientY - r.top) / r.height].map(function (v) { return M.max(.06, M.min(.94, v)); }); }
    a.addEventListener('pointerdown', function (e) { if (!grid) return; var p = at(e), n = function (q) { return M.hypot(q[0] - p[0], q[1] - p[1]); }; grab = n(goal) < n(pos) ? 'g' : 'p'; a.setPointerCapture(e.pointerId); clearTimeout(tm); move(e); });
    function move(e) { if (!grab) return; if (grab === 'g') goal = at(e); else pos = at(e); reset(); paint(); }
    a.addEventListener('pointermove', move); ['pointerup', 'pointercancel'].forEach(function (n) { a.addEventListener(n, function () { if (grab) { grab = null; run = true; label(); tick(); } }); });
    if (root.ResizeObserver) new ResizeObserver(function () { if (!dead) paint(); }).observe(a);
    W.load().then(function () { if (!grid) { grid = []; for (var i = 0; i < G; i++) for (var j = 0; j < G; j++) { var p = [.03 + .94 * j / (G - 1), .03 + .94 * i / (G - 1)]; grid.push({ p: p, z: W.see(p) }); } } reset(); tick(); }).catch(function () { out.textContent = 'The model could not be loaded.'; });
    return me;
  };
  if (typeof document !== 'undefined') addEventListener('DOMContentLoaded', function () { var t = document.getElementById('trip'); if (t) W.trip(t, { hor: 5, sam: 96 }); });
})(typeof window !== 'undefined' ? window : globalThis);

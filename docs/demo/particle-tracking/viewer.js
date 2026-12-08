// SPDX-License-Identifier: MIT OR Apache-2.0
// Viewer of the particle tracking demo. The links were computed by deblais
// (and by the greedy rule) for every largest displacement: nothing is solved
// here, the viewer only draws them and compares them with the truth.
import {bytesOf, decode} from './tracks.js';

const $ = (id) => document.getElementById(id);
const canvas = $('field'), ctx = canvas.getContext('2d');
const TAU = 2 * Math.PI, PAD = 18, SPEED = 4;  // margin in pixels, frames per second
const INK = {old: [58, 70, 104], recent: [214, 224, 244], dot: '#f2f0f7', wrong: '#ee4f7c', missed: '#d18f24', edge: '#ffffff26', mark: '#aeb6c6'};
const SERIES = ['var(--transport)', 'var(--closest)'];
const number = (v) => v.toLocaleString('en-US').replace(/,/g, ' ');

let meta, data, frames = 0, last = 0, dirty = true, playing = false;
const state = {rule: 0, reach: 0, t: 0, tracks: true, errors: true, alone: false};
const view = {x: .5, y: .5, zoom: 1};
const plot = {};

// ---------------------------------------------------------------- the field

const age = (u) => `rgb(${INK.old.map((c, i) => Math.round(c + u * (INK.recent[i] - c))).join()})`;

function trace(c, a, b, pairs, u, ox, oy, s) {
  for (let q = 0; q < pairs.length; q += 2) {
    const i = 2 * pairs[q], j = 2 * pairs[q + 1], x = a[i], y = a[i + 1];
    c.moveTo(ox + x * s, oy - y * s);
    c.lineTo(ox + (x + u * (b[j] - x)) * s, oy - (y + u * (b[j + 1] - y)) * s);
  }
}

// The links of the finished pairs of frames are kept in one layer per kind,
// drawn once: only the pair in progress is traced at every image.
const kept = {key: '', from: 0, upto: 0};
for (const kind of ['tracks', 'missed', 'wrong']) kept[kind] = document.createElement('canvas').getContext('2d');

function draw() {
  const dpr = Math.min(devicePixelRatio || 1, 2), w = canvas.clientWidth, h = canvas.clientHeight;
  if (canvas.width !== Math.round(w * dpr) || canvas.height !== Math.round(h * dpr)) {
    canvas.width = Math.round(w * dpr);
    canvas.height = Math.round(h * dpr);
  }
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.clearRect(0, 0, w, h);
  if (!data || !w || !h) return;
  const s = scale(), ox = w / 2 - view.x * s, oy = h / 2 + view.y * s;
  ctx.lineWidth = 1;
  ctx.strokeStyle = INK.edge;
  ctx.strokeRect(ox, oy - s, s, s);

  // The pair of frames in progress and how far it is.
  const k = Math.min(frames - 2, Math.floor(state.t)), f = state.t - k;
  const set = data.links(state.rule, state.reach), first = state.tracks ? 0 : k;
  const width = Math.min(2, .9 + .1 * view.zoom);
  const kinds = state.errors ? ['tracks', 'missed', 'wrong'] : ['tracks'];
  // The links of one kind of a pair of frames, up to the fraction u of their length.
  const stroke = (c, kind, p, u) => {
    const a = data.positions[p], b = data.positions[p + 1];
    c.lineCap = 'round';
    c.lineWidth = kind === 'tracks' ? width : width + .6;
    c.strokeStyle = kind === 'tracks' ? age(frames > 2 ? p / (frames - 2) : 1) : INK[kind];
    c.setLineDash(kind === 'missed' ? [4, 3] : []);
    c.beginPath();
    trace(c, a, b, kind === 'tracks' ? set[p].right : set[p][kind], u, ox, oy, s);
    if (kind === 'tracks' && !state.errors) trace(c, a, b, set[p].wrong, u, ox, oy, s);
    c.stroke();
  };
  const key = [canvas.width, canvas.height, view.x, view.y, view.zoom, state.rule, state.reach, state.errors].join();
  if (key !== kept.key || first !== kept.from || k < kept.upto) {
    for (const kind of ['tracks', 'missed', 'wrong']) {
      const c = kept[kind];
      if (c.canvas.width !== canvas.width || c.canvas.height !== canvas.height) {
        c.canvas.width = canvas.width;
        c.canvas.height = canvas.height;
      }
      c.setTransform(dpr, 0, 0, dpr, 0, 0);
      c.clearRect(0, 0, w, h);
    }
    Object.assign(kept, {key, from: first, upto: first});
  }
  for (; kept.upto < k; kept.upto++) for (const kind of kinds) stroke(kept[kind], kind, kept.upto, 1);
  for (const kind of kinds) {
    if (kept.upto > kept.from) {
      ctx.setTransform(1, 0, 0, 1, 0, 0);
      ctx.drawImage(kept[kind].canvas, 0, 0);
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    }
    if (f > 0) stroke(ctx, kind, k, f);
  }
  ctx.setLineDash([]);

  // The detections: a linked one slides to its target, one left alone fades.
  const a = data.positions[k], b = data.positions[k + 1], {to, fresh} = set[k];
  const radius = Math.min(4, 1.2 + .35 * Math.sqrt(view.zoom));
  const dots = (alpha, each) => {
    if (alpha <= 0) return;
    ctx.globalAlpha = alpha;
    ctx.beginPath();
    each((x, y) => { const px = ox + x * s, py = oy - y * s; ctx.moveTo(px + radius, py); ctx.arc(px, py, radius, 0, TAU); });
    ctx.fill();
  };
  ctx.fillStyle = INK.dot;
  dots(1, (dot) => { for (let i = 0; i < to.length; i++) { const j = to[i]; if (j >= 0) dot(a[2 * i] + f * (b[2 * j] - a[2 * i]), a[2 * i + 1] + f * (b[2 * j + 1] - a[2 * i + 1])); } });
  dots(1 - f, (dot) => { for (let i = 0; i < to.length; i++) if (to[i] < 0) dot(a[2 * i], a[2 * i + 1]); });
  dots(f, (dot) => { for (let j = 0; j < fresh.length; j++) if (fresh[j]) dot(b[2 * j], b[2 * j + 1]); });
  ctx.globalAlpha = 1;

  if (state.alone) {
    const r = radius + 2.5;
    ctx.lineWidth = 1.4;
    ctx.strokeStyle = INK.mark;
    ctx.beginPath();
    for (let i = 0; i < to.length; i++) {
      if (to[i] >= 0) continue;
      const px = ox + a[2 * i] * s, py = oy - a[2 * i + 1] * s;
      ctx.moveTo(px - r, py - r); ctx.lineTo(px + r, py + r);
      ctx.moveTo(px + r, py - r); ctx.lineTo(px - r, py + r);
    }
    ctx.stroke();
    ctx.strokeStyle = INK.dot;
    ctx.beginPath();
    for (let j = 0; j < fresh.length; j++) {
      if (!fresh[j]) continue;
      const px = ox + b[2 * j] * s, py = oy - b[2 * j + 1] * s;
      ctx.moveTo(px + r + 1, py); ctx.arc(px, py, r + 1, 0, TAU);
    }
    ctx.stroke();
  }
}

// ------------------------------------------------------- the view of the field

const scale = () => Math.max(1, Math.min(canvas.clientWidth, canvas.clientHeight) - 2 * PAD) * view.zoom;

function zoomAt(px, py, factor) {
  const w = canvas.clientWidth, h = canvas.clientHeight, before = scale();
  const x = view.x + (px - w / 2) / before, y = view.y - (py - h / 2) / before;
  view.zoom = Math.max(1, Math.min(60, view.zoom * factor));
  const after = scale();
  view.x = x - (px - w / 2) / after;
  view.y = y + (py - h / 2) / after;
  moved();
}

function moved() {
  view.x = Math.max(0, Math.min(1, view.x));
  view.y = Math.max(0, Math.min(1, view.y));
  if (view.zoom === 1) view.x = view.y = .5;
  $('reset').hidden = view.zoom === 1;
  dirty = true;
}

const pointers = new Map();
let pinch = 0;
canvas.addEventListener('pointerdown', (e) => { canvas.setPointerCapture(e.pointerId); pointers.set(e.pointerId, [e.offsetX, e.offsetY]); });
canvas.addEventListener('pointermove', (e) => {
  const before = pointers.get(e.pointerId);
  if (!before) return;
  pointers.set(e.pointerId, [e.offsetX, e.offsetY]);
  if (pointers.size === 1) {
    view.x -= (e.offsetX - before[0]) / scale();
    view.y += (e.offsetY - before[1]) / scale();
    moved();
  } else if (pointers.size === 2) {
    const [p, q] = [...pointers.values()], apart = Math.hypot(p[0] - q[0], p[1] - q[1]);
    if (pinch) zoomAt((p[0] + q[0]) / 2, (p[1] + q[1]) / 2, apart / pinch);
    pinch = apart;
  }
});
const release = (e) => { pointers.delete(e.pointerId); pinch = 0; };
canvas.addEventListener('pointerup', release);
canvas.addEventListener('pointercancel', release);
canvas.addEventListener('wheel', (e) => { e.preventDefault(); zoomAt(e.offsetX, e.offsetY, Math.exp(-(e.deltaMode === 1 ? e.deltaY * 16 : e.deltaY) * .0015)); }, {passive: false});
canvas.addEventListener('dblclick', (e) => { if (view.zoom === 1) zoomAt(e.offsetX, e.offsetY, 4); else resetView(); });
function resetView() { view.zoom = 1; moved(); }
$('reset').addEventListener('click', resetView);

// --------------------------------------------- the chart of the errors

const total = (rule, reach) => meta.errors[rule][reach][1] + meta.errors[rule][reach][2];

function buildChart() {
  const box = $('chart'), W = box.clientWidth, H = box.clientHeight;
  if (!meta || !W) return;
  const L = 30, R = 6, T = 6, B = 16, n = meta.reaches.length;  // the slider below shares L and R
  let low = Infinity, high = 0;
  for (let rule = 0; rule < 2; rule++) for (let r = 0; r < n; r++) { low = Math.min(low, total(rule, r)); high = Math.max(high, total(rule, r)); }
  low *= .85;
  high *= 1.12;
  const x = (r) => L + r / (n - 1) * (W - L - R), y = (v) => T + Math.log(high / v) / Math.log(high / low) * (H - T - B);
  Object.assign(plot, {x, y, W, L, R, T, bottom: H - B, n});
  let svg = `<svg width="${W}" height="${H}" viewBox="0 0 ${W} ${H}" aria-hidden="true">`;
  for (let power = 1; power <= high; power *= 10) for (const digit of [1, 2, 5]) {
    const v = digit * power;
    if (v < low || v > high) continue;
    svg += `<path d="M${L} ${y(v).toFixed(1)}H${W - R}" stroke="#ffffff14"/><text x="${L - 6}" y="${(y(v) + 3).toFixed(1)}" text-anchor="end">${v >= 1000 ? v / 1000 + 'k' : v}</text>`;
  }
  for (const [r, anchor] of [[0, 'start'], [(n - 1) / 2, 'middle'], [n - 1, 'end']]) svg += `<text x="${x(r).toFixed(1)}" y="${H - 3}" text-anchor="${anchor}">${meta.reaches[r]}</text>`;
  svg += '<path id="probe" stroke="#ffffff30"/><path id="cursor" stroke="#ffffff70"/>';
  for (const rule of [1, 0]) {
    const points = meta.reaches.map((_, r) => `${x(r).toFixed(1)} ${y(total(rule, r)).toFixed(1)}`).join('L');
    svg += `<path d="M${points}" fill="none" stroke="${SERIES[rule]}" stroke-width="2" stroke-linejoin="round" stroke-linecap="round"/>`;
  }
  for (const rule of [1, 0]) svg += `<circle id="mark${rule}" r="4.5" fill="${SERIES[rule]}" stroke="#070912" stroke-width="2"/>`;
  box.innerHTML = svg + '</svg>';
  moveChart();
}

function moveChart(probe = -1) {
  if (!plot.x) return;
  const at = plot.x(state.reach).toFixed(1);
  $('cursor').setAttribute('d', `M${at} ${plot.T}V${plot.bottom}`);
  for (const rule of [0, 1]) { $(`mark${rule}`).setAttribute('cx', at); $(`mark${rule}`).setAttribute('cy', plot.y(total(rule, state.reach)).toFixed(1)); }
  $('probe').setAttribute('d', probe < 0 || probe === state.reach ? '' : `M${plot.x(probe).toFixed(1)} ${plot.T}V${plot.bottom}`);
  const r = probe < 0 ? state.reach : probe;
  $('readout').innerHTML = `${probe < 0 ? '' : meta.reaches[r].toFixed(4) + '&ensp;'}<i class="chip transport"></i> ${number(total(0, r))}&ensp;<i class="chip closest"></i> ${number(total(1, r))}`;
}

{
  const box = $('chart');
  const nearest = (e) => Math.max(0, Math.min(plot.n - 1, Math.round((e.clientX - box.getBoundingClientRect().left - plot.L) / (plot.W - plot.L - plot.R) * (plot.n - 1))));
  let held = false;
  box.addEventListener('pointerdown', (e) => { if (!plot.x) return; e.preventDefault(); held = true; box.setPointerCapture(e.pointerId); setReach(nearest(e)); });
  box.addEventListener('pointermove', (e) => { if (!plot.x) return; if (held) setReach(nearest(e)); else moveChart(nearest(e)); });
  box.addEventListener('pointerup', () => { held = false; });
  box.addEventListener('pointercancel', () => { held = false; });
  box.addEventListener('pointerleave', () => { if (!held) moveChart(); });
}

// ------------------------------------------------------------ the controls

function setRule(rule) {
  state.rule = rule;
  for (const other of [0, 1]) {
    $(`rule${other}`).classList.toggle('on', other === rule);
    $(`rule${other}`).setAttribute('aria-pressed', other === rule);
    for (const row of ['made', 'wrong', 'missed']) $(`${row}${other}`).classList.toggle('on', other === rule);
  }
  dirty = true;
}

function setReach(reach) {
  state.reach = reach;
  $('reach').value = reach;
  const value = meta.reaches[reach];
  $('reach-value').textContent = value.toFixed(4);
  $('reach-note').textContent = `${(value / meta.fastest).toFixed(2)} × THE LONGEST TRUE DISPLACEMENT`;
  for (const rule of [0, 1]) ['made', 'wrong', 'missed'].forEach((row, c) => { $(`${row}${rule}`).textContent = number(meta.errors[rule][reach][c]); });
  moveChart();
  dirty = true;
}

function setTime(t) {
  state.t = Math.max(0, Math.min(frames - 1, t));
  const slider = $('time');
  slider.value = Math.round(state.t * 100);
  slider.style.setProperty('--progress', `${state.t / (frames - 1) * 100}%`);
  $('frame').textContent = `FRAME ${String(Math.round(state.t) + 1).padStart(2, '0')} / ${frames}`;
  dirty = true;
}

function setPlaying(on) {
  if (on && state.t >= frames - 1) setTime(0);
  playing = on;
  last = 0;
  $('play-icon').textContent = on ? '❚❚' : '▶';
  $('play-label').textContent = on ? 'Pause' : 'Play';
}

for (const rule of [0, 1]) $(`rule${rule}`).addEventListener('click', () => setRule(rule));
$('reach').addEventListener('input', (e) => setReach(+e.target.value));
$('time').addEventListener('input', (e) => { setPlaying(false); setTime(e.target.value / 100); });
$('play').addEventListener('click', () => setPlaying(!playing));
for (const name of ['tracks', 'errors', 'alone']) {
  $(name).addEventListener('click', () => {
    state[name] = !state[name];
    $(name).classList.toggle('on', state[name]);
    $(name).setAttribute('aria-pressed', state[name]);
    for (const item of document.querySelectorAll(`.legend [data-for=${name}]`)) item.hidden = !state[name];
    dirty = true;
  });
}
for (const item of document.querySelectorAll('.legend [data-for=alone]')) item.hidden = true;

$('about').addEventListener('click', () => $('details').showModal());
$('close').addEventListener('click', () => $('details').close());
$('details').addEventListener('click', (e) => { if (e.target === $('details')) $('details').close(); });
addEventListener('keydown', (e) => {
  if (!data || $('details').open || /^(INPUT|BUTTON|A)$/.test(e.target.tagName)) return;
  if (e.key === ' ') { e.preventDefault(); setPlaying(!playing); }
  if (e.key === 'ArrowLeft' || e.key === 'ArrowRight') { e.preventDefault(); setPlaying(false); setTime(Math.round(state.t) + (e.key === 'ArrowLeft' ? -1 : 1)); }
});
new ResizeObserver(() => { dirty = true; }).observe(canvas);
new ResizeObserver(buildChart).observe($('chart'));
document.addEventListener('visibilitychange', () => { last = 0; });

// ---------------------------------------------------------------- the loop

function step(now) {
  const dt = last ? Math.min(.1, (now - last) / 1000) : 0;
  last = now;
  if (playing) {
    setTime(state.t + dt * SPEED);
    if (state.t >= frames - 1) setPlaying(false);
  }
  if (dirty) { dirty = false; draw(); }
  requestAnimationFrame(step);
}

function fail(message) {
  $('loading').hidden = false;
  $('loading').classList.add('error');
  $('loadtext').textContent = message;
  console.error(message);
}

async function load() {
  const r = await fetch('tracks.json');
  if (!r.ok) throw new Error(`Cannot load tracks.json (${r.status})`);
  meta = await r.json();
  data = decode(meta, await bytesOf('tracks.bin.gz'));
  frames = data.frames;
  $('time').max = (frames - 1) * 100;
  $('reach').max = meta.reaches.length - 1;
  $('possible').textContent = number(meta.possible);
  $('pairs').textContent = frames - 1;
  $('solve').textContent = `${frames} FRAMES · ${frames - 1} EXACT SOLVES IN ${meta.seconds} S`;
  $('solve-note').textContent = `Here the ${frames - 1} pairs of frames take ${meta.seconds} s in all at the largest displacement of the start, about ${number(Math.round(meta.counts.reduce((x, y) => x + y) / frames / 10) * 10)} detections per frame.`;
  buildChart();
  setRule(0);
  setReach(meta.reach);
  setTime(frames - 1);
  for (const id of ['time', 'reach', 'play']) $(id).disabled = false;
  $('loading').hidden = true;
}

load().catch((error) => fail(error.message));
requestAnimationFrame(step);

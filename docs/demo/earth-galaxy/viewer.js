// SPDX-License-Identifier: MIT OR Apache-2.0
import {createRenderer} from './renderer.js';

const $ = (id) => document.getElementById(id);
const params = new URLSearchParams(location.search);
const reduced = matchMedia('(prefers-reduced-motion: reduce)').matches;
const still = params.has('still');

// ---- 4x4 matrices, column major -------------------------------------------
function perspective(fovy, aspect, near, far, shiftX, shiftY) {
  const f = 1 / Math.tan(fovy / 2), nf = 1 / (near - far);
  return [f / aspect, 0, 0, 0, 0, f, 0, 0, -shiftX, -shiftY, (far + near) * nf, -1, 0, 0, 2 * far * near * nf, 0];
}
function lookAt(eye, up) {
  const len = (v) => Math.hypot(...v), norm = (v) => v.map((x) => x / len(v));
  const cross = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
  const dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
  const z = norm(eye), x = norm(cross(up, z)), y = cross(z, x);
  return [x[0], y[0], z[0], 0, x[1], y[1], z[1], 0, x[2], y[2], z[2], 0, -dot(x, eye), -dot(y, eye), -dot(z, eye), 1];
}
function multiply(a, b) {
  const r = new Array(16);
  for (let i = 0; i < 4; ++i) for (let j = 0; j < 4; ++j) {
    let s = 0; for (let k = 0; k < 4; ++k) s += a[k * 4 + j] * b[i * 4 + k]; r[i * 4 + j] = s;
  }
  return r;
}
function invert(m) {
  const [a00, a01, a02, a03, a10, a11, a12, a13, a20, a21, a22, a23, a30, a31, a32, a33] = m;
  const b00 = a00 * a11 - a01 * a10, b01 = a00 * a12 - a02 * a10, b02 = a00 * a13 - a03 * a10;
  const b03 = a01 * a12 - a02 * a11, b04 = a01 * a13 - a03 * a11, b05 = a02 * a13 - a03 * a12;
  const b06 = a20 * a31 - a21 * a30, b07 = a20 * a32 - a22 * a30, b08 = a20 * a33 - a23 * a30;
  const b09 = a21 * a32 - a22 * a31, b10 = a21 * a33 - a23 * a31, b11 = a22 * a33 - a23 * a32;
  const d = 1 / (b00 * b11 - b01 * b10 + b02 * b09 + b03 * b08 - b04 * b07 + b05 * b06);
  return [
    (a11 * b11 - a12 * b10 + a13 * b09) * d, (a02 * b10 - a01 * b11 - a03 * b09) * d,
    (a31 * b05 - a32 * b04 + a33 * b03) * d, (a22 * b04 - a21 * b05 - a23 * b03) * d,
    (a12 * b08 - a10 * b11 - a13 * b07) * d, (a00 * b11 - a02 * b08 + a03 * b07) * d,
    (a32 * b02 - a30 * b05 - a33 * b01) * d, (a20 * b05 - a22 * b02 + a23 * b01) * d,
    (a10 * b10 - a11 * b08 + a13 * b06) * d, (a01 * b08 - a00 * b10 - a03 * b06) * d,
    (a30 * b04 - a31 * b02 + a33 * b00) * d, (a21 * b02 - a20 * b04 - a23 * b00) * d,
    (a11 * b07 - a10 * b09 - a12 * b06) * d, (a00 * b09 - a01 * b07 + a02 * b06) * d,
    (a31 * b01 - a30 * b03 - a32 * b00) * d, (a20 * b03 - a21 * b01 + a22 * b00) * d,
  ];
}

// ---- state ----------------------------------------------------------------
const HOME = {yaw: -0.35, pitch: 0.38, zoom: 1};
const state = {t: 0, colors: true, paths: false, spin: !reduced};
const camera = {...HOME, vyaw: 0, vpitch: 0, goal: {...HOME}};
let renderer = null, meta = null, playing = false, phase = 0, last = 0, dirty = true, idleSince = 0;
let paths = 0; // eased display weight of the paths

const smooth = (x) => x * x * (3 - 2 * x);
const clamp = (x, a, b) => Math.max(a, Math.min(b, x));

function display() {
  $('progress').value = Math.round(state.t * 1000);
  $('progress').style.setProperty('--progress', `${state.t * 100}%`);
  $('percent').value = `${Math.round(state.t * 100)} %`;
  const start = state.t < .005, end = state.t > .995;
  $('scene-title').textContent = start ? 'The Earth at night' : end ? 'A spiral galaxy' : 'One million journeys';
  $('scene-subtitle').textContent = start ? 'CITY LIGHTS ON THE GLOBE'
    : end ? 'SYNTHETIC · FOUR ARMS, A THICK DISK AND A BULGE' : 'EVERY LIGHT IN A STRAIGHT LINE TO ITS STAR';
}
function setT(t) { state.t = clamp(t, 0, 1); dirty = true; display(); }
function setPlaying(value) {
  playing = value; last = 0;
  $('play-label').textContent = value ? 'Pause' : 'Play';
  $('play-icon').textContent = value ? 'Ⅱ' : '▶';
}
function toggle(id, key) {
  state[key] = !state[key]; dirty = true;
  $(id).classList.toggle('on', state[key]); $(id).setAttribute('aria-pressed', String(state[key]));
}

// One cycle: rest on the Earth, travel, rest on the galaxy, travel back.
const REST_A = 2.5, TRAVEL = 11, REST_B = 4, CYCLE = 2 * (REST_A + TRAVEL + REST_B) - REST_A;
function phaseToT(p) {
  p %= CYCLE;
  if (p < REST_A) return 0;
  if (p < REST_A + TRAVEL) return smooth((p - REST_A) / TRAVEL);
  if (p < REST_A + TRAVEL + 2 * REST_B) return 1;
  const q = p - (REST_A + TRAVEL + 2 * REST_B);
  return q < TRAVEL ? 1 - smooth(q / TRAVEL) : 0;
}
function tToPhase(t) {
  if (t <= 0) return 0;
  if (t >= 1) return REST_A + TRAVEL;
  // Invert the smoothstep by bisection.
  let a = 0, b = 1;
  for (let k = 0; k < 30; ++k) { const m = (a + b) / 2; if (smooth(m) < t) a = m; else b = m; }
  return REST_A + a * TRAVEL;
}

// ---- interaction ----------------------------------------------------------
const sky = $('sky');
const pointers = new Map();
let pinch = 0;
function interacted() { idleSince = performance.now(); }
sky.addEventListener('pointerdown', (e) => {
  sky.setPointerCapture(e.pointerId); pointers.set(e.pointerId, {x: e.clientX, y: e.clientY});
  camera.vyaw = camera.vpitch = 0; interacted();
  if (pointers.size === 2) { const [a, b] = [...pointers.values()]; pinch = Math.hypot(a.x - b.x, a.y - b.y); }
});
sky.addEventListener('pointermove', (e) => {
  const p = pointers.get(e.pointerId); if (!p) return;
  const dx = e.clientX - p.x, dy = e.clientY - p.y;
  p.x = e.clientX; p.y = e.clientY;
  if (pointers.size === 1) {
    const k = 3.2 / Math.max(innerHeight, 1) / Math.sqrt(camera.goal.zoom);
    camera.goal.yaw -= dx * k; camera.goal.pitch = clamp(camera.goal.pitch + dy * k, -1.45, 1.45);
    camera.vyaw = -dx * k * 60; camera.vpitch = dy * k * 60;
  } else if (pointers.size === 2) {
    const [a, b] = [...pointers.values()];
    const d = Math.hypot(a.x - b.x, a.y - b.y);
    if (pinch > 0) zoomBy(d / pinch);
    pinch = d;
  }
  interacted(); dirty = true;
});
const release = (e) => { pointers.delete(e.pointerId); pinch = 0; if (pointers.size) camera.vyaw = camera.vpitch = 0; };
sky.addEventListener('pointerup', release); sky.addEventListener('pointercancel', release);
function zoomBy(f) { camera.goal.zoom = clamp(camera.goal.zoom * f, .55, 14); dirty = true; interacted(); }
sky.addEventListener('wheel', (e) => {
  e.preventDefault();
  const delta = e.deltaMode === 1 ? e.deltaY * 16 : e.deltaY;
  zoomBy(Math.exp(-delta * .0012));
}, {passive: false});
sky.addEventListener('dblclick', () => resetView());
function resetView() { Object.assign(camera.goal, HOME); camera.goal.yaw = nearestYaw(HOME.yaw); camera.vyaw = camera.vpitch = 0; dirty = true; }
// Take the short way round when coming back to the home yaw.
const nearestYaw = (y) => y + 2 * Math.PI * Math.round((camera.yaw - y) / (2 * Math.PI));

$('progress').addEventListener('input', (e) => { setPlaying(false); setT(e.target.value / 1000); });
$('earth').onclick = () => { setPlaying(false); setT(0); };
$('galaxy').onclick = () => { setPlaying(false); setT(1); };
$('play').onclick = () => { if (!playing) phase = state.t >= 1 ? REST_A + TRAVEL + REST_B : tToPhase(state.t); setPlaying(!playing); };
$('colors').onclick = () => toggle('colors', 'colors');
$('paths').onclick = () => toggle('paths', 'paths');
$('spin').onclick = () => toggle('spin', 'spin');
$('reset').onclick = resetView;
$('about').onclick = () => { $('details').showModal(); setPlaying(false); };
$('close').onclick = () => $('details').close();
$('details').addEventListener('click', (e) => {
  const r = $('details').getBoundingClientRect();
  if (e.target === $('details') && (e.clientX < r.left || e.clientX > r.right || e.clientY < r.top || e.clientY > r.bottom)) $('details').close();
});
addEventListener('keydown', (e) => {
  if (!renderer || $('details').open || e.target instanceof HTMLInputElement && e.key.startsWith('Arrow')) return;
  if (e.key === ' ' && !(e.target instanceof HTMLButtonElement)) { e.preventDefault(); $('play').click(); }
  else if (e.key === 'ArrowRight') { setPlaying(false); setT(state.t + .02); }
  else if (e.key === 'ArrowLeft') { setPlaying(false); setT(state.t - .02); }
  else if (e.key === 'ArrowUp') { camera.goal.pitch = clamp(camera.goal.pitch + .1, -1.45, 1.45); dirty = true; }
  else if (e.key === 'ArrowDown') { camera.goal.pitch = clamp(camera.goal.pitch - .1, -1.45, 1.45); dirty = true; }
  else if (e.key === '+' || e.key === '=') zoomBy(1.25);
  else if (e.key === '-') zoomBy(1 / 1.25);
  else if (e.key === 'r') resetView();
});
addEventListener('resize', () => { dirty = true; });
document.addEventListener('visibilitychange', () => { last = 0; });

// ---- frame ----------------------------------------------------------------
function cameraMatrices(w, h) {
  const fovy = 34 * Math.PI / 180, aspect = w / h;
  const tan = Math.tan(fovy / 2);
  const embed = document.documentElement.classList.contains('embed');
  // Frame the Earth (radius 0.34), then the galaxy (radius 0.56) as it forms,
  // with a margin, also on narrow screens.
  const radius = .53 + .21 * smooth(clamp(state.t, 0, 1));
  const fit = radius / (tan * Math.min(1, aspect * (embed ? 1 : .92)));
  const dist = fit / camera.zoom;
  const {yaw, pitch} = camera;
  const eye = [dist * Math.sin(yaw) * Math.cos(pitch), dist * Math.sin(pitch), dist * Math.cos(yaw) * Math.cos(pitch)];
  // Keep the scene clear of the title (left) and of the controls (bottom).
  const wide = !embed && aspect > 1.25;
  const shift = [wide ? Math.min(.16, (aspect - 1.25) * .25) : 0, aspect < 1 ? .05 : .07];
  const proj = perspective(fovy, aspect, Math.max(.005, dist * .02), dist + 4, ...shift);
  const viewProj = multiply(proj, lookAt(eye, [0, 1, 0]));
  return {viewProj: new Float32Array(viewProj), invViewProj: new Float32Array(invert(viewProj)),
          eye: new Float32Array(eye), pixelScale: h / (2 * tan), shift};
}

function step(now) {
  const dt = last ? Math.min((now - last) / 1000, .1) : 0;
  last = now;
  if (playing && !document.hidden) { phase += dt; setT(phaseToT(phase)); }
  const g = camera.goal, dragging = pointers.size > 0;
  if (!dragging) {
    // Inertia after a drag, then the slow automatic rotation.
    g.yaw += camera.vyaw * dt; g.pitch = clamp(g.pitch + camera.vpitch * dt, -1.45, 1.45);
    const decay = Math.exp(-dt * 3.5); camera.vyaw *= decay; camera.vpitch *= decay;
    if (state.spin && now - idleSince > 2500) g.yaw -= .055 * dt;
  }
  const k = 1 - Math.exp(-dt * 10);
  for (const key of ['yaw', 'pitch', 'zoom']) {
    const d = g[key] - camera[key];
    if (Math.abs(d) > 1e-5) { camera[key] += d * (dt ? k : 1); dirty = true; }
  }
  const p = paths + (Number(state.paths) - paths) * (1 - Math.exp(-dt * 6));
  if (Math.abs(p - paths) > 1e-3) dirty = true;
  paths = p;
  if (renderer && (dirty || (state.spin && !document.hidden))) render();
  requestAnimationFrame(step);
}

function render() {
  const dpr = Math.min(devicePixelRatio || 1, 2);
  const w = Math.max(1, Math.round(sky.clientWidth * dpr)), h = Math.max(1, Math.round(sky.clientHeight * dpr));
  renderer.resize(w, h);
  const t = state.t;
  renderer.draw(cameraMatrices(w, h), {
    t, colorT: state.colors ? t : 0, paths,
    globe: 1 - smooth(clamp(t / .06, 0, 1)),
    gain: 1, exposure: .45 - .12 * t,
  });
  dirty = false;
}

// ---- data -----------------------------------------------------------------
function fail(message) {
  setPlaying(false);
  $('loading').hidden = false; $('loading').classList.add('error');
  $('loadtext').textContent = message;
  console.error(message);
}
sky.addEventListener('webglcontextlost', (e) => { e.preventDefault(); renderer = null; fail('The graphics context was lost. Reload the page to continue.'); });

async function fetchBytes(url, onProgress) {
  const response = await fetch(url);
  if (!response.ok) throw new Error(`Cannot load ${url} (${response.status})`);
  const total = Number(response.headers.get('content-length')) || 0;
  let received = 0;
  const counted = response.body.pipeThrough(new TransformStream({
    transform(chunk, controller) { received += chunk.byteLength; onProgress(received, total); controller.enqueue(chunk); },
  }));
  // Some servers decode gzip themselves: look at the first bytes before inflating.
  const bytes = new Uint8Array(await new Response(counted).arrayBuffer());
  if (bytes[0] !== 0x1f || bytes[1] !== 0x8b) return bytes;
  if (typeof DecompressionStream === 'undefined') throw new Error('This browser cannot decompress the data');
  return new Uint8Array(await new Response(new Blob([bytes]).stream().pipeThrough(new DecompressionStream('gzip'))).arrayBuffer());
}

async function load() {
  const response = await fetch('metadata.json');
  if (!response.ok) throw new Error('Cannot load the metadata of the solve');
  meta = await response.json();
  if (meta.status !== 'optimal' || !meta.display_box)
    throw new Error('The optimal assignment is still being computed. Come back once the solve is published.');
  const bytes = await fetchBytes('particles.bin.gz', (r, total) => {
    $('loadtext').textContent = total ? `Loading one million trajectories… ${Math.round(100 * r / total)} %`
                                      : `Loading one million trajectories… ${(r / 1e6).toFixed(1)} MB`;
  });
  if (bytes.byteLength !== meta.n * 18) throw new Error('The particle data has the wrong size');
  if (crypto.subtle) {
    const digest = new Uint8Array(await crypto.subtle.digest('SHA-256', bytes));
    const hex = Array.from(digest, (v) => v.toString(16).padStart(2, '0')).join('');
    if (hex !== meta.display_data_sha256) throw new Error('The particle data does not match its checksum');
  }
  renderer = createRenderer(sky, bytes, meta);
  const fmt = (x) => x.toLocaleString('en-US');
  const rms = meta.displacement ? ` · rms displacement ${(meta.displacement.rms / .34).toFixed(3)} Earth radii` : '';
  $('readout').textContent = `${fmt(meta.n)} pairs · optimal · ${meta.seconds.toFixed(0)} s on ${meta.threads} threads${rms}`;
  $('solve-note').textContent = `Solved with deblais ${meta.version} in ${meta.seconds.toFixed(1)} s on ${meta.threads} threads. `
    + `Status optimal; the permutation and its cost were checked independently, relative primal-dual gap `
    + `${meta.relative_duality_gap.toExponential(1)}. Mean squared displacement ${meta.cost.toPrecision(6)}`
    + `${meta.displacement ? `, median ${meta.displacement.median.toFixed(3)}, longest ${meta.displacement.max.toFixed(3)} (Earth radius 0.34)` : ''}.`;
  $('loading').hidden = true;
  $('play').disabled = $('progress').disabled = false;
  display();
  // A deterministic hook for screenshots and checks.
  window.demo = {
    state, camera, meta,
    set({t = state.t, yaw = camera.yaw, pitch = camera.pitch, zoom = camera.zoom, paths: p = state.paths, colors = state.colors} = {}) {
      setPlaying(false); state.spin = false;
      Object.assign(camera, {yaw, pitch, zoom, vyaw: 0, vpitch: 0}); Object.assign(camera.goal, {yaw, pitch, zoom});
      state.paths = p; paths = Number(p); state.colors = colors; setT(t); render();
      return renderer.gl.getError();
    },
  };
  // Links may fix the moment and the view: ?t=0.4&yaw=1&pitch=.3&zoom=2&paths
  const num = (k, d) => (params.has(k) && Number.isFinite(+params.get(k)) ? +params.get(k) : d);
  if (params.has('yaw') || params.has('pitch') || params.has('zoom')) {
    Object.assign(HOME, {yaw: num('yaw', HOME.yaw), pitch: clamp(num('pitch', HOME.pitch), -1.45, 1.45), zoom: clamp(num('zoom', 1), .55, 14)});
    Object.assign(camera, HOME); Object.assign(camera.goal, HOME);
  }
  if (params.has('paths')) toggle('paths', 'paths'), paths = 1;
  if (still && state.spin) toggle('spin', 'spin');
  if (params.has('t')) setT(num('t', 0));
  else if (!reduced && !still) { phase = 0; setPlaying(true); }
  dirty = true;
}

idleSince = -1e9;
requestAnimationFrame(step);
load().catch((e) => fail(e.message));

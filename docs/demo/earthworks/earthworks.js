// SPDX-License-Identifier: MIT OR Apache-2.0
// Cut and fill in 3D: the ground of a site, the plan of least price of deblais for a range of limits,
// and the grading of the site to its platform. Data: examples/earthworks.py --demo.
const $ = (id) => document.getElementById(id);
const fmt = (x) => (Math.round(x) || 0).toLocaleString('en-US');
const params = new URLSearchParams(location.search);
const reduced = matchMedia('(prefers-reduced-motion: reduce)').matches;

const E = 10;             // heights are drawn ten times higher
const F = 4;              // the ground is drawn on F × F squares per cell
const HEAP = 12;          // height of a full heap (m)
const TRAVEL = 0.16;      // share of the grading a load of earth spends on the road
const GRADING = 9;        // seconds of the whole grading
const LOADS = 7000;       // loads of earth drawn, over the whole plan
const SEGMENTS = 24;      // segments of an arc
const BG = [0.027, 0.035, 0.059];
const RGB = {
  hauled: [0.84, 0.37, 0.30], spoiled: [0.96, 0.80, 0.45],
  filled: [0.30, 0.52, 0.74], borrowed: [0.75, 0.87, 0.93],
  ground: [0.29, 0.31, 0.28], pad: [0.17, 0.18, 0.18],
};
const vec3 = (c) => `vec3(${c.map((x) => x.toFixed(3)).join(', ')})`;
const clamp = (x, lo, hi) => Math.min(Math.max(x, lo), hi);
const smooth = (a, b, x) => { const s = clamp((x - a) / (b - a), 0, 1); return s * s * (3 - 2 * s); };

// ---- shaders --------------------------------------------------------------
// Light from the north-west, a contour every metre of height (at the half metres, so that the
// platform has none), and some haze far away.
const SHADE = `
uniform vec3 eye;
float edge(float v, float at) { float w = fwidth(v) * .75 + 1e-5; return smoothstep(at - w, at + w, v); }
vec3 shade(vec3 c, vec3 world, float h) {
  vec3 n = normalize(cross(dFdx(world), dFdy(world)));
  if (n.y < 0.) n = -n;
  c *= .38 + .72 * max(dot(n, normalize(vec3(-.45, .8, .35))), 0.);
  float f = abs(fract(h) - .5) / max(fwidth(h), 1e-4);
  c *= 1. - .2 * (1. - min(f, 1.));
  return mix(c, ${vec3(BG)}, smoothstep(1800., 5600., length(world - eye)) * .7);
}`;
const TERRAIN_VS = `#version 300 es
layout(location=0) in vec4 ground;   // x, z, height over the platform (m), on the site (0 to 1)
layout(location=1) in vec2 share;    // share of a cut that is hauled, share of a fill from the cuts
uniform mat4 viewProj; uniform float E; uniform float t;
out vec3 vWorld; out float vHeight; out float vRel; out float vSite; out vec2 vShare;
void main() {
  float y = ground.z * (1. - t * smoothstep(.3, .6, ground.w));
  vWorld = vec3(ground.x, y * E, ground.y); vHeight = y; vRel = ground.z; vSite = ground.w; vShare = share;
  gl_Position = viewProj * vec4(vWorld, 1.);
}`;
const TERRAIN_FS = `#version 300 es
precision highp float;
in vec3 vWorld; in float vHeight; in float vRel; in float vSite; in vec2 vShare;
out vec4 outColor;
${SHADE}
void main() {
  vec3 cut = mix(${vec3(RGB.spoiled)}, ${vec3(RGB.hauled)}, smoothstep(.3, .7, vShare.x));
  vec3 fill = mix(${vec3(RGB.borrowed)}, ${vec3(RGB.filled)}, smoothstep(.3, .7, vShare.y));
  vec3 c = mix(${vec3(RGB.ground)}, mix(fill, cut, edge(vRel, 0.)), edge(vSite, .5));
  outColor = vec4(shade(c, vWorld, vHeight), 1.);
}`;
// The platform: a pane at its level, cut out along the edge of the site.
const PANE_VS = `#version 300 es
layout(location=0) in vec4 ground;
uniform mat4 viewProj;
out float vSite;
void main() { vSite = ground.w; gl_Position = viewProj * vec4(ground.x, 0., ground.y, 1.); }`;
const PANE_FS = `#version 300 es
precision highp float;
in float vSite; uniform vec4 color; out vec4 outColor;
float edge(float v, float at) { float w = fwidth(v) * .75 + 1e-5; return smoothstep(at - w, at + w, v); }
void main() { float a = color.a * edge(vSite, .5); if (a < .002) discard; outColor = vec4(color.rgb, a); }`;
// A heap on its yard: a paraboloid of the volume it holds, on a disc.
const HEAP_VS = `#version 300 es
layout(location=0) in vec2 polar;    // distance from the centre (share of the yard), angle
uniform mat4 viewProj; uniform float E;
uniform vec4 heap;                   // x, height of the yard (m), z, radius of the yard
uniform vec2 shape;                  // radius and height of the heap (m)
out vec3 vWorld; out float vHeight;
void main() {
  float q = polar.x * heap.w, r = max(shape.x, 1e-3);
  float h = shape.y * max(0., 1. - q * q / (r * r));
  vWorld = vec3(heap.x + q * cos(polar.y), (heap.y + h) * E, heap.z + q * sin(polar.y)); vHeight = h;
  gl_Position = viewProj * vec4(vWorld, 1.);
}`;
const HEAP_FS = `#version 300 es
precision highp float;
in vec3 vWorld; in float vHeight;
uniform vec3 color; uniform float ghost;
out vec4 outColor;
${SHADE}
void main() {
  float on = edge(vHeight, .04);
  if (ghost > 0.) { if (on < .01) discard; outColor = vec4(color, ghost * on); return; }
  outColor = vec4(shade(mix(${vec3(RGB.pad)}, color, on), vWorld, vHeight), 1.);
}`;
const FLAT_VS = `#version 300 es
layout(location=0) in vec3 position;
uniform mat4 viewProj; uniform float E;
void main() { gl_Position = viewProj * vec4(position.x, position.y * E, position.z, 1.); }`;
const FLAT_FS = `#version 300 es
precision highp float;
uniform vec4 color; out vec4 outColor;
void main() { outColor = color; }`;
// Where a heap's earth leaves from or arrives at: kind 1 goes to the spoil heap, kind 2 comes
// from the borrow heap, kind 0 is a haul from a cut to a fill.
const HEAPS = `
uniform vec4 heapS; uniform vec4 heapB; uniform vec2 shapeS; uniform vec2 shapeB;
vec3 onHeap(vec4 h, vec2 s, vec2 o) { return vec3(h.x + o.x * s.x, (h.y + s.y * (1. - dot(o, o))) * E, h.z + o.y * s.x); }`;
// An arc from the surface of a cut to the surface of a fill; one instance per shipment.
const ARC_VS = `#version 300 es
layout(location=0) in float u;
layout(location=1) in vec3 a;
layout(location=2) in vec3 b;
layout(location=3) in vec4 extra;       // apex, source, target, weight
layout(location=4) in float kind;
uniform mat4 viewProj; uniform float E; uniform float t; uniform float selected; uniform float density;
${HEAPS}
out vec4 vColor;
void main() {
  vec3 A = vec3(a.x, a.y * (1. - t) * E, a.z), B = vec3(b.x, b.y * (1. - t) * E, b.z);
  vec3 c0 = vec3(.96, .45, .35), c1 = vec3(.45, .70, 1.);
  if (kind > 1.5) { A = onHeap(heapB, shapeB, vec2(0.)); c0 = vec3(.80, .90, .96); }
  else if (kind > .5) { B = onHeap(heapS, shapeS, vec2(0.)); c1 = vec3(.98, .82, .45); }
  vec3 p = mix(A, B, u) + vec3(0., 4. * u * (1. - u) * extra.x, 0.);
  float alpha = kind > .5 ? 0. : (.04 + .3 * extra.w) * density * (1. - .5 * smoothstep(0., .05, t));
  if (selected >= 0.) {
    bool on = abs(extra.y - selected) < .5 || abs(extra.z - selected) < .5;
    alpha = on ? .95 : kind > .5 ? 0. : .02;
  }
  vColor = vec4(mix(c0, c1, u), alpha);
  gl_Position = viewProj * vec4(p, 1.);
}`;
const ARC_FS = `#version 300 es
precision highp float;
in vec4 vColor; out vec4 outColor;
void main() { if (vColor.a < .002) discard; outColor = vColor; }`;
// A load of earth on its way: hauled along an arc, spoiled onto its heap, borrowed from its heap.
const LOAD_VS = `#version 300 es
layout(location=0) in vec3 a;
layout(location=1) in vec3 b;
layout(location=2) in vec3 extra;       // apex, departure, kind
uniform mat4 viewProj; uniform float E; uniform float t; uniform float size;
${HEAPS}
out vec3 vColor;
void main() {
  float u = (t - extra.y) / ${TRAVEL};
  if (u <= 0. || u >= 1.) { gl_Position = vec4(2., 2., 2., 1.); gl_PointSize = 0.; return; }
  vec3 A = vec3(a.x, a.y * (1. - t) * E, a.z), B = vec3(b.x, b.y * (1. - t) * E, b.z);
  vColor = vec3(.85, .62, .38);
  if (extra.z > 1.5) { A = onHeap(heapB, shapeB, a.xy); vColor = vec3(.75, .87, .93); }
  else if (extra.z > .5) { B = onHeap(heapS, shapeS, b.xy); vColor = vec3(.96, .80, .45); }
  float s = u * u * (3. - 2. * u);
  gl_Position = viewProj * vec4(mix(A, B, s) + vec3(0., 4. * s * (1. - s) * extra.x, 0.), 1.);
  gl_PointSize = size;
}`;
const LOAD_FS = `#version 300 es
precision highp float;
in vec3 vColor; out vec4 outColor;
void main() {
  vec2 q = gl_PointCoord * 2. - 1.;
  float r = dot(q, q);
  if (r > 1.) discard;
  outColor = vec4(vColor, 1. - r * r);
}`;

// ---- matrices -------------------------------------------------------------
const sub = (a, b) => [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
const dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
const norm = (v) => { const l = Math.hypot(...v); return v.map((x) => x / l); };
const cross = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
function perspective(fovy, aspect, near, far) {
  const f = 1 / Math.tan(fovy / 2), nf = 1 / (near - far);
  return [f / aspect, 0, 0, 0, 0, f, 0, 0, 0, 0, (far + near) * nf, -1, 0, 0, 2 * far * near * nf, 0];
}
function basis(eye, center) {
  const z = norm(sub(eye, center)), x = norm(cross([0, 1, 0], z)), y = cross(z, x);
  return {x, y, z};
}
function lookAt(eye, center) {
  const {x, y, z} = basis(eye, center);
  return [x[0], y[0], z[0], 0, x[1], y[1], z[1], 0, x[2], y[2], z[2], 0, -dot(x, eye), -dot(y, eye), -dot(z, eye), 1];
}
function multiply(a, b) {
  const r = new Array(16);
  for (let i = 0; i < 4; ++i) for (let j = 0; j < 4; ++j) { let s = 0; for (let k = 0; k < 4; ++k) s += a[k * 4 + j] * b[i * 4 + k]; r[i * 4 + j] = s; }
  return r;
}

// ---- state ----------------------------------------------------------------
let meta, site, height, rows, cols, cell, n, cutV, fillV, plans = [];
let NR, NC, fineRel, fineSite, heaps, renderer = null;
const state = {t: 0, playing: false, plan: 9, arcs: true, platform: true, hovered: -1, clicked: -1};
const FOV = 0.75;
const VIEWS = {oblique: {yaw: 0.42, pitch: 0.6, dist: 2050}, above: {yaw: 0, pitch: 1.5, dist: 1900}};
if (params.has('embed')) for (const v of Object.values(VIEWS)) v.dist *= 0.95;
const camera = {...VIEWS.oblique, goal: {...VIEWS.oblique}, target: [0, 0, 0]};
let dirty = true;

// ---- fields on the cells, and on the finer grid of the drawing --------------------
// A Gaussian blur of a field of the cells, of deviation sigma cells.
function blur(src, sigma) {
  const R = Math.ceil(3 * sigma), k = [];
  for (let d = -R; d <= R; ++d) k.push(Math.exp(-d * d / (2 * sigma * sigma)));
  const sum = k.reduce((s, w) => s + w, 0), tmp = new Float64Array(n), out = new Float64Array(n);
  for (let r = 0; r < rows; ++r) for (let c = 0; c < cols; ++c) {
    let s = 0;
    for (let d = -R; d <= R; ++d) s += k[d + R] * src[r * cols + clamp(c + d, 0, cols - 1)];
    tmp[r * cols + c] = s / sum;
  }
  for (let r = 0; r < rows; ++r) for (let c = 0; c < cols; ++c) {
    let s = 0;
    for (let d = -R; d <= R; ++d) s += k[d + R] * tmp[clamp(r + d, 0, rows - 1) * cols + c];
    out[r * cols + c] = s / sum;
  }
  return out;
}
// A field of the cells read between their centres: u along the columns, v along the rows, in cells.
function bilinear(f, u, v) {
  u = clamp(u, 0, cols - 1); v = clamp(v, 0, rows - 1);
  const c = Math.min(Math.floor(u), cols - 2), r = Math.min(Math.floor(v), rows - 2), a = u - c, b = v - r;
  const i = r * cols + c;
  return (1 - b) * ((1 - a) * f[i] + a * f[i + 1]) + b * ((1 - a) * f[i + cols] + a * f[i + cols + 1]);
}
function bicubic(f, u, v) {
  u = clamp(u, 0, cols - 1); v = clamp(v, 0, rows - 1);
  const c = Math.floor(u), r = Math.floor(v), a = u - c, b = v - r;
  const at = (rr, cc) => f[clamp(rr, 0, rows - 1) * cols + clamp(cc, 0, cols - 1)];
  const cr = (p0, p1, p2, p3, s) => p1 + 0.5 * s * (p2 - p0 + s * (2 * p0 - 5 * p1 + 4 * p2 - p3 + s * (3 * (p1 - p2) + p3 - p0)));
  const row = (rr) => cr(at(rr, c - 1), at(rr, c), at(rr, c + 1), at(rr, c + 2), a);
  return cr(row(r - 1), row(r), row(r + 1), row(r + 2), b);
}
// The finer grid has its points every cell / F metres, from the corner of the map.
function refine(f, sample = bilinear) {
  const out = new Float32Array(NR * NC);
  for (let i = 0; i < NR; ++i) for (let j = 0; j < NC; ++j) out[i * NC + j] = sample(f, j / F - 0.5, i / F - 0.5);
  return out;
}
const graded = (s) => smooth(0.3, 0.6, s);
// The height of the ground over the platform at a point of the map, at the time of the grading.
function heightAt(x, z) {
  const u = clamp(x * F / cell, 0, NC - 1), v = clamp(z * F / cell, 0, NR - 1);
  const j = Math.min(Math.floor(u), NC - 2), i = Math.min(Math.floor(v), NR - 2), a = u - j, b = v - i;
  const h = (k) => fineRel[k] * (1 - state.t * graded(fineSite[k]));
  const k = i * NC + j;
  return (1 - b) * ((1 - a) * h(k) + a * h(k + 1)) + b * ((1 - a) * h(k + NC) + a * h(k + NC + 1));
}
// The line where a field of the finer grid crosses a level, as segments (marching squares).
function contour(f, level, y) {
  const seg = [];
  const at = (i, j) => [j * cell / F, i * cell / F];
  for (let i = 0; i + 1 < NR; ++i) for (let j = 0; j + 1 < NC; ++j) {
    const corners = [[i, j], [i, j + 1], [i + 1, j + 1], [i + 1, j]], pts = [];
    for (let e = 0; e < 4; ++e) {
      const [i0, j0] = corners[e], [i1, j1] = corners[(e + 1) % 4], p = f[i0 * NC + j0] - level, q = f[i1 * NC + j1] - level;
      if (p * q < 0) { const s = p / (p - q), A = at(i0, j0), B = at(i1, j1); pts.push([A[0] + s * (B[0] - A[0]), A[1] + s * (B[1] - A[1])]); }
    }
    for (let k = 0; k + 1 < pts.length; k += 2) seg.push(pts[k][0], y, pts[k][1], pts[k + 1][0], y, pts[k + 1][1]);
  }
  return seg;
}

// ---- the plans --------------------------------------------------------------
function parse(bytes) {
  const N = meta.plans.reduce((s, p) => s + p.entries, 0);
  if (bytes.byteLength !== n * 5 + N * 8) throw new Error('The site data has the wrong size');
  let o = 0;
  const take = (Type, k) => { const a = new Type(bytes.buffer.slice(bytes.byteOffset + o, bytes.byteOffset + o + k * Type.BYTES_PER_ELEMENT)); o += k * Type.BYTES_PER_ELEMENT; return a; };
  height = take(Float32Array, n);
  const mass = take(Float32Array, N), source = take(Uint16Array, N), target = take(Uint16Array, N);
  site = take(Uint8Array, n);
  cutV = new Float64Array(n); fillV = new Float64Array(n);
  for (let i = 0; i < n; ++i) if (site[i]) {
    const d = height[i] - meta.level;
    cutV[i] = Math.max(d, 0) * cell * cell; fillV[i] = Math.max(-d, 0) * cell * cell;
  }
  let start = 0;
  for (const p of meta.plans) {
    const s = source.subarray(start, start + p.entries), t = target.subarray(start, start + p.entries), m = mass.subarray(start, start + p.entries);
    const shipped = new Float64Array(n), received = new Float64Array(n), dist = new Float64Array(p.entries);
    for (let k = 0; k < p.entries; ++k) {
      shipped[s[k]] += m[k]; received[t[k]] += m[k];
      dist[k] = cell * Math.hypot((s[k] / cols | 0) - (t[k] / cols | 0), (s[k] % cols) - (t[k] % cols));
    }
    plans.push({...p, source: s, target: t, mass: m, dist, shipped, received});
    start += p.entries;
  }

  // The ground of the drawing: heights between the cells by bicubic interpolation, and the site
  // blurred over about a cell, so that its edge is the smooth level line 1/2 of that field.
  NR = rows * F + 1; NC = cols * F + 1;
  const rel0 = Float64Array.from(height, (h) => h - meta.level);
  fineRel = refine(rel0, bicubic);
  fineSite = refine(blur(site, 0.9));

  // The heaps lie on either side of the site, on the side of the earth they hold; the model
  // prices them, it does not place them. They are placed once, for the plan of most spoil.
  const W = cols * cell, H = rows * cell, first = plans[0];
  const centroid = (amount) => {
    let m = 0, x = 0, z = 0;
    for (let i = 0; i < n; ++i) { const v = amount(i); if (v > 0) { m += v; x += v * cx(i); z += v * cz(i); } }
    return m > 0 ? [x / m, z / m] : [W / 2, H / 2];
  };
  const spoil = centroid((i) => cutV[i] - first.shipped[i]), borrow = centroid((i) => fillV[i] - first.received[i]);
  const radius = (V) => Math.sqrt(2 * V / (Math.PI * HEAP));
  const yard = (key, side, z) => {
    const pad = 1.1 * radius(Math.max(...plans.map((p) => p[key]))) + 8;
    const x = side < 0 ? -pad - 25 : W + pad + 25;
    z = clamp(z, pad, H - pad);
    return {key, x, z, base: heightAt(side < 0 ? 0 : W, z)};
  };
  const west = spoil[0] <= borrow[0];
  heaps = {spoil: yard('spoiled', west ? -1 : 1, spoil[1]), borrow: yard('borrowed', west ? 1 : -1, borrow[1])};
}
const cx = (i) => ((i % cols) + 0.5) * cell, cz = (i) => (((i / cols) | 0) + 0.5) * cell;
const rel = (i) => height[i] - meta.level;
// What a heap holds at the time of the grading: the spoil heap fills as the loads arrive, the
// borrow heap empties as they leave. Its radius and height keep their ratio.
function heapShape(h, plan, t) {
  const V = plan[h.key];
  const f = h.key === 'spoiled' ? clamp((t - TRAVEL) / (1 - TRAVEL), 0, 1) : 1 - clamp(t / (1 - TRAVEL), 0, 1);
  const s = Math.cbrt(f), r = Math.sqrt(2 * V / (Math.PI * HEAP));
  return {volume: V * f, total: V, shape: [r * s, HEAP * s], full: [r, HEAP], f, pad: 1.1 * r + 8};
}

// ---- renderer ---------------------------------------------------------------
function createRenderer(canvas) {
  const gl = canvas.getContext('webgl2', {antialias: true, alpha: false, powerPreference: 'high-performance'});
  if (!gl) throw new Error('WebGL 2 is not available');
  const compile = (type, source) => {
    const s = gl.createShader(type); gl.shaderSource(s, source); gl.compileShader(s);
    if (!gl.getShaderParameter(s, gl.COMPILE_STATUS)) throw new Error(gl.getShaderInfoLog(s));
    return s;
  };
  const program = (vs, fs) => {
    const p = gl.createProgram();
    gl.attachShader(p, compile(gl.VERTEX_SHADER, vs)); gl.attachShader(p, compile(gl.FRAGMENT_SHADER, fs));
    gl.linkProgram(p);
    if (!gl.getProgramParameter(p, gl.LINK_STATUS)) throw new Error(gl.getProgramInfoLog(p));
    const u = {};
    for (let i = 0, m = gl.getProgramParameter(p, gl.ACTIVE_UNIFORMS); i < m; ++i) {
      const name = gl.getActiveUniform(p, i).name; u[name] = gl.getUniformLocation(p, name);
    }
    return {p, u};
  };
  const P = {
    terrain: program(TERRAIN_VS, TERRAIN_FS), pane: program(PANE_VS, PANE_FS), heap: program(HEAP_VS, HEAP_FS),
    flat: program(FLAT_VS, FLAT_FS), arc: program(ARC_VS, ARC_FS), load: program(LOAD_VS, LOAD_FS),
  };
  const buffer = (data, usage = gl.STATIC_DRAW) => { const b = gl.createBuffer(); gl.bindBuffer(gl.ARRAY_BUFFER, b); gl.bufferData(gl.ARRAY_BUFFER, data, usage); return b; };
  const vao = (layout, indices) => {
    const v = gl.createVertexArray(); gl.bindVertexArray(v);
    layout.forEach(([buf, loc, size, stride, offset, divisor]) => {
      gl.bindBuffer(gl.ARRAY_BUFFER, buf);
      gl.enableVertexAttribArray(loc); gl.vertexAttribPointer(loc, size, gl.FLOAT, false, stride, offset);
      gl.vertexAttribDivisor(loc, divisor || 0);
    });
    if (indices) { gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, gl.createBuffer()); gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, indices, gl.STATIC_DRAW); }
    gl.bindVertexArray(null);
    return v;
  };
  const grid = (R, C) => {
    const idx = new Uint32Array((R - 1) * (C - 1) * 6);
    let o = 0;
    for (let i = 0; i + 1 < R; ++i) for (let j = 0; j + 1 < C; ++j) {
      const k = i * C + j;
      idx.set([k, k + C, k + 1, k + 1, k + C, k + C + 1], o); o += 6;
    }
    return idx;
  };

  // The ground, on the finer grid; the shares of the plan are the only part that changes.
  const ground = new Float32Array(NR * NC * 4);
  for (let i = 0; i < NR; ++i) for (let j = 0; j < NC; ++j) {
    const k = i * NC + j;
    ground.set([j * cell / F, i * cell / F, fineRel[k], fineSite[k]], 4 * k);
  }
  const shareB = buffer(new Float32Array(NR * NC * 2), gl.DYNAMIC_DRAW);
  const terrainCount = (NR - 1) * (NC - 1) * 6;
  const terrain = vao([[buffer(ground), 0, 4, 0, 0], [shareB, 1, 2, 0, 0]], grid(NR, NC));
  // A cut is colored by the share of its earth that is hauled, smoothed over its neighbours in
  // proportion to their earth; a fill likewise by the share that comes from the cuts.
  function paint(plan) {
    const hauled = blur(Float64Array.from(plan.shipped, (v, i) => Math.min(v, cutV[i])), 0.8), cuts = blur(cutV, 0.8);
    const fed = blur(Float64Array.from(plan.received, (v, i) => Math.min(v, fillV[i])), 0.8), fills = blur(fillV, 0.8);
    const cutShare = hauled.map((v, i) => (cuts[i] > 1e-9 ? v / cuts[i] : 0));
    const fillShare = fed.map((v, i) => (fills[i] > 1e-9 ? v / fills[i] : 0));
    const a = refine(cutShare), b = refine(fillShare), share = new Float32Array(NR * NC * 2);
    for (let k = 0; k < NR * NC; ++k) { share[2 * k] = a[k]; share[2 * k + 1] = b[k]; }
    gl.bindBuffer(gl.ARRAY_BUFFER, shareB); gl.bufferSubData(gl.ARRAY_BUFFER, 0, share);
  }

  // The edge of the site, at the level of the platform.
  const edges = contour(fineSite, 0.5, 0.12);
  const edgeV = vao([[buffer(new Float32Array(edges)), 0, 3, 0, 0]]);
  const ringB = buffer(new Float32Array(24), gl.DYNAMIC_DRAW), ringV = vao([[ringB, 0, 3, 0, 0]]);

  // A heap and its yard: rings of a disc.
  const RINGS = 48, SECTORS = 128, polar = new Float32Array((RINGS + 1) * (SECTORS + 1) * 2);
  for (let i = 0; i <= RINGS; ++i) for (let j = 0; j <= SECTORS; ++j) polar.set([i / RINGS, 2 * Math.PI * j / SECTORS], 2 * (i * (SECTORS + 1) + j));
  const heapCount = RINGS * SECTORS * 6, heapV = vao([[buffer(polar), 0, 2, 0, 0]], grid(RINGS + 1, SECTORS + 1));

  // The arcs of the plan, instanced on the steps of one arc.
  const steps = new Float32Array(2 * SEGMENTS);
  for (let k = 0; k < SEGMENTS; ++k) { steps[2 * k] = k / SEGMENTS; steps[2 * k + 1] = (k + 1) / SEGMENTS; }
  const arcB = buffer(new Float32Array(11), gl.DYNAMIC_DRAW);
  const arcV = vao([[buffer(steps), 0, 1, 4, 0], [arcB, 1, 3, 44, 0, 1], [arcB, 2, 3, 44, 12, 1], [arcB, 3, 4, 44, 24, 1], [arcB, 4, 1, 44, 40, 1]]);
  const loadB = buffer(new Float32Array(9), gl.DYNAMIC_DRAW);
  const loadV = vao([[loadB, 0, 3, 36, 0], [loadB, 1, 3, 36, 12], [loadB, 2, 3, 36, 24]]);
  let arcCount = 0, loadCount = 0;
  const apex = (d) => 0.32 * d + 18;

  function route(plan) {
    const mmax = Math.max(...plan.mass), arcs = [];
    for (let k = 0; k < plan.entries; ++k) {
      const s = plan.source[k], t = plan.target[k];
      arcs.push(cx(s), rel(s), cz(s), cx(t), rel(t), cz(t), apex(plan.dist[k]), s, t, Math.sqrt(plan.mass[k] / mmax), 0);
    }
    // The way of each cell to its heap, drawn only for the cell under the pointer.
    const toHeap = (h, i) => apex(Math.hypot(h.x - cx(i), h.z - cz(i)));
    for (let i = 0; i < n; ++i) {
      if (cutV[i] - plan.shipped[i] > 1e-6) arcs.push(cx(i), rel(i), cz(i), 0, 0, 0, toHeap(heaps.spoil, i), i, -5, 1, 1);
      if (fillV[i] - plan.received[i] > 1e-6) arcs.push(0, 0, 0, cx(i), rel(i), cz(i), toHeap(heaps.borrow, i), -5, i, 1, 2);
    }
    gl.bindBuffer(gl.ARRAY_BUFFER, arcB); gl.bufferData(gl.ARRAY_BUFFER, new Float32Array(arcs), gl.DYNAMIC_DRAW);
    arcCount = arcs.length / 11;

    // Loads: as many as the volume they carry, at departures spread over the grading. A load of
    // a heap lands on, or leaves from, a point of its surface.
    const unit = (plan.hauled + plan.spoiled + plan.borrowed) / LOADS;
    const loads = [];
    let seed = 12345;
    const random = () => ((seed = (seed * 1103515245 + 12345) >>> 0) / 4294967296);
    const onDisc = () => { const r = 0.75 * Math.sqrt(random()), a = 2 * Math.PI * random(); return [r * Math.cos(a), r * Math.sin(a), 0]; };
    const emit = (count, a, b, h, kind) => {
      const whole = Math.floor(count) + (random() < count - Math.floor(count) ? 1 : 0);
      for (let j = 0; j < whole; ++j) {
        loads.push(...(kind === 2 ? onDisc() : a), ...(kind === 1 ? onDisc() : b), h, (j + random()) / whole * (1 - TRAVEL), kind);
      }
    };
    for (let k = 0; k < plan.entries; ++k) {
      const s = plan.source[k], t = plan.target[k];
      emit(plan.mass[k] / unit, [cx(s), rel(s), cz(s)], [cx(t), rel(t), cz(t)], apex(plan.dist[k]), 0);
    }
    for (let i = 0; i < n; ++i) {
      const p = [cx(i), rel(i), cz(i)];
      if (cutV[i] - plan.shipped[i] > 1e-6) emit((cutV[i] - plan.shipped[i]) / unit, p, p, toHeap(heaps.spoil, i), 1);
      if (fillV[i] - plan.received[i] > 1e-6) emit((fillV[i] - plan.received[i]) / unit, p, p, toHeap(heaps.borrow, i), 2);
    }
    gl.bindBuffer(gl.ARRAY_BUFFER, loadB); gl.bufferData(gl.ARRAY_BUFFER, new Float32Array(loads), gl.DYNAMIC_DRAW);
    loadCount = loads.length / 9;
  }

  function ring(i) {
    const r = (i / cols) | 0, c = i % cols;
    const pts = [c, r, c + 1, r, c + 1, r, c + 1, r + 1, c + 1, r + 1, c, r + 1, c, r + 1, c, r];
    const v = new Float32Array(24);
    for (let k = 0; k < 8; ++k) {
      const x = pts[2 * k] * cell, z = pts[2 * k + 1] * cell;
      v.set([x, heightAt(x, z) + 0.3, z], 3 * k);
    }
    gl.bindBuffer(gl.ARRAY_BUFFER, ringB); gl.bufferSubData(gl.ARRAY_BUFFER, 0, v);
  }

  let size = [0, 0];
  function draw(view, eye) {
    const plan = plans[state.plan], t = state.t;
    const S = heapShape(heaps.spoil, plan, t), B = heapShape(heaps.borrow, plan, t);
    const heapUniforms = (prog) => {
      gl.uniform4f(prog.u.heapS, heaps.spoil.x, heaps.spoil.base, heaps.spoil.z, S.pad); gl.uniform2fv(prog.u.shapeS, S.shape);
      gl.uniform4f(prog.u.heapB, heaps.borrow.x, heaps.borrow.base, heaps.borrow.z, B.pad); gl.uniform2fv(prog.u.shapeB, B.shape);
    };
    gl.viewport(0, 0, canvas.width, canvas.height);
    gl.clearColor(...BG, 1); gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
    gl.enable(gl.DEPTH_TEST); gl.depthMask(true); gl.disable(gl.BLEND);
    const use = (prog) => {
      gl.useProgram(prog.p); gl.uniformMatrix4fv(prog.u.viewProj, false, view);
      if (prog.u.E) gl.uniform1f(prog.u.E, E);
      if (prog.u.eye) gl.uniform3fv(prog.u.eye, eye);
      if (prog.u.t) gl.uniform1f(prog.u.t, t);
    };

    use(P.terrain); gl.bindVertexArray(terrain); gl.drawElements(gl.TRIANGLES, terrainCount, gl.UNSIGNED_INT, 0);
    use(P.heap); gl.uniform1f(P.heap.u.ghost, 0);
    for (const [h, s, color] of [[heaps.spoil, S, RGB.spoiled], [heaps.borrow, B, RGB.borrowed]]) {
      gl.uniform4f(P.heap.u.heap, h.x, h.base, h.z, s.pad); gl.uniform2fv(P.heap.u.shape, s.shape); gl.uniform3fv(P.heap.u.color, color);
      gl.bindVertexArray(heapV); gl.drawElements(gl.TRIANGLES, heapCount, gl.UNSIGNED_INT, 0);
    }

    gl.enable(gl.BLEND); gl.blendFunc(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA); gl.depthMask(false);
    // What a heap will hold, or held, drawn as a ghost over what it holds now.
    use(P.heap); gl.uniform1f(P.heap.u.ghost, 0.16);
    for (const [h, s, color] of [[heaps.spoil, S, RGB.spoiled], [heaps.borrow, B, RGB.borrowed]]) {
      if (s.f > 0.999 || s.total < 1) continue;
      gl.uniform4f(P.heap.u.heap, h.x, h.base, h.z, s.pad); gl.uniform2fv(P.heap.u.shape, s.full); gl.uniform3fv(P.heap.u.color, color);
      gl.bindVertexArray(heapV); gl.drawElements(gl.TRIANGLES, heapCount, gl.UNSIGNED_INT, 0);
    }
    if (state.platform) {
      use(P.flat); gl.uniform4f(P.flat.u.color, 0.9, 0.95, 1, 0.55);
      gl.bindVertexArray(edgeV); gl.drawArrays(gl.LINES, 0, edges.length / 3);
      if (t < 0.999) {
        use(P.pane); gl.uniform4f(P.pane.u.color, 0.62, 0.85, 1, 0.16 * (1 - t));
        gl.bindVertexArray(terrain); gl.drawElements(gl.TRIANGLES, terrainCount, gl.UNSIGNED_INT, 0);
      }
    }
    const selected = state.clicked >= 0 ? state.clicked : state.hovered;
    if (state.arcs || selected >= 0) {
      use(P.arc); heapUniforms(P.arc);
      gl.uniform1f(P.arc.u.selected, selected >= 0 ? selected : -1);
      gl.uniform1f(P.arc.u.density, Math.min(1, Math.sqrt(800 / Math.max(plan.entries, 1))));
      gl.bindVertexArray(arcV); gl.drawArraysInstanced(gl.LINES, 0, 2 * SEGMENTS, arcCount);
    }
    if (t > 0 && t < 1) {
      use(P.load); heapUniforms(P.load);
      gl.uniform1f(P.load.u.size, 3.2 * Math.min(devicePixelRatio || 1, 2));
      gl.bindVertexArray(loadV); gl.drawArrays(gl.POINTS, 0, loadCount);
    }
    if (selected >= 0) {
      ring(selected);
      gl.disable(gl.DEPTH_TEST); use(P.flat); gl.uniform4f(P.flat.u.color, 1, 1, 1, 0.95);
      gl.bindVertexArray(ringV); gl.drawArrays(gl.LINES, 0, 8);
    }
    gl.bindVertexArray(null);
    return {S, B};
  }
  function resize(w, h) { if (size[0] !== w || size[1] !== h) { canvas.width = w; canvas.height = h; size = [w, h]; } }
  return {paint, route, draw, resize};
}

// ---- camera and picking -------------------------------------------------------
function eyeOf() {
  const t = camera.target, cp = Math.cos(camera.pitch);
  return [t[0] + camera.dist * cp * Math.sin(camera.yaw), t[1] + camera.dist * Math.sin(camera.pitch), t[2] + camera.dist * cp * Math.cos(camera.yaw)];
}
function matrices(w, h) {
  const eye = eyeOf();
  return {eye, view: multiply(perspective(FOV, w / h, 5, 9000), lookAt(eye, camera.target))};
}
// The cell under a point of the screen: march along the ray until it goes under the ground.
function pick(clientX, clientY) {
  const rect = canvas.getBoundingClientRect();
  const x = (2 * (clientX - rect.left) / rect.width - 1), y = 1 - 2 * (clientY - rect.top) / rect.height;
  const eye = eyeOf(), {x: right, y: up, z: back} = basis(eye, camera.target), f = Math.tan(FOV / 2), aspect = rect.width / rect.height;
  const dir = norm([0, 1, 2].map((k) => -back[k] + x * f * aspect * right[k] + y * f * up[k]));
  for (let s = 0; s < 9000; s += 2) {
    const p = [eye[0] + s * dir[0], eye[1] + s * dir[1], eye[2] + s * dir[2]];
    const c = Math.floor(p[0] / cell), r = Math.floor(p[2] / cell);
    if (r < 0 || r >= rows || c < 0 || c >= cols) { if (p[1] < -400) break; continue; }
    if (p[1] <= heightAt(p[0], p[2]) * E) return r * cols + c;
  }
  return -1;
}
// The labels of the heaps, over their top.
function label(view, w, h, heap, shape, id, text) {
  const tag = $(id), top = Math.max(shape.shape[1], shape.f < 0.999 ? shape.full[1] : 0) + 3;
  const p = [heap.x, (heap.base + top) * E, heap.z, 1], clip = [0, 1, 2, 3].map((r) => p.reduce((s, v, c) => s + view[c * 4 + r] * v, 0));
  if (shape.total < 1 || clip[3] <= 0) { tag.hidden = true; return; }
  tag.hidden = false;
  tag.style.transform = `translate(${((clip[0] / clip[3] + 1) / 2 * canvas.clientWidth).toFixed(1)}px, ${((1 - clip[1] / clip[3]) / 2 * canvas.clientHeight).toFixed(1)}px) translate(-50%, -100%)`;
  tag.querySelector('span').textContent = text;
}

// ---- interface ----------------------------------------------------------------
const canvas = $('ground');
function setProgress(t) {
  state.t = clamp(t, 0, 1);
  $('progress').value = Math.round(state.t * 1000);
  $('progress').style.setProperty('--progress', `${state.t * 100}%`);
  $('progress-value').textContent = `${Math.round(state.t * 100)}%`;
  dirty = true;
}
function setPlaying(on) {
  state.playing = on;
  $('play-icon').textContent = on ? '❚❚' : '▶';
  $('play-label').textContent = on ? 'Pause' : 'Grade';
}
function setPlan(k) {
  state.plan = k;
  const p = plans[k];
  $('limits').value = k;
  $('limits').style.setProperty('--progress', `${k / (plans.length - 1) * 100}%`);
  $('limit').textContent = $('limit-value').textContent = `${fmt(p.limit)} m`;
  const most = Math.min(meta.cut, meta.fill);
  $('hauled').textContent = fmt(p.hauled);
  $('share').textContent = `${Math.round(100 * p.hauled / most)}%`;
  $('mean').textContent = fmt(p.mean_haul);
  $('longest').textContent = fmt(p.longest_haul);
  $('spoiled').textContent = fmt(p.spoiled);
  $('borrowed').textContent = fmt(p.borrowed);
  renderer.paint(p); renderer.route(p);
  describe();
  dirty = true;
}
function describe() {
  const i = state.clicked >= 0 ? state.clicked : state.hovered, box = $('cell');
  if (i < 0) { box.hidden = true; return; }
  const p = plans[state.plan], r = (i / cols) | 0, c = i % cols;
  const where = `CELL ${r + 1}, ${c + 1}`;
  if (!site[i]) { box.innerHTML = `<strong>${where} · OFF THE SITE</strong>The ground stays as it is.`; box.hidden = false; return; }
  let count = 0, volume = 0, work = 0;
  const own = cutV[i] > 0 ? p.source : p.target;
  for (let k = 0; k < p.entries; ++k) if (own[k] === i) { count += 1; volume += p.mass[k]; work += p.mass[k] * p.dist[k]; }
  const mean = volume > 0 ? ` over ${fmt(work / volume)} m on average` : '';
  if (cutV[i] > 0) {
    box.innerHTML = `<strong>${where} · CUT ${rel(i).toFixed(1)} m</strong>${fmt(cutV[i])} m³ to cut<br>`
      + `${fmt(volume)} m³ hauled to ${count} fill${count === 1 ? '' : 's'}${mean}<br>${fmt(cutV[i] - volume)} m³ to the spoil heap`;
  } else if (fillV[i] > 0) {
    box.innerHTML = `<strong>${where} · FILL ${(-rel(i)).toFixed(1)} m</strong>${fmt(fillV[i])} m³ to fill<br>`
      + `${fmt(volume)} m³ from ${count} cut${count === 1 ? '' : 's'}${mean}<br>${fmt(fillV[i] - volume)} m³ from the borrow heap`;
  } else box.innerHTML = `<strong>${where} · ON THE PLATFORM</strong>Nothing to move.`;
  box.hidden = false;
}
function toggle(key) {
  state[key] = !state[key];
  $(key).classList.toggle('on', state[key]); $(key).setAttribute('aria-pressed', state[key]);
  dirty = true;
}
function setView(name) {
  camera.goal = {...VIEWS[name]};
  for (const v of Object.keys(VIEWS)) $(v).classList.toggle('on', v === name);
  dirty = true;
}

$('play').onclick = () => { if (!state.playing && state.t >= 1) setProgress(0); setPlaying(!state.playing); };
$('progress').oninput = (e) => { setPlaying(false); setProgress(e.target.value / 1000); };
$('limits').oninput = (e) => setPlan(+e.target.value);
$('arcs').onclick = () => toggle('arcs');
$('platform').onclick = () => toggle('platform');
for (const v of Object.keys(VIEWS)) $(v).onclick = () => setView(v);
$('about').onclick = () => $('details').showModal();
$('close').onclick = () => $('details').close();
addEventListener('keydown', (e) => {
  if (e.target.closest && e.target.closest('input,button,dialog')) return;
  if (e.code === 'Space') { e.preventDefault(); $('play').click(); }
});

const pointers = new Map();
let pinch = 0, moved = 0;
canvas.addEventListener('pointerdown', (e) => {
  canvas.setPointerCapture(e.pointerId); pointers.set(e.pointerId, {x: e.clientX, y: e.clientY}); moved = 0;
  if (pointers.size === 2) { const [a, b] = [...pointers.values()]; pinch = Math.hypot(a.x - b.x, a.y - b.y); }
});
canvas.addEventListener('pointermove', (e) => {
  const p = pointers.get(e.pointerId);
  if (!p) {
    if (e.pointerType === 'mouse' && plans.length) { const i = pick(e.clientX, e.clientY); if (i !== state.hovered) { state.hovered = i; describe(); dirty = true; } }
    return;
  }
  const dx = e.clientX - p.x, dy = e.clientY - p.y; moved += Math.abs(dx) + Math.abs(dy);
  p.x = e.clientX; p.y = e.clientY;
  if (pointers.size === 1) {
    camera.goal.yaw -= dx * 0.006; camera.goal.pitch = clamp(camera.goal.pitch + dy * 0.005, 0.12, 1.5);
    for (const v of Object.keys(VIEWS)) $(v).classList.remove('on');
  } else if (pointers.size === 2) {
    const [a, b] = [...pointers.values()], d = Math.hypot(a.x - b.x, a.y - b.y);
    if (pinch) zoomBy(pinch / d); pinch = d;
  }
  dirty = true;
});
const release = (e) => {
  if (pointers.has(e.pointerId) && pointers.size === 1 && moved < 6 && e.type === 'pointerup' && plans.length) {
    const i = pick(e.clientX, e.clientY);
    state.clicked = i === state.clicked ? -1 : i; describe(); dirty = true;
  }
  pointers.delete(e.pointerId); pinch = 0;
};
canvas.addEventListener('pointerup', release); canvas.addEventListener('pointercancel', release);
canvas.addEventListener('pointerleave', () => { if (state.hovered >= 0) { state.hovered = -1; describe(); dirty = true; } });
function zoomBy(f) { camera.goal.dist = clamp(camera.goal.dist * f, 300, 5000); dirty = true; }
canvas.addEventListener('wheel', (e) => { e.preventDefault(); zoomBy(Math.exp((e.deltaMode === 1 ? e.deltaY * 16 : e.deltaY) * 0.0012)); }, {passive: false});

let last = performance.now();
function step(now) {
  const dt = Math.min((now - last) / 1000, 0.1); last = now;
  if (state.playing) {
    setProgress(state.t + dt / GRADING);
    if (state.t >= 1) setPlaying(false);
  }
  const g = camera.goal, a = 1 - Math.exp(-dt * (reduced ? 60 : 9));
  for (const k of ['yaw', 'pitch', 'dist']) if (Math.abs(g[k] - camera[k]) > 1e-4) { camera[k] += (g[k] - camera[k]) * a; dirty = true; }
  if (renderer && dirty && !document.hidden) {
    const dpr = Math.min(devicePixelRatio || 1, 2);
    const w = Math.max(1, Math.round(canvas.clientWidth * dpr)), h = Math.max(1, Math.round(canvas.clientHeight * dpr));
    renderer.resize(w, h);
    const {eye, view} = matrices(w, h);
    const {S, B} = renderer.draw(view, eye);
    label(view, w, h, heaps.spoil, S, 'tag-spoil', S.f < 0.999 ? `${fmt(S.volume)} of ${fmt(S.total)} m³` : `${fmt(S.total)} m³`);
    label(view, w, h, heaps.borrow, B, 'tag-borrow', B.f < 0.999 ? `${fmt(B.volume)} of ${fmt(B.total)} m³ left` : `${fmt(B.total)} m³`);
    dirty = false;
  }
  requestAnimationFrame(step);
}
addEventListener('resize', () => { dirty = true; });

// ---- data -----------------------------------------------------------------------
function fail(message) {
  setPlaying(false); $('loading').hidden = false; $('loading').classList.add('error'); $('loadtext').textContent = message; console.error(message);
}
canvas.addEventListener('webglcontextlost', (e) => { e.preventDefault(); renderer = null; fail('The graphics context was lost. Reload the page to continue.'); });

async function bytesOf(url) {
  const r = await fetch(url);
  if (!r.ok) throw new Error(`Cannot load ${url} (${r.status})`);
  const bytes = new Uint8Array(await r.arrayBuffer());
  if (bytes[0] !== 0x1f || bytes[1] !== 0x8b) return bytes;
  if (typeof DecompressionStream === 'undefined') throw new Error('This browser cannot decompress the data');
  return new Uint8Array(await new Response(new Blob([bytes]).stream().pipeThrough(new DecompressionStream('gzip'))).arrayBuffer());
}

async function load() {
  const r = await fetch('earthworks.json');
  if (!r.ok) throw new Error('Cannot load the description of the site');
  meta = await r.json();
  ({rows, cols, cell} = meta); n = rows * cols;
  const bytes = await bytesOf('earthworks.bin.gz');
  if (crypto.subtle) {
    const hex = Array.from(new Uint8Array(await crypto.subtle.digest('SHA-256', bytes)), (v) => v.toString(16).padStart(2, '0')).join('');
    if (hex !== meta.data_sha256) throw new Error('The site data does not match its checksum');
  }
  parse(bytes);
  camera.target = [cols * cell / 2, 0, rows * cell / 2];
  renderer = createRenderer(canvas);
  const k = params.has('limit') ? clamp(+params.get('limit') | 0, 0, plans.length - 1) : meta.chosen;
  setPlan(k);

  const area = site.reduce((s, v) => s + v, 0) * cell * cell / 1e4;
  $('area').textContent = Math.round(area);
  $('d-cell').textContent = `${cell} m`;
  $('d-cut').textContent = fmt(meta.cut);
  $('d-fill').textContent = fmt(meta.fill);
  const chosen = plans[meta.chosen];
  $('readout').textContent = `${fmt(meta.cut)} m³ to cut · ${fmt(meta.fill)} m³ to fill · limit ${fmt(chosen.limit)} m: ${fmt(chosen.hauled)} m³ hauled, ${fmt(chosen.mean_haul)} m on average`;
  const full = plans.find((p) => p.hauled >= Math.min(meta.cut, meta.fill) * (1 - 1e-6));
  $('solve-note').textContent = `Computed with deblais ${meta.deblais}: ${plans.length} plans, one for each limit from ${fmt(plans[0].limit)} m to ${fmt(plans.at(-1).limit)} m. `
    + (full ? `From a limit of ${fmt(full.limit)} m on, every fill is filled from the cuts.` : '');
  $('loading').hidden = true;
  for (const id of ['play', 'progress', 'limits']) $(id).disabled = false;
  if (params.get('view') in VIEWS) { setView(params.get('view')); Object.assign(camera, camera.goal); }
  if (params.has('t')) setProgress(+params.get('t') || 0);
  if (params.has('cell')) { state.clicked = clamp(+params.get('cell') | 0, 0, n - 1); describe(); }
  dirty = true;
}

requestAnimationFrame(step);
load().catch((e) => fail(e.message || String(e)));

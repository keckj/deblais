// SPDX-License-Identifier: MIT OR Apache-2.0
// A drone light show: every change of figure is the optimal assignment
// computed by examples/drone_show.py, flown along straight lines.

const $ = (id) => document.getElementById(id);
const params = new URLSearchParams(location.search);
const reduced = matchMedia('(prefers-reduced-motion: reduce)').matches;
const still = params.has('still');
const clamp = (x, a, b) => Math.max(a, Math.min(b, x));
const smooth = (x) => x * x * (3 - 2 * x);

// ---- shaders --------------------------------------------------------------
const QUAD = `#version 300 es
out vec2 uv;
void main(){ vec2 p=vec2(float((gl_VertexID<<1)&2),float(gl_VertexID&2)); uv=p; gl_Position=vec4(p*2.-1.,0.,1.); }`;

// Night sky above, a still lake below that mirrors it.
const SKY_FS = `#version 300 es
precision highp float;
in vec2 uv;
uniform mat4 invViewProj;
uniform vec3 eye;
uniform float time;
out vec4 light;
float hash(vec3 p){ p=fract(p*vec3(.1031,.1030,.0973)); p+=dot(p,p.yxz+33.33); return fract((p.x+p.y)*p.z); }
vec3 sky(vec3 d){
  float h=max(d.y,0.);
  vec3 c=mix(vec3(.0045,.0040,.0100),vec3(.0004,.0005,.0014),pow(h,.45));
  c+=vec3(.010,.006,.012)*exp(-h*10.)+vec3(.012,.007,.004)*exp(-h*45.);
  vec3 q=floor(d*420.);
  float s=hash(q);
  if(s>.9975&&d.y>.02){ float tw=.6+.4*sin(time*(1.+hash(q+7.)*3.)+s*90.); c+=vec3(.9,.95,1.)*(s-.9975)*700.*tw*.004*smoothstep(.02,.2,d.y); }
  return c;
}
void main(){
  vec4 far=invViewProj*vec4(uv*2.-1.,1.,1.);
  vec3 d=normalize(far.xyz/far.w-eye);
  if(d.y>=0.){ light=vec4(sky(d),1.); return; }
  float f=.02+.98*pow(1.-max(-d.y,0.),5.);
  vec3 r=vec3(d.x,-d.y,d.z);
  light=vec4(sky(r)*f*.9+vec3(.0008,.0010,.0018),1.);
}`;

const DRONE_VS = `#version 300 es
precision highp float;
layout(location=0) in vec3 a;
layout(location=1) in vec3 b;
layout(location=2) in vec3 ca;
layout(location=3) in vec3 cb;
uniform mat4 viewProj;
uniform float t, time, mirror, pixelRadius, minSize, wave;
out vec3 color;
out float weight;
void main(){
  vec3 p=mix(a,b,t);
  // A slow wave of brightness runs through the figure, as in real shows.
  float pulse=1.-wave*.45*(.5+.5*sin(time*2.1-(p.x*.7+p.y+p.z*.4)*.045));
  vec3 c=mix(pow(ca,vec3(2.2)),pow(cb,vec3(2.2)),t)*pulse;
  if(mirror>0.){
    // The reflection, shaken by small ripples.
    p.y=-p.y;
    p.x+=sin(time*1.7+p.z*.11+p.x*.05)*.35*sqrt(-p.y+1.);
    c*=.22;
  }
  gl_Position=viewProj*vec4(p,1.);
  float size=pixelRadius/gl_Position.w;
  float s=max(size,minSize);
  gl_PointSize=s;
  weight=max(size*size,minSize*minSize*.35)/(s*s);
  color=c;
}`;

const DRONE_FS = `#version 300 es
precision highp float;
in vec3 color;
in float weight;
uniform float gain;
out vec4 light;
void main(){
  vec2 d=gl_PointCoord*2.-1.;
  float r=dot(d,d);
  if(r>1.)discard;
  light=vec4(color*weight*gain*exp(-4.*r),1.);
}`;

const PATH_VS = `#version 300 es
precision highp float;
layout(location=0) in vec3 a;
layout(location=1) in vec3 b;
layout(location=2) in vec3 ca;
layout(location=3) in vec3 cb;
uniform mat4 viewProj;
uniform float t;
out vec3 color;
out float along;
void main(){
  along=gl_VertexID==0?0.:1.;
  gl_Position=viewProj*vec4(gl_VertexID==0?a:b,1.);
  color=mix(pow(ca,vec3(2.2)),pow(cb,vec3(2.2)),along);
}`;
const PATH_FS = `#version 300 es
precision highp float;
in vec3 color;
in float along;
uniform float t, gain;
out vec4 light;
void main(){
  // Bright behind the drone, faint ahead of it.
  float k=along<=t?.35+.65*along/max(t,1e-3):.25;
  light=vec4(color*gain*k,1.);
}`;

const TRAIL_FS = `#version 300 es
precision highp float;
in vec2 uv;
uniform sampler2D scene, previous;
uniform float decay;
out vec4 light;
void main(){ light=vec4(max(texture(previous,uv).rgb*decay,texture(scene,uv).rgb),1.); }`;

const DOWN_FS = `#version 300 es
precision highp float;
in vec2 uv;
uniform sampler2D field;
uniform vec2 texel;
out vec4 light;
void main(){
  vec3 c=texture(field,uv+texel*vec2(-1,-1)).rgb+texture(field,uv+texel*vec2(1,-1)).rgb
        +texture(field,uv+texel*vec2(-1,1)).rgb+texture(field,uv+texel*vec2(1,1)).rgb;
  light=vec4(c*.25,1.);
}`;

const BLUR_FS = `#version 300 es
precision highp float;
in vec2 uv;
uniform sampler2D field;
uniform vec2 direction;
out vec4 light;
void main(){
  const float w[5]=float[5](.1964825501,.2969069647,.0944703979,.0103813624,.0004040);
  const float o[5]=float[5](0.,1.4117647,3.2941176,5.1764706,7.0588235);
  vec3 c=texture(field,uv).rgb*w[0];
  for(int i=1;i<5;i++){ c+=texture(field,uv+direction*o[i]).rgb*w[i]; c+=texture(field,uv-direction*o[i]).rgb*w[i]; }
  light=vec4(c,1.);
}`;

const COMPOSE_FS = `#version 300 es
precision highp float;
in vec2 uv;
uniform sampler2D field, bloomA, bloomB;
uniform float exposure;
out vec4 pixel;
vec3 aces(vec3 x){ return clamp((x*(2.51*x+.03))/(x*(2.43*x+.59)+.14),0.,1.); }
void main(){
  vec3 c=texture(field,uv).rgb+texture(bloomA,uv).rgb*.6+texture(bloomB,uv).rgb*.7;
  vec3 color=pow(aces(c*exposure),vec3(1./2.2));
  // Dither, so that the dark gradients of the sky do not band.
  float n=fract(sin(dot(gl_FragCoord.xy,vec2(12.9898,78.233)))*43758.5453);
  pixel=vec4(color+(n-.5)/255.,1.);
}`;

// ---- renderer -------------------------------------------------------------
function createRenderer(canvas, positions, colors, n, figures) {
  const gl = canvas.getContext('webgl2', {alpha: false, antialias: false, depth: false, powerPreference: 'high-performance'});
  if (!gl) throw new Error('WebGL 2 is not available');
  if (!gl.getExtension('EXT_color_buffer_float') && !gl.getExtension('EXT_color_buffer_half_float'))
    throw new Error('This browser cannot render to floating point buffers');
  gl.getExtension('OES_texture_float_linear');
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
      const name = gl.getActiveUniform(p, i).name.replace(/\[0\]$/, ''); u[name] = gl.getUniformLocation(p, name);
    }
    return {p, u};
  };
  const P = {sky: program(QUAD, SKY_FS), drone: program(DRONE_VS, DRONE_FS), path: program(PATH_VS, PATH_FS),
             trail: program(QUAD, TRAIL_FS), down: program(QUAD, DOWN_FS), blur: program(QUAD, BLUR_FS),
             compose: program(QUAD, COMPOSE_FS)};

  // Colours padded to 4 bytes per drone.
  const rgba = new Uint8Array(4 * n * figures);
  for (let i = 0; i < n * figures; ++i) rgba.set(colors.subarray(3 * i, 3 * i + 3), 4 * i);
  const pbo = gl.createBuffer(); gl.bindBuffer(gl.ARRAY_BUFFER, pbo); gl.bufferData(gl.ARRAY_BUFFER, positions, gl.STATIC_DRAW);
  const cbo = gl.createBuffer(); gl.bindBuffer(gl.ARRAY_BUFFER, cbo); gl.bufferData(gl.ARRAY_BUFFER, rgba, gl.STATIC_DRAW);
  // One vertex array per pair of consecutive figures (and per figure at rest).
  const PATH_EVERY = 5;
  const vaos = new Map();
  function vao(k0, k1, divisor) {
    const key = `${k0},${k1},${divisor}`;
    if (vaos.has(key)) return vaos.get(key);
    const v = gl.createVertexArray(); gl.bindVertexArray(v);
    const stride = divisor ? 12 * PATH_EVERY : 12, cstride = divisor ? 4 * PATH_EVERY : 4;
    gl.bindBuffer(gl.ARRAY_BUFFER, pbo);
    gl.vertexAttribPointer(0, 3, gl.FLOAT, false, stride, 12 * n * k0);
    gl.vertexAttribPointer(1, 3, gl.FLOAT, false, stride, 12 * n * k1);
    gl.bindBuffer(gl.ARRAY_BUFFER, cbo);
    gl.vertexAttribPointer(2, 3, gl.UNSIGNED_BYTE, true, cstride, 4 * n * k0);
    gl.vertexAttribPointer(3, 3, gl.UNSIGNED_BYTE, true, cstride, 4 * n * k1);
    for (let k = 0; k < 4; ++k) { gl.enableVertexAttribArray(k); gl.vertexAttribDivisor(k, divisor); }
    gl.bindVertexArray(null);
    vaos.set(key, v);
    return v;
  }

  const target = (w, h) => {
    const tex = gl.createTexture(); gl.bindTexture(gl.TEXTURE_2D, tex);
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA16F, w, h, 0, gl.RGBA, gl.HALF_FLOAT, null);
    for (const [k, v] of [[gl.TEXTURE_MIN_FILTER, gl.LINEAR], [gl.TEXTURE_MAG_FILTER, gl.LINEAR],
                          [gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE], [gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE]]) gl.texParameteri(gl.TEXTURE_2D, k, v);
    const fbo = gl.createFramebuffer(); gl.bindFramebuffer(gl.FRAMEBUFFER, fbo);
    gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, tex, 0);
    if (gl.checkFramebufferStatus(gl.FRAMEBUFFER) !== gl.FRAMEBUFFER_COMPLETE) throw new Error('Incomplete framebuffer');
    gl.clearColor(0, 0, 0, 1); gl.clear(gl.COLOR_BUFFER_BIT);
    return {tex, fbo, w, h};
  };
  let size = [0, 0], scene, trailA, trailB, a1, a2, b1, b2, trailsLive = false;
  function resize(w, h) {
    if (size[0] === w && size[1] === h) return;
    for (const t of [scene, trailA, trailB, a1, a2, b1, b2]) if (t) { gl.deleteTexture(t.tex); gl.deleteFramebuffer(t.fbo); }
    canvas.width = w; canvas.height = h; size = [w, h];
    scene = target(w, h); trailA = target(w, h); trailB = target(w, h);
    a1 = target(Math.max(1, w >> 1), Math.max(1, h >> 1)); a2 = target(a1.w, a1.h);
    b1 = target(Math.max(1, w >> 3), Math.max(1, h >> 3)); b2 = target(b1.w, b1.h);
    trailsLive = false;
  }
  const quad = (prog, fbo, w, h) => { gl.bindFramebuffer(gl.FRAMEBUFFER, fbo); gl.viewport(0, 0, w, h); gl.useProgram(prog.p); gl.drawArrays(gl.TRIANGLES, 0, 3); };
  const bind = (unit, tex, loc) => { gl.activeTexture(gl.TEXTURE0 + unit); gl.bindTexture(gl.TEXTURE_2D, tex); gl.uniform1i(loc, unit); };
  function blur(src, tmp) {
    gl.useProgram(P.blur.p);
    bind(0, src.tex, P.blur.u.field); gl.uniform2f(P.blur.u.direction, 1 / src.w, 0); quad(P.blur, tmp.fbo, src.w, src.h);
    bind(0, tmp.tex, P.blur.u.field); gl.uniform2f(P.blur.u.direction, 0, 1 / src.h); quad(P.blur, src.fbo, src.w, src.h);
  }

  function draw(cam, v) {
    const [w, h] = size;
    gl.useProgram(P.sky.p);
    gl.uniformMatrix4fv(P.sky.u.invViewProj, false, cam.invViewProj); gl.uniform3fv(P.sky.u.eye, cam.eye);
    gl.uniform1f(P.sky.u.time, v.time);
    quad(P.sky, scene.fbo, w, h);

    gl.enable(gl.BLEND); gl.blendFunc(gl.ONE, gl.ONE);
    if (v.paths > .01 && v.k0 !== v.k1) {
      gl.useProgram(P.path.p); gl.bindVertexArray(vao(v.k0, v.k1, 1));
      gl.uniformMatrix4fv(P.path.u.viewProj, false, cam.viewProj);
      gl.uniform1f(P.path.u.t, v.t); gl.uniform1f(P.path.u.gain, .05 * v.paths);
      gl.drawArraysInstanced(gl.LINES, 0, 2, Math.floor(n / PATH_EVERY));
    }
    gl.useProgram(P.drone.p); gl.bindVertexArray(vao(v.k0, v.k1, 0));
    gl.uniformMatrix4fv(P.drone.u.viewProj, false, cam.viewProj);
    gl.uniform1f(P.drone.u.t, v.t); gl.uniform1f(P.drone.u.time, v.time); gl.uniform1f(P.drone.u.wave, v.wave);
    // An LED and its diffuser: about 0.5 m across.
    gl.uniform1f(P.drone.u.pixelRadius, .5 * cam.pixelScale); gl.uniform1f(P.drone.u.minSize, 2.4);
    gl.uniform1f(P.drone.u.gain, v.gain);
    if (cam.eye[1] > 0) { gl.uniform1f(P.drone.u.mirror, 1); gl.drawArrays(gl.POINTS, 0, n); }
    gl.uniform1f(P.drone.u.mirror, 0); gl.drawArrays(gl.POINTS, 0, n);
    gl.bindVertexArray(null); gl.disable(gl.BLEND);

    let src = scene;
    if (v.trails > 0) {
      // Long exposure: the light of every frame is kept, fading slowly.
      gl.useProgram(P.trail.p);
      bind(0, scene.tex, P.trail.u.scene); bind(1, trailA.tex, P.trail.u.previous);
      gl.uniform1f(P.trail.u.decay, trailsLive ? v.decay : 0);
      quad(P.trail, trailB.fbo, w, h);
      [trailA, trailB] = [trailB, trailA];
      src = trailA; trailsLive = true;
    } else trailsLive = false;

    gl.useProgram(P.down.p);
    bind(0, src.tex, P.down.u.field); gl.uniform2f(P.down.u.texel, .5 / w, .5 / h); quad(P.down, a1.fbo, a1.w, a1.h);
    blur(a1, a2);
    gl.useProgram(P.down.p);
    bind(0, a1.tex, P.down.u.field); gl.uniform2f(P.down.u.texel, 1.5 / a1.w, 1.5 / a1.h); quad(P.down, b1.fbo, b1.w, b1.h);
    blur(b1, b2);
    gl.useProgram(P.compose.p);
    bind(0, src.tex, P.compose.u.field); bind(1, a1.tex, P.compose.u.bloomA); bind(2, b1.tex, P.compose.u.bloomB);
    gl.uniform1f(P.compose.u.exposure, v.exposure);
    quad(P.compose, null, w, h);
  }
  return {draw, resize, gl};
}

// ---- matrices -------------------------------------------------------------
function perspective(fovy, aspect, near, far) {
  const f = 1 / Math.tan(fovy / 2), nf = 1 / (near - far);
  return [f / aspect, 0, 0, 0, 0, f, 0, 0, 0, 0, (far + near) * nf, -1, 0, 0, 2 * far * near * nf, 0];
}
function lookAt(eye, center) {
  const sub = (a, b) => [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
  const norm = (v) => { const l = Math.hypot(...v); return v.map((x) => x / l); };
  const cross = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
  const dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
  const z = norm(sub(eye, center)), x = norm(cross([0, 1, 0], z)), y = cross(z, x);
  return [x[0], y[0], z[0], 0, x[1], y[1], z[1], 0, x[2], y[2], z[2], 0, -dot(x, eye), -dot(y, eye), -dot(z, eye), 1];
}
function multiply(a, b) {
  const r = new Array(16);
  for (let i = 0; i < 4; ++i) for (let j = 0; j < 4; ++j) { let s = 0; for (let k = 0; k < 4; ++k) s += a[k * 4 + j] * b[i * 4 + k]; r[i * 4 + j] = s; }
  return r;
}
function invert(m) {
  const [a00, a01, a02, a03, a10, a11, a12, a13, a20, a21, a22, a23, a30, a31, a32, a33] = m;
  const b00 = a00 * a11 - a01 * a10, b01 = a00 * a12 - a02 * a10, b02 = a00 * a13 - a03 * a10;
  const b03 = a01 * a12 - a02 * a11, b04 = a01 * a13 - a03 * a11, b05 = a02 * a13 - a03 * a12;
  const b06 = a20 * a31 - a21 * a30, b07 = a20 * a32 - a22 * a30, b08 = a20 * a33 - a23 * a30;
  const b09 = a21 * a32 - a22 * a31, b10 = a21 * a33 - a23 * a31, b11 = a22 * a33 - a23 * a32;
  const d = 1 / (b00 * b11 - b01 * b10 + b02 * b09 + b03 * b08 - b04 * b07 + b05 * b06);
  return [(a11 * b11 - a12 * b10 + a13 * b09) * d, (a02 * b10 - a01 * b11 - a03 * b09) * d, (a31 * b05 - a32 * b04 + a33 * b03) * d, (a22 * b04 - a21 * b05 - a23 * b03) * d,
    (a12 * b08 - a10 * b11 - a13 * b07) * d, (a00 * b11 - a02 * b08 + a03 * b07) * d, (a32 * b02 - a30 * b05 - a33 * b01) * d, (a20 * b05 - a22 * b02 + a23 * b01) * d,
    (a10 * b10 - a11 * b08 + a13 * b06) * d, (a01 * b08 - a00 * b10 - a03 * b06) * d, (a30 * b04 - a31 * b02 + a33 * b00) * d, (a21 * b02 - a20 * b04 - a23 * b00) * d,
    (a11 * b07 - a10 * b09 - a12 * b06) * d, (a00 * b09 - a01 * b07 + a02 * b06) * d, (a31 * b01 - a30 * b03 - a32 * b00) * d, (a20 * b03 - a21 * b01 + a22 * b00) * d];
}

// ---- show timeline --------------------------------------------------------
// Real show time: rest on each figure, then fly. Played SPEEDUP times faster.
const SPEEDUP = 4;
let meta, timeline = [], total = 0;
function buildTimeline() {
  timeline = []; total = 0;
  meta.figures.forEach((f, k) => {
    const hold = k === 0 || k === meta.figures.length - 1 ? meta.hold / 2 : meta.hold;
    timeline.push({kind: 'hold', k, start: total, length: hold}); total += hold;
    const tr = meta.transitions[k];
    if (tr) { timeline.push({kind: 'fly', k, start: total, length: tr.duration}); total += tr.duration; }
  });
}
function at(s) {
  s = clamp(s, 0, total);
  const seg = timeline.find((g) => s < g.start + g.length) || timeline[timeline.length - 1];
  if (seg.kind === 'hold') return {k0: seg.k, k1: seg.k, t: 0, figure: seg.k, seg};
  // All drones share the same smooth timing: same straight paths, gentle starts and stops.
  const t = smooth(clamp((s - seg.start) / seg.length, 0, 1));
  return {k0: seg.k, k1: seg.k + 1, t, figure: t < .5 ? seg.k : seg.k + 1, seg};
}

// ---- state and camera -----------------------------------------------------
// The audience stands on a hill by the lake, 25 m above the water.
const VIEWS = {audience: {yaw: 0, pitch: -.078, dist: 700}, above: {yaw: .6, pitch: .55, dist: 760}};
const TARGET = [0, 80, 0];
const camera = {...VIEWS.audience, vyaw: 0, vpitch: 0, goal: {...VIEWS.audience}};
const state = {s: 0, trails: false, paths: false, spin: !reduced};
let renderer = null, playing = false, last = 0, dirty = true, idleSince = -1e9, paths = 0, trails = 0, clockTime = 0;
const minPitch = () => Math.asin(clamp((1.6 - TARGET[1]) / camera.goal.dist, -1, 1));

function setS(s) { state.s = clamp(s, 0, total); dirty = true; display(); }
function setPlaying(v) { playing = v; last = 0; $('play-label').textContent = v ? 'Pause' : 'Play'; $('play-icon').textContent = v ? 'Ⅱ' : '▶'; }
function toggle(id, key) { state[key] = !state[key]; dirty = true; $(id).classList.toggle('on', state[key]); $(id).setAttribute('aria-pressed', String(state[key])); }
function setView(name) {
  Object.assign(camera.goal, VIEWS[name]);
  camera.goal.yaw = VIEWS[name].yaw + 2 * Math.PI * Math.round((camera.yaw - VIEWS[name].yaw) / (2 * Math.PI));
  camera.vyaw = camera.vpitch = 0; dirty = true;
  for (const v of Object.keys(VIEWS)) $(v).classList.toggle('on', v === name);
}
const fmtTime = (s) => `${Math.floor(s / 60)}:${String(Math.floor(s % 60)).padStart(2, '0')}`;

function separation(p) {
  if (p.k0 === p.k1) return meta.figures[p.k0].spacing;
  const sep = meta.transitions[p.k0].separation, x = p.t * (sep.length - 1), i = Math.min(Math.floor(x), sep.length - 2);
  return sep[i] + (sep[i + 1] - sep[i]) * (x - i);
}
function display() {
  if (!meta) return;
  const p = at(state.s), f = meta.figures[p.figure];
  $('progress').value = Math.round(state.s / total * 10000);
  $('progress').style.setProperty('--progress', `${state.s / total * 100}%`);
  $('figure-index').textContent = String(p.figure + 1).padStart(2, '0');
  $('figure-name').textContent = p.k0 === p.k1 ? f.name : `${meta.figures[p.k0].name} → ${meta.figures[p.k1].name}`;
  $('figure-sub').textContent = p.k0 === p.k1 ? f.subtitle : `${Math.round(p.t * 100)} % OF THE FLIGHT`;
  const d = separation(p);
  $('closest').textContent = d.toFixed(2);
  $('clock').textContent = fmtTime(state.s);
  $('meter').style.width = `${clamp(d / meta.spacing, 0, 1) * 100}%`;
  for (const [k, b] of [...$('chapters').children].entries()) b.classList.toggle('on', k === p.figure);
  // The title steps aside while the drones fly.
  document.querySelector('.intro').style.opacity = p.seg.kind === 'hold' && (p.k0 === 0 || p.k0 === meta.figures.length - 1) ? '1' : '0';
}

// ---- interaction ----------------------------------------------------------
const sky = $('sky'), pointers = new Map();
let pinch = 0;
const interacted = () => { idleSince = performance.now(); };
const zoomBy = (f) => { camera.goal.dist = clamp(camera.goal.dist / f, 120, 2200); camera.goal.pitch = Math.max(camera.goal.pitch, minPitch()); dirty = true; interacted(); };
sky.addEventListener('pointerdown', (e) => {
  sky.setPointerCapture(e.pointerId); pointers.set(e.pointerId, {x: e.clientX, y: e.clientY}); camera.vyaw = camera.vpitch = 0; interacted();
  if (pointers.size === 2) { const [a, b] = [...pointers.values()]; pinch = Math.hypot(a.x - b.x, a.y - b.y); }
});
sky.addEventListener('pointermove', (e) => {
  const p = pointers.get(e.pointerId); if (!p) return;
  const dx = e.clientX - p.x, dy = e.clientY - p.y; p.x = e.clientX; p.y = e.clientY;
  if (pointers.size === 1) {
    const k = 2.6 / Math.max(innerHeight, 1);
    camera.goal.yaw -= dx * k; camera.goal.pitch = clamp(camera.goal.pitch + dy * k, minPitch(), 1.45);
    camera.vyaw = -dx * k * 60; camera.vpitch = dy * k * 60;
  } else if (pointers.size === 2) {
    const [a, b] = [...pointers.values()], d = Math.hypot(a.x - b.x, a.y - b.y);
    if (pinch > 0) zoomBy(d / pinch); pinch = d;
  }
  for (const v of Object.keys(VIEWS)) $(v).classList.remove('on');
  interacted(); dirty = true;
});
const release = (e) => { pointers.delete(e.pointerId); pinch = 0; if (pointers.size) camera.vyaw = camera.vpitch = 0; };
sky.addEventListener('pointerup', release); sky.addEventListener('pointercancel', release);
sky.addEventListener('wheel', (e) => { e.preventDefault(); zoomBy(Math.exp(-(e.deltaMode === 1 ? e.deltaY * 16 : e.deltaY) * .0012)); }, {passive: false});
sky.addEventListener('dblclick', () => setView('audience'));
$('progress').addEventListener('input', (e) => { setPlaying(false); setS(e.target.value / 10000 * total); });
$('play').onclick = () => { if (!playing && state.s >= total) setS(0); setPlaying(!playing); };
$('trails').onclick = () => toggle('trails', 'trails');
$('paths').onclick = () => toggle('paths', 'paths');
$('spin').onclick = () => toggle('spin', 'spin');
$('audience').onclick = () => setView('audience');
$('above').onclick = () => setView('above');
$('about').onclick = () => { $('details').showModal(); setPlaying(false); };
$('close').onclick = () => $('details').close();
$('details').addEventListener('click', (e) => {
  const r = $('details').getBoundingClientRect();
  if (e.target === $('details') && (e.clientX < r.left || e.clientX > r.right || e.clientY < r.top || e.clientY > r.bottom)) $('details').close();
});
addEventListener('keydown', (e) => {
  if (!renderer || $('details').open || (e.target instanceof HTMLInputElement && e.key.startsWith('Arrow'))) return;
  if (e.key === ' ' && !(e.target instanceof HTMLButtonElement)) { e.preventDefault(); $('play').click(); }
  else if (e.key === 'ArrowRight') { setPlaying(false); setS(state.s + 2); }
  else if (e.key === 'ArrowLeft') { setPlaying(false); setS(state.s - 2); }
  else if (e.key === '+' || e.key === '=') zoomBy(1.25);
  else if (e.key === '-') zoomBy(1 / 1.25);
  else if (e.key === 'l') $('trails').click();
});
addEventListener('resize', () => { dirty = true; });
document.addEventListener('visibilitychange', () => { last = 0; });

// ---- frame ----------------------------------------------------------------
function cameraMatrices(w, h) {
  const aspect = w / h, fovy = 46 * Math.PI / 180;
  // Narrow screens step back to keep the widest figure in view.
  const dist = camera.dist / Math.min(1, aspect * .62 + .38);
  const {yaw, pitch} = camera;
  const eye = [TARGET[0] + dist * Math.sin(yaw) * Math.cos(pitch), Math.max(1.2, TARGET[1] + dist * Math.sin(pitch)), TARGET[2] + dist * Math.cos(yaw) * Math.cos(pitch)];
  const viewProj = multiply(perspective(fovy, aspect, 1, 6000), lookAt(eye, TARGET));
  return {viewProj: new Float32Array(viewProj), invViewProj: new Float32Array(invert(viewProj)), eye: new Float32Array(eye), pixelScale: h / (2 * Math.tan(fovy / 2))};
}

function step(now) {
  const dt = last ? Math.min((now - last) / 1000, .1) : 0;
  last = now;
  if (!document.hidden) clockTime += dt;
  if (playing && !document.hidden) {
    setS(state.s + dt * SPEEDUP);
    if (state.s >= total) setS(0);
  }
  const g = camera.goal;
  if (!pointers.size) {
    g.yaw += camera.vyaw * dt; g.pitch = clamp(g.pitch + camera.vpitch * dt, minPitch(), 1.45);
    const decay = Math.exp(-dt * 3.5); camera.vyaw *= decay; camera.vpitch *= decay;
    if (state.spin && now - idleSince > 3000) g.yaw += .03 * dt;
  }
  const k = 1 - Math.exp(-dt * 8);
  for (const key of ['yaw', 'pitch', 'dist']) { const d = g[key] - camera[key]; if (Math.abs(d) > 1e-4) { camera[key] += d * (dt ? k : 1); dirty = true; } }
  paths += (Number(state.paths) - paths) * (1 - Math.exp(-dt * 6));
  trails = state.trails ? 1 : 0;
  if (renderer && !document.hidden) render(dt);
  requestAnimationFrame(step);
}

function render(dt = 1 / 60) {
  const dpr = Math.min(devicePixelRatio || 1, 2);
  const w = Math.max(1, Math.round(sky.clientWidth * dpr)), h = Math.max(1, Math.round(sky.clientHeight * dpr));
  renderer.resize(w, h);
  const p = at(state.s);
  renderer.draw(cameraMatrices(w, h), {
    k0: p.k0, k1: p.k1, t: p.t, time: reduced ? 0 : clockTime, wave: reduced ? 0 : 1,
    paths, trails, decay: Math.exp(-dt / .7), gain: 2.8, exposure: .9,
  });
  dirty = false;
}

// ---- data -----------------------------------------------------------------
function fail(message) {
  setPlaying(false); $('loading').hidden = false; $('loading').classList.add('error'); $('loadtext').textContent = message; console.error(message);
}
sky.addEventListener('webglcontextlost', (e) => { e.preventDefault(); renderer = null; fail('The graphics context was lost. Reload the page to continue.'); });

async function bytesOf(url) {
  const r = await fetch(url);
  if (!r.ok) throw new Error(`Cannot load ${url} (${r.status})`);
  const bytes = new Uint8Array(await r.arrayBuffer());
  if (bytes[0] !== 0x1f || bytes[1] !== 0x8b) return bytes;
  if (typeof DecompressionStream === 'undefined') throw new Error('This browser cannot decompress the data');
  return new Uint8Array(await new Response(new Blob([bytes]).stream().pipeThrough(new DecompressionStream('gzip'))).arrayBuffer());
}

async function load() {
  const r = await fetch('show.json');
  if (!r.ok) throw new Error('Cannot load the description of the show');
  meta = await r.json();
  const n = meta.n, K = meta.figures.length;
  const bytes = await bytesOf('show.bin.gz');
  if (bytes.byteLength !== K * n * 15) throw new Error('The show data has the wrong size');
  if (crypto.subtle) {
    const hex = Array.from(new Uint8Array(await crypto.subtle.digest('SHA-256', bytes)), (v) => v.toString(16).padStart(2, '0')).join('');
    if (hex !== meta.data_sha256) throw new Error('The show data does not match its checksum');
  }
  const positions = new Float32Array(bytes.buffer.slice(bytes.byteOffset, bytes.byteOffset + 12 * K * n));
  const colors = bytes.subarray(12 * K * n);
  renderer = createRenderer(sky, positions, colors, n, K);
  buildTimeline();

  const fmt = (x) => x.toLocaleString('en-US');
  $('count').textContent = fmt(n);
  $('bound').textContent = (meta.spacing / Math.SQRT2).toFixed(2);
  $('meter-bound').style.left = `${100 / Math.SQRT2}%`;
  $('d-spacing').textContent = `${meta.spacing} m`;
  $('d-speed').textContent = `${meta.speed} m/s`;
  const solve = meta.transitions.reduce((s, t) => s + t.solve_seconds, 0);
  const closest = Math.min(...meta.transitions.map((t) => Math.min(...t.separation)));
  $('readout').textContent = `${fmt(n)} drones · ${meta.transitions.length} optimal assignments in ${solve.toFixed(1)} s · closest pair in flight ${closest.toFixed(2)} m · show ${fmtTime(total)}, played ×${SPEEDUP}`;
  $('solve-note').textContent = `deblais ${meta.deblais} solved the ${meta.transitions.length} assignments of ${fmt(n)} drones in ${solve.toFixed(1)} s in total, all optimal. `
    + `Over the whole show the closest two drones ever come is ${closest.toFixed(2)} m, measured over every pair at 41 times of every flight; the guarantee is ${(meta.spacing / Math.SQRT2).toFixed(2)} m.`;
  for (const seg of timeline.filter((g) => g.kind === 'hold')) {
    const b = document.createElement('button');
    b.textContent = meta.figures[seg.k].name.toUpperCase();
    b.style.left = `${seg.start / total * 100}%`;
    b.onclick = () => { setS(seg.start + .01); };
    $('chapters').appendChild(b);
  }
  $('loading').hidden = true; $('play').disabled = $('progress').disabled = false;

  if (params.get('view') in VIEWS) { setView(params.get('view')); Object.assign(camera, camera.goal); }
  if (still && state.spin) toggle('spin', 'spin');
  if (params.has('trails')) toggle('trails', 'trails');
  if (params.has('paths')) { toggle('paths', 'paths'); paths = 1; }
  if (params.has('s')) setS(+params.get('s') || 0);
  else if (!reduced && !still) setPlaying(true);
  display();
  window.demo = {
    meta, timeline, total, camera, state,
    set({s = state.s, view, yaw, pitch, dist, paths: ps, trails: tr, time} = {}) {
      setPlaying(false); state.spin = false;
      if (view) { setView(view); }
      for (const [k, v] of Object.entries({yaw, pitch, dist})) if (v !== undefined) camera.goal[k] = v;
      Object.assign(camera, {yaw: camera.goal.yaw, pitch: camera.goal.pitch, dist: camera.goal.dist});
      if (ps !== undefined) { state.paths = ps; paths = Number(ps); }
      if (tr !== undefined) state.trails = tr;
      if (time !== undefined) clockTime = time;
      setS(s); render();
      return renderer.gl.getError();
    },
    // Long exposure needs several frames: advance the show by steps.
    expose(s0, s1, frames = 40) { for (let i = 0; i <= frames; ++i) { setS(s0 + (s1 - s0) * i / frames); render(1 / 60); } return renderer.gl.getError(); },
  };
}

requestAnimationFrame(step);
load().catch((e) => fail(e.message));

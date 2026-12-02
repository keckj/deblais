// SPDX-License-Identifier: MIT OR Apache-2.0
// WebGL 2 renderer for one million transported 3D particles.
//
// Every frame draws every pair at p = (1 - t) x_i + t y_sigma(i), the
// displacement interpolation of the optimal assignment. Particles are
// accumulated additively in a float buffer, so the picture is a density of
// light; a bloom and a tone map turn it into an image.

const QUAD = `#version 300 es
out vec2 uv;
void main(){
  vec2 p=vec2(float((gl_VertexID<<1)&2),float(gl_VertexID&2));
  uv=p; gl_Position=vec4(p*2.-1.,0.,1.);
}`;

// Each particle carries the same light whatever its distance: on screen a
// sprite covers size^2 pixels, so its brightness per pixel is constant once it
// is larger than the minimum sprite. Surface brightness then does not change
// with zoom or with the resolution of the screen.
const POINT_VS = `#version 300 es
precision highp float;
layout(location=0) in vec3 source;
layout(location=1) in vec3 target;
layout(location=2) in vec3 sourceColor;
layout(location=3) in vec3 targetColor;
uniform mat4 viewProj;
uniform vec3 lo, span;
uniform float t, colorT, pixelRadius, minSize;
out vec3 color;
out float weight;
void main(){
  vec3 p=lo+span*mix(source,target,t);
  gl_Position=viewProj*vec4(p,1.);
  float size=pixelRadius/gl_Position.w;
  float s=max(size,minSize);
  gl_PointSize=s;
  weight=(size*size)/(s*s);
  vec3 a=pow(sourceColor,vec3(2.2)), b=pow(targetColor,vec3(2.2));
  color=mix(a,b,colorT);
}`;

const POINT_FS = `#version 300 es
precision highp float;
in vec3 color;
in float weight;
uniform float gain;
out vec4 light;
void main(){
  vec2 d=gl_PointCoord*2.-1.;
  float r=dot(d,d);
  if(r>1.)discard;
  light=vec4(color*(weight*gain*exp(-3.*r)),1.);
}`;

// A sample of the straight paths, drawn from the start to the current point.
const PATH_VS = `#version 300 es
precision highp float;
layout(location=0) in vec3 source;
layout(location=1) in vec3 target;
layout(location=2) in vec3 sourceColor;
layout(location=3) in vec3 targetColor;
uniform mat4 viewProj;
uniform vec3 lo, span;
uniform float t, colorT;
out vec3 color;
void main(){
  float s=gl_VertexID==0?0.:t;
  gl_Position=viewProj*vec4(lo+span*mix(source,target,s),1.);
  color=mix(pow(sourceColor,vec3(2.2)),pow(targetColor,vec3(2.2)),gl_VertexID==0?0.:colorT);
}`;

const PATH_FS = `#version 300 es
precision highp float;
in vec3 color;
uniform float gain;
out vec4 light;
void main(){ light=vec4(color*gain,1.); }`;

// The dark globe hides the lights of the far side of the Earth. It is not a
// particle: it collapses during the first percents of the journey.
const GLOBE_FS = `#version 300 es
precision highp float;
in vec2 uv;
uniform mat4 invViewProj, viewProj;
uniform vec3 eye;
uniform float radius, fade;
out vec4 light;
void main(){
  vec4 far=invViewProj*vec4(uv*2.-1.,1.,1.);
  vec3 dir=normalize(far.xyz/far.w-eye);
  float b=dot(eye,dir), c=dot(eye,eye)-radius*radius, h=b*b-c;
  float closest=length(eye-dir*b);
  if(h<0.||radius<=0.){
    // Atmosphere: a thin blue limb around the globe.
    float halo=radius>0.?exp(-max(closest-radius,0.)/(.018*radius/.34)):0.;
    light=vec4(vec3(.10,.24,.55)*halo*.10*fade,1.);
    gl_FragDepth=1.;
    return;
  }
  vec3 hit=eye+dir*(-b-sqrt(h));
  vec3 n=normalize(hit);
  float rim=pow(1.-max(dot(n,-dir),0.),3.);
  vec3 ocean=vec3(.0012,.0022,.0055)+vec3(.10,.24,.55)*rim*.12;
  light=vec4(ocean*fade,1.);
  vec4 clip=viewProj*vec4(hit,1.);
  gl_FragDepth=clip.z/clip.w*.5+.5;
}`;

const DOWN_FS = `#version 300 es
precision highp float;
in vec2 uv;
uniform sampler2D field;
uniform vec2 texel;
out vec4 light;
void main(){
  // 4 bilinear taps: a 4x4 box, enough before the Gaussian blur.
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
  // 17-tap Gaussian folded into 9 bilinear fetches.
  const float w[5]=float[5](.1964825501,.2969069647,.0944703979,.0103813624,.0004040);
  const float o[5]=float[5](0.,1.4117647,3.2941176,5.1764706,7.0588235);
  vec3 c=texture(field,uv).rgb*w[0];
  for(int i=1;i<5;i++){
    c+=texture(field,uv+direction*o[i]).rgb*w[i];
    c+=texture(field,uv-direction*o[i]).rgb*w[i];
  }
  light=vec4(c,1.);
}`;

const COMPOSE_FS = `#version 300 es
precision highp float;
in vec2 uv;
uniform sampler2D field, bloomA, bloomB;
uniform float exposure;
uniform vec2 aspect, center;
out vec4 pixel;
vec3 aces(vec3 x){ return clamp((x*(2.51*x+.03))/(x*(2.43*x+.59)+.14),0.,1.); }
void main(){
  vec3 c=texture(field,uv).rgb+texture(bloomA,uv).rgb*.30+texture(bloomB,uv).rgb*.22;
  vec2 q=(uv-center)*aspect;
  vec3 space=mix(vec3(.0016,.0022,.0045),vec3(.0002,.0003,.0006),smoothstep(.0,.9,length(q)));
  vec3 color=aces(c*exposure)+space;
  pixel=vec4(pow(color,vec3(1./2.2)),1.);
}`;

export function createRenderer(canvas, data, meta) {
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
    gl.attachShader(p, compile(gl.VERTEX_SHADER, vs));
    gl.attachShader(p, compile(gl.FRAGMENT_SHADER, fs));
    gl.linkProgram(p);
    if (!gl.getProgramParameter(p, gl.LINK_STATUS)) throw new Error(gl.getProgramInfoLog(p));
    const u = {};
    const count = gl.getProgramParameter(p, gl.ACTIVE_UNIFORMS);
    for (let i = 0; i < count; ++i) {
      const name = gl.getActiveUniform(p, i).name.replace(/\[0\]$/, '');
      u[name] = gl.getUniformLocation(p, name);
    }
    return {p, u};
  };
  const P = {
    point: program(POINT_VS, POINT_FS), path: program(PATH_VS, PATH_FS),
    globe: program(QUAD, GLOBE_FS), down: program(QUAD, DOWN_FS),
    blur: program(QUAD, BLUR_FS), compose: program(QUAD, COMPOSE_FS),
  };

  // Interleave to aligned 16-byte records: source xyz_, target xyz_ (uint16),
  // then source rgb_, target rgb_ (uint8) in a second buffer.
  const n = meta.n;
  const q = new Uint16Array(data.buffer, data.byteOffset, 6 * n);
  const c = new Uint8Array(data.buffer, data.byteOffset + 12 * n, 6 * n);
  const positions = new Uint16Array(8 * n), colors = new Uint8Array(8 * n);
  for (let i = 0; i < n; ++i) {
    const o = 8 * i, a = 3 * i, b = 3 * (n + i);
    positions[o] = q[a]; positions[o + 1] = q[a + 1]; positions[o + 2] = q[a + 2];
    positions[o + 4] = q[b]; positions[o + 5] = q[b + 1]; positions[o + 6] = q[b + 2];
    colors[o] = c[a]; colors[o + 1] = c[a + 1]; colors[o + 2] = c[a + 2];
    colors[o + 4] = c[b]; colors[o + 5] = c[b + 1]; colors[o + 6] = c[b + 2];
  }
  const PATH_EVERY = 29, pathCount = Math.floor(n / PATH_EVERY);
  const pathPositions = new Uint16Array(8 * pathCount), pathColors = new Uint8Array(8 * pathCount);
  for (let k = 0; k < pathCount; ++k) {
    const i = k * PATH_EVERY;
    pathPositions.set(positions.subarray(8 * i, 8 * i + 8), 8 * k);
    pathColors.set(colors.subarray(8 * i, 8 * i + 8), 8 * k);
  }
  const vao = (pos, col, divisor) => {
    const v = gl.createVertexArray(); gl.bindVertexArray(v);
    gl.bindBuffer(gl.ARRAY_BUFFER, gl.createBuffer()); gl.bufferData(gl.ARRAY_BUFFER, pos, gl.STATIC_DRAW);
    gl.vertexAttribPointer(0, 3, gl.UNSIGNED_SHORT, true, 16, 0);
    gl.vertexAttribPointer(1, 3, gl.UNSIGNED_SHORT, true, 16, 8);
    gl.bindBuffer(gl.ARRAY_BUFFER, gl.createBuffer()); gl.bufferData(gl.ARRAY_BUFFER, col, gl.STATIC_DRAW);
    gl.vertexAttribPointer(2, 3, gl.UNSIGNED_BYTE, true, 8, 0);
    gl.vertexAttribPointer(3, 3, gl.UNSIGNED_BYTE, true, 8, 4);
    for (let k = 0; k < 4; ++k) { gl.enableVertexAttribArray(k); gl.vertexAttribDivisor(k, divisor); }
    gl.bindVertexArray(null);
    return v;
  };
  const pointVao = vao(positions, colors, 0), pathVao = vao(pathPositions, pathColors, 1);
  const [lo, hi] = meta.display_box;
  const span = hi.map((h, k) => h - lo[k]);

  const half = gl.RGBA16F;
  const target = (w, h, depth) => {
    const tex = gl.createTexture();
    gl.bindTexture(gl.TEXTURE_2D, tex);
    gl.texImage2D(gl.TEXTURE_2D, 0, half, w, h, 0, gl.RGBA, gl.HALF_FLOAT, null);
    for (const [k, v] of [[gl.TEXTURE_MIN_FILTER, gl.LINEAR], [gl.TEXTURE_MAG_FILTER, gl.LINEAR],
                          [gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE], [gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE]])
      gl.texParameteri(gl.TEXTURE_2D, k, v);
    const fbo = gl.createFramebuffer();
    gl.bindFramebuffer(gl.FRAMEBUFFER, fbo);
    gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, tex, 0);
    let rb = null;
    if (depth) {
      rb = gl.createRenderbuffer(); gl.bindRenderbuffer(gl.RENDERBUFFER, rb);
      gl.renderbufferStorage(gl.RENDERBUFFER, gl.DEPTH_COMPONENT24, w, h);
      gl.framebufferRenderbuffer(gl.FRAMEBUFFER, gl.DEPTH_ATTACHMENT, gl.RENDERBUFFER, rb);
    }
    if (gl.checkFramebufferStatus(gl.FRAMEBUFFER) !== gl.FRAMEBUFFER_COMPLETE) throw new Error('Incomplete framebuffer');
    return {tex, fbo, rb, w, h};
  };
  const free = (t) => { if (!t) return; gl.deleteTexture(t.tex); gl.deleteFramebuffer(t.fbo); if (t.rb) gl.deleteRenderbuffer(t.rb); };
  let size = [0, 0], scene, a1, a2, b1, b2;

  function resize(w, h) {
    if (size[0] === w && size[1] === h) return;
    for (const t of [scene, a1, a2, b1, b2]) free(t);
    canvas.width = w; canvas.height = h; size = [w, h];
    const hw = Math.max(1, w >> 1), hh = Math.max(1, h >> 1), qw = Math.max(1, w >> 3), qh = Math.max(1, h >> 3);
    scene = target(w, h, true);
    a1 = target(hw, hh); a2 = target(hw, hh); b1 = target(qw, qh); b2 = target(qw, qh);
  }

  const quad = (prog, fbo, w, h) => { gl.bindFramebuffer(gl.FRAMEBUFFER, fbo); gl.viewport(0, 0, w, h); gl.useProgram(prog.p); gl.drawArrays(gl.TRIANGLES, 0, 3); };
  const bind = (unit, tex, loc) => { gl.activeTexture(gl.TEXTURE0 + unit); gl.bindTexture(gl.TEXTURE_2D, tex); gl.uniform1i(loc, unit); };
  function blur(src, tmp, w, h) {
    gl.useProgram(P.blur.p);
    bind(0, src.tex, P.blur.u.field); gl.uniform2f(P.blur.u.direction, 1 / w, 0); quad(P.blur, tmp.fbo, w, h);
    bind(0, tmp.tex, P.blur.u.field); gl.uniform2f(P.blur.u.direction, 0, 1 / h); quad(P.blur, src.fbo, w, h);
  }

  // camera = {viewProj, invViewProj, eye, pixelScale}; view = {t, colorT, paths, globe}
  function draw(camera, view) {
    const [w, h] = size;
    gl.bindFramebuffer(gl.FRAMEBUFFER, scene.fbo); gl.viewport(0, 0, w, h);
    gl.clearColor(0, 0, 0, 1); gl.clearDepth(1); gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);

    // Globe: writes its depth, so it hides the lights behind it.
    gl.enable(gl.DEPTH_TEST); gl.depthFunc(gl.ALWAYS); gl.depthMask(true);
    gl.useProgram(P.globe.p);
    gl.uniformMatrix4fv(P.globe.u.invViewProj, false, camera.invViewProj);
    gl.uniformMatrix4fv(P.globe.u.viewProj, false, camera.viewProj);
    gl.uniform3fv(P.globe.u.eye, camera.eye);
    gl.uniform1f(P.globe.u.radius, view.globe * .336);
    gl.uniform1f(P.globe.u.fade, view.globe);
    gl.drawArrays(gl.TRIANGLES, 0, 3);

    gl.depthFunc(gl.LESS); gl.depthMask(false);
    gl.enable(gl.BLEND); gl.blendFunc(gl.ONE, gl.ONE);
    if (view.paths > 0 && view.t > 0) {
      gl.useProgram(P.path.p); gl.bindVertexArray(pathVao);
      gl.uniformMatrix4fv(P.path.u.viewProj, false, camera.viewProj);
      gl.uniform3fv(P.path.u.lo, lo); gl.uniform3fv(P.path.u.span, span);
      gl.uniform1f(P.path.u.t, view.t); gl.uniform1f(P.path.u.colorT, view.colorT);
      gl.uniform1f(P.path.u.gain, .045 * view.paths);
      gl.drawArraysInstanced(gl.LINES, 0, 2, pathCount);
    }
    gl.useProgram(P.point.p); gl.bindVertexArray(pointVao);
    gl.uniformMatrix4fv(P.point.u.viewProj, false, camera.viewProj);
    gl.uniform3fv(P.point.u.lo, lo); gl.uniform3fv(P.point.u.span, span);
    gl.uniform1f(P.point.u.t, view.t); gl.uniform1f(P.point.u.colorT, view.colorT);
    // A particle has a radius of 4.5e-4 in the units of the scene.
    gl.uniform1f(P.point.u.pixelRadius, 2 * 4.5e-4 * camera.pixelScale);
    gl.uniform1f(P.point.u.minSize, 2.2);
    gl.uniform1f(P.point.u.gain, view.gain);
    gl.drawArrays(gl.POINTS, 0, n);
    gl.bindVertexArray(null);
    gl.disable(gl.BLEND); gl.disable(gl.DEPTH_TEST); gl.depthMask(true);

    // Bloom at 1/2 and 1/8 of the resolution.
    gl.useProgram(P.down.p);
    bind(0, scene.tex, P.down.u.field); gl.uniform2f(P.down.u.texel, .5 / w, .5 / h); quad(P.down, a1.fbo, a1.w, a1.h);
    blur(a1, a2, a1.w, a1.h);
    gl.useProgram(P.down.p);
    bind(0, a1.tex, P.down.u.field); gl.uniform2f(P.down.u.texel, 1.5 / a1.w, 1.5 / a1.h); quad(P.down, b1.fbo, b1.w, b1.h);
    blur(b1, b2, b1.w, b1.h);

    gl.useProgram(P.compose.p);
    bind(0, scene.tex, P.compose.u.field); bind(1, a1.tex, P.compose.u.bloomA); bind(2, b1.tex, P.compose.u.bloomB);
    gl.uniform1f(P.compose.u.exposure, view.exposure);
    gl.uniform2f(P.compose.u.aspect, w / Math.max(w, h), h / Math.max(w, h));
    gl.uniform2f(P.compose.u.center, .5 + camera.shift[0] / 2, .5 + camera.shift[1] / 2);
    quad(P.compose, null, w, h);
  }

  return {draw, resize, gl, pathCount};
}

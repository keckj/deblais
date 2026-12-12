// Leaving the concert: draws plans precomputed by examples/concert_exit.py. Nothing is solved here.
const $ = id => document.getElementById(id);
const fmt = v => Math.round(v).toLocaleString('en-US');
const HUE = ['#338ced', '#e76624', '#00a888', '#d28e05', '#e24d8b', '#0aac23', '#9887ef', '#eb6263'];
const HOT = '#ff5fd2';
const LEVELS = [0.3, 0.52, 0.76, 1];   // opacity of a particle, by the share of the person it carries
const SPEED = 0.2;                     // km walked per second of animation
const LEAD = 1.1, HOLD = 2.4;          // seconds before the walk and after the last arrival
const TEXT = {
  TV: ['All or nothing.', 'A person rides whole or walks home, and nobody walks farther than the two weights allow. No stop takes a rider more than it has seats.'],
  KL: ['Everybody leaves a little.', 'Each person rides for a share and each stop fills for a share, and the shares fade with the distance instead of stopping at a threshold. A stop in demand runs over its seats, by a percentage.'],
  L2: ['Counted in heads.', 'A stop in demand takes extra riders by the number, whatever its size: several times the seats of a small stop by the doors, and little for a large one.'],
};
const reduced = matchMedia('(prefers-reduced-motion: reduce)').matches;
const query = new URLSearchParams(location.search);

async function bytesOf(url) {
  const r = await fetch(url);
  if (!r.ok) throw new Error(`Cannot load ${url} (${r.status})`);
  const bytes = new Uint8Array(await r.arrayBuffer());
  if (bytes[0] !== 0x1f || bytes[1] !== 0x8b) return bytes;   // the server already inflated it
  if (typeof DecompressionStream === 'undefined') throw new Error('This browser cannot decompress the data');
  return new Uint8Array(await new Response(new Blob([bytes]).stream().pipeThrough(new DecompressionStream('gzip'))).arrayBuffer());
}

let meta, n, m, stops, person, scenes = [], scene = null;
let W = 0, H = 0, dpr = 1, scale = 1, ox = 0, oy = 0;
let px, py, sx, sy, radius;
let walked = 0, clock = 0, playing = false, focus = -1, pinned = -1, last = 0, dirty = true, trail = false;
const arrived = [];
const canvas = { base: $('base'), crowd: $('crowd'), over: $('over') };
const ctx = Object.fromEntries(Object.entries(canvas).map(([k, c]) => [k, c.getContext('2d')]));

function parse(bytes) {
  n = meta.people; stops = meta.stops; m = stops.length;
  const [x0, y0, x1, y1] = meta.extent;
  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  person = new Float32Array(2 * n);
  for (let i = 0; i < n; i++) {
    person[2 * i] = x0 + view.getUint16(4 * i, true) / 65535 * (x1 - x0);
    person[2 * i + 1] = y0 + view.getUint16(4 * i + 2, true) / 65535 * (y1 - y0);
  }
  let offset = 4 * n;
  for (const s of meta.scenarios) {
    const E = s.edges;
    scenes.push({ ...s, count: bytes.subarray(offset, offset + n), target: bytes.subarray(offset + n, offset + n + E),
                  share: bytes.subarray(offset + n + E, offset + n + 2 * E) });
    offset += n + 2 * E;
  }
  if (offset !== bytes.length) throw new Error('The data does not match its description');
}

// Edges of a scenario as particles: who, where to, how far, and what is left standing.
function prepare(s) {
  if (s.src) return s;
  const E = s.edges;
  s.src = new Int32Array(E); s.dist = new Float32Array(E); s.stay = new Float32Array(n); s.total = new Float64Array(m);
  const sizes = new Int32Array(4 * m);
  let e = 0; s.far = 0;
  for (let i = 0; i < n; i++) {
    let left = 255;
    for (let k = 0; k < s.count[i]; k++, e++) {
      const j = s.target[e];
      s.src[e] = i;
      s.dist[e] = Math.hypot(person[2 * i] - stops[j].x, person[2 * i + 1] - stops[j].y);
      if (s.dist[e] > s.far) s.far = s.dist[e];
      s.total[j] += s.share[e];
      left -= s.share[e];
      sizes[4 * j + Math.min(3, s.share[e] >> 6)]++;
    }
    s.stay[i] = Math.max(left, 0) / 255;
  }
  s.bucket = Array.from(sizes, size => new Int32Array(size));
  sizes.fill(0);
  for (e = 0; e < E; e++) { const b = 4 * s.target[e] + Math.min(3, s.share[e] >> 6); s.bucket[b][sizes[b]++] = e; }
  s.far = Math.max(s.far, 0.05);
  s.walk = Math.max(3.5, s.far / SPEED);   // seconds of walking, the short plans slowed down
  return s;
}

function resize() {
  const box = $('stage').getBoundingClientRect();
  if (!box.width || !box.height || !meta) return;
  dpr = Math.min(window.devicePixelRatio || 1, 2);
  W = box.width; H = box.height;
  for (const c of Object.values(canvas)) { c.width = Math.round(W * dpr); c.height = Math.round(H * dpr); }
  for (const c of Object.values(ctx)) c.setTransform(dpr, 0, 0, dpr, 0, 0);
  const [x0, y0, x1, y1] = meta.extent, top = 10, bottom = 62, side = 6;
  scale = Math.min((W - 2 * side) / (x1 - x0), (H - top - bottom) / (y1 - y0));
  ox = W / 2 - scale * (x0 + x1) / 2;
  oy = top + (H - top - bottom) / 2 + scale * (y0 + y1) / 2;
  px = new Float32Array(n); py = new Float32Array(n);
  for (let i = 0; i < n; i++) { px[i] = ox + scale * person[2 * i]; py[i] = oy - scale * person[2 * i + 1]; }
  sx = stops.map(s => ox + scale * s.x); sy = stops.map(s => oy - scale * s.y);
  const k = Math.min(0.6, Math.max(0.3, scale * 0.0016));
  radius = stops.map(s => Math.sqrt(s.seats) * k);
  drawBase();
  dirty = true;
}

function drawBase() {
  const c = ctx.base, a = meta.arena;
  if (!W) return;
  c.clearRect(0, 0, W, H);
  for (let k = 1; k <= 3; k++) {       // distance from the middle of the arena, every 500 m
    c.beginPath(); c.arc(ox, oy, scale * 0.5 * k, 0, 2 * Math.PI);
    c.strokeStyle = '#ffffff12'; c.setLineDash([2, 5]); c.lineWidth = 1; c.stroke();
  }
  c.setLineDash([]);
  const w = scale * a.half_width, h = scale * a.half_height, r = scale * a.radius;
  c.beginPath(); c.roundRect(ox - w, oy - h, 2 * w, 2 * h, r);
  c.fillStyle = '#ffffff06'; c.fill(); c.strokeStyle = '#ffffff30'; c.stroke();
  const stage = a.stage, sw = scale * 0.035, sh = scale * 0.2;
  c.fillStyle = '#ffffff24'; c.fillRect(ox + scale * stage[0] - sw, oy - scale * stage[1] - sh / 2, sw, sh);
  // Scale bar, bottom left.
  const bar = scale * 0.5, bx = Math.max(14, ox + scale * meta.extent[0] + 8), by = H - 76;
  c.strokeStyle = '#7e8795'; c.lineWidth = 1;
  c.beginPath(); c.moveTo(bx, by - 4); c.lineTo(bx, by); c.lineTo(bx + bar, by); c.lineTo(bx + bar, by - 4); c.stroke();
  c.font = '8px Plex, ui-monospace, monospace'; c.textAlign = 'left'; c.fillStyle = '#7e8795';
  c.fillText('500 M', bx, by + 12);
  if (!scene) return;
  // The people who stay, in grey, as faint as the share of them that rides is large.
  const size = dotSize(), half = size / 2;
  c.fillStyle = '#8f96a6';
  for (let level = 0; level < 4; level++) {
    c.globalAlpha = 0.5 * LEVELS[level];
    for (let i = 0; i < n; i++) {
      const stay = scene.stay[i];
      if (stay > 0.02 && Math.min(3, Math.floor(stay * 4)) === level) c.fillRect(px[i] - half, py[i] - half, size, size);
    }
  }
  c.globalAlpha = 1;
}

const dotSize = () => Math.max(1.3, Math.min(2.4, scale / 190));

function drawCrowd() {
  const c = ctx.crowd, s = scene, size = dotSize(), half = size / 2;
  if (trail) {
    c.globalCompositeOperation = 'destination-out'; c.globalAlpha = 1; c.fillStyle = 'rgba(0,0,0,.2)'; c.fillRect(0, 0, W, H);
    c.globalCompositeOperation = 'source-over';
  } else c.clearRect(0, 0, W, H);
  arrived.length = m; arrived.fill(0);
  for (let j = 0; j < m; j++) {
    const dim = focus < 0 || focus === j ? 1 : 0.08, tx = sx[j], ty = sy[j];
    c.fillStyle = HUE[stops[j].hue];
    let here = 0;
    for (let level = 0; level < 4; level++) {
      const list = s.bucket[4 * j + level];
      c.globalAlpha = LEVELS[level] * dim;
      for (let k = 0; k < list.length; k++) {
        const e = list[k], d = s.dist[e];
        if (walked >= d) { here += s.share[e]; continue; }
        const u = walked / d, i = s.src[e];
        c.fillRect(px[i] + (tx - px[i]) * u - half, py[i] + (ty - py[i]) * u - half, size, size);
      }
    }
    arrived[j] = s.total[j] ? s.loads[j] * here / s.total[j] : 0;   // the exact load, by the share that has arrived
  }
  c.globalAlpha = 1;
}

function drawStops() {
  const c = ctx.over, s = scene;
  c.clearRect(0, 0, W, H);
  const few = scale < 230;
  c.textAlign = 'center';
  for (let j = 0; j < m; j++) {
    const stop = stops[j], R = radius[j], dim = focus < 0 || focus === j ? 1 : 0.3, colour = HUE[stop.hue];
    const final = R * Math.sqrt(s.loads[j] / stop.seats), now = R * Math.sqrt(arrived[j] / stop.seats);
    const disc = (r, style, alpha) => { c.beginPath(); c.arc(sx[j], sy[j], r, 0, 2 * Math.PI); c.globalAlpha = alpha * dim; c.fillStyle = style; c.fill(); };
    disc(Math.max(R, final) + 3, '#020308', 0.75 / dim);
    disc(final, s.loads[j] > stop.seats ? HOT : colour, 0.13);                // where the load ends
    if (now > R) disc(now, HOT, 0.85);                                        // riders beyond the seats
    disc(Math.min(now, R), colour, 0.85);
    c.beginPath(); c.arc(sx[j], sy[j], R, 0, 2 * Math.PI);                    // the seats
    c.globalAlpha = dim; c.strokeStyle = colour; c.lineWidth = 1.4; c.stroke();
    if (final > R + 0.7) {
      c.beginPath(); c.arc(sx[j], sy[j], final, 0, 2 * Math.PI);
      c.strokeStyle = HOT; c.lineWidth = 1; c.setLineDash([3, 3]); c.globalAlpha = 0.7 * dim; c.stroke(); c.setLineDash([]);
    }
    if (few && stop.seats < 700 && focus !== j) continue;
    c.globalAlpha = focus === j ? 1 : 0.8 * dim;
    c.font = '9px Plex, ui-monospace, monospace';
    c.fillStyle = focus === j ? '#f2f0f7' : '#aab1bf';
    const y = sy[j] + Math.max(R, final) + 12, label = stop.name.toUpperCase();
    c.lineWidth = 3; c.strokeStyle = '#020308'; c.strokeText(label, sx[j], y);
    c.fillText(label, sx[j], y);
  }
  c.globalAlpha = 1;
}

function describe(j) {
  const stop = stops[j], load = scene.loads[j], ratio = load / stop.seats;
  return `<b>${stop.name}</b>${stop.kind.toUpperCase()} · ${fmt(load)} RIDERS FOR ${fmt(stop.seats)} SEATS · ` +
         (ratio > 1.005 ? `<em>${Math.round(100 * ratio)} %</em>` : `${Math.round(100 * ratio)} %`);
}

function showFocus(j) {
  if (j === focus) return;
  focus = j; dirty = true;
  for (const row of $('stops').children) row.classList.toggle('on', +row.dataset.j === j);
  const tip = $('tip');
  tip.hidden = j < 0;
  if (j < 0) return;
  tip.innerHTML = describe(j);
  const R = Math.max(radius[j], radius[j] * Math.sqrt(scene.loads[j] / stops[j].seats));
  const width = tip.offsetWidth / 2 + 6;
  tip.style.left = `${Math.min(W - width, Math.max(width, sx[j]))}px`;
  tip.style.top = `${Math.max(tip.offsetHeight + 4, sy[j] - R - 8)}px`;
}

function stopAt(event) {
  const box = canvas.over.getBoundingClientRect(), x = event.clientX - box.left, y = event.clientY - box.top;
  let best = -1, gap = Infinity;
  for (let j = 0; j < m; j++) {
    const d = Math.hypot(x - sx[j], y - sy[j]) - Math.max(radius[j], 12);
    if (d < 8 && d < gap) { gap = d; best = j; }
  }
  return best;
}

function buildPanel() {
  $('count').textContent = $('s-people').textContent = $('d-people').textContent = fmt(n);
  $('s-seats').textContent = $('d-seats').textContent = fmt(meta.seats);
  $('d-stops').textContent = m;
  $('d-beyond').textContent = (100 * Math.max(...scenes.map(s => s.beyond_one)) / n).toFixed(1);
  const seconds = scenes.map(s => s.solve_seconds);
  $('solve-note').textContent = `The ${scenes.length} plans of this page, 3 penalties by ${meta.weights.length} weights, took ` +
    `${seconds.reduce((a, b) => a + b, 0).toFixed(1)} s to solve in all, ${Math.max(...seconds).toFixed(2)} s for the slowest, with deblais ${meta.deblais}.`;
  $('readout').textContent = `deblais ${meta.deblais} · ${fmt(n)} × ${m} · ${scenes.length} exact plans`;
  $('weight').max = meta.weights.length - 1;
  $('ticks').innerHTML = meta.weights.map(w => `<span>${w}</span>`).join('');
  const top = Math.max(...stops.map(s => s.seats), ...scenes.flatMap(s => s.loads));
  $('stops').innerHTML = stops.map((s, j) =>
    `<button class="stop" data-j="${j}" style="--top:${top}"><i class="sw" style="background:${HUE[s.hue]}"></i>` +
    `<span class="name">${s.name}</span>` +
    `<span class="track"><i class="fill" style="background:${HUE[s.hue]}"></i><i class="more"></i><i class="tick" style="left:${100 * s.seats / top}%"></i></span>` +
    `<span class="val"><b></b> / ${fmt(s.seats)}</span></button>`).join('');
  for (const row of $('stops').children) {
    const j = +row.dataset.j;
    row.addEventListener('pointerenter', () => showFocus(j));
    row.addEventListener('pointerleave', () => showFocus(pinned));
    row.addEventListener('focus', () => showFocus(j));
    row.addEventListener('blur', () => showFocus(pinned));
  }
  $('stops').dataset.top = top;
}

function select(restart = true) {
  const penalty = document.querySelector('input[name=penalty]:checked').value, k = +$('weight').value;
  scene = prepare(scenes.find(s => s.penalty === penalty && s.weight === meta.weights[k]));
  const w = scene.weight;
  $('weight-value').textContent = w;
  $('weight').style.setProperty('--progress', `${100 * k / (meta.weights.length - 1)}%`);
  $('weight').setAttribute('aria-valuetext', `weight ${w}`);
  [...$('ticks').children].forEach((tick, i) => tick.classList.toggle('on', i === k));
  $('weight-note').textContent = penalty === 'TV' ? `WALK UP TO ${fmt(1000 * Math.sqrt(2 * w))} M` : '';
  const ratios = scene.loads.map((load, j) => load / stops[j].seats), full = ratios.indexOf(Math.max(...ratios));
  const extra = scene.riders < 0.5 ? 'At this weight nobody rides.'
    : penalty === 'TV' ? `Here the longest walk allowed is <b>${fmt(1000 * Math.sqrt(2 * w))} m</b>.`
    : `Fullest now: <b>${stops[full].name}</b>, at <b>${Math.round(100 * ratios[full])} %</b> of its seats.`;
  $('sentence').innerHTML = `<strong>${TEXT[penalty][0]}</strong>${TEXT[penalty][1]} <span>${extra}</span>`;
  $('n-ride').textContent = fmt(scene.riders);
  $('n-walk').textContent = fmt(n - Math.round(scene.riders));  // riders + walk_home = n, rounded alike
  $('n-empty').textContent = fmt(scene.empty_seats);
  $('n-over').textContent = fmt(scene.over_capacity);
  $('n-over').parentElement.classList.toggle('zero', scene.over_capacity < 0.5);
  $('split').style.width = `${100 * scene.riders / n}%`;
  const top = +$('stops').dataset.top;
  for (const row of $('stops').children) {
    const j = +row.dataset.j, load = scene.loads[j], seats = stops[j].seats;
    row.querySelector('.fill').style.width = `${100 * Math.min(load, seats) / top}%`;
    row.querySelector('.more').style.cssText = `left:${100 * seats / top}%;width:${100 * Math.max(load - seats, 0) / top}%`;
    row.querySelector('.val b').textContent = fmt(load);
    row.classList.toggle('overfull', load > 1.005 * seats);
    row.setAttribute('aria-label', `${stops[j].name}, ${stops[j].kind}: ${fmt(load)} riders for ${fmt(seats)} seats`);
  }
  if (restart) { walked = 0; clock = 0; }
  if (focus >= 0) $('tip').innerHTML = describe(focus);
  trail = false;
  drawBase();
  dirty = true;
}

function setPlaying(on) {
  playing = on;
  $('play-icon').textContent = on ? '❚❚' : '▶';
  $('play-label').textContent = on ? 'Pause' : 'Play';
  if (on && walked >= scene.far) { walked = 0; clock = 0; }
  last = 0;
}

function frame(now) {
  requestAnimationFrame(frame);
  if (!scene || !W) return;
  const dt = last ? Math.min((now - last) / 1000, 0.05) : 0;
  last = now;
  if (playing) {
    clock += dt;
    const cycle = LEAD + scene.walk + HOLD;
    if (clock >= cycle) { clock -= cycle; trail = false; }
    walked = Math.min(Math.max(clock - LEAD, 0) / scene.walk, 1) * scene.far;
    dirty = true;
  }
  if (!dirty) return;
  dirty = false;
  drawCrowd();
  drawStops();
  trail = playing && !reduced && walked > 0;
  const progress = $('progress'), value = Math.round(1000 * walked / scene.far);
  if (document.activeElement !== progress || playing) progress.value = value;
  progress.style.setProperty('--progress', `${value / 10}%`);
  progress.setAttribute('aria-valuetext', `${fmt(1000 * walked)} metres walked`);
  $('arrived').textContent = fmt(arrived.reduce((a, b) => a + b, 0));
  $('walked').textContent = `${fmt(1000 * walked)} m`;
}

function wire() {
  for (const input of document.querySelectorAll('input[name=penalty]')) input.addEventListener('change', () => select());
  $('weight').addEventListener('input', () => select());
  $('play').addEventListener('click', () => setPlaying(!playing));
  $('progress').addEventListener('input', () => {
    setPlaying(false); trail = false;
    walked = $('progress').value / 1000 * scene.far; clock = LEAD + walked / scene.far * scene.walk; dirty = true;
  });
  canvas.over.addEventListener('pointermove', event => { if (event.pointerType !== 'touch') showFocus(stopAt(event)); });
  canvas.over.addEventListener('pointerleave', () => showFocus(pinned));
  canvas.over.addEventListener('click', event => { const j = stopAt(event); pinned = j === pinned ? -1 : j; showFocus(pinned); });
  addEventListener('keydown', event => {
    if (event.key === 'Escape') { pinned = -1; showFocus(-1); }
    if (event.key !== ' ' || event.target.closest('button, input, a, dialog')) return;
    event.preventDefault(); setPlaying(!playing);
  });
  $('about').addEventListener('click', () => $('details').showModal());
  $('close').addEventListener('click', () => $('details').close());
  new ResizeObserver(resize).observe($('stage'));
}

async function main() {
  // ?penalty=KL&weight=5&t=0.5&stop=7 opens the page on a plan, a time and a stop.
  for (const input of document.querySelectorAll('input[name=penalty]')) if (input.value === query.get('penalty')) input.checked = true;
  if (query.has('weight')) $('weight').value = query.get('weight');
  meta = await (await fetch('concert.json')).json();
  parse(await bytesOf('concert.bin.gz'));
  buildPanel();
  wire();
  resize();
  select();
  for (const id of ['weight', 'play', 'progress']) $(id).disabled = false;
  $('loading').hidden = true;
  if (query.has('t')) { walked = Math.min(Math.max(+query.get('t') || 0, 0), 1) * scene.far; clock = LEAD + walked / scene.far * scene.walk; }
  else if (!reduced) setPlaying(true);
  if (/^\d+$/.test(query.get('stop') || '') && +query.get('stop') < meta.stops.length) { pinned = +query.get('stop'); showFocus(pinned); }
  requestAnimationFrame(frame);
}

main().catch(error => {
  $('loading').hidden = false;
  $('loading').classList.add('error');
  $('loadtext').textContent = error.message;
});

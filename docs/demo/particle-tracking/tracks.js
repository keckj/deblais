// SPDX-License-Identifier: MIT OR Apache-2.0
// Data of the particle tracking demo, written by examples/particle_tracking.py --demo.
//
// tracks.bin holds, with the detections of every frame sorted by particle:
//   the positions of every frame, two uint16 per detection over meta.span,
//   the particle of every detection, one uint32,
//   then for every pair of frames, both rules and every largest displacement,
//   one int16 per detection of the first frame: the index of the detection it
//   is linked to in the next frame, less its own, or -32768 if it stays alone.

const ALONE = -32768;

export async function bytesOf(url) {
  const r = await fetch(url);
  if (!r.ok) throw new Error(`Cannot load ${url} (${r.status})`);
  const bytes = new Uint8Array(await r.arrayBuffer());
  if (bytes[0] !== 0x1f || bytes[1] !== 0x8b) return bytes;
  if (typeof DecompressionStream === 'undefined') throw new Error('This browser cannot decompress the data');
  return new Uint8Array(await new Response(new Blob([bytes]).stream().pipeThrough(new DecompressionStream('gzip'))).arrayBuffer());
}

export function decode(meta, bytes) {
  const buffer = bytes.byteOffset ? bytes.buffer.slice(bytes.byteOffset, bytes.byteOffset + bytes.byteLength) : bytes.buffer;
  const counts = meta.counts, frames = counts.length, reaches = meta.reaches.length;
  const [low, high] = meta.span;
  let at = 0;
  const positions = counts.map((n) => {
    const q = new Uint16Array(buffer, at, 2 * n), p = new Float32Array(2 * n);
    for (let i = 0; i < 2 * n; i++) p[i] = low + q[i] / 65535 * (high - low);
    at += 4 * n;
    return p;
  });
  const ids = counts.map((n) => { const a = new Uint32Array(buffer, at, n); at += 4 * n; return a; });
  // The same particle in the next frame, or -1: both lists are sorted.
  const truth = [];
  for (let k = 0; k + 1 < frames; k++) {
    const a = ids[k], b = ids[k + 1], same = new Int32Array(a.length).fill(-1);
    for (let i = 0, j = 0; i < a.length && j < b.length;) {
      if (a[i] === b[j]) same[i++] = j++; else if (a[i] < b[j]) i++; else j++;
    }
    truth.push(same);
  }
  const steps = new Int16Array(buffer, at), starts = [];
  for (let k = 0, s = 0; k + 1 < frames; s += 2 * reaches * counts[k++]) starts.push(s);
  if (starts[frames - 2] + 2 * reaches * counts[frames - 2] !== steps.length) throw new Error('The data and its description do not match');

  const cache = new Map();
  // The links of a rule (0 transport, 1 closest pairs first) for a largest
  // displacement: for every pair of frames, the target of each detection, the
  // detections of the next frame that no link reaches, and the pairs of
  // indices of the right, wrong and missed links.
  function links(rule, reach) {
    const key = rule * reaches + reach;
    if (cache.has(key)) return cache.get(key);
    const set = [];
    for (let k = 0; k + 1 < frames; k++) {
      const n = counts[k], from = starts[k] + (rule * reaches + reach) * n, same = truth[k];
      const to = new Int32Array(n), fresh = new Uint8Array(counts[k + 1]).fill(1);
      const right = [], wrong = [], missed = [];
      for (let i = 0; i < n; i++) {
        const d = steps[from + i], j = d === ALONE ? -1 : i + d;
        to[i] = j;
        if (j >= 0) { fresh[j] = 0; (j === same[i] ? right : wrong).push(i, j); }
        if (same[i] >= 0 && same[i] !== j) missed.push(i, same[i]);
      }
      set.push({to, fresh, right: Int32Array.from(right), wrong: Int32Array.from(wrong), missed: Int32Array.from(missed)});
    }
    cache.set(key, set);
    return set;
  }
  return {frames, positions, links};
}

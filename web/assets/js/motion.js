// Moving-letter sequences: exact port of src/signsense/motion.py.
import { toPixels, normalise, palmSize } from './features.js';

export const T = 16;

// one detected frame -> {shape (21x3 normalised), pos [[wx,wy],[ix,iy]] pixels, palm}
export function frameArrays(lm, w, h, mirror) {
  const p = toPixels(lm, w, h);
  if (mirror) for (const q of p) q[0] = w - q[0];
  const shape = normalise(p);
  if (!shape) return null;
  const w0 = p[0];
  const rel = p.map((q) => [q[0] - w0[0], q[1] - w0[1], q[2] - w0[2]]);
  return { shape, pos: [[p[0][0], p[0][1]], [p[8][0], p[8][1]]], palm: palmSize(rel) };
}

const median = (a) => { const s = [...a].sort((x, y) => x - y); const n = s.length; return n % 2 ? s[(n - 1) / 2] : (s[n / 2 - 1] + s[n / 2]) / 2; };

// frames: array of frameArrays results -> T x 67 (Float32Array rows)
export function sequenceFeatures(frames, T_ = T) {
  const n = frames.length;
  const S = frames.map((f) => f.shape.flat());
  const scale = median(frames.map((f) => f.palm)) || 1;
  const R = frames.map((f) => [
    (f.pos[0][0] - frames[0].pos[0][0]) / scale, (f.pos[0][1] - frames[0].pos[0][1]) / scale,
    (f.pos[1][0] - frames[0].pos[1][0]) / scale, (f.pos[1][1] - frames[0].pos[1][1]) / scale]);
  const out = [];
  for (let k = 0; k < T_; k++) {
    const idx = T_ === 1 ? 0 : (k * (n - 1)) / (T_ - 1);
    const lo = Math.floor(idx), hi = Math.min(lo + 1, n - 1), fr = idx - lo;
    const row = new Float32Array(67);
    for (let j = 0; j < 63; j++) row[j] = S[lo][j] * (1 - fr) + S[hi][j] * fr;
    for (let j = 0; j < 4; j++) row[63 + j] = R[lo][j] * (1 - fr) + R[hi][j] * fr;
    out.push(row);
  }
  return out;
}

// T x 67 -> flat vector (sequence + mean/std/min/max per feature + 2 path lengths), like motion.flat_features
export function flatFeatures(seq) {
  const Tn = seq.length, D = seq[0].length, f = [];
  for (const r of seq) for (let j = 0; j < D; j++) f.push(r[j]);
  const mean = new Array(D).fill(0), sd = new Array(D).fill(0), mn = new Array(D).fill(Infinity), mx = new Array(D).fill(-Infinity);
  for (const r of seq) for (let j = 0; j < D; j++) { mean[j] += r[j] / Tn; mn[j] = Math.min(mn[j], r[j]); mx[j] = Math.max(mx[j], r[j]); }
  for (const r of seq) for (let j = 0; j < D; j++) sd[j] += (r[j] - mean[j]) ** 2 / Tn;
  f.push(...mean, ...sd.map(Math.sqrt), ...mn, ...mx);
  let p1 = 0, p2 = 0;
  for (let k = 1; k < Tn; k++) {
    p1 += Math.hypot(seq[k][63] - seq[k - 1][63], seq[k][64] - seq[k - 1][64]);
    p2 += Math.hypot(seq[k][65] - seq[k - 1][65], seq[k][66] - seq[k - 1][66]);
  }
  f.push(p1, p2);
  return Float32Array.from(f);
}

// movement between two frames, in palm sizes (largest of wrist and index tip)
export function speed(prev, cur) {
  const d0 = Math.hypot(cur.pos[0][0] - prev.pos[0][0], cur.pos[0][1] - prev.pos[0][1]);
  const d1 = Math.hypot(cur.pos[1][0] - prev.pos[1][0], cur.pos[1][1] - prev.pos[1][1]);
  return Math.max(d0, d1) / Math.max(cur.palm, 1e-6);
}

// Hand-landmark features: exact port of src/signsense/landmarks.py (checked by tools/parity_check.mjs).
// lm: array of 21 {x, y, z} (MediaPipe, normalised to the image); w, h: image size in pixels.

export const N_FEATURES = 98;
const TIPS = [4, 8, 12, 16, 20];
const CHAINS = [[0, 1, 2, 3, 4], [0, 5, 6, 7, 8], [0, 9, 10, 11, 12], [0, 13, 14, 15, 16], [0, 17, 18, 19, 20]];
export const CONNECTIONS = [[0, 1], [1, 2], [2, 3], [3, 4], [0, 5], [5, 6], [6, 7], [7, 8], [5, 9], [9, 10], [10, 11], [11, 12],
  [9, 13], [13, 14], [14, 15], [15, 16], [13, 17], [17, 18], [18, 19], [19, 20], [0, 17]];

export function toPixels(lm, w, h) {
  return lm.map((p) => [p.x * w, p.y * h, p.z * w]);
}

const sub = (a, b) => [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
const dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
const norm3 = (a) => Math.hypot(a[0], a[1], a[2]);
const norm2 = (a) => Math.hypot(a[0], a[1]);

export function palmSize(p) {
  const d = (i, j) => Math.hypot(p[i][0] - p[j][0], p[i][1] - p[j][1]);
  return (d(0, 5) + d(0, 9) + d(0, 17) + d(5, 17)) / 4;
}

// pixel landmarks -> wrist-centred, optionally mirrored, palm-scaled (null if degenerate)
export function normalise(px, mirror = false) {
  const w0 = px[0];
  const p = px.map((q) => [q[0] - w0[0], q[1] - w0[1], q[2] - w0[2]]);
  if (mirror) for (const q of p) q[0] = -q[0];
  const s = palmSize(p);
  if (!(s > 1e-6)) return null;
  return p.map((q) => [q[0] / s, q[1] / s, q[2] / s]);
}

export function features(p) {
  const f = [];
  for (const q of p) f.push(q[0], q[1], q[2]);
  const tips = TIPS.map((i) => p[i]);
  for (let i = 0; i < 5; i++) for (let j = i + 1; j < 5; j++) f.push(norm3(sub(tips[i], tips[j])));
  for (const t of tips) f.push(norm3(t));
  for (const ch of CHAINS) {
    for (let k = 1; k < 4; k++) {
      const u = sub(p[ch[k]], p[ch[k - 1]]), v = sub(p[ch[k + 1]], p[ch[k]]);
      f.push(dot(u, v) / (norm3(u) * norm3(v) + 1e-6));
    }
  }
  const a = sub(p[5], p[0]), b = sub(p[17], p[0]);
  const n = [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
  const nn = norm3(n) + 1e-6;
  f.push(n[0] / nn, n[1] / nn, n[2] / nn);
  const d = [p[9][0] - p[0][0], p[9][1] - p[0][1]];
  const dn = norm2(d) + 1e-6;
  f.push(d[0] / dn, d[1] / dn);
  return Float32Array.from(f);
}

// MediaPipe Tasks labels the real hand on raw (un-mirrored) camera frames; left hands are mirrored so every
// hand looks like a right hand, as in src/signsense/landmarks.py.
export const canonicalMirror = (handedness) => handedness === 'Left';

export function handFeatures(lm, w, h, handedness) {
  const p = normalise(toPixels(lm, w, h), canonicalMirror(handedness));
  return p ? features(p) : null;
}

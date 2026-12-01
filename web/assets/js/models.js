// Tiny inference engines for the exported models (JSON written by pipeline/08_export_web.py).
// No libraries: a few matrix-vector products per frame.

function softmax(z) {
  const m = Math.max(...z); const e = z.map((v) => Math.exp(v - m)); const s = e.reduce((a, b) => a + b, 0);
  return e.map((v) => v / s);
}
const scale = (x, mean, sd) => Array.from(x, (v, i) => (v - mean[i]) / sd[i]);
function dense(x, W, b) { // W: [in][out]
  const out = b.slice();
  for (let i = 0; i < x.length; i++) { const xi = x[i]; if (xi === 0) continue; const Wi = W[i]; for (let j = 0; j < out.length; j++) out[j] += xi * Wi[j]; }
  return out;
}
const relu = (v) => v.map((a) => (a > 0 ? a : 0));
const sigm = (a) => 1 / (1 + Math.exp(-a));

export function loadModel(spec) {
  if (spec.type === 'mlp') {
    return {
      classes: spec.classes,
      predict(x) {
        let h = scale(x, spec.mean, spec.scale);
        spec.layers.forEach((L, k) => { h = dense(h, L.W, L.b); if (k < spec.layers.length - 1) h = relu(h); });
        return softmax(h.map((v) => v / (spec.temperature || 1)));
      },
    };
  }
  if (spec.type === 'logreg') {
    return {
      classes: spec.classes,
      predict(x) { const h = scale(x, spec.mean, spec.scale); return softmax(dense(h, spec.W, spec.b).map((v) => v / (spec.temperature || 1))); },
    };
  }
  if (spec.type === 'gru') { // Keras GRU (reset_after=True), then Dense softmax. seq: array of rows
    const U = spec.units;
    return {
      classes: spec.classes,
      predict(seq) {
        let h = new Array(U).fill(0);
        for (const x of seq) {
          const xz = dense(Array.from(x), spec.kernel, spec.bias_in);      // [3U]: z, r, h
          const hz = dense(h, spec.recurrent, spec.bias_rec);
          const nh = new Array(U);
          for (let j = 0; j < U; j++) {
            const z = sigm(xz[j] + hz[j]), r = sigm(xz[U + j] + hz[U + j]);
            const c = Math.tanh(xz[2 * U + j] + r * hz[2 * U + j]);
            nh[j] = z * h[j] + (1 - z) * c;
          }
          h = nh;
        }
        return softmax(dense(h, spec.W, spec.b));
      },
    };
  }
  throw new Error('unknown model type ' + spec.type);
}

export function argmax(p) { let k = 0; for (let i = 1; i < p.length; i++) if (p[i] > p[k]) k = i; return k; }

// Proves the browser code computes the same features and probabilities as the Python training code.
// Run: node tools/parity_check.mjs
import { readFileSync } from 'node:fs';
import { handFeatures } from '../web/assets/js/features.js';
import { loadModel, argmax } from '../web/assets/js/models.js';

const root = new URL('..', import.meta.url);
const cases = JSON.parse(readFileSync(new URL('tools/parity_cases.json', root))).static;
const model = loadModel(JSON.parse(readFileSync(new URL('web/assets/models/static.json', root))));
let maxF = 0, maxP = 0, same = 0, correct = 0;
for (const c of cases) {
  const lm = c.lm.map(([x, y, z]) => ({ x, y, z }));
  const f = handFeatures(lm, c.w, c.h, c.handedness);
  for (let i = 0; i < f.length; i++) maxF = Math.max(maxF, Math.abs(f[i] - c.features[i]));
  const p = model.predict(f);
  for (let i = 0; i < p.length; i++) maxP = Math.max(maxP, Math.abs(p[i] - c.probs[i]));
  if (argmax(p) === argmax(c.probs)) same++;
  if (model.classes[argmax(p)] === c.label) correct++;
}
console.log(JSON.stringify({ cases: cases.length, max_feature_diff: +maxF.toExponential(2), max_probability_diff: +maxP.toExponential(2),
  same_prediction: `${same}/${cases.length}`, correct: `${correct}/${cases.length}` }));
if (maxF > 1e-3 || same !== cases.length) { console.error('PARITY FAILED'); process.exit(1); }
console.log('PARITY OK');

// Checks the hand-written JavaScript GRU against Keras on real video sequences. Run: node tools/gru_parity.mjs
import { readFileSync } from 'node:fs';
import { loadModel, argmax } from '../web/assets/js/models.js';
const root = new URL('..', import.meta.url);
const spec = JSON.parse(readFileSync(new URL('web/assets/models/dynamic.json', root)));
const m = loadModel(spec); const cases = JSON.parse(readFileSync(new URL('tools/gru_cases.json', root)));
let maxd = 0, same = 0;
for (const c of cases) { const p = m.predict(c.seq); p.forEach((v, i) => { maxd = Math.max(maxd, Math.abs(v - c.probs[i])); }); if (argmax(p) === argmax(c.probs)) same++; }
console.log(JSON.stringify({ cases: cases.length, max_probability_diff: +maxd.toExponential(2), same_prediction: `${same}/${cases.length}` }));
if (maxd > 1e-3 || same !== cases.length) { console.error('GRU PARITY FAILED'); process.exit(1); } else console.log('GRU PARITY OK');

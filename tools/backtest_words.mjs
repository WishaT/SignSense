// End-to-end back-test of the typing pipeline on people the models never saw.
// It builds a virtual 20 frames/s camera stream (640x480) from real test-person hand landmarks:
// held static letters with tremor, fast transitions between letters, real moving-letter videos, hand drops
// between double letters, and the space / delete gestures, and feeds it to the SAME engine the web app runs.
// Run: node tools/backtest_words.mjs   -> reports/backtest_words.json, reports/backtest_words.csv
import { readFileSync, writeFileSync } from 'node:fs';
import { loadModel } from '../web/assets/js/models.js';
import { SignTyper, Lexicon, CHAR } from '../web/assets/js/engine.js';

const root = new URL('..', import.meta.url);
const J = (p) => JSON.parse(readFileSync(new URL(p, root), 'utf8'));
const ARGS = Object.fromEntries(process.argv.slice(2).map((a) => a.replace(/^--/, '').split('=')));
const SPLIT = ARGS.split || 'test';
const data = J(SPLIT === 'test' ? 'tools/backtest_data.json' : `tools/backtest_data_${SPLIT}.json`);
const ENGINE = ARGS.engine ? JSON.parse(ARGS.engine) : {};
const sm = loadModel(J('web/assets/models/static.json'));
const dspec = J('web/assets/models/dynamic.json'); const dm = loadModel(dspec); dm.wantsSequence = !!dspec.wantsSequence;
const lexWords = J('web/assets/models/lexicon.json');
const lexicon = new Lexicon(lexWords);
const FROM_CHAR = Object.fromEntries(Object.entries(CHAR).map(([k, v]) => [v, k]));
const DYN = new Set(['Alifmad', 'Jeem', 'Aray', '2-Hay']);
const W = 640, H = 480, FPS = 20, DT = 1000 / FPS;

let seed = 12345;
const rnd = () => { seed |= 0; seed = (seed + 0x6d2b79f5) | 0; let t = Math.imul(seed ^ (seed >>> 15), 1 | seed); t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t; return ((t ^ (t >>> 14)) >>> 0) / 4294967296; };
const gauss = () => { let u = 0, v = 0; while (!u) u = rnd(); while (!v) v = rnd(); return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * v); };
const pick = (a) => a[Math.floor(rnd() * a.length)];

// canonical shape (palm units, wrist at origin) placed in the virtual frame; handedness 'Right' = right hand, no mirror
function place(shape, cx, cy, palm, jitter = 0.7) {
  const tx = gauss() * 0.8, ty = gauss() * 0.8;
  return { lm: shape.map(([x, y, z]) => ({ x: (cx + x * palm + tx + gauss() * jitter) / W, y: (cy + y * palm + ty + gauss() * jitter) / H, z: (z * palm) / W })), w: W, h: H, handedness: 'Right' };
}
const lerpShape = (a, b, f) => a.map((p, i) => p.map((v, j) => v * (1 - f) + b[i][j] * f));

function videoFrames(vid, cx, cy, palm) {
  const fr = vid.frames.filter(Boolean);
  const palmOf = (px) => { const d = (i, j) => Math.hypot(px[i][0] - px[j][0], px[i][1] - px[j][1]); return (d(0, 5) + d(0, 9) + d(0, 17) + d(5, 17)) / 4; };
  const s = palm / median(fr.map(palmOf)), w0 = fr[0][0];
  const dur = (vid.frames.length / vid.fps) * 1000, out = [];
  for (let t = 0; t < dur; t += DT) {
    const k = Math.min(vid.frames.length - 1, Math.round((t / 1000) * vid.fps)); const px = vid.frames[k];
    out.push(px ? { lm: px.map(([x, y, z]) => ({ x: (cx + (x - w0[0]) * s + gauss() * 0.5) / W, y: (cy + (y - w0[1]) * s + gauss() * 0.5) / H, z: (z * s) / W })), w: W, h: H, handedness: 'Right' } : null);
  }
  const last = [...vid.frames].reverse().find(Boolean);
  const end = { cx: cx + (last[0][0] - w0[0]) * s, cy: cy + (last[0][1] - w0[1]) * s, shape: last.map(([x, y, z]) => [(x - last[0][0]) * s / palm, (y - last[0][1]) * s / palm, z * s / palm]) };
  return { out, end };
}
function median(a) { const s = [...a].sort((x, y) => x - y); return s[Math.floor(s.length / 2)]; }

// a "script" is a list of keys: letter labels, 'space', 'delete'
function stream(script, person) {
  const frames = []; let cx = 320, cy = 300, palm = 55 + rnd() * 35, prevShape = null, prevKey = null;
  const hold = (shape, ms) => { for (let t = 0; t < ms; t += DT) { frames.push(place(shape, cx, cy, palm)); cx += gauss() * 0.3; cy += gauss() * 0.3; } };
  const transition = (to) => {
    const ms = 200 + rnd() * 200, n = Math.round(ms / DT), ang = rnd() * 2 * Math.PI, dist = (0.4 + rnd() * 0.8) * palm;
    const nx = Math.min(560, Math.max(80, cx + Math.cos(ang) * dist)), ny = Math.min(400, Math.max(120, cy + Math.sin(ang) * dist));
    for (let k = 1; k <= n; k++) { const f = k / n; frames.push(place(lerpShape(prevShape, to, f), cx + (nx - cx) * f, cy + (ny - cy) * f, palm)); }
    cx = nx; cy = ny;
  };
  const gap = (ms) => { for (let t = 0; t < ms; t += DT) frames.push(null); };
  gap(400);
  for (const key of script) {
    const isCtrl = key === 'space' || key === 'delete';
    const shape = isCtrl ? pick(data.controls[key]) : DYN.has(key) ? null : pick(person.static[key]);
    if (prevKey !== null && key === prevKey) gap(500);
    else if (prevShape && shape) transition(shape);
    else if (prevShape && !shape) gap(150);
    if (DYN.has(key)) {
      const vids = Object.values(data.dynamic).flatMap((p) => p[key] || []);
      const { out, end } = videoFrames(pick(vids), cx, cy, palm);
      frames.push(...out); cx = end.cx; cy = end.cy; prevShape = end.shape; hold(end.shape, 450);
    } else {
      hold(shape, isCtrl ? 1300 : 1250 + rnd() * 300); prevShape = shape;
    }
    prevKey = key;
  }
  gap(600);
  return frames;
}

function run(script, person, opts) {
  const typer = new SignTyper(sm, dm, lexicon, { ...ENGINE, ...opts }); const events = [];
  stream(script, person).forEach((f, i) => { for (const e of typer.step(f, i * DT)) events.push(e); });
  return { text: typer.text, events };
}

function cer(a, b) {
  a = [...a]; b = [...b]; let prev = Array.from({ length: b.length + 1 }, (_, i) => i);
  for (let i = 1; i <= a.length; i++) { const cur = [i]; for (let j = 1; j <= b.length; j++) cur.push(Math.min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (a[i - 1] !== b[j - 1]))); prev = cur; }
  return prev[b.length] / Math.max(b.length, 1);
}

const persons = Object.entries(data.static).filter(([, s]) => Object.keys(s).length >= 36).map(([id, s]) => ({ id, static: s }));
const toLabels = (word) => [...word].map((c) => FROM_CHAR[c]);
const usable = (w) => [...w].every((c) => FROM_CHAR[c]);
const NAMES = ['احمد', 'علی', 'فاطمہ', 'عمر', 'زینب', 'حسن', 'بلال', 'سارہ', 'نادیہ', 'کامران', 'آمنہ', 'جمیل', 'وشا', 'فہد', 'طاہر',
  'ثاقب', 'شازیہ', 'رضا', 'غزالہ', 'خالد', 'ظفر', 'ذیشان', 'نوید', 'مریم', 'یوسف', 'حمزہ', 'عائزہ', 'اسد', 'ثنا', 'بشریٰ'].filter(usable);

const rows = [];
function evaluate(name, words, opts, scriptFor = (w) => [...toLabels(w), 'space'], target = (w) => w) {
  const res = [];
  for (const w of words) {
    const person = pick(persons);
    const { text, events } = run(scriptFor(w), person, opts);
    if (ARGS.debug && w === ARGS.debug) console.error(w, '->', text, JSON.stringify(events.map((e) => [e.type, e.label, e.char, e.reason, e.conf && +e.conf.toFixed(3), e.replaced].filter((x) => x !== undefined && x !== null))));
    const got = text.trim(); const want = target(w);
    const letters = events.filter((e) => e.type === 'letter').length;
    const ignoredMoves = events.filter((e) => e.type === 'movement_ignored').length;
    res.push({ set: name, word: want, typed: got, exact: got === want, cer: cer(got, want), person: person.id, letters, ignoredMoves,
      hasDynamic: toLabels(w).some((l) => DYN.has(l)) });
  }
  rows.push(...res);
  const n = res.length, ex = res.filter((r) => r.exact).length;
  const dyn = res.filter((r) => r.hasDynamic);
  return { set: name, words: n, word_accuracy: +(ex / n).toFixed(4), mean_cer: +(res.reduce((s, r) => s + r.cer, 0) / n).toFixed(4),
    words_with_moving_letters: dyn.length, word_accuracy_with_moving_letters: dyn.length ? +(dyn.filter((r) => r.exact).length / dyn.length).toFixed(4) : null };
}

const lexOK = lexWords.filter(usable);
const summary = {
  test_people_with_all_letters: persons.length,
  lexicon_words_correction_on: evaluate('lexicon, correction on', lexOK, { correctWords: true }),
  lexicon_words_correction_off: evaluate('lexicon, correction off', lexOK, { correctWords: false }),
  names_correction_on: evaluate('names (not in dictionary)', NAMES, { correctWords: true }),
  // delete scenario: sign a wrong letter, delete it, then the right one
  delete_fix: evaluate('wrong letter then delete', NAMES.slice(0, 15), { correctWords: false }, (w) => {
    const L = toLabels(w), k = Math.floor(L.length / 2), wrong = L[k] === 'Bay' ? 'Lam' : 'Bay';
    return [...L.slice(0, k), wrong, 'delete', ...L.slice(k), 'space'];
  }),
};
summary.split = SPLIT; summary.engine_overrides = ENGINE;
if (ARGS.quiet) { console.log(JSON.stringify({ lex_on: summary.lexicon_words_correction_on.word_accuracy, lex_off: summary.lexicon_words_correction_off.word_accuracy, names: summary.names_correction_on.word_accuracy, del: summary.delete_fix.word_accuracy })); process.exit(0); }
writeFileSync(new URL(SPLIT === 'test' ? 'reports/backtest_words.json' : `reports/backtest_words_${SPLIT}.json`, root), JSON.stringify(summary, null, 1));
writeFileSync(new URL(SPLIT === 'test' ? 'reports/backtest_words.csv' : `reports/backtest_words_${SPLIT}.csv`, root), '﻿' + ['set,word,typed,exact,cer,person,letters_committed,movements_ignored,has_moving_letter',
  ...rows.map((r) => [r.set, r.word, r.typed, r.exact, r.cer.toFixed(3), r.person, r.letters, r.ignoredMoves, r.hasDynamic]
    .map((v) => `"${String(v).replace(/"/g, '""')}"`).join(','))].join('\n'));
console.log(JSON.stringify(summary, null, 1));

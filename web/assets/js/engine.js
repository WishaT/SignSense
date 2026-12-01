// SignSense typing engine: hand frames in, Urdu text out. Runs in the browser and in Node (back-tests).
//
// Per frame:
//   no hand            -> after `neutralMs` the hand counts as "neutral" (unlocks repeating a letter)
//   hand moving fast   -> collect a movement; when the hand settles, the moving-letter model decides whether
//                         it was آ ج ڑ ہ or just a transition ('none')
//   hand still         -> the static model (36 letters + space + delete) on the average of the last few frames;
//                         a class is committed once it stays on top, above its confidence, for `holdMs`
// After a commit the same class is locked until the hand changes shape, moves, or leaves the view, so a held
// sign is typed once. Holding DELETE repeats every `deleteRepeatMs`, like a keyboard backspace.
import { frameArrays, sequenceFeatures, flatFeatures } from './motion.js';
import { handFeatures, canonicalMirror } from './features.js';
import { argmax } from './models.js';

export const DEFAULTS = {
  holdMs: 650, controlHoldMs: 750, letterConf: 0.6, controlConf: 0.8, smoothFrames: 5,
  // movement = hand position OR hand shape changing within a short window (palm units; shape = mean |change| of
  // normalised landmarks). Measured: a still webcam hold changes shape <= 0.13 in 0.4 s; the slowest moving
  // letter (ڑ) changes shape ~0.3 in 0.4 s. See reports/REVIEW.md.
  movePos: 0.45, moveShape: 0.16, moveWindowMs: 400, settlePos: 0.15, settleShape: 0.07, settleWindowMs: 250, settleFrames: 6,
  minMoveMs: 250, maxMoveMs: 3500, minMoveFrames: 6, minPath: 0.4, minShapePath: 0.15,
  // settleFrames and dynamicConf were tuned on VALIDATION people only (reports/engine_tuning_val.txt)
  dynamicConf: 0.95, retractMs: 2500, absorbMs: 1200, retractShape: 0.15, mergeGapMs: 600, mergeMinConf: 0.4, dropoutMs: 300,
  neutralMs: 350, deleteRepeatMs: 700, deleteFirstRepeatExtraMs: 800, correctWords: true, maxDist: 1,
};

export const CHAR = {
  Alifmad: 'آ', Alif: 'ا', Bay: 'ب', Pay: 'پ', Tay: 'ت', Taay: 'ٹ', Say: 'ث', Jeem: 'ج', Chay: 'چ', '1-Hay': 'ح', Khay: 'خ',
  Dal: 'د', Daal: 'ڈ', Zaal: 'ذ', Ray: 'ر', Aray: 'ڑ', Zay: 'ز', Zaey: 'ژ', Seen: 'س', Sheen: 'ش', Suad: 'ص', Zuad: 'ض',
  Tuey: 'ط', Zuey: 'ظ', Ain: 'ع', Ghain: 'غ', Fay: 'ف', Kaf: 'ق', Kiaf: 'ک', Gaaf: 'گ', Lam: 'ل', Meem: 'م', Nuun: 'ن',
  Nuungh: 'ں', Wao: 'و', '2-Hay': 'ہ', Dochahay: 'ھ', Hamza: 'ء', Cyeh: 'ی', Byeh: 'ے',
};

function editDistance(a, b) {
  let prev = Array.from({ length: b.length + 1 }, (_, i) => i);
  for (let i = 1; i <= a.length; i++) {
    const cur = [i];
    for (let j = 1; j <= b.length; j++) cur.push(Math.min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (a[i - 1] !== b[j - 1] ? 1 : 0)));
    prev = cur;
  }
  return prev[b.length];
}

// "Sign twins": letters signed with the same hand shape in UAlpha40 (see reports/REVIEW.md, label audit).
// The engine types the first letter of a twin pair; at the end of the word the dictionary picks the right one.
export const TWINS = [['Tuey', 'Daal']];
const TWIN_CHARS = TWINS.map(([a, b]) => [CHAR[a], CHAR[b]]);

export class Lexicon {
  constructor(words, minLen = 3) {
    const alphabet = new Set(Object.values(CHAR));
    this.words = new Set(words.map((w) => w.trim()).filter((w) => w && [...w].every((c) => alphabet.has(c))));
    this.minLen = minLen;
  }
  // twin letters first (exact dictionary match only), then: only an unambiguous closest word replaces the input;
  // names and unknown words stay as typed
  correct(word, maxDist = 1) {
    const w = [...word];
    if (this.words.has(word)) return word;
    const twinIdx = w.map((c, i) => (TWIN_CHARS.some((p) => p.includes(c)) ? i : -1)).filter((i) => i >= 0);
    if (twinIdx.length && twinIdx.length <= 4) {
      const hits = [];
      for (let m = 1; m < 1 << twinIdx.length; m++) {
        const v = w.slice();
        twinIdx.forEach((i, b) => { if (m & (1 << b)) { const p = TWIN_CHARS.find((q) => q.includes(v[i])); v[i] = p[0] === v[i] ? p[1] : p[0]; } });
        if (this.words.has(v.join(''))) hits.push(v.join(''));
      }
      if (hits.length === 1) return hits[0];
    }
    if (w.length < this.minLen) return word;
    let best = Infinity, cands = [];
    for (const c of this.words) {
      if (Math.abs([...c].length - w.length) > maxDist) continue;
      const d = editDistance(w, [...c]);
      if (d > maxDist) continue;
      if (d < best) { best = d; cands = [c]; } else if (d === best) cands.push(c);
    }
    return cands.length === 1 ? cands[0] : word;
  }
}

export class SignTyper {
  constructor(staticModel, dynamicModel, lexicon = null, opts = {}) {
    this.sm = staticModel; this.dm = dynamicModel; this.lex = lexicon;
    this.o = { ...DEFAULTS, ...opts };
    this.reset();
  }

  reset() {
    this.words = []; this.current = []; this.trailingSpace = false;
    this.buf = []; this.cand = null; this.candSince = 0; this.locked = null; this.lastRepeat = 0;
    this.hist = []; this.mode = 'still'; this.seg = []; this.segStart = 0; this.settle = 0;
    this.lastCommit = null; this.chainShape = null; this.absorbUntil = 0; this.pending = null;
    this.absentSince = null; this.view = { mode: 'none', label: null, conf: 0, progress: 0 };
  }

  // pause / stop: forget everything about the current hand (half-held letters, movements) but keep the text
  interrupt() {
    this.buf = []; this.cand = null; this.locked = null; this.hist = []; this.mode = 'still'; this.seg = []; this.settle = 0;
    this.absentSince = null; this.chainShape = null; this.pending = null; this.absorbUntil = 0;
    if (this.lastCommit) this.lastCommit.static = false;
    this.view = { mode: 'none', label: null, conf: 0, progress: 0 };
  }

  get text() {
    const parts = this.words.map((w) => w.final);
    if (this.current.length) parts.push(this.current.join(''));
    return parts.join(' ') + (this.trailingSpace ? ' ' : '');
  }

  // ---- text edits ----
  _type(label) { this.current.push(CHAR[label]); this.trailingSpace = false; return { type: 'letter', label, char: CHAR[label] }; }

  // largest change of wrist/index-tip position (palm units) and of hand shape between now and any frame in the window
  _change(fa, t, win) {
    let pos = 0, shape = 0;
    for (const h of this.hist) {
      if (t - h.t > win) continue;
      const d0 = Math.hypot(fa.pos[0][0] - h.fa.pos[0][0], fa.pos[0][1] - h.fa.pos[0][1]);
      const d1 = Math.hypot(fa.pos[1][0] - h.fa.pos[1][0], fa.pos[1][1] - h.fa.pos[1][1]);
      pos = Math.max(pos, Math.max(d0, d1) / Math.max(fa.palm, 1e-6));
      let s = 0; for (let i = 0; i < 21; i++) for (let j = 0; j < 3; j++) s += Math.abs(fa.shape[i][j] - h.fa.shape[i][j]);
      shape = Math.max(shape, s / 63);
    }
    return { pos, shape };
  }
  _space() {
    if (!this.current.length) return { type: 'space_ignored' };
    const raw = this.current.join('');
    const final = this.o.correctWords && this.lex ? this.lex.correct(raw, this.o.maxDist) : raw;
    this.words.push({ raw, final }); this.current = []; this.trailingSpace = true;
    return { type: 'space', raw, word: final, corrected: raw !== final };
  }
  // delete works backwards through everything: letters of the word in progress, then the space, then the
  // previous word's letters (as they are shown on screen), and so on to the start of the text
  _delete() {
    if (this.current.length) {
      const ch = this.current.pop();
      if (!this.current.length && this.words.length) this.trailingSpace = true;   // the space before this word is still there
      return { type: 'delete', char: ch };
    }
    if (this.words.length) { const w = this.words.pop(); this.current = [...w.final]; this.trailingSpace = false; return { type: 'delete', char: ' ' }; }
    this.trailingSpace = false;
    return { type: 'delete_ignored' };
  }
  undoCorrection() { // put the last finished word back exactly as signed
    const w = this.words[this.words.length - 1];
    if (w && w.raw !== w.final) { w.final = w.raw; return true; }
    return false;
  }
  commit(cls) {
    if (cls === 'space') return this._space();
    if (cls === 'delete') return this._delete();
    return this._type(cls);
  }

  // ---- main entry: one camera frame ----
  // frame: null (no hand) or { lm: 21 x {x,y,z}, w, h, handedness }; t in milliseconds
  step(frame, t) {
    const o = this.o, events = [];
    if (!frame) {
      if (this.absentSince === null) this.absentSince = t;
      // fast movements blur the hand and the tracker can lose it for a moment: keep the movement going
      if (this.mode === 'moving' && t - this.absentSince < o.dropoutMs) { this.view = { mode: 'moving', label: null, conf: 0, progress: 0 }; return events; }
      if (this.mode === 'moving') { const e = this._endMovement(t); if (e) events.push(e); }
      this.buf = []; this.cand = null; this.hist = []; this.absorbUntil = 0; this.chainShape = null; this.pending = null;
      if (this.lastCommit) this.lastCommit.static = false;          // the hand left: never retract that letter
      if (t - this.absentSince >= o.neutralMs) { this.locked = null; this.lastCommit = null; }
      this.view = { mode: 'none', label: null, conf: 0, progress: 0 };
      return events;
    }
    this.absentSince = null;
    const mirror = canonicalMirror(frame.handedness);
    const fa = frameArrays(frame.lm, frame.w, frame.h, mirror);
    const feats = handFeatures(frame.lm, frame.w, frame.h, frame.handedness);
    if (!fa || !feats) return events;
    const mv = this._change(fa, t, o.moveWindowMs), st = this._change(fa, t, o.settleWindowMs);
    this.hist.push({ fa, t }); while (this.hist.length && t - this.hist[0].t > 800) this.hist.shift();

    // ---- movement (possible moving letter) ----
    if (this.mode === 'still' && (mv.pos > o.movePos || mv.shape > o.moveShape)) {
      const start = this.hist.filter((h) => t - h.t <= o.moveWindowMs);
      this.mode = 'moving'; this.seg = start.slice(0, -1).map((h) => h.fa); this.segStart = start[0].t;
      this.settle = 0; this.buf = []; this.cand = null; this.absorbUntil = 0;
      // remember the shape the first movement after the last typed letter started from (kept across ignored movements)
      if (!this.chainShape) this.chainShape = start[0].fa.shape;
    }
    if (this.mode === 'moving') {
      this.seg.push(fa);
      this.settle = st.pos < o.settlePos && st.shape < o.settleShape ? this.settle + 1 : 0;
      if (this.settle >= o.settleFrames || t - this.segStart > o.maxMoveMs) {
        const e = this._endMovement(t); if (e) events.push(e);
      }
      this.view = { mode: 'moving', label: null, conf: 0, progress: 0 };
      return events;
    }

    // ---- still hand: static letters, space, delete ----
    const p = this.sm.predict(feats);
    this.buf.push(p); if (this.buf.length > o.smoothFrames) this.buf.shift();
    const avg = p.map((_, j) => this.buf.reduce((s, q) => s + q[j], 0) / this.buf.length);
    // sign twins share one hand shape: pool their probability and type the first letter of the pair
    for (const [a, b] of TWINS) {
      const ia = this.sm.classes.indexOf(a), ib = this.sm.classes.indexOf(b);
      if (ia >= 0 && ib >= 0) { avg[ia] += avg[ib]; avg[ib] = 0; }
    }
    const k = argmax(avg), cls = this.sm.classes[k], conf = avg[k];
    const isCtrl = cls === 'space' || cls === 'delete';
    const need = isCtrl ? o.controlConf : o.letterConf, hold = isCtrl ? o.controlHoldMs : o.holdMs;
    if (this.locked && cls !== this.locked && conf >= need) this.locked = null;   // the hand changed shape
    if (conf < need) { this.cand = null; this.view = { mode: 'still', label: cls, conf, progress: 0 }; return events; }
    if (cls !== this.cand) { this.cand = cls; this.candSince = t; }
    let progress = Math.min(1, (t - this.candSince) / hold);
    if (this.locked === cls) {
      progress = 1;
      if (cls === 'delete' && t - this.lastRepeat >= o.deleteRepeatMs) { this.lastRepeat = t; events.push({ ...this._delete(), repeat: true }); }
    } else if (t - this.candSince >= hold) {
      if (!isCtrl && t < this.absorbUntil) {          // the pose a moving letter ended in: not a new letter
        this.locked = cls; this.absorbUntil = 0;
        this.view = { mode: 'still', label: cls, conf, progress: 1 }; events.push({ type: 'absorbed', label: cls }); return events;
      }
      events.push({ ...this.commit(cls), conf }); this.locked = cls;
      this.lastCommit = { cls, char: isCtrl ? null : CHAR[cls], t, static: !isCtrl, shape: fa.shape }; this.chainShape = null; this.pending = null;
      this.lastRepeat = t + (cls === 'delete' ? o.deleteFirstRepeatExtraMs : 0);   // longer pause before auto-repeat starts
    }
    this.view = { mode: 'still', label: cls, conf, progress };
    return events;
  }

  _classify(frames) {
    const seq = sequenceFeatures(frames);
    const p = this.dm.predict(this.dm.wantsSequence ? seq : flatFeatures(seq));
    const k = argmax(p);
    return { seq, p, cls: this.dm.classes[k], conf: p[k] };
  }

  _endMovement(t) {
    const o = this.o, seg = this.seg; this.mode = 'still'; this.seg = []; this.settle = 0; this.buf = []; this.cand = null;
    // drop the settling frames at the end
    const frames = seg.slice(0, Math.max(seg.length - o.settleFrames + 1, 1));
    const dur = t - this.segStart;
    // a moving letter with a short pause (or a tracking gap) inside is cut in pieces: join it with the piece just before it
    const pend = this.pending; this.pending = null;
    const joinable = pend && this.segStart - pend.t <= o.mergeGapMs;
    if ((frames.length < o.minMoveFrames || dur < o.minMoveMs) && !joinable) return { type: 'movement_ignored', reason: 'too short', frames: frames.length };
    let r = frames.length >= 3 ? this._classify(frames) : { cls: 'none', conf: 0, seq: null };
    if (joinable) {
      const m = this._classify(pend.frames.concat(frames));
      if (!r.seq || (m.cls !== 'none' && m.conf > r.conf)) { r = m; r.merged = true; }
    }
    const seq = r.seq;
    const path = Math.max(...seq.map((q) => Math.hypot(q[63], q[64])), ...seq.map((q) => Math.hypot(q[65], q[66])));
    let shapePath = 0;
    for (const q of seq) { let s = 0; for (let j = 0; j < 63; j++) s += Math.abs(q[j] - seq[0][j]); shapePath = Math.max(shapePath, s / 63); }
    this.locked = null;
    const allFrames = r.merged ? pend.frames.concat(frames) : frames;
    if (path < o.minPath && shapePath < o.minShapePath) return { type: 'movement_ignored', reason: 'small movement' };
    if (r.cls === 'none' || r.conf < o.dynamicConf) {
      if (r.cls !== 'none' && r.conf >= o.mergeMinConf) this.pending = { frames: allFrames, t };
      return { type: 'movement_ignored', reason: 'not a moving letter', label: r.cls, conf: r.conf };
    }
    // the still letter typed from the pose this movement started in was the start of the moving letter: replace it
    let replaced = null; const lc = this.lastCommit;
    if (lc && lc.static && t - lc.t < o.retractMs && this.chainShape && this.current.length && this.current[this.current.length - 1] === lc.char) {
      let d = 0; for (let i = 0; i < 21; i++) for (let j = 0; j < 3; j++) d += Math.abs(this.chainShape[i][j] - lc.shape[i][j]);
      if (d / 63 < o.retractShape) replaced = this.current.pop();
    }
    this.absorbUntil = t + o.absorbMs; this.chainShape = null;
    this.lastCommit = { cls: r.cls, char: CHAR[r.cls], t, static: false };
    return { ...this._type(r.cls), conf: r.conf, dynamic: true, replaced, merged: !!r.merged };
  }
}

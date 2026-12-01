// SignSense live typing page: camera -> MediaPipe hand landmarks -> typing engine -> Urdu text.
import { FilesetResolver, HandLandmarker } from '../vendor/mediapipe/vision_bundle.mjs';
import { loadModel } from './models.js';
import { SignTyper, Lexicon, CHAR, DEFAULTS } from './engine.js';
import { canvasHand, svgHand } from './hand-draw.js';

const $ = (s) => document.querySelector(s);
const base = new URL('..', import.meta.url);                // .../assets/
const NAMES = {
  Alifmad: 'Alif madd', Alif: 'Alif', Bay: 'Bay', Pay: 'Pay', Tay: 'Tay', Taay: 'Ttay', Say: 'Say', Jeem: 'Jeem', Chay: 'Chay',
  '1-Hay': 'Hay (hutti)', Khay: 'Khay', Dal: 'Daal', Daal: 'Ddaal', Zaal: 'Zaal', Ray: 'Ray', Aray: 'Rray', Zay: 'Zay', Zaey: 'Zhay',
  Seen: 'Seen', Sheen: 'Sheen', Suad: 'Swad', Zuad: 'Zwad', Tuey: 'Toay', Zuey: 'Zoay', Ain: 'Ain', Ghain: 'Ghain', Fay: 'Fay',
  Kaf: 'Qaaf', Kiaf: 'Kaaf', Gaaf: 'Gaaf', Lam: 'Laam', Meem: 'Meem', Nuun: 'Noon', Nuungh: 'Noon ghunna', Wao: 'Wao',
  '2-Hay': 'Hay (gol)', Dochahay: 'Do-chashmi hay', Hamza: 'Hamza', Cyeh: 'Choti yay', Byeh: 'Bari yay', space: 'Space', delete: 'Delete',
};

const state = { landmarker: null, typer: null, running: false, paused: false, source: null, lastVideoTime: -1, frames: 0, events: [], t0: 0, mpBase: 0, mpLast: 0 };
const video = $('#video'), canvas = $('#overlay'), ctx = canvas.getContext('2d');
const say = (msg) => { $('#log').textContent = msg; };

async function loadJSON(p) { const r = await fetch(new URL(p, base)); if (!r.ok) throw new Error(p + ' ' + r.status); return r.json(); }

async function init() {
  $('#loadmsg').textContent = 'Loading the recognition models…';
  const [st, dy, lex, shapes] = await Promise.all([loadJSON('models/static.json'), loadJSON('models/dynamic.json'),
    loadJSON('models/lexicon.json'), loadJSON('models/shapes.json').catch(() => null)]);
  const sm = loadModel(st), dm = loadModel(dy); dm.wantsSequence = !!dy.wantsSequence;
  state.typer = new SignTyper(sm, dm, new Lexicon(lex));
  if (shapes) { svgHand($('#g-space'), shapes.space, { size: 64 }); svgHand($('#g-delete'), shapes.delete, { size: 64 }); }
  const fileset = await FilesetResolver.forVisionTasks(new URL('vendor/mediapipe/wasm', base).href);
  const opts = (delegate) => ({ baseOptions: { modelAssetPath: new URL('models/hand_landmarker.task', base).href, delegate },
    runningMode: 'VIDEO', numHands: 1, minHandDetectionConfidence: 0.5, minHandPresenceConfidence: 0.5, minTrackingConfidence: 0.5 });
  try { state.landmarker = await HandLandmarker.createFromOptions(fileset, opts('GPU')); }
  catch (e) { state.landmarker = await HandLandmarker.createFromOptions(fileset, opts('CPU')); }
  $('#loadmsg').textContent = '';
  bindSettings();
  window.SignSense = { state, runVideo, reset: () => { state.typer.reset(); render(); } };   // used by the automated browser test
  document.dispatchEvent(new Event('signsense:ready'));
}

function bindSettings() {
  const o = state.typer.o;
  const hold = $('#hold'); hold.value = o.holdMs; $('#holdv').textContent = (o.holdMs / 1000).toFixed(2) + ' s';
  hold.addEventListener('input', () => { o.holdMs = +hold.value; o.controlHoldMs = +hold.value + 100; $('#holdv').textContent = (o.holdMs / 1000).toFixed(2) + ' s'; });
  $('#correct').addEventListener('change', (e) => { o.correctWords = e.target.checked; });
  $('#mirror').addEventListener('change', (e) => $('#cam').classList.toggle('is-mirrored', e.target.checked));
  $('#clear').addEventListener('click', () => { state.typer.reset(); render(); say('Cleared.'); });
  $('#copy').addEventListener('click', async () => { try { await navigator.clipboard.writeText(state.typer.text.trim()); say('Copied.'); } catch { say('Copy is not allowed here; select the text instead.'); } });
  $('#undo').addEventListener('click', () => { if (state.typer.undoCorrection()) { render(); say('Correction undone: the word is back as you signed it.'); } $('#undo').hidden = true; });
}

async function startCamera() {
  try {
    const stream = await navigator.mediaDevices.getUserMedia({ video: { width: { ideal: 960 }, height: { ideal: 720 }, facingMode: 'user' }, audio: false });
    video.srcObject = stream; state.source = 'camera'; await video.play(); go();
  } catch (e) {
    $('#loadmsg').textContent = 'The camera could not be opened (' + e.name + '). Allow camera access, or try a video file.';
  }
}

// play a video file through the full pipeline; resolves with the typed text when it ends (also used by tests).
// stepFps: process exactly every frame at this rate by seeking (tests recognition independent of machine speed)
function runVideo(url, { stepFps = 0 } = {}) {
  return new Promise((resolve) => {
    if (video.srcObject) { video.srcObject.getTracks().forEach((t) => t.stop()); video.srcObject = null; }
    state.typer.reset(); state.events = []; state.source = 'file'; state.lastVideoTime = -1; state.frames = 0;
    state.mpBase = state.mpLast + 1000;          // MediaPipe needs ever-increasing timestamps across videos
    $('#cam').classList.remove('is-mirrored'); $('#mirror').checked = false;
    video.src = url; video.muted = true;
    const done = () => { state.running = false; resolve({ text: state.typer.text, events: state.events, frames: state.frames }); };
    if (!stepFps) { video.onended = done; video.play().then(go); return; }
    video.onended = null; $('#idle').hidden = true; $('#badge').hidden = false; state.t0 = performance.now();
    const run = async () => {
      // wait for the seek, but never forever (hidden tabs can skip events)
      const seek = (s) => new Promise((r) => { const to = setTimeout(r, 1500); video.addEventListener('seeked', () => { clearTimeout(to); r(); }, { once: true }); video.currentTime = s; });
      for (let k = 0; k / stepFps < video.duration; k++) { await seek(k / stepFps); if (video.readyState >= 2) process((k / stepFps) * 1000); }
      done();
    };
    video.addEventListener('loadeddata', run, { once: true });   // always the NEW video's data (readyState can still describe the old one)
  });
}

function go() {
  $('#idle').hidden = true; $('#badge').hidden = false; $('#camctl').hidden = false; state.running = true; state.t0 = performance.now(); state.frames = 0;
  setPaused(false);
  const tick = () => {
    if (!state.running) return;
    if (!state.paused && video.readyState >= 2 && video.currentTime !== state.lastVideoTime) {
      state.lastVideoTime = video.currentTime;
      const t = state.source === 'file' ? video.currentTime * 1000 : performance.now();
      process(t);
    }
    if ('requestVideoFrameCallback' in video) video.requestVideoFrameCallback(tick); else requestAnimationFrame(tick);
  };
  tick();
}

function process(t) {
  const w = video.videoWidth, h = video.videoHeight;
  if (canvas.width !== w) { canvas.width = w; canvas.height = h; }
  const mpT = Math.max(state.mpBase + t, state.mpLast + 1); state.mpLast = mpT;
  const res = state.landmarker.detectForVideo(video, mpT);
  ctx.clearRect(0, 0, w, h);
  let frame = null;
  if (res.landmarks && res.landmarks.length) {
    frame = { lm: res.landmarks[0], w, h, handedness: res.handedness[0][0].categoryName };
    if ($('#skeleton').checked) canvasHand(ctx, res.landmarks[0], w, h);
  }
  const ev = state.typer.step(frame, t);
  state.frames++;
  for (const e of ev) { state.events.push({ ...e, t: Math.round(t) }); announce(e); }
  render();
  if (state.frames % 15 === 0) {
    const fps = state.frames / ((performance.now() - state.t0) / 1000);
    $('#badge').textContent = (state.source === 'camera' ? 'Camera' : 'Video') + ' · ' + fps.toFixed(0) + ' frames/s';
  }
}

function announce(e) {
  if (e.type === 'letter') say(`Typed ${e.char} (${NAMES[e.label] || e.label})${e.dynamic ? ', moving letter' : ''}.`);
  else if (e.type === 'space') { say(e.corrected ? `Space. Word corrected to ${e.word}.` : 'Space.'); $('#undo').hidden = !e.corrected; }
  else if (e.type === 'delete') say(e.char === ' ' ? 'Deleted the space.' : `Deleted ${e.char}.`);
}

function render() {
  const v = state.typer.view;
  const ring = $('#ring'), bar = $('#ringbar'), C = 326.7;
  const cls = v.label;
  const isCtrl = cls === 'space' || cls === 'delete';
  ring.classList.toggle('is-ctrl', isCtrl);
  bar.style.strokeDashoffset = String(C * (1 - (v.progress || 0)));
  $('#ringch').textContent = cls && v.progress > 0 ? (isCtrl ? (cls === 'space' ? '␣' : '⌫') : CHAR[cls]) : '';
  $('#nowlabel').textContent = v.mode === 'none' ? 'Show your hand' : v.mode === 'moving' ? 'Movement… (moving letter?)'
    : v.progress > 0 ? `${NAMES[cls] || cls}` : 'Hold a sign steady';
  const typed = $('#typed'); typed.textContent = state.typer.text;
  const caret = document.createElement('span'); caret.className = 'caret'; typed.appendChild(caret);
}

// ---- pause / resume and stop ----
function setPaused(p) {
  if (p && !state.running) return;                // nothing to pause before the camera/video runs
  state.paused = p; state.typer && state.typer.interrupt();
  $('#pause').textContent = p ? 'Resume' : 'Pause'; $('#pause').setAttribute('aria-pressed', String(p));
  $('#pausedmsg').hidden = !p; ctx.clearRect(0, 0, canvas.width, canvas.height);
  if (state.source === 'file') { if (p) video.pause(); else if (state.running && video.paused && !video.ended) video.play(); }
  if (state.typer) render();
  say(p ? 'Paused. Nothing is typed until you resume.' : '');
}
function stopCamera() {
  state.running = false; setPaused(false);
  if (video.srcObject) { video.srcObject.getTracks().forEach((t) => t.stop()); video.srcObject = null; }
  video.pause(); video.removeAttribute('src'); video.load();
  ctx.clearRect(0, 0, canvas.width, canvas.height);
  $('#idle').hidden = false; $('#badge').hidden = true; $('#camctl').hidden = true; $('#pausedmsg').hidden = true;
  if (state.typer) { state.typer.interrupt(); render(); }
  say('Camera stopped. Your text is kept.');
}
$('#pause').addEventListener('click', () => setPaused(!state.paused));
$('#stop').addEventListener('click', stopCamera);
document.addEventListener('keydown', (e) => {
  const inField = e.target && e.target.closest && e.target.closest('input, textarea, select');
  if ((e.key === 'p' || e.key === 'P') && state.running && !inField) { e.preventDefault(); setPaused(!state.paused); }
});
document.addEventListener('visibilitychange', () => { if (document.hidden && state.running && state.source === 'camera') setPaused(true); });
$('#start').addEventListener('click', startCamera);
$('#file').addEventListener('change', (e) => { const f = e.target.files[0]; if (f) runVideo(URL.createObjectURL(f)); });
init().catch((e) => { $('#loadmsg').textContent = 'Could not load the app: ' + e.message; console.error(e); });
export { DEFAULTS };

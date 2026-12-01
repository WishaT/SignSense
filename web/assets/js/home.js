// Home page: hero hand that morphs between the dataset's average letter shapes, reveal-on-scroll, results.
import { CONNECTIONS } from './features.js';
import { fit } from './hand-draw.js';
import { CHAR } from './engine.js';

const NAMES = { Alif: 'Alif', Bay: 'Bay', Pay: 'Pay', Tay: 'Tay', Seen: 'Seen', Lam: 'Laam', Meem: 'Meem', Nuun: 'Noon', Wao: 'Wao', Kiaf: 'Kaaf',
  Gaaf: 'Gaaf', Ain: 'Ain', Fay: 'Fay', Suad: 'Swad', Ray: 'Ray', Dal: 'Daal', Cyeh: 'Choti yay', Sheen: 'Sheen', Zuey: 'Zoay', Chay: 'Chay' };
const reduce = matchMedia('(prefers-reduced-motion: reduce)').matches;
const base = new URL('..', import.meta.url);

async function hero() {
  const svg = document.getElementById('stagehand'); if (!svg) return;
  const shapes = await (await fetch(new URL('models/shapes.json', base))).json();
  const order = Object.keys(NAMES).filter((k) => shapes[k]);
  const ns = 'http://www.w3.org/2000/svg';
  const lines = CONNECTIONS.map(() => { const l = document.createElementNS(ns, 'line'); l.setAttribute('stroke', '#0e5e6f'); l.setAttribute('stroke-width', '9'); l.setAttribute('stroke-linecap', 'round'); svg.appendChild(l); return l; });
  const dots = Array.from({ length: 21 }, (_, i) => { const c = document.createElementNS(ns, 'circle'); c.setAttribute('r', [4, 8, 12, 16, 20].includes(i) ? 9 : 7); c.setAttribute('fill', [4, 8, 12, 16, 20].includes(i) ? '#f2a541' : '#14213d'); svg.appendChild(c); return c; });
  const pts = (k) => fit(shapes[k], 400, 50);
  let i = 0, from = pts(order[0]), to = from, t0 = performance.now(), visible = true;
  const draw = (p) => {
    CONNECTIONS.forEach(([a, b], k) => { lines[k].setAttribute('x1', p[a][0]); lines[k].setAttribute('y1', p[a][1]); lines[k].setAttribute('x2', p[b][0]); lines[k].setAttribute('y2', p[b][1]); });
    p.forEach((q, k) => { dots[k].setAttribute('cx', q[0]); dots[k].setAttribute('cy', q[1]); });
  };
  const label = (k) => { document.getElementById('stagech').textContent = CHAR[k]; document.getElementById('stagename').textContent = NAMES[k]; svg.setAttribute('aria-label', 'Hand shape for ' + NAMES[k]); };
  draw(from); label(order[0]);
  new IntersectionObserver((es) => { visible = es[0].isIntersecting; }).observe(svg);
  const DUR = reduce ? 0 : 700, HOLD = 1600;
  const loop = (now) => {
    if (visible && !document.hidden) {
      const e = now - t0;
      if (e > DUR + HOLD) { i = (i + 1) % order.length; from = to; to = pts(order[i]); t0 = now; label(order[i]); }
      const f = DUR ? Math.min(1, e / DUR) : 1, s = f < 0.5 ? 2 * f * f : 1 - Math.pow(-2 * f + 2, 2) / 2;
      draw(from.map((p, k) => [p[0] + (to[k][0] - p[0]) * s, p[1] + (to[k][1] - p[1]) * s]));
    }
    requestAnimationFrame(loop);
  };
  requestAnimationFrame(loop);
}

async function results() {
  try {
    const r = await (await fetch(new URL('models/results.json', base))).json();
    const set = (sel, v) => { const el = document.querySelector(sel); if (el) el.textContent = v; };
    set('[data-r=test_letter]', r.headline.static_letter);
    const box = document.getElementById('resultcards');
    for (const c of r.cards) {
      const d = document.createElement('div'); d.className = 'card reveal';
      const s = document.createElement('div'); s.className = 'stat'; s.textContent = c.value;
      const h = document.createElement('h3'); h.textContent = c.title;
      const p = document.createElement('p'); p.className = 'small'; p.textContent = c.detail;
      d.append(s, h, p); box.appendChild(d); io.observe(d);
    }
    set('#resultnote', r.note);
  } catch (e) { /* results not exported yet */ }
}

const io = new IntersectionObserver((es) => es.forEach((en) => { if (en.isIntersecting) { en.target.classList.add('is-in'); io.unobserve(en.target); } }), { threshold: 0.1 });
document.querySelectorAll('.reveal').forEach((el) => io.observe(el));
hero(); results();

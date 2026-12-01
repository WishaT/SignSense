// Draw a hand skeleton (21 landmarks) as SVG or on a canvas.
import { CONNECTIONS } from './features.js';

// pts: 21 x [x, y] in any units -> fitted into a box of size `size` with padding
export function fit(pts, size = 64, pad = 6) {
  const xs = pts.map((p) => p[0]), ys = pts.map((p) => p[1]);
  const x0 = Math.min(...xs), x1 = Math.max(...xs), y0 = Math.min(...ys), y1 = Math.max(...ys);
  const s = (size - 2 * pad) / Math.max(x1 - x0, y1 - y0, 1e-6);
  const ox = pad + (size - 2 * pad - (x1 - x0) * s) / 2, oy = pad + (size - 2 * pad - (y1 - y0) * s) / 2;
  return pts.map((p) => [ox + (p[0] - x0) * s, oy + (p[1] - y0) * s]);
}

export function svgHand(svg, pts, { color = '#0e5e6f', joint = '#14213d', width = 3, size = 64 } = {}) {
  const f = fit(pts, size, size * 0.1);
  const ns = 'http://www.w3.org/2000/svg';
  svg.textContent = '';
  for (const [a, b] of CONNECTIONS) {
    const l = document.createElementNS(ns, 'line');
    l.setAttribute('x1', f[a][0]); l.setAttribute('y1', f[a][1]); l.setAttribute('x2', f[b][0]); l.setAttribute('y2', f[b][1]);
    l.setAttribute('stroke', color); l.setAttribute('stroke-width', width); l.setAttribute('stroke-linecap', 'round');
    svg.appendChild(l);
  }
  for (const p of f) {
    const c = document.createElementNS(ns, 'circle');
    c.setAttribute('cx', p[0]); c.setAttribute('cy', p[1]); c.setAttribute('r', width * 0.9); c.setAttribute('fill', joint);
    svg.appendChild(c);
  }
  return f;
}

export function canvasHand(ctx, lm, w, h, color = '#2ee6a8') {
  ctx.lineWidth = Math.max(2, w / 260); ctx.strokeStyle = color; ctx.fillStyle = '#ffffff';
  ctx.beginPath();
  for (const [a, b] of CONNECTIONS) { ctx.moveTo(lm[a].x * w, lm[a].y * h); ctx.lineTo(lm[b].x * w, lm[b].y * h); }
  ctx.stroke();
  for (const p of lm) { ctx.beginPath(); ctx.arc(p.x * w, p.y * h, Math.max(2.5, w / 220), 0, Math.PI * 2); ctx.fill(); }
}

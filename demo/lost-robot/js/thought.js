// Draws what the filter was thinking, from a recorder's frame: the guesses,
// the beams, how well a guess fits, and the map. Used by the thinking view, the
// lessons and the workbench, so a mark means the same in all three. Shapes
// carry the meaning; colour only repeats it. Truth is drawn only when asked
// for ('real'), which the thinking view never does.
import { BEAM } from './record.js';
import { Memory } from './memory.js';
import { RES } from './world.js';

const TAU = Math.PI * 2;
export const GOOD = '255, 241, 216', POOR = '255, 138, 92', TRUE = '255, 196, 107', COLD = '128, 180, 212', INK = '5, 7, 10';
const clamp = (v, a = 0, b = 1) => Math.max(a, Math.min(b, v));
const PLAIN = 'ui-sans-serif, system-ui, sans-serif';

// A small label at a point, s device pixels to the metre, k device pixels to one on screen.
export function tag(ctx, x, y, text, s, k, color = '#fff', side = 1) {
  ctx.save();
  ctx.translate(x, y); ctx.scale(k / s, k / s);
  ctx.font = `600 13px ${PLAIN}`; ctx.textBaseline = 'middle'; ctx.textAlign = 'left';
  const w = ctx.measureText(text).width + 14, dx = side > 0 ? 22 : -22 - w, dy = -24;
  ctx.strokeStyle = color; ctx.lineWidth = 1.2; ctx.beginPath(); ctx.moveTo(0, 0); ctx.lineTo(side > 0 ? dx : dx + w, dy); ctx.stroke();
  ctx.fillStyle = `rgba(${INK}, 0.92)`; ctx.fillRect(dx, dy - 11, w, 22); ctx.strokeRect(dx, dy - 11, w, 22);
  ctx.fillStyle = color; ctx.fillText(text, dx + 7, dy + 0.5);
  ctx.restore();
}

// One scan laid out from one guess. Dot: ends on a wall it remembers. Cross:
// it does not. Open square: nothing was drawn there yet.
export function beams(ctx, fr, from, s, k, color, lines = 0.2) {
  const { ranges } = fr;
  if (!ranges || !from) return;
  const [x, y, th] = from.pose, n = ranges.length, u = k / s, fan = new Path2D(), dots = new Path2D(), marks = new Path2D();
  const tight = fr.fired > 60 ? 0.8 : 1.2;
  for (let q = 0; q < n; q++) {
    const r = ranges[q];
    if (!Number.isFinite(r)) continue;
    const a = th - Math.PI + (q * TAU) / n, ex = x + r * Math.cos(a), ey = y + r * Math.sin(a), d = 2.5 * u * tight, kind = from.beams[q];
    fan.moveTo(x, y); fan.lineTo(ex, ey);
    if (kind === BEAM.fits) { dots.moveTo(ex + d, ey); dots.arc(ex, ey, d, 0, TAU); }
    else if (kind === BEAM.misses) { const c = d * 1.5; marks.moveTo(ex - c, ey - c); marks.lineTo(ex + c, ey + c); marks.moveTo(ex - c, ey + c); marks.lineTo(ex + c, ey - c); }
    else marks.rect(ex - d, ey - d, d * 2, d * 2);
  }
  ctx.lineCap = 'round'; ctx.lineWidth = 1 * u; ctx.strokeStyle = `rgba(${color}, ${lines * (fr.fired > 60 ? 0.6 : 1.6)})`; ctx.stroke(fan);
  ctx.fillStyle = `rgba(${color}, 0.95)`; ctx.fill(dots);
  ctx.lineWidth = 1.3 * u; ctx.strokeStyle = `rgba(${color}, 0.9)`; ctx.stroke(marks);
}

// Guesses: an arrowhead each. Solid, or hollow if it fits much worse than the best.
export const fitsBadly = (fit, best) => fit < best * 0.7;
export function guesses(ctx, fr, s, k, alpha = 1) {
  const g = fr.guesses, u = k / s, solid = new Path2D(), hollow = new Path2D(), top = g.best ? g.best.fit : NaN;
  const size = clamp((fr.spread * s / k) * 0.3, 2.4, 5.5) * u; // smaller when they stand close, so that they can be told apart
  for (let i = 0; i < g.x.length; i++) {
    const c = Math.cos(g.th[i]) * size, d = Math.sin(g.th[i]) * size, x = g.x[i], y = g.y[i];
    const p = fitsBadly(g.fit[i], top) ? hollow : solid;
    p.moveTo(x + c * 1.5, y + d * 1.5); p.lineTo(x - c + d * 0.9, y - d - c * 0.9); p.lineTo(x - c - d * 0.9, y - d + c * 0.9); p.closePath();
  }
  ctx.lineJoin = 'round'; ctx.lineWidth = 2.2 * u; ctx.strokeStyle = `rgba(${INK}, ${0.8 * alpha})`; ctx.stroke(solid);
  ctx.fillStyle = `rgba(${GOOD}, ${0.9 * alpha})`; ctx.fill(solid);
  ctx.lineWidth = 1.3 * u; ctx.strokeStyle = `rgba(${POOR}, ${0.95 * alpha})`; ctx.stroke(hollow);
}

// The average of the guesses: where it takes itself to be, and draws from.
export function average(ctx, fr, s, k) {
  const [x, y] = fr.pose, u = k / s, r = Math.max(9 * u, 0.16);
  ctx.lineWidth = 1.6 * u; ctx.strokeStyle = `rgba(${COLD}, 1)`;
  ctx.setLineDash([4 * u, 3 * u]); ctx.beginPath(); ctx.arc(x, y, r, 0, TAU); ctx.stroke(); ctx.setLineDash([]);
}

export function real(ctx, fr, s, k) {
  const [x, y, th] = fr.real, u = k / s, r = Math.max(8 * u, 0.2);
  ctx.save(); ctx.translate(x, y); ctx.rotate(th);
  ctx.lineWidth = 2.4 * u; ctx.strokeStyle = `rgb(${TRUE})`;
  ctx.beginPath(); ctx.roundRect(-r, -r, r * 2, r * 2, r * 0.4); ctx.moveTo(r * 0.2, -r * 0.45); ctx.lineTo(r * 0.65, 0); ctx.lineTo(r * 0.2, r * 0.45); ctx.stroke();
  ctx.restore();
}

// A kept map, drawn like the remembered walls in play.
export class OldMap {
  constructor(grid) { this.grid = { width: grid.width, height: grid.height, res: grid.res, logOdds: null, version: 0 }; this.memory = new Memory(this.grid); }
  draw(ctx, logOdds, version, s, k, alpha = 1) {
    const g = this.grid; g.logOdds = logOdds; g.version = version;
    const m = this.memory.update(performance.now() / 1000, 30);
    ctx.globalAlpha = alpha; ctx.imageSmoothingEnabled = true;
    ctx.drawImage(m.image, 0, 0, g.width * RES, g.height * RES);
    ctx.lineCap = 'round'; ctx.strokeStyle = `rgb(${COLD})`; ctx.lineWidth = Math.max(0.02, (1.3 * k) / s); ctx.stroke(m.whole);
    ctx.globalAlpha = 1;
  }
}

// The picture beside a lesson: frames from..to, slowed, over and over.
export class Replay {
  constructor(recorder, lesson) {
    this.r = recorder; this.l = lesson; this.map = new OldMap(recorder.agent.grid); this.t = 0;
    // One framing for the whole moment, so that only the guesses move.
    let x0 = 1e9, y0 = 1e9, x1 = -1e9, y1 = -1e9;
    for (let i = lesson.from; i <= lesson.to; i++) {
      const f = recorder.frames[i], g = f.guesses, reach = i === lesson.at ? Math.min(2.2, f.range) : 1.1;
      for (let q = 0; q < g.x.length; q += 3) { x0 = Math.min(x0, g.x[q] - reach); x1 = Math.max(x1, g.x[q] + reach); y0 = Math.min(y0, g.y[q] - reach); y1 = Math.max(y1, g.y[q] + reach); }
    }
    this.box = [x0, y0, x1, y1];
  }

  card(c) { this.c = c; this.t = 0; }

  // Which frame is shown: slow through the moment, then a wait on what matters.
  step(dt, calm) {
    const { l, c } = this, hold = c.hold === undefined ? l.at : Math.max(c.hold, l.from);
    if (calm || c.hold !== undefined) return hold;
    this.t += dt;
    const len = (l.at - l.from + 1) * 0.064, speed = Math.max(0.5, len / 6), run = len / speed, t = this.t % (run + 2.2);
    return Math.min(l.at, l.from + Math.floor((t * speed) / 0.064));
  }

  draw(view, box, dt, calm) {
    const { ctx, dpr } = view, { l, c } = this, i = this.step(dt, calm), fr = this.r.frames[i], [x0, y0, x1, y1] = this.box;
    ctx.setTransform(1, 0, 0, 1, 0, 0); ctx.globalAlpha = 1; ctx.globalCompositeOperation = 'source-over';
    ctx.fillStyle = `rgb(${INK})`; ctx.fillRect(0, 0, view.el.width, view.el.height);
    ctx.save();
    ctx.beginPath(); ctx.rect(box.x * dpr, box.y * dpr, box.w * dpr, box.h * dpr); ctx.clip();
    const s = Math.min(box.w / (x1 - x0), box.h / (y1 - y0), 190) * dpr, cx = (box.x + box.w / 2) * dpr, cy = (box.y + box.h / 2) * dpr;
    ctx.setTransform(s, 0, 0, s, cx - ((x0 + x1) / 2) * s, cy - ((y0 + y1) / 2) * s);
    const on = (k) => c.show.includes(k);
    if (this.r.maps.length) this.map.draw(ctx, this.r.maps[fr.map], fr.map + 1, s, dpr, on('map') ? 1 : 0.5);
    if (on('beams')) beams(ctx, fr, fr.guesses.best, s, dpr, GOOD);
    if (on('pair') && fr.guesses.worst) {
      beams(ctx, fr, fr.guesses.worst, s, dpr, POOR, 0.14); beams(ctx, fr, fr.guesses.best, s, dpr, GOOD, 0.14);
    }
    if (on('guesses')) { if (calm) guesses(ctx, this.r.frames[l.a], s, dpr, 0.35); guesses(ctx, fr, s, dpr); }
    if (on('map') && !on('guesses')) average(ctx, fr, s, dpr);
    if (on('real')) { real(ctx, fr, s, dpr); tag(ctx, fr.real[0], fr.real[1], 'really here', s, dpr, `rgb(${TRUE})`, fr.real[0] > (x0 + x1) / 2 ? -1 : 1); }
    if (on('pair') && fr.guesses.worst) {
      const a = fr.guesses.best.pose, b = fr.guesses.worst.pose, left = b[0] < a[0] ? -1 : 1;
      tag(ctx, b[0], b[1], `fits ${Math.round(fr.guesses.worst.fit * 100)}%`, s, dpr, `rgb(${POOR})`, left); tag(ctx, a[0], a[1], `fits ${Math.round(fr.guesses.best.fit * 100)}%`, s, dpr, `rgb(${GOOD})`, -left);
    }
    ctx.restore();
    return fr;
  }
}

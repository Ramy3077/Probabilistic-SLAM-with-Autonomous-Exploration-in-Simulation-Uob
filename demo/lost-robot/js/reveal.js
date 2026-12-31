// The end of a floor: the building as it was, laid over the one you believed
// in. Two robots set off together, the one you thought you were and the one
// you were, and the true walls light up only as the real one passes them.
// This is the only drawing code that reads the truth.
import { RES } from './world.js';
import { INK, DOOR, WARM } from './render.js';
import * as R from './rules.js';

const TAU = Math.PI * 2, STEPS = 60, REACH = 2.4;
const TRUE = '255, 196, 107', MINE = '160, 214, 244';
const clamp = (v, a = 0, b = 1) => Math.max(a, Math.min(b, v));

export class Reveal {
  constructor(game, agent) {
    this.game = game; this.agent = agent;
    const trail = this.trail = agent.trail, n = trail.length;
    this.seconds = 3.6 + Math.min(4.4, n * 0.022);
    this.worst = 0;
    trail.forEach((p, i) => { if (this.gap(i) > this.gap(this.worst)) this.worst = i; });
    // Which moment of the walk first brings each piece of wall near.
    const { occ, width: W, height: H } = game.world;
    this.body = Array.from({ length: STEPS + 1 }, () => new Path2D());
    this.edge = Array.from({ length: STEPS + 1 }, () => new Path2D());
    const when = new Uint8Array(W * H).fill(STEPS);
    for (let c = 0; c < occ.length; c++) {
      if (!occ[c]) continue;
      const x = ((c % W) + 0.5) * RES, y = (((c / W) | 0) + 0.5) * RES;
      for (let i = 0; i < n; i++) if (Math.hypot(trail[i][2] - x, trail[i][3] - y) < REACH) { when[c] = Math.min(STEPS - 1, Math.floor((i / n) * STEPS)); break; }
    }
    const solid = (i, j) => i >= 0 && j >= 0 && i < H && j < W && occ[i * W + j] === 1;
    for (let i = 0; i < H; i++) for (let j = 0; j < W; j++) {
      if (!solid(i, j)) continue;
      const k = when[i * W + j], e = this.edge[k], x = j * RES, y = i * RES;
      let run = 1;
      if (!(solid(i, j - 1) && when[i * W + j - 1] === k)) { while (solid(i, j + run) && when[i * W + j + run] === k) run++; this.body[k].rect(x, y, run * RES, RES); }
      if (!solid(i - 1, j)) { e.moveTo(x, y); e.lineTo(x + RES, y); }
      if (!solid(i + 1, j)) { e.moveTo(x, y + RES); e.lineTo(x + RES, y + RES); }
      if (!solid(i, j - 1)) { e.moveTo(x, y); e.lineTo(x, y + RES); }
      if (!solid(i, j + 1)) { e.moveTo(x + RES, y); e.lineTo(x + RES, y + RES); }
    }
  }

  gap(i) { const p = this.trail[i]; return p ? Math.hypot(p[0] - p[2], p[1] - p[3]) : 0; }

  // Where the replay is at k (0..1): a position along the trail.
  at(k) { return clamp((k - 0.12) / 0.66) * Math.max(0, this.trail.length - 1); }

  // mode: 'mine' | 'both' | 'true'
  draw(view, mode, k, box, now) {
    const { ctx, dpr } = view, { game, agent, trail } = this, world = game.world, n = trail.length;
    ctx.setTransform(1, 0, 0, 1, 0, 0);
    ctx.globalCompositeOperation = 'source-over'; ctx.globalAlpha = 1;
    ctx.fillStyle = INK; ctx.fillRect(0, 0, view.el.width, view.el.height);
    const W = world.width * RES, H = world.height * RES;
    // A long building stands on end on a tall screen, if that makes it much larger.
    const flat = Math.min(box.w / W, box.h / H, 110), tall = Math.min(box.w / H, box.h / W, 110);
    const up = tall > flat * 1.2, s = up ? tall : flat, cx = box.x + box.w / 2, cy = box.y + box.h / 2;
    if (up) ctx.setTransform(0, dpr * s, -dpr * s, 0, dpr * (cx + (H * s) / 2), dpr * (cy - (W * s) / 2));
    else ctx.setTransform(dpr * s, 0, 0, dpr * s, dpr * (cx - (W * s) / 2), dpr * (cy - (H * s) / 2));
    const mine = mode !== 'true', truth = mode !== 'mine', at = this.at(k), i = Math.floor(at), f = at - i;
    const spot = (a) => { const p = trail[i], q = trail[Math.min(n - 1, i + 1)]; return [p[a] + (q[a] - p[a]) * f, p[a + 1] + (q[a + 1] - p[a + 1]) * f]; };
    const me = n ? spot(0) : [0, 0], real = n ? spot(2) : [0, 0];

    if (mine) view.remembered(ctx, agent, s * dpr, clamp(k / 0.1) * (truth ? 0.8 : 1), now);
    if (truth) {
      const front = (at / Math.max(1, n - 1)) * STEPS, rest = clamp((k - 0.8) / 0.16);
      const lit = ctx.createRadialGradient(real[0], real[1], 0.1, real[0], real[1], REACH * 1.3);
      const on = clamp((k - 0.1) / 0.06);
      lit.addColorStop(0, `rgba(${TRUE},${0.34 * on})`); lit.addColorStop(1, `rgba(${TRUE},0)`);
      ctx.globalCompositeOperation = 'lighter';
      ctx.fillStyle = lit; ctx.fillRect(real[0] - 4, real[1] - 4, 8, 8);
      ctx.lineCap = 'round';
      for (let q = 0; q <= STEPS; q++) {
        const a = q === STEPS ? rest * 0.6 : clamp(front - q + 1) * on;
        if (a <= 0) continue;
        const hot = q === STEPS ? 0 : clamp(1 - (front - q) / 7) * (k < 0.8 ? 1 : 0);
        ctx.globalAlpha = a * (0.3 + 0.4 * hot); ctx.fillStyle = `rgb(${TRUE})`; ctx.fill(this.body[q]);
        if (hot > 0) { ctx.globalAlpha = a * hot * 0.3; ctx.lineWidth = 9 / s; ctx.strokeStyle = `rgb(${TRUE})`; ctx.stroke(this.edge[q]); }
        ctx.globalAlpha = a; ctx.lineWidth = (1.3 + hot) / s; ctx.strokeStyle = hot > 0.4 ? '#fff1d4' : `rgb(${TRUE})`; ctx.stroke(this.edge[q]);
      }
      ctx.globalCompositeOperation = 'source-over'; ctx.globalAlpha = 1;
    }
    this._door(ctx, world, s, truth ? clamp((k - 0.7) / 0.1) : 0);
    if (!n) return;

    const line = (a, color, dash) => {
      ctx.strokeStyle = color; ctx.lineWidth = 2.2 / s; ctx.lineJoin = 'round'; ctx.lineCap = 'round'; ctx.setLineDash(dash.map((d) => d / s));
      ctx.beginPath(); ctx.moveTo(trail[0][a], trail[0][a + 1]);
      for (let q = 1; q <= i; q++) ctx.lineTo(trail[q][a], trail[q][a + 1]);
      ctx.lineTo(...spot(a));
      ctx.stroke(); ctx.setLineDash([]);
    };
    if (truth) line(2, `rgba(${TRUE},0.95)`, []);
    if (mine) line(0, `rgba(${MINE},0.95)`, [6, 5]);
    if (mode === 'both') {
      // The thread between them, and where it was longest.
      const w = trail[this.worst], far = this.gap(this.worst);
      if (far > 0.3 && at >= this.worst) this._thread(ctx, w, [w[2], w[3]], s, `${far.toFixed(1)} m`, clamp((at - this.worst) / 4) || (k >= 1 ? 1 : 0), up, W, H);
      const gap = Math.hypot(me[0] - real[0], me[1] - real[1]);
      if (gap > 0.12) { ctx.strokeStyle = 'rgba(255,255,255,0.8)'; ctx.lineWidth = 1.6 / s; ctx.beginPath(); ctx.moveTo(...me); ctx.lineTo(...real); ctx.stroke(); }
    }
    if (game.person && truth && !game.person.found) { ctx.fillStyle = `rgb(${WARM})`; ctx.beginPath(); ctx.arc(game.person.at[0], game.person.at[1], Math.max(0.16, 5 / s), 0, TAU); ctx.fill(); }
    // Someone found walks a few steps behind the real you, to the end.
    if (game.person?.found && agent === game.me && truth && i >= game.person.from) {
      const p = trail[Math.max(game.person.from, i - 5)], q = Math.max(0.12, 5 / s), g = ctx.createRadialGradient(p[2], p[3], 0, p[2], p[3], q * 5);
      g.addColorStop(0, `rgba(${WARM},0.6)`); g.addColorStop(1, `rgba(${WARM},0)`);
      ctx.fillStyle = g; ctx.fillRect(p[2] - q * 5, p[3] - q * 5, q * 10, q * 10);
      ctx.fillStyle = `rgb(${WARM})`; ctx.beginPath(); ctx.arc(p[2], p[3], q, 0, TAU); ctx.fill();
    }
    // Two robots: a hollow one where you believed, a solid one where you were.
    const face = (a) => { let q = Math.min(n - 1, i + 1), p = Math.max(0, q - 3); while (p > 0 && Math.hypot(trail[q][a] - trail[p][a], trail[q][a + 1] - trail[p][a + 1]) < 0.12) p--; return Math.atan2(trail[q][a + 1] - trail[p][a + 1], trail[q][a] - trail[p][a]); };
    const size = Math.max(1, 26 / (0.45 * s)), r = 0.225 * size;
    if (truth) { ctx.save(); ctx.translate(...real); ctx.rotate(face(2)); ctx.scale(size, size); view.robot.draw(ctx, now, true); ctx.restore(); }
    if (mine) {
      ctx.save(); ctx.translate(...me); ctx.rotate(face(0));
      ctx.strokeStyle = `rgb(${MINE})`; ctx.lineWidth = 1.8 / s; ctx.setLineDash([4 / s, 3 / s]);
      ctx.beginPath(); ctx.roundRect(-r, -r, r * 2, r * 2, r * 0.45); ctx.stroke(); ctx.setLineDash([]);
      ctx.beginPath(); ctx.moveTo(r * 0.25, -r * 0.4); ctx.lineTo(r * 0.6, 0); ctx.lineTo(r * 0.25, r * 0.4); ctx.stroke();
      ctx.restore();
    }
  }

  _thread(ctx, a, b, s, text, k, up, W, H) {
    ctx.globalAlpha = k;
    ctx.strokeStyle = '#fff'; ctx.lineWidth = 1.4 / s;
    ctx.beginPath(); ctx.moveTo(a[0], a[1]); ctx.lineTo(b[0], b[1]); ctx.stroke();
    ctx.fillStyle = '#fff';
    for (const p of [a, b]) { ctx.beginPath(); ctx.arc(p[0], p[1], 3 / s, 0, TAU); ctx.fill(); }
    ctx.font = '600 13px ui-sans-serif, system-ui, sans-serif'; ctx.textAlign = 'center'; ctx.textBaseline = 'middle';
    const tw = (ctx.measureText(text).width / 2 + 7) / s, off = up ? tw + 8 / s : 18 / s;
    const mx = (a[0] + b[0]) / 2, my = (a[1] + b[1]) / 2;
    ctx.save();
    if (up) { ctx.translate(clamp(mx, 10 / s, W - 10 / s), my + off > H - tw ? my - off : my + off); ctx.rotate(-Math.PI / 2); }
    else ctx.translate(clamp(mx, tw, W - tw), my - off < 10 / s ? my + off : my - off);
    ctx.fillStyle = 'rgba(5,7,10,0.92)'; ctx.beginPath(); ctx.rect(-tw, -10 / s, tw * 2, 20 / s); ctx.fill();
    ctx.strokeStyle = 'rgba(255,255,255,0.5)'; ctx.lineWidth = 1 / s; ctx.stroke();
    // Letters at their real size: WebKit drops the point from ones under a pixel.
    ctx.scale(1 / s, 1 / s); ctx.fillStyle = '#fff'; ctx.fillText(text, 0, 0.5);
    ctx.restore();
    ctx.globalAlpha = 1;
  }

  _door(ctx, world, s, k) {
    if (k <= 0) return;
    const [x, y] = world.exit;
    ctx.globalAlpha = k;
    const g = ctx.createRadialGradient(x, y, 0, x, y, 1.4);
    g.addColorStop(0, `rgba(${DOOR},0.35)`); g.addColorStop(1, `rgba(${DOOR},0)`);
    ctx.fillStyle = g; ctx.fillRect(x - 1.4, y - 1.4, 2.8, 2.8);
    ctx.strokeStyle = `rgb(${DOOR})`; ctx.lineWidth = 2 / s;
    ctx.beginPath(); ctx.arc(x, y, R.RING, 0, TAU); ctx.stroke();
    ctx.globalAlpha = 1;
  }
}

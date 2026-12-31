// Everything on the canvas during play. The world is never drawn directly:
// walls, light and robot are drawn once per sampled particle, at the pose that
// particle believes in. When the filter is sure the copies stack into one
// white scene; when it is not, they come apart and the colours with them.
//
// Nothing here may read body.pose, error or world.occ: the true building
// appears only in reveal.js, after the floor has ended. Decoration (dust,
// seams, texture) hangs on the robot's own map, so it cannot give it away.
import { RES, CELL } from './world.js';
import { detectFrontiers } from './explorer.js';
import { Memory } from './memory.js';
import { Robot } from './robot.js';
import * as R from './rules.js';

const GHOSTS = 24;
export const INK = '#05070a';
// Three tints that add up to a warm white where the copies agree.
const TINTS = [[255, 92, 58], [96, 222, 128], [112, 138, 255]];
const LAMP = [[255, 112, 62], [118, 200, 110], [96, 128, 190]]; // the same, warmer, for the floor
// Shares of each channel, so three stacked copies give back the true colour.
const SPLIT = [[0.8, 0.2, 0.14], [0.12, 0.6, 0.24], [0.08, 0.2, 0.62]];
const COLD = [128, 180, 212]; // remembered walls
export const DOOR = '143, 240, 200';
export const WARM = '255, 170, 120';
const TAU = Math.PI * 2;
const SIZE = 1.14; // the robot is drawn a little larger than it is
const MOTES = 70, SWEEP = 1.5, KEEP = 2.6; // dust; s per turn of the laser; s a return glows

const lerp = (a, b, t) => a + (b - a) * t;
const lerpAngle = (a, b, t) => a + Math.atan2(Math.sin(b - a), Math.cos(b - a)) * t;
const clamp = (v, a = 0, b = 1) => Math.max(a, Math.min(b, v));
const canvas = (w, h) => Object.assign(document.createElement('canvas'), { width: w, height: h });

export class Renderer {
  constructor(el) {
    this.el = el;
    this.ctx = el.getContext('2d', { alpha: false });
    this.light = canvas(8, 8);
    this.lctx = this.light.getContext('2d');
    this.bloom = canvas(8, 8);
    this.bctx = this.bloom.getContext('2d');
    this.calm = false; // reduced motion
    this.focus = [0.5, 0.5]; // where on the screen the robot sits
    this.axis = [1, 0];
    this.memory = new Map();
    this.robot = new Robot();
    this.skins = [0, 1, 2, 3].map(() => canvas(8, 8));
    this.quality = 1;
    this.slow = 0;
    this.sharp = false; // full resolution for still pictures
    this.glow = TINTS.map(([r, g, b]) => this._spot(r, g, b));
    this.mote = this._spot(255, 232, 196);
    this.warm = this._spot(255, 206, 150);
    this.reset();
    this.resize();
  }

  _spot(r, g, b) {
    const c = canvas(32, 32), x = c.getContext('2d'), f = x.createRadialGradient(16, 16, 0, 16, 16, 16);
    f.addColorStop(0, 'rgba(255,255,255,1)'); f.addColorStop(0.16, `rgba(${r},${g},${b},0.9)`);
    f.addColorStop(0.45, `rgba(${r},${g},${b},0.2)`); f.addColorStop(1, `rgba(${r},${g},${b},0)`);
    x.fillStyle = f; x.fillRect(0, 0, 32, 32);
    return c;
  }

  // A machine this slow also goes without concrete, bloom and most echoes.
  get thrift() { return this.quality < 0.7; }

  // Trade sharpness for smoothness when frames stay slow (under ~32 a second).
  pace(dt) {
    this.slow = Math.max(0, this.slow + (dt > 0.031 ? 1 : -0.5));
    if (this.slow > 40 && this.dpr > 0.6) { this.quality *= 0.75; this.slow = 0; this.resize(); }
  }

  resize() {
    const dpr = Math.min(2, window.devicePixelRatio || 1) * (this.sharp ? 1 : this.quality);
    this.w = this.el.clientWidth; this.h = this.el.clientHeight; this.dpr = dpr;
    this.el.width = Math.round(this.w * dpr); this.el.height = Math.round(this.h * dpr);
    const soft = this.thrift ? 4.5 : 3; // the light has no edges to lose
    this.light.width = Math.ceil(this.w / soft); this.light.height = Math.ceil(this.h / soft);
    this.bloom.width = Math.ceil(this.w / 14); this.bloom.height = Math.ceil(this.h / 14);
  }

  reset() {
    this.cam = null; this.memory.clear(); this.robot.reset();
    this.returns = []; this.sweep = -Math.PI; this.turn = 0; this.doubt = 0; this.healed = 9; this.motes = null;
    this.shake = 0; this.push = [0, 0]; this.lead = [0, 0]; this.sparks = [];
  }

  // --- things that happened ---
  bump(game) {
    this.robot.hit();
    const th = game.me.pose[2], s = Math.sign(game.me.body.v) || 1;
    this.shake = 1; this.push = [Math.cos(th) * s, Math.sin(th) * s];
    if (this.calm) return;
    const [x, y] = game.me.pose;
    for (let i = 0; i < 16; i++) {
      const a = th + (s < 0 ? Math.PI : 0) + (Math.random() - 0.5) * 2.2, u = 0.4 + Math.random() * 1.5;
      this.sparks.push({ x: x + Math.cos(a) * 0.22, y: y + Math.sin(a) * 0.22, vx: -Math.cos(a) * u * 0.6 + (Math.random() - 0.5), vy: -Math.sin(a) * u * 0.6 + (Math.random() - 0.5), age: 0, life: 0.25 + Math.random() * 0.45 });
    }
  }

  heal() { this.healed = 0; this.robot.cheer(); }

  remember(agent, now, rate) {
    let m = this.memory.get(agent);
    if (!m) this.memory.set(agent, m = new Memory(agent.grid));
    return m.update(now, rate);
  }

  // One agent's map in the current transform, s pixels to the metre.
  remembered(ctx, agent, s, alpha = 1, now = performance.now() / 1000, rate = 6) {
    const m = this.remember(agent, now, rate), g = agent.grid;
    ctx.imageSmoothingEnabled = true;
    ctx.imageSmoothingQuality = 'low'; // 'high' cost 30 ms a frame without a GPU
    ctx.globalAlpha = alpha;
    ctx.drawImage(m.image, 0, 0, g.width * RES, g.height * RES);
    ctx.strokeStyle = 'rgba(120,170,200,0.13)'; ctx.lineWidth = 1 / s;
    ctx.stroke(m.seams);
    ctx.lineCap = 'round'; ctx.strokeStyle = `rgb(${COLD})`; ctx.lineWidth = Math.max(0.02, 1.2 / s);
    ctx.stroke(m.whole);
    ctx.globalAlpha = 1;
    return m;
  }

  // --- the sampled particles, drawn as "you could be here" ---
  ghosts(filter, t) {
    const { n, w } = filter, out = [];
    let c = w[0], j = 0;
    for (let i = 0; i < GHOSTS; i++) {
      const u = (i + 0.5) / GHOSTS;
      while (c < u && j < n - 1) c += w[++j];
      out.push({ x: lerp(filter.px[j], filter.x[j], t), y: lerp(filter.py[j], filter.y[j], t), th: lerpAngle(filter.pth[j], filter.th[j], t) });
    }
    // Colour by position along the direction in which the guesses disagree.
    let mx = 0, my = 0, xx = 0, yy = 0, xy = 0;
    for (const g of out) { mx += g.x / GHOSTS; my += g.y / GHOSTS; }
    for (const g of out) { const a = g.x - mx, b = g.y - my; xx += a * a; yy += b * b; xy += a * b; }
    const ang = 0.5 * Math.atan2(2 * xy, xx - yy);
    let ax = Math.cos(ang), ay = Math.sin(ang);
    if (ax * this.axis[0] + ay * this.axis[1] < 0) { ax = -ax; ay = -ay; }
    this.axis = [ax, ay];
    for (const g of out) g.k = (g.x - mx) * ax + (g.y - my) * ay;
    out.sort((p, q) => p.k - q.k);
    out.forEach((g, i) => { g.tint = Math.min(2, Math.floor((i * 3) / GHOSTS)); });
    out.mean = [mx, my];
    // How far each colour stands from the middle: this is what tears the map.
    out.off = [0, 1, 2].map((k) => {
      const mine = out.filter((g) => g.tint === k);
      return [mine.reduce((a, g) => a + g.x - mx, 0) / mine.length, mine.reduce((a, g) => a + g.y - my, 0) / mine.length];
    });
    out.radius = Math.max(...out.map((g) => Math.hypot(g.x - mx, g.y - my)));
    return out;
  }

  // What the laser saw, in the robot's own frame: the lit floor, the wall
  // faces rising behind it, and the line where they meet.
  shape(agent) {
    const { scan, range } = agent;
    if (agent._shapeFor === scan) return agent._shape;
    const light = new Path2D(), walls = new Path2D(), faces = new Path2D(), tops = new Path2D();
    if (scan) {
      const { ranges, angleMin, angleInc } = scan;
      let px = 0, py = 0, had = false, first = true, step = 1;
      while (Number.isNaN(ranges[step])) step++;
      const up = (x, y) => { const d = Math.hypot(x, y) || 1, k = 1 + (0.13 + 0.035 * d) / d; return [x * k, y * k]; };
      for (let k = 0; k <= ranges.length; k += step) {
        const r = ranges[k % ranges.length], hit = Number.isFinite(r);
        const a = angleMin + k * angleInc, d = hit ? r : range;
        const x = d * Math.cos(a), y = d * Math.sin(a);
        if (first) light.moveTo(x, y); else light.lineTo(x, y);
        first = false;
        if (hit) {
          if (had && Math.hypot(x - px, y - py) < 0.12 + d * angleInc * step * 3) {
            walls.moveTo(px, py); walls.lineTo(x, y);
            const [ax, ay] = up(px, py), [bx, by] = up(x, y);
            faces.moveTo(px, py); faces.lineTo(x, y); faces.lineTo(bx, by); faces.lineTo(ax, ay); faces.closePath();
            tops.moveTo(ax, ay); tops.lineTo(bx, by);
          } else { walls.moveTo(x, y); walls.lineTo(x + 0.01, y); }
        }
        px = x; py = y; had = hit;
      }
      light.closePath();
    }
    agent._shapeFor = scan;
    return (agent._shape = { light, walls, faces, tops });
  }

  camera(ghosts, dt, game) {
    const base = Math.min(this.w / 5.9, this.h / 6.9, 142);
    const room = Math.min(this.w, this.h) * 0.4;
    const v = game.me.body.v, th = game.me.pose[2], run = clamp((Math.abs(v) - R.WALK) / (R.RUN - R.WALK));
    const zoom = Math.min(base * (1 - 0.1 * run), room / (ghosts.radius + 0.6));
    // Looks a little ahead of where you are going, and is slower than you are.
    const ahead = this.calm ? 0 : clamp(1 - ghosts.radius);
    const lx = Math.cos(th) * v * 0.42 * ahead, ly = Math.sin(th) * v * 0.42 * ahead;
    const kl = 1 - Math.exp(-dt * 2.4);
    this.lead[0] += (lx - this.lead[0]) * kl; this.lead[1] += (ly - this.lead[1]) * kl;
    const [x, y] = ghosts.mean;
    if (!this.cam) this.cam = { x, y, s: zoom };
    const k = this.calm ? 1 : 1 - Math.exp(-dt * 7), kz = this.calm ? 1 : 1 - Math.exp(-dt * 2.2);
    this.cam.x += (x + this.lead[0] - this.cam.x) * k; this.cam.y += (y + this.lead[1] - this.cam.y) * k;
    this.cam.s += (zoom - this.cam.s) * kz;
    this.shake = Math.max(0, this.shake - dt * 3.2);
    if (this.calm) this.shake = 0;
    const q = this.shake * this.shake * Math.cos((1 - this.shake) * 26) * 9;
    this.midX = this.w * this.focus[0] - this.push[0] * q; this.midY = this.h * this.focus[1] - this.push[1] * q;
    return this.cam;
  }

  toScreen(x, y) { const c = this.cam; return [(x - c.x) * c.s + this.midX, (y - c.y) * c.s + this.midY]; }

  world(ctx, k = 1) {
    const c = this.cam;
    ctx.setTransform(k * c.s, 0, 0, k * c.s, k * (this.midX - c.x * c.s), k * (this.midY - c.y * c.s));
  }

  // t: 0..1 between two ticks. now: seconds, for things that breathe.
  // scene: {heading, lamp: 0..1, gone: 0..1} for steering and for the fades.
  draw(game, t, dt, now, stick = null, scene = {}) {
    const { ctx, lctx, dpr } = this, me = game.me;
    const ghosts = this.ghosts(me.filter, t);
    const cam = this.camera(ghosts, dt, game);
    this.robot.update(game, scene.heading, dt, this.calm);
    const low = game.battery / game.capacity;
    const flick = game.flicker && !this.calm ? 0.55 + 0.45 * Math.abs(Math.sin(now * 23) * Math.sin(now * 9)) : 1;
    const lamp = me.lamp * flick * (scene.lamp ?? 1);
    // Doubt, eased, so that the world gives way and mends instead of snapping.
    const want = me.plan ? 0 : game.feeling === 'lost' ? clamp(0.45 + me.filter.spread) : clamp((me.filter.spread - 0.07) / 0.5);
    this.doubt += (want - this.doubt) * (this.calm ? 1 : 1 - Math.exp(-dt * (want > this.doubt ? 5 : 7)));
    this.healed += dt;

    ctx.setTransform(1, 0, 0, 1, 0, 0);
    ctx.globalCompositeOperation = 'source-over';
    ctx.globalAlpha = 1;
    ctx.fillStyle = INK;
    ctx.fillRect(0, 0, this.el.width, this.el.height);

    this.recall(ctx, me, ghosts, now, dpr, (scene.lamp ?? 1) * 0.55 + 0.45);
    this.wetFloor(ctx, game, now);
    this.lamplight(ctx, lctx, me, ghosts, cam, lamp, dpr);
    this.echoes(ctx, me, ghosts, dt, lamp);
    this.dust(ctx, me, ghosts, now, lamp);

    this.world(ctx, dpr);
    this.door(ctx, game, now);
    this.someone(ctx, game, now);
    this.you(ctx, ghosts, cam, now, dpr);
    this.debris(ctx, dt);
    this.mend(ctx, ghosts);
    this.knock(ctx, game, ghosts);
    this.pointer(ctx, game, dpr);

    // The dark closes in as the battery runs down.
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    const close = low < 0.25 && !game.rival ? 1 - low / 0.25 : 0;
    const beat = close && !this.calm ? 0.03 * Math.pow(Math.max(0, Math.sin(now * (3 + 3 * close))), 8) : 0;
    const rad = Math.hypot(this.w, this.h) / 2;
    const v = ctx.createRadialGradient(this.midX, this.midY, rad * (0.42 - 0.2 * close + beat), this.midX, this.midY, rad * (1.02 - 0.3 * close + beat));
    v.addColorStop(0, 'rgba(5,7,10,0)'); v.addColorStop(1, 'rgba(5,7,10,0.96)');
    ctx.fillStyle = v; ctx.fillRect(0, 0, this.w, this.h);
    this.grain(ctx, now);
    if (stick) this.stick(ctx, stick);
    if (scene.gone > 0) this.leave(ctx, game, scene.gone);
  }

  // What you remember: cold, drafted, and only as whole as you are sure. In
  // doubt it parts into the same three colours, by how far the guesses really
  // stand apart, and the walls come loose in plates.
  recall(ctx, me, ghosts, now, dpr, dim) {
    const m = this.remember(me, now), g = me.grid, d = this.doubt, s = this.cam.s * dpr;
    this.world(ctx, dpr);
    ctx.imageSmoothingEnabled = true; ctx.imageSmoothingQuality = 'low';
    ctx.globalAlpha = dim * (1 - 0.35 * d);
    ctx.drawImage(m.image, 0, 0, g.width * RES, g.height * RES);
    ctx.lineCap = 'round';
    ctx.strokeStyle = 'rgba(130,180,210,0.15)'; ctx.lineWidth = 1.2 / s;
    if (d < 0.6 && !this.thrift) ctx.stroke(m.seams);
    ctx.lineWidth = Math.max(0.018, 1.3 / s);
    const mend = this.healed < 1 ? 1 - this.healed : 0;
    if (d < 0.015) {
      ctx.globalAlpha = dim * Math.min(1, 0.72 + 0.28 * mend);
      ctx.strokeStyle = `rgb(${COLD.map((c) => Math.round(c + (255 - c) * mend * 0.6))})`;
      ctx.stroke(m.whole);
      ctx.globalAlpha = 1;
      return;
    }
    const seen = [this.w / this.cam.s / 2 + 1.5, this.h / this.cam.s / 2 + 1.5], near = m.plates.filter((p) => Math.abs(p.x - this.cam.x) < seen[0] * 1.5 && Math.abs(p.y - this.cam.y) < seen[1] * 1.5);
    ctx.globalCompositeOperation = 'lighter';
    ctx.globalAlpha = dim * 0.85;
    for (let k = 0; k < 3; k++) {
      let [ox, oy] = ghosts.off[k];
      const len = Math.hypot(ox, oy), cap = Math.min(len, 0.3) / (len || 1);
      ox *= cap; oy *= cap;
      ctx.strokeStyle = `rgb(${COLD.map((c, i) => Math.min(255, Math.round(c * SPLIT[k][i] * 1.5)))})`;
      for (const p of near) {
        const drift = this.calm ? 0 : Math.sin(now * (0.9 + 0.5 * p.w) + p.u * 9) * 0.3;
        this.world(ctx, dpr);
        ctx.translate(p.x + ox + (p.u + drift) * d * 0.16, p.y + oy + (p.v - drift) * d * 0.16);
        ctx.rotate((p.w + drift * 0.5) * d * 0.13);
        ctx.translate(-p.x, -p.y);
        ctx.stroke(p.path);
      }
    }
    ctx.globalCompositeOperation = 'source-over';
    ctx.globalAlpha = 1;
    this.world(ctx, dpr);
  }

  // What you see: once per guess.
  lamplight(ctx, lctx, me, ghosts, cam, lamp, dpr) {
    const { light, walls, faces, tops } = this.shape(me);
    const lk = this.light.width / this.w;
    // Few guesses, drawn strongly: faint copies would band in 8-bit colour.
    const some = ghosts.radius < (this.thrift ? 0.16 : 0.08) ? [ghosts[4], ghosts[12], ghosts[20]] : ghosts.filter((_, i) => i % 2 === 0);
    lctx.setTransform(1, 0, 0, 1, 0, 0);
    lctx.globalCompositeOperation = 'source-over';
    lctx.globalAlpha = 1;
    lctx.fillStyle = '#000';
    lctx.fillRect(0, 0, this.light.width, this.light.height);
    if (!me.scan || lamp < 0.01) return;
    lctx.globalCompositeOperation = 'lighter';
    const beam = (stops) => LAMP.map(([r, q, b]) => {
      const f = lctx.createRadialGradient(0, 0, 0.1, 0, 0, me.range * 1.05);
      for (const [at, a] of stops) f.addColorStop(at, `rgba(${r},${q},${b},${a})`);
      return f;
    });
    const floor = beam([[0, 0.95], [0.3, 0.44], [0.7, 0.16], [1, 0.02]]), face = beam([[0, 0.62], [0.4, 0.42], [1, 0.1]]);
    const each = (paint) => {
      for (const p of some) {
        this.world(lctx, lk);
        lctx.translate(p.x, p.y); lctx.rotate(p.th);
        paint(p);
      }
    };
    lctx.globalAlpha = (1 / some.length) * lamp;
    each((p) => { lctx.fillStyle = floor[p.tint]; lctx.fill(light); });
    // Worn concrete: the light shows it, the dark does not.
    if (!this.thrift) {
      if (!this.stone) this.stone = this._stone(lctx);
      lctx.globalCompositeOperation = 'multiply'; lctx.globalAlpha = 1;
      this.world(lctx, lk); lctx.scale(0.0125, 0.0125);
      lctx.fillStyle = this.stone;
      const span = 1.2 / 0.0125 / cam.s;
      lctx.fillRect((cam.x / 0.0125) - this.w * span, (cam.y / 0.0125) - this.h * span, this.w * span * 2, this.h * span * 2);
    }
    lctx.globalCompositeOperation = 'lighter';
    lctx.globalAlpha = (0.95 / some.length) * lamp;
    each((p) => { lctx.fillStyle = face[p.tint]; lctx.fill(faces); });
    // The glow around the walls is soft anyway, so it is drawn small too.
    lctx.lineCap = 'round'; lctx.lineWidth = 7 / cam.s;
    each((p) => { const [r, q, b] = TINTS[p.tint]; lctx.strokeStyle = `rgba(${r},${q},${b},0.3)`; lctx.stroke(walls); });
    lctx.globalAlpha = 1;

    // The top edge of the wall, and bloom: the same light again, very small and
    // so very soft. Both are added here, where a pixel is nine times cheaper.
    lctx.lineCap = 'butt'; lctx.lineWidth = 2.6 / cam.s; lctx.globalAlpha = 1;
    if (!this.thrift) each((p) => { const [r, q, b] = TINTS[p.tint]; lctx.strokeStyle = `rgba(${r},${q},${b},${(1.3 / some.length) * lamp})`; lctx.stroke(tops); });
    const { bctx, bloom } = this;
    if (!this.thrift) {
      bctx.globalCompositeOperation = 'copy';
      bctx.drawImage(this.light, 0, 0, bloom.width, bloom.height);
      lctx.setTransform(1, 0, 0, 1, 0, 0); lctx.globalAlpha = 0.26;
      lctx.drawImage(bloom, 0, 0, this.light.width, this.light.height);
    }
    lctx.globalAlpha = 1;

    ctx.setTransform(1, 0, 0, 1, 0, 0);
    ctx.globalCompositeOperation = 'lighter';
    ctx.drawImage(this.light, 0, 0, this.el.width, this.el.height);
    ctx.lineCap = 'round';
    const few = this.thrift || ghosts.radius < 0.25 ? some : ghosts; // stacked copies need not all be drawn
    const pass = (path, width, alpha) => {
      ctx.lineWidth = width / cam.s;
      for (const p of few) {
        this.world(ctx, dpr);
        ctx.translate(p.x, p.y); ctx.rotate(p.th);
        const [r, q, b] = TINTS[p.tint];
        ctx.strokeStyle = `rgba(${r},${q},${b},${alpha * lamp})`;
        ctx.stroke(path);
      }
    };
    pass(walls, 2, 3 / few.length); // a third of them share a tint: 3 / n makes it exactly full
    ctx.globalCompositeOperation = 'source-over';
  }

  _stone(ctx) {
    const n = 256, c = canvas(n, n), x = c.getContext('2d'), img = x.createImageData(n, n), v = new Float32Array(n * n);
    // Value noise that wraps, in four sizes.
    for (const [cells, amp] of [[4, 40], [8, 34], [32, 26], [128, 24]]) {
      const g = Array.from({ length: cells * cells }, Math.random), k = cells / n;
      for (let i = 0; i < n; i++) for (let j = 0; j < n; j++) {
        const a = i * k, b = j * k, i0 = a | 0, j0 = b | 0, u = a - i0, w = b - j0, i1 = (i0 + 1) % cells, j1 = (j0 + 1) % cells;
        v[i * n + j] += amp * lerp(lerp(g[i0 * cells + j0], g[i0 * cells + j1], w), lerp(g[i1 * cells + j0], g[i1 * cells + j1], w), u);
      }
    }
    for (let q = 0; q < n * n; q++) { const s = 136 + v[q]; img.data.set([s, s * 0.99, s * 0.97, 255], q * 4); }
    x.putImageData(img, 0, 0);
    x.strokeStyle = 'rgba(40,34,28,0.55)'; x.lineWidth = 1.6; // slab joints, every 0.8 m
    for (let q = 0; q < n; q += 64) { x.beginPath(); x.moveTo(0, q); x.lineTo(n, q); x.stroke(); for (let r = 0; r < n; r += 64) if (((q + r) / 64) % 2 === 0) { x.beginPath(); x.moveTo(r, q); x.lineTo(r, q + 64); x.stroke(); } }
    return ctx.createPattern(c, 'repeat');
  }

  // Laser returns. A beam turns; where it met a wall a point blooms, then cools
  // and fades, at the place one of the guesses would put it.
  echoes(ctx, me, ghosts, dt, lamp) {
    const list = this.returns, { scan } = me;
    if (scan && lamp > 0.3 && !this.calm) {
      const n = scan.ranges.length, from = this.turn;
      this.turn += (dt / SWEEP) * n;
      for (let k = Math.ceil(from); k < this.turn; k += this.thrift ? 3 : 1) {
        const i = k % n, r = scan.ranges[i];
        if (!Number.isFinite(r)) continue;
        const p = ghosts[(k * 7) % GHOSTS], a = scan.angleMin + i * scan.angleInc + p.th;
        list.push({ x: p.x + r * Math.cos(a), y: p.y + r * Math.sin(a), k: ghosts.radius < 0.12 ? 3 : p.tint, age: 0, far: clamp(r / 1.3, 0.25) });
      }
    }
    this.world(ctx, this.dpr);
    ctx.globalCompositeOperation = 'lighter';
    let keep = 0;
    for (const e of list) {
      e.age += dt;
      if (e.age > KEEP) continue;
      list[keep++] = e;
      const pop = Math.max(0, 1 - e.age / 0.22), s = (0.075 + 0.2 * pop) * (0.5 + 0.5 * e.far);
      ctx.globalAlpha = e.far * Math.min(1, 0.95 * (1 - e.age / KEEP) ** 1.7 + pop);
      // Close walls catch many beams in one spot, so each counts for less.
      ctx.drawImage(this.glow[e.k] || this.warm, e.x - s, e.y - s, s * 2, s * 2);
    }
    list.length = keep;
    ctx.globalAlpha = 1;
    ctx.globalCompositeOperation = 'source-over';
  }

  // Dust, visible only where the scan says the light gets to.
  dust(ctx, me, ghosts, now, lamp) {
    const { scan } = me;
    if (!scan || lamp < 0.05) return;
    if (!this.motes) this.motes = Array.from({ length: MOTES }, () => ({ x: Math.random() * 8, y: Math.random() * 8, z: Math.random(), a: Math.random() * TAU }));
    const [mx, my] = ghosts.mean, th = me.pose[2], n = scan.ranges.length;
    this.world(ctx, this.dpr);
    ctx.globalCompositeOperation = 'lighter';
    for (const m of this.motes) {
      const u = this.calm ? 0 : now * 0.05;
      const fold = (v) => ((v % 8) + 8) % 8 - 4;
      const dx = fold(m.x + u * Math.cos(m.a) + 0.07 * Math.sin(u * 6 + m.a) - mx), dy = fold(m.y + u * Math.sin(m.a) - my);
      const d = Math.hypot(dx, dy);
      if (d > me.range || d < 0.3) continue;
      let k = Math.round((Math.atan2(dy, dx) - th - scan.angleMin) / scan.angleInc);
      k = ((k % n) + n) % n;
      let r = scan.ranges[k];
      for (let q = 1; Number.isNaN(r) && q < 6; q++) r = scan.ranges[(k + n - q) % n];
      if (d > (Number.isFinite(r) ? r : me.range) - 0.05) continue;
      const twinkle = this.calm ? 0.7 : 0.6 + 0.4 * Math.sin(now * 1.7 + m.a * 5);
      ctx.globalAlpha = clamp((1 - d / me.range) * 0.85 * twinkle * lamp * (0.3 + 0.7 * m.z));
      const s = 0.012 + 0.026 * m.z * m.z;
      ctx.drawImage(this.mote, mx + dx - s, my + dy - s, s * 2, s * 2);
    }
    ctx.globalAlpha = 1;
    ctx.globalCompositeOperation = 'source-over';
  }

  // You, once per guess: one drawing, dyed three ways.
  you(ctx, ghosts, cam, now, dpr) {
    const px = Math.ceil(0.92 * SIZE * cam.s * dpr), [base, ...dyed] = this.skins;
    if (px < 2) return;
    if (base.width !== px) for (const c of this.skins) c.width = c.height = px;
    const b = base.getContext('2d');
    b.setTransform(1, 0, 0, 1, 0, 0); b.clearRect(0, 0, px, px);
    b.setTransform(px / 0.92, 0, 0, px / 0.92, px / 2, px / 2);
    this.robot.draw(b, now, this.calm);
    if (ghosts.radius > 0.07) dyed.forEach((c, k) => {
      const x = c.getContext('2d');
      x.globalCompositeOperation = 'copy'; x.drawImage(base, 0, 0);
      x.globalCompositeOperation = 'multiply'; x.fillStyle = `rgb(${SPLIT[k].map((v) => Math.min(255, Math.round(v * 280)))})`; x.fillRect(0, 0, px, px);
      x.globalCompositeOperation = 'destination-in'; x.drawImage(base, 0, 0);
    });
    // Guesses a few centimetres apart are drawn as one robot: less than that is
    // not doubt, only blur. From 20 cm they stand exactly where they are.
    const apart = clamp((ghosts.radius - 0.07) / 0.13), [mx, my] = ghosts.mean, th = ghosts[GHOSTS >> 1].th;
    const at = (p) => { this.world(ctx, dpr); ctx.translate(lerp(mx, p.x, apart), lerp(my, p.y, apart)); ctx.rotate(lerpAngle(th, p.th, apart)); ctx.scale(SIZE, SIZE); };
    if (!apart) { at(ghosts[0]); ctx.globalCompositeOperation = 'source-over'; ctx.drawImage(base, -0.46, -0.46, 0.92, 0.92); return; }
    const wide = clamp(ghosts.radius / 0.4);
    ctx.globalCompositeOperation = 'source-over';
    ctx.fillStyle = `rgba(5,7,10,${0.2 - 0.12 * wide})`; // it stands in its own light
    for (const p of ghosts) { at(p); ctx.beginPath(); ctx.roundRect(-0.19, -0.215, 0.38, 0.43, 0.08); ctx.fill(); }
    ctx.globalCompositeOperation = 'lighter';
    // The middle guess of each colour is drawn strongest, so that in doubt you
    // see three robots, not a smear.
    for (const [i, p] of ghosts.entries()) {
      const lead = i % 8 === 4 ? 1 : 0;
      ctx.globalAlpha = lead ? lerp(1 / 8, 0.8, apart) : lerp(1 / 8, 0.05 + 0.09 * wide, apart);
      at(p); ctx.drawImage(dyed[p.tint], -0.46, -0.46, 0.92, 0.92); }
    ctx.globalAlpha = 1;
    ctx.globalCompositeOperation = 'source-over';
  }

  debris(ctx, dt) {
    if (!this.sparks.length) return;
    this.world(ctx, this.dpr);
    ctx.globalCompositeOperation = 'lighter'; ctx.lineCap = 'round'; ctx.lineWidth = 0.018;
    this.sparks = this.sparks.filter((s) => (s.age += dt) < s.life);
    for (const s of this.sparks) {
      const k = Math.exp(-dt * 5);
      s.x += s.vx * dt; s.y += s.vy * dt; s.vx *= k; s.vy *= k;
      ctx.strokeStyle = `rgba(255,214,160,${1 - s.age / s.life})`;
      ctx.beginPath(); ctx.moveTo(s.x, s.y); ctx.lineTo(s.x - s.vx * 0.05, s.y - s.vy * 0.05); ctx.stroke();
    }
    ctx.globalCompositeOperation = 'source-over';
  }

  // Certainty returning: a ring that runs out through the map.
  mend(ctx, ghosts) {
    if (this.healed > 0.9 || this.calm) return;
    const k = this.healed / 0.9, [x, y] = ghosts.mean;
    this.world(ctx, this.dpr);
    ctx.globalCompositeOperation = 'lighter';
    ctx.lineWidth = 0.028 * (1 - k); ctx.strokeStyle = `rgba(214,236,250,${0.42 * (1 - k) ** 2})`;
    ctx.beginPath(); ctx.arc(x, y, 0.3 + 3.6 * (1 - (1 - k) ** 3), 0, TAU); ctx.stroke();
    ctx.globalCompositeOperation = 'source-over';
  }

  // The last second: a won door floods the screen, a dead battery empties it.
  leave(ctx, game, k) {
    ctx.setTransform(this.dpr, 0, 0, this.dpr, 0, 0);
    if (game.state === 'won' && game.me.exit) {
      const [x, y] = this.toScreen(...game.me.exit), far = Math.hypot(this.w, this.h), e = k * k * (3 - 2 * k);
      const f = ctx.createRadialGradient(x, y, 0, x, y, Math.max(1, far * (0.05 + 1.1 * e)));
      f.addColorStop(0, `rgba(232,255,246,${Math.min(1, e * 1.6)})`); f.addColorStop(0.55, `rgba(${DOOR},${0.75 * e})`); f.addColorStop(1, `rgba(${DOOR},0)`);
      ctx.fillStyle = f; ctx.fillRect(0, 0, this.w, this.h);
    }
    ctx.fillStyle = `rgba(5,7,10,${clamp((k - 0.7) / 0.3)})`; ctx.fillRect(0, 0, this.w, this.h);
  }

  // Fine noise over everything: hides banding, and the dark stops looking flat.
  grain(ctx, now) {
    if (!this.noise) {
      const c = canvas(160, 160), x = c.getContext('2d'), img = x.createImageData(160, 160);
      for (let i = 0; i < img.data.length; i += 4) { img.data[i] = img.data[i + 1] = img.data[i + 2] = Math.random() * 255; img.data[i + 3] = 9; }
      x.putImageData(img, 0, 0);
      this.noise = ctx.createPattern(c, 'repeat');
    }
    const k = this.calm ? 0 : Math.floor(now * 12);
    ctx.save();
    ctx.translate(-((k * 57) % 160), -((k * 91) % 160));
    ctx.fillStyle = this.noise;
    ctx.fillRect(0, 0, this.w + 160, this.h + 160);
    ctx.restore();
  }

  wetFloor(ctx, game, now) {
    ctx.lineCap = 'round';
    for (const w of game.wet) {
      if (!w.belief) continue;
      const [x, y] = w.belief, s = CELL * 0.4;
      const f = ctx.createRadialGradient(x, y, 0.1, x, y, s * 1.35);
      f.addColorStop(0, 'rgba(58,120,160,0.4)'); f.addColorStop(0.7, 'rgba(58,120,160,0.2)'); f.addColorStop(1, 'rgba(58,120,160,0)');
      ctx.fillStyle = f; ctx.fillRect(x - s * 1.35, y - s * 1.35, s * 2.7, s * 2.7);
      // Short broken ripples, so wet reads as wet without its colour.
      for (let k = -2; k <= 2; k++) for (let q = 0; q < 3; q++) {
        const u = this.calm ? 0 : Math.sin(now * 0.9 + k * 2.1 + q * 1.7);
        const a = x - s + (q + 0.5 + 0.18 * Math.sin(k * 5 + q * 3)) * (2 * s) / 3, b = y + k * 0.24, len = 0.13 + 0.035 * u;
        ctx.lineWidth = 0.02; ctx.strokeStyle = `rgba(150,214,246,${0.42 + 0.2 * u})`;
        ctx.beginPath(); ctx.moveTo(a - len, b); ctx.quadraticCurveTo(a - len / 2, b - 0.05, a, b); ctx.quadraticCurveTo(a + len / 2, b + 0.05, a + len, b); ctx.stroke();
      }
    }
  }

  door(ctx, game, now) {
    const at = game.me.exit;
    if (!at) return;
    const open = !game.needsPerson, seen = game.me.exitSeen, dock = clamp(game.dock);
    const breathe = this.calm ? 0.8 : 0.75 + 0.25 * Math.sin(now * 2);
    ctx.save();
    ctx.translate(at[0], at[1]);
    ctx.globalCompositeOperation = 'lighter';
    const reach = 1.5 + 0.7 * dock, glow = ctx.createRadialGradient(0, 0, 0.05, 0, 0, reach);
    glow.addColorStop(0, `rgba(${DOOR},${((seen ? 0.34 : 0.13) * breathe + 0.4 * dock) * (open ? 1 : 0.45)})`);
    glow.addColorStop(1, `rgba(${DOOR},0)`);
    ctx.fillStyle = glow;
    ctx.beginPath(); ctx.arc(0, 0, reach, 0, TAU); ctx.fill();
    ctx.globalCompositeOperation = 'source-over';
    ctx.lineCap = 'butt';
    // The ring you have to be inside: dashed while only remembered, solid while seen.
    ctx.lineWidth = 0.028;
    ctx.strokeStyle = `rgba(${DOOR},${open ? 0.85 : 0.35})`;
    ctx.setLineDash(seen ? [] : [0.12, 0.1]);
    ctx.beginPath(); ctx.arc(0, 0, R.RING, 0, TAU); ctx.stroke();
    ctx.setLineDash([]);
    if (!open) { // shut: barred
      ctx.beginPath(); for (const u of [-0.25, 0, 0.25]) { const h = Math.sqrt(R.RING ** 2 - u * u); ctx.moveTo(u, -h); ctx.lineTo(u, h); } ctx.stroke();
      ctx.restore(); return;
    }
    // A dial of ticks: one for each twentieth of your guesses that is inside.
    // The long tick is how many it takes.
    const turn = -Math.PI / 2 + (this.calm ? 0 : dock * 0.9);
    for (let k = 0; k < 20; k++) {
      const on = (k + 0.5) / 20 < game.inside, need = k === Math.round(R.RING_SHARE * 20) - 1, a = turn + (k + 0.5) * (TAU / 20);
      ctx.lineWidth = on ? 0.05 : 0.018;
      ctx.strokeStyle = `rgba(${DOOR},${on ? 0.95 : 0.35})`;
      const r0 = R.RING + 0.06, r1 = r0 + (need ? 0.2 : on ? 0.1 : 0.07);
      ctx.beginPath(); ctx.moveTo(Math.cos(a) * r0, Math.sin(a) * r0); ctx.lineTo(Math.cos(a) * r1, Math.sin(a) * r1); ctx.stroke();
    }
    // Then it opens like an iris.
    if (dock > 0) { ctx.fillStyle = `rgba(${DOOR},${0.25 + 0.5 * dock})`; ctx.beginPath(); ctx.arc(0, 0, R.RING, 0, TAU); ctx.arc(0, 0, R.RING * (1 - dock), 0, TAU, true); ctx.fill(); }
    ctx.restore();
  }

  // The person you came for: from above, in a coat, holding a lantern.
  someone(ctx, game, now) {
    const p = game.person;
    if (!p || !p.belief || (!p.seen && !p.found)) return;
    const [x, y] = p.belief, was = this.stood || [x, y], step = Math.hypot(x - was[0], y - was[1]);
    const to = p.found && step > 0.004 ? Math.atan2(y - was[1], x - was[0]) : Math.atan2(game.me.pose[1] - y, game.me.pose[0] - x);
    this.stood = [x, y]; this.face = lerpAngle(this.face ?? to, to, 0.12);
    this.gait = (this.gait || 0) + step * 9;
    const beat = this.calm ? 0.5 : 0.5 + 0.5 * Math.sin(now * 5.3) * Math.sin(now * 3.1), sway = this.calm ? 0 : Math.sin(this.gait) * 0.035;
    ctx.save();
    ctx.translate(x, y); ctx.rotate(this.face); ctx.scale(1.25, 1.25);
    ctx.globalCompositeOperation = 'lighter';
    const g = ctx.createRadialGradient(0.12, 0.12, 0.02, 0.12, 0.12, 0.95 + 0.12 * beat);
    g.addColorStop(0, `rgba(${WARM},0.8)`); g.addColorStop(0.35, `rgba(${WARM},0.2)`); g.addColorStop(1, `rgba(${WARM},0)`);
    ctx.fillStyle = g; ctx.beginPath(); ctx.arc(0.12, 0.12, 1.1, 0, TAU); ctx.fill();
    ctx.globalCompositeOperation = 'source-over';
    // Boots, coat, hood, and a face to look back at you.
    ctx.fillStyle = '#4a3128';
    for (const f of [-1, 1]) { ctx.beginPath(); ctx.ellipse(0.03 + sway * 2.2 * f, f * 0.075, 0.075, 0.042, 0, 0, TAU); ctx.fill(); }
    const coat = ctx.createLinearGradient(-0.16, 0, 0.14, 0);
    coat.addColorStop(0, '#7d3526'); coat.addColorStop(1, '#e07a4c');
    ctx.fillStyle = coat; ctx.beginPath(); ctx.roundRect(-0.13, -0.165, 0.24, 0.33, [0.1, 0.08, 0.08, 0.1]); ctx.fill();
    ctx.strokeStyle = 'rgba(255,222,196,0.8)'; ctx.lineWidth = 0.01; ctx.stroke();
    ctx.fillStyle = '#ffc79c';
    ctx.beginPath(); ctx.arc(0.12 + sway, 0.135, 0.032, 0, TAU); ctx.fill();
    ctx.fillStyle = '#a8482f'; ctx.beginPath(); ctx.arc(-0.005, 0, 0.115, 0, TAU); ctx.fill(); ctx.stroke();
    ctx.fillStyle = '#ffdcc0'; ctx.beginPath(); ctx.ellipse(0.04, 0, 0.066, 0.082, 0, 0, TAU); ctx.fill();
    const shut = !this.calm && (now * 0.31) % 1 < 0.03;
    ctx.fillStyle = '#2b1c1a';
    for (const f of [-1, 1]) { ctx.beginPath(); ctx.ellipse(0.056, f * 0.034, shut ? 0.003 : 0.014, 0.011, 0, 0, TAU); ctx.fill(); }
    ctx.fillStyle = '#fff3d6'; ctx.beginPath(); ctx.arc(0.17 + sway, 0.15, 0.034, 0, TAU); ctx.fill();
    ctx.restore();
  }

  // Knocking: arcs on the side of you the sound came from.
  knock(ctx, game, ghosts) {
    const k = game.knock;
    if (!k || !game.needsPerson || game.person.seen) return;
    const age = game.time - k.t;
    if (age > 1.6) return;
    this.world(ctx, this.dpr);
    ctx.translate(ghosts.mean[0], ghosts.mean[1]);
    ctx.rotate(game.me.pose[2] + k.rel);
    ctx.lineWidth = 0.04;
    for (let q = 0; q < 3; q++) {
      const r = this.calm ? 0.8 + q * 0.22 : 0.55 + q * 0.22 + (1.6 - age) * 0.35;
      ctx.strokeStyle = `rgba(${WARM},${k.loud * Math.max(0, 1 - age / 1.6) * (0.9 - q * 0.2)})`;
      ctx.beginPath(); ctx.arc(0, 0, r, -0.32, 0.32); ctx.stroke();
    }
  }

  // Towards a door that is off the screen.
  pointer(ctx, game, dpr) {
    const at = game.me.exit;
    if (!at || game.needsPerson) return;
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    const [sx, sy] = this.toScreen(at[0], at[1]);
    const m = 34, top = 84, bottom = this.h - 96;
    if (sx > m && sx < this.w - m && sy > top && sy < bottom) return;
    const cx = this.midX, cy = this.midY, a = Math.atan2(sy - cy, sx - cx);
    const tx = Math.cos(a) > 0 ? (this.w - m - cx) / Math.cos(a) : (m - cx) / Math.cos(a);
    const ty = Math.sin(a) > 0 ? (bottom - cy) / Math.sin(a) : (top - cy) / Math.sin(a);
    const d = Math.min(Math.abs(tx), Math.abs(ty));
    ctx.translate(cx + Math.cos(a) * d, cy + Math.sin(a) * d);
    ctx.rotate(a);
    ctx.strokeStyle = `rgba(${DOOR},0.85)`; ctx.lineWidth = 2; ctx.lineCap = 'round'; ctx.lineJoin = 'round';
    ctx.beginPath(); ctx.moveTo(-5, -8); ctx.lineTo(4, 0); ctx.lineTo(-5, 8); ctx.stroke();
  }

  stick(ctx, s) {
    ctx.lineWidth = 1.5;
    ctx.strokeStyle = 'rgba(216,226,234,0.28)';
    ctx.beginPath(); ctx.arc(s.x0, s.y0, s.walk, 0, TAU); ctx.stroke();
    ctx.setLineDash([3, 6]);
    ctx.beginPath(); ctx.arc(s.x0, s.y0, s.max, 0, TAU); ctx.stroke();
    ctx.setLineDash([]);
    ctx.fillStyle = s.running ? 'rgba(255,196,107,0.9)' : 'rgba(216,226,234,0.7)';
    ctx.beginPath(); ctx.arc(s.x0 + s.dx, s.y0 + s.dy, 11, 0, TAU); ctx.fill();
  }

  // The rival's head: its map, the edges it is weighing and the one it picked.
  drawRival(el, rival) {
    const dpr = Math.min(2, window.devicePixelRatio || 1), w = el.clientWidth, h = el.clientHeight;
    if (!w || !h) return;
    if (el.width !== Math.round(w * dpr)) { el.width = Math.round(w * dpr); el.height = Math.round(h * dpr); }
    const ctx = el.getContext('2d'), g = rival.grid, b = rival.brain;
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, w, h);
    if (rival._edgeTick === undefined || rival.ticks - rival._edgeTick > 8) {
      rival._edgeTick = rival.ticks; rival._edges = detectFrontiers(g, b.ignored);
      let x0 = g.width, y0 = g.height, x1 = 0, y1 = 0;
      for (let c = 0; c < g.logOdds.length; c++) {
        if (!g.logOdds[c]) continue;
        const i = (c / g.width) | 0, j = c % g.width;
        if (j < x0) x0 = j; if (j > x1) x1 = j; if (i < y0) y0 = i; if (i > y1) y1 = i;
      }
      if (x1 < x0) { rival._edgeTick = undefined; return; } // nothing known yet, so nowhere to look
      rival._box = [x0 * RES, y0 * RES, Math.max(3, (x1 - x0) * RES), Math.max(3, (y1 - y0) * RES)];
    }
    // Fit what it knows so far, easing as that grows.
    const [bx, by, bw, bh] = rival._box, fit = Math.min((w - 24) / bw, (h - 24) / bh, 60);
    const to = [bx + bw / 2, by + bh / 2, fit], v = rival._view || (rival._view = to.slice());
    for (let q = 0; q < 3; q++) v[q] += (to[q] - v[q]) * (this.calm ? 1 : 0.2);
    const s = v[2];
    ctx.translate(w / 2, h / 2);
    ctx.scale(s, s);
    ctx.translate(-v[0], -v[1]);
    this.remembered(ctx, rival, s, 1, performance.now() / 1000, 3);
    ctx.fillStyle = 'rgba(255,196,107,0.85)';
    for (const c of rival._edges) ctx.fillRect((c % g.width) * RES, ((c / g.width) | 0) * RES, RES * 1.4, RES * 1.4);
    ctx.lineWidth = 1 / s;
    ctx.strokeStyle = 'rgba(216,226,234,0.35)';
    for (const o of b.options) {
      ctx.setLineDash([3 / s, 3 / s]);
      ctx.beginPath(); ctx.moveTo(rival.pose[0], rival.pose[1]); ctx.lineTo(o.x, o.y); ctx.stroke();
    }
    ctx.setLineDash([]);
    // The score of each edge it is weighing.
    if (b.options.length > 1) ctx.font = `600 ${11 / s}px ui-sans-serif, system-ui, sans-serif`;
    ctx.textAlign = 'center'; ctx.textBaseline = 'middle';
    for (const o of b.options.length > 1 ? b.options : []) {
      const text = String(Math.round(o.score)), tw = ctx.measureText(text).width / 2 + 4 / s, on = o === b.choice;
      ctx.fillStyle = on ? '#fff' : 'rgba(5,7,10,0.85)';
      ctx.beginPath(); ctx.roundRect(o.x - tw, o.y - 8 / s, tw * 2, 16 / s, 4 / s); ctx.fill();
      ctx.fillStyle = on ? '#0a0f14' : '#d8e2ea';
      ctx.fillText(text, o.x, o.y);
    }
    if (b.path.length) {
      ctx.strokeStyle = 'rgba(255,255,255,0.95)'; ctx.lineWidth = 1.6 / s;
      ctx.beginPath(); ctx.moveTo(rival.pose[0], rival.pose[1]);
      for (const p of b.path) ctx.lineTo(p[0], p[1]);
      ctx.stroke();
    }
    if (rival.exit) { ctx.strokeStyle = `rgb(${DOOR})`; ctx.beginPath(); ctx.arc(rival.exit[0], rival.exit[1], R.RING, 0, TAU); ctx.stroke(); }
    ctx.fillStyle = '#fff';
    ctx.beginPath(); ctx.arc(rival.pose[0], rival.pose[1], 3.2 / s, 0, TAU); ctx.fill();
  }
}

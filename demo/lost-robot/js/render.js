// Everything on the canvas. The world is never drawn directly: walls, light
// and robot are drawn once per sampled particle, at the pose that particle
// believes in. When the filter is sure the copies stack into one white scene;
// when it is not, they come apart and the colours with them.
import { RES, CELL, ROBOT_RADIUS } from './world.js';
import { detectFrontiers } from './explorer.js';
import * as R from './rules.js';

const GHOSTS = 24;
const INK = '#05070a';
// Three tints that add up to a warm white where the copies agree.
const TINTS = [[255, 92, 58], [96, 222, 128], [112, 138, 255]];
const LAMP = [[255, 112, 62], [118, 200, 110], [96, 128, 190]]; // the same, warmer, for the floor
const DOOR = '143, 240, 200';
const WARM = '255, 170, 120';
const TAU = Math.PI * 2;

const lerp = (a, b, t) => a + (b - a) * t;
const lerpAngle = (a, b, t) => a + Math.atan2(Math.sin(b - a), Math.cos(b - a)) * t;
const canvas = (w, h) => Object.assign(document.createElement('canvas'), { width: w, height: h });

export class Renderer {
  constructor(el) {
    this.el = el;
    this.ctx = el.getContext('2d', { alpha: false });
    this.light = canvas(8, 8);
    this.lctx = this.light.getContext('2d');
    this.calm = false; // reduced motion
    this.focus = [0.5, 0.5]; // where on the screen the robot sits
    this.axis = [1, 0];
    this.memory = new Map();
    this.quality = 1;
    this.slow = 0;
    this.sharp = false; // full resolution for still pictures
    this.resize();
  }

  // Trade sharpness for smoothness when frames stay slow (under ~32 a second).
  pace(dt) {
    this.slow = Math.max(0, this.slow + (dt > 0.031 ? 1 : -0.5));
    if (this.slow > 40 && this.dpr > 0.6) { this.quality *= 0.75; this.slow = 0; this.resize(); }
  }

  resize() {
    const dpr = Math.min(2, window.devicePixelRatio || 1) * (this.sharp ? 1 : this.quality);
    this.w = this.el.clientWidth; this.h = this.el.clientHeight; this.dpr = dpr;
    this.el.width = Math.round(this.w * dpr); this.el.height = Math.round(this.h * dpr);
    this.light.width = Math.ceil(this.w / 3); this.light.height = Math.ceil(this.h / 3);
  }

  reset() { this.cam = null; this.memory.clear(); }

  // --- one agent's map as an image, one pixel per 5 cm cell ---
  mapImage(agent, style = 'memory') {
    const g = agent.grid, key = style;
    let m = this.memory.get(agent);
    if (!m) this.memory.set(agent, m = {});
    let e = m[key];
    if (!e) {
      const c = canvas(g.width, g.height), x = c.getContext('2d');
      e = m[key] = { c, x, img: x.createImageData(g.width, g.height), version: -1 };
    }
    if (e.version !== g.version) {
      e.version = g.version;
      const d = e.img.data, L = g.logOdds;
      for (let i = 0, p = 0; i < L.length; i++, p += 4) {
        const l = L[i];
        if (l > 0) {
          d[p] = 138; d[p + 1] = 186; d[p + 2] = 214; d[p + 3] = 60 + 34 * Math.min(5, l);
        } else if (l < 0) {
          d[p] = 44; d[p + 1] = 72; d[p + 2] = 94; d[p + 3] = 18 * Math.min(5, -l);
        } else d[p + 3] = 0;
      }
      e.x.putImageData(e.img, 0, 0);
    }
    return e.c;
  }

  // The outline of the true walls, traced along the cell edges.
  truthPath(world) {
    if (world._path) return world._path;
    const p = new Path2D(), { width: W, height: H } = world;
    const seam = (horizontal, n, m, a, b) => {
      for (let i = 0; i <= n; i++) {
        let from = -1;
        for (let j = 0; j <= m; j++) {
          const edge = j < m && a(i, j) !== b(i, j);
          if (edge && from < 0) from = j;
          if (!edge && from >= 0) {
            if (horizontal) { p.moveTo(from * RES, i * RES); p.lineTo(j * RES, i * RES); } else { p.moveTo(i * RES, from * RES); p.lineTo(i * RES, j * RES); }
            from = -1;
          }
        }
      }
    };
    const occ = (i, j) => i >= 0 && j >= 0 && i < H && j < W && world.occ[i * W + j] === 1;
    seam(true, H, W, (i, j) => occ(i - 1, j), (i, j) => occ(i, j));
    seam(false, W, H, (j, i) => occ(i, j - 1), (j, i) => occ(i, j));
    return (world._path = p);
  }

  truthImage(world) {
    if (!world._image) {
      const c = canvas(world.width, world.height), x = c.getContext('2d'), img = x.createImageData(world.width, world.height);
      for (let i = 0; i < world.occ.length; i++) {
        if (world.occ[i]) img.data.set([255, 196, 107, 255], i * 4);
      }
      x.putImageData(img, 0, 0);
      world._image = c;
    }
    return world._image;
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
    out.radius = Math.max(...out.map((g) => Math.hypot(g.x - mx, g.y - my)));
    return out;
  }

  // Laser polygon and wall segments in the robot's own frame.
  shape(agent) {
    const { scan, range } = agent;
    if (agent._shapeFor === scan) return agent._shape;
    const light = new Path2D(), walls = new Path2D();
    if (scan) {
      const { ranges, angleMin, angleInc } = scan;
      let px = 0, py = 0, had = false, first = true, step = 1;
      while (Number.isNaN(ranges[step])) step++;
      for (let k = 0; k <= ranges.length; k += step) {
        const r = ranges[k % ranges.length], hit = Number.isFinite(r);
        const a = angleMin + k * angleInc, d = hit ? r : range;
        const x = d * Math.cos(a), y = d * Math.sin(a);
        if (first) light.moveTo(x, y); else light.lineTo(x, y);
        first = false;
        if (hit) {
          if (had && Math.hypot(x - px, y - py) < 0.12 + d * angleInc * step * 3) { walls.moveTo(px, py); walls.lineTo(x, y); }
          else { walls.moveTo(x, y); walls.lineTo(x + 0.01, y); }
        }
        px = x; py = y; had = hit;
      }
      light.closePath();
    }
    agent._shapeFor = scan;
    return (agent._shape = { light, walls });
  }

  camera(ghosts, dt) {
    const base = Math.min(this.w / 6.6, this.h / 7.6, 128);
    const room = Math.min(this.w, this.h) * 0.4;
    const zoom = Math.min(base, room / (ghosts.radius + 0.6));
    const [x, y] = ghosts.mean;
    if (!this.cam) this.cam = { x, y, s: zoom };
    const k = this.calm ? 1 : 1 - Math.exp(-dt * 7), kz = this.calm ? 1 : 1 - Math.exp(-dt * 2.2);
    this.cam.x += (x - this.cam.x) * k; this.cam.y += (y - this.cam.y) * k;
    this.cam.s += (zoom - this.cam.s) * kz;
    return this.cam;
  }

  toScreen(x, y) { const c = this.cam; return [(x - c.x) * c.s + this.midX, (y - c.y) * c.s + this.midY]; }

  world(ctx, k = 1) {
    const c = this.cam;
    ctx.setTransform(k * c.s, 0, 0, k * c.s, k * (this.midX - c.x * c.s), k * (this.midY - c.y * c.s));
  }

  // t: 0..1 between two ticks. now: seconds, for things that breathe.
  draw(game, t, dt, now, stick = null) {
    const { ctx, lctx, dpr } = this, me = game.me;
    this.midX = this.w * this.focus[0]; this.midY = this.h * this.focus[1];
    const ghosts = this.ghosts(me.filter, t);
    const cam = this.camera(ghosts, dt);
    const low = game.battery / game.capacity;
    const lamp = me.lamp * (game.flicker && !this.calm ? 0.55 + 0.45 * Math.abs(Math.sin(now * 23) * Math.sin(now * 9)) : 1);

    ctx.setTransform(1, 0, 0, 1, 0, 0);
    ctx.globalCompositeOperation = 'source-over';
    ctx.fillStyle = INK;
    ctx.fillRect(0, 0, this.el.width, this.el.height);

    // What you remember: cold and soft.
    this.world(ctx, dpr);
    ctx.imageSmoothingEnabled = true;
    ctx.imageSmoothingQuality = 'low'; // 'high' cost 30 ms a frame without a GPU
    const g = me.grid;
    ctx.globalAlpha = 0.72;
    ctx.drawImage(this.mapImage(me), 0, 0, g.width * RES, g.height * RES);
    ctx.globalAlpha = 1;
    this.wetFloor(ctx, game, now);

    // What you see: once per guess.
    const { light, walls } = this.shape(me);
    const lk = this.light.width / this.w;
    // Few guesses, drawn strongly: faint copies would band in 8-bit colour.
    const some = ghosts.radius < 0.03 ? [ghosts[4], ghosts[12], ghosts[20]] : ghosts.filter((_, i) => i % 2 === 0);
    lctx.setTransform(1, 0, 0, 1, 0, 0);
    lctx.globalCompositeOperation = 'source-over';
    lctx.clearRect(0, 0, this.light.width, this.light.height);
    lctx.globalCompositeOperation = 'lighter';
    if (me.scan) {
      const fills = LAMP.map(([r, q, b]) => {
        const f = lctx.createRadialGradient(0, 0, 0.1, 0, 0, me.range);
        f.addColorStop(0, `rgba(${r},${q},${b},1)`);
        f.addColorStop(0.35, `rgba(${r},${q},${b},0.42)`);
        f.addColorStop(1, `rgba(${r},${q},${b},0.03)`);
        return f;
      });
      lctx.globalAlpha = (1 / some.length) * lamp;
      for (const p of some) {
        this.world(lctx, lk);
        lctx.translate(p.x, p.y); lctx.rotate(p.th);
        lctx.fillStyle = fills[p.tint];
        lctx.fill(light);
      }
      // The glow around the walls is soft anyway, so it is drawn small too.
      lctx.globalAlpha = 1; lctx.lineCap = 'round'; lctx.lineWidth = 9 / cam.s;
      for (const p of some) {
        this.world(lctx, lk);
        lctx.translate(p.x, p.y); lctx.rotate(p.th);
        const [r, q, b] = TINTS[p.tint];
        lctx.strokeStyle = `rgba(${r},${q},${b},${(0.8 / some.length) * lamp})`;
        lctx.stroke(walls);
      }
    }
    ctx.setTransform(1, 0, 0, 1, 0, 0);
    ctx.globalCompositeOperation = 'lighter';
    ctx.drawImage(this.light, 0, 0, this.el.width, this.el.height);
    if (me.scan) {
      ctx.lineCap = 'round';
      const few = ghosts.radius < 0.03 ? some : ghosts; // stacked copies need not all be drawn
      const pass = (width, alpha) => {
        ctx.lineWidth = width / cam.s;
        for (const p of few) {
          this.world(ctx, dpr);
          ctx.translate(p.x, p.y); ctx.rotate(p.th);
          const [r, q, b] = TINTS[p.tint];
          ctx.strokeStyle = `rgba(${r},${q},${b},${alpha * lamp})`;
          ctx.stroke(walls);
        }
      };
      pass(2.2, 3 / few.length); // a third of them share a tint: 3 / n makes it exactly full;
    }

    this.world(ctx, dpr);
    this.door(ctx, game, now);
    this.someone(ctx, game, now);

    // You, once per guess.
    ctx.globalCompositeOperation = 'lighter';
    for (const p of ghosts) {
      this.world(ctx, dpr);
      ctx.translate(p.x, p.y); ctx.rotate(p.th);
      const [r, q, b] = TINTS[p.tint];
      ctx.fillStyle = ctx.strokeStyle = `rgba(${r},${q},${b},${3 / GHOSTS})`;
      ctx.lineWidth = 0.035;
      ctx.beginPath(); ctx.arc(0, 0, ROBOT_RADIUS * 0.86, 0, TAU); ctx.stroke();
      ctx.beginPath(); ctx.moveTo(0.15, 0); ctx.lineTo(-0.07, -0.09); ctx.lineTo(-0.07, 0.09); ctx.fill();
    }
    ctx.globalCompositeOperation = 'source-over';
    this.knock(ctx, game, ghosts);
    this.pointer(ctx, game, dpr);

    // The dark closes in as the battery runs down.
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    const close = low < 0.25 ? 1 - low / 0.25 : 0;
    const rad = Math.hypot(this.w, this.h) / 2;
    const v = ctx.createRadialGradient(this.midX, this.midY, rad * (0.42 - 0.2 * close), this.midX, this.midY, rad * (1.02 - 0.3 * close));
    v.addColorStop(0, 'rgba(5,7,10,0)'); v.addColorStop(1, 'rgba(5,7,10,0.96)');
    ctx.fillStyle = v; ctx.fillRect(0, 0, this.w, this.h);
    this.grain(ctx, now);
    if (stick) this.stick(ctx, stick);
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
    ctx.lineWidth = 0.022;
    ctx.strokeStyle = 'rgba(120, 190, 230, 0.42)';
    for (const w of game.wet) {
      if (!w.belief) continue;
      const [x, y] = w.belief, s = CELL * 0.36;
      ctx.beginPath();
      for (let k = -2; k <= 2; k++) {
        for (let q = 0; q <= 12; q++) {
          const a = -s + (2 * s * q) / 12, b = k * 0.23 + 0.035 * Math.sin(q * 1.3 + k * 2 + (this.calm ? 0 : now * 1.3));
          if (q) ctx.lineTo(x + a, y + b); else ctx.moveTo(x + a, y + b);
        }
      }
      ctx.stroke();
    }
  }

  door(ctx, game, now) {
    const at = game.me.exit;
    if (!at) return;
    const open = !game.needsPerson, seen = game.me.exitSeen;
    const breathe = this.calm ? 0.8 : 0.75 + 0.25 * Math.sin(now * 2);
    ctx.globalCompositeOperation = 'lighter';
    const glow = ctx.createRadialGradient(at[0], at[1], 0.05, at[0], at[1], 1.5);
    glow.addColorStop(0, `rgba(${DOOR},${(seen ? 0.3 : 0.12) * breathe * (open ? 1 : 0.5)})`);
    glow.addColorStop(1, `rgba(${DOOR},0)`);
    ctx.fillStyle = glow;
    ctx.beginPath(); ctx.arc(at[0], at[1], 1.5, 0, TAU); ctx.fill();
    ctx.globalCompositeOperation = 'source-over';
    // The ring is dashed while only remembered, solid while seen.
    ctx.lineWidth = 0.03;
    ctx.strokeStyle = `rgba(${DOOR},${open ? 0.75 : 0.35})`;
    ctx.setLineDash(seen ? [] : [0.12, 0.1]);
    ctx.beginPath(); ctx.arc(at[0], at[1], R.RING, 0, TAU); ctx.stroke();
    ctx.setLineDash([]);
    if (!open) return;
    // How much of you is inside, then the lock turning.
    ctx.lineWidth = 0.075;
    ctx.strokeStyle = `rgba(${DOOR},0.55)`;
    if (game.inside > 0.01) { ctx.beginPath(); ctx.arc(at[0], at[1], R.RING + 0.09, -Math.PI / 2, -Math.PI / 2 + TAU * Math.min(1, game.inside)); ctx.stroke(); }
    if (game.dock > 0) {
      ctx.fillStyle = `rgba(${DOOR},${0.55 * game.dock})`;
      ctx.beginPath(); ctx.arc(at[0], at[1], R.RING * Math.min(1, game.dock), 0, TAU); ctx.fill();
    }
  }

  someone(ctx, game, now) {
    const p = game.person;
    if (!p || !p.belief || (!p.seen && !p.found)) return;
    const [x, y] = p.belief, beat = this.calm ? 0.5 : Math.pow(Math.abs(Math.sin(now * 2.4)), 6);
    ctx.globalCompositeOperation = 'lighter';
    const g = ctx.createRadialGradient(x, y, 0.02, x, y, 0.8 + 0.25 * beat);
    g.addColorStop(0, `rgba(${WARM},0.55)`); g.addColorStop(1, `rgba(${WARM},0)`);
    ctx.fillStyle = g; ctx.beginPath(); ctx.arc(x, y, 1.1, 0, TAU); ctx.fill();
    ctx.globalCompositeOperation = 'source-over';
    ctx.fillStyle = `rgb(${WARM})`;
    ctx.beginPath(); ctx.arc(x, y - 0.07, 0.075, 0, TAU); ctx.fill();
    ctx.beginPath(); ctx.arc(x, y + 0.14, 0.12, Math.PI, 0); ctx.fill();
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
      rival._box = [x0 * RES, y0 * RES, Math.max(3, (x1 - x0) * RES), Math.max(3, (y1 - y0) * RES)];
    }
    // Fit what it knows so far, easing as that grows.
    const [bx, by, bw, bh] = rival._box, fit = Math.min((w - 24) / bw, (h - 24) / bh, 60);
    const to = [bx + bw / 2, by + bh / 2, fit], v = rival._view || (rival._view = to.slice());
    for (let q = 0; q < 3; q++) v[q] += (to[q] - v[q]) * (this.calm ? 1 : 0.06);
    const s = v[2];
    ctx.translate(w / 2, h / 2);
    ctx.scale(s, s);
    ctx.translate(-v[0], -v[1]);
    ctx.drawImage(this.mapImage(rival), 0, 0, g.width * RES, g.height * RES);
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

  // The reveal: the building as it is over the building you believed in.
  // mode: 'mine' | 'both' | 'true'; k: 0..1 how far the reveal has run.
  drawReveal(game, agent, mode, k, box) {
    const { ctx, dpr } = this, world = game.world;
    ctx.setTransform(1, 0, 0, 1, 0, 0);
    ctx.globalCompositeOperation = 'source-over'; ctx.globalAlpha = 1;
    ctx.fillStyle = INK; ctx.fillRect(0, 0, this.el.width, this.el.height);
    const W = world.width * RES, H = world.height * RES;
    const s = Math.min(box.w / W, box.h / H, 110);
    const ox = box.x + (box.w - W * s) / 2, oy = box.y + (box.h - H * s) / 2;
    ctx.setTransform(dpr * s, 0, 0, dpr * s, dpr * ox, dpr * oy);
    ctx.imageSmoothingEnabled = true;
    const mine = mode !== 'true', truth = mode !== 'mine', n = agent.trail.length;
    if (mine) { ctx.globalAlpha = 1; ctx.drawImage(this.mapImage(agent), 0, 0, W, H); }
    if (truth) { 
      const show = Math.min(1, k * 1.6);
      ctx.globalAlpha = (mode === 'both' ? 0.16 : 0.5) * show; ctx.drawImage(this.truthImage(world), 0, 0, W, H);
      ctx.globalAlpha = 0.95 * show; ctx.strokeStyle = 'rgb(255,196,107)'; ctx.lineWidth = 1.5 / s; ctx.stroke(this.truthPath(world));
    }
    ctx.globalAlpha = 1;
    const upto = Math.max(1, Math.floor(n * Math.min(1, k * 1.1)));
    const line = (a, color, dash) => {
      ctx.strokeStyle = color; ctx.lineWidth = 2 / s; ctx.lineJoin = 'round'; ctx.setLineDash(dash.map((d) => d / s));
      ctx.beginPath();
      for (let i = 0; i < upto; i++) { const p = agent.trail[i]; if (i) ctx.lineTo(p[a], p[a + 1]); else ctx.moveTo(p[a], p[a + 1]); }
      ctx.stroke(); ctx.setLineDash([]);
    };
    if (truth) line(2, 'rgba(255,214,150,0.95)', []);
    if (mine) line(0, 'rgba(160,214,244,0.95)', [5, 4]);
    const last = agent.trail[upto - 1];
    if (last) {
      if (mode === 'both') { ctx.strokeStyle = '#fff'; ctx.lineWidth = 1.5 / s; ctx.beginPath(); ctx.moveTo(last[0], last[1]); ctx.lineTo(last[2], last[3]); ctx.stroke(); }
      if (truth) { ctx.fillStyle = 'rgb(255,214,150)'; ctx.beginPath(); ctx.arc(last[2], last[3], 0.17, 0, TAU); ctx.fill(); }
      if (mine) { ctx.strokeStyle = 'rgb(160,214,244)'; ctx.lineWidth = 2 / s; ctx.beginPath(); ctx.arc(last[0], last[1], 0.21, 0, TAU); ctx.stroke(); }
    }
    ctx.strokeStyle = `rgb(${DOOR})`; ctx.lineWidth = 2 / s;
    ctx.beginPath(); ctx.arc(world.exit[0], world.exit[1], R.RING * 0.8, 0, TAU); ctx.stroke();
    if (game.person && !game.person.found) { ctx.fillStyle = `rgb(${WARM})`; ctx.beginPath(); ctx.arc(game.person.at[0], game.person.at[1], 0.16, 0, TAU); ctx.fill(); }
  }
}

// The true building. The player and the filter never read it directly; they
// get wheel speeds and laser ranges from it, as in demo/py/sim.py.
import { makeRng } from './rng.js';

export const RES = 0.05;          // m per cell, as in the project
export const CELL = 1.6;          // m per lattice cell
const K = Math.round(CELL / RES); // grid cells per lattice cell
const PAD = 4;
export const ROBOT_RADIUS = 0.225;
export const AXLE = 0.45;

const HEADINGS = { '>': 0, 'v': Math.PI / 2, '<': Math.PI, '^': -Math.PI / 2 };

// Maps are drawn as text. Between the + corners: --- or | is a wall, "- -" or
// : is a doorway, spaces are open. Inside a cell: > v < ^ start and heading,
// E exit, P someone, o pillar, # crate, ~ wet floor, ? another place the
// robot thinks it might be.
export function parseMap(rows) {
  const R = (rows.length - 1) / 2, C = (rows[0].length - 1) / 4;
  if (!Number.isInteger(R) || !Number.isInteger(C) || rows.some((r) => r.length !== rows[0].length)) {
    throw new Error('map rows must all be 4C+1 wide and there must be 2R+1 of them');
  }
  const width = C * K + 2 * PAD, height = R * K + 2 * PAD;
  const occ = new Uint8Array(width * height);
  const fill = (x0, y0, x1, y1) => {
    for (let i = Math.max(0, y0); i <= Math.min(height - 1, y1); i++) {
      for (let j = Math.max(0, x0); j <= Math.min(width - 1, x1); j++) occ[i * width + j] = 1;
    }
  };
  const at = (c) => PAD + Math.round(c * K);
  const hWall = (r, a, b) => fill(at(a) - 1, at(r) - 1, at(b) + 1, at(r) + 1);
  const vWall = (c, a, b) => fill(at(c) - 1, at(a) - 1, at(c) + 1, at(b) + 1);
  const gap = 0.31; // doorway: about 1 m left open in the middle of 1.6 m
  for (let r = 0; r <= R; r++) for (let c = 0; c < C; c++) {
    const s = rows[2 * r].slice(4 * c + 1, 4 * c + 4);
    if (s === '---') hWall(r, c, c + 1);
    else if (s === '- -') { hWall(r, c, c + 0.5 - gap); hWall(r, c + 0.5 + gap, c + 1); }
  }
  for (let r = 0; r < R; r++) for (let c = 0; c <= C; c++) {
    const s = rows[2 * r + 1][4 * c];
    if (s === '|') vWall(c, r, r + 1);
    else if (s === ':') { vWall(c, r, r + 0.5 - gap); vWall(c, r + 0.5 + gap, r + 1); }
  }
  const pos = (r, c) => [(PAD + (c + 0.5) * K) * RES, (PAD + (r + 0.5) * K) * RES];
  const out = { R, C, start: null, exit: null, person: null, maybes: [], wet: [] };
  for (let r = 0; r < R; r++) for (let c = 0; c < C; c++) {
    const [x, y] = pos(r, c);
    for (const ch of rows[2 * r + 1].slice(4 * c + 1, 4 * c + 4)) {
      if (ch in HEADINGS) out.start = [x, y, HEADINGS[ch]];
      else if (ch === 'E') out.exit = [x, y];
      else if (ch === 'P') out.person = [x, y];
      else if (ch === '?') out.maybes.push([x, y]);
      else if (ch === '~') out.wet.push([x, y]);
      else if (ch === 'o' || ch === '#') {
        // In the top right corner, so there is always a way past and corners differ.
        const cx = at(c + 0.84), cy = at(r + 0.16), q = 4;
        for (let i = -q; i <= q; i++) for (let j = -q; j <= q; j++) {
          if (ch === '#' || i * i + j * j <= q * q) occ[(cy + i) * width + cx + j] = 1;
        }
        fill(cx, at(r), at(c + 1), cy); // no pocket behind it
      } else if (ch !== ' ' && ch !== '.') throw new Error(`unknown map symbol "${ch}"`);
    }
  }
  if (out.start && !out.exit) out.exit = out.start.slice(0, 2); // leave the way you came in
  return new World(occ, width, height, out);
}

export class World {
  constructor(occ, width, height, things) {
    Object.assign(this, things);
    this.occ = occ;
    this.width = width;
    this.height = height;
    this.res = RES;
    const r = Math.ceil(ROBOT_RADIUS / RES);
    this.disc = [];
    for (let i = -r; i <= r; i++) for (let j = -r; j <= r; j++) {
      if (Math.hypot(i, j) * RES <= ROBOT_RADIUS) this.disc.push([i, j]);
    }
  }

  solid(i, j) {
    return i < 0 || j < 0 || i >= this.height || j >= this.width || this.occ[i * this.width + j] === 1;
  }

  collides(x, y) {
    const i0 = Math.floor(y / RES), j0 = Math.floor(x / RES);
    for (const [i, j] of this.disc) if (this.solid(i0 + i, j0 + j)) return true;
    return false;
  }

  // Distance to the first wall along a ray, or Infinity (grid traversal).
  ray(x, y, a, max) {
    // Never exactly 0: on a cell edge that would make 0/0 and slip through walls.
    const dx = Math.cos(a) || 1e-12, dy = Math.sin(a) || 1e-12;
    let j = Math.floor(x / RES), i = Math.floor(y / RES);
    const sj = dx > 0 ? 1 : -1, si = dy > 0 ? 1 : -1;
    const tdx = Math.abs(RES / dx), tdy = Math.abs(RES / dy);
    let tx = ((dx > 0 ? (j + 1) * RES - x : x - j * RES)) / Math.abs(dx);
    let ty = ((dy > 0 ? (i + 1) * RES - y : y - i * RES)) / Math.abs(dy);
    let d = 0;
    while (d <= max) {
      if (this.solid(i, j)) return d + RES * 0.5;
      if (tx < ty) { d = tx; tx += tdx; j += sj; } else { d = ty; ty += tdy; i += si; }
    }
    return Infinity;
  }

  sees(x, y, tx, ty, max) {
    const d = Math.hypot(tx - x, ty - y);
    return d <= max && this.ray(x, y, Math.atan2(ty - y, tx - x), d) >= d - 0.1;
  }

  isWet(x, y) {
    return this.wet.some(([a, b]) => Math.abs(a - x) < CELL / 2 && Math.abs(b - y) < CELL / 2);
  }

  // Shortest drivable distance (m) from start to every cell, for a robot
  // with `clear` metres between its centre and any wall.
  distances(from, clear = ROBOT_RADIUS + RES) {
    const { width: W, height: H } = this;
    const q = Math.ceil(clear / RES);
    const ok = new Uint8Array(W * H).fill(1);
    for (let i = 0; i < H; i++) for (let j = 0; j < W; j++) {
      if (!this.occ[i * W + j]) continue;
      for (let a = -q; a <= q; a++) for (let b = -q; b <= q; b++) {
        if (a * a + b * b <= q * q && i + a >= 0 && j + b >= 0 && i + a < H && j + b < W) ok[(i + a) * W + j + b] = 0;
      }
    }
    // Two-pass bucket queue: 5 per straight step, 7 per diagonal (within 1%).
    const cost = new Int32Array(W * H).fill(-1);
    const buckets = [[Math.floor(from[1] / RES) * W + Math.floor(from[0] / RES)]];
    const best = new Int32Array(W * H).fill(1e9);
    best[buckets[0][0]] = 0;
    for (let k = 0; k < buckets.length; k++) {
      for (const c of buckets[k] || []) {
        if (cost[c] >= 0) continue;
        cost[c] = k;
        const i = (c / W) | 0, j = c % W;
        for (let a = -1; a <= 1; a++) for (let b = -1; b <= 1; b++) {
          if (i + a < 0 || j + b < 0 || i + a >= H || j + b >= W) continue;
          const n = (i + a) * W + j + b, d = k + (a && b ? 7 : 5);
          if (ok[n] && d < best[n]) { best[n] = d; (buckets[d] ||= []).push(n); }
        }
      }
    }
    const cell = ([x, y]) => Math.floor(y / RES) * W + Math.floor(x / RES);
    // Points along the shortest way from p back to `from`.
    const path = (p) => {
      const out = [];
      let c = cell(p);
      while (cost[c] > 0) {
        out.push([((c % W) + 0.5) * RES, (((c / W) | 0) + 0.5) * RES]);
        let next = c;
        for (let a = -1; a <= 1; a++) for (let b = -1; b <= 1; b++) {
          const n = c + a * W + b;
          if (cost[n] >= 0 && cost[n] < cost[next]) next = n;
        }
        if (next === c) break;
        c = next;
      }
      return out;
    };
    return { path, at: ([x, y]) => { const c = cost[Math.floor(y / RES) * W + Math.floor(x / RES)]; return c < 0 ? Infinity : (c / 5) * RES; } };
  }
}

// A robot body in the world: wheels that slip, a laser that shares their power.
export class Body {
  constructor(world, start, seed) {
    this.world = world;
    this.rng = makeRng(seed);
    this.pose = [...start];
    this.v = 0;
    this.w = 0;
    this.bias = [0, 0]; // slowly wandering slip, as a share of speed
    this.bumped = false;
    this.wet = false;
    this.slip = 1;     // how much worse the wheels are than usual (the workbench turns this)
    this.noise = 0.01; // m, of one laser range
  }

  // Turn towards a heading (robot's own belief of its heading in `believed`).
  drive(cmd, believed, dt) {
    const err = cmd.heading === null || cmd.heading === undefined ? 0
      : Math.atan2(Math.sin(cmd.heading - believed), Math.cos(cmd.heading - believed));
    const wantW = Math.max(-3.2, Math.min(3.2, 4 * err));
    const c = Math.max(0, Math.cos(err));
    const wantV = cmd.throttle * (cmd.throttle < 0 ? 1 : c * c);
    this.v += Math.max(-3.2 * dt, Math.min(3.2 * dt, wantV - this.v));
    this.w += Math.max(-26 * dt, Math.min(26 * dt, wantW - this.w));
    if (!cmd.throttle && Math.abs(this.v) < 0.03) this.v = 0;
  }

  // Moves the body. Returns what the wheel encoders say, not what happened.
  advance(dt) {
    const { rng, world, bias } = this;
    const keep = Math.exp(-dt / 1.6), kick = Math.sqrt(1 - keep * keep);
    bias[0] = bias[0] * keep + rng.normal() * kick * 0.07 * this.slip;
    bias[1] = bias[1] * keep + rng.normal() * kick * 0.075 * this.slip;
    const [x, y, th] = this.pose;
    this.wet = world.isWet(x, y);
    const grip = this.wet ? 0.38 + 0.25 * Math.abs(Math.sin(x * 9 + y * 7)) : 1;
    const v = this.v * (1 + bias[0]) * grip;
    const turn = this.w * (1 + rng.normal() * 0.04), slip = bias[1] * Math.abs(this.v) * (this.wet ? 5 : 1);
    const w = turn + slip;
    const dx = v * dt * Math.cos(th + (w * dt) / 2), dy = v * dt * Math.sin(th + (w * dt) / 2);
    this.bumped = false;
    let nx = x + dx, ny = y + dy, made = 1; // share of the step the wall allowed
    if (world.collides(nx, ny)) {
      this.bumped = Math.hypot(dx, dy) > 0.012;
      if (!world.collides(nx, y)) ny = y;
      else if (!world.collides(x, ny)) nx = x;
      else { nx = x; ny = y; }
      // A corner clipped by a few centimetres is brushed past, not hit.
      const step = Math.hypot(dx, dy), way = this._past(x, y, dx / step, dy / step);
      if (step > 1e-6 && way) {
        const k = Math.min(step, 0.03);
        if (!world.collides(nx + way[0] * k, ny + way[1] * k)) { nx += way[0] * k; ny += way[1] * k; }
        this.bumped = false;
      }
      made = dx || dy ? Math.max(0, ((nx - x) * dx + (ny - y) * dy) / (dx * dx + dy * dy)) : 0;
    }
    // Held by a wall, the wheels stall: they neither slip nor report way that was
    // not made. Letting them spin on told the filter a story no room could fit,
    // and it settled on one of them by chance.
    const nth = th + (turn + slip * made) * dt;
    this.pose = [nx, ny, Math.atan2(Math.sin(nth), Math.cos(nth))];
    return [this.v * made - (this.w * AXLE) / 2, this.v * made + (this.w * AXLE) / 2];
  }

  // The sideways direction that clears a corner within 15 cm, if there is one.
  _past(x, y, ux, uy) {
    for (let d = RES; d <= 0.151; d += RES) for (const s of [1, -1]) {
      const px = -uy * s, py = ux * s;
      if (!this.world.collides(x + px * d + ux * 0.12, y + py * d + uy * 0.12) && !this.world.collides(x + px * d, y + py * d)) return [px, py];
    }
    return null;
  }

  scan(beams, every, range) {
    const [x, y, th] = this.pose, inc = (2 * Math.PI) / beams;
    const ranges = new Float64Array(beams).fill(Infinity);
    for (let k = 0; k < beams; k++) {
      if (k % every) { ranges[k] = NaN; continue; } // beam not fired
      const r = this.world.ray(x, y, th - Math.PI + k * inc, range);
      if (r < range) ranges[k] = Math.max(0.05, r + this.rng.normal() * this.noise);
    }
    return { ranges, angleMin: -Math.PI, angleInc: inc, rangeMin: 0.1, rangeMax: range };
  }
}

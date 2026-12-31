// A robot's map as something to look at. The grid is the filter's own; this
// only smooths it into drafted walls, floor seams and a soft wash.
import { RES } from './world.js';

export const PLATE = 1.2; // m: pieces the remembered walls come apart into
const canvas = (w, h) => Object.assign(document.createElement('canvas'), { width: w, height: h });

export class Memory {
  constructor(grid) {
    const { width: W, height: H } = grid;
    this.grid = grid; this.version = -1; this.at = -9;
    this.image = canvas(W, H); this.x = this.image.getContext('2d'); this.img = this.x.createImageData(W, H);
    this.f = new Float32Array(W * H); this.b = new Float32Array(W * H);
    this.whole = new Path2D(); this.seams = new Path2D(); this.plates = [];
  }

  // Rebuilding costs a few ms, so at most `rate` times a second.
  update(now, rate = 6) {
    const { grid: g } = this;
    if (this.version === g.version || (now - this.at < 1 / rate && now >= this.at)) return this;
    this.version = g.version; this.at = now;
    const { width: W, height: H, logOdds: L } = g, { f, b } = this, d = this.img.data;
    let x0 = W, y0 = H, x1 = 0, y1 = 0;
    for (let c = 0; c < L.length; c++) {
      f[c] = L[c] > 0 ? Math.min(2, L[c]) : 0;
      if (!L[c]) continue;
      const i = (c / W) | 0, j = c - i * W;
      if (j < x0) x0 = j; if (j > x1) x1 = j; if (i < y0) y0 = i; if (i > y1) y1 = i;
    }
    this.box = [x0 * RES, y0 * RES, (x1 + 1) * RES, (y1 + 1) * RES];
    x0 = Math.max(1, x0 - 1); y0 = Math.max(1, y0 - 1); x1 = Math.min(W - 2, x1 + 1); y1 = Math.min(H - 2, y1 + 1);
    d.fill(0);
    for (let i = y0; i <= y1; i++) for (let j = x0; j <= x1; j++) {
      const c = i * W + j;
      b[c] = (4 * f[c] + 2 * (f[c - 1] + f[c + 1] + f[c - W] + f[c + W]) + f[c - W - 1] + f[c - W + 1] + f[c + W - 1] + f[c + W + 1]) / 16;
      // Floor: how sure it is that the ground is clear, softened.
      const free = (Math.min(4, Math.max(0, -L[c])) * 2 + Math.min(4, Math.max(0, -L[c - 1])) + Math.min(4, Math.max(0, -L[c + 1])) + Math.min(4, Math.max(0, -L[c - W])) + Math.min(4, Math.max(0, -L[c + W]))) / 6;
      const p = c * 4, wall = Math.min(1, b[c] * 1.2);
      d[p] = 30 + 60 * wall; d[p + 1] = 52 + 74 * wall; d[p + 2] = 72 + 82 * wall; d[p + 3] = Math.max(Math.min(1, free / 2.6) * 122, wall * 170);
    }
    this.x.putImageData(this.img, 0, 0);
    this._trace(x0, y0, x1, y1);
    this._seams(x0, y0, x1, y1);
    return this;
  }

  // Marching squares around the remembered walls, cut into plates.
  _trace(x0, y0, x1, y1) {
    const { b } = this, W = this.grid.width, T = 0.42, plates = new Map(), whole = new Path2D();
    const n = Math.round(PLATE / RES), at = (p, q) => (T - p) / (q - p);
    for (let i = y0; i < y1; i++) for (let j = x0; j < x1; j++) {
      const c = i * W + j, p = b[c], q = b[c + 1], r = b[c + W + 1], s = b[c + W];
      const k = (p > T) | ((q > T) << 1) | ((r > T) << 2) | ((s > T) << 3);
      if (!k || k === 15) continue;
      const X = (j + 0.5) * RES, Y = (i + 0.5) * RES;
      const top = () => [X + at(p, q) * RES, Y], right = () => [X + RES, Y + at(q, r) * RES];
      const bottom = () => [X + at(s, r) * RES, Y + RES], left = () => [X, Y + at(p, s) * RES];
      const pairs = { 1: [left, top], 2: [top, right], 3: [left, right], 4: [right, bottom], 6: [top, bottom], 7: [left, bottom], 8: [bottom, left], 9: [bottom, top], 11: [bottom, right], 12: [right, left], 13: [right, top], 14: [top, left], 5: [left, top, right, bottom], 10: [top, right, bottom, left] }[k];
      const key = ((i / n) | 0) * 4096 + ((j / n) | 0);
      let e = plates.get(key);
      if (!e) {
        const h = Math.sin(key * 12.9898) * 43758.5453, u = h - Math.floor(h), v = (u * 61.7) % 1, w = (u * 173.3) % 1;
        plates.set(key, e = { path: new Path2D(), x: (((j / n) | 0) + 0.5) * PLATE, y: (((i / n) | 0) + 0.5) * PLATE, u: u * 2 - 1, v: v * 2 - 1, w: w * 2 - 1 });
      }
      for (let m = 0; m < pairs.length; m += 2) {
        const [ax, ay] = pairs[m](), [bx, by] = pairs[m + 1]();
        e.path.moveTo(ax, ay); e.path.lineTo(bx, by);
        whole.moveTo(ax, ay); whole.lineTo(bx, by);
      }
    }
    this.plates = [...plates.values()]; this.whole = whole;
  }

  // Slab joints, only where the robot knows there is floor. They belong to its
  // map, not to the building, so they say nothing it does not know.
  _seams(x0, y0, x1, y1) {
    const { width: W, logOdds: L } = this.grid, out = new Path2D(), step = 16;
    for (let i = Math.ceil(y0 / step) * step; i <= y1; i += step) {
      let from = -1;
      for (let j = x0; j <= x1 + 1; j++) {
        const on = j <= x1 && L[i * W + j] < -0.8;
        if (on && from < 0) from = j;
        if (!on && from >= 0) { if (j - from > 3) { out.moveTo(from * RES, i * RES); out.lineTo(j * RES, i * RES); } from = -1; }
      }
    }
    // Staggered like laid slabs.
    for (let j = Math.ceil(x0 / step) * step; j <= x1; j += step) {
      let from = -1;
      for (let i = y0; i <= y1 + 1; i++) {
        const odd = ((i / step) | 0) % 2 === ((j / step) | 0) % 2;
        const on = i <= y1 && odd && L[i * W + j] < -0.8;
        if (on && from < 0) from = i;
        if (!on && from >= 0) { if (i - from > 3) { out.moveTo(j * RES, from * RES); out.lineTo(j * RES, i * RES); } from = -1; }
      }
    }
    this.seams = out;
  }
}

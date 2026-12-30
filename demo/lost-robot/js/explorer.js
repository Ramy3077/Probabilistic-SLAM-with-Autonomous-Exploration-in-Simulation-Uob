// The autonomous explorer. Frontier detection, clustering and the score that
// picks a goal follow explore/frontiers.py and explore/planner.py:
//
//     score = 0.5 * cells - 1.0 * path metres (+50 if already the target,
//                                              -50 if the path is a tight fit)
//
// Path costs match control/path_planner.py's A* (8-connected, square safety
// margin). One Dijkstra flood answers every goal at once.
import { wrap } from './filter.js';

// Frontier: a known-free cell with an unknown 4-neighbour.
export function detectFrontiers(grid, ignored = null) {
  const { width: W, height: H, logOdds: L } = grid;
  const out = [];
  for (let i = 0; i < H; i++) for (let j = 0; j < W; j++) {
    const c = i * W + j;
    if (L[c] >= 0 || (ignored && ignored[c])) continue;
    if ((i > 0 && L[c - W] === 0) || (i < H - 1 && L[c + W] === 0) ||
        (j > 0 && L[c - 1] === 0) || (j < W - 1 && L[c + 1] === 0)) out.push(c);
  }
  return out;
}

export function clusterFrontiers(cells, W, minSize = 3) {
  const left = new Set(cells), out = [];
  for (const start of cells) {
    if (!left.delete(start)) continue;
    const group = [start];
    let si = 0, sj = 0;
    for (let q = 0; q < group.length; q++) {
      const c = group[q], i = (c / W) | 0, j = c % W;
      si += i; sj += j;
      for (let di = -1; di <= 1; di++) for (let dj = -1; dj <= 1; dj++) {
        const b = j + dj;
        if (b >= 0 && b < W && left.delete((i + di) * W + b)) group.push((i + di) * W + b);
      }
    }
    if (group.length >= minSize) out.push({ cells: group, ci: si / group.length, cj: sj / group.length, size: group.length });
  }
  return out.sort((a, b) => b.size - a.size);
}

// Cells the robot may drive on: known free, no wall within a square margin.
export function drivable(grid, margin) {
  const { width: W, height: H, logOdds: L } = grid;
  const ok = new Uint8Array(W * H);
  for (let c = 0; c < ok.length; c++) ok[c] = L[c] < 0 ? 1 : 0;
  for (let i = 0; i < H; i++) for (let j = 0; j < W; j++) {
    if (L[i * W + j] <= 0) continue;
    for (let a = Math.max(0, i - margin); a <= Math.min(H - 1, i + margin); a++) {
      ok.fill(0, a * W + Math.max(0, j - margin), a * W + Math.min(W, j + margin + 1));
    }
  }
  return ok;
}

// Shortest 8-connected path cost (metres) from start to every drivable cell.
// `start` may also be a list of cells, to measure distance to the nearest one.
export function flood(ok, W, H, start, res) {
  const cost = new Float64Array(W * H).fill(Infinity);
  const from = new Int32Array(W * H).fill(-1);
  const heap = new Int32Array(W * H * 2 + 16), key = new Float64Array(W * H * 2 + 16);
  let n = 0;
  const push = (c, k) => {
    let i = n++;
    while (i > 0) {
      const p = (i - 1) >> 1;
      if (key[p] <= k) break;
      heap[i] = heap[p]; key[i] = key[p]; i = p;
    }
    heap[i] = c; key[i] = k;
  };
  for (const c of typeof start === 'number' ? [start] : start) { cost[c] = 0; push(c, 0); }
  const diag = res * Math.SQRT2;
  while (n) {
    const c = heap[0], k = key[0];
    const lc = heap[--n], lk = key[n];
    let i = 0;
    for (;;) {
      let q = 2 * i + 1;
      if (q >= n) break;
      if (q + 1 < n && key[q + 1] < key[q]) q++;
      if (key[q] >= lk) break;
      heap[i] = heap[q]; key[i] = key[q]; i = q;
    }
    heap[i] = lc; key[i] = lk;
    if (k > cost[c]) continue;
    const ci = (c / W) | 0, cj = c % W;
    for (let di = -1; di <= 1; di++) for (let dj = -1; dj <= 1; dj++) {
      if (!di && !dj) continue;
      const a = ci + di, b = cj + dj;
      if (a < 0 || b < 0 || a >= H || b >= W) continue;
      const q = a * W + b;
      if (!ok[q]) continue;
      const v = k + (di && dj ? diag : res);
      if (v < cost[q]) { cost[q] = v; from[q] = c; push(q, v); }
    }
  }
  return { cost, from };
}

// Nearest drivable cell within half a metre: the robot may be standing closer
// to a wall than the margin allows, and would otherwise find no way out.
function snap(ok, start, grid) {
  if (ok[start]) return start;
  const { width: W, height: H } = grid, i = (start / W) | 0, j = start % W;
  let best = start, d = Infinity;
  for (let a = Math.max(0, i - 10); a <= Math.min(H - 1, i + 10); a++) {
    for (let b = Math.max(0, j - 10); b <= Math.min(W - 1, j + 10); b++) {
      const e = (a - i) ** 2 + (b - j) ** 2;
      if (ok[a * W + b] && e < d) { d = e; best = a * W + b; }
    }
  }
  return best;
}

export function chooseFrontier(clusters, start, grid, opts = {}) {
  const { margins = [0.45, 0.15], target = null, wallCheck = 7, snapStart = false } = opts;
  const { width: W, height: H, res, logOdds: L } = grid;
  const si = (start / W) | 0, sj = start % W;
  let cands = [];
  for (const f of clusters) {
    const ti = Math.floor(f.ci), tj = Math.floor(f.cj);
    let tight = false;
    for (let a = Math.max(0, ti - wallCheck); a < Math.min(H, ti + wallCheck + 1) && !tight; a++) {
      for (let b = Math.max(0, tj - wallCheck); b < Math.min(W, tj + wallCheck + 1); b++) {
        if (L[a * W + b] > 0) { tight = true; break; }
      }
    }
    if (tight) continue;
    cands.push({ f, ti, tj, d: (si - ti) ** 2 + (sj - tj) ** 2, x: grid.originX + f.cj * res, y: grid.originY + f.ci * res });
  }
  cands.sort((a, b) => a.d - b.d);
  const near = (c) => target && Math.hypot(c.x - target[0], c.y - target[1]) < 1;
  const top = [];
  const current = cands.find(near);
  if (current) top.push(current);
  for (const c of cands) {
    if (top.length >= 3) break;
    if (c !== current) top.push(c);
  }
  const floods = margins.map(() => null);
  let best = null;
  const scored = [];
  for (const c of top) {
    for (let m = 0; m < margins.length; m++) {
      const fl = floods[m] || (floods[m] = (() => {
        const ok = drivable(grid, Math.ceil(margins[m] / res));
        return { ok, ...flood(ok, W, H, snapStart ? snap(ok, start, grid) : start, res) };
      })());
      let goal = c.ti * W + c.tj;
      if (!fl.ok[goal]) goal = c.f.cells.find((q) => fl.ok[q]) ?? -1;
      if (goal < 0 || !Number.isFinite(fl.cost[goal])) continue;
      const cost = fl.cost[goal];
      const score = 0.5 * c.f.size - cost + (near(c) ? 50 : 0) - (m > 0 ? 50 : 0);
      const item = { x: c.x, y: c.y, size: c.f.size, cost, score, goal, from: fl.from, cluster: c.f };
      scored.push(item);
      if (!best || score > best.score) best = item;
      break;
    }
  }
  return { best, scored };
}

const cellXY = (g, c) => [g.originX + ((c % g.width) + 0.5) * g.res, g.originY + (((c / g.width) | 0) + 0.5) * g.res];

function trace(from, goal, grid) {
  const path = [];
  for (let c = goal; c >= 0; c = from[c]) path.push(cellXY(grid, c));
  return path.reverse();
}

export class Explorer {
  constructor(grid, { speed = 0.5 } = {}) {
    this.grid = grid;
    this.speed = speed;
    this.margins = [0.4, 0.28];
    this.ignored = new Uint8Array(grid.width * grid.height);
    this.path = [];
    this.target = null;
    this.options = [];   // scored candidates, for display
    this.choice = null;
    this.tick = 0;
    this.best = Infinity;
    this.bestTick = 0;
    this.spin = 0;
    this.back = 0;
    this.spun = new Set();
  }

  // goal: [x, y] in the map frame once the exit (or anything else) is known.
  // Returns the same command a player gives: {heading, throttle, reverse, turn}.
  command(pose, goal = null) {
    const t = this.tick++;
    if (this.back > 0) { this.back--; return { heading: pose[2], throttle: -this.speed }; }
    if (this.spin > 0) { this.spin--; return { heading: wrap(pose[2] + 1), throttle: 0 }; }
    if (t % 10 === 0 || !this.path.length) this._plan(pose, goal);
    if (!this.path.length) return { heading: wrap(pose[2] + 1), throttle: 0 };

    const end = this.path[this.path.length - 1];
    const d = Math.hypot(end[0] - pose[0], end[1] - pose[1]);
    if (d < this.best - 0.2) { this.best = d; this.bestTick = t; }
    if (t - this.bestTick > 110) { // 7 s without getting closer: wedged or unreachable
      this._giveUp(end);
      this.back = 14; this.spin = 12;
      this.path = [];
      return { heading: pose[2], throttle: 0 };
    }
    let wp = end;
    for (const p of this.path) if (Math.hypot(p[0] - pose[0], p[1] - pose[1]) > 0.45) { wp = p; break; }
    while (this.path.length > 1 && Math.hypot(this.path[0][0] - pose[0], this.path[0][1] - pose[1]) < 0.3) this.path.shift();
    return { heading: Math.atan2(wp[1] - pose[1], wp[0] - pose[0]), throttle: Math.min(this.speed, 0.15 + d) };
  }

  _plan(pose, goal) {
    const g = this.grid, W = g.width, H = g.height;
    const start = this._startCell(pose);
    if (goal) {
      for (const m of this.margins) {
        const ok = drivable(g, Math.ceil(m / g.res));
        const fl = flood(ok, W, H, snap(ok, start, g), g.res);
        const near = this._nearest(fl.cost, goal);
        if (near.d < 0.5) {
          this._setPath(trace(fl.from, near.c, g).concat([goal]));
          this.options = []; this.choice = { door: true, cost: fl.cost[near.c] };
          return;
        }
      }
    }
    const clusters = clusterFrontiers(detectFrontiers(g, this.ignored), W);
    const { best, scored } = chooseFrontier(clusters, start, g, { margins: this.margins, target: this.target, snapStart: true });
    this.options = scored; this.choice = best;
    if (best && best.cost > 0.3) {
      this.target = [best.x, best.y];
      this._setPath(trace(best.from, best.goal, g));
      return;
    }
    // Frontiers the score cannot reach (thin fans seen through a doorway):
    // go to the drivable cell nearest to one, as demo/py/runner.py does.
    const ok = drivable(g, Math.ceil(this.margins[1] / g.res));
    const fl = flood(ok, W, H, snap(ok, start, g), g.res);
    const cells = clusters.flatMap((f) => f.cells);
    if (cells.length) {
      // Distance to the nearest frontier, not measured through walls.
      const open = new Uint8Array(W * H);
      for (let c = 0; c < open.length; c++) open[c] = g.logOdds[c] <= 0 ? 1 : 0;
      const toEdge = flood(open, W, H, cells, g.res);
      let pick = -1, best2 = Infinity;
      for (let c = 0; c < open.length; c++) {
        const s = toEdge.cost[c] * 400 + fl.cost[c];
        if (s < best2) { best2 = s; pick = c; }
      }
      if (pick >= 0) {
        let edge = pick;
        while (toEdge.from[edge] >= 0) edge = toEdge.from[edge];
        const at = cellXY(g, edge), cost = fl.cost[pick];
        if (cost < 0.3) {
          const key = Math.round(at[0] * 2) + ',' + Math.round(at[1] * 2);
          if (this.spun.has(key)) this._giveUp(at); else { this.spun.add(key); this.spin = 10; }
          this.path = [];
          return;
        }
        const f = clusters.find((q) => q.cells.includes(edge)) || clusters[0];
        this.target = at;
        this.choice = { x: at[0], y: at[1], size: f.size, cost, score: 0.5 * f.size - cost, cluster: f };
        this.options = [this.choice];
        this._setPath(trace(fl.from, pick, g));
        return;
      }
    }
    this.ignored.fill(0); // nothing left: look at everything again
    this.spun.clear();
    this.spin = this.tick < 5 ? 0 : 10;
    this.path = [];
  }

  _setPath(path) {
    const end = path[path.length - 1];
    if (!this._end || Math.hypot(end[0] - this._end[0], end[1] - this._end[1]) > 0.5) {
      this.best = Infinity; this.bestTick = this.tick;
    }
    this._end = end;
    this.path = path;
  }

  _startCell(pose) {
    const g = this.grid;
    const i = Math.max(0, Math.min(g.height - 1, g.row(pose[1])));
    const j = Math.max(0, Math.min(g.width - 1, g.col(pose[0])));
    return i * g.width + j;
  }

  _nearest(cost, p) {
    const g = this.grid;
    let d = Infinity, c = 0;
    const gi = g.row(p[1]), gj = g.col(p[0]);
    for (let q = 0; q < cost.length; q++) {
      if (cost[q] === Infinity) continue;
      const e = (((q / g.width) | 0) - gi) ** 2 + (q % g.width - gj) ** 2;
      if (e < d) { d = e; c = q; }
    }
    return { c, d: Math.sqrt(d) * g.res };
  }

  _giveUp(p) {
    const g = this.grid, r = Math.round(0.75 / g.res), i = g.row(p[1]), j = g.col(p[0]);
    for (let a = Math.max(0, i - r); a <= Math.min(g.height - 1, i + r); a++) {
      for (let b = Math.max(0, j - r); b <= Math.min(g.width - 1, j + r); b++) {
        if ((a - i) ** 2 + (b - j) ** 2 <= r * r) this.ignored[a * g.width + b] = 1;
      }
    }
    this.target = null;
    this.best = Infinity; this.bestTick = this.tick;
  }
}

// Log-odds occupancy grid. Port of slam/occupancy.py with sticky_walls=False
// and wall_cells=1, the settings the project's FastSLAMConfig uses.
const F = Math.fround;
const LO_FREE = F(-0.7);
const LO_OCC = F(0.9);
const LO_CLAMP = 5;

export class OccupancyGrid {
  constructor({ res, width, height, originX = 0, originY = 0 }) {
    this.res = res;
    this.width = width;
    this.height = height;
    this.originX = originX;
    this.originY = originY;
    this.logOdds = new Float32Array(width * height); // row-major, 0 = unknown
    this.version = 0;
    this._hit = new Int32Array(width * height);
    this._stamp = 0;
    this._dist = null;
  }

  col(x) { return Math.floor((x - this.originX) / this.res); }
  row(y) { return Math.floor((y - this.originY) / this.res); }

  // slam.occupancy.distance_field: metres to the nearest occupied cell,
  // clipped at maxDist. Same result, but stamps discs around the few occupied
  // cells instead of shifting the whole grid once per offset.
  distanceField(maxDist, threshold = 0) {
    const { width: W, height: H, res, logOdds } = this;
    if (!this._dist) this._dist = new Float64Array(W * H);
    const out = this._dist.fill(maxDist);
    const offs = discOffsets(maxDist, res);
    for (let i = 0; i < H; i++) {
      for (let j = 0; j < W; j++) {
        if (logOdds[i * W + j] <= threshold) continue;
        for (let k = 0; k < offs.length; k += 3) {
          const a = i + offs[k], b = j + offs[k + 1];
          if (a < 0 || b < 0 || a >= H || b >= W) continue;
          const c = a * W + b;
          if (offs[k + 2] < out[c]) out[c] = offs[k + 2];
        }
      }
    }
    return out;
  }

  // slam.occupancy.update_map: free along each beam, occupied at its end.
  integrate(pose, scan) {
    const { ranges, angleMin, angleInc, rangeMin, rangeMax } = scan;
    const { width: W, height: H, logOdds, _hit } = this;
    const [x, y, th] = pose;
    const stamp = ++this._stamp;
    const n = ranges.length;
    const ends = [];
    for (let k = 0; k < n; k++) {
      const r = ranges[k];
      if (!Number.isFinite(r) || r < rangeMin || r > rangeMax) continue;
      const a = th + (angleMin + k * angleInc);
      const i = this.row(y + r * Math.sin(a)), j = this.col(x + r * Math.cos(a));
      ends.push(i, j);
      if (i >= 0 && j >= 0 && i < H && j < W) _hit[i * W + j] = stamp;
    }
    const i0 = this.row(y), j0 = this.col(x);
    const add = (i, j, d, free) => {
      if (i < 0 || j < 0 || i >= H || j >= W) return;
      const c = i * W + j;
      if (free && _hit[c] === stamp) return; // a neighbouring beam ended here
      logOdds[c] = Math.max(-LO_CLAMP, Math.min(LO_CLAMP, F(logOdds[c] + d)));
    };
    for (let e = 0; e < ends.length; e += 2) {
      const i1 = ends[e], j1 = ends[e + 1];
      bresenham(i0, j0, i1, j1, (i, j) => add(i, j, LO_FREE, true));
      add(i1, j1, LO_OCC, false);
    }
    this.version++;
  }
}

const offsetCache = new Map();
function discOffsets(maxDist, res) {
  const key = maxDist + '/' + res;
  if (!offsetCache.has(key)) {
    const r = Math.ceil(maxDist / res), out = [];
    for (let i = -r; i <= r; i++) for (let j = -r; j <= r; j++) {
      const d = Math.hypot(i, j) * res;
      if (d < maxDist) out.push(i, j, d);
    }
    offsetCache.set(key, out);
  }
  return offsetCache.get(key);
}

// Same tie-breaking as slam.occupancy.bresenham_line; excludes the end cell.
export function bresenham(x0, y0, x1, y1, visit) {
  const dx = Math.abs(x1 - x0), dy = Math.abs(y1 - y0);
  const sx = x0 > x1 ? -1 : 1, sy = y0 > y1 ? -1 : 1;
  let x = x0, y = y0;
  if (dx > dy) {
    let err = dx / 2;
    while (x !== x1) {
      visit(x, y);
      err -= dy;
      if (err < 0) { y += sy; err += dx; }
      x += sx;
    }
  } else {
    let err = dy / 2;
    while (y !== y1) {
      visit(x, y);
      err -= dx;
      if (err < 0) { x += sx; err += dy; }
      y += sy;
    }
  }
}

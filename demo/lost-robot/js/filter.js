// Particle filter over a single shared map. Port of slam/fastslam.py,
// slam/particles.py and models/motion.py. tests/parity.test.mjs replays a
// recorded Python run through it. Anything the project does not have is marked
// "game only" and is off by default.
export const wrap = (a) => {
  const t = (a + Math.PI) % (2 * Math.PI);
  return (t < 0 ? t + 2 * Math.PI : t) - Math.PI;
};

// models.motion.sample_motion_diffdrive defaults
export const MOTION = {
  alphas: [0.05, 0.01, 0.10, 0.05],
  floor: [0.005, 0.01],
  pSlip: 0.2,
  axle: 0.45,
};

export function sampleMotion(pose, vl, vr, dt, rng, m = MOTION) {
  const [x, y, th] = pose;
  const v = (vl + vr) / 2, w = (vr - vl) / m.axle;
  const [a1, a2, a3, a4] = m.alphas;
  let vn = v + rng.normal() * (a1 * Math.abs(v) + a2 * Math.abs(w) + m.floor[0]);
  const wn = w + rng.normal() * (a3 * Math.abs(v) + a4 * Math.abs(w) + m.floor[1]);
  if (m.pSlip > 0 && rng.random() < m.pSlip) vn *= rng.random() < 0.5 ? 0 : rng.random();
  if (Math.abs(wn) < 1e-6) {
    return [x + vn * dt * Math.cos(th), y + vn * dt * Math.sin(th), wrap(th)];
  }
  const r = vn / wn;
  return [
    x + r * (Math.sin(th + wn * dt) - Math.sin(th)),
    y - r * (Math.cos(th + wn * dt) - Math.cos(th)),
    wrap(th + wn * dt),
  ];
}

// slam.fastslam.FastSLAMConfig defaults (sensor_model="field", pose_estimate="mean")
export const FILTER = {
  resampleRatio: 0.5,
  sigmaHit: 0.05,
  zHit: 0.8,
  zRand: 0.2,
  pUnknown: 0.3,
  temperature: 1.0,
  roughenXY: 0,
  roughenTheta: 0,
  motion: MOTION,
  mapMaxSpread: Infinity, // game only: do not write the map while this unsure (m)
  searchBelowFit: 0,      // game only: roughen, and stop mapping, while the scan fits the map worse than this
};

export class ParticleFilter {
  constructor(grid, pose, n, rng, config = {}) {
    this.grid = grid;
    this.rng = rng;
    this.cfg = { ...FILTER, ...config };
    this.n = n;
    this.x = new Float64Array(n).fill(pose[0]);
    this.y = new Float64Array(n).fill(pose[1]);
    this.th = new Float64Array(n).fill(pose[2]);
    this.w = new Float64Array(n).fill(1 / n);
    // Pose of each particle (or of its parent) one tick ago, for smooth drawing.
    this.px = this.x.slice(); this.py = this.y.slice(); this.pth = this.th.slice();
    this.loglik = new Float64Array(n);
    this.pose = [...pose];
    this.spread = 0;
    this.fit = 1;
    this.resampled = false;
    this.match = new Float64Array(n); // how well each guess fits, see _score (for display only)
    this.judged = null; // called after weighting, before the bad guesses are dropped (for display only)
  }

  // Start with several hypotheses instead of one (game only). Every place gets
  // the same small cloud, so none is favoured before there is evidence.
  scatter(poses, sxy, sth) {
    const { rng } = this, m = poses.length;
    let dx = 0, dy = 0, da = 0;
    for (let i = 0; i < this.n; i++) {
      if (i % m === 0) { dx = rng.normal() * sxy; dy = rng.normal() * sxy; da = rng.normal() * sth; }
      const p = poses[i % m];
      this.x[i] = this.px[i] = p[0] + dx;
      this.y[i] = this.py[i] = p[1] + dy;
      this.th[i] = this.pth[i] = wrap(p[2] + da);
    }
    this.pose = this.estimate();
    this.spread = this._spread(this.pose);
  }

  // ParticleFilterSLAM.step: predict, weight, estimate, resample, map.
  step(vl, vr, dt, scan) {
    const { x, y, th, w, n, cfg, rng } = this;
    this.px.set(x); this.py.set(y); this.pth.set(th);
    for (let i = 0; i < n; i++) {
      const p = sampleMotion([x[i], y[i], th[i]], vl, vr, dt, rng, cfg.motion);
      x[i] = p[0]; y[i] = p[1]; th[i] = p[2];
    }
    this.resampled = false;
    if (!scan) {
      this.pose = this.estimate();
      this.spread = this._spread(this.pose);
      return this.pose;
    }
    this._score(scan);
    let top = -Infinity;
    for (let i = 0; i < n; i++) {
      this.loglik[i] = Math.log(Math.max(w[i], 1e-300)) + this.loglik[i] * cfg.temperature;
      if (this.loglik[i] > top) top = this.loglik[i];
    }
    let sum = 0;
    for (let i = 0; i < n; i++) sum += (w[i] = Math.exp(this.loglik[i] - top));
    for (let i = 0; i < n; i++) w[i] /= sum;

    this.pose = this.estimate();
    this.spread = this._spread(this.pose);
    this.judged?.(this, scan);
    if (this.effectiveSize() < n * cfg.resampleRatio) this._resample();
    if (this.spread <= cfg.mapMaxSpread && this.fit >= cfg.searchBelowFit) this.grid.integrate(this.pose, scan);
    return this.pose;
  }

  // ParticleFilterSLAM._likelihood_field_loglik
  _score(scan) {
    const { cfg, grid: g, n, x, y, th, loglik } = this;
    const { ranges, angleMin, angleInc, rangeMin, rangeMax } = scan;
    const bx = [], by = [];
    for (let k = 0; k < ranges.length; k++) {
      const r = ranges[k];
      if (!Number.isFinite(r) || r < rangeMin || r >= rangeMax - 0.1) continue;
      const a = angleMin + k * angleInc;
      bx.push(r * Math.cos(a)); by.push(r * Math.sin(a));
    }
    loglik.fill(0); this.match.fill(NaN);
    if (!bx.length) return;
    const dist = g.distanceField(3 * cfg.sigmaHit);
    const { width: W, height: H, res, originX, originY, logOdds } = g;
    const m = bx.length, lu = Math.log(cfg.pUnknown), lz = Math.log(cfg.zRand);
    const s2 = 1 / (2 * cfg.sigmaHit * cfg.sigmaHit);
    // Distances take few values (whole cells squared), so the exp and log are
    // tabulated: index = d^2 in cells, last entry = clipped.
    const top = 3 * cfg.sigmaHit, last = Math.ceil((top / res) ** 2) + 1;
    const hit = new Float64Array(last + 1), logp = new Float64Array(last + 1);
    for (let q = 0; q <= last; q++) {
      const d = q === last ? top : Math.sqrt(q) * res;
      hit[q] = Math.exp(-d * d * s2);
      logp[q] = Math.log(cfg.zHit * hit[q] + cfg.zRand);
    }
    const inv = 1 / (res * res);
    let known = 0, near = 0;
    for (let i = 0; i < n; i++) {
      const c = Math.cos(th[i]), s = Math.sin(th[i]), wi = this.w[i];
      let l = 0, kn = 0, nr = 0;
      for (let k = 0; k < m; k++) {
        const j = Math.floor((x[i] + c * bx[k] - s * by[k] - originX) / res);
        const r = Math.floor((y[i] + s * bx[k] + c * by[k] - originY) / res);
        if (r < 0 || j < 0 || r >= H || j >= W) { l += lz; continue; }
        const q = r * W + j;
        if (logOdds[q] === 0) { l += lu; continue; }
        const d = dist[q], t = d >= top ? last : (d * d * inv + 0.5) | 0;
        known += wi; near += wi * hit[t]; kn++; nr += hit[t];
        l += logp[t];
      }
      loglik[i] = l;
      if (kn > 4) this.match[i] = nr / kn;
    }
    // Share of known endpoints that land on a remembered wall (display and search).
    const f = known > 8 ? near / known : 1;
    this.fit += (f - this.fit) * 0.3;
  }

  estimate() {
    let sx = 0, sy = 0, sc = 0, ss = 0, sw = 0;
    for (let i = 0; i < this.n; i++) {
      const w = this.w[i];
      sw += w; sx += w * this.x[i]; sy += w * this.y[i];
      ss += w * Math.sin(this.th[i]); sc += w * Math.cos(this.th[i]);
    }
    return [sx / sw, sy / sw, Math.atan2(ss, sc)];
  }

  _spread(p) {
    let s = 0;
    for (let i = 0; i < this.n; i++) s += this.w[i] * ((this.x[i] - p[0]) ** 2 + (this.y[i] - p[1]) ** 2);
    return Math.sqrt(s);
  }

  effectiveSize() {
    let s = 1e-12;
    for (let i = 0; i < this.n; i++) s += this.w[i] * this.w[i];
    return 1 / s;
  }

  // ParticleSet.resample_low_variance (systematic resampling)
  _resample() {
    const { n, w, cfg, rng } = this;
    const idx = new Int32Array(n);
    const r0 = rng.random() / n;
    let j = 0, cdf = w[0];
    for (let i = 0; i < n; i++) {
      while (r0 + i / n >= cdf && j < n - 1) cdf += w[++j];
      idx[i] = j;
    }
    for (const key of ['x', 'y', 'th', 'px', 'py', 'pth']) {
      const src = this[key].slice();
      for (let i = 0; i < n; i++) this[key][i] = src[idx[i]];
    }
    let rx = cfg.roughenXY, rt = cfg.roughenTheta;
    if (this.fit < cfg.searchBelowFit) {
      const k = 1 - this.fit / cfg.searchBelowFit;
      rx += 0.04 + 0.12 * k; rt += 0.02 + 0.08 * k;
    }
    if (rx > 0 || rt > 0) {
      for (let i = 0; i < n; i++) {
        this.x[i] += rng.normal() * rx;
        this.y[i] += rng.normal() * rx;
        this.th[i] = wrap(this.th[i] + rng.normal() * rt);
      }
    }
    w.fill(1 / n);
    this.resampled = true;
  }

  // Separate groups of particles, largest first: [{x, y, th, mass}].
  // Groups are 0.4 m bins joined to their neighbours.
  modes(minMass = 0.08) {
    const bins = new Map(), size = 0.4;
    for (let i = 0; i < this.n; i++) {
      const a = Math.floor(this.x[i] / size), b = Math.floor(this.y[i] / size), k = a * 4096 + b;
      let e = bins.get(k);
      if (!e) bins.set(k, e = { a, b, x: 0, y: 0, c: 0, s: 0, m: 0, seen: false });
      const w = this.w[i];
      e.x += w * this.x[i]; e.y += w * this.y[i]; e.m += w;
      e.c += w * Math.cos(this.th[i]); e.s += w * Math.sin(this.th[i]);
    }
    const out = [];
    for (const start of bins.values()) {
      if (start.seen) continue;
      start.seen = true;
      const stack = [start];
      let x = 0, y = 0, c = 0, s = 0, m = 0;
      while (stack.length) {
        const e = stack.pop();
        x += e.x; y += e.y; c += e.c; s += e.s; m += e.m;
        for (let da = -1; da <= 1; da++) for (let db = -1; db <= 1; db++) {
          const q = bins.get((e.a + da) * 4096 + e.b + db);
          if (q && !q.seen) { q.seen = true; stack.push(q); }
        }
      }
      if (m >= minMass) out.push({ x: x / m, y: y / m, th: Math.atan2(s, c), mass: m });
    }
    return out.sort((p, q) => q.mass - p.mass);
  }
}

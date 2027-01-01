// Watches one robot's filter and writes down what it did, tick by tick: the
// guesses, how well each fitted, the beams, and whether the map was drawn.
// The thinking view, the hints, the lessons and the workbench all read these
// frames, so nothing they say or draw is made up. It changes nothing.
import { BEAMS, WALK } from './rules.js';

export const SAMPLE = 72; // guesses kept per frame, evenly out of all of them
export const BEAM = { none: 0, fits: 1, misses: 2, fresh: 3 }; // what one beam met, seen from one guess
const MAP_EVERY = 1.5; // s between kept maps

// For each beam of a scan, seen from one pose: does it end on a remembered
// wall (within 10 cm), on ground remembered as something else, or on ground
// not yet in the map? Must be asked before the map takes this scan in.
export function judgeBeams(grid, pose, scan, near = 0.1) {
  const { ranges, angleMin, angleInc, rangeMin, rangeMax } = scan, { width: W, height: H, res, logOdds } = grid, dist = grid._dist;
  const out = new Uint8Array(ranges.length);
  for (let k = 0; k < ranges.length; k++) {
    const r = ranges[k];
    if (!Number.isFinite(r) || r < rangeMin || r >= rangeMax - 0.1) continue;
    const a = pose[2] + angleMin + k * angleInc;
    const j = grid.col(pose[0] + r * Math.cos(a)), i = grid.row(pose[1] + r * Math.sin(a));
    if (i < 0 || j < 0 || i >= H || j >= W) { out[k] = BEAM.misses; continue; }
    const c = i * W + j;
    out[k] = logOdds[c] === 0 ? BEAM.fresh : dist[c] <= near + res * 0.01 ? BEAM.fits : BEAM.misses;
  }
  return out;
}

export class Recorder {
  constructor(agent, { keep = true } = {}) {
    this.agent = agent; this.keep = keep;
    this.frames = []; this.maps = [];
    this.last = null; this._judged = null;
    this.version = agent.grid.version; this.mapAt = -9;
    agent.filter.judged = (f, scan) => { this._judged = this._look(f, scan); };
  }

  _look(f, scan) {
    const { n } = f, m = Math.min(SAMPLE, n), g = { x: new Float32Array(m), y: new Float32Array(m), th: new Float32Array(m), w: new Float32Array(m), fit: new Float32Array(m) };
    let best = 0, worst = -1;
    for (let i = 1; i < n; i++) if (f.w[i] > f.w[best]) best = i;
    for (let s = 0; s < m; s++) {
      const i = Math.floor(((s + 0.5) * n) / m);
      g.x[s] = f.x[i]; g.y[s] = f.y[i]; g.th[s] = f.th[i]; g.w[s] = f.w[i] * n; g.fit[s] = f.match[i];
      if (!Number.isNaN(f.match[i]) && (worst < 0 || f.match[i] < f.match[worst])) worst = i;
    }
    if (!scan) return g;
    const one = (i) => ({ pose: [f.x[i], f.y[i], f.th[i]], fit: f.match[i], beams: judgeBeams(f.grid, [f.x[i], f.y[i], f.th[i]], scan) });
    g.best = one(best); g.worst = worst < 0 ? null : one(worst);
    return g;
  }

  // Call once after each tick of the agent.
  note(time, feeling = '') {
    const { agent } = this, { filter: f, body, scan, grid } = agent;
    const guesses = this._judged || this._look(f, null);
    this._judged = null;
    let fired = 0, hits = 0;
    if (scan) for (const r of scan.ranges) if (!Number.isNaN(r)) { fired++; if (Number.isFinite(r)) hits++; }
    const fr = {
      time, feeling, guesses, n: f.n, pose: [...f.pose], real: [...body.pose], spread: f.spread, fit: f.fit, error: agent.error,
      speed: Math.abs(body.v), wheels: agent.wheels, // m/s, what the encoders said
      range: agent.range, fired, hits, ranges: scan ? Float32Array.from(scan.ranges) : null,
      rooms: agent.modes.length, dropped: f.resampled, still: agent.still,
      drew: grid.version !== this.version, // the map took this scan in
      map: Math.max(0, this.maps.length - 1),
    };
    this.version = grid.version;
    this.last = fr;
    if (!this.keep) return fr;
    if ((fr.drew && time - this.mapAt >= MAP_EVERY) || !this.maps.length) { this.mapAt = time; this.maps.push(Float32Array.from(grid.logOdds)); fr.map = this.maps.length - 1; }
    this.frames.push(fr);
    return fr;
  }

  stop() { this.agent.filter.judged = null; }
}

export const cm = (v) => (v < 0.995 ? `${Math.max(1, Math.round(v * 100))}\u00a0cm` : `${v.toFixed(1)}\u00a0m`);
export const ALL = BEAMS;
export const running = (fr) => fr.speed > WALK * 1.3;

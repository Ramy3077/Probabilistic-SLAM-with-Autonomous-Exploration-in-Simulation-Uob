// The JavaScript filter against the project's Python code. reference.json is
// recorded by tools/make_reference.py; tests/test_lost_robot_reference.py in
// the main suite fails if the Python code moves away from it.
import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { replayRng } from '../js/rng.js';
import { OccupancyGrid } from '../js/occupancy.js';
import { ParticleFilter, sampleMotion } from '../js/filter.js';
import { detectFrontiers, clusterFrontiers, chooseFrontier } from '../js/explorer.js';

const ref = JSON.parse(readFileSync(new URL('./reference.json', import.meta.url)));
const near = (a, b, tol, what) => assert.ok(Math.abs(a - b) <= tol, `${what}: ${a} vs ${b}`);
const newGrid = () => new OccupancyGrid({ res: ref.res, width: ref.width, height: ref.height });

test('motion model reproduces models/motion.py draw for draw', () => {
  const rng = replayRng(ref.motion.normals, ref.motion.uniforms);
  for (const c of ref.motion.cases) {
    const out = sampleMotion(c.pose, c.vl, c.vr, ref.dt, rng);
    out.forEach((v, k) => near(v, c.out[k], 1e-12, 'pose'));
  }
  assert.deepEqual(rng.used(), [ref.motion.normals.length, ref.motion.uniforms.length]);
});

test('distance field reproduces slam/occupancy.py', () => {
  const g = newGrid(), { width: W, height: H } = g;
  const box = (i0, i1, j0, j1) => { for (let i = i0; i < i1; i++) for (let j = j0; j < j1; j++) g.logOdds[i * W + j] = 1; };
  box(0, 2, 0, W); box(H - 2, H, 0, W); box(0, H, 0, 2); box(0, H, W - 2, W);
  box(2, 50, 52, 54); box(60, 66, 20, 30); box(30, 34, 80, 84);
  const d = g.distanceField(0.15);
  near(d.reduce((a, b) => a + b, 0), ref.distance_sum, 1e-6, 'sum');
  ref.distance_row_31.forEach((v, j) => near(d[31 * W + j], v, 1e-12, `row 31, col ${j}`));
});

function replay() {
  const { run } = ref;
  const grid = newGrid();
  const rng = replayRng(run.normals, run.uniforms);
  const f = new ParticleFilter(grid, run.start, run.particles, rng);
  const worst = { pose: 0, resamples: 0 };
  for (const [t, s] of run.steps.entries()) {
    const ranges = s.ranges.map((r) => (r === null ? Infinity : r));
    const est = f.step(s.vl, s.vr, ref.dt, {
      ranges, angleMin: -Math.PI, angleInc: (2 * Math.PI) / ranges.length, rangeMin: 0.1, rangeMax: ref.range_max,
    });
    est.forEach((v, k) => { worst.pose = Math.max(worst.pose, Math.abs(v - s.est[k])); });
    assert.equal(f.resampled, s.resampled, `resample decision at tick ${t}`);
    worst.resamples += f.resampled ? 1 : 0;
  }
  return { grid, f, rng, worst };
}

test('90 ticks of the whole filter land on the same poses and the same map', () => {
  const { grid, rng, worst } = replay();
  assert.ok(worst.pose < 1e-9, `worst pose difference ${worst.pose}`);
  assert.ok(worst.resamples > 10, 'the recorded run exercises resampling');
  let cells = 0;
  ref.run.log_odds.forEach((v, c) => { if (Math.abs(v - grid.logOdds[c]) > 2e-5) cells++; });
  assert.equal(cells, 0, 'map cells that differ');
  assert.deepEqual(rng.used(), [ref.run.normals.length, ref.run.uniforms.length]);
});

test('frontiers and the chosen goal match explore/', () => {
  const { grid } = replay(), W = grid.width;
  const cells = detectFrontiers(grid);
  assert.equal(cells.length, ref.frontiers.cells);
  const clusters = clusterFrontiers(cells, W);
  assert.deepEqual(clusters.map((c) => c.size), ref.frontiers.sizes);
  for (const p of ref.frontiers.picks) {
    const { best } = chooseFrontier(clusters, p.start[0] * W + p.start[1], grid, { target: p.current });
    if (p.centroid === null) { assert.equal(best, null); continue; }
    near(best.cluster.ci, p.centroid[0], 1e-9, 'centroid row');
    near(best.cluster.cj, p.centroid[1], 1e-9, 'centroid col');
    assert.equal(best.size, p.size);
  }
});

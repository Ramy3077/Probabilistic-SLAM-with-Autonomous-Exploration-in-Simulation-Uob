// How the autopilot fares on every floor: node demo/lost-robot/tools/tune.mjs [runs]
import { LEVELS } from '../js/levels.js';
import { generateFloor, checkFloor } from '../js/generator.js';
import { Game } from '../js/game.js';
import { Autopilot, Veteran } from '../js/autopilot.js';
import { Worker, isMainThread, workerData } from 'node:worker_threads';
import { cpus } from 'node:os';

const runs = Number(process.argv[2] || 2);
const row = (name, level, opts = {}) => {
  let won = 0, t = 0, left = 0, worst = 0, lost = 0, walls = 0, ms = 0, ticks = 0;
  for (let seed = 1; seed <= runs; seed++) {
    const g = new Game(level, { seed, particles: 250, ...opts });
    const pilot = opts.speed ? new Autopilot(g, opts) : new Veteran(g);
    const t0 = performance.now();
    while (g.state === 'play') { g.tick(pilot.command()); g.drain(); ticks++; }
    ms += performance.now() - t0;
    const s = g.summary();
    won += g.state === 'won'; t += s.time; left += s.battery; worst = Math.max(worst, s.worstError); lost += s.lostTime; walls += s.wallsRight;
  }
  const c = checkFloor(level), f = (v, d = 1) => (v / runs).toFixed(d);
  console.log(`${name.padEnd(18)} won ${won}/${runs}  time ${f(t)}s  left ${f(left)}/${level.battery}  worst err ${worst.toFixed(2)}m  lost ${f(lost)}s  walls ${f(walls * 100, 0)}%  route ${c.route.toFixed(1)}m slack ${c.slack.toFixed(2)}  ${(ms / ticks).toFixed(2)}ms/tick`);
};
const jobs = [];
// speed 0 stands for the veteran, who knows the way; the others explore.
for (const speed of (process.argv[3] || '0,0.7').split(',').map(Number)) {
  for (const l of LEVELS) jobs.push([`${l.name} @${speed}`, () => l, speed]);
  for (const d of [1, 2, 3, 4, 6, 9]) jobs.push([`endless ${d} @${speed}`, () => generateFloor(42, d), speed]);
}
if (isMainThread) {
  const n = cpus().length;
  for (let k = 0; k < n; k++) new Worker(new URL(import.meta.url), { workerData: { k, n }, argv: process.argv.slice(2) });
} else {
  jobs.forEach(([name, level, speed], i) => { if (i % workerData.n === workerData.k) row(name, level(), { speed }); });
}

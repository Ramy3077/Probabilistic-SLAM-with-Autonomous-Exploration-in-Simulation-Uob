// How someone who has never seen a floor fares on it: js/autopilot.js,
// Newcomer. Three visits by the same person, who learns nothing in between,
// so "by the third" is a floor and not a promise.
// Run: node demo/lost-robot/tools/newcomer.mjs [floor|all] [people] [battery, 0 for the floor's own] [kinds]
import { Worker, isMainThread, workerData, parentPort } from 'node:worker_threads';
import { cpus } from 'node:os';
import { LEVELS } from '../js/levels.js';
import { Game } from '../js/game.js';
import { Newcomer } from '../js/autopilot.js';

export function visit(level, person, nth = 1, opts = {}, losses = nth - 1) {
  const g = new Game(level, { seed: person * 10 + nth, particles: 300, losses });
  const p = new Newcomer(g, { seed: person, ...opts });
  let torn = 0;
  while (g.state === 'play') { g.tick(p.command()); torn = Math.max(torn, g.me.filter.spread); g.drain(); }
  return { won: g.state === 'won', time: g.time, left: g.battery, used: g.capacity - g.battery, bumps: g.bumps, lost: g.lostTime, run: g.runTime, torn, toDoor: g.state === 'won' ? 0 : g.summary().toDoor };
}

const KINDS = { newcomer: {}, 'never runs': { runs: 0, rash: 0 }, 'runs everything': { runs: 1, rash: 1 } };
if (!isMainThread && workerData?.newcomer) {
  for (const j of workerData.jobs) parentPort.postMessage([j, visit({ ...LEVELS[j[0]], ...workerData.change }, j[2], j[3], KINDS[j[1]])]);
} else if (isMainThread && process.argv[1]?.endsWith('newcomer.mjs')) {
  const [, , which = 'all', people = 40, battery] = process.argv, change = Number(battery) ? { battery: Number(battery) } : {};
  const floors = LEVELS.map((l, i) => i).filter((i) => which === 'all' || LEVELS[i].id === which);
  const kinds = process.argv[5] === 'kinds' ? Object.keys(KINDS) : ['newcomer'], jobs = [], out = new Map();
  for (const f of floors) for (const k of kinds) for (let p = 1; p <= people; p++) for (let n = 1; n <= 3; n++) jobs.push([f, k, p, n]);
  const n = cpus().length;
  await Promise.all(Array.from({ length: n }, (_, w) => new Promise((done, fail) => {
    const t = new Worker(new URL(import.meta.url), { workerData: { newcomer: true, change, jobs: jobs.filter((_, i) => i % n === w) } });
    t.on('message', ([j, r]) => out.set(j.join(), r)); t.on('exit', done); t.on('error', fail);
  })));
  for (const f of floors) for (const k of kinds) {
    const of = (p, q) => out.get([f, k, p, q].join()), all = Array.from({ length: people }, (_, p) => [1, 2, 3].map((q) => of(p + 1, q)));
    const first = all.filter((a) => a[0].won).length, third = all.filter((a) => a.some((v) => v.won)).length, flat = all.flat(), mean = (g) => flat.reduce((a, v) => a + v[g], 0) / flat.length;
    const mid = flat.filter((v) => v.won).map((v) => v.used).sort((a, b) => a - b), q = (x) => mid[Math.floor(mid.length * x)]?.toFixed(0) ?? '-';
    console.log(`${LEVELS[f].name.padEnd(12)} ${k.padEnd(16)} first visit ${String(Math.round((first / people) * 100)).padStart(3)}%  by the third ${String(Math.round((third / people) * 100)).padStart(3)}%  all visits ${Math.round(flat.filter((v) => v.won).length / flat.length * 100)}%  battery used by winners ${q(0.5)} (75%: ${q(0.75)}, 90%: ${q(0.9)})  lost ${mean('lost').toFixed(1)} s  ran ${mean('run').toFixed(1)} s  knocks ${mean('bumps').toFixed(1)}  widest spread ${mean('torn').toFixed(2)} m`);
  }
}

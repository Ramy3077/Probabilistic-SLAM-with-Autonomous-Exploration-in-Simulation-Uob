// How ordinary players fare on a floor. A "person" here steers with the eight
// arrow directions, acts on what was true a moment ago (their reaction time),
// aims loosely, stops to look when lost, and misjudges corners. Nothing is
// tuned per floor. Run: node demo/lost-robot/tools/fairness.mjs [floor] [seeds]
import { Worker, isMainThread, workerData, parentPort } from 'node:worker_threads';
import { cpus } from 'node:os';
import { LEVELS } from '../js/levels.js';
import { Game } from '../js/game.js';
import { Veteran } from '../js/autopilot.js';
import { makeRng } from '../js/rng.js';
import * as R from '../js/rules.js';

// delay: s between seeing and doing. aim: rad of slow wander in where they point.
export class Person {
  constructor(game, { delay = 0.25, aim = 0.12, daring = 1, seed = 1 } = {}) {
    this.game = game; this.rng = makeRng(seed * 977 + 5); this.aim = aim; this.off = 0;
    this.eye = new Veteran(game, { daring });
    this.lag = Math.round(delay / R.DT);
    this.queue = [];
    this.hold = 0;
  }

  command() {
    const want = this.eye.command();
    this.off = this.off * 0.97 + this.rng.normal() * this.aim * 0.24;
    if (want.heading !== null) {
      // Keep the held key until the wish is clearly nearer to another one.
      const h = want.heading + this.off, step = Math.PI / 4;
      const away = Math.abs(Math.atan2(Math.sin(h - this.hold), Math.cos(h - this.hold)));
      if (away > step * 0.62) this.hold = Math.round(h / step) * step;
      want.heading = this.hold;
    }
    this.queue.push(want);
    return this.queue.length > this.lag ? this.queue.shift() : { heading: null, throttle: 0 };
  }
}

export function trial(level, seed, opts) {
  const g = new Game(level, { seed, particles: 300, losses: opts.losses || 0 });
  const p = opts.perfect ? new Veteran(g, opts) : new Person(g, { ...opts, seed });
  while (g.state === 'play') { g.tick(p.command()); g.drain(); }
  const { used, swift } = g.summary();
  return { won: g.state === 'won', time: g.time, bumps: g.bumps, left: g.battery, used: g.state === 'won' ? used : Infinity, swift };
}

const ROWS = [
  ['plain walk, perfect steering', { perfect: true, daring: 0 }],
  ['plain walk, 0.25 s', { delay: 0.25, daring: 0 }],
  ['runs, perfect steering', { perfect: true }],
  ['runs, 0.13 s', { delay: 0.125 }],
  ['runs, 0.25 s', { delay: 0.25 }],
  ['runs, 0.35 s', { delay: 0.35 }],
  ['runs, 0.45 s', { delay: 0.45 }],
  ['runs, 0.35 s, careless aim', { delay: 0.35, aim: 0.3 }],
  ['runs, 0.35 s, timid', { delay: 0.35, daring: 0.6 }],
];

if (!isMainThread && workerData?.fairness) {
  const { level, jobs } = workerData;
  parentPort.postMessage(jobs.map(([row, seed]) => [row, trial(level, seed, ROWS[row][1])]));
} else if (isMainThread && process.argv[1]?.endsWith('fairness.mjs')) {
  const level = LEVELS.find((l) => l.id === (process.argv[2] || 'haste')), seeds = Number(process.argv[3] || 24);
  if (process.argv[4]) level.battery = Number(process.argv[4]);
  const jobs = ROWS.flatMap((_, r) => Array.from({ length: seeds }, (_, s) => [r, s + 1]));
  const n = cpus().length, out = ROWS.map(() => []);
  await Promise.all(Array.from({ length: n }, (_, k) => new Promise((done, fail) => {
    const w = new Worker(new URL(import.meta.url), { workerData: { fairness: true, level, jobs: jobs.filter((_, i) => i % n === k) } });
    w.on('message', (m) => m.forEach(([r, t]) => out[r].push(t))); w.on('exit', done); w.on('error', fail);
  })));
  console.log(`${level.name}, battery ${level.battery}, ${seeds} seeds each`);
  ROWS.forEach(([name], r) => {
    const t = out[r], wins = t.filter((x) => x.won), p = wins.length / t.length, mid = wins.map((x) => x.time).sort((a, b) => a - b)[wins.length >> 1];
    console.log(`${name.padEnd(30)} won ${String(wins.length).padStart(2)}/${t.length}  within 3 tries ${String(Math.round((1 - (1 - p) ** 3) * 100)).padStart(3)}%  median win ${mid ? mid.toFixed(0) + ' s' : '-'}  knocks ${(t.reduce((a, x) => a + x.bumps, 0) / t.length).toFixed(1)}${level.swift ? `  swift ${t.filter((x) => x.swift).length}/${t.length}, least used ${Math.min(...t.map((x) => x.used)).toFixed(1)}` : ''}`);
  });
}

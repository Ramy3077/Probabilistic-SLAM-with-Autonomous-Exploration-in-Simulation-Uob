// Haste is for ordinary hands. These players know the way; tests/newcomer.test.mjs
// has those who do not. The full table is tools/fairness.mjs. Run: node --test "demo/lost-robot/tests/*.test.mjs"
import test from 'node:test';
import assert from 'node:assert/strict';
import { LEVELS } from '../js/levels.js';
import { Game } from '../js/game.js';
import { Veteran } from '../js/autopilot.js';
import { trial } from '../tools/fairness.mjs';

const haste = LEVELS.find((l) => l.id === 'haste');
const used = (opts, seed) => trial(haste, seed, opts).used, ten = Array.from({ length: 10 }, (_, s) => s + 1);
const wins = (opts, n = 10) => Array.from({ length: n }, (_, s) => trial(haste, s + 1, opts)).filter((t) => t.won).length;

test('Haste: reacting in a quarter of a second wins most tries', () => assert.ok(wins({ delay: 0.25 }) >= 7));
test('Haste: reacting in 0.45 s, with eight directions, still wins within a few tries', () => assert.ok(wins({ delay: 0.45 }) >= 4));

test('the swift mark is for running: those who know the way get it, and nobody gets it at a walk', () => {
  for (const delay of [0.125, 0.25, 0.35]) assert.ok(ten.filter((s) => used({ delay }, s) <= haste.swift).length >= 6, `${delay} s`);
  for (const s of ten) for (const walk of [{ perfect: true, daring: 0 }, { delay: 0.125, daring: 0 }]) assert.ok(used(walk, s) > haste.swift, `seed ${s}`);
});

test('the swift mark counts what was used, so a fuller battery after losses does not help', () => {
  for (const losses of [0, 1, 3]) for (const [daring, got] of [[0, false], [1, true]]) {
    const t = trial(haste, 1, { perfect: true, daring, losses });
    assert.ok(t.won); assert.equal(t.swift, got, `${losses} losses, used ${t.used}`);
  }
});

test('even a flawless walk that grazes every corner does not get the swift mark', () => {
  const g = new Game(haste, { seed: 1, particles: 100 }), who = new Veteran(g, { daring: 0 });
  who.goal = g.world.exit; who.field = g.world.distances(g.world.exit, 0.2);
  while (g.state === 'play') { g.tick(who.command()); g.drain(); }
  g.battery = g.capacity - 30; // and if it had been quicker still
  const f = g.summary();
  assert.ok(g.state === 'won' && f.used === 30 && !f.swift);
});

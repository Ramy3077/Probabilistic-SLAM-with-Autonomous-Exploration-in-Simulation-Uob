// Haste is for ordinary hands: slow reactions win it, a plain walk does not.
// The full table is tools/fairness.mjs. Run: node --test "demo/lost-robot/tests/*.test.mjs"
import test from 'node:test';
import assert from 'node:assert/strict';
import { LEVELS } from '../js/levels.js';
import { trial } from '../tools/fairness.mjs';

const haste = LEVELS.find((l) => l.id === 'haste');
const wins = (opts, n = 10) => Array.from({ length: n }, (_, s) => trial(haste, s + 1, opts)).filter((t) => t.won).length;

test('Haste: reacting in a quarter of a second wins most tries', () => assert.ok(wins({ delay: 0.25 }) >= 7));
test('Haste: reacting in 0.45 s, with eight directions, still wins within a few tries', () => assert.ok(wins({ delay: 0.45 }) >= 4));
test('Haste: walking all the way fails, however well it is steered', () => {
  assert.equal(wins({ perfect: true, daring: 0 }), 0);
  assert.equal(wins({ delay: 0.25, daring: 0 }, 5), 0);
});

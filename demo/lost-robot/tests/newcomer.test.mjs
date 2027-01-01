// A first visit is winnable by someone slow, clumsy and new to the floor. The
// full table is tools/newcomer.mjs. Run: node --test "demo/lost-robot/tests/*.test.mjs"
import test from 'node:test';
import assert from 'node:assert/strict';
import { LEVELS } from '../js/levels.js';
import { Game } from '../js/game.js';
import { visit } from '../tools/newcomer.mjs';
import * as R from '../js/rules.js';

const haste = LEVELS.find((l) => l.id === 'haste'), people = Array.from({ length: 10 }, (_, i) => i + 1);

test('Haste: most newcomers finish on the first visit, all ten by the third', () => {
  const first = people.filter((p) => visit(haste, p, 1).won);
  assert.ok(first.length >= 7, `${first.length} of 10`);
  for (const p of people) if (!first.includes(p)) assert.ok(visit(haste, p, 2).won || visit(haste, p, 3).won, `person ${p}`);
});

test('Haste still shows its lesson: running spreads the guesses, walking does not', () => {
  const mean = (opts) => people.slice(0, 6).reduce((a, p) => a + visit(haste, p, 1, opts).torn / 6, 0);
  const walks = mean({ runs: 0, rash: 0 }), runs = mean({});
  assert.ok(runs > walks * 1.5 && runs > 2 * R.SURE, `${runs.toFixed(2)} m against ${walks.toFixed(2)} m`);
});

for (const l of LEVELS.filter((q) => q !== haste)) test(`${l.name}: newcomers finish most first visits`, () => {
  const won = people.slice(0, 6).filter((p) => visit(l, p, 1).won).length;
  assert.ok(won >= 4, `${won} of 6`);
});

test('a floor that has beaten you gives a fuller battery, up to a limit, and never in a race', () => {
  const full = (losses, race) => new Game({ ...haste }, { seed: 1, particles: 20, losses, race }).capacity;
  assert.equal(full(0), haste.battery);
  assert.equal(full(1), Math.round(haste.battery * 1.2));
  assert.equal(full(9), Math.round(haste.battery * 1.6));
  assert.equal(full(3, true), haste.battery);
});

// Endless floors are solvable: checked by route for many, by play for some. Run: node --test "demo/lost-robot/tests/*.test.mjs"
import test from 'node:test';
import assert from 'node:assert/strict';
import { generateFloor, checkFloor } from '../js/generator.js';
import { Game } from '../js/game.js';
import { Veteran } from '../js/autopilot.js';

const play = (g, command) => { while (g.state === 'play') g.tick(command()); return g; };
const veteran = (g, opts) => { const v = new Veteran(g, opts); return play(g, () => v.command()); };

test('1500 generated floors: a route wider than the robot, and battery to spare', () => {
  let tightest = Infinity;
  for (let depth = 1; depth <= 15; depth++) for (let seed = 0; seed < 100; seed++) {
    const f = generateFloor(seed, depth);
    const c = checkFloor(f);
    assert.ok(c.ok, `seed ${seed} depth ${depth}`);
    tightest = Math.min(tightest, c.slack);
  }
  assert.ok(tightest >= 2, `battery is at least twice the walk (tightest ${tightest.toFixed(2)})`);
});

test('generated floors are the same for the same seed', () => {
  assert.deepEqual(generateFloor(7, 3), generateFloor(7, 3));
  assert.notDeepEqual(generateFloor(7, 3).map, generateFloor(8, 3).map);
});

test('generated floors are won in play, with the real filter', () => {
  for (let depth = 1; depth <= 12; depth++) {
    const g = veteran(new Game(generateFloor(100 + depth, depth), { seed: depth, particles: 250 }));
    assert.equal(g.state, 'won', `depth ${depth}: ${g.reason}`);
  }
});

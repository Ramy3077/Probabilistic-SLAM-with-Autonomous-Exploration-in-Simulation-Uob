// Every handmade floor can be won, in play, with the real filter. Run: node --test "demo/lost-robot/tests/*.test.mjs"
import test from 'node:test';
import assert from 'node:assert/strict';
import { LEVELS } from '../js/levels.js';
import { Game } from '../js/game.js';
import { Veteran } from '../js/autopilot.js';

const level = (id) => LEVELS.find((l) => l.id === id);
const play = (g, command) => { while (g.state === 'play') g.tick(command()); return g; };
const veteran = (g, opts) => { const v = new Veteran(g, opts); return play(g, () => v.command()); };

for (const l of LEVELS) {
  test(`"${l.name}" can be won by someone who knows the way`, () => {
    for (let seed = 1; seed <= 4; seed++) {
      const g = veteran(new Game(l, { seed, particles: 300 }));
      assert.equal(g.state, 'won', `seed ${seed}: ${g.reason}`);
      if (g.person) assert.ok(g.person.found);
    }
  });
}

test('Haste cannot be walked: running is the lesson', () => {
  for (let seed = 1; seed <= 6; seed++) {
    const g = veteran(new Game(level('haste'), { seed, particles: 250 }), { daring: 0 });
    assert.equal(g.state, 'lost', `seed ${seed}`);
  }
});

// Every loss explains itself. Run: node --test "demo/lost-robot/tests/*.test.mjs"
import test from 'node:test';
import assert from 'node:assert/strict';
import { LEVELS } from '../js/levels.js';
import { Game } from '../js/game.js';
import { ending } from '../js/story.js';
import * as R from '../js/rules.js';

const STILL = { heading: null, throttle: 0 };
const level = (id, battery) => { const l = LEVELS.find((q) => q.id === id); return battery ? { ...l, battery } : l; };
const lose = (g, cmd = () => STILL) => { while (g.state === 'play') g.tick(cmd(g)); assert.equal(g.state, 'lost'); return ending(g, 'floor'); };
const game = (id, battery) => new Game(level(id, battery), { seed: 1, particles: 60 });

test('on every floor a loss says how far was left and what to do', () => {
  for (const l of LEVELS) {
    const e = lose(game(l.id, 6), () => ({ heading: 0, throttle: R.WALK }));
    assert.match(e.line, /\d m|\d%/, l.name);
    assert.ok(e.advice.length > 20, l.name);
  }
});

test('the advice names the cost that mattered', () => {
  assert.match(lose(game('haste', 8)).advice, /never set off/);
  assert.match(lose(game('haste', 12), () => ({ heading: 0, throttle: R.WALK })).advice, /never ran/);
  const g = game('light', 40);
  assert.match(lose(g, () => ({ heading: Math.floor(g.time) % 2 ? Math.PI / 2 : -Math.PI / 2, throttle: R.RUN })).advice, /knocks cost/);
});

test('someone left behind is mentioned, and the ring too', () => {
  assert.match(lose(game('someone', 5)).line, /still .* away/);
  const g = game('light', 5);
  lose(g);
  g.me.body.pose = [...g.world.exit, 0]; g.inside = 0.6;
  const e = ending(g, 'floor');
  assert.match(e.line, /60% of you/);
  assert.match(e.advice, /Stop in the ring/);
});

test('dying while the door opens is not blamed on doubt', () => {
  const g = game('light', 5);
  lose(g);
  g.me.body.pose = [...g.world.exit, 0]; g.inside = 1;
  const e = ending(g, 'floor');
  assert.doesNotMatch(e.line, /Only 100%/);
  assert.match(e.line, /door was opening/);
  assert.doesNotMatch(e.advice, /walls come together/);
});

test('it is only called close when it was', () => {
  const g = game('haste', 8);
  lose(g);
  Object.assign(g, { stillTime: 0, lostTime: 0, bumps: 0, runTime: g.time });
  assert.ok(g.summary().toDoor > 10);
  assert.doesNotMatch(ending(g, 'floor').advice, /close/);
  g.me.body.pose = [g.world.exit[0], g.world.exit[1] - 0.8, 0];
  assert.match(ending(g, 'floor').advice, /That was close/);
});

test('in rooms that look the same, nobody is told to stop and look', () => {
  const e = lose(game('twins', 8), (g) => ({ heading: Math.floor(g.time) % 2 ? 0 : Math.PI, throttle: 0.3 }));
  assert.doesNotMatch(e.advice, /Stop as soon|sure again/);
  assert.match(e.advice, /look the same/);
});

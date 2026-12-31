// The rules: winning, losing, every floor winnable, and a filter whose
// uncertainty means something. Run: node --test "demo/lost-robot/tests/*.test.mjs"
import test from 'node:test';
import assert from 'node:assert/strict';
import { LEVELS } from '../js/levels.js';
import { generateFloor, checkFloor } from '../js/generator.js';
import { Game } from '../js/game.js';
import { Veteran } from '../js/autopilot.js';
import { parseMap } from '../js/world.js';
import * as R from '../js/rules.js';

const STILL = { heading: null, throttle: 0 };
const level = (id) => LEVELS.find((l) => l.id === id);
const play = (g, command) => { while (g.state === 'play') g.tick(command()); return g; };
const veteran = (g, opts) => { const v = new Veteran(g, opts); return play(g, () => v.command()); };

test('every handmade floor has a route the battery covers', () => {
  for (const l of LEVELS) {
    const c = checkFloor({ ...l, battery: Infinity });
    assert.ok(Number.isFinite(c.route), `${l.name} has no route`);
    assert.ok(l.battery * R.RUN > c.route * 1.5, `${l.name}: too little battery`);
  }
});

test('doing nothing drains the battery and loses', () => {
  const g = play(new Game(level('light'), { seed: 1, particles: 60 }), () => STILL);
  assert.equal(g.state, 'lost');
  assert.equal(g.reason, 'battery');
  assert.equal(g.battery, 0);
  assert.ok(Math.abs(g.time - level('light').battery) < 0.2);
  const t = g.time;
  g.tick(STILL);
  assert.equal(g.time, t, 'nothing moves after the end');
});

test('the door needs you there, and certain', () => {
  const place = (filterAt, bodyAt, spread) => {
    const g = new Game(level('light'), { seed: 1, particles: 200 });
    const [ex, ey] = g.world.exit, f = g.me.filter;
    g.me.exit = [ex, ey];
    g.me.body.pose = [ex + bodyAt, ey, 0];
    for (let i = 0; i < f.n; i++) { f.x[i] = ex + filterAt + (i % 2 ? spread : -spread); f.y[i] = ey; }
    return g.me.tryDock();
  };
  assert.ok(place(0, 0, 0.1).inside > 0.99 && place(0, 0, 0.1).there);
  assert.ok(place(0, 0, 0.9).inside < 0.01, 'spread out: the ring does not hold you');
  assert.equal(place(0, 3, 0.1).there, false, 'certain but wrong: it does not open');
});

test('a door is not used before someone is found', () => {
  const g = new Game(level('someone'), { seed: 1, particles: 100 }); // starts in its own exit ring
  for (let i = 0; i < 60; i++) g.tick(STILL);
  assert.equal(g.state, 'play');
  assert.equal(g.dock, 0);
});

test('hitting a wall costs battery', () => {
  const g = new Game(level('light'), { seed: 1, particles: 60 });
  while (!g.bumps && g.time < 10) g.tick({ heading: -Math.PI / 2, throttle: R.WALK });
  assert.equal(g.bumps, 1);
  assert.ok(g.level.battery - g.battery > g.time + R.BUMP_COST - 0.1);
});

test('the explorer finishes the race on its own, and that ends it', () => {
  const g = play(new Game({ ...generateFloor(1, 2), battery: 240 }, { seed: 1, race: true, particles: 60 }), () => STILL);
  assert.equal(g.reason, 'beaten');
});

test('running makes you unsure; standing still brings certainty back', () => {
  for (let seed = 1; seed <= 5; seed++) {
    const g = new Game(level('haste'), { seed, particles: 400 });
    // Stop short of the pillar at 4.7 m: some seeds jam on it, as they should.
    while (g.me.pose[0] < 4 && g.time < 10) g.tick({ heading: 0, throttle: R.RUN });
    const after = g.me.filter.spread;
    assert.ok(after > R.SURE, `seed ${seed}: spread ${after}`);
    for (let i = 0; i < 60; i++) g.tick(STILL);
    assert.ok(g.me.filter.spread < R.SURE, `seed ${seed}: still ${g.me.filter.spread}`);
  }
});

test('the smear is honest: spread and true error are of the same size', () => {
  let err = 0, spread = 0, n = 0;
  for (let seed = 1; seed <= 12; seed++) {
    const g = new Game(level('haste'), { seed, particles: 400 });
    while (g.time < 4) g.tick({ heading: 0, throttle: R.RUN });
    err += g.me.error; spread += g.me.filter.spread; n++;
  }
  const ratio = err / spread;
  assert.ok(ratio > 0.3 && ratio < 2, `mean error ${(err / n).toFixed(2)} m, mean spread ${(spread / n).toFixed(2)} m`);
});

test('three identical rooms stay three possibilities until there is evidence', () => {
  for (let seed = 1; seed <= 5; seed++) {
    const g = new Game(level('twins'), { seed });
    for (let i = 0; i < 80; i++) g.tick(STILL);
    assert.equal(g.me.modes.length, 3, `seed ${seed}`);
    assert.equal(g.feeling, 'lost');
    veteran(g);
    assert.ok(g.me.error < 0.6, 'and it ends up in the right one');
  }
});

test('the lamp fails in Blackout, and nothing is seen or drawn while it is off', () => {
  const g = new Game(level('blackout'), { seed: 1, particles: 100 });
  while (!g.dark) g.tick(STILL);
  const v = g.me.grid.version;
  for (let i = 0; i < 20; i++) g.tick({ heading: 0, throttle: R.WALK });
  assert.equal(g.me.scan, null);
  assert.equal(g.me.grid.version, v);
});

test('light does not leak through walls, even from exact cell edges', () => {
  for (const l of LEVELS) {
    const w = parseMap(l.map);
    const reach = w.width * w.res;
    for (const a of [0, Math.PI / 2, Math.PI, -Math.PI / 2, Math.PI / 4]) {
      assert.ok(w.ray(w.start[0], w.start[1], a, reach * 2) < reach, `${l.name} at ${a}`);
    }
  }
});

test('bad maps are refused', () => {
  assert.throws(() => parseMap(['+---+', '| > |', '+--+']));
  assert.throws(() => parseMap(['+---+', '| X |', '+---+']));
});

test('a robot jammed against a wall stays put, heading included, and its wheels say so', () => {
  const g = new Game(level('twins'), { seed: 1, particles: 60 }), body = g.me.body;
  while (!body.bumped) g.tick({ heading: 0, throttle: R.WALK });
  for (let i = 0; i < 30; i++) g.tick({ heading: 0, throttle: R.WALK }); // finish turning and settle
  const from = [...body.pose];
  let rolled = 0;
  for (let i = 0; i < 100; i++) {
    body.drive({ heading: 0, throttle: R.WALK }, 0, R.DT);
    body.w = 0;
    const [l, r] = body.advance(R.DT);
    rolled += ((l + r) / 2) * R.DT;
  }
  const moved = Math.hypot(body.pose[0] - from[0], body.pose[1] - from[1]);
  assert.ok(Math.abs(rolled - moved) < 0.1, `wheels claim ${rolled.toFixed(2)} m, it moved ${moved.toFixed(2)} m`);
  assert.ok(Math.abs(body.pose[2] - from[2]) < 0.02, `heading slipped ${(body.pose[2] - from[2]).toFixed(3)} rad`);
});

test('leaning on a wall is no evidence: Three doors is not solved, wrongly, from inside a room', () => {
  const wrong = [];
  for (let seed = 1; seed <= 6; seed++) {
    const g = new Game(level('twins'), { seed });
    while (!g.bumps) g.tick({ heading: 0, throttle: R.WALK });
    for (let i = 0; i < 4 / R.DT; i++) g.tick({ heading: 0, throttle: R.WALK });
    if (g.me.modes.length === 1 && g.me.error > 1) wrong.push(seed);
  }
  assert.deepEqual(wrong, [], 'seeds that settled on the wrong room');
});

test('the door is not found in the dark', () => {
  const g = new Game(level('blackout'), { seed: 1, particles: 60 });
  while (!g.dark) g.tick(STILL);
  const [x, y] = g.world.exit;
  g.me.body.pose = [x, y - 0.7, 0];
  g.tick(STILL);
  assert.equal(g.me.exitSeen, false);
  assert.equal(g.me.exit, null);
  while (g.dark) g.tick(STILL);
  g.tick(STILL);
  assert.ok(g.me.exit, 'and it is once the light is back');
});

// What the game says about the filter is held to the filter: hints, lessons
// and the workbench. Run: node --test "demo/lost-robot/tests/*.test.mjs"
import test from 'node:test';
import assert from 'node:assert/strict';
import { LEVELS } from '../js/levels.js';
import { Game } from '../js/game.js';
import { Newcomer } from '../js/autopilot.js';
import { Recorder, running, cm, BEAM } from '../js/record.js';
import { Hints, HINTS, QUIET, reading } from '../js/hints.js';
import { lesson } from '../js/lessons.js';
import { Lab, TRIES, USUAL } from '../js/lab.js';
import { sampleMotion } from '../js/filter.js';
import { makeRng } from '../js/rng.js';
import * as R from '../js/rules.js';

const plain = (s) => s.replaceAll('\u00a0', ' ');
// A whole visit by the newcomer, recorded, with everything that was hinted.
function visit(level, seed, opts = {}) {
  const game = new Game(level, { seed, particles: 300 }), who = new Newcomer(game, { seed, ...opts }), rec = new Recorder(game.me), hints = new Hints(), said = [];
  while (game.state === 'play') {
    game.tick(who.command()); game.drain();
    const f = rec.note(game.time, game.feeling), hint = hints.see(f, game, true);
    if (hint) said.push({ ...hint, text: plain(hint.text), f, before: rec.frames.slice(-40) });
  }
  rec.stop();
  return { level, game, rec, said };
}
const RUNS = LEVELS.flatMap((l) => [1, 2, 3].map((s) => visit(l, s)));

test('watching changes nothing: the same run with and without the recorder', () => {
  const end = (watch) => {
    const g = new Game(LEVELS[1], { seed: 4, particles: 200 }), rec = watch && new Recorder(g.me);
    for (let i = 0; i < 300; i++) { g.tick({ heading: 0, throttle: i % 90 < 45 ? R.RUN : 0 }); rec && rec.note(g.time); }
    return [...g.me.pose, ...g.me.body.pose, g.me.filter.spread, g.me.grid.version];
  };
  assert.deepEqual(end(true), end(false));
});

test('the two causes the game gives for losing track at speed are in the code', () => {
  // Guesses spread more, per second and per metre, the faster the wheels say they turn.
  const spread = (v) => {
    const rng = makeRng(3), x = [];
    for (let i = 0; i < 4000; i++) { let p = [0, 0, 0]; for (let t = 0; t < 8; t++) p = sampleMotion(p, v, v, R.DT, rng, R.GAME_FILTER.motion); x.push(p[0]); }
    const m = x.reduce((a, b) => a + b) / x.length;
    return Math.sqrt(x.reduce((a, b) => a + (b - m) ** 2, 0) / x.length);
  };
  assert.ok(spread(R.RUN) > spread(R.WALK) * 1.8, `${spread(R.RUN)} against ${spread(R.WALK)}`);
  // And the laser fires 180 beams a look at a walk, 30 at a full run.
  const fired = (v) => { const g = new Game(LEVELS[1], { seed: 1, particles: 60 }), r = new Recorder(g.me); let f; while (g.me.pose[0] < 4) { g.tick({ heading: 0, throttle: v }); f = r.note(g.time); } return f.fired; };
  assert.equal(fired(R.WALK), 180);
  assert.equal(fired(R.RUN), 30);
});

test('every hint is heard in play, at most once a visit', () => {
  const heard = new Set(RUNS.flatMap((r) => r.said.map((s) => s.key)));
  const never = HINTS.map((h) => h.key).filter((k) => !heard.has(k));
  assert.ok(never.every((k) => k === 'misfit'), `never heard: ${never}`);
  for (const r of RUNS) assert.equal(new Set(r.said.map((s) => s.key)).size, r.said.length);
});

test('a hint is only given when the filter is in the state it describes', () => {
  for (const { said, game } of RUNS) for (const { key, text, f, before } of said) {
    const at = `${game.level.name}, ${f.time.toFixed(1)} s: ${text}`, past = before.slice(0, -1);
    if (key === 'slip') { assert.ok(running(f) && f.rooms === 1, at); assert.ok(f.spread > Math.min(...past.map((p) => p.spread)) * 1.3, at); }
    if (key === 'few') { assert.ok(running(f) && f.fired <= 30, at); assert.ok(text.includes(`${f.fired} beams`), at); }
    if (key === 'gather') { assert.ok(f.speed < 0.05 && f.fired === 180, at); assert.ok(Math.round(f.spread * 100) <= Number(text.match(/now (\d+) cm/)[1]), at); }
    if (key === 'hold') assert.ok(past.slice(-12).every((p) => !p.drew) && !f.drew && f.spread > 0.11, at);
    if (key === 'settle') assert.ok(f.drew && f.speed < 0.05 && f.spread > 0.11, at);
    if (key === 'misfit') assert.ok(f.fit < 0.45 && f.dropped, at);
    if (key === 'rooms') assert.ok(text.startsWith(String(f.rooms)) && f.rooms > 2, at);
    if (key === 'one') assert.ok(past.at(-1).rooms > 1 && f.rooms === 1, at);
    if (key === 'blind') assert.ok(f.fired === 0 && f.ranges === null && !f.drew, at);
    if (key === 'draw') assert.ok(f.drew, at);
  }
});

test('put down somewhere else, it is told that the view does not fit the map', () => {
  const g = new Game({ ...LEVELS[0], knownPlan: true }, { seed: 1, particles: 300 }), rec = new Recorder(g.me), hints = new Hints(), still = { heading: null, throttle: 0 };
  let said = null;
  for (let i = 0; i < 200 && !said; i++) {
    g.tick(still);
    if (i === 20) g.me.body.pose = [g.start[0] + 0.5, g.start[1] + 0.3, 0.6];
    const f = rec.note(g.time, g.feeling), h = hints.see(f, g, true);
    if (h?.key === 'misfit') { said = h; assert.ok(f.fit < R.GAME_FILTER.searchBelowFit && g.me.error > 0.3); }
  }
  assert.ok(said);
});

test('someone who never runs is not told what running does', () => {
  for (let s = 1; s <= 3; s++) assert.ok(!visit(LEVELS[1], s, { runs: 0, rash: 0 }).said.some((h) => h.key === 'slip' || h.key === 'few'));
});

test('every floor ends with a lesson from that run, and its numbers are the run\'s', () => {
  for (const { level, game, rec } of RUNS) {
    const l = lesson(rec, game), F = rec.frames, say = plain(l.cards.map((c) => c.text).join(' '));
    assert.ok(l && l.cards.length >= 2 && l.cards.length <= 3, level.name);
    assert.ok(l.from <= l.at && l.at <= l.to && l.to < F.length, level.name);
    assert.ok(!/NaN|undefined|Infinity/.test(say), say);
    for (const c of l.cards) assert.ok(c.text.length < 190, `too long to read at once: ${c.text}`);
    const metres = (t) => { const [, v, u] = t.match(/([\d.]+) (cm|m)/); return Number(v) / (u === 'cm' ? 100 : 1); };
    if (l.id === 'run') {
      const [, a, b] = say.match(/spread of (.*? c?m) to (.*? c?m)\./);
      assert.ok(Math.abs(metres(a) - F[l.a].spread) < 0.06 && Math.abs(metres(b) - F[l.at].spread) < 0.06, say);
      assert.ok(F[l.at].spread > F[l.a].spread && running(F[l.at]), say);
      assert.ok(Number(say.match(/about (\d+) beams a look/)[1]) < 180, say);
    }
    if (l.id === 'gather') { const g = F[l.judge].guesses; assert.ok(g.best.fit >= g.worst.fit); assert.ok(F[l.at].spread < F[l.a].spread); }
    if (l.id === 'wet') assert.ok(game.world.isWet(...F[l.at].real), say);
    if (l.id === 'dark') assert.equal(F[l.at].fired, 0);
    if (l.id === 'map') assert.ok(F[l.at].drew);
  }
});

test('floors teach what they are about', () => {
  const own = { light: 'map', haste: 'run', wet: 'wet', twins: 'rooms', blackout: 'dark' };
  for (const { level, game, rec } of RUNS) if (own[level.id]) assert.equal(lesson(rec, game).id, own[level.id], level.name);
});

test('beams are judged against the map as it was before this look', () => {
  const g = new Game(LEVELS[0], { seed: 1, particles: 100 }), rec = new Recorder(g.me);
  g.tick({ heading: null, throttle: 0 });
  assert.ok(rec.note(g.time).guesses.best.beams.every((b) => b === BEAM.none || b === BEAM.fresh), 'the first look meets a blank map');
  for (let i = 0; i < 20; i++) { g.tick({ heading: null, throttle: 0 }); rec.note(g.time); }
  const b = rec.last.guesses.best, n = (k) => b.beams.filter((v) => v === k).length;
  assert.ok(n(BEAM.fits) > 100 && b.fit > 0.8, `${n(BEAM.fits)} fit, ${b.fit}`);
});

test('the workbench: the usual settings work, and each thing to try breaks something', () => {
  const run = (set) => { let off = 0, walls = 0; for (let s = 1; s <= 4; s++) { const l = new Lab(set, s); let e = 0, n = 0; while (l.time < 40) { l.tick(); e += l.me.error; n++; } off += e / n / 4; walls += l.wallsRight() / 4; } return { off, walls }; };
  const usual = run(USUAL);
  assert.ok(usual.off < 0.15 && usual.walls > 0.95, JSON.stringify(usual));
  for (const t of TRIES.slice(1)) { const r = run(t.set); assert.ok(r.off > usual.off * 1.6 && r.walls < usual.walls - 0.05, `${t.name}: ${JSON.stringify(r)} against ${JSON.stringify(usual)}`); }
});

// Awkward players: run, run, stop; and random taps.
const AWKWARD = {
  pace: (g) => ({ command: () => (Math.floor(g.time / 1.5) % 3 === 2 ? { heading: null, throttle: 0 } : { heading: (Math.floor(g.time / 4.5) % 2) * Math.PI, throttle: R.RUN }) }),
  taps: (g, s) => { const r = makeRng(s); let until = -1, go; return { command() { if (g.time > until) { until = g.time + 0.2 + r.random() * 1.6; go = { heading: Math.floor(r.random() * 8) * Math.PI / 4, throttle: [0, R.WALK, R.RUN][Math.floor(r.random() * 3)] }; } return go; } }; },
};
const odd = LEVELS.flatMap((l) => Object.values(AWKWARD).flatMap((mk) => [1, 2, 3].map((s) => {
  const game = new Game({ ...l, battery: 45 }, { seed: s, particles: 100 }), who = mk(game, s), rec = new Recorder(game.me), hints = new Hints(), said = [];
  while (game.state === 'play') { game.tick(who.command()); game.drain(); const f = rec.note(game.time, game.feeling), h = hints.see(f, game, true); if (h) said.push({ ...h, text: plain(h.text), i: rec.frames.length - 1 }); }
  rec.stop();
  return { game, rec, said };
})));

test('stopping is only credited with what this stop mended', () => {
  let n = 0;
  for (const { rec: { frames: F }, said, game } of odd) for (const { key, text, i } of said) if (key === 'gather') {
    n++;
    let k = i; while (k && F[k - 1].speed < 0.3) k--;
    const [, v, u] = text.match(/Spread: ([\d.]+) (c?m)/), at = Math.max(...F.slice(Math.max(0, k - 3), i + 1).map((f) => f.spread));
    assert.ok(v / (u === 'cm' ? 100 : 1) < at + 0.06, `${game.level.name}: ${text} It was ${at.toFixed(2)} m when it began to stop.`);
    assert.ok(F.slice(k, i + 1).some((f) => f.dropped), text);
  }
  assert.ok(n > 3, `${n} heard`);
});

test('several places are only spoken of where the floor began in several', () => {
  for (const { game, rec, said } of odd) {
    const l = lesson(rec, game, ['run', 'dark']), many = rec.frames[0].rooms;
    if (many < 2) { assert.notEqual(l.id, 'rooms', game.level.name); assert.ok(!said.some((h) => h.key === 'rooms'), game.level.name); continue; }
    const text = l.cards.map((c) => c.text).join(' '), end = rec.frames[l.at];
    if (/began/.test(text)) assert.ok(text.includes(`in ${many} places`), text);
    if (end.error > 0.5) assert.ok(!/reached something/.test(text), `left with the wrong place: ${text}`);
  }
});

test('how long you ran is not cut short', () => {
  for (const { game, rec } of odd) {
    const l = lesson(rec, game, ['rooms', 'wet']);
    if (l.id !== 'run') continue;
    const F = rec.frames; let b = l.at; while (b + 1 < F.length && running(F[b + 1])) b++;
    const said = l.cards[0].text.match(/You ran for ([\d.]+) s/);
    if (said) assert.ok(Math.abs(said[1] - (b - l.a + 1) * R.DT) < 0.2, `${said[0]}, but it was ${((b - l.a + 1) * R.DT).toFixed(1)} s`);
  }
});

test('the workbench counts beams per metre from the speed it really had', () => {
  const l = new Lab({ ...USUAL, speed: 2 }, 1), last = [];
  while (l.time < 30) {
    const from = [...l.me.body.pose], f = l.tick(), to = l.me.body.pose;
    last.push([f.fired, Math.hypot(to[0] - from[0], to[1] - from[1])]); if (last.length > 45) last.shift();
    if (l.time < 4) continue;
    const per = Number(l.why().match(/about (\d+) for each metre/)[1]), real = last.reduce((a, q) => a + q[0], 0) / last.reduce((a, q) => a + q[1], 0);
    assert.ok(per > real * 0.7 && per < real * 1.4, `${per} said, ${real.toFixed(0)} real, at ${l.time.toFixed(1)} s`);
  }
});

test('a hint that was cut off may be said again', () => {
  const g = new Game(LEVELS[1], { seed: 1, particles: 200 }), rec = new Recorder(g.me), hints = new Hints(), heard = [];
  while (g.state === 'play' && g.time < 60) { g.tick({ heading: Math.floor(g.time / 3) % 2 * Math.PI, throttle: R.RUN }); const h = hints.see(rec.note(g.time, g.feeling), g); if (h?.key === 'slip') { heard.push(h); hints.forget('slip'); } }
  assert.ok(heard.length > 1 && !hints.seen.slip, `${heard.length}`);
});

test('hints leave quiet between them, and what had to wait is still true when it is said', () => {
  let waited = 0;
  for (const l of LEVELS) for (const s of [1, 2, 3]) {
    const game = new Game(l, { seed: s, particles: 200 }), who = new Newcomer(game, { seed: s }), rec = new Recorder(game.me), hints = new Hints();
    let until = 5;
    while (game.state === 'play') {
      game.tick(who.command()); game.drain();
      const f = rec.note(game.time, game.feeling), free = game.time > until + QUIET, h = hints.see(f, game, free);
      if (!h) continue;
      assert.ok(free, h.text);
      until = game.time + reading(h.text);
      if (h.waited === undefined) continue;
      waited++;
      assert.ok(h.waited <= 12, `${h.text} after ${h.waited.toFixed(1)} s`);
      const then = rec.frames.find((q) => Math.abs(q.time - (game.time - h.waited)) < R.DT / 2);
      if (h.key === 'gather') assert.ok(then.speed < 0.05 && then.fired === R.BEAMS && plain(h.text).endsWith(`then ${plain(cm(then.spread))}.`), h.text);
      if (h.key === 'hold') assert.ok(!then.drew && then.spread > R.GAME_FILTER.mapMaxSpread, h.text);
      if (h.key === 'slip' || h.key === 'few') assert.ok(running(then) && then.spread > R.SURE, h.text);
      if (h.key === 'blind') assert.ok(!then.fired, h.text);
      if (h.key === 'misfit') assert.ok(then.dropped, h.text);
    }
  }
  assert.ok(waited > 5, `${waited} waited`);
});

test('a hint cut off by a warning waits for its turn, in words that are still true', () => {
  const g = new Game(LEVELS[1], { seed: 1, particles: 200 }), rec = new Recorder(g.me), hints = new Hints();
  let cut = null, back = null;
  while (g.state === 'play' && g.time < 40 && !back) {
    g.tick(cut ? { heading: null, throttle: 0 } : { heading: 0, throttle: R.RUN });
    const h = hints.see(rec.note(g.time, g.feeling), g, !cut || g.time > cut + 8);
    if (h?.key === 'slip' && !cut) { cut = g.time; hints.forget('slip'); } else if (h?.key === 'slip') back = h;
  }
  assert.match(back?.text || '', /drifted apart/);
});

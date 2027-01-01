// Plays the game through the same controls as a person, using only what the
// robot believes. Used by the tests, the title screen and the tuning runs.
import { Explorer } from './explorer.js';
import { makeRng } from './rng.js';
import * as R from './rules.js';

export class Autopilot {
  constructor(game, { speed = R.WALK } = {}) {
    this.game = game;
    this.brain = new Explorer(game.me.grid, { speed });
  }

  command() {
    const g = this.game, me = g.me;
    let goal = null;
    if (g.needsPerson) goal = g.person.seen || g.person.belief ? g.person.belief : null;
    else goal = me.exit;
    if (me.exit && !g.needsPerson && Math.hypot(me.pose[0] - me.exit[0], me.pose[1] - me.exit[1]) < 0.3) {
      return { heading: null, throttle: 0 };
    }
    return this.brain.command(me.pose, goal);
  }
}

// Someone who has walked this floor before. They recognise the walls in the
// light, so they steer relative to the body, but the filter still has to be
// sure before the door opens. If they can win, the floor can be won.
export class Veteran {
  constructor(game, { daring = 1 } = {}) {
    this.game = game;
    this.daring = daring; // 0 never runs
    this.goal = null;
    this.look = 0;
    this.looked = -9;
  }

  command() {
    const g = this.game, me = g.me, [x, y, th] = me.body.pose, { spread } = me.filter;
    const stand = { heading: null, throttle: 0 };
    if (g.dark) return stand;
    const target = g.needsPerson ? g.person.at : g.world.exit;
    if (this.goal !== target) { this.goal = target; this.field = g.world.distances(target, 0.35); }
    if (Math.hypot(x - target[0], y - target[1]) < 0.25) return stand;
    if (this.look > 0) { this.look--; if (g.feeling !== 'sure') return stand; this.look = 0; }
    if (g.feeling === 'lost' && me.modes.length === 1 && g.time - this.looked > 4) { this.look = 30; this.looked = g.time; }
    let from = [x, y];
    if (this.field.at(from) === Infinity) from = this._open(from);
    const path = this.field.path(from);
    const at = (d) => path.find((p) => Math.hypot(p[0] - x, p[1] - y) > d) || path[path.length - 1] || target;
    const a = at(0.4), b = at(1.7);
    const heading = Math.atan2(a[1] - y, a[0] - x), ahead = Math.atan2(b[1] - y, b[0] - x);
    const straight = Math.cos(heading - ahead) > 0.93 && path.length * 0.05 > 1.8;
    const run = this.daring && straight && spread < 0.25 * this.daring;
    return { heading: heading - th + me.pose[2], throttle: run ? R.RUN : R.WALK };
  }

  _open(p) {
    for (let r = 0.05; r < 0.8; r += 0.05) for (let a = 0; a < 16; a++) {
      const q = [p[0] + r * Math.cos((a * Math.PI) / 8), p[1] + r * Math.sin((a * Math.PI) / 8)];
      if (this.field.at(q) < Infinity) return q;
    }
    return p;
  }
}

// Someone who has never seen this floor. They know only what the picture
// shows: the remembered map, the robot in it, the word on the gauge, the door
// once it has been lit. They explore, act on what was true half a second or
// more ago, hold one of eight directions, aim loosely, run half the straights
// and sometimes run when they should not. Nothing is tuned to a floor.
export class Newcomer {
  constructor(game, { seed = 1, delay = null, aim = 0.2, runs = 0.5, rash = 0.2, minds = 0.75 } = {}) {
    this.game = game;
    const rng = this.rng = makeRng(seed * 7919 + 11);
    this.delay = delay ?? 0.5 + 0.3 * rng.random(); // s, this person's reaction
    Object.assign(this, { aim, runs, rash, minds });
    this.brain = new Explorer(game.me.grid, { speed: R.WALK });
    this.lag = Math.round(this.delay / R.DT);
    this.queue = []; this.off = 0; this.hold = 0;
    this.dither = 1.5 + 2.5 * rng.random(); this.pause = this.dither; // s: reading the line, finding the keys
    this.mood = { until: 0 }; this.look = 0; this.ignore = 0; this.stuck = 0; this.was = null; this.back = 0; this.copy = null; this.aimless = rng.random();
  }

  // Where they take themselves to be: the robot on the screen, or, when there
  // are several, one of them, and they stay with it.
  _self() {
    const { filter, modes } = this.game.me;
    if (modes.length < 2) { this.copy = null; return filter.pose; }
    const c = this.copy, near = c ? modes.reduce((a, b) => (Math.hypot(a.x - c[0], a.y - c[1]) < Math.hypot(b.x - c[0], b.y - c[1]) ? a : b)) : this.rng.pick(modes);
    return (this.copy = [near.x, near.y, near.th]);
  }

  _want() {
    const g = this.game, me = g.me, { rng } = this, now = g.time, stand = { heading: null, throttle: 0 };
    const pose = this._self(), goal = g.needsPerson ? g.person.belief : me.exit;
    // Every so often they stop to think, lost or not.
    if (now < this.dither) return stand;
    if (now > this.pause + 6 + 8 * this.aimless) { this.pause = now; this.aimless = rng.random(); this.dither = now + 0.5 + rng.random(); }
    // Lost, or in the dark: most stop and look, for as long as patience lasts.
    if (this.look > now) { if (g.dark || g.feeling !== 'sure') return stand; this.look = 0; }
    if ((g.feeling === 'lost' || g.dark) && now > this.ignore) {
      if (rng.random() < this.minds && me.modes.length < 2) { this.look = now + 1.5 + 2 * rng.random(); this.ignore = this.look + 2.5; return stand; }
      this.ignore = now + 3;
    }
    if (goal && !g.needsPerson && Math.hypot(pose[0] - goal[0], pose[1] - goal[1]) < 0.3) return stand;
    // Pushing at something that does not give: try another way for a moment.
    if (this.back > now) return { heading: this.escape, throttle: R.WALK };
    if (!this.was || Math.hypot(pose[0] - this.was[0], pose[1] - this.was[1]) > 0.2) { this.was = [...pose]; this.stuck = now; }
    if (now - this.stuck > 2) { this.escape = this.hold + Math.PI * (0.6 + 0.8 * rng.random()); this.back = now + 0.7; this.stuck = now + 0.7; }
    // People allow for their own movement, though not perfectly.
    const v = me.body.v * this.delay * 0.7, at = [pose[0] + v * Math.cos(pose[2]), pose[1] + v * Math.sin(pose[2]), pose[2]];
    const go = this.brain.command(at, goal);
    if (!go.throttle || go.throttle < 0) return stand; // nothing in sight to go to: look
    // To run or not is decided now and then, not all the time.
    const path = this.brain.path, far = path.find((p) => Math.hypot(p[0] - at[0], p[1] - at[1]) > 1.6);
    const straight = !!far && Math.cos(Math.atan2(far[1] - at[1], far[0] - at[0]) - go.heading) > 0.93;
    if (now > this.mood.until) this.mood = { until: now + 1.5 + 2 * rng.random(), run: rng.random() < this.runs, rash: rng.random() < this.rash };
    const run = this.mood.rash || (this.mood.run && straight && g.feeling !== 'lost');
    return { heading: go.heading, throttle: run ? R.RUN : go.throttle };
  }

  command() {
    const want = this._want();
    this.off = this.off * 0.97 + this.rng.normal() * this.aim * 0.24;
    if (want.heading !== null) {
      const h = want.heading + this.off, step = Math.PI / 4;
      const away = Math.abs(Math.atan2(Math.sin(h - this.hold), Math.cos(h - this.hold)));
      if (away > step * 0.62) this.hold = Math.round(h / step) * step;
      want.heading = this.hold;
    }
    this.queue.push(want);
    return this.queue.length > this.lag ? this.queue.shift() : { heading: null, throttle: 0 };
  }
}

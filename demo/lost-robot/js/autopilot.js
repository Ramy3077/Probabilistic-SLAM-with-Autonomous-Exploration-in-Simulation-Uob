// Plays the game through the same controls as a person, using only what the
// robot believes. Used by the tests, the title screen and the tuning runs.
import { Explorer } from './explorer.js';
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

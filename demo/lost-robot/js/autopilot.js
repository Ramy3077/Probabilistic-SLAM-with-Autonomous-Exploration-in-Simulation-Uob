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

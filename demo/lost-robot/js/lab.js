// The workbench: the same robot and the same filter, walked round one small
// building by a hand that knows the way. You turn four knobs and see what
// breaks. The rules of light and speed are the game's. No DOM.
import { parseMap } from './world.js';
import { Agent } from './game.js';
import { Recorder, cm } from './record.js';
import * as R from './rules.js';

const MAP = [
  '+---+---+---+---+',
  '| >   o       # |',
  '+   +---+---+   +',
  '| o |       |   |',
  '+   +---+---+   +',
  '|   #       o   |',
  '+---+---+---+---+',
];
export const USUAL = { speed: 0.7, slip: 1, guesses: 300, noise: 0.01 };
export const KNOBS = {
  speed: { name: 'Speed', min: 0.3, max: 2.2, step: 0.1, say: (v) => `${v.toFixed(1)} m/s` },
  slip: { name: 'Wheel slip', min: 0, max: 6, step: 0.5, say: (v) => (v === 0 ? 'none' : v === 1 ? 'usual' : `${v} times usual`) },
  guesses: { name: 'Guesses', min: 5, max: 600, step: 5, say: (v) => String(v) },
  noise: { name: 'Laser noise', min: 0.01, max: 0.5, step: 0.01, say: (v) => cm(v) },
};
export const TRIES = [
  { name: 'Usual', set: USUAL },
  { name: 'Too fast', set: { ...USUAL, speed: 2 } },
  { name: 'Slippery', set: { ...USUAL, slip: 6 } },
  { name: 'Few guesses', set: { ...USUAL, guesses: 5 } },
  { name: 'Noisy laser', set: { ...USUAL, noise: 0.4 } },
];

export class Lab {
  constructor(knobs = USUAL, seed = 1) { this.knobs = { ...knobs }; this.seed = seed; this.restart(); }

  restart() {
    const world = this.world = parseMap(MAP), at = (r, c) => [(4 + (c + 0.5) * 32) * 0.05, (4 + (r + 0.5) * 32) * 0.05];
    this.me = new Agent(world, world.start, this.seed * 31 + 7, { particles: this.knobs.guesses });
    this.rec = new Recorder(this.me, { keep: false });
    this.way = [at(0, 3), at(2, 3), at(2, 0), at(0, 0)]; this.leg = 0;
    this.time = 0; this.laps = 0; this.past = [];
    this.turn(this.knobs);
  }

  // A different number of guesses needs a fresh start; the rest acts at once.
  turn(knobs) {
    const fresh = knobs.guesses !== this.me.filter.n;
    this.knobs = { ...knobs };
    if (fresh) return this.restart();
    this.me.body.slip = knobs.slip; this.me.body.noise = knobs.noise;
  }

  tick() {
    const { me, way } = this, [x, y, th] = me.body.pose, to = way[this.leg];
    if (Math.hypot(to[0] - x, to[1] - y) < 0.35) { this.leg = (this.leg + 1) % 4; if (!this.leg) this.laps++; }
    // The hand on the robot sees the real one, so it never misses a corner.
    const heading = Math.atan2(to[1] - y, to[0] - x) - th + me.pose[2], left = Math.hypot(to[0] - x, to[1] - y);
    me.tick({ heading, throttle: Math.min(this.knobs.speed, 0.35 + left * 1.3) });
    this.time += R.DT;
    const fr = this.rec.note(this.time);
    this.past.push([fr.spread, fr.error, fr.fired, Math.hypot(me.body.pose[0] - x, me.body.pose[1] - y)]); if (this.past.length > 45) this.past.shift();
    return fr;
  }

  // How it has been doing for the last three seconds.
  verdict() {
    const mean = (k) => this.past.reduce((a, p) => a + p[k], 0) / Math.max(1, this.past.length), spread = mean(0), error = mean(1);
    const sure = spread < R.SURE, right = error < 0.25;
    return { spread, error, key: sure ? (right ? 'good' : 'fooled') : error < spread * 2 ? 'unsure' : 'astray',
      text: sure ? (right ? 'Sure, and right.' : 'Sure, and wrong. It cannot tell.') : error < spread * 2 ? 'Unsure, and it knows it.' : 'Unsure, and further off than it thinks.' };
  }

  // What the knobs do in this code. Always true, whatever the run looks like.
  why() {
    const k = this.knobs, sum = (i) => this.past.reduce((a, p) => a + p[i], 0);
    // Over the last three seconds, corners and all: it is not always as fast as the knob says.
    const fired = Math.round(sum(2) / Math.max(1, this.past.length)), per = Math.round(sum(2) / Math.max(0.1, sum(3)) / 10) * 10;
    const off = [
      [Math.max(0, (k.speed - USUAL.speed) / 1.5), `The faster it goes, the wider each guess may slip, and the shorter the light: lately ${fired} beams a look, about ${per} for each metre.`],
      [Math.abs(k.slip - 1) / 5, k.slip < 1 ? 'The wheels are almost exactly right now. It still allows for slip, because it cannot know.' : `The wheels slip ${k.slip} times as much, and it still expects the usual. The right place may be outside all its guesses.`],
      [k.guesses < 300 ? (300 - k.guesses) / 300 : 0, `With ${k.guesses} guesses there are fewer places it can think of. If none is right, none can be copied.`],
      [(k.noise - 0.01) / 0.49, `Each beam is wrong by about ${cm(k.noise)}. It expects walls to match to about ${cm(R.GAME_FILTER.sigmaHit)}, so good guesses look bad too.`],
    ].sort((a, b) => b[0] - a[0]);
    return off[0][0] > 0.08 ? off[0][1] : 'Nothing is out of the ordinary. Turn one knob at a time.';
  }

  // Share of the walls it drew that are within 10 cm of a real one.
  wallsRight() {
    const L = this.me.grid.logOdds, w = this.world; let marked = 0, right = 0;
    for (let c = 0; c < L.length; c++) {
      if (L[c] <= 0.5) continue;
      marked++;
      const i = (c / w.width) | 0, j = c % w.width; let hit = false;
      for (let a = -2; a <= 2 && !hit; a++) for (let b = -2; b <= 2; b++) if (a * a + b * b <= 4 && w.solid(i + a, j + b)) { hit = true; break; }
      if (hit) right++;
    }
    return marked ? right / marked : 1;
  }
}

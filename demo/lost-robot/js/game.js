// The rules, with no DOM: node tests and the browser run the same game.
import { makeRng } from './rng.js';
import { parseMap, Body } from './world.js';
import { OccupancyGrid } from './occupancy.js';
import { ParticleFilter, wrap } from './filter.js';
import { Explorer } from './explorer.js';
import * as R from './rules.js';

// A robot: a body in the true world plus everything it believes.
export class Agent {
  constructor(world, start, seed, { particles = 500, plan = false } = {}) {
    this.world = world;
    this.body = new Body(world, start, seed);
    this.grid = new OccupancyGrid({ res: world.res, width: world.width, height: world.height });
    if (plan) for (let c = 0; c < world.occ.length; c++) this.grid.logOdds[c] = world.occ[c] ? 3 : -3;
    this.filter = new ParticleFilter(this.grid, start, particles, makeRng(seed ^ 0x5bd1e995),
      { ...R.GAME_FILTER, ...(plan && { mapMaxSpread: -1 }) }); // a plan you were given does not change
    this.scan = this.body.scan(R.BEAMS, 1, R.LASER.rest);
    this.lamp = 1;      // 0 dark .. 1 wide open
    this.range = R.LASER.rest;
    this.modes = [];
    this.exit = null;   // where this robot believes the exit is
    this.trail = [];
    this.ticks = 0;
    this.error = 0;
    this.worstError = 0;
    this.dock = 0;
    this.still = 0;
    this.plan = plan;
    this.wheels = 0;
  }

  get pose() { return this.filter.pose; }

  // A point measured by the robot's own sensors, placed in its belief.
  believe(x, y, pose = this.filter.pose) {
    const [tx, ty, tth] = this.body.pose;
    const d = Math.hypot(x - tx, y - ty), a = Math.atan2(y - ty, x - tx) - tth + pose[2];
    return [pose[0] + d * Math.cos(a), pose[1] + d * Math.sin(a)];
  }

  tick(cmd, dark = false) {
    const { body, filter } = this;
    body.drive(cmd, filter.pose[2], R.DT);
    const [vl, vr] = body.advance(R.DT);
    this.wheels = (vl + vr) / 2;
    // Wheels and laser share the power: the faster you go, the less you see.
    const s = Math.abs(body.v);
    const want = s <= R.WALK
      ? R.LASER.rest + (R.LASER.walk - R.LASER.rest) * (s / R.WALK)
      : R.LASER.walk + (R.LASER.run - R.LASER.walk) * Math.min(1, (s - R.WALK) / (R.RUN - R.WALK));
    this.range += (want - this.range) * 0.14;
    this.lamp += ((dark ? 0 : 1) - this.lamp) * (dark ? 0.5 : 0.25);
    const every = this.range < 1.9 ? 6 : this.range < 2.7 ? 3 : 1;
    this.scan = dark ? null : body.scan(R.BEAMS, every, this.range);
    // Unsure, it draws nothing. Stand still long enough and it settles for its
    // best guess and draws from there, right or wrong.
    this.still = s < 0.05 && !dark ? this.still + R.DT : 0;
    if (!this.plan) filter.cfg.mapMaxSpread = this.still > R.COMMIT_AFTER ? R.COMMIT_SPREAD : R.GAME_FILTER.mapMaxSpread;
    filter.step(vl, vr, R.DT, this.scan);
    if (this.ticks % 2 === 0) this.modes = filter.modes();
    const p = filter.pose, t = body.pose;
    this.error = Math.hypot(p[0] - t[0], p[1] - t[1]);
    this.worstError = Math.max(this.worstError, this.error);
    if (this.ticks++ % 3 === 0) this.trail.push([p[0], p[1], t[0], t[1], filter.spread]);
    const e = this.world.exit;
    if (!dark && this.world.sees(t[0], t[1], e[0], e[1], 7)) { this.exit = this.believe(e[0], e[1]); this.exitSeen = true; } else this.exitSeen = false;
  }

  // The door opens when the robot is there and nearly all of its particles agree.
  tryDock() {
    const { filter, exit, body, world } = this;
    if (!exit) return { inside: 0, near: false, there: false };
    let inside = 0;
    for (let i = 0; i < filter.n; i++) {
      if (Math.hypot(filter.x[i] - exit[0], filter.y[i] - exit[1]) < R.RING) inside += filter.w[i];
    }
    const there = Math.hypot(body.pose[0] - world.exit[0], body.pose[1] - world.exit[1]) < R.RING;
    return { inside, there, near: Math.hypot(filter.pose[0] - exit[0], filter.pose[1] - exit[1]) < 1.6 };
  }
}

export class Game {
  constructor(level, { seed = 1, race = false, particles = 500, losses = 0 } = {}) {
    this.level = level;
    this.race = race;
    const world = this.world = parseMap(level.map);
    const pick = makeRng(seed);
    let start = world.start;
    const starts = [start, ...world.maybes.map(([x, y]) => [x, y, start[2]])];
    if (starts.length > 1) start = starts[pick.int(starts.length)]; // a different room each time
    this.start = start;
    this.me = new Agent(world, start, seed * 31 + 7, { particles: starts.length > 1 ? particles * 2 : particles, plan: level.knownPlan });
    if (starts.length > 1) this.me.filter.scatter(starts, 0.05, 0.03);
    if (level.knownPlan) this.me.exit = [...world.exit];
    if (!level.knownPlan && Math.hypot(world.exit[0] - start[0], world.exit[1] - start[1]) < 0.1) this.me.exit = [...world.exit];
    this.returning = !!this.me.exit && !level.knownPlan;
    this.rival = null;
    if (race) {
      this.rival = new Agent(world, start, seed * 17 + 3, { particles: 200 });
      this.rival.brain = new Explorer(this.rival.grid, { speed: 0.5 }); // the project's v_max
    }
    // A floor that has beaten you gives you a fuller battery next time.
    this.extra = race ? 0 : Math.min(R.HELP_MOST, losses * R.HELP);
    this.capacity = this.battery = Math.round(level.battery * (1 + this.extra));
    this.time = 0;
    this.state = 'play';
    this.reason = '';
    this.person = world.person ? { at: [...world.person], belief: null, found: false, seen: false } : null;
    this.wet = world.wet.map((p) => ({ at: p, belief: null }));
    this.dark = false;
    this.flicker = false;
    this.events = [];
    this.bumps = 0;
    this.lostTime = 0;
    this.stillTime = 0;
    this.runTime = 0;
    this.lastTouch = -9;
    this.wrongDoor = 0;
    this.feeling = starts.length > 1 ? 'lost' : 'sure';
    this.knock = null;
    this.dock = 0;
    this.inside = 0;
  }

  get needsPerson() { return !!this.person && !this.person.found; }

  // cmd: {heading: radians on the player's map or null, throttle: m/s}
  tick(cmd) {
    if (this.state !== 'play') return;
    const { me, world, level } = this;
    this.time += R.DT;
    if (level.blackout) {
      const { every, off } = level.blackout, t = this.time % every;
      const dark = t > every - off;
      this.flicker = !dark && t > every - off - 1.4;
      if (dark !== this.dark) this.emit(dark ? 'lampOff' : 'lampOn');
      this.dark = dark;
    }
    me.tick(cmd, this.dark);

    const speed = Math.abs(me.body.v);
    if (speed < 0.05) this.stillTime += R.DT; else if (speed > R.WALK * 1.15) this.runTime += R.DT;

    this.battery -= R.DT; // the battery is a clock; running is paid for in certainty
    if (me.body.bumped) {
      // Scraping along a wall is one knock, not many.
      if (this.time - this.lastTouch > 0.8) { this.bumps++; this.battery -= R.BUMP_COST; this.emit('bump'); }
      this.lastTouch = this.time;
    }
    this._feel();
    this._findThings();
    this._exit();
    if (this.rival && this.state === 'play') this._rival();
    if (this.state === 'play' && this.battery <= 0) { this.battery = 0; this._end('lost', 'battery'); }
  }

  emit(type, data) { this.events.push({ type, ...data }); }
  drain() { const e = this.events; this.events = []; return e; }

  _feel() {
    const { spread, fit } = this.me.filter;
    const split = this.me.modes.length > 1;
    const was = this.feeling;
    const adrift = fit < R.GAME_FILTER.searchBelowFit; // what it sees is not what it remembers
    let now = spread > R.LOST || split || adrift ? 'lost' : spread > R.SURE ? 'unsure' : 'sure';
    // A little stickiness so the word does not flicker at the edges.
    if (was === 'sure' && now === 'unsure' && spread < R.SURE * 1.15) now = 'sure';
    if (was === 'lost' && now === 'unsure' && spread > R.LOST * 0.8) now = 'lost';
    if (now === 'lost') this.lostTime += R.DT;
    if (now !== was) { this.feeling = now; this.emit('feel', { from: was, to: now }); }
  }

  _findThings() {
    const { me, world, person } = this;
    const [x, y, th] = me.body.pose;
    for (const w of this.wet) {
      if ((!w.belief || this.feeling === 'sure') && !this.dark && world.sees(x, y, w.at[0], w.at[1], me.range)) w.belief = me.believe(w.at[0], w.at[1]);
    }
    if (!person) return;
    if (person.found) {
      // They follow the path you really took.
      const path = me.trail, at = path[Math.max(person.from, path.length - 5)];
      if (at) {
        person.at[0] += (at[2] - person.at[0]) * 0.12;
        person.at[1] += (at[3] - person.at[1]) * 0.12;
      }
      person.belief = me.believe(person.at[0], person.at[1]);
      return;
    }
    const d = Math.hypot(person.at[0] - x, person.at[1] - y);
    person.seen = world.sees(x, y, person.at[0], person.at[1], this.dark ? 1 : me.range + 0.4);
    if (person.seen) person.belief = me.believe(person.at[0], person.at[1]);
    if (person.seen && d < 0.75) {
      person.found = true; person.from = me.trail.length;
      this.emit('found');
      return;
    }
    if (d < 9 && Math.floor(this.time / 2.6) !== Math.floor((this.time - R.DT) / 2.6)) {
      // A sound has a direction relative to the robot, not to the map.
      const rel = wrap(Math.atan2(person.at[1] - y, person.at[0] - x) - th);
      this.knock = { t: this.time, rel, loud: Math.max(0.15, 1 - d / 9) };
      this.emit('knock', this.knock);
    }
  }

  _exit() {
    const { me } = this;
    if (me.exitSeen && !this.exitKnown) { this.exitKnown = true; this.emit('exitSeen'); }
    const { inside, there, near } = me.tryDock();
    this.inside = near ? inside : 0;
    this.nearDoor = near;
    if (this.needsPerson) { this.dock = 0; return; }
    if (inside >= R.RING_SHARE && there) {
      this.dock += R.DT / R.RING_HOLD;
      if (this.dock >= 1) this._end('won', 'exit');
    } else {
      this.dock = Math.max(0, this.dock - R.DT * 2);
      // Certain, standing in the ring you believe in, and it is not here.
      if (inside >= R.RING_SHARE && !there && !me.exitSeen && !this.dark) {
        this.wrongDoor += R.DT;
        if (this.wrongDoor > 0.7 && !this.toldWrong) { this.toldWrong = true; this.wasWrong = true; this.emit('wrongDoor'); }
      } else { this.wrongDoor = 0; this.toldWrong = false; }
    }
  }

  _rival() {
    const r = this.rival;
    r.tick(r.brain.command(r.pose, r.exit));
    const { inside, there } = r.tryDock();
    r.dock = inside >= R.RING_SHARE && there ? r.dock + R.DT / R.RING_HOLD : 0;
    if (r.dock >= 1) { this.emit('rivalOut'); this._end('lost', 'beaten'); }
  }

  _end(state, reason) {
    this.state = state;
    this.reason = reason;
    this.emit(state === 'won' ? 'won' : 'lost', { reason });
  }

  // Facts for the reveal.
  summary() {
    const { me, world } = this, L = me.grid.logOdds, W = world.width;
    let marked = 0, right = 0, known = 0, free = 0;
    for (let c = 0; c < L.length; c++) {
      if (!world.occ[c]) free++;
      if (L[c] < 0 && !world.occ[c]) known++;
      if (L[c] <= 0.5) continue;
      marked++;
      const i = (c / W) | 0, j = c % W;
      let hit = false;
      for (let a = -2; a <= 2 && !hit; a++) for (let b = -2; b <= 2; b++) {
        if (a * a + b * b <= 4 && world.solid(i + a, j + b)) { hit = true; break; }
      }
      if (hit) right++;
    }
    // How far the end still was, by the way a robot could have driven.
    const left = (to) => { const t = me.body.pose, d = world.distances(to, 0.2).at(t); return Number.isFinite(d) ? d : Math.hypot(to[0] - t[0], to[1] - t[1]); };
    return {
      toDoor: left(world.exit), toPerson: this.person ? left(this.person.at) : 0,
      stillTime: this.stillTime, runTime: this.runTime, wrongDoor: !!this.wasWrong,
      // Used, not left: a fuller battery after a loss does not help.
      used: this.capacity - this.battery, swift: this.state === 'won' && !this.rival && this.runTime > 1 && this.capacity - this.battery <= this.level.swift,
      time: this.time, battery: this.battery, bumps: this.bumps, lostTime: this.lostTime,
      endError: me.error, worstError: me.worstError,
      wallsRight: marked ? right / marked : 1,
    };
  }
}

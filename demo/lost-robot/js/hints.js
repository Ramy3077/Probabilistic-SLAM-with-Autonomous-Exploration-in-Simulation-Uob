// Why it is happening, said when it happens. Each hint waits for a state of
// the filter that makes it true; tests/teach.test.mjs holds them to it. No DOM.
import * as R from './rules.js';
import { cm, running } from './record.js';

// key, when (f: this frame, h: what led up to it), what is said
export const HINTS = [
  { key: 'slip', when: (f, h) => running(f) && f.rooms === 1 && f.fired && h.fast > 0.5 && f.spread > R.SURE && f.spread > h.calm * 1.5 && f.spread > h.from,
    text: () => 'The faster the wheels turn, the more they may slip. So your guesses drift apart.' },
  { key: 'few', after: 'slip', when: (f) => running(f) && f.rooms === 1 && f.fired && f.fired <= R.BEAMS / 6 && f.spread > R.SURE,
    text: (f) => `Running, it fires ${f.fired} beams a look, not ${R.BEAMS}. Less to pull the guesses back together.` },
  { key: 'settle', when: (f, h) => f.drew && f.still > R.COMMIT_AFTER && f.spread > R.GAME_FILTER.mapMaxSpread,
    text: () => 'You stopped for a while, so it draws from the average of its guesses. Right or wrong.' },
  { key: 'gather', when: (f, h) => f.speed < 0.05 && f.fired === R.BEAMS && h.peak > R.SURE * 1.5 && f.spread < h.peak * 0.5 && f.rooms === 1 && h.dropped,
    text: (f, h) => `Stopped, all ${f.fired} beams fire. Guesses that do not fit the walls are dropped. Spread: ${cm(h.peak)}, now ${cm(f.spread)}.` },
  { key: 'hold', when: (f, h, g) => !g.me.plan && f.fired && !f.drew && h.undrawn > 1 && f.spread > R.GAME_FILTER.mapMaxSpread && f.speed > 0.3 && f.rooms === 1,
    text: () => 'The guesses are too far apart to draw with. Your map has stopped growing.' },
  { key: 'misfit', when: (f, h) => f.fired && h.misfit > 0.4 && f.dropped && f.rooms === 1,
    text: () => 'What the light shows does not fit the map. So it scatters its guesses, to search.' },
  { key: 'wet', when: (f, h, g) => f.speed > 0.3 && g.wet.some((w) => w.belief && Math.hypot(w.belief[0] - f.pose[0], w.belief[1] - f.pose[1]) < 0.7),
    text: () => 'On wet floor the wheels count ground you did not cover. Only the walls can correct that.' },
  { key: 'rooms', when: (f, h, g) => g.me.plan && f.rooms > 2 && f.time > 3.5,
    text: (f) => `${f.rooms} places fit what you see about equally well. It keeps guesses in all of them.` },
  { key: 'one', when: (f, h, g) => g.me.plan && h.rooms > 1 && f.rooms === 1 && f.fired > 0,
    text: () => 'The guesses in the other places stopped fitting what you see. They are gone.' },
  { key: 'blind', when: (f, h) => !f.fired && h.dark > 0.6 && f.speed > 0.3 && f.spread > h.calm,
    text: () => 'No light, no beams. Each turn of the wheels can only spread the guesses.' },
  { key: 'draw', when: (f, h) => f.drew && f.time > 6 && h.drawn > 1.5 && f.speed > 0.3,
    text: () => 'While it is sure, it draws: wall where a beam ends, clear floor along the way.' },
];

export class Hints {
  constructor(seen = {}) {
    this.seen = seen; // how often each has been said, ever
    this.said = new Set();
    this.h = { fast: 0, undrawn: 0, drawn: 0, dark: 0, misfit: 0, calm: 1, from: 0, speed: 0, peak: 0, rooms: 1, dropped: false };
  }

  // It was cut off before it could be read, so it may be said again.
  forget(key) { this.said.delete(key); this.seen[key] = Math.max(0, (this.seen[key] || 0) - 1); }

  // One frame, one tick. Returns a hint or null. `free`: nothing else is being said.
  see(f, game, free = true) {
    const { h } = this, dt = R.DT;
    h.fast = running(f) ? h.fast + dt : 0;
    if (!running(f)) h.from = f.spread;
    if (f.speed < 0.3 && h.speed >= 0.3) { h.peak = f.spread; h.dropped = false; } // a stop gets credit only for what it mends
    h.speed = f.speed;
    h.undrawn = f.drew ? 0 : h.undrawn + dt;
    h.drawn = f.drew ? h.drawn + dt : 0;
    h.dark = f.fired ? 0 : h.dark + dt;
    h.misfit = f.fit < R.GAME_FILTER.searchBelowFit ? h.misfit + dt : 0;
    if (!running(f) && f.fired) h.calm = Math.min(h.calm + 0.002, f.spread); // the spread before the run
    if (f.spread > h.peak) { h.peak = f.spread; h.dropped = false; }
    if (f.rooms > 1) h.peak = 0; // apart because of the rooms, not because of the wheels
    if (f.dropped) h.dropped = true;
    let found = null;
    if (free) for (const q of HINTS) {
      if (this.said.has(q.key) || (this.seen[q.key] || 0) >= 2 || (q.after && !this.said.has(q.after))) continue;
      if (q.when(f, h, game)) { found = { key: q.key, text: q.text(f, h) }; break; }
    }
    if (found) { this.said.add(found.key); this.seen[found.key] = (this.seen[found.key] || 0) + 1; }
    if (f.feeling === 'sure' && f.spread < R.SURE * 0.7) h.peak = f.spread; // mended: start afresh
    h.rooms = f.rooms;
    return found;
  }
}

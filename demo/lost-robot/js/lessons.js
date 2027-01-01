// After a floor: one moment of the player's own run, chosen and explained from
// what the recorder kept. Every number in the words is read from the frames
// that are replayed beside them. No DOM, so tests can check that.
import * as R from './rules.js';
import { cm, running } from './record.js';

const secs = (v) => `${v.toFixed(1)} s`;
const LEAD = 12, TAIL = 10; // ticks shown before and after the moment

// Longest or largest stretch that `ok` holds, scored by `worth(a, b)`.
function stretch(F, ok, worth, min = 8) {
  let best = null;
  for (let a = 0; a < F.length; a++) {
    if (!ok(F[a], a)) continue;
    let b = a;
    while (b + 1 < F.length && ok(F[b + 1], b + 1)) b++;
    const score = b - a + 1 >= min ? worth(a, b) : 0;
    if (score > 0 && (!best || score > best.score)) best = { a, b, score };
    a = b;
  }
  return best;
}
const peak = (F, a, b) => { let k = a; for (let i = a; i <= b; i++) if (F[i].spread > F[k].spread) k = i; return k; };
const mean = (F, a, b, g) => { let s = 0; for (let i = a; i <= b; i++) s += g(F[i]); return s / (b - a + 1); };

// Each finds its moment, or null. Frames a..b are replayed; `at` is the frame to hold on.
const FIND = {
  // Running: guesses spread, beams few.
  run(F) {
    const s = stretch(F, (f) => running(f) && f.fired > 0 && f.rooms === 1, (a, b) => F[peak(F, a, b)].spread - F[a].spread - 0.02);
    if (!s) return null;
    const k = peak(F, s.a, s.b), from = F[s.a], to = F[k], few = Math.round(mean(F, s.a, s.b, (f) => f.fired));
    let all = 0, far = 0; for (let i = s.a; i <= s.b; i++) { all += F[i].fired; far += F[i].speed * R.DT; }
    const per = round(all / far), usual = round(R.BEAMS / R.DT / R.WALK);
    return {
      a: s.a, b: k, at: k, score: 2 + s.score * 4, title: 'Why speed confuses it',
      cards: [
        { show: ['guesses'], text: `You ran. Each arrowhead is a guess of where you were. In ${secs(to.time - from.time + R.DT)} they went from a spread of ${cm(from.spread)} to ${cm(to.spread)}.` },
        { show: ['guesses'], text: 'It counts wheel turns, but wheels slip. So each guess moves a little differently, and the faster you go, the bigger that difference.' },
        { show: ['guesses', 'beams'], text: `The laser should correct that. But running dims it: about ${few} beams a look, not ${R.BEAMS}. With the speed, that left about ${per} beams for each metre. Walking gives about ${usual}.` },
      ],
    };
  },
  // Standing still: guesses that do not fit are dropped.
  gather(F) {
    const s = stretch(F, (f) => f.speed < 0.05 && f.fired > 0 && f.rooms === 1, (a, b) => F[a].spread - Math.min(...F.slice(a, b + 1).map((f) => f.spread)) - 0.03);
    if (!s) return null;
    let k = s.a; for (let i = s.a; i <= s.b; i++) if (F[i].spread < F[k].spread) k = i;
    if (!F.slice(s.a, k + 1).some((f) => f.dropped)) return null;
    let judge = s.a; for (let i = s.a; i <= k; i++) { const g = F[i].guesses, d = (q) => (q.best && q.worst ? q.best.fit - q.worst.fit : 0); if (d(g) > d(F[judge].guesses)) judge = i; }
    const g = F[judge].guesses, fits = g.best && g.worst && g.best.fit - g.worst.fit > 0.1;
    return {
      a: s.a, b: k, at: k, judge, score: 1.6 + s.score * 4, title: 'How it finds itself again',
      cards: [
        { show: ['guesses', 'beams'], text: `You stopped. All ${F[k].fired} beams fired, ${Math.round(1 / R.DT)} times a second.` },
        ...(fits ? [{ show: ['guesses', 'pair'], hold: judge, text: `It asks of every guess: if I were here, would the beams end on walls I remember? The best guess scored ${pc(g.best.fit)}. This poor one scored ${pc(g.worst.fit)}.` }] : []),
        { show: ['guesses'], text: `Poor guesses are dropped and good ones copied. In ${secs(F[k].time - F[s.a].time)} the spread went from ${cm(F[s.a].spread)} to ${cm(F[k].spread)}.` },
      ],
    };
  },
  // Drawing the map.
  map(F) {
    const s = stretch(F, (f) => f.drew, (a, b) => Math.min(60, b - a) / 60 * (1 + Math.min(1, mean(F, a, b, (f) => f.speed))), 20);
    if (!s) return null;
    const a = s.a, b = Math.min(s.b, s.a + 62), k = b, share = F.filter((f) => f.drew).length / F.length;
    return {
      a, b, at: k, score: 0.6, title: 'How it draws its map',
      cards: [
        { show: ['beams', 'map'], text: `It starts with a blank sheet. Each look sends ${F[k].fired} beams out, and ${F[k].hits} of these came back from a wall.` },
        { show: ['beams', 'map'], text: 'Where a beam ends, it marks wall. Along the way there, it marks clear floor. Many looks on top of each other make the map.' },
        { show: ['guesses', 'map'], text: `It draws from the average of its guesses, so it draws while they agree to about ${cm(R.GAME_FILTER.mapMaxSpread)}, or once you have stood still a while. On this floor that was ${Math.round(share * 100)}% of the time.` },
      ],
    };
  },
  // Wet floor: the wheels claim ground that was not covered.
  wet(F, game) {
    const on = (f) => game.world.isWet(f.real[0], f.real[1]) && f.speed > 0.2;
    const s = stretch(F, on, (a, b) => b - a, 10);
    if (!s) return null;
    let rolled = 0, went = 0;
    for (let i = s.a + 1; i <= s.b; i++) { rolled += F[i].wheels * R.DT; went += Math.hypot(F[i].real[0] - F[i - 1].real[0], F[i].real[1] - F[i - 1].real[1]); }
    if (rolled < went * 1.15) return null;
    const k = s.b;
    return {
      a: s.a, b: s.b, at: k, score: 2.4, title: 'What wet floor does',
      cards: [
        { show: ['guesses', 'real'], text: `On the wet floor your wheels counted ${cm(rolled)}. You really moved ${cm(went)}.` },
        { show: ['guesses', 'real'], text: 'It does not know the floor is wet. It expects some slip, so a few guesses lag behind. Those are the ones that can still be right.' },
        { show: ['guesses', 'beams', 'real'], text: `Only the laser can tell which. At the end of this stretch it was ${cm(F[k].error)} from where you really were.` },
      ],
    };
  },
  // Several places at once.
  rooms(F) {
    if (F[0].rooms < 2) return null; // it knew where it began: the rest would not be true
    let k = -1; for (let i = 1; i < F.length; i++) if (F[i - 1].rooms > 1 && F[i].rooms === 1) { k = i; }
    if (k < 0) {
      if (F.length < 30 || F[F.length - 1].rooms < 2) return null;
      const b = F.length - 1;
      return { a: Math.max(0, b - 60), b, at: b, score: 3, title: 'More than one place at once', cards: [
        { show: ['guesses'], text: `When the battery died, the guesses still stood in ${F[b].rooms} places.` },
        { show: ['guesses', 'beams'], text: 'Rooms that look the same from inside score the same. Looking longer cannot choose between them. Going where they differ can.' }] };
    }
    // Left with the right place after driving, the light decided it. Otherwise it may have been luck.
    const settled = F[k].fired && F[k].error < 0.5 && Math.hypot(F[k].real[0] - F[0].real[0], F[k].real[1] - F[0].real[1]) > 1;
    return {
      a: Math.max(0, k - 50), b: Math.min(F.length - 1, k + 6), at: k, score: 3, title: 'More than one place at once',
      cards: [
        { show: ['guesses'], hold: 0, text: `You began with guesses in ${F[0].rooms} places. From inside, those places look the same, so no beam could choose between them.` },
        { show: ['guesses', 'beams'], text: settled ? `After ${secs(F[k].time)} the light reached something that fits only one of them. The guesses in the others scored badly and were dropped.`
          : `After ${secs(F[k].time)} only one place was left. Guesses are dropped and copied partly by chance. So while places look alike, one of them can win by luck.` },
        { show: ['guesses', 'real'], text: F[k].error < 0.5 ? 'What was left was right. You were there.' : `What was left was wrong, by ${cm(F[k].error)}. It can be sure and mistaken.` },
      ],
    };
  },
  // In the dark: wheels only.
  dark(F) {
    const s = stretch(F, (f) => !f.fired, (a, b) => (b - a) / 60 + (F[b].spread - F[a].spread) * 6, 20);
    if (!s) return null;
    const moved = F[s.b].spread > F[s.a].spread + 0.02;
    return {
      a: s.a, b: Math.min(F.length - 1, s.b + 20), at: s.b, score: 2.2, title: 'With no light at all',
      cards: [
        { show: ['guesses'], text: `For ${secs(F[s.b].time - F[s.a].time + R.DT)} no beam fired. The wheels were all it had.` },
        { show: ['guesses'], text: moved ? `You kept moving, so the guesses spread from ${cm(F[s.a].spread)} to ${cm(F[s.b].spread)}. Without beams nothing can drop the bad ones.` : 'You hardly moved, and a wheel that does not turn cannot slip much. So the guesses stayed close together. That was the safe choice.' },
      ],
    };
  },
  // Sure, and mistaken.
  wrong(F) {
    const s = stretch(F, (f) => f.spread < R.SURE && f.rooms === 1 && f.error > 0.35, (a, b) => b - a, 20);
    if (!s) return null;
    let k = s.a; for (let i = s.a; i <= s.b; i++) if (F[i].error > F[k].error) k = i;
    return {
      a: Math.max(s.a, k - 50), b: k, at: k, score: 1.8, title: 'Sure but mistaken',
      cards: [
        { show: ['guesses', 'real'], text: `Here the guesses agreed to ${cm(F[k].spread)}, and you were really ${cm(F[k].error)} away.` },
        { show: ['guesses', 'beams', 'map', 'real'], text: 'It checks itself against its own map. If the map was drawn a little crooked, a crooked guess fits it well. It has no way to notice that by itself.' },
      ],
    };
  },
};
const round = (v) => { const k = 10 ** Math.max(0, Math.floor(Math.log10(v)) - 1); return Math.round(v / k) * k; }; // two figures
const pc = (v) => `${Math.round(v * 100)}%`;

// What each floor is best at showing. Others follow by how clear the moment is.
const OWN = { light: 'map', haste: 'run', wet: 'wet', twins: 'rooms', someone: 'gather', blackout: 'dark' };

// lately: what was explained last, so that the next floor says something new.
export function lesson(recorder, game, lately = []) {
  const F = recorder.frames, found = [];
  if (F.length < 20) return null;
  for (const [id, find] of Object.entries(FIND)) {
    const q = find(F, game);
    if (!q) continue;
    if (OWN[game.level.id] === id) q.score += 10;
    if (lately.includes(id)) q.score -= 1.5;
    found.push({ id, ...q });
  }
  const best = found.sort((p, q) => q.score - p.score)[0];
  if (!best) return null;
  best.from = Math.max(0, best.a - LEAD); best.to = Math.min(F.length - 1, best.b + TAIL);
  return best;
}

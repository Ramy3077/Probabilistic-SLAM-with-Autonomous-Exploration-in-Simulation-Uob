// What is said when a floor ends. Every loss names what happened and what to
// do about it, from numbers the game kept. No DOM, so tests can read it.
import * as R from './rules.js';

const m = (v) => `${v.toFixed(1)} m`, s = (v) => `${Math.round(v)} s`;

// A mark for running well, on the floors that have one. Nothing depends on it.
export const swiftAsks = (level) => `run ${level.name} on ${level.swift} battery or less.`;
export const swiftSays = (level, f) => (f.swift ? `Swift: you used ${Math.ceil(f.used)} battery. It asks for ${level.swift} or less.`
  : f.used <= level.swift ? 'Swift is for running. You walked.' : `Swift asks for ${level.swift} battery or less. You used ${Math.ceil(f.used)}.`);

export function ending(game, kind) {
  const f = game.summary(), won = game.state === 'won';
  const worst = f.worstError > 0.3 ? `At worst, you were ${m(f.worstError)} from where you thought.` : 'You always knew where you were.';
  if (won) {
    return {
      title: kind === 'race' ? 'Out first' : game.person ? 'Both out' : 'Out',
      line: worst, advice: '',
    };
  }
  if (game.reason === 'beaten') {
    return {
      title: 'Beaten to it',
      line: 'The explorer found the door first. It weighs the size of each unknown edge against the walk there.',
      advice: f.lostTime > 8 ? `You were lost for ${s(f.lostTime)}. A short stop is cheaper.` : f.runTime < f.time * 0.15 ? 'It never runs. You can.' : 'Unknown edges near you are cheap. Take those first.',
    };
  }
  return { title: 'Dark', line: where(game, f), advice: why(game, f) };
}

// In the ring, and enough of you agreed: only the clock was missing.
const opening = (game, f) => f.toDoor < R.RING && !game.needsPerson && game.inside >= R.RING_SHARE;

// Where the battery left you.
function where(game, f) {
  const off = f.endError > 0.3 ? ` You were ${m(f.endError)} from where you thought.` : '';
  if (game.needsPerson) return `The battery died. They were still ${m(f.toPerson)} away.${off}`;
  if (opening(game, f)) return 'The battery died as the door was opening.';
  if (f.toDoor < R.RING) return `The battery died inside the ring. Only ${Math.round(game.inside * 100)}% of you agreed on that.`;
  if (Number.isFinite(f.toDoor)) return `The battery died with ${m(f.toDoor)} left to the door.${off}`;
  return `The battery died before the door.${off}`;
}

// What cost the most, in seconds of battery.
function why(game, f) {
  if (opening(game, f)) return 'Everything was right but the time. Run one straight more than last time.';
  if (f.toDoor < R.RING && !game.needsPerson) return 'Stop in the ring and look until the walls come together. Then it opens.';
  if (f.stillTime > f.time * 0.9) return 'You never set off. Arrow keys, or drag anywhere, to drive.';
  if (f.wrongDoor) return 'You waited at a door that was not there. When the walls do not fit, go back to a corner you remember.';
  if (game.me.modes.length > 1) return 'Some places look the same from inside, however long you look. Drive on until something is different.';
  const slow = f.time * (R.RUN - R.WALK) / R.RUN;
  const costs = [
    [f.bumps * R.BUMP_COST, `${f.bumps} knocks cost ${s(f.bumps * R.BUMP_COST)} of battery. Slow down before the corners.`],
    [f.stillTime - f.time * 0.12, `You stood still for ${s(f.stillTime)}. A second is usually enough to be sure again.`],
    [f.lostTime * 0.9, `You were lost for ${s(f.lostTime)}. Stop as soon as the walls come apart, not after.`],
    [f.runTime < f.time * 0.2 ? slow * 0.4 : 0, f.runTime < 1 ? 'You never ran. Run the straights, then stop to look.' : `You ran for only ${s(f.runTime)}. Run the straights, then stop to look.`],
  ].sort((a, b) => b[0] - a[0]);
  return costs[0][0] > 2 ? costs[0][1] : `${f.toDoor < 3 && !game.needsPerson ? 'That was close.' : 'No one thing cost you much.'} Run one straight more than last time.`;
}

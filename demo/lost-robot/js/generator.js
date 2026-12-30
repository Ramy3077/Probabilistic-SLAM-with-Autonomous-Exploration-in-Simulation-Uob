// Endless floors. A floor is only handed out once it has been checked: the
// exit (and anyone waiting) can be reached by a body wider than the robot, and
// the battery covers several times the walking distance.
import { makeRng } from './rng.js';
import { parseMap } from './world.js';
import { WALK } from './rules.js';

export function generateFloor(seed, depth = 1) {
  for (let attempt = 0; attempt < 40; attempt++) {
    const floor = draft((Math.imul(seed, 1000003) ^ Math.imul(depth, 7919) ^ (attempt * 104729)) >>> 0, depth);
    const report = checkFloor(floor);
    if (report.ok) return { ...floor, report, attempts: attempt + 1 };
  }
  throw new Error(`no solvable floor for seed ${seed}, depth ${depth}`);
}

// The proof used for generated and handmade floors alike.
export function checkFloor(floor) {
  const world = parseMap(floor.map);
  const from = world.distances(world.start, 0.35);
  let route;
  if (world.person) {
    const there = from.at(world.person);
    route = there + world.distances(world.person, 0.35).at(world.exit);
  } else route = from.at(world.exit);
  const walk = route / WALK;
  return { ok: Number.isFinite(route) && route > 4 && floor.battery >= walk * 1.15, route, walk, slack: floor.battery / walk };
}

function draft(seed, depth) {
  const rng = makeRng(seed);
  const C = Math.min(9, 5 + ((depth + 1) >> 1)), R = Math.min(6, 3 + (depth >> 1));
  // Walls between cells: 'wall', 'door' or 'open'.
  const h = Array.from({ length: R + 1 }, () => Array(C).fill('wall'));
  const v = Array.from({ length: R }, () => Array(C + 1).fill('wall'));
  const seen = Array.from({ length: R }, () => Array(C).fill(false));
  const dirs = [[0, 1], [0, -1], [1, 0], [-1, 0]];
  const set = (r, c, dr, dc, to) => {
    if (dr) h[dr > 0 ? r + 1 : r][c] = to; else v[r][dc > 0 ? c + 1 : c] = to;
  };
  // Growing tree: mostly long corridors, sometimes a branch.
  const start = [rng.int(R), 0];
  const live = [start];
  seen[start[0]][start[1]] = true;
  while (live.length) {
    const q = rng.random() < 0.75 ? live.length - 1 : rng.int(live.length);
    const [r, c] = live[q];
    const next = dirs.filter(([dr, dc]) => seen[r + dr]?.[c + dc] === false);
    if (!next.length) { live.splice(q, 1); continue; }
    const [dr, dc] = rng.pick(next);
    set(r, c, dr, dc, rng.random() < 0.3 ? 'door' : 'open');
    seen[r + dr][c + dc] = true;
    live.push([r + dr, c + dc]);
  }
  // Knock some walls through: loops to come back round, and rooms.
  for (let r = 0; r < R; r++) for (let c = 0; c < C; c++) {
    if (c < C - 1 && v[r][c + 1] === 'wall' && rng.random() < 0.2) v[r][c + 1] = rng.random() < 0.5 ? 'open' : 'door';
    if (r < R - 1 && h[r + 1][c] === 'wall' && rng.random() < 0.2) h[r + 1][c] = rng.random() < 0.5 ? 'open' : 'door';
  }
  // Steps from the start through the openings.
  const far = Array.from({ length: R }, () => Array(C).fill(-1));
  const queue = [start];
  far[start[0]][start[1]] = 0;
  for (const [r, c] of queue) for (const [dr, dc] of dirs) {
    const wall = dr ? h[dr > 0 ? r + 1 : r][c] : v[r][dc > 0 ? c + 1 : c];
    if (wall !== 'wall' && far[r + dr]?.[c + dc] === -1) { far[r + dr][c + dc] = far[r][c] + 1; queue.push([r + dr, c + dc]); }
  }
  const byFar = queue.slice().sort((a, b) => far[b[0]][b[1]] - far[a[0]][a[1]]);
  const exit = byFar[0];
  const rescue = depth >= 3 && depth % 3 === 0;
  const person = rescue ? byFar.find((p) => Math.abs(p[0] - exit[0]) + Math.abs(p[1] - exit[1]) > 3) || byFar[1] : null;
  const open0 = dirs.find(([dr, dc]) => (dr ? h[dr > 0 ? start[0] + 1 : start[0]][start[1]] : v[start[0]][dc > 0 ? start[1] + 1 : start[1]]) !== 'wall') || dirs[0];
  const face = open0[1] === 1 ? '>' : open0[1] === -1 ? '<' : open0[0] === 1 ? 'v' : '^';
  const same = (p, r, c) => p && p[0] === r && p[1] === c;
  const wetShare = depth >= 2 ? Math.min(0.16, 0.03 * depth) : 0;
  const rows = [];
  for (let r = 0; r <= R; r++) {
    rows.push('+' + h[r].map((w) => (w === 'wall' ? '---' : w === 'door' ? '- -' : '   ')).join('+') + '+');
    if (r === R) break;
    let line = '';
    for (let c = 0; c <= C; c++) {
      line += v[r][c] === 'wall' ? '|' : v[r][c] === 'door' ? ':' : ' ';
      if (c === C) break;
      const who = same(start, r, c) ? face : same(exit, r, c) ? 'E' : same(person, r, c) ? 'P' : ' ';
      const roll = rng.random(), wet = who === ' ' && rng.random() < wetShare;
      line += (wet ? '~' : ' ') + who + (h[r][c] === 'door' || v[r][c + 1] === 'door' ? ' ' : roll < 0.25 ? 'o' : roll < 0.45 ? '#' : ' ');
    }
    rows.push(line);
  }
  const floor = {
    id: 'endless', name: `Floor ${depth}`, map: rows, seed, depth, battery: Infinity,
    line: rescue ? 'Someone is down here.' : depth === 1 ? 'Every floor is new. Every map is yours.' : '',
    blackout: depth >= 4 && depth % 4 === 0 ? { every: 11, off: 2.6 } : null,
  };
  const { walk } = checkFloor(floor);
  // Exploring costs more than the shortest route; the margin tightens with depth.
  floor.battery = Math.round(walk * Math.max(2.1, 3.4 - 0.12 * depth) + 18);
  return floor;
}

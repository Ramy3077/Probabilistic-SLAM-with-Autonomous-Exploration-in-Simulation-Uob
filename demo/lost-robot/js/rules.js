// Numbers the whole game shares.
export const DT = 0.064;         // s per tick, the Webots timestep the project uses
export const WALK = 0.7;         // m/s
export const RUN = 1.7;          // m/s
export const BUMP_COST = 1.5;    // seconds of battery per knock against a wall
export const RING = 0.6;         // m, radius of the exit ring
export const RING_SHARE = 0.85;  // share of the particles that must be inside it
export const RING_HOLD = 0.9;    // s
export const BEAMS = 180;
export const LASER = { rest: 4.6, walk: 3.2, run: 1.25 }; // m
export const SURE = 0.1;        // m of spread
export const LOST = 0.32;        // m of spread
export const COMMIT_AFTER = 1.4; // s of standing still before drawing the map from a guess
export const COMMIT_SPREAD = 0.7;

export const HELP = 0.2;         // more battery for each loss on the same floor
export const HELP_MOST = 0.6;    // and no more than this

// The project's filter with wider noise: this robot's wheels are worse, and
// beams are treated as less independent. The model itself is unchanged.
export const GAME_FILTER = {
  sigmaHit: 0.08,
  temperature: 0.1,
  // Near neutral. The project's 0.3 is fine while the map is drawn every tick;
  // here it is not, and unmapped ground ahead held the estimate metres back.
  pUnknown: 0.85,
  motion: { alphas: [0.75, 0.03, 0.50, 0.12], floor: [0.01, 0.02], pSlip: 0.15, axle: 0.45 },
  mapMaxSpread: 0.11, // it draws its map only while sure
  searchBelowFit: 0.45,
};

// Seeded random numbers with the two draws the Python code uses:
// normal() ~ rng.normal(0, 1) and random() ~ rng.random().
export function makeRng(seed = 1) {
  let a = seed >>> 0;
  let spare = null;
  const random = () => {
    // mulberry32
    a = (a + 0x6d2b79f5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
  const normal = () => {
    if (spare !== null) { const s = spare; spare = null; return s; }
    const u = Math.sqrt(-2 * Math.log(1 - random()));
    const v = 2 * Math.PI * random();
    spare = u * Math.sin(v);
    return u * Math.cos(v);
  };
  return {
    random, normal,
    int: (n) => Math.floor(random() * n),
    pick: (list) => list[Math.floor(random() * list.length)],
  };
}

// Replays numbers recorded from a Python run (tests only).
export function replayRng(normals, uniforms) {
  let i = 0, j = 0;
  return {
    normal: () => normals[i++],
    random: () => uniforms[j++],
    used: () => [i, j],
  };
}

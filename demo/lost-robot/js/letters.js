// The game's own lettering: words drawn like floor plans, as walls with cut
// corners. Used for the name, the floors and the endings.
const G = { // on a grid 4 wide and 6 high; strokes separated by |
  A: '06 02 20 42 46|04 44', B: '06 00 30 41 42 33 03|33 44 45 36 06', C: '41 30 10 01 05 16 36 45',
  D: '00 06 26 44 42 20 00', E: '40 00 06 46|03 33', F: '40 00 06|03 33', G: '41 30 10 01 05 16 36 45 43 23',
  H: '00 06|40 46|03 43', I: '00 06', J: '40 45 36 16 05', K: '00 06|40 13 46|03 13', L: '00 06 46',
  M: '06 00 23 40 46', N: '06 00 46 40', O: '10 30 41 45 36 16 05 01 10', P: '06 00 30 41 42 33 03',
  Q: '10 30 41 45 36 16 05 01 10|24 46', R: '06 00 30 41 42 33 03|23 46', S: '41 30 10 01 02 13 33 44 45 36 16 05',
  T: '00 40|20 26', U: '00 05 16 36 45 40', V: '00 03 26 43 40', W: '00 06 23 46 40', X: '00 46|40 06',
  Y: '00 23 40|23 26', Z: '00 40 06 46',
  0: '10 30 41 45 36 16 05 01 10', 1: '01 10 16', 2: '01 10 30 41 42 06 46', 3: '00 40 23 33 44 45 36 16 05',
  4: '30 04 44|32 36', 5: '40 00 02 32 43 45 36 16 05', 6: '40 20 02 05 16 36 45 44 33 03', 7: '00 40 16',
  8: '13 02 01 10 30 41 42 33 13 04 05 16 36 45 44 33', 9: '43 13 02 01 10 30 41 44 26 06',
};
const WIDE = { I: 0, 1: 1 };
const SPACE = 1.9;

// One word as path data; the origin is its top left corner.
export function wordPath(word) {
  let x = 0, d = '';
  for (const ch of word.toUpperCase()) {
    if (!G[ch]) continue;
    for (const line of G[ch].split('|')) d += line.split(' ').map((p, i) => `${i ? 'L' : 'M'}${x + Number(p[0])} ${p[1]}`).join('');
    x += (WIDE[ch] ?? 4) + SPACE;
  }
  return { d, w: x - SPACE };
}

// Puts text into an element: drawn for the eye, plain for a screen reader.
export function letter(el, text) {
  if (el.dataset.text === text) return;
  el.dataset.text = text;
  const plain = Object.assign(document.createElement('span'), { className: 'sr', textContent: text });
  const words = text.split(' ').map((word) => {
    const { d, w } = wordPath(word), s = document.createElement('span');
    s.className = 'cut'; s.setAttribute('aria-hidden', 'true');
    s.innerHTML = `<svg viewBox="-0.5 -0.5 ${w + 1} 7" style="width:${((w + 1) / 7).toFixed(3)}em"><path d="${d}" pathLength="1"/></svg>`;
    return s;
  });
  el.replaceChildren(plain, ...words);
}

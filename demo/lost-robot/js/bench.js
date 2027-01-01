// The workbench on the page: knobs, things to try, and the picture.
import { Lab, KNOBS, TRIES, USUAL } from './lab.js';
import { OldMap, beams, guesses, average, real, fitsBadly, GOOD } from './thought.js';
import { cm } from './record.js';
import * as R from './rules.js';
import { RES } from './world.js';

const FROM = { run: 'Too fast', wet: 'Slippery', map: 'Usual', gather: 'Too fast', wrong: 'Few guesses' };

// What the marks mean, in the order they are drawn.
const MARK = {
  guesses: ['<path class="solid" d="M5 6l14 6-14 6z"/>', 'a guess'],
  hollow: ['<path class="poor" d="M5 6l14 6-14 6z"/>', 'a guess that fits badly'],
  fits: ['<path d="M2 20L15 9"/><circle class="solid" cx="17" cy="7" r="3.5"/>', 'beam ending on a wall it remembers'],
  misses: ['<path d="M2 20L13 11"/><path class="poor" d="M13 3l8 8M21 3l-8 8"/>', 'beam that does not fit'],
  fresh: ['<path d="M2 20L13 11"/><path d="M13 4h7v7h-7z"/>', 'beam on ground not in its map yet'],
  average: ['<circle class="dashed" cx="12" cy="12" r="8"/>', 'the average guess'],
  real: ['<rect class="true" x="5" y="5" width="14" height="14" rx="3"/>', 'really here'],
};
const item = (k) => { const li = document.createElement('li'); li.innerHTML = `<svg viewBox="0 0 24 24" aria-hidden="true">${MARK[k][0]}</svg>${MARK[k][1]}`; return li; };
// Only the marks that are in the picture.
export function keyOf(show, fr) {
  const out = [], beam = show.includes('beams') || show.includes('pair'), from = [fr?.guesses.best, show.includes('pair') && fr?.guesses.worst].filter(Boolean), has = (v) => from.some((g) => g.beams.includes(v));
  if (show.includes('guesses')) { out.push('guesses'); const g = fr?.guesses; if (g?.best && g.fit.some((v) => fitsBadly(v, g.best.fit))) out.push('hollow'); }
  if (beam && has(1)) out.push('fits');
  if (beam && has(2)) out.push('misses');
  if (beam && has(3)) out.push('fresh');
  if (show.includes('map') && !show.includes('guesses')) out.push('average');
  return out.map(item);
}

export class Bench {
  constructor(view, $) {
    this.view = view; this.$ = $; this.acc = 0; this.said = -9; this.drawn = -9;
    $('labTries').replaceChildren(...TRIES.map((t) => { const b = document.createElement('button'); b.textContent = t.name; b.onclick = () => this.set(t.set, true); return b; }));
    this.inputs = {};
    $('labKnobs').replaceChildren(...Object.entries(KNOBS).map(([id, k]) => {
      const l = document.createElement('label'), name = document.createElement('span'), out = document.createElement('output'), i = document.createElement('input');
      name.textContent = k.name; Object.assign(i, { type: 'range', min: k.min, max: k.max, step: k.step });
      i.oninput = () => this.set({ ...this.lab.knobs, [id]: Number(i.value) });
      this.inputs[id] = [i, out]; l.append(name, out, i);
      return l;
    }));
    $('labKey').replaceChildren(...['guesses', 'hollow', 'fits', 'misses', 'fresh', 'average', 'real'].map(item));
    $('labAgain').onclick = () => { this.lab.seed++; this.lab.restart(); this.said = -9; };
  }

  fits(id) { return id in FROM; }

  open(id) {
    const t = TRIES.find((q) => q.name === FROM[id]) || TRIES[0];
    this.lab = new Lab(t.set); this.map = new OldMap(this.lab.me.grid); this.walls = null; this.tick = 0;
    this.set(t.set);
  }

  set(knobs, fresh = false) {
    this.lab.turn(knobs);
    if (fresh) this.lab.restart();
    for (const [id, [i, out]] of Object.entries(this.inputs)) { i.value = knobs[id]; out.textContent = KNOBS[id].say(knobs[id]); i.setAttribute('aria-valuetext', out.textContent); }
    [...this.$('labTries').children].forEach((b, q) => b.setAttribute('aria-pressed', String(Object.keys(USUAL).every((k) => TRIES[q].set[k] === knobs[k]))));
    this.said = -9;
  }

  // Reduced motion: it still runs, but the picture changes once a second.
  frame(dt, calm, now) {
    const { lab, $ } = this;
    this.acc = Math.min(this.acc + dt, R.DT * 3);
    while (this.acc >= R.DT) { this.acc -= R.DT; lab.tick(); this.tick++; }
    if (!lab.rec.last || (calm && now - this.drawn < 1 && now >= this.drawn)) return;
    this.drawn = now;
    this.draw();
    if (now - this.said < 0.4 && now >= this.said) return;
    this.said = now;
    const v = lab.verdict();
    if (lab.time > 2) { if ($('labVerdict').textContent !== v.text) $('labVerdict').textContent = v.text; } else $('labVerdict').textContent = 'Setting off.';
    $('labVerdict').dataset.key = lab.time > 2 ? v.key : 'good';
    const why = lab.why(); if ($('labWhy').textContent !== why) $('labWhy').textContent = why;
    $('labSpread').textContent = cm(v.spread); $('labError').textContent = cm(v.error);
    $('labWalls').textContent = `${Math.round(lab.wallsRight() * 100)}%`;
  }

  draw() {
    const { view, lab } = this, { ctx, dpr } = view, b = this.$('labSpace').getBoundingClientRect(), fr = lab.rec.last, w = lab.world, W = w.width * RES, H = w.height * RES;
    ctx.setTransform(1, 0, 0, 1, 0, 0); ctx.globalCompositeOperation = 'source-over'; ctx.globalAlpha = 1;
    ctx.fillStyle = '#05070a'; ctx.fillRect(0, 0, view.el.width, view.el.height);
    const s = Math.min(b.width / W, b.height / H) * dpr;
    ctx.save(); ctx.beginPath(); ctx.rect(b.x * dpr, b.y * dpr, b.width * dpr, b.height * dpr); ctx.clip();
    ctx.setTransform(s, 0, 0, s, (b.x + b.width / 2) * dpr - (W * s) / 2, (b.y + b.height / 2) * dpr - (H * s) / 2);
    if (!this.walls) { this.walls = new Path2D(); for (let c = 0; c < w.occ.length; c++) if (w.occ[c]) this.walls.rect((c % w.width) * RES, ((c / w.width) | 0) * RES, RES * 1.02, RES * 1.02); }
    ctx.fillStyle = 'rgba(255,196,107,0.24)'; ctx.fill(this.walls); // the real building
    this.map.draw(ctx, lab.me.grid.logOdds, lab.me.grid.version + lab.seed * 1e6 + (lab.me.filter.n << 12), s, dpr);
    beams(ctx, fr, fr.guesses.best, s, dpr, GOOD, 0.13);
    real(ctx, fr, s, dpr); average(ctx, fr, s, dpr); guesses(ctx, fr, s, dpr);
    ctx.restore();
  }
}

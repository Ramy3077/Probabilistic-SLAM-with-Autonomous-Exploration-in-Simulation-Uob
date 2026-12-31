// One control: a direction and how hard. Keys, or drag anywhere.
import * as R from './rules.js';

const KEYS = {
  ArrowUp: [0, -1], ArrowDown: [0, 1], ArrowLeft: [-1, 0], ArrowRight: [1, 0],
  KeyW: [0, -1], KeyS: [0, 1], KeyA: [-1, 0], KeyD: [1, 0],
};
const DEAD = 10, WALK_AT = 46, MAX = 78;

export class Input {
  constructor(el) {
    this.held = new Set();
    this.run = false;
    this.drag = null;
    this.touched = false;
    window.addEventListener('keydown', (e) => {
      this.run = e.shiftKey;
      if (e.code in KEYS && !e.metaKey && !e.ctrlKey) { this.held.add(e.code); if (this.active) e.preventDefault(); }
    });
    window.addEventListener('keyup', (e) => { this.run = e.shiftKey; this.held.delete(e.code); });
    window.addEventListener('blur', () => this.clear());
    el.addEventListener('pointerdown', (e) => {
      if (this.drag || !this.active) return;
      this.touched = e.pointerType !== 'mouse';
      this.drag = { id: e.pointerId, x0: e.clientX, y0: e.clientY, dx: 0, dy: 0, walk: WALK_AT, max: MAX, running: false };
      try { el.setPointerCapture(e.pointerId); } catch { /* a synthetic pointer */ }
    });
    el.addEventListener('pointermove', (e) => {
      const d = this.drag;
      if (!d || e.pointerId !== d.id) return;
      d.dx = e.clientX - d.x0; d.dy = e.clientY - d.y0;
      const m = Math.hypot(d.dx, d.dy);
      if (m > MAX) { d.dx *= MAX / m; d.dy *= MAX / m; }
      // Past the inner circle is running; come well back inside to stop.
      d.running = m > (d.running ? WALK_AT + 2 : WALK_AT + 12);
    });
    const end = (e) => { if (this.drag && e.pointerId === this.drag.id) this.drag = null; };
    el.addEventListener('pointerup', end);
    el.addEventListener('pointercancel', end);
    el.addEventListener('contextmenu', (e) => e.preventDefault());
  }

  clear() { this.held.clear(); this.drag = null; this.run = false; }

  command() {
    if (this.drag) {
      const { dx, dy, running } = this.drag, m = Math.hypot(dx, dy);
      if (m < DEAD) return { heading: null, throttle: 0 };
      return { heading: Math.atan2(dy, dx), throttle: running ? R.RUN : R.WALK * Math.min(1, 0.35 + (0.65 * (m - DEAD)) / (WALK_AT - DEAD)) };
    }
    let x = 0, y = 0;
    for (const k of this.held) { x += KEYS[k][0]; y += KEYS[k][1]; }
    if (!x && !y) return { heading: null, throttle: 0 };
    return { heading: Math.atan2(y, x), throttle: this.run ? R.RUN : R.WALK };
  }
}

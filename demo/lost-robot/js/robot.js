// The robot you play, as a character: two tracks, a tin body that leans, two
// eyes and a whip aerial. It reacts only to what the robot itself can know:
// its wheels, its bumper, its filter and its battery.
import * as R from './rules.js';
import { wrap } from './filter.js';

const TAU = Math.PI * 2;
const ease = (dt, k) => 1 - Math.exp(-dt * k);

export class Robot {
  constructor() { this.reset(); }

  reset() {
    this.v = 0; this.roll = 0; this.lean = [0, 0]; this.leanV = [0, 0];
    this.gaze = 0; this.gazeTo = 0; this.lookAt = 0;
    this.open = 0.1; this.blink = 0; this.nextBlink = 2; this.ouch = 0; this.hop = 0;
    this.tip = [-0.3, 0]; this.tipV = [0, 0];
    this.last = 0; this.idle = 0;
  }

  hit() { this.ouch = 1; this.leanV[0] += 0.9 * Math.sign(this.v || 1); }
  cheer() { this.hop = 1; }

  // mood: 'sure' | 'unsure' | 'lost'; end: '' | 'won' | 'lost'
  update(game, heading, dt, calm) {
    const { body } = game.me, step = Math.min(dt, 0.05);
    const v = body.v, w = body.w, acc = step ? (v - this.v) / step : 0;
    this.v += (v - this.v) * ease(step, 14);
    this.roll = (this.roll + v * step) % 1;
    this.turn = w;
    this.idle = Math.abs(v) < 0.05 ? this.idle + dt : 0;
    // The body hangs on its tracks: it falls back when they pull away and
    // forward when they stop, and swings out of a turn.
    const want = calm ? [0, 0] : [Math.max(-0.035, Math.min(0.035, -acc * 0.02)), Math.max(-0.022, Math.min(0.022, -w * v * 0.012))];
    for (const i of [0, 1]) {
      this.leanV[i] += ((want[i] - this.lean[i]) * 190 - this.leanV[i] * 13) * step;
      this.lean[i] = calm ? 0 : Math.max(-0.06, Math.min(0.06, this.lean[i] + this.leanV[i] * step));
    }
    // The aerial trails behind on a soft spring.
    const back = [-0.27 - 0.05 * Math.min(1, Math.abs(v)), 0.02 + (calm ? 0 : -w * 0.035)];
    for (const i of [0, 1]) {
      this.tipV[i] += ((back[i] - this.tip[i]) * 90 - this.tipV[i] * 6 - (i ? 0 : acc * 0.25)) * step;
      this.tip[i] += this.tipV[i] * step;
      this.tip[i] = calm ? back[i] : Math.max(back[i] - 0.09, Math.min(back[i] + 0.09, this.tip[i]));
    }
    // Eyes: where you steer, else a slow look around; quick glances when lost.
    this.lookAt -= dt;
    if (heading !== null && heading !== undefined) { this.gazeTo = wrap(heading - game.me.pose[2]); this.lookAt = 1; }
    else if (this.lookAt < 0) {
      const lost = game.feeling === 'lost';
      this.gazeTo = calm ? 0 : (Math.random() - 0.5) * (lost ? 3 : 1.6);
      this.lookAt = lost ? 0.35 + Math.random() * 0.5 : 1.4 + Math.random() * 2.4;
    }
    this.gaze += (Math.max(-1.2, Math.min(1.2, this.gazeTo)) - this.gaze) * ease(dt, 13);
    this.nextBlink -= dt;
    if (this.nextBlink < 0 && !calm) { this.blink = 1; this.nextBlink = 1.8 + Math.random() * 3.6; }
    this.blink = Math.max(0, this.blink - dt * 7);
    this.ouch = Math.max(0, this.ouch - dt * 2.6);
    this.hop = Math.max(0, this.hop - dt * 1.6);
    const low = game.battery / game.capacity < 0.25 && !game.rival;
    const run = Math.min(1, Math.max(0, (Math.abs(v) - R.WALK) / (R.RUN - R.WALK)));
    let open = game.feeling === 'lost' ? 1.35 : 1 - 0.45 * run;
    if (low) open *= 0.62;
    if (game.state === 'lost') open = 0;
    this.open += (open - this.open) * ease(dt, game.state === 'lost' ? 2.4 : 9);
    this.happy = game.state === 'won' || game.dock > 0.2 || this.hop > 0;
    this.dim = game.state === 'lost' ? this.open : 1;
    this.mood = game.feeling;
  }

  // In metres, facing +x. Shaded in neutral colours; the renderer tints it.
  draw(c, now, calm) {
    const [lx, ly] = this.lean, breath = calm || this.idle < 0.6 ? 0 : Math.sin(now * 2.1) * 0.0035;
    c.lineCap = 'round'; c.lineJoin = 'round';
    // Tracks. The cleats move with the real wheel speed.
    for (const s of [-1, 1]) {
      c.fillStyle = '#39424a';
      c.beginPath(); c.roundRect(-0.185, s * 0.165 - 0.05, 0.37, 0.1, 0.045); c.fill();
      c.strokeStyle = '#8c98a1'; c.lineWidth = 0.013;
      c.beginPath();
      const f = ((((this.roll + s * (this.turn || 0) * 0.02) % 0.062) + 0.062) % 0.062);
      for (let x = -0.155 + 0.062 - f; x < 0.17; x += 0.062) { c.moveTo(x, s * 0.165 - 0.034); c.lineTo(x, s * 0.165 + 0.034); }
      c.stroke();
      c.strokeStyle = '#aab6bf'; c.lineWidth = 0.009;
      c.beginPath(); c.roundRect(-0.185, s * 0.165 - 0.05, 0.37, 0.1, 0.045); c.stroke();
    }
    // Aerial, with a light at the tip that goes out last.
    const root = [-0.09 + lx, 0.075 + ly], [tx, ty] = this.tip;
    c.strokeStyle = '#c3ced6'; c.lineWidth = 0.012;
    c.beginPath(); c.moveTo(...root); c.quadraticCurveTo(-0.2 + lx, 0.1 + ly, tx, ty + 0.05); c.stroke();
    // Body: a tin loaf, lit from the front by its own lamp.
    const r = 0.165 + breath + this.hop * 0.012;
    c.save();
    c.translate(lx, ly);
    const g = c.createLinearGradient(-r, 0, r, 0);
    g.addColorStop(0, '#66727b'); g.addColorStop(0.55, '#c2ccd2'); g.addColorStop(1, '#f4f7f6');
    c.fillStyle = g;
    c.beginPath(); c.roundRect(-r, -r * 0.93, r * 1.93, r * 1.86, [r * 0.62, r * 0.8, r * 0.8, r * 0.62]); c.fill();
    c.strokeStyle = 'rgba(255,255,255,0.75)'; c.lineWidth = 0.011; c.stroke();
    // A repair somebody made once.
    c.fillStyle = '#e79a4e';
    c.beginPath(); c.roundRect(-0.125, -0.105, 0.085, 0.062, 0.012); c.fill();
    c.fillStyle = '#5a3a1c';
    for (const [x, y] of [[-0.112, -0.092], [-0.053, -0.092], [-0.112, -0.056], [-0.053, -0.056]]) { c.beginPath(); c.arc(x, y, 0.0055, 0, TAU); c.fill(); }
    c.strokeStyle = 'rgba(40,50,58,0.55)'; c.lineWidth = 0.008;
    c.beginPath(); c.moveTo(-0.115, 0.03); c.lineTo(-0.045, 0.03); c.moveTo(-0.115, 0.055); c.lineTo(-0.06, 0.055); c.stroke();
    // Face.
    c.fillStyle = '#0a0f14';
    c.beginPath(); c.roundRect(-0.006, -0.126, 0.15, 0.252, 0.06); c.fill();
    const gx = 0.02 * Math.cos(this.gaze) - 0.006, gy = 0.03 * Math.sin(this.gaze);
    const lid = Math.max(0.05, this.open * (1 - Math.min(1, this.blink * 1.4)));
    for (const s of [-1, 1]) {
      const ex = 0.07 + gx, ey = s * 0.056 + gy;
      c.fillStyle = c.strokeStyle = `rgba(255,246,224,${0.25 + 0.75 * this.dim})`;
      if (this.ouch > 0.35) { // shut tight
        c.lineWidth = 0.017; c.beginPath(); c.moveTo(ex - 0.024, ey - s * 0.028); c.lineTo(ex + 0.01, ey); c.lineTo(ex - 0.024, ey + s * 0.028); c.stroke();
      } else if (this.happy) {
        c.lineWidth = 0.02; c.beginPath(); c.arc(ex - 0.014, ey, 0.03, -1.35, 1.35); c.stroke();
      } else { c.beginPath(); c.ellipse(ex, ey, 0.037 * Math.min(1.2, lid), 0.031 * (0.85 + 0.15 * Math.min(1.35, this.open)), 0, 0, TAU); c.fill(); }
    }
    c.restore();
    const blip = calm ? 1 : this.mood === 'lost' ? (Math.sin(now * 13) > 0 ? 1 : 0.15) : 0.7 + 0.3 * Math.sin(now * 2.1);
    c.fillStyle = `rgba(255,190,96,${blip * (0.3 + 0.7 * this.dim)})`;
    c.beginPath(); c.arc(tx, ty + 0.05, 0.024, 0, TAU); c.fill();
    c.fillStyle = `rgba(255,190,96,${0.25 * blip})`;
    c.beginPath(); c.arc(tx, ty + 0.05, 0.055, 0, TAU); c.fill();
  }
}

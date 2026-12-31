// All sound is synthesised here, in layers that follow the filter. Sure: one
// open chord, still and in tune. Unsure: its voices pull apart until they beat
// against each other, and the upper ones fall silent. Mended: they lock again.
const CHORD = [ // Hz, gain, wave, which way doubt pulls it, how much certainty it needs
  [55, 0.2, 'triangle', 0, 0], [82.41, 0.1, 'sawtooth', -1, 0], [110, 0.09, 'sawtooth', 1, 0],
  [164.81, 0.05, 'triangle', -0.7, 0.35], [246.94, 0.032, 'sine', 0.8, 0.6], [369.99, 0.02, 'sine', -0.5, 0.85],
];
const LOUD = 1.0, EVENTS = 1.9; // what happens stands clear of what hums

export class Sound {
  constructor() { this.on = true; this.ctx = null; }

  // Browsers only allow sound after a tap or a key press.
  start() {
    if (this.ctx) { if (this.on) this.ctx.resume(); return; }
    const AC = window.AudioContext || window.webkitAudioContext;
    if (AC) this.build(new AC());
  }

  build(c) {
    this.ctx = c;
    this.out = c.createGain(); this.out.gain.value = this.on ? LOUD : 0;
    const comp = c.createDynamicsCompressor(); comp.threshold.value = -16; comp.ratio.value = 5;
    this.out.connect(comp).connect(c.destination);
    // A plain synthetic stairwell: noise that decays and darkens.
    const len = Math.floor(c.sampleRate * 2.8), ir = c.createBuffer(2, len, c.sampleRate);
    for (let ch = 0; ch < 2; ch++) {
      const d = ir.getChannelData(ch);
      let y = 0;
      for (let i = 0; i < len; i++) { const q = i / len; y += ((Math.random() * 2 - 1) - y) * (0.75 - 0.6 * q); d[i] = y * Math.pow(1 - q, 3); }
    }
    this.room = c.createConvolver(); this.room.buffer = ir;
    const wet = c.createGain(); wet.gain.value = 0.42;
    this.room.connect(wet).connect(this.out);
    this.noise = c.createBuffer(1, c.sampleRate * 2, c.sampleRate);
    const nd = this.noise.getChannelData(0);
    for (let i = 0; i < nd.length; i++) nd[i] = Math.random() * 2 - 1;

    this.bed = this._gain(0); this.tone = this._filter('lowpass', 260, 0.6);
    this.tone.connect(this.bed); this.bed.connect(this.out); this.bed.connect(this.room);
    this.voices = CHORD.map(([f, gain, type, pull, need]) => {
      const o = c.createOscillator(), g = this._gain(gain), p = c.createStereoPanner();
      o.type = type; o.frequency.value = f; o.connect(g).connect(p).connect(this.tone); o.start();
      return { o, g, p, f, gain, pull, need };
    });
    // Tracks on concrete, and the air of a run.
    const loop = (type, freq, q) => { const s = c.createBufferSource(), f = this._filter(type, freq, q), g = this._gain(0); s.buffer = this.noise; s.loop = true; s.connect(f).connect(g).connect(this.out); s.start(); return { f, g }; };
    this.wheel = loop('bandpass', 160, 2.4);
    this.air = loop('highpass', 1800, 0.4);
    this.hiss = loop('bandpass', 3200, 0.8); // wet floor
    const m = c.createOscillator(); this.motor = this._gain(0); this.motorTone = m; m.type = 'triangle'; m.frequency.value = 60;
    m.connect(this.motor).connect(this.tone); m.start();
    this.road = 0; this.beat = 0; this.scan = 0;
    // Two voices for the reveal: who you were, and who you thought you were.
    this.pair = [-0.5, 0.5].map((pan) => { const o = c.createOscillator(), g = this._gain(0), p = c.createStereoPanner(); o.type = 'sine'; o.frequency.value = 246.94; p.pan.value = pan; o.connect(g).connect(p); p.connect(this.out); p.connect(this.room); o.start(); return { o, g }; });
  }

  _gain(v) { const g = this.ctx.createGain(); g.gain.value = v; return g; }
  _filter(type, f, q) { const b = this.ctx.createBiquadFilter(); b.type = type; b.frequency.value = f; b.Q.value = q; return b; }
  _to(param, v, k) { param.setTargetAtTime(v, this.ctx.currentTime, k); }

  setOn(on) { this.on = on; if (this.ctx) { this._to(this.out.gain, on ? LOUD : 0, 0.05); if (on) this.ctx.resume(); } }
  hush() {
    if (!this.ctx) return;
    this._to(this.bed.gain, 0, 0.5); this._to(this.motor.gain, 0, 0.1);
    for (const l of [this.wheel, this.air, this.hiss]) this._to(l.g.gain, 0, 0.1);
    for (const v of this.pair) this._to(v.g.gain, 0, 0.3);
  }

  update(game, dt = 0.016) {
    if (!this.ctx) return;
    const me = game.me, f = me.filter, split = me.modes.length > 1 ? 1 : 0;
    const doubt = Math.min(1, Math.max(split, (f.spread - 0.05) / 0.6)), sure = 1 - Math.min(1, doubt * 2.2);
    const left = game.battery / game.capacity, low = game.rival ? 0 : Math.max(0, 1 - left / 0.25), dark = 1 - me.lamp;
    this._to(this.bed.gain, 0.42 + 0.12 * doubt, 0.3);
    this._to(this.tone.frequency, 240 + 520 * me.lamp * (me.range / 4.6) + 700 * doubt - 120 * dark, 0.25);
    for (const v of this.voices) {
      this._to(v.o.frequency, v.f * Math.pow(2, (v.pull * doubt * 105 - low * 45) / 1200), 0.28);
      this._to(v.g.gain, v.gain * (v.need ? Math.max(0, (sure * me.lamp - v.need) / (1 - v.need + 1e-6)) : 1), sure > 0.5 ? 0.7 : 0.18);
      this._to(v.p.pan, Math.max(-1, Math.min(1, v.pull * doubt * 1.2)), 0.25);
    }
    const speed = Math.abs(me.body.v), wet = game.wet.some((w) => w.belief && Math.hypot(w.belief[0] - me.pose[0], w.belief[1] - me.pose[1]) < 0.9); // where it believes the wet is
    this._to(this.wheel.f.frequency, 130 + speed * 230, 0.06); this._to(this.wheel.g.gain, speed * 0.05, 0.06);
    this._to(this.air.g.gain, Math.max(0, speed - 0.8) * 0.014, 0.12);
    this._to(this.hiss.g.gain, wet ? speed * 0.05 : 0, 0.08);
    this._to(this.motorTone.frequency, 58 + speed * 46 + Math.abs(me.body.w) * 6, 0.05); this._to(this.motor.gain, Math.min(0.09, speed * 0.07), 0.08);
    // Cleats: one tick every 16 cm.
    this.road += speed * dt;
    if (this.road > 0.16) { this.road %= 0.16; this.hit(900 + Math.random() * 500, { len: 0.03, gain: 0.05 + 0.03 * speed, pan: (this.side = -(this.side || 0.3)) }); }
    // The laser coming round: higher in a tight place, lower in an open one.
    this.scan += dt;
    if (this.scan > 1.5 && me.scan) {
      this.scan = 0;
      let sum = 0, n = 0;
      for (const r of me.scan.ranges) if (!Number.isNaN(r)) { sum += Number.isFinite(r) ? r : me.range; n++; }
      this.tone1(1480 / (1 + (sum / n) * 0.35), { len: 0.5, gain: 0.014 });
    }
    if (low > 0) { this.beat += dt * (1.1 + 1.1 * low); if (this.beat > 1) { this.beat = 0; this.tone1(62, { to: 40, len: 0.16, gain: 0.2 * (0.5 + low / 2) }); this.tone1(58, { at: 0.19, to: 38, len: 0.14, gain: 0.12 * (0.5 + low / 2) }); } }
  }

  // The reveal: the two of you start on one note and part as far as you did.
  tale(gap, k) {
    if (!this.ctx) return;
    const loud = k > 0.08 && k < 0.82 ? 0.05 : 0, cents = Math.min(1, gap / 1.5) * 400;
    this._to(this.pair[0].g.gain, loud, 0.2); this._to(this.pair[1].g.gain, loud, 0.2);
    this._to(this.pair[0].o.frequency, 246.94, 0.05); this._to(this.pair[1].o.frequency, 246.94 * Math.pow(2, -cents / 1200), 0.08);
  }

  tone1(f, { at = 0, len = 0.6, gain = 0.12, type = 'sine', pan = 0, to = f } = {}) {
    if (!this.ctx || !this.on) return;
    const c = this.ctx, t = c.currentTime + at, o = c.createOscillator(), g = c.createGain(), p = c.createStereoPanner();
    o.type = type; o.frequency.setValueAtTime(f, t); o.frequency.exponentialRampToValueAtTime(to, t + len);
    g.gain.setValueAtTime(0.0001, t); g.gain.exponentialRampToValueAtTime(gain * EVENTS, t + 0.012); g.gain.exponentialRampToValueAtTime(0.0001, t + len);
    p.pan.value = pan;
    o.connect(g).connect(p); p.connect(this.out); p.connect(this.room);
    o.start(t); o.stop(t + len + 0.05);
  }

  hit(freq, { len = 0.14, gain = 0.4, pan = 0, at = 0 } = {}) {
    if (!this.ctx || !this.on) return;
    const c = this.ctx, t = c.currentTime + at, s = c.createBufferSource(), f = this._filter('lowpass', freq, 0.7), g = c.createGain(), p = c.createStereoPanner();
    s.buffer = this.noise; p.pan.value = pan;
    g.gain.setValueAtTime(gain * EVENTS, t); g.gain.exponentialRampToValueAtTime(0.0001, t + len);
    s.connect(f).connect(g).connect(p); p.connect(this.out); p.connect(this.room);
    s.start(t, Math.random() * 1.5, len + 0.02);
  }

  event(e) {
    const chord = (fs, step, o) => fs.forEach((f, i) => this.tone1(f, { at: i * step, ...o }));
    switch (e.type) {
      case 'press': this.hit(2400, { len: 0.03, gain: 0.09 }); this.tone1(330, { len: 0.12, gain: 0.03 }); break;
      case 'arrive': this.hit(180, { len: 0.5, gain: 0.35 }); this.tone1(49, { to: 41, len: 1.1, gain: 0.2 }); break;
      case 'strike': for (const at of [0, 0.09, 0.23]) this.hit(3600, { at, len: 0.03, gain: 0.1 }); this.tone1(110, { at: 0.25, to: 220, len: 0.6, gain: 0.05 }); break;
      case 'bump': this.hit(210, { gain: 0.95, len: 0.2 }); this.hit(2600, { len: 0.05, gain: 0.16 }); this.tone1(78, { to: 36, len: 0.26, gain: 0.34 }); this.tone1(1240, { at: 0.02, to: 1180, len: 0.5, gain: 0.012 }); break;
      case 'feel':
        if (e.to === 'sure') chord([246.94, 329.63, 493.88, 739.99], 0.055, { len: 1.3, gain: 0.04 });
        else if (e.to === 'lost') { this.tone1(196, { to: 182, len: 1.7, gain: 0.07, pan: -0.8 }); this.tone1(207, { to: 222, len: 1.7, gain: 0.07, pan: 0.8 }); this.hit(500, { len: 0.7, gain: 0.07 }); }
        break;
      case 'knock': { const pan = Math.sin(e.rel) * 0.9; for (const at of [0, 0.17, 0.42]) this.hit(620, { at, len: 0.07, gain: 0.5 * e.loud, pan }); break; }
      case 'found': chord([329.63, 415.3, 493.88, 659.26], 0.14, { len: 1.8, gain: 0.07, type: 'triangle' }); break;
      case 'exitSeen': this.tone1(493.88, { len: 2, gain: 0.05 }); this.tone1(739.99, { at: 0.14, len: 2.2, gain: 0.04 }); break;
      case 'lampOff': this.tone1(420, { to: 60, len: 0.6, gain: 0.08, type: 'triangle' }); this.hit(300, { len: 0.3, gain: 0.2 }); break;
      case 'lampOn': this.hit(3000, { len: 0.04, gain: 0.12 }); this.tone1(120, { to: 240, len: 0.3, gain: 0.05 }); break;
      case 'low': this.tone1(311, { len: 0.18, gain: 0.05, type: 'triangle' }); this.tone1(293, { at: 0.26, len: 0.3, gain: 0.05, type: 'triangle' }); break;
      case 'wrongDoor': this.tone1(147, { to: 98, len: 1.6, gain: 0.14, type: 'triangle' }); break;
      case 'won': this.hit(400, { len: 0.8, gain: 0.25 }); chord([164.81, 246.94, 329.63, 493.88, 659.26, 739.99], 0.1, { len: 2.8, gain: 0.06 }); break;
      case 'lost': this.tone1(110, { to: 34, len: 2.6, gain: 0.25, type: 'triangle' }); this.tone1(1480, { at: 0.1, to: 200, len: 1.4, gain: 0.02 }); break;
      case 'told': e.won ? chord([246.94, 329.63, 415.3, 493.88], 0.06, { len: 3, gain: 0.045 }) : chord([164.81, 246.94, 293.66], 0.1, { len: 3, gain: 0.045 }); break;
    }
  }
}

// All sound is synthesised here. The bed is three voices that follow the
// filter: in tune while the particles agree, pulled apart as they spread.
export class Sound {
  constructor() { this.on = true; this.ctx = null; }

  // Browsers only allow sound after a tap or a key press.
  start() {
    if (this.ctx) { if (this.on) this.ctx.resume(); return; }
    const AC = window.AudioContext || window.webkitAudioContext;
    if (!AC) return;
    const c = this.ctx = new AC();
    this.out = c.createGain(); this.out.gain.value = this.on ? 0.7 : 0;
    const comp = c.createDynamicsCompressor();
    this.out.connect(comp).connect(c.destination);
    // A plain synthetic room: decaying noise.
    const len = c.sampleRate * 2.4, ir = c.createBuffer(2, len, c.sampleRate);
    for (let ch = 0; ch < 2; ch++) {
      const d = ir.getChannelData(ch);
      for (let i = 0; i < len; i++) d[i] = (Math.random() * 2 - 1) * Math.pow(1 - i / len, 3.2);
    }
    this.room = c.createConvolver(); this.room.buffer = ir;
    const wet = c.createGain(); wet.gain.value = 0.34;
    this.room.connect(wet).connect(this.out);
    this.noise = c.createBuffer(1, c.sampleRate, c.sampleRate);
    const nd = this.noise.getChannelData(0);
    for (let i = 0; i < nd.length; i++) nd[i] = Math.random() * 2 - 1;

    this.bed = c.createGain(); this.bed.gain.value = 0;
    this.tone = c.createBiquadFilter(); this.tone.type = 'lowpass'; this.tone.frequency.value = 260;
    this.tone.connect(this.bed); this.bed.connect(this.out); this.bed.connect(this.room);
    this.voices = [55, 82.41, 110].map((f, i) => {
      const o = c.createOscillator(), g = c.createGain(), p = c.createStereoPanner();
      o.type = i === 2 ? 'triangle' : 'sawtooth'; o.frequency.value = f; g.gain.value = [0.16, 0.08, 0.1][i]; p.pan.value = 0;
      o.connect(g).connect(p).connect(this.tone); o.start();
      return { o, p, f };
    });
    const w = c.createBufferSource(); w.buffer = this.noise; w.loop = true;
    this.wheelTone = c.createBiquadFilter(); this.wheelTone.type = 'bandpass'; this.wheelTone.Q.value = 2.2;
    this.wheel = c.createGain(); this.wheel.gain.value = 0;
    w.connect(this.wheelTone).connect(this.wheel).connect(this.out); w.start();
  }

  setOn(on) { this.on = on; if (this.ctx) { this.out.gain.setTargetAtTime(on ? 0.7 : 0, this.ctx.currentTime, 0.05); if (on) this.ctx.resume(); } }
  hush() { if (this.ctx) { this.bed.gain.setTargetAtTime(0, this.ctx.currentTime, 0.4); this.wheel.gain.setTargetAtTime(0, this.ctx.currentTime, 0.1); } }

  update(game) {
    if (!this.ctx) return;
    const t = this.ctx.currentTime, me = game.me, spread = Math.min(1, me.filter.spread / 0.8);
    const split = me.modes.length > 1 ? 1 : 0, low = Math.max(0, 1 - game.battery / game.capacity / 0.25);
    this.bed.gain.setTargetAtTime(0.3 + 0.16 * spread, t, 0.3);
    this.tone.frequency.setTargetAtTime(170 + 260 * me.lamp * (me.range / 4.6) + 500 * spread, t, 0.2);
    const pull = [-1, 0.6, 1];
    this.voices.forEach((v, i) => {
      v.o.frequency.setTargetAtTime(v.f * Math.pow(2, (pull[i] * (spread * 70 + split * 90) - low * 40) / 1200), t, 0.25);
      v.p.pan.setTargetAtTime(pull[i] * Math.min(1, spread * 1.4 + split * 0.6), t, 0.2);
    });
    const speed = Math.abs(me.body.v);
    this.wheelTone.frequency.setTargetAtTime(140 + speed * 260, t, 0.06);
    this.wheel.gain.setTargetAtTime(speed * 0.075, t, 0.06);
  }

  tone1(f, { at = 0, len = 0.6, gain = 0.12, type = 'sine', pan = 0, to = f } = {}) {
    if (!this.ctx || !this.on) return;
    const c = this.ctx, t = c.currentTime + at, o = c.createOscillator(), g = c.createGain(), p = c.createStereoPanner();
    o.type = type; o.frequency.setValueAtTime(f, t); o.frequency.exponentialRampToValueAtTime(to, t + len);
    g.gain.setValueAtTime(0.0001, t); g.gain.exponentialRampToValueAtTime(gain, t + 0.012); g.gain.exponentialRampToValueAtTime(0.0001, t + len);
    p.pan.value = pan;
    o.connect(g).connect(p); p.connect(this.out); p.connect(this.room);
    o.start(t); o.stop(t + len + 0.05);
  }

  hit(freq, { len = 0.14, gain = 0.4, pan = 0, at = 0 } = {}) {
    if (!this.ctx || !this.on) return;
    const c = this.ctx, t = c.currentTime + at, s = c.createBufferSource(), f = c.createBiquadFilter(), g = c.createGain(), p = c.createStereoPanner();
    s.buffer = this.noise; f.type = 'lowpass'; f.frequency.value = freq; p.pan.value = pan;
    g.gain.setValueAtTime(gain, t); g.gain.exponentialRampToValueAtTime(0.0001, t + len);
    s.connect(f).connect(g).connect(p); p.connect(this.out); p.connect(this.room);
    s.start(t, Math.random() * 0.5, len + 0.02);
  }

  event(e) {
    switch (e.type) {
      case 'bump': this.hit(230, { gain: 0.8 }); this.tone1(70, { to: 38, len: 0.22, gain: 0.3 }); break;
      case 'feel':
        if (e.to === 'sure') [330, 440, 660].forEach((f, i) => this.tone1(f, { at: i * 0.05, len: 1, gain: 0.045 }));
        else if (e.to === 'lost') { this.tone1(196, { to: 185, len: 1.4, gain: 0.07, pan: -0.7 }); this.tone1(208, { to: 220, len: 1.4, gain: 0.07, pan: 0.7 }); }
        break;
      case 'knock': { const pan = Math.sin(e.rel) * 0.9; for (const at of [0, 0.17, 0.42]) this.hit(620, { at, len: 0.07, gain: 0.5 * e.loud, pan }); break; }
      case 'found': [392, 494, 587].forEach((f, i) => this.tone1(f, { at: i * 0.13, len: 1.5, gain: 0.08, type: 'triangle' })); break;
      case 'exitSeen': this.tone1(523, { len: 1.8, gain: 0.05 }); this.tone1(784, { at: 0.12, len: 1.8, gain: 0.035 }); break;
      case 'lampOff': this.tone1(420, { to: 60, len: 0.5, gain: 0.08, type: 'triangle' }); break;
      case 'lampOn': this.hit(3000, { len: 0.04, gain: 0.12 }); this.tone1(120, { to: 240, len: 0.3, gain: 0.05 }); break;
      case 'low': this.tone1(311, { len: 0.18, gain: 0.07, type: 'square' }); this.tone1(311, { at: 0.26, len: 0.18, gain: 0.07, type: 'square' }); break;
      case 'wrongDoor': this.tone1(147, { to: 98, len: 1.6, gain: 0.14, type: 'triangle' }); break;
      case 'won': [262, 392, 523, 659, 784].forEach((f, i) => this.tone1(f, { at: i * 0.11, len: 2.4, gain: 0.07 })); break;
      case 'lost': this.tone1(110, { to: 36, len: 2.4, gain: 0.25, type: 'triangle' }); break;
    }
  }
}

// Screens, the clock, and what is said when. The rules live in game.js.
import { LEVELS } from './levels.js';
import { generateFloor } from './generator.js';
import { Game } from './game.js';
import { Autopilot, Veteran } from './autopilot.js';
import { Renderer } from './render.js';
import { Sound } from './audio.js';
import { Input } from './input.js';
import * as R from './rules.js';

const $ = (id) => document.getElementById(id);
const view = new Renderer($('view'));
const input = new Input($('view'));
const sound = new Sound();
const calm = window.matchMedia('(prefers-reduced-motion: reduce)');
const params = new URLSearchParams(location.search);

const save = (() => {
  const blank = { done: [], depth: 0, sound: true };
  let data = blank;
  try { data = { ...blank, ...JSON.parse(localStorage.getItem('lost-robot') || '{}') }; } catch { /* private mode */ }
  return { data, write() { try { localStorage.setItem('lost-robot', JSON.stringify(data)); } catch { /* private mode */ } } };
})();

const RACE = { battery: 240, depth: 2 }; // sizes where the explorer takes about a minute
let screen = 'title', game = null, pilot = null, run = null;
let acc = 0, last = 0, reveal = null, said = new Set(), whisperUntil = 0, lowSaid = false, whisperKey = '';

// --- starting things ---
// run: {kind: 'floor', index} | {kind: 'endless', seed, depth} | {kind: 'race', seed}
function start(next) {
  run = next;
  let level;
  if (run.kind === 'floor') level = LEVELS[run.index];
  else if (run.kind === 'endless') level = generateFloor(run.seed, run.depth);
  else level = { ...raceFloor(), name: 'Race', battery: RACE.battery, line: 'The explorer has the same light, and never runs.' };
  run.try = (run.try || 0) + 1;
  game = new Game(level, { seed: params.has('seed') ? Number(params.get('seed')) : (Date.now() + run.try) % 100000, race: run.kind === 'race' });
  const auto = params.get('auto'); // ?auto=vet or ?auto=0.7 plays by itself, for tests and screenshots
  pilot = auto === null ? null : auto === 'vet' ? new Veteran(game) : new Autopilot(game, { speed: Number(auto) || R.WALK });
  said = new Set(); lowSaid = false; whisperUntil = 0; acc = 0;
  view.reset(); input.clear(); sound.start();
  $('floor').textContent = level.name;
  $('rival').hidden = !game.rival;
  $('battery').hidden = !!game.rival; // a race is decided by the door
  $('battery').setAttribute('aria-valuemax', Math.round(level.battery));
  show('play');
  say(level.line || (game.person ? 'Someone is down here.' : 'Find the door.'), 5);
}

// A race needs some building between the start and the door.
function raceFloor() {
  for (;; run.seed++) {
    const f = generateFloor(run.seed, RACE.depth);
    if (f.report.route > 14) return f;
  }
}

function show(name) {
  screen = name;
  aim();
  if (view.sharp !== (name === 'end')) { view.sharp = name === 'end'; view.resize(); }
  document.body.dataset.screen = name;
  $('title').hidden = name !== 'title';
  $('hud').hidden = name !== 'play' && name !== 'paused';
  $('paused').hidden = name !== 'paused';
  $('end').hidden = name !== 'end';
  input.active = name === 'play';
  if (name !== 'play') { input.clear(); sound.hush(); }
  const focus = { title: 'begin', paused: 'resume', end: 'next' }[name];
  if (focus) $(focus).focus({ preventScroll: true }); else document.activeElement?.blur?.();
}

// The robot sits clear of the title text and of the explorer's panel.
function aim() {
  const narrow = innerWidth <= 640;
  view.focus = screen === 'title' ? (narrow ? [0.5, 0.24] : [0.7, 0.5]) : game?.rival && narrow ? [0.5, 0.58] : [0.5, 0.5];
}

function home() {
  game = new Game(LEVELS[4], { seed: Math.floor(Math.random() * 1000), particles: 300 });
  pilot = new Autopilot(game);
  view.reset();
  $('floors').replaceChildren(...LEVELS.map((l, i) => {
    const li = document.createElement('li'), b = document.createElement('button');
    b.textContent = l.name;
    b.dataset.done = save.data.done.includes(l.id);
    b.onclick = () => start({ kind: 'floor', index: i });
    li.append(b);
    return li;
  }));
  const next = nextFloor();
  $('begin').textContent = next === 0 ? 'Begin' : 'Continue';
  $('best').textContent = save.data.depth ? `Deepest floor reached: ${save.data.depth}` : '';
  show('title');
}
const nextFloor = () => Math.max(0, LEVELS.findIndex((l) => !save.data.done.includes(l.id)));

// --- words ---
function say(text, seconds = 4, key = text) {
  if (!text || said.has(key)) return;
  said.add(key);
  whisperKey = key;
  $('whisper').textContent = text;
  $('whisper').classList.add('show');
  whisperUntil = game.time + seconds;
}

function tips() {
  if (run.kind === 'floor' && run.index === 0) {
    const [x, y] = game.start, moved = Math.hypot(game.me.pose[0] - x, game.me.pose[1] - y);
    if (game.time > 3.5 && moved < 0.3) say(matchMedia('(pointer: coarse)').matches ? 'Drag anywhere to move.' : 'Arrow keys, or drag, to move.', 6, 'move');
    if (moved > 2.2) say('Stand still, and the light opens up.', 5, 'still');
  }
  // Haste cannot be won at a walk, so it has to say how to run.
  if (run.kind === 'floor' && run.index === 1 && game.time > 2.5 && Math.abs(game.me.body.v) < R.WALK * 1.2) {
    say(matchMedia('(pointer: coarse)').matches ? 'Drag further to run.' : 'Hold Shift, or drag further, to run.', 6, 'run');
  }
  if (game.nearDoor && game.me.exitSeen && !game.needsPerson && game.inside < R.RING_SHARE) say('Get all of you inside the ring.', 4, 'ring');
}

function hear(e) {
  sound.event(e);
  if (e.type === 'exitSeen' && !game.returning) say(game.needsPerson ? 'A door. Not without them.' : 'That is the door.', 3.5);
  if (e.type === 'feel' && e.to === 'lost' && !game.dark) say(game.me.modes.length > 1 ? 'You could be any of these.' : 'You are not sure any more. Stop and look.', 4, 'lost');
  if (e.type === 'feel' && e.to === 'sure' && whisperKey === 'lost') whisperUntil = 0;
  if (e.type === 'found') say(game.returning ? 'They follow you. Take them back.' : 'They follow you. Find the door.', 4.5);
  if (e.type === 'wrongDoor') say('The door should be here.', 4);
  if (e.type === 'lampOff') say('Dark. The wheels are all you have.', 3);
  if (e.type === 'bump' && !game.rival) say('Walls cost battery.', 2.5);
  if (e.type === 'won' || e.type === 'lost') finish();
}

function hud() {
  const share = game.battery / game.capacity, low = share < 0.25;
  $('charge').style.transform = `scaleX(${Math.max(0, share)})`;
  const s = String(Math.ceil(game.battery));
  if ($('seconds').textContent !== s) {
    $('seconds').textContent = s;
    $('battery').setAttribute('aria-valuenow', s);
    $('battery').dataset.low = low;
    $('batteryWord').textContent = low ? 'Battery low' : 'Battery';
  }
  if (low && !lowSaid) { lowSaid = true; sound.event({ type: 'low' }); }
  const f = $('feel');
  if (f.dataset.feel !== game.feeling) {
    f.dataset.feel = game.feeling;
    $('feelWord').textContent = { sure: 'Sure', unsure: 'Unsure', lost: 'Lost' }[game.feeling];
  }
  f.style.setProperty('--gap', Math.min(9, game.feeling === 'lost' ? 9 : game.me.filter.spread * 20).toFixed(1));
  if (game.time > whisperUntil) $('whisper').classList.remove('show');
  if (game.rival) {
    view.drawRival($('rivalView'), game.rival);
    const c = game.rival.brain.choice;
    const text = !c ? 'is looking around.' : c.door ? `has seen the door, ${c.cost.toFixed(1)} m away.`
      : `heads for the best unknown edge: ${c.size > 60 ? 'a big one' : c.size > 20 ? 'a middling one' : 'a small one'}, ${c.cost.toFixed(1)} m away.`;
    if ($('rivalSays').textContent !== text) $('rivalSays').textContent = text;
  }
}

// --- the end of a floor ---
function finish() {
  const s = game.summary(), won = game.state === 'won';
  if (won && run.kind === 'floor' && !save.data.done.includes(game.level.id)) save.data.done.push(game.level.id);
  if (won && run.kind === 'endless') save.data.depth = Math.max(save.data.depth, run.depth);
  save.write();
  const off = s.endError;
  $('endTitle').textContent = won
    ? (run.kind === 'race' ? 'You got out first' : game.person ? 'You both got out' : 'Out')
    : game.reason === 'beaten' ? 'The explorer got out first' : 'The battery died';
  $('endLine').textContent = game.reason === 'beaten'
    ? 'It looked at every edge of its map and weighed size against distance. That was enough.'
    : !won && off > 0.3 ? `You were ${off.toFixed(1)} m from where you thought.`
      : s.worstError > 0.3 ? `At worst you were ${s.worstError.toFixed(1)} m from where you thought.`
        : won ? 'You always knew where you were.' : 'You knew where you were. There was no time left.';
  const facts = [['Time', `${s.time.toFixed(0)} s`], ['Walls you drew right', `${Math.round(s.wallsRight * 100)}%`], ['Time lost', `${s.lostTime.toFixed(0)} s`], ['Knocks', s.bumps]];
  if (won && !game.rival) facts.splice(1, 0, ['Battery left', Math.round(s.battery)]);
  $('facts').replaceChildren(...facts.map(([k, v]) => {
    const d = document.createElement('div'), dt = document.createElement('dt'), dd = document.createElement('dd');
    dt.textContent = k; dd.textContent = v; d.append(dt, dd);
    return d;
  }));
  const lastFloor = run.kind === 'floor' && run.index === LEVELS.length - 1;
  $('next').textContent = !won ? 'Try again' : run.kind === 'race' ? 'Another building' : lastFloor ? 'Keep going down' : 'Next floor';
  $('again').hidden = !won;
  $('who').hidden = !game.rival;
  reveal = { at: performance.now(), mode: 'both', who: 'me', from: 0 };
  press('mode', 'both'); press('who', 'me'); names('me');
  setTimeout(() => { if (game.state !== 'play') { show('end'); reveal.at = performance.now(); } }, calm.matches ? 0 : 900);
}

function advance() {
  const won = game.state === 'won';
  if (!won) return start(run);
  if (run.kind === 'floor') return run.index < LEVELS.length - 1 ? start({ kind: 'floor', index: run.index + 1 }) : start({ kind: 'endless', seed: newSeed(), depth: 1 });
  if (run.kind === 'endless') return start({ kind: 'endless', seed: run.seed, depth: run.depth + 1 });
  return start({ kind: 'race', seed: newSeed() });
}
const newSeed = () => (params.has('seed') ? Number(params.get('seed')) : Math.floor(Math.random() * 1e6));

function names(who) {
  const me = who === 'me';
  document.querySelector('[data-mode="mine"]').textContent = me ? 'Your map' : 'Its map';
  $('thought').textContent = me ? 'Where you thought you were' : 'Where it thought it was';
  $('facts').style.visibility = me ? '' : 'hidden'; // these numbers are the player's
  $('was').textContent = me ? 'Where you were' : 'Where it was';
}

function press(group, value) {
  for (const b of $(group).children) b.setAttribute('aria-pressed', String(Object.values(b.dataset)[0] === value));
}

// --- clock ---
function frame(ms) {
  requestAnimationFrame(frame);
  const dt = Math.min(0.1, (ms - last) / 1000 || 0);
  last = ms;
  view.calm = calm.matches;
  if (screen === 'end') {
    const b = $('space').getBoundingClientRect();
    const k = calm.matches ? 1 : Math.min(1, (performance.now() - reveal.at) / 2600);
    view.drawReveal(game, reveal.who === 'me' ? game.me : game.rival, reveal.mode, k, { x: b.x, y: b.y, w: b.width, h: b.height });
    return;
  }
  if (screen !== 'paused') {
    acc = Math.min(acc + dt, R.DT * 3);
    while (acc >= R.DT) {
      acc -= R.DT;
      const cmd = pilot ? pilot.command() : input.command();
      game.tick(cmd);
      const events = game.drain();
      if (screen === 'play') { events.forEach(hear); if (game.state === 'play') tips(); }
      else if (game.state !== 'play') { home(); return; }
    }
  }
  view.pace(dt);
  view.draw(game, Math.min(1, acc / R.DT), dt, ms / 1000, screen === 'play' ? input.drag : null);
  if (screen === 'play') { hud(); sound.update(game); }
}

// --- buttons ---
$('begin').onclick = () => start({ kind: 'floor', index: nextFloor() });
$('endless').onclick = () => start({ kind: 'endless', seed: newSeed(), depth: 1 });
$('race').onclick = () => start({ kind: 'race', seed: newSeed() });
const pause = () => { if (screen === 'play' && game.state === 'play') show('paused'); };
$('pause').onclick = pause;
$('resume').onclick = () => show('play');
$('restart').onclick = () => start(run);
$('quit').onclick = home;
$('home').onclick = home;
$('next').onclick = advance;
$('again').onclick = () => start(run);
$('mode').onclick = (e) => { const m = e.target.dataset.mode; if (m) { reveal.mode = m; press('mode', m); } };
$('who').onclick = (e) => { const w = e.target.dataset.who; if (w) { reveal.who = w; press('who', w); names(w); } };
function setSound(on) {
  save.data.sound = on; save.write();
  sound.setOn(on);
  for (const id of ['sound', 'sound2']) { $(id).textContent = on ? 'Sound on' : 'Sound off'; $(id).setAttribute('aria-pressed', on); }
}
$('sound').onclick = $('sound2').onclick = () => { setSound(!save.data.sound); };
window.addEventListener('keydown', (e) => {
  if (e.repeat) return;
  if (e.code === 'Escape' || e.code === 'KeyP') { if (screen === 'play') pause(); else if (screen === 'paused') show('play'); }
  if (e.code === 'KeyM') setSound(!save.data.sound);
});
document.addEventListener('visibilitychange', () => { if (document.hidden) pause(); });
window.addEventListener('blur', () => { if (!params.has('auto')) pause(); });
window.addEventListener('resize', () => { view.resize(); aim(); });

setSound(save.data.sound);
home();
if (params.has('floor')) start({ kind: 'floor', index: Math.max(0, LEVELS.findIndex((l) => l.id === params.get('floor'))) });
else if (params.has('depth')) start({ kind: 'endless', seed: newSeed(), depth: Number(params.get('depth')) });
else if (params.has('race')) start({ kind: 'race', seed: newSeed() });
requestAnimationFrame(frame);
window.lostRobot = { get game() { return game; }, get screen() { return screen; }, get run() { return run; }, view }; // for the browser tests
